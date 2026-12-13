# -*- coding: utf-8 -*-
"""步时钟 —— 把"段内每一步有多贵"变成日志里的一行（2026-12-11）。

来历是本机这三天的日志：一采的 20 步里，**除了 BlockSparseAttention 那 6 行，
渲染期间没有任何逐帧输出**。``comfyui_perf.log`` 里 grep 不到进度条
（``PROGRESS_BAR_ENABLED`` 的 tqdm 不进日志），于是"这一段还要多久"只能靠猜：

    192 帧 / 44709 token : 每步 47-71 秒      → 全段 17.3 分钟（实测）
    294 帧 / 54551 token : 每步 46-66 秒      → 全段 20.5 分钟（实测）
    345 帧 / 68285 token : 每步 44 → 687 → 477 秒，12-10 夜是 44 → 97 → 130，
                            12-11 09 点那趟单步 1578 秒

同一台机器、同一条链，token 只多 1.25 倍，单步却贵 10 倍，而且**逐步变贵**。
2026-12-05 本包已经把它记在 nodes.py 的注释里（"345 帧 14.29 秒/帧 …
那不是算力曲线，是权重在物理内存与页面文件之间来回搬"），但那是**事后**的
``本段实测`` —— 段渲染完才出声，而这一档一段要跑两三个小时，于是历史上每一
次都是"看不出为什么不动了 → 手工停掉 → 整条重来"。这个模块只补**事中**那一
半：第一次调用就有的墙钟，超过基线就当场说，让"还要 2 小时"在第十几分钟就被
看见。

★ 只测量，不改行为
------------------
wrapper 做的事只有取时间、记数、转调下一层。它**不**跳步、**不**改张量、**不**
同步 CUDA（那会把异步流水变成同步，白付几十秒）。所以 CUDA 排队会让单步读数
有前后偏差 —— 这里要的是量级和趋势，不是 profiler。

★ 与 TeaCache 共用同一个槽位
----------------------------
``ModelPatcher.set_model_unet_function_wrapper`` 写的是
``model_options["model_function_wrapper"]``，**一个模型只能挂一个**
（comfy/model_patcher.py:658）。所以本模块不能直接覆盖：它先读旧 wrapper，
把自己套在外面、把 ``apply_model`` 原样交给它。顺序是"步时钟在最外"，
TeaCache 决定这一次要不要真跑，步时钟记的是这一步整体花了多久 —— 即便
TeaCache 复用、不跑 UNet，那一步也确实花了时间，正是要看的数。

跑法（离线，不需要显卡）::

    python tests/test_v52_step_clock.py
"""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional

STEP_SLOW_MULT = 2.5
#: 与 nodes.py「本段实测」那条同一口径（``_per_frame > 2.5 * min(_hist)``）。
#: 两处判的是同一件事——"慢的不是算力，是这台机器的内存状态"——所以只能有一
#: 个数。第三份口径是本包栽过的老坑（v27 / v35 / v47 / v51）。
STEP_SLOW_FLOOR_SECONDS = 30.0
#: 绝对下限：2 秒的步涨到 6 秒也是 3 倍，但那是抖动，不值得打断用户。

STEP_SLOW_STEPS = 2
#: 头几步本来就被"权重首次上卡"污染，且至少要 2 个样本才谈得上"最慢/最快"。


class StepClockState(object):
    """一次 ``sample()`` 一份：与本包 TeaCache 的 state 同一个契约。"""

    __slots__ = ("label", "steps", "secs", "t_open", "warned", "total",
                 "tokens", "advised", "debugged")

    def __init__(self, label: str, total: int = 0) -> None:
        self.label = label
        self.steps = 0            # 已经观测到的调用数
        self.secs = []            # 每次调用的墙钟秒
        self.t_open = None        # 最后一段尚未闭合的起点（``None`` = 还没有）
        self.warned = False       # 一次渲染只 ⚠ 一次，别刷 20 行
        self.total = int(total or 0)
        self.tokens = 0           # 本段真实视频 token（从 latent 形状量出来，不是估的）
        self.advised = False      # 成本建议一行只在第一个闭合步之后说一次
        self.debugged = False     # MARQUEE_COST_DEBUG 的张量形状行，一次渲染只打一遍


def _steps(settings) -> int:
    """真实 forward 次数。复用 teacache 的推导，不写第二份 off-by-one。"""
    try:
        from .teacache import _steps_of
        return int(_steps_of((settings or {}).get("sigmas")))
    except Exception:
        return 0


def record(state: Optional[StepClockState], now: float) -> Optional[float]:
    """闭合上一段计时，返回这一段秒数（第一段没有上一段 → ``None``）。

    单独成一个函数是为了让离线测试能喂假时钟：真跑一次要 20 分钟，喂数字只要
    20 毫秒，而这里唯一会算错的地方就是"哪一段属于哪一步"。
    """
    if state is None:
        return None
    dt = None
    if state.t_open is not None:
        dt = max(0.0, now - state.t_open)
        state.secs.append(dt)
    state.steps += 1
    state.t_open = now
    return dt


def verdict(state: Optional[StepClockState]) -> Optional[str]:
    """该出声时说一句话，否则 ``None``。慢判据只 ⚠ 一次。"""
    if state is None or len(state.secs) < STEP_SLOW_STEPS:
        return None
    slow = max(state.secs)
    fast = min(state.secs)
    if slow < STEP_SLOW_FLOOR_SECONDS or slow <= STEP_SLOW_MULT * max(fast, 1e-6):
        return None
    if state.warned:
        return None
    state.warned = True
    left = state.total - state.steps if state.total and state.steps < state.total else 0
    line = ("步时 %s：进行到第 %d 次去噪调用，最慢一次 %.0f 秒，最快一次 %.0f 秒（%.1f 倍）"
            % (state.label, state.steps, slow, fast, slow / max(fast, 1e-6)))
    if left > 0:
        line += "；剩下 %d 步按最慢的一步估 ≈ %.0f 分钟" % (left, left * slow / 60.0)
    line += (" —— 帧数没有贵这么多倍的话，慢的就不是算力，而是权重在物理内存与页面文件"
             "之间来回搬（本机实测 345 帧 / 68k token 每步 8~11 分钟，192 帧 / 45k token "
             "每步 47~71 秒）。能做的只有两件：把这一镜拆短，或者腾出物理内存。")
    return line


def note(state: Optional[StepClockState]) -> str:
    """段末一行小结（永远出声，让用户知道"这一段到底是几步、几步多久"）。

    ★ 尾巴上挂 costmodel 的档位读数，是为了让"这一段的秒数"和"这一段的 token 档"
    永远写在同一行。分开两行就会有人拿别处的秒数去对别的 token 数（v27/v35/v47/v51
    那四次的共同形状）。
    """
    if state is None or not state.secs:
        return ""
    vals = sorted(state.secs)
    mid = vals[len(vals) // 2]
    line = ("步时 %s：%d 次去噪调用，最快 %.1f 秒、中位 %.1f 秒、最慢 %.1f 秒，累计 %.1f 分钟"
            % (state.label, len(state.secs), vals[0], mid, vals[-1], sum(state.secs) / 60.0))
    if state.tokens:
        try:
            from . import costmodel as _cm
            if _cm.scale_doubtful(state.tokens):
                line += "；视频 token 读数 %d（超出实测覆盖，档位与秒/步**不采信**）" % (
                    state.tokens,)
            else:
                line += "；视频 token %d，档位 %s（该档实测段平均 %.0f 秒/步）" % (
                    state.tokens, _cm.regime(state.tokens), _cm.per_step_seconds(state.tokens))
        except Exception:
            pass
    return line


def _latent_of(args: Any):
    """从 wrapper 的实参里摸出那个 latent 张量。

    核心传的是 dict（comfy/samplers.py:333 ``{"input": input_x, ...}``），本包的离线
    测试传的是元组 —— 两种都认，摸不到就返回 ``None``，不许为了摸形状改采样路径。
    """
    try:
        if isinstance(args, dict):
            return args.get("input")
        if isinstance(args, (tuple, list)) and args:
            return args[0]
    except Exception:
        pass
    return None


def observe(state: Optional[StepClockState], args: Any,
            emit: Optional[Callable[[str], None]] = None) -> None:
    """在首个模型调用开始前认出 token 数并报估算；实测慢步仍由 ``verdict`` 报。

    不能等完整去噪步后再报 token 估算：dense attention 的首步可能耗时十几分钟，
    那会让用户在最需要诊断时只看到计时器增长。
    """
    if state is None or emit is None:
        return
    if not state.tokens:
        obj = _latent_of(args)
        shape = getattr(obj, "shape", None)
        if shape is not None:
            try:
                from .costmodel import video_tokens
                state.tokens = int(video_tokens(shape))
            except Exception:
                state.tokens = 0
            if os.environ.get("MARQUEE_COST_DEBUG") == "1" and not state.debugged:
                state.debugged = True
                emit("成本 %s：摸到的张量 shape=%s dtype=%s → 视频 token %d"
                     % (state.label, tuple(shape), getattr(obj, "dtype", "?"), state.tokens))
    if state.advised:
        return
    try:
        from . import costmodel as _cm
        lines = []
        if state.tokens:
            line = _cm.advice(state.tokens, state.total)
            if line:
                lines.append("成本 %s：%s" % (state.label, line))
        if state.secs and not _cm.scale_doubtful(state.tokens):
            slow = state.secs[-1]
            if state.tokens and slow > _cm.per_step_seconds(state.tokens) * 2.0:
                lines.append("成本 %s：首个闭合步实测 %.0f 秒，比该档实测中位（%.0f 秒）贵 %.1f 倍"
                             % (state.label, slow, _cm.per_step_seconds(state.tokens),
                                slow / max(_cm.per_step_seconds(state.tokens), 1e-6)))
        for line in lines:
            state.advised = True
            emit(line)
    except Exception:
        pass


def wrap(model, settings=None, clock: Callable[[], float] = time.perf_counter,
         label: str = "一采", emit: Optional[Callable[[str], None]] = None):
    """挂上步时钟。返回 ``(model, state)``；不启用时原样 ``(model, None)``。

    关掉它（``MARQUEE_STEP_CLOCK=0``）等于这个模块不存在：不 clone、不挂
    wrapper、一个比特的行为都不变。``emit`` 是出声的口子（生产传 ``log``）：
    没有它这模块就退回"只记账不吭声"，测试就靠它验证判据真的被调用。
    """
    try:
        from .core.env import env_int
        if not env_int("MARQUEE_STEP_CLOCK", 1, 0, 1):
            return model, None
    except Exception:
        pass
    if model is None or not hasattr(model, "clone"):
        return model, None
    state = StepClockState(label, _steps(settings))

    def _clocked(apply_model: Any, args: Any):
        try:
            record(state, float(clock()))
        except Exception:
            state.t_open = None       # 计时本身坏掉就哑掉，绝不牵连采样
        try:
            if emit is not None:
                observe(state, args, emit)
                line = verdict(state)  # 慢判据：latch 一次，只出声不干预
                if line:
                    emit(line)
        except Exception:
            pass
        prev = existing
        if prev is not None:
            return prev(apply_model, args)
        # ★ 没有下层 wrapper 时必须按核心的约定调：``set_model_unet_function_wrapper``
        #   传的是 **dict** ``{"input": x, "timestep": t, "c": conds}``
        #   （comfy/samplers.py:333，本包 teacache.py:157 同一个约定）。写成
        #   ``apply_model(*args)`` 会把三个**键名**当位置参数喂进模型 —— 而 TeaCache
        #   阈值 = 0（两张出厂图都是）时恰好走的就是这一支，等于每次真跑都炸。
        if isinstance(args, dict):
            return apply_model(args["input"], args["timestep"], **(args.get("c") or {}))
        return apply_model(*args)

    patched = model.clone()
    existing: Optional[Callable[..., Any]] = None
    try:
        existing = patched.model_options.get("model_function_wrapper")
    except Exception:
        existing = None
    patched.set_model_unet_function_wrapper(_clocked)
    patched.model_options.setdefault("marquee_stepclock", {})["state"] = state
    return patched, state


def close(state: Optional[StepClockState], clock: Callable[[], float] = time.perf_counter) -> None:
    """闭合最后一段计时（末步的耗时只有在采样返回之后才知道）。"""
    if state is None or state.t_open is None:
        return
    try:
        state.secs.append(max(0.0, float(clock()) - state.t_open))
    except Exception:
        pass
    state.t_open = None
