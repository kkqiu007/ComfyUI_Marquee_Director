# -*- coding: utf-8 -*-
"""TeaCache —— H3 采样 loop 的时间步缓存（Timestep-Embedding Aware Cache）。

融合自 **Icyoung/ComfyUI-MiniMaxH3-TeaCache**（MIT，© Icyoung）：
    https://github.com/Icyoung/ComfyUI-MiniMaxH3-TeaCache
论文：Liu et al. 2024, 《Timestep Embedding Aware Cache》, arxiv:2411.19108。

为什么融进本包（2026-10-13 生态调研的结论）
--------------------------------------------
整条链最贵的一步就是每段的采样：20 步 × ~7B 的 DiT。相邻时间步的 block
输出高度相似，TeaCache 在「输入 rel-L1 累积量低于阈值」时直接复用上一步的
输出。上游在同代 H3（fl2va int8_convrot、res_multistep+simple、20 步、
1024×576）实测：总墙钟 306.22s → 102.08s（**-66.7%，3.0×**），A/B 观感无差。

它只走 ComfyUI 官方的
``ModelPatcher.set_model_unet_function_wrapper``（comfy/samplers.py 的
``calc_cond_batch`` 消费它，0.34 起内置），**不改 comfy/ 一行源码** —— 与
本包 ``te_prefetch`` shim 同一种「包内运行时补丁」姿势：ComfyUI 更新不会
冲掉它，上游哪天自己修好这里自动失效。

与上游节点的三点差异（为什么内建而不是让用户外接那个节点）
--------------------------------------------------------
1. **total_steps 由本包从 ``settings["sigmas"]`` 的真实长度推导**，不让用户
   手填。上游节点要求手填步数、且明确要求与调度器一致；本包一次 execute 里
   会用工作流里实际的 sigmas 跑采样，推导比手填可靠（手填不一致时 end_step
   的负偏移会整体算错，缓存打到不该打的步上）。
2. **每次 ``sample()`` 调用新建 state**。上游靠 ComfyUI 每 prompt 重建节点
   实例拿到新 state；本包一次 execute 里会发生**多次** sample()（一采，加
   二采精修的每个 pass 各一次），共享 state 会让第二次采样的步数接着第一次
   往下数。
3. **阈值走 H3 链路设置的控件**（默认 0 = 关），并进 ``segment_key`` ——
   开关与阈值改变成片本身（被跳过的步输出的是复用值），缓存必须跟着失效，
   否则改了参数还拿到旧路径的产物（见 session.segment_key 的同名注释）。

步数守卫
--------
上游默认 start_step=2 / end_step=-2（早步定结构、尾步定细节，都不该跳）。
本包实测工作流有 **8 步（turbo LoRA）和 20 步（精修）** 两条链，所以：

* steps >= 12 ：沿用上游 (2, -2)；
* 6 <= steps < 12 ：收到 (1, -1) —— 8 步的链按 (2,-2) 只剩 4 步可缓存，
  加速比对不起复杂度；
* steps < 6 ：直接不启用（turbo 4 步链上没什么可省的，省一步都是质量风险）。
"""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any, Callable, Optional

import torch

# 上游仓库的 MIT 实现里与本文逐行对应的两个函数（rel_l1 / should_reuse /
# make_wrapper 的决策部分）原样保留，只补了中文注释与文档字符串。

TEACACHE_MAX_THRESH = 0.5
TEACACHE_START_STEP = 2
TEACACHE_END_STEP = -2
#: 事前警告的阈值下限。**不是**"低于它就不跳步"，而是"低于它我们没有实测支撑去吓人的"。
#: 2026-12-06 现场：0.15 → 真跑 5/10 与 4/10；0.10 → 真跑 9/20、4/13 —— 这两个档
#: 都实打实跳掉了调度步数的一半以上。``accumulated < thresh`` 才复用，所以阈值越小
#: 复用越少、越接近关；0.05 以下本机没量过，那条 ⚠ 就不该以"实测"的名义出现。
TEACACHE_NOTE_THRESH = 0.05


@dataclasses.dataclass
class TeaCacheState:
    """Rolling state kept across timesteps for a single sampling run."""

    step_idx: int = 0
    prev_input: Optional[torch.Tensor] = None
    prev_output: Optional[torch.Tensor] = None
    accumulated: float = 0.0
    reuse_count: int = 0
    real_count: int = 0

    def reset(self) -> None:
        self.step_idx = 0
        self.prev_input = None
        self.prev_output = None
        self.accumulated = 0.0
        self.reuse_count = 0
        self.real_count = 0


def _pause_malloc_graph():
    """Pause ComfyUI v0.50 malloc_graph when saving cross-step cache tensors."""
    try:
        import comfy.model_prefetch as mp
        fn = getattr(mp, "pause_malloc_graph", None)
        if callable(fn):
            return fn()
    except Exception:
        pass
    return contextlib.nullcontext()


def _clone_tensor_or_nested(value):
    """Clone a tensor or ComfyUI NestedTensor so in-place ops cannot alias cache."""
    if getattr(value, "is_nested", False) and hasattr(value, "unbind"):
        try:
            parts = [t.detach().clone() for t in value.unbind()]
            return type(value)(parts)
        except Exception:
            pass
    return value.detach().clone()


def rel_l1(current: torch.Tensor, previous: torch.Tensor) -> float:
    """Relative L1 distance between two tensors, on any device.

    Uses float32 accumulation to avoid bf16/fp16 saturation on large tensors.
    """
    if getattr(current, "is_nested", False) and getattr(previous, "is_nested", False):
        current = current.unbind()[0]
        previous = previous.unbind()[0]
    diff = (current.float() - previous.float()).abs().mean()
    ref = previous.float().abs().mean().clamp(min=1e-8)
    return (diff / ref).item()


def should_reuse(
    state: TeaCacheState,
    current_input: torch.Tensor,
    thresh: float,
    start_step: int,
    end_step: int,
    total_steps: int,
) -> bool:
    """Decide whether to reuse the cached output at the current step.

    Guard rails:
      * Never reuse before ``start_step`` (structure hasn't stabilized).
      * Never reuse in the final ``-end_step`` steps (fine detail matters).
      * Never reuse on step 0 (nothing cached yet).
      * Never reuse if ``prev_output`` is None (first real run of the session).
    """
    step = state.step_idx
    if state.prev_output is None or state.prev_input is None:
        return False
    if step < start_step:
        return False
    # Support negative end_step: -N means "last N steps must be real"
    effective_end = end_step if end_step >= 0 else total_steps + end_step
    if step >= effective_end:
        return False

    delta = rel_l1(current_input, state.prev_input)
    state.accumulated += delta
    if state.accumulated < thresh:
        return True
    # Cross the threshold: run real forward, reset accumulator
    state.accumulated = 0.0
    return False


def make_wrapper(
    state: TeaCacheState,
    thresh: float,
    start_step: int,
    end_step: int,
    total_steps: int,
    prev_wrapper: Optional[Callable[..., torch.Tensor]] = None,
) -> Callable[..., torch.Tensor]:
    """Return a ``unet_wrapper_function`` compatible with ModelPatcher.

    ComfyUI's ``ModelPatcher.set_model_unet_function_wrapper(fn)`` calls
    ``fn(apply_model, {"input": x, "timestep": t, "c": conds})`` on every
    sampling step. We wrap it to decide reuse-vs-real.
    """
    effective_end = end_step if end_step >= 0 else total_steps + end_step

    def wrapper(apply_model, args) -> torch.Tensor:
        x = args["input"]

        if should_reuse(state, x, thresh, start_step, end_step, total_steps):
            state.reuse_count += 1
            state.step_idx += 1
            # Reuse previous output (cloned so downstream in-place ops cannot
            # mutate cached tensors). Note: this assumes the model output is a
            # velocity/noise-prediction that changes slowly across steps -- true
            # for standard v-prediction / rectified-flow DiTs including H3.
            return _clone_tensor_or_nested(state.prev_output)

        # Real forward pass (chain any pre-existing wrapper instead of clobbering it)
        if prev_wrapper is not None:
            output = prev_wrapper(apply_model, args)
        else:
            output = apply_model(x, args["timestep"], **args["c"])
        state.real_count += 1
        state.step_idx += 1
        # Once past the reusable window, drop cached tensors immediately so they
        # do not sit in VRAM through the final steps and VAE decode.
        if state.step_idx >= effective_end:
            state.prev_input = None
            state.prev_output = None
        else:
            with _pause_malloc_graph():
                state.prev_input = _clone_tensor_or_nested(x)
                state.prev_output = _clone_tensor_or_nested(output)
        return output

    return wrapper


def release(state: Optional[TeaCacheState]) -> None:
    """Drop cached GPU tensors on ``state`` while preserving step counters."""
    if state is None:
        return
    state.prev_input = None
    state.prev_output = None


def _steps_of(sigmas) -> int:
    """sigma 调度表 → **真实 forward 次数**。认 tensor（第 0 维）与序列。

    ★★★ 这里的 off-by-one 会让"末 N 步必须真跑"的守卫整体失效。

    ComfyUI 的采样循环（``comfy/samplers.py`` / ``comfy/k_diffusion/sampling.py``）
    是::

        total_steps = len(sigmas) - 1
        for i in range(len(sigmas) - 1):   # 真实 forward 次数

    sigmas 有 len 个元素，但相邻两项之间才是一次去噪步 —— 所以真实步数是
    ``len(sigmas) - 1``。旧实现直接返回 ``len(sigmas)``，后果有两层：

    1. ``should_reuse`` 的 ``effective_end = total_steps + end_step`` 整体后移
       一步。``(2, -2)`` 本该护住末 2 步，实际只护住末 1 步 —— 倒数第二步
       被 TeaCache 复用，那一步恰好是最该真跑的收敛段。
    2. ``guards_for`` 的分档边界错位：真 5 步（sigmas 长 6）被判成 6 步而
       错误启用，真 11 步被判成 12 步而用了更激进的 ``(2,-2)``。

    实测（``tests/_repro_teacache_steps.py``，修复前）::

        sigmas 长度 21 -> 真实 20 步，本包判 21
          应真跑的末 2 步 [18,19]，实际真跑 [0,1,19] -> 步 18 被错误复用
        真 5 步 -> 本包判 (1,-1) / 应为 None（不该启用）
        真 11 步 -> 本包判 (2,-2) / 应为 (1,-1)

    判不出来给 0（= 不启用）。
    """
    if sigmas is None:
        return 0
    shape = getattr(sigmas, "shape", None)
    n = 0
    if shape is not None and len(shape) >= 1:
        try:
            n = int(shape[0])
        except Exception:
            return 0
    else:
        # ★ 字符串也有 __len__，但不能当 sigma 调度表 ——
        #   len("not-a-schedule") == 13 会让短链守卫误判成 12 步并启用 TeaCache。
        if isinstance(sigmas, (str, bytes, bytearray)):
            return 0
        try:
            n = len(sigmas)
        except TypeError:
            return 0
    return max(0, n - 1)


def guards_for(steps: int):
    """步数 → (start_step, end_step)；不可用时给 None（= 不启用）。

    >=12 沿用上游 (2,-2)；6..11 收紧到 (1,-1)（turbo 8 步链按 (2,-2) 只剩
    4 步可缓存，加速比对不起这点复杂度）；<6 不启用。
    """
    if steps >= 12:
        return (TEACACHE_START_STEP, TEACACHE_END_STEP)
    if steps >= 6:
        return (1, -1)
    return None


def reuse_bound(steps, thresh):
    """事前（还没跑）能知道的极限：``(最少真跑, 最多复用)``，不启用给 None。

    TeaCache 只在 ``[start_step, effective_end)`` 这段窗口里跳步，所以窗口长度
    就是复用的**上界**。到底跳几步要看相邻步的 rel-L1，跑完由
    :func:`counts_note` 给准确值 —— 这里是给采样链看门用的上界，别当实测读。

    为什么需要它：2026-12-06 现场「输出像蒙着一层玻璃」，日志里那行只有
    「res_multistep + 10 步 · TeaCache 0.15」—— 10 步看起来够用，而这台机器
    当天实际是**真实 5 步 + 复用 5 步**（log 421）。步数控件说的是调度表长度，
    不是去噪预算，这两件事在日志里从来没并排出现过。
    """
    try:
        thresh = float(thresh or 0.0)
        steps = int(steps or 0)
    except (TypeError, ValueError):
        return None
    if thresh <= 0.0 or thresh > TEACACHE_MAX_THRESH:
        return None
    guards = guards_for(steps)
    if guards is None:
        return None
    start_step, end_step = guards
    effective_end = end_step if end_step >= 0 else steps + end_step
    window = max(0, effective_end - start_step)
    return (max(0, steps - window), window)


def reuse_warning(state):
    """跑完之后，用**实测**计数判断这趟的去噪预算是否已经被吃掉一半以上。

    判据是 ``real_count``（真跑的 forward）而不是配置的步数：现场 13 步 @0.10
    实测真实 4 步（复用 9），20 步 @0.10 实测真实 9 步 —— 阈值同名不同命，
    只有计数能分辨。给不出结论（没挂 wrapper / 一步没跑）时返回空串。
    """
    if state is None:
        return ""
    total = int(getattr(state, "step_idx", 0) or 0)
    real = int(getattr(state, "real_count", 0) or 0)
    if total < 6 or real <= 0:
        return ""
    if real * 2 > total:
        return ""
    return ("本趟调度 %d 步，实际只真跑了 %d 步（复用 %d）—— 高频细节是后半段"
            "步数收敛出来的，跳掉就补不回来。这就是「像蒙着一层玻璃、不够清透」"
            "最直接的那条原因；把 teacache_thresh 压到 %.2f 以下（本机 0.10/0.15 "
            "已实测跳掉一半以上）或置 0，用同一颗种子再看。"
            % (total, real, total - real, TEACACHE_NOTE_THRESH))


def wrap(model, settings):
    """挂上 TeaCache wrapper。返回 ``(model, state)``。

    关闭（阈值 <= 0 / 超过上限）、步数判不出、或少于 6 步时**原样返回**
    ``(model, None)`` —— 不 clone、不挂 wrapper，一个比特的行为都不变。
    这是默认路径：老工作流没有这个控件、拿到 0，等于这个融合不存在。

    wrapper 只活在返回的 clone 上（``model.clone()`` 后
    ``set_model_unet_function_wrapper``），调用方把 clone 丢掉，钩子跟着没
    —— 与本包 seam_remask 的 ``install_prefix_remask`` 同一个契约，不存在
    跨段残留的全局状态。
    """
    try:
        thresh = float((settings or {}).get("teacache_thresh") or 0.0)
    except (TypeError, ValueError):
        return model, None
    if thresh <= 0.0 or thresh > TEACACHE_MAX_THRESH:
        return model, None

    steps = _steps_of((settings or {}).get("sigmas"))
    guards = guards_for(steps)
    if guards is None:
        return model, None
    start_step, end_step = guards

    state = TeaCacheState()
    state.reset()
    patched = model.clone()
    prev_wrapper = patched.model_options.get("model_function_wrapper")
    patched.set_model_unet_function_wrapper(
        make_wrapper(state=state, thresh=thresh,
                     start_step=start_step, end_step=end_step,
                     total_steps=steps, prev_wrapper=prev_wrapper))
    # 与上游节点一致：把 state 也塞一份进 model_options，方便以后挂统计面板。
    patched.model_options.setdefault("teacache", {})["state"] = state
    return patched, state


def counts_note(state) -> str:
    """一次采样结束后给人看的一行：真跑了几步、复用了几步。"""
    if state is None:
        return ""
    return "真实 %d 步 + 复用 %d 步（共 %d）" % (
        state.real_count, state.reuse_count, state.step_idx)
