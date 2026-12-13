# -*- coding: utf-8 -*-
"""H3 的帧网格与双时钟数学（T0，零依赖）。

本模块回答一个问题：**这一段该生成多少帧**。答案必须同时落在两个时钟上，这是
整个包能连续播放的前提。

* **视频网格** —— H3 只生成 ``17k+5`` 帧（5 / 22 / 39 / … / 124 / 141 / …），训练
  区间 124–362 帧（约 5–15 s @24fps）。核心 ``nodes_minimax_h3.align_frame_count``
  保证这一条。
* **音频时钟** —— 音频潜在跑 40 Hz、画面 24 fps，于是 ``frames*40 % 24 == 0``，
  等价于 ``frames % 3 == 0``。核心**不保证**这一条。

只满足视频网格的后果是实测过的（2026-10-18，一条 10 段链里 5 段踩中：124 / 311 /
209 / 277 帧）：模型把音频潜在四舍五入到最近的整步，**段内**音画差最多 12.5 ms，
误差同号、逐段累积，十段就是几十毫秒 —— 台词与口型对不上，而且日志里一行都没有。

所以**段长一律走 :func:`chain_length`**，判定与纠正合流。``generation_length`` 只留
给"非段长"的帧数（回放窗、人脸裁剪窗）。

三个取整方向是承重的，别改：

    段长        chain_length     向上
    交出去的片段  guide_length      向下（预测 AddGuide 会砍成多少）
    自己选的窗口  guide_length_up   向上

``nodes._handoff_anchor_frames`` 用 ``guide_length_up(seconds_to_frames(1.625))``
拿到 39 帧。若那里误用 ``guide_length``，回放窗凭空少一半（22 帧），下一段按 39 帧
算 —— 差 17 帧正好一个网格步长，多出来的回放留在成片里，接缝处动作原地打结。
2026-09-27 就踩过（每道接缝多 17 帧）。
"""

from __future__ import annotations

# ── 两个时钟 ──────────────────────────────────────────────────────────────
FPS = 24
AUDIO_LATENT_FPS = 40

#: 一个 latent 帧在 packed sequence 的 t 轴上占多少"单位"：核心是
#: ``FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]``，即 ``5/3 × (1,4,4,4,4)`` 循环
#: （``comfy/ldm/minimax/model.py:32-33``）。**这两个常量留在核心侧**，由
#: ``h3/core_nodes.py`` 转发 —— 本模块只负责"多少个 latent 步对应多少张画面帧"
#: （``5k+2`` ↔ ``17k+5``），不去复制一份 t 轴口径来替代核心。
#:
#: 为什么这里要写下来：接缝处的前缀窗口必须按这个 5 周期累加，不能整体乘 4。
#: ``engine.pixel_frames_for_tokens`` 就是这么算的（GRID-13）。

# ── H3 的硬限制：ComfyUI 核心不拦的那几条 ────────────────────────────────
#
# 核心的 ``nodes_minimax_h3.py`` 只做两件事：帧数吸附 17k+5（``align_frame_count``）、
# 画布按 32 对齐（``adapt_canvas``）。它的 ``length`` 上限是 **3600**（150 秒），
# ``adapt_canvas`` 也接受任意宽高比 —— 也就是说下面这些情况核心一律放行：渲得出来、
# 也不报错，只是**结果不对**。
#
# 数值来源（两处独立互证）：
#   * diffusers 参考实现 ``modular_pipelines/minimax_h3/modular_pipeline.py`` 定义
#     MINIMAX_H3_MIN/MAX_ASPECT_RATIO = 1/4 .. 4，并在 ``align_num_frames`` 里要求 17n+5。
#   * fblissjr/ComfyUI-h3-explorations 把这批规则整理成常量与谓词（``h3_rules.py``，
#     该仓库自述 "Each one is a render that succeeds and is wrong"）；其
#     ``docs/wiki/decisions.md`` 另记：相接的两个窗口必须**同时**落在 17k+5 与 3 的
#     倍数上（视频网格 + 音频时钟），否则接缝处音画对不齐。
MIN_ASPECT_RATIO = 1.0 / 4.0        # H3 训练覆盖的最窄画幅（1:4）
MAX_ASPECT_RATIO = 4.0              # 最宽（4:1）
#: 训练上限帧数。超过照样能渲，只是没被训练过。
MAX_LENGTH = 362
#: 画布对齐步长：VAE 下采样 16，再 2×2 patchify ⇒ 必须是 32 的倍数。
#: 496 会给出 31 这个**奇数** latent 宽度，采样中途崩在 patchify 里。
#: 核心 ``adapt_canvas`` 只保证 16，这里补到 32。
CANVAS_STRIDE = 32
MIN_DURATION = 5.0                  # 训练覆盖的最短时长（秒）
MAX_DURATION = MAX_LENGTH / float(FPS)      # 15.083 s
#: 音频时钟要求的最小帧数步长：40 Hz 对 24 fps，``frames*40 % 24 == 0`` 即 ``% 3 == 0``。
AUDIO_STEP_FRAMES = 3

#: 视频网格（17k+5）∩ 音频时钟（3 的倍数）联立即 ``n ≡ 39 (mod 51)``：
#: 39 / 90 / 141 / 192 / 243 / 294 / 345 / 396 …（相邻差 51 帧 = 2.125 s）。
#: 直接用同余式算，不走 :func:`chain_lengths` 的枚举 —— 枚举被 ``MAX_LENGTH`` 截在
#: 345，超过 15 s 的段就找不到候选了，而 :func:`generation_length` 本来也不设上限
#: （15 s → 396 帧照样渲），这里必须保持同一条边界。
CHAIN_STEP = 51
MIN_CHAIN_LENGTH = 39


def describe_aspect_range() -> str:
    """``"1:4 – 4:1"``，给提示文案用。"""
    return "1:4 – 4:1"


def generation_length(frames: float) -> int:
    """把**非段长**的帧数向上吸附到 17k+5。

    ⚠ 段长请用 :func:`chain_length`。两者的区别不是洁癖：17k+5 只是视频网格，
    段长不落在 3 的倍数上时音频潜在只能四舍五入，接缝处每段差 8.3 ms 且逐段累积。
    """
    frames = max(5, int(round(frames)))
    while frames % 17 != 5:
        frames += 1
    return frames


def on_both_clocks(frames: float) -> bool:
    """帧数是否同时落在视频网格（17k+5）与音频时钟（40 Hz 整除）上。

    相接的两段各自生成自己的音频，只有长度同时满足两个时钟，接缝处的音画才对得齐。
    核心只保证前者。
    """
    frames = int(frames)
    return frames % 17 == 5 and (frames * AUDIO_LATENT_FPS) % FPS == 0


def chain_lengths(ceiling: int = MAX_LENGTH) -> tuple:
    """能当"相接窗口"用的合法帧数：17k+5 且为 3 的倍数，到 ``ceiling`` 为止。

    362 本身不是 3 的倍数，所以真正可用的最大相接长度是 **345**（14.375 s）。
    """
    return tuple(n for n in range(5, int(ceiling) + 1) if on_both_clocks(n))


def nearest_chain_length(frames: float, ceiling: int = MAX_LENGTH):
    """离 ``frames`` 最近的合法相接长度；没有候选时返回 ``None``。"""
    options = chain_lengths(ceiling)
    if not options:
        return None
    frames = int(frames)
    return min(options, key=lambda n: (abs(n - frames), n))


def chain_length(frames: float) -> int:
    """把**一段**的帧数向上吸附到双时钟网格（39 + 51n）。

    一条链里每一段的生成长度只有这一个入口。为什么必须向上：与
    :func:`generation_length` 同策略 —— 向下取会把剧本要求的内容裁掉；向上取多出来的
    帧由 ``prompt_pack`` 以同样口径写进提示词时间轴（``chain_seconds``），所以那是**被
    完整指定**的时间，不是模型即兴的空白。两层不同源才会生出"乱说话"。

    代价要说清楚：步长 51 帧，单段最多多出 **50 帧 ≈ 2.08 s**（原先只用 17k+5 时最多
    16 帧 ≈ 0.67 s）。这是把段长锁进双时钟的固有成本，不是实现缺陷。
    """
    frames = max(5, int(round(frames)))
    if frames <= MIN_CHAIN_LENGTH:
        return MIN_CHAIN_LENGTH
    return MIN_CHAIN_LENGTH + (
        (frames - MIN_CHAIN_LENGTH + CHAIN_STEP - 1) // CHAIN_STEP) * CHAIN_STEP


def audio_clock_error_ms(frames: float) -> float:
    """这一段音频比画面短（负）或长（正）多少毫秒。

    :func:`audio_latent_frames` 把帧数四舍五入成音频步，精确值是 ``frames*40/24``。
    差值就是接缝处音画错位的量 —— 每段同号就逐段累积。
    """
    exact = float(frames) * AUDIO_LATENT_FPS / float(FPS)
    return (round(exact) - exact) / float(AUDIO_LATENT_FPS) * 1000.0


def guide_length(frames: float) -> int:
    """把**交出去的**guide 片段帧数向下吸附到 17k+5。

    ``MiniMaxH3AddGuide`` 内部会把超出容量的 guide 截到 17k+5；这里提前算出同一个数，
    manifest 里记的 handoff 长度才等于真正被钉住的长度，拼接算术与锚点才对得上帧。

    ⚠ **渲染 / 回放路径不要用这个函数**，用 :func:`guide_length_up`。它描述的是"预测
    AddGuide 会砍到多少"，是**预测**而不是**选择**。见模块 docstring 里那三个取整方向。
    """
    frames = int(round(frames))
    if frames < 5:
        return 0
    while frames % 17 != 5:
        frames -= 1
    return frames


def guide_length_up(frames: float) -> int:
    """把**我们自己选的**回放 / 锚点窗口帧数向上吸附到 17k+5。

    ``guide_length`` 向下取是因为它在预测别人的截断行为；轮到我们提要求时方向相反：
    规范写的 1.6 s = 38 帧，向下取是 **22 帧（0.917 s）**，回放窗凭空少一半。向上取到
    39 帧（1.625 s）保住完整的 1.6 s，并且对 ``MiniMaxH3AddGuide`` 内部那次截断是空操作。

    ``frames <= 0`` 返回 **0**：那是"显式关掉回放"（pixel handoff），不是"四舍五入到
    最小值"。把 0 圆成 5 会让一个从未被钉过的开头看起来像钉过。
    """
    frames = int(round(frames))
    if frames <= 0:
        return 0
    if frames < 5:
        return 5
    while frames % 17 != 5:
        frames += 1
    return frames


def seconds_to_frames(seconds: float) -> int:
    """秒 → 名义 24 fps 下的帧数。刻意保持简单：调用方负责后续吸附。"""
    return int(round(float(seconds) * FPS))


def audio_latent_frames(frames: float) -> int:
    """覆盖 ``frames`` 张画面帧所需的音频潜在步数。

    H3 的音频潜在跑 40 Hz 对 24 fps 画面。这里用的是核心 ``_empty_av_latent`` 给一段
    的音频流定尺寸时的同一个舍入，所以按它切出来的尾巴与它来自的那条流的尾巴对得上。

    注意 ``seconds_to_frames(1.6)`` 之后本函数给 **64 tick**（不是 65 视频帧），属设计：
    锚定的是音频潜在步，不是画面帧。需要时由调用方钳到 ``length``。
    """
    return int(round(float(frames) / FPS * AUDIO_LATENT_FPS))
