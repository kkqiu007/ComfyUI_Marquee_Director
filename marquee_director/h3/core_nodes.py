# -*- coding: utf-8 -*-
"""核心 H3 节点与常量的唯一出口。

本包**不重新实现** H3 的条件构造：链路直接调核心的
``MiniMaxH3ReferenceToVideo`` / ``MiniMaxH3AddGuide`` 和核心采样器，这样 ComfyUI 一升级，
改进就自动透传下来，而不是悄悄跑偏。

★ 版本门槛在这里报，不在 ``common`` 里报：只有真的要用核心节点时才需要它。
"""

from __future__ import annotations

try:
    from comfy_extras.nodes_minimax_h3 import (  # noqa: F401
        MiniMaxH3AddGuide,
        MiniMaxH3ReferenceToVideo,
        video_latent_t,
    )
except ImportError as exc:  # pragma: no cover - install-time guard
    raise ImportError(
        "ComfyUI_Marquee_Director needs a ComfyUI with MiniMax H3 support "
        "(comfy_extras/nodes_minimax_h3.py, ComfyUI 0.34.0 or newer). "
        "Update ComfyUI and restart."
    ) from exc

# Optional v0.50 native 3D latent upscaler node (falls back to None on older cores).
try:
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
except ImportError:
    MiniMaxH3LatentUpscaleWithModel = None

# One t-unit of the packed sequence per audio latent frame, 5/3 per pixel frame.
# The guide's audio and its picture have to be placed on that shared axis, which is
# the only reason these two constants leave the model file.
#
# ``FRAME_PER_TOKEN`` 是 (1,4,4,4,4) 的 5 周期：t 轴上第一个 latent 帧只占 1 个单位，
# 后面四个各占 4。``engine.pixel_frames_for_tokens`` 抠前缀窗口时必须**逐帧按这个周期
# 累加**，整体乘 4 会让窗口错位，表现为接缝处一帧跳（GRID-13）。
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE  # noqa: E402, F401

__all__ = [
    "FRAME_PER_TOKEN",
    "FRAME_RESCALE",
    "MiniMaxH3AddGuide",
    "MiniMaxH3LatentUpscaleWithModel",
    "MiniMaxH3ReferenceToVideo",
    "video_latent_t",
]
