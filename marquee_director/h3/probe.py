# -*- coding: utf-8 -*-
"""对核心能力的**探测**，而不是版本号比较。

为什么用探测：这条链真正依赖的不是"ComfyUI 版本号 ≥ 0.34.0"，而是
"``PackedLayout`` 会不会为一个多帧 guide 预留它真实的长度"。一次**半更新**的安装
（版本号已经是新的、``comfy/ldm/minimax/model.py`` 还是旧的）恰恰是最常见的现场形态，
版本号在那时是假的。
"""

from __future__ import annotations

import torch

from ..core.log import log

# ★ 用**容器**缓存探测结果，不用裸模块级布尔量。
#   ``global`` 语句能work，但本包已经栽过一次同类的坑：2026-12-04 10:16，
#   ``nodes._QC_SKIP_STATE`` 附近一个函数在没有 ``global`` 的情况下给模块级布尔量
#   赋值，整个函数体把那个名字当局部变量读 → Director 加载即 ``UnboundLocalError``、
#   零段渲染，而 38 个离线测试全绿（替身短路了那条分支）。容器没有这个失败模式。
_STATE = {"clip_guides": None}


def _probe_clip_guides() -> bool:
    """这套核心会不会按真实长度预留 guide 的 latent 帧？

    拿 ``PackedLayout`` 要一个两帧的 guide，数它给出的 condition 行数。支持多帧 guide
    的核心预留 ``vt * frame_rows`` 行；``MiniMaxH3AddGuide`` 之前的那版只预留
    ``frame_rows``（一帧），无论你递给它的 guide 有多长。
    """
    from comfy.ldm.minimax.model import PackedLayout

    latent_h = latent_w = 4
    frame_rows = (latent_h // 2) * (latent_w // 2)
    guide = {"resolved_frame_index": 0,
             "latent": torch.zeros(1, 24, 2, latent_h, latent_w)}
    layout = PackedLayout(1, 2, latent_h, latent_w, 1, keyframes=[guide])
    return int((~layout.img_update).sum()) == 2 * frame_rows


def clip_guides_supported() -> bool:
    """探测结果（只测一次，异常按"支持"处理）。"""
    if _STATE["clip_guides"] is None:
        try:
            _STATE["clip_guides"] = _probe_clip_guides()
        except Exception as exc:
            # 读不懂的核心不是拒绝渲染的理由（ROBUST-22：探测失败 → 放行，
            # 而不是把用户的四十分钟挡在门外）。
            log("probe: 多帧 guide 能力探测失败（%s），按支持处理。", exc)
            _STATE["clip_guides"] = True
    return _STATE["clip_guides"]


def assert_clip_guides_supported() -> None:
    """核心会把 clip 尺寸算错时，拒绝开渲。

    不拦的后果：渲染跑进去好几分钟，死在 DiT 里一个赤条条的张量形状错误上，
    既不提 guide 也不提 ComfyUI，谁也想不到根因在哪。
    """
    if clip_guides_supported():
        return
    raise RuntimeError(
        "This ComfyUI reserves one latent frame for a guide clip however long the "
        "clip is, so the handoff this segment opens on would write about twelve "
        "times the rows the sequence has room for -- the 'shape mismatch: value "
        "tensor of shape [A, 96] cannot be broadcast to indexing result of shape "
        "[B, 96]' that would come out of the sampler in a minute or two.\n\n"
        "Multi-frame guides arrived in ComfyUI together with MiniMaxH3AddGuide, in "
        "0.34.0. This install has that node -- the pack does not load without it -- "
        "but comfy/ldm/minimax/model.py is from before it, which is a half-applied "
        "update rather than an old one. Update ComfyUI, restart it fully, and check "
        "that comfy/ldm/minimax/model.py contains 'vt = video_latent.shape[2]'. If "
        "it does and this still fires, delete comfy/ldm/minimax/__pycache__.")
