# -*- coding: utf-8 -*-
"""在 torch 张量与 ComfyUI ``AUDIO`` dict 上做的剪裁（T2）。"""

from __future__ import annotations

from typing import Optional

import torch


def slice_audio(audio: Optional[dict], start_seconds: float,
                duration_seconds: float) -> Optional[dict]:
    """把 ``AUDIO`` dict 裁到一个窗口，短了就补静音。

    ★ **不许假设音频长度等于视频长度**，也不许"反正裁得动"。参考实现当年用 ffmpeg 做这
      件事，踩到的正是本函数存在的理由：一段锚点 clip 的音频比画面长了六秒。
      ``AddGuide`` 裁剪音频是按**目标**的剩余时长，永远不按它旁边那段 image clip，
      于是超长的音轨会被整条钉进去，一个本来没有台词的段就把上一段的台词重播一遍。

    返回的是新 dict（``waveform`` 已 ``clone()``），不改入参 —— 调用方还要拿原音频
    去写段文件（ROBUST-17：拷贝，绝不原地改）。
    """
    if audio is None:
        return None
    waveform = audio["waveform"]
    rate = int(audio.get("sample_rate") or 0)
    # ★ 2026-12-05（第 7 轮）：``rate`` 为 0/负数以前照算不误 —— ``want = max(1, 0)``
    #   就是"取一个样本的音频"，一段本来有台词的交接变成**几乎静音**且不报错。采样率
    #   是这段音频的时间轴，读不出来就该在这里停，不能让下游拿一维像素去猜。
    if rate <= 0:
        raise ValueError("slice_audio: 音频的 sample_rate 是 %r，无法按秒定窗"
                         % (audio.get("sample_rate"),))
    start = max(0, int(round(start_seconds * rate)))
    want = max(1, int(round(duration_seconds * rate)))
    cut = waveform[..., start:start + want].clone()
    if cut.shape[-1] < want:
        # ★ ``device`` 以前漏了：补零张量默认在 CPU，波形在 CUDA 时下一行 ``torch.cat``
        #   直接设备不匹配崩在尾音裁剪里（engine.py:2814）。短音频补静音是常规路径，
        #   不是边角。
        pad = torch.zeros(cut.shape[:-1] + (want - cut.shape[-1],),
                          dtype=cut.dtype, device=cut.device)
        cut = torch.cat([cut, pad], dim=-1)
    return {"waveform": cut, "sample_rate": rate}
