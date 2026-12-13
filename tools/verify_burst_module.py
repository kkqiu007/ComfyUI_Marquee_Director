# -*- coding: utf-8 -*-
"""用 audio_master 的**成品函数**跑真实分段 WAV，确认渲染路径会打出什么。

分段 WAV 是 2 声道 packed float32（pcm_f32le, tag 3），Python 的 wave 读不了，
手工解 RIFF。跑法： python tools/verify_burst_module.py
"""
import importlib.machinery
import importlib.util
import os
import struct
import sys
import types

import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")

_pkg = types.ModuleType("amstubV")
_pkg.__path__ = [PKG]
sys.modules["amstubV"] = _pkg
_c = types.ModuleType("amstubV.common")
_c.log = lambda *a, **k: None
sys.modules["amstubV.common"] = _c
_name = "amstubV.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)


def read_f32_wav(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", path
    pos = 12
    fmt = data = None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    tag, channels, rate, _bps, _align, bits = fmt
    assert tag == 3 and bits == 32, "非 float32 PCM: tag=%d bits=%d" % (tag, bits)
    x = np.frombuffer(data, dtype="<f4").astype(np.float64)
    return x.reshape(-1, channels).T, int(rate)   # (C, N)


for seg in (sys.argv[1:] or ["seg_01", "seg_02", "seg_03"]):
    path = os.path.join(RUN, seg + ".wav")
    if not os.path.exists(path):
        print("%s: 没有 WAV" % seg)
        continue
    wave, rate = read_f32_wav(path)
    hits = am.noise_bursts(wave, rate)
    note = am.noise_burst_note(hits, rate, duration_s=wave.shape[-1] / float(rate))
    print("%s: %d ch × %d @ %d Hz = %.3fs  peak %.3f"
          % (seg, wave.shape[0], wave.shape[-1], rate,
             wave.shape[-1] / float(rate), float(np.abs(wave).max())))
    print("   hits=%d -> %s\n" % (len(hits), note if note else "（无噪声爆）"))
    for h in hits:
        print("   %r" % h)
    print()
