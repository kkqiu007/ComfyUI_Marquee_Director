# -*- coding: utf-8 -*-
"""落盘 WAV 的**混音口径**爆音峰值 —— 专门用来和 §18 记的旧数对照。

§18 那两行（3.510~3.540 peak 0.266 / 3.940~4.010 peak 0.276）是"先混音"的老口径量出来的，
本轮探针换成逐声道后打印的是单腿峰值（0.28/0.30）。口径不同就没法判断"是不是复现"，
所以这里把同一颗种子重渲出来的 seg_02 用**老口径带峰值**再量一遍，与 §18 的数对齐。

跑法::

    python tools/mix_peaks.py seg_01 seg_02
"""
import importlib.machinery
import importlib.util
import os
import struct
import sys
import types

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")

_pkg = types.ModuleType("amstubMIX")
_pkg.__path__ = [PKG]
sys.modules["amstubMIX"] = _pkg
_c = types.ModuleType("amstubMIX.common")
_c.log = lambda *a, **k: None
sys.modules["amstubMIX.common"] = _c
_name = "amstubMIX.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402


def read_wav(path):
    """手工解 RIFF，返回 (float64 (2, N), rate)。分段 WAV 是 packed float32/tag 3。"""
    with open(path, "rb") as f:
        blob = f.read()
    assert blob[:4] == b"RIFF" and blob[8:12] == b"WAVE", "not a wav"
    i = 12
    fmt = None
    data = None
    while i + 8 <= len(blob):
        cid = blob[i:i + 4]
        csz = struct.unpack_from("<I", blob, i + 4)[0]
        body = blob[i + 8:i + 8 + csz]
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body, 0)
        elif cid == b"data":
            data = body
        i += 8 + csz + (csz & 1)
    tag, nch, rate, _bps, _align, bps = fmt
    assert tag == 3 and bps == 32, "expected float32 tag 3, got %r" % (fmt,)
    x = np.frombuffer(data, dtype="<f4").astype(np.float64)
    return x.reshape(-1, nch).T.copy(), int(rate)


for name in sys.argv[1:] or ["seg_01", "seg_02"]:
    p = os.path.join(RUN, name + ".wav")
    if not os.path.isfile(p):
        print("%s: 没有这个文件" % name)
        continue
    x, rate = read_wav(p)
    mono = x.mean(axis=0)
    hits = am.noise_bursts(mono, rate)      # 传 1-D = 就是 §18 那个口径
    print("%s: %ds @ %dHz  混音口径 %d 处" % (name, int(mono.size / rate), rate, len(hits)))
    for h in hits:
        print("   %s~%ss peak %.3f hf %.3f flip %.3f rms %.1f dBFS" % (
            "%.3f" % h["start"], "%.3f" % h["end"], h["peak"],
            h["hf_share"], h["flip_rate"], h["rms_dbfs"]))
