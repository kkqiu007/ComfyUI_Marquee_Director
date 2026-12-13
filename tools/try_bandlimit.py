# -*- coding: utf-8 -*-
"""实验（只读，不改包）：一道末端带限能不能真的把近奈奎斯特毛刺判掉，代价多大。

起因：19.4 已经证明爆音是**内容 + 种子**决定的，同种子重渲洗不掉，而"换种子重渲"要烧
15--25 分钟显卡且结果未知。剩下的唯一可能便宜的办法是在母带链末端把那一频段压掉 ——
但本包的纪律是**绝不拿滤波/插值伪造修复**，所以这事必须先量两件事再谈要不要做：

1. **有没有效**：带限之后 ``noise_bursts`` 的命中还在不在（判据三条同时才算命中）；
2. **代价有多大**：节目内容本身损失了多少 —— 分段 WAV 实测 >8 kHz 占比中位 0.000、
   p95 0.02，也就是说正常内容几乎没有那个频段的东西；但"几乎没有"不等于"没有"，
   要给出各频段改动前后的真实能量对比，别拿感觉当依据。

跑法::

    python tools/try_bandlimit.py seg_01 seg_02
"""
import importlib.machinery
import importlib.util
import os
import struct
import sys
import types

import numpy as np
from scipy.signal import butter, filtfilt, welch

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")

_pkg = types.ModuleType("amstubBL")
_pkg.__path__ = [PKG]
sys.modules["amstubBL"] = _pkg
_c = types.ModuleType("amstubBL.common")
_c.log = lambda *a, **k: None
sys.modules["amstubBL.common"] = _c
_name = "amstubBL.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)


def read_wav(path):
    with open(path, "rb") as f:
        blob = f.read()
    i, fmt, data = 12, None, None
    while i + 8 <= len(blob):
        cid = blob[i:i + 4]
        csz = struct.unpack_from("<I", blob, i + 4)[0]
        body = blob[i + 8:i + 8 + csz]
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body, 0)
        elif cid == b"data":
            data = body
        i += 8 + csz + (csz & 1)
    tag, nch, rate, _bps, _al, bps = fmt
    assert tag == 3 and bps == 32, "expected packed float32, got %r" % (fmt,)
    return np.frombuffer(data, dtype="<f4").astype(np.float64).reshape(-1, nch).T.copy(), int(rate)


BANDS = [(0, 4000), (4000, 8000), (8000, 12000), (12000, 16000)]


def band_energy(x, rate):
    f, p = welch(x, fs=rate, nperseg=4096)
    return [float(p[(f >= a) & (f < b)].sum()) for a, b in BANDS]


def fmt_hits(hits):
    return [(round(h["start"], 3), round(h["end"], 3), round(h["peak"], 2),
             round(h["hf_share"], 2)) for h in hits]


for name in sys.argv[1:] or ["seg_02"]:
    p = os.path.join(RUN, name + ".wav")
    if not os.path.isfile(p):
        print("%s: 没有文件" % name)
        continue
    x, rate = read_wav(p)
    print("\n======== %s  %s @ %dHz" % (name, x.shape, rate))
    before = am.noise_bursts(x, rate)
    print("  带限前命中:", fmt_hits(before))
    total0 = band_energy(x.mean(axis=0), rate)
    for cut in (12000.0, 10000.0, 14000.0):
        b, a = butter(8, cut / (rate / 2.0), btype="low")
        y = np.stack([filtfilt(b, a, ch) for ch in x])
        after = am.noise_bursts(y, rate)
        err = x - y
        rel = float(np.sqrt((err ** 2).mean()) / np.sqrt((x ** 2).mean())) * 100.0
        total1 = band_energy(y.mean(axis=0), rate)
        lost = ["%s: %.3f%%" % ("%d-%dk" % (BANDS[i][0] // 1000, BANDS[i][1] // 1000),
                                100.0 * (1.0 - total1[i] / total0[i]) if total0[i] else 0.0)
                for i in range(len(BANDS))]
        print("  低通 %.0fHz → 命中 %d 处 %s | 全信号改动 %.3f%% RMS | 各频段能量损失 %s"
              % (cut, len(after), fmt_hits(after), rel, ", ".join(lost)))
