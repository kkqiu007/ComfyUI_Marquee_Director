# -*- coding: utf-8 -*-
"""同一套判据量三份素材 + 逐窗口明细，查清「成片口径」到底测对了没有。

2026-12-05 实测（FIX3，seg_01/seg_02）：

    母带前（日志）      seg_01 2 处 / seg_02 2 处
    落盘 WAV（v34 口径） seg_01 **0 处** / seg_02 **0 处**
    mp4 里的 AAC（没人测）seg_01 1 处 / seg_02 2 处

判据的峰值门槛只有 0.02，真正决定命中与否的是 **高频占比 > 60%** 和
**翻转率 > 40%**。母带的 shaping 把占比压到 60% 以下，AAC 编码又把近奈奎斯特的
量化噪声填回去 —— 于是"落盘 WAV 干净"和"用户听到的 mp4 有毛刺"同时成立。
逐窗口把 peak / hf_share / flip 三个数打出来，才能确认是编码回填而不是我读错了文件。

跑法::

    python tools/window_compare.py seg_01 seg_02
"""
import os
import struct
import sys

import av
import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
import importlib.machinery  # noqa: E402
import importlib.util  # noqa: E402
import types  # noqa: E402

_p = types.ModuleType("amstub36")
_p.__path__ = [PKG]
sys.modules["amstub36"] = _p
_nm = "amstub36.audio_master"
_ld = importlib.machinery.SourceFileLoader(_nm, os.path.join(PKG, "audio_master.py"))
am = importlib.util.module_from_spec(importlib.util.spec_from_loader(_nm, _ld))
sys.modules[_nm] = am
_ld.exec_module(am)

WINDOWS = {"seg_01": [(5.26, 5.28), (7.79, 7.82)],
           "seg_02": [(3.50, 3.55), (3.93, 4.01)]}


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
    return (np.frombuffer(data, dtype="<f4").astype(np.float64)
            .reshape(-1, fmt[1]).T.copy(), int(fmt[2]))


def decode_mp4_audio(path):
    c = av.open(path)
    st = c.streams.audio[0]
    ch = [np.asarray(f.to_ndarray(), dtype=np.float64) for f in c.decode(st)]
    c.close()
    x = np.concatenate(ch, axis=1)
    return (x if x.ndim == 2 else x[None]), int(float(st.rate))


def win_stats(wave, rate, t0, t1):
    """覆盖 [t0,t1] 的那些 20 ms 窗里，取 peak / 高频占比 / 翻转率的最大值。

    逐字照抄 ``_bursts_1d`` 的算法（hanning 窗、``freqs >= hf_hz``、朴素符号翻转），
    这样这里打的"←命中"才和真判据同一个意思。
    """
    win = int(round(am.BURST_WINDOW_MS * rate / 1000.0))
    hop = int(round(am.BURST_HOP_MS * rate / 1000.0))
    a = max(0, int(t0 * rate) - win)
    b = min(wave.shape[1], int(t1 * rate) + win)
    out = []
    for label, arr in (("L", wave[0]), ("R", wave[1] if wave.shape[0] > 1 else wave[0]),
                       ("mix", wave.mean(axis=0))):
        idx = [k for k in range(a, b, hop) if k + win <= len(arr)]
        if not idx:
            out.append((label, 0.0, 0.0, 0.0))
            continue
        frames = arr[np.asarray(idx)[:, None] + np.arange(win)[None, :]]
        peak = float(np.abs(frames).max())
        spec = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) ** 2
        freqs = np.fft.rfftfreq(win, 1.0 / rate)
        tot = spec.sum(axis=1)
        share = np.where(tot > 0, spec[:, freqs >= am.BURST_HF_HZ].sum(axis=1) / tot, 0.0)
        flip = (np.diff(np.signbit(frames), axis=1) != 0).mean(axis=1)
        out.append((label, peak, float(share.max()), float(flip.max())))
    return out


for name in WINDOWS:
    wav_p, mp4_p = os.path.join(RUN, name + ".wav"), os.path.join(RUN, name + ".mp4")
    if not os.path.isfile(wav_p):
        continue
    w, rw = read_wav(wav_p)
    a, ra = decode_mp4_audio(mp4_p)
    print("\n======== %s  wav %s@%d  aac %s@%d" % (name, w.shape, rw, a.shape, ra))
    print("  判据门槛: peak>=%.3f  hf_share>%.0f%%  flip>%.0f%%" %
          (am.BURST_MIN_PEAK, am.BURST_HF_SHARE * 100, am.BURST_FLIP_RATE * 100))
    for t0, t1 in WINDOWS[name]:
        # 取 ±0.01 s 余量，判据是 20 ms 窗，边界差一窗就会漏
        print("  窗口 %.3f~%.3fs" % (t0, t1))
        for tag, wave, rate in (("WAV ", w, rw), ("AAC ", a, ra)):
            hits = am.noise_bursts(wave, rate)
            inhits = [h for h in hits if h["end"] >= t0 - 0.03 and h["start"] <= t1 + 0.03]
            lab = ",".join("%s p%.3f hf%d%% fl%d%%%s" %
                           (l, pk, hs * 100, fr * 100,
                            "  ←命中" if (pk >= am.BURST_MIN_PEAK and hs > am.BURST_HF_SHARE
                                        and fr > am.BURST_FLIP_RATE) else "")
                           for l, pk, hs, fr in win_stats(wave, rate, t0 - 0.01, t1 + 0.01))
            print("    %s 全段 %d 处，本窗命中 %d 处 | %s" %
                  (tag, len(hits), len(inhits), lab))
