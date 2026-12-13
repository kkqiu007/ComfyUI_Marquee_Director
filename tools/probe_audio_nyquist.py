# -*- coding: utf-8 -*-
"""只读：把「近奈奎斯特噪声爆」从「正常响的瞬态」里分出来（爆音取证）。

上一轮量到成片里有 29 处 |Δ|>=0.3 的事件，但它们不是同一种东西：

* **近奈奎斯特噪声爆**（真正的爆音）：窗口能量集中在 8~16 kHz，且几乎每个样本
  换一次符号。实测 4.585 s 那处 8~12 kHz 占 76%、64 样本里 39 次符号翻转。
* **正常响的瞬态**（鼓、门、兵器）：能量随频率单调下降（1/f 形状），符号翻转少。
  实测 seg_05 的 20 个事件大多是这一类。

判据只用两个无量纲量，不依赖绝对响度：
    band_share = 6 kHz 以上能量占窗口能量的比例
    flip_rate  = 窗口内相邻样本符号翻转的比例（正弦在 fs/4 时约 0.5）
两个都高才判为噪声爆。跑法：

    PYTHONIOENCODING=utf-8 python_embeded/python.exe tools/probe_audio_nyquist.py <video|wav> [...]
"""
from __future__ import annotations

import sys

import av
import numpy as np

JUMP = 0.30          # 相邻样本跳变阈值（沿用前几轮的口径）
GAP_MS = 40.0        # 事件归并间隔
BAND_HZ = 6000.0     # 「高频带」下沿
SHARE_MIN = 0.50     # 高频带能量占比下限
FLIP_MIN = 0.45      # 符号翻转率下限
WIN_MS = 20.0        # 频谱窗口（事件两侧各扩一半）


def decode(path):
    with av.open(path) as box:
        st = box.streams.audio[0]
        sr, ch = int(st.rate), int(st.channels)
        chunks = []
        for fr in box.decode(st):
            arr = fr.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.shape[0] == ch and arr.shape[1] != ch:
                arr = arr.T
            chunks.append(arr.reshape(-1, ch).astype(np.float32))
    x = np.concatenate(chunks, axis=0)
    # 整数 PCM（s16/s32）必须先归一化，否则 |Δ|>=0.3 的判据会把整条轨当成一个事件
    if np.abs(x).max() > 4.0:
        x = x / 32768.0
    return x.mean(axis=1), sr


def events(mono, sr):
    d = np.abs(np.diff(mono))
    idx = np.nonzero(d >= JUMP)[0]
    if idx.size == 0:
        return []
    gap = int(sr * GAP_MS / 1000.0)
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return out


def metrics(mono, sr, a, b):
    half = int(sr * WIN_MS / 1000.0 / 2.0)
    lo, hi = max(0, a - half), min(mono.size, b + half)
    seg = mono[lo:hi]
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    f = np.fft.rfftfreq(seg.size, 1.0 / sr)
    tot = float(spec.sum()) or 1e-12
    share = float(spec[f >= BAND_HZ].sum()) / tot
    core = mono[a:b + 1]
    flips = float((np.diff(np.sign(core)) != 0).mean()) if core.size > 1 else 0.0
    return share, flips, float(np.abs(seg).max())


def main():
    for path in sys.argv[1:]:
        mono, sr = decode(path)
        ev = events(mono, sr)
        nyq, loud = [], []
        for a, b in ev:
            share, flips, peak = metrics(mono, sr, a, b)
            row = {"t": round(a / sr, 3), "dur_ms": round((b - a) * 1000.0 / sr, 1),
                   "share": round(share, 3), "flips": round(flips, 3),
                   "peak": round(peak, 3)}
            (nyq if share >= SHARE_MIN and flips >= FLIP_MIN else loud).append(row)
        print("== %s  sr=%d  dur=%.2fs  事件 %d = 近奈奎斯特爆 %d / 其它响瞬态 %d" % (
            path.split("\\")[-1], sr, mono.size / sr, len(ev), len(nyq), len(loud)))
        for row in nyq:
            print("   爆  t=%7.3f  %5.1fms  高频占比 %.2f  翻转率 %.2f  峰值 %.3f" % (
                row["t"], row["dur_ms"], row["share"], row["flips"], row["peak"]))
        for row in loud[:6]:
            print("   瞬  t=%7.3f  %5.1fms  高频占比 %.2f  翻转率 %.2f  峰值 %.3f" % (
                row["t"], row["dur_ms"], row["share"], row["flips"], row["peak"]))


if __name__ == "__main__":
    main()
