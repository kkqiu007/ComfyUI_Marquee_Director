# -*- coding: utf-8 -*-
"""给噪声爆判据补一个**该不该报**的量：局部突出度（peak ÷ 窗外邻域 RMS）。

为什么要量：2026-12-05 逐样本看被点名的五个爆窗，形状是两类完全不同的东西 ——

    seg_01 5.270s   peak 0.545  峰值/邻域RMS **4.3**   样本 +0.362 +0.086 **-0.545** +0.050
    seg_01 7.805s   peak 0.508  峰值/邻域RMS **3.2**   峰值两侧 1 个样本就塌到 0.00--0.11
    seg_03 4.790s   peak 0.281  峰值/邻域RMS **1.6**
    seg_03 7.990s   peak 0.231  峰值/邻域RMS **1.3**   周围样本量级 0.00--0.08，翻 Rate 0.52
    seg_03 8.595s   peak 0.193  峰值/邻域RMS **1.0**

前两个是孤立冲击（±1 样本交替、比邻域响 3--4 倍）= 听感上的"啪"。后三个的峰值
**只有邻域的 1--1.6 倍**，也就是"正在说的一段齿音里高频占比高" —— 判据现在只看
「窗口能量 60% 以上压在 8 kHz 外 + 符号翻转 >40% + 峰值 ≥0.02」，那三条齿音全中。
报出来人按图去听，听到的是一句正常的"是不是"，于是整个质检的可信度就没了。

这一步先把**分布**量出来（真实素材，逐声道，不混音：v33 已知单侧毛刺会被混音削半），
再决定门槛。门槛必须同时说清"漏掉了什么"。
"""
import importlib.machinery
import importlib.util
import json
import os
import sys
import types

import numpy as np

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from nyquist_energy import RUN, read_wav        # noqa: E402

_pkg = types.ModuleType("amprobe")
_pkg.__path__ = [os.path.join(PROJ, "marquee_director")]
sys.modules["amprobe"] = _pkg
_ld = importlib.machinery.SourceFileLoader(
    "amprobe.audio_master",
    os.path.join(PROJ, "marquee_director", "audio_master.py"))
am = importlib.util.module_from_spec(importlib.util.spec_from_loader(
    "amprobe.audio_master", _ld))
sys.modules["amprobe.audio_master"] = am
_ld.exec_module(am)

NEIGHBOR = 0.15          # ±150 ms 邻域，去掉被判据点到的窗口本身


def prominence(x, rate, start, end):
    """爆窗峰值 ÷ 邻域 RMS（邻域 = 窗两侧各 150ms，扣掉窗本身）。"""
    a, b = int(round(start * rate)), int(round(end * rate))
    lo, hi = max(0, a - int(NEIGHBOR * rate)), min(len(x), b + int(NEIGHBOR * rate))
    left = x[lo:a]
    right = x[b:hi]
    pool = np.concatenate([left, right])
    rms = float(np.sqrt(np.mean(pool ** 2))) if pool.size else 0.0
    peak = float(np.abs(x[a:b]).max()) if b > a else 0.0
    local_rms = float(np.sqrt(np.mean(x[a:b] ** 2))) if b > a else 0.0
    return peak, rms, (peak / rms if rms > 1e-9 else float("inf")), \
        (local_rms / rms if rms > 1e-9 else float("inf"))


def main():
    man = json.load(open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    rows = []
    for seg in ("seg_01", "seg_02", "seg_03", "seg_04", "seg_05"):
        path = os.path.join(RUN, seg + ".wav")
        if not os.path.exists(path):
            print("%s 未落盘" % seg)
            continue
        mono2, rate, _ = read_wav(path)          # (samples, channels)
        wav = mono2.T                            # ★ noise_bursts 吃 (channels, samples)
        hits = am.noise_bursts(wav, rate)
        print("\n== %s  %d Hz  %.2fs  判据命中 %d 处（对照：插件日志对同一份 WAV"
              "报过 seg_01 1 处 / seg_03 2 处）" % (
                  seg, rate, wav.shape[1] / float(rate), len(hits)))
        assert wav.shape[0] in (1, 2), "声道轴放错了：%r" % (wav.shape,)
        for h in hits:
            st, en = float(h["start"]), float(h["end"])      # ★ 已是秒，别再除采样率
            chans = h.get("channels") or list(range(wav.shape[0]))
            best = None
            for ch in chans:
                p, rms, prom, boost = prominence(wav[ch], rate, st, en)
                if best is None or prom < best[2]:      # 取最"不像爆"的那条腿
                    best = (p, rms, prom, boost, ch)
            p, rms, prom, boost, ch = best
            print("   %.3f--%.3fs  peak %.3f  邻域RMS %.3f  突出度 %5.2f  窗内RMS/邻域 %5.2f"
                  "  ch=%s 高频 %.0f%%  翻转 %.2f  声道 %s" % (
                      st, en, p, rms, prom, boost, ch,
                      100.0 * h.get("hf_share", 0.0), 100.0 * h.get("flip_rate", 0.0),
                      h.get("channels")))
            rows.append((seg, st, p, rms, prom, boost, h))
    print("\n==== 按突出度排序（低=更像齿音/正常内容，高=孤立冲击）====")
    for seg, st, p, rms, prom, boost, h in sorted(rows, key=lambda r: r[4]):
        print("   %5.2f  %s @%.3fs  peak %.3f  窗内RMS/邻域 %.2f  高频 %.0f%%" % (
            prom, seg, st, p, boost, 100.0 * h.get("hf_share", 0.0)))
    print("\n   候选门槛 2.5 → 报 %d / %d 处" % (
        sum(1 for r in rows if r[4] >= 2.5), len(rows)))
    print("   候选门槛 2.0 → 报 %d / %d 处" % (
        sum(1 for r in rows if r[4] >= 2.0), len(rows)))
    print("   候选门槛 3.0 → 报 %d / %d 处" % (
        sum(1 for r in rows if r[4] >= 3.0), len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
