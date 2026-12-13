# -*- coding: utf-8 -*-
"""尾巴对齐诊断：corr 只有 0.67，说明尾巴不是成片末尾那 1.625 s 的"只改电平"版本。

要么是**时间错位**（取窗位置不同），要么是**真内容不同**（比如尾巴来自裁剪前的解码原稿）。
用归一化互相关在整段里搜最佳滞后，能一刀切开这两种可能。

跑法::

    python tools/tail_alignment.py seg_01 seg_02
"""
import os
import struct
import sys

import numpy as np

RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")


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
    tag, nch, rate = fmt[0], fmt[1], fmt[3]
    assert tag == 3, "expected packed float32, got tag %d" % tag
    return np.frombuffer(data, dtype="<f4").astype(np.float64).reshape(-1, nch).T.copy(), int(rate)


def ncc_window(seg, tail):
    """在整段里滑动尾巴，返回 (最佳相关, 最佳起点对应的时间).

    用 FFT：直接 np.correlate 在 392000×52000 上是 2e10 次乘法，跑不完。
    """
    from scipy.signal import fftconvolve

    n = len(tail)
    if len(seg) <= n:
        return float("nan"), 0
    r = fftconvolve(seg, tail[::-1], mode="full")[n - 1:n - 1 + (len(seg) - n + 1)]
    cs = np.concatenate(([0.0], np.cumsum(seg ** 2)))
    e = cs[n:len(seg) + 1] - cs[:len(seg) - n + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = r / np.maximum(np.sqrt(e) * float(np.sqrt((tail ** 2).sum())), 1e-12)
    k = int(np.nanargmax(c))
    return float(c[k]), k


for name in sys.argv[1:] or ["seg_01", "seg_02"]:
    seg, rate = read_wav(os.path.join(RUN, name + ".wav"))
    tail, _ = read_wav(os.path.join(RUN, name + ".tail.wav"))
    n = tail.shape[1]
    print("\n======== %s  tail %ds" % (name, n / rate))
    print("  tail 满刻度(|x|>=0.999)样本: ch0 %d  ch1 %d   占比 %.4f%%"
          % (int((np.abs(tail[0]) >= 0.999).sum()), int((np.abs(tail[1]) >= 0.999).sum()),
             100.0 * float((np.abs(tail) >= 0.999).mean())))
    print("  seg  满刻度样本: %d" % int((np.abs(seg) >= 0.999).sum()))
    for ch in range(2):
        best, off = ncc_window(seg[ch], tail[ch])
        tail_start = seg.shape[1] - n
        direct = float(np.corrcoef(seg[ch][-n:], tail[ch])[0, 1])
        print("  ch%d 直接对齐 corr %.4f | 整段搜最佳 corr %.4f @%d (%.3fs)，"
              "距段末偏移 %+.3fs" % (ch, direct, best, off, off / rate,
                                    (off - tail_start) / rate))
        if ch == 0:
            print("  tail 起止 %d..%d -> 对应段内 %.3f..%.3fs（段总长 %.3fs）"
                  % (tail_start, seg.shape[1], tail_start / rate,
                     seg.shape[1] / rate, seg.shape[1] / rate))
    # 尾巴的频谱形状 vs 段末：高频占比是否一致（母带的高通/shaping 会改形状）
    for label, arr in (("段末", seg[:, -n:]), ("尾巴", tail)):
        f = np.fft.rfftfreq(n, 1.0 / rate)
        p = np.abs(np.fft.rfft(arr[0])) ** 2
        tot = p.sum()
        print("  %s 高频(>8k)占比 %.1f%%  rms %.3f  peak %.3f"
              % (label, 100.0 * p[f > 8000].sum() / max(tot, 1e-12),
                 float(np.sqrt((arr ** 2).mean())), float(np.abs(arr).max())))
