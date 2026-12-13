# -*- coding: utf-8 -*-
"""网格的真实成分是**块电平差**还是**边界列凸起**？两种修法各量一遍再决定。

现场（2026-12-07，第 23 轮取证，`tools/grid_shape_probe.py`）：
* 96 帧暗部样本，块电平 ``|mean(块i)-mean(块i-1)|`` 横向 **4.47 灰阶**、纵向 4.21，
  而**块内**相邻列差只有 1.15 灰阶 —— 块与块之间的电平差是块内起伏的近 4 倍；
* 像素级的跨界/块内步长比却只有 1.40（不是 3.9）—— 说明解码器把块间电平差**抹开**到了
  块内（斜坡），边界上的真不连续只有 ~1.6 灰阶；
* 16x16 去均值残差模板（109,000 个暗块平均）留下 ±1.4 灰阶的**平稳杯形**（列均值
  两端 +1.41/+1.29、中间 −0.98）—— 这部分是相位锁定的核偏差，减掉它不碰内容。

所以候选修法有三条，必须各自量"压下去多少"与"伤到内容多少"：

``dc``    把每个块的电平向**块空间 3×3 中值**靠（中值天然保住直边：跨越真实边缘的块
          两侧各自就是自己那一侧的中值，不会被抹平），再按电平差上限与块内纹理两道闸收口；
``cup``   减去平稳的 16x16 残差模板（相位锁定、整段同一个数，所以不可能引入闪烁）；
``dc+tk`` 在 ``dc`` 之上先对**电平场**做时间中值 —— 专打静止区里每帧抖的电平（= 闪）。

评价用出厂同一把尺（``dark_grid_blocking`` / ``grid_ratio_jitter``），并且**必须**同时报
"亮部/细节区被改了多少灰阶"：只看比值会把"把整段糊平"也算成满分。

跑法（内嵌解释器，离线）::

    python tools/grid_dc_probe.py <video> [...] --frames 96
"""
import argparse
import os
import sys

import av
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CELL = 16


def rgb_frames(path, count):
    ctn = av.open(path)
    out = []
    for fr in ctn.decode(ctn.streams.video[0]):
        out.append(fr.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
        if len(out) >= count:
            break
    ctn.close()
    return np.stack(out)


def luma(A):
    return 0.299 * A[..., 0] + 0.587 * A[..., 1] + 0.114 * A[..., 2]


def tile(Y):
    """``[T,H,W] -> [T,nh,nw,16,16]``（横纵都整除：画布本就是 16 的倍数）。"""
    T, H, W = Y.shape
    return Y[:, : H // CELL * CELL, : W // CELL * CELL].reshape(
        T, H // CELL, CELL, W // CELL, CELL).transpose(0, 1, 3, 2, 4)


def untile(B):
    _, nh, nw = B.shape[:3]
    return B.transpose(0, 1, 3, 2, 4).reshape(B.shape[0], nh * CELL, nw * CELL)


def med3(X):
    """块空间 3x3 中值（四周复制边）。"""
    P = np.pad(X, ((0, 0), (1, 1), (1, 1)), mode="edge")
    st = np.lib.stride_tricks.sliding_window_view(P, (3, 3), axis=(1, 2))
    return np.median(st, axis=(-1, -2))


def temporal_med(X, k=1):
    """块空间的时间滑动中值（``k`` = 单侧帧数），首尾复制。"""
    T = X.shape[0]
    pad = np.pad(X, ((k, k), (0, 0), (0, 0)), mode="edge")
    return np.median(np.stack([pad[i:i + T] for i in range(2 * k + 1)]), axis=0)


def block_stats(Y):
    B = tile(Y)
    dc = B.mean((-1, -2))
    texture = np.maximum(np.abs(np.diff(B, axis=3)).mean((-1, -2)),
                         np.abs(np.diff(B, axis=4)).mean((-1, -2)))
    return B, dc, texture


def cup_template(Y, dark, lo=0.004):
    """暗块去掉自身均值后的平均残差形状（平稳、相位锁定）。"""
    B = tile(Y)
    dc = B.mean((-1, -2))
    m = (dc < dark) & (dc > lo)
    return (B - dc[..., None, None])[m].mean(0) if int(m.sum()) else np.zeros(
        (CELL, CELL), np.float32)


def dc_shift(chan, gate, cap, tk=0):
    """单通道的块电平修正：向块空间 3×3 中值靠，超过 ``cap`` 的当作内容放过。"""
    B = tile(chan)
    dc = B.mean((-1, -2))
    ref = temporal_med(dc, k=tk) if tk else dc
    raw = med3(ref) - ref
    shift = np.where(np.abs(raw) <= cap, raw, 0.0)
    return untile(B + np.where(gate, shift, 0.0)[..., None, None])


def apply_dc(A, Y, cap, tex_max, dark, tk=0, still=0.0):
    """三通道各自按自己的块电平修正，但**共用亮度侧的闸门**（不破坏色度关系）。"""
    _, dc_y, tex_y = block_stats(Y)
    gate = (tex_y <= tex_max) & (dc_y < dark)
    if still:
        gate = gate & (np.abs(dc_y - temporal_med(dc_y, k=1)) <= still)
    out = np.empty_like(A)
    for c in range(3):
        out[..., c] = dc_shift(A[..., c], gate, cap, tk)
    return out


def measure(ns, A):
    m = ns["dark_grid_blocking"](torch.from_numpy(A), series=True)
    return m, ns["grid_ratio_jitter"](m)


def detail_damage(A0, A1, dark):
    """按亮度分带报"被改了多少灰阶"—— 只看比值会把整段糊平也算成满分。"""
    y0 = luma(A0)
    d = np.abs(A0 - A1).mean(-1) * 255.0
    return (float(d[y0 < dark].mean()), float(d[y0 >= dark].mean()),
            float(d[y0 >= 0.5].mean()), float((d > 0.5).mean()))


if __name__ == "__main__":
    import math
    import torch

    from astpull import pull
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--frames", type=int, default=96)
    ap.add_argument("--dark", type=float, default=0.20)
    a = ap.parse_args()
    eng = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "marquee_director", "engine.py")
    ns = pull(eng, ("dark_grid_blocking", "grid_ratio_jitter"),
              base={"torch": torch, "math": math,
                    "env_int": lambda n, d, lo=None, hi=None: d,
                    "env_float": lambda n, d, lo=None, hi=None: d,
                    "log": lambda *x: None})
    for v in a.videos:
        A = rgb_frames(v, a.frames)
        Y = luma(A)
        m0, j0 = measure(ns, A)
        print("== %s/%s  (%d 帧)" % (os.path.basename(os.path.dirname(v)),
                                     os.path.basename(v), A.shape[0]))
        print("  原始 横 %.3f 纵 %.3f 峰 %.3f |Δr| %.4f 越线 %.0f%%  暗部占比 %.3f"
              % (m0["x_median"], m0["y_median"], m0["max"], j0["median"],
                 100 * j0["share_over"], float((Y < a.dark).mean())))
        tpl = cup_template(Y, a.dark)
        print("  杯形模板 列均值 %s | 幅度 %.2f 灰阶"
              % (" ".join("%+.2f" % (255 * c) for c in tpl.mean(1)),
                 255 * (tpl.max() - tpl.min())))
        for cap in (4.0, 8.0, 14.0):
            for tex in (4.0, 8.0):
                A1 = apply_dc(A, Y, cap=cap / 255, tex_max=tex / 255, dark=a.dark)
                m1, j1 = measure(ns, A1)
                dm = detail_damage(A, A1, a.dark)
                print("    dc cap=%4.1f tex=%3.1f → 横 %.3f 纵 %.3f 峰 %.3f |Δr| %.4f "
                      "越线 %.0f%% | 改动 暗 %.2f 亮 %.2f 高光 %.2f, >0.5灰阶 %.1f%%"
                      % (cap, tex, m1["x_median"], m1["y_median"], m1["max"], j1["median"],
                         100 * j1["share_over"], dm[0], dm[1], dm[2], 100 * dm[3]))
        for tk in (1, 2):
            A1 = apply_dc(A, Y, cap=8.0 / 255, tex_max=8.0 / 255, dark=a.dark,
                          tk=tk, still=2.0 / 255)
            m1, j1 = measure(ns, A1)
            dm = detail_damage(A, A1, a.dark)
            print("    dc+时间 tk=%d 静止闸 → 横 %.3f 纵 %.3f 峰 %.3f |Δr| %.4f 越线 %.0f%%"
                  " | 改动 暗 %.2f 亮 %.2f"
                  % (tk, m1["x_median"], m1["y_median"], m1["max"], j1["median"],
                     100 * j1["share_over"], dm[0], dm[1]))
        full = untile(np.broadcast_to(tpl, tile(Y).shape))
        A2 = np.clip(A - full[..., None], 0.0, 1.0)
        m2, j2 = measure(ns, A2)
        dm = detail_damage(A, A2, a.dark)
        print("    cup 只减杯形 → 横 %.3f 纵 %.3f 峰 %.3f |Δr| %.4f | 改动 暗 %.2f 亮 %.2f 灰阶"
              % (m2["x_median"], m2["y_median"], m2["max"], j2["median"], dm[0], dm[1]))
