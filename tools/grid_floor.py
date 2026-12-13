# -*- coding: utf-8 -*-
"""出厂网格判据缺一条**下限**：``y < 0.20`` 把近黑帧（淡入淡出、黑场）全收进来了。

起因：本轮把两段搞反了一次（``v2`` 是 12-07 的新片、``PROJECT_NAME_FIX3`` 是 12-06 的
基线），纠正标签后出厂判据显示新片"变差"很凶 —— 越过 1.45 的帧占比 2.4% → 25.5%。但
把新片 r 最大的 6 帧放大看（``tools/grid_flicker.py --dump``），**每一帧的最暗窗都落在
x=0 的画边**，且 r=2.29 那一帧（f000）整幅就是淡入的黑场。黑场里像素只有 0/1/2 这几个
码字，8bit 量化步长 1/255 就是"梯度"本身，边界/块内之比完全由量化噪声决定 —— 那不是
网格，是判据在没有信号的地方自己造数。

所以这里量三件事，一次把"素材更黑"和"网格更重"分开：

1. 每帧**近黑占比**（``y < 0.02``）—— 黑场/淡入淡出的直接证据；
2. **同一帧、同一判据**，只给暗部掩膜加下限 ``lo <= y < dark``，重算比值；
3. 两个口径各自的"越线帧占比"，以及越线帧与近黑帧的**重合度**。

下限版先用 ``lo=0`` 跑一遍**必须复现出厂数字**（否则是本探针写错了，不是引擎的问题）。

跑法（内嵌解释器，离线）::

    python tools/grid_floor.py <video> [...] --lo 0.02 --out bf13
"""
import argparse
import json
import math
import os
import re
import sys

import av
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astpull import pull  # noqa: E402

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "marquee_director", "engine.py")


def _env_passthrough(name, default, lo=None, hi=None):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


ns = pull(ENGINE, ("dark_grid_blocking", "_percentile"),
          base={"math": math, "torch": torch, "env_int": _env_passthrough,
                "env_float": _env_passthrough, "log": lambda *a: None})
MIN_PAIRS = int(ns.get("GRID_MIN_PAIRS", 200))   # 出厂同门槛，否则 lo=0 复现不出来


def luma_stack(path, count):
    ctn = av.open(path)
    out = []
    for fr in ctn.decode(ctn.streams.video[0]):
        a = torch.from_numpy(fr.to_ndarray(format="rgb24")).float() / 255.0
        out.append(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2])
        if len(out) >= count:
            break
    ctn.close()
    return torch.stack(out)


def ratio(y, grid, lo, hi):
    """出厂判据的下限版：``lo <= y < hi`` 的相邻对里，网格线相位均值 / 块内相位均值。

    与 :func:`engine.dark_grid_blocking` 同一套掩膜写法（纵向按行广播），差别只有下限。
    ``y`` = ``[H,W]`` 已在 0..1。
    """
    H, W = y.shape
    col_on = (torch.arange(1, W) % grid) == 0
    row_on = ((torch.arange(1, H) % grid) == 0).view(-1, 1)
    band = (y >= lo) & (y < hi)
    res = []
    for diff, mask, on in ((
            (y[1:, :] - y[:-1, :]).abs(), band[1:, :] & band[:-1, :], row_on),
            ((y[:, 1:] - y[:, :-1]).abs(), band[:, 1:] & band[:, :-1], col_on)):
        edge = diff[mask & on]
        inner = diff[mask & ~on]
        if edge.numel() < MIN_PAIRS or inner.numel() < MIN_PAIRS:
            res.append(float("nan"))
        else:
            res.append(float(edge.mean()) / max(float(inner.mean()), 1e-9))
    return res


def series(Y, grid, lo, hi):
    """逐帧比值，口径与出厂一致：**单轴样本不足只丢那一轴**，两轴都没有才算这帧没测。"""
    out = []
    for t in range(Y.shape[0]):
        vals = [x for x in ratio(Y[t], grid, lo, hi) if math.isfinite(x)]
        out.append(max(vals) if vals else float("nan"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--frames", type=int, default=294)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--dark", type=float, default=0.20)
    ap.add_argument("--lo", type=float, default=0.02, help="暗部下限（灰阶 0.02 ≈ 5/255）")
    ap.add_argument("--over", type=float, default=1.45)
    ap.add_argument("--out", default="bf13")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for v in a.videos:
        Y = luma_stack(v, a.frames)
        near = (Y < a.lo).float().mean((1, 2))          # 近黑占比
        # 出厂口径（无下限）逐帧，用本探针的 lo=0 复现，并与引擎整段值对一下
        s0 = torch.tensor(series(Y, a.grid, 0.0, a.dark))
        sl = torch.tensor(series(Y, a.grid, a.lo, a.dark))
        eng = ns["dark_grid_blocking"](
            torch.from_numpy((Y * 255).clamp(0, 255).numpy().astype("uint8")[..., None]
                             .repeat(3, -1)), series=True)
        # 出厂序列是 [(帧号, 比值)]，两轴分开；按帧号取较大者，才能和本探针逐帧对齐
        shipmap = {}
        for seq in (eng["x_series"], eng["y_series"]):
            for t, val in seq:
                shipmap[t] = max(shipmap.get(t, float("-inf")), val)
        ship = torch.tensor([shipmap.get(t, float("nan")) for t in range(Y.shape[0])])
        both = torch.isfinite(s0) & torch.isfinite(sl)
        print("== %s/%s  %d 帧" % (os.path.basename(os.path.dirname(v)),
                                   os.path.splitext(os.path.basename(v))[0], Y.shape[0]))
        print("   近黑占比（y<%.3f）: 全片 %.3f%%，>10%% 的帧 %d 个，>50%% 的帧 %d 个"
              % (a.lo, 100.0 * float(near.mean()), int((near > 0.10).sum()),
                 int((near > 0.50).sum())))
        print("   ★ 复现校验 lo=0 vs 出厂函数: 同帧中位 %.4f vs %.4f，最大偏差 %.4f"
              % (float(s0[both].median()), float(ship[both].median()),
                 float((s0[both] - ship[both]).abs().max())))
        for tag, s in (("无下限（出厂口径）", s0), ("加下限 y>=%.2f" % a.lo, sl)):
            ok = torch.isfinite(s)
            print("   %-18s: 中位 %.3f  p90 %.3f  最大 %.3f  越过 %.2f 的帧 %3d (%.1f%%)"
                  % (tag, float(s[ok].median()), float(s[ok].quantile(0.90)),
                     float(s[ok].max()), a.over, int((s > a.over).sum()),
                     100.0 * float((s > a.over).sum()) / max(int(ok.sum()), 1)))
        hi0 = torch.isfinite(s0) & (s0 > a.over)
        hil = torch.isfinite(sl) & (sl > a.over)
        blk = near > 0.10
        print("   越线帧里近黑帧占: 无下限 %d/%d   加下限 %d/%d"
              % (int((hi0 & blk).sum()), int(hi0.sum()), int((hil & blk).sum()), int(hil.sum())))
        print("   剔除近黑帧后越线占比: 无下限 %.1f%% → 加下限 %.1f%%"
              % (100.0 * float((hi0 & ~blk).sum()) / max(int((~blk).sum()), 1),
                 100.0 * float((hil & ~blk).sum()) / max(int((~blk).sum()), 1)))
        rows.append({"video": os.path.abspath(v),
                     "near_black_share": [round(float(x), 4) for x in near],
                     "r_nofloor": [None if not math.isfinite(float(x)) else round(float(x), 4)
                                   for x in s0],
                     "r_floor": [None if not math.isfinite(float(x)) else round(float(x), 4)
                                 for x in sl]})
    stem = re.sub(r"[^\w.-]+", "_", os.path.basename(a.videos[0]).split(".")[0])
    json.dump(rows, open(os.path.join(a.out, "grid_floor_%s.json" % stem), "w"),
              ensure_ascii=False, indent=1)
