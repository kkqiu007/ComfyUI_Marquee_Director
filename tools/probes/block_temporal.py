# -*- coding: utf-8 -*-
"""把**帧间差的能量**按像素相位（``x mod 16`` / ``y mod 16``）摊开 —— 直接问"闪的是不是网格"。

为什么换到这个量：本轮已经排掉两条路。

* `tools/grid_flicker.py`（出厂网格判据，逐帧）：FIX3 比已验收的 v2 **更好**
  —— r>1.45 的帧 2.4% vs 25.5%，|Δr| 中位 0.031 vs 0.050；
* `tools/block_blink.py`（块电平 + 平稳门槛）：两段都是 **0** 个反号闪烁的孤立方块，
  FIX3 全片只有 7 个"邻域平坦却独出去 ≥6 灰阶"的常驻块（最大 7.7 灰阶，肉眼级以下）。

也就是说**块电平（DC）里没有用户看到的东西**。那剩下的可能是"保均值"的花屏：块电平一
样、块**内部**的纹理/高频在两帧之间换了一套 —— DC 判据对它完全不敏感。

于是不再绕，直接量帧间差本身：

    d[t] = |Y[t] − Y[t−1]|（灰阶）

如果画面在闪的是 **16px 方块**，``d`` 的能量必然**锁在网格相位上**（相位 0 与 15 那两列
显著高于块内相位 1..14）。如果是内容运动/颗粒噪声，相位分布是平的。所以

    peak = max(d 能量按相位) / mean(d 能量按相位)

这一个数就分得开"网格在闪"和"画面在动"，而且它对**保均值的块内花屏**同样敏感（那种花
屏的差值正好铺满整块，相位分布仍然平 —— 所以同时报**块级**的离群计数补另一头）。

再配一条**静态镜头过滤**：只统计全帧中位帧间差低于 ``--still`` 的帧。运动大的帧里内容
边缘到处在动，相位分布会被抹平，那是物理原因，不是图像变好了。

跑法（内嵌解释器，离线）::

    python tools/block_temporal.py <video> [...] --frames 294 --out bf11
"""
import argparse
import json
import os
import re

import av
import numpy as np

CELL = 16


def luma(path, count):
    ctn = av.open(path)
    out = []
    for fr in ctn.decode(ctn.streams.video[0]):
        out.append(fr.to_ndarray(format="gray").astype(np.float32))
        if len(out) >= count:
            break
    ctn.close()
    return np.stack(out)


def phase_energy(d, axis):
    """沿 ``axis`` 方向把帧间差能量按 ``mod 16`` 相位累加 → ``[16]``（已归一到均值 1）。"""
    T, H, W = d.shape
    if axis == 1:
        e = d[:, :H, :W // CELL * CELL].reshape(T, H, W // CELL, CELL).sum((0, 1, 2))
    else:
        e = d[:, :H // CELL * CELL, :W].reshape(T, H // CELL, CELL, W).sum((0, 1, 3))
    return e / max(float(e.mean()), 1e-9)


def block_energy(d):
    """块空间帧间差能量 ``[T,nh,nw]``（灰阶均值）。"""
    T, H, W = d.shape
    nh, nw = H // CELL, W // CELL
    return d[:, : nh * CELL, : nw * CELL].reshape(
        T, nh, CELL, nw, CELL).transpose(0, 1, 3, 2, 4).mean((-1, -2))


def dump(A, marks, out_dir, stem, ctx=2, zoom=6, keep=6):
    from PIL import Image, ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for (t, h, w, e) in marks[:keep]:
        y0, y1 = max(0, (h - ctx) * CELL), min(A.shape[1], (h + ctx + 1) * CELL)
        x0, x1 = max(0, (w - ctx) * CELL), min(A.shape[2], (w + ctx + 1) * CELL)
        bx, by = (w * CELL - x0) * zoom, (h * CELL - y0) * zoom
        ims = []
        for tp in (t - 1, t):
            crop = Image.fromarray(np.clip(A[tp, y0:y1, x0:x1], 0, 255).astype("uint8")) \
                .convert("RGB").resize(((x1 - x0) * zoom, (y1 - y0) * zoom), Image.NEAREST)
            ImageDraw.Draw(crop).rectangle(
                [bx + 1, by + 1, bx + CELL * zoom - 2, by + CELL * zoom - 2],
                outline=(0, 255, 0), width=3)
            ims.append(crop)
        prev, cur = ims
        canvas = Image.new("RGB", (cur.width * 2 + 8, cur.height), (255, 0, 0))
        canvas.paste(prev, (0, 0))
        canvas.paste(cur, (cur.width + 8, 0))
        n = "%s_f%03d_r%d_c%d_d%.1f.png" % (stem, t, h, w, e)
        canvas.save(os.path.join(out_dir, n))
        names.append(n)
    return out_dir, names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--frames", type=int, default=294)
    ap.add_argument("--still", type=float, default=3.0,
                    help="静态帧门槛：全帧中位帧间差（灰阶）低于它才计入相位统计")
    ap.add_argument("--out", default="bf11")
    ap.add_argument("--crops", type=int, default=6)
    a = ap.parse_args()
    for v in a.videos:
        stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(v))[0])
        tag = "%s_%s" % (re.sub(r"[^\w.-]+", "_", os.path.basename(os.path.dirname(v))), stem)
        Y = luma(v, a.frames)
        d = np.abs(np.diff(Y, axis=0))                 # [T-1,H,W] 灰阶
        med = np.median(d, axis=(1, 2))
        still = med < a.still
        print("== %s/%s  %d 帧  帧间差中位 全片 %.2f / 静态帧(%d/%d) %.2f 灰阶"
              % (os.path.basename(os.path.dirname(v)), stem, Y.shape[0],
                 float(np.median(med)), int(still.sum()), d.shape[0],
                 float(np.median(med[still])) if still.any() else -1))
        for name, ax in (("列", 1), ("行", 0)):
            e_all = phase_energy(d, ax)
            e_st = phase_energy(d[still], ax) if still.any() else np.zeros(CELL)
            print("   %s相位能量/均值  全部: %s  → 边界(0,15)/块内(1..14) = %.3f"
                  % (name, " ".join("%.2f" % x for x in e_all),
                     max(e_all[0], e_all[CELL - 1]) / max(np.mean(e_all[1:CELL - 1]), 1e-9)))
            print("   %s相位能量/均值  静态: %s  → 边界/块内 = %.3f  ★>1.15 才算网格在闪"
                  % (name, " ".join("%.2f" % x for x in e_st),
                     max(e_st[0], e_st[CELL - 1]) / max(np.mean(e_st[1:CELL - 1]), 1e-9)))
        # 块级：静态帧里，块内帧间差的绝对量（灰阶）。门槛不用"本帧中位的几倍"——
        # 颗粒噪声下中位只有 1 灰阶，4× 等于 4，全片都"离群"，没有信息量。
        E = block_energy(d)
        sel = None
        for floor in (12.0, 20.0, 40.0):
            hot = (E >= floor) & still[:, None, None]
            print("   块内帧间差 ≥%2.0f 灰阶（静态帧）: %6d 块·帧，涉及 %3d 帧，占 %.3f%%"
                  % (floor, int(hot.sum()), int((hot.sum((1, 2)) > 0).sum()),
                     100.0 * float(hot.sum()) / max(int(still.sum()) * E[0].size, 1)))
            if floor == 20.0:
                sel = hot
        marks = [(int(t + 1), int(h), int(w), float(E[t, h, w]))
                 for t, h, w in zip(*np.nonzero(sel))]
        marks.sort(key=lambda m: -m[3])
        res = dump(Y, marks, a.out, tag, keep=a.crops)
        if res[1]:
            print("   对照图（左=上一帧 右=本帧，绿框=离群块）: %s  %d 张" % (res[0], len(res[1])))
        json.dump({"video": os.path.abspath(v), "frames": int(Y.shape[0]),
                   "still_frames": int(still.sum()),
                   "phase_col_all": [round(float(x), 4) for x in phase_energy(d, 1)],
                   "phase_row_all": [round(float(x), 4) for x in phase_energy(d, 0)],
                   "hot_blockframes": int(hot.sum()),
                   "top": [{"frame": t, "row": h, "col": w, "delta_gray": round(e, 2)}
                           for t, h, w, e in marks[:20]]},
                  open(os.path.join(a.out, "%s_temporal.json" % tag), "w"),
                  ensure_ascii=False, indent=1)
