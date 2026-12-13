# -*- coding: utf-8 -*-
"""量清楚 16px 网格**长什么样**：边界列凸起，还是整块电平差？

这一步之前欠着了。`tools/grid_deblock_probe.py` 的 A/B 推翻了一个想当然的假设：
把边界像素拉向**本侧块内**的平均电平（`plain` 档），在"边界列凸一个台阶"的合成图上
比值从 2.408 掉到 0.933（符合预期），在实拍上却让比值从 1.364 **涨到 2.368**。
只有一种解释站得住：真实网格**不是边界列凸起**，而是**相邻 16px 块各自的电平本来就不
一样** —— 那种做法把边界像素钉死在各自块电平上，反而把原本被颗粒噪声糊过去的块间差
整理成干净的台阶。

两种形状的修法完全相反（前者只需动 2 个像素，后者必须跨边界低通），所以先把形状量出来：

1. **逐相位列差** ``|y[c] − y[c−1]|``（按 ``c mod 16`` 分组，暗部像素）。
   只有相位 0 一根独苗、其余相位齐平 → 边界列凸起；相位 0 高而其余相位**一致地低**
   （锯齿）→ 块电平差。
2. **偏离本块均值的幅度**按相位分组：相位 0/15 明显高于块内相位 → 边界凸起；
   各相位齐平 → 块内平、块间跳。
3. **块电平阶梯** ``|mean(块 i) − mean(块 i−1)|`` 对比**块内相邻列差**均值：前者显著更
   大就是块电平差主导。

跑法（内嵌解释器，离线）::

    python tools/grid_shape_probe.py <video> [...] --frames 40
"""
import argparse
import os

import av
import numpy as np

CELL = 16


def luma_frames(path, count, dark):
    ctn = av.open(path)
    out = []
    for fr in ctn.decode(ctn.streams.video[0]):
        a = fr.to_ndarray(format="gray").astype(np.float32) / 255.0
        out.append(a)
        if len(out) >= count:
            break
    ctn.close()
    return np.stack(out)


def blocks_along(Y, axis):
    """把亮度按 ``axis`` 切成 16 宽的条带：横向 ``[T,H,n,16]``、纵向 ``[T,n,16,W]``。"""
    T, H, W = Y.shape
    if axis == 1:
        n = W // CELL
        return Y[:, :, : n * CELL].reshape(T, H, n, CELL)
    n = H // CELL
    return Y[:, : n * CELL, :].reshape(T, n, CELL, W)


def sl(axis, val, ndim):
    idx = [slice(None)] * ndim
    idx[axis] = val
    return tuple(idx)


def step_series(B, axis, dark):
    """返回 ``(跨界步长, 块内步长按相位, 偏离本块均值按相位)``，只统计暗部样本。

    ``ph[p]`` 指条带内第 ``p-1 → p`` 列的相邻差（``p>=1``），跨界那一步单独算（相位 0）。
    """
    axb = 2 if axis == 1 else 1          # 条带序号所在的轴
    inside = 3 if axis == 1 else 2       # 条带内列号所在的轴
    first = B[sl(inside, 0, B.ndim)]
    last = B[sl(inside, CELL - 1, B.ndim)]
    a = first[sl(axb, slice(1, None), first.ndim)]
    b = last[sl(axb, slice(None, -1), last.ndim)]
    cmask = (a < dark) & (b < dark)
    cross = np.abs(a - b)[cmask]
    d = np.abs(np.diff(B, axis=inside))
    m = (B[sl(inside, slice(1, None), B.ndim)] < dark) & (
        B[sl(inside, slice(None, -1), B.ndim)] < dark)
    ph = np.full(CELL, np.nan)
    for p in range(1, CELL):
        sel = d[sl(inside, p - 1, d.ndim)][m[sl(inside, p - 1, m.ndim)]]
        ph[p] = float(sel.mean()) if sel.size else np.nan
    dev = np.abs(B - B.mean(axis=inside, keepdims=True))
    dm = B < dark
    dv = np.full(CELL, np.nan)
    for p in range(CELL):
        sel = dev[sl(inside, p, dev.ndim)][dm[sl(inside, p, dm.ndim)]]
        dv[p] = float(sel.mean()) if sel.size else np.nan
    return cross, ph, dv


def report(tag, cross, ph, dv, base):
    print("  %s 跨界 %.5f / 块内均值 %.5f → 比值 %.3f"
          % (tag, float(cross.mean()), base, float(cross.mean()) / max(base, 1e-9)))
    print("    逐相位步长: " + " ".join("%d:%.4f" % (p, ph[p]) for p in range(CELL)))
    print("    逐相位偏离块均值: " + " ".join("%d:%.4f" % (p, dv[p]) for p in range(CELL)))
    inner_ref = np.nanmean(dv[2:CELL - 1])
    print("    边界相位偏离 / 块内相位偏离 = %.3f   （>1.3 才算边界列凸起）"
          % (max(dv[0], dv[CELL - 1]) / max(inner_ref, 1e-9)))
    flat = np.nanstd(ph[1:]) / max(np.nanmean(ph[1:]), 1e-9)
    print("    块内相位之间的相对起伏 %.3f   （锯齿=块电平差；越小越像纯边界凸起）" % flat)


def block_template(Y, dark):
    """暗部 16x16 块**去掉自身均值后**的平均残差模板（灰阶）。

    内容本身不会相位锁定：把很多块的"块内残差"平均起来，真实纹理互相抵消，只有
    **解码器按 16px 周期留下的固定形状**会留下来。所以这张模板就是"能不能一次性减掉"
    的判据：模板幅度接近 0 → 网格是内容性的（减不掉）；模板有明显的行列结构 → 它是
    **平稳的核偏差**，可以从每一块上原样减掉，且不碰内容、也不会随帧闪烁。
    """
    T, H, W = Y.shape
    nh, nw = H // CELL, W // CELL
    A = Y[:, : nh * CELL, : nw * CELL].reshape(T, nh, CELL, nw, CELL).transpose(0, 1, 3, 2, 4)
    bm = A.mean((-1, -2), keepdims=True)
    lvl = bm[..., 0, 0]
    m = (lvl < dark) & (lvl > 0.004)
    R = (A - bm) * m[..., None, None]
    cnt = max(int(m.sum()), 1)
    return 255.0 * R.sum((0, 1, 2)) / cnt, cnt, float(lvl[m].mean())


def print_tpl(tag, tpl, n, mean_level):
    amp = float(tpl.max() - tpl.min())
    print("  %s 模板幅度 %.3f 灰阶（峰 %.3f / 谷 %.3f），样本 %d 块，块均亮度 %.3f"
          % (tag, amp, float(tpl.max()), float(tpl.min()), n, mean_level))
    for r in range(CELL):
        print("    " + " ".join("%5.2f" % v for v in tpl[r]))
    print("    列均值: " + " ".join("%5.2f" % v for v in tpl.mean(0)))
    print("    行均值: " + " ".join("%5.2f" % v for v in tpl.mean(1)))
    return amp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--dark", type=float, default=0.20)
    a = ap.parse_args()
    for v in a.videos:
        Y = luma_frames(v, a.frames, a.dark)
        print("== %s  (%d 帧 %dx%d，暗部占比 %.3f)"
              % (os.path.basename(v), Y.shape[0], Y.shape[1], Y.shape[2],
                 float((Y < a.dark).mean())))
        for axis, name in ((1, "横向"), (0, "纵向")):
            B = blocks_along(Y, axis)
            cross, ph, dv = step_series(B, axis, a.dark)
            base = float(np.nanmean(ph[1:]))
            # 块电平阶梯：条带均值之间的相邻差（只取两侧都暗的条带对）
            lv = B.mean(axis=3 if axis == 1 else 2)
            band = 2 if axis == 1 else 1
            nxt = lv[sl(band, slice(1, None), lv.ndim)]
            prv = lv[sl(band, slice(None, -1), lv.ndim)]
            lmask = (nxt < a.dark) & (prv < a.dark)
            print("== %s（%s）" % (name, os.path.basename(v)))
            print("  块电平阶梯 |mean(i)-mean(i-1)| = %.5f（%.2f 灰阶） vs 块内相邻列差 %.5f"
                  "（%.2f 灰阶） → 比值 %.3f"
                  % (float(np.abs(nxt - prv)[lmask].mean()),
                     255 * float(np.abs(nxt - prv)[lmask].mean()), base, 255 * base,
                     float(np.abs(nxt - prv)[lmask].mean()) / max(base, 1e-9)))
            report("像素级", cross, ph, dv, base)
        tpl, n, ml = block_template(Y, a.dark)
        print_tpl("16x16 去均值残差模板（灰阶）", tpl, n, ml)
        tpl2, n2, ml2 = block_template(Y, 0.45)
        print_tpl("同一模板，暗部门槛抬到 0.45", tpl2, n2, ml2)
