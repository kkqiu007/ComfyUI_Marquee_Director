# -*- coding: utf-8 -*-
"""两段渲染**按帧相减**这件事是错的 —— 改成比**分布**。

★ 为什么推翻自己（上一版的开头就写错了，留在这里免得再写第三遍）：

上一版按**帧号硬对齐**相减，理由是"两段用同一个 shot plan，切点位置基本重合"。这个前提
**不成立**：两段是**两次独立采样**（不同 seed / 不同会话），画面内容从第 0 帧就不一样，
切点"基本重合"只说明节奏一样。于是 ``fres[t] - vres[t]`` 量的是"这一帧各自最独的那个块
有多独"，而它们是**画面上不同的两块地方** —— 差分出来的"新版更糟的第 37 帧"里，左图右图
看的根本不是同一个物体。用这种图下结论，跟抛硬币差不多。

上一版还建立在"新版网格更轻"这个读数上，那是**标签贴反了**造成的（把 12-06 的基线当成
新片、把新片当成基线）。真实结论是：绝对阶梯 6.25（新）vs 6.91（基线）灰阶，方块没变重。

所以这里只问一个**不需要对齐**就能答的问题：同一把尺子（``block_blink`` 的平坦暗块块电平
帧间跳 + 棋盘强度）量两段，**每帧一个标量**，然后比这些标量的分布，并指出新片里超过基线
p99 的那些帧号 —— 拿着帧号去 ``tools/contact_sheet.py --start N --crop y,x,h,w`` 用眼睛定性。
跨素材比较只能比**灰阶绝对量**，不能比 :func:`dark_grid_blocking` 的比值（理由见
``marquee_director/engine.py`` 里那个函数的 ★★ 第 2 条）。

一趟解帧同时算三样：切点（整帧平均绝对跳变）、棋盘强度、闪烁块数。内存只留块空间
（``[T,nh,nw]`` 每份 2.5 MB），全分辨率帧只保留上一帧。

跑法（内嵌解释器，离线）::

    python tools/block_diff.py <基线.mp4> <新版.mp4> --frames 294 --amp 6 --out bdiff
"""
import argparse
import os
import re
import sys

import av
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_blink import CELL, block_moments, win8  # noqa: E402

DARK_HI, DARK_LO = 0.20, 0.02   # 与 engine.GRID_DARK_LEVEL / GRID_DARK_FLOOR 同口径


def scan(path, count, amp, flat, mult=4.0, floor=6.0, pad=3):
    """单趟解帧 → ``{"frames", "cuts", "mad_*", "ladder", "blink", "peak"}``（灰阶）。

    ``ladder[t]`` 该帧平坦暗块**之间**的电平 σ 中位（棋盘强度，静态的"方块有多重"）；
    ``blink[t]`` 块电平帧间跳 ≥``amp`` 的平坦暗块个数（第 0 帧没有上一帧，记 0）；
    ``peak[t]`` = 第 t 帧跳得最多的那块 ``(行, 列, 跳变)``（挑帧放大用）。
    """
    ctn = av.open(path)
    ladder, blink, mad, peak = [], [], [], []
    prev_dc = prev_Y = prev_flat = None
    for fr in ctn.decode(ctn.streams.video[0]):
        rgb = fr.to_ndarray(format="rgb24").astype(np.float32) / 255.0
        Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        del rgb
        dc, fl = block_moments(Y[None])
        dc, fl = dc[0], fl[0]
        usable = (dc < DARK_HI) & (dc >= DARK_LO) & (fl < flat / 255.0)
        nb = win8(dc[None])[0].std(-1)
        ladder.append(255.0 * float(np.median(nb[usable])) if usable.any() else 0.0)
        if prev_dc is None:
            blink.append(0)
            peak.append((0, 0, 0.0))      # 第 0 帧没有上一帧，无从谈"跳"
            mad.append(0.0)
        else:
            j = np.abs(dc - prev_dc)
            both = usable & (prev_flat < flat / 255.0) & (prev_dc < DARK_HI) & (prev_dc >= DARK_LO)
            hit = j >= amp / 255.0
            blink.append(int((hit & both).sum()))
            masked = j.copy()
            masked[~both] = 0.0
            k = int(np.argmax(masked))
            peak.append((k // dc.shape[1], k % dc.shape[1], float(masked.ravel()[k])))
            mad.append(float(np.abs(Y - prev_Y).mean()) * 255.0)
        prev_dc, prev_flat, prev_Y = dc, fl, Y
        if len(ladder) >= count:
            break
    ctn.close()
    d = np.array(mad[1:])
    lim = max(floor, mult * float(np.median(d))) if d.size else 0.0
    cuts = [int(i + 1) for i in range(len(d)) if d[i] > lim]
    T = len(ladder)
    # 硬切 ±``pad`` 帧的"跳"是**换了内容**，不是 artifact：切到另一片平坦暗区，块电平当然跳。
    # 所以闪烁要报两个数——含切点的和剔掉切点邻域的，后者才是用户说的"方块在闪"。
    blink_nc = np.array(blink[:T], dtype=float)
    for c in cuts:
        blink_nc[max(0, c - pad):min(T, c + pad + 1)] = 0.0
    return {"frames": T, "blink_nocut": blink_nc, "cuts": cuts, "mad_med": float(np.median(d)) if d.size else 0.0,
            "mad_max": float(d.max()) if d.size else 0.0,
            "ladder": np.array(ladder), "blink": np.array(blink[:T], dtype=float),
            "peak": peak[:T]}


def dump_new(v, out_dir, frames):
    """把**指定帧**写成"上一帧 / 本帧"对照图（绿框 = 该帧跳得最多的那块）。"""
    from PIL import Image, ImageDraw
    marks = [(t,) + v["peak"][t] for t in frames if v["peak"][t][2] > 0]
    if not marks:
        return []
    want = {m[0] for m in marks}
    imgs = {}
    ctn = av.open(v["path"])
    for i, fr in enumerate(ctn.decode(ctn.streams.video[0])):
        if i - 1 in want or i in want:
            imgs[i] = fr.to_ndarray(format="rgb24")
        if i >= max(want):
            break
    ctn.close()
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for (t, h, w, j) in marks:
        if t - 1 not in imgs or t not in imgs:
            continue
        y0, y1 = max(0, (h - 3) * CELL), min(imgs[t].shape[0], (h + 4) * CELL)
        x0, x1 = max(0, (w - 3) * CELL), min(imgs[t].shape[1], (w + 4) * CELL)
        zoom = 6
        bx, by = (w * CELL - x0) * zoom, (h * CELL - y0) * zoom
        tiles = []
        for tp in (t - 1, t):
            crop = Image.fromarray(imgs[tp][y0:y1, x0:x1]).resize(
                ((x1 - x0) * zoom, (y1 - y0) * zoom), Image.NEAREST)
            ImageDraw.Draw(crop).rectangle(
                [bx + 1, by + 1, bx + CELL * zoom - 2, by + CELL * zoom - 2],
                outline=(0, 255, 0), width=3)
            tiles.append(crop)
        canvas = Image.new("RGB", (tiles[1].width * 2 + 8, tiles[1].height), (255, 0, 0))
        canvas.paste(tiles[0], (0, 0))
        canvas.paste(tiles[1], (tiles[1].width + 8, 0))
        n = "%s_f%03d_r%d_c%d_jump%+.1f.png" % (
            re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(v["path"]))[0]),
            t, h, w, 255 * j)
        canvas.save(os.path.join(out_dir, n))
        names.append(n)
    return names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("--frames", type=int, default=294)
    ap.add_argument("--amp", type=float, default=6.0, help="块电平帧间跳门槛（灰阶）")
    ap.add_argument("--flat", type=float, default=3.0, help="块内 σ 上限：只算平坦块（灰阶）")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--out", default="bdiff")
    a = ap.parse_args()

    v = {}
    for role, path in (("base", a.base), ("new", a.new)):
        got = scan(path, a.frames, a.amp, a.flat)
        got["path"] = path
        tag = "%s/%s" % (re.sub(r"[^\w.-]+", "_",
                                os.path.basename(os.path.dirname(path))),
                         re.sub(r"[^\w.-]+", "_",
                                os.path.splitext(os.path.basename(path))[0]))
        got["tag"] = tag
        v[role] = got
        print("== %s  %d 帧  切点 %s（整帧跳变中位 %.2f 最大 %.2f 灰阶）"
              % (tag, got["frames"], got["cuts"][:10], got["mad_med"], got["mad_max"]))
        print("   棋盘强度 平坦暗块邻块电平 σ（灰阶）: 中位 %.2f  p90 %.2f  最大 %.2f"
              % (float(np.median(got["ladder"])), float(np.percentile(got["ladder"], 90)),
                 float(got["ladder"].max())))
        for lbl, arr in (("含切点", got["blink"]), ("剔除切点±%d" % 3, got["blink_nocut"])):
            print("   闪烁(%s) 跳 ≥%.1f 灰阶的块: 中位 %.2f/帧  p90 %.1f  最大 %d  "
                  "有闪烁的帧 %d/%d  合计 %d 块·帧"
                  % (lbl, a.amp, float(np.median(arr)), float(np.percentile(arr, 90)),
                     int(arr.max()), int((arr > 0).sum()), got["frames"], int(arr.sum())))

    b, n = v["base"], v["new"]
    # 比分布：新片里"比基线最糟的 1% 还糟"的帧。这个说法**不需要两段对齐**，也就不会撒谎。
    for name, key in (("棋盘强度", "ladder"), ("闪烁块数(剔切点)", "blink_nocut")):
        p99 = float(np.percentile(b[key], 99))
        worse = np.nonzero(n[key] > max(p99, 1e-6))[0]
        print("★ %s：基线 p99 = %.2f，新片中位 %.2f → 超过基线 p99 的帧 %d/%d%s"
              % (name, p99, float(np.median(n[key])), len(worse), int(n[key].size),
                 "  →  " + ", ".join("f%d(%.2f)" % (t, n[key][t]) for t in worse[:a.top])
                 if len(worse) else ""))
    bc = n["blink_nocut"]
    rank = [int(t) for t in np.argsort(-bc)[:a.top] if bc[t] > 0]
    print("   新片自己最闪的**非切点**帧: %s" % ", ".join("f%d(%d 块)" % (t, int(bc[t]))
                                                        for t in rank))
    if rank:
        names = dump_new(n, a.out, rank)
        if names:
            print("   对照图（左=上一帧 右=本帧，绿框=跳最多的块）: %s  %d 张"
                  % (a.out, len(names)))
