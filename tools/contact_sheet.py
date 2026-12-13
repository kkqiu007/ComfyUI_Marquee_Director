# -*- coding: utf-8 -*-
"""整段缩略图**一次看完整部片**——指标找不到 regression 时，先用眼睛扫一遍。

本轮的教训：块级判据（`block_blink.py`）和网格抖动（`grid_flicker.py`）都在 FIX3 上比
基线**更好**，可用户肉眼看到"小方块闪烁花屏"。这说明看到的东西**不在 16px 块电平这个
统计量里**——很可能是保均值的东西（纹理糊成一坨、局部细节乱跳、非 16 对齐的分块接缝）。
这类东西指标抓不住，一张全片缩略图 30 秒就能扫出来。

每格下面标帧号；格子按行优先排。要看得清就调小 ``--cols`` / 调大 ``--tile``。

跑法（内嵌解释器，离线）::

    python tools/contact_sheet.py <video> --out bf10 --tile 240 --every 1
"""
import argparse
import os
import re

import av
from PIL import Image, ImageDraw


def sheet(path, out, tile=240, cols=8, every=1, frames=294, start=0, crop=None, zoom=4):
    """``crop=(y,x,h,w)`` 时画的是**同一块区域的连续帧**（原分辨率 ×``zoom``）。

    整帧缩略图会把 16px 台阶平均掉，"这块到底在不在闪"必须固定窗口逐帧放大才看得出来。
    """
    ctn = av.open(path)
    shots = []
    for i, fr in enumerate(ctn.decode(ctn.streams.video[0])):
        if i >= frames:
            break
        if i < start or i % every:
            continue
        img = Image.fromarray(fr.to_ndarray(format="rgb24"))
        if crop:
            cy, cx, ch, cw = crop
            img = img.crop((cx, cy, cx + cw, cy + ch)).resize((cw * zoom, ch * zoom),
                                                              Image.NEAREST)
        else:
            h = max(1, int(img.height * tile / img.width))
            img = img.resize((tile, h), Image.LANCZOS)
        shots.append((i, img))
    ctn.close()
    rows = -(-len(shots) // cols)
    th = shots[0][1].height if shots else 0
    tw = shots[0][1].width if shots else tile
    pad = 14
    canvas = Image.new("RGB", (cols * tw, rows * (th + pad)), (20, 20, 20))
    d = ImageDraw.Draw(canvas)
    for k, (i, im) in enumerate(shots):
        x, y = (k % cols) * tw, (k // cols) * (th + pad)
        canvas.paste(im, (x, y))
        d.text((x + 3, y + th + 1), "%d" % i, fill=(255, 255, 0))
    stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(path))[0])
    tag = "%s_%s_sheet%s%s.png" % (re.sub(r"[^\w.-]+", "_",
                                          os.path.basename(os.path.dirname(path))), stem,
                                   "_f%03d" % start if start else "",
                                   "_crop%d_%d" % (crop[0], crop[1]) if crop else "")
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, tag)
    canvas.save(p)
    print("== %s  %d 格（每 %d 帧取 1）→ %s  %dx%d"
          % (os.path.basename(path), len(shots), every, p, canvas.width, canvas.height))
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="bf10")
    ap.add_argument("--tile", type=int, default=240)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--frames", type=int, default=294)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--crop", default="", help="y,x,h,w —— 固定窗口逐帧放大（配 --zoom）")
    ap.add_argument("--zoom", type=int, default=4)
    a = ap.parse_args()
    crop = tuple(int(x) for x in a.crop.split(",")) if a.crop else None
    if crop and len(crop) != 4:
        raise SystemExit("--crop 要 4 个数：y,x,h,w")
    for v in a.videos:
        sheet(v, a.out, a.tile, a.cols, a.every, a.frames, a.start, crop, a.zoom)
