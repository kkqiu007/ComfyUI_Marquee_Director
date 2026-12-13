# -*- coding: utf-8 -*-
"""把成片里"最可疑的那几帧"拼成一张对比图，供人眼复核。

    D:/.../python_embeded/python.exe tools/film_strip.py out.png 56,180,181,...

帧号 = 成片里的 0 起帧序（tools/check_joins.py / film_qc.py 报的就是这个）。每格下方
标帧号与该帧的灰度均值，方便把"亮度台阶"和"画面里到底长什么样"对上。
"""
import sys

import av
import numpy as np
from PIL import Image, ImageDraw

PATH = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
        "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3/"
        "PROJECT_NAME_FIX3.mp4")


def grab(want):
    want = set(int(w) for w in want)
    got = {}
    with av.open(PATH) as container:
        st = next(s for s in container.streams if s.type == "video")
        st.thread_type = "AUTO"
        for i, fr in enumerate(container.decode(st)):
            if i in want:
                got[i] = fr.to_ndarray(format="rgb24")
            if i > max(want):
                break
    return got


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "film_strip.png"
    spec = sys.argv[2] if len(sys.argv) > 2 else ""
    groups = [g for g in spec.split(";") if g.strip()]
    frames = sorted({int(x) for g in groups for x in g.split(",") if x.strip()})
    got = grab(frames)
    tiles, labels = [], []
    for f in frames:
        a = got.get(f)
        if a is None:
            continue
        im = Image.fromarray(a)
        im.thumbnail((300, 300))
        tiles.append(im)
        labels.append("#%d  L=%.1f" % (f, float(np.asarray(a).mean())))
    if not tiles:
        raise SystemExit("nothing decoded")
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    pad, lab = 6, 18
    w = cols * (tiles[0].width + pad) + pad
    h = rows * (tiles[0].height + pad + lab) + pad
    sheet = Image.new("RGB", (w, h), (16, 16, 16))
    d = ImageDraw.Draw(sheet)
    for k, (im, lb) in enumerate(zip(tiles, labels)):
        r, c = divmod(k, cols)
        x = pad + c * (im.width + pad)
        y = pad + r * (im.height + pad + lab)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + im.height + 2), lb, fill=(240, 240, 120))
    sheet.save(out)
    print("%s  %d tiles  %dx%d" % (out, len(tiles), w, h))


if __name__ == "__main__":
    main()
