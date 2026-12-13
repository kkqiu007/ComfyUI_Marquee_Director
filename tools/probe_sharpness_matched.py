# -*- coding: utf-8 -*-
"""参考图 vs 成片帧的清晰度对照 —— **同一像素尺寸、同一套指标**。

上一轮（压缩前）我报过"参考图 HF 能量 ≥0.10 cyc/px = 0.026–0.110，成片 0.006–0.030"。
那个数字**口径不对**：参考图是在 2048×1088 原生分辨率上算的，0.10 cyc/px 在大图上
是个很低的门槛；成片是 544×960，同一个 0.10 在小图上是个高得多的门槛。两边不同尺寸
比同一个归一化频率，等于**给参考图放水**。本探针把两边都拉到 544×960 再算。

用法::

    python tools/probe_sharpness_matched.py
"""
import io
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np
from PIL import Image

IN = Path(r"D:\ComfyUI_windows_portable\ComfyUI\input")
OUT = Path(r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
           r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME")
W, H = 544, 960


def metrics(gray):
    g = gray.astype(np.float64)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1]
           + g[1:-1, :-2] + g[1:-1, 2:])
    lv = float(lap.var())
    f = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - h // 2, xx - w // 2) / max(h, w)
    tot = f.sum()
    return lv, float(f[r >= 0.10].sum() / tot), float(f[r < 0.05].sum() / tot)


def to_canvas(im):
    """中心裁到 9:16 再缩到 544×960 —— 与成片逐像素同尺寸。"""
    w, h = im.size
    want = W / H
    if w / h > want:                      # 太宽：裁两侧
        nw = int(round(h * want))
        im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:                                 # 太高：裁上下
        nh = int(round(w / want))
        im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return im.resize((W, H), Image.LANCZOS)


print("=== 参考图（裁到 9:16 → 544×960）===")
print("%-40s %9s %9s %9s" % ("file", "LapVar", "HF>=.10", "LF<.05"))
refs = []
for name in ["Qwen_four_view__00014.png", "Qwen_four_view__00013.png",
             "Qwen_four_view__00005.png", "image_sensenova_u16_t2i_00001_.png"]:
    g = np.asarray(to_canvas(Image.open(IN / name).convert("L")))
    lv, hf, lf = metrics(g)
    refs.append((lv, hf, lf))
    print("%-40s %9.1f %9.4f %9.4f" % (name, lv, hf, lf))

print()
print("=== 成片帧（544×960，逐帧）===")
try:
    import av
except ImportError:
    print("  PyAV 不可用，跳过")
    raise SystemExit(0)

for seg in sorted(OUT.glob("seg_0?.mp4")):
    with av.open(str(seg)) as c:
        s = c.streams.video[0]
        print("  %s  %dx%d  %d frames  codec=%s" % (
            seg.name, s.codec_context.width, s.codec_context.height,
            s.frames, s.codec_context.name))
        vals = []
        for i, frame in enumerate(c.decode(video=0)):
            if i % 12:
                continue
            g = np.asarray(frame.to_image().convert("L"))
            if g.shape != (H, W):
                g = np.asarray(frame.to_image().convert("L").resize((W, H)))
            vals.append(metrics(g))
        if not vals:
            continue
        a = np.array(vals)
        print("    LapVar  min %.1f  p50 %.1f  p95 %.1f  max %.1f" % (
            a[:, 0].min(), np.median(a[:, 0]), np.percentile(a[:, 0], 95),
            a[:, 0].max()))
        print("    HF>=.10 min %.4f p50 %.4f p95 %.4f max %.4f" % (
            a[:, 1].min(), np.median(a[:, 1]), np.percentile(a[:, 1], 95),
            a[:, 1].max()))
        print("    LF<.05  p50 %.4f" % np.median(a[:, 2]))

print()
print("=== 比值（成片 p50 ÷ 参考图 min / max）===")
print("  参考图 LapVar 区间 %.1f – %.1f" % (min(r[0] for r in refs),
                                          max(r[0] for r in refs)))
print("  参考图 HF>=.10 区间 %.4f – %.4f" % (min(r[1] for r in refs),
                                            max(r[1] for r in refs)))
