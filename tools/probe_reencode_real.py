# -*- coding: utf-8 -*-
"""只读对照实验（第三步）：真实成片段上，暗部 16px 网格到底有多少是编码器加的。

拿**已落盘的段文件**解码出来的真实帧当源（它本身已经带网格），用本包同参数再编
一次，看「再编一代」把 mod16/非网格 比值抬高多少：

* 抬高很多 → 编码器是主要来源，降 CRF / 调 AQ 才有意义；
* 几乎不抬高 → 网格主要来自上游（VAE/latent 网格、参考图自带的网格），改编码参数
  只是白烧码率。

同时量码率代价。全部只读，不碰项目文件。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np

DARK = 0.20


def luma(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def grid_ratio(y, grid=16):
    dark = y < DARK
    dx = np.abs(y[:, 1:] - y[:, :-1])
    mx = dark[:, 1:] & dark[:, :-1]
    cols = np.arange(1, y.shape[1])
    on = (cols % grid) == 0
    onmask = np.broadcast_to(on[None, :], dx.shape)
    edge = dx[mx & onmask]
    inner = dx[mx & ~onmask]
    if edge.size < 50 or inner.size < 50:
        return None
    return float(edge.mean() / max(inner.mean(), 1e-9))


def read_frames(path, count=24, start=0):
    out = []
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        stream.thread_type = "AUTO"
        for i, frame in enumerate(box.decode(stream)):
            if i < start:
                continue
            out.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
            if len(out) >= count:
                break
    return out


def encode(frames, path, crf, extra):
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc
    h, w = frames[0].shape[:2]
    options = {"crf": str(crf), "preset": "medium", "g": "24", "keyint_min": "12",
               "bf": "0", "sc_threshold": "40"}
    if extra:
        options["x264-params"] = extra
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = options
        ctx = stream.codec_context
        ctx.color_primaries = ColorPrimaries.BT709
        ctx.color_trc = ColorTrc.BT709
        ctx.colorspace = 1
        ctx.color_range = ColorRange.MPEG
        for frame in frames:
            array = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            for p in stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")):
                out.mux(p)
        for p in stream.encode():
            out.mux(p)


def main():
    src = Path(sys.argv[1])
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    frames = read_frames(src, 24, start)
    before = [r for r in (grid_ratio(luma(f)) for f in frames) if r is not None]
    rows = [{"name": "decoded-on-disk", "ratio_median": float(np.median(before)),
             "ratio_max": float(np.max(before)), "kbps": None}]
    for name, crf, extra in (
            ("reencode-crf10", 10.0, ""),
            ("reencode-crf10-aq3s1.3", 10.0, "aq-mode=3:aq-strength=1.3"),
            ("reencode-crf14", 14.0, ""),
            ("reencode-crf6", 6.0, "")):
        tmp = Path("qc/_reencode.mp4")
        encode(frames, tmp, crf, extra)
        decoded = read_frames(tmp, 24, 0)
        ratios = [r for r in (grid_ratio(luma(f)) for f in decoded) if r is not None]
        rows.append({
            "name": name, "crf": crf, "params": extra,
            "ratio_median": float(np.median(ratios)) if ratios else None,
            "ratio_max": float(np.max(ratios)) if ratios else None,
            "kbps": round(tmp.stat().st_size * 8 / (len(frames) / 24.0) / 1000.0, 1),
        })
        print(json.dumps(rows[-1], ensure_ascii=False))
    print(json.dumps(rows[0], ensure_ascii=False))
    Path("qc/_reencode_real.json").write_text(
        json.dumps({"source": str(src), "start": start, "rows": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
