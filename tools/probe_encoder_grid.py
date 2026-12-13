# -*- coding: utf-8 -*-
"""只读对照实验：x264 在暗部会不会自己造出 16px 网格台阶？

把一张**干净的**参考图缩到 480×864 并压暗成夜景（无任何模型参与），用与本包
`video_io._encode_h264` 完全相同的参数（crf / preset / g / bf / sc_threshold /
yuv420p / BT.709 标记）编码再解码，然后比较：

* 编码前：暗部 mod16 边界差 vs 非网格差（应当 ≈ 1.0）；
* 编码后：同一指标。

如果编码后显著 > 1，说明"小方块"里有 x264 的份；如果仍 ≈ 1，那网格只能来自
VAE/latent（int8 VAE + w6a8 UNet），改编码参数没有用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

DARK = 0.20
WIDTH, HEIGHT = 480, 864
CRF = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
PRESET = sys.argv[3] if len(sys.argv) > 3 else "medium"
EXTRA = sys.argv[4] if len(sys.argv) > 4 else ""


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
        return None, None
    return float(edge.mean() / max(inner.mean(), 1e-9)), float(edge.mean() - inner.mean())


def encode(frames, path):
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc
    options = {"crf": str(CRF), "preset": PRESET, "g": "24", "keyint_min": "12",
               "bf": "0", "sc_threshold": "40"}
    if EXTRA:
        options["x264-params"] = EXTRA
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=24)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.options = options
        ctx = stream.codec_context
        ctx.color_primaries = ColorPrimaries.BT709
        ctx.color_trc = ColorTrc.BT709
        ctx.colorspace = 1
        ctx.color_range = ColorRange.MPEG
        for frame in frames:
            array = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
            packet = stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24"))
            for p in packet:
                out.mux(p)
        for p in stream.encode():
            out.mux(p)


def decode(path):
    out = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            out.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
    return out


def main():
    source = Path(sys.argv[1])
    if source.name == "synthetic":
        # 完全没有压缩痕迹的干净源：平滑亮度梯度 + 高斯模糊噪声。
        # （参考图是 JPEG，自带 8px DCT 网格，会污染「编码前」基线，所以另备一路。）
        rng = np.random.default_rng(7)
        yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
        base = np.stack([
            0.30 + 0.25 * (yy / HEIGHT) + 0.10 * (xx / WIDTH),
            0.22 + 0.20 * (yy / HEIGHT) + 0.05 * (xx / WIDTH),
            0.16 + 0.12 * (yy / HEIGHT) + 0.02 * (xx / WIDTH)], axis=-1)
        noise = rng.normal(0.0, 1.0, size=(HEIGHT, WIDTH, 3)).astype(np.float32)
        kernel = np.exp(-((np.arange(-9, 10)[:, None] ** 2) +
                          (np.arange(-9, 10)[None, :] ** 2)) / 18.0)
        kernel /= kernel.sum()
        import numpy.fft as fft
        noise = np.stack([fft.ifft2(fft.fft2(noise[..., c]) *
                                    fft.fft2(kernel, s=(HEIGHT, WIDTH))).real
                          for c in range(3)], axis=-1)
        base = np.clip(base + 0.35 * noise, 0.02, 0.9)
    else:
        image = Image.open(source).convert("RGB").resize((WIDTH, HEIGHT), Image.LANCZOS)
        base = np.asarray(image).astype(np.float32) / 255.0
    # 压成夜景：整体乘 0.12，再加一点缓慢的亮度梯度，模拟烛光房间
    frames = []
    for i in range(24):
        gain = 0.12 * (1.0 + 0.05 * np.sin(i / 6.0))
        frames.append(base * gain)

    before = [grid_ratio(luma(f)) for f in frames]
    before = [b for b in before if b[0] is not None]
    tmp = Path("qc/_grid_test.mp4")
    encode(frames, tmp)
    decoded = decode(tmp)
    after = [grid_ratio(luma(f)) for f in decoded]
    after = [a for a in after if a[0] is not None]

    result = {
        "source": str(source), "crf": CRF, "preset": PRESET, "x264_params": EXTRA,
        "frames": len(frames),
        "before_ratio_median": float(np.median([b[0] for b in before])),
        "before_ratio_max": float(np.max([b[0] for b in before])),
        "after_ratio_median": float(np.median([a[0] for a in after])),
        "after_ratio_max": float(np.max([a[0] for a in after])),
        "after_delta_median": float(np.median([a[1] for a in after])),
        "bytes": int(tmp.stat().st_size),
        "kbps": round(tmp.stat().st_size * 8 / (len(frames) / 24.0) / 1000.0, 1),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    Path("qc/_grid_test.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
