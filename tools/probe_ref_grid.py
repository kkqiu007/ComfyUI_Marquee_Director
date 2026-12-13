# -*- coding: utf-8 -*-
"""只读：参考图本身（从未经过 x264）带不带 16px 网格？

如果带，说明这条链路上「小方块」有一个**上游来源**：图像模型 VAE 解码的 latent
网格。它会随参考图一起喂给视频模型，被继承进成片。

按**原始分辨率**量（不做任何缩放，避免重采样周期混进来），暗部取亮度最低 30%。
同时量 mod8-but-not-16 的位置，用于区分「16px latent 网格」与「8px 变换块」。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def luma(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def profile(y, mask, grid, exclude=None):
    dx = np.abs(y[:, 1:] - y[:, :-1])
    mx = mask[:, 1:] & mask[:, :-1]
    cols = np.arange(1, y.shape[1])
    on = (cols % grid) == 0
    if exclude is not None:
        on = on & (cols % exclude != 0)
    onmask = np.broadcast_to(on[None, :], dx.shape)
    edge = dx[mx & onmask]
    inner = dx[mx & ~onmask]
    if edge.size < 200 or inner.size < 200:
        return None
    return float(edge.mean() / max(inner.mean(), 1e-9))


def measure(path):
    arr = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    y = luma(arr)
    thr = float(np.percentile(y, 30))
    mask = y < thr
    return {
        "file": Path(path).name,
        "size": [int(arr.shape[1]), int(arr.shape[0])],
        "dark_threshold": round(thr, 4),
        "dark_fraction": round(float(mask.mean()), 4),
        "ratio_mod16": profile(y, mask, 16),
        "ratio_mod8_not16": profile(y, mask, 8, exclude=16),
        "ratio_mod4_not8": profile(y, mask, 4, exclude=8),
    }


def main():
    rows = [measure(p) for p in sys.argv[1:]]
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    Path("qc/_ref_grid.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
