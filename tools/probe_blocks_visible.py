# -*- coding: utf-8 -*-
"""2026-12-04 第九轮：小方块到底看不看得见（只读，导出 PNG 供人工看）。

上一轮只给了指标（暗部 16px 网格台阶 1.19-1.51，1.00 = 无网格），没有给眼睛看的
证据。这一轮把成片里**最暗的若干帧**取出来，做三张对照图：

  1. 原始帧（人眼在正常显示器上看到的样子）
  2. 暗部拉伸（gamma + 增益拉到 8 倍）—— 网格/方块若存在，这张图上一定看得见
  3. 网格增强（对 2 做 16px 周期方向的差分放大）—— 把「台阶」直接画出来

再量一个更直接的判据：**方块是 16 的整数倍对齐吗**。把暗部按 16px 分块，
统计块边界两侧的亮度差 与 块内部相邻像素亮度差 的比值（=包内 dark_grid_blocking
的思路），并给出 8/16/32 三种块大小下的比值 —— 只有当 16px 那一档明显高于
8 和 32 时，才说明是「16px 网格」而不是一般的块效应。

只读，不改项目文件。
"""
import os
import sys

import av
import numpy as np
from PIL import Image

PKG = r"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_Marquee_Director"
BASE = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
        r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_blocks")
os.makedirs(OUT, exist_ok=True)


def frames(path, step=1):
    with av.open(path) as box:
        st = box.streams.video[0]
        for i, fr in enumerate(box.decode(st)):
            if i % step:
                continue
            yield i, fr.to_ndarray(format="rgb24")


def luma(rgb):
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1]
            + 0.0722 * rgb[..., 2]).astype(np.float32)


def grid_ratio(y, size, dark=40.0):
    """暗部里「块边界相邻亮度差 / 非边界相邻亮度差」的均值比。1.0 = 无网格。"""
    m = y < dark
    h, w = y.shape
    # 横向相邻差
    dx = np.abs(np.diff(y, axis=1))
    mm = m[:, 1:] & m[:, :-1]
    cols = np.arange(1, w)
    on = (cols % size) == 0
    a = dx[:, on]
    b = dx[:, ~on]
    ma = mm[:, on]
    mb = mm[:, ~on]
    rx = (float(a[ma].mean()) / float(b[mb].mean())
          if ma.any() and mb.any() and b[mb].mean() > 0 else float("nan"))
    dy = np.abs(np.diff(y, axis=0))
    mm2 = m[1:, :] & m[:-1, :]
    rows = np.arange(1, h)
    on2 = (rows % size) == 0
    a2 = dy[on2, :]
    b2 = dy[~on2, :]
    ma2 = mm2[on2, :]
    mb2 = mm2[~on2, :]
    ry = (float(a2[ma2].mean()) / float(b2[mb2].mean())
          if ma2.any() and mb2.any() and b2[mb2].mean() > 0 else float("nan"))
    return rx, ry


def main():
    path = os.path.join(BASE, "PROJECT_NAME.mp4")
    picked = []
    for i, rgb in frames(path, step=6):
        y = luma(rgb)
        picked.append((float(np.median(y)), i, rgb))
    picked.sort(key=lambda t: t[0])
    print("最暗的 8 帧（中位亮度）：")
    for med, i, _ in picked[:8]:
        print("  帧 %4d  中位亮度 %.1f" % (i, med))

    for med, i, rgb in picked[:3]:
        y = luma(rgb)
        print("\n帧 %d（中位亮度 %.1f）各块大小下的暗部网格比：" % (i, med))
        for size in (4, 8, 16, 32, 64):
            rx, ry = grid_ratio(y, size)
            print("   %2dpx: 横向 %.3f  纵向 %.3f" % (size, rx, ry))
        # 三张对照图
        base = os.path.join(OUT, "f%04d" % i)
        Image.fromarray(rgb).save(base + "_raw.png")
        g = np.clip((y / 255.0) ** 0.45 * 255.0 * 2.2, 0, 255).astype(np.uint8)
        Image.fromarray(np.stack([g, g, g], axis=-1)).save(base + "_lift.png")
        # 网格增强：减去 16px 块内均值，突出块边界
        h, w = y.shape
        blk = y[:h - h % 16, :w - w % 16].reshape(h // 16, 16, w // 16, 16)
        means = blk.mean(axis=(1, 3), keepdims=True)
        resid = (blk - means).reshape(h - h % 16, w - w % 16)
        r = np.clip(128 + resid * 24.0, 0, 255).astype(np.uint8)
        Image.fromarray(np.stack([r, r, r], axis=-1)).save(base + "_grid.png")
        print("   导出: %s_{raw,lift,grid}.png" % base)

    # 段级对照：seg_02（最亮、最吵的那段）
    p2 = os.path.join(BASE, "seg_02.mp4")
    print("\nseg_02.mp4 各块大小下的暗部网格比（取 5 帧）：")
    acc = {s: [] for s in (4, 8, 16, 32, 64)}
    for i, rgb in frames(p2, step=38):
        y = luma(rgb)
        for size in acc:
            acc[size].append(grid_ratio(y, size))
    for size, v in acc.items():
        rx = float(np.nanmedian([a for a, _ in v]))
        ry = float(np.nanmedian([b for _, b in v]))
        print("   %2dpx: 横向 %.3f  纵向 %.3f" % (size, rx, ry))


if __name__ == "__main__":
    main()
