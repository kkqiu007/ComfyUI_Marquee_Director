# -*- coding: utf-8 -*-
"""本轮成片（PROJECT_NAME_FIX3）**逐帧**画质体检：模糊 + 方块，一次量完。

为什么要单独写一份：前几轮的清晰度对照（tools/probe_sharpness_matched.py）是**抽样**
（每 12 帧取 1），方块对照（tools/probe_blocks_visible.py）只挑**最暗的几帧**。用户这两
轮的说法是「画面模模糊糊」「还有小方块」，抽样 + 挑暗帧都回答不了"到底是整段都糊，
还是某几帧坏"——而这两种病因的代码位置完全不同：

  * 整段都低高频：参考图→VAE 编码→latent 分辨率这条链的问题（画幅/缩放/下采样）；
  * 个别帧掉清晰度：那几帧的 latent 解码或编码 CU 问题，看**接缝帧**最常见。

指标口径与上一轮**逐字保持一致**（LapVar / HF≥0.10 cyc/px / LF<0.05 / 暗部 8-16-32px
网格比），这样数字能和 docs §14、§16 里那些对照着读。加了 control：帧数与 manifest
必须对得上、帧尺寸必须正好是画布 544×960（否则 HF 归一化频率的门槛就变了）。

只读，不写项目目录。
"""
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import av
import numpy as np

PROJ = r"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_Marquee_Director"
RUN = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
       r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 544, 960
HANDOFF = 39                       # 12 video tokens -> 39 pixel frames（回放窗）


def metrics(g):
    """LapVar / 高频占比(≥0.10 cyc/px) / 低频占比(<0.05) —— 同上一轮口径。

    ★ 灰度和 RGB 都收：PyAV 在 NV12 源上 `to_image().convert("L")` 走的是默认矩阵，
    与本包 video_io 自算的 BT.709 不是一套（这个坑 §14 记过）。传 RGB 时这里自己按
    0.2126/0.7152/0.0722 合成 luma，保证与参考图对照时**同一把尺**。
    """
    a = np.asarray(g, dtype=np.float64)
    y = (0.2126 * a[..., 0] + 0.7152 * a[..., 1]
         + 0.0722 * a[..., 2]) if a.ndim == 3 else a
    lap = (-4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1]
           + y[1:-1, :-2] + y[1:-1, 2:])
    f = np.abs(np.fft.fftshift(np.fft.fft2(y))) ** 2
    h, w = y.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - h // 2, xx - w // 2) / max(h, w)
    tot = f.sum()
    return (float(lap.var()), float(f[r >= 0.10].sum() / tot),
            float(f[r < 0.05].sum() / tot))


_R = None


def grid_ratio(y, size, dark=40.0):
    """暗部「块边界相邻亮度差 / 块内相邻亮度差」，1.00 = 没有网格。"""
    m = y < dark
    h, w = y.shape
    dx = np.abs(np.diff(y, axis=1))
    mm = m[:, 1:] & m[:, :-1]
    cols = np.arange(1, w)
    on = (cols % size) == 0
    ma, mb = mm[:, on], mm[:, ~on]
    rx = float("nan")
    if ma.any() and mb.any() and dx[:, ~on][mb].mean() > 0:
        rx = float(dx[:, on][ma].mean()) / float(dx[:, ~on][mb].mean())
    dy = np.abs(np.diff(y, axis=0))
    mm2 = m[1:, :] & m[:-1, :]
    rows = np.arange(1, h)
    on2 = (rows % size) == 0
    ma2, mb2 = mm2[on2, :], mm2[~on2, :]
    ry = float("nan")
    if ma2.any() and mb2.any() and dy[~on2, :][mb2].mean() > 0:
        ry = float(dy[on2, :][ma2].mean()) / float(dy[~on2, :][mb2].mean())
    return rx, ry


def block_ratio(y, size=8):
    """全图（不只暗部）8×8 块效应：跨块边界差 ÷ 块内差。"""
    h, w = y.shape
    dx = np.abs(np.diff(y, axis=1))
    cols = np.arange(1, w)
    on = (cols % size) == 0
    rx = float(dx[:, on].mean()) / float(dx[:, ~on].mean())
    dy = np.abs(np.diff(y, axis=0))
    rows = np.arange(1, h)
    on2 = (rows % size) == 0
    ry = float(dy[on2, :].mean()) / float(dy[~on2, :].mean())
    return rx, ry


def q(v, p):
    return float(np.nanpercentile(v, p))


def run(seg, manifest_expect):
    path = os.path.join(RUN, seg + ".mp4")
    if not os.path.exists(path):
        print("%s 还没落盘，跳过" % seg)
        return None
    lap, hf, lf, b8x, b8y, g16 = [], [], [], [], [], []
    luma_med = []
    with av.open(path) as box:
        st = box.streams.video[0]
        n = 0
        for i, fr in enumerate(box.decode(st)):
            img = fr.to_image()
            if img.size != (W, H):
                raise SystemExit("control 失败：%s 第 %d 帧尺寸 %r != 画布 %r"
                                 "（HF 门槛是按 cyc/px 算的，尺寸一变数字就没法比）"
                                 % (seg, i, img.size, (W, H)))
            g = np.asarray(img.convert("RGB"))
            y = (0.2126 * g[..., 0] + 0.7152 * g[..., 1]
                 + 0.0722 * g[..., 2]).astype(np.float32)
            a, b, c = metrics(y)
            lap.append(a)
            hf.append(b)
            lf.append(c)
            rx, ry = block_ratio(y, 8)
            b8x.append(rx)
            b8y.append(ry)
            dx8, dy8 = grid_ratio(y, 16)
            g16.append(max(dx8, dy8))
            luma_med.append(float(np.median(y)))
            n += 1
    expect = manifest_expect.get(seg)
    print("\n======== %s  解码 %d 帧（manifest=%r）" % (seg, n, expect))
    assert expect is None or n == expect, "帧数与 manifest 不符：%d vs %d" % (n, expect)
    arrays = dict(lap=np.array(lap), hf=np.array(hf), lf=np.array(lf),
                  b8=np.maximum(np.array(b8x), np.array(b8y)),
                  g16=np.array(g16), med=np.array(luma_med))
    for label, a, b in (("回放窗 0-%d" % (HANDOFF - 1), 0, HANDOFF),
                        ("正片 %d-%d" % (HANDOFF, n - 1), HANDOFF, n)):
        print("  %-14s LapVar p10 %7.1f p50 %7.1f p95 %7.1f 最低帧 %d"
              % (label, q(arrays["lap"][a:b], 10), q(arrays["lap"][a:b], 50),
                 q(arrays["lap"][a:b], 95), a + int(np.argmin(arrays["lap"][a:b]))))
        print("  %-14s HF≥.10  p10 %.4f p50 %.4f p95 %.4f | LF<.05 p50 %.4f"
              % ("", q(arrays["hf"][a:b], 10), q(arrays["hf"][a:b], 50),
                 q(arrays["hf"][a:b], 95), q(arrays["lf"][a:b], 50)))
        print("  %-14s 8px 块比 p50 %.3f p95 %.3f max %.3f(帧%d) | 暗部16px网格 p50 %.2f p95 %.2f"
              % ("", q(arrays["b8"][a:b], 50), q(arrays["b8"][a:b], 95),
                 float(np.nanmax(arrays["b8"][a:b])),
                 a + int(np.nanargmax(arrays["b8"][a:b])),
                 q(arrays["g16"][a:b], 50), q(arrays["g16"][a:b], 95)))
    order = np.argsort(arrays["lap"])
    print("  最糊的 5 帧: " + "  ".join(
        "f%d(LapVar %.0f HF %.4f)" % (i, arrays["lap"][i], arrays["hf"][i])
        for i in order[:5]))
    ob = np.argsort(-np.nan_to_num(arrays["b8"]))
    print("  方块最重的 5 帧: " + "  ".join(
        "f%d(8px %.3f 暗16px %.2f)" % (i, arrays["b8"][i], arrays["g16"][i])
        for i in ob[:5]))
    os.makedirs(os.path.join(HERE, "sharpblock_" + seg), exist_ok=True)
    picks = sorted(set([int(order[0]), int(ob[0]), HANDOFF, HANDOFF + 1, n // 2]))
    with av.open(path) as box:
        st = box.streams.video[0]
        want = set(picks)
        for i, fr in enumerate(box.decode(st)):
            if i not in want:
                continue
            rgb = np.asarray(fr.to_image().convert("RGB"))
            out = os.path.join(HERE, "sharpblock_%s" % seg, "f%04d" % i)
            from PIL import Image
            Image.fromarray(rgb).save(out + "_full.png")
            cy = rgb.shape[0] // 2 - 128
            cx = rgb.shape[1] // 2 - 128
            crop = rgb[cy:cy + 256, cx:cx + 256]
            Image.fromarray(crop).save(out + "_crop2x.png")          # 原生 1:1
            Image.fromarray(crop).resize((512, 512), Image.NEAREST).save(
                out + "_crop2x_zoom.png")                            # 放大看块
            y = (0.2126 * crop[..., 0] + 0.7152 * crop[..., 1]
                 + 0.0722 * crop[..., 2]).astype(np.float32)
            blk = y.reshape(16, 16, 16, 16)       # 256×256 灰度 = 16×16 个 16px 块
            resid = (blk - blk.mean(axis=(1, 3), keepdims=True)).reshape(256, 256)
            r = np.clip(128 + resid * 24.0, 0, 255).astype(np.uint8)
            Image.fromarray(np.stack([r, r, r], -1)).save(out + "_grid.png")
    print("  导出 %d 帧（full / crop / grid）→ qc/sharpblock_%s" % (len(picks), seg))
    return dict(seg=seg, frames=n,
                lap=[round(float(v), 2) for v in arrays["lap"]],
                hf=[round(float(v), 5) for v in arrays["hf"]],
                b8=[round(float(v), 4) for v in arrays["b8"]],
                g16=[round(float(v) if np.isfinite(v) else -1, 3)
                     for v in arrays["g16"]])


def control_refs():
    """★ 已知答案的对照组：未压缩的输入参考图，同一把尺量 LapVar / HF / 8px 块比。

    没有这一行，"成片 8px 块比 1.46" 这种数字没法解释 —— 自然图像本身在 8 的整数倍
    列上并没有台阶，但如果指标算法有偏（比如把边缘当成块），干净图也会报高。今天已经
    在探针形状上栽过两次（§20.5 的 byte_rate、read_wav 的交织），所以这次先把**干净
    图应该长什么样**量出来。
    """
    from PIL import Image
    IN = r"D:\ComfyUI_windows_portable\ComfyUI\input"
    print("\n======== 对照：输入参考图（未压缩 PNG）")
    for name in ("Qwen_four_view__00014.png", "Qwen_four_view__00013.png",
                 "Qwen_four_view__00005.png", "image_sensenova_u16_t2i_00001_.png"):
        p = os.path.join(IN, name)
        if not os.path.exists(p):
            print("  %-40s 不在，跳过" % name)
            continue
        im = Image.open(p).convert("RGB")
        for tag, small in (("原生 %dx%d" % im.size, False), ("缩到画布", True)):
            a = np.asarray(im)
            if small:
                im2 = im.resize((W, H), Image.LANCZOS)
                a = np.asarray(im2)
            y = (0.2126 * a[..., 0] + 0.7152 * a[..., 1]
                 + 0.0722 * a[..., 2]).astype(np.float32)
            lv, hf, lf = metrics(y)
            bx, by = block_ratio(y, 8)
            gx, gy = grid_ratio(y, 16)
            print("  %-38s %-14s LapVar %8.1f HF %.4f | 8px 块比 %.3f/%.3f "
                  "| 暗16px %.2f" % (name if not small else "", tag, lv, hf,
                                     bx, by, max(gx, gy)))


def main():
    control_refs()
    man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    expect = {"seg_%02d" % (r["index"] + 1): r.get("length") for r in man["segments"]}
    print("manifest 期望帧数:", expect)
    out = {}
    for seg in ("seg_01", "seg_02", "seg_03", "seg_04", "seg_05"):
        r = run(seg, expect)
        if r:
            out[seg] = r
    with io.open(os.path.join(HERE, "sharp_block_real.json"), "w",
                 encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print("\n汇总写入 qc/sharp_block_real.json（%d 段）" % len(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
