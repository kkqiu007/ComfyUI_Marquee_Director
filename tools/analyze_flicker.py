# -*- coding: utf-8 -*-
"""只读：逐帧光照 / 频闪 / 画质测量（不改任何产物）。

背景
----
用户反馈「画质很差、画面光线不稳定还有频闪」。要判断问题出在哪一层，必须先
把成片逐帧量出来：

* **全局曝光泵动**（exposure pumping）—— 整帧亮度一起上下摆，典型成因是采样
  步数太少 / 蒸馏模型 + 高 CFG，模型每一步对全局亮度的估计不一致；
* **局部闪烁**（local flicker）—— 只有部分区域亮度抖动，典型成因是 VAE 分块
  解码的接缝、或者 latent 里某几个 token 数值不稳；
* **色温漂移**（colour cast drift）—— RGB 比例逐帧变化，参考图约束太弱时常见；
* **清晰度抖动**（sharpness pumping）—— Laplacian 方差逐帧起伏，说明细节在不
  断「糊一下又清楚一下」；
* **硬切**（hard cut）—— 单帧大跳变 + 大面积像素变化，这是内容变化，不是故障，
  必须和频闪区分开，否则会把正常镜头切换误报成闪烁。

本脚本只做测量与报告，不修补、不重编码、不改阈值去迁就结果。

用法
----
    python analyze_flicker.py <video> --out <dir> [--fps 24] [--grid 8x14]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw


def fnum(value):
    value = float(value)
    return value if math.isfinite(value) else None


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if not a.size:
        return {}
    return {
        "min": fnum(a.min()), "median": fnum(np.median(a)),
        "mean": fnum(a.mean()), "max": fnum(a.max()),
        "std": fnum(a.std()), "p05": fnum(np.percentile(a, 5)),
        "p95": fnum(np.percentile(a, 95)),
    }


def grid_means(gray, gh, gw):
    """把一帧切成 gh×gw 块，返回每块的平均亮度（float64）。"""
    h, w = gray.shape
    rows = np.linspace(0, h, gh + 1).astype(int)
    cols = np.linspace(0, w, gw + 1).astype(int)
    out = np.empty((gh, gw), dtype=np.float64)
    for r in range(gh):
        for c in range(gw):
            block = gray[rows[r]:rows[r + 1], cols[c]:cols[c + 1]]
            out[r, c] = float(block.mean()) if block.size else 0.0
    return out


def sign_flip_runs(d1, min_step=0.5):
    """相邻帧差符号来回翻转的帧号 —— 频闪最直接的指纹。

    正常运动/运镜的帧差符号是连续同向或随机游走；频闪是「亮-暗-亮-暗」，
    相邻两个帧差必然异号，而且两步的幅度都不小。
    """
    hits = []
    for i in range(2, len(d1)):
        a, b = d1[i - 1], d1[i]
        if a * b < 0 and abs(a) >= min_step and abs(b) >= min_step:
            hits.append(i)
    return hits


def analyse(path, fps, gh, gw, out_dir, sheet_frames=24):
    container = av.open(str(path))
    stream = container.streams.video[0]
    info = {
        "codec": stream.codec_context.name,
        "width": int(stream.width), "height": int(stream.height),
        "average_rate": str(stream.average_rate),
        "container_frame_count": int(stream.frames or 0),
        "pix_fmt": str(stream.codec_context.pix_fmt),
        "bit_rate": int(getattr(stream.codec_context, "bit_rate", 0) or 0),
    }
    y_mean, y_std, p01, p99 = [], [], [], []
    rgb_mean, sharp, changed = [], [], []
    grids = []
    thumbs = []
    prev = None
    for frame in container.decode(stream):
        rgb = frame.to_ndarray(format="rgb24")
        gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = gray_u8.astype(np.float32)
        y_mean.append(float(gray.mean()))
        y_std.append(float(gray.std()))
        p01.append(float(np.percentile(gray, 1)))
        p99.append(float(np.percentile(gray, 99)))
        rgb_mean.append([float(rgb[..., k].mean()) for k in range(3)])
        sharp.append(float(cv2.Laplacian(gray_u8, cv2.CV_64F).var()))
        grids.append(grid_means(gray, gh, gw))
        if prev is not None:
            changed.append(float((cv2.absdiff(prev, gray_u8) > 25).mean()))
        else:
            changed.append(0.0)
        prev = gray_u8
        thumbs.append(Image.fromarray(rgb).resize((120, 216), Image.Resampling.LANCZOS))
    container.close()

    n = len(y_mean)
    y = np.asarray(y_mean, dtype=np.float64)
    g = np.asarray(grids, dtype=np.float64)          # (n, gh, gw)
    changed = np.asarray(changed, dtype=np.float64)

    d1 = np.zeros(n)
    d1[1:] = np.diff(y)
    d2 = np.zeros(n)
    if n >= 3:
        d2[1:-1] = y[1:-1] - 0.5 * (y[:-2] + y[2:])

    # 局部（二阶）频闪：逐块算同样的 d2
    gd2 = np.zeros_like(g)
    if n >= 3:
        gd2[1:-1] = g[1:-1] - 0.5 * (g[:-2] + g[2:])
    gd1 = np.zeros_like(g)
    gd1[1:] = np.diff(g, axis=0)

    # 全局 vs 局部：块 d2 与整帧 d2 的相关性。全曝光泵动时所有块同向。
    sync = []
    if n >= 8 and float(np.abs(d2).sum()) > 1e-9:
        for r in range(gh):
            for c in range(gw):
                col = gd2[:, r, c]
                if float(np.abs(col).sum()) < 1e-9:
                    continue
                sync.append(float(np.corrcoef(col, d2)[0, 1]))
    sync = np.asarray(sync, dtype=np.float64) if sync else np.zeros(0)

    # 低频曝光泵动：12 帧滑动平均的起伏（正常镜头里它应该很平）。
    win = 12
    lowpass = []
    for i in range(n):
        lo = max(0, i - win // 2)
        hi = min(n, i + win // 2 + 1)
        lowpass.append(float(y[lo:hi].mean()))
    lowpass = np.asarray(lowpass, dtype=np.float64)

    # 色温 / 色彩偏移
    rgb = np.asarray(rgb_mean, dtype=np.float64)
    green = np.maximum(rgb[:, 1], 1e-6)
    rg = rgb[:, 0] / green
    bg = rgb[:, 2] / green

    # 清晰度与对比度的相对抖动（除以自身中位数，才跨画幅可比）
    sharp_a = np.asarray(sharp, dtype=np.float64)
    contrast_a = np.asarray(y_std, dtype=np.float64)
    sharp_med = float(np.median(sharp_a)) or 1e-9
    contrast_med = float(np.median(contrast_a)) or 1e-9
    sharp_rel = sharp_a / sharp_med
    contrast_rel = contrast_a / contrast_med

    flips = sign_flip_runs(d1, min_step=0.5)
    flips_strong = sign_flip_runs(d1, min_step=1.5)

    # 硬切：单帧大幅亮度跳变 + 大面积像素变化。频闪的 changed 很小。
    cuts = [i for i in range(1, n)
            if abs(d1[i]) >= 12.0 and changed[i] >= 0.35]

    # 局部**往复**闪烁：某一块的帧差符号在相邻两步里来回翻转，且两步幅度都不小。
    # 运动/运镜不会让同一块「亮-暗-亮-暗」，所以这是局部频闪最干净的指纹。
    # 硬切前后 ±2 帧要排除 —— 切点两侧的亮度台阶会伪造出大量翻转。
    near_cut = np.zeros(n, dtype=bool)
    for c in cuts:
        near_cut[max(0, c - 2):min(n, c + 3)] = True
    osc = np.zeros(n, dtype=bool)
    if n >= 3:
        prev_step = gd1[1:-1]
        this_step = gd1[2:]
        flip_mask = (prev_step * this_step < 0) & (np.abs(prev_step) >= 2.0) \
            & (np.abs(this_step) >= 2.0)
        osc[2:] = flip_mask.any(axis=(1, 2))
    osc_frames = [i for i in range(2, n) if osc[i] and not near_cut[i]]
    osc_block_count = int(((gd1[1:-1] * gd1[2:] < 0)
                           & (np.abs(gd1[1:-1]) >= 2.0)
                           & (np.abs(gd1[2:]) >= 2.0)).sum())
    quiet = [i for i in range(1, n) if not near_cut[i]]
    quiet_block_total = max(1, len(quiet) * gh * gw)

    # 分镜头统计：硬切把成片切成若干镜，每镜内部才谈得上「光线稳不稳」。
    # 整段一起算会把切点的亮度台阶混进频闪指标里，得出「没有问题」的假结论。
    bounds = [0] + list(cuts) + [n]
    per_shot = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        lo, hi = a + 1, max(a + 1, b - 1)
        if hi - lo < 3:
            continue
        sl = slice(lo, hi)
        per_shot.append({
            "frames": [a, b - 1], "count": b - a,
            "luma_mean": stats(y[sl]),
            "abs_d1_mean": fnum(np.abs(d1[sl]).mean()),
            "abs_d1_p95": fnum(np.percentile(np.abs(d1[sl]), 95)),
            "abs_d2_mean": fnum(np.abs(d2[sl]).mean()),
            "abs_d2_p95": fnum(np.percentile(np.abs(d2[sl]), 95)),
            "abs_d2_max": fnum(np.abs(d2[sl]).max()),
            "block_d2_mean": fnum(np.abs(gd2[sl]).mean()),
            "sharpness_rel": stats(sharp_rel[sl]),
            "contrast_rel": stats(contrast_rel[sl]),
            "r_over_g": stats(rg[sl]),
            "b_over_g": stats(bg[sl]),
        })

    # 分块解码接缝：把每帧的列/行亮度剖面（去掉帧均值）跨帧平均，
    # 看 tile 边界处是否有稳定台阶。
    seam = {}
    try:
        container = av.open(str(path))
        col_prof, row_prof = [], []
        for frame in container.decode(video=0):
            gray = cv2.cvtColor(frame.to_ndarray(format="rgb24"),
                                cv2.COLOR_RGB2GRAY).astype(np.float64)
            col_prof.append(gray.mean(axis=0) - gray.mean())
            row_prof.append(gray.mean(axis=1) - gray.mean())
        container.close()
        col = np.asarray(col_prof).mean(axis=0)
        row = np.asarray(row_prof).mean(axis=0)
        # 相邻列之间的台阶，跨帧平均后仍然很大就说明是固定接缝而非内容
        col_step = np.abs(np.diff(col))
        row_step = np.abs(np.diff(row))
        seam = {
            "column_step": stats(col_step),
            "row_step": stats(row_step),
            "column_step_max_at": int(np.argmax(col_step)) + 1,
            "row_step_max_at": int(np.argmax(row_step)) + 1,
            "column_step_top5": [
                {"col": int(i) + 1, "step": fnum(col_step[i])}
                for i in np.argsort(col_step)[::-1][:5]],
            "row_step_top5": [
                {"row": int(i) + 1, "step": fnum(row_step[i])}
                for i in np.argsort(row_step)[::-1][:5]],
        }
    except Exception as exc:                      # 剖面只是辅助证据，失败不影响主结论
        seam = {"error": repr(exc)}

    worst = sorted(range(1, max(n - 1, 2)), key=lambda i: abs(d2[i]), reverse=True)[:20]
    worst_flip = sorted(range(2, n), key=lambda i: abs(d1[i]) + abs(d1[i - 1]),
                        reverse=True)[:20]

    report = {
        "file": str(path),
        "video": info,
        "decoded_frames": n,
        "seconds_at_fps": n / float(fps),
        "grid": [gh, gw],
        "luma_mean": stats(y),
        "luma_mean_first_order_diff": stats(d1[1:]),
        "luma_mean_second_order_diff": stats(d2[1:-1]) if n >= 3 else {},
        "flicker": {
            "definition": "d2[i] = Y[i] - (Y[i-1] + Y[i+1]) / 2，单位 8bit 灰阶",
            "mean_abs_d2": fnum(np.abs(d2[1:-1]).mean()) if n >= 3 else None,
            "p95_abs_d2": fnum(np.percentile(np.abs(d2[1:-1]), 95)) if n >= 3 else None,
            "max_abs_d2": fnum(np.abs(d2[1:-1]).max()) if n >= 3 else None,
            "frames_abs_d2_ge_1": [i for i in range(1, n - 1) if abs(d2[i]) >= 1.0],
            "frames_abs_d2_ge_2": [i for i in range(1, n - 1) if abs(d2[i]) >= 2.0],
            "frames_abs_d2_ge_4": [i for i in range(1, n - 1) if abs(d2[i]) >= 4.0],
            "sign_flip_frames_step_ge_0.5": flips,
            "sign_flip_frames_step_ge_1.5": flips_strong,
            "hf_ratio_sum_abs_d2_over_sum_abs_d1":
                fnum(np.abs(d2[1:-1]).sum() / max(np.abs(d1[1:]).sum(), 1e-9)) if n >= 3 else None,
        },
        "local_flicker": {
            "block_d2": stats(np.abs(gd2[1:-1]).ravel()) if n >= 3 else {},
            "block_frames_abs_d2_ge_3": int((np.abs(gd2) >= 3.0).sum()),
            "block_frames_abs_d2_ge_6": int((np.abs(gd2) >= 6.0).sum()),
            "worst_block": (lambda idx: {
                "frame": int(idx[0]), "row": int(idx[1]), "col": int(idx[2]),
                "d2": fnum(gd2[idx]),
            })(np.unravel_index(int(np.argmax(np.abs(gd2))), gd2.shape)) if n >= 3 else None,
            "block_vs_global_d2_correlation": stats(sync),
            "interpretation": "相关性接近 1 = 全局曝光泵动；接近 0 = 局部/内容性抖动",
        },
        "exposure_pumping": {
            "rolling12_mean": stats(lowpass),
            "rolling12_range": fnum(lowpass.max() - lowpass.min()),
            "global_range": fnum(y.max() - y.min()),
        },
        "local_oscillation": {
            "definition": "同一网格块相邻两步帧差异号且两步 |d1|>=2（已排除硬切 ±2 帧）",
            "frames_with_oscillating_block": osc_frames,
            "frame_count": len(osc_frames),
            "block_step_pairs_ge_2": osc_block_count,
            "quiet_block_total": quiet_block_total,
            "rate": fnum(osc_block_count / float(quiet_block_total)),
        },
        "per_shot": per_shot,
        "colour": {
            "r_over_g": stats(rg), "b_over_g": stats(bg),
            "r_over_g_max_step": fnum(np.abs(np.diff(rg)).max()) if n > 1 else None,
            "b_over_g_max_step": fnum(np.abs(np.diff(bg)).max()) if n > 1 else None,
            "frames_rg_step_ge_0.05": [i for i in range(1, n) if abs(rg[i] - rg[i - 1]) >= 0.05],
            "frames_bg_step_ge_0.05": [i for i in range(1, n) if abs(bg[i] - bg[i - 1]) >= 0.05],
        },
        "sharpness_laplacian_var": stats(sharp_a),
        "sharpness_relative": stats(sharp_rel),
        "sharpness_rel_step": stats(np.abs(np.diff(sharp_rel))) if n > 1 else {},
        "contrast_luma_std": stats(contrast_a),
        "contrast_relative": stats(contrast_rel),
        "changed_fraction_gt25": stats(changed[1:]),
        "hard_cut_candidates": cuts,
        "top_second_order_frames": [
            {"frame": i, "time": i / float(fps), "d2": fnum(d2[i]),
             "y": fnum(y[i]), "changed": fnum(changed[i])} for i in worst],
        "top_sign_flip_frames": [
            {"frame": i, "time": i / float(fps), "d1_prev": fnum(d1[i - 1]),
             "d1": fnum(d1[i]), "changed": fnum(changed[i])} for i in worst_flip],
        "seam_profile": seam,
    }

    # 联系表：按 |d2| 排最差的帧，方便人工确认「是不是真的闪」
    out_dir.mkdir(parents=True, exist_ok=True)
    pick = sorted(set([0, n - 1] + worst[:sheet_frames - 2]))
    cols = 6
    rows = int(math.ceil(len(pick) / float(cols)))
    cell_w, cell_h = 120, 238
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "#181818")
    draw = ImageDraw.Draw(sheet)
    for pos, idx in enumerate(pick):
        x, y0 = (pos % cols) * cell_w, (pos // cols) * cell_h
        sheet.paste(thumbs[idx], (x, y0 + 22))
        draw.text((x + 4, y0 + 4),
                  "%03d %.2fs d2=%+.2f" % (idx, idx / float(fps), d2[idx]),
                  fill="white")
    sheet_path = out_dir / "flicker_worst_frames.jpg"
    sheet.save(sheet_path, quality=92)
    report["contact_sheet"] = str(sheet_path)

    with (out_dir / "flicker_per_frame.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        fields = ["frame", "time_seconds", "luma_mean", "luma_std", "luma_p01", "luma_p99",
                  "d1_luma", "d2_luma", "sharpness", "sharpness_rel", "contrast_rel",
                  "r_over_g", "b_over_g", "changed_fraction_gt25", "rolling12_luma",
                  "block_d2_max_abs", "block_d2_mean_abs"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i in range(n):
            writer.writerow({
                "frame": i, "time_seconds": "%.6f" % (i / float(fps)),
                "luma_mean": "%.4f" % y[i], "luma_std": "%.4f" % y_std[i],
                "luma_p01": "%.2f" % p01[i], "luma_p99": "%.2f" % p99[i],
                "d1_luma": "%.4f" % d1[i], "d2_luma": "%.4f" % d2[i],
                "sharpness": "%.4f" % sharp_a[i], "sharpness_rel": "%.4f" % sharp_rel[i],
                "contrast_rel": "%.4f" % contrast_rel[i],
                "r_over_g": "%.5f" % rg[i], "b_over_g": "%.5f" % bg[i],
                "changed_fraction_gt25": "%.6f" % changed[i],
                "rolling12_luma": "%.4f" % lowpass[i],
                "block_d2_max_abs": "%.4f" % float(np.abs(gd2[i]).max()),
                "block_d2_mean_abs": "%.4f" % float(np.abs(gd2[i]).mean()),
            })
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--grid", default="8x14")
    ap.add_argument("--json-name", default="flicker.json")
    args = ap.parse_args()
    gh, gw = (int(x) for x in args.grid.lower().split("x"))
    cv2.setNumThreads(2)
    report = analyse(args.video, args.fps, gh, gw, args.out)
    (args.out / args.json_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
