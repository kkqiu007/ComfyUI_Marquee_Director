# -*- coding: utf-8 -*-
"""只读：复算 engine.decoder_color_noise 的逐帧覆盖率，并把坏块掩膜画出来。

目的：上一轮把 seg_01 帧 35--123 判成「大面积彩色块」，但这些帧肉眼是干净的。
必须搞清楚到底是检测器误报，还是肉眼看不出来的轻微损坏 —— 因为这决定质量门
上线后是「拦住坏片」还是「把正常片全部打回重渲」。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np
import torch

BLOCK = 16
RESIDUAL_LIMIT = 0.045
NEIGHBOR_LIMIT = 0.075
FRACTION_LIMIT = 0.20


def block_metrics(batch):
    """batch: [T,H,W,3] float 0..1 -> (residual, neighbour) 每块每通道无关的 [T,GH,GW]。"""
    blocks = torch.nn.functional.avg_pool2d(
        batch.permute(0, 3, 1, 2), kernel_size=BLOCK, stride=BLOCK)
    padded = torch.nn.functional.pad(blocks, (1, 1, 1, 1), mode="replicate")
    neighbourhoods = padded.unfold(2, 3, 1).unfold(3, 3, 1)
    median = neighbourhoods.reshape(*blocks.shape, 9).median(dim=-1).values
    residual = (blocks - median).abs().mean(dim=1)
    neighbourhood_spread = (
        (neighbourhoods.reshape(*blocks.shape, 9)
         - median[..., None]).abs().median(dim=-1).values).mean(dim=1)
    neighbours = torch.nn.functional.pad(blocks, (1, 1, 1, 1), mode="replicate")
    centre = neighbours[:, :, 1:-1, 1:-1]
    neighbour = (
        (centre - neighbours[:, :, :-2, 1:-1]).abs()
        + (centre - neighbours[:, :, 2:, 1:-1]).abs()
        + (centre - neighbours[:, :, 1:-1, :-2]).abs()
        + (centre - neighbours[:, :, 1:-1, 2:]).abs()
    ).mean(dim=1) / 4.0
    return residual, neighbour, median, neighbourhood_spread, blocks


def main():
    video = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("color_noise_probe")
    out.mkdir(parents=True, exist_ok=True)
    container = av.open(str(video))
    frames = []
    for frame in container.decode(video=0):
        frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).float() / 255.0)
    container.close()
    print("decoded", len(frames), frames[0].shape, flush=True)

    fractions, resid_stats, neigh_stats, alt_fractions = [], [], [], []
    masks = []
    for start in range(0, len(frames), 16):
        batch = torch.stack(frames[start:start + 16])
        residual, neighbour, median, spread, blocks = block_metrics(batch)
        bad = (residual > RESIDUAL_LIMIT) & (neighbour > NEIGHBOR_LIMIT)
        # 备选判据：偏差必须显著大于「邻域自身的离散度」。正常边缘处邻域本来就不
        # 一致（dev ≈ spread），真正的孤立坏块是邻域彼此一致、只有它自己跳出去。
        isolated = bad & (residual > 3.0 * (spread + 0.02))
        fractions.extend(bad.float().mean(dim=(1, 2)).cpu().tolist())
        alt_fractions.extend(isolated.float().mean(dim=(1, 2)).cpu().tolist())
        resid_stats.extend(residual.mean(dim=(1, 2)).cpu().tolist())
        neigh_stats.extend(neighbour.mean(dim=(1, 2)).cpu().tolist())
        masks.append((bad, residual, neighbour, median, spread, blocks))
        del batch, residual, neighbour, median, spread, blocks

    fractions = np.asarray(fractions)
    alt = np.asarray(alt_fractions)
    order = np.argsort(fractions)[::-1]
    summary = {
        "video": str(video),
        "frames": len(fractions),
        "thresholds": {"block": BLOCK, "residual_limit": RESIDUAL_LIMIT,
                       "neighbor_limit": NEIGHBOR_LIMIT, "fraction_limit": FRACTION_LIMIT},
        "fraction_stats": {"min": float(fractions.min()), "median": float(np.median(fractions)),
                           "mean": float(fractions.mean()), "max": float(fractions.max()),
                           "p95": float(np.percentile(fractions, 95))},
        "frames_over_limit": [int(i) for i in np.where(fractions > FRACTION_LIMIT)[0]],
        "top15_by_fraction": [{"frame": int(i), "fraction": float(fractions[i])} for i in order[:15]],
        "bottom15_by_fraction": [{"frame": int(i), "fraction": float(fractions[i])} for i in order[-15:]],
        "mean_block_residual": float(np.mean(resid_stats)),
        "mean_block_neighbour": float(np.mean(neigh_stats)),
        "isolated_fraction_stats": {"min": float(alt.min()), "median": float(np.median(alt)),
                                    "mean": float(alt.mean()), "max": float(alt.max()),
                                    "p95": float(np.percentile(alt, 95))},
        "isolated_frames_over_limit": [int(i) for i in np.where(alt > FRACTION_LIMIT)[0]],
        "isolated_top10": [{"frame": int(i), "fraction": float(alt[i])}
                           for i in np.argsort(alt)[::-1][:10]],
    }
    (out / "probe_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 画掩膜：最差帧、中位帧、最干净帧各一张，红色 = 被判坏块
    from PIL import Image, ImageDraw

    def overlay(index):
        batch_index, pos = divmod(index, 16)
        if batch_index >= len(masks):
            return
        bad, residual, neighbour, median, spread, blocks = masks[batch_index]
        h, w = bad.shape[1], bad.shape[2]
        img = (frames[index].numpy() * 255).astype(np.uint8)
        mask = bad[pos].numpy()
        big = np.kron(mask, np.ones((BLOCK, BLOCK), dtype=bool))[:img.shape[0], :img.shape[1]]
        tint = img.copy()
        tint[big] = (tint[big] * 0.35 + np.array([255, 0, 0]) * 0.65).astype(np.uint8)
        res = residual[pos].numpy()
        nba = neighbour[pos].numpy()
        med = median[pos].numpy()
        spd = spread[pos].numpy()
        strip = np.zeros((64, img.shape[1], 3), dtype=np.uint8)
        heat = np.clip(res / max(res.max(), 1e-6), 0, 1)
        heat = np.kron(heat, np.ones((BLOCK, BLOCK), dtype=np.float32))[:64, :img.shape[1]]
        strip[..., 0] = (heat * 255).astype(np.uint8)
        combined = np.concatenate([tint, strip], axis=0)
        path = out / ("frame_%03d_frac_%.3f.png" % (index, fractions[index]))
        Image.fromarray(combined).save(path)
        print("wrote", path.name,
              "grid %dx%d" % (h, w),
              "residual max %.3f mean %.3f" % (float(res.max()), float(res.mean())),
              "neighbour max %.3f mean %.3f" % (float(nba.max()), float(nba.mean())),
              "luma_of_median mean %.3f" % float(med.mean()),
              "neighbourhood_spread mean %.3f p95 %.3f" % (
                  float(spd.mean()), float(np.percentile(spd, 95))), flush=True)

    for idx in [int(order[0]), int(order[len(order) // 2]), int(order[-1])]:
        overlay(idx)


if __name__ == "__main__":
    main()
