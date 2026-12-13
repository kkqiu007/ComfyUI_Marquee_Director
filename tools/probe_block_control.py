# -*- coding: utf-8 -*-
"""只读：证明暗部台阶是不是「真的对齐 16 像素网格」。

probe_blocking.py 只算了 8/16 两个网格，比值 1.2~1.4 说明暗部相邻差在网格线上
更大，但单看这个数不能排除「暗部本来噪声就大、任何切分都一样」。
这里加一组**对照网格**：11/13/17 是质数，与 16 几乎不对齐
（13 的边界里只有 1/16 落在 16 的倍数上，17 只有 1/16）。
若真实存在 16 像素晶格，则 grid16 的比值必须显著高于对照；若是噪声/内容，对照
网格应与 16 一样高。这个判据不依赖任何阈值，也不涉及修改成片。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_blocking import blocking_index, luma  # noqa: E402

GRIDS = (8, 16, 11, 13, 17)


def main():
    video = Path(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    step = int(sys.argv[3]) if len(sys.argv) > 3 else 6

    container = av.open(str(video))
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
    container.close()
    print("decoded", len(frames), flush=True)

    rows = []
    for index in range(0, len(frames), step):
        y = luma(frames[index])
        entry = {"frame": index, "dark_fraction": float((y < 0.20).mean())}
        for grid in GRIDS:
            (hx, _), (vy, _) = blocking_index(y, grid)
            entry["g%d" % grid] = {"x": hx, "y": vy}
        rows.append(entry)

    summary = {"video": str(video), "sampled": len(rows), "rows": rows}
    (out / "grid_control.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("grid  axis  n   median   p95    max")
    stats = {}
    for grid in GRIDS:
        for axis in ("x", "y"):
            vals = [r["g%d" % grid][axis] for r in rows if r["g%d" % grid][axis] is not None]
            if not vals:
                continue
            vals.sort()
            med = float(np.median(vals))
            stats["g%d_%s" % (grid, axis)] = med
            print("%4d  %s   %3d  %.3f  %.3f  %.3f" % (
                grid, axis, len(vals), med, vals[max(0, int(len(vals) * 0.95) - 1)], vals[-1]))
    control = [stats[k] for k in stats if not k.startswith(("g8_", "g16_"))]
    if control and "g16_y" in stats:
        print("control median of medians %.3f ; g16_y median %.3f ; g16_x median %.3f" % (
            float(np.median(control)), stats["g16_y"], stats.get("g16_x", float("nan"))))


if __name__ == "__main__":
    main()
