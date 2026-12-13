# -*- coding: utf-8 -*-
"""网格的**基周期**到底是几：把每一根候选边界线单独称重，而不是只看"倍数集合"的比值。

为什么要单独量：`tools/blockiness.py` 的比值是"所有 p 的整倍线"对"内部线"的平均。若基周期
是 8（编码器 8×8 DCT 块），那 p=8 的比值就该**最高**，p=16/32 只是它的子集，读数应当持平
或更低。成片实测却是 4px < 8px < 16px ≲ 32px 一路往上 —— 这只能是"16 的整倍线比 8 的
奇数倍线更脏"，也就是基周期 ≥16。但要坐实这一点，得**逐类线**比，不能靠集合平均推。

口径：把逐行/逐列差分的线按相位分成四组
    m8  : 8 的倍数但不是 16 的倍数
    m16 : 16 的倍数但不是 32 的倍数
    m32 : 32 的倍数但不是 64 的倍数
    inn : 都不是（地板）
每一组取"该帧内该组线的平均 |Δ|"，再对帧取中位数，最后统一除以同一帧的地板。
哪一档最高，周期就落在哪一档；若 m16 与 m32 都明显高于 m8，说明 16 与 32 同时有结构
（潜空间 tile 接缝的典型形状），而不是 DCT 块。

用法：python tools/grid_fundamental.py [mp4 ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blockiness import RUN, y_frames   # noqa: E402  同一套 Y 口径，别在这儿再写一遍

GROUPS = (("m8", 8, 16), ("m16", 16, 32), ("m32", 32, 64), ("inn", 0, 0))


def phases(arr):
    """返回 {轴: {组名: 该组线的平均 |Δ|}}，轴 'h'=逐列差分（竖直边界）、
    'v'=逐行差分（水平边界）。"""
    out = {}
    for ax, name in ((1, "h"), (0, "v")):
        d = np.abs(np.diff(arr, axis=ax))
        idx = np.arange(1, d.shape[ax], dtype=np.int64)
        base = d.mean()                     # 地板用整幅均值，与 §10 的口径一致
        row = {}
        for label, p, q in GROUPS:
            if p == 0:
                mask = np.ones(idx.size, dtype=bool)
                mask[(idx % 8) == 0] = False
            else:
                mask = (idx % p == 0) & (idx % q != 0)
            v = d.take(np.nonzero(mask), axis=ax).mean() if mask.any() else np.nan
            row[label] = float(v / max(base, 1e-9)) if np.isfinite(v) else np.nan
        out[name] = row
    return out


def main(argv):
    files = argv or ["PROJECT_NAME_FIX3.mp4"]
    for a in files:
        path = a if os.path.sep in a else os.path.join(RUN, a)
        if not os.path.exists(path):
            print("!! 没有这个文件：%s" % path)
            continue
        acc = {}
        n = 0
        for y in y_frames(path, limit=int(os.environ.get("GRID_MAX_FRAMES", "300"))):
            for axn, row in phases(y).items():
                for label, val in row.items():
                    acc.setdefault((axn, label), []).append(val)
            n += 1
        print("== %s  %d 帧（比值统一以整幅均值为分母）"
              % (os.path.basename(path), n))
        for axn in ("h", "v"):
            line = "   %s 轴（%s边界）:" % (axn, "竖直" if axn == "h" else "水平")
            for label, _p, _q in GROUPS:
                vals = sorted(v for v in acc[(axn, label)] if v == v)
                med = vals[len(vals) // 2] if vals else float("nan")
                line += "  %s %.4f" % (label, med)
            print(line)


if __name__ == "__main__":
    main(sys.argv[1:])
