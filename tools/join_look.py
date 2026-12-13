# -*- coding: utf-8 -*-
"""成片接缝附近逐帧看：-9.3 dB 那道（成片第 753 帧）到底是哪种跳。

check_joins 报的只有「接缝那一对帧的 PSNR 比邻域低 9.3 dB」，它回答不了下一
步该怎么修：
  · 单帧闪光（一帧黑/一帧白）→ 生成端的瞬时崩，属花屏家族
  · 运动量突增（前后都在动，只是这一跳特别大）→ 复现带结束后模型突然加速
  · 复现带尾部就漂了（切点两侧本就不像）→ 锚定衰减，属 latent 复现精度
  · 画面在接缝前后各冻一段再接 → 读成卡顿（stutter）

所以这里把接缝前后各 40 帧的逐帧量都打出来：相邻帧 PSNR、平均亮度、亮度台阶、
以及「这一帧对上一段的对应帧」像不像。流式解码，内存恒定。

跑法：PYTHONIOENCODING=utf-8 python join_look.py
"""

import json
import os
import sys

import numpy as np

SESSION = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
           r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
SEG_LEN = [294, 192, 345, 345, 243]
HANDOFF = [39, 39, 39, 39, 0]
FPS = 24
HALF = 40


def gray_stream(path, start=None, stop=None):
    """流式解灰度帧，返回 [(index, arr)]；start/stop 是帧号区间（含 start 不含 stop）。"""
    import av
    out = []
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if stop is not None and i >= stop:
                break
            if start is not None and i < start:
                continue
            out.append((i, frame.to_ndarray(format="gray").astype(np.float32)))
    return out


def cuts():
    """成片里每道接缝的帧号（与 tools/check_joins.py 同口径）。"""
    out = []
    cut = 0
    for i in range(len(SEG_LEN) - 1):
        cut += SEG_LEN[i] - (HANDOFF[i - 1] if i else 0)
        out.append(cut)
    return out


def main():
    film = os.path.join(SESSION, "PROJECT_NAME_FIX3.mp4")
    rows = []
    for n, cut in enumerate(cuts(), start=1):
        lo = max(0, cut - HALF)
        hi = cut + HALF
        frames = gray_stream(film, lo, hi)
        idx = [i for i, _ in frames]
        arr = np.stack([f for _, f in frames]) / 255.0
        lum = arr.mean(axis=(1, 2))
        d = np.abs(np.diff(arr, axis=0)).mean(axis=(1, 2))
        # 逐对 PSNR（灰度、0..1）—— 与 check_joins 的 RGB 口径同数量级但不同值，
        # 这里要的是形状（谁比谁大几倍），不是绝对 dB。
        pairs = []
        for k in range(arr.shape[0] - 1):
            mse = float(((arr[k] - arr[k + 1]) ** 2).mean())
            pairs.append(float("inf") if mse == 0 else
                         10.0 * float(np.log10(1.0 / mse)))
        j = idx.index(cut - 1) if (cut - 1) in idx else None
        if j is None:
            rows.append({"join": n, "error": "cut index not decoded"})
            continue
        win = d[max(0, j - HALF // 2):j]
        after = d[j + 1:j + 1 + HALF // 2]
        base = float(np.median(np.concatenate([win, after]))) if len(win) + len(after) else 0.0
        rows.append({
            "join": n,
            "cut_frame": cut,
            "cut_seconds": round(cut / float(FPS), 3),
            "jump_mad_gray01": round(float(d[j]), 4),
            "jump_psnr_db": round(pairs[j], 1) if np.isfinite(pairs[j]) else "inf",
            "local_median_mad": round(base, 4),
            "ratio_to_local": round(float(d[j]) / base, 2) if base > 1e-9 else None,
            "worst_pair_in_window": round(float(max(d)), 4),
            "worst_pair_frame": int(idx[int(np.argmax(d))]),
            "lum_before": round(float(lum[j]), 4),
            "lum_after": round(float(lum[j + 1]), 4),
            "lum_step": round(float(lum[j + 1] - lum[j]), 4),
            "lum_range_window": [round(float(lum.min()), 4),
                                 round(float(lum.max()), 4)],
            "lum_jumps_gt_0.05": [int(idx[t]) for t in
                                  np.nonzero(np.abs(np.diff(lum)) > 0.05)[0]],
            "near_zero_pairs_18frames": [int(idx[t]) for t in
                                         np.nonzero(d <= 0.004)[0]],
            "mad_around_cut": [round(float(x), 4) for x in
                               d[max(0, j - 6):j + 7]],
            "frames_around_cut": [int(x) for x in
                                  idx[max(0, j - 6):j + 7]],
        })

    print(json.dumps({"fps": FPS, "half_window": HALF, "joins": rows},
                     ensure_ascii=False, indent=1))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "join_look.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
