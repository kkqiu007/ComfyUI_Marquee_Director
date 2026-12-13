# -*- coding: utf-8 -*-
"""真实会话上量接缝复现窗口的逐帧 NCC —— 判 continuity.no_anchor 是不是假警报。

背景（为什么要量，而不是直接改阈值）：
  02:00:19 的出片日志报了 段2/段3/段4「接缝连续性 no_anchor（复现 0 帧 / 预期 39
  帧）：锚定没有生效，接缝必然硬跳」，同时 段5 ok（39/39）。同一批文件上
  tools/check_joins.py 的锚定保真度是 23.6 / 23.9 / 26.5 / 26.2 dB，不相关区间
  底线 10.8~14.7 dB —— 四道缝都远在底线之上。两个结论互相打脸，必须量第三方
  证据：find_replay_window 在 k=39 处的最差帧 NCC 到底是多少，0.95 的门槛离它多远。

要量的假设：
  H1 回放是「重演」不是「拷贝」（video_io.py 里已有原话：帧与帧之间本就有相位
     差），所以 offset=0 的最差帧 NCC 可能整段低于 0.95 → 39 帧窗口必然不通过。
  H2 若是 H1，允许 ±小相位后 NCC 抬起来，说明信号在，只是判据的对齐假设错了。
  H3 若是降采样（PROBE_STEP=2）把 NCC 洗掉了，全分辨率应当明显更高。
  控制组：把「上一段尾」对「下一段的中段」，那才是真·不复现的地板。

只读，不改任何文件。跑法：
  PYTHONIOENCODING=utf-8 python seam_ncc_real.py
"""

import json
import os
import sys

PACK = r"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_Marquee_Director"
SESSION = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
           r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
sys.path.insert(0, PACK)

import numpy as np  # noqa: E402
from marquee_director import continuity as C  # noqa: E402

EXPECT = 39
MAX_SHIFT = 8


def ncc_pair(a, b):
    """两组等长帧序列的逐帧 NCC（与 _window_ncc 同口径，含纯色退路）。"""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    la = a.mean(axis=(1, 2))
    lb = b.mean(axis=(1, 2))
    aa = a - la.reshape(-1, 1, 1)
    bb = b - lb.reshape(-1, 1, 1)
    na = np.sqrt((aa * aa).sum(axis=(1, 2)))
    nb = np.sqrt((bb * bb).sum(axis=(1, 2)))
    fa = aa.reshape(a.shape[0], -1)
    fb = bb.reshape(b.shape[0], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (fa * fb).sum(axis=1) / (na * nb)
    flat = (na < 1e-6) | (nb < 1e-6)
    if flat.any():
        v = np.where(flat, 1.0 - np.abs(la - lb) * 4.0, v)
    v = np.where(np.isfinite(v), v, 0.0)
    return v


def curve_offset0(tail, head, ks):
    """生产代码的口径：cur[:k] 对 prev[-k:]，取最差帧。"""
    out = {}
    for k in ks:
        if k > tail.shape[0] or k > head.shape[0]:
            continue
        out[k] = float(ncc_pair(tail[-k:], head[:k]).min())
    return out


def curve_shift(tail, head, k, max_d):
    """相位容差：回放带不保证正好贴在最边上时，往后挪几帧能不能对上。

    两个方向分开量（写成带符号单偏移很容易把 offset=0 那一格算成别的配对，
    第一版就踩了这个坑：3->4 的 offset0 报 0.27，而 curve_offset0 报 0.91）：
      a) 回放带在 cur 里迟到 d 帧      cur[d:d+k]  ↔  tail[-k:]
      b) 回放带在 prev 里提前 d 帧结束 tail[-k-d:-d] ↔  head[:k]
    d=0 两种都退化成生产口径，应当与 curve_offset0 的 k 值一模一样 —— 断言它。
    """
    out = {"a": {}, "b": {}}
    for d in range(0, max_d + 1):
        if d + k <= head.shape[0]:
            out["a"][d] = float(ncc_pair(tail[-k:], head[d:d + k]).min())
        if d == 0 or (k + d <= tail.shape[0]):
            lo = tail.shape[0] - k - d
            hi = tail.shape[0] - d
            out["b"][d] = float(ncc_pair(tail[lo:hi], head[:k]).min())
    return out


def mad_curve(tail, head, k):
    return float(np.abs(tail[-k:] - head[:k]).mean())


def main():
    segs = [os.path.join(SESSION, "seg_%02d.mp4" % i) for i in range(1, 6)]
    ks = list(range(2, 65))
    res = {"expect_replay": EXPECT, "tol": C.REPLAY_NCC,
           "probe_step": C.PROBE_STEP, "seams": [], "controls": []}

    for i in range(len(segs) - 1):
        prev, cur = segs[i], segs[i + 1]
        tail = C._decode(prev, tail=64)
        head = C._decode(cur, head=64)
        if tail is None or head is None:
            res["seams"].append({"pair": "%d->%d" % (i + 1, i + 2),
                                 "error": "decode failed"})
            continue
        c0 = curve_offset0(tail, head, ks)
        at39 = c0.get(EXPECT)
        pass_k = [k for k, v in sorted(c0.items(), reverse=True)
                  if v >= C.REPLAY_NCC]
        sh = curve_shift(tail, head, EXPECT, MAX_SHIFT)
        # 一致性断言：d=0 必须与生产口径同值，否则这个探针本身不可信
        assert abs(sh["a"][0] - at39) < 1e-6 and abs(sh["b"][0] - at39) < 1e-6, (
            "shift d=0 != offset0: %s %s %s" % (sh["a"][0], sh["b"][0], at39))
        best_a = max(sh["a"].items(), key=lambda kv: kv[1])
        best_b = max(sh["b"].items(), key=lambda kv: kv[1])
        best_pair = best_a if best_a[1] >= best_b[1] else best_b
        # 窗口内逐帧分布：是「整窗都差一点」还是「个别帧拖后腿」
        v39 = ncc_pair(tail[-EXPECT:], head[:EXPECT])
        below = [int(j) for j in np.nonzero(v39 < C.REPLAY_NCC)[0]]
        # 全分辨率对照（H3）：只改 PROBE_STEP，判据完全不变
        full = None
        if C.PROBE_STEP == 2:
            old = C.PROBE_STEP
            C.PROBE_STEP = 1
            try:
                tf = C._decode(prev, tail=64)
                hf = C._decode(cur, head=64)
            finally:
                C.PROBE_STEP = old
            if tf is not None and hf is not None:
                full = curve_offset0(tf, hf, [EXPECT]).get(EXPECT)
        res["seams"].append({
            "pair": "%d->%d" % (i + 1, i + 2),
            "worst_ncc_at39": None if at39 is None else round(at39, 4),
            "worst_ncc_at39_fullres": None if full is None else round(full, 4),
            "best_passing_k": max(pass_k) if pass_k else 0,
            "max_worst_ncc_any_k": round(max(c0.values()), 4),
            "argmax_k": max(c0.items(), key=lambda kv: kv[1])[0],
            "shift_a": {str(o): round(v, 4) for o, v in sorted(sh["a"].items())},
            "shift_b": {str(o): round(v, 4) for o, v in sorted(sh["b"].items())},
            "best_shift": {"family": "a" if best_a[1] >= best_b[1] else "b",
                           "d": best_pair[0],
                           "worst_ncc": round(best_pair[1], 4)},
            "at39_frames": {"min": round(float(v39.min()), 4),
                            "p10": round(float(np.percentile(v39, 10)), 4),
                            "median": round(float(np.median(v39)), 4),
                            "mean": round(float(v39.mean()), 4),
                            "below_tol": len(below),
                            "below_tol_total": int(v39.size),
                            "below_idx": below},
            "mad_at39_gray01": round(mad_curve(tail, head, EXPECT), 4),
            "production_verdict": C.probe_files(prev, cur,
                                                expected_replay=EXPECT)
            .get("verdict"),
        })

    # 控制组：真的没有复现时最差帧 NCC 落在哪儿
    for i in range(len(segs)):
        cur = segs[i]
        tail = C._decode(cur, tail=64)
        if tail is None:
            continue
        # (a) 自己对中段
        mid = C._decode(cur, head=64)
        # (b) 跨段：seg_i 尾 对 seg_{i+2} 头
        far = None
        if i + 2 < len(segs):
            far = C._decode(segs[i + 2], head=64)
        row = {"pair": "%d self-head" % (i + 1)}
        if mid is not None:
            v = ncc_pair(tail[-EXPECT:], mid[:EXPECT])
            row["worst_ncc_at39"] = round(float(v.min()), 4)
            row["median_ncc_at39"] = round(float(np.median(v)), 4)
            row["below_tol"] = int((v < C.REPLAY_NCC).sum())
            row["mad_at39_gray01"] = round(
                float(np.abs(tail[-EXPECT:] - mid[:EXPECT]).mean()), 4)
        if far is not None:
            v = ncc_pair(tail[-EXPECT:], far[:EXPECT])
            row["worst_ncc_at39_skip1"] = round(float(v.min()), 4)
            row["median_ncc_at39_skip1"] = round(float(np.median(v)), 4)
            row["below_tol_skip1"] = int((v < C.REPLAY_NCC).sum())
            row["mad_at39_skip1"] = round(
                float(np.abs(tail[-EXPECT:] - far[:EXPECT]).mean()), 4)
        res["controls"].append(row)

    # 判据选型：把「最差帧」和「窗口中位数」两个口径在真锚定 / 真不复现上分开列
    anchored = [s for s in res["seams"] if s.get("worst_ncc_at39") is not None]
    ctrl = [c for c in res["controls"] if "worst_ncc_at39" in c]
    res["summary"] = {
        "tol": C.REPLAY_NCC,
        "anchored_worst": [s["worst_ncc_at39"] for s in anchored],
        "anchored_median": [s["at39_frames"]["median"] for s in anchored],
        "anchored_below_tol": ["%d/%d" % (s["at39_frames"]["below_tol"],
                                         s["at39_frames"]["below_tol_total"])
                               for s in anchored],
        "floor_worst": [c["worst_ncc_at39"] for c in ctrl],
        "floor_median": [c["median_ncc_at39"] for c in ctrl],
        "seam_worst": [min(c["worst_ncc_at39"] for c in ctrl),
                       max(s["worst_ncc_at39"] for s in anchored)],
        "seam_median": [min(c["median_ncc_at39"] for c in ctrl),
                        max(s["at39_frames"]["median"] for s in anchored)],
    }

    print(json.dumps(res, ensure_ascii=False, indent=1))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "seam_ncc_real.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
