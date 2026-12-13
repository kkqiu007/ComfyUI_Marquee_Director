# -*- coding: utf-8 -*-
"""接缝连续性体检：对已渲好的会话逐道接缝给判定。

★ 为什么需要它（v0.1 新增）：

  ``tools/check_joins.py`` 回答的是"接缝的像素差比段内大多少倍"，它分不清
  **刻意的硬切**（跳变大是对的）与 **不受控的跳跃**（跳变大是事故）。
  这个问题在社区那边同样被撞到：``geiru/ComfyUI-Gong-Fan-H3-Director`` 的
  ``geiru_drop`` 与 ``Juh-ee/ComfyUI-H3-Guide`` 的 ``masked hold`` 都是为了
  解决"这段接缝到底接没接好"。

  本工具用 ``marquee_director/continuity.py`` 的探针，给每道接缝一个
  **可解释**的判定：

    ok          接缝正常
    hard_cut    刻意硬切（规划如此，或本段没有回放锚定）—— 不必处理
    stutter     复现窗口本身是静止画面，接缝读成卡顿（geiru_drop 场景）
    jump        不受控跳跃 —— 建议重渲这一段
    no_anchor   规划说有回放、画面里却找不到 —— 锚定没生效，接缝必然硬跳

★ 用法::

    python tools/check_seam_continuity.py <会话目录>
    python tools/check_seam_continuity.py <会话目录> --json
    python tools/check_seam_continuity.py <会话目录> --expect-replay 39

  会话目录里应该有 ``seg_01.mp4``、``seg_02.mp4`` …（``manifest.json`` 可选，
  有它就按拼接的**同一口径**取每道接缝该裁掉的帧数（本段裁的是上一段交出的
  ``handoff``，见 ``marquee_director/core/join_plan.py``），没有就靠画面自己推断）。

★ 只读：不改任何文件，不重渲，不删东西。
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import continuity as C   # noqa: E402
from marquee_director.core import join_plan     # noqa: E402

# 解码复用 continuity._decode（惰性 import av，单测环境不受影响）


def _segments(session_dir):
    """会话目录里的段文件，按编号排序。"""
    out = []
    for name in sorted(os.listdir(session_dir)):
        if not name.lower().endswith(".mp4"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem.startswith("seg_"):
            continue
        try:
            idx = int(stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        out.append((idx, os.path.join(session_dir, name)))
    out.sort()
    return out


def _frame_count(path):
    """尾巴文件有多少帧（工具自己数：``video_io`` 带 comfy，离线跑不动）。"""
    import av
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        if stream.frames:
            return int(stream.frames)
        return sum(1 for _ in container.decode(stream))


def _plan_skips(session_dir):
    """``段文件名主干 -> 拼接时该段开头要裁掉的帧数``（规划口径）。

    ★ 键是**文件名**，不是 manifest 的 ``index``：``index`` 是 0 基、``seg_NN``
      是 1 基。以前这里用文件名数字去查 ``index`` 键的表，"规划里有几帧回放"
      整体错位一段 —— 实测 5 段会话第 4 道接缝查到第 5 段的 ``handoff=0``，
      于是探针把一道真跳变判成「规划里就是硬切，不必处理」。体检工具最危险的
      失效不是误报，是**免检**。
    ★ 帧数本身读 :mod:`marquee_director.core.join_plan`（拼接用的就是它），
      不在工具里重抄一遍规则。
    ★ 值为 ``None`` 表示"规划压根没说"（上一段既没写 handoff 也没有尾巴），
      那种接缝退回纯像素判定 —— 说不上话就别装作说得出，判成 0 帧就是免检。
    """
    path = os.path.join(session_dir, "manifest.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return {}
    segs = data.get("segments") or data.get("shots") or []
    if isinstance(segs, dict):
        segs = list(segs.values())
    if not isinstance(segs, list) or len(segs) < 2:
        return {}
    if any(not isinstance(s, dict) or not s.get("file") for s in segs):
        return {}

    def tail_frames(index):
        stem = os.path.splitext(segs[index]["file"])[0]
        tail = os.path.join(session_dir, stem + ".tail.mp4")
        if not os.path.isfile(tail):
            return 0
        try:
            return _frame_count(tail)
        except Exception:
            return 0

    out = {}
    for index, seg in enumerate(segs):
        stem = os.path.splitext(seg["file"])[0]
        prev = segs[index - 1]
        if index == 0 or seg.get("hard_cut"):
            out[stem] = 0
        elif prev.get("handoff") is None and not prev.get("has_tail"):
            out[stem] = None
        else:
            out[stem] = join_plan.seam_skip(segs, index, session_dir, tail_frames)
    return out


def _expected_skip(plan_skips, override, path_b):
    """这道接缝（进入 ``path_b`` 这一段）规划上该裁几帧。

    ★ 按**段文件主干**查，不按编号：``--expect-replay`` 是人工强制，优先级最高；
      查不到（老 manifest 没写、或文件名不是 ``seg_NN``）就返回 ``None``，
      让探针退回纯像素判定 —— 而不是拿 ``0`` 当"规划说这是硬切"。
    """
    if override is not None:
        return int(override)
    return plan_skips.get(os.path.splitext(os.path.basename(path_b))[0])


def main():
    ap = argparse.ArgumentParser(description="接缝连续性体检")
    ap.add_argument("session", help="会话目录（含 seg_*.mp4）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--expect-replay", type=int, default=None,
                    help="强制把每道接缝当成有 N 帧回放（用于校验锚定是否生效）")
    ap.add_argument("--probe-frames", type=int, default=64,
                    help="每段取多少帧参与判定（默认 64）")
    args = ap.parse_args()

    session = args.session
    if not os.path.isdir(session):
        print("不是目录：%s" % session)
        return 2
    segs = _segments(session)
    if len(segs) < 2:
        print("会话里不足两段（找到 %d 段），没有接缝可判" % len(segs))
        return 2

    plan_skips = _plan_skips(session)
    rows = []
    for i in range(len(segs) - 1):
        num_a, path_a = segs[i]
        num_b, path_b = segs[i + 1]
        expected = _expected_skip(plan_skips, args.expect_replay, path_b)
        try:
            verdict = C.probe_files(path_a, path_b,
                                    expected_replay=expected,
                                    probe_frames=args.probe_frames)
        except Exception as exc:
            rows.append({"segment": num_b, "verdict": "error",
                         "reason": "判定失败：%s" % exc})
            continue
        row = {"segment": num_b, "prev_segment": num_a,
               "verdict": verdict["verdict"],
               "replay_frames": verdict["replay_frames"],
               "expected_replay": verdict.get("expected_replay"),
               "seam_diff": round(verdict["seam_diff"], 5),
               "inner_median": round(verdict["inner_median"], 5),
               "ratio": round(verdict["ratio"], 2),
               "reason": verdict["reason"]}
        rows.append(row)

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 0

    print("接缝连续性体检：%s" % session)
    print("=" * 72)
    print("%-6s %-12s %-8s %-10s %s"
          % ("接缝", "判定", "复现帧", "跳变", "说明"))
    for row in rows:
        print("%-6s %-12s %-8s %-10s %s" % (
            "→段%d" % row.get("segment", "?"),
            row.get("verdict", "?"),
            row.get("replay_frames", "-"),
            "%.4f" % row.get("seam_diff", 0.0),
            row.get("reason", "")))
    bad = [r for r in rows if r.get("verdict") in ("jump", "no_anchor")]
    if bad:
        print("")
        print("需要处理：%s" % "、".join("段%d" % r["segment"] for r in bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
