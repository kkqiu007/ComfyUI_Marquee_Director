# -*- coding: utf-8 -*-
"""v49 回归：渲**前**的剧本切点预检（2026-12-11 成片接缝对账带出来的缺口）。

来历：切点核对（``cut_plan_match``）一直挂在渲完之后的逐段指标里，于是两类
**纯算术**就能发现的问题 —— ① 剧本把刀写在段首回放窗里（拼接整窗裁掉，成片根本没有
这一刀）；② 两个镜号撞在同一秒（模型在那一秒只可能落一刀）—— 都要等一整段 GPU
时间（本机 8 秒素材约 20 分钟）才在日志里出声。今天三份素材的实测里 ① ② 都出现过
（剧本写过 S3/S4 同@2.200s），所以把判据搬到规划阶段，只报不改。

这里钉的是**口径一致**，不是文案：预检与渲后核对必须对同一份剧本给出同一批镜号，
否则同一个问题会有两份互相矛盾的真相（本项目反复踩过：见 v27 / v35 / v47）。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v49_cut_preflight.py
"""
import ast
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEFS = ("_percentile", "_shot_boundaries", "cut_plan_match",
        "cut_plan_preflight", "cut_preflight_note",
        # 渲后侧也要抽出来：v49 只钉了渲**前**，而"写在段外"这笔账两处出口都得说同一句话
        "cut_plan_clean", "cut_plan_note")
CONSTS = ("FPS", "CUT_MAD_BASE_FLOOR", "CUT_MAD_BODY_MULT", "CUT_MAD_UNSCRIPTED_MULT",
          "CUT_PLAN_TOLERANCE_S", "CUT_PLAN_LATE_S", "CUT_PLAN_GRID_FRAMES")


def _engine_namespace():
    """只抽这几个纯标量函数 —— engine.py 顶层 import torch/comfy，不给整条链打桩。"""
    path = os.path.join(ROOT, "marquee_director", "engine.py")
    with open(path, "r", encoding="utf8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    ns = {name: None for name in CONSTS}
    ns["math"] = math
    picked = [node for node in tree.body
              if (isinstance(node, ast.FunctionDef) and node.name in DEFS)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in ns for t in node.targets))]
    missing = set(DEFS) - {n.name for n in picked if isinstance(n, ast.FunctionDef)}
    if missing:
        raise AssertionError("engine.py 里抽不到：%s" % sorted(missing))
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), path, "exec"), ns)
    return ns


NS = _engine_namespace()
RATE = 24.0
HEAD = 39                      # 段首回放窗：12 个 video token = 39 帧 = 1.625 s
TOL = NS["CUT_PLAN_TOLERANCE_S"]


def script(*marks):
    """按真实剧本的形状造提示词：Shot 1 带 00:00.000 且正文里提一句 1.6 秒。"""
    lines = ["[Shot 1] 00:00.000 opens on an exact replay; no new cut before 1.6s."]
    for num, stamp in marks:
        lines.append("[Shot %d] At %s the shot settles." % (num, stamp))
    lines.append("(appears in [Shot 2], [Shot 3]) never typeset it.")
    return "\n".join(lines)


def preflight(marks, replay=HEAD / RATE, segment=None):
    return NS["cut_plan_preflight"](script(*marks), replay, fps=RATE,
                                    segment_seconds=segment)


def kinds(items):
    return sorted((e["kind"], tuple(e["shots"])) for e in items)


class PreflightTests(unittest.TestCase):
    def test_1_no_timestamps_is_silent(self):
        self.assertEqual(NS["cut_plan_preflight"]("", HEAD / RATE, fps=RATE), [])
        self.assertEqual(NS["cut_plan_preflight"](
            "just prose, no shot marks at all", HEAD / RATE, fps=RATE), [])

    def test_2_beat_inside_window_is_dead(self):
        items = preflight([(2, "00:01.000"), (3, "00:04.000")])
        self.assertEqual(kinds(items), [("window", (2,))])
        win = [e for e in items if e["kind"] == "window"][0]
        self.assertEqual(win["frames"], HEAD)

    def test_3_beat_at_window_end_is_not_flagged(self):
        """今天真实剧本的形状（S2@1.625s = 窗尾第一帧）—— 不许误报成"被裁掉"。"""
        self.assertEqual(preflight([(2, "00:01.625"), (3, "00:03.200")]), [])

    def test_4_collision_grouped_same_way_as_match(self):
        items = preflight([(3, "00:02.200"), (4, "00:02.200")])
        self.assertIn(("collision", (3, 4)), kinds(items))

    def test_5_window_and_collision_stack(self):
        items = preflight([(2, "00:00.600"), (3, "00:00.800")])
        self.assertEqual(kinds(items), [("collision", (2, 3)), ("window", (2, 3))])

    def test_6_first_shot_never_resurrected(self):
        """Shot 1 的 00:00.000 是段首不是切点，别被窗判据捡回来。"""
        self.assertEqual(preflight([]), [])
        self.assertEqual(preflight([(4, "00:09.000")]), [])

    def test_7_zero_replay_reports_no_window(self):
        """首段与硬切段 replay=0：整段都是新内容，没有任何刀会被裁。"""
        for replay in (0.0, None):
            self.assertEqual([e for e in preflight([(2, "00:01.000")], replay)
                              if e["kind"] == "window"], [])

    def test_8_non_positive_fps_cannot_crash(self):
        """负数 fps 直接空手而归。``fps=0`` 测不了这条：``float(fps or FPS)`` 会把 0
           当假值退回模块常量 —— 与 cut_plan_match 同一口径，不在这里改行为。"""
        self.assertEqual(NS["cut_plan_preflight"](script((2, "00:01.000")), 1.625,
                                                  fps=-24), [])


class PostRenderAgreementTests(unittest.TestCase):
    """预检与渲后核对必须说同一批镜号 —— 用零指标喂 cut_plan_match，
       使它的 ``in_window`` 只依赖剧本时间戳，与像素无关。"""

    def _in_window(self, marks, replay=HEAD / RATE):
        frames = int(replay * RATE) + 200
        metrics = {"frame_mad": [1.0] * frames, "fps": RATE, "replay_frames": int(replay * RATE)}
        match = NS["cut_plan_match"](script(*marks), metrics, fps=RATE)
        return sorted(tuple(e["shots"]) for e in (match or {}).get("in_window") or [])

    def test_9_window_sets_identical(self):
        for marks in ([(2, "00:01.625"), (3, "00:03.200")],
                      [(2, "00:00.800"), (3, "00:05.000")],
                      [(2, "00:01.100"), (3, "00:01.300"), (4, "00:09.000")],
                      [(2, "00:02.000")]):
            pre = sorted(tuple(e["shots"]) for e in preflight(marks)
                         if e["kind"] == "window")
            self.assertEqual(pre, self._in_window(marks), "口径漂移：%s" % (marks,))

    def test_10_preflight_is_not_a_pixel_judgement(self):
        """预检看不见画面，所以**不许**报"这一刀会迟到"—— 实测迟到是剧本共性。"""
        self.assertFalse({e["kind"] for e in preflight([(2, "00:01.625")])}
                         & {"late", "slip", "margin"})
        for item in preflight([(2, "00:00.600")]):
            self.assertNotIn("迟到", NS["cut_preflight_note"]([item]))


class NoteTests(unittest.TestCase):
    def test_11_none_when_clean(self):
        self.assertIsNone(NS["cut_preflight_note"](None))
        self.assertIsNone(NS["cut_preflight_note"]([]))
        self.assertIsNone(NS["cut_preflight_note"]([{"kind": "unknown", "at": 1.0,
                                                      "shots": [2], "frames": 39}]))

    def test_12_text_names_the_marks_and_the_fix(self):
        note = NS["cut_preflight_note"](preflight([(2, "00:00.600"),
                                                   (3, "00:02.200"),
                                                   (4, "00:02.200")]))
        self.assertIn("S2@0.600s", note)
        self.assertIn("整窗裁掉", note)
        self.assertIn("S3/S4@2.200s", note)
        self.assertIn("只可能落一刀", note)
        self.assertIn("改剧本", note)

    def test_13_collision_only_note_drops_window_clause(self):
        note = NS["cut_preflight_note"](preflight([(3, "00:02.200"), (4, "00:02.300")]))
        self.assertNotIn("整窗裁掉", note)
        self.assertIn("只可能落一刀", note)


class BeyondSegmentTests(unittest.TestCase):
    """"这一刀在本段里根本没有可落的帧" —— 2026-12-12 v7 段 4 实测逼出来的判据。

    剧本把收束刀写成 ``S5@14.375s``，本段正好 14.375s / 345 帧（末帧 14.333s）：
    渲后质检（``cut_plan_match``）把它算进"没切 3"，于是作者的记账错被读成模型
    的执行失败，而唯一"修得了"它的动作是重渲 —— 重渲一万次也渲不出来。
    """

    SEG = 14.375

    def test_14_mark_at_segment_end_is_beyond(self):
        items = preflight([(5, "00:14.375")], segment=self.SEG)
        self.assertEqual(kinds(items), [("beyond", (5,))])
        ent = items[0]
        self.assertEqual(ent["frames"], 345)
        self.assertAlmostEqual(ent["end_at"], 344 / RATE, places=6)

    def test_15_mark_past_the_end_is_beyond_too(self):
        """首段之后的普通段：标号超出段长一样落不了地（实测 10.125s 段写过 15.0s）。"""
        self.assertEqual(kinds(preflight([(4, "00:15.000")], segment=10.125)),
                         [("beyond", (4,))])

    def test_16_mark_on_the_last_frame_is_rendable(self):
        """末帧那一刀只剩一帧新镜头，但它**渲得出来** —— 本函数只报渲不出来的。"""
        self.assertEqual(preflight([(5, "00:14.333")], segment=self.SEG), [])

    def test_17_a_cut_well_inside_the_segment_stays_silent(self):
        self.assertEqual(preflight([(3, "00:06.500"), (4, "00:07.400")],
                                   segment=self.SEG), [])

    def test_18_without_segment_seconds_the_kind_is_absent(self):
        """段长是可选口径：调用点没给就不许凭空发明一个（否则拿默认值误报）。"""
        self.assertEqual(preflight([(5, "00:14.375")]), [])

    def test_19_beyond_and_window_never_both_fire(self):
        """互斥：一条标号不可能既在段首窗里又在段末之外。"""
        for seg in (14.375, 2.0, 1.0):
            got = [e["kind"] for e in preflight([(3, "00:00.400")], segment=seg)]
            self.assertFalse({"beyond", "window"} <= set(got), (seg, got))

    def test_20_beyond_and_collision_stack(self):
        items = preflight([(4, "00:14.375"), (5, "00:14.375")], segment=self.SEG)
        self.assertEqual(kinds(items), [("beyond", (4, 5)), ("collision", (4, 5))])

    def test_21_note_names_the_frame_count_and_the_next_segment(self):
        note = NS["cut_preflight_note"](preflight([(5, "00:14.375")], segment=self.SEG))
        self.assertIn("S5@14.375s", note)
        self.assertIn("345 帧", note)
        self.assertIn("下一段的段首", note)
        self.assertNotIn("整窗裁掉", note)


class OutOfRangeMatchTests(unittest.TestCase):
    """渲后那行日志也不许把"写在段外"记成"模型没切" —— 同一份账，两处出口。

    零指标（``frame_mad`` 全 1.0）使阈值之上没有任何峰，于是除段外那刀之外全部落进
    ``missed``，正好用来钉**分桶**而不是像素判定。
    """

    def _match(self, marks, frames=345, replay=HEAD):
        metrics = {"frame_mad": [1.0] * frames, "fps": RATE, "replay_frames": replay}
        return NS["cut_plan_match"](script(*marks), metrics, fps=RATE)

    def test_22_past_the_end_lands_in_its_own_bucket(self):
        match = self._match([(2, "00:01.700"), (5, "00:14.375")])
        self.assertEqual([tuple(e["shots"]) for e in match["out_of_range"]], [(5,)])
        self.assertEqual([tuple(e["shots"]) for e in match["missed"]], [(2,)])
        self.assertEqual(match["expected"], 2)      # 声明过的刀还是要数进来

    def test_23_preflight_and_match_agree_on_the_set(self):
        """两份出口对"段外"必须给同一批镜号，否则同一个问题又有两份真相。"""
        for marks, seg in ((([(2, "00:01.700"), (5, "00:14.375")], 14.375),
                            ([(3, "00:10.400")], 14.375),
                            ([(4, "00:15.000")], 10.125),
                            ([(5, "00:14.333")], 14.375))):
            pre = {tuple(e["shots"]) for e in
                   NS["cut_plan_preflight"](script(*marks), HEAD / RATE, fps=RATE,
                                            segment_seconds=seg)
                   if e["kind"] == "beyond"}
            post = {tuple(e["shots"])
                    for e in self._match(marks, frames=int(round(seg * RATE)))
                    ["out_of_range"]}
            self.assertEqual(pre, post, (marks, seg))

    def test_24_note_splits_the_blame(self):
        note = NS["cut_plan_note"](self._match([(2, "00:01.700"), (5, "00:14.375")]))
        self.assertIn("写在段外 1", note)
        self.assertIn("没切 1", note)
        self.assertIn("S5@14.375s", note)
        self.assertIn("段界账", note)
        self.assertIn("不适用上面这条", note)
        self.assertNotIn("S5@14.375s（这些位置", note)   # 不许再混进"没切"的点名里


if __name__ == "__main__":
    unittest.main(verbosity=2)
