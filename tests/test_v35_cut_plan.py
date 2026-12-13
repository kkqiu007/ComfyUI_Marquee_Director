# -*- coding: utf-8 -*-
"""v35 回归：2026-12-05 新增的「剧本切点核对」（engine.cut_plan_match / _note）。

用户报「画面崩了」，逐帧取证后发现第三种病：**剧本写了硬切，画面没切**。本轮三段
成片 13 个标号里只有 7 个按时间落地，4 个根本没切，还多出剧本没写的跳。这是测量
层此前完全看不见的一类问题，所以补了 :func:`cut_plan_match`（只测量、只报告）。

它最容易错、也最值得钉住的几件事：

1. **把快速运镜说成切点** —— 门槛必须来自段身分布（p90 × 倍数），不能是写死的数字；
2. **把迟到的跳错配给前面的镜头** —— 必须做保序最优指派（DP）。就近抓会在 seg_01
   上把第 180 帧判给 ``S6@5.600``，连带 S7/S8 双双误报成"没切"，而真相是 S8 对上了；
3. **把剧本自身的毛病算成模型的错** —— ``[Shot 3] At 00:02.200`` 与
   ``[Shot 4] At 00:02.200`` 撞在同一刻，只能合并成一个期望并点名剧本；
4. **把被回放窗裁掉的帧算成没切** —— 段首 1.625 s 的切点拼接时整窗裁掉，归
   ``in_window``，不进"没切"的账；
5. **顺手改画面** —— 本函数只读 ``frame_mad``，绝不写回任何指标或像素。

跑法（ComfyUI 的 python，离线，不需要模型）::

    python tests/test_v35_cut_plan.py
"""
import ast
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ENGINE_DEFS = ("_percentile", "_shot_boundaries", "cut_plan_match",
               "cut_plan_note", "cut_plan_clean")
ENGINE_CONSTS = ("FPS", "CUT_MAD_BASE_FLOOR", "CUT_MAD_BODY_MULT",
                 "CUT_MAD_UNSCRIPTED_MULT", "CUT_PLAN_TOLERANCE_S",
                 "CUT_PLAN_LATE_S", "CUT_PLAN_GRID_FRAMES")


def _load_engine_namespace():
    """只把这几个纯标量函数抽出来 exec —— engine.py 顶层 import torch/comfy。"""
    path = os.path.join(ROOT, "marquee_director", "engine.py")
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    ns = {name: None for name in ENGINE_CONSTS}
    ns["math"] = math
    picked = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ENGINE_DEFS:
            picked.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in ns for t in node.targets):
                picked.append(node)
    found = {n.name for n in picked if isinstance(n, ast.FunctionDef)}
    missing = set(ENGINE_DEFS) - found
    if missing:
        raise AssertionError("engine.py 里找不到 %s" % sorted(missing))
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), ns)
    return ns


NS = _load_engine_namespace()
shot_boundaries = NS["_shot_boundaries"]
cut_plan_match = NS["cut_plan_match"]
cut_plan_note = NS["cut_plan_note"]
cut_plan_clean = NS["cut_plan_clean"]

FPS = 24.0
HEAD = 39                       # 交接回放窗：12 个 video token = 39 帧 = 1.625 s

#: 本轮真实剧本的形状（含 S3/S4 同一时刻撞车、Shot 1 的 00:00.000、
#: 以及连续性说明里那些 "(appears in [Shot 2])"）。
PROMPT = """\
# CONTINUITY
<Subject 1> (appears in [Shot 2], [Shot 3], [Shot 5], [Shot 7]): fully_preserved.
<Subject 3> (appears in [Shot 2], [Shot 3]): fully_preserved - never speaks.

[Shot 1] 00:00.000 The camera is locked off outside the half-open door, 35 mm.
[Shot 2] At 00:01.600 a hard cut drops the camera into slight handheld.
[Shot 3] At 00:02.200, as <Subject 2> comes to a stand, the handheld snaps still.
[Shot 4] At 00:02.200 a reverse eyeline match cuts to a medium close-up.
[Shot 5] At 00:02.900 a handheld medium close-up of <Subject 1> at frame-left.
[Shot 6] At 00:05.600 a short locked-off insert of <Subject 2>'s hand.
[Shot 7] At 00:06.400 back to a handheld medium close-up of <Subject 1>.
[Shot 8] At 00:08.600 a slow locked-off tilt-up rises along the leg region.
"""


def _real_series(frames=294):
    """复现 seg_01 的实测帧间 MAD 形状：段身 8--14 起伏，五个尖峰。

    尖峰位置与幅度都取自本轮逐帧测量的数字（第 39/56/78/180/205 帧），而
    5.600s、6.400s 两刀位置只有 16.6 / 11.6 —— 就是"剧本要切、画面没切"。
    """
    mad = [8.0 + 6.0 * abs(math.sin(index * 0.37)) for index in range(frames)]
    for index, value in ((39, 46.9), (56, 46.2), (78, 38.9),
                         (132, 16.6), (166, 11.6), (180, 64.6), (205, 63.0)):
        mad[index] = value
    return mad


def _metrics(mad, head=HEAD):
    return {"fps": FPS, "replay_frames": head, "frame_mad": list(mad)}


class ParseShotMarkers(unittest.TestCase):
    def test_drops_segment_start_and_merges_same_moment(self):
        wants = shot_boundaries(PROMPT)
        self.assertEqual([round(t, 3) for t, _, _ in wants],
                         [1.6, 2.2, 2.9, 5.6, 6.4, 8.6])
        self.assertEqual(dict((round(t, 3), nums) for t, nums, _ in wants)[2.2],
                         [3, 4])
        # 第 1 镜的 00:00.000 是段首，不是切点
        self.assertNotIn(0.0, [round(t, 3) for t, _, _ in wants])

    def test_merged_group_keeps_every_member_time(self):
        """10.600 / 11.000 会并成一组（相差 <0.5s），但两个标号时间都得留着 ——
        量迟到要贴最近的那个。"""
        wants = shot_boundaries("[Shot 4] At 00:10.600 cut\n"
                                "[Shot 5] At 00:11.000 cut\n")
        self.assertEqual(wants, [(10.6, [4, 5], [10.6, 11.0])])

    def test_ignores_prose_mentions_of_shots(self):
        self.assertEqual(shot_boundaries("<Subject 1> (appears in [Shot 2], "
                                         "[Shot 3]): fully_preserved."), [])

    def test_requires_a_timestamp(self):
        self.assertEqual(shot_boundaries("[Shot 2] a hard cut, no time written"), [])
        self.assertEqual(shot_boundaries(""), [])
        self.assertEqual(shot_boundaries(None), [])

    def test_accepts_missing_at_and_minute_field(self):
        wants = shot_boundaries("[Shot 2] 00:03.500 cut\n[Shot 3] At 01:02.250 cut")
        self.assertEqual(wants, [(3.5, [2], [3.5]), (62.25, [3], [62.25])])


class RealMeasuredSegment(unittest.TestCase):
    def setUp(self):
        self.mad = _real_series()
        self.match = cut_plan_match(PROMPT, _metrics(self.mad))

    def test_thresholds_come_from_body_distribution(self):
        base = max(_percentile_body(self.mad), NS["CUT_MAD_BASE_FLOOR"])
        self.assertAlmostEqual(self.match["threshold"],
                               base * NS["CUT_MAD_BODY_MULT"])
        # 段身 p90 ≈ 16.5，所以门槛 ≈33：实测落了地的切点是 38.9--64.6，
        # 没切的位置只有 16.6 / 11.6 —— 中间空着一倍，判据站在空档里。
        self.assertGreater(self.match["threshold"], 25.0)
        self.assertLess(self.match["threshold"], 38.0)

    def test_classifies_realized_late_missed_unscripted(self):
        realized = {round(e["at"], 3): e for e in self.match["realized"]}
        self.assertEqual(sorted(realized), [1.6, 2.2, 2.9, 8.6])
        self.assertEqual([e["frame"] for e in self.match["realized"]],
                         [39, 56, 78, 205])
        for entry in self.match["realized"]:
            self.assertLessEqual(abs(entry["offset"]), NS["CUT_PLAN_TOLERANCE_S"])
        missed = {round(e["at"], 3): e for e in self.match["missed"]}
        self.assertEqual(sorted(missed), [5.6, 6.4])
        self.assertLess(missed[5.6]["local_mad"], self.match["threshold"])
        self.assertEqual([e["frame"] for e in self.match["unscripted"]], [180])
        self.assertEqual(self.match["late"], [])

    def test_order_preserving_assignment_beats_greedy(self):
        """第 180 帧（7.500s）离 S6@5.600 差 1.9s、离 S8@8.600 差 1.1s —— 两个都
        超出 ±1.0s 的迟到窗。若允许"就近但超限"的抓取（老写法），180 会被记给 S6，
        连带 205 给不了 S8，S7/S8 双双误报成没切。保序 DP 必须给出相反的答案：
        S8 用 205 对上，180 单独点名成剧本外的跳。"""
        self.assertIn(205, [e["frame"] for e in self.match["realized"]])
        self.assertIn(180, [e["frame"] for e in self.match["unscripted"]])

    def test_script_collision_is_named_not_blamed(self):
        self.assertEqual([(round(c["at"], 3), c["shots"])
                          for c in self.match["collisions"]], [(2.2, [3, 4])])
        note = cut_plan_note(self.match)
        self.assertIn("剧本自身撞车", note)
        self.assertIn("S3/S4@2.200s", note)

    def test_note_is_one_actionable_line(self):
        note = cut_plan_note(self.match)
        self.assertFalse(cut_plan_clean(self.match))
        self.assertIn("没切的 S6@5.600s、S7@6.400s", note)
        self.assertIn("剧本没写却跳了 第 180 帧", note)
        self.assertIn("原样进成片", note)
        self.assertNotIn("\n", note)

    def test_does_not_mutate_metrics(self):
        metrics = _metrics(self.mad)
        before = list(metrics["frame_mad"])
        cut_plan_note(cut_plan_match(PROMPT, metrics))
        self.assertEqual(metrics["frame_mad"], before)


def _percentile_body(mad, q=90):
    ordered = sorted(float(v) for v in mad[HEAD:])
    position = (len(ordered) - 1) * q / 100.0
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


class Bands(unittest.TestCase):
    def _mad_with_peaks(self, peaks, frames=240, level=6.0):
        mad = [level + 2.0 * abs(math.sin(i * 0.41)) for i in range(frames)]
        for index, value in peaks.items():
            mad[index] = value
        return mad

    def test_late_cut_within_one_second(self):
        """复现 seg_02 的真实形状：标号在 5.200s，画面到第 138 帧（5.750s）才跳。
        偏 0.55s —— 出了 ±0.5s 的对上窗、还在 ±1.0s 的迟到窗里，所以算"切偏了"，
        既不算落地也不算没切。"""
        prompt = ("[Shot 1] 00:00.000 open\n[Shot 2] At 00:01.625 cut\n"
                  "[Shot 3] At 00:05.200 cut\n")
        mad = self._mad_with_peaks({40: 29.6, 138: 47.7})
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertEqual([round(e["at"], 3) for e in match["late"]], [5.2])
        self.assertAlmostEqual(match["late"][0]["offset"], 0.55, delta=0.01)
        self.assertIn("切偏了", cut_plan_note(match))

    def test_jump_beyond_late_window_is_unscripted(self):
        prompt = ("[Shot 1] 00:00.000 open\n[Shot 2] At 00:05.200 cut\n")
        mad = self._mad_with_peaks({200: 47.7})       # 8.333s，离标号 3.1s
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertEqual([round(e["at"], 3) for e in match["missed"]], [5.2])
        self.assertEqual([e["frame"] for e in match["unscripted"]], [200])

    def test_replay_window_eats_the_first_cut(self):
        """剧本把第一刀写在 0.500s，而段首 39 帧是交接回放窗、拼接时裁掉 —— 这笔
        账要单独记，不能算"模型没切"。"""
        prompt = ("[Shot 1] 00:00.000 open\n[Shot 2] At 00:00.500 cut\n"
                  "[Shot 3] At 00:04.000 cut\n")
        mad = self._mad_with_peaks({96: 40.0})
        match = cut_plan_match(prompt, _metrics(mad, head=HEAD))
        self.assertEqual([round(e["at"], 3) for e in match["in_window"]], [0.5])
        self.assertNotIn(0.5, [round(e["at"], 3) for e in match["missed"]])
        self.assertEqual([e["frame"] for e in match["realized"]], [96])
        self.assertIn("落在段首回放窗", cut_plan_note(match))

    def test_frozen_segment_does_not_invent_cuts(self):
        """整段几乎冻住时，p90 会掉到地板以下 —— 不设 ``CUT_MAD_BASE_FLOOR``
        的话 0.9 的噪声就能凑够倍数被报成切点。"""
        prompt = "[Shot 1] 00:00.000 open\n[Shot 2] At 00:03.000 cut\n"
        mad = [0.2 + 0.4 * abs(math.sin(i * 0.33)) for i in range(120)]
        mad[72] = 0.95
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertEqual(match["peaks"], 0)
        self.assertEqual([round(e["at"], 3) for e in match["missed"]], [3.0])
        self.assertEqual(match["unscripted"], [])

    def test_fast_motion_raises_the_bar(self):
        """段身本来就在狂动（p90 ≈ 16）时，24 灰阶的运镜不能算"切了"。"""
        prompt = "[Shot 1] 00:00.000 open\n[Shot 2] At 00:03.000 cut\n"
        mad = [12.0 + 5.0 * abs(math.sin(i * 0.29)) for i in range(160)]
        mad[72] = 24.0
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertGreater(match["threshold"], 30.0)
        self.assertEqual([round(e["at"], 3) for e in match["missed"]], [3.0])


    def test_one_cut_two_spikes_counts_once(self):
        """一次真实切换常连着出两根尖峰（seg_01 第 197/205 帧 = 58.8/63.0 灰阶）。
        合并间距必须和期望切点用同一个 ±0.5s 容差，否则一刀数成两刀，多出来的
        那根还会被点名成"剧本没写却跳了"。"""
        prompt = ("[Shot 1] 00:00.000 open\n[Shot 2] At 00:02.000 cut\n"
                  "[Shot 3] At 00:06.000 cut\n")
        mad = self._mad_with_peaks({48: 50.0, 52: 47.0, 140: 41.0, 144: 44.0},
                                   frames=200)
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertEqual(match["peaks"], 2)
        self.assertEqual([e["frame"] for e in match["realized"]], [48, 144])
        self.assertEqual(match["unscripted"], [])
        self.assertTrue(cut_plan_clean(match))

    def test_two_cuts_beyond_tolerance_stay_two(self):
        """但相隔 17 帧的两根尖（seg_01 第 39/56 帧）是真两刀，不能被合并掉。"""
        prompt = ("[Shot 1] 00:00.000 open\n[Shot 2] At 00:01.600 cut\n"
                  "[Shot 3] At 00:02.200 cut\n")
        mad = self._mad_with_peaks({39: 46.9, 56: 46.2}, frames=120)
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertEqual(match["peaks"], 2)
        self.assertEqual([e["frame"] for e in match["realized"]], [39, 56])


    def test_group_measures_offset_to_nearest_mark(self):
        """复现 seg_03：剧本把 S4@10.600 与 S5@11.000 写成相邻两镜（并成一组），
        画面在第 283 帧（11.792s）跳。贴 10.600 量是偏 1.19s（→"没切 + 剧本外乱跳"），
        贴 11.000 量是偏 0.79s（→"切晚了"）。真相是后者，判据必须取组内最近标号。"""
        prompt = "[Shot 4] At 00:10.600 cut\n[Shot 5] At 00:11.000 cut\n"
        mad = self._mad_with_peaks({283: 49.8}, frames=345)
        match = cut_plan_match(prompt, _metrics(mad, head=HEAD))
        self.assertEqual(match["missed"], [])
        self.assertEqual([e["frame"] for e in match["late"]], [283])
        self.assertEqual(match["late"][0]["shots"], [4, 5])
        self.assertAlmostEqual(match["late"][0]["target"], 11.0, delta=1e-6)
        self.assertAlmostEqual(match["late"][0]["offset"], 0.792, delta=0.01)
        self.assertEqual(match["unscripted"], [])


class CleanLineAndSkips(unittest.TestCase):
    def test_all_cuts_realized_is_a_short_plain_line(self):
        prompt = ("[Shot 1] 00:00.000 open\n[Shot 2] At 00:02.000 cut\n"
                  "[Shot 3] At 00:06.000 cut\n")
        mad = [6.0 + 2.0 * abs(math.sin(i * 0.37)) for i in range(200)]
        mad[48] = 50.0
        mad[144] = 44.0
        match = cut_plan_match(prompt, _metrics(mad, head=0))
        self.assertTrue(cut_plan_clean(match))
        note = cut_plan_note(match)
        self.assertIn("全部落地", note)
        self.assertNotIn("没切", note)

    def test_a_cut_eleven_frames_late_is_still_called_a_slip(self):
        """±0.5 s 是**剧本并组**的语义，不是达标线 —— 晚 11 帧照样要说出来。

        实测 seg_02 第 136 帧那一刀（计划 5.200 s、晚 0.458 s）就是这么被
        「全部落地」放过去的：视频 latent 一格只有 4 帧，0.458 s ≈ 3 个 token，
        多出来的部分不是量化误差。判据分区（它仍在 ``realized`` 里、
        ``cut_plan_clean`` 仍为真）不动，只补一句读数。
        """
        prompt = "[Shot 1] 00:00.000 open\n[Shot 2] At 00:02.000 cut\n"
        base = [6.0 + 2.0 * abs(math.sin(i * 0.37)) for i in range(200)]
        late = list(base)
        late[59] = 50.0                       # 48 + 11 帧 = 晚 0.458s
        match = cut_plan_match(prompt, _metrics(late, head=0))
        self.assertTrue(cut_plan_clean(match), "对上窗 ±0.5s 的分区不该被我改坏")
        self.assertEqual([e["frame"] for e in match["realized"]], [59])
        self.assertTrue(match["realized"][0]["grid_slip"],
                        "晚 11 帧必须标成偏出网格：%r" % match["realized"])
        self.assertIn("偏出 token 网格", cut_plan_note(match))
        on_time = list(base)
        on_time[48] = 50.0                    # 正好 2.000s
        clean = cut_plan_match(prompt, _metrics(on_time, head=0))
        self.assertFalse(clean["realized"][0]["grid_slip"])
        self.assertNotIn("偏出 token 网格", cut_plan_note(clean))

    def test_no_shot_markers_means_no_line(self):
        mad = _real_series()
        self.assertIsNone(cut_plan_match("一段没有标号的正文", _metrics(mad)))
        self.assertIsNone(cut_plan_note(None))
        self.assertTrue(cut_plan_clean(None))

    def test_old_callers_without_frame_mad_are_unsupported(self):
        """``frame_mad`` 是这次才补进 ``lighting_stability`` 返回值的字段；
        自定义指标字典里没有它就必须安静地跳过，不能抛。"""
        self.assertIsNone(cut_plan_match(PROMPT, {"fps": FPS, "replay_frames": 0}))
        self.assertIsNone(cut_plan_match(PROMPT, None))
        self.assertIsNone(cut_plan_match(PROMPT, {"frame_mad": [1.0] * 5}))

    def test_explicit_fps_overrides_metrics(self):
        """帧率口径必须跟着传进来的 fps 走：同一份帧号序列换成 12fps，剧本的
        1.600s 就从"回放窗边上"（对上）掉进"回放窗内"（被裁），判据不能写死 24。"""
        mad = _real_series()
        at24 = cut_plan_match(PROMPT, _metrics(mad))
        at12 = cut_plan_match(PROMPT, {"frame_mad": mad, "replay_frames": HEAD},
                              fps=12.0)
        self.assertEqual(at12["fps"], 12.0)
        self.assertIn(1.6, [round(e["at"], 3) for e in at24["realized"]])
        self.assertIn(1.6, [round(e["at"], 3) for e in at12["in_window"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
