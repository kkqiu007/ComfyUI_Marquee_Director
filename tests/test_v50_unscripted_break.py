# -*- coding:utf-8 -*-
"""v50 回归：**忙镜头里被幅度门槛藏住的剧本外断裂**（2026-12-11 逐帧自查带出来的漏报）。

来历：`cut_plan_match` 判"剧本没写却跳了"只用一条腿 —— 段身帧间 MAD 的 p90 当基线、
乘 `CUT_MAD_UNSCRIPTED_MULT`。基线取**本段**自己的 p90，于是这段越忙门槛越高，
最后这段里最凶的那几下反而过不了线。实机三段（`曹贼的性价比v1`，12 日重渲的新曲线）
实测：seg_01 第 189 / 208 帧 53.7 / 52.8 灰阶，与前一帧的全画面相关只有 **0.24 / 0.03**
—— 0.03 意思是这两帧根本不是同一幅画 —— 而门槛算下来是 67 灰阶，日志一个字没提。
用户报的"画面不稳定"，量的正是这两下，而节点当时的报告是"这一段渲成功了，切点核对
只点了剧本内的账"。

修法不是调那个倍数（调到 2.0 会把 0.7x 的快速摇镜说成乱切，v35 就是为躲这个才设 3.0），
而是补**第二条不看幅度的判据**：局部极大、已过切点线、且 8×8 块结构相关塌到
`CUT_UNSCRIPTED_CORR_MAX` 以下。相关的空档实测很干净 —— 真切点 0.20--0.61，
摇镜 0.69--0.80 —— 所以门槛取 0.5，且只在"剧本没写"这一侧用。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v50_unscripted_break.py
"""
import ast
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEFS = ("_percentile", "_shot_boundaries", "_block_corr", "cut_plan_match",
        "cut_plan_note", "cut_plan_clean", "cut_plan_preflight")
CONSTS = ("FPS", "CUT_MAD_BASE_FLOOR", "CUT_MAD_BODY_MULT", "CUT_MAD_UNSCRIPTED_MULT",
          "CUT_UNSCRIPTED_CORR_MAX", "CUT_PLAN_TOLERANCE_S", "CUT_PLAN_LATE_S",
          "CUT_PLAN_GRID_FRAMES")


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
PROMPT = "[Shot 1] 00:00.000 opens on the window.\n[Shot 2] At 00:02.000 the shot settles."


def busy_series(n=200):
    """一段"本来就忙"的段身：帧间差在 10--16 之间起伏，够不出一个干净的切点。"""
    return [10.0 + (i % 7) for i in range(n)]


def spike(series, index, value):
    """把第 index 帧顶成一个孤立的局部极大（左右留原值，别让合并规则吞掉邻居）。"""
    series[index] = value
    return series


def metrics(series, corr=None):
    out = {"frame_mad": series, "fps": RATE, "replay_frames": 0}
    if corr is not None:
        out["frame_corr"] = corr
    return out


def corr_series(n, breaks):
    """默认结构不动（1.0），只在 ``breaks`` 里给出塌了的帧号。"""
    corr = [1.0] * n
    for index, value in breaks.items():
        corr[index] = value
    return corr


class BlockCorrelationTests(unittest.TestCase):
    def test_1_identical_blocks_are_one(self):
        a = [float(i) for i in range(64)]
        self.assertAlmostEqual(NS["_block_corr"](a, list(a)), 1.0, places=9)

    def test_2_scaled_copy_is_still_one(self):
        """整幅调亮=频闪，结构没换：相关必须是 1.0（增益归因靠的就是这一条）。"""
        a = [float(i) for i in range(64)]
        b = [x * 1.7 + 0.3 for x in a]
        self.assertAlmostEqual(NS["_block_corr"](a, b), 1.0, places=6)

    def test_3_shuffled_blocks_collapse(self):
        a = [float(i % 8) for i in range(64)]
        b = list(reversed(a))
        self.assertLess(NS["_block_corr"](a, b), -0.5)

    def test_4_flat_frame_is_not_a_break(self):
        """纯色/黑场里相关没定义 -> 取 1.0，宁可不说也不能报成"画面塌了"。"""
        a = [7.0] * 64
        b = [float(i) for i in range(64)]
        self.assertEqual(NS["_block_corr"](a, b), 1.0)
        self.assertEqual(NS["_block_corr"](b, a), 1.0)
        self.assertEqual(NS["_block_corr"]([], b), 1.0)
        self.assertEqual(NS["_block_corr"]([1.0, 2.0], [1.0, 2.0, 3.0]), 1.0)

    def test_5_dark_but_structured_still_measures(self):
        """与 _gain_fit 的区别：拟不出增益的暗场面，相关照样要有数，不许退回 1.0。"""
        a = [0.01 * (i % 8) for i in range(64)]
        b = [0.01 * (7 - (i % 8)) for i in range(64)]
        self.assertLess(NS["_block_corr"](a, b), 0.0)


class UnscriptedBreakTests(unittest.TestCase):
    def setUp(self):
        self.series = busy_series()
        # 剧本那一刀：第 48 帧 = 2.000s，又硬又塌，DP 应当把它派给 Shot 2，
        # 于是它**不该**出现在剧本外的名单里（否则一刀被数成两笔账）。
        spike(self.series, 48, 60.0)
        self.corr = corr_series(200, {48: 0.20})

    def test_6_baseline_arithmetic(self):
        """先钉住"忙镜头把门槛抬高"这个前提：这一帧的幅度必须落在两条线之间。"""
        match = NS["cut_plan_match"](PROMPT, metrics(self.series, self.corr), fps=RATE)
        self.assertLess(match["threshold"], 40.0)
        self.assertGreater(match["unscripted_threshold"], 40.0)
        self.assertEqual([e["frame"] for e in match["realized"] + match["late"]], [48])

    def test_7_structure_break_is_named_without_magnitude(self):
        series = list(self.series)
        corr = list(self.corr)
        spike(series, 90, 40.0)                 # thresh < 40 < hard
        corr[90] = 0.24                          # 实测 seg_01 第 189 帧就是这个数
        match = NS["cut_plan_match"](PROMPT, metrics(series, corr), fps=RATE)
        self.assertEqual([e["frame"] for e in match["unscripted"]], [90])
        self.assertAlmostEqual(match["unscripted"][0]["corr"], 0.24, places=6)

    def test_8_no_frame_corr_keeps_the_old_verdict(self):
        """老调用方/老存档不给 frame_corr -> 必须与 2026-12-05 的口径完全一致（静默）。"""
        series = list(self.series)
        spike(series, 90, 40.0)
        self.assertEqual(NS["cut_plan_match"](PROMPT, metrics(series), fps=RATE)
                         ["unscripted"], [])
        # 给了 frame_corr 但这一帧结构没塌 -> 仍然静默（快速摇镜不许被说成乱切）。
        corr = corr_series(200, {90: 0.75})
        self.assertEqual(NS["cut_plan_match"](PROMPT, metrics(series, corr), fps=RATE)
                         ["unscripted"], [])

    def test_9_motion_is_never_a_break(self):
        """0.69--0.80 是摇镜实测区间，门槛在它下面 —— 不许跨过去。"""
        self.assertGreater(0.69, NS["CUT_UNSCRIPTED_CORR_MAX"])
        self.assertLess(NS["CUT_UNSCRIPTED_CORR_MAX"], 0.61)

    def test_10_real_seg01_numbers_both_come_up(self):
        """今天的现场：第 189/208 帧 53.7 / 52.8 灰阶、相关 0.24 / 0.03、门槛 67。

        段身要照 seg_01 的形状造 —— 它是"忙"的（p50 8.7 灰阶、p90 ≈ 22），正因为忙，
        p90 基线把倍数门槛抬到 67 灰阶，才把这两下压在下面。全 10 灰阶的安静段身复现
        不出这个失败，测试也就白写了。
        """
        n = 250
        series = [10.0 if i % 4 else 24.0 for i in range(n)]      # p90 -> 24
        spike(series, 48, 60.0)          # Shot 2@2.000s 这一刀按点落地（剧本写了）
        spike(series, 189, 53.7)
        spike(series, 208, 52.8)
        corr = corr_series(n, {48: 0.20, 189: 0.2368, 208: 0.0308})
        match = NS["cut_plan_match"](PROMPT, metrics(series, corr), fps=RATE)
        self.assertGreater(match["threshold"], 40.0)
        self.assertGreater(match["unscripted_threshold"], 53.7)   # 旧口径会全漏
        self.assertEqual([e["frame"] for e in match["realized"]], [48])
        self.assertEqual([e["frame"] for e in match["unscripted"]], [189, 208])
        self.assertFalse(NS["cut_plan_clean"](match))

    def test_11_short_corr_series_does_not_crash(self):
        """frame_corr 比 frame_mad 短（拼接、老记录）：越界当"没有"，不许 IndexError。"""
        series = list(self.series)
        spike(series, 90, 40.0)
        match = NS["cut_plan_match"](PROMPT, metrics(series, [1.0] * 20), fps=RATE)
        self.assertEqual(match["unscripted"], [])


class NoteTests(unittest.TestCase):
    def _match(self):
        series = list(self.series)
        corr = list(self.corr)
        spike(series, 90, 40.0)
        corr[90] = 0.24
        return NS["cut_plan_match"](PROMPT, metrics(series, corr), fps=RATE)

    def setUp(self):
        self.series = busy_series()
        spike(self.series, 48, 60.0)
        self.corr = corr_series(200, {48: 0.20})

    def test_12_note_shows_the_evidence(self):
        note = NS["cut_plan_note"](self._match())
        self.assertIn("剧本没写却跳了", note)
        self.assertIn("第 90 帧", note)
        self.assertIn("结构相关 0.24", note)
        self.assertIn("8×8 块结构塌了", note)          # 凭什么点名，写在一行里

    def test_13_magnitude_only_case_stays_terse(self):
        """够硬的那条路被点名时不该拖上结构解释（也没数可显示）。"""
        series = list(self.series)
        spike(series, 90, 80.0)
        note = NS["cut_plan_note"](NS["cut_plan_match"](PROMPT, metrics(series), fps=RATE))
        self.assertIn("第 90 帧", note)
        self.assertNotIn("块结构塌了", note)
        self.assertNotIn("结构相关", note)

    def test_14_preflight_still_does_not_see_pixels(self):
        """结构是像素判据，渲前不许出现 —— v49 的同一条纪律，这里再钉一次。"""
        kinds = {e["kind"] for e in NS["cut_plan_preflight"](PROMPT, 1.625, fps=RATE)}
        self.assertFalse(kinds & {"break", "unscripted", "late", "slip", "margin"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
