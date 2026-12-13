# -*- coding: utf-8 -*-
""""报告里那个数是不是量出来的" —— 第 7 轮两条回声型故障的回归。

两条都是**同一个形状**的 bug：代码把规划的数当实测的数念。

  ① ``director._joined_length_block``：报告的「成片 %.2fs」一直是 ``total_new``
     （各段 new_seconds 之和）的回声 —— 同一个数在「新增」「成片」两栏各印一遍。
     拼接真正写了多少帧，``video_io.join`` 早就算好放进 ``report["frames"]``
     （video_io.py:1311），可调用方写成 ``joined_path, _frames = ...`` 把它丢了。
     于是"少拼一段 / 硬切接缝没裁 / 编码掉帧"在这份报告里**结构上不可能被发现**。
  ② ``nodes._qc_picture_seconds``：``dialogue_qc.scan`` 的 ``seconds`` 参数声明了
     却一次都没传过，段尾窗落在 AAC 的样本数上（实测 seg_01 画面 294 帧 = 12.250s，
     音频 393216 样本 = 12.288s）—— 核对的是"音频尾巴"，不是剧本最后一句所在的
     画面窗；而接缝回放窗（39 帧）以画面为准，两处必须同一个时钟。

而且**没测到**必须是第三种样子：不能因为拿不到实测就悄悄退回规划值继续自信地
说"与规划一致"（① 的第 3 条断言、② 的 ``None``）。

跑法（离线，不需要 ComfyUI）::

    python tests/test_measured_vs_planned.py
"""
import ast
import io
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
DIRECTOR = os.path.join(PKG, "marquee_director", "director.py")
NODES = os.path.join(PKG, "marquee_director", "nodes.py")
VIDEO_IO = os.path.join(PKG, "marquee_director", "video_io.py")


def load(path, name, extra=None):
    """按 AST 抠出单个真函数执行（这两个文件 import 需要 ComfyUI 环境）。"""
    with io.open(path, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == name), None)
    if fn is None:
        raise AssertionError("%s 里找不到 %s —— 规则已成僵尸" % (path, name))
    ns = {"FPS": 24}
    ns.update(extra or {})
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=[fn], type_ignores=[])), path, "exec"), ns)
    return src, ns[name]


def calls(src, name):
    """按**点号全名**找调用点（``dialogue_qc.scan`` 的 func 是 Attribute）。"""
    def dotted(node):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return ".".join(reversed(parts))

    tree = ast.parse(src)
    return [n for n in ast.walk(tree)
            if isinstance(n, ast.Call) and dotted(n.func) == name]


class JoinedLengthIsMeasured(unittest.TestCase):
    def setUp(self):
        self.src, self.fn = load(DIRECTOR, "_joined_length_block")

    def test_short_film_is_flagged_with_the_delta(self):
        lines = self.fn(447, {"frames": 408})
        text = "\n".join(lines)
        self.assertIn("成片实测 408 帧", text)
        self.assertIn("⚠", text, "拼接比规划短 39 帧（正好少一段交接）必须说")
        self.assertIn("-39", text)
        self.assertIn("别信上面那行规划秒数", text)

    def test_match_says_consistent(self):
        text = "\n".join(self.fn(447, {"frames": 447}))
        self.assertIn("与规划一致", text)
        self.assertNotIn("⚠", text)

    def test_no_measurement_is_not_a_pass(self):
        """拿不到实测就**不出这一行** —— 沉默比"看起来对上了"诚实。"""
        for report in (None, {}, {"frames": 0}, {"frames": None}):
            self.assertEqual(self.fn(447, report), [],
                             "%r 根本量不出帧数，却仍可能被印成通过" % (report,))

    def test_report_tail_no_longer_echoes_the_plan(self):
        """「成片」那栏要写明是规划值，且调用点真的把 ``join_report`` 传进去。"""
        self.assertIn("成片（规划）", self.src,
                      "合计行还把规划秒数裸印成「成片」，读的人无从分辨")
        use = [c for c in calls(self.src, "_joined_length_block")]
        self.assertEqual(len(use), 1, "调用点丢了/多了：%d" % len(use))
        self.assertEqual(len(use[0].args), 2,
                         "第二个参数（拼接的实测报告）没传 = 这函数永远返回 []")
        self.assertIn("join_report", ast.dump(use[0]))
        # 实测的来源也得钉住：join 不填 frames，上面那条就成了自证
        with io.open(VIDEO_IO, encoding="utf-8") as fh:
            vsrc = fh.read()
        self.assertIn('report["frames"]', vsrc,
                      "video_io.join 不再回吐实测帧数，成片行又变回回声")


class DialogueWindowUsesPictureClock(unittest.TestCase):
    def setUp(self):
        self.src, self.fn = load(NODES, "_qc_picture_seconds")

    def test_uses_grid_frames_not_the_nominal_seconds(self):
        """294 帧 = 12.250s，而用户在剧本里填的是名义 12.0s —— 真相在帧数那边。"""
        self.assertAlmostEqual(self.fn({"length": 294, "seconds": 12.0}), 12.25)

    def test_missing_length_returns_none(self):
        for segment in ({}, {"length": None}, {"length": 0}, {"length": "x"},
                        None):
            self.assertIsNone(self.fn(segment),
                              "%r 不该给语音质检一个编出来的窗尾" % (segment,))

    def test_every_scan_passes_the_window(self):
        """两处 ``dialogue_qc.scan``（QC 循环 + 缓存补扫）都得带上 ``seconds=``。"""
        use = [c for c in calls(self.src, "dialogue_qc.scan")
               if len(c.args) >= 2]
        self.assertGreaterEqual(len(use), 2,
                                "调用点少了一处，这一处就又回到整容器时钟：%d" % len(use))
        for call in use:
            self.assertIn("seconds", [k.arg for k in call.keywords],
                          "有个 scan 又没传画面时长：%s" % ast.dump(call)[:120])
            self.assertIn("_qc_picture_seconds", ast.dump(call))


if __name__ == "__main__":
    unittest.main(verbosity=2)
