# -*- coding: utf-8 -*-
"""v51 回归：**交接尾巴的运动量**（2026-12-11，GitHub 调研里 geiru_drop 那一条的本地账）。

来历：`ComfyUI-H3-Motion-Context` 独立记录了同一件事——H3 的**末尾几帧本身就是收尾**
（"the motion at the end of a clip winds down, the way the model was trained to finish
a clip"），而我们的链路钉进下一段的恰好就是这几帧。本机实机三段第一次量这个数：

    seg_01 尾巴 39 帧 0.01189 / 段身 0.03641 = **0.33 倍**（模型确实收尾了）
    seg_02 尾巴 39 帧 0.02595 / 段身 0.01407 = **1.84 倍**（它结束在切后动作里）

同一个链上两段差 5 倍，而此前日志对这个数毫无感知——接缝那一帧自己明明是干净的
（四轮实测 MAD 0.77--0.93x、NCC ≥0.995），观众在接点读到的"接不上"是**运动量落差**。
所以这里只加读数，不加像素动作。

★ 门槛不许各写一份：复现窗静止（``continuity`` 文件级探针）与交接尾巴（渲染路径）
问的是同一个物理现象的两端，共用 ``REPLAY_STATIC_RATIO``。本项目已经因"同一判据两份
真相"栽过三次（v27 / v35 / v47），所以这个数在下面用源码级断言钉住。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v51_tail_wind_down.py
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import continuity as C   # noqa: E402  纯 numpy，不需要 comfy

PKG = os.path.join(ROOT, "marquee_director")
KEEP = 39                       # 12 个 video token = 39 帧 = 1.625 s


def seg01_shape():
    """今天 seg_01 的形状：段身忙（含几刀），最后 39 帧静下来。"""
    return [0.036 + 0.004 * ((i % 5) - 2) for i in range(200)] + [0.0115] * 30 + [0.0122] * 9


def seg02_shape():
    """今天 seg_02 的形状：尾巴正落在切后动作里，比段身更凶。"""
    return [0.014] * 152 + [0.026] * 39


class WindDownTests(unittest.TestCase):
    def test_1_refuses_without_a_body(self):
        self.assertIsNone(C.tail_wind_down(None, KEEP))
        self.assertIsNone(C.tail_wind_down([], KEEP))
        self.assertIsNone(C.tail_wind_down([0.03] * 200, 0))          # 没有交接窗
        self.assertIsNone(C.tail_wind_down([0.03] * 200, 4))          # 窗太窄，中位数没意义
        self.assertIsNone(C.tail_wind_down([0.03] * (KEEP + 11), KEEP))  # 段身只剩 11 帧

    def test_2_real_seg01_fires(self):
        info = C.tail_wind_down(seg01_shape(), KEEP)
        self.assertTrue(info["quiet"])
        self.assertLess(info["ratio"], C.REPLAY_STATIC_RATIO)
        self.assertEqual(info["frames"], KEEP)
        self.assertAlmostEqual(info["tail"], 0.0115, places=4)

    def test_3_real_seg02_does_not(self):
        info = C.tail_wind_down(seg02_shape(), KEEP)
        self.assertFalse(info["quiet"])
        self.assertGreater(info["ratio"], 1.5)

    def test_4_calm_shot_is_not_a_wind_down(self):
        """整段本来就静 -> 比值 1.0，不许说成"收尾"。

        这就是 2026-12-05 文件级探针那条分母修正防的坑：分母里含着被检的那几帧时，
        比值恒在 1 附近，这一支**结构上打不出来**。这里反过来：分母必须扣掉尾巴。
        """
        info = C.tail_wind_down([0.01] * 200, KEEP)
        self.assertEqual(round(info["ratio"], 6), 1.0)
        self.assertFalse(info["quiet"])

    def test_5_flat_body_has_no_opinion(self):
        """段身中位为 0（逐帧拷贝、纯静止）时不给结论，避免除零造出"无限静"。"""
        self.assertIsNone(C.tail_wind_down([0.0] * 200, KEEP))

    def test_6_only_negative_values_are_not_a_ratio(self):
        """全负/全零一样退回 None：这个函数不该为脏输入编出一个比值。"""
        self.assertIsNone(C.tail_wind_down([-0.02] * 200, KEEP))


class NoteTests(unittest.TestCase):
    def test_7_reading_always_prints_the_numbers(self):
        for shape in (seg01_shape(), seg02_shape()):
            line = C.tail_wind_note(C.tail_wind_down(shape, KEEP))
            self.assertIsNotNone(line)
            self.assertIn("交接尾巴运动量", line)
            self.assertIn("0.0", line)

    def test_8_advice_only_when_quiet(self):
        loud = C.tail_wind_note(C.tail_wind_down(seg02_shape(), KEEP))
        calm = C.tail_wind_note(C.tail_wind_down(seg01_shape(), KEEP))
        for banned in ("缩短 handoff", "剧本尾句写动作"):
            self.assertIn(banned, calm)
            self.assertNotIn(banned, loud)
        self.assertIsNone(C.tail_wind_note(None))

    def test_9_no_seam_blame_in_the_line(self):
        """读数不许顺手把接缝也算成问题——接缝四轮实测是干净的，这条是本轮的结论。"""
        self.assertIn("接缝那一帧本身没有台阶",
                      C.tail_wind_note(C.tail_wind_down(seg01_shape(), KEEP)))
        self.assertNotIn("接缝处画面跳变",
                         C.tail_wind_note(C.tail_wind_down(seg01_shape(), KEEP)))


class SingleCalibreTests(unittest.TestCase):
    """门槛与接线都用源码级断言：判据只能有一份真相。"""

    def _read(self, name):
        with open(os.path.join(PKG, name), "r", encoding="utf8") as fh:
            return fh.read()

    def test_10_probe_and_handoff_share_the_constant(self):
        src = self._read("continuity.py")
        self.assertIn("segment_motion * REPLAY_STATIC_RATIO", src)
        self.assertNotIn("segment_motion * 0.35", src)
        self.assertEqual(C.REPLAY_STATIC_RATIO, 0.35)

    def test_11_render_path_actually_calls_it(self):
        """函数写了没人调 = 日志里永远不会出现（本轮 continuity 探针就是这个状态）。"""
        src = self._read("engine.py")
        self.assertIn("tail_wind_down", src)
        self.assertIn("tail_wind_note", src)
        self.assertIn("_wind_down(_lighting_metrics.get(\"frame_mad\"), replay_frames)", src)

    def test_12_it_is_a_reading_not_a_gate(self):
        """不许被接成拒片/改像素：这一行必须走无 ⚠ 的 log。"""
        block = re.search(r"_wind = _wind_down.*?log\(\"%s\", _wind_line\)",
                          self._read("engine.py"), re.S)
        self.assertIsNotNone(block)
        self.assertNotIn("⚠", block.group(0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
