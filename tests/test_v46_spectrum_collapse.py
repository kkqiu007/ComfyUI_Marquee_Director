# -*- coding: utf-8 -*-
"""v46 回归：``audio_master.spectrum_collapse`` —— 低频独大 / 谐波带缺失。

背景：用户报「除了台词人声，背景乐拟音崩了」。母带链确实会把它压得更低（``shape``
的三刀、预限幅硬削、分类器按幅度谱判错档），但**母带前的原稿就已经是这个形状** ——
v2 会话四段 1.625 s 原始尾巴实测 20~150 Hz 功率占 41.4~72.1 %、600~3000 Hz 只占
0.18~1.62 %、低频主峰钉在 66.5~67.1 Hz；同包另一次会话（PROJECT_NAME_FIX3）是
3.0~6.9 % / 1.3~17.0 %、主峰 173~253 Hz。模型压根没吐出音乐与拟音的谐波，母带修不出
不存在的东西 —— 所以这条判据只测量、只报告，让退化在**落盘之前**就有一行可对账的数字。

判据（逐窗，两条同时成立）：20~150 Hz 功率占比 ≥ ``COLLAPSE_LOW_SHARE`` 且
600~3000 Hz 功率占比 ≤ ``COLLAPSE_MID_SHARE``；命中窗占全段 ≥ ``COLLAPSE_REPORT_SHARE``
才报警。这里钉死的是**它不能误报**——本包已经有过「诊断行报了一堆假阳性、然后没人再信
它」的教训：

1. 退化形状（纯低频、谐波带空）要抓到，且主峰频率要报得出来；
2. 正常素材（宽带噪声、1 kHz 纯音、低频与谐波各半、静音）一律不报；
3. 零星一两窗冲击音效不报警（门槛是**占比**，不是「有没有」）；
4. 形状宽容（(N,)/(C,N)/(B,C,N)），输入坏就返回 ``None``，**``None`` 与
   ``{"collapsed": False}`` 必须是两回事**（``noise_bursts`` 那一课的等价写法）；
5. 只读：输入一个样本都不改。

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    python tests/test_v46_spectrum_collapse.py
"""
import importlib.machinery
import importlib.util
import os
import sys
import types
import unittest

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")

_pkg = types.ModuleType("amstub46")
_pkg.__path__ = [PKG]
sys.modules["amstub46"] = _pkg

_name = "amstub46.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name,
                                           os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402

RATE = 32000


def _tone(freq, seconds, amp=0.3, rate=RATE):
    n = int(round(seconds * rate))
    return amp * np.sin(2.0 * np.pi * freq * np.arange(n) / rate)


def _stereo(mono):
    return np.stack([mono, mono])


class Thresholds(unittest.TestCase):
    """门槛是实测标定出来的，改它们等于改判据，必须连注释里的实测一起复核。"""

    def test_constants(self):
        self.assertEqual(am.COLLAPSE_WINDOW_S, 0.5)
        self.assertEqual(am.COLLAPSE_LOW_HZ, 150.0)
        self.assertEqual(am.COLLAPSE_MID_LO_HZ, 600.0)
        self.assertEqual(am.COLLAPSE_MID_HI_HZ, 3000.0)
        self.assertEqual(am.COLLAPSE_LOW_SHARE, 0.30)
        self.assertEqual(am.COLLAPSE_MID_SHARE, 0.02)
        self.assertEqual(am.COLLAPSE_REPORT_SHARE, 0.20)
        self.assertEqual(am.COLLAPSE_MIN_WINDOWS, 2)

    def test_two_shares_imply_the_ratio(self):
        """两条占比同时成立时低/中能量比自动 ≥ 11.8 dB —— 判据里不必再单列比值门槛。"""
        ratio_db = 10.0 * np.log10(am.COLLAPSE_LOW_SHARE / am.COLLAPSE_MID_SHARE)
        self.assertAlmostEqual(ratio_db, 11.76, places=2)


class Degenerate(unittest.TestCase):
    def test_pure_low_tone_is_caught(self):
        rep = am.spectrum_collapse(_stereo(_tone(67.0, 4.0)), RATE)
        self.assertIsNotNone(rep)
        self.assertTrue(rep["collapsed"])
        self.assertEqual(rep["hits"], rep["windows"])
        self.assertEqual(rep["windows"], 8)
        self.assertAlmostEqual(rep["share"], 1.0)
        self.assertAlmostEqual(rep["peak_hz"], 67.0, delta=2.0)
        self.assertGreater(rep["low_share"], 0.99)
        self.assertLess(rep["mid_share"], 0.001)
        self.assertEqual(rep["ranges"], [(0.0, 4.0)])

    def test_note_names_the_numbers_and_the_caveat(self):
        rep = am.spectrum_collapse(_stereo(_tone(67.0, 4.0)), RATE)
        note = am.spectrum_collapse_note(rep, label="段 2 ")
        self.assertIn("段 2 ", note)
        self.assertIn("100%", note)
        self.assertIn("8/8", note)
        self.assertIn("%.0f Hz" % rep["peak_hz"], note)
        # 措辞必须同时说清「不是响度/限幅问题」与「判据分不清冲击音效」这两件事。
        self.assertIn("母带链也修不出", note)
        self.assertIn("换种子", note)
        self.assertIn("冲击音效", note)

    def test_mixed_segment_reports_contiguous_ranges(self):
        low = _tone(67.0, 2.0)
        mid = _tone(1000.0, 2.0)
        mono = np.concatenate([low, mid, low, mid])
        rep = am.spectrum_collapse(_stereo(mono), RATE)
        self.assertEqual(rep["windows"], 16)
        self.assertEqual(rep["hits"], 8)
        self.assertEqual(rep["ranges"], [(0.0, 2.0), (4.0, 6.0)])
        self.assertTrue(rep["collapsed"])


class Clean(unittest.TestCase):
    def test_normal_material_is_not_reported(self):
        rng = np.random.RandomState(7)
        cases = {
            "白噪": 0.1 * rng.randn(4 * RATE),
            "1 kHz 纯音": _tone(1000.0, 4.0),
            "低频与谐波各半": _tone(67.0, 4.0, 0.2) + _tone(2000.0, 4.0, 0.2),
            "静音": np.zeros(4 * RATE),
        }
        for name, mono in cases.items():
            rep = am.spectrum_collapse(_stereo(mono), RATE)
            self.assertIsNotNone(rep, name)
            self.assertFalse(rep["collapsed"], name)
            self.assertEqual(rep["hits"], 0, name)
            self.assertIsNone(am.spectrum_collapse_note(rep), name)

    def test_a_couple_of_impact_windows_stay_quiet(self):
        """零星一两窗冲击音效不是故障：门槛是**占比**，不是「有没有」。"""
        mono = np.concatenate([_tone(67.0, 0.5), _tone(1000.0, 11.5)])
        rep = am.spectrum_collapse(_stereo(mono), RATE)
        self.assertEqual(rep["hits"], 1)
        self.assertLess(rep["share"], am.COLLAPSE_REPORT_SHARE)
        self.assertFalse(rep["collapsed"])
        self.assertIsNone(am.spectrum_collapse_note(rep))

    def test_share_at_the_gate_fires(self):
        mono = np.concatenate([_tone(67.0, 2.0), _tone(1000.0, 8.0)])
        rep = am.spectrum_collapse(_stereo(mono), RATE)
        self.assertEqual(rep["hits"], 4)
        self.assertAlmostEqual(rep["share"], am.COLLAPSE_REPORT_SHARE)
        self.assertTrue(rep["collapsed"])


class Unmeasurable(unittest.TestCase):
    """``None`` 与 ``{"collapsed": False}`` 必须分得开 —— 那是 ``noise_bursts`` 的教训。"""

    def test_none_means_not_measured(self):
        cases = {
            "比两个窗还短": (np.zeros(RATE // 2), RATE),
            "采样率 0": (np.zeros(2 * RATE), 0),
            "采样率 nan": (np.zeros(2 * RATE), float("nan")),
            "采样率负": (np.zeros(2 * RATE), -32000),
            "含 inf": (np.array([[np.inf] * (2 * RATE)]), RATE),
            "四维": (np.zeros((1, 1, 2, 2 * RATE)), RATE),
            "窗长不合法": (np.zeros(2 * RATE), RATE),
        }
        for name, (wave, rate) in cases.items():
            kw = {"window_s": 0.0} if name == "窗长不合法" else {}
            self.assertIsNone(am.spectrum_collapse(wave, rate, **kw), name)

    def test_note_of_nothing_is_nothing(self):
        self.assertIsNone(am.spectrum_collapse_note(None))
        self.assertIsNone(am.spectrum_collapse_note({}))


class Shapes(unittest.TestCase):
    def test_all_input_shapes_agree(self):
        mono = _tone(67.0, 4.0)
        base = am.spectrum_collapse(_stereo(mono), RATE)
        self.assertEqual(am.spectrum_collapse(mono, RATE)["hits"], base["hits"])
        self.assertEqual(
            am.spectrum_collapse(_stereo(mono)[np.newaxis, ...], RATE)["hits"],
            base["hits"])

    def test_input_is_not_mutated(self):
        wave = _stereo(_tone(67.0, 4.0))
        before = wave.copy()
        am.spectrum_collapse(wave, RATE)
        self.assertTrue(np.array_equal(wave, before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
