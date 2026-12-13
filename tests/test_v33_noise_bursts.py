# -*- coding: utf-8 -*-
"""v33 回归：``audio_master.noise_bursts`` —— 把"爆音"变成可对账的坐标。

背景：用户三轮反馈「声音有爆音」。前几轮的修复全在响度与限幅上，而逐层取证把
嫌疑排干净了：限幅器实测 ``lim 0.0 dB`` 全程未介入；拼接焊点从 5.1--9.9 ms 压到
0.6--1.0 ms；分段 WAV 直读（不过 AAC）就有；音频 latent absmax 3.026 远低于 8 的
阈值 —— 「latent 尖峰」这个假设被两轮独立运行否掉。剩下的只有音频 VAE 解码自己
吐出来的**高频毛刺**：本轮 seg_02 实测 2 处，3.510~3.540s 高频占 86%、
3.940~4.010s 占 90%，峰值 0.27/0.28，且落在成片真正使用的区间里。

★ 名字在 2026-12-05 改过：以前叫「近奈奎斯特噪声爆」，是错的。逐窗谱实测成片命中窗
（先三段、后五段 8 处复测：>12 kHz 只有 1--32%、>14 kHz ≤3%），能量压在 **8--12 kHz**，
不在奈奎斯特邻域 —— 挂那个名字会误导人去加一道反镜像低通（对本包音频只会把齿音
一起削掉）。所以 :func:`noise_burst_note` 现在同时报 >8 kHz 与 >12 kHz 两档，
判定口径不变，只是**读者能分清贴奈奎斯特的毛刺和 8--12 kHz 的内容**。

判据（三条同时成立）：20 ms 窗内 峰值 ≥0.02 且 8 kHz 以上功率占比 >60% 且
符号逐样本翻转率 >40%。这里钉死的是**它不能误报**——爆音一旦被量到一堆假阳性，
它就又是一条没人信的诊断行（本包已经有过这种教训）：

1. 真的高频毛刺要抓到，时间坐标包住注入点；
2. **单个满幅咔哒（1 样本冲击）不能抓到** —— 它频谱平，高频只占一半，也没有逐样本翻转；
3. 语音般的低频信号、静音、极小的底噪都不报（``min_peak`` 地板有效）；
4. 只读、形状宽容（(C,N)/(B,C,N)/(N,)/list）、输入坏就返回空而不抛；
5. 相邻命中按 ``BURST_MERGE_MS`` 合并成一处，note 里给出处数与"不是响度问题"。

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    python tests/test_v33_noise_bursts.py
"""
import importlib.machinery
import importlib.util
import math
import os
import sys
import types
import unittest

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")

_pkg = types.ModuleType("amstub33")
_pkg.__path__ = [PKG]
sys.modules["amstub33"] = _pkg
_common = types.ModuleType("amstub33.common")
_common.log = lambda *a, **k: None
_common.warn = lambda *a, **k: None
sys.modules["amstub33.common"] = _common

_name = "amstub33.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name,
                                          os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402

RATE = 32000


def _tone(freq, seconds, amp=0.3, rate=RATE, phase=0.0):
    n = int(round(seconds * rate))
    return amp * np.sin(2.0 * np.pi * freq * np.arange(n) / rate + phase)


def _inject(wave, start_s, signal):
    """就地叠一段信号进去（返回新数组，原数组不动）。"""
    out = wave.astype(np.float64, copy=True)
    i = int(round(start_s * RATE))
    out[i:i + len(signal)] += signal
    return out


def _burst(seconds=0.04, amp=0.3, rate=RATE):
    """一段贴着奈奎斯特的毛刺：逐样本变号 + 随机包络。

    这就是解码毛刺最"纯"的形状 —— 能量贴在奈奎斯特（16 kHz）上，符号逐样本翻转。
    实测 seg_02 那两处高频占比 86%/90%，合成的这个 >8 kHz≈100% 且 >12 kHz≈100%，
    比真病灶更"纯"，所以它只能验「抓得到」与「>12k 那一档确实算得出高值」，
    不能拿来校准阈值。真实成片那种压在 8--12 kHz 的形状见 :class:`BandSplit`。
    """
    n = int(round(seconds * rate))
    rng = np.random.default_rng(7)
    return amp * ((-1.0) ** np.arange(n)) * rng.uniform(0.4, 1.0, n)


class Thresholds(unittest.TestCase):
    """改这些数必须连带复核归因结论，所以先钉住。"""

    def test_criteria_constants(self):
        self.assertEqual((am.BURST_WINDOW_MS, am.BURST_HOP_MS), (20.0, 10.0))
        self.assertEqual(am.BURST_HF_HZ, 8000.0)
        # ★ 第二档只用于**报告**，不参与判定（判定改口径等于换一批漏报，得单独取证）
        self.assertEqual(am.BURST_HF2_HZ, 12000.0)
        self.assertGreater(am.BURST_HF2_HZ, am.BURST_HF_HZ)
        self.assertGreater(am.BURST_HF_SHARE, 0.5,
                           "过半就不叫'压在高频之外'了")
        self.assertGreater(am.BURST_FLIP_RATE, 0.33)
        self.assertGreaterEqual(am.BURST_MERGE_MS, am.BURST_WINDOW_MS)


class Detects(unittest.TestCase):
    def test_injected_burst_is_found_and_bracketed(self):
        base = _tone(150.0, 4.0, 0.25)
        wave = _inject(base, 2.0, _burst(0.04, 0.60))
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)
        self.assertLessEqual(hits[0]["start"], 2.0)
        self.assertGreaterEqual(hits[0]["end"], 2.04)
        self.assertLess(hits[0]["start"], 2.02, "时间坐标飘了")
        self.assertGreater(hits[0]["hf_share"], am.BURST_HF_SHARE)
        self.assertGreater(hits[0]["flip_rate"], am.BURST_FLIP_RATE)
        self.assertGreaterEqual(hits[0]["peak"], am.BURST_MIN_PEAK)
        self.assertGreaterEqual(hits[0]["windows"], 1)
        self.assertTrue(math.isfinite(hits[0]["rms_dbfs"]))
        # ★ 第二档：合成毛刺贴在奈奎斯特上，>12 kHz 那一档必须也高，否则这档是摆设
        self.assertIn("hf_share_12k", hits[0])
        self.assertGreater(hits[0]["hf_share_12k"], 0.5, "%r" % hits[0])
        self.assertLessEqual(hits[0]["hf_share_12k"], 1.0)

    def test_two_clusters_apart_are_two_bursts(self):
        wave = _tone(200.0, 6.0, 0.25)
        wave = _inject(wave, 1.0, _burst(0.05, 0.55))
        wave = _inject(wave, 4.5, _burst(0.05, 0.50))
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 2, "%r" % hits)
        self.assertLess(hits[0]["start"], hits[1]["start"])
        note = am.noise_burst_note(hits, RATE, duration_s=6.0)
        self.assertIn("检出 2 处", note)
        self.assertIn("6.00s", note)

    def test_close_hits_merge_into_one(self):
        """两处毛刺间隔 10 ms（< BURST_MERGE_MS）应并成一处，别把日志刷成噪声。"""
        wave = _tone(200.0, 5.0, 0.25)
        wave = _inject(wave, 2.0, _burst(0.02, 0.55))
        wave = _inject(wave, 2.010, _burst(0.02, 0.55))
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)


class DoesNotDetect(unittest.TestCase):
    def test_clean_speech_like_is_quiet(self):
        wave = (_tone(150.0, 3.0, 0.3) + _tone(900.0, 3.0, 0.12)
                + _tone(2400.0, 3.0, 0.04))
        self.assertEqual(am.noise_bursts(wave, RATE), [])
        self.assertIsNone(am.noise_burst_note([], RATE))

    def test_single_full_scale_click_is_not_a_burst(self):
        """★ 关键反例：满幅 1 样本冲击听起来就是"爆"，但它不是高频毛刺。

        冲击谱近似平坦，8 kHz 以上只占约一半能量（<60%），且没有逐样本符号翻转。
        这条要是红了，说明判据退化成"有个大峰值就报"，日志立刻没人信。
        """
        wave = _tone(150.0, 3.0, 0.25)
        spike = np.zeros_like(wave)
        spike[int(1.5 * RATE)] = 1.0
        self.assertEqual(am.noise_bursts(wave + spike, RATE), [],
                         "把咔哒当毛刺了 —— 判据不能只看峰值")

    def test_step_transient_is_not_a_burst(self):
        """8 样本满幅方波台阶：峰高、边沿陡，但不是逐样本翻转的毛刺。"""
        wave = _tone(120.0, 3.0, 0.3)
        i = int(1.2 * RATE)
        wave[i:i + 8] = 0.95
        self.assertEqual(am.noise_bursts(wave, RATE), [])

    def test_sub_threshold_hiss_is_ignored(self):
        """同一形状、只差响度：峰值低于 ``min_peak`` 就不报，高于就报。

        这条专门验地板卡在哪 —— 判据另两条（占比/翻转）在这里全都满足，
        所以如果两条都报或都不报，就是 ``BURST_MIN_PEAK`` 管不住东西。
        """
        base = _tone(150.0, 1.0, 0.001)
        self.assertLess(am.BURST_MIN_PEAK, 0.1, "地板得卡在「听得见」以下")
        self.assertEqual(am.noise_bursts(base + _burst(1.0, am.BURST_MIN_PEAK * 0.3),
                                         RATE), [], "低于地板还报")
        self.assertGreaterEqual(
            len(am.noise_bursts(base + _burst(1.0, am.BURST_MIN_PEAK * 3.0), RATE)), 1,
            "响 10 倍的同一形状不报 —— 拦路的是别的判据，不是地板")

    def test_silence_is_not_reported(self):
        self.assertEqual(am.noise_bursts(np.zeros((2, RATE * 2)), RATE), [])


class Robustness(unittest.TestCase):
    def test_read_only(self):
        wave = _inject(_tone(150.0, 3.0, 0.25), 1.0, _burst(0.05, 0.4))
        before = wave.copy()
        am.noise_bursts(wave, RATE)
        self.assertTrue(np.array_equal(before, wave))

    def test_shapes_agree(self):
        mono = _inject(_tone(150.0, 2.0, 0.25), 1.0, _burst(0.05, 0.6))
        one = len(am.noise_bursts(mono, RATE))
        self.assertEqual(one, 1)
        self.assertEqual(len(am.noise_bursts(np.stack([mono, mono]), RATE)), one)
        self.assertEqual(len(am.noise_bursts(mono.reshape(1, 1, -1), RATE)), one)
        self.assertEqual(len(am.noise_bursts([[mono.tolist()]], RATE)), one,
                         "list 输入应被认出来（不是必须 tensor）")

    def test_garbage_never_raises(self):
        for bad in (None, [], [[]], "audio", np.zeros((2, 4)),
                    np.full((2, 200), float("nan")),
                    np.stack([np.full(200, np.inf), np.full(200, 0.1)])):
            self.assertEqual(am.noise_bursts(bad, RATE), [], "%r" % (bad,))

    def test_bad_sample_rate(self):
        wave = _inject(_tone(150.0, 2.0, 0.25), 1.0, _burst(0.05, 0.6))
        self.assertGreaterEqual(len(am.noise_bursts(wave, RATE)), 1)
        for rate in (0, None, float("nan"), float("inf"), -32000):
            self.assertEqual(am.noise_bursts(wave, rate), [], "rate=%r" % (rate,))

    def test_window_larger_than_signal(self):
        wave = _burst(0.05, 0.3)
        self.assertEqual(am.noise_bursts(wave, RATE, window_ms=500.0), [])

    def test_can_measure_separates_untested_from_clean(self):
        """★ 2026-12-05（第 7 轮）：空命中得分得清"没测"与"测了且干净"。

        ``noise_bursts`` 对两者都返回 ``[]``（保持既有调用方的形状契约不变），所以
        "能不能测"必须是另一个能问出口的问题 —— 否则一条链可以带着从没跑过判据的
        音频报告"没有爆音"。
        """
        dirty = _inject(_tone(150.0, 2.0, 0.25), 1.0, _burst(0.05, 0.6))
        clean = _tone(150.0, 2.0, 0.25)
        self.assertTrue(am.noise_bursts_can_measure(clean, RATE))
        self.assertEqual(am.noise_bursts(clean, RATE), [],
                         "这条应当是**扫过且干净**")
        for bad in (None, "audio", np.zeros((2, 4)), np.zeros((2, 8))):
            self.assertFalse(am.noise_bursts_can_measure(bad, RATE), "%r" % (bad,))
        self.assertFalse(am.noise_bursts_can_measure(dirty, 0))
        self.assertFalse(am.noise_bursts_can_measure(dirty, float("nan")))
        # 窗短到铺不出像样的 FFT（不足 16 个样本）：门槛与 noise_bursts 同一份
        self.assertFalse(am.noise_bursts_can_measure(
            dirty, RATE, window_ms=15.0 * 1000.0 / RATE))
        # 信号短过一个窗 = 一条判据都没跑过，不能算"扫过"
        self.assertFalse(am.noise_bursts_can_measure(_burst(0.05, 0.3), RATE,
                                                     window_ms=500.0))
        # 能测的输入必须与 noise_bursts 的门槛**完全一致**（一处改了两处都得改）
        self.assertTrue(am.noise_bursts_can_measure(dirty, RATE))
        self.assertGreaterEqual(len(am.noise_bursts(dirty, RATE)), 1)


class Note(unittest.TestCase):
    def test_note_text(self):
        hits = [{"start": 1.234, "end": 1.288, "windows": 3, "peak": 0.31,
                 "hf_share": 0.87, "hf_share_12k": 0.12, "flip_rate": 0.61,
                 "rms_dbfs": -12.0}]
        note = am.noise_burst_note(hits, RATE, duration_s=8.0, label="seg_02: ")
        self.assertIn("seg_02: 检出 1 处高频噪声爆", note)
        self.assertNotIn("近奈奎斯特噪声爆", note,
                         "旧名留着 = 误导别人去加反奈奎斯特低通（实测修不动）")
        self.assertIn("本段 8.00s", note)
        self.assertIn("1.234~1.288s", note)
        self.assertIn("峰值0.31", note)
        self.assertIn("高频占87%（其中>12k 12%）", note)
        self.assertIn("不是响度或限幅问题", note)
        self.assertIn("只能重渲点名这几段", note)
        self.assertIn("换种子", note)

    def test_note_explains_the_second_band(self):
        """note 必须自己说清 >12k 那一档为什么存在 —— 否则读者只会多看不懂的数字。"""
        hits = [{"start": 1.0, "end": 1.04, "windows": 2, "peak": 0.4,
                 "hf_share": 0.65, "hf_share_12k": 0.03, "flip_rate": 0.55,
                 "rms_dbfs": -13.0}]
        note = am.noise_burst_note(hits, RATE)
        # ★ 只钉"这句话把两档区间报出来了"的**格式**，不钉具体数字：那些是素材实测值，
        # 多一段成片就会变（本轮 0--24% → 1--32%），钉死数字的测试会在正确的改动上发红，
        # 比不测更糟。见 docs §21.8 第 8 条。
        self.assertRegex(note, r">12 kHz 只有 \d+--\d+%")
        self.assertRegex(note, r">14 kHz [≤<]\d+%")
        self.assertIn("反奈奎斯特低通修不动它", note)

    def test_note_survives_hits_without_the_new_field(self):
        """向后兼容：旧命中字典（没有 hf_share_12k）不能把日志行炸掉。"""
        hits = [{"start": 0.5, "end": 0.54, "windows": 1, "peak": 0.3,
                 "hf_share": 0.9, "flip_rate": 0.6, "rms_dbfs": -15.0}]
        note = am.noise_burst_note(hits, RATE)
        self.assertIn("高频占90%（其中>12k 0%）", note)

    def test_more_than_six_bursts_is_summarised(self):
        hits = [{"start": i * 0.5, "end": i * 0.5 + 0.04, "windows": 2,
                 "peak": 0.3, "hf_share": 0.8, "flip_rate": 0.5, "rms_dbfs": -14.0}
                for i in range(9)]
        note = am.noise_burst_note(hits, RATE)
        self.assertIn("检出 9 处", note)
        self.assertIn("另有 3 处", note)

    def test_empty_is_none(self):
        self.assertIsNone(am.noise_burst_note([], RATE))
        self.assertIsNone(am.noise_burst_note(None, RATE))

    def test_missing_duration_omits_the_span(self):
        hits = [{"start": 0.1, "end": 0.2, "windows": 1, "peak": 0.3,
                 "hf_share": 0.8, "flip_rate": 0.5, "rms_dbfs": -14.0}]
        self.assertNotIn("本段", am.noise_burst_note(hits, RATE))


class PerChannelTests(unittest.TestCase):
    """★ 逐声道跑判据（2026-12-04 补）：先混音会把单侧毛刺压低 6 dB。

    这条不是洁癖 —— 只有**一条腿**响才是"可能是我们自己写坏"的形状，而它恰好是
    均值口径最容易漏的那一类。漏掉可修的、只留下不可修的，结论会一路带歪。
    """

    def _base(self, seconds=3.0):
        # 幅度是有过的：底噪太轻的话，混音口径也抓得到单侧爆，"以前会漏"这句就
        # 只是嘴上说说。0.30/0.12 这组实测混音 0 命中、逐声道 1 命中（share 0.83），
        # 和真实分段 WAV 里语音 + 一条腿毛刺的比例对得上。
        return _tone(150.0, seconds, 0.30) + _tone(900.0, seconds, 0.12)

    def test_single_side_burst_is_not_drowned_by_the_mix(self):
        """注入左腿、右腿干净：均值口径以前检不出，现在必须检出并标明只左。"""
        base = self._base()
        left = _inject(base, 1.5, _burst(0.05, 0.55))
        wave = np.stack([left, base])                      # (2, N)
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)
        self.assertEqual(hits[0]["channels"], [0], "归因错了，响的是左腿")
        self.assertLessEqual(hits[0]["start"], 1.5)
        self.assertGreaterEqual(hits[0]["end"], 1.55)
        # 坐实"以前会漏"：同一份数据手动混音后按老口径测，确实一个都不报
        self.assertEqual(am.noise_bursts(np.mean(wave, axis=0), RATE), [],
                         "混音口径若能抓到，这条回归就没意义了")

    def test_both_sides_merge_into_one_hit(self):
        base = self._base()
        boom = _burst(0.05, 0.55)
        wave = np.stack([_inject(base, 1.5, boom),
                         _inject(base, 1.5, boom * 0.9)])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "同刻的双腿命中不该刷成两行：%r" % (hits,))
        self.assertEqual(hits[0]["channels"], [0, 1])

    def test_right_only_reports_channel_one(self):
        base = self._base()
        wave = np.stack([base, _inject(base, 1.0, _burst(0.05, 0.55))])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual([h["channels"] for h in hits], [[1]])

    def test_mono_behaviour_is_unchanged(self):
        base = self._base()
        mono = _inject(base, 1.5, _burst(0.05, 0.55))
        hits = am.noise_bursts(mono, RATE)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["channels"], [0], "单声道只会有 0 号腿")
        # 复制成两条一样的腿：命中数必须和单声道一致，别凭空翻倍
        self.assertEqual(len(am.noise_bursts(np.stack([mono, mono]), RATE)),
                         len(hits))

    def test_note_names_a_single_side_hit_only_when_it_can(self):
        hits = [{"start": 1.234, "end": 1.288, "windows": 3, "peak": 0.31,
                 "hf_share": 0.87, "flip_rate": 0.61, "rms_dbfs": -12.0,
                 "channels": [0]}]
        self.assertNotIn("仅左声道", am.noise_burst_note(hits, RATE),
                         "不知道有几条腿就别断言'单侧'（单声道输入必须照旧）")
        note = am.noise_burst_note(hits, RATE, channels=2)
        self.assertIn("仅左声道", note)
        self.assertIn("先查本包再重渲", note)
        both = [dict(hits[0], channels=[0, 1])]
        self.assertNotIn("仅", am.noise_burst_note(both, RATE, channels=2))

    def test_channels_helper_leaves_bad_legs_out(self):
        base = self._base()
        left = _inject(base, 1.5, _burst(0.05, 0.55))
        wave = np.stack([left, base])
        chans = am._burst_channels(wave)
        self.assertEqual(len(chans), 2)
        self.assertEqual(chans[0].shape, wave.shape[1:])
        nan = wave.copy()
        nan[1] = np.nan
        self.assertEqual(len(am._burst_channels(nan)), 1, "整条非有限的腿该丢掉")
        self.assertIsNone(am._burst_channels(np.full((2, 64), np.nan)))
        self.assertIsNotNone(am._burst_shape(wave))


class BandSplit(unittest.TestCase):
    """★ >12 kHz 那一档为什么存在（2026-12-05 实测驱动）。

    判据只看「8 kHz 以上整块 >60%」，于是**贴奈奎斯特的毛刺**和**压在 8--12 kHz 的
    内容**（真实成片里命中的正是这一类）会得到同一句话。名字以前叫"近奈奎斯特"，
    读的人就会去找反镜像低通 —— 而那种滤波器对 8--12 kHz 的病灶只会连齿音一起削。
    这一类钉的是：两档确实分得开、且第二档**只影响措辞、不影响命中数**。
    """

    def _burst_at(self, freq, seconds=0.05, amp=0.55):
        """单音毛刺：符号照样逐样本翻（32 kHz 采 9.5 kHz → 翻转率≈0.59），
        但能量集中在那根频线上，不像 :func:`_burst` 那样铺满奈奎斯特。"""
        n = int(round(seconds * RATE))
        rng = np.random.default_rng(11)
        return amp * np.sin(2.0 * np.pi * freq * np.arange(n) / RATE) * rng.uniform(
            0.5, 1.0, n)

    def _wave_8_12(self):
        return _inject(_tone(150.0, 3.0, 0.25) + _tone(900.0, 3.0, 0.12),
                       1.5, self._burst_at(9500.0))

    def test_8_12k_hit_reports_a_low_second_band(self):
        wave = self._wave_8_12()
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)
        self.assertGreater(hits[0]["hf_share"], am.BURST_HF_SHARE,
                           "9.5 kHz 单音必须仍被 8 kHz 判据抓到（判定口径没变）")
        self.assertLess(hits[0]["hf_share_12k"], 0.35, "%r" % hits[0])
        self.assertLess(hits[0]["hf_share_12k"], hits[0]["hf_share"])
        note = am.noise_burst_note(hits, RATE, duration_s=3.0)
        self.assertIn("（其中>12k %d%%）" % int(round(
            hits[0]["hf_share_12k"] * 100.0)), note)

    def test_nyquist_shaped_hit_reports_a_high_second_band(self):
        """对照：同样一段注入，贴奈奎斯特的形状 >12k 那档必须顶到接近满。"""
        hits = am.noise_bursts(
            _inject(_tone(150.0, 3.0, 0.25), 1.5, _burst(0.05, 0.55)), RATE)
        self.assertEqual(len(hits), 1)
        self.assertGreater(hits[0]["hf_share_12k"], 0.8, "%r" % hits[0])

    def test_second_band_is_report_only(self):
        """换掉 hf2_hz 只能改数，不能改命中：判定阈值没被这次改名带歪。"""
        trace = self._wave_8_12()
        win = int(round(am.BURST_WINDOW_MS * RATE / 1000.0))
        hop = max(1, int(round(am.BURST_HOP_MS * RATE / 1000.0)))
        args = (RATE, win, hop, am.BURST_HF_HZ, am.BURST_HF_SHARE,
                am.BURST_FLIP_RATE, am.BURST_MIN_PEAK, am.BURST_MERGE_MS)
        base = am._bursts_1d(trace, *args)
        high = am._bursts_1d(trace, *args, hf2_hz=20000.0)
        self.assertEqual([(h["start"], h["end"], h["peak"]) for h in base],
                         [(h["start"], h["end"], h["peak"]) for h in high])
        self.assertLessEqual(sum(h["hf_share_12k"] for h in high),
                             sum(h["hf_share_12k"] for h in base))

    def _one_leg(self, trace):
        """绕过跨声道合并，直接拿单腿的命中（合并逻辑在上面已被验过）。"""
        return am._bursts_1d(
            trace, RATE, int(round(am.BURST_WINDOW_MS * RATE / 1000.0)),
            max(1, int(round(am.BURST_HOP_MS * RATE / 1000.0))), am.BURST_HF_HZ,
            am.BURST_HF_SHARE, am.BURST_FLIP_RATE, am.BURST_MIN_PEAK,
            am.BURST_MERGE_MS)

    def test_merged_hit_keeps_the_loudest_leg(self):
        """跨声道合并时两档都取最大值 —— 只取 hf_share 会把"哪一档"说反。"""
        base = _tone(150.0, 3.0, 0.25) + _tone(900.0, 3.0, 0.12)
        wave = np.stack([_inject(base, 1.5, self._burst_at(9500.0, amp=0.55)),
                         _inject(base, 1.5, _burst(0.05, 0.55))])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)
        self.assertEqual(hits[0]["channels"], [0, 1])
        leg_lo, leg_hi = self._one_leg(wave[0]), self._one_leg(wave[1])
        self.assertTrue(leg_lo and leg_hi, "%r / %r" % (leg_lo, leg_hi))
        self.assertLess(leg_lo[0]["hf_share_12k"], leg_hi[0]["hf_share_12k"])
        self.assertAlmostEqual(hits[0]["hf_share_12k"],
                               leg_hi[0]["hf_share_12k"], places=9)
        self.assertGreater(hits[0]["hf_share_12k"], 0.8,
                           "另一条腿是贴奈奎斯特的，合并后不能被低的那腿盖掉")


if __name__ == "__main__":
    unittest.main(verbosity=2)
