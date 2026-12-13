# -*- coding: utf-8 -*-
"""v37 回归：噪声爆的**单侧命中**要先量另一腿，才许说"像我们写坏的"。

背景：v33 把爆音改成逐声道判定，于是多了"只有一条腿过门"这件事，v33/v34 的判词当场
把它解读成「模型不会只往一只耳朵里塞毛刺 → 更像写入/交织出了问题」。那句话是在**合成
fixture** 上验的（当时真实分段里一个单侧命中都没有，docs §19 就是这么记的）。本轮第一次
落到真实素材：seg_05 3.920~3.940s 只报了右腿（突出度 2.3）。把两腿都量一遍之后：

    全文件  逐样本相同比例 0.0   rms|L-R|/rms|L+R| 0.078   互相关峰值在 0 lag
    命中窗  峰值 L 0.641 / R 0.642   >8k 带通能量比 0.92   带通互相关 0.42

也就是说这份文件的立体声是好的，两腿**都有**这颗毛刺，右腿只是运气好过了 60% 那道门。
老判词会在一份没坏的文件上指控本包 —— 而"指控本包"和"只能重渲"是两条完全不同的处置路，
说错方向人就白查代码、白烧显卡。

于是归因换成一个不受内容差异影响的量：**命中窗内 >8 kHz 带通后的波形**。三组合成数据
把它和老口径的差别钉在这里（``tools/scratch_near_threshold.py``）：

    只往一条腿注入        带通能量比 0.000  相关 −0.01  → 真单侧，该指认本包
    两腿同一颗，另一腿叠 60 Hz 低频把它的 hf_share 稀释到没过门
                          带通能量比 1.000  相关 1.00   → 同源；但老口径看到
                          hf_share 比 0.47、峰值比 1.89，**判错**
    两腿同一颗，音量只剩 0.25
                          带通能量比 0.250  相关 1.00   → 同源；只看能量比也会判错，
                          是那道互相关把它挡下来的

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    python tests/test_v37_burst_leg_attribution.py
"""
import importlib.machinery
import importlib.util
import os
import sys
import types
import unittest

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")

_pkg = types.ModuleType("amstub37")
_pkg.__path__ = [PKG]
sys.modules["amstub37"] = _pkg
_common = types.ModuleType("amstub37.common")
_common.log = lambda *a, **k: None
_common.warn = lambda *a, **k: None
sys.modules["amstub37.common"] = _common

_name = "amstub37.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
am = importlib.util.module_from_spec(importlib.util.spec_from_loader(_name, _ld))
sys.modules[_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402

RATE = 32000


def _tone(freq, seconds, amp=0.3):
    n = int(round(seconds * RATE))
    return amp * np.sin(2.0 * np.pi * freq * np.arange(n) / RATE)


def _burst(seconds=0.04, amp=0.6):
    """贴着奈奎斯特的毛刺：逐样本变号 + 随机包络（与 v33 同款）。"""
    n = int(round(seconds * RATE))
    rng = np.random.default_rng(7)
    return amp * ((-1.0) ** np.arange(n)) * rng.uniform(0.4, 1.0, n)


def _inject(wave, start_s, signal):
    out = wave.astype(np.float64, copy=True)
    i = int(round(start_s * RATE))
    out[i:i + len(signal)] += signal
    return out


BASE = _tone(150.0, 4.0, 0.25)
BOOM = _burst(0.04, 0.60)


class Attribution(unittest.TestCase):
    def test_injection_into_one_leg_is_true_solo(self):
        """另一腿带通之后什么都没有 —— 这才有资格指认写入/交织。"""
        wave = np.stack([_inject(BASE, 2.0, BOOM), BASE])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual([h["channels"] for h in hits], [[0]], "%r" % hits)
        lone = am._burst_solo_share(hits[0])
        self.assertIsNotNone(lone, "量过另一腿就该给结论")
        self.assertTrue(lone["solo"], "%r" % lone)
        self.assertLessEqual(lone["rms_ratio"], am.BURST_SOLO_HF_ENERGY_RATIO)
        note = am.noise_burst_note(hits, RATE, channels=2)
        self.assertIn("仅左声道", note)
        self.assertIn("先查本包再重渲", note)
        self.assertNotIn("不指向写入/交织", note)

    def test_low_frequency_content_on_the_other_leg_is_not_blame(self):
        """两腿同一颗毛刺，另一腿被低频稀释到没过门 —— 不能指认本包。

        这正是 seg_05 的形状。老口径（比 hf_share / 比峰值）在这里判错：低频把
        ``hf_share`` 稀释下去、把峰值抬上来，两个都是内容差而不是毛刺差。
        """
        other = _inject(_inject(BASE, 2.0, BOOM), 1.9, _tone(60.0, 0.3, 0.8))
        wave = np.stack([_inject(BASE, 2.0, BOOM), other])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual([h["channels"] for h in hits], [[0]],
                         "这道 fixture 要的就是只有一条腿过门：%r" % hits)
        lone = am._burst_solo_share(hits[0])
        self.assertIsNotNone(lone)
        self.assertFalse(lone["solo"], "%r" % lone)
        self.assertGreater(lone["rms_ratio"], 0.9, "%r" % lone)
        # 老口径会看错的两个数字，这里确认它们确实"看起来像单侧"
        self.assertLess(lone["quiet_hf_share"] / max(lone["loud_hf_share"], 1e-9),
                        am.BURST_SOLO_HF_ENERGY_RATIO, "%r" % lone)
        note = am.noise_burst_note(hits, RATE, channels=2)
        self.assertNotIn("先查本包再重渲", note, note)
        self.assertIn("不指向写入/交织", note)
        self.assertNotIn("仅左声道", note)
        # ★ 「其中」不是「还有」：这一处已经在句子里点名了，聚合句再数一遍就会让人
        # 以为有两个位置（seg_05 实测 1 处，老句子读起来像 2 处）。
        self.assertIn("其中 1 处只有一条腿过门", note, note)
        self.assertNotIn("还有 1 处", note, note)
        # 互相关不能写成免责证据 —— 实测同源的一刻相关只有 0.42。
        self.assertNotIn("互相关接近 1", note, note)

    def test_attenuated_copy_is_still_the_same_burst(self):
        """音量差 4 倍的同源毛刺：能量比低到 0.25，靠互相关才不会被误指认。"""
        wave = np.stack([_inject(BASE, 2.0, BOOM),
                         _inject(BASE, 2.0, BOOM * 0.25)])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual([h["channels"] for h in hits], [[0]], "%r" % hits)
        lone = am._burst_solo_share(hits[0])
        self.assertLess(lone["rms_ratio"], am.BURST_SOLO_HF_ENERGY_RATIO,
                        "这组要是过不了能量比那道门，就测不到互相关那一层")
        self.assertGreater(lone["corr"], am.BURST_SOLO_HF_CORR, "%r" % lone)
        self.assertFalse(lone["solo"], "%r" % lone)
        self.assertNotIn("先查本包再重渲", am.noise_burst_note(hits, RATE, channels=2))

    def test_both_legs_hitting_stay_unannotated(self):
        boom = _inject(BASE, 2.0, BOOM)
        wave = np.stack([boom, boom * 0.9])
        hits = am.noise_bursts(wave, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)
        self.assertEqual(hits[0]["channels"], [0, 1])
        self.assertNotIn("仅", am.noise_burst_note(hits, RATE, channels=2))


class Evidence(unittest.TestCase):
    def test_multichannel_hits_carry_every_leg(self):
        wave = np.stack([_inject(BASE, 2.0, BOOM), BASE])
        hits = am.noise_bursts(wave, RATE)
        for hit in hits:
            self.assertEqual(sorted(hit["leg_hf"]), [0, 1], "%r" % (hit,))
            self.assertEqual(sorted(hit["leg_stats"]), [0, 1])
            for key, val in hit["leg_hf"].items():
                self.assertIn("rms", val, key)
                self.assertIn("corr", val, key)
            # 命中腿自己相关 1，另一腿的 rms 与它比值有意义
            self.assertAlmostEqual(hit["leg_hf"][0]["corr"], 1.0, places=6)

    def test_mono_input_gets_no_leg_evidence_and_keeps_the_old_wording(self):
        mono = _inject(BASE, 2.0, BOOM)
        hits = am.noise_bursts(mono, RATE)
        self.assertEqual(len(hits), 1, "%r" % hits)
        self.assertNotIn("leg_hf", hits[0], "单声道没有另一条腿，别造证据")
        self.assertNotIn("leg_stats", hits[0])
        self.assertNotIn("仅", am.noise_burst_note(hits, RATE))

    def test_hand_built_hit_without_evidence_keeps_the_old_sentence(self):
        """调用方手拼/老版本存的命中：没量过就不改判词（向后兼容的契约）。"""
        hits = [{"start": 1.234, "end": 1.288, "windows": 3, "peak": 0.31,
                 "hf_share": 0.87, "flip_rate": 0.61, "rms_dbfs": -12.0,
                 "channels": [0]}]
        note = am.noise_burst_note(hits, RATE, channels=2)
        self.assertIn("仅左声道", note)
        self.assertIn("先查本包再重渲", note)
        self.assertIsNone(am._burst_solo_share(hits[0]))

    def test_evidence_does_not_move_the_detector(self):
        """补证据不许改判据：命中数与逐声道单跑一致，且输入不被改写。"""
        base = _tone(150.0, 4.0, 0.25)
        wave = np.stack([_inject(base, 1.0, _burst(0.04, 0.60)),
                         _inject(base, 2.5, _burst(0.04, 0.60))])
        before = wave.copy()
        merged = am.noise_bursts(wave, RATE)
        self.assertTrue(np.array_equal(wave, before), "复查是只读的")
        self.assertEqual(len(merged), 2, "%r" % merged)
        self.assertEqual([h["channels"] for h in merged], [[0], [1]], "%r" % merged)
        self.assertEqual([round(h["start"], 2) for h in merged], [0.99, 2.49])
        per_leg = [len(am._bursts_1d(wave[i], RATE, 640, 320, am.BURST_HF_HZ,
                                     am.BURST_HF_SHARE, am.BURST_FLIP_RATE,
                                     am.BURST_MIN_PEAK, am.BURST_MERGE_MS))
                   for i in (0, 1)]
        self.assertEqual(sum(per_leg), len(merged),
                         "两条腿各一处，合并后不该多也不该少：%r / %r" % (per_leg, merged))


class BandPass(unittest.TestCase):
    def test_band_high_removes_low_frequency_content_only(self):
        tone = _tone(150.0, 0.2, 0.5)
        self.assertLess(float(np.sqrt(np.mean(am._band_high(tone, RATE) ** 2))),
                        1e-6, "150 Hz 该被清干净")
        boom = _burst(0.05, 0.6)
        kept = am._band_high(boom, RATE)
        self.assertGreater(float(np.sqrt(np.mean(kept ** 2))),
                           0.5 * float(np.sqrt(np.mean(boom ** 2))),
                           "贴着奈奎斯特的毛刺几乎全在带内")

    def test_band_high_is_a_measure_only_never_a_repair(self):
        """带通只服务归因。写进母带链就等于"用滤波器把质检自己的证据抹掉"。"""
        src = os.path.join(PKG, "audio_master.py")
        with open(src, "r", encoding="utf-8") as fh:
            body = fh.read()
        self.assertEqual(body.count("_band_high("), body.count("def _band_high(") + 1,
                         "_band_high 只该被 _burst_leg_hf 调用一次：%d" % body.count("_band_high("))

    def test_solo_constants_are_pinned(self):
        """改这两个数等于换一批"指认本包/不指认"的分布，要重新取证。"""
        self.assertEqual((am.BURST_SOLO_HF_ENERGY_RATIO, am.BURST_SOLO_HF_CORR),
                         (0.5, 0.6))


if __name__ == "__main__":
    unittest.main(verbosity=2)
