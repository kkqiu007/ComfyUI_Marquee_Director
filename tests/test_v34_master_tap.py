# -*- coding: utf-8 -*-
"""v34 回归：噪声爆的**两个测点**别再冒充彼此（母带前 / 成片口径）。

背景：v33 把噪声爆变成可对账的坐标之后，第一轮真实运行（seg_01，12.25s）就露出
一个口径漏洞 —— 那道质检测的是 ``vae_decode_audio`` 的原稿，而写盘前还要过
``audio_master``：-13 LUFS 归一 + 40 Hz 高通 + shaping。同一段的实测：

    母带前  2 处（5.260~5.280s 峰值 0.87 高频占 72% / 7.790~7.820s 峰值 0.62 占 74%）
    落盘 WAV 1 处（7.800~7.820s 峰值 0.55 高频占 65%）

少掉的那一处不是被"整体压低"压没的（2026-12-05 复查修正：归一是比例增益，比例增益
改不了频谱占比，原句在物理上不成立）。逐窗复算：5.260s 那条母带后峰值 0.548 仍远高于
0.02 的门槛，掉下去的是 **>8 kHz 占比**（72% → 57%，判据要 >60%），来源是 shaping 里
−3.5 dB @2 kHz 的高架衰减；三段 ``audio master`` 日志都是 ``lim 0.0 dB``，限幅器没介入。
所以毛刺没被修小，只是不再符合判据 —— "母带前有几处"**不等于**"报给你看的成片有几处"。
只报原稿那行，人会照着 5.26s 去重渲一段判据上已经干净的位置；只报成片那行，人会以为
声音被母带修好了。于是 ``video_io.save_clip`` 在母带之后另报一行「成片口径」。
这里钉住三件事：

1. 两行的前缀必须不同，且各自说清自己测的是哪一份（改名要过这条）；
2. 成片口径那个助手对 (C,N)/(B,C,N)/(N,)/torch 张量给同一个结论，坏输入不抛；
3. 逐声道判定（v33 补的）一路带到措辞里：只有一条腿响时要点名「仅左/右声道」，
   因为那是"可能是我们写入坏了"的形状，而双腿同刻才是声源侧。

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    python tests/test_v34_master_tap.py
"""
import ast
import importlib.machinery
import io
import importlib.util
import os
import sys
import types
import unittest

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")

_pkg = types.ModuleType("amstub34")
_pkg.__path__ = [PKG]
sys.modules["amstub34"] = _pkg
_name = "amstub34.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
am = importlib.util.module_from_spec(importlib.util.spec_from_loader(_name, _ld))
sys.modules[_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402

RATE = 32000
WARNINGS = []


def _extract(name):
    """从 video_io.py 里抠一个顶层函数出来跑（它模块层要 comfy，导不进来）。"""
    path = os.path.join(PKG, "video_io.py")
    with io.open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    picked = [n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == name]
    if not picked:
        raise AssertionError("%s not found in video_io.py" % name)
    ns = {"np": np, "audio_master": am, "torch": _torch(),
          "warn": lambda *a, **k: WARNINGS.append(a)}
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), path, "exec"), ns)
    return ns[name]


def _torch():
    try:
        import torch
        return torch
    except Exception:                          # 没装 torch 的环境也要能跑完回归
        return None


def _read(rel):
    with io.open(os.path.join(PKG, rel), encoding="utf-8") as fh:
        return fh.read()


BURST_AFTER = _extract("_burst_note_after_master")


def _tone(freq, seconds, amp):
    return amp * np.sin(2.0 * np.pi * freq * np.arange(int(round(seconds * RATE))) / RATE)


def _burst(seconds=0.05, amp=0.55):
    n = int(round(seconds * RATE))
    rng = np.random.default_rng(7)
    return amp * ((-1.0) ** np.arange(n)) * rng.uniform(0.4, 1.0, n)


def _base(seconds=3.0):
    return _tone(150.0, seconds, 0.30) + _tone(900.0, seconds, 0.12)


def _single_side(start_s=1.5):
    base = _base()
    left = base.astype(float).copy()
    b = _burst()
    i = int(round(start_s * RATE))
    left[i:i + len(b)] += b
    return np.stack([left, base])              # (2, N)：只左腿有毛刺


class TapLabels(unittest.TestCase):
    def test_the_two_taps_are_named_apart(self):
        eng = _read("engine.py")
        vio = _read("video_io.py")
        self.assertIn('log("⚠ 音频质检（母带前）: %s"', eng,
                      "engine 那行必须自报测的是原稿，不然和成片口径分不清")
        self.assertIn('log("⚠ 音频质检（成片口径）: %s"', vio,
                      "save_clip 必须自报测的是写盘那一份")
        self.assertNotIn('log("⚠ 音频质检: %s"', eng,
                         "无前缀的老写法回来了：两行会撞成同一条消息")

    def test_both_latent_lines_carry_the_qualifier(self):
        """一采/二采两行都得带「仅 latent」—— 2026-12-04 实测只挂在二采那行上。

        这行是渲染路径里**最早**出现的一句"音频正常"，读者先看到的就是它；限定语只
        给后面那行，等于把误导留在第一句。
        """
        eng = _read("engine.py")
        self.assertEqual(eng.count('log("audio latent: %s（仅 latent'), 2,
                         "两行音频 latent 日志必须都带限定语：%r" % (
                             [l for l in eng.splitlines() if "audio latent:" in l],))
        self.assertIn('audio_latent_report(samples, "一采后")', eng)

    def test_note_text_matches_what_was_measured(self):
        """19.3 / 19.4 各删掉一句过期结论，别让它们润色时悄悄回来。

        只查**函数体**：docstring 里还留着那句旧话，是为了记下"它为什么被删"。
        """
        src = _read("audio_master.py")
        tree = ast.parse(src)
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == "noise_burst_note"]
        self.assertEqual(len(fn), 1, "找不到被测函数，这条回归就成了空跑")
        body = ast.get_source_segment(src, fn[0].body[-1]) or ""
        self.assertNotIn("母带链改不动它", body,
                         "实测母带把同一处 0.62 压到 0.51、另一处直接压到门槛之下")
        self.assertIn("且必须换种子", body,
                      "同种子重渲实测逐比特复现 —— 不写这句，用户手工再点一次运行"
                      "就是白烧显卡")
        self.assertIn("不保证消掉", body,
                      "2026-12-13 实测同一段换 3 个种子仍是 3 处（位置只漂 ±0.8s）："
                      "判词不能把换种子写成万能解")
        self.assertIn("顶高也见过", body,
                      "同日实测母带 +10.5 dB 把毛刺从 0.26 顶到 0.84 —— "
                      "「母带链顶多把它压小一点」这半边同样过期")

    def test_save_clip_reports_after_mastering_only(self):
        vio = _read("video_io.py")
        head = vio.index("audio, lufs_target = _master_audio(audio)")
        tail = vio.index('_burst_note = _burst_note_after_master(audio)')
        self.assertLess(head, tail, "复查必须在母带之后，否则量的还是原稿")
        self.assertIn("if audio is not None and master_audio:",
                      vio[max(0, head - 200):head],
                      "复查得挂在 master_audio 为真的分支里：交接尾巴不母带，也不该报")


class Shapes(unittest.TestCase):
    def test_shapes_all_agree_on_the_same_signal(self):
        wave = _single_side()
        got = len(am.noise_bursts(wave, RATE))
        self.assertEqual(got, 1)
        for label, arr in (("C,N", wave), ("B,C,N", wave[None])):
            note = BURST_AFTER({"waveform": arr, "sample_rate": RATE})
            self.assertIn("检出 1 处", note, label)
        if _torch() is not None:
            note = BURST_AFTER({"waveform": _torch().tensor(wave[None]),
                                "sample_rate": RATE})
            self.assertIn("检出 1 处", note, "torch 张量这条腿")

    def test_one_dimensional_input_is_treated_as_single_channel(self):
        note = BURST_AFTER({"waveform": _single_side()[0], "sample_rate": RATE})
        self.assertIn("检出 1 处", note)
        self.assertNotIn("仅左声道", note, "只有一条腿时不能断言'单侧'")

    def test_clean_or_unusable_never_raises(self):
        self.assertIsNone(BURST_AFTER({"waveform": np.zeros((2, RATE * 2)),
                                       "sample_rate": RATE}))
        self.assertIsNone(BURST_AFTER({"waveform": _single_side(), "sample_rate": 0}))
        self.assertIsNone(BURST_AFTER({"waveform": None, "sample_rate": RATE}))
        for bad in (None, {}, "x", 7, [], {"waveform": object(), "sample_rate": RATE},
                    {"waveform": np.full((2, 64), np.nan), "sample_rate": RATE}):
            self.assertTrue(BURST_AFTER(bad) is None, "%r" % (bad,))

    def test_input_is_not_mutated(self):
        wave = _single_side()
        before = wave.copy()
        BURST_AFTER({"waveform": wave, "sample_rate": RATE})
        self.assertTrue(np.array_equal(wave, before), "复查是只读的")


class Attribution(unittest.TestCase):
    def test_single_side_hit_is_named_in_the_note(self):
        wave = _single_side()
        hits = am.noise_bursts(wave, RATE)
        note = am.noise_burst_note(hits, RATE, channels=2)
        self.assertIn("仅左声道", note)
        self.assertIn("先查本包再重渲", note)

    def test_both_sides_stay_unannotated(self):
        base = _base()
        b = _burst()
        i = int(round(1.5 * RATE))
        left = base.copy(); right = base.copy()
        left[i:i + len(b)] += b
        right[i:i + len(b)] += b * 0.9
        hits = am.noise_bursts(np.stack([left, right]), RATE)
        self.assertEqual(len(hits), 1, "同刻双腿应并成一处：%r" % (hits,))
        self.assertNotIn("仅", am.noise_burst_note(hits, RATE, channels=2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
