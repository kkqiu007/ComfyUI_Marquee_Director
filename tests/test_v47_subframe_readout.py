# -*- coding: utf-8 -*-
"""v47 回归：把「清晰度忽高忽低」里属于**解码器**的那一份拆出来（2026-12-10）。

来历：用户报成片「像蒙了一层毛玻璃、不够通透」。逐帧量下来不是采样问题 —— 同一份
latent 换一份视频 VAE 权重，那层毛玻璃就没了；而**同一份权重**解出来的画面，每 17 帧
里有 4 帧（子帧 3）比其余 13 帧锐。17 = ``tokens_chunk_size(5) × vae_ratio_t(4) −
frame_pre_padding(3)``，写出的第 n 帧对应子帧 ``((n % 17) + 3) % 4``。

以前这件事完全没有人报：``lighting_stability_note`` 只有一句「这是采样/条件侧的问题，
优先加步数」，对子帧读出不对称**一点用都没有** —— 加多少步都改不动它。于是用户会
照着建议白烧一遍显卡。

这里钉住六件事：

1. 有 17 帧结构就报，并且报的是**同一个子帧**、**同一个周期**、**百分比**。
2. 没结构不报：独立噪声、纯色静止帧都不许响。
3. **周期太少不报** —— 这条是被真实数据逼出来的：seg_02 只有 192 帧、段首 39 帧是
   交接回放窗被剔掉，净剩 10 个周期。第一版门槛写死 ``cycles >= 12``，正好把一段
   **真有**毛玻璃的片子挡在外面。漏报比误报贵得多，所以门槛改成「周期够多 + 占比够高
   + 赢数比随机多 6 次以上」。
4. 两道统计门槛**各自**都能单独挡住（占比过 / 赢数过），不许只留一条。
5. 只加不改：把五个新键从 metrics 里删掉，note 必须与带着键的**逐字节相同**。
6. 测量函数不许碰像素；不给 ``lighting_stability`` 引入新的模块级名字（AST 离线抽取
   一旦缺名字就会在运行时 NameError，这一整套测试就是靠它跑的）。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v47_subframe_readout.py
"""
import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
COMFY_ROOT = ROOT.parents[1]
for _path in (str(ROOT), str(ROOT.parent), str(COMFY_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

DEFS = ("_percentile", "_gain_fit", "_is_gain_step", "_block_corr", "lighting_stability",
        "lighting_stability_note", "lighting_replay_note")
CONSTS = ("LIGHTING_WINDOW_SECONDS", "LIGHTING_DRIFT_LUMA", "LIGHTING_DRIFT_TINT",
          "LIGHTING_SHARP_SPREAD", "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
          "LIGHTING_CUT_DELTA", "LIGHTING_CUT_MEANABS", "LIGHTING_REPLAY_D2",
          "LIGHTING_REPLAY_RATIO", "LIGHTING_REPLAY_BODY_FLOOR",
          "LIGHTING_GAIN_MIN", "LIGHTING_GAIN_IQR_MAX", "LIGHTING_GAIN_CORR_MIN",
          "LIGHTING_GAIN_GRID", "FPS")

SUBFRAME_KEYS = ("subframe_period", "subframe_cycles", "subframe_sharp_class",
                 "subframe_sharp_share", "subframe_sharp_ratio", "subframe_singleton")
CLAUSE = "每 17 帧一个周期"


def _engine_namespace():
    """按 AST 抽引擎里这几个定义，不给整条 import 链打桩（与 v27 / v38 同一手法）。"""
    import math
    import torch
    from marquee_director.core.grid import FPS as grid_fps
    ns = {name: None for name in CONSTS}
    ns.update({"math": math, "torch": torch, "FPS": grid_fps})
    tree = ast.parse((SOURCE / "engine.py").read_text(encoding="utf-8"),
                     filename=str(SOURCE / "engine.py"))
    picked = [node for node in tree.body
              if (isinstance(node, ast.FunctionDef) and node.name in DEFS)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in ns for t in node.targets))]
    missing = set(DEFS) - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("engine.py 里抽不到：%s" % sorted(missing))
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), str(SOURCE / "engine.py"), "exec"), ns)
    return ns


def subframe_class(n):
    """写出的第 n 帧对应哪个子帧 —— 与 engine.py 里那个式子同一个口径。"""
    return ((n % 17) + 3) % 4


class SubframeReadoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.ns = _engine_namespace()

    def _texture(self, size=32, seed=7):
        """一张固定的随机纹理 + 它的 3×3 均值模糊版（两者均值相同，只有锐度不同）。"""
        import torch
        g = torch.Generator().manual_seed(seed)
        sharp = torch.rand(size, size, 3, generator=g)
        blurred = torch.nn.functional.avg_pool2d(
            sharp.permute(2, 0, 1).unsqueeze(0), 3, stride=1, padding=1)[0].permute(1, 2, 0)
        return sharp, blurred

    def _structured(self, count, size=32, seed=7):
        """子帧 3 用清晰版、其余三个子帧用模糊版的 17 帧周期夹具。"""
        import torch
        sharp, blurred = self._texture(size, seed)
        frames = []
        for n in range(count):
            frames.append(sharp.clone() if subframe_class(n) == 3 else blurred.clone())
        return torch.stack(frames)

    # ── 1. 有结构就报 ────────────────────────────────────────────────
    def test_structured_clip_reports_the_same_subframe_every_cycle(self):
        images = self._structured(204)
        m = self.ns["lighting_stability"](images, fps=24)
        self.assertEqual(m["subframe_period"], 17)
        self.assertGreaterEqual(m["subframe_cycles"], 12)
        self.assertEqual(m["subframe_sharp_class"], 3,
                         "夹具里被弄锐的就是子帧 3，报成别的说明映射式错了：%r" % m)
        self.assertEqual(m["subframe_sharp_share"], 1.0)
        self.assertGreater(m["subframe_sharp_ratio"], 1.5)
        note = self.ns["lighting_stability_note"](m) or ""
        self.assertIn(CLAUSE, note)
        self.assertIn("视频 VAE 解码器", note)
        self.assertIn("第 3 个子帧最锐", note)
        # 夹具把周期首帧（单帧 token）也弄锐了，所以单帧读数必须跟着报上去。
        self.assertGreater(m["subframe_singleton"], 1.2,
                           "单帧 token 的增益没量出来，读数和组末帧分不开：%r" % m)
        # 归因只能到「与 token 网格同相位」，不许再写死成换权重能治 —— 跨段不重现。
        self.assertNotIn("只有换一份视频 VAE 权重才会消失", note)

    # ── 2. 没结构不报 ────────────────────────────────────────────────
    def test_independent_noise_never_reports_a_period(self):
        import torch
        g = torch.Generator().manual_seed(0)
        m = self.ns["lighting_stability"](
            torch.rand(240, 24, 24, 3, generator=g), fps=24)
        self.assertGreaterEqual(m["subframe_cycles"], 8, "夹具太短，测不出误报")
        self.assertNotIn(CLAUSE, self.ns["lighting_stability_note"](m) or "")

    def test_flat_clip_has_no_cycles_at_all(self):
        import torch
        images = torch.full((204, 24, 24, 3), 0.5)
        m = self.ns["lighting_stability"](images, fps=24)
        self.assertEqual(m["subframe_cycles"], 0, "纯色帧没有可比的清晰度：该弃权")
        self.assertIsNone(m["subframe_sharp_class"])
        self.assertIsNone(self.ns["lighting_stability_note"](m))

    # ── 3. 周期太少不报，且回放窗扣掉之后仍然要报 ─────────────────────
    def test_seven_cycles_is_not_enough(self):
        m = self.ns["lighting_stability"](self._structured(119), fps=24)
        self.assertLess(m["subframe_cycles"], 8)
        self.assertNotIn(CLAUSE, self.ns["lighting_stability_note"](m) or "")

    def test_replay_window_does_not_silence_a_real_fault(self):
        """★ seg_02 的形状：段首 39 帧是交接回放窗，被剔掉之后净剩 10 个周期。

        第一版门槛 ``cycles >= 12`` 在这里正好闭嘴 —— 一段真有毛玻璃的片子被判成
        没问题。门槛改成「赢数比随机多 6 次以上」之后，10/10 必须照报。
        """
        m = self.ns["lighting_stability"](self._structured(204), fps=24,
                                          replay_frames=39)
        self.assertEqual(m["replay_frames"], 39)
        self.assertGreaterEqual(m["subframe_cycles"], 8)
        self.assertLess(m["subframe_cycles"], 12,
                        "夹具没复现 seg_02 的周期数，这条测试就白写了：%r" % m)
        note = self.ns["lighting_stability_note"](m) or ""
        self.assertIn(CLAUSE, note)

    # ── 4. 两道统计门槛各自都能单独挡住 ───────────────────────────────
    def _note_for(self, cycles, share, ratio=1.30):
        base = {"luma_drift": 0.0, "luma_drift_shot": (0, 10), "tint_drift": 0.0,
                "tint_drift_shot": (0, 10), "tint_range": [1.0, 1.1],
                "sharpness_spread": 1.0, "sharpness_p05": 1.0, "sharpness_p95": 1.0,
                "sharpness_shot": (0, 10), "shots": 1, "hard_cuts": [],
                "flicker_abs_d2_mean": 0.1, "flicker_abs_d2_p95": 0.2,
                "flicker_share_ge_limit": 0.0,
                "subframe_period": 17, "subframe_cycles": cycles,
                "subframe_sharp_class": 3, "subframe_sharp_share": share,
                "subframe_sharp_ratio": ratio}
        return self.ns["lighting_stability_note"](base) or ""

    def test_share_alone_does_not_let_a_weak_margin_through(self):
        """10 个周期赢 6 个：占比 0.60 过线，但比随机只多 1.5 次，不算结构。"""
        note = self._note_for(10, 0.60)
        self.assertNotIn(CLAUSE, note)

    def test_margin_alone_does_not_let_a_low_share_through(self):
        """40 个周期赢 22 个：比随机多 12 次，但占比只有 0.55 —— 那是内容在换。"""
        note = self._note_for(40, 0.55)
        self.assertNotIn(CLAUSE, note)

    def test_both_together_fire(self):
        self.assertIn(CLAUSE, self._note_for(10, 1.0))
        self.assertIn(CLAUSE, self._note_for(20, 0.60))

    def test_a_ratio_below_three_percent_never_fires(self):
        self.assertNotIn(CLAUSE, self._note_for(20, 1.0, ratio=1.02))

    # ── 5. 只加不改 ──────────────────────────────────────────────────
    def test_dropping_the_new_keys_gives_a_byte_identical_note(self):
        """新键只加不改：删掉它们，note 必须与带着键的逐字节相同。"""
        import torch
        g = torch.Generator().manual_seed(3)
        m = self.ns["lighting_stability"](
            torch.rand(240, 24, 24, 3, generator=g), fps=24)
        with_keys = self.ns["lighting_stability_note"](m)
        stripped = {k: v for k, v in m.items() if k not in SUBFRAME_KEYS}
        self.assertEqual(with_keys, self.ns["lighting_stability_note"](stripped))

    def test_old_metrics_dict_still_works(self):
        old = {"luma_drift": 0.0, "luma_drift_shot": (0, 10), "tint_drift": 0.0,
               "tint_drift_shot": (0, 10), "tint_range": [1.0, 1.1],
               "sharpness_spread": 1.0, "sharpness_p05": 1.0, "sharpness_p95": 1.0,
               "sharpness_shot": (0, 10), "shots": 1, "hard_cuts": [],
               "flicker_abs_d2_mean": 2.5, "flicker_abs_d2_p95": 6.0,
               "flicker_share_ge_limit": 0.5}
        note = self.ns["lighting_stability_note"](old)
        self.assertIsNotNone(note)
        self.assertNotIn(CLAUSE, note)
        self.assertTrue(note.endswith("代价是显存与时间）。"),
                        "老字典的告警尾巴被改掉了：%s" % note)

    # ── 6. 只测量、不碰像素、不引新的模块级名字 ────────────────────────
    def test_measurement_does_not_touch_pixels(self):
        import torch
        images = self._structured(204)
        before = images.clone()
        self.ns["lighting_stability"](images, fps=24)
        self.assertTrue(torch.equal(before, images), "指标函数不许动像素")

    def test_no_new_module_level_names_are_needed(self):
        """``_engine_namespace`` 只抽 DEFS/CONSTS；多引一个模块级名字就会 NameError。"""
        import torch
        images = self._structured(204)
        self.ns["lighting_stability"](images, fps=24)
        self.ns["lighting_stability_note"](self.ns["lighting_stability"](images, fps=24))


if __name__ == "__main__":
    unittest.main(verbosity=2)
