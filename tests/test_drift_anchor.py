# -*- coding: utf-8 -*-
"""2026-12-21 逐帧取证：亮度稳定的**锚点**不能落在段首那几帧上。

背景（`曹贼的性价比v12`，5 段 1161 帧）：seg_01 开场是一段淡入，前 24 帧的
平滑亮度 0.247、色温偏移 (V-U) +0.016，而**同一段自己的中位**是 0.310 / +0.037。
老锚点取「前 window//2 帧的均值」，正好把这段淡入当成了整条链的基准曝光，于是
后面每一帧都被往下乘：实测 luma 增益 0.797..0.886、暖度增益 0.40..0.75，成片
后半段整体发灰发冷，正是用户报的「后面劣化严重，光线和白平衡都不一样」。
同一段代码在 v9 上无事（v9 段首 0.288 vs 中位 0.286），所以这个坑看起来像随机。

钉住的事：

1. 锚点取**第 1 段平滑曲线的中位数**，段首淡入淡出的帧不参与估计；
2. 开场是淡入时，全片平均增益不再把整条链往下拽（旧口径会，新口径不会）；
3. 开场**不是**淡入时，行为与旧口径一致（别把没病的链子改出新病）；
4. 超出 ±clamp 的帧数要在日志里说出来——日志只给区间时看不出区间是钳出来的；
5. ``strength<=0`` 仍然返回 None（拼接跳过第二遍，不白花一遍解码）；
6. 片头/片尾**从黑场起的淡入淡出**不参与修正（那是作者写的淡变，不是漂移），
   且豁免边界是 49 帧线性渐入，不许在豁免边缘自己造一个台阶。

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    <ComfyUI>/.venv/Scripts/python.exe tests/test_drift_anchor.py
"""
import os
import sys
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for _p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from marquee_director import video_io  # noqa: E402


def _series(levels):
    """[frames, 3] 的每帧均值序列（0--1），色度按暖度偏移摆开。"""
    rows = []
    for luma, warm in levels:
        rows.append([luma, luma - warm / 2.0, luma + warm / 2.0])
    return torch.tensor(rows, dtype=torch.float32)


def _patch_load(monkey_targets, levels_per_part):
    """把 ``load_clip`` 换成"按段返回合成帧"，drift_profile 只吃每帧均值。"""
    def fake_load_clip(path, *a, **kw):
        luma_warm = levels_per_part[monkey_targets["i"]]
        monkey_targets["i"] += 1
        frames = _series(luma_warm)
        # [N, H, W, 3]，H=W=2 让 mean(dim=(1,2)) 正好还原成这一帧的值
        images = frames.view(frames.shape[0], 1, 1, 3)
        return images, None
    video_io.load_clip = fake_load_clip


def _ramp(start, end, n):
    out = []
    for i in range(n):
        t = i / float(max(1, n - 1))
        out.append((start + (end - start) * t, 0.016 + (0.037 - 0.016) * t))
    return out


class DriftAnchorTests(unittest.TestCase):
    def setUp(self):
        self._real_load = video_io.load_clip

    def tearDown(self):
        video_io.load_clip = self._real_load

    def test_fade_in_is_not_the_anchor(self):
        """段首淡入不参与锚点：锚点要回到这段自己的稳态电平。"""
        smooth = _series(_ramp(0.247, 0.310, 24) + [(0.310, 0.037)] * 120)
        target, used, _dropped = video_io._drift_anchor(smooth, 144)
        self.assertAlmostEqual(float(target[0]), 0.310, places=3)
        self.assertAlmostEqual(float(target[0]),
                               float(smooth[:24].mean(dim=0)[0]), delta=0.05,
                               msg="旧口径会把锚点带到淡入电平上")
        self.assertEqual(used + _dropped, 144)

    def test_deep_fade_frames_are_dropped(self):
        """从黑场淡入：淡入帧连中位数估计都不参与。"""
        smooth = _series(_ramp(0.020, 0.310, 40) + [(0.310, 0.037)] * 104)
        target, used, dropped = video_io._drift_anchor(smooth, 144)
        self.assertGreater(dropped, 0, "淡入帧应被排除在锚点估计之外")
        self.assertAlmostEqual(float(target[0]), 0.310, places=3)
        self.assertEqual(used, 144 - dropped)

    def test_flat_opening_keeps_old_level(self):
        """开场即稳态时，新锚点与旧口径（段首均值）给同一个数。"""
        smooth = _series([(0.288, 0.040)] * 200)
        target, _used, dropped = video_io._drift_anchor(smooth, 200)
        self.assertEqual(dropped, 0)
        self.assertAlmostEqual(float(target[0]), 0.288, places=4)
        self.assertAlmostEqual(float(target[0]),
                               float(smooth[:24].mean(dim=0)[0]), places=4)

    def test_whole_film_not_crushed_by_a_fade(self):
        """v12 现场：淡入开场 + 后段漂移，全片平均增益不再往下拽。"""
        parts = [
            _ramp(0.247, 0.310, 24) + [(0.310, 0.037)] * 270,   # seg1 淡入
            [(0.327, 0.029)] * 153,                             # seg2
            [(0.328, 0.042)] * 255,                             # seg3
            [(0.279, 0.034)] * 255,                             # seg4 漂暗
            [(0.287, 0.034)] * 204,                             # seg5
        ]
        state = {"i": 0}
        _patch_load(state, parts)
        gains = video_io.drift_profile(
            [("seg_%02d.mp4" % (i + 1), 0 if i == 0 else 39) for i in range(5)],
            1.0, clamp=0.25)
        self.assertIsNotNone(gains)
        luma = gains[:, 0]
        # 旧口径在这里是 0.797..0.886（整片压到钳位下沿），新口径不该压完整片
        self.assertGreater(float(luma.mean()), 0.95,
                           "锚点被淡入带偏：全片平均增益 %.3f" % float(luma.mean()))
        self.assertLessEqual(float(luma.min()), 1.05)
        self.assertGreaterEqual(float(luma.min()), 0.75)

    def test_clamp_saturation_is_counted(self):
        """漂移需求超过钳位时，日志里要有帧数（只给区间看不出是钳出来的）。"""
        captured = []
        real_log = video_io.log
        video_io.log = lambda fmt, *a: captured.append(fmt % a if a else fmt)
        try:
            parts = [[(0.310, 0.037)] * 294, [(0.620, 0.037)] * 255]
            state = {"i": 0}
            _patch_load(state, parts)
            gains = video_io.drift_profile(
                [("seg_01.mp4", 0), ("seg_02.mp4", 39)], 1.0, clamp=0.25)
        finally:
            video_io.log = real_log
        self.assertAlmostEqual(float(gains[:, 0].min()), 0.75, places=4)
        text = "\n".join(captured)
        self.assertIn("drift stabiliser: gain", text)
        self.assertIn("钳位", text)

    def test_deep_fade_is_exempt_from_correction(self):
        """淡入淡出是作者意图：那几帧的增益必须回到 1.0，且过渡不留台阶。"""
        smooth = _series([(0.030, 0.005)] * 20 + [(0.310, 0.037)] * 200
                         + [(0.040, 0.005)] * 20)
        anchor = torch.tensor([0.310, 0.300, 0.330])
        weight, faded = video_io._fade_weight(smooth, anchor, 49)
        self.assertEqual(faded, 40)
        self.assertAlmostEqual(float(weight[0]), 0.0, places=6)
        self.assertAlmostEqual(float(weight[-1]), 0.0, places=6)
        self.assertAlmostEqual(float(weight[120]), 1.0, places=6)
        # 豁免边界必须是渐入的，否则拼接处自己就造出一个台阶
        self.assertTrue(bool(torch.all(weight[20:69] >= weight[19:68] - 1e-6)))
        self.assertLess(float(weight[21]), 0.15)

    def test_no_fade_leaves_curve_untouched(self):
        """没有淡变时豁免权重必须全 1，别把正常链子改成不修。"""
        smooth = _series([(0.310, 0.037)] * 200)
        anchor = torch.tensor([0.310, 0.300, 0.330])
        weight, faded = video_io._fade_weight(smooth, anchor, 49)
        self.assertEqual(faded, 0)
        self.assertTrue(bool(torch.all(weight == 1.0)))

    def test_only_tail_fade_does_not_touch_head(self):
        smooth = _series([(0.310, 0.037)] * 200 + [(0.040, 0.005)] * 20)
        anchor = torch.tensor([0.310, 0.300, 0.330])
        weight, faded = video_io._fade_weight(smooth, anchor, 49)
        self.assertEqual(faded, 20)
        self.assertTrue(bool(torch.all(weight[:200 - 49] == 1.0)))
        self.assertGreater(float(weight[150]), float(weight[180]))
        self.assertAlmostEqual(float(weight[-1]), 0.0, places=6)

    def test_zero_strength_skips(self):
        self.assertIsNone(video_io.drift_profile([("seg_01.mp4", 0)], 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
