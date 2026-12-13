# -*- coding: utf-8 -*-
"""修脸质检（face_qc.judge / format_report）的判决与措辞回归。

为什么单独有这一份（2026-12-05，第 7 轮全包自查）：三条都是**报告说谎**那一类，
而不是判错方向那一类 —— 现场看不出来，只有回头对数字才发现"通过"两个字底下
什么都没有：

1. **稳定性把不相邻的帧当相邻**。``judge`` 里识别失败的帧是 ``continue`` 跳过的，
   旧写法对过滤后的列表取 ``i`` 与 ``i+1`` —— 采样点之间隔了 5 帧的两张脸也会被
   当成"相邻帧"，那个数算的是跨镜头漂移，而门槛 ``STABILITY_FLOOR=0.55`` 说的是
   逐帧沸腾。名字与算法不是同一件事：侧脸多几帧就误喊沸腾，真抖的链反而能被摊开
   的采样点平均掉。现在只取采样序列里**真的相邻**的帧对，凑不出相邻对就**不判**。
2. **没跑过的判据印成满分**。``format_report`` 以前写 ``result.get("detail_ratio", 1.0)``
   —— 而"一张脸都没检到""只剩一帧可比对"这两条返回路径里根本没有这个键，于是报告
   念出"像素判据：通过，细节 100%"。现在这三态分开：量到了给数，没量到说"未测"，
   一条判据都没跑直接说"没跑"。
3. **身份门槛的注释与数值互相矛盾**（``IDENTITY_FLOOR = 0.72`` 旁边写着"0.30 是业界
   公认的通过线，所以默认很宽松"）。这里量的是**修后 vs 修前**同一帧同一张脸，业界
   那条线说的是"与参考图是不是同一个人"，两者不可比 —— 注释已更正，数值没动（没有
   实测依据不动门槛）。

跑法（离线，不需要 insightface / GPU）::

    python tests/test_face_qc_verdicts.py
"""

import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import face_qc as F   # noqa: E402

SIZE = 32
ANGLE_STEP = 0.05        # 相邻采样帧之间的角度差（稳定 = 接近 1）
SIDE_SHIFT = 0.6         # 修后相对修前的角度偏移：cos=0.825，过 0.72 的身份线


def _stack(n, side, seed=3):
    """(n,32,32,3) 的 0..1 帧。像素 (0,0,0)=帧号、(0,0,1)=修前/修后标记。

    ``_crop_face_box`` 被打桩成"不裁"，所以 ``_embed`` 能直接从这两个像素把
    "这是第几帧、是修前还是修后"读出来 —— 判据的输入不需要真检测器就能控制。
    """
    rng = np.random.RandomState(seed)
    arr = rng.rand(n, SIZE, SIZE, 3).astype("float32")
    for i in range(n):
        arr[i, 0, 0, 0] = i / 255.0
        arr[i, 0, 0, 1] = 1.0 if side == "after" else 0.0
    return torch.from_numpy(arr)


def _emb_for(tag, after):
    """把 (帧号, 是否修后) 变成单位向量：可控、可复算的余弦。"""
    angle = tag * ANGLE_STEP + (SIDE_SHIFT if after else 0.0)
    return np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)


class _FakeFaceQc(unittest.TestCase):
    """公共桩：ArcFace 与裁剪都换成脚本化的假实现。"""

    def setUp(self):
        self.saved = (F.load_arcface, F._embed, F._crop_face_box)
        F._crop_face_box = lambda frame, box, pad=0.45: np.asarray(frame)
        self.allowed = None                        # 哪些帧号"检得到脸"

        def fake_embed(app, crop):
            # ``judge`` 喂进来的是 ``_to_uint8`` 之后的 uint8，所以 (0,0,0) 直接就是
            # 帧号、(0,0,1) 是 0/255 —— 再乘 255 会把帧号放大成 255 的倍数。
            arr = np.asarray(crop)
            tag = int(arr[0, 0, 0])
            after = float(arr[0, 0, 1]) > 127.0
            if self.allowed is not None and tag not in self.allowed:
                return None, None
            return _emb_for(tag, after), None

        F._embed = fake_embed
        F.load_arcface = lambda model: object()

    def tearDown(self):
        F.load_arcface, F._embed, F._crop_face_box = self.saved

    def judge(self, n, allowed=None, **kw):
        self.allowed = allowed
        args = dict(model="fake", **kw)
        return F.judge(_stack(n, "before"), _stack(n, "after"),
                       [(2, 2, 28, 28)] * n, **args)


class StabilityAdjacency(_FakeFaceQc):
    def test_adjacent_frames_give_a_stability_number(self):
        r = self.judge(10)
        self.assertTrue(r["ok"], r["reason"])
        self.assertIn("stability", r)
        self.assertAlmostEqual(r["stability"], np.cos(ANGLE_STEP), places=4)
        self.assertGreaterEqual(r["stability_pairs"], 2)

    def test_non_adjacent_survivors_are_not_called_stability(self):
        """★ 只有相隔好几帧的样本可比时，这一项**不判**，而不是拿跨镜头漂移顶数。"""
        r = self.judge(12, allowed={0, 3, 6, 9})
        self.assertNotIn("stability", r,
                         "不相邻的帧对又被当成「相邻帧余弦」了（第 7 轮修的那条）")
        self.assertTrue(r.get("stability_note"),
                        "没测成要说出来，不能和「稳定通过」共用一个措辞")
        self.assertTrue(r["ok"], "没测成不是失败：不该因为缺相邻对就打回修脸")
        self.assertIn("identity", r, "身份判据与相邻性无关，照常要跑")

    def test_stability_failure_names_the_pairs_it_used(self):
        """真沸腾（相邻两帧角度差很大）仍然要拦住，并把用了几对帧写清楚。"""
        global ANGLE_STEP
        saved = ANGLE_STEP
        ANGLE_STEP = 1.2                      # cos(1.2)=0.36 < 0.55
        try:
            r = self.judge(8)
        finally:
            ANGLE_STEP = saved
        self.assertFalse(r["ok"])
        self.assertIn("沸腾", r["reason"])
        self.assertIn("对真相邻帧", r["reason"])

    def test_identity_drop_is_still_a_failure(self):
        """身份那条线与相邻性无关：修后偏得离谱 = 修成了另一个人。"""
        global SIDE_SHIFT
        saved = SIDE_SHIFT
        SIDE_SHIFT = 1.3                      # cos(1.3)=0.27 < 0.72
        try:
            r = self.judge(8)
        finally:
            SIDE_SHIFT = saved
        self.assertFalse(r["ok"])
        self.assertIn("身份漂移", r["reason"])


class ReportWording(_FakeFaceQc):
    def test_measured_run_prints_real_numbers(self):
        r = self.judge(10)
        text = F.format_report(r)
        self.assertIn("通过", text)
        self.assertIn("身份", text)
        self.assertIn("细节", text)
        self.assertIn("稳定", text)

    def test_unmeasured_detail_is_not_one_hundred_percent(self):
        """★ 没跑判据的那两条返回路径，报告不能念成"细节 100%"。"""
        for result, why in (
            ({"ok": True, "reason": "", "degraded": True, "unjudged": True,
              "sampled": 0}, "一张脸都没检到"),
            ({"ok": True, "reason": "", "degraded": True, "unjudged": True,
              "sampled": 1}, "只剩一帧"),
        ):
            text = F.format_report(result)
            self.assertNotIn("细节 100%", text, why + "：" + text)
            self.assertIn("没跑", text, why + "：" + text)

    def test_missing_stability_says_untested(self):
        text = F.format_report({"ok": True, "degraded": False, "identity": 0.9,
                                "detail_ratio": 0.97,
                                "stability_note": "相邻对不足"})
        self.assertIn("稳定未测", text)
        self.assertIn("相邻对不足", text)

    def test_degraded_single_frame_run_via_judge(self):
        """走真 ``judge`` 的未跑路径：没有检测框 → 一条判据都没跑。"""
        F.load_arcface = lambda model: object()
        before = _stack(6, "before")
        r = F.judge(before, _stack(6, "after"), [], model="fake")
        self.assertTrue(r.get("unjudged"), r)
        self.assertIn("没跑", F.format_report(r))


if __name__ == "__main__":
    unittest.main(verbosity=2)
