# -*- coding: utf-8 -*-
"""v64 回归：**token 读数越界时不许装成测过**（2026-12-13）。

起因是 ``comfyui_perf.log`` 里 01:19 起六段每一段都自相矛盾：

    成本 一采：本段视频 token 1477280，跨过实测换页门槛（54000 起）……至少 78 分钟
    步时 一采：10 次去噪调用，最快 56.8 秒、中位 57.2 秒……视频 token 1477280，
              档位 paged（该档实测段平均 468 秒/步）

同一行里 57 秒/步，预测却是 468 秒/步。锚点表上界是 12-11 实测过的 **54 549**
（345 帧 / 1056×608），而本批报出来的读数是它的 **27 倍**。

为什么这个读数一定是错的而不是机器变快了：本包自己写盘的 tail latent 是
``[1, 24, 12, 28, 50]``（800×448 走 16× 下采样 → 每 latent 帧 14×25 = 350 token），
294 帧一段最多 74×350 ≈ **2.6 万** token —— 按 :data:`costmodel.LINEAR_VIDEO_TOKENS`
（47 000）这是**线性档**，压根不该出声。1.48M 那个数只能是 :func:`stepclock._latent_of`
摸到了别的东西。而换页墙是二次方的显存墙（1.25 倍 token 贵 7--10 倍），不存在
"越界 27 倍还快 8 倍"这种事。

所以本模块不许自己拿这种数去判档、预测分钟、触发慢步告警 —— 三件全是撒谎。
:func:`costmodel.scale_doubtful` 是唯一口径，`advice` 与 `note` 都走它，
不写第二份判据（v27 / v35 / v47 / v51 的共同形状）。

跑法（离线，不需要显卡）::

    python tests/test_v64_cost_scale.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import costmodel as C        # noqa: E402  纯 stdlib
from marquee_director import stepclock as S        # noqa: E402

#: 2026-12-13 这批六段日志里真实出现过的读数。
BATCH = (967840, 1222560, 1477280)
#: 本画幅（800×448 → latent 28×50）294 帧一段的真实视频 token。
TRUE_294 = C.video_tokens((1, 24, 74, 28, 50))


class CostScale(unittest.TestCase):
    def test_1_true_latent_is_linear_not_paged(self):
        """写盘的那个 latent 形状落在**线性档**，所以"paged"必然是读数错。"""
        self.assertEqual(TRUE_294, 74 * 14 * 25)
        self.assertLessEqual(TRUE_294, C.LINEAR_VIDEO_TOKENS)
        self.assertEqual(C.regime(TRUE_294), "linear")

    def test_2_batch_readings_are_out_of_calibrated_range(self):
        for n in BATCH:
            self.assertTrue(C.scale_doubtful(n), "%d 应当被判成口径存疑" % n)
            self.assertGreater(n, C.MEASURED_TOKEN_CEILING * C.SCALE_DOUBTFUL_MULT)

    def test_3_boundary_is_the_multiplier_not_a_round_number(self):
        edge = C.MEASURED_TOKEN_CEILING * C.SCALE_DOUBTFUL_MULT
        self.assertFalse(C.scale_doubtful(edge))
        self.assertTrue(C.scale_doubtful(edge + 1))
        self.assertFalse(C.scale_doubtful(0))
        self.assertFalse(C.scale_doubtful(None))

    def test_4_advice_refuses_to_predict_minutes_on_a_bad_reading(self):
        for n in BATCH:
            line = C.advice(n, 10)
            self.assertIn("不采信", line)
            self.assertNotIn("至少", line)
            self.assertNotIn("468", line)

    def test_5_advice_still_works_inside_the_calibrated_range(self):
        """越界分支不许顺手把原来那三条也吃掉。"""
        self.assertIn("线性", C.advice(C.video_tokens((1, 24, 49, 38, 66)), 20))
        self.assertIn("弯折", C.advice(50_000, 20))
        paged = C.advice(C.MEASURED_TOKEN_CEILING, 20)
        self.assertIn("换页门槛", paged)
        self.assertIn("至少", paged)

    def test_6_note_does_not_quote_a_step_table_it_cannot_use(self):
        st = S.StepClockState("一采", 10)
        st.secs = [57.0, 58.0, 98.0]
        st.tokens = BATCH[-1]
        line = S.note(st)
        self.assertIn("不采信", line)
        self.assertIn("中位 58.0 秒", line)
        self.assertNotIn("468 秒/步", line)
        self.assertNotIn("档位 paged", line)

    def test_7_note_unchanged_inside_range(self):
        st = S.StepClockState("一采", 10)
        st.secs = [57.0, 58.0, 98.0]
        st.tokens = TRUE_294
        line = S.note(st)
        self.assertIn("档位 linear", line)
        self.assertIn("39 秒/步", line)

    def test_8_observe_skips_slow_step_alarm_on_a_bad_reading(self):
        """468×2=936 秒的门槛配 57 秒的实测 —— 这条告警在越界读数下永远不会响。"""
        seen = []
        st = S.StepClockState("一采", 10)
        st.total = 10
        st.secs = [57.0, 900.0]
        st.tokens = BATCH[-1]
        st.advised = False
        S.observe(st, (FakeLatent((1, 24, 74, 28, 50)),), seen.append)
        self.assertFalse(any("贵" in x for x in seen), seen)

    def test_9_debug_flag_reports_the_shape_it_sniffed(self):
        old = os.environ.get("MARQUEE_COST_DEBUG")
        os.environ["MARQUEE_COST_DEBUG"] = "1"
        try:
            seen = []
            st = S.StepClockState("一采", 10)
            S.observe(st, {"input": FakeLatent((1, 24, 74, 28, 50))}, seen.append)
            self.assertTrue(any("shape=(1, 24, 74, 28, 50)" in x for x in seen), seen)
            self.assertEqual(st.tokens, TRUE_294)
            S.observe(st, {"input": FakeLatent((1, 24, 74, 28, 50))}, seen.append)
            self.assertEqual(sum(1 for x in seen if "shape=" in x), 1)
        finally:
            if old is None:
                os.environ.pop("MARQUEE_COST_DEBUG", None)
            else:
                os.environ["MARQUEE_COST_DEBUG"] = old


class FakeLatent(object):
    def __init__(self, shape):
        self.shape = shape
        self.dtype = "torch.float16"


if __name__ == "__main__":
    unittest.main(verbosity=2)
