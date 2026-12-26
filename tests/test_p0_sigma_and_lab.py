# -*- coding: utf-8 -*-
"""P0 两项接入的离线回归：低噪补步 sigma + LAB 色度对齐。

验证重点都是「不接 = 逐字节不变」与「接了数值正确」：
  * sigma：extra_steps=0 原样返回；补步后长度 = 原长度 + extra_steps（`end_at_sigma>0`
    还要再接回 0.0 = +extra+1）、单调递减、高噪头部不动、末点仍是 0.0；标称步数挂在
    张量上供诊断；TeaCache 步数守卫按补步后的表推导。
  * lab：RGB↔LAB 往返误差极小；只搬 a*/b* 不动 L*（亮度不变）；首段不校正；
    锚点**累积**（整链收敛到第 1 段）；段内常数偏移（不抹平段内色彩演进）；淡变帧
    豁免；钳位计数；强度 0 返回 None；**loader 必须是 ``load_clip`` 的元组形状**
    （生产入口），裸张量桩会漏掉第一版那个静默不生效的接线故障。
  * 接线：H3Export 的控件顺序只许追加（旧存盘 ``widgets_values`` 按位置对齐），
    包内样例工作流的 positional / named 两份副本必须与控件表一致；``join`` 里
    LAB 偏移排在亮度稳定之后（避免双重校正各算各的）。

跑法（需要 torch，不需要 ComfyUI 运行时/模型）::

    python tests/test_p0_sigma_and_lab.py
"""
import os
import sys
import unittest

import torch

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for _p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from marquee_director import color_align        # noqa: E402
from marquee_director import sigma_refine       # noqa: E402
from marquee_director import teacache           # noqa: E402


class SigmaRefineTests(unittest.TestCase):
    SIGMAS = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]

    def test_passthrough_when_zero(self):
        s = torch.tensor(self.SIGMAS, dtype=torch.float32)
        out = sigma_refine.refine_sigmas(s, extra_steps=0)
        self.assertIs(out, s)

    def test_extra_step_length_and_monotonic(self):
        for spacing in ("cosine", "linear"):
            out = sigma_refine.refine_sigma_values(self.SIGMAS, 1, 0.7,
                                                   0.0, spacing)
            self.assertEqual(len(out), len(self.SIGMAS) + 1)
            # 高噪头部直到 first<=0.7 之前不动（0.8 是最后一个 >0.7 的）
            head = self.SIGMAS[:4]
            self.assertEqual(out[:4], head)
            # 单调不增、以 0.0 收尾
            self.assertTrue(all(a >= b for a, b in zip(out, out[1:])))
            self.assertEqual(out[-1], 0.0)

    def test_no_threshold_hit_returns_same_object(self):
        vals = [1.0, 0.9, 0.8, 0.0]
        out = sigma_refine.refine_sigma_values(vals, 2, 0.7)
        self.assertEqual(out, vals)

    def test_tensor_device_dtype_preserved(self):
        s = torch.tensor(self.SIGMAS, dtype=torch.float64)
        out = sigma_refine.refine_sigmas(s, extra_steps=1)
        self.assertEqual(out.dtype, s.dtype)
        self.assertEqual(out.device, s.device)

    def test_teacache_guard_follows_refined_table(self):
        refined = sigma_refine.refine_sigmas(
            torch.tensor(self.SIGMAS), extra_steps=2, start_at_sigma=0.7)
        # total_steps 由补步后的表长度推导：len - 1 = 8
        steps = teacache._steps_of(refined)
        self.assertEqual(steps, len(refined) - 1)
        self.assertEqual(steps, 8)
        # 守卫由这个步数算出（不因补步把缓存打到定细节的末几步）
        self.assertIsNotNone(teacache.guards_for(steps))

    def test_provenance_marks_nominal_steps(self):
        """补步后的张量必须带着「标称几步 / 插几点」，否则判据会静默改口径。

        ``engine._sampler_risk_note`` 按标称命中「euler + 8 步」那条实测判据；表长
        从 9 变 11 后若还按表长数步数，警告会一声不吭地消失（12-05 记过「写 8 步
        实跑 10 步」的账）。
        """
        s = torch.tensor(self.SIGMAS)          # 7 值 = 6 步
        out = sigma_refine.refine_sigmas(s, extra_steps=2, start_at_sigma=0.7)
        self.assertEqual(int(out.h3_sigma_nominal_steps), 6)
        self.assertEqual(int(out.h3_sigma_extra_steps), 2)
        self.assertEqual(len(out) - 1, 8)      # 实跑 8 步
        # 直通不改表：不挂属性，engine 那边按原口径判
        self.assertIs(getattr(s, "h3_sigma_nominal_steps", None), None)

    def test_end_at_sigma_keeps_the_convergence_point(self):
        """``end_at_sigma>0`` 时补完还要接回 0.0，表长是 +extra+1（口径写进文档）。"""
        out = sigma_refine.refine_sigma_values(
            self.SIGMAS, 2, 0.7, end_at_sigma=0.2, spacing="linear")
        self.assertEqual(len(out), len(self.SIGMAS) + 2 + 1)
        self.assertEqual(out[-1], 0.0)
        self.assertLessEqual(min(out[4:]), 0.2 + 1e-6)

    def test_threshold_above_table_max_respaces_everything(self):
        """阈值 ≥ 表内最大值 = 整条表重排（高噪区一步不剩）。

        本文件只钉数值形状：重排后 ``out[1]`` 不再等于官方表的第 2 点。这种表
        **不该**被 recipe 核对豁免（豁免要求头部保住一半以上），那条判据由
        ``test_v71_seam_release_audio_qc.py`` 的 test_8 钉住 —— 这里不 import
        engine，它要拖起整条 comfy/VAE import 链。
        """
        out = sigma_refine.refine_sigma_values(self.SIGMAS, 2, 9.9, 0.0, "cosine")
        self.assertEqual(len(out), len(self.SIGMAS) + 2)
        self.assertNotEqual(out[1], self.SIGMAS[1])
        self.assertEqual(out[0], self.SIGMAS[0])
        # 正常补步则相反：直到 first<=阈值 之前逐点原样
        good = sigma_refine.refine_sigma_values(self.SIGMAS, 1, 0.7, 0.0, "cosine")
        self.assertEqual(good[:5], self.SIGMAS[:5])


class ExportWiringTests(unittest.TestCase):
    """H3Export 的控件顺序 = 已存工作流 ``widgets_values`` 的对齐顺序。

    ★ 新控件插在中间会让旧存盘从那一格起整体错位（旧 ``build_timeline`` 的 true
      落进 lab_align、后缀掉进 export_segments、后缀整个丢失 = 直接覆盖主成片）。
      12-23 第一版就是这么写的，这条把它钉住。
    """

    WIDGET_ORDER = ["out_codec", "crf", "av1_preset", "h264_gop", "h264_bframes",
                    "stabilize", "build_timeline", "export_segments",
                    "filename_suffix", "lab_align"]
    #: 能落成控件的 io 类型（``chain`` 是 H3_CHAIN 连接口，不占 ``widgets_values`` 一格）。
    _WIDGET_IO = {"COMBO", "INT", "FLOAT", "BOOLEAN", "STRING"}

    @classmethod
    def _widgets(cls):
        from marquee_director import export_nodes
        schema = export_nodes.H3ExportNode.define_schema()
        raw = [i for i in schema.inputs
               if str(getattr(i, "io_type", "") or "").upper() in cls._WIDGET_IO]
        ordered = ([i for i in raw if not getattr(i, "optional", False)]
                   + [i for i in raw if getattr(i, "optional", False)])
        return [i.id for i in ordered]

    def test_widget_order_appends_only(self):
        from marquee_director import export_nodes
        schema = export_nodes.H3ExportNode.define_schema()
        raw = [i for i in schema.inputs
               if str(getattr(i, "io_type", "") or "").upper() in self._WIDGET_IO]
        ordered = ([i for i in raw if not getattr(i, "optional", False)]
                   + [i for i in raw if getattr(i, "optional", False)])
        self.assertEqual(
            [i.id for i in raw], [i.id for i in ordered],
            "H3Export 存在 required widget 排在 optional widget 之后的倒挂")
        widgets = [i.id for i in ordered]
        self.assertEqual(widgets, self.WIDGET_ORDER,
                         "H3Export 控件顺序变了：旧存盘会整体错位")
        self.assertEqual(widgets[-1], "lab_align")

    def test_delivered_workflow_arrays_match_the_schema(self):
        """包内样例工作流的 ``widgets_values`` 长度与顺序必须跟控件表一致。"""
        import json
        path = os.path.join(PKG, "workflows",
                            "h3_director_integrated_fast_quality_optimized_"
                            "v6_dense_only.json")
        if not os.path.isfile(path):
            self.skipTest("样例工作流不在包里")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        widgets = self._widgets()
        found = 0
        for node in data.get("nodes", []):
            if node.get("type") != "H3Export":
                continue
            found += 1
            vals = node.get("widgets_values")
            self.assertIsInstance(vals, list)
            self.assertEqual(len(vals), len(widgets),
                             "%s 的 widgets_values 有 %d 格，控件表是 %d 格"
                             % (node.get("id"), len(vals), len(widgets)))
            named = node.get("widgets_values_named")
            if isinstance(named, dict):
                self.assertEqual(list(named.keys()), widgets,
                                 "%s 的具名副本顺序与控件表不一致" % node.get("id"))
                self.assertEqual([named.get(k) for k in widgets], list(vals))
        if found == 0:
            self.skipTest("样例工作流已精简，不含静音 H3Export 节点")

    def test_join_applies_stabilize_before_lab(self):
        """顺序：先 ``drift_profile`` 定全局，再按**已稳像的帧**估 LAB 偏移。

        反过来（或各算各的）就是用户提的双重校正风险：一个按原帧估、一个按改过的
        帧写。这条靠调用次序断言，不靠人读代码。
        """
        import inspect
        from marquee_director import video_io
        src = inspect.getsource(video_io.join)
        self.assertLess(src.index("drift_profile("),
                        src.index("lab_chroma_profile("),
                        "LAB 偏移没有排在亮度稳定之后")
        self.assertIn("gains=gains", src)
        self.assertTrue(
            "loader=load_clip" in src or "loader=_lab_loader" in src,
            "join() 必须通过 load_clip（或其无音频包装 _lab_loader）加载视频帧",
        )


class LabChromaAlignTests(unittest.TestCase):
    def test_rgb_lab_roundtrip(self):
        rgb = torch.rand(4, 8, 8, 3)
        lab = color_align.rgb_to_lab(rgb)
        back = color_align.lab_to_rgb(lab)
        self.assertLess((rgb - back).abs().max().item(), 2e-3)

    def test_chroma_offset_preserves_luma(self):
        # 中灰附近、远离 sRGB 色域边界，避免转回时钳位被动改变 L*
        rgb = torch.full((6, 6, 3), 0.5) + (torch.rand(6, 6, 3) - 0.5) * 0.1
        lab_before = color_align.rgb_to_lab(rgb)
        out = color_align.apply_chroma_offset(rgb, [2.0, -1.5])
        lab_after = color_align.rgb_to_lab(out)
        self.assertLess((lab_before[..., 0] - lab_after[..., 0]).abs().max().item(), 0.05)
        self.assertGreater((lab_before[..., 1] - lab_after[..., 1]).abs().mean().item(), 1.5)

    def test_large_offset_stays_in_gamut(self):
        rgb = torch.rand(6, 6, 3)
        out = color_align.apply_chroma_offset(rgb, [12.0, -12.0])
        self.assertTrue(bool((out >= 0.0).all() and (out <= 1.0).all()))

    def test_strength_zero_returns_none(self):
        self.assertIsNone(color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 10)], 0.0, loader=lambda p: None))

    def test_profile_shape_and_first_segment_untouched(self):
        # 两段：第一段偏绿，第二段偏品红（色度不同）
        seg1, seg2 = self._two_segments()
        data = {"a.mp4": seg1, "b.mp4": seg2}
        offsets = color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 5)], 0.75,
            loader=lambda p: data[p])
        self.assertIsNotNone(offsets)
        self.assertEqual(offsets.shape, (35, 2))  # 20 + (20-5)
        # 首段零偏移
        self.assertLess(offsets[:20].abs().max().item(), 1e-6)
        # 第二段有非零色度偏移（向上一段锚点对齐）
        self.assertGreater(offsets[20:].abs().max().item(), 0.1)

    def _two_segments(self):
        seg1 = torch.full((20, 4, 4, 3), 0.5)
        seg1[..., 1] = 0.55
        seg2 = torch.full((20, 4, 4, 3), 0.5)
        seg2[..., 0] = 0.55
        return seg1, seg2

    def test_loader_returning_load_clip_tuple_is_aligned(self):
        """★ 生产里 ``loader=load_clip`` 给的是 ``(IMAGE, AUDIO)``。

        12-23 第一版按裸张量写判据，接到真实 ``load_clip`` 上直接返回 None：
        ``lab_align=0.75`` 一帧没校、报告里只剩空串，而离线桩全绿。这条用元组
        形状的 loader 钉住「和生产同一入口形状」。
        """
        seg1, seg2 = self._two_segments()
        audio = torch.zeros((2, 44100))
        data = {"a.mp4": (seg1, audio), "b.mp4": (seg2, audio)}
        offsets = color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 5)], 0.75, loader=lambda p: data[p])
        self.assertIsNotNone(offsets, "load_clip 的元组形状把对齐判成不可用")
        self.assertGreater(offsets[20:].abs().max().item(), 0.1)

    def test_unreadable_clip_is_not_silent(self):
        """读不出帧张量时必须出声（warn），不能静静退回不校正。

        打的是 ``color_align.warn`` 这个**已绑定**的名字，不是 ``core.log.warn`` ——
        模块顶层 import 之后换掉源头不影响它。
        """
        msgs = []
        real = color_align.warn
        color_align.warn = lambda *a, **k: msgs.append(a)
        try:
            color_align.lab_chroma_profile(
                [("a.mp4", 0), ("b.mp4", 0)], 0.75, loader=lambda p: None)
        finally:
            color_align.warn = real
        self.assertTrue(any("lab 色度对齐" in str(m) for m in msgs),
                        "读不出帧却没有任何警告")

    def test_gains_compose_into_the_profile(self):
        """偏移必须按**实际写出去的帧**估计：亮度稳定会顺带搬色度。

        给一段把绿通道压掉的 gain，第二段的 Δa 必须比不开 gain 时明显不同，
        否则说明 ``gains`` 参数只是挂着没用（= 用户担心的双重校正）。
        """
        seg1, seg2 = self._two_segments()
        data = {"a.mp4": seg1, "b.mp4": seg2}
        parts = [("a.mp4", 0), ("b.mp4", 5)]
        plain = color_align.lab_chroma_profile(
            parts, 0.75, loader=lambda p: data[p])
        gains = torch.ones((35, 3))
        gains[:, 1] = 0.75
        with_gains = color_align.lab_chroma_profile(
            parts, 0.75, loader=lambda p: data[p], gains=gains)
        self.assertIsNotNone(plain)
        self.assertIsNotNone(with_gains)
        self.assertGreater(float((with_gains - plain).abs().max()), 0.05,
                           "传了 gains 却完全不改变估计 —— 两个校正各算各的")

    def test_anchor_is_cumulative_across_three_segments(self):
        """锚点累积：第 3 段对齐到第 2 段**校正后**的尾帧，整链收敛到第 1 段。

        每段只吃 strength 比例残差、锚点却按未校正的原始尾帧往下传的话，偏移会
        越往后越小（把偏色继续带进后面的段）—— 与 stabilize「对齐到第 1 段」的
        口径相反。这里三段等距漂移，第 3 段的偏移必须明显大于第 2 段。
        """
        seg1 = torch.full((20, 4, 4, 3), 0.5)
        seg1[..., 1] = 0.55            # 偏绿
        seg2 = torch.full((20, 4, 4, 3), 0.5)
        seg2[..., 2] = 0.55            # 偏蓝
        seg3 = torch.full((20, 4, 4, 3), 0.5)
        seg3[..., 2] = 0.60            # 更偏蓝
        data = {"a.mp4": seg1, "b.mp4": seg2, "c.mp4": seg3}
        offsets = color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 0), ("c.mp4", 0)], 0.75,
            loader=lambda p: data[p])
        self.assertIsNotNone(offsets)
        self.assertEqual(tuple(offsets.shape), (60, 2))
        s2 = float(offsets[20:40].abs().max())
        s3 = float(offsets[40:].abs().max())
        self.assertGreater(s2, 0.1)
        self.assertGreater(s3, s2, "锚点没累积，第 3 段还在向原始第 2 段尾帧对齐")
        # 每段内是常数：段内的色彩演进不该被抹平
        self.assertLess(float(offsets[40:].std(dim=0).max()), 1e-6)

    def test_fade_frames_get_less_correction(self):
        """淡到全黑的帧不该被硬搬色度（残影会被染上颜色）。"""
        seg1 = torch.full((20, 4, 4, 3), 0.5)
        seg1[..., 1] = 0.55
        seg2 = torch.full((20, 4, 4, 3), 0.5)
        seg2[..., 0] = 0.55
        seg2[:4] = 0.002                     # 段首淡入
        data = {"a.mp4": seg1, "b.mp4": seg2}
        offsets = color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 0)], 0.75, loader=lambda p: data[p],
            tail_frames=4)
        self.assertIsNotNone(offsets)
        head = float(offsets[20:24].abs().max())
        body = float(offsets[28:].abs().max())
        self.assertLess(head, body, "淡入帧照抄了整段偏移")

    def test_offset_clamped(self):
        """偏差大到离谱的段必须被钳位，而不是把整段推出可辨识的色阶。"""
        seg1 = torch.full((20, 4, 4, 3), 0.5)
        seg1[..., 1] = 1.0
        seg2 = torch.full((20, 4, 4, 3), 0.5)
        seg2[..., 1] = 0.02
        data = {"a.mp4": seg1, "b.mp4": seg2}
        stats = {}
        offsets = color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 0)], 1.0, loader=lambda p: data[p],
            clamp=3.0, stats=stats)
        self.assertIsNotNone(offsets)
        self.assertLessEqual(float(offsets[20:].abs().max()), 3.0 + 1e-4)
        self.assertGreater(int(stats.get("clamped") or 0), 0)

    def test_identical_segments_need_no_correction(self):
        """两段同色：没有跳变就没有校正，返回 None（不进第三条解码轨）。"""
        seg = torch.full((20, 4, 4, 3), 0.5)
        data = {"a.mp4": seg.clone(), "b.mp4": seg.clone()}
        self.assertIsNone(color_align.lab_chroma_profile(
            [("a.mp4", 0), ("b.mp4", 0)], 0.75, loader=lambda p: data[p]))

    def test_report(self):
        self.assertEqual(color_align.lab_align_report(None), "")
        off = torch.zeros((5, 2))
        off[2, 0] = 2.0
        self.assertIn("lab 色度对齐", color_align.lab_align_report(off))


if __name__ == "__main__":
    unittest.main(verbosity=2)
