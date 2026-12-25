# -*- coding: utf-8 -*-
"""2026-12-25 回归：成片清晰度与肤色通透度修复。

覆盖四件事：
1. ``drift_profile`` 首段零破坏 & 段内硬切保真（远离接缝处增益恒为 1.0）；
2. ``drift_profile`` 肤色/色偏保护（单通道相对亮度增益偏离 <= chroma_cap）；
3. ``_rgb_luma`` 真亮度判据（高亮纯绿/纯蓝不被误判为黑场淡入）；
4. SVT-AV1 默认 ``AV1_SVT_PARAMS`` 保持 10-bit + BT.709/MPEG 且锐度不低于旧默认；
5. 工作流 ``N700 [H3Director]`` 的 ``stabilize`` 为 0.35。
"""

import json
import os
import sys
import tempfile
import unittest

import av
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for _p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from marquee_director import video_io  # noqa: E402


def _lap_var(u8):
    g = 0.299 * u8[..., 0] + 0.587 * u8[..., 1] + 0.114 * u8[..., 2]
    lap = (-4 * g[:, 1:-1, 1:-1] + g[:, :-2, 1:-1] + g[:, 2:, 1:-1]
           + g[:, 1:-1, :-2] + g[:, 1:-1, 2:])
    return float(lap.var(axis=(1, 2)).mean())


def _decode_rgb(path):
    frames = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            frames.append(f.to_ndarray(format="rgb24"))
    return np.stack(frames, 0)


class QualityFidelityTests(unittest.TestCase):
    def setUp(self):
        self._real_load = video_io.load_clip

    def tearDown(self):
        video_io.load_clip = self._real_load

    def test_seg1_hard_cut_preserved_at_unity(self):
        """首段含「暗远景 + 亮人物特写」硬切时，远离接缝处增益必须恒为 1.0。"""
        seg1 = torch.cat([
            torch.tensor([0.22, 0.20, 0.18]).repeat(100, 1),  # 暗远景
            torch.tensor([0.48, 0.44, 0.40]).repeat(100, 1),  # 亮人物特写
        ], dim=0).view(200, 1, 1, 3)
        seg2 = torch.tensor([0.30, 0.28, 0.26]).repeat(160, 1).view(160, 1, 1, 3)
        clips = [seg1, seg2]
        state = {"i": 0}

        def fake_load(path, *a, **kw):
            out = clips[state["i"]]
            state["i"] += 1
            return out, None

        video_io.load_clip = fake_load
        gains = video_io.drift_profile([("seg_01.mp4", 0), ("seg_02.mp4", 0)], 1.0)
        self.assertIsNotNone(gains)
        # 首段远离接缝处（前 150 帧）应保持 1.0，不得把亮特写压暗
        inner = gains[:150]
        self.assertTrue(bool(torch.allclose(inner, torch.ones_like(inner), atol=1e-5)),
                        "首段内部增益被改写: min=%.4f max=%.4f"
                        % (float(inner.min()), float(inner.max())))

    def test_single_segment_returns_unity(self):
        seg1 = torch.cat([
            torch.tensor([0.20, 0.20, 0.20]).repeat(60, 1),
            torch.tensor([0.60, 0.55, 0.50]).repeat(60, 1),
        ], dim=0).view(120, 1, 1, 3)
        video_io.load_clip = lambda *a, **kw: (seg1, None)
        gains = video_io.drift_profile([("seg_01.mp4", 0)], 1.0)
        self.assertIsNotNone(gains)
        self.assertTrue(bool(torch.allclose(gains, torch.ones_like(gains), atol=1e-6)))

    def test_chroma_ratio_clamped_for_skin_tone(self):
        """第 2 段带明显蓝色漂移时，单通道相对亮度增益偏离应受 chroma_cap(<=6%) 限制。"""
        seg1 = torch.tensor([0.35, 0.35, 0.35]).repeat(120, 1).view(120, 1, 1, 3)
        seg2 = torch.tensor([0.28, 0.35, 0.52]).repeat(120, 1).view(120, 1, 1, 3)
        clips = [seg1, seg2]
        state = {"i": 0}

        def fake_load(path, *a, **kw):
            out = clips[state["i"]]
            state["i"] += 1
            return out, None

        video_io.load_clip = fake_load
        gains = video_io.drift_profile([("seg_01.mp4", 0), ("seg_02.mp4", 0)],
                                       1.0, clamp=0.25)
        seg2_g = gains[-1]
        # 比较基准是「理想纯亮度增益」luma_g = target_luma / seg2_luma（或通道间比值范围 0.94..1.06）
        target_luma = float(video_io._rgb_luma(seg1[0, 0, 0]))
        seg2_luma = float(video_io._rgb_luma(seg2[0, 0, 0]))
        ideal_luma_g = target_luma / max(seg2_luma, 1e-6)
        ratio = seg2_g / max(ideal_luma_g, 1e-6)
        self.assertLessEqual(float((ratio - 1.0).abs().max()), 0.0601,
                             "通道相对色偏未受限: ratio=%s" % ratio.tolist())
        self.assertLessEqual(float(seg2_g.max() / seg2_g.min().clamp_min(1e-6)),
                             1.06 / 0.94 + 1e-3)

    def test_rgb_luma_handles_green_and_blue_highlights(self):
        """纯绿/纯蓝高亮帧不应被误判为黑场淡入。"""
        green = torch.tensor([[0.0, 0.8, 0.0]] * 120, dtype=torch.float32)
        anchor = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)
        self.assertGreater(float(video_io._rgb_luma(green[0])), 0.5)
        weight, faded = video_io._fade_weight(green, anchor, 25)
        self.assertEqual(faded, 0)
        self.assertTrue(bool(torch.all(weight == 1.0)))

        # 前 30 帧高亮纯绿 + 后 90 帧灰白：高亮纯绿不能被当作暗场排除
        mix = torch.cat([green[:30], anchor.repeat(90, 1)], dim=0)
        _target, used, dropped = video_io._drift_anchor(mix, 120)
        self.assertEqual(dropped, 0)
        self.assertEqual(used, 120)

    def test_svtav1_sharpness_params_preserve_detail(self):
        """SVT-AV1 默认参数保持 yuv420p10le + BT.709/MPEG 且锐度不低于空参数默认。"""
        self.assertIn("tune=0", video_io.AV1_SVT_PARAMS)
        self.assertIn("enable-variance-boost=1", video_io.AV1_SVT_PARAMS)
        self.assertIn("sharpness=2", video_io.AV1_SVT_PARAMS)

        # 构造带高频棋盘/阶跃纹理的合成帧
        yy, xx = torch.meshgrid(torch.arange(128), torch.arange(192), indexing="ij")
        base = 0.25 + 0.25 * ((xx // 2 + yy // 2) % 2).float()
        fine = 0.08 * ((xx + yy) % 2).float()
        img = torch.stack([base + fine, base, (base - fine * 0.5).clamp(0, 1)], dim=-1)
        frames = (img.unsqueeze(0).repeat(24, 1, 1, 1) * 0.95).clamp(0, 1)

        with tempfile.TemporaryDirectory(prefix="marquee_v81_") as tmp:
            old_p = os.path.join(tmp, "old.mp4")
            new_p = os.path.join(tmp, "new.mp4")
            saved = video_io.AV1_SVT_PARAMS
            try:
                video_io.AV1_SVT_PARAMS = ""
                video_io._encode_av1(old_p, frames, None, crf=10, gop=24, preset=6)
                video_io.AV1_SVT_PARAMS = saved
                video_io._encode_av1(new_p, frames, None, crf=10, gop=24, preset=6)
            finally:
                video_io.AV1_SVT_PARAMS = saved

            with av.open(new_p) as c:
                ctx = c.streams.video[0].codec_context
                self.assertEqual(ctx.pix_fmt, "yuv420p10le")
                self.assertEqual(int(ctx.colorspace), 1)
                self.assertEqual(int(ctx.color_range), 1)

            lap_old = _lap_var(_decode_rgb(old_p))
            lap_new = _lap_var(_decode_rgb(new_p))
            self.assertGreaterEqual(
                lap_new, lap_old,
                "新 SVT-AV1 默认参数锐度下降: new=%.2f < old=%.2f" % (lap_new, lap_old))

    def test_workflow_stabilize_is_gentle(self):
        wf_path = os.path.join(
            PKG, "workflows",
            "h3_director_integrated_fast_quality_optimized_v6_dense_only.json")
        with open(wf_path, "r", encoding="utf-8") as fh:
            wf = json.load(fh)
        by_id = {n["id"]: n for n in wf["nodes"]}
        n4 = by_id[4]
        te_name = "qwen3vl_32b_minimax_h3_learned_compact_w4w6int8.safetensors"
        self.assertEqual(n4["widgets_values"][0], te_name)
        self.assertEqual(n4["widgets_values_named"]["clip_name"], te_name)
        n9 = by_id[9]
        self.assertEqual(n9["widgets_values"][4], "max")
        self.assertEqual(n9["widgets_values_named"]["ref_image_size"], "max")
        n700 = by_id[700]
        self.assertEqual(n700["widgets_values"][12], 0.35)
        self.assertEqual(n700["widgets_values_named"]["stabilize"], 0.35)
        self.assertEqual(n700["widgets_values"][15], "1024")
        self.assertEqual(n700["widgets_values_named"]["ref_image_size"], "1024")
        self.assertEqual(n700["widgets_values"][29], "6000")
        self.assertEqual(n700["widgets_values_named"]["ref_view_budget"], "6000")

    def test_te_ref_size_defaults_to_match_while_vae_keeps_highres(self):
        """settings.ref_image_size='max' 时，VAE 仍编码大图，TE 默认走 'match'。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        vae_shapes = []
        te_calls = []

        class FakeVAE:
            def encode(self, img):
                vae_shapes.append(tuple(img.shape))
                return torch.zeros((1, 24, 1, img.shape[1] // 16, img.shape[2] // 16))

        def fake_ref_cond(s, seg):
            te_calls.append((s.get("vae"), s.get("ref_image_size")))
            return [([torch.zeros(1)], {})], {"samples": "lat"}

        img = torch.full((1, 512, 512, 3), 0.5)
        settings = {
            "clip": object(),
            "vae": FakeVAE(),
            "audio_vae": object(),
            "width": 128,
            "height": 128,
            "ref_image_size": "max",
            "_ref_vae_cache": {},
        }
        seg = {"prompt": "test", "length": 22, "images": [img],
               "videos": [], "video_audios": [], "audios": []}
        with patch.object(E, "_reference_conditioning", side_effect=fake_ref_cond), \
                patch.dict(os.environ, {"MARQUEE_CACHE_REF_VAE": "1"}, clear=False):
            os.environ.pop("MARQUEE_TE_REF_SIZE", None)
            E._cached_reference_conditioning(settings, seg)

        # VAE 收到的是 512x512（未降到画布 128x128）
        self.assertEqual(vae_shapes, [(1, 512, 512, 3)])
        # TE 收到的是 vae=None 且 ref_image_size="match"
        self.assertEqual(te_calls, [(None, "match")])
        # 不污染原 settings
        self.assertEqual(settings["ref_image_size"], "max")

    def test_te_ref_size_same_env_preserves_original(self):
        """MARQUEE_TE_REF_SIZE=same 时，TE 保留 settings 原有 ref_image_size='max'。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        te_calls = []

        class FakeVAE:
            def encode(self, img):
                return torch.zeros((1, 24, 1, img.shape[1] // 16, img.shape[2] // 16))

        def fake_ref_cond(s, seg):
            te_calls.append((s.get("vae"), s.get("ref_image_size")))
            return [([torch.zeros(1)], {})], {"samples": "lat"}

        img = torch.full((1, 256, 256, 3), 0.5)
        settings = {
            "clip": object(),
            "vae": FakeVAE(),
            "audio_vae": object(),
            "width": 128,
            "height": 128,
            "ref_image_size": "max",
            "_ref_vae_cache": {},
        }
        seg = {"prompt": "test", "length": 22, "images": [img],
               "videos": [], "video_audios": [], "audios": []}
        with patch.object(E, "_reference_conditioning", side_effect=fake_ref_cond), \
                patch.dict(os.environ, {"MARQUEE_CACHE_REF_VAE": "1",
                                        "MARQUEE_TE_REF_SIZE": "same"}):
            E._cached_reference_conditioning(settings, seg)

        self.assertEqual(te_calls, [(None, "max")])


class StageVramReleaseTests(unittest.TestCase):
    def test_release_patcher_vram_handles_direct_wrapped_cpu_and_missing(self):
        """_release_patcher_vram 支持直连 patcher、包裹 .patcher，跳过 CPU / 无方法对象并先同步流。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        events = []

        class _GpuPatcher:
            def __init__(self, freed, load_type="cuda"):
                self.load_device = type("D", (), {"type": load_type})()
                self.offload_device = "cpu"
                self._freed = freed
                self.calls = []

            def partially_unload(self, device_to, mem):
                events.append(("unload", device_to, mem))
                self.calls.append((device_to, mem))
                return self._freed

        class _Wrapped:
            def __init__(self, patcher):
                self.patcher = patcher

        direct = _GpuPatcher(512 * 2 ** 20)
        wrapped = _GpuPatcher(256 * 2 ** 20)
        cpu_only = _GpuPatcher(128 * 2 ** 20, load_type="cpu")

        with patch.object(E.comfy.model_management, "sync_all_offload_streams",
                          side_effect=lambda: events.append(("sync",)), create=True):
            self.assertEqual(E._release_patcher_vram(direct), 512 * 2 ** 20)
            self.assertEqual(E._release_patcher_vram(_Wrapped(wrapped)), 256 * 2 ** 20)
            self.assertEqual(E._release_patcher_vram(cpu_only), 0)
            self.assertEqual(E._release_patcher_vram(object()), 0)
            self.assertEqual(E._release_patcher_vram(None), 0)

        self.assertEqual(events[0], ("sync",))
        self.assertEqual(events[1], ("unload", "cpu", 1 << 40))
        self.assertEqual(events[2], ("sync",))
        self.assertEqual(events[3], ("unload", "cpu", 1 << 40))
        self.assertEqual(cpu_only.calls, [])

    def test_release_stage_vram_dedups_and_respects_env_disable(self):
        """_release_stage_vram 对同一 patcher 去重、触发 soft_empty_cache，并受 MARQUEE_RELEASE_STAGE_VRAM=0 控制。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        class _P:
            def __init__(self, freed):
                self.load_device = type("D", (), {"type": "cuda"})()
                self.offload_device = "cpu"
                self._freed = freed
                self.calls = 0

            def partially_unload(self, device_to, mem):
                self.calls += 1
                return self._freed

        p1 = _P(300 * 2 ** 20)
        p2 = _P(400 * 2 ** 20)
        w1 = type("W", (), {"patcher": p1})()
        cache_calls = []

        with patch.dict(os.environ, {"MARQUEE_RELEASE_STAGE_VRAM": "1"}), \
                patch.object(E.comfy.model_management, "soft_empty_cache",
                             side_effect=lambda: cache_calls.append(1)), \
                patch.object(E.comfy.model_management, "sync_all_offload_streams",
                             side_effect=lambda: None, create=True):
            freed = E._release_stage_vram((p1, w1, p2, None), "test")

        self.assertEqual(freed, 700 * 2 ** 20)
        self.assertEqual(p1.calls, 1)
        self.assertEqual(p2.calls, 1)
        self.assertEqual(len(cache_calls), 1)

        with patch.dict(os.environ, {"MARQUEE_RELEASE_STAGE_VRAM": "0"}), \
                patch.object(E.comfy.model_management, "soft_empty_cache",
                             side_effect=lambda: cache_calls.append(1)):
            freed_off = E._release_stage_vram((p1, p2), "test-off")

        self.assertEqual(freed_off, 0)
        self.assertEqual(p1.calls, 1)
        self.assertEqual(p2.calls, 1)
        self.assertEqual(len(cache_calls), 1)

    def test_clear_stream_cast_buffers_and_combined_stage_release(self):
        """_clear_stream_cast_buffers 同步流、统计/清空两类流缓冲并重置最大权重记录。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        events = []

        class _Stream:
            def __init__(self, name):
                self.name = name

            def synchronize(self):
                events.append(("sync", self.name))

        class _AimdoBuf:
            def __init__(self, nbytes):
                self._nbytes = nbytes

            def size(self):
                return self._nbytes

        class _P:
            def __init__(self, freed):
                self.load_device = type("D", (), {"type": "cuda"})()
                self.offload_device = "cpu"
                self._freed = freed
                self.calls = 0

            def partially_unload(self, device_to, mem):
                self.calls += 1
                return self._freed

        s1 = _Stream("s1")
        s2 = _Stream("s2")
        mm = E.comfy.model_management
        scb = {s1: torch.zeros(128 * 1024, dtype=torch.uint8)}
        sacb = {s2: _AimdoBuf(256 * 2 ** 20)}
        cache_calls = []

        with patch.object(mm, "STREAM_CAST_BUFFERS", scb), \
                patch.object(mm, "STREAM_AIMDO_CAST_BUFFERS", sacb), \
                patch.object(mm, "LARGEST_CASTED_WEIGHT", ("a", 123)), \
                patch.object(mm, "LARGEST_AIMDO_CASTED_WEIGHT", ("b", 456)), \
                patch.object(mm, "sync_all_offload_streams",
                             side_effect=lambda: events.append(("sync_offload",)), create=True), \
                patch.object(mm, "synchronize",
                             side_effect=lambda: events.append(("sync_all",)), create=True), \
                patch.object(mm, "soft_empty_cache",
                             side_effect=lambda: cache_calls.append(1)), \
                patch.dict(os.environ, {"MARQUEE_RELEASE_STAGE_VRAM": "1"}):
            p = _P(100 * 2 ** 20)
            freed = E._release_stage_vram((p,), "combined")
            self.assertEqual(freed, 100 * 2 ** 20 + 128 * 1024 + 256 * 2 ** 20)
            self.assertEqual(scb, {})
            self.assertEqual(sacb, {})
            self.assertEqual(mm.LARGEST_CASTED_WEIGHT, (None, 0))
            self.assertEqual(mm.LARGEST_AIMDO_CASTED_WEIGHT, (None, 0))
            self.assertEqual(len(cache_calls), 1)
            self.assertIn(("sync", "s1"), events)
            self.assertIn(("sync", "s2"), events)
            self.assertIn(("sync_offload",), events)
            self.assertIn(("sync_all",), events)

        # 关闭开关时不触碰流缓冲和模型
        scb2 = {s1: torch.zeros(64, dtype=torch.uint8)}
        sacb2 = {s2: _AimdoBuf(1024)}
        with patch.object(mm, "STREAM_CAST_BUFFERS", scb2), \
                patch.object(mm, "STREAM_AIMDO_CAST_BUFFERS", sacb2), \
                patch.dict(os.environ, {"MARQUEE_RELEASE_STAGE_VRAM": "0"}):
            p2 = _P(50 * 2 ** 20)
            self.assertEqual(E._release_stage_vram((p2,), "off"), 0)
            self.assertEqual(p2.calls, 0)
            self.assertEqual(len(scb2), 1)
            self.assertEqual(len(sacb2), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
