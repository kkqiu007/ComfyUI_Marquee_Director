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
        te_name = "qwen3vl_32b_minimax_h3_learned_compact_w4w6int8.safetensors"
        for wf_name in (
            "h3_director_integrated_fast_quality_optimized_v6_dense_only.json",
            "h3_director_integrated_dmad_8step_8gb.json",
            "h3_director_integrated_dmad_8step_selflift_8gb.json",
        ):
            wf_path = os.path.join(PKG, "workflows", wf_name)
            with open(wf_path, "r", encoding="utf-8") as fh:
                wf = json.load(fh)
            by_id = {n["id"]: n for n in wf["nodes"]}
            n4 = by_id[4]
            self.assertEqual(n4["widgets_values"][0], te_name, wf_name)
            self.assertEqual(n4["widgets_values_named"]["clip_name"], te_name, wf_name)
            self.assertNotIn("nvfp4", str(n4.get("title") or "").lower(), wf_name)
            n9 = by_id[9]
            self.assertEqual(n9["widgets_values"][4], "max", wf_name)
            self.assertEqual(n9["widgets_values_named"]["ref_image_size"], "max", wf_name)
            n700 = by_id[700]
            self.assertEqual(n700["widgets_values"][7], 1.625, wf_name)
            self.assertEqual(n700["widgets_values_named"]["handoff_seconds"], 1.625, wf_name)
            self.assertEqual(n700["widgets_values"][12], 0.35, wf_name)
            self.assertEqual(n700["widgets_values_named"]["stabilize"], 0.35, wf_name)
            self.assertEqual(n700["widgets_values"][15], "1024", wf_name)
            self.assertEqual(n700["widgets_values_named"]["ref_image_size"], "1024", wf_name)
            self.assertEqual(n700["widgets_values"][29], "6000", wf_name)
            self.assertEqual(n700["widgets_values_named"]["ref_view_budget"], "6000", wf_name)

    def test_te_ref_size_defaults_to_auto_cap_while_vae_keeps_highres(self):
        """settings.ref_image_size='max' 时，VAE 仍编码大图，TE 默认走 'auto' 长边限幅 ≤768。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        vae_shapes = []
        te_calls = []

        class FakeVAE:
            def encode(self, img):
                vae_shapes.append(tuple(img.shape))
                return torch.zeros((1, 24, 1, img.shape[1] // 16, img.shape[2] // 16))

        def fake_ref_cond(s, seg):
            im = seg["images"][0]
            te_calls.append((s.get("vae"), s.get("ref_image_size"), tuple(im.shape)))
            return [([torch.zeros(1)], {})], {"samples": "lat"}

        img = torch.full((1, 1024, 512, 3), 0.5)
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
            os.environ.pop("MARQUEE_TE_REF_MAX_EDGE", None)
            E._cached_reference_conditioning(settings, seg)

        # VAE 收到的是原始 1024x512
        self.assertEqual(vae_shapes, [(1, 1024, 512, 3)])
        # TE 默认 auto：长边限幅 ≤768（768x384），且 ref_image_size="max" 避免被压到画布 128x128
        self.assertEqual(te_calls, [(None, "max", (1, 768, 384, 3))])
        self.assertEqual(settings["ref_image_size"], "max")

    def test_te_ref_size_match_env_keeps_legacy_match(self):
        """MARQUEE_TE_REF_SIZE=match 时，TE 走 'match'。"""
        from unittest.mock import patch
        from marquee_director import engine as E

        te_calls = []

        class FakeVAE:
            def encode(self, img):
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
                patch.dict(os.environ, {"MARQUEE_CACHE_REF_VAE": "1",
                                        "MARQUEE_TE_REF_SIZE": "match"}):
            E._cached_reference_conditioning(settings, seg)

        self.assertEqual(te_calls, [(None, "match")])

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


class IdentityFidelityFixesTests(unittest.TestCase):
    def test_ref_token_estimate_respects_director_pre_scale(self):
        from marquee_director import director as D
        scene = torch.zeros((1, 1328, 2368, 3), dtype=torch.float32)
        settings = {"width": 800, "height": 448, "ref_image_size": "max"}
        tok = D._ref_token_estimate(scene, "1024", settings)
        # 2368x1328 经 1024 预缩后约 1024x576 -> (1024//32)*(576//32) = 576，不再高估成 3108
        self.assertEqual(tok, 576)

    def test_character_turnaround_views_splits_and_pads_narrow_front(self):
        from marquee_director import director as D
        # 构造白底 2048x1280 人物四视图（白底占比 > 0.30）：大特写 + 细条正/侧/背（含头发/手指微粘连）
        img = torch.ones((1, 1280, 2048, 3), dtype=torch.float32)
        img[:, 100:1180, 20:820, :] = 0.25      # 大特写 (800px)
        img[:, 520:630, 820:890, :] = 0.25      # 窄桥 (fx≈0.10 >= 0.08，粘连首段为 800+70+300=1170 > 0.50*2048)
        img[:, 100:1180, 890:1190, :] = 0.20    # 正面全身 (300px 瘦条)
        img[:, 100:1180, 1340:1520, :] = 0.20   # 侧面全身 (180px)
        img[:, 100:1180, 1680:1940, :] = 0.20   # 背面全身 (260px)
        views = D._character_turnaround_views(img)
        self.assertEqual(len(views), 3)
        # view0 纯特写（在窄桥低谷处切开），view1 补白后比例 >= 0.42，且左右边缘为纯白
        self.assertLessEqual(int(views[0].shape[2]), 870)
        self.assertGreaterEqual(int(views[0].shape[2]), 790)
        h1, w1 = int(views[1].shape[1]), int(views[1].shape[2])
        self.assertGreaterEqual(w1 / h1, 0.42)
        self.assertTrue(bool((views[1][:, :, 0, :] >= 0.999).all()))
        self.assertTrue(bool((views[1][:, :, -1, :] >= 0.999).all()))

    def test_plan_shot_references_round_robin_allocation(self):
        from marquee_director import ref_images as R
        base = [torch.zeros((1, 10, 10, 3)) for _ in range(3)]
        views = {
            1: [torch.full((1, 10, 10, 3), 0.1), torch.full((1, 10, 10, 3), 0.2), torch.full((1, 10, 10, 3), 0.3)],
            2: [torch.full((1, 10, 10, 3), 0.4), torch.full((1, 10, 10, 3), 0.5), torch.full((1, 10, 10, 3), 0.6)],
            3: [torch.full((1, 10, 10, 3), 0.7), torch.full((1, 10, 10, 3), 0.8)],
        }
        # 只剩 3 个空位时：轮询应给槽 1、2、3 各分 1 张（而不是槽 1 吃 2 张、槽 3 吃 0 张）
        out, mapping, used = R.plan_shot_references(base, [1, 2, 3], views, max_images=6)
        self.assertEqual(used, 3)
        self.assertEqual(len(out), 6)
        self.assertEqual(mapping, {1: [1, 2], 2: [3, 4], 3: [5, 6]})

    def test_arrest_drift_skips_cross_scene_gap(self):
        from marquee_director import engine as E
        anchor = {"video_latent": torch.zeros((1, 4, 6, 4, 4))}
        ref = {"mean": torch.zeros(4), "std": torch.ones(4)}
        far = {"mean": torch.full((4,), 0.60), "std": torch.ones(4)}
        near = {"mean": torch.full((4,), 0.20), "std": torch.ones(4)}
        out_far = E.arrest_drift(anchor, ref, far, strength=0.3)
        self.assertEqual(out_far["drift_correction"], 0.0)
        self.assertTrue(torch.equal(out_far["video_latent"], anchor["video_latent"]))
        out_near = E.arrest_drift(anchor, ref, near, strength=0.3)
        self.assertGreater(out_near["drift_correction"], 0.0)

    def test_to_shots_json_does_not_duplicate_subtitle_ban(self):
        from marquee_director import prompt_pack as pp
        seg = {
            "id": "S01",
            "new_seconds": 5.0,
            "fields": {
                "subject_definitions": "<Subject 1> test",
                "summary": "test",
                "detailed_description": "test shot",
                "overall_soundscape": "quiet",
                "non_diegetic_music": "none\n" + pp.SUBTITLE_BAN_EN,
            },
            "pictures": [1],
            "hard_cut": False,
        }
        payload = pp.to_shots_json([seg], session_name="s", script_name="sc")
        shot_text = payload["shots_info"][0]["shot"]
        self.assertEqual(shot_text.count(pp.SUBTITLE_BAN_EN), 1)
        self.assertTrue(shot_text.endswith(pp.SUBTITLE_BAN_EN))

    def test_parse_pack_expands_subject_definitions_shorthand_stub(self):
        from marquee_director import prompt_pack as pp
        pack = """########## S01 / 10s / EN ##########
subject_definitions:
<Subject 1> is the woman in <Picture 1>.
<Subject 2> is the woman in <Picture 2>.
<Picture 3> is the penthouse suite scene reference.
summary:
[reference generation] Opening scene in <Picture 3>.
retention_analysis:
<Picture 1>: fully_preserved
detailed_description:
[Shot 1] At 00:00.000, <Subject 1> and <Subject 2> stand in <Picture 3>.
overall_soundscape:
Rain outside the window.
non_diegetic_music:
none

########## S02 / 10s+1.6=11.6 / EN ##########
subject_definitions:
(identical to S01 – full text retained for completeness)
summary:
[video continuation + reference generation] Continuing in <Picture 3>.
retention_analysis:
<Picture 3>: fully_preserved
detailed_description:
[Shot 1] At 00:01.625, <Subject 1> turns toward <Subject 2> in <Picture 3>.
overall_soundscape:
Rain outside the window.
non_diegetic_music:
none
########## S03 / 10s+1.6=11.6 / EN ##########
subject_definitions:
(identical)
summary:
[video continuation + reference generation] Still in <Picture 3>.
retention_analysis:
<Picture 3>: fully_preserved
detailed_description:
[Shot 1] At 00:01.625, <Subject 1> smiles at <Subject 2> in <Picture 3>.
overall_soundscape:
Rain outside the window.
non_diegetic_music:
none
"""
        segs, _meta, _issues = pp.parse_pack(pack, auto_fix=True)
        self.assertEqual(len(segs), 3)
        self.assertEqual(segs[0]["pictures"], [1, 2, 3])
        self.assertEqual(segs[1]["pictures"], [1, 2, 3])
        self.assertEqual(segs[2]["pictures"], [1, 2, 3])
        self.assertIn("<Picture 1>", segs[1]["fields"]["subject_definitions"])
        self.assertIn("<Picture 2>", segs[2]["fields"]["subject_definitions"])
        self.assertTrue(any("省略占位符" in fx for fx in segs[1]["fixes"]))
        self.assertTrue(any("省略占位符" in fx for fx in segs[2]["fixes"]))
        payload = pp.to_shots_json(segs, session_name="s", script_name="sc")
        self.assertEqual(payload["shots_info"][1]["ref_images"], [1, 2, 3])
        self.assertEqual(payload["shots_info"][2]["ref_images"], [1, 2, 3])

        segs_no_fix, _m2, _i2 = pp.parse_pack(pack, auto_fix=False)
        self.assertEqual(segs_no_fix[1]["pictures"], [3])
        self.assertEqual(segs_no_fix[2]["pictures"], [3])
        self.assertIn("identical to S01", segs_no_fix[1]["fields"]["subject_definitions"])
        self.assertTrue(any("省略占位符" in it for it in segs_no_fix[1]["issues"]))
        self.assertTrue(any("省略占位符" in it for it in segs_no_fix[2]["issues"]))

    def test_parse_pack_does_not_overwrite_real_subject_definitions(self):
        from marquee_director import prompt_pack as pp
        pack = """########## S01 / 10s / EN ##########
subject_definitions:
<Subject 1> is the woman in <Picture 1>.
<Subject 2> is the woman in <Picture 2>.
summary:
[reference generation] S01.
detailed_description:
[Shot 1] At 00:00.000, <Subject 1> walks.
overall_soundscape:
Quiet.
non_diegetic_music:
none

########## S02 / 10s+1.6=11.6 / EN ##########
subject_definitions:
<Subject 1> stays identical to S01 in <Picture 1>, wearing a coat.
summary:
[video continuation + reference generation] S02.
detailed_description:
[Shot 1] At 00:01.625, <Subject 1> pauses.
overall_soundscape:
Quiet.
non_diegetic_music:
none
"""
        segs, _meta, _issues = pp.parse_pack(pack, auto_fix=True)
        self.assertIn("wearing a coat", segs[1]["fields"]["subject_definitions"])
        self.assertEqual(segs[1]["pictures"], [1])
        self.assertFalse(any("省略占位符" in fx for fx in segs[1]["fixes"]))

    def test_parse_pack_and_normalize_expand_all_four_shorthand_fields_idempotently(self):
        from marquee_director import normalize as nz
        from marquee_director import prompt_pack as pp
        style_block = (
            "No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame. "
            "Style: warm low-key rain night film in a top-floor suite, 85 mm and 35 mm lenses, 24 fps, steady framing. "
            + " ".join(["Soft practical lamp light holds gentle skin tones and rain reflections across the glass."] * 16)
        )
        pack = f"""==========================================================
MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包
Project / 项目         : TestShorthand
Mode / 模式            : Ref2VA (full reference)
Total duration / 总时长 : 00:20
Segments / 段数        : 2
Aspect / 画幅          : 16:9 / 2K / 24fps
Music / 配乐           : Per MUSIC block
Version / 版本         : v1
Date / 日期            : 2026-12-25
==========================================================

########## S01 / 10s / EN ##########
subject_definitions:
<Subject 1> is the woman in <Picture 1>.
<Subject 2> is the woman in <Picture 2>.
<Picture 3> is the suite scene reference.
summary:
[reference generation] Opening scene in <Picture 3>.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - face and outfit.
<Subject 2> (appears in [Shot 1]): fully_preserved - face and outfit.
<Picture 3> (scene reference): fully_preserved.
detailed_description:
{style_block}
[Shot 1] At 00:00.000, <Subject 1> and <Subject 2> stand in <Picture 3>.
overall_soundscape:
Rain outside the window.
non_diegetic_music:
Low-tempo late-night jazz-soul with brushed drums and upright bass.

########## S02 / 10s+1.6=11.6 / EN ##########
subject_definitions:
(identical to S01)
summary:
[video continuation + reference generation] Continuing in <Picture 3>.
retention_analysis:
(identical structure, fully_preserved)
detailed_description:
(identical style, updated)
[Shot 1] At 00:00.000, replay opening.
[Shot 2] At 00:01.625, <Subject 1> turns toward <Subject 2> in <Picture 3>.
[Shot 3] At 00:05.875, close shot of <Subject 1>.
overall_soundscape:
Rain outside the window.
non_diegetic_music:
(identical)
"""
        segs, _meta, issues = pp.parse_pack(pack, auto_fix=True)
        self.assertEqual(len(segs), 2)
        self.assertEqual(issues, [], msg=f"unexpected issues: {issues}")
        s2f = segs[1]["fields"]
        self.assertEqual(segs[1]["pictures"], [1, 2, 3])
        self.assertIn("<Picture 1>", s2f["subject_definitions"])
        self.assertIn("appears in [Shot 1], [Shot 2], [Shot 3]", s2f["retention_analysis"])
        self.assertIn("brushed drums", s2f["non_diegetic_music"])
        self.assertIn("warm low-key rain night film", s2f["detailed_description"])
        self.assertEqual(
            segs[1]["shorthand_expanded"],
            ["subject_definitions", "retention_analysis", "non_diegetic_music", "detailed_description(STYLE段)"],
        )

        res1 = nz.normalize(pack, auto_fix=True)
        self.assertEqual(res1.issues, [])
        self.assertTrue(any("pack-single → en-pack" in c for c in res1.changes))
        self.assertTrue(any("展开跨段省略占位符" in c for c in res1.changes))
        res2 = nz.normalize(res1.pack_text, auto_fix=True)
        self.assertEqual(res2.issues, [])
        self.assertEqual(res2.changes, [])
        self.assertEqual(res2.pack_text, res1.pack_text)


class DumpRefsRouteTests(unittest.TestCase):
    def test_routes_source_has_no_self_loopback_http(self):
        routes_path = os.path.join(PKG, "marquee_director", "routes.py")
        with open(routes_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("aiohttp.ClientSession", src)
        self.assertNotIn('origin + "/queue"', src)

    def test_h3_dump_refs_reads_in_process_queue_and_handles_int_and_str_keys(self):
        import asyncio
        import types
        from marquee_director import routes as routes_mod

        class _FakeRoutes:
            def __init__(self):
                self.get_handlers = {}

            def get(self, path):
                def _dec(fn):
                    self.get_handlers[path] = fn
                    return fn
                return _dec

            def post(self, path):
                def _dec(fn):
                    return fn
                return _dec

        class _FakeWeb:
            @staticmethod
            def json_response(payload, status=200):
                return {"payload": payload, "status": status}

        class _FakeQueue:
            def __init__(self, running, pending, history):
                self._running = running
                self._pending = pending
                self._history = history

            def get_current_queue_volatile(self):
                return self._running, self._pending

            def get_history(self, max_items=10):
                return dict(list(self._history.items())[:max_items])

        class _FakeRequest:
            def __init__(self, query):
                self.query = query

        # int 上游节点键（link[0]=731，prompt_dict 键为 731）
        running_prompt = {
            731: {"class_type": "LoadImage", "inputs": {"image": "run_ref.png"}},
            "700": {
                "class_type": "H3Director",
                "inputs": {
                    "session_name": "sess_run",
                    "ref_images.ref_image_0": [731, 0],
                },
            },
        }
        # str 上游节点键（link[0]=732，prompt_dict 键为 "732"）
        pending_prompt = {
            "732": {"class_type": "LoadImage", "inputs": {"image": ["pend_ref.png", ""]}},
            "701": {
                "class_type": "H3Director",
                "inputs": {
                    "session_name": "sess_pend",
                    "ref_images.ref_image_0": [732, 0],
                },
            },
        }
        # history 记录
        history_prompt = {
            "733": {"class_type": "LoadImage", "inputs": {"filename": "hist_ref.png"}},
            "700": {
                "class_type": "H3Director",
                "inputs": {
                    "session_name": "sess_hist",
                    "ref_images.ref_image_0": ["733", 0],
                },
            },
        }

        fake_queue = _FakeQueue(
            running=[[0, "pid_run", running_prompt]],
            pending=[(1, "pid_pend", pending_prompt)],
            history={"pid_hist": {"prompt": [2, "pid_hist", history_prompt]}},
        )
        fake_routes = _FakeRoutes()
        fake_srv = types.SimpleNamespace(routes=fake_routes, prompt_queue=fake_queue)
        fake_server_mod = types.SimpleNamespace(
            PromptServer=types.SimpleNamespace(instance=fake_srv)
        )

        old_server = sys.modules.get("server")
        old_registered = routes_mod._registered
        old_web = getattr(routes_mod, "web", None)
        sys.modules["server"] = fake_server_mod
        routes_mod._registered = False
        routes_mod.web = _FakeWeb
        try:
            self.assertTrue(routes_mod.register())
            handler = fake_routes.get_handlers["/h3/dump_refs"]

            resp = asyncio.run(handler(_FakeRequest({})))
            self.assertEqual(resp["status"], 200)
            body = resp["payload"]
            self.assertTrue(body["ok"])
            self.assertEqual(body["found"], 3)
            by_src = {e["source"]: e for e in body["entries"]}
            self.assertEqual(set(by_src.keys()), {"queue_running", "queue_pending", "history"})
            self.assertEqual(by_src["queue_running"]["refs"]["ref_image_0"]["filename"], "run_ref.png")
            self.assertEqual(by_src["queue_pending"]["refs"]["ref_image_0"]["filename"], "pend_ref.png")
            self.assertEqual(by_src["history"]["refs"]["ref_image_0"]["filename"], "hist_ref.png")

            # node_id 过滤
            resp_nid = asyncio.run(handler(_FakeRequest({"node_id": "701"})))
            self.assertEqual(resp_nid["payload"]["found"], 1)
            self.assertEqual(resp_nid["payload"]["entries"][0]["source"], "queue_pending")

            # session 过滤
            resp_sess = asyncio.run(handler(_FakeRequest({"session": "hist"})))
            self.assertEqual(resp_sess["payload"]["found"], 1)
            self.assertEqual(resp_sess["payload"]["entries"][0]["source"], "history")

            # queue is None -> 503
            fake_srv.prompt_queue = None
            resp_503 = asyncio.run(handler(_FakeRequest({})))
            self.assertEqual(resp_503["status"], 503)
            self.assertFalse(resp_503["payload"]["ok"])
        finally:
            routes_mod._registered = old_registered
            if old_web is not None:
                routes_mod.web = old_web
            if old_server is None:
                sys.modules.pop("server", None)
            else:
                sys.modules["server"] = old_server


class SeamRemaskGuardTests(unittest.TestCase):
    def _make_patcher(self, with_native_conds):
        class _FakePatcher:
            def __init__(self):
                self.clones = 0
                self.installed = 0
                if with_native_conds:
                    self.model = type(
                        "_NativeModel",
                        (),
                        {"denoise_mask_conds": lambda self, dm, ls: {}},
                    )()
                else:
                    self.model = object()

            def clone(self):
                self.clones += 1
                return self

            def set_model_denoise_mask_function(self, fn):
                self.installed += 1
                self.fn = fn

        return _FakePatcher()

    def test_install_prefix_remask_skips_when_model_has_denoise_mask_conds(self):
        from marquee_director import engine as E

        fake = self._make_patcher(with_native_conds=True)
        out_model, state = E.install_prefix_remask(
            fake, 12, [1.0, 0.5, 0.0], (1, 24, 74, 28, 50), seam_min=0.10, release=0.80
        )
        self.assertIs(out_model, fake)
        self.assertIsNone(state)
        self.assertEqual(fake.clones, 0)
        self.assertEqual(fake.installed, 0)

    def test_install_prefix_remask_still_installs_for_legacy_model(self):
        from marquee_director import engine as E

        fake = self._make_patcher(with_native_conds=False)
        out_model, state = E.install_prefix_remask(
            fake, 12, [1.0, 0.5, 0.0], (1, 24, 74, 28, 50), seam_min=0.10, release=0.80
        )
        self.assertIsNotNone(state)
        self.assertEqual(fake.clones, 1)
        self.assertEqual(fake.installed, 1)
        self.assertIs(out_model, fake)


if __name__ == "__main__":
    unittest.main(verbosity=2)
