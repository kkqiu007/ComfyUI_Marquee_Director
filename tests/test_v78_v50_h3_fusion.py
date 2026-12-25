# -*- coding: utf-8 -*-
"""v78 regressions: ComfyUI v0.50 & MiniMax H3 community fusion optimizations."""

import contextlib
import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = ROOT.parent.parent
for p in (str(COMFY_ROOT), str(ROOT.parent), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from marquee_director import director as D
from marquee_director import engine as E
from marquee_director import refine_nodes as R
from marquee_director import session as S
from marquee_director import sparse_guard as SG
from marquee_director import teacache as TC


class _FakeNested:
    is_nested = True

    def __init__(self, tensors):
        self._tensors = tuple(tensors)

    def unbind(self):
        return self._tensors


class _FakeModel:
    def __init__(self, name="MiniMaxH3", patches=None):
        self.model = type(name, (), {})()
        self.patches = patches or {}


def _load_check_workflow():
    spec = importlib.util.spec_from_file_location(
        "check_workflow_v78", ROOT / "tools" / "check_workflow.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestRefine3DLatentUpscale(unittest.TestCase):
    def test_schema_order_and_execute_contract(self):
        cw = _load_check_workflow()
        schemas = cw.load_schemas()
        self.assertEqual(cw.schema_order_problems(schemas), [])

        base_out = R.H3RefineNode.execute(passes=1)[0]
        self.assertNotIn("latent_upscale_model", base_out)
        self.assertNotIn("upscale_width", base_out)
        self.assertNotIn("upscale_height", base_out)

        up_model = _FakeModel("UpscalerA")
        up_out = R.H3RefineNode.execute(
            passes=1, latent_upscale_model=up_model,
            upscale_width=1280, upscale_height=704)[0]
        self.assertIs(up_out["latent_upscale_model"], up_model)
        self.assertEqual(up_out["upscale_width"], 1280)
        self.assertEqual(up_out["upscale_height"], 704)

        with self.assertRaises(ValueError):
            R.H3RefineNode.execute(
                passes=1, latent_upscale_model=up_model,
                upscale_width=1000, upscale_height=700)

    def test_segment_key_tracks_upscale_only_when_enabled(self):
        sigmas = torch.linspace(1.0, 0.0, 5)
        base_settings = {
            "width": 640, "height": 384, "ref_image_size": "match",
            "sigmas": sigmas, "sampler": "euler", "model": _FakeModel(),
        }
        seg = {
            "prompt": "p", "length": 22, "resolved_seed": 7,
            "images": [], "videos": [], "video_audios": [], "audios": [],
        }
        k_none = S.segment_key(base_settings, seg, 0, None)
        k_empty = S.segment_key(
            dict(base_settings, refine={
                "sigmas": None, "model": None, "passes": 1, "sampler": None,
                "seed_mode": "跟随一采", "seed": 0, "clear_vram": False,
                "latent_upscale_model": None, "upscale_width": 0, "upscale_height": 0,
            }), seg, 0, None)
        self.assertEqual(k_none, k_empty)

        k_up1 = S.segment_key(
            dict(base_settings, refine={
                "sigmas": None, "model": None, "passes": 1, "sampler": None,
                "seed_mode": "跟随一采", "seed": 0, "clear_vram": False,
                "latent_upscale_model": _FakeModel("UpscalerA"),
                "upscale_width": 1280, "upscale_height": 704,
            }), seg, 0, None)
        k_up2 = S.segment_key(
            dict(base_settings, refine={
                "sigmas": None, "model": None, "passes": 1, "sampler": None,
                "seed_mode": "跟随一采", "seed": 0, "clear_vram": False,
                "latent_upscale_model": _FakeModel("UpscalerA"),
                "upscale_width": 1344, "upscale_height": 768,
            }), seg, 0, None)
        self.assertNotEqual(k_none, k_up1)
        self.assertNotEqual(k_up1, k_up2)

    def test_upscale_only_and_upscale_plus_refine_keep_keyframes_and_original_positive(self):
        calls = []

        class _FakeUpscaleNode:
            @classmethod
            def execute(cls, model, samples, width, height):
                s = samples["samples"]
                calls.append((width, height, getattr(s, "is_nested", False)))
                if getattr(s, "is_nested", False):
                    v, a = s.unbind()
                    nv = torch.zeros(v.shape[0], v.shape[1], v.shape[2], height // 16, width // 16)
                    return ({"samples": _FakeNested((nv, a))},)
                return ({"samples": torch.zeros(s.shape[0], s.shape[1], s.shape[2], height // 16, width // 16)},)

        up_model = types.SimpleNamespace(patcher=types.SimpleNamespace(partially_unload_ram=lambda b: 0))
        low_vid = torch.zeros(1, 24, 2, 24, 40)
        low_aud = torch.zeros(1, 32, 2, 10)
        samples = _FakeNested((low_vid, low_aud))
        orig_kf = torch.zeros(1, 24, 1, 24, 40)
        positive = [(torch.zeros(1, 4, 8), {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": orig_kf}]})]

        # 1) Upscale only (sigmas=None)
        st_only = {
            "refine": {
                "sigmas": None,
                "latent_upscale_model": up_model,
                "upscale_width": 1280,
                "upscale_height": 768,
            }
        }
        with patch.object(E, "MiniMaxH3LatentUpscaleWithModel", _FakeUpscaleNode), \
                patch.object(E.comfy.model_management, "soft_empty_cache"):
            out, note = E.refine_samples(st_only, samples, positive, 12)
        self.assertEqual(out.unbind()[0].shape[-2:], (48, 80))
        self.assertIn("1280x768", note)
        self.assertEqual(len(calls), 1)

        # 2) Upscale + refine pass (keyframes upscaled, original positive untouched)
        calls.clear()
        seen_conds = []

        class _FakeGuider:
            def __init__(self, m):
                pass
            def set_conds(self, pos):
                seen_conds.append(pos)

        st_both = {
            "model": object(),
            "sampler": object(),
            "sigmas": torch.tensor([0.5, 0.0]),
            "refine": {
                "sigmas": torch.tensor([0.4, 0.0]),
                "passes": 1,
                "model": None,
                "sampler": None,
                "seed_mode": "跟随一采",
                "seed": 0,
                "latent_upscale_model": up_model,
                "upscale_width": 1280,
                "upscale_height": 768,
            }
        }
        with patch.object(E, "MiniMaxH3LatentUpscaleWithModel", _FakeUpscaleNode), \
                patch.object(E, "Guider_Basic", _FakeGuider), \
                patch.object(E, "Noise_RandomNoise", lambda s: s), \
                patch.object(E, "SamplerCustomAdvanced",
                             types.SimpleNamespace(execute=lambda **kw: ({"samples": kw["latent_image"]["samples"]},))), \
                patch.object(E.comfy.model_management, "soft_empty_cache"):
            out2, note2 = E.refine_samples(st_both, samples, positive, 12)
        self.assertEqual(out2.unbind()[0].shape[-2:], (48, 80))
        self.assertIn("1280x768", note2)
        self.assertIn("1 pass(es)", note2)
        self.assertEqual(seen_conds[0][0][1]["minimax_keyframes"][0]["latent"].shape[-2:], (48, 80))
        # Original pass-1 positive must stay at 24x40
        self.assertEqual(positive[0][1]["minimax_keyframes"][0]["latent"].shape[-2:], (24, 40))

    def test_render_segment_once_returns_pass1_resolution_handoff(self):
        calls = []

        def make_holder(label, amount):
            def unload(budget):
                calls.append(label)
                return amount
            return types.SimpleNamespace(
                patcher=types.SimpleNamespace(partially_unload_ram=unload))

        clip = make_holder("clip", 1024)
        vae = make_holder("vae", 2048)
        audio_vae = make_holder("audio_vae", 512)
        model = make_holder("dit", 4096)

        low_samples = _FakeNested((torch.zeros(1, 24, 2, 2, 2), torch.ones(1, 32, 2, 10)))
        hi_samples = _FakeNested((torch.zeros(1, 24, 2, 4, 4), torch.full((1, 32, 2, 10), 2.0)))
        fake_images = torch.full((6, 64, 64, 3), 0.5)
        fake_audio = {"waveform": torch.zeros(1, 1, 32000), "sample_rate": 32000}

        class _FakeGuider:
            def __init__(self, m):
                pass
            def set_conds(self, pos):
                pass

        settings = {
            "clip": clip, "vae": vae, "audio_vae": audio_vae, "model": model,
            "sampler": object(), "sigmas": torch.tensor([1.0, 0.0]),
            "width": 32, "height": 32, "ref_image_size": "match", "handoff_mode": "latent",
        }
        segment = {
            "prompt": "test", "length": 6, "resolved_seed": 42,
            "images": [], "videos": [], "video_audios": [], "audios": [],
        }

        with patch.dict(os.environ, {"MARQUEE_RELEASE_TE_RAM": "1",
                                     "MARQUEE_STEP_CLOCK": "0"}), \
                patch.object(E, "_cached_reference_conditioning",
                             return_value=([], {"samples": low_samples})), \
                patch.object(E, "Guider_Basic", _FakeGuider), \
                patch.object(E, "Noise_RandomNoise", lambda s: s), \
                patch.object(E, "SamplerCustomAdvanced",
                             types.SimpleNamespace(execute=lambda **kw: ({"samples": low_samples},))), \
                patch.object(E, "_repair_latent_spikes", side_effect=lambda s, *a: (s, "")), \
                patch.object(E, "_assert_finite_latent"), \
                patch.object(E, "audio_latent_report", return_value=""), \
                patch.object(E, "refine_samples", return_value=(hi_samples, "3D latent upscale → 64x64")), \
                patch.object(E, "_decode_video", return_value=fake_images), \
                patch.object(E, "vae_decode_audio", return_value=fake_audio), \
                patch.object(E, "_assert_finite_pixels"), \
                patch.object(E, "_assert_no_decoder_color_noise"), \
                patch.object(E, "_dequant_applies", return_value=False), \
                patch.object(E, "_consensus_applies", return_value=True), \
                patch.object(E, "apply_face_refine", side_effect=lambda st, seg, imgs, **kw: (imgs, "")), \
                patch.object(E, "sparse_guard_mod", types.SimpleNamespace(install=lambda *a, **k: False)), \
                patch.object(E, "teacache_mod", types.SimpleNamespace(
                    wrap=lambda m, st: (m, None), release=lambda st: None,
                    counts_note=lambda st: "", reuse_warning=lambda st: "")):
            _imgs, _aud, handoff = E._render_segment_once(settings, segment)

        self.assertEqual(handoff.unbind()[0].shape[-2:], (2, 2))
        self.assertTrue(torch.equal(handoff.unbind()[1], hi_samples.unbind()[1]))
        self.assertIn("audio_vae", calls)
        self.assertNotIn("dit", calls)


class TestTeaCacheV50Hardening(unittest.TestCase):
    def test_rel_l1_nested_and_inplace_safe_clone_with_malloc_graph_pause(self):
        a = _FakeNested((torch.zeros(1, 4, 2, 2), torch.zeros(1, 2, 2)))
        b = _FakeNested((torch.ones(1, 4, 2, 2), torch.zeros(1, 2, 2)))
        self.assertGreater(TC.rel_l1(b, a), 1e5)

        pause_events = []

        @contextlib.contextmanager
        def _fake_pause():
            pause_events.append("enter")
            try:
                yield
            finally:
                pause_events.append("exit")

        st = TC.TeaCacheState()
        wrapper = TC.make_wrapper(st, thresh=0.2, start_step=1, end_step=-1, total_steps=6)

        def fake_apply(x, t, **c):
            return x + 1.0

        with patch.object(TC, "_pause_malloc_graph", _fake_pause):
            x0 = torch.zeros(4)
            y0 = wrapper(fake_apply, {"input": x0, "timestep": 0, "c": {}})
            # Mutating input and returned output in place must NOT corrupt cache
            x0.fill_(99.0)
            y0.fill_(99.0)
            x1 = torch.zeros(4)
            y1 = wrapper(fake_apply, {"input": x1, "timestep": 1, "c": {}})
            self.assertEqual(st.reuse_count, 1)
            self.assertTrue(torch.allclose(y1, torch.ones(4)))
            y1.fill_(-5.0)
            self.assertTrue(torch.allclose(st.prev_output, torch.ones(4)))
        self.assertEqual(pause_events, ["enter", "exit"])


class TestAudioAugAndFeather(unittest.TestCase):
    def test_audio_cond_aug_passthrough_and_segment_key(self):
        captured = []

        def fake_ref(**kw):
            return [([torch.zeros(1)], {})], {"samples": "lat"}

        def fake_set(cond, kv):
            captured.append(dict(kv))
            return cond

        settings = {
            "clip": object(), "vae": object(), "audio_vae": object(),
            "width": 64, "height": 64, "ref_image_size": "match",
        }
        seg = {
            "prompt": "p", "length": 22, "resolved_seed": 1,
            "images": [], "videos": [], "video_audios": [], "audios": [],
        }
        with patch.object(E, "MiniMaxH3ReferenceToVideo", types.SimpleNamespace(execute=fake_ref)), \
                patch.object(E, "node_helpers", types.SimpleNamespace(conditioning_set_values=fake_set)), \
                patch.dict(os.environ, {"MARQUEE_AUDIO_COND_AUG": "0.85"}):
            E._cached_reference_conditioning(settings, seg)
        self.assertEqual(captured, [{"minimax_audio_cond_noise_aug": 0.85}])

        k_base = S.segment_key(dict(settings, sampler="euler", sigmas=torch.tensor([1.0, 0.0]), model=_FakeModel()), seg, 0, None)
        k_aug = S.segment_key(dict(settings, sampler="euler", sigmas=torch.tensor([1.0, 0.0]), model=_FakeModel(), audio_cond_aug=0.85), seg, 0, None)
        self.assertNotEqual(k_base, k_aug)

    def test_pin_latent_sets_audio_feather_ticks(self):
        positive = [(torch.zeros(1), {})]
        latent = {"samples": _FakeNested((torch.zeros(1, 24, 5, 2, 2), torch.zeros(1, 32, 2, 40)))}
        anchor = {"video_latent": torch.zeros(1, 24, 2, 2, 2), "audio_latent": torch.zeros(1, 32, 2, 10)}
        with patch.dict(os.environ, {"MARQUEE_AUDIO_GUIDE_FEATHER": "12"}), \
                patch.object(E, "_ensure_audio_feather_compat", return_value=True) as mock_compat:
            out = E._pin_latent(positive, latent, anchor, frame_idx=0)
        kf = out[0][1]["minimax_keyframes"][0]
        self.assertEqual(kf["audio_feather_ticks"], 12)
        mock_compat.assert_called_once()


class TestSparseDiagnosticsV50(unittest.TestCase):
    def test_sparse_method_note_reports_sink_dense_blocks_vsa_and_pdd(self):
        patch_obj = types.SimpleNamespace(
            spark_attn=False, vsa=False, tau=1.0, topk_ratio=0.0,
            extra_tokens=256, min_tokens=20000, sigma_start=1.0, sigma_end=0.0,
            sink_conditioning="exact_kv_and_rows", dense_blocks={0, 1},
        )

        def _cb():
            return patch_obj

        fake_dm = types.SimpleNamespace(
            blocks=[types.SimpleNamespace(attn=types.SimpleNamespace(to_gate_compress=object()))],
            final_layer=types.SimpleNamespace(pdd_steps=4),
        )
        fake_model = types.SimpleNamespace(
            get_callbacks=lambda kind, key: [_cb] if kind == "on_cleanup" else [],
            get_model_object=lambda name: fake_dm if name == "diffusion_model" else None,
        )
        note = D.sparse_method_note(fake_model)
        self.assertIn("sink=exact_kv_and_rows", note)
        self.assertIn("dense_blocks=2", note)
        self.assertIn("text_and_audio", note)
        self.assertIn("to_gate_compress", note)
        self.assertIn("PDD=4", note)

    def test_fast_dense_reason_logs_no_block_index(self):
        seen = []
        p = types.SimpleNamespace(
            min_tokens=0, dense_blocks={0}, sigma_start=1.0, sigma_end=0.0,
            log_once=lambda k, m: seen.append((k, m)),
        )
        self.assertIsNone(SG.fast_dense_reason(p, {}, 1000, None))
        self.assertEqual(seen[0][0], "no_block_index")


if __name__ == "__main__":
    unittest.main(verbosity=2)
