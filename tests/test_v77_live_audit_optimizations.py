# -*- coding: utf-8 -*-
"""v77 live-audit regressions: schema order, ref VAE cache, VAE RAM release, ref_classify."""

import ast
import asyncio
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
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PKG = ROOT / "marquee_director"
WIDGET_IO = {"COMBO", "INT", "FLOAT", "BOOLEAN", "STRING"}


def _load_check_workflow():
    spec = importlib.util.spec_from_file_location(
        "check_workflow_v77", ROOT / "tools" / "check_workflow.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_director_fn(name):
    src = (PKG / "director.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {}
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=[fn], type_ignores=[])), "director.py", "exec"), ns)
    return ns[name]


class TestSchemaOrder(unittest.TestCase):
    def test_all_registered_nodes_have_no_required_after_optional_widget(self):
        cw = _load_check_workflow()
        schemas = cw.load_schemas()
        self.assertIn("H3Export", schemas)
        self.assertIn("H3StoryboardIO", schemas)
        self.assertEqual(len(schemas), 8)
        self.assertEqual(cw.schema_order_problems(schemas), [])


class TestRefVaeCache(unittest.TestCase):
    def test_shared_reference_images_encoded_once_per_run(self):
        from marquee_director import engine as E

        encode_calls = []
        ref_node_calls = []

        class FakeVAE:
            def encode(self, img):
                encode_calls.append(tuple(img.shape))
                return torch.full((1, 24, 1, img.shape[1] // 16, img.shape[2] // 16),
                                  float(img.mean().item()))

        def fake_ref_exec(**kwargs):
            ref_node_calls.append(kwargs.get("vae"))
            return [([torch.zeros(1)], {})], {"samples": "lat"}

        def fake_set_values(cond, kv):
            out = []
            for t, d in cond:
                nd = dict(d)
                nd.update(kv)
                out.append((t, nd))
            return out

        fake_vae = FakeVAE()
        img1 = torch.full((1, 64, 64, 3), 0.25)
        img2 = torch.full((1, 64, 64, 3), 0.75)
        cache = {}
        settings = {
            "clip": object(),
            "vae": fake_vae,
            "audio_vae": object(),
            "width": 64,
            "height": 64,
            "ref_image_size": "match",
            "_ref_vae_cache": cache,
        }
        segment = {
            "prompt": "test",
            "length": 22,
            "images": [img1, img2],
            "videos": [],
            "video_audios": [],
            "audios": [],
        }

        with patch.object(E, "MiniMaxH3ReferenceToVideo",
                          types.SimpleNamespace(execute=fake_ref_exec)), \
                patch.object(E, "node_helpers",
                             types.SimpleNamespace(conditioning_set_values=fake_set_values)), \
                patch.dict(os.environ, {"MARQUEE_CACHE_REF_VAE": "1"}):
            pos1, lat1 = E._cached_reference_conditioning(settings, segment)
            pos2, lat2 = E._cached_reference_conditioning(settings, segment)

        self.assertEqual(len(encode_calls), 2, "两段共享 2 张参考图只应 encode 2 次")
        self.assertEqual(ref_node_calls, [None, None], "缓存命中/写入后应传 vae=None 跳过重复 encode")
        self.assertEqual(lat1, {"samples": "lat"})
        self.assertEqual(lat2, {"samples": "lat"})
        refs1 = pos1[0][1]["minimax_refs"]
        refs2 = pos2[0][1]["minimax_refs"]
        self.assertEqual(len(refs1), 2)
        self.assertEqual(len(refs2), 2)
        for a, b in zip(refs1, refs2):
            self.assertEqual(a["kind"], b["kind"])
            self.assertEqual(a["latent_h"], b["latent_h"])
            self.assertEqual(a["latent_w"], b["latent_w"])
            self.assertTrue(torch.equal(a["latent"], b["latent"]))

    def test_passthrough_without_cache_dict(self):
        from marquee_director import engine as E

        seen = []

        def fake_ref_exec(**kwargs):
            seen.append(kwargs.get("vae"))
            return [([torch.zeros(1)], {})], {"samples": "lat"}

        vae = object()
        settings = {
            "clip": object(),
            "vae": vae,
            "audio_vae": object(),
            "width": 64,
            "height": 64,
            "ref_image_size": "match",
        }
        segment = {
            "prompt": "test",
            "length": 22,
            "images": [torch.zeros((1, 64, 64, 3))],
            "videos": [],
            "video_audios": [],
            "audios": [],
        }
        with patch.object(E, "MiniMaxH3ReferenceToVideo",
                          types.SimpleNamespace(execute=fake_ref_exec)):
            E._cached_reference_conditioning(settings, segment)
        self.assertEqual(seen, [vae])


class TestReleaseTeAndVaeRam(unittest.TestCase):
    def test_releases_clip_and_vae_never_dit(self):
        from marquee_director import engine as E

        calls = []

        def make_holder(label, amount):
            def unload(budget):
                calls.append((label, budget))
                return amount
            return types.SimpleNamespace(
                patcher=types.SimpleNamespace(partially_unload_ram=unload))

        clip = make_holder("clip", 10 * 2 ** 30)
        vae = make_holder("vae", 3 * 2 ** 30)
        model = make_holder("dit", 20 * 2 ** 30)

        # Fake decode output tensor [T, H, W, C]
        fake_images = torch.full((6, 32, 32, 3), 0.5)
        fake_audio = {"waveform": torch.zeros(1, 1, 32000), "sample_rate": 32000}

        class _FakeNested:
            is_nested = True
            def unbind(self):
                return (torch.zeros(1, 24, 2, 2, 2), torch.zeros(1, 32, 2, 10))

        fake_samples = _FakeNested()

        def fake_sampler_exec(**kwargs):
            # 在采样启动时刻，clip 和 vae 必须已经释放，而 dit 绝不能被释放
            self.assertIn("clip", [c[0] for c in calls])
            self.assertIn("vae", [c[0] for c in calls])
            self.assertNotIn("dit", [c[0] for c in calls])
            return ({"samples": fake_samples},)

        class _FakeGuider:
            def __init__(self, m):
                self.m = m
            def set_conds(self, pos):
                pass

        settings = {
            "clip": clip,
            "vae": vae,
            "audio_vae": object(),
            "model": model,
            "sampler": object(),
            "sigmas": torch.tensor([1.0, 0.0]),
            "width": 32,
            "height": 32,
            "ref_image_size": "match",
            "handoff_mode": "latent",
        }
        segment = {
            "prompt": "test",
            "length": 6,
            "resolved_seed": 42,
            "images": [],
            "videos": [],
            "video_audios": [],
            "audios": [],
        }

        with patch.dict(os.environ, {"MARQUEE_RELEASE_TE_RAM": "1",
                                     "MARQUEE_STEP_CLOCK": "0"}), \
                patch.object(E, "_cached_reference_conditioning",
                             return_value=([], {"samples": fake_samples})), \
                patch.object(E, "Guider_Basic", _FakeGuider), \
                patch.object(E, "Noise_RandomNoise", lambda s: s), \
                patch.object(E, "SamplerCustomAdvanced",
                             types.SimpleNamespace(execute=fake_sampler_exec)), \
                patch.object(E, "_repair_latent_spikes",
                             side_effect=lambda s, *a: (s, "")), \
                patch.object(E, "_assert_finite_latent"), \
                patch.object(E, "audio_latent_report", return_value=""), \
                patch.object(E, "refine_samples",
                             side_effect=lambda st, s, *a: (s, "")), \
                patch.object(E, "_decode_video", return_value=fake_images), \
                patch.object(E, "vae_decode_audio", return_value=fake_audio), \
                patch.object(E, "_assert_finite_pixels"), \
                patch.object(E, "_assert_no_decoder_color_noise"), \
                patch.object(E, "_dequant_applies", return_value=False), \
                patch.object(E, "_consensus_applies", return_value=True), \
                patch.object(E, "apply_face_refine",
                             side_effect=lambda st, seg, imgs, **kw: (imgs, "")), \
                patch.object(E, "sparse_guard_mod",
                             types.SimpleNamespace(install=lambda *a, **k: False)), \
                patch.object(E, "teacache_mod",
                             types.SimpleNamespace(
                                 wrap=lambda m, st: (m, None),
                                 release=lambda st: None,
                                 counts_note=lambda st: "",
                                 reuse_warning=lambda st: "")):
            E._render_segment_once(settings, segment)

        names = [c[0] for c in calls]
        self.assertEqual(names.count("clip"), 1)
        self.assertEqual(names.count("vae"), 2, "采样前与解码后各释放一次 VAE")
        self.assertNotIn("dit", names, "绝不允许触碰常驻 DiT")


class TestRefClassifyWiredSlots(unittest.TestCase):
    def test_ignores_unwired_empty_slots(self):
        mode_note = _load_director_fn("_ref_classify_mode_note")
        raw = ('[{"slot":1,"kind":"人物","name":"A","mode":"auto"},'
               '{"slot":5,"kind":"","name":"","mode":"auto"},'
               '{"slot":6,"kind":"","name":"","mode":"auto"}]')
        self.assertEqual(mode_note(raw, wired_slots={1: "img"}), "")
        self.assertIn("2 行", mode_note(raw))


if __name__ == "__main__":
    unittest.main(verbosity=2)
