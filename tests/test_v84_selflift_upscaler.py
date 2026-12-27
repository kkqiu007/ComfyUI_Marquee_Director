# -*- coding: utf-8 -*-
"""v84: SelfLift progressive-resolution sampling & native 3D H3 latent upscaler tests."""

import json
import os
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parent.parent
for _p in (str(COMFY_ROOT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from marquee_director.core.refine_spec import (
    REFINE_MODE_POST,
    REFINE_MODE_SELFLIFT,
    resolve_selflift_plan,
)
from marquee_director import refine_nodes as R
from marquee_director import selflift as SL
from marquee_director import session as S


class _FakeModel:
    def __init__(self, tag="M", nested=False):
        self.tag = tag
        self.nested = nested
        self.model = self

    def get_model_object(self, name):
        if name == "model_sampling":
            class _MS:
                @staticmethod
                def noise_scaling(sigma, noise, latent):
                    return latent + sigma * noise

                @staticmethod
                def inverse_noise_scaling(sigma, latent):
                    return latent
            return _MS()
        if name == "latent_format":
            class _LF:
                @staticmethod
                def process_in(x):
                    return x
            return _LF()
        return None

    def process_latent_out(self, x):
        return x

    def clone(self):
        return self


class _FakeNested:
    is_nested = True

    def __init__(self, video, audio):
        self.tensors = (video, audio)

    def unbind(self):
        return self.tensors


class _FakeGuider:
    def __init__(self, model, positive, calls_log):
        self.model = model
        self.positive = positive
        self.calls_log = calls_log

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None,
               callback=None, disable_pbar=False, seed=None):
        vid = latent_image.unbind()[0] if getattr(latent_image, "is_nested", False) else latent_image
        aud = latent_image.unbind()[1] if getattr(latent_image, "is_nested", False) else None
        self.calls_log.append({
            "shape": tuple(vid.shape),
            "sigmas": [float(s) for s in sigmas],
            "has_mask": denoise_mask is not None,
            "seed": seed,
        })
        n_steps = max(0, len(sigmas) - 1)
        x0_v = torch.full_like(vid, 0.25)
        x_v = torch.full_like(vid, 0.50)
        out = _FakeNested(x0_v, aud if aud is not None else None) if aud is not None else x0_v
        state = _FakeNested(x_v, aud if aud is not None else None) if aud is not None else x_v
        for i in range(n_steps):
            if callback is not None:
                callback(i, out, state, n_steps)
        return out


class SelfLiftTests(unittest.TestCase):
    def test_schema_appends_selflift_inputs_and_preserves_post_refine_output(self):
        inputs = R.H3RefineNode.define_schema().inputs
        ids = [i.id for i in inputs]
        self.assertEqual(ids[:10], [
            "sigmas", "refine_model", "passes", "sampler", "seed_mode",
            "refine_seed", "clear_vram", "latent_upscale_model",
            "upscale_width", "upscale_height",
        ])
        self.assertEqual(ids[10:], [
            "refine_mode", "selflift_lowres_scale",
            "selflift_transition_step", "selflift_highres_tiling",
        ])
        for inp in inputs[10:]:
            self.assertTrue(inp.optional, inp.id)

        # post_refine 默认不污染返回字典
        post = R.H3RefineNode.execute(passes=1)[0]
        self.assertNotIn("refine_mode", post)
        self.assertNotIn("selflift_lowres_scale", post)

        # selflift 必须接 upscaler 模型
        with self.assertRaises(ValueError):
            R.H3RefineNode.execute(passes=1, refine_mode=REFINE_MODE_SELFLIFT)

        up = _FakeModel("Up3D")
        sl_out = R.H3RefineNode.execute(
            passes=1,
            latent_upscale_model=up,
            upscale_width=1024,
            upscale_height=576,
            refine_mode=REFINE_MODE_SELFLIFT,
            selflift_lowres_scale=0.625,
            selflift_transition_step=6,
            selflift_highres_tiling="auto",
        )[0]
        self.assertEqual(sl_out["refine_mode"], REFINE_MODE_SELFLIFT)
        self.assertEqual((sl_out["upscale_width"], sl_out["upscale_height"]), (1024, 576))
        self.assertIs(sl_out["latent_upscale_model"], up)

    def test_resolve_selflift_plan_alignment_and_clamping(self):
        up = _FakeModel("Up3D")
        plan = resolve_selflift_plan(
            {
                "refine_mode": REFINE_MODE_SELFLIFT,
                "latent_upscale_model": up,
                "upscale_width": 1024,
                "upscale_height": 576,
                "selflift_lowres_scale": 0.625,
                "selflift_transition_step": 6,
                "selflift_highres_tiling": "auto",
            },
            base_width=800, base_height=448, total_steps=8,
        )
        self.assertEqual((plan["low_w"], plan["low_h"]), (640, 352))
        self.assertEqual((plan["target_w"], plan["target_h"]), (1024, 576))
        self.assertEqual((plan["transition_step"], plan["high_steps"]), (6, 2))

        plan_720 = resolve_selflift_plan(
            {
                "refine_mode": REFINE_MODE_SELFLIFT,
                "latent_upscale_model": up,
                "upscale_width": 1280,
                "upscale_height": 704,
                "selflift_lowres_scale": 0.625,
                "selflift_transition_step": 99,
            },
            base_width=800, base_height=448, total_steps=8,
        )
        self.assertEqual((plan_720["low_w"], plan_720["low_h"]), (800, 448))
        self.assertEqual(plan_720["transition_step"], 7)

        self.assertIsNone(resolve_selflift_plan({"refine_mode": REFINE_MODE_POST}, 800, 448, 8))
        self.assertIsNone(resolve_selflift_plan({"refine_mode": REFINE_MODE_SELFLIFT, "latent_upscale_model": up,
                                                 "upscale_width": 1024, "upscale_height": 576}, 800, 448, 1))

    def test_choose_highres_tiles(self):
        # 1024x576 (64x36 latent -> patch 32x18 = 576/frame), 87 frames = 50,112 tokens (<=54k)
        self.assertEqual(SL.choose_highres_tiles((1, 24, 87, 36, 64), "auto"), 1)
        # 1280x704 (80x44 latent -> patch 40x22 = 880/frame), 87 frames = 76,560 tokens (>54k)
        self.assertEqual(SL.choose_highres_tiles((1, 24, 87, 44, 80), "auto"), 2)
        self.assertEqual(SL.choose_highres_tiles((1, 24, 87, 44, 80), "off"), 1)
        self.assertGreaterEqual(SL.choose_highres_tiles((1, 24, 87, 36, 64), "on"), 2)

    def test_segment_key_tracks_selflift_fields_only_when_active(self):
        seg = {"prompt": "p", "length": 192, "resolved_seed": 7,
               "images": [], "videos": [], "video_audios": [], "audios": []}
        base_settings = {
            "model": _FakeModel("Base"),
            "clip": _FakeModel("Clip"),
            "vae": _FakeModel("Vae"),
            "audio_vae": _FakeModel("AVae"),
            "sampler": types.SimpleNamespace(sampler_function=type("sample_lcm", (), {})),
            "sigmas": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0],
            "width": 800,
            "height": 448,
            "handoff_mode": "latent",
            "ref_image_size": "match",
        }
        k_none = S.segment_key(base_settings, seg, 39, "prev")
        up = _FakeModel("Upscaler3D")
        sl1 = dict(base_settings, refine={
            "refine_mode": "selflift", "latent_upscale_model": up,
            "upscale_width": 1024, "upscale_height": 576,
            "selflift_lowres_scale": 0.625, "selflift_transition_step": 6,
            "selflift_highres_tiling": "auto",
        })
        sl2 = dict(base_settings, refine=dict(sl1["refine"], selflift_transition_step=5))
        sl3 = dict(base_settings, refine=dict(sl1["refine"], upscale_width=1280, upscale_height=704))
        k1 = S.segment_key(sl1, seg, 39, "prev")
        k2 = S.segment_key(sl2, seg, 39, "prev")
        k3 = S.segment_key(sl3, seg, 39, "prev")
        self.assertEqual(len({k_none, k1, k2, k3}), 4)

    def test_progressive_sample_h3_lcm_and_euler_dual_scale_handoff(self):
        for sampler_fn_name in ("sample_lcm", "sample_euler"):
            calls = []
            upscale_calls = []
            continue_shapes = []
            sampler = types.SimpleNamespace(
                sampler_function=type("fn", (), {"__name__": sampler_fn_name})(),
                extra_options={},
            )
            # Use a real callable named sample_lcm / sample_euler
            fn = lambda: None
            fn.__name__ = sampler_fn_name
            sampler.sampler_function = fn

            base_model = _FakeModel("Base")
            settings = {
                "model": base_model,
                "sampler": sampler,
                "sigmas": torch.tensor([1.0, 0.988, 0.973, 0.952, 0.923, 0.878, 0.8, 0.632, 0.0]),
                "width": 800,
                "height": 448,
                "handoff_remask": True,
                "refine": {
                    "refine_mode": "selflift",
                    "latent_upscale_model": _FakeModel("Up3D"),
                    "upscale_width": 1024,
                    "upscale_height": 576,
                    "selflift_lowres_scale": 0.625,
                    "selflift_transition_step": 6,
                    "selflift_highres_tiling": "auto",
                },
            }
            latent = {"samples": _FakeNested(torch.zeros((1, 24, 16, 28, 50)), torch.zeros((1, 32, 2, 40)))}
            start_anchor = {"video_latent": torch.ones((1, 24, 4, 36, 64)), "audio_latent": torch.zeros((1, 32, 2, 10))}

            def _apply_continue(lat, anchor, seam_min_mask=None, seam_release=None):
                v = lat["samples"].unbind()[0]
                a = anchor["video_latent"]
                self.assertEqual(tuple(v.shape[3:]), tuple(a.shape[3:]))
                continue_shapes.append(tuple(v.shape[3:]))
                return dict(lat, noise_mask=torch.ones((1, 1, v.shape[2], v.shape[3], v.shape[4]))), 4, 10

            def _upscale(model, vid, w, h):
                upscale_calls.append((tuple(vid.shape), w, h))
                return torch.full((vid.shape[0], vid.shape[1], vid.shape[2], h // 16, w // 16), 0.75)

            out, note = SL.progressive_sample_h3(
                settings,
                {"resolved_seed": 42},
                [],
                latent,
                start_anchor=start_anchor,
                pin_fn=lambda s, p, l, a, idx: p,
                apply_continue_fn=_apply_continue,
                apply_tail_pin_fn=lambda l, a, **kw: (l, 0),
                upscale_fn=_upscale,
                release_vram_fn=lambda *a, **kw: None,
                release_ram_fn=lambda *a, **kw: None,
                wrap_teacache_fn=lambda m, s: (m, None),
                release_teacache_fn=lambda st: None,
                wrap_stepclock_fn=lambda m, s, **kw: (m, None),
                close_stepclock_fn=lambda st: None,
                remask_install_fn=lambda *a, **kw: (None, None),
                remask_uninstall_fn=lambda m: None,
                prefix_weights_fn=lambda n, seam_min=None, release=None: [0.1] * n,
                guider_factory=lambda m, p: _FakeGuider(m, p, calls),
                noise_factory=lambda sd, ld: (
                    _FakeNested(torch.zeros_like(ld["samples"].unbind()[0]),
                                torch.zeros_like(ld["samples"].unbind()[1]))
                    if getattr(ld["samples"], "is_nested", False)
                    else torch.zeros_like(ld["samples"])
                ),
                preview_factory=lambda m, n: None,
                soft_empty_cache_fn=lambda: None,
            )
            self.assertEqual(len(calls), 2, sampler_fn_name)
            # Stage 1: 640x352 (22x40), 6 steps (7 sigmas)
            self.assertEqual(calls[0]["shape"], (1, 24, 16, 22, 40))
            self.assertEqual(len(calls[0]["sigmas"]), 7)
            # Stage 2: 1024x576 (36x64), 2 steps (3 sigmas)
            self.assertEqual(calls[1]["shape"], (1, 24, 16, 36, 64))
            self.assertEqual(len(calls[1]["sigmas"]), 3)
            self.assertEqual(upscale_calls, [((1, 24, 16, 22, 40), 1024, 576)])
            if sampler_fn_name == "sample_lcm":
                self.assertEqual(continue_shapes, [(22, 40), (36, 64)])
                self.assertTrue(calls[1]["has_mask"])
            else:
                self.assertEqual(continue_shapes, [(22, 40)])
                self.assertFalse(calls[1]["has_mask"])
            self.assertIn("640x352 (6步) → 3D Lift → 1024x576 (2步)", note)
            self.assertEqual(tuple(out.unbind()[0].shape), (1, 24, 16, 36, 64))

    def test_unsupported_sampler_is_rejected(self):
        fn = lambda: None
        fn.__name__ = "sample_res_multistep"
        bad = types.SimpleNamespace(sampler_function=fn, extra_options={})
        with self.assertRaises(ValueError):
            SL.sampler_kind(bad)

    def test_real_upscaler_checkpoint_loads_natively_if_present(self):
        ckpt = Path(r"d:\models\latent_upscale_models\minimax_h3_latent_upscaler_3d_v1_bf16.safetensors")
        if not ckpt.is_file():
            self.skipTest("upscaler checkpoint not present on this machine")
        from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
        import comfy.utils
        sd, _ = comfy.utils.load_torch_file(str(ckpt), safe_load=True, return_metadata=True)
        self.assertIn("in_blocks.0.emb_layers.1.weight", sd)
        self.assertIn("conv_in.weight", sd)
        self.assertIn("in_blocks.1.dwconv.weight", sd)
        self.assertEqual(tuple(sd["conv_in.weight"].shape), (512, 24, 3, 3, 3))
        self.assertIsNotNone(LatentUpscaleModelLoader)

    def test_shipped_selflift_workflow_wiring(self):
        wf_path = ROOT / "workflows" / "h3_director_integrated_dmad_8step_selflift_8gb.json"
        self.assertTrue(wf_path.is_file())
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        by_id = {n["id"]: n for n in wf["nodes"]}
        self.assertIn(760, by_id)
        self.assertIn(761, by_id)
        self.assertEqual(by_id[760]["type"], "LatentUpscaleModelLoader")
        self.assertEqual(by_id[760]["widgets_values"][0],
                         "minimax_h3_latent_upscaler_3d_v1_bf16.safetensors")
        n761 = by_id[761]
        self.assertEqual(n761["type"], "H3Refine")
        self.assertEqual(n761["widgets_values_named"]["refine_mode"], "selflift")
        self.assertEqual(n761["widgets_values_named"]["upscale_width"], 1024)
        self.assertEqual(n761["widgets_values_named"]["upscale_height"], 576)
        self.assertEqual(n761["widgets_values_named"]["selflift_lowres_scale"], 0.625)
        self.assertEqual(n761["widgets_values_named"]["selflift_transition_step"], 5)
        self.assertEqual(n761["widgets_values"][9], 5)
        self.assertEqual(n761["widgets_values_named"]["selflift_highres_tiling"], "auto")
        # Link check: 760 -> 761 (latent_upscale_model), 761 -> 700 (refine)
        dir_ref_inp = next(i for i in by_id[700]["inputs"] if i["name"] == "refine")
        self.assertIsNotNone(dir_ref_inp["link"])
        links_by_id = {l[0]: l for l in wf["links"]}
        l_dir = links_by_id[dir_ref_inp["link"]]
        self.assertEqual((l_dir[1], l_dir[3]), (761, 700))
        ref_up_inp = next(i for i in n761["inputs"] if i["name"] == "latent_upscale_model")
        l_up = links_by_id[ref_up_inp["link"]]
        self.assertEqual((l_up[1], l_up[3]), (760, 761))
        # Sparse attention node #59 uses Spark-Attn 25% gated by min_tokens=36000
        n59 = by_id[59]
        self.assertEqual(n59["type"], "BlockSparseAttention")
        self.assertEqual(n59["widgets_values_named"]["selection"], "spark-attn")
        self.assertEqual(n59["widgets_values_named"]["selection.keep_percent"], 25.0)
        self.assertEqual(n59["widgets_values_named"]["min_tokens"], 36000)
        self.assertEqual(n59["widgets_values_named"]["sink_conditioning"], "exact_kv_and_rows")

    def test_frontend_output_panel_shows_and_edits_selflift(self):
        js = (ROOT / "web" / "js" / "h3_director.js").read_text(encoding="utf-8")
        for token in (
            "function calcSelfLift(",
            "const refineNode =",
            "selflift_transition_step",
            "selflift_highres_tiling",
            "upscale_width",
            "\"SelfLift \"",
        ):
            self.assertIn(token, js)

    def test_stage2_aligns_device_and_dtype_across_streams(self):
        import comfy.utils
        fn = lambda: None
        fn.__name__ = "sample_lcm"
        sampler = types.SimpleNamespace(sampler_function=fn, extra_options={})
        base_model = _FakeModel("Base")
        settings = {
            "model": base_model,
            "sampler": sampler,
            "sigmas": torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2, 0.0]),
            "width": 800,
            "height": 448,
            "handoff_remask": True,
            "refine": {
                "refine_mode": "selflift",
                "latent_upscale_model": _FakeModel("Up3D"),
                "upscale_width": 1024,
                "upscale_height": 576,
                "selflift_lowres_scale": 0.625,
                "selflift_transition_step": 6,
                "selflift_highres_tiling": "auto",
            },
        }
        latent = {"samples": _FakeNested(
            torch.zeros((1, 24, 4, 28, 50), dtype=torch.float32),
            torch.zeros((1, 32, 2, 10), dtype=torch.float32),
        )}
        alt_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        stage2_seen = []

        class _MixedDeviceGuider:
            def __init__(self, model, positive):
                self.idx = 0

            def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None,
                       callback=None, disable_pbar=False, seed=None):
                if len(sigmas) == 7:
                    # Simulate ComfyUI returning Stage 1 x0/state on CUDA fp16
                    vid = torch.zeros((1, 24, 4, 22, 40), device=alt_dev, dtype=torch.float16)
                    aud = torch.zeros((1, 32, 2, 10), device=alt_dev, dtype=torch.float16)
                    out = _FakeNested(vid, aud)
                    callback(5, out, out, 6)
                    return out
                # Stage 2 must be packable with torch.cat (same device & dtype)
                packed, _ = comfy.utils.pack_latents(latent_image.unbind())
                stage2_seen.append((latent_image.unbind()[0].device, latent_image.unbind()[1].device,
                                    latent_image.unbind()[0].dtype, latent_image.unbind()[1].dtype,
                                    tuple(packed.shape)))
                return latent_image

        SL.progressive_sample_h3(
            settings,
            {"resolved_seed": 7},
            [],
            latent,
            pin_fn=lambda s, p, l, a, idx: p,
            apply_continue_fn=lambda l, a, **kw: (l, 0, 0),
            apply_tail_pin_fn=lambda l, a, **kw: (l, 0),
            upscale_fn=lambda m, v, w, h: torch.zeros((1, 24, 4, h // 16, w // 16), device="cpu", dtype=torch.float16),
            release_vram_fn=lambda *a, **kw: None,
            release_ram_fn=lambda *a, **kw: None,
            wrap_teacache_fn=lambda m, s: (m, None),
            release_teacache_fn=lambda st: None,
            wrap_stepclock_fn=lambda m, s, **kw: (m, None),
            close_stepclock_fn=lambda st: None,
            remask_install_fn=lambda *a, **kw: (None, None),
            remask_uninstall_fn=lambda m: None,
            guider_factory=lambda m, p: _MixedDeviceGuider(m, p),
            noise_factory=lambda sd, ld: _FakeNested(
                torch.zeros_like(ld["samples"].unbind()[0]),
                torch.zeros_like(ld["samples"].unbind()[1]),
            ),
            preview_factory=lambda m, n: None,
            soft_empty_cache_fn=lambda: None,
        )
        self.assertEqual(len(stage2_seen), 1)
        vd, ad, vt, at, _ = stage2_seen[0]
        self.assertEqual(vd, ad)
        self.assertEqual(vt, at)
        self.assertEqual(vd.type, "cpu")
        self.assertEqual(vt, torch.float32)

    def test_output_canvas_size_uses_upscaled_dimensions(self):
        from marquee_director.nodes import _output_canvas_size
        base = {"width": 800, "height": 448}
        self.assertEqual(_output_canvas_size(base), (800, 448))
        self.assertEqual(_output_canvas_size(base, torch.zeros((4, 576, 1024, 3))), (1024, 576))
        with_ref = {
            "width": 800, "height": 448,
            "refine": {
                "latent_upscale_model": _FakeModel("Up3D"),
                "upscale_width": 1280, "upscale_height": 704,
            },
        }
        self.assertEqual(_output_canvas_size(with_ref), (1280, 704))

    def test_stepclock_note_record_session_false_does_not_pollute_costmodel(self):
        from marquee_director import stepclock as SC
        SC.reset_session()
        st = SC.StepClockState("SelfLift 低分", total=6)
        st.tokens = 15840
        st.secs = [24.0, 25.0, 24.5]
        msg = SC.note(st, record_session=False)
        self.assertIn("步时 SelfLift 低分", msg)
        self.assertEqual(SC.session_measurements(), [])
        SC.note(st, record_session=True)
        self.assertEqual(len(SC.session_measurements()), 1)
        SC.reset_session()

    def test_costmodel_and_stepclock_include_tail_flag(self):
        from marquee_director import costmodel as CM
        from marquee_director import stepclock as SC

        SC.reset_session()
        lin_with = CM.advice(15840, 5, include_tail=True)
        lin_without = CM.advice(15840, 5, include_tail=False)
        self.assertIn("固定项", lin_with)
        self.assertIn("不含段固定项", lin_without)
        self.assertNotIn("本段总账", lin_without)

        knee_with = CM.advice(50112, 3, include_tail=True)
        knee_without = CM.advice(50112, 3, include_tail=False)
        self.assertNotIn("不含段固定项", knee_with)
        self.assertIn("不含段固定项", knee_without)

        emitted = []
        class _ClockModel(_FakeModel):
            def __init__(self):
                super().__init__("C")
                self.model_options = {}
            def set_model_unet_function_wrapper(self, fn):
                self.model_options["model_function_wrapper"] = fn

        m = _ClockModel()
        patched, st = SC.wrap(m, {"sigmas": [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]},
                              label="SelfLift 低分", emit=emitted.append,
                              include_tail=False)
        self.assertFalse(st.include_tail)
        fake_x = torch.zeros((1, 24, 16, 22, 40))
        patched.model_options["model_function_wrapper"](lambda x, t, **kw: x,
                                                        {"input": fake_x, "timestep": 0.5, "c": {}})
        self.assertTrue(any("不含段固定项" in line for line in emitted), emitted)
        self.assertFalse(any("本段总账" in line for line in emitted), emitted)

    def test_selflift_stage1_omits_tail_and_stage2_symmetrically_remasks_lcm(self):
        fn = lambda: None
        fn.__name__ = "sample_lcm"
        sampler = types.SimpleNamespace(sampler_function=fn, extra_options={})
        base_model = _FakeModel("Base")
        settings = {
            "model": base_model,
            "sampler": sampler,
            "sigmas": torch.tensor([1.0, 0.988, 0.973, 0.952, 0.923, 0.878, 0.8, 0.632, 0.0]),
            "width": 800,
            "height": 448,
            "handoff_remask": True,
            "seam_remask": True,
            "refine": {
                "refine_mode": "selflift",
                "latent_upscale_model": _FakeModel("Up3D"),
                "upscale_width": 1024,
                "upscale_height": 576,
                "selflift_lowres_scale": 0.625,
                "selflift_transition_step": 5,
                "selflift_highres_tiling": "auto",
            },
        }
        latent = {"samples": _FakeNested(torch.zeros((1, 24, 16, 28, 50)), torch.zeros((1, 32, 2, 40)))}
        start_anchor = {"video_latent": torch.ones((1, 24, 4, 36, 64)), "audio_latent": torch.zeros((1, 32, 2, 10))}
        clock_kwargs = []
        remask_installed = []
        remask_uninstalled = []

        def _wrap_clock(m, s, **kw):
            clock_kwargs.append(kw)
            return m, None

        def _remask_install(m, prefix_steps, sigmas, shape, seam_min=None, release=None):
            tag = ("remask", len(remask_installed), prefix_steps, tuple(shape))
            remask_installed.append(tag)
            return tag, None

        def _remask_uninstall(obj):
            if obj is not None:
                remask_uninstalled.append(obj)

        calls = []
        SL.progressive_sample_h3(
            settings,
            {"resolved_seed": 42},
            [],
            latent,
            start_anchor=start_anchor,
            pin_fn=lambda s, p, l, a, idx: p,
            apply_continue_fn=lambda lat, anchor, **kw: (
                dict(lat, noise_mask=torch.ones((1, 1) + tuple(lat["samples"].unbind()[0].shape[2:])),
                     marquee_prefix_steps=4, marquee_continue_seam=0.8, marquee_continue_release=0.1),
                4, 10),
            apply_tail_pin_fn=lambda l, a, **kw: (l, 0),
            upscale_fn=lambda m, v, w, h: torch.zeros((v.shape[0], v.shape[1], v.shape[2], h // 16, w // 16)),
            release_vram_fn=lambda *a, **kw: None,
            release_ram_fn=lambda *a, **kw: None,
            wrap_teacache_fn=lambda m, s: (m, None),
            release_teacache_fn=lambda st: None,
            wrap_stepclock_fn=_wrap_clock,
            close_stepclock_fn=lambda st: None,
            remask_install_fn=_remask_install,
            remask_uninstall_fn=_remask_uninstall,
            guider_factory=lambda m, p: _FakeGuider(m, p, calls),
            noise_factory=lambda sd, ld: _FakeNested(
                torch.zeros_like(ld["samples"].unbind()[0]),
                torch.zeros_like(ld["samples"].unbind()[1]),
            ),
            preview_factory=lambda m, n: None,
            soft_empty_cache_fn=lambda: None,
        )
        self.assertEqual(len(clock_kwargs), 2)
        self.assertIs(clock_kwargs[0].get("include_tail"), False)
        self.assertNotIn("include_tail", clock_kwargs[1])
        self.assertEqual(len(remask_installed), 2)
        self.assertEqual(remask_installed[0][3], (1, 24, 16, 22, 40))
        self.assertEqual(remask_installed[1][3], (1, 24, 16, 36, 64))
        self.assertEqual(remask_uninstalled, remask_installed)

    def test_nodes_execute_prepared_no_use_after_del_and_saves_upscaled_manifest(self):
        import ast
        import tempfile
        from unittest import mock
        from marquee_director import nodes as N

        # 1) AST check: nodes.py must not load `images_out` after `del images_out`
        nodes_path = ROOT / "marquee_director" / "nodes.py"
        tree = ast.parse(nodes_path.read_text(encoding="utf-8"), filename=str(nodes_path))
        hits = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            def scan(stmts, cur_del):
                d = dict(cur_del)
                for s in stmts:
                    if isinstance(s, ast.Delete):
                        for t in s.targets:
                            if isinstance(t, ast.Name):
                                d[t.id] = s.lineno
                    elif isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                        if s.value is not None:
                            for sub in ast.walk(s.value):
                                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in d:
                                    hits.append((node.name, sub.id, d[sub.id], s.lineno))
                        targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                        for t in targets:
                            for sub in ast.walk(t):
                                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                                    d.pop(sub.id, None)
                    elif isinstance(s, ast.If):
                        for sub in ast.walk(s.test):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in d:
                                hits.append((node.name, sub.id, d[sub.id], s.lineno))
                        d1 = scan(s.body, d)
                        d2 = scan(s.orelse, d)
                        for k, v in list(d1.items()) + list(d2.items()):
                            if k not in d:
                                d[k] = v
                    else:
                        for sub in ast.walk(s):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in d:
                                hits.append((node.name, sub.id, d[sub.id], s.lineno))
                return d
            scan(node.body, {})
        self.assertEqual([h for h in hits if h[1] == "images_out"], [])

        # 2) Mocked render path of execute_prepared must finish and write actual 1024x576
        with tempfile.TemporaryDirectory() as tmp:
            saved = {}

            class _FakeSession:
                name = "mock_v1"
                dir = tmp

                @classmethod
                def from_settings(cls, s):
                    return cls()

                def load(self):
                    return None

                def reconcile(self, m):
                    return m

                def cached(self, *a, **kw):
                    return False

                def note_render(self):
                    pass

                def segment_path(self, idx):
                    return os.path.join(tmp, f"seg_{idx + 1:02d}.mp4")

                def tail_path(self, idx):
                    return os.path.join(tmp, f"seg_{idx + 1:02d}.tail.mp4")

                def save(self, recs, extra=None):
                    saved["records"] = recs
                    saved["extra"] = dict(extra or {})

            fake_settings = {
                "model": _FakeModel("Base"),
                "clip": _FakeModel("Clip"),
                "vae": _FakeModel("Vae"),
                "audio_vae": _FakeModel("AVae"),
                "sampler": types.SimpleNamespace(sampler_function=type("sample_lcm", (), {})),
                "sigmas": [1.0, 0.8, 0.0],
                "width": 800,
                "height": 448,
                "handoff_mode": "latent",
                "ref_image_size": "match",
                "session_name": "mock_v1",
            }
            fake_seg = {
                "prompt": "test shot", "length": 4, "handoff": 0,
                "seed": 123, "resolved_seed": 123, "images": [], "videos": [],
                "video_audios": [], "audios": [],
            }
            fake_imgs = torch.zeros((4, 576, 1024, 3))
            fake_audio = {"waveform": torch.zeros((1, 2, 1000)), "sample_rate": 24000}

            with mock.patch.object(N.session_mod, "Session", _FakeSession), \
                 mock.patch.object(N, "render_segment", return_value=(fake_imgs, fake_audio, None)), \
                 mock.patch.object(N.video_io, "save_clip"), \
                 mock.patch.object(N.video_io, "save_latent_tail"), \
                 mock.patch.object(N, "take_tail", return_value=None), \
                 mock.patch.object(N, "latent_tail", return_value=None), \
                 mock.patch.object(N, "latent_signature", return_value=None), \
                 mock.patch.object(N, "tail_signature", return_value=None), \
                 mock.patch.object(N, "free_between_segments"), \
                 mock.patch.object(N, "push_preview"), \
                 mock.patch.object(N.subtitle_qc, "max_attempts", return_value=0), \
                 mock.patch.object(N.dialogue_qc, "mode", return_value=0):
                N.H3RenderSegmentNode.execute_prepared(
                    fake_settings, False, fake_seg, 0, chain_state=None)

            self.assertEqual(saved["extra"]["width"], 1024)
            self.assertEqual(saved["extra"]["height"], 576)

    def test_director_ref_view_helpers_handle_errors_without_nameerror(self):
        from marquee_director import director as D
        # Malformed non-tensor inputs trigger the except fallback calling warn(...)
        self.assertEqual(D._ref_view_boxes(object()), [])
        self.assertEqual(D._character_turnaround_views(object()), [])

    def test_estimate_packed_tokens_and_auto_tiling_prevents_paging_cliff(self):
        # 243f 1024x576 (T=72 -> 41,472 vid tokens) + ~11k cond => ~52.5k <= 64k => tiles=1
        conds_s01 = [(torch.zeros((1, 512, 64)), {
            "minimax_refs": [{"latent": torch.zeros((1, 24, 1, 80, 128))}],  # 2560
        })]
        tiled1, fixed1 = SL.estimate_packed_tokens(
            (1, 24, 72, 36, 64), audio_shape=(1, 32, 2, 405), conds=conds_s01)
        self.assertEqual(tiled1, 41_472)
        self.assertEqual(fixed1, 405 * 2 + 512 + 2560)
        self.assertEqual(SL.choose_highres_tiles(
            (1, 24, 72, 36, 64), "auto", audio_shape=(1, 32, 2, 405), conds=conds_s01), 1)

        # 294f 1024x576 (T=87 -> 50,112 vid) + 12f keyframe (6,912) + 10,920 fixed = 67,944 > 64k => tiles=2
        conds_s02 = [(torch.zeros((1, 1000, 64)), {
            "minimax_keyframes": [{"latent": torch.zeros((1, 24, 12, 36, 64)),
                                   "audio_latent": torch.zeros((1, 32, 2, 65))}],
            "minimax_refs": [
                {"latent": torch.zeros((1, 24, 1, 128, 128))},  # 4096
                {"latent": torch.zeros((1, 24, 1, 128, 128))},  # 4096
                {"latent": torch.zeros((1, 24, 1, 64, 64))},    # 1024
            ],
        })]
        tiled2, fixed2 = SL.estimate_packed_tokens(
            (1, 24, 87, 36, 64), audio_shape=(1, 32, 2, 490), conds=conds_s02)
        self.assertEqual(tiled2, 50_112 + 6_912)
        self.assertGreater(tiled2 + fixed2, SL.AUTO_TOTAL_TOKEN_CEILING)
        self.assertEqual(SL.choose_highres_tiles(
            (1, 24, 87, 36, 64), "auto", audio_shape=(1, 32, 2, 490), conds=conds_s02), 2)
        self.assertEqual(SL.choose_highres_tiles(
            (1, 24, 87, 36, 64), "auto", audio_shape=(1, 32, 2, 490), conds=conds_s02,
            sparse_active=True), 1)
        self.assertEqual(SL.choose_highres_tiles(
            (1, 24, 87, 36, 64), "off", audio_shape=(1, 32, 2, 490), conds=conds_s02), 1)

    def test_active_sparse_attention_detection(self):
        def _model_with_patch(patch):
            def _cb(mp):
                return patch
            class _M:
                def get_callbacks(self, kind, key):
                    return [_cb] if (kind == "on_cleanup" and key == "block_sparse_attention") else []
            return _M()

        spark_patch = types.SimpleNamespace(
            spark_attn=True, vsa=False, topk_ratio=0.25,
            min_tokens=36000, sigma_start=1.0, sigma_end=0.0,
            dense_reason=lambda *a, **kw: None,
        )
        m_spark = _model_with_patch(spark_patch)
        self.assertIsNone(SL._active_sparse_attention(m_spark, 32000))
        self.assertEqual(SL._active_sparse_attention(m_spark, 67944), "spark-attn")

        dense_ctrl = types.SimpleNamespace(
            spark_attn=False, vsa=False, topk_ratio=0.0,
            min_tokens=1 << 20, sigma_start=0.98, sigma_end=0.0,
            dense_reason=lambda *a, **kw: None,
        )
        self.assertIsNone(SL._active_sparse_attention(_model_with_patch(dense_ctrl), 67944))

    def test_tiled_forward_slices_denoise_mask_and_averages_audio(self):
        from unittest import mock

        vid = torch.zeros((1, 24, 4, 16, 32))
        aud = torch.zeros((1, 32, 2, 10))
        dm = torch.linspace(0.0, 1.0, 32).view(1, 1, 1, 1, 32).expand(1, 1, 4, 16, 32).contiguous()
        seen_masks = []

        class _DummyLayout:
            signature = (4, 4, 16, 32, 10)
            segments = [(0, 4, "text"), (4, 24, "audio"), (24, 536, "video")]
            position_ids = torch.zeros((536, 3), dtype=torch.float64)

        def _fake_packed_layout(sig, payload):
            t_len, lt, lh, lw, at = sig
            n_vid = lt * ((lh + 1) // 2) * ((lw + 1) // 2)
            out = _DummyLayout()
            out.signature = sig
            out.segments = [(0, t_len, "text"), (t_len, t_len + at * 2, "audio"),
                            (t_len + at * 2, t_len + at * 2 + n_vid, "video")]
            out.position_ids = torch.zeros((t_len + at * 2 + n_vid, 3), dtype=torch.float64)
            return out

        call_idx = {"n": 0}

        def _fake_exec(streams, timestep, context, transformer_options, minimax_payload=None, **kwargs):
            tile_v, tile_a = streams
            tile_dm = kwargs.get("denoise_mask")
            self.assertIsNotNone(tile_dm)
            self.assertEqual(tuple(tile_dm.shape[-2:]), tuple(tile_v.shape[-2:]))
            seen_masks.append(tuple(tile_dm.shape))
            call_idx["n"] += 1
            return tile_dm.expand_as(tile_v).clone(), torch.full_like(tile_a, float(call_idx["n"]))

        with mock.patch.object(SL, "_packed_layout", side_effect=_fake_packed_layout):
            out_v, out_a = SL._tiled_forward(
                _fake_exec, [vid, aud], torch.tensor([1.0]), torch.zeros((1, 4, 8)), {},
                minimax_payload={"layout": _DummyLayout()}, tile_count=2, denoise_mask=dm,
            )
        self.assertEqual(len(seen_masks), 2)
        self.assertTrue(torch.allclose(out_v, dm.expand_as(vid), atol=1e-5))
        # Tile 1 emitted 1.0, tile 2 emitted 2.0 -> mean must be 1.5
        self.assertTrue(torch.allclose(out_a, torch.full_like(aud, 1.5), atol=1e-5))

    def test_tile_payload_rebuilds_cond_video_latents_with_keyframes_and_refs(self):
        # 复现 v16 S02 崩溃：同时存在 keyframes（续接锚点）与 refs（参考图）时，
        # 分块后 cond_video_latents 必须保持 [切片后的 keyframes..., 未切片的 refs...] 顺序，
        # 且总 patchify 行数必须精确等于 layout 的 ~img_update 行数。
        from comfy.ldm.minimax.model import PackedLayout, patchify_video

        kf_lat = torch.zeros((1, 24, 12, 36, 64))
        ref_lats = [
            torch.zeros((1, 24, 1, 80, 128)),  # 2560
            torch.zeros((1, 24, 1, 80, 128)),  # 2560
            torch.zeros((1, 24, 1, 32, 64)),   # 512
        ]
        keyframes = [{"latent": kf_lat, "resolved_frame_index": 0}]
        refs = [{"kind": "image", "latent": r, "latent_h": r.shape[3], "latent_w": r.shape[4]}
                for r in ref_lats]
        video = torch.zeros((1, 24, 87, 36, 64))
        audio = torch.zeros((1, 32, 2, 490))
        context = torch.zeros((1, 100, 16))
        full_layout = PackedLayout(100, 87, 36, 64, 490, keyframes=keyframes, refs=refs)
        payload = {
            "keyframes": keyframes,
            "refs": refs,
            "cond_video_latents": [kf_lat] + ref_lats,
            "layout": full_layout,
        }
        regions = SL._tile_regions(64, 2)
        self.assertEqual(len(regions), 2)
        for start, end in regions:
            tiled = SL._tile_payload(payload, context, video, audio, axis=4, start=start, end=end)
            cond_rows = sum(patchify_video(z, (1, 2, 2)).shape[0] for z in tiled["cond_video_latents"])
            expected_cond_rows = int((~tiled["layout"].img_update).sum())
            self.assertEqual(cond_rows, expected_cond_rows)
            # First entry is sliced keyframe, remaining entries are untouched refs
            self.assertEqual(int(tiled["cond_video_latents"][0].shape[4]), end - start)
            for idx, orig in enumerate(ref_lats, start=1):
                self.assertIs(tiled["cond_video_latents"][idx], orig)

    def test_stepclock_note_slow_stage_without_session_record_wording(self):
        from marquee_director import stepclock as SC
        SC.reset_session()
        st = SC.StepClockState("SelfLift 高分", total=3)
        st.tokens = 50112  # knee anchor = 80s
        st.secs = [140.0, 200.0, 220.0]
        msg_no_rec = SC.note(st, record_session=False)
        self.assertIn("本阶段不写入全局锚点账", msg_no_rec)
        self.assertNotIn("从现在起按本段实测算账", msg_no_rec)
        msg_rec = SC.note(st, record_session=True)
        self.assertIn("从现在起按本段实测算账", msg_rec)
        SC.reset_session()


if __name__ == "__main__":
    unittest.main(verbosity=2)
