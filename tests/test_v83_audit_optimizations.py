# -*- coding: utf-8 -*-
"""阶段一(P0) + 阶段二(P1) 自查优化回归测试。"""

import ast
import asyncio
import importlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parent.parent
for _p in (str(ROOT), str(COMFY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _write_test_mp4(path, frames_rgb_u8, fps=24):
    h, w = frames_rgb_u8.shape[1], frames_rgb_u8.shape[2]
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "10", "preset": "ultrafast"}
        for arr in frames_rgb_u8:
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


class Stage1And2OptimizationTests(unittest.TestCase):
    def test_dialogue_qc_has_no_inference_mode_or_no_grad(self):
        src = (ROOT / "marquee_director" / "dialogue_qc.py").read_text(encoding="utf-8")
        self.assertNotIn("inference_mode", src)
        self.assertNotIn("no_grad", src)

    def test_routes_async_offload_and_upload_limit(self):
        src = (ROOT / "marquee_director" / "routes.py").read_text(encoding="utf-8")
        self.assertIn("await asyncio.to_thread(_loras_cached)", src)
        self.assertIn("await asyncio.to_thread(_input_images_cached)", src)
        self.assertIn("await asyncio.to_thread(fh.read, pack_mod.ZIP_STREAM_CHUNK)", src)
        self.assertIn("await asyncio.to_thread(pack_mod.purge_exports, keep=name)", src)
        self.assertIn("status=413", src)
        self.assertIn("await asyncio.to_thread(out.write, chunk)", src)
        self.assertNotIn("json.loads(json.dumps(", src)

    def test_pack_max_upload_bytes_defined(self):
        pack = importlib.import_module("marquee_director.pack")
        self.assertGreater(int(pack.MAX_UPLOAD_BYTES), 0)
        self.assertLessEqual(int(pack.MAX_UPLOAD_BYTES), int(pack.MAX_UNCOMPRESSED))

    def test_env_bool_parsing(self):
        env = importlib.import_module("marquee_director.core.env")
        for val, expected in [("1", True), ("true", True), ("YES", True), ("on", True),
                              ("0", False), ("false", False), ("No", False), ("off", False)]:
            with mock.patch.dict(os.environ, {"MARQUEE_TEST_BOOL": val}):
                self.assertIs(env.env_bool("MARQUEE_TEST_BOOL", default=not expected), expected)
        with mock.patch.dict(os.environ, {"MARQUEE_TEST_BOOL": "invalid"}):
            self.assertIs(env.env_bool("MARQUEE_TEST_BOOL", default=True), True)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MARQUEE_TEST_BOOL", None)
            self.assertIs(env.env_bool("MARQUEE_TEST_BOOL", default=False), False)

    def test_frontend_uses_mutation_observer_and_relaxed_fallback_timer(self):
        from _frontend_source import read_frontend_js
        js = read_frontend_js(ROOT)
        self.assertIn("new MutationObserver(", js)
        self.assertIn("syncHiddenAndLayout", js)
        self.assertIn("_hiddenObserver.disconnect()", js)
        self.assertNotIn("}, 500);\n      addCleanup(() => { try { clearInterval(hiddenTimer);", js)

    def test_frontend_esm_imports_and_no_tdz(self):
        import re
        import shutil
        import subprocess
        main_src = (ROOT / "web" / "js" / "h3_director.js").read_text(encoding="utf-8")
        # 1. h3LoadImageWidget 必须被显式导入，且所有 import 的子模块导出名真实存在
        m_imp = re.search(
            r'import\s*\{([^}]*)\}\s*from\s*"\./h3/pack_io\.js";', main_src
        )
        self.assertIsNotNone(m_imp, "缺少 ./h3/pack_io.js 导入")
        imported_pack = {s.strip() for s in m_imp.group(1).split(",") if s.strip()}
        self.assertIn("h3LoadImageWidget", imported_pack)
        self.assertIn("createPackIo", imported_pack)
        # 2. createPackIo 初始化必须在 registerNow() 调用之前，避免 TDZ
        init_pos = main_src.find("} = createPackIo({")
        reg_pos = main_src.find("if (registerNow()) queueSweep();")
        self.assertGreater(init_pos, 0)
        self.assertGreater(reg_pos, init_pos, "createPackIo 初始化晚于 registerNow()，存在 TDZ 风险")
        # 3. 静态检查所有 ./h3/*.js 导入名在对应模块中有 export，且被调用的导出符号已导入
        import_block_end = main_src.find("/* app / api 解析")
        import_header = main_src[:import_block_end]
        for sub in sorted((ROOT / "web" / "js" / "h3").glob("*.js")):
            sub_txt = sub.read_text(encoding="utf-8")
            exported = set(re.findall(
                r"export\s+(?:const|let|var|async\s+function|function)\s+([A-Za-z0-9_$]+)",
                sub_txt,
            ))
            m_sub = re.search(
                rf'import\s*\{{([^}}]*)\}}\s*from\s*"\./h3/{re.escape(sub.name)}";',
                import_header,
            )
            self.assertIsNotNone(m_sub, f"未导入子模块 {sub.name}")
            imp_names = {s.strip() for s in m_sub.group(1).split(",") if s.strip()}
            self.assertTrue(imp_names.issubset(exported), f"{sub.name} 导入了未导出符号: {imp_names - exported}")
            # 确认代码体里调用的 h3LoadImageWidget 已在导入表中
            for sym in exported:
                if sym == "CSS":
                    continue
                if re.search(rf"\b{re.escape(sym)}\s*\(", main_src[import_block_end:]):
                    self.assertIn(sym, imp_names, f"{sub.name} 的函数 {sym} 在主入口被调用但未导入")
        # 4. 用 Node 实际导入 pack_io.js 并验证 h3LoadImageWidget 行为
        node_bin = ROOT.parent.parent / ".venv" / "Lib" / "site-packages" / "comfy_agent_node" / "_bin" / "node.exe"
        node = str(node_bin) if node_bin.is_file() else shutil.which("node")
        if node:
            pack_url = (ROOT / "web" / "js" / "h3" / "pack_io.js").resolve().as_uri()
            script = (
                f'import {{ h3LoadImageWidget }} from "{pack_url}";'
                'const w = { name: "image", value: "a.png" };'
                'const r1 = h3LoadImageWidget({ widgets: [{ name: "seed" }, w] });'
                'const r2 = h3LoadImageWidget({ widgets: [{ name: "seed" }] });'
                'if (r1 !== w || r2 !== null) process.exit(2);'
            )
            res = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr or res.stdout)

    def test_load_clip_include_audio_false_matches_video_and_skips_audio(self):
        vio = importlib.import_module("marquee_director.video_io")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "seg.mp4")
            rng = np.random.default_rng(42)
            frames = rng.integers(0, 255, size=(6, 64, 64, 3), dtype=np.uint8)
            _write_test_mp4(p, frames)

            imgs_only, aud_only = vio.load_clip(p, include_audio=False)
            self.assertIsNone(aud_only)
            self.assertEqual(tuple(imgs_only.shape), (6, 64, 64, 3))

            imgs_full, _ = vio.load_clip(p, include_audio=True)
            self.assertEqual(tuple(imgs_full.shape), (6, 64, 64, 3))
            self.assertLess(float((imgs_only - imgs_full).abs().max()), 1e-5)

            means = vio._stream_rgb_means(p, skip=2, expect_frames=6)
            self.assertEqual(tuple(means.shape), (4, 3))
            expected_means = imgs_only[2:].mean(dim=(1, 2))
            self.assertLess(float((means - expected_means).abs().max()), 1e-4)

    def test_join_calls_frame_count_once_per_segment(self):
        vio = importlib.import_module("marquee_director.video_io")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "seg_01.mp4")
            p2 = os.path.join(tmp, "seg_02.mp4")
            out = os.path.join(tmp, "film.mp4")
            f1 = np.full((8, 64, 64, 3), 100, dtype=np.uint8)
            f2 = np.full((8, 64, 64, 3), 120, dtype=np.uint8)
            _write_test_mp4(p1, f1)
            _write_test_mp4(p2, f2)

            calls = []
            orig_fc = vio.frame_count

            def _counting_fc(path):
                calls.append(path)
                return orig_fc(path)

            with mock.patch.object(vio, "frame_count", side_effect=_counting_fc), \
                 mock.patch.object(vio, "resolve_join_points", side_effect=lambda parts, fps=24: (list(parts), [])):
                vio.join([(p1, 0), (p2, 2)], out, fps=24, stabilize=0.3)

            self.assertEqual(calls.count(p1), 1, f"seg_01 frame_count called {calls.count(p1)} times")
            self.assertEqual(calls.count(p2), 1, f"seg_02 frame_count called {calls.count(p2)} times")
            self.assertTrue(os.path.isfile(out))

    def test_decode_video_consensus_clamps_to_three_passes(self):
        eng_src = (ROOT / "marquee_director" / "engine.py").read_text(encoding="utf-8")
        tree = ast.parse(eng_src)
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_decode_video_consensus"
        )
        fn_src = ast.get_source_segment(eng_src, fn_node)
        seen_sizes = []
        fake_comfy = types.SimpleNamespace(
            model_management=types.SimpleNamespace(soft_empty_cache=lambda: None)
        )
        def _fake_decode(vae, latent):
            sz = vae.first_stage_model.tile_size
            seen_sizes.append(sz)
            val = {256: 0.2, 384: 0.8, 192: 0.5, 512: 0.9}[sz]
            return torch.full((2, 4, 4, 3), val, dtype=torch.float32)

        ns = {
            "torch": torch,
            "comfy": fake_comfy,
            "DECODE_PASSES": 4,
            "DECODE_TILE_SIZES": (256, 384, 192, 512),
            "_decode_with_attention": _fake_decode,
            "log": lambda *args, **kwargs: None,
        }
        exec(compile(fn_src, "engine.py", "exec"), ns)
        vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(tile_size=256))
        out = ns["_decode_video_consensus"](vae, None)
        self.assertEqual(seen_sizes, [256, 384, 192])
        self.assertEqual(vae.first_stage_model.tile_size, 256)
        self.assertAlmostEqual(float(out.mean()), 0.5, places=3)

    def test_dmad_lora_recipe_detection_beats_shared_converted_layout(self):
        eng_src = (ROOT / "marquee_director" / "engine.py").read_text(encoding="utf-8")
        tree = ast.parse(eng_src)
        want_defs = {
            "_sampler_label", "_sampler_name", "_lora_metadata", "_lora_family",
            "_sigmas_match", "_sigma_low_noise_refine", "_fmt_sigmas",
            "_schedule_values", "sampler_recipe_note",
        }
        want_consts = {
            "OFFICIAL_SAMPLER_RECIPES", "LORA_FAMILY_BY_METADATA",
            "RECIPE_BY_LORA_MARKER", "SIGMA_TABLE_TOLERANCE",
        }
        picked = [
            n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in want_defs)
            or (isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in want_consts for t in n.targets))
        ]
        import math
        ns = {"torch": torch, "math": math}
        exec(compile(ast.fix_missing_locations(
            ast.Module(body=picked, type_ignores=[])), "engine.py", "exec"), ns)

        def _settings(sampler_name, sigmas, meta):
            class _M:
                def get_attachment(self, key):
                    return meta if key == "lora_metadata" else None
            s = types.SimpleNamespace(sampler_function=type("sample_" + sampler_name, (), {}))
            return {"model": _M(), "sampler": s, "sigmas": list(sigmas)}

        dmad8_meta = {
            "converted_layout": "comfyui_minimax_h3",
            "model": "DMAD 8-step student of MiniMax-H3 (text-to-audio-video), LoRA on the T2VA transformer",
            "source": "dmad_minimax_h3_8step_full_critic.safetensors",
        }
        dmad8_sigmas = (1.0, 0.988235, 0.972973, 0.952381, 0.923077, 0.878049, 0.8, 0.631579, 0.0)
        self.assertEqual(ns["_lora_family"](_settings("lcm", dmad8_sigmas, dmad8_meta)), "dmad_8step")
        self.assertEqual(ns["sampler_recipe_note"](_settings("lcm", dmad8_sigmas, dmad8_meta)), "")
        bad8 = ns["sampler_recipe_note"](_settings("res_multistep", [1.0, 0.5, 0.0], dmad8_meta))
        self.assertIn("DMAD 8 步蒸馏 LoRA", bad8)
        self.assertNotIn("video_pika_h3_flex_ref2va.json", bad8)

        dmad4_meta = {
            "model": "DMAD 4-step student of MiniMax-H3 (text-to-audio-video), LoRA on the T2VA transformer",
            "source_filename": "dmad_minimax_h3_4step_full_critic.safetensors",
        }
        dmad4_sigmas = (1.0, 0.972973, 0.923077, 0.8, 0.0)
        self.assertEqual(ns["_lora_family"](_settings("lcm", dmad4_sigmas, dmad4_meta)), "dmad_4step")
        self.assertEqual(ns["sampler_recipe_note"](_settings("lcm", dmad4_sigmas, dmad4_meta)), "")

    def test_lighting_stability_note_respects_max_ref_image_size(self):
        eng_src = (ROOT / "marquee_director" / "engine.py").read_text(encoding="utf-8")
        tree = ast.parse(eng_src)
        want_consts = {
            "LIGHTING_DRIFT_LUMA", "LIGHTING_DRIFT_TINT", "LIGHTING_SHARP_SPREAD",
            "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
        }
        picked = [
            n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name == "lighting_stability_note")
            or (isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in want_consts for t in n.targets))
        ]
        ns = {}
        exec(compile(ast.fix_missing_locations(
            ast.Module(body=picked, type_ignores=[])), "engine.py", "exec"), ns)
        metrics = {
            "luma_drift": 30.0, "luma_drift_shot": (0, 20),
            "tint_drift": 0.0, "tint_drift_shot": (0, 20), "tint_range": [1.0, 1.0],
            "sharpness_spread": 1.0, "sharpness_p50": 1.0,
            "sharpness_p05": 1.0, "sharpness_p95": 1.0, "sharpness_shot": (0, 20),
            "shots": 1, "hard_cuts": [],
            "flicker_abs_d2_mean": 0.1, "flicker_abs_d2_p95": 0.2,
            "flicker_share_ge_limit": 0.0,
        }
        note_max = ns["lighting_stability_note"](metrics, ref_image_size="max")
        self.assertNotIn("从 match 换成 max", note_max)
        self.assertIn("已是 max 高清档", note_max)

        note_default = ns["lighting_stability_note"](metrics)
        self.assertIn("从 match 换成 max", note_default)
        self.assertTrue(note_default.endswith("代价是显存与时间）。"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
