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


if __name__ == "__main__":
    unittest.main(verbosity=2)
