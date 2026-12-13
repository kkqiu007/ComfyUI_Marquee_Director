# -*- coding: utf-8 -*-
"""v21 resume/cache regression: full tensor keys, sampler options, cleanup state.

Runs without ComfyUI or torch installed. Tensor-specific cases are skipped when
torch is unavailable; the cleanup and non-tensor cache cases always run.
"""

import importlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (ROOT, os.path.dirname(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

# Unit-test the two modules without importing nodes.py and its ComfyUI runtime.
try:
    import folder_paths  # noqa: F401
except ImportError:
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: ROOT
    sys.modules["folder_paths"] = folder_paths

# Load isolated copies so this unit test neither imports nodes.py nor replaces the
# real ``marquee_director`` package in a larger pytest run.
TEST_PACKAGE = "_marquee_resume_cache_v21"
package = types.ModuleType(TEST_PACKAGE)
package.__path__ = [os.path.join(ROOT, "marquee_director")]
package.__package__ = TEST_PACKAGE
sys.modules[TEST_PACKAGE] = package

S = importlib.import_module(TEST_PACKAGE + ".session")
C = importlib.import_module(TEST_PACKAGE + ".cleanup")


class _Sampler(object):
    sampler_function = staticmethod(lambda *a, **k: None)
    extra_options = {}


class _Model(object):
    model = None
    patches = {}


def _sample(*args, **kwargs):
    return None


class SamplerOptionTests(unittest.TestCase):
    def test_values_and_insertion_order_change_or_stabilise_digest(self):
        sampler = _Sampler()
        sampler.extra_options = {"cfg": 7.0, "steps": 20}
        baseline = S.sampler_digest(sampler)
        sampler.extra_options = {"steps": 20, "cfg": 7.0}
        self.assertEqual(baseline, S.sampler_digest(sampler))
        sampler.extra_options["cfg"] = 7.5
        self.assertNotEqual(baseline, S.sampler_digest(sampler))

        sampler.extra_options = {"nested": {"a": 1, "b": [2, 3]}}
        nested = S.sampler_digest(sampler)
        sampler.extra_options = {"nested": {"b": [2, 3], "a": 1}}
        self.assertEqual(nested, S.sampler_digest(sampler))
        sampler.extra_options["nested"]["b"][1] = 4
        self.assertNotEqual(nested, S.sampler_digest(sampler))

    def test_same_function_name_in_different_modules_is_distinct(self):
        first, second = _Sampler(), _Sampler()
        _sample.__name__ = _sample.__qualname__ = "sample_impl"
        _sample.__module__ = "samplers.first"
        first.sampler_function = staticmethod(_sample)
        other = types.FunctionType(_sample.__code__, _sample.__globals__,
                                   name="sample_impl")
        other.__qualname__ = "sample_impl"
        other.__module__ = "samplers.second"
        second.sampler_function = staticmethod(other)
        self.assertNotEqual(S.sampler_digest(first), S.sampler_digest(second))

    def test_audio_and_list_digest_contract_is_unchanged(self):
        self.assertEqual(S.digest([1, "x"]),
                         "[" + S.digest(1) + "," + S.digest("x") + "]")
        audio = {"waveform": [1, 2], "sample_rate": 44100}
        self.assertEqual(S.digest(audio),
                         "audio:%s:44100" % S.digest(audio["waveform"]))

    def test_first_segment_still_ignores_anchor_only_options(self):
        settings = {
            "width": 864, "height": 480, "ref_image_size": "max",
            "sigmas": [1.0, 0.5, 0.0], "sampler": _Sampler(),
            "model": _Model(),
        }
        segment = {"prompt": "a wide street", "length": 124,
                   "resolved_seed": 42, "images": [], "videos": [],
                   "video_audios": [], "audios": []}
        baseline = S.segment_key(settings, segment, 1.625, None)
        changed = dict(settings, handoff_mode="pixel", drift_arrest=0.8,
                       seam_remask=True, seam_redraw=0.10,
                       teacache_thresh=0.0)
        self.assertEqual(baseline, S.segment_key(changed, segment, 1.625, None))


class TensorDigestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        cls.torch = torch

    def test_unsampled_frame_change_in_full_tensor_changes_digest(self):
        torch = self.torch
        # 17 frames made the old sampler take indices 0,2,...,16. Frame 15 was
        # invisible. This tensor also crosses the 1M-element CPU chunk boundary.
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                original = torch.zeros((17, 257, 257), dtype=dtype)
                changed = original.clone()
                changed[15, 0, 0] = 1
                self.assertNotEqual(S.digest(original), S.digest(changed))

    def test_shape_dtype_and_noncontiguous_content_are_covered(self):
        torch = self.torch
        base = torch.arange(17 * 4 * 4, dtype=torch.float32).reshape(17, 4, 4)
        view = base.transpose(1, 2)
        self.assertEqual(S.digest(view), S.digest(view.contiguous()))
        self.assertNotEqual(S.digest(base), S.digest(base.reshape(17, 16)))
        self.assertNotEqual(S.digest(base), S.digest(base.half()))


class CleanupStateTests(unittest.TestCase):
    def test_cleanup_keeps_resume_state_and_removes_intermediates(self):
        keep = {
            "seg_01.mp4", "r1.mp4", "seg_01.lufs", "manifest.json",
            "shots.json", "panel.json", "storyboard.json", "seg_01.tail.mp4",
            "seg_01.tail.wav", "seg_01.tail.latent.safetensors",
            "seg_01.sidecars.pending",
            # 分段精确 PCM 是重建/重母带的唯一无损音源，清理必须保留；
            # 但修复备份 ``seg_01.replaced.wav`` 属于中间产物，仍要删掉。
            "seg_01.wav", "seg_01.remastered.wav",
        }
        remove = {
            "seg_01.frames.mkv", "seg_01.replaced.mp4",
            "seg_01.replaced.wav", "seg_01.replaced.mkv",
            "seg_01.tail.mp4.tmp", "manifest.json.tmp", "scratch.tmp",
        }
        with tempfile.TemporaryDirectory(prefix="marquee_cleanup_v21_") as tmp:
            out = os.path.join(tmp, "output")
            store = os.path.join(out, S.ROOT)
            session_dir = os.path.join(store, "r1")
            os.makedirs(session_dir)
            for name in keep | remove:
                with open(os.path.join(session_dir, name), "wb") as fh:
                    fh.write(b"x")
            with open(os.path.join(out, "h3_timeline_1_.png"), "wb") as fh:
                fh.write(b"x")

            fake_common = types.ModuleType(TEST_PACKAGE + ".common")
            fake_common.log = lambda *args, **kwargs: None
            marker = os.path.join(session_dir, "seg_01.sidecars.pending")
            with mock.patch.object(C, "_session_root", return_value=store), \
                    mock.patch.object(C, "_output_root", return_value=out), \
                    mock.patch.dict(sys.modules,
                                    {TEST_PACKAGE + ".common": fake_common}):
                # ★ v66：标记在 = 提交在飞 = force 也不许动这个目录。这一段先钉住
                #   "冻结"，再闭合提交去验老口径，否则 2026-12-13 03:21 那类
                #   "把正在暂存的 *.tmp 扫走"会被当成正常清理放过去。
                frozen = next(item for item in C.preview(force=True)["sessions"]
                              if item["session"] == "r1")
                self.assertFalse(frozen["done"])
                self.assertEqual(frozen["remove"], [])
                self.assertEqual(C.sweep(force=True)["removed"], 0)
                self.assertTrue(os.path.isfile(marker))
                self.assertEqual(set(os.listdir(session_dir)), keep | remove)

                os.remove(marker)          # 提交闭合：seg_01.mp4 与边车同时落定
                preview = C.preview(force=True)
                row = next(item for item in preview["sessions"]
                           if item["session"] == "r1")
                self.assertEqual(set(row["keep"]), keep - {"seg_01.sidecars.pending"})
                self.assertEqual({item["file"] for item in row["remove"]}, remove)
                stats = C.sweep(force=True)

            self.assertEqual(stats["removed"], len(remove))
            self.assertEqual(set(os.listdir(session_dir)),
                             keep - {"seg_01.sidecars.pending"})
            self.assertFalse(os.path.exists(os.path.join(out, "h3_timeline_1_.png")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
