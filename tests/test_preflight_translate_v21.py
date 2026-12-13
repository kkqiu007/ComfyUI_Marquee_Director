# -*- coding: utf-8 -*-
"""v21 verified-fix regressions: preflight, API-key handling, CLIP cache, API guard."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "marquee_director"


class StubInput:
    def __init__(self, input_id, **kwargs):
        self.id = input_id
        self.__dict__.update(kwargs)


class TypeIO:
    Input = StubInput
    Output = StubInput


class StubSchema:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class StubNodeOutput:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


def _load(path, name):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


for _name in ("comfy_api", "comfy_api.latest"):
    _module = types.ModuleType(_name)
    _module.__path__ = []
    sys.modules[_name] = _module
_io = types.ModuleType("comfy_api.latest.io")
_io.ComfyNode = type("ComfyNode", (), {})
_io.Schema = StubSchema
_io.NodeOutput = StubNodeOutput
for _name in ("Clip", "String", "Boolean", "Combo", "Int", "Float"):
    setattr(_io, _name, TypeIO())
sys.modules["comfy_api.latest.io"] = _io

_pkg = types.ModuleType("marquee_director")
_pkg.__path__ = [str(PKG)]
sys.modules["marquee_director"] = _pkg
# 不再往 marquee_director.common 门面上打桩：门面已删，而且 core/ 由
# tests/test_layering.py 保证零重型依赖 —— _pkg.__path__ 指向真包目录，
# 让 translate_nodes 直接加载真的 core.log，测的就是生产那条路径。

tn = _load(PKG / "translate_nodes.py", "marquee_director.translate_nodes")
pf = _load(PKG / "preflight.py", "md_preflight_v21")


class PreflightV21Tests(unittest.TestCase):
    def test_required_nodes_match_comfy_0463(self):
        self.assertEqual(
            pf.REQUIRED_CORE_NODES,
            ("MiniMaxH3AddGuide", "MiniMaxH3ReferenceToVideo"),
        )
        self.assertNotIn("MiniMaxH3Generate", pf.REQUIRED_CORE_NODES)
        self.assertNotIn("MiniMaxH3Generate", pf.OPTIONAL_CORE_NODES)
        available = {"MiniMaxH3AddGuide", "MiniMaxH3ReferenceToVideo"}
        result = pf.check_core_nodes(available)
        self.assertEqual(result["status"], pf.OK)
        self.assertNotIn("MiniMaxH3Generate", result["detail"])

    def test_reference_to_video_is_required_and_other_nodes_are_optional(self):
        required = set(pf.REQUIRED_CORE_NODES)
        for missing in required:
            result = pf.check_core_nodes(required - {missing})
            self.assertEqual(result["status"], pf.ERROR)
            self.assertIn(missing, result["detail"])
        for optional in ("MiniMaxH3ImageToVideo", "MiniMaxH3SigmaShift"):
            self.assertIn(optional, pf.OPTIONAL_CORE_NODES)
            self.assertEqual(pf.check_core_nodes(required)["status"], pf.OK)
            self.assertEqual(pf.check_core_nodes(required | {optional})["status"], pf.OK)

    def test_video_and_audio_vae_are_checked_independently(self):
        base = {
            "diffusion_models": ["minimax_h3_fl2va.safetensors"],
            "text_encoders": ["qwen3vl_32b_minimax.safetensors"],
        }
        video = dict(base, vae=["minimax_h3_video_vae_fp16.safetensors"])
        audio = dict(base, vae=["minimax_h3_audio_vae_fp32.safetensors"])
        both = dict(base, vae=video["vae"] + audio["vae"])
        self.assertEqual(pf.check_models(both)["status"], pf.OK)
        video_only = pf.check_models(video)
        audio_only = pf.check_models(audio)
        self.assertEqual(video_only["status"], pf.WARN)
        self.assertIn("H3 音频 VAE", video_only["detail"])
        self.assertEqual(audio_only["status"], pf.WARN)
        self.assertIn("H3 视频 VAE", audio_only["detail"])


class TranslateSchemaTests(unittest.TestCase):
    def test_api_key_env_keeps_legacy_widget_order_with_safe_default(self):
        schema = tn.H3ScriptTranslate.define_schema()
        ids = [item.id for item in schema.inputs]
        by_id = {item.id: item for item in schema.inputs}
        self.assertEqual(ids.index("api_key_env"), ids.index("api_key") + 1)
        env = by_id["api_key_env"]
        self.assertIsInstance(env, StubInput)
        self.assertEqual(env.default, "H3_TRANSLATE_API_KEY")
        self.assertTrue(env.advanced)
        legacy = by_id["api_key"]
        self.assertIn("弃用", legacy.tooltip)
        self.assertIn("分享", legacy.tooltip)
        self.assertIn("JSON", legacy.tooltip)

    def test_execute_default_uses_h3_translate_api_key(self):
        import inspect
        signature = inspect.signature(tn.H3ScriptTranslate.execute)
        self.assertEqual(
            signature.parameters["api_key_env"].default,
            "H3_TRANSLATE_API_KEY",
        )


class ApiKeyResolutionTests(unittest.TestCase):
    def setUp(self):
        self.keys = []
        self.logs = []

        def fake_generate(base_url, model, api_key, *args, **kwargs):
            self.keys.append(api_key)
            return "English translation."

        self.generate_patcher = mock.patch.object(tn, "_api_generate", fake_generate)
        self.generate_patcher.start()
        self.addCleanup(self.generate_patcher.stop)
        self.log_patcher = mock.patch.object(
            tn, "log", lambda *args, **kwargs: self.logs.append(str(args)))
        self.log_patcher.start()
        self.addCleanup(self.log_patcher.stop)
        self.interrupt_patcher = mock.patch.object(tn, "_check_interrupt", lambda: None)
        self.interrupt_patcher.start()
        self.addCleanup(self.interrupt_patcher.stop)

    def execute(self, **kwargs):
        params = dict(
            text="中文剧本",
            model_source="openai_api",
            api_base_url="http://offline.invalid/v1",
            api_model="offline-model",
            api_interval=1,
            api_batch_chars=0,
        )
        params.update(kwargs)
        return tn.H3ScriptTranslate.execute(**params)

    def test_environment_key_is_used_when_legacy_key_is_empty(self):
        with mock.patch.dict(os.environ, {"H3_TRANSLATE_API_KEY": "env-secret"}, clear=True):
            output = self.execute()
        self.assertEqual(self.keys, ["env-secret"])
        self.assertEqual(output.args[0], "English translation.")

    def test_legacy_agnes_environment_remains_a_fallback(self):
        with mock.patch.dict(os.environ, {"AGNES_API_KEY": "legacy-secret"}, clear=True):
            output = self.execute()
        self.assertEqual(self.keys, ["legacy-secret"])
        self.assertEqual(output.args[0], "English translation.")

    def test_explicit_legacy_key_wins_and_still_warns(self):
        with mock.patch.dict(os.environ, {"H3_TRANSLATE_API_KEY": "env-secret"}, clear=True):
            self.execute(api_key="  explicit-secret  ")
        self.assertEqual(self.keys, ["explicit-secret"])
        logged = "\n".join(self.logs)
        self.assertIn("安全告警", logged)
        self.assertIn("已弃用", logged)

    def test_custom_environment_name_and_missing_key_error(self):
        with mock.patch.dict(os.environ, {"CUSTOM_TRANSLATE_KEY": "custom-secret"}, clear=True):
            self.execute(api_key_env="CUSTOM_TRANSLATE_KEY")
        self.assertEqual(self.keys, ["custom-secret"])
        self.keys.clear()
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "H3_TRANSLATE_API_KEY"):
                self.execute()
        self.assertEqual(self.keys, [])


class ClipFingerprintTests(unittest.TestCase):
    @staticmethod
    def fake_clip(model_name):
        return types.SimpleNamespace(model_name=model_name)

    def test_local_fingerprint_changes_with_text_encoder(self):
        common = dict(text="中文", enabled=True, model_source="local")
        first = tn.H3ScriptTranslate.fingerprint_inputs(
            clip=self.fake_clip("encoder-a"), **common)
        same = tn.H3ScriptTranslate.fingerprint_inputs(
            clip=self.fake_clip("encoder-a"), **common)
        changed = tn.H3ScriptTranslate.fingerprint_inputs(
            clip=self.fake_clip("encoder-b"), **common)
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_core_loader_source_identity_is_stable_across_objects(self):
        def loader():
            pass

        def clip(path):
            return types.SimpleNamespace(
                patcher=types.SimpleNamespace(
                    cached_patcher_init=(loader, ([path], None, "boogu", {}))))

        common = dict(text="中文", enabled=True, model_source="local")
        first = tn.H3ScriptTranslate.fingerprint_inputs(
            clip=clip("/models/encoder-a.safetensors"), **common)
        same = tn.H3ScriptTranslate.fingerprint_inputs(
            clip=clip("/models/encoder-a.safetensors"), **common)
        changed = tn.H3ScriptTranslate.fingerprint_inputs(
            clip=clip("/models/encoder-b.safetensors"), **common)
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_replaced_model_file_changes_fingerprint(self):
        def loader():
            pass

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "encoder.safetensors"
            path.write_bytes(b"a")

            def clip():
                return types.SimpleNamespace(
                    patcher=types.SimpleNamespace(
                        cached_patcher_init=(loader, ([str(path)], None, "boogu", {}))))

            common = dict(text="中文", enabled=True, model_source="local")
            before = tn.H3ScriptTranslate.fingerprint_inputs(clip=clip(), **common)
            path.write_bytes(b"replacement weights with a different size")
            after = tn.H3ScriptTranslate.fingerprint_inputs(clip=clip(), **common)
            self.assertNotEqual(before, after)

    def test_api_fingerprint_does_not_depend_on_unused_clip(self):
        common = dict(text="中文", enabled=True, model_source="openai_api")
        self.assertEqual(
            tn.H3ScriptTranslate.fingerprint_inputs(clip=self.fake_clip("a"), **common),
            tn.H3ScriptTranslate.fingerprint_inputs(clip=self.fake_clip("b"), **common),
        )


class FakeResponse:
    def __init__(self, status_code, data=None, headers=None):
        self.status_code = status_code
        self._data = data
        self.headers = headers or {}
        self.text = json.dumps(data, ensure_ascii=False)

    def json(self):
        return self._data


class ApiResponseTests(unittest.TestCase):
    def call(self, response):
        requests = types.SimpleNamespace(
            post=lambda *args, **kwargs: response)
        with mock.patch.dict(sys.modules, {"requests": requests}):
            return tn._api_generate(
                "http://offline.invalid/v1", "offline", "secret", "prompt",
                128, 0.0, 1.0)

    @staticmethod
    def response(content, finish_reason="stop"):
        return {
            "choices": [{
                "message": {"content": content},
                "finish_reason": finish_reason,
            }],
        }

    def test_length_finish_reason_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "截断"):
            self.call(FakeResponse(200, self.response("partial", "length")))

    def test_empty_candidates_and_text_are_rejected(self):
        cases = [
            ({"choices": []}, "空候选"),
            (self.response("   \n"), "空内容"),
            (self.response(None), "空内容"),
            (self.response([]), "空内容"),
        ]
        for data, message in cases:
            with self.subTest(data=data):
                with self.assertRaisesRegex(RuntimeError, message):
                    self.call(FakeResponse(200, data))

    def test_text_part_array_is_accepted(self):
        data = self.response([{"type": "text", "text": "Translated text."}])
        self.assertEqual(self.call(FakeResponse(200, data)), "Translated text.")


class InterruptibleBackoffTests(unittest.TestCase):
    def test_429_retry_uses_small_interruptible_sleeps_without_network(self):
        responses = iter([
            FakeResponse(429, {"error": "rate limited"}, {"Retry-After": "0.25"}),
            FakeResponse(200, ApiResponseTests.response("Translated text.")),
        ])
        requests = types.SimpleNamespace(
            post=lambda *args, **kwargs: next(responses))
        sleeps = []
        checks = []

        with mock.patch.dict(sys.modules, {"requests": requests}), \
                mock.patch.object(tn.time, "sleep", sleeps.append), \
                mock.patch.object(tn, "_check_interrupt", lambda: checks.append(True)):
            result = tn._api_generate(
                "http://offline.invalid/v1", "offline", "secret", "prompt",
                128, 0.0, 1.0)

        self.assertEqual(result, "Translated text.")
        self.assertTrue(sleeps)
        self.assertLessEqual(max(sleeps), tn._INTERRUPT_POLL_SECONDS + 1e-9)
        self.assertAlmostEqual(sum(sleeps), 0.25)
        self.assertGreaterEqual(len(checks), 3)

    def test_interrupt_during_backoff_stops_before_next_request(self):
        sleeps = []
        checks = []

        def interrupt():
            checks.append(True)
            if len(checks) == 3:
                raise RuntimeError("cancelled")

        with mock.patch.object(tn.time, "sleep", sleeps.append), \
                mock.patch.object(tn, "_check_interrupt", interrupt):
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                tn._sleep_interruptible(1.0)
        self.assertEqual(len(sleeps), 2)
        self.assertTrue(all(s <= tn._INTERRUPT_POLL_SECONDS + 1e-9 for s in sleeps))


if __name__ == "__main__":
    unittest.main(verbosity=2)
