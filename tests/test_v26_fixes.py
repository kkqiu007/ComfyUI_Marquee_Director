# -*- coding: utf-8 -*-
"""v26 回归：2026-12-03 第三轮自查修掉的健壮性 / 安全 / 产物完整性问题。

与前几轮一样，每条都对应一个**会静默出错**的路径，不是风格问题：

1. **manifest 被截断成合法 JSON 但不是对象**（``[]`` / ``"x"`` / ``3``）时，
   ``load()`` / ``cached()`` 以前直接 ``.get``，AttributeError 崩在续渲路径上。
2. **跨秒边界的重试用完**：Windows 上 ``os.replace`` 被索引器/杀毒占用会抛
   PermissionError；一次失败就上抛，整段渲染最后一步白费。
3. **名字截断后以 "." 结尾**：``a*59 + "."`` 先 strip 后 cut 会留下 Windows
   不接受的目录名，断点续渲找不到原目录。
4. **pack.json 是合法 JSON 但不是对象**：报成 AttributeError 而不是 PackError。
5. **同一秒导出两次 PACK**：整秒时间戳让第二次覆盖第一次。
6. **``00:12`` 这种不带毫秒的时钟**：旧正则只认 ``00:12.0``，分镜脚本里的
   时间码没被搬进段内坐标系。
7. **文本编码器 prefetch shim 写死三个位置参数**：上游一旦加参数/调用方按
   关键字传参，就在进入 try 之前 TypeError，整条文本编码路径挂掉。
8. **反量化分支抢在共识解码前面**：只解一遍却被判"已受多路保护"，
   ``repair_decoder_patches`` 不跑。分派与修复门必须同源。
9. **拼接失败留下 ``.tmp.mp4``**，且旧成片的边车被先删后发布 —— 发布失败时
   旧成片没了音轨。
10. **清理把 ``seg_01.replaced.wav`` 当精确 PCM 永久保留**，中间产物再也删不掉。
11. **单通道 4-D 帧没有 /255**：uint8 直方图量级 255，阈值按 0..1 定。
12. **路径穿越**：``_find_session`` 接受 ``../../Windows`` / ``C:/Windows``；
    ``Origin: null`` 的跨站 POST 被放行。
13. **硬切段的首帧被上一段 handoff 裁掉 1.6 秒**。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v26_fixes.py
"""
import contextlib
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
TESTS = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT.parent), str(ROOT.parent.parent), str(TESTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    import folder_paths  # noqa: F401
except ImportError:
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(ROOT)
    sys.modules["folder_paths"] = folder_paths

# 复用 v21 的离线桩（_load_defs / _Session / _settings）。
FLOW = importlib.import_module("test_director_flow_v21")

from marquee_director import cleanup as C          # noqa: E402
from marquee_director import continuity as CO     # noqa: E402
from marquee_director import pack as P            # noqa: E402
from marquee_director import prompt_pack as PP    # noqa: E402
from marquee_director import routes as R          # noqa: E402
from marquee_director import session as S         # noqa: E402
from marquee_director import te_prefetch as TE    # noqa: E402
from marquee_director import video_io as VI       # noqa: E402


class SessionRobustnessTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory(prefix="marquee_v26_session_")
        self.addCleanup(holder.cleanup)
        self.tmp = holder.name
        self.sess = S.Session.from_dir(self.tmp)

    def test_load_treats_non_object_json_as_absent(self):
        Path(self.sess.manifest_path).write_text("[]", encoding="utf-8")
        self.assertIsNone(self.sess.load(), "manifest 是 [] 时不该抛 AttributeError")

    def test_cached_rejects_malformed_manifest_without_raising(self):
        self.assertTrue(os.path.exists(self.sess.segment_path(0)) is False)
        Path(self.sess.segment_path(0)).write_bytes(b"x")
        bad_manifests = [
            "not a dict",
            {"segments": "abc"},
            {"segments": {"0": {}}},
            {"segments": [42]},
            {"segments": []},
        ]
        for manifest in bad_manifests:
            self.assertFalse(
                self.sess.cached(manifest, 0, "k", needs_tail=False),
                "坏 manifest 应判不命中：%r" % (manifest,))
        # 正常记录仍要命中，否则上面只是"永远 False"的假通过。
        self.assertTrue(self.sess.cached(
            {"segments": [{"key": "k"}]}, 0, "k", needs_tail=False))

    def test_sanitize_strips_the_dot_that_truncation_exposes(self):
        # 点必须恰好落在第 60 位、后面还有字符：先 strip 后 cut 会把它露在末尾，
        # 先 cut 后 strip 才清得掉。只拿 "a*59+." 测不到旧实现（末尾的点先被 strip）。
        name = S.sanitize("a" * 59 + "." + "b" * 10)
        self.assertLessEqual(len(name), 60)
        self.assertFalse(name.endswith("."), "截断后又以 '.' 结尾：%r" % name)
        self.assertFalse(name.endswith("_"), "截断后又以 '_' 结尾：%r" % name)

    def test_save_retries_a_transient_replace_permission_error(self):
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(1)
            if len(calls) < 3:
                raise PermissionError("sharing violation")
            return real_replace(src, dst)

        with mock.patch.object(S.os, "replace", side_effect=flaky), \
                mock.patch.object(S.time, "sleep", lambda _s: None):
            data = self.sess.save([{"index": 0}])
        self.assertEqual(data["segments"], [{"index": 0}])
        self.assertEqual(len(calls), 3)
        self.assertTrue(os.path.exists(self.sess.manifest_path))

    def test_save_cleans_its_temp_file_when_replace_never_succeeds(self):
        with mock.patch.object(S.os, "replace",
                               side_effect=PermissionError("locked")), \
                mock.patch.object(S.time, "sleep", lambda _s: None):
            with self.assertRaises(PermissionError):
                self.sess.save([])
        self.assertFalse(os.path.exists(self.sess.manifest_path + ".tmp"),
                         "重试彻底失败后还留着 manifest.json.tmp")


class PackRobustnessTests(unittest.TestCase):
    def test_pack_json_that_is_not_an_object_is_a_pack_error(self):
        with tempfile.TemporaryDirectory(prefix="marquee_v26_pack_") as tmp:
            root = Path(tmp)
            (root / P.META_NAME).write_text("[]", encoding="utf-8")
            (root / P.STORYBOARD_NAME).write_text("{}", encoding="utf-8")
            with self.assertRaises(P.PackError):
                P._assemble_pack(root)

    def test_two_exports_inside_one_second_get_distinct_names(self):
        with tempfile.TemporaryDirectory(prefix="marquee_v26_export_") as tmp:
            base = Path(tmp)
            export = base / "export"
            input_dir = base / "input"
            export.mkdir()
            input_dir.mkdir()
            # 同一秒内的两个不同时刻（纳秒）：旧实现会把 10**9 和 10**9+500
            # 截成同一个整秒，第二个 zip 覆盖第一个。
            stamps = [10 ** 9, 10 ** 9 + 500]
            with mock.patch.object(P, "_export_root", return_value=export), \
                    mock.patch.object(P, "_input_root", return_value=input_dir), \
                    mock.patch.object(P, "purge_exports", return_value=0), \
                    mock.patch.object(P.time, "time_ns", side_effect=stamps):
                first = P.build_pack(meta={"script_name": "s"}, storyboard="{}")
                second = P.build_pack(meta={"script_name": "s"}, storyboard="{}")
        self.assertNotEqual(first.name, second.name,
                            "同一秒导出的两个 PACK 撞名了")


class PromptPackClockTests(unittest.TestCase):
    def test_clock_without_milliseconds_is_retimed(self):
        self.assertEqual(PP._retime_line("cue 00:12 now", 0.0, 20.0, 0.0),
                         "cue 00:12.000 now",
                         "不带毫秒的 00:12 没被搬进段内坐标系")

    def test_out_of_segment_clock_is_clamped(self):
        self.assertEqual(PP._retime_line("00:30", 0.0, 20.0, 0.0),
                         "00:20.000")


class TePrefetchTests(unittest.TestCase):
    def test_only_restores_a_gate_the_config_wanted(self):
        gated = TE._GATED_SOURCES[0]
        self.assertFalse(TE.should_restore(True, True, gated), "flag 已开就别再动")
        self.assertFalse(TE.should_restore(False, False, gated),
                         "config 不想要 prefetch 是决定，不是事故")
        self.assertFalse(TE.should_restore(False, True, "comfy/other.py"),
                         "只该动两个带 gate 的文本编码器文件")
        self.assertTrue(TE.should_restore(False, True, gated))
        self.assertTrue(TE.should_restore(
            False, True, gated.replace("/", "\\")), "Windows 反斜杠路径也要认")

    def test_installed_wrapper_accepts_keyword_arguments(self):
        if not TE.install():
            self.skipTest("comfy.model_prefetch 不可用")
        import torch
        import comfy.model_prefetch as mp
        # 上游签名是 (queue, device, transformer_options)；旧 shim 写死三个
        # 位置参数，关键字调用会在进入 try 之前 TypeError。
        result = mp.make_prefetch_queue(
            queue=[], device=torch.device("cpu"),
            transformer_options={"prefetch_dynamic_vbars": False})
        self.assertIsNone(result)


class EngineDequantGateTests(unittest.TestCase):
    """反量化路径是实验开关，但"开了它就更需要补丁兜底"。"""

    def _load(self, extra=None):
        ns = {"os": os, "torch": importlib.import_module("torch"),
              "log": lambda *a, **k: None,
              "DECODE_PASSES": 3, "DECODE_TILE_SIZES": (256, 384, 192),
              "DECODE_CONSENSUS_MIN_PIXELS": 300_000}
        ns.update(extra or {})
        FLOW._load_defs(SOURCE / "engine.py",
                        {"_decode_pixels", "_consensus_applies",
                         "_dequant_applies", "_decode_video"}, ns)
        return ns

    @staticmethod
    def _vae(kind):
        return types.SimpleNamespace(
            device=types.SimpleNamespace(type=kind),
            first_stage_model=types.SimpleNamespace(vae_ratio=16, tile_size=256))

    @contextlib.contextmanager
    def _env(self, value):
        old = os.environ.pop("MARQUEE_VAE_DEQUANT", None)
        try:
            if value is not None:
                os.environ["MARQUEE_VAE_DEQUANT"] = value
            yield
        finally:
            os.environ.pop("MARQUEE_VAE_DEQUANT", None)
            if old is not None:
                os.environ["MARQUEE_VAE_DEQUANT"] = old

    def test_dequant_needs_cuda_env_and_a_big_canvas(self):
        ns = self._load()
        # ★ 480x608 = 291,840 px：真低于共识门槛 300k（480x640 = 307,200 px 在
        #   12-02 门槛 320k→300k 之后**高于**门槛，反量化分支照走 —— 那是设计，
        #   不是回归；这条矩阵验的是"开关/设备/画幅"三条件本身）。
        small = types.SimpleNamespace(shape=(1, 24, 1, 30, 38))   # 480x608
        big = types.SimpleNamespace(shape=(1, 24, 1, 30, 54))     # 480x864
        cases = [
            ("cpu", None, big, False),
            ("cpu", "1", big, False),      # 开关打开也不能在 CPU 上反量化
            ("cuda", "0", big, False),
            ("cuda", "1", small, False),
            ("cuda", "1", big, True),
        ]
        for kind, env, latent, expected in cases:
            with self._env(env):
                self.assertEqual(ns["_dequant_applies"](self._vae(kind), latent),
                                 expected, (kind, env, latent.shape))

    def test_dequant_branch_wins_over_consensus_so_the_repair_gate_runs(self):
        ns = {"os": os, "torch": importlib.import_module("torch"),
              "log": lambda *a, **k: None,
              "DECODE_PASSES": 3, "DECODE_TILE_SIZES": (256, 384, 192),
              "DECODE_CONSENSUS_MIN_PIXELS": 300_000,
              "_dequant_applies": lambda vae, latent: True,
              "_consensus_applies": lambda vae, latent: True,
              "_decode_video_gpu_unquantized": lambda vae, latent: "dequant",
              "_decode_video_consensus": lambda vae, latent: "consensus",
              "_decode_with_attention": lambda vae, latent: "native"}
        FLOW._load_defs(SOURCE / "engine.py", {"_decode_video"}, ns)
        self.assertEqual(ns["_decode_video"](None, None), "dequant")


def _images(seed=7, frames=4, height=32, width=48):
    import torch
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(frames, height, width, 3, generator=generator)


def _audio(seed=9, samples=4096, rate=32000):
    import torch
    generator = torch.Generator().manual_seed(seed)
    return {"waveform": torch.rand(1, 1, samples, generator=generator) * 0.2 - 0.1,
            "sample_rate": rate}


class JoinAtomicityTests(unittest.TestCase):
    def test_failed_join_keeps_the_old_film_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory(prefix="marquee_v26_join_") as tmp:
            clip = os.path.join(tmp, "seg_01.mp4")
            VI.save_clip(clip, _images(), _audio(), fps=8, master_audio=False)
            out = os.path.join(tmp, "film.mp4")
            wav, lufs = VI._wav_path(out), VI._lufs_path(out)
            Path(out).write_bytes(b"old film")
            Path(wav).write_bytes(b"old wav")
            Path(lufs).write_text("-16.0", encoding="ascii")

            def half_write_then_fail(path, images, audio, fps=8, crf=None, **kw):
                Path(path).write_bytes(b"half encoded")
                raise RuntimeError("encoder died")

            with mock.patch.object(VI, "_save_h264",
                                   side_effect=half_write_then_fail):
                with self.assertRaises(RuntimeError):
                    VI.join([(clip, 0)], out, fps=8)

            self.assertEqual(Path(out).read_bytes(), b"old film",
                             "发布失败不该动到旧成片")
            self.assertTrue(os.path.exists(wav), "发布失败却先删了旧成片的 WAV")
            self.assertTrue(os.path.exists(lufs), "发布失败却先删了旧成片的 .lufs")
            leftovers = [p.name for p in Path(tmp).glob("*.tmp*")]
            self.assertEqual(leftovers, [], "失败后留下了临时文件：%s" % leftovers)


class CleanupKeepTests(unittest.TestCase):
    def test_precise_pcm_is_kept_but_repair_backups_are_not(self):
        for name in ("seg_01.wav", "seg_12.remastered.wav", "seg_01.tail.wav"):
            self.assertTrue(C._is_keep(name, "r1"), "精确 PCM 被清理掉了：%s" % name)
        for name in ("seg_01.replaced.wav", "seg_01.replaced.mp4",
                     "seg_01.frames.mkv"):
            self.assertFalse(C._is_keep(name, "r1"),
                             "中间产物被当成交付物保留：%s" % name)


class ContinuityLumaTests(unittest.TestCase):
    def test_single_channel_frames_are_normalised_like_rgb(self):
        uint8 = np.full((2, 4, 4, 1), 128, dtype=np.uint8)
        out = CO._as_luma(uint8)
        self.assertEqual(out.shape, (2, 4, 4))
        self.assertTrue(np.allclose(out, 128 / 255.0, atol=1e-6),
                        "uint8 单通道没除 255：%r" % float(out.max()))
        floats = np.full((1, 4, 4, 1), 200.0, dtype=np.float32)
        self.assertTrue(np.allclose(CO._as_luma(floats), 200 / 255.0, atol=1e-6),
                        "0..255 的浮点单通道没除 255")


class RoutesSecurityTests(unittest.TestCase):
    @staticmethod
    def _request(origin, host="127.0.0.1:8188"):
        headers = {} if origin is None else {"Origin": origin}
        return types.SimpleNamespace(headers=headers, host=host)

    def test_null_origin_is_rejected_like_cross_site(self):
        self.assertTrue(R._cross_site(self._request("null")),
                        "Origin: null 来自 file:// / 沙箱页面，必须拒")
        self.assertTrue(R._cross_site(self._request("http://evil.example")))
        self.assertFalse(R._cross_site(self._request(None)),
                         "不带 Origin 的本地脚本仍要可用")
        self.assertFalse(R._cross_site(self._request("http://127.0.0.1:8188")))

    def test_session_lookup_never_escapes_its_root(self):
        with tempfile.TemporaryDirectory(prefix="marquee_v26_routes_") as root:
            good = os.path.join(root, "r1")
            os.makedirs(good)
            Path(good, "seg_01.mp4").write_bytes(b"x")
            with mock.patch.object(R, "_session_dirs", return_value=[root]):
                self.assertEqual(R._find_session("r1"), good)
                for bad in ("../../Windows", "..", "C:/Windows",
                            "C:\\Windows", "..\\..\\Windows"):
                    self.assertIsNone(R._find_session(bad),
                                      "越界名字解析出了目录：%r" % bad)


class JoinPartsHardCutTests(unittest.TestCase):
    def _namespace(self, tail_skip=7):
        # ``_join_parts`` 现在只是 ``core.join_plan`` 的薄封装，所以这里把封装和
        # 它要用的尾巴探针一起取出来，口径本体用**真模块**：这两条用例测的因此
        # 是"导演台拼出来的东西"，而不是某个副本。
        from marquee_director.core import join_plan
        ns = {"os": os, "join_plan": join_plan,
              "_tail_skip_frames": lambda directory, index: tail_skip}
        FLOW._load_defs(SOURCE / "director.py",
                        {"_join_parts", "_join_tail_probe"}, ns)
        return ns

    def test_hard_cut_segment_keeps_its_own_opening(self):
        with tempfile.TemporaryDirectory(prefix="marquee_v26_parts_") as tmp:
            for name in ("seg_01.mp4", "seg_02.mp4", "seg_03.mp4"):
                Path(tmp, name).write_bytes(b"x")
            chain = {"dir": tmp, "segments": [
                {"file": "seg_01.mp4", "handoff": 39},
                {"file": "seg_02.mp4", "handoff": 39, "hard_cut": True},
                {"file": "seg_03.mp4", "handoff": 20},
            ]}
            parts = self._namespace()["_join_parts"](chain)
        # 第 1 段（索引 1）是硬切：它的开头不该被上一段 handoff 裁掉。
        # 第 2 段（索引 2）不是硬切，仍按**上一段记录**的 handoff 裁 39 帧。
        self.assertEqual([skip for _path, skip in parts], [0, 0, 39],
                         "硬切段仍被上一段 handoff 裁掉了开头")

    def test_tail_fallback_still_uses_the_previous_record(self):
        with tempfile.TemporaryDirectory(prefix="marquee_v26_parts_") as tmp:
            for name in ("seg_01.mp4", "seg_02.mp4"):
                Path(tmp, name).write_bytes(b"x")
            chain = {"dir": tmp, "segments": [
                {"file": "seg_01.mp4", "handoff": 0, "has_tail": True},
                {"file": "seg_02.mp4", "handoff": 0},
            ]}
            parts = self._namespace(tail_skip=7)["_join_parts"](chain)
        self.assertEqual([skip for _path, skip in parts], [0, 7])


if __name__ == "__main__":
    unittest.main(verbosity=2)
