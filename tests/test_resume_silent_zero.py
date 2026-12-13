# -*- coding: utf-8 -*-
"""断点续渲里**「读不出来」被当成「读出来是 0/没有」**的那一类（第 7 轮）。

委派审计（session.py / frames_cache.py / h3/*）复核后确认的 6 条，共同形状是：
探测/解析失败走了一条和「成功且读数为 0」无法区分的路径。落在续渲上，代价是
下面三种之一，全都比「重渲一段」贵：

  ① manifest 读不动 → 调用方以为「这个会话一段没渲」→ 整条链重烧，且**零输出**；
  ② 段长/交接窗探失败记 0 → 成片少一段（``join_plan`` 按 length 求和），
     或每个接缝重播 ~39 帧（``seam_skip`` 拿到 0 就一帧不裁）；
  ③ 补齐记录没有 fps → 同一行报告里两个时钟（``seconds`` 那格是 0.0，
     ``handoff`` 那格用常量除）。

另有两条同类但住在别处：signature 残缺时 ``payload["mean"]`` 的 KeyError（崩在续渲
进行到那一段的**那一刻**），以及 ``segments[index]`` 按列表位置取一条**自带段号**的
列表 —— 位置与段号分叉时，隔壁段的记录被当成本段命中。

跑法（离线，用 ComfyUI 的 python）::

    python tests/test_resume_silent_zero.py
"""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT.parent), str(ROOT.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import folder_paths  # noqa: F401
except ImportError:
    _fp = types.ModuleType("folder_paths")
    _fp.get_output_directory = lambda: str(ROOT)
    sys.modules["folder_paths"] = _fp

import torch                                          # noqa: E402

from marquee_director import session as S            # noqa: E402
from marquee_director.core.grid import FPS           # noqa: E402
from marquee_director.h3 import tensors as T         # noqa: E402
from marquee_director.h3 import vram as V            # noqa: E402

SESSION_SRC = (ROOT / "marquee_director" / "session.py").read_text(encoding="utf-8")
VRAM_SRC = (ROOT / "marquee_director" / "h3" / "vram.py").read_text(encoding="utf-8")
TENSORS_SRC = (ROOT / "marquee_director" / "h3" / "tensors.py").read_text(encoding="utf-8")


def _touch(path, size=1):
    with open(path, "wb") as fh:
        fh.write(b"\0" * size)


class SessionCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sess = S.Session.from_dir(self._tmp.name)

    def write_manifest(self, text):
        with open(self.sess.manifest_path, "w", encoding="utf-8") as fh:
            fh.write(text)


class TestManifestReads(SessionCase):
    """①：坏账本必须出声，「真没渲过」才许静默。"""

    def test_missing_manifest_stays_silent(self):
        with mock.patch.object(S, "warn") as w:
            self.assertIsNone(self.sess.load())
        w.assert_not_called()

    def test_truncated_manifest_warns(self):
        self.write_manifest('{"version": 2, "segments": [{"index": 0}')
        with mock.patch.object(S, "warn") as w:
            self.assertIsNone(self.sess.load())
        self.assertTrue(w.called, "截断的 JSON 不能静默等于「没渲过」")
        self.assertIn("manifest", w.call_args[0][0])

    def test_non_object_manifest_warns(self):
        self.write_manifest("[]")
        with mock.patch.object(S, "warn") as w:
            self.assertIsNone(self.sess.load())
        self.assertTrue(w.called, "合法但不是对象的账本同样要出声")

    def test_wrong_version_warns(self):
        self.write_manifest('{"version": 99, "segments": []}')
        with mock.patch.object(S, "warn") as w:
            self.assertIsNone(self.sess.load())
        self.assertTrue(w.called, "版本不认不能悄悄当成新会话")

    def test_locked_manifest_warns(self):
        # 杀毒/索引器扫到 → PermissionError，是 OSError 的一种，以前和「没有文件」同路。
        self.write_manifest('{"version": 2, "segments": []}')
        with mock.patch("builtins.open", side_effect=PermissionError(13, "busy")):
            with mock.patch.object(S, "warn") as w:
                self.assertIsNone(self.sess.load())
        self.assertTrue(w.called, "文件读不动要说，不能报「没渲过」")


class TestRecoveredRecords(unittest.TestCase):
    """②③：补齐记录里的每个数，要么是量出来的，要么写明没量出来。"""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sess = S.Session.from_dir(self._tmp.name)
        for i in range(2):
            _touch(self.sess.segment_path(i))
            _touch(self.sess.tail_path(i))
        # 采纳前的 OCR 扫描不是本文件的话题（三态由 v29 / 第 7 轮别的用例钉）。
        from marquee_director import subtitle_qc
        for name, target in (("scan", subtitle_qc), ("warn", S)):
            patcher = mock.patch.object(target, name,
                                        (lambda *a, **k: []) if name == "scan"
                                        else (lambda *a, **k: None))
            patcher.start()
            self.addCleanup(patcher.stop)

    def reconcile(self, length=294, tail=39, manifest=None):
        with mock.patch.object(self.sess, "probe_segment_frames",
                               return_value=length), \
             mock.patch.object(self.sess, "probe_tail_frames",
                               return_value=tail):
            return self.sess.reconcile(manifest if manifest is not None
                                       else {"segments": []})

    def test_seconds_use_the_same_clock_as_the_report(self):
        """③：合成 manifest 没有 fps 时，``seconds`` 不能算成 0.0。"""
        for rec in self.reconcile()["segments"]:
            self.assertGreater(rec["seconds"], 0.0, "294 帧不可能是 0 秒")
            self.assertEqual(rec["seconds"], round(rec["length"] / float(FPS), 3),
                             "补齐记录的秒数必须和 handoff 那行同一个时钟")

    def test_probe_failure_is_unknown_not_zero(self):
        """②：探测探不出 → unknown 标记，而不是一个会被求和的 0。"""
        rec = self.reconcile(length=None, tail=None)["segments"][0]
        self.assertTrue(rec["length_unknown"], "没测到必须记成没测到")
        self.assertTrue(rec["tail_unknown"])
        self.assertFalse(self.sess.cached(
            {"segments": [rec]}, 0, "k", True, render_id=rec["render"]),
            "长度未知的补齐记录不能算命中，否则成片少一段")

    def test_unknown_tail_only_blocks_when_tail_needed(self):
        rec = self.reconcile(length=294, tail=None)["segments"][0]
        self.assertFalse(rec["length_unknown"])
        self.assertTrue(rec["tail_unknown"])
        man = {"segments": [rec]}
        self.assertFalse(self.sess.cached(man, 0, "k", True, render_id=rec["render"]),
                         "接缝要用尾锚而窗宽没测到 → 一帧不裁，每个接口重播段首")
        self.assertTrue(self.sess.cached(man, 0, "k", False, render_id=rec["render"]),
                        "本段不需要尾锚时，不该因为尾锚没测到白烧一段")

    def test_known_probe_leaves_records_clean(self):
        rec = self.reconcile()["segments"][0]
        self.assertFalse(rec["length_unknown"])
        self.assertFalse(rec["tail_unknown"])
        self.assertTrue(rec["recovered"])


class TestRecordLookup(SessionCase):
    """按**段号**找记录，不按列表位置。"""

    def test_positionally_shifted_manifest_does_not_match_the_neighbour(self):
        # nodes.py:1312 的 records[:index] + [record] 能留下这种列表：位置 0 是第 1 段。
        man = {"segments": [{"index": 1, "key": "k1", "length": 100,
                             "recovered": True, "render": "r"}]}
        _touch(self.sess.segment_path(0))
        self.assertFalse(self.sess.cached(man, 0, "anything", False, render_id="r"),
                         "第 1 段的记录不能顶第 0 段命中")

    def test_record_found_even_when_out_of_order(self):
        man = {"segments": [{"index": 1, "key": "k1"}, {"index": 0, "key": "k0"}]}
        _touch(self.sess.segment_path(0))
        self.assertTrue(self.sess.cached(man, 0, "k0", False))
        self.assertFalse(self.sess.cached(man, 0, "k1", False))

    def test_untyped_list_still_falls_back_to_position(self):
        # 老账本不带 index：退回位置取，行为与升级前一致。
        man = {"segments": [{"key": "k0"}]}
        _touch(self.sess.segment_path(0))
        self.assertTrue(self.sess.cached(man, 0, "k0", False))

    def test_corrupt_index_values_do_not_crash(self):
        for raw in (None, "x", 1.5):
            man = {"segments": [{"index": raw, "key": "k"}]}
            _touch(self.sess.segment_path(0))
            try:
                self.sess.cached(man, 0, "k", False)
            except (TypeError, ValueError) as exc:
                self.fail("index=%r 不该把续渲崩掉：%s" % (raw, exc))

    def test_no_positional_guessing_in_the_cache_gate(self):
        self.assertIn("_record_at(segments, index)", SESSION_SRC,
                      "命中判断必须走段号查表，``segments[index]`` 的回潮要在这里拦住")

    def test_director_answers_with_the_same_rule(self):
        """面板的"能不能复用"和引擎的 ``cached`` 必须同口径（director.py:775 的规矩）。"""
        director_src = (ROOT / "marquee_director" / "director.py").read_text(
            encoding="utf-8")
        self.assertIn("length_unknown", director_src,
                      "补齐记录长度未测：cached 已判不命中，面板却还说可以复用")


class TestReconcileRobust(SessionCase):
    def test_bad_index_in_manifest_does_not_break_reconcile(self):
        _touch(self.sess.segment_path(0))
        man = {"segments": [{"index": None, "key": "k"}]}
        with mock.patch.object(self.sess, "probe_segment_frames", return_value=100), \
             mock.patch.object(self.sess, "probe_tail_frames", return_value=0), \
             mock.patch("marquee_director.subtitle_qc.scan", return_value=[]), \
             mock.patch.object(S, "warn"):
            out = self.sess.reconcile(man)
        # index 读不出来时按位置认（与升级前一致）：第 0 段已被记录，不该再补一条。
        self.assertEqual(len(out["segments"]), 1)


class TestSignature(unittest.TestCase):
    def test_incomplete_signature_returns_none_not_keyerror(self):
        for rec in ({"signature": {"mean": [1, 2]}},
                    {"signature": {"std": [1, 2]}},
                    {"signature": {"mean": [], "std": []}},
                    {"signature": "x"},
                    {"signature": []},
                    {"signature": None},
                    {}):
            with mock.patch.object(S, "warn"):
                try:
                    self.assertIsNone(S.signature_from_record(rec),
                                      "%r 该是「没有参考值」" % (rec,))
                except (KeyError, TypeError, ValueError) as exc:
                    self.fail("signature=%r 崩在续渲半路：%s" % (rec, exc))

    def test_complete_signature_still_round_trips(self):
        sig = S.signature_from_record(
            {"signature": {"mean": [1.0] * 24, "std": [2.0] * 24}})
        self.assertEqual(len(sig["mean"]), 24)
        self.assertEqual(len(sig["std"]), 24)


class TestAudioAndVram(unittest.TestCase):
    """同类问题在 h3 层的三条：补零的落点、采样率、「清不动」与「没得清」。"""

    def test_pad_tensor_follows_the_waveform_device(self):
        self.assertIn("device=cut.device", TENSORS_SRC,
                      "补静音的 zeros 必须跟着波形走，否则 CUDA 音频在 cat 处崩")

    def test_slice_audio_rejects_broken_sample_rate(self):
        for rate in (0, None, "x"):
            with self.assertRaises(ValueError):
                T.slice_audio({"waveform": torch.zeros(1, 1, 100),
                               "sample_rate": rate}, 0.0, 1.0)

    def test_slice_audio_pads_short_audio(self):
        out = T.slice_audio({"waveform": torch.ones(1, 1, 10),
                             "sample_rate": 24000}, 0.0, 1.0)
        self.assertEqual(int(out["waveform"].shape[-1]), 24000)
        self.assertEqual(out["waveform"].device, torch.device("cpu"))
        self.assertGreater(float(out["waveform"][0, 0, 5]), 0.5, "原样本不能被抹掉")
        self.assertEqual(float(out["waveform"][0, 0, 10]), 0.0,
                         "补进来的必须是静音，不能是未初始化的显存")
        self.assertEqual(float(out["waveform"][0, 0, -1]), 0.0)

    def test_evict_dead_models_says_when_it_could_not_measure(self):
        class Boom(object):
            def is_dead(self):
                raise AttributeError("no is_dead")

        with mock.patch.object(V, "_EVICT_WARNED", set()), \
             mock.patch.object(V, "warn") as w, \
             mock.patch("comfy.model_management.current_loaded_models",
                        [Boom(), Boom()]):
            self.assertEqual(V.evict_dead_loaded_models(), 0)
        self.assertTrue(w.called, "探针抛异常不能报成「没有残留槽」")
        self.assertIn("没测到", w.call_args[0][0] % tuple(w.call_args[0][1:]))

    def test_prefetch_failure_is_not_reported_as_old_core(self):
        # ``import comfy.model_prefetch as mp`` 取的是**父包属性**，patch.dict(sys.modules)
        # 换不掉它 —— 直接在真模块上把入口换成会抛的函数。
        with mock.patch.object(V, "_PREFETCH_WARNED", set()), \
             mock.patch.object(V, "warn") as w, \
             mock.patch("comfy.model_prefetch.cleanup_prefetch_queues",
                        side_effect=RuntimeError("boom")):
            self.assertFalse(V.clear_prefetch_queues())
        self.assertTrue(w.called, "抛异常和「这个核心没这个入口」必须分得开")

    def test_prefetch_missing_entry_stays_silent(self):
        # 老核心：没有这个函数 → False 且不出声（降级是预期行为，不是故障）。
        with mock.patch.object(V, "_PREFETCH_WARNED", set()), \
             mock.patch.object(V, "warn") as w, \
             mock.patch("comfy.model_prefetch.cleanup_prefetch_queues",
                        new=None, create=True):
            self.assertFalse(V.clear_prefetch_queues())
        w.assert_not_called()

    def test_zero_target_does_not_dump_the_output_cache(self):
        self.assertIn("want is not None", VRAM_SRC,
                      "target_bytes=0 是「一点都不用放」，不是「能放多少放多少」")

    def test_nodes_reads_the_manifest_through_the_same_table(self):
        """节点侧三处 ``manifest["segments"][index]`` 都换成了 ``_manifest_record``。"""
        from marquee_director import nodes
        self.assertEqual(nodes._manifest_record({}, 0), {})
        self.assertEqual(nodes._manifest_record({"segments": "x"}, 0), {})
        self.assertEqual(nodes._manifest_record({"segments": []}, 3), {})
        man = {"segments": [{"index": 1, "key": "k1"}, {"index": 0, "key": "k0"}]}
        self.assertEqual(nodes._manifest_record(man, 0)["key"], "k0")
        self.assertEqual(nodes._manifest_record(man, 1)["key"], "k1")
        self.assertEqual(nodes._manifest_record(man, 7), {},
                         "短列表不该 IndexError，更不该读到隔壁段")


if __name__ == "__main__":
    unittest.main(verbosity=2)
