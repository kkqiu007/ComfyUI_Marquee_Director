# -*- coding: utf-8 -*-
"""v76 回归：断点续渲的 OCR 不重复扫、复用判决不丢、OCR 检测参数不再放大字幕带。

2026-12-24 v16 现场（22:08–22:23 那 15 分钟全花在 CPU 上、GPU 全程 P8/3W）：

1. **同一批缓存段被 OCR 扫了 8 遍 ≈ 11 分钟。**
   - ``director._execute_body`` 先 ``sess.reconcile(manifest)`` 补齐磁盘上 2 段并 OCR，
     但结果只留在局部变量里；循环里每段 ``H3RenderSegmentNode.execute_prepared`` 又
     ``sess.load()`` 读回旧 manifest → 每段都再 reconcile、再 OCR。
   - ``execute_prepared`` 写盘用 ``records[:index] + [record]``：补齐记录（段号 >
     index）被截掉，下一次循环 load() 又看不到，于是再 reconcil 再扫。
   - 复用段重写记录时只在"补扫"那条路赋 ``_qc_stamp``；本来已 clean / copy 的段
     判决字段被丢掉，下一次 resume 又补扫（copy 更糟：重扫必命中 → 拒收重渲）。

2. **OCR 本身慢得不正常（~0.57 s/帧，整段 90–105 s）。** RapidOCR 默认
   ``Det.limit_type: min`` / ``limit_side_len: 736`` 会把 864×201 的底部字幕带放大到
   736 高（≈3168×736）再检测。改成 ``max`` / 736 + 关角度分类后实测 0.072 s/帧；
   合成 18–32 px 字高的「汝与曹贼何异 / 曹贼的性价比」新旧配置召回同一行。

这里钉住：① nodes 复用写盘保留尾部补齐记录与已有判决；② director 补齐后当场落盘；
③ 真实 Session.reconcile 对已补齐 manifest 不再扫描；④ ``_ocr()`` 传快速参数且旧库
不认时能回退。

跑法（离线，不需要 GPU / RapidOCR）：``python tests/test_v76_resume_ocr_no_rescan.py``
"""
import importlib
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

_flow = importlib.import_module("test_director_flow_v21")
from marquee_director import subtitle_qc as _real_qc  # noqa: E402

_SOURCE = os.path.join(ROOT, "marquee_director")


def _recovered(index, **extra):
    rec = dict(_flow._record(index), key=None, recovered=True, prompt="",
               seed=0, subtitle_qc="clean")
    rec.update(extra)
    return rec


class FastOcrParams(unittest.TestCase):
    """``subtitle_qc._ocr()`` 必须用 max/736 + 关角度分类；旧库不认就回退默认。"""

    def setUp(self):
        self._saved_mod = sys.modules.get("rapidocr_onnxruntime")
        self._saved_ocr = _real_qc._OCR
        self._saved_tried = _real_qc._OCR_TRIED
        self._saved_warn = _real_qc.warn
        _real_qc._OCR = None
        _real_qc._OCR_TRIED = False
        _real_qc.warn = lambda *a, **k: None

    def tearDown(self):
        _real_qc._OCR = self._saved_ocr
        _real_qc._OCR_TRIED = self._saved_tried
        _real_qc.warn = self._saved_warn
        if self._saved_mod is None:
            sys.modules.pop("rapidocr_onnxruntime", None)
        else:
            sys.modules["rapidocr_onnxruntime"] = self._saved_mod

    def _install(self, cls):
        mod = types.ModuleType("rapidocr_onnxruntime")
        mod.RapidOCR = cls
        sys.modules["rapidocr_onnxruntime"] = mod

    def test_fast_kwargs_reach_rapidocr(self):
        calls = []

        class Fake:
            def __init__(self, **kw):
                calls.append(kw)

        self._install(Fake)
        inst = _real_qc._ocr()
        self.assertIsInstance(inst, Fake)
        self.assertEqual(calls, [{"det_limit_type": "max",
                                  "det_limit_side_len": 736,
                                  "det_model_path": "",
                                  "use_angle_cls": False}])

    def test_falls_back_when_kwargs_unaccepted(self):
        calls = []

        class Old:
            def __init__(self, **kw):
                calls.append(kw)
                if kw:
                    raise KeyError("model_path")

        self._install(Old)
        inst = _real_qc._ocr()
        self.assertIsInstance(inst, Old)
        self.assertEqual(len(calls), 2, calls)
        self.assertTrue(calls[0])
        self.assertEqual(calls[1], {}, "旧库不认快速参数时应回退无参构造")


class ReuseKeepsVerdictAndTail(unittest.TestCase):
    """复用段重写 manifest：保留本段判决，保留段号在后的补齐记录。"""

    def _run(self, records, cached=True):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        sess = _flow._Session(root.name, records)
        sess.cached = mock.Mock(return_value=cached)
        ns = _flow._node_namespace(sess)
        scan = mock.Mock(return_value=[])
        ns["subtitle_qc"] = types.SimpleNamespace(
            max_attempts=lambda: 3, available=lambda: True, scan=scan,
            retry_variant=lambda n: "", dialogue_copy=_real_qc.dialogue_copy)
        ns["video_io"].load_clip = mock.Mock(return_value=(object(), None))
        ns["_QC_SKIP_STATE"] = {"warned": False}
        logs = []
        ns["log"] = lambda fmt, *a, **k: logs.append(fmt % a if a else fmt)
        seg = ns["_segment_from_widgets"]("p", 8.0, 0.0, 7)
        out = ns["H3RenderSegmentNode"].execute_prepared(
            _flow._settings(), True, seg, 0,
            {"sess_obj": sess, "index": -1, "key": None,
             "anchor": None, "segments": []})
        return sess, ns, scan, logs, out

    def test_clean_stamp_and_tail_recovered_records_survive(self):
        recs = [dict(_flow._record(0), subtitle_qc="clean"),
                _recovered(1), _recovered(2)]
        sess, ns, scan, logs, out = self._run(recs)
        saved, _extra = sess.saved
        self.assertEqual([r["index"] for r in saved], [0, 1, 2],
                         "补齐记录（段号 > 本段）被截掉了 —— 下一段会再 OCR 一遍")
        self.assertEqual(saved[0].get("subtitle_qc"), "clean",
                         "复用段的 clean 判决被写丢 —— 下次 resume 又要补扫")
        self.assertTrue(saved[1].get("recovered") and saved[2].get("recovered"))
        self.assertEqual(scan.call_count, 0,
                         "已有 clean 判决的段不该再扫（扫了 %d 次）" % scan.call_count)
        self.assertTrue(out[1]["reused"])

    def test_copy_verdict_detail_survives(self):
        detail = [{"text": "汝与曹贼何异", "line": "<d>[Chinese] 汝与曹贼何异？</d>",
                   "t": 6.0, "ratio": 1.0}]
        recs = [dict(_flow._record(0), subtitle_qc="copy",
                     subtitle_qc_copy=detail)]
        sess, ns, scan, logs, out = self._run(recs)
        saved, _extra = sess.saved
        self.assertEqual(saved[0].get("subtitle_qc"), "copy")
        self.assertEqual(saved[0].get("subtitle_qc_copy"), detail)
        self.assertEqual(scan.call_count, 0)

    def test_rerender_drops_stale_tail_records(self):
        recs = [dict(_flow._record(0), subtitle_qc="clean"),
                _recovered(1)]
        sess, ns, scan, logs, out = self._run(recs, cached=False)
        saved, _extra = sess.saved
        self.assertEqual([r["index"] for r in saved], [0],
                         "真重渲的段不该保留其后补齐记录（链条已断）")
        self.assertFalse(out[1]["reused"])


class ReconcileOnce(unittest.TestCase):
    """真实 Session.reconcile：补齐落盘后再 reconcile 不再扫描。"""

    def _isolated(self):
        pkg_name = "_md_v76_reconcile"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [os.path.join(ROOT, "marquee_director")]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
        self.addCleanup(lambda: [sys.modules.pop(k, None) for k in list(sys.modules)
                                 if k == pkg_name or k.startswith(pkg_name + ".")])
        try:
            import folder_paths  # noqa: F401
        except ImportError:
            fp = types.ModuleType("folder_paths")
            fp.get_output_directory = lambda: tempfile.gettempdir()
            sys.modules["folder_paths"] = fp
        fake_io = types.ModuleType(pkg_name + ".video_io")
        fake_io.frame_count = lambda path: 90
        sys.modules[pkg_name + ".video_io"] = fake_io
        S = importlib.import_module(pkg_name + ".session")
        sqc = importlib.import_module(pkg_name + ".subtitle_qc")
        return S, sqc

    def test_reconcile_then_persist_then_reconcile_no_rescan(self):
        S, sqc = self._isolated()
        scan = mock.Mock(return_value=[])
        sqc.scan = scan
        sqc.max_attempts = lambda: 3
        with tempfile.TemporaryDirectory() as root:
            sess = S.Session.from_dir(root)
            for i in range(3):
                with open(os.path.join(root, "seg_%02d.mp4" % (i + 1)), "wb") as f:
                    f.write(b"x")
            manifest = {"version": S.MANIFEST_VERSION, "session": "vtest",
                        "segments": [{"index": 0, "key": "k0", "length": 90,
                                      "handoff": 0, "seconds": 3.75, "seed": 1,
                                      "prompt": "", "file": "seg_01.mp4",
                                      "render": "rid", "subtitle_qc": "clean"}],
                        "width": 64, "height": 64, "fps": 24}
            m2 = sess.reconcile(manifest)
            self.assertEqual(m2.get("recovered"), 2)
            self.assertEqual(scan.call_count, 2,
                             "补齐 2 段应各扫 1 次，实际 %d" % scan.call_count)
            self.assertEqual([r.get("subtitle_qc") for r in m2["segments"][1:]],
                             ["clean", "clean"])
            # director 在补齐后当场落盘（见下面的源码闸）
            sess.save(m2["segments"],
                      extra={k: v for k, v in m2.items()
                             if k not in ("version", "session", "segments")})
            m3 = sess.load()
            self.assertEqual(len(m3["segments"]), 3)
            m4 = sess.reconcile(m3)
            self.assertEqual(scan.call_count, 2,
                             "落盘后再 reconcile 又扫了（%d 次）" % scan.call_count)
            self.assertEqual(len(m4["segments"]), 3)
            self.assertTrue(sess.cached(m4, 1, key=None, needs_tail=False,
                                        render_id="rid", expected_length=90))

    def test_director_persists_reconciled_manifest(self):
        with open(os.path.join(_SOURCE, "director.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('sess.save(manifest.get("segments") or []', src,
                      "director 补齐 reconcile 记录后没有落盘 —— 节点每段都会重扫 OCR")


if __name__ == "__main__":
    unittest.main(verbosity=2)
