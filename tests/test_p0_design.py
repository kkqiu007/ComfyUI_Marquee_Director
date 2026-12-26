# -*- coding: utf-8 -*-
"""P0 节点设计优化回归测试。

覆盖四项改动：
1. ``cleanup._is_keep`` 保留局部重渲备份原成片 ``<session>.prev-YYYYMMDD_HHMMSS[_N].mp4``；
2. ``director._backup_joined_film`` 安全备份已有非空成片、同秒不覆盖；
3. ``director._validate_run_segments_syntax`` 与 ``H3DirectorNode.validate_inputs``
   排队前拦截确定错的输入，连线 ``None`` 与合法旧默认值一律放行；
4. ``director._resolve_ref_image_size`` 自动消除「数字预设 + 链路设置=match」的静默抵消，
   且与 ``_ref_size_conflict_note`` 无矛盾。
"""
import ast
import os
import re
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "marquee_director"
COMFY_ROOT = ROOT.parent.parent
for _p in (str(COMFY_ROOT), str(ROOT), str(ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ComfyUI_Marquee_Director.marquee_director import cleanup as CLEAN  # noqa: E402


def _load_director_defs():
    path = PKG / "director.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    wanted_funcs = {
        "_ref_mode_text",
        "_ref_size_conflict_note",
        "_resolve_ref_image_size",
        "_backup_joined_film",
        "_validate_run_segments_syntax",
        "_coerce_out_codec",
        "_coerce_av1_preset",
        "_coerce_ref_view_budget",
        "_coerce_ref_multiview",
        "_coerce_ref_anchor",
        "_coerce_h264_gop",
    }
    wanted_assigns = {
        "REF_SIZE_MATCH",
        "REF_SIZE_MAX",
        "REF_SIZE_OPTIONS",
        "OUT_CODEC_OPTIONS",
        "REF_MULTIVIEW_MODES",
    }
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted_funcs:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted_assigns for t in node.targets
        ):
            body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "H3DirectorNode":
            # 只抽 validate_inputs 方法，避免拉起 comfy_api / torch。
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "validate_inputs":
                    body.append(ast.ClassDef(
                        name="H3DirectorNode",
                        bases=[],
                        keywords=[],
                        body=[item],
                        decorator_list=[],
                    ))
                    break
    mod = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    ns = {
        "os": os,
        "shutil": shutil,
        "time": time,
        "log": lambda *a, **kw: None,
    }
    exec(compile(mod, str(path), "exec"), ns)
    return ns


D = _load_director_defs()


class CleanupPrevFilmTests(unittest.TestCase):
    def test_keeps_exact_session_prev_film_backup(self):
        self.assertTrue(CLEAN._is_keep("v1.prev-20261221_191500.mp4", "v1"))
        self.assertTrue(CLEAN._is_keep("v1.prev-20261221_191500_2.mp4", "v1"))

    def test_does_not_keep_other_prefix_or_junk(self):
        self.assertFalse(CLEAN._is_keep("v10.prev-20261221_191500.mp4", "v1"))
        self.assertFalse(CLEAN._is_keep("v1.prev-bad.mp4", "v1"))
        self.assertFalse(CLEAN._is_keep("v1.replaced.mp4", "v1"))
        self.assertFalse(CLEAN._is_keep("v1.prev-20261221_191500.mp4.tmp", "v1"))


class BackupJoinedFilmTests(unittest.TestCase):
    def test_missing_and_empty_files_return_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "v1.mp4")
            self.assertEqual(D["_backup_joined_film"](missing), "")
            open(missing, "wb").close()
            self.assertEqual(D["_backup_joined_film"](missing), "")

    def test_creates_unique_backup_matching_cleanup_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            film = os.path.join(tmp, "v1.mp4")
            with open(film, "wb") as fh:
                fh.write(b"original-film")
            b1 = D["_backup_joined_film"](film)
            b2 = D["_backup_joined_film"](film)
            self.assertTrue(os.path.isfile(b1))
            self.assertTrue(os.path.isfile(b2))
            self.assertNotEqual(b1, b2)
            self.assertTrue(CLEAN._is_keep(os.path.basename(b1), "v1"))
            self.assertTrue(CLEAN._is_keep(os.path.basename(b2), "v1"))
            with open(b1, "rb") as fh:
                self.assertEqual(fh.read(), b"original-film")


class ValidateInputsTests(unittest.TestCase):
    def test_run_segments_syntax(self):
        fn = D["_validate_run_segments_syntax"]
        for ok in ("", "   ", "1", "1,3,5-7", "5-3", " 2 , 4 - 6 "):
            self.assertIsNone(fn(ok), msg=f"should accept {ok!r}")
        for bad in ("abc", "0", "1,0", "3-", "-2", "1-b", ",,"):
            self.assertIsInstance(fn(bad), str, msg=f"should reject {bad!r}")

    def test_validate_inputs_catches_invalid_and_allows_none(self):
        v = D["H3DirectorNode"].validate_inputs
        self.assertIs(v(), True)
        self.assertIs(v(width=0, height=0, repair_segment=0, max_shots=0,
                        handoff_seconds=1.625, run_segments=""), True)
        self.assertIs(v(width=None, height=544), True)
        self.assertIs(v(width=960, height=None), True)
        self.assertIs(v(width=960, height=544, run_segments="1,3-5"), True)
        self.assertIsInstance(v(width=960, height=0), str)
        self.assertIsInstance(v(width=0, height=544), str)
        self.assertIsInstance(v(width=-32, height=544), str)
        self.assertIsInstance(v(repair_segment=-1), str)
        self.assertIsInstance(v(max_shots=-2), str)
        self.assertIsInstance(v(handoff_seconds=-0.5), str)
        self.assertIsInstance(v(run_segments="abc"), str)
        self.assertIsInstance(v(run_segments="0"), str)


class RefImageSizeAutoPromoteTests(unittest.TestCase):
    def test_numeric_preset_with_chain_match_promotes_core_to_max(self):
        orig = {"ref_image_size": "match", "width": 768, "height": 448}
        updated, note = D["_resolve_ref_image_size"]("1024", orig)
        self.assertEqual(updated["ref_image_size"], "max")
        self.assertEqual(orig["ref_image_size"], "match")  # 不原地污染
        self.assertTrue(note)
        # 放行后再走冲突检测必须沉默，避免自相矛盾告警。
        self.assertEqual(D["_ref_size_conflict_note"]("1024", updated), "")

    def test_match_and_agreeing_modes_are_unchanged(self):
        for own, chain in (("match", "match"), ("match", "max"), ("1024", "max")):
            orig = {"ref_image_size": chain}
            updated, note = D["_resolve_ref_image_size"](own, orig)
            self.assertIs(updated, orig)
            self.assertEqual(note, "")

    def test_director_max_with_chain_match_does_not_auto_expand(self):
        orig = {"ref_image_size": "match"}
        updated, note = D["_resolve_ref_image_size"]("max", orig)
        self.assertIs(updated, orig)
        self.assertEqual(note, "")
        self.assertTrue(D["_ref_size_conflict_note"]("max", updated))


class FrontendMigrationContractTests(unittest.TestCase):
    def test_migration_hook_registered_and_covers_core_nodes(self):
        from _frontend_source import read_frontend_js
        js = read_frontend_js(ROOT)
        self.assertIn("beforeRegisterNodeDef(nodeType, nodeData)", js)
        self.assertIn("installWidgetNameMigration(nodeType, nodeData)", js)
        self.assertIn("info.widgets_values_named", js)
        for cls in ("H3Director", "H3ChainSettings", "H3PromptPackParser",
                    "H3Refine", "H3FaceRefine"):
            self.assertIn(f'"{cls}"', js)
        # 确保 h3_director* 自家面板控件被跳过
        self.assertIn('indexOf("h3_director") === 0', js)
        # 简单确认新增段落的花括号配平
        idx = js.index("const H3_MIGRATE_CLASSES")
        end = js.index("/** 注册晚于画布恢复时", idx)
        snippet = js[idx:end]
        self.assertEqual(snippet.count("{"), snippet.count("}"))
        self.assertEqual(snippet.count("("), snippet.count(")"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
