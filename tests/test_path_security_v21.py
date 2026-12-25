# -*- coding: utf-8 -*-
"""v21 离线安全回归：读档路径收敛与导演包导出引用约束。

跑法（ComfyUI venv，离线）：
    set PYTHONPATH=D:/Comfy-Desktop/ComfyUI/ComfyUI
    <ComfyUI>/.venv/Scripts/python.exe tests/test_path_security_v21.py
"""
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PKG))
sys.path.insert(0, PKG)

from marquee_director import json_io_nodes as J                    # noqa: E402
from marquee_director import pack as P                             # noqa: E402
from marquee_director import session as S                          # noqa: E402


class PathSecurityV21Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="h3_v21_security_")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.output = self.base / "output"
        self.store = self.output / "h3_continuous"
        self.input = self.base / "input"
        self.exports = self.base / "exports"
        for directory in (self.output, self.store, self.input, self.exports):
            directory.mkdir(parents=True, exist_ok=True)

        for module, attr, value in (
            (S, "output_root", str(self.output)),
            (S, "store_root", str(self.store)),
            (J, "output_root", str(self.output)),
            (J, "store_root", str(self.store)),
            (P, "_input_root", self.input),
            (P, "_export_root", self.exports),
        ):
            patcher = mock.patch.object(module, attr, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_json(self, path, text='{"ok": true}'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def build(self, refs):
        return P.build_pack(meta={"script_name": "security"}, storyboard="{}",
                            refs=refs)

    def test_normal_relative_absolute_and_node_contract(self):
        archived = self.write_json(self.store / "session" / "storyboard.json")
        direct = self.write_json(self.output / "direct.JSON", '{"direct": true}')
        expected = os.path.realpath(archived)

        self.assertEqual(J.resolve_candidate("session/storyboard.json"), expected)
        self.assertEqual(J.resolve_candidate("", "session/storyboard.json"), expected)
        self.assertEqual(J.resolve_candidate("", "direct.JSON"), os.path.realpath(direct))
        self.assertEqual(J.resolve_candidate("", str(direct)), os.path.realpath(direct))
        self.assertEqual(J.resolve_candidate(""), "")
        self.assertEqual(J.resolve_candidate(J.NO_FILE), "")

        result = J.H3StoryboardIO.execute(mode="load", filename="session/storyboard.json")
        self.assertEqual(result.result, ('{"ok": true}', "storyboard.json", expected))
        self.assertNotEqual(J.H3StoryboardIO.fingerprint_inputs(
            mode="load", filename="session/storyboard.json"), "missing")

    def test_traversal_and_absolute_paths_rejected(self):
        self.write_json(self.output / "secret.json")
        self.write_json(self.base / "outside.json")
        for value in ("../secret.json", "../../outside.json", "..\\secret.json"):
            with self.subTest(filename=value):
                with self.assertRaises(ValueError):
                    J.resolve_candidate(value)
            with self.subTest(path=value):
                with self.assertRaises(ValueError):
                    J.resolve_candidate("", value)
        for value in (str(self.base / "outside.json"), "C:/Windows/win.ini",
                      "\\\\server\\share\\secret.json"):
            with self.subTest(path=value):
                with self.assertRaises(ValueError):
                    J.resolve_candidate("", value)
        with self.assertRaises(ValueError):
            J.resolve_candidate(str(self.output / "secret.json"))

    def test_symlink_escape_rejected(self):
        outside = self.write_json(self.base / "outside.json")
        try:
            os.symlink(outside, self.store / "escape.json")
            os.symlink(self.base, self.store / "linked_dir", target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest("平台不支持符号链接：%s" % exc)

        for kwargs in ({"filename": "escape.json"},
                       {"filename": "", "path": "escape.json"},
                       {"filename": "linked_dir/outside.json"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    J.resolve_candidate(**kwargs)

    def test_directory_extension_and_size_limits(self):
        (self.store / "directory.json").mkdir()
        self.write_json(self.store / "wrong.txt")
        self.write_json(self.store / "double.png.json.exe")
        for name in ("directory.json", "wrong.txt", "double.png.json.exe"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    J.resolve_candidate(name)

        large = self.store / "large.json"
        with open(large, "wb") as handle:
            handle.truncate(J.MAX_ARCHIVE_SIZE + 1)
        with self.assertRaises(ValueError):
            J.resolve_candidate("large.json")

        missing = J.resolve_candidate("missing.json")
        self.assertEqual(missing, os.path.realpath(self.store / "missing.json"))
        with self.assertRaises(FileNotFoundError):
            J.H3StoryboardIO.execute(mode="load", filename="missing.json")

    def test_missing_relative_path_reports_the_written_path(self):
        """缺文件的相对 ``path`` 要报**用户写的那种**解释，不是第二条候选。

        ``h3_continuous/<剧本>/<版本>/storyboard.json`` 是 tooltip 教的写法；旧实
        现两条候选根都没命中时返回 store 根那一条，报错里就成了
        ``output/h3_continuous/h3_continuous/…`` —— 重复前缀的路径永远不可能存
        在，用户照着它找文件只会更迷糊（实测 2026-12-05 服务端）。
        """
        rel = "h3_continuous/nope/storyboard.json"
        got = J.resolve_candidate("", rel)
        self.assertEqual(got, os.path.realpath(
            self.output / "h3_continuous" / "nope" / "storyboard.json"))
        self.assertNotIn("h3_continuous" + os.sep + "h3_continuous", got)
        with self.assertRaises(FileNotFoundError) as ctx:
            J.H3StoryboardIO.execute(mode="load", path=rel)
        self.assertIn(rel.replace("/", os.sep), str(ctx.exception))

    def test_export_normal_relative_path_is_streamed(self):
        source = self.input / "nested" / "参考图.PNG"
        source.parent.mkdir()
        source.write_bytes(b"reference-bytes")
        with mock.patch.object(Path, "read_bytes",
                               side_effect=AssertionError("不得全量读入内存")):
            zip_path = self.build({1: "nested/参考图.PNG"})
        with zipfile.ZipFile(zip_path) as archive:
            self.assertEqual(archive.namelist(),
                             ["pack.json", "storyboard.json", "refs/Picture1.png"])
            self.assertEqual(archive.read("refs/Picture1.png"), b"reference-bytes")

    def test_export_rejects_absolute_traversal_and_drive_paths(self):
        inside = self.input / "inside.png"
        inside.write_bytes(b"x")
        outside = self.base / "outside.png"
        outside.write_bytes(b"x")
        bad_refs = (
            str(inside), str(outside), "../outside.png", "nested/../../outside.png",
            "..\\outside.png", "C:/Windows/secret.png", "C:secret.png",
            "\\\\server\\share\\secret.png",
        )
        for ref in bad_refs:
            with self.subTest(ref=ref):
                with self.assertRaises(P.PackError):
                    self.build({1: ref})

    def test_export_symlink_escape_rejected(self):
        outside = self.base / "outside.png"
        outside.write_bytes(b"x")
        try:
            os.symlink(outside, self.input / "escape.png")
        except (OSError, NotImplementedError) as exc:
            self.skipTest("平台不支持符号链接：%s" % exc)
        with self.assertRaises(P.PackError):
            self.build({1: "escape.png"})

    def test_export_extension_size_and_file_type_guards(self):
        (self.input / "bad.exe").write_bytes(b"x")
        (self.input / "no_extension").write_bytes(b"x")
        (self.input / "double.png.exe").write_bytes(b"x")
        (self.input / "directory.png").mkdir()
        for ref in ("bad.exe", "no_extension", "double.png.exe", "directory.png"):
            with self.subTest(ref=ref):
                with self.assertRaises(P.PackError):
                    self.build({1: ref})

        large = self.input / "large.png"
        large.write_bytes(b"12345")
        with mock.patch.object(P, "MAX_SINGLE_FILE", 4):
            with self.assertRaises(P.PackError):
                self.build({1: "large.png"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
