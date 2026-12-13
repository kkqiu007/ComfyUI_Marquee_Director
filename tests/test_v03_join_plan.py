# -*- coding: utf-8 -*-
"""v0.1 · 拼接口径（``core/join_plan.py``）回归 + "体检工具必须读同一份"闸门。

来历（2026-12-05，实测会话 ``PROJECT_NAME_FIX3``，5 段真渲染）：

  ``tools/check_seam_continuity.py`` 自己抄了一遍"这条接缝规划里有几帧回放"，
  抄错在两层 —— manifest 的 ``index`` 是 **0 基**而段文件名是 **1 基**（查表整体
  错位一段），而 ``handoff`` 属于**交出方**（它按本段自己的 handoff 查）。
  后果不是误报而是**免检**：第 4 道接缝查到第 5 段的 ``handoff=0``，于是被判成
  「规划里就是硬切，不必处理」，而那一段实测在切点上就有 19.4 dB 的落差。

  同一条口径还散在第三处：``_summarize_chain`` / ``nodes._summarize`` 用
  ``sum(length) - sum(handoff[:-1])`` 报成片帧数 —— 不算 ``hard_cut`` 段（那种
  接缝一帧都不裁），带硬切的链会把成片报短。

  现在只有 ``core/join_plan.py`` 一份，拼接、播报、体检都读它；下面的
  ``SingleSourceTests`` 就是防止第四个人再抄一遍。

跑法（不需要 ComfyUI / 模型）::

    python tests/test_v03_join_plan.py
"""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director.core import join_plan as JP   # noqa: E402


def _tool():
    """离线加载 ``tools/check_seam_continuity.py``（只依赖 numpy + core）。"""
    path = os.path.join(ROOT, "tools", "check_seam_continuity.py")
    spec = importlib.util.spec_from_file_location("csc_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _records(pairs, extra=None):
    """``[(length, handoff), …]`` -> 段记录（``index`` 故意用 0 基，与真 manifest 一致）。

    ``extra`` 是 ``{位置: 附加键}``，用来给某一段加 ``hard_cut`` / ``has_tail``。
    """
    extra = extra or {}
    out = []
    for i, (length, handoff) in enumerate(pairs):
        rec = {"index": i, "file": "seg_%02d.mp4" % (i + 1),
               "length": length, "handoff": handoff}
        rec.update(extra.get(i, {}))
        out.append(rec)
    return out


# FIX3 会话的真实形状（实测：成片 1263 帧 == 1419 - 156）
REAL = [(294, 39), (192, 39), (345, 39), (345, 39), (243, 0)]


class SeamSkipTests(unittest.TestCase):
    def test_first_segment_never_trims(self):
        self.assertEqual(JP.seam_skip(_records(REAL), 0), 0)

    def test_trims_the_previous_segments_handoff_not_its_own(self):
        """``handoff`` 是交出方的字段。逐镜不等长才能把两种读法区分开。"""
        recs = _records([(100, 12), (100, 30), (100, 7)])
        self.assertEqual([JP.seam_skip(recs, i) for i in range(3)], [0, 12, 30],
                         "按本段自己的 handoff 查了 —— 那是往下一段交出去的尾巴")

    def test_hard_cut_segment_keeps_its_own_opening(self):
        recs = _records([(100, 39), (100, 39), (100, 39)], {1: {"hard_cut": True}})
        self.assertEqual([JP.seam_skip(recs, i) for i in range(3)], [0, 0, 39],
                         "硬切段仍被上一段的 handoff 裁掉了开头")

    def test_missing_handoff_falls_back_to_the_tail_file(self):
        recs = _records([(100, 0), (100, 0)], {0: {"has_tail": True}})
        skip = JP.seam_skip(recs, 1, "/tmp/whatever", tail_frames=lambda i: 7)
        self.assertEqual(skip, 7, "记录没写 handoff 时，尾巴文件才是裁帧数的凭据")

    def test_no_probe_supplied_means_no_guessing(self):
        recs = _records([(100, 0), (100, 0)], {0: {"has_tail": True}})
        self.assertEqual(JP.seam_skip(recs, 1), 0)

    def test_out_of_range_index_is_not_a_seam(self):
        recs = _records(REAL)
        self.assertEqual(JP.seam_skip(recs, len(recs)), 0)
        self.assertEqual(JP.seam_skip(recs, -1), 0)


class JoinPartsTests(unittest.TestCase):
    def test_paths_and_skips_in_order(self):
        with tempfile.TemporaryDirectory(prefix="join_parts_") as tmp:
            recs = _records(REAL)
            for r in recs:
                Path(tmp, r["file"]).write_bytes(b"x")
            parts = JP.join_parts(recs, tmp)
        self.assertEqual([os.path.basename(p) for p, _s in parts],
                         [r["file"] for r in recs])
        self.assertEqual([s for _p, s in parts], [0, 39, 39, 39, 39])

    def test_missing_segment_is_named_1_based(self):
        """拼不出来是硬故障：报的是**人看的**段号（1 基），不是内部 index。"""
        with tempfile.TemporaryDirectory(prefix="join_parts_") as tmp:
            recs = _records(REAL)
            for r in recs[:2]:
                Path(tmp, r["file"]).write_bytes(b"x")
            with self.assertRaises(FileNotFoundError) as caught:
                JP.join_parts(recs, tmp)
        self.assertIn("segment 3 missing", str(caught.exception))


class FilmFrameCountTests(unittest.TestCase):
    def test_matches_the_measured_film(self):
        """实测成片 1263 帧（``tools/film_integrity.py`` 数出来的同一个数）。"""
        self.assertEqual(JP.film_frame_count(_records(REAL)), 1263)

    def test_hard_cut_seam_is_not_subtracted(self):
        """旧写法 ``sum(length) - sum(handoff[:-1])`` 在这里会少算 39 帧。"""
        recs = _records(REAL, {2: {"hard_cut": True}})
        self.assertEqual(JP.film_frame_count(recs), 1263 + 39)
        old = (sum(r["length"] for r in recs)
               - sum(r["handoff"] for r in recs[:-1]))
        self.assertEqual(old, 1263, "对照物本身要能算出错的那个数，不然这条用例没测到东西")

    def test_tail_fallback_shows_up_in_the_count(self):
        recs = _records([(100, 0), (100, 0)], {0: {"has_tail": True}})
        self.assertEqual(JP.film_frame_count(recs, "/tmp", lambda i: 7), 193)


class PlanSkipsTests(unittest.TestCase):
    """体检工具侧：``_plan_skips`` / ``_expected_skip`` 的取值形状。"""

    def setUp(self):
        self.tool = _tool()

    def _session(self, recs, names=("seg_01", "seg_02", "seg_03", "seg_04",
                                    "seg_05")):
        tmp = tempfile.mkdtemp(prefix="seam_plan_")
        import json
        for name in names:
            Path(tmp, name + ".mp4").write_bytes(b"x")
        with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"fps": 24, "segments": recs}, fh)
        return tmp

    def test_real_manifest_shape_does_not_shift_by_one(self):
        """★ 本步的故障本体：第 4 段查到第 5 段的 0 → 真跳变被判成硬切免检。"""
        tmp = self._session(_records(REAL))
        got = self.tool._plan_skips(tmp)
        self.assertEqual(got, {"seg_01": 0, "seg_02": 39, "seg_03": 39,
                               "seg_04": 39, "seg_05": 39})
        self.assertEqual(self.tool._expected_skip(got, None,
                                                  os.path.join(tmp, "seg_04.mp4")),
                         39, "错位一段时这里是 0，探针会把跳变说成「规划如此」")

    def test_hard_cut_is_a_real_plan_value(self):
        tmp = self._session(_records(REAL, {3: {"hard_cut": True}}))
        self.assertEqual(self.tool._plan_skips(tmp)["seg_04"], 0)

    def test_plan_saying_nothing_is_not_plan_saying_zero(self):
        """上一段既没写 handoff 也没写 has_tail → ``None``（纯像素），不是 0（免检）。"""
        recs = _records(REAL)
        for r in recs:
            r.pop("handoff")
        tmp = self._session(recs)
        got = self.tool._plan_skips(tmp)
        self.assertEqual([got["seg_01"], got["seg_05"]], [0, None])
        self.assertIsNone(self.tool._expected_skip(got, None,
                                                  os.path.join(tmp, "seg_05.mp4")))

    def test_override_beats_the_manifest(self):
        got = self.tool._plan_skips(self._session(_records(REAL)))
        self.assertEqual(self.tool._expected_skip(got, 0, "/x/seg_03.mp4"), 0)

    def test_no_manifest_is_empty_plan(self):
        with tempfile.TemporaryDirectory(prefix="seam_plan_") as tmp:
            self.assertEqual(self.tool._plan_skips(tmp), {})

    def test_junk_manifest_degrades_instead_of_lying(self):
        import json
        with tempfile.TemporaryDirectory(prefix="seam_plan_") as tmp:
            with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as fh:
                json.dump({"segments": [{"nope": 1}, {"file": "seg_02.mp4"}]}, fh)
            self.assertEqual(self.tool._plan_skips(tmp), {})


class SingleSourceTests(unittest.TestCase):
    """防止第四个人再抄一遍口径。"""

    def _src(self, *parts):
        return Path(os.path.join(ROOT, *parts)).read_text(encoding="utf-8")

    def test_callers_use_the_core_module(self):
        for rel in (("marquee_director", "director.py"),
                    ("marquee_director", "nodes.py"),
                    ("tools", "check_seam_continuity.py"),
                    ("tools", "film_integrity.py")):
            src = self._src(*rel)
            self.assertIn("join_plan", src, "%s 不再引用 core.join_plan" % "/".join(rel))
        self.assertIn("join_plan.join_parts", self._src("marquee_director", "director.py"))
        self.assertIn("join_plan.film_frame_count",
                      self._src("marquee_director", "director.py"))
        self.assertIn("join_plan.film_frame_count",
                      self._src("marquee_director", "nodes.py"))
        self.assertIn("join_plan.seam_skip", self._src("tools", "check_seam_continuity.py"))
        self.assertIn("join_plan.film_frame_count",
                      self._src("tools", "film_integrity.py"))
        self.assertIn("join_plan.seam_skip", self._src("tools", "film_integrity.py"))

    def test_old_copies_are_really_gone(self):
        banned = ('sum(r["handoff"] for r in records[:-1])',
                  'sum(int(s["length"]) for s in segs) - (len(segs) - 1)')
        for rel in (("marquee_director", "director.py"),
                    ("marquee_director", "nodes.py"),
                    ("tools", "check_seam_continuity.py"),
                    ("tools", "film_integrity.py")):
            src = self._src(*rel)
            for needle in banned:
                self.assertNotIn(needle, src,
                                 "%s 里又出现了一份自己的拼接口径：%s"
                                 % ("/".join(rel), needle))

    def test_tool_does_not_keep_its_own_key_alias_hunt(self):
        """旧实现靠猜键名（``handoff_frames`` / ``replay_frames`` / ``skip_frames``）
        拼一份规划表 —— 那些键在本包里没有生产者，留着只会把口径再次分叉。"""
        src = self._src("tools", "check_seam_continuity.py")
        self.assertNotIn("handoff_frames", src)
        self.assertNotIn("skip_frames", src)
        self.assertNotIn("def _manifest_replay", src)


    def test_offline_harness_supplies_the_core_modules(self):
        """共享桩要带上模块级 ``from .core import <模块>`` 引到的真模块。

        ``_load_defs`` 只搬函数/类，模块级 import 不会进命名空间；被抽出来的
        ``nodes._summarize`` 一引用 ``join_plan`` 就是 NameError —— 2026-12-05
        这次改动一口气砸了 5 个测试文件，报错还看着像被测代码坏了。这里按文件
        核对，不靠人记得补。
        """
        harness = self._src("tests", "test_director_flow_v21.py")
        core_dir = Path(ROOT) / "marquee_director" / "core"
        for rel in (("marquee_director", "nodes.py"),
                    ("marquee_director", "director.py")):
            names = set()
            for node in ast_walk(ast_parse(self._src(*rel)), "ImportFrom"):
                # 只看 ``from .core import <模块>`` 这种整体引用；``from .core.grid
                # import FPS`` 引的是符号，桩里给的是值，不归这条管。
                if node.level != 1 or node.module != "core":
                    continue
                for alias in node.names:
                    if (core_dir / (alias.name + ".py")).exists():
                        names.add(alias.asname or alias.name)
            for name in sorted(names):
                self.assertIn('_core_module("%s")' % name, harness,
                              "%s 引用 core.%s，共享桩却没给真模块"
                              % ("/".join(rel), name))


class NodeImportTests(unittest.TestCase):
    def test_join_plan_is_comfy_free(self):
        """``core`` 层的存在意义就是"没有 comfy 也能 import"，工具靠这个才敢读它。"""
        src = Path(os.path.join(ROOT, "marquee_director", "core",
                                "join_plan.py")).read_text(encoding="utf-8")
        tree = ast_parse(src)
        imported = set()
        for node in ast_walk(tree, "Import"):
            imported.update(a.name.split(".")[0] for a in node.names)
        for node in ast_walk(tree, "ImportFrom"):
            if node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported <= {"__future__", "os", "sys", "json",
                                     "math", "re", "typing"},
                        "core.join_plan 引进了重依赖：%s" % sorted(imported))


def ast_parse(src):
    import ast
    return ast.parse(src)


def ast_walk(tree, kind):
    import ast
    cls = getattr(ast, kind)
    return [n for n in ast.walk(tree) if isinstance(n, cls)]


if __name__ == "__main__":
    unittest.main(verbosity=2)
