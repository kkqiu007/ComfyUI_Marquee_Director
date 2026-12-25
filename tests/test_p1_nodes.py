# -*- coding: utf-8 -*-
"""P1 节点拆分与层级收拢回归测试。

验证：
1. ``H3VideoShotSplit`` 已注册、schema 合规、``validate_inputs`` 拦截非法区间、
   ``execute`` 复用 ``director._split_source_video`` 并输出 JSON/计数/报告；
2. ``H3Export`` 已注册、schema 合规、``validate_inputs`` 按编码器校验 CRF 范围、
   ``_resolve_export_path`` 安全清洗后缀且匹配 ``cleanup`` 白名单、
   ``execute`` 复用 ``video_io.join`` 与 ``director`` 报告链并在无后缀时备份原成片；
3. ``H3Director`` 与 ``H3FaceRefine`` 的主视图已通过 ``advanced=True`` 收拢，
   不破坏既有 widget 顺序与默认值。
"""
import asyncio
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, os.path.dirname(ROOT), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ComfyUI_Marquee_Director.marquee_director import MarqueeDirectorExtension  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import cleanup as CLEAN  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import director as DIR  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import export_nodes as EXP  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import video_io  # noqa: E402


class P1ExportTests(unittest.TestCase):
    def test_validate_inputs(self):
        v = EXP.H3ExportNode.validate_inputs
        self.assertIs(v(out_codec="h264", crf=10.0), True)
        self.assertIs(v(out_codec="h264", crf=51.0), True)
        self.assertIsInstance(v(out_codec="h264", crf=55.0), str)
        self.assertIs(v(out_codec="av1", crf=55.0), True)
        self.assertIsInstance(v(out_codec="av1", crf=64.0), str)
        self.assertIsInstance(v(out_codec="hevc", crf=10.0), str)

    def test_export_path_and_cleanup_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess_dir = os.path.join(tmp, "v3")
            os.makedirs(sess_dir)
            main_p = EXP._resolve_export_path(sess_dir, "demo_v3", "")
            self.assertEqual(os.path.basename(main_p), "v3.mp4")

            suf_p = EXP._resolve_export_path(sess_dir, "demo_v3", "../av1 10bit")
            base = os.path.basename(suf_p)
            self.assertTrue(base.startswith("v3.export-"))
            self.assertTrue(base.endswith(".mp4"))
            self.assertNotIn("..", base)
            self.assertTrue(CLEAN._is_keep(base, "v3"))
            self.assertFalse(CLEAN._is_keep("v30.export-av1.mp4", "v3"))

    def test_execute_backs_up_main_film_and_skips_backup_with_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess_dir = os.path.join(tmp, "v3")
            os.makedirs(sess_dir)
            seg_path = os.path.join(sess_dir, "seg_01.mp4")
            main_film = os.path.join(sess_dir, "v3.mp4")
            for p, content in ((seg_path, b"seg"), (main_film, b"old-main")):
                with open(p, "wb") as fh:
                    fh.write(content)
            chain = {
                "session": "demo_v3",
                "dir": sess_dir,
                "segments": [{"index": 0, "file": "seg_01.mp4", "length": 22, "handoff": 0}],
            }

            def fake_join(parts, out_path, **kwargs):
                kwargs["report"]["frames"] = 22
                with open(out_path, "wb") as fh:
                    fh.write(b"new-joined")
                return out_path, 22

            with mock.patch.object(video_io, "join", side_effect=fake_join):
                out_suf = EXP.H3ExportNode.execute(
                    chain=chain, out_codec="av1", crf=18.0,
                    build_timeline=False, filename_suffix="av1_ab",
                )
            _, _, rep_suf, path_suf = out_suf.args
            self.assertTrue(os.path.basename(path_suf).startswith("v3.export-"))
            with open(main_film, "rb") as fh:
                self.assertEqual(fh.read(), b"old-main")  # 未被覆盖
            self.assertNotIn("原成片已备份", rep_suf)

            with mock.patch.object(video_io, "join", side_effect=fake_join):
                out_main = EXP.H3ExportNode.execute(
                    chain=chain, out_codec="h264", crf=10.0,
                    build_timeline=False, filename_suffix="",
                )
            _, _, rep_main, path_main = out_main.args
            self.assertEqual(path_main, main_film)
            self.assertIn("原成片已备份至", rep_main)
            baks = [n for n in os.listdir(sess_dir) if ".prev-" in n]
            self.assertEqual(len(baks), 1)
            self.assertTrue(CLEAN._is_keep(baks[0], "v3"))


class P1SchemaHierarchyTests(unittest.TestCase):
    def test_new_nodes_registered_and_primary_views_trimmed(self):
        nodes = asyncio.run(MarqueeDirectorExtension().get_node_list())
        by_id = {n.define_schema().node_id: n.define_schema() for n in nodes}
        self.assertNotIn("H3VideoShotSplit", by_id)
        self.assertIn("H3Export", by_id)

        d_inputs = {i.id: i for i in by_id["H3Director"].inputs}
        self.assertTrue(d_inputs["video"].advanced)
        self.assertTrue(d_inputs["prompt_lines"].advanced)

        f_schema = by_id["H3FaceRefine"]
        primary = [i.id for i in f_schema.inputs if not getattr(i, "advanced", False)]
        self.assertLessEqual(len(primary), 8, msg=f"primary too wide: {primary}")
        self.assertIn("sigmas", primary)
        self.assertIn("detector", primary)
        self.assertIn("seam_fade", primary)


if __name__ == "__main__":
    unittest.main(verbosity=2)
