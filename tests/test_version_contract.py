# -*- coding: utf-8 -*-
"""版本号契约：包版本号只有一个真源，改一处必须改全。

★ 这条约束是「版本号重新认定为 v0.1」时立的：版本号以前散在
  ``pyproject.toml``、前端 console 水印、README 标题三处，各写各的。
  改了一处忘了另一处 → 用户在浏览器里看到的还是旧水印，误以为新包没装上。

跑法（不需要 ComfyUI / 模型）::

    python tests/test_version_contract.py
"""

import ast
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import version as V   # noqa: E402


def _read(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as fh:
        return fh.read()


def _const_from(rel, name):
    """不 import 模块地取一个模块级常量（被查模块会 import ComfyUI）。"""
    tree = ast.parse(_read(rel))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return ast.literal_eval(node.value)
    return None


class VersionContractTests(unittest.TestCase):
    def test_pyproject_version_matches_single_source(self):
        text = _read("pyproject.toml")
        m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
        self.assertIsNotNone(m, "pyproject.toml 里找不到 version 字段")
        self.assertEqual(
            m.group(1), V.PACKAGE_VERSION,
            "pyproject.toml 的版本与 marquee_director/version.py 不一致")

    def test_frontend_watermark_matches_single_source(self):
        from _frontend_source import read_frontend_js
        js = read_frontend_js(ROOT)
        self.assertIn(
            V.FRONTEND_WATERMARK, js,
            "前端 console 水印与 version.FRONTEND_WATERMARK 不一致 —— "
            "浏览器看到的是旧版号，用户会以为新包没生效")
        self.assertNotIn(
            "v23.0.0 seam-report-reseed", js,
            "旧水印字符串还留在前端里（改版本号时漏删）")

    def test_version_is_semver_shaped_and_low(self):
        self.assertRegex(V.PACKAGE_VERSION, r"^\d+\.\d+\.\d+$")
        self.assertTrue(
            V.PACKAGE_VERSION.startswith("0."),
            "重新认定后包版本号应当从 0.x 起步，实际是 %s" % V.PACKAGE_VERSION)

    def test_data_format_versions_are_untouched(self):
        """包版本号是 0.1，**磁盘契约版本不能跟着走**。

        ``MANIFEST_VERSION`` / ``PACK_VERSION`` / ``RULE_VERSION`` 决定了旧会话
        目录、旧导演包还能不能读。把它们一起降到 0.1 等于让所有历史素材读不出来。
        """
        self.assertEqual(_const_from("marquee_director/session.py",
                                     "MANIFEST_VERSION"), 2)
        self.assertEqual(_const_from("marquee_director/pack.py",
                                     "PACK_VERSION"), 1)
        self.assertEqual(_const_from("marquee_director/prompt_pack.py",
                                     "RULE_VERSION"), "en-single-v3")

    def test_upstream_credit_is_preserved(self):
        """重置版本号 ≠ 抹掉上游署名。"""
        self.assertIn("ComfyUI-H3-Continuous", V.UPSTREAM)
        readme = _read("README.md")
        self.assertIn("loopforge0/ComfyUI-H3-Continuous", readme,
                      "README 里的上游出处被抹掉了")

    def test_readme_documents_current_version(self):
        readme = _read("README.md")
        self.assertIn("## %s ·" % V.VERSION_TAG, readme,
                      "README 顶部没有当前版本的说明段")
        self.assertIn(V.PACKAGE_VERSION, readme,
                      "README 里没有出现当前包版本号")


if __name__ == "__main__":
    unittest.main(verbosity=2)
