# -*- coding: utf-8 -*-
"""v79 regressions: bug fixes, node consolidation, and Material Design 3 UI."""

import asyncio
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = ROOT.parent.parent
for p in (str(COMFY_ROOT), str(ROOT.parent), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from marquee_director import MarqueeDirectorExtension
from marquee_director import json_io_nodes as J
from marquee_director import nodes as N
from marquee_director import pack_nodes as PN
from marquee_director import session as S


def _load_check_workflow():
    spec = importlib.util.spec_from_file_location(
        "check_workflow_v79", ROOT / "tools" / "check_workflow.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestNodeConsolidation(unittest.TestCase):
    def test_categories_deprecation_and_schema_order(self):
        cw = _load_check_workflow()
        schemas = cw.load_schemas()
        self.assertEqual(cw.schema_order_problems(schemas), [])

        ext_nodes = asyncio.run(MarqueeDirectorExtension().get_node_list())
        by_id = {n.define_schema().node_id: n.define_schema() for n in ext_nodes}
        self.assertEqual(len(by_id), 8)

        active = {
            "H3ChainSettings": "1 · 核心流程",
            "H3PromptPackParser": "1 · 核心流程",
            "H3Director": "1 · 核心流程",
            "H3Refine": "2 · 画质与剧本增强",
            "H3FaceRefine": "2 · 画质与剧本增强",
            "H3ScriptTranslate": "2 · 画质与剧本增强",
            "H3StoryboardIO": "3 · 独立工具",
            "H3Export": "3 · 独立工具",
        }
        removed = {
            "H3StoryboardSave", "H3StoryboardLoad", "H3SigmaRefine",
            "H3VideoShotSplit", "H3Preflight",
        }
        for nid, group in active.items():
            self.assertIn(nid, by_id)
            self.assertFalse(by_id[nid].is_deprecated, nid)
            self.assertTrue(by_id[nid].category.endswith(group), (nid, by_id[nid].category))
        for nid in removed:
            self.assertNotIn(nid, by_id)

    def test_chain_settings_builtin_sigma_refine(self):
        sigmas = torch.tensor([1.0, 0.8, 0.6, 0.3, 0.0], dtype=torch.float32)
        base = dict(
            model=object(), clip=object(), vae=object(), audio_vae=object(),
            sampler=object(), sigmas=sigmas, width=512, height=512,
            chain_seed=0, session_name="", ref_image_size="match",
        )
        out_off = N.H3ChainSettingsNode.execute(**base)[0]
        self.assertIs(out_off["sigmas"], sigmas)

        out_on = N.H3ChainSettingsNode.execute(
            **base, sigma_extra_steps=2, sigma_refine_start=0.7,
            sigma_refine_spacing="cosine")[0]
        self.assertEqual(len(out_on["sigmas"]), len(sigmas) + 2)
        self.assertEqual(getattr(out_on["sigmas"], "h3_sigma_nominal_steps", None), 4)

    def test_storyboard_io_roundtrip_and_no_script_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(S, "output_root", return_value=tmp):
                payload = json.dumps({
                    "session_name": "测试片_v1",
                    "script_name": "测试片",
                    "shots_info": [{"id": 1, "prompt": "a"}],
                }, ensure_ascii=False)
                saved_json, fname, fpath = J.H3StoryboardIO.execute(
                    mode="save", shots_json=payload).args
                self.assertEqual(fname, "storyboard.json")
                self.assertTrue(os.path.isfile(fpath))
                self.assertIn("测试片_v1", fpath)

                loaded_json, lfname, lpath = J.H3StoryboardIO.execute(
                    mode="load", path=fpath).args
                self.assertEqual(loaded_json, saved_json)
                self.assertEqual(lfname, fname)
                self.assertEqual(lpath, fpath)

                # Bug fix: empty script_name + empty session_name must land in UNNAMED, not h3_pack_v1
                blank_payload = json.dumps({"shots_info": [{"id": 1}]}, ensure_ascii=False)
                _t, _fn, blank_path = J.save_storyboard_json(blank_payload)
                self.assertEqual(
                    os.path.basename(os.path.dirname(blank_path)),
                    S.UNNAMED,
                )

    def test_parser_builtin_save_storyboard(self):
        sample_pack = "\n".join([
            "MiniMax H3 SHOT PROMPT PACK",
            "Project / 项目 : 合并回归",
            "Mode / 模式 : Ref2VA",
            "Segments / 段数 : 1",
            "########## S01 / 5.000s / EN ##########",
            "subject_definitions:",
            "<Subject 1> (S1): a cat, <Picture 1>.",
            "summary:",
            "[reference generation] A cat sits.",
            "retention_analysis:",
            "N/A",
            "detailed_description:",
            "[Shot 1] At 00:00.000, a cat sits calmly.",
            "overall_soundscape:",
            "Quiet room tone.",
            "non_diegetic_music:",
            "N/A",
        ])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(S, "output_root", return_value=tmp):
                _js, report, count, _info, _norm = PN.H3PromptPackParser.execute(
                    pack_text=sample_pack, save_storyboard=True).args
                self.assertEqual(count, 1)
                self.assertIn("【剧本存档】已自动保存到", report)
                saved = os.path.join(tmp, S.ROOT, "合并回归_v1", "storyboard.json")
                self.assertTrue(os.path.isfile(saved))

    def test_director_empty_session_name_no_false_mismatch(self):
        src = (ROOT / "marquee_director" / "director.py").read_text(encoding="utf-8")
        self.assertIn(
            "not session_mod.is_placeholder_session(_declared_session)",
            src,
        )


class TestMaterialDesign3Frontend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from _frontend_source import read_frontend_js
        cls.js = read_frontend_js(ROOT)

    def test_m3_tokens_and_no_glass_backdrop_blur(self):
        for token in ("--md-surface:", "--md-surface-container:", "--md-primary:",
                      "--md-on-primary:", "--md-success:", "--md-warning:", "--md-error:"):
            self.assertIn(token, self.js)
        m = re.search(r"\.h3d-glass\s*\{([^}]*)\}", self.js)
        self.assertIsNotNone(m)
        self.assertNotIn("backdrop-filter", m.group(1))
        m2 = re.search(r"\.h3d-glass--strong\s*\{([^}]*)\}", self.js)
        self.assertIsNotNone(m2)
        self.assertNotIn("backdrop-filter", m2.group(1))

    def test_badge_prefix_bug_fixed_and_workflow_order(self):
        self.assertIn('replace(/^is-/, "")', self.js)
        m = re.search(r"const H3D_VIEWS = \[(.*?)\];", self.js, re.S)
        self.assertIsNotNone(m)
        ids = re.findall(r'id:\s*"([^"]+)"', m.group(1))
        self.assertEqual(ids, ["all", "script", "setup", "render", "health"])
        self.assertIn("h3d-stepper", self.js)
        self.assertIn("updateTabBadges", self.js)

    def test_param_sections_deduplicated_and_crf_max_63(self):
        m = re.search(r"const PARAM_SECTIONS = \[(.*?)\n\];", self.js, re.S)
        self.assertIsNotNone(m)
        block = m.group(1)
        self.assertNotIn('name: "handoff_seconds"', block)
        self.assertIn('name: "crf"', block)
        self.assertIn("max: 63", block)
        for name in ("out_codec", "seg_cache_codec", "ref_multiview"):
            self.assertIn(f'name: "{name}"', block)
        self.assertIn('"H3StoryboardIO"', self.js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
