# -*- coding: utf-8 -*-
"""v80 regressions: 8-node streamline, consensus/QC perf optimizations, and relinked v6 workflow."""

import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = ROOT.parent.parent
for p in (str(COMFY_ROOT), str(ROOT.parent), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from marquee_director import engine as E


def _load_check_workflow():
    spec = importlib.util.spec_from_file_location(
        "check_workflow_v80", ROOT / "tools" / "check_workflow.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestPerformanceOptimizations(unittest.TestCase):
    def test_streaming_consensus_matches_torch_median(self):
        torch.manual_seed(7)
        t0 = torch.rand(4, 16, 16, 3, dtype=torch.float16)
        t1 = torch.rand(4, 16, 16, 3, dtype=torch.float16)
        t2 = torch.rand(4, 16, 16, 3, dtype=torch.float16)
        # Inject one bad tile spike in each pass at different frames/positions
        t0[0, :4, :4, :] = 1.0
        t1[1, 4:8, 4:8, :] = 0.0
        t2[2, 8:12, 8:12, :] = 1.0

        seq = [t0, t1, t2]
        idx = [0]

        class _Model:
            tile_size = 256

        vae = types.SimpleNamespace(first_stage_model=_Model())

        def fake_decode(_vae, _latent):
            out = seq[idx[0]]
            idx[0] += 1
            return out

        with patch.object(E, "_decode_with_attention", side_effect=fake_decode):
            got = E._decode_video_consensus(vae, None)

        want = torch.stack([t0, t1, t2], dim=0).median(dim=0).values.float()
        self.assertEqual(got.dtype, torch.float32)
        self.assertTrue(torch.equal(got, want))
        self.assertEqual(vae.first_stage_model.tile_size, 256)

    def test_vectorized_lighting_stability_and_tonal_range(self):
        torch.manual_seed(11)
        # 24 frames spans two 16-frame batches (16 + 8) to test cross-batch previous state
        clip = torch.rand(24, 32, 32, 3, dtype=torch.float32)
        clip[16:] = (clip[16:] * 0.5).clamp(0.0, 1.0)
        stats = E.tonal_range(clip, max_frames=20)
        self.assertIsNotNone(stats)
        self.assertLessEqual(stats["p1"], stats["p25"])
        self.assertLessEqual(stats["p25"], stats["p50"])
        self.assertLessEqual(stats["p50"], stats["p75"])
        self.assertLessEqual(stats["p75"], stats["p99"])

        lm = E.lighting_stability(clip, fps=24)
        self.assertIsNotNone(lm)
        self.assertEqual(len(lm["frame_mad"]), 24)
        self.assertEqual(len(lm["frame_corr"]), 24)
        self.assertEqual(lm["frame_mad"][0], 0.0)
        # Verify cross-batch MAD at index 16 matches direct frame difference
        y15 = (0.299 * clip[15, :, :, 0] + 0.587 * clip[15, :, :, 1] + 0.114 * clip[15, :, :, 2]) * 255.0
        y16 = (0.299 * clip[16, :, :, 0] + 0.587 * clip[16, :, :, 1] + 0.114 * clip[16, :, :, 2]) * 255.0
        expected_mad16 = float((y16 - y15).abs().mean())
        self.assertAlmostEqual(lm["frame_mad"][16], expected_mad16, places=4)


class TestRelinkedWorkflow(unittest.TestCase):
    def test_v6_workflow_clean_relinked_and_schema_aligned(self):
        wf_path = ROOT / "workflows" / "h3_director_integrated_fast_quality_optimized_v6_dense_only.json"
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes = {n["id"]: n for n in wf["nodes"]}

        # Zero muted nodes, zero retired/deprecated nodes, zero null holes in links
        self.assertEqual([n["id"] for n in wf["nodes"] if n.get("mode", 0) != 0], [])
        self.assertTrue(all(l is not None for l in wf["links"]))
        removed = {"H3StoryboardSave", "H3StoryboardLoad", "H3SigmaRefine", "H3VideoShotSplit", "H3Preflight"}
        self.assertFalse(any(n.get("type") in removed for n in wf["nodes"]))
        self.assertEqual(len(wf["nodes"]), 33)
        self.assertEqual(len(wf["links"]), 38)

        # Active SaveVideo node wired to H3Director video output (slot 2)
        n18 = nodes[18]
        self.assertEqual(n18["type"], "SaveVideo")
        self.assertEqual(n18.get("mode", 0), 0)
        link38 = next(l for l in wf["links"] if l[0] == 38)
        self.assertEqual(link38[:5], [38, 700, 2, 18, 0])
        self.assertEqual(nodes[700]["outputs"][2]["links"], [38])
        self.assertEqual(n18["inputs"][0]["link"], 38)

        # Direct link N8 -> N44:1 replacing H3SigmaRefine
        link26 = next(l for l in wf["links"] if l[0] == 26)
        self.assertEqual(link26[:5], [26, 8, 0, 44, 1])

        # Consolidated built-ins enabled and stale ref_classify cleared
        n9 = nodes[9]
        self.assertEqual(n9["widgets_values_named"]["sigma_extra_steps"], 1)
        self.assertEqual(n9["widgets_values_named"]["drift_arrest"], 0.0)
        self.assertIs(n9["widgets_values_named"]["seam_remask"], False)
        self.assertEqual(n9["widgets_values"][6], 0.0)
        self.assertIs(n9["widgets_values"][8], False)
        self.assertEqual(len(n9["widgets_values"]), 15)
        n720 = nodes[720]
        self.assertIs(n720["widgets_values_named"]["save_storyboard"], True)
        self.assertEqual(len(n720["widgets_values"]), 8)
        n700 = nodes[700]
        self.assertEqual(n700["widgets_values_named"]["ref_classify"], "")
        self.assertEqual(n700["widgets_values_named"]["ref_multiview"], "replace")
        self.assertEqual(n700["widgets_values_named"]["handoff_seconds"], 1.625)
        self.assertEqual(n700["widgets_values"][7], 1.625)
        self.assertEqual(n700["widgets_values"][16], "")
        self.assertEqual(n700["widgets_values"][28], "replace")

        # check_workflow offline validation returns 0 problems
        cw = _load_check_workflow()
        schemas = cw.load_schemas()
        problems, _fixed = cw.check_file(str(wf_path), schemas, fix=False)
        self.assertEqual(problems, [])


class TestDitPinReleaseBeforeTe(unittest.TestCase):
    def test_release_patcher_ram_supports_direct_patcher_and_syncs_streams(self):
        events = []

        class _DirectPatcher:
            def partially_unload_ram(self, budget):
                events.append(("unload", budget))
                return 12 * 2 ** 30

        class _WrappedHolder:
            def __init__(self):
                self.patcher = _DirectPatcher()

        with patch.object(E.comfy.model_management, "sync_all_offload_streams",
                          side_effect=lambda: events.append(("sync",)), create=True):
            freed_direct = E._release_patcher_ram(_DirectPatcher())
            freed_wrapped = E._release_patcher_ram(_WrappedHolder())

        self.assertEqual(freed_direct, 12 * 2 ** 30)
        self.assertEqual(freed_wrapped, 12 * 2 ** 30)
        self.assertEqual([e[0] for e in events], ["sync", "unload", "sync", "unload"])

    def test_dit_pin_release_before_te_auto_thresholds_and_disable(self):
        class _FakeDiT:
            def __init__(self, pinned, loaded=0):
                self._pinned = pinned
                self._loaded = loaded
                self.calls = 0

            def pinned_memory_size(self):
                return self._pinned

            def loaded_ram_size(self):
                return self._loaded

            def partially_unload_ram(self, budget):
                self.calls += 1
                return self._pinned

        # 1. Segment 1: DiT holds no pin/ram yet -> silent skip
        d0 = _FakeDiT(0, 0)
        with patch.dict(os.environ, {"MARQUEE_RELEASE_DIT_PIN_BEFORE_TE": "auto"}):
            self.assertEqual(E._release_dit_pin_before_te({"model": d0}), 0)
        self.assertEqual(d0.calls, 0)

        # 2. Segment 2: low physical RAM (<18 GB) -> releases DiT pin
        d1 = _FakeDiT(12 * 2 ** 30, 12 * 2 ** 30)
        with patch.dict(os.environ, {"MARQUEE_RELEASE_DIT_PIN_BEFORE_TE": "auto"}), \
                patch.object(E, "free_ram_bytes", return_value=14 * 2 ** 30), \
                patch.object(E, "pin_bookkeeping", return_value={"max_pin": 13 * 2 ** 30, "total_pinned": 12 * 2 ** 30}), \
                patch.object(E, "memory_readout", return_value="mem ok"):
            self.assertEqual(E._release_dit_pin_before_te({"model": d1}), 12 * 2 ** 30)
        self.assertEqual(d1.calls, 1)

        # 3. Spacious machine (64 GB free, pin <70%) -> auto does not release
        d2 = _FakeDiT(2 * 2 ** 30, 2 * 2 ** 30)
        with patch.dict(os.environ, {"MARQUEE_RELEASE_DIT_PIN_BEFORE_TE": "auto"}), \
                patch.object(E, "free_ram_bytes", return_value=64 * 2 ** 30), \
                patch.object(E, "pin_bookkeeping", return_value={"max_pin": 32 * 2 ** 30, "total_pinned": 2 * 2 ** 30}):
            self.assertEqual(E._release_dit_pin_before_te({"model": d2}), 0)
        self.assertEqual(d2.calls, 0)

        # 4. Explicit disable -> never releases
        d3 = _FakeDiT(12 * 2 ** 30, 12 * 2 ** 30)
        with patch.dict(os.environ, {"MARQUEE_RELEASE_DIT_PIN_BEFORE_TE": "0"}):
            self.assertEqual(E._release_dit_pin_before_te({"model": d3}), 0)
        self.assertEqual(d3.calls, 0)


class TestManifestAndFrontendFixes(unittest.TestCase):
    def test_reuse_preserves_non_recovered_manifest_tail(self):
        nodes_src = (ROOT / "marquee_director" / "nodes.py").read_text(encoding="utf-8")
        # Confirm the old `if not _r.get("recovered"): continue` truncation bug is gone
        self.assertNotIn('if not isinstance(_r, dict) or not _r.get("recovered"):', nodes_src)
        self.assertIn("复用本段未改动上游，保留后续既有记录", nodes_src)

    def test_frontend_ui_collision_blur_container_and_api_prefix(self):
        import re
        from _frontend_source import read_frontend_js
        js = read_frontend_js(ROOT)
        # P0: Tab Bar uses dedicated .h3d-tabbar, zero collision with timeline .h3d-seg
        self.assertIn('h("div", "h3d-tabbar")', js)
        self.assertNotIn('h("div", "h3d-seg")', js)
        self.assertIn(".h3d-tabbar button", js)
        self.assertNotIn(".h3d-seg button", js)
        # Sticky shell & no stale v0.1 subtitle
        self.assertIn(".h3d-shell-hd", js)
        self.assertIn("position: sticky; top: 0;", js)
        self.assertNotIn("v0.1", js.split("function buildOverviewPanel")[1].split("function mountPanels")[0])
        # Zero active backdrop-filter: blur declarations in CSS
        css = re.search(r"const\s+CSS\s*=\s*`(.*?)`;", js, re.S).group(1)
        code_css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
        self.assertNotIn("backdrop-filter: blur", code_css)
        # Container query responsive layout
        self.assertIn("container-type: inline-size; container-name: h3d;", code_css)
        self.assertIn("@container h3d (max-width: 640px)", code_css)
        # All api.fetchApi / api.apiURL calls MUST NOT double-prefix /api/ (ComfyUI prepends /api)
        double_api = []
        bare_fetch = []
        for idx, line in enumerate(js.splitlines(), 1):
            s = line.strip()
            if s.startswith("*") or s.startswith("//"):
                continue
            if ("fetchApi(" in s or "apiURL(" in s) and "/api/" in s:
                double_api.append((idx, s))
            if re.search(r'\bfetch\(\s*["\']/h3/', s):
                bare_fetch.append((idx, s))
        self.assertEqual(double_api, [], msg=f"double /api/ prefix calls: {double_api}")
        self.assertEqual(bare_fetch, [], msg=f"bare fetch missing /api prefix: {bare_fetch}")
        self.assertIn('api.fetchApi("/h3/pack_preview"', js)
        self.assertIn('api.fetchApi("/h3/pack_export"', js)
        self.assertIn('api.fetchApi("/h3/pack_import"', js)
        self.assertIn('fetch("/api" + route)', js)

        # No .h3d-pill collision between top health pill and timeline status badge
        self.assertIn('h("button", "h3d-health-pill is-unknown")', js)
        self.assertIn('pill.className = "h3d-health-pill is-" + st;', js)
        pill_css_lines = [
            l.strip() for l in code_css.splitlines()
            if re.search(r"\.h3d-pill\b", l)
        ]
        self.assertTrue(pill_css_lines)
        self.assertTrue(
            all(".h3d-status .h3d-pill" in l for l in pill_css_lines),
            msg=f"unexpected .h3d-pill CSS rules: {pill_css_lines}",
        )

        # Visible-only section divider and no stale .h3d-sec--prompt
        self.assertIn(".h3d-sec:not([hidden]) ~ .h3d-sec:not([hidden])", code_css)
        self.assertNotIn(".h3d-sec + .h3d-sec", code_css)
        self.assertNotIn(".h3d-sec--prompt", code_css)

        # parserOnly hides dead health pill and single-tab bar
        self.assertIn("pill.hidden = true;", js)
        self.assertIn("tabbar.hidden = true;", js)

        # Suppress ComfyUI's dynamic $$node-text-preview overlay over video preview
        self.assertIn('"$$node-text-preview"', js)
        director_src = (ROOT / "marquee_director" / "director.py").read_text(encoding="utf-8")
        m_phase = re.search(r"def _phase_text\(.*?\n(?=\n#|\ndef )", director_src, re.S)
        self.assertIsNotNone(m_phase)
        self.assertNotIn("srv.send_progress_text(", m_phase.group(0))

        # 31/31 H3Director native widgets covered by PARAM_SECTIONS ∪ SILENT_WIDGETS
        wf = json.loads((ROOT / "workflows" / "h3_director_integrated_fast_quality_optimized_v6_dense_only.json").read_text(encoding="utf-8"))
        n700 = next(n for n in wf["nodes"] if n["id"] == 700)
        schema_widgets = set(n700["widgets_values_named"].keys())
        m_param = re.search(r"const PARAM_SECTIONS = \[(.*?)\n\];", js, re.S)
        m_silent = re.search(r"const SILENT_WIDGETS = \[(.*?)\n\];", js, re.S)
        covered = set(re.findall(r'name:\s*"([^"]+)"', m_param.group(1))) | set(re.findall(r'"([^"]+)"', m_silent.group(1)))
        missing_widgets = sorted(schema_widgets - covered)
        self.assertEqual(missing_widgets, [], msg=f"uncovered native widgets: {missing_widgets}")

        # 5 UI hierarchy & logic fixes: unique shell IDs, pause hidden media,
        # parserOnly re-hides pack_override, overview queries H3ChainSettings & reflects fatal issues
        self.assertIn('const uid = "h3d-n" + (node && node.id != null ? node.id : (++_h3dShellSeq)) + "-";', js)
        self.assertIn('s.id = uid + "panel-" + (++panelSeq);', js)
        self.assertIn('b.id = uid + "tab-" + v.id;', js)
        self.assertIn('s.querySelectorAll("video, audio").forEach((m) => {', js)
        self.assertIn('const hiddenNames = parserOnly', js)
        self.assertIn('["pack_override", "$$node-text-preview"]', js)
        self.assertIn('const chain = findNodeByClass("H3ChainSettings");', js)
        self.assertIn('const nPackFatal = packIssues.filter((it) => it.fatal).length;', js)
        self.assertIn('count: nPackFatal', js)
        self.assertIn('return (api && typeof api.apiURL === "function") ? api.apiURL(url) : "/api" + url;', js)

        # 3-lock overlay suppression for ComfyUI v0.50 Vue widgets ($$node-text-preview / progressText / textarea)
        self.assertIn("w.options = Object.assign({}, w.options || {}, { hidden: true });", js)
        self.assertIn("if (w.inputEl) w.inputEl.style.display = \"none\";", js)
        self.assertIn('.dom-widget[data-widget-id="', js)
        self.assertIn('root.classList.add(parserOnly ? "is-parser" : "is-director");', js)
        self.assertIn("[data-node-id]:has(.h3d.is-director) .widget-text-preview", code_css)
        self.assertIn("[data-node-id]:has(.h3d.is-director) .widget-markdown", code_css)
        self.assertIn('[data-node-id]:has(.h3d.is-director) [data-part="widget-textarea"]', code_css)
        self.assertIn('w.type === "progressText"', js)
        self.assertIn("v.disablePictureInPicture = true;", js)


if __name__ == "__main__":
    unittest.main(verbosity=2)
