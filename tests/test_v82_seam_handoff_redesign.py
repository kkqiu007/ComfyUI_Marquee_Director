# -*- coding: utf-8 -*-
"""Regression & unit tests for v82 seam black-dip prevention and 17k+5 handoff upgrades."""
import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

from comfy.nested_tensor import NestedTensor  # noqa: E402
from marquee_director import continuity, engine, prompt_pack, video_io  # noqa: E402


class PromptPackTailFadeGuardTests(unittest.TestCase):
    def test_strip_preserves_main_clause_and_drops_tail_dim(self):
        src = (
            "Low-tempo late-night jazz-soul: brushed drums at 64 bpm, "
            "slows by half a step when the two figures reach the bed, "
            "and drops out for the last two seconds while the image dims."
        )
        cleaned, dropped = prompt_pack.strip_non_final_tail_fades(src)
        self.assertTrue(dropped)
        self.assertIn("brushed drums at 64 bpm", cleaned)
        self.assertIn("slows by half a step", cleaned)
        self.assertNotIn("drops out", cleaned.lower())
        self.assertNotIn("image dims", cleaned.lower())
        self.assertTrue(cleaned.endswith("."))
        # idempotent
        cleaned2, dropped2 = prompt_pack.strip_non_final_tail_fades(cleaned)
        self.assertEqual(cleaned2, cleaned)
        self.assertEqual(dropped2, [])

    def test_strip_protects_dialogue_block(self):
        src = 'She speaks softly: <d>[Chinese] 最后两秒淡出画面渐暗</d> and holds her gaze.'
        cleaned, dropped = prompt_pack.strip_non_final_tail_fades(src)
        self.assertEqual(dropped, [])
        self.assertEqual(cleaned, src)

    def test_validate_segment_flags_non_final_but_allows_final(self):
        fields = {
            "subject_definitions": "<Subject 1> is a woman in <Picture 1>.",
            "summary": "[reference generation] Warm suite.",
            "retention_analysis": "<Picture 1>: fully_preserved.",
            "detailed_description": "No on-screen text. Two adults stand by the window.",
            "overall_soundscape": "Soft steady rain.",
            "non_diegetic_music": (
                "Jazz-soul bed, and drops out for the last two seconds while the image dims."
            ),
        }
        seg = {
            "id": "S01",
            "fields": dict(fields),
            "gen_seconds": 10.125,
            "new_seconds": 10.125,
            "replay_in": 0.0,
            "handoff_seconds": 1.625,
            "hard_cut": False,
        }
        issues_non_final = prompt_pack.validate_segment(seg, is_last=False)
        self.assertTrue(any("淡黑/断流" in str(x) for x in issues_non_final), issues_non_final)
        issues_final = prompt_pack.validate_segment(seg, is_last=True)
        self.assertFalse(any("淡黑/断流" in str(x) for x in issues_final), issues_final)

    def test_validate_chain_allows_final_only_tail_fade(self):
        base_music = (
            "Low-tempo jazz-soul under the scene: brushed drums at 64 bpm, "
            "upright bass."
        )
        final_music = (
            "Low-tempo jazz-soul under the scene: brushed drums at 64 bpm, "
            "upright bass, and drops out for the last two seconds while the image dims."
        )
        segs = [
            {
                "id": "S01",
                "fields": {
                    "detailed_description": "No on-screen text. Shot 1.",
                    "non_diegetic_music": base_music,
                },
            },
            {
                "id": "S02",
                "fields": {
                    "detailed_description": "No on-screen text. Shot 2.",
                    "non_diegetic_music": final_music,
                },
            },
        ]
        issues = prompt_pack.validate_chain(segs)
        self.assertFalse(any("MUSIC block 不一致" in str(x) for x in issues), issues)

        segs[1]["fields"]["non_diegetic_music"] = "Heavy rock guitar solo."
        issues_real_diff = prompt_pack.validate_chain(segs)
        self.assertTrue(any("MUSIC block 不一致" in str(x) for x in issues_real_diff),
                        issues_real_diff)


class ContinuityBlackDipTests(unittest.TestCase):
    def test_tail_black_dip_detects_fade_and_ignores_dark_or_flat(self):
        # Bright body (0.35) fading to near black (0.02)
        seq = np.full(120, 0.35, dtype=np.float32)
        seq[-15:] = np.linspace(0.35, 0.02, 15, dtype=np.float32)
        info = continuity.tail_black_dip(seq, tail_frames=39, replay_frames=0)
        self.assertIsNotNone(info)
        self.assertTrue(info["dip"])
        self.assertIsNotNone(continuity.tail_black_dip_note(info))

        # Constant dark scene must NOT trigger
        dark = np.full(120, 0.08, dtype=np.float32)
        info_dark = continuity.tail_black_dip(dark, tail_frames=39, replay_frames=0)
        self.assertIsNotNone(info_dark)
        self.assertFalse(info_dark["dip"])
        self.assertIsNone(continuity.tail_black_dip_note(info_dark))

        # Flat bright scene must NOT trigger
        flat = np.full(120, 0.35, dtype=np.float32)
        info_flat = continuity.tail_black_dip(flat, tail_frames=39, replay_frames=0)
        self.assertIsNotNone(info_flat)
        self.assertFalse(info_flat["dip"])

    def test_continuity_verdict_marks_seam_black_dip(self):
        rng = np.random.RandomState(42)
        base = rng.rand(16, 16).astype(np.float32) * 0.25 + 0.25  # mean ~0.375
        prev = np.stack([np.clip(base + rng.normal(0, 0.002, base.shape), 0, 1)
                         for _ in range(48)], axis=0)
        # Fade last 12 frames of prev down to near black
        for i, scale in enumerate(np.linspace(1.0, 0.05, 12)):
            prev[36 + i] = prev[36 + i] * scale
        # cur replays prev[-12:] then fades back up from black to normal brightness
        cur_replay = prev[-12:].copy()
        cur_body = np.stack([np.clip(base + rng.normal(0, 0.002, base.shape), 0, 1)
                             for _ in range(28)], axis=0)
        for i, scale in enumerate(np.linspace(0.08, 1.0, 10)):
            cur_body[i] = cur_body[i] * scale
        cur = np.concatenate([cur_replay, cur_body], axis=0)

        verdict = continuity.continuity_verdict(
            prev, cur, expected_replay=12)
        self.assertEqual(verdict["verdict"], "black_dip", verdict)
        self.assertTrue(verdict["seam_black_dip"])
        self.assertLess(verdict["seam_min_luma"], 0.10)
        scored = continuity.score_candidate(prev, cur, expected_replay=12)
        self.assertEqual(scored["seam_score"], 0.0)


class BidirectionalLatentTailPinTests(unittest.TestCase):
    def _make_latent(self, t_total=32, audio_t=100, h=4, w=4):
        v = torch.zeros((1, 24, t_total, h, w), dtype=torch.float32)
        a = torch.zeros((1, 32, 2, audio_t), dtype=torch.float32)
        return {"samples": NestedTensor((v, a))}

    def test_bidirectional_prefix_and_tail_masks_coexist(self):
        # 32 tokens: start_anchor 12 tokens [0..12), free [12..20), end_anchor 12 tokens [20..32)
        # Note: 20 % 5 == 0 (exact 17k+5 cycle phase 0)
        lat = self._make_latent(t_total=32, audio_t=120)
        start_v = torch.full((1, 24, 12, 4, 4), 2.0, dtype=torch.float32)
        start_a = torch.full((1, 32, 2, 40), 3.0, dtype=torch.float32)
        lat, p_tok, p_aud = engine.apply_latent_continue(
            lat, {"video_latent": start_v, "audio_latent": start_a},
            seam_min_mask=0.10, seam_release=0.80)
        self.assertEqual(p_tok, 12)
        self.assertEqual(p_aud, 40)

        end_v = torch.full((1, 24, 12, 4, 4), -4.0, dtype=torch.float32)
        lat, e_tok = engine.apply_latent_tail_pin(
            lat, {"video_latent": end_v}, seam_min_mask=0.10, seam_release=0.80)
        self.assertEqual(e_tok, 12)

        v_out, a_out = lat["samples"].unbind()
        vm_out, am_out = lat["noise_mask"].unbind()
        # Video values pinned at both ends, untouched in middle
        self.assertTrue(torch.allclose(v_out[:, :, :12], start_v))
        self.assertTrue(torch.allclose(v_out[:, :, 12:20], torch.zeros_like(v_out[:, :, 12:20])))
        self.assertTrue(torch.allclose(v_out[:, :, 20:], end_v))
        # Prefix mask: 0.10 -> 0.80, middle: 1.0, tail mask: 0.80 -> 0.10
        self.assertAlmostEqual(float(vm_out[0, 0, 0, 0, 0]), 0.10, places=5)
        self.assertAlmostEqual(float(vm_out[0, 0, 11, 0, 0]), 0.80, places=5)
        self.assertTrue(torch.allclose(vm_out[:, :, 12:20], torch.ones_like(vm_out[:, :, 12:20])))
        self.assertAlmostEqual(float(vm_out[0, 0, 20, 0, 0]), 0.80, places=5)
        self.assertAlmostEqual(float(vm_out[0, 0, 31, 0, 0]), 0.10, places=5)
        # Audio untouched at tail
        self.assertTrue(torch.allclose(a_out[..., :40], start_a))
        self.assertTrue(torch.allclose(a_out[..., 40:], torch.zeros_like(a_out[..., 40:])))
        self.assertTrue(torch.allclose(am_out[..., 40:], torch.ones_like(am_out[..., 40:])))

    def test_rejects_off_grid_and_overlapping_tail(self):
        lat = self._make_latent(t_total=32, audio_t=120)
        # 32 - 11 = 21, 21 % 5 == 1 -> off-grid must raise
        with self.assertRaises(ValueError):
            engine.apply_latent_tail_pin(
                lat, {"video_latent": torch.zeros((1, 24, 11, 4, 4))})
        # Overlap prefix must raise
        lat, _, _ = engine.apply_latent_continue(
            lat, {"video_latent": torch.zeros((1, 24, 17, 4, 4))})
        with self.assertRaises(ValueError):
            engine.apply_latent_tail_pin(
                lat, {"video_latent": torch.zeros((1, 24, 17, 4, 4))})


class VideoBlendAndAudioXfadeTests(unittest.TestCase):
    def test_streamed_frames_ncc_blend_and_hard_cut_gate(self):
        rng = np.random.RandomState(7)
        tex = torch.from_numpy((rng.rand(32, 32, 3) * 0.4 + 0.3).astype(np.float32))
        seg1 = tex.unsqueeze(0).repeat(12, 1, 1, 1)
        # Slightly brightened copy of same content (high NCC, small luma diff)
        seg2_aligned = (tex.unsqueeze(0).repeat(15, 1, 1, 1) + 0.04).clamp(0.0, 1.0)
        # Completely unrelated pattern for hard-cut gate
        other = torch.from_numpy((rng.rand(32, 32, 3) * 0.4 + 0.3).astype(np.float32))
        seg2_cut = other.unsqueeze(0).repeat(15, 1, 1, 1)

        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "s1.mp4")
            p2a = os.path.join(tmp, "s2a.mp4")
            p2c = os.path.join(tmp, "s2c.mp4")
            orig_load = video_io.load_clip
            orig_fc = video_io.frame_count
            mapping = {p1: seg1, p2a: seg2_aligned, p2c: seg2_cut}
            try:
                video_io.load_clip = lambda path, prefer_wav=False: (mapping[path], None)
                video_io.frame_count = lambda path: int(mapping[path].shape[0])

                # Aligned join blends last 5 frames smoothly; total frame count unchanged
                sf = video_io._StreamedFrames([(p1, 0), (p2a, 5)], 32, 32, seam_blend=5)
                out = sf.materialize()
                self.assertEqual(int(out.shape[0]), 12 + 10)
                mid_val = float(out[9].mean())  # middle of blended 5-frame overlap [7..11]
                self.assertGreater(mid_val, float(seg1[0].mean()) + 0.005)
                self.assertLess(mid_val, float(seg2_aligned[0].mean()) - 0.005)

                # Hard-cut join fails NCC gate -> untouched (zero ghosting)
                sf_cut = video_io._StreamedFrames([(p1, 0), (p2c, 5)], 32, 32, seam_blend=5)
                out_cut = sf_cut.materialize()
                self.assertEqual(int(out_cut.shape[0]), 12 + 10)
                self.assertTrue(torch.allclose(out_cut[7:12], seg1[7:12]))

                # seam_blend=0 falls back to hard cut even for aligned frames
                sf_off = video_io._StreamedFrames([(p1, 0), (p2a, 5)], 32, 32, seam_blend=0)
                out_off = sf_off.materialize()
                self.assertTrue(torch.allclose(out_off[7:12], seg1[7:12]))
            finally:
                video_io.load_clip = orig_load
                video_io.frame_count = orig_fc

    def test_audio_crossfade_preserves_length_and_continuity(self):
        sr = 32000
        n = 4800
        w = int(round(sr * video_io.SEAM_XFADE_MS / 1000.0))
        t1 = torch.arange(n, dtype=torch.float32) / float(sr)
        t2 = torch.arange(n + w, dtype=torch.float32) / float(sr)
        sig1 = (0.25 * torch.sin(2.0 * math.pi * 220.0 * t1)).unsqueeze(0).unsqueeze(0)
        sig2_full = (0.25 * torch.sin(2.0 * math.pi * 220.0 * (t2 + (n - w) / float(sr)))).unsqueeze(0).unsqueeze(0)
        lead2 = sig2_full[..., :w].clone()
        piece2 = sig2_full[..., w:].clone()

        pieces = [sig1.clone(), piece2.clone()]
        xfaded = video_io._crossfade_seam_audio(pieces, [None, lead2], sr)
        self.assertEqual(xfaded, {0})
        video_io._weld_seam_fades(pieces, sr, skip_joins=xfaded)
        joined = torch.cat(pieces, dim=-1)
        self.assertEqual(int(joined.shape[-1]), n * 2)
        # No digital silence dip at the seam boundary (sample index n-1 -> n)
        seam_rms = float(joined[..., n - 32:n + 32].pow(2).mean().sqrt())
        self.assertGreater(seam_rms, 0.12)

        # Without lead (hard cut), fallback keeps exact length and leaves xfaded empty
        pieces_hc = [sig1.clone(), piece2.clone()]
        xfaded_hc = video_io._crossfade_seam_audio(pieces_hc, [None, None], sr)
        self.assertEqual(xfaded_hc, set())
        video_io._weld_seam_fades(pieces_hc, sr, skip_joins=xfaded_hc)
        self.assertEqual(int(torch.cat(pieces_hc, dim=-1).shape[-1]), n * 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
