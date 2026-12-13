# -*- coding: utf-8 -*-
"""段长超本机上限 → normalize 自动贴合（2026-12-13 用户口径）。

背景：实测本机 ``MARQUEE_MAX_GEN_SECONDS=12`` 时，作者写「11s 新增」的段
在链网格上要 14.375 s / 345 帧，导演节点 ``_oversize_guard`` 硬停。此前作者
得手工把每个这类段的段标题、summary 时长句、段末时间码逐处改掉 —— 全是无
创作成分的体力活。本文件钉住：这些数值对齐已收进 normalize 的自动转化，
而段界、切点、台词与描述文本一个字不动。

裸解析路径（``parse_pack`` 直调、``fit_ceiling=False``）保持"只报不改"，
由 ``test_v63_gen_cap_budget.py`` 钉住，本文件不重复。

跑法（ComfyUI python）::

    python tests/test_v64_ceiling_fit.py
"""
import io
import json
import os
import sys
import unittest
from unittest import mock

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _cand in (HERE, ROOT):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

import test_director_flow_v21 as FLOW                       # noqa: E402
from marquee_director import normalize as NZ                # noqa: E402
from marquee_director import prompt_pack as PP              # noqa: E402
from marquee_director import storyboard as SB               # noqa: E402

SEGMENT = """\
subject_definitions:
<Subject 1> is the person in <Picture 1> (Wang).
<Picture 1> is the reference image for Subject 1.

summary:
%s

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - identical to Picture 1.
<Picture 1>: fully_preserved.

detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame.
Style: a static 35mm eye-level shot in a candlelit room.
%s

overall_soundscape:
Candle crackle and a distant watch drum.

non_diegetic_music:
N/A
"""

FIRST = ("[Shot 1] 00:00.000 A man stands in a doorway. "
         "[Shot 2] At 00:08.000 he holds still; no spoken word or cut occurs "
         "in the closing 1.625 seconds.")
NEXT = ("[Shot 1] 00:00.000 The segment opens on an exact replay of the closing "
        "1.625 seconds of the preceding take and carries that motion straight "
        "through, so the join is invisible.\n"
        "[Shot 2] At 00:01.625 he turns and walks toward the window. "
        "[Shot 3] At 00:04.200 he speaks, then the camera pushes in slowly. "
        "(S1) says: <d>[Chinese] 汝与曹贼何异？</d> from 00:04.200 to 00:06.400, "
        "unhurried.\n"
        "[Shot 4] At 00:07.600 he holds still until 00:11.000; no spoken word "
        "or cut occurs in the closing 1.625 seconds.")


def _pack(second_title="11s+1.6=12.6"):
    return ("########## S01 / 8.6s / EN ##########\n"
            + SEGMENT % ("[reference generation] A night scene.", FIRST)
            + "\n########## S02 / %s / EN ##########\n" % second_title
            + SEGMENT % ("[reference generation] A night scene. "
                         "This segment continues from the end of the preceding "
                         "take. New duration 11 seconds, replaying 1.625 seconds "
                         "at the top, generated duration 12.625 seconds.", NEXT))


def _norm(text, limit="12"):
    env = {"MARQUEE_MAX_GEN_SECONDS": limit} if limit else {}
    with mock.patch.dict(os.environ, env, clear=False):
        if limit is None:
            os.environ.pop("MARQUEE_MAX_GEN_SECONDS", None)
        return NZ.normalize(text, language="en", default_duration=11.0,
                            auto_fix=True, gen_limit=SB.gen_limit())


class CeilingFit(unittest.TestCase):
    def test_over_limit_is_fitted_not_reported(self):
        res = _norm(_pack())
        self.assertEqual(len(res.segments), 2)
        self.assertFalse([i for i in res.issues
                          if getattr(i, "code", "") == "gen_over_limit"])
        seg = res.segments[1]
        self.assertEqual(seg["new_seconds_nominal"], 10.6)
        self.assertEqual(seg["gen_seconds"], 12.25)
        self.assertEqual(seg["ceiling_fit"]["from"], 11.0)
        self.assertTrue(any("11s → 10.6s" in c for c in res.changes))

    def test_title_and_summary_are_rewritten(self):
        res = _norm(_pack())
        self.assertIn("########## S02 / 10.6s+1.6=12.2 / EN ##########",
                      res.pack_text)
        self.assertIn("New duration 10.6 seconds, replaying 1.625 seconds at "
                      "the top, generated duration 12.225 seconds",
                      res.pack_text)
        self.assertNotIn("New duration 11 seconds", res.pack_text)

    def test_body_end_clock_is_clamped_but_cuts_and_dialogue_are_not(self):
        res = _norm(_pack())
        detail = res.segments[1]["fields"]["detailed_description"]
        # 段末越界声明收回生成终点；镜头起点与台词窗不动。
        self.assertIn("until 00:12.250", detail)
        self.assertIn("At 00:04.200 he speaks", detail)
        self.assertIn("from 00:04.200 to 00:06.400", detail)
        self.assertIn("At 00:07.600 he holds still", detail)

    def test_author_text_is_untouched(self):
        res = _norm(_pack())
        a = res.segments[1]["fields"]["detailed_description"]
        self.assertIn("he turns and walks toward the window", a)
        self.assertIn("汝与曹贼何异？", a)
        # 作者文本在 retention_analysis 里，也不该被动；描述文本不该被新增/删改。
        self.assertIn("identical to Picture 1",
                      res.segments[1]["fields"]["retention_analysis"])

    def test_under_limit_is_untouched(self):
        res = _norm(_pack("10.6s+1.6=12.2"))
        self.assertFalse(any(s.get("ceiling_fit") for s in res.segments))
        self.assertFalse(any("段长超本机" in c for c in res.changes))

    def test_default_cap_leaves_a_legal_11s_alone(self):
        res = _norm(_pack(), limit=None)
        self.assertFalse(any(s.get("ceiling_fit") for s in res.segments))
        self.assertEqual(res.segments[1]["new_seconds_nominal"], 11.0)

    def test_idempotent(self):
        first = _norm(_pack())
        second = _norm(first.pack_text)
        self.assertEqual(second.pack_text, first.pack_text)
        self.assertFalse(any(s.get("ceiling_fit") for s in second.segments))

    def test_no_gen_over_limit_reaches_the_director(self):
        """贴合后 to_shots_json 的每段必须过导演层的闸门，不再排队才硬停。"""
        res = _norm(_pack())
        info = PP.to_shots_json(res.segments)
        for shot in info["shots_info"]:
            self.assertLessEqual(float(shot.get("duration") or 0.0) + 1.625,
                                 12.25 + 0.001)


if __name__ == "__main__":
    unittest.main(verbosity=2)
