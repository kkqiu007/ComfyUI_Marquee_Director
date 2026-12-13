# -*- coding: utf-8 -*-
"""v62 回归：剧本把整镜的「光 / 色」交给场景图 → 人物原肤色失真（2026-12-12）。

取证（曹贼的性价比v7，20:33:08 那一轮）：成片「人物受环境严重影响、原肤色失真」。
三处文字把整镜的光与色指向了场景图 ``<Picture 5>``，其中**第三处是节点自己加的**：

1. summary：    "…skin and cloth left as they are, all light and colour following <Picture 5>."
2. definitions："<Picture 5> is the reference image for the ancient bedroom scene, and the
                 room, its furniture, its candlelight and its colour are taken from <Picture 5> alone."
3. 节点给场景图补的 ``([Shot 1] first frame)`` 标注。

H3 的参考图是平铺注入的（``engine._reference_conditioning`` 压成 ``ref_image_0..n``，
没有角色、没有权重），所以"场景图说了算"在模型那里没有对手。量出来（``<Picture 1>``
= 人物四视图 cell 0 vs 成片 6.5 s 那帧，手挑同位置皮肤块）：R/G 1.52 → 1.76–1.80、
G/B 1.35 → 1.44–1.56、Lab 色度 19.8–29.4 → 29.8–32.6，而 L 只掉 2–4 —— **是调色被
带走，不是变暗**。

本文件钉三件事：
* :func:`prompt_pack.colour_authority_notes` 抓得到这三处，且**不误报**本包自己的
  规范句式（§6.7 的两句 + ``generic_scene`` 兜底句 —— 那是限制，不是授权）；
* ``_seg_retention`` 不再把作者写在场景图那一行的标注覆盖成 ``([Shot N] first frame)``；
* 导演节点的 ``_colour_authority_notes`` 只报不改，量不出尺寸就少报一条、绝不抛。

跑法（ComfyUI 的 python）::

    python tests/test_v62_colour_authority.py
"""
import io
import os
import sys
import unittest

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _cand in (HERE, ROOT):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

import test_director_flow_v21 as FLOW                       # noqa: E402
from marquee_director import prompt_pack as PP              # noqa: E402

#: v7 逐字的两句授权 + 节点补的标注（manifest 里的原文）。
V7_SUMMARY = ("Key light is candle at the side-rear near 2700 K with a thin rim on "
              "the figures, natural shadows held, skin and cloth left as they are, "
              "all light and colour following <Picture 5>.")
V7_DEFS = ("<Picture 5> is the reference image for the ancient bedroom scene, and "
           "the room, its furniture, its candlelight and its colour are taken from "
           "<Picture 5> alone.")
V7_LABEL = ("<Picture 5> ([Shot 1] first frame): fully_preserved - the scene is "
            "unchanged with no new props.")
SCENE_ROLES = {"5": {"subject": None, "scene": True}}
PERSON_ROLES = {"1": {"subject": "1", "scene": False}}

#: SKILL §6.7 的两句规范句式 + 本包自己的场景兜底句 —— 一条都不许报。
CANONICAL = (
    "The room, its furniture, its candlelight and the colour of the set are kept "
    "exactly as <Picture 5> shows them. "
    "The skin tone, makeup and wardrobe colours of <Subject 1> are kept exactly "
    "as <Picture 1> shows them. "
    "<Picture 5>: fully_preserved - the scene, its layout, props, colour "
    "temperature and light direction are fully retained, no jumps and no new "
    "props; every person's skin tone stays as that person's own reference "
    "picture shows it.")


class ColourAuthorityNotes(unittest.TestCase):
    def test_v7_three_carriers_all_caught(self):
        text = "\n".join([V7_DEFS, V7_SUMMARY, V7_LABEL])
        notes = PP.colour_authority_notes(text, SCENE_ROLES)
        joined = "\n".join(notes)
        self.assertEqual(len(notes), 4, notes)          # 2 授权 + 1 肤色打架 + 1 首帧标注
        self.assertEqual(joined.count("交给了场景图 <Picture 5>"), 2, notes)
        self.assertIn("all light and colour following <Picture 5>", joined, notes)
        self.assertIn("its colour are taken from <Picture 5> alone", joined, notes)
        self.assertIn("肤色/妆面", joined, notes)
        self.assertIn("first frame", joined, notes)

    def test_canonical_wording_is_silent(self):
        """§6.7 的规范句式与本包兜底句是**限制**而不是授权，一条都不许报。"""
        self.assertEqual(PP.colour_authority_notes(CANONICAL, SCENE_ROLES), [])

    def test_person_picture_authority_caught(self):
        notes = PP.colour_authority_notes(
            "All light and colour follow <Picture 1> in every shot.", PERSON_ROLES)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("交给了人物参考图 <Picture 1>", notes[0])

    def test_undeclared_pictures_stay_silent(self):
        """剧本没声明角色时无从判断，一条都不许报（避免满屏误报）。"""
        text = "All light and colour follow <Picture 5> in every shot."
        self.assertEqual(PP.colour_authority_notes(text, {}), [])

    def test_first_frame_label_only_for_scene(self):
        """人物图上的 first frame 标注不是本包会补的东西，不归这条判据管。"""
        text = "<Picture 1> ([Shot 1] first frame): fully_preserved - his face."
        self.assertEqual(PP.colour_authority_notes(text, PERSON_ROLES), [])

    def test_aspect_mismatch_only_when_measured(self):
        text = V7_LABEL
        wide = PP.colour_authority_notes(
            text, SCENE_ROLES, canvas=(736, 416), picture_sizes={5: (1536, 2720)})
        self.assertTrue(any("1536×2720" in n and "736×416" in n for n in wide), wide)
        same = PP.colour_authority_notes(
            text, SCENE_ROLES, canvas=(736, 416), picture_sizes={5: (1472, 832)})
        self.assertFalse(any("比例" in n for n in same), same)
        blind = PP.colour_authority_notes(text, SCENE_ROLES)
        self.assertFalse(any("比例" in n for n in blind), blind)

    def test_quote_window_follows_the_delegation_verb(self):
        """句首 140 字里看不到"跟着 <Picture 5>"那半句 —— 证据必须落在引文里。"""
        notes = PP.colour_authority_notes(V7_SUMMARY, SCENE_ROLES)
        self.assertIn("all light and colour following <Picture 5>", notes[0])


#: 一镜一段的最小 en-PACK；``%s`` 留给场景图那一行在 retention 里的写法。
FIXTURE = """\
subject_definitions:
<Subject 1> is the person in Picture 1 (Wang).
<Picture 3> is the reference image for the scene, an ancient bedroom at night.

summary:
[reference generation] A night scene in an ancient bedroom.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identical to Picture 1.
<Picture 1> (appears in [Shot 1]): fully_preserved - his face is identical to Picture 1.
%s

detailed_description:
No text, subtitles, captions, timecodes, watermarks or any graphic overlay appear anywhere in the frame.
CAMERA: static 35mm medium shot at eye level, locked off, no push, no pull.
LIGHTING: a single warm candle off frame left, deep shadow to the right, no fill.
[Shot 1] At 00:00.000, <Subject 1> stands in the doorway of the room in <Picture 3>, his face as in <Picture 1>.

overall_soundscape:
Distant watch drums, a candle wick splitting.

non_diegetic_music:
N/A
"""


def _retention(scene_line):
    segs, _meta, _issues = PP.parse_pack(
        FIXTURE % scene_line, language="en", default_duration=11.0, auto_fix=True)
    return segs[0]["fields"]["retention_analysis"]


class RetentionLabel(unittest.TestCase):
    def test_author_annotation_is_kept(self):
        out = _retention("<Picture 3> (scene reference): fully_preserved - the room is kept whole.")
        self.assertIn("<Picture 3> (scene reference): fully_preserved", out)
        self.assertNotIn("first frame", out)

    def test_node_label_when_author_wrote_none(self):
        out = _retention("<Picture 3>: fully_preserved - the room is kept whole.")
        self.assertIn("<Picture 3> ([Shot 1] first frame): fully_preserved", out)

    def test_person_picture_label_unchanged(self):
        """人物参考图**不带** appears in —— 那是节点故意不给图的，行为一个字不变。"""
        out = _retention("<Picture 3>: fully_preserved - the room is kept whole.")
        self.assertIn("<Picture 1>: fully_preserved", out)
        self.assertNotIn("<Picture 1> (appears in", out)

    def test_scene_fallback_scopes_the_colour(self):
        """作者没写场景图那一行时，兜底句必须把肤色归给人物参考图。"""
        src = PP._seg_retention(
            {"subject_definitions": "<Picture 3> is the reference image for the scene."},
            "[Shot 1] At 00:00.000, the room of <Picture 3>.")
        self.assertIn("skin tone", src)
        self.assertIn("fully retained", src)

    def test_four_declarations_on_one_line(self):
        """四条声明挤在同一行时，按行扫只认第一条 —— 人像会被当成场景图。"""
        one_line = ("<Picture 1> is the reference image for Subject 1. "
                    "<Picture 2> is the reference image for Subject 2. "
                    "<Picture 3> is the reference image for the ancient bedroom scene. "
                    "<Picture 4> is the reference image for Subject 3.")
        src = PP._seg_retention(
            {"subject_definitions": one_line},
            "[Shot 1] At 00:00.000, he stands in the room of <Picture 3>, his face as in <Picture 1>.")
        self.assertIn("<Picture 3> ([Shot 1] first frame)", src)
        self.assertNotIn("<Picture 1> ([Shot", src)


def _director_ns():
    ns = {"prompt_pack_mod": PP, "log": lambda *a, **k: None}
    FLOW._load_defs(FLOW.SOURCE / "director.py", {"_colour_authority_notes"}, ns)
    return ns


class _FakeImage(object):
    def __init__(self, shape):
        self.shape = shape


class DirectorWrapper(unittest.TestCase):
    def test_reports_per_shot_and_never_raises(self):
        ns = _director_ns()
        plans = [{"prompt": "\n".join([V7_DEFS, V7_SUMMARY, V7_LABEL])}]
        notes = ns["_colour_authority_notes"](
            plans, ["S01"], {"ref_roles": SCENE_ROLES},
            raw_slots={5: _FakeImage((1, 2720, 1536, 3))},
            settings={"width": 736, "height": 416})
        self.assertTrue(notes)
        self.assertTrue(all(n.startswith("分镜 S01：") for n in notes), notes)
        self.assertTrue(any("1536×2720" in n for n in notes), notes)

        # 量不出尺寸 / 没有角色声明 / 传了脏东西：少报或全不报，但绝不抛。
        self.assertEqual(ns["_colour_authority_notes"](plans, ["S01"], None), [])
        self.assertEqual(
            ns["_colour_authority_notes"](plans, ["S01"], {"ref_roles": {}}), [])
        blind = ns["_colour_authority_notes"](
            plans, ["S01"], {"ref_roles": SCENE_ROLES},
            raw_slots={5: object()}, settings={})
        self.assertTrue(blind)
        self.assertFalse(any("比例" in n for n in blind), blind)


if __name__ == "__main__":
    unittest.main(verbosity=2)
