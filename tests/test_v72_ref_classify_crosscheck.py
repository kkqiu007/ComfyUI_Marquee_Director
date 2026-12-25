# -*- coding: utf-8 -*-
"""v72 回归：``ref_classify`` 的 ``kind`` ↔ 剧本声明的 ``<Picture N>`` 交叉检查。

背景（2026-12-24，正在渲的 v15 工作流）：剧本写

    <Picture 3> is the reference image for Subject 3.
    <Picture 4> is the reference image for the ancient bedroom scene.

而导演台「参考图分类」填的是 slot3=``场景·古卧室``、slot4=``人物·Subject 3`` ——
**两份输入正好互换**。第 32 轮的 :func:`_ref_role_notes` 一条都没报：它只遍历
``role["scene"]`` 为真的槽，判据是那一槽**接进来的图**是不是白底；这里图接对了
（槽 4 确实是场景图），旧判据在它自己那一侧找不到矛盾，而作者手填的 ``kind``
压根没进比较。

这里钉死七件事：

1. v15 的互换必须报，且**两条都报**（两个方向都要抓到）；
2. 同义词要认：剧本说 person、kind 写「人物」（不是前端规范值「角色」）不得报；
3. 道具 ↔ 人物**不报**：一张服装/道具参考被剧本认领给某个 Subject 是正常写法；
4. 任一边没声明、词不认识、``ref_classify`` 是坏 JSON / 非列表 / 脏 slot，一律空列表
   且不抛 —— 既有工作流的报告与日志逐字节不变；
5. 白底统计量只作旁证：落在 ``[LIMIT/4, LIMIT)`` 中间带时文案里不得出现「实测」；
6. **不得夸大后果**：``kind`` 只进显示标签、不进提示词，文案必须写明这一点；
7. ``_ref_kind_class`` 的英文按词边界匹配（``property`` 不得命中 ``prop``）。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v72_ref_classify_crosscheck.py
"""
import ast
import json
import re
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"

DIR_FUNCS = {"_white_background_fraction", "_ref_kind_class",
             "_ref_classify_role_notes", "_ref_role_notes"}
DIR_ASSIGNS = {"_WHITE_BG_SCENE_LIMIT", "_REF_KIND_PERSON",
               "_REF_KIND_SCENE", "_REF_KIND_PROP"}

PP_FUNCS = {"picture_roles", "_picture_role"}
PP_ASSIGNS = {"_PIC_TOKEN_RE", "_SUBJ_TOKEN_RE", "_SCENE_ROLE_RE",
              "_SCENE_DECL_RE", "_SCENE_PLACE_RE", "_SENTENCE_SPLIT_RE"}


def _pick(path, funcs, assigns):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    picked = [node for node in tree.body
              if (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                  and node.name in funcs)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in assigns
                          for t in node.targets))]
    got_funcs = {n.name for n in picked if isinstance(n, ast.FunctionDef)}
    got_names = {t.id for n in picked if isinstance(n, ast.Assign)
                 for t in n.targets if isinstance(t, ast.Name)}
    missing = (funcs - got_funcs) | (assigns - got_names)
    if missing:
        raise AssertionError("missing defs in %s: %s" % (path, missing))
    return picked


def _load():
    ns = {"torch": __import__("torch"),
          "re": re,
          "ref_images_mod": types.SimpleNamespace(slot_label=lambda i: "图片%d" % i)}
    picked = _pick(SOURCE / "director.py", DIR_FUNCS, DIR_ASSIGNS)
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE / "director.py"),
                 "exec"), ns)
    return ns


NS = _load()
white_frac = NS["_white_background_fraction"]
kind_class = NS["_ref_kind_class"]
cross_notes = NS["_ref_classify_role_notes"]
role_notes = NS["_ref_role_notes"]
LIMIT = NS["_WHITE_BG_SCENE_LIMIT"]

_PP_NS = {"re": re}
_picked = _pick(SOURCE / "prompt_pack.py", PP_FUNCS, PP_ASSIGNS)
_mod = ast.Module(body=_picked, type_ignores=[])
exec(compile(ast.fix_missing_locations(_mod), str(SOURCE / "prompt_pack.py"), "exec"),
     _PP_NS)
picture_roles = _PP_NS["picture_roles"]

# v15 的真实现场：剧本 3=人物 / 4=场景（场景被登记成 Subject 4），
# 分类表却是 3=场景·古卧室 / 4=人物·Subject 3。
ROLES_V15 = {"3": {"subject": "3", "scene": False},
             "4": {"subject": "4", "scene": True}}
CLASSIFY_SWAPPED = json.dumps(
    [{"slot": 3, "kind": "场景", "name": "古卧室", "mode": "auto"},
     {"slot": 4, "kind": "人物", "name": "Subject 3", "mode": "auto"}],
    ensure_ascii=False)
CLASSIFY_AGREEING = json.dumps(
    [{"slot": 3, "kind": "人物", "name": "Subject 3", "mode": "auto"},
     {"slot": 4, "kind": "场景", "name": "古卧室", "mode": "auto"}],
    ensure_ascii=False)


def _white(frac_bright=0.60):
    """一块"白底定妆照"：``frac_bright`` 的像素三通道全 >0.90。"""
    import torch
    t = torch.full((1, 200, 400, 3), 0.5)
    rows = int(200 * frac_bright)
    t[:, :rows, :, :] = 1.0
    return t


def _scene():
    """整幅都是画面的场景图（最亮通道 0.85，一个背景像素都不算）。"""
    import torch
    return torch.linspace(0.05, 0.85, 200).view(1, 200, 1, 1).repeat(1, 1, 400, 3)


SLOTS_V15 = {3: _white(0.50), 4: _scene()}


class KindClassification(unittest.TestCase):
    def test_frontend_canonical_and_author_synonyms(self):
        self.assertEqual(kind_class("角色"), "person")
        self.assertEqual(kind_class("人物"), "person")     # v15 里作者手填的写法
        self.assertEqual(kind_class("场景"), "scene")
        self.assertEqual(kind_class("道具"), "prop")
        self.assertEqual(kind_class("Character sheet"), "person")
        self.assertEqual(kind_class("bedroom scene"), "scene")

    def test_english_matches_on_word_boundary_only(self):
        """``property`` 不得命中 ``prop``、``scenery`` 不得命中 ``scene``。"""
        self.assertEqual(kind_class("property"), "")
        self.assertEqual(kind_class("scenery-ish"), "")
        self.assertEqual(kind_class("alocation"), "")
        self.assertEqual(kind_class("props"), "prop")      # 复数后缀要认
        self.assertEqual(kind_class("location"), "scene")
        self.assertEqual(kind_class(""), "")
        self.assertEqual(kind_class(None), "")
        self.assertEqual(kind_class(123), "")


class PictureRolesSceneUpgrade(unittest.TestCase):
    """★ 本仓最要命的一条：``scene`` 位必须能从后到的声明句升级上来。

    v15 实测的剧本把场景**登记成一个 Subject 槽**（``<Subject 4> is the ancient
    bedroom scene shown in <Picture 4>``）。对照表那行先建档的是逗号碎片
    「``<Picture 4> = Subject 4,``」—— 有 subject、无场景词 —— 旧合并规则认为
    "已经有 subject 就不算信息量大"，把后面的场景声明挡在门外，于是
    ``ref_roles["4"]["scene"]`` 永远是 False，而 :func:`_ref_role_notes`
    只遍历 ``scene`` 为真的槽 → **对整部片子静默**，槽位真接反也报不出来。
    """

    HEADER = "<Picture 4> = Subject 4, the ancient bedroom scene (scene reference only)"
    DECL = ("<Subject 4> is the ancient bedroom scene shown in <Picture 4>; it is "
            "the environment and set reference for the whole film, showing only "
            "the room, its furniture and its candlelight.")

    def test_header_fragment_alone_is_not_enough(self):
        """先记录这条基线：光看对照表碎片，旧行为确实认不出场景。"""
        roles = picture_roles(self.HEADER)
        self.assertEqual(roles["4"]["subject"], "4")
        self.assertFalse(roles["4"]["scene"])

    def test_declaration_upgrades_scene(self):
        roles = picture_roles(self.HEADER + "\n\n" + self.DECL)
        self.assertTrue(roles["4"]["scene"], roles)
        self.assertEqual(roles["4"]["subject"], "4")   # 升级不得丢掉 subject

    def test_reverse_document_order_upgrades_too(self):
        """声明句在前、对照表在后，结果必须一样（不依赖段落顺序）。"""
        roles = picture_roles(self.DECL + "\n\n" + self.HEADER)
        self.assertTrue(roles["4"]["scene"])
        self.assertEqual(roles["4"]["subject"], "4")

    def test_bare_mention_never_flips_a_person_picture(self):
        """纯提及（既无 Subject 认领、也不是声明句）不得把人物图翻成场景图。"""
        roles = picture_roles(
            "<Picture 2> is the reference image for Subject 2, the lawyer.\n"
            "<Picture 2> is kept in every scene.")
        self.assertEqual(roles["2"], {"subject": "2", "scene": False})

    def test_scene_record_is_never_downgraded(self):
        roles = picture_roles(
            self.DECL + "\n"
            "<Picture 4> is kept.\n"
            "all light and colour follow <Picture 4>.")
        self.assertTrue(roles["4"]["scene"])

    def test_upgraded_roles_unblock_the_v32_guard(self):
        """后果对账：升级之后，第 32 轮的白底判据才真的能看见槽 4 接反。"""
        info = {"ref_roles": picture_roles(self.HEADER + "\n\n" + self.DECL)}
        wrong = {4: _white(0.50)}                       # 场景位接了白底人物图
        notes = role_notes(wrong, info)
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("<Picture 4>", notes[0])
        self.assertEqual(role_notes({4: _scene()}, info), [])   # 接对就安静


class CrossCheckFiring(unittest.TestCase):
    def test_v15_swap_reports_both_directions(self):
        notes = cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15},
                            raw_slots=SLOTS_V15)
        self.assertEqual(len(notes), 2, notes)
        joined = "\n".join(notes)
        self.assertIn("<Picture 3>", joined)
        self.assertIn("<Picture 4>", joined)
        self.assertIn("自相矛盾", joined)
        # 两个互换槽各报一次，且点出"整组填反"
        self.assertEqual(joined.count("整组填反"), 2)

    def test_measurement_names_the_supported_side(self):
        notes = cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15},
                            raw_slots=SLOTS_V15)
        slot3 = [n for n in notes if "<Picture 3>" in n][0]
        slot4 = [n for n in notes if "<Picture 4>" in n][0]
        # 槽 3 的图是白底定妆照 → 支持剧本（person）；槽 4 的图是整幅场景 → 也支持剧本
        self.assertIn("与剧本那侧一致", slot3)
        self.assertIn("与剧本那侧一致", slot4)
        # 锁语义不锁数字：抽样步长会让它落在 50/52% 之间，这里只要求真的带上了量级。
        self.assertRegex(slot3, r"纯色背景占 \d{2,3}%")
        self.assertIn("白底人物图", slot3)

    def test_agreeing_labels_stay_silent(self):
        """两份输入一致时不得报 —— 包括作者用「人物」而前端规范值是「角色」。"""
        self.assertEqual(
            cross_notes(CLASSIFY_AGREEING, {"ref_roles": ROLES_V15},
                        raw_slots=SLOTS_V15), [])

    def test_prop_versus_person_is_not_a_contradiction(self):
        """一张服装/道具参考被剧本认领给某个 Subject，是正常写法。"""
        rows = json.dumps([{"slot": 3, "kind": "道具", "name": "玉佩"}],
                          ensure_ascii=False)
        self.assertEqual(cross_notes(rows, {"ref_roles": ROLES_V15},
                                     raw_slots=SLOTS_V15), [])

    def test_middle_band_silences_the_measurement_clause(self):
        """统计量落在 [LIMIT/4, LIMIT) 中间带 → 不得写「实测」冒充证据。"""
        frac = (LIMIT / 4.0 + LIMIT) / 2.0
        self.assertTrue(white_frac(_white(frac)) > LIMIT / 4.0)
        self.assertLess(white_frac(_white(frac)), LIMIT)
        notes = cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15},
                            raw_slots={3: _white(frac), 4: _scene()})
        self.assertEqual(len(notes), 2)
        self.assertIn("实测", [n for n in notes if "<Picture 4>" in n][0])
        self.assertNotIn("实测", [n for n in notes if "<Picture 3>" in n][0])

    def test_unmeasurable_slots_still_report_the_contradiction(self):
        """图量不出来（没接图 / 太小）时，文本矛盾本身照样该报。"""
        notes = cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15})
        self.assertEqual(len(notes), 2)
        for note in notes:
            self.assertNotIn("实测", note)


class CrossCheckSilence(unittest.TestCase):
    def test_empty_or_absent_classify(self):
        for bad in ("", None, "   ", "[]", "{}", "null"):
            self.assertEqual(
                cross_notes(bad, {"ref_roles": ROLES_V15}, raw_slots=SLOTS_V15), [],
                "ref_classify=%r 不该报" % (bad,))

    def test_malformed_classify_never_raises(self):
        for bad in ("not json", "[{", '[{"slot":"x","kind":"场景"}]',
                    '[{"slot":3}]', '[{"slot":3,"kind":{}}]', '"a list"',
                    "[null, 42]"):
            self.assertEqual(
                cross_notes(bad, {"ref_roles": ROLES_V15}, raw_slots=SLOTS_V15), [],
                "ref_classify=%r 必须安静退化" % (bad,))

    def test_undeclared_slot_is_skipped(self):
        """剧本没声明 <Picture 3>（老 PACK / 手写 JSON）→ 那槽不报。"""
        rows = json.dumps([{"slot": 3, "kind": "场景"}], ensure_ascii=False)
        self.assertEqual(
            cross_notes(rows, {"ref_roles": {"4": {"subject": "3", "scene": False}}},
                        raw_slots=SLOTS_V15), [])
        self.assertEqual(cross_notes(rows, {"ref_roles": {}}, raw_slots=SLOTS_V15), [])
        self.assertEqual(cross_notes(rows, {"ref_roles": []}, raw_slots=SLOTS_V15), [])
        self.assertEqual(cross_notes(rows, None, raw_slots=SLOTS_V15), [])

    def test_bare_mention_is_not_a_declaration(self):
        """``{"subject": None, "scene": False}`` 只是被提到过，没认领角色。"""
        rows = json.dumps([{"slot": 4, "kind": "人物"}], ensure_ascii=False)
        self.assertEqual(
            cross_notes(rows, {"ref_roles": {"4": {"subject": None, "scene": False}}},
                        raw_slots=SLOTS_V15), [])

    def test_roles_dict_with_int_keys(self):
        """``pack_info`` 是用户可以手改的 JSON，键写成整数也得认。"""
        notes = cross_notes(CLASSIFY_SWAPPED,
                           {"ref_roles": {3: {"subject": "3", "scene": False},
                                          4: {"subject": None, "scene": True}}},
                           raw_slots=SLOTS_V15)
        self.assertEqual(len(notes), 2)


class CrossCheckWording(unittest.TestCase):
    def test_does_not_overclaim_picture_damage(self):
        """★ 本包诊断口径：只报实测事实。kind 不进提示词，文案必须自己说清楚。"""
        for note in cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15},
                                raw_slots=SLOTS_V15):
            self.assertIn("不进提示词", note)
            for banned in ("变糊", "画质崩", "根因", "就是它导致"):
                self.assertNotIn(banned, note)

    def test_offers_both_fixes(self):
        note = cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15},
                           raw_slots=SLOTS_V15)[0]
        self.assertIn("换 LoadImage 的槽位", note)
        self.assertIn("改「参考图分类」", note)

    def test_labels_argument_is_used(self):
        labels = {3: "场景·古卧室", 4: "人物·Subject 3"}
        notes = cross_notes(CLASSIFY_SWAPPED, {"ref_roles": ROLES_V15},
                            raw_slots=SLOTS_V15, labels=labels)
        self.assertIn("场景·古卧室", "\n".join(notes))

    def test_read_only(self):
        """诊断函数一个字都不改输入（``_ref_role_notes`` 同一条纪律）。"""
        import torch
        slots = {3: _white(0.50), 4: _scene()}
        before = {k: v.clone() for k, v in slots.items()}
        roles = {"3": {"subject": "3", "scene": False}}
        cross_notes(CLASSIFY_SWAPPED, {"ref_roles": roles}, raw_slots=slots)
        for slot, tensor in slots.items():
            self.assertTrue(torch.equal(before[slot], tensor))
        self.assertEqual(roles, {"3": {"subject": "3", "scene": False}})


if __name__ == "__main__":
    unittest.main(verbosity=2)
