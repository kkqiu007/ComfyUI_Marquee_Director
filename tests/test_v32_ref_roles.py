# -*- coding: utf-8 -*-
"""v32 回归：剧本声明的 ``<Picture N>`` 角色 ↔ 实际接进来的图。

背景（2026-12-04 实测，成片"模模糊糊 + 光线不稳定"的真正根因）：剧本写着

    <Picture 3> is the reference image for the ancient bedroom scene.
    <Picture 4> is the reference image for Subject 3.

而实际接线是「槽 3 = 白底人物四视图、槽 4 = 卧室场景」—— **3 和 4 接反了**。
剧本那句 "all light and colour follow <Picture 3>" 于是让模型去 follow 一张
**纯白背景棚拍人物图**的光，唯一一张全分辨率场景图反被当成"路人甲的脸"。
节点此前一个字都不报：``reconcile`` 只对账"接没接"，``ref_classify`` 的
``mode:"auto"`` 是空实现。

这里钉死五件事：

1. ``picture_roles`` 认得出**同一行里连写四条**的声明句（按句扫，不是按行扫）；
2. 只认一句一个编号：一句里出现多个 ``<Picture N>`` 必须跳过（无法判断在描述谁）；
3. 信息量大的记录赢：纯提及（既无 Subject 也非场景）不得覆盖已有声明；
4. 白底判据量级分明：白底人物图 > 0.25，实拍场景 ≈ 0；
5. **只在剧本声明了场景、且图确实对不上时才报**；没声明 / 没接图 / 量不出来 /
   已经接对，一律空列表 —— 既有工作流的报告与日志逐字节不变。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v32_ref_roles.py
"""
import ast
import re
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"

PP_FUNCS = {"picture_roles", "_picture_role"}
PP_ASSIGNS = {"_PIC_TOKEN_RE", "_SUBJ_TOKEN_RE", "_SCENE_ROLE_RE",
              "_SCENE_DECL_RE", "_SCENE_PLACE_RE", "_SENTENCE_SPLIT_RE"}
DIR_FUNCS = {"_white_background_fraction", "_ref_role_notes",
             "_ref_classify_mode_note"}
DIR_ASSIGNS = {"_WHITE_BG_SCENE_LIMIT"}


def _load(path, funcs, assigns, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    picked = [node for node in tree.body
              if (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                  and node.name in funcs)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in assigns
                          for t in node.targets))]
    missing = funcs - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("missing defs in %s: %s" % (path, missing))
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


def _pp_namespace():
    return _load(SOURCE / "prompt_pack.py", PP_FUNCS, PP_ASSIGNS, {"re": re})


def _dir_namespace():
    import torch
    ns = {"torch": torch,
          "ref_images_mod": types.SimpleNamespace(slot_label=lambda i: "图片%d" % i)}
    return _load(SOURCE / "director.py", DIR_FUNCS, DIR_ASSIGNS, ns)


PP = _pp_namespace()
DIR = _dir_namespace()
picture_roles = PP["picture_roles"]
white_frac = DIR["_white_background_fraction"]
role_notes = DIR["_ref_role_notes"]
mode_note = DIR["_ref_classify_mode_note"]
LIMIT = DIR["_WHITE_BG_SCENE_LIMIT"]

# 实测（2026-12-04，四张真实参考图）：
#   槽1/2/3 = 2048×1088 白底四视图 → 0.511 / 0.480 / 0.521
#   槽4    = 1536×2720 实拍卧室   → 0.018
ROLES = {"1": {"subject": "1", "scene": False},
         "2": {"subject": "2", "scene": False},
         "3": {"subject": None, "scene": True},
         "4": {"subject": "3", "scene": False}}

# 真实剧本里那一行：四条声明连写在同一行 —— 按行扫只能认出第一条。
PACK_LINE = (
    "<Picture 1> is the reference image for Subject 1. "
    "<Picture 2> is the reference image for Subject 2. "
    "<Picture 3> is the reference image for the ancient bedroom scene. "
    "<Picture 4> is the reference image for Subject 3.")


class PictureRoles(unittest.TestCase):
    def test_four_declarations_on_one_line(self):
        roles = picture_roles(PACK_LINE)
        self.assertEqual(roles["1"], {"subject": "1", "scene": False})
        self.assertEqual(roles["2"], {"subject": "2", "scene": False})
        self.assertEqual(roles["3"], {"subject": None, "scene": True})
        self.assertEqual(roles["4"], {"subject": "3", "scene": False})

    def test_subject_binding_sentence(self):
        roles = picture_roles(
            "<Subject 3> is the man in <Picture 4>; no speaker number, "
            "never speaks, no dialogue in any segment.")
        self.assertEqual(roles["4"], {"subject": "3", "scene": False})

    def test_chinese_declaration(self):
        roles = picture_roles("<Picture 3> 是场景参考图，<Picture 1> 是人物参考。")
        self.assertTrue(roles["3"]["scene"])
        self.assertEqual(roles["1"], {"subject": None, "scene": False})

    def test_ambiguous_sentence_never_attributes_a_role(self):
        """一句里两个 ``<Picture N>``：无法判断这句在描述谁。

        按句界（含逗号）切开后，碎片里可能只剩一个编号 —— 那**只能**记成
        「纯提及」（既无 Subject 也非场景）。它不会触发任何告警，也不会覆盖
        已有声明，所以是安全的；要守住的是**绝不凭空认领角色**。
        """
        roles = picture_roles(
            "<Subject 2> owns one garment, the one worn in <Picture 2>, "
            "fastened the way <Picture 2> is fastened.")
        got = roles.get("2")
        if got is not None:
            self.assertEqual(got, {"subject": None, "scene": False})

    def test_bare_mention_never_overwrites_a_declaration(self):
        """正文里 "all light and colour follow <Picture 3>." 不得把场景声明抹掉。"""
        text = PACK_LINE + "\nall light and colour follow <Picture 3>."
        roles = picture_roles(text)
        self.assertTrue(roles["3"]["scene"])

    def test_scene_keyword_in_later_sentence_upgrades_a_bare_mention(self):
        roles = picture_roles(
            "<Picture 3> is kept.\n<Picture 3>: fully_preserved - the scene "
            "is unchanged with no new props.")
        self.assertTrue(roles["3"]["scene"])

    def test_empty_and_garbage_input(self):
        self.assertEqual(picture_roles(""), {})
        self.assertEqual(picture_roles(None), {})
        self.assertEqual(picture_roles("no picture tags at all"), {})


class WhiteBackground(unittest.TestCase):
    def _img(self, fn):
        import torch
        return fn(torch)

    def test_flat_white_sheet_is_high(self):
        import torch
        t = torch.full((1, 256, 512, 3), 1.0)
        t[:, 60:200, 40:120, :] = 0.3          # 一块"人物"
        self.assertGreater(white_frac(t), LIMIT)

    def test_full_frame_scene_is_low(self):
        import torch
        g = torch.linspace(0.05, 0.85, 256).view(1, 256, 1, 1).repeat(1, 1, 512, 3)
        self.assertLess(white_frac(g), LIMIT / 4.0)

    def test_unmeasurable_inputs_return_none(self):
        import torch
        self.assertIsNone(white_frac(None))
        self.assertIsNone(white_frac(torch.zeros(1, 4, 4, 3)))     # 太小
        self.assertIsNone(white_frac(torch.zeros(4, 8, 8)))        # ndim != 4
        self.assertIsNone(white_frac(torch.zeros(1, 0, 8, 3)))     # 空批次
        self.assertIsNone(white_frac("not a tensor"))

    def test_input_is_not_modified(self):
        import torch
        t = torch.rand(1, 128, 128, 3)
        before = t.clone()
        white_frac(t)
        self.assertTrue(torch.equal(before, t))


class RoleNotes(unittest.TestCase):
    def _slots(self):
        import torch
        white = torch.full((1, 256, 512, 3), 1.0)
        white[:, 60:200, 40:120, :] = 0.3
        scene = torch.linspace(0.05, 0.85, 256).view(1, 256, 1, 1).repeat(1, 1, 512, 3)
        return {1: white, 2: white, 3: white, 4: scene}

    def test_swapped_slots_are_reported_with_the_swap_partner(self):
        notes = role_notes(self._slots(), {"ref_roles": ROLES})
        self.assertEqual(len(notes), 1)
        self.assertIn("<Picture 3>", notes[0])
        self.assertIn("场景参考", notes[0])
        self.assertIn("图片4", notes[0])          # 疑似互换对象
        self.assertIn("接反", notes[0])

    def test_correct_wiring_is_silent(self):
        import torch
        white = torch.full((1, 256, 512, 3), 1.0)
        white[:, 60:200, 40:120, :] = 0.3
        scene = torch.linspace(0.05, 0.85, 256).view(1, 256, 1, 1).repeat(1, 1, 512, 3)
        slots = {1: white, 2: white, 3: scene, 4: white}
        self.assertEqual(role_notes(slots, {"ref_roles": ROLES}), [])

    def test_no_declaration_means_no_warning(self):
        """剧本没声明角色（老工作流 / 手写 JSON）→ 一条都不报，逐字节不变。"""
        self.assertEqual(role_notes(self._slots(), {}), [])
        self.assertEqual(role_notes(self._slots(), {"ref_roles": {}}), [])
        self.assertEqual(role_notes(self._slots(), {"ref_roles": []}), [])
        self.assertEqual(role_notes(self._slots(), None), [])

    def test_no_slots_means_no_warning(self):
        self.assertEqual(role_notes({}, {"ref_roles": ROLES}), [])
        self.assertEqual(role_notes(None, {"ref_roles": ROLES}), [])

    def test_subject_slots_never_trigger(self):
        """剧本说 1/2/4 是人物：白底人物图是**正常**的，不得报。"""
        roles = {k: v for k, v in ROLES.items() if not v["scene"]}
        self.assertEqual(role_notes(self._slots(), {"ref_roles": roles}), [])

    def test_declared_slot_not_connected_is_skipped(self):
        import torch
        white = torch.full((1, 256, 512, 3), 1.0)
        self.assertEqual(role_notes({1: white}, {"ref_roles": ROLES}), [])

    def test_bad_role_rows_are_skipped(self):
        import torch
        white = torch.full((1, 256, 512, 3), 1.0)
        slots = {3: white}
        self.assertEqual(role_notes(slots, {"ref_roles": {"3": None}}), [])
        self.assertEqual(role_notes(slots, {"ref_roles": {"x": {"scene": True}}}), [])
        self.assertEqual(role_notes(slots, {"ref_roles": {"3": {"scene": False}}}), [])


class ClassifyModeNote(unittest.TestCase):
    """``ref_classify`` 的 ``mode`` 是空实现 —— 用了就必须说出来。"""

    LIVE = ('[{"slot":1,"kind":"","name":"","mode":"auto"},'
            '{"slot":2,"kind":"","name":"","mode":"auto"}]')

    def test_live_workflow_value_is_reported(self):
        note = mode_note(self.LIVE)
        self.assertIn("auto", note)
        self.assertIn("不生效", note)
        self.assertIn("kind", note)
        self.assertIn("name", note)

    def test_frontend_auto_resolved_kind_stays_silent(self):
        """2026-12-09：面板 autoKind() 已把识别结果写进 kind —— 不能再假报。

        运行中那一份就是 8 行 mode=auto、前 4 行 kind 已填。后端只读 kind，
        这些行已经生效；若照旧报"mode 不生效"，用户会去手填把自动结果改坏。
        """
        self.assertEqual(
            mode_note('[{"slot":1,"kind":"人物","name":"客户","mode":"auto"},'
                      '{"slot":2,"kind":"场景","name":"卧室","mode":"auto"}]'), "")
        # 只有 kind 仍空的那一行该被点名
        note = mode_note(
            '[{"slot":1,"kind":"人物","name":"客户","mode":"auto"},'
            '{"slot":2,"kind":"","name":"","mode":"auto"}]')
        self.assertIn("不生效", note)
        self.assertIn("1 行", note)

    def test_kind_and_name_only_stays_silent(self):
        self.assertEqual(
            mode_note('[{"slot":1,"kind":"角色","name":"王总"}]'), "")

    def test_counts_rows_not_distinct_mode_names(self):
        """2026-12-24 现场：8 行 mode=auto，槽 5–8 的 kind 空着 → 该报「4 行」并点名槽位。

        旧写法把 ``unresolved`` 做成 mode 名的去重集合再取长度，无论几行没填都只报
        「1 行」—— 数量说错，且用户不知道是哪几个槽。
        """
        live = "[" + ",".join(
            '{"slot":%d,"kind":"%s","name":"x","mode":"auto"}' % (i, "人物")
            if i <= 4 else
            '{"slot":%d,"kind":"","name":"","mode":"auto"}' % i
            for i in range(1, 9)) + "]"
        note = mode_note(live)
        self.assertIn("4 行", note)
        self.assertNotIn("1 行", note)
        for slot in ("5", "6", "7", "8"):
            self.assertIn(slot, note)
        # 多种 mode 名仍然要各自列出来，但行数照数
        multi = ('[{"slot":1,"kind":"","mode":"auto"},'
                 '{"slot":2,"kind":"","mode":"guess"},'
                 '{"slot":3,"kind":"","mode":"auto"}]')
        note = mode_note(multi)
        self.assertIn("3 行", note)
        self.assertIn("auto", note)
        self.assertIn("guess", note)

    def test_empty_mode_stays_silent(self):
        self.assertEqual(
            mode_note('[{"slot":1,"kind":"","name":"","mode":""}]'), "")

    def test_unwired_slots_are_ignored_when_wired_slots_given(self):
        live = "[" + ",".join(
            '{"slot":%d,"kind":"%s","name":"x","mode":"auto"}' % (i, "人物")
            if i <= 4 else
            '{"slot":%d,"kind":"","name":"","mode":"auto"}' % i
            for i in range(1, 9)) + "]"
        self.assertEqual(
            mode_note(live, wired_slots={1: "a", 2: "b", 3: "c", 4: "d"}), "")
        partial = ('[{"slot":1,"kind":"人物","name":"x","mode":"auto"},'
                   '{"slot":2,"kind":"","name":"","mode":"auto"},'
                   '{"slot":5,"kind":"","name":"","mode":"auto"}]')
        note = mode_note(partial, wired_slots={1: "a", 2: "b"})
        self.assertIn("1 行", note)
        self.assertIn("2", note)
        self.assertNotIn("5", note)

    def test_garbage_and_empty_stay_silent(self):
        self.assertEqual(mode_note(""), "")
        self.assertEqual(mode_note(None), "")
        self.assertEqual(mode_note("{not json"), "")
        self.assertEqual(mode_note('{"slot":1}'), "")
        self.assertEqual(mode_note('["auto"]'), "")        # 行不是 dict


if __name__ == "__main__":
    unittest.main(verbosity=2)
