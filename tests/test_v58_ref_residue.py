# -*- coding: utf-8 -*-
"""v58 回归：2026-12-12 第 32 轮的两处「参考图残留」修复。

用户报的是同一件事的两面 —— 「故障首帧残留参考图」和「输出的视频和参考图没啥关系」。
取证结论（曹贼的性价比v2 seg_01，294 帧 @24fps，736×416）：

* 成片头 2 帧（0.083 s）**就是** ``Qwen_four_view__00059.png`` 那块四视图白板本身，
  第 2 帧一次 MAD 141 的硬切才进 Shot 1，此后与参考的灰度相关只有 0.12；
* 三张 2048×1088 拼贴（白底 46--51%）在 ``ref_multiview=off`` 下**整块**进模型；
* 而包里此前没有任何一处把成片帧和参考图放在一起比，所以切点核对把那一刀报成了
  "剧本没写却跳了" —— 症状真实、归因错误。

于是本轮补两条，本文件钉的就是这两条：

1. ``director._ref_budget_notes`` 的 ``collage`` 档：拼贴检测从 ``cross_axis`` 的
   ``mismatch >= 1.8`` 门槛里**解耦**出来（1.88 的板喂 1.77 的画布只有 1.06 倍，
   永远进不了那一档），并且只在 ``ref_multiview == "off"`` 时点名"板子会被当内容渲出来"。
2. ``engine.ref_residue`` + ``cut_plan_note(residue=...)``：量"段首是不是参考图本身"，
   并把落在残留边界上的那一刀从"乱切"改判成"参考残留"。

门槛是现场标定的，不是拍的：残留 0.660 / 0.708，段身 p50 0.120 / p90 0.258 / 最大
0.355 —— 0.50 这条线两边各有 ~0.15 余量。所以本文件既要测"报得出"，更要测
**"段身本来就像参考时不许报"**（:data:`REF_RESIDUE_GAP` 存在的唯一理由），否则夜景、
单色布景这类"参考和成片确实像"的片子会被新告警淹掉。

跑法（ComfyUI 的 python，离线，不需要模型也不需要真实素材）::

    python tests/test_v58_ref_residue.py
"""
import ast
import math
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch                                          # noqa: E402

# ---------------------------------------------------------------------------
# 抽取被测函数（engine.py / director.py 顶层都 import comfy，只能 AST 抠）
# ---------------------------------------------------------------------------
ENGINE_DEFS = ("_percentile", "_ref_residue_vectors", "ref_residue",
               "ref_residue_note", "_shot_boundaries", "_block_corr",
               "cut_plan_match", "cut_plan_note", "cut_plan_clean")
ENGINE_CONSTS = ("FPS", "REF_RESIDUE_SIZE", "REF_RESIDUE_HEAD_FRAMES",
                 "REF_RESIDUE_CORR", "REF_RESIDUE_GAP",
                 "REF_RESIDUE_BODY_QUANTILE", "CUT_MAD_BASE_FLOOR",
                 "CUT_MAD_BODY_MULT", "CUT_MAD_UNSCRIPTED_MULT",
                 "CUT_UNSCRIPTED_CORR_MAX", "CUT_PLAN_TOLERANCE_S",
                 "CUT_PLAN_LATE_S", "CUT_PLAN_GRID_FRAMES")

DIRECTOR_DEFS = ("_ref_mode_text", "_ref_edge_limit", "_canvas_ref_limit",
                 "_ref_effective_size", "_ref_budget_notes",
                 "_white_background_fraction", "_content_runs", "_valid_cells",
                 "_merge_short_runs", "_valley_uniform", "_uniform_cells",
                 "_ref_view_boxes")
DIRECTOR_CONSTS = ("REF_SIZE_MATCH", "REF_SIZE_MAX", "REF_SIZE_OPTIONS",
                   "REF_IMAGE_SHORT_EDGE", "REF_BUDGET_KINDS", "CANVAS_STRIDE",
                   "REF_VIEW_INK", "REF_VIEW_GAP_RATIO", "REF_VIEW_MIN_CELLS",
                   "REF_VIEW_MAX_CELLS", "REF_VIEW_MIN_SIDE", "REF_VIEW_ASPECT",
                   "REF_VIEW_FILL", "REF_VIEW_COL_INK", "REF_VIEW_UNIFORM_WHITE",
                   "REF_VIEW_VALLEY_RATIO")


def _pick(path, defs, consts, ns):
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    picked = [node for node in tree.body
              if (isinstance(node, ast.FunctionDef) and node.name in defs)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in consts
                          for t in node.targets))]
    found = {n.name for n in picked if isinstance(n, ast.FunctionDef)}
    missing = set(defs) - found
    if missing:
        raise AssertionError("%s 里抽不到：%s"
                             % (os.path.basename(path), sorted(missing)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=picked, type_ignores=[])),
                 path, "exec"), ns)
    leftover = [n for n in consts if ns.get(n) is None]
    assert not leftover, "%s 里没抽到这些常量：%s" % (os.path.basename(path),
                                                  ", ".join(leftover))
    return ns


def _engine_namespace():
    import torch.nn.functional as functional
    from marquee_director.core.grid import FPS as grid_fps
    ns = {name: None for name in ENGINE_CONSTS}
    ns.update({"math": math, "torch": torch, "functional": functional})
    # 默认参数 ``fps=FPS`` 在 exec 那一刻绑定，不补真值就绑成 None。
    ns["FPS"] = grid_fps
    return _pick(os.path.join(ROOT, "marquee_director", "engine.py"),
                 ENGINE_DEFS, ENGINE_CONSTS, ns)


def _director_namespace():
    from marquee_director import ref_images as RI
    ns = {name: None for name in DIRECTOR_CONSTS}
    ns.update({"math": math, "torch": torch, "log": lambda *a: None,
               "warn": lambda *a: None,
               "ref_images_mod": types.SimpleNamespace(
                   slot_label=lambda n: "<Picture %d>" % n,
                   CANVAS_STRIDE=RI.CANVAS_STRIDE)})
    return _pick(os.path.join(ROOT, "marquee_director", "director.py"),
                 DIRECTOR_DEFS, DIRECTOR_CONSTS, ns)


ENG = _engine_namespace()
DIR = _director_namespace()
ref_residue = ENG["ref_residue"]
ref_residue_note = ENG["ref_residue_note"]
cut_plan_note = ENG["cut_plan_note"]

CANVAS_H, CANVAS_W = 416, 736


def _board(height=CANVAS_H, width=CANVAS_W):
    """白底 + 左右两格内容：本轮那三张四视图板的合成替身。

    尺寸按 2048×1088 那批真图的口径摆：白底 ~50%（门槛 30%）、每格宽高比 ~0.88
    （官方 0.4--2.5）、中间一条 ~400px 的真空白缝。这样 ``_ref_view_boxes`` 才切得出。
    """
    img = torch.ones(1, height, width, 3)
    x0, x1 = int(width * 0.06), int(width * 0.40)
    x2, x3 = int(width * 0.60), int(width * 0.94)
    y0, y1 = int(height * 0.14), int(height * 0.87)
    img[0, y0:y1, x0:x1, :] = 0.25
    img[0, y0:y1, x2:x3, :] = 0.25
    return img


def _noise(seed, count=24, height=CANVAS_H, width=CANVAS_W):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(count, height, width, 3, generator=g)


# ---------------------------------------------------------------------------
# 1. engine.ref_residue
# ---------------------------------------------------------------------------
class ResidueMetricTests(unittest.TestCase):
    """参考图一律按 ``(1,H,W,3)`` 传 —— 这就是 ``segment["images"]`` 里的真实形状。"""

    def test_head_that_duplicates_a_reference_alarms(self):
        board = _board()
        clip = torch.cat([board.repeat(2, 1, 1, 1), _noise(7, 22)])
        res = ref_residue(clip, [board, torch.full((1, CANVAS_H, CANVAS_W, 3), 0.4)])
        self.assertIsNotNone(res)
        self.assertTrue(res["alarm"], "头两帧就是参考图本身，必须报警：%r" % res)
        self.assertEqual(res["residue_frames"], 2)
        self.assertEqual(res["head_ref"], 1)          # <Picture 1> 口径
        self.assertGreaterEqual(res["head_max"], ENG["REF_RESIDUE_CORR"])

    def test_clean_clip_stays_quiet_but_still_reports(self):
        res = ref_residue(_noise(11), [_board()])
        self.assertIsNotNone(res)
        self.assertFalse(res["alarm"])
        # 没报警也要出一行数字：它是"修好了"的正向对照，不是噪音。
        self.assertIn("没有参考板被当内容渲出来的迹象", ref_residue_note(res))

    def test_body_that_genuinely_matches_reference_is_not_blamed(self):
        """★ 误报闸门：整段都像那张参考（夜景单色布景很常见）时不许报。

        只看 head 过线就会把这种片子判成残留 —— 这是 REF_RESIDUE_GAP 存在的理由。
        """
        board = _board()
        res = ref_residue(board.repeat(24, 1, 1, 1), [board])
        self.assertGreaterEqual(res["head_max"], ENG["REF_RESIDUE_CORR"])
        self.assertLess(res["gap"], ENG["REF_RESIDUE_GAP"],
                        "段身和段首一样高，说明是取材相像不是残留：%r" % res)
        self.assertFalse(res["alarm"])

    def test_residue_inside_the_replay_window_is_not_delivered(self):
        """skip 之前那几帧拼接时整窗裁掉、不进成片 —— 就不该报给用户。"""
        board = _board()
        clip = torch.cat([board.repeat(2, 1, 1, 1), _noise(5, 22)])
        self.assertTrue(ref_residue(clip, [board])["alarm"])
        res = ref_residue(clip, [board], skip=2)
        self.assertFalse(res["alarm"], "残留落在被裁掉的回放窗里，成片看不到：%r" % res)
        self.assertEqual(res["skip"], 2)

    def test_returns_none_instead_of_a_pass_when_unmeasurable(self):
        board = _board()
        self.assertIsNone(ref_residue(_noise(1, 4), [board]), "<8 帧要说没测")
        self.assertIsNone(ref_residue(_noise(1, 20), []), "没有参考要说没测")
        self.assertIsNone(ref_residue(_noise(1, 20), [torch.zeros(1, 2, 2, 3)]),
                          "参考小得量不出灰度向量要说没测")
        self.assertIsNone(ref_residue_note(None))

    def test_note_has_no_unformatted_placeholders(self):
        board = _board()
        for clip in (torch.cat([board.repeat(2, 1, 1, 1), _noise(9, 22)]),
                     _noise(9)):
            text = ref_residue_note(ref_residue(clip, [board]))
            for token in ("%d", "%s", "%.2f", "%.3f", "%%", "None"):
                self.assertNotIn(token, text, text)

    def test_picture_numbering_follows_wiring_order(self):
        """报警必须点名**哪一张**参考：编号是接线顺序 1 起，不是槽号。"""
        board = _board()
        clip = torch.cat([board.repeat(2, 1, 1, 1), _noise(4, 22)])
        res = ref_residue(clip, [_noise(2, 1), board])
        self.assertEqual(res["head_ref"], 2)
        self.assertIn("<Picture 2>", ref_residue_note(res))


# ---------------------------------------------------------------------------
# 2. engine.cut_plan_note 的归因改写
# ---------------------------------------------------------------------------
class CutAttributionTests(unittest.TestCase):
    """本轮现场那行日志的合成替身（⚠ 镜头切点核对: … 剧本没写却跳了 第 2 帧…）。"""

    def _match(self):
        return {"expected": 4, "peaks": 4, "threshold": 21.1,
                "unscripted_threshold": 63.3,
                "missed": [], "late": [], "collisions": [], "in_window": [],
                "realized": [{"at": 2.7, "shots": [3], "offset": 0.0, "frame": 65}],
                "unscripted": [{"frame": 2, "at": 0.083, "mad": 141.0, "corr": 0.34},
                               {"frame": 180, "at": 7.5, "mad": 51.3, "corr": -0.22}]}

    def test_without_residue_the_old_wording_survives(self):
        """老调用方不传 residue —— 必须与 2026-12-05 的口径一致。"""
        self.assertIn("剧本没写却跳了 第 2 帧(0.08s) MAD 141.0",
                      cut_plan_note(self._match()))

    def test_residue_jump_is_reattributed_not_double_counted(self):
        note = cut_plan_note(self._match(), residue={"alarm": True, "residue_frames": 2})
        self.assertIn("首帧参考残留", note)
        self.assertNotIn("剧本没写却跳了 第 2 帧", note)
        # 段身里那刀（第 180 帧）一条都不能被吞掉，否则这条改动就在掩盖真问题。
        self.assertIn("第 180 帧(7.50s) MAD 51.3", note)

    def test_quiet_residue_does_not_relabel_anything(self):
        note = cut_plan_note(self._match(),
                             residue={"alarm": False, "residue_frames": 0})
        self.assertIn("剧本没写却跳了 第 2 帧", note)

    def test_incomplete_residue_dict_does_not_raise(self):
        """``alarm`` 却没有 ``residue_frames`` 不是 :func:`ref_residue` 能产出的形状
        （报警 ⇒ 至少一帧过线 ⇒ 计数 ≥1）。这里只钉"喂到残缺的表也不许炸渲染"。"""
        self.assertIsInstance(cut_plan_note(self._match(), residue={"alarm": True}), str)


# ---------------------------------------------------------------------------
# 3. director._ref_budget_notes 的 collage 档
# ---------------------------------------------------------------------------
class CollageNoteTests(unittest.TestCase):
    CANVAS = {"width": CANVAS_W, "height": CANVAS_H}

    def _kinds(self, size, mode, multiview, image):
        notes = DIR["_ref_budget_notes"]("Picture 1", size, mode, self.CANVAS,
                                         image=image, multiview=multiview)
        out = {}
        for kind, text in notes:
            self.assertIn(kind, DIR["REF_BUDGET_KINDS"], kind)
            for token in ("%d", "%s", "%.0f", "%.1f", "%%"):
                self.assertNotIn(token, text,
                                 "%s 类告警没格式化干净：%s" % (kind, text))
            out[kind] = text
        return out

    def test_board_on_matching_aspect_canvas_still_warns(self):
        """★ 本轮的根因：1.88 的板喂 1.77 的画布，mismatch 只有 1.06 < 1.8。

        解耦之前 white/cells 写在 ``if mismatch >= 1.8`` 里面，这一档永远进不去，
        于是拼贴整块进模型、日志一个字都没有。
        """
        image = _board(1088, 2048)
        self.assertGreaterEqual(len(DIR["_ref_view_boxes"](image)),
                                DIR["REF_VIEW_MIN_CELLS"], "合成板必须真能切出格")
        self.assertLess(max((2048 / 1088) / (CANVAS_W / CANVAS_H),
                            (CANVAS_W / CANVAS_H) / (2048 / 1088)), 1.8,
                        "前提不成立：这个用例要的就是方向对得上的拼贴")
        notes = self._kinds((2048, 1088), "max", "off", image)
        self.assertIn("collage", notes)
        self.assertNotIn("cross_axis", notes)
        self.assertIn("多视图拆分", notes["collage"])
        self.assertIn("2 格", notes["collage"])

    def test_splitting_switch_silences_the_collage_note(self):
        """拼贴本身不是病，拼贴 + 不拆才是。开着 replace/append 就不该再喊。"""
        image = _board(1088, 2048)
        for switch in ("replace", "append"):
            self.assertNotIn("collage",
                             self._kinds((2048, 1088), "max", switch, image), switch)

    def test_unknown_switch_does_not_guess(self):
        self.assertNotIn("collage", self._kinds(
            (2048, 1088), "max", None, _board(1088, 2048)))

    def test_single_scene_image_is_not_called_a_collage(self):
        """第 31 轮的教训反向钉住：白底 2% 的场景图不许被说成拼贴。"""
        image = torch.rand(1, 2720, 1536, 3) * 0.8 + 0.1
        self.assertLess(DIR["_white_background_fraction"](image),
                        DIR["REF_VIEW_UNIFORM_WHITE"])
        self.assertEqual(DIR["_ref_view_boxes"](image), [])
        notes = self._kinds((1536, 2720), "max", "off", image)
        self.assertNotIn("collage", notes)
        self.assertIn("cross_axis", notes)

    def test_collage_is_a_declared_kind_after_cross_axis(self):
        self.assertIn("collage", DIR["REF_BUDGET_KINDS"])
        self.assertLess(DIR["REF_BUDGET_KINDS"].index("collage"),
                        DIR["REF_BUDGET_KINDS"].index("max_cost"),
                        "max 的代价要说，但得排在真正的故障后面")

    def test_budget_notes_still_work_without_the_new_argument(self):
        """第 31 轮之前的调用形态（tools/check_ref_budget.py、老测试）不能挂。"""
        notes = DIR["_ref_budget_notes"]("Picture 1", (864, 448), "match",
                                         {"width": 480, "height": 864})
        self.assertIn("cross_axis", [kind for kind, _t in notes])


if __name__ == "__main__":
    unittest.main(verbosity=2)
