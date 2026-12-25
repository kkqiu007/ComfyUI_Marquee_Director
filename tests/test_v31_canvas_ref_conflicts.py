# -*- coding: utf-8 -*-
"""v31 回归：画布覆盖 + 参考图尺寸双控件 —— **必须说出"哪个旋钮真正生效"**。

背景（2026-12-04 实测，成片"模模糊糊"排查）：用户报画质差，量下来输出比参考图
软 5–40 倍，而节点侧查出两个**静默失效的旋钮**：

1. **画布被导演节点压过**。优先级是「导演节点 > 源视频 > H3 链路设置」，但上游
   那个节点标题写的就是"画布分辨率（→⑤-9 生效）"。实测上游 480×864、导演节点
   544×960 → 成片 544×960，报告只有一句"导演节点指定，压过上游"，**没告诉用户
   该去哪个节点改**；而开工检查的画幅建议还无条件写着"改 H3 链路设置" —— 照着
   改，成片一像素都不变。
2. **参考图尺寸有两个同名控件**。导演节点那个管本包的预缩放（长边封顶），链路
   设置那个原样传给核心做**第二次**缩放且**只降不升**。导演节点=match 时链路
   设置的 max 是**死的**（实测 2048×1088 四视图进模型仍是 960×512），日志一句
   都没有。

这里钉死四件事：

1. **覆盖要播报，且只在两边真的不一样时**（上游没接 / 两边一致 / 导演节点没填
   → notes 里不能多出这一条，既有工作流升级后行为逐比特不变）；
2. ``_resolve_canvas`` 必须仍是 **2 元组**（``tests/test_director_flow_v21.py``
   里把它 stub 成 ``lambda settings, *a: (settings, [])``，改签名就是破坏兼容）；
3. 画幅建议必须跟着 ``canvas_origin`` 指到**真正生效**的那个旋钮；
4. 参考图尺寸冲突只播报、不替用户改；一致 / 缺一边一律空串。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v31_canvas_ref_conflicts.py
"""
import ast
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"

DIRECTOR_DEFS = ("_align_canvas", "_resolve_canvas", "_canvas_note",
                 "_ref_size_conflict_note",
                 # v72.1：_canvas_note 的横竖屏改成按实测比例算，多依赖这一个。
                 "_orient_label",
                 # 2026-12-21：告警改成按「导演节点到底预缩没有」分三支，判据要读
                 # 归一化后的模式名，于是多依赖这两个。漏掉就是 NameError。
                 "_ref_mode_text")
DIRECTOR_ASSIGNS = ("CANVAS_STRIDE", "TRAINED_AREA_PIXELS", "REF_SIZE_MATCH",
                    "_ASPECT_RE",
                    # 数字预设那一支要列出「哪些选项算数字预设」。
                    "REF_SIZE_MAX", "REF_SIZE_OPTIONS")


def _load(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    picked = [node for node in tree.body
              if (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                  and node.name in names)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in namespace
                          for t in node.targets))]
    missing = set(names) - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("missing defs in %s: %s" % (path, missing))
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


class _RefImagesStub:
    """``director.py`` 顶部 ``CANVAS_STRIDE = ref_images_mod.CANVAS_STRIDE`` 用的替身。

    真值在 ``ref_images.py:43``（32）；这里不 import 真模块，是为了让本测试**不依赖**
    torch / ComfyUI 运行时，离线就能跑。
    """

    CANVAS_STRIDE = 32


def _director_namespace():
    ns = {name: None for name in DIRECTOR_ASSIGNS}
    ns.update({"re": re, "ref_images_mod": _RefImagesStub})
    _load(SOURCE / "director.py", DIRECTOR_DEFS, ns)
    return ns


NS = _director_namespace()
resolve_canvas = NS["_resolve_canvas"]
canvas_note = NS["_canvas_note"]
orient_label = NS["_orient_label"]
ref_conflict = NS["_ref_size_conflict_note"]
MATCH = NS["REF_SIZE_MATCH"]


class CanvasOverride(unittest.TestCase):
    """导演节点压过链路设置 —— 必须播报，且只在真的压过时才播报。"""

    def test_returns_two_tuple(self):
        """签名契约：v21 测试把它 stub 成 2 元组，绝不能改。"""
        out = resolve_canvas({"width": 480, "height": 864}, 0, 0)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        settings, notes = out
        self.assertEqual((settings["width"], settings["height"]), (480, 864))
        self.assertEqual(notes, [])

    def test_override_is_announced_with_both_sizes(self):
        settings, notes = resolve_canvas({"width": 480, "height": 864}, 544, 960)
        self.assertEqual((settings["width"], settings["height"]), (544, 960))
        self.assertEqual(settings["canvas_origin"], "导演节点")
        joined = "".join(notes)
        self.assertIn("544×960", joined)
        self.assertIn("480×864", joined)
        # 必须点名"该去哪个节点改"，否则用户只会去调那个不生效的上游
        self.assertIn("导演节点", joined)
        self.assertIn("输出宽高清空", joined)

    def test_no_note_when_both_sides_agree(self):
        """两边一致时不得多出这一条 —— 既有工作流 notes 保持逐比特不变。"""
        _, notes = resolve_canvas({"width": 544, "height": 960}, 544, 960)
        self.assertEqual(notes, [])

    def test_no_note_when_upstream_missing(self):
        """上游没接 width/height（仓库工作流就是 0×0）时无从比较，不得播报。"""
        _, notes = resolve_canvas({}, 544, 960)
        self.assertNotIn("压过", "".join(notes))

    def test_no_note_when_director_leaves_canvas_empty(self):
        """导演节点 0×0 = 跟随上游：没有任何东西被压过，不得播报。"""
        _, notes = resolve_canvas({"width": 480, "height": 864}, 0, 0)
        self.assertEqual(notes, [])
        self.assertEqual(resolve_canvas({"width": 480, "height": 864},
                                        0, 0)[0]["canvas_origin"], "H3 链路设置")

    def test_source_video_branch_is_unchanged(self):
        """源视频自动切分：导演节点没填时跟随源片，仍不播报覆盖。"""
        settings, notes = resolve_canvas({"width": 480, "height": 864}, 0, 0,
                                         asset={"width": 960, "height": 544})
        self.assertEqual((settings["width"], settings["height"]), (960, 544))
        self.assertEqual(settings["canvas_origin"], "源视频")
        self.assertNotIn("压过", "".join(notes))


class CanvasNoteKnob(unittest.TestCase):
    """画幅不一致时，建议必须指向**真正生效**的那个旋钮。"""

    def test_advice_points_at_director_when_director_wins(self):
        note = canvas_note({"header": {"aspect": "16:9"}},
                           {"width": 544, "height": 960,
                            "canvas_origin": "导演节点"})
        self.assertIn("导演节点", note)
        self.assertIn("不生效", note)
        # 绝不能再无条件教用户去改那个被压过的旋钮
        self.assertNotIn("要改画布请改「H3 链路设置」", note)

    def test_advice_points_at_chain_when_chain_wins(self):
        note = canvas_note({"header": {"aspect": "16:9"}},
                           {"width": 544, "height": 960,
                            "canvas_origin": "H3 链路设置"})
        self.assertIn("要改画布请改「H3 链路设置」", note)

    def test_advice_points_at_source_video_when_asset_wins(self):
        note = canvas_note({"header": {"aspect": "16:9"}},
                           {"width": 544, "height": 960,
                            "canvas_origin": "源视频"})
        self.assertIn("源视频", note)

    def test_matching_aspect_stays_silent(self):
        self.assertEqual(canvas_note({"header": {"aspect": "9:16"}},
                                     {"width": 544, "height": 960,
                                      "canvas_origin": "导演节点"}), "")

    def test_missing_origin_falls_back_to_chain(self):
        """老缓存里没有 canvas_origin：退化成旧建议，不崩。"""
        note = canvas_note({"header": {"aspect": "16:9"}},
                           {"width": 544, "height": 960})
        self.assertIn("H3 链路设置", note)


class CanvasNoteOrientation(unittest.TestCase):
    """★ 横竖屏必须按实测数字说（2026-12-24 现场翻车）：PACK 16:9（1.778）对
    画布 864×480（1.800），两边都是横屏，旧文案却写死「画布按竖屏出像素」——
    与本包"诊断只报实测事实"的口径直接冲突。

    跑法（ComfyUI 的 python，离线）::

        python tests/test_v31_canvas_ref_conflicts.py
    """

    def test_landscape_versus_landscape_never_says_portrait(self):
        note = canvas_note({"header": {"aspect": "16:9"}},
                           {"width": 864, "height": 480,
                            "canvas_origin": "导演节点"})
        self.assertIn("不一致", note)
        self.assertNotIn("竖屏", note)
        self.assertIn("两边同为横屏", note)
        # 锁语义不锁末位数字：1.25% 这类值受 %.1f 的进位边界影响，这里只要求带上量级。
        self.assertRegex(note, r"差 \d(\.\d)?%")

    def test_genuine_cross_orientation_still_says_both(self):
        note = canvas_note({"header": {"aspect": "16:9"}},
                           {"width": 544, "height": 960,
                            "canvas_origin": "导演节点"})
        self.assertIn("模型按横屏构图、画布按竖屏出像素", note)

    def test_orient_label_boundaries(self):
        self.assertEqual(orient_label(16 / 9.0), "横屏")
        self.assertEqual(orient_label(9 / 16.0), "竖屏")
        self.assertEqual(orient_label(1.0), "近方")
        self.assertEqual(orient_label(1.04), "近方")
        self.assertEqual(orient_label(4 / 3.0), "横屏")


class RefSizeConflict(unittest.TestCase):
    """两个同名「参考图尺寸」控件打架 —— 只报，不替用户改。"""

    def test_director_match_kills_chain_max(self):
        """实测场景：导演节点=match、链路设置=max → max 是死的，必须明说。"""
        note = ref_conflict(MATCH, {"ref_image_size": "max"})
        self.assertIn("导演节点=match", note)
        self.assertIn("H3 链路设置」=max", note)
        self.assertIn("实际生效的是**match**", note)
        self.assertIn("救不回来", note)
        self.assertIn("导演节点", note)

    def test_director_max_vs_chain_match_points_at_chain(self):
        """反方向：导演节点不预缩，但核心那一缩把图压到画布面积。"""
        note = ref_conflict("max", {"ref_image_size": MATCH})
        self.assertIn("导演节点=max", note)
        self.assertIn("实际效果等同 match", note)
        self.assertIn("「H3 链路设置」", note)

    def test_agreeing_modes_stay_silent(self):
        self.assertEqual(ref_conflict(MATCH, {"ref_image_size": MATCH}), "")
        self.assertEqual(ref_conflict("max", {"ref_image_size": "MAX"}), "")

    def test_missing_side_stays_silent(self):
        """上游没接（仓库工作流）时不该多出这条警告。"""
        self.assertEqual(ref_conflict(MATCH, {}), "")
        self.assertEqual(ref_conflict(MATCH, {"ref_image_size": ""}), "")
        self.assertEqual(ref_conflict(MATCH, None), "")
        self.assertEqual(ref_conflict("", {"ref_image_size": "max"}), "")
        self.assertEqual(ref_conflict(None, {"ref_image_size": "max"}), "")

    def test_numeric_preset_conflict_is_reported(self):
        note = ref_conflict("512", {"ref_image_size": "1024"})
        self.assertIn("导演节点=512", note)
        self.assertIn("1024", note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
