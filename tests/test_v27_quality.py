# -*- coding: utf-8 -*-
"""v27 回归：2026-12-04「画质差 / 光线不稳定 / 频闪 / 强参考图」这一轮的两组新代码。

每条都对应一个**只有跑起来才会暴露**的问题，不是风格问题：

A. ``director._ref_effective_size`` / ``_ref_budget_notes``
   核心 ``MiniMaxH3ReferenceToVideo.execute`` 拿到我们的图之后**还会再缩一次**
   （match 按生成面积、其它值按 2048 短边，都只降不升，再对齐 32）。以前报告只写
   到本包这一步，"参考图进模型只剩 864×448" 完全看不见 —— 而 2026-12-04 实测
   PROJECT_NAME 的参考约束弱正是发生在这最后一缩上。所以：
   ① 我们的预测必须**逐字等于**核心那三行（含大小写与 32 取整），否则告警在骗人；
   ② 抄来的 ``REF_IMAGE_SHORT_EDGE`` / ``CANVAS_MULTIPLE`` 必须跟核心当前版本
      对上，核心一改、这条测试就红，而不是静默算错；
   ③ 三条告警文案都得真能 format 出来（本轮开发时其中两条就是**参数个数不匹配**，
      一-直要到实跑分支才 TypeError —— 写死在测试里，别让用户替我们踩）。

B. ``engine.lighting_stability`` / ``lighting_stability_note``
   逐帧量的是**只报告、不拒片**的光照指标。指标本身最容易错的三件事：
   ① 把镜头硬切当成频闪（必须先剔掉切点前后各 2 帧）；
   ② 把 uint8 张量按 0--1 解释（亮度差直接差 255 倍）；
   ③ 帧数太少时给出"稳定"的假结论（必须返回 None，调用方按"没测"处理）。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v27_quality.py
"""
import ast
import importlib
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
TESTS = Path(__file__).resolve().parent
COMFY_ROOT = ROOT.parents[1]
for _path in (str(ROOT), str(ROOT.parent), str(COMFY_ROOT), str(TESTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

FLOW = importlib.import_module("test_director_flow_v21")


def _literal(path, names):
    """从源文件里按 AST 取模块级字面量（不给整条 import 链打桩）。"""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                try:
                    found[target.id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass
    return found


def _load(path, names, namespace):
    """``FLOW._load_defs`` 的加强版：连模块级常量一起抽，测试桩不会和真值漂移。"""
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


DIRECTOR_DEFS = ("_ref_mode_text", "_ref_edge_limit", "_canvas_ref_limit",
                 "_ref_effective_size", "_ref_budget_notes",
                 "_ref_size_note", "_prepare_ref_images", "_fit_ref_image",
                 "_ref_line", "_cell",
                 "_display_width",
                 # 第 31 轮 cross_axis 要看证据 → 这条链上的检测器全部得跟着进
                 # 命名空间（v27 的 _load 只搬名单里的 def，不做闭包）。
                 "_white_background_fraction", "_content_runs", "_valid_cells",
                 "_merge_short_runs", "_valley_uniform", "_uniform_cells",
                 "_ref_view_boxes")
DIRECTOR_CONSTS = ("REF_SIZE_MATCH", "REF_SIZE_MAX", "REF_SIZE_OPTIONS",
                   "REF_IMAGE_SHORT_EDGE", "REF_BUDGET_KINDS", "CANVAS_STRIDE",
                   "_REF_COLS",
                   # 第 31 轮：cross_axis 那一档改成"先看证据再说话"，于是
                   # _ref_budget_notes 会真去跑拼贴检测 —— 这批阈值漏一项就是
                   # NameError（今天 6 例全挂在 REF_VIEW_MIN_CELLS 那一行）。
                   "REF_VIEW_INK", "REF_VIEW_GAP_RATIO", "REF_VIEW_MIN_CELLS",
                   "REF_VIEW_MAX_CELLS", "REF_VIEW_MIN_SIDE", "REF_VIEW_ASPECT",
                   "REF_VIEW_FILL", "REF_VIEW_COL_INK", "REF_VIEW_UNIFORM_WHITE",
                   "REF_VIEW_VALLEY_RATIO")
ENGINE_DEFS = ("_percentile", "_gain_fit", "_is_gain_step", "_block_corr",
               "lighting_stability", "lighting_stability_note",
               "lighting_replay_note")
ENGINE_CONSTS = ("LIGHTING_WINDOW_SECONDS", "LIGHTING_DRIFT_LUMA",
                 "LIGHTING_DRIFT_TINT", "LIGHTING_SHARP_SPREAD",
                 "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
                 "LIGHTING_CUT_DELTA", "LIGHTING_CUT_MEANABS",
                 "LIGHTING_REPLAY_D2", "LIGHTING_REPLAY_RATIO",
                 "LIGHTING_REPLAY_BODY_FLOOR", "FPS",
                 # 2026-12-05 的增益归因。漏了它们的话 `lighting_stability` 会在
                 # 收块那一行 NameError —— 本文件 16 例全挂在同一行上，挂相很难看，
                 # 但根因只是这张名单没跟着长。
                 "LIGHTING_GAIN_MIN", "LIGHTING_GAIN_IQR_MAX",
                 "LIGHTING_GAIN_CORR_MIN", "LIGHTING_GAIN_GRID")


def _director_namespace():
    import math
    import torch
    from marquee_director import ref_images as RI
    ns = {name: None for name in DIRECTOR_CONSTS}
    ns.update({"math": math, "torch": torch, "log": lambda *a: None,
               "warn": lambda *a: None,      # 检测失败只该降级，不该在测试里再抛
               "ref_images_mod": types.SimpleNamespace(
                   slot_label=lambda n: "<Picture %d>" % n,
                   CANVAS_STRIDE=RI.CANVAS_STRIDE),
               # ★ director._fit_ref_image 用 ``comfy.utils.common_upscale``
               #   （director.py:1022）。本文件的用例把它整体换成 lambda（第 362 行），
               #   所以这条路径现在没人跑 —— 但别名不在场就是"哪天不再替换，就当场
               #   NameError"。v53 的别名闸（test_5）点的就是这一类洞。
               "comfy": types.SimpleNamespace(
                   utils=types.SimpleNamespace(common_upscale=lambda t, *a, **k: t))})
    _load(SOURCE / "director.py", DIRECTOR_DEFS, ns)
    # 同 ENGINE_CONSTS 那条：名单漏一项在**调用点**才 NameError，报错看不出根因。
    leftover = [n for n in DIRECTOR_CONSTS if ns.get(n) is None]
    assert not leftover, "director.py 里没抽到这些常量：%s" % ", ".join(leftover)
    return ns


def _engine_namespace():
    import math
    import torch
    ns = {name: None for name in ENGINE_CONSTS}
    ns.update({"math": math, "torch": torch})
    # FPS 在 engine.py 里是 `from .common import ...`，不是模块级字面量，_load
    # 抽不到它；不补真值的话 `def lighting_stability(images, fps=FPS)` 的默认参数
    # 会在 exec 时绑成 None —— 测试全都在调用处显式传 fps，就永远发现不了。
    # 2026-12-04 拆分后本体住在 core/grid.py（纯标准库，可以直接 import 拿真值，
    # 不必再 AST 抠字面量 —— 抠出来的话改名就测不到了）。
    from marquee_director.core.grid import FPS as _GRID_FPS
    ns["FPS"] = _GRID_FPS
    assert ns["FPS"], "没从 core/grid.py 里读到 FPS，默认帧率没被真正测到"
    _load(SOURCE / "engine.py", ENGINE_DEFS, ns)
    # 抽进来的常量不许还停在 None。名单漏了一项 → 用的时候 NameError；改名了 → 这里
    # 直接说"没找到"。前一种今天真发生了：LIGHTING_GAIN_GRID 没进 ENGINE_CONSTS，
    # 本文件 16 例一起挂在 lighting_stability 的收块那一行，报错看不出根因。
    leftover = [n for n in ENGINE_CONSTS if ns.get(n) is None]
    assert not leftover, "engine.py 里没抽到这些常量：%s" % ", ".join(leftover)
    return ns


class ReferenceSizeTruthTests(unittest.TestCase):
    """我们的"进模型"预测必须等于核心的真实行为。"""

    @classmethod
    def setUpClass(cls):
        cls.ns = _director_namespace()

    def _core(self, width, height, ref_image_size, canvas_w, canvas_h):
        """逐字复刻 comfy_extras/nodes_minimax_h3.py 的 ref 缩放三行。"""
        import math
        w, h = width, height
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt((canvas_w * canvas_h) / (w * h)))
        else:
            scale = min(1.0, 2048 / min(w, h))
        return (max(32, round(w * scale / 32) * 32),
                max(32, round(h * scale / 32) * 32))

    def test_matches_the_core_on_every_mode(self):
        cases = [
            ((2048, 1088), "match", (480, 864)),
            ((2048, 1088), "max", (480, 864)),
            ((864, 448), "match", (480, 864)),
            ((448, 864), "match", (480, 864)),
            ((1536, 864), "1536", (480, 864)),
            ((512, 288), "512", (480, 864)),
            ((4000, 3000), "max", (480, 864)),
            ((1024, 1024), "match", (1024, 1024)),
            ((768, 768), "MATCH", (480, 864)),   # 核心区分大小写
            ((768, 768), 1, (480, 864)),         # 工作流控件错位的历史值
            ((64, 64), "match", (480, 864)),     # 小图：match 只降不升
        ]
        for size, mode, (cw, ch) in cases:
            settings = {"width": cw, "height": ch}
            ours = self.ns["_ref_effective_size"](size, mode, settings)
            core = self._core(size[0], size[1], mode, cw, ch)
            self.assertEqual(ours, core,
                             "mode=%r size=%s 画布=%dx%d：我们算 %s，核心是 %s"
                             % (mode, size, cw, ch, ours, core))

    def test_the_measured_2048x1088_landscape_grid_case(self):
        """实测事故：2048×1088 横向四视图 + 480×864 竖屏画布。"""
        settings = {"width": 480, "height": 864}
        # 本包 match 先把长边压到画布长边 864 → 864×448（_fit_ref_image 的产物）
        self.assertEqual(self.ns["_ref_effective_size"]((864, 448), "match", settings),
                         (864, 448))
        # 换 max 后本包不缩，核心按 2048 短边也缩不动 → 保住了 2048×1088
        self.assertEqual(self.ns["_ref_effective_size"]((2048, 1088), "max", settings),
                         (2048, 1088))

    def test_core_constants_have_not_drifted(self):
        """抄来的常量必须还和核心一致；核心改了这条就该红，而不是我们静默算错。"""
        core = COMFY_ROOT / "comfy_extras" / "nodes_minimax_h3.py"
        if not core.exists():
            self.skipTest("核心文件不在 %s（非便携安装）" % core)
        values = _literal(core, {"REF_IMAGE_SHORT_EDGE", "CANVAS_MULTIPLE"})
        self.assertEqual(self.ns["REF_IMAGE_SHORT_EDGE"],
                         values.get("REF_IMAGE_SHORT_EDGE"),
                         "核心的 REF_IMAGE_SHORT_EDGE 变了，_ref_effective_size 的"
                         " max 口径要跟着改")
        self.assertEqual(self.ns["CANVAS_STRIDE"], values.get("CANVAS_MULTIPLE"),
                         "核心的 CANVAS_MULTIPLE 变了，32 对齐的预测就不成立了")

    def test_garbage_inputs_never_raise(self):
        settings = {"width": 480, "height": 864}
        for size in (None, (), (0, 0), (-1, 448), ("a", "b")):
            try:
                self.ns["_ref_effective_size"](size, "match", settings)
            except (TypeError, ValueError) as exc:
                self.fail("_ref_effective_size(%r) 抛 %s" % (size, exc))
        for bad_settings in ({}, {"width": 0, "height": 0}, None, {"width": "x"}):
            try:
                self.ns["_ref_budget_notes"]("Picture 1", (864, 448), "match",
                                             bad_settings)
            except Exception as exc:      # noqa: BLE001  —— 诊断代码绝不能炸渲染
                self.fail("_ref_budget_notes(%r) 抛 %s: %s"
                          % (bad_settings, type(exc).__name__, exc))

    def test_max_option_is_reachable_from_the_panel(self):
        self.assertIn("max", self.ns["REF_SIZE_OPTIONS"])
        self.assertIn("match", self.ns["REF_SIZE_OPTIONS"])

    def test_size_note_never_calls_max_unlimited(self):
        # 旧文案对 max 打"长边 ≤ 不限"，会让人以为参考图原封不动进模型。
        note = self.ns["_ref_size_note"]("max", {"width": 480, "height": 864})
        self.assertNotIn("不限", note)
        self.assertIn("2048", note)
        self.assertIn("短边", note)
        self.assertNotIn("不限",
                         self.ns["_ref_size_note"]("match", {"width": 480, "height": 864}))

    def test_size_note_only_promises_the_eff_column_when_it_is_printed(self):
        # _ref_line 只在核心又缩了一次时印第三列；头部文案不能承诺一张不存在的列。
        note = self.ns["_ref_size_note"]("match", {"width": 480, "height": 864})
        self.assertIn("进模型", note)
        hidden = self.ns["_ref_size_note"]("match", {"width": 480, "height": 864},
                                           shows_eff=False)
        self.assertNotIn("见下表", hidden)
        self.assertIn("不单列", hidden)
        # 2026-12-04 实测：match 下本包交付 864×448，核心面积没超，恒等不再缩。
        self.assertEqual((864, 448),
                         self.ns["_ref_effective_size"]((864, 448), "match",
                                                         {"width": 480, "height": 864}))


class ReferenceBudgetNoteTests(unittest.TestCase):
    """告警必须真能生成（本轮两条都栽过 format 参数个数不匹配）。"""

    @classmethod
    def setUpClass(cls):
        cls.ns = _director_namespace()

    def _kinds(self, size, mode, canvas):
        notes = self.ns["_ref_budget_notes"]("Picture 1", size, mode, canvas)
        self.assertIsInstance(notes, list)
        for kind, text in notes:
            self.assertIn(kind, self.ns["REF_BUDGET_KINDS"])
            self.assertIsInstance(text, str)
            # 残留的 %d/%s/%.2f 说明占位符和参数没对上
            for token in ("%d", "%s", "%.1f", "%.2f", "%%"):
                self.assertNotIn(token, text, "%s 类告警没格式化干净：%s" % (kind, text))
        return [kind for kind, _text in notes]

    def test_landscape_grid_on_portrait_canvas_warns(self):
        kinds = self._kinds((864, 448), "match", {"width": 480, "height": 864})
        self.assertIn("cross_axis", kinds)
        self.assertNotIn("max_cost", kinds)

    def test_max_mode_reports_token_cost(self):
        kinds = self._kinds((2048, 1088), "max", {"width": 480, "height": 864})
        self.assertIn("max_cost", kinds)

    def test_small_reference_reports_detail_loss(self):
        kinds = self._kinds((256, 256), "512", {"width": 768, "height": 768})
        self.assertIn("low_detail", kinds)

    def test_aligned_single_portrait_reference_stays_quiet(self):
        # 竖屏单张、和画布同比例：不该有任何告警，否则警告会变成噪音。
        self.assertEqual(self._kinds((448, 864), "match",
                                     {"width": 480, "height": 864}), [])

    def test_text_names_the_actionable_fix(self):
        notes = dict(self.ns["_ref_budget_notes"](
            "Picture 1", (864, 448), "match", {"width": 480, "height": 864}))
        self.assertIn("裁成", notes["cross_axis"])
        self.assertIn("864×448", notes["cross_axis"])
        # ★ 第 31 轮：没有原图可判时**不许**再断言"这是拼贴"。2026-12-06 现场
        #   就是这句"多半是横排多视图拼图"把用户支去裁一张根本不存在的格子。
        self.assertIn("看不出是拼贴", notes["cross_axis"])
        self.assertNotIn("格拼贴", notes["cross_axis"])

    def _sheet(self, cols=2, cell=380, gap=24, bridge=False):
        """白底拼贴（h/w 都要过 ``REF_VIEW_MIN_SIDE*2``，否则"小图不值得切"先返回空）。

        ``bridge=True`` 时把整条缝用一条 11% 高的桥糊住：列投影再没有低于
        ``REF_VIEW_COL_INK`` 的列 → 缝路径只有一个区段 → 只能靠均匀网格兜底
        （00013 的真实形状）。
        """
        torch = self.ns["torch"]
        h = cell + 160
        w = cols * cell + (cols - 1) * gap + 80
        img = torch.ones(1, h, w, 3)
        g = torch.Generator().manual_seed(7)
        for c in range(cols):
            x0 = 40 + c * (cell + gap)
            img[0, 80:80 + cell, x0:x0 + cell, :] = (
                torch.rand(cell, cell, 1, generator=g) * 0.6 + 0.15)
        if bridge:
            gx = 40 + cell
            img[0, 80 + cell - 60:80 + cell, gx:gx + gap, :] = 0.4
        return img

    def test_cross_axis_promises_splitting_only_when_cells_exist(self):
        """切得出格 → 说拆分；切不出 → 说必须手工裁；实拍单图 → 说是取材问题。"""
        canvas = {"width": 480, "height": 864}
        notes = dict(self.ns["_ref_budget_notes"](
            "Picture 1", (864, 448), "match", canvas, image=self._sheet()))
        self.assertIn("检出 2 格拼贴", notes["cross_axis"])
        self.assertIn("别关拆分", notes["cross_axis"])

        blob = self.ns["torch"].ones(1, 700, 700, 3)
        blob[0, :, 250:450, :] = 0.4                    # 大片白底、但只有一个块
        notes = dict(self.ns["_ref_budget_notes"](
            "Picture 1", (864, 448), "match", canvas, image=blob))
        self.assertIn("必须手工裁成单张", notes["cross_axis"])
        self.assertNotIn("别关拆分", notes["cross_axis"])

        photo = self.ns["torch"].rand(1, 648, 648, 3,
                                      generator=self.ns["torch"].Generator().manual_seed(9))
        notes = dict(self.ns["_ref_budget_notes"](
            "Picture 1", (864, 448), "match", canvas, image=photo))
        self.assertIn("是**单张**图、不是拼贴", notes["cross_axis"])
        self.assertIn("取材", notes["cross_axis"])
        self.assertNotIn("裁成单张再接", notes["cross_axis"])

    def test_bridge_sheet_still_splits_via_uniform_fallback(self):
        """没有成缝的空白、只有窄桥：缝路径空手，均匀网格兜底要顶上（00013 那一类）。"""
        self.assertEqual(len(self.ns["_ref_view_boxes"](self._sheet(bridge=True))), 2)


class PrepareRefImagesWarningMergeTests(unittest.TestCase):
    """四张同类参考图只能播一条告警，不然报告被刷平。"""

    def setUp(self):
        self.ns = _director_namespace()
        self.settings = {"width": 480, "height": 864}

    def _run(self, count, mode="match"):
        # `_fit_ref_image` 是 mock 边界：直接给"交付尺寸"，只测告警合并逻辑。
        self.ns["_fit_ref_image"] = lambda image, max_edge: (
            image, True, (2048, 1088), (864, 448))
        images = {i + 1: "tensor-%d" % i for i in range(count)}
        warnings = []
        out, details = self.ns["_prepare_ref_images"](
            images, mode, self.settings,
            labels={i + 1: "Picture %d" % (i + 1) for i in range(count)},
            warnings=warnings)
        return out, details, warnings

    def test_same_class_collapses_into_one_warning(self):
        _out, details, warnings = self._run(4)
        axis = [w for w in warnings if "横竖方向差" in w]
        self.assertEqual(len(axis), 1, "同类告警没合并：%r" % warnings)
        self.assertIn("同类还有 3 张", axis[0])
        self.assertEqual([d["label"] for d in details],
                         ["Picture 1", "Picture 2", "Picture 3", "Picture 4"])

    def test_details_expose_the_effective_size(self):
        _out, details, _warnings = self._run(1)
        self.assertEqual(details[0]["new"], "864x448")
        self.assertEqual(details[0]["eff"], "864x448",
                         "报告必须写出「进模型」的真实尺寸，否则 match 的压缩看不见")

    def test_no_warnings_argument_still_works(self):
        # 老调用点（分镜覆盖）不传 warnings，必须照常返回池和明细。
        self.ns["_fit_ref_image"] = lambda image, max_edge: (
            image, False, (864, 448), (864, 448))
        out, details = self.ns["_prepare_ref_images"](
            [1], "match", self.settings, labels=None)
        self.assertEqual(out, [1])
        self.assertEqual(len(details), 1)
        self.assertIn("eff", details[0])

    def test_list_input_keeps_list_output(self):
        out, _details, _warnings = self._run(2)
        self.assertIsInstance(out, dict)
        out2, _d2 = self.ns["_prepare_ref_images"](
            ["a", "b"], "match", self.settings)
        self.assertEqual(out2, ["a", "b"])


class RefLineFormattingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _director_namespace()

    def test_effective_column_only_when_it_differs(self):
        same = self.ns["_ref_line"]("Picture 1", "2048x1088", "864x448", "已缩放", "864x448")
        self.assertEqual(same.count("864x448"), 1,
                         "交付尺寸和进模型尺寸一样时不该再印一列：%r" % same)
        diff = self.ns["_ref_line"]("Picture 1", "4000x3000", "4000x3008", "原样",
                                    "2720x2048")
        self.assertIn("2720x2048", diff)
        self.assertEqual(diff.count("4000x3008"), 1)

    def test_old_four_argument_call_still_works(self):
        line = self.ns["_ref_line"]("Picture 1", "2048x1088", "864x448", "已缩放")
        self.assertIn("864x448", line)
        self.assertIn("已缩放", line)


def _clip(builder, count, fps=24):
    """按逐帧回调构造 [T,H,W,3] 的 float 张量（0--1）。"""
    import torch
    frames = []
    for i in range(count):
        frames.append(builder(i))
    return torch.stack(frames)


class LightingStabilityTests(unittest.TestCase):
    """指标本身的可信度：硬切≠频闪、uint8 量级、样本不足要说"没测"。"""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.ns = _engine_namespace()

    def _flat(self, value, size=16):
        return self.torch.full((size, size, 3), float(value))

    def test_flat_clip_is_quiet(self):
        images = _clip(lambda i: self._flat(0.5), 48)
        metrics = self.ns["lighting_stability"](images, fps=24)
        self.assertIsNotNone(metrics)
        self.assertEqual(metrics["hard_cuts"], [])
        self.assertAlmostEqual(metrics["luma_drift"], 0.0, places=3)
        self.assertIsNone(self.ns["lighting_stability_note"](metrics),
                          "完全静止的画面不该报警：%r" % metrics)

    def test_too_few_frames_is_not_reported_as_stable(self):
        images = _clip(lambda i: self._flat(0.5), 6)
        self.assertIsNone(self.ns["lighting_stability"](images, fps=24))
        self.assertIsNone(self.ns["lighting_stability_note"](None))

    def test_hard_cut_is_not_counted_as_flicker(self):
        # 中段一刀：亮度台阶 0.4，切点前后必须被剔出闪烁统计。
        def build(i):
            return self._flat(0.2 if i < 60 else 0.6)
        images = _clip(build, 120)
        metrics = self.ns["lighting_stability"](images, fps=24)
        self.assertEqual(metrics["hard_cuts"], [60])
        self.assertLess(metrics["flicker_abs_d2_mean"], 0.1,
                        "硬切被当成镜头内频闪了：%r" % metrics)
        note = self.ns["lighting_stability_note"](metrics) or ""
        self.assertNotIn("来回摆", note)

    def test_alternating_flicker_inside_a_shot_is_caught(self):
        # 无切点、逐帧明暗交替：这才是"频闪"，必须报。
        def build(i):
            return self._flat(0.35 + (0.25 if i % 2 else 0.0))
        metrics = self.ns["lighting_stability"](_clip(build, 96), fps=24)
        self.assertEqual(metrics["hard_cuts"], [], "交替闪烁被判成硬切了")
        self.assertGreaterEqual(metrics["flicker_share_ge_limit"],
                                self.ns["LIGHTING_FLICKER_SHARE"])
        note = self.ns["lighting_stability_note"](metrics)
        self.assertIsNotNone(note)
        self.assertIn("来回摆", note)

    def test_slow_luma_drift_is_reported(self):
        def build(i):
            return self._flat(0.2 + 0.6 * i / 119.0)
        metrics = self.ns["lighting_stability"](_clip(build, 120), fps=24)
        self.assertGreaterEqual(abs(metrics["luma_drift"]),
                                self.ns["LIGHTING_DRIFT_LUMA"])
        self.assertIn("亮度慢漂", self.ns["lighting_stability_note"](metrics))

    def test_tint_drift_is_reported(self):
        def build(i):
            # G 固定、R 从 0.85 滑到 0.35：纯色温漂移，亮度差被压到阈值以下
            return self.torch.cat([self._flat(0.85 - 0.5 * i / 95.0)[..., 0:1],
                                   self._flat(0.5)[..., 1:2],
                                   self._flat(0.5)[..., 2:3]], dim=-1)
        metrics = self.ns["lighting_stability"](_clip(build, 96), fps=24)
        self.assertGreaterEqual(abs(metrics["tint_drift"]),
                                self.ns["LIGHTING_DRIFT_TINT"])
        self.assertIn("色温漂移", self.ns["lighting_stability_note"](metrics))

    def test_uint8_frames_are_read_as_0_255(self):
        # 同一内容的 uint8 与 float/255 版本，亮度均值必须一致（不是差 255 倍）。
        import torch
        float_clip = _clip(lambda i: self._flat(0.5), 24)
        byte_clip = (float_clip * 255.0).to(torch.uint8)
        a = self.ns["lighting_stability"](float_clip, fps=24)
        b = self.ns["lighting_stability"](byte_clip, fps=24)
        self.assertAlmostEqual(a["luma_range"][1], b["luma_range"][1], delta=2.0,
                               msg="uint8 被按 0--1 解释了")

    def test_metrics_survive_a_batch_boundary(self):
        """分批是 16 帧一轮，帧间量（mean_abs/d2）不能跨批断裂。"""
        def build(i):
            return self._flat(0.2 + 0.5 * (1 if i >= 33 else 0))
        metrics = self.ns["lighting_stability"](_clip(build, 48), fps=24)
        self.assertEqual(metrics["hard_cuts"], [33],
                         "跨批的切点没被认出来（previous 在批与批之间断了）")

    def test_default_fps_is_the_chain_rate(self):
        """不传 fps 时得用 H3 的 24fps —— 窗口是按秒算的，绑错就等于窗口长度错。"""
        images = _clip(lambda i: self._flat(0.5), 48)
        metrics = self.ns["lighting_stability"](images)
        self.assertEqual(metrics["fps"], float(self.ns["FPS"]))

    def test_percentile_matches_numpy(self):
        import numpy as np
        values = list(np.linspace(0.0, 1.0, 37)) + [9.5]
        for q in (0, 5, 50, 95, 100):
            self.assertAlmostEqual(self.ns["_percentile"](values, q),
                                   float(np.percentile(values, q)), places=6)
        self.assertEqual(self.ns["_percentile"]([], 50), 0.0)
        self.assertEqual(self.ns["_percentile"]([3.0], 5), 3.0)


class ReplayWindowTests(unittest.TestCase):
    """★ 2026-12-04：段首「交接回放窗」必须与段身分开量。

    背景（全部实测，见 docs/selfcheck-2026-12-03-v26.md 第 16 节）：每段开头 12 个
    video token = 39 像素帧是模型把上一段尾部**重演**一遍，seg_02 那 39 帧的 |d2|
    均值 2.51、逐帧 MAD 最大 25.7 灰阶，而同样的内容在 seg_01 尾部只有 0.17。
    这 39 帧被 ``video_io.resolve_join_points`` 整窗裁掉，成片里一帧都不剩 —— 但
    用户直接打开 seg_02.mp4 看到的就是它，于是报「画面崩了」。

    钉死五件事：段身指标不再被回放窗污染；回放窗本身要单独报出来；它**不算故障**
    （不能带着"加步数/接参考图"那段建议跑）；窗宽为 0 时行为与改动前一致；
    段太短时段身至少还剩 8 帧。
    """

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.ns = _engine_namespace()

    def _flat(self, value, size=16):
        return self.torch.full((size, size, 3), float(value))

    def _alternating_head(self, i):
        """前 39 帧整幅明暗交替（重演窗的真实样子），之后一动不动。"""
        if i < 39:
            return self._flat(0.30 if i % 2 else 0.60)
        return self._flat(0.45)

    def test_head_window_excluded_from_body_flicker(self):
        metrics = self.ns["lighting_stability"](
            _clip(self._alternating_head, 96), fps=24, replay_frames=39)
        self.assertEqual(metrics["replay_frames"], 39)
        self.assertLess(metrics["flicker_abs_d2_mean"], 0.1,
                        "段身明明一动不动，回放窗把 |d2| 均值抬上来了：%r" % metrics)
        self.assertEqual(metrics["flicker_frames_measured"], 96 - 39 - 2,
                         "统计帧数没按窗宽扣掉（跨界那一帧两侧都不算）")
        self.assertGreaterEqual(metrics["replay_abs_d2_p95"],
                                self.ns["LIGHTING_REPLAY_D2"])
        self.assertGreaterEqual(metrics["replay_vs_body_d2"],
                                self.ns["LIGHTING_REPLAY_RATIO"])

    def test_replay_note_survives_a_diluted_window(self):
        """★ 2026-12-05 真实 seg_05 的形状：**几帧很凶 + 三十帧很平**。

        绝对幅度那条门槛原本量窗内均值，于是重演越"短促"越容易被剩下几十帧平的画面
        稀释掉，说明句恰好在该出现的时候沉默 —— 而它要防的就是"打开分段文件以为崩了"。
        实测成片 seg_05：均值 1.297（不过 1.5 门槛）、p95 4.283、段身 0.195（5.2 倍）。
        这里用三个孤立鼓包复现同一形状（均值刻意压在门槛下、p95 远在门槛上），
        钉住"换成 p95 之后仍然只加不减"：倍数那条继续用水位，防止本来就抖的镜头
        被解释成交接重演。
        """
        bump = 7.3 / 255.0          # 一个鼓包给 |d2| 贡献 7.3 / 3.65 / 3.65 灰阶

        def head(i):
            return self._flat(0.50 + (bump if i in (2, 10, 18) else 0.0))

        metrics = self.ns["lighting_stability"](
            _clip(head, 96), fps=24, replay_frames=39)
        self.assertLess(metrics["replay_abs_d2_mean"],
                        self.ns["LIGHTING_REPLAY_D2"],
                        "这个夹具的意义就是均值过不了旧门槛：%r" % metrics)
        self.assertGreaterEqual(metrics["replay_abs_d2_p95"],
                                self.ns["LIGHTING_REPLAY_D2"])
        self.assertGreaterEqual(metrics["replay_vs_body_d2"],
                                self.ns["LIGHTING_REPLAY_RATIO"])
        note = self.ns["lighting_replay_note"](metrics)
        self.assertIsNotNone(note, "重演只有几帧凶，就不解释了吗？")
        self.assertIn("p95", note)
        self.assertIn("属正常", note)
        # 反过来：同样的凶幅但**整段一样抖**（比值≈1）仍然不许算成交接重演。
        metrics["replay_vs_body_d2"] = 1.2
        self.assertIsNone(self.ns["lighting_replay_note"](metrics))

    def test_replay_window_is_named_but_not_an_alarm(self):
        metrics = self.ns["lighting_stability"](
            _clip(self._alternating_head, 96), fps=24, replay_frames=39)
        note = self.ns["lighting_replay_note"](metrics)
        self.assertIsNotNone(note, "回放窗抖成这样却一句话都不说，用户只能以为崩了")
        self.assertIn("回放窗", note)
        self.assertIn("成片里没有这些帧", note)
        self.assertIn("属正常", note)
        # ★ 分家的关键：说明句不能挂着"加步数/接参考图"那套建议跑（对这个窗是错的），
        #   也不能同时被算成故障报警。
        self.assertNotIn("这是采样/条件侧的问题", note)
        self.assertIsNone(self.ns["lighting_stability_note"](metrics),
                          "段身一动不动，回放窗不该进报警句")

    def test_replay_note_needs_both_gates(self):
        """整段一样抖（比值≈1）：只许报警，不许把故障解释成交接重演。"""
        def build(i):
            return self._flat(0.35 + (0.25 if i % 2 else 0.0))
        metrics = self.ns["lighting_stability"](
            _clip(build, 96), fps=24, replay_frames=39)
        self.assertIsNone(self.ns["lighting_replay_note"](metrics))
        self.assertIn("来回摆", self.ns["lighting_stability_note"](metrics))
        metrics["replay_vs_body_d2"] = 1.2      # 绝对幅度够、比值不够 → 不解释
        self.assertIsNone(self.ns["lighting_replay_note"](metrics))
        self.assertIsNone(self.ns["lighting_replay_note"](None))
        self.assertIsNone(self.ns["lighting_replay_note"]({}))

    def test_without_the_window_the_same_clip_reports_flicker(self):
        """不报窗宽就退回老行为：这段必须被当成整幅频闪 —— 证明分家真的在起作用。"""
        metrics = self.ns["lighting_stability"](
            _clip(self._alternating_head, 96), fps=24)
        self.assertEqual(metrics["replay_frames"], 0)
        self.assertGreaterEqual(metrics["flicker_abs_d2_mean"],
                                self.ns["LIGHTING_FLICKER_D2"])
        self.assertIn("来回摆", self.ns["lighting_stability_note"](metrics))

    def test_replay_frames_zero_is_byte_identical_to_the_old_call(self):
        images = _clip(lambda i: self._flat(0.2 + 0.5 * (1 if i >= 33 else 0))
                       if i % 7 else self._flat(0.35), 72)
        a = self.ns["lighting_stability"](images, fps=24)
        b = self.ns["lighting_stability"](images, 24, 0)
        for key in ("hard_cuts", "shots", "luma_range", "luma_drift", "tint_drift",
                    "sharpness_spread", "flicker_frames_measured",
                    "flicker_abs_d2_mean", "flicker_abs_d2_p95",
                    "flicker_share_ge_limit"):
            self.assertEqual(a[key], b[key])
        self.assertEqual(a["replay_frames"], 0)
        self.assertEqual(a["replay_abs_d2_mean"], 0.0)
        self.assertEqual(a["replay_vs_body_d2"], 0.0)

    def test_head_drift_no_longer_counted_as_shot_drift(self):
        """段首 39 帧一路变亮、段身恒定：老口径会喊「镜头内亮度慢漂」。"""
        def build(i):
            return self._flat(0.2 + 0.6 * i / 38.0 if i < 39 else 0.8)
        images = _clip(build, 96)
        old = self.ns["lighting_stability"](images, fps=24)
        self.assertGreaterEqual(abs(old["luma_drift"]),
                                self.ns["LIGHTING_DRIFT_LUMA"])
        self.assertIn("亮度慢漂", self.ns["lighting_stability_note"](old))
        new = self.ns["lighting_stability"](images, fps=24, replay_frames=39)
        self.assertLess(abs(new["luma_drift"]), self.ns["LIGHTING_DRIFT_LUMA"],
                        "回放窗的爬坡还在抬段身漂移：%r" % new)
        self.assertNotIn("亮度慢漂", self.ns["lighting_stability_note"](new) or "")
        self.assertEqual(new["luma_drift_shot"][0], 39, "漂移镜头应当从窗外起算")
        self.assertIsNone(self.ns["lighting_replay_note"](new),
                          "段首是慢爬不是来回摆，不该按回放窗闪烁解释")

    def test_uniformly_bad_clip_does_not_blame_the_replay_window(self):
        """整段都在抖（比值≈1）：这是真故障，不该被解释成交接重演。"""
        def build(i):
            return self._flat(0.35 + (0.25 if i % 2 else 0.0))
        metrics = self.ns["lighting_stability"](
            _clip(build, 96), fps=24, replay_frames=39)
        self.assertGreaterEqual(metrics["replay_abs_d2_p95"],
                                self.ns["LIGHTING_REPLAY_D2"], "先确认绝对幅度真的够")
        self.assertLess(metrics["replay_vs_body_d2"],
                        self.ns["LIGHTING_REPLAY_RATIO"], "前提：段身一样抖，比值≈1")
        self.assertIn("来回摆", self.ns["lighting_stability_note"](metrics))
        self.assertIsNone(self.ns["lighting_replay_note"](metrics))

    def test_short_segment_keeps_a_body(self):
        images = _clip(lambda i: self._flat(0.5), 20)
        metrics = self.ns["lighting_stability"](images, fps=24, replay_frames=39)
        self.assertEqual(metrics["replay_frames"], 20 - 8,
                         "窗宽顶到段长时至少得给段身留 8 帧")
        self.assertGreaterEqual(metrics["flicker_frames_measured"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
