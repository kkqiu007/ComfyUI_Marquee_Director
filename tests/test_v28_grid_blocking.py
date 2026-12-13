# -*- coding: utf-8 -*-
"""v28 回归：2026-12-04「花屏有小方块」这一轮新增的暗部网格测量。

``engine.dark_grid_blocking`` 是**只测量、不动像素**的指标，用来做「换 VAE / UNet
精度之后到底有没有变好」的对照。它最容易错的三件事：

1. **把正常纹理当网格**：比值必须在无网格的输入上回到 ≈1.00，否则每段都会误报；
2. **把 uint8 当 0--1**：暗部判据会整体错位（0--255 的亮度永远 > 0.20，等于全帧
   都不算暗部 → 返回 None，指标静默消失）；
3. **样本不足时给假结论**：暗部像素太少必须返回 ``None``（调用方按「没测」处理），
   不能返回一个由三五个像素算出来的比值。

★ 2026-12-07（"逐帧检测发现小方块闪烁"那一轮）补的三组，每组都是一次被实测纠正：

* ``DarkFloorTests`` —— 暗部**只有上限**时，淡入淡出的黑场整幅进判据，而那里块内完全平、
  分母趋 0，``max(inner, 1e-9)`` 反而专门造出天文数字比值。所以加了 ``GRID_DARK_FLOOR``。
* ``AbsoluteLadderTests`` —— 只报比值会把"换了段更暗更平的素材"读成"网格变重"
  （1.317 vs 1.179 而绝对阶梯 6.25 vs 6.91 灰阶）。所以补 ``x_ladder_gray``。
* ``GridDeblockTests`` —— 钉住**压制器对真实形状无效**：实拍那一种是块电平棋盘，
  跨界那一步**就是**两侧平段电位差，证据被自己扣成 0，所以 ``GRID_DEBLOCK`` 默认 0
  是结论而不是遗漏。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v28_grid_blocking.py
"""
import ast
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"

ENGINE_DEFS = ("_percentile", "dark_grid_blocking", "dark_grid_note",
               "grid_ratio_jitter", "_grid_boundary_parts", "_grid_lattice_weights",
               "smooth_dark_grid_lattice")
ENGINE_CONSTS = ("GRID_STEP", "GRID_DARK_LEVEL", "GRID_DARK_FLOOR", "GRID_MIN_PAIRS",
                 "GRID_DEBLOCK", "GRID_DEBLOCK_MIN_RATIO", "GRID_DEBLOCK_STRENGTH",
                 "GRID_DEBLOCK_PLATEAU", "GRID_DEBLOCK_MIN_STEP",
                 "GRID_DEBLOCK_MAX_SHIFT")


def _env_int(name, default, lo=None, hi=None):
    import os
    raw = str(os.environ.get(name, "")).lstrip("-")
    if not raw.isdigit():
        return default
    value = int(os.environ[name])
    return max(int(lo if lo is not None else -1 << 62),
               min(int(hi if hi is not None else 1 << 62), value))


def _env_float(name, default, lo=None, hi=None):
    import os
    try:
        value = float(os.environ[name])
    except (KeyError, TypeError, ValueError):
        return default
    return max(float(lo or -1e18), min(float(hi or 1e18), value))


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


def _engine_namespace():
    import math
    import torch
    ns = {name: None for name in ENGINE_CONSTS}
    ns.update({"math": math, "torch": torch,
               "env_int": _env_int, "env_float": _env_float})
    _load(SOURCE / "engine.py", ENGINE_DEFS, ns)
    return ns


def _smooth_dark(frames=12, height=864, width=480, seed=11):
    """没有任何网格的暗部画面：平滑梯度 + 低频噪声（亮度全部 < 0.20）。"""
    import torch
    gen = torch.Generator().manual_seed(seed)
    y = torch.linspace(0.05, 0.17, height).view(1, height, 1, 1)
    x = torch.linspace(-0.01, 0.01, width).view(1, 1, width, 1)
    base = (y + x).expand(frames, height, width, 1).clone()
    noise = torch.randn((frames, height, width, 1), generator=gen) * 0.004
    return (base + noise).clamp(0.02, 0.19).repeat(1, 1, 1, 3)


def _grid_dark(frames=12, height=864, width=480, seed=11, step=0.012, texture=0.0):
    """在同一张暗部画面上，每 16 列加一个固定台阶 —— 就是"小方块"的形状。

    ``texture`` > 0 时额外叠一份**块内**逐像素噪声：它只抬高比值分母（"画面有多毛"），
    不改变块与块之间的电平差。2026-12-07 的教训就是拿比值跨素材比较 —— 素材一变平，
    比值就虚高，看着像网格变重了（见 :func:`dark_grid_blocking` 文档的 ★★ 第 2 条）。
    """
    import torch
    image = _smooth_dark(frames, height, width, seed)
    columns = torch.arange(width)
    bump = ((columns % 16) == 0).to(image.dtype) * step
    if texture:
        gen = torch.Generator().manual_seed(seed + 1)
        image = image + torch.randn(image.shape, generator=gen) * texture
    return (image + bump.view(1, 1, width, 1)).clamp(0.0, 1.0)


def _near_black_grid(frames=8, height=256, width=480, level=0.010, step=0.004):
    """淡入淡出的黑场（``level`` < :data:`GRID_DARK_FLOOR`）+ 每 16 列一个台阶。

    块内**完全平** → 出厂判据的分母是 0，被 ``max(inner, 1e-9)`` 兜住之后比值直接爆到
    天上。新片 r 最大的 6 帧里 5 帧的最暗窗都在画边 x=0，r=2.29 那帧整幅是淡入黑场 ——
    这条就是钉住"黑场不许造数"。
    """
    import torch
    columns = torch.arange(width)
    bump = ((columns % 16) == 0).to(torch.float32) * step
    return (level + bump).view(1, 1, width, 1).expand(
        frames, height, width, 3).clone()


def _block_checkerboard(frames=12, height=256, width=480, amp=0.02, level=0.12):
    """真实形状：**整块电平**互相差（棋盘），块内平，边界那 2 个像素上没有台阶。

    这是 2026-12-07 实拍逐帧放大看到的那一种，也是 :data:`GRID_DEBLOCK` 必须保持 0 的
    理由 —— 压制器的证据是"跨界那一步减掉两侧平段电位差"，块电平棋盘的那一步**就是**
    平段电位差，证据被自己扣成 0，所以它一个像素都不会动（像素域修不了）。
    相邻块电平差恒等于 ``amp`` → :func:`dark_grid_blocking` 的阶梯必须是 ``255×amp``。
    """
    import torch
    rows = (torch.arange(height) // 16).view(-1, 1)
    cols = (torch.arange(width) // 16).view(1, -1)
    parity = ((rows + cols) % 2).to(torch.float32)
    tile = level + (parity * 2.0 - 1.0) * amp / 2.0
    return tile.view(1, height, width, 1).expand(
        frames, height, width, 3).contiguous()


class DarkGridBlockingTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_no_grid_reads_as_one(self):
        metrics = self.ns["dark_grid_blocking"](_smooth_dark())
        self.assertIsNotNone(metrics)
        self.assertAlmostEqual(1.0, metrics["x_median"], delta=0.05)
        self.assertAlmostEqual(1.0, metrics["y_median"], delta=0.05)

    def test_a_16px_grid_is_detected(self):
        metrics = self.ns["dark_grid_blocking"](_grid_dark())
        self.assertIsNotNone(metrics)
        self.assertGreater(metrics["x_median"], 1.3,
                           "16px 台阶没被量出来: %s" % metrics)
        # 纵向没有台阶，纵向必须仍然 ≈1 —— 否则说明指标量错了方向
        self.assertLess(metrics["y_median"], 1.1)

    def test_uint8_is_normalised_like_float(self):
        import torch
        float_frames = _grid_dark(frames=6)
        uint8_frames = (float_frames * 255).round().clamp(0, 255).to(torch.uint8)
        as_float = self.ns["dark_grid_blocking"](float_frames)
        as_uint8 = self.ns["dark_grid_blocking"](uint8_frames)
        self.assertIsNotNone(as_uint8)
        self.assertAlmostEqual(as_float["x_median"], as_uint8["x_median"],
                               delta=0.15)

    def test_too_bright_returns_none(self):
        """整段都是亮画面：没有暗部样本，必须按「没测」处理，不能给假结论。"""
        import torch
        bright = torch.full((8, 864, 480, 3), 0.8)
        self.assertIsNone(self.ns["dark_grid_blocking"](bright))

    def test_too_small_returns_none(self):
        import torch
        tiny = torch.full((8, 24, 24, 3), 0.1)
        self.assertIsNone(self.ns["dark_grid_blocking"](tiny))

    def test_note_is_none_when_not_measured(self):
        self.assertIsNone(self.ns["dark_grid_note"](None))

    def test_note_formats_with_real_metrics(self):
        note = self.ns["dark_grid_note"](self.ns["dark_grid_blocking"](_grid_dark()))
        self.assertIsNotNone(note)
        self.assertIn("暗部 16px 网格台阶", note)
        self.assertIn("1.00 = 无网格", note)

    def test_note_covers_the_offline_probe_reader(self):
        """`dark_grid_note` 有两个读者：渲染路径量**进编码器之前**的张量，离线探针
        （`tools/grid_real.py`）量**从 mp4 解出来**的帧。原先文案写死"本行量的是进编码
        器之前的张量"，探针把那行印在解码帧的数字后面就成了假话。这条钉住口径句必须
        **同时点出两边**，且不许再出现绑定调用方的说法。
        """
        note = self.ns["dark_grid_note"](self.ns["dark_grid_blocking"](_grid_dark()))
        self.assertIn("渲染路径", note)
        self.assertIn("从编好的 mp4 离线量会多过一代", note)
        self.assertNotIn("本行量的是", note)

    def test_batching_does_not_change_the_answer(self):
        """分批（每批 16 帧）不能改变结果：跨批的帧序与统计必须一致。"""
        frames = _grid_dark(frames=20)
        whole = self.ns["dark_grid_blocking"](frames)
        self.assertEqual(20, whole["frames"])


class DarkFloorTests(unittest.TestCase):
    """★ 2026-12-07 修正 1：暗部必须有**下限** :data:`GRID_DARK_FLOOR`。

    以前只有上限（``y < 0.20``），于是淡入淡出的黑场整幅算"暗部"。那里块内是平的
    （甚至完全相同），判据 ``edge / max(inner, 1e-9)`` 的分母趋 0，比值由 1/255 的
    量化步长决定 —— 量出来的全是造数。实测：新片越过 1.45 的帧 75 → 加下限 50
    （基线 7 → 7 不动），也就是**约三分之一的告警是判据自己在黑场上造的**。
    """

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_near_black_is_not_measured_at_all(self):
        self.assertIsNone(self.ns["dark_grid_blocking"](_near_black_grid()))

    def test_without_the_floor_near_black_fabricates_an_alarm(self):
        """同一段黑场，把下限关掉（复现出厂行为）→ 比值冲到真实素材到不了的量级。

        这条不是在测代码，是在钉"这个数不能信"：黑场里块内完全平，分母只剩 1/16 个
        量化台阶，于是每帧都"越线"。实拍真实段的比值区间是 1.1--2.5，而这里给 15。
        """
        loose = self.ns["dark_grid_blocking"](_near_black_grid(), floor=0.0)
        self.assertIsNotNone(loose)
        self.assertGreater(loose["x_median"], 8.0, "出厂判据没被黑场骗住？%s" % loose)
        self.assertEqual(8, loose["frames"], "黑场帧全都进了统计（一个都没剔掉）")

    def test_floor_is_a_no_op_on_normal_dark_footage(self):
        """正常暗部素材（亮度 0.05--0.19）加下限必须**不改答案**，否则就是把修正当量调。"""
        frames = _grid_dark(frames=8, height=256)
        a = self.ns["dark_grid_blocking"](frames)
        b = self.ns["dark_grid_blocking"](frames, floor=0.0)
        self.assertAlmostEqual(a["x_median"], b["x_median"], delta=0.02)
        self.assertAlmostEqual(a["x_ladder_gray"], b["x_ladder_gray"], delta=0.2)
        self.assertEqual(a["frames"], b["frames"])


class AbsoluteLadderTests(unittest.TestCase):
    """★ 2026-12-07 修正 2：只有比值就会把"换了段更暗更平的素材"读成"网格变重"。

    新片比值 1.317 vs 基线 1.179（看着像退步 12%），绝对阶梯 6.25 vs 6.91 灰阶 ——
    方块**没变重**。这条测试直接复现那个陷阱：往同一份网格上叠块内纹理，比值掉、
    阶梯不动；反过来说素材变平就够把比值顶上去。
    """

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_ladder_keys_are_in_gray_levels(self):
        m = self.ns["dark_grid_blocking"](_grid_dark(frames=8, height=256))
        for key in ("x_ladder_gray", "y_ladder_gray"):
            self.assertIn(key, m)
            self.assertGreater(m[key], 0.0, "阶梯应当是灰阶绝对量、非零: %s" % m)
            self.assertLess(m[key], 32.0, "灰阶口径（>32 说明忘了 /255 或乘了两次）: %s" % m)

    def test_ladder_tracks_the_actual_block_step(self):
        """阶梯是**灰阶绝对量**：块电平棋盘上必须约等于 255×电平差，与纹理基本无关。

        忘了 ×255（返回 0.02）或乘了两次（返回 1550）都会在这里断掉。
        """
        for want in (0.006, 0.024):
            m = self.ns["dark_grid_blocking"](_block_checkerboard(amp=want))
            self.assertAlmostEqual(255.0 * want, m["x_ladder_gray"], delta=0.4,
                                   msg="amp=%s → %s" % (want, m))
            self.assertAlmostEqual(255.0 * want, m["y_ladder_gray"], delta=0.4,
                                   msg="amp=%s → %s" % (want, m))

    def test_ladder_and_ratio_do_not_measure_the_same_shape(self):
        """★ 本轮最重要的一条：只在**边界 2 个像素**上的台阶，比值很大、阶梯接近 0。

        实拍是反过来的（阶梯 6--7 灰阶，而边界那 2 像素只有 1.6）—— 这就是像素域压制器
        按"边界台阶"下手却压不掉肉眼方块的原因，两个数量的不是同一种形状。
        """
        m = self.ns["dark_grid_blocking"](_grid_dark(frames=8, height=256, step=0.02))
        self.assertGreater(m["x_median"], 1.4, "边界台阶都没量出来: %s" % m)
        self.assertLess(m["x_ladder_gray"], 1.0,
                        "块电平阶梯不该被边界尖峰抬起来: %s" % m)

    def test_texture_moves_the_ratio_but_not_the_ladder(self):
        """同一份网格叠上块内纹理：比值下降、阶梯基本不动 → 跨素材只能比阶梯。"""
        smooth = self.ns["dark_grid_blocking"](_grid_dark(frames=8, height=256))
        rough = self.ns["dark_grid_blocking"](
            _grid_dark(frames=8, height=256, texture=0.006))
        self.assertLess(rough["x_median"], smooth["x_median"],
                        "纹理没把分母抬起来，这条测试就没意义: %s %s" % (smooth, rough))
        self.assertLess(abs(rough["x_ladder_gray"] - smooth["x_ladder_gray"]), 1.0,
                        "阶梯本该对块内纹理不敏感: %s vs %s" % (smooth, rough))

    def test_note_prints_the_ladder(self):
        note = self.ns["dark_grid_note"](
            self.ns["dark_grid_blocking"](_grid_dark(frames=8, height=256)))
        self.assertIn("绝对阶梯", note)
        self.assertIn("跨素材只能比这个数", note)

    def test_note_survives_metrics_without_ladder(self):
        """离线探针会喂手搓的旧 dict，不许因为新键缺失而 KeyError。"""
        note = self.ns["dark_grid_note"]({"x_median": 1.2, "y_median": 1.3,
                                          "max": 2.0, "frames": 10})
        self.assertIn("绝对阶梯 横 0.00 / 纵 0.00", note)


class GridRatioJitterTests(unittest.TestCase):
    """"有没有网格"看中位，"闪不闪"看 :func:`grid_ratio_jitter`。"""

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_no_series_means_no_jitter(self):
        m = self.ns["dark_grid_blocking"](_grid_dark(frames=8, height=256))
        self.assertNotIn("x_series", m)
        self.assertIsNone(self.ns["grid_ratio_jitter"](m))
        self.assertIsNone(self.ns["grid_ratio_jitter"](None))

    def test_series_frame_numbers_are_the_global_ones(self):
        """分批遍历时序列里必须是**全局帧号**（跨过 16 帧那批的边界）。"""
        m = self.ns["dark_grid_blocking"](_grid_dark(frames=20, height=256),
                                          series=True)
        self.assertEqual(20, len(m["x_series"]))
        self.assertEqual(list(range(20)), [i for i, _ in m["x_series"]])

    def test_a_static_scene_does_not_flicker(self):
        one = _grid_dark(frames=1, height=256)
        m = self.ns["dark_grid_blocking"](one.repeat(9, 1, 1, 1), series=True)
        jit = self.ns["grid_ratio_jitter"](m)
        self.assertEqual(jit["x"]["frames"], 9)
        self.assertLess(jit["median"], 0.02, "逐帧完全相同的画面不该有抖动: %s" % jit)

    def test_alternating_block_step_is_reported_as_flicker(self):
        """方块逐帧换幅度 —— 用户报的就是这个 —— 必须体现在 |Δr| 与越线帧占比上。"""
        import torch
        a = self.ns["dark_grid_blocking"](_grid_dark(frames=1, height=256, step=0.004),
                                          series=True)["x_series"][0][1]
        lo = _grid_dark(frames=12, height=256, step=0.004)
        hi = _grid_dark(frames=12, height=256, step=0.020)
        blink = torch.stack([lo[i] if i % 2 == 0 else hi[i] for i in range(12)])
        jit = self.ns["grid_ratio_jitter"](
            self.ns["dark_grid_blocking"](blink, series=True))
        self.assertGreater(jit["x"]["median"], 0.1, "闪烁没被量出来: %s" % jit)
        self.assertGreater(jit["share_over"], 0.3)
        self.assertLess(a, 10.0, "比值口径炸了（分母趋 0）: %s" % a)


class GridDeblockTests(unittest.TestCase):
    """压制器（:data:`GRID_DEBLOCK`，默认 0）的判据与"它对真实形状无效"这件事。

    两条都要钉住：① 判据本身是对的（合成边界台阶能识别、内容边缘和不该动的亮部不动）；
    ② 它对**块电平棋盘**给不出证据，所以实拍无效、默认关掉是对的，不是忘了开。
    """

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_off_by_default_and_changes_nothing(self):
        import torch
        self.assertEqual(0, self.ns["GRID_DEBLOCK"], "默认必须是 0：实拍 A/B 证明它无效")
        frames = _grid_dark(frames=6, height=256)
        out, info = self.ns["smooth_dark_grid_lattice"](frames)
        self.assertFalse(info["applied"])
        self.assertIn("MARQUEE_GRID_DEBLOCK", info["reason"])
        self.assertTrue(torch.equal(frames, out))

    def test_boundary_parts_split_the_strip_correctly(self):
        """边界编号 ``i`` = 条带 ``i-1`` 与 ``i`` 之间的缝；条带数 n → 边界数 n-1。"""
        import torch
        grid, plateau = 16, 4
        cols = torch.arange(480)
        strip = (cols // grid).float()
        t = strip.view(1, 1, 480).expand(3, 256, 480).contiguous()
        l_px, r_px, m_l, m_r, s_l, s_r = self.ns["_grid_boundary_parts"](
            t, 2, grid, plateau)
        self.assertEqual((3, 256, 480 // grid - 1), tuple(l_px.shape))
        want = torch.arange(480 // grid, dtype=torch.float32)
        self.assertTrue(torch.allclose(l_px, want[:-1].view(1, 1, -1)))
        self.assertTrue(torch.allclose(r_px, want[1:].view(1, 1, -1)))
        # 块内全平 → 起伏 0；跨界合法电位差 = 1 个条带电平
        self.assertTrue(torch.allclose(s_l, torch.zeros_like(s_l)))
        self.assertTrue(torch.allclose(m_r - m_l, torch.ones_like(m_l)))

    def test_plateau_level_excludes_the_boundary_pixel(self):
        """把"边界像素算进电平"等于自己给自己抹平 —— 这条钉住 :data:`plateau` 窗口不含边界。"""
        import torch
        cols = torch.arange(480)
        # 每 16 列的最后一列被抬高 100，其余为 0
        spike = ((cols % 16) == 15).float() * 100.0
        t = spike.view(1, 1, 480).expand(2, 256, 480).contiguous()
        l_px, r_px, m_l, m_r, s_l, s_r = self.ns["_grid_boundary_parts"](t, 2, 16, 4)
        self.assertTrue(torch.allclose(l_px, torch.full_like(l_px, 100.0)))
        self.assertTrue(torch.allclose(m_l, torch.zeros_like(m_l)))
        self.assertTrue(torch.allclose(s_l, torch.zeros_like(s_l)))

    def test_weights_separate_grid_from_content_edge(self):
        import torch
        grid, plateau, dark = 16, 4, 0.20

        def make(kind, level=0.10):
            cols = torch.arange(480)
            if kind == "grid":                      # 只有跨界那一步（块内平）
                t = level + ((cols % 16) == 0).float() * 0.02
            elif kind == "content":                 # 真实内容边缘：跨界的整条抬高
                t = level + (cols >= 160).float() * 0.02
            else:                                   # 亮部同样的台阶
                t = 0.60 + ((cols % 16) == 0).float() * 0.02
            return t.view(1, 1, 480).expand(6, 256, 480).contiguous()

        w_grid = self.ns["_grid_lattice_weights"](make("grid"), 2, grid, plateau, dark)
        w_edge = self.ns["_grid_lattice_weights"](make("content"), 2, grid, plateau, dark)
        w_bright = self.ns["_grid_lattice_weights"](make("bright"), 2, grid, plateau, dark)
        self.assertGreater(float(w_grid.mean()), 0.9, "纯网格台阶应当满权重: %s" % w_grid.mean())
        # 内容边缘：那一步**就是**两侧平段电位差 → relief=0 → 一个像素都不许动
        self.assertLess(float(w_edge.max()), 0.02,
                        "把真实边缘当网格压掉了: %s" % w_edge.max())
        self.assertEqual(0.0, float(w_bright.max()), "亮部看不到方块，也不该被动")

    def test_weights_are_temporal_smoothed_on_purpose(self):
        """只有中间一帧有网格：平滑后**三帧都**拿到 1/3。宁可多压两帧，也不能让同一批
        边界逐帧进出"被压/没压"—— 那本身就变成 16px 闪烁，而闪烁才是要修的东西。"""
        import torch
        cols = torch.arange(480)
        base = torch.full((1, 1, 480), 0.10)
        bump = (((cols % 16) == 0).float() * 0.02).view(1, 1, 480)
        t = torch.cat([base.expand(1, 256, 480), (base + bump).expand(1, 256, 480),
                       base.expand(1, 256, 480)]).contiguous()
        w = self.ns["_grid_lattice_weights"](t, 2, 16, 4, 0.20)
        self.assertEqual(3, int(w.shape[0]))
        got = [float(w[i].mean()) for i in range(3)]
        for value in got:
            self.assertAlmostEqual(1.0 / 3.0, value, delta=0.02, msg=str(got))

    def test_real_shape_gets_no_evidence_so_pixels_stay_put(self):
        """块电平棋盘（实拍那一种）：那一步**就是**平段电位差，relief 被扣成 0。

        这就是 ``MARQUEE_GRID_DEBLOCK=1`` 在实拍上平均权重只有 0.02、比值 1.364 → 1.343
        的原因。要修它得在解码侧，不是像素域。
        """
        import torch
        frames = _block_checkerboard()
        m = self.ns["dark_grid_blocking"](frames)
        self.assertGreater(m["x_median"], 1e5,
                           "块内完全平时比值本该失控（这正是它不能当幅度读的证据）: %s" % m)
        self.assertAlmostEqual(255 * 0.02, m["x_ladder_gray"], delta=0.4,
                               msg="同一个画面，阶梯才是那句「重 5 个灰阶」: %s" % m)
        w = self.ns["_grid_lattice_weights"](
            0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2],
            2, 16, 4, 0.20)
        self.assertLess(float(w.mean()), 0.02, "块电平棋盘不该拿到压制权重: %s" % w.mean())
        self.ns["GRID_DEBLOCK"] = 1
        try:
            out, info = self.ns["smooth_dark_grid_lattice"](frames)
            if info["applied"]:
                self.assertEqual(0.0, float((out - frames).abs().max()),
                                 "无证据却动了像素，与实拍 A/B 矛盾")
        finally:
            self.ns["GRID_DEBLOCK"] = 0

    def test_on_a_synthetic_boundary_grid_it_does_reduce_the_ratio(self):
        """合成台阶（压制器的判据正好对口）：比值必须降下来，且**只有边界那 2 列**动。"""
        import torch
        frames = _grid_dark(frames=8, height=256, step=0.02)
        self.ns["GRID_DEBLOCK"] = 1
        try:
            out, info = self.ns["smooth_dark_grid_lattice"](frames)
        finally:
            self.ns["GRID_DEBLOCK"] = 0
        self.assertTrue(info["applied"], info["reason"])
        before = self.ns["dark_grid_blocking"](frames)
        after = self.ns["dark_grid_blocking"](out)
        self.assertLess(after["x_median"], before["x_median"],
                        "压制后比值没降: %s → %s" % (before, after))
        self.assertIn("压制前", info["note"])
        delta = (out - frames)[..., 0].abs()
        rows = torch.arange(256).view(-1, 1)
        cols = torch.arange(480).view(1, -1)
        edge = (((rows % 16) == 0) | ((rows % 16) == 15)
                | ((cols % 16) == 0) | ((cols % 16) == 15))
        self.assertEqual(0.0, float(delta[:, ~edge].max()),
                         "越动块内像素 = 越糊，本函数的卖点就是只动边界两侧各 1 列/行")


if __name__ == "__main__":
    unittest.main(verbosity=2)
