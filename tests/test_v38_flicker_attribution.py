# -*- coding: utf-8 -*-
"""v38 回归：把「镜头内 |d2| 大」拆成**曝光在抖**和**画面在动**（2026-12-05）。

来历不是猜的，是成片逐帧看出来的：``tools/film_qc.py`` 先按"20 帧窗里亮度来回翻"粗筛，
在 PROJECT_NAME_FIX3 上报了 **25 个"镜头内闪"**。对着图一帧一帧看，最大的那两个都是
假的 —— #988~1015 是把镜头从男人摇到空床再摇到女人（均值 48.9→31.8→66.3 全是内容
变化），#1223~1248 是片尾淡出。换成块均值增益拟合之后：**12 处台阶全在淡出里、方向
全部相同、事件数 0**；把门槛从 0.08 一路放到 0.02（``gcorr`` 放到 0.85、``gcv`` 放到
0.15）事件数依然是 0，而**合成**的 ±8% 逐帧来回立刻出 24 台阶 / 1 事件（
``tools/gain_flicker_detail.py``）。也就是说：成片没有曝光频闪，而节点原来那句
"连续镜头内部帧间亮度来回摆"会把用户推向加步数换采样 —— 那个方向对摇镜完全无效。

所以 ``lighting_stability`` 加了归因（``_gain_fit`` / ``_is_gain_step`` + 三个新字段），
``lighting_stability_note`` 跟着说一句它是哪种。这里钉住七件事：

1. **只加不改**：既有阈值一个没动（``LIGHTING_FLICKER_D2`` / ``_SHARE`` / ``_CUT_*``），
   新字段只报告、不参与拒片，旧 metrics 字典喂进 note 也不许 KeyError。
2. 整幅纯色忽明忽暗 → 必须算**频闪**（事件数 ≥1）。这一条顺手钉住"纯色帧的相关系数
   没定义时按结构未变处理"这个决定 —— 取 0.0 会把最典型的频闪形状漏掉。
3. 同样大的亮度摆动，但每帧换的是**内容** → 必须算"画面在动"，且 note 要说"不是曝光频闪"。
4. ``_is_gain_step`` 三道门槛各自都要能单独把人挡住（幅度 / 块间一致 / 空间相关）。
5. 黑块（``p<=1``）不参与拟合、亮块太少就不给结论：黑场里一条亮线能伪造"整幅变亮"。
6. 归因不许碰像素（测量函数，不是修复函数）—— 中值/模糊/lerp 一律算假修。
7. 硬切仍然不算频闪（v27 那条老守卫不许被新代码破坏）；本模块不许因此引 numpy。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v38_flicker_attribution.py
"""
import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
COMFY_ROOT = ROOT.parents[1]
for _path in (str(ROOT), str(ROOT.parent), str(COMFY_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

DEFS = ("_percentile", "_gain_fit", "_is_gain_step", "_block_corr", "lighting_stability",
        "lighting_stability_note", "lighting_replay_note")
CONSTS = ("LIGHTING_WINDOW_SECONDS", "LIGHTING_DRIFT_LUMA", "LIGHTING_DRIFT_TINT",
          "LIGHTING_SHARP_SPREAD", "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
          "LIGHTING_CUT_DELTA", "LIGHTING_CUT_MEANABS", "LIGHTING_REPLAY_D2",
          "LIGHTING_REPLAY_RATIO", "LIGHTING_REPLAY_BODY_FLOOR",
          "LIGHTING_GAIN_MIN", "LIGHTING_GAIN_IQR_MAX", "LIGHTING_GAIN_CORR_MIN",
          "LIGHTING_GAIN_GRID", "FPS")


def _engine_namespace():
    """按 AST 抽引擎里这几个定义，不给整条 import 链打桩（与 v27 同一手法）。"""
    import math
    import torch
    from marquee_director.core.grid import FPS as grid_fps
    ns = {name: None for name in CONSTS}
    ns.update({"math": math, "torch": torch, "FPS": grid_fps})
    tree = ast.parse((SOURCE / "engine.py").read_text(encoding="utf-8"),
                     filename=str(SOURCE / "engine.py"))
    picked = [node for node in tree.body
              if (isinstance(node, ast.FunctionDef) and node.name in DEFS)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in ns for t in node.targets))]
    missing = set(DEFS) - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("engine.py 里抽不到：%s" % sorted(missing))
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), str(SOURCE / "engine.py"), "exec"), ns)
    return ns


def _clip(builder, count):
    import torch
    return torch.stack([builder(i) for i in range(count)])


class GainFitUnitTests(unittest.TestCase):
    """``_gain_fit`` 只吃块均值向量，先把三个量本身钉住。"""

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()
        # staticmethod：直接挂函数到类上会变成方法，self 会被当第一个位置参数传进去
        cls.fit = staticmethod(cls.ns["_gain_fit"])
        cls.is_gain = staticmethod(cls.ns["_is_gain_step"])

    def _grid(self, fn):
        return [float(fn(r, c)) for r in range(8) for c in range(8)]

    def test_pure_scaling_recovers_the_gain(self):
        base = self._grid(lambda r, c: 40 + 12 * r + c)
        fit = self.fit(base, [v * 1.1 for v in base])
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[0], 0.09531, places=4,
                               msg="log(1.1) 没拟合出来：%r" % (fit,))
        self.assertLess(fit[1], 1e-6, "整幅同比例缩放不该有块间离散：%r" % (fit,))
        self.assertAlmostEqual(fit[2], 1.0, places=6)
        self.assertTrue(self.is_gain(fit))

    def test_three_gates_each_block_on_their_own(self):
        base = self._grid(lambda r, c: 40 + 12 * r + c)
        self.assertFalse(self.is_gain(self.fit(base, [v * 1.01 for v in base])),
                         "1% 的增益不该算一次台阶")
        # 四分之三的块 +60%、四分之一 −50%：中位增益够大，但各块不同比例 → IQR 挡下
        ragged = [base[k] * (1.6 if k % 4 else 0.5) for k in range(64)]
        fit = self.fit(base, ragged)
        self.assertGreater(abs(fit[0]), self.ns["LIGHTING_GAIN_MIN"])
        self.assertGreater(fit[1], self.ns["LIGHTING_GAIN_IQR_MAX"])
        self.assertFalse(self.is_gain(fit), "块间不一致该被 IQR 挡住：%r" % (fit,))
        # 只挡**相关**这一道：IQR 是分位数统计，最多容忍四分之一的块乱来。这里 60 个块
        # 整整齐齐 +10%，剩下 4 个块把内容换了个方向 —— 幅度、一致性两道都过关，只有
        # "空间结构换没换"能认出这不是曝光在抖。
        odd = [50.0] * 60 + [100.0, 200.0, 400.0, 800.0]
        swapped = [55.0] * 60 + [800.0, 400.0, 200.0, 100.0]
        fit = self.fit(odd, swapped)
        self.assertIsNotNone(fit)
        self.assertGreater(abs(fit[0]), self.ns["LIGHTING_GAIN_MIN"], "%r" % (fit,))
        self.assertLess(fit[1], self.ns["LIGHTING_GAIN_IQR_MAX"], "%r" % (fit,))
        self.assertLess(fit[2], self.ns["LIGHTING_GAIN_CORR_MIN"],
                        "四个块换了内容，相关却没掉下来：%r" % (fit,))
        self.assertFalse(self.is_gain(fit))

    def test_dark_and_sparse_blocks_cannot_fake_a_gain(self):
        """黑块（``p<=1``）不进拟合，亮块不够就不给结论。

        64 块里只有一块亮、它从 100 涨到 200：若把暗块的比值也算进来，中位数会被拉到
        2.0，一句"整幅变亮"就凭空出现了。剔掉 ``p<=1`` 的块后只剩 1 个样本（门槛是
        ``max(8, 64//4)=16``）→ 直接给 None。
        """
        base = [1.0] * 63 + [100.0]
        up = [1.0] * 63 + [200.0]
        self.assertIsNone(self.fit(base, up),
                          "只剩 1 个可用块时不该给出「整幅变亮」的结论")
        # 反过来：亮块够数（32 个 > 1.0）时，剔掉暗块不影响整幅增益的拟合
        many = [2.0] * 32 + [60.0] * 32
        many_up = [2.4] * 32 + [72.0] * 32       # 整幅 +20%
        fit = self.fit(many, many_up)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[0], 0.18232, places=5, msg="log(1.2) 没拟合出来：%r" % (fit,))
        self.assertTrue(self.is_gain(fit), "剔掉暗块后整幅涨两成仍要认得出是增益：%r" % (fit,))

    def test_flat_frames_keep_their_flicker(self):
        """纯色帧的相关系数没有定义 —— 必须算"结构没换"，否则最典型的频闪被漏掉。"""
        fit = self.fit([70.0] * 64, [84.0] * 64)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit[2], 1.0, places=9, msg="退化相关被当成 0 了：%r" % (fit,))
        self.assertTrue(self.is_gain(fit), "整幅纯色 +20% 必须算一次增益台阶")


class AttributionInsideMetrics(unittest.TestCase):
    """整条 ``lighting_stability`` 在两种"看起来一样抖"的素材上给出**不同**归因。"""

    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.ns = _engine_namespace()

    def _flat(self, value, size=32):
        return self.torch.full((size, size, 3), float(value))

    def test_exposure_flicker_is_attributed_to_gain(self):
        def build(i):
            return self._flat(0.35 + (0.25 if i % 2 else 0.0))
        m = self.ns["lighting_stability"](_clip(build, 96), fps=24)
        self.assertEqual(m["hard_cuts"], [], "交替闪烁被判成硬切了")
        self.assertGreaterEqual(m["flicker_share_ge_limit"],
                                self.ns["LIGHTING_FLICKER_SHARE"])
        self.assertEqual(m["flicker_motion_steps"], 0,
                         "纯色整幅摆动不该出现「运镜」归因：%r" % m)
        self.assertGreater(m["flicker_gain_steps"], 40, "%r" % m)
        self.assertGreaterEqual(m["flicker_gain_events"], 1,
                                "整幅忽明忽暗必须算成频闪事件：%r" % m)
        note = self.ns["lighting_stability_note"](m) or ""
        self.assertIn("这才是频闪", note)

    def test_content_switch_is_attributed_to_motion(self):
        """亮度摆得一样大，但每帧换的是**内容**：归因到运镜，不许劝人加步数。"""
        def build(i):
            frame = self.torch.full((32, 32, 3), 0.10)
            if i % 2:
                frame[:, :8] = 0.95             # 机位 A：左边一条亮
            else:
                frame[:, 8:] = 0.95             # 机位 B：右边一大片亮（整帧均值跟着跳）
            return frame
        m = self.ns["lighting_stability"](_clip(build, 96), fps=24)
        self.assertGreaterEqual(m["flicker_share_ge_limit"],
                                self.ns["LIGHTING_FLICKER_SHARE"],
                                "fixture 没做出足够大的摆动，测不出归因：%r" % m)
        self.assertEqual(m["flicker_gain_steps"], 0,
                         "换内容被算成整幅增益了：%r" % m)
        self.assertEqual(m["flicker_gain_events"], 0)
        self.assertGreater(m["flicker_motion_steps"], 40)
        note = self.ns["lighting_stability_note"](m) or ""
        self.assertIn("不是曝光频闪", note)
        self.assertIn("来回摆", note, "摆动本身仍然要报，只是把归因说清楚")

    def test_static_clip_gets_zero_everywhere(self):
        m = self.ns["lighting_stability"](_clip(lambda i: self._flat(0.5), 48), fps=24)
        for key in ("flicker_gain_steps", "flicker_motion_steps", "flicker_gain_events"):
            self.assertEqual(m[key], 0, "%s 在静止画面上不是 0：%r" % (key, m))
        self.assertIsNone(self.ns["lighting_stability_note"](m))

    def test_hard_cut_still_not_flicker(self):
        def build(i):
            return self._flat(0.2 if i < 60 else 0.6)
        m = self.ns["lighting_stability"](_clip(build, 120), fps=24)
        self.assertEqual(m["hard_cuts"], [60])
        self.assertLess(m["flicker_abs_d2_mean"], 0.1)
        self.assertEqual(m["flicker_gain_events"], 0)
        self.assertNotIn("来回摆", self.ns["lighting_stability_note"](m) or "")


class BackwardCompatibility(unittest.TestCase):
    """新字段只加不改：老调用方、老 metrics 字典、老阈值都得原样活着。"""

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_existing_thresholds_are_untouched(self):
        """改这些数等于换一批"报/不报"的分布，要重新取证，不许顺手调。"""
        self.assertEqual((self.ns["LIGHTING_FLICKER_D2"],
                          self.ns["LIGHTING_FLICKER_SHARE"],
                          self.ns["LIGHTING_CUT_DELTA"],
                          self.ns["LIGHTING_CUT_MEANABS"]), (1.0, 0.3, 12.0, 4.0))
        self.assertEqual((self.ns["LIGHTING_GAIN_MIN"], self.ns["LIGHTING_GAIN_IQR_MAX"],
                          self.ns["LIGHTING_GAIN_CORR_MIN"], self.ns["LIGHTING_GAIN_GRID"]),
                         (0.05, 0.06, 0.85, 8))

    def test_note_survives_a_metrics_dict_without_the_new_keys(self):
        """外部（或旧日志回放）手搓的 metrics 不能因为少了三个键就炸。"""
        old = {"luma_drift": 0.0, "luma_drift_shot": (0, 10), "tint_drift": 0.0,
               "tint_drift_shot": (0, 10), "tint_range": [1.0, 1.1],
               "sharpness_spread": 1.0, "sharpness_p05": 1.0, "sharpness_p95": 1.0,
               "sharpness_shot": (0, 10), "shots": 1, "hard_cuts": [],
               "flicker_abs_d2_mean": 2.5, "flicker_abs_d2_p95": 6.0,
               "flicker_share_ge_limit": 0.5}
        note = self.ns["lighting_stability_note"](old)
        self.assertIsNotNone(note, "旧字典喂进去应当照旧出告警")
        self.assertIn("来回摆", note)
        self.assertNotIn("整幅", note)

    def test_attribution_is_a_measurement_not_a_repair(self):
        """归因只测量。真去"修"频闪（滤波、lerp、拷贝邻帧）就是把证据抹掉。"""
        import torch
        imgs = _clip(lambda i: torch.full((24, 24, 3), 0.35 + (0.2 if i % 2 else 0.0)), 64)
        before = imgs.clone()
        self.ns["lighting_stability"](imgs, fps=24)
        self.assertTrue(torch.equal(before, imgs), "指标函数不许动像素")
        src = (SOURCE / "engine.py").read_text(encoding="utf-8")
        body = src[src.index("def lighting_stability("):src.index("def lighting_replay_note(")]
        for banned in ("median", "blur", "lerp", "copy_", "torch.where", "interpolate"):
            self.assertNotIn(banned, body,
                             "lighting_stability 里出现了修复性的写法：%s" % banned)
        self.assertNotIn("import numpy", src,
                         "engine.py 引了 numpy，全包的 AST 离线抽取会失效")


if __name__ == "__main__":
    unittest.main(verbosity=2)
