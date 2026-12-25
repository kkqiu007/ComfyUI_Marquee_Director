# -*- coding: utf-8 -*-
"""v48 回归：交接掩码曲线的**形状**（2026-12-11 的 release 改版）。

来历：第二段起「画面不稳定」的真身，逐帧量下来是回放窗没有真的重演锚点 —— 旧曲线
把窗头 8 个 token 写成 mask=1.0，而采样器是 ``out = out*m + latent_image*(1-m)``，
m=1 等于锚点一点都没混进去。改成 release（远端钉死、贴着接缝放开）后，同种子 A/B
实测窗内对锚点的 |Δ亮度| 均值 0.0190 → 0.0003，窗内逐帧 NCC 最低 0.9759 → 0.9981
（对照段 seg_01 lum 0.2489 vs 0.2493，说明差值来自代码而不是随机性）。

这条曲线以前**没有任何测试钉过**：整套离线回归 79 个文件里只有 v21 的桩把它当常量
读了一遍。也就是说 12-11 这次改版如果写反了方向，测试会全绿。这里补上，钉八件事：

1. 端点就是 ``SEAM_MIN_MASK`` 与 ``REPLAY_EXIT_MASK``，长度等于 token 数。
2. 沿窗单调不降（朝接缝越放越开），任意窗长都成立。
3. 贴着接缝的一端永远 ``< 1.0`` —— 这条是「不许在窗尾重新开一个控制权跳变」的锁。
4. ``profile="legacy"`` 必须逐值复现旧曲线（逃生舱口要真的等于旧行为）。
5. 单 token 窗走 exit 分支，不抛。
6. 用户把远端钉合度调到比 exit 还高时，曲线仍然单调且不越界。
7. ``clamp_seam_min_mask`` 的兜底：垃圾值、越界值、None 都得回到默认或边界。
8. 窗长 <= 0 返回空元组，不抛。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v48_handoff_curve.py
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

DEFS = ("prefix_token_weights", "clamp_seam_min_mask",
        # 2026-12-21：接缝端释放量成了控件，prefix_token_weights 会去夹它 ——
        # 这个测试按 AST 抽定义，漏掉它就是 NameError（不是断言失败）。
        "clamp_seam_release_mask")
CONSTS = ("SEAM_TAPER_TOKENS", "SEAM_MIN_MASK", "SEAM_MIN_FLOOR", "SEAM_MIN_CEIL",
          "HANDOFF_PROFILE", "REPLAY_EXIT_MASK", "DRIFT_RAMP",
          "SEAM_RELEASE_FLOOR", "SEAM_RELEASE_CEIL")


def _engine_namespace():
    """按 AST 抽引擎定义，不给整条 import 链打桩（与 v27 / v38 / v47 同一手法）。"""
    import math
    ns = {name: None for name in CONSTS}
    ns["math"] = math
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


class HandoffCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()
        cls.floor = cls.ns["SEAM_MIN_MASK"]
        cls.exit_ = cls.ns["REPLAY_EXIT_MASK"]

    # 别把函数直接挂成类属性 —— 那样 self.curve(12) 会把 self 当第一个实参传进去。
    def curve(self, *args, **kwargs):
        return self.ns["prefix_token_weights"](*args, **kwargs)

    def clamp(self, *args, **kwargs):
        return self.ns["clamp_seam_min_mask"](*args, **kwargs)

    def test_1_endpoints_and_length(self):
        w = self.curve(12)
        self.assertEqual(len(w), 12)
        self.assertAlmostEqual(w[0], self.floor, places=6)
        self.assertAlmostEqual(w[-1], self.exit_, places=6)

    def test_2_monotone_toward_seam(self):
        for n in range(1, 25):
            w = self.curve(n)
            self.assertTrue(all(b >= a - 1e-9 for a, b in zip(w, w[1:])),
                            "n=%d 非单调：%s" % (n, ["%.3f" % x for x in w]))

    def test_3_exit_never_reopens_full_control(self):
        """窗尾必须留一点锚：这是 release 改版要钉住的核心不变量。"""
        for seam in (0.0, 0.10, 0.30, 0.55, 0.80, 0.95):
            w = self.curve(12, seam_min=seam)
            self.assertLess(w[-1], 1.0, "seam_min=%.2f 时窗尾又变成全重绘" % seam)
            self.assertLessEqual(max(w), self.ns["SEAM_MIN_CEIL"])

    def test_4_legacy_profile_reproduces_old_curve(self):
        w = self.curve(12, seam_min=0.10, profile="legacy")
        self.assertEqual(len(w), 12)
        self.assertTrue(all(abs(x - 1.0) < 1e-9 for x in w[:8]),
                        "旧曲线前 8 个 token 就该是 1.0：%s" % ["%.3f" % x for x in w])
        self.assertEqual(["%.3f" % x for x in w[8:]],
                         ["0.775", "0.550", "0.325", "0.100"])

    def test_5_single_token_window_releases_at_exit(self):
        w = self.curve(1)
        self.assertEqual(len(w), 1)
        self.assertAlmostEqual(w[0], min(self.ns["SEAM_MIN_CEIL"], self.exit_), places=6)

    def test_6_deep_hold_above_exit_stays_monotone(self):
        """用户把远端钉合度调得比出口还高：不许出现倒挂，也不许越到 1.0 以上。"""
        w = self.curve(12, seam_min=0.90)
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(w, w[1:])))
        self.assertGreaterEqual(w[0], 0.90 - 1e-9)
        self.assertLess(w[-1], 1.0)

    def test_7_clamp_falls_back_to_default_or_bounds(self):
        self.assertAlmostEqual(self.clamp("0.20"), 0.20, places=6)
        self.assertAlmostEqual(self.clamp(None), self.floor, places=6)
        self.assertAlmostEqual(self.clamp("abc"), self.floor, places=6)
        self.assertAlmostEqual(self.clamp(float("nan")), self.floor, places=6)
        self.assertAlmostEqual(self.clamp(5.0), self.ns["SEAM_MIN_CEIL"], places=6)
        self.assertAlmostEqual(self.clamp(-3.0), self.ns["SEAM_MIN_FLOOR"], places=6)

    def test_8_empty_window_is_empty_tuple(self):
        for n in (0, -4):
            self.assertEqual(self.curve(n), ())


class ProfileConstantTests(unittest.TestCase):
    """模块级默认值：改这些数字等于改渲染口径，会进缓存键，必须是有意识的动作。"""

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def test_default_profile_is_release(self):
        self.assertEqual(str(self.ns["HANDOFF_PROFILE"]).strip().lower(), "release")

    def test_drift_ramp_is_on(self):
        self.assertTrue(self.ns["DRIFT_RAMP"])

    def test_exit_sits_between_floor_and_ceil(self):
        self.assertGreater(self.ns["REPLAY_EXIT_MASK"], self.ns["SEAM_MIN_MASK"])
        self.assertLess(self.ns["REPLAY_EXIT_MASK"], self.ns["SEAM_MIN_CEIL"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
