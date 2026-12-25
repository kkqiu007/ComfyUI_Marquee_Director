# -*- coding: utf-8 -*-
"""TeaCache「真实去噪预算」可见化回归（v0.1，第 31 轮自查）。

★ 修掉的故障：用户判的 ``seg_01.mp4``「像蒙着一层玻璃、不够清透」，而日志里
  那行只写「res_multistep + 10 步 · TeaCache 0.15」。**10 步是 sigma 调度表的
  长度，不是去噪预算** —— 同一趟的实测是「真实 5 步 + 复用 5 步」（现场日志
  2026-12-06 16:43:08，line 421）。高频与质感是后半段步数收敛出来的，跳掉的
  不会被编码器补回来（本机 crf 10→6 亮度高频保留率只从 0.685 抬到 0.737）。
  事前没有任何一行日志说"这 10 步最多只剩 2 步真跑"。

钉住三件事：
1. ``reuse_bound`` 给的是**上界**（窗口 = ``[start_step, effective_end)``），
   与 ``guards_for`` 同一张表，不许各自算一份；
2. ``reuse_warning`` 用**实测计数**判决（真跑 ≤ 一半才响），13 步 @0.10 实跑
   真实 4/复用 9、20 步 @0.10 实跑真实 9/复用 11 —— 阈值同名不同命，只有
   计数能分辨；
3. 事前那条 ⚠ 只在 TeaCache **真启用**时出现：默认 0 = 关的老工作流一个字都不
   该多，写坏的阈值也不算开。

跑法（不需要 ComfyUI / 模型）::

    python tests/test_v45_teacache_budget.py
"""

import ast
import importlib.util
import os
import sys
import types
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# 低噪补步那条用例要跑真节点函数，``sigma_refine`` 顶层 import ``comfy_api``，
# 所以 ComfyUI 根目录也得在路径上（与 tests/run_all.py 注入的 PYTHONPATH 同口径）。
sys.path.insert(0, os.path.dirname(os.path.dirname(ROOT)))

_spec = importlib.util.spec_from_file_location(
    "tc_budget", os.path.join(ROOT, "marquee_director", "teacache.py"))
tc = importlib.util.module_from_spec(_spec)
sys.modules["tc_budget"] = tc
_spec.loader.exec_module(tc)


def _load_sampler_note():
    """从 engine.py 抽 ``_sampler_risk_note``（连带 ``_sampler_label``）离线执行。

    engine.py 顶层 import 依赖 ComfyUI，这里只把被测的两个 def 搬出来，
    ``teacache_mod`` 注入**真模块** —— 桩会把这条 ⚠ 替成"永不触发"，
    那正是本用例要验的东西本身。

    返回整个命名空间：``_sampler_label`` 的读数也要被测（低噪补步那条）。
    """
    path = os.path.join(ROOT, "marquee_director", "engine.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    wanted = ["_sampler_label", "_sampler_risk_note"]
    missing = [n for n in wanted if n not in defs]
    if missing:
        raise AssertionError("engine.py 缺少定义: %s" % missing)
    ns = {"teacache_mod": tc}
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=[defs[n] for n in wanted], type_ignores=[])),
        path, "exec"), ns)
    return ns


class ReuseBoundTests(unittest.TestCase):
    def test_disabled_or_broken_threshold_has_no_bound(self):
        """关（0 / 负 / 超上限 / 写坏 / 缺键）一律给 None —— 不许凭空冒警告。"""
        for bad in (0, 0.0, -1.0, tc.TEACACHE_MAX_THRESH + 0.01, None, "", "abc"):
            self.assertIsNone(tc.reuse_bound(20, bad), repr(bad))

    def test_short_chain_has_no_bound(self):
        """<6 步本来就不启用 TeaCache，也就没有"跳步"可言。"""
        self.assertIsNone(tc.reuse_bound(5, 0.15))
        self.assertIsNone(tc.reuse_bound(0, 0.15))
        self.assertIsNone(tc.reuse_bound(None, 0.15))

    def test_bound_matches_guard_window(self):
        """(最少真跑, 最多复用) 必须等于 guards_for 那扇窗，两处不许各算一份。"""
        for steps in (6, 8, 11, 12, 20, 30):
            start, end = tc.guards_for(steps)
            eff_end = end if end >= 0 else steps + end
            window = eff_end - start
            real_min, reuse_max = tc.reuse_bound(steps, 0.15)
            self.assertEqual(reuse_max, window, "steps=%d 窗口错位" % steps)
            self.assertEqual(real_min + reuse_max, steps,
                             "steps=%d 两个数加起来不是总步数" % steps)

    def test_measured_chains(self):
        """现场两条链的极限值（10 步 @0.15 与 20 步 @0.10 都在这张表上）。"""
        self.assertEqual(tc.reuse_bound(10, 0.15), (2, 8))
        self.assertEqual(tc.reuse_bound(20, 0.10), (4, 16))
        # 上界比当天的实测（真实 5 / 真实 9）更悲观 —— 这是应该的：到底跳几步
        # 取决于相邻步 rel-L1，事前只能说"最多"。
        self.assertLess(tc.reuse_bound(10, 0.15)[0], 5)
        self.assertLess(tc.reuse_bound(20, 0.10)[0], 9)


class ReuseWarningTests(unittest.TestCase):
    def _state(self, real, reuse):
        st = tc.TeaCacheState()
        st.real_count = real
        st.reuse_count = reuse
        st.step_idx = real + reuse
        return st

    def test_quiet_when_not_enabled_or_tiny(self):
        self.assertEqual(tc.reuse_warning(None), "")
        self.assertEqual(tc.reuse_warning(tc.TeaCacheState()), "")
        self.assertEqual(tc.reuse_warning(self._state(4, 1)), "")   # 4/5 = 没到一半
        self.assertEqual(tc.reuse_warning(self._state(0, 20)), "")  # 一步没真跑 = 没挂上

    def test_fires_on_the_day_measured_counts(self):
        """当天日志里那几趟"真跑不到一半"的都必须响。

        (真实, 复用) 取自现场：10 步 @0.15 两趟 5/5、4/6，13 步 @0.10 是 4/9，
        20 步 @0.10 是 9/11，7 步 @0.15 是 2/5。
        """
        for real, reuse in ((5, 5), (4, 6), (4, 9), (9, 11), (2, 5)):
            note = tc.reuse_warning(self._state(real, reuse))
            self.assertNotEqual(note, "", "真实 %d/复用 %d 没报警" % (real, reuse))
            self.assertIn("实际只真跑了 %d 步" % real, note)
            self.assertIn("不够清透", note)

    def test_exact_half_fires_more_than_half_quiet(self):
        self.assertNotEqual(tc.reuse_warning(self._state(10, 10)), "")   # 恰好一半
        self.assertEqual(tc.reuse_warning(self._state(11, 9)), "")       # 超过一半


class PreflightNoteTests(unittest.TestCase):
    def setUp(self):
        self.ns = _load_sampler_note()
        self.note = self.ns["_sampler_risk_note"]
        self.label = self.ns["_sampler_label"]

    def test_default_off_chains_stay_silent(self):
        """"没这个控件的老工作流"必须一个字都不多（settings 缺键 / 0 / 写坏）。"""
        for thresh in (None, 0, 0.0, "abc", -1):
            settings = {"sampler": None, "sigmas": torch.linspace(14.6, 0.0, 21),
                        "teacache_thresh": thresh}
            self.assertEqual(self.note(settings), "", repr(thresh))

    def test_enabled_chain_states_the_worst_case(self):
        """10 步 + 0.15：⚠ 必须同时给出调度步数、最多复用、最少真跑。"""
        settings = {"sampler": None, "sigmas": torch.linspace(14.6, 0.0, 11),
                    "teacache_thresh": 0.15}
        text = self.note(settings)
        self.assertIn("10 步", text)
        self.assertIn("最多跳掉 8 步", text)
        self.assertIn("真实去噪最少只剩 2 步", text)
        self.assertIn("0.05", text)          # 给得出手：交付段该压到哪儿
        self.assertIn("TeaCache 0.15", text)  # 复用一采标签，用户能对上控件

    def test_conservative_threshold_is_silent_before_the_run(self):
        """事前警告只在**有实测支撑的那一档**开口（窗口上界对所有阈值都一样，
        拿它当警告 = 每个开着 TeaCache 的会话每段都挨同一句话，三天后就是噪音）。
        小阈值的真账仍由事后 ``reuse_warning`` 按实测步数说。"""
        for thresh in (0.01, 0.03, tc.TEACACHE_NOTE_THRESH - 0.001):
            text = self.note({"sampler": None,
                              "sigmas": torch.linspace(14.6, 0.0, 21),
                              "teacache_thresh": thresh})
            self.assertEqual(text, "", "%r 不该事前警告" % thresh)
        # 到线就响
        self.assertNotEqual(self.note({"sampler": None,
                                       "sigmas": torch.linspace(14.6, 0.0, 21),
                                       "teacache_thresh":
                                       tc.TEACACHE_NOTE_THRESH}), "")

    def test_broken_sigmas_do_not_raise(self):
        """调度表拿不到（None / 字符串）时不许炸，也不许编个步数出来。"""
        for sigmas in (None, "not-a-schedule"):
            text = self.note({"sampler": None, "sigmas": sigmas,
                              "teacache_thresh": 0.15})
            self.assertEqual(text, "", repr(sigmas))

    def test_euler_risk_note_keeps_priority(self):
        """euler + 8 步那条 NaN 实测警告排在前面，不被新分支盖掉。"""
        def sample_euler(*args, **kwargs):
            return None

        settings = {"sampler": types.SimpleNamespace(sampler_function=sample_euler),
                    "sigmas": torch.linspace(14.6, 0.0, 9),
                    "teacache_thresh": 0.2}
        self.assertIn("TurboFusion", self.note(settings))

    def test_euler_guard_survives_low_noise_supplement(self):
        """★ 低噪补步不许把「euler + 8 步」这条**实测**判据数没了。

        补 2 步把表长从 9 抬到 11；按表长数步数就成了"euler + 10 步"—— 那条
        TurboFusion w6a8 整段 NaN 的警告静默消失，而风险一模一样（补的是低噪尾段）。
        判据按张量上挂的**标称**步数命中，读数里同时把实跑步数写清楚。
        """
        from marquee_director import sigma_refine

        def sample_euler(*args, **kwargs):
            return None

        base = torch.linspace(14.6, 0.0, 9)          # 标称 8 步
        sig = sigma_refine.refine_sigmas(base, extra_steps=2, start_at_sigma=7.6)
        self.assertEqual(len(sig), 11)               # 实跑 10 步
        self.assertEqual(int(sig.h3_sigma_nominal_steps), 8)
        self.assertEqual(int(sig.h3_sigma_extra_steps), 2)
        settings = {"sampler": types.SimpleNamespace(sampler_function=sample_euler),
                    "sigmas": sig, "teacache_thresh": 0.0}
        self.assertIn("TurboFusion", self.note(settings),
                      "补步后 euler+8 的 NaN 警告被表长数没了")
        text = self.label(settings)
        self.assertIn("标称 8 步 + 低噪补 2 点", text)
        self.assertIn("10 步", text)

    def test_label_without_provenance_is_unchanged(self):
        """不接补步节点 = 读数一个字都不多（既有会话与既有测试口径）。"""
        settings = {"sampler": None, "sigmas": torch.linspace(14.6, 0.0, 21),
                    "teacache_thresh": 0.15}
        text = self.label(settings)
        self.assertNotIn("标称", text)
        self.assertIn("20 步", text)
        # 标称丢失（张量过了一道 .to()）→ 退回按表长数，等于补步前的行为
        sig = torch.linspace(14.6, 0.0, 11)
        self.assertNotIn("标称", self.note({"sampler": None, "sigmas": sig,
                                           "teacache_thresh": 0.15}) or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
