# -*- coding: utf-8 -*-
"""TeaCache 步数口径回归（v0.1）。

★ 修掉的故障：``_steps_of`` 返回 ``len(sigmas)``，但 ComfyUI 的真实
  forward 次数是 ``len(sigmas) - 1``（相邻两项之间才算一步）。off-by-one
  让"末 N 步必须真跑"的守卫整体后移一步 —— 末 2 步只护住 1 步，
  倒数第二步被错误复用；分档边界也错位（真 5 步被启用、真 11 步用了
  更激进的档位）。

跑法（不需要 ComfyUI / 模型）::

    python tests/test_v03_teacache_steps.py
"""

import importlib.util
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_spec = importlib.util.spec_from_file_location(
    "tc_under_test", os.path.join(ROOT, "marquee_director", "teacache.py"))
tc = importlib.util.module_from_spec(_spec)
sys.modules["tc_under_test"] = tc
_spec.loader.exec_module(tc)


def _sigmas(length):
    return torch.linspace(14.6, 0.0, length)


class TeaCacheStepsTests(unittest.TestCase):
    # ------------------------------------------------------ 步数口径
    def test_steps_of_matches_comfyui_iterations(self):
        """sigmas 长度 N -> 真实 forward 次数 N-1。"""
        for length in (2, 6, 9, 13, 21):
            self.assertEqual(tc._steps_of(_sigmas(length)), length - 1)

    def test_steps_of_accepts_plain_sequences(self):
        self.assertEqual(tc._steps_of([1.0, 0.8, 0.6, 0.4, 0.0]), 4)
        self.assertEqual(tc._steps_of((1.0, 0.0)), 1)

    def test_steps_of_rejects_bad_input(self):
        for value in (None, [], 42, "not-a-schedule"):
            self.assertEqual(tc._steps_of(value), 0)

    # ------------------------------------------------------ 分档边界
    def test_guard_tiers_use_real_step_count(self):
        """真 5 步不启用；真 6..11 用 (1,-1)；真 12+ 用 (2,-2)。"""
        self.assertIsNone(tc.guards_for(5))
        self.assertEqual(tc.guards_for(6), (1, -1))
        self.assertEqual(tc.guards_for(11), (1, -1))
        self.assertEqual(tc.guards_for(12), tc.guards_for(20))

    def test_guards_for_actual_sigmas(self):
        """从真 sigmas 推出的档位，必须与按真实步数算的一致。"""
        for real_steps in (5, 6, 11, 12, 20):
            got = tc.guards_for(tc._steps_of(_sigmas(real_steps + 1)))
            want = tc.guards_for(real_steps)
            self.assertEqual(got, want,
                             "真 %d 步时档位错位：%s != %s"
                             % (real_steps, got, want))

    # ------------------------------------------------------ 守卫有效性
    def _forward_steps(self, sigmas_len, thresh=0.5):
        """按 ComfyUI 的迭代次数跑 wrapper，返回真实 forward 的 step 索引。"""
        sigmas = _sigmas(sigmas_len)
        steps = tc._steps_of(sigmas)
        guards = tc.guards_for(steps)
        if guards is None:
            return None, steps
        start, end = guards
        state = tc.TeaCacheState()
        wrapper = tc.make_wrapper(state=state, thresh=thresh,
                                  start_step=start, end_step=end,
                                  total_steps=steps)
        args = {"input": torch.zeros(1, 4, 2, 2, 2),
                "timestep": torch.tensor(1000.0), "c": {}}

        def fake_apply(xx, tt, **kw):
            return torch.full((1, 4, 2, 2, 2), float(state.step_idx))

        real = []
        for i in range(len(sigmas) - 1):       # ComfyUI 的真实循环
            before = state.real_count
            wrapper(fake_apply, dict(args))
            if state.real_count > before:
                real.append(i)
        return real, steps

    def test_last_two_steps_are_never_cached(self):
        """★ 核心回归：末 2 步必须真跑。

        修复前：sigmas 长 21（真实 20 步）时，应真跑 [18,19]，
        实际只跑了 [0,1,19] —— 倒数第二步被错误复用。
        """
        for sigmas_len in (9, 13, 21):
            real, steps = self._forward_steps(sigmas_len)
            self.assertIsNotNone(real)
            guards = tc.guards_for(steps)
            end = guards[1]
            protected = ([steps + end] if end < 0 else [end])
            for step in protected:
                self.assertIn(step, real,
                              "sigmas 长 %d：末步 %d 被 TeaCache 错误复用"
                              % (sigmas_len, step))

    def test_short_chain_does_not_enable_teacache(self):
        """真 5 步不该启用（修复前会误启用）。"""
        real, steps = self._forward_steps(6)
        self.assertIsNone(real)
        self.assertEqual(steps, 5)

    def test_sampler_label_names_the_teacache_state(self):
        """★ 第 8 轮：「一采配置」那行必须把 TeaCache 的开/关写出来。

        现场那条 2:39:30 的链里采样占绝对大头，而 ``teacache_thresh`` 一直是 0 =
        关 —— 本包自带、零安装、上游实测约 3 倍的一刀就这么放着，日志里一个字没有。
        关 / 开 / 写坏三种都要有一种样子，且写坏不许当成开。
        """
        import ast
        import io

        path = os.path.join(ROOT, "marquee_director", "engine.py")
        tree = ast.parse(io.open(path, encoding="utf-8").read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_sampler_label")
        ns = {}
        exec(compile(ast.fix_missing_locations(
            ast.Module(body=[fn], type_ignores=[])), path, "exec"), ns)
        label = ns["_sampler_label"]
        base = {"sampler": None, "sigmas": [1.0] * 11}
        self.assertTrue(label(base).endswith("TeaCache 关"), label(base))
        self.assertIn("TeaCache 0.15", label(dict(base, teacache_thresh=0.15)))
        self.assertIn("TeaCache 关", label(dict(base, teacache_thresh="abc")))
        self.assertIn("TeaCache 关", label(dict(base, teacache_thresh=None)))
        self.assertIn("TeaCache 关", label({}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
