# -*- coding: utf-8 -*-
"""v52 回归：**段内去噪墙钟**（2026-12-11，把"这一段还要多久"从事后提前到事中）。

来历是这台机器这三天的日志。一采的 20 步里，除了 ``BlockSparseAttention`` 那 6 行，
渲染期间没有任何逐帧输出（进度条的 tqdm 不进 ``comfyui_perf.log``，实测 grep 不到
一条 ``/20 [``），于是每段到底是几步、每步多久，只有等 ``本段实测`` 那一行——
而 345 帧那一档一段就要跑两三个小时：

    192 帧 / 44709 token : 每步 47-71 秒     → 17.3 分钟（实测，日志 12:08:46）
    294 帧 / 54551 token : 每步 46-66 秒     → 20.5 分钟（实测，日志 11:51:24）
    345 帧 / 68285 token : 每步 44 → 687 → 477 秒（12-11 12:09 起）
                            12-10 夜 44 → 97 → 130；12-11 09 点单步 1578 秒

token 只多 1.25 倍，单步贵 10 倍，而且**逐步变贵**。2026-12-05 本包已经把结论写在
nodes.py 的注释里（"345 帧 14.29 秒/帧 … 那不是算力曲线，是权重在物理内存与页面
文件之间来回搬"），可那是**事后**的账——于是历史每次都长成"看不出为什么不动了 →
手工停掉 → 整条重来"。这里补的就是事中那半。

钉住六件事：

1. **只测量**：wrapper 除取时间、记数、转调之外什么都不做；模型返回值原样穿透，
   TeaCache 已有的 wrapper 仍然每步被调到一次（两者抢同一个
   ``model_options["model_function_wrapper"]`` 槽位，必须链起来而不是覆盖）。
2. 判据与 nodes.py「本段实测」同一个数（``STEP_SLOW_MULT``），且 nodes.py 里那处
   字面 2.5 已经改走常量——同一判据两份真相是本包栽过四次的坑（v27/v35/v47/v51）。
3. 计时坏掉（假时钟抛异常）不许牵连采样：照样返回模型的东西。
4. ``MARQUEE_STEP_CLOCK=0`` 时**不 clone**、不挂 wrapper —— 关掉等于模块不存在。
5. 绝对下限挡住抖动：2 秒涨到 6 秒是 3 倍，但不是要打扰用户的事。
6. 慢判据一次渲染只 ⚠ 一次；``note`` 永远出声并报数（包括只剩一步的短链）。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v52_step_clock.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import stepclock as S   # noqa: E402  纯 stdlib + 延迟借 teacache


class FakePatcher(object):
    """只装 stepclock 用到的那三样：clone / model_options / set_model_unet_function_wrapper。"""

    def __init__(self, inner=None):
        self.model_options = {}
        if inner is not None:
            self.model_options["model_function_wrapper"] = inner
        self.clones = 0
        self.installed = 0
        self.forbidden_clone = False

    def clone(self):
        self.clones += 1
        if self.forbidden_clone:
            raise AssertionError("关掉旋钮的路径上不许 clone")
        return self

    def set_model_unet_function_wrapper(self, fn):
        self.installed += 1
        self.model_options["model_function_wrapper"] = fn


class ClockTests(unittest.TestCase):
    def test_1_disabled_knob_does_not_touch_the_model(self):
        fake = FakePatcher()
        fake.forbidden_clone = True
        os.environ["MARQUEE_STEP_CLOCK"] = "0"
        try:
            model, state = S.wrap(fake, None)
        finally:
            os.environ.pop("MARQUEE_STEP_CLOCK", None)
        self.assertIs(model, fake)
        self.assertIsNone(state)
        self.assertEqual(fake.installed, 0)

    def test_2_wrapper_is_installed_and_returns_value_untouched(self):
        fake = FakePatcher()
        model, state = S.wrap(fake, None, label="一采")
        self.assertIsNotNone(state)
        self.assertEqual(fake.installed, 1)
        seen = []

        def apply_model(*args):
            seen.append(args)
            return "OUT"

        out = fake.model_options["model_function_wrapper"](apply_model, ("x", 1))
        self.assertEqual(out, "OUT", "时钟不许改模型的返回值")
        self.assertEqual(seen, [("x", 1)])

    def test_3_existing_teacache_wrapper_still_runs_once_per_step(self):
        """同一个槽位：不链起来就是把 TeaCache 静默摘掉（它可是会改输出的）。"""
        calls = []

        def teacache_wrapper(apply_model, args):
            calls.append(args)
            return "FROM_TEACACHE"

        fake = FakePatcher(inner=teacache_wrapper)
        model, state = S.wrap(fake, None)
        out = fake.model_options["model_function_wrapper"](lambda *a: "RAW", ("y",))
        self.assertEqual(out, "FROM_TEACACHE")
        self.assertEqual(len(calls), 1)

    def test_4_a_broken_clock_must_not_break_sampling(self):
        fake = FakePatcher()

        def boom():
            raise RuntimeError("clock is dead")

        model, state = S.wrap(fake, None, clock=boom)
        out = fake.model_options["model_function_wrapper"](lambda *a: "SAMPLED", ("z",))
        self.assertEqual(out, "SAMPLED")

    def test_5_intervals_attribute_to_the_call_that_ran(self):
        t = [0.0]

        def clock():
            return t[0]

        fake = FakePatcher()
        model, state = S.wrap(fake, None, clock=clock)
        fn = fake.model_options["model_function_wrapper"]
        apply = lambda *a: "v"                                        # noqa: E731
        for step in (0.0, 44.0, 150.0):
            t[0] = step
            fn(apply, ())
        self.assertEqual(state.secs, [44.0, 106.0], "第一段没有上一段可减：%r" % (state.secs,))
        self.assertEqual(state.steps, 3)
        S.close(state, clock)
        self.assertEqual(state.secs, [44.0, 106.0, 0.0], "close 之后必须闭合末段")

    def test_6_slow_verdict_needs_both_a_ratio_and_an_absolute_floor(self):
        st = S.StepClockState("一采", total=20)
        st.secs = [2.0, 6.0]                     # 3 倍，但只有 6 秒 —— 抖动
        self.assertIsNone(S.verdict(st))
        st = S.StepClockState("一采", total=20)
        st.secs = [44.0, 687.0]                  # 今天 12:09 那趟的真形状
        st.steps = 3
        line = S.verdict(st)
        self.assertIsNotNone(line)
        self.assertIn("倍", line)
        self.assertIn("剩下 17 步", line)
        # 2026-12-24：这里原先钉的是「权重在物理内存与页面文件之间来回搬」。本机
        # 计数器证伪了那句：Pages Input/sec ≈ 0、Pages Output = 0，而进程私有
        # 27–29 GB 对驻留只有 2.7–2.9 GB —— 内存是被**钉住**（pinned host buffer），
        # 不是被换出换回来。断言改钉现在这句实测读数，并反向钉住那句假话不许回来。
        self.assertIn("此刻实测", line)
        self.assertIn("MARQUEE_MAX_PIN_GB", line)
        self.assertNotIn("页面文件", line)
        self.assertIsNone(S.verdict(st), "一次渲染只许 ⚠ 一次")

    def test_7_note_always_reports_numbers(self):
        st = S.StepClockState("二采", total=0)
        st.secs = [12.0, 9.0, 30.0]
        line = S.note(st)
        self.assertIn("3 次去噪调用", line)
        self.assertIn("9.0", line)
        self.assertIn("30.0", line)
        self.assertIn("0.8 分钟", line)
        self.assertEqual(S.note(None), "")
        self.assertEqual(S.note(S.StepClockState("一采")), "")


class SingleCalibreTests(unittest.TestCase):
    def _read(self, name):
        with open(os.path.join(ROOT, "marquee_director", name), "r", encoding="utf8") as fh:
            return fh.read()

    def test_8_the_slow_factor_has_one_definition(self):
        self.assertEqual(S.STEP_SLOW_MULT, 2.5)
        nodes = self._read("nodes.py")
        self.assertIn("stepclock_mod.STEP_SLOW_MULT * min(_hist)", nodes)
        self.assertNotIn("2.5 * min(_hist)", nodes)

    def test_9_step_count_is_not_derived_twice(self):
        """真实 forward 次数只有 teacache 那一份（len(sigmas) - 1 的 off-by-one 修过一次）。"""
        src = self._read("stepclock.py")
        self.assertNotIn("len(sigmas)", src)
        self.assertIn("from .teacache import _steps_of", src)

    def test_10_render_path_is_actually_wired(self):
        src = self._read("engine.py")
        self.assertIn("model, clock_state = stepclock_mod.wrap(model, settings,", src)
        self.assertIn("emit=lambda line: log(\"%s\", line)", src,
                      "步时钟没接到 log 上就又变成只记账不吭声（v52 原来就漏了这一根线）")
        self.assertIn("stepclock_mod.close(clock_state)", src)
        self.assertIn("_clock_note = stepclock_mod.note(clock_state)", src)

    def test_13_verdict_is_emitted_mid_run(self):
        """★ 12-11 修的自家 bug：``verdict()`` 写出来却**没有任何调用方** —— 渲染路径只
        接了 wrap/close/note，于是"事中告警"整条是死代码，345 帧那档照样哑到 30 分钟
        心跳才被发现。这条把"判据在采样过程中真的出声"钉住，而不是钉住函数本身。"""
        heard = []
        t = [0.0]

        def clock():
            return t[0]

        fake = FakePatcher()
        model, state = S.wrap(fake, {"sigmas": list(range(21))},
                              clock=clock, emit=heard.append)
        fn = fake.model_options["model_function_wrapper"]
        apply = lambda *a: "v"                                        # noqa: E731
        t[0] = 0.0
        fn(apply, ())                       # 第 1 步：没有上一段可减，不该出声
        self.assertEqual(heard, [], "第一步还没有对照，别报")
        t[0] = 44.0
        fn(apply, ())                       # 第 2 步：44 → 687 的真形状在这里就该响
        t[0] = 731.0
        fn(apply, ())
        joined = "\n".join(heard)
        self.assertIn("倍", joined, "慢判据没在采样过程中出声：%r" % (heard,))
        self.assertIn("剩下", joined)
        self.assertLess(len([x for x in heard if "倍" in x]), 3,
                        "慢判据刷行了（应当 latch 成一次）：%r" % (heard,))

    def test_14_cost_line_names_the_measured_regime(self):
        """首个模型调用前从 latent 形状量 token，并按实测档立即报估算。

        ``(1, 16, 87, 38, 66)`` 就是本机 345 帧那一段的真实 latent：
        87 × (38//2) × (66//2) = 87 × 19 × 33 = 54 549 视频 token —— 与日志里
        ``BlockSparseAttention: dense (68285 tokens)`` 的总数差 13 736，那正是
        文本+音频+参考图的条件开销（12-11 实测，见 costmodel 模块头）。
        """
        class Latent(object):
            shape = (1, 16, 87, 38, 66)

        heard = []
        t = [0.0]

        def clock():
            return t[0]

        fake = FakePatcher()
        model, state = S.wrap(fake, {"sigmas": list(range(21))},
                              clock=clock, emit=heard.append)
        fn = fake.model_options["model_function_wrapper"]
        apply = lambda *a: "v"                                        # noqa: E731
        step = lambda: fn(apply, {"input": Latent(), "timestep": 1.0, "c": {}})
        t[0] = 44.0
        step()
        self.assertEqual(state.tokens, 54549, "视频 token 量错了：%d" % state.tokens)
        self.assertTrue(any("成本" in line and "陡增门槛" in line for line in heard),
                        "首个慢步开始前必须报出换页估算：%r" % (heard,))
        t[0] = 100.0
        step()
        joined = "\n".join(heard)
        self.assertIn("成本", joined)
        self.assertIn("陡增门槛", joined, "54 549 token 是实测炸过的那一档，必须点名：%r" % (heard,))

    def test_15_a_stubborn_shape_never_breaks_sampling(self):
        """拿不到形状（None、怪对象）时不许牵连采样，也不许报错。"""
        heard = []
        fake = FakePatcher()
        model, state = S.wrap(fake, None, emit=heard.append)
        fn = fake.model_options["model_function_wrapper"]
        for arg in ({"input": None, "timestep": 1.0, "c": {}},
                    {"input": None, "timestep": 1.0},
                    (None,), ("x", 1)):
            self.assertEqual(fn(lambda *a, **k: "SAMPLED", arg), "SAMPLED")
        self.assertEqual(state.tokens, 0)

    def test_16_dict_calling_convention_is_the_core_one(self):
        """★ 12-11 抓到的真 bug：核心传的是 **dict**，而 v52 无下层 wrapper 那一支写的是
        ``apply_model(*args)`` —— 拆出来的是键名 ``"input"/"timestep"/"c"``，模型拿到
        字符串当 latent。TeaCache 阈值 = 0（``quality_20step`` 与 ``turbofusion8``
        两张出厂图现在都是 0.0）时走的恰好就是这一支，等于**下次重启后每次真跑都炸**。
        这条把约定钉成断言，钉的是转调形状，不是实现细节。
        """
        seen = {}

        def apply_model(x, timestep, **conds):
            seen["x"] = x
            seen["timestep"] = timestep
            seen["conds"] = conds
            return "OUT"

        fake = FakePatcher()
        model, state = S.wrap(fake, None)
        fn = fake.model_options["model_function_wrapper"]
        out = fn(apply_model, {"input": "LATENT", "timestep": 999.0,
                               "c": {"transformer_options": {"sigmas": "S"}}})
        self.assertEqual(out, "OUT")
        self.assertEqual(seen["x"], "LATENT", "latent 没按位置传进去：%r" % (seen,))
        self.assertEqual(seen["timestep"], 999.0)
        self.assertEqual(seen["conds"], {"transformer_options": {"sigmas": "S"}})

    def test_11_clock_must_not_sync_cuda_or_edit_tensors(self):
        src = self._read("stepclock.py")
        for banned in ("synchronize", "import torch", "torch.", "empty_cache", "numpy"):
            self.assertNotIn(banned, src, "步时钟里出现了干预性的写法：%s" % banned)

    def test_12_eta_line_is_a_reading_not_a_gate(self):
        """这一路只出声：不许 raise、不许 ⚠ 之外还去改段长或拒片。"""
        src = self._read("stepclock.py")
        self.assertNotIn("raise ", src)
        self.assertNotIn("sys.exit", src)


    def test_17_note_carries_the_cost_band_on_the_same_line(self):
        """秒数和 token 档必须写在同一行：分两行就有人会拿别处的秒数去对别的 token 数。"""
        st = S.StepClockState("一采", total=20)
        st.secs = [687.0, 477.0, 468.0]
        st.tokens = 54549                     # 12-11 实测 345 帧那一段
        line = S.note(st)
        self.assertIn("视频 token 54549", line)
        self.assertIn("paged", line)
        self.assertIn("468", line, "档位读数应当来自 costmodel：%r" % (line,))
        st.tokens = 0
        self.assertNotIn("视频 token", S.note(st), "没量到 token 就不许编一档")


if __name__ == "__main__":
    unittest.main(verbosity=2)
