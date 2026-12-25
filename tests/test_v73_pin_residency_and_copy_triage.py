# -*- coding: utf-8 -*-
"""v73 回归：宿主缓冲（pinned）旋钮 + 台词复现型烧字的分诊 + 会话实测账。

两条现场，都是 2026-12-24 v16 那一趟量出来的（不是推断）：

**A. 越跑越慢。** 核心 v0.50.x 在 Windows 上把 pinned 上限设成 ``ram × 0.40``，
宿主缓冲上限公式是 ``min(模型, 上限) × 2``（``pinned_hostbuf_size``）。本机
32503 MB → 上限 13001 MB（启动日志 ``Enabled pinned memory 13001.0``）。v16 那一趟
每步中位 50.7 → 83.3 → 151.3 → 369.0 秒，可用物理内存停在 4.4–6.1 GB；对空闲队列
调 ``POST /free`` 后可用物理内存从 6.67 GB 回到 22.12 GB、后端私有提交从
19.73 GB 降到 5.15 GB（卸载缓存释放了约 14.6 GB 不在工作集里的宿主内存）。
（早期版本本头引用的 ``aimdo host map failed ... 25984.0 MB`` 等三行日志在
``comfyui.log`` 与 comfy_aimdo 二进制里都查不到，属于误记，2026-12-24 已删除。）
所以本文件钉死：换算是 ``×2``、``MARQUEE_MAX_PIN_GB``
只压上限**不碰** ``DISABLE_PINNED_MEMORY``、核心本来就比旋钮更狠时不许谎称改动了、
量不到要说「没测到」而不是 ``0.0 GB``。

**B. 烧出来的字就是台词。** 段 2 的 OCR 命中「汝与曹贼何异」，本段台词行正是
``<d>[Chinese] 汝与曹贼何异？</d>`` —— 逐字包含（OCR 少读一个问号）。而 12-24
的账：段 3、段 4 各连烧 4 次用尽（每刀 30–90 分钟），段 2 却第 1 次重渲就干净。
所以 :func:`subtitle_qc.dialogue_copy` 只负责**认出这一类并明说**，默认**不砍预算**。
重合度必须是**命中方向**的：写成对称相似度，「汝与曹贼何异」(6 字) 对一句 40 字
台词只有 0.15，恰恰漏掉最确定的那一类（本文件第 3 条把这条陷阱钉住）。

**C. 估算要能被当场证伪。** 锚点表是 12-11 在这台机器量的，只能当第一段的先验。
``stepclock`` 从此记一笔会话实测账，``costmodel`` 优先按最近一次实测算账，
段末那行在本段中位显著贵过锚点时点出倍数。取最近而非最小 —— 本机每步成本在
一趟链里单调变贵，取最小等于拿第 1 段的价格给第 6 段估 ETA。

跑法（离线，不需要 GPU，也不需要 OCR 库）::

    python tests/test_v73_pin_residency_and_copy_triage.py
"""
import os
import sys
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, os.path.dirname(ROOT), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ComfyUI_Marquee_Director.marquee_director import costmodel as CM   # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import stepclock as SC   # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import subtitle_qc as SQ  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director.h3 import vram as VR     # noqa: E402

GB = 2 ** 30

#: 12-24 v16 段 2 的原话与真实命中（日志里逐字照抄，不是构造样本）。
PROMPT_1224 = (
    "subject_definitions:\n"
    "<Subject 1> is the man in <Picture 1>.\n"
    "[00:06-00:11] <Shot 2> medium two-shot, the man slams his palm on the table\n"
    "<d>[Chinese] 汝与曹贼何异？</d>\n"
)
HIT_1224 = [{"t": 6.0, "text": "汝与曹贼何异", "conf": 0.82}]

#: 另一条真实的**非台词**烧字（12-13 v7 成片里那句水印）。它不该被认成抄台词，
#: 否则止损档会把"重渲一次就能消掉"的那一类也一并放弃。
HIT_WATERMARK = [{"t": 12.4, "text": "字幕by索兰娅", "conf": 0.91}]


class DialogueCopy(unittest.TestCase):
    """:func:`subtitle_qc.dialogue_copy` —— 命中是不是本段台词的复现。"""

    def test_measured_case_is_detected(self):
        got = SQ.dialogue_copy(HIT_1224, PROMPT_1224)
        self.assertEqual(len(got), 1, "12-24 那条逐字复现必须认出来")
        self.assertEqual(got[0]["text"], "汝与曹贼何异")
        self.assertEqual(got[0]["t"], 6.0)
        self.assertEqual(got[0]["ratio"], 1.0)
        # 报的是**台词原句**（带问号），不是 OCR 那一路 —— 复核的人要知道改哪一句。
        self.assertIn("汝与曹贼何异", got[0]["line"])

    def test_language_tag_is_not_part_of_the_line(self):
        """``[Chinese]`` 是 PACK 契约的语言标签，不是要说的话。

        留着它，日志里那句「台词「[Chinese] 汝与曹贼何异？」」会让人以为要去改标签。
        """
        got = SQ.dialogue_copy(HIT_1224, PROMPT_1224)
        self.assertNotIn("Chinese", got[0]["line"])

    def test_watermark_hit_is_not_copy(self):
        self.assertEqual(SQ.dialogue_copy(HIT_WATERMARK, PROMPT_1224), [],
                         "水印类烧字不许被归进止损档")

    def test_overlap_is_directional_not_symmetric(self):
        """钉住那条陷阱：6 字命中对 40 字台词，对称相似度约 0.15，方向重合度是 1.0。

        这里刻意构造"命中整段落在长台词里"的形状，并当场证明宽松的长度比确实远低于
        阈值 —— 将来谁把 :func:`_overlap` 改回 Jaccard 类指标，这条会红。
        """
        long_line = ("<d>[Chinese] 我把你从立案到执行每一步的凭证都整理好了，"
                     "你今天当着这位律师的面把话说清楚</d>")
        self.assertTrue(SQ._overlap("立案到执行", SQ._norm("我把你从立案到执行每一步的凭证都整理好了，你今天当着这位律师的面把话说清楚")) == 1.0)
        self.assertLess(len("立案到执行") / float(len(long_line)), SQ._COPY_RATIO,
                        "长度比本身低于阈值，只有命中方向的算法能抓到这一类")
        got = SQ.dialogue_copy([{"t": 3.0, "text": "立案到执行", "conf": 0.95}],
                               long_line)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["ratio"], 1.0)

    def test_common_characters_alone_are_not_copy(self):
        """三个字里两个是常用字，不能就被判成抄台词（否则止损档形同关掉质检）。"""
        prompt = "<d>[Chinese] 这件事咱们得按程序走一遍再说</d>"
        self.assertEqual(SQ.dialogue_copy(
            [{"t": 1.0, "text": "这程", "conf": 0.80}], prompt), [])

    def test_punctuation_case_and_spacing_are_ignored(self):
        prompt = "<d>[Chinese] Turn the paper over, please.</d>"
        got = SQ.dialogue_copy([{"t": 2.0, "text": "TURN THE PAPER OVER", "conf": 0.9}],
                               prompt)
        self.assertEqual(len(got), 1, "OCR 少读标点/大小写不同，不该影响判定")

    def test_best_matching_line_wins(self):
        prompt = ("<d>[Chinese] 你先坐</d>\n"
                  "别的什么描述\n"
                  "<d>[Chinese] 汝与曹贼何异？</d>\n")
        got = SQ.dialogue_copy(HIT_1224, prompt)
        self.assertEqual(len(got), 1)
        self.assertIn("曹贼", got[0]["line"])
        self.assertNotIn("你先坐", got[0]["line"])

    def test_degenerate_inputs_are_silent(self):
        """没有命中 / 没有台词 / 提示词坏了：一律空列表，不抛。

        调用点在渲染主链路上（重渲循环里），这里抛异常等于把整条链断在第 N 段。
        """
        self.assertEqual(SQ.dialogue_copy([], PROMPT_1224), [])
        self.assertEqual(SQ.dialogue_copy(None, PROMPT_1224), [])
        self.assertEqual(SQ.dialogue_copy(HIT_1224, ""), [])
        self.assertEqual(SQ.dialogue_copy(HIT_1224, "整段没有台词块的画面描述"), [])
        self.assertEqual(SQ.dialogue_copy([{"text": "", "t": 1.0}], PROMPT_1224), [])
        self.assertEqual(SQ.dialogue_copy([{"t": 1.0}], PROMPT_1224), [],
                         "脏命中（没有 text 键）不许抛")


class SessionLedger(unittest.TestCase):
    """``stepclock`` 的会话实测账 —— 下一段的 ETA 用它，不用锚点表。"""

    def setUp(self):
        SC.reset_session()
        self.addCleanup(SC.reset_session)

    def _state(self, tokens, secs, label="一采"):
        st = SC.StepClockState(label, total=len(secs))
        st.tokens = tokens
        st.secs = list(secs)
        return st

    def test_empty_ledger_reports_nothing(self):
        self.assertEqual(SC.latest_measurement(), (None, None))
        self.assertEqual(SC.session_measurements(), [])

    def test_latest_wins_over_fastest(self):
        """12-24 的实测形状：50.7 → 83.3 → 151.3 秒/步。取最慢的那次才是真相。"""
        SC.note_measurement(35235, 50.7, "一采")
        SC.note_measurement(31000, 83.3, "一采")
        SC.note_measurement(29160, 151.3, "重渲")
        self.assertEqual(SC.latest_measurement(), (29160, 151.3))

    def test_junk_measurements_are_dropped(self):
        for bad in ((0, 10.0), (-5, 10.0), (1000, 0), (1000, -1),
                    ("x", "y"), (None, None)):
            SC.note_measurement(*bad)
        self.assertEqual(SC.session_measurements(), [])

    def test_snapshot_is_a_copy(self):
        SC.note_measurement(29160, 83.3, "一采", 20)
        snap = SC.session_measurements()
        snap.append((1, 2, "x", 3))
        self.assertEqual(len(SC.session_measurements()), 1,
                         "账本必须是副本，别让调用方改到全局")

    def test_price_carries_the_call_count(self):
        """``latest_price`` 必须带出去噪调用数 —— 分钟数 = 秒/步 × 调用数。

        少了这个数，止损那句"再烧一次要多久"就只能编。没记到调用数时返回 0，
        调用方据此**闭嘴**而不是猜（见 nodes.py 的 ``_take`` 分支）。
        """
        self.assertEqual(SC.latest_price(), (None, None))
        SC.note_measurement(29160, 151.3, "重渲", 20)
        self.assertEqual(SC.latest_price(), (151.3, 20))
        self.assertEqual(round(151.3 * 20 / 60.0), 50)
        SC.note_measurement(29160, 83.3)          # 没给调用数
        self.assertEqual(SC.latest_price()[1], 0)

    def test_note_records_the_calls_it_averaged_over(self):
        """段末小结进账时，调用数就是它自己数出来的那几次（不是猜的步数）。"""
        SC.note(self._state(29160, [40.0, 83.3, 200.0]))
        self.assertEqual(SC.latest_price(), (83.3, 3))

    def test_note_feeds_the_ledger(self):
        """段末那行小结必须真的进账 —— 否则 ``costmodel`` 永远退回锚点表。"""
        SC.note(self._state(29160, [40.0, 83.3, 200.0]))
        self.assertEqual(SC.latest_measurement()[1], 83.3, "记的是中位，不是最快/最慢")
        self.assertEqual(SC.latest_measurement()[0], 29160)

    def test_note_without_tokens_does_not_poison_the_ledger(self):
        SC.note(self._state(0, [10.0, 12.0]))
        self.assertEqual(SC.session_measurements(), [])

    def test_drift_clause_names_the_multiple(self):
        anchor = CM.per_step_seconds(29160)
        self.assertGreater(anchor, 0.0)
        line = SC.note(self._state(29160, [anchor * 3] * 3))
        self.assertIn("比该档锚点贵", line)
        self.assertIn("从现在起按本段实测算账", line)

    def test_no_drift_clause_at_the_anchor(self):
        anchor = CM.per_step_seconds(29160)
        line = SC.note(self._state(29160, [anchor] * 3))
        self.assertNotIn("比该档锚点贵", line,
                         "锚点本来就对得上时不许制造恐慌")

    def test_verdict_points_at_the_frame_count_and_measures_ram(self):
        """慢判据那行必须给出可对照旋钮和**此刻实测**，不点未证实机制。"""
        st = self._state(29160, [31.0, 200.0], label="一采")
        st.total = 40
        line = SC.verdict(st)
        self.assertIsNotNone(line, "最慢 200 秒 / 最快 31 秒应当出声")
        self.assertIn("MARQUEE_MAX_PIN_GB", line)
        self.assertIn("此刻实测", line)
        self.assertNotIn("\n", line, "慢判据必须是一行，别把进度条冲散")
        # 第二次不许重复轰炸同一次渲染。
        self.assertIsNone(SC.verdict(st))

    def test_verdict_is_quiet_when_steps_are_fast(self):
        self.assertIsNone(SC.verdict(self._state(29160, [8.0, 9.0])))
        self.assertIsNone(SC.verdict(None))


class MeasuredPrice(unittest.TestCase):
    """``costmodel`` 的单价口径：有实测用实测，并**说出用的是哪一个**。"""

    def setUp(self):
        SC.reset_session()
        self.addCleanup(SC.reset_session)

    def test_falls_back_to_anchor_table(self):
        secs, src = CM.per_step_seconds_measured(29160)
        self.assertEqual(secs, CM.per_step_seconds(29160))
        self.assertEqual(src, "锚点表")

    def test_session_measurement_wins_and_is_named(self):
        SC.note_measurement(29160, 151.3, "重渲")
        secs, src = CM.per_step_seconds_measured(29160)
        self.assertEqual(secs, 151.3)
        self.assertIn("本会话实测", src)
        # 单价与它的 token 读数必须写在一句里：12-24 的教训是"拿别处的秒数去对别的
        # token 数"，来源里带上 token 才对得上账（第 12-11 条锚点表也写明不是锚点）。
        self.assertIn("29160", src)
        self.assertIn("不是锚点表", src)

    def test_predict_minutes_only_uses_session_when_asked(self):
        SC.note_measurement(29160, 151.3)
        anchor_only = CM.predict_minutes(29160, 20)
        measured = CM.predict_minutes(29160, 20, use_session=True)
        self.assertAlmostEqual(anchor_only,
                               CM.per_step_seconds(29160) * 20 / 60.0)
        self.assertAlmostEqual(measured, 151.3 * 20 / 60.0)
        self.assertGreater(measured, anchor_only * 2,
                           "实测 151 秒/步 vs 锚点 39 秒/步，ETA 必须跟着变")

    def test_advice_names_the_price_source(self):
        SC.note_measurement(29160, 151.3)
        text = CM.advice(29160, 20)
        self.assertIn("单价来源", text)
        self.assertIn("本会话实测", text)

    def test_advice_stays_silent_without_a_regime(self):
        self.assertEqual(CM.advice(0, 20), "")
        self.assertEqual(CM.advice("nonsense", 20), "")

    def test_zero_steps_predict_nothing(self):
        SC.note_measurement(29160, 151.3)
        self.assertEqual(CM.predict_minutes(29160, 0, use_session=True), 0.0)
        self.assertEqual(CM.predict_minutes(29160, None, use_session=True), 0.0)


class PinKnob(unittest.TestCase):
    """``MARQUEE_MAX_PIN_GB`` 与驻留读数 —— 只报换算与实测，不承诺快慢。"""

    def _fake_mm(self, max_pin, total_ram, total_pinned=0):
        mm = types.ModuleType("comfy.model_management")
        mm.MAX_PINNED_MEMORY = max_pin
        mm.TOTAL_PINNED_MEMORY = total_pinned
        mm.DISABLE_PINNED_MEMORY = False
        mm.get_total_memory = lambda device: total_ram
        pkg = types.ModuleType("comfy")
        pkg.model_management = mm
        return {"comfy": pkg, "comfy.model_management": mm}, mm

    def setUp(self):
        VR._RESIDENCY_WARNED.clear()
        self.addCleanup(VR._RESIDENCY_WARNED.clear)

    def test_unset_or_zero_leaves_core_alone(self):
        """默认**关**：没设旋钮就不许动全局（这是对照实验档，不是替用户做决定）。"""
        mods, mm = self._fake_mm(int(13.0 * GB), int(32.5 * GB))
        with mock.patch.dict(sys.modules, mods), mock.patch.dict(os.environ):
            os.environ.pop("MARQUEE_MAX_PIN_GB", None)
            self.assertEqual(VR.apply_pin_cap(), (None, None))
            os.environ["MARQUEE_MAX_PIN_GB"] = "0"
            self.assertEqual(VR.apply_pin_cap(), (None, None))
            self.assertEqual(os.environ.get("MARQUEE_MAX_PIN_GB"), "0")
            self.assertEqual(mm.MAX_PINNED_MEMORY, int(13.0 * GB))

    def test_cap_lowers_core_and_returns_both_ends(self):
        mods, mm = self._fake_mm(int(13.0 * GB), int(32.5 * GB))
        with mock.patch.dict(sys.modules, mods), \
                mock.patch.dict(os.environ, {"MARQUEE_MAX_PIN_GB": "5"}):
            old, new = VR.apply_pin_cap()
        self.assertEqual(old, int(13.0 * GB))
        self.assertEqual(new, int(5.0 * GB))
        self.assertEqual(mm.MAX_PINNED_MEMORY, int(5.0 * GB))

    def test_stricter_core_cap_is_not_overridden(self):
        """核心本来就比旋钮更狠（2 GB < 5 GB）时返回 ``(old, old)`` 且不改值。

        返回 ``(None, None)`` 会让调用方以为旋钮没生效；返回 ``new=5GB`` 就是谎报。
        """
        mods, mm = self._fake_mm(int(2.0 * GB), int(32.5 * GB))
        with mock.patch.dict(sys.modules, mods), \
                mock.patch.dict(os.environ, {"MARQUEE_MAX_PIN_GB": "5"}):
            old, new = VR.apply_pin_cap()
        self.assertEqual((old, new), (int(2.0 * GB), int(2.0 * GB)))
        self.assertEqual(mm.MAX_PINNED_MEMORY, int(2.0 * GB))

    def test_hostbuf_arithmetic_reproduces_the_measured_26gb(self):
        """``min(模型, 上限) × 2`` —— 13001 MB 上限 + 20 GB UNet = 26.0 GB。

        这条钉的是上游 ``pinned_hostbuf_size`` 的公式本身：公式一旦被改（例如上游
        去掉 ×2），本包的宿主缓冲上限读数就会与核心不一致。
        """
        mods, _mm = self._fake_mm(int(13.0 * GB), int(32.5 * GB),
                                  total_pinned=int(24.0 * GB))
        with mock.patch.dict(sys.modules, mods):
            p = VR.pin_bookkeeping(model_bytes=int(20.0 * GB))
            self.assertEqual(p["hostbuf"], int(13.0 * GB) * VR.PIN_HOSTBUF_MULT)
            self.assertAlmostEqual(p["hostbuf"] / float(GB), 26.0)
            self.assertAlmostEqual(p["hostbuf"] / float(p["total_ram"]), 0.8, places=1)
            # 模型小于上限时按模型算，不是按上限算。
            small = VR.pin_bookkeeping(model_bytes=int(4.0 * GB))
            self.assertAlmostEqual(small["hostbuf"] / float(GB), 8.0)

    def test_no_model_bytes_means_no_hostbuf(self):
        """没给模型大小就不许编出宿主缓冲数字（只报事实）。"""
        mods, _mm = self._fake_mm(int(13.0 * GB), int(32.5 * GB))
        with mock.patch.dict(sys.modules, mods):
            self.assertIsNone(VR.pin_bookkeeping()["hostbuf"])

    def test_missing_core_degrades_to_none(self):
        """老核心 / 核心 import 不动：各键 ``None``，不许抛、也不许当成 0。"""
        with mock.patch.dict(sys.modules, {"comfy": None,
                                           "comfy.model_management": None}):
            p = VR.pin_bookkeeping(model_bytes=int(20.0 * GB))
            self.assertEqual(set(p.values()), {None})
            self.assertEqual(VR.residency_line(int(20.0 * GB)) is not None, True)

    def test_starvation_note_fires_on_the_measured_shape(self):
        mods, _mm = self._fake_mm(int(13.0 * GB), int(32.5 * GB),
                                  total_pinned=int(24.0 * GB))
        with mock.patch.dict(sys.modules, mods):
            text = VR.pin_starvation_note()
        self.assertIn("MARQUEE_MAX_PIN_GB", text)
        self.assertIn("26.0", text)
        # 只报数与换算，不许承诺"改了就一定快"（关钉住会退回同步拷贝，方向未测）。
        self.assertIn("未测", text)

    def test_starvation_note_is_quiet_when_buffer_is_small(self):
        mods, _mm = self._fake_mm(int(2.0 * GB), int(32.5 * GB))
        with mock.patch.dict(sys.modules, mods):
            self.assertEqual(VR.pin_starvation_note(), "")

    def test_memory_readout_phys_low_has_no_unproven_axis_verdict(self):
        mods, _mm = self._fake_mm(int(12.7 * GB), int(31.74 * GB),
                                  total_pinned=int(12.7 * GB))
        st = types.SimpleNamespace(ullAvailPageFile=int(60.0 * GB),
                                   ullAvailPhys=int(4.5 * GB),
                                   ullTotalPageFile=int(100.0 * GB))
        with mock.patch.dict(sys.modules, mods), \
                mock.patch.object(VR, "_global_memory_status", return_value=st):
            text = VR.memory_readout(floor_gb=16.0)
            starve = VR.pin_starvation_note()
        self.assertNotIn("卡的是", text)
        for frag in ("4.5", "60.0", "12.7"):
            self.assertIn(frag, text)
        self.assertIn("max_mmap_size", starve)
        self.assertIn("不是物理预分配", starve)
        self.assertNotIn("宿主缓冲上限", starve)

    def test_residency_line_says_not_measured_instead_of_zero(self):
        """``None`` 要说成「没测到」。写成 ``0.0 GB`` 就是把"没量到"伪装成"没占内存"——
        本包为这类形状修过 v27/v35/v47/v51 四次。"""
        with mock.patch.object(VR, "process_residency",
                               return_value={"resident": None, "private": None,
                                             "locked": None, "free_phys": None}), \
                mock.patch.object(VR, "pin_bookkeeping",
                                  return_value={"max_pin": None, "total_pinned": None,
                                                "disabled": None, "total_ram": None,
                                                "hostbuf": None}):
            self.assertEqual(VR.residency_line(), "")

    def test_residency_line_reports_both_axes(self):
        mods, _mm = self._fake_mm(int(13.0 * GB), int(32.5 * GB),
                                  total_pinned=int(24.0 * GB))
        fake = {"resident": int(2.7 * GB), "private": int(27.3 * GB),
                "locked": int(24.6 * GB), "free_phys": int(5.5 * GB)}
        with mock.patch.dict(sys.modules, mods), \
                mock.patch.object(VR, "process_residency", return_value=fake):
            line = VR.residency_line(model_bytes=int(20.0 * GB))
        for frag in ("27.3", "2.7", "5.5", "13.0", "26.0"):
            self.assertIn(frag, line, "12-24 那几个承重读数必须原样出现在一行里")

    def test_gb_text_helper(self):
        self.assertEqual(VR._gb(None), "没测到")
        self.assertEqual(VR._gb(int(2.5 * GB)), "2.5 GB")


if __name__ == "__main__":
    unittest.main(verbosity=2)
