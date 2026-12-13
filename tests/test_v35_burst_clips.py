# -*- coding: utf-8 -*-
"""v35 回归：噪声爆**试听件**导出（``MARQUEE_BURST_CLIP``，默认关）。

背景：v33 把爆音变成可对账的坐标（时刻/峰值/高频占比），2026-12-05 又发现这套坐标
**听起来对不上** —— 逐样本量被点名的五个爆窗，突出度（峰值 ÷ 邻域 RMS）实测
0.95--2.48，其中三个只有 1.0--1.6（``tools/burst_prominence.py``），也就是"一句正常台词
里的高频齿音"。判据不能收紧（0.95--2.48 是连续分布，卡任何门槛都会把真爆一起漏掉），
那就得让人**自己听**：把命中窗连 ±350ms 上下文写成 WAV 放在成片旁边。

这一步最容易被写坏的四件事，这里一条条钉住：

1. **切错位置**：``noise_bursts`` 的 start/end 已经是**秒**（本轮已经栽过一次"又乘了
   一遍采样率"），pad 是毫秒；段首段尾还要钳在数组内，不然写出的是下一段的声音。
2. **偷偷修了音**：试听件必须与成片逐样本相等。它是"给人听的那一份"，一旦在这里加
   滤波/淡入淡出，人听到的就不是成片里的毛病了，整条质检又变成不可复核。
3. **默认必须是关**，且关掉时一个文件都不产生 —— 已有工作流的输出目录不能被一行
   诊断悄悄塞进新文件。
4. **失败不能连累成片**：写不出来只 warn。以及导出必须排在 mp4 提交**之后**，
   否则崩掉的 take 会留下坐标属于上一代像素的孤儿 WAV。

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    python tests/test_v35_burst_clips.py
"""
import ast
import importlib.machinery
import importlib.util
import io
import os
import sys
import types
import unittest

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")

_pkg = types.ModuleType("amstub35")
_pkg.__path__ = [PKG]
sys.modules["amstub35"] = _pkg
_pkg_name = "amstub35.audio_master"
_ld = importlib.machinery.SourceFileLoader(_pkg_name,
                                          os.path.join(PKG, "audio_master.py"))
am = importlib.util.module_from_spec(
    importlib.util.spec_from_loader(_pkg_name, _ld))
sys.modules[_pkg_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402

RATE = 32000
SOURCE = os.path.join(PKG, "video_io.py")
FUNCTIONS = ("_channels_first", "export_burst_clips", "_log_burst_clips")
WRITES = []
LOGS = []
WARNINGS = []


def _top_defs(funcs=(), assigns=()):
    """从 video_io.py 抠顶层定义（整包 import 需要 comfy，这里只要 numpy/av）。"""
    with io.open(SOURCE, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src, filename=SOURCE)
    picked = [n for n in tree.body
              if (isinstance(n, ast.FunctionDef) and n.name in funcs)
              or (isinstance(n, ast.Assign) and any(
                  isinstance(t, ast.Name) and t.id in assigns for t in n.targets))]
    missing = set(funcs) - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("missing defs in video_io.py: %s" % missing)
    return src, picked


def _record(path, audio):
    """替身：把写盘请求原样记下来，避免回归依赖 av。"""
    WRITES.append((path, np.array(audio["waveform"], dtype=np.float32),
                   int(audio["sample_rate"])))


def _ns(write_wav=None):
    ns = {"np": np, "os": os, "audio_master": am,
          "log": lambda *a, **k: LOGS.append(a),
          "warn": lambda *a, **k: WARNINGS.append(a),
          "_write_wav": write_wav or _record,
          "BURST_CLIP": 1, "BURST_CLIP_PAD_MS": 350.0, "BURST_CLIP_MAX": 4}
    _src, picked = _top_defs(funcs=FUNCTIONS)
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), SOURCE, "exec"), ns)
    return ns


def _tone(freq, seconds, amp):
    return amp * np.sin(2.0 * np.pi * freq * np.arange(int(round(seconds * RATE))) / RATE)


def _burst(seconds=0.05, amp=0.55):
    n = int(round(seconds * RATE))
    rng = np.random.default_rng(7)
    return amp * ((-1.0) ** np.arange(n)) * rng.uniform(0.4, 1.0, n)


def _track(seconds=3.0, hits=((1.5,),)):
    """一条真有毛刺的单声道轨（与 v33/v34 同款形状，判据认得出来）。"""
    base = _tone(150.0, seconds, 0.30) + _tone(900.0, seconds, 0.12)
    left = base.astype(float).copy()
    for (start,) in hits:
        b = _burst()
        i = int(round(start * RATE))
        left[i:i + len(b)] += b
    return left


def _audio(seconds=3.0, hits=((1.5,),)):
    return {"waveform": np.stack([_track(seconds, hits)]), "sample_rate": RATE}


class Slicing(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ns = _ns()

    def setUp(self):
        del WRITES[:]

    def test_window_is_seconds_times_rate(self):
        arr = np.zeros((1, 5 * RATE), dtype=np.float32)
        arr[0, int(1.5 * RATE):int(1.55 * RATE)] = 1.0
        names = self.ns["export_burst_clips"](
            {"waveform": arr, "sample_rate": RATE},
            [{"start": 1.5, "end": 1.55, "peak": 1.0, "hf_share": 0.9}],
            "/tmp/clip", pad_ms=100.0)
        self.assertEqual(1, len(names))
        _path, written, rate = WRITES[0]
        self.assertEqual(RATE, rate)
        # 1.500~1.550s 加 ±100ms → 1.400~1.650s = 8000 个样本
        self.assertEqual(8000, written.shape[-1])
        # 上下文必须真的在里面（不是从 1.500 才开切）
        self.assertEqual(0.0, written[0, 0])
        self.assertEqual(1.0, written[0, int(0.1 * RATE)])
        self.assertEqual(0.0, written[0, -1])

    def test_clamped_inside_the_track(self):
        # 1s 的短轨，毛刺放在 0.5s：窗起点是 10ms hop 对齐的，不保证等于放进去的时刻
        arr = _track(seconds=1.0, hits=((0.5,),))
        hits = [{"start": 0.0, "end": 0.02}, {"start": 0.98, "end": 1.0}]
        self.ns["export_burst_clips"](
            {"waveform": arr[None], "sample_rate": RATE}, hits, "/tmp/clip",
            pad_ms=350.0)
        self.assertEqual(2, len(WRITES))
        for _path, written, _rate in WRITES:
            self.assertLessEqual(written.shape[-1], arr.shape[-1])
            self.assertGreater(written.shape[-1], 0)

    def test_names_carry_the_start_time(self):
        self.ns["export_burst_clips"](
            {"waveform": _track()[None], "sample_rate": RATE},
            [{"start": 1.5, "end": 1.55}, {"start": 2.025, "end": 2.07}],
            "/tmp/seg_01", pad_ms=100.0)
        self.assertEqual(["seg_01_burst01_1.500s.wav",
                          "seg_01_burst02_2.025s.wav"],
                         [os.path.basename(p) for p, _w, _r in WRITES])

    def test_cap_keeps_the_first_hits(self):
        hits = [{"start": 0.5 + i * 0.4, "end": 0.55 + i * 0.4} for i in range(6)]
        names = self.ns["export_burst_clips"](
            {"waveform": _track(seconds=4.0)[None], "sample_rate": RATE}, hits,
            "/tmp/clip", pad_ms=100.0, limit=2)
        self.assertEqual(2, len(names))
        self.assertIn("burst01_0.500s", names[0])
        self.assertIn("burst02_0.900s", names[1])


class NoRepair(unittest.TestCase):

    def setUp(self):
        del WRITES[:]

    def test_written_samples_are_bit_identical_to_the_source(self):
        """试听件就是成片的那几毫秒 —— 一个样本都不许改。"""
        ns = _ns()
        arr = (np.arange(2 * RATE, dtype=np.float32) % 977) / 977.0 - 0.5
        ns["export_burst_clips"](
            {"waveform": arr[None], "sample_rate": RATE},
            [{"start": 1.0, "end": 1.03, "peak": 0.5, "hf_share": 0.9}],
            "/tmp/clip", pad_ms=50.0, limit=1)
        _path, written, _rate = WRITES[0]
        a = int(round(1.0 * RATE - 0.05 * RATE))
        b = int(round(1.03 * RATE + 0.05 * RATE))
        self.assertEqual(b - a, written.shape[-1])
        self.assertTrue(np.array_equal(written, arr[a:b][None]))

    def test_source_audio_is_not_mutated(self):
        ns = _ns()
        audio = _audio()
        before = np.array(audio["waveform"], dtype=np.float32)
        hits = am.noise_bursts(before, RATE)
        self.assertTrue(hits, "合成毛刺就该被检出，否则这条回归是空跑")
        ns["export_burst_clips"](audio, hits, "/tmp/clip")
        self.assertTrue(np.array_equal(
            before, np.array(audio["waveform"], dtype=np.float32)))


class BadInputs(unittest.TestCase):

    def setUp(self):
        del WRITES[:]
        del WARNINGS[:]

    def test_every_bad_shape_returns_empty_without_raising(self):
        ns = _ns()
        hit = [{"start": 1.0, "end": 1.03}]
        for audio in (None, {}, {"waveform": None, "sample_rate": RATE},
                      {"waveform": np.zeros((1, 64), np.float32), "sample_rate": 0},
                      {"waveform": "not-a-wave", "sample_rate": RATE}):
            self.assertEqual([], ns["export_burst_clips"](audio, hit, "/tmp/clip"))
        self.assertEqual([], ns["export_burst_clips"](_audio(), [], "/tmp/clip"))

    def test_a_failing_writer_only_skips_that_one(self):
        def boom(path, audio):
            raise IOError("disk full")

        ns = _ns(write_wav=boom)
        names = ns["export_burst_clips"](
            _audio(), [{"start": 1.5, "end": 1.55}, {"start": 2.0, "end": 2.05}],
            "/tmp/clip")
        self.assertEqual([], names, "写不成的不该报给用户")
        self.assertTrue(WARNINGS, "但必须留一句话，不能静默")


class SwitchAndOrder(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        with io.open(SOURCE, encoding="utf-8") as fh:
            cls.src = fh.read()

    def setUp(self):
        del WRITES[:]
        del LOGS[:]
        del WARNINGS[:]

    def test_default_is_off(self):
        self.assertIn('env_int("MARQUEE_BURST_CLIP", 0, lo=0, hi=1)', self.src,
                      "默认开就会往每个人的输出目录塞 WAV")

    def test_helper_does_nothing_when_disabled(self):
        ns = _ns()
        ns["BURST_CLIP"] = 0
        ns["_log_burst_clips"]("/tmp/seg_01.mp4", _audio())
        self.assertEqual([], WRITES)
        self.assertEqual([], LOGS)

    def test_helper_reports_the_files_it_wrote(self):
        ns = _ns()
        ns["_log_burst_clips"]("/tmp/seg_01.mp4", _audio(hits=((1.5,),)))
        self.assertTrue(WRITES, "有命中就得有文件")
        # ★ 毛刺放在 1.500s，文件名却是 1.490s：``noise_bursts`` 的 start 是
        #   **10ms hop 对齐的窗起点**，不是第一个坏样本。措辞可以引这个坐标，
        #   但不许把它说成"爆音从这一毫秒开始"。
        name = os.path.basename(WRITES[0][0])
        self.assertRegex(name, r"^seg_01_burst01_1\.[0-9]{3}s\.wav$")
        self.assertAlmostEqual(1.5, float(
            name.rsplit("_", 1)[-1][:-len("s.wav")]), delta=0.02)
        text = " ".join(" ".join(str(x) for x in a) for a in LOGS)
        self.assertIn(name, text)
        self.assertIn("齿音也可能命中", text,
                      "试听件的意义是让人可以推翻这条质检，措辞不能像宣判")

    def test_no_hits_writes_nothing(self):
        ns = _ns()
        clean = {"waveform": np.stack([_tone(150.0, 3.0, 0.3)]), "sample_rate": RATE}
        ns["_log_burst_clips"]("/tmp/seg_01.mp4", clean)
        self.assertEqual([], WRITES)
        self.assertEqual([], LOGS)

    def test_export_happens_after_the_clip_is_committed(self):
        body = self.src[self.src.index("def save_clip("):]
        head = body.index("os.replace(tmp, path)")
        tail = body.index("_log_burst_clips(path, audio)")
        self.assertLess(head, tail, "提交前导出会在失败的 take 上留孤儿 WAV")
        self.assertLess(tail, body.index("return path", head))

    def test_bad_inputs_never_escape_the_helper(self):
        ns = _ns()
        for audio in (None, {}, "audio", {"waveform": 1, "sample_rate": RATE}):
            ns["_log_burst_clips"]("/tmp/seg_01.mp4", audio)   # 不得抛
        self.assertEqual([], WRITES)


def _av_ok():
    try:
        import av                                  # noqa: F401
        return True
    except Exception:
        return False


def _real_write_wav():
    """把真 ``_write_wav``（连同 ``_LAYOUTS``）抠出来用。"""
    import av
    _src, picked = _top_defs(funcs=("_write_wav",), assigns=("_LAYOUTS",))
    ns = {"np": np, "av": av, "_channels_first": _ns()["_channels_first"]}
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), SOURCE, "exec"), ns)
    return ns["_write_wav"]


@unittest.skipUnless(_av_ok(), "本机没有 av：只跑替身路径")
class RealWav(unittest.TestCase):
    """真写一次盘：证明 ``_write_wav`` 那条路（含声道布局）走得通、时长对得上。"""

    def setUp(self):
        del WRITES[:]

    def test_writes_a_readable_wav(self):
        import av
        import tempfile
        ns = _ns(write_wav=_real_write_wav())
        arr = _track(seconds=3.0)[None]
        hits = am.noise_bursts(arr, RATE)
        self.assertTrue(hits)
        with tempfile.TemporaryDirectory() as tmp:
            names = ns["export_burst_clips"](
                {"waveform": arr, "sample_rate": RATE}, hits,
                os.path.join(tmp, "seg_real"), pad_ms=200.0, limit=1)
            self.assertEqual(1, len(names))
            hit = hits[0]
            a = max(0, int(round(hit["start"] * RATE - 0.2 * RATE)))
            b = min(arr.shape[-1], int(round(hit["end"] * RATE + 0.2 * RATE)))
            with av.open(os.path.join(tmp, names[0])) as container:
                stream = container.streams.audio[0]
                frames = list(container.decode(audio=0))
            self.assertEqual(1, stream.channels)
            self.assertEqual(RATE, stream.rate)
            got = np.concatenate([f.to_ndarray() for f in frames], axis=-1)
            self.assertEqual(b - a, got.shape[-1])
            self.assertTrue(np.array_equal(got, arr.astype(np.float32)[:, a:b]),
                            "读回来的必须与成片逐样本相等（float64 源先落到 float32）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
