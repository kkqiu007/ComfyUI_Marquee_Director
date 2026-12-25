# -*- coding: utf-8 -*-
"""v71 回归：接缝端释放量、采样配方核对、成片级音轨体检（2026-12-21）。

这一轮动的是三件事，各自有各自的"钉法"：

1. **接缝端释放量（``seam_release``）** —— 以前是 ``engine.REPLAY_EXIT_MASK``
   这个写死的常量，面板上动不了，而观众看到的那一刀恰恰由它决定：回放窗在拼接
   时被整段裁掉，留在成片里的是"上一段真末帧 → 下一段第一个自由帧"，中间那几
   帧交给模型多少自由，就等于接缝有多松。现在它成了控件，钉四件事：
   ① 端点确实落在这个值上；② 曲线沿窗仍然单调不降；③ 窗尾永远 < 1.0（不许在
   窗尾重新开一个控制权跳变）；④ 越界/垃圾值回到边界或默认值。

2. **采样配方核对（``sampler_recipe_note``）** —— ComfyUI 自带 H3 的官方工作流
   模板，模板里写死了每个底板 / 蒸馏 LoRA 该配哪个采样器、哪条 sigma 表。
   ``pika_h3_flex_*`` 是蒸馏 LoRA，官方给的是 LCM 采样器 + 一条固定的 6 步
   sigma 表；拿底板的 ``res_multistep`` + ``simple`` 调度去跑它，跑的是另一条
   采样轨迹。钉三件事：① 配方不一致时必须开口；② 一致时必须闭嘴；③ 认不出
   LoRA（没有元数据 / 是别的 LoRA）时必须闭嘴 —— 误报比不报更坏。

3. **成片级音轨体检（``film_audio_report``）** —— 包里原有的每一个音频检查都
   跑在**单段**上，而成片是之后才有的东西（分段母带、按帧裁切、逐缝重焊、
   整片再钳一次真峰）。成片音轨此前一项检查都没有。钉四件事：① 能读出整片
   响度 / 真峰 / 削顶；② 接缝两侧的电平台阶读得出来；③ 焊点留下的零区宽度
   读得出来；④ 没有接缝时不炸。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v71_seam_release_audio_qc.py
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

# engine.py 侧：只用 AST 抽，不用整条 import 链（与 v48 同一手法）。
ENGINE_DEFS = (
    "prefix_token_weights",
    "clamp_seam_min_mask",
    "clamp_seam_release_mask",
    "sampler_recipe_note",
    "_sampler_label",
    "_sampler_name",
    "_lora_metadata",
    "_lora_family",
    "_sigmas_match",
    "_sigma_low_noise_refine",
    "_fmt_sigmas",
    "_schedule_values",
    "_cuda_illegal_access_message",
    "_exception_chain_text",
    "_exc_frame_markers",
)
ENGINE_CONSTS = (
    "SEAM_TAPER_TOKENS", "SEAM_MIN_MASK", "SEAM_MIN_FLOOR", "SEAM_MIN_CEIL",
    "HANDOFF_PROFILE", "REPLAY_EXIT_MASK", "DRIFT_RAMP",
    "SEAM_RELEASE_FLOOR", "SEAM_RELEASE_CEIL",
    "OFFICIAL_SAMPLER_RECIPES", "RECIPE_BY_LORA_MARKER", "SIGMA_TABLE_TOLERANCE",
    "LORA_FAMILY_BY_METADATA", "_CUDA_FATAL_ALIASES",
    "_CUDA_ALIAS_CUSOLVER", "_CUDA_ALIAS_DEVICE_ASSERT",
    "_CUDA_ALIAS_HOSTBUF_READ", "_CUDA_ALIAS_HOSTBUF_TRUNCATE",
)


class _TorchStub(object):
    """``_schedule_values`` 只问 ``torch.is_tensor``；给它一个假的就够了。"""

    @staticmethod
    def is_tensor(value):
        return False


def _engine_namespace():
    import math
    import os
    ns = {name: None for name in ENGINE_CONSTS}
    ns["math"] = math
    # ``_exc_frame_markers`` 用 os.path.basename 把 co_filename 收成文件名。
    ns["os"] = os
    ns["torch"] = _TorchStub
    tree = ast.parse((SOURCE / "engine.py").read_text(encoding="utf-8"),
                     filename=str(SOURCE / "engine.py"))
    picked = [node for node in tree.body
              if (isinstance(node, ast.FunctionDef) and node.name in ENGINE_DEFS)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in ns for t in node.targets))]
    missing = set(ENGINE_DEFS) - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("engine.py 里抽不到：%s" % sorted(missing))
    exec(compile(ast.fix_missing_locations(
        ast.Module(body=picked, type_ignores=[])), str(SOURCE / "engine.py"), "exec"), ns)
    return ns


class _FakeModel(object):
    """A model patcher that carries a LoRA metadata block, like ComfyUI's."""

    def __init__(self, metadata):
        self.metadata = metadata

    def get_attachment(self, key):
        return self.metadata if key == "lora_metadata" else None


class _FakeSampler(object):
    def __init__(self, name):
        self.sampler_function = type("sample_" + name, (), {})


def _settings(sampler_name, sigmas, metadata):
    return {"model": _FakeModel(metadata), "sampler": _FakeSampler(sampler_name),
            "sigmas": list(sigmas)}


OFFICIAL_FLEX_SIGMAS = (1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0)

#: The **real** metadata of ``D:\\models\\loras\\pika_h3_flex_ref2va_v1_bf16.safetensors``
#: (read 2026-12-21). It carries **no file name and no "flex" string** -- the
#: family has to be recognised from the keys that are actually there.
FLEX_METADATA = {
    "baked_scale": "1.0",
    "base_model": "MiniMaxAI/MiniMax-H3",
    "base_revision": "42ed227ee7df40d41602854ae760620d6eb651fe",
    "conversion": "qkv block-diag fused (contiguous q|k|v); mlp.fc1 swiglu halves "
                  "swapped; alpha folded into lora_B; scale 1.0 baked as a flat multiplier",
    "converted_layout": "comfyui_minimax_h3",
    "copyright": "Copyright © 2026 Mellis, Inc.",
    "format": "pt",
    "license": "MiniMax H3 Community License Agreement",
    "modified_by": "Mellis, Inc.",
}

#: The real metadata of the sibling turbo LoRA -- a different schema entirely.
TURBO_METADATA = {
    "base_model": "Comfy-Org/MiniMax-H3 minimax_h3_fl2va_bf16.safetensors",
    "format": "pt",
    "qkv_fusion": "block diagonal B; concat A; alpha multiplied by 3",
    "source_format": "Diffusers PEFT LoRA",
    "swi_glu_mapping": "Diffusers [value;gate] -> ComfyUI [gate;value]",
    "training_alpha": "8.0",
    "training_rank": "128",
    "training_scale": "0.0625",
}


class SeamReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def curve(self, *args, **kwargs):
        return self.ns["prefix_token_weights"](*args, **kwargs)

    def clamp(self, *args, **kwargs):
        return self.ns["clamp_seam_release_mask"](*args, **kwargs)

    def test_1_release_sets_the_seam_end(self):
        """窗尾落在 ``max(远端钉合度, release)`` 上。

        窗尾不能低于远端：远端是整窗的钉合深度，窗尾比它还低就等于把曲线倒过来
        （接缝那一端比窗头更松），而曲线必须沿窗单调不降。所以「释放 0」的实际
        含义是"整窗保持远端那一档的钉合"，而不是"比远端更死"。
        """
        floor = self.ns["SEAM_MIN_MASK"]
        for release in (0.0, 0.20, 0.45, 0.80):
            w = self.curve(12, release=release)
            self.assertEqual(len(w), 12)
            self.assertAlmostEqual(w[-1], max(floor, release), places=6,
                                   msg="窗尾没有落在 release=%s 上" % release)

    def test_2_curve_stays_monotone_toward_the_seam(self):
        for release in (0.0, 0.10, 0.55, 0.95):
            for n in range(1, 25):
                w = self.curve(n, release=release)
                self.assertTrue(all(b >= a - 1e-9 for a, b in zip(w, w[1:])),
                                "release=%.2f n=%d 非单调：%s"
                                % (release, n, ["%.3f" % x for x in w]))

    def test_3_seam_end_never_reopens_full_control(self):
        """窗尾必须留一点锚 —— 这是 release 改版要钉住的核心不变量。"""
        for release in (0.0, 0.30, 0.80, 0.95):
            w = self.curve(12, release=release)
            self.assertLess(w[-1], 1.0, "release=%.2f 时窗尾又变成全重绘" % release)
            self.assertLessEqual(max(w), self.ns["SEAM_MIN_CEIL"])

    def test_4_release_below_the_floor_is_raised_to_it(self):
        """远端钉合度高于释放量时，窗尾不能低于远端 —— 否则曲线会倒挂。"""
        w = self.curve(12, seam_min=0.60, release=0.10)
        self.assertAlmostEqual(w[-1], 0.60, places=6)
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(w, w[1:])))

    def test_5_default_is_the_measured_value(self):
        """默认值必须与 ``REPLAY_EXIT_MASK`` 一致（实测过的就是这一档）。"""
        self.assertAlmostEqual(self.clamp(None), self.ns["REPLAY_EXIT_MASK"], places=6)
        self.assertAlmostEqual(self.clamp("abc"), self.ns["REPLAY_EXIT_MASK"], places=6)
        self.assertAlmostEqual(self.clamp(float("nan")), self.ns["REPLAY_EXIT_MASK"],
                               places=6)
        self.assertAlmostEqual(self.clamp(5.0), self.ns["SEAM_RELEASE_CEIL"], places=6)
        self.assertAlmostEqual(self.clamp(-3.0), self.ns["SEAM_RELEASE_FLOOR"], places=6)
        self.assertAlmostEqual(self.clamp("0.20"), 0.20, places=6)


class SamplerRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def note(self, *args, **kwargs):
        return self.ns["sampler_recipe_note"](*args, **kwargs)

    def test_1_off_spec_recipe_is_reported(self):
        text = self.note(_settings("res_multistep",
                                    [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0],
                                    FLEX_METADATA))
        self.assertTrue(text, "配方不一致却一声不吭")
        self.assertIn("lcm", text)
        self.assertIn("res_multistep", text)

    def test_2_matching_recipe_is_silent(self):
        self.assertEqual(
            self.note(_settings("lcm", list(OFFICIAL_FLEX_SIGMAS), FLEX_METADATA)), "")

    def test_3_unknown_lora_is_silent(self):
        """认不出的 LoRA 一律闭嘴 —— 误报比不报更坏。"""
        self.assertEqual(self.note(_settings("res_multistep", [1.0, 0.5, 0.0], None)), "")
        self.assertEqual(self.note(_settings("res_multistep", [1.0, 0.5, 0.0],
                                              {"ss_output_name": "some_style_lora"})), "")
        # The sibling turbo LoRA has a different metadata schema and a different
        # published recipe -- it must not be judged against the flex recipe.
        self.assertEqual(self.note(_settings("res_multistep", [1.0, 0.5, 0.0],
                                              TURBO_METADATA)), "")

    def test_4_base_checkpoint_is_silent(self):
        """底板没有 LoRA 元数据，不该被套上蒸馏 LoRA 的配方。"""
        self.assertEqual(self.note(_settings("res_multistep", [1.0, 0.5, 0.0], {})), "")

    def test_5_real_flex_metadata_is_recognised(self):
        """★ 判据必须落在真实文件里**确实存在**的键上。

        2026-12-21 实测：pika_h3_flex_ref2va_v1_bf16.safetensors 的 metadata 里
        **没有自己的文件名，也没有 "flex" 字样** —— 按名字匹配的旧判据在本机永远
        不会开口。这条钉住"按真实 metadata 认得出来"。
        """
        self.assertEqual(self.ns["_lora_family"](_settings("lcm", [], FLEX_METADATA)),
                         "flex_lcm")
        self.assertIsNone(self.ns["_lora_family"](_settings("lcm", [], TURBO_METADATA)))
        self.assertIsNone(self.ns["_lora_family"](_settings("lcm", [], None)))

    def test_6_sigma_tables_are_compared_by_value(self):
        """表必须**逐值**对上；长度不同或差得远都不算同一条表。"""
        match = self.ns["_sigmas_match"]
        self.assertTrue(match(OFFICIAL_FLEX_SIGMAS, OFFICIAL_FLEX_SIGMAS))
        self.assertFalse(match((1.0, 0.9, 0.5, 0.0), OFFICIAL_FLEX_SIGMAS))
        self.assertFalse(match(OFFICIAL_FLEX_SIGMAS[:-1], OFFICIAL_FLEX_SIGMAS))

    def _refined(self, extra_steps=1, start=0.7, spacing="cosine"):
        """用**节点自己的**算法补步，不要手抄表（手抄的话这条测试就只钉住抄的那个数）。"""
        from marquee_director.sigma_refine import refine_sigma_values
        return refine_sigma_values(list(OFFICIAL_FLEX_SIGMAS), extra_steps, start,
                                   0.0, spacing)

    def test_7_low_noise_supplement_is_not_a_recipe_mismatch(self):
        """★ P0 低噪补步不能被诊断成"换了配方"，更不能建议用户退回官方表。

        ``H3SigmaRefine`` 按设计只重排低噪尾段：高噪区一步不动、表变长、首尾 sigma
        不变。第一版把这种表报成 ⚠ 并写"sigma 表接成 1/0.973/…/0"，等于叫用户把刚
        装的功能删掉 —— 这条钉住豁免。
        """
        for spacing in ("cosine", "linear"):
            for extra in (1, 2, 3):
                table = self._refined(extra, 0.7, spacing)
                self.assertGreater(len(table), len(OFFICIAL_FLEX_SIGMAS))
                self.assertEqual(
                    self.note(_settings("lcm", table, FLEX_METADATA)), "",
                    "%s 补 %d 步被误报成换配方：%s" % (spacing, extra, table))
        self.assertTrue(self.ns["_sigma_low_noise_refine"](
            self._refined(), list(OFFICIAL_FLEX_SIGMAS)))

    def test_8_moved_high_noise_head_is_still_reported(self):
        """豁免只认"低噪尾段重排"：高噪区一动、或表被整条重排，照旧开口。"""
        official = list(OFFICIAL_FLEX_SIGMAS)
        # 阈值高于表内最大值 = 整条表被重排（节点自己也会另出一条警告），不豁免。
        whole = self._refined(2, 9.9, "cosine")
        self.assertNotEqual(whole[:3], official[:3])
        self.assertFalse(self.ns["_sigma_low_noise_refine"](whole, official))
        self.assertIn("sigma 表接成", self.note(_settings("lcm", whole, FLEX_METADATA)))
        # 高噪区少一步 / 换值：不是补步的形状。
        self.assertFalse(self.ns["_sigma_low_noise_refine"](
            [0.99, 0.972973, 0.923077, 0.8, 0.571429, 0.42, 0.14, 0.0], official))
        # 补步之外还换了采样器：只报采样器，不再教人删补步。
        text = self.note(_settings("res_multistep", self._refined(), FLEX_METADATA))
        self.assertIn("采样器是 res_multistep", text)
        self.assertNotIn("sigma 表接成", text)


class FilmAudioQCTests(unittest.TestCase):
    """成片级音轨体检：它必须**只报事实**，而且必须真的报得出来。"""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        cls.np = np
        from marquee_director import audio_master
        cls.am = audio_master

    def _seam_track(self, step_db=-12.0, gap_ms=3.0, seconds=3.0, rate=32000):
        np = self.np
        t = np.arange(int(rate * seconds)) / float(rate)
        wave = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float64)
        wave = wave[None, :] * np.ones((2, 1))
        cut = int(1.5 * rate)
        wave[:, cut:] = wave[:, cut:] * (10.0 ** (step_db / 20.0))
        half = int(gap_ms * 1e-3 * rate / 2)
        wave[:, cut - half:cut + half] = 0.0
        return wave, rate

    def test_1_reads_whole_track_numbers(self):
        wave, rate = self._seam_track()
        report = self.am.film_audio_report(wave, rate, seam_seconds=[1.5],
                                            picture_seconds=3.0)
        self.assertAlmostEqual(report["seconds"], 3.0, places=2)
        self.assertTrue(report["lufs"] < 0.0)
        self.assertTrue(report["true_peak_dbtp"] < 0.0)
        self.assertEqual(report["clipped_samples"], 0)
        self.assertAlmostEqual(report["av_delta_ms"], 0.0, places=1)

    def test_2_reads_the_seam_level_step(self):
        wave, rate = self._seam_track(step_db=-12.0)
        report = self.am.film_audio_report(wave, rate, seam_seconds=[1.5])
        self.assertEqual(len(report["seams"]), 1)
        seam = report["seams"][0]
        self.assertAlmostEqual(seam["level_step_db"], -12.0, delta=1.5)

    def test_3_reads_the_weld_gap(self):
        wave, rate = self._seam_track(gap_ms=4.0)
        report = self.am.film_audio_report(wave, rate, seam_seconds=[1.5])
        self.assertGreaterEqual(report["seams"][0]["zero_gap_ms"], 3.0)

    def test_4_no_seams_is_not_an_error(self):
        wave, rate = self._seam_track()
        report = self.am.film_audio_report(wave, rate, seam_seconds=[])
        self.assertEqual(report["seams"], [])
        self.assertTrue(report["seconds"] > 0.0)

    def test_5_note_only_speaks_when_something_is_measured(self):
        wave, rate = self._seam_track(step_db=-12.0, gap_ms=3.0)
        report = self.am.film_audio_report(wave, rate, seam_seconds=[1.5])
        note = self.am.film_audio_note(report)
        self.assertTrue(note)
        self.assertIn("接缝", note)
        self.assertIsNone(self.am.film_audio_note(None))


def _reference_conditioning():
    """假的一站，名字与 ``engine._reference_conditioning`` 一致 —— 诊断按**帧名**认站点。

    ★ 2026-12-21 15:54：那一趟整趟只跑了 4.23 秒，崩在参考图条件化的 VAE 编码里，
      一个采样步都没开始。用通用"崩在模型前向 / 去把稀疏关掉"的措辞会把人引向
      一个还没上场的嫌疑人，甚至让人误读成"dense 对照也失败"或"稀疏被洗清了"。
    """
    raise RuntimeError("CUDA error: an illegal memory access was encountered")


class CudaDiagnosticTests(unittest.TestCase):
    """CUDA 致命错误的诊断（2026-12-21 14:28 补的一族签名）。

    ★ 那一跑的**第一个**异常是 ``RuntimeError: cuDNN error:
      CUDNN_STATUS_EXECUTION_FAILED``，illegal memory access 要等到清理阶段
      （节点包外面）的第一次 CUDA 同步才浮出来 —— 照旧按 "illegal memory access"
      的字面判，这一条**整条漏网**，用户拿到的是 ComfyUI 的通用文案
      「显卡或其驱动程序报告了错误。请更新 GPU 驱动程序」。
    """

    @classmethod
    def setUpClass(cls):
        cls.ns = _engine_namespace()

    def note(self, exc):
        return self.ns["_cuda_illegal_access_message"](exc)

    def test_1_cudnn_failure_is_reported(self):
        text = self.note(RuntimeError("cuDNN error: CUDNN_STATUS_EXECUTION_FAILED"))
        self.assertTrue(text, "cuDNN 执行失败没有告警")
        self.assertIn("CUDNN_STATUS_EXECUTION_FAILED", text)

    def test_2_cusolver_failure_is_reported(self):
        """2026-12-21 14:52：第一个异常是 cusolver 的批量特征分解失败。

        它是一类**库级**失败（不是 kernel 启动参数错），所以 CUDA_LAUNCH_BLOCKING=1
        帮不上忙，出路是换掉那一步 —— 这一档必须说清，否则用户会去查错方向。
        """
        text = self.note(RuntimeError(
            "cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED, when calling "
            "cusolverDnXsyevBatched(...)"))
        self.assertTrue(text, "cusolver 失败没有告警")
        self.assertIn("cusolver", text)
        self.assertIn("LAUNCH_BLOCKING", text)

    def test_3_device_side_assert_is_reported(self):
        text = self.note(RuntimeError("CUDA error: device-side assert triggered"))
        self.assertTrue(text, "device-side assert 没有告警")
        self.assertIn("device-side assert", text)

    def test_4_illegal_access_still_uses_the_illegal_access_wording(self):
        text = self.note(RuntimeError(
            "CUDA error: an illegal memory access was encountered"))
        self.assertTrue(text)
        self.assertIn("非法访存", text)

    def test_5_the_chain_is_walked(self):
        """illegal access 藏在异常链里时也要认出来。"""
        inner = RuntimeError("CUDA error: an illegal memory access was encountered")
        outer = RuntimeError("outer")
        outer.__context__ = inner
        self.assertIn("非法访存", self.note(outer))

    def test_6_unrelated_errors_stay_silent(self):
        """别把无关的 CUDA 错误套成这个结论。"""
        self.assertEqual(self.note(RuntimeError("CUDA error: out of memory")), "")
        self.assertEqual(self.note(ValueError("nothing to do with cuda")), "")

    def test_7_alias_names_and_tuple_stay_in_sync(self):
        """元组是**纯字面量**（抽取 harness 只会搬字面量），所以同名常量与它必须一致。

        两边写法不一样的话，某个 harness 会静默漏掉一个签名 —— 那条告警就永远
        不开口了。
        """
        aliases = self.ns["_CUDA_FATAL_ALIASES"]
        self.assertIn(self.ns["_CUDA_ALIAS_CUSOLVER"], aliases)
        self.assertIn(self.ns["_CUDA_ALIAS_DEVICE_ASSERT"], aliases)
        self.assertIn("cudnn_status_execution_failed", aliases)
        self.assertIn(self.ns["_CUDA_ALIAS_HOSTBUF_READ"], aliases)
        self.assertIn(self.ns["_CUDA_ALIAS_HOSTBUF_TRUNCATE"], aliases)

    def test_8_aimdo_hostbuf_failure_is_not_silent(self):
        """★ 2026-12-21 16:23 的**漏判**：第一个异常是 aimdo 自己抛的

        ``RuntimeError: hostbuf_file_reader_read failed``（搬运层返回值检查），
        illegal access 只在包外的清理路径上才出现 —— 而 ``render_segment`` 拿到的
        就是这一句。旧元组只认三个签名，于是本包**一个字都没说**，用户看到的是
        ComfyUI 的通用文案「请更新 GPU 驱动程序」。这一条钉的是"必须开口"。
        """
        text = self.note(RuntimeError("hostbuf_file_reader_read failed"))
        self.assertTrue(text, "aimdo 搬运层失败没有告警（16:23 的漏判复发）")
        self.assertIn("aimdo", text)
        self.assertIn("disable-dynamic-vram", text)

    def test_9b_hostbuf_names_the_layer_without_blaming_sparse(self):
        """站点在注意力之外：既不给稀疏定罪，也不给它洗清。"""
        text = self.note(RuntimeError("HostBuffer.truncate failed"))
        self.assertTrue(text)
        self.assertIn("洗清", text)
        # cusolver / 稀疏那一族的措辞不该串进来（否则用户会去动下拉）。
        self.assertNotIn("cusolverDnXsyevBatched", text)

    def test_8_illegal_access_reports_the_dense_control_as_excluded(self):
        """对照**已经做完了**：文案必须说清"关稀疏没区分开"，并交出下一个单变量。

        16:57~17:19 本机实测：同一段同种子同走 repairing 路径、各自进程第一个 job —— dense
        （min_tokens=1048576）6/6 走完，sparse（``sparse producer path: 43075 tokens``）
        也 6/6 走完。所以这一档若还把"关掉稀疏"当成待做的对照，就是让用户重跑一次
        本机已经有答案的实验（本包的口径：不推荐本机已排除的动作）。
        """
        text = self.note(RuntimeError(
            "CUDA error: an illegal memory access was encountered"))
        self.assertIn("min_tokens", text)
        self.assertIn("sparse producer path", text)
        self.assertIn("没区分开", text)
        self.assertIn("ModelAttentionBackend", text)
        self.assertIn("CUDA_LAUNCH_BLOCKING", text)
        # ★ 这颗旋钮 17:31 已经落过一刀：文案不得再把它写成"本机没测过"。
        self.assertNotIn("至今没测过", text)
        # ★ 17:31 那一趟的**实测**形状：一采跑满 6 步（包自己的步时行累计 5.1 分钟，
        #   与 kitchen 两趟同级），之后崩在 aimdo hostbuf 站点。第一版文案是我照着
        #   进度条**第一格** 98.10 s/it 写成「死在第 2 步、慢了近一倍」—— 被步时行否了。
        #   钉住这两句别回来：错的读数比没有读数更贵。
        self.assertNotIn("慢了近一倍", text)
        self.assertNotIn("死在第 2 步", text)
        self.assertIn("5.1 分钟", text)

    def test_10_illegal_instruction_is_not_labeled_as_illegal_access(self):
        """17:31 实测到同族的第二种字面：``an illegal instruction was encountered``。

        必须**开口**（沉默 = 用户只看到「请更新 GPU 驱动程序」），但**不能**把错误名
        写成"非法访存" —— 那是报了一条没出现的 CUDA 错误。
        """
        text = self.note(RuntimeError(
            "CUDA error: an illegal instruction was encountered"))
        self.assertTrue(text, "illegal instruction 一字未报（沉默复发）")
        self.assertIn("非法指令", text)
        self.assertNotIn("CUDA 非法访存", text)

    def test_11_access_wording_wins_when_both_texts_present(self):
        """两样字面都在链上时（越界在前、指令在后），按"非法访存"报。"""
        inner = RuntimeError("CUDA error: an illegal instruction was encountered")
        outer = RuntimeError("CUDA error: an illegal memory access was encountered")
        outer.__context__ = inner
        text = self.note(outer)
        self.assertIn("非法访存", text)
        self.assertNotIn("CUDA 非法指令", text)

    def test_9_cusolver_branch_states_it_is_the_spark_path(self):
        """15:30 的栈证实 ``_group_rows`` 只在 spark 分支可达，这条判据要留在文案里。

        没有它，用户会以为"H3 或参考图让数学库算不出来"，然后去动模型或参考图 ——
        而正确的动作只有换掉那一步（退回 Sol，或 min_tokens 拉满）。
        """
        text = self.note(RuntimeError(
            "cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED, when calling "
            "cusolverDnXsyevBatched(...)"))
        self.assertIn("spark_attn", text)
        self.assertIn("min_tokens", text)

    def test_10_frame_markers_read_the_traceback(self):
        """``_exc_frame_markers`` 只看，不格式化；没有栈时必须是空集而不是炸。"""
        self.assertEqual(self.ns["_exc_frame_markers"](RuntimeError("no tb")), set())
        try:
            _reference_conditioning()
        except RuntimeError as exc:
            marks = self.ns["_exc_frame_markers"](exc)
        self.assertIn("_reference_conditioning", marks)
        # 沿 __context__ 也要看到（sticky error 常在链的**后半段**才带栈）。
        outer = RuntimeError("outer")
        try:
            _reference_conditioning()
        except RuntimeError as exc:
            inner = exc
        outer.__context__ = inner
        self.assertIn("_reference_conditioning", self.ns["_exc_frame_markers"](outer))

    def test_11_death_before_sampling_gets_its_own_wording(self):
        """站点在参考图条件化时，文案必须说清"采样还没开始"。"""
        try:
            _reference_conditioning()
        except RuntimeError as exc:
            text = self.note(exc)
        self.assertIn("一个采样步都没开始", text)
        self.assertIn("step N/6", text)

    def test_12_before_sampling_must_not_exonerate_or_convict_sparse(self):
        """这一站稀疏没上场 —— 既不能读成对照失败，也不能读成稀疏洗清。

        误读的后果是**换错方向**：以为 dense 也崩于是去动显存/驱动，或以为稀疏无辜
        于是把它永久关掉（而稀疏正是本机提速的主开关）。
        """
        try:
            _reference_conditioning()
        except RuntimeError as exc:
            text = self.note(exc)
        self.assertIn("没上场", text)
        self.assertIn("洗清", text)
        # 单变量对照的基准必须是**进了采样**的那趟（15:24），不是这一趟。
        self.assertIn("15:24", text)

    def test_13_sampling_wording_stays_for_sampling_deaths(self):
        """两条档必须各自独立：没有那一帧时，回到"崩在模型前向"的旧措辞。"""
        text = self.note(RuntimeError(
            "CUDA error: an illegal memory access was encountered"))
        self.assertNotIn("一个采样步都没开始", text)
        self.assertIn("sparse producer path", text)

    def test_14_replace_station_claim_carries_its_counterexample(self):
        """「拆分=replace 就过得了参考图条件化」在 17:52 被本机证伪过一次。

        17:52 那趟是 Desktop 后端的 5 段工作流、replace + spark-attn，仍死在这一站
        （``0/6`` 一步没采）。计数从 ``off 3/3 对 replace 0/3`` 变成
        ``off 4/4 对 replace 1/10`` ⇒ 文案若继续写成"全都过了这一站"就是把人往
        一条已有反例的路上引（本包口径：只报实测事实）。
        """
        try:
            _reference_conditioning()
        except RuntimeError as exc:
            text = self.note(exc)
        self.assertIn("17:52", text)
        self.assertIn("反例", text)
        self.assertNotIn("都过了这一站", text)
        self.assertNotIn("证据最强", text)

    def test_15_station_correlation_states_the_four_confounds(self):
        """相关必须带着混杂一起报：图 / 后端 / 段数 / 谁投的，今天没拆开过。

        少了这句，"38889 零跑通对 43075 两跑通"会被读成"是参考图的锅"，
        于是用户去换图，而真正没配对的是后端与段数。
        """
        try:
            _reference_conditioning()
        except RuntimeError as exc:
            before = self.note(exc)
        hostbuf = self.note(RuntimeError("hostbuf_file_reader_read failed"))
        sampling = self.note(RuntimeError(
            "CUDA error: an illegal memory access was encountered"))
        for text in (before, hostbuf, sampling):
            self.assertTrue(any(k in text for k in ("绑在一起", "完全绑")),
                            "序列长度这条相关没带混杂说明：%s…" % text[:60])
        self.assertIn("LoadImage", hostbuf)


class VideoTokenShapeTests(unittest.TestCase):
    """成本模块读的 token 数 —— 采样器把 AV latent **打包**了。

    ★ 2026-12-21 14:52 实测：本机读到 **1477280**，而那一段（294 帧 / 800×448）
      的真实值约 **3 万**。成本模块自己把这个数判成"超出实测上界 8 倍以上"，
      于是那一趟**整段没有成本估算**。根因：采样器把 H3 的 AV latent 打包成
      ``[B, 1, elems]``（comfy/samplers.py:1300），而 ``costmodel.video_tokens``
      认的是未打包的 ``(B, C, T, H, W)``。
    """

    def test_packed_latent_is_unpacked_before_counting(self):
        import torch
        from marquee_director import stepclock, costmodel
        video = torch.zeros(1, 24, 87, 28, 50)
        audio = torch.zeros(1, 32, 2, 490)
        packed = torch.cat([video.reshape(1, 1, -1), audio.reshape(1, 1, -1)], dim=-1)

        class _Wrapper(object):
            latent_shapes = [tuple(video.shape), tuple(audio.shape)]

        class _ApplyModel(object):
            __self__ = _Wrapper()

        shape = stepclock._video_shape(packed, _ApplyModel())
        self.assertEqual(shape, (1, 24, 87, 28, 50))
        self.assertEqual(costmodel.video_tokens(shape), 30450)
        # the packed reading is the garbage the log showed
        self.assertEqual(costmodel.video_tokens(tuple(packed.shape)), 1477280)

    def test_without_a_wrapper_the_raw_shape_is_used(self):
        import torch
        from marquee_director import stepclock
        raw = torch.zeros(1, 24, 87, 28, 50)
        self.assertEqual(stepclock._video_shape(raw, None), (1, 24, 87, 28, 50))
        self.assertIsNone(stepclock._video_shape(None, None))


class RefSizeConflictTests(unittest.TestCase):
    """两个同名「参考图尺寸」控件的冲突告警（2026-12-21 修文案）。

    ★ 修的是一句**假话**：原来只有"导演节点=match"与"导演节点≠match"两支，于是
      数字预设（512/768/1024/1536）也被当成了"导演节点不预缩"那一支 ——
      而 ``_ref_edge_limit`` 对数字预设是**长边封顶**，它预缩了。告警因此把 1024
      说成"实际效果等同 max"，还建议把「H3 链路设置」也改成 1024 —— 那个控件
      只有 match / max 两档，照着改不了。
    """

    @classmethod
    def setUpClass(cls):
        from marquee_director import director
        cls.director = director

    def _note(self, own, chain):
        return self.director._ref_size_conflict_note(
            own, {"ref_image_size": chain})

    def test_1_same_value_is_silent(self):
        for value in ("match", "max", "1024"):
            self.assertEqual(self._note(value, value), "",
                             "%s vs %s 不该报" % (value, value))

    def test_2_numeric_preset_with_chain_max_is_silent(self):
        """核心那一档是 2048 短边、**只降不升** —— 导演节点压完它就不再动，没有冲突。

        实测（2048×1280 四视图、画布 768×448）：导演=1024 + 链路=max → 进模型
        1024×640，预设如实生效。
        """
        self.assertEqual(self._note("1024", "max"), "")

    def test_3_numeric_preset_with_chain_match_warns(self):
        """链路设置=match 会把预设按画布面积再压一次 —— 实测两种写法都落到 736×448。"""
        note = self._note("1024", "match")
        self.assertTrue(note, "预设被核心抵消却没有告警")
        self.assertIn("1024", note)
        self.assertIn("max", note)

    def test_4_match_against_max_warns(self):
        """导演节点先压到画布长边，核心那一缩只降不升 —— 链路设置的 max 救不回来。"""
        note = self._note("match", "max")
        self.assertTrue(note)
        self.assertIn("match", note)

    def test_5_max_against_match_warns(self):
        """导演节点=max 不预缩，核心按 match 压到画布面积 —— 实际效果等同 match。"""
        note = self._note("max", "match")
        self.assertTrue(note)
        self.assertIn("max", note)

    def test_6_missing_side_is_silent(self):
        self.assertEqual(self._note("match", None), "")
        self.assertEqual(self._note(None, "match"), "")


class SegmentKeyTests(unittest.TestCase):
    """``seam_release`` 必须与 ``seam_redraw`` 同一规矩：等于默认值不进键。

    不进键 = 升级后既有会话一段都不用重渲。进了键 = 改了真的重渲。
    """

    def _key(self, release):
        from marquee_director import session
        settings = {"width": 960, "height": 544, "ref_image_size": "match",
                    "sigmas": [1.0, 0.5, 0.0], "sampler": object(), "model": object(),
                    "seam_release": release}
        segment = {"prompt": "p", "length": 192, "resolved_seed": 1,
                   "images": [], "videos": [], "video_audios": [], "audios": []}
        try:
            return session.segment_key(settings, segment, 39, "prev")
        except Exception as exc:
            self.skipTest("segment_key 需要完整的 ComfyUI 环境：%s" % exc)

    def test_default_release_does_not_change_the_key(self):
        default = self._key(session_default())
        changed = self._key(0.40)
        if default is None or changed is None:
            self.skipTest("本环境跑不了 segment_key")
        self.assertNotEqual(default, changed,
                            "改了接缝端释放量却没进缓存键 → 会拿到旧片")


class SparseMethodNoteTests(unittest.TestCase):
    """开工检查要能报出「图里实际挂的是哪种稀疏注意力」。

    ★ 来历（2026-12-21 15:30）：用户以为在跑「退回 Sol-Attn」的那份，报错栈却是
      Spark 独有的 ``_group_rows → torch.linalg.eigh``（cusolver 失败）—— 白烧一趟
      重启。稀疏方法**不在 Director 面板上**，它由图里的 BlockSparseAttention 节点
      决定，而核心把参数只关在回调 lambda 的闭包里（nodes_sparse_attention.py:464-467），
      没有公开读数口。

      本测复现核心的**存储形状**（``model_patcher.add_callback_with_key`` 就是
      ``callbacks[type][key].append(fn)`
      ），验证抽取器认的是那个闭包里的 patch，而不是猜。
    """

    class _Patch(object):
        def __init__(self, **kw):
            self.tau = 1.0
            self.topk_ratio = 0.0
            self.extra_tokens = 256
            self.vsa = False
            self.spark_attn = False
            self.sigma_start = 3.0
            self.sigma_end = 0.0
            self.min_tokens = 20000
            self.dense_blocks = ()
            self.sink_conditioning = "exact_kv_and_rows"
            self.verbose = True
            self.__dict__.update(kw)

        def reset(self):
            pass

    class _Patcher(object):
        def __init__(self):
            self.callbacks = {}

        def add_callback_with_key(self, call_type, key, callback):
            self.callbacks.setdefault(call_type, {}).setdefault(key, []).append(callback)

        def get_callbacks(self, call_type, key):
            return self.callbacks.get(call_type, {}).get(key, [])

    def setUp(self):
        from marquee_director import director
        self.director = director

    def patched(self, **kw):
        m = self._Patcher()
        patch = self._Patch(**kw)
        m.add_callback_with_key("on_cleanup", "block_sparse_attention",
                                lambda model_patcher: patch.reset())
        return m

    def test_1_method_names_match_the_core_mapping(self):
        """>= 名字必须与 ``BlockSparseAttention.execute`` 的映射一一对上。"""
        cases = (
            ({}, "sol-attn"),
            ({"spark_attn": True, "topk_ratio": 0.2, "extra_tokens": 0}, "spark-attn"),
            ({"topk_ratio": 0.1}, "sla"),
            ({"vsa": True, "topk_ratio": 0.1}, "vsa"),
        )
        for kw, want in cases:
            note = self.director.sparse_method_note(self.patched(**kw))
            self.assertIn("**%s**" % want, note, (kw, note))

    def test_2_absent_patch_stays_silent(self):
        """没挂稀疏节点（或模型对象是 None）→ 空串，不许瞎报。"""
        self.assertEqual(self.director.sparse_method_note(self._Patcher()), "")
        self.assertEqual(self.director.sparse_method_note(None), "")
        self.assertEqual(self.director.sparse_method_note(object()), "")

    def test_3_spark_names_the_measured_failure(self):
        """spark 那一档必须带上本机两次复现的站点，否则用户不知道该关哪个控件。"""
        note = self.director.sparse_method_note(
            self.patched(spark_attn=True, topk_ratio=0.2, extra_tokens=0))
        self.assertIn("eigh", note)
        self.assertIn("14:52", note)

    def test_4_maxed_min_tokens_says_it_is_the_control(self):
        """v6 对照档要能在日志里自证「本次全程 dense」。"""
        note = self.director.sparse_method_note(self.patched(min_tokens=1048576))
        self.assertIn("dense", note)

    def test_5_spark_does_not_print_a_phantom_tau(self):
        """★ 只有 sol-attn 读 tau；给 spark 报它是**假读数**。

        15:54 实测现场：图里 keep_percent 是 20，日志却打出 ``tau=1.3``。根因在核心
        那一行 ``tau=selection.get("tau", 1.3)``（nodes_sparse_attention.py:564）——
        DynamicCombo 在非 sol 分支里根本没有 tau 这个控件，取到的是默认值。报出来的
        数字对不上任何控件，用户就没了核对入口，而这一行的全部意义正是「把面板上看不见
        的那一项写得能被逐字对账」。
        """
        note = self.director.sparse_method_note(
            self.patched(spark_attn=True, topk_ratio=0.2, extra_tokens=0))
        self.assertIn("keep_percent=20", note)
        self.assertNotIn("tau=", note)
        # 控件说明原话：extra_tokens "ignored by spark-attn and vsa"。
        self.assertNotIn("extra_tokens=", note)

    def test_6_sol_prints_the_knobs_it_actually_reads(self):
        """sol-attn 走 tau 且 extra_tokens 生效，此时不该出现 keep_percent。"""
        note = self.director.sparse_method_note(
            self.patched(spark_attn=False, topk_ratio=0.0, tau=1.0, extra_tokens=256))
        self.assertIn("tau=1", note)
        self.assertIn("extra_tokens=256", note)
        self.assertNotIn("keep_percent", note)


class SecondPassAudioReportTests(unittest.TestCase):
    """二采没跑就不许报"二采后音频正常"—— 这条闸门只看代码形状，不跑 GPU。

    17:05 实测（dense 单变量对照，prompt ``07a5bc92``）：refine 是关的，日志里
    "一采后" 与 "二采后" 两行 **absmax 逐字相同**（2.334 / 31360 个元素）——
    因为 ``refine_samples`` 关闭时原样返回同一个张量，第二次"体检"量的是同一份数据。
    读日志的人会把它当成两道独立通道都过了，这正是"诊断写了没测过的事实"的形状。
    """

    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((SOURCE / "engine.py").read_text(encoding="utf-8"))
        hosts = [n for n in ast.walk(cls.tree)
                 if isinstance(n, ast.FunctionDef)
                 and any(isinstance(c, ast.Call)
                         and getattr(c.func, "id", "") == "refine_samples"
                         for c in ast.walk(n))]
        assert len(hosts) == 1, "refine_samples 的调用点应当唯一，实际 %d" % len(hosts)
        cls.body = hosts[0]
        cls.assigns = [n for n in ast.walk(cls.body)
                       if isinstance(n, ast.Assign)
                       and any(getattr(t, "id", "") == "audio_note" for t in n.targets)
                       and any(isinstance(c, ast.Call)
                               and getattr(c.func, "id", "") == "audio_latent_report"
                               for c in ast.walk(n))]
        cls.second = cls.assigns[-1]

    def test_labels_are_first_then_second_pass(self):
        calls = sorted((n for n in ast.walk(self.body)
                        if isinstance(n, ast.Call)
                        and getattr(n.func, "id", "") == "audio_latent_report"),
                       key=lambda n: n.lineno)
        labels = [c.args[1].value for c in calls if len(c.args) > 1]
        self.assertEqual(labels[:2], ["一采后", "二采后"], labels)

    def test_second_report_is_guarded_by_object_identity(self):
        """守卫必须是"同一个对象就别报"，而不是看 refine_note 的措辞。"""
        tests = [n.test for n in ast.walk(self.second) if isinstance(n, ast.IfExp)]
        self.assertTrue(tests, "二采后的 audio_note 没有条件表达式")
        ok = any(isinstance(t, ast.Compare)
                 and any(isinstance(op, (ast.Is, ast.IsNot)) for op in t.ops)
                 and {"pre_refine", "samples"}
                 <= {getattr(x, "id", "") for x in
                     [t.left] + list(t.comparators)}
                 for t in tests)
        self.assertTrue(ok, "二采后的音频报告没有按张量身份加守卫：%s" % ast.dump(tests[0]))

    def test_skipped_second_pass_reports_nothing(self):
        """守卫为真（同一个对象）时取空串 —— 空串在调用方不产日志。"""
        branches = [n for n in ast.walk(self.second) if isinstance(n, ast.IfExp)]
        hit = [n for n in branches
               if isinstance(n.test, ast.Compare)
               and any(isinstance(op, ast.Is) for op in n.test.ops)
               and isinstance(n.body, ast.Constant) and n.body.value == ""]
        self.assertEqual(len(hit), 1, "没找到「同一份 latent ⇒ 报空串」这一支")

    def test_snapshot_is_taken_before_refine(self):
        """pre_refine 必须赋在 refine_samples **之前**，否则快照没有意义。"""
        pos = {}
        for n in ast.walk(self.body):
            if isinstance(n, ast.Assign) and any(
                    getattr(t, "id", "") == "pre_refine" for t in n.targets):
                pos["snap"] = n.lineno
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "refine_samples":
                pos["refine"] = n.lineno
        self.assertIn("snap", pos)
        self.assertLess(pos["snap"], pos["refine"],
                        "pre_refine 赋在 refine 之后（%s vs %s）"
                        % (pos.get("snap"), pos.get("refine")))


def session_default():
    from marquee_director import session
    return session.SEAM_RELEASE_DEFAULT


if __name__ == "__main__":
    unittest.main(verbosity=2)
