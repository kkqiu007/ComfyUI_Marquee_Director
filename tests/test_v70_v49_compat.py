# -*- coding: utf-8 -*-
"""v0.49.x 兼容性回归：上游新增的清理/内存接口必须真的被本包接上。

每一条都对应一个"上游换了实现、本包静默停在老口径"的实测风险：

1. **异步搬运流没同步**：v0.49.3 新增 ``reset_cast_buffers()``，一次同步所有
   offload stream、清掉 aimdo 的 16 GB cast buffer 预留与跨段状态。本包原来的
   ``reclaim_ram()`` 只做 pinned 释放 + unload，一次都没调它 —— 12-21 那次
   ``CUDA error: an illegal memory access`` 就报在同步点上。
2. **预取门控撒谎**：``te_prefetch`` 只把 flag 打开，而上游 ``make_prefetch_queue``
   第一道门是 ``NUM_STREAMS == 0`` —— 启动参数带 ``--disable-async-offload`` 时
   队列根本不建。日志说"已恢复 flag"、实际没有预取，用户查不到原因。
3. **物理内存口径**：上游 ``comfy.system_memory`` 认 cgroup v1/v2 限额，本包
   手写的 ``/proc/meminfo`` 版本不认 —— 容器里"物理内存还很多"是假的。
4. **上游 MLP 分块不能被本包覆盖**：上游在 DiTBlock 上按 token 数把 MLP 拆两半
   降峰值显存（fb589eb5）。本包一旦给 DiTBlock.forward 打补丁，这份免费优化
   就没了 —— 用源码扫描钉住。

跑法（ComfyUI 的解释器，离线，不需要 GPU）::

    python tests/test_v70_v49_compat.py
"""
import importlib
import os
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
for _path in (str(ROOT), str(ROOT.parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _load_vram():
    return importlib.import_module("marquee_director.h3.vram")


class _FakeMM(types.ModuleType):
    """够 vram.py 用的最小 comfy.model_management 替身。"""

    def __init__(self, **attrs):
        super().__init__("comfy.model_management")
        self.NUM_STREAMS = 2
        self.calls = []
        for key, value in attrs.items():
            setattr(self, key, value)

    def reset_cast_buffers(self):
        self.calls.append("reset_cast_buffers")

    def cleanup_models_gc(self):
        self.calls.append("cleanup_models_gc")

    def unload_all_models(self):
        self.calls.append("unload_all_models")

    def soft_empty_cache(self):
        self.calls.append("soft_empty_cache")


def _install_mm(mm):
    comfy = sys.modules.setdefault("comfy", types.ModuleType("comfy"))
    comfy.model_management = mm
    sys.modules["comfy.model_management"] = mm
    return mock.patch.dict(sys.modules, {"comfy": comfy,
                                         "comfy.model_management": mm})


class TestResetCastBuffers(unittest.TestCase):
    def test_upstream_call_is_made_and_reported(self):
        vram = _load_vram()
        mm = _FakeMM()
        with _install_mm(mm):
            self.assertTrue(vram.reset_cast_state())
        self.assertIn("reset_cast_buffers", mm.calls)

    def test_old_core_without_function_degrades_silently(self):
        vram = _load_vram()
        mm = _FakeMM()
        # 实例属性遮住类方法，模拟"老核心根本没有这个函数"。
        mm.reset_cast_buffers = None
        with _install_mm(mm):
            self.assertFalse(vram.reset_cast_state())

    def test_upstream_exception_does_not_escape(self):
        vram = _load_vram()
        mm = _FakeMM()
        mm.reset_cast_buffers = mock.Mock(side_effect=AttributeError("state"))
        with _install_mm(mm):
            self.assertFalse(vram.reset_cast_state())

    def test_reclaim_ram_only_resets_when_asked(self):
        """默认路径逐比特不变；只有 reset_casts=True 才多这一步。"""
        vram = _load_vram()
        mm = _FakeMM()
        with _install_mm(mm):
            report = vram.reclaim_ram()
            self.assertFalse(report["casts_reset"])
            self.assertNotIn("reset_cast_buffers", mm.calls)
            mm.calls.clear()
            report = vram.reclaim_ram(reset_casts=True)
            self.assertTrue(report["casts_reset"])
            self.assertIn("reset_cast_buffers", mm.calls)
        # ★ 承重顺序：必须在 unload_all_models 之前（上游要遍历 current_loaded_models）
        self.assertLess(mm.calls.index("reset_cast_buffers"),
                        mm.calls.index("unload_all_models"))


class TestPrefetchGate(unittest.TestCase):
    def test_zero_streams_means_no_prefetch_queue(self):
        vram = _load_vram()
        mm = _FakeMM(NUM_STREAMS=0)
        with _install_mm(mm):
            self.assertIs(vram.prefetch_gate_state(), False)
            self.assertIn("不生效", vram.prefetch_gate_note())

    def test_nonzero_streams_means_normal(self):
        vram = _load_vram()
        mm = _FakeMM(NUM_STREAMS=2)
        with _install_mm(mm):
            self.assertIs(vram.prefetch_gate_state(), True)
            self.assertEqual(vram.prefetch_gate_note(), "")


class TestUpstreamMemoryApi(unittest.TestCase):
    def test_upstream_value_wins(self):
        vram = _load_vram()
        sysm = types.ModuleType("comfy.system_memory")
        sysm.virtual_memory_available = lambda: 123456789
        comfy = sys.modules.setdefault("comfy", types.ModuleType("comfy"))
        comfy.system_memory = sysm
        with mock.patch.dict(sys.modules, {"comfy": comfy,
                                           "comfy.system_memory": sysm}):
            self.assertEqual(vram._upstream_free_ram_bytes(), 123456789)
            self.assertEqual(vram.free_ram_bytes(), 123456789)

    def test_missing_upstream_falls_back(self):
        vram = _load_vram()
        comfy = sys.modules.setdefault("comfy", types.ModuleType("comfy"))
        if hasattr(comfy, "system_memory"):
            del comfy.system_memory
        with mock.patch.dict(sys.modules, {"comfy.system_memory": None}):
            self.assertIsNone(vram._upstream_free_ram_bytes())
        # 自带实现仍然可用（本机 Windows 有 GlobalMemoryStatusEx）
        self.assertIsInstance(vram.free_ram_bytes(), int)


class TestIllegalAccessDiagnosis(unittest.TestCase):
    """诊断文字的回归：锁**语义**，不锁措辞。

    2026-12-21 那一版诊断把死路当解药推（让人去加 --disable-async-offload、
    去调页面文件），还把根因点名成"cast_modules_with_vbar" —— 12:44 那一跑把
    异步搬运流整个关掉、照样崩在同一个位置，把那个根因证伪了。所以两条都要
    钉死：**不推开关、不点根因**。
    """

    def test_illegal_access_gets_actionable_message(self):
        engine = importlib.import_module("marquee_director.engine")
        msg = engine._cuda_illegal_access_message(
            RuntimeError("CUDA error: an illegal memory access was encountered"))
        # 报错帧只是第一个同步点 —— 这条是整个诊断的立论
        self.assertIn("同步点", msg)
        # 明确不能重试、必须重启
        self.assertIn("重启", msg)
        self.assertIn("重试无效", msg)
        # 下一步要给出能把错钉死的那一步
        self.assertIn("CUDA_LAUNCH_BLOCKING=1", msg)

    def test_illegal_access_names_no_root_cause(self):
        """根因没定论 —— 诊断里不得点名任何未经证实的越界位置。"""
        engine = importlib.import_module("marquee_director.engine")
        msg = engine._cuda_illegal_access_message(
            RuntimeError("CUDA error: an illegal memory access was encountered"))
        for banned in ("cast_modules_with_vbar", "VBAR", "requantize_from_float"):
            self.assertNotIn(banned, msg)

    def test_illegal_access_recommends_no_switch(self):
        """开关与页面文件这两条路本机都排除过 —— 不能再推。"""
        engine = importlib.import_module("marquee_director.engine")
        msg = engine._cuda_illegal_access_message(
            RuntimeError("CUDA error: an illegal memory access was encountered"))
        self.assertNotIn("--disable-async-offload", msg)
        self.assertNotIn("页面文件", msg)

    def test_unrelated_cuda_error_is_not_misdiagnosed(self):
        engine = importlib.import_module("marquee_director.engine")
        self.assertEqual(engine._cuda_illegal_access_message(
            RuntimeError("CUDA out of memory")), "")
        self.assertEqual(engine._cuda_illegal_access_message(
            RuntimeError("some other error")), "")


class TestMlpChunkGuard(unittest.TestCase):
    def test_pack_does_not_shadow_ditblock_forward(self):
        """上游 MLP 分块是白捡的降显存优化，本包不能把它顶掉。"""
        src = (SOURCE / "engine.py").read_text(encoding="utf-8")
        src += (SOURCE / "nodes.py").read_text(encoding="utf-8")
        for bad in ("DiTBlock.forward =", "DiTBlock.forward=",
                    'setattr(DiTBlock, "forward"'):
            self.assertNotIn(bad, src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
