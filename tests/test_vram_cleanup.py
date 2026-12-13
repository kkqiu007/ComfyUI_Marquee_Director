# -*- coding: utf-8 -*-
"""2026-10-14 回归：段间 VRAM 清理补齐 prefetch 队列（借鉴
ComfyUI_MiniMaxH3_Director/director/vram_cleanup.py 的 cleanup_segment_vram）。

上游与本包的段间清理序列此前只差一项：``comfy.model_prefetch.
cleanup_prefetch_queues()``。节点自己的 finally 只清一次队列，而 Director
在**一次执行内循环每一段**（且每段都要再过 26 GB 文本编码器），队列不清
会让后续段的权重读取退化成同步 host-to-device 拷贝。

守九条：
  ① ``free_between_segments(False)``（默认路径）也清队列 —— 段间清理不只
     发生在"要卸载"的时候；
  ② ``unload_models=True`` 真卸载路径：unload_all_models → cleanup_models →
     清队列 → soft_empty_cache，一步不少；
  ③ 内存护栏路径（可用内存装不下重装）仍清队列，且**不调 cleanup_models**
     （权重留在 RAM 是本包 8GB 机器的保命设计，不能被"改进"破坏）；
  ④ 提交轴（页面文件）单独不够时护栏也要拦住 —— 物理内存看着还有 15 GB 而
     提交只剩 9 GB，正是 2026-12-05 UNETLoader 上 os error 1455 的那一格；
  ⑤ ``vram.headroom_bytes``：两轴取小，单轴缺失退回另一轴，全缺返回 None；
  ⑥ Linux 的 CommitLimit 只在 overcommit_memory=2 下作数，启发式模式必须让位；
  ⑦ OOM 重试路径清队列（engine.render_segment 的 except 分支），helper 在
     拿不到 comfy.model_prefetch 时静默 False，不炸链路。
  ⑧（第 7 轮）显存那一轴的**读数与预警**：可用显存低于下限时，真渲染分支开跑前
     打一行点名 MB 数；够、或读不到 → 静默。缓存命中分支不打（复用不占显存）。
  ⑨ ``free_vram_bytes`` 容错：核心没这个符号 / 抛异常 / 返回垃圾一律 ``None``，
     而且 ``None`` 不许被当成 0 MB —— 那会让每段都报一条假警报。

跑法（必须用 ComfyUI 的 venv，engine 依赖 comfy）：
    <ComfyUI>/.venv/Scripts/python.exe tests/test_vram_cleanup.py
"""
import os
import sys
from unittest import mock

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PKG))
sys.path.insert(0, PKG)

import comfy.model_management as mm                                  # noqa: E402
import comfy.model_prefetch as mp                                    # noqa: E402

from marquee_director import engine                                   # noqa: E402
from marquee_director.h3 import vram                                  # noqa: E402
from marquee_director.h3.vram import clear_prefetch_queues            # noqa: E402

#: ⑨ 用：显存预警的**调用点**在 nodes 的段循环里，不在 helper 里 —— 只测 helper
#: 测不到"这段到底开渲前有没有读过一眼显存"。
NODES_SRC = open(os.path.join(PKG, "marquee_director", "nodes.py"),
                 encoding="utf-8").read()


class _FakeSlot(object):
    """current_loaded_models 里的一条假 LoadedModel。"""

    def __init__(self, memory):
        self.model_memory = memory
        self._dead = False

    def is_dead(self):
        return self._dead


def _patch_mm():
    """把 engine 用到的 mm 函数全部换成 recorder，避免碰真显存/真队列。"""
    calls = []

    def rec(name):
        def fn(*a, **kw):
            calls.append(name)
            return None
        return fn

    patches = [
        mock.patch.object(mm, "cleanup_models_gc", rec("cleanup_models_gc")),
        mock.patch.object(mm, "unload_all_models", rec("unload_all_models")),
        mock.patch.object(mm, "cleanup_models", rec("cleanup_models")),
        mock.patch.object(mm, "soft_empty_cache", rec("soft_empty_cache")),
    ]
    return calls, patches


def _run(patches):
    for p in patches:
        p.start()
    try:
        pass
    finally:
        pass


def _stop(patches):
    for p in patches:
        p.stop()


def test_default_path_clears_queue():
    """① unload_models=False：仍清 prefetch 队列，不动卸载类函数。"""
    calls, patches = _patch_mm()
    with mock.patch.object(mp, "cleanup_prefetch_queues",
                           side_effect=lambda: calls.append("prefetch")) as q:
        _run(patches)
        try:
            engine.free_between_segments(False)
        finally:
            _stop(patches)
    assert q.call_count == 1, "默认段间清理也必须清 prefetch 队列"
    assert "unload_all_models" not in calls
    assert "cleanup_models" not in calls
    assert calls[-1] == "soft_empty_cache"
    print("PASS ① 默认路径清队列、不卸载")


def test_full_unload_sequence():
    """② unload_models=True（内存充足）：完整序列含清队列。"""
    calls, patches = _patch_mm()
    with mock.patch.object(mp, "cleanup_prefetch_queues",
                           side_effect=lambda: calls.append("prefetch")) as q:
        with mock.patch.object(mm, "current_loaded_models", []):
            # 2026-12-05 起护栏读的是 headroom_bytes()（物理/提交两轴取小），
            # 不再只读 free_ram_bytes()：os error 1455 崩的是提交轴，只看物理轴
            # 会乐观 6 GB。同一轴口的回归见本文件 ④⑤⑥。
            with mock.patch.object(engine, "headroom_bytes", return_value=64 << 30):
                _run(patches)
                try:
                    engine.free_between_segments(True)
                finally:
                    _stop(patches)
    assert q.call_count == 1, "整条 unload 路径清一次即可（函数末尾收尾）"
    assert "cleanup_models" in calls and "prefetch" in calls
    assert calls.index("prefetch") > calls.index("cleanup_models")
    assert calls[-2:] == ["prefetch", "soft_empty_cache"], calls[-4:]
    print("PASS ② 真卸载序列：unload → cleanup_models → … → 队列 → soft_empty_cache")


def test_ram_guard_still_clears_queue():
    """③ 内存护栏：不清 weight（不调 cleanup_models）但队列照清。"""
    calls, patches = _patch_mm()
    slot = _FakeSlot(memory=(20 << 30) + (26 << 30))     # 本包权重 ≈ 49GB
    with mock.patch.object(mp, "cleanup_prefetch_queues",
                           side_effect=lambda: calls.append("prefetch")) as q:
        with mock.patch.object(mm, "current_loaded_models", [slot]):
            with mock.patch.object(engine, "headroom_bytes", return_value=8 << 30):
                _run(patches)
                try:
                    engine.free_between_segments(True)
                finally:
                    _stop(patches)
    assert q.call_count == 1, "护栏路径也要清队列"
    assert "cleanup_models" not in calls, "护栏路径绝不丢 RAM 里的权重"
    assert "unload_all_models" in calls, "护栏路径只退显存"
    print("PASS ③ 内存护栏：只退显存、保权重、队列照清")


def test_commit_axis_gates_even_when_ram_looks_free():
    """④ 物理内存够、提交内存不够 —— 护栏必须拦住（os error 1455 那一类）。

    2026-12-05 的实测就是这一格：同一刻 AvailPhys 15.3 GB / AvailPageFile 9.3 GB，
    而链上权重合计 47.6 GB。以前护栏只看 AvailPhys，会说"装得下"。
    """
    calls, patches = _patch_mm()
    slot = _FakeSlot(memory=(20 << 30) + (26 << 30))
    with mock.patch.object(mp, "cleanup_prefetch_queues",
                           side_effect=lambda: calls.append("prefetch")):
        with mock.patch.object(mm, "current_loaded_models", [slot]):
            with mock.patch.object(engine, "free_ram_bytes",
                                   return_value=int(15.3 * 2 ** 30)):
                with mock.patch.object(engine, "free_commit_bytes",
                                       return_value=int(9.3 * 2 ** 30)):
                    with mock.patch.object(engine, "headroom_bytes",
                                           return_value=int(9.3 * 2 ** 30)):
                        _run(patches)
                        try:
                            engine.free_between_segments(True)
                        finally:
                            _stop(patches)
    assert "cleanup_models" not in calls, "提交轴不够时不许把权重丢回磁盘"
    assert "unload_all_models" in calls, "显存该退还是得退"
    print("PASS ④ 提交轴（页面文件）单独就能触发护栏")


def test_headroom_takes_the_smaller_axis():
    """⑤ vram.headroom_bytes：两轴取小；单轴缺失用另一轴；全缺 → None。"""
    from marquee_director.h3 import vram

    with mock.patch.object(vram, "free_ram_bytes", return_value=16 << 30):
        with mock.patch.object(vram, "free_commit_bytes", return_value=9 << 30):
            assert vram.headroom_bytes() == 9 << 30
        with mock.patch.object(vram, "free_commit_bytes", return_value=None):
            assert vram.headroom_bytes() == 16 << 30, "取不到提交轴要退回物理轴"
    with mock.patch.object(vram, "free_ram_bytes", return_value=None):
        with mock.patch.object(vram, "free_commit_bytes", return_value=None):
            assert vram.headroom_bytes() is None, "两轴都没有 = 没数据，不是 0"
    assert vram.commit_axis_is_binding(16 << 30, 9 << 30) is True
    assert vram.commit_axis_is_binding(9 << 30, 16 << 30) is False
    assert vram.commit_axis_is_binding(9 << 30, None) is False
    print("PASS ⑤ headroom 取小、缺轴退回、全缺给 None")


def test_linux_commit_axis_only_binds_in_strict_mode():
    """⑥ Linux 的 CommitLimit 只在 overcommit=2 时作数，启发式模式下必须让位。

    否则启发式模式（默认 0）的机器会把本来安全的卸载判成不安全 —— 方向反了。
    """
    from marquee_director.h3.vram import parse_commit_limit

    text = "CommitLimit:  62591836 kB\nCommitted_AS: 50000000 kB\n"
    assert abs(parse_commit_limit(text, 2) / 2 ** 30 - 12.0) < 0.01
    assert parse_commit_limit(text, 0) is None
    assert parse_commit_limit(text, 1) is None
    assert parse_commit_limit(text, "x") is None
    assert parse_commit_limit("SwapCached: 0 kB\n", 2) is None
    assert parse_commit_limit("CommitLimit: 1000 kB\nCommitted_AS: 900000 kB\n", 2) == 0
    print("PASS ⑥ 提交轴只在严格模式下作数，缺字段返回 None，负数夹到 0")


def test_helper_is_exception_safe():
    """⑦ helper：异常/缺函数 → False，不向上炸。"""
    real = mp.cleanup_prefetch_queues
    try:
        with mock.patch.object(mp, "cleanup_prefetch_queues",
                               side_effect=RuntimeError("boom")):
            assert clear_prefetch_queues() is False
        with mock.patch.object(mp, "cleanup_prefetch_queues",
                               side_effect=lambda: None):
            assert clear_prefetch_queues() is True
        # 彻底没有该入口（老版本 ComfyUI）：静默 False
        saved = mp.__dict__.pop("cleanup_prefetch_queues")
        try:
            assert clear_prefetch_queues() is False
        finally:
            mp.cleanup_prefetch_queues = saved
    finally:
        mp.cleanup_prefetch_queues = real
    print("PASS ⑦ helper 容错：异常/缺入口均静默 False")


def test_vram_pressure_line_names_the_number():
    """⑧ 显存压力判定：够 → 静默；紧张 → 点名数字；**读不到 → 静默**（不是 0）。"""
    gb = 2 ** 30
    assert vram.vram_pressure_line(None) is None, "没测到不能报「显存不足」"
    assert vram.vram_pressure_line(4 * gb) is None
    line = vram.vram_pressure_line(303 * 2 ** 20)
    assert line and "303 MB" in line, line
    assert "不报 OOM" in line, "文案要把「日志不动」说在前面，不是留给人猜"
    # 下限可调；0 = 关掉预警。写成 ``if not floor_gb`` 会让 0 当成"没设"，
    # 于是"我明确关了"又变成每段刷一行（同 zero_valued_knobs 那条纪律）。
    assert vram.vram_pressure_line(303 * 2 ** 20, floor_gb=0.0) is None
    assert vram.vram_pressure_line(303 * 2 ** 20, floor_gb=2.0) is not None
    assert vram.vram_pressure_line("nonsense") is None
    print("PASS ⑧ 显存压力文案：够/读不到均静默，紧张时点名 MB 数")


def test_free_vram_readout_is_exception_safe():
    """⑨ 可用显存读数：核心没这个入口 / 抛异常 / 返回垃圾 → None，绝不抛。"""
    vram._VRAM_READ_WARNED[:] = []
    try:
        with mock.patch.object(mm, "get_free_memory", return_value=303 * 2 ** 20):
            assert vram.free_vram_bytes() == 303 * 2 ** 20
        with mock.patch.object(mm, "get_free_memory",
                               side_effect=RuntimeError("no driver")):
            assert vram.free_vram_bytes() is None, "探测失败 ≠ 0 MB 可用"
        with mock.patch.object(mm, "get_free_memory", return_value="later"):
            assert vram.free_vram_bytes() is None
        # 整个核心没有这个符号：按"没测到"，不外抛
        saved = mm.__dict__.pop("get_free_memory")
        try:
            assert vram.free_vram_bytes() is None
        finally:
            mm.get_free_memory = saved
        # note = 读数 + 判定 + 旋钮，任何一路都不该把异常递给段循环
        vram._VRAM_READ_WARNED[:] = []
        with mock.patch.object(mm, "get_free_memory", return_value=303 * 2 ** 20):
            with mock.patch.dict(os.environ, {"MARQUEE_VRAM_PRESSURE_GB": "3"}):
                assert vram.vram_pressure_note() is not None
            with mock.patch.dict(os.environ, {"MARQUEE_VRAM_PRESSURE_GB": "0"}):
                assert vram.vram_pressure_note() is None
        with mock.patch.object(mm, "get_free_memory",
                               side_effect=RuntimeError("no driver")):
            assert vram.vram_pressure_note() is None
        assert "_vram_note = vram_pressure_note()" in NODES_SRC, \
            "调用点被删了：显存被占满时又会退成「渲染特别慢」的哑案"
    finally:
        vram._VRAM_READ_WARNED[:] = []
    print("PASS ⑨ 显存读数容错 + 调用点在 nodes 里")


if __name__ == "__main__":
    test_default_path_clears_queue()
    test_full_unload_sequence()
    test_ram_guard_still_clears_queue()
    test_commit_axis_gates_even_when_ram_looks_free()
    test_headroom_takes_the_smaller_axis()
    test_linux_commit_axis_only_binds_in_strict_mode()
    test_helper_is_exception_safe()
    test_vram_pressure_line_names_the_number()
    test_free_vram_readout_is_exception_safe()
    print("\n全部通过：prefetch 队列清理已进段间清理的全部路径；内存护栏看两轴，"
          "显存那轴的读数与预警也在线。")
