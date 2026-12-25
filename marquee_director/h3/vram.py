# -*- coding: utf-8 -*-
"""显存 / 内存簿记（T2）。

与核心内部结构对话的那几个函数都必须"探测不到就当没有"：本包跑在会被
Desktop 自动更新覆盖的核心上，符号缺失时应当降级，不是崩。读数函数
（:func:`free_ram_bytes` / :func:`free_commit_bytes`）同理，取不到一律 ``None``。

★ 调用顺序是承重的，写在 ``engine`` / ``nodes`` 的清理点而不是这里：
``gc.collect()`` → ``cleanup_models_gc()`` → :func:`evict_dead_loaded_models` →
``unload_all_models()``。死槽必须先清，否则后面的卸载碰不到它们（VRAM-02）。
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional

from ..core.env import env_float
from ..core.log import warn

#: 段间清理每段都跑，同一类异常只出声一次（不是每段刷一行）。
_EVICT_WARNED = set()
_PREFETCH_WARNED = set()


def evict_dead_loaded_models() -> int:
    """弹掉 ``free_memory`` 永远也清不掉的 Comfy ``LoadedModel`` 槽位。

    ``is_dead()`` 意味着 ModelPatcher 的弱引用已经没了、但共享的 MiniMaxH3 module 还
    活着（graph MODEL / Sage 造出的环）。这些槽会先打一行
    ``Potential memory leak detected with model MiniMaxH3``，然后**一直躺在**
    ``current_loaded_models`` 里，让后续所有卸载都绕开它们。

    这不是好看与否的问题：每个残留槽都把一份模型权重钉在内存里。本包是 ~49 GB 权重
    对 ~40 GB 物理内存，一段留一个够不着的槽就足以把长链推进换页 —— 症状是第 N 段的
    文本编码从 ~70 s 跳到 5–12 分钟，而显卡全程闲着。
    驱逐槽位**不搬权重**，只是把卸载的记账恢复成真相。

    住在这一层（而不是 ``director``）是为了让 ``engine`` 也能调它 —— 从 ``engine``
    导入 ``director`` 就是环。
    """
    try:
        import comfy.model_management as mm
    except Exception:
        return 0
    models = getattr(mm, "current_loaded_models", None)
    if not models:
        return 0
    evicted = 0
    # ★ 2026-12-05（第 7 轮）：``except Exception: continue`` 让"核心把 is_dead 改名了"
    #   和"确实没有死槽"在返回值上一模一样（都是 0），而这一句是本包换页问题的第一
    #   道防线 —— 静默失效等于每段都可能踩进 5–12 分钟的文本编码。核心整个拿不到时
    #   仍按 docstring 的规矩静默降级，但**逐槽**的异常要出声（一次进程一种一次，
    #   段间清理每段都跑，不该刷 18 行）。
    errors = set()
    for i in range(len(models) - 1, -1, -1):
        cur = models[i]
        try:
            if not cur.is_dead():
                continue
            models.pop(i)
            evicted += 1
        except Exception as exc:
            errors.add(type(exc).__name__)
            continue
    for name in sorted(errors - _EVICT_WARNED):
        _EVICT_WARNED.add(name)
        warn("vram: 死槽探测在 %s 上抛异常（已弹掉 %d 个）—— 这类槽的读数没测到，"
             "不是「没有残留」；权重可能仍被钉在内存里。", name, evicted)
    return evicted


def clear_prefetch_queues() -> bool:
    """清 ComfyUI 的模型预取队列（借鉴 MiniMaxH3_Director 的 vram_cleanup）。

    节点自己的 ``finally`` 只清一次 prefetch queue，而本包的 Director 在**一次执行内
    循环每一段**（单段节点也是每执行一次就要重新过一次 26 GB 的文本编码器）。队列不清，
    后续段对 text encoder 权重的读取会退化成同步的 host-to-device 拷贝 —— 上游在它的
    段间清理里明确修掉了这一项。

    只清队列、不碰权重：``cleanup_prefetch_queues`` 删的是排队的拷贝请求，已驻留的模型
    权重与 ``current_loaded_models`` 都不受影响。

    返回是否真的清到了（老 ComfyUI 没有这个入口）。调用方不需要自己 try。
    """
    try:
        import comfy.model_prefetch as mp
    except ImportError:
        return False        # 老核心连这个模块都没有 —— 静默降级。
    try:
        fn = getattr(mp, "cleanup_prefetch_queues", None)
        if fn is None:
            return False
        fn()
        return True
    except AttributeError:
        return False        # 同上：入口没这个函数，不是失败。
    except Exception as exc:
        # ★ 2026-12-05（第 7 轮）：这条以前和"老核心"共用一个 ``except Exception``，
        #   于是"队列清理抛了"读起来像"这个 ComfyUI 不支持清理"，每段都在没清队列的
        #   状态下继续跑（后续段的权重读取退化成同步 H2D）。异常要出声，一次一类一次。
        if type(exc).__name__ not in _PREFETCH_WARNED:
            _PREFETCH_WARNED.add(type(exc).__name__)
            warn("vram: 清预取队列抛了（%s: %s）—— 不是「核心不支持」，本段的权重读取"
                 "可能仍在走同步拷贝。", type(exc).__name__, exc)
        return False


def _global_memory_status():
    """Windows ``GlobalMemoryStatusEx`` 的原始结构；非 Windows / 调用失败 → None。

    一个系统调用供两个读数：``ullAvailPhys``（物理内存）与 ``ullAvailPageFile``
    （提交内存余量）。★ 两者不是一回事 —— Windows 分配私有页时拒绝的是后者。
    """
    if os.name != "nt":
        return None
    try:
        class _MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _MemoryStatus()
        st.dwLength = ctypes.sizeof(_MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return st
    except Exception:
        return None


def free_ram_bytes() -> Optional[int]:
    """当前可用物理内存（字节）。取不到返回 ``None``，让调用方自己决定。

    ★ ``None`` 必须原样传出去，不许"猜一个"：内存闸在拿不到数据时的正确行为是
      **保守放行**（继续把权重留在内存），而不是当成 0 去疯狂卸载（VRAM-04）。

    口径：先用**上游**的 ``comfy.system_memory.virtual_memory_available()`` ——
      它走 psutil，并且认 cgroup v1/v2 的限额（容器里跑 ComfyUI 时，"物理内存还剩
      很多"而 cgroup 限额已经打满，正是这条轴骗人的现场）。上游模块在 import 期
      就 ``import psutil``，而 psutil 是可选依赖，所以这里**惰性** import：
      拿不到就退回本包自己的实现（Windows 走 ``GlobalMemoryStatusEx``，
      Linux 走 ``/proc/meminfo`` 的 ``MemAvailable``）。刻意不给整包加硬依赖。
    """
    upstream = _upstream_free_ram_bytes()
    if upstream is not None:
        return upstream
    try:
        if os.name == "nt":
            st = _global_memory_status()
            return int(st.ullAvailPhys) if st is not None else None
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


def _upstream_free_ram_bytes() -> Optional[int]:
    """上游 ``comfy.system_memory`` 的可用物理内存；取不到（含没装 psutil）→ None。"""
    try:
        from comfy import system_memory
        value = system_memory.virtual_memory_available()
    except Exception:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_commit_limit(meminfo_text, overcommit_mode):
    """从 ``/proc/meminfo`` 文本算 Linux 的提交余量（纯函数，方便喂假数据做回归）。

    口径是 ``CommitLimit - Committed_AS``。**只有严格模式（overcommit_memory=2）
    下这才是真上限**：启发式（0）和"永远允许"（1）下内核不受它约束，返回 ``None``
    让调用方退回物理内存那一轴 —— 否则会把本来安全的卸载判成不安全。
    """
    try:
        if int(overcommit_mode) != 2:
            return None
    except (TypeError, ValueError):
        return None
    limit = used = None
    for line in (meminfo_text or "").splitlines():
        if line.startswith("CommitLimit:"):
            limit = int(line.split()[1]) * 1024
        elif line.startswith("Committed_AS:"):
            used = int(line.split()[1]) * 1024
    if limit is None or used is None:
        return None
    return max(0, limit - used)


def free_commit_bytes():
    """当前可用**提交内存**（页面文件余量），字节；取不到 → ``None``。

    ★ 这一轴和 :func:`free_ram_bytes` 不是一回事，而**在本包崩得最难看的那一步上
    它才是说了算的那个**：Windows 给私有页（safetensors 把权重读进 RAM）记账用的是
    提交上限 ``物理内存 + pagefile``，超了直接
    ``OSError: 页面文件太小，无法完成操作。 (os error 1455)``，跟还剩多少物理内存无关。
    2026-12-05 实测同一刻：``ullAvailPhys`` 15.3 GB 而 ``ullAvailPageFile`` 只有
    9.3 GB —— 只看前者就乐观了 6 GB，而那条链正是在 UNETLoader 上以 1455 崩掉的。
    """
    if os.name == "nt":
        st = _global_memory_status()
        return int(st.ullAvailPageFile) if st is not None else None
    try:
        with open("/proc/sys/vm/overcommit_memory", encoding="ascii") as fh:
            mode = fh.read().strip()
        with open("/proc/meminfo", encoding="ascii") as fh:
            return parse_commit_limit(fh.read(), mode)
    except Exception:
        return None


def headroom_bytes():
    """还装得下多少新权重 = 物理 / 提交两轴里**较小**的那个，字节。

    两轴都取不到 → ``None``（调用方按 :func:`free_ram_bytes` 的规矩保守放行：
    没数据就别自作主张去卸载权重）。只有一轴有数据时用那一轴。
    """
    vals = [v for v in (free_ram_bytes(), free_commit_bytes()) if v is not None]
    return min(vals) if vals else None


def commit_axis_is_binding(avail_phys=None, avail_commit=None):
    """这次说了算的是提交（页面文件）那一轴吗？只为把日志文案说准，不参与判定。"""
    if avail_commit is None:
        return False
    return avail_phys is None or avail_commit <= avail_phys


# ---------------------------------------------------------------------------
# 主机内存**驻留**读数（2026-12-24）
# ---------------------------------------------------------------------------
#
# 立这条的现场：12-24 v16 那一趟每步中位 50.7 → 83.3 → 151.3 → 369.0 秒，
# 可用物理内存从段 1 释放 TE 后的 15.2–17.3 GB 掉到段 2 起的 4.4–6.1 GB 并停在那里。
# 对空闲队列调 ``POST /free``（unload_models + free_memory）后实测：可用物理内存
# 6.67 → 22.12 GB（+15.4 GB），后端私有提交 19.73 → 5.15 GB（工作集不变 0.76 GB）。
# 说明卸载缓存模型释放了约 14.6 GB **不在工作集里的常驻主机内存**，而包内只释放 TE
# 的 ``partially_unload_ram`` 在段 2 之后每次只释放 0.0 GB。
#
# 上游公式（comfy/model_management.py ``pinned_hostbuf_size``）：
# 非 ``high_ram`` 时宿主缓冲上限 = ``min(模型大小, MAX_PINNED_MEMORY) × 2``；
# Windows 默认 ``MAX_PINNED_MEMORY = 总内存 × 0.40``（本机启动日志 13001.0 MB）。
# 注意：``×2`` 算的是**上限**，不等于实际常驻物理内存 —— 实际钉住多少要看
# ``TOTAL_PINNED_MEMORY`` 与进程内存实测，本模块只报量到的数。
#
# 早期版本曾在此断言 ``aimdo host map failed to allocate 25984.0 MB`` 等日志行、
# 并断言那 24.6 GB「锁在物理内存里」：日志行在 comfyui.log 与 DLL 中均查不到（误记，
# 已撤回），差额成分也不在此处下结论。文案规范：只写实测事实，不点未证实根因。

#: ``pinned_hostbuf_size`` 里写死的 ``* 2``（该返回值作为 ``max_mmap_size`` 传入）。
PIN_HOSTBUF_MULT = 2

#: 该公式换算值占总内存达到此比例时，补一行口径说明。
PIN_STARVE_FRACTION = 0.60

_RESIDENCY_WARNED = set()


def _process_memory_nt():
    """Windows PSAPI 的 (工作集, 私有字节)；取不到 → (None, None)。

    走 ``K32GetProcessMemoryInfo`` + ``PROCESS_MEMORY_COUNTERS_EX``：只有 EX 版
    才有 ``PrivateUsage``，而 psutil 是可选依赖（``free_ram_bytes`` 同样的规矩）。
    """
    try:
        class _PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong),
                        ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]

        # 类型必须写全：默认 restype 是 c_int，GetCurrentProcess 的伪句柄 -1
        # 会被截断成"无效句柄"，于是本函数在 64 位上恒返回 (None, None)。
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetCurrentProcess.argtypes = []
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or k32.GetProcessMemoryInfo
        fn.restype = ctypes.c_bool
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
        hproc = k32.GetCurrentProcess()
        st = _PMC()
        st.cb = ctypes.sizeof(_PMC)
        if not fn(hproc, ctypes.byref(st), st.cb):
            return None, None
        return int(st.WorkingSetSize), int(st.PrivateUsage)
    except Exception as exc:
        _warn_once("_nt", "vram: 本进程驻留读数取不到（%s: %s）。",
                   type(exc).__name__, exc)
        return None, None


def _process_memory_psutil():
    """非 Windows 的 (驻留, 私有)：psutil 有就用，没有就只给驻留（statm）。"""
    resident = None
    try:
        import psutil
        mi = psutil.Process().memory_info()
        resident = int(getattr(mi, "rss", 0) or 0) or None
        private = None
        try:
            private = int(getattr(mi, "private", 0) or 0) or None
        except (TypeError, ValueError):
            private = None
        if private is None:
            try:
                private = int(psutil.Process().memory_full_info().private) or None
            except Exception:
                private = None
        return resident, private
    except Exception as exc:
        _warn_once("_psutil", "vram: psutil 读不出本进程内存（%s: %s）—— "
                             "改用 /proc/self/statm 的驻留。", type(exc).__name__, exc)
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            resident = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        resident = None
    return resident, None


def _warn_once(key, fmt, *args):
    """一类读数失败只出声一次：段间清理每段都跑，不该为此刷 18 行。"""
    if key in _RESIDENCY_WARNED:
        return
    _RESIDENCY_WARNED.add(key)
    warn(fmt, *args)


def process_residency():
    """本进程的主机内存驻留账：``{'resident', 'private', 'locked', 'free_phys'}``。

    ``locked`` = ``private − resident``，**是差值不是测量**：Windows 把钉住的主机页
    算进私有字节却不算进工作集，被换出去的页也是同样的形状。两者怎么区分见
    :func:`pin_bookkeeping` —— 那边的 ``total_pinned`` 才是直接证据。取不到的键为
    ``None``（不是 0，理由与 :func:`free_ram_bytes` 一样）。
    """
    if os.name == "nt":
        resident, private = _process_memory_nt()
    else:
        resident, private = _process_memory_psutil()
    locked = None
    if resident is not None and private is not None:
        locked = max(0, private - resident)
    return {"resident": resident, "private": private, "locked": locked,
            "free_phys": free_ram_bytes()}


def pin_bookkeeping(model_bytes=None):
    """核心 v0.50.x 自己的 pinned 记账；符号缺失（老核心）时各键为 ``None``。

    ``max_pin`` 是 ``MAX_PINNED_MEMORY``，``total_pinned`` 是
    ``TOTAL_PINNED_MEMORY``（当前真实钉住多少）。``hostbuf`` 是上游公式
    ``min(模型大小, max_pin) × 2`` 的换算值（核心将其作为 ``HostBuffer`` 的
    ``max_mmap_size`` 虚拟地址预留上限传入，非物理分配量），只在给 ``model_bytes`` 时才有值。
    """
    out = {"max_pin": None, "total_pinned": None, "disabled": None,
           "total_ram": None, "hostbuf": None}
    try:
        import comfy.model_management as mm
    except Exception:
        return out
    for key, attr in (("max_pin", "MAX_PINNED_MEMORY"),
                      ("total_pinned", "TOTAL_PINNED_MEMORY"),
                      ("disabled", "DISABLE_PINNED_MEMORY")):
        try:
            out[key] = getattr(mm, attr)
        except AttributeError:
            pass
    try:
        import torch
        out["total_ram"] = int(mm.get_total_memory(torch.device("cpu")))
    except Exception:
        pass
    if model_bytes is not None and isinstance(out["max_pin"], (int, float)):
        cap = min(int(model_bytes), int(out["max_pin"])) if out["max_pin"] > 0 \
            else int(model_bytes)
        out["hostbuf"] = cap * PIN_HOSTBUF_MULT
    return out


def _gb(value):
    """字节 → GB 文本；``None`` 说成"没测到"而不是 0。"""
    return "没测到" if value is None else "%.1f GB" % (value / 2 ** 30)


def residency_line(model_bytes=None):
    """一行**实测**驻留读数，给诊断文案当尾巴；什么都没量到 → ``""``。

    形如：``本进程私有 27.3 GB / 驻留 2.7 GB / 不在工作集 24.6 GB；核心 pinned 记账
    12.7 GB（上限 13.0 GB → mmap 预留上限 26.0 GB）；可用物理内存 5.5 GB``。
    """
    r = process_residency()
    p = pin_bookkeeping(model_bytes)
    parts = []
    if r["private"] is not None or r["resident"] is not None:
        seg = "本进程私有 %s / 驻留 %s" % (_gb(r["private"]), _gb(r["resident"]))
        if r["locked"]:
            seg += "（不在工作集里的差额 %s）" % _gb(r["locked"])
        parts.append(seg)
    if p["total_pinned"] is not None or p["max_pin"] is not None:
        parts.append("核心 pinned 记账 %s（上限 %s → mmap 预留上限 %s）" % (
            _gb(p["total_pinned"]), _gb(p["max_pin"]),
            _gb(p["max_pin"] * PIN_HOSTBUF_MULT)
            if isinstance(p["max_pin"], (int, float)) and p["max_pin"] > 0 else "不受该上限约束"))
    if r["free_phys"] is not None:
        parts.append("可用物理内存 %s" % _gb(r["free_phys"]))
    return "；".join(parts)


def pin_starvation_note():
    """核心 pinned 上限与 ``max_mmap_size`` 换算读数；量不到或不触发 → ``""``。

    只报数与代码级口径，不把虚拟预留说成物理占用，也不承诺"改了就一定快"。
    """
    p = pin_bookkeeping()
    cap, ram = p.get("max_pin"), p.get("total_ram")
    if not isinstance(cap, (int, float)) or cap <= 0 or not ram:
        return ""
    want = cap * PIN_HOSTBUF_MULT
    if want < ram * PIN_STARVE_FRACTION:
        return ""
    return ("pinned 上限参考：MAX_PINNED_MEMORY %.1f GB；上游 pinned_hostbuf_size 公式 "
            "min(模型, 上限) × %d = %.1f GB 传给 HostBuffer 的是 max_mmap_size 虚拟地址预留上限"
            "（占总内存 %.0f%% 的换算值），不是物理预分配，真实钉住量看 pinned 记账。"
            "此刻核心 pinned 记账 %s、可用物理 %s。旋钮 MARQUEE_MAX_PIN_GB（重启生效）"
            "收紧的是核心 pin 预算，调小后步时快慢方向未测。"
            % (cap / 2 ** 30, PIN_HOSTBUF_MULT, want / 2 ** 30,
               100.0 * want / ram, _gb(p.get("total_pinned")),
               _gb(free_ram_bytes())))


def apply_pin_cap(gb=None):
    """把核心的 ``MAX_PINNED_MEMORY`` 压到 ``gb`` GB；``0`` / 未设 = 不动。

    为什么能从节点包动它：v0.50.x 的 ``pinned_hostbuf_size()`` 与 ``pin_memory()``
    都是**调用时**读这个模块级全局（``comfy/model_management.py:1715``），不是 import
    时烘死的，所以只要在大模型开始 stage 之前改，就能生效。它**不**改
    ``DISABLE_PINNED_MEMORY`` —— 那是 ``--disable-pinned-memory`` 的等价物，全关与
    改小是两件事，别在这里替用户决定。

    返回 ``(旧值, 新值)``；核心拿不到或改不动 → ``(None, None)``。
    """
    if gb is None:
        gb = env_float("MARQUEE_MAX_PIN_GB", 0.0, 0.0, None)
    if not gb or gb <= 0:
        return None, None
    try:
        import comfy.model_management as mm
    except Exception:
        _warn_once("cap", "vram: 改了 MARQUEE_MAX_PIN_GB 但核心拿不到 —— 未生效。")
        return None, None
    old = getattr(mm, "MAX_PINNED_MEMORY", None)
    want = int(float(gb) * 2 ** 30)
    if isinstance(old, (int, float)) and 0 < old <= want:
        return old, old          # 核心本来就比旋钮更狠，不动它，也别谎称改了
    try:
        mm.MAX_PINNED_MEMORY = want
    except Exception as exc:
        _warn_once("cap", "vram: 写不进 MAX_PINNED_MEMORY（%s: %s）—— 旋钮未生效。",
                   type(exc).__name__, exc)
        return None, None
    return old, want


def prefetch_gate_state() -> Optional[bool]:
    """ComfyUI 现在**到底建不建**模型预取队列；读不到 → ``None``。

    上游 ``comfy.model_prefetch.make_prefetch_queue`` 的第一道门就是
    ``NUM_STREAMS == 0``：启动参数带 ``--disable-async-offload`` 时它恒为 0，
    于是**整条预取搬运路径都不会被建立** —— 文本编码器的权重逐层串行搬运
    （没有搬运/计算重叠），扩散模型的分块预取同样退化成同步拷贝。

    ★ 为什么要在包里读它：``marquee_director/te_prefetch.py`` 那个 shim 只负责
      把上游刻意关掉的 ``prefetch_dynamic_vbars`` flag 打开；**打开之后上游仍可能
      拒绝建队列**（就因为这道门）。shim 那一侧看不出来 —— 日志会说"已恢复 flag"，
      而实际上什么都没发生。两边不一致时，用户会以为"shim 装了但没效果"，却查不到
      真正的原因是启动参数。

    返回 ``True`` = 预取队列会建（正常）；``False`` = 不会建；``None`` = 读不到。
    """
    try:
        import comfy.model_management as mm
        streams = int(getattr(mm, "NUM_STREAMS", 0) or 0)
    except Exception:
        return None
    return streams > 0


def prefetch_gate_note() -> str:
    """预取被启动参数关掉时给一行说明；正常时给空串。"""
    enabled = prefetch_gate_state()
    if enabled is not False:
        return ""
    return ("★ 模型预取当前**不生效**：启动参数带 --disable-async-offload"
            "（NUM_STREAMS=0），上游不会建立预取队列 —— 文本编码器的权重逐层"
            "串行搬运，没有搬运/计算重叠，TE 编码会明显变慢。"
            "想要预取：去掉 --disable-async-offload。"
            "★ 但别把它当稳定性开关：2026-12-21 本机**带着**它崩过、去掉它也崩过，"
            "同一类崩法 —— 去掉它只是把报错点挪到 prefetch_queue_pop，"
            "换不回稳定。")


def _iter_patchers(targets=None):
    """还活着的 ModelPatcher：调用方点名的 + ComfyUI 记账里的，去重。

    刻意用 ``is`` 去重而不是 ``set`` —— ModelPatcher 可哈希，但同对象可能以不同
    包装出现，``is`` 判的是"同一份权重"，那才是这里唯一要防的重复。
    """
    found = []

    def _add(patcher):
        if patcher is None:
            return
        if any(patcher is x for x in found):
            return
        found.append(patcher)

    for t in targets or ():
        _add(t)
    try:
        import comfy.model_management as mm
        for cur in getattr(mm, "current_loaded_models", None) or []:
            try:
                _add(cur.model)
            except Exception:
                continue
    except Exception:
        pass
    return found


def release_staged_ram(targets=None, budget_bytes=None):
    """把 AIMDO 钉在主机内存里的权重（pinned host buffer）真正放掉，返回字节数。

    ★ 这是本包唯一能真正腾出**主机内存/提交额度**的一步，而它以前完全没被调用。

    2026-12-05 核过 ``comfy/model_management.py`` 源码，三条常被误当成"清内存"的
    路径其实都不动主机内存：

      * ``unload_all_models()`` → ``free_memory(1e30, device)``：只把模型挪出**显存**。
      * ``cleanup_models()``：只 pop 掉 ``real_model()`` 已经**死了**的记账项。
        权重对象被本包的 ``settings`` 与 ComfyUI 的输出缓存一起引用着，永远不死，
        所以这一步在本包的场景里恒等于 0。
      * ``cleanup_models_gc()``：只是 ``gc.collect()`` + 报告泄漏，不删任何东西。

    真正把权重从主机内存放掉的是 ``ModelPatcher.partially_unload_ram()``
    （核心自己也只用它，见 ``free_pins`` / ``reset_cast_buffers``）——
    它销毁的是 pinned host buffer，之后模型再被 ``load_models_gpu`` 时会从
    safetensors 的映射里重新 stage。**这就是"下一段从磁盘重载"的实现。**

    调用顺序是承重的：必须在 ``unload_all_models()`` **之前**调，因为
    ``free_pins`` / ``current_loaded_models`` 只认还在记账里的模型；一旦被 pop
    就再也够不着了（老模型没有 ``partially_unload_ram`` 时返回 0，安静降级）。
    """
    budget = float("inf") if budget_bytes is None else max(0, int(budget_bytes))
    freed = 0
    for patcher in _iter_patchers(targets):
        fn = getattr(patcher, "partially_unload_ram", None)
        if fn is None:
            continue
        want = budget - freed
        if want <= 0:
            break
        try:
            got = fn(want)
        except Exception:
            continue
        try:
            freed += int(got or 0)
        except (TypeError, ValueError):
            continue
    return freed


def reset_cast_state() -> bool:
    """调用 ComfyUI v0.49.x 的 ``reset_cast_buffers()``，彻底收尾异步权重搬运。

    ★ 这是 v0.49.3 相对老核心**新增**的一步，而它正好管住本包最怕的那类残留。
    上游实现（``comfy/model_management.py``）一次做五件事，本包自己的清理路径
    一件都没覆盖：

      1. ``offload_stream.synchronize()`` + 全局 ``synchronize()`` ——
         等**所有**异步权重搬运作业落地。不清它，下一段可能读到上一段还在
         飞的搬运。★ 本机 12-21 的 ``CUDA error: an illegal memory access``
         曾经**报在** ``sync_stream → wait_stream → record_event`` 这个同步点
         上 —— 但那只是 sticky error 的第一个同步点，换个配置报错帧就会换地方，
         **不能**当成"越界就发生在搬运流里"的证据。
      2. 清 ``STREAM_AIMDO_CAST_BUFFERS`` —— aimdo 为每个 offload stream 预留的
         **16 GB** VRAMBuffer（``DEFAULT_AIMDO_CAST_BUFFER_RESERVATION_SIZE``），
         不清就一直占着虚拟地址与分页额度。
      3. 清 ``CROSS_STEP_STATE`` / ``DIRTY_MMAPS`` —— 跨步状态与脏 mmap 回滚。
      4. 对动态模型再 ``partially_unload_ram(1e30, subsets=[patches...])``。
      5. ``soft_empty_cache()``。

    ★ 为什么不是每段都调：第 4 步会放掉动态模型的 patches，下一段必须重载。
      本包 ``unload_every=0`` 的设计就是不卸载以换速度，所以**默认不调**；
      只在"已经决定整段重载"的清理路径（OOM 重试 / 主动清内存）里调用。
      老核心没有这个函数 → 静默返回 False，行为不变。
    """
    try:
        import comfy.model_management as mm
        fn = getattr(mm, "reset_cast_buffers", None)
        if fn is None:
            return False
        fn()
        return True
    except Exception as exc:
        # 上游这步抛异常（比如 CROSS_STEP_STATE 里的对象没有那个属性）不该
        # 挡住段间清理 —— 其余释放照常进行。一次进程只出声一次。
        key = type(exc).__name__
        if key not in _RESET_WARNED:
            _RESET_WARNED.add(key)
            warn("vram: 上游 reset_cast_buffers 抛了（%s: %s）—— "
                 "异步搬运流与 cast buffer 可能仍有残留。", key, exc)
        return False


_RESET_WARNED = set()


def release_cached_outputs(target_bytes):
    """让 ComfyUI 的 RAM 压力缓存丢一批节点输出（含 CLIPLoader 的那 15 GB）。

    只有 ``--cache-ram`` 时核心才注册这个回调（``set_ram_cache_release_state``）；
    没注册时 ``extra_ram_release`` 返回 0，本函数也就是 0 —— 同样安静降级。

    为什么值得单独一步：文本编码器的权重**只有**把 CLIP 对象整个丢掉才可能真正
    释放，而 CLIP 对象被 ComfyUI 的输出缓存钉着。缓存肯丢，它才肯走。
    """
    try:
        import comfy.memory_management as mem

        fn = getattr(mem, "extra_ram_release", None)
        if fn is None:
            return 0
        return int(fn(int(target_bytes), free_active=True) or 0)
    except Exception:
        return 0


def reclaim_ram(target_bytes=None, targets=None, reset_casts=False):
    """段间真正能腾出主机内存的那一套，按承重顺序跑完，返回一份可读的账。

    ``target_bytes=None`` = 能放多少放多少（pins 与缓存输出都是）；给数字则只放
    到那个额度为止。

    ``reset_casts=True`` 额外调上游 v0.49.x 的 ``reset_cast_buffers()``：同步所有
    异步搬运流、清掉 16 GB 的 aimdo cast buffer 预留与跨段状态。它会放掉动态
    模型的 patches（下一段必须重载），所以只给"已经决定整段重载"的调用方用。

    顺序照 ``engine.free_between_segments`` 既有的规矩（gc → 清死槽 → 卸载），
    但把中间那步"假装清了内存"换成真的会清的 ``release_staged_ram``。

    ★ **不清 prefetch 队列**：那是调用方收尾时的事（``free_between_segments``
      的末尾、OOM 重试之后各清一次），在这里清会让同一趟清两次。

    返回 dict：``before`` / ``after`` 是 ``headroom_bytes()``（两轴取小），
    ``pins`` 是放掉的 pinned 字节，``cached`` 是缓存丢掉的字节，
    ``evicted`` 是弹掉的死槽数。取不到读数时相应字段为 ``None``，
    调用方**不要**把它当成 0 —— 那会让"没数据"看起来像"内存一点没腾出来"。
    """
    import gc

    want = None if target_bytes is None else max(0, int(target_bytes))
    before = headroom_bytes()
    evicted = evict_dead_loaded_models()
    try:
        import comfy.model_management as mm
        mm.cleanup_models_gc()
    except Exception:
        pass
    # ★ 必须在 unload_all_models 之前：free_pins 只认还在记账里的模型。
    pins = release_staged_ram(targets=targets, budget_bytes=want)
    # ★ ``want`` 是 0 时不能当成 None：0 的意思是"一点都不用放"，None 才是"能放多少
    #   放多少"。写成 ``want if want else`` 会让 target_bytes=0 倒空整块输出缓存。
    # ★ 顺序：reset_cast_buffers 必须在 unload_all_models **之前** ——
    #   上游那一步要遍历 current_loaded_models 才能放掉动态模型的 patches，
    #   模型一旦被 pop 就够不着了（与 release_staged_ram 同一条约束）。
    #   默认关：它会放掉 patches，只有"已经决定整段重载"的调用方才传 True。
    casts_reset = reset_cast_state() if reset_casts else False
    cached = release_cached_outputs(want if want is not None else (1 << 40))
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    return {"before": before, "after": headroom_bytes(),
            "pins": pins, "cached": cached, "evicted": evicted,
            "casts_reset": casts_reset}


#: 显存压力预警的下限（GB）：低于它，本链**大概率不再产出**，而日志一个字不会多。
#: 见 :func:`vram_pressure_note`。旋钮 ``MARQUEE_VRAM_PRESSURE_GB``，只影响措辞时机，
#: **绝不拦渲染**。
VRAM_PRESSURE_FLOOR_GB = 1.5

#: 读不出可用显存这件事只出声一次（每段都读，不该刷 18 行）。
_VRAM_READ_WARNED = []


def free_vram_bytes(device=None):
    """当前可用**显存**（字节）；取不到返回 ``None``，让调用方自己决定。

    口径是 ``comfy.model_management.get_free_memory``，也就是驱动侧余量
    （``torch.cuda.mem_get_info``），**别的进程的占用算在内** —— 这一轴的问题从来不是
    本包超配，而是桌面上有程序把卡吃到只剩几百 MB。

    ★ 和 :func:`free_ram_bytes` 一样，``None`` 必须原样传出去：把它当成 0 会让每一段
    都打印一条"显存不足"的假警报，而真相是没测到。
    """
    try:
        import comfy.model_management as mm
    except Exception:
        return None
    try:
        if device is None:
            device = mm.get_torch_device()
        value = mm.get_free_memory(device)
    except Exception as exc:
        if not _VRAM_READ_WARNED:
            _VRAM_READ_WARNED.append(1)
            warn("vram: 可用显存读不出来（%s: %s）—— 本段的显存压力是**没测到**，不是够。",
                 type(exc).__name__, exc)
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def vram_pressure_line(free_bytes, floor_gb=VRAM_PRESSURE_FLOOR_GB):
    """纯判定：可用显存低于下限 → 一行说明；够、或**读不到** → ``None``。

    拆成纯函数是为了喂假数据做回归（同 :func:`parse_commit_limit` 的理由）。
    """
    if free_bytes is None:
        return None
    try:
        floor = int(float(floor_gb) * 2 ** 30)
        value = int(free_bytes)
    except (TypeError, ValueError):
        return None
    if value >= floor:
        return None
    return ("★ 可用显存只有 %.0f MB（本链的预警下限 %.1f GB）：MiniMaxH3 的权重是按块"
            "换进显存跑的，驱动余量被别的程序吃到这个量级时，采样会卡在显存分配器里空转 —— "
            "**不报 OOM、不抛异常、日志一个字不动**，看起来只是「这一轮特别慢」。"
            "解法不在本包：关掉占显存的程序（浏览器的硬件加速与视频解码、另一个 ComfyUI、"
            "DCC/剪映），或重启 ComfyUI 让它重新认领显存。"
            % (value / 2 ** 20, float(floor_gb)))


def vram_pressure_note(floor_gb=None):
    """读数 + 判定，返回一行日志文案或 ``None``；任何情况下都不外抛异常。

    ★ 2026-12-05（第 7 轮）为什么要在**每段开渲前**打这一行：现场那条链在第 3 段
    ``Model MiniMaxH3 prepared for dynamic VRAM loading. 19995MB Staged`` 之后停住，
    53 分钟没有一行日志、盘上一个字节没多，而 ``system_stats`` 里 ``vram_free`` 只有
    303 MB（总 8188 MB）。这条信息一直可以从 API 读到，节点却一个字没说 —— 用户唯一
    能看到的是"渲染很慢"。日志该在**卡住之前**说清卡的是哪一轴，不是让人去猜。
    """
    if floor_gb is None:
        floor_gb = env_float("MARQUEE_VRAM_PRESSURE_GB", VRAM_PRESSURE_FLOOR_GB,
                             0.0, 4096.0)
    return vram_pressure_line(free_vram_bytes(), floor_gb)


def memory_readout(floor_gb=16.0):
    """给日志用的一行内存读数；两个轴都读不到就返回 ``None``（不瞎编）。

    ★ 为什么要专门在 **PACK** 那一步打印：2026-12-05 那次链在 ``UNETLoader`` 上
    2.58 秒崩于 ``os error 1455``（页面文件太小），而 PACK 那时**已经跑完**了 ——
    这条读数本来可以提前把"卡的是哪一轴"说清楚。PACK 看不到加载器节点（权重是
    下游才进来的），所以这里只报余量和一个明说的下限，不去猜"这次要装哪个模型"。

    只提醒，**绝不拦渲染**：本包没有权限替用户决定页面文件开多大。
    """
    st = _global_memory_status()
    if st is not None:
        avail_commit = int(st.ullAvailPageFile)
        avail_phys = int(st.ullAvailPhys)
        total_commit = int(st.ullTotalPageFile)
    else:
        avail_commit, avail_phys = free_commit_bytes(), free_ram_bytes()
        total_commit = None
    if avail_commit is None and avail_phys is None:
        return None
    parts = []
    if avail_commit is not None:
        parts.append("可用提交内存 %.1f GB" % (avail_commit / 2 ** 30))
        if total_commit:
            parts.append("提交上限 %.1f GB" % (total_commit / 2 ** 30))
    if avail_phys is not None:
        parts.append("可用物理内存 %.1f GB" % (avail_phys / 2 ** 30))
    line = "内存读数：" + "，".join(parts) + "。"
    floor = int(float(floor_gb) * 2 ** 30)
    if avail_commit is not None and avail_commit < floor:
        line += ("★ 可用提交内存低于本链的最小权重预算 %.0f GB："
                 "Windows 是按**提交额度**（物理内存 + 页面文件）给权重记账的，"
                 "超了就直接 ``os error 1455 页面文件太小``，跟还剩多少物理内存无关。"
                 "解法按代价从小到大：把链上暂时不用的模型加载器静音 / 关掉，"
                 "换小一档的 UNet，或把页面文件设成固定 64--96 GB（需管理员，重启生效）。"
                 % float(floor_gb))
    if (avail_commit is not None and avail_phys is not None
            and avail_phys < floor <= avail_commit):
        p = pin_bookkeeping()
        line += ("可用物理内存 %.1f GB 低于参考值 %.0f GB（提交额度余量 %.1f GB，"
                 "核心 pinned 记账 %s）；这里只报余量读数，不断言慢或卡由哪一轴引起。"
                 % (avail_phys / 2 ** 30, float(floor_gb),
                    avail_commit / 2 ** 30, _gb(p.get("total_pinned"))))
    return line
