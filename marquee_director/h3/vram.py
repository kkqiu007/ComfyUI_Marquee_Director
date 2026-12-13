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

    只用标准库：Windows 走 ``GlobalMemoryStatusEx``，Linux 走 ``/proc/meminfo`` 的
    ``MemAvailable``。刻意不引 psutil —— 那是可选依赖，不能为一个护栏给整包加硬依赖。
    """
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


def reclaim_ram(target_bytes=None, targets=None):
    """段间真正能腾出主机内存的那一套，按承重顺序跑完，返回一份可读的账。

    ``target_bytes=None`` = 能放多少放多少（pins 与缓存输出都是）；给数字则只放
    到那个额度为止。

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
    cached = release_cached_outputs(want if want is not None else (1 << 40))
    gc.collect()
    try:
        import comfy.model_management as mm
        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass
    return {"before": before, "after": headroom_bytes(),
            "pins": pins, "cached": cached, "evicted": evicted}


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
    return line
