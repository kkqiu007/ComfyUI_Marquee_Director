"""ComfyUI_Marquee_Director: seamless multi-segment MiniMax H3 video.

Chain any number of H3 renders into one unbroken take. Each segment opens on an
exact replay of the previous segment's last frames, pinned with MiniMaxH3AddGuide
rather than merely conditioned on -- which is the difference between a joined shot
and a cut.
"""

from .marquee_director import MarqueeDirectorExtension

# 文本编码器的权重预取：上游在编码 prompt 时（还没有 KV cache）把预取关掉了，
# 25.88 GB 的 TE 只能逐层串行流式读，实测每段浪费 9–10 分钟、占整条链 35 分钟。
#
# ★ 用「运行时 shim」而不是改 comfy/** 的源码 —— 核心文件改不动：
#   2026-09-23 07:49 那次重启，Desktop 自动更新（v0.37.0 → v0.37.1）把
#   llama.py 还原成上游原版，连旁边的 .bak 都删了。
#   shim 装在本包内，更新不会碰它；上游自己修好后它会自动不再生效。
#   关掉：MARQUEE_TE_PREFETCH=0
try:
    from .marquee_director import te_prefetch
    te_prefetch.install()
except Exception:      # 绝不让一个性能补丁挡住节点加载
    pass

# 宿主缓冲（pinned host buffer）上限的对照旋钮。
#
# 来历（2026-12-24 v16 现场）：核心 v0.50.x 在 Windows 上把 pinned 上限设成
# 「总内存 × 0.40」，而真正申请的宿主缓冲是 ``min(模型大小, 上限) × 2``
# （comfy/model_management.py 的 ``pinned_hostbuf_size``）。本机 32503 MB 内存
# → 上限 13001 MB（启动日志 "Enabled pinned memory 13001.0" 实测）→ 20 GB 的 UNet
# 触发 26.0 GB 宿主缓冲 = 物理内存的 80 %。同一趟实测：本进程私有 27.3 GB / 驻留
# 2.7 GB、可用物理内存 5.5 GB 且**恒定**（\Memory\Pages Input/sec ≈ 0、
# Pages Output/sec = 0），每步成本却从 50.7 秒一路涨到 347 秒。
#
# ★ 为什么能在节点包里改：``pinned_hostbuf_size()`` 与 ``pin_memory()`` 都是
#   **调用时**读这个模块级全局，不是 import 时烘死的 —— 只要在大模型开始 stage
#   之前压低它，宿主缓冲就跟着变小。
# ★ 默认**关**（0 = 不动核心）：改小会退回同步拷贝，快慢方向本机还没测过，
#   所以它只是一个对照实验的旋钮，不是替用户做的决定。开了才出声。
#   用法：``setx MARQUEE_MAX_PIN_GB 5`` 后重启后端（值 = GB）。
try:
    from .marquee_director.h3 import vram as _vram
    _pin_old, _pin_new = _vram.apply_pin_cap()
    if _pin_new and _pin_old != _pin_new:
        from .marquee_director.core.log import log as _log
        _log("MARQUEE_MAX_PIN_GB：核心 pinned 上限 %.1f GB → %.1f GB，"
             "超限模型（UNet ~20 GB）的宿主缓冲随之 %.1f GB → %.1f GB"
             "（上游公式 min(模型, 上限)×%d）。这是对照实验档，"
             "快慢请以「步时 一采」那一行的实测为准。",
             (_pin_old or 0) / 2 ** 30, _pin_new / 2 ** 30,
             (float(_pin_old or 0) * _vram.PIN_HOSTBUF_MULT) / 2 ** 30,
             _pin_new * _vram.PIN_HOSTBUF_MULT / 2 ** 30,
             _vram.PIN_HOSTBUF_MULT)
except Exception:      # 同上：旋钮装不上也不该挡住节点加载
    pass

# Director 的前端面板（PACK 模块 / 参考图分类 / 分镜时间线 / 小马进度）。
# ComfyUI 在加载自定义节点时读这个属性，把目录挂到 /extensions/ 下。
WEB_DIRECTORY = "./web"

async def comfy_entrypoint() -> MarqueeDirectorExtension:
    # 路由在 nodes.py 里注册过一次；这里是第二次机会 —— 万一那次因为
    # PromptServer 还没建好而失败，这里再试一次，面板照样有实时数据。
    try:
        from .marquee_director import routes
        routes.register()
    except Exception:
        pass
    # 预取 shim 是幂等的，这里再试一次，兜住上面那次 import 失败的极端情况。
    try:
        from .marquee_director import te_prefetch
        te_prefetch.install()
    except Exception:
        pass
    return MarqueeDirectorExtension()
