# -*- coding: utf-8 -*-
"""渲染前体检（Preflight）—— 把「跑一半才发现配错了」提前到点一下。

设计来源（v20 融合）
--------------------
* ``1113800942/comfy-h3md-director``：Director 上的「Diagnostic Report」按钮 ——
  环境 / 模型 / 计划 / 最近运行 / 日志，**不含用户名、路径、媒体内容**。
* ``AIMixer/ComfyUI_MiniMaxH3_Director``：解码失败要明说、不要拿源画面冒充
  成片；运行报告是一等输出。本包已有 report 输出，这里补的是「跑之前」那一份。
* ``TFboy1/oh-my-minimaxh3-director``：提交前把参数汇总成一张表、后端校验
  非法值、硬件评估。本包把校验收敛成可机读的 check 列表。

原则
----
1. **只读**：不创建/删除任何文件，不加载模型，不改渲染状态。
2. **不泄露**：只回文件名（basename）、版本号、计数与布尔值；不回绝对路径、
   用户名、会话名、提示词或媒体内容。
3. **降级**：任何探测器缺失/报错都记 ``unknown`` 或 ``warn``，绝不让体检
   自己把面板拖垮 —— 这与 nodes.py 里 routes/cleanup「失败不能挡住节点」同源。
4. **可注入**：:func:`collect` 接受 ``context``，测试可在没有 ComfyUI/torch
   的环境里跑完整的判定逻辑；:func:`live_context` 才是那层薄薄的运行时适配。
"""

from __future__ import annotations

import importlib.util
import os
import sys

SCHEMA_VERSION = 1

OK = "ok"
WARN = "warn"
ERROR = "error"
UNKNOWN = "unknown"
_STATUSES = (OK, WARN, ERROR, UNKNOWN)


def _plugin_version():
    """包版本号，从 :mod:`marquee_director.version`（唯一真源）现取。

    ★ 不留字面量：环境块以前写死 ``"ComfyUI_Marquee_Director v21"``，而包重新
      定基到 v0.1 之后诊断面板一直在报旧版号 —— 排查故障时这行会让人以为跑的
      还是旧代码，正是 version.py 存在要消灭的那件事。``test_version_contract``
      只钉 pyproject / 前端水印 / README，抓不到这里。
    ★ 局部 import + 兜底：本模块必须能在没有包上下文时被测试单独加载（模块头
      原则 3「任何探测器缺失都记 unknown，绝不让体检自己把面板拖垮」）。
    """
    try:
        from .version import VERSION_TAG
    except Exception:
        return UNKNOWN
    return str(VERSION_TAG)

# 与 pyproject.toml / README 的兼容下限一致。
MIN_COMFY = (0, 34, 0)

REQUIRED_CORE_NODES = (
    "MiniMaxH3AddGuide",
    "MiniMaxH3ReferenceToVideo",
)
OPTIONAL_CORE_NODES = (
    "MiniMaxH3ImageToVideo",
    "MiniMaxH3SigmaShift",
)

MODEL_GROUPS = (
    ("diffusion_models", "H3 主模型（fl2va / ref2va）",
     ("minimax_h3_fl2va", "minimax_h3_ref2va")),
    # 视频与音频 VAE 必须分别判定：只装其中一个不能算模型齐全。
    ("vae", "H3 视频 VAE", ("minimax_h3_video_vae",)),
    ("vae", "H3 音频 VAE", ("minimax_h3_audio_vae",)),
    ("text_encoders", "H3 文本编码器（Qwen3-VL / minimax）",
     ("qwen3vl_32b_minimax", "minimax")),
)

MIN_FREE_BYTES = 5 * 1024 ** 3        # 低于 5 GB：必错
COMFY_FREE_BYTES = 20 * 1024 ** 3     # 低于 20 GB：提醒（40 GB 模型 + 缓存）


def _check(cid, label, status, detail, fix="", severity=ERROR):
    """构造一条 check。status 非法时一律降级成 unknown，前端不会再遇到野值。"""
    return {
        "id": cid,
        "label": label,
        "status": status if status in _STATUSES else UNKNOWN,
        "detail": str(detail or ""),
        "fix": str(fix or ""),
        "severity": severity,
    }


def redact(name):
    """只留 basename，且把扩展名之外的路径分隔符全部吃掉。

    这是隐私边界的最后一道：即使上层误传了绝对路径，报告里也不会出现
    ``C:\\Users\\kk\\...`` 这种东西。
    """
    s = str(name or "")
    s = s.replace("\\", "/").split("/")[-1]
    return s[:120]


def _version_tuple(value):
    if isinstance(value, (tuple, list)):
        parts = list(value[:3])
    else:
        parts = []
        for chunk in str(value or "").split("."):
            digits = "".join(c for c in chunk if c.isdigit())
            if not digits:
                break
            parts.append(int(digits))
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def _parse_version(value):
    """返回 (可比较的三元组, 展示文本)。空值 / 怪值 -> (None, '未知')。"""
    if value is None or value == "":
        return None, "未知"
    try:
        return _version_tuple(value), str(value)
    except Exception:
        return None, "未知"


def check_python(value):
    vt, text = _parse_version(value)
    if vt is None:
        return _check("python", "Python 版本", UNKNOWN,
                      "无法读取版本", "检查运行环境")
    if vt < (3, 10):
        return _check("python", "Python 版本", ERROR,
                      "当前 %s，本包要求 ≥ 3.10" % text,
                      "升级 Python 或重建 ComfyUI 环境")
    return _check("python", "Python 版本", OK, "当前 %s" % text)


def check_comfy(value):
    vt, text = _parse_version(value)
    if vt is None:
        return _check("comfy", "ComfyUI 版本", UNKNOWN,
                      "无法读取版本（不影响渲染，但无法提前判断核心兼容性）",
                      "在 ComfyUI 根目录确认 comfyui_version.py")
    if vt < MIN_COMFY:
        return _check("comfy", "ComfyUI 版本", ERROR,
                      "当前 %s，MiniMaxH3AddGuide 需要 ≥ 0.34.0" % text,
                      "升级 ComfyUI 并完整重启（不是只刷网页）")
    return _check("comfy", "ComfyUI 版本", OK,
                  "当前 %s（≥ 0.34.0）" % text)


def check_core_nodes(available):
    if available is None:
        return _check("core_nodes", "官方 H3 核心节点", UNKNOWN,
                      "当前上下文无法枚举节点注册表",
                      "在 ComfyUI 运行中重新体检")
    have = set(available)
    missing = [n for n in REQUIRED_CORE_NODES if n not in have]
    if missing:
        return _check("core_nodes", "官方 H3 核心节点", ERROR,
                      "缺少：" + ", ".join(missing),
                      "升级 ComfyUI 到 ≥ 0.34.0 并确认官方 MiniMax H3 节点可用")
    optional_missing = [n for n in OPTIONAL_CORE_NODES if n not in have]
    return _check("core_nodes", "官方 H3 核心节点", OK,
                  "必需节点齐全%s" % (
                      "；可选节点缺失：" + ", ".join(optional_missing)
                      if optional_missing else ""),
                  "" if not optional_missing else "部分任务模式需要这些节点",
                  severity=WARN)


def check_clip_guides(result):
    """result: True / False / None(True=支持, False=半更新, None=无法探测)。"""
    if result is None:
        return _check("clip_guides", "多帧 Guide 支持", UNKNOWN,
                      "无法探测 comfy/ldm/minimax/model.py",
                      "若渲染报 shape mismatch，先更新 ComfyUI 核心")
    if result is True:
        return _check("clip_guides", "多帧 Guide 支持", OK,
                      "核心会为多帧 guide 预留完整 latent 行数")
    return _check("clip_guides", "多帧 Guide 支持", ERROR,
                  "核心只按 1 帧预留 guide（典型的半更新安装）",
                  "更新 ComfyUI 后完整重启，并清 comfy/ldm/minimax/__pycache__")


def check_models(grouped):
    """grouped: {category: [filename, ...]}；缺失按 warn，不误判成不能渲染。

    理由：fl2va 与 ref2va 并非每种任务都要同时装；报告要说的是「这套工作流
    可能缺什么」，不是假装知道用户下一步要跑哪种模式。
    """
    if grouped is None:
        return _check("models", "H3 模型文件", UNKNOWN,
                      "无法读取模型目录", "在 ComfyUI 运行中重新体检")
    missing = []
    found_counts = {}
    for category, label, prefixes in MODEL_GROUPS:
        names = [redact(n) for n in (grouped.get(category) or [])]
        hits = [n for n in names
                if any(p in n.lower() for p in prefixes)]
        if hits:
            found_counts[category] = found_counts.get(category, 0) + len(hits)
        else:
            missing.append(label)
    found = ["%s×%d" % (category, count)
             for category, count in found_counts.items()]
    if missing:
        return _check("models", "H3 模型文件", WARN,
                      "已找到：%s；未找到：%s" % (
                          ", ".join(found) or "无", "、".join(missing)),
                      "按 README 的模型清单下载到对应目录；任务模式不同所需模型不同",
                      severity=WARN)
    return _check("models", "H3 模型文件", OK,
                  "已找到：" + ", ".join(found))


def check_clock(clock):
    """clock: {chain_length, guide_length_up, on_both_clocks} 三个可调用对象。"""
    if not clock:
        return _check("clock", "双时钟段长网格", UNKNOWN,
                      "无法导入节点包内部函数", "本包安装不完整？")
    try:
        chain = clock["chain_length"]
        guide_up = clock["guide_length_up"]
        both = clock["on_both_clocks"]
        samples = [1, 5, 39, 40, 90, 141, 362]
        bad = []
        for n in samples:
            c = int(chain(n))
            if not both(c) or c % 51 != 39:
                bad.append("chain_length(%d)=%d" % (n, c))
            g = int(guide_up(38))
            if g != 39:
                bad.append("guide_length_up(38)=%d" % g)
                break
        if bad:
            return _check("clock", "双时钟段长网格", ERROR,
                          "；".join(bad), "恢复 core/grid.py 的 39+51n 同余式实现")
        return _check("clock", "双时钟段长网格", OK,
                      "段长 ≡39 (mod 51)，1.6s 回放窗向上取 39 帧")
    except Exception as exc:
        return _check("clock", "双时钟段长网格", ERROR,
                      "探测异常：%s" % exc, "检查 core/grid.py 是否被改动")


def check_output_dir(info):
    """info: {path, writable, free_bytes}；path 只用于判断，不进报告。"""
    if not info:
        return _check("output", "输出目录", UNKNOWN,
                      "无法读取 ComfyUI 输出目录", "在 ComfyUI 运行中重新体检")
    free = info.get("free_bytes")
    if info.get("writable") is False:
        return _check("output", "输出目录", ERROR,
                      "输出目录不可写", "检查 ComfyUI --output-directory 的权限")
    if free is None:
        return _check("output", "输出目录", UNKNOWN,
                      "无法读取剩余空间", "检查磁盘挂载")
    gb = free / float(1024 ** 3)
    if free < MIN_FREE_BYTES:
        return _check("output", "输出目录", ERROR,
                      "剩余 %.1f GB（< 5 GB）" % gb,
                      "清理输出目录或换一块盘；H3 模型约 40 GB")
    if free < COMFY_FREE_BYTES:
        return _check("output", "输出目录", WARN,
                      "剩余 %.1f GB（建议 ≥ 20 GB）" % gb,
                      "长链渲染会产生多处段缓存与无损边车",
                      severity=WARN)
    return _check("output", "输出目录", OK, "剩余 %.1f GB，可写" % gb)


def check_codec(spec):
    """spec: {av: bool, torch: bool}。视频 IO 走 PyAV，torch 是节点基础依赖。"""
    if spec is None:
        return _check("codec", "编解码依赖", UNKNOWN,
                      "无法探测依赖", "在 ComfyUI 的 venv 中重新体检")
    missing = [k for k, v in spec.items() if not v]
    if missing:
        return _check("codec", "编解码依赖", ERROR,
                      "缺少：" + ", ".join(missing),
                      "在 ComfyUI 所用 venv 中安装 av / torch")
    return _check("codec", "编解码依赖", OK, "PyAV 与 torch 均可用")


def check_decode_parity(value):
    """高分辨率解码路径是否带花屏风险（2026-12-02 FIX5 实证后新增）。

    ``value`` 是 ``MARQUEE_VAE_DECODE_PASSES`` 环境变量的取值（None = 未设）。
    本包花屏（16×16 方块 confetti）的病根是单路 VAE 解码：高分辨率段解码时
    解码器自身会解坏若干 16×16 patch，而单路时没有任何东西能投票投掉它们。
    默认 3 路 tile 几何中值解码把这些单路坏块投出去，肉眼干净。``MARQUEE_VAE_DECODE_PASSES=1``
    是**唯一**会退化成单路的路径——体检在这里把它点名，别等渲了 40 分钟才在成片
    里发现花屏。只读环境变量、不加载模型，坏格一律降级 unknown（与全模块一致）。

    ★ 为什么不做成自动重渲闸门：像素块噪检测在暗调、高细节画面上会把
      正常帧误判成花屏（FIX5 实测：干净帧的宏块边缘能量与花屏帧同量级），
      自动换种子重渲会陷入「误报 → 白烧显卡」的循环。所以这里只做**事前点名**
      （确定性、零误报），花屏的最终裁决仍靠人看成片。
    """
    if value is None:
        return _check("decode", "高分辨率解码路径", OK,
                      "MARQUEE_VAE_DECODE_PASSES 未设 —— 走默认 3 路中值解码（抗花屏）")
    try:
        passes = int(value)
    except (TypeError, ValueError):
        return _check("decode", "高分辨率解码路径", UNKNOWN,
                      "MARQUEE_VAE_DECODE_PASSES=%s 不是数字" % value,
                      "设成 3（或删掉该变量用默认值）")
    if passes < 3:
        return _check("decode", "高分辨率解码路径", WARN,
                      "MARQUEE_VAE_DECODE_PASSES=%d < 3：单路/少路解码，高分辨率段会留"
                      " 16×16 方块花屏（FIX5 实证）" % passes,
                      "删掉该变量或设回 3；若刻意要单路（求快），渲完务必逐帧看片",
                      severity=WARN)
    return _check("decode", "高分辨率解码路径", OK,
                  "MARQUEE_VAE_DECODE_PASSES=%d：多路中值解码，单路坏块可被投掉" % passes)


def _module_available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def check_optional(available):
    """可选依赖：缺了不报错，但**功能会静默消失**，所以必须提前说。

    这是本包唯一两处"装不上就悄悄降级"的地方，而降级恰好是无声的：

    * ``rapidocr_onnxruntime`` 缺失 → 防字幕质检直接返回空命中。用户会以为
      「这次没烧字」，实际是根本没扫。烧字是 H3 最常见的缺陷之一，这一条
      必须显式可见（见 ``subtitle_qc``）。
    * ``scenedetect`` 缺失 → 「源视频自动切分」退化成按时长均分，切点全靠猜。
      日志里有一行，但面板上看不出来。

    都只是 WARN：缺了照样能出片，只是少了这两层保障。
    """
    if not isinstance(available, dict):
        return _check("optional", "可选依赖（质检 / 自动切分）", UNKNOWN,
                      "无法探测", "在 ComfyUI 的 Python 里查看 pip list",
                      severity=WARN)
    missing = [name for name, present in available.items() if not present]
    if not missing:
        return _check("optional", "可选依赖（质检 / 自动切分）", OK,
                      "rapidocr 与 scenedetect 均可用", severity=WARN)
    labels = {"rapidocr": "防字幕质检（rapidocr-onnxruntime）",
              "scenedetect": "源视频自动切分（scenedetect）"}
    pip = {"rapidocr": "pip install rapidocr-onnxruntime",
           "scenedetect": 'pip install "scenedetect>=0.6.4,<0.8"'}
    return _check(
        "optional", "可选依赖（质检 / 自动切分）", WARN,
        "缺失：%s —— 对应功能会静默降级（质检=不扫描、切分=按时长均分）"
        % "、".join(labels.get(n, n) for n in missing),
        "在 ComfyUI 的 Python 里装：" + "；".join(pip.get(n, n) for n in missing),
        severity=WARN)


def live_context():
    """唯一的运行时适配层。每一格都独立 try，坏一格不影响其余检查。"""
    ctx = {
        "python": ".".join(str(v) for v in sys.version_info[:3]),
        "comfy": None,
        "core_nodes": None,
        "models": None,
        "output": None,
        "codec": {"av": _module_available("av"),
                  "torch": _module_available("torch")},
        # 高分辨率解码路径：单路（MARQUEE_VAE_DECODE_PASSES=1）会留 16×16 花屏，体检点名。
        "decode": os.environ.get("MARQUEE_VAE_DECODE_PASSES"),
        # 可选依赖：装不上不影响出片，但对应功能会**静默降级**（见 check_optional）。
        "optional": {"rapidocr": _module_available("rapidocr_onnxruntime"),
                     "scenedetect": _module_available("scenedetect")},
        "clip_guides": None,
        "clock": None,
    }
    try:
        import comfyui_version
        ctx["comfy"] = getattr(comfyui_version, "__version__", None)
    except Exception:
        pass
    try:
        import nodes as comfy_nodes
        mapping = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None)
        if isinstance(mapping, dict):
            ctx["core_nodes"] = set(mapping.keys())
    except Exception:
        pass
    try:
        import folder_paths
        ctx["models"] = {
            cat: list(folder_paths.get_filename_list(cat) or [])
            for cat in dict.fromkeys(cat for cat, _label, _prefixes in MODEL_GROUPS)
        }
    except Exception:
        pass
    try:
        from .session import output_root
        path = output_root()
        if path and os.path.isdir(path):
            free = None
            try:
                free = os.statvfs(path).f_bavail * os.statvfs(path).f_frsize
            except AttributeError:
                try:
                    import ctypes
                    free_bytes = ctypes.c_ulonglong(0)
                    ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                        ctypes.c_wchar_p(path), None,
                        ctypes.byref(free_bytes), None)
                    free = int(free_bytes.value)
                except Exception:
                    free = None
            ctx["output"] = {"path": path,
                             "writable": os.access(path, os.W_OK),
                             "free_bytes": free}
    except Exception:
        pass
    try:
        from .core.grid import chain_length, guide_length_up, on_both_clocks
        ctx["clock"] = {
            "chain_length": chain_length,
            "guide_length_up": guide_length_up,
            "on_both_clocks": on_both_clocks,
        }
    except Exception:
        pass
    try:
        # ★ 与上面分开两个 try：``h3.probe`` 要 import comfy，装了但版本不对时会抛。
        #   以前两块挤在同一个 try 里，探测一挂就把纯标准库的 ctx["clock"] 一起丢了
        #   —— 体检报告少一块，而用户看不出那是 comfy 的问题。
        from .h3.probe import assert_clip_guides_supported

        try:
            assert_clip_guides_supported()
            ctx["clip_guides"] = True
        except RuntimeError:
            ctx["clip_guides"] = False
        except Exception:
            ctx["clip_guides"] = None
    except Exception:
        pass
    return ctx


def collect(context=None):
    """返回可 JSON 序列化的体检报告。context=None 时使用真实运行时探测。"""
    ctx = live_context() if context is None else context
    checks = [
        check_python(ctx.get("python")),
        check_comfy(ctx.get("comfy")),
        check_core_nodes(ctx.get("core_nodes")),
        check_clip_guides(ctx.get("clip_guides")),
        check_models(ctx.get("models")),
        check_clock(ctx.get("clock")),
        check_output_dir(ctx.get("output")),
        check_codec(ctx.get("codec")),
        check_decode_parity(ctx.get("decode")),
        check_optional(ctx.get("optional")),
    ]
    counts = {s: 0 for s in _STATUSES}
    for c in checks:
        counts[c["status"]] += 1
    if counts[ERROR]:
        overall = ERROR
    elif counts[UNKNOWN]:
        overall = UNKNOWN
    elif counts[WARN]:
        overall = WARN
    else:
        overall = OK
    return {
        "schema_version": SCHEMA_VERSION,
        "status": overall,
        "counts": counts,
        "checks": checks,
        "environment": {
            # 只放版本/能力，不放路径、用户名、会话名。
            "python": str(ctx.get("python") or "未知"),
            "comfy": str(ctx.get("comfy") or "未知"),
            "plugin": "ComfyUI_Marquee_Director %s" % _plugin_version(),
        },
    }


def format_report(report):
    """给 H3Preflight 节点 / 日志用的纯文本版。中文、紧凑、可扫读。"""
    if not isinstance(report, dict):
        return "体检报告格式异常"
    icon = {OK: "✓", WARN: "!", ERROR: "×", UNKNOWN: "?"}
    lines = ["Marquee Director 体检：%s" % report.get("status", UNKNOWN)]
    for c in report.get("checks", []):
        lines.append("  [%s] %s — %s" % (
            icon.get(c.get("status"), "?"),
            c.get("label", ""), c.get("detail", "")))
        if c.get("status") in (WARN, ERROR) and c.get("fix"):
            lines.append("         建议：" + c["fix"])
    return "\n".join(lines)
