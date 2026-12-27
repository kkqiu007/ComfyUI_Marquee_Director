# -*- coding: utf-8 -*-
"""四种 ``io.Custom`` 载荷的 typed 声明。

本模块**不 import torch / comfy**：张量一律按不透明对象透传，摘要由调用方注入的
``Digests`` 提供。于是缓存键的字段集可以在离线、无显存的环境里被读取与断言，而这正是
它最需要的（``tests/test_segment_key_golden.py`` 就建在这上面）。

一句话规则：**一个字段要不要进缓存键，就写在这个字段自己身上**（``field(metadata=…)``），
不再有第二份手写枚举。理由见 ``contracts/__init__.py``。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Callable, Mapping


# ── 归一化器 ─────────────────────────────────────────────────────────────
# 每个缓存键字段挑一个归一化器。它们**不是**风格问题：
#   * 不四舍五入 → 0.5 与 0.50001 判成两回事，浮点噪声引发无谓重渲；
#   * 不转 int/str → JSON 里 None 与 0、"" 与 None 混着用，同一设置两种键；
#   * 摘要 → 张量进不了 json.dumps（真进会 TypeError，见 KEY-06 为什么必须摘要）。
def _raw(value, ctx) -> Any:
    return value


def _int(value, ctx) -> int:
    return int(value or 0)


def _int_or_one(value, ctx) -> int:
    return int(value or 1)


def _round4(value, ctx) -> float:
    return round(float(value or 0.0), 4)


def _bool(value, ctx) -> bool:
    return bool(value)


def _text(value, ctx) -> str:
    return str(value or "")


def _name_or_zero(value, ctx) -> Any:
    """采样器存的是**名字**；没选就是 0。

    存对象不行：``repr`` 带内存地址，每次运行都换 → 缓存永不命中。
    """
    return value or 0


def _digest(value, ctx) -> str:
    return ctx.digest(value)


def _model_or_main(value, ctx) -> str:
    """二采自己的模型；没接就摘要主模型 —— 让"接/不接二采模型"两种情形分得开。"""
    return ctx.model_digest(value or ctx.main_model)


# ``eq=False``：载荷里揣着张量，torch 的 ``==`` 返回张量会让默认 ``__eq__`` 直接抛；
# 值相等在这里也没有意义（同一份设置每次运行都是新对象）。三个类共用这一条理由。
@dataclass(frozen=True, eq=False)
class Digests:
    """注入的摘要后端，通常就是 ``session`` 里那对函数。"""

    digest: Callable[[Any], str]
    model_digest: Callable[[Any], str]
    main_model: Any = None


# ── 二采精修（H3_REFINE） ────────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class Refine:
    """``H3Refine.execute`` 下发的那份 dict（refine_nodes.py:156-168）。

    缓存列标注：**进** = 参与 ``segment_key``；**不进** = 刻意排除，理由写在字段注释里。
    """

    sigmas: Any = field(default=None, metadata={"cache": True, "norm": _digest})
    model: Any = field(default=None, metadata={"cache": True, "norm": _model_or_main})
    passes: int = field(default=1, metadata={"cache": True, "norm": _int_or_one})
    sampler: Any = field(default=None, metadata={"cache": True, "norm": _name_or_zero})
    seed_mode: str = field(default="", metadata={"cache": True, "norm": _raw})
    seed: int = field(default=0, metadata={"cache": True, "norm": _int})
    # 显存策略，**不是**渲染参数：勾上不改变一个像素。进了键就等于"换个清显存的
    # 习惯要重烧全片"。KEY-11 靠这一条成立。
    clear_vram: bool = field(default=False, metadata={"cache": False, "wire": True})
    # v0.50 原生 3D latent upscale：由 session.segment_key 在真正启用时显式并入
    # payload["refine"]["upscale"]，避免改变既有 cache_keys(Refine) 契约。
    latent_upscale_model: Any = field(default=None, metadata={"cache": False, "wire": True})
    upscale_width: int = field(default=0, metadata={"cache": False, "wire": True})
    upscale_height: int = field(default=0, metadata={"cache": False, "wire": True})
    refine_mode: str = field(default="post_refine", metadata={"cache": False, "wire": True})
    selflift_lowres_scale: float = field(default=0.625, metadata={"cache": False, "wire": True})
    selflift_transition_step: int = field(default=6, metadata={"cache": False, "wire": True})
    selflift_highres_tiling: str = field(default="auto", metadata={"cache": False, "wire": True})
    # 生产者写来的、本类没声明的键原样留在这里，回写时一起还回去（见 from_wire）。
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False,
                                     metadata={"wire": "spread"})


# ── 修脸（H3_FACE_REFINE） ───────────────────────────────────────────────
@dataclass(frozen=True, eq=False)
class FaceRefine:
    """``H3FaceRefine.execute`` 下发的 26 键（face_refine.py:1011-1040）。

    今天 ``segment_key`` 收了其中 23 项。剩下两项（``mask_dilation`` / ``colour_match``）
    在生产者里是**写死的常量** 16 / 1.0，不是控件，所以旧枚举里没有它们 —— 这不是漏收，
    但它是"缺席即语义"的另一处：一旦哪天把它们做成控件，进键与否必须显式决定。
    这里把两项标成 ``cache: False`` 并留着注释，是为了让下一次改动必须路过这里。
    """

    sigmas: Any = field(default=None, metadata={"cache": True, "norm": _digest})
    detector: str = field(default="", metadata={"cache": True, "norm": _text})
    confidence: float = field(default=0.0, metadata={"cache": True, "norm": _round4})
    select: str = field(default="", metadata={"cache": True, "norm": _raw})
    crop_factor: float = field(default=0.0, metadata={"cache": True, "norm": _round4})
    canvas_mode: str = field(default="", metadata={"cache": True, "norm": _raw})
    # canvas_width / canvas_height 今天合成一个 "canvas": [w, h] 项。重写时**不许**
    # 顺手拆成两个独立键 —— 那会让既有会话的修脸段全部 miss。
    canvas_width: int = field(default=0, metadata={"cache": True, "norm": _int,
                                                   "as": "canvas",
                                                   "pair": "canvas_height"})
    canvas_height: int = field(default=0, metadata={"cache": "paired"})
    sampler: Any = field(default=None, metadata={"cache": True, "norm": _name_or_zero})
    seed_mode: str = field(default="", metadata={"cache": True, "norm": _raw})
    paste_region: str = field(default="", metadata={"cache": True, "norm": _raw})
    feather: int = field(default=0, metadata={"cache": True, "norm": _int})
    blend: float = field(default=0.0, metadata={"cache": True, "norm": _round4})
    seam_fade: Any = field(default=None, metadata={"cache": True, "norm": _raw})
    mask_dilation: int = field(default=16, metadata={"cache": False, "wire": True,
                                                    "producer": "constant"})
    colour_match: float = field(default=1.0, metadata={"cache": False, "wire": True,
                                                       "producer": "constant"})
    # ★ 质量闭环 + 强度插值十项。session.py:434 那段注释记录了它们**曾经漏收**：
    #   生产者一直下发，缓存键没读，于是"开着 resume 调修脸强度"直接复用旧段 ——
    #   不是报错，是静默出与设置不符的成片。这十项是"漏一项的代价"最直白的教材。
    quality_check: bool = field(default=False, metadata={"cache": True, "norm": _bool})
    max_attempts: int = field(default=0, metadata={"cache": True, "norm": _int})
    identity_floor: float = field(default=0.0, metadata={"cache": True, "norm": _round4})
    detail_floor: float = field(default=0.0, metadata={"cache": True, "norm": _round4})
    stability_floor: float = field(default=0.0, metadata={"cache": True, "norm": _round4})
    adaptive_denoise: bool = field(default=False, metadata={"cache": True, "norm": _bool})
    strength_small_face: float = field(default=0.0,
                                       metadata={"cache": True, "norm": _round4})
    strength_large_face: float = field(default=0.0,
                                       metadata={"cache": True, "norm": _round4})
    face_px_small: int = field(default=0, metadata={"cache": True, "norm": _int})
    face_px_large: int = field(default=0, metadata={"cache": True, "norm": _int})
    extra: Mapping[str, Any] = field(default_factory=dict, repr=False,
                                     metadata={"wire": "spread"})


# ── 从声明推导缓存视图 ───────────────────────────────────────────────────
def cache_keys(cls) -> tuple:
    """这个载荷里**会进缓存键**的字段名（按声明顺序）。

    给测试与评审用：想知道"加个字段要不要进键"，看这条列表的长度变化就知道漏没漏。
    """
    return tuple(f.name for f in fields(cls) if f.metadata.get("cache") is True)


def cache_view(obj, ctx: Digests) -> dict:
    """载荷 → ``segment_key`` 要的那份子 dict。

    完全由 ``field(metadata=…)`` 推导，**没有任何第二份字段清单**。这是本模块存在的
    理由：旧实现靠 ``session.py`` 里手抄的 23 行枚举，抄漏就是静默复用旧像素。

    与旧行为逐字节一致的前提：归一化器与旧枚举里的表达式一一对应，由
    ``tests/test_segment_key_golden.py`` 钉住。字段声明顺序无关 —— 旧代码走
    ``json.dumps(..., sort_keys=True)``，所以键序不进摘要。
    """
    out = {}
    for f in fields(type(obj)):
        if f.metadata.get("cache") is not True:
            continue
        norm = f.metadata.get("norm", _raw)
        pair = f.metadata.get("pair")
        name = f.metadata.get("as", f.name)
        if pair:
            # 合成项（今天只有修脸的 canvas 对）：键名与元素顺序都照旧，
            # **不许**为了消除这个特例而改动既有会话的键形态。
            out[name] = [norm(getattr(obj, f.name), ctx),
                         norm(getattr(obj, pair, 0), ctx)]
        else:
            out[name] = norm(getattr(obj, f.name), ctx)
    return out


def from_wire(cls, value):
    """裸 dict / 已是 dataclass / ``None`` → 声明过的载荷对象。

    三条口径与旧代码完全一致，否则"接了但没接噪声表"这类分支会翻：

    * ``None`` / 非 dict → ``None``（``segment_key`` 里那个 ``isinstance(x, dict)``）。
    * 键名对不上的条目塞进 ``extra`` 原样带回去，**不静默丢** —— 老会话的载荷可能带
      着本版本已经不读的键，丢了它就再也写不回同一个人读得懂的 dict。
    """
    if value is None:
        return None
    if isinstance(value, cls):
        return value
    if not isinstance(value, dict):
        return None
    names = {f.name for f in fields(cls) if f.name != "extra"}
    kwargs = {k: v for k, v in value.items() if k in names}
    extra = {k: v for k, v in value.items() if k not in names}
    return cls(**kwargs, extra=extra)


def to_wire(obj) -> dict:
    """回写成裸 dict（下游仍按 dict 读的老路径用）。未声明的键一并带回。"""
    out = {}
    for f in fields(type(obj)):
        if f.name == "extra":
            continue
        out[f.name] = getattr(obj, f.name)
    out.update(obj.extra or {})
    return out


__all__ = ["Digests", "Refine", "FaceRefine", "cache_keys", "cache_view",
           "from_wire", "to_wire"]
