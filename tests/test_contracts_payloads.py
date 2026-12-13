# -*- coding: utf-8 -*-
"""载荷声明层（``contracts/payloads.py``）的结构守卫。

与 ``test_segment_key_golden.py`` 的分工：金标准管**摘要逐字节不变**（行为），这份管
**声明本身有没有退化**（结构）。两者都要有 —— 金标准抓不住"有人新加了一个字段、忘了
决定它进不进缓存键"，因为那种情况下所有既有输入算出的键还是对的。

跑法：python tests/test_contracts_payloads.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataclasses import fields                                    # noqa: E402

from marquee_director.contracts.payloads import (                 # noqa: E402
    Digests, FaceRefine, Refine, cache_keys, cache_view, from_wire, to_wire)

_fails = []


def check(cond, msg):
    if not cond:
        _fails.append(msg)
        print("  FAIL " + msg)


def test_every_field_declares_cache_intent():
    """① 每个字段必须**显式**说明自己进不进缓存键。

    这是本层存在的唯一理由。旧写法是"session.py 里那份枚举没抄到的字段就不进键"，
    于是"没写"和"故意不写"长得一模一样 —— 2026-10-14 那次漏收十项就是这么来的，
    症状是改修脸强度后静默复用旧段，不是报错。加字段时必须填 ``metadata={"cache": …}``，
    不填就红。
    """
    for cls in (Refine, FaceRefine):
        for f in fields(cls):
            if f.name == "extra":
                continue
            check("cache" in f.metadata,
                  "%s.%s 没有声明 metadata['cache'] —— 进不进缓存键必须写出来"
                  % (cls.__name__, f.name))
            check(f.metadata.get("cache") in (True, False, "paired"),
                  "%s.%s 的 cache 标记 %r 不是 True/False/'paired'"
                  % (cls.__name__, f.name, f.metadata.get("cache")))
    print("PASS ① %d + %d 个字段全部显式声明了缓存归属"
          % (len(fields(Refine)) - 1, len(fields(FaceRefine)) - 1))


def test_cache_field_sets():
    """② 进键的字段集合就是历史上那两套，一个不多一个不少。

    ``clear_vram`` 不在里面（KEY-11：显存策略不改变像素，进了就等于"换个清显存习惯
    要重烧全片"）；修脸的 ``mask_dilation`` / ``colour_match`` 也不在（生产者里写死
    成常量，不是控件）。
    """
    check(cache_keys(Refine) == ("sigmas", "model", "passes", "sampler", "seed_mode",
                                 "seed"),
          "Refine 进键字段集变了：%s" % (cache_keys(Refine),))
    check("clear_vram" not in cache_keys(Refine),
          "clear_vram 竟然进了缓存键 —— 既有会话的二采段会全量重渲")
    face = cache_keys(FaceRefine)
    check(len(face) == 23, "FaceRefine 进键字段应有 23 个，现在 %d 个：%s" % (len(face), face))
    for name in ("quality_check", "max_attempts", "identity_floor", "detail_floor",
                 "stability_floor", "adaptive_denoise", "strength_small_face",
                 "strength_large_face", "face_px_small", "face_px_large"):
        check(name in face,
              "FaceRefine.%s 又不进缓存键了 —— 这正是 2026-10-14 修掉的静默复用" % name)
    for name in ("mask_dilation", "colour_match"):
        check(name not in face,
              "FaceRefine.%s 进了缓存键 —— 它在生产者里还是常量，进键只会让既有修脸段白重渲"
              % name)
    print("PASS ② 两套进键字段集与历史一致（Refine 6 项 / FaceRefine 23 项）")


class _Ctx(Digests):
    """真 ``Digests`` 子类，只是把摘要换成可断言的字符串。

    用子类而不是随手造的鸭子类型：``Digests`` 的字段名一旦改了，这里立刻崩，
    而鸭子类型会一路带到运行时。
    """

    def __init__(self):
        super().__init__(digest=self._digest, model_digest=self._model_digest,
                         main_model="MAIN")

    def _digest(self, value):
        return "D(%r)" % (value,)

    def _model_digest(self, value):
        return "M(%r)" % (value,)


def test_cache_view_values():
    """③ 归一化行为：四位取整、None→0、canvas 合成、二采模型回落到主模型。"""
    ctx = _Ctx()
    view = cache_view(from_wire(Refine, {"sigmas": [1.0], "passes": None, "seed": "7",
                                         "sampler": None, "seed_mode": "跟随一采",
                                         "clear_vram": True}), ctx)
    check(view == {"sigmas": "D([1.0])", "model": "M('MAIN')", "passes": 1,
                   "sampler": 0, "seed_mode": "跟随一采", "seed": 7},
          "Refine 缓存视图不对：%s" % view)
    check("clear_vram" not in view, "clear_vram 漏进了缓存视图")

    view2 = cache_view(from_wire(Refine, {"sigmas": [0.5], "model": "REFINE"}), ctx)
    check(view2["model"] == "M('REFINE')", "接了二采模型却没体现到键里：%s" % view2["model"])

    face = cache_view(from_wire(FaceRefine, {
        "sigmas": [0.2], "canvas_width": 512.0, "canvas_height": 768.0,
        "confidence": 0.123456, "blend": None, "max_attempts": 2.0,
        "adaptive_denoise": 1, "detector": None}), ctx)
    check(face["canvas"] == [512, 768], "canvas 合成项形态变了（必须是 [w, h]）：%s"
          % face["canvas"])
    check(face["confidence"] == 0.1235, "confidence 未四位取整：%s" % face["confidence"])
    check(face["blend"] == 0.0, "blend=None 应归一到 0.0：%s" % face["blend"])
    check(face["detector"] == "", "detector=None 应归一到空串：%r" % face["detector"])
    check(face["adaptive_denoise"] is True, "adaptive_denoise 未转 bool")
    check(face["max_attempts"] == 2, "max_attempts 未转 int")
    print("PASS ③ 归一化与历史表达式逐条对齐")


def test_from_wire_semantics():
    """④ 接入门槛与未知键透传 —— 这两条错了就是"整片重渲"或"改配置没反应"。"""
    check(from_wire(Refine, None) is None, "None 应当判成'没接二采'")
    check(from_wire(Refine, "junk") is None, "非 dict 非实例应当判成'没接二采'")
    check(from_wire(Refine, Refine(sigmas=[1.0])) is not None, "已经是实例还要能接住")

    # 未知键不许静默丢：老会话的载荷可能带着本版本不再读的键，
    # 丢了它们，回写给下游就不是同一份 dict 了。
    payload = {"sigmas": [1.0], "future_knob": 9, "legacy": {"a": 1}}
    obj = from_wire(Refine, payload)
    check(dict(obj.extra) == {"future_knob": 9, "legacy": {"a": 1}},
          "未声明的键被丢了：%s" % dict(obj.extra or {}))
    back = to_wire(obj)
    for k, v in payload.items():
        check(k in back and back[k] == v, "回写丢了 %s：%s" % (k, back))
    print("PASS ④ 接入门槛 + 未知键无损往返")


def test_frozen_and_no_tensor_equality():
    """⑤ 冻结 + 不做值比较。

    ``eq=False`` 不是洁癖：载荷里的 ``sigmas`` 是张量，dataclass 默认的逐字段 ``==``
    会让 ``Refine(a) == Refine(b)`` 抛 ``Boolean value of Tensor``，而调用点往往只是
    "顺手比一下两个设置一样不一样"。
    """
    a = Refine(sigmas=[1.0])
    check(Refine.__eq__ is object.__eq__, "载荷类竟然有了值比较")
    try:
        a.clear_vram = True
    except Exception:
        frozen = True
    else:
        frozen = False
    check(frozen, "载荷居然可写 —— 它会被下游就地改掉")
    print("PASS ⑤ 载荷不可变、不做张量值比较")


if __name__ == "__main__":
    test_every_field_declares_cache_intent()
    test_cache_field_sets()
    test_cache_view_values()
    test_from_wire_semantics()
    test_frozen_and_no_tensor_equality()
    if _fails:
        print("\n发现 %d 处载荷声明问题：" % len(_fails))
        for f in _fails:
            print("  - " + f)
        sys.exit(1)
    print("\n全部通过：io.Custom 载荷的缓存归属只有一份声明，且不可静默绕过。")
