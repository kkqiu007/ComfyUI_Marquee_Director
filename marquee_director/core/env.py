# -*- coding: utf-8 -*-
"""``MARQUEE_*`` 环境变量的安全读取（T0）。

★ 这些数字全在**模块顶层**求值，也就是 import 期。裸 ``int(os.environ[...])``
遇到 ``MARQUEE_H264_GOP=abc``（或从 shell 带出来的 ``24\r``）会在 import 阶段抛
``ValueError``，ComfyUI 于是把整个节点包报成 import failed —— 一个笔误让**所有**
H3 节点从菜单里消失，比那个变量写错本身严重得多。

所以这里承诺的行为是：写错 → 警告 + 回默认值 + 钳进区间，绝不抛。
"""

from __future__ import annotations

import os

from .log import warn


def _clamp_int(value: int, lo, hi) -> int:
    if lo is not None:
        value = max(int(lo), int(value))
    if hi is not None:
        value = min(int(hi), int(value))
    return int(value)


def env_int(name: str, default: int, lo=None, hi=None) -> int:
    """读一个整数旋钮，非法值退回 ``default``（再钳进 ``[lo, hi]``）。"""
    raw = os.environ.get(name)
    try:
        value = default if raw is None or str(raw).strip() == "" else int(str(raw).strip())
    except (TypeError, ValueError):
        warn("%s=%r 不是整数，按默认值 %s 处理。", name, raw, default)
        return _clamp_int(default, lo, hi)
    return _clamp_int(value, lo, hi)


def env_float(name: str, default: float, lo=None, hi=None) -> float:
    """:func:`env_int` 的浮点版（CRF、混音电平这类旋钮）。"""
    raw = os.environ.get(name)
    try:
        value = default if raw is None or str(raw).strip() == "" else float(str(raw).strip())
    except (TypeError, ValueError):
        warn("%s=%r 不是数字，按默认值 %s 处理。", name, raw, default)
        value = float(default)
    if lo is not None:
        value = max(float(lo), value)
    if hi is not None:
        value = min(float(hi), value)
    return float(value)


_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"0", "false", "no", "off"})


def env_bool(name: str, default: bool = False) -> bool:
    """读取布尔环境变量；空串走默认，非法值告警并退回默认。"""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return bool(default)
    text = str(raw).strip().lower()
    if text in _BOOL_TRUE:
        return True
    if text in _BOOL_FALSE:
        return False
    warn("%s=%r 不是布尔值，按默认值 %s 处理。", name, raw, default)
    return bool(default)
