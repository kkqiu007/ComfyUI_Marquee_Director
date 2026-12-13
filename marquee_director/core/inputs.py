# -*- coding: utf-8 -*-
"""Autogrow 输入口的展开与配对（T0）。"""

from __future__ import annotations

from typing import Dict, List, Tuple


def ordered_autogrow(values: Dict[str, object]) -> List[Tuple[int, object]]:
    """把 autogrow 的 ``{"image_0": t, "image_3": t}`` 还原成带序数的有序对。

    返回 ``[(ordinal, value), ...]``，未连线的槽位被丢掉，但**序数必须保留**。

    ★ 不许压实成 ``[value, value]``。``<Picture N>`` / ``<Video N>`` / ``<Audio N>``
      是按槽位编号写进提示词的，压实会把每个引用绑到错一张图上 —— 表现是**换脸**，
      而且只在"中间某个槽没接"的工作流里出现，最容易漏测。同一个序数要被
      图像 / 视频 / 音频三条链路共用（见 ``engine`` 与 ``director`` 的调用点）。

    名字尾巴不是数字时（手工拼出来的键）按 ``0`` 处理，不抛 —— 这个函数跑在
    渲染路径上，一个键名不该毁掉四十分钟。
    """
    out: List[Tuple[int, object]] = []
    for name, value in (values or {}).items():
        if value is None:
            continue
        tail = name.rsplit("_", 1)[-1]
        try:
            ordinal = int(tail)
        except ValueError:
            ordinal = 0
        out.append((ordinal, value))
    out.sort(key=lambda kv: kv[0])
    return out
