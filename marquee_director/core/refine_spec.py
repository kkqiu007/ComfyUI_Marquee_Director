# -*- coding: utf-8 -*-
"""二采精修（``H3_REFINE``）的控件哨兵值与种子解算（T0）。

这几个字符串被**三方**共用：``refine_nodes`` 拿它们出下拉控件、``engine`` 拿它们判分支、
``session`` 拿它们算缓存键。写三份字面量迟早有一处拼错，而拼错的后果不是报错，是
**缓存键静默失效** —— 用户每次都全量重渲，且没有任何一行日志说明为什么。

所以它们只有这一处定义，值本身是**线上格式**：改了就是让所有已存工作流的下拉框落到
"不在选项里"，并作废所有已渲段的 refine 键。
"""

from __future__ import annotations

#: 采样器下拉里的"跟一采一样"。载荷里存 ``None`` 而不是 sampler 对象：对象每次运行
#: 新建、repr 带内存地址，直接进缓存键会让缓存永远不命中（见 ``refine_nodes.execute``）。
REFINE_FOLLOW_SAMPLER = "跟随一采采样器"

REFINE_SEED_FOLLOW = "跟随一采"
REFINE_SEED_OFFSET = "一采+1"
REFINE_SEED_INDEPENDENT = "独立种子"

#: 下拉选项顺序即 UI 顺序，也是 ``widgets_values`` 里这个控件的位置语义，别重排。
REFINE_SEED_MODES = (REFINE_SEED_FOLLOW, REFINE_SEED_OFFSET, REFINE_SEED_INDEPENDENT)

#: ComfyUI 的 seed 上限口径。与 ``engine`` 原实现保持同一个模数，**不许换成 2^64**
#: —— 种子进缓存键，改掩码就是作废所有已渲段。
_SEED_MODULUS = 1 << 63


def resolve_refine_seed(seed_mode: str, first_pass_seed: int, refine_seed: int) -> int:
    """二采用哪个种子（原 ``engine._refine_seed``，逐位保持）。

    * ``跟随一采`` —— 与本段一采同种子：两次采样落在同一条噪声轨迹上，二采是在一采
      的结果上继续收敛，画面最稳，也是默认。
    * ``一采+1`` —— 与本段错开一号：想让二采真正引入一点新变化时用。
    * ``独立种子`` —— 完全用面板上那个 ``refine_seed``，与一采无关。

    未知取值一律退回 ``跟随一采``：这是枚举控件，出现未知值说明载荷是手改的或来自
    更老的版本，此时最稳的行为是默认值而不是抛异常（异常会让整条链渲不出来）。
    """
    if seed_mode == REFINE_SEED_INDEPENDENT:
        return int(refine_seed or 0)
    if seed_mode == REFINE_SEED_OFFSET:
        return (int(first_pass_seed) + 1) % _SEED_MODULUS
    return int(first_pass_seed)
