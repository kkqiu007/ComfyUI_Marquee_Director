# -*- coding: utf-8 -*-
"""低噪补步 sigma 加密（P0 · 借鉴 MiniMax-H3 社区两条工作流的实测配方）。

背景
----
两条参考工作流都在主采样表的**低噪区补 1 步**来治「糊」与「玻璃感」：

* 「真·上下文无缝无色差长视频」用 ``ExtendIntermediateSigmas(2, 0.65, 0, linear)``，
  备注「simple 加一步 linear 才能不糊，beta 可不加」；
* 「黑科技加速双采 self-lift」用 ``H3SigmaRefiner(extra_steps=1,
  start_at_sigma=0.7, spacing=cosine)``，在低噪区按余弦加密。

本模块把这条配方做成一个**独立的 SIGMAS 后处理节点**：接在
``BasicScheduler`` / ``ManualSigmas`` 之后，输出可直接喂给
``H3ChainSettings.sigmas`` 或 ``H3Refine.sigmas``。

为什么不改 ``H3ChainSettings`` / ``H3Refine`` 的 schema
------------------------------------------------------
sigma 表本来就是一条独立的 SIGMAS 连线，插一个后处理节点不需要动任何既有
节点的控件顺序（控件顺序即 ``widgets_values`` 对齐顺序，插一个就会让所有已存
工作流错位）。不接这个节点 = 原表直通，既有会话逐字节不变。

与 TeaCache 步数守卫的关系
--------------------------
``teacache.wrap`` 的 ``total_steps`` 是从**当前 settings 里真实的 sigmas** 推导的
（``teacache._steps_of``，见 ``teacache.py``），所以只要补步后的表进了
``H3ChainSettings.sigmas`` / ``H3Refine.sigmas``，守卫自动按补步后的步数算，
不会把缓存打到定细节的末几步。这一点由 ``tests/test_p0_sigma_and_lab.py`` 钉住。

但**读数与判据**不会自动跟上：``engine._sampler_label`` 数的是表长，补 2 步就把
「euler + 8 步」那档实测判据（TurboFusion w6a8 整段 NaN）数成「euler + 10 步」，
警告会**静默消失**。所以补完步的张量上挂着 ``h3_sigma_nominal_steps`` /
``h3_sigma_extra_steps`` 两个属性，让 engine 那边既能继续按标称那条链判风险，
又能把「实跑几步」如实写进日志。
"""

from __future__ import annotations

import math

from .core.log import log, warn

SPACING_OPTIONS = ("cosine", "linear")


def _to_list(sigmas):
    """把 ComfyUI 的 SIGMAS（torch.Tensor 1D）或纯 list 转成 float 列表。"""
    if hasattr(sigmas, "detach"):
        return [float(x) for x in sigmas.detach().cpu().tolist()]
    return [float(x) for x in sigmas]


def _restore(sigmas, values):
    """按输入类型还原：tensor 保留 device/dtype，list 仍是 list。"""
    if hasattr(sigmas, "detach"):
        import torch
        return torch.tensor(values, device=sigmas.device, dtype=sigmas.dtype)
    return values


def refine_sigma_values(values, extra_steps, start_at_sigma,
                        end_at_sigma=0.0, spacing="cosine", stats=None):
    """对低噪区（sigma <= ``start_at_sigma``）局部加密 ``extra_steps`` 步。

    纯数值实现，返回新的 float 列表；不需要加密时**返回入参列表本身**（供调用方
    按 ``is`` 判断直通，保证逐字节不变的分支没有数值漂移）。

    算法：
    * 找第一个 ``sigma <= start_at_sigma`` 的索引 ``idx``；找不到、或低噪区只剩
      最后一步（0.0）时，无可加密，直通。
    * ``head = values[:idx]`` 原样保留 —— 高噪区定结构，一步都不动。
    * 把 ``[values[idx], ..., values[-1]]`` 这段用 ``原长度 + extra_steps`` 个
      点按 ``cosine`` / ``linear`` 曲线重新分布，起点 A=values[idx]、终点
      B=max(end_at_sigma, values[-1])。
    * ``cosine`` 在首尾（尤其趋近 0）更密，消噪最丝滑；``linear`` 均匀。
    * ``end_at_sigma > 0`` 且原表以 0.0 收尾时，补完还要接回绝对收敛点 0.0，
      所以表长是 ``原长度 + extra_steps + 1``（默认 ``end_at_sigma=0`` 时正好
      是 ``+ extra_steps``）。

    ``stats`` 传字典就地把 ``head``（原样保留的高噪点数）与 ``added``（插了几个点）
    写进去，给调用方出如实的读数。
    """
    values = list(values)
    extra = int(extra_steps or 0)
    if stats is not None:
        stats.update({"head": None, "added": 0})
    if extra <= 0 or len(values) < 3:
        return values

    idx = -1
    for i, s in enumerate(values):
        if s <= float(start_at_sigma):
            idx = i
            break
    if idx == -1 or idx >= len(values) - 1:
        return values

    a = values[idx]
    b = max(float(end_at_sigma), values[-1])
    new_tail_len = (len(values) - idx) + extra
    if new_tail_len < 2:
        return values

    tail = []
    for k in range(new_tail_len):
        t = k / float(new_tail_len - 1)
        if spacing == "cosine":
            factor = (1.0 - math.cos(t * math.pi)) / 2.0
        else:  # linear
            factor = t
        tail.append(a + (b - a) * factor)

    # 原表以 0.0 收尾且 B > 0 时，补回绝对收敛点 0.0（与参考实现一致）。
    if values[-1] == 0.0 and b > 0.0:
        tail.append(0.0)
    out = values[:idx] + tail
    if stats is not None:
        stats.update({"head": idx, "added": len(out) - len(values)})
    return out


def _mark_provenance(sigmas, nominal, extra):
    """把「标称步数 / 插了几个点」挂在返回的 SIGMAS 上，只给诊断用。

    ``engine._sampler_label`` 与 ``_sampler_risk_note`` 靠它把「euler + 8 步」这类
    **有实测支撑的**判据继续按补步前的那条链命中，同时把真实 forward 次数写进读数
    （本包 12-05 记过「写 8 步实跑 10 步」这类标题与实际值不一致的账）。
    属性是尽力而为：张量过一道 ``.to()`` / 算术就丢，丢了判据退回按表长数步数，
    等于没有补步前的行为 —— 只会少说，不会多说。
    """
    try:
        sigmas.h3_sigma_nominal_steps = int(nominal)
        sigmas.h3_sigma_extra_steps = int(extra)
    except (AttributeError, TypeError):
        pass


def refine_sigmas(sigmas, extra_steps=1, start_at_sigma=0.7,
                  end_at_sigma=0.0, spacing="cosine"):
    """SIGMAS 入口：直通时原样返回，加密时按输入类型还原并挂上标称步数。"""
    if int(extra_steps or 0) <= 0:
        return sigmas
    values = _to_list(sigmas)
    stats = {}
    out = refine_sigma_values(values, extra_steps, start_at_sigma,
                              end_at_sigma, spacing, stats=stats)
    if out is values or out == values:
        warn("h3 低噪补步：extra_steps=%s 却一个点都没补 —— 表里找不到「sigma≤%.2f "
             "且后面还剩步」的位置（表长 %d，最低的非零 sigma 已经比阈值还低就是这种）。"
             "原表直通。", extra_steps, float(start_at_sigma), len(values))
        return sigmas
    result = _restore(sigmas, out)
    _mark_provenance(result, nominal=max(0, len(values) - 1),
                     extra=len(out) - len(values))
    if stats.get("head") == 0:
        warn("h3 低噪补步：阈值 %.2f 不比表里最大的 sigma 小，整条表被重排 —— "
             "高噪区一步都没保留。蒸馏 LoRA 只在它自己那条轨迹上是对的，这等于换了"
             "配方；要只加密低噪尾段，把阈值压到表内最大值以下（典型 0.5~0.7）。",
             float(start_at_sigma))
    else:
        log("h3 低噪补步：%d 步 → %d 步（%s 加密，插在 sigma≤%.2f 之后，前 %d 个"
            "高噪点原样保留）。", len(values) - 1, len(out) - 1, spacing,
            float(start_at_sigma), int(stats.get("head") or 0))
    return result
