# -*- coding: utf-8 -*-
"""拼接口径的唯一出处：接缝处每段要裁掉几帧、成片该有多少帧。

★ 为什么单独成模块（2026-12-05，实测会话 ``PROJECT_NAME_FIX3``）：

  这条口径原本在四个地方各写一遍 —— ``director._join_parts``（真正拼接）、
  ``director._summarize_chain`` 与 ``nodes._summarize``（成片帧数播报）、
  ``tools/check_seam_continuity.py``（体检时"规划说这里有几帧回放"）。
  体检那份是**独立推出来的**，于是错了两层：

    1. manifest 的 ``index`` 是 **0 基**（``seg_01`` ↔ index 0），段文件名是
       1 基，而它拿文件名数字去查 ``index`` 键的表；
    2. ``handoff`` 属于**交出方**，它按"本段自己的 handoff"查。

  两层错位对 39/39/39/39/0 这种等长规划只暴露最后两道接缝：第 4 道查到第 5 段
  的 0，于是探针把一道**真实存在的跳变**判成「规划里就是硬切，不必处理」——
  体检工具最危险的失效形状不是误报，是**免检**。

  所以口径搬进 ``core``（零依赖、能离线 import），拼接、播报、体检读同一份。
"""

from __future__ import annotations

import os

__all__ = ["seam_skip", "join_parts", "film_frame_count"]


def seam_skip(records, index, chain_dir=None, tail_frames=None):
    """第 ``index`` 段拼进成片时要从**开头**裁掉多少帧。

    三条规则，少一条成片里就多一段重复镜头：

      1. 第一段没有上一段 → 0。
      2. **本段**标了 ``hard_cut`` → 0。硬切段自己不回放，可上一段的
         ``handoff`` 照旧写着 39；只看上一段就把每道硬切都吃掉下一段
         1.6 秒真开头（v0.1 之前正是这么错的，见 ``director._join_parts``
         当年留下的注释）。
      3. 其余情况裁的是**上一段交出来**的 ``handoff`` —— 这个字段属于交出方，
         不属于接收方（``film_frame_count`` 的"减去 ``handoff[:-1]``"就是它）。

    ``tail_frames`` 是兜底探针（``index -> 帧数``）：磁盘补齐的记录可能没写
    ``handoff`` 只写了 ``has_tail``，不知道裁多少就等于每个接缝多一段重复开头，
    宁可多探一次。不传就不兜底。
    """
    if index <= 0 or index >= len(records):
        return 0
    record = records[index]
    if record.get("hard_cut"):
        return 0
    prev = records[index - 1]
    skip = int(prev.get("handoff") or 0)
    if not skip and prev.get("has_tail") and chain_dir and tail_frames is not None:
        skip = int(tail_frames(index - 1) or 0)
    return skip


def join_parts(records, chain_dir, tail_frames=None):
    """``[(段文件路径, 要裁掉的帧数)]``，拼接顺序即成片顺序。

    段文件缺失直接 ``FileNotFoundError``：拼不出来是硬故障，不要静默少一段。
    """
    parts = []
    for index, record in enumerate(records or ()):
        path = os.path.join(chain_dir, record["file"])
        if not os.path.exists(path):
            raise FileNotFoundError(
                "segment %d missing: %s" % (index + 1, path))
        parts.append((path, seam_skip(records, index, chain_dir, tail_frames)))
    return parts


def film_frame_count(records, chain_dir=None, tail_frames=None):
    """成片帧数 = 各段长度之和 − 各接缝真正裁掉的帧数。

    ★ 与 ``sum(length) - sum(handoff[:-1])`` 的差别只在有 ``hard_cut`` 段时
      出现（那种接缝不裁帧）。用"段数×第一段 handoff"估算的写法在有硬切、或
      逐镜尾巴不等长时会算出错的帧数，别再用那种写法。
    """
    kept = sum(int(r.get("length") or 0) for r in records or ())
    dropped = sum(seam_skip(records, i, chain_dir, tail_frames)
                  for i in range(1, len(records or ())))
    return kept - dropped
