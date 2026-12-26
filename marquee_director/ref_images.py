"""H3 参考图槽位模型 —— **槽位序号 == 提示词里 ``<Picture N>`` 的 N**。

设计来源
--------
``ComfyUI_MiniMaxH3_Director/lib/ref_images.py`` 用**固定编号输入**
``reference_image_0 … reference_image_8``，槽位序号直接就是 ``<Picture N>``
的 N，中间不留空、不重新编号、不压实。本模块把这套语义搬到
``ComfyUI_Marquee_Director``：

* 节点侧仍然是 ComfyUI 的 Autogrow（``ref_images.ref_image_0..8``），
  **输入布局一个字都不改**，既有工作流照常打开、不用重新接线；
* 但取值改成**稀疏字典** ``{槽号: tensor}``，不再把没接线的口压实丢掉。

为什么必须改
------------
旧实现用 ``common.ordered_autogrow()`` 拿到 ``[(序号, tensor), …]`` 之后只留
tensor 组成 list（压实），再按 ``pool[index - 1]`` 取图。于是：:

    接了 ref_image_0,1,2,3,6   →   pool = [图0, 图1, 图2, 图3, 图6]
    <Picture 5> 取 pool[4]     →   实际拿到的是 **ref_image_6** 那张

面板上标 P7 的图被 ``<Picture 5>`` 引用，后面几张整体错位，人物直接换脸。
改成稀疏字典后，``<Picture 5>`` 只会取槽 5；槽 5 没接图就是**明确告警**，
而不是悄悄拿错图继续渲。

兼容性
------
槽位**连续接满**（0..N-1）时，稀疏字典的取图结果与旧 list **完全一致**，
``segment_key`` 里的 images 摘要不变 → 既有会话缓存不会误失效、不会整片重渲。

本模块刻意不 import torch / comfy，因此**不需要 ComfyUI 就能导入与测试**。
2026-12-04 起 ``CANVAS_STRIDE`` 从 ``core.grid`` 取（口径只有一份），于是它必须按包导入
（``import marquee_director.ref_images``）而不是用 ``spec_from_file_location`` 单独加载
—— 后者没有父包，相对导入必崩。``marquee_director/__init__.py`` 已改成惰性，按包导入
不会把 ``nodes``/``torch`` 拉进来。
"""

from __future__ import annotations

import os
import re

from .core.grid import CANVAS_STRIDE  # noqa: F401  （口径住在 core.grid，这里只是转发）

# 官方 MiniMaxH3ReferenceToVideo 的上限：最多 9 张参考图。
MAX_REFERENCE_IMAGES = 9

# H3 的 VAE 空间下采样 16 倍、再 2×2 patchify → 画布必须是 32 的倍数。
# ★ 常量本体已搬到 ``core.grid.CANVAS_STRIDE``：``nodes`` 校验主画布、``director``
#   缩放参考图、``prompt_pack`` 吸附段时长用的是**同一个**数，写第三份就又会漂移。

# 节点输入侧的键名前缀（Autogrow TemplatePrefix）。
# ★ 这是**唯一**的前缀。以前这里还有个 REF_IMAGE_KEY_PREFIX = "reference_image_"
#   —— 不仅全包零引用，值还和实际用的 "ref_image_" 对不上（routes.py 与
#   Autogrow 都是 ref_image_），留着只会误导。2026-09-20 删。
AUTOGROW_PREFIX = "ref_image_"


def slot_label(index: int) -> str:
    """槽号（1 起）→ 面向用户的标签：图片1 … 图片9。"""
    return "图片%d" % int(index)


def autogrow_ordinal(key) -> int | None:
    """``ref_image_3`` / ``ref_images.ref_image_3`` → 3（**0 起**）。

    不是参考图键就返回 ``None``，调用方据此跳过（Autogrow 组里理论上只有
    参考图，但防御一下没坏处 —— 名字对不上就别硬当槽位用）。
    """
    name = str(key or "")
    tail = name.rsplit(".", 1)[-1]
    if not tail.startswith(AUTOGROW_PREFIX):
        return None
    digits = tail[len(AUTOGROW_PREFIX):]
    if not digits.isdigit():
        return None
    return int(digits)


def collect_slots(ref_images) -> dict:
    """Autogrow 输入 → **稀疏**槽位字典 ``{1 起槽号: tensor}``。

    只收真正连上且非空的口。``None`` 或空 batch 一律视为"这槽没图"，
    **不参与压实** —— 这正是与旧 ``ordered_autogrow()`` 的根本区别。
    """
    slots: dict = {}
    for key, value in (ref_images or {}).items():
        ordinal = autogrow_ordinal(key)
        if ordinal is None:
            continue
        if value is None:
            continue
        shape = getattr(value, "shape", None)
        if shape is not None:
            try:
                if int(shape[0]) <= 0:
                    continue          # 空 batch = 没图
            except (TypeError, ValueError, IndexError):
                pass
        slot = ordinal + 1            # 0 起的输入序号 → 1 起的 <Picture N>
        if slot < 1 or slot > MAX_REFERENCE_IMAGES:
            continue
        slots[slot] = value
    return slots


def ordered_slot_tensors(slots) -> list:
    """稀疏字典 → 按槽号升序的 tensor 列表（"没指定就用全部"的默认集）。"""
    return [slots[k] for k in sorted(slots or {})]


def picture_numbers_of_shots(shots) -> list:
    """所有分镜引用过的 ``<Picture N>`` 编号（去重、升序）。

    分镜里的字段就是 ``ref_images``（prompt_pack 解析 ``<Picture N>`` 得来）。
    这里只认数字编号；脚本路径那种字符串条目不参与对账。
    """
    needed: list = []
    for shot in shots or []:
        if not isinstance(shot, dict):
            continue
        for item in (shot.get("ref_images") or []):
            if item is None or isinstance(item, bool):
                continue
            if isinstance(item, (int, float)):
                num = int(item)
                if num not in needed:
                    needed.append(num)
    needed.sort()
    return needed


def strict_refs() -> bool:
    """编号错位时是否直接报错（默认否，只在 warning 里说清楚）。

    对应 Goohai-MiniMax-H3_Integration 的「严格提示词标签」开关：那个包在
    提示词引用了不存在的素材编号时**停止执行**，因为它比"渲完才发现人物是
    另一个人"便宜得多。这里默认保持"先出片再挑毛病"的本包口径，但错位是
    唯一一种会**静默绑错人**的情形，所以留了 ``MARQUEE_REF_STRICT=1`` 这个
    硬开关给把规范当硬约束的用法。
    """
    return os.environ.get("MARQUEE_REF_STRICT", "0").strip().lower() in (
        "1", "true", "yes", "on")


def resolve_shot_refs(shot, slots, warnings=None, loader=None) -> list:
    """按 ``<Picture N>`` 取这一镜的参考图（只要图，编号见下）。"""
    picks, _numbers = resolve_shot_ref_slots(shot, slots, warnings=warnings,
                                             loader=loader)
    return picks


def resolve_shot_ref_slots(shot, slots, warnings=None, loader=None):
    """同 :func:`resolve_shot_refs`，但**一并返回实际生效的槽号**。

    多视图拆分需要知道"这一镜第 k 张图来自哪个槽"，才能把提示词里的
    ``<Picture N>`` 改写到拆分后的新编号（见 :func:`plan_shot_references`）。
    拆分会在列表中间**插入**图，编号因此必须跟着重写 —— 这正是本模块从头
    到尾在防的那类静默换脸，只不过这次的成因是我们自己加的图。

    规则：
    * ``shot`` 没有 ``ref_images`` 键 / 值为 ``None`` → 用全部已接槽位（旧行为）。
    * 显式 ``[]`` → 这一镜不用参考图。
    * 引用了没接图的槽 → **记 warning 并跳过**，不中断整条流水线
      （PACK 解析出的分镜几乎都带 ``<Picture N>``，一上来就 raise 等于
      打开工作流点一下运行就崩）。
    * 编号越界（<1 或 >9）→ 同样记 warning。旧版对这种情况是 raise，
      结果是一片没渲完先崩；这里改成告警更符合"先出片再挑毛病"。

    ``loader`` 用于字符串条目（脚本里直接写图片路径），由调用方注入，
    避免本模块反向依赖 director（会循环导入）。

    ★ 2026-12-01 修复：**编号对齐**。H3 的 ``<Picture N>`` 是按"接进来的顺序"
      编的（``engine._reference_conditioning`` 用 ``enumerate`` 生成
      ``ref_image_0..n``），所以这张列表的第 k 个元素就是 ``<Picture k+1>``。
      旧实现有两个会**静默换脸**的口子：

      1. **中间槽位空缺**：接 1、3，提示词要 1、2、3 → 列表压成
         ``[槽1, 槽3]``，槽 3 的图变成了 ``<Picture 2>``，而提示词里的
         ``<Picture 2>``（另一个人）就被画成了槽 3 的脸。实测重现：
         ``picks=[img1, img3]``。
      2. **引用顺序不是升序**：手写 JSON 里 ``ref_images: [3, 1]`` → 列表是
         ``[槽3, 槽1]``，槽 3 的图占住了 ``<Picture 1>``。

      现在：数字条目一律按槽号**升序**排列（PACK 解析出来的本来就是升序，
      所以正常路径的取图结果与缓存键一个字节都不变）；一旦出现"空洞"
      （缺的槽号小于已接的最大槽号，编号必然错位），只保留空洞之前那一段
      连续槽位，并把后果如实写进 warning —— 宁可用更少的参考图，也不把
      别人的脸绑到角色上。``MARQUEE_REF_STRICT=1`` 时改为直接抛错。
    """
    if not isinstance(shot, dict) or "ref_images" not in shot:
        return ordered_slot_tensors(slots), sorted(slots or {})

    raw = shot.get("ref_images")
    if raw is None:
        return ordered_slot_tensors(slots), sorted(slots or {})
    if isinstance(raw, (str, int, float)) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, list):
        return ordered_slot_tensors(slots), sorted(slots or {})

    numbers: list = []          # 升序的槽号（去重）
    paths: list = []            # 字符串条目：保持原顺序，接在数字条目之后
    missing: list = []
    oob: list = []
    for item in raw:
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, (int, float)):
            num = int(item)
            if num < 1 or num > MAX_REFERENCE_IMAGES:
                oob.append(num)
                continue
            tensor = (slots or {}).get(num)
            if tensor is None:
                if num not in missing:
                    missing.append(num)
                continue
            if num not in numbers:
                numbers.append(num)
            continue
        path = str(item).strip()
        if not path:
            continue
        if loader is None:
            continue
        tensor = loader(path)
        if tensor is not None:
            paths.append(tensor)

    numbers.sort()
    missing.sort()

    # 空洞判定：缺的槽号里只要有一个小于"已接的最大槽号"，它后面的图就会
    # 整体前移一位 —— 那不是"少一张图"，是"每一张都绑错人"。
    shifted = []
    if missing and numbers:
        first_hole = missing[0]
        if first_hole < numbers[-1]:
            shifted = [n for n in numbers if n >= first_hole]
            numbers = [n for n in numbers if n < first_hole]

    picks = [(slots or {})[num] for num in numbers] + paths

    if warnings is not None:
        shot_id = shot.get("id") or "?"
        if missing:
            # 措辞分两种：一张都没接上时才是"按无参考图渲染"；只缺尾部几槽时
            # 前面的图照常生效，说成"无参考图"会让人去查一个不存在的问题。
            tail = ("本镜按无参考图渲染"
                    if not numbers and not paths else
                    "本镜只有槽 %s 的图生效" % ("、".join(str(n) for n in numbers)
                                              or "（无）"))
            warnings.append(
                "分镜 %s 引用了 %s，但对应槽位没接图 → %s"
                "（在参考图面板给这些槽位选图后再跑）"
                % (shot_id,
                   "、".join("<Picture %d>" % n for n in missing), tail))
        if shifted:
            # 这条必须比上面那条更响：它描述的是**已经被阻止**的换脸，而不是
            # 一张图没接上。用户唯一要做的动作就是补槽位或删提示词里的标签。
            warnings.append(
                "⚠ 分镜 %s 的参考图编号会错位：槽 %s 没接图，而槽 %s 接了 —— "
                "H3 按接图顺序编号，槽 %s 会被当成 <Picture %s> 绑到别的角色上。"
                "已只保留槽 %s，本镜缺 %s 这些参考图。请补齐槽位，或删掉提示词里"
                "多余的 <Picture N>。"
                % (shot_id, "、".join(str(n) for n in missing),
                   "、".join(str(n) for n in shifted),
                   "、".join(str(n) for n in shifted),
                   "/".join(str(n) for n in range(missing[0],
                                                  missing[0] + len(shifted))),
                   "、".join(str(n) for n in numbers) or "（无）",
                   "、".join("<Picture %d>" % n for n in shifted)))
            if strict_refs():
                raise ValueError(
                    "分镜 %s 的参考图编号错位：槽 %s 没接图，但槽 %s 接了。"
                    "H3 按接图顺序给 <Picture N> 编号，继续渲会把别人的脸绑到角色上。"
                    "补齐槽位（或在参考图面板取消这些槽），或删掉提示词里多余的 "
                    "<Picture N>；确认要带伤渲染可设 MARQUEE_REF_STRICT=0。"
                    % (shot_id, "、".join(str(n) for n in missing),
                       "、".join(str(n) for n in shifted)))
        if oob:
            warnings.append(
                "分镜 %s 的 ref_images 越界（%s）：H3 只支持 "
                "<Picture 1>~<Picture %d>。"
                % (shot_id, "、".join(str(n) for n in oob),
                   MAX_REFERENCE_IMAGES))
        if numbers and numbers[0] > 1:
            # 前导空缺（只接/只引用了槽 3，没有 1、2）。H3 从 <Picture 1> 开始
            # 编号，所以这张图会占住 <Picture 1>，提示词里的 <Picture 3> 落空。
            # 这种情况**不会**把别人的脸绑到被引用的标签上（没人引用 1、2），
            # 所以不裁剪 —— 图仍作为参考送进模型，只是标签对不上，这里说清楚。
            warnings.append(
                "分镜 %s 的参考图从槽 %d 开始 —— H3 的 <Picture N> 按接图顺序从 1 "
                "编号，所以槽 %d 会变成 <Picture 1>，提示词里的 <Picture %d> 落空。"
                "想让它对得上，把槽 1%s 也接上图。"
                % (shot_id, numbers[0], numbers[0], numbers[0],
                   "、2" if numbers[0] > 2 else ""))
    return picks, numbers


# 2026-09-20 清理：plan_long_edge / limit_ref_image_dict 全包零引用，且
# plan_long_edge 的「只缩不放 + 对齐 32」逻辑与 director._fit_ref_image 逐行重复
# （连 CANVAS_STRIDE 都各存一份）。真正的实现在 director._fit_ref_image ——
# 那边要用 comfy.utils.common_upscale，本模块不依赖 torch/comfy，搬不过来。


def slot_labels(slots, ref_classify) -> dict:
    """槽号 → 显示名。有分类就用「角色·王总」，没有就退回「图片 N」。

    旧实现返回 list（按下标对应压实后的池），稀疏模型下必须用字典，
    否则槽位跳空时标签会整体错位。
    """
    labels = {slot: slot_label(slot) for slot in (slots or {})}
    text = str(ref_classify or "").strip()
    if not text:
        return labels
    try:
        import json
        rows = json.loads(text)
    except (TypeError, ValueError):
        return labels
    if not isinstance(rows, list):
        return labels
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            slot = int(row.get("slot"))
        except (TypeError, ValueError):
            continue
        if slot not in labels:
            continue
        kind = str(row.get("kind") or "").strip()
        name = str(row.get("name") or "").strip()
        label = "·".join(part for part in (kind, name) if part)
        if label:
            labels[slot] = label
    return labels


def reconcile(slots, shots) -> dict:
    """参考图对账：剧本要什么、实际接了什么，差在哪。

    返回 ``{"needed", "connected", "missing", "unused"}``：

    * ``missing`` —— 剧本引用了 ``<Picture N>`` 但槽位 N 没接图
      （H3 会自己"补"出角色，成片人物和参考图对不上）
    * ``unused``  —— 接了图但剧本里没有任何 ``<Picture N>`` 指向它
      （H3 不会把它画进画面，接了等于没接）
    """
    needed = picture_numbers_of_shots(shots)
    connected = sorted(slots or {})
    return {
        "needed": needed,
        "connected": connected,
        "missing": [n for n in needed if n not in (slots or {})],
        "unused": [n for n in connected if n not in needed],
    }


# ---------------------------------------------------------------------------
# 多视图拆分（2026-12-06 第 29 轮）
# ---------------------------------------------------------------------------
# 实测输入（output/h3_continuous/曹贼的性价比…/PROJECT_NAME_FIX3 用的三张
# ``Qwen_four_view__*.png``）：每张都是 **2048×1088 的横向多视图拼贴**，白底占
# **47.6--52.1%**。走 ``match`` 时核心按"生成面积"缩放（nodes_minimax_h3.py:319
# ``scale = min(1.0, sqrt(width*height/(w*h)))``），竖画布 544×960 只有 0.52 MP，
# 于是整张拼贴进模型只剩 **992×512**，三格每格约 330×512 ≈ 17 万像素 —— 脸不到
# 一万像素。这不是"参考约束弱"，是**参考信息在入口就被扔掉了**。
#
# 把拼贴切成单视图后，每格按自身比例进模型（本包 664×1060 → 核心 max 口径不缩
# → 672×1056 ≈ 71 万像素），单视图有效像素 **×4.2**。代价是参考 token 变多
# （token 每一步采样都要一起算），所以要按预算挑，而不是一次灌九张。

#: ``<Picture N>`` 标签（与 prompt_pack 的解析口径一致：只认纯数字）。
PICTURE_TAG_RE = re.compile(r"<Picture\s+(\d+)\s*>")

#: H3 VAE 空间 ÷16 后再 2×2 patchify，所以一张 w×h 的参考图贡献这些视觉 token。
TOKEN_DIVISOR = 32


def ref_token_cost(width, height) -> int:
    """一张参考图进模型的视觉 token 数（÷16 后 2×2 patch）。"""
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError):
        return 0
    if w <= 0 or h <= 0:
        return 0
    return max(1, w // TOKEN_DIVISOR) * max(1, h // TOKEN_DIVISOR)


def plan_shot_references(picks, numbers, views, max_images=MAX_REFERENCE_IMAGES,
                         token_budget=0, token_of=None):
    """把多视图拼贴按槽展开成单视图，并给出 ``<Picture N>`` 的新编号映射。

    ``picks`` / ``numbers`` 来自 :func:`resolve_shot_ref_slots` —— ``picks[i]`` 就是
    ``numbers[i]`` 那槽的图；``numbers`` 长度之后跟着的是脚本路径那几张（没有槽号，
    原样留在列表末尾）。``views`` 是 ``{槽号: [裁好的单视图…]}``（第 0 张通常就是
    ``picks`` 里那张，跳过不用）。

    返回 ``(new_picks, mapping, extra_used)``：

    * ``new_picks`` —— 送进 ref2va 的图列表。**位置就是编号**：核心按
      ``enumerate`` 生成 ``ref_image_0..n``，H3 的 ``<Picture N>`` 是接图顺序，
      不是槽号（``engine._reference_conditioning`` 的 docstring 写死了这条）。
      所以往列表中间插图必然挪动后面每张图的编号 —— 因此同时返回 mapping，
      由调用方把提示词一起改掉，两者永远一起动。
    * ``mapping`` —— ``{原编号: [新编号…]}``，交给 :func:`rewrite_picture_tags`。
      ★ 键是**改写前的列表位置**（原 ``<Picture N>`` 的 N），不是槽号。两者只在
      "槽 1 起、连续、升序引用"时恰好相等，而本模块存在的意义正是处理它们**不
      相等**的情形：接 2、3 两槽时列表第 1 张就是槽 2，按槽号做键会把视图挂到
      别人的标签上 —— 又是一次静默换脸。列表末尾那些没有槽号的图（脚本路径）
      同样要记一位纯挪位的映射，否则展开后它们的编号会被后面的插入顶掉。
    * ``extra_used`` —— 实际塞进去的额外视图数（报告用）。

    两条边界：总数不超过 ``max_images``（核心 Autogrow 上限 9）；
    ``token_budget`` > 0 时，参考 token 估算越过预算就不再追加视图 ——
    **已接的槽永远保留**，被预算砍掉的只有追加的视图。参考 token 每一步采样都要
    一起算（每图在时间轴只占 1.0，但空间 token 按面积走），8 GB 卡上这才是代价。
    """
    if not views or not numbers:
        return list(picks or []), {}, 0

    picks = list(picks or [])
    entries = []                      # (原编号, 槽号, tensor)
    for i, slot in enumerate(numbers):
        entries.append((i + 1, slot, picks[i]))
    tail = list(picks[len(numbers):])          # 脚本路径那几张，没有槽号

    # 先算每槽能追加几格（受上限与预算两边夹），再定位置。
    base_cost = 0
    if token_budget and token_of:
        for _pic, _slot, tensor in entries + [(None, None, t) for t in tail]:
            base_cost += int(token_of(tensor) or 0)
    budget = base_cost
    take = {}
    room = max_images - len(entries) - len(tail)
    extra_lists = [(pic, list(views.get(slot) or [])[1:]) for pic, slot, _tensor in entries]
    # 按槽轮询分配追加视图：先让每个角色都拿到第 1 张全身视角，再分配其余视角。
    round_idx = 0
    while room > 0:
        progressed = False
        for pic, cells in extra_lists:
            if room <= 0:
                break
            if round_idx >= len(cells):
                continue
            cell = cells[round_idx]
            if token_budget and token_of:
                cost = int(token_of(cell) or 0)
                if budget + cost > token_budget:
                    continue
                budget += cost
            take.setdefault(pic, []).append(cell)
            room -= 1
            progressed = True
        if not progressed:
            break
        round_idx += 1
    if not take:
        return picks, {}, 0

    mapping, out = {}, []
    for pic, _slot, tensor in entries:
        out.append(tensor)
        nums = [len(out)]
        for cell in take.get(pic) or []:
            out.append(cell)
            nums.append(len(out))
        mapping[pic] = nums
    for j, tensor in enumerate(tail):
        out.append(tensor)
        mapping[len(numbers) + 1 + j] = [len(out)]   # 只挪位，不展开
    return out, mapping, sum(len(v) for v in take.values())


def rewrite_picture_tags(text, mapping) -> str:
    """按 ``{原编号: [新编号…]}`` 重写提示词里的 ``<Picture N>``。

    展开后的标签**紧邻拼接**（``<Picture 1><Picture 5><Picture 6>``）：H3 读的是
    标签本身，中间插标点反而会切进角色定义的句子。单次正则回调完成，所以新写进
    去的标签不会被二次改写。空 mapping 原样返回 —— 关掉开关时提示词逐字节不变。

    值只有一个元素时是**纯挪位**（那张图没被拆，只是被前面的展开挤后了），照样
    要改；不改的话脚本路径那几张图就会指到拆出来的视图上。
    """
    if not mapping or not text:
        return str(text or "")

    def sub(match):
        try:
            num = int(match.group(1))
        except (TypeError, ValueError):
            return match.group(0)
        slots = mapping.get(num)
        if not slots:
            return match.group(0)
        return "".join("<Picture %d>" % s for s in slots)

    return PICTURE_TAG_RE.sub(sub, str(text))

