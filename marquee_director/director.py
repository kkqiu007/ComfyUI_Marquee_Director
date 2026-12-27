# -*- coding: utf-8 -*-
"""H3Director — one node for the whole take: 剧本 → 渲染 → 时间线 → 成片。

This node collapses the script-board / batch-render / timeline-preview /
save-json lane (Ref2VA Auto board → H3 Script Batch Render → H3 Segment
Timeline → Save JSON, ~4 nodes and ~6 sockets that all have to be wired
correctly) into a single node, and it folds the smart shot splitter in as a
second *source mode* instead of a second node.

Why the two are one node now
----------------------------
``H3ShotSplit`` produced a ``shots_info`` JSON; ``H3Director`` consumed one.
They were two nodes with one purpose (get a shot list into the render loop),
so the splitter is now the ``剧本来源 = 源视频自动切分`` branch of this node:
it writes the same JSON into the same session and the rest of the pipeline is
byte-for-byte identical. One node, one place to look, and the emitted
``shots_json`` is always *the JSON that was actually rendered* — so you can
read it, edit it, and paste it back into 「分镜JSON」 mode.

Two source modes
----------------
* ``分镜JSON`` — consume an existing Ref2VA-Auto-compatible payload.
* ``源视频自动切分`` — probe a source video, detect hard cuts with
  PySceneDetect's AdaptiveDetector (uniform split when it is missing), and
  render each detected shot. ``dry_run`` then doubles as a split preview: the
  ``时间线`` output is a contact sheet of the source video's shot head frames,
  so you can check the cuts before spending a single GPU second.

Borrowed from ComfyUI_MiniMaxH3_Director
----------------------------------------
* ``vram_cleanup`` — evict dead ``LoadedModel`` slots between segments.
* ``shot_detect`` — two-pass cut merge with a hard ``MIN_SEG_FRAMES`` floor,
  and the ``low/medium/high`` → ``adaptive_threshold`` mapping.
* ``task_modes`` — per-segment task inference (t2v / r2v / v2v / rv2v).
* ``progress`` — phase-level progress reporting (prepare / sample / decode …)
  pushed to the node through ``cls.hidden.unique_id``.
* ``segment_mp4_export`` — timestamped per-segment MP4 export folder.
* ``image_prep`` — reference images are downscaled (never upscaled) to a
  long-edge cap and snapped to the 32px canvas grid, because an odd latent
  width crashes H3 in ``patchify_video``.
* ``ref_images`` — up to 9 slots, and a per-shot ``ref_images`` selector so a
  shot can use a subset of the pool instead of all of it.

It does **not** call H3 Script Batch Render / H3 Chain To Video /
H3 Segment Timeline as subgraphs: those nodes are thin wrappers around
``render_segment`` / ``video_io.join`` / on-disk glob, and re-implementing
them inline drops the node-instantiation cost while reusing the same helpers.
The session manifest on disk is unchanged by all of this.

.. note::
   2026-09-20 —— ``H3ScriptBatchRender`` / ``H3ScriptRepairSegment`` /
   ``H3ChainToVideo`` / ``H3LoadSession`` / ``H3SegmentTimeline`` /
   ``H3ShotPrompt`` / ``H3ShotsBoard`` / ``H3ShotRenderer`` 已**删除**
   （全部被本节点取代）。会话目录与 manifest 格式
   没变，所以旧的 output 目录照旧能读。
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import comfy.model_management
import comfy.utils
from comfy_api.input_impl import VideoFromFile
from comfy_api.latest import io

from . import routes as routes_mod
from . import session as session_mod
from . import ref_images as ref_images_mod
from . import storyboard as storyboard_mod
from . import video_io
from . import frames_cache
from . import wardrobe as wardrobe_mod
from . import prompt_pack as prompt_pack_mod
from .json_io_nodes import write_storyboard
from .core.grid import (
    FPS,
    MAX_ASPECT_RATIO,
    MAX_LENGTH,
    MIN_ASPECT_RATIO,
    audio_clock_error_ms,
    audio_latent_frames,
    describe_aspect_range,
    guide_length_up,
    nearest_chain_length,
    on_both_clocks,
    seconds_to_frames,
)
from .core.log import log, warn
from .core import join_plan
from .engine import (free_between_segments, unload_due, unload_every_int,
                    DECODE_PASSES, cut_plan_preflight, cut_preflight_note)
# H3_REFINE 类型定义在这里进：Director 的 refine 口与 H3 二采精修 节点的输出口
# 必须是同一个 io.Custom 实例，两边各建一个同名字符串也能跑，但那是两份真相。
from .refine_nodes import H3Refine
# 与 refine 同理：Director 的 face_refine 口和 H3 脸部修复 节点的输出口必须是
# 同一个 io.Custom 实例。face_refine 模块已被 engine 在模块层导入，这里只是取类型。
from .face_refine import H3FaceRefine
from .nodes import (
    H3RenderSegmentNode,
    H3RepairSegmentNode,
    _identity_vae_only,
    _render_identity,
    _resolve_seed,
)
from .storyboard import (
    load_script_image as _load_script_image,
    parse_asset,
    prepared_segment,
    script_name as _storyboard_script_name,
    segment_images,
    segment_text,
    session_name as _storyboard_session_name,
)

CATEGORY = "ComfyUI_Marquee_Director/1 · 核心流程"

H3Settings = io.Custom("H3_SETTINGS")
H3Chain = io.Custom("H3_CHAIN")

# Shortest shot H3 can render: 5 frames is the bottom of the 17k+5 grid.
MIN_SHOT_FRAMES = 5
# Hard floor for a detected shot (borrowed from MiniMaxH3_Director/shot_detect).
MIN_SEG_FRAMES = 4

# 「最短/最长镜头」的控件默认值。**只在源视频自动切分里参与切点合并**；分镜JSON
# 模式的段长来自 JSON 本身，这两个数一个字都不起作用 —— 但它们照样被
# ``validate_inputs`` 校验，于是"填了不生效"是静默的（F9）。默认值抽出来是因为
# 下面的可见性判据要问"用户有没有动过旋钮"，写两份数字必然漂移。
DEFAULT_MIN_SHOT_SECONDS = 1.0
DEFAULT_MAX_SHOT_SECONDS = 15.0

# Reference images: MiniMaxH3ReferenceToVideo takes at most 9 (<Picture 1..9>).
# 单一来源放在 ref_images 模块（对齐 ComfyUI_MiniMaxH3_Director 的约定）。
MAX_REFERENCE_IMAGES = ref_images_mod.MAX_REFERENCE_IMAGES

# 2026-09-26 清理：闪电渲染 / 步数覆盖整套机制已删除。
#   2026-09-20 起节点上的 lightning / render_steps / scheduler / lightning_lora /
#   lightning_lora_strength 这五个面板控件被收起，调用点改成硬编码关闭值，
#   但 `_apply_lightning`（60 行）+ `_note_cache_bust` + 两个哨兵常量
#   （`FOLLOW_UPSTREAM` / `NO_LORA`）一直留在包里 —— 一行空转的代码却是全包
#   唯一还能改 sigmas / model 的暗门，读代码的人会以为它有入口。整套删掉。
#   要恢复这个功能：从 git 历史取回 `_apply_lightning`，并把五个控件加回
#   `H3DirectorNode.define_schema()` 的**末尾**（widget 顺序即 widgets_values
#   的对齐顺序，插在中间会让已存工作流的控件整体错位）。


def _load_pack_info(raw, asset, settings):
    """接进来的 pack_info → dict；顺手把画幅和画布对账。"""
    info = None
    text = str(raw or "").strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                info = parsed
        except (TypeError, ValueError):
            info = None
    if info is None:
        info = {"header": {}, "segments": [], "ref_slots": []}
    info.setdefault("header", {})
    info.setdefault("segments", [])
    # 没接 PACK 时至少把段数补上，面板不至于全空
    if not info["header"].get("segments"):
        info["header"]["segments"] = str(len(asset.get("shots_info") or []))
    info["canvas_note"] = _canvas_note(info, settings)
    return info


_ASPECT_RE = re.compile(r"(\d{1,2})\s*[:：xX*]\s*(\d{1,2})")


def _orient_label(ratio):
    """画幅读法：>1.05 记横屏、<0.95 记竖屏，其余算近方。"""
    if ratio > 1.05:
        return "横屏"
    if ratio < 0.95:
        return "竖屏"
    return "近方"


def _canvas_note(info, settings):
    """PACK 声明的画幅 vs H3 链路设置 的画布，不一致就说一句。

    这是 PACK 模块最有用的一个用处：画幅写 16:9、画布却是 416×736（9:16），
    渲出来是一整条竖屏片子，等到导出才发现就白烧一张卡。
    """
    aspect = str((info.get("header") or {}).get("aspect") or "")
    match = _ASPECT_RE.search(aspect)
    if not match:
        return ""
    try:
        want = int(match.group(1)) / float(int(match.group(2)))
    except (ValueError, ZeroDivisionError):
        return ""
    width = int(settings.get("width") or 0)
    height = int(settings.get("height") or 0)
    if width <= 0 or height <= 0:
        return ""
    got = width / float(height)
    if abs(got - want) < 0.02:
        return ""
    # ★ 建议必须指向**真正生效**的那个旋钮（2026-12-04 实测）：画布优先级是
    #   「导演节点 > 源视频 > H3 链路设置」，而这句话以前无条件写"改 H3 链路设置"。
    #   导演节点填了宽高时那条建议是假的 —— 用户照着改上游，成片一像素都不变。
    #   ``canvas_origin`` 由 ``_resolve_canvas`` 写进 settings，这里只读。
    origin = str(settings.get("canvas_origin") or "")
    if origin == "导演节点":
        knob = ("要改画幅请改 PACK 剧本头部的 Aspect 行；要改画布请改「导演节点」上的"
                "输出宽高 —— 它压过「H3 链路设置」的 width/height，上游的"
                "「画布分辨率」此时不生效。")
    elif origin == "源视频":
        knob = "要改画幅请改 PACK 剧本头部的 Aspect 行；要改画布请改源视频的画幅，" \
               "或在「导演节点」上填输出宽高压过它。"
    else:
        knob = "要改画幅请改 PACK 剧本头部的 Aspect 行；要改画布请改「H3 链路设置」" \
               "的 width/height。"
    # 横竖屏必须按实测数字算：2026-12-24 现场 16:9（1.778）对 864×480（1.800），
    # 两边都是横屏，旧文案却写死"画布按竖屏出像素" —— 与本包"只报实测事实"的口径冲突。
    pack_orient, canvas_orient = _orient_label(want), _orient_label(got)
    if pack_orient == canvas_orient:
        clash = ("两边同为%s，差的是比例本身（%.3f 对 %.3f，差 %.1f%%）—— "
                 "模型按 PACK 那行的口径构图，像素按画布出。"
                 % (pack_orient, want, got, abs(got - want) / want * 100.0))
    else:
        clash = ("模型按%s构图、画布按%s出像素，两边都拿不到自己那一份。"
                 % (pack_orient, canvas_orient))
    return ("PACK 画幅 %s（%.3f）与画布 %d×%d（%.3f）不一致 —— "
            "成片会是后者，而 PACK 头部那行「Aspect / 画幅」是**照原文喂给模型**的，"
            "%s"
            "二选一改：改画幅文字以匹配成片，或改画布以匹配画幅。%s"
            % (aspect, want, width, height, got, clash, knob))


def _aspect_label(ratio):
    """``0.5625`` → ``"9:16"`` 那种读得懂的写法。"""
    if ratio >= 1.0:
        return "%.2f:1" % ratio
    return "1:%.2f" % (1.0 / ratio)


def _canvas_range_note(settings):
    """画布宽高比是否落在 H3 训练覆盖的区间里。

    ``adapt_canvas`` 接受任意比例，核心也不报错 —— 但 H3 只在 1:4 到 4:1 之间
    训练过。出了区间照样渲得出来，坏的是构图和人体结构，而这两样要到看成片才
    发现。这里只提示，不替用户改画布。
    """
    width = int(settings.get("width") or 0)
    height = int(settings.get("height") or 0)
    if width <= 0 or height <= 0:
        return ""
    ratio = width / float(height)
    if MIN_ASPECT_RATIO <= ratio <= MAX_ASPECT_RATIO:
        return ""
    return ("画布 %d×%d 是 %s，超出 H3 训练覆盖的 %s —— 能渲，但构图与人体"
            "结构会走样。横屏用 16:9（960×544），竖屏用 9:16（544×960）。"
            % (width, height, _aspect_label(ratio), describe_aspect_range()))


#: H3 训练覆盖的画布面积上限。核心的 ``adapt_canvas``（nodes_minimax_h3.py）
#: 里有同名的 ``MAX_PIXELS = 768 * 1344``，但它**只作用于参考视频**，主画布
#: 不过那一道 —— 核心的 ``_empty_av_latent`` 按 ``height//16 × width//16`` 直接
#: 开张。所以这里给主画布补上一道面积提醒。
TRAINED_AREA_PIXELS = 768 * 1344


def _align_canvas(value, stride=None):
    """一维画布边长 → ``stride`` 的倍数（就近取整，不小于 ``stride``）。

    32 对齐是 H3 的**充要**条件，不必再多做什么：VAE 空间下采样 16 倍、再
    2×2 patchify，latent 边长 = ``w // 16``，patchify 要求它是偶数；
    ``w`` 是 32 的倍数时 ``w // 16`` 必为偶数（如 480 → 30、864 → 54），
    而 496 → 31 是奇数、会在采样中途崩在 ``patchify_video``。

    ★ ``stride`` 默认值**不能**写成 ``=CANVAS_STRIDE``（2026-10-18 实测）：
      默认参数在 ``def`` 执行时就求值，而 ``CANVAS_STRIDE`` 定义在本函数
      之后（见下方 ref_images 收敛处）—— 于是模块导入直接
      ``NameError: name 'CANVAS_STRIDE' is not defined``，整个
      ComfyUI_Marquee_Director **IMPORT FAILED**、H3Director 从节点列表里
      消失。运行中的进程看不出问题（旧代码还在内存里），一重启才炸。
      改成调用时解析：既保持 32 的口径，又不会与常量定义顺序耦合。
    """
    stride = CANVAS_STRIDE if stride is None else stride
    value = max(0, int(value or 0))
    if value <= 0:
        return 0
    return max(stride, int(round(value / float(stride))) * stride)


def _resolve_canvas(settings, want_width, want_height, asset=None):
    """Director 上的输出规格 → 真正送进 H3 的画布。返回 ``(settings, notes)``。

    ★ 优先级（2026-10-18 定）：**Director 控件 > 源视频画布 > H3 链路设置**。
      以前只有后两级，而且中间那级是**静默**的：``_settings_for_script`` 无条件
      用源视频的宽高覆盖 settings，用户在上游 ResolutionSelector 选什么都不生效，
      报告里只有一句「跟随源视频」。现在 Director 控件设了就一定听用户的，
      没设才轮��下游，而且**谁赢了一定写进报告**。

    ★ 32 对齐在这里统一收口。以前全包只有 ``_fit_ref_image`` 拿
      ``CANVAS_STRIDE`` 缩参考图，**主画布从头到尾没人校验**：H3ChainSettings 的
      ``step=32`` 只是 UI 步进提示，而 width/height 一旦是连线来的（ResolutionSelector
      那种标准接法）widget 就被绕过、step 随之失效，非 32 倍数的值会一路穿到采样器
      才崩，报错点离根因十万八千里。

    ``notes`` 是给人看的：改写、对齐、半配置、超面积。空列表 = 一切照旧
    （这正是既有工作流升级后必须走的那条路径）。
    """
    notes = []
    effective = dict(settings or {})
    asset = asset or {}

    # ★ 原始值必须先留一份（2026-10-18 白盒自查）：下面第 269 行会就地把
    #   want_width/want_height 对齐成 32 的倍数，若在 299 行再回头取"raw"，
    #   拿到的其实是对齐后的值 —— `raw != aligned` 恒为假，「已对齐到 …」这条
    #   提示**永远不会出现**。用户填 1000×562 却什么都没被告知，只能看日志猜。
    raw_want_w, raw_want_h = want_width, want_height

    want_width = _align_canvas(want_width)
    want_height = _align_canvas(want_height)
    if bool(want_width) != bool(want_height):
        # 半配置是最容易烧掉一整条链的输入：只给宽不给高时，"跟随上游" 和
        # "用这个宽配上游的高" 都会得到一条竖屏或横向拉扁的片子，且不报错。
        # 不猜 —— 两边一起当没设。
        notes.append("输出宽高只填了一个（宽=%s 高=%s）—— 两个都填才生效，"
                     "这次按「跟随上游」处理。" % (want_width or "空", want_height or "空"))
        want_width = want_height = 0

    upstream_w = _align_canvas(effective.get("width"))
    upstream_h = _align_canvas(effective.get("height"))
    asset_w = _align_canvas(asset.get("width"))
    asset_h = _align_canvas(asset.get("height"))

    if want_width and want_height:
        width, height, origin = want_width, want_height, "导演节点"
    elif asset_w and asset_h:
        # 源视频自动切分：没在 Director 上指定就跟随源片。
        width, height, origin = asset_w, asset_h, "源视频"
    else:
        width, height, origin = upstream_w, upstream_h, "H3 链路设置"

    # ★ 覆盖必须说出来（2026-12-04 实测）：优先级是「导演节点 > 源视频 > 链路设置」，
    #   而上游那个「画布分辨率（→⑤-9 生效）」的节点标题写的就是"生效"。导演节点
    #   一旦填了宽高，上游选什么都不生效，报告里只有一句"导演节点指定，压过上游"，
    #   用户看不出**该去哪个节点改**。实测工作流上游给 480×864、导演节点填 544×960，
    #   成片是 544×960，而开工检查还在教用户"要改请改 H3 链路设置的 width/height"。
    #   只在两边**真的不一样**时播报：上游没接、或两边一致（仓库工作流就是 0×0）时
    #   notes 仍为空，既有工作流升级后行为逐比特不变。
    if (origin == "导演节点" and upstream_w and upstream_h
            and (upstream_w, upstream_h) != (width, height)):
        # 报告里这一行会带上「画布   」前缀，所以文案自己不要再以"画布"开头。
        notes.append(
            "%d×%d 来自「导演节点」的输出宽高，压过了「H3 链路设置」上游给的 "
            "%d×%d —— 上游的「画布分辨率」此时不生效。要让上游生效，把导演节点上的"
            "输出宽高清空（0×0）。" % (width, height, upstream_w, upstream_h))

    if not (width and height):
        raise ValueError(
            "画布尺寸无效：H3 链路设置 没给到宽高（width=%r height=%r），"
            "导演节点上的输出宽高也是 0。把 H3 链路设置 的 width/height 接上，"
            "或者直接在导演节点上填两个 32 的倍数。"
            % (effective.get("width"), effective.get("height")))

    # raw 取**对齐前**的值：导演节点填了什么就报什么，才能看出 1000 → 992。
    raw_w = int(raw_want_w or effective.get("width") or asset.get("width") or 0)
    raw_h = int(raw_want_h or effective.get("height") or asset.get("height") or 0)
    if (raw_w, raw_h) != (width, height) and raw_w > 0 and raw_h > 0:
        notes.append("画布 %d×%d 已对齐到 %d×%d（H3 要求两条边都是 %d 的倍数，"
                     "否则采样时会崩在 patchify）。"
                     % (raw_w, raw_h, width, height, CANVAS_STRIDE))

    area = width * height
    if area > TRAINED_AREA_PIXELS:
        notes.append("画布 %d×%d = %.2f MP，超出 H3 训练覆盖的 %.2f MP —— 能渲，"
                     "但构图与人体质量会走样。0.4–0.8 MP 是 24fps H3 的甜点区。"
                     % (width, height, area / 1e6, TRAINED_AREA_PIXELS / 1e6))

    effective["width"], effective["height"] = width, height
    effective["canvas_origin"] = origin
    return effective, notes


def _pool_labels(slots, ref_classify):
    """参考图池的显示名 → **稀疏字典** ``{槽号: 标签}``。

    旧实现返回 list（下标对应**压实后**的池），槽位一跳空标签就整体错位 ——
    接了 0,1,3 时，第 3 张图的标签会贴到 ref_image_3 上。稀疏槽位模型下必须
    用槽号当键。实现已下放到 ``ref_images.slot_labels``。
    """
    return ref_images_mod.slot_labels(slots, ref_classify)


def _ref_classify_mode_note(ref_classify, wired_slots=None):
    """``ref_classify`` 里的 ``mode`` 字段是**空实现** —— 用了就要说出来。

    ★ 2026-12-04 实测：正在渲的工作流把八行都写成
      ``{"slot":1,"kind":"","name":"","mode":"auto"}``，而
      ``ref_images.slot_labels`` **只读 ``kind`` 与 ``name``，从不看 ``mode``**。
      也就是说 ``mode:"auto"`` 既不会自动分类，也不会报错 —— 用户以为"自动识别
      角色/场景"已经开了，实际上什么都没发生，而日志里一句都没有。

      这和本轮查出的另外两处是同一类病：**一个不生效的旋钮，一声不吭**。
      这里只播报，不实现自动分类（那要引模型、会改缓存键，超出"克制改动"的边界）。
    """
    text = str(ref_classify or "").strip()
    if not text:
        return ""
    try:
        import json
        rows = json.loads(text)
    except (TypeError, ValueError):
        return ""
    if not isinstance(rows, list):
        return ""
    modes = sorted({str(row.get("mode") or "").strip().lower()
                    for row in rows if isinstance(row, dict)} - {""})
    if not modes:
        return ""
    # ★ 2026-12-09：前端的 autoKind() 已经把自动识别结果**写进 kind 了**
    #   （运行中工作流：slot1/2/4 kind="人物"、slot3 kind="场景"，mode 仍是 "auto"）。
    #   后端 slot_labels 只读 kind —— 那些行其实**已经生效**，再报"mode 不生效"
    #   是前后端口径不一致造成的假警告，用户按提示去手填反而把自动结果改坏。
    #   只有 mode 非空**且 kind 仍空**才是真没生效（老工作流 / 前端没跑过自动识别）。
    # ★ 计数要数**行**，不是数去重后的 mode 名：8 行里 4 行没填 kind 时旧写法只报
    #   「1 行」（2026-12-24 现场），把该补的槽位数量说少了一大截。
    active = ({str(k).strip() for k in wired_slots}
              if wired_slots is not None else None)
    pending = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if not str(row.get("mode") or "").strip():
            continue
        if str(row.get("kind") or "").strip():
            continue
        slot_str = str(row.get("slot")).strip()
        if active is not None and slot_str not in ("", "None") and slot_str not in active:
            continue
        pending.append(row)
    if not pending:
        return ""
    unresolved = sorted({str(row.get("mode") or "").strip().lower()
                         for row in pending})
    slots = sorted({str(row.get("slot")).strip() for row in pending
                    if str(row.get("slot")).strip() not in ("", "None")})
    where = ("槽 " + "、".join(slots) if slots else "这些行的 kind 是空的")
    return ("参考图分类的 mode=%s 有 %d 行**不生效**（%s）："
            "本包只认 kind / name，不会根据 mode 自动识别哪张是人物、哪张是场景。"
            "请在「参考图分类」里直接给这些行填 kind 与 name；"
            "角色/场景对不对得上由开工检查另报。"
            % ("、".join(unresolved), len(pending), where))


def _check_ref_slots(info, shots, slots, warnings):
    """剧本要的 <Picture N> vs 实际接上的槽位 —— 双向对账，对不上就报红。

    这是"参考图没生效、人物变样"的第一现场，两个方向都要查：

    * ``missing`` —— 剧本写了 ``<Picture 5>``，槽 5 却空着。压实取图的旧版
      会悄悄拿后面的图顶上（人物换脸），稀疏模型下是明确告警。
    * ``unused``  —— 接了图，但剧本里没有任何 ``<Picture N>`` 指向它。H3
      不会把它画进画面，"换图没反应"最难查的一种就是它。
    """
    # 稀疏槽位模型：剧本要哪些 <Picture N>、实际接了哪些槽，两边各自独立对账。
    # 旧版只有一个 pool_len（压实后的张数），既发现不了"引了空槽"，
    # 也只能在"接得比需要的多"时笼统提示，说不出到底是哪几个槽没被引用。
    rec = ref_images_mod.reconcile(slots, shots)
    needed = rec["needed"]
    connected = rec["connected"]
    missing = rec["missing"]
    unused = rec["unused"]

    if needed:
        info = dict(info)
        info["ref_slots"] = needed
        info["ref_slot_count"] = len(needed)
    if not needed:
        info["ref_note"] = ""
        return info

    if not connected:
        info["ref_missing"] = list(needed)
        info["ref_note"] = (
            "提示词要 %d 张参考图（%s），但「参考图覆盖」一张都没接 —— "
            "H3 会自己「补」出角色，成片人物和参考图对不上。"
            % (len(needed), "、".join("Picture %d" % n for n in needed)))
        warnings.append("⚠ " + info["ref_note"])
        return info

    notes = []
    if missing:
        # ★ 旧版发现不了这种情况：剧本写了 <Picture 5>，而槽 5 空着。
        # 压实取图时它会悄悄拿后面的图顶上（人物换脸），稀疏模型下就是明确告警。
        info["ref_missing"] = missing
        notes.append(
            "剧本引用了 %s，但槽位 %s 没接图 —— H3 会自己补出角色，"
            "成片人物和参考图对不上。请在参考图面板给这些槽位选图，"
            "或把提示词里多余的 <Picture N> 删掉。"
            % ("、".join("<Picture %d>" % n for n in missing),
               "、".join(str(n) for n in missing)))
    if unused:
        # H3 Ref2VA 是靠提示词里的 <Picture N> 把参考图绑到角色/场景上的，
        # 槽位 N 只有在剧本里出现过 <Picture N> 时才有意义。多接的图照样会
        # 进条件编码，但**没有任何指令让模型去用它们** —— 表现就是
        # "图接上了、面板也显示了，成片里就是看不到这张脸"。
        info["ref_unused"] = unused
        notes.append(
            "接了 %d 张参考图（槽 %s），但剧本只引用了 %s —— 槽 %s 没有任何 "
            "<Picture N> 指向它，H3 不会把它画进画面。想让它生效，得在 PACK 里"
            "补 <Picture N> 的定义并在分镜里引用；只是不想看到这条提示的话，"
            "把多余的槽位断开即可。"
            % (len(connected), "、".join(str(n) for n in connected),
               "、".join("Picture %d" % n for n in needed),
               "、".join(str(n) for n in unused)))
    info["ref_note"] = "　".join(notes)
    if notes:
        warnings.append("⚠ " + info["ref_note"])
    return info


_SPARSE_CALLBACK_KEY = "block_sparse_attention"


def _sparse_patch_of(model):
    """摸出 ``BlockSparseAttention`` 挂在模型上的那个 patch —— **只读**，摸不到返回 ``None``。

    核心不暴露读数口：patch 只存在于两个回调 lambda 的闭包里
    （comfy_extras/nodes_sparse_attention.py:464-467 ``add_callback_with_key``）。
    所以这里从 ``ON_CLEANUP`` 的回调闭包 cell 里按**属性组合**认它（duck-typing，
    不 import 那个模块、不比对类名），认不出就安静。

    ★ 为什么要读它：本机 2026-12-21 15:30 那一趟，用户以为在跑「退回 Sol-Attn」的
      工作流，报错栈却是 Spark 独有的 ``_group_rows → torch.linalg.eigh``
      （cusolver 失败）—— 白烧一趟重启。稀疏方法**不在 Director 的面板上**，
      它挂在图里另一个节点上，所以开工前唯一能确定"实际生效的是哪种"的办法
      就是读这个 patch。
    """
    try:
        callbacks = model.get_callbacks("on_cleanup", _SPARSE_CALLBACK_KEY)
    except Exception:
        return None
    for fn in callbacks or []:
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                obj = cell.cell_contents
            except Exception:
                continue
            if (hasattr(obj, "spark_attn") and hasattr(obj, "vsa")
                    and hasattr(obj, "min_tokens")):
                return obj
    return None


def sparse_method_note(model):
    """开工检查里的一行：这次真正挂上的稀疏注意力是哪种、参数是什么。

    ★ 判据来自 ``BlockSparseAttention.execute`` 的映射（nodes_sparse_attention.py:561-574）：
      ``vsa`` 看 ``vsa`` 位、``spark-attn`` 看 ``spark_attn`` 位、剩下
      ``topk_ratio == 0`` 的是 sol-attn，非 0 的是 sla。没有别的组合。
    """
    patch = _sparse_patch_of(model)
    if patch is None:
        return ""
    if getattr(patch, "vsa", False):
        name = "vsa"
    elif getattr(patch, "spark_attn", False):
        name = "spark-attn"
    elif not float(getattr(patch, "topk_ratio", 0.0) or 0.0):
        name = "sol-attn"
    else:
        name = "sla"
    knobs = []
    if name == "sol-attn":
        knobs.append("tau=%s" % getattr(patch, "tau", "?"))
    else:
        # ★ 只有 sol-attn 读 tau。其余三种走 keep_percent，而 execute 那句是
        #   ``tau=selection.get("tau", 1.3)`` —— 非 sol 时这个属性根本不在选项里，
        #   照原样打印会把核心的**默认值**报成本机设过（15:54 实测：图里 keep_percent
        #   是 20，日志却打出 tau=1.3）。换算回 keep_percent 才能和面板逐字对得上。
        ratio = getattr(patch, "topk_ratio", None)
        try:
            knobs.append("keep_percent=%g" % (float(ratio) * 100.0))
        except (TypeError, ValueError):
            knobs.append("keep_percent=%s" % ratio)
    if name in ("sol-attn", "sla"):
        # 控件说明原话：extra_tokens "Used by sol-attn and sla; ignored by
        # spark-attn and vsa" —— 对 spark/vsa 报它同样是假读数。
        knobs.append("extra_tokens=%s" % getattr(patch, "extra_tokens", "?"))
    sink_mode = getattr(patch, "sink_conditioning", None)
    if sink_mode:
        knobs.append("sink=%s" % sink_mode)
    dense_blocks = getattr(patch, "dense_blocks", None)
    if dense_blocks:
        try:
            knobs.append("dense_blocks=%d" % len(dense_blocks))
        except TypeError:
            pass
    min_tokens_val = getattr(patch, "min_tokens", "?")
    knobs.append("min_tokens=%s" % min_tokens_val)
    line = ("⚠ 图里挂的稀疏注意力实际是 **%s**：%s 窗口 sigma %s→%s。"
            "Director 面板上看不见这一项，它由图里的 BlockSparseAttention 节点决定。" % (
                name, " ".join(knobs),
                getattr(patch, "sigma_start", "?"), getattr(patch, "sigma_end", "?")))
    if name == "spark-attn":
        line += (" ★ 本机在它自己的 key 相似度分组（comfy_kitchen ``_group_rows`` → "
                 "``torch.linalg.eigh`` → cusolver）上崩过两趟（14:52 / 15:30）。")
    is_dense_control = False
    try:
        if int(getattr(patch, "min_tokens", 0) or 0) >= (1 << 20):
            line += " ★ min_tokens 已拉到上限 ⇒ 本次每步都走 dense（这是对照档）。"
            is_dense_control = True
    except (TypeError, ValueError):
        pass
    if (name in ("sol-attn", "sla") and sink_mode == "exact_kv_and_rows"
            and not is_dense_control):
        line += (" 提示：多参考图场景可在 v0.50 BlockSparseAttention 中将 "
                 "sink_conditioning 改为 text_and_audio（文本/音频保持精确，参考图随视频走稀疏以提速）。")
    try:
        dm = model.get_model_object("diffusion_model")
    except Exception:
        dm = None
    if dm is not None:
        blocks = getattr(dm, "blocks", None)
        if blocks:
            try:
                first_attn = getattr(blocks[0], "attn", None)
                has_gate = getattr(first_attn, "to_gate_compress", None) is not None
                if name == "vsa" and not has_gate:
                    line += " ★ 当前权重未带 VSA 粗分支（to_gate_compress=None）。"
                elif name != "vsa" and has_gate:
                    line += " 提示：当前权重带 to_gate_compress，支持原生 vsa。"
            except Exception:
                pass
        pdd_steps = getattr(getattr(dm, "final_layer", None), "pdd_steps", None)
        if isinstance(pdd_steps, int) and not isinstance(pdd_steps, bool) and pdd_steps > 1:
            line += " PDD=%d 步蒸馏头。" % pdd_steps
    return line


def _emit_start_warnings(info, warnings):
    """关键配置异常必须在采样前进入日志；最终报告在异常退出时根本到不了用户。

    最终报告仍沿用原 warnings 列表；这里只把 PACK 画幅对账补进去并统一打印，
    不改变是否渲染，也不改变任何工作流输入。
    """
    canvas = str((info or {}).get("canvas_note") or "").strip()
    if canvas:
        note = "⚠ " + canvas
        if note not in warnings:
            warnings.append(note)
    # ★ 先报"本进程第几次执行"：崩在采样里时，"新进程的第一个 job"与"同进程后面的
    #   job"是两种完全不同的现场。17:08 实测踩过这个坑 —— 与 dense 那趟只差
    #   min_tokens 的稀疏对照死在第 1 步的 dense 窗口里，而它已经是本进程第二个
    #   job，于是这趟既不能给稀疏定罪、也不能给它洗清。计数挂在函数属性上：
    #   本函数被离线测试按 AST 抠出来单独执行，模块级常量它拿不到。
    import os as _os
    import time as _time
    pid = _os.getpid()
    stamp = getattr(_emit_start_warnings, "_proc", None)
    if not stamp or stamp[0] != pid:
        stamp = [pid, 0, _time.strftime("%H:%M:%S")]
    stamp[1] += 1
    _emit_start_warnings._proc = stamp
    log("开工检查：本进程第 %d 次执行（pid %d，包在 %s 第一次看到这个进程）"
        "—— 判崩溃归因时，第 1 次与第 N 次不是同一种现场。",
        stamp[1], pid, stamp[2])
    for note in warnings[:20]:
        log("开工检查：%s", note)


def _pack_info_block(info):
    """运行报告里的 PACK 段：五项概要 + 画布对账。"""
    if not isinstance(info, dict):
        return []
    header = info.get("header") or {}
    lines = [
        "",
        "── PACK ──────────────────────────────────────────",
        "项目   %s" % (header.get("project") or "（未填写）"),
        "模式   %s" % (header.get("mode") or "（未填写）"),
        "总时长 %s" % (header.get("total_duration") or "（未填写）"),
        "段数   %s" % (header.get("segments") or "（未填写）"),
        "画幅   %s" % (header.get("aspect") or "（未填写）"),
    ]
    if header.get("music"):
        lines.append("配乐   %s" % header["music"])
    if header.get("version") or header.get("date"):
        # 括号别省：`"..." % (a, b).strip()` 里的 .strip() 会作用在元组
        # (a, b) 上（% 优先级低于属性访问），直接 AttributeError。
        lines.append(("版本   %s %s" % (header.get("version") or "",
                                        header.get("date") or "")).strip())
    slots = info.get("ref_slots") or []
    if slots:
        lines.append("参考图 需要 %d 张：%s"
                     % (len(slots), "、".join("Picture %d" % n for n in slots)))
    for key in ("canvas_note", "ref_note"):
        if info.get(key):
            lines.append("⚠ %s" % info[key])
    return lines
# H3: VAE ÷16 spatially, then 2×2 patchify → canvas must be a multiple of 32.
# An odd latent width (e.g. 496px → 31) crashes patchify_video while sampling.
# 单一来源同 MAX_REFERENCE_IMAGES：ref_images 模块。以前这里自己又写了一遍
# ``CANVAS_STRIDE = 32``，两处各改一半就会对不上（2026-09-20 收敛）。
CANVAS_STRIDE = ref_images_mod.CANVAS_STRIDE

REF_SIZE_MATCH = "match"
REF_SIZE_MAX = "max"          # 强参考口径：交给核心按 2048 **短边**缩放（只降不升）
# match = follow the output canvas; the rest are long-edge presets (px).
# ★ 2026-12-04：把 ``max`` 放进下拉。它一直就在代码路径里（``_ref_edge_limit``
#   认它、老工作流也存过它），但面板上选不到 —— 而 ComfyUI 核心
#   ``MiniMaxH3ReferenceToVideo`` 的 tooltip 明确写着 "max uses the reference
#   pipeline's 2048px short edge **for best identity fidelity**"。用户要"强参考图"，
#   唯一真正加强约束的口径却只能手写，这是面板的缺口，不是模型的缺口。
#   代价也如实写进 tooltip：参考 token 每一步都要带上，显存和时间成倍涨。
REF_SIZE_OPTIONS = [REF_SIZE_MATCH, "512", "768", "1024", "1536", REF_SIZE_MAX]

# 剧本声明"这是场景参考"、但图里纯色背景占比超过这条线 → 判定为接错（白底人物图）。
# 实测 2026-12-04：三张 2048×1088 的白底四视图落在 0.40–0.55，1536×2720 的实拍
# 卧室场景是 0.00 —— 两者差一个量级，0.25 这条线离两边都足够远。
_WHITE_BG_SCENE_LIMIT = 0.25
# 核心 comfy_extras/nodes_minimax_h3.py 里的 ``REF_IMAGE_SHORT_EDGE = 2048``：
# "max" 口径真正作用的**短边**上限（只降不升）。这里照抄常量而不是 import ——
# 核心文件会随 Desktop 更新被还原，插件不能依赖它的内部符号（同 CANVAS_STRIDE
# 当初的教训，只是那个我们已经收敛进 ref_images 单一来源）。
REF_IMAGE_SHORT_EDGE = 2048
# ``_ref_budget_notes`` 的四类诊断，按这个顺序播报告警（先说约束弱，再说方向，
# 再说拼贴被当内容，最后才说 max 的代价 —— 前三条是"你现在的问题"，第四条是
# "换方案的成本"）。
# ★ 第 32 轮加 ``collage``：它原先埋在 ``cross_axis`` 的文案里，而那一档要
#   ``mismatch >= 1.8`` 才进 —— 四视图板 1.88 喂 736×416（1.77）只有 1.06 倍，
#   永远进不来，于是"整块白板被渲成首帧"这件事一个字都没报。见该档文档。
REF_BUDGET_KINDS = ("low_detail", "cross_axis", "collage", "max_cost")

SOURCE_JSON = "分镜JSON"
SOURCE_VIDEO = "源视频自动切分"
SOURCE_OPTIONS = [SOURCE_JSON, SOURCE_VIDEO]


def _source_mode(value) -> str:
    """Normalise the 剧本来源 combo into ``"json"`` / ``"video"``."""
    text = str(value or "").strip()
    if "视频" in text or "video" in text.lower():
        return "video"
    return "json"


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------
def _strip_fences(text: str) -> str:
    return storyboard_mod.strip_fences(text)


def _clean_shot_json(shots_json):
    return parse_asset(shots_json, require_shots=False)


def _session_name_from(data, fallback):
    return _storyboard_session_name(data, fallback)


def _script_name_from(data, fallback=""):
    return _storyboard_script_name(data, fallback)


def _json_dumps(data) -> str:
    import json
    try:
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:                                            # pragma: no cover
        return "{}"


# ---------------------------------------------------------------------------
# Progress reporting (borrowed from MiniMaxH3_Director/director/progress.py)
# ---------------------------------------------------------------------------
_PHASE_LABELS = {
    "plan": "解析剧本 / 加载视频",
    "prepare": "准备片段",
    "context_encode": "H3 条件编码",
    "sample": "采样",
    "decode": "AV 解码",
    "join": "拼接导出",
    "finish": "全部完成",
}


def _node_id(cls):
    """The node's unique id, available on the class clone during execution.

    ``_ComfyNodeBaseInternal.hidden`` is a ``HiddenHolder`` filled in by
    ``execution.py`` right before ``execute`` runs — but only for classes that
    declared ``hidden=[io.Hidden.unique_id]`` in their schema.
    """
    hidden = getattr(cls, "hidden", None)
    return getattr(hidden, "unique_id", None) if hidden is not None else None


def _phase_text(cls, text) -> None:
    """No-op: H3Director has its own M3 status bar fed by h3.director.progress.

    Calling PromptServer.send_progress_text() makes ComfyUI v0.50 Vue nodes
    mount a dynamic ``$$node-text-preview`` (WidgetTextPreview) overlay that
    stacks directly over the storyboard video preview. Keep the helper symbol
    for callers/tests while suppressing the duplicate overlay.
    """
    return None


# ---------------------------------------------------------------------------
# Task-mode inference (borrowed from MiniMaxH3_Director/director/task_modes.py)
# ---------------------------------------------------------------------------
def _infer_task(images, videos=None) -> str:
    """Which H3 task a segment will actually run as."""
    has_video = bool(videos)
    has_image = bool(images)
    if has_video and has_image:
        return "rv2v"
    if has_video:
        return "v2v"
    if has_image:
        return "r2v"
    return "t2v"


# ---------------------------------------------------------------------------
# VRAM hygiene (borrowed from MiniMaxH3_Director/director/vram_cleanup.py)
# ---------------------------------------------------------------------------
# 实现已下沉到 h3/vram.py：engine 的段间清理也要用它，而 engine 不能 import
# director（会成环）。这里保留旧名，调用点不用改。
def _throw_if_interrupted():
    """段间检查队列取消。

    ★ 用 getattr 取而不是直接 ``comfy.model_management.throw_...()``：这个函数是
      较新版本才有的，而离线回归把 ``comfy`` 换成了只带 utils 的桩；直接属性
      访问会让"段间取消"这一行在旧 ComfyUI / 测试里变成 AttributeError ——
      取消是锦上添花，不能反过来把渲染本身弄崩。
    """
    fn = getattr(getattr(comfy, "model_management", None),
                 "throw_exception_if_processing_interrupted", None)
    if fn is not None:
        fn()


# ---------------------------------------------------------------------------
# Frame-grid planning
# ---------------------------------------------------------------------------
def _shot_windows(shot, index, total, default):
    """本段的 ``(replay_in, tail_out)``（秒）。

    PACK 解析出来的 shot 自带 ``replay_in`` / ``tail_out`` 两个字段（见
    ``prompt_pack.segment_windows``），直接照用 —— 那份算法站在整条链上，
    知道谁是首段谁是末段，是唯一权威。手写 JSON 没有这两个字段时退化成
    「首段无回放、末段无锚点」的老规则。

    ``hard_cut`` 两个窗口都归零：硬切段既不回放上一段，也不给下一段留锚点。
    """
    return storyboard_mod.shot_windows(shot, index, total, default)


def _shot_plan(seconds, replay_in=0.0, tail_out=0.0,
               duration_is_new_content=True):
    """Snap one shot onto H3's 17k+5 grid and report what that costs.

    Mirrors the arithmetic ``H3 Script Batch Render`` performs so the numbers
    in the report are the numbers the render will actually use.

    两个方向必须分开算（minimax-h3-shot-segment_en 规范 0.1 / 1.4）：

    * ``replay_in`` — 段**首**回放上一段结尾。它**占生成时长**，因为这段画面
      是下一段要重新生成出来的：``gen = new + replay_in``。拼接时这段会被跳过
      （与上一段尾部重叠）。
    * ``tail_out``  — 段**尾**切给下一段当锚点。它**不占生成时长**：锚点就是
      本段新增内容最后那 1.6 秒（规范 1.4 要求这段无台词），渲完从结果里切
      出来即可，不需要多生成。

    以前两者合成一个 ``handoff``，结果首段被多加 1.6 秒生成（多出来的内容
    剧本里没有，模型只能自由发挥 → 成片"乱说话"），末段又因为 ``is_last``
    把回放归零、少生成 1.6 秒（提示词时间码写到 8.6s 却只给 7s，动作被挤压）。
    """
    return storyboard_mod.shot_plan(
        seconds, replay_in, tail_out, duration_is_new_content)


def _rebase_disk_progress(done_indices, done_count, start_index, total):
    """把**会话全局**段号换算成**本批次**的 1..total 段号。

    ``disk_segments()`` / ``disk_segment_indices()`` 报的是 seg_NN.mp4 里的 NN
    （会话全局），而面板时间线画的是本批次的分镜（1..total）。追加模式
    （chain_state 接着一个已有会话）下两者差一个 start_index 偏移：已有 4 段的
    会话再追加 4 段，全局段号是 5..8，面板上却只有 1..4。直接下发会让前端
    doneSet 塞进 5/6/7/8 —— 面板上一段都不存在，进度条瞬间 100%、轨道一段都
    不亮、小马也无段可跑。

    ``start_index == 0``（普通断点渲染）是恒等变换。返回 ``(indices, count)``。
    """
    indices = sorted(int(i) for i in (done_indices or []))
    count = int(done_count or 0)
    start = int(start_index or 0)
    total = int(total or 0)
    if not start:
        return indices, count
    return ([i - start for i in indices if start < i <= start + total],
            max(0, min(total, count - start)))


def _why_not_reused(sess, manifest, index, plan, prompt, resolved_seed, vae=None):
    """断点续渲：这一段**为什么**不会被复用？返回一句人话，或 None（应当能复用）。

    ★★ 只用**已经记录在 manifest 里的事实**做对账，不重算缓存键（2026-09-20 第 44 轮）。
       缓存键是 prompt / 参考图 digest / 上一段 key / settings 的哈希，离线复刻不了；
       猜错会让面板撒谎，比不报更糟。而下面这四项**都是缓存键的成分**，
       任何一项对不上，键就必然不同 —— 所以结论可靠：只可能漏报，不会误报。

    为什么需要它：渲染节点只在**命中**时打 `-- reusing seg_NN.mp4`，没命中时日志里
    只有一行普通的 `segment N: ...`。于是「断点渲染没从已有的继续」在日志里完全
    看不出原因 —— 实测那次是 `ref_image_size` 读到非法值 1，参考图被压成 32×32，
    参考图 digest 全变 → 键永远对不上。现在这一段会直接把差异列出来。
    """
    try:
        path = sess.segment_path(index)
        if not os.path.exists(path):
            return "磁盘上没有 %s" % os.path.basename(path)
        records = (manifest or {}).get("segments") or []
        if index >= len(records):
            return "manifest 里没有第 %d 段的记录" % (index + 1)
        rec = records[index]
        if not isinstance(rec, dict) or not rec:
            # 记录位置存在但是空的（手改过 manifest / 老版本残留）——
            # 当成"没有记录"报，别把 None 当成"段长 None"去跟 277 比。
            return "manifest 第 %d 段的记录是空的" % (index + 1)
        if rec.get("recovered"):
            # 磁盘补齐的记录没有原始键，只能靠"链条是否还完整"判定。
            # ★ 2026-12-05：还得看段长与渲染身份 —— ``Session.cached`` 现在对补齐
            #   记录也做这两项对账（见那边注释），这里必须同口径，否则面板会对着
            #   一段正在重渲的段说"没理由，可以复用"，正是本函数最不该犯的错。
            if not sess.resume_intact:
                return ("manifest 缺第 %d 段的原始缓存键（靠磁盘补齐），"
                        "而本次已经重渲过更早的段 —— 链条断了，后面的段必须跟着重渲"
                        % (index + 1))
            try:
                _len = int(rec.get("length") or 0)
                _want = int(plan["frames"] or 0)
            except (TypeError, ValueError):
                _len = _want = 0
            # ★ 2026-12-05（第 7 轮）：**没探出来**（unknown）和**探出 0** 必须由这里
            #   区分开 —— ``Session.cached`` 对补齐记录的 unknown 已经判不命中，本函数
            #   不同口径的话，面板会对着一段"总长算不出来 / 接缝不知道裁几帧"的段说
            #   "没理由，可以复用"。
            try:
                _need_tail = int(plan.get("tail_frames") or 0) > 0
            except (TypeError, ValueError):
                _need_tail = False
            if rec.get("length_unknown") or (_need_tail and rec.get("tail_unknown")):
                return ("manifest 缺第 %d 段的原始缓存键（靠磁盘补齐），而盘上那个文件的"
                        "帧数/交接窗**没探出来**（不是 0 帧）—— 拼接算不出总长、接缝不知道该"
                        "裁几帧，不能按 0 交付，重渲这一段" % (index + 1))
            if _len and _want and abs(_len - _want) > session_mod.RECOVERED_LENGTH_SLACK:
                return ("manifest 缺第 %d 段的原始缓存键（靠磁盘补齐），而段长对不上："
                        "盘上 %d 帧 / 本次规划 %d 帧 —— 分镜改过，这段是另一个剧本的"
                        "产物，必须重渲" % (index + 1, _len, _want))
            _render_now = _render_identity(vae)
            if rec.get("render") != _render_now:
                return ("manifest 缺第 %d 段的原始缓存键（靠磁盘补齐），且渲染代码身份"
                        "对不上（记录 %s / 当前 %s）—— 重渲一次以套用到新的解码/编码路径"
                        % (index + 1, rec.get("render") or "(无从推断)", _render_now))
            return None
        diffs = []
        if rec.get("length") != plan["frames"]:
            diffs.append("段长 %s → %s 帧" % (rec.get("length"), plan["frames"]))
        if rec.get("handoff") != plan["tail_frames"]:
            diffs.append("尾部锚点 %s → %s 帧"
                         % (rec.get("handoff"), plan["tail_frames"]))
        # ★ 2026-09-30：修复时主动换过种子的段（``reseeded``）不再按种子对账 ——
        #   否则「单段修复」在整链重跑时会被判成缓存失效，把刚修好的段又重渲一遍，
        #   等于修复白做（而且重渲回去的还是同一个坏结果）。
        if not rec.get("reseeded") and rec.get("seed") != resolved_seed:
            diffs.append("种子 %s → %s" % (rec.get("seed"), resolved_seed))
        # ★ 只有种子不同 ≠ 这段要重烧：渲染节点会沿用记录种子把它复用掉
        #   （``session.RESUME_ADOPT_SEED``，那边是拿最终命中用的同一个谓词实测过
        #   才领回的）。这里必须同口径，否则日志会对着一段**正在被复用**的段说
        #   "本次不复用 —— 缓存键对不上：种子 X → Y"，用户于是去点全部渲染，
        #   把整条链重烧一遍（2026-12-05 实测正是这条路径，白烧约 30 分钟）。
        if (diffs and len(diffs) == 1 and diffs[0].startswith("种子 ")
                and session_mod.RESUME_ADOPT_SEED):
            log("segment %d: 只有种子不同 —— 断点续渲沿用已渲段的记录种子，本段复用、"
                "不重烧（要按新种子重拍请用全部渲染）。", index + 1)
            diffs = []
        old_prompt = str(rec.get("prompt") or "")
        if old_prompt and old_prompt.strip() != str(prompt or "").strip():
            diffs.append("提示词变了（%d → %d 字符）"
                         % (len(old_prompt), len(str(prompt or ""))))
        if diffs:
            return ("缓存键对不上：" + "；".join(diffs)
                    + "（参考图内容/尺寸、画布宽高、采样器等变化也会走这条）")
        # ★ 键的每一项成分都对得上，这一段却仍然不会被复用 —— 渲染代码自身换了
        #   （解码路数 / tile 几何 / 段编码 GOP），或者**解码器换了另一份权重**。必须
        #   单独报出来：本函数的契约是「返回 None = 应当能复用」，漏掉这一层就等于
        #   面板对着一条正在重渲的段说"没理由，可以复用"（2026-12-02 花屏修不掉时最想
        #   看的就是这句话）。
        render_now = _render_identity(vae)
        _old_render = str(rec.get("render") or "")
        if rec.get("render") != render_now:
            if _old_render and "vae:" not in _old_render:
                return ("缓存键一致，但记录里**没有 VAE 身份**（%s）—— 无从对账这段是"
                        "哪份解码权重解出来的，按重渲处理（换了 VAE 之后第一次续渲"
                        "必然走这里；此后每条新记录都带身份，自动维持一致）"
                        % _old_render)
            if _identity_vae_only(_old_render, render_now):
                return ("缓存键一致，但这段是**另一份视频 VAE 权重**解出来的"
                        "（记录 %s / 当前 %s）—— 解码器换了，旧段必须重渲；"
                        "加步数、换参考图尺寸都改不了它"
                        % (_old_render, render_now))
            return ("缓存键一致，但这段是**旧版渲染代码**烧出来的（记录 %s / 当前 %s）"
                    "—— 重渲一次以套用到新的解码/编码路径"
                    % (_old_render or "(旧记录无此字段)", render_now))
        return None
    except Exception as exc:
        # ★ 不能静默 return None。本函数的约定是「返回 None = 应当能复用」，
        #   静默兜底等于把"**对账失败**"说成了"**可以复用**" —— 与它
        #   「只可能漏报、不会误报」的设计目的正好相反，用户会看到一段
        #   本该重渲的段被当成可复用。
        log("segment %d: 缓存对账失败（%s）—— 判不出为什么没复用，按不复用处理",
            index + 1, exc)
        return None


def _repair_reseed(settings, index):
    """单段修复时给该段换一个种子（LCG 跳变，与 ``subtitle_qc`` 同式）。

    ★ 2026-09-30 为什么必须有它：
      段种子是 ``_resolve_seed`` 的纯函数 —— ``chain_seed + (index+1)*9973``。
      同一个 ``chain_seed`` 下，「单段修复」会**逐比特复现**上一次的采样结果，
      **包括它本来要修的那个瑕疵**。实测：v25sub 的 seg_04 在 37.75–38.25s
      出现约 0.5s 的人脸拖影花屏（帧 906–918，正落在该段尾部锚点窗内），
      而修复路径原本传的 ``seed_override=0`` ⇒ 再修一次还是同一张花屏。
      用户当时唯一的出路是把 ``chain_seed`` 整个换掉 —— 那会**连累全部 5 段**
      重新抽签（每段都可能抽出新的瑕疵），代价 81 分钟而不是 16 分钟。

      跳变用 ``old * 1103515245 + 12345``（不是加常数）—— 同 ``subtitle_qc``：
      实测加常数会产生高度相关的样本，乘法跳变去相关更有效。
      换过的种子由修复节点记进 manifest（``reseeded: true``），
      于是整链重跑时该段仍被判定为可复用，修复不会白做。
    """
    base = _resolve_seed(settings, {"seed": 0}, index)
    return (base * 1103515245 + 12345) % (1 << 63)


def _resolve_ref_image_size(own_mode, settings):
    """消除「导演节点数字预设 + H3 链路设置=match」的静默抵消。

    只针对这一种**确定无风险**的组合出手：导演节点已经把参考图长边封顶在
    数字预设（512/768/1024/1536 ≤ 2048）上，核心再按 match（画布面积、只降不升）
    压一次只会把用户的显式选择完全抵消；此时把传给核心的 ``ref_image_size``
    提升为 ``max``，核心那一次缩放（2048 短边、只降不升）便不再二次压缩。

    * ``own_mode == match`` 或两边一致：原样返回，缓存键与行为逐比特不变。
    * ``own_mode == max`` + ``chain == match``：刻意**不**静默放大到 2048 短边
      （8 GB 显卡可能突然 OOM），继续交给 ``_ref_size_conflict_note`` 告警。
    """
    chain_raw = str((settings or {}).get("ref_image_size") or "").strip()
    own_raw = str(own_mode or "").strip()
    if not chain_raw or not own_raw:
        return settings, ""
    chain = _ref_mode_text(chain_raw)
    own = _ref_mode_text(own_raw)
    numeric = [opt.lower() for opt in REF_SIZE_OPTIONS
               if opt not in (REF_SIZE_MATCH, REF_SIZE_MAX)]
    if own in numeric and chain == REF_SIZE_MATCH:
        updated = dict(settings, ref_image_size=REF_SIZE_MAX)
        note = ("参考图尺寸已自动放行：导演节点=%s、「H3 链路设置」=%s，已将传给核心的 "
                "ref_image_size 自动升为 max（2048 短边、只降不升），避免导演节点预缩后的"
                "参考图被核心二次压回画布面积。无需再手动改「H3 链路设置」。"
                % (own, chain))
        return updated, note
    return settings, ""


def _backup_joined_film(out_path):
    """局部重渲前备份既有成片，避免修复/单段对照把原成片静默覆盖丢失。

    返回备份路径；没有旧文件或备份失败返回 ``""``（不阻断拼接）。
    命名 ``<stem>.prev-YYYYMMDD_HHMMSS[_N]<ext>``，已登记进 ``cleanup._is_prev_film``。
    """
    if not out_path or not os.path.isfile(out_path):
        return ""
    try:
        if os.path.getsize(out_path) <= 0:
            return ""
        stem, ext = os.path.splitext(out_path)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cand = "%s.prev-%s%s" % (stem, stamp, ext)
        n = 2
        while os.path.exists(cand) and n < 1000:
            cand = "%s.prev-%s_%d%s" % (stem, stamp, n, ext)
            n += 1
        shutil.copy2(out_path, cand)
        return cand
    except OSError as exc:
        log("director: 局部重渲备份原成片失败（%s）—— 继续拼接", exc)
        return ""


def _validate_run_segments_syntax(text):
    """校验 ``run_segments`` 语法（不依赖总段数），非法时返回错误文案。"""
    raw = str(text or "").strip()
    if not raw:
        return None
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        return "run_segments（选择渲染段）：格式无效 %r —— 请留空或写成如 \"1,3,5-7\"。" % text
    for tok in tokens:
        if "-" in tok:
            parts = tok.split("-", 1)
            a_s, b_s = parts[0].strip(), parts[1].strip()
            if not (a_s.isdigit() and b_s.isdigit() and int(a_s) >= 1 and int(b_s) >= 1):
                return ("run_segments（选择渲染段）：区间 %r 无效 —— 需为正整数区间，"
                        "如 \"1,3,5-7\"。" % tok)
        elif not (tok.isdigit() and int(tok) >= 1):
            return ("run_segments（选择渲染段）：段号 %r 无效 —— 需为正整数或区间，"
                    "如 \"1,3,5-7\"。" % tok)
    return None


def _ref_size_conflict_note(own_mode, settings):
    """两个同名「参考图尺寸」控件打架时的那句告警；一致 / 缺一边就返回空串。

    ★ 这两个控件各管一段，谁也管不了谁（2026-12-04 实测）：

    * **导演节点**上的这个 → ``_ref_edge_limit`` → **本包**那道预缩放（长边封顶）；
    * **「H3 链路设置」**上的那个（``settings["ref_image_size"]``）→ 原样传给核心
      ``MiniMaxH3ReferenceToVideo`` → 核心拿到图之后的**第二次**缩放，且**只降不升**。

    所以导演节点先压下去之后，链路设置改成 max 也救不回来。实测 2048×1088 的四视图、
    画布 544×960：链路设置=max、导演节点=match，实际进模型仍是 **960×512**（= match
    的结果），用户设的 max 完全是死的，而日志里此前一句都没有 —— 用户只能反复调一个
    不生效的旋钮。

    仓库工作流两边都是 match，上游没接时 ``settings`` 里也没有这个键，两种情况都返回
    空串：既有工作流升级后行为逐比特不变。

    ★ 2026-12-21 修正第二档的文案。原来只有"导演节点=match"与"导演节点≠match"两支，
      于是**数字预设**（512/768/1024/1536）也被当成了"导演节点不预缩"那一支 ——
      那一句是假的：``_ref_edge_limit`` 对数字预设是**长边封顶**，它预缩了。后果是
      告警把 1024 说成"实际效果等同 max"，还建议"把「H3 链路设置」也改成 1024" ——
      链路设置那个控件只有 match / max 两档，**照着改不了**。
      真实行为（对着核心 ``nodes_minimax_h3.py:318-325`` 与本机 2048×1280 四视图、
      画布 768×448 实算）：

        导演节点      链路设置   进模型的尺寸
        match         match      736×448
        1024          match      736×448      ← 预设被完全抵消
        1024          max        1024×640     ← 预设生效
        max           match      736×448      ← 实际等同 match
        max           max        2048×1280

      所以现在按三支写：**数字预设 + 链路设置=max 是没有冲突的**（核心那一档是
      2048 短边、只降不升，导演节点压完它就不再动），不报。
    """
    chain_raw = str((settings or {}).get("ref_image_size") or "").strip()
    own_raw = str(own_mode or "").strip()
    # ★ 「缺一边」要按**原值**判，不能用归一化后的值：``_ref_mode_text(None)`` 回落到
    #   "match"（那是"读不出合法预设"的兜底），而"没接上游"必须与"确实是 match"
    #   分开 —— 前者不报，后者要报。
    if not chain_raw or not own_raw:
        return ""
    chain = _ref_mode_text(chain_raw)
    own = _ref_mode_text(own_raw)
    if chain == own:
        return ""
    numeric = [opt.lower() for opt in REF_SIZE_OPTIONS
               if opt not in (REF_SIZE_MATCH, REF_SIZE_MAX)]
    if own == REF_SIZE_MATCH:
        return ("参考图尺寸不一致：导演节点=%s、「H3 链路设置」=%s —— 实际生效的是"
                "**%s**。导演节点会先把参考图长边压到画布长边，核心那一缩只降不升，"
                "链路设置上的 %s 救不回来。要真的用 %s，把**导演节点**上的"
                "「参考图尺寸」也改成 %s（代价是显存与时间）。"
                % (own, chain, own, chain, chain, chain))
    if own in numeric:
        # 导演节点预缩到长边上限；核心只降不升 —— 链路设置=max 时核心那一次缩放
        # 根本不会动（2048 短边 > 导演压完的尺寸），预设如实生效，**没有冲突**，
        # 不报。链路设置=match 才会把它按画布面积再压一次（实测等于 match，
        # 预设被完全抵消），那一档才要说话。
        if chain == REF_SIZE_MAX:
            return ""
        return ("参考图尺寸不一致：导演节点=%s、「H3 链路设置」=%s —— 导演节点已经把"
                "参考图长边压到 %s，但核心按 %s 又按画布面积压了一次（**只降不升**），"
                "实测 2048×1280 的四视图在画布 768×448 下两种写法都落到 **736×448**，"
                "预设被完全抵消。要真的用 %s，把**「H3 链路设置」**上的「参考图尺寸」"
                "改成 **max** —— 核心那一档是 2048 短边、同样只降不升，导演节点压完"
                "它就不再动了。"
                % (own, chain, own, chain, own))
    # own == max：导演节点不预缩，核心那一档说了算。
    return ("参考图尺寸不一致：导演节点=%s、「H3 链路设置」=%s —— 导演节点不预缩，"
            "但核心会按链路设置的 %s 把参考图压到画布面积，实际效果等同 %s，"
            "多花的显存与时间换不来细节。要真的用 %s，把**「H3 链路设置」**上的"
            "「参考图尺寸」也改成 %s。"
            % (own, chain, chain, chain, own, own))


def _ref_mode_text(mode):
    """把控件值归一化成可比较的小写文本（``_ref_edge_limit`` 与有效尺寸共用一套）。

    JSON 往返会把 ``"512"`` 变成 ``512.0``、把布尔 ``True`` 变成 ``"true"``；归一化只为
    让**合法预设**能被认出来，认不出的由调用方决定怎么回落。
    """
    if isinstance(mode, bool):
        return str(mode).lower()
    if isinstance(mode, (int, float)) and float(mode).is_integer():
        return str(int(mode))
    return str(mode if mode is not None else REF_SIZE_MATCH).strip().lower()


def _ref_edge_limit(mode, settings):
    """Long-edge cap for reference images, or None when there is nothing to fit.

    ``match`` follows the render canvas (a reference bigger than the output buys
    nothing but VRAM); the presets are plain pixel caps. ``None`` means
    "downscale is off" — the 32px snap below still runs.

    ★★ 非法值必须回落到 ``match``，**绝不能**按"抽出数字"硬解析（2026-09-20 实测）：
       历史工作流的 ``widgets_values`` 一旦错位（见 skill 坑 49），
       ``ref_image_size`` 会读到别人的值 ``1`` —— 而旧实现会把 ``str(1)`` 里的
       数字抽出来当成长边上限，于是 ``max_edge = 1``：

         · 参考图被压成 **32×32**，人物/场景参考等于没有，画质直接崩；
         · 参考图的 ``digest`` 全变 → **缓存键永远对不上** →
           「断点渲染」每次都从头重渲，**日志里一条 ``-- reusing`` 都没有**。

       实测对照：09-15 / 09-19 该值为 ``match`` 时缓存能命中（3 段复用）；
       09-20 全天该值错位成 ``1``，缓存命中数 = 0。
       所以这里改成**只认声明过的选项**，其余一律回落 ``match`` 并打警告 ——
       宁可退回默认行为，也不要静默把图压成 1px、把缓存全部作废。
    """
    # 数字形态先归一化：JSON 往返会把 "512" 变成 512.0，布尔 True 会变成 "true"。
    # 归一化只为了让**合法预设**能被认出来；认不出的照旧回落 match。
    # （同一套归一化也在 ``_ref_effective_size`` 里用，两处口径必须一致。）
    text = _ref_mode_text(mode)
    if text == REF_SIZE_MATCH:
        return _canvas_ref_limit(settings)
    if text == REF_SIZE_MAX:
        return None                      # 历史选项：显式关闭缩放
    if text in [opt.lower() for opt in REF_SIZE_OPTIONS]:
        return int(text)                 # 512 / 768 / 1024 / 1536
    log("ref_image_size=%r 不是合法预设 %s —— 已按 %r 处理。"
        "（继续按旧逻辑抽数字会把它当成 1px 上限：参考图被压成 32×32，"
        "且缓存键与已渲段对不上，断点渲染会一直从头重渲）",
        mode, REF_SIZE_OPTIONS, REF_SIZE_MATCH)
    return _canvas_ref_limit(settings)


def _canvas_ref_limit(settings):
    """``match`` 口径：跟随渲染画布的长边；取不到就返回 None（不缩放）。"""
    try:
        return (max(int(settings.get("width") or 0),
                    int(settings.get("height") or 0)) or None)
    except (TypeError, ValueError):
        return None


def _fit_ref_image(image, max_edge):
    """Downscale only, then snap H/W to 32. Returns ``(tensor, changed, w×h, w×h)``."""
    # An empty batch is "no reference image at all": leave it alone rather than
    # trying to resize zero frames (and reporting it as a change).
    if image is None or getattr(image, "ndim", 0) != 4 or image.shape[0] == 0:
        return image, False, None, None
    rgb = image[..., :3]
    height, width = int(rgb.shape[1]), int(rgb.shape[2])
    scale = 1.0
    if max_edge and max(height, width) > max_edge:
        scale = float(max_edge) / float(max(height, width))
    new_h = max(CANVAS_STRIDE,
                int(round(height * scale / CANVAS_STRIDE) * CANVAS_STRIDE))
    new_w = max(CANVAS_STRIDE,
                int(round(width * scale / CANVAS_STRIDE) * CANVAS_STRIDE))
    if (new_h, new_w) == (height, width):
        return image, False, (width, height), (width, height)
    resized = comfy.utils.common_upscale(
        rgb.movedim(-1, 1), new_w, new_h, "area", "disabled").movedim(1, -1)
    if image.shape[-1] > 3:                       # keep an alpha channel, if any
        alpha = image[..., 3:]
        if alpha.shape[1:3] != resized.shape[1:3]:
            alpha = comfy.utils.common_upscale(
                alpha.movedim(-1, 1), new_w, new_h, "area", "disabled").movedim(1, -1)
        resized = torch.cat([resized, alpha], dim=-1)
    return resized, True, (width, height), (new_w, new_h)


def _ref_effective_size(size, mode, settings):
    """复刻核心 ref2va 对参考图做的**最后一次**缩放，返回真正进模型的 ``(w, h)``。

    ``_fit_ref_image`` 只算到我们把图交给 conditioning 之前那一步。核心
    ``MiniMaxH3ReferenceToVideo.execute`` 拿到 ``ref_image_size`` 之后还会再缩一次
    （``match`` 按生成面积、其余按 2048 **短边**，都只降不升），再对齐到 32。
    报告里只写我们这一步的尺寸，用户就看不见模型实际拿到多少像素 —— 而
    「参考约束弱、人物和光线对不上参考图」恰恰发生在这一缩上。

    与核心同源的字面量（``CANVAS_MULTIPLE=32``、``REF_IMAGE_SHORT_EDGE=2048``）
    在这里按常量复刻而不是 import：核心文件会被 Desktop 更新还原，插件不能
    依赖它的内部符号，只能把口径抄过来并在注释里点名出处。
    """
    try:
        width, height = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None                  # 空批次 / Mock / 坏元组：诊断代码绝不拖垮渲染
    if width <= 0 or height <= 0:
        return None
    try:
        canvas_area = int(settings.get("width") or 0) * int(settings.get("height") or 0)
    except (AttributeError, TypeError, ValueError):
        canvas_area = 0
    # ★ 这里**故意不做归一化**：核心写的是 `if ref_image_size == "match"`，
    #   严格区分大小写、也只认这一个字符串。我们若把 "MATCH" 或 1 当成 match，
    #   算出来的"进模型"尺寸就和真实值不符（核心那支会落到 2048 短边）。
    #   `_ref_edge_limit` 那边要的是"宽容回落"，这边要的是"如实预测"，口径不同。
    if mode == REF_SIZE_MATCH and canvas_area > 0:
        scale = min(1.0, math.sqrt(canvas_area / float(width * height)))
    else:
        scale = min(1.0, REF_IMAGE_SHORT_EDGE / float(min(width, height)))
    def snap(value):
        return max(CANVAS_STRIDE, int(round(value * scale / CANVAS_STRIDE)) * CANVAS_STRIDE)
    return snap(width), snap(height)


def _ref_size_note(mode, settings, shows_eff=True):
    """报告头部那句"参考图尺寸到底怎么算的"。口径写清，用户才知道要改什么。

    旧文案统一写「长边 ≤ X」，而 ``max`` 的 ``X`` 是 ``None`` → 打成"不限"。
    实际上 max 只是**本包**不缩，核心仍会按 2048 短边往下压；写成"不限"会让人
    以为参考图原封不动进了模型，从而完全忽略"进模型"那一列的真实损失。

    ``shows_eff`` 决定 match 那句要不要指「进模型」列：本包已把长边压到画布长边，
    面积通常不再超，核心那一缩就是**恒等**的（实测 2048×1088 → 交付 864×448 →
    进模型仍是 864×448）。此时 ``_ref_line`` 不印第三列，头部却写"见下表「进模型」"
    就是空头支票（2026-12-04 自查发现），所以按实际会不会出现来说话。
    """
    text = _ref_mode_text(mode)
    limit = _canvas_ref_limit(settings)
    if text == REF_SIZE_MATCH:
        return "（本包长边 ≤ %s；核心 match 再按画布面积缩一次%s）" % (
            limit if limit else "不限",
            "，见下表「进模型」" if shows_eff else "，未再缩则不单列")
    if text == REF_SIZE_MAX:
        return "（本包不缩放；核心按 %d **短边**缩，只降不升 —— 强参考口径，慢且吃显存）" % (
            REF_IMAGE_SHORT_EDGE)
    if text in [opt.lower() for opt in REF_SIZE_OPTIONS]:
        return "（长边 ≤ %s；核心已无需再缩）" % text
    return "（非法值，已按 %s 处理）" % REF_SIZE_MATCH


def _ref_budget_notes(label, size, mode, settings, image=None, multiview=None):
    """参考图"进模型到底还剩多少像素"的告警。返回 ``[(类别, 文案)]``，没问题就是空表。

    类别有四种 —— ``low_detail``（有效短边不够）、``cross_axis``（横竖方向对不上）、
    ``collage``（多格拼贴 + 拆分关着）、``max_cost``（选了 max，token 代价）。
    调用方按类别合并，N 张同类只播一条，
    免得 4 张参考图刷出 8 行警告把真正的问题埋掉。

    2026-12-04 实测 PROJECT_NAME：三张参考图都是 **2048×1088 的横向四视图拼图**，
    画布却是 **480×864 竖屏**，``ref_image_size`` 是 ``match``。按面积缩放后每张
    参考图进模型只剩 **864×448**，四视图每格约 216×448 —— 脸只有一百来像素。
    提示词又写着「all light and colour follow <Picture 3>」，而 3 号槽接的是
    另一张人物图。于是参考约束既没绑住场景、也没绑住细节，成片表现就是
    用户说的「画质差 + 光线不稳定」。这些在日志里此前完全看不出来。

    ``image``（第 31 轮加，可选）：这张参考**未经 _fit_ref_image 缩放**的原图。
    cross_axis 那一档原先一律猜"多半是横排多视图拼图"，2026-12-06 现场把一张
    1536×2720 的竖构图场景图（实测白底 2.0%）也说成了拼贴，用户照着去裁根本不
    存在的格子。有原图就能用包里现成的两个探测器定性，三档文案各说各话：
    切得出格 → 说拆分；白底过线但切不出 → 说必须手工裁；白底没过线 → 说是单张、
    方向对不上是取材问题。

    ``multiview``（第 32 轮加，可选）：``ref_multiview`` 的当前值。它决定
    ``collage`` 那一档说不说话 —— 拼贴本身不是病，**拼贴 + 拆分关着**才是。
    ★ 关键改动：白底占比与格子数现在**每次进来都量**，不再只在 ``mismatch >= 1.8``
    里面量。第 31 轮把探测器接进 cross_axis 时，它顺理成章地被当成"方向对不上的
    一种解释"，于是检测能力被那道方向门槛圈住了。而实际会漏的正是**方向对得上**的
    拼贴：2026-12-12 现场，2048×1088（1.88）的四视图板喂 736×416（1.77）的画布，
    ``mismatch`` 只有 1.06，``ref_image_size`` 又是 ``max``（``low_detail`` 也够不着），
    三档全哑；结果模型把**整块白板当内容**渲成了成片头两帧，第 2 帧一次 MAD 141 的
    硬切才进正片，此后画面与参考几乎无关 —— 日志里一个字都没有，切点核对还把那一刀
    报成"剧本没写却跳了"。所以拼贴这条与方向、尺寸彻底解耦，单独一档。
    ``multiview=None``（调用方没给，例如分镜自带的图）时不出 ``collage``，
    宁可不说话也不猜开关状态。
    """
    notes = []
    if not size:
        return notes
    try:
        canvas_w = int(settings.get("width") or 0)
        canvas_h = int(settings.get("height") or 0)
    except (AttributeError, TypeError, ValueError):
        return notes
    if canvas_w <= 0 or canvas_h <= 0:
        return notes
    effective = _ref_effective_size(size, mode, settings)
    if not effective:
        return notes
    eff_w, eff_h = effective
    canvas_short = min(canvas_w, canvas_h)
    eff_short = min(eff_w, eff_h)
    if eff_short < 0.6 * canvas_short:
        notes.append(("low_detail",
            "%s 进模型只剩 %d×%d（画布 %d×%d）—— 参考图短边不到画布短边的 60%%，"
            "模型从参考里能读到的细节本身就比成片少，人物/服装/场景约束会很弱。"
            "要么接更高清的单帧图，要么把「参考图尺寸」换成 max（**导演节点**与"
            "「H3 链路设置」两处都要改：只改链路设置不生效，导演节点会先压一次）。"
            % (label, eff_w, eff_h, canvas_w, canvas_h)))
    # ★ 第 32 轮：这两项**无条件量**。第 31 轮把它们写在 ``mismatch >= 1.8`` 里面，
    #   等于让"是不是拼贴"这个**内容**问题去排队等一个**方向**问题先成立 —— 方向对得
    #   上的拼贴（横板喂横画布）于是永远不被检查，整块白板被渲成首帧也没人说话。
    #   探测器是包里已有的纯读函数，每张参考多跑一次投影扫描，不动像素、不改尺寸。
    white = _white_background_fraction(image) if image is not None else None
    cells = len(_ref_view_boxes(image)) if (image is not None and white is not None
                                            and white >= REF_VIEW_UNIFORM_WHITE) else 0
    ref_aspect = float(eff_w) / float(max(eff_h, 1))
    canvas_aspect = float(canvas_w) / float(max(canvas_h, 1))
    mismatch = max(ref_aspect / canvas_aspect, canvas_aspect / ref_aspect)
    if mismatch >= 1.8:
        head = ("%s 进模型是 %d×%d（%.2f:1），画布却是 %d×%d（%.2f:1）—— 横竖方向差 %.1f 倍。"
                % (label, eff_w, eff_h, ref_aspect, canvas_w, canvas_h, canvas_aspect,
                   mismatch))
        if _ref_mode_text(mode) == REF_SIZE_MATCH:
            # match 的压缩发生在本包这一步（按面积压到画布那一档），说清是谁缩的。
            # 原来写死"横参考喂竖画布"，而第 31 轮现场是**竖参考喂横画布**，那句
            # 正好说反 —— 只报数值，不报方向。
            head += "match 按**面积**缩放，这张进模型已经被压到 %d×%d。" % (eff_w, eff_h)
        # ★ 第 31 轮：**不能再猜"多半是拼贴"**。2026-12-06 现场日志把一张 1536×2720
        #   的竖构图场景图（实测白底 2.0%、内容投影连成一片）说成"横排多视图拼图"，
        #   用户照着去裁根本不存在的格子。这里改成**先看证据**再决定说哪一句：
        #   白底占比 + 能不能切出格，两个函数包里都已经有（第 32 轮起在上方无条件量）。
        if cells >= REF_VIEW_MIN_CELLS:
            tail = ("这张检出 %d 格拼贴，拆分开关开着就会按格注入：每格各自拿到**同一份**"
                    "面积预算（约 %d 万像素/格），单视图有效像素按格数翻。整张注入口径下"
                    "这 %d 个视图要一起挤同一份预算，等于每人只有 1/%d —— 所以别关拆分。"
                    % (cells, int(round(eff_w * eff_h / 1e4)), cells, cells))
        elif white is not None and white >= REF_VIEW_UNIFORM_WHITE:
            tail = ("这张白底占 %.0f%%、像多视图拼贴，但按现在的规则切不出合规的格"
                    "（要么人物在投影上彼此交叠、根本没有成缝的白色间隙，要么缝检出"
                    "了而格宽/比例过不了官方约束）→ 本包只能整张注入。"
                    "这种图**必须手工裁成单张**再接（尽量接近画布比例），"
                    "比调任何采样参数都管用。" % (100 * white))
        else:
            who = ("这张白底只占 %.0f%%，是**单张**图、不是拼贴" % (100 * white)
                   if white is not None else "这张看不出是拼贴")
            tail = ("%s —— 方向相反是**取材**问题而不是拼贴问题：要么把它按画布比例"
                    "裁成 %d×%d 左右再喂，要么把画布转成与它同方向。裁切/转向前别指望"
                    "调采样参数补回来。" % (who, canvas_w, canvas_h))
        notes.append(("cross_axis", head + tail))
    # ★ 第 32 轮新增档：**拼贴 + 拆分关着** = 模型看到的是那块板本身。
    #   上面三档量的都是"参考还剩多少像素"，也就是**约束弱**；这一档是另一种病 ——
    #   参考板被当成**内容**渲出来。H3 的 ref2va 把每张参考当一路视觉 token 吃进去，
    #   一块白底四格板在 token 层面就是一幅"画"，首帧最容易直接复述它。
    #   只在开关明确是 off 时说话：append/replace 下拆分会发生，那是正常用法；
    #   multiview=None（调用方没传，例如分镜自带的图）时不猜状态。
    if cells >= REF_VIEW_MIN_CELLS and str(multiview or "").strip() == "off":
        notes.append(("collage",
            "%s 是 **%d 格拼贴**（白底占 %.0f%%、每格都能切出合规单视图），而"
            "「多视图拆分」现在是 **off** —— 注入口径是整块板，不是 %d 个视图。"
            "这种图的后果不是「约束弱」，是**板子本身被当内容渲进成片**：实测现场"
            "（2026-12-12，736×416 画布、四张 2048×1088 四视图板、拆分 off、"
            "ref_image_size=max）成片头 2 帧（0.083s）就是那块参考板，第 2 帧一次"
            " MAD 141 的硬切才进 Shot 1，此后与参考的灰度相关只有 0.12 —— 也就是"
            "「输出的视频和参考图没啥关系」。修法按代价从小到大：把「多视图拆分」"
            "换成 replace（整张换成单格，最省 token）或 append（其余格追加进预算）；"
            "或者手工把板裁成单张再接。注意这条与方向、尺寸无关 —— 上面两档没报警"
            "不代表这张图没问题。" % (label, cells, 100 * white, cells)))
    if _ref_mode_text(mode) == REF_SIZE_MAX:
        tokens = max(1, eff_w // 16) * max(1, eff_h // 16)
        notes.append(("max_cost",
            "%s 按 max 口径进模型是 %d×%d ≈ %d 个视觉 token，这些 token 每一步采样"
            "都要一起算。8GB 显存上多张这种尺寸很可能 OOM 或明显变慢 —— 换 max 之前"
            "先确认参考图数量与单张尺寸。" % (label, eff_w, eff_h, tokens)))
    return notes


def _prepare_ref_images(images, mode, settings, labels=None, warnings=None,
                        multiview=None):
    """Fit every reference image and describe what happened (for the report).

    ``images`` 可以是**稀疏槽位字典** ``{槽号: tensor}``（节点接进来的参考图，
    见 ``ref_images.collect_slots``），也可以是普通 list（分镜脚本自带的图）。
    进什么出什么：dict 进 dict 出、list 进 list 出，这样调用方不用改。

    ``labels`` 同理：dict 用 ``labels[槽号]``，list 用 ``labels[下标]``。

    ``warnings``（可选）：把"参考图进模型还剩多少像素"这类**只读诊断**合并进去。
    同类问题多张图只播一条（附其余标签），4 张参考图不会刷出 8 行警告。
    本函数不改像素、不改尺寸、不拦渲染 —— 纯为了让用户在报告里看得见
    「参考图其实被 match 压到了 864×448」这种此前完全隐形的约束损失。

    ``multiview``（第 32 轮加，可选）：导演节点的 ``ref_multiview``，原样转给
    :func:`_ref_budget_notes` 的 ``collage`` 那一档 —— 拼贴要配着开关状态才说得准，
    这个函数正是唯一拿得到**原图张量**的地方（``_split_ref_views`` 那一步在之后）。
    """
    max_edge = _ref_edge_limit(mode, settings)
    as_dict = isinstance(images, dict)
    items = sorted((images or {}).items()) if as_dict else list(enumerate(images or []))
    out = {} if as_dict else []
    details = []
    budget = {}                              # 类别 -> [首条文案, [其余标签]]
    for key, image in items:
        label = None
        if isinstance(labels, dict):
            label = labels.get(key)
        elif isinstance(labels, (list, tuple)) and 0 <= key < len(labels):
            label = labels[key]
        fitted, changed, orig, new = _fit_ref_image(image, max_edge)
        if as_dict:
            out[key] = fitted
        else:
            out.append(fitted)
        row_label = label or ref_images_mod.slot_label(key if as_dict else key + 1)
        effective = _ref_effective_size(new, mode, settings) if new else None
        details.append({
            "label": row_label,
            "orig": ("%dx%d" % orig) if orig else "-",
            "new": ("%dx%d" % new) if new else "-",
            "eff": ("%dx%d" % effective) if effective else "-",
            "changed": changed,
        })
        if warnings is not None:
            for kind, text in _ref_budget_notes(row_label, new, mode, settings,
                                                image=image, multiview=multiview):
                entry = budget.setdefault(kind, [text, []])
                entry[1].append(row_label)
    if warnings is not None:
        for kind in REF_BUDGET_KINDS:
            entry = budget.get(kind)
            if not entry:
                continue
            text, others = entry
            if len(others) > 1:
                text += " 同类还有 %d 张：%s。" % (len(others) - 1, "、".join(others[1:]))
            warnings.append(text)
    return out, details


def _white_background_fraction(image, stride=8):
    """参考图里"大片纯色背景"占多少（0..1）；量不出来就返回 None。

    只数"三通道都很亮"的像素：最小通道 > 0.90 才算背景。人物四视图 / 棚拍定妆照
    这种白底图实测落在 0.48–0.52，实拍场景（卧室、街景）是 0.018 —— 两者差一个
    量级，不需要更细的判据。

    阈值取 0.90 而不是 0.98：JPEG/PNG 的压缩噪声会让纯白背景出现 ±1~3 灰阶的抖动，
    0.90 留出的 0.10（约 25 灰阶）余量足够吸收它，又不会把高光头发丝误判成背景。

    每隔 ``stride`` 取一个像素（只为了省时间，参考图最大 4 MP），统计量不受影响。

    只读：``image`` 一个字节都不改，也不参与任何缓存键。
    """
    if image is None or getattr(image, "ndim", 0) != 4 or image.shape[0] == 0:
        return None
    try:
        rgb = image[..., :3]
        if rgb.shape[1] < stride or rgb.shape[2] < stride:
            return None
        small = rgb[:, ::stride, ::stride, :]
        if int(small.shape[1]) < 2 or int(small.shape[2]) < 2:
            return None
        bright = small.min(dim=-1).values > 0.90
        return float(bright.to(torch.float32).mean().item())
    except Exception:                                    # noqa: BLE001
        # 诊断代码绝不能拖垮渲染：形状怪 / 设备不匹配 / dtype 不支持都返回 None，
        # 调用方按"量不出来"处理（不报）。
        return None


# ---------------------------------------------------------------------------
# 多视图拼贴拆分（2026-12-06 第 29 轮设计，第 31 轮按真实素材重测）
# ---------------------------------------------------------------------------
# ★ 第 31 轮的更正（用户报"成片像蒙一层玻璃"，回查日志才发现这颗根本没生效）：
#   生产日志 16:10 / 16:14 两段都写着「多视图拆分=replace：没检出可拆的拼贴」——
#   也就是说第 29 轮记的"×3.1 有效像素"是**原型算法**在切、出厂代码一格都没切。
#   下面这组数字是拿那三张原图在出厂代码口径下重量出来的：
#     * 白底 **47.6--52.1%**（与第 29 轮一致）；
#     * 列投影缝：``00014`` 有 4 段（宽 506/370/207/386），``00005``/``00013``
#       **一个方向都切不出来** —— 每列内容占比最低只有 0.050 / 0.083，四个人物
#       在横向上彼此交叠，白色竖缝根本不存在（不是噪声把缝盖住的，换抗噪的
#       占比判据也一样，实测见 docs 第 31 轮）；
#     * 那 4 段按官方每格约束（每边 ≥256、宽高比 0.4--2.5）量：370×1088 = 0.34、
#       207×1088 = 0.19 → **越界**，而 1088 高里裁白只能到 1009，救不回来；
#     * 均匀网格兜底：切点邻域内容占比 ``00014`` k=2 为 **0.000**、``00013``
#       k=2 为 0.215（列中位 0.686 的 0.31 倍）、``00005`` k=4 里有一处 **1.000**
#       ——正切在人物身上，必须否掉。阴性对照 6 张实拍单图（含 1312×736 横构图）
#       所有切点邻域都是 1.000 → 判据不会误切单图。
#   所以这轮**能兑现的是 ×2，不是 ×3.1**：缝路径改成"短段合并后再判"（370+207
#   并成 577、再把 386 并回去 → 506 / 963 两格），并加"白底图均匀网格 + 谷值校验"
#   兜底。三张里预计 2 张各切 2 格、1 张仍按整张注入。
#   面积预算按**每张参考**计（见 ``ref_images`` / ``_fit_ref_image``），所以切 2 格
#   = 这套素材的参考像素翻倍：整张 2048×1088 进 960×544 画布的 match 预算只有
#   992×512（每视图约 12.7 万像素），切两格后每格各拿同一份预算 → 每视图约 25 万。
#   参考 token 同步翻倍：单格 691×735 → 21×22 ≈ 473 token/格（整张 992×512 = 31×16
#   = 496），三张全切会到 ~2800，再加场景图就越过出厂 ``ref_view_budget=3000``
#   —— 预算到了就停止追加视图，所以这条链不会失控。
#   ★ 这**不需要**把 ``ref_image_size`` 改成 ``max``：``max`` 按 2048 短边算，整张
#     拼贴在 max 下不缩（2.2 MP、2176 token），反而更贵。拆分 + 保持 ``match`` 才是正解。
#
# 代价是 ``<Picture N>`` 编号会挪位：核心按接图顺序编号（见
# ``engine._reference_conditioning`` 的 docstring），往列表中间插一张图，后面每张
# 的编号都 +1 —— 不改写提示词就是**静默换脸**，正是本包 ``ref_images`` 整篇在防的
# 那类事故。所以视图追加与 ``rewrite_picture_tags`` 永远成对出现，且默认关闭。

#: 一格里"内容"的判定阈值：最小通道 < 此值算内容，否则算白底。与
#: ``_white_background_fraction`` 的 0.90 同源，略紧一档避免把灰边算成内容。
REF_VIEW_INK = 0.92
#: 列/行方向上多宽的空带才算"格子之间的缝"（按短边比例，最少 4 px）。
REF_VIEW_GAP_RATIO = 0.012
#: 拆出来的格数上下限。超过上限说明这不是拼贴（是连拍/九宫格字幕图之类）。
REF_VIEW_MIN_CELLS = 2
REF_VIEW_MAX_CELLS = 6
#: 官方单张参考图约束（docs.comfy.org H3 参考节点）：每边 ≥256、宽高比 0.4--2.5。
#: 切出来的格不满足就别切 —— 越界的格会被核心 adapt 掉或根本进不去。
REF_VIEW_MIN_SIDE = 256
REF_VIEW_ASPECT = (0.4, 2.5)
#: 一格的内容占比下限：低于这个就是"缝里混进了半个人"，切出来是残缺图。
REF_VIEW_FILL = 0.12
#: 投影判据用**占比**而不是"这一列有没有内容"。``.any()`` 对 JPEG 噪声零抗性：
#: 缝里只要有一个孤立噪点，整条缝就判不出来。实测这三张图两种判据结论相同
#: （00005 / 00013 是真的没有竖缝，不是被噪点盖住的），但占比判据在别的素材上
#: 才站得住，所以换过来。0.08 = 一列里至少 8% 的像素有内容才算"这列是格子"。
REF_VIEW_COL_INK = 0.08
#: 均匀网格兜底只对"大片纯色背景"的拼贴开（白底占比下限）。实拍单图白底实测
#: 0.0--0.7%，白底定妆照 47.6--52.1% —— 差两个数量级，这一道就够把它们分开。
REF_VIEW_UNIFORM_WHITE = 0.30
#: 切点邻域内容占比 / 全图列中位，超过这个系数就认为切在人物身上（否掉）。
#: 实测：00014 k=2 → 0.00（真空隙）、00013 k=2 → 0.31、00005 k=4 → 有一处 1.99、
#: 6 张实拍单图全部 1.00。
REF_VIEW_VALLEY_RATIO = 0.40


def _content_runs(mask, min_gap):
    """一维 bool 张量 → 内容区段 ``[(起, 止), ...]``（止为开区间）。

    间隔 ≤ ``min_gap`` 的相邻区段会**合并**：白底 JPEG 噪声、格子边缘的淡阴影都会
    在缝里留下几个孤立像素，不合并就会把一张图切成七八段。
    """
    idx = mask.nonzero().flatten()
    if idx.numel() == 0:
        return []
    runs = []
    start = prev = int(idx[0])
    for raw in idx.tolist()[1:]:
        if raw - prev > min_gap:
            runs.append((start, prev + 1))
            start = raw
        prev = raw
    runs.append((start, prev + 1))
    return runs


def _valid_cells(ink, xruns, yruns, h, w):
    """两轴区段的笛卡尔积 → 每格都合规时返回格表，任何一格越界就返回 ``[]``。"""
    if len(xruns) > 1 and len(yruns) > 1 and len(xruns) * len(yruns) > REF_VIEW_MAX_CELLS:
        # 两个方向都"有缝"多半是投影噪声（头发丝、淡阴影）：只认缝更多的那一轴。
        if len(xruns) >= len(yruns):
            yruns = [(0, h)]
        else:
            xruns = [(0, w)]
    cells = []
    for (y0, y1) in (yruns or [(0, h)]):
        for (x0, x1) in (xruns or [(0, w)]):
            cw, chh = x1 - x0, y1 - y0
            if cw < REF_VIEW_MIN_SIDE or chh < REF_VIEW_MIN_SIDE:
                return []                             # 有一格太小：这条路径不可用
            if not REF_VIEW_ASPECT[0] <= float(cw) / float(chh) <= REF_VIEW_ASPECT[1]:
                return []                             # 越界格会被核心再动一次
            if float(ink[y0:y1, x0:x1].to(torch.float32).mean().item()) < REF_VIEW_FILL:
                return []                             # 缝里混进半个人：切坏了
            cells.append((y0, y1, x0, x1))
    return cells


def _merge_short_runs(runs, min_len):
    """不足 ``min_len`` 的段并进邻居（连带它们之间的缝），直到达标或只剩一段。

    ★ 第 31 轮的病灶就在这里：原实现对"有一格越界"是**整张放弃**，而真实素材
      00014 的段宽恰好是 506/370/207/386 这种不等宽 —— 一格越界就把能用的三格一起
      扔掉，生产日志里就成了"没检出可拆的拼贴"。并成 506/1422 两格照样每视图翻倍。
    """
    runs = [(int(a), int(b)) for (a, b) in runs]
    while len(runs) > 1:
        lens = [b - a for (a, b) in runs]
        i = min(range(len(lens)), key=lambda k: lens[k])
        if lens[i] >= min_len:
            return runs
        if i == 0:
            runs[0:2] = [(runs[0][0], runs[1][1])]
        elif i == len(runs) - 1:
            runs[-2:] = [(runs[-2][0], runs[-1][1])]
        elif lens[i - 1] <= lens[i + 1]:
            runs[i - 1:i + 2] = [(runs[i - 1][0], runs[i + 1][1])]
        else:
            runs[i:i + 2] = [(runs[i][0], runs[i + 1][1])]
    return runs


def _valley_uniform(ratio, k, min_len):
    """长轴均分 ``k`` 份可行 → 每份宽度；不可行（切点不是谷）给 ``None``。

    切点邻域的内容占比必须 ≤ 全轴中位 × ``REF_VIEW_VALLEY_RATIO``，否则这一刀是切在
    人物身上。实测：00014 k=2 邻域峰值 0.000、00013 k=2 是 0.215（中位的 0.31 倍），
    而 00005 k=4 有一个切点是 1.000（正切在人物上）→ 否掉；6 张实拍单图所有切点
    都是 1.000 → 全否。
    """
    n = int(ratio.numel())
    cell = n // k
    if cell < min_len:
        return None
    med = float(ratio.median())
    if med <= 1e-6:
        return None
    pad = max(2, int(round(n * 0.008)))
    for i in range(1, k):
        b = i * cell
        peak = float(ratio[max(0, b - pad):min(n, b + pad)].max())
        if peak > REF_VIEW_VALLEY_RATIO * med:
            return None
    return cell


def _uniform_cells(ink, fx, fy, h, w):
    """没有缝、但确实是白底拼贴时的兜底：长轴均分 + 谷值校验。"""
    if float((~ink).to(torch.float32).mean().item()) < REF_VIEW_UNIFORM_WHITE:
        return []                                     # 不是白底图：单张实拍，别切
    for ratio, n, other, along_x in ((fx, w, h, True), (fy, h, w, False)):
        min_len = max(REF_VIEW_MIN_SIDE,
                      int(math.ceil(REF_VIEW_ASPECT[0] * float(other))))
        for k in range(REF_VIEW_MAX_CELLS, 1, -1):    # 格数多的先试
            cell = _valley_uniform(ratio, k, min_len)
            if cell is None:
                continue
            boxes = []
            for j in range(k):
                a = j * cell
                b = (j + 1) * cell if j < k - 1 else n
                seg = ink[:, a:b] if along_x else ink[a:b, :]
                if (b - a) < min_len or \
                        float(seg.to(torch.float32).mean().item()) < REF_VIEW_FILL:
                    boxes = []
                    break
                boxes.append((a, b))
            if boxes:
                return ([(0, h, a, b) for (a, b) in boxes] if along_x
                        else [(a, b, 0, w) for (a, b) in boxes])
    return []


def _ref_view_boxes(image):
    """白底多视图拼贴 → 每格 ``(y0, y1, x0, x1)``；**不像拼贴就返回 ``[]``**。

    两条路径，先严后宽：

    1. **缝路径**：列/行投影用**内容占比**（``REF_VIEW_COL_INK``）而不是"有没有
       内容"取段，再把不足官方单格约束的段并进邻居。四视图定妆照、三视场景图、
       2×2 网格都符合这个模型，实拍照片投影只有一个区段 → 自然不切。
    2. **均匀网格兜底**：缝路径**一个方向都看不出缝**（行列投影各只有一个内容
       区段）时，若这张图白底占比过线（拼贴的特征，实拍是 0.0--0.7%）就按长轴均分
       试 k=6..2，每个切点邻域必须是**真空谷**。缝路径看到了缝却判不合格是**否决**，
       不再走兜底。
       真实素材 00013 靠这条切得开（四个人物横向彼此交叠、白色竖缝压根不存在，
       实测每列内容占比最低 0.083）。00005 最低 0.050 **低于** ``REF_VIEW_COL_INK``
       → 缝路径检出竖缝、却因格宽/比例不合规作废 → 按上面的规则不再兜底，
       这种图只能手工裁（预检 cross_axis 那档文案就是这么说）。

    不做模板匹配、不做 OCR、不改像素；任何一格不合规就整条路径作废，宁可退回
    "送整张"也不送残缺图。
    """
    try:
        rgb = image[..., :3]
        if rgb.ndim != 4 or int(rgb.shape[0]) == 0:
            return []
        plane = rgb[0]                                    # 只判第一帧
        h, w = int(plane.shape[0]), int(plane.shape[1])
        if h < REF_VIEW_MIN_SIDE * 2 or w < REF_VIEW_MIN_SIDE * 2:
            return []                                     # 小图不值得切
        ink = plane.amin(dim=-1) < REF_VIEW_INK            # H,W 内容掩码
        fx = ink.to(torch.float32).mean(dim=0)             # 每列内容占比（长度 W）
        fy = ink.to(torch.float32).mean(dim=1)             # 每行内容占比（长度 H）
        xruns = _merge_short_runs(
            _content_runs(fx >= REF_VIEW_COL_INK,
                          max(4, int(round(w * REF_VIEW_GAP_RATIO)))),
            max(REF_VIEW_MIN_SIDE,
                int(math.ceil(REF_VIEW_ASPECT[0] * float(h)))))
        yruns = _merge_short_runs(
            _content_runs(fy >= REF_VIEW_COL_INK,
                          max(4, int(round(h * REF_VIEW_GAP_RATIO)))),
            max(REF_VIEW_MIN_SIDE,
                int(math.ceil(REF_VIEW_ASPECT[0] * float(w)))))
        cells = _valid_cells(ink, xruns, yruns, h, w)
        # ★ 兜底只在**真的看不到缝**时上场（两个方向各只有一个内容区段）。
        #   缝路径已经发现结构却判它不合规（某格 fill<0.12、格边越界）那是**否决**，
        #   不是"没证据"：这种图上再套一层均分，切出来的就是半张空图。漏了这条
        #   约束时 tests/test_v43 的擦白负例立刻复现（把 2×2 里一格擦白，兜底照样
        #   切成左右两个"半空半满"的柱）。
        if (len(cells) < REF_VIEW_MIN_CELLS and len(xruns) <= 1
                and len(yruns) <= 1):
            cells = _uniform_cells(ink, fx, fy, h, w)
        if len(cells) < REF_VIEW_MIN_CELLS or len(cells) > REF_VIEW_MAX_CELLS:
            return []
        # 覆盖度检查：切完的格面积之和要是原图的一半以上，否则说明缝判得太碎，
        # 白底被算成了格（那种情况下每格都只有几个像素的内容）。
        total = sum((y1 - y0) * (x1 - x0) for (y0, y1, x0, x1) in cells)
        if total < 0.45 * h * w:
            return []
        return cells
    except Exception as exc:                              # noqa: BLE001
        # 诊断性拆分失败绝不能拖垮渲染：退回"不拆"，调用方照常送整张。
        warn("参考图多视图检测跳过：%s", exc)
        return []


def _pad_view_to_aspect(view, min_aspect=0.42):
    """白底立绘单视图左右对称补白至最小宽高比，避免瘦长格越界或与邻居粘合。"""
    h, w = int(view.shape[1]), int(view.shape[2])
    if h <= 0 or w <= 0 or float(w) / float(h) >= min_aspect:
        return view
    target_w = int(math.ceil(min_aspect * float(h)))
    pad_total = target_w - w
    pad_l = pad_total // 2
    pad_r = pad_total - pad_l
    out = view.new_full((int(view.shape[0]), h, target_w, int(view.shape[3])), 1.0)
    out[:, :, pad_l:pad_l + w, :] = view
    return out


def _character_turnaround_views(image):
    """白底单行人物多视图定妆照 → ``[纯净特写, 补白正面全身(, 其余视角)]``。

    针对常见「左侧大特写 + 右侧瘦窄正/侧/背全身」四视图板：原有 ``_ref_view_boxes``
    会把 3 个瘦窄全身并成一个宽格、甚至把头发/手指微粘连的特写与正面并成一张多头图。
    这里仅对白底单行人物板做拆分并给瘦窄正面补纯白边，其余拼贴仍走 ``_ref_view_boxes``。
    """
    try:
        rgb = image[..., :3]
        if rgb.ndim != 4 or int(rgb.shape[0]) == 0:
            return []
        plane = rgb[0]
        h, w = int(plane.shape[0]), int(plane.shape[1])
        if h < 512 or w < 1024:
            return []
        ink0 = plane.amin(dim=-1) < REF_VIEW_INK
        if float((~ink0).to(torch.float32).mean().item()) < REF_VIEW_UNIFORM_WHITE:
            return []
        fy = ink0.to(torch.float32).mean(dim=1)
        yruns = _content_runs(
            fy >= REF_VIEW_COL_INK,
            max(4, int(round(h * REF_VIEW_GAP_RATIO))))
        if len(yruns) != 1:
            return []
        y0, y1 = yruns[0]
        ch = y1 - y0
        if ch < REF_VIEW_MIN_SIDE:
            return []
        ink = ink0[y0:y1, :]
        fx = ink.to(torch.float32).mean(dim=0)
        raw_x = _content_runs(
            fx >= REF_VIEW_COL_INK,
            max(4, int(round(w * REF_VIEW_GAP_RATIO))))
        if not raw_x:
            return []
        # 首段过宽（特写与正面全身头发/手指微粘连）时，在 50%~78% 区间找最深谷值切开。
        x0_first, x1_first = raw_x[0]
        span_first = x1_first - x0_first
        if span_first > int(round(0.50 * w)):
            lo = x0_first + int(0.50 * span_first)
            hi = x0_first + int(0.78 * span_first)
            if hi > lo:
                x_min = lo + int(fx[lo:hi].argmin().item())
                left_w = x_min - x0_first
                right_w = x1_first - x_min
                if left_w >= REF_VIEW_MIN_SIDE and right_w >= REF_VIEW_MIN_SIDE:
                    left_med = float(fx[x0_first:x_min].median().item())
                    if left_med > 1e-6 and float(fx[x_min].item()) <= 0.15 * left_med:
                        raw_x = [(x0_first, x_min), (x_min, x1_first)] + list(raw_x[1:])
        if len(raw_x) < 3:
            return []
        c0_a, c0_b = raw_x[0]
        c1_a, c1_b = raw_x[1]
        w0, w1 = c0_b - c0_a, c1_b - c1_a
        a0, a1 = float(w0) / float(ch), float(w1) / float(ch)
        if not (w0 >= REF_VIEW_MIN_SIDE and a0 >= 0.45):
            return []
        if not (w1 >= REF_VIEW_MIN_SIDE and 0.18 <= a1 < REF_VIEW_ASPECT[0]):
            return []
        view0 = image[:, y0:y1, c0_a:c0_b, :]
        view1 = _pad_view_to_aspect(image[:, y0:y1, c1_a:c1_b, :], min_aspect=0.42)
        views = [view0, view1]
        if len(raw_x) >= 3:
            ra, rb = raw_x[2][0], raw_x[-1][1]
            rw = rb - ra
            ra_ratio = float(rw) / float(ch)
            if rw >= REF_VIEW_MIN_SIDE and REF_VIEW_ASPECT[0] <= ra_ratio <= REF_VIEW_ASPECT[1]:
                views.append(image[:, y0:y1, ra:rb, :])
        return views
    except Exception as exc:                              # noqa: BLE001
        warn("人物四视图专项拆分跳过：%s", exc)
        return []


def _split_ref_views(raw_slots):
    """``{槽号: 原图}`` → ``{槽号: [单视图…]}``（拆不动的槽不进表）。

    ★ 用**未经 ``_fit_ref_image`` 缩放**的原图来切：切完每格会各自过一次
    ``match`` 面积预算，这才是 ×3.1 的来源。要是先在池子里把整张压到 992×512
    再切，每格只剩 330×512 —— 那就等于白切。
    """
    out = {}
    for slot, image in sorted((raw_slots or {}).items()):
        turnaround = _character_turnaround_views(image)
        if len(turnaround) >= REF_VIEW_MIN_CELLS:
            out[slot] = turnaround
            continue
        boxes = _ref_view_boxes(image)
        if len(boxes) >= REF_VIEW_MIN_CELLS:
            out[slot] = [image[:, y0:y1, x0:x1, :] for (y0, y1, x0, x1) in boxes]
    return out


def _ref_role_notes(raw_slots, info, labels=None):
    """剧本声明的 ``<Picture N>`` 角色 ↔ 实际接进来的图，**对不上就说一句**。

    ★ 2026-12-04 实测（成片"模模糊糊 + 光线不稳定"排查的真正根因）：
      剧本白纸黑字写着

          <Picture 1> is the reference image for Subject 1.
          <Picture 3> is the reference image for the ancient bedroom scene.
          <Picture 4> is the reference image for Subject 3.

      而实际接线是「槽 3 = 白底人物四视图、槽 4 = 卧室场景」—— **3 和 4 接反了**。
      后果双向：剧本那句 "all light and colour follow <Picture 3>" 让模型去
      follow 一张**纯白背景棚拍人物图**的光（成片光线不稳、忽明忽暗的直接来源），
      同时唯一一张全分辨率的场景图被当成"路人甲的脸"，场景细节完全传不进去。

      而节点此前**一个字都不报**：``ref_images.reconcile`` 只对账"槽位接没接"，
      不对账"接的是不是剧本说的那张"；``ref_classify`` 的 ``mode:"auto"`` 是
      空实现（``slot_labels`` 只读 ``kind`` / ``name``，从不看 ``mode``）。

    判据只有一条，且**只在剧本明确声明了角色时才跑**：
    剧本说 N 是场景参考，而槽 N 的图是大片纯色背景（白底人物图）→ 报。
    顺带找出"看起来才像场景"的那个槽（几乎无纯色背景），把疑似互换点出来 ——
    说成"疑似"，因为我们看不见图里画的是什么，只看得见统计量。

    返回告警文案列表；剧本没声明角色 / 量不出来 / 没有矛盾，一律返回空列表，
    既有工作流的报告与日志逐字节不变。
    """
    roles = {}
    try:
        raw = (info or {}).get("ref_roles")
        if isinstance(raw, dict):
            roles = raw
    except AttributeError:
        return []
    if not roles or not raw_slots:
        return []

    measured = {}
    for slot, tensor in (raw_slots or {}).items():
        frac = _white_background_fraction(tensor)
        if frac is not None:
            measured[int(slot)] = frac
    if not measured:
        return []

    def _label(slot):
        if isinstance(labels, dict) and labels.get(slot):
            return str(labels[slot])
        try:
            return ref_images_mod.slot_label(slot)
        except Exception:                                # noqa: BLE001
            # 诊断代码绝不能拖垮渲染：测试替身 / 精简环境里可能没有 slot_label，
            # 退化成"图片 N"即可，告警内容不受影响。
            return "图片%s" % slot

    notes = []
    # 键必须能转成整数才能排序；pack_info 是用户可以手改的 JSON，一个脏键
    # 就能让 ``sorted(..., key=int)`` 抛 ValueError —— 诊断代码绝不能拖垮渲染，
    # 所以先整份过一遍，脏的直接剔掉。
    ordered = []
    for key, role in (roles or {}).items():
        try:
            ordered.append((int(key), role))
        except (TypeError, ValueError):
            continue
    for slot, role in sorted(ordered, key=lambda kv: kv[0]):
        if not isinstance(role, dict) or not role.get("scene"):
            continue
        frac = measured.get(slot)
        if frac is None or frac < _WHITE_BG_SCENE_LIMIT:
            continue
        # 找一个"几乎无纯色背景"的槽当疑似互换对象：只提示，不替用户改接线。
        swap = [s for s, f in sorted(measured.items())
                if s != slot and f < _WHITE_BG_SCENE_LIMIT / 4.0]
        tail = ""
        if swap:
            tail = (" 疑似与%s接反了：那张几乎整幅都是画面（纯色背景只占 %.0f%%），"
                    "才更像剧本说的场景参考。" % (
                        "、".join(_label(s) for s in swap),
                        100.0 * measured[swap[0]]))
        notes.append(
            "参考图角色对不上：剧本声明 <Picture %d> 是**场景参考**，但%s有 %.0f%% "
            "的像素是纯色背景（白底人物图 / 多视图定妆照的典型特征）—— 模型会把它"
            "当人物参考用，而剧本里所有跟光照/颜色挂钩的句子（all light and colour "
            "follow <Picture %d> 之类）都会指向一张棚拍白底图，这正是成片**光线不稳定、"
            "忽明忽暗**与场景细节传不进去的来源。请把真正的场景图接到%s。%s"
            % (slot, _label(slot), 100.0 * frac, slot, _label(slot), tail))
    return notes


# 「参考图分类」的 ``kind`` 是作者手填或前端 ``autoKind`` 写的自由文本。词表跟
# 前端 ``KIND_WORDS`` 同语义但不是同一个集合（v15 实测的工作流里写的是「人物」，
# 前端现在产出的规范值是「角色」），所以只做归类、不比对全等；认不出来的当没填。
_REF_KIND_PERSON = ("角色", "人物", "主角", "主人公", "演员", "肖像",
                    "character", "person", "portrait", "subject", "cast", "actor")
_REF_KIND_SCENE = ("场景", "背景", "环境", "布景", "空镜",
                   "scene", "background", "environment", "location", "interior",
                   "exterior")
_REF_KIND_PROP = ("道具", "物品", "物件", "产品",
                  "prop", "object", "item", "product")


def _ref_kind_class(kind_text):
    """``kind`` 文本 → ``"person" / "scene" / "prop" / ""``（认不出→空，不猜）。

    英文按**词边界**匹配，否则 ``"man"`` 命中 ``"human"``、``"set"`` 命中
    ``"settings"``；中文没有词边界，短标签直接走子串。跟前端 ``compileMatcher``
    是同一个坑，所以用同一套语义。
    """
    import re
    text = str(kind_text or "").strip().lower()
    if not text:
        return ""
    for cls, words in (("person", _REF_KIND_PERSON),
                       ("scene", _REF_KIND_SCENE),
                       ("prop", _REF_KIND_PROP)):
        for word in words:
            if word.isascii():
                if re.search(r"(^|[^a-z0-9])%s(s|es)?($|[^a-z0-9])" % word, text):
                    return cls
            elif word in text:
                return cls
    return ""


def _ref_classify_role_notes(ref_classify, info, raw_slots=None, labels=None):
    """作者的两份输入互相对账：「参考图分类」的 ``kind`` vs 剧本的 ``<Picture N>``。

    ★ 为什么 :func:`_ref_role_notes` 挡不住这一类（2026-12-24，v15 正在渲的图）：
      那个函数只遍历 ``role.get("scene")`` 为真的槽，判据是**那一槽接进来的图**
      是不是白底 —— 也就是只查「剧本说是场景，图却是白底人物照」这一个方向，
      而且只在图真的对不上时才报。v15 的实际状态是剧本写 ``<Picture 3>`` = Subject 3
      人物、``<Picture 4>`` = 卧室场景，而「参考图分类」填的是 slot3=「场景·古卧室」、
      slot4=「人物·Subject 3」—— 两份输入正好互换，但槽 4 的图量出来纯色背景占比
      极低（它确实是场景图），旧判据在它自己那一侧找不到矛盾，另一侧（作者手填的
      kind）压根没进比较，于是**一条都不报**。

      这条补的就是「剧本与分类表互相矛盾」—— 它跟接没接对图无关，图接对了也照样
      该报，因为矛盾本身说明其中一份是旧的。

    ★ 说清楚后果的边界（别夸大）：``ref_classify`` 的 ``kind`` / ``name`` 只拼进显示
      标签（``ref_images.slot_labels`` 里 ``"·".join((kind, name))``），**不进提示词**，
      模型看到的仍然只有剧本。所以这条是元数据自相矛盾、会让作者在面板与报告里
      看到标错的角色，不是「成片会变糊」那一类。文案只报三份实测值，判谁的锅留给作者。

    只在**两边都明确声明、且归一化之后确实互斥**（人物 ↔ 场景）时才报；任一边空着、
    词不认识、剧本没声明这一槽，一律返回空列表 —— 既有工作流的报告与日志逐字节不变。
    道具 ↔ 人物**不报**：一张「服装/道具」参考被剧本认领给某个 Subject 是正常写法。
    """
    roles = {}
    try:
        raw = (info or {}).get("ref_roles")
        if isinstance(raw, dict):
            roles = raw
    except AttributeError:
        return []
    if not roles:
        return []

    try:
        import json
        rows = json.loads(str(ref_classify or "").strip() or "null")
    except (TypeError, ValueError):
        return []
    if not isinstance(rows, list):
        return []

    kinds = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            slot = int(row.get("slot"))
        except (TypeError, ValueError):
            continue
        cls = _ref_kind_class(row.get("kind"))
        text = str(row.get("kind") or "").strip()
        if cls and text:
            kinds[slot] = (cls, text)
    if not kinds:
        return []

    measured = {}
    for slot, tensor in (raw_slots or {}).items():
        frac = _white_background_fraction(tensor)
        if frac is not None:
            measured[int(slot)] = frac

    def _label(slot):
        if isinstance(labels, dict) and labels.get(slot):
            return str(labels[slot])
        try:
            return ref_images_mod.slot_label(slot)
        except Exception:                                # noqa: BLE001
            return "图片%s" % slot

    def _role_of(slot):
        role = roles.get(str(slot), roles.get(slot))
        if not isinstance(role, dict):
            return ""
        if role.get("scene"):
            return "scene"
        return "person" if role.get("subject") else ""

    script_scene = sorted(s for s in kinds if _role_of(s) == "scene")
    classify_scene = sorted(s for s, (c, _) in kinds.items() if c == "scene")

    notes = []
    for slot in sorted(kinds):
        cls, kind_text = kinds[slot]
        declared = _role_of(slot)
        if declared not in ("person", "scene") or cls not in ("person", "scene"):
            continue
        if declared == cls:
            continue
        side = {"person": "人物", "scene": "场景"}[declared]
        filled = {"person": "人物", "scene": "场景"}[cls]
        # 实测统计量只作旁证：白底占比高确实是定妆照/多视图板的特征，量不出来或落在
        # 中间带就不写这一段，绝不拿"看不见"当证据，也不替作者判定哪一份是旧的。
        frac = measured.get(slot)
        proof = ""
        if frac is not None:
            if frac >= _WHITE_BG_SCENE_LIMIT:
                looks = "白底人物图/多视图定妆照的特征"
                agrees = "「参考图分类」" if cls == "person" else "剧本"
            elif frac < _WHITE_BG_SCENE_LIMIT / 4.0:
                looks = "几乎整幅都是画面，更像场景图"
                agrees = "剧本" if declared == "scene" else "「参考图分类」"
            else:
                agrees = ""
            if agrees:
                proof = " 实测%s的纯色背景占 %.0f%% —— %s，与%s那侧一致。" % (
                    _label(slot), 100.0 * frac, looks, agrees)
        swap = ""
        if len(script_scene) == 1 and len(classify_scene) == 1 and script_scene != classify_scene:
            swap = (" 「参考图分类」把**场景**标在%s，剧本的**场景**声明在%s ——"
                    " 这两行看着像整组填反了。" % (
                        _label(classify_scene[0]), _label(script_scene[0])))
        notes.append(
            "参考图自相矛盾：剧本声明 <Picture %d> 是**%s**参考，「参考图分类」却把%s"
            "填成「%s」。两份输入不可能同时成立，说明其中一份是旧的：剧本会原样进"
            "提示词（模型只认这一份），分类表只决定面板与报告上的标注（不进提示词）。"
            "请核对后改成一致 —— 接线错了就换 LoadImage 的槽位，标注错了就改「参考图分类」。%s%s"
            % (slot, side, _label(slot), filled, proof, swap))
    return notes


def _colour_authority_notes(plans, labels, info, raw_slots=None, settings=None):
    """剧本把整镜的「光 / 色」交给了某张参考图 → 每镜报一条（**只报，不改**）。

    判据与文案都在 :func:`prompt_pack.colour_authority_notes`；这里只负责把导演
    手里才有的两样东西喂进去：画布尺寸与每张参考图的**原始**尺寸（核对「首帧
    标注」与画布比例对不对得上）。尺寸取自 ``raw_slots`` 而不是 ``ref_pool`` ——
    后者已经被 ``_fit_ref_image`` 缩放过，比例不再可信。

    只读：不动提示词、不动分镜、不参与任何缓存键。诊断代码绝不能拖垮渲染，
    所以量不出尺寸就只是少报那一条，绝不抛。
    """
    if not isinstance(info, dict):
        return []
    roles = info.get("ref_roles")
    if not isinstance(roles, dict) or not roles:
        return []

    sizes = {}
    for slot, tensor in (raw_slots or {}).items():
        try:
            shape = tuple(int(x) for x in tuple(tensor.shape))
            if len(shape) == 4:
                sizes[int(slot)] = (shape[2], shape[1])     # [B,H,W,C] → (宽, 高)
            elif len(shape) == 3:
                sizes[int(slot)] = (shape[1], shape[0])     # [H,W,C]
        except Exception:                                    # noqa: BLE001
            continue

    canvas = None
    try:
        cw = int((settings or {}).get("width") or 0)
        ch = int((settings or {}).get("height") or 0)
        if cw > 0 and ch > 0:
            canvas = (cw, ch)
    except (TypeError, ValueError):
        canvas = None

    notes = []
    for index, item in enumerate(plans or []):
        text = (item or {}).get("prompt") or ""
        if not text.strip():
            continue
        label = (labels[index] if labels and index < len(labels)
                 else "第 %d 镜" % (index + 1))
        try:
            found = prompt_pack_mod.colour_authority_notes(
                text, roles, canvas=canvas, picture_sizes=sizes)
        except Exception as exc:                             # noqa: BLE001
            log("光/色对账跳过 %s：%s", label, exc)
            continue
        notes.extend("分镜 %s：%s" % (label, note) for note in found)
    return notes


def _shot_ref_images(shot, pool, warnings=None):
    """Pick this shot's reference images out of the connected **slot map**.

    ``shot["ref_images"]`` accepts 1-based slot numbers (they line up with the
    ``<Picture N>`` tags in the prompt) or plain image paths. Omitting the key
    keeps the global set; an explicit ``[]`` means "this shot uses none".

    **「一个都没接」不再中断整条流水线**：PACK 解析出来的分镜几乎都会带
    ``<Picture N>``（那是提示词里的角色/场景定义），而「参考图覆盖」槽位默认
    是空的（预置的 LoadImage 全部 mute）。这时候直接报错等于打开工作流点一下
    运行就崩，所以改成记一条警告、该镜按无参考图渲染；接了图但编号越界才是
    真的配置错误，那种仍然报错。
    """
    # ---- 稀疏槽位字典（新版，见 ref_images.collect_slots）----------------
    # 键就是 <Picture N> 的 N：槽 5 没接图就是没图，绝不会拿槽 7 的图来顶。
    # 旧版传的是压实后的 list、用 pool[index-1] 取图，槽位跳空就整体错位。
    if isinstance(pool, dict):
        return ref_images_mod.resolve_shot_refs(
            shot, pool, warnings=warnings,
            loader=lambda path: _load_script_image(path, "分镜参考图"))
    # ---- 旧的 list 路径：保留给任何还按老约定调用的地方 ------------------
    if not isinstance(shot, dict) or "ref_images" not in shot:
        return pool
    raw = shot.get("ref_images")
    if raw is None:
        return pool
    if isinstance(raw, (str, int, float)) and not isinstance(raw, bool):
        raw = [raw]
    if not isinstance(raw, list):
        return pool
    missing = []
    picks = []
    for item in raw:
        if item is None or isinstance(item, bool):
            continue
        if isinstance(item, (int, float)):
            index = int(item)
            if not pool:
                missing.append(index)
                continue
            if index < 1 or index > len(pool):
                raise ValueError(
                    "分镜 %s 的 ref_images 越界：要第 %d 张，实际只接了 %d 张。"
                    % (shot.get("id") or "?", index, len(pool)))
            picks.append(pool[index - 1])
            continue
        path = str(item).strip()
        if not path:
            continue
        tensor = _load_script_image(path, "分镜参考图")
        if tensor is not None:
            picks.append(tensor)
    if missing and warnings is not None:
        warnings.append(
            "分镜 %s 声明了参考图 %s，但「参考图覆盖」一个都没接 → 本镜按无参考图"
            "渲染（在 ⑫ 组选图并 Ctrl+M 取消 mute 后生效）"
            % (shot.get("id") or "?",
               "、".join("第 %d 张" % n for n in missing)))
    return picks


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------
def _display_width(text):
    """Terminal columns taken by ``text``: CJK / full-width glyphs count 2."""
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(text))


def _cell(value, width, align="right"):
    """Pad ``value`` to ``width`` display columns."""
    text = str(value)
    pad = max(0, width - _display_width(text))
    return " " * pad + text if align == "right" else text + " " * pad


# (#, 新增s, 请求帧, 对齐帧, 回放帧, 累计s, 耗时s, 模式, 参考, 状态)
_REPORT_COLS = ((4, "left"), (8, "right"), (8, "right"), (8, "right"),
                (8, "right"), (9, "right"), (9, "right"), (6, "right"),
                (6, "right"), (10, "left"))
_REPORT_HEAD = ("#", "新增s", "请求帧", "对齐帧", "回放帧", "累计s", "耗时s",
                "模式", "参考", "状态")


def _report_line(values):
    return "  " + "  ".join(_cell(v, w, a)
                            for (w, a), v in zip(_REPORT_COLS, values))


def _report_rule():
    return "  " + "-" * (sum(w for w, _ in _REPORT_COLS)
                         + 2 * (len(_REPORT_COLS) - 1))


# (槽位, 原始尺寸, 我们交付, 核心进模型, 处理)
# ★ 2026-12-04：多印一列"进模型"。以前报告只写到我们自己那一步（``_fit_ref_image``
#   的产物），可核心 ``MiniMaxH3ReferenceToVideo`` 拿到图还会按 ref_image_size
#   **再缩一次**：match 压到生成面积、max 压到 2048 短边。实测 2048×1088 的横向
#   四视图在 480×864 画布 + match 下，本包交付 864×448、核心未再缩（864×448），
#   但四视图的**每一格**只剩约 216×448 —— 缩水发生在**本包**那道长边封顶上，
#   报告以前只写"已缩放 864×448"，谁都看不出每格还剩多少，于是"进模型"列 +
#   ``_ref_budget_notes`` 的分格估算一起补上（后者才是这个案例真正说话的入口）。
#   两列不同只在核心又缩了一次时出现（方形/超大参考图、max 口径下短边 >2048）。
_REF_COLS = ((12, "left"), (13, "right"), (13, "right"), (13, "right"), (10, "left"))


def _ref_line(label, orig, new, state, eff=None):
    cells = [(_cell(label, _REF_COLS[0][0], "left"),
              _cell(orig, _REF_COLS[1][0], "right"), "→",
              _cell(new, _REF_COLS[2][0], "right"))]
    if eff and eff != new:
        cells.append(("→", _cell(eff, _REF_COLS[3][0], "right")))
        cells.append((_cell(state, _REF_COLS[4][0], "left"),))
    else:
        cells.append((_cell(state, _REF_COLS[3][0], "left"),))
    return "  " + "  ".join(part for group in cells for part in group)


def _format_report(rows, header, warnings, ref_rows=None):
    """Render the run report: a header block, the per-shot table, and notes."""
    out = list(header)
    out.append("")
    out.append(_report_line(_REPORT_HEAD))
    out.append(_report_rule())
    for r in rows:
        out.append(_report_line((
            r["no"], "%.2f" % r["new_seconds"], r["requested_frames"], r["frames"],
            r["handoff_frames"], "%.2f" % r["cumulative"], "%.1f" % r["elapsed"],
            r.get("task", "t2v"), r.get("refs", 0), r["status"])))
    if rows:
        out.append(_report_rule())
        total_new = sum(r["new_seconds"] for r in rows)
        total_frames = sum(r["frames"] for r in rows)
        reused = sum(1 for r in rows if "缓存" in str(r["status"]))
        # 「成片」标成**规划**：这行只是各段 new_seconds 求和，和「新增」是同一个数。
        # 真实写了多少帧在报告头部的「成片实测」那行（见 _joined_length_block）。
        tail = "  合计 %d 段 · 新增 %.2fs · 生成 %d 帧 · 成片（规划）%.2fs" % (
            len(rows), total_new, total_frames, total_new)
        if reused:
            tail += " · 其中 %d 段走缓存" % reused
        out.append(tail)
    if ref_rows:
        out.append("")
        # 「交付」= 我们交给 conditioning 的尺寸；「进模型」= 核心按 ref_image_size
        # 再缩一次之后的真实尺寸。两列不一样时，参考约束就在这一缩上丢了。
        out.append("参考图（原始 → 交付 → 进模型）："
            if any(r.get("eff") and r.get("eff") != r["new"] for r in ref_rows)
            else "参考图：")
        for item in ref_rows:
            out.append(_ref_line(item["label"], item["orig"], item["new"],
                                 "已缩放" if item["changed"] else "原样",
                                 item.get("eff")))
    if warnings:
        out.append("")
        out.append("注意：")
        for w in warnings[:20]:
            out.append("  · " + w)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 接缝诊断（2026-12-01）
#
# ``video_io.resolve_join_points`` 一直在算每道接缝的实测差异，也一直在日志里
# 写一行「段N 接缝差异 x（段内中位数 y）」，但**判定被刻意留空**（那里写着
# 「段内本来就有硬切，拿段内中位数当基线必然误报」）。于是这些数字只有翻日志
# 才看得到，成片里哪一道接缝真的跳了，没有任何一处回答得了 —— 而「哪一道接缝
# 跳了」正是这个包存在的理由。
#
# 这里把它做成报告里的一张表，判定用**比值**而不是绝对值：接缝差异相对
# 它自己那一段的帧间中位数。静态镜头里中位数接近 0，比值会虚高，所以再加一道
# 绝对下限（SEAM_FLAG_DIFF）。两条同时满足才标红 —— 宁可漏报，不可让用户
# 对着一张「全部正常」的表去猜。
# ---------------------------------------------------------------------------
SEAM_FLAG_RATIO = 3.0
SEAM_FLAG_DIFF = 0.02


def _seam_verdict(note):
    """``(ratio, flagged)`` —— 接缝差异 / 段内中位数，以及是否值得报红。"""
    try:
        diff = float(note.get("seam_diff") or 0.0)
        base = float(note.get("inner_median") or 0.0)
    except (TypeError, ValueError):
        return 0.0, False
    ratio = diff / base if base > 1e-6 else 0.0
    return ratio, bool(ratio >= SEAM_FLAG_RATIO and diff >= SEAM_FLAG_DIFF)


def _seam_probe_block(seams, shots=None):
    """接缝连续性探针 → 报告里的几行。

    ★ 与 ``_seam_block`` 的分工：
      - ``_seam_block`` 读的是**拼接时**测到的接缝像素差（灰度缩略图），
        回答"跳了多少"。
      - 这里读的是**连续性探针**的判定（``marquee_director/continuity.py``），
        回答"这是不是事故"。

      为什么需要第二个：像素差大**不等于**出了事。刻意的硬切跳变大是对的，
      不受控的跳跃跳变大是事故 —— 两者在像素指标下长得一样。前者要重渲，
      后者不用，判错了就是白渲一遍。

    ★ 判定要靠**规划**告知硬切与否：调用方把每段的回放帧数传进来
      （``shots`` 里每段有 ``handoff``）。规划说有回放而画面里找不到复现 →
      ``no_anchor``：锚定没生效，接缝必然硬跳，整条链却"看起来渲完了"。

    没有实测数据时返回空（不出空表）。
    """
    rows = [s for s in (seams or []) if isinstance(s, dict)]
    if not rows:
        return []
    lines = ["", "── 接缝连续性 ────────────────────────────────────",
             "  接缝   判定        复现/预期   说明"]
    flagged = []
    unknown = []
    for seam in rows:
        seg = int(seam.get("segment") or 0)
        expected = seam.get("expected_replay")
        if expected is None and isinstance(shots, dict):
            expected = shots.get(seg)
        verdict = seam.get("verdict")
        if not verdict:
            continue
        if verdict in ("jump", "no_anchor"):
            flagged.append((seg, verdict))
        if verdict == "unknown":
            unknown.append(seg)
        lines.append("  →段%-3d %-11s %-11s %s"
                     % (seg, verdict,
                        "%s/%s" % (seam.get("replay_frames", "-"),
                                   "-" if expected is None else expected),
                        seam.get("reason", "")))
    if unknown:
        lines.append("  注意   第 %s 道的接缝连续性**没有实测值**（探针取不到画面）—— "
                     "这一栏不等于通过，是压根没测；表里那几行的像素差仍然可信。"
                     % "、".join(str(n) for n in unknown))
    if flagged:
        lines.append("  注意   %s —— 这几道接缝需要处理："
                     % "、".join("段%d(%s)" % (s, v) for s, v in flagged))
        lines.append("         no_anchor = 规划里的回放锚定没出现在画面上，"
                     "接缝必然硬跳（查 AddGuide / 尾锚）；")
        lines.append("         jump      = 不受控跳跃，建议换种子重渲这一段。")
    return lines


def _joined_length_block(planned_frames, join_report, fps=FPS):
    """成片**实测**帧数 vs 规划帧数，一行；对不上就带 ⚠ 和差值。

    ★ 2026-12-05（第 7 轮）：报告里那句「成片 %.2fs」一直是**规划值的回声** ——
      ``total_new`` 是各段 new_seconds 求和，同一个数在「新增」和「成片」两栏各印
      一遍。拼接实际写了多少帧，``video_io.join`` 早就算好放进 ``report["frames"]``
      了，可调用方 ``joined_path, _frames = video_io.join(...)`` 把它丢在一边。
      于是"成片比 Σgen 短了 1 秒"这类事故（少拼一段、硬切接缝没裁、编码掉帧）
      在这份报告里**结构上不可能被发现** —— 报告只会把规划的数再念一遍。
    """
    got = (join_report or {}).get("frames")
    try:
        got = int(got)
        planned = int(planned_frames)
    except (TypeError, ValueError):
        return []
    if got <= 0 or planned <= 0:
        return []
    delta = got - planned
    line = "  成片实测 %d 帧（%.2fs）· 规划 %d 帧（%.2fs）" % (
        got, got / float(fps), planned, planned / float(fps))
    if delta:
        line += (" —— ⚠ 差 %+d 帧（%+.3fs）：拼接真正写出来的画面与分镜表对不上，"
                 "按段数/硬切/裁窗去查，别信上面那行规划秒数" % (delta,
                                                                 delta / float(fps)))
        return ["", line]
    return [line + " —— 与规划一致"]


def _seam_block(notes):
    """接缝诊断 → 报告里的几行。没有实测数据时返回空（不出空表）。"""
    rows = [n for n in (notes or []) if isinstance(n, dict)
            and n.get("seam_diff") is not None]
    if not rows:
        return []
    lines = ["", "── 接缝诊断 ──────────────────────────────────────",
             "  段   回放帧   接缝差异   段内中位数    倍数   判定"]
    flagged = []
    for note in rows:
        ratio, bad = _seam_verdict(note)
        if bad:
            flagged.append(int(note.get("segment") or 0))
        lines.append("  %2d   %5s    %8.4f   %9.4f   %5s   %s"
                     % (int(note.get("segment") or 0),
                        note.get("skip_frames", "-"),
                        float(note.get("seam_diff") or 0.0),
                        float(note.get("inner_median") or 0.0),
                        "%.1fx" % ratio if ratio else "-",
                        "⚠ 跳帧" if bad else "ok"))
    if flagged:
        lines.append("  注意   第 %s 段的接缝差异远超该段自身的帧间变化 —— 通常是"
                     "剧本里的回放时长没落在 17k+5 网格上（1.6s 实际是 39 帧 = "
                     "1.625s）。改剧本是治本，裁切点上动手只会把问题挪个位置。"
                     % "、".join(str(n) for n in flagged))
    return lines


def _audio_block(report):
    """成片音轨体检 → 报告里的几行。量不到就返回空（不出空表）。

    ★ 只列**测到的数**，不写结论：接缝两侧的内容本来就几乎不相关（实测互相关
      −0.16 ~ +0.01），所以一个电平台阶是母带造成的还是下一镜本身更小声，
      这份数据分不出来。
    """
    if not isinstance(report, dict) or not report:
        return []
    lines = ["", "── 成片音轨 ──────────────────────────────────────"]
    lufs = report.get("lufs")
    lines.append("  整片    %s LUFS    真峰 %s dBTP    削顶 %s 样本"
                 % ("%.1f" % lufs if lufs == lufs else "?",
                    "%+.1f" % report["true_peak_dbtp"]
                    if report.get("true_peak_dbtp") == report.get("true_peak_dbtp")
                    else "?",
                    report.get("clipped_samples") or 0))
    delta = report.get("av_delta_ms")
    if delta is not None:
        lines.append("  音画    音轨比画面长 %+.0f ms" % float(delta))
    seams = [s for s in (report.get("seams") or []) if isinstance(s, dict)]
    if seams:
        lines.append("  接缝    位置        电平台阶    零区宽度    样本跳变/全片 p99.9")
        for seam in seams:
            step = seam.get("level_step_db")
            ratio = seam.get("jump_ratio")
            lines.append("          %8.3fs    %9s    %9s    %13s"
                         % (float(seam.get("at_s") or 0.0),
                            ("%+.1f dB" % step) if step is not None else "-",
                            ("%.1f ms" % seam["zero_gap_ms"])
                            if seam.get("zero_gap_ms") is not None else "-",
                            ("%.1fx" % ratio) if ratio is not None else "-"))
    return lines
def _pil_to_tensor(img):
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def _font(size, bold=False):
    for name in ("arial.ttf", "arialbd.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _blank(text):
    img = Image.new("RGB", (480, 240), color=(25, 25, 30))
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), text, fill=(180, 180, 180), font=_font(14))
    return _pil_to_tensor(img)


def _placeholder_timeline():
    return _blank("尚无任何分镜。")


def _timeline_image(session_dir, records, thumb_width=160, gap=10,
                    show_status=True, show_duration=True):
    """Build the same strip the old H3SegmentTimeline node produced, inline."""
    existing = [r for r in records
                if isinstance(r, dict) and r.get("file")
                and os.path.exists(os.path.join(session_dir, r["file"]))]
    if not existing:
        return _blank("暂无完成片段")

    thumbs = []
    labels = []
    for r in existing:
        try:
            frame = video_io.last_frame(os.path.join(session_dir, r["file"]))
        except Exception:
            frame = None
        if frame is None:
            continue
        arr = (frame.cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if arr.ndim == 4:
            arr = arr[0]
        pil = Image.fromarray(arr)
        w, h = pil.size
        if w == 0 or h == 0:
            continue
        new_h = max(1, int(thumb_width * h / w))
        thumbs.append(pil.resize((thumb_width, new_h), Image.Resampling.LANCZOS))
        labels.append("%d  %4.2fs" % (r["index"] + 1, r.get("seconds", 0)))

    if not thumbs:
        return _blank("暂无完成片段")

    total_width = sum(t.width for t in thumbs) + gap * (len(thumbs) - 1)
    max_height = max(t.height for t in thumbs)
    status_h = 30 if show_status else 0
    dur_h = 22 if show_duration else 0
    canvas = Image.new("RGB", (total_width, max_height + status_h + dur_h),
                       color=(25, 25, 30))
    draw = ImageDraw.Draw(canvas)

    if show_status:
        canvas.paste(Image.new("RGB", (total_width, status_h), color=(35, 45, 60)),
                     (0, 0))
        done = len(existing)
        draw.text((10, 8),
                  "已完成 %d 段 · 待渲染 %d 段" % (done, max(0, len(records) - done)),
                  fill=(140, 220, 160), font=_font(12))

    x = 0
    for thumb, label in zip(thumbs, labels):
        canvas.paste(thumb, (x, status_h + dur_h))
        if show_duration:
            draw.text((x + 8, max_height + status_h + 4), label,
                      fill=(220, 220, 220), font=_font(12))
        x += thumb.width + gap

    return _pil_to_tensor(canvas)


def _tail_skip_frames(chain_dir, prev_index):
    """兜底：上一段记录没写 handoff 时，用它的尾巴片段长度当回放帧数。

    磁盘补齐的记录（session.Session.reconcile）probe 失败就会是 0。不知道
    回放多长，拼接就不会跳过，每个接口都会多出一段重复的开头 —— 成片看得
    出来是一顿一顿的，宁可多探一次。
    """
    tail = os.path.join(chain_dir, "seg_%02d.tail.mp4" % (prev_index + 1))
    if not os.path.exists(tail):
        return 0
    try:
        return int(video_io.frame_count(tail))
    except Exception:                                            # pragma: no cover
        return 0


def _join_tail_probe(chain):
    """``core.join_plan`` 要的 ``位置 -> 尾巴帧数`` 探针。

    尾巴文件按**记录里的 manifest index** 命名（``seg_%02d`` 是 1 基），所以这里
    要绕一层 ``record["index"]`` —— 别让"数字"在不同层里指不同的东西。
    """
    records = chain["segments"]
    return lambda index: _tail_skip_frames(
        chain["dir"], int(records[index].get("index", index)))


def _join_parts(chain):
    """Mirror H3ChainToVideoNode's part list (skip replays past the first).

    ★ 口径本体在 :mod:`marquee_director.core.join_plan`：拼接、成片帧数播报、
      ``tools/check_seam_continuity.py`` 读同一份。以前体检工具自己抄了一遍，
      把"规划里几帧回放"查错了一位，真实跳变被判成「规划如此硬切，不必处理」。
      硬切段不裁自己开头、裁的是**上一段**交出的 handoff，理由都写在那里。
    """
    return join_plan.join_parts(chain["segments"], chain["dir"],
                                tail_frames=_join_tail_probe(chain))


# ---------------------------------------------------------------------------
# Source video → shots  (the 智能分镜 branch, folded in)
# ---------------------------------------------------------------------------
def _video_source_path(video):
    """Best-effort filesystem path for an ``io.Video`` input."""
    if video is None:
        return ""
    for attr in ("get_stream_source", "get_path", "get_abspath"):
        fn = getattr(video, attr, None)
        if not callable(fn):
            continue
        try:
            value = fn()
        except Exception:
            continue
        if isinstance(value, str) and value and os.path.exists(value):
            return value
    for attr in ("path", "_path", "filename"):
        value = getattr(video, attr, None)
        if isinstance(value, str) and value and os.path.exists(value):
            return value
    return ""


def _probe_video(path):
    """fps / frame count / seconds / width / height of a video file."""
    import av

    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            raise ValueError("文件里没有视频流：%s" % path)
        try:
            rate = stream.average_rate
            fps = float(rate.numerator) / float(rate.denominator) if rate else 24.0
        except Exception:
            fps = 24.0
        if not fps or fps <= 0:
            fps = 24.0
        frames = int(stream.frames or 0)
        if not frames:
            frames = sum(1 for _ in container.decode(stream))
        width = int(getattr(stream.codec_context, "width", 0) or 0)
        height = int(getattr(stream.codec_context, "height", 0) or 0)
    return {"fps": fps, "frames": frames, "seconds": frames / fps,
            "width": width, "height": height}


def _scenedetect_install_hint():
    import sys
    return '"%s" -m pip install "scenedetect>=0.6.4,<0.8"' % (sys.executable or "python")


def _detect_cut_frames(path, sensitivity, min_gap_frames):
    """Interior cut frame indices, or None when PySceneDetect is unavailable."""
    try:
        from scenedetect import AdaptiveDetector, detect
    except ImportError:
        return None
    threshold = {"low": 4.5, "medium": 3.0, "high": 2.0}.get(
        str(sensitivity or "medium").strip().lower(), 3.0)
    detector = AdaptiveDetector(adaptive_threshold=threshold,
                                min_scene_len=max(1, int(min_gap_frames)))
    scenes = detect(path, detector, show_progress=False, start_in_scene=True)
    if not scenes:
        return []
    cuts = [int(start.get_frames()) for start, _ in scenes[1:]]
    return sorted({c for c in cuts if c > 0})


def _shot_bounds(cuts, total_frames, min_gap, max_len):
    """Cut list → final shot boundaries (0 … total_frames inclusive).

    Two passes, mirroring MiniMaxH3_Director's ``_merge_close_cuts``:
    the first drops cuts that are closer than ``min_gap`` to the previous
    kept cut, the second guarantees every span is at least
    ``MIN_SEG_FRAMES`` long. Over-long spans are then subdivided so no shot
    exceeds H3's ~15s generation window.
    """
    total = max(0, int(total_frames))
    if total <= 0:
        return [0, 0]
    # NOTE: no early return for "no cuts" — the subdivision pass below still
    # has to run, otherwise a single long source clip (no detected cuts) would
    # come back as one shot longer than H3's generation window.
    ordered = sorted({0, total} | {int(c) for c in (cuts or ()) if 0 < int(c) < total})
    gap = max(MIN_SEG_FRAMES, int(min_gap))
    kept = [ordered[0]]
    for cut in ordered[1:-1]:
        if cut - kept[-1] < gap:
            continue
        kept.append(cut)
    if ordered[-1] - kept[-1] < gap and len(kept) > 1:
        kept.pop()
    kept.append(ordered[-1])

    final = [kept[0]]
    for cut in kept[1:-1]:
        if cut - final[-1] < MIN_SEG_FRAMES:
            continue
        final.append(cut)
    if kept[-1] - final[-1] < MIN_SEG_FRAMES and len(final) > 1:
        final.pop()
    final.append(kept[-1])

    out = [final[0]]
    for cut in final[1:]:
        span = cut - out[-1]
        while span > max_len * 1.5:
            out.append(out[-1] + max_len)
            span = cut - out[-1]
        out.append(cut)
    return out


def _split_source_video(video, video_path, session_name, sensitivity,
                        min_shot_seconds, max_shot_seconds, fallback_prompt,
                        global_prompt, prompt_lines):
    """Detect shots in a source video and build the ``shots_info`` asset."""
    path = _video_source_path(video) or str(video_path or "").strip()
    if not path:
        raise ValueError("没有源视频：请把视频接到 video，或在 video_path 填绝对路径。")
    if not os.path.isfile(path):
        raise FileNotFoundError("源视频不存在：%s" % path)

    info = _probe_video(path)
    fps = info["fps"]
    total_frames = int(info["frames"] or 0)
    if total_frames <= 0:
        raise ValueError("读不到视频帧数：%s" % path)

    min_gap = max(MIN_SEG_FRAMES, int(round(float(min_shot_seconds) * fps)))
    max_len = max(min_gap + 1, int(round(float(max_shot_seconds) * fps)))

    warnings = []
    # ★ 2026-12-12（段数守恒）：**源视频**模式的切点本来就是节点自己定的，所以这里的
    #   「最长镜头」必须让位给单次生成上限 —— 该模式没有作者段界要保护，切小一点不算
    #   改分镜。脚本模式相反：段界是剧本写的，节点一格不许挪，装不下就由
    #   :func:`_oversize_guard` 停下报错，绝不自己加刀。
    cap = storyboard_mod.gen_limit()
    if cap and cap < float(max_shot_seconds):
        max_len = max(min_gap + 1, int(round(cap * fps)))
        warnings.append(
            "「最长镜头」%.3f 秒高于单次生成上限 %.3f 秒（MARQUEE_MAX_GEN_SECONDS），"
            "源视频切分已按上限收，最长镜头取 %.3f 秒。"
            % (float(max_shot_seconds), cap, cap))
    cuts = _detect_cut_frames(path, sensitivity, min_gap)
    if cuts is None:
        method = "均分（未安装 PySceneDetect）"
        warnings.append("未安装 PySceneDetect，已按时长均分。装了会更准：%s"
                        % _scenedetect_install_hint())
        step = max(min_gap, min(max_len, total_frames))
        bounds = _shot_bounds(list(range(0, total_frames, step)),
                              total_frames, min_gap, max_len)
    else:
        method = "PySceneDetect AdaptiveDetector（%s）" % sensitivity
        bounds = _shot_bounds(cuts, total_frames, min_gap, max_len)
        if len(bounds) - 1 != len(cuts) + 1:
            warnings.append("检测到 %d 个原始切点，合并/限制后确定为 %d 个镜头。"
                            % (len(cuts) + 1, len(bounds) - 1))

    lines = [ln.strip() for ln in str(prompt_lines or "").splitlines()]
    lines = [ln for ln in lines if ln]
    fallback = str(fallback_prompt or "").strip() or "保持画面内容与镜头运动连贯"

    shots_info = []
    for i in range(len(bounds) - 1):
        start_f, end_f = int(bounds[i]), int(bounds[i + 1])
        duration = (end_f - start_f) / fps
        if duration <= 0:
            continue
        prompt = lines[i] if i < len(lines) else ""
        if not prompt:
            prompt = fallback
        shots_info.append({
            "id": i + 1,
            "shot": prompt,
            "duration": round(duration, 3),
            "start": round(start_f / fps, 3),
            "end": round(end_f / fps, 3),
            "appear": {},
            "image_paths": [],
        })

    if not shots_info:
        raise ValueError("没有切出任何分镜。试着调低 min_shot_seconds。")

    asset = {
        # ★ 名字一律留空而不是私藏兜底名：兜底属于 session.resolve_session_dir
        #   （全包只有那一个 UNNAMED 常量）。这里以前写死 "my_chain"，存档节点那边
        #   是 "h3_pack"，同一份分镜分居两个目录，面板查不到自己刚存的档。
        "session_name": str(session_name or "").strip(),
        # 源视频模式下，**文件名就是剧本名**：产出直接落到
        # h3_continuous/<源视频名>/<版本名>/，磁盘上看得见是哪个片子的哪一版。
        "script_name": os.path.splitext(os.path.basename(path))[0].strip(),
        "duration": round(total_frames / fps, 3),
        "shots_info": shots_info,
        "global": {"global_prompt": str(global_prompt or "").strip()},
        "source_video": path,
        "split": {"method": method, "fps": fps, "total_frames": total_frames},
    }
    if info["width"] >= 32 and info["height"] >= 32:
        asset["width"] = int(info["width"])
        asset["height"] = int(info["height"])

    meta = {"path": path, "fps": fps, "total_frames": total_frames,
            "method": method, "bounds": bounds, "warnings": warnings,
            "width": info["width"], "height": info["height"]}
    return asset, meta


# ---------------------------------------------------------------------------
# Per-segment MP4 export (borrowed from MiniMaxH3_Director segment_mp4_export)
# ---------------------------------------------------------------------------
def _export_segments(chain, label=""):
    """Copy each rendered segment into ``output/h3_seg_export/<timestamp>/``.

    Never raises: an export failure must not lose a finished render.
    """
    import shutil
    from datetime import datetime
    from pathlib import Path

    try:
        from . import session as _sess

        # ★ 走 session.output_root()，而且**故意落在 h3_continuous 之外**：
        #   这里是「交付物」导出（逐段 mp4），而清理扫描只管总根里的中间产出。
        #   并进总根的话，一次「清理没成片的会话」就会把用户要带走的东西删掉。
        base = Path(_sess.output_root()) / "h3_seg_export"
    except Exception as exc:                                     # pragma: no cover
        log("segment export skipped (%s)", exc)
        return None
    try:
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = base / stamp
        n = 1
        while root.exists() and n < 1000:
            root = base / ("%s_%03d" % (stamp, n))
            n += 1
        root.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        log("director: segment export dir unavailable (%s)", exc)
        return None

    written = 0
    for index, record in enumerate(chain["segments"]):
        fn = record.get("file") if isinstance(record, dict) else None
        if not fn:
            continue
        src = os.path.join(chain["dir"], fn)
        if not os.path.exists(src):
            continue
        try:
            shutil.copy2(src, str(root / ("seg_%04d.mp4" % (index + 1))))
            written += 1
        except Exception as exc:                                 # pragma: no cover
            log("director: segment %d export failed (%s)", index + 1, exc)
    log("exported %d segments -> %s", written, root)
    return str(root)


# ---------------------------------------------------------------------------
# H3Director
# ---------------------------------------------------------------------------
def _parse_run_segments(text, total):
    """解析 "1,3,5-7" 形式的段号选择 → 1-based 段号集合；空/非法返回 None（=全部）。

    与前端 buildTimelinePanel 里的 JS parseRunSegments 保持同一套语法，
    便于双向同步。区间按 1..total 裁剪、去重、按出现顺序收集。"""
    if not text or not str(text).strip():
        return None
    out = set()
    for tok in str(text).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            parts = tok.split("-", 1)
            try:
                a, b = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if a > b:
                a, b = b, a
            for i in range(a, b + 1):
                if 1 <= i <= total:
                    out.add(i)
        else:
            try:
                n = int(tok)
            except ValueError:
                continue
            if 1 <= n <= total:
                out.add(n)
    return out or None


def _plan_script_shots(asset, shots, handoff_seconds, duration_is_new_content,
                       start_index=0):
    """把分镜表算成逐段计划：**一段就是一镜**，节点不改分镜。

    ★ 2026-12-12（用户定的口径）：本函数**永不拆段、永不合并、永不挪边界**。剧本
      写几镜就渲几段，段界逐位等于脚本时间码。以前超过段长上限会自动拆成多段
      （12-11 第 12 轮，为了不让 ``shot_plan`` 那一刀截掉剧本内容），实测后果是
      脚本头部明明写着 ``Segments / 段数 : 5`` 却渲出 7 段 —— 段数与段界是作者的
      分镜，不是节点可以自由重排的预算。今天这条路径改成一镜一 plan，超限的镜由
      :func:`_oversize_guard` **中断并报出**，出路只有改剧本或改环境变量，
      节点侧不留开关。

    ★ 2026-12-01：段号必须用**会话全局**段号（``start_index + index``）去问
      ``shot_windows``。以前传的是**本批**下标，于是追加模式（chain_state 接着
      一个已有会话）下本批的第 1 段被判成"首段"，回放被归零 —— 而
      ``H3RenderSegmentNode`` 拿到的 chain_state 里**带着上一段的锚点**，照样
      会把上一段的尾帧钉进段首。结果是：计划说这一段全是新内容（gen = 8s），
      实际有 1.6s 是回放，成片比报告少 1.6s，提示词里按 8s 写的时间轴被压进
      6.4s —— 与 ``_shot_plan`` 文档里修掉的「首段被多算/少算」是同一个错误，
      只是换到了追加模式这一侧。
    """
    plans = []
    cumulative = 0.0
    total_global = start_index + len(shots)
    for index, shot in enumerate(shots):
        glob = start_index + index
        prompt, seconds = segment_text(asset, shot)
        prompt, notes = wardrobe_mod.process_prompt(prompt)
        for note in notes:
            log("wardrobe[S%02d]: %s", glob + 1, note)
        replay_in, tail_out = _shot_windows(shot, glob, total_global,
                                            handoff_seconds)
        plan = _shot_plan(seconds, replay_in, tail_out, duration_is_new_content)
        cumulative += plan["new_seconds"]
        plans.append({
            "shot": shot,
            "timeline_index": index + 1,
            "prompt": prompt,
            "seconds": seconds,
            "replay_in": replay_in,
            "tail_out": tail_out,
            "plan": plan,
            "cumulative": cumulative,
        })
    _oversize_guard(plans, _shot_labels(plans), start_index)
    return plans


def _shot_labels(plans):
    """每个 plan 条目属于**哪一镜**的标签（与 plans 同长）。

    一段一镜（2026-12-12 起节点不改分镜），所以 plan 下标与镜号天然对齐；这里仍
    统一出一份标签，是因为**镜号怎么写**有两套口径：镜头自带 id 时用 id，PACK 常见
    的无 id 镜头用"第 N 镜"。面板事件（``shot_id``）与超限报错（``_oversize_guard``）
    共用这一份 —— 各自数一遍就是本包犯过四次的"同一件事两份账"。
    """
    rank = {}
    seen = 0
    out = []
    for item in plans:
        shot = item.get("shot") or {}
        key = str(shot.get("id") or "").strip()
        if not key:
            handle = id(shot)
            if handle not in rank:
                seen += 1
                rank[handle] = seen
            key = "第 %d 镜" % rank[handle]
        out.append(key)
    return out


def _oversize_guard(plans, labels, start_index=0):
    """有镜装不进单次生成上限时**中断**，不改分镜、不拆段（2026-12-12，用户口径）。

    12-11 第 12 轮把超限改成"自动拆段"，实测后果是脚本头部明明写着
    ``Segments / 段数 : 5`` 却渲出 7 段：段数与段界是分镜本身，节点无权重排。
    截断同样不可接受（丢剧本内容）。所以这里只剩一条路：报清楚是哪几镜、差多少，
    然后停下。出路有两条，都不在节点上：
      · 改剧本 —— 把那一镜自己写成两镜（作者决定切点，不是节点决定）；
      · 改环境 —— 把 ``MARQUEE_MAX_GEN_SECONDS`` 设高或删除（默认 15 秒，需重启）。
    """
    bad = []
    for label, item in zip(labels, plans):
        plan = item.get("plan") or {}
        short = float(plan.get("content_short_seconds") or 0.0)
        if short < storyboard_mod.CONTENT_SHORT_TOLERANCE:
            continue
        seconds = float(item.get("seconds") or 0.0)
        replay = float(plan.get("replay_in") or 0.0)
        limit = float(plan.get("gen_limit") or storyboard_mod.MAX_GEN_SECONDS)
        # 闸门是「压到 limit 以内再按链网格**向上**取整」，所以真正渲得出来的最长一段
        # 比 limit 本身最多高 2.083 s。这两个数**直接读本镜自己的 plan**（``frames`` /
        # ``new_seconds`` 就是闸门算完的那一格），不在这里重算 —— 闸门与报错各算各的，
        # 用户就会看到"报的超限"和"实际渲的"对不上（v61 的桩件也正是因此缺的件）。
        ceiling_frames = int(plan.get("frames") or 0)
        writable = float(plan.get("new_seconds") or 0.0)
        ceiling = writable + replay
        nominal = (item.get("shot") or {}).get("new_seconds_nominal")
        wrote = ("作者写新增 %g 秒 → " % float(nominal)
                 if nominal is not None else "")
        bad.append("%s（%s链网格对齐后要新增 %g 秒 + 段首回放 %g 秒 = 生成 %g 秒 > "
                   "本机上限 %g 秒（链网格上最多 %g 秒 / %d 帧），内容缺 %.3f 秒；"
                   "本机上限下这一镜新增最多写 %g 秒）"
                   % (label, wrote, seconds, replay, seconds + replay, limit,
                      ceiling, ceiling_frames, short, writable))
    if not bad:
        return
    raise ValueError(
        "分镜保持原样，但下面这些镜装不进单次生成上限，**节点不会替你拆段**："
        + "；".join(bad)
        + "。两条出路：① 在脚本里把这几镜自己写成两镜，或把新增压到上面给的"
          "「最多可写」以内（切点由你定，节点只照抄）；"
          "② 把启动脚本里的 MARQUEE_MAX_GEN_SECONDS 设高或删除（默认 15 秒，"
          "改完要重启 ComfyUI；帧数上去之后单步耗时可能成倍增长）。")


def _shot_range_note(mode, plans, min_shot_seconds, max_shot_seconds):
    """「最短/最长镜头」在本模式下不起作用时，说清楚为什么（F9）。

    这两个控件只在**源视频自动切分**里参与切点合并/再切（见
    ``_split_source_video``）；「分镜JSON」的段长是 JSON 里每段 duration 说了算，
    控件一个字都不改 —— 但它们照样被 ``validate_inputs`` 校验（min>max 会拦），
    于是"填了没反应"是静默的：用户改了数字、等了 40 分钟、段长没变。

    只在**真的会误导人**时才出声，否则报告里多一条没信息量的长文案：
      · 用户把控件从默认值挪开了 —— 他显然期望它有效果；
      · JSON 里确有镜头落在他自己声明的区间外 —— 这正是段长问题的症状。
    """
    if mode == "video":
        return ""
    try:
        # 控件缺位（老工作流没有这两个 widget）= 用户没动过 = 按默认值判"没动"，
        # 不许把 None 当成 0 —— 那样每个老链子都会被报一条"你改了旋钮"。
        lo = (float(min_shot_seconds) if min_shot_seconds is not None
              else DEFAULT_MIN_SHOT_SECONDS)
        hi = (float(max_shot_seconds) if max_shot_seconds is not None
              else DEFAULT_MAX_SHOT_SECONDS)
    except (TypeError, ValueError):
        return ""
    touched = (abs(lo - DEFAULT_MIN_SHOT_SECONDS) > 1e-6
               or abs(hi - DEFAULT_MAX_SHOT_SECONDS) > 1e-6)
    out = [i + 1 for i, item in enumerate(plans or ())
           if hi > 0 and not (lo <= float(item.get("seconds") or 0.0) <= hi)]
    if not touched and not out:
        return ""
    return ("「最短/最长镜头」（%g–%gs）不参与「分镜JSON」的段长：那是 JSON 里每段的 "
            "duration 说了算，改这两个数不会改段长。%s"
            % (lo, hi,
               ("当前有 %d 个镜头在你声明的区间之外（第 %s 段）—— 要改段长得改剧本里"
                "那些段的时长：节点不拆段、不合段、也不挪边界。"
                "MARQUEE_MAX_GEN_SECONDS 只压低单次生成上限（需重启 ComfyUI），"
                "压得比某一镜还短只会让那一镜报错停下，不会替它切开。"
                % (len(out), ",".join(str(n) for n in out[:8])))
               if out else ""))


def _drift_arrest_note(settings):
    """「防漂移」在 pixel 交接下不起作用时说清楚为什么（第 6 轮 N1，同 F9 那条原则）。

    ``drift_arrest`` 修的是**交给下一段的 latent**（``engine.arrest_drift`` 只在
    anchor 带 ``video_latent`` 时动手，pixel anchor 原样返回），而交接模式选 pixel
    时交出去的是解出来的画面，根本没有 latent 可修正。以前这件事只在服务器日志里
    说一句（``nodes.py`` 每段一行），报告与面板全程安静 —— 用户看到的正是"防漂移
    明明开了，链子照样越走越偏"。
    """
    try:
        strength = float((settings or {}).get("drift_arrest") or 0.0)
    except (TypeError, ValueError):
        return ""
    if strength <= 0:
        return ""
    if str((settings or {}).get("handoff_mode") or "latent") != "pixel":
        return ""
    return ("「防漂移」%.3f 在本轮**不起作用**：交接模式是 pixel，交出去的是解出来的"
            "画面而不是 latent，没有 latent 可以被修正（每段的交接因此原样漂下去）。"
            "要防漂移请把「H3 链路设置」的交接模式改回 latent。" % strength)


def _ref_token_estimate(image, mode, settings):
    """一张参考图进模型要占多少视觉 token（只读估算，不参与缓存键）。

    口径与核心一致：先按 ``ref_image_size`` 算出**进模型的实际尺寸**
    （``_ref_effective_size``），再按 VAE ÷16 + 2×2 patchify 折算
    （``ref_images.ref_token_cost``，除数 32）。参考 token 每一步采样都要一起
    算，8 GB 卡上这就是时间；所以拆视图必须按预算挑，不能一次灌满九槽。
    """
    if image is None or getattr(image, "ndim", 0) != 4 or image.shape[0] == 0:
        return 0
    w, h = int(image.shape[2]), int(image.shape[1])
    if w <= 0 or h <= 0:
        return 0
    max_edge = _ref_edge_limit(mode, settings)
    fw, fh = w, h
    if max_edge and max(w, h) > max_edge:
        scale = float(max_edge) / float(max(w, h))
        fw = max(CANVAS_STRIDE,
                 int(round(w * scale / CANVAS_STRIDE) * CANVAS_STRIDE))
        fh = max(CANVAS_STRIDE,
                 int(round(h * scale / CANVAS_STRIDE) * CANVAS_STRIDE))
    core_mode = (settings or {}).get("ref_image_size") or mode
    eff = _ref_effective_size((fw, fh), core_mode, settings) or (fw, fh)
    return ref_images_mod.ref_token_cost(eff[0], eff[1])


def _prepare_shot_images(asset, item, ref_pool, settings, ref_image_size,
                         warnings, ref_rows, ref_seen, pool_ids, shot_no,
                         ref_views=None, ref_view_budget=0,
                         ref_view_mode="append"):
    shot = item["shot"]
    # 要槽号而不只是图：拆分后 <Picture N> 的编号会挪位，改写提示词必须知道
    # 第 k 张来自哪个槽（见 ref_images.plan_shot_references）。
    picks, numbers = ref_images_mod.resolve_shot_ref_slots(
        shot, ref_pool, warnings=warnings,
        loader=lambda path: _load_script_image(path, "分镜参考图"))
    override, mapping, used = list(picks), {}, 0
    if ref_views:
        if ref_view_mode == "replace":
            # 整张拼贴换成第一格：总览那一格通常是正脸，信息量最大。
            subs = {n: (ref_views.get(n) or [None])[0] for n in numbers
                    if ref_views.get(n)}
            base = ([subs.get(n, p) for p, n in zip(picks, numbers)]
                    + list(picks[len(numbers):]))
        else:
            base = list(picks)
        override, mapping, used = ref_images_mod.plan_shot_references(
            base, numbers, ref_views, max_images=MAX_REFERENCE_IMAGES,
            token_budget=int(ref_view_budget or 0),
            token_of=lambda t: _ref_token_estimate(t, ref_image_size, settings))
        if not used:
            # 一格都塞不进（槽位已满 / 预算为 0）：replace 只把整张换成第一格、
            # 换不来任何额外视角，那是纯亏。退回原列表 = 这一镜等价于开关关闭。
            override, mapping = list(picks), {}
        else:
            pool_ids.update(id(t) for cells in ref_views.values() for t in cells)
            if warnings is not None:
                warnings.append(
                    "分镜 %d：多视图拼贴已拆成单视图注入，本镜追加 %d 张（参考 token "
                    "约 %d，预算 %s）。提示词里的 <Picture N> 已按新编号同步改写。"
                    % (shot_no, used,
                       sum(_ref_token_estimate(t, ref_image_size, settings)
                           for t in override),
                       int(ref_view_budget or 0) or "不限"))
    raw_images = segment_images(asset, shot, override)
    from_pool = bool(override) and all(id(t) in pool_ids for t in raw_images)
    images, details = _prepare_ref_images(
        raw_images, ref_image_size, settings,
        labels=None if from_pool else
        ["分镜%d·图%d" % (shot_no, k + 1) for k in range(len(raw_images))])
    if not from_pool:
        for detail in details:
            key = (detail["orig"], detail["new"])
            if key not in ref_seen:
                ref_seen.add(key)
                ref_rows.append(detail)
    if len(images) > MAX_REFERENCE_IMAGES:
        warnings.append("分镜 %d 用了 %d 张参考图，H3 只认前 %d 张"
                        % (shot_no, len(images), MAX_REFERENCE_IMAGES))
    # ★ 编号改写与追加图**必须成对生效**，且要幂等：同一个 plan 在修复路径里可能
    #   再过一次本函数，直接改写 item["prompt"] 会把 <Picture 1> 展开第二次。
    #   所以永远从 prompt_raw 出发重写，改写结果落回 prompt（缓存键、续渲对账
    #   _why_not_reused、prepared_segment 读的都是 prompt，三处口径自动一致）。
    if mapping:
        original = item.get("prompt_raw")
        if original is None:
            original = item.get("prompt") or ""
            item["prompt_raw"] = original
        item["prompt"] = ref_images_mod.rewrite_picture_tags(original, mapping)
    return images


def _plan_warnings(item, index, total, handoff_seconds, warnings):
    shot = item["shot"]
    plan = item["plan"]
    replay_in = item["replay_in"]
    is_last = index == total - 1
    if shot.get("hard_cut"):
        warnings.append("分镜 %d：HARD CUT，本段不接上一段尾帧" % (index + 1))
    # ★ 2026-12-05：首段与硬切段的 ``replay_in`` 按定义就是 0（首段没有上一段可接；
    #   硬切段自己声明不回放），拿它们去跟全局 1.625s 比，每条链的第 1 段都会报一句
    #   「分镜 1 使用自己的回放 0.000s，未跟随全局 1.625s」—— 把"按定义如此"说成
    #   "配置错了"，用户照着去改剧本只会把首段也接上尾巴。
    elif index > 0 and abs(replay_in - float(handoff_seconds)) > 0.001:
        warnings.append("分镜 %d 使用自己的回放 %.3fs，未跟随全局 %.3fs"
                        % (index + 1, replay_in, float(handoff_seconds)))
    # ★ 2026-12-11（成片接缝对账）：切点核对以前**只在渲完之后**跑
    #   （``engine.cut_plan_match`` 挂在逐段指标里），于是"这一刀写在会被裁掉的回放窗里"
    #   和"两刀撞在同一秒"这种纯算术就能发现的问题，要烧一整段 GPU 时间才出声
    #   （实测剧本写过 S3/S4 同@2.200s、也写过落在 1.6s 窗内的刀）。这里在规划阶段
    #   用同一个解析器预检一遍，只报不改 —— 判据口径与渲后核对一致。
    # ★ 2026-12-12（v7 段 4 对账）：段长也要递进去。实测剧本把收束刀写成
    #   ``S5@14.375s``，而本段正好 14.375s / 345 帧（末帧 14.333s）—— 这一刀在本段
    #   根本没有可落的帧，渲后质检却把它算成"模型没切"，于是作者的记账错被读成
    #   模型的执行失败，白重渲一次。
    _pre = cut_preflight_note(cut_plan_preflight(
        item.get("prompt") or "", plan.get("handoff"),
        segment_seconds=plan.get("gen_seconds")
        or plan["frames"] / float(FPS)))
    if _pre:
        warnings.append("分镜 %d 剧本切点预检：%s" % (index + 1, _pre))
    if plan["requested_frames"] != plan["frames"]:
        warnings.append(
            "分镜 %d：%.2fs = %d 帧不在 17k+5 网格上，已上调到 %d 帧"
            % (index + 1, plan["gen_seconds"], plan["requested_frames"],
               plan["frames"]))
    if replay_in and not plan["handoff"] and not is_last:
        warnings.append(
            "分镜 %d 太短，已自动关闭回放衔接（否则整段都是回放）" % (index + 1))
    if plan.get("handoff_raised"):
        warnings.append(
            "分镜 %d：回放 %.3fs 不在 17k+5 网格上，已上调到 %.3fs（%d 帧）"
            % (index + 1, replay_in, plan["handoff"], plan["handoff_frames"]))
    if plan["frames"] <= MIN_SHOT_FRAMES and item["seconds"] > 0:
        warnings.append("分镜 %d 只有 %d 帧，接近 H3 下限，建议加长"
                        % (index + 1, plan["frames"]))
    if item["seconds"] < 5.0:
        warnings.append(
            "分镜 %d 时长 %.2fs 低于 H3 的 5–15s 训练区间，可能产生小方块或结构花屏；"
            "建议至少 5s，并优先使用 960×544 等训练画幅。"
            % (index + 1, item["seconds"]))
    if plan["frames"] > MAX_LENGTH:
        warnings.append(
            "分镜 %d：%d 帧（%.2fs）超过 H3 训练上限 %d 帧（%.2fs）—— 能渲，"
            "但这段的动作与口型没有训练保障。要更长请在剧本里把它写成两镜、用回放接起来"
            "（节点不会替你拆段）。"
            % (index + 1, plan["frames"], plan["frames"] / float(FPS),
               MAX_LENGTH, MAX_LENGTH / float(FPS)))
    # ★ 2026-12-05（第 5 轮排查 F15）到 2026-12-12 为止，这里还有一条"结尾约 N 秒会被
    #   齐根截断，请拆成两段"的告警。那个口径已经不成立：超过单次生成上限的镜现在由
    #   :func:`_oversize_guard` 直接停下（既不截断也不自动拆段），走到这里说明每一镜
    #   都装得下，``content_short_seconds`` 必然在容差以内。

    if not is_last and not on_both_clocks(plan["frames"]):
        nearest = nearest_chain_length(plan["frames"])
        warnings.append(
            "分镜 %d：%d 帧满足 17k+5，但不是 3 的倍数 —— 音频 40 Hz 只能落 "
            "%d 步，与画面差 %.1f ms，每道接缝都差这么多并逐段累积。"
            "最近的合法长度是 %d 帧（%.2fs）。"
            % (index + 1, plan["frames"],
               audio_latent_frames(plan["frames"]),
               abs(audio_clock_error_ms(plan["frames"])),
               nearest, nearest / float(FPS)))


def _coerce_h264_gop(value, default=24):
    """把 UI 里的关键帧间隔收敛成 int；空白按 default 处理。

    ★ 为什么不能直接 ``int(value)``：ComfyUI 在**节点代码执行之前**按 schema
      的 IO 类型转换控件值。这个控件是后加的，老工作流在该位置存的是空串
      ``""``，``int("")`` 会在 ``execution.py`` 里抛 ValueError，节点根本没
      机会运行（日志表现为 "Failed to convert an input value to a INT value"
      并把自定义校验错误广播到所有输入）。空串与 None 一样，语义就是
      "用户没动过这个 optional 控件"，按默认值处理。
    """
    if value is None:
        return default
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return default
    try:
        gop = int(value)
    except (TypeError, ValueError):
        raise ValueError("h264_gop：关键帧间隔必须是整数。")
    if not 0 <= gop <= 600:
        raise ValueError(
            "h264_gop：关键帧间隔必须在 0–600 帧之间（当前 %s）。" % value)
    return gop


#: 交付编码器：值 → PyAV 的编码器名。``h264`` 走 libx264（老行为），
#: ``av1`` 走 libsvtav1 + 10-bit。刻意**不暴露 av1_nvenc**：实测本机
#: ``avcodec_open2("av1_nvenc", {...})`` 对 rc/qp/cq/b 一律返回 22（硬失败，
#: 不像 SVT 那样静默忽略私参），裸开虽然能出文件但默认码控给出 26 Mbps / 帧，
#: 比 SVT preset 0 还大 7 倍 —— 想快直接用 SVT preset 8（294 帧 1.7 秒）就够了。
OUT_CODEC_OPTIONS = ("h264", "av1")
OUT_CODEC_ENCODERS = {"h264": "libx264", "av1": "libsvtav1"}

#: 多视图拆分模式，见 ``_split_ref_views`` 上方的实测注释。
REF_MULTIVIEW_MODES = ("off", "append", "replace")


def _coerce_out_codec(value, default="h264"):
    """交付编码器：容错 + 归一。

    ★ 默认必须是 ``h264``：这是后加控件，老工作流在这个位置存的是空串，
      判成"非法"会让整个节点排队失败（``h264_gop`` 用 INT 时踩过一次）。
    """
    text = str(value or "").strip().lower()
    if not text:
        return default
    if text in ("av1", "libsvtav1", "svtav1"):
        return "av1"
    if text in ("h264", "libx264", "x264"):
        return "h264"
    raise ValueError("交付编码器只认 h264 / av1（当前 %r）。" % value)


def _coerce_av1_preset(value, default=6):
    """SVT-AV1 preset：0–12。空串 / None 走默认（同 ``_coerce_h264_gop`` 的教训）。"""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        preset = int(value)
    except (TypeError, ValueError):
        raise ValueError("AV1 速度档必须是 0–12 的整数。")
    if not 0 <= preset <= 12:
        raise ValueError(
            "AV1 速度档必须在 0–12 之间（当前 %s）。" % value)
    return preset


def _coerce_ref_view_budget(value, default=3000):
    """参考 token 预算：非负整数；空串走默认。"""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    try:
        budget = int(float(value))
    except (TypeError, ValueError):
        raise ValueError("参考 token 预算必须是整数（0 = 不限）。")
    if budget < 0:
        raise ValueError("参考 token 预算不能是负数（当前 %s）。" % value)
    return budget


def _coerce_ref_multiview(value, default="off"):
    """多视图拆分模式。★ 默认 ``off`` —— 后加控件在老工作流里是空串，
    而且这个开关会**改提示词与参考图集合**（进 segment_key），
    绝不能在用户没主动选择时悄悄改变成片。"""
    text = str(value or "").strip().lower()
    if not text:
        return default
    if text in REF_MULTIVIEW_MODES:
        return text
    raise ValueError("多视图拆分只认 off / append / replace（当前 %r）。" % value)


def _coerce_ref_anchor(value):
    """参考锚定强度（核心未公开的 ``visual_cond_noise_aug``）。空 = 不动核心默认。

    ★ **刻意默认 None 而不是 0.999**：0.999 是核心 ``VISUAL_COND_TIMESTEP``，只要
      它被写进 settings，``session.segment_key`` 就会把 ``visual_cond_aug`` 算进
      payload —— 每个既有会话升级后全量重渲。空才是"用户没碰过"，那时一个键都不写。
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        aug = float(value)
    except (TypeError, ValueError):
        raise ValueError("参考锚定强度必须是 0–1 之间的小数（留空 = 核心默认）。")
    if not 0.0 <= aug <= 1.0:
        raise ValueError("参考锚定强度必须在 0–1 之间（当前 %s）。" % value)
    return aug


class H3DirectorNode(io.ComfyNode):
    """One node to replace: MinimaxH3ScriptBoard + H3ScriptBatchRender +
    H3ChainToVideo + H3SegmentTimeline + H3StoryboardSave + H3ShotSplit."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3Director",
            display_name="H3 导演（剧本/源视频 → 渲染 → 时间线 → 成片）",
            category=CATEGORY,
            # ★ 2026-12-03：这个节点自己完成渲染/拼接/落盘，输出常常只接到
            #   预览或干脆悬空。ComfyUI 只保留 "output node" 及其祖先，不标
            #   这一位时一张合法的工作流会在执行前被判 "prompt_no_outputs"，
            #   节点根本没机会跑。
            is_output_node=True,
            description=(
                "One node for the whole take. Pick 剧本来源, connect `settings` "
                "(H3_SETTINGS), and the node renders every shot, joins them, "
                "returns the timeline thumbnail and the joined video, saves the "
                "cleaned JSON next to the session manifest, and emits a full run "
                "report including the 17k+5 frame-grid table.\n\n"
                "剧本来源 = 分镜JSON: consume a Ref2VA-Auto-compatible payload "
                "on `shots_json`.\n"
                "剧本来源 = 源视频自动切分: connect a source video instead; "
                "PySceneDetect finds the cuts and each detected shot is "
                "rendered. Combine with `dry_run` to preview the cuts first.\n\n"
                "`chain_state` appends onto an existing session instead of "
                "starting a new one — that is the unlimited-shot loop.\n\n"
                "`refine` takes an optional H3Refine node. When it is wired "
                "every segment is sampled a second time (a denoise<1 schedule) "
                "before it is decoded, and the handoff tail is cut from that "
                "refined result — so the next segment anchors on refined frames "
                "and no quality step lands at a join. Unwired (or wired without "
                "a sigma schedule) one sample per segment, exactly as before.\n\n"
                "内置源视频自动切分（`source=源视频自动切分`）；只调 CRF/AV1/"
                "稳像/导出时优先使用独立的「H3Export」接 `chain`，避免重跑本节点。"
            ),
            hidden=[io.Hidden.unique_id],
            inputs=[
                # NOTE: every input here is `optional=True` on purpose. ComfyUI
                # splits the widget list into `required` then `optional`
                # (comfy_api._io.create_input_dict_v1), and the frontend fills
                # `widgets_values` in that order — mixing the two sections
                # silently reorders them and desyncs saved workflows (symptom:
                # "Value 1.625 bigger than max of 1.0: stabilize"). With a single
                # section the widget order is exactly the schema order.
                # `settings` is still mandatory: enforced at the top of execute().
                H3Settings.Input("settings", optional=True),
                io.String.Input(
                    "shots_json", display_name="分镜资产结果JSON", multiline=True,
                    optional=True, force_input=True,
                    tooltip="「分镜JSON」模式下使用。Ref2VA-Auto 兼容的"
                            "分镜资产结果JSON；支持 ```json``` 围栏。"),
                io.String.Input(
                    "pack_info", display_name="PACK信息", default="",
                    multiline=False, optional=True, force_input=True,
                    tooltip="接「H3 分镜提示词 PACK」的 pack_info 输出。"
                            "有了它，Director 的 PACK 模块就能显示"
                            "（项目 / 模式 / 总时长 / 段数 / 画幅），"
                            "并把 PACK 声明的画幅和 H3 链路设置 的画布对账。"),
                io.Video.Input(
                    "video", display_name="源视频", optional=True, advanced=True,
                    tooltip="「源视频自动切分」兼容模式下使用。新工作流建议改用独立节点「H3 源视频切分」。"),
                io.String.Input(
                    "global_prompt", display_name="全局提示词", default="",
                    multiline=True, optional=True,
                    tooltip="追加到每个分镜提示词后面（整体风格 / 声音氛围）。"
                            "非空时覆盖 JSON 自带的 global_prompt。"),
                io.String.Input(
                    "prompt_lines", display_name="分镜提示词（一行一个）",
                    default="", multiline=True, optional=True, advanced=True,
                    tooltip="仅「源视频自动切分」兼容模式生效：一行对应一个镜头。新工作流建议改用独立节点「H3 源视频切分」。"),
                io.Combo.Input(
                    "sensitivity", display_name="切点灵敏度",
                    options=["low", "medium", "high"], default="medium",
                    optional=True, advanced=True,
                    tooltip="仅「源视频自动切分」生效：high 切得更碎。"),
                io.Float.Input(
                    "min_shot_seconds", display_name="最短镜头（秒）",
                    default=DEFAULT_MIN_SHOT_SECONDS,
                    min=0.2, max=15.0, step=0.1, round=False, optional=True,
                    advanced=True,
                    tooltip="仅「源视频自动切分」生效：短于这个时长的碎镜头会被合并掉。"
                            "「分镜JSON」的段长由 JSON 的 duration 决定，本控件不参与。"),
                io.Float.Input(
                    "max_shot_seconds", display_name="最长镜头（秒）",
                    default=DEFAULT_MAX_SHOT_SECONDS,
                    min=1.0, max=60.0, step=0.5, round=False, optional=True,
                    advanced=True,
                    tooltip="仅「源视频自动切分」生效：长于这个时长的镜头会被再切开"
                            "（H3 单次上限约 15s）。「分镜JSON」的段长由 JSON 决定。"),
                io.String.Input(
                    "fallback_prompt", display_name="缺省提示词",
                    default="保持画面内容与镜头运动连贯", multiline=True,
                    optional=True, advanced=True,
                    tooltip="自动切分出的镜头没有对应提示词时用这句顶上。"),
                H3Chain.Input(
                    "chain_state", display_name="续接会话", optional=True,
                    tooltip="接上一次「H3 导演」的 chain 输出口，本次的 shots_info 会"
                            "渲染成该会话的第 N+1、N+2… 段，而不是新建会话——"
                            "这就是无限分镜的追加模式。留空则新建会话。"),
                io.Int.Input(
                    "max_shots", display_name="最多渲染分镜（0=全部）", default=0,
                    min=0, max=9999, optional=True, advanced=True),
                io.Float.Input(
                    "handoff_seconds", display_name="回放衔接（秒）", default=1.625,
                    min=0.0, max=4.0, step=0.125, round=False, optional=True,
                    advanced=True),
                io.Boolean.Input(
                    "resume", default=True, optional=True, advanced=True,
                    tooltip="复用上次渲染结果；未变化的分镜不会重渲。"),
                io.Boolean.Input(
                    "duration_is_new_content", display_name="duration=新增时长",
                    default=True, optional=True, advanced=True,
                    tooltip="开=JSON 里的 duration 是新增时长；关=直接当生成长度。"),
                io.Int.Input(
                    "unload_every", display_name="每 N 段卸载模型",
                    default=2, min=0, max=99, step=1, optional=True, advanced=True,
                    tooltip="每渲染满 N 段卸载一次模型，并清显存。\n"
                            "0 = 从不卸载；1 = 每段都卸（旧「每段后卸载模型」的行为）；"
                            "2 = 每两段卸一次（默认）。\n"
                            "计数器只数真烧了显卡的段，命中磁盘缓存的段不计数；"
                            "链尾无条件卸一次，给拼接/编码让出显存。\n"
                            "★ 卸载会把内存里的权重副本一起丢掉，下一段要从磁盘重载"
                            "（UNet ~20GB + 文本编码器 ~26GB）。内存装不下这套权重时"
                            "（例如 40GB 内存）务必设 0 —— 实测会在重载时 100% CPU 空转卡死。"
                            "设为 0 时每段仍做 gc / 死槽清理 / 清显存，只是不丢权重。"),
                io.Float.Input(
                    "crf", default=10.0, min=0.0, max=63.0, step=1.0, optional=True,
                    advanced=True,
                    tooltip="拼接成片的质量；0=无损，越低越大。\n\n"
                            "默认 10（与段缓存同档）：成片只经过这一次必要的编码，"
                            "低于原来的 14 可以减少快运动处的块状压缩痕迹。"
                            "已有工作流若保存过 14，会继续用 14。"),
                io.Float.Input(
                    "stabilize", display_name="亮度稳定", default=0.0, min=0.0,
                    max=1.0, step=0.05, round=False, optional=True,
                    advanced=True,
                    # 2026-09-20：这段说明原本写在 nodes.STABILIZE_TOOLTIP，
                    # 旧节点下线后成了没人引用的孤儿，Director 只剩一行占位。
                    # 回收到这里（译中文）：限幅、有效区间、和 drift_arrest 的
                    # 分工这三件事只有这儿写着，删了就查不到了。
                    tooltip="把整条成片缓慢偏离自身开场的亮度漂移压平；0 = 关。\n\n"
                            "多段拼接会一路变暗、掉饱和，但**单看任何一处接缝都看不出来**"
                            "——漂移按定义就是慢的，所以能干净地分离出来：每通道的逐帧"
                            "均值做两秒平滑，剩下的就是漂移。校正用的是**增益**（增益不改"
                            "黑位），目标对齐第 1 段的水平；它来自一条平滑曲线，所以跨接缝"
                            "连续，稳定化本身不可能在切点引入台阶。\n\n"
                            "增益限幅 ±25%：唯一和漂移分不清的，是某个镜头因为真实光线变化"
                            "而确实变暗。真实变化幅度大、留得下来；累积漂移幅度小、被限掉。\n\n"
                            "0.7–1.0 是有效区间。代价是多一次解码，不烧显卡。"
                            "**只修颜色** —— 人物/身份漂移要用 H3 链路设置 的 "
                            "drift_arrest，那个作用在生成阶段，不是成片。"),
                io.Boolean.Input(
                    "build_timeline", display_name="生成时间线", default=True,
                    optional=True, advanced=True,
                    tooltip="出片后生成时间线缩略图。关掉可省一次抽帧。"),
                io.Boolean.Input(
                    "export_segments", display_name="逐段导出 MP4", default=False,
                    optional=True, advanced=True,
                    tooltip="把每段单独复制到 "
                            "output/h3_seg_export/<时间戳>/seg_XXXX.mp4。"),
                io.Combo.Input(
                    "ref_image_size", display_name="参考图尺寸",
                    options=REF_SIZE_OPTIONS, default=REF_SIZE_MATCH,
                    optional=True, advanced=True,
                    tooltip="参考图统一预处理：match=跟随输出画布的最长边，"
                            "其余数字为最长边像素上限。只缩不放，并把宽高对齐到 32"
                            "（H3 的 VAE ÷16 后再 2×2 patch，非 32 倍数会在"
                            "采样时崩在 patchify）。"
                            "★ max=强参考口径，本包不再缩放，交给核心按 2048 **短边**"
                            "缩放（comfy_extras/nodes_minimax_h3.py 的 "
                            "REF_IMAGE_SHORT_EDGE）；核心 tooltip 写明它 'for best "
                            "identity fidelity'，人物/服装/场景绑得更牢。代价也真实："
                            "参考 token 每一步采样都要带上，显存和耗时成倍涨，"
                            "8GB 上多张大图很可能 OOM。"
                            "注意 match 是**按面积**缩：横屏参考喂竖屏画布时整张图会被"
                            "压到画布面积，多视图拼图每格只剩一两百像素 —— 报告里"
                            "「进模型」那一列就是缩放后的真实尺寸，会一并给出告警。"),
                # NOTE: Autogrow.Input has no `advanced` kwarg in comfy_api
                # (signature: id, template, display_name, optional, tooltip,
                # lazy, extra_dict). Passing it raises TypeError and takes the
                # whole extension down with "IMPORT FAILED".
                io.String.Input(
                    "ref_classify", display_name="参考图分类", default="",
                    multiline=True, optional=True, advanced=True,
                    tooltip="参考图的角色/场景分类，前端面板写这里，格式 "
                            "JSON 数组：[{\"slot\":1,\"kind\":\"角色\","
                            "\"name\":\"王总\"}, {\"slot\":3,\"kind\":\"场景\","
                            "\"name\":\"古代卧房\"}]。目前只用于报告与面板显示；"
                            "真正绑图看 <Picture N> 编号。"),
                io.Autogrow.Input(
                    "ref_images", display_name="参考图覆盖", optional=True,
                    tooltip="用同一组参考图覆盖所有分镜。留空按 JSON 原样加载。",
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image", optional=True),
                        # min 必须是 2 而不是 0：min=0 时前端一个槽位都不展开，
                        # 节点上完全看不到"往哪接图"，用户会以为没有这个功能。
                        prefix="ref_image_", min=2, max=9)),
                # 单段修复：放在最后，不挤占既有控件的 widget 顺序（已保存工作流
                # 的 widgets_values 仍按原序对齐，本项用默认值 0 补齐）。
                io.Int.Input(
                    "repair_segment", display_name="单段修复（0=关闭）", default=0,
                    min=0, max=9999, optional=True, advanced=True,
                    tooltip="≥1 = 只重渲该段（首尾锚定，不动后续段），适合修一段坏镜头。"
                            "设完后点时间线里对应段块即可触发；跑完自动复位为 0。"),
                # 选择性渲染：只重渲指定段，其余段完全复用磁盘缓存（不重新烧显卡）。
                # 2026-09-19 起走 H3RepairSegmentNode 的双端锚定，因此可以真正
                # "任意挑几段"，不必再退化成「从最早选中段渲到结尾」。
                # 与单段修复互斥：两者同时设时单段修复优先。
                io.String.Input(
                    "run_segments", display_name="选择渲染段（空=全部）", default="",
                    multiline=False, optional=True, advanced=True,
                    tooltip="只重渲这些段，其余段原样复用磁盘缓存并照常参与拼接。"
                            "格式：逗号分隔的段号与区间，如 3 或 1,3,5-7。留空 = 全部渲染。"
                            "每一段都用首尾双端锚定（段首钉上一段的 handoff、段尾钉住"
                            "下一段已在用的那一帧），所以未选中的段一个都不用动，"
                            "不会出现接缝跳变。"
                            "前提：该会话已整条渲过一次（磁盘上要有相邻段的产物）。"
                            "（与单段修复 repair_segment 是同一条通道，只是支持多段。）"),
                # 二采精修：外接可选节点（借鉴 ComfyUI_MiniMaxH3_Director 的
                # refine 口）。不接 = 一采即成片，与加这个口之前完全一样。
                # ★ 必须挂在**列表末尾**：已存工作流按 slot 下标存连线，插在
                #   中间会把既有连线整体带偏一格。
                H3Refine.Input(
                    "refine", display_name="二采精修", optional=True,
                    tooltip="接「H3 二采精修」节点的 refine 输出。"
                            "接上后每一段在一采之后、解码之前再采一遍（噪声表由"
                            "那个节点的 sigmas 口给），成片与段间锚点都来自二采"
                            "结果，所以接缝不会出现画质跳变。\n"
                            "不接 = 不二采，行为与以前一致。"),
                # 剧本来源 / 源视频路径：execute 一直读这两个参数，但 2026-09-20
                # 收敛节点集时把它们从 schema 里删掉了，于是 mode 恒为
                # 「分镜JSON」—— 源视频自动切分那整条链路（PySceneDetect 切镜头）
                # 连同 video 输入口一起变成了永远进不去的死代码。这里补回控件。
                # 同样挂在末尾，理由同上（widget 顺序 = 已存工作流的值顺序）。
                io.Combo.Input(
                    "source", display_name="剧本来源", options=SOURCE_OPTIONS,
                    default=SOURCE_JSON, optional=True,
                    tooltip="分镜JSON = 直接消费 shots_json（Ref2VA-Auto 兼容载荷）。\n"
                            "源视频自动切分 = 接一个源视频到 video（或在下面填绝对路径），"
                            "用 PySceneDetect 找硬切点，每个镜头渲一段。\n"
                            "没装 scenedetect 时退化成按时长均分。"),
                io.String.Input(
                    "video_path", display_name="源视频路径", default="",
                    multiline=False, optional=True, advanced=True,
                    tooltip="「源视频自动切分」模式下使用：源视频的绝对路径。"
                            "接了 video 输入口就不需要填。"),
                # 脸部修复：外接可选节点，与 refine 同一个契约。接上但 sigmas 口
                # 空着 = 不修脸。同样挂在末尾（widget 顺序 = 已存工作流的值顺序）。
                H3FaceRefine.Input(
                    "face_refine", display_name="脸部修复", optional=True,
                    tooltip="接「H3 脸部修复」节点的 face_refine 输出。"
                            "接上后每段解码成片会逐帧检测并跟踪人脸，裁成特写画布重采"
                            "一次再贴回；段首/段尾会把修脸结果淡回原图，避免接缝处"
                            "「脸突然变清楚」的跳变。\n"
                            "★ 那个节点自己不接 sigmas = 关闭修脸。\n"
                            "★ 检测不到脸的段原样放过，不报错也不改画面。\n"
                            "需要 ultralytics + models/ultralytics/bbox/ 下的 YOLO 权重。"),
                # 无损段缓存（借鉴 ComfyUI_MiniMaxH3_Director 的 frames_ffv1，
                # Apache-2.0）。★ 必须挂在**列表末尾**：widget 顺序就是已存工作流
                # widgets_values 的对齐顺序，插在中间会让既有控件整体错位一格。
                io.Combo.Input(
                    "seg_cache_codec", display_name="段缓存像素",
                    options=["h264", "ffv1"], default="h264", optional=True,
                    advanced=True,
                    tooltip="每段在磁盘上留什么像素。\n\n"
                            "h264（默认）= 只有 seg_NN.mp4（crf10，有损）。拼接成片时"
                            "要从它**解出来再编一次** crf14 —— 每段带着两代有损进片子；"
                            "单段修复 / 断点续渲的像素锚点同样读它。\n\n"
                            "ffv1 = 额外写一份 seg_NN.frames.mkv（FFV1 无损，16-bit 平面"
                            "RGB）。拼接与锚点自动优先读它，成片因此只剩那一次必要的编码"
                            "（与音频早就是 WAV 边车同一个道理）。\n"
                            "代价：每段多占几十到几百 MB；一次 FFV1 编码约几秒，不烧显卡。"
                            "★ 只对**本次真烧显卡重渲的段**生效——命中缓存复用的段不会补写"
                            "边车（所以换这个开关不会让既有会话重渲）。要整条换成无损，"
                            "用「选择渲染段」把要补的段重渲一遍。\n\n"
                            "默认关是刻意的：它改变成片本身，不该由一次升级替你决定。"),
                # ★ 输出规格（2026-10-18）：Director 自己持有画布。**必须挂末尾**
                #   —— widget 顺序就是已存工作流 widgets_values 的对齐顺序。
                #   默认 0 = 跟随上游，既有工作流与既有会话缓存键逐比特不变。
                #   面板「输出规格」那一行现在直接写这两个控件（以前是代理写上游
                #   ResolutionSelector，Director 自己一个画布控件都没有）。
                io.Int.Input(
                    "width", display_name="输出宽度（0=跟随上游）", default=0,
                    min=0, max=16384, step=CANVAS_STRIDE, optional=True,
                    advanced=True,
                    tooltip="成片画布宽度。0 = 跟随「H3 链路设置」（或源视频）。\n\n"
                            "会自动对齐到 32 的倍数 —— H3 的 VAE 先 ÷16 再 2×2 "
                            "patchify，非 32 倍数会在采样中途崩在 patchify_video，"
                            "报错点离根因很远，所以在这里就地拦下。\n\n"
                            "宽和高要么都填、要么都留 0：只填一个是最容易烧掉一整条"
                            "链的输入，两边口径不一致又不会报错。\n\n"
                            "⚠ 画布宽高在 segment_key 里，改了必然全片重渲。"),
                io.Int.Input(
                    "height", display_name="输出高度（0=跟随上游）", default=0,
                    min=0, max=16384, step=CANVAS_STRIDE, optional=True,
                    advanced=True,
                    tooltip="成片画布高度。0 = 跟随「H3 链路设置」（或源视频）。\n\n"
                            "H3 只在 1:4 – 4:1、约 1.03 MP 以内训练过：横屏常用 "
                            "960×544，竖屏 544×960，0.4–0.8 MP 是 24fps 的甜点区。"
                            "超出会提示，但不会拦 —— 能渲，坏的是构图与人体结构。\n\n"
                            "⚠ 与「输出宽度」同：两个要么都填要么都留 0。"),
                # ★ 编码抗花屏（2026-11-29）：必须挂在**列表末尾** —— widget 顺序
                #   就是已存工作流 widgets_values 的对齐顺序。新增控件不影响
                #   既有工作流（ComfyUI 会给缺失的 optional 输入填 default）。
                # ★ 核心 IO 类型用 STRING、前端控件仍用 INT（widgetType）：
                #   ComfyUI 会对 INT 控件先做 int(value)，而本控件是后加的，
                #   老工作流在这个位置存的是空串 ""（2026-12-01 实测：整个
                #   H3Director 被判为无效，连所有输入都被误报）。STRING 只做
                #   str(value)，空串能安全进节点，再由 _coerce_h264_gop 按默认
                #   值 24 解释；widgetType=INT + min/max/step 保持数字输入框。
                io.String.Input(
                    "h264_gop", display_name="关键帧间隔（帧，0=默认）", default="24",
                    optional=True, advanced=True,
                    extra_dict={"widgetType": "INT", "min": 0, "max": 600, "step": 1},
                    tooltip="成片 / 段 mp4 的 H.264 关键帧间隔。默认 24（约每秒一个）。\n\n"
                            "ComfyUI 自带编码器用 libx264 默认值 keyint=250、bframes=3："
                            "8 秒段常常只有段首一个关键帧，拼接处的快运动或硬切只能靠 "
                            "P/B 帧预测，参考帧跟不上就解码出 16×16 的小方块花屏。"
                            "缩短 GOP 让每帧最多隔 24 帧就有一个完整参考帧，花屏被限制在"
                            "很短的一段里。0 = 回到 libx264 默认值。\n\n"
                            "★ 这是编码参数，不进 segment_key：改动只影响输出文件，"
                            "不会让已经渲好的段重渲。\n\n"
                            "★ 老工作流里本控件为空串时按默认 24 处理，不会报错。"),
                io.Boolean.Input(
                    "h264_bframes", display_name="允许 B 帧（关=抗花屏）",
                    default=False, optional=True, advanced=True,
                    tooltip="默认关。关掉 B 帧后每一帧都只参考过去的帧，解码顺序=显示顺序，"
                            "接缝处的宏块预测失败不会再出现成片里。\n\n"
                            "打开可省一点码率、文件更小，但会重新引入 B 帧参考链；"
                            "只有确认成片没有花屏时才建议打开。\n\n"
                            "★ 同 h264_gop：不进 segment_key，不会触发重渲。"),
                # ★ AV1 交付（2026-12-06 第 29 轮）。实测本机（RTX 4070 Laptop +
                #   PyAV 19.1 / libavcodec 63 / SVT-AV1 4.x）：
                #     · libsvtav1 可用，yuv420p10le 能塞进 MP4；
                #     · 294 帧 544×960 preset 6 只要 3.7 秒，preset 0 要 74 秒 ——
                #       相对单段 80 分钟的渲染，编码耗时是零头；
                #     · 同 CRF 下 AV1 更小且 PSNR 更高（97 帧真实素材，crf14：
                #       x264 4.19 MB / 53.98 dB vs AV1 3.15 MB / 57.33 dB）。
                #   ★ 刻意用「编码器」而不是「容器」：交付仍是 .mp4，Chrome / Edge /
                #     VLC / mpv 直接放，QuickTime 与旧版 PowerPoint 放不了 —— 需要
                #     给苹果生态交付就留 h264。
                io.Combo.Input(
                    "out_codec", display_name="交付编码器",
                    options=["h264", "av1"], default="h264", optional=True,
                    advanced=True,
                    tooltip="段 mp4 与成片的编码格式。默认 h264（老行为，逐比特不变）。\n\n"
                            "av1 = SVT-AV1 + **10-bit**（yuv420p10le）。同 CRF 下比 x264 小 "
                            "25%、PSNR 高 3 dB 以上；10-bit 把同一段斜坡的码字密度提到 4 倍，"
                            "暗部渐变不必靠量化噪声硬撑。\n\n"
                            "★ 别把它当暗部救星：第 28 轮量到的「暗部 IQR 28.3 级、p1 0.0"
                            "（黑场压死）」是**旧链路**的片子。本轮改完工作流后新渲的素材"
                            "IQR 47.7、p1 2.7，已交付的 h264 crf14 成片 IQR 47.5 —— 编码只"
                            "掉 0.2 级。所以 AV1 现在省的是体积、买的是保真余量，暗部本身"
                            "要往渲染侧找。\n\n"
                            "★ 编码参数不进 segment_key：换编码器不会让已渲好的段重渲。\n"
                            "★ AV1 文件在 QuickTime / 旧 PowerPoint 里放不了（Chrome、"
                            "Edge、VLC、mpv 都可以）。要交给苹果生态就留 h264。\n"
                            "★ 段缓存像素选 ffv1 时，边车仍是 FFV1 无损，不受这里影响。"),
                io.String.Input(
                    "av1_preset", display_name="AV1 速度档（0-12）", default="6",
                    optional=True, advanced=True,
                    extra_dict={"widgetType": "INT", "min": 0, "max": 12, "step": 1},
                    tooltip="SVT-AV1 的 preset：0 最慢最省，12 最快。**默认 6**。\n\n"
                            "实测本素材（544×960，294 帧）：preset 6 = 3.7 s，preset 8 = "
                            "1.7 s，preset 0 = 74 s；从 6 到 0 只再省约 7% 体积。单段渲染"
                            "本身要 80 分钟，所以这档基本随便挑 —— 要极致压缩再往下调。\n\n"
                            "★ 同 h264_gop：STRING 收值 + 前端 INT 控件，老工作流这里的"
                            "空串按默认 6 处理，不会让节点校验失败。"),
                # ★ 多视图拼贴拆分：详见 _split_ref_views 上方的实测注释。
                io.Combo.Input(
                    "ref_multiview", display_name="多视图拆分",
                    options=["off", "append", "replace"], default="off",
                    optional=True, advanced=True,
                    tooltip="把「一张图里塞了多个视角」的参考拼贴切成单视图分别注入。\n\n"
                            "为什么值得开：三张 2048×1088 的 Qwen 四视图拼贴，白底占 "
                            "47--52%，走核心 match（逐张按生成面积缩放）后整张只剩 "
                            "992×512，三格每格约 17 万像素 —— 脸不到一万像素。先切格再送，"
                            "每格按自己的比例各拿一份面积预算（约 52 万像素），**单视图"
                            "有效像素 ×3.1**，代价是每格多约 500 个参考 token。\n\n"
                            "off（默认）= 完全不切，既有工作流的取图与缓存键逐比特不变。\n"
                            "append = 保留整张拼贴，再把每格追加进去（视角最全，token 最多）。\n"
                            "replace = 用第一格替掉整张，再追加其余格（省 token，丢掉总览）。\n\n"
                            "★ 拆分会挪动 <Picture N> 的编号（核心按接图顺序编号，不是按槽号），"
                            "所以节点会同步改写提示词里的标签 —— 报告里会写清改了什么。\n"
                            "★ 只有列投影/行投影都出现明确白缝、且每格都满足官方约束"
                            "（每边 ≥256、宽高比 0.4–2.5）的图才会被切；实拍图内容连成一片，"
                            "自然不会被误切。\n"
                            "⚠ append / replace 会改变提示词与参考图集合 → 进 segment_key，"
                            "已渲好的段会重渲。"),
                io.String.Input(
                    "ref_view_budget", display_name="参考 token 预算（0=不限）",
                    default="3000", optional=True, advanced=True,
                    extra_dict={"widgetType": "INT", "min": 0, "max": 100000, "step": 100},
                    tooltip="多视图拆分最多把参考 token 堆到多少（估算口径：进模型的实际"
                            "尺寸 ÷16 再 2×2 patch）。0 = 不限，只受 9 张上限约束。\n\n"
                            "参考 token 每一步采样都要一起算，在 8 GB 卡上这就是时间。"
                            "实测一格单视图约 520 token，整张拼贴约 500 token，视频本身"
                            "约 15k–23k token —— 默认 3000 大约允许「两到三个额外视角」，"
                            "超出预算的格会被丢掉并写进报告。\n\n"
                            "★ 只裁追加的视图，已接的槽永远保留。"),
                # ★ 参考锚定强度：核心未公开但**已接线**的 visual_cond_noise_aug
                #   （comfy/model_base.py:2282 → comfy/ldm/minimax/model.py:570）。
                #   它是"强化参考注入"里唯一**零 token 成本**的一颗：不动参考图的
                #   数量与尺寸，只动这些行进 Transformer 时掺多少噪声、标成哪个 timestep。
                io.String.Input(
                    "ref_anchor", display_name="参考锚定强度（空=默认）",
                    default="", optional=True, advanced=True,
                    extra_dict={"widgetType": "FLOAT", "min": 0.0, "max": 1.0,
                                "step": 0.05},
                    tooltip="参考行进模型时被标的「干净程度」，核心默认 0.999。\n\n"
                            "机制就两行（不是推测）：参考的 latent 行先做 "
                            "``r = a*r + (1-a)*noise``，再把它的 timestep 标成 ``a``。"
                            "a=1 → 不掺噪声、标成「完全干净」，模型把参考当**事实**；"
                            "a 调低 → 掺进 (1-a) 噪声并标成「还没去噪」，模型就敢自己"
                            "重画细节，参考退化成**草稿**。\n\n"
                            "怎么用：人物/场景对不上参考 → 往 1.0 推（0.999→1.0 只去掉 "
                            "0.1% 抖动，收益很小，别指望它换脸）；参考想锁死、画面动不"
                            "起来 → 往下拉到 0.9 附近松绑。\n"
                            "★ 留空 = 完全不写这个键，取图、采样与缓存键和旧版逐比特一致。\n"
                            "★ 本机**没做过 A/B 渲染对比**（一次对比 = 80 分钟），所以上面"
                            "讲的是机制和方向，不是实测收益。\n"
                            "⚠ 填上之后它就是像素级参数 → 进 segment_key，改数值会重渲。"),

            ],
            outputs=[
                io.String.Output(
                    "shots_json", display_name="分镜资产结果JSON（实际使用）"),
                H3Chain.Output("chain", display_name="chain"),
                io.Video.Output("video", display_name="成片"),
                io.Image.Output("timeline", display_name="时间线"),
                io.String.Output("progress", display_name="进度摘要"),
                io.String.Output("report", display_name="运行报告"),
                io.String.Output("pack_info", display_name="PACK信息",
                                 tooltip="JSON：项目 / 模式 / 总时长 / 段数 / "
                                         "画幅 + 每段时长 + 参考图槽位 + 画布对账。"),
            ],
        )

    @classmethod
    def validate_inputs(cls, **kwargs):
        # 验证阶段拿不到连线值，settings 是否为 None 只能由 execute 判断；
        # 但**控件里的数字**拿得到，这里在排队前就拦下会白烧显卡的输入。
        crf = kwargs.get("crf")
        if crf is not None:
            try:
                crf = float(crf)
            except (TypeError, ValueError):
                return "成片画质 CRF 必须是数字。"
            # ★ 值域随编码器变：x264/x265 的 CRF 到 51，SVT-AV1 到 63。写死 51
            #   会把"把 AV1 推到接近无损"这个正当用法在排队阶段就判死。
            try:
                codec = _coerce_out_codec(kwargs.get("out_codec"))
            except ValueError as exc:
                return str(exc)
            crf_max = 63.0 if codec == "av1" else 51.0
            if not 0.0 <= crf <= crf_max:
                return "成片画质 CRF 必须在 0–%d 之间（当前 %s，编码器 %s）。" % (
                    int(crf_max), crf, codec)
        if kwargs.get("ref_anchor") not in (None, ""):
            try:
                _coerce_ref_anchor(kwargs.get("ref_anchor"))
            except ValueError as exc:
                return str(exc)
        for key in ("av1_preset", "ref_view_budget", "ref_multiview"):
            value = kwargs.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue          # 后加控件在老工作流里是空串 = 用户没动过
            try:
                {"av1_preset": _coerce_av1_preset,
                 "ref_view_budget": _coerce_ref_view_budget,
                 "ref_multiview": _coerce_ref_multiview}[key](value)
            except ValueError as exc:
                return str(exc)
        gop = kwargs.get("h264_gop")
        if gop is not None:
            try:
                _coerce_h264_gop(gop)
            except ValueError as exc:
                # 带上字段名：ComfyUI 会把 validate_inputs 的返回值广播到
                # 每一个输入上，不带字段名时日志像 30 个控件全坏了。
                return str(exc)
        lo, hi = kwargs.get("min_shot_seconds"), kwargs.get("max_shot_seconds")
        if lo is not None and hi is not None:
            try:
                if float(lo) > float(hi):
                    return "最短镜头（%s 秒）不能大于最长镜头（%s 秒）。" % (lo, hi)
            except (TypeError, ValueError):
                pass
        # ── P0 排队前拦截：只拦确定错的输入，连线给 None 时一律放行 ────────
        raw_w, raw_h = kwargs.get("width"), kwargs.get("height")
        axes = {}
        for label, raw in (("输出宽度", raw_w), ("输出高度", raw_h)):
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return "%s必须是整数（0 = 跟随上游）。" % label
            if val < 0:
                return "%s不能为负数（当前 %d）。" % (label, val)
            axes[label] = val
        if len(axes) == 2 and (bool(axes["输出宽度"]) != bool(axes["输出高度"])):
            return ("输出宽度与高度要么都填正数，要么都留 0（跟随上游），"
                    "当前 width=%d, height=%d。" % (axes["输出宽度"], axes["输出高度"]))
        for key, label in (("repair_segment", "单段修复段号"),
                           ("max_shots", "最多渲染分镜")):
            raw = kwargs.get(key)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                continue
            try:
                val = int(raw)
            except (TypeError, ValueError):
                return "%s必须是整数（当前 %r）。" % (label, raw)
            if val < 0:
                return "%s不能为负数（当前 %d）。" % (label, val)
        raw_handoff = kwargs.get("handoff_seconds")
        if raw_handoff is not None and not (isinstance(raw_handoff, str) and not raw_handoff.strip()):
            try:
                hv = float(raw_handoff)
            except (TypeError, ValueError):
                return "回放衔接（秒）必须是数字（当前 %r）。" % raw_handoff
            if hv < 0.0:
                return "回放衔接（秒）不能为负数（当前 %s）。" % raw_handoff
        raw_run = kwargs.get("run_segments")
        if raw_run is not None and str(raw_run).strip():
            run_err = _validate_run_segments_syntax(raw_run)
            if run_err:
                return run_err
        return True

    @classmethod
    def execute(cls, *args, **kwargs):
        # ★ 2026-11-28（selfcheck P2）：set_phase(node_id, None) 原先只在
        #   **成功路径**的末尾调用 —— 渲染中途抛异常（OOM / 队列中断 / 某段
        #   质检崩）时，routes 的相位心跳会带着"条件编码 → 采样 → …"这个
        #   相位与一路增长的 elapsed **永远**广播下去，前端小马定格在采样中。
        #   finally 里清一次是幂等的：成功路径末尾本来就会清，这里只兜异常
        #   的底。_execute_body 里原路返回 / 抛出都不受影响。
        node_id = _node_id(cls)
        try:
            return cls._execute_body(*args, **kwargs)
        finally:
            try:
                routes_mod.set_phase(node_id, None)
            except Exception:                              # pragma: no cover
                pass

    @classmethod
    def _execute_body(cls, source=SOURCE_JSON, settings=None, shots_json="", video=None,
                      video_path="", global_prompt="", prompt_lines="",
                      sensitivity="medium", min_shot_seconds=1.0,
                      max_shot_seconds=15.0,
                      fallback_prompt="保持画面内容与镜头运动连贯", chain_state=None,
                      session_name="", max_shots=0,
                      handoff_seconds=1.625, resume=True, duration_is_new_content=True,
                      unload_every=2, crf=10.0, stabilize=0.0,
                      build_timeline=True, export_segments=False, ref_images=None,
                      ref_image_size=REF_SIZE_MATCH, pack_info="",
                      ref_classify="", repair_segment=0, run_segments="",
                      refine=None, face_refine=None, seg_cache_codec="h264",
                      width=0, height=0, h264_gop=24, h264_bframes=False,
                      out_codec="h264", av1_preset=6, ref_multiview="off",
                      ref_view_budget=3000, ref_anchor=None):
        mode = _source_mode(source)
        node_id = _node_id(cls)

        if not settings:
            raise ValueError("settings 未连接：请把 H3 链路设置 的 "
                             "H3_SETTINGS 接到 settings 口。")
        # Every input is optional now (see the note in define_schema), so an
        # older or hand-edited workflow can hand us None. Fall back to the
        # documented default instead of crashing on float(None).
        sensitivity = sensitivity or "medium"
        if min_shot_seconds is None:
            min_shot_seconds = DEFAULT_MIN_SHOT_SECONDS
        if max_shot_seconds is None:
            max_shot_seconds = DEFAULT_MAX_SHOT_SECONDS
        if max_shots is None:
            max_shots = 0
        if handoff_seconds is None:
            handoff_seconds = 1.625
        if crf is None:
            crf = 10.0
        if stabilize is None:
            stabilize = 0.0
        # 0 由 video_io 解释成 libx264 的 keyint=250；None / 空串（老工作流
        # 在这个后加控件的位置存的是 ""）都走默认 24，即抗花屏路径。
        h264_gop = _coerce_h264_gop(h264_gop)
        h264_bframes = bool(h264_bframes)
        # ★ 四个新控件全部容错：它们是**后加的**，老工作流在这些位置存的是空串，
        #   而 int('') 会在节点执行前把整个 H3Director 判为无效（h264_gop 踩过一次，
        #   见 tests/test_h264_encoding.py 第 ⑤ 组）。
        out_codec = _coerce_out_codec(out_codec)
        av1_preset = _coerce_av1_preset(av1_preset)
        ref_multiview = _coerce_ref_multiview(ref_multiview)
        ref_view_budget = _coerce_ref_view_budget(ref_view_budget)
        codec_name = OUT_CODEC_ENCODERS[out_codec]
        ref_anchor = _coerce_ref_anchor(ref_anchor)
        ref_image_size = ref_image_size or REF_SIZE_MATCH

        # 1. Resolve the shot list --------------------------------------------
        _phase_text(cls, "%s：%s" % (_PHASE_LABELS["plan"], "解析剧本"))
        if mode == "video":
            asset, split_meta = _split_source_video(
                video, video_path, session_name, sensitivity,
                min_shot_seconds, max_shot_seconds, fallback_prompt,
                global_prompt, prompt_lines)
            _phase_text(cls, "%s：切出 %d 个镜头"
                        % (_PHASE_LABELS["plan"], len(asset["shots_info"])))
        else:
            asset = _clean_shot_json(shots_json)
            split_meta = None

        # The global-prompt widget wins over whatever the JSON carried: it is
        # the one knob people reach for when they want to restyle a whole take.
        text_global = str(global_prompt or "").strip()
        if text_global:
            block = asset.get("global")
            block = dict(block) if isinstance(block, dict) else {}
            block["global_prompt"] = text_global
            asset["global"] = block

        shots = [s for s in (asset.get("shots_info") or []) if isinstance(s, dict)]
        limit = int(max_shots or 0)
        if limit > 0:
            shots = shots[:limit]
        if not shots:
            hint = ("把源视频接到 video（或在 video_path 填路径）"
                    if mode == "video" else
                    "把分镜资产结果JSON 接到 shots_json，或把「剧本来源」"
                    "切成「源视频自动切分」")
            raise ValueError("没有可渲染的分镜。%s" % hint)
        asset = dict(asset, shots_info=shots)

        sess_name = _session_name_from(asset, session_name)
        # 剧本名（落盘第一层）。控件没处填，取分镜 JSON 的 script_name / project：
        # PACK 解析器把头部 Project 原样写在那里，所以中文片名直接成了文件夹名。
        script_name = _script_name_from(asset)
        # ★ 输出规格收口（2026-10-18）：以前这里是 `_settings_for_script`，它会
        #   **无条件**用源视频的宽高覆盖 settings —— 用户在上游 ResolutionSelector
        #   选什么都不生效，报告里只有一句「跟随源视频」。现在由 `_resolve_canvas`
        #   按「导演节点 > 源视频 > H3 链路设置」裁决，并把裁决结果与 32 对齐写进
        #   canvas_notes。Director 控件留 0 时行为与以前逐比特一致。
        settings, canvas_notes = _resolve_canvas(settings or {}, width, height,
                                                 asset)
        # The session name is a director decision, not a graph-topology one:
        # H3RenderSegmentNode reads settings["session_name"] when chain_state is
        # None, so the widget only takes effect if it lands here.
        # ★ 上下游会话名对账（2026-09-26）：包里有**两个**同名控件 ——
        #   H3 链路设置 的 session_name，与 H3 分镜提示词 PACK 的 session_name。
        #   真正生效的是 PACK 那一个：解析器把名字写进 shots_json，Director 从
        #   JSON 里读（`_session_name_from` 的 fallback 参数恒为空，因为 H3Director
        #   自己不暴露 session_name 控件）。实测三个名字互不相同
        #   （Chain Settings=h3_3070_5shot_v2、PACK 控件=…_v10_iter5、
        #   实际落盘=…_v10_iter6）却全程静默 —— 用户会以为改 Chain Settings 就能
        #   换会话，结果断点续渲照样接在 PACK 那个目录上。分歧必须说出来。
        _declared_session = str((settings or {}).get("session_name") or "").strip()
        _declared_script = str((settings or {}).get("script_name") or "").strip()
        # 目录**在这里算一次**，算完把定下来的两个名字并回 settings：渲染节点、
        # 修复分支、时间线行随后都从 settings 重建 Session，各自再算一遍就可能
        # 挑到不同的自动版本号（r2 / r3 各写一半段，链条断在半路）。
        # fresh = 「复用」关掉 —— 那时候同一部剧本要翻开新的一页，而不是把上一版
        # 的产出就地覆盖掉；复用开着则正相反，必须落回已有那一版，否则整条重渲。
        _dir, _script_eff, _sess_eff = session_mod.resolve_session_dir(
            sess_name, script=script_name or _declared_script,
            fresh=not bool(resume))
        settings = dict(settings, session_name=_sess_eff,
                        script_name=_script_eff, _ref_vae_cache={})
        # 无损段缓存开关：从控件并进 settings，由渲染/修复节点在每次 save_clip 时读。
        # ★ **故意不进** session.segment_key 的 payload（见 frames_cache.enabled_for）：
        #   这个开关不改变一段的**内容**，只改变它落盘的精度。并进 payload 会让所有
        #   既有会话在升级后凭空全量重渲 —— 那是三十五分钟显卡为一行配置买单。
        #   老工作流没有这个键 ⇒ 落到 "h264"，与开关存在前的行为逐比特一致。
        settings = dict(settings, seg_cache_codec=(seg_cache_codec or "h264"))
        # ★ 只有用户真的填了才写这个键：它是**像素级**参数（进 segment_key），无条件
        #   写入会让每个既有会话在升级后全量重渲（同 handoff_remask 那条教训）。
        if ref_anchor is not None:
            settings = dict(settings, visual_cond_aug=ref_anchor)
        session_name_note = ""
        # 仅当「H3 链路设置」显式填写了非占位会话名时才做一致性对账；
        # 留空或占位（如 auto / PROJECT_NAME_FIX3）交由 PACK 自动推导，不误报不一致。
        if (_declared_session
                and not session_mod.is_placeholder_session(_declared_session)):
            _declared = session_mod.derive_session_name(
                script_name or _declared_script, _declared_session)
            _wanted = session_mod.sanitize(sess_name) if str(sess_name).strip() else ""
            if _declared and _wanted and _declared != _wanted:
                session_name_note = (
                    "会话名不一致：H3 链路设置 写的是「%s」，本次实际使用「%s」"
                    "（取自 PACK 头部 Project / 分镜 JSON 的 session_name）。"
                    "面板解析后会自动把统一名字「<剧本名>_vN」同步到链路设置。"
                    % (_declared_session, _wanted))
                log("%s", session_name_note)
        # 二采精修（外接 H3 二采精修）。只在**接了并且给了噪声表**时才并进
        # settings —— 不并的话 segment_key 的 payload 与旧版字节一致，既有会话
        # 不会因为多了这个功能而全量重渲；并了之后改任何二采参数都会正确重渲。
        # 二采发生在每段一采之后、解码之前，所以段间锚点与成片同源（见
        # engine.render_segment）——接缝不会出现画质跳变。
        if isinstance(refine, dict) and (
                refine.get("sigmas") is not None
                or (refine.get("refine_mode") == "selflift"
                    and refine.get("latent_upscale_model") is not None)
                or (refine.get("latent_upscale_model") is not None
                    and int(refine.get("upscale_width") or 0) > 0
                    and int(refine.get("upscale_height") or 0) > 0)):
            settings = dict(settings, refine=refine)
        # 同 refine 的规则：只在「真的接了且给了 sigmas」时才并进 settings。
        # 没接 / 接了没给噪声表 -> settings 里没有 face_refine 这个键，
        # apply_face_refine 直接原样返回，缓存键也一字不变。
        if isinstance(face_refine, dict) and face_refine.get("sigmas") is not None:
            settings = dict(settings, face_refine=face_refine)

        # PACK 模块的数据源。接了「H3 分镜提示词 PACK」的 pack_info 就用它的
        # （那是真从 PACK 文本里解析出来的）；没接就退化成一个只带段数的壳，
        # 面板照样能显示，只是头部五项为空。
        info = _load_pack_info(pack_info, asset, settings)

        # Append mode: everything downstream continues the session we were handed.
        chain = chain_state
        start_index = int(chain["index"]) + 1 if chain else 0

        # 2. Planning state (also the source of the report) -------------------
        # Reference images are fitted once, up front: every shot that uses them
        # then picks from the same processed pool, so the cache key sees exactly
        # the tensors that will be rendered.
        # ★ 稀疏槽位字典：键 = <Picture N> 的 N，**不压实**。
        # 旧写法是 ordered_autogrow() 丢掉空口后压成 list，再按 pool[index-1]
        # 取图 —— 接了 0,1,2,3,6 时 pool[4] 其实是 ref_image_6 那张，<Picture 5>
        # 会错拿它，后面几张整体绑错槽位、人物直接换脸。
        # 连续接满时两者取图结果完全一致，缓存键不受影响。
        raw_slots = ref_images_mod.collect_slots(ref_images)
        warnings = []
        if out_codec == "av1" and str(seg_cache_codec or "h264").lower() != "ffv1":
            # ★ 这条耦合必须出声，否则「切了 AV1 却没拿到 10-bit 的好处」完全静默：
            #   段缓存留 h264 时，拼接读的是 **8-bit 4:2:0 的段 mp4**，亮度已经量化过
            #   一轮；成片再怎么 10-bit 编码，也只是把 8-bit 的台阶搬进更大的码字空间。
            #   实测（49 帧真实素材，同一份 16-bit 输入）：AV1 10-bit crf14 = 1.16 MB /
            #   PSNR 43.68，x264 8-bit crf14 = 2.06 MB / 53.98 —— 换成 16-bit 输入口径
            #   后两者不在同一基准上，但「段缓存必须是无损，10-bit 才有意义」这条是
            #   像素流决定的，不是编码器参数。
            warnings.append(
                "交付编码器选了 av1，但段缓存像素仍是 h264 —— 拼接会先解 8-bit 的段 "
                "mp4 再编 10-bit AV1，**10-bit 的暗部收益被段缓存那一代量化吃掉了**。"
                "把「段缓存像素」设成 ffv1（额外写一份无损边车；不进 segment_key，"
                "不会让已渲好的段重渲，但只对本次真重渲的段生效）才吃得到。")
        settings, _ref_auto_note = _resolve_ref_image_size(ref_image_size, settings)
        if _ref_auto_note:
            warnings.append(_ref_auto_note)
            log("%s", _ref_auto_note)
        _ref_conflict = _ref_size_conflict_note(ref_image_size, settings)
        if _ref_conflict:
            warnings.append(_ref_conflict)
        if session_name_note:
            warnings.append(session_name_note)
        _arrest_note = _drift_arrest_note(settings)
        if _arrest_note:
            warnings.append(_arrest_note)
        if split_meta:
            warnings.extend(split_meta.get("warnings") or [])
        plans = _plan_script_shots(
            asset, shots, handoff_seconds, duration_is_new_content, start_index)
        # 每段的**镜头**标签（不是段标签）：面板事件与开工报告共用一份，见 _shot_labels。
        labels = _shot_labels(plans)
        for index, item in enumerate(plans):
            _plan_warnings(item, index, len(plans), handoff_seconds, warnings)
        # ★ F9（2026-12-05）：「最短/最长镜头」只在源视频切分里参与合并/再切，
        #   分镜JSON 模式一个字都不起作用，却照样被 validate_inputs 校验 —— 用户
        #   改了数字、跑了渲染、段长没变，报告里一句解释都没有。这里把"不生效"
        #   说出来，并且只在**真的会误导人**时说话：要么用户动过这两个旋钮，要么
        #   JSON 里确有镜头落在他自己声明的区间外（后者是段长问题的实际症状）。
        if mode != "video":
            _note = _shot_range_note(mode, plans, min_shot_seconds,
                                     max_shot_seconds)
            if _note:
                warnings.append(_note)
        # ★ 段间回放口径必须自洽（2026-12-01）：第 N 段开头钉的锚，就是第 N-1 段
        #   结尾切出去的那条尾巴 —— 两者是**同一个数**。分镜可以各自写
        #   ``replay_in`` / ``tail_out``（PACK 允许），一旦写成不同的值，本段的
        #   生成预算（gen = 新增 + 回放）与真实被钉住的帧数就对不上：要么白多生成
        #   一截，要么有一截新内容被钉住的回放吃掉，而**报告上一切正常**。
        #   这里只报，不改 —— 改哪一边都是替用户改剧本。
        for index in range(1, len(plans)):
            # 硬切段按定义没有回放（replay_in 恒 0），上一段留下的尾巴本来
            # 就不被使用；"0 != 39"不是配置错误，不该报一条把人往反方向引的
            # 警告。
            if plans[index]["shot"].get("hard_cut"):
                continue
            prev_plan = plans[index - 1]["plan"]
            this_plan = plans[index]["plan"]
            if "replay_frames" not in this_plan or "tail_frames" not in prev_plan:
                continue
            prev_tail = int(prev_plan["tail_frames"])
            this_replay = int(this_plan["replay_frames"])
            if prev_tail != this_replay:
                warnings.append(
                    "分镜 %d 的回放 %d 帧与分镜 %d 的尾巴 %d 帧不一致 —— 第 %d 段"
                    "开头钉住的正是上一段切出来的那条尾巴，两个数必须相等。"
                    "按剧本里的 replay_in / tail_out 改成一个值（通常都留空，"
                    "跟随「回放衔接」）。"
                    % (index + 1, this_replay, index, prev_tail, index + 1))
        if len(raw_slots) > MAX_REFERENCE_IMAGES:
            # collect_slots 已经按槽号裁到 9 了，这里只是兜底提示。
            warnings.append("参考图接了 %d 张，超过 H3 上限 %d 张，多余的会被忽略"
                            % (len(raw_slots), MAX_REFERENCE_IMAGES))
        # 画布宽高比：核心的 adapt_canvas 什么都收，H3 却只在 1:4–4:1 训练过。
        canvas_range_note = _canvas_range_note(settings)
        if canvas_range_note:
            warnings.append(canvas_range_note)
        pool_labels = _pool_labels(raw_slots, ref_classify)
        _mode_note = _ref_classify_mode_note(ref_classify, raw_slots)
        if _mode_note:
            warnings.append(_mode_note)
        # ★ 剧本声明的 <Picture N> 角色 ↔ 实际接进来的图（2026-12-04 实测槽 3/4
        #   接反）。必须放在 ``_prepare_ref_images`` **之前**：那张图一旦被预缩放，
        #   统计量就跟着变了；这里要的是用户接进来的**原图**。
        warnings.extend(_ref_role_notes(raw_slots, info, labels=pool_labels))
        # ★ 剧本 vs「参考图分类」的 kind 双向对账（2026-12-24 v15：两份输入正好互换，
        #   上面那条一个都没报——它只看图，不看作者填的 kind）。同样只报不改。
        warnings.extend(_ref_classify_role_notes(
            ref_classify, info, raw_slots=raw_slots, labels=pool_labels))
        # ★ 剧本把整镜的「光 / 色」交给了某张参考图（2026-12-12 实测：人物肤色被
        #   场景色带走）。同样只报不改 —— 改剧本是作者的事，节点不替作者创作。
        warnings.extend(_colour_authority_notes(
            plans, labels, info, raw_slots=raw_slots, settings=settings))
        ref_pool, ref_rows = _prepare_ref_images(
            raw_slots, ref_image_size, settings, labels=pool_labels,
            warnings=warnings, multiview=ref_multiview)
        # ★ 拆分必须吃**未经 _fit_ref_image 缩放**的 raw_slots：先在池子里把整张
        #   压到 992×512 再切，每格只剩 330×512，×3.1 的有效像素收益就没了。
        ref_views = (_split_ref_views(raw_slots)
                     if ref_multiview in ("append", "replace") else {})
        if ref_multiview in ("append", "replace"):
            split_note = "、".join(
                "槽%d→%d格" % (slot, len(cells)) for slot, cells in sorted(ref_views.items()))
            log("多视图拆分=%s：%s", ref_multiview,
                split_note or "没检出可拆的拼贴（没有明确的白色缝，或格子不满足"
                             "每边≥256 / 宽高比 0.4–2.5）")
            if not ref_views:
                warnings.append(
                    "多视图拆分已开，但接进来的参考图里没有检出拼贴 —— 每图的内容在"
                    "行列投影上都连成一片（或切出的格子不满足官方每边 ≥256、宽高比 "
                    "0.4–2.5）→ 本次全部按整张注入。")
        # ref_pool 现在是 dict，必须遍历 values()；写成 `for t in ref_pool`
        # 只会拿到槽号（int），pool_ids 就全错了。
        pool_ids = {id(t) for t in ref_pool.values()}
        ref_seen = {(r["orig"], r["new"]) for r in ref_rows}

        # 参考图对账：提示词要 N 张、实际接了几张，差一张就会有人物换脸。
        info = _check_ref_slots(info, shots, raw_slots, warnings)
        # 稀疏方法读的是模型 patcher 上的回调，不看面板 —— 面板上根本没有这一项。
        sparse_note = sparse_method_note((settings or {}).get("model"))
        if sparse_note:
            warnings.append(sparse_note)
        info["sparse_note"] = sparse_note
        _emit_start_warnings(info, warnings)

        # ★ 段数账一律按 ``len(plans)`` 算，不按 ``len(shots)``：12-11 拆段让两者不等，
        #   12-12 起一镜一段又相等了 —— 但账本口径不变，因为下面的进度条
        #   ``ProgressBar(total)``、``segment_start index=index+1``（index 是 plans 下标）、
        #   会话全局段号 → 本批段号的 ``_rebase_disk_progress``、以及「选择渲染段」
        #   ``_parse_run_segments(text, total)`` 的**上界**都以段为准。哪天段数又不等于
        #   镜数，拿镜头数当段数就会让超出的那一段永远选不到（填 6 被判"没有落在
        #   1..5 之内"），而「跳过 N 段」会少数一个。
        total = len(plans)
        rows = []

        # A5 选择性渲染：解析 run_segments（"1,3,5-7"）→ 段号集合；空/非法=全部。
        # run_set 为 None 表示走原逻辑（resume 由控件决定）；非 None 表示选择性模式，
        # 选中段强制重渲、未选中段走缓存复用（复用现有 resume 缓存机制与首尾锚定）。
        if run_segments is None:
            run_segments = ""
        run_set = _parse_run_segments(run_segments, total)
        # ★ 2026-12-03：写了值却一个合法段都没解析出来（如 5 段会话填 "7"），
        #   以前静默退化成"整条渲染"—— 本想省 30 分钟，结果白烧一小时。
        #   空串仍是"全部"；非空且无效必须报错。
        if run_set is None and str(run_segments).strip():
            raise ValueError(
                "选择渲染段 %r 没有落在 1..%d 之内。留空表示全部；"
                "多段用逗号或区间，如 \"1,3,5-7\"。" % (run_segments, total))
        run_mode = run_set is not None
        # 连续分镜首尾锚定耦合：后段开头是前段尾帧的回放，所以"重渲第 N 段"
        # 物理上必然要求 N 之后所有段一起重渲。实际重渲区间因此是
        # [最早选中段, 结尾]，而不是字面上的那几个孤立段号 —— 否则后面的段
        # 会复用基于旧第 N 段的陈旧缓存，接缝直接跳变。
        # (run_from 已废弃：2026-09-19 起「选择渲染段」走双端锚定，逐段只渲选中段，
        #  不再需要「最早选中段」这个下界。接线仍在，只是不再参与判定。)

        # ★ 开工先自报口径。这一行是用户**唯一**能确认「开关到底生效没有」的依据：
        #   unload_every 是可选 widget，老工作流不带这个键时会静默落到 schema 默认值，
        #   日志里不写出来就只能靠猜 —— 2026-09-19 正因缺这一行白查了一整轮。
        #   同时把每段判决也打出来（见 H3RenderSegmentNode.execute），
        #   于是日志里能直接数出「留卸留卸」的节奏。
        _every_n = unload_every_int(unload_every)
        log("unload_every=%d（%s）；本次共 %d 段", _every_n,
            "从不卸载" if _every_n <= 0
            else ("每段都卸" if _every_n == 1 else "每 %d 段卸一次" % _every_n),
            total)

        # 先按磁盘 reconcile 一下，磁盘上已渲好的段数随 plan 一起广播出去。
        # 不带 done_count 的话前端在收到 plan 事件时只能把 doneSet 清零，
        # 进度条瞬间从「已渲 4/6」掉回「已渲 0/6」，要等后续段渲完才会爬回
        # 正确数字（且最终数字还少 4，因为被清掉的 4 段永远不会被加回来）。
        sess = chain["sess_obj"] if chain else session_mod.Session.from_settings(settings)
        manifest = sess.load() if resume else None
        recovered = 0
        if resume:
            manifest = sess.reconcile(manifest)
            recovered = int((manifest or {}).get("recovered") or 0)
            if recovered:
                log("resume: %s 磁盘上发现 %d 段 manifest 未记录的已完成分镜，已补齐记录（待缓存键与渲染身份核验）",
                    sess.name, recovered)
                # ★ 2026-12-24：补齐结果当场落盘。以前只留在局部变量里，而循环里
                #   每段的 execute_prepared 都重新 ``sess.load()`` —— 读回的仍是旧
                #   manifest（缺这些记录），于是每一段都再 reconcile 一次、把同一批
                #   已补齐的段再 OCR 一遍。12-24 现场同一批扫了 8 遍（每遍 ~90 s），
                #   渲染前干等 11 分钟、GPU 全程 P8/3W。写盘后节点侧 load() 直接
                #   看到补齐记录（含 OCR 判决），不再重扫。
                sess.save(manifest.get("segments") or [],
                          extra={k: v for k, v in manifest.items()
                                 if k not in ("version", "session", "segments")})
        # 用磁盘上真实存在的「从 seg_01 起连续」的段数，而不是 manifest 的
        # 记录条数。两者会不一致：manifest 有记录但文件被删、或文件在但记录
        # 没补上。用记录条数会让面板的「已渲 X/Y」显示成磁盘上并不存在的数。
        # disk_segments() 与 /h3/session 的 done 口径一致（都只数连续段）。
        done_count = sess.disk_segments()
        # 真实存在的段号列表（含中间缺段时后面的孤立段）。前端拿它建 doneSet，
        # 就跟 /h3/session 的 segments 口径一致了 —— 否则「面板刷新」和
        # 「plan 广播」两条路算出来的「已渲 X/Y」会不一致，进度条跳变。
        done_indices = sess.disk_segment_indices()

        # ★★ 段号口径换算：上面两个都是**会话全局**段号（seg_NN.mp4 里的 NN），
        #    而面板的时间线画的是**本批次**的分镜（1..total）。追加模式
        #    （chain_state 接着一个已有会话）下两者差一个 start_index 的偏移。
        #    换算逻辑见 _rebase_disk_progress（抽成纯函数以便单元测试）。
        done_indices, done_count = _rebase_disk_progress(
            done_indices, done_count, start_index, total)

        # 时间线模块：先广播一次"要渲几段、每段多长"，前端把格子铺好，
        # 之后每段开始/结束再各广播一次，当前段高亮 + 小马起跑。
        routes_mod.emit_progress(
            node_id, event="plan", total=total, session=sess_name,
            done_count=done_count, done_indices=done_indices,
            recovered=recovered,
            segments=[{"id": labels[i],
                       "duration": item.get("seconds"),
                       "ref_images": ((item.get("shot") or {})
                                      .get("ref_images") or [])}
                      for i, item in enumerate(plans)])

        # ---- 修复 / 选择性重渲模式：跳过整条循环，只重渲指定段 ----
        # 两个入口共用同一条通道：
        #   repair_segment = N     只修第 N 段（老行为）
        #   run_segments = "1,3"   只重渲第 1、3 段（2026-09-19 起，任意挑几段）
        # 都走 H3RepairSegmentNode 的**首尾双端锚定**：段首钉住上一段的 handoff，
        # 段尾钉住下一段已经在用的那一帧。所以没被选中的段一个都不用动，也就不存在
        # 「重渲第 N 段必然连累其后所有段」的接缝问题 —— 这正是不再退化成
        # 「从最早选中段渲到结尾」的依据（老口径见 git 历史与 README 的说明）。
        # 互斥：两者同时设时单段修复优先。越界/空 = 走下方整条渲染。
        try:
            _repair_no = int(repair_segment or 0)
        except (TypeError, ValueError):
            raise ValueError("修复段号必须是 0（不修复）或 1..%d 的整数。"
                             % total)
        if _repair_no and not 1 <= _repair_no <= total:
            raise ValueError(
                "修复段号 %d 超出范围：本会话只有 %d 段。0 表示不修复。"
                % (_repair_no, total))
        repair_mode = bool(_repair_no)
        if repair_mode:
            repair_indices = [int(repair_segment) - 1]
        elif run_mode:
            repair_indices = sorted(i - 1 for i in run_set)
        else:
            repair_indices = None

        if repair_indices is not None:
            chain, rows, cumulative = _run_repair_segments(
                repair_indices=repair_indices, repair_mode=repair_mode,
                run_mode=run_mode, plans=plans, asset=asset, ref_pool=ref_pool,
                settings=settings, ref_image_size=ref_image_size,
                warnings=warnings, ref_rows=ref_rows, ref_seen=ref_seen,
                pool_ids=pool_ids, start_index=start_index,
                ref_views=ref_views, ref_view_budget=ref_view_budget,
                ref_multiview=ref_multiview, chain=chain,
                chain_state=chain_state, total=total, labels=labels,
                node_id=node_id, sess_name=sess_name, unload_every=unload_every,
            )

        header = [
            "H3 导演运行报告",
            "会话   %s" % sess.name,
            "目录   %s" % sess.dir,
            "来源   %s" % ("源视频自动切分" if mode == "video" else "分镜JSON"),
        ]
        # ★ 画布来源必须写出来（2026-10-18）：`_resolve_canvas` 早就算好了
        #   canvas_origin / canvas_notes，但以前只赋值、没人消费 —— 用户没法从
        #   报告里确认「导演节点到底有没有赢」，只能靠成片像素反推。
        #   同时修掉一句假话：源视频模式原本硬写「（跟随源视频）」，导演节点
        #   覆盖时这句话是错的，会把人往错的方向引。
        _canvas_w = int(settings.get("width") or 0)
        _canvas_h = int(settings.get("height") or 0)
        _canvas_src = {
            "导演节点": "导演节点指定，压过上游",
            "源视频": "跟随源视频",
            "H3 链路设置": "跟随 H3 链路设置",
        }.get(str(settings.get("canvas_origin") or ""), "来源未标注")
        if split_meta is not None:
            header.append("源片   %s" % split_meta["path"])
            header.append("切分   %s · %.2ffps · %d 帧 → %d 个镜头"
                          % (split_meta["method"], split_meta["fps"],
                             split_meta["total_frames"], len(shots)))
            header.append("分辨率 %d x %d（%s）" % (_canvas_w, _canvas_h, _canvas_src))
        else:
            header.append("分辨率 %d x %d @ %dfps（%s）"
                          % (_canvas_w, _canvas_h, FPS, _canvas_src))
        for _note in canvas_notes:
            header.append("画布   %s" % _note)
        header.append("模式   %s" % ("续接会话：已有 %d 段，本次从第 %d 段开始"
                                     % (start_index, start_index + 1) if chain
                                     else "新建会话"))
        if recovered:
            header.append("断点   磁盘上另有 %d 段 manifest 未记录，已判定为已完成并复用"
                          % recovered)
        header.append("口径   duration = %s" % ("新增时长（生成时自动 +handoff）"
                                                if duration_is_new_content
                                                else "生成长度"))
        if run_mode:
            # 2026-09-19 起「选择渲染段」是真的只渲选中段（逐段双端锚定），
            # 不再是「从最早选中段渲到结尾」——文案必须跟着改，否则报告自相矛盾。
            header.append(
                "选择渲染 只重渲第 %s 段（双端锚定）· 其余 %d 段原样复用磁盘缓存"
                % (",".join(str(i) for i in sorted(run_set)), total - len(run_set)))
        # 回放帧必须和实际生成用同一个方向：向上对齐。用 guide_length（向下）
        # 会把 1.6s(38 帧) 显示成 22 帧(0.917s)，跟报告正文里的 39 帧对不上。
        header.append("回放   %.3fs → %d 帧" % (float(handoff_seconds),
                                                guide_length_up(seconds_to_frames(handoff_seconds))))
        if ref_pool:
            resized = sum(1 for r in ref_rows if r["changed"])
            shows_eff = any(r.get("eff") and r["eff"] != r["new"] for r in ref_rows)
            header.append("参考图 %d 张 · 尺寸 %s%s%s"
                          % (len(ref_pool), ref_image_size,
                             _ref_size_note(ref_image_size, settings, shows_eff),
                             " · 已缩放 %d 张" % resized if resized else " · 无需缩放"))
        # 二采进报告：它改变的是成片本身，报告里不说就等于让用户去猜画质从哪来。
        if isinstance(settings.get("refine"), dict):
            _ref = settings["refine"]
            _up_note = ""
            if _ref.get("refine_mode") == "selflift" and _ref.get("latent_upscale_model") is not None:
                from .core.refine_spec import resolve_selflift_plan
                _sigs = settings.get("sigmas")
                _n_steps = max(0, len(_sigs) - 1) if _sigs is not None and hasattr(_sigs, "__len__") else 0
                _sl_plan = None
                try:
                    _sl_plan = resolve_selflift_plan(
                        _ref, settings.get("width"), settings.get("height"), _n_steps)
                except ValueError:
                    _sl_plan = None
                if _sl_plan is not None:
                    header.append(
                        "二采   SelfLift 渐进升分 · %d×%d (%d步) → 3D Lift → %d×%d (%d步) · 分块 %s"
                        % (_sl_plan["low_w"], _sl_plan["low_h"], _sl_plan["transition_step"],
                           _sl_plan["target_w"], _sl_plan["target_h"], _sl_plan["high_steps"],
                           _sl_plan["tiling"]))
                else:
                    header.append(
                        "二采   SelfLift 渐进升分 · 比例 %.3f · 低分步数 %d · 分块 %s"
                        % (float(_ref.get("selflift_lowres_scale") or 0.625),
                           int(_ref.get("selflift_transition_step") or 6),
                           str(_ref.get("selflift_highres_tiling") or "auto")))
            else:
                if (_ref.get("latent_upscale_model") is not None
                        and int(_ref.get("upscale_width") or 0) > 0
                        and int(_ref.get("upscale_height") or 0) > 0):
                    _up_note = " · 放大 %dx%d" % (
                        int(_ref["upscale_width"]), int(_ref["upscale_height"]))
                if _ref.get("sigmas") is not None:
                    header.append("二采   %d 遍 · %s · %s%s"
                                  % (int(_ref.get("passes") or 1),
                                     "跟随一采模型" if _ref.get("model") is None else "二采模型",
                                     _ref.get("seed_mode") or "跟随一采",
                                     _up_note))
                elif _up_note:
                    header.append("二采   仅 3D 潜空间放大%s" % _up_note)
        # 修脸同样进报告：它改的是成片像素，而且「检测到脸才修」—— 报告里不说，
        # 用户看到一部分段被修了、一部分没修，只会以为是 bug。
        if isinstance(settings.get("face_refine"), dict):
            _fr = settings["face_refine"]
            header.append("修脸   %s · %s · 阈值 %.2f · %s"
                          % (_fr.get("detector") or "?",
                             _fr.get("paste_region") or "face_only",
                             float(_fr.get("confidence") or 0.0),
                             "接缝淡出" if str(_fr.get("seam_fade")) != "关闭"
                             else "整段修（接缝可能跳）"))

        if repair_indices is None:
            cumulative = 0.0
        # ★ 本次整条渲染里，有几段是**复用磁盘缓存**、几段是**真烧了显卡**
        #   （2026-09-20 第 44 轮）。以前只有日志里零星的 `-- reusing` 能看出来，
        #   面板完全不知道 —— 用户报「断点渲染没从已有的继续渲染」时，
    #   没有任何一处能回答"到底复用了没有"。现在随 finish 事件一起下发。
        reused_count = (total - len(repair_indices)) if repair_indices is not None else 0
        rendered_count = len(repair_indices) if repair_indices is not None else 0
        pbar = comfy.utils.ProgressBar(total, node_id=node_id)

        # ★ 2026-12-12（第 13 轮）：迭代对象必须是 ``plans``，不是 ``shots``。
        #   那时拆段让 len(plans) > len(shots)（5 镜渲出 6 段），按 shots 跑循环、
        #   按 plans 取下标，plans 的**尾部**永远不会被渲 —— v2 实测 6 段计划只渲了
        #   5 段，S05 整段静默消失，成片以 S04 的续片收尾。这正是 _shot_labels 注释里
        #   "同一件事两份账" 的第五次，只是这次丢的是整段内容。12-12 之后一镜一段，
        #   两者长度相等，但段数不该再由镜数推出来 —— 口径留在 plans 上。
        for index, item in enumerate(plans):
            if repair_indices is not None:
                break   # 修复 / 选择性重渲已在上面逐段处理完，跳过整条循环
            _throw_if_interrupted()
            shot_no = start_index + index + 1
            shot = item["shot"]
            plan = item["plan"]
            images = _prepare_shot_images(
                asset, item, ref_pool, settings, ref_image_size,
                warnings, ref_rows, ref_seen, pool_ids, shot_no,
                ref_views=ref_views, ref_view_budget=ref_view_budget,
                ref_view_mode=ref_multiview)
            cumulative = item["cumulative"]
            task = _infer_task(images)
            segment = prepared_segment(item["prompt"], images, plan)

            # 2026-09-19：run_mode（选择渲染段）已经在上方走**双端锚定**逐段处理完，
            # 走到这里时 repair_indices 必为 None —— 也就是只剩下“整条渲染”这一种
            # 情况，所以 resume_eff 直接按整条渲染取值。
            # 以前这里是「从最早选中段起重渲、之前复用缓存」的旧口径（selected /
            # run_from），那段逻辑会让 "1,3" 退化成 1→结尾，现已废弃
            # （见 repair_indices 分支的注释）。
            resume_eff = bool(resume)
            started = time.time()
            # ★ 断点续渲的"为什么没复用"要说清楚（2026-09-20 第 44 轮）。
            #   渲染节点内部才知道缓存到底命中没有，而它只在**命中**时打
            #   `-- reusing seg_NN.mp4`；没命中时日志里只有一行普通的
            #   `segment N: ...`，用户完全看不出"为什么这一段没被复用"。
            #   这里在开渲之前，用**已经记录在 manifest 里的事实**做一次结构化对账：
            #   段长 / 回放帧 / 种子 / 提示词，任何一项与本次规划不同，就说明
            #   入参变了、缓存键必然不同。**只报已证实的差异，不猜哈希。**
            # ★ 2026-12-05：只在该续渲时才问。resume 关掉时 manifest 压根没加载，
            #   ``_why_not_reused`` 会一路走到"磁盘上没有 seg_NN.mp4"，于是每段都打
            #   一行「本次不复用 —— 磁盘上没有 …」—— 用户没开续渲，却被告知每段
            #   "没复用"，读起来像是缓存坏了。
            _resume_note = (_why_not_reused(
                sess, manifest, start_index + index, plan, item["prompt"],
                _resolve_seed(settings, {"seed": 0}, start_index + index),
                vae=settings.get("vae"))
                if resume_eff else None)
            if _resume_note:
                log("segment %d: 本次不复用 —— %s", index + 1, _resume_note)
            # 不再每段推 send_progress_text —— 跟面板里的 setPony 段起始文案
            # 完全重复，去掉这一行后节点标题下方只剩 ProgressBar 百分比条，
            # 面板里的「第 N/M 段 · S0X · N 帧 · task · 参考图 N 张」更全。
            # 其他阶段（plan / context_encode / decode / join / finish）的 _phase_text
            # 保留，那是阶段标签，跟面板状态不撞。
            # 时间线模块：这一段开始跑 → 前端把这一段高亮 + 小马起跑
            routes_mod.emit_progress(
                node_id, event="segment_start", index=index + 1, total=total,
                timeline_index=item.get("timeline_index", index + 1),
                shot_id=labels[index],
                frames=plan["frames"], gen_seconds=plan["gen_seconds"],
                task=task, refs=len(images), session=sess_name,
                resume_note=_resume_note or "")
            # 第 5 个参数是**尾部锚点**的长度（渲完从结果里切多长给下一段），
            # 不是生成时长 —— 生成时长是第 4 个参数，已经把 replay_in 加进去了。
            # 以前这里传的是回放长度，于是首段被要求"切一条 1.6s 的尾巴"却没有
            # 对应的额外素材，末段则被判成不留锚点。
            routes_mod.set_phase(node_id, "条件编码 → 采样 → AV 解码 → 质检",
                                 index=index + 1, total=total)
            shot_settings = (dict(settings, hard_cut=True)
                             if shot.get("hard_cut") else settings)
            output = H3RenderSegmentNode.execute_prepared(
                shot_settings, resume_eff, segment, unload_every, chain_state=chain)
            last_video_path = output[0]
            chain = output[1]
            # ★ 如实统计这一段是"复用"还是"重渲"（2026-09-20 第 44 轮）。
            #   渲染节点把结果放在 chain["reused"] 里（它内部才知道）。
            #   没有这个键（老版本 / 单节点串联）时按"重渲"计 —— 宁可少报复用，
            #   也不要谎报"复用了"然后用户去核对时发现画面变了。
            if chain.get("reused") is True:
                reused_count += 1
                log("segment %d: 复用磁盘缓存（未烧显卡）", index + 1)
            else:
                rendered_count += 1
            if hasattr(last_video_path, "get_stream_source"):
                src = last_video_path.get_stream_source()
                if isinstance(src, str):
                    last_video_path = src
            # H3RenderSegmentNode.execute_prepared 已按 unload_every 完成段间清理；
            # 不在 Director 外层重复清死槽、清预取队列和 CUDA 缓存。
            rows.append({
                "no": start_index + index + 1,
                "new_seconds": plan["new_seconds"],
                "requested_frames": plan["requested_frames"],
                "frames": plan["frames"],
                "handoff_frames": plan["handoff_frames"],
                "cumulative": cumulative,
                "elapsed": time.time() - started,
                "task": task,
                "refs": len(images),
                "status": "完成",
            })
            routes_mod.emit_progress(
                node_id, event="segment_done", index=index + 1, total=total,
                timeline_index=item.get("timeline_index", index + 1),
                shot_id=labels[index],
                frames=plan["frames"], elapsed=round(time.time() - started, 2),
                session=sess_name)
            pbar.update(index + 1)

        if isinstance(settings.get("_ref_vae_cache"), dict):
            settings["_ref_vae_cache"].clear()

        # 链尾释放：unload_every>0 时，整条链渲完无条件卸一次模型。
        # 这一条是旧行为的保留项 —— 以前每段都卸，末段自然也卸，而末段之后紧接着
        # 就是拼接 / 编码，显存留给它更稳。unload_every=0（从不卸载）时连这里也不卸。
        if unload_due(1, unload_every, is_last=True):
            log("director: 链尾释放 —— 卸载模型并清显存（unload_every=%d）",
                unload_every_int(unload_every))
            free_between_segments(True)
        else:
            log("director: 链尾不释放 —— unload_every=0，模型交给 ComfyUI 自行回收")

        return _assemble_and_deliver(
            cls, asset=asset, chain=chain, sess=sess, sess_name=sess_name,
            node_id=node_id, start_index=start_index, total=total,
            plans=plans, repair_indices=repair_indices, crf=crf,
            stabilize=stabilize, h264_gop=h264_gop,
            h264_bframes=h264_bframes, codec_name=codec_name,
            av1_preset=av1_preset, export_segments=export_segments,
            build_timeline=build_timeline, settings=settings, resume=resume,
            reused_count=reused_count, rendered_count=rendered_count,
            rows=rows, header=header, warnings=warnings,
            ref_rows=ref_rows, info=info,
        )


def _run_repair_segments(
    *, repair_indices, repair_mode, run_mode, plans, asset, ref_pool,
    settings, ref_image_size, warnings, ref_rows, ref_seen, pool_ids,
    start_index, ref_views, ref_view_budget, ref_multiview, chain,
    chain_state, total, labels, node_id, sess_name, unload_every,
):
    """执行单段修复或选择性重渲（双端锚定），返回 ``(chain, rows, cumulative)``。"""
    rows = []
    # ★ 2026-12-01：修复 / 选择性重渲**以前完全不参与 unload_every 的计数**。
    #   单段修复无所谓（跑完链尾那次无条件释放就够），但「选择渲染段」可以
    #   一次挑 5 段：整轮下来模型一次都不卸载，而用户设 unload_every=2 的
    #   理由正是内存装不下这套权重（见控件的 tooltip：40GB 内存必须设 0
    #   才不会在重载时卡死）。这里补上与整条渲染同一套计数与判决 ——
    #   计数器随 chain 传递，链尾那次无条件释放照旧。
    _rep_since = int((chain_state or {}).get("since_unload") or 0)
    if run_mode:
        log("选择性重渲：第 %s 段（共 %d 段）—— 逐段双端锚定，"
            "未选中的段原样复用磁盘缓存",
            ",".join(str(i + 1) for i in repair_indices), len(repair_indices))
    # ★ 2026-12-05（第 6 轮 N2）：面板的「重渲已渲段（原因）」读
    #   ``segment_start.resume_note``（``h3_director.js:6880``），而这条修复
    #   通道以前**不发该键** —— 挑 5 段重渲时括号里恒空，用户只看到
    #   "重渲已渲段"却没有任何理由。这里的理由是确定的：用户自己点了
    #   「修复段号 / 选择渲染段」，且必然换种子。键名与主路径保持一致。
    rep_note = ("单段修复（换种子）" if repair_mode
                else "选择渲染段（换种子）")
    for ridx in repair_indices:
        # 取消只在采样器内部生效；段间质检/编码动辄几分钟，别让
        # 已经点了取消的队列继续烧下一段。
        _throw_if_interrupted()
        item = plans[ridx]
        rshot = item["shot"]
        r_plan = item["plan"]
        r_images = _prepare_shot_images(
            asset, item, ref_pool, settings, ref_image_size,
            warnings, ref_rows, ref_seen, pool_ids, start_index + ridx + 1,
            ref_views=ref_views, ref_view_budget=ref_view_budget,
            ref_view_mode=ref_multiview)
        # 修复需要已存在的会话：续接模式直接有 chain_state，否则从磁盘读 manifest
        if chain is None:
            _sess = session_mod.Session.from_settings(settings)
            # 按磁盘补齐：manifest 可能少记了已经渲好的段，不补齐的话
            # 「重渲第 3 段」会因为只有 1 条记录而报越界。
            _man = _sess.reconcile(_sess.load())
            if not _man:
                # 以前两种模式共用一句「单段修复需要先整条渲染一次」：用「选择渲染段」
                # 的人看到自己被说成点了修复，照着提示去点修复反而更绕。分开说，并把
                # 各自真正的出路写出来（首次渲染就该把选择框留空）。
                if run_mode:
                    raise FileNotFoundError(
                        "「选择渲染段」是**选择性重渲**，未选中的段要复用磁盘缓存，"
                        "而会话 %s 在磁盘上还没有 manifest。首次渲染请把该框留空"
                        "（空 = 全部渲染）。" % _sess.name)
                raise FileNotFoundError(
                    "单段修复需要先整条渲染一次：会话 %s 在磁盘上找不到 manifest。"
                    % _sess.name)
            chain = {"session": _sess.name, "dir": _sess.dir,
                     "segments": _man["segments"], "sess_obj": _sess,
                     "index": len(_man["segments"]) - 1, "key": None}
        routes_mod.emit_progress(
            node_id, event="segment_start", index=ridx + 1, total=total,
            timeline_index=item.get("timeline_index", ridx + 1),
            shot_id=labels[ridx],
            frames=r_plan["frames"], gen_seconds=r_plan["gen_seconds"],
            task=_infer_task(r_images), refs=len(r_images), session=sess_name,
            resume_note=rep_note)
        # 修复必须换种子，否则会逐比特复现上一次的瑕疵。
        _rep_seed = _repair_reseed(settings, start_index + ridx)
        log("修复第 %d 段：换种子 %d → %d（否则会复现同一结果）",
            start_index + ridx + 1,
            _resolve_seed(settings, {"seed": 0}, start_index + ridx), _rep_seed)
        # chain_state 的段号是会话全局口径；ridx / 面板事件仍是本批口径。
        # hard_cut 通过内部 settings 标记下传，修复节点据此断开首尾锚点。
        r_hard_cut = bool(rshot.get("hard_cut"))
        r_settings = dict(settings, hard_cut=True) if r_hard_cut else settings
        r_segment = prepared_segment(item["prompt"], r_images, r_plan)
        # 传**当前** chain（不是入口那个 chain_state）：修复节点只读它的
        # reference / since_unload，而这两个值在循环里是会变的。
        _rep_video, rep_chain, _rep_summary = H3RepairSegmentNode.execute_prepared(
            r_settings, settings["session_name"], start_index + ridx + 1,
            r_segment, _rep_seed, not r_hard_cut,
            chain_state=chain or chain_state)
        _rep_since += 1
        _rep_unload = unload_due(_rep_since, unload_every)
        if _rep_unload:
            _rep_since = 0
            log("修复第 %d 段：unload_every=%d 到点 -> 卸载模型、清显存",
                start_index + ridx + 1, unload_every_int(unload_every))
        free_between_segments(_rep_unload)
        routes_mod.emit_progress(
            node_id, event="segment_done", index=ridx + 1, total=total,
            timeline_index=item.get("timeline_index", ridx + 1),
            shot_id=labels[ridx],
            frames=r_plan["frames"], elapsed=0, session=sess_name)
        chain = rep_chain
        rows.append({
            "no": ridx + 1, "new_seconds": r_plan["new_seconds"],
            "requested_frames": r_plan["requested_frames"],
            "frames": r_plan["frames"],
            "handoff_frames": r_plan["handoff_frames"],
            "cumulative": item["cumulative"], "elapsed": 0.0,
            "task": _infer_task(r_images), "refs": len(r_images),
            "status": "已修复",
        })
    cumulative = plans[-1]["cumulative"] if plans else 0.0
    return chain, rows, cumulative


def _assemble_and_deliver(
    cls, *, asset, chain, sess, sess_name, node_id, start_index, total,
    plans, repair_indices, crf, stabilize, h264_gop, h264_bframes,
    codec_name, av1_preset, export_segments, build_timeline, settings,
    resume, reused_count, rendered_count, rows, header, warnings,
    ref_rows, info,
):
    """拼接成片、写 storyboard/时间线、组装运行报告并返回 ``io.NodeOutput``。"""
    # 3. Join into one cut (same H3ChainToVideo helper) --------------------
    _phase_text(cls, _PHASE_LABELS["join"])
    video_out = VideoFromFile("")
    if chain is not None and chain.get("segments"):
        # ★ 2026-09-28 P2 修复：repair/resume 写回 manifest 时
        #   session.reconcile() 因 .tail 被 cleanup 删除只能写 handoff=0，
        #   _join_parts 就不裁 39 帧回放 → 每道接缝重复 39 帧。
        #   join 前用 shots_info 权威 handoff_seconds 回填。
        for _rec in chain["segments"]:
            _ri = int(_rec.get("index", -1))
            _local = _ri - start_index
            if int(_rec.get("handoff") or 0) > 0 or not 0 <= _local < len(plans):
                continue
            _frames = plans[_local]["plan"]["tail_frames"]
            if _frames > 0:
                _rec["handoff"] = _frames
                log("P2 handoff-stamp: seg %d handoff 0 -> %d frames",
                    _ri + 1, _frames)
        # 成片路径**只由 Session 算**（``<会话目录>/<目录名>.mp4``）。
        # 这里以前自己拼了一遍 ``chain["dir"] + chain["session"] + ".mp4"``，
        # 与 Session.joined_path 是同一条公式的两份副本 —— 布局一改就要记得
        # 改两处，漏一处的后果是拼片写到会话目录外面去。
        out_path = sess.joined_path()
        # ★ P0 保护：局部重渲（只重渲部分段）且旧成片已存在时，先备份原成片
        #   再写新成片，避免像 Run A 那样重刷第 1 段就把原交付成片永久覆盖。
        #   备份文件命名符合 cleanup._is_prev_film 白名单，不会被巡检清理掉。
        if repair_indices is not None and len(repair_indices) < total:
            _bak = _backup_joined_film(out_path)
            if _bak:
                _bak_name = os.path.basename(_bak)
                _segs_str = ",".join(str(i + 1) for i in repair_indices)
                _bak_msg = ("局部重渲（第 %s 段 / 共 %d 段）：原成片已备份至 %s"
                            % (_segs_str, total, _bak_name))
                log("director: %s", _bak_msg)
                header.append("保护   %s" % _bak_msg)
        # join_report：把拼接测到的每道接缝差异带回来，进报告（见 _seam_block）。
        # 以前 join 只在日志里写一行，成片里哪一道接缝跳了没人说得清。
        join_report = {}
        try:
            joined_path, _frames = video_io.join(
                _join_parts(chain), out_path,
                crf=float(crf), stabilize=float(stabilize),
                gop=h264_gop, bframes=h264_bframes, report=join_report,
                codec=codec_name, preset=av1_preset)
            video_out = VideoFromFile(joined_path)
            log("joined %d segments -> %s",
                len(chain["segments"]), joined_path)
        except (FileNotFoundError, ValueError) as exc:
            # ★ 2026-12-03：以前只记一条 warning 就继续，返回空 video ——
            #   节点显示绿色成功、报告列着"完成"的段，下游却拿到不存在的
            #   成片（缺段 / 混画布都是真实故障，不该被降级成提示）。
            #   留给用户可读的原始错误（两条消息本来就写清了怎么修）。
            log("director: join failed (%s)", exc)
            raise
        # 接缝表进报告。header 是列表，_format_report 在后面才消费它，
        # 所以在拼接点追加是安全的（成片尺寸/帧数也只有这时候才知道）。
        header.extend(_seam_block(join_report.get("seams")))
        # 成片音轨体检（2026-12-21）：段级检查量的是段，成片是拼接之后才有的
        # 东西 —— 它的电平与接缝从来没被量过。这一块把那一次测量列进报告。
        header.extend(_audio_block(join_report.get("audio")))
        # ★ 2026-12-08：修复时钉了纯画面结尾锚的段，它的下一段开头回放的是
        #   **被替换掉的那一版**的声音（实测 v2 seg_01：声音相关 -0.061，画面
        #   PSNR 20.29 dB，而其余各段是 0.73~0.99 / 45.7~46.7 dB）。这条接缝
        #   焊得上波形、接不上内容，必须在成片报告里点名，而不是只留在修复
        #   那次的日志里。措辞是条件式的：只有关掉 pin_ending 重渲过这一段
        #   （尾巴被重写）之后，下一段的开头才会换掉。
        _stale = [int(_r.get("index", -1)) + 1 for _r in chain["segments"]
                  if isinstance(_r, dict) and _r.get("audio_handoff_stale")]
        if _stale:
            _stale_msg = (
                "第 %s 段是钉着**纯画面**结尾锚修出来的：下一段开头回放的仍是"
                "被替换掉的那一版的声音与尾巴（除非关掉 pin_ending 重渲过这一段，"
                "否则尾巴不会被重写）。这些接缝两侧是两条不同的 take —— "
                "2 ms 焊点接得上波形、接不上内容。"
                % "、".join(str(_n) for _n in _stale))
            log("⚠ 接缝提示：%s", _stale_msg)
            header.extend(["", "── 修复留下的接缝 ────────────────────────────────",
                           "  " + _stale_msg])
        # 接缝连续性探针：回答"哪一道接缝真的需要处理"（见 _seam_probe_block）。
        header.extend(_seam_probe_block(join_report.get("seams")))
        # 成片实测帧数 vs 规划帧数 —— 报告里那两栏「新增/成片」秒数以前是同一个数。
        header.extend(_joined_length_block(
            join_plan.film_frame_count(chain["segments"], chain["dir"],
                                       _join_tail_probe(chain)),
            join_report))

    # 4. Save the cleaned JSON next to the session manifest ----------------
    if chain is not None and chain.get("dir"):
        try:
            # 照 chain 已经算好的目录认领，不再从名字推第二遍：两层布局下
            # ``chain["session"]`` 只是版本名，光凭它推不出剧本那一层。
            sess_disk = session_mod.Session.from_dir(chain["dir"])
            write_storyboard(sess_disk.dir, _json_dumps(asset))
        except Exception as exc:                             # pragma: no cover
            log("director: storyboard.json not written (%s)", exc)

    # 5. Optional per-segment export ---------------------------------------
    if export_segments and chain is not None and chain.get("segments"):
        export_dir = _export_segments(chain)
        if export_dir:
            header.append("导出   %s" % export_dir)

    # 6. Timeline thumbnail --------------------------------------------------
    # ★ F13（2026-12-05）的结论：这一刀**不能**按"输出有没有接线"来省 ——
    #   本版本 ComfyUI 没有给节点任何查询输出接线状态的 API（core 里搜不到
    #   is_output_connected 一类入口），V3 的 execute 是 classmethod，拿不到图。
    #   能省的那一层已经有控件了（build_timeline，关掉省一次逐段抽帧）。
    timeline_img = _placeholder_timeline()
    if build_timeline and chain is not None and chain.get("segments"):
        try:
            timeline_img = _timeline_image(
                chain["dir"], chain["segments"],
                thumb_width=160, gap=10,
                show_status=True, show_duration=True)
        except Exception as exc:                             # pragma: no cover
            log("director: timeline preview failed (%s)", exc)

    # 7. Progress + report ----------------------------------------------------
    records = (chain or {}).get("segments") or []
    chain_dir = (chain or {}).get("dir", "")
    # 只数**本批**（start_index 起 total 段）的产出。append 模式下 chain
    # 里带着之前整条会话的记录，直接数会出现 "已渲染 8 / 4 段"。
    done = 0
    for r in records:
        if not isinstance(r, dict):
            continue
        try:
            idx = int(r.get("index", -1))
        except (TypeError, ValueError):
            continue
        if start_index <= idx < start_index + total and r.get("file") and \
                os.path.exists(os.path.join(chain_dir, r["file"])):
            done += 1
    progress = "已渲染 %d / %d 段，会话：%s" % (done, total, sess.name)
    if total and done == 0:
        progress += "（本次运行未产出，可能是 JSON 为空或每段都被 resume 跳过）"

    if chain:
        header.append("结果   %s" % _summarize_chain(chain))
    # 断点续渲到底复用了没有 —— 放进报告，别再让人去翻日志（第 44 轮）
    header.append("缓存   复用 %d 段 / 重渲 %d 段（共 %d 段）"
                  % (reused_count, rendered_count, total))
    # 段缓存像素：与 unload_every 同一个理由 —— 控件是可选 widget，老工作流
    # 不带这个键时会静默落到默认值，报告里不说出来用户只能猜开关生效了没有。
    # ★ F13（2026-12-05）：边车统计挪进"开着才数"那一支。以前无条件先扫一遍
    #   会话目录（listdir + 每个边车一次 stat），而默认口径（H.264）下这两个
    #   数字根本不会进报告 —— 白做的磁盘 I/O 落在渲染收尾那一帧上。
    if frames_cache.enabled_for(settings):
        _sc_n, _sc_bytes = (frames_cache.sidecar_summary(chain_dir)
                            if chain_dir else (0, 0))
        header.append("段缓存 FFV1 无损：%d 个边车，共 %.2f GB（%s）"
                      % (_sc_n, _sc_bytes / 1073741824.0, chain_dir or "无会话目录"))
        if _sc_n == 0 and rendered_count:
            header.append("注意   要无损边车，但本次一段都没写出来。要么这些段全部"
                          "命中缓存（边车是**写段时**顺带写的，不补写）；要么每次写"
                          "边车都失败了 —— 往上翻 `lossless frame cache skipped`。")
    else:
        header.append("段缓存 H.264 crf10（有损）：拼接会二次编码每段像素，"
                      "「段缓存像素」选 ffv1 可省掉这一代损失")
    if resume and reused_count == 0 and total > 1:
        header.append("注意   本次一段都没复用。若磁盘上本来就有已渲段，"
                      "往上翻 `本次不复用 —— …` 那几行，那里写了每一段"
                      "缓存键对不上的具体差异。")
    # 解码路径 + 成片画质实际生效值点名（2026-12-02 FIX5）：这两个是花屏的
    # 两个成因旋钮，老工作流 / 环境变量会让它们静默落在非默认值。报告里写出来，
    # 别让人渲完 40 分钟才发现成片花屏却说不清是哪一步开的单路解码。
    header.append("解码   高分辨率 %d 路中值%s · 成片 CRF %.0f%s" % (
        DECODE_PASSES,
        "（多路抗花屏）" if DECODE_PASSES >= 3 else "（<3 路，留 16×16 花屏风险）",
        float(crf),
        "" if crf <= 10 else "（>10，比段缓存多一代量化损失）"))

    report = _format_report(rows, header + _pack_info_block(info),
                         warnings, ref_rows)
    _phase_text(cls, "%s：%s" % (_PHASE_LABELS["finish"], progress))
    routes_mod.set_phase(node_id, None)
    routes_mod.emit_progress(
        node_id, event="finish", total=total, session=sess_name,
        reused_count=reused_count, rendered_count=rendered_count)
    return io.NodeOutput(
        _json_dumps(asset), chain, video_out, timeline_img, progress, report,
        _json_dumps(info),
    )


def _summarize_chain(chain):
    records = chain["segments"]
    # ★ 走 core.join_plan，不再手写 sum(handoff[:-1])：那种写法不算 hard_cut
    #   段（硬切接缝一帧都不裁），带硬切的链会把成片报短。
    total = join_plan.film_frame_count(records, chain["dir"],
                                       _join_tail_probe(chain))
    return "%d 段 · 成片 %.2fs（%d 帧）· %s" % (
        len(records), total / float(FPS), total, chain["dir"])


def register_with_extension(ext):
    return [H3DirectorNode]
