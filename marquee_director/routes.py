# -*- coding: utf-8 -*-
"""HTTP glue for the H3Director frontend panels.

为什么要有这一层
----------------
PACK 头部（项目 / 模式 / 总时长 / 段数 / 画幅）、参考图分类、时间线进度，
这些信息以前只存在于**运行报告的文本里**——要真跑完一遍才知道对不对。
而"跑一遍"在 H3 上是几十分钟。前端在 Director 节点上开一块面板，边填边读，
配错了当场就能看见，不用拿一次渲染去试。

暴露的东西都是只读的（除了解析文本），不改任何渲染状态。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import threading
import time

from aiohttp import web

from . import normalize as nz
from . import prompt_pack as pp
from . import session as session_mod
from . import storyboard as storyboard_mod
from .core.env import env_float
from .core.log import log, warn
from .core.naming import safe_session_name
from .h3 import vram

# /h3/preflight 的短缓存：模型目录扫描 + 核心探测不便宜，面板会反复打开。
_PREFLIGHT_TTL = 30.0
_preflight_state = {"stamp": 0.0, "data": None}

# 输出目录一律跟 folder_paths.get_output_directory()，不硬编码任何输出根。
# （2026-09-20 清理：这里的 EXTRA_OUTPUT_ROOTS = [] 是「怕老引用炸」留下的空壳，
#   实测全包零引用 —— 老引用早就没了。）


# ---------------------------------------------------------------------------
# 缓存层
# ---------------------------------------------------------------------------
# 面板不是「点一次解析一次」，而是**一直在问**：PACK 文本框每敲一下就发一次
# /h3/pack_preview（前端 debounce 1200ms）、改语言标签再发一次、点刷新再发一次，
# 时间线/参考图/功能规划三个版块共用同一份结果。而 _pack_preview 一次要跑
# **两遍**全量解析（en 侧给 Director 渲染用、zh 侧给编辑器对照用）—— 实测一份
# 6 段 PACK 单侧 18ms，两侧 36ms，外加 shot_script_segment_ranges 与
# lang_section_available。文本没变时这些全是白烧的 CPU。
#
# 所以按「内容哈希」缓存：同一个 PACK 文本 + 同一个会话名 → 同一个结果。
# 键里必须带 session_name —— 它参与 safe_session_name()，同名不同值会算出
# 不同会话，漏掉就会串目录。
#
# ★ 为什么用「复制后再返回」而不是直接返回缓存对象：返回的 dict 会被
#   web.json_response 序列化，调用方（_pack_rebuild 等）也可能就地改。共享
#   同一个 dict 的话，一次调用方的误改会污染后续所有命中。深拷贝在这里比重新
#   解析便宜两个数量级。
_PREVIEW_CACHE_MAX = 32
_preview_cache = {}          # key -> (stamp, result)
_preview_lock = threading.Lock()

# 给**代码**判的错误码（面板按它分支，不再拿中文措辞正则匹配）。
# ★ 这个名字一旦发出去就是契约：web/js/h3_director.js 里有同名字面量，
#   tests/test_frontend_contract.py 逐字比对 —— 两边不一致时测试红，
#   而不是等线上"找不到会话"被当成"读状态失败"来报。
SESSION_NOT_FOUND = "session_not_found"


def _content_key(*parts) -> str:
    """内容寻址的缓存键。空值也参与哈希（None 与 "" 必须是不同的键）。"""
    h = hashlib.sha1()
    for p in parts:
        h.update(b"\x00")
        h.update(str(p if p is not None else "\x00None").encode("utf-8", "replace"))
    return h.hexdigest()


def _cache_get(store, key):
    with _preview_lock:
        hit = store.get(key)
        if hit is None:
            return None
        # ★ 必须**先删再插**才真的挪到队尾（2026-12-02 自查）：dict 对**已存在的键**
        #   赋值不会改顺序，所以原来那行 ``store[key] = hit`` 一次都没挪过。配合
        #   ``_cache_put`` 的 ``pop(next(iter(store)))``，这个"LRU"实际是 FIFO ——
        #   最常复用的 PACK 反而最先被踢掉，面板反复重解析同一份剧本。
        store.pop(key, None)
        store[key] = hit
        return hit[1]


def _cache_put(store, key, value, maxsize=_PREVIEW_CACHE_MAX):
    with _preview_lock:
        store[key] = (time.time(), value)
        while len(store) > maxsize:
            store.pop(next(iter(store)))     # 丢最久未用的


def _cached_preview(text: str, session_name: str = "", **opts) -> dict:
    """/h3/pack_preview 的带缓存版本。键 = PACK 全文 + 会话名 + 解析参数。

    缓存里存的是 **JSON 字符串**，返回时再 ``json.loads`` 还原成一份新对象。
    为什么不直接存 dict：返回值会被 web.json_response 序列化，也可能被调用方
    就地修改；共享同一个 dict 的话，一次误改会污染后续所有命中（表现为"改了
    PACK 面板却还是旧内容"，且再也刷不掉）。一次序列化往返比重新解析便宜两个
    数量级（实测命中路径 <1ms，而单侧解析就要 18ms）。

    ★ 解析参数（``default_duration`` / ``auto_fix`` / ``language`` /
      ``pack_override``）**必须进键**：它们会改变段数与每段时长，漏进键就会
      出现"改了画布上的缺省段长、面板还是旧时间线"，而且因为命中缓存，
      连重新解析都不会发生。
    """
    key = _content_key(text, session_name, opts.get("default_duration"),
                       opts.get("auto_fix"), opts.get("language"),
                       opts.get("pack_override"), opts.get("normalize"))
    hit = _cache_get(_preview_cache, key)
    if hit is not None:
        return json.loads(hit)              # 防调用方就地改坏缓存
    result = _pack_preview(text, session_name, **opts)
    _cache_put(_preview_cache, key, json.dumps(result))
    return result


# ---------------------------------------------------------------------------
# /h3/pack_preview —— 给 PACK 模块用：不渲染，只解析
# ---------------------------------------------------------------------------
def _preview_primary_lang(language) -> str:
    """画布上 H3PromptPackParser 的 ``language`` 控件 → 预览的**主侧**（en/zh）。

    与 :func:`prompt_pack._pick_section` 同口径：``auto`` 英文版优先、
    ``中文版``/``zh`` 取中文侧。以前预览这里写死 ``"en"``，而节点 ``execute``
    是把控件原样传给 ``parse_pack`` 的 —— 控件选「中文版」时面板按英文侧画
    时间线、节点渲中文侧，段数与段长都可能不同。
    """
    s = str(language or "")
    if s.strip().lower() in ("zh", "cn") or "中文" in s:
        return "zh"
    return "en"


def _pack_preview(text: str, session_name: str = "", *,
                  default_duration=None, auto_fix=None,
                  language=None, pack_override=None,
                  normalize=None) -> dict:
    # ★ pack_override 与节点 execute **同口径**：非空且"看起来像 PACK"时代替
    #   pack_text 参与解析（前端分镜提示词编辑器的 override 写回模式）。
    #   以前预览完全无视它 —— 编辑器写回后面板显示的还是源文，而节点渲染的
    #   是覆盖版，两边静默分叉。守卫与节点 execute 共用同一条实现
    #   （prompt_pack.looks_like_pack）：widgets_values 位置错位会把 on_issue 的
    #   "warn" 塞进这个控件，照单全收就会拿 "warn" 去解析，整块面板报
    #   「没有解析到任何分镜」。
    source = "pack_text"
    src_text = str(text or "")       # ①-A 的源文（override 生效前），诊断要用
    ov = str(pack_override or "").strip()
    if ov and pp.looks_like_pack(ov):
        text, source = ov, "pack_override"

    # 缺省段长 / 自动修正：节点 execute 用的就是控件值，预览必须一致，
    # 否则「段标题没写时长」的稿子上面板时间线与真实渲染对不上。
    dd = 11.0 if default_duration is None else float(default_duration or 11.0)
    af = True if auto_fix is None else bool(auto_fix)
    primary = _preview_primary_lang(language)
    other = "zh" if primary == "en" else "en"

    # ★ 2026-12-09：预览必须和节点 execute 读**同一份文本**。节点开了
    #   「按 skill 自动转化」时，execute 先把源文转成规范 PACK 再解析，而
    #   面板以前还拿源文解析 —— 两边段数/时长/正文可能静默分叉。
    #   这里按同一个开关、同一个 normalize() 处理，并把**实际解析的文本**
    #   通过顶层 pack_text 下发给编辑器（切段与写回都用它）。
    #   跳过的两种：中文侧（规范化只产英文，会抹掉要对照的中文）、
    #   旧双语 PACK（要同时保留两侧）。
    effective_text = str(text or "")
    do_norm = True if normalize is None else bool(normalize)
    # ★ 解析报告要按**本机**单段生成上限对账（``storyboard.gen_limit()`` 是唯一
    #   口径，prompt_pack 只收注入）—— 面板与节点 execute 看到的必须是同一份。
    gen_limit = storyboard_mod.gen_limit()
    if do_norm and effective_text and primary == "en" \
            and nz.detect_form(effective_text) != nz.FORM_BILINGUAL:
        try:
            _norm = nz.normalize(effective_text, language=primary,
                                default_duration=dd, auto_fix=af,
                                gen_limit=gen_limit)
            if _norm.pack_text:
                effective_text = _norm.pack_text
        except Exception:                                     # pragma: no cover
            pass                       # 预览不该因为规范化异常把整块面板打挂

    # 双语 PACK 同时解两版：主侧给 Director 真正渲染用（= 控件选的那一侧），
    # 另一侧给前端「六段实时编辑」面板做对照源 / 编辑目标。两段按 index 对齐。
    pri_segments, pri_meta, issues = pp.parse_pack(
        effective_text, language=primary, default_duration=dd, auto_fix=af,
        gen_limit=gen_limit)
    alt_segments, _, _ = pp.parse_pack(
        effective_text, language=other, default_duration=dd, auto_fix=af,
        gen_limit=gen_limit)
    # 编辑器两栏按**语言**归位（不是按主/次）：EN 栏永远是英文侧、ZH 栏永远
    #   是中文侧；而 segments / header / 时间线跟主侧走（节点渲染的那侧）。
    en_segments, zh_segments = ((pri_segments, alt_segments) if primary == "en"
                                else (alt_segments, pri_segments))
    # 传主侧 segments：无 PACK 头部的输入（[Shot N] 布局）靠它反推段数/总时长
    header = pp.pack_header(pri_meta, pri_segments)
    # ★ 整段式 [Shot N] 脚本**没有** ########## 段标题 —— 前端「分镜时间线」
    #   靠段标题定位原文块（h3LocateSegRange），在这类稿子上一个段都切不出来：
    #   编辑器只能显示后端兜底拼的内容，且 doWrite 会因 fromFallback 拒绝写回
    #   （表现：时间线上改了提示词，什么都没发生）。
    #   所以把每段在**原文里的行区间**一起下发，前端拿它当兜底定位。
    #   分段 PACK（########## 形式）用不到，给 None。
    pack_ranges = []
    if str((pri_meta or {}).get("layout") or "") == pp.SHOT_SCRIPT_LAYOUT:
        try:
            pack_ranges = pp.shot_script_segment_ranges(effective_text)
        except Exception:                                     # pragma: no cover
            pack_ranges = []
    segs = []
    for idx, seg in enumerate(pri_segments):
        fields = seg.get("fields") or {}
        body = str(fields.get("detailed_description") or "")
        # 编辑器两栏各取自己那一侧（与主侧无关）：控件选「中文版」时主侧是中文，
        # 但 EN 栏仍须显示英文侧，否则两栏内容一样、对照功能失效。
        en_fields = (en_segments[idx].get("fields") or {}) if idx < len(en_segments) else {}
        zh_fields = (zh_segments[idx].get("fields") or {}) if idx < len(zh_segments) else {}
        rng = pack_ranges[idx] if idx < len(pack_ranges) else None
        segs.append({
            "id": seg["id"],
            "new_seconds": round(float(seg["new_seconds"]), 3),
            "handoff_seconds": round(float(seg["handoff_seconds"]), 3),
            # ★ replay_in 必须一起下发：段头漏写 ``+1.6`` 时，解析层会按网格给
            #   接续段补一个 1.625s 的**段首回放窗**，它算进 gen_seconds 却
            #   **不算进 handoff_seconds**（后者是"本段尾部交给下一段"的窗口，
            #   两件事）。实测这种稿子上 new+handoff=12.750 而 gen=14.375，
            #   差整整一个回放窗 —— 前端标尺若按 new+handoff 画格子，就比它
            #   下方那段缩略图短 1.625s（用户报的"标尺时间对不上缩略图"）。
            #   下发它，前端与排查都能看出这段时间去哪了。
            # ★ 这里只留面板真正读的键（逐条对照见 tests/test_api_contract.py）。
            #   曾下发却从未被读、现已删掉的：replay_in / frames / task /
            #   subjects / speakers / dialogues / words / dialogue_free_tail。
            #   replay_in 那条注释说得对：标尺按 new+handoff 画格子就会短
            #   1.625s —— 面板的解法是直接读 ``gen_seconds``（h3_director.js
            #   的 segTotalSec / 段块），所以差值不必再下发一份。要加回来，
            #   先在前端加读法，否则它只是第 52 个没人读的键。
            "gen_seconds": round(float(seg["gen_seconds"]), 3),
            "pictures": list(seg.get("pictures") or []),
            # 完整六字段（英文侧）：给前端「分镜提示词编辑器」做逐段实时显示/
            # 编辑用，顺序固定为 FIELD_ORDER。
            "full_fields": {k: str(en_fields.get(k) or "") for k in pp.FIELD_ORDER},
            # 完整六字段（中文版）：对照源 + 可编辑；写回时传 lang="zh"。
            "full_fields_zh": {k: str(zh_fields.get(k) or "") for k in pp.FIELD_ORDER},
            # 每段真正进模型的正文：subject_definitions 也会拼进首段提示词，
            # 所以取详细描述 + 角色定义拼合后的全文更贴近渲染实际。
            "prompt": body,
            # ★ 该段在**原文**里的行区间 [start, end)（整段式 [Shot N] 脚本才有；
            #   分段 PACK 为 None）。前端 h3LocateSegRange 的兜底定位用它 ——
            #   没有它，[Shot N] 稿子上的分镜提示词编辑器既切不出内容也写不回去。
            "pack_range": [int(rng[0]), int(rng[1])] if rng else None,
        })
        # ★ 第 30 轮：整段正文为空是**致命**的（渲染出来全是默认运镜），
        #   但以前面板一个字都不报 —— 用户只看到空提示词框，分不清是
        #   "本来就没内容"还是"数据坏了"。实测踩过：工作流 JSON 里 PACK
        #   存了两份（widgets_values / widgets_values_named），
        #   ComfyUI 加载了 S01 英文块被清空的那一份，界面完全静默。
        #   这里补一条明确指路的 issue，前端会红字显示。
        #   ★ 红字靠的是 ``fatal=True``（面板读 ``issues[*].fatal``，见
        #     prompt_pack.Issue）—— 以前是前端拿中文子串猜的，改文案就静默。
        if not body.strip() and not list(seg.get("pictures") or []):
            issues = list(issues) + [
                pp.issue("%s：整段正文为空（六个字段一个都没解析到）。最常见原因："
                         "工作流 JSON 里同一个 PACK 存了两份"
                         "（widgets_values / widgets_values_named），"
                         "ComfyUI 加载到了被清空的那一侧 —— 把两份同步即可。"
                         % seg["id"], code="empty_segment_body", fatal=True)]
    # ★ 2026-12-09：编辑器显示成"只有 non_diegetic_music、0 词"的那种状态，
    #   九成是 pack_override 里留了一份正文被清空的旧 PACK —— 面板与 execute
    #   都优先读 override，于是两边一起错，而外侧 ①-A 文本框还是好的。
    #   这里说清根因和唯一要做的动作，别让用户对着"正文为空"猜。
    if ov and any(not str(s["prompt"] or "").strip() for s in segs):
        empty_ids = [s["id"] for s in segs
                     if not str(s["prompt"] or "").strip()]
        issues = list(issues) + [pp.issue(
            "编辑器显示的不是 ①-A 的 PACK，而是「PACK覆盖(内部)」里的一份旧稿："
            "%s 的正文是空的。面板会自动清空这个覆盖；如果 ①-A 剧本框也是空的，"
            "请把 PACK 粘回 ①-A 再解析。"
            % "、".join(empty_ids),
            code="stale_pack_override", fatal=True)]
    elif ov and not src_text.strip():
        issues = list(issues) + [pp.issue(
            "①-A 剧本框是空的，当前显示的是「PACK覆盖(内部)」的内容。"
            "点编辑器工具栏的「清覆盖」后重新粘贴 PACK。",
            code="override_without_source")]
    total_new = sum(s["new_seconds"] for s in segs)
    total_gen = sum(s["gen_seconds"] for s in segs)
    # 节点自动修过的项（不是问题，是成功日志）—— 前端要单独显示，别混进 issues。
    fixes = []
    for seg in pri_segments:
        for fix in (seg.get("fixes") or ()):
            fixes.append("%s：%s" % (seg["id"], fix))
    declared = None
    try:
        declared = int(str(header.get("segments") or "").strip())
    except (TypeError, ValueError):
        declared = None
    # ★ 面板拿到的永远是**源文**（①-A 的文本框），而 ①-B 真正吃的是上游
    #   「剧本英译」节点算出来的英文单版。两者语言不同是设计使然，不是故障 ——
    #   但报告里得说清楚，否则用户会以为英译没生效。
    if re.search(r"[\u4e00-\u9fff]", re.sub(r"<d>.*?</d>", "", text or "",
                                            flags=re.S | re.I)):
        issues = list(issues) + [pp.issue(
            "面板这里显示的是**源文**（含中文）。①-A 与 ①-B 之间的「剧本英译」"
            "节点会在注入「H3 导演」前把它改写成英文单版（SKILL §1.3，"
            "台词 <d>…</d> 保留原语言）；英译结果与逐块情况见那个节点的"
            "「英译报告」输出口，以及 ①-B 的「解析报告」。",
            code="panel_shows_source_text")]
    if declared is not None and declared != len(segs):
        issues = list(issues) + [pp.issue(
            "头部写的段数是 %d，实际解析出 %d 段 —— 按实际段数渲染，"
            "成片时长会和头部声明对不上。" % (declared, len(segs)),
            code="header_segment_mismatch")]
    if header.get("total_duration_s") is not None:
        gap = abs(float(header["total_duration_s"]) - total_new)
        if gap > 0.35:
            issues = list(issues) + [pp.issue(
                "头部总时长 %s（%.1fs）与实际新增时长之和 %.1fs 差 %.1fs。"
                % (header["total_duration"], header["total_duration_s"],
                   total_new, gap), code="header_duration_gap")]
    return {
        "ok": True,
        # 本次真正解析的文本（规范化开时 = 规范 PACK）。编辑器切段与写回
        # 都读它，别再拿 ①-A 源文去定位 —— 两者段标题/行数可能不同。
        "effective_text": effective_text,
        "header": header,
        "segments": segs,
        # ★ ref_slots / ref_slot_count **不下发**（2026-09-24 18:23 回退）：
        #   面板按用户定版只显示 6 项头部，不渲染参考图槽；需要槽位信息的
        #   调用方（参考图版块、check_workflow）走 segments[*].pictures 或
        #   prompt_pack.pack_info_json 即可，不改后端保持最小改动面。
        "total_new_seconds": round(total_new, 3),
        "total_gen_seconds": round(total_gen, 3),
        # 会话名由后端算好下发：H3Director 就是拿它当 chain 的 session 落盘的。
        # 面板以前自己猜（读 session_name 控件，空着就退 my_chain），猜错就
        # 查到一个不存在的会话 —— 时间线全空、hover 预览没视频。
        # 候选顺序必须和 H3PromptPackParser 一模一样（控件 → Project），
        # 否则解析器和预览会算出两个名字。
        "session_name": session_mod.derive_session_name(
            header.get("project"), session_name),
        # ★ 每条都是 ``{"text","code","fatal"}``（由 pp.as_issue_payload 定型，
        #   与 prompt_pack.Issue 同一处声明）。面板用 ``fatal`` 判红字，**不再**
        #   拿中文子串猜；``json.dumps`` 缓存往返也不丢语义（旧 Issue 子类的属性
        #   过不了 JSON，致命档会在缓存命中那次静默变成黄色 —— 正是这条形状规避的）。
        "issues": [pp.as_issue_payload(i) for i in issues],
        "fixes": fixes,
        # ★ 这份 PACK 里**真的有**哪几侧内容。现行 minimax-h3-shot-segment 技能
        #   只交付英文单版（没有 [1] 中文版 / [2] 英文版 分块），此时 has_zh 为
        #   False —— 前端据此**藏掉「中文 ZH」标签**。
        #   以前不区分：zh 侧解析在单语 PACK 上会退回英文内容，于是"中文"标签里
        #   显示的是英文；用户在那儿一编辑，lang="zh" 回写还会打到英文段块上
        #   （实测 PACK 44079 → 31643 字符、S01 英文正文清零）。
        "has_en": bool(pp.lang_section_available(text or "", "en")),
        "has_zh": bool(pp.lang_section_available(text or "", "zh")),
        # ★ 面板契约到此为止；下面这组是**排查用**，前端不许读（``debug`` 的分工
        #   理由见 _session_state 的 return 上方注释）。
        "debug": {
            # 完整 PACK 文本（头部 + 段标题 + 六段正文 + END OF PACK）。面板只
            # 把每段正文送进 H3，但**人**要核对的东西在头部和段标题里：段数、
            # 总时长、以及 `S02 / 11s+1.6=12.6s` 这种一眼看出规划对不对的写法。
            # 读它的是 curl 与人眼；面板要 PACK 原文走解析节点的 pack_text
            # 输出口（h3_director.js 的 upstream(parser, "pack_text")）。
            "pack_text": pp.pack_text(
                pri_segments if pri_segments else segs, pri_meta,
                project=header.get("project") or session_name or None,
                mode=header.get("mode") or None,
                aspect=header.get("aspect") or None),
            # 本次解析真正吃到的三样，以及"时间线读的是哪一份文本 / 哪一侧语言"。
            # override 生效时源文本框里看到的**不是**将要渲染的那份 —— 不说清楚
            # 就成了静默分叉；"面板时间线与渲染对不上"第一问也落在这三样上。
            # ★ 这三项从前是顶层键，注释写着"面板据此…"，而面板从没实现那段
            #   说明文案（2026-12-04 清点）。补前端就升回契约，否则别再用注释
            #   把一个没人读的键说成是前端契约。
            "pack_source": source,
            "primary_lang": primary,
            "parse_args": {"default_duration": dd, "auto_fix": af,
                           "language": primary},
        },
    }


# ---------------------------------------------------------------------------
# /h3/loras —— 闪电渲染下拉框
# ---------------------------------------------------------------------------
def _lora_list() -> list:
    import folder_paths

    out = []
    seen = set()
    for name in folder_paths.get_filename_list("loras") or []:
        if name in seen:
            continue
        seen.add(name)
        out.append(name)
    return sorted(out, key=str.lower)


def _h3_lora_suggest(loras) -> list:
    """把明显是 H3 / turbo / lightning 的 LoRA 排到前面。"""
    hot, cold = [], []
    for name in loras:
        low = name.lower()
        if any(k in low for k in ("h3", "turbo", "lightning", "light", "4step",
                                  "加速", "闪电")):
            hot.append(name)
        else:
            cold.append(name)
    return hot + cold


def _loras_cached(ttl: float = 10.0) -> dict:
    """/h3/loras 的带缓存版本。

    LoRA 列表来自 ``folder_paths.get_filename_list`` —— 那是一次目录扫描，
    而面板打开下拉框、每次重建参考图版块都会重拉一遍。用户在渲染中途往
    loras 目录里丢文件是常事，所以不能永久缓存，用 10s TTL：既压掉同一
    秒内的重复扫描，又不会让人等太久才看到新文件。
    """
    store = _lora_cache
    now = time.time()
    with _preview_lock:
        hit = store.get("v")
        if hit is not None and (now - hit[0]) < ttl:
            # 与 _input_images_cached 同一口径：**返回副本**。直接把缓存里那个 dict
            # 交出去，任何调用方改一下（补个字段、排序）就污染了 TTL 内的所有请求。
            return json.loads(json.dumps(hit[1]))
    names = _lora_list()
    payload = {"ok": True, "loras": names, "suggested": _h3_lora_suggest(names)}
    with _preview_lock:
        store["v"] = (now, payload)
    return json.loads(json.dumps(payload))


_lora_cache = {}


# ---------------------------------------------------------------------------
# /h3/input_images —— 参考图选择器
# ---------------------------------------------------------------------------
def _input_images(limit=400) -> list:
    import folder_paths

    root = folder_paths.get_input_directory()
    out = []
    # input 树下可能有不可读的子目录；不给 onerror 时 os.walk 会自己打
    # "Permission denied" 警告（2026-12-01 每次提交都刷 5 条），却只是
    # 少几张参考图。这里静默跳过读不动的目录，不影响其余结果。
    for dirpath, _, files in os.walk(root, onerror=lambda err: None):
        for fn in files:
            if not fn.lower().endswith((".png", ".jpg", ".jpeg", ".webp",
                                        ".bmp", ".gif")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), root).replace("\\", "/")
            try:
                mtime = os.path.getmtime(os.path.join(dirpath, fn))
            except OSError:
                mtime = 0.0
            out.append({"name": rel, "mtime": mtime})
            if len(out) >= limit:
                break
        if len(out) >= limit:
            break
    out.sort(key=lambda item: -item["mtime"])
    return [{"name": item["name"]} for item in out]


def _input_images_cached(ttl: float = 8.0) -> list:
    """/h3/input_images 的带缓存版本（8s TTL）。

    这一段是所有只读端点里最贵的：``os.walk`` 整棵 input 树 + **每个文件一次
    ``os.path.getmtime`` 系统调用**，只为拿到一个按新到旧排序的文件名列表。
    input 目录往往有几百上千张图，而面板每重建一次参考图版块就拉一次。
    TTL 取 8s：同一轮编辑里的重复请求全部命中，而用户刚拖进来的新图最多
    8 秒后就会出现在列表里 —— 这个延迟对"挑一张参考图"完全无感。
    """
    now = time.time()
    with _preview_lock:
        hit = _input_cache.get("v")
        if hit is not None and (now - hit[0]) < ttl:
            return [dict(item) for item in hit[1]]
    names = _input_images()
    with _preview_lock:
        _input_cache["v"] = (now, names)
    return [dict(item) for item in names]


_input_cache = {}


# ---------------------------------------------------------------------------
# /h3/session —— 时间线模块：这个会话已有哪些段（面板只吃 index/url/mtime）
# ---------------------------------------------------------------------------
def _session_dirs():
    """会话目录根列表（**查找用**，第一个永远是当前实例的真实落盘根）。

    这里**绝不能硬编码路径**。用户是自定义 ComfyUI，输出目录可能是
    ``<ComfyUI>/output``，也可能是别的；只有 ``folder_paths.get_output_directory()``
    才知道当下这一份实例把东西写到哪。以前这里写死过 ``<ComfyUI>/output`` 和
    ``<另一份安装>/output``，实例一换就指错地方，表现为
    「会话目录不存在」或者反过来「找到一堆别人的旧目录」。

    Session 类（marquee_director/session.py）也是用同一个函数拼目录的，
    所以这里跟着它走就永远和真实落盘位置一致。

    ★ 为什么还要追加第二个根（历史遗留根）
    ---------------------------------------
    ComfyUI Desktop 的 ``--output-directory`` 是**可变的**：同一台机器上它先
    指向 ``<另一份安装>/output``，后来改成 ``<ComfyUI>/output``，
    而更早还用过「不带 --output-directory」的裸 CLI 启动。三段时间各自把
    会话写进了三棵不同的目录树。用户隔天点「断点渲染」时，查找只认当下这
    一个根 → 在当时的 ``<ComfyUI>/output/h3_continuous`` 里找不到昨天那批 seg_NN.mp4 →
    ``done=0`` → 表面上就是「断点渲染又从第 1 段开始」（真实历史在
    ``<base_path>\\output\\h3_continuous`` 下）。

    第二个根 = ``folder_paths.base_path`` + ``output`` —— 这是
    ``folder_paths`` 里 ``output_directory = os.path.join(base_path, "output")``
    的同一条推导式，**同样是配置派生，不是写死**；``base_path`` 又是
    ``--base-directory`` 或 ComfyUI 安装目录本身。没传 ``--output-directory``
    的实例正好落在这里，所以它能覆盖「裸 CLI 时代」的产物。

    根的推导只有 :func:`_session_dir_candidates` 这一份，这里只做"只扫存在的"
    这一层过滤 —— 推导写两处必然分叉。
    """
    return [root for root in _session_dir_candidates() if os.path.isdir(root)]


def _session_dir_candidates():
    """会话目录根的**候选全集**（不管此刻在不在盘上）。

    ★ 为什么与 :func:`_session_dirs` 分开（2026-12-21）：查找只需要扫**存在**的
      根，但"会话目录不存在"那条诊断必须报出**打算查**的那些根 —— 恰好在一台
      还没渲过任何段的新机器上，"存在的根"是空集，于是 ``looked_in`` 报成
      ``[]``。而 API 契约里那个字段写的就是"**「会话目录不存在」时唯一线索**"
      —— 它在最需要开口的时候恰好什么都不说（本机实测：输出目录改指
      ``D:\\output`` 之后，离线测试里它就是空的）。

    查得到查不到照旧由 :func:`_session_dirs` 决定（只扫存在的）；这里只负责
    "打算查哪儿"这份清单。根的推导只有这一份 —— 推导写两处必然分叉，而分叉
    出来的分叉正是"会话找不到"这类症状的常见来源。
    """
    try:
        import folder_paths

        from . import session as _sess
        # 当前真实落盘根 = 渲染写它的那个根，同一个函数算的，不会再分叉。
        roots = [_sess.store_root()]
        # 历史遗留根：与当前 output_directory 同源推导（<base_path>/output）。
        base = getattr(folder_paths, "base_path", "") or ""
        if base:
            legacy = os.path.join(base, "output", _sess.ROOT)
            if os.path.normcase(legacy) not in [os.path.normcase(r) for r in roots]:
                roots.append(legacy)
    except Exception:
        return []
    return roots


def _session_name_candidates(name: str):
    """展示用统一会话名 → 磁盘目录名的候选列表（精确名永远排第一）。

    ``derive_session_name`` 对外发的是 ``<剧本名>_vN``，而 ``resolve_session_dir``
    落盘时把 ``_vN`` 剥回 ``vN``，目录是 ``<输出根>/<剧本名>/vN/``。面板拿展示名
    来查时，``_find_session`` 以前只试原名，于是统一名一个也命中不了 —— 时间线
    永远显示「会话目录不存在」，已渲的 seg_NN.mp4 一张都回不来。

    还有第二种分叉：面板从 ①-A 源 PACK 的 Project 取剧本名（可能带「（副标题）」），
    而 ①-B 前面夹着「剧本英译」，解析器实际吃到的是英译后的文本，剧本名会短一截
    （实测：面板算 ``曹贼的性价比_影视级运镜_连续衔接版_v1``，渲染落的是
    ``h3_continuous/曹贼的性价比/v6``）。这里按「全角括号前的主名 → 下划线逐段
    缩短」补候选，让面板能找回同一个剧本的会话，而不用猜一个假目录。

    候选只是**查找线索**：每项仍走 ``_find_session`` 原来的目录存在性判据，
    绝不 new 目录，也不接受 ``..`` / 绝对路径（由调用处的 ``_safe_rel`` 把关）。
    """
    from .session import sanitize, split_v_serial

    raw = str(name or "").strip()
    out = []

    def add(value):
        text = str(value or "").strip()
        if text and text not in out:
            out.append(text)

    add(raw)
    add(sanitize(raw))
    script, serial = split_v_serial(raw)
    if script:
        # 精确版本优先：请求 ``剧本_v5`` 时必须先落到 ``剧本/v5``，
        # 只有那个版本目录不存在时才退回该剧本的最新一版（展示名里的 v 序列号
        # 可能已经过时）。顺序反了会把用户明确点名的旧版显示成新版。
        if serial:
            add("%s/%s" % (sanitize(script), serial))
        add(script)
        add(sanitize(script))
        # 副标题剥壳：Project（副标题）→ Project；Project_副标题 → Project。
        # 从长到短试，精确名始终优先，短名只在长名没命中时才兜底。
        short = re.split(r"[（(]", script, 1)[0].strip()
        prefixes = []
        if short and short != script:
            prefixes.append(short)
        parts = [p for p in re.split(r"[_ ]+", script) if p]
        for i in range(len(parts) - 1, 0, -1):
            prefixes.append("_".join(parts[:i]))
        for pref in sorted(set(prefixes), key=len, reverse=True):
            if serial:
                add("%s/%s" % (sanitize(pref), serial))
            add(pref)
            add(sanitize(pref))
    return out


def _find_session(name: str):
    """按会话名找目录。

    ★ **必须用 session.sanitize 本尊**。这里原来抄了半份正则（只有
      ``[^A-Za-z0-9._-]+``，缺了后面的 ``strip("._")``），于是中文会话名
      ``曹贼的性价比_v18_en`` 被算成 ``_v18_en``，而 Director 真正建的目录是
      ``v18_en``（前导下划线被 strip 掉了）——差一个字符，永远找不到，时间线
      模块就会一直显示「会话目录不存在」。

    ★ 直接从 ``session`` 取，不在本模块里另算一遍：``session`` 顶部 ``from
      .core.naming import sanitize``，与 ``core.naming`` 是同一个函数对象。面板
      这条 HTTP 路径没有任何理由出现第二套正则 —— 一旦分叉就是"渲染写 A 目录、
      面板查 B 目录"。"全包只有一套实现"由 :func:`_session_name_homogeneous`
      随每次响应持续守着。
    """
    from .session import sanitize

    raw = (name or "").strip()
    # ★ 统一名 <剧本>_vN 与「源 PACK 剧本名带副标题、英译后变短」两种分叉
    #   都在这里归一成候选；精确名仍在最前，原行为逐字不变。
    candidates = _session_name_candidates(raw)
    # ★ 这个名字来自 HTTP 查询参数，会直接拼进路径。**不许往上走**。
    #   ``<总根>/<剧本名>/<版本名>`` 之后面板可以填 "剧本/版本" 这种带分隔的
    #   精确名，所以不能一律禁止分隔符，但 ".." 与绝对路径必须挡掉：
    #   _session_state 会把命中目录列出来并回给前端。
    def _safe_rel(c):
        # 允许 "剧本/版本" 这种嵌套名，但只允许相对、无盘符、无 "."/".."
        # 组件。★ 2026-12-03：``os.path.isabs('C:foo')`` 在 Windows 上是
        # False（盘符相对），旧判据放过它；拼进 root 后会变成怪异路径。
        # 统一按两套分隔符拆组件再判，跨平台语义一致。
        if not c or os.path.isabs(c) or os.path.splitdrive(c)[0]:
            return False
        parts = [p for p in re.split(r"[\\/]+", c) if p]
        return bool(parts) and all(p not in (".", "..") for p in parts)

    candidates = [c for c in candidates if _safe_rel(c)]
    # 兜底：目录名被截断到 64 字符时，按前缀再找一次
    if raw and len(raw) > 64:
        candidates.append(sanitize(raw)[:64])
    flat = sanitize(raw).lower().replace("_", "")

    # ★ _session_dirs() 提到循环外：它每次都要 import folder_paths、读配置、
    #   对每个根做 isdir。原来它在 `for cand in candidates` 里面，一个会话名
    #   要重复算 2~3 遍同样的目录列表（面板每次拉 /h3/session 都重来一轮）。
    #   顺带把只在兜底里用到的 flat 也提到循环外 —— 它同样调了一次 sanitize。
    roots = _session_dirs()
    for root in roots:
        for cand in candidates:
            # 1) 老的单层布局：<总根>/<会话名>
            path = os.path.join(root, cand)
            if os.path.isdir(path):
                # ★ 但两层布局下这个名字也可能是**剧本夹**
                #   （<总根>/<剧本名>/<版本名>）。直接返回剧本夹的话，
                #   _session_state 会在它里面找 seg_NN.mp4 —— 一个都没有，
                #   面板于是 done=0、缩略图全空，而真实的段就在下一层。
                #   实测：name='汴京军议_EP002_牵羊' 返回剧本夹本身、
                #   disk_count=0，而它底下的 EP02v3 里有 3 段。
                from . import session as _sess

                if _sess.is_session_dir(path, allow_empty=True):
                    return os.path.normpath(path)
                hit = _nested_session(root, cand, match_parent=True)
                if hit:
                    return os.path.normpath(hit)
                return os.path.normpath(path)
            # 2) 现行两层：<总根>/<剧本名>/<版本名>。先按版本名找，再放宽到
            #    "用户填的是剧本名" —— 那种情况下取最新的一版，面板才有东西可显示。
            hit = _nested_session(root, cand)
            if hit:
                return os.path.normpath(hit)
        # 最后再放宽：不区分大小写 + 去下划线比一遍（两种布局都试）。
        # ★ 必须先确认**这个夹子的名字就是要找的名字**，再决定把它当会话目录
        #   还是剧本夹。原来这里对根下**每一个**剧本夹都调一次
        #   ``_nested_session(match_parent=True)``，而那个调用压根不看 cand ——
        #   夹子底下只要有版本目录就返回最新的一版。于是任何找不到的名字都会
        #   落到"磁盘上最新的那个会话"：实测 name=''、'zzz_nonexistent_xyz'、
        #   '../../Windows' 全部解析成 EP02v3，时间线于是显示**别的剧本**的
        #   缩略图与进度，甚至对一份从没渲过的 PACK 报「✓ 完成」。
        if flat:
            try:
                for entry in os.listdir(root):
                    path = os.path.join(root, entry)
                    if not os.path.isdir(path):
                        continue
                    if entry.lower().replace("_", "") != flat:
                        continue
                    # 名字对上了：老的单层布局里它就是会话目录本身；两层布局里
                    # 它是剧本夹，取该剧本下最新的一版（面板收到剧本名时也该
                    # 有东西可显示，而不是"会话目录不存在"）。
                    return os.path.normpath(
                        _nested_session(root, entry, match_parent=True) or path)
            except OSError:
                pass
    return None


def _nested_session(root, name, match_parent=False):
    """在 ``<总根>/<剧本名>/`` 下面找版本目录。

    ``match_parent=False``：``name`` 是版本名，找 ``<root>/<任意剧本>/<name>``，
    多个剧本命中时取修改时间最新的那个（用户同时在两部剧本里用了 ``r1`` 这种
    通用版本名，这是常事）。
    ``match_parent=True``：``name`` 是**剧本夹名**，返回该剧本下最新的一版 ——
    面板收到的是剧本名时也该有东西可显示，而不是"会话目录不存在"。
    """
    try:
        parents = [name] if match_parent else os.listdir(root)
    except OSError:
        return None
    best, best_mtime = None, -1.0
    for parent in parents:
        base = os.path.join(root, parent)
        if not os.path.isdir(base):
            continue
        if match_parent:
            leaves = [os.path.join(base, sub) for sub in sorted(os.listdir(base))
                      if os.path.isdir(os.path.join(base, sub))]
        else:
            leaves = [os.path.join(base, name)]
        for leaf in leaves:
            try:
                if not os.path.isdir(leaf):
                    continue
                m = os.path.getmtime(leaf)
            except OSError:
                continue
            if m > best_mtime:
                best, best_mtime = leaf, m
    return best


def _view_subfolder(path):
    """会话目录相对 **ComfyUI 输出根** 的路径（``/view?subfolder=`` 要的正是它）。

    ★ 以前这里写的是 ``relpath(path, dirname(dirname(path)))`` —— 单层布局下
      分母正好是输出根，两层布局（``<输出根>/h3_continuous/<剧本>/<版本>``）下
      分母变成了 ``h3_continuous``，算出来的 subfolder 少一层，
      于是每一段的预览图 404，面板只剩一排空白缩略图。相对基准只有一个正解：
      ``session.output_root()``。
    """
    _sess = None
    try:
        from . import session as _sess_mod
        _sess = _sess_mod
        root = _sess.output_root()
    except Exception:
        root = os.path.dirname(os.path.dirname(os.path.normpath(path)))
    try:
        return os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        # ★ Windows 上**跨盘符**时 relpath 不给相对路径，直接抛 ValueError
        #   （实测：会话目录在 C: 的临时夹、输出根在 E:）。这个函数在
        #   _session_state 的每段循环里被调用，一抛整个 /h3/session 就 500 ——
        #   面板一段已渲都拿不到，表现为"时间线全空"。而 _session_dirs() 本来
        #   就可能返回**另一个根**（历史遗留根 = base_path/output），所以这条
        #   路径在生产里也走得到，不只是测试环境问题。
        #   退回按路径本身推：从 h3_continuous 那一层往下就是 subfolder。
        parts = os.path.normpath(path).split(os.sep)
        marker = getattr(_sess, "ROOT", None) or "h3_continuous"
        if marker in parts:
            return "/".join(parts[parts.index(marker):])
        return os.path.basename(path)


#: manifest 里「这段质检没放过」的判决 → 下发给面板的 ASCII 标记。
#: 只列**不干净**的判决（字幕 skipped / exhausted / copy，语音 skipped / mismatch /
#: exhausted）；``clean`` 与「字段缺失」都是不用吭的（缺字段 = 门控没开
#: 或这条路径没验过，见 ``subtitle_qc`` / ``dialogue_qc`` 的三态约定）。
QC_BAD_FLAGS = {
    ("subtitle_qc", "skipped"): "subtitle_skipped",
    ("subtitle_qc", "exhausted"): "subtitle_exhausted",
    # 2026-12-24 第四态：扫到了、认出来是**本段台词被画进画面**、按
    # MARQUEE_SUBTITLE_QC_COPY 止损不再重烧 —— 带病交付，必须让面板出声。
    ("subtitle_qc", "copy"): "subtitle_copy",
    ("dialogue_qc", "skipped"): "dialogue_skipped",
    ("dialogue_qc", "mismatch"): "dialogue_mismatch",
    ("dialogue_qc", "exhausted"): "dialogue_exhausted",
}


def _segment_qc_flags(rec) -> list:
    """把一段 manifest 记录压成「这段哪里不干净」的标记列表（可为空）。

    ★ 2026-12-05（第 7 轮 F-A）：质检判决以前只进控制台日志 —— 日志按大小轮转
      （comfyui_8189.log / .prev.log / .prev2.log），一段「重渲 3 次仍烧字」的成品
      和一段干净的成品在面板上长得一模一样，人工复核只能凭运气翻日志。三态本来就
      写在 manifest 里，这里把它抬到契约上。
    ★ 下发的是 ASCII 标记、不是中文句子：见上面 ``_session_state`` 里「中文文案不该
      是 API 契约的一部分」那条 —— 面板要按标记分支，改措辞不能改坏判据。人话文案
      在前端（h3_director.js 的 SEG_QC_TEXT）。
    """
    if not isinstance(rec, dict):
        return []
    flags = []
    for key in ("subtitle_qc", "dialogue_qc"):
        flag = QC_BAD_FLAGS.get((key, str(rec.get(key) or "")))
        if flag:
            flags.append(flag)
    return flags


def _session_state(name: str, planned_segs=None) -> dict:
    path = _find_session(name)
    if not path:
        # ★ error_code 是给**代码**判的，error 是给**人**看的（见 web/js 里的
        #   SESSION_NOT_FOUND）。以前面板用 /会话目录不存在/ 正则去认这条结果，
        #   于是"改一句中文措辞"就能让断点续渲的逻辑静默失效 —— 中文文案不该是
        #   API 契约的一部分。
        return {"ok": False, "error": "会话目录不存在：%s" % name,
                "error_code": SESSION_NOT_FOUND, "segments": [],
                # 查过哪些根：面板只按 error_code 分支，这几个路径是给人看的。
                # ★ 报**候选全集**而不是"当前存在的那些"（2026-12-21）：新机器上一个
                #   会话目录都还没建时，存在的那批根是空集 → 报成 []，而这一栏正是
                #   「会话目录不存在」时唯一的线索，不能在最需要它开口时沉默。
                "debug": {"looked_in": _session_dir_candidates()}}
    from . import session as _sess

    manifest = None
    mpath = os.path.join(path, "manifest.json")
    try:
        with open(mpath, encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError):
        pass
    records = (manifest or {}).get("segments") or []
    # manifest 的 ``index`` 是**段循环序（0 起）**，磁盘 seg_NN 是 1 起；老记录可能
    # 压根没有 index 字段，退回列表位置。对齐靠这张表，别在循环里写位置索引。
    rec_of = {}
    for i, rec in enumerate(records):
        if isinstance(rec, dict):
            rec_of[rec["index"] if isinstance(rec.get("index"), int) else i] = rec
    segs = []
    for fn in sorted(os.listdir(path)):
        match = re.match(r"^seg_(\d+)\.mp4$", fn)
        if not match:
            continue
        index = int(match.group(1))
        full = os.path.join(path, fn)
        try:
            st = os.stat(full)
        except OSError:
            continue
        # ★ 面板只吃 index / url / mtime（+ file 给人看）。这里曾经还下发
        #   prompt / speakers / planned_seconds（来自一个按段读
        #   panel.json / storyboard.json）与 seconds（ffprobe 现测）：
        #   时间线每一格的「讲了什么」实际是前端按**当前 PACK** 算的
        #   （h3_director.js 的 segBrief），磁盘存档那份摘要从下发那天起没被
        #   读过；seconds 则是 v20 自查 P2 那条"按段 fork ffprobe"的源头。
        #   删掉的不只是三个键，还有每次轮询都要 open + json.load 几百 KB
        #   存档的开销 —— 别再为了"以后可能用"把它加回来，要用就连带把前端
        #   读法一起加（tests/test_api_contract.py 会问谁在读）。
        segs.append({
            "index": index,
            "file": fn,
            "url": "/view?filename=%s&subfolder=%s&type=output"
                   % (fn, _view_subfolder(path)),
            "mtime": round(st.st_mtime, 3),
            "size": st.st_size,
            # 质检不干净的标记（空列表 = 没有需要人工复核的判决）。列表而不是可选
            # 键：段条目结构不随质检状态变形，前端不用防"这个键今天有没有"。
            "qc": _segment_qc_flags(rec_of.get(index - 1)),
        })
    # ★ 2026-12-05（第 6 轮 N3）：0 字节的 seg_NN.mp4 是"崩在编码中途"留下的壳子。
    #   `/view` 那边本来就拒绝服务空文件（本文件 size<=0 分支），可这条列表以前照
    #   把它算成**已渲**：面板的 doneSet 只看有没有 url（h3_director.js 的
    #   absorbSession），于是播放器是个坏块、链子看着是完整的，断点续渲更不会从这
    #   里接上。现在 url 照发（`contracts/api.py` 的 required 里有它，段条目结构不
    #   能随文件大小变形），但 `size` 为 0 的既不进 `done`，前端也跳过 —— 重跑自然
    #   从这一段接上。条目本身保留：磁盘段数参与上面的段数漂移判据，删条目会凭空
    #   少一段、误报「PACK 改过」。
    broken = [s["index"] for s in segs if s["size"] <= 0]
    if broken:
        log("session %s: %s 是 0 字节，按未渲处理（面板不会把它们算进已渲）",
            os.path.basename(path),
            ", ".join("seg_%02d.mp4" % i for i in broken))
    # 断点续渲会从第几段接着跑：只数从 1 开始连续的那几段。
    done = 0
    for seg in segs:
        if seg["index"] == done + 1 and seg["size"] > 0:
            done += 1
        else:
            break
    joined = os.path.join(path, "%s.mp4" % os.path.basename(path))
    # ★ 段数漂移探测（2026-10-14）：磁盘段号是**渲染顺序号**，它与面板的
    #   「本批次分镜序号」同义的前提是 PACK 版本没变。用户改过 PACK（切分点
    #   漂移，实测旧版 S04a/S04b → 新版 S07a/S07b）后，磁盘 21 段 vs 面板 20
    #   段，seg_NN 与面板第 NN 段不再对应 —— 段块视频张冠李戴，doneSet 还会
    #   多出幽灵段让进度条虚高（截图实况：已渲 20/20，磁盘却有 seg_21）。
    #   manifest 可能已被清理扫掉（用户实况就没有 manifest），没有键可逐一
    #   比对，所以由调用方把面板当前段数带进来，两边一对即可判定。
    # ★ 2026-10-18 用户实况（首渲假阳性）：会话刚开始渲、一次刷新落在第一段
    #   落盘前 → 磁盘 0 段 vs 面板 20 段，横幅喊「PACK 改过？缩略图错位」——
    #   可磁盘上什么都没有，无从错位。漂移判据成立的前提是**两边都有段**：
    #   磁盘 0（未渲 / 已被清理）或面板 0（PACK 未解析）时无可比对，判 False。
    #   渲染途中 1..N vs planned 的前端抑制见 h3_director.js absorbSession
    #   的 _running 门（进行中的计数差距是正常进度，不是漂移）。
    planned = None
    if planned_segs is not None:
        try:
            planned = max(0, int(planned_segs))
        except (TypeError, ValueError):
            planned = None
    # ★ 面板契约只有 ``ok / segments / done / disk_count / drift``。
    #   其余归进 ``debug``：仍是每次响应都下发（curl 与控制台里能直接看，
    #   name_homogeneous 那类哨兵就得活在生产里），但**前端不许读** ——
    #   由 tests/test_api_contract.py 双向钉住（面板读了 debug 会红，
    #   后端往里塞了面板在读的键也会红）。分成两层是为了让"这是给谁看的"
    #   写在响应本身上，而不是只写在注释里等下一个人没看见。
    return {
        "ok": True,
        "segments": segs,
        "done": done,
        "disk_count": len(segs),
        # 磁盘段总数 / 是否漂移。drift=True 时前端必须**显式警示**而不是假装
        # 对齐（处置见前端的 absorbSession）。判据要求两边都非空：磁盘 0 段
        # （首渲未出片 / 已清理）或面板 0 段（PACK 未解析）时没有可比对对象，
        # 判 False —— 见上方 2026-10-18 注释。
        # ★ 2026-10-23：**连续前缀不算漂移**。磁盘是 1..N 且 N < planned，
        #   那是「渲到一半停了」（用户取消 / 报错 / 关机），不是「PACK 改过」。
        #   实测一次 9 段的渲染在第 5 段被取消，面板于是对着一份**没改过**的
        #   PACK 喊「磁盘 4 段 ≠ 当前分镜 9 段（PACK 改过？）已渲缩略图与段号
        #   可能错位」—— 把"没渲完"说成"数据错了"，用户会去重跑一个本来只要
        #   断点续渲的会话。前端 absorbSession 只在 _running 时抑制这条横幅，
        #   而中断之后恰恰**不在** running，所以抑制不住。
        #   真正的漂移只有两种：磁盘段数**超过**计划（旧版多切了几段，seg_NN
        #   与面板第 NN 段从此错开），或磁盘段号不是从 1 开始的连续前缀
        #   （中间缺号 → done < disk_count，段号已经对不上）。
        "drift": bool(planned and len(segs) > 0
                      and (len(segs) > planned or done != len(segs))),
        "debug": {
            "session": os.path.basename(path),
            # 剧本名（两层布局的上一级夹）；老的单层布局为空字符串。
            "script": _sess.script_of(path),
            "dir": path,
            "joined": (os.path.basename(joined)
                       if os.path.exists(joined) else ""),
            "manifest_segments": len(records),
            "planned_segs": planned,
            # 落盘名与查找名是否共用**同一个** sanitize 函数对象。
            # 这两侧一旦分叉，渲染写 A 目录、面板查 B 目录，表现为「断点渲染又从第 1
            # 段开始」以及修复节点抛 "segment 1 has no handoff clip"。以前靠 import
            # 期的 monkey-patch 缝合（顺序相关，随时会解），现在 common 里已经没有
            # 第二套正则，这个字段退化成"哪天有人再抄一份正则"的哨兵。
            "name_homogeneous": _session_name_homogeneous(),
        },
    }


def _session_name_homogeneous() -> bool:
    """True = 全包只有一套归一化实现。

    ★ ``common`` 门面删掉之后，这条的意义也跟着变了：以前验的是"门面转发的还是
      不是本尊"，现在验的是"**有没有哪个模块自己另抄了一份 sanitize**"。分叉的
      后果是渲染写 A 目录、面板查 B 目录 —— 表现成"断点渲染又从第 1 段开始"和
      修复节点抛 ``segment 1 has no handoff clip``，所以它值得随每次响应带着走，
      而不是只活在测试里。

      判据是**已加载模块的 ``__dict__``**：凡是把这两个名字绑成了别的对象的包内
      模块，一律算分叉。``from .core.naming import sanitize`` 绑的是同一个函数
      对象，不会被误伤；改名别名（``_safe_session_name``）不在监视名单里，那种
      "换个名字另写一份"由 ``tests/test_layering.py`` 的 AST 扫描兜。
    """
    try:
        from . import session as _sess
        from .core.naming import safe_session_name as _canon_safe, sanitize as _canon

        if _sess.sanitize is not _canon or safe_session_name is not _canon_safe:
            return False
        prefix = (__package__ or "") + "."
        for name, mod in list(sys.modules.items()):
            if not name.startswith(prefix) or mod is None:
                continue
            ns = getattr(mod, "__dict__", None)
            if not ns:
                continue
            if ns.get("sanitize", _canon) is not _canon:
                return False
            if ns.get("safe_session_name", _canon_safe) is not _canon_safe:
                return False
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 注册
# ---------------------------------------------------------------------------
_registered = False


# ---------------------------------------------------------------------------
# /h3/status 的历史状态判定
# ---------------------------------------------------------------------------
# ComfyUI 给"用户点了取消"专门发的事件名（``execution.py:719``）。真实失败走
# 另一条分支发 ``execution_error``（``execution.py:732``），两者互斥。
INTERRUPT_EVENT = "execution_interrupted"


def _has_event(messages, event: str) -> bool:
    """``status["messages"]`` 里出现过这个事件吗。

    这份数据有两种形状：内存里的 history 存的是 ``add_message`` 追加的
    **元组** ``("execution_interrupted", {...})``（``execution.py:702``），重启后
    从数据库读回来的则是 JSON 反序列化出的**列表**。所以只认"第一个元素等于
    事件名"，别按 ``msg["event"]`` 那种字典形状取值 —— 那压根不是它的结构。
    """
    for msg in messages or ():
        if isinstance(msg, (list, tuple)) and msg:
            if msg[0] == event:
                return True
    return False


def history_state(status) -> str:
    """把 history 记录的 ``status`` 翻成面板用的状态词：success / error /
    **interrupted** / unknown。

    ★ 为什么必须有 interrupted 这一档（2026-12-04 核）：主循环把
      ``status_str`` 写成 ``'success' if e.success else 'error'``
      （``main.py:389-393``），而用户中途点「取消」时 ``e.success`` 是 False ——
      于是**主动停止和节点崩溃在 status_str 上完全同一个值**。面板按 status_str
      显示，用户看到的就是「渲染失败」，接着就不敢点断点续渲了（他以为崩了，
      其实是自己停的）。而这两件事在 ``messages`` 里本来是分得开的，所以不必
      动 ComfyUI：从 status_str=error 里把带 execution_interrupted 的那批挑出来。
    """
    if not isinstance(status, dict):
        return "unknown"
    st = str(status.get("status_str") or (
        "success" if status.get("completed") else "unknown"))
    if st == "error" and _has_event(status.get("messages"), INTERRUPT_EVENT):
        return "interrupted"
    return st


# ---------------------------------------------------------------------------
# /h3/pack_rebuild —— PACK 实时编辑器：把编辑后的六字段回写进整份 PACK
# ---------------------------------------------------------------------------
def _reject_missing_lang(text: str, lang):
    """这份 PACK 没有 ``lang`` 那一侧内容时，返回"不改文本"的拒绝结果。

    两个写回端点（``_pack_rebuild`` / ``_pack_apply_block``）的守卫逐字相同，
    合成一处 —— 拦截判据一旦分叉，就会出现"一个拦了另一个没拦"的静默数据
    损坏（实测 PACK 44079 → 31643 字符、S01 英文正文清零）。
    """
    if pp.lang_section_available(text or "", lang):
        return None
    return {
        "ok": False, "text": text or "", "unchanged": True,
        "warning": "这份 PACK 没有「%s」版块，本次编辑未写回（原文一字未改）。"
                   "现行 minimax-h3-shot-segment 技能只交付英文单版。"
                   % ("中文" if lang == "zh" else "英文"),
    }


def _pack_rebuild(text: str, segments: list, lang=None) -> dict:
    """segments=[{"index": n, "fields": {...}}] → 重拼后的 PACK 文本。

    ``lang`` 透传给 ``pp.rebuild_pack``：``"zh"``/``"en"`` 命中对应语言版块，
    ``None`` 命中最后一次出现的段标题（双语 PACK 默认英文版）。

    ★ 指定了 ``lang`` 但这份 PACK 里没有那一侧内容时，**不改文本**，回一个
    带 ``warning`` 的结果让前端说清楚。见 ``_reject_missing_lang``。
    """
    blocked = _reject_missing_lang(text, lang)
    if blocked is not None:
        return blocked
    rebuilt = pp.rebuild_pack(text or "", segments, lang)
    return {"ok": True, "text": rebuilt}


def _pack_apply_block(text: str, blocks: list, lang=None) -> dict:
    """blocks=[{"index": n, "body": "整段六段式正文"}] → 原样整块替换后的 PACK。

    「一个文本框装整段提示词」的编辑通道：不拆字段、不规范化，body 原样写回。
    ``lang`` 的缺失侧拦截同 ``_pack_rebuild``。
    """
    blocked = _reject_missing_lang(text, lang)
    if blocked is not None:
        return blocked
    rebuilt = pp.rebuild_pack_block(text or "", blocks, lang)
    return {"ok": True, "text": rebuilt}


def _cross_site(request) -> bool:
    """POST 的跨站守卫。

    ComfyUI 默认无鉴权，因此任何网页都能向 127.0.0.1:8188 发 POST。
    浏览器对跨站 POST 会带 ``Origin``；同源面板带的 Origin 与 Host 一致，
    curl / 脚本不带 Origin（本地工具仍可用）。只有两者都给出且不一致时才拒。
    这不替代鉴权，只是把「点开恶意网页就清掉会话」这类 CSRF 挡在门外。
    """
    origin = request.headers.get("Origin")
    if not origin:
        return False
    # ``Origin: null`` 来自沙箱 iframe / file:// 页面 —— 任何网页都能造出它，
    # 且没有 host 可对账。以前 yarl 解析出 host=None 后判 False（放行），
    # 等于给恶意页面留了一扇后门。
    if str(origin).strip().lower() == "null":
        return True
    try:
        from yarl import URL
        host = URL(origin).host
    except Exception:
        try:
            host = str(origin).split("://", 1)[-1].split("/", 1)[0].split(":")[0]
        except Exception:
            return True
    if not host:
        return True
    raw_req_host = str(request.host or "")
    if raw_req_host.startswith("["):
        req_host = raw_req_host[1:].split("]", 1)[0]
    else:
        req_host = raw_req_host.split(":", 1)[0]
    return host.lower() != req_host.lower()


def register() -> bool:
    """注册 HTTP 路由。可重复调用；失败返回 False（不影响节点本身可用）。"""
    global _registered
    if _registered:
        return True
    try:
        from server import PromptServer
    except Exception:
        return False
    srv = PromptServer.instance
    if srv is None:
        return False
    routes = srv.routes

    @routes.get("/h3/preflight")
    async def h3_preflight(request):
        """只读体检。带 30s 缓存：模型目录扫描不便宜，而面板会反复打开。

        ``?refresh=1`` 显式绕过缓存（对应面板上的「重新检查」按钮）。
        失败也回一个结构完整的 unknown 报告 —— 前端永远拿得到可渲染的 JSON。
        """
        from . import preflight as pf

        force = str(request.query.get("refresh", "")).lower() in ("1", "true", "yes")
        now = time.monotonic()
        cached = _preflight_state.get("data")
        if (not force and cached is not None
                and now - _preflight_state.get("stamp", 0) < _PREFLIGHT_TTL):
            return web.json_response({"ok": True, "cached": True, "report": cached})
        try:
            report = await asyncio.to_thread(pf.collect)
            _preflight_state["data"] = report
            _preflight_state["stamp"] = time.monotonic()
            return web.json_response({"ok": True, "cached": False, "report": report})
        except Exception as exc:
            log("preflight: 体检失败：%s", exc)
            return web.json_response({
                "ok": False,
                "error": str(exc),
                # ★ 兜底上下文用 :func:`preflight.live_context` 现取，而不是在这里手抄
                #   一份字面量（2026-12-02 自查）：手抄那份漏了 ``decode`` 和 ``optional``
                #   两格，于是 ``collect`` 拿到 ``None`` 后，**抗花屏那一项检查在无数据时
                #   报的是 OK**。偏偏这条兜底路径最容易出现在环境有问题的时候 —— 体检
                #   在最需要它的时刻替用户把红灯说成了绿灯。live_context 每一格都自己
                #   try 过，坏一格不影响其余检查，正是为这种场合准备的。
                "report": await asyncio.to_thread(
                    pf.collect, context=pf.live_context()),
            }, status=200)

    @routes.post("/h3/pack_preview")
    async def h3_pack_preview(request):
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        text = (payload or {}).get("text") or ""
        # 画布上 H3PromptPackParser 的控件值 —— 前端顺带传上来，好让预览与
        # 那个节点 execute 的口径完全一致（会话名候选顺序、缺省段长、自动修正、
        # 取哪一侧语言、以及编辑器写回的 pack_override）。
        # ★ 这些参数以前**一个都没读**：面板永远按 default_duration=11 /
        #   auto_fix=True / 英文侧 / 无视 override 解析，而节点按控件值渲染，
        #   两边静默分叉（表现为"时间线的秒数和 PACK 对不上"）。
        p = payload or {}

        def _num(key, default):
            try:
                return float(p.get(key))
            except (TypeError, ValueError):
                return default

        opts = {
            "session_name": str(p.get("session_name") or ""),
            "default_duration": _num("default_duration", 11.0),
            "language": p.get("language"),
            "pack_override": p.get("pack_override"),
        }
        if p.get("auto_fix") is not None:
            opts["auto_fix"] = bool(p.get("auto_fix"))
        opts["normalize"] = (True if p.get("normalize") is None
                             else bool(p.get("normalize")))
        try:
            return web.json_response(await asyncio.to_thread(_cached_preview, text, **opts))
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    # 面板不调用以下端点（纯前端路径取代了 pack_rebuild / pack_apply_block，
    # loras / input_images / dump_refs / cleanup 是 curl / 外部脚本能力，
    # dump_refs 的 docstring 明说"调试用"）。保留原因：外部工具与人工排查看。
    @routes.post("/h3/pack_rebuild")
    async def h3_pack_rebuild(request):
        """实时编辑器写回：body={"text": 原PACK, "segments":[{"index":n,"fields":{}}], "lang": "en"|"zh"|null}

        ``lang`` 指定回写哪一侧语言版块（双语 PACK）：``en`` 只改英文版、``zh`` 只改
        中文版、``null``/省略命中最后一次出现的段标题（默认英文版，Director 直接吃）。
        """
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        text = str((payload or {}).get("text") or "")
        segments = (payload or {}).get("segments") or []
        lang = (payload or {}).get("lang") or None
        if lang not in ("zh", "en"):
            lang = None
        try:
            return web.json_response(await asyncio.to_thread(_pack_rebuild, text, segments, lang))
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.post("/h3/pack_apply_block")
    async def h3_pack_apply_block(request):
        """整段正文写回：body={"text": 原PACK, "blocks":[{"index":n,"body":"整段正文"}], "lang":...}

        与 /h3/pack_rebuild 的区别：这里按「整块正文」原样替换（不拆六字段），
        对应前端「一个文本框装整段六段式提示词」的编辑形态。
        """
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        text = str((payload or {}).get("text") or "")
        blocks = (payload or {}).get("blocks") or []
        lang = (payload or {}).get("lang") or None
        if lang not in ("zh", "en"):
            lang = None
        try:
            return web.json_response(
                await asyncio.to_thread(_pack_apply_block, text, blocks, lang))
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.get("/h3/loras")
    async def h3_loras(request):
        """LoRA 下拉数据源。面板不调用（外部署名 / curl 用），数据源不变。"""
        try:
            return web.json_response(_loras_cached())
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc),
                                      "loras": []}, status=500)

    @routes.get("/h3/input_images")
    async def h3_input_images(request):
        """input 目录图片列表。面板不调用（早期「选已有」按钮已移除）。"""
        try:
            return web.json_response({"ok": True, "images": _input_images_cached()})
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc),
                                      "images": []}, status=500)

    @routes.get("/h3/dump_refs")
    async def h3_dump_refs(request):
        """调试用：把 H3Director 节点当前真实拿到的 ref_image_N 接线还原成文件名。

        **为什么有这个**：用户报"换参考图没用"，但前几轮排查发现，问题往往不是
        没换上去，而是**接到了错的槽位** —— 工作流里 LoadImage 节点的物理编号
        (731/732/...) 与 ref_image_N 的逻辑编号不一致，又没有直观的展示层。
        以前每次都得手动 curl /queue 然后写 Python 反查；这个端点把这件事固化下来。

        数据源（按新鲜度顺序，能找到几条就返回几条）：
            1. /queue 的 queue_running（含正在跑的完整 prompt）
            2. /queue 的 queue_pending（排队的）
            3. /history 最近 10 条（完成的）

        可选 query：
            node_id=700       只看这一个 H3Director 节点（其它 class_type 也认）
            max_history=10    最多翻多少条 history（默认 10，避免一次拉太多）
            session=xxx       只保留 session_name 含该子串的条目

        返回结构：
            {
              ok: true,
              found: N,                     # 命中的 H3 节点总数
              entries: [
                {
                  source: "queue_running" | "queue_pending" | "history",
                  prompt_id: "abc...",
                  node_id: "700",
                  class_type: "H3Director",
                  session_name: "曹贼的性价比_v18_en_v11",
                  refs: {
                    "ref_image_0": { upstream_node: "731", upstream_class: "LoadImage",
                                     filename: "Qwen_4View_sheet_00008_.png",
                                     link_kind: "loadimage" },
                    "ref_image_1": { upstream_node: "732", upstream_class: "LoadImage",
                                     filename: "krea2_identity_edit_00071_.png",
                                     link_kind: "loadimage" },
                    ...
                  }
                }
              ],
              hint: "..."
            }
        """
        import aiohttp                                   # noqa: F401  用现成 import
        # v20 自查 P1：原来这里用相对 URL "/queue" 请求自己，aiohttp 直接抛
        # "URL is missing scheme"，except 吞掉后 queue 永远为空 —— 面板在
        # 运行期的参考图溯源永远失效。用当前请求的 origin 拼绝对 URL。
        origin = str(request.url.with_path("/").with_query("")).rstrip("/")
        node_filter = (request.query.get("node_id") or "").strip()
        session_filter = (request.query.get("session") or "").strip()
        try:
            max_history = int(request.query.get("max_history") or 10)
        except Exception:
            max_history = 10
        max_history = max(1, min(max_history, 50))

        def _ref_for(prompt_dict, ref_value):
            """把 ref_image_N 的 link 还原成 {上游节点id, class_type, 文件名}。
            link 形态（按优先级）：上游 IMAGE 输出 / 直接字符串文件名 / 元组 (filename, ?)。"""
            link = ref_value
            upstream_node = None
            upstream_class = None
            filename = None
            link_kind = "unknown"
            if isinstance(link, list) and link:
                upstream_node = str(link[0])
                upstream = prompt_dict.get(link[0], {}) if isinstance(prompt_dict, dict) else {}
                upstream_class = upstream.get("class_type") if isinstance(upstream, dict) else None
                up_inp = upstream.get("inputs", {}) if isinstance(upstream, dict) else {}
                # LoadImage / LoadImageMask 系列的常见输入键
                for k in ("image", "filename", "image1"):
                    if k in up_inp and isinstance(up_inp[k], str):
                        filename = up_inp[k]; break
                # 复合键：image 是 list [filename, subfolder, ...]
                if not filename and "image" in up_inp and isinstance(up_inp["image"], list) and up_inp["image"]:
                    first = up_inp["image"][0]
                    if isinstance(first, str):
                        filename = first
                link_kind = "loadimage" if upstream_class in ("LoadImage", "LoadImageMask", "VHSLoadVideo", "ImageLoader") or filename else "image_link"
            elif isinstance(link, str):
                filename = link
                link_kind = "filename"
            return {"upstream_node": upstream_node, "upstream_class": upstream_class,
                    "filename": filename, "link_kind": link_kind}

        async def _fetch(session, url):
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as r:
                return await r.json(content_type=None)

        entries = []
        try:
            async with aiohttp.ClientSession() as session:
                # 1) queue
                try:
                    qd = await _fetch(session, origin + "/queue")
                except Exception as e:
                    qd = {}
                for src_key in ("queue_running", "queue_pending"):
                    for item in (qd.get(src_key) or []):
                        if not isinstance(item, list) or len(item) < 3:
                            continue
                        prompt_dict = item[2]
                        if not isinstance(prompt_dict, dict):
                            continue
                        for nid, node in prompt_dict.items():
                            ct = node.get("class_type") if isinstance(node, dict) else None
                            if ct != "H3Director":
                                continue
                            if node_filter and str(nid) != node_filter:
                                continue
                            ins = node.get("inputs", {}) if isinstance(node, dict) else {}
                            session_name = str(ins.get("session_name") or "")
                            if session_filter and session_filter not in session_name:
                                continue
                            refs = {}
                            for k, v in ins.items():
                                if "ref_images.ref_image_" in k:
                                    refs[k.replace("ref_images.", "")] = _ref_for(prompt_dict, v)
                            entries.append({"source": src_key, "prompt_id": item[1] if len(item) > 1 else None,
                                            "node_id": str(nid), "class_type": ct,
                                            "session_name": session_name, "refs": refs})
                # 2) history（最多 max_history 条）
                try:
                    hd = await _fetch(session, f"{origin}/history?max_items={max_history}")
                except Exception as e:
                    hd = {}
                for hid, h in list((hd or {}).items())[:max_history]:
                    prompt_dict = h.get("prompt", [None, None, {}])[2]
                    if not isinstance(prompt_dict, dict):
                        continue
                    for nid, node in prompt_dict.items():
                        ct = node.get("class_type") if isinstance(node, dict) else None
                        if ct != "H3Director":
                            continue
                        if node_filter and str(nid) != node_filter:
                            continue
                        ins = node.get("inputs", {}) if isinstance(node, dict) else {}
                        session_name = str(ins.get("session_name") or "")
                        if session_filter and session_filter not in session_name:
                            continue
                        refs = {}
                        for k, v in ins.items():
                            if "ref_images.ref_image_" in k:
                                refs[k.replace("ref_images.", "")] = _ref_for(prompt_dict, v)
                        entries.append({"source": "history", "prompt_id": hid,
                                        "node_id": str(nid), "class_type": ct,
                                        "session_name": session_name, "refs": refs})
        except Exception as exc:                          # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc), "entries": []}, status=500)

        hint = ("看每个 ref_image_N 的 filename —— 它就是那张图实际喂给 H3 的来源。"
                "如果看板显示的『图片2 · 角色』和 ref_image_2 不一致，"
                "就是工作流连线把那张图接到了别的 ref_image 槽位。")
        return web.json_response({"ok": True, "found": len(entries),
                                  "entries": entries, "hint": hint,
                                  "filters": {"node_id": node_filter or None,
                                              "session": session_filter or None,
                                              "max_history": max_history}})

    @routes.get("/h3/session")
    async def h3_session(request):
        name = request.query.get("name", "")
        # 面板当前分镜段数（刷新时带上）：用于段数漂移探测，见
        # _session_state 里 drift 字段的注释。
        planned = request.query.get("segs", "")
        try:
            # v20 自查 P2：_session_state 会按段调用 ffprobe（fork+wait 20s
            # timeout）。在 async handler 里同步跑会把整个事件循环卡住 ——
            # WebSocket 进度、其余面板请求一起停摆。挪到线程池。
            state = await asyncio.to_thread(
                _session_state, name, planned if planned else None)
            return web.json_response(state)
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc),
                                      "segments": []}, status=500)

    @routes.get("/h3/status")
    async def h3_status(request):
        """返回指定 Director 节点的队列/最近执行状态，供刷新后恢复进度。"""
        node_filter = (request.query.get("node_id") or "").strip()
        session_filter = (request.query.get("name") or "").strip()
        try:
            max_history = max(1, min(int(request.query.get("history") or 8), 50))
        except (TypeError, ValueError):
            max_history = 8

        def _match(prompt_dict):
            """在一条 prompt 里认领"这个面板对应的 Director"。

            ★ F12（2026-12-05）：面板同时挂在 ``H3Director`` 与
              ``H3PromptPackParser`` 上（见 ``web/js/h3_director.js`` 的
              ``mountsOn``），而前端只会把自己所在节点的 id 传过来。挂在 PACK
              节点上时 id 永远不等于 Director 的 id —— 旧写法在这里直接
              ``continue``，于是队列里明明在渲染，面板刷新后却显示"没有任务"。
              认领顺序：① id 精确命中 Director；② 会话名命中某个 Director；
              ③ 图上**只有**一个 Director 时按它算（多于一个就不猜，宁可显示
              未知，也不把别人的进度报成这个面板的）。
            """
            if not isinstance(prompt_dict, dict):
                return None

            def _row(nid, node, matched_by):
                ins = node.get("inputs") or {}
                session_name = str(ins.get("session_name") or "")
                raw_rep = ins.get("repair_segment")
                try:
                    rep_seg = int(raw_rep or 0) if not isinstance(raw_rep, (list, dict)) else 0
                except (TypeError, ValueError):
                    rep_seg = 0
                # 面板只用 node_id（对号）与 repair_segment（"第 N 段在跑"）；
                # 其余三个是队列里那份输入的快照，排查"点的是断点、跑的是子集"
                # 时拿它对照 —— 归进 debug，前端不许读。
                return {
                    "node_id": str(nid),
                    "repair_segment": rep_seg,
                    "debug": {"session_name": session_name,
                              "matched_by": matched_by,
                              "resume": bool(ins.get("resume", True)),
                              "run_segments": str(ins.get("run_segments") or "")},
                }

            def _session_ok(node):
                if not session_filter:
                    return True
                name = str((node.get("inputs") or {}).get("session_name") or "")
                return bool(name) and session_filter in name

            directors = [(nid, node) for nid, node in prompt_dict.items()
                         if isinstance(node, dict)
                         and node.get("class_type") == "H3Director"]
            if node_filter:
                for nid, node in directors:
                    if str(nid) == node_filter:
                        return _row(nid, node, "node_id")
                # id 在图上、但不是 Director = 面板挂在 PACK 解析器上：这时候
                # 只能按会话名认领；名字没给就必须**图上只有一个** Director 才认领。
                holder = prompt_dict.get(node_filter)
                if isinstance(holder, dict) and holder.get("class_type") != "H3Director":
                    if session_filter:
                        cands = [(nid, node) for nid, node in directors
                                 if _session_ok(node)]
                        how = "session"
                    elif len(directors) == 1:
                        cands, how = directors[:1], "only"
                    else:
                        cands, how = [], ""
                    if cands:
                        return _row(cands[0][0], cands[0][1], how)
                # id 根本不在图上（节点被删/陈旧面板）：什么都不认领，
                # 否则"问 A 却答 B"会把别的任务报成这个面板的进度。
                return None
            if session_filter:
                for nid, node in directors:
                    if _session_ok(node):
                        return _row(nid, node, "session")
                return None
            if len(directors) == 1:
                nid, node = directors[0]
                return _row(nid, node, "only")
            return None

        try:
            from server import PromptServer

            srv = PromptServer.instance
            queue = getattr(srv, "prompt_queue", None)
            if queue is None:
                return web.json_response({"ok": False, "error": "队列不可用",
                                          "active": False}, status=503)
            running, pending = queue.get_current_queue_volatile()
            for source, items in (("running", running), ("queued", pending)):
                for item in items:
                    if not isinstance(item, (list, tuple)) or len(item) < 3:
                        continue
                    found = _match(item[2])
                    if found:
                        return web.json_response({
                            "ok": True, "active": True, "state": source,
                            "prompt_id": item[1] if len(item) > 1 else None,
                            **found,
                        })
            history = queue.get_history(max_items=max_history) or {}
            for prompt_id, record in history.items():
                prompt_tuple = (record or {}).get("prompt")
                prompt_dict = (prompt_tuple[2]
                               if isinstance(prompt_tuple, (list, tuple)) and len(prompt_tuple) > 2
                               else {})
                found = _match(prompt_dict)
                if not found:
                    continue
                status = (record or {}).get("status") or {}
                state = history_state(status)
                return web.json_response({
                    "ok": True, "active": False, "state": state,
                    "prompt_id": prompt_id, **found,
                })
            return web.json_response({"ok": True, "active": False,
                                      "state": "idle", "prompt_id": None})
        except Exception as exc:
            return web.json_response({"ok": False, "active": False,
                                      "error": str(exc)}, status=500)

    @routes.post("/h3/cleanup")
    async def h3_cleanup(request):
        """清会话目录：只留分镜分段视频 + 完整拼接视频。面板不调用
        （自动清理走 cleanup.install 的 atexit / 启动补清 / 定时巡检；这个
         端点是手动 curl 立刻清一次用）。

        body: {"force": true}   —— force 会无视"正在渲染"的守卫（慎用）
        query: ?dry=1           —— 只列出会删什么，不真删
        """
        if _cross_site(request):
            return web.json_response({"ok": False, "error": "跨站请求被拒绝"},
                                     status=403)
        try:
            from . import cleanup as cleanup_mod
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

        dry = request.query.get("dry", "") in ("1", "true", "yes")
        force = False
        try:
            body = await request.json()
            if isinstance(body, dict):
                force = bool(body.get("force"))
        except Exception:
            force = request.query.get("force", "") in ("1", "true", "yes")

        try:
            # 扫描/删除整棵 output 树是同步磁盘 I/O，别卡住 aiohttp 事件循环
            # （卡住时面板心跳、进度推送全部停摆）。
            if dry:
                return web.json_response(
                    {"ok": True, "dry": True,
                     **await asyncio.to_thread(cleanup_mod.preview, force)})
            return web.json_response(
                {"ok": True,
                 **await asyncio.to_thread(cleanup_mod.sweep, force)})
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    # ------------------------------------------------------------------
    # 导演包（PACK 剧本 + 参考图）导入 / 导出
    # 借鉴 ComfyUI_MiniMaxH3_Director 的 pack.py：zip 安全 + StreamResponse
    # 分块（Windows 上 FileResponse 会给空 body）+ TTL 清理临时导出。
    # ------------------------------------------------------------------
    @routes.post("/h3/pack_export")
    async def h3_pack_export(request):
        """打包当前剧本与参考图。

        body: {"script": "PACK原文", "session_name": "控件值",
               "storyboard": "分镜JSON文本（可省——省了就用 script 现解析）",
               "meta": {...}, "refs": {"1": "in/m.png", ...}}
        参考图路径是 **input 相对路径**（LoadImage 的 widgets_values 原样）。

        storyboard 由服务端生成（pp.to_shots_json，与存档节点同源）：面板
        /h3/pack_preview 下发的是 segments 而不是 shots_json 原文，前端拼不出
        与读档节点完全同规格的那一份。
        """
        from . import pack as pack_mod

        # ★ 与其它写盘端点同一道闸：这个 POST 会在导出目录里**生成一个 zip**
        #   （顺带解析剧本、拷贝参考图）。`h3_cleanup` 与 `h3_pack_import` 都挡了
        #   跨站请求，只有它没挡 —— 浏览器打开任意网页时，那个页面就能对本机
        #   127.0.0.1 的 ComfyUI 发这种请求（CSRF：写盘 + 触发一次完整打包）。
        if _cross_site(request):
            return web.json_response({"ok": False, "error": "跨站请求被拒绝"},
                                     status=403)
        try:
            body = await request.json()
        except Exception:
            body = {}
        body = body if isinstance(body, dict) else {}
        def _build():
            # 解析剧本 + 逐张拷贝参考图都是同步磁盘/CPU 工作，可能几十秒；
            # 放到线程里跑，事件循环继续服务面板。
            storyboard = str(body.get("storyboard") or "")
            script = str(body.get("script") or "")
            if not storyboard.strip() and script.strip():
                storyboard, _script, _sess = pack_mod.storyboard_from_pack_text(
                    script, str(body.get("session_name") or ""))
            if not storyboard.strip():
                raise pack_mod.PackError(
                    "没有可分镜的内容：PACK 原文为空，storyboard 也没给。")
            return pack_mod.build_pack(
                meta=body.get("meta") or {},
                storyboard=storyboard,
                script=script,
                refs=body.get("refs") or {})

        try:
            path = await asyncio.to_thread(_build)
            return web.json_response({"ok": True, "name": path.name,
                                      "bytes": path.stat().st_size})
        except pack_mod.PackError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=500)

    @routes.get("/h3/pack_download")
    async def h3_pack_download(request):
        """下载导出的 zip。★ 必须分块 StreamResponse：Windows 上
        FileResponse/sendfile 会 200 + 空 body，存出来是 0 字节损坏包。"""
        from . import pack as pack_mod

        name = str(request.query.get("name", "") or "")
        if (not name or os.path.basename(name) != name or ".." in name
                or any(ch in name for ch in ('"', "\r", "\n", "\x00"))
                or not name.endswith(pack_mod.PACK_SUFFIX)):
            return web.Response(status=400, text="Bad pack name.")
        root = pack_mod._export_root().resolve()
        path = (root / name).resolve()
        if path.parent != root or not path.is_file():
            return web.Response(status=404, text="Pack not found or expired.")
        size = path.stat().st_size
        if size <= 0:
            return web.Response(status=404, text="Pack is empty.")
        resp = web.StreamResponse(status=200, headers={
            "Content-Type": "application/zip",
            "Content-Disposition": 'attachment; filename="%s"' % name,
            "Content-Length": str(size),
            "Cache-Control": "no-store",
        })
        await resp.prepare(request)
        try:
            with path.open("rb") as fh:
                while True:
                    chunk = fh.read(pack_mod.ZIP_STREAM_CHUNK)
                    if not chunk:
                        break
                    await resp.write(chunk)
            await resp.write_eof()
            return resp
        finally:
            pack_mod.purge_exports(keep=name)

    @routes.post("/h3/pack_import")
    async def h3_pack_import(request):
        """导入 .hpack.zip（multipart，字段名 file）。

        参考图复制进 input/h3_director_packs/<包名>/，storyboard.json 落到
        会话目录；返回槽位表供前端改写 LoadImage。

        v20：导入会写盘并覆盖 storyboard.json，因此和 cleanup 一样加跨站守卫。
        """
        if _cross_site(request):
            return web.json_response({"ok": False, "error": "跨站请求被拒绝"},
                                     status=403)
        from . import pack as pack_mod

        try:
            reader = await request.multipart()
        except Exception:
            reader = None
        if reader is None:
            return web.json_response(
                {"ok": False, "error": "请以 multipart 上传 .hpack.zip。"},
                status=400)

        staging = None
        try:
            async for part in reader:
                if part.name != "file":
                    continue
                staging = pack_mod._export_root() / ("up_%d%s" % (
                    int(time.time() * 1000), pack_mod.PACK_SUFFIX))
                with staging.open("wb") as out:
                    while True:
                        chunk = await part.read_chunk(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                break
            if staging is None or not staging.is_file():
                return web.json_response(
                    {"ok": False, "error": "上传里没有 file 字段。"}, status=400)
            # 解压 + 逐文件校验 + 拷贝参考图，别再占着事件循环。
            result = await asyncio.to_thread(pack_mod.import_pack, staging)
            return web.json_response({"ok": True, **result})
        except pack_mod.PackError as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)
        except Exception as exc:                              # pragma: no cover
            return web.json_response({"ok": False, "error": str(exc)}, status=500)
        finally:
            if staging is not None:
                staging.unlink(missing_ok=True)

    _registered = True
    return True


# ---------------------------------------------------------------------------
# 进度事件（Director → 前端时间线）
# ---------------------------------------------------------------------------
EVENT_PROGRESS = "h3.director.progress"


# ---- 相位心跳（2026-10-02）：渲染途中每 4s 广播一次当前相位 ----
# 小马/状态行靠事件驱动；以前事件只在段完成时发，采样+解码+质检的几分钟里
# 前端完全没有生命迹象（用户报「小马在渲染时不动了」）。现在 director 在每段
# 开始时 set_phase，这个心跳线程按固定间隔把相位+已渲秒数持续广播出去。
#
# ★ 2026-11-28 selfcheck P2 · 三处并发/生命周期缺陷一并修复：
#   1) **dict 无锁并发**：执行线程 set_phase 与心跳线程对同一 dict 读-改-写，
#      广播出的 (node_id, phase, elapsed) 可能撕裂——A 节点的 node_id 配上
#      B 节点的相位与计时。一把锁 + 整组快照，广播出去的永远是自洽的一组。
#   2) **set_phase(None) 只清 phase 不清 node_id/extra**：心跳守卫
#      `phase is not None` 挡住了误播，但残留键让诊断读起来像"还在跑"。
#      现在 None 一并清 node_id/extra/t0。
#   3) **孤儿相位**：执行端异常退出且没走到清理（老版本成功路径才清，
#      见 director.execute 的 finally 兜底）时，心跳会带着陈旧相位与一路
#      增长的 elapsed 永远广播。防御纵深：elapsed 超过 _PHASE_MAX_LIVE_S
#      自动判死——广播一次 idle 后停播，前端回到"未在跑"。
#      ★ 上限 2026-12-05 从 3600s 抬到 14400s（4 小时），因为 3600 **会把正在渲染的
#      段判死**：``set_phase`` 是**每段一次**（director.py 段首打「条件编码 → 采样 →
#      AV 解码 → 质检」、段末 finally 清），所以这里跑的是**整段墙钟**，不是注释里
#      原来写的"单段采样"。本轮 8 GB 显卡实测：seg_04 00:22:10 打相位，采样 20 步
#      跑到 00:51:55（29 分钟），之后是 AV 解码，01:22:14 整 3600s 时心跳照章清除——
#      而 GPU 那一刻是 100%。前端于是显示"未在跑"、elapsed 冻在 3600，**这是把活着
#      的东西报成死的**，比相位挂久一点严重得多。
#      判死仍然要留：正常路径 finally 已经清相位，走到这条路的只有"执行线程异常
#      消失但进程还活着"。更大画布 / 更慢显卡用 MARQUEE_PHASE_MAX_LIVE_S 自己抬。
_phases = {}
_phase_lock = threading.Lock()
_hb_started = False
_PHASE_MAX_LIVE_S = env_float("MARQUEE_PHASE_MAX_LIVE_S", 14400.0, lo=60.0)
#: 相位跑过这个秒数起，**文本日志**里也说一句（面板每 4s 一直在播 elapsed，日志却
#: 只在段首段末各一行）。2026-12-05 现场：第 3 段 19:50:33 开采，21:12:43 才有下一
#: 行 —— 81 分钟零日志，而它其实一直在推进。光看日志无法区分"慢 11 倍"和"死了"，
#: 这件事的代价是用户会去中断一个马上要出的段。见 :func:`_slow_phase_note`。
_SLOW_PHASE_S = env_float("MARQUEE_SLOW_PHASE_S", 1800.0, lo=60.0)
_SLOW_PHASE_REPEAT_S = env_float("MARQUEE_SLOW_PHASE_REPEAT_S", 600.0, lo=5.0)
#: key → ``{"logged": 上次报时的单调时刻, "step": 上次读到的核心 step 对}``。
_slow_state = {}
#: 后台线程里的异常只出声一次（每 4s 一次，刷成一片就没人看了）。
_slow_warned = []
#: key → ``{"step": 上次读数, "t": 上次读数时刻, "rate": 平滑后的秒/步}``。
#:
#: ★ 2026-12-06（第 22 轮）：核心的 step 计数早就读得到了（``core_step_progress``），
#:   但它只喂给**文本日志**里的慢相位提示 —— 面板拿到的心跳里一个 step 字段都没有。
#:   于是 8 GB 卡上一段采样跑 13 分钟，状态栏除了「本阶段 789s」这个一直在涨的数
#:   之外没有任何"在推进"的证据，用户没法回答"还要等多久"。
#:   单写者：只有心跳线程（以及离线测试直接调 ``_heartbeat_sweep``）会写它，
#:   所以不加锁 —— 加锁反而会在每 4s 的广播路径上制造一个和 ``_phase_lock``
#:   的嵌套顺序问题。
_step_rate = {}


def set_phase(node_id, phase, **extra):
    """记录某个节点的当前渲染相位；心跳线程按节点独立广播。"""
    global _hb_started
    key = str(node_id)
    # ★ 起线程必须和"只起一次"的判定在**同一把锁**里（2026-12-02 自查）：
    #   原来判定在 ``with _phase_lock`` 之外，两个 Director 同时开跑（队列并行、
    #   或一条链上两个渲染节点同时首段）会双双读到 ``False`` → 起**两条**心跳线程
    #   → 前端相位/已渲秒数以两倍速率收到重复事件，进度看起来在跳。
    with _phase_lock:
        if not _hb_started:
            _hb_started = True
            _need_hb = True
        else:
            _need_hb = False
    if _need_hb:
        # 线程在锁**外**启动：_heartbeat_loop 一进去就要拿这把锁，锁内 start 会让
        # 新线程等着自己的父调用释放锁（不致死锁，但首帧广播会被这次 set_phase 拖住）。
        threading.Thread(target=_heartbeat_loop, daemon=True,
                         name="h3-phase-heartbeat").start()
    with _phase_lock:
        if phase is None:
            _phases.pop(key, None)
            return
        _phases[key] = {
            "node_id": node_id,
            "phase": phase,
            "t0": time.time(),
            "extra": dict(extra) if extra else None,
        }
    emit_progress(node_id, event="phase", phase=phase, elapsed=0.0, **extra)


def core_step_progress(node_id):
    """核心进度登记表里这个节点现在的 ``(value, max)``；拿不到一律 ``None``。

    ★ 为什么值得读它：本包自己不知道采样器走到第几步（步数循环在核心的
    ``KSampler`` 里），而 ``comfy_execution.progress`` 的登记表是**执行端**写的，
    节点内每次 ``ProgressBar`` 更新都会落到那里。有了 step 计数，"这一卡在推进"
    和"这一卡没动"第一次能用证据分开，而不是靠 nvidia-smi 的功耗猜。
    核心换了模块名 / 字段名就返回 ``None`` —— 不猜，也不当成 0/0。
    """
    try:
        from comfy_execution.progress import get_progress_state

        nodes = getattr(get_progress_state(), "nodes", None) or {}
        entry = nodes.get(str(node_id))
    except Exception:
        return None
    if not isinstance(entry, dict):
        return None
    try:
        return (float(entry.get("value")), float(entry.get("max")))
    except (TypeError, ValueError):
        return None


def _step_progress_payload(node_id, step, now):
    """把核心的 step 读数换算成面板能直接画的一组字段。

    ``step`` 是 :func:`core_step_progress` 的 ``(value, max)``，拿不到就是 ``None``。
    返回 ``{}`` 表示"这个相位没有步进可报" —— **不补 0**：0/0 会被前端画成
    "0% 的进度条"，那比没有进度条更误导（拼接、解码、质检这些相位本来就没有 step）。

    每步耗时用**两次心跳之间**的增量算，不是 ``elapsed / step``：``elapsed`` 是
    整段墙钟，含条件编码与 AV 解码，拿它除步数会把 ETA 说快一倍。第一次读数没有
    增量可算时只报步数、不报 ETA —— 没测到的不编。

    换段时 step 会回到 0（甚至更小），增量非正 → 本轮不给速率，下一轮重新起算。

    ★ ``max <= 1`` 一律当作"没有步进"：核心的登记表在采样真正开始之前是 ``(0, 1)``
      （ProgressBar 的初值），照它下发会得到「采样 0/1」，而前端会把这个 0/1
      当成真进度把小马钉在段首 —— 条件编码那 1--2 分钟里马一动不动，看起来像卡死。
      实测（2026-12-06 重启后第一次跑）就是这个形状。H3 没有 1 步的采样表
      （turbo 也是 4 步），所以 ``max <= 1`` 一定不是采样进度。
    """
    if step is None:
        return {}
    try:
        value, total = float(step[0]), float(step[1])
    except (TypeError, ValueError):                            # pragma: no cover
        return {}
    if total <= 1:
        return {}
    key = str(node_id)
    prev = _step_rate.get(key)
    rate = None
    if prev is not None:
        d_step = value - prev["step"]
        d_t = now - prev["t"]
        if d_step > 0 and d_t > 0:
            sample = d_t / d_step
            # 0.6/0.4 的 EMA：换页会让单次读数明显变慢，不平滑的话 ETA 每 4s 跳一次
            rate = (0.6 * prev["rate"] + 0.4 * sample) if prev.get("rate") else sample
    _step_rate[key] = {"step": value, "t": now, "rate": rate}
    out = {"step": round(value, 2), "step_max": round(total, 2)}
    if rate and total > value:
        out["rate_s"] = round(rate, 2)
        out["eta_s"] = round((total - value) * rate, 1)
    elif rate:
        out["rate_s"] = round(rate, 2)
    return out


def _slow_phase_note(node_id, phase, elapsed, now,
                     step_reader=None, vram_reader=None, rate_s=None):
    """相位跑太久就在日志里说一句话；没到火候或刚报过 → ``None``。

    只报**测到的**几样：相位墙钟、核心的 step 计数、由 step 差算出的每步耗时与外推
    剩余、服务端自己的可用显存。前一次报时与这一次之间 step 有没有变，是这段到底在不
    在动唯一的硬证据，所以单独说 —— ``_SLOW_PHASE_REPEAT_S`` 就是这句话的采样间隔。
    """
    key = str(node_id)
    if elapsed < _SLOW_PHASE_S:
        _slow_state.pop(key, None)
        return None
    prev = _slow_state.get(key)
    if prev is not None and now - prev["logged"] < _SLOW_PHASE_REPEAT_S:
        return None
    step = (step_reader or core_step_progress)(node_id)
    _slow_state[key] = {"logged": now, "step": step}
    if step is None:
        step_txt = "step 读数拿不到（这个版本的核心没往登记表里写，或本相位不是采样）"
    elif step[1]:
        step_txt = "step %g/%g" % (step[0], step[1])
    else:
        step_txt = "step %g" % (step[0],)
    try:
        free = (vram_reader or vram.free_vram_bytes)()
        free_txt = "%.0f MB" % (free / 2 ** 20) if free is not None else "没测到"
    except Exception:
        free_txt = "没测到"
    # 每步耗时与剩余时间：现场那条链在第 3 段沉默了 82 分钟，日志里连"这一步走了多久"
    # 都没有，于是"还要等多久"这个问题没有任何人能回答，包括用户自己。首次报时用
    # ``rate_s``（心跳那边按**两次广播之间的增量**算出来的），之后用**两次报时之间**
    # 的差 —— 换页会让后者明显大于前者。
    # ★ 2026-12-06：首次报时原来用 ``elapsed / step[0]``，而 ``elapsed`` 是**整段墙钟**，
    #   含条件编码与 AV 解码。现场实测就被它坑了一次：采样 10 步只用 5 分钟、
    #   之后解码 23 分钟，30 分钟时那行日志写「每步约 180 秒」（真值是 31 秒）——
    #   同一份错误估计如果进了面板，ETA 会离谱 6 倍。所以优先用 ``rate_s``。
    _rate = None
    if step is not None and step[0] > 0:
        if prev is not None and prev.get("step") and step[0] > prev["step"][0]:
            _rate = (now - prev["logged"]) / (step[0] - prev["step"][0])
        elif prev is None:
            _rate = rate_s if rate_s else elapsed / step[0]
    rate_txt = ""
    if _rate is not None:
        rate_txt = "，每步约 %.0f 秒" % _rate
        if step[1] > step[0]:
            rate_txt += "，按这个速度本相位还剩约 %.1f 分钟" % (
                (step[1] - step[0]) * _rate / 60.0)
    line = ("phase heartbeat: 节点 %s 的「%s」已经跑了 %.1f 分钟 —— 日志没新行"
            "**不等于**停下（本包一段实测 7--13 分钟，慢的时候能到几十分钟）。"
            "此刻 %s%s，可用显存 %s。" % (node_id, phase, elapsed / 60.0,
                                        step_txt, rate_txt, free_txt))
    if prev is None:
        line += "（首次报时：下一次会说明这 %.0f 分钟里 step 有没有变。）" % (
            _SLOW_PHASE_REPEAT_S / 60.0,)
    elif step is None or prev.get("step") == step:
        # ★ 12-11：14:08 那条心跳把"采样已跑完 20/20、正在做 AV 解码/质检"报成了
        #   「step 计数没变 —— 要么卡在同一个 step 里换页，要么真的停了」。step 不动
        #   在这种形状下是**正常**的：进度条已经闭合，剩下的是解码那几路。所以"计数没动"
        #   这一支里还要再按 step 是否到头分岔——但**只在这一步真的没动时**才分：上一轮
        #   18/20、这一轮 20/20 属于"在推进"，把它也说成"闭合所以别看进度条了"会盖掉
        #   推进证据（test_v57 的③就是守这个先后关系）。
        if step is not None and step[1] and step[0] >= step[1]:
            line += ("★ 采样已经走到 %g/%g，进度条到此闭合，step 计数**不会**再变 —— "
                     "这不是卡住的形状；本相位剩下的是 AV 解码 / 质检 / 落盘"
                     "（进度条管不到的部分）。本包不会替你中断这一队列。"
                     % (step[0], step[1]))
        else:
            line += ("★ 自上次报时（%.0f 分钟）step 计数**没变** —— 要么卡在同一个 step 里"
                     "换页（显存被别的程序占满时就是这个形状：GPU 占用高、功耗极低、"
                     "日志不动），要么真的停了。本包不会替你中断这一队列。"
                     % ((now - prev["logged"]) / 60.0,))
    else:
        line += "过去 %.0f 分钟从 step %g 走到 %g —— 在推进，只是慢。" % (
            (now - prev["logged"]) / 60.0,
            prev["step"][0] if prev.get("step") else 0.0, step[0])
    return line


def _heartbeat_sweep(now=None):
    """跑一遍心跳：清掉超时未更新的孤儿相位，返回应当广播的自洽快照。

    ★ 2026-12-05 从 :func:`_heartbeat_loop` 里拆出来，只为**能离线测**：本轮 seg_04
    渲到第 60 分钟被旧上限 3600s 判成孤儿（GPU 那一刻 100%），而 `while True` 的线程
    体没法直接调，这类"把活着的报成死的"没有回归用例就会被改回去。逻辑与拆分前逐字
    一致：锁内一次性读整组（避免撕裂），锁外广播。
    """
    now = time.time() if now is None else float(now)
    dead = []
    with _phase_lock:
        snapshots = []
        for key, item in list(_phases.items()):
            elapsed = now - (item["t0"] or now)
            if elapsed > _PHASE_MAX_LIVE_S:
                dead.append(item)
                _phases.pop(key, None)
                continue
            snapshots.append({
                "node_id": item["node_id"],
                "phase": item["phase"],
                "elapsed": round(elapsed, 1),
                "extra": item["extra"],
            })
    for item in dead:
        log("phase heartbeat: 节点 %s 的相位超过 %.0fs 未更新，已按孤儿清除"
            "（若这段其实还在渲，只是进度广播停了，出片不受影响；"
            "整段墙钟能跑这么久，用 MARQUEE_PHASE_MAX_LIVE_S 抬上限）",
            item["node_id"], _PHASE_MAX_LIVE_S)
        _step_rate.pop(str(item["node_id"]), None)
        _slow_state.pop(str(item["node_id"]), None)
        emit_progress(item["node_id"], event="phase", phase="idle",
                      elapsed=_PHASE_MAX_LIVE_S, dead=True)
    # ★ 2026-12-06：step 读数**每节点只读一次**，同时喂广播与慢相位日志。
    #   以前只有 _slow_phase_note 读它（日志里有、面板上没有）；现在两边同源，
    #   面板上那个「采样 3/10 · 每步 12s · 剩余 1.4 分钟」和日志里那句
    #   「step 3/10，每步约 12 秒」永远是同一组数。
    steps = {}
    for snap in snapshots:
        try:
            step = core_step_progress(snap["node_id"])
        except Exception:                                     # pragma: no cover
            step = None
        steps[str(snap["node_id"])] = step
        snap.update(_step_progress_payload(snap["node_id"], step, now))
    for snap in snapshots:
        payload = dict(snap["extra"] or {})
        # step 这组字段**不许**盖掉 set_phase 带下来的 extra（extra 是调用方
        # 明确要广播的东西，比如 index/total）。两者撞名时以 extra 为准。
        for k in ("step", "step_max", "rate_s", "eta_s"):
            if k in snap and k not in payload:
                payload[k] = snap[k]
        emit_progress(snap["node_id"], event="phase",
                      phase=snap["phase"], elapsed=snap["elapsed"], **payload)
    # 慢相位在文本日志里也要留一行：面板只有 elapsed 一个数在长，看日志的人分不清
    # "在慢慢推进"和"死了"。放在锁**外**，因为这一步要读核心的登记表。
    for snap in snapshots:
        try:
            _st = steps.get(str(snap["node_id"]))
            note = _slow_phase_note(snap["node_id"], snap["phase"],
                                    snap["elapsed"], now,
                                    step_reader=lambda _nid, _s=_st: _s,
                                    rate_s=snap.get("rate_s"))
        except Exception as exc:
            # 这条在**后台线程里每 4s 跑一次**：让它把异常递出去，就等于让
            # _heartbeat_loop 的兜底把整轮广播一起吞掉（面板会停在最后一个 elapsed）。
            note = None
            if not _slow_warned:
                _slow_warned.append(1)
                warn("phase heartbeat: 慢相位读数抛了（%s: %s）—— 之后不再重试，"
                     "日志里这一路不会再有进度行（面板的 elapsed 不受影响）。",
                     type(exc).__name__, exc)
        if note:
            warn("%s", note)
    return snapshots


def _heartbeat_loop():
    while True:
        try:
            _heartbeat_sweep()
        except Exception:
            pass
        time.sleep(4)


def emit_progress(node_id, **payload) -> None:
    """把一段渲染进度广播给所有前端。

    用 send_sync 广播而不是塞进 progress 输出：输出要等节点跑完才拿得到，
    而时间线高亮和小马是"正在跑"的时候才需要的东西。
    """
    try:
        from server import PromptServer

        srv = PromptServer.instance
        if srv is None:
            return
        data = dict(payload)
        data["node_id"] = node_id
        data["ts"] = time.time()
        srv.send_sync(EVENT_PROGRESS, data)
    except Exception:
        pass
