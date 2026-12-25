# -*- coding: utf-8 -*-
"""MiniMax H3 分镜提示词 PACK → shots_json。

按 ``minimax-h3-shot-segment`` SKILL（**英文单版**，2026-09-20 版）解析：

* 交付形态（§5）＝ PACK 头部 + ``ENGLISH VERSION`` 分区 + 英文版六段 +
  ``END OF PACK``；段标题 ``########## S01 / 11s / EN ##########``、接续段
  ``########## S02 / 11s+1.6=12.6 / EN ##########``。
* 输出**固定英文**：段标题标记 ``EN``，除 ``<d>[Chinese] 原文</d>`` 台词块外
  零中文字符（§1.3），STYLE / DELIVERY / MUSIC 三个 block 全链逐字复用（§4）。
* 也吃整段式分镜脚本（``[Shot N]`` 一路写到片尾）：**一镜一段**，段界逐位等于
  脚本时间码，节点不拆段、不合段、不挪边界（2026-12-12）。切点写得过长只能照渲
  并出 issue，按 §0.2 仍应交付把切点写清楚的分段 PACK。

设计要点
--------
* **零样板的直通模式**：``pack_text`` 留空时，节点原样转发 ``shots_json``。
  这样工作流里只需要 **一个** 输入节点，两条路线（手写 JSON / 分镜提示词）
  靠"填没填"自动分流，不用再摆 BOOL 开关和 LazySwitch。
* **逐镜解析**：段里出现的 ``<Picture N>`` 编号写进 ``shot["ref_images"]``，
  由 Director 从「参考图覆盖」槽位里按号取图。
* **提示词层规范化**：六段字段补全并按官方顺序拼回、no-text 首句自动补、
  接续段自动补 1.6 秒回放句、配乐按 §1.5 判据自动套 MUSIC block（不默认
  N/A）、任务模式（t2v/i2v/fl2v/r2v/v2v/rv2v）自动推断。
* **形态规范化（2026-12-09）**：``normalize.py`` 把不像规范 PACK 的输入先转成
  规范 PACK 再解析 —— 补头部与段标题（整段式脚本**一镜一段**，只补标题不切镜）、
  段内镜号重编并同步 ``appears in``、段标题写回名义时长。转化后的全文从
  「规范PACK」输出口取，幂等（再粘回来跑结果不变）。规则文本随包发在
  ``marquee_director/skill/``。

读入是宽容的
------------
旧的双语 PACK（``[1] 中文版`` / ``[2] 英文版``）照样能吃，**只取英文版那一侧**；
``language`` 控件只在读这类旧文件时才有意义。中文源脚本会被照原样解析并按
§1.3 报出来 —— 节点不翻译（翻译不是节点该干的事，见 SKILL §5）。

Borrowed from ComfyUI_MiniMaxH3_Director
----------------------------------------
* ``lib/task_modes``  — 任务模式集合与推断口径
* ``lib/task_prompts`` — 官方六段字段与固定顺序
"""

from __future__ import annotations

import json
import re

from comfy_api.latest import io

from . import normalize as nz
from . import prompt_pack as pp
from . import session as session_mod
from . import storyboard as storyboard_mod
from .core.env import env_float
from .core.log import log
from .core.naming import safe_session_name
from .h3.vram import memory_readout

CATEGORY = "ComfyUI_Marquee_Director/1 · 核心流程"

LANG_OPTIONS = ["auto", "中文版", "英文版"]
ISSUE_OPTIONS = ["warn", "error"]

PACK_TOOLTIP = (
    "粘贴整份英文单版 PACK（SKILL §5）：PACK 头部 + ENGLISH VERSION 分区 +\n"
    "########## S01 / 11s / EN ##########\n"
    "########## S02 / 11s+1.6=12.6 / EN ##########\n"
    "结尾 END OF PACK。整段式分镜脚本（[Shot 1] At 00:00.000 一路写到片尾）\n"
    "也吃，节点按「一镜一段」照抄分镜，不拆段不合段不挪边界；旧的双语 PACK\n"
    "（[1] 中文版 / [2] 英文版）同样能解析，只取英文那一侧。留空则原样转发\n"
    "shots_json —— 一个节点同时吃「手写 JSON」和「分镜提示词」两条路线。"
)

# 报错与日志里的人话名字 = display_name，同一个词只写一次。
PARSE_LABEL = "H3 分镜提示词 PACK"

# 会话名 / 剧本名的算法**全包只有一份**（session.sanitize，common 只是转发 +
# 按候选顺序挑）。PACK 解析器、Director、/h3/pack_preview 三处必须算出同一个
# 结果，否则面板查的会话和落盘的会话对不上（时间线空）。
_safe_session_name = safe_session_name


def _count_shots(text):
    """Best-effort shot count of an already-built shots_json."""
    try:
        data = json.loads(str(text or ""))
    except (TypeError, ValueError):
        return 0
    if isinstance(data, dict):
        shots = data.get("shots_info")
        if isinstance(shots, list):
            return len(shots)
    return 0


def _ref_slot_line(segments):
    """Which <Picture N> slots the whole PACK actually needs."""
    slots = []
    for seg in segments:
        for num in seg.get("pictures") or []:
            if num not in slots:
                slots.append(num)
    if not slots:
        return ""
    slots.sort()
    return "参考图 %s（共 %d 张）→ 按这个顺序接到「H3 导演」的「参考图覆盖」" % (
        "、".join(str(n) for n in slots), len(slots))


def _ref_slots_of_json(raw):
    """透传模式下也把参考图槽位算出来：从每个 shot 的 ref_images 取并集。"""
    try:
        data = json.loads(raw or "")
    except (TypeError, ValueError):
        return []
    # JSON 合法但不是对象（``[]`` / ``"x"`` / 数字）时，``(data or {}).get``
    # 仍会在 list 上抛 AttributeError —— 透传节点不该因为一段手改的 JSON
    # 在"算参考图槽位"这一步崩掉。
    if not isinstance(data, dict):
        return []
    shots = data.get("shots_info") or []
    slots = []
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        for item in shot.get("ref_images") or []:
            try:
                num = int(item)
            except (TypeError, ValueError):
                continue
            if num not in slots:
                slots.append(num)
    slots.sort()
    return slots


def _looks_like_pack(text) -> bool:
    """``pack_override`` 的健壮性守卫 —— 见 ``execute`` 里的注释。

    实现已下沉到 :func:`prompt_pack.looks_like_pack`：``routes._pack_preview``
    也要用同一条判据（面板显示哪份文本必须与节点渲染哪份一致），而它不该为了
    一个纯字符串函数把 comfy_api 依赖挂上。这里只留转发，别处不要再抄一份。
    """
    return pp.looks_like_pack(text)


class H3PromptPackParser(io.ComfyNode):
    """PACK 文本 → shots_json（接 ``H3Director`` 的 shots_json 口）。"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3PromptPackParser",
            display_name=PARSE_LABEL,
            category=CATEGORY,
            description="把 SKILL 规范格式的 H3 分镜提示词 PACK 解析成 shots_json，"
                        "直接接「H3 导演」的 shots_json 入口。按 minimax-h3-"
                        "shot-segment（英文单版）规范化：六段字段补全、no-text "
                        "首句补全、1.6 秒回放句补全、配乐 MUSIC block 自动判定、"
                        "任务模式推断、<Picture N> 逐镜参考图解析，并校验 §1.3 "
                        "（台词块外零中文）、§1.4（回放区/尾窗无切点无台词）、"
                        "§6（交付前检查）。整段式分镜脚本一镜一段，段界照抄脚本"
                        "时间码，节点不拆段。"
                        "pack_text 留空时原样转发已接入的 shots_json。",
            inputs=[
                # force_input：PACK 是几百行的长文本，走独立的多行文本框
                # （工作流里的 361）比塞进节点 widget 好用得多。
                io.String.Input(
                    "pack_text", display_name="PACK 提示词", default="",
                    force_input=True, optional=True,
                    tooltip=PACK_TOOLTIP),
                io.String.Input(
                    "shots_json", display_name="已有分镜 JSON", default="",
                    multiline=False, optional=True, force_input=True,
                    tooltip="上一路（手写 JSON / 文件加载）的结果。"
                            "pack_text 留空时原样透传，非空时被 PACK 结果覆盖。"),
                io.Combo.Input(
                    "language", display_name="取哪一版",
                    options=LANG_OPTIONS, default="auto", optional=True,
                    tooltip="只对**旧的双语 PACK**（[1] 中文版 / [2] 英文版）"
                            "有意义 —— 决定读哪一侧。auto = 英文版优先。"
                            "输出侧一律按英文单版规范化（段标题 EN、EN 逗号、"
                            "EN 的 no-text / DELIVERY / MUSIC block）；被指定"
                            "读中文侧时节点不翻译，会由解析报告按 §1.3 报出来。"),
                io.Float.Input(
                    "default_duration", display_name="缺省段长（秒）", default=11.0,
                    min=0.25, max=15.0, step=0.25, round=False, optional=True,
                    tooltip="段标题没写时长（如「11s+1.6=12.6」）时用这个值。"
                            "SKILL §0.1 的单段新增上限就是 11s，所以缺省给 11。"),
                io.Boolean.Input(
                    "auto_fix", display_name="自动修正", default=True,
                    optional=True, advanced=True,
                    tooltip="补全 no-text 首句、接续段的 1.6 秒回放句；命中配乐"
                            "判据时把 N/A 换成 MUSIC block。修过的项会在 report "
                            "里单列（与 issues 分开显示）。"),
                io.String.Input(
                    "session_name", display_name="会话名（版本）", default="",
                    multiline=False, optional=True, advanced=True,
                    tooltip="落盘一级文件夹名：output/h3_continuous/<剧本名>_vN/（成片同名）。"
                            "填 v5 即 <剧本名>_v5；留空则自动接最新号或另开下一号。\n"
                            "「剧本名」取 PACK 头部的 Project。"),
                io.Combo.Input(
                    "on_issue", display_name="发现问题",
                    options=ISSUE_OPTIONS, default="warn", optional=True,
                    advanced=True,
                    tooltip="warn = 写进 report 继续跑；error = 直接中断，"
                            "适合把 PACK 规范当硬约束用。"),
                # ★ pack_override 必须留在**最后**：ComfyUI 的 widgets_values 按
                #   widget 位置对齐，早于本输入保存的工作流只有前 5 个值。把它插在
                #   中间会让后续 widget 整体错位（on_issue 的 "warn" 被塞进
                #   pack_override，直接导致 PACK 解析报「没有解析到任何分镜」）。
                #   放末尾则旧工作流前 5 个值照常对齐，本项拿到默认空串。
                io.String.Input(
                    "pack_override", display_name="PACK覆盖(内部)",
                    default="", multiline=True, optional=True, advanced=True,
                    tooltip="由前端「分镜提示词编辑器」写入：非空时用它代替 "
                            "pack_text 参与解析（实时编辑结果直接覆盖 parser），"
                            "留空则照常读 pack_text。手动编辑请勿填。"),
                # ★ 新增 widget 一律追加在**末尾**（同上：widgets_values 按位置对齐）。
                io.Boolean.Input(
                    "normalize", display_name="按 skill 自动转化", default=True,
                    optional=True, advanced=True,
                    tooltip="输入不是规范 PACK 时，先按 marquee_director/skill/ "
                            "那套规则转化再解析：补 PACK 头部与段标题（整段式脚本"
                            "一镜一段，只补标题不切镜）、段内镜号重编并同步 "
                            "appears in、段标题时长写回"
                            "名义值。转化了什么会列在 report 的「已按 skill 规范"
                            "转化」一节；转化后的完整 PACK 从「规范PACK」输出口"
                            "取。\n"
                            "只做形态与格式：**不改写你的描述文本、不翻译中文、"
                            "不合并/拆分段**——那三件事属于作者与 743 英译节点。"
                            "关掉它则按原样解析（老行为）。"),
                # 吸收日常 storyboard.json 存档（追加在末尾且 optional，旧图零错位）。
                io.Boolean.Input(
                    "save_storyboard", display_name="自动存档 storyboard.json",
                    default=False, optional=True, advanced=True,
                    tooltip="勾选后每次解析成功自动将分镜 JSON 写入会话目录 "
                            "output/h3_continuous/<剧本名>_vN/storyboard.json，"
                            "无需再单独接「H3 剧本存档」节点。默认关 = 零副作用。"),
            ],
            outputs=[
                io.String.Output("shots_json", display_name="分镜JSON"),
                io.String.Output("report", display_name="解析报告"),
                io.Int.Output("segment_count", display_name="段数"),
                io.String.Output(
                    "pack_info", display_name="PACK信息",
                    tooltip="JSON：头部（项目/模式/总时长/段数/画幅）+ 每段时长"
                            "+ 需要接的几个参考图槽位。接到「H3 导演」的 "
                            "pack_info 入口，导演面板就能显示"
                            "这份 PACK 的概要，并和画布尺寸对账。"),
                io.String.Output(
                    "normalized_pack", display_name="规范PACK",
                    tooltip="按 skill 规范转化后的完整 PACK 文本（可直接粘回 "
                            "pack_text 再跑，结果不变）。「自动转化」关掉时为空。"),
            ],
        )

    @classmethod
    def execute(cls, pack_text=None, shots_json=None, language="auto",
                default_duration=11.0, auto_fix=True, session_name="",
                on_issue="warn", pack_override=None,
                normalize=True, save_storyboard=False) -> io.NodeOutput:
        # 前端「实时编辑器」写入的覆盖优先：非空就以它代替外侧 pack_text 解析。
        # ★ 健壮性守卫：ComfyUI 的 widgets_values 是按 widget **位置**对齐的。
        #   pack_override 是后加到本 schema 的；在它之前保存的工作流只有前几个
        #   widget 值，加载时位置整体错位 —— 会把 on_issue 的 "warn" 塞进
        #   pack_override。若照单全收，execute 就拿 "warn" 去解析，整条链直接报
        #   「没有解析到任何分镜」。所以这里只接受「看起来像 PACK」的覆盖值
        #   （含段标题 ########## S01 或镜内标记 [Shot N]），其余一律忽略、
        #   退回 pack_text。（见 schema 里 pack_override 的注释：它必须留在
        #   最后，新增 widget 一律追加在末尾。）
        override = str(pack_override or "").strip()
        if override and not _looks_like_pack(override):
            override = ""
        text = override or str(pack_text or "").strip()
        incoming = str(shots_json or "").strip()

        # 资源读数（2026-12-05 加）：这一轮链在 ``UNETLoader`` 上 2.58 秒崩于
        # ``os error 1455``（页面文件太小），而 PACK 是崩之前**最后跑完**的那个节点
        # —— 这条读数本来就能提前说清"卡的是提交内存，不是显存也不是物理内存"。
        # 放在分流之前，透传模式和解析模式都覆盖；只打印，**不拦渲染**。
        note = memory_readout(env_float("MARQUEE_COMMIT_FLOOR_GB", 16.0, 1.0, 4096.0))
        if note:
            log(note)

        # ---- Pass-through: no PACK pasted, forward whatever is wired --------
        if not text:
            if not incoming:
                raise ValueError(
                    "H3 分镜提示词 PACK：既没有粘贴 PACK 文本，也没有接入 "
                    "shots_json。请把 PACK 粘进 pack_text，或把分镜 JSON 接到 "
                    "shots_json 入口。")
            count = _count_shots(incoming)
            passthrough_info = {
                "header": pp.pack_header({}),
                "segments": [],
                "ref_slots": _ref_slots_of_json(incoming),
                "passthrough": True,
                "shot_count": count,
            }
            return io.NodeOutput(
                incoming,
                "透传模式：pack_text 为空，原样转发已接入的分镜 JSON（%d 个分镜）。"
                % count,
                count,
                json.dumps(passthrough_info, ensure_ascii=False),
                "",
            )

        # ---- Parse（可选：先按 skill 规范化）--------------------------------
        # ★ 只解析**一次**：normalize() 内部就是 parse_pack，把它的 segments 直接
        #   拿来用。若这里再 parse 一遍规范化后的文本，配乐判据会看到节点自己补的
        #   纪律句（"the score"），凭空判成"命中配乐"—— 见 prompt_pack 的
        #   ``_FIXED_CLAUSES``。
        norm = None
        if normalize:
            norm = nz.normalize(
                text, language=language,
                default_duration=float(default_duration or 11.0),
                auto_fix=bool(auto_fix),
                gen_limit=storyboard_mod.gen_limit())
            segments, meta, issues = norm.segments, norm.meta, norm.issues
        else:
            segments, meta, issues = pp.parse_pack(
                text, language=language,
                default_duration=float(default_duration or 11.0),
                auto_fix=bool(auto_fix),
                gen_limit=storyboard_mod.gen_limit())
        if not segments:
            raise ValueError("H3 分镜提示词 PACK：没有解析到任何分镜。%s"
                             % ("；".join(issues) if issues else ""))

        # 两层落盘名的两个来源，都在这里定死，下游只读不算：
        #   剧本名 = PACK 头部的 Project（中文片名原样保留）
        #   会话名（版本）= 控件优先，留空 = Project（Director 那侧再把它折成 rN）
        # ★ 名字**必须在这一处算**：面板 /h3/pack_preview 和渲染走的是同一个
        #   core.naming.safe_session_name，任何一侧自己算一遍就会分叉成两个目录，
        #   表现为「断点渲染又从第 1 段开始」。
        script = _safe_session_name(meta.get("Project"), meta.get("项目"))
        # 统一会话名 = 剧本名 + v 序列号（v5 → 剧本名_v5；占位/空 → 自动拾下一个号）。
        # 目录仍由 resolve_session_dir 剥回 vN，现有 h3_continuous/<剧本>/vN/ 不变。
        name = session_mod.derive_session_name(script, session_name)
        board = pp.to_shots_json(segments, session_name=name, script_name=script)
        # parse_pack 只在正文上跑配乐判据，并把结果放进 meta（见 prompt_pack）
        music_hit = tuple(meta.pop("music_hit", ()) or ())

        # 收集自动修复条目（成功日志，不进 issues）—— 上报给面板单列，免得
        # 用户误以为"已自动补 no-text 首句"是 bug。必须在 format_report 之前。
        fixes = []
        for seg in segments:
            for fix in (seg.get("fixes") or ()):
                fixes.append("%s：%s" % (seg["id"], fix))

        report = pp.format_report(segments, meta, issues, music_hit=music_hit,
                                  fixes=fixes)
        slot_line = _ref_slot_line(segments)
        if slot_line:
            report += "\n" + slot_line + "\n"

        # 规范化做了什么 —— 单列一节。与 fixes（解析层自动补的句子）分开：
        # 这一节改的是**形态**（头部/段标题/镜号），fixes 改的是**句子**。
        norm_text = ""
        if norm is not None:
            norm_text = norm.pack_text or ""
            if norm.changes:
                report += ("\n【已按 skill 规范转化】（输入形态：%s）\n%s\n"
                           % (norm.form,
                              "\n".join("  · " + c for c in norm.changes)))
            else:
                report += "\n【已按 skill 规范转化】输入已符合规范（%s），未改动。\n" % norm.form

        if issues and str(on_issue).strip().lower() == "error":
            raise ValueError("H3 分镜提示词 PACK：%d 处不符合规范\n%s"
                             % (len(issues), "\n".join("  · " + i for i in issues)))

        info = pp.pack_info_json(segments, meta, {
            "session_name": name,
            "script_name": script,
            # ★ 剧本给每张 ``<Picture N>`` 声明的角色（人物 / 场景），交给导演节点
            #   与**实际接进来的图**对账。纯只读：解析不出就留空 dict，下游不报。
            #   实测 2026-12-04：槽 3/4 接反，剧本那句 "all light and colour follow
            #   <Picture 3>" 于是让模型去 follow 一张白底棚拍人物图的光 —— 成片
            #   光线不稳、忽明忽暗，而节点此前一个字都不报。
            "ref_roles": pp.picture_roles(norm_text or text),
            "issues": list(issues),
            "fixes": fixes,
            "music_hit": list(music_hit),
            "normalize": {
                "on": bool(normalize),
                "form": (norm.form if norm is not None else ""),
                "changes": (list(norm.changes) if norm is not None else []),
            },
        })
        payload = json.dumps(board, ensure_ascii=False, indent=2)
        if save_storyboard:
            from . import json_io_nodes as _json_io
            _save_dir, _save_script, _save_name = session_mod.resolve_session_dir(
                name, script=script)
            _saved_path = _json_io.write_storyboard(_save_dir, payload)
            report += "\n【剧本存档】已自动保存到 %s\n" % _saved_path
            log("%s: 自动存档 -> %s", PARSE_LABEL, _saved_path)
        log("%s: %d segment(s), 剧本=%s, 会话=%s, %d issue(s), 转化 %d 处",
            PARSE_LABEL, len(segments), script, name, len(issues),
            len(norm.changes) if norm is not None else 0)
        return io.NodeOutput(payload, report, len(segments),
                             json.dumps(info, ensure_ascii=False), norm_text)


def register_with_extension(ext):
    """Return node classes for MarqueeDirectorExtension.get_node_list()."""
    return [H3PromptPackParser]
