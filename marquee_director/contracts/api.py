# -*- coding: utf-8 -*-
"""面板消费的三个 HTTP 端点：**每个键写明它是给谁读的**。

为什么要有这个文件
------------------
路由与面板是两份语言、两份真相。``h3_director.js`` 读一个后端不发的键不会报错
（只会拿到 ``undefined``），后端发一个面板不读的键也不会报错（只是白占带宽）。
第 4 步清出来的那批静默故障全是这一形：``seg.fields`` 被读了 4 次而 payload 里
从来没有它；``pack_text`` 的注释写着"面板据此…"，而面板压根没读。

所以这里把三件事分开写清楚，并由 ``tests/test_api_contract.py`` 双向核对：

``ui``
    **前端契约**：面板真的读它。闸门要求 JS 里能找到这个键的取用写法
    （``x.key`` / ``x["key"]`` / ``const {key} = x``）。找不到就红 —— 这一条
    专门拦"注释说面板在用、其实没人读"。
``debug``
    只给**人**看：随响应下发，方便 curl / 控制台排查，但住在 payload 的
    ``debug`` 子对象里。闸门要求 JS 一次都不出现 ``.debug`` 取用，所以整个子树
    天然被隔离，不必逐个键去猜。
``inert``
    别的层的现成结构**顺带**透传上来的（典型是 ``header``：它出自
    ``prompt_pack.pack_header``，节点报告也在用）。既不承诺前端读，也不禁止，
    但**必须登记** —— 加了新键不登记，闸门就红。

新增一个键的正确做法：先想清楚它是哪一类。想不出 ``ui`` 的读法在哪，就不要放进
``ui``。反过来，删一个 ``ui`` 键必须同时删掉面板里的读法，否则它退化成
``undefined``（静默）。

本模块不 import aiohttp / routes，纯声明 —— 于是面板不在、ComfyUI 没起也能读它、
测它。
"""

from __future__ import annotations

from ..prompt_pack import FATAL_CODES, ISSUE_FIELDS

UI = "ui"
DEBUG = "debug"
INERT = "inert"

#: 每个端点的形状。``levels`` 的键是"层名"，约定：
#:   ``top``        = 响应本身
#:   ``<name>[]``   = ``<name>`` 数组的**元素**
#:   ``<name>``     = ``top`` 里的一个子对象
#:   ``debug``      = ``top.debug`` 子对象（UI 禁区）
#: 每层的值是 ``{键名: (种类, 一句话理由)}``；``required`` 是"ok=True 时必须出现"。
SPEC = {
    "/h3/pack_preview": {
        "producer": "_pack_preview",
        "levels": {
            "top": {
                "ok": (UI, "解析是否成功（失败时另有 error/ok=False 分支）"),
                "effective_text": (UI, "本次真正解析的文本（规范化开时 = 规范 PACK）；"
                                     "编辑器切段与写回都用它，不是 ①-A 源文"),
                "header": (UI, "六项头部卡片（按固定名单取，见 header 层）"),
                "segments": (UI, "时间线/参考图/编辑器三个版块共用的段列表"),
                "session_name": (UI, "后端算好的会话名，面板不再自己猜"),
                "total_new_seconds": (UI, "报告里「新增时长」合计"),
                "total_gen_seconds": (UI, "报告里「实际生成时长」合计"),
                "issues": (UI, "①-C 报告的「剧本问题」，元素形状见 ISSUES"),
                "fixes": (UI, "①-C 报告的「已自动修复」（节点修过的项）"),
                "has_en": (UI, "有没有英文侧 → 决定 EN 标签显不显示"),
                "has_zh": (UI, "有没有中文侧 → 单语 PACK 时藏掉 ZH 标签"),
                "debug": (DEBUG, "诊断子树本身（内容见 debug 层）—— 面板不许读"),
            },
            "segments[]": {
                "id": (UI, "段号（S01…）：标题、写回定位、报告都靠它"),
                "new_seconds": (UI, "本段新增时长（标尺格子）"),
                "handoff_seconds": (UI, "交给下一段的尾窗（标尺里单独一段）"),
                "gen_seconds": (UI, "整段真实长度 = new + 段首回放窗"),
                "pictures": (UI, "本段引用了哪几张参考图"),
                "full_fields": (UI, "六字段正文（英文侧），编辑器那一栏"),
                "full_fields_zh": (UI, "六字段正文（中文侧），对照/编辑"),
                "prompt": (UI, "进模型的那段正文（segBrief 等的原料）"),
                "pack_range": (UI, "整段式 [Shot N] 稿子的原文行区间（写回兜底）"),
            },
            "header": {
                "project": (UI, "片名（面板标题；空则退回「未命名项目」）"),
                "mode": (UI, "生成模式：头部六项之一，按**键名数组**动态取（js:3647）"),
                "total_duration": (UI, "头部写的总时长（人读的字符串，不是秒数）"),
                "segments": (UI, "头部声明的段数（与实际解析段数对不上时报警告）"),
                "aspect": (UI, "画幅 16:9：头部六项之一（js:3647 的名单）"),
                "music": (UI, "配乐（多数稿子是 N/A）：头部六项之一"),
                "total_duration_s": (INERT, "pack_header 顺带算的秒数版"),
                "version": (INERT, "pack_header 顺带透传"),
                "date": (INERT, "pack_header 顺带透传"),
                "rule_version": (INERT, "pack_header 顺带透传"),
                "layout": (INERT, "pack_header 顺带透传（解析器内部形态）"),
            },
            "debug": {
                "pack_text": (DEBUG, "重建的完整 PACK：curl 与人眼核对头部/段标题用"),
                "pack_source": (DEBUG, "本次吃的是 pack_text 还是 pack_override"),
                "primary_lang": (DEBUG, "本次解析的主侧语言"),
                "parse_args": (DEBUG, "真正生效的 default_duration/auto_fix/language"),
            },
        },
        "required": {
            "top": ("ok", "effective_text", "header", "segments", "session_name", "issues", "fixes",
                    "has_en", "has_zh", "debug"),
            "segments[]": ("id", "new_seconds", "handoff_seconds", "gen_seconds",
                           "pictures", "full_fields", "prompt"),
            "debug": ("pack_text", "pack_source", "primary_lang", "parse_args"),
        },
    },
    "/h3/session": {
        "producer": "_session_state",
        "levels": {
            "top": {
                "ok": (UI, "会话读到了没有"),
                "error": (UI, "给人看的失败原因"),
                "error_code": (UI, "给**代码**判的失败类别（见 SESSION_NOT_FOUND）"),
                "segments": (UI, "磁盘上已渲的段"),
                "done": (UI, "从第 1 段起连续的已渲段数（断点渲染的起点）"),
                "disk_count": (UI, "磁盘段数（漂移横幅的数字）"),
                "drift": (UI, "磁盘段号与面板段号是否已错开"),
                "debug": (DEBUG, "诊断子树本身（内容见 debug 层）—— 面板不许读"),
            },
            "segments[]": {
                "index": (UI, "段号：对号、剔除越界幽灵段都靠它"),
                "file": (UI, "seg_NN.mp4 —— 排查时认文件用（面板拼 URL 用 url）"),
                "url": (UI, "/view?...：时间线播放这一段的地址"),
                "mtime": (UI, "缓存键：重渲才变，破缓存的粒度"),
                "size": (UI, "字节数：0 字节坏片一眼能看出来"),
                "qc": (UI, "质检不干净的标记列表（subtitle_/dialogue_ 打头"
                           "的 skipped/mismatch/exhausted；空表 = 没有要复核的）"),
            },
            "debug": {
                "looked_in": (DEBUG, "查过哪些输出根 ——「会话目录不存在」时唯一线索"),
                "session": (DEBUG, "命中的版本夹名"),
                "script": (DEBUG, "命中的剧本夹名（两层布局的上一级）"),
                "dir": (DEBUG, "命中目录（绝对路径，只给人看）"),
                "joined": (DEBUG, "整片文件在不在、叫什么"),
                "manifest_segments": (DEBUG, "manifest 记了几段（vs 磁盘几段）"),
                "planned_segs": (DEBUG, "面板带上来的段数回显"),
                "name_homogeneous": (DEBUG, "全包共用同一套 sanitize 的哨兵"),
            },
        },
        "required": {
            "top": ("ok", "segments", "done", "disk_count", "drift", "debug"),
            "segments[]": ("index", "file", "url", "mtime", "size", "qc"),
        },
    },
    "/h3/status": {
        "producer": None,          # 处理器内联，没有可离线调用的纯函数
        "levels": {
            "top": {
                "ok": (UI, "状态读到了没有"),
                "error": (UI, "失败原因（人读）"),
                "active": (UI, "这个节点的任务在跑/在排队"),
                "state": (UI, "idle/running/queued/success/error/interrupted"),
                "prompt_id": (UI, "任务号（进度文案里显示）"),
                "node_id": (UI, "回显查询的节点，防串号"),
                "repair_segment": (UI, "单段修复时「正在渲第几段」的判据"),
                "debug": (DEBUG, "队列输入快照子树本身 —— 面板不许读"),
            },
            "debug": {
                "session_name": (DEBUG, "队列里那份输入的会话名"),
                "matched_by": (DEBUG, "这条状态是按什么认领到的：node_id / session / only"
                                      "（面板挂在 PACK 节点上时不是 node_id）"),
                "resume": (DEBUG, "队列里那份输入有没有勾断点续渲"),
                "run_segments": (DEBUG, "队列里那份输入指定的段区间"),
            },
        },
        "required": {"top": ("ok", "active", "state")},
    },
    "/h3/preflight": {
        "producer": None,          # report 内部结构由 preflight.collect 自己管
        "levels": {
            "top": {
                "ok": (UI, "体检跑通了没有"),
                "cached": (UI, "这轮是缓存还是现算（「重新检查」按钮要反馈）"),
                "report": (UI, "体检正文，结构见 preflight.collect 的 checks"),
                "error": (UI, "给人看的失败原因（体检本身抛异常时才有）"),
            },
        },
        "required": {"top": ("ok", "report")},
    },
    "/h3/pack_export": {
        "producer": None,
        "levels": {
            "top": {
                "ok": (UI, "导出成没成（失败时面板 throw + toast）"),
                "error": (UI, "给人看的失败原因"),
                "name": (UI, "拼 ``/h3/pack_download?name=`` 那条下载链接"),
                "bytes": (UI, "toast 里的 MB 数"),
            },
        },
        "required": {"top": ("ok", "name", "bytes")},
    },
    "/h3/pack_import": {
        "producer": None,          # 顶层是 ``{ok, **import_pack(...)}``
        "levels": {
            "top": {
                "ok": (UI, "导入成没成"),
                "error": (UI, "失败原因（400/403/500 一律是 JSON）"),
                "slots": (UI, "``h3WritePackRefs(data.slots)`` 回填 LoadImage"),
                "script": (UI, "PACK 原文长度（toast 要说「这个包里有没有原文」）"),
                # ★ 写失败时这个键装的是**一句中文错误串**（pack.py:402）—— 面板
                #   只把它当路径显示，所以既不崩也不报错。真正的失败信号是
                #   ok/error，别把它升级成判据（ROUTE-22 讲的正是这类"文案当代码"）。
                "storyboard_path": (UI, "toast 报的分镜 JSON 落盘路径"),
                "meta": (INERT, "import_pack 透传，面板不读（六字段元数据）"),
                "storyboard": (INERT, "import_pack 透传：面板用 script，不用这份 JSON"),
                "pack_dir": (INERT, "import_pack 透传：解包临时目录"),
                "session_name": (INERT, "import_pack 透传：包里的会话名（面板另有来源）"),
                "script_name": (INERT, "import_pack 透传：包里的剧本名"),
            },
        },
        "required": {"top": ("ok", "slots")},
    },
}

#: 面板 API 的**完整**端点清单由闸门核对：routes.py 里每注册一条路由，要么在
#: ``SPEC``（面板吃的 JSON 契约），要么在 ``NON_PANEL_ROUTES``（curl / 节点通道）。
#: 两边都没登记 → 红。防的是"新加一个端点，没人知道它是给谁用的"。

#: ``/h3/pack_preview`` 的 ``issues`` 元素形状。**判红只看 fatal**：
#: 面板曾经用中文子串正则认"这段废了"，后端一改措辞就全线变黄（静默）。
ISSUES = {
    "fields": ISSUE_FIELDS,          # ("text", "code", "fatal")
    "fatal_codes": FATAL_CODES,
}

#: 不由面板调用的端点。**这不是死代码**，是 curl / 节点内部通道 —— 登记在这里，
#: 免得下一次清点又把它们当成"没人用的路由"删掉。
NON_PANEL_ROUTES = {
    "/h3/loras": "闪电渲染下拉的候选（节点控件用；面板不直接拉）",
    "/h3/input_images": "参考图版块的输入图列表（由 ①-B 侧的控件流程消费）",
    "/h3/dump_refs": "把当前参考图槽位倒出来，排查「图与槽对不上」用",
    "/h3/cleanup": "手动清一次会话目录（自动清理走 cleanup.install）",
    "/h3/pack_rebuild": "整块写回六字段：curl 与外部工具通道",
    "/h3/pack_apply_block": "只替换某一段某一字段：curl 与外部工具通道",
    "/h3/pack_download": "面板用（导出下载链接），但没有 JSON 契约",
}


def level_keys(path: str, level: str) -> dict:
    """某一层的 ``{键名: (种类, 理由)}``。"""
    return SPEC[path]["levels"].get(level, {})


def keys_of_kind(path: str, level: str, kind: str) -> tuple:
    return tuple(k for k, (v, _) in level_keys(path, level).items() if v == kind)


def ui_keys(path: str, level: str) -> tuple:
    return keys_of_kind(path, level, UI)


def debug_keys(path: str) -> tuple:
    """该端点 ``debug`` 层声明的全部键名（闸门用它核对面板不读、以及不越权）。"""
    return tuple(level_keys(path, "debug"))


__all__ = ["UI", "DEBUG", "INERT", "SPEC", "ISSUES", "NON_PANEL_ROUTES",
           "level_keys", "keys_of_kind", "ui_keys", "debug_keys"]
