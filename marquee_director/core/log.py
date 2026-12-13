# -*- coding: utf-8 -*-
"""全包唯一的日志出口（T0，零依赖）。

前缀只有 ``LOG_PREFIX`` 这一个，且只有这里的两个函数会打它。以前同一份日志里
并存 ``[H3 Continuous]``、``[Marquee]``、``[H3ScriptTranslate]`` 和前端面板的
``[H3 Director]`` 四种，一条故障线没法用一个关键词 grep 完。

消息正文里保留**小写角色标签**（``join audio:`` / ``face_refine:`` / ``cleanup:``）
说明是哪个子系统在说话，但**不自报节点名** —— 前缀已经说明是这个包，而节点名
随时会改（2026-10-10 就改过一轮）。

:func:`log` 与 :func:`warn` 都会把正文收敛到**当前控制台写得住**的形状，见
:func:`_encode_safe`：包里的告警习惯用 ``⚠`` 起头，而中文 Windows 上重定向的日志
流默认是 GBK，那个字符不在码表里。
"""

from __future__ import annotations

import locale
import logging
import sys

LOG_PREFIX = "[H3 Director]"

#: 只在"目标编码写不下"时启用的替代表。收录的都是 GBK/cp936 里**确实没有**的字符
#: （``→`` ``≥`` ``≈`` 这些 legacy 码表里有，就不动它们，免得日志凭空换写法）。
#: 表里没有的漏网字符走 ``backslashreplace``，宁可看到 ``\\u26a0`` 也不要一坨 traceback。
_GLYPH_FALLBACK = {
    "⚠": "[!]", "✅": "[ok]", "❌": "[x]", "⛔": "[no]",
    "✓": "[ok]", "✗": "[x]", "↔": "<->", "⇒": "=>",
    "−": "-", "²": "^2", "≪": "<<", "\ufe0f": "",
}
_TRANSLATE = str.maketrans(_GLYPH_FALLBACK)


def _target_encodings():
    """这条日志可能落到的所有编码。

    ComfyUI 的 ``app/logger.py`` 自己包了一层流，未必要得到 ``.encoding``，所以
    除了两个标准流和各 handler 的流，再把进程的首选区域编码也算进来 —— 宁可多
    替换一个字符，也不要赌"这个 handler 恰好能写 ``⚠``"。
    """
    seen = []
    for obj in (sys.stdout, sys.stderr):
        seen.append(getattr(obj, "encoding", None))
    for handler in logging.getLogger().handlers:
        seen.append(getattr(getattr(handler, "stream", None), "encoding", None))
    try:
        seen.append(locale.getpreferredencoding(False))
    except Exception:
        pass
    return [e for e in seen if e]


def _encode_safe(text):
    """``text`` 写得住就原样返回，写不住就换掉那几个字符 —— 中文一个字不动。

    没有这一层时，GBK 流上的 ``⚠`` 让 ``logging`` 在 handler 里抛
    ``UnicodeEncodeError``，而 logging 默认只打印 ``--- Logging error ---`` 加 traceback
    就把整行丢掉：2026-12-12 那一趟 v5 渲染的日志里这样刷了七次，等于把"层次塌陷"
    "切点核对""音频质检"这些告警本身删掉了，换成没人读的栈。
    """
    for enc in _target_encodings():
        try:
            text.encode(enc)
            continue
        except LookupError:
            continue
        except (UnicodeEncodeError, ValueError):
            pass
        text = text.translate(_TRANSLATE)
        try:
            text.encode(enc)
        except (UnicodeEncodeError, ValueError):
            text = text.encode(enc, "backslashreplace").decode(enc, "ignore")
        except LookupError:
            pass
    return text


def _emit(level, msg, args):
    text = LOG_PREFIX + " " + str(msg)
    if args:
        try:
            text = text % args
        except (TypeError, ValueError, KeyError):
            # 占位符对不上时 logging 同样只会留一句 "Logging error"，
            # 不如把参数原样附在后面 —— 告警内容比格式干净重要。
            text += " " + " ".join(repr(a) for a in args)
    logging.log(level, _encode_safe(text))


def log(msg: str, *args) -> None:
    """INFO 级。``msg`` 用 printf 风格占位。

    参数是**立刻**展开的（不像直调 ``logging`` 那样惰性）：编码收敛必须发生在
    record 交给 handler 之前，而惰性格式化正好在 handler 里面。渲染一步几十秒，
    这点开销不值一提。
    """
    _emit(logging.INFO, msg, args)


def warn(msg: str, *args) -> None:
    """WARNING 级，与 :func:`log` 同一个前缀。

    单独一个函数而不是让各模块直调 ``logging.warning``：那样每个模块会自己再拼
    一遍前缀，正是要消灭的东西。所有回退路径（边车读不出来、跳过精修、探测失败）
    走这里 —— 级别够高，又不至于让一次可恢复的降级看起来像渲染失败。
    """
    _emit(logging.WARNING, msg, args)
