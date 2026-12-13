# -*- coding: utf-8 -*-
"""2026-12-04 台词语言标签：两处判定口径必须一致。

旧行为：``translate_nodes._norm_dialogue`` 缺标签时**无条件补 [Chinese]**，而
``prompt_pack._ensure_dialog_lang_tag`` 按 CJK 判（汉字 → Chinese，否则 EN）。
同一句无标签的英文台词，走英译节点会被标成 [Chinese]、走打包节点会被标成 [EN] ——
模型照着中文念，而这条链路全程静默。本项目当前只跑中文剧本，所以一直没暴露。

这里钉住：
1. 汉字台词的结果**不变**（仍补 [Chinese]）—— 向后兼容；
2. 无标签的非汉字台词补 [EN]，与打包节点一致；
3. 已有的语言标签原样保留（[Japanese] / [EN] 都不能被改写）；
4. 两条链路对同一输入给出同一个标签（这才是本轮真正要修的东西）。

跑法：  python tests/test_v29_dialog_lang_tag.py   （全绿退出码 0）
"""
import importlib.machinery
import importlib.util
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "marquee_director")

for _name in ("comfy_api", "comfy_api.latest"):
    _m = types.ModuleType(_name)
    _m.__path__ = []
    sys.modules[_name] = _m
_io = types.ModuleType("comfy_api.latest.io")


class _Any:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, item):
        return _Any


class _IO:
    def __getattr__(self, item):
        return _Any


_io.ComfyNode = type("ComfyNode", (), {})
_io.Schema = type("Schema", (), {})
_io.NodeOutput = type("NodeOutput", (), {"__init__": lambda s, *a: None})
_io.Clip = _io.String = _io.Boolean = _io.Combo = _io.Int = _io.Float = _IO()
sys.modules["comfy_api.latest.io"] = _io

_pkg = types.ModuleType("marquee_director")
_pkg.__path__ = [os.path.dirname(PKG)]
sys.modules["marquee_director"] = _pkg
# translate_nodes 顶层只要 log —— 桩打在 core.log 这一层，
# 不打在 common 门面上：门面会把它转发的所有名字一起拖进来，桩就白打了。
_core = types.ModuleType("marquee_director.core")
_core.__path__ = []
sys.modules["marquee_director.core"] = _core
_c = types.ModuleType("marquee_director.core.log")
_c.log = lambda *a, **k: None
_c.warn = lambda *a, **k: None
_c.LOG_PREFIX = "[H3 Director]"
sys.modules["marquee_director.core.log"] = _c
_core.log = _c


def _load(path, name):
    ld = importlib.machinery.SourceFileLoader(name, path)
    sp = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


pp = _load(PKG + os.sep + "prompt_pack.py", "marquee_director.prompt_pack")
tn = _load(PKG + os.sep + "translate_nodes.py", "marquee_director.translate_nodes")

FAILS = []


def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        FAILS.append(msg)


# 1) 汉字台词：行为不变
check(tn._norm_dialogue("<d>信呢？</d>") == "<d>[Chinese] 信呢？</d>",
      "汉字台词仍补 [Chinese]（向后兼容）")
check(tn._norm_dialogue("「你到底想怎样？」") == "<d>[Chinese] 你到底想怎样？</d>",
      "引号对白仍补 [Chinese]")

# 2) 无标签的非汉字台词：补 [EN]（旧行为是错的 [Chinese]）
check(tn._norm_dialogue("<d>Hello there</d>") == "<d>[EN] Hello there</d>",
      "无标签英文台词补 [EN]，不再被硬标成 [Chinese]")
check(tn._norm_dialogue("<d>こんにちは</d>") == "<d>[EN] こんにちは</d>",
      "无标签假名台词不会被当成中文（假名不在 CJK 统一汉字区间内）")

# 3) 已有标签原样保留
check(tn._norm_dialogue("<d>[EN] line</d>") == "<d>[EN] line</d>",
      "已有 [EN] 原样保留")
check(tn._norm_dialogue("<d>[Japanese] こんにちは</d>")
      == "<d>[Japanese] こんにちは</d>",
      "已有 [Japanese] 原样保留 —— 判定只补缺，不改写")

# 4) 两处口径一致（本轮真正要修的东西）
for _raw in ("<d>信呢？</d>", "<d>Hello there</d>", "<d>[EN] line</d>",
             "<d>[Japanese] こんにちは</d>", "<d>1234</d>"):
    _a = tn._norm_dialogue(_raw)
    _b = pp._ensure_dialog_lang_tag(_raw)
    check(_a == _b, "两处标签一致：%r → %r / %r" % (_raw, _a, _b))

# 5) 端到端：protect → restore 之后，无标签英文台词带的是 [EN]
_body = ('[Shot 1] At 00:02.000 he turns. (S1) <d>Hello there</d> '
         'from 00:02.000 to 00:03.000.')
_prot, _store = tn.protect_dialogue(_body)
_back, _miss = tn.restore_dialogue(_prot, _store)
check(_miss == [] and "<d>[EN] Hello there</d>" in _back,
      "protect/restore 往返后英文台词带 [EN]：%r" % _back)

print("FAIL:", FAILS if FAILS else "无 —— 全部通过")
sys.exit(1 if FAILS else 0)
