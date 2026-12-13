# -*- coding: utf-8 -*-
"""routes 缓存层回归 —— 2026-10-08 性能优化。

背景
----
面板不是「点一次解析一次」，而是一直在问：PACK 文本框每敲一下发一次
/h3/pack_preview、时间线每段完成拉一次 /h3/session、参考图每次重绘拉一次
/h3/input_images。这些端点以前每次都全量重做（两遍 PACK 解析、一次目录树
walk）。于是加了一层缓存。

缓存一旦加错，失败模式全是**静默的**：返回上一份结果 → 面板显示旧数据，
用户以为渲染参数没生效。所以本文件把每一条边界都钉死：

  1) pack 缓存：同文本命中 / 改文本必失效 / 会话名参与键 / 返回值是副本
  2) LRU 容量有界，且真的会淘汰
  3) / 4) ffprobe 与 panel 元数据两节 —— **2026-12-04 步骤 5 随被测函数删除**
     （/h3/session 不再下发没人读的 seconds / prompt / speakers /
     planned_seconds，于是"每次轮询按段 fork ffprobe"这件事本身消失了）。
     删除理由与教训去向写在那一节的位置上。
  5) _find_session 不再重复调用 _session_dirs（用计数器证明）
  6) 语言守卫仍然拦住「往不存在的版块写回」，且两个端点口径一致

跑法: python tests/test_routes_cache.py   （全绿则退出码 0）
"""
import importlib.machinery
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "marquee_director")
# 本包在 <ComfyUI>/custom_nodes/ 下，所以上两级就是 ComfyUI 根目录。
# routes._find_session 现在直接用 session.sanitize（本尊，且不吃 torch），而
# session.py 顶部要 import folder_paths —— 没有这条路径就找不到它。
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, ROOT, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)


# ---------------------------------------------------------------------------
# 加载 routes.py：它顶层 import aiohttp，离线跑不起，所以把它换成最小桩，
# 其余代码原样执行 —— 被测逻辑是缓存本身（naming 用真模块，见下面的 core 桩）。
# ---------------------------------------------------------------------------
class _FakeWeb:
    def json_response(self, *a, **k):
        return None

    def Response(self, *a, **k):
        return None


class _FakeAiohttp:
    web = _FakeWeb()

    def __init__(self, *a, **k):
        pass


sys.modules.setdefault("aiohttp", _FakeAiohttp())

pp_loader = importlib.machinery.SourceFileLoader(
    "md_pp", os.path.join(PKG, "prompt_pack.py"))
pp_spec = importlib.util.spec_from_loader("md_pp", pp_loader)
pp = importlib.util.module_from_spec(pp_spec)
pp_loader.exec_module(pp)
sys.modules["md_pp"] = pp

rd_loader = importlib.machinery.SourceFileLoader(
    "marquee_director.routes", os.path.join(PKG, "routes.py"))
rd_spec = importlib.util.spec_from_loader("marquee_director.routes", rd_loader)
routes = importlib.util.module_from_spec(rd_spec)
# routes 用相对 import（from . import prompt_pack），必须让它认得自己的包：
# 声明 __package__，并把兄弟模块注册进 sys.modules。
routes.__package__ = "marquee_director"
_pkg = type(sys)("marquee_director")
_pkg.__path__ = [PKG]
_pkg.prompt_pack = pp
sys.modules["marquee_director"] = _pkg
sys.modules["marquee_director.prompt_pack"] = pp
# 桩打在 core.log / core.naming 真正住人的那一层，不再打整个门面的桩。
# naming 用**真模块**：只依赖标准库，而会话名算成哪个目录正是路由要测的事。
_core = type(sys)("marquee_director.core")
_core.__path__ = [os.path.join(PKG, "core")]
sys.modules["marquee_director.core"] = _core
_log = type(sys)("marquee_director.core.log")
_log.log = _log.warn = lambda *a, **k: None
sys.modules["marquee_director.core.log"] = _log
_core.log = _log
rd_loader.exec_module(routes)

# 一份最小可解析的 PACK（英文单版、六字段、分段形态）
PACK = (
    "===== SHOT PROMPT PACK =====\n"
    "Project : bench_project\nMode : narrative\nTotal duration : 16s\n"
    "Segments : 2\nAspect : 16:9\nMusic : N/A\n\n"
    "ENGLISH VERSION\n\n"
    "########## S01 / 8s / EN ##########\n"
    "subject_definitions:\n<Subject 1> Kate <Picture 1>, amber hair, blue coat.\n"
    "summary:\nA woman walks into a lit room and stops.\n"
    "retention_analysis:\nThe reveal of the empty chair lands in second one.\n"
    "detailed_description:\nA medium shot, camera pushes in slowly, no new "
    "spoken word in the last 1.6 seconds.\n"
    "overall_soundscape:\nRoom tone, distant traffic.\n"
    "non_diegetic_music:\nN/A\n\n"
    "########## S02 / 8s / EN ##########\n"
    "subject_definitions:\n<Subject 1> Kate <Picture 1>, amber hair, blue coat.\n"
    "summary:\nShe sits down and speaks.\n"
    "retention_analysis:\nThe line lands hard.\n"
    "detailed_description:\nA close shot, static camera, she says <d>Finally."
    "</d> then no new dialogue in the last 1.6 seconds.\n"
    "overall_soundscape:\nRoom tone.\n"
    "non_diegetic_music:\nN/A\n\n"
    "END OF PACK\n"
)


# ===========================================================================
# 1) pack 缓存
# ===========================================================================
routes._preview_cache.clear()

base = routes._cached_preview(PACK, "sess_a")
check(base.get("ok") is True, "首次 _cached_preview 应返回 ok=True")
check(len(base.get("segments") or []) == 2,
      "应解析出 2 段，实得 %d" % len(base.get("segments") or []))

# 同一请求再打一次 —— 计时上应该几乎为 0（纯查表）
t0 = time.perf_counter()
again = routes._cached_preview(PACK, "sess_a")
hit_ms = (time.perf_counter() - t0) * 1000
check(again == base, "同文本同会话名的第二次调用结果必须与第一次一致")
check(hit_ms < 5.0,
      "缓存命中应在 5ms 内，实得 %.2fms" % hit_ms)

# 会话名参与键：同名不同会话不能互相污染
other = routes._cached_preview(PACK, "sess_b")
check(other is not base, "不同 session_name 必须算出独立结果")

# 文本改动必失效
edited = PACK.replace("A medium shot", "A wide shot")
fresh = routes._cached_preview(edited, "sess_a")
check(fresh != base, "文本改动后必须重新解析，不能返回旧结果")
detail = ((fresh.get("segments") or [{}])[0].get("full_fields") or {})
check("wide shot" in str(detail.get("detailed_description")),
      "改动后的正文应出现在新结果里")

# ★ 返回的是副本：调用方就地修改不得污染缓存
mutated = routes._cached_preview(PACK, "sess_a")
mutated["segments"].append({"id": "BOGUS"})
mutated["issues"].append("BOGUS")
after = routes._cached_preview(PACK, "sess_a")
check(len(after["segments"]) == 2,
      "调用方改坏返回值后，后续命中仍应是 2 段（实得 %d）"
      % len(after["segments"]))
check("BOGUS" not in after["issues"],
      "调用方对 issues 的修改泄漏进了缓存")

# 空 session_name 与 None 必须是不同的键（不能被 _content_key 折叠成一个）
check(routes._content_key("x", None) != routes._content_key("x", ""),
      "_content_key 必须区分 None 与空串")


# ===========================================================================
# 2) LRU 有界
# ===========================================================================
routes._preview_cache.clear()
for i in range(routes._PREVIEW_CACHE_MAX + 12):
    routes._cached_preview(PACK + "\n<!-- %d -->" % i, "s%d" % i)
check(len(routes._preview_cache) <= routes._PREVIEW_CACHE_MAX,
      "缓存条目数应受 _PREVIEW_CACHE_MAX 约束，实得 %d"
      % len(routes._preview_cache))


# ===========================================================================
# 3) / 4) 这两节测 ffprobe 时长缓存与 panel 元数据缓存 —— 随被测函数一起删掉
# ===========================================================================
# 2026-12-04 步骤 5：/h3/session 不再下发 ``seconds``（面板从不读它，而它正是
# v20 自查 P2「每次轮询按段 fork ffprobe」的唯一源头），也不再下发
# prompt / speakers / planned_seconds —— 时间线每一格的「讲了什么」一直是前端按
# **当前 PACK** 现算的（h3_director.js 的 segBrief），磁盘存档那份摘要从下发那天
# 起没被读过。``_ffprobe_seconds`` / ``_load_panel_meta`` 与它们的缓存随之删除，
# 这两节的被测对象不复存在。
# 两条仍然有效的教训换了地方钉：
#   · 缓存往返后必须是**深**副本、int 键不许变成 str →
#     tests/test_pack_preview_args.py 的"返回值仍是副本"那节（已含嵌套列表与
#     issues 两处 append）；
#   · 子进程输出显式 encoding="utf-8"、失败结果也要缓存 →
#     analysis/02-invariants.md ROUTE-04（标退役，理由同上）。


# ===========================================================================
# 5) _find_session：_session_dirs 只该算一次
# ===========================================================================
calls = {"n": 0}
_real_dirs = routes._session_dirs
tmp_root = os.path.join(HERE, "_tmp_cache_roots", "h3_continuous")
os.makedirs(os.path.join(tmp_root, "my_session"), exist_ok=True)


def _counting_dirs():
    calls["n"] += 1
    return [tmp_root]


routes._session_dirs = _counting_dirs
try:
    calls["n"] = 0
    hit = routes._find_session("my_session")
    check(hit is not None and os.path.isdir(hit),
          "应按名字找到会话目录，实得 %r" % (hit,))
    check(calls["n"] == 1,
          "_session_dirs 应只调用 1 次（原来在候选循环里被调 2~3 次），"
          "实得 %d 次" % calls["n"])
finally:
    routes._session_dirs = _real_dirs
    try:
        os.rmdir(os.path.join(tmp_root, "my_session"))
        os.rmdir(tmp_root)
        os.rmdir(os.path.dirname(tmp_root))
    except OSError:
        pass


# ===========================================================================
# 6) 语言守卫：两个写回端点口径一致，且真的拦住
# ===========================================================================
# 英文单版 PACK 上要求写中文侧 → 必须拒（原文一字不改）
blocked_a = routes._pack_rebuild(PACK, [{"index": 1, "fields": {}}], "zh")
blocked_b = routes._pack_apply_block(PACK, [{"index": 1, "body": "x"}], "zh")
for label, res in (("rebuild", blocked_a), ("apply_block", blocked_b)):
    check(res.get("ok") is False,
          "%s: 英文单版 PACK 上 lang=zh 必须被拒" % label)
    check(res.get("unchanged") is True,
          "%s: 拒绝时必须标记 unchanged" % label)
    check(res.get("text") == PACK,
          "%s: 拒绝时原文必须一字不改" % label)
    check("中文" in str(res.get("warning")),
          "%s: 拒绝必须带可读的 warning" % label)

# 两侧口径必须一致（合成前是两份复制粘贴的代码，最容易分叉）
check(blocked_a["warning"] == blocked_b["warning"],
      "两个写回端点的拒绝文案不一致 —— 守卫已分叉")

# 命中语言侧 → 正常放行
ok_a = routes._pack_rebuild(PACK, [{"index": 1, "fields": {
    "detailed_description": "REPLACED BODY"}}], "en")
check(ok_a.get("ok") is True, "lang=en 在英文 PACK 上必须放行")
check("REPLACED BODY" in ok_a.get("text", ""),
      "放行时改动必须真的写进文本")

# lang=None 一律放行（全篇定位）
ok_none = routes._pack_rebuild(PACK, [{"index": 1, "fields": {
    "detailed_description": "NULL LANG BODY"}}], None)
check(ok_none.get("ok") is True, "lang=None 必须放行")


# ===========================================================================
if FAIL:
    print("FAIL (%d)" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("routes 缓存层回归: 全部通过")