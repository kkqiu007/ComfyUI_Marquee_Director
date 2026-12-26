# -*- coding: utf-8 -*-
"""面板 API 契约 —— ``contracts/api.py`` 那张表的执法者（2026-12-04 步骤 5）。

为什么要有这个文件
------------------
第 4 步清点出的一整类静默故障，形状都是"**注释说面板在用，其实没人读**"：

  * ``segments[i].fields`` —— 面板读了 4 次，而 payload 里从来没有这个键
    （JS 拿到 ``undefined``，不报错）；
  * ``pack_text`` 的注释写着"面板据此重建头部"，实际面板一次都没读；
  * 反过来 ``/h3/session`` 每次都发 ``prompt / speakers / planned_seconds /
    seconds``，磁盘存档读一遍、ffprobe 起一次，全是没人要的。

这类问题的根因不是"写错了"，而是**没有任何一处能回答"这个键给谁读"**。于是加了一张
登记表（``contracts/api.py``），每个键标 ``ui`` / ``debug`` / ``inert``，然后本文件
把表和现实双向钉住：

  G1  生产者实际下发的键 == 登记表里的键（两个方向都查）
  G2  标成 ``ui`` 的键，面板里必须真找得到取用写法（拦"登记表骗人"）
  G3  面板一次都不许读 ``debug``（拦"给人看的变成契约"）
  G4  ``issues`` 的元素形状与机器码：三键、``fatal ⇒ code 在册``，
      且四个致命码各自能被对应的坏稿子**真的触发**（拦"码只写在注释里"）
  G5  已经退役的键不许复活：后端不发、面板也不读
  G6  路由清单必须全在表里（SPEC 或 NON_PANEL_ROUTES），登记表的种类/理由不能空

★ 每条闸门都有反向对照，写在文件末尾的 ``NEGCTL`` 一节旁边（做法见
  ``analysis/04-test-baseline.md`` 的步骤 5 小节）。闸门本身不成立 = 这张表只是
  又一份没人执行的注释。

跑法: python tests/test_api_contract.py   （全绿则退出码 0）
"""
import ast
import importlib.machinery
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "marquee_director")
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, ROOT, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)


# ---------------------------------------------------------------------------
# 装载 routes（同 tests/test_routes_cache.py 的配方：aiohttp 打桩，naming 用真模块）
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

ROUTES_PATH = os.path.join(PKG, "routes.py")
rd_loader = importlib.machinery.SourceFileLoader(
    "marquee_director.routes", ROUTES_PATH)
rd_spec = importlib.util.spec_from_loader("marquee_director.routes", rd_loader)
routes = importlib.util.module_from_spec(rd_spec)
routes.__package__ = "marquee_director"
_pkg = type(sys)("marquee_director")
_pkg.__path__ = [PKG]
_pkg.prompt_pack = pp
sys.modules["marquee_director"] = _pkg
sys.modules["marquee_director.prompt_pack"] = pp
_core = type(sys)("marquee_director.core")
_core.__path__ = [os.path.join(PKG, "core")]
sys.modules["marquee_director.core"] = _core
_log = type(sys)("marquee_director.core.log")
_log.log = _log.warn = lambda *a, **k: None
sys.modules["marquee_director.core.log"] = _log
_core.log = _log
rd_loader.exec_module(routes)

from marquee_director.contracts import api  # noqa: E402  （登记表本身，靠上面的桩加载）

JS_PATH = os.path.join(ROOT, "web", "js", "h3_director.js")


def js_code():
    """面板源码，**注释整段填平**（保留换行 → 行号与文件一致）。

    ★ ``^\\s*//`` 是错的：``\\s`` 吃换行，会把注释上面那个空行一起抹掉，整份文本
      的行号从那一处起集体前移（本文件早期版本就这么错位了 54 行，报出来的
      "第 6808 行"其实是 6862 行）。用 ``[ \\t]*``。
    """
    from _frontend_source import read_frontend_js
    src = read_frontend_js(ROOT)
    src = re.sub(r"/\*.*?\*/",
                 lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
    src = re.sub(r"(?m)^[ \t]*//.*$", " ", src)
    return src


CODE = js_code()


def js_reads(key):
    """面板代码里对 ``key`` 的取用写法：``.key`` / ``["key"]`` / 引号字面量。

    引号字面量这一路**不是将就**：``/h3/pack_preview`` 的头部卡片是
    ``[["项目","project"], …].forEach`` 加 ``[...,"aspect","music"].forEach``
    这种**按键名数组**动态取的（h3_director.js:3576 / 3647）。只认 ``.key`` 就会
    把"面板明明在读"判成死键 —— 那种闸门会把人往"往 JS 里塞假读法"的方向推。
    """
    pats = (r"\." + re.escape(key) + r"\b",
            r"\[\s*[\"']" + re.escape(key) + r"[\"']\s*\]",
            r"[\"']" + re.escape(key) + r"[\"']")
    return sum(len(re.findall(p, CODE)) for p in pats)


# 严格档：这些键必须挂在**响应对象**上被读（面板里同名变量到处都是，光看键名说明不了问题）
RESP_RECEIVERS = r"(?:data|res|resp|payload|pv|prev|st)"
SEG_RECEIVERS = r"(?:seg|segment|s|item|rows\[\w+\])"


def js_read_on_response(key, receivers=RESP_RECEIVERS):
    return re.search(r"\b%s\s*(?:\.|\?\.)\s*%s\b" % (receivers, re.escape(key)), CODE) \
        or re.search(r"\b%s\s*\[\s*[\"']%s[\"']\s*\]" % (receivers, re.escape(key)), CODE)


def declared(path, level):
    return set(api.level_keys(path, level))


def kinds(path, level):
    return api.level_keys(path, level)


def audit_level(path, level, produced, tag, require=True):
    """G1 的公共体：两个方向 + required 齐全。

    ``require=False`` 只用于**失败分支**（``ok=False`` 的响应本来就只有
    ok/error/error_code/segments/debug）—— 键不许多照查，"必须出现"不适用。
    """
    dec = declared(path, level)
    extra = sorted(set(produced) - dec)
    missing = sorted(set(api.SPEC[path]["required"].get(level, ())) - set(produced)) \
        if require else []
    check(not extra, "%s/%s：后端下发了登记表里没有的键 %s —— 新键要先在 "
                     "contracts/api.py 里写明它是 ui/debug/inert 与给谁读"
          % (tag, level, extra))
    check(not missing, "%s/%s：登记表要求必须出现的键没下发 %s" % (tag, level, missing))
    for k in set(produced) & dec:
        check(kinds(path, level)[k][1].strip() != "",
              "%s/%s.%s：登记了却没写理由" % (tag, level, k))
    return dec


def ui_gate(path, level, produced, tag):
    """G2 的两个方向（只查这一层里**实际下发**的键）。

    正向：标 ``ui`` ⇒ 面板里必须找得到取用写法（拦"登记表骗人"）。
    反向：标 ``debug``/``inert`` ⇒ 面板不许在响应对象上读它（拦"标错方向 →
    下一次清理死键时顺手删掉，前端静默失效"）。反向只查"这个名字全表只住一层"
    的键：像 ``script`` 同时是 ``/h3/pack_import`` 的 ui 键和 ``/h3/session`` 的
    debug 键，光看 ``data.script`` 分不清是谁，硬判会误伤 —— 这类同名的键由
    G5（退役清单）和各自的正向闸门兜。
    """
    have = set(produced)
    for key, (kind, _) in kinds(path, level).items():
        if key not in have:
            continue
        if kind == api.UI:
            if js_reads(key) == 0:
                FAIL.append("%s/%s.%s 登记成 ui，但面板里一处取用都没有 —— "
                            "要么改标 inert/debug，要么把前端读法补上（不许留着骗下一个人）"
                            % (tag, level, key))
            continue
        hit = js_read_on_response(key) or js_read_on_response(key, SEG_RECEIVERS)
        if hit and len([(p, lv) for p in api.SPEC
                        for lv, ks in api.SPEC[p]["levels"].items()
                        if key in ks]) == 1:
            FAIL.append("%s/%s.%s 标成 %s，但面板确实在响应对象上读它（%s）—— "
                        "标错方向的键会被下一次清理当死键删掉"
                        % (tag, level, key, kind, hit.group(0)))


# ===========================================================================
# 1) /h3/pack_preview —— 真跑一遍生产者
# ===========================================================================
PACK = (
    "===== SHOT PROMPT PACK =====\n"
    "Project : contract_project\nMode : narrative\nTotal duration : 16s\n"
    "Segments : 2\nAspect : 16:9\nMusic : N/A\n\n"
    "ENGLISH VERSION\n\n"
    "########## S01 / 8s / EN ##########\n"
    "subject_definitions:\n<Subject 1> Kate <Picture 1>, amber hair.\n"
    "summary:\nA woman walks in.\n"
    "retention_analysis:\nThe chair reveal lands early.\n"
    "detailed_description:\nA medium shot, camera pushes in slowly, no new "
    "spoken word in the last 1.6 seconds.\n"
    "overall_soundscape:\nRoom tone.\n"
    "non_diegetic_music:\nN/A\n\n"
    "########## S02 / 8s / EN ##########\n"
    "subject_definitions:\n<Subject 1> Kate <Picture 1>, amber hair.\n"
    "summary:\nShe sits.\n"
    "retention_analysis:\nThe line lands.\n"
    "detailed_description:\nA close shot, static camera, she says <d>Finally."
    "</d> then no new dialogue in the last 1.6 seconds.\n"
    "overall_soundscape:\nRoom tone.\n"
    "non_diegetic_music:\nN/A\n\n"
    "END OF PACK\n"
)

PREVIEW = routes._pack_preview(PACK, "contract_probe_session")
check(PREVIEW.get("ok") is True,
      "夹具 PACK 必须解析成功，实得 %r / %r"
      % (PREVIEW.get("ok"), PREVIEW.get("issues")))
PATH = "/h3/pack_preview"
audit_level(PATH, "top", PREVIEW.keys(), "preview")
seg0 = (PREVIEW.get("segments") or [{}])[0]
audit_level(PATH, "segments[]", seg0.keys(), "preview")
audit_level(PATH, "header", (PREVIEW.get("header") or {}).keys(), "preview")
audit_level(PATH, "debug", (PREVIEW.get("debug") or {}).keys(), "preview")
for lvl, prod in (("top", PREVIEW.keys()), ("segments[]", seg0.keys()),
                  ("header", (PREVIEW.get("header") or {}).keys()),
                  ("debug", (PREVIEW.get("debug") or {}).keys())):
    ui_gate(PATH, lvl, prod, "preview")

# ★ debug 子树里的键**不许**同时是 ui —— 那等于"给人看的"和"给面板的"是同一个东西
_dbg_keys = set(api.debug_keys(PATH))
_ui_keys = set(api.ui_keys(PATH, "top")) | set(api.ui_keys(PATH, "segments[]")) \
    | set(api.ui_keys(PATH, "header"))
check(not (_dbg_keys & _ui_keys),
      "pack_preview 的 debug 键与 ui 键重名：%s —— 边界一糊，G3 就没意义了"
      % sorted(_dbg_keys & _ui_keys))

# ===========================================================================
# 2) /h3/session —— ok=True 与 ok=False 两条分支都要过表
# ===========================================================================
tmp = os.path.join(HERE, "_tmp_api_contract")
root = os.path.join(tmp, "h3_continuous")
sess_dir = os.path.join(root, "contract_probe")
os.makedirs(sess_dir, exist_ok=True)
for i in (1, 2):
    with open(os.path.join(sess_dir, "seg_%02d.mp4" % i), "wb") as fh:
        fh.write(b"\x00\x00\x00\x18ftypiso6" + b"x" * 40)
with open(os.path.join(sess_dir, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump({"segments": [{"index": 1}, {"index": 2}]}, fh)
empty_root = os.path.join(tmp, "nowhere")
os.makedirs(empty_root, exist_ok=True)

_real_dirs = routes._session_dirs
try:
    routes._session_dirs = lambda: [root]
    ST = routes._session_state("contract_probe", planned_segs=2)
    routes._session_dirs = lambda: [empty_root]
    ST_MISS = routes._session_state("no_such_session", planned_segs=0)
finally:
    routes._session_dirs = _real_dirs

SPATH = "/h3/session"
check(ST.get("ok") is True, "session 夹具应命中，实得 %r" % (ST,))
audit_level(SPATH, "top", ST.keys(), "session")
audit_level(SPATH, "segments[]", (ST.get("segments") or [{}])[0].keys(), "session")
audit_level(SPATH, "debug", (ST.get("debug") or {}).keys(), "session")
ui_gate(SPATH, "top", ST.keys(), "session")
ui_gate(SPATH, "segments[]", (ST.get("segments") or [{}])[0].keys(), "session")
ui_gate(SPATH, "debug", (ST.get("debug") or {}).keys(), "session")

check(ST_MISS.get("ok") is False, "查不到的会话应 ok=False")
check(ST_MISS.get("error_code") == routes.SESSION_NOT_FOUND,
      "失败分支必须带机器码 error_code=%s，实得 %r"
      % (routes.SESSION_NOT_FOUND, ST_MISS.get("error_code")))
check(ST_MISS.get("error_code") != "" and "不存在" not in str(
    ST_MISS.get("error_code")),
      "error_code 是给代码判的，不许塞中文")
audit_level(SPATH, "top", ST_MISS.keys(), "session(miss)", require=False)
audit_level(SPATH, "debug", (ST_MISS.get("debug") or {}).keys(), "session(miss)")
# 失败分支的键集是**封闭**的：面板在 ok=False 时只可能用到这几个，多一个就是没登记
check(set(ST_MISS) == {"ok", "error", "error_code", "segments", "debug"},
      "session 失败分支的形状变了：%s" % sorted(ST_MISS))
check(ST_MISS.get("segments") == [], "ok=False 时 segments 必须是空列表（面板直接 forEach）")
# 面板按 error_code 分支，不是按中文文案（v20 之前是 /会话目录不存在/ 正则）
check(js_read_on_response("error_code"),
      "面板没有从响应对象上读 error_code —— 那它仍在按中文文案判分支")

# ★ 2026-12-05（第 6 轮 N3）：0 字节的 seg_NN.mp4 是"崩在编码中途"留下的壳子。
#   `/view` 本来就不服务空文件，可这条列表以前照把它算成已渲：面板的 doneSet 只认
#   url，于是播放器一个坏块 + 断点续渲从它**后面**接，坏片永远留在链子里。
#   现在两处一起判：后端的 `done` 不数它，面板 absorbSession 跳过它（读 size）。
broken_root = os.path.join(tmp, "broken_h3")
broken_dir = os.path.join(broken_root, "broken_probe")
os.makedirs(broken_dir, exist_ok=True)
with open(os.path.join(broken_dir, "seg_01.mp4"), "wb") as fh:
    fh.write(b"\x00\x00\x00\x18ftypiso6" + b"x" * 40)
open(os.path.join(broken_dir, "seg_02.mp4"), "wb").close()   # 崩在这里留下的壳子
_real_dirs = routes._session_dirs
try:
    routes._session_dirs = lambda: [broken_root]
    BR = routes._session_state("broken_probe", planned_segs=2)
finally:
    routes._session_dirs = _real_dirs
check(BR.get("ok") is True and BR.get("done") == 1,
      "0 字节段仍被算进「从第 1 段起连续已渲」：实得 done=%r" % BR.get("done"))
_sizes = [s.get("size") for s in BR.get("segments") or []]
check(len(_sizes) == 2 and _sizes[0] > 0 and _sizes[1] == 0,
      "段条目必须原样列出 0 字节那条（磁盘段数参与段数漂移判据，删条目会误报"
      "「PACK 改过」），实得 %r" % ([(s.get("index"), s.get("size"))
                                     for s in BR.get("segments") or []],))
check(all(s.get("url") for s in BR.get("segments") or []),
      "url 是 required 键：条目形状不许随文件大小变形，判据放在 size 上")
check(js_read_on_response("size", SEG_RECEIVERS),
      "面板没在段条目上读 size —— contracts/api.py 登记的那条「0 字节坏片一眼能"
      "看出来」的判据根本没生效")

# ★ 2026-12-05（第 7 轮 F-A）：三态质检判决得能从这条路由出来。以前只写在控制台
#   日志里，而日志按大小轮转（.prev / .prev2）—— 一段「重渲三次仍烧字」的成品和
#   一段干净的成品在面板上长得一模一样，人工复核只能凭运气翻日志。
#   段号对齐由 tests/test_session_drift.py ⑧ 守，这里守**谁在读**。
with open(os.path.join(broken_dir, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump({"segments": [{"index": 0, "subtitle_qc": "clean"},
                            {"index": 1, "subtitle_qc": "exhausted"}]}, fh)
try:
    routes._session_dirs = lambda: [broken_root]
    QCR = routes._session_state("broken_probe", planned_segs=2)
finally:
    routes._session_dirs = _real_dirs
_qc_rows = {s.get("index"): s.get("qc") for s in QCR.get("segments") or []}
check(_qc_rows.get(1) == [] and _qc_rows.get(2) == ["subtitle_exhausted"],
      "qc 必须落在正确的段号上（manifest 的 index 从 0 起、seg_NN 从 1 起），"
      "标错一段比不标更糟。实得 %r" % (_qc_rows,))
check(all(isinstance(v, list) for v in _qc_rows.values()),
      "qc 恒为列表：段条目结构不许随质检状态变形（面板不用防『这个键今天有没有』）")
check(js_read_on_response("qc", SEG_RECEIVERS),
      "面板没在段条目上读 qc —— 第 7 轮那条「这段质检没通过」的角标根本没生效")

# ===========================================================================
# 3) 内联处理器（status / preflight / pack_export / pack_import）
#    —— 这四个要摸 ComfyUI 的队列单例或真实磁盘，没法离线真跑，改用 AST 读
#       它们自己写下的响应字面量。
# ===========================================================================
ROUTES_SRC = open(ROUTES_PATH, encoding="utf-8").read()
FUNCS = {}
for _mod in (ROUTES_PATH, os.path.join(PKG, "pack.py")):
    for _n in ast.walk(ast.parse(open(_mod, encoding="utf-8").read(),
                                 filename=_mod)):
        if isinstance(_n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            FUNCS.setdefault(_n.name, _n)


def dict_keys(node):
    return {k.value for k in node.keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def split_debug(node):
    """dict 字面量 → ``(顶层键, debug 子键)``。"""
    top, dbg = set(), set()
    for k, v in zip(node.keys, node.values):
        if k is None:
            continue                      # ``**found`` 那类解包，由 nested 参数补
        if isinstance(k, ast.Constant) and k.value == "debug" \
                and isinstance(v, ast.Dict):
            top.add("debug")
            dbg |= dict_keys(v)
        elif isinstance(k, ast.Constant) and isinstance(k.value, str):
            top.add(k.value)
    return top, dbg


def handler_keys(func_name, nested=()):
    """``json_response({…})`` 的键 + ``nested`` 里那些函数 return 的键。

    ★ 只认**直接**传给 ``json_response`` 的 dict：处理器里还有别的字面量
      （``web.Response(headers={…})``、响应头的 Content-Type 等），全收下去就会把
      响应头当成 API 键，登记表被迫写一堆没意义的行。
    """
    fn = FUNCS.get(func_name)
    if fn is None:
        return None, None
    top, dbg = set(), set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) \
                and getattr(node.func, "attr", "") == "json_response" \
                and node.args and isinstance(node.args[0], ast.Dict):
            t, d = split_debug(node.args[0])
            top |= t
            dbg |= d
    for name in nested:
        sub = FUNCS.get(name)
        if sub is None:
            FAIL.append("%s 的解包来源 %s 在 AST 里找不到（改名了？）"
                        % (func_name, name))
            continue
        for node in ast.walk(sub):
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict):
                t, d = split_debug(node.value)
                top |= t
                dbg |= d
    return top, dbg


INLINE = (
    ("h3_status", "/h3/status", ("_match",)),
    ("h3_preflight", "/h3/preflight", ()),
    ("h3_pack_export", "/h3/pack_export", ()),
    # ``{"ok": True, **import_pack(...)}`` —— 那 8 个键住在 pack.py，而且
    # import_pack 自己也只是 ``return _assemble_pack(staging)``，所以链要写两层
    ("h3_pack_import", "/h3/pack_import", ("import_pack", "_assemble_pack")),
)
for fname, path, nested in INLINE:
    produced, dbg_produced = handler_keys(fname, nested)
    check(produced is not None, "routes.py 里找不到 %s —— 闸门要改名了" % fname)
    if produced is None:
        continue
    check(bool(produced), "%s：AST 抠不出任何响应键（json_response 的写法变了？）" % fname)
    dec_top = declared(path, "top")
    undecl = sorted(produced - dec_top)
    check(not undecl,
          "%s：%s 下发了登记表里没有的键 %s" % (fname, path, undecl))
    miss = sorted(set(api.SPEC[path]["required"].get("top", ())) - produced)
    check(not miss, "%s：登记表要求必须出现的键没下发 %s" % (path, miss))
    if "debug" in api.SPEC[path]["levels"]:
        check(set(dbg_produced) == set(api.debug_keys(path)),
              "%s：debug 层与登记表不符（发的是 %s，登记的是 %s）"
              % (fname, sorted(dbg_produced), sorted(api.debug_keys(path))))
    else:
        check(not dbg_produced,
              "%s：冒出了 debug 子树 %s，但登记表没这一层" % (fname, sorted(dbg_produced)))
    ui_gate(path, "top", produced, fname)

# ★ 路由清单必须**全**在表里：加一条端点却不说它是给谁用的，等于又开一个死角
live_routes = set(re.findall(r'@routes\.(?:get|post)\("([^"]+)"\)', ROUTES_SRC))
covered = set(api.SPEC) | set(api.NON_PANEL_ROUTES)
check(live_routes <= covered,
      "routes.py 注册了没登记的路由：%s —— SPEC（面板契约）或 NON_PANEL_ROUTES"
      "（curl / 节点通道）里必须选一个" % sorted(live_routes - covered))
check(covered <= live_routes,
      "登记表里的路由在 routes.py 已不存在：%s" % sorted(covered - live_routes))
for path in api.SPEC:
    check(api.SPEC[path]["levels"].get("top"), "%s 没有 top 层声明" % path)
    for level, keys in api.SPEC[path]["levels"].items():
        for key, (kind, why) in keys.items():
            check(kind in (api.UI, api.DEBUG, api.INERT),
                  "%s/%s.%s 的种类 %r 不是 ui/debug/inert" % (path, level, key, kind))
            check(len(str(why).strip()) >= 4,
                  "%s/%s.%s 的理由太短等于没写：%r" % (path, level, key, why))

# ===========================================================================
# 4) issues 的形状与机器码（面板判红只看 fatal，不再认中文子串）
# ===========================================================================
FIELD_SET = set(api.ISSUES["fields"])
CODES = set(api.ISSUES["fatal_codes"])


def fatal_codes_of(res):
    return {i.get("code") for i in (res.get("issues") or []) if i.get("fatal")}


def shape_gate(res, tag):
    for i, item in enumerate(res.get("issues") or []):
        check(isinstance(item, dict),
              "%s: issues[%d] 应是对象，实得 %r" % (tag, i, type(item).__name__))
        check(set(item) == FIELD_SET,
              "%s: issues[%d] 的键应是 %s，实得 %s"
              % (tag, i, sorted(FIELD_SET), sorted(item)))
        check(str(item.get("text") or "").strip() != "",
              "%s: issues[%d] 没有给人看的正文" % (tag, i))
        code, fatal = item.get("code"), item.get("fatal")
        check(isinstance(fatal, bool),
              "%s: issues[%d].fatal 必须是真 bool（面板用 === true 判，字符串 'false' 会变红）"
              % (tag, i))
        check(isinstance(code, str),
              "%s: issues[%d].code 必须是字符串" % (tag, i))
        # ★ 只有**单向**蕴含：致命项必须有在册的码；非致命项可以带告警码
        #   （header_duration_gap 那类），也可以留空 —— 反向"有码就是致命"是错的。
        if fatal:
            check(code in CODES,
                  "%s: fatal=True 但码 %r 不在 FATAL_CODES 里 —— 面板只认在册的码，"
                  "这条要么补进 prompt_pack.FATAL_CODES，要么不该判红" % (tag, code))


shape_gate(PREVIEW, "夹具 PACK")
check(fatal_codes_of(PREVIEW) == set(), "正常 PACK 不该有致命项")

# 每段正文都用同一个 detailed_description 文本，好让"删掉它"与"把它清空"两种坏稿
# 子能用字符串替换写清楚。
_DD = ("detailed_description:\nA medium shot, camera pushes in slowly, no new "
       "spoken word in the last 1.6 seconds.\n")
# ★ ``no_pack_content`` 的触发条件不是"输入为空"：空串走的是 ``split_sections`` 的
#   兜底分支（[(None, "")]），报的是 no_segments。它只在**语言分块存在但每块正文
#   都空**时出现（``split_sections`` 会把这些空块全丢掉 → ``_pick_section`` 返回
#   None）—— 现实里的形状就是工作流 JSON 里那份被清空的 ``[1] 中文版``。
#   写成 "" 会让这条闸门悄悄测到别的码上，所以注释留在这里。
EMPTY_BLOCK_PACK = (
    "===== SHOT PROMPT PACK =====\n"
    "Project : contract_project\nMode : narrative\nTotal duration : 8s\n"
    "Segments : 1\nAspect : 16:9\nMusic : N/A\n\n"
    "ENGLISH VERSION\n\n"
    "########## S01 / 8s / EN ##########\n\n"
    "END OF PACK\n"
)
CASES = (
    ("no_pack_content", "[1] 中文版\n",
     "语言分块在、正文空 → 一版都读不到"),
    ("no_segments", "===== SHOT PROMPT PACK =====\nProject : x\nMode : narrative\n",
     "有头部但没有 ########## 段标题"),
    ("missing_field", PACK.replace(_DD, ""),
     "缺 detailed_description 字段（六字段少一整条）"),
    ("empty_segment_body", EMPTY_BLOCK_PACK,
     "整段正文为空：段标题在、六个字段一个都没有"),
)
for code, text, why in CASES:
    res = routes._pack_preview(text, "contract_case_" + code)
    got = fatal_codes_of(res)
    check(code in got, "%s（%s）：应触发致命码 %s，实得 %s"
          % (why, code, code, sorted(got)))
    shape_gate(res, code)
    check(isinstance(res.get("issues"), list), "%s: issues 必须是列表" % code)

# ★ FATAL_CODES 与 CASES 必须一一对应：在册却没有夹具的码 = 没人能触发（大概是
#   生产点被删了），有夹具却没在册的码 = 面板判红时会当成"不认识"。
check(CODES == {c for c, _, _ in CASES},
      "FATAL_CODES %s 与用例集 %s 不一致"
      % (sorted(CODES), sorted(c for c, _, _ in CASES)))

# ★ 中文子串**不许**再是判据：面板里那条正则已经退役（第 5 步的核心一条）
check("H3_FATAL_ISSUE_RE" not in CODE,
      "面板又出现了 H3_FATAL_ISSUE_RE —— 判红必须看 issues[].fatal")
check(js_read_on_response("issues", SEG_RECEIVERS) or js_reads("fatal"),
      "面板没有读 fatal 字段 —— 那它一定还在用文案猜严重级别")
for frag in ("正文为空", "缺少 detailed_description"):
    check(('"%s"' % frag) not in CODE or "fatal" in CODE,
          "面板把中文文案 %r 当判据了" % frag)

# ===========================================================================
# 5) 退役键不许复活：后端不发（G1 已管），面板也不许读
# ===========================================================================
RETIRED = {
    "replay_in": "gen_seconds 由它在后端算完再下发，面板自己加过一遍（错位）",
    "tail_clean": "同上：手算尾窗与后端两套口径",
    "dialogue_free_tail": "时间线不读",
    "planned_seconds": "面板用控件值，不是存档值",
    "speakers": "面板按当前 PACK 现算 segBrief",
    "dialogues": "同上",
    "words": "同上",
    "subjects": "同上",
    "seconds": "/h3/session 的按段 ffprobe（轮询端点上 fork 进程）",
    "fields": "preview 段从来没有这个键（步骤 4 的静默 undefined）",
}
for key, why in RETIRED.items():
    hits = (js_read_on_response(key) or js_read_on_response(key, SEG_RECEIVERS))
    check(hits is None,
          "面板又在读已退役的 %s（%s）—— 实得 %r" % (key, why, hits and hits.group(0)))
for path in ("/h3/pack_preview", "/h3/session"):
    for level in api.SPEC[path]["levels"]:
        produced = {"top": PREVIEW.keys(), "segments[]": seg0.keys(),
                    "header": (PREVIEW.get("header") or {}).keys(),
                    "debug": (PREVIEW.get("debug") or {}).keys()} if path == \
            "/h3/pack_preview" else \
            {"top": ST.keys(), "segments[]": (ST.get("segments") or [{}])[0].keys(),
             "debug": (ST.get("debug") or {}).keys()}
        check(not (set(produced.get(level, set())) & set(RETIRED)),
              "%s/%s 里又出现了退役键 %s" % (path, level,
                                            sorted(set(produced.get(level, set()))
                                                  & set(RETIRED))))

# ★ ``.debug`` 一次都不许出现（G3 的正面断言）
for pat, label in ((r"\.debug\b", "属性取用"),
                   (r"\[\s*[\"']debug[\"']\s*\]", "下标取用"),
                   (r"\{\s*debug\b", "解构")):
    m = re.search(pat, CODE)
    check(m is None, "面板出现了 .debug 的%s写法（%s）—— debug 子树是给人看的，"
                     "一旦被读就变成契约，删它就得改前端" % (label, m and m.group(0)))
from _frontend_source import read_frontend_js
check(re.search(r"\.debug\b", read_frontend_js(ROOT))
      is None, "原始源码里出现了 .debug（连注释都别写，免得下一个人照着用）")

# 非面板端点必须留在表里（第 4 步差点把 curl 通道当死路由删了）
for route in ("/h3/loras", "/h3/input_images", "/h3/dump_refs", "/h3/cleanup",
              "/h3/pack_rebuild", "/h3/pack_apply_block"):
    check(route in api.NON_PANEL_ROUTES, "%s 没在 NON_PANEL_ROUTES 里登记" % route)
    check(os.sep.join(("%s" % route,)) in open(ROUTES_PATH, encoding="utf-8").read()
          or route.strip("/") in open(ROUTES_PATH, encoding="utf-8").read(),
          "NON_PANEL_ROUTES 登记了 %s，但 routes.py 里没有这条路由" % route)

# ===========================================================================
if FAIL:
    print("FAIL (%d)" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("面板 API 契约: 全部通过")
