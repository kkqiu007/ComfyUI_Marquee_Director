# -*- coding: utf-8 -*-
"""2026-12-04 防字幕兜底「静默失效」回归。

实测背景：09:20 落盘的 seg_02 第 60 帧烧进了中文字幕「汝与曹贼何异」（剧本硬规则
是 NO text of any kind may appear on screen），而日志里只有一行 INFO
「rapidocr 不可用，跳过扫描」。根因不是检测器写错了，而是**空命中被当成干净**：
``scan()`` 在 OCR 不可用时返回 ``[]``，与「扫过且干净」在返回值上完全一样。

这里钉住四件事：
1. ``available()`` 必须如实反映 OCR 能不能跑（不可用 -> False，可用 -> True）；
2. 不可用时必须**出声**（走 ``warn``，不是 ``log``）；
3. 调用方（nodes.py / session.py）必须把「没扫过」写进 manifest
   （``subtitle_qc=skipped``），并且 OCR 装好之后不复用这种段；
4. **第三态**（2026-12-04 装完 OCR 实测发现的洞）：老记录里连 ``subtitle_qc``
   字段都没有 —— 那批段是 OCR 缺失期间渲的，从没写过判决。只认 skipped 标记
   等于把这批段（含实测烧字的 seg_02）直接放行拼成片。现在缓存命中时必须补扫，
   干净才标 ``clean``，扫出烧字就拒绝复用。

subtitle_qc 顶层只依赖 ``.core.*``（纯标准库），所以这里用桩包加载，不碰 comfy 环境。
"""
import importlib.machinery
import importlib.util
import os
import sys
import types

# 2026-12-24：桩 subtitle_qc 时，「烧的就是这句台词」的分诊判据必须挂**真**函数
# （纯字符串比对，不碰 OCR、不碰渲染）——桩掉它，本套件就再也看不到 nodes.py 里
# 那条 dialogue_copy 分支。__init__.py 是 PEP 562 惰性的，import 这个纯标准库子
# 模块不会把 torch 拉起来（与 test_director_flow_v21 同一条纪律）。
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)
from marquee_director import subtitle_qc as _md_qc  # noqa: E402

PKG = os.path.join(_PKG_ROOT, "marquee_director")

FAIL = []
WARNED = []


def _load():
    """按文件加载 subtitle_qc，``core.grid`` / ``core.log`` 用桩（只要 FPS / warn / log）。"""
    for name in list(sys.modules):
        if name == "mdstub" or name.startswith("mdstub."):
            del sys.modules[name]
    pkg = types.ModuleType("mdstub")
    pkg.__path__ = [PKG]
    sys.modules["mdstub"] = pkg
    # 桩打在 core.log / core.grid 这一层：subtitle_qc 顶层只依赖这两个纯标准库模块，
    # 打 wider 的门面桩会把 comfy / torch 的转发关系一起牵进来。
    core = types.ModuleType("mdstub.core")
    core.__path__ = []
    sys.modules["mdstub.core"] = core
    grid = types.ModuleType("mdstub.core.grid")
    grid.FPS = 24
    sys.modules["mdstub.core.grid"] = grid
    clog = types.ModuleType("mdstub.core.log")
    clog.warn = lambda fmt, *a, **k: WARNED.append(fmt % a if a else fmt)
    clog.log = lambda fmt, *a, **k: None
    sys.modules["mdstub.core.log"] = clog
    core.grid = grid
    core.log = clog
    name = "mdstub.subtitle_qc"
    ld = importlib.machinery.SourceFileLoader(name, os.path.join(PKG, "subtitle_qc.py"))
    spec = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


# --- 1) OCR 不可用：available() 必须是 False，而且必须出声 -------------------
class _BlockRapidOCR:
    """让 ``import rapidocr_onnxruntime`` 一定失败。

    不能靠"这台机器上恰好没装"来测 —— 用户装上 OCR 之后这条断言就会假失败。
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rapidocr_onnxruntime":
            raise ModuleNotFoundError("blocked by test_v28_subtitle_skip")
        return None


sys.modules.pop("rapidocr_onnxruntime", None)
_blocker = _BlockRapidOCR()
sys.meta_path.insert(0, _blocker)
try:
    mod = _load()
    WARNED.clear()
    if mod.available() is not False:
        FAIL.append("OCR 缺失时 available() 应为 False")
    if not WARNED:
        FAIL.append("OCR 缺失时没有任何 warn —— 兜底失效又变回静默")
    elif not any("失效" in w for w in WARNED):
        FAIL.append("warn 文案没说明「兜底已失效」: %s" % WARNED[:1])
    # ★ 2026-12-05（第 7 轮）：三态返回值。文件不存在 = **没扫成** → None，
    #   不再是"空命中"。空列表从此只表示"真扫过且干净"这一件事。
    if mod.scan(os.path.join(PKG, "_no_such_segment.mp4")) is not None:
        FAIL.append("scan() 对不存在的文件应返回 None（没扫成 ≠ 干净）")
    if mod.available() is not False:
        FAIL.append("scan() 之后 available() 应仍为 False（状态不能被 scan 改写）")
finally:
    sys.meta_path.remove(_blocker)

# --- 2) OCR 可用：available() 必须是 True，且不再报「不可用」 ---------------
class _StubOCR:
    def __call__(self, img):
        return None, None


sys.modules["rapidocr_onnxruntime"] = types.SimpleNamespace(RapidOCR=_StubOCR)
mod = _load()
WARNED.clear()
if mod.available() is not True:
    FAIL.append("OCR 可用时 available() 应为 True")
if any("不可用" in w or "失效" in w for w in WARNED):
    FAIL.append("OCR 可用时仍在报不可用: %s" % WARNED[:1])
del sys.modules["rapidocr_onnxruntime"]

# --- 3) 调用方契约：没扫过必须写进 manifest，装好 OCR 后不许静默复用 --------
nodes_src = open(os.path.join(PKG, "nodes.py"), encoding="utf-8").read()
session_src = open(os.path.join(PKG, "session.py"), encoding="utf-8").read()

if '"subtitle_qc": "skipped"' not in nodes_src:
    FAIL.append("nodes.py 没把「没扫过」写进 manifest 记录")
if '_qc_hits is not None else "skipped"' not in session_src:
    # ★ 第 7 轮改的判据：以前问的是 `_sqc.available()`（库里装没装），可 OCR 装着
    #   而**这个文件解不开**时同样什么都没扫到，采纳记录却标 clean。判据要看
    #   scan() 的返回值三态，available() 只是它的一个子集。
    FAIL.append("session.py 采纳无记录磁盘段时没按 scan() 三态判「扫成没有」")
if '"subtitle_qc": _qc_verdict' not in session_src:
    FAIL.append("session.py 采纳记录没写字幕质检判决")
if "_force_rerender" not in nodes_src:
    FAIL.append("nodes.py 没有 skipped/exhausted 的强制重渲开关")
if '(_qc_flag == "skipped" and _qc_ready)' not in nodes_src:
    FAIL.append("skipped 段在 OCR 可用时没有被强制重渲")
if "subtitle_qc.available()" not in nodes_src:
    FAIL.append("nodes.py 没问 available()，仍然分不清没扫与干净")
if "subtitle_qc.max_attempts() > 0" not in nodes_src:
    FAIL.append("用户显式关掉质检（MARQUEE_SUBTITLE_QC=0）时不应被当成失效")

# --- 4) 2026-12-04 10:16 实测崩溃：函数体里给模块级名字赋值 -------------------
# 现象：`UnboundLocalError: cannot access local variable '_QC_SKIP_WARNED'`。
# 函数体里只要出现 `_QC_SKIP_WARNED = True`，**整个函数**就把它当局部变量，
# 先读的那一句直接崩；而 `_qc_skipped` 为假时 `and` 短路又把它藏起来 —— 离线测试的
# 桩把 max_attempts 打成 0，于是 38 个文件全绿，一上真机（OCR 确实缺失）就炸。
# 这里做**结构**检查：任何函数给模块级名字重新绑定，都必须先 `global`。
def _target_names(node):
    import ast as _ast
    if isinstance(node, _ast.Name):
        return {node.id}
    if isinstance(node, (_ast.Tuple, _ast.List)):
        out = set()
        for element in node.elts:
            out |= _target_names(element)
        return out
    return set()        # Subscript / Attribute：不重新绑定名字，不算


def _assigned_names(func):
    import ast as _ast
    out = set()
    for node in _ast.walk(func):
        if isinstance(node, _ast.Assign):
            for target in node.targets:
                out |= _target_names(target)
        elif isinstance(node, (_ast.AugAssign, _ast.AnnAssign)):
            out |= _target_names(node.target)
        elif isinstance(node, (_ast.For, _ast.AsyncFor)):
            out |= _target_names(node.target)
        elif isinstance(node, _ast.withitem) and node.optional_vars is not None:
            out |= _target_names(node.optional_vars)
        elif isinstance(node, _ast.ExceptHandler) and node.name:
            out.add(node.name)
    return out


def _module_level_names(tree):
    import ast as _ast
    out = set()
    for node in tree.body:
        if isinstance(node, (_ast.Assign, _ast.AnnAssign, _ast.AugAssign)):
            targets = node.targets if isinstance(node, _ast.Assign) else [node.target]
            for target in targets:
                out |= _target_names(target)
    return out


import ast  # noqa: E402  （上面的辅助函数按需 import，这里统一给扫描用）

for _name in ("nodes.py", "session.py", "engine.py", "subtitle_qc.py"):
    _tree = ast.parse(open(os.path.join(PKG, _name), encoding="utf-8").read())
    _module_names = _module_level_names(_tree)
    for _func in [n for n in ast.walk(_tree)
                  if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        _declared = set()
        for _node in ast.walk(_func):
            if isinstance(_node, ast.Global):
                _declared.update(_node.names)
        _bad = (_assigned_names(_func) & _module_names) - _declared
        if _bad:
            FAIL.append("%s 的 %s() 给模块级名字赋值却没有 global：%s"
                        "（读的那一句会 UnboundLocalError）"
                        % (_name, _func.name, sorted(_bad)))

# --- 5) 真跑一遍「OCR 不可用」的分支（结构检查之外的运行时保证） -------------
# 上面第 4 条只保证"不会写出这种代码"；这一条保证**这条路真的能走通**：装上 OCR
# 之前，用户每一次渲染都会走 `_qc_skipped=True`，而 10:16 那次就是崩在这里。
# 复用 test_director_flow_v21 的离线桩（不碰 comfy / torch）。
try:
    import tempfile
    from unittest.mock import Mock as _Mock
    _TESTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "tests")
    if _TESTS not in sys.path:
        sys.path.insert(0, _TESTS)
    _flow = importlib.import_module("test_director_flow_v21")
    with tempfile.TemporaryDirectory() as _root:
        _sess = _flow._Session(_root, [_flow._record(i) for i in range(5)])
        _ns = _flow._node_namespace(_sess)
        _ns["subtitle_qc"] = types.SimpleNamespace(
            max_attempts=lambda: 3, available=lambda: False,
            scan=_Mock(return_value=[]), retry_variant=lambda n: "",
            dialogue_copy=_md_qc.dialogue_copy)
        # 模块级常量：_load_defs 只抽函数/类，不会带出来，这里按真值补上。
        _ns["_QC_SKIP_STATE"] = {"warned": False}
        _logs = []
        _ns["log"] = lambda fmt, *a, **k: _logs.append(fmt % a if a else fmt)
        _chain = {"sess_obj": _sess, "index": 4, "key": "previous-key",
                  "anchor": None,
                  "segments": [_flow._record(i) for i in range(5)]}
        _out = _ns["H3RenderSegmentNode"].execute(
            _flow._settings(), False, "prompt", 8.0, 1.625, 0, 0,
            chain_state=_chain)
        _rec = _out[1]["segments"][5]
        if _rec.get("subtitle_qc") != "skipped":
            FAIL.append("OCR 不可用时 manifest 没记 subtitle_qc=skipped：%r"
                        % _rec.get("subtitle_qc"))
        if not any("防字幕质检不可用" in line for line in _logs):
            FAIL.append("OCR 不可用时没有出告警行")
        # 整条链只出一次：第二段不该再刷一遍
        _before = len([l for l in _logs if "防字幕质检不可用" in l])
        _chain2 = dict(_chain, index=5, segments=_chain["segments"] + [_rec])
        _ns["H3RenderSegmentNode"].execute(
            _flow._settings(), False, "prompt", 8.0, 1.625, 0, 0,
            chain_state=_chain2)
        _after = len([l for l in _logs if "防字幕质检不可用" in l])
        if _after != _before:
            FAIL.append("告警每段都刷了一遍（%d → %d），会盖掉真正的日志"
                        % (_before, _after))
except Exception as _exc:                                  # pragma: no cover
    FAIL.append("运行时分支自测没跑起来：%s: %s" % (type(_exc).__name__, _exc))

# --- 6) 第三态契约：记录里**没有判决**不等于干净 ----------------------------
# 2026-12-04 装完 rapidocr 实测：盘上会话的 manifest 五条记录 subtitle_qc/qc 全为
# None（OCR 缺失期间渲的），而 seg_02 第 60 帧就烧着「汝与曹贼何异」。
# 只处理 skipped 标记的话，这批段会在 resume 时被原样拼进成片。
# 2026-12-24 加了第四态 ``copy``（烧的就是本段台词，止损交付）之后，门从
# ``!= "clean"`` 变成 ``not in ("clean", "copy")`` —— 契约没变，**只有真扫过且干净
# （或人工认过的止损段）才许静默复用**。两种写法都认，别让它退回"缺字段也算干净"。
if ('_qc_flag != "clean"' not in nodes_src
        and '_qc_flag not in ("clean", "copy")' not in nodes_src):
    FAIL.append("nodes.py 没区分「记录没有判决」与「扫过且干净」")
if 'subtitle_qc.scan(sess.segment_path(index))' not in nodes_src:
    FAIL.append("缓存命中的老记录没有补扫 —— 没判决的段会被静默复用")
if '_qc_stamp = "clean"' not in nodes_src:
    FAIL.append("干净判决没有落成显式字段，下一轮仍然只能靠猜")
# ★ 2026-12-05（第 7 轮）：clean 必须只在**真扫过**时写。渲染循环里那句以前无条件
#   标 clean，而 scan() 解码失败时也是空命中 —— "扫不动"就这样被记成"验过了"。
if '_qc_stamp = "clean" if _qc_ran else "skipped"' not in nodes_src:
    FAIL.append("质检循环把「没扫成」也标成 clean")
if '_qc_ran = _hits is not None' not in nodes_src:
    FAIL.append("渲染循环没记录这一遍到底扫成没有")
if '**({"subtitle_qc": _qc_stamp} if _qc_stamp else {})' not in nodes_src:
    FAIL.append("判决没写进 manifest 记录")

# --- 7) 真跑缓存补扫的三条分支 -------------------------------------------
# 与第 5 组同一套桩，但这次 OCR **可用**、缓存**命中**，且记录没有判决字段：
#   clean  -> 复用 + 补标 clean，不烧显卡
#   burned -> 拒绝复用、强制重渲
#   已有判决 -> 一次都不扫（别把 16-33s 的补扫变成每次续渲的固定成本）
try:
    import tempfile as _tf
    from unittest.mock import Mock as _Mock
    _TESTS2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "tests")
    if _TESTS2 not in sys.path:
        sys.path.insert(0, _TESTS2)
    _flow = importlib.import_module("test_director_flow_v21")
    for _mode in ("clean", "burned", "judged"):
        _scan = _Mock(return_value=[] if _mode != "burned"
                      else [{"t": 2.5, "text": "汝与曹贼何异", "conf": 0.85}])
        with _tf.TemporaryDirectory() as _root:
            _sess = _flow._Session(_root, [_flow._record(0, 0)])
            if _mode == "judged":
                _sess.records[0]["subtitle_qc"] = "clean"
            _sess.cached = _Mock(return_value=True)
            _ns = _flow._node_namespace(_sess)
            _ns["video_io"].load_clip = _Mock(return_value=(object(), None))
            _ns["subtitle_qc"] = types.SimpleNamespace(
                max_attempts=lambda: 3, available=lambda: True, scan=_scan,
                retry_variant=lambda n: "",
                dialogue_copy=_md_qc.dialogue_copy)
            _ns["_QC_SKIP_STATE"] = {"warned": False}
            _logs = []
            _ns["log"] = lambda fmt, *a, **k: _logs.append(fmt % a if a else fmt)
            _seg = _ns["_segment_from_widgets"]("p", 8.0, 0.0, 7)
            _out = _ns["H3RenderSegmentNode"].execute_prepared(
                _flow._settings(), True, _seg, 0,
                {"sess_obj": _sess, "index": -1, "key": None,
                 "anchor": None, "segments": []})
            _rec = _out[1]["segments"][0]
            _rendered = bool(_ns["render_segment"].call_count)
            if _mode == "clean":
                if _rendered:
                    FAIL.append("clean：补扫干净的段仍去重渲（白烧显卡）")
                if _rec.get("subtitle_qc") != "clean":
                    FAIL.append("clean：判决没写进记录：%r" % (_rec.get("subtitle_qc"),))
                if not any("补做字幕质检" in l for l in _logs):
                    FAIL.append("clean：没有补扫日志，用户看不出这段验过")
                if _scan.call_count != 1:
                    FAIL.append("clean：补扫跑了 %d 次，应为 1 次" % _scan.call_count)
            elif _mode == "burned":
                if not _rendered:
                    FAIL.append("burned：扫出烧字却没有重渲，烧字段照样进成片")
                if not any("拒绝复用" in l for l in _logs):
                    FAIL.append("burned：没有「拒绝复用」的出声")
            else:
                if _scan.call_count:
                    FAIL.append("judged：已有判决的段又扫了一遍（%d 次）"
                                "—— 补扫该是一次性的" % _scan.call_count)
                if _rendered:
                    FAIL.append("judged：标过 clean 的段被无端重渲")
except Exception as _exc2:                                 # pragma: no cover
    FAIL.append("缓存补扫自测没跑起来：%s: %s" % (type(_exc2).__name__, _exc2))

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
