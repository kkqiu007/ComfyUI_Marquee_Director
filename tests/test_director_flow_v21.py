# -*- coding: utf-8 -*-
"""v21 控制流离线回归：不依赖 ComfyUI / torch，只执行真实函数与 mock 边界。

跑法：python tests/test_director_flow_v21.py
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import types
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"

# nodes.py:1452「本段实测慢了几倍」用的判据常量住在 stepclock（v54 把那份字面 2.5 收
# 成了单一口径）。桩里必须挂**真模块**：抄一份 2.5 就等于让回归验的是一个没人维护的
# 数 —— 本包为"同一件事两份账"栽过四次（v27/v35/v47/v51）。marquee_director/__init__.py
# 是 PEP 562 惰性的，所以 import 这个纯 stdlib 子模块不会把 torch 拉起来。
import sys as _sys  # noqa: E402

if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))
from marquee_director import stepclock as _stepclock_mod  # noqa: E402
# 2026-12-24：nodes.py 新增三件模块级依赖（重渲前放掉像素要 gc、「本段实测」慢句
# 要 residency_line、止损旋钮要 env_int）。同一条纪律，桩里给**真**实现：mock 一行
# 内存读数等于让测试自问自答（v53 的 test_5 就是钉这个漏的）。
import gc as _gc_mod  # noqa: E402
from marquee_director import subtitle_qc as _subtitle_qc_mod  # noqa: E402
from marquee_director.core.env import env_int as _env_int  # noqa: E402
from marquee_director.h3.vram import residency_line as _residency_line  # noqa: E402


def _free_names(node):
    """``node`` 里被**读**到、却不是它自己绑定的名字。

    绑定集 = 参数、赋值/for/with/推导式的 Store 目标、except as、import as、
    内部 def/class 名、global/nonlocal 声明。剩下还引用的就是"模块级自由名"。
    """
    import builtins

    bound = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Load):
            bound.add(sub.id)
        elif isinstance(sub, ast.arg):
            bound.add(sub.arg)
        elif isinstance(sub, ast.ExceptHandler) and sub.name:
            bound.add(sub.name)
        elif isinstance(sub, (ast.Global, ast.Nonlocal)):
            bound.update(sub.names)
        elif isinstance(sub, ast.alias) and sub.asname:
            bound.add(sub.asname)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(sub.name)
    used = {sub.id for sub in ast.walk(node)
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)}
    return sorted(n for n in used - bound if not hasattr(builtins, n))


def _teacache_stub():
    """``teacache`` 模块的离线替身（本文件按设计不许 import torch）。

    第 31 轮起 ``engine._sampler_risk_note`` 会向 TeaCache 要「这条链最多能跳掉
    几步」，入口先调 ``_steps_of`` 把调度表换成真实 forward 次数。这里一律给「不
    启用」，NaN/重采那几条用例走的仍是它们自己的路；真实判决由
    tests/test_v45_teacache_budget.py 直接打真模块。

    ★ ``_steps_of`` 也得在桩里：**漏它时整条 render_segment 抛 AttributeError，
      三条 NaN 用例一起红**（第 31 轮实测，套件里只有重采那条露头）。它的口径不
      能随便填 —— 真实步数是 ``len(sigmas) - 1`` 而不是 ``len(sigmas)``。
    """
    return types.SimpleNamespace(
        _steps_of=lambda sigmas: (len(sigmas) - 1)
        if isinstance(sigmas, (list, tuple)) and sigmas else 0,
        reuse_bound=lambda steps, thresh: None,
        reuse_warning=lambda state: "",
        counts_note=lambda state: "")


def _check_free_names(path, body, defs, assigns, namespace):
    """★ 2026-12-05（第 7 轮）：抽取式测试的静默 NameError 守卫。

    ``_load_defs`` 只搬 ``def``，模块级常量与**没列进 names 的同文件函数**都不在命名
    空间里 —— 被测代码一旦引用它们就是 ``NameError``。而被测路径外面几乎都包着
    ``except Exception``（QC 复检、语音/字幕扫描这些"不该让渲染挂掉"的地方），于是
    线上真出过一次：``nodes.py`` 加了 ``_qc_picture_seconds``，harness 的名单里没它，
    语音质检每次都"异常 → skipped"，测试却只看见"扫了 0 次"，报的是"缓存段没补扫"
    这种**症状**。名字对不对不该靠运气，这里直接对齐。

    同文件的 ``def`` 由 :func:`_load_defs` 自己补闭包，所以这里只会因为**模块级赋值**
    （``FPS``、``MAX_GEN_SECONDS`` 那一类）而响 —— 那正是"给不给桩"必须由调用方决定
    的部分。
    """
    bad = {}
    for node in body:
        missing = [n for n in _free_names(node)
                   if n not in namespace and n not in defs and n in assigns]
        if missing:
            bad[node.name] = missing
    if bad:
        raise AssertionError(
            "%s 的抽取命名空间缺这些模块级常量（补桩）：%s"
            % (path.name, "; ".join("%s: %s" % kv for kv in sorted(bad.items()))))


def _closure(defs, names, namespace):
    """``names`` 加上它们**在本文件里**引用到的 def，传递闭包。

    已经有桩的名字不跟着走，也不许被真函数覆盖：测试特意 Mock 的东西必须还是 Mock，
    否则"把闭包补齐"会变成"把断言的靶子换成被测代码本身"。
    """
    out, queue = set(), list(names)
    while queue:
        name = queue.pop()
        if name in out or name in namespace or name not in defs:
            continue
        out.add(name)
        queue.extend(n for n in _free_names(defs[name]) if n in defs)
    return out


def _load_defs(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    defs = {node.name: node for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assigns = {t.id for node in tree.body if isinstance(node, ast.Assign)
               for t in node.targets if isinstance(t, ast.Name)}
    missing = set(names) - set(defs)
    if missing:
        raise AssertionError("missing definitions in %s: %s" % (path, missing))
    wanted = _closure(defs, names, namespace)
    body = [defs[name] for name in sorted(wanted)]
    # ★ 模块级**字面量**常量（`REF_VIEW_INK = 0.92`、`OUT_CODEC_ENCODERS = {...}`）直接
    #   搬进命名空间：它们是可求值的纯数据，抄成桩只会让测试与源文件各说各话，而漏了
    #   就是静默 NameError。需要判断的（函数调用得来的常量、该 Mock 的依赖）仍然由调用
    #   方给桩 —— 那种仍然会被 _check_free_names 拦下。
    used = set()
    for node in body:
        used.update(_free_names(node))
    literals = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id in namespace \
                or target.id not in used:
            continue
        try:
            ast.literal_eval(node.value)
        except (ValueError, SyntaxError, TypeError):
            continue
        literals.append(node)
    module = ast.Module(body=literals + body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    _check_free_names(path, body, defs, assigns, namespace)
    return namespace


_CORE_MODULES = {}


def _const_expr(node, path, name, env):
    """极小的字面量求值器：常量、列表/元组、以及**指向同文件其它常量**的名字。

    刻意不碰 ``eval``：读的是磁盘上的源码 AST，能算的只有这几类节点，越界就报错。
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        items = [_const_expr(item, path, name, env) for item in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else items
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_const_expr(node.operand, path, name, env)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        return _module_literal(path, node.id, env)      # 兄弟常量，同一份源码里读
    raise AssertionError("%s 里 %s 的赋值不是字面量（%s），桩要显式给值"
                         % (path.name, name, type(node).__name__))


def _module_literal(path, name, env=None):
    """读**本文件**里一个模块级常量的真值（``MIN_SEG_FRAMES = 4`` 那一类）。

    桩里抄一份数字 = 线上改了默认值，测试还在按老数字断言，而且是"通过"的那种错。
    ``REF_SIZE_OPTIONS = [REF_SIZE_MATCH, "512", ..., REF_SIZE_MAX]`` 这种混用兄弟常量
    的列表也能读（``env`` 给齐名字时优先用 env）。
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name
                        for t in node.targets)):
            return _const_expr(node.value, path, name, dict(env or {}))
    raise AssertionError("%s 里找不到模块级常量 %s" % (path.name, name))


def _core_module(name):
    """按文件加载 core 层的**真**模块，供桩当全局名用。

    ``_load_defs`` 只搬函数体，模块级 ``from .core import x`` 不会被带进命名空间，
    于是被抽出来的函数一引用它就是 NameError（``join_plan`` 撞过一次）。core 零重
    依赖（``test_layering.py`` 把关），这里给真模块而不是 mock——mock 单口径模块
    等于让测试自问自答。
    """
    if name not in _CORE_MODULES:
        path = SOURCE / "core" / ("%s.py" % name)
        spec = importlib.util.spec_from_file_location("offline_core_" + name, str(path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CORE_MODULES[name] = module
    return _CORE_MODULES[name]


class _NodeOutput(tuple):
    def __new__(cls, *values):
        return super().__new__(cls, values)


class _Frame:
    def clone(self):
        return self


class _Frames:
    def __init__(self, count=90):
        self.shape = (count,)

    def __getitem__(self, index):
        return _Frame()


class _Session:
    def __init__(self, root, records=None):
        self.name = "sess"
        self.dir = str(root)
        self.records = records
        self.saved = None
        self.resume_intact = True

    def segment_path(self, index):
        return os.path.join(self.dir, "seg_%02d.mp4" % (index + 1))

    def tail_path(self, index):
        return os.path.join(self.dir, "seg_%02d.tail.mp4" % (index + 1))

    def load(self):
        if self.records is None:
            return None
        return {"version": 1, "session": self.name, "segments": self.records}

    def reconcile(self, manifest):
        return manifest or self.load()

    def note_render(self):
        self.resume_intact = False

    def cached(self, *args, **kwargs):
        return False

    def save(self, records, extra=None):
        self.saved = (records, extra)

    def disk_segments(self):
        return len(self.records or [])

    def disk_segment_indices(self):
        return list(range(len(self.records or [])))


def _record(index, handoff=39):
    return {"index": index, "length": 90, "handoff": handoff,
            "seconds": 3.75, "seed": 42, "prompt": "p",
            "file": "seg_%02d.mp4" % (index + 1)}


def _planning_namespace():
    fps = 24
    ns = {
        "FPS": fps,
        "seconds_to_frames": lambda seconds: int(round(float(seconds) * 24)),
        "chain_length": lambda frames: int(frames),
        "guide_length_up": lambda frames: 39 if frames > 0 else 0,
        # _load_defs 只搬 def，模块级常量必须自己带：shot_plan 里的 15 秒上限
        # （F15 就是给它配音的）缺了会 NameError。
        "MAX_GEN_SECONDS": 15.0,
        # 第 12 轮（12-11）：拆刀判据用分镜侧的"一帧容差"★ 2026-12-12：那把刀删了
        # （``split_shot`` 整条退役），这个数现在由 ``director._oversize_guard`` 读 ——
        # 决定"缺不到一帧算网格零头、缺到一帧就是事故"。桩里**从桩自己的 FPS 推**而不是
        # 抄 0.041666：抄一份就等于让回归去验一个没人维护的数（本包为"同一件事两份账"
        # 栽过四次）。真实值由 storyboard 定义，这里只是让它可读。
        "CONTENT_SHORT_TOLERANCE": 1.0 / fps,
        # 第 8 轮：段长上限在**函数体里**读 MARQUEE_MAX_GEN_SECONDS（只允许往下压）。
        # env 读数写在函数体而不是模块常量，正是为了让这里能用假 os.environ 测三态：
        # 没设 / 设了合法 / 设了非法。第 12 轮（12-11）那处读数抽成了
        # ``storyboard.gen_limit()`` —— 尺子（shot_plan）与闸（_oversize_guard）共用
        # 一个数；2026-12-12 起闸只叫停不动刀，两个名字仍都得在抽取清单里。
        "os": os,
    }
    ns = _load_defs(SOURCE / "storyboard.py",
                    {"safe_handoff", "shot_windows", "shot_plan", "gen_limit"}, ns)
    ns["_shot_windows"] = ns["shot_windows"]
    ns["_shot_plan"] = ns["shot_plan"]
    return ns


def _node_namespace(sess):
    io = types.SimpleNamespace(
        ComfyNode=object, Schema=object, NodeOutput=_NodeOutput)
    progress = types.SimpleNamespace(ProgressBar=lambda *a, **k: Mock())
    # nodes._manifest_record 委托给 session._record_at（按段号取记录）。session 层零
    # torch 依赖，这里用**真**实现而不是 mock —— mock 它等于把"位置 ≠ 段号"这条
    # 正在测的规则糊掉。
    _record_at = _load_defs(SOURCE / "session.py", {"_record_at"}, {})["_record_at"]
    # 2026-12-24：nodes.py 复用段写盘时用 session._rec_index 判断"补齐记录在不在本段之后"。
    # 同一条纪律：给真函数，别抄一份。
    _rec_index = _load_defs(SOURCE / "session.py", {"_rec_index"}, {})["_rec_index"]
    session_mod = types.SimpleNamespace(
        MANIFEST_VERSION=1,
        RENDER_PIPELINE_ID=None,
        # 断点续渲的"只有种子不同就复用"（`session.RESUME_ADOPT_SEED`）在这里**关掉**：
        # 本套件的假 `segment_key` 恒返回 "base-key"、假 `sess.cached` 也不看种子，开着
        # 领种子会让桩子把本该 miss 的段判成命中，把这套件真正要测的"缓存画面复检"
        # 掩盖掉。那条行为由 tests/test_resume_seed_adopt.py 拿真的 segment_key/cached 钉。
        RESUME_ADOPT_SEED=0,
        Session=Mock(return_value=sess),
        segment_key=Mock(return_value="base-key"),
        signature_to_record=lambda value: value,
        # 2026-12-11：签名分「整段」与「尾窗」两份，取记录时要带字段名（"tail_signature"）。
        # 桩必须跟着真 session 的签名走，否则渲染分支一调用就 TypeError。
        signature_from_record=lambda value, field="signature": None,
        _record_at=_record_at,
        _rec_index=_rec_index,
        # 2026-12-09：Director 的「会话名不一致」检查改用这个统一推导口。
        # 桩件必须跟着真 session 模块的 API 走，否则一调用就 AttributeError。
        # 这里只做最小行为：显式名优先，缺省退回剧本名（不测目录剥前缀）。
        derive_session_name=lambda script, explicit="", fresh=False: str(
            explicit or script or ""),
    )
    video_io = types.SimpleNamespace(
        latent_path=lambda path: os.path.splitext(path)[0] + ".latent.safetensors",
        frame_count=Mock(return_value=39),
        last_frame=Mock(return_value="preview"),
        save_clip=Mock(), save_latent_tail=Mock(),
        load_clip=Mock(side_effect=AssertionError("unexpected disk anchor read")),
        _wav_path=lambda path: os.path.splitext(path)[0] + ".wav",
        _lufs_path=lambda path: os.path.splitext(path)[0] + ".lufs",
        # 段编码旋钮：_render_identity 读它们来判断"缓存里那段是不是这版编码参数烧的"。
        SEGMENT_CRF=10.0, H264_GOP=24, H264_BFRAMES=0,
        # 硬切要删的是 mp4 + 全部伴生（见 video_io.sidecar_paths）。
        sidecar_paths=lambda path: (
            os.path.splitext(path)[0] + ".latent.safetensors",
            os.path.splitext(path)[0] + ".wav",
            os.path.splitext(path)[0] + ".lufs",
            path + ".ffv1",
            os.path.splitext(path)[0] + ".sidecars.pending",
        ),
    )
    frames_cache = types.SimpleNamespace(
        enabled_for=lambda settings: False,
        frames_path=lambda path: path + ".ffv1",
    )
    # ``dialogue_copy`` 走真函数：它是纯字符串比对（不碰 OCR、不碰渲染），桩掉它
    # 就等于把 2026-12-24 新加的那条分诊判据排除在回归之外。
    subtitle_qc = types.SimpleNamespace(
        max_attempts=lambda: 0, scan=Mock(return_value=[]),
        dialogue_copy=_subtitle_qc_mod.dialogue_copy)
    # 语音内容质检（2026-12-04）：默认 mode 0 = 完全关闭，所以桩里除了 mode 之外
    # 都不会被真调用 —— 但名字必须存在，否则 nodes.py 里那几行会 NameError。
    dialogue_qc = types.SimpleNamespace(
        mode=lambda: 0, max_retries=lambda: 0, available=lambda: False,
        unavailable_reason=lambda: "stub",
        scan=Mock(return_value={"verdict": "skipped", "reason": "stub"}),
        summary=lambda report: "stub",
        # 2026-12-13：manifest 那行改走 ``dialogue_qc.reason``（按分句边界截断），
        # 同上 —— 名字没有就是 AttributeError，而不是"这条没测到"。
        reason=lambda report: "stub")
    wardrobe_mod = types.SimpleNamespace(
        process_prompt=Mock(side_effect=lambda prompt: (prompt, [])))
    # 第 8 轮的两件配套桩：假时钟让"本段实测多少秒"在测试里可控（每次调用前进
    # step 秒 ⇒ 一段正好 _wall = step），日志收集让"慢了几倍"这句话能被断言。
    _clock = {"t": 0.0, "step": 120.0}
    _logs = []

    def _monotonic():
        _clock["t"] += _clock["step"]
        return _clock["t"]

    def _ns_log(*args, **kwargs):
        _logs.append(" ".join(str(a) for a in args))

    ns = {
        "os": os, "io": io,
        "comfy": types.SimpleNamespace(utils=progress),
        "session_mod": session_mod, "video_io": video_io,
        "frames_cache": frames_cache, "subtitle_qc": subtitle_qc,
        "dialogue_qc": dialogue_qc,
        # 模块级容器（nodes.py 的告警只出一次）：_load_defs 只抽函数/类，不会带出来。
        "_QC_SKIP_STATE": {"warned": False},
        "_DIALOGUE_QC_STATE": {"warned": False},
        "wardrobe_mod": wardrobe_mod,
        # 2026-12-24 新增的三个名字（见文件头）：不给就是 NameError，
        # 而 v29 / v28 复用本桩，一处漏了就两个套件一起红。
        "gc": _gc_mod,
        "env_int": _env_int,
        "residency_line": _residency_line,
        # ★ v54：execute_prepared 的「慢了几倍」判据改成借 stepclock 的常量，桩就得给
        #   真模块 —— 不给就是 nodes.py:1452 一跑到那行 NameError（v28 复用本桩，
        #   所以当时两个套件一起红，而根因只有一处）。
        "stepclock_mod": _stepclock_mod,
        "FPS": 24,
        "seconds_to_frames": lambda seconds: int(round(float(seconds) * 24)),
        "chain_length": lambda frames: int(frames),
        "guide_length_up": lambda frames: 39 if frames > 0 else 0,
        "on_both_clocks": lambda frames: True,
        "nearest_chain_length": lambda frames: frames,
        "audio_clock_error_ms": lambda frames: 0.0,
        "audio_latent_frames": lambda frames: 0,
        "ordered_autogrow": lambda values: [] if not values else
            (sorted(values.items()) if isinstance(values, dict)
             else list(enumerate(values))),
        "log": _ns_log,
        "time": types.SimpleNamespace(monotonic=_monotonic),
        "_clock": _clock,
        "_logs": _logs,
        # 拼接口径的唯一出处：_summarize 播成片帧数要用**真**模块（core 零依赖）。
        "join_plan": _core_module("join_plan"),
        "VideoFromFile": lambda path: path,
        "render_segment": Mock(return_value=(_Frames(), "audio", object())),
        "take_tail": Mock(return_value=None),
        "latent_tail": Mock(return_value=None),
        "latent_signature": Mock(return_value=None),
        # 2026-12-11：drift 改成「尾窗对尾窗」，渲染分支先量 tail_signature 再校正。
        "tail_signature": Mock(return_value=None),
        "push_preview": lambda *a, **k: None,
        "free_between_segments": lambda *a, **k: None,
        "unload_due": Mock(return_value=False),
        "unload_every_int": lambda value: int(value or 0),
        # 报告点名用的解码路数旋钮（2026-12-02 FIX5）：真值来自 engine，测试给个占位。
        "DECODE_PASSES": 3,
        # 渲染代码身份（_render_identity）读的另外几项，同样是 engine / video_io 的
        # 模块级常量；桩里给当前默认值，断言只关心"记录里有没有这个字段、命中前有没有
        # 对账"，不关心具体数字。
        "DECODE_TILE_SIZES": (256, 384, 192),
        "DECODE_CONSENSUS_MIN_PIXELS": 300_000,
        # 交接曲线 / drift 施加方式（2026-12-11 起也进渲染身份）。`_load_defs` 只搬函数
        # 体，`from .engine import HANDOFF_PROFILE` 这种**跨模块**导入的常量不会跟着进来
        # —— 同文件的字面量才会，那是它已知够不到的地方。engine 太重（torch）不能整包
        # 加载，所以按 AST 从盘上读真值：桩里抄一份数字等于"线上改了默认值、测试还在
        # 按老数字断言"，正是那种会静默通过的错。
        "HANDOFF_PROFILE": _module_literal(SOURCE / "engine.py", "HANDOFF_PROFILE"),
        "REPLAY_EXIT_MASK": _module_literal(SOURCE / "engine.py", "REPLAY_EXIT_MASK"),
        "DRIFT_RAMP": _module_literal(SOURCE / "engine.py", "DRIFT_RAMP"),
        "decoder_color_noise": Mock(return_value=None),
        # 复检从 2026-12-05 起和渲染路径共用同一条否决线（含 env 覆盖），所以这里
        # 必须给真形状的三元组；缺了这个桩，_cached_frame_artifact 直接 NameError，
        # 被"复检失败"兜底吞掉 → 干净缓存也被强制重渲（正是这条测试要拦的反面）。
        "color_noise_limits": lambda warn=0.15, veto=0.45: (warn, veto, True),
        "describe": lambda *a, **k: "segment",
        # 第 7 轮：真渲染分支开跑前读一眼可用显存（h3.vram.vram_pressure_note）。
        # 桩成 None = 这一轮不吭声，控制流与改动前完全一致；读数与文案本身在
        # test_vram_cleanup 里单测，这里只保证**调用点接在段循环上**。
        "vram_pressure_note": Mock(return_value=None),
        "arrest_drift": Mock(),
        "picture_only": lambda value: value,
        # ★ 2026-12-13：**诚实桩**。以前这里是 ``lambda value: 0`` —— 段首回放窗现在
        #   正是从锚点长度算的（``nodes._head_replay_seconds``），桩返回 0 等于把
        #   "免检窗有没有接上"这件事悄悄断言成"永远没有"，那正是本文件要拦的那类
        #   假通过。engine.anchor_frames 还认 video_latent 形态，桩里不会出现，
        #   出现了就按 0 处理（宁可让断言响，也不要装作量过）。
        "anchor_frames": lambda anchor: (
            int(anchor["images"].shape[0])
            if isinstance(anchor, dict) and anchor.get("images") is not None else 0),
        "_anchor_from_disk": Mock(return_value={"images": _Frames(39), "audio": None}),
        # 节点注册用的声明性名字：与渲染控制流无关，但 _load_defs 的自由名检查要求
        # 它们**在场**（否则类体一执行就 NameError，而那条异常会被 except 兜成"没扫"）。
        # 值从真文件读，别在这里抄一份。
        "CATEGORY": _module_literal(SOURCE / "nodes.py", "CATEGORY"),
        "H3Settings": Mock(name="H3_SETTINGS"),
        "H3Chain": Mock(name="H3_CHAIN"),
        "shutil": shutil,
    }
    for _tip in ("PROMPT_TOOLTIP", "HANDOFF_TOOLTIP", "SEGMENT_MODEL_TOOLTIP",
                 "CHAIN_STATE_TOOLTIP"):
        ns[_tip] = _module_literal(SOURCE / "nodes.py", _tip)
    names = {
        "_lossless_frames", "_segment_cache_key", "_render_identity", "_clear_tail",
        "_cached_frame_artifact", "_reference_slots",
        # 段首免检窗的唯一出处（2026-12-13）：不抽它，两处调用点在桩环境里直接 NameError。
        "_head_replay_seconds", "_qc_picture_seconds",
        # _session_anchor 现在走 _manifest_record（按段号取记录，见 session._record_at），
        # 抽一个不抽另一个就是自由名守卫要拦的那种"静默 NameError"。
        "_manifest_record",
        "_session_anchor",
        "_segment_from_widgets", "_with_model", "_with_wardrobe_fixes",
        "_resolve_seed", "_summarize", "H3RenderSegmentNode",
        "H3RepairSegmentNode",
    }
    _load_defs(SOURCE / "storyboard.py", {"segment_frames"}, ns)
    return _load_defs(SOURCE / "nodes.py", names, ns)


def _settings():
    return {"seed": 42, "width": 864, "height": 480,
            "ref_image_size": "match", "handoff_mode": "latent",
            "drift_arrest": 0.0, "seg_cache_codec": "h264"}


class DirectorFlowV21Tests(unittest.TestCase):
    def test_start_warnings_include_canvas_and_reach_the_log(self):
        lines = []
        ns = {"log": lambda fmt, *args: lines.append(fmt % args)}
        _load_defs(SOURCE / "director.py", {"_emit_start_warnings"}, ns)
        warnings = ["⚠ Picture 4 没有输入"]
        info = {"canvas_note": "PACK 写 16:9 / 2K，实际是 9:16 / 480x864"}
        ns["_emit_start_warnings"](info, warnings)
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("Picture 4" in line for line in lines))
        self.assertTrue(any("16:9 / 2K" in line for line in lines))
        # 同一报告若被重复打印，不应重复追加画幅警告。
        ns["_emit_start_warnings"](info, warnings)
        self.assertEqual(len(warnings), 2)
        # 本进程执行计数：同一进程里递增（判崩溃归因要用它分清"首个 job"）。
        seq = [line for line in lines if "本进程第" in line]
        self.assertEqual(len(seq), 2, seq)
        self.assertIn("本进程第 1 次执行", seq[0])
        self.assertIn("本进程第 2 次执行", seq[1])

    def test_hard_cut_planning_zeroes_replay_and_tail(self):
        ns = _planning_namespace()
        shot = {"hard_cut": True, "replay_in": 1.625,
                "tail_out": 1.625, "handoff_seconds": 1.625}
        self.assertEqual(ns["_shot_windows"](shot, 1, 3, 1.625), (0.0, 0.0))
        replay, tail = ns["_shot_windows"](shot, 1, 3, 1.625)
        plan = ns["_shot_plan"](8.0, replay, tail, True)
        self.assertEqual(plan["replay_frames"], 0)
        self.assertEqual(plan["tail_frames"], 0)
        self.assertEqual(plan["gen_seconds"], 8.0)

    def test_max_gen_seconds_env_only_lowers_the_cap(self):
        """段长上限（第 8 轮）：**只许往下压**，默认与非法值一律回到 15.0。

        为什么这条值得测：现场实测同一条链 192 帧一段 7.2 分钟、345 帧一段 82 分钟
        —— 在权重装不进物理内存的机器上，段长不是时间的线性项，而是"要不要开始
        换页"的开关。把长段拆短是本轮最便宜的一刀，所以这个旋钮必须真的能用，
        而且必须**不可能**被写错的环境变量悄悄放宽（放宽 = 静默丢内容）。
        """
        ns = _planning_namespace()
        raw = os.environ.pop("MARQUEE_MAX_GEN_SECONDS", None)
        try:
            plan = ns["_shot_plan"](20.0, 1.625, 0.0, True)
            self.assertEqual(plan["gen_limit"], 15.0)
            self.assertEqual(plan["gen_seconds"], 15.0)
            os.environ["MARQUEE_MAX_GEN_SECONDS"] = "6.0"
            plan = ns["_shot_plan"](20.0, 1.625, 0.0, True)
            self.assertEqual(plan["gen_limit"], 6.0)
            self.assertEqual(plan["gen_seconds"], 6.0)
            self.assertTrue(plan["gen_capped"])
            self.assertGreater(plan["content_short_seconds"], 0.0)
            # ★ 第一段（replay=0）也得吃这个闸门。条件早先写成
            #   ``duration_is_new_content and replay``，压下来的上限只对**有回放**的段
            #   生效——现场证据：上限压到 10 秒后日志仍打 ``segment 1: 294 frames
            #   (12.25s)``，而第一段恰是最长最贵的那一段。
            first = ns["_shot_plan"](12.25, 0.0, 0.0, True)
            self.assertTrue(first["gen_capped"], "第一段绕过了段长上限")
            self.assertEqual(first["gen_seconds"], 6.0)
            self.assertLess(first["frames"], ns["seconds_to_frames"](12.25))
            self.assertGreater(first["content_short_seconds"], 0.0)
            for junk in ("0", "-3", "18", "abc", "  ", "nan"):
                os.environ["MARQUEE_MAX_GEN_SECONDS"] = junk
                self.assertEqual(
                    ns["_shot_plan"](20.0, 1.625, 0.0, True)["gen_limit"], 15.0,
                    "取值 %r 不该动上限" % junk)
        finally:
            os.environ.pop("MARQUEE_MAX_GEN_SECONDS", None)
            if raw is not None:
                os.environ["MARQUEE_MAX_GEN_SECONDS"] = raw

    def test_render_records_measured_wall_clock(self):
        """真渲的段：本段墙钟进 manifest、也进日志；第一段没有历史可比就不许瞎判。"""
        with tempfile.TemporaryDirectory() as root:
            sess = _Session(root, None)
            ns = _node_namespace(sess)
            ns["_clock"]["step"] = 450.0
            segment = ns["_segment_from_widgets"]("p", 8.0, 0.0, 7)
            ns["H3RenderSegmentNode"].execute_prepared(
                _settings(), True, segment, 0,
                {"sess_obj": sess, "index": -1, "key": None,
                 "anchor": None, "segments": []})
            record = sess.saved[0][0]
            self.assertEqual(record["wall"], 450.0)
            self.assertTrue(any("本段实测 7.5 分钟" in line and "5.00 秒/帧" in line
                                for line in ns["_logs"]), ns["_logs"])
            # 没有任何历史读数时不许编出"慢了几倍"：那是猜，不是测。
            self.assertFalse(any("贵" in line for line in ns["_logs"]))

    def test_render_warns_when_cost_per_frame_climbs(self):
        """每帧成本比本会话最快一段贵到一定倍数 → 日志点名"换页"，而不是让人猜算力。"""
        with tempfile.TemporaryDirectory() as root:
            prior = [dict(_record(0), wall=450.0)]
            sess = _Session(root, prior)
            ns = _node_namespace(sess)
            ns["_clock"]["step"] = 3600.0
            segment = ns["_segment_from_widgets"]("p", 8.0, 0.0, 7)
            ns["H3RenderSegmentNode"].execute_prepared(
                _settings(), True, segment, 1,
                {"sess_obj": sess, "index": 0, "key": "base-key",
                 "anchor": {"images": _Frames(39), "audio": None},
                 "segments": prior})
            record = sess.saved[0][1]
            self.assertEqual(record["wall"], 3600.0)
            self.assertTrue(any("贵 8.0 倍" in line for line in ns["_logs"]),
                            ns["_logs"])
            self.assertTrue(any("MARQUEE_MAX_GEN_SECONDS" in line
                                for line in ns["_logs"]))

    def test_reused_segment_keeps_its_old_wall_clock(self):
        """复用段这次没烧显卡：沿用上次实测值，既不写 0 也不现编一个新的。"""
        with tempfile.TemporaryDirectory() as root:
            sess = _Session(root, [dict(_record(0), wall=99.5)])
            sess.cached = Mock(return_value=True)
            ns = _node_namespace(sess)
            ns["video_io"].load_clip = Mock(return_value=(object(), None))
            segment = ns["_segment_from_widgets"]("p", 8.0, 0.0, 7)
            ns["H3RenderSegmentNode"].execute_prepared(
                _settings(), True, segment, 0,
                {"sess_obj": sess, "index": -1, "key": None,
                 "anchor": None, "segments": []})
            self.assertEqual(sess.saved[0][0]["wall"], 99.5)
            self.assertFalse(any("本段实测" in line for line in ns["_logs"]))

    def test_render_hard_cut_breaks_chain_and_marks_cache(self):
        with tempfile.TemporaryDirectory() as root:
            sess = _Session(root, [_record(i) for i in range(5)])
            ns = _node_namespace(sess)
            tail = sess.tail_path(5)
            latent = ns["video_io"].latent_path(tail)
            Path(tail).write_bytes(b"old")
            Path(latent).write_bytes(b"old")
            chain = {"sess_obj": sess, "index": 4, "key": "previous-key",
                     "anchor": {"stale": True},
                     "segments": [_record(i) for i in range(5)]}
            settings = dict(_settings(), hard_cut=True)
            output = ns["H3RenderSegmentNode"].execute(
                settings, False, "prompt", 8.0, 1.625, 0, 0,
                chain_state=chain)
            render_args, render_kwargs = ns["render_segment"].call_args
            self.assertIsNone(render_kwargs["start_anchor"])
            self.assertEqual(render_args[1]["handoff"], 0)
            self.assertEqual(ns["take_tail"].call_args.args[2], 0)
            self.assertEqual(ns["latent_tail"].call_args.args[1], 0)
            self.assertIsNone(ns["session_mod"].segment_key.call_args.args[3])
            self.assertTrue(output[1]["key"].startswith("hard_cut|"))
            self.assertIsNone(output[1]["anchor"])
            self.assertEqual(output[1]["segments"][5]["handoff"], 0)
            self.assertTrue(output[1]["segments"][5]["hard_cut"])
            self.assertFalse(os.path.exists(tail))
            self.assertFalse(os.path.exists(latent))

    def test_repair_tail_fallback_passes_frames_not_seconds(self):
        with tempfile.TemporaryDirectory() as root:
            records = [_record(0, 0), _record(1, 0)]
            sess = _Session(root, records)
            ns = _node_namespace(sess)
            Path(sess.tail_path(0)).write_bytes(b"old")
            ns["take_tail"].return_value = (_Frames(39), "tail-audio")
            ns["H3RepairSegmentNode"].execute(
                _settings(), "sess", 1, "prompt", 8.0, 0.0, 7, False)
            self.assertEqual(ns["take_tail"].call_args.args[2], 39)
            self.assertEqual(ns["latent_tail"].call_args.args[1], 39)
            self.assertEqual(records[0]["handoff"], 39)

    def test_repair_hard_cut_skips_anchor_and_clears_tail(self):
        with tempfile.TemporaryDirectory() as root:
            records = [_record(0, 39), _record(1, 39)]
            sess = _Session(root, records)
            ns = _node_namespace(sess)
            previous_tail = sess.tail_path(0)
            own_tail = sess.tail_path(1)
            own_latent = ns["video_io"].latent_path(own_tail)
            for path in (previous_tail, own_tail, own_latent):
                Path(path).write_bytes(b"old")
            ns["H3RepairSegmentNode"].execute(
                dict(_settings(), hard_cut=True), "sess", 2,
                "prompt", 8.0, 0.0, 7, False)
            ns["_anchor_from_disk"].assert_not_called()
            self.assertIsNone(ns["render_segment"].call_args.kwargs["start_anchor"])
            ns["take_tail"].assert_not_called()
            ns["latent_tail"].assert_not_called()
            self.assertEqual(records[1]["handoff"], 0)
            self.assertTrue(records[1]["hard_cut"])
            self.assertFalse(os.path.exists(own_tail))
            self.assertFalse(os.path.exists(own_latent))

    # ---------------------------------------------------------------- 段首免检窗
    # ★ 2026-12-13（现场取证 diag/probe_replay_head.py）：同一份 seg_06.mp4、同一份
    #   提示词，head_s=0 判「剧本外多说 8 音节 '真的是为了发婚吗'（转写第 1/19 音节处）」，
    #   head_s=1.625 时同一段落被 dialogue_qc:806-815 认成上一段尾巴的复播、不再计多说。
    #   修复路径当时传的是 ``records[index]["handoff"]`` —— 本段**交给下一段**的尾巴，
    #   最后一段压根没有尾巴可交，恒为 0，于是免检静默失效，换来的是一次 20 分钟重渲。
    def test_repair_head_window_is_the_opening_anchor_not_the_outgoing_tail(self):
        with tempfile.TemporaryDirectory() as root:
            # 第 2 段 = 最后一段：reconcile 给它的 handoff 是 0（没有下一段），
            # 而它开头确实复播了第 1 段的 39 帧尾巴。
            records = [_record(0, 39),
                       dict(_record(1, 0), recovered=True, key=None)]
            sess = _Session(root, records)
            Path(sess.tail_path(0)).write_bytes(b"tail")
            ns = _node_namespace(sess)
            ns["dialogue_qc"].mode = lambda: 1
            ns["dialogue_qc"].available = lambda: True
            ns["H3RepairSegmentNode"].execute(
                _settings(), "sess", 2, "prompt", 8.0, 1.625, 7, True)
            self.assertEqual(records[1]["handoff"], 0, "本段自己的尾巴仍是 0 —— 别拿它当窗")
            self.assertEqual(ns["dialogue_qc"].scan.call_args.kwargs["head_s"],
                             39 / 24.0)

    def test_repair_hard_cut_has_no_head_replay_to_exempt(self):
        with tempfile.TemporaryDirectory() as root:
            records = [_record(0, 39), dict(_record(1, 39), recovered=True, key=None)]
            sess = _Session(root, records)
            Path(sess.tail_path(0)).write_bytes(b"tail")
            ns = _node_namespace(sess)
            ns["dialogue_qc"].mode = lambda: 1
            ns["dialogue_qc"].available = lambda: True
            ns["H3RepairSegmentNode"].execute(
                dict(_settings(), hard_cut=True), "sess", 2,
                "prompt", 8.0, 1.625, 7, True)
            self.assertEqual(ns["dialogue_qc"].scan.call_args.kwargs["head_s"], 0.0)

    def test_first_segment_gets_no_phantom_head_exemption(self):
        """首段没有可复播的上一段尾巴 —— 免检窗必须是 0，不能是全局 handoff 秒数。

        以前两处调用点都传 ``handoff / FPS``，于是首段开头 1.625 s 里**真的**多出来的
        人声被白白免检 —— 误放行的方向与修复段那个误判正好相反，同一个根因。
        """
        with tempfile.TemporaryDirectory() as root:
            sess = _Session(root, [_record(0, 0)])
            ns = _node_namespace(sess)
            ns["dialogue_qc"].mode = lambda: 1
            ns["dialogue_qc"].available = lambda: True
            # 无 chain_state 的部件路径自己从 settings 造会话（nodes.py:926），
            # 桩里的 session_mod 是 Mock —— 不接回这个假会话，段路径就拿不到字符串。
            ns["session_mod"].Session.from_settings.return_value = sess
            ns["H3RenderSegmentNode"].execute(
                _settings(), False, "prompt", 8.0, 1.625, 0, 0)
            self.assertEqual(ns["dialogue_qc"].scan.call_args.kwargs["head_s"], 0.0)

    def test_chain_segment_head_window_follows_the_carried_anchor(self):
        with tempfile.TemporaryDirectory() as root:
            records = [_record(i, 39) for i in range(5)]
            sess = _Session(root, records)
            ns = _node_namespace(sess)
            ns["dialogue_qc"].mode = lambda: 1
            ns["dialogue_qc"].available = lambda: True
            chain = {"sess_obj": sess, "index": 4, "key": "previous-key",
                     "anchor": {"images": _Frames(39), "audio": None},
                     "segments": [_record(i, 39) for i in range(5)]}
            ns["H3RenderSegmentNode"].execute(
                _settings(), False, "prompt", 8.0, 1.625, 0, 0, chain_state=chain)
            self.assertEqual(ns["dialogue_qc"].scan.call_args.kwargs["head_s"],
                             39 / 24.0)

    # ---------------------------------------------------------------- 修后缓存身份
    # ★ 2026-12-13：修好的那段以前一直留着 reconcile 写的 ``recovered: True`` +
    #   ``key: None``，而 ``Session.cached`` 对恢复记录走宽松分支（session.py:1193-1227
    #   只比长度/时间戳/渲染身份，**从不比提示词与种子**）—— 改词后续渲照样"命中"，
    #   把这段静默拼进成片。旁边给下游段清标记的代码早就有了，本段却漏了。
    def test_repaired_record_gets_a_real_cache_key(self):
        with tempfile.TemporaryDirectory() as root:
            records = [dict(_record(0, 39), key="prev-seg-key"),
                       dict(_record(1, 0), recovered=True, key=None)]
            sess = _Session(root, records)
            Path(sess.tail_path(0)).write_bytes(b"tail")
            ns = _node_namespace(sess)
            ns["H3RepairSegmentNode"].execute(
                _settings(), "sess", 2, "prompt", 8.0, 1.625, 7, True)
            self.assertNotIn("recovered", records[1],
                             "修完仍标着 recovered = 这段永远走磁盘恢复的宽松判定")
            self.assertTrue(records[1]["key"], "修复段必须带真实缓存键")
            # previous_key 取**上一条记录**的键。chain_state["key"] 在修复入口是 None、
            # 跑起来之后是**最后一段**的键（director.py:3826-3831），拿它算必然错。
            self.assertEqual(ns["session_mod"].segment_key.call_args.args[3],
                             "prev-seg-key")

    def test_empty_reference_override_wins_over_script_assets(self):
        ns = {"load_script_image": Mock(side_effect=AssertionError("unexpected image load"))}
        _load_defs(SOURCE / "storyboard.py", {"segment_images"}, ns)
        asset = {"global": {"roles": [{"id": 1, "image_path": "missing.png"}]}}
        shot = {"appear": {"roles": [1]}}
        self.assertEqual(ns["segment_images"](asset, shot, []), [])

    def test_prepared_segment_uses_the_shared_plan(self):
        ns = {}
        _load_defs(SOURCE / "storyboard.py", {"prepared_segment"}, ns)
        plan = {"gen_seconds": 9.625, "frames": 231, "tail_frames": 39}
        segment = ns["prepared_segment"]("prompt", ["image"], plan)
        self.assertEqual(segment["length"], 231)
        self.assertEqual(segment["handoff"], 39)
        self.assertEqual(segment["seconds"], 9.625)

    def test_vae_decode_disables_int8_attention_on_all_devices(self):
        import torch

        module = types.SimpleNamespace(COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE=True)
        ns = {"minimax_vae": module, "torch": torch, "log": Mock(), "os": os,
              # _decode_video 现在通过 _consensus_applies 走判据，需要这几个常量。
              "DECODE_PASSES": 3, "DECODE_TILE_SIZES": (256, 384, 192),
              "DECODE_CONSENSUS_MIN_PIXELS": 300_000}
        _load_defs(SOURCE / "engine.py",
                   {"_decode_with_attention", "_decode_pixels",
                    "_consensus_applies", "_dequant_applies",
                    "_decode_video"}, ns)

        class CpuVAE:
            device = types.SimpleNamespace(type="cpu")

            def decode(self, latent):
                self.int8_enabled = module.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE
                return "decoded"

        vae = CpuVAE()
        latent = types.SimpleNamespace(shape=(1, 24, 1, 12, 20))
        self.assertEqual(ns["_decode_video"](vae, latent), "decoded")
        self.assertFalse(vae.int8_enabled)
        self.assertTrue(module.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE)

        class FailingVAE(CpuVAE):
            def decode(self, latent):
                raise RuntimeError("decode failed")

        with self.assertRaises(RuntimeError):
            ns["_decode_video"](FailingVAE(), latent)
        self.assertTrue(module.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE)

        class GpuVAE(CpuVAE):
            device = types.SimpleNamespace(type="cuda")

        gpu_vae = GpuVAE()
        self.assertEqual(ns["_decode_video"](gpu_vae, latent), "decoded")
        self.assertFalse(gpu_vae.int8_enabled)
        self.assertTrue(module.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE)

    def test_high_resolution_gpu_vae_dequantizes_weights_and_restores(self):
        import torch

        module = types.SimpleNamespace(COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE=True)
        comfy = types.SimpleNamespace(
            model_management=types.SimpleNamespace(
                soft_empty_cache=Mock(),
                # 模拟 8 GB 卡采样后只剩 500 MB：高分辨率解码必须先退显存
                get_free_memory=lambda device: 500 * 1024 * 1024,
                unload_all_models=Mock()),
            quant_ops=types.SimpleNamespace(QuantizedTensor=type("QuantizedTensor", (), {})))
        ns = {"minimax_vae": module, "torch": torch, "log": Mock(), "comfy": comfy, "os": os,
              "DECODE_PASSES": 3, "DECODE_TILE_SIZES": (256, 384, 192),
              "DECODE_CONSENSUS_MIN_PIXELS": 300_000}
        _load_defs(SOURCE / "engine.py",
                   {"_decode_with_attention", "_decode_pixels", "_consensus_applies",
                    "_dequant_applies", "_decode_video_gpu_unquantized",
                    "_decode_video"}, ns)
        cuda = torch.device("cuda")
        cpu = torch.device("cpu")

        class Model:
            def __init__(self):
                self.to = Mock()

            def modules(self):
                return []

            def parameters(self):
                return []

        class Patcher:
            def __init__(self, clones):
                self.load_device = cuda
                self.offload_device = cpu
                self.model = Model()
                self.detach = Mock()
                self.clones = clones

            def is_dynamic(self):
                return True

            def clone(self, disable_dynamic=False):
                clone = Patcher(self.clones)
                self.clones.append(clone)
                return clone

        class HighResVAE:
            device = cuda
            vae_dtype = torch.float16

            def __init__(self):
                self.patcher = Patcher([])
                self.original_patcher = self.patcher
                self.first_stage_model = types.SimpleNamespace(
                    vae_ratio=16, model=self.patcher.model)
                self.original_model = self.first_stage_model
                self.decode_device = None
                self.decode_dtype = None

            def decode(self, latent):
                self.decode_device = self.device
                self.decode_dtype = self.vae_dtype
                self.int8_enabled = module.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE
                return "decoded"

        vae = HighResVAE()
        latent = types.SimpleNamespace(shape=(1, 24, 1, 34, 60))
        # 旧反量化路径默认关闭；显式打开才走它。
        old_env = os.environ.get("MARQUEE_VAE_DEQUANT")
        os.environ["MARQUEE_VAE_DEQUANT"] = "1"
        try:
            self.assertEqual(ns["_decode_video"](vae, latent), "decoded")
        finally:
            if old_env is None:
                os.environ.pop("MARQUEE_VAE_DEQUANT", None)
            else:
                os.environ["MARQUEE_VAE_DEQUANT"] = old_env
        self.assertEqual(vae.decode_device, cuda)
        self.assertEqual(vae.decode_dtype, torch.float16)
        self.assertFalse(vae.int8_enabled)
        self.assertEqual(vae.device, cuda)
        self.assertEqual(vae.vae_dtype, torch.float16)
        self.assertEqual(vae.first_stage_model, vae.original_model)
        self.assertEqual(vae.patcher, vae.original_patcher)
        self.assertEqual(vae.patcher.load_device, cuda)
        self.assertEqual(vae.patcher.offload_device, cpu)
        self.assertTrue(module.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE)
        vae.original_patcher.detach.assert_called_once_with(unpatch_all=False)
        vae.original_patcher.clones[0].model.to.assert_called_once_with(torch.float16)
        comfy.model_management.unload_all_models.assert_called_once_with()

    def test_high_resolution_decode_defaults_to_native_quantized_vae(self):
        """默认必须走原生量化 VAE，不是 CPU 反量化。

        2026-12-02 的**受控** A/B（同一份干净 latent，两次渲染之间唯一的变量
        就是解码路径）：
          · 原生量化 vae.decode —— 画面干净，肉眼看不到任何块状花屏；
          · CPU 反量化 —— 输出含 NaN，离线复现整帧全黑，生产日志里表现为
            "repaired 766 transient 16x16 decoder patch(es)"。
        第一次 A/B 得出的相反结论是因为种子不同、且当时 latent 里还带着爆掉的
        token，把「latent 有毒」错算到了原生路径头上。
        """
        import torch

        ns = {"os": os, "torch": torch,
              "DECODE_PASSES": 3, "DECODE_TILE_SIZES": (256, 384, 192),
              "DECODE_CONSENSUS_MIN_PIXELS": 300_000,
              "_decode_with_attention": lambda vae, latent: "native",
              "_decode_video_consensus": lambda vae, latent: "consensus",
              "_decode_video_gpu_unquantized": lambda vae, latent: "dequant"}
        _load_defs(SOURCE / "engine.py",
                   {"_decode_pixels", "_consensus_applies", "_dequant_applies",
                    "_decode_video"}, ns)

        class V:
            device = torch.device("cuda")
            # tile_size 是真 VAE 的固有属性（comfy/ldm/minimax/vae.py:611，默认 256），
            # 桩里必须给：没有它 = 这份 VAE 不切 tile = 换 tile 尺寸重解一遍是纯浪费。
            first_stage_model = types.SimpleNamespace(vae_ratio=16, tile_size=256)

        latent = types.SimpleNamespace(shape=(1, 24, 1, 34, 60))
        old_env = os.environ.get("MARQUEE_VAE_DEQUANT")
        try:
            os.environ.pop("MARQUEE_VAE_DEQUANT", None)
            # 高分辨率默认走多几何中值解码（不是单路，也不是反量化）
            self.assertEqual(ns["_decode_video"](V(), latent), "consensus")
            os.environ["MARQUEE_VAE_DEQUANT"] = "1"
            self.assertEqual(ns["_decode_video"](V(), latent), "dequant")
        finally:
            if old_env is None:
                os.environ.pop("MARQUEE_VAE_DEQUANT", None)
            else:
                os.environ["MARQUEE_VAE_DEQUANT"] = old_env

    def test_consensus_decode_varies_tile_geometry_and_takes_median(self):
        """三路 tile 几何取中值：只在某一路出现的 16x16 坏块必须被投出去。

        2026-12-02 取证：同一份干净 latent，39 帧解码肉眼干净，96 token 解码
        出现 8 个块差 >15；换 tile_size 坏块位置随之改变。所以「几何相关」
        正是可以用来做一致性投票的性质。
        """
        import torch

        seen = []

        def fake_decode(vae, latent):
            seen.append(vae.first_stage_model.tile_size)
            out = torch.full((1, 3, 1, 32, 32), 0.5)
            if len(seen) == 1:
                # 只有第一路把这个 patch 解坏 —— 中值必须把它投出去
                out[0, :, 0, 0:16, 0:16] = 0.0
            if len(seen) <= 2:
                # 两路都坏的位置：2 比 1，中值保留坏值（文档化这个边界）
                out[0, :, 0, 16:32, 16:32] = 0.0
            return out

        ns = {"torch": torch, "log": lambda *a, **k: None,
              "comfy": types.SimpleNamespace(
                  model_management=types.SimpleNamespace(
                      soft_empty_cache=lambda: None)),
              "DECODE_TILE_SIZES": (256, 384, 192), "DECODE_PASSES": 3,
              "_decode_with_attention": fake_decode}
        _load_defs(SOURCE / "engine.py", {"_decode_video_consensus"}, ns)

        vae = types.SimpleNamespace(first_stage_model=types.SimpleNamespace(tile_size=256))
        out = ns["_decode_video_consensus"](vae, None)

        self.assertEqual(seen, [256, 384, 192], "三路必须换三种 tile 几何")
        self.assertEqual(vae.first_stage_model.tile_size, 256, "tile_size 必须还原")
        # 单路坏块被投出去
        self.assertAlmostEqual(float(out[0, 0, 0, 0:16, 0:16].mean()), 0.5, places=4)
        # 两路坏块留下 —— 三路投票的固有边界，写进测试免得以后误判成 bug
        self.assertAlmostEqual(float(out[0, 0, 0, 16:32, 16:32].mean()), 0.0, places=4)
        # 干净区域不受影响
        self.assertAlmostEqual(float(out[0, 0, 0, 0:16, 16:32].mean()), 0.5, places=4)

    def test_nan_latent_is_rejected_before_decode(self):
        """采样出 NaN 时必须立刻报错，不能把黑屏噪声当成功成片。"""
        import torch

        ns = {"torch": torch}
        _load_defs(SOURCE / "engine.py",
                   {"_LatentNonFiniteError", "_av_streams",
                    "_assert_finite_latent"}, ns)

        def samples(video, audio):
            return types.SimpleNamespace(is_nested=True,
                                         unbind=lambda: (video, audio))

        audio = torch.zeros(1, 2, 1, 4)
        ns["_assert_finite_latent"](
            samples(torch.zeros(1, 2, 1, 2, 2), audio), "测试")

        bad_video = torch.zeros(1, 2, 1, 2, 2)
        bad_video[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(RuntimeError) as ctx:
            ns["_assert_finite_latent"](samples(bad_video, audio), "测试")
        msg = str(ctx.exception)
        self.assertIn("NaN/Inf", msg)
        self.assertIn("video 1/8", msg)
        self.assertIn("res_multistep", msg)

    def test_nan_reseed_writes_back_the_sampled_seed(self):
        """NaN 引擎重采成功后必须把新种子写回原 segment dict。

        2026-12-02 FIX5 实证：引擎用**副本**换种子重采，成功后不回写，manifest
        仍记旧种子 —— 日志说重采了 317021、落盘却是 317020。这里锁住写回：
        首采抛 _LatentNonFiniteError、重采成功时，原 dict 的 resolved_seed 必须变成
        重采实际用那颗（旧种子 + 1），调用方才能据此重算缓存键、续渲领回好片。
        """
        import torch

        calls = {"n": 0}

        def _render_once(settings, segment, start_anchor=None, end_anchor=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ns["_LatentNonFiniteError"]("模拟：首采 latent 数值崩坏")
            return ("images", "audio", "samples")

        ns = {
            "comfy": types.SimpleNamespace(
                model_management=types.SimpleNamespace(soft_empty_cache=lambda: None)),
            "evict_dead_loaded_models": lambda: None,
            "clear_prefetch_queues": lambda: None,
            # ★ render_segment 的 OOM 重试支（engine.py:1385/1392）真调这两个：
            #   ``reclaim_ram()`` 的返回会被 ``_gb(report["pins"])`` 一行行取。它们是
            #   ``from .h3.vram import (...)`` 的**导入别名** —— 既不在 ``_load_defs``
            #   的 ``defs``（只收 def/class）里，也不在 ``assigns``（只收 Assign）里，
            #   所以 v21 自带的自由名守卫和 v53 的函数闭包都看不见它。以前这三块桩只喂
            #   了同批导入的另两个，等于"把 _is_oom 改成 True 就当场 NameError"。
            "reclaim_ram": lambda: {"pins": 0, "cached": 0, "evicted": 0,
                                    "before": 0, "after": 0},
            "memory_readout": lambda: "",
            "log": lambda *a, **k: None,
            "_render_segment_once": _render_once,
            "_is_oom": lambda exc: False,
            "teacache_mod": _teacache_stub(),
        }
        _load_defs(SOURCE / "engine.py",
                   {"_LatentNonFiniteError", "_sampler_label",
                    "_sampler_risk_note", "_latent_retry_message",
                    "render_segment"}, ns)

        segment = {"resolved_seed": 317020, "prompt": "p", "images": ["i"]}
        out = ns["render_segment"]({"x": 1}, segment)
        self.assertEqual(out, ("images", "audio", "samples"))
        self.assertEqual(calls["n"], 2)                    # 首采崩 + 重采
        self.assertEqual(segment["resolved_seed"], 317021)  # 写回的是重采实际用那颗
    def test_nan_reseed_exhaustion_still_raises(self):
        """两次重采都崩时如实抛出，且绝不静默写回一个没采成的种子。"""
        def sample_euler():
            pass

        ns = {
            "comfy": types.SimpleNamespace(
                model_management=types.SimpleNamespace(soft_empty_cache=lambda: None)),
            "evict_dead_loaded_models": lambda: None,
            "clear_prefetch_queues": lambda: None,
            # ★ render_segment 的 OOM 重试支（engine.py:1385/1392）真调这两个：
            #   ``reclaim_ram()`` 的返回会被 ``_gb(report["pins"])`` 一行行取。它们是
            #   ``from .h3.vram import (...)`` 的**导入别名** —— 既不在 ``_load_defs``
            #   的 ``defs``（只收 def/class）里，也不在 ``assigns``（只收 Assign）里，
            #   所以 v21 自带的自由名守卫和 v53 的函数闭包都看不见它。以前这三块桩只喂
            #   了同批导入的另两个，等于"把 _is_oom 改成 True 就当场 NameError"。
            "reclaim_ram": lambda: {"pins": 0, "cached": 0, "evicted": 0,
                                    "before": 0, "after": 0},
            "memory_readout": lambda: "",
            "log": lambda *a, **k: None,
            "_render_segment_once": lambda *a, **k: (_ for _ in ()).throw(
                ns["_LatentNonFiniteError"]("模拟：全程崩\n第二行不应进入摘要")),
            "_is_oom": lambda exc: False,
            "teacache_mod": _teacache_stub(),
        }
        _load_defs(SOURCE / "engine.py",
                   {"_LatentNonFiniteError", "_sampler_label",
                    "_sampler_risk_note", "_latent_retry_message",
                    "render_segment"}, ns)
        segment = {"resolved_seed": 100, "prompt": "p", "images": ["i"]}
        settings = {"sampler": types.SimpleNamespace(sampler_function=sample_euler),
                    "sigmas": [1.0] * 9}
        with self.assertRaises(ns["_LatentNonFiniteError"]) as ctx:
            ns["render_segment"](settings, segment)
        self.assertEqual(segment["resolved_seed"], 100)     # 没采成，原样不动
        message = str(ctx.exception)
        self.assertIn("种子 100/101/102", message)
        self.assertIn("euler + 8 步", message)
        self.assertIn("res_multistep + simple", message)
        self.assertIn("只重渲失败段", message)
        self.assertIn("模拟：全程崩", message)
        self.assertNotIn("第二行", message)

    def test_known_sampler_risk_is_logged_before_sampling(self):
        """异常退出时最终报告不可见，所以已知高风险一采必须先进入日志。"""
        def sample_euler():
            pass

        lines = []
        ns = {
            "comfy": types.SimpleNamespace(
                model_management=types.SimpleNamespace(soft_empty_cache=lambda: None)),
            "evict_dead_loaded_models": lambda: None,
            "clear_prefetch_queues": lambda: None,
            # ★ render_segment 的 OOM 重试支（engine.py:1385/1392）真调这两个：
            #   ``reclaim_ram()`` 的返回会被 ``_gb(report["pins"])`` 一行行取。它们是
            #   ``from .h3.vram import (...)`` 的**导入别名** —— 既不在 ``_load_defs``
            #   的 ``defs``（只收 def/class）里，也不在 ``assigns``（只收 Assign）里，
            #   所以 v21 自带的自由名守卫和 v53 的函数闭包都看不见它。以前这三块桩只喂
            #   了同批导入的另两个，等于"把 _is_oom 改成 True 就当场 NameError"。
            "reclaim_ram": lambda: {"pins": 0, "cached": 0, "evicted": 0,
                                    "before": 0, "after": 0},
            "memory_readout": lambda: "",
            "log": lambda fmt, *args: lines.append(fmt % args),
            "_render_segment_once": lambda *a, **k: ("images", "audio", "samples"),
            "_is_oom": lambda exc: False,
            "teacache_mod": _teacache_stub(),
        }
        _load_defs(SOURCE / "engine.py",
                   {"_LatentNonFiniteError", "_sampler_label",
                    "_sampler_risk_note", "_latent_retry_message",
                    "render_segment"}, ns)
        settings = {"sampler": types.SimpleNamespace(sampler_function=sample_euler),
                    "sigmas": [1.0] * 9}
        out = ns["render_segment"](settings, {"resolved_seed": 7})
        self.assertEqual(out, ("images", "audio", "samples"))
        self.assertTrue(any("euler + 8 步" in line and "开工前" in line
                            for line in lines), lines)
        # ★ 第 8 轮：同一条事前日志必须把 TeaCache 的状态带出来——现场 2:39:30 里
        #   大头是采样，而这一刀一直是关的，日志里却一个字没有。
        self.assertTrue(any("TeaCache 关" in line for line in lines), lines)

    def test_blown_latent_token_is_repaired_in_latent_space(self):
        """单个 token 全通道爆到 1e30 时，必须在 latent 空间补掉。

        2026-12-02 实测：每段恰好有一个 2x2 空间块、24 通道同时爆到 1e28~1e30。
        这些值是有限的，NaN 守卫会放行，然后一个 latent 元素解成一个 16x16
        饱和色块 —— 就是用户报的花屏。这里锁住「就地补」这条路径。
        """
        import torch

        ns = {"torch": torch, "log": lambda *a, **k: None,
              "LATENT_SPIKE_LIMIT": 60.0, "LATENT_SPIKE_MAX_TOKENS": 64}
        _load_defs(SOURCE / "engine.py",
                   {"_LatentNonFiniteError", "_av_streams", "_nested",
                    "_repair_latent_spikes"}, ns)

        class _Samples:
            is_nested = True

            def __init__(self, video, audio=None):
                if audio is None:
                    video, audio = video
                self._video, self._audio = video, audio

            def unbind(self):
                return (self._video, self._audio)

        torch.manual_seed(0)
        video = torch.randn(1, 4, 6, 8, 10) * 0.8
        audio = torch.randn(1, 2, 1, 6)
        # 一个 2x2 空间块、全部通道同时爆掉 —— 就是实测的形状
        video[0, :, 2, 3:5, 4:6] = 1e30

        out, note = ns["_repair_latent_spikes"](_Samples(video, audio), "测试")
        fixed = out.unbind()[0]

        self.assertIn("latent 尖峰修复", note)
        self.assertIn("4 个 token", note)
        self.assertTrue(bool(torch.isfinite(fixed).all()))
        self.assertLess(float(fixed.abs().max()), 60.0)

        # 干净区域一个字节都不该动 —— 修的是尖峰，不是整段
        keep = torch.ones_like(fixed, dtype=torch.bool)
        keep[0, :, 2, 3:5, 4:6] = False
        self.assertTrue(torch.equal(fixed[keep], video[keep]))

        # 整段崩坏（不是孤立尖峰）必须抛错交给上层换种子，不能硬修成一片糊
        wrecked = torch.full_like(video, 1e30)
        with self.assertRaises(RuntimeError) as ctx:
            ns["_repair_latent_spikes"](_Samples(wrecked, audio), "测试")
        self.assertIn("范围过大", str(ctx.exception))

    def test_latent_signature_survives_a_blown_token(self):
        """一个 1e30 的 token 不该把 24 通道的 std 抬到 1e28 —— 那会让 drift 钳制失效。"""
        import torch

        ns = {"torch": torch, "LATENT_SPIKE_LIMIT": 60.0}
        _load_defs(SOURCE / "engine.py", {"_av_streams", "latent_signature"}, ns)

        class _Samples:
            is_nested = True

            def __init__(self, video, audio):
                self._video, self._audio = video, audio

            def unbind(self):
                return (self._video, self._audio)

        torch.manual_seed(1)
        # 与实测同尺寸：24 通道 x 12 token x 54 x 30 = 466560 个元素
        clean = torch.randn(1, 24, 12, 54, 30) * 0.8
        dirty = clean.clone()
        dirty[0, :, 2, 3, 4] = 1e30
        audio = torch.zeros(1, 2, 1, 6)

        clean_sig = ns["latent_signature"](_Samples(clean, audio))
        sig = ns["latent_signature"](_Samples(dirty, audio))
        self.assertTrue(bool(torch.isfinite(sig["mean"]).all()))
        self.assertTrue(bool(torch.isfinite(sig["std"]).all()))
        # 一个爆掉的 token 不该改变「这个镜头长什么样」的度量 —— 实测未修时
        # 这里会得到 3.7e28，然后 arrest_drift 的 0.35 sigma 钳制彻底失效。
        self.assertLess(float((sig["std"] - clean_sig["std"]).abs().max()), 0.05)
        self.assertLess(float((sig["mean"] - clean_sig["mean"]).abs().max()), 0.05)

    def test_drift_correction_is_capped_absolutely(self):
        """reference 的 std 本身被污染时，drift 修正也不能把 1e22 灌进 handoff。"""
        import torch

        ns = {"torch": torch}
        _load_defs(SOURCE / "engine.py", {"arrest_drift"}, ns)

        anchor = {"video_latent": torch.zeros(1, 4, 6, 8, 10)}
        reference = {"mean": torch.zeros(4), "std": torch.full((4,), 1e28)}
        current = {"mean": torch.full((4,), -1e26), "std": torch.ones(4)}

        out = ns["arrest_drift"](anchor, reference, current, 1.0)
        shift = (out["video_latent"] - anchor["video_latent"]).mean(dim=(0, 2, 3, 4))
        self.assertLess(float(shift.abs().max()), 3.0 + 1e-4)
        self.assertLess(float(out["drift_correction"]), 3.0 + 1e-4)

    def test_decoder_patch_repair_replaces_only_isolated_frame_patch(self):
        import torch

        ns = {"torch": torch, "torch.nn.functional": torch.nn.functional}
        _load_defs(SOURCE / "engine.py", {"repair_decoder_patches"}, ns)
        frames = torch.full((5, 32, 32, 3), 0.2)
        generator = torch.Generator().manual_seed(7)
        frames[2, 16:32, 16:32] = torch.rand(16, 16, 3, generator=generator)
        repaired, count = ns["repair_decoder_patches"](frames)
        self.assertEqual(count, 1)
        self.assertTrue(torch.equal(repaired[2, 16:32, 16:32], repaired[1, 16:32, 16:32]))

    def test_decoder_patch_repair_real_magenta_block(self):
        """2026-11-29 回归：旧判据的 ``base < 0.045`` 永不成立，补丁从未生效。

        实测花屏是 960x544 上 (80,32) 的 16x16 品红块 RGB≈(0.45,0.08,0.70)，
        不是随机噪声。旧实现拿到 score=0.45、base=0.13 ⇒ repaired=0。
        """
        import torch

        ns = {"torch": torch}
        _load_defs(SOURCE / "engine.py", {"repair_decoder_patches"}, ns)
        for seed in (7, 11, 23):
            torch.manual_seed(seed)
            frames = torch.rand(8, 64, 80, 3) * 0.4
            frames[3, 32:48, 48:64] = torch.tensor([0.90, 0.05, 0.70])
            repaired, count = ns["repair_decoder_patches"](frames.clone())
            self.assertEqual(count, 1, "seed=%d 应修掉 1 个品红块" % seed)
            block = repaired[3, 32:48, 48:64]
            # 契约是被相邻帧的同一块替换，不是随便填一个颜色
            same_as_prev = torch.equal(block, frames[2, 32:48, 48:64])
            same_as_next = torch.equal(block, frames[4, 32:48, 48:64])
            self.assertTrue(same_as_prev or same_as_next,
                            "seed=%d 修复块应来自前一帧或后一帧" % seed)

    def test_decoder_patch_repair_does_not_touch_real_motion(self):
        """真实镜头运动（整帧平移）不能误判成坏块。"""
        import torch

        ns = {"torch": torch}
        _load_defs(SOURCE / "engine.py", {"repair_decoder_patches"}, ns)
        torch.manual_seed(1)
        base = torch.rand(64, 80, 3) * 0.5
        frames = torch.stack([base.roll(i * 3, dims=0) for i in range(8)])
        _repaired, count = ns["repair_decoder_patches"](frames.clone())
        self.assertEqual(count, 0, "镜头平移不应被误伤")

    def test_append_repair_uses_global_number_but_local_panel_events(self):
        with tempfile.TemporaryDirectory() as root:
            sess = _Session(root, [_record(i) for i in range(5)])
            asset = {"session_name": "sess", "script_name": "script",
                     "shots_info": [
                         {"id": "S01", "shot": "one", "duration": 8.0},
                         {"id": "S02", "shot": "two", "duration": 8.0,
                          "hard_cut": True},
                     ]}
            repair = Mock(return_value=("video", {}, "summary"))
            plans = [
                {"shot": asset["shots_info"][0], "prompt": "one", "seconds": 8.0,
                 "replay_in": 0.0, "tail_out": 1.625, "cumulative": 8.0,
                 "plan": {"new_seconds": 8.0, "requested_frames": 192,
                          "frames": 192, "handoff_frames": 0,
                          "gen_seconds": 8.0, "tail_frames": 39}},
                {"shot": asset["shots_info"][1], "prompt": "two", "seconds": 8.0,
                 "replay_in": 0.0, "tail_out": 0.0, "cumulative": 16.0,
                 "plan": {"new_seconds": 8.0, "requested_frames": 192,
                          "frames": 192, "handoff_frames": 0,
                          "gen_seconds": 8.0, "tail_frames": 0}},
            ]
            routes = types.SimpleNamespace(emit_progress=Mock(), set_phase=Mock())
            session_mod = types.SimpleNamespace(
                resolve_session_dir=Mock(return_value=(root, "script", "sess")),
                # `_why_not_reused` 读这个开关决定"只有种子不同"算不算差异。桩里给 0 =
                # 严格口径；缺这个属性会被那层的 except 吞成"判不出为什么没复用"，
                # 所以名字必须在（值本身由 test_resume_seed_adopt.py 钉）。
                RESUME_ADOPT_SEED=0,
                sanitize=lambda value: value,
                # 2026-12-09：会话名统一推导口，Director 的开工检查会调它。
                derive_session_name=lambda script, explicit="", fresh=False: str(
                    explicit or script or ""))
            ns = {
                "os": os, "json": json, "time": time,
                "io": types.SimpleNamespace(
                    ComfyNode=object, NodeOutput=_NodeOutput, Schema=object),
                "comfy": types.SimpleNamespace(
                    utils=types.SimpleNamespace(ProgressBar=lambda *a, **k: Mock())),
                "SOURCE_JSON": "json", "REF_SIZE_MATCH": "match",
                # 节点声明与分镜/接缝/参考图判据读的模块级常量：值从 director.py 真读
                # （见 _module_literal），漏一个 = 抽取出来的函数一跑就 NameError，
                # 而那异常在这条链上会被 except 吞成"这一项没测"。
                "CATEGORY": _module_literal(SOURCE / "director.py", "CATEGORY"),
                "H3Settings": Mock(name="H3_SETTINGS"),
                "H3Chain": Mock(name="H3_CHAIN"),
                "MIN_SEG_FRAMES": _module_literal(SOURCE / "director.py",
                                                  "MIN_SEG_FRAMES"),
                "CANVAS_STRIDE": _core_module("grid").CANVAS_STRIDE,
                "REF_SIZE_MAX": _module_literal(SOURCE / "director.py",
                                                "REF_SIZE_MAX"),
                "REF_IMAGE_SHORT_EDGE": _module_literal(SOURCE / "director.py",
                                                        "REF_IMAGE_SHORT_EDGE"),
                "REF_SIZE_OPTIONS": _module_literal(SOURCE / "director.py",
                                                    "REF_SIZE_OPTIONS"),
                "SOURCE_OPTIONS": _module_literal(
                    SOURCE / "director.py", "SOURCE_OPTIONS",
                    {"SOURCE_JSON": "json",
                     "SOURCE_VIDEO": _module_literal(SOURCE / "director.py",
                                                     "SOURCE_VIDEO")}),
                "SEAM_FLAG_RATIO": _module_literal(SOURCE / "director.py",
                                                   "SEAM_FLAG_RATIO"),
                "SEAM_FLAG_DIFF": _module_literal(SOURCE / "director.py",
                                                  "SEAM_FLAG_DIFF"),
                "_PHASE_LABELS": {"plan": "plan", "join": "join", "finish": "finish"},
                "FPS": 24, "MIN_SHOT_FRAMES": 5, "MAX_LENGTH": 10000,
                # 「最短/最长镜头」的默认值：F9 的可见性判据要问"用户动过旋钮没有"，
                # 这两个数在 _execute_body 里是模块级常量，_load_defs 只搬函数体，
                # 所以必须在这里点名（同 FPS / MIN_SHOT_FRAMES 的处置）。
                "DEFAULT_MIN_SHOT_SECONDS": 1.0, "DEFAULT_MAX_SHOT_SECONDS": 15.0,
                "MAX_REFERENCE_IMAGES": 9,
                "seconds_to_frames": lambda seconds: int(round(float(seconds) * 24)),
                "chain_length": lambda frames: int(frames),
                "guide_length_up": lambda frames: 39 if frames > 0 else 0,
                "nearest_chain_length": lambda frames: frames,
                "on_both_clocks": lambda frames: True,
                "audio_clock_error_ms": lambda frames: 0.0,
                "audio_latent_frames": lambda frames: 0,
                "_node_id": lambda cls: 1,
                "_phase_text": lambda *a, **k: None,
                "_source_mode": lambda source: "json",
                "_clean_shot_json": lambda raw: asset,
                "_session_name_from": lambda *a: "sess",
                "_script_name_from": lambda *a: "script",
                "_resolve_canvas": lambda settings, *a: (settings, []),
                "session_mod": session_mod,
                "_load_pack_info": lambda *a: {},
                "ref_images_mod": types.SimpleNamespace(collect_slots=lambda value: {}),
                "_canvas_range_note": lambda settings: None,
                "_pool_labels": lambda *a: [],
                "_prepare_ref_images": lambda images, *a, **k: (images, []),
                # 2026-12-04：``_execute_body`` 新增了一句参考图尺寸双控件对账，
                # 这里必须给个替身 —— 替身返回空串 = 两处一致（本测试的 settings
                # 里没有 ``ref_image_size``），与真实实现对这份输入的行为相同。
                "_ref_size_conflict_note": lambda own, settings: "",
                # 同上：参考图分类 mode 空实现的播报、剧本角色对账。
                "_ref_classify_mode_note": lambda *a, **k: "",
                "_ref_role_notes": lambda *a, **k: [],
                "_check_ref_slots": lambda info, *a: info,
                "unload_every_int": lambda value: int(value or 0),
                "DECODE_PASSES": 3,
                "routes_mod": routes,
                "_infer_task": lambda images: "t2v",
                "_plan_script_shots": Mock(return_value=plans),
                "_plan_warnings": Mock(),
                "_prepare_shot_images": Mock(return_value=[]),
                "prepared_segment": lambda prompt, images, plan: {
                    "prompt": prompt, "images": images, "plan": plan},
                "write_storyboard": Mock(),
                "_repair_reseed": lambda settings, index: 1000 + index,
                "_resolve_seed": lambda *a: 42,
                "H3RepairSegmentNode": types.SimpleNamespace(execute_prepared=repair),
                "H3RenderSegmentNode": types.SimpleNamespace(execute_prepared=Mock()),
                "log": lambda *a, **k: None,
                # 同上：director 的成片播报也走 core 的单口径模块。
                "join_plan": _core_module("join_plan"),
                "unload_due": lambda *a, **k: False,
                "free_between_segments": lambda *a, **k: None,
                "cleanup_segment_vram": lambda *a, **k: None,
                "VideoFromFile": lambda path: path,
                # ★ director.py:104/107 的 ``from .refine_nodes import H3Refine`` /
                #   ``from .face_refine import H3FaceRefine`` 是**导入别名**：H3DirectorNode
                #   的 define_schema 用 ``H3Refine.Input(...)`` 声明可选口。抽取一个类会把
                #   它所有方法的全局名都算进来，而这两个既不在 defs 也不在 assigns ——
                #   v53 的别名闸（test_5）现在会点名它们。这里只要"在场"，不需要真类型。
                "H3Refine": Mock(name="H3_REFINE"),
                "H3FaceRefine": Mock(name="H3_FACE_REFINE"),
                "_placeholder_timeline": lambda: None,
                "_json_dumps": lambda value: json.dumps(value, ensure_ascii=False),
                "_pack_info_block": lambda info: [],
                "_format_report": lambda *a: "report",
                "frames_cache": types.SimpleNamespace(
                    enabled_for=lambda settings: False,
                    sidecar_summary=lambda path: (0, 0)),
            }
            _load_defs(SOURCE / "director.py",
                       {"H3DirectorNode", "_rebase_disk_progress",
                        "_parse_run_segments", "_coerce_h264_gop",
                        "_throw_if_interrupted", "_emit_start_warnings",
                        # _execute_body 里的「防漂移 vs pixel 交接」对账（第 6 轮 N1）
                        # 是个模块级函数，替身名单里没有它 = NameError。
                        "_shot_range_note", "_drift_arrest_note"}, ns)
            chain = {"index": 4, "sess_obj": sess, "session": "sess",
                     "dir": root, "segments": sess.records,
                     "key": None, "anchor": None}
            ns["H3DirectorNode"]._execute_body(
                settings=_settings(), shots_json="{}", chain_state=chain,
                resume=False, run_segments="2", build_timeline=False)
            args, kwargs = repair.call_args
            self.assertEqual(args[2], 7)  # start_index 5 + ridx 1 + 1
            self.assertTrue(args[0]["hard_cut"])
            self.assertFalse(args[5])
            panel_indices = [call.kwargs["index"]
                             for call in routes.emit_progress.call_args_list
                             if call.kwargs.get("event") in
                             ("segment_start", "segment_done")]
            self.assertEqual(panel_indices, [2, 2])
            # 第 6 轮 N2：面板的「重渲已渲段（原因）」读 segment_start.resume_note
            # （h3_director.js 里 segment_start 那段）。主路径一直带，这条修复通道
            # 以前**不发**该键 —— 挑段重渲时括号恒空，用户看不出为什么在重做。
            start = [call.kwargs for call in routes.emit_progress.call_args_list
                     if call.kwargs.get("event") == "segment_start"]
            self.assertEqual(len(start), 1, start)
            self.assertEqual(start[0].get("resume_note"), "选择渲染段（换种子）")
    def test_resume_rechecks_cached_pixels_before_reuse(self):
        """缓存键命中不是画面健康证明：干净才复用，花屏/读取失败都重渲。"""
        for mode in ("clean", "artifact", "read_error"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as root:
                sess = _Session(root, [_record(0, 0)])
                sess.cached = Mock(return_value=True)
                ns = _node_namespace(sess)
                if mode == "read_error":
                    ns["video_io"].load_clip = Mock(side_effect=OSError("bad mp4"))
                else:
                    ns["video_io"].load_clip = Mock(return_value=(object(), None))
                if mode == "artifact":
                    ns["decoder_color_noise"].return_value = {
                        "count": 2, "frames": 90, "ranges": [(35, 36)]}
                segment = ns["_segment_from_widgets"]("p", 8.0, 0.0, 7)
                output = ns["H3RenderSegmentNode"].execute_prepared(
                    _settings(), True, segment, 0,
                    {"sess_obj": sess, "index": -1, "key": None,
                     "anchor": None, "segments": []})

                self.assertEqual(output[0], sess.segment_path(0))
                ns["video_io"].load_clip.assert_called_once_with(sess.segment_path(0))
                if mode == "clean":
                    ns["render_segment"].assert_not_called()
                    # 显存预警只该在**真要烧显卡**的那条分支上出现：复用旧片不占显存，
                    # 每段都念一句"显存紧张"会把日志淹掉（第 7 轮加调用点时的约束）。
                    ns["vram_pressure_note"].assert_not_called()
                    self.assertTrue(sess.resume_intact)
                else:
                    ns["render_segment"].assert_called_once()
                    ns["vram_pressure_note"].assert_called_once()
                    self.assertFalse(sess.resume_intact)

    def test_decoder_color_noise_gate_is_wired_after_decode_and_refine(self):
        """像素质量门必须留在真实渲染函数里，而不是只有孤立检测函数。"""
        tree = ast.parse((SOURCE / "engine.py").read_text(encoding="utf-8"))
        render_once = next(node for node in tree.body
                           if isinstance(node, ast.FunctionDef)
                           and node.name == "_render_segment_once")
        calls = [node for node in ast.walk(render_once)
                 if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name)
                 and node.func.id == "_assert_no_decoder_color_noise"]
        self.assertGreaterEqual(len(calls), 2)  # 解码后 + 修脸后

    def test_decoder_color_noise_rejects_block_artifacts_not_detail(self):
        """花屏质量门只拒绝大面积块异常，不误伤文字或少量局部细节。"""
        import torch

        # 闸门现在会读 env 并尝试留证，抽出来离线跑就得把这些真依赖一起塞进命名空间。
        # 留证这里给**空桩**：本用例验的是判决（哪一档打回、消息里有什么），不是画图；
        # 让真函数跑起来会 import 到真 folder_paths，把测试图写进用户真实的 output/
        # （第一次就这么脏了目录，见 analysis/testlogs-step8）。画图由
        # tests/test_color_noise_gate_tiers.py 在临时目录里逐像素验。
        ns = {"torch": torch, "os": os, "log": lambda *a, **k: None,
              "_dump_color_noise_evidence": lambda images, hit, where, tag="": []}
        _load_defs(SOURCE / "engine.py",
                   {"_LatentNonFiniteError", "decoder_color_noise",
                    "color_noise_limits", "_assert_no_decoder_color_noise"}, ns)

        clean = torch.full((6, 64, 64, 3), 0.5)
        self.assertIsNone(ns["decoder_color_noise"](clean))

        # 白底黑线/文字类高对比边缘，不是随机彩色块。
        white = torch.ones(1, 64, 64, 3)
        white[0, ::8, :, :] = 0.0
        white[0, :, ::8, :] = 0.0
        self.assertIsNone(ns["decoder_color_noise"](white))

        # 仅一个 16x16 块异常，占 1/16，低于 20% 的整帧拒绝线。
        local = clean.clone()
        local[1, :16, :16, 0] = 1.0
        local[1, :16, :16, 1:] = 0.0
        self.assertIsNone(ns["decoder_color_noise"](local))

        generator = torch.Generator().manual_seed(9)
        blocks = torch.rand((2, 4, 4, 3), generator=generator)
        noise = blocks.repeat_interleave(16, dim=1).repeat_interleave(16, dim=2)
        damaged = clean.clone()
        damaged[2:4] = noise
        hit = ns["decoder_color_noise"](damaged)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["ranges"], [(2, 3)])
        self.assertEqual(hit["count"], 2)
        self.assertEqual(hit["frames"], 6)
        self.assertGreater(hit["max_fraction"], 0.20)
        with self.assertRaises(ns["_LatentNonFiniteError"]) as ctx:
            ns["_assert_no_decoder_color_noise"](damaged, "测试")
        self.assertIn("2-3", str(ctx.exception))
        self.assertIn("拒绝保存", str(ctx.exception))

        # mp4 解码路径是 float/[0,1]，缓存/图像路径也可能是 uint8/[0,255]。
        uint8_hit = ns["decoder_color_noise"](
            (damaged * 255.0).round().to(torch.uint8))
        self.assertIsNotNone(uint8_hit)
        self.assertEqual(uint8_hit["ranges"], [(2, 3)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
