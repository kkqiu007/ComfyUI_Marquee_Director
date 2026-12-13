# -*- coding: utf-8 -*-
"""台词门真跑一遍（离线，CPU）：模型到没到、能不能加载、拿已落盘段实测判决。

为什么需要它：`MARQUEE_DIALOGUE_QC=2` 只是"允许跑"，**跑不跑得起来**是另一回事。
本包已经栽过一次"没核对却写得像核对过"（字幕门 2026-12-04），所以这里要分三层看：

  1. ``mode()`` / ``max_retries()`` —— env 是否真被读到（launcher 里那两行）；
  2. ``available()`` —— 权重 + transformers 能不能真加载（**半截 safetensors 会骗过 isfile**）；
  3. ``scan()`` 对已落盘段给出真判决 —— 只有第三层过了，"重渲模式"才不是空话。

跑法（ComfyUI 的 python，不碰 GPU）::

    python tools/check_dialogue_gate.py seg_01 seg_02
"""
import importlib.machinery
import importlib.util
import json
import os
import sys
import types

ROOT = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
PKG = os.path.join(ROOT, "marquee_director")
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
MODEL = r"D:/ComfyUI_windows_portable/ComfyUI/models/whisper/whisper-small"

# 合成一个父包：dialogue_qc 只 `from .core.log import warn`，别的都不碰。
_par = types.ModuleType("dqcheck")
_par.__path__ = [PKG]
sys.modules["dqcheck"] = _par
_core = types.ModuleType("dqcheck.core")
_core.__path__ = [os.path.join(PKG, "core")]
sys.modules["dqcheck.core"] = _core
try:                                        # 先试真模块（core.log 应当不依赖 comfy）
    _ld = importlib.machinery.SourceFileLoader(
        "dqcheck.core.log", os.path.join(PKG, "core", "log.py"))
    _sp = importlib.util.spec_from_loader("dqcheck.core.log", _ld)
    _log = importlib.util.module_from_spec(_sp)
    sys.modules["dqcheck.core.log"] = _log
    _ld.exec_module(_log)
    print("core.log: 用真模块")
except Exception as exc:                    # 真模块拉不动就用哑桩，不影响判决
    _log = types.ModuleType("dqcheck.core.log")
    _log.warn = lambda *a, **k: print("  warn:", a[:1])
    _log.log = lambda *a, **k: None
    sys.modules["dqcheck.core.log"] = _log
    print("core.log: 用桩（真模块 %s）" % type(exc).__name__)

_name = "dqcheck.dialogue_qc"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "dialogue_qc.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
dq = importlib.util.module_from_spec(_spec)
sys.modules[_name] = dq
_ld.exec_module(dq)

# launcher 里那两行的等价物 —— 用 setdefault，好让"忘写 env"这种情况也能被看出来
os.environ.setdefault("MARQUEE_DIALOGUE_QC", "2")
os.environ.setdefault("MARQUEE_DIALOGUE_QC_MODEL", MODEL)

print("MARQUEE_DIALOGUE_QC       =", os.environ.get("MARQUEE_DIALOGUE_QC"))
print("MARQUEE_DIALOGUE_QC_MODEL =", os.environ.get("MARQUEE_DIALOGUE_QC_MODEL"))
print("mode()=%d  max_retries()=%d  recall_min=%.2f  tail_s=%.3f"
      % (dq.mode(), dq.max_retries(), dq._env_float("MARQUEE_DIALOGUE_QC_RECALL", 0.60),
         dq._env_float("MARQUEE_DIALOGUE_QC_TAIL_S", 1.625)))
w = os.path.join(MODEL, "model.safetensors")
print("权重文件:", "%d bytes" % os.path.getsize(w) if os.path.isfile(w) else "缺失")
print("available() ->", dq.available(), "| reason:", dq.unavailable_reason() or "(无)")
if not dq.available():
    sys.exit(1)

mp = os.path.join(RUN, "manifest.json")
segs = {str(s.get("index")): s for s in (json.load(open(mp, encoding="utf-8"))
                                         .get("segments") or [])}
wanted = sys.argv[1:] or ["seg_01", "seg_02"]
for name in wanted:
    # manifest 里的 index 是 0 基的（seg_01 -> index 0），文件名是 1 基的。
    # ★ 第一版我拿文件名数字直接查，结果"seg_01"读到的是 seg_02 的记录 —— 探针自己
    #   的差一错误会把两段的判决张冠李戴，所以这里写明并只按 0 基查。
    idx = str(int(name.split("_")[-1]) - 1)
    rec = segs.get(idx)
    if not rec:
        print("%s: manifest 里没有 index=%s 的记录" % (name, idx))
        continue
    path = os.path.join(RUN, rec.get("file") or (name + ".mp4"))
    if (rec.get("file") or "") != name + ".mp4":
        print("%s: ⚠ manifest 这条记录的文件是 %s，与请求不一致 —— 停，别张冠李戴" % (
            name, rec.get("file")))
        continue
    if not os.path.isfile(path):
        print("%s: 文件不在 %s" % (name, path))
        continue
    rep = dq.scan(path, rec.get("prompt") or "", seconds=rec.get("seconds"))
    print("\n---- %s (%s, seed %s) verdict=%s" % (
        name, rec.get("file"), rec.get("seed"), rep.get("verdict")))
    print("  summary:", dq.summary(rep))
    print("  reason :", str(rep.get("reason") or "")[:200])
    for line in rep.get("lines") or []:
        print("  line   :", json.dumps(line, ensure_ascii=False)[:260])
    print("  tail   :", json.dumps(rep.get("tail"), ensure_ascii=False)[:260])
    print("  heard  :", json.dumps(rep.get("heard"), ensure_ascii=False)[:400])
