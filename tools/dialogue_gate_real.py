# -*- coding: utf-8 -*-
"""用**真实成片**验证台词核对门：能不能加载、每段核对出什么。

为什么要单独跑：本轮渲染的进程是 22:53 起来的，而 ``MARQUEE_DIALOGUE_QC=2`` 与
``MARQUEE_DIALOGUE_QC_MODEL`` 是 23:41 才写进启动器的 —— 进程环境里没有这两条，
门自然走 ``skip:deps``。这里**照重启后将要走的那条路径**（同一个函数、同一份本地
模型）离线跑一遍，把"重启后门真的会生效、且判据落在真实音频上是什么结果"变成
可核对的输出，而不是等重启再赌一次。

CPU 推理、限 4 线程：正在渲的 seg_05 在显卡上，别抢它。

跑法::

    python_embeded\\python.exe tools/dialogue_gate_real.py [seg_04 seg_05]
"""
import importlib.machinery
import importlib.util
import io
import json
import os
import sys

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
MODEL = r"D:\ComfyUI_windows_portable\ComfyUI\models\whisper\whisper-small"

os.environ["MARQUEE_DIALOGUE_QC_MODEL"] = MODEL
os.environ["OMP_NUM_THREADS"] = "4"
try:
    import torch
    torch.set_num_threads(4)
except Exception:
    pass

pkg = types = None
import types as _types

root = _types.ModuleType("dqprobe")
root.__path__ = [os.path.join(PROJ, "marquee_director")]
sys.modules["dqprobe"] = root
ld = importlib.machinery.SourceFileLoader(
    "dqprobe.dialogue_qc", os.path.join(PROJ, "marquee_director", "dialogue_qc.py"))
dq = importlib.util.module_from_spec(importlib.util.spec_from_loader(
    "dqprobe.dialogue_qc", ld))
sys.modules["dqprobe.dialogue_qc"] = dq
ld.exec_module(dq)


def main():
    print("model id:", dq._model_id())
    print("available:", dq.available(), "| reason:", dq.unavailable_reason() or "-")
    if not dq.available():
        return 1
    man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    by_file = {r["file"]: r for r in man["segments"]}
    want = sys.argv[1:] or sorted("seg_%02d" % (i + 1) for i in range(len(man["segments"])))
    for seg in want:
        mp4 = os.path.join(RUN, seg + ".mp4")
        if not os.path.exists(mp4):
            print("\n==== %s 未落盘" % seg)
            continue
        rec = by_file.get(seg + ".mp4")
        if rec is None:
            print("\n==== %s 不在 manifest 里（可能还没写盘）" % seg)
            continue
        prompt = rec.get("prompt") or ""
        lines = dq.extract_lines(prompt)
        print("\n==== %s  %.2fs  剧本台词 %d 句" % (seg, rec.get("seconds", 0), len(lines)))
        for start, text in lines:
            print("     @%6.3fs  %s" % (start, text[:60]))
        rep = dq.scan(mp4, prompt, seconds=rec.get("seconds"))
        print("   verdict:", rep.get("verdict"), "| reason:", rep.get("reason") or "-")
        for line in rep.get("lines") or []:
            print("     %s recall %.2f / precision %.2f  剧本「%s」" % (
                "OK " if line.get("ok") else "✗  ", line.get("recall", -1),
                line.get("precision", -1), (line.get("script") or "")[:40]))
        tail = rep.get("tail")
        if tail:
            print("     tail:", json.dumps(tail, ensure_ascii=False)[:220])
        print("   听到:", (rep.get("heard") or "")[:300])
        print("   summary:", dq.summary(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
