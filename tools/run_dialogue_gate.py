# -*- coding: utf-8 -*-
"""只读：对落盘的分段跑一遍语音内容质检（dialogue_qc.scan），不触发重渲。

用法：
  PYTHONIOENCODING=utf-8 python_embeded/python.exe tools/run_dialogue_gate.py

需要先让模型能被找到：
  MARQUEE_DIALOGUE_QC_MODEL=<本地 whisper-small 目录>
脚本会从 manifest.json 读每段的 prompt（与导演节点传给 scan 的同一份），
逐段打印 verdict / recall / 段尾人声。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, r"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_Marquee_Director")
from marquee_director import dialogue_qc  # noqa: E402

BASE = Path(r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
            r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME")


def main():
    print("model=%s available=%s reason=%s" % (
        dialogue_qc._model_id(), dialogue_qc.available(),
        dialogue_qc.unavailable_reason() or "-"))
    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf-8"))
    segs = manifest.get("segments") or []
    for seg in segs:
        index = seg.get("index")
        path = BASE / ("seg_%02d.mp4" % (int(index) + 1))
        prompt = seg.get("prompt") or ""
        report = dialogue_qc.scan(str(path), prompt, seconds=seg.get("seconds"))
        print("seg_%02d  %s" % (int(index) + 1, dialogue_qc.summary(report)))
        if report.get("heard"):
            print("     heard=%r" % report["heard"])
        for line in report.get("lines") or []:
            print("     script=%r  recall=%.2f  precision=%.2f  ok=%s" % (
                line.get("script"), line.get("recall", 0.0),
                line.get("precision", 0.0), line.get("ok")))
        tail = report.get("tail") or {}
        if tail:
            print("     tail=%r logp=%s band=%s recall=%s lexical=%r extra=%s" % (
                tail.get("text"), tail.get("avg_logprob"), tail.get("voice_band"),
                tail.get("script_recall"), tail.get("lexical"),
                tail.get("extra_speech")))
        if report.get("reason"):
            print("     reason=%s" % report["reason"])


if __name__ == "__main__":
    main()
