# -*- coding: utf-8 -*-
"""段尾那句剧本外的话，是真的说了还是 whisper 编的？—— 逐窗转写 + 人声带包络。

触发这件事的是 2026-12-05 seg_04 的一次真实核对：

    整段转写：太棒了不用娶没才礼还能白得一个孩子兄弟们以前结婚真的是为了发昏吗**是修车啊**
    尾窗(12.750--14.375s)：哈哈哈哈      extra_speech=false   verdict=clean

两句互相打脸：整段那遍在**结尾**多听了 4 个音节（precision 0.89 记录了它，但按设计
precision 不参与判决），尾窗那一遍却只听到笑。剧本里没有「是修车啊」，而段尾 1.625s
会被下一段**原样回放** —— 要是那真是话，成片里就会听到两遍，正是用户投诉的
「台词和脚本不一样」。所以现在必须回答：那两个判据的分歧是谁错了？

办法只有把时间轴钉住，两件事一起做：

  * **滑动窗转写**（1.2s 窗 / 0.4s  hop）：真的话会在多个重叠窗里**同一起点**出现；
    幻觉通常跟着窗边界漂，或者只在整段那遍出现（整段那遍能看到上文，短窗不能）。
  * **300--3400 Hz 带通包络**（20ms）：话总得有人声能量。若"是修车啊"落在的区间
    包络与相邻笑声一样低，那就是无中生有。

不改任何成片/交付文件（只往本工具旁边写一份 ``tail_words.json``）。跑法::

    PYTHONIOENCODING=utf-8 python_embeded/python.exe tools/tail_words.py seg_04 seg_02
    # 换会话：默认钉在 PROJECT_NAME_FIX3，量别的成片要指过去（2026-12-13 补上开关）
    MARQUEE_TAIL_RUN=".../h3_continuous/曹贼的性价比/v7" \\
        PYTHONIOENCODING=utf-8 python_embeded/python.exe tools/tail_words.py seg_02 seg_03
"""
import importlib.machinery
import importlib.util
import io
import json
import math
import os
import sys
import types

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import numpy as np  # noqa: E402

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
#: 量哪个会话的产物。``MARQUEE_TAIL_RUN`` 指过去即可（文档字符串早就写了这个开关，
#: 但 ``RUN`` 一直是硬编码的 —— 量 v7/v9 时改的是这份代码，2026-12-13 把开关补上）。
RUN = os.environ.get("MARQUEE_TAIL_RUN") or (
    r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous"
    r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
#: 模型的**本地目录**。`MARQUEE_DIALOGUE_QC_MODEL` 只写在启动器里，探针是另开的进程，
#: 不设就撞上 ``local_files_only=True`` 的 OSError —— 那会被报成"模型不可用"，
#: 而不是"没装"（dialogue_gate_real.py 同款处理）。
os.environ.setdefault("MARQUEE_DIALOGUE_QC_MODEL",
                      r"D:\ComfyUI_windows_portable\ComfyUI\models\whisper\whisper-small")
os.environ.setdefault("OMP_NUM_THREADS", "4")

_pkg = types.ModuleType("dqprobe35")
_pkg.__path__ = [os.path.join(PROJ, "marquee_director")]
sys.modules["dqprobe35"] = _pkg
_name = "dqprobe35.dialogue_qc"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PROJ, "marquee_director",
                                                              "dialogue_qc.py"))
dq = importlib.util.module_from_spec(importlib.util.spec_from_loader(_name, _ld))
sys.modules[_name] = dq
_ld.exec_module(dq)

WIN_S = 1.2
HOP_S = 0.4
FROM_S = 9.0
RATE = 16000


def envelope(mono):
    """20ms 粒度的「人声带能量 / 全带能量」两条曲线（绝对值就够看位置了）。"""
    from scipy.signal import butter, sosfiltfilt
    n = int(0.02 * RATE)
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=RATE, output="sos")
    band = sosfiltfilt(sos, mono.astype(np.float64))
    rows = []
    for i in range(0, len(mono) - n, n):
        seg = mono[i:i + n]
        rows.append((i / float(RATE),
                     float(np.sqrt(np.mean(band[i:i + n] ** 2))),
                     float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))))
    return rows


def bars(rows, lo, hi, scale=None):
    """把包络画成一行 ASCII，只为看"话有没有落在这一段"。"""
    peak = scale or max([r[2] for r in rows] or [1e-9]) or 1e-9
    out = []
    for t, _b, a in rows:
        if not (lo <= t < hi):
            continue
        level = int(round(12.0 * a / peak))
        out.append("#" * max(1, level) if a > peak * 0.02 else ".")
    return " ".join(out)


def main():
    segs = sys.argv[1:] or ["seg_04"]
    pair = dq._model()
    if pair is None:
        print("模型不可用：%s" % dq.unavailable_reason())
        return 1
    processor, model = pair
    man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    prompts = {r["file"][:-4]: r.get("prompt", "") for r in man["segments"]}
    script = {k: " / ".join(t for _s, t in dq.extract_lines(p))
              for k, p in prompts.items()}
    result = {}
    for seg in segs:
        path = os.path.join(RUN, seg + ".wav")
        if not os.path.exists(path):
            print("\n%s 未落盘" % seg)
            continue
        mono, _orig = dq._read_mono16(path)
        dur = len(mono) / float(RATE)
        print("\n======== %s  %.3fs  剧本：%s" % (seg, dur, script.get(seg, "?")))
        rows = envelope(mono)
        print("   包络 20ms（%.1fs→%.1fs）：%s" % (FROM_S, dur, bars(rows, FROM_S, dur)))
        print("   逐窗转写（窗 %.1fs / hop %.1fs，★=人声带 %.2f）:" % (WIN_S, HOP_S, 0.30))
        found = []
        t = FROM_S
        while t + 0.2 < dur:
            chunk = mono[int(t * RATE):int(min(dur, t + WIN_S) * RATE)]
            text, lp = dq._asr(processor, model, chunk)
            band = dq._voice_band_ratio(chunk)
            lex = dq.lexical_tail(text)
            extra = dq.tail_extra_speech(text, lp, band, 0.0, -1.0, 0.30)
            mark = "★" if (band == band and band >= 0.30) else " "
            print("     %6.2fs %s logp %6.2f 带 %5.3f  「%s」%s"
                  % (t, mark, lp, band, text, "  ← 判为剧本外台词" if extra else ""))
            if text:
                found.append({"t": round(t, 2), "text": text,
                              "logprob": round(lp, 3), "band": round(band, 3),
                              "extra": bool(extra)})
            t += HOP_S
        whole, whole_lp = dq._asr(processor, model, mono)
        print("   整段：「%s」 logp %.2f" % (whole, whole_lp))
        for start, line in dq.extract_lines(prompts.get(seg, "")):
            m = dq.similarity(line, whole)
            if m:
                print("   剧本对照 recall %.3f precision %.3f（缺/多 = %.3f）"
                      % (m["recall"], m["precision"], 1.0 - m["precision"]))
        result[seg] = {"dur": round(dur, 3), "windows": found, "whole": whole}
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tail_words.json")
    with io.open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    print("\n写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
