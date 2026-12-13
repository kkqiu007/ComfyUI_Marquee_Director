# -*- coding: utf-8 -*-
"""剧本外的"尾巴话"到底能不能单独判出来 —— 逐段量 LCS 之后的未匹配连段。

2026-12-05 seg_04 的真实核对暴露了一个设计空洞：

    整段听到：太棒了不用娶没才礼还能白得一个孩子兄弟们以前结婚真的是为了发昏吗**是修车啊**
    门判定：clean（recall 1.00 / precision 0.89，段尾 1.625s 只听到笑）

「是修车啊」是**剧本外的一句话**，可它不在段尾 1.625s 里（滑动窗把它定位在
10.2--11.6s），所以 ``tail_extra_speech`` 看不见；而 precision 早就被实测否掉了
（好段最低 0.688、坏例 0.355，中间没有缝）—— 于是这句多出来的话在判决里**没有任何分量**。
用户投诉的"台词和脚本不一样"要的正是这类。

这里先不谈要不要据此重渲，先量清一件事：**未匹配的音节是不是"连在结尾的一大段"**。
如果好段的多余音节都是散的（同音字误听、拟声），坏段是"结尾连续 3--4 个"，那就有缝；
如果好段结尾也常挂着一串，那这个规则会误杀，只能报不能判。

口径：拼音音节级 LCS（与 ``dialogue_qc.similarity`` 同一套音节化），
返回听到的音节里所有**未被剧本匹配**的连段（长度、文本、在整段里的相对位置）。

只读，不改项目文件。跑法::

    PYTHONIOENCODING=utf-8 python tools/trailing_extra.py seg_01 seg_02 seg_03 seg_04
"""
import importlib.machinery
import importlib.util
import io
import json
import os
import sys
import types

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous"
       r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
os.environ.setdefault("MARQUEE_DIALOGUE_QC_MODEL",
                      r"D:\ComfyUI_windows_portable\ComfyUI\models\whisper\whisper-small")
os.environ.setdefault("OMP_NUM_THREADS", "4")

_pkg = types.ModuleType("dqprobe36")
_pkg.__path__ = [os.path.join(PROJ, "marquee_director")]
sys.modules["dqprobe36"] = _pkg
_name = "dqprobe36.dialogue_qc"
_ld = importlib.machinery.SourceFileLoader(
    _name, os.path.join(PROJ, "marquee_director", "dialogue_qc.py"))
dq = importlib.util.module_from_spec(importlib.util.spec_from_loader(_name, _ld))
sys.modules[_name] = dq
_ld.exec_module(dq)


def lcs_matches(a, b):
    """返回 [(i, j), ...] —— a 的第 i 项与 b 的第 j 项在一条最长公共子序列上匹配。

    与 ``dialogue_qc._lcs`` 同口径（只要长度时不用回溯），这里要多知道**是谁匹配了谁**，
    才能把没被匹配的听到的音节挑出来。
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    out = []
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.append((i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def runs(items, total):
    """把"听到的音节里没被匹配的那些"压成连段 [(起始下标, 长度), ...]。"""
    out = []
    k = 0
    while k < total:
        if k in items:
            k += 1
            continue
        j = k
        while j < total and j not in items:
            j += 1
        out.append((k, j - k))
        k = j
    return out


def main():
    segs = sys.argv[1:] or ["seg_01", "seg_02", "seg_03", "seg_04"]
    pair = dq._model()
    if pair is None:
        print("模型不可用：%s" % dq.unavailable_reason())
        return 1
    processor, model = pair
    man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    prompts = {r["file"][:-4]: r.get("prompt", "") for r in man["segments"]}
    rows = []
    for seg in segs:
        path = os.path.join(RUN, seg + ".wav")
        if not os.path.exists(path):
            print("\n%s 未落盘" % seg)
            continue
        lines = dq.extract_lines(prompts.get(seg, ""))
        script = "".join(t for _s, t in lines)
        mono, _orig = dq._read_mono16(path)
        heard, lp = dq._asr(processor, model, mono)
        s = dq._syllables(script)
        h = dq._syllables(heard)
        matched = {j for _i, j in lcs_matches(s, h)}
        free = runs(matched, len(h))
        tail_run = [r for r in free if r[0] + r[1] == len(h)]
        tail_len = tail_run[0][1] if tail_run else 0
        print("\n======== %s  剧本 %d 音节 / 听到 %d 音节" % (seg, len(s), len(h)))
        print("   听到：%s" % heard)
        m = dq.similarity(script, heard)
        print("   recall %.3f precision %.3f" % (m["recall"], m["precision"]))
        print("   未匹配连段（起点,长度）：%s" % [(a, b) for a, b in free])
        for a, b in free:
            print("      @%2d/%2d 长%d  「%s」%s" % (
                a, len(h), b, "".join(h[a:a + b]),
                "   ← 结尾尾巴" if a + b == len(h) else ""))
        rows.append({"seg": seg, "heard": heard, "recall": round(m["recall"], 3),
                     "precision": round(m["precision"], 3),
                     "tail_run": tail_len,
                     "tail_text": "".join(h[len(h) - tail_len:]) if tail_len else "",
                     "runs": [[a, b] for a, b in free]})
    print("\n==== 汇总（要的那条缝：好段尾巴短、坏段尾巴长）====")
    for r in rows:
        print("   %s  尾巴 %d 音节「%s」  recall %.3f precision %.3f  连段 %s" % (
            r["seg"], r["tail_run"], r["tail_text"], r["recall"], r["precision"],
            r["runs"]))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "trailing_extra.json")
    with io.open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print("\n写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
