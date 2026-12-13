# -*- coding: utf-8 -*-
"""拿**真要上线的** ``dialogue_qc.extra_runs`` 重跑本轮四段真实转写，看门槛卡得对不对。

``tools/trailing_extra.py`` 先用探针自己的 LCS 回溯量出「好段最长连段 1 音节 /
seg_04 多说 4 音节」，然后我才把这条判据写进 ``dialogue_qc``。这一步是**反向核对**：
用线上函数、线上音节化、线上拟声剥离，把同样的四段转写再判一遍。如果两边不一致，
说明我往模块里搬的时候改了口径（最常见的两种：忘了剥拟声、或把"结尾连段"写成了
"任何连段"）。

不重跑 whisper：转写文本已经存在 ``qc/trailing_extra.json``，``extra_runs`` 是纯文本函数。
整段 logprob 只有 seg_04 单独量过（``qc/tail_words_seg04.stdout.txt``：−0.16），
所以这里把它当常量补上，判决链路的 logprob 门单独用控制用例验。

只读，不改项目文件。
"""
import importlib.machinery
import importlib.util
import io
import json
import os
import sys
import types

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous"
       r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
os.environ.setdefault("MARQUEE_DIALOGUE_QC_MODEL",
                      r"D:\ComfyUI_windows_portable\ComfyUI\models\whisper\whisper-small")

_pkg = types.ModuleType("dqprobe37")
_pkg.__path__ = [os.path.join(PROJ, "marquee_director")]
sys.modules["dqprobe37"] = _pkg
_name = "dqprobe37.dialogue_qc"
_ld = importlib.machinery.SourceFileLoader(
    _name, os.path.join(PROJ, "marquee_director", "dialogue_qc.py"))
dq = importlib.util.module_from_spec(importlib.util.spec_from_loader(_name, _ld))
sys.modules[_name] = dq
_ld.exec_module(dq)

#: seg_04 整段转写的逐 token 平均 logprob（``tools/tail_words.py`` 实测量）。
LOGP = {"seg_04": -0.16}


def controls():
    """已知答案对照：每条都指定"应该判成什么"，跑错就报出来。

    基准剧本 ``今天天气不错我们去逛街``（11 音节），听到的文本一律按 seg_04 那种
    样子写：同音字随便换（拼音一致就不算多说），多余的话才是要抓的东西。
    """
    base = "今天天气不错我们去逛街"
    cases = [
        ("逐字一致", base, base, False),
        ("同音字散着错 4 处", "今天天汽不错我门去逛接", base, False),
        ("结尾多说 4 音节", base, base + "是修车啊", True),
        ("中间多说 4 音节", base, "今天天汽是修车啊不错我门去逛接", True),
        ("结尾是笑声", base, base + "哈哈哈哈哈哈", False),
        ("剧本漏说大半", base, "今天天气", False),
        ("只多 2 音节", base, base + "走走", False),
    ]
    bad = []
    for name, scr, heard, want in cases:
        r = dq.extra_runs(scr, heard, min_run=3)
        mark = "OK " if bool(r["flagged"]) == want else "★ 不符"
        if bool(r["flagged"]) != want:
            bad.append(name)
        print("  %s %-14s flagged=%-5s 最长连段 %d（剥拟声 %d）%r  recall %s  %s" % (
            mark, name, r["flagged"], r["longest"], r["longest_lexical"],
            r["text"], r["recall"], r["why"]))
    off = dq.extra_runs(base, base + "是修车啊", min_run=0)
    print("  %s %-14s flagged=%-5s %s" % (
        "OK " if not off["flagged"] else "★ 不符", "门槛关掉", off["flagged"],
        off["why"]))
    if off["flagged"]:
        bad.append("min_run=0 应当关掉这条判决")
    return bad


def main():
    print("======== 已知答案对照（判据自己得先是对的东西）")
    bad = controls()
    man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    prompts = {r["file"][:-4]: r.get("prompt", "") for r in man["segments"]}
    rows = json.load(io.open(os.path.join(HERE, "trailing_extra.json"),
                            encoding="utf-8"))
    print("\n======== 真实四段（线上 extra_runs）")
    out = []
    for row in rows:
        seg = row["seg"]
        script = "".join(t for _s, t in dq.extract_lines(prompts.get(seg, "")))
        r = dq.extra_runs(script, row["heard"], min_run=3)
        lp = LOGP.get(seg)
        verdict = "mismatch" if (r["flagged"] and lp is not None
                                 and lp >= -1.0) else "clean"
        print("  %s  尾巴连段 %d（探针 %d）  最长 %d（剥拟声 %d）%r  recall %s  "
              "logp %s → %s  %s" % (
                  seg, row["tail_run"], r["longest"], r["longest"],
                  r["longest_lexical"], r["text"], r["recall"],
                  "%.2f" % lp if lp is not None else "未量", verdict, r["why"]))
        out.append({"seg": seg, "probe_tail": row["tail_run"],
                    "longest": r["longest"], "lexical": r["longest_lexical"],
                    "text": r["text"], "recall": r["recall"],
                    "count": r["count"], "flagged": r["flagged"],
                    "why": r["why"], "verdict_would_be": verdict})
    with io.open(os.path.join(HERE, "extra_runs_real.json"), "w",
                 encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("\n写入 qc/extra_runs_real.json")
    if bad:
        print("★ 对照失败：%s" % ", ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
