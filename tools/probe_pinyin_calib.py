# -*- coding: utf-8 -*-
"""校准：拼音级相似度在真实五段上的取值，用来定 dialogue_qc 的阈值。

用的是 2026-12-04 实测（tools/probe_asr_scores.py）拿到的 ASR 文本，逐段与剧本
台词比对。目的只有一个：**确认「同音字差异」不会把好段判成坏段**，同时
「整句说错 / 整句没说」仍然能被抓出来。

只读，不改项目文件。
"""
import re

from pypinyin import lazy_pinyin

CASES = [
    ("seg_01", "张三，我就问问……总惦记别人老婆，法律上得啥责？",
     "张三我就问问总惦记别人老婆法律上的啥子"),
    ("seg_02", "汝与曹贼何异？", "如雨草地才合意"),
    ("seg_03", "这叫资源优化配置！赔点钱十几万，比代孕划算多了！",
     "这叫资源优化配置赔点钱十几万太郁划算多了"),
    ("seg_04", "太棒了！不用娶，没彩礼，还能白得一个孩子？兄弟们，以前结婚真的是为了发昏吗？",
     "太棒了不用娶没才礼还能白得一个孩子兄弟们以前结婚真的是为了发婚吗"),
    ("seg_05", "记得找我也行，我是专业的。", "记得找我也行我是专业的着落场阴上"),
    # 反例：整句说错
    ("BAD-整句不同", "汝与曹贼何异？", "今天天气真不错我们出去走走"),
    ("BAD-整句没说", "汝与曹贼何异？", ""),
    ("BAD-多说一半", "记得找我也行，我是专业的。",
     "记得找我也行我是专业的另外我还想问一下这个价格能不能再便宜一点"),
]

_KEEP = re.compile(r"[一-鿿A-Za-z0-9]")


def norm(text):
    return "".join(_KEEP.findall(text or ""))


def syl(text):
    return lazy_pinyin(norm(text))


def edit(a, b):
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def metrics(script, heard):
    s, h = syl(script), syl(heard)
    if not s:
        return None
    if not h:
        return dict(recall=0.0, precision=0.0, sim=0.0, ns=len(s), nh=0)
    d = edit(s, h)
    # recall：剧本音节有多少在 heard 里按序出现（最长公共子序列口径更贴"念全了没"）
    lcs = _lcs(s, h)
    return dict(recall=lcs / float(len(s)),
                precision=lcs / float(len(h)),
                sim=max(0.0, 1.0 - d / float(max(len(s), len(h)))),
                ns=len(s), nh=len(h))


def _lcs(a, b):
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            m[i][j] = m[i - 1][j - 1] + 1 if x == y else max(m[i - 1][j], m[i][j - 1])
    return m[-1][-1]


def main():
    print("%-14s %5s %5s  %6s %6s %6s" % ("case", "剧本", "听到", "recall", "prec", "sim"))
    for name, script, heard in CASES:
        r = metrics(script, heard)
        if r is None:
            continue
        print("%-14s %5d %5d  %6.3f %6.3f %6.3f"
              % (name, r["ns"], r["nh"], r["recall"], r["precision"], r["sim"]))
    print()
    print("剧本音节: " + " ".join(syl(CASES[1][1])))
    print("听到音节: " + " ".join(syl(CASES[1][2])))


if __name__ == "__main__":
    main()
