# -*- coding: utf-8 -*-
"""**逐帧对齐**比"成片 vs 源段"的块边界能量 —— 去掉 `blockiness.py` 的内容混淆。

`blockiness.py` 第一版拿了 seg_03/seg_05 的**全部帧**去对成片的**前 400 帧**（= seg_01
+ seg_02 的内容），于是"成片比方更方"这个读数根本分不清是编码还是内容。本轮改成：
按 manifest 的映射（段 1 全留，段 i>1 丢前 39 帧回放窗）把两边**同一批画面**对齐，
再逐段比。映射验算过：294 + (192−39) + (345−39) + (345−39) + (243−39) = 1263 = 成片帧数，
段起点 294/447/753/1059 = `check_joins` 报的切点。

已知答案对照（`blockiness.py` 里已跑过，这里复述以免只看本轮数字的人误读）：把同一批
内存帧再编一代，crf10 与 crf14 的 8px 纵向比值相对零代只动 ±0.02 以内，**crf20 反而降**
（1.2524 → 1.1193）—— 因为 x264 的环路 deblock 滤波就是专门抹 8×8 边界的，码率一低它
更用力、细节也一起没了。所以这个指标**测不出编码器造的新方块**，它测的是**内容里本来就
有的周期结构**。这一条决定了本探针的结论只能往"源头有没有网格"上写，不能往"编码压坏"上写。
"""
import json
import os
import sys

import av
import numpy as np

RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
      u"曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
FILM = os.path.join(RUN, "PROJECT_NAME_FIX3.mp4")
PERIODS = (4, 8, 16, 32)


def ratios(path, drop=0):
    """每帧一组比值：[(h_p, v_p) for p in PERIODS]。`drop` 个帧不参与（回放窗）。"""
    out = []
    with av.open(path) as c:
        st = c.streams.video[0]
        for i, f in enumerate(c.decode(st)):
            if i < drop:
                continue
            y = f.to_ndarray(format="gray").astype(np.float64)
            row = []
            for p in PERIODS:
                for ax in (1, 0):
                    d = np.abs(np.diff(y, axis=ax))
                    idx = np.arange(1, d.shape[ax])
                    edge = (idx % p) == 0
                    e = d.take(np.nonzero(edge)[0], axis=ax).mean()
                    q = d.take(np.nonzero(~edge)[0], axis=ax).mean()
                    row.append(float(e / max(q, 1e-9)))
            out.append(row)
    return np.asarray(out, dtype=np.float64)


def main():
    man = json.load(open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    segs = man["segments"]
    film = ratios(FILM)
    print("成片帧 %d" % len(film))
    names = ["4px横", "4px纵", "8px横", "8px纵", "16px横", "16px纵", "32px横", "32px纵"]
    print("列顺序：%s" % "  ".join(names))
    for j, s in enumerate(segs):
        handoff = int(s["handoff"]) if j else 0
        src = ratios(os.path.join(RUN, s["file"]), drop=handoff)
        start = sum(int(segs[k]["length"]) - (int(segs[k]["handoff"]) if k else 0)
                    for k in range(j))
        f = film[start:start + len(src)]
        if len(f) != len(src):
            print("!! %s 对齐失败：段 %d 帧 / 成片 %d 帧" % (s["file"], len(src), len(f)))
            continue
        def med(a):
            return "  ".join("%8.4f" % x for x in np.median(a, axis=0))
        print("%s 源段 %s" % (s["file"], med(src)))
        print("%s 成片 %s   Δ %s" % (" " * len(s["file"]), med(f),
              "  ".join("%+7.4f" % x for x in np.median(f, axis=0)
                        - np.median(src, axis=0))))
        # 同一批画面、同一套指标：逐帧配对的差值中位数（成片减源段）
        dif = np.median(f - src, axis=0)
        print("%s 配对差中位 %s" % (" " * len(s["file"]),
              "  ".join("%+7.4f" % x for x in dif)))
    print()
    print("全片成片侧：中位 %s" % "  ".join(
        "%8.4f" % x for x in np.median(film, axis=0)))
    print("            p95  %s" % "  ".join(
        "%8.4f" % x for x in np.percentile(film, 95, axis=0)))
    print("            最大 %s" % "  ".join(
        "%8.4f" % x for x in film.max(axis=0)))
    worst = int(np.argmax(film[:, 3]))
    print("8px 纵向最差帧 #%d（值 %.4f，全片中位 %.4f）" % (
        worst, film[worst, 3], np.median(film[:, 3])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
