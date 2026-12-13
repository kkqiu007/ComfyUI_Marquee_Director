# -*- coding: utf-8 -*-
"""成片的**结构完整性**：帧数、PTS、逐像素重复、纯色帧、音画时长。

§20 在**分段文件**上量过这五样（294/192/345 帧全过：无黑帧、无重复、PTS 单调）。
拼接这一步是新引入的：它要解码、丢段首回放窗、重排 PTS、再编一次 —— 所以那五样必须
在成片上重量一遍，不能拿分段的结论顶。"画面崩了"如果发生在 join，只可能在这里现形。

判据都是"有没有"，不是"好不好"：
  * 帧数 == manifest 之和 −(段数−1)×handoff
  * PTS 严格单调、无 0 时长帧
  * 逐像素完全相同的相邻帧（重复帧）—— 冻结/卡帧的直接证据
  * 整幅纯色（std<1.0 且 |Δ|==0）—— 花屏最常见的形状
  * 音视频两条流的时长差
"""
import json
import os
import sys

import av
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marquee_director.core import join_plan   # noqa: E402

RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       u"曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
FILM = os.path.join(RUN, "PROJECT_NAME_FIX3.mp4")


def main():
    man = json.load(open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
    segs = man["segments"]
    # ★ 帧数走 core.join_plan（拼接用的同一份）：以前这里写的是
    #   "帧和 - (段数-1) × 第一段 handoff"，等于假设**每道接缝裁一样多**、且
    #   不算 hard_cut 段。换一条逐镜尾巴不等的链，期望值当场算错。
    expect = join_plan.film_frame_count(segs)
    drops = [join_plan.seam_skip(segs, i) for i in range(len(segs))]
    print("manifest: %d 段, 帧和 %d, 各接缝裁 %s → 期望成片 %d 帧（实测帧数在下面）"
          % (len(segs), sum(int(s["length"]) for s in segs), drops, expect))
    n = 0
    prev = None
    dup = []
    flat = []
    bad_pts = []
    last_pts = None
    zeros = 0
    lumas = []
    with av.open(FILM) as c:
        v = c.streams.video[0]
        a = c.streams.audio[0] if c.streams.audio else None
        vd = float(v.duration * v.time_base) if v.duration else None
        ad = float(a.duration * a.time_base) if (a and a.duration) else None
        print("视频流时长 %s s  音频流时长 %s s  差 %s" % (
            None if vd is None else round(vd, 4),
            None if ad is None else round(ad, 4),
            "n/a" if vd is None or ad is None else round(abs(vd - ad), 4)))
        for f in c.decode(v):
            pts = f.pts
            if pts is None:
                bad_pts.append([n, "None"])
            elif last_pts is not None:
                if pts <= last_pts:
                    bad_pts.append([n, "%s <= %s" % (pts, last_pts)])
                d = pts - (last_pts if last_pts is not None else pts)
                if d and float(d * v.time_base) <= 0:
                    zeros += 1
            if pts is not None:
                last_pts = pts
            y = f.to_ndarray(format="gray").astype(np.float64)
            lumas.append(float(y.mean()))
            if float(y.std()) < 1.0:
                flat.append(n)
            if prev is not None and np.array_equal(y, prev):
                dup.append(n)
            prev = y
            n += 1
    lum = np.asarray(lumas)
    print("实测帧数 %d（期望 %d，%s）" % (n, expect, "一致" if n == expect else "不一致"))
    print("PTS 非单调/缺失 %d 处%s" % (len(bad_pts),
          ("  前 8：%s" % bad_pts[:8]) if bad_pts else ""))
    print("0 时长帧 %d 处" % zeros)
    print("逐像素重复的相邻帧 %d 处%s" % (len(dup),
          ("  帧号：%s" % dup[:12]) if dup else ""))
    print("整幅纯色帧 %d 处%s" % (len(flat), ("  帧号：%s" % flat[:12]) if flat else ""))
    print("亮度：中位 %.2f  最小 %.2f（帧 %d）  最大 %.2f（帧 %d）"
          % (float(np.median(lum)), float(lum.min()), int(lum.argmin()),
             float(lum.max()), int(lum.argmax())))
    dark = [i for i, x in enumerate(lum) if x < 8.0]
    print("近黑帧（均值 <8）%d 处%s" % (len(dark),
          ("  帧号：%s…（片尾淡出？）" % dark[:10]) if dark else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
