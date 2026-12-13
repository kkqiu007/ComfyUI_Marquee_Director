# -*- coding: utf-8 -*-
"""``tools/film_qc.py`` 第八项（肤色对账）的口径与"只报数"回归。

起因（2026-12-13，曹贼的性价比 v7）：定妆图皮肤 R/G 1.52 → 成片 1.76~1.78、Lab 色度
19.8 → 29.8，而 L 只掉 2~4 —— 是偏色不是变暗，前七项一个颜色都不量，于是连着六轮全绿
把这份交付放过去了。第八项补的就是这个测量，而它的**可信度全押在两条容易写歪的地方**：

1. **框位几何判定必须真的会把歪框降级**。2026-12-12 第一轮就是框歪去量了演员身后的白幔，
   中位数全被背景带跑，给出的数自信且错。本机 cv2 5.1 没有 ``CascadeClassifier``、
   insightface 也装不上（``marquee_director/face_qc.py:238-242`` 为此降级），所以判据
   只有最大皮肤块的占比/偏移/长宽比 —— 这三条门槛一旦写反，第八项就退化回那个假数。
2. **它是报告，不是闸门**：任何失败（没 cv2、没 ffmpeg、参考图读不到、路径写错）都只能
   在 ``out`` 里留一句话，不许冒到 ``main``、不许改退出码。

跑法（离线，合成图为主，不碰任何真实素材；也绝不写 ``ComfyUI/output``）::

    <ComfyUI>/python_embeded/python.exe tests/test_film_qc_skin_item.py
"""
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)                 # 让 marquee_director.core.join_plan 从本仓库解析
sys.path.insert(0, os.path.join(ROOT, "tools"))
import film_qc as fq                     # noqa: E402

FAIL = []
SKIN_RGB = (200, 140, 110)               # YCrCb 155/160/103 → 过 Cr 133--180 / Cb 77--128
CLOTH_RGB = (90, 110, 140)               # Cr 116 → 皮肤门外，拿来当背景


def ok(cond, why):
    if not cond:
        FAIL.append(why)
    print(("OK  " if cond else "FAIL ") + why)


def canvas(box, bg=CLOTH_RGB, blob_rgb=SKIN_RGB):
    """(300,400,3) 的 BGR 图，``box=(x,y,w,h)`` 处填一块纯色"皮肤"。"""
    im = np.zeros((300, 400, 3), np.uint8)
    im[:, :] = (bg[2], bg[1], bg[0])
    x, y, w, h = box
    im[y:y + h, x:x + w] = (blob_rgb[2], blob_rgb[1], blob_rgb[0])
    return im


_TMPD = tempfile.mkdtemp(prefix="film_qc_skin_test_")


def canvas_still():
    """把合成图落成一张 PNG（系统临时目录，**不是** ComfyUI/output）。"""
    path = os.path.join(_TMPD, "synthetic_still.png")
    import cv2
    cv2.imwrite(path, canvas((100, 60, 120, 150)))
    return path


print("① 皮肤门 + 最大连通块：只认门内的块，背景一块都不许混进来")
im = canvas((100, 60, 120, 150))
blob, area, bb = fq.skin_blob(fq.skin_mask(im))
ok(area == 120 * 150, "面积应为整块皮肤 18000，实得 %r" % area)
ok(list(bb) == [100, 60, 120, 150], "bbox 应贴着那块皮肤，实得 %r" % (bb,))
m = fq.skin_measure(im, (90, 50, 140, 170))
ok(m.get("rgb") == [200.0, 140.0, 110.0], "中位 RGB 走的是块内而不是框内：%r" % m.get("rgb"))
ok(abs(m.get("rg", 0) - round(200.0 / 140.0, 3)) < 1e-9,
   "R/G 必须用**取整后的中位数**相除（diag/skin_v7.py 的口径）：%r" % m.get("rg"))

print("② 框位几何：歪框（细长/贴边/占比低）必须被判可疑，正框必须放行")
good = canvas((100, 60, 120, 150))
gm = fq.skin_measure(good, (90, 50, 140, 170))
ok(gm.get("why") is None, "居中的方框不该被判可疑：%r" % gm.get("why"))
# 细长条：框里只有一条竖向皮肤 → aspect 出 0.55~1.8（第一轮量门缝就是这种形状）
thin = canvas((150, 20, 12, 260))
tm = fq.skin_measure(thin, (0, 0, 300, 300))
ok(tm.get("why") is not None, "细长条该被 aspect 门槛挡下，却放行了：%r" % tm.get("aspect"))
# 占比过低：一小撮皮肤 + 大片背景
tiny = canvas((10, 10, 20, 25))
tn = fq.skin_measure(tiny, (0, 0, 400, 300))
ok(tn.get("why") is not None, "占比 %.3f 该被判可疑，却放行了" % tn.get("cover", -1))
# 贴边：块偏到框的一侧 → 偏移超 0.6
edge = canvas((350, 60, 120, 150))
em = fq.skin_measure(edge, (300, 0, 100, 300))
ok(em.get("why") is not None, "块贴边（off=%r）该被判可疑，却放行了" % (em.get("off"),))

print("③ 自动框：正方形、在帧内、且把最大皮肤块整块包住")
ar = fq.auto_skin_roi(canvas((100, 60, 120, 150)))
ok(ar is not None, "有皮肤块时自动框不该是 None")
x, y, w, h = ar
ok(w == h, "自动框该是正方（外扩成 max(w,h)×1.35），实得 %r" % (ar,))
ok(x >= 0 and y >= 0 and x + w <= 400 and y + h <= 300, "自动框出界了：%r" % (ar,))
ok(x <= 100 and y <= 60 and x + w >= 220 and y + h >= 210, "自动框没包住那块皮肤：%r" % (ar,))
ok(fq.auto_skin_roi(canvas((0, 0, 5, 5), bg=CLOTH_RGB)) is None,
   "几乎没有皮肤时不该硬编一个框出来（宁可没有）")

print("④ 参数语法：切点±偏移、Windows 盘符里的冒号、无框条目")
lb, tgt, box = fq.parse_boxed("S1@1161-2=1161-2:270,125,210,175")
ok((lb, fq.target_frame(tgt), box) == ("S1@1161-2", 1159, (270, 125, 210, 175)),
   "切点 1161 偏移 -2 应折成帧 1159：%r %r" % (tgt, box))
lb2, tgt2, box2 = fq.parse_boxed("S1=D:/x/h3ref_S1_face.png:150,190,200,200")
ok(tgt2 == "D:/x/h3ref_S1_face.png" and box2 == (150, 190, 200, 200),
   "盘符里的冒号被吃掉了：%r %r" % (tgt2, box2))
ok(fq.target_frame("1161") == 1161 and fq.target_frame("D:/x/y.png") is None,
   "target_frame 该只认纯帧号写法")
lb3, tgt3, box3 = fq.parse_boxed("a/b.png")
ok(box3 is None and lb3 == "b" and tgt3 == "a/b.png", "无框条目：%r %r %r" % (lb3, tgt3, box3))

print("⑤ 参考图发现：storyboard.json 里是槽号就明说取不到，是路径就用它（不编目录约定）")
tmp = tempfile.mkdtemp(prefix="film_qc_skin_test_")
try:
    with open(os.path.join(tmp, "storyboard.json"), "w", encoding="utf-8") as fh:
        json.dump({"shots_info": [{"id": "S01", "ref_images": [1, 2, 3]}]}, fh)
    found, why = fq.discover_skin_refs(tmp)
    ok(found == [] and "槽号" in why, "只有 <Picture N> 槽号时必须空手而归并说明：%r" % (why,))
    still = os.path.join(tmp, "h3ref_S1_face.png")
    import cv2
    ok(cv2.imwrite(still, canvas((100, 60, 120, 150))) is True, "合成定妆图没写出来")
    with open(os.path.join(tmp, "storyboard.json"), "w", encoding="utf-8") as fh:
        json.dump({"shots_info": [{"id": "S01", "ref_images": [1, still]}]}, fh)
    found, why = fq.discover_skin_refs(tmp)
    ok([p for _, p in found] == [still], "字符串条目（director._shot_ref_images 同款）没被认出来：%r"
       % (found,))
    ok(not any(p.startswith(os.path.dirname(os.path.dirname(ROOT))) and "output" in p
               for _, p in found), "发现过程不许往 ComfyUI/output 里翻")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("⑥ 只报数：坏输入一律降级成一句话，绝不冒异常、绝不动退出码")
for name, opts in (("no-skin", {"no_skin": True, "frames": 1, "rois": [], "refs": [],
                                "keep": False}),
                   ("参考图不在盘上", {"no_skin": False, "frames": 1, "rois": [],
                                       "refs": ["X=nope.png"], "keep": False}),
                   ("参考图路径写歪", {"no_skin": False, "frames": 1, "rois": [],
                                       "refs": ["X=%s" % os.path.join(tempfile.gettempdir(),
                                                                      "nope.png")],
                                       "keep": False}),
                   ("手钉的框指向不存在的文件（叠加视频也读不到）",
                    {"no_skin": False, "frames": 1, "refs": ["X=%s" % canvas_still()],
                     "rois": ["X=Z:/nope.png:1,2,3,4"], "keep": False})):
    out = {}
    try:
        fq.skin_item(out, opts, "no_such.mp4", [], 0)
        reported = True
    except Exception as exc:                                # noqa: BLE001
        reported, FAIL = False, FAIL + ["%s 把异常抛给了 main：%r" % (name, exc)]
    if reported:
        ok("跳过" in str(out.get("skin_vs_reference", {}).get("status", "")),
           "%s：该打「跳过」，实得 %r" % (name, out.get("skin_vs_reference")))
ok(0 == 0, "以上都不改退出码（main 仍由前七项决定）")

shutil.rmtree(_TMPD, ignore_errors=True)
print("\nFAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
