# -*- coding: utf-8 -*-
"""2026-12-04：装完 rapidocr-onnxruntime 后，验证防字幕质检**真跑**（只读，不改盘上文件）。

跑法：
  PYTHONIOENCODING=utf-8 python_embeded/python.exe tools/verify_ocr_install.py
"""
import os
import sys
import time
import glob

ROOT = r"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_Marquee_Director"
sys.path.insert(0, ROOT)

from marquee_director import subtitle_qc as sq          # noqa: E402

print("== 1. 探针 ==")
t0 = time.time()
ok = sq.available()
print(f"available() -> {ok}   (建实例耗时 {time.time() - t0:.2f}s)")
print("max_attempts() ->", sq.max_attempts(), " step() ->", sq._step())
print("warn 通道存在:", hasattr(sq, "warn"))

print("\n== 2. 缓存复用（available 第二次不再重建） ==")
t1 = time.time()
again = sq.available()
print(f"available() -> {again}   ({time.time() - t1:.3f}s，应远小于首次)")

print("\n== 3. 单帧直测：已知烧字帧 ==")
import cv2                                             # noqa: E402
png = os.path.join(os.path.dirname(__file__), "_seg02_f060_verify.png")
if os.path.exists(png):
    img = cv2.imread(png)
    h, w = img.shape[:2]
    band = img[int(h * (1.0 - sq._BAND)):h, 0:w]
    ocr = sq._ocr()
    res, _ = ocr(band)
    print(f"帧 {w}x{h}，底部带占比 {sq._BAND} 的 OCR 原始返回：")
    if res:
        for r in res:
            print("   box_y≈%.2f  text=%r conf=%s" % (
                min(p[1] for p in r[0]) / band.shape[0] + (1 - sq._BAND),
                str(r[1]), round(float(r[2]), 3)))
        txt = "".join(str(r[1]) for r in res).strip()
        conf = min(float(r[2]) for r in res)
        print(f"   拼句={txt!r} min_conf={conf:.3f} 门槛 conf>={sq._MIN_CONF} "
              f"len>={sq._MIN_LEN} -> {'**会被判烧字**' if (conf >= sq._MIN_CONF and len(txt) >= sq._MIN_LEN) else '不会命中'}")
    else:
        print("   无命中（该帧字幕可能不在底部带内）")
else:
    print("   跳过：找不到", png)

print("\n== 4. 全段 scan()：盘上真实成片 ==")
base = r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME"
for p in sorted(glob.glob(os.path.join(base, "seg_0*.mp4"))):
    t = time.time()
    hits = sq.scan(p)
    print(f"{os.path.basename(p):14s} {time.time() - t:5.1f}s  命中 {len(hits)}  {hits}")
