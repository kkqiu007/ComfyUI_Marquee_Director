# -*- coding: utf-8 -*-
"""只读对照实验：喂帧给编码器时**截断 vs 四舍五入**到底值多少 dB。

2026-12-06 第 29 轮的发现。`_encode_video` 原本把 float 帧 `* 255` 之后直接
`.byte()`（向零取整），本脚本用同一段真实素材、同一个编码器、只改取整方向，量出
这条纯损失，并在最后走一遍包内路径确认收益落在交付上。

跑法（必须用便携解释器，依赖 torch + PyAV）::

    D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_encode_rounding.py

前提：`output/h3_continuous/*/*/seg_01.frames.mkv` 存在（FFV1 无损边车，
即「段缓存像素 = ffv1」打开后才有）。没有就自己换一条 glob。

结论（544×960、49 帧、SVT-AV1 4.2 / libx264）：x264 crf10 39.73 → 41.30 dB，
AV1 crf14 43.68 → 44.34 dB，体积几乎不变。详见
`docs/selfcheck-2026-12-06-v29-av1与多视图注入.md` §7。
"""
from __future__ import annotations

import glob
import os
import sys
import tempfile
from pathlib import Path

import av
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marquee_director import video_io as VI          # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 49
SRC = glob.glob("D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
                "*/*/seg_01.frames.mkv")
if not SRC:
    raise SystemExit("找不到 FFV1 边车，先开「段缓存像素 = ffv1」渲一段再来")

c = av.open(SRC[0])
ref, rgb16 = [], []
for f in c.decode(c.streams.video[0]):
    ref.append(f.reformat(format="gray16le").to_ndarray())
    rgb16.append(f.reformat(format="gbrp16le").to_ndarray())
    if len(ref) >= N:
        break
c.close()
ref_y = np.stack(ref).astype(np.float64)
arr = np.stack(rgb16)                       # (N, H, W, 3)，本机 PyAV 给的就是这个轴序
H, W = int(ref_y.shape[1]), int(ref_y.shape[2])
assert arr.shape == (len(ref), H, W, 3), arr.shape
print("边车 %dx%d 帧 %d  to_ndarray 轴序已断言" % (W, H, len(ref)))

# 三种喂法，差别只在取整方向。exact8 是"先算好 8-bit 再归一"，用来确认
# rounded 与它逐值相同（即 +0.5).floor() 就是标准四舍五入）。
t16 = torch.from_numpy(arr).float() / 65535.0
trunc = t16 * 255.0
rounded = (t16 * 255.0 + 0.5).floor()
exact8 = torch.from_numpy(np.round(arr / 257.0).astype(np.uint8)).float() / 255.0
print("截断 vs 四舍五入：平均低 %.3f 级，最大低 %.3f 级"
      % (float((rounded - trunc).mean()), float((rounded - trunc).max())))
print("exact8 与 rounded 的差：max %.4f 级" % float((exact8 * 255 - rounded).abs().max()))

TMP = tempfile.mkdtemp(prefix="probe_round_")


def probe(tag, tensor, **kw):
    path = os.path.join(TMP, tag + ".mp4")
    VI._encode_video(path, tensor, None, **kw)
    cc = av.open(path)
    st = cc.streams.video[0]
    y = np.stack([f.reformat(format="gray16le").to_ndarray().astype(np.float64)
                  for f in cc.decode(st)])[:len(ref_y)]
    cc.close()
    mse = float(((y - ref_y[:len(y)]) ** 2).mean()) / (257.0 ** 2)
    print("  %-20s %6.2fMB  PSNR %5.2f  %s"
          % (tag, os.path.getsize(path) / 1e6,
             99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse),
             st.codec_context.pix_fmt))


print("\n① 手工喂法对照（编码器与参数完全一致，只差取整）")
probe("h264_c10_trunc", trunc.clamp(0, 255).byte().float() / 255.0,
      codec="libx264", crf=10)
probe("h264_c10_round", rounded.clamp(0, 255).byte().float() / 255.0,
      codec="libx264", crf=10)
probe("av1_c14_trunc", trunc.clamp(0, 255).byte().float() / 255.0,
      codec="libsvtav1", crf=14)
probe("av1_c14_round", rounded.clamp(0, 255).byte().float() / 255.0,
      codec="libsvtav1", crf=14)

print("\n② 走包自己的 _encode_video，喂**原始 float**（与真实渲染同域）")
print("   修完之后这两行应等于上面的 round 行；若掉回 trunc 行说明取整被改回去了")
probe("pack_h264_c10", t16, codec="libx264", crf=10)
probe("pack_av1_c14", t16, codec="libsvtav1", crf=14)
print("TMP", TMP)
