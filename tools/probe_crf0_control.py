# -*- coding: utf-8 -*-
"""只读对照实验：暗部亮度平移到底是**码率控**还是 **8-bit 往返量化**？（CRF 0 控制组）

同一批真实帧，走包自己的 `_encode_video`，只换编码器与 CRF，按**参考亮度分箱**报
「编码 − 参考」的平均级差。CRF 0 是控制组：给定 YUV 输入后 x264/SVT 都数学无损，
所以无损仍平移 ⇒ 平移发生在 RGB→YUV（限域 4:2:0）那一步，与码率控无关。

★ 顺带修正一个自己挖的坑：上一版把级数算成 ``round(y16/16)``（12-bit 域）却按
  ``/255`` 标注，于是报出「547/255」这种不可能的数，害我在自检文档里写"这个指标
  定义域越界、作废"。这里改成 ``/257``（真 8-bit 级），并把定义域写清：掩膜取自
  **参考**的 1–35 级，编码后允许越界，越界量本身就是"编码在暗部动过多少"的读数。

跑法::

    D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_crf0_control.py

前提同 probe_encode_rounding.py（需要 FFV1 边车）。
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
    raise SystemExit("找不到 FFV1 边车")
src = SRC[0]

c = av.open(src)
ref16, rgb16 = [], []
for f in c.decode(c.streams.video[0]):
    g = f.reformat(format="gray16le").to_ndarray()
    assert g.ndim == 2, (f.pix_fmt, g.shape)
    p = f.reformat(format="gbrp16le").to_ndarray()      # 本机 PyAV 给 (H,W,3)
    assert p.ndim == 3 and p.shape[2] == 3 and p.shape[:2] == g.shape, p.shape
    ref16.append(g)
    rgb16.append(p)
    if len(ref16) >= N:
        break
c.close()
ref_y = np.stack(ref16).astype(np.float64)
floats = torch.from_numpy(np.stack(rgb16)).float() / 65535.0
L = lambda v: v / 257.0                                  # noqa: E731  16-bit → 8-bit 级
iqr = (np.percentile(ref_y, 75) - np.percentile(ref_y, 25)) / 257.0
print("边车 %dx%d 帧 %d  ★ IQR %.1f  p1 %.1f  暗区占比 %.1f%%"
      % (ref_y.shape[2], ref_y.shape[1], len(ref16), iqr, L(np.percentile(ref_y, 1)),
         100.0 * float(((ref_y > 257) & (ref_y < 9000)).mean())))

BINS = [(0, 512), (512, 1536), (1536, 3072), (3072, 6144),
        (6144, 12288), (12288, 24576), (24576, 65536)]
DARK = (ref_y > 257) & (ref_y < 9000)                    # 参考的 1–35 个 8-bit 级


def _max_run(v):
    if v.size < 2:
        return int(v.size)
    d = np.flatnonzero(v[1:] != v[:-1])
    edges = np.concatenate(([-1], d, [int(v.size) - 1]))
    return int(np.diff(edges).max())


def levels(y16):
    """暗区掩膜位置上的**编码后** 8-bit 级集合大小（定义域 0–255）。"""
    return int(np.unique(np.round(L(y16[DARK])).astype(np.int32)).size)


def maxrun(y16):
    best = 0
    for fr in y16[::8]:
        for rr in np.round(L(fr[::6, :])).astype(np.int32):
            best = max(best, _max_run(rr))
    return best


print("\n分箱（8-bit 级）：0-2 2-6 6-12 12-24 24-48 48-96 96+")
print("  %-16s %8s %3s %8s %13s %5s %6s %6s  %s"
      % ("变体", "体积", "帧", "PSNR", "pix_fmt", "r", "级数", "run", "Δ"))


def probe(tag, **kw):
    TMP = tempfile.mkdtemp(prefix="probe_crf0_")
    path = os.path.join(TMP, tag + ".mp4")
    VI._encode_video(path, floats, None, **kw)
    cc = av.open(path)
    st = cc.streams.video[0]
    out, n = [], 0
    for f in cc.decode(st):
        out.append(f.reformat(format="gray16le").to_ndarray())
        n += 1
    rng = int(st.codec_context.color_range)
    fmt = st.codec_context.pix_fmt
    cc.close()
    y = np.stack(out).astype(np.float64)
    mse = float(((y - ref_y) ** 2).mean()) / (257.0 ** 2)
    psnr = 99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse)
    parts = ["  · " if ((ref_y >= lo) & (ref_y < hi)).sum() < 200
             else "%+4.1f" % float(((y[(ref_y >= lo) & (ref_y < hi)].mean()
                                     - ref_y[(ref_y >= lo) & (ref_y < hi)].mean())
                                    / 257.0))
             for lo, hi in BINS]
    print("  %-16s %6.2fMB %3d PSNR %5.2f %13s r=%d %5d     %5d  %s"
          % (tag, os.path.getsize(path) / 1e6, n, psnr, fmt, rng,
             levels(y), maxrun(y), " ".join(parts)))
    os.remove(path)
    os.rmdir(TMP)


print("  %-16s %6s %3s %8s %13s %5s %6s %6s  %s"
      % ("无损参考(不进编码器)", "—", len(ref16), "—", "gbrp16le", "—",
         levels(ref_y), maxrun(ref_y), "← 定义域上限 35±1"))
probe("x264_lossless", codec="libx264", crf=0)
probe("av1_lossless", codec="libsvtav1", crf=0)
probe("h264_crf10", codec="libx264", crf=10)
probe("av1_crf14", codec="libsvtav1", crf=14)
probe("av1_crf14_8b", codec="libsvtav1", crf=14, ten_bit=False)
print("\n读法：Δ 整条同向 = range/matrix 或位深往返；只暗部动 = 码率控真的搬了黑场。")
print("★ PSNR 绝对值带**量程口径税**（参考是满量程 master，交付是限域 Y），"
      "只在同一次运行内互比。")
