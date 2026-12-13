# -*- coding: utf-8 -*-
"""只读对照实验：包内 x264 参数表里，哪一项在决定体积与关键帧数。

起因：两轮探针给同一个「x264 crf10」量出 3.10 MB 和 3.61 MB，PSNR 却几乎相同 ——
说明差在参数表，不在内容。这里同一批帧、同一取整口径，只改**一项**参数：

* `sc_threshold` / `keyint_min`：几乎不动体积，但 `keyint_min` 确实动关键帧数；
* `bf`：全部差异都在这 —— 包内钉 `bf=0`（`MARQUEE_H264_BFRAMES`）比默认贵 16% 体积，
  换 +0.20 dB 和「帧号 ↔ PTS 严格一一对应」（导演台按帧号定位，靠的就是这条）。

★ 本表**故意不写** `color_range` 标记（就是为了隔离参数这一件事），所以这里的 PSNR
  比走完整包内路径的 probe_encode_rounding.py 高约 1.8 dB —— 那是限域/满量程的口径差，
  不是画质差。**只在表内互比**。

跑法::

    D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_x264_bframes.py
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

c = av.open(SRC[0])
ref, rgb16 = [], []
for f in c.decode(c.streams.video[0]):
    ref.append(f.reformat(format="gray16le").to_ndarray())
    rgb16.append(f.reformat(format="gbrp16le").to_ndarray())
    if len(ref) >= N:
        break
c.close()
ref_y = np.stack(ref).astype(np.float64)
arr = np.stack(rgb16)
floats = torch.from_numpy(arr).float() / 65535.0
H, W = int(ref_y.shape[1]), int(ref_y.shape[2])
print("边车 %dx%d 帧 %d" % (W, H, len(ref)))
TMP = tempfile.mkdtemp(prefix="probe_bframe_")


def raw(tag, opts):
    """绕开 _encode_video，用给定参数表编一次，报体积 / PSNR / 关键帧 / B 帧。"""
    path = os.path.join(TMP, tag + ".mp4")
    with av.open(path, "w", format="mp4",
                 options={"movflags": "use_metadata_tags+faststart"}) as out:
        s = out.add_stream("libx264", rate=24)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        s.options = dict(opts)
        for frame in floats:
            img = np.ascontiguousarray(
                np.floor(frame.numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8),
                dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(
                format="yuv420p", dst_colorspace=VI._BT709_NCL)
            for pkt in s.encode(vf):
                out.mux(pkt)
        for pkt in s.encode():
            out.mux(pkt)
    cc = av.open(path)
    keys = sum(1 for p in cc.demux(cc.streams.video[0]) if p.is_keyframe)
    cc.close()
    cc = av.open(path)
    got, nb = [], 0
    for f in cc.decode(cc.streams.video[0]):
        if f.pict_type == av.video.frame.PictureType.B:
            nb += 1
        got.append(f.reformat(format="gray16le").to_ndarray().astype(np.float64))
    cc.close()
    y = np.stack(got)[:len(ref_y)]
    mse = float(((y - ref_y[:len(y)]) ** 2).mean()) / (257.0 ** 2)
    print("  %-30s %6.2fMB  PSNR %5.2f  关键帧 %d  B帧 %d"
          % (tag, os.path.getsize(path) / 1e6,
             99.0 if mse <= 1e-9 else 10 * np.log10(255.0 ** 2 / mse), keys, nb))


PACK = {"crf": "10.0", "preset": "medium", "g": "24", "keyint_min": "12",
        "bf": "0", "sc_threshold": "40"}
print("\n只差 x264 参数表（crf 固定 10）")
raw("包内默认表", PACK)
raw("去掉 sc_threshold", {k: v for k, v in PACK.items() if k != "sc_threshold"})
raw("去掉 keyint_min", {k: v for k, v in PACK.items() if k != "keyint_min"})
raw("去掉 bf=0", {k: v for k, v in PACK.items() if k != "bf"})
raw("bf=3", dict(PACK, bf="3"))
raw("老探针手拼表(preset=6,无bf)", {"crf": "10.0", "preset": "6", "g": "24"})
print("TMP", TMP)
