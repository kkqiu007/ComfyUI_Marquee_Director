# -*- coding: utf-8 -*-
"""证明「段首回放窗不进成片」：按 resolve_join_points 的口径**离线预拼**一遍。

不写文件、不编码，只把亮度序列按「seg_01 全留 + seg_02 去掉前 39 帧」拼起来，
再在接缝两侧量 |d2|。如果拼接处不再出现回放窗那种狂摆，就说明用户打开
`seg_02.mp4` 看到的那 1.6 秒确实进不了成片。

跑法： python tools/verify_join_no_head.py
"""
import importlib.machinery
import importlib.util
import math
import os
import sys
import types

import av
import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
SKIP = 39                      # 日志：pinned 12 video tokens (39 frames)

_pkg = types.ModuleType("vistub")
_pkg.__path__ = [PKG]
sys.modules["vistub"] = _pkg
_c = types.ModuleType("vistub.common")
_c.log = lambda *a, **k: None
sys.modules["vistub.common"] = _c
for dep in ("audio_master",):
    n = "vistub." + dep
    ld = importlib.machinery.SourceFileLoader(n, os.path.join(PKG, dep + ".py"))
    m = types.ModuleType(n)
    sys.modules[n] = m
    ld.exec_module(m)


def luma_series(path):
    """逐帧平均亮度（0--255 灰阶）—— 与 lighting_stability 同一口径。"""
    out = []
    with av.open(path) as c:
        for frame in c.decode(c.streams.video[0]):
            a = frame.to_ndarray(format="rgb24").astype(np.float32)
            out.append(float((0.2126 * a[..., 0] + 0.7152 * a[..., 1]
                              + 0.0722 * a[..., 2]).mean()))
    return np.asarray(out, dtype=np.float64)


def d2(y):
    z = np.zeros_like(y)
    z[1:-1] = y[1:-1] - 0.5 * (y[:-2] + y[2:])
    return z


def report(tag, y, centre=None):
    z = np.abs(d2(y))[1:-1]
    if centre is None:
        print("   %-28s n=%3d  均值 %.3f  p95 %.3f  max %.3f"
              % (tag, z.size, z.mean(), np.percentile(z, 95), z.max()))
        return z
    lo, hi = max(0, centre - 3), min(z.size, centre + 4)
    print("   %-28s 接缝±3帧 均值 %.3f  max %.3f   （本段其余 %.3f）"
          % (tag, z[lo:hi].mean(), z[lo:hi].max(),
             np.concatenate([z[:lo], z[hi:]]).mean()))
    return z


a = luma_series(os.path.join(RUN, "seg_01.mp4"))
b = luma_series(os.path.join(RUN, "seg_02.mp4"))
print("seg_01 %d 帧 / seg_02 %d 帧 / 每段裁掉 %d 帧头部" % (a.size, b.size, SKIP))

print("\n1) 分段文件自己的样子（用户看到的就是这个）：")
report("seg_02 整段", b)
report("seg_02 前 39 帧（回放窗）", b[:SKIP])
report("seg_02 39 帧之后（段身）", b[SKIP:])

print("\n2) 按 join 口径预拼一遍（seg_01 全留 + seg_02 去头）：")
joined = np.concatenate([a, b[SKIP:]])
report("拼接后整条", joined)
report("拼接后 @ 接缝", joined, centre=a.size - 1)

print("\n3) 故意做错一遍（不裁头），看差异有多大：")
naive = np.concatenate([a, b])
report("未裁头 @ 接缝", naive, centre=a.size - 1)

print("\n亮度电平：seg_01 末帧 %.1f / seg_02 第 %d 帧 %.1f / seg_02 首帧（回放窗）%.1f"
      % (a[-1], SKIP, b[SKIP], b[0]))
