# -*- coding: utf-8 -*-
"""段首回放是否真的等于上一段尾巴？seg_01.tail.mp4(39帧) vs seg_02.mp4[:39]。"""
import os, numpy as np, av

BASE = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
        "\\曹贼的性价比_影视级运镜_连续衔接版\\PROJECT_NAME_FIX3")

def load(p, lim=None):
    c = av.open(p); out = []
    for i, fr in enumerate(c.decode(video=0)):
        if lim and i >= lim:
            break
        out.append(fr.to_ndarray(format="rgb24").astype(np.float32))
    c.close(); return out

tail = load(os.path.join(BASE, "seg_01.tail.mp4"))
head = load(os.path.join(BASE, "seg_02.mp4"), lim=len(tail) + 4)
seg1 = load(os.path.join(BASE, "seg_01.mp4"), lim=300)
print("tail=%d 帧  head=%d 帧  seg_01=%d 帧" % (len(tail), len(head), len(seg1)))
k = min(len(tail), len(head))

def lum(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]

lt = [lum(x) for x in tail]
lh = [lum(x) for x in head]
l1 = [lum(x) for x in seg1]

print("\nseg_01 最后 39 帧亮度:", " ".join("%.0f" % v.mean() for v in l1[-39:]))
print("seg_01.tail  亮度:     ", " ".join("%.0f" % v.mean() for v in lt[:k]))
print("seg_02 前 39 帧亮度:   ", " ".join("%.0f" % v.mean() for v in lh[:k]))

print("\n逐帧 平均绝对差 / 归一化互相关（tail[i] vs seg_02[i]）:")
mad, corr = [], []
for i in range(k):
    a = lt[i].ravel(); b = lh[i].ravel()
    mad.append(float(np.abs(a - b).mean()))
    corr.append(float(np.corrcoef(a, b)[0, 1]))
for i in range(0, k, 3):
    print("  i=%2d  MAD=%6.2f  corr=%+.3f" % (i, mad[i], corr[i]))
print("  MAD 均值=%.2f 中位=%.2f 最大=%.2f | corr 均值=%+.3f 最小=%+.3f"
      % (np.mean(mad), np.median(mad), np.max(mad), np.mean(corr), np.min(corr)))

# 也对比 seg_02[:39] vs seg_01 最后 39 帧
mad2, corr2 = [], []
off = len(seg1) - k
for i in range(k):
    a = l1[off + i].ravel(); b = lh[i].ravel()
    mad2.append(float(np.abs(a - b).mean()))
    corr2.append(float(np.corrcoef(a, b)[0, 1]))
print("\nseg_01 末 %d 帧 vs seg_02 头 %d 帧: MAD 均值=%.2f 中位=%.2f | corr 均值=%+.3f 最小=%+.3f"
      % (k, k, np.mean(mad2), np.median(mad2), np.mean(corr2), np.min(corr2)))

# 尾巴自身的稳定性（seg_01.tail 39 帧内部闪烁）
d2 = [lt[i].mean() - 0.5 * (lt[i - 1].mean() + lt[i + 1].mean()) for i in range(1, k - 1)]
print("seg_01.tail 内部 |二阶亮度差| 均值=%.2f p95=%.2f max=%.2f"
      % (np.mean(np.abs(d2)), np.percentile(np.abs(d2), 95), np.max(np.abs(d2))))
d2h = [lh[i].mean() - 0.5 * (lh[i - 1].mean() + lh[i + 1].mean()) for i in range(1, k - 1)]
print("seg_02 头 %d 帧内部 |二阶亮度差| 均值=%.2f p95=%.2f max=%.2f"
      % (k, np.mean(np.abs(d2h)), np.percentile(np.abs(d2h), 95), np.max(np.abs(d2h))))
