# -*- coding: utf-8 -*-
"""方块到底是**谁**画的：把"块边界比块内陡"这个现象按周期拆开看。

`tools/sharp_block_real.py` 量到成片段身 8px 块比 p50 1.46（1.00 = 没有网格）。这个数
字本身没法归因，因为至少有四种东西都能造出"每 8 列/行更陡"：

  1. **x264 编码块**（8×8 transform）—— 但本包段缓存 crf10 / 成片 crf10、GOP 24、
     无 B 帧，这个档位的量化几乎不该留可见块；
  2. **视频 VAE 的空间上采样**：latent 一个像素还原成 8×8（或 16×16）画面像素，
     若解码器是最近邻式，就正好是每 8 列一个台阶 —— 这是**模型侧**的，不是我们写坏的；
  3. **参考图/缩放链路**：544×960 与上游尺寸不成整数倍时，重采样周期会落在别的数上；
  4. 指标本身的偏（自然图像里恰好有 8 的倍数周期纹理）。

区分它们只需要一件事：**看非整倍周期（5、7）的比值**。VAE 网格与编码块都锁死在
8/16 上，重采样与内容纹理不会。所以这里对同一批帧同时算 size ∈ {4,5,7,8,16,32}，
再直接给"列号 mod 8 的平均绝对差分"折线 —— 如果 0 号列明显高于其余，就是网格；
如果八列一样平，那 1.46 就是别的东西（比如内容纹理）在冒充。

顺带做**已知答案对照**：同一套函数跑未压缩参考图（应≈1.0），以及一张人为按 8px
量化过的副本（应远大于 1）。今天已经在探针上栽过两次形状错（§20.5），所以先把
尺子本身验了。

只读，不改项目文件。
"""
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import av
import numpy as np
from PIL import Image

RUN = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
       r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
IN = r"D:\ComfyUI_windows_portable\ComfyUI\input"
HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 544, 960
SIZES = (4, 5, 7, 8, 16, 32)


def lum(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 3:
        a = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    return a


def _ratio(num, den):
    """比值。分母为 0 = 那一组**完全没有差分**（平涂对照就会这样），报 inf 而不是炸。"""
    den = float(den)
    return float(num) / den if den > 1e-9 else float("inf")


def fmt(v):
    return "  inf" if not np.isfinite(v) else "%6.2f" % v


def block_ratio(y, size):
    h, w = y.shape
    dx = np.abs(np.diff(y, axis=1))
    cols = np.arange(1, w)
    on = (cols % size) == 0
    rx = _ratio(dx[:, on].mean(), dx[:, ~on].mean())
    dy = np.abs(np.diff(y, axis=0))
    rows = np.arange(1, h)
    on2 = (rows % size) == 0
    ry = _ratio(dy[on2, :].mean(), dy[~on2, :].mean())
    return rx, ry


def col_profile(y, size=8):
    """每列的平均 |I(x)-I(x-1)|，按列号 mod size 分桶 —— 台阶落在哪一列一目了然。"""
    dx = np.abs(np.diff(y, axis=1))
    per = dx.mean(axis=0)                     # 长度 w-1，索引 c 对应列 c+1
    idx = np.arange(1, y.shape[1]) % size
    return np.array([float(per[idx == k].mean()) for k in range(size)])


def selftest():
    print("======== 尺子自检")
    p = os.path.join(RUN, "seg_01.mp4")
    with av.open(p) as box:
        for i, fr in enumerate(box.decode(video=0)):
            rgb = np.asarray(fr.to_image().convert("RGB"))
            break
    y = lum(rgb)
    print("  真实帧 f0        : " + "  ".join(
        "%dpx %.2f" % (s, max(block_ratio(y, s))) for s in SIZES))
    # 人为把每 8 列抹平成同值（模拟最近邻/块内常数上采样），比值必须显著抬高
    h, w = y.shape
    ww = w - w % 8
    blk = y[:, :ww].reshape(h, -1, 8).mean(axis=2, keepdims=True)
    q = np.repeat(blk, 8, axis=2).reshape(h, ww)
    if ww < w:
        q = np.concatenate([q, y[:, ww:]], axis=1)
    print("  人为 8px 平涂对照: " + "  ".join(
        "%dpx %.2f" % (s, max(block_ratio(q, s))) for s in SIZES))
    flat = np.tile(np.linspace(0, 1, W), (H, 1)) * 255.0
    print("  纯渐变(无网格)    : " + "  ".join(
        "%dpx %.2f" % (s, max(block_ratio(flat, s))) for s in SIZES))
    prof = col_profile(y, 8)
    print("  真实帧 列mod8 差分: " + " ".join("%.2f" % v for v in prof))
    print("  人为  列mod8 差分: " + " ".join("%.2f" % v for v in col_profile(q, 8)))


def sample_frames(seg, count=12):
    path = os.path.join(RUN, seg + ".mp4")
    if not os.path.exists(path):
        return []
    with av.open(path) as box:
        n = box.streams.video[0].frames or 0
        step = max(1, n // count) if n else count
        out = []
        for i, fr in enumerate(box.decode(video=0)):
            if i % step:
                continue
            out.append((i, lum(np.asarray(fr.to_image().convert("RGB")))))
        return out


def main():
    selftest()
    print("\n======== 参考图（未压缩 PNG，缩到 544×960）")
    for name in ("Qwen_four_view__00014.png", "image_sensenova_u16_t2i_00001_.png"):
        p = os.path.join(IN, name)
        if not os.path.exists(p):
            print("  %s 不在" % name)
            continue
        im = Image.open(p).convert("RGB").resize((W, H), Image.LANCZOS)
        y = lum(im)
        print("  %-40s " % name + "  ".join(
            "%dpx %.2f" % (s, max(block_ratio(y, s))) for s in SIZES))
    summary = {}
    for seg in ("seg_01", "seg_02", "seg_03", "seg_04", "seg_05"):
        fs = sample_frames(seg)
        if not fs:
            print("\n%s 还没落盘" % seg)
            continue
        print("\n======== %s  抽样 %d 帧" % (seg, len(fs)))
        acc = {s: [] for s in SIZES}
        prof = np.zeros(8)
        for i, y in fs:
            for s in SIZES:
                acc[s].append(max(block_ratio(y, s)))
            prof += col_profile(y, 8)
        for s in SIZES:
            v = np.array(acc[s])
            print("   %2dpx 块比: p50 %.3f  p95 %.3f  max %.3f" % (
                s, np.median(v), np.percentile(v, 95), v.max()))
        prof /= len(fs)
        rel = prof / prof.mean()
        print("   列 mod 8 相对差分: " + " ".join("%.3f" % v for v in rel)
              + "   (若 0 号列显著高，就是 8px 网格；八列差不多 = 内容纹理冒充)")
        summary[seg] = {"frames": [i for i, _ in fs],
                        "p50": {str(s): round(float(np.median(acc[s])), 3)
                                for s in SIZES},
                        "col_mod8": [round(float(v), 3) for v in rel]}
    with io.open(os.path.join(HERE, "grid_period.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("\n写入 qc/grid_period.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
