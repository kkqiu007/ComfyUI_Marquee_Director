# -*- coding: utf-8 -*-
"""**小方块**到底是谁编出来的：8×8（和 4/16/32）周期上的块边界能量比。

来历：用户三轮投诉里有"画面有小方块花屏"。§19/§20 那两轮查的是**模型侧的网格**
（tiles 256/384/192、`grid_period`、"再编一代只把比值抬 +0.03"），量的是周期相位；
这里量的是另一件事 —— **编码器自己的 8×8 块效应**（DCT blocking / mosquito noise）。
它只可能来自有损编码那一环：段 mp4 是 crf10 编的，拼接成片时又要**解出来再编一次**
（`video_io.FILM_CRF`，本轮之前是 crf14）。所以必须问：成片比它的源段更方吗？

口径：对 Y 平面（BT.709 权重）逐列差分 `|Y[:,x+1]-Y[:,x]|`，按 `x+1` 是否落在周期 p 的
整倍线上分成"边界"和"内部"两组，取比值。干净画面 ≈ 1.0；能看见的块效应一般 >1.15。
横竖各测一遍。

★ 已知答案对照组（§20.5 那条教训的第三次应用）：把**同一批解码出来的帧**用 crf14 和
  crf10 各编一代再量。若成片比值 ≈ 源段比值 ≈ 对照的"一代"增量，那方块是编码带来的、
  可控；若成片明显高于源段**又**高于对照，才是链路里出了别的事。对照组同时给"零代"
  （直接量内存里那份原始帧）作为地板。

用法：python tools/blockiness.py [mp4 ...]
"""
import os
import sys

import av
import numpy as np

QC = os.path.dirname(os.path.abspath(__file__))
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       u"曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
PERIODS = (4, 8, 16, 32)
MAX_FRAMES = int(os.environ.get("BLOCKY_MAX_FRAMES", "400"))


def y_frames(path, limit=MAX_FRAMES, start=0):
    """解出 Y 平面（float64，0..255），BT.709 权重。"""
    ct = 0
    with av.open(path) as c:
        st = c.streams.video[0]
        for f in c.decode(st):
            if ct < start:
                ct += 1
                continue
            a = f.to_ndarray(format="rgb24").astype(np.float64)
            yield 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
            ct += 1
            if ct - start >= limit:
                break


def blockiness(arr, period):
    """(横向边界/内部, 纵向边界/内部) 的差分能量比。"""
    out = []
    for ax in (1, 0):
        d = np.abs(np.diff(arr, axis=ax))                      # (H, W-1) 或 (H-1, W)
        idx = np.arange(1, d.shape[ax], dtype=np.int64)
        edge = (idx % period) == 0
        if not edge.any() or not (~edge).any():
            out.append(float("nan"))
            continue
        e = d.take(np.nonzero(edge)[0], axis=ax)
        i = d.take(np.nonzero(~edge)[0], axis=ax)
        out.append(float(e.mean() / max(i.mean(), 1e-9)))
    return out


def stats(path, **kw):
    acc = {p: [[], []] for p in PERIODS}
    n = 0
    for y in y_frames(path, **kw):
        for p in PERIODS:
            h, v = blockiness(y, p)
            acc[p][0].append(h)
            acc[p][1].append(v)
        n += 1
    rows = {}
    for p in PERIODS:
        a = np.asarray(acc[p][0], dtype=np.float64)
        b = np.asarray(acc[p][1], dtype=np.float64)
        rows[p] = (float(np.median(a)), float(np.percentile(a, 95)),
                   float(np.median(b)), float(np.percentile(b, 95)))
    return n, rows


def one(label, path, **kw):
    n, rows = stats(path, **kw)
    print("== %s  (%d 帧, %s)" % (label, n, os.path.basename(path)))
    for p in PERIODS:
        hm, hp, vm, vp = rows[p]
        print("   周期 %2d px: 横向 中位 %.4f p95 %.4f   纵向 中位 %.4f p95 %.4f"
              % (p, hm, hp, vm, vp))
    return rows


def encode_control(src, frames_start=0, n=60):
    """同一批帧：零代（内存原样）→ crf10 一代 → crf14 一代。"""
    import av as _av
    ys = list(y_frames(src, limit=n, start=frames_start))
    if len(ys) < n:
        print("   对照跳过：解出 %d/%d 帧" % (len(ys), n))
        return
    zero = {p: [] for p in PERIODS}
    for y in ys:
        for p in PERIODS:
            zero[p].append(blockiness(y, p))
    print("== 对照·零代（源段解码出来的内存帧，未再编）")
    for p in PERIODS:
        a = np.asarray([x[0] for x in zero[p]], dtype=np.float64)
        b = np.asarray([x[1] for x in zero[p]], dtype=np.float64)
        print("   周期 %2d px: 横向 中位 %.4f   纵向 中位 %.4f"
              % (p, float(np.median(a)), float(np.median(b))))
    for crf in (10.0, 14.0, 20.0):
        tmp = os.path.join(QC, "_blk_crf%d.mp4" % int(crf))
        with _av.open(tmp, "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width = ys[0].shape[1]
            st.height = ys[0].shape[0]
            st.pix_fmt = "yuv420p"
            st.options = {"crf": "%.1f" % crf, "preset": "medium",
                          "g": "24", "bf": "0"}
            for y in ys:
                rgb = np.dstack([np.clip(y, 0, 255)] * 3).astype(np.uint8)
                f = _av.VideoFrame.from_ndarray(rgb, format="rgb24")
                for pkt in st.encode(f):
                    c.mux(pkt)
            for pkt in st.encode():
                c.mux(pkt)
        rr = one("对照·再编一代 crf%g（同 %d 帧）" % (crf, n), tmp, limit=n)
        print("   字节数 %d" % os.path.getsize(tmp))
        os.remove(tmp)


DEFAULT = ["seg_03.mp4", "seg_05.mp4", "PROJECT_NAME_FIX3.mp4"]


def run_regions(path, regions, limit=4000):
    """同一文件的若干**成片帧区间**分别出块统计。

    为什么要这个：§21 那张逐帧表里，接缝后第一个 GOP 的 8px 纵向块边界比看着比段内高，
    但**同时**那段画面正从淡出走进内容 —— 内容变了，比值就会变，单看一列数字分不清是
    "拼接把画面编脏了"还是"这个镜头本来就平"。唯一干净的问法是同一个文件里、同一类
    镜头下，紧接接缝的 24 帧 vs 隔 1 个 / 2 个 GOP 的 24 帧。若接缝那一格没有稳定高出
    其余格子，"第二遍编码把方块加进去了"这个说法就没有证据。
    中位数之外再给 >1.25 的帧占比：比值 1.3 的"平均"可能来自"每帧都一点点"，也可能来自
    "三帧很脏其余全干净"，两者对用户的意义不同。
    """
    series = {}
    for i, y in enumerate(y_frames(path, limit=limit)):
        for p in PERIODS:
            h, v = blockiness(y, p)
            series.setdefault((p, "h"), []).append(h)
            series.setdefault((p, "v"), []).append(v
                                          )
    n = len(series[(4, "h")])
    print("%s：实读 %d 帧" % (os.path.basename(path), n))
    for label, lo, hi in regions:
        hi = min(hi, n)
        print("  %-26s %3d 帧" % (label, hi - lo), end="")
        for p in PERIODS:
            for ax in ("h", "v"):
                vals = sorted(v for v in series[(p, ax)][lo:hi] if v == v)
                med = vals[len(vals) // 2] if vals else float("nan")
                print("  %2dpx%s %.4f" % (p, ax, med), end="")
        tail = ""
        for p, ax in ((8, "v"), (16, "v")):
            vals = [v for v in series[(p, ax)][lo:hi] if v == v]
            share = (sum(1 for v in vals if v > 1.25) / float(len(vals))) if vals else 0.0
            tail += "  |  %2dpx%s >1.25 占 %3.0f%%" % (p, ax, 100.0 * share)
        print(tail)

if __name__ == "__main__":
    args = sys.argv[1:]
    files = []
    regions = []
    rest = list(args)
    if "--regions" in rest:
        k = rest.index("--regions")
        spec = rest[k + 1]
        del rest[k:k + 2]
        for part in spec.split(","):
            name, rng = part.split("=")
            lo, hi = rng.split(":")
            regions.append((name, int(lo), int(hi)))
    for a in rest:
        files.append(a if os.path.sep in a else os.path.join(RUN, a))
    if regions:
        run_regions(files[-1], regions)
        raise SystemExit(0)
    if not files:
        files = [os.path.join(RUN, f) for f in DEFAULT]
    for f in files:
        if not os.path.exists(f):
            print("!! 没有这个文件：%s" % f)
            continue
        one(os.path.basename(f), f)
        print()
    # 对照组只需要一段：seg_03 是全片最长、内容最杂的那段
    seg = os.path.join(RUN, "seg_03.mp4")
    if os.path.exists(seg):
        encode_control(seg, frames_start=60)
