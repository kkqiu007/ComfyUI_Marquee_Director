# -*- coding: utf-8 -*-
"""找**看得见**的那种方块：画面本该是平的，块电平却互相不一样，而且**两帧之间还在跳**。

为什么要另写一个探针：出厂的 ``dark_grid_blocking`` 量的是**逐相位像素步长**，本轮
（`tools/grid_shape_probe.py`）已经证明它只是三种成分的叠加，而且像素域改不动它。

★ 判据换过**四版**，每一次都是被眼睛或被自己的假阳性纠正的，过程记在这里免得再走回头路：

1. **第一版**：``res = DC − 8 邻块中值``，命中 = ``|res|`` 超阈且与上一帧**反号**。
   最大的几块（f010 r4c34 = +53.9、f054 r17c29 = −62.1）左右两帧**一模一样**，方块根本
   没闪。那是跨过**真实内容直边**的块：中值落在台阶哪一侧只取决于画面动了几个像素，
   所以"反号 + 双超阈"在边缘上必然成立，而且台阶越陡 ``|res|`` 越大 —— 纯幅度门槛挡不住。
2. **第二版**：再加"邻域必须平坦"（本块平、8 个邻块也平、且邻块**电平一致**
   ``nb_std < spread``）。结果两段全片 **0 命中**。拿 ``--tile 480`` 逐帧放大暗部才看明白
   为什么：真 artifact 是一片**棋盘**——平坦区里相邻块电平**互相不一样**，``nb_std``
   恰恰很大，这条门槛把真阳性一起杀了。
3. **第三版**照"肉眼看到什么"写：这块**本来该是平的**（块内 σ 小），而块电平
   ① 和邻块互相差（``nb_std`` = 棋盘强度）② 两帧之间还会跳（``|DC[t]−DC[t−1]|`` = 闪烁）。
   不再要求邻块一致，也不再要求反号 —— 跳就是跳，方向无所谓。
4. **第四版**补一条：**先扣掉整幅的亮度漂移**才叫跳。淡入淡出和光照渐变时每个暗块
   的 DC 都朝同一方向走，斜坡最陡的那几帧"成片跳变"是必然的 —— 新片 f3--f16 那批
   "最闪的非切点帧"就是这么来的（整帧均值 0.0427 → 0.1258 单调爬升 21 帧 = 片头淡入）。
   扣的是本帧所有平坦暗块跳变的**中位数**，留下的才是"这块和整幅不一样"。
5. **现在这版**再补**空间孤立性**：这块跳、8 个邻块不跟着跳，才算方块。扣漂移挡不住
   "画面里一块真实内容在动"——一条运动的暗边扫过，扫到的那一片块各自都平、电平却各跳
   各的，于是 v2 排名靠前的全是 c27 那**一列**（r10--r20，x=432 一条竖带）：那是内容。
   所以门槛是**绝对**的：这块跳 ≥``amp`` 而 8 邻块的跳中位 <``amp/4``（邻域典型跳只有
   0.2 灰阶，"2× 邻块"这种相对门槛形同虚设，第一版就这么放过了一整列运动内容）。

排除项：硬切 ±``pad``（切点整幅换内容，块电平当然跳）、近黑帧（``dc < 0.02``：黑场里只有
0/1/2 几个码字，8bit 量化步长本身就是"梯度"，量出来的全是量化噪声）、整幅亮度斜坡
（上面第 4 条）。这三条都是**同一类错误**的不同表现：判据把"合法的全局变化"当成了 artifact。

亮度与色度分开数：``resY`` 是"灰方块"，``R−B`` 块电平是"彩色方块"（花屏更像后者）。
两份都输出，因为修法不同 —— 彩色块通常是坏 latent token，灰块是电平噪声。

跑法（内嵌解释器，离线）::

    python tools/block_blink.py <video> [...] --frames 294 --amp 6 --out bf7
"""
import argparse
import json
import os
import re
import warnings

import av
import numpy as np

CELL = 16


def frames_rgb(path, count):
    ctn = av.open(path)
    out = []
    for fr in ctn.decode(ctn.streams.video[0]):
        out.append(fr.to_ndarray(format="rgb24").astype(np.float32) / 255.0)
        if len(out) >= count:
            break
    ctn.close()
    return np.stack(out)


def block_moments(X):
    """``[T,H,W]`` → 块均值与**块内标准差**（灰阶口径由调用方乘 255）。"""
    T, H, W = X.shape
    nh, nw = H // CELL, W // CELL
    B = X[:, : nh * CELL, : nw * CELL].reshape(
        T, nh, CELL, nw, CELL).transpose(0, 1, 3, 2, 4)
    return B.mean((-1, -2)), B.std((-1, -2))


def win8(X):
    """每个块的 **8 个邻块**样本（不含自己），边界用 edge 复制补齐 → ``[T,nh,nw,8]``。"""
    P = np.pad(X, ((0, 0), (1, 1), (1, 1)), mode="edge")
    Wn = np.lib.stride_tricks.sliding_window_view(P, (3, 3), axis=(1, 2))
    keep = np.ones((3, 3), bool)
    keep[1, 1] = False
    return Wn[..., keep]


def cuts(Y, mult=4.0, floor=6.0):
    """硬切帧号：整帧平均绝对亮度跳变远超本段常态。``Y`` = ``[T,H,W]``。"""
    d = np.abs(np.diff(Y, axis=0)).mean((1, 2)) * 255.0
    med = float(np.median(d))
    lim = max(floor, mult * med)
    return [int(i + 1) for i in range(len(d)) if d[i] > lim], med, float(d.max())


def pct(X, mask, qs=(50, 90, 99, 100)):
    v = X[mask]
    if v.size < 20:
        return [float("nan")] * len(qs)
    return [float(np.percentile(v, q)) for q in qs]


def dumps(A, marks, out_dir, stem, ctx=2, zoom=6, keep=8):
    from PIL import Image, ImageDraw
    os.makedirs(out_dir, exist_ok=True)
    names = []
    for (t, h, w, j) in marks[:keep]:
        y0, y1 = max(0, (h - ctx) * CELL), min(A.shape[1], (h + ctx + 1) * CELL)
        x0, x1 = max(0, (w - ctx) * CELL), min(A.shape[2], (w + ctx + 1) * CELL)
        bx, by = (w * CELL - x0) * zoom, (h * CELL - y0) * zoom   # 被点名的那一块
        ims = []
        for tp in (t - 1, t):          # 左=上一帧 右=本帧，肉眼直接看有没有跳
            crop = Image.fromarray(np.clip(A[tp, y0:y1, x0:x1] * 255, 0, 255).astype("uint8")) \
                .resize(((x1 - x0) * zoom, (y1 - y0) * zoom), Image.NEAREST)
            ImageDraw.Draw(crop).rectangle(
                [bx + 1, by + 1, bx + CELL * zoom - 2, by + CELL * zoom - 2],
                outline=(0, 255, 0), width=3)
            ims.append(crop)
        prev, cur = ims
        canvas = Image.new("RGB", (cur.width * 2 + 8, cur.height), (255, 0, 0))
        canvas.paste(prev, (0, 0))
        canvas.paste(cur, (cur.width + 8, 0))
        n = "%s_f%03d_r%d_c%d_jump%+.1f.png" % (stem, t, h, w, 255 * j)
        canvas.save(os.path.join(out_dir, n))
        names.append(n)
    return out_dir, names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--frames", type=int, default=294)
    ap.add_argument("--amp", type=float, default=6.0, help="块电平帧间跳变门槛（灰阶）")
    ap.add_argument("--flat", type=float, default=3.0, help="块内 σ 上限：只算平坦块（灰阶）")
    ap.add_argument("--chroma", type=float, default=6.0, help="彩色块跳变门槛（灰阶）")
    ap.add_argument("--crops", type=int, default=8)
    ap.add_argument("--out", default="bf7")
    a = ap.parse_args()
    for v in a.videos:
        stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(v))[0])
        tag = "%s_%s" % (re.sub(r"[^\w.-]+", "_", os.path.basename(os.path.dirname(v))), stem)
        A = frames_rgb(v, a.frames)
        Y = 0.299 * A[..., 0] + 0.587 * A[..., 1] + 0.114 * A[..., 2]
        cl, med, dmax = cuts(Y)
        dcl, flatY = block_moments(Y)
        dcr, flatR = block_moments(A[..., 0])
        dcb, flatB = block_moments(A[..., 2])
        nb_sdY = win8(dcl).std(-1)                       # 棋盘强度：邻块电平互相差多少
        nb_sdC = win8((dcr - dcb) / 2.0).std(-1)
        T = A.shape[0]
        banned = set()
        for c in cl:
            banned.update(range(max(0, c - 3), min(T, c + 4)))
        usable = (dcl < 0.20) & (dcl >= 0.02) & (flatY < a.flat / 255.0)
        for t in banned:
            usable[t] = False
        # 帧间跳变：第 t 帧相对 t−1。两帧都必须是"平坦暗块"，否则是内容动了。
        jumpY = np.zeros_like(dcl)
        jumpY[1:] = np.abs(dcl[1:] - dcl[:-1])
        both = np.zeros_like(usable)
        both[1:] = usable[1:] & usable[:-1]
        dcC = (dcr - dcb) / 2.0
        jumpC = np.zeros_like(dcl)
        jumpC[1:] = np.abs(dcC[1:] - dcC[:-1])
        # ★ 第 4 版判据补的一条：**先扣掉整幅的亮度漂移**。
        # 淡入淡出 / 光照渐变时**每个**暗块的 DC 都在同一个方向上走，于是"跳 ≥门槛"
        # 在斜坡最陡的那几帧必然成片成立——新片 f3--f16 就是这么"闪"出来的（整帧均值
        # 0.0427 → 0.1258 单调爬升 21 帧，就是片头的淡入）。扣掉本帧所有平坦暗块的
        # 电平跳**中位数**，留下的才是"这块和整幅不一样"。切点已经剔过，斜坡是剩下的
        # 唯一全局成分，所以中位数是安全的估计。
        driftY = np.zeros_like(dcl)
        driftC = np.zeros_like(dcl)
        dY = dcl - np.concatenate([dcl[:1], dcl[:-1]])
        dC = dcC - np.concatenate([dcC[:1], dcC[:-1]])
        for t in range(1, T):
            m = both[t]
            if m.any():
                driftY[t] = float(np.median(dY[t][m]))
                driftC[t] = float(np.median(dC[t][m]))
        resY = np.abs(dY - driftY)
        resC = np.abs(dC - driftC)
        hitY = both & (resY >= a.amp / 255.0)
        hitC = both & (resC >= a.chroma / 255.0)
        # ★ 第 5 版再加**空间孤立性**：这块跳，8 个邻块不跟着跳，才叫方块。
        # 扣漂移只挡住了"整幅一起变亮"（淡入），挡不住"画面里一块真实内容在动"：
        # 一条运动的暗边扫过，被扫到的那一片块**各自都平**、电平的的确确各跳各的，
        # 于是 v2 的前几名全是 c27 那一**列**（r10--r20，x=432 一条竖带）—— 那是内容，
        # 不是网格。网格 artifact 的定义是"这一块和它周围不一样"，所以要求
        # ``resY ≥ 2× 邻块 resY 中位``。中位数拿整帧的平坦暗块垫背（非样本填帧中位），
        # 免得边界一圈把中位数拉飞。
        R = np.where(both, resY, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # 整帧没有平坦暗块 → All-NaN
            fill = np.nanmedian(R, axis=(1, 2), keepdims=True)
        Rf = np.where(np.isnan(R), np.nan_to_num(fill), R)
        nb_med = np.median(win8(Rf), -1)
        # 邻块中位通常只有 0.2 灰阶（绝大多数块根本不跳），所以"2× 邻块"等于没门槛。
        # 孤立必须是**绝对**的：这块跳 ≥amp，而邻域典型跳 <amp/4。
        isoY = hitY & (nb_med < a.amp / 4.0 / 255.0)
        print("== %s/%s  %d 帧  切点 %s（整帧跳变中位 %.2f 最大 %.2f）"
              % (os.path.basename(os.path.dirname(v)), stem, T, cl[:12], med, dmax))
        print("   平坦暗块（σ<%.1f 且 0.02≤y<0.20，剔切点）占 %.2f%% 块·帧"
              % (a.flat, 100.0 * float(usable.mean())))
        print("   棋盘强度 邻块电平 σ（灰阶）: p50 %.2f p90 %.2f p99 %.2f 最大 %.2f"
              % tuple(255 * x for x in pct(nb_sdY, usable)))
        print("   原始帧间跳 |ΔDC|（灰阶，含淡入淡出的整幅斜坡）: p50 %.2f p90 %.2f p99 %.2f 最大 %.2f"
              % tuple(255 * x for x in pct(jumpY, both)))
        print("   ★ 闪烁 扣掉整幅漂移后的 |ΔDC−drift|（灰阶）: p50 %.2f p90 %.2f p99 %.2f 最大 %.2f"
              % tuple(255 * x for x in pct(resY, both)))
        print("   ★ 跳 ≥%.1f 灰阶: 亮度 %d 块·帧（占平坦暗块 %.3f%%，涉及 %d 帧）；"
              "彩色 %d 块·帧（涉及 %d 帧）"
              % (a.amp, int(hitY.sum()), 100.0 * float(hitY.sum()) / max(int(both.sum()), 1),
                 int((hitY.sum((1, 2)) > 0).sum()), int(hitC.sum()),
                 int((hitC.sum((1, 2)) > 0).sum())))
        print("   ★★ 其中**空间孤立**（邻块典型跳 <%.2f 灰阶）: %d 块·帧，涉及 %d 帧 —— "
              "这一条才是「某个方块在闪」，前面那条含运动内容"
              % (a.amp / 4.0, int(isoY.sum()), int((isoY.sum((1, 2)) > 0).sum())))
        marks = [(int(t), int(h), int(w), float(resY[t, h, w]))
                 for t, h, w in zip(*np.nonzero(isoY))]
        marks.sort(key=lambda m: -m[3])
        res = dumps(A, marks, a.out, tag, keep=a.crops)
        if res[1]:
            print("   对照图（左=上一帧 右=本帧，绿框=跳变的块）: %s  %d 张" % (res[0], len(res[1])))
        json.dump({"video": os.path.abspath(v), "cuts": cl, "amp_gray": a.amp,
                   "flat_gray": a.flat, "usable_share": float(usable.mean()),
                   "checkerboard_nb_std": [round(255 * x, 3) for x in pct(nb_sdY, usable)],
                   "jump_p50_90_99_max": [round(255 * x, 3) for x in pct(jumpY, both)],
                   "drift_removed_p50_90_99_max": [round(255 * x, 3) for x in pct(resY, both)],
                   "hit_luma": int(hitY.sum()), "hit_chroma": int(hitC.sum()),
                   "hit_luma_isolated": int(isoY.sum()),
                   "neighbor_jump_p50_90": [round(255 * x, 3) for x in pct(nb_med, both)],
                   "top": [{"frame": t, "row": h, "col": w,
                            "jump_gray": round(255 * j, 2)} for t, h, w, j in marks[:20]]},
                  open(os.path.join(a.out, "%s_blink.json" % tag), "w"),
                  ensure_ascii=False, indent=1)
