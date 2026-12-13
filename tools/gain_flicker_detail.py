# -*- coding: utf-8 -*-
"""把 film_qc 的**增益频闪**判据摊开看：门槛是不是活的、会不会把摇镜/淡出误当成闪、
以及真有一个整幅忽明忽暗的镜头时它抓不抓得到。

来历：``luma_oscillation_within_shots`` 那格在成片里报了 25 个"镜头内闪"，逐帧看图
发现至少两处是假的 —— #988~1015 是把镜头从男人摇到空床再摇到女人，#1223~1248 是片尾
淡出。所以另立一格 ``gain_flicker``：拿 16×16 块均值拟合"整幅一起变亮变暗"的增益，
再用块间一致性和空间相关把运镜挡掉。成片实测 12 处台阶全落在淡出里、**全是同一方向**，
事件数 0。

但"实测 0"本身不构成结论 —— 门槛太紧也会得到 0。所以这个探针做三件事：

1. **扫门槛**：把 ``gmin`` / ``gcorr`` 放开到 0.02 / 0.85，看事件数会不会冒出来。
   冒出来就说明 0 是判据在起作用，不是片子没解码到。
2. **看过程**：把摇镜窗、淡出窗、四个切点附近的 ``gain_fit`` 三元组原样打出来，
   看清是哪一道门槛把摇镜挡的（相关还是块间一致性）。
3. **正/负对照**（关键）：在真实素材上**合成**一次频闪 —— 拿成片里最静的窗口整体
   ×/÷ 1.08 来回翻，判据必须抓到；再把同一窗**横移**模拟摇镜（亮度不动、内容动），
   判据必须放过。合成信号不许替代真实素材：这里的地基是真实块均值，只往上叠一层
   已知量的扰动。

跑法（先跑 film_qc.py 并带 ``FILM_QC_NPZ=film_blocks.npz`` 落盘）::

    D:/.../python_embeded/python.exe tools/gain_flicker_detail.py
"""
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import film_qc as fq                                          # noqa: E402

NPZ = os.path.join(here, "film_blocks.npz")
if not os.path.exists(NPZ):
    raise SystemExit("先跑一次：FILM_QC_NPZ=film_blocks.npz python tools/film_qc.py")

d = np.load(NPZ)
arr, blocks = d["rows"], d["blocks"]
lum = arr[:, 4]
cuts = fq.cut_frames()
n = blocks.shape[0]
print("帧 %d  块 %d  切点 %s" % (n, blocks.shape[1], cuts))

# ── 1. 扫门槛 ────────────────────────────────────────────────────────────────
print("\n== 门槛扫描（gcv 固定 0.06）==")
print("   gmin  gcorr   台阶数  事件数  事件位置(帧)")
for gmin in (0.02, 0.03, 0.05, 0.08):
    for gcorr in (0.85, 0.90, 0.95):
        st, ev = fq.gain_flicker(blocks, lum, gmin=gmin, gcorr=gcorr)
        where = ", ".join("%d~%d×%d" % (r[0][0], r[-1][0], len(r)) for r in ev[:6])
        print("   %.2f  %.2f   %4d   %4d   %s"
              % (gmin, gcorr, len(st), len(ev), where or "-"))
    # gcv 也放开一档看看：块间不一致到底是内容在动还是拟合噪声
    st, ev = fq.gain_flicker(blocks, lum, gmin=0.03, gcv=0.15, gcorr=0.90)
    print("   0.03  0.90(gcv=0.15) %4d   %4d   %s"
          % (len(st), len(ev), ", ".join("%d~%d×%d" % (r[0][0], r[-1][0], len(r))
                                         for r in ev[:6]) or "-"))

# ── 2. 看过程 ────────────────────────────────────────────────────────────────
print("\n== 指定窗口的 gain_fit 原样数字（lg= log 增益, rcv= 块间 IQR/g, cc= 空间相关）==")


def window(lo, hi, label, gmin=0.05, gcv=0.06, gcorr=0.95):
    print("   --- %s  帧 %d~%d" % (label, lo, hi))
    flagged = 0
    for i in range(max(1, lo), min(n, hi + 1)):
        fit = fq.gain_fit(blocks[i - 1], blocks[i])
        if fit is None:
            print("     #%4d  (块不够，不给结论)" % i)
            continue
        lg, rcv, cc = fit
        hit = abs(lg) >= gmin and rcv <= gcv and cc >= gcorr
        flagged += 1 if hit else 0
        why = ("过门" if hit else
               ("幅度不够" if abs(lg) < gmin else
                ("块间不一致 %.2f" % rcv if rcv > gcv else "相关掉到 %.3f" % cc)))
        print("     #%4d  lg %+0.3f (%+5.1f%%)  rcv %.3f  cc %.3f  ΔL %+5.1f  %s"
              % (i, lg, 100 * (np.exp(lg) - 1), rcv, cc, lum[i] - lum[i - 1], why))
    print("     过门 %d 处" % flagged)


window(985, 1018, "摇镜（粗筛报 36 灰阶的'闪'，看图是男人→空床→女人）")
window(1240, 1258, "片尾淡出（12 处增益台阶的出处）")
for k, c in enumerate(cuts):
    window(c - 5, c + 5, "切点 %d（段 %d→%d 交界，check_joins 在这里量到 −9~−13 dB）"
           % (c, k + 1, k + 2))

# ── 3. 正 / 负对照 ──────────────────────────────────────────────────────────
# 先找全片**最静**的一段：块均值相关高、块间一致性好，且不在切点附近。
score = []
for i in range(30, n - 30):
    if any(abs(i - c) < 20 for c in cuts):
        continue
    fits = [fq.gain_fit(blocks[k - 1], blocks[k]) for k in range(i, i + 24)]
    fits = [f for f in fits if f]
    if len(fits) < 20:
        continue
    cc = float(np.median([f[2] for f in fits]))
    rc = float(np.median([f[1] for f in fits]))
    lg = float(np.median([abs(f[0]) for f in fits]))
    if cc > 0.98 and rc < 0.02:
        score.append((i, cc, rc, lg))
print("\n== 全片最静的 24 帧窗（相关>0.98 且块间 IQR/g<0.02）前 6 个 ==")
for i, cc, rc, lg in sorted(score, key=lambda s: -s[1])[:6]:
    print("   起 %4d  相关中位 %.4f  块间 IQR/g 中位 %.4f  |log g| 中位 %.4f"
          % (i, cc, rc, lg))
if not score:
    raise SystemExit("一个静窗都没有 —— 那'相关挡摇镜'这说法没被检验过，别下结论")

base_i = max(score, key=lambda s: s[1])[0]
seg = blocks[base_i:base_i + 25].copy()
print("   选用起帧 %d 做对照" % base_i)

# 对照 A：整幅 ×1.08 / ÷1.08 逐帧来回 = 教科书频闪。真实亮度基线不动，只叠增益。
alt = np.array([1.08 if k % 2 == 0 else 1 / 1.08 for k in range(25)])
fake = seg * alt[:, None]
fake_lum = lum[base_i:base_i + 25] * alt
st, ev = fq.gain_flicker(fake, fake_lum, gmin=0.05)
print("\n== 对照 A（合成频闪：整幅 ±8%% 逐帧来回）台阶 %d  事件 %d  各段长度 %s"
      % (len(st), len(ev), [len(r) for r in ev]))
raw = fq.gain_flicker(seg, lum[base_i:base_i + 25], gmin=0.05)
print("   同一段原始素材（不动它）台阶 %d  事件 %d" % (len(raw[0]), len(raw[1])))

# 对照 B：横移一块模拟摇镜（亮度不变、内容动）——必须放过。
grids = seg.reshape(25, 16, 16)
pan = np.stack([np.roll(grids[k], k, axis=1) for k in range(25)])
st2, ev2 = fq.gain_flicker(pan.reshape(25, 256), lum[base_i:base_i + 25], gmin=0.05)
print("== 对照 B（合成摇镜：整幅横移、亮度不动）台阶 %d  事件 %d  ← 应为 0/0"
      % (len(st2), len(ev2)))
if st2:
    print("   误报的台阶：%s" % [[round(x[1], 3), round(x[2], 3), round(x[3], 3)]
                                for x in st2[:6]])

# 对照 C：真实素材里那段被粗筛点名的摇镜，直接喂进来（不是合成，是成片本身）。
pan_real = blocks[985:1019]
st3, ev3 = fq.gain_flicker(pan_real, lum[985:1019], gmin=0.05)
print("== 对照 C（成片真实摇镜 985~1018）台阶 %d  事件 %d  ← 粗筛在这里报了 36 灰阶的闪"
      % (len(st3), len(ev3)))
print("\n结论自查：A 必须 >0（门槛活着），B/C 必须 =0（运镜不背频闪的锅）。")
