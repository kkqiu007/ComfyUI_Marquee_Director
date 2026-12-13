# -*- coding: utf-8 -*-
"""2026-12-04 第四轮：爆音到底是什么内容（只读）。

上一轮看到 seg_01 / seg_02 的最大跳变不是孤立单点，而是**成串**的近奈奎斯特
满幅摆动（例如 seg_01@4.535s 邻域 -0.06,0.076,0.003,-0.167,0.297,0.105,-0.6,0.001,0.282…），
而 >8k 能量占比整体只有 0.25~0.63% —— 能量集中在少数时刻。这一轮要分清：
  (a) 宽带噪声爆（爆音/噼啪）
  (b) 打击乐的正常瞬态（门摔、锣、钹）
  (c) 重采样/混叠造成的周期性假信号
判据：爆点窗口的分频带能量 + 谱平坦度 + 是否周期性。
"""
import os

import av
import numpy as np

BASE = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
        r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME")
BANDS = [(0, 200), (200, 1000), (1000, 4000), (4000, 8000),
         (8000, 12000), (12000, 16000)]


def decode_audio(path):
    with av.open(path) as box:
        st = box.streams.audio[0]
        sr, ch = int(st.rate), int(st.channels)
        chunks = []
        for fr in box.decode(st):
            arr = fr.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.shape[0] == ch and arr.shape[1] != ch:
                arr = arr.T
            chunks.append(arr.reshape(-1, ch).astype(np.float32))
    return np.concatenate(chunks, axis=0), sr


def band_table(seg, sr):
    spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
    f = np.fft.rfftfreq(seg.size, 1.0 / sr)
    tot = float(spec.sum()) or 1e-12
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(float(spec[m].sum()) / tot)
    flat = float(np.exp(np.mean(np.log(spec[1:] + 1e-12))) /
                 (np.mean(spec[1:]) + 1e-12))
    return out, flat


def bursts(mono, sr, thr=0.3, gap_ms=40):
    """把 |Δ|>=thr 的样本按 40ms 归并成事件，返回 [(t0, t1, n)]。"""
    d = np.abs(np.diff(mono))
    idx = np.nonzero(d >= thr)[0]
    if idx.size == 0:
        return []
    gap = int(sr * gap_ms / 1000.0)
    events, start, prev, cnt = [], idx[0], idx[0], 1
    for i in idx[1:]:
        if i - prev > gap:
            events.append((start, prev, cnt))
            start, cnt = i, 1
        else:
            cnt += 1
        prev = i
    events.append((start, prev, cnt))
    return [(a / float(sr), b / float(sr), n) for a, b, n in events]


def main():
    for name in ("seg_01.wav", "seg_02.wav", "seg_03.wav"):
        p = os.path.join(BASE, name)
        x, sr = decode_audio(p)
        mono = x.mean(axis=1)
        print(f"\n########## {name}  sr={sr} ##########")
        ev = bursts(mono, sr)
        print(f"|Δ|>=0.3 的事件 {len(ev)} 个（40ms 归并）：")
        print("  起(s)    止(s)   时长ms  跳变数  峰值  各频带能量占比(0-200/200-1k/1-4k/4-8k/8-12k/12-16k)  平坦度")
        for t0, t1, n in ev[:14]:
            a = max(0, int((t0 - 0.02) * sr))
            b = min(mono.size, int((t1 + 0.02) * sr))
            seg = mono[a:b]
            bands, flat = band_table(seg, sr)
            pk = float(np.max(np.abs(seg)))
            print(f"  {t0:7.3f} {t1:7.3f} {(t1 - t0) * 1000:6.1f} {n:6d} {pk:6.3f}  "
                  + "/".join(f"{v * 100:5.1f}" for v in bands)
                  + f"   {flat:.3f}")
        # 对照：整段平均
        bands, flat = band_table(mono, sr)
        print("  整段平均                              "
              + "/".join(f"{v * 100:5.1f}" for v in bands) + f"   {flat:.3f}")

        # 周期性：事件间隔
        if len(ev) > 3:
            starts = np.array([e[0] for e in ev])
            gaps = np.diff(starts)
            print(f"  事件间隔(ms)：{np.round(gaps * 1000, 1).tolist()[:12]}")
            # 事件起点对若干候选周期的对齐度
            for per in (32000 / 24.0, 32000 / 12.0, 32000 / 8.0, 1600, 3200, 6400,
                        32000 * 4, 32000 * 2):
                ph = (starts * sr) % per
                ph = np.minimum(ph, per - ph)
                print(f"    周期 {per:9.1f} 样本：距边界中位数 {np.median(ph):7.1f} "
                      f"(随机≈{per / 4:.0f})")


if __name__ == "__main__":
    main()
