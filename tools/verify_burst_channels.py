# -*- coding: utf-8 -*-
"""噪声爆的**分声道**归因探针（纯离线，不碰 GPU）。

来历：`audio_master.noise_bursts` 早先第一步是 `np.mean(x, axis=0)` 把两声道混成一团，
混音之后只知道"这里响了"，不知道**一条腿响还是两条腿都响** —— 而这两条路性质完全不同：

  * 两条腿同刻响 → 声源/解码本身带的东西（模型抽风，本包只能报，要修只能重渲）
  * 只有一条腿响 → 我们自己的写入/交织出了问题（**本包可修**）

而且混音会把单侧毛刺压低 6 dB，实测真能漏检。所以上面这段已改成逐声道跑判据 +
跨声道合并（`hits[i]["channels"]`），本探针现在做的是**复核**：拿出厂口径和"手动
先混音"的老口径对同一份 WAV 各测一遍，看老口径漏了什么、新口径的归因对不对。

分段 WAV 是 2 声道 packed float32（tag 3, 32 kHz），Python 的 `wave` 读不了，
照旧手工解 RIFF。跑法::

    D:/.../python_embeded/python.exe tools/verify_burst_channels.py seg_01 seg_02
"""
import importlib.machinery
import importlib.util
import os
import struct
import sys
import types

import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")

_pkg = types.ModuleType("amstubCH")
_pkg.__path__ = [PKG]
sys.modules["amstubCH"] = _pkg
_c = types.ModuleType("amstubCH.common")
_c.log = lambda *a, **k: None
sys.modules["amstubCH.common"] = _c
_name = "amstubCH.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)


def read_f32_wav(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", path
    pos = 12
    fmt = data = None
    while pos + 8 <= len(raw):
        cid = raw[pos:pos + 4]
        size = struct.unpack("<I", raw[pos + 4:pos + 8])[0]
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    tag, channels, rate, _bps, _align, bits = fmt
    assert tag == 3 and bits == 32, "非 float32 PCM: tag=%d bits=%d" % (tag, bits)
    x = np.frombuffer(data, dtype="<f4").astype(np.float64)
    return x.reshape(-1, channels).T, int(rate)   # (C, N)


def _spans(hits):
    return [(round(h["start"], 3), round(h["end"], 3)) for h in hits]


def _overlap(a, b, pad=0.030):
    """两组命中区间是否有指同一处的（30 ms 容差，跟 merge 口径一致）。

    `a`/`b` 都是 span 列表；传单个 span 元组会炸（x 变成 float），调用处一律包成列表。
    """
    return any(x[0] - pad <= y[1] and y[0] - pad <= x[1] for x in a for y in b)


def one(seg):
    path = os.path.join(RUN, seg + ".wav")
    if not os.path.exists(path):
        print("%s: 没有 WAV" % seg)
        return
    wave, rate = read_f32_wav(path)
    ch = wave.shape[0]
    dur = wave.shape[-1] / float(rate)
    L, R = wave[0], wave[1] if ch > 1 else wave[0]
    diff, summ = L - R, L + R
    rd = float(np.sqrt(np.mean(diff ** 2)) / (np.sqrt(np.mean(summ ** 2)) + 1e-12))
    print("%s: %dch × %d @ %d Hz = %.3fs" % (seg, ch, wave.shape[-1], rate, dur))
    print("   peak L/R = %.4f / %.4f   rms L/R = %.5f / %.5f"
          % (abs(L).max(), abs(R).max(), np.sqrt((L ** 2).mean()), np.sqrt((R ** 2).mean())))
    print("   L==R 逐样本相同: %s   rms|L-R|/rms|L+R| = %.4f   corr(L,R) = %.4f"
          % (bool(np.array_equal(L, R)), rd,
             float(np.corrcoef(L, R)[0, 1]) if ch > 1 else 1.0))

    hits = am.noise_bursts(wave, rate)                 # 出厂口径（已逐声道）
    legacy = am.noise_bursts(np.mean(wave, axis=0), rate)   # 老口径：先混音
    per = []
    for i in range(ch):
        per.append(_spans(am.noise_bursts(wave[i:i + 1], rate)))
    print("   出厂命中 %d 处 %s" % (len(hits), [(s, e, h.get("channels"))
                                                for (s, e), h in zip(_spans(hits), hits)]))
    print("   老口径（先混音）命中 %d 处 %s%s"
          % (len(legacy), _spans(legacy),
             "   ← 漏了 %d 处" % (len(hits) - len(legacy)) if len(hits) > len(legacy) else ""))
    for i, name in enumerate("LR"[:ch]):
        print("   %s 单腿命中 %d 处 %s" % (name, len(per[i]), per[i]))

    if ch > 1:
        both = [h for h in hits if len(h.get("channels") or []) > 1]
        solo = [h for h in hits if len(h.get("channels") or []) == 1]
        print("   判定: 双腿 %d   单腿 %d" % (len(both), len(solo)))
        # ★ 2026-12-05：这里原来一律写"先查写入/交织"，是拿合成 fixture 的结论当真实
        #   素材的结论。seg_05 3.920s 第一次以"单侧"落到真实文件，带通一比两腿同源
        #   （能量比 0.92），指认本包就是冤枉代码。改成引用出厂口径同一套量。
        real_solo = [h for h in solo if (am._burst_solo_share(h) or {}).get("solo")]
        diluted = [h for h in solo if h not in real_solo]
        if real_solo:
            print("   ⚠ 真·单侧命中 %d 处 —— 另一腿带通后确实没有，先查写入/交织"
                  % len(real_solo))
        if diluted:
            for h in diluted:
                lone = am._burst_solo_share(h) or {}
                print("   单腿过门 %d 处但两腿同源（带通能量比 %.2f、相关 %.2f）"
                      " —— 低频稀释，不是写坏" %
                      (len(diluted), lone.get("rms_ratio", -1.0), lone.get("corr", -1.0)))
                break
        elif both and not real_solo:
            print("   双声道同刻命中 —— 声源侧，本包只能报不能修")
        print("   出厂说明句: %s" % (am.noise_burst_note(hits, rate,
                                                        duration_s=dur, channels=ch)
                                     or "（None）"))

    # 高频占比按声道分开算：一条腿全程发尖、另一条腿干净，混音是看不出来的
    for i, name in enumerate("LR"[:ch]):
        x = wave[i]
        win, hop = int(0.020 * rate), int(0.010 * rate)
        n = 1 + (len(x) - win) // hop
        idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
        fr = x[idx]
        sp = np.abs(np.fft.rfft(fr * np.hanning(win), axis=1)) ** 2
        fq = np.fft.rfftfreq(win, 1.0 / rate)
        tot = sp.sum(axis=1)
        share = np.where(tot > 0, sp[:, fq >= 8000.0].sum(axis=1) / tot, 0.0)
        pk = np.abs(fr).max(axis=1)
        hot = pk >= 0.02
        print("   %s: >8kHz 占比 中位 %.3f / p95 %.3f（有效窗 %d）"
              % (name, float(np.median(share[hot])) if hot.any() else 0.0,
                 float(np.percentile(share[hot], 95)) if hot.any() else 0.0,
                 int(hot.sum())))
    print()


for seg in (sys.argv[1:] or ["seg_01", "seg_02", "seg_03", "seg_04", "seg_05"]):
    one(seg)
