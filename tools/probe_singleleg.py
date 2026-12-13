# -*- coding: utf-8 -*-
"""单侧（单腿）噪声爆归因探针 —— 是「写入/交织坏了」还是「声音本来就偏一边」？

来历：`audio_master.noise_burst_note` 对单侧命中的判词是「模型不会只往一只耳朵里塞
毛刺，这形状更像写入/交织出了问题，先查本包再重渲」。那句话写的时候（2026-12-04）**真
实分段里一个单侧命中都没有**，只在合成 fixture 上验证过逻辑分支。本轮 seg_05 出现了第
一个真实单侧命中（3.920~3.940s，仅右声道，突出度 2.3），于是判词第一次落到真实素材上
—— 而它到底对不对，得量，不能拿旧结论顶。

三种可能形状，判据各不相同：

1. **写入/交织坏了** → 整条文件都会有系统性证据，不会只在一个 20ms 窗里。特征：两腿其
   余时间几乎逐样本相同（本该是立体声却 mono 复制），或两腿互为**采样偏移**副本（互相关
   峰值不在 0 lag）。
2. **本包混音/母带链引入** → 分段 WAV（我们写的）里没有、成片 mux 之后才有，或反之。
3. **源侧声像本来就偏右**（军鼓/踩镲/齿音声像） → 同窗另一腿也有高频成分、只是没过
   60% 那道门；全文件 rms|L-R| 明显非零、互相关峰值在 0 lag。

所以这个探针做四件事：全文件立体声特征、命中窗两腿逐样本对照 + 互相关滞后扫描、分段
WAV 与成片音轨同一窗对照（用 mux 前后是否一致排除写入侧）、以及把命中窗左右两腿的高频
占比都算出来。跑法::

    D:/.../python_embeded/python.exe tools/probe_singleleg.py
"""
import importlib.machinery
import importlib.util
import json
import os
import struct
import sys
import types

import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
WAV = os.path.join(RUN, "seg_05.wav")
FILM = os.path.join(RUN, "PROJECT_NAME_FIX3.mp4")
SEG = os.path.join(RUN, "seg_05.mp4")
# seg_05 在成片里的起点：前五段裁掉的头部帧数只影响 seg_02..05，seg_05 的偏移是
# sum(length) - sum(handoff[:4]) 之前四段之和 = 294+153+306+306 = 1059 帧
PREV_FRAMES = 1059
FPS = 24.0
HIT = (3.920, 3.940)          # 出厂口径点名的位置
HF = 8000.0

_pkg = types.ModuleType("amstubSL")
_pkg.__path__ = [PKG]
sys.modules["amstubSL"] = _pkg
_c = types.ModuleType("amstubSL.common")
_c.log = lambda *a, **k: None
sys.modules["amstubSL.common"] = _c
_name = "amstubSL.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name, os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)


def read_f32_wav(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE", path
    pos, fmt, data = 12, None, None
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
    assert tag == 3 and bits == 32, "not packed float32: tag=%d bits=%d" % (tag, bits)
    x = np.frombuffer(data, dtype="<f4")
    return x.reshape(-1, channels).astype(np.float64), int(rate)


def load_mp4_audio(path, start_s=None, dur_s=None):
    """Decode an MP4 audio track to (n, ch) float, optionally a sub-range."""
    import av
    with av.open(path) as container:
        st = next((s for s in container.streams if s.type == "audio"), None)
        if st is None:
            return None, 0
        rate = int(st.rate)
        chunks = []
        first = None
        for frame in container.decode(st):
            t = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
            if start_s is not None:
                if t + frame.samples / rate < start_s - 0.5:
                    continue
                if t > start_s + (dur_s or 99) + 0.5:
                    break
                if first is None:
                    first = t
            arr = frame.to_ndarray().astype(np.float64)
            chunks.append(arr.T if arr.ndim == 2 else arr.reshape(-1, 1))
        if not chunks:
            return None, rate
        x = np.concatenate(chunks, axis=0)
        if start_s is not None and first is not None:
            off = int(round((start_s - first) * rate))
            n = int(round((dur_s or x.shape[0] / rate) * rate))
            x = x[max(0, off):max(0, off) + n]
        return x, rate


def hf_share(x, rate, lo=HF):
    """Fraction of window energy above ``lo`` (same 1024-pt window as the detector)."""
    w = 1024
    if x.shape[0] < w:
        return 0.0
    seg = x[:w] * np.hanning(w)
    p = np.abs(np.fft.rfft(seg)) ** 2
    f = np.fft.rfftfreq(w, 1.0 / rate)
    tot = float(p.sum())
    return 0.0 if tot <= 0 else float(p[f >= lo].sum() / tot)


def xcorr_lag(a, b, max_lag=64):
    """Lag (samples) maximising normalised cross-correlation of a against b."""
    best, best_lag = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            u, v = a[lag:], b[:len(b) - lag] if len(b) - lag > 0 else b[:0]
        else:
            u, v = a[:lag], b[-lag:]
        if len(u) < 50:
            continue
        n = float(np.linalg.norm(u) * np.linalg.norm(v))
        if n <= 0:
            continue
        c = float(np.dot(u, v) / n)
        if c > best:
            best, best_lag = c, lag
    return best, best_lag


def main():
    out = {}
    x, rate = read_f32_wav(WAV)
    L, R = x[:, 0], x[:, 1]
    i0 = int(round(HIT[0] * rate))
    i1 = int(round(HIT[1] * rate))
    pad = int(round(0.150 * rate))
    a, b = i0 - pad, i1 + pad

    # ---- 1. 全文件立体声特征（交织/复制坏了的话这里就会露馅）----
    whole = {
        "n": int(x.shape[0]), "rate": rate,
        "identical_samples": int(np.sum(np.abs(L - R) < 1e-9)),
        "identical_share": float(np.mean(np.abs(L - R) < 1e-9)),
        "rms_L": float(np.sqrt(np.mean(L ** 2))), "rms_R": float(np.sqrt(np.mean(R ** 2))),
        "rms_diff_over_sum": float(np.sqrt(np.mean((L - R) ** 2)) /
                                   np.sqrt(np.mean((L + R) ** 2))),
        "corr": float(np.corrcoef(L, R)[0, 1]),
        "best_xcorr_lag_samples": xcorr_lag(L[i0 - rate:i1 + rate], R[i0 - rate:i1 + rate], 64)[1],
        "hf_share_L_whole_median": float(np.median([hf_share(L[k:k + 1024], rate)
                                                    for k in range(0, min(len(L) - 1024, 400 * 1024), 1024)])),
        "hf_share_R_whole_median": float(np.median([hf_share(R[k:k + 1024], rate)
                                                    for k in range(0, min(len(R) - 1024, 400 * 1024), 1024)])),
    }
    out["wav_whole_file_stereo_character"] = whole

    # ---- 2. 命中窗两腿对照 + 局部滞后扫描 ----
    win = {"window_s": [HIT[0], HIT[1]]}
    for nm, ch in (("L", L), ("R", R)):
        seg = ch[a:b]
        win[nm] = {
            "peak": float(np.max(np.abs(seg))),
            "rms": float(np.sqrt(np.mean(seg ** 2))),
            "hf_share": round(hf_share(ch[i0 - 512:i0 - 512 + 1024], rate), 3),
            "hf_share_at_hit": round(hf_share(ch[i0:i0 + (i1 - i0) + 512], rate), 3),
            "rms_over_body_rms": float(np.sqrt(np.mean(seg ** 2)) /
                                        np.sqrt(np.mean(ch ** 2))),
            # 符号逐样本翻转 = 毛刺形状；齿音/镲片也翻，但翻得没那么狠
            "sign_flips_per_sample": float(np.mean(np.diff(np.sign(seg)) != 0)),
        }
    c, lag = xcorr_lag(L[i0:i1], R[i0:i1], 32)
    win["hit_window_xcorr"] = {"corr": round(c, 3), "lag_samples": int(lag),
                               "lag_ms": round(1000.0 * lag / rate, 3)}
    win["energy_ratio_R_over_L"] = float(win["R"]["rms"] / max(win["L"]["rms"], 1e-12))
    out["hit_window_legs"] = win

    # ---- 3. 同一段的成片音轨 / 分段 mp4 音轨里，同一位置还是不是单腿 ----
    # 若分段 WAV 单腿、mux 后双腿（或反过来），才指向写入/封装环节。
    for label, path, st in (("film_mp4", FILM, PREV_FRAMES / FPS + HIT[0] - 0.2),
                            ("seg05_mp4", SEG, HIT[0] - 0.2)):
        y, r2 = load_mp4_audio(path, st, 0.6)
        if y is None:
            out[label + "_audio"] = {"status": "no audio track"}
            continue
        yy = y[:, :2] if y.shape[1] >= 2 else np.repeat(y, 2, axis=1)
        # 找 0.6s 窗里能量最高的 20ms 子窗，报两腿峰值
        hop = max(1, int(0.02 * r2))
        e = [float(np.sum((yy[k:k + hop] ** 2).sum(axis=1)))
             for k in range(0, max(1, len(yy) - hop), hop)]
        k = int(np.argmax(e)) * hop if e else 0
        out[label + "_audio"] = {
            "rate": r2, "channels": int(y.shape[1]),
            "peak_L": float(np.max(np.abs(yy[k:k + hop, 0]))),
            "peak_R": float(np.max(np.abs(yy[k:k + hop, 1]))),
            "peak_ratio_R_over_L": float(np.max(np.abs(yy[k:k + hop, 1])) /
                                         max(np.max(np.abs(yy[k:k + hop, 0])), 1e-12)),
        }

    # ---- 4. 出厂判据在这一段实际给了什么（复核 channels 字段）----
    # 注意形状：`noise_bursts` 吃 (C,N)，`read_f32_wav` 给的是 (N,C)。传反了
    # `_burst_channels` 会因为最后一维 = 2 < 16 直接返回 None → 空列表，那是
    # "没测"而不是"没爆"（第一次跑就踩了这个，所以这里写明白）。
    hits = am.noise_bursts(x.T.astype(np.float32), rate)
    legacy = am.noise_bursts(x.mean(axis=1).astype(np.float32), rate)
    out["detector_hits"] = [{"start": round(h["start"], 3), "end": round(h["end"], 3),
                             "peak": round(h["peak"], 3), "channels": h.get("channels"),
                             "prominence": (None if h.get("prominence") is None or
                                            not np.isfinite(h["prominence"])
                                            else round(float(h["prominence"]), 2))}
                            for h in hits]
    out["legacy_mix_hits"] = [[round(h["start"], 3), round(h["end"], 3)] for h in legacy]
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
