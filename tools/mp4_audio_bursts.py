# -*- coding: utf-8 -*-
"""第三个测点：**mp4 里那条 AAC 轨道**——用户真正听到的那一份。

v34 给 save_clip 加了「成片口径」，量的是写盘的 WAV。但交付件是 mp4，音频是 AAC
有损编码（本包没给码率，libavcodec 默认 128k@32kHz 立体声）。近奈奎斯特毛刺正是
AAC 最擅长丢掉的东西：如果编码后毛刺掉到判据之下，「成片口径 1 处」就仍然在虚报，
用户会去重渲一段其实听不出问题的素材。

所以这条量三份，同一套判据：
    母带前（日志第一行） / 落盘 WAV（日志第二行） / mp4 内的 AAC（**没人报过**）

跑法::

    python tools/mp4_audio_bursts.py seg_01 seg_02
"""
import os
import struct
import sys

import av
import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
import importlib.machinery  # noqa: E402
import importlib.util  # noqa: E402
import types  # noqa: E402

_pkg = types.ModuleType("amstub35")
_pkg.__path__ = [PKG]
sys.modules["amstub35"] = _pkg
_nm = "amstub35.audio_master"
_ld = importlib.machinery.SourceFileLoader(_nm, os.path.join(PKG, "audio_master.py"))
am = importlib.util.module_from_spec(importlib.util.spec_from_loader(_nm, _ld))
sys.modules[_nm] = am
_ld.exec_module(am)


def read_wav(path):
    with open(path, "rb") as f:
        blob = f.read()
    i, fmt, data = 12, None, None
    while i + 8 <= len(blob):
        cid = blob[i:i + 4]
        csz = struct.unpack_from("<I", blob, i + 4)[0]
        body = blob[i + 8:i + 8 + csz]
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", body, 0)
        elif cid == b"data":
            data = body
        i += 8 + csz + (csz & 1)
    nch = fmt[1]
    return np.frombuffer(data, dtype="<f4").astype(np.float64).reshape(-1, nch).T.copy(), int(fmt[2])


def decode_mp4_audio(path):
    c = av.open(path)
    st = c.streams.audio[0]
    chunks = []
    for f in c.decode(st):
        a = f.to_ndarray()
        if a.ndim == 1:
            a = a[None]
        chunks.append(np.asarray(a, dtype=np.float64))
    c.close()
    x = np.concatenate(chunks, axis=1)
    rate = int(float(st.rate))
    print("    AAC 流: codec=%s rate=%d layout=%s 解码形状=%s" %
          (st.codec_context.name, rate, getattr(st.layout, "name", "?"), x.shape))
    return x, rate


def report(label, wave, rate):
    hits = am.noise_bursts(wave, rate)
    mono = wave.mean(axis=0) if wave.shape[0] > 1 else wave[0]
    print("  %-14s %d 处  rms %.4f peak %.3f  峰值因子 %.2f dB" %
          (label, len(hits), float(np.sqrt((mono ** 2).mean())),
           float(np.abs(wave).max()),
           20 * np.log10(max(float(np.abs(wave).max()), 1e-9) /
                         max(float(np.sqrt((mono ** 2).mean())), 1e-9))))
    for h in hits:
        print("      %.3f~%.3fs 峰值%.3f 高频占%d%% 声道%s" %
              (h["start"], h["end"], h["peak"], int(round(h["hf_share"] * 100)),
               h.get("channels")))
    return hits


for name in sys.argv[1:] or ["seg_01", "seg_02"]:
    mp4 = os.path.join(RUN, name + ".mp4")
    wav = os.path.join(RUN, name + ".wav")
    print("\n======== %s" % name)
    if os.path.isfile(wav):
        w, r = read_wav(wav)
        report("落盘 WAV", w, r)
    if os.path.isfile(mp4):
        a, r = decode_mp4_audio(mp4)
        if r != (read_wav(wav)[1] if os.path.isfile(wav) else r):
            print("    采样率不一致，跳过对照")
        report("mp4 AAC", a, r)
        if os.path.isfile(wav):
            w, rw = read_wav(wav)
            n = min(w.shape[1], a.shape[1])
            d = w[:, :n] - a[:, :n]
            print("    WAV vs AAC: 相关 %.5f  差值 rms %.5f（信号 rms %.4f）最大互差 %.3f" %
                  (float(np.corrcoef(w[0][:n], a[0][:n])[0, 1]),
                   float(np.sqrt((d ** 2).mean())),
                   float(np.sqrt((w[:, :n] ** 2).mean())), float(np.abs(d).max())))
