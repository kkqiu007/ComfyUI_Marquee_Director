# -*- coding: utf-8 -*-
"""scratch: 带通口径下的三组合成 + 真实 seg_05，量「另一腿到底有没有这颗毛刺」。"""
import importlib.machinery
import importlib.util
import os
import struct
import sys
import types
import numpy as np

PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director/marquee_director"
WAV = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3/seg_05.wav")
_pkg = types.ModuleType("amstubSC"); _pkg.__path__ = [PKG]; sys.modules["amstubSC"] = _pkg
_c = types.ModuleType("amstubSC.common"); _c.log = lambda *a, **k: None
sys.modules["amstubSC.common"] = _c
_n = "amstubSC.audio_master"
_ld = importlib.machinery.SourceFileLoader(_n, os.path.join(PKG, "audio_master.py"))
am = importlib.util.module_from_spec(importlib.util.spec_from_loader(_n, _ld))
sys.modules[_n] = am; _ld.exec_module(am)

RATE = 32000


def _tone(freq, seconds, amp=0.3, rate=RATE, phase=0.0):
    return amp * np.sin(2.0 * np.pi * freq * np.arange(int(round(seconds * rate))) / rate + phase)


def _burst(seconds=0.04, amp=0.6):
    n = int(round(seconds * RATE))
    rng = np.random.default_rng(7)
    return amp * ((-1.0) ** np.arange(n)) * rng.uniform(0.4, 1.0, n)


def _inject(w, t, s):
    out = w.astype(float, copy=True)
    i = int(round(t * RATE))
    out[i:i + len(s)] += s
    return out


def show(tag, wave):
    hits = am.noise_bursts(wave, RATE)
    for h in hits:
        hf = h.get("leg_hf") or {}
        ls = h.get("leg_stats") or {}
        lone = am._burst_solo_share(h)
        print("%-28s ch=%s  带通rms=%s  比值=%.3f 相关=%.3f  solo=%s  峰值比=%s hf占比比=%s"
              % (tag, h["channels"],
                 {k: round(v["rms"], 4) for k, v in hf.items()},
                 -1.0 if not lone else lone["rms_ratio"],
                 -1.0 if not lone else lone["corr"],
                 None if lone is None else lone["solo"],
                 None if lone is None else round(lone["quiet_peak_ratio"], 3),
                 None if lone is None else (round(lone["quiet_hf_share"], 3),
                                            round(lone["loud_hf_share"], 3))))
        note = am.noise_burst_note(hits, RATE, channels=2)
        seg = note.split("：", 1)[1].split("。判据")[0]
        print("      tag: %s" % seg)
        for marker in ("先查本包再重渲", "同一颗毛刺"):
            if marker in note:
                print("      判词: %s" % marker)
    if not hits:
        print("%-28s 无命中" % tag)
    return hits


base = _tone(150.0, 4.0, 0.25)
b = _burst(0.04, 0.60)
# A 只注入一条腿
show("A 注入单腿", np.stack([_inject(base, 2.0, b), base]))
# B 两腿同毛刺，另一腿叠 60 Hz 低频把 hf_share 稀释到没过门
show("B 双腿同源+低频稀释",
     np.stack([_inject(base, 2.0, b),
               _inject(_inject(base, 2.0, b), 1.9, _tone(60.0, 0.3, 0.8))]))
show("B2 低频更重",
     np.stack([_inject(base, 2.0, b),
               _inject(_inject(base, 2.0, b), 1.9, _tone(60.0, 0.3, 1.6))]))
# C 两腿同毛刺、音量 0.7 倍
show("C 双腿同源+衰减0.7",
     np.stack([_inject(base, 2.0, b), _inject(base, 2.0, b * 0.7)]))
# D 两腿同毛刺、音量 0.4 倍
show("D 双腿同源+衰减0.4",
     np.stack([_inject(base, 2.0, b), _inject(base, 2.0, b * 0.4)]))
# E 双腿同毛刺同音量
show("E 双腿逐字相同", np.stack([base, base]) * 0 + np.stack(
    [_inject(base, 2.0, b), _inject(base, 2.0, b)]))

# 真实 seg_05：手工解 32-bit float WAV（tag 3），形状 (N,C) → (C,N)
raw = open(WAV, "rb").read()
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
ch = fmt[1]
x = np.frombuffer(data, dtype="<f4").reshape(-1, ch).T.astype(float)
print("real seg_05: ch=%d n=%d" % (ch, x.shape[1]))
show("REAL seg_05", x)
