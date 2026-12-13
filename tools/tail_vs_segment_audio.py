# -*- coding: utf-8 -*-
"""尾巴音频 vs 段音频末 1.625 s：是"没母带"造成的电平差，还是内容真的对不上。

`seg_*.tail.wav` 是下一段渲染的条件信号（按设计**不做母带化**），而 `seg_*.wav` 是
过了 −13 LUFS 归一的交付件。所以两者必然不同 —— 但**差成什么样**性质完全不同：

  * 相关系数≈1、只差一个增益 → 就是母带与否，符合设计；
  * 相关系数低 → 尾巴里的音频跟成片里那 1.625 s 说的不是同一样东西，那下一段开头
    钉的就是错的声音条件，属于交接链的设计故障。

跑法::

    python tools/tail_vs_segment_audio.py seg_01 seg_02
"""
import os
import struct
import sys

import numpy as np

RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")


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
    tag, nch, rate, _b, _a, bps = fmt
    assert tag == 3 and bps == 32, "expected packed float32, got %r" % (fmt,)
    return np.frombuffer(data, dtype="<f4").astype(np.float64).reshape(-1, nch).T.copy(), int(rate)


def db(x):
    return 20.0 * np.log10(max(abs(float(x)), 1e-9))


for name in sys.argv[1:] or ["seg_01", "seg_02"]:
    seg_p = os.path.join(RUN, name + ".wav")
    tail_p = os.path.join(RUN, name + ".tail.wav")
    if not (os.path.isfile(seg_p) and os.path.isfile(tail_p)):
        print("%s: 文件不全" % name)
        continue
    seg, rate = read_wav(seg_p)
    tail, _ = read_wav(tail_p)
    n = tail.shape[1]
    print("\n======== %s  段 %s  尾 %s  @%dHz" % (name, seg.shape, tail.shape, rate))
    for ch in range(min(seg.shape[0], tail.shape[0])):
        a = seg[ch][-n:]
        b = tail[ch]
        rms_a = float(np.sqrt((a ** 2).mean()))
        rms_b = float(np.sqrt((b ** 2).mean()))
        corr = float(np.corrcoef(a, b)[0, 1]) if rms_a > 0 and rms_b > 0 else float("nan")
        gain = rms_b / rms_a if rms_a else float("nan")
        # 去增益之后再比内容形状
        b_norm = b * (rms_a / rms_b) if rms_b else b
        resid = float(np.sqrt(((a - b_norm) ** 2).mean())) / rms_a
        print("  ch%d  rms 段%s dBFS 尾%s dBFS (差 %+.2f dB, 增益 %.3f)  corr %.4f  "
              "去增益后残余 %.1f%%  峰值 段%.3f/尾%.3f"
              % (ch, db(rms_a), db(rms_b), db(rms_b) - db(rms_a), gain, corr,
                 resid * 100.0, float(np.abs(a).max()), float(np.abs(b).max())))
    # 尾巴自己有没有爆音（它是条件信号，坏东西会传染给下一段）
    print("  尾巴长度 %.3fs；段末 %.3fs 起对齐" % (tail.shape[1] / rate,
                                                (seg.shape[1] - tail.shape[1]) / rate))
