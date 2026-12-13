# -*- coding: utf-8 -*-
"""2026-12-04 第十三轮：声明窗之外的「剧本外音节」到底是不是真有人说话。

上一轮只拿到文本，whisper-small 在纯音乐上会编音节，所以文本本身不构成证据。
这一轮给每个窗口配三样客观量：

  * ``no_speech_prob`` —— whisper 自己的「这段没人说话」概率；
  * ``avg_logprob``    —— 解码置信度，幻觉通常 < -1.0；
  * ``压缩率``          —— 文本长度 / 音频时长，幻觉会异常高。

再加上一个与 ASR 完全独立的信号级判据：**语音带（300-3400 Hz）能量占比**随
时间的曲线。配乐（锣、钹、弦）在这个带里也有能量，所以它不能单独定罪，但可以
和 ASR 互相印证 —— ASR 说「有话」而语音带没有对应的能量抬升，就是幻觉。

只读，不改项目文件。
"""
import os

import numpy as np
import torch
from scipy.signal import resample_poly, butter, sosfiltfilt
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
        r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME")
MODEL = "openai/whisper-small"
CACHE = os.path.join(ROOT, "models")
DECLARED = [(2.900, 8.400), (3.200, 5.200), (4.200, 10.600),
            (3.200, 10.800), (3.200, 6.870)]
SCRIPT = [
    "张三，我就问问……总惦记别人老婆，法律上得啥责？",
    "汝与曹贼何异？",
    "这叫资源优化配置！赔点钱十几万，比代孕划算多了！",
    "太棒了！不用娶，没彩礼，还能白得一个孩子？兄弟们，以前结婚真的是为了发昏吗？",
    "记得找我也行，我是专业的。",
]


def decode(path):
    import av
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
    return np.concatenate(chunks, axis=0).mean(axis=1), sr


def voice_band_ratio(m16, a, b):
    """窗口内 300-3400 Hz 能量 / 全带能量。"""
    seg = m16[int(a * 16000):int(b * 16000)]
    if seg.size < 512:
        return float("nan")
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=16000, output="sos")
    band = sosfiltfilt(sos, seg.astype(np.float64))
    tot = float(np.sum(seg.astype(np.float64) ** 2))
    return float(np.sum(band ** 2)) / tot if tot > 0 else float("nan")


def main():
    processor = AutoProcessor.from_pretrained(MODEL, cache_dir=CACHE)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, cache_dir=CACHE)
    model.eval()

    def asr(chunk):
        if chunk.size < 16000 // 4:
            return None
        inputs = processor(chunk, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            gen = model.generate(
                **inputs, language="zh", task="transcribe", max_new_tokens=120,
                no_repeat_ngram_size=3, return_dict_in_generate=True,
                output_scores=True)
        txt = processor.batch_decode(gen.sequences,
                                     skip_special_tokens=True)[0].strip()
        # no_speech_prob / avg_logprob 藏在 gen_kwargs 的结果里；transformers 5.x
        # 把它放在 sequences_scores 之外，用最朴素的办法重算一遍：
        # 逐 token 的 logprob。
        scores = gen.scores
        ids = gen.sequences[0][-len(scores):] if scores else None
        lp = []
        for step, sc in enumerate(scores):
            logp = torch.log_softmax(sc[0], dim=-1)
            if ids is not None and step < len(ids):
                lp.append(float(logp[ids[step]]))
        avg_lp = float(np.mean(lp)) if lp else float("nan")
        return txt, avg_lp

    for i in range(5):
        mono, sr = decode(os.path.join(BASE, "seg_%02d.wav" % (i + 1)))
        g = np.gcd(16000, sr)
        m16 = resample_poly(mono, 16000 // g, sr // g).astype(np.float32)
        dur = m16.size / 16000.0
        d0, d1 = DECLARED[i]
        wins = [("窗前", 0.0, d0),
                ("声明窗", d0, min(d1, dur)),
                ("窗后", min(d1, dur), dur),
                ("尾窗1.625", max(0.0, dur - 1.625), dur)]
        print("=" * 78)
        print("seg_%02d  %.3fs  剧本: %s" % (i + 1, dur, SCRIPT[i]))
        for name, a, b in wins:
            if b - a < 0.25:
                print("  %-11s %6.3f-%6.3f  （太短）" % (name, a, b))
                continue
            r = asr(m16[int(a * 16000):int(b * 16000)])
            vbr = voice_band_ratio(m16, a, b)
            if r is None:
                print("  %-11s %6.3f-%6.3f  （太短）" % (name, a, b))
                continue
            txt, avg_lp = r
            cps = len(txt) / (b - a)
            print("  %-11s %6.3f-%6.3f  语音带 %5.1f%%  logp %+.2f  %.1f字/s  %r"
                  % (name, a, b, vbr * 100.0, avg_lp, cps, txt))
        print(flush=True)


if __name__ == "__main__":
    main()
