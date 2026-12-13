# -*- coding: utf-8 -*-
"""渲染后台词内容质检（2026-12-04，语音侧兜底）。

为什么存在
----------
``subtitle_qc`` 扫的是**画面**上有没有烧字；语音侧全链路**一个校验都没有**。
2026-12-04 用户反馈「台词声音和脚本剧本不一样」，排查结论是：成片台词与实际
送进渲染的剧本 5/5 逐句一致（只有同音字差异），「不一样」来自工作流里一块
显示旧剧本的 ShowText 面板。但排查过程暴露了两件真事：

1. **台词起点普遍早于声明窗**（实测 seg_01/04/05 的窗前就能听到台词，whisper
   逐 token 平均 logprob ≥ −0.12）。声明窗不是真值，按它做的质检都在量错的东西。
2. 「整句没说 / 整句说错 / 段尾多说了话」这三类故障**没有任何自动化手段能发现**，
   只能靠人耳。本模块就是补这个缺口。

设计上的三条硬约束（都是实测逼出来的）
--------------------------------------
* **同音字不算错。** whisper-small 在中文短句上会系统性听错字：实测
  ``汝与曹贼何异`` 被听成 ``如雨草地才合意`` —— 逐字比对是 0/6 命中，
  拼音级是 6 个音节里对 5 个（recall 0.833）。所以相似度一律在**拼音音节**
  序列上算，不看汉字。
* **默认只报告，不拒绝。** 见下面「阈值」的实测表：好段与坏段在
  precision 上分不开（好段最低 0.688，「多说一半」的坏例 0.355，中间没有
  安全的缝）。所以整段 precision **只写进报告、不参与判决**；判决只用
  recall（好段最低 0.833，坏例 0.000，中间有巨大余量）、段尾置信度检查，
  以及**剧本外连段长度**（2026-12-05 补：四段实测好段最长连段 1 音节、
  「多说一句」的坏例 4 音节 —— 量的是连段这个结构量，与 precision 那个比率
  正交，见 :func:`extra_runs`）。
  ``MARQUEE_DIALOGUE_QC=2`` 才让它拒绝并重渲。
* **绝不用网络。** 渲染期间 GPU 被占、且本机外网不可达，所以模型一律
  ``local_files_only=True`` 加载；没有就地模型就是「未验」，不是「干净」。

环境变量
--------
* ``MARQUEE_DIALOGUE_QC``        ``0``=整个质检关闭（默认）；``1``=只报告；
  ``2``=判决不过时由调用方重渲该段。
* ``MARQUEE_DIALOGUE_QC_RETRIES`` ``mode()==2`` 时最多重渲几次，默认 ``1``
  （未做实测校准，见 :func:`max_retries`）。
* ``MARQUEE_DIALOGUE_QC_MODEL``  本地模型目录或 HF 缓存里的 id，默认
  ``openai/whisper-small``。**只从本地加载**。
* ``MARQUEE_DIALOGUE_QC_RECALL`` 剧本音节召回下限，默认 ``0.60``
  （实测好段最低 0.833、坏例 0.000）。
* ``MARQUEE_DIALOGUE_QC_TAIL_LOGP`` 段尾人声判定：whisper 平均 logprob 下限，
  默认 ``-1.0``（实测真笑声 −0.61、配乐幻觉 −1.91 ~ −3.12）。
  ★ 段尾判据还要过第三关：剥掉拟声人声之后必须还剩 ≥2 个像台词的音节
  （见 :func:`tail_extra_speech`）—— 否则剧本自己要求的笑声会被当成
  「多说了一句话」，实测 seg_04 就是这样被误报的。
* ``MARQUEE_DIALOGUE_QC_TAIL_BAND`` 段尾人声判定：300–3400 Hz 能量占比下限，
  默认 ``0.30``（实测真笑声 73.6%、配乐幻觉 1.6%–9.3%）。
* ``MARQUEE_DIALOGUE_QC_TAIL_S`` 段尾窗口秒数，默认 ``1.625``（= 交接重放窗口，
  这一段会被下一段原样回放，所以这里有话等于成片里出现两次）。
* ``MARQUEE_DIALOGUE_QC_EXTRA`` 剧本外**连段**音节下限，默认 ``3``（0=关掉这条
  判决，只写报告）。实测四段：好段最长 1 音节、坏例 4 音节，门槛卡在中间。
  被判上时还要同时满足：剧本 recall ≥ 0.90、剥掉拟声后仍 ≥3 音节、整段
  logprob 过 ``MARQUEE_DIALOGUE_QC_TAIL_LOGP`` 的下限 —— 见 :func:`extra_runs`。
* ``MARQUEE_DIALOGUE_QC_TIMING`` 落点核对与「无台词段人声」滑窗开关，默认 ``1``
  （开）。它**只往报告里加字段**（``timing`` / ``unscripted``），不改 ``verdict``、
  不触发重渲；关掉它能省下每段约 20 次 ASR 调用，代价是那两条盲区重新变瞎。

2026-12-12（第 33 轮）补的两条盲区
----------------------------------
上面第 1 条「起点普遍早于声明窗」当年只是**记在文档里**：``declared_start`` 存进
报告后没有任何一处比对，逐句 recall 是拿**整段转写**去比的（``scan`` 里
``similarity(text, whole)``），所以"提前 1.5 s、压在纯手部特写镜头上开口"这种
落点错误拿满分。现在 :func:`line_timing` 量它。

另一条更严重：**没有 ``<d>`` 的段在跑 ASR 之前就 return**（老代码
``if not lines: return out``），于是"这段剧本没台词"与"这段核对过、是干净的"
在日志里长得一模一样。成片 42.0–44.4 s（seg_06）那句剧本外人声 —— 嘴在动
（下半脸逐帧差分 0.0107 vs 该段中位 0.0035）、转写是一串无意义字 —— 就是这样
以 ``skipped`` 交付的。现在无台词段照样跑滑窗，结果进 ``unscripted``。
"""

import math
import os
import re

from .core.log import warn

#: 进程级模型与"试过了"标记（见 _model）。
_MODEL = None
_MODEL_TRIED = False
_MODEL_REASON = ""

#: 剧本台词：``[Shot N] At 00:02.900 ... (S1) <d>[Chinese] 原文</d>``
_SHOT_RE = re.compile(r"^\s*\[Shot\s+(\d+)\]\s*(?:At\s+)?(\d+):(\d+(?:\.\d+)?)?",
                      re.I)
_DIALOG_RE = re.compile(r"<d\b[^>]*>(.*?)</d>", re.S | re.I)
#: 台词**自带**的交付窗：``</d> from 00:04.300 to 00:08.500, slow and clenched …``。
#: ★ 2026-12-12（第 33 轮）此前没人解析它 —— ``extract_lines`` 只认 ``[Shot N] At``，
#: 于是"这句话该在什么时候说完"这条信息在 QC 里根本不存在，落点偏移自然量不出来。
_WINDOW_RE = re.compile(r"\bfrom\s+(\d+):(\d\d(?:\.\d+)?)\s+to\s+(\d+):(\d\d(?:\.\d+)?)",
                        re.I)
#: 语言标签 ``[Chinese]`` / ``[Japanese]`` —— 只取台词正文。
_LANG_TAG_RE = re.compile(r"^\s*\[[A-Za-z][A-Za-z\- ]*\]\s*")
#: 分镜正文到此为止；下面这些是段尾纪律与声音设计块，不含台词。
_FOOTER_RE = re.compile(
    r"^\s*(AFTER THE LAST LINE|overall_soundscape|non_diegetic_music|"
    r"Hard rule for this whole film)\b", re.I)

#: 只保留汉字与字母数字（标点不参与拼音比对）。
_KEEP_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")

#: **非语言人声**的拟声字（笑、喘、叹、咳、惊呼）。段尾窗口里出现这些**不算**
#: 「多说了一句台词」：剧本自己就会要求角色笑。★ 2026-12-04 实测误报：seg_04
#: 的提示词写着 ``cracking into laughter``，段尾 1.625 s 里的「哈哈哈哈」被
#: whisper 以 logprob -0.43 / 语音带 51.2% 听出来 —— 两个判据都稳稳过了线，
#: 于是这道门会把一段**完全符合剧本**的片子判成 mismatch，mode 2 下白烧
#: 7-13 分钟显卡。判据只认**像台词的音节**（剥掉这些字之后还剩 ≥2 个）。
_VOCAL_RE = re.compile(r"[哈呵嘿嘻呼嗯啊哦呃哎咦呀哟唔呜嗷诶欸嘘咳哼]+")


def mode():
    """``0`` 关闭 / ``1`` 只报告 / ``2`` 判决不过就重渲。"""
    try:
        return max(0, min(2, int(os.environ.get("MARQUEE_DIALOGUE_QC", "0"))))
    except (TypeError, ValueError):
        return 0


def max_retries():
    """``mode()==2`` 时判决不过最多重渲几次（默认 1）。

    默认只给 1 次：一次重渲是 7-13 分钟显卡时间，而这个上限**没有实测校准**
    （字幕那道门是 2→3 校准过的）。换种子能不能修好「说错台词」取决于模型把
    台词当成什么在生成 —— 若某段的错是提示词层面的（剧本本身写坏了），重渲
    只会再错一次，那就该让 ``exhausted`` 亮出来给人看，而不是拿显卡去撞。
    """
    try:
        return max(0, int(os.environ.get("MARQUEE_DIALOGUE_QC_RETRIES", "1")))
    except (TypeError, ValueError):
        return 1


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _model_id():
    return (os.environ.get("MARQUEE_DIALOGUE_QC_MODEL") or "").strip() \
        or "openai/whisper-small"


def unavailable_reason():
    """最近一次 :func:`available` 判定为不可用的原因（可用时为空串）。"""
    return _MODEL_REASON


def _model():
    """整个进程只加载一次模型；失败只提示一次，不每段刷屏。"""
    global _MODEL, _MODEL_TRIED, _MODEL_REASON
    if _MODEL is not None:
        return _MODEL
    if _MODEL_TRIED:
        return None
    _MODEL_TRIED = True
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except Exception as exc:
        _MODEL_REASON = "transformers 不可用（%s）" % exc
        warn("dialogue QC: ⚠ %s —— 台词内容质检**已失效**：本轮不核对语音，"
             "说错/漏说的台词会原样交付", _MODEL_REASON)
        return None
    try:
        import pypinyin  # noqa: F401
    except Exception as exc:
        _MODEL_REASON = "pypinyin 不可用（%s）" % exc
        warn("dialogue QC: ⚠ %s —— 没有拼音就无法容忍同音字，质检**已失效**。"
             "装上即恢复：python_embeded\\python.exe -m pip install pypinyin",
             _MODEL_REASON)
        return None
    mid = _model_id()
    try:
        processor = AutoProcessor.from_pretrained(mid, local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(mid,
                                                         local_files_only=True)
        model.eval()
    except Exception as exc:
        _MODEL_REASON = "本地没有模型 %s（%s）" % (mid, type(exc).__name__)
        warn("dialogue QC: ⚠ %s —— 台词内容质检**已失效**：本轮不核对语音。"
             "把 whisper-small 放进本地缓存，或用 "
             "MARQUEE_DIALOGUE_QC_MODEL 指向本地目录；"
             "可用 MARQUEE_DIALOGUE_QC=0 显式关闭", _MODEL_REASON)
        return None
    _MODEL = (processor, model)
    _MODEL_REASON = ""
    return _MODEL


def available():
    """台词内容质检现在**能不能真跑**。

    调用方必须区分「核对过且一致」和「压根没核对」—— :func:`scan` 在不可用时
    返回 ``verdict="skipped"``，两者在结论上完全相反（``subtitle_qc`` 2026-12-04
    就是因为分不清这两态，把烧字段当干净交付了）。
    """
    return _model() is not None


# ---------------------------------------------------------------------------
# 文本侧
# ---------------------------------------------------------------------------
def _extract_lines(shot_prompt):
    """``[(声明起点秒, 声明终点秒或 None, 台词正文), ...]`` —— :func:`extract_lines` 的本体。

    ★ 2026-12-12（第 33 轮）多抽一个**声明终点**：台词块自己带着
    ``from 00:03.400 to 00:09.600`` 这样的交付窗（在 ``</d>`` 之后 ~600 字符处，
    隔着一整句 AUDIO-ONLY 禁令），而 ``[Shot N] At`` 只给起点。S04 那句的窗口
    尾巴（9.6 s）**超出**了它所在段的长度（8.0 s）—— 没有终点就永远看不见这件事。
    """
    lines = []
    cur_start = None
    for raw in (shot_prompt or "").splitlines():
        if _FOOTER_RE.match(raw):
            break
        m = _SHOT_RE.match(raw)
        if m:
            mm, ss = m.group(2), m.group(3)
            cur_start = int(mm) * 60.0 + (float(ss) if ss else 0.0)
        if "<d" not in raw.lower():
            continue
        for dm in _DIALOG_RE.finditer(raw):
            body = _LANG_TAG_RE.sub("", dm.group(1)).strip()
            if not body:
                continue
            wm = _WINDOW_RE.search(raw, dm.end())
            end = None
            if wm:
                end = int(wm.group(3)) * 60.0 + float(wm.group(4))
            start = cur_start if cur_start is not None else (
                int(wm.group(1)) * 60.0 + float(wm.group(2)) if wm else None)
            lines.append((start, end, body))
    return lines


def extract_lines(shot_prompt):
    """从一段的分镜提示词里抽出 ``[(声明起点秒, 台词正文), ...]``。

    只认 ``[Shot N] At MM:SS.mmm`` 开头的块；段尾纪律块（``AFTER THE LAST LINE``
    等）之后的文字一律不算 —— 那里面没有台词，但留着会把最后一镜的时间码
    错配给后面的文字。需要台词**终点**时用 :func:`_extract_lines`。
    """
    return [(start, text) for start, _end, text in _extract_lines(shot_prompt)]


def _norm(text):
    return "".join(_KEEP_RE.findall(text or ""))


def _syllables(text):
    """拼音音节序列。汉字→拼音，字母数字串整体算一个 token。"""
    from pypinyin import lazy_pinyin
    return lazy_pinyin(_norm(text))


def _lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _lcs_matched_indexes(a, b):
    """LCS 的**回溯**版本：返回 ``b`` 里被 ``a`` 按序吃掉的那些下标集合。

    :func:`_lcs` 只要长度，:func:`extra_runs` 需要知道"是谁匹配了谁"才能把
    听到的音节里**剩下的那些**挑出来。dp 表与 :func:`_lcs` 同阶（剧本与转写
    都在几十字节量级，两千个格子，代价可以忽略），回溯的平局取舍与自底向上
    那版不必一致 —— 只要长度对、下标合法就够用。
    """
    n, m = len(a), len(b)
    if not n or not m:
        return set()
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = (dp[i + 1][j + 1] + 1 if a[i] == b[j]
                        else max(dp[i + 1][j], dp[i][j + 1]))
    out = set()
    i = j = 0
    while i < n and j < m:
        if a[i] == b[j]:
            out.add(j)
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def similarity(script, heard):
    """拼音音节级的 ``(recall, precision, sim)``。

    * ``recall``    剧本音节有多少按序出现在听到的内容里 —— 「这句念了没」。
    * ``precision`` 听到的内容里有多少是剧本 —— 「有没有多说」。
      ★ 实测这个量在好段（最低 0.688）和「多说一半」的坏例（0.355）之间
      **没有安全的缝**，所以它只进报告、不参与判决。
    * ``sim``       编辑距离相似度，仅供人读。
    """
    s, h = _syllables(script), _syllables(heard)
    if not s:
        return None
    if not h:
        return {"recall": 0.0, "precision": 0.0, "sim": 0.0,
                "script_syllables": len(s), "heard_syllables": 0}
    common = _lcs(s, h)
    dist = _edit(s, h)
    return {"recall": common / float(len(s)),
            "precision": common / float(len(h)),
            "sim": max(0.0, 1.0 - dist / float(max(len(s), len(h)))),
            "script_syllables": len(s), "heard_syllables": len(h)}


def _edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------
# 音频侧
# ---------------------------------------------------------------------------
def _read_mono16(path):
    """读整条音轨 → (16 kHz 单声道 float32, 原始采样率)。失败抛异常。"""
    import av
    import numpy as np
    from scipy.signal import resample_poly

    with av.open(path) as box:
        stream = box.streams.audio[0]
        rate, channels = int(stream.rate), int(stream.channels)
        chunks = []
        for frame in box.decode(stream):
            arr = frame.to_ndarray()
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.shape[0] == channels and arr.shape[1] != channels:
                arr = arr.T
            # ★ 2026-12-05（第 7 轮）：整型样本必须先归一。`to_ndarray()` 跟着解码
            #   格式走：AAC→fltp 是 float（±1 上下），pcm_s16le 是 int16 —— 直接
            #   astype(float32) 的话幅度是 **32768 倍**，whisper 收到一片饱和噪声，
            #   转写出垃圾 → 假 mismatch，语音带占比那道门也跟着失真。
            #   本包写的是 pcm_f32le，所以这条路今天没被踩到；段边车一旦被别的
            #   工具转成 16-bit，它就是下一个 seg_02 级的"看着像模型的问题"。
            if np.issubdtype(arr.dtype, np.integer):
                arr = arr / 32768.0
            chunks.append(arr.reshape(-1, channels).astype(np.float32))
    if not chunks:
        raise ValueError("音轨为空")
    mono = np.concatenate(chunks, axis=0).mean(axis=1)
    if rate != 16000:
        g = math.gcd(16000, rate)
        mono = resample_poly(mono, 16000 // g, rate // g)
    return mono.astype(np.float32), rate


def _asr(processor, model, chunk):
    """转写一段 16 kHz 音频 → ``(文本, 逐 token 平均 logprob)``。"""
    import torch
    if chunk.size < 16000 // 4:
        return "", float("nan")
    inputs = processor(chunk, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        gen = model.generate(**inputs, language="zh", task="transcribe",
                             max_new_tokens=120, no_repeat_ngram_size=3,
                             return_dict_in_generate=True, output_scores=True)
    text = processor.batch_decode(gen.sequences,
                                  skip_special_tokens=True)[0].strip()
    scores, ids = gen.scores, gen.sequences[0]
    if scores:
        ids = ids[-len(scores):]
    lps = []
    for step, sc in enumerate(scores or []):
        logp = torch.log_softmax(sc[0], dim=-1)
        if step < len(ids):
            lps.append(float(logp[ids[step]]))
    avg = sum(lps) / len(lps) if lps else float("nan")
    return text, avg


def _voice_band_ratio(chunk):
    """300–3400 Hz 能量占全带能量的比例 —— 与 ASR 互为印证的独立判据。"""
    import numpy as np
    from scipy.signal import butter, sosfiltfilt
    if chunk.size < 512:
        return float("nan")
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=16000, output="sos")
    x = chunk.astype(np.float64)
    total = float(np.sum(x * x))
    if total <= 0.0:
        return float("nan")
    return float(np.sum(sosfiltfilt(sos, x) ** 2)) / total


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def lexical_tail(text):
    """段尾文本里**真正像台词**的部分（剥掉纯拟声人声）。

    「哈哈哈哈」→ ``""``（不是台词）；「我看你」→ ``"我看你"``；
    「哈哈好啊」→ ``"好"``（笑完之后多了一个音节，够不上「多说了一句」）。
    """
    return _VOCAL_RE.sub("", _norm(text))


def tail_extra_speech(text, avg_logprob, voice_band, script_recall,
                      logp_floor, band_floor, min_lexical=2):
    """段尾窗口是否检出**剧本外的台词**。返回 ``(extra_speech, lexical)``。

    三个条件全中才算：① whisper 听得够确信（``avg_logprob >= logp_floor``）；
    ② 300–3400 Hz 能量占比够高（``voice_band >= band_floor``，排除配乐幻觉）；
    ③ 剥掉拟声之后还剩 ``>= min_lexical`` 个像台词的音节，且这些音节不是
    剧本里本来就有的（``script_recall < 0.5``）。

    ①② 是与 ASR 互为印证的独立判据（实测真笑声 logprob -0.61 / 语音带 73.6%，
    配乐幻觉 -1.91 ~ -3.12 / 1.6%–9.3%）；③ 是为了不把剧本要求的笑声当成
    「多说了一句话」—— 见 ``_VOCAL_RE`` 的实测误报。
    """
    lex = lexical_tail(text)
    confident = bool(text) and avg_logprob == avg_logprob \
        and avg_logprob >= logp_floor and voice_band == voice_band \
        and voice_band >= band_floor
    extra = bool(confident and len(lex) >= min_lexical and script_recall < 0.5)
    return extra, lex


# ---------------------------------------------------------------------------
# ★★ 2026-12-13 ASR 幻觉对照：这串字是**音频说的**，还是**解码器先验说的**？
#
# 触发这件事的是同一句「字幕by索兰娅」。它从 2026-12-03 起被记过两次相反的账：
# ``docs/selfcheck-2026-12-03-v26.md:260`` 判它是「Whisper 在弱语音/底噪下常见的短
# 文本幻觉，不构成演员说了这话的证据」；2026-12-13 却按**真声音**给它写了提示词禁令
# （``prompt_pack._RETIRED_VOICE_WATERMARK_BAN_EN``，当天即撤回，理由与数字见那边），
# mode 2 还照它自动重渲 —— v9 seg_02
# 换种子重渲一次（约 14 分钟显卡），manifest 里那串字**一模一样**还在。禁令挡不住的
# 东西有两种可能：模型真在声音里带了水印，或者转写根本不代表声音。多跑几遍 ASR 分不开
# 它们（两边都能解释"照旧"），**把语音内容换掉、看转写跟不跟着变**才分得开。
#
# 第一版探针只用「−30 dB / 400 Hz 低通 / 倒放」下过结论，随后被自己的回归**部分证伪**：
# v7 seg_01 的段尾窗在 400 Hz 低通之后换了字（「我愛你」），那正是真声音该有的行为。
# 于是做了完整的九条件矩阵（``diag/watermark_matrix.py``，同一份 whisper-small、
# 同一套 ``_asr``；[同]=与原样一字不差，[换]=变了；数字是平均 logprob）：
#
# | 条件（都保持窗长）        | v7 seg_01 尾        | v9 seg_02 尾        | v7 seg_02 4.8–8.0s（**真台词**） |
# |--------------------------|---------------------|---------------------|----------------------------------|
# | 1 原样                   | 字幕by索兰娅 −0.73  | 字幕by索兰娅 −0.64  | 张三我就问问总惦记别人老婆 −0.11 |
# | 2 400 Hz 低通            | [换]「我愛你」−2.12 | [同] −0.71          | [换] −0.93                        |
# | 3 1200 Hz 低通           | [换]「好」−2.65     | [同] −0.64          | [换] −0.37                        |
# | 4 −30 dB                 | [换]「好」−2.60     | [换]「你」−3.06     | [换] −0.08                        |
# | 5 倒放                   | [同] −0.65          | [同] −0.61          | [换] −2.24                        |
# | 6 300–3400 Hz 带通       | [同] −0.63          | [同] −0.64          | [同] −0.18                        |
# | **7 带限噪声（同 RMS）** | **[同] −0.68**      | **[同] −0.70**      | **[换]「小小小」−2.96**           |
# | 9 纯静音                 | [换]「你不要再說了」−2.36 | 同左 −2.36   | 同左 −2.36                        |
#
# ★ 但 **7 不能用**：那一行配的噪声是**纯带限**（300–3400 Hz 占比 100%），比原窗更"像
# 人声带"，本身就是一次更容易幻觉的输入。把噪声劈成带内/带外两股、按原窗的
# ``_voice_band_ratio`` 重新配平能量（RMS 与语音带占比都对齐：实测 0.0381/0.741 →
# 0.0394/0.662）之后，两个幻觉窗都**不再复现**那串字（v9 seg_02 尾窗转成「小辣椒」）
# —— 所以"换成噪声还照旧"这条证据作废，判据里也不留这一腿。
#
# 真正站得住的是 **5 倒放**：幅度谱一字未动（保谱），只毁掉音素顺序 —— 输入难度完全
# 相同，而话恰恰是靠顺序存在的。8 个窗复量（``diag/watermark_matrix.py`` + 同料手写）：
#
# | 窗                        | 原样 logp | 倒放 logp | 字符串     |
# |---------------------------|-----------|-----------|------------|
# | v7 seg_01 尾 0.5–1.625s   | −0.73     | −0.65     | **一字不差** |
# | v9 seg_02 尾 0.0–1.625s   | −0.64     | −0.61     | **一字不差** |
# | v9 seg_01 尾（「好」）     | −2.63     | −2.94     | **一字不差** |
# | v7 seg_02 4.8–8.0s 真台词 | −0.11     | −2.24     | 换字且崩    |
# | v7 seg_03 3.4–6.4s 真台词 | −0.57     | −1.25     | 换字        |
# | v9 seg_03 3.4–6.4s 真台词 | −0.52     | −2.02     | 换字        |
# | v7 seg_04 7.0–10.0s 真台词| −0.39     | −1.07     | 换字        |
# | v9 seg_04 2.0–5.0s（弱）  | −2.69     | −2.52     | 换字        |
#
# 可疑窗 3/3 不变、真台词 4/4 + 弱窗 1/1 全换 —— 这是唯一一把有分离度又不改变输入难度的
# 尺。据此定三条判据（任一命中即按幻觉降级）：
#   ① 可听度：窗 RMS 低于下限 —— 母带里根本没有听得见的声音（实测 v7 seg_06 尾窗
#      RMS 0.0044 ≈ −47 dBFS，而母带是 −11/−16 LUFS）；
#   ② **倒放不变**（主力）：保谱倒放后剥掉拟声仍一字不差；
#   ③ 低通不变（辅助）：400 Hz 削掉辅音后仍一字不差 —— 实测它能抓 v9 抓不住 v7，
#      所以只作第二条腿，不当唯一依据。
#
# ★ 已知失效模式（不藏）：若某段**真**说了「字幕by索兰娅」，②也会把它按先验降级 ——
#   这条判据依赖的正是"这串字是模型最爱说的"。所以降级**不删证据**：原文与理由一律
#   留在报告里（``summary`` 的「报告项」、``tail.measured_extra_speech``），听到疑似
#   人声仍然只能靠耳朵，见 SKILL.md §6.1 与 README 的 dialogue-QC 一节。
#
# ★★★ 更前置的一条：上面三窗全部住在**画面末尾之后**（见 :func:`scan` 段尾窗那段
#   注释 —— 音频比画面长 1.625 s，拼接时整段裁掉）。窗裁回画面末尾之后，这批假阳性
#   根本不进入判决；幻觉对照是给"裁完还在"的窗兜底的，不是主防线。
# ---------------------------------------------------------------------------
#: 可听度下限（RMS，满幅 1.0）。实测真台词窗 0.092–0.229，幻觉窗 0.0044–0.147；
#: 0.02 ≈ −34 dBFS 只当"确定听不见"的兜底，不承担识别幻觉的职责。
#: ``MARQUEE_DIALOGUE_QC_TAIL_RMS=0`` 关掉这一条。
DEFAULT_HALLUC_RMS = 0.02
#: 低通辅助对照的截止频率（Hz）。``MARQUEE_DIALOGUE_QC_HALLUC_LP=0`` 关掉这一条。
DEFAULT_HALLUC_LP_HZ = 400.0


def _rms(chunk):
    import numpy as np
    x = np.asarray(chunk, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x * x)))


def _lowpass(chunk, fc_hz):
    """6 阶 Butterworth 低通（一次性对照，不做零相位：``lfilter`` 的瞬态正是想要的）。"""
    import numpy as np
    from scipy.signal import butter, lfilter
    nyq = 16000 / 2.0
    fc = max(20.0, min(float(fc_hz), nyq - 1.0))
    b, a = butter(6, fc / nyq, btype="low")
    return np.asarray(lfilter(b, a, np.asarray(chunk, dtype=np.float64)),
                      dtype=np.float32)


def _reversed(chunk):
    """时间倒放。**保谱**对照：幅度谱一字未动，只破坏音素顺序 —— 语言结构本身。

    为什么用它而不是"同 RMS 噪声"：噪声对照连电平带配比一起配平之后（见
    ``diag/watermark_matrix.py`` 的后续复量），v9 seg_02 尾窗的字符串换成了「小辣椒」——
    那说明"换成噪声就照旧"并不成立，先前的结论建立在**没配平频段配比**的带限噪声上，
    是一次"更容易幻觉的输入"，不能算证据。倒放没有这个问题：输入的难度完全相同。
    """
    import numpy as np
    return np.ascontiguousarray(np.asarray(chunk, dtype=np.float32)[::-1])


def asr_hallucination(processor, model, chunk, text, rms_floor=None, lp_hz=None,
                      with_reverse=None):
    """这串转写是不是幻觉。是 → 说明 dict（带 ``why`` 和量到的原始数字）；不是 → ``None``。

    只在**已经要报「剧本外人声」的时候**调用（判决本来就要变了），所以干净段一次
    ASR 都不多花；命中时多 1–2 次 ≤2 s 的转写（实测每次 ~0.3 s），相对一次
    7–14 分钟的重渲可以忽略。

    三条对照（任一命中即算，数字见本模块上方的九条件矩阵与倒放复量）：

    1. **可听度**：``_rms(chunk) < rms_floor`` —— 母带里听不见这个电平的声音。
    2. **倒放不变**（主力）：时间倒放后剥掉拟声的字**仍一字不差**。倒放保谱，输入
       难度一模一样，唯一被毁掉的是音素顺序 —— 而话就是靠顺序存在的。8 窗复量：
       3 个可疑尾窗（字幕by索兰娅 ×2、「好」×1）**全部一字不差**，Δlogprob
       +0.08/−0.31；4 个真台词窗**全部换字并崩**（−0.11→−2.24、−0.57→−1.25、
       −0.52→−2.02、−0.39→−1.07）。
    3. **低通不变**（辅助）：400 Hz 削掉辅音后一字不差。实测抓得住 v9 seg_02 尾窗、
       抓不住 v7 seg_01 尾窗，所以只当第二条腿。

    ★ 已知失效模式：若某段**真**说了模型最爱幻觉的那串字，2/3 会把它一起降级。所以
      这条只能用来"别为它烧显卡"，不能用来断言"这段一定没有"。原文与 ``why`` 一律留在
      报告里（``tail.measured_extra_speech`` / ``summary`` 的「报告项」），最终仍要听。
      ②③ 命中且窗子**可听**时，``why`` 末尾带上实测电平（``info["audible"]``）——
      降级说的是"这串字不是话"，不是"这里没响"；把电平藏起来等于连测量一起降级掉。
      关掉某条：``MARQUEE_DIALOGUE_QC_HALLUC_REV=0`` / ``..._HALLUC_LP=0`` /
      ``MARQUEE_DIALOGUE_QC_TAIL_RMS=0``。任何异常都退回 ``None`` —— 判据自己坏掉时
      宁可照旧报，绝不静默放过。
    """
    lex = lexical_tail(text)
    if not lex:
        return None
    if rms_floor is None:
        rms_floor = _env_float("MARQUEE_DIALOGUE_QC_TAIL_RMS", DEFAULT_HALLUC_RMS)
    if lp_hz is None:
        lp_hz = _env_float("MARQUEE_DIALOGUE_QC_HALLUC_LP", DEFAULT_HALLUC_LP_HZ)
    if with_reverse is None:
        with_reverse = _env_float("MARQUEE_DIALOGUE_QC_HALLUC_REV", 1.0) >= 0.5
    level = _rms(chunk)
    dbfs = 20.0 * math.log10(level) if level > 0.0 else float("-inf")
    info = {"rms": round(level, 5), "rms_dbfs": round(dbfs, 1) if dbfs == dbfs else None,
            "voice_band": (lambda b: None if b != b else round(b, 3))(
                _voice_band_ratio(chunk))}
    # ★ 可听度单独留一个布尔（2026-12-13）：②③ 命中时窗子可能**又响又像人声**（实测
    #   v7 seg_01 [7.0,8.0] RMS 0.2336 ≈ −12.7 dBFS，与真台词同量级）。那种降级只否掉
    #   "这串字是话"，否不掉"这里响"—— 电平不进 ``why`` 就等于把测量一起降级掉了。
    audible = (rms_floor > 0.0 and level >= float(rms_floor))
    info["audible"] = audible if rms_floor > 0.0 else None
    residual = ("；注意：整窗 RMS %.4f（%.1f dBFS）高于可听下限 %.4f —— 这里确有听得见"
                "的声音，本条只否掉这串字的来历，不否掉这里响着"
                % (level, dbfs, rms_floor)) if audible else ""
    if rms_floor > 0.0 and level < float(rms_floor):
        info["why"] = ("整窗 RMS %.4f（%.1f dBFS）低于可听下限 %.4f —— 母带里听不见"
                       "这个电平的声音，据此重渲等于追一个耳朵追不到的东西"
                       % (level, dbfs, rms_floor))
        return info
    if with_reverse:
        try:
            rv_text, rv_lp = _asr(processor, model, _reversed(chunk))
        except Exception:
            return None
        info["rev_text"] = rv_text
        info["rev_logprob"] = None if rv_lp != rv_lp else round(rv_lp, 2)
        if lexical_tail(rv_text) == lex:
            info["why"] = ("倒放（保谱、只毁音素顺序）后转写一字不差、logprob 不掉 —— "
                           "这串字不靠时间顺序存在，就不是话，是解码器在同等难度输入上"
                           "的默认输出" ) + residual
            return info
    if lp_hz > 0.0:
        try:
            lp_text, lp_lp = _asr(processor, model, _lowpass(chunk, lp_hz))
        except Exception:
            return None
        info["lp_text"] = lp_text
        info["lp_logprob"] = None if lp_lp != lp_lp else round(lp_lp, 2)
        if lexical_tail(lp_text) == lex:
            info["why"] = ("%.0f Hz 低通（辅音全削掉）后转写一字不差 —— "
                           "这串字来自解码器先验，不是这段音频说的话" % lp_hz) + residual
            return info
    return None


def extra_runs(script, heard, min_run=3, min_recall=0.90):
    """整段转写里**剧本没有、而且连成一段**的音节 —— 也就是"多说了一句"。

    为什么 :func:`tail_extra_speech` 不够：它只看段尾那 1.625 s（因为那段会被
    下一段重放，成片里等于出现两次）。2026-12-05 seg_04 的真实核对把这个空洞照出来了::

        整段听到：太棒了不用娶没才礼还能白得一个孩子兄弟们以前结婚真的是为了发婚吗**是秋车啊**
        段尾窗（12.75–14.38s）听到：「哈哈哈哈」（logp -0.40，语音带 0.46）
        门的判决：clean        recall 1.000  precision 0.889

    「是修车啊」是**剧本外的一句**，逐窗复听三次都听到（10.2s「是秋春」/ 10.6s
    「至於秋车了」/ 11.0s「修车了」，语音带 0.34–0.48 —— 见 ``tools/tail_words.py``），
    可它既不在段尾窗里，precision 又早就被实测否掉（好段最低 0.688、坏例 0.355
    没有缝），于是这句多出来的话在判决里**一个字节都不占**。用户投诉的"台词和
    脚本不一样"要的正是这一类。

    ★ 但**连段长度**是有缝的，而且缝比 precision 大得多（``tools/trailing_extra.py``
      本轮四段逐音节 LCS 实测）::

          seg_01 最长未匹配连段 0 音节      seg_02 1 音节（「shu」，在中间）
          seg_03 1 音节（「yu」，在中间）   seg_04 4 音节（「是秋车啊」）

      好段的多余音节都是**散的同音字误听**（1 个），坏例是**连续成句**（4 个）。
      所以门槛取 ``3``：两侧都留了余量。这不是"再找一个全局阈值"，它量的是
      **连段**这个结构量，和 precision 那个比率正交。

    四个条件全中才 ``flagged``，每一条都有实测依据：

    1. 连段（剥掉拟声后）≥ ``min_run`` 个音节。
    2. 剧本召回 ≥ ``min_recall``：漏说的段对齐本身就不可靠，剩下的"连段"可能
       只是错位，那种情况由 :func:`scan` 的 recall 判决处理，不重复计罪。
    3. 调用方核对整段转写的平均 logprob（见 :func:`scan`）—— whisper 在纯音乐上
       会编出整句，但 logprob 稳不住（实测配乐幻觉 −1.91 ~ −3.12）。
    4. 剥掉拟声人声（:data:`_VOCAL_RE`）：剧本自己要求的笑声不算多说，实测
       seg_04 段尾的「哈哈哈哈」就是靠这一条不炸。

    不做的事：**不给这段时间位置。** 连段在转写里的下标换算成秒是不可靠的
    （seg_04 的整段转写把段尾笑声整个漏掉，按 ``32/36`` 折算会落到 12.8s，而实测
    那句在 10.2–11.6s）。所以这里不套 :func:`_voice_band_ratio` —— 拿错时间去量
    能量占比，会把真故障判成"没说话"。要定位就照日志去跑 ``tools/tail_words.py``。
    """
    out = {"runs": [], "longest": 0, "longest_lexical": 0, "text": "",
           "at": None, "start_index": 0, "heard_syllables": 0,
           "count": 0, "flagged": False, "why": "", "recall": None}
    s, h = _syllables(script), _syllables(heard)
    if not h:
        out["why"] = "整段没听到内容"
        return out
    if not s:
        out["why"] = "剧本没有可比对的音节"
        return out
    matched = _lcs_matched_indexes(s, h)
    out["count"] = len(h) - len(matched)
    out["recall"] = round(len(matched) / float(len(s)), 3)
    # 转写的拼音音节与保留字符一般一一对应；对不上时（字母数字被并成一个 token）
    # 退回拼音串，至少日志里的长度是真的。
    chars = _KEEP_RE.findall(heard or "")
    per_char = len(chars) == len(h)
    runs = []
    j = 0
    while j < len(h):
        if j in matched:
            j += 1
            continue
        k = j
        while k < len(h) and k not in matched:
            k += 1
        syl = h[j:k]
        text = "".join(chars[j:k]) if per_char else "".join(syl)
        runs.append({"start": j, "syllables": k - j,
                     "at": round(j / float(len(h)), 3),
                     "text": text,
                     "lexical": len(_norm(lexical_tail(text)))})
        j = k
    out["runs"] = runs
    if not runs:
        out["why"] = "没有剧本外的多余音节"
        return out
    worst = max(runs, key=lambda r: (r["lexical"], r["syllables"]))
    out["longest"] = worst["syllables"]
    out["longest_lexical"] = worst["lexical"]
    out["text"] = worst["text"]
    out["at"] = worst["at"]
    out["start_index"] = worst["start"]
    out["heard_syllables"] = len(h)
    if out["recall"] < min_recall:
        out["why"] = ("剧本召回 %.2f < %.2f：对齐不可信，多余部分按「漏说」算，"
                      "不重复计罪" % (out["recall"], min_recall))
        return out
    if out["longest_lexical"] < min_run or min_run <= 0:
        out["why"] = ("最长连段剥掉拟声后 %d 音节 < 门槛 %.0f"
                      % (out["longest_lexical"], min_run))
        return out
    out["flagged"] = True
    return out


# ---------------------------------------------------------------------------
# 落点与"剧本外人声"（★ 2026-12-12 第 33 轮：全部**只报告**，不进判决、不触发重渲）
# ---------------------------------------------------------------------------
#: 滑窗尺寸。与 ``analyze_speech.py`` 现场量成片用的那一套同口径（窗 1.5 s、
#: 步 0.5 s），否则"脚本内/脚本外"的边界在两边对不上。
_TIMING_WIN = 1.5
_TIMING_HOP = 0.5
#: |实测起点 − 声明起点| 超过这个值才说"提前/迟到"。整段滑窗本身有 ±0.5 s 的
#: 量化误差，再叠上"台词前一秒就开始 duck"这类正常重叠，1.0 s 以内不算偏移。
_TIMING_TOL = 1.0


def timing_enabled():
    """落点核对开关（默认开）。它只往报告里加字段，关掉不影响判决。"""
    return (os.environ.get("MARQUEE_DIALOGUE_QC_TIMING") or "1").strip().lower() \
        not in ("0", "off", "false", "no")


def speech_windows(processor, model, mono, dur, logp_floor, band_floor,
                   win=_TIMING_WIN, hop=_TIMING_HOP):
    """滑窗转写整段，只留**确实在说话**的窗。

    每个窗独立过两道独立判据（logprob、300–3400 Hz 语音带）—— 与段尾窗
    :func:`tail_extra_speech` 用的是同一把尺（实测真说话 −0.4/73.6%%，配乐幻觉
    −1.9 以下/1.6–9.3%%）。整段转写做不到这件事：``_asr`` 把 12 秒压成一次生成，
    时间信息在出来的那一刻就没了，所以"谁说、何是说"历来没人量过。

    返回 ``[(窗起点秒, 文本, logprob, 语音带占比), ...]``。
    """
    out = []
    t = 0.0
    while t < max(0.0, dur - 0.2):
        # ★ 2026-12-13：窗尾裁到 ``dur``。以前写的是 ``t + win``，于是**最后几窗**
        #   吃进了画面结束之后的音频 —— 拼接时那一截整段裁掉（``join`` 的 seam），
        #   根本不会出现在成片里，却算在本段的"有人声"账上。
        chunk = mono[int(t * 16000):int(min(dur, t + win) * 16000)]
        if chunk.size >= 16000 // 4:
            band = _voice_band_ratio(chunk)
            if band == band and band >= band_floor:
                try:
                    text, lp = _asr(processor, model, chunk)
                except Exception:
                    text, lp = "", float("nan")
                if text and lp == lp and lp >= logp_floor:
                    out.append((round(t, 3), text, round(lp, 2), round(band, 3)))
        t += hop
    return out


def _merge_spans(windows, gap=None, limit=None):
    """把滑窗串成区段 ``[(t0, t1, [文本…])]``：相邻窗（间隔 ≤ hop）算同一段话。

    ``limit`` 是段长 —— 最后一个窗按 ``win`` 推出来的尾部会越界，裁回去，
    否则报告里的区段比画面还长。
    """
    gap = gap if gap is not None else _TIMING_HOP
    spans, cur = [], None
    for t, text, _lp, _band in windows:
        if cur and t - cur[1] <= gap + 1e-6:
            cur[1] = t + _TIMING_WIN
            if text not in cur[2]:
                cur[2].append(text)
        else:
            if cur:
                spans.append(cur)
            cur = [t, t + _TIMING_WIN, [text]]
    if cur:
        spans.append(cur)
    return [(round(a, 2), round(min(b, limit), 2) if limit else round(b, 2), texts)
            for a, b, texts in spans]


def line_timing(lines, windows, dur, head_s=0.0):
    """把每句台词的**实测起点**对到声明窗上（全部只报告）。

    ``lines`` 用 :func:`_extract_lines` 的三元组，``windows`` 用
    :func:`speech_windows`。命中判据是"这句剧本**开头 4 个音节**有 ≥2 个按序
    出现在这个窗的转写里" —— 用开头而不是整句，因为窗只有 1.5 s，念到一半的窗
    也该算"这句已经开始了"。
    """
    out, worst = [], 0.0
    for start, end, text in lines:
        head = _syllables(text)[:4]
        heard = None
        for t, chunk_text, _lp, _band in windows:
            if head and _lcs(head, _syllables(chunk_text)) >= 2:
                heard = t
                break
        item = {"script": text[:24],
                "declared_start": None if start is None else round(start, 3),
                "declared_end": None if end is None else round(end, 3),
                "measured_start": heard}
        if start is not None:
            if head_s and start < head_s:
                # 声明起点落在段首回放窗里：那一刻播的是上一段的尾巴，实测起点
                # 量不到这一段真正说了什么 —— 偏移照旧算，但点名它不可信。
                item["declared_inside_head_replay"] = round(head_s - start, 3)
            if end is not None and end > dur + 0.001:
                # 声明窗尾巴超出本段长度：这句话被裁到下一段去了，而下一段的
                # 提示词里没有它（seg_05/06 实测就是这样拆掉 S04 的）。
                item["window_overruns_tail"] = round(end - dur, 3)
            if heard is None:
                item["class"] = "没听到"
            else:
                off = heard - start
                worst = max(worst, abs(off))
                item["offset"] = round(off, 2)
                item["class"] = ("准点" if abs(off) <= _TIMING_TOL else
                                 ("提前 %.1fs" % -off if off < 0 else
                                  "迟到 %.1fs" % off))
        out.append(item)
    return {"lines": out, "worst_abs_offset": round(worst, 2) if out else None,
            "windows": len(windows)}


def unscripted_speech(windows, script_all, dur, head_s=0.0, mono=None, guard=None):
    """**没有台词的段**里听到的人声（成片 42.0–44.4 s 那句乱说话就是这一类）。

    只报告：``verdict`` 保持 ``skipped``（无台词段没有可比对的东西），但这几个量
    进日志和 manifest，免得"这段剧本没写台词"被读成"这段核对过、是干净的"。

    ``head_s`` 是段首回放窗：整段落在窗里的区段是**上一段尾巴**的复播（拼接时裁掉），
    不算这一段的乱说话，但记在 ``head_spans`` 里点名 —— 它确实是成片里会响的声音，
    只是不该由这一段负责。跨界的区段裁到窗口末尾，标 ``clipped_from_head``。

    ``mono`` + ``guard``（一般是 :func:`asr_hallucination`）：每个区段在计入
    ``found`` 之前先过一遍幻觉对照，命中的挪进 ``hallucinated`` 而不是 ``spans`` ——
    2026-12-13 之前没有这一步，于是「本段无台词却有人声」和真的乱说话在日志里
    长得一样，而这一行正是那句「字幕by索兰娅」被当成声音写进禁令的入口。
    """
    spans = _merge_spans(windows, limit=dur)
    rows, head_rows, hall_rows = [], [], []
    for a, b, texts in spans:
        joined = "".join(dict.fromkeys(texts))
        lex = lexical_tail(joined)
        row = {"span": [a, b], "text": joined[:60],
               "lexical_syllables": len(_syllables(lex)),
               "in_script": bool(script_all) and
               (_lcs(_syllables(script_all), _syllables(joined)) >= 2)}
        # ★ 回放窗的归属**先于**幻觉对照（2026-12-13）：``head_spans`` 不参与任何判决，
        #   它的作用只是"这句会响，但算上一段的"。拿对照去吃掉它，丢的是信息、换不来
        #   任何一次误判的避免 —— 而且这一行本来就是只报告项。
        if head_s and b <= head_s + 0.05:
            head_rows.append(row)
            continue
        if guard is not None and mono is not None and lex:
            hall = None
            try:
                hall = guard(mono[int(a * 16000):int(b * 16000)], joined)
            except Exception:
                pass                       # 对照自己坏了 → 照旧报告，不静默放过
            if hall:
                row["asr_hallucination"] = hall
                hall_rows.append(row)
                continue
        if head_s and a < head_s:
            row["clipped_from_head"] = round(head_s - a, 3)
            row["span"] = [round(head_s, 3), b]
        rows.append(row)
    return {"found": bool(rows), "spans": rows,
            "head_spans": head_rows, "hallucinated": hall_rows,
            "coverage_s": round(sum(r["span"][1] - r["span"][0] for r in rows), 2)}


def scan(path, shot_prompt, seconds=None, head_s=None):
    """核对一个分段的语音内容。

    ``head_s`` 是段首回放窗的秒数（本段开头复播上一段尾巴的那一截，拼接时裁掉）。
    默认取 ``MARQUEE_DIALOGUE_QC_TAIL_S``（与段尾窗同尺）；调用方知道真实交接帧数时
    一定要传进来 —— 窗里的声音属于**上一段**，不据此判本段"多说"或"乱说话"。

    返回 ``{"verdict": clean|mismatch|skipped, ...}``。

    * ``skipped`` —— **没核对过**（模型/依赖缺失、解码失败、该段没有台词）。
      绝不能当 ``clean`` 用。没有台词的段**仍会跑 ASR**：``out["unscripted"]``
      报这段里有没有剧本外人声（第 33 轮前这段直接 return，"没台词"看起来像"已核对干净"）。

    * ``mismatch`` —— 有台词的 recall 低于下限，或段尾检出高置信度的剧本外人声，
      或整段转写里有 **≥3 个音节连成一段**的剧本外内容（:func:`extra_runs`）。
    * ``clean``    —— 核对过且通过。

    判决只依赖三个量（实测有余量）：剧本音节 recall、段尾人声置信度、
    剧本外**连段**长度。整段 precision、台词**落点**（``out["timing"]``）与
    无台词段人声**只写进报告**，不参与判决、不触发重渲（2026-12-12 用户口径）。
    """
    out = {"verdict": "skipped", "reason": "", "lines": [], "tail": None,
           "extra": None, "timing": None, "unscripted": None, "path": path}
    if not path or not os.path.exists(path):
        out["reason"] = "分段文件不存在"
        return out
    lines = _extract_lines(shot_prompt)
    pair = _model()
    if pair is None:
        out["reason"] = _MODEL_REASON or "模型不可用"
        return out
    processor, model = pair

    try:
        mono, _rate = _read_mono16(path)
    except Exception as exc:
        out["reason"] = "解码失败（%s）" % type(exc).__name__
        warn("dialogue QC: ⚠ 解码 %s 失败（%s）—— 本段**没核对过**", path, exc)
        return out

    # ★ 2026-12-05（第 7 轮）：段尾窗按**画面时长**切，不再按音频流长度。
    #   ``seconds`` 这个参数以前声明了却一次没用过，窗尾落在 AAC 解码出来的样本数
    #   上：实测 seg_01 画面 294 帧 = 12.250 s，而 mp4 里的 AAC 是 384×1024 =
    #   393216 样本 = 12.288 s（WAV 边车恰好是 392000）—— 窗比画面晚 38 ms 结束，
    #   核对的其实是"音频尾巴"而不是"剧本的最后一句"。偏差目前 ≤1 个 AAC 帧，
    #   所以判决没被它带偏，但接缝回放窗（39 帧 = 1.625 s）是以画面为准的，
    #   两处必须同一个时钟。音频比画面短时退回实测长度（不能拿不存在的样本切窗）。
    dur = float(seconds) if seconds else mono.size / 16000.0
    dur = min(dur, mono.size / 16000.0)
    tail_s = _env_float("MARQUEE_DIALOGUE_QC_TAIL_S", 1.625)
    recall_min = _env_float("MARQUEE_DIALOGUE_QC_RECALL", 0.60)
    tail_logp = _env_float("MARQUEE_DIALOGUE_QC_TAIL_LOGP", -1.0)
    tail_band = _env_float("MARQUEE_DIALOGUE_QC_TAIL_BAND", 0.30)
    # 段首回放窗（上一段尾巴的复播，拼接时裁掉）。默认与段尾窗同尺 —— 两处都是
    # ``handoff``，实测同一个 39 帧 / 1.625 s。调用方能给出真实交接帧数时传
    # ``head_s``，别靠默认值。窗长超过段长一半就没有"段首"可排，退回 0（不过滤）。
    head = tail_s if head_s is None else float(head_s)
    if not (0.0 < head < dur - 0.5):
        head = 0.0

    if not lines:
        # ★★ 2026-12-12（第 33 轮）：以前这里在跑 ASR **之前**就 return —— 于是
        #   "该段没有台词" 与 "该段核对过、是干净的" 在日志里长得一模一样。
        #   现场：成片 42.0–44.4 s（seg_06）冒出一句剧本外的人声，嘴在动
        #   （下半脸逐帧差分 0.0107 vs 该段中位 0.0035），转写是一串无意义字，
        #   而该段的 dialogue_qc 记的是 ``skipped``。"没台词" ≠ "该静音"：
        #   段末时间码短于生成时长、或模型自己加的词，都发生在这种段里。
        #   判决照旧不动（用户口径：先只报告，不触发重渲），量进 out["unscripted"]。
        out["reason"] = "该段提示词里没有 <d> 台词"
        try:
            out["unscripted"] = unscripted_speech(
                speech_windows(processor, model, mono, dur, tail_logp, tail_band),
                "", dur, head_s=head, mono=mono,
                guard=lambda chunk, text: asr_hallucination(processor, model,
                                                            chunk, text))
        except Exception as exc:
            out["unscripted"] = {"error": type(exc).__name__}
        return out

    try:
        whole, whole_lp = _asr(processor, model, mono)
    except Exception as exc:
        out["reason"] = "整段转写失败（%s）" % type(exc).__name__
        warn("dialogue QC: ⚠ 整段转写失败（%s）—— 本段**没核对过**", exc)
        return out

    script_all = "".join(text for _s, _e, text in lines)
    bad = False
    for start, end, text in lines:
        m = similarity(text, whole)
        if m is None:
            continue
        ok = m["recall"] >= recall_min
        bad = bad or not ok
        out["lines"].append({
            "declared_start": start,
            "declared_end": end,
            "script": text,
            "recall": round(m["recall"], 3),
            "precision": round(m["precision"], 3),
            "sim": round(m["sim"], 3),
            "ok": ok,
        })

    # 段尾窗**之外**的"多说一句"。2026-12-05 seg_04 实测：整段转写结尾多了
    # 「是秋车啊」4 个音节，段尾窗只听到笑声、precision 0.889 又站在好段那侧，
    # 于是门判 clean —— 而这正是用户投诉的那一类。判决加这一条，依据是
    # 「未匹配连段」这个结构量（实测好段最长 1 音节、坏例 4 音节），不是 precision。
    extra_min = _env_float("MARQUEE_DIALOGUE_QC_EXTRA", 3.0)
    ex = extra_runs(script_all, whole, min_run=extra_min)
    if ex["flagged"]:
        # logprob 下限与段尾窗共用同一个实测口径（真说话 −0.4 / 配乐幻觉 −1.9 以下），
        # 不再开第二个旋钮：整段转写若本身是 whisper 编的，置信度先垮。
        if whole_lp != whole_lp or whole_lp < tail_logp:
            ex["flagged"] = False
            ex["why"] = ("整段 logprob %s 低于下限 %.2f：多出来的按幻觉处理，"
                         "不据此重渲" % (("缺失" if whole_lp != whole_lp
                                          else "%.2f" % whole_lp), tail_logp))
    # ★★ 2026-12-12（第 34 轮）：段首那道**回放窗**不能算在本段头上。
    #   拼接时它整段裁掉（成片 64.5 − 6×1.625 = 54.75 s 就是这笔账），而盘上实测
    #   v3/v4 的 seg_05 前 1.625 s **相关系数 1.000**（1.625 s 之后才 0.483）——
    #   它是上一段尾巴的复本。但 ``whole`` 是整段转写，窗里的声音一律记成"本段说的"：
    #   seg_05 因此背着一条 ``剧本外多说 3 音节 '是零年'（转写第 1/35 音节处）``，
    #   配乐口径修好重渲之后一字不差 —— 那三个音节从来不是这一段产生的。
    #   判据不重算，改成**再看一次**：把回放窗切掉重转，若剧本外连段随之消失，
    #   就说明它住在上一段的尾巴里，本段不该为它背 mismatch（mode 2 下白烧一次重渲）。
    if ex["flagged"] and head > 0.0:
        try:
            cut_text = _asr(processor, model, mono[int(head * 16000):])[0]
        except Exception:
            cut_text = ""
        if cut_text and not extra_runs(script_all, cut_text, min_run=extra_min)["flagged"]:
            ex["flagged"] = False
            ex["head_replay_s"] = round(head, 3)
            ex["why"] = ("剧本外连段整段落在这 %.3f s 的段首回放窗里 —— 它是上一段尾巴的"
                         "复播、拼接时裁掉，不据此判本段多说。" % head)
    out["extra"] = ex
    bad = bad or bool(ex["flagged"])

    # 段尾窗口：这一段会被下一段原样回放，所以这里有剧本外的人声等于成片里出现两次。
    #
    # ★★ 2026-12-13：窗尾**裁到画面末尾**。以前写的是 ``mono[int(a*16000):]``，一路
    #   吃到音频流的末尾，而音频比画面长：v9 seg_02 画面 12.250 s（``length``/FPS），
    #   容器里 13.875 s（307/22050 的 AAC 块对齐）—— 多出来的 1.625 s 是**接缝溢出**，
    #   拼接时不属于任何画面（``join`` 每段只取 ``seconds − 1.625``，全片 59.00 s 就是
    #   这笔账）。可报告里的 ``tail.window`` 明明写着 ``[10.625, 12.250]``，转写吃的
    #   却是 ``[10.625, 13.875]``：报的窗和量的窗不是一个。实测「字幕by索兰娅」就住在
    #   那 1.625 s 里（``seg_02.tail.wav`` 整窗 0–1.625 s = 段内 12.25–13.875 s，
    #   logprob −0.64），而它**从来不会出现在成片**。v7 的 seg_01/02/06、v9 的 seg_02
    #   全是这一条：门据此判 mismatch、mode 2 自动重渲，烧掉的显卡换不回任何东西，
    #   因为被判决的那段音频根本没交付。裁回画面末尾之后，超出部分只**报告**
    #   （``seam_overflow_text``），不参与判决 —— 它是下一段的条件输入，不是成片内容。
    tail = None
    a = max(0.0, dur - tail_s)
    chunk = mono[int(a * 16000):int(dur * 16000)]
    seam = mono[int(dur * 16000):]
    if chunk.size >= 16000 // 2:
        try:
            tail_text, tail_lp = _asr(processor, model, chunk)
            band = _voice_band_ratio(chunk)
            # ★ 2026-12-05（第 7 轮）：**参数顺序就是判据**。原来写的是
            #   ``similarity(script_all, tail_text)``，取的是它的 ``recall``
            #   = |LCS| / len(**整段剧本**音节)。尾巴只有 1.625 s，剧本有几行，
            #   这个商在好段上也必然 ≪ 0.5 —— 于是条件 ③ 恒真，"尾巴是不是剧本
            #   里的话"根本没参与判决：末句只要吐出 ≥2 个台词音节就报「多说」。
            #   mode 2 下每段白烧一次重渲并记 exhausted。换成问反过来那个量：
            #   尾巴的音节有多少按序出现在剧本里（数值上等于 similarity(剧本, 尾巴)
            #   的 precision —— 那个量在整段核对里被实测否掉过，见 :func:`similarity`，
            #   但这里它和 ①②（logprob + 语音带）与 ③（词数）是**与**关系，
            #   只当"要不要放过"的闸门，不当整段结论，用得起）。
            tail_sim = similarity(tail_text, script_all)
            tail_recall = tail_sim["recall"] if tail_sim else 1.0
            extra, lex = tail_extra_speech(tail_text, tail_lp, band,
                                           tail_recall, tail_logp, tail_band)
            # ★★ 2026-12-13：判决要变之前，先问这串字是不是音频说的（见本模块上方
            #   的九条件矩阵）。历史误报（v7 seg_01/02/06、v9 seg_02 的一次自动重渲）
            #   有两笔账：一是上面的**窗吃过了画面末尾**，二是旧的三条判据只问"有没有
            #   类人声能量"，不问"这串字从哪来"—— 「字幕by索兰娅」过得了 logprob
            #   （−0.62 ~ −0.73，比真台词还高）和语音带（35–75%），因为它带的就是
            #   语音带的能量。**裁窗之后还报出来的**才需要这一层对照。
            hall = None
            if extra:
                try:
                    hall = asr_hallucination(processor, model, chunk, tail_text)
                except Exception as exc:
                    warn("dialogue QC: ⚠ 幻觉对照失败（%s）—— 段尾判决照旧", exc)
            tail = {"window": [round(a, 3), round(dur, 3)],
                    "text": tail_text,
                    "avg_logprob": None if tail_lp != tail_lp else round(tail_lp, 2),
                    "voice_band": None if band != band else round(band, 3),
                    "script_recall": round(tail_recall, 3),
                    "lexical": lex,
                    "extra_speech": bool(extra and not hall),
                    "measured_extra_speech": bool(extra)}
            if hall:
                tail["asr_hallucination"] = hall
            bad = bad or bool(extra and not hall)
        except Exception as exc:
            tail = {"error": type(exc).__name__}
    if tail is not None and seam.size >= 16000 // 2:
        # 画面末尾之后的接缝溢出：只报告。它是下一段的条件输入，成片里听不到。
        try:
            seam_text, seam_lp = _asr(processor, model, seam)
            if seam_text:
                tail["seam_overflow_s"] = round(seam.size / 16000.0, 3)
                tail["seam_overflow_text"] = seam_text
                tail["seam_overflow_logprob"] = (
                    None if seam_lp != seam_lp else round(seam_lp, 2))
        except Exception:
            pass
    out["tail"] = tail
    out["heard"] = whole
    # ★★ 2026-12-12（第 33 轮）：落点核对 —— **只报告**。
    #   整段转写只回答"这句在不在"，它把 12 秒压成一次生成，时间信息在出来的
    #   那一刻就丢了。实测 seg_03 的台词声明在段内 5.500 s（master 22.50），转写
    #   里却从段内 4.0 s（master 21.0）就开始 —— 早 1.5 s，而那一刻画面是纯手部
    #   特写（20.65–21.85 帧全是手）：台词压在了没有嘴的镜头上。旧的
    #   ``declared_start`` 存进报告后没人比对，所以"说错时间"照样拿满分 recall。
    if timing_enabled():
        try:
            out["timing"] = line_timing(
                lines, speech_windows(processor, model, mono, dur,
                                      tail_logp, tail_band), dur, head_s=head)
        except Exception as exc:
            out["timing"] = {"error": type(exc).__name__}
    out["verdict"] = "mismatch" if bad else "clean"
    return out


def summary(report):
    """把一份 :func:`scan` 报告压成一行字，供日志与 manifest 使用。

    **参与判决**的量在前（recall、段尾人声、剧本外连段）。第 33 轮起的两个
    **只报告**量（台词落点偏移、无台词段人声）标在 ``报告项`` 后面 —— 它们不改
    ``verdict``，但一定要出现在这一行里：量了不打印等于没量，而 ``skipped`` 单独
    出现在日志里，读起来跟"核对过、是干净的"没有区别（这正是 seg_06 那句乱说话
    躲过整轮 QC 的机制）。precision 仍然只留在 ``report`` 里，实测它与好坏无分离度。
    """
    if not report:
        return ""
    verdict = report.get("verdict") or "skipped"
    notes = []
    uns = report.get("unscripted") or {}
    if uns.get("found"):
        first = (uns.get("spans") or [{}])[0]
        notes.append("本段无台词却有人声 %s s（%r，%d 个像台词的音节）" % (
            uns.get("coverage_s"), first.get("text"),
            first.get("lexical_syllables", 0)))
    elif uns.get("error"):
        notes.append("无台词段人声检查失败 %s" % uns["error"])
    if uns.get("head_spans"):
        first = (uns.get("head_spans") or [{}])[0]
        notes.append("段首回放窗里有人声 %r（上一段尾巴的复播，拼接时裁掉）"
                     % first.get("text"))
    for item in uns.get("hallucinated") or []:
        # 位置要跟着：降级之后这条是唯一的出口，读到的人得知道去听哪一秒。
        span = item.get("span") or ()
        where = ("%.2f–%.2fs " % (span[0], span[1])) if len(span) == 2 else ""
        notes.append("无台词段 %s人声 %r 判为 ASR 幻觉：%s" % (
            where, item.get("text"), (item.get("asr_hallucination") or {}).get("why")))
    tim = report.get("timing") or {}
    for item in tim.get("lines") or []:
        if item.get("class") in (None, "准点"):
            continue
        extra = ""
        if item.get("window_overruns_tail"):
            extra = "，声明窗超出段尾 %.2fs" % item["window_overruns_tail"]
        if item.get("declared_inside_head_replay"):
            extra += "，声明起点落在段首回放窗内 %.2fs（该窗是上一段尾巴，偏移不可信）" % \
                item["declared_inside_head_replay"]
        notes.append("台词落点 %s（声明 %s→实测 %s）%s" % (
            item.get("class"), item.get("declared_start"),
            item.get("measured_start"), extra))
    if verdict == "skipped":
        return "未核对：%s%s" % (report.get("reason") or "原因未知",
                                ("；报告项：" + "；".join(notes)) if notes else "")
    parts = []
    for line in report.get("lines") or []:
        parts.append("recall %.2f%s" % (line.get("recall", 0.0),
                                        "" if line.get("ok") else "✗"))
    tail = report.get("tail") or {}
    if tail.get("extra_speech"):
        parts.append("段尾多余人声 %r" % (tail.get("text"),))
    elif tail.get("asr_hallucination"):
        # 降级要看得见：这条曾经是唯一出口，静默吃掉就等于"没查过"。
        parts.append("段尾 %r 判为 ASR 幻觉（%s）"
                     % (tail.get("text"), tail["asr_hallucination"].get("why")))
    if tail.get("error"):
        parts.append("段尾检查失败 %s" % tail["error"])
    if tail.get("seam_overflow_text"):
        parts.append("画面外接缝 %s s 有转写 %r（拼接时裁掉，成片听不到，不据此判决）"
                     % (tail.get("seam_overflow_s"), tail["seam_overflow_text"]))
    ex = report.get("extra") or {}
    if ex.get("flagged"):
        # 位置给的是**转写里的音节序号**，不是秒：整段转写可能漏掉笑声之类，
        # 按下标折算的秒数会偏（seg_04 那句实测在 10.2–11.6s，序号折算是 12.8s，
        # 见 :func:`extra_runs` 末尾）。给秒数就会骗人去听错的地方。
        parts.append("剧本外多说 %d 音节 %r（转写第 %d/%d 音节处）" % (
            ex.get("longest", 0), ex.get("text"),
            int(ex.get("start_index") or 0) + 1,
            ex.get("heard_syllables") or 0))
    elif ex.get("head_replay_s"):
        notes.append("剧本外连段 %r 落在段首回放窗 %s s 内，记为上一段尾巴、不算本段多说"
                     % (ex.get("text"), ex.get("head_replay_s")))
    if notes:
        parts.append("报告项：" + "；".join(notes))
    if not parts:
        return verdict
    return "%s（%s）" % (verdict, "；".join(parts))


#: manifest 里 ``dialogue_qc_reason`` 的**软**预算（字）。
#: 2026-12-13：这一度是 ``nodes.py`` 里写死的 ``[:200]``，而**降级理由排在行尾**——
#: 实测一条「段尾判为 ASR 幻觉」的 summary 有 217 字（``diag/halluc_guard.py`` 重算
#: v9 seg_02 量到），叠加报告项最坏能到 ~500 字，正好把"为什么这条不算数"截掉半句。
#: 超预算时 :func:`reason` 只整条省略报告项，判决句永不截——所以这里写小了也不会
#: 咬掉证据，只会让"报告项省略"出现得更早。
REASON_LIMIT = 420


def reason(report, limit=None):
    """给 manifest 的一行证据：**只整条省略报告项，绝不在判决句中间下刀**。

    判决项（recall / 段尾 / 幻觉降级 / 剧本外多说）永远完整保留——那些是 mode 2 据以
    重渲、也是人复核时唯一要看的东西；``skipped`` 的行连报告项一起留（那条线**只有**
    报告项，省掉就等于"什么都没查"）。省掉的永远是"落点偏移"之类只报告的分句，并在
    末尾标出来，读的人知道这里还有没显示的内容。

    ★ ``cap`` 是**软预算**：判决部分自己就超预算时宁可超长，也不截数字。理由和当天
      撤掉的 ``[:200]`` 一样——半句「画面外接缝 1.625 s 有转写 '字幕by」比长一行有害得多。
    """
    cap = int(limit) if limit else REASON_LIMIT
    text = summary(report)
    if len(text) <= cap:
        return text
    head = text.split("（", 1)[0]
    if (report.get("verdict") or "skipped") == "skipped":
        return text
    body = text[len(head):]
    mark = body.rfind("；报告项：")
    if mark <= 0:
        return text                      # 全是判决项 → 一条都不能省
    dropped = body[mark + len("；报告项："):].strip("；")
    return head + body[:mark] + "；报告项省略（%d 字，全文见日志该行）" % len(dropped)
