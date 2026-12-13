# -*- coding: utf-8 -*-
"""渲染后防字幕质检（2026-09-30，通用兜底层）。

为什么存在：提示词层的防字幕禁令（段首 NO_TEXT_EN、段尾 SUBTITLE_BAN_EN、
逐句 DIALOGUE_NO_TEXT_EN）只能**降概率** —— 09-30 实测同结构 5 段仍随机烧出
2 段逐行中文字幕（H3 把 <d> 台词当字幕画进画面）。这里做**确定性兜底**：
每段渲完立刻 OCR 扫底部字幕带，烧了字就由调用方换种子重渲该段，直到干净
或次数用尽。与剧本语言/内容无关 —— 换任何脚本都自动生效。

检测器优先真 OCR（rapidocr-onnxruntime，装在 ComfyUI 的 standalone-env）；
库缺失时**不质检**（``scan()`` 返回 ``None``，见其文档），质检绝不能连累渲染主链路。

★ 2026-12-04：库缺失这条降级路径**曾经是静默的** —— ``scan()`` 返回空命中，
   调用方分不清「扫过且干净」与「压根没扫」，于是把「没扫」当「干净」交付。
   实测：09:20 落盘的 seg_02 第 60 帧烧进了中文字幕「汝与曹贼何异」（剧本硬规则
   是 NO text of any kind），而日志里只有一行 INFO「跳过扫描」。所以现在：
   ① 缺失时改用 ``warn`` 并给出安装命令；② 暴露 :func:`available`，调用方据此在
   manifest 记 ``subtitle_qc=skipped``（**不是**干净）；③ OCR 装好之后，标着
   skipped 的段不会被静默复用（见 nodes.py）。**不质检**的行为本身没变 ——
   渲染主链路不该因为缺一个 OCR 库而崩掉。
   ④ 同日补上**第三态**：装好 OCR 再 resume 时，老记录里连 ``subtitle_qc`` 字段都
   没有（缺失期间渲的段根本没写过判决），而"没字段"和"扫过且干净"在旧代码里同样
   分不出来。实测盘上 seg_01..05 五条记录字段全为 None，seg_02 就是烧字的那段 ——
   只认 skipped 标记等于把这批段直接放行。现在 manifest 的判决是显式三态
   ``clean`` / ``skipped`` / ``exhausted``，**缺字段 = 未验**，缓存命中时补扫一次
   （见 nodes.py 的缓存复检段）。

环境变量：
- ``MARQUEE_SUBTITLE_QC``    重渲上限，默认 3（2026-09-30 由 2 校准上调）；
  ``0`` = 整个质检关闭。注意这是**重渲**次数，首渲之外最多再试 3 次。
- ``MARQUEE_SUBTITLE_QC_STEP`` 取样步长（帧），默认 3（8Hz）。
"""

import os
import re

from .core.grid import FPS
from .core.log import warn


#: 进程级 OCR 实例与"试过了"标记（见 _ocr）。
_OCR = None
_OCR_TRIED = False

_TEXT_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
# 逐字禁令挂进 prompt 后，成片正文里唯一合法的"文字"就是台词配音 —— 画面上
# 出现的任何 CJK/字母数字串都算烧字。置信度与持久度门槛滤掉织物高光误报
# （09-30 校准：真字幕 conf>=0.98 且持续秒级，噪声 conf<=0.77 且单样本）。
_MIN_CONF = 0.70
_MIN_LEN = 2
_PERSIST_S = 0.6          # 同/近似文本须在该窗口内出现 >=2 个样本
_BAND = 0.42              # 底部字幕带高度占比（真字幕在 y≈0.69-0.77，留余量）


def max_attempts():
    # ★ 2026-09-30 实战校准：默认 2→3。《曹贼的性价比》S02 同一句台词
    #   三个种子连续烧字（326991/431720/641178）——对该段近乎确定，样本
    #   多一次是一次的期望。环境变量仍可覆盖（0 = 关闭质检）。
    try:
        return max(0, int(os.environ.get("MARQUEE_SUBTITLE_QC", "3")))
    except (TypeError, ValueError):
        return 3


def _step():
    try:
        return max(1, int(os.environ.get("MARQUEE_SUBTITLE_QC_STEP", "3")))
    except (TypeError, ValueError):
        return 3


# 重试用的**逐级强化禁令**（2026-09-30）：S02 实测同一句台词连烧
# —— 加一条更重的禁令 + 换种子一起上，双保险。
# ⚠️ 2026-09-30 第四轮更正：旧注释写「该失败由提示词诱发，纯换种子去相关不够」
#    —— **这句话是错的**。v25sub 实测：换种子 + 强化禁令后**第 1 次重渲即通过**
#    （manifest `seed_qc: True`，重渲后 OCR 0 命中）。烧字幕是**随机事件**，
#    换种子是有效的，强化禁令只是顺带。所以别把重试次数调得很高去赌"提示词问题"。
# 措辞只加强禁令、不改动构图/剧情描述（保持段间连续性）。
RETRY_VARIANTS = (
    "RENDER NOTE (retry 1): the previous take of this shot was rejected because "
    "typeset text appeared over the picture. The picture must contain zero "
    "lettering - no writing on paper, walls, props, screens or overlays of any "
    "kind; speech is sound only.",
    "RENDER NOTE (retry 2): absolute picture rule - no subtitles, no captions, "
    "no on-screen lyrics, no karaoke text, no watermarks in any shot of this "
    "segment. Show only faces, bodies, costumes and the room; any character, "
    "glyph or caption in the frame is a defect.",
    "RENDER NOTE (retry 3): positive framing - the spoken line is conversational "
    "sound exchanged between the characters on screen: the speaker looks at the "
    "other character and never at the viewer, the viewer is never addressed, "
    "and the frame contains nothing but the physical scene exactly as the "
    "reference images show it - zero lettering anywhere.",
)


def retry_variant(attempt):
    """第 ``attempt`` 次（从 1 起）重渲要追加的强化禁令；超出列表返回空串。"""
    if 1 <= attempt <= len(RETRY_VARIANTS):
        return RETRY_VARIANTS[attempt - 1]
    return ""


def _ocr():
    """整个进程只建一次 RapidOCR。

    ★ 2026-12-01：以前每次 ``scan()`` 都 ``RapidOCR()`` 一遍 —— 那是加载
      onnxruntime 的检测+识别+方向三套模型（约 1-2 秒 + 上百 MB），而
      ``scan`` 在一段里的调用次数是 **每段一次**（渲染后质检）+ **每个
      reconcile 采纳段一次**（断点续渲先扫盘上已有的段）。一条 8 段的会话
      续渲一次就要重建 8~16 次，纯属白烧。库缺失也只提示一次，不再每段刷屏。
    """
    global _OCR, _OCR_TRIED
    if _OCR is not None:
        return _OCR
    if _OCR_TRIED:          # 已经确认不可用，不再重试
        return None
    _OCR_TRIED = True
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception as e:  # 缺库/坏安装：质检降级为不扫描
        warn("subtitle QC: ⚠ rapidocr 不可用（%s）—— 防字幕兜底**已失效**："
             "本轮不扫描、也不会因烧字重渲，烧进画面的字幕会原样交付。"
             "装上即恢复：python_embeded\\python.exe -m pip install "
             "rapidocr-onnxruntime（可用 MARQUEE_SUBTITLE_QC=0 显式关闭质检）", e)
        return None
    try:
        _OCR = RapidOCR()
    except Exception as e:
        warn("subtitle QC: ⚠ RapidOCR 初始化失败（%s）—— 防字幕兜底**已失效**，"
             "本轮不扫描、也不会因烧字重渲", e)
        return None
    return _OCR


def available():
    """OCR 兜底现在**能不能真跑**。

    调用方必须区分「扫过且干净」和「压根没扫」：``scan()`` 在不可用时返回空
    命中，这两种情况在返回值上**完全一样**（2026-12-04 实测烧字段就是这样
    交付出去的）。第一次调用会真的去建一次 OCR 实例，之后走缓存，不重复加载。

    边界：这里只回答**OCR 库**在不在。单段解码失败（坏 mp4）时 ``scan`` 仍然
    返回空命中，那种情况靠 ``warn`` 出声 + 缓存复检那条路兜，不在这里回答。
    """
    return _ocr() is not None


def scan(path):
    """扫描一个视频的底部字幕带，返回烧字命中 ``[{t, text, conf}]``。

    只读不写、异常自吞（宁可放过不可误伤渲染）。取样默认 8Hz，
    单段 175-345 帧约 60-115 次 OCR ≈ 16-33s（2026-12-04 onnxruntime 1.32 CPU
    实测，五段分别 15.8 / 18.2 / 33.1 / 19.4 / 23.1s），相对 7-13 分钟的渲染可忽略。

    ★ 返回值三态（2026-12-05 第 7 轮修）：**列表 = 真扫过**（空表 = 干净），
      ``None`` = 压根没扫成。以前"没扫成"也返回空表，与"扫过且干净"在返回值上
      一模一样 —— 于是 ``nodes.py`` 那句 ``if _qc_ready and not _exhausted:
      _qc_stamp = "clean"`` 把**解码失败**的段也标成验过了，而带 ``clean`` 的段
      续渲时直接复用、永不再扫（补扫的门是「字段缺失」）。实测过的是"OCR 库缺失"
      那条路（2026-12-04 seg_02 烧着「汝与曹贼何异」交付），解码失败是同一条漏洞
      的另一个入口：文件半损坏时 OCR 是跑了的，只是什么都没看见。
      调用方据此区分：见 nodes.py 的 ``_qc_stamp`` 与 session.py 的采纳判决。
    """
    if not path or not os.path.exists(path):
        warn("subtitle QC: ⚠ %s 不存在 —— 本段**没扫过**，不是干净", path)
        return None
    ocr = _ocr()
    if ocr is None:
        return None
    try:
        import av
        import numpy as np
    except Exception as e:
        warn("subtitle QC: ⚠ av/numpy 不可用（%s）—— 本段**没扫过**，"
             "空命中不代表干净", e)
        return None

    frames = []
    try:
        with av.open(path) as box:
            stream = box.streams.video[0]
            stream.thread_type = "AUTO"
            step = _step()
            for i, frame in enumerate(box.decode(stream)):
                if i % step:
                    continue
                h, w = frame.height, frame.width
                y0 = int(h * (1.0 - _BAND))
                img = frame.to_ndarray(format="bgr24")[y0:h, 0:w]
                frames.append(img)
    except Exception as e:
        warn("subtitle QC: ⚠ 解码 %s 失败（%s）—— 本段**没扫过**，"
             "空命中不代表干净", path, e)
        return None

    seen = []  # (t, text, conf)
    for i, img in enumerate(frames):
        try:
            res, _ = ocr(img)
        except Exception:
            continue
        if not res:
            continue
        txt = "".join(str(r[1]) for r in res).strip()
        try:
            conf = min(float(r[2]) for r in res)
        except (TypeError, ValueError):
            conf = 0.0
        if conf >= _MIN_CONF and len(txt) >= _MIN_LEN and _TEXT_RE.search(txt):
            # 时间戳按本包的帧率换算（以前写死 24.0，与 common.FPS 是两份真相；
            # 帧率一变，日志里的命中时刻就整体偏了）。
            seen.append((i * _step() / float(FPS), txt, round(conf, 2)))

    hits = []
    for j, (t, txt, c) in enumerate(seen):
        others = seen[:j] + seen[j + 1:]
        near = any(abs(t - t2) <= _PERSIST_S and
                   (txt == x2 or x2 in txt or txt in x2)
                   for t2, x2, _ in others)
        if not near:
            continue
        # 同一文本只报第一次（持续多帧的字幕去重，日志一条一句）
        if any(h["text"] == txt or h["text"] in txt or txt in h["text"] for h in hits):
            continue
        hits.append({"t": round(t, 2), "text": txt, "conf": c})
    return hits
