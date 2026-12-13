#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PACK 交付前自检（复刻 ComfyUI_Marquee_Director 的判据，不依赖 comfy/torch）。

用法：
    python check_pack.py path/to/pack.txt
    python check_pack.py pack.txt --pictures 4     # 声明实际接了几张参考图
    python check_pack.py pack.txt --quiet          # 只输出结论，退出码 0=干净 1=有问题

它只做**机械判据**：节点还会做语义判断（author_text_drift、配乐判据、接缝对账），
那些跑不了脚本，见 references/qc-checklist.md 的手工清单。

★ 2026-12-13 两处口径修正：
  ① **段长按节点真正会渲的秒数判**（``chain_seconds`` 把 ``gen`` 向上吸附到双时钟
     网格 39+51n）。以前拿段标题算出的名义值判时间码越界与尾窗，实测对一份**写法
     完全正确**的 PACK 报了 7 条硬错（假阳性）——作者于是去改短没写错的分镜，成片
     丢内容。现在这 7 条变成 0 条，改写成一条「段标题 11.600s → 节点吸附 12.250s」
     的说明。
  ② §6.7「场景色≠人物肤色」与 §5.5「换景必开新段硬切」以前**一条都没有**。现在
     补三条，全部**只报告**（进 ``warns``，不进 ``errs``，不改退出码）：正文/
     retention 里把人物交给环境色的措辞、正文末尾缺肤色分界句、场景行缺分界句，
     外加跨段的「换景没声明 hard cut」。节点侧的兜底见 ``prompt_pack.segment_prompt``
     与 ``_seg_retention``：那边做加法，这边让作者看见自己写歪的地方。
"""

from __future__ import annotations

import argparse
import re
import sys

FPS = 24
MIN_NEW = 5.0
MAX_NEW = 11.0
SLACK = 50 / 24.0            # GRID_SLACK_SECONDS
HANDOFF = 39 / 24.0          # 1.625
EN_WORDS_MIN = 200
#: 段长吸附：双时钟网格 39 + 51n 帧（视频 17k+5 ∩ 帧数为 3 的倍数）。
#: 与 ``core/grid.chain_length`` / ``prompt_pack.chain_seconds`` 同一判据 —— 本脚本
#: 按设计不 import 包（作者在没有 ComfyUI 的机器上也要能跑），所以是**镜像实现**，
#: 三处口径必须一起改。为什么这里非吸附不可，见 :func:`check_segment` 里的说明。
CHAIN_MIN = 39
CHAIN_STEP = 51

SEG_RE = re.compile(r"^\s*#{3,}\s*(?P<id>S?\d+[A-Za-z]?)\s*/\s*(?P<dur>[^/#]*?)"
                    r"(?:\s*/\s*(?P<lang>[^#/]*?))?\s*#{3,}\s*$")
FIELD_ORDER = ("subject_definitions", "summary", "retention_analysis",
               "detailed_description", "overall_soundscape", "non_diegetic_music")
FIELD_RE = re.compile(r"^\s*(?:#{1,6}\s*|\*\*)?(" + "|".join(FIELD_ORDER) +
                      r")\s*(?:\*\*)?\s*[:：]\s*(.*)$", re.I)
SHOT_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:[-*>]\s*)?\[\s*Shot\s*(\d+)\s*\]", re.I | re.M)
CLOCK_RE = re.compile(r"(?<![\d.:])(\d{1,2}):([0-5]\d)(?:\.(\d{1,3}))?(?!\d)")
DIALOG_RE = re.compile(r"<d>(.*?)</d>", re.S)
SPEAKER_RE = re.compile(r"\(S(\d+)\)")
LANG_TAG_RE = re.compile(r"<d>\s*\[[^\]]+\]")
#: 台词块紧前面的说话人编号组 + 紧贴块的言语动词（与 prompt_pack 同一判据）。
#: 动词与块之间不许出现句末标点，否则 "she answers. (S2) <d>…" 仍算缺锚点。
SPEAKER_TAIL_RE = re.compile(r"\(\s*S\d+(?:\s*,\s*S\d+)*\s*\)\s*$")
SPEECH_VERB_RE = re.compile(
    r"(?:\b(?:says?|said|states?|asks?|answers?|repl(?:y|ies)|responds?"
    r"|murmurs?|whispers?|utters?|speaks?|spoke|voices|delivers?|questions?"
    r"|exclaims?|shouts?|yells?|repeats?|recites?|reads?|announces?|comments?"
    r"|insists?|admits?|sighs?|greets?|warns?|reminds?|declares?|remarks?"
    r"|drawls?|sings?|sang)\b"
    r"|(?:说道|问道|答道|喊道|低语|嘟囔|呢喃|开口|说|道|问|答|喊|吼|念|唱|讲))"
    r"[^。.！!？?；;]{0,40}[:：]?\s*$",
    re.I)
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
QUOTE_RE = re.compile(r"[\"\u201c\u201d]")
VIDEO_RE = re.compile(r"<\s*Video\s*(\d+)\s*>", re.I)
PIC_RE = re.compile(r"<\s*Picture\s*(\d+)\s*>", re.I)
TOKENS = ("fully_preserved", "partially_preserved", "attribute_transfer",
          "weak_reference", "fully_copy", "partially_copy", "reference")
CUT_RE = re.compile(r"(?:cuts?\s+to\b|back\s+to\b|HARD\s*CUT|切至|切回|切给|切换|镜头切)", re.I)
#: 场景参考图的声明形态（``<Picture 3> is the reference image for the bedroom scene``）。
SCENE_DEF_RE = re.compile(r"<\s*Picture\s*(\d+)\s*>[^.]*?"
                          r"\b(?:scene|room|set|interior|环境|场景)\b", re.I)
#: 「肤色锁到参考图」必须**肤色与参考图同句**才算，光出现 skin 不算。
#: 与 ``prompt_pack._SKIN_LOCK_RE`` 镜像（节点侧的加法护栏用它，见 segment_prompt）。
SKIN_LOCK_RE = re.compile(r"skin[^.\n]*(?:reference|<Picture|portrait|参考图|定妆)"
                          r"|(?:reference|<Picture|portrait|参考图|定妆)[^.\n]*skin", re.I)
SKIN_CLAUSE_RE = re.compile(r"skin|complexion|flesh tone|肤色", re.I)
#: 把人物往场景色上带的具体措辞（v7 实测命中：正文 "both reduced to warm silhouettes
#: by the candle"、retention "his face held in shadow"、"identity retained as a warm
#: silhouette behind the bed's gauze"）。
TINT_RE = re.compile(r"(?:\breduced to\b|\bturned into\b|\bdissolv\w+ into\b|"
                     r"\bbathed in\b|\bwashed in\b|\btinted by\b|\bswallowed by\b)"
                     r"[^.;]{0,48}\b(?:silhouette|amber|warm|gold|golden|sepia|"
                     r"candle|shadow|dark)\b"
                     r"|\b(?:face|faces|features|skin|complexion|figure|figures)\b"
                     r"[^.;]{0,40}\bheld in shadow\b"
                     r"|\b(?:warm|amber|gold|golden|sepia|candle-?lit)\b"
                     r"[^.;]{0,24}\bsilhouettes?\b", re.I)


def chain_seconds(seconds):
    """段长秒 → 双时钟网格上对齐后的秒（``39+51n`` 帧 / 24）。镜像实现，见常量注释。"""
    try:
        secs = float(seconds or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if secs <= 0:
        return 0.0
    frames = max(5, int(round(secs * FPS)))
    if frames <= CHAIN_MIN:
        return CHAIN_MIN / float(FPS)
    frames = CHAIN_MIN + ((frames - CHAIN_MIN + CHAIN_STEP - 1)
                          // CHAIN_STEP) * CHAIN_STEP
    return frames / float(FPS)


def clock(v):
    return int(v[0]) * 60 + int(v[1]) + (int((v[2] or "0").ljust(3, "0")) / 1000.0)


def codes(line):
    return [clock(m) for m in CLOCK_RE.findall(line)]


def parse_duration(spec, default=11.0):
    """'11s' / '11s+1.6=12.6' / '8s / hard cut' → (new, gen, hard)."""
    text = str(spec or "")
    hard = bool(re.search(r"hard\s*-?\s*cut|hardcut", text, re.I))
    nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*s?\b", text)]
    if not nums:
        return default, default, hard
    new = nums[0]
    gen = nums[-1] if len(nums) > 1 else new
    if "=" in text and len(nums) >= 3:
        gen = nums[-1]
    return new, gen, hard


END_RE = re.compile(r"^\s*END\s+OF\s+(?:PROMPTS|PACK)\b", re.I)


def split_segments(text):
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if END_RE.match(ln):
            lines = lines[:i]
            break
    heads = [(i, m) for i, ln in enumerate(lines) for m in [SEG_RE.match(ln)] if m]
    out = []
    for k, (start, m) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        out.append((m.group("id").strip(), m.group("dur") or "",
                    m.group("lang") or "", lines[start + 1:end]))
    return out


def split_fields(lines):
    fields, cur, buf = {}, None, []
    for ln in lines:
        m = FIELD_RE.match(ln)
        if m:
            if cur:
                fields[cur] = "\n".join(buf).strip()
            cur, buf = m.group(1).lower(), [m.group(2)] if m.group(2).strip() else []
        elif cur:
            buf.append(ln)
    if cur:
        fields[cur] = "\n".join(buf).strip()
    return fields


def check_segment(sid, dur_spec, lang_slot, lines, is_first, is_last, pictures):
    errs, warns = [], []
    new, gen, hard = parse_duration(dur_spec)
    hard = hard or bool(re.search(r"hard\s*-?\s*cut", lang_slot, re.I))
    fields = split_fields(lines)
    # ★ 2026-12-13（分镜时间冲突主线）：**按节点真正会渲的秒数判**，不是按段标题算出的秒数。
    #   ``_build_segment`` 把 ``gen`` 向上吸附到双时钟网格（prompt_pack.py:3442
    #   ``gen = chain_seconds(gen)``），而段标题写的是 ``10s+1.6=11.6`` 这种名义值 ——
    #   节点于是渲 **12.25s**（294 帧 = 39+51×5）。本脚本以前拿 11.6 判越界，结果
    #   曹贼的性价比 PACK 报了 4 条硬错（S02/S04/S05「时间码 12.250s 超出 11.600s」、
    #   S04/S05「尾窗里有台词 10.600s」），**全是假阳性**：作者的时间码写得完全对，
    #   是这套自检没跟着网格走。假阳性的代价不是难看 —— 作者会去把一段没写错的稿子
    #   改短，成片反而丢内容。尾窗判据同理：真正的尾窗从 12.25−1.625=10.625s 起算。
    gen_nom = gen
    gen = chain_seconds(gen) if gen else gen
    grid_note = (abs(gen - gen_nom) > 0.001
                 and "段标题算出 %.3fs，节点按链网格向上吸附到 %.3fs（新增 %.3fs + 回放 %.3fs）"
                 % (gen_nom, gen, round(gen - HANDOFF, 3) if not (hard or is_first) else gen,
                    0.0 if (hard or is_first) else HANDOFF))

    for name in FIELD_ORDER:
        if not (fields.get(name) or "").strip():
            (errs if name == "detailed_description" else warns).append("缺字段 %s" % name)
    detail = fields.get("detailed_description", "")
    retention = fields.get("retention_analysis", "")

    if grid_note:
        warns.append(grid_note)

    # ★ 2026-12-13（肤色失真主线，SKILL §6.7）：以下三条**只报告、不拦、不改稿**。
    #   曹贼的性价比 v7 实测：定妆图 R/G 1.52 → 成片 1.76~1.78、Lab 色度 19.8 → 29.8，
    #   而 L 只掉 2~4 —— 是**场景调色被涂到人物身上**，不是变暗。作者在每段都写了锁色句，
    #   可它在拼好正文的 3404 字符处，段内 prose 的一句 "both reduced to warm
    #   silhouettes by the candle" 在 4392 处；SKILL.md:376-381 规定后写且更具体的文字
    #   优先，于是锁色句被压过去。节点侧现在的兜底是把 ``_SKIN_TAIL_NOTE`` 钉在正文末尾
    #   （prompt_pack.segment_prompt），这里负责让作者**看见**自己写歪的地方。
    for where, blob in (("正文", detail), ("retention_analysis", retention)):
        hits = [ln.strip()[:44] for ln in blob.splitlines() if TINT_RE.search(ln)]
        if not hits:
            continue
        warns.append("%s 有 %d 行把人物交给环境色（%s…）：§6.7 要求场景色≠人物肤色。"
                     "改写要么删掉这层色彩归属，要么在本行末尾就地补一句"
                     "（skin stays as their own reference picture shows）；"
                     "写在**别处**的锁色句压不过它"
                     % (where, len(hits), hits[0]))
    if detail and not SKIN_LOCK_RE.search(detail[-600:]):
        warns.append("正文末尾没有肤色分界句：节点会自动补（_SKIN_TAIL_NOTE），"
                     "但 §6.7 的口径是作者自己写在对的位置——**位置**比有无重要")
    # 场景行：只查**真的被声明成场景图**的那些 ``<Picture N>``（``subject_definitions``
    # 里那句 ``<Picture 3> is the reference image for the candlelit room…``）。本PACK
    # 的 retention 是**一条长行里塞四个 ``<Picture N>:`` 子句**，按行判会把人物参考图
    # ``<Picture 1>: fully_preserved.`` 当成场景行 —— 所以按**子句**切。
    scene_nums = {int(m.group(1)) for m in
                  SCENE_DEF_RE.finditer(fields.get("subject_definitions", "") or "")}
    for n in sorted(scene_nums):
        m = re.search(r"<\s*Picture\s*%d\s*>(.*?)(?=<\s*(?:Subject|Picture)\s*\d+\s*>|\Z)"
                      % n, retention, re.S | re.I)
        clause = (m.group(1) if m else "").strip()
        if not clause or SKIN_CLAUSE_RE.search(clause):
            continue
        if any(SKIN_LOCK_RE.search(x) for x in (retention, detail)):
            continue          # 锁色句写在别处了（位置对不对由上面那条管）
        warns.append("<Picture %d> 是场景图，这一句只锁布景/光位、没写肤色分界（§6.7）："
                     "色温与光位保留 ≠ 人物跟着调色，节点会在句末补一句分界" % n)

    if detail:
        first = re.split(r"(?<=[.!?])\s+", detail.strip())[0] if detail.strip() else ""
        if "on-screen text" not in first.lower():
            warns.append("首句不是 no-text 声明（节点会自动补）")

    joined = "\n".join(fields.get(n, "") for n in FIELD_ORDER)
    if QUOTE_RE.search(joined):
        errs.append("出现双引号（本节点一律不用）")

    # 台词行「缺一不可」：段内已有 (Sx) 的只算排位问题，整段都没有才算硬缺
    seg_has_speaker = bool(SPEAKER_RE.search(detail))  # 仅用于提示措辞
    for ln in detail.splitlines():
        if "<d>" not in ln:
            continue
        miss = []
        if not SPEAKER_RE.search(ln):
            miss.append("(Sx)")
        if not LANG_TAG_RE.search(ln):
            miss.append("[语言] 标签")
        if miss:
            msg = "台词行缺 %s：%s" % ("、".join(miss), ln.strip()[:40])
            warns.append(msg + "（节点会尝试推断补全，建议自己写死以便 QC 对位）")
        break

    # 台词块前的言语动词（防烧字幕的**结构侧**，SKILL §4.4）：逐块查，不是查首行。
    no_verb = []
    for ln in detail.splitlines():
        if "<d>" not in ln:
            continue
        pos = 0
        for m in re.finditer(r"<d>.*?</d>", ln):
            window = SPEAKER_TAIL_RE.sub("", ln[pos:m.start()])
            if not SPEECH_VERB_RE.search(window):
                no_verb.append(ln[m.start():m.end()][:24])
            pos = m.end()
    if no_verb:
        warns.append(
            "台词块前缺言语动词（%d 处，如 %s）：官方形态 `(S1) says: <d>…</d>`。"
            "节点会自动补 `says:`，但这串中文是念出来还是贴上屏，靠块前那个动词声明——"
            "画面上屏文字在 H3 里走独立的 caption 通道（SKILL §4.4 / v6 实测 3 次重渲都烧）"
            % (len(no_verb), no_verb[0]))

    stripped = DIALOG_RE.sub("", joined)
    if CJK_RE.search(stripped):
        errs.append("台词块外出现中文（英文单版不许）")

    if detail:
        words = len(re.findall(r"[A-Za-z][A-Za-z'-]*", DIALOG_RE.sub("", detail)))
        if words < EN_WORDS_MIN:
            warns.append("正文英文 %d 词，低于 %d（多半漏了 STYLE/镜头正文）"
                         % (words, EN_WORDS_MIN))

    summary = fields.get("summary", "").strip()
    if summary and not summary.startswith("["):
        warns.append("summary 没有官方任务前缀（[reference generation] 等）")
    if (summary and not hard and not is_first
            and "video continuation" not in summary[:80].lower()):
        warns.append("接续段 summary 前缀缺 video continuation")

    retention = fields.get("retention_analysis", "")
    retention = fields.get("retention_analysis", "")
    if retention.strip():
        if SPEAKER_RE.search(retention):
            errs.append("retention_analysis 里出现 (Sx)")
        if not any(t in retention.lower() for t in TOKENS):
            errs.append("retention_analysis 没有官方保留标记")

    if VIDEO_RE.search(joined):
        errs.append("用了 <Video N>，本节点没有这个口")

    # 台词窗重叠
    wins = []
    for ln in detail.splitlines():
        if "<d>" in ln:
            c = codes(ln)
            if c:
                wins.append((min(c), max(c), ln.strip()[:24]))
    for a in range(len(wins)):
        for b in range(a + 1, len(wins)):
            lo, hi = max(wins[a][0], wins[b][0]), min(wins[a][1], wins[b][1])
            if hi - lo > 0.3:
                errs.append("台词窗重叠 %.2fs：%s ↔ %s" % (hi - lo, wins[a][2], wins[b][2]))
                break

    # 段内切数（短剧手感：2–5 秒一切）
    shots = [int(x) for x in SHOT_RE.findall(detail)] if detail else []
    if len(shots) > 5:
        warns.append("段内 %d 切（平均 %.1fs 一切），短剧手感是 2–5 秒一切"
                     % (len(shots), new / float(len(shots))))

    # 台词装得下：按语速折算内容时长，与行内起止窗比（中文 4.5 字/秒，英文 2.5 词/秒）
    for ln in detail.splitlines():
        if "<d>" not in ln:
            continue
        c = codes(ln)
        if len(c) < 2:
            continue
        span = max(c) - min(c)
        body = re.sub(r"\[[^\]]*\]", "", "".join(DIALOG_RE.findall(ln)))
        cjk = len(CJK_RE.findall(body))
        words = len(re.findall(r"[A-Za-z][A-Za-z'-]*", body))
        est = cjk / 4.5 + words / 2.5
        if span > 0 and est > span * 1.15 + 0.2:
            warns.append("台词可能说不完：约 %.1fs 的内容塞进 %.2fs 窗口（%d 字 / %d 词）"
                         % (est, span, cjk, words))

    # 时间码
    heads = [codes(ln)[0] for ln in detail.splitlines() if codes(ln)]
    if any(b < a for a, b in zip(heads, heads[1:])):
        errs.append("行首时间码不是严格递增")
    allc = codes(detail)
    if allc and gen and max(allc) > gen + 0.001:
        errs.append("时间码 %.3fs 超出生成时长 %.3fs" % (max(allc), gen))

    # 回放区 / 尾窗
    replay = 0.0 if (hard or is_first) else HANDOFF
    tail = 0.0 if (hard or is_last) else HANDOFF
    cuts = []
    for ln in detail.splitlines():
        if CUT_RE.search(ln):
            cuts.extend(t for t in codes(ln) if t > 0.001)
    if replay:
        bad = [t for t in cuts if t < replay - 0.001]
        if bad:
            errs.append("回放区（0–%.3fs）内有切点（最早 %.3fs）" % (replay, bad[0]))
        if not re.search(r"replay|回放", detail, re.I):
            warns.append("接续段缺回放句（节点会自动补）")
        for ln in detail.splitlines():
            if "<d>" in ln and codes(ln) and min(codes(ln)) < replay - 0.001:
                errs.append("回放区里有新台词（%.3fs）" % min(codes(ln)))
                break
    if tail and gen:
        start = gen - tail
        bad = [t for t in cuts if t > start + 0.001]
        if bad:
            errs.append("尾窗（%.3fs 之后）内有切点（最早 %.3fs）" % (start, bad[0]))
        talk = [t for ln in detail.splitlines() if "<d>" in ln for t in codes(ln)]
        if talk and max(talk) > start + 0.001:
            errs.append("尾窗里有台词（%.3fs）" % max(talk))

    # 时长
    if new and new > MAX_NEW + SLACK + 0.001:
        errs.append("新增 %.2fs 超过上限 %.0fs" % (new, MAX_NEW))
    elif new and new < MIN_NEW - 0.001:
        warns.append("新增 %.2fs 偏短（<%.0fs）" % (new, MIN_NEW))

    # 参考图
    used = {int(x) for x in PIC_RE.findall(joined)}
    if used and max(used) > 9:
        errs.append("<Picture %d> 超出 1–9" % max(used))
    if pictures and used and max(used) > pictures:
        errs.append("正文引用到 <Picture %d>，但只接了 %d 张图" % (max(used), pictures))
    if any("<Subject" in ln and "<Picture" not in ln for ln in
           (fields.get("subject_definitions", "") or "").splitlines()):
        warns.append("subject_definitions 里有 <Subject N> 没绑 <Picture N>")

    return errs, warns, dict(new=new, gen=gen, hard=hard, replay=replay)


def scene_refs(lines):
    """本段声明的**场景参考图**编号集合（``<Picture N>`` 绑到 scene/room/set 的那些）。

    只用来做跨段的「换景有没有声明硬切」比对：同一段链里场景图换了房间，就是换了景。
    声明不齐（没有一句把 ``<Picture N>`` 说成场景图）时返回空集，调用方按「不知道」
    处理，不猜。
    """
    fields = split_fields(lines)
    blob = "\n".join([fields.get("subject_definitions", "") or "",
                      fields.get("retention_analysis", "") or ""])
    return {int(m.group(1)) for m in SCENE_DEF_RE.finditer(blob)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--pictures", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    with open(args.pack, encoding="utf-8") as fh:
        text = fh.read()

    segs = split_segments(text)
    problems = 0
    if not segs:
        # en-single 形态（只有六段、无段标题）：整份当一段，段长走缺省 11s。
        # 这种形态节点也能吃，但段长/回放全部靠推 —— 交付前应补段标题。
        if not args.quiet:
            print("⚠️  没有段标题（########## S01 / 11s / EN ##########），"
                  "整份按单段 11s 检查。")
        segs = [("S01", "11s", "", text.splitlines())]

    prev_scene = None
    for i, (sid, dur, lang, lines) in enumerate(segs):
        errs, warns, info = check_segment(sid, dur, lang, lines,
                                          is_first=(i == 0),
                                          is_last=(i == len(segs) - 1),
                                          pictures=args.pictures)
        # ★ 2026-12-13 §5.5（只报告）：换景必须开新段**并声明硬切**。不声明，本段就按
        #   接续段处理 —— 段首拿上一段的尾帧当锚（1.625s 复播），模型只能把上一段里的
        #   人和光「搬」进新房间，接缝处服装、肤色、曝光全被上一景带走。
        scene = scene_refs(lines)
        if i and prev_scene and scene and not (scene & prev_scene) and not info["hard"]:
            warns.append("换景未声明 hard cut（§5.5）：本段场景参考图 %s，上一段 %s。"
                         "不写 hard cut，段首会复播上一段尾巴当接续锚"
                         % (sorted(scene), sorted(prev_scene)))
        prev_scene = scene or prev_scene
        problems += len(errs)
        if args.quiet:
            continue
        flag = "⛔" if errs else ("⚠️ " if warns else "✅")
        print("%s %s  新增 %.2fs / 生成 %.2fs / 回放 %.3fs%s"
              % (flag, sid, info["new"], info["gen"], info["replay"],
                 "  [HARD CUT]" if info["hard"] else ""))
        for e in errs:
            print("   ⛔ " + e)
        for w in warns:
            print("   ⚠️  " + w)

    total = sum(parse_duration(d)[0] for _, d, _, _ in segs)
    if not args.quiet:
        print("\n%d 段，新增合计 %.2fs；硬问题 %d 条。" % (len(segs), total, problems))
    else:
        print("hard issues: %d" % problems)
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
