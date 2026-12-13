# -*- coding: utf-8 -*-
"""2026-12-10 源头禁令回归：台词块前的言语动词锚点 `(Sx) says: <d>…</d>`。

背景（v6《曹贼的性价比》seg_01，manifest 可查）：段首 NO_TEXT_EN + 紧贴 </d> 的
DIALOGUE_NO_TEXT_EN + 段尾 SUBTITLE_BAN_EN **三道否定禁令全在位**，三个种子连烧
同一句台词原文，重试 3/3 用尽（subtitle_qc=exhausted，51 分钟）。否定句只能降概率；
上屏文字在 H3 里走 `<|caption_start|>` 独立通道，`<d>` 前的言语动词才是把这段文本
声明成"发声"的结构信号 —— 而 720 以前的转化既不检查也不补（交付稿写的是
`(S1) <d>…</d>`）。本测试钉住补全行为与它**不许**碰的东西。

1) 每个 <d> 块前都有锚点，且落在 (Sx) 与块之间（逐块、不是整行判一次）;
2) 幂等：跑两遍不变，作者自己写的 says: / 问道： 不被覆盖也不叠加;
3) </d> 之后的位置契约不破（AUDIO-ONLY 紧贴块、时间码窗仍在同一行）;
4) 锚点本身不含时间码 / 双引号 / 字面 <d>（与三条纪律句同一纪律）;
5) _auto_fix 记 fixes 条目；validate_segment 不因锚点误报「缺一不可」;
6) 两段以上锚点逐字一致（全段一致纪律，防跨段漂移）;
7) to_shots_json 出口在 auto_fix=off 时也带锚点，且粘包重跑幂等.
"""
import importlib.machinery, importlib.util, os, re, sys

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")
sys.path.insert(0, PKG)
ld = importlib.machinery.SourceFileLoader("pp", os.path.join(PKG, "prompt_pack.py"))
sp = importlib.util.spec_from_loader("pp", ld)
pp = importlib.util.module_from_spec(sp)
ld.exec_module(pp)

FAIL = []
VERB = pp.DIALOGUE_SPEECH_VERB_EN          # "says:"
ADJACENT = re.compile(r"\(\s*S\d+(?:\s*,\s*S\d+)*\s*\)\s+" + re.escape(VERB)
                     + r"\s*<d>")

EN_PACK = """==========================================================
MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包
Project / 项目         : 锚点回归
Mode / 模式            : Ref2VA (full reference)
Total duration / 总时长 : 00:22
Segments / 段数        : 2
Aspect / 画幅          : 16:9 / 2K / 24fps
Music / 配乐           : N/A
Version / 版本         : v1
Date / 日期            : 2026-12-10
==========================================================

==========================================================
ENGLISH VERSION / 英文版（本文件唯一语言版本）
==========================================================

########## S01 / 11s / EN ##########
subject_definitions:
<Subject 1> is the man in <Picture 1>; preserve his low hoarse voice exactly as <Picture 1>.
<Picture 1> is the reference image for Subject 1.

summary:
[reference generation] A night bedroom confrontation. This first take has no replayed opening.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - identity retained.
<Picture 1>: fully_preserved.

detailed_description:
A cinematic ancient bedroom at night, warm candlelight, 2K, 16:9, 24 fps. Locked-off camera, medium depth, eyeline match held.
[Shot 1] 00:00.000 The door bangs open and he strides in, the camera pushing in with small amplitude at slow speed toward the bed.
[Shot 2] At 00:02.900 a handheld medium close-up of <Subject 1>, chest and up. (S1) <d>[Chinese] 张三，我就问问？</d> from 00:02.900 to 00:08.400, slow and clenched.

overall_soundscape:
Room tone of a candlelit wooden bedroom, low night wind and candle crackle.

non_diegetic_music:
N/A

########## S02 / 11s+1.6=12.6 / EN ##########
subject_definitions:
<Subject 1> is the man in <Picture 1>; preserve his low hoarse voice exactly as <Picture 1>.
<Subject 2> is the woman in <Picture 2>; preserve her clear lower voice exactly as <Picture 2>.
<Picture 1> is the reference image for Subject 1. <Picture 2> is the reference image for Subject 2.

summary:
[reference generation] She answers him without looking up. Replaying 1.625 seconds at the top.

retention_analysis:
<Subject 2> (appears in [Shot 1]): fully_preserved - identity retained.
<Picture 2>: fully_preserved.

detailed_description:
A cinematic ancient bedroom at night, warm candlelight, 2K, 16:9, 24 fps. Locked-off camera, medium depth, eyeline match held.
[Shot 1] At 00:03.200 a locked-off medium close-up of <Subject 2>, chest and up. (S2) says: <d>[Chinese] 汝与曹贼何异？</d> from 00:03.200 to 00:05.200, cold.

overall_soundscape:
Cloth rustling in one continuous unhurried sequence, then room tone only.

non_diegetic_music:
N/A

==========================================================
END OF PACK / 文件结束
==========================================================
"""

# ---- ① 纯注入器：逐块、落在 (Sx) 与块之间 ----------------------------------
LINE = ("[Shot 5] At 00:02.900 a handheld medium close-up of <Subject 1>, chest "
        "and up. (S1) <d>[Chinese] 张三，我就问问？</d> from 00:02.900 to "
        "00:08.400, slow and clenched.")
out, n = pp._ensure_block_speech_verb(LINE)
if n != 1:
    FAIL.append("单块期望补 1 处，实得 %d" % n)
if not ADJACENT.search(out):
    FAIL.append("锚点没有落在 (Sx) 与 <d> 之间：%s" % out[:160])
if out.count(VERB) != 1:
    FAIL.append("锚点重复出现：%d" % out.count(VERB))
if "  " in out:
    FAIL.append("注入留下双空格：%r" % out[:200])

# 一行两块：两块都要有，且第二块不因第一块的锚点漏判
MULTI = "[Shot 1] At 00:00.000 they overlap. (S1) <d>让开。</d> (S2) <d>不让。</d>"
out_m, n_m = pp._ensure_block_speech_verb(MULTI)
if n_m != 2 or out_m.count(VERB) != 2:
    FAIL.append("多块行只补了 %d 处（期望 2）" % n_m)
if len(re.findall(r"<d>", MULTI)) != out_m.count(VERB):
    FAIL.append("多块行锚点数与台词块数不等")

# ---- ② 幂等 + 作者已写的锚点不被覆盖 ---------------------------------------
for src in (LINE, MULTI,
            "[Shot 1] The young woman (S1) says: <d>[Chinese] 汝与曹贼何异</d>.",
            "[Shot 1] 她低声说道：(S2)<d>[Chinese] 别出声</d> from 00:01.000 to 00:02.000.",
            "[Shot 3] At 00:09.000 he asks, half to himself. (S1) asks: <d>[EN] Still here?</d>"):
    a, _ = pp._ensure_block_speech_verb(src)
    b, nb = pp._ensure_block_speech_verb(a)
    if b != a:
        FAIL.append("二次注入改变了文本：%s -> %s" % (a[:80], b[:80]))
    if nb:
        FAIL.append("二次注入又补了 %d 处（不幂等）" % nb)
KEEP = "[Shot 1] 她低声说道：(S2)<d>[Chinese] 别出声</d>"
if pp._ensure_block_speech_verb(KEEP)[1]:
    FAIL.append("作者写的中文锚点被覆盖了")

# "she answers. (S2) <d>" —— 句号收尾的上一句不算锚点，照补
if not pp._ensure_block_speech_verb(
        "[Shot 3] At 00:09.000 she answers. (S2) <d>汝与曹贼何异？</d>")[1]:
    FAIL.append("句末标点后的块被误判成已有锚点")

# ---- ③ </d> 之后的位置契约不破 --------------------------------------------
detail = pp._inject_dialogue_speech_verb(pp._inject_dialogue_no_text(LINE))
for m in re.finditer(r"<d>.*?</d>", detail):
    after = detail[m.end():].split("<d>")[0]
    if not re.match(r"^\s*AUDIO-ONLY", after):
        FAIL.append("防字幕禁令不再紧贴 </d>：%r" % after[:60])
    if "from 00:02.900 to 00:08.400" not in after:
        FAIL.append("台词时间码窗被挪走")
if "00:" in VERB or '"' in VERB or "<d>" in VERB:
    FAIL.append("锚点 token 违反纪律句约束（时间码/双引号/字面 <d>）")

# ---- ④⑤⑥⑦ 全链：parse_pack → fixes → shots --------------------------------
segs, meta, issues = pp.parse_pack(EN_PACK, language="auto")
if [str(i) for i in issues]:
    FAIL.append("样例 PACK 解析报错：%s" % [str(i)[:80] for i in issues])
if len(segs) != 2:
    FAIL.append("期望 2 段，实得 %d" % len(segs))
else:
    anchored = [s for s in segs if ADJACENT.search(
        s["fields"]["detailed_description"] or "")]
    if len(anchored) != 2:
        FAIL.append("锚点没有全段覆盖（%d/2 段）" % len(anchored))
    verbs = [VERB] * len(anchored)
    if len(set(verbs)) != 1:
        FAIL.append("锚点 token 段间不一致")
    fix_lines = [f for s in segs for f in (s.get("fixes") or ())
                 if "言语动词" in f]
    if len(fix_lines) != 1:                       # S01 缺，S02 作者已写
        FAIL.append("fixes 条目期望 1 条（只记真补过的段），实得 %d：%s"
                    % (len(fix_lines), fix_lines))
    for s in segs:
        bad = pp.validate_segment(s)
        if any("(Sx)" in str(b) for b in bad):
            FAIL.append("锚点让「缺一不可」误报缺 (Sx)：%s" % bad)
    shots = pp.to_shots_json(segs, "t", "t")["shots_info"]
    for i, sh in enumerate(shots):
        blocks = len(re.findall(r"<d>", sh["shot"]))
        if sh["shot"].count(VERB) != blocks:
            FAIL.append("S%02d 出口锚点 %d != 台词块 %d"
                        % (i + 1, sh["shot"].count(VERB), blocks))
        if sh["shot"].count(pp.DIALOGUE_NO_TEXT_EN) != blocks:
            FAIL.append("S%02d 出口逐句禁令数被改动" % (i + 1))
    # 粘包重跑（规范PACK 再解析一次）：锚点只许"每块一个"，不许叠加
    #（R7f 那类纪律句无限叠加的教训）。段标题被节点按网格改写后头部时长会漂，
    # 那是 pack_text 自己的既有行为，本测试只关心台词侧。
    repacked = pp.pack_text(segs, meta)
    reparsed, _, issues2 = pp.parse_pack(repacked, language="auto")
    talk_issues = [str(i) for i in issues2
                   if any(k in str(i) for k in ("台词", "says", "锚点", "(Sx)"))]
    if talk_issues:
        FAIL.append("规范化产物再解析在台词侧报错：%s" % [i[:70] for i in talk_issues])
    for i, sh in enumerate(pp.to_shots_json(reparsed, "t",
                                            "t")["shots_info"]):
        blocks = len(re.findall(r"<d>", sh["shot"]))
        if sh["shot"].count(VERB) != blocks:
            FAIL.append("粘包重跑后 S%02d 锚点 %d != 台词块 %d（叠加或未覆盖）"
                        % (i + 1, sh["shot"].count(VERB), blocks))
        if sh["shot"].count(pp.DIALOGUE_NO_TEXT_EN) != blocks:
            FAIL.append("粘包重跑后 S%02d 逐句禁令数变了" % (i + 1))

# ---- auto_fix=off 时出口仍要带锚点 ----------------------------------------
raw = ("[Shot 1] 00:00.000 他握着信纸，烛焰晃了半拍，窗纸上印着她的影子。"
       "(S1) <d>信呢？</d> from 00:01.000 to 00:02.000. "
       "His jaw works once and the paper crinkles under his fingers as the "
       "camera holds there, breathing with him, never cutting away or "
       "settling into a still frame; the room keeps its own sound under the "
       "line, boards settling and wind along the eaves, and the shot ends on "
       "his hand going still around the folded paper without another word.")
segs0, meta0, _ = pp.parse_pack(raw, language="auto", auto_fix=False)
shots0 = pp.to_shots_json(segs0, "t", "t")["shots_info"]
if not shots0:
    FAIL.append("auto_fix=off 的样例没解析出段")
else:
    shot0 = shots0[0]["shot"]
    if " says: <d>" not in shot0:
        FAIL.append("auto_fix=off 的出口丢了锚点：%s" % shot0[:200])
    if shot0.count(VERB) != len(re.findall(r"<d>", shot0)):
        FAIL.append("auto_fix=off 出口锚点与块数不等")

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
