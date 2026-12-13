# -*- coding: utf-8 -*-
"""2026-12-13「声音水印禁令」的**撤回**回归：确认它不在了，且旧稿粘回来不受影响。

这个文件以前钉的是"禁令必须在每段末行"。那条禁令**当天撤回**了 —— 它的前提是假的：

* **判决读的音频根本不在成片里。** ``dialogue_qc.scan`` 的段尾窗当时切成
  ``mono[int(a*16000):]``，一路吃到**音频流**末尾，而 H3 容器音频比画面长 1.625 s
  （v9 seg_02：画面 12.250 s、音频 13.875 s，307/22050 的 AAC 块对齐）。报告写窗
  ``[10.625, 12.250]``，实际转写 ``[10.625, 13.875]``，那串字住在 12.25–13.875 s ——
  拼接时每段只取 ``seconds − 1.625``，那一截**整段裁掉**。mode 2 却照它重渲了一次
  （约 14 分钟显卡），换种子后那串字**一模一样**还在。
* **剩下的命中听不见。** 已交付 v7 整片按 6 s 窗 / 3 s 步进扫只 1 处（54.0–59.0 s），
  分段 LUFS **−36.2 / −49.8 / −64.6**，正片 −13.5。倒放（保谱、只毁音素顺序）之后
  3 个可疑尾窗一字不差、4 个真台词窗 + 1 个弱窗全部换字并崩。
  九条件矩阵 ``diag/watermark_matrix.py``，判据 ``dialogue_qc.asr_hallucination``。

所以"模型自己生了非剧情人声"从未被证明，禁令无从验证也没有必要。真正修的是 QC 切窗
（``tests/test_v67_tail_hallucination.py`` 钉着）。这里守五件事：

  ① ``to_shots_json`` 每段**末行是** ``SUBTITLE_BAN_EN``，全文不含撤回的禁令 —— 没偷偷加回来；
  ② 注入侧没有任何 ``_voice_watermark_ban`` / 公开常量 ``VOICE_WATERMARK_BAN_EN`` 的复活路径；
  ③ **旧稿仍要剥**：v7/v9 的产物里带着那段文案，粘回来重跑时既不被当成作者原文，
     也不参与配乐判据（幂等：剥与不剥，``detect_music_trigger`` 结论一致）；
  ④ 只做加法：剔掉节点自挂的末行之后，与 ``segment_prompt(fields)`` 逐字相等
     （2026-09-27 用户裁决「禁止私自更换描述」）；
  ⑤ 不造假台词：``<d>`` 块数与 ``(Sx)`` 配对数都不因这条纪律而变。

跑法（必须用 ComfyUI 的内嵌解释器）：
    <ComfyUI>/python_embeded/python.exe tests/test_voice_watermark_ban.py
"""
import importlib.machinery
import importlib.util
import os
import re
import sys

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")
sys.path.insert(0, PKG)
_ld = importlib.machinery.SourceFileLoader("pp", os.path.join(PKG, "prompt_pack.py"))
_sp = importlib.util.spec_from_loader("pp", _ld)
pp = importlib.util.module_from_spec(_sp)
_ld.exec_module(pp)

FAIL = []
# 撤回的原文（只用于"旧稿粘回来"这一路，节点不再注入）
BAN = pp._RETIRED_VOICE_WATERMARK_BAN_EN

PACK = """==========================================================
MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包
Project / 项目         : 水印人声撤回回归
Mode / 模式            : Ref2VA (full reference)
Total duration / 总时长 : 00:20
Segments / 段数        : 2
Aspect / 画幅          : 16:9 / 24fps
Music / 配乐           : N/A
Version / 版本         : v1
Date / 日期            : 2026-12-13
==========================================================

==========================================================
ENGLISH VERSION / 英文版（本文件唯一语言版本）
==========================================================

########## S01 / 8s / EN ##########
subject_definitions:
<Subject 1> is the man in <Picture 1>; preserve his low hoarse voice exactly as <Picture 1>.
<Picture 1> is the reference image for Subject 1.

summary:
[reference generation] A wordless approach down a corridor. This first take has no replayed opening.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identity retained.
<Picture 1>: fully_preserved.

detailed_description:
No on-screen text, subtitles or captions anywhere in the frame.
[Shot 1] At 00:00.000 a locked-off corridor shot, gauze filling the left half.

overall_soundscape:
Night insects and one distant watch-drum.

non_diegetic_music:
None.

########## S02 / 11s+1.6=12.6 / EN ##########
subject_definitions:
<Subject 1> is the man in <Picture 1>. <Subject 2> is the woman in <Picture 2>.
<Picture 1> is the reference image for Subject 1. <Picture 2> is the reference image for Subject 2.

summary:
[video continuation + reference generation] He puts his question. Replaying 1.625 seconds at the top.

retention_analysis:
<Subject 2> (appears in [Shot 1]): fully_preserved - identity retained.
<Picture 2>: fully_preserved.

detailed_description:
No on-screen text, subtitles or captions anywhere in the frame.
[Shot 1] At 00:02.000 a handheld medium close-up. (S1) says: <d>[Chinese] 坐。</d> from 00:02.000 to 00:03.000.
[Shot 2] At 00:06.000 her answer. (S2) says: <d>[Chinese] 不坐。</d> from 00:06.000 to 00:07.500.

overall_soundscape:
Cloth pulled taut, then room tone only.

non_diegetic_music:
None.

==========================================================
END OF PACK / 文件结束
==========================================================
"""

segments, meta, issues = pp.parse_pack(PACK, language="auto")
if len(segments) != 2:
    FAIL.append("用例失效：parse_pack 只给出 %d 段" % len(segments))
shots = pp.to_shots_json(segments, session_name="t")["shots_info"]

# ---- ① 禁令不再出现在出口产物里，段尾仍是防字幕那一句 ----------------------
for i, shot in enumerate(shots):
    text = shot["shot"]
    if BAN in text:
        FAIL.append("① 第 %d 段又被挂了已撤回的水印人声禁令（撤回失效）" % i)
    if "subtitle-group credit" in text or "dubbing crew tag" in text:
        FAIL.append("① 第 %d 段残留水印人声文案的片段：%r" % (i, text[-200:]))
    last = text.rstrip().splitlines()[-1]
    if last != pp.SUBTITLE_BAN_EN:
        FAIL.append("① 第 %d 段末行不是 SUBTITLE_BAN_EN：%r" % (i, last[:120]))

# ---- ② 注入路径没有复活：函数删了、公开常量名也没了 ------------------------
if hasattr(pp, "_voice_watermark_ban"):
    FAIL.append("② ``_voice_watermark_ban`` 还在（撤回只删了调用点？）")
if hasattr(pp, "VOICE_WATERMARK_BAN_EN"):
    FAIL.append("② 公开常量 ``VOICE_WATERMARK_BAN_EN`` 复活了；只允许 _RETIRED_ 那一份")
if BAN not in pp._FIXED_CLAUSES:
    FAIL.append("② 已撤回的文案不再被 ``_FIXED_CLAUSES`` 剥掉（旧稿粘回来会被当成作者原文）")

# ---- ③ 旧稿粘回来：剥掉之后配乐判据结论不变 --------------------------------
# v7/v9 的规范化产物末尾带着这段文案。它既不该被读成"作者写了音乐需求"，
# 也不该因为撤回而突然变成作者原文。
legacy = "A corridor, room tone only.\n" + BAN
if BAN in pp._strip_fixed_clauses(legacy):
    FAIL.append("③ ``_strip_fixed_clauses`` 没剥掉已撤回的文案")
if pp.detect_music_trigger(pp._strip_fixed_clauses(legacy)) \
        != pp.detect_music_trigger("A corridor, room tone only."):
    FAIL.append("③ 带旧禁令的稿子重跑时配乐判据被改动：%r"
                % (pp.detect_music_trigger(pp._strip_fixed_clauses(legacy)),))

# ---- ④ 只做加法：剔掉节点自挂的末行 == segment_prompt 的裸输出 -------------
for i, shot in enumerate(shots):
    body = shot["shot"].rstrip()
    if not body.endswith(pp.SUBTITLE_BAN_EN):
        FAIL.append("④ 第 %d 段末行不是防字幕句，无法判定只做加法" % i)
        continue
    head = body[: -len(pp.SUBTITLE_BAN_EN)].rstrip()
    # 出口还跑了两道台词注入（逐句禁令 + 言语动词），这里按同一口径重放
    want = pp._inject_dialogue_speech_verb(pp._inject_dialogue_no_text(
        pp.segment_prompt(segments[i]["fields"])))
    if head != want.rstrip():
        FAIL.append("④ 第 %d 段作者原文被改写：%d vs %d 字符"
                    % (i, len(head), len(want.rstrip())))

# ---- ⑤ 不造假台词 ---------------------------------------------------------
for i, shot in enumerate(shots):
    raw = pp.segment_prompt(segments[i]["fields"])
    if shot["shot"].count("<d>") != raw.count("<d>"):
        FAIL.append("⑤ 第 %d 段台词块数被改动：%d → %d"
                    % (i, raw.count("<d>"), shot["shot"].count("<d>")))
    pat = re.compile(r"\(\s*S\d+\s*\)\s*(?:says:|<d>)")
    if len(pat.findall(shot["shot"])) != len(pat.findall(raw)):
        FAIL.append("⑤ 第 %d 段 (Sx) 配对数被改动" % i)

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
