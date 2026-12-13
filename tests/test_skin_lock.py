# -*- coding: utf-8 -*-
"""2026-12-13 肤色分界回归：分界句必须落在**带偏措辞之后**，且只做加法。

起因（曹贼的性价比 v62/v7 实测，口径见 ``diag/skin_v7.py``）：定妆图肤色
R/G 1.52 → 成片 1.76~1.78、Lab 色度 19.8 → 29.8，而 L 只掉 2~4 —— 是**调色被
场景带走**，不是变暗。作者其实每段都写了锁色句，可它位于拼好正文的 3404 字符
处，而段内 prose 的一句 "both reduced to warm silhouettes by the candle" 位于
4392 处；SKILL 自己规定「书写顺序=演绎顺序」，后写且更具体的文字优先
（SKILL.md:376-381），于是锁色句等于没写。SKILL §6.7「场景色≠人物肤色」在节点侧
此前**无任何执行点**。

守六条：
  ① ``segment_prompt`` 把 ``_SKIN_TAIL_NOTE`` 钉在 ``detailed_description`` 的
     **末尾**，位置晚于段内带偏措辞 —— 且它是两种稿式共用的唯一出口
     （``to_shots_json`` 的 ``shot["shot"]`` 由它拼，prompt_pack.py:5699）；
  ② 只做加法：剔掉末行后与作者原文**逐字相等**（2026-09-27 用户裁决
     「禁止私自更换描述」）；
  ③ **判据是位置不是有无** —— 别的字段（甚至同段正文中段）谈过肤色，也不能把
     这次加法关掉。这一条是今天踩过的坑：上一版用「全文有无 skin 字样」当护栏，
     本稿每段都写了肤色句，于是护栏直接把修复吞掉，probe 六段全 ✗；
  ④ 幂等：正文末尾已经锁过就不再补第二遍；
  ⑤ 空正文不炸、不补；
  ⑥ 分镜稿式（``###``）那条路也得分界：作者写了场景行但没锁肤色时，
     ``_seg_retention`` 在场景行末尾补 ``_SKIN_BOUNDARY``，作者原话一字不改。

跑法（必须用 ComfyUI 的内嵌解释器）：
    <ComfyUI>/python_embeded/python.exe tests/test_skin_lock.py
"""
import importlib.machinery
import importlib.util
import os
import re
import sys

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")
sys.path.insert(0, PKG)
# 包 __init__ 需要 comfy 环境，这里按文件加载 prompt_pack
_ld = importlib.machinery.SourceFileLoader("pp", os.path.join(PKG, "prompt_pack.py"))
_sp = importlib.util.spec_from_loader("pp", _ld)
pp = importlib.util.module_from_spec(_sp)
_ld.exec_module(pp)

FAIL = []
BLOCK_RE = re.compile(r"^detailed_description:\n(.*?)(?=^\w[\w_]*:\n|\Z)", re.M | re.S)

# 一句带偏措辞 + 一处场景引用，模拟 v7 正文
AUTH = ("[Shot 1] At 00:00.000 a medium shot of <Subject 1> beside the table; "
        "both reduced to warm silhouettes by the candle. <Picture 3> sets the room.")


def fields(detail=AUTH, **over):
    base = {name: "X" for name in pp.FIELD_ORDER}
    base["detailed_description"] = detail
    base.update(over)
    return base


def detail_block(text):
    m = BLOCK_RE.search(text)
    return m.group(1).rstrip() if m else ""


# --- ① 末行 + 位置 -------------------------------------------------------
out = pp.segment_prompt(fields())
body = detail_block(out)
last = body.splitlines()[-1] if body else ""
if not pp._SKIN_CLAUSE_RE.search(last):
    FAIL.append("① 正文末尾没有肤色分界句: %r" % last[:120])
if "silhouettes" not in out:
    FAIL.append("① 用例失效：带偏措辞没进正文")
elif out.index("silhouettes") > out.rindex("skin tone"):
    FAIL.append("① 分界句仍在带偏措辞之前，等于没写")

# --- ② 只做加法 ---------------------------------------------------------
head = "\n".join(body.splitlines()[:-1]).rstrip()
if head != AUTH:
    FAIL.append("② 作者原文被改写：%d 字符 vs 原文 %d 字符" % (len(head), len(AUTH)))

# --- ③ 护栏看位置，不看全文有没有谈肤色 --------------------------------
mid = AUTH + " Her skin looked tired."
out_mid = pp.segment_prompt(fields(detail=mid))
if detail_block(out_mid).count("skin tone") < 1:
    FAIL.append("③ 正文中段提过肤色后，末尾分界被整段关掉（护栏口径过宽）")
out_other = pp.segment_prompt(fields(subject_definitions="<Subject 1> fair skin"))
if "skin tone" not in detail_block(out_other):
    FAIL.append("③ 别的字段提过肤色后，末尾分界被整段关掉（护栏口径过宽）")

# --- ④ 幂等 -------------------------------------------------------------
locked = fields(detail=AUTH + "\n" + pp._SKIN_TAIL_NOTE)
out_again = pp.segment_prompt(locked)
if out_again.count(pp._SKIN_TAIL_NOTE) != 1:
    FAIL.append("④ 二次拼装叠加：%d 遍" % out_again.count(pp._SKIN_TAIL_NOTE))
if pp.segment_prompt(fields()) != out:
    FAIL.append("④ 同一份 fields 两次拼装结果不一致")

# --- ⑤ 空正文 -----------------------------------------------------------
empty = detail_block(pp.segment_prompt(fields(detail="")))
if empty != "N/A":
    FAIL.append("⑤ 空正文被补了东西: %r" % empty[:120])

# --- 真出口：to_shots_json 也带着这句 ----------------------------------
seg = {"id": "s1", "new_seconds": 8.0, "fields": fields()}
shot_text = pp.to_shots_json([seg], "t")["shots_info"][0]["shot"]
if pp._SKIN_TAIL_NOTE not in shot_text:
    FAIL.append("⑤b Director 读到的 shot 文本没有分界句（出口没接上）")

# --- ⑥ 分镜稿式那条路：场景行补分界，作者原话不改 ----------------------
globals_fields = {
    "subject_definitions": ("<Picture 1> is the reference image for Subject 1. "
                            "<Picture 3> is the reference image for the bedroom scene."),
    "retention_analysis": ("<Picture 1>: The appearance of Subject 1 is consistent "
                           "with the reference image in all shots.\n"
                           "<Picture 3>: the room, its lacquer and its light "
                           "direction are fully retained."),
}
ret = pp._seg_retention(globals_fields,
                        "[Shot 1] <Subject 1> stands in <Picture 3>.",
                        lang="en", replay_in=0.0)
scene_lines = [ln for ln in ret.splitlines() if ln.startswith("<Picture 3>")]
if not scene_lines:
    FAIL.append("⑥ 用例失效：没输出场景行")
else:
    scene = scene_lines[0]
    if "fully retained" not in scene:
        FAIL.append("⑥ 作者的场景行原话被丢了: %r" % scene[:160])
    if not pp._SKIN_CLAUSE_RE.search(scene):
        FAIL.append("⑥ 作者的场景行没锁肤色，节点也没补: %r" % scene[:160])
# 作者自己已经锁过 → 不重复补
auth_locked = dict(globals_fields, retention_analysis=(
    "<Picture 3>: the room and its light direction are fully retained; each "
    "person's complexion follows their own portrait rather than the set."))
ret2 = pp._seg_retention(auth_locked, "[Shot 1] <Subject 1> stands in <Picture 3>.",
                         lang="en", replay_in=0.0)
line2 = [ln for ln in ret2.splitlines() if ln.startswith("<Picture 3>")][0]
if line2.count(pp._SKIN_BOUNDARY) != 0:
    FAIL.append("⑥ 作者已锁肤色仍被补第二遍: %r" % line2[:200])
# 兜底场景句自带分界（唯一真源）
ret3 = pp._seg_retention({"subject_definitions": "<Picture 3> is the reference image "
                          "for the bedroom scene."},
                         "[Shot 1] <Picture 3> only.", lang="en", replay_in=0.0)
line3 = [ln for ln in ret3.splitlines() if ln.startswith("<Picture 3>")][0]
if pp._SKIN_BOUNDARY not in line3:
    FAIL.append("⑥ 兜底场景句丢了肤色分界: %r" % line3[:200])

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
print("--- 拼好的正文末行 ---")
print(last[:240])
sys.exit(1 if FAIL else 0)
