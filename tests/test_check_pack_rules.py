# -*- coding: utf-8 -*-
"""2026-12-13 自检脚本回归：``marquee_director/skill/check_pack.py`` 的两处口径。

这个脚本此前**没有任何用例**，于是它一边给出假阳性、一边对真问题保持沉默：

* 假阳性（时间）：段标题写 ``10s+1.6=11.6``，节点却按双时钟网格把 ``gen`` 向上
  吸附到 **12.250s**（294 帧 = 39+51×5，见 ``prompt_pack._build_segment`` 里的
  ``gen = chain_seconds(gen)``）。自检拿 11.6 判越界，把一份**写法完全正确**的
  PACK 报出 7 条硬错（曹贼的性价比：S02/S04/S05「时间码 12.250s 超出 11.600s」
  + S04/S05「尾窗里有台词 10.600s」）。硬错会让作者去改短没写错的分镜 —— 代价是
  成片丢内容，不是难看。
* 沉默（颜色）：SKILL §6.7「场景色≠人物肤色」与 §5.5「换景必开新段硬切」此前
  **一条判据都没有**。实测 v7 成片定妆图 R/G 1.52 → 1.76~1.78、Lab 色度
  19.8 → 29.8 而 L 只降 2~4（场景调色被涂到人物身上），稿子里通篇是
  "both reduced to warm silhouettes by the candle" / "his face held in shadow"，
  自检一句没说。

守六条（④⑤⑥ 同时钉住「新增判据只报告」这条硬约束：颜色与换景只能进 warns）：
  ① ``chain_seconds`` 与 ``prompt_pack.chain_seconds`` 逐值相同（镜像实现必须同步）；
  ② 吸附后的段长内时间码不再报硬错，且给出「段标题 X → 节点 Y」的说明；
  ③ 真越界（超出吸附后的秒数）照旧报硬错 —— 没把闸门改成摆设；
  ④ §6.7 三条措辞/位置判据都出 warns；
  ⑤ 作者把分界句写在正文末尾 → 「末尾缺句」那条**闭嘴**（不重复唠叨）；
  ⑥ 跨段换景没声明 hard cut → warns 出现；声明了 → 不出现；两种情况退出码都是 0。

跑法（必须用 ComfyUI 的内嵌解释器）：
    <ComfyUI>/python_embeded/python.exe tests/test_check_pack_rules.py
"""
import importlib.machinery
import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "marquee_director")
sys.path.insert(0, PKG)


def load(name, path):
    ld = importlib.machinery.SourceFileLoader(name, path)
    sp = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(sp)
    ld.exec_module(mod)
    return mod


cp = load("cp", os.path.join(PKG, "skill", "check_pack.py"))
pp = load("pp_mirror", os.path.join(PKG, "prompt_pack.py"))

FAIL = []

SUBJ = ("<Subject 1> is the man in <Picture 1>. "
        "<Picture 3> is the reference image for the candlelit bedroom scene.")
RET = ("<Subject 1>: fully_preserved - identity retained; his face held in shadow. "
       "<Picture 3>: fully_preserved - the room, its lacquer and its light "
       "direction are retained.")
TAIL = ("Keep every person's skin tone exactly as their own reference picture shows "
        "it: the set's colour and the light grade the room, not the people.")
D1 = ("No on-screen text, subtitles or captions anywhere in the frame.\n"
      # 台词必须落在回放区（1.625s）**之外**：写 00:01.620 会被判「回放区里有新台词」，
      # 那是真错，不是本用例要的噪声。
      "[Shot 1] At 00:01.700 <Subject 1> stands by the table; both reduced to warm "
      "silhouettes by the candle. (S1) says: <d>[Chinese] 坐。</d> from 00:02.000 "
      "to 00:03.000.\n"
      "[Shot 2] At 00:05.000 he sits. <Picture 3> holds the room.\n"
      "[Shot 3] At 00:12.200 the candle gutters.")

SEG2 = """########## S03 / 8s / %s ##########
subject_definitions:
<Subject 1> is the man in <Picture 1>. <Picture 5> is the reference image for the corridor scene.

summary:
[reference generation] HARD CUT to the corridor.

retention_analysis:
<Subject 1>: fully_preserved - identity retained. <Picture 5>: fully_preserved - the corridor and its light direction; every person's skin tone stays as their own reference picture shows it.

detailed_description:
No on-screen text, subtitles or captions anywhere in the frame.
[Shot 1] At 00:02.000 <Subject 1> walks. (S1) says: <d>[Chinese] 走。</d> from 00:02.200 to 00:03.200.
[Shot 2] At 00:05.000 he stops.

overall_soundscape:
Footsteps on stone.

non_diegetic_music:
None.
"""


def seg_block(sid, dur, lang_slot, subj=SUBJ, ret=RET, detail=D1):
    return ("########## %s / %s / %s ##########\n"
            "subject_definitions:\n%s\n\n"
            "summary:\n[video continuation + reference generation] the room at night.\n\n"
            "retention_analysis:\n%s\n\n"
            "detailed_description:\n%s\n\n"
            "overall_soundscape:\nRoom tone, no score changes.\n\n"
            "non_diegetic_music:\nNone.\n" % (sid, dur, lang_slot, subj, ret, detail))


def check(detail=D1, dur="10s+1.6=11.6", ret=RET, subj=SUBJ, sid="S02"):
    """标题行以下的部分交给 ``check_segment``（它自己会 split_fields）。"""
    lines = seg_block(sid, dur, "EN", subj, ret, detail).splitlines()[1:]
    return cp.check_segment(sid, dur, "EN", lines, False, False, 4)


# --- ① 网格镜像 ---------------------------------------------------------
for s in (0.4, 5.0, 8.0, 9.6, 11.6, 12.25, 14.375, 15.0, 20.0):
    if abs(cp.chain_seconds(s) - pp.chain_seconds(s)) > 1e-6:
        FAIL.append("① %.3fs：自检 %.4f vs 节点 %.4f"
                    % (s, cp.chain_seconds(s), pp.chain_seconds(s)))

# --- ② / ③ 时间码按吸附后的秒数判 --------------------------------------
errs, warns, info = check()
if abs(info["gen"] - 12.25) > 1e-6:
    FAIL.append("② gen 没吸附到 12.250：%s" % info["gen"])
if any("超出生成时长" in e for e in errs):
    FAIL.append("② 12.200s 在吸附后的 12.250s 内仍报硬错：%s" % errs)
if not any("吸附" in w for w in warns):
    FAIL.append("② 没说明段标题与吸附值不同：%s" % warns)
# 假阳性的算术证据（旧代码就是拿名义 11.6 判的）
if not (12.200 > 11.6 and 12.200 <= cp.chain_seconds(11.6)):
    FAIL.append("② 用例失效：名义 11.6 与吸附值的关系不成立")

errs2, _, _ = check(detail=D1.replace("00:12.200", "00:13.500"))
if not any("超出生成时长" in e for e in errs2):
    FAIL.append("③ 真越界（13.500s > 12.250s）没报硬错：%s" % errs2)

# --- ④ / ⑤ §6.7 判据 ---------------------------------------------------
tint = [w for w in warns if "§6.7" in w]
if len(tint) < 2:
    FAIL.append("④ §6.7 判据只有 %d 条：%s" % (len(tint), warns))
if not any("环境色" in w and "retention" in w for w in warns):
    FAIL.append("④ retention 里的 warm silhouette / held in shadow 没被抓出来")
if not any("正文末尾" in w for w in warns):
    FAIL.append("④ 正文末尾缺分界句没报")
if not any("场景图" in w for w in warns):
    FAIL.append("④ 场景行缺分界句没报（subject_definitions 声明了场景图）")
if any("§6.7" in e or "肤色" in e for e in errs):
    FAIL.append("⑤ 颜色判据进了 errs = 会拦交付，违反只报告")

# 作者把分界句写在对的位置 → 「末尾缺句」闭嘴，行内措辞照报
errs3, warns3, _ = check(detail=D1 + "\n" + TAIL,
                         ret=("<Subject 1>: fully_preserved - identity retained; every "
                              "person's skin tone stays as <Picture 1> shows it. "
                              "<Picture 3>: fully_preserved - the room and its light "
                              "direction are retained."))
if any("正文末尾" in w for w in warns3):
    FAIL.append("⑤ 已写对位置的稿子仍被唠叨末尾缺句：%s" % warns3)
if not any("环境色" in w for w in warns3):
    FAIL.append("⑤ 位置写对了，但行内把人物交给环境色的措辞也该报")
if any("场景图" in w for w in warns3):
    FAIL.append("⑤ 作者已在别处锁过肤色，场景行那条不该再报：%s" % warns3)

# --- ⑥ 换景未声明硬切（跨段）--------------------------------------------
def build(lang_slot):
    """段头只有三个槽位（``id / dur / lang``），``_SEG_RE`` 的 ``[^/#]`` 不吃斜杠 ——
    硬切写在第三个槽位：``### S03 / 8s / hard cut ###``。"""
    return seg_block("S02", "10s+1.6=11.6", "EN") + "\n" + (SEG2 % lang_slot)


def run_main(text):
    fd, path = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    buf = []

    class _Tee(object):
        def write(self, s):
            buf.append(s)
            return len(s)

        def flush(self):
            pass

    old = sys.stdout
    sys.stdout = _Tee()
    try:
        rc = cp.main([path, "--pictures", "5"])
    finally:
        sys.stdout = old
        os.unlink(path)
    return rc, "".join(buf)


rc_soft, out_soft = run_main(build("EN"))          # 换景没声明硬切
rc_hard, out_hard = run_main(build("HARD CUT"))    # 声明了
if "换景未声明 hard cut" not in out_soft:
    FAIL.append("⑥ 换景没声明 hard cut 时没报")
if "换景未声明 hard cut" in out_hard:
    FAIL.append("⑥ 声明了 hard cut 仍在报")
if rc_soft != 0 or rc_hard != 0:
    FAIL.append("⑥ 只报告却影响退出码：%r / %r" % (rc_soft, rc_hard))

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
