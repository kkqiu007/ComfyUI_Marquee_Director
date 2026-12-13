# -*- coding: utf-8 -*-
"""规范化（skill 自动转化）的离线回归：``marquee_director/normalize.py``。

不依赖 comfy / torch —— normalize 与 prompt_pack 都是纯标准库，所以这个用例
在任何 Python 3.9+ 下都能跑：

    python tests/test_normalize_pack.py

守六条（每一条都是真实会遇到的稿子形态）：

  ① en-single（只有六段、没头部没段标题）→ 补出 8 行头部 + 段标题 + END OF PACK；
  ② 整段式 ``[Shot N]`` 脚本 → 沿镜头边界拆段，且每段都带六段字段；
  ③ 段内镜号从 5 开始（作者按全片编号）→ 重编为 1..M，``appears in`` 同步；
  ④ 接续段从 2 起是**对的**（回放镜占 [Shot 1]）→ 不许重编；
  ⑤ 段标题写**名义**时长（11s / 11s+1.6=12.6），不写网格吸附后的 12.25；
  ⑥ 幂等：把产物再规范化一次，文本逐字相同（这条守的是"配乐判据被自己补的
     纪律句误命中"那类回归 —— 见 prompt_pack 的 ``_FIXED_CLAUSES``）。
"""
import os
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(PKG))
sys.path.insert(0, PKG)

from marquee_director import normalize as nz          # noqa: E402
from marquee_director import prompt_pack as pp         # noqa: E402

_fails = []


def check(cond, msg):
    if not cond:
        _fails.append(msg)
        print("  FAIL " + msg)


SEG_HEAD = "########## S01 / 11s / EN ##########"

SINGLE = """subject_definitions:
<Subject 1> is the woman in <Picture 1>, early thirties, wearing a grey coat.
summary:
She walks to the window and speaks.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - her face and coat are retained exactly.
detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame.
[Shot 1] A medium shot holds her at the window in cold morning light, the camera static.
overall_soundscape:
Room tone and the tick of the radiator.
non_diegetic_music:
N/A
"""

SHOT_SCRIPT = """subject_definitions:
<Subject 1> is the woman in <Picture 1>, early thirties, wearing a grey coat.
summary:
She walks to the window and speaks.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - her face and coat are retained exactly.
detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame.
[Shot 1] At 00:00.000, a medium shot holds her at the window in cold morning light.
[Shot 2] At 00:06.000, the camera cuts to a close-up of her hand on the latch.
[Shot 3] At 00:11.000, the camera cuts to the door swinging open.
overall_soundscape:
Room tone and the tick of the radiator.
non_diegetic_music:
N/A
"""

BAD_NUMBERS = """########## S01 / 11s / EN ##########
subject_definitions:
<Subject 1> is the woman in <Picture 1>, early thirties, wearing a grey coat.
summary:
[reference generation]
She walks to the window and speaks.
retention_analysis:
<Subject 1> (appears in [Shot 5], [Shot 6]): fully_preserved - her face and coat are retained exactly.
detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame.
[Shot 5] At 00:00.000, a medium shot holds her at the window in cold morning light.
[Shot 6] At 00:06.000, the camera cuts to a close-up of her hand on the latch.
overall_soundscape:
Room tone and the tick of the radiator.
non_diegetic_music:
N/A
"""


def test_single_to_pack():
    res = nz.normalize(SINGLE)
    # 带 [Shot 1] 的六段稿会被解析层归到 shot-script 口径（拆段行为一致），
    # 所以这里只要求"不是 en-pack"，形态标签本身由解析结果决定。
    check(res.form != nz.FORM_PACK, "① 形态判定不应是 en-pack，实际 %s" % res.form)
    check(len(res.segments) == 1, "① 应解析出 1 段")
    check("MiniMax H3 SHOT PROMPT PACK" in res.pack_text, "① 缺 PACK 头部标题")
    check(SEG_HEAD in res.pack_text, "① 缺段标题 %r" % SEG_HEAD)
    check("ENGLISH VERSION" in res.pack_text, "① 缺 ENGLISH VERSION 分区")
    check("END OF PACK" in res.pack_text, "① 缺 END OF PACK")
    check(any("形态" in c for c in res.changes), "① 转化说明里应提到形态")
    print("PASS ① en-single → en-pack（头部 / 段标题 / END OF PACK 齐全）")


def test_shot_script_split():
    res = nz.normalize(SHOT_SCRIPT)
    check(res.form == nz.FORM_SHOTS, "② 形态判定应为 shot-script，实际 %s" % res.form)
    check(len(res.segments) >= 2, "② 11 秒三镜应被拆成多段，实际 %d 段" % len(res.segments))
    for seg in res.segments:
        fields = seg.get("fields") or {}
        check(bool((fields.get("detailed_description") or "").strip()),
              "② %s 缺 detailed_description" % seg.get("id"))
        check(bool((fields.get("subject_definitions") or "").strip()),
              "② %s 缺 subject_definitions" % seg.get("id"))
    check(res.pack_text.count("##########") >= 2 * 2, "② 段标题数量与段数不符")
    print("PASS ② shot-script 拆成 %d 段，每段六段字段齐全" % len(res.segments))


def test_renumber():
    res = nz.normalize(BAD_NUMBERS)
    detail = res.segments[0]["fields"]["detailed_description"]
    check("[Shot 5]" not in detail and "[Shot 6]" not in detail,
          "③ 段内镜号没有重编：%s" % detail[:60])
    check("[Shot 1]" in detail and "[Shot 2]" in detail, "③ 重编后应为 [Shot 1]/[Shot 2]")
    retention = res.segments[0]["fields"]["retention_analysis"]
    check("appears in [Shot 1], [Shot 2]" in retention,
          "③ appears in 没有同步：%r" % retention[:80])
    print("PASS ③ 镜号 5,6 → 1,2，appears in 同步")


def test_continuation_keeps_two():
    """接续段第一镜是回放镜（占 [Shot 1]），作者从 [Shot 2] 起写是对的。"""
    first = BAD_NUMBERS.replace("[Shot 5]", "[Shot 1]").replace(
        "[Shot 6]", "[Shot 2]").replace(
        "appears in [Shot 1], [Shot 2]", "appears in [Shot 1], [Shot 2]")
    second = (BAD_NUMBERS
              .replace("[Shot 5]", "[Shot 2]").replace("[Shot 6]", "[Shot 3]")
              .replace("########## S01 / 11s / EN ##########",
                       "########## S02 / 11s+1.6=12.6 / EN ##########")
              .replace("[reference generation]",
                       "[video continuation + reference generation]"))
    res = nz.normalize(first + "\n\n" + second)
    check(len(res.segments) == 2, "④ 应解析出 2 段，实际 %d" % len(res.segments))
    seg2 = res.segments[-1]
    check(float(seg2.get("replay_in") or 0.0) > 0,
          "④ 第二段应有回放窗，实际 %s" % seg2.get("replay_in"))
    detail = seg2["fields"]["detailed_description"]
    check("[Shot 2]" in detail and "[Shot 3]" in detail,
          "④ 接续段的 2/3 编号被误改：%s" % detail[:60])
    # 接续段里作者写 [Shot 1]（没给回放镜单独留号）也是合规的，不能被顶成 2
    plain = (BAD_NUMBERS
             .replace("[Shot 5]", "[Shot 1]").replace("[Shot 6]", "[Shot 2]")
             .replace("########## S01 / 11s / EN ##########",
                      "########## S02 / 11s+1.6=12.6 / EN ##########")
             .replace("[reference generation]",
                      "[video continuation + reference generation]"))
    r2 = nz.normalize(plain)
    check("[Shot 1]" in r2.segments[0]["fields"]["detailed_description"],
          "④ 接续段里合规的 [Shot 1] 被误改成 [Shot 2]")
    print("PASS ④ 接续段从 [Shot 1] 或 [Shot 2] 起，均未被重编")


def test_nominal_title():
    text = SHOT_SCRIPT
    res = nz.normalize(text)
    titles = [ln for ln in res.pack_text.splitlines() if ln.startswith("##########")]
    check(bool(titles), "⑤ 没有段标题")
    for title in titles:
        check("12.25" not in title and "14.375" not in title,
              "⑤ 段标题写了网格吸附值：%r" % title)
    res2 = nz.normalize(SINGLE.replace(SEG_HEAD, "########## S01 / 11s / EN ##########"))
    t2 = [ln for ln in res2.pack_text.splitlines() if ln.startswith("##########")]
    check(t2 and "/ 11s /" in t2[0], "⑤ 首段标题应写名义 11s，实际 %r" % (t2 or [""])[0])
    print("PASS ⑤ 段标题写名义时长（%s）" % (t2[0] if t2 else "?"))


def test_idempotent():
    for name, text in (("en-single", SINGLE), ("shot-script", SHOT_SCRIPT),
                       ("bad-numbers", BAD_NUMBERS)):
        once = nz.normalize(text)
        twice = nz.normalize(once.pack_text)
        check(once.pack_text == twice.pack_text,
              "⑥ %s 不幂等：第二遍又改了内容" % name)
        check(not twice.changes, "⑥ %s 第二遍仍有转化：%s" % (name, twice.changes))
    print("PASS ⑥ 三种形态均幂等（再规范化一次逐字相同）")


def test_music_not_self_triggered():
    """节点自己补的纪律句（含 "the score"）不得触发配乐判据。"""
    res = nz.normalize(SINGLE)
    check(not res.meta.get("music_hit"),
          "⑦ 自补纪律句误命中配乐：%s" % (res.meta.get("music_hit"),))
    seg = res.segments[0]
    check("A single low" not in (seg["fields"].get("non_diegetic_music") or ""),
          "⑦ 本该 N/A 的配乐字段被换成 MUSIC block")
    # 作者真的写了配乐词 → 必须命中
    loud = SINGLE.replace("Room tone and the tick of the radiator.",
                          "Room tone and the tick of the radiator, over a slow piano figure.")
    res2 = nz.normalize(loud)
    check(bool(res2.meta.get("music_hit")), "⑦ 作者写了 piano 却没命中配乐判据")
    print("PASS ⑦ 配乐判据：自补句不误命中，作者意图仍命中")


DIALECT_WITH_LEADING_SEPARATOR = """########## S01 / 10.6s / EN ##########
==========================================================
inherit: G0 (prepend verbatim)

subject_definitions:
<Subject 1> is the woman in <Picture 1>, early thirties, wearing a grey coat.
summary:
[reference generation]
She walks to the window and speaks.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - her face and coat are retained exactly.
detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame.
[Shot 1] A medium shot holds her at the window in cold morning light, the camera static.
overall_soundscape:
Room tone and the tick of the radiator.
non_diegetic_music:
N/A
"""


def test_leading_separator_is_not_segment_end():
    """段标题下一行就是纯 `====` 分隔线 → 不能把整段六字段吃掉。

    本机实跑的 5 段交付稿就是这种写法；以前 split_fields 一见分隔线就 break，
    结果每段只剩 auto_fix 补的 MUSIC block —— 面板「0 词 · 正文为空」。
    """
    segs, _meta, _issues = pp.parse_pack(
        DIALECT_WITH_LEADING_SEPARATOR, auto_fix=False)
    check(len(segs) == 1, "⑧ 应解析出 1 段，实际 %d" % len(segs))
    fields = segs[0]["fields"]
    for key in pp.FIELD_ORDER:
        check(bool((fields.get(key) or "").strip()),
              "⑧ 段头后的分隔线吃掉了 %s" % key)
    print("PASS ⑧ 段头后的装饰分隔线不再截断六字段")


def main():
    for fn in (test_single_to_pack, test_shot_script_split, test_renumber,
               test_continuation_keeps_two, test_nominal_title, test_idempotent,
               test_music_not_self_triggered,
               test_leading_separator_is_not_segment_end):
        fn()
    if _fails:
        print("\n%d 条失败" % len(_fails))
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
