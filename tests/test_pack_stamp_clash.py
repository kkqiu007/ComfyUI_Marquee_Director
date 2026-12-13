# -*- coding: utf-8 -*-
"""v36 回归：切点标号**撞车**要在解析报告里就说，别等渲完 30 分钟显卡才发现。

背景：2026-12-05 那轮真实渲染（`docs/selfcheck-2026-12-03-v26.md` §20.3）用逐帧
MAD 核对剧本切点，报了两个"没落地"的位置。回头查根因，两处都写在**用户剧本**里：

    [Shot 3] At 00:02.200 …      ← 同刻两刀（seg_01）
    [Shot 4] At 00:02.200 …
    [Shot 4] At 00:10.600 …      ← 只隔 0.40s（seg_03，成片落点还晚了 0.79s）
    [Shot 5] At 00:11.000 …

三条证据说明这不是节点改出来的：① 插件自带的工作流与 UI 里另存的那份**逐字同一套
时间码**；② en-pack 路径 `parse_pack` 出来的正文里时间码原样保留（`issues` 0 条）；
③ 整段式（shot-script）路径会重排镜头号、平移时钟，但实测**间距保持不变**（1.2s 步长
进去，出来还是 1.2s），节点不会凭空造出紧挨的两刀。

问题是老稿子过得了校验：`validate_segment` 那句「镜头顺序的时间码不是严格递增」判的是
``b < a``，同刻（``b == a``）不算倒退 —— 直接把判据改成 ``b <= a`` 又会误杀正常稿，
因为参与比较的 ``heads`` 混着台词行的时间码。所以这里走的是既有 ``notes`` 信道
（与 `_cutaway_notes` 同级，报告末尾「写作提示」一节）：**只报不拦**，`on_issue=error`
不会被这条掐掉一次本来能渲的渲染。

钉住的事：

1. 同刻与 <0.5s 的两刀都要报，且报出的镜号/时间码能在剧本里原文搜到；
2. **逐段查** —— 段内时间轴每段都从 00:00.000 重新起算，跨段合并会把五段各自的
   00:01.600 认成"五次撞车"（当天探针真踩过，误报 1.6/2.2/3.2）；
3. 段首 00:00.000 是段锚不是切点；句中回指的 ``[Shot 2]`` 不是镜头行；
4. 新判据与 `engine.CUT_PLAN_TOLERANCE_S` 同值（渲前提示与渲后核对不能分家）；
5. 这条**不产生 issue**，且真的挂在 `format_report` 的写作提示一节里。

跑法（ComfyUI 的 python，离线，不需要 GPU）::

    python tests/test_pack_stamp_clash.py
"""
import importlib.machinery
import importlib.util
import io
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

_ld = importlib.machinery.SourceFileLoader(
    "md_prompt_pack_stamp", os.path.join(PKG, "marquee_director", "prompt_pack.py"))
_sp = importlib.util.spec_from_loader("md_prompt_pack_stamp", _ld)
pp = importlib.util.module_from_spec(_sp)
sys.modules["md_prompt_pack_stamp"] = pp
_ld.exec_module(pp)

FIRST_LINE = ("On-screen text must not appear anywhere in the frame. The room is "
              "bare, the light even, nothing written on any surface in view.")
BODY = ("The camera holds a locked-off medium close-up of <Subject 1>, chest and up, "
        "breathing evenly, no text anywhere in frame.")


def _seg(sid, lines):
    """拼一个只填了 detailed_description 的段（notes 信道只读这一个字段）。"""
    detail = FIRST_LINE + "\n" + "\n".join(lines)
    return {"id": sid, "fields": {"detailed_description": detail},
            "gen_seconds": 12.0, "new_seconds": 12.0, "handoff_seconds": 1.625,
            "replay_in": 1.625, "hard_cut": False}


def _shot(no, clock):
    head = "[Shot %d] 00:00.000 " % no if clock is None else \
           "[Shot %d] At %s " % (no, clock)
    return head + BODY


def _fmt(second):
    return "%02d:%06.3f" % (int(second // 60), second % 60)


def _lines(times, first_without_at=True):
    out = []
    for index, second in enumerate(times, 1):
        if index == 1 and first_without_at:
            out.append(_shot(index, None))
        else:
            out.append(_shot(index, _fmt(second)))
    return out


def notes(*segs):
    return pp._shot_stamp_clash_notes(list(segs))


def _full_seg(lines, sid="S01"):
    """字段齐全的段：``validate_segment`` 与 ``format_report`` 都要吃得下。"""
    detail = FIRST_LINE + "\n" + "\n".join(lines)
    return {"id": sid, "lang": "en", "new_seconds": 9.0, "gen_seconds": 9.0,
            "handoff_seconds": 1.625, "replay_in": 1.625, "hard_cut": False,
            "task": "generate_video", "pictures": [], "videos": [],
            "subjects": ["1"], "speakers": [], "issues": [], "fixes": [],
            "fields": {"summary": "[reference generation] a man enters",
                       "subject_definitions": "<Subject 1> is a middle aged man.",
                       "overall_soundscape": "room tone, distant traffic",
                       "detailed_description": detail,
                       "non_diegetic_music": "N/A",
                       "retention_analysis": "fully_preserved framing"}}


class RealRound(unittest.TestCase):
    """本轮成片里真踩过的两处，逐字搬到测试里。"""

    def test_same_clock_on_two_shots_is_named(self):
        seg = _seg("S01", _lines([0.0, 1.6, 2.2, 2.2, 2.9, 5.6]))
        got = notes(seg)
        self.assertEqual(len(got), 1, got)
        self.assertIn("S01", got[0])
        self.assertIn("[Shot 3]/[Shot 4] 同标 00:02.200", got[0])
        self.assertIn("0.50s", got[0])

    def test_sub_grid_gap_is_named_with_its_own_gap(self):
        seg = _seg("S03", _lines([0.0, 1.6, 4.2, 10.6, 11.0]))
        got = notes(seg)
        self.assertEqual(len(got), 1, got)
        self.assertIn("[Shot 4]00:10.600 → [Shot 5]00:11.000（间隔 0.40s）", got[0])

    def test_the_two_findings_are_the_only_two_in_the_real_script(self):
        """整份真剧本跑一遍：只有 seg_01 / seg_03 该被点名。

        读的是仓库里的工作流 JSON（就是本轮在跑的那份）。文件没了就跳过 —— 这条
        是"别误报"的保险，不该变成"文件搬走就红"。
        """
        path = os.path.join(PKG, "workflows",
                            "h3_director_unlimited_storyboard_w6a8_turbofusion8.json")
        if not os.path.exists(path):
            self.skipTest("工作流样本不在仓库里")
        import json
        with io.open(path, encoding="utf-8") as fh:
            wf = json.load(fh)
        raw = [n for n in wf["nodes"] if n.get("id") == 361][0]["widgets_values"][0]
        segs, meta, issues = pp.parse_pack(raw)
        self.assertEqual(meta.get("layout"), "en-pack", meta.get("layout"))
        self.assertEqual([s["id"] for s in segs],
                         ["S01", "S02", "S03", "S04", "S05"])
        hit = {}
        for seg in segs:
            got = pp._shot_stamp_clash_notes([seg])
            if got:
                hit[seg["id"]] = got[0]
        self.assertEqual(sorted(hit), ["S01", "S03"], hit.keys())
        self.assertIn("同标 00:02.200", hit["S01"])
        # 样本工作流 2026-12-13 换成 v3 PACK（段长贴合本机上限）后，S03 的相邻
        # 切点是 00:10.400 → 00:10.500，间隔 0.10s；判据本身没变，只跟着样本走。
        self.assertIn("间隔 0.10s", hit["S03"])


class DoesNotCryWolf(unittest.TestCase):
    def test_wide_spacing_is_silent(self):
        self.assertEqual(notes(_seg("S01", _lines([0.0, 1.6, 3.2, 5.2, 8.6]))), [])

    def test_each_segment_restarts_at_zero(self):
        """五段各自的 00:01.600 不是撞车 —— 段内时间轴每段重新起算。

        这条钉的是当天探针自己的 bug：跨段合并时间码会报出 1.6/2.2/3.2 三组假撞车。
        """
        segs = [_seg("S%02d" % i, _lines([0.0, 1.6, 3.4, 6.2])) for i in range(1, 6)]
        self.assertEqual(notes(*segs), [])

    def test_segment_anchor_is_not_a_cut(self):
        """00:00.000 是段锚：它自己不算切点，也不该和第二镜的 0.300 凑成紧挨。"""
        seg = _seg("S01", _lines([0.0, 0.3, 3.0, 6.0]))
        self.assertEqual(pp._shot_stamp_seconds(
            seg["fields"]["detailed_description"])[0], (2, 0.3))
        self.assertEqual(notes(seg), [])

    def test_prose_mention_of_a_shot_is_not_a_marker(self):
        detail = FIRST_LINE + "\n" + "\n".join([
            _shot(1, None), _shot(2, "00:01.600"), _shot(3, "00:03.200"),
            "The framing answers [Shot 2] at 00:01.700 without cutting again.",
        ])
        seg = _seg("S01", detail.split("\n")[1:])
        seg["fields"]["detailed_description"] = detail
        self.assertEqual(pp._shot_stamp_seconds(detail), [(2, 1.6), (3, 3.2)])
        self.assertEqual(notes(seg), [])

    def test_only_one_shot_line_is_silent(self):
        self.assertEqual(notes(_seg("S01", _lines([0.0, 1.6]))), [])


class Parsing(unittest.TestCase):
    def test_clock_without_milliseconds_is_still_seen(self):
        """``At 00:12``（省小数）本来就是合法写法，不能因为它看不见就放过撞车。"""
        detail = FIRST_LINE + "\n" + "\n".join(
            [_shot(1, None), _shot(2, "00:01.600"), "[Shot 3] At 00:12 " + BODY,
             "[Shot 4] At 00:12.300 " + BODY])
        seg = _seg("S01", detail.split("\n")[1:])
        seg["fields"]["detailed_description"] = detail
        self.assertEqual(pp._shot_stamp_seconds(detail)[-2:], [(3, 12.0), (4, 12.3)])
        got = notes(seg)
        self.assertEqual(len(got), 1, got)
        self.assertIn("间隔 0.30s", got[0])

    def test_heading_and_list_forms_are_recognised(self):
        detail = FIRST_LINE + "\n" + "\n".join(
            ["### [Shot 2] At 00:01.600 " + BODY, "- [Shot 3] At 00:01.600 " + BODY])
        self.assertEqual(pp._shot_stamp_seconds(detail), [(2, 1.6), (3, 1.6)])

    def test_fmt_matches_the_clock_written_in_the_script(self):
        self.assertEqual(pp._fmt_shot_clock(2.2), "00:02.200")
        self.assertEqual(pp._fmt_shot_clock(65.5), "01:05.500")


class Junk(unittest.TestCase):
    def test_bad_input_never_raises(self):
        for bad in (None, [], {}, [{}], [{"id": "S01"}],
                    [{"id": "S01", "fields": {}}],
                    [{"id": "S01", "fields": {"detailed_description": None}}],
                    [{"id": "S01", "fields": {"detailed_description": 7}}],
                    [{"id": "S01", "fields": {"detailed_description":
                                             "[Shot 1] no clock here"}}]):
            self.assertTrue(pp._shot_stamp_clash_notes(bad) == [], repr(bad))

    def test_many_pairs_are_capped_in_one_line(self):
        seg = _seg("S01", _lines([0.0] + [0.1 * i for i in range(1, 13)]))
        got = notes(seg)
        self.assertEqual(len(got), 1)
        self.assertIn("另有", got[0])
        self.assertLess(len(got[0]), 900, "样本太多会把报告撑爆")


class Wiring(unittest.TestCase):
    def test_constant_matches_the_render_side_tolerance(self):
        """渲前提示与渲后核对必须同一个口径，不然报告会自相矛盾。

        读源码而不是 import：engine.py 模块层要 torch / comfy，离线跑不了。
        """
        with io.open(os.path.join(PKG, "marquee_director", "engine.py"),
                     encoding="utf-8") as fh:
            eng = fh.read()
        m = re.search(r"^CUT_PLAN_TOLERANCE_S\s*=\s*([0-9.]+)", eng, re.M)
        self.assertTrue(m, "engine 里的 CUT_PLAN_TOLERANCE_S 不见了")
        self.assertEqual(float(m.group(1)), pp.SHOT_STAMP_MIN_GAP)

    def test_note_lands_in_the_writing_section(self):
        text = pp.format_report([_full_seg(_lines([0.0, 1.6, 2.2, 2.2]))], {}, [])
        self.assertIn("写作提示（不影响本次渲染", text)
        self.assertIn("切点标号挤在", text)

    def test_it_is_a_note_not_an_issue(self):
        """撞车不能进 issues：on_issue=error 会因为一条改稿建议掐掉一次能渲的渲染。"""
        tight = _lines([0.0, 1.6, 2.2, 2.2, 5.0, 8.0])
        wide = _lines([0.0, 1.6, 2.2, 2.9, 5.0, 8.0])
        seg = _full_seg(tight)
        wide_seg = _full_seg(wide)          # 同一份段，只有切点间距不同
        a = [str(i) for i in pp.validate_segment(seg, is_last=True)]
        b = [str(i) for i in pp.validate_segment(wide_seg, is_last=True)]
        self.assertEqual(a, b, "紧挨的切点不该改变 issues 列表：%r vs %r" % (a, b))
        self.assertTrue(pp._shot_stamp_clash_notes([seg]))
        self.assertEqual(pp._shot_stamp_clash_notes([wide_seg]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
