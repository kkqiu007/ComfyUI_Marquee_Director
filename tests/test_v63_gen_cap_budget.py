# -*- coding: utf-8 -*-
"""v63 回归：单段生成上限被压低之后，上游三处口径必须自洽（2026-12-13）。

取证（运行中的工作流，节点 700 ``H3Director`` 在 ``_oversize_guard`` 硬停）：
脚本三段写 ``11s+1.6=12.6`` —— **在规范带里**（SKILL §2：单段新增 5–11 s），而本机
``run_nvidia_gpu_perf.bat`` 把 ``MARQUEE_MAX_GEN_SECONDS`` 压到了 12 s。于是：

1. 解析层把 ``gen`` 向上吸附到链网格（12.625 → **14.375 s / 345 帧**），``new_seconds``
   跟着变成 12.75 s；解析报告**一个字不报**（规范带算的是 11 + 2.083 = 13.083 s）。
2. 用户排队之后，导演节点才在渲染前硬停（白排一次队 + 白加载一次模型）。
3. 报错文案只说「要 12.75 秒新增 > 上限 12 秒」—— 作者写的是 11 s，看到 12.75 会
   以为脚本写错了，也看不出"最多能写多少"。

同一轮自查还量出两处**角色判据**的洞：
* 场景声明句里没有 ``scene``/``background``/``场景``/``背景`` 字样时（实测
  「<Picture 3> is the reference image for the candlelit room of the old pleasure
  house.」），``picture_roles`` 判不出它是场景 → 光/色对账整篇静默、场景兜底句不生效；
* 场景图被认出来之后，节点会给**接续段**也补 ``([Shot N] first frame)`` —— 那一段的
  首帧是上一段的尾帧，不是场景图；这句正是 v62 实测把人物肤色带走的载体之一。

本文件钉五件事：
* :func:`prompt_pack._picture_role` 认得"声明句 + 地点名词"，且**不**把人物声明句
  （带 ``Subject N``）或正文提及句升级成场景；
* ``_seg_retention`` 在**接续段**不再注入首帧标注，作者自己写的标注照用；
* 解析层按调用方注入的 ``gen_limit()`` 报 ``gen_over_limit``（**只报不改**：段数、
  时长、提示词不动；``prompt_pack`` 不 import storyboard，见 ``gen_ceiling``）；
* ``to_shots_json`` 把作者写的名义秒数带给下游；
* ``director._oversize_guard`` 的文案把「作者写的 / 网格对齐后 / 本机上限 / 最多可写」
  四个口径分开。

跑法（ComfyUI 的 python）::

    python tests/test_v63_gen_cap_budget.py
"""
import io
import os
import sys
import unittest
from unittest import mock

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _cand in (HERE, ROOT):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

import test_director_flow_v21 as FLOW                       # noqa: E402
from marquee_director import prompt_pack as PP              # noqa: E402
from marquee_director import storyboard as SB               # noqa: E402

#: 实测那份活文本里的场景声明句 —— 没有 scene / background 字样。
PLACE_DECL = ("<Picture 3> is the reference image for the candlelit room of the "
              "old pleasure house.")
PERSON_DECL = "<Picture 1> is the reference image for Subject 1."


class SceneRoleDetection(unittest.TestCase):
    def test_place_noun_declaration_is_a_scene(self):
        roles = PP.picture_roles(PERSON_DECL + " " + PLACE_DECL)
        self.assertEqual(roles["3"], {"subject": None, "scene": True}, roles)
        self.assertEqual(roles["1"], {"subject": "1", "scene": False}, roles)

    def test_person_declaration_with_a_place_word_stays_a_person(self):
        """人物声明句里出现地点名词（"the man standing in the room"）不得升级成场景。"""
        roles = PP.picture_roles(
            "<Picture 1> is the reference image for Subject 1, the man standing "
            "in the candlelit room of the old pleasure house.")
        self.assertEqual(roles["1"], {"subject": "1", "scene": False}, roles)

    def test_mention_line_never_upgrades_a_role(self):
        """正文/保留声明里的提及句（无 reference image 判据）不认领角色。"""
        roles = PP.picture_roles(
            "<Picture 3>: fully_preserved - the room, its furniture and its light "
            "direction are retained exactly as the picture in every shot.")
        got = roles.get("3")
        if got is not None:
            self.assertEqual(got, {"subject": None, "scene": False}, got)

    def test_chinese_place_declaration(self):
        roles = PP.picture_roles("<Picture 3> 是这间卧室的参考图。")
        self.assertTrue(roles["3"]["scene"], roles)

    def test_keyword_path_is_unchanged(self):
        roles = PP.picture_roles(
            "<Picture 3> is the reference image for the ancient bedroom scene.")
        self.assertTrue(roles["3"]["scene"], roles)


SEGMENT = """\
subject_definitions:
<Subject 1> is the person in <Picture 1> (Wang).
%s

summary:
%s

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identical to Picture 1.
<Picture 1> (appears in [Shot 1]): fully_preserved - his face is identical to Picture 1.
%s

detailed_description:
No text, subtitles, captions, timecodes, watermarks or any graphic overlay appear anywhere in the frame.
CAMERA: static 35mm medium shot at eye level, locked off, no push, no pull.
LIGHTING: a single warm candle off frame left, deep shadow to the right, no fill.
%s

overall_soundscape:
Distant watch drums, a candle wick splitting.

non_diegetic_music:
N/A
"""

FIRST_DETAIL = ("[Shot 1] At 00:00.000, <Subject 1> stands in the doorway of the "
                "room in <Picture 3>, his face as in <Picture 1>.")
NEXT_DETAIL = ("[Shot 1] The segment opens on an exact replay of the closing 1.625 "
               "seconds of the preceding take and carries that motion straight "
               "through, so the join is invisible.\n"
               "[Shot 2] At 00:01.625, <Subject 1> stands in the doorway of the "
               "room in <Picture 3>, his face as in <Picture 1>.")


#: ``_seg_retention`` 只在「脚本 → PACK」那条路上被调用（``_shot_seg_body``）；
#: 解析一份**已经是 PACK** 的文本时，作者写的 retention 原样透传 —— 所以这组直接
#: 打函数（与 v62 同一口径）。
GLOBALS = {
    "subject_definitions": ("<Subject 1> is the person in <Picture 1> (Wang).\n"
                           + PLACE_DECL),
    "retention_analysis": (
        "<Subject 1> (appears in [Shot 1]): fully_preserved - identical to Picture 1.\n"
        "<Picture 1> (appears in [Shot 1]): fully_preserved - his face is identical to Picture 1.\n"
        "%s"),
}


def _retention(scene_line, replay_in=None):
    fields = dict(GLOBALS)
    fields["retention_analysis"] = GLOBALS["retention_analysis"] % scene_line
    return PP._seg_retention(fields, FIRST_DETAIL, replay_in=replay_in)


PLAIN = "<Picture 3>: fully_preserved - the room is kept whole."
AUTHORED = "<Picture 3> (scene reference): fully_preserved - the room is kept whole."


class FirstFrameLabelGate(unittest.TestCase):
    def test_first_segment_still_gets_the_label(self):
        out = _retention(PLAIN)
        self.assertIn("<Picture 3> ([Shot 1] first frame): fully_preserved", out)

    def test_continuation_segment_gets_no_label(self):
        """接续段首帧是上一段尾帧 —— 不得把场景图标成本段首帧。"""
        out = _retention(PLAIN, replay_in=1.625)
        self.assertIn("<Picture 3>: fully_preserved", out)
        self.assertNotIn("first frame", out)

    def test_author_label_wins_on_both_kinds_of_segment(self):
        for replay in (None, 1.625):
            out = _retention(AUTHORED, replay_in=replay)
            self.assertIn("<Picture 3> (scene reference): fully_preserved", out)
            self.assertNotIn("first frame", out)

    def test_person_picture_never_gets_a_label(self):
        for replay in (None, 1.625):
            out = _retention(PLAIN, replay_in=replay)
            self.assertIn("<Picture 1>: fully_preserved", out)
            self.assertNotIn("<Picture 1> (", out)


def _cap_pack(second_title):
    head = "########## S01 / 8s / EN ##########\n"
    mid = "########## S02 / %s / EN ##########\n" % second_title
    return (head + SEGMENT % (PLACE_DECL, "[reference generation] A night scene.",
                              "<Picture 3>: fully_preserved - the room is kept whole.",
                              FIRST_DETAIL)
            + "\n" + mid
            + SEGMENT % (PLACE_DECL,
                         "[video continuation + reference generation] A night scene.",
                         "<Picture 3>: fully_preserved - the room is kept whole.",
                         NEXT_DETAIL))


def _codes(seg):
    return [getattr(i, "code", "") for i in seg["issues"]]


class GenCapBudget(unittest.TestCase):
    """解析层按**注入**的上限对账（``prompt_pack`` 不 import storyboard，见
    :func:`prompt_pack.gen_ceiling`）；调用方（节点 720 / 面板预览）传
    ``storyboard.gen_limit()``。"""

    def test_cap_issue_fires_and_is_report_only(self):
        with mock.patch.dict(os.environ, {"MARQUEE_MAX_GEN_SECONDS": "12"}):
            segs, _meta, issues = PP.parse_pack(
                _cap_pack("11s+1.6=12.6"), language="en", default_duration=11.0,
                auto_fix=True, gen_limit=SB.gen_limit())
        self.assertEqual(len(segs), 2)
        self.assertIn("gen_over_limit", _codes(segs[1]))
        text = "\n".join(str(i) for i in segs[1]["issues"]
                         if getattr(i, "code", "") == "gen_over_limit")
        self.assertIn("14.375", text)          # 链网格对齐后的真实生成时长
        self.assertIn("12.25", text)           # 本机上限落在链网格上的那一格
        self.assertIn("294", text)
        self.assertIn("10.625", text)          # 这一段最多能写多少新增
        self.assertIn("11", text)              # 作者写的名义秒数
        # 只报不改：段界与时长一个字不动。
        self.assertEqual(segs[1]["new_seconds"], 12.75)
        self.assertEqual(segs[1]["gen_seconds"], 14.375)
        self.assertTrue(any("gen_over_limit" == getattr(i, "code", "")
                            for i in issues))

    def test_fitting_segment_is_silent(self):
        with mock.patch.dict(os.environ, {"MARQUEE_MAX_GEN_SECONDS": "12"}):
            segs, _meta, _issues = PP.parse_pack(
                _cap_pack("10s+1.6=11.6"), language="en", default_duration=11.0,
                auto_fix=True, gen_limit=SB.gen_limit())
        self.assertNotIn("gen_over_limit", _codes(segs[1]))
        self.assertEqual(segs[1]["gen_seconds"], 12.25)

    def test_default_cap_is_silent(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MARQUEE_MAX_GEN_SECONDS", None)
            segs, _meta, _issues = PP.parse_pack(
                _cap_pack("11s+1.6=12.6"), language="en", default_duration=11.0,
                auto_fix=True, gen_limit=SB.gen_limit())
        self.assertNotIn("gen_over_limit", _codes(segs[1]))

    def test_no_injected_limit_means_no_cap_report(self):
        """不传上限就不对账 —— 独立加载 prompt_pack 的工具/测试仍然跑得动。"""
        with mock.patch.dict(os.environ, {"MARQUEE_MAX_GEN_SECONDS": "12"}):
            segs, _meta, _issues = PP.parse_pack(
                _cap_pack("11s+1.6=12.6"), language="en", default_duration=11.0,
                auto_fix=True)
        self.assertNotIn("gen_over_limit", _codes(segs[1]))
        self.assertEqual(segs[1]["gen_seconds"], 14.375)

    def test_shots_json_carries_the_authored_nominal(self):
        segs, _meta, _issues = PP.parse_pack(
            _cap_pack("11s+1.6=12.6"), language="en", default_duration=11.0,
            auto_fix=True)
        shot = PP.to_shots_json(segs)["shots_info"][1]
        self.assertEqual(shot["new_seconds_nominal"], 11.0)
        self.assertEqual(shot["duration"], 12.75)


def _director_ns():
    ns = {"storyboard_mod": SB}
    FLOW._load_defs(FLOW.SOURCE / "director.py", {"_oversize_guard"}, ns)
    return ns


class OversizeGuardMessage(unittest.TestCase):
    def test_message_separates_the_four_numbers(self):
        ns = _director_ns()
        with mock.patch.dict(os.environ, {"MARQUEE_MAX_GEN_SECONDS": "12"}):
            plan = SB.shot_plan(12.75, 1.625, 1.625, True)
        plans = [{"shot": {"new_seconds_nominal": 11.0}, "seconds": 12.75,
                  "replay_in": 1.625, "tail_out": 1.625, "plan": plan}]
        with self.assertRaises(ValueError) as ctx:
            ns["_oversize_guard"](plans, ["S02"], 0)
        msg = str(ctx.exception)
        self.assertIn("作者写新增 11 秒", msg)
        self.assertIn("12.75", msg)            # 链网格对齐后要的新增
        self.assertIn("14.375", msg)           # = 新增 + 回放
        self.assertIn("12.25", msg)            # 本机上限落在链网格上
        self.assertIn("294", msg)
        self.assertIn("10.625", msg)           # 这一镜最多能写多少新增
        self.assertIn("2.125", msg)            # 内容缺口

    def test_no_nominal_still_reports_the_budget(self):
        """老链路（shots.json 里没有名义秒数）照样报得出最多可写。"""
        ns = _director_ns()
        with mock.patch.dict(os.environ, {"MARQUEE_MAX_GEN_SECONDS": "12"}):
            plan = SB.shot_plan(12.75, 1.625, 1.625, True)
        plans = [{"shot": {}, "seconds": 12.75, "replay_in": 1.625,
                  "tail_out": 1.625, "plan": plan}]
        with self.assertRaises(ValueError) as ctx:
            ns["_oversize_guard"](plans, ["第 1 镜"], 0)
        self.assertIn("10.625", str(ctx.exception))

    def test_silent_when_it_fits(self):
        ns = _director_ns()
        with mock.patch.dict(os.environ, {"MARQUEE_MAX_GEN_SECONDS": "12"}):
            plan = SB.shot_plan(10.625, 1.625, 1.625, True)
        plans = [{"shot": {}, "seconds": 10.625, "replay_in": 1.625,
                  "tail_out": 1.625, "plan": plan}]
        ns["_oversize_guard"](plans, ["S02"], 0)      # 不抛 = 放行


if __name__ == "__main__":
    unittest.main(verbosity=2)
