# -*- coding: utf-8 -*-
"""① 节点不许改动作者的分镜 —— 一镜一段、段界照抄时间码、超限只叫停（2026-12-12）。

用户口径（2026-12-12，覆盖 12-11 第 12 轮）：**节点不能改变原分段分镜，不能擅自切分**。
12-11 那次把"段长超过单次生成上限"从截断改成自动拆段，实测脚本头部写着
``Segments / 段数 : 5`` 却渲出 7 段，段界也从作者写死的地方被挪开 —— 而段数和段界
正是分镜本身。同日还留着 ±3 秒的边界滑动与短段并段，两处都让"节点看到的分镜"不等于
"作者写的分镜"。现在三条全部退役：``storyboard.split_shot`` /
``prompt_pack.split_shot_prompt`` / 边界吸附 / 短段并段，超限只剩 ``ValueError``。

和既有测试的分工：``test_time_translate`` G 段、``test_v44_prompt_boundaries``、
``check_no_reseg`` 验的是**解析层**（parse_pack 出来几段）；本文件验的是**规划层** ——
真 ``_plan_script_shots`` 拿到一串装不下的镜头时，除了停下什么都不做。

桩件复用 v21 的 AST 抽取手（``_load_defs`` / ``_planning_namespace``），所以
``test_v53_harness_closure`` 的 test_7 把本文件算作第二个复用点。

跑法::

    python tests/test_v61_no_autosplit.py        # 全绿退出码 0
"""
import io
import os
import sys
import unittest

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _cand in (HERE, ROOT):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

import test_director_flow_v21 as FLOW                       # noqa: E402
from marquee_director import prompt_pack as PP              # noqa: E402
from marquee_director import storyboard as SB               # noqa: E402

SOURCE = FLOW.SOURCE
HW = PP.grid_seconds(PP.HANDOFF_SECONDS)                     # 1.625 = 39 帧


def _planning_ns():
    """真 ``_plan_script_shots`` + 真闸 + 真分镜算术，唯一的假件是不该碰画面的东西。"""
    planning = FLOW._planning_namespace()
    ns = {
        # 台词/画面文本的装配与"切几刀"无关，桩掉它才测得到段数本身。
        "segment_text": lambda asset, shot: (shot.get("shot", "x"),
                                             float(shot["duration"])),
        "wardrobe_mod": type("W", (), {"process_prompt": staticmethod(
            lambda prompt: (prompt, []))}),
        "storyboard_mod": type("S", (), {
            "shot_windows": staticmethod(planning["shot_windows"]),
            "shot_plan": staticmethod(planning["shot_plan"]),
            "CONTENT_SHORT_TOLERANCE": planning["CONTENT_SHORT_TOLERANCE"],
            "MAX_GEN_SECONDS": planning["MAX_GEN_SECONDS"]}),
        "log": lambda *a, **k: None,
    }
    FLOW._load_defs(SOURCE / "director.py",
                    {"_plan_script_shots", "_oversize_guard", "_shot_labels"}, ns)
    return ns


def _script(n, seconds):
    asset = {"title": "t", "segments": n, "language": "zh"}
    return asset, [{"shot": "第%d镜" % (i + 1), "duration": seconds}
                   for i in range(n)]


class RulerTests(unittest.TestCase):
    """P1–P2：``shot_plan`` 只剩尺子的职责 —— 量出来，不动手。"""

    def test_p1_shot_plan_reports_without_cutting(self):
        plan = SB.shot_plan(20.0, HW, HW, True)
        self.assertTrue(plan["gen_capped"])
        self.assertGreater(plan["content_short_seconds"], 1.0)
        for key in ("split", "splits", "children", "sub_shots", "parts"):
            self.assertNotIn(key, plan, "shot_plan 又长出拆段相关的字段：%r" % sorted(plan))
        # 尺子只量一镜：作者要的新增 = 装得下的 + 装不下的，账既不缺也不多。
        self.assertLess(plan["new_seconds"], 20.0)
        self.assertAlmostEqual(plan["new_seconds"] + plan["content_short_seconds"],
                               20.0, places=6)

    def test_p2_no_split_helpers_left(self):
        """退役的刀必须真的不在包里 —— 留着就是给后人一把能用的刀。"""
        retired = ("split_shot", "_split_piece_boundaries", "_snap_piece_boundaries",
                   "split_shot_prompt", "_split_oversized_segments",
                   "_coalesce_short_segments", "_snap_cuts_off_dialogue")
        for mod in (SB, PP):
            for name in retired:
                self.assertFalse(hasattr(mod, name),
                                 "%s 里还有 %s —— 节点又能自己切分镜了" % (mod.__name__, name))
        self.assertFalse(hasattr(PP, "BOUND_SLACK_SECONDS"),
                         "±3 秒的边界滑动常量又回来了，段界就不再照抄脚本时间码")


class PlanningTests(unittest.TestCase):
    """P3–P5：规划层在任何上限下都保持段数与段界。"""

    def setUp(self):
        os.environ.pop("MARQUEE_MAX_GEN_SECONDS", None)
        self.ns = _planning_ns()

    def tearDown(self):
        os.environ.pop("MARQUEE_MAX_GEN_SECONDS", None)

    def _plans(self, n, seconds):
        asset, shots = _script(n, seconds)
        return self.ns["_plan_script_shots"](asset, shots, HW, True)

    def test_p3_default_cap_keeps_every_shot(self):
        plans = self._plans(3, 8.0)
        self.assertEqual(len(plans), 3)
        self.assertEqual([p["timeline_index"] for p in plans], [1, 2, 3])
        self.assertEqual([p["seconds"] for p in plans], [8.0, 8.0, 8.0])
        # 标签与镜号一一对应：3 镜就是 3 个标签，没有"第 1 镜的上半/下半"。
        self.assertEqual(self.ns["_shot_labels"](plans),
                         ["第 1 镜", "第 2 镜", "第 3 镜"])

    def test_p4_lowered_cap_aborts_instead_of_splitting(self):
        """★ 案底：``MARQUEE_MAX_GEN_SECONDS=12`` 曾把 14.375 秒的镜拆成两段。

        现在压低上限只改变"叫停"的位置，绝不改变段数 —— 而段数正是作者的分镜。
        """
        os.environ["MARQUEE_MAX_GEN_SECONDS"] = "12"
        self.assertEqual(SB.gen_limit(), 12.0)
        with self.assertRaises(ValueError) as ctx:
            self._plans(2, 13.0)
        msg = str(ctx.exception)
        self.assertIn("MARQUEE_MAX_GEN_SECONDS", msg, msg)
        self.assertIn("不会替你拆段", msg, msg)
        # 出路要说全：改剧本 / 改环境，缺一条用户就只能对着报错猜。
        self.assertIn("两条出路", msg, msg)

    def test_p5_boundary_slack_and_coalescing_stay_off(self):
        """2 秒的短段以前会被并进邻段（±3 秒的边界滑动同理）——现在它单独成段。"""
        asset = {"title": "t", "segments": 3, "language": "zh"}
        shots = [{"shot": "a", "duration": 2.0},
                 {"shot": "b", "duration": 8.0},
                 {"shot": "c", "duration": 2.0}]
        plans = self.ns["_plan_script_shots"](asset, shots, HW, True)
        self.assertEqual([p["seconds"] for p in plans], [2.0, 8.0, 2.0])
        self.assertEqual(len(plans), 3)
        # 短于 MIN_NEW_SECONDS 只是建议带，不是动手的理由；段上也不许挂结构记录。
        for p in plans:
            for key in p:
                self.assertNotIn("split", key.lower(), "规划层又长出一个拆段字段：%r" % sorted(p))
                self.assertNotIn("coalesc", key.lower(),
                                 "规划层又长出一个并段字段：%r" % sorted(p))


class ParseRouteTests(unittest.TestCase):
    """P6：整段式脚本路线 —— 一个 ``[Shot N]`` 就是一段，段界逐位等于脚本时间码。"""

    SCRIPT = """[Shot 1] At 00:00.000
甲在案前翻账册，烛火照着他半张脸。

[Shot 2] At 00:03.500
乙推门进来，斗篷带起一阵风，烛火晃了一下。

[Shot 3] At 00:07.000
两人隔案对坐，甲把账册推到案边，手指压住某一页。

[Shot 4] At 00:11.000
乙低头看账，瞳孔收缩，随即抬头。
"""

    def test_p6_one_shot_one_segment_with_authored_bounds(self):
        """段长逐位等于作者写的时间码差，只有渲染层把它抬到 17k+5 网格上。"""
        segs, meta, _issues = PP.parse_pack(
            self.SCRIPT, language="zh", default_duration=11.0, auto_fix=True)
        self.assertEqual(meta.get("layout"), PP.SHOT_SCRIPT_LAYOUT)
        self.assertEqual(len(segs), 4, "作者写了 4 镜，解析出 %d 段" % len(segs))
        self.assertEqual([s["id"] for s in segs], ["S01", "S02", "S03", "S04"])
        # 0/3.5/7.0/11.0 → 新增分别是 3.5 / 3.5 / 4.0 / 11.0（末镜走到默认片尾）。
        self.assertEqual([s["new_seconds_nominal"] for s in segs],
                         [3.5, 3.5, 4.0, 11.0],
                         "段界被挪过：%r" % ([s["new_seconds_nominal"] for s in segs],))
        for s in segs:
            for fix in (s.get("fixes") or []):
                text = " ".join(str(fix).split())
                self.assertNotIn("拆", text, "fixes 里出现结构改写：%s" % text)
                self.assertNotIn("并入", text, "fixes 里出现并段：%s" % text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
