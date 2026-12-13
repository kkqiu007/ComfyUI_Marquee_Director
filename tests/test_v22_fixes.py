# -*- coding: utf-8 -*-
"""v22 回归：2026-12-01 那轮排查修掉的四个真故障。

每个用例对应一条「会静默产出错东西」的路径 —— 不报错、不告警、成片不对：

1. **修复重渲没换种子**：``H3RepairSegmentNode`` 收下 ``seed_override`` 却从没用过，
   于是「单段修复」逐比特复现它本来要修的瑕疵（日志里却写着换过了）。
2. **参考图编号错位**：槽位中间空缺 / 引用乱序时，``<Picture N>`` 整体前移，
   别人的脸被绑到角色上。
3. **追加模式少算回放**：本批第 1 段被判成"首段"、回放归零，而它其实被钉在
   上一段的尾帧上 → 成片比报告少 1.6 秒。
4. **接缝诊断不出报告**：拼接一直在算每道接缝的差异，判定却留在日志里。

跑法（与其它离线用例一致，不需要 ComfyUI）：
    python tests/test_v22_fixes.py
"""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
TESTS = Path(__file__).resolve().parent


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# 复用 v21 的离线桩（_load_defs / _node_namespace / _Session / _record / _settings）。
# 那两个文件都只在本文件 __main__ 里跑用例，import 进来不会执行任何测试。
FLOW = _load_module("marquee_flow_v21", TESTS / "test_director_flow_v21.py")


def _ref_images():
    # 按包导入（不是 spec_from_file_location）：ref_images 现在从 core.grid 取
    # CANVAS_STRIDE，单独加载没有父包、相对导入会炸。包 __init__ 已改惰性，
    # 这条 import 不会把 nodes / torch / comfy 拉进来，"不需要 ComfyUI"仍然成立。
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import importlib

    return importlib.import_module("marquee_director.ref_images")


class _Img:
    """槽位里的"图"：只要能区分是哪一张就够了。"""

    def __init__(self, slot):
        self.slot = slot

    def __repr__(self):
        return "img%d" % self.slot


class RepairReseedTests(unittest.TestCase):
    """① 修复必须真的换种子，否则等于把瑕疵重放一遍。"""

    def _repair(self, seed_override):
        root_holder = tempfile.TemporaryDirectory()
        self.addCleanup(root_holder.cleanup)
        sess = FLOW._Session(root_holder.name,
                             [FLOW._record(0, 39), FLOW._record(1, 39)])
        ns = FLOW._node_namespace(sess)
        # 段 1 的尾巴供段 2 的开头锚定；段 2 的尾巴供 chain 的 _session_anchor
        # 回读（否则会掉进 load_clip 的兜底分支，而那个分支在桩里是刻意炸的）。
        for index in (0, 1):
            Path(sess.tail_path(index)).write_bytes(b"old")
        ns["H3RepairSegmentNode"].execute(
            FLOW._settings(), "sess", 2, "prompt", 8.0, 0.0, seed_override, False)
        return ns

    def test_seed_override_reaches_the_sampler(self):
        ns = self._repair(123456789)
        sampled = ns["render_segment"].call_args.args[1]
        self.assertEqual(
            sampled["resolved_seed"], 123456789,
            "seed_override 没进采样 —— 修复会逐比特复现同一个瑕疵")

    def test_no_override_keeps_the_chain_seed(self):
        ns = self._repair(0)
        sampled = ns["render_segment"].call_args.args[1]
        self.assertEqual(sampled["resolved_seed"], 42 + 2 * 9973)

    def test_reseeded_marker_still_written(self):
        root_holder = tempfile.TemporaryDirectory()
        self.addCleanup(root_holder.cleanup)
        records = [FLOW._record(0, 39), FLOW._record(1, 39)]
        sess = FLOW._Session(root_holder.name, records)
        ns = FLOW._node_namespace(sess)
        for index in (0, 1):
            Path(sess.tail_path(index)).write_bytes(b"old")
        ns["H3RepairSegmentNode"].execute(
            FLOW._settings(), "sess", 2, "prompt", 8.0, 0.0, 777, False)
        self.assertTrue(records[1].get("reseeded"))
        self.assertEqual(records[1]["seed"], 777)


class ReferenceSlotTests(unittest.TestCase):
    """② 槽号 == <Picture N>，任何压紧都会把脸绑错人。"""

    def setUp(self):
        self.R = _ref_images()

    def test_middle_hole_trims_instead_of_shifting(self):
        slots = {1: _Img(1), 3: _Img(3)}
        warnings = []
        picks = self.R.resolve_shot_refs(
            {"id": "S02", "ref_images": [1, 2, 3]}, slots, warnings=warnings)
        self.assertEqual([p.slot for p in picks], [1],
                         "槽 3 的图不能被当成 <Picture 2>")
        self.assertTrue(any("编号会错位" in w for w in warnings))

    def test_unsorted_reference_order_is_sorted_by_slot(self):
        slots = {1: _Img(1), 2: _Img(2), 3: _Img(3)}
        picks = self.R.resolve_shot_refs(
            {"id": "S03", "ref_images": [3, 1]}, slots, warnings=[])
        self.assertEqual([p.slot for p in picks], [1, 3])

    def test_trailing_hole_keeps_everything_connected(self):
        slots = {1: _Img(1), 2: _Img(2)}
        warnings = []
        picks = self.R.resolve_shot_refs(
            {"id": "S04", "ref_images": [1, 2, 3]}, slots, warnings=warnings)
        self.assertEqual([p.slot for p in picks], [1, 2])
        self.assertFalse(any("错位" in w for w in warnings))

    def test_strict_mode_can_refuse(self):
        os.environ["MARQUEE_REF_STRICT"] = "1"
        self.addCleanup(os.environ.pop, "MARQUEE_REF_STRICT", None)
        with self.assertRaises(ValueError):
            self.R.resolve_shot_refs(
                {"id": "S05", "ref_images": [1, 2, 3]},
                {1: _Img(1), 3: _Img(3)}, warnings=[])

    def test_contiguous_slots_are_byte_identical_to_before(self):
        """连续接满时取图结果与旧实现一致 —— 既有会话缓存不能因此失效。"""
        slots = {1: _Img(1), 2: _Img(2), 3: _Img(3)}
        self.assertEqual(
            [p.slot for p in self.R.resolve_shot_refs(
                {"ref_images": [1, 2, 3]}, slots)],
            [1, 2, 3])


class AppendPlanningTests(unittest.TestCase):
    """③ 追加模式下本批第 1 段也有上一段，回放必须计入生成预算。"""

    def _plans(self, start_index):
        # 真实的分镜算术（storyboard.shot_windows / shot_plan）由 v21 的
        # _planning_namespace 提供 —— 这里要验的是「段号口径」，不是算术本身。
        planning = FLOW._planning_namespace()
        ns = {
            "segment_text": lambda asset, shot: (shot["shot"], shot["duration"]),
            "wardrobe_mod": type("W", (), {"process_prompt": staticmethod(
                lambda prompt: (prompt, []))}),
            "storyboard_mod": type("S", (), {
                "shot_windows": staticmethod(planning["shot_windows"]),
                "shot_plan": staticmethod(planning["shot_plan"]),
                # ★ 2026-12-12：拆刀（split_shot）退役，``_plan_script_shots`` 末尾
                # 改成问闸（_oversize_guard）。闸读这两个数决定"缺不到一帧算网格
                # 零头"，桩里少挂一个就是 AttributeError。
                "CONTENT_SHORT_TOLERANCE": planning["CONTENT_SHORT_TOLERANCE"],
                "MAX_GEN_SECONDS": planning["MAX_GEN_SECONDS"]}),
            "log": lambda *a, **k: None,
        }
        FLOW._load_defs(SOURCE / "director.py",
                        {"_shot_windows", "_shot_plan", "_plan_script_shots",
                         "_oversize_guard", "_shot_labels"}, ns)
        shots = [{"shot": "a", "duration": 8.0},
                 {"shot": "b", "duration": 8.0}]
        return ns["_plan_script_shots"]({}, shots, 1.625, True, start_index)

    def test_fresh_session_first_shot_has_no_replay(self):
        plans = self._plans(0)
        self.assertEqual(plans[0]["plan"]["replay_frames"], 0)
        self.assertAlmostEqual(plans[0]["plan"]["gen_seconds"], 8.0)

    def test_appended_batch_first_shot_budgets_the_replay(self):
        plans = self._plans(4)
        self.assertEqual(plans[0]["plan"]["replay_frames"], 39,
                         "追加模式的第 1 段被钉在上一段尾帧上，回放不能归零")
        self.assertGreater(plans[0]["plan"]["gen_seconds"], 8.0)

    def test_last_shot_of_the_batch_still_leaves_no_tail(self):
        plans = self._plans(4)
        self.assertEqual(plans[-1]["plan"]["tail_frames"], 0)


class SeamReportTests(unittest.TestCase):
    """④ 接缝差异要进报告，且只在真的异常时才报红。"""

    def _block(self):
        ns = {"SEAM_FLAG_RATIO": 3.0, "SEAM_FLAG_DIFF": 0.02}
        FLOW._load_defs(SOURCE / "director.py", {"_seam_verdict", "_seam_block"}, ns)
        return ns["_seam_block"]

    def test_outlier_seam_is_flagged(self):
        block = self._block()
        lines = block([{"segment": 3, "skip_frames": 39,
                        "seam_diff": 0.12, "inner_median": 0.004}])
        text = "\n".join(lines)
        self.assertIn("跳帧", text)
        self.assertIn("第 3 段", text)

    def test_quiet_seam_is_not_flagged(self):
        block = self._block()
        lines = block([{"segment": 2, "skip_frames": 39,
                        "seam_diff": 0.006, "inner_median": 0.004}])
        text = "\n".join(lines)
        self.assertNotIn("跳帧", text)

    def test_no_measurement_no_table(self):
        self.assertEqual(self._block()([]), [])
        self.assertEqual(self._block()([{"segment": 1}]), [])


class JoinDiagnosticsTests(unittest.TestCase):
    """⑤ 拼接要把接缝实测带回来，并且拒绝混分辨率（而不是在编码器里崩）。"""

    @classmethod
    def setUpClass(cls):
        for candidate in (str(ROOT.parent), str(ROOT)):
            if candidate not in sys.path:
                sys.path.insert(0, candidate)
        try:
            from ComfyUI_Marquee_Director.marquee_director import video_io as VI
        except ModuleNotFoundError:                     # 目录名不是包名时
            cls.VI = None
            return
        cls.VI = VI

    def setUp(self):
        if self.VI is None:
            self.skipTest("video_io 需要 ComfyUI 运行时")
        import torch
        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _clip(self, name, frames, size):
        height, width = size
        images = self.torch.rand(frames, height, width, 3)
        path = os.path.join(self.tmp.name, name)
        self.VI.save_clip(path, images, None, fps=8, master_audio=False)
        return path

    def test_join_reports_one_seam_per_cut(self):
        a = self._clip("a.mp4", 4, (32, 48))
        b = self._clip("b.mp4", 4, (32, 48))
        report = {}
        out, count = self.VI.join([(a, 0), (b, 0)],
                                  os.path.join(self.tmp.name, "film.mp4"),
                                  fps=8, report=report)
        self.assertTrue(os.path.exists(out))
        self.assertEqual(count, 8)
        self.assertEqual(report["frames"], 8)
        self.assertEqual(len(report["seams"]), 1)
        self.assertEqual(report["seams"][0]["segment"], 2)

    def test_mixed_resolution_is_refused_with_a_readable_message(self):
        a = self._clip("a.mp4", 4, (32, 48))
        b = self._clip("b.mp4", 4, (32, 64))
        with self.assertRaises(ValueError) as ctx:
            self.VI.join([(a, 0), (b, 0)],
                         os.path.join(self.tmp.name, "film.mp4"), fps=8)
        self.assertIn("分辨率不一致", str(ctx.exception))


class FaceCropTests(unittest.TestCase):
    """⑥ 修脸质检必须真的裁到人脸 —— 否则判据量的是"整段画面糊不糊"。"""

    def setUp(self):
        self.np = __import__("numpy")
        # face_qc 顶部 import numpy as np，_load_defs 只装函数体，所以要自己注入。
        ns = {"np": self.np}
        FLOW._load_defs(SOURCE / "face_qc.py", {"_crop_face_box"}, ns)
        self.crop = ns["_crop_face_box"]

    def test_single_frame_is_cropped_around_the_box(self):
        frame = self.np.zeros((100, 200, 3), dtype=self.np.uint8)
        # (x, y, w, h) —— face_refine 存的就是这个口径，不是 xyxy。
        out = self.crop(frame, (50, 40, 20, 20))
        self.assertEqual(out.shape, (38, 38, 3))

    def test_batch_keeps_the_batch_axis_and_the_face_region(self):
        batch = self.np.zeros((4, 100, 200, 3), dtype=self.np.uint8)
        out = self.crop(batch, (50, 40, 20, 20))
        self.assertEqual(out.shape, (4, 38, 38, 3))

    def test_tiny_box_falls_back_to_the_whole_frame(self):
        frame = self.np.zeros((100, 200, 3), dtype=self.np.uint8)
        self.assertEqual(self.crop(frame, (10, 10, 2, 2)).shape, (100, 200, 3))

    def test_crop_actually_selects_the_face_not_the_background(self):
        frame = self.np.zeros((100, 200, 3), dtype=self.np.uint8)
        frame[40:60, 50:70] = 255           # 脸所在区域
        out = self.crop(frame, (50, 40, 20, 20))
        # 整幅均值 5.1（255×400 / 20000），裁到脸附近后应高出近一个数量级。
        self.assertGreater(float(out.mean()), 10.0 * float(frame.mean()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
