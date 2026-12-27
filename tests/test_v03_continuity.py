# -*- coding: utf-8 -*-
"""v0.1 · 接缝连续性探针（continuity.py）回归。

★ 这个模块来自本轮 GitHub 调研：社区做 H3 连续镜头的两条路线
  （geiru 的 geiru_drop、Juh 的 masked hold）都指向同一个我们缺的东西 ——
  "接缝接得好不好"的**可测量**判据。现有的接缝诊断表只有像素差，
  分不清"刻意硬切"与"不受控跳跃"。

跑法（不需要 ComfyUI / 模型）::

    python tests/test_v03_continuity.py
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import continuity as C   # noqa: E402


def _decode_head_tail(path, head=None, tail=None):
    """解出头部或尾部若干帧（numpy HWC uint8）。"""
    import av
    frames = []
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if head and i >= head:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
    if tail and len(frames) > tail:
        frames = frames[-tail:]
    return np.asarray(frames, dtype=np.uint8)


def _scene(rng, n, x0=0.0, bright=0.5, still=False, texture=None):
    """有纹理 + 平移的合成镜头。"""
    if texture is None:
        texture = rng.rand(16, 16, 1).astype(np.float32) * 0.25
    out = []
    for i in range(n):
        frame = np.clip(bright + texture, 0, 1).repeat(3, axis=2)
        if not still:
            col = int((i + x0) % 16)
            frame[:, col] = bright + 0.35
        out.append(np.clip(frame + rng.normal(0, 0.002, frame.shape), 0, 1))
    return np.asarray(out, dtype=np.float32)


class ContinuityProbeTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(11)
        self.texture = self.rng.rand(16, 16, 1).astype(np.float32) * 0.25
        self.prev = _scene(self.rng, 8, texture=self.texture)

    def _scene(self, *args, **kwargs):
        kwargs.setdefault("texture", self.texture)
        return _scene(self.rng, *args, **kwargs)

    # ---------------------------------------------------------- 复现窗口定位
    def test_replay_window_is_located(self):
        """下一段开头逐帧复现上一段尾部时，复现长度必须被准确识别。"""
        cur = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        r = C.find_replay_window(self.prev, cur)
        self.assertEqual(r["length"], 4)
        self.assertTrue(r["aligned"])

    def test_no_replay_is_length_zero(self):
        """硬切段（没有复现）必须报 length=0 —— 早先的实现会报"整段复现"。"""
        other = self._scene(8, x0=3, bright=0.2)
        r = C.find_replay_window(self.prev, other)
        self.assertEqual(r["length"], 0)
        self.assertFalse(r["aligned"])

    def test_single_frame_similarity_is_not_a_replay(self):
        """单帧偶然相似**不能**算复现 —— 否则真接缝位置会整体错位一帧。

        ★ 合成画面必须给**不同镜头不同纹理**：同一个纹理铺满全片时，
          两个不相关镜头的 NCC 也会很高（纹理主导了结构差异），
          那是合成数据的失真，不是判据的问题。
        """
        other_tex = self.rng.rand(16, 16, 1).astype(np.float32) * 0.25
        mixed = np.concatenate(
            [self.prev[-1:], _scene(self.rng, 7, x0=9, texture=other_tex)], axis=0)
        r = C.find_replay_window(self.prev, mixed)
        self.assertEqual(r["length"], 0)

    def test_replay_survives_brightness_shift(self):
        """有损重编码会让复现帧的像素轻微变化，但仍应被认成复现。

        ★ 这就是不用"逐像素绝对差"而用 NCC 的原因：真实素材的复现帧
        经过 VAE 解码 + H.264 编码再解码，逐像素差可以到 0.02~0.05。
        """
        cur = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        noisy = np.clip(cur + self.rng.normal(0, 0.01, cur.shape), 0, 1)
        r = C.find_replay_window(self.prev, noisy)
        self.assertEqual(r["length"], 4)

    def test_exposure_jump_is_not_a_replay(self):
        """结构一样但整体变亮 —— 不是复现（曝光突变本身就是接缝事故）。"""
        cur = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        # 均值要真的挪过门槛（0.08）才算"曝光突变"——轻微调亮不算接缝事故
        bright = np.clip(cur * 0.5 + 0.45, 0, 1)
        r = C.find_replay_window(self.prev, bright)
        self.assertEqual(r["length"], 0)

    def test_flash_frame_does_not_veto_the_anchor(self):
        """★ 步骤 6（2026-12-04）：个别闪帧不该一票否决整窗锚定。

        真实素材上的实测形态（会话 PROJECT_NAME 段1→段2，39 帧锚定）：逐帧
        NCC 最差 0.9558（复现成立），亮度均值差中位数 0.0144，却有 2 帧闪到
        0.1068 —— 旧门 ``np.any(mean_diff > 0.08)`` 在 39 帧窗口上是 1/39
        否决，整窗被报 length=0，``tools/check_seam_continuity.py`` 于是对着
        一条好接缝喊"锚定没有生效，接缝必然硬跳 / 需要处理：段2"，退出码 1。
        曝光突变的定义是**整窗**变了，不是"某一帧闪了一下"（火光、闪电本来就是
        镜头内容，而 NCC 已经逐帧对上了）。
        """
        prev = self._scene(12)
        cur = np.concatenate([prev[-8:], self._scene(8, x0=8)], axis=0)
        cur = cur.copy()
        cur[3] = np.clip(cur[3] + 0.12, 0, 1)          # 一帧火光：超门但只占 1/8
        r = C.find_replay_window(prev, cur)
        self.assertEqual(r["length"], 8,
                         "个别闪帧把真锚定判成了没有复现（曝光门又变成一票否决了？）")
        # 反向门：整窗变曝仍然**不算**复现，这条不许被占比门顺手放宽掉
        washed = np.clip(cur * 0.5 + 0.45, 0, 1)
        self.assertEqual(C.find_replay_window(prev, washed)["length"], 0,
                         "整窗曝光突变仍被判成复现")


    def test_different_shots_are_not_a_replay(self):
        """两个不同镜头（不同纹理）不该被判成复现。"""
        other_tex = self.rng.rand(16, 16, 1).astype(np.float32) * 0.25
        other = _scene(self.rng, 8, x0=3, texture=other_tex)
        r = C.find_replay_window(self.prev, other)
        self.assertEqual(r["length"], 0)

    def test_slow_motion_replay_picks_true_ncc_peak_over_overshot_strict_k(self):
        """慢镜头下偏移 +1/+2 帧仍可能高于 tol（0.95），必须选真峰值 k=39。"""
        rng = np.random.RandomState(123)
        h, w = 48, 64
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base_tex = np.sin(xx / 10.0) * np.cos(yy / 10.0) * 0.35 + 0.5
        frames = []
        for i in range(120):
            # 缓慢平缓运动：相邻帧 NCC 极高，但 3 帧累计差显著
            shift = i * 0.14
            frame = np.sin((xx - shift) / 10.0) * np.cos((yy - shift * 0.6) / 10.0) * 0.35 + 0.5
            noise = rng.normal(0.0, 0.002, (h, w)).astype(np.float32)
            frames.append(np.clip(frame + noise, 0.0, 1.0)[..., None].repeat(3, axis=2))
        prev = np.stack(frames[:64], axis=0)
        # 复现 39 帧，然后新内容继续沿相同轨迹缓移（但在切点处稍快 2 帧）
        cur = np.concatenate([prev[-39:], np.stack(frames[64:89], axis=0)], axis=0)
        # 验证造出的样例确实触发旧 bug 条件：k=40/41 的 ncc_min 仍 >= REPLAY_NCC
        ncc_min, _ = C._window_ncc_stats(C._as_luma(prev), C._as_luma(cur))
        self.assertGreaterEqual(float(ncc_min[40 - 2]), C.REPLAY_NCC)
        self.assertGreater(float(ncc_min[39 - 2]), float(ncc_min[40 - 2]))
        r = C.find_replay_window(prev, cur)
        self.assertEqual(r["length"], 39)
        self.assertTrue(r["aligned"])
        self.assertFalse(r["tolerant"])
        v = C.continuity_verdict(prev, cur, expected_replay=39)
        self.assertEqual(v["replay_frames"], 39)
        self.assertEqual(v["verdict"], "ok")

    def test_real_encoded_frames_still_match(self):
        """★ 经 H.264 有损编码后，复现仍要认得出来。

        这是真实素材的硬约束：两段是**分别编码**的，GOP 结构与量化不同，
        同一画面的两份拷贝逐像素并不一致。实测真复现窗口的逐帧 NCC 是
        0.967（非复现帧 0.816），所以阈值定在 0.95 —— 定 0.985 会在真实
        素材上全线漏判。
        """
        import av
        import tempfile

        rng = np.random.RandomState(5)
        tex = rng.rand(64, 64, 1).astype(np.float32) * 0.25

        def scene(n, x0=0.0):
            out = []
            for i in range(n):
                f = np.clip(0.5 + tex, 0, 1).repeat(3, axis=2)
                f[:, int((i + x0) % 64)] = 0.85
                out.append((np.clip(f + rng.normal(0, 0.004, f.shape), 0, 1)
                            * 255).astype(np.uint8))
            return out

        def write(path, frames):
            with av.open(path, "w") as c:
                st = c.add_stream("libx264", rate=24)
                st.width, st.height, st.pix_fmt = 64, 64, "yuv420p"
                for a in frames:
                    for p in st.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
                        c.mux(p)
                for p in st.encode():
                    c.mux(p)

        tmp = tempfile.mkdtemp(prefix="h3_probe_")
        seg1 = scene(48)
        seg2 = seg1[-12:] + scene(36, x0=12)
        write(os.path.join(tmp, "seg_01.mp4"), seg1)
        write(os.path.join(tmp, "seg_02.mp4"), seg2)

        tail = _decode_head_tail(os.path.join(tmp, "seg_01.mp4"), tail=64)
        head = _decode_head_tail(os.path.join(tmp, "seg_02.mp4"), head=64)
        r = C.find_replay_window(tail, head)
        self.assertEqual(r["length"], 12,
                         "有损编码后复现窗口认不出来了（NCC 阈值过严？）")
        v = C.continuity_verdict(tail, head, expected_replay=12)
        self.assertEqual(v["verdict"], "ok")
        self.assertFalse(v["replay_static"])

    # ---------------------------------------------------------------- 判定
    def test_clean_seam_is_ok(self):
        cur = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        v = C.continuity_verdict(self.prev, cur)
        self.assertEqual(v["verdict"], "ok")
        self.assertEqual(v["replay_frames"], 4)
        self.assertFalse(v["jump_outlier"])

    def test_hard_cut_is_not_reported_as_accident(self):
        """★ 硬切是**刻意**的，不该被判成"不受控跳跃、要重渲"。

        （纯像素模式下靠"没有复现窗口"推断；传了 ``expected_replay=0``
        时由规划直接告知，见下面的交叉校验用例。）
        """
        other = self._scene(8, x0=3, bright=0.2)
        v = C.continuity_verdict(self.prev, other)
        self.assertEqual(v["verdict"], "hard_cut")
        self.assertTrue(v["jump_outlier"])
        self.assertFalse(v["motion_collapse"])

    def test_static_replay_is_reported_as_stutter(self):
        """★ 复现窗口本身是静止画面 → 读成卡顿（社区 geiru_drop 的场景）。"""
        still = self._scene(4, still=True)
        prev_still = np.concatenate([self._scene(4), still], axis=0)
        cur = np.concatenate([still, self._scene(6, x0=8)], axis=0)
        v = C.continuity_verdict(prev_still, cur)
        self.assertEqual(v["verdict"], "stutter")
        self.assertTrue(v["replay_static"])

    def test_stutter_survives_a_replay_that_fills_the_probe_window(self):
        """★ 2026-12-05（第 7 轮）：复现窗口占满探针窗口时，卡顿仍要判得出来。

        真实探针只看得到每侧末尾 64 帧（``probe_files(probe_frames=64)``），而规划
        的回放是 39 帧 —— 被测的复现窗口占了基准的 61%。旧写法拿**整段** prev 的
        运动中位数当分母，静止尾巴把中位数拖到和复现窗口同一个量级上，
        ``replay_motion <= 0.35 * segment_motion`` 因此在真实接缝上永远不成立
        —— stutter 这一支结构上打不出来。现在基准扣掉复现窗口本身，并与新内容
        的运动取大，这条才测得出"被重演的那截比它前后的动作安静多少倍"。
        """
        still = self._scene(24, still=True)
        prev = np.concatenate([self._scene(12), still], axis=0)
        cur = np.concatenate([still, self._scene(10, x0=12)], axis=0)
        v = C.continuity_verdict(prev, cur, expected_replay=24)
        self.assertEqual(v["replay_frames"], 24)
        self.assertTrue(v["replay_static"],
                        "复现窗口是静止画面却没判成卡顿 —— 基准又把自己算进去了？")
        self.assertEqual(v["verdict"], "stutter")
        # 反向：整段本来就该静止（前后都不动）时不许喊卡顿
        all_still = self._scene(24, still=True)
        v2 = C.continuity_verdict(all_still,
                                  np.concatenate([all_still[-8:],
                                                  self._scene(8, still=True)],
                                                 axis=0),
                                  expected_replay=8)
        self.assertEqual(v2["verdict"], "ok",
                         "一个本来就该静止的镜头被判成卡顿 —— 基准退回绝对阈值了？")

    def test_motion_collapse_is_detected_at_the_seam(self):
        """接缝处画面急停（段内在动、接缝处不动）→ 不受控跳跃。"""
        prev = self._scene(8)
        # 复现 4 帧后，新内容的第一帧就定格（不动），其余继续动
        frozen = np.repeat(self._scene(1, x0=4), 3, axis=0)
        cur = np.concatenate([prev[-4:], frozen, self._scene(3, x0=9)], axis=0)
        v = C.continuity_verdict(prev, cur)
        self.assertTrue(v["motion_collapse"])
        self.assertGreaterEqual(v["new_freeze"]["longest"], 2)

    # ------------------------------------------------- 规划 vs 像素的交叉校验
    def test_missing_anchor_is_flagged_when_plan_expects_replay(self):
        """★ 规划说有回放、画面里却找不到 —— 锚定没生效，接缝必然硬跳。

        这是最严重的一类：整条链"看起来渲完了"，但每一道接缝都在硬跳。
        """
        other = self._scene(8, x0=3, bright=0.2)
        v = C.continuity_verdict(self.prev, other, expected_replay=4)
        self.assertEqual(v["verdict"], "no_anchor")
        self.assertEqual(v["replay_frames"], 0)

    def test_plan_says_hard_cut_wins_over_pixels(self):
        """规划说这是硬切段 → 即使像素跳得再狠，也不当事故处理。"""
        other = self._scene(8, x0=3, bright=0.2)
        v = C.continuity_verdict(self.prev, other, expected_replay=0)
        self.assertEqual(v["verdict"], "hard_cut")

    def test_plan_and_pixels_agree_on_a_clean_seam(self):
        cur = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        v = C.continuity_verdict(self.prev, cur, expected_replay=4)
        self.assertEqual(v["verdict"], "ok")
        self.assertEqual(v["expected_replay"], 4)

    # ---------------------------------------------------------------- 评分
    def test_candidate_ranking_prefers_the_clean_seam(self):
        good = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        bad = self._scene(8, x0=3, bright=0.2)
        rows = C.rank_candidates(self.prev, [("good", good), ("bad", bad)])
        self.assertEqual(rows[0]["label"], "good")
        self.assertGreater(rows[0]["score"], rows[1]["score"])

    def test_ranking_is_stable_on_ties(self):
        """同分时保持传入顺序 —— 免得重渲顺序被悄悄改掉。"""
        a = self._scene(6, x0=2)
        b = self._scene(6, x0=2)
        rows = C.rank_candidates(self.prev, [("first", a), ("second", b)])
        self.assertEqual(rows[0]["label"], "first")
        self.assertEqual(rows[1]["label"], "second")

    def test_face_score_is_optional_but_respected(self):
        good = np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
        other = self._scene(8, x0=3, bright=0.2)
        rows = C.rank_candidates(self.prev, [("a", good), ("b", other)],
                                 face_scores=[1.0, 0.0])
        self.assertEqual(rows[0]["label"], "a")
        self.assertAlmostEqual(rows[0]["face_score"], 1.0)

    def test_empty_input_is_unknown_not_ok(self):
        """★ 2026-12-05（第 7 轮）：没有画面可比 = **没测过**，不能写成"通过"。

        以前这条返回 ``ok``，于是"探针取不到帧"的接缝在判决字段上与真健康的接缝
        一模一样，一条链可以带着几道没测过的接缝报"接缝全部正常"。与
        :func:`probe_files` 解码失败的 ``unknown`` 统一。
        """
        for value in (None, [], np.zeros((0, 4, 4, 3))):
            v = C.continuity_verdict(value, value)
            self.assertEqual(v["verdict"], "unknown")
        self.assertEqual(C.rank_candidates(self.prev, []), [])
        self.assertEqual(C.format_rank_table([]), "")

    def test_single_frame_inputs_do_not_crash(self):
        one = self._scene(1)
        v = C.continuity_verdict(one, one)
        self.assertIn(v["verdict"], ("ok", "hard_cut", "jump", "stutter"))

    def test_uint8_frames_are_normalized(self):
        """uint8 输入要按 0..255 归一化，否则亮度全在 1 以上，判定全废。"""
        prev8 = (self.prev * 255).astype(np.uint8)
        cur8 = (np.concatenate([self.prev[-4:], self._scene(6, x0=4)], axis=0)
                * 255).astype(np.uint8)
        v = C.continuity_verdict(prev8, cur8)
        self.assertEqual(v["replay_frames"], 4)
        self.assertEqual(v["verdict"], "ok")


class JoinIntegrationTests(unittest.TestCase):
    """接缝探针接进 ``video_io.join`` 之后的行为。"""

    def _make_pair(self, tmp, replay=12):
        import av
        rng = np.random.RandomState(5)
        tex = rng.rand(64, 64, 1).astype(np.float32) * 0.25

        def scene(n, x0=0.0):
            out = []
            for i in range(n):
                f = np.clip(0.5 + tex, 0, 1).repeat(3, axis=2)
                f[:, int((i + x0) % 64)] = 0.85
                out.append((np.clip(f + rng.normal(0, 0.004, f.shape), 0, 1)
                            * 255).astype(np.uint8))
            return out

        def write(path, frames):
            with av.open(path, "w") as c:
                st = c.add_stream("libx264", rate=24)
                st.width, st.height, st.pix_fmt = 64, 64, "yuv420p"
                for a in frames:
                    for p in st.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
                        c.mux(p)
                for p in st.encode():
                    c.mux(p)

        seg1 = scene(48)
        seg2 = seg1[-replay:] + scene(36, x0=replay)
        write(os.path.join(tmp, "seg_01.mp4"), seg1)
        write(os.path.join(tmp, "seg_02.mp4"), seg2)

    def test_join_report_carries_the_verdict(self):
        """拼接后报告里必须带着接缝判定 —— 报告是用户唯一看得到的地方。"""
        import tempfile
        from marquee_director import video_io

        tmp = tempfile.mkdtemp(prefix="h3_join_")
        self._make_pair(tmp, replay=12)
        report = {}
        video_io.join(
            [(os.path.join(tmp, "seg_01.mp4"), 0),
             (os.path.join(tmp, "seg_02.mp4"), 12)],
            os.path.join(tmp, "joined.mp4"), report=report)
        seams = report.get("seams") or []
        self.assertTrue(seams, "join 报告里没有接缝记录")
        self.assertEqual(seams[0].get("verdict"), "ok")
        self.assertEqual(seams[0].get("expected_replay"), 12)
        self.assertEqual(seams[0].get("replay_frames"), 12)

    def test_probe_failure_does_not_break_the_join(self):
        """★ 探针失败只记不报，绝不能连累出片。"""
        import tempfile
        from marquee_director import video_io

        tmp = tempfile.mkdtemp(prefix="h3_join_")
        self._make_pair(tmp, replay=12)
        report = {}
        real = video_io.probe_files if hasattr(video_io, "probe_files") else None
        # 直接把 continuity.probe_files 打成会抛异常的样子
        from marquee_director import continuity
        original = continuity.probe_files

        def boom(*a, **kw):
            raise RuntimeError("模拟探针崩溃")

        continuity.probe_files = boom
        try:
            out, _n = video_io.join(
                [(os.path.join(tmp, "seg_01.mp4"), 0),
                 (os.path.join(tmp, "seg_02.mp4"), 12)],
                os.path.join(tmp, "joined2.mp4"), report=report)
            self.assertTrue(os.path.exists(out), "探针崩溃不该影响成片产出")
        finally:
            continuity.probe_files = original
        self.assertIsNone(real)


class ReportBlockTests(unittest.TestCase):
    """接缝判定块进运行报告。"""

    def _block(self):
        import ast
        import importlib.util
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "marquee_director", "director.py")
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        node = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "_seam_probe_block")
        mod = ast.Module(body=[node], type_ignores=[])
        ns = {}
        exec(compile(ast.fix_missing_locations(mod), path, "exec"), ns)
        return ns["_seam_probe_block"]

    def test_no_data_produces_no_block(self):
        """没有实测数据就不出表 —— 空表比没表更让人困惑。"""
        block = self._block()
        self.assertEqual(block([], None), [])
        self.assertEqual(block(None, None), [])

    def test_ok_seam_is_listed_without_flagging(self):
        block = self._block()
        rows = [{"segment": 2, "verdict": "ok", "replay_frames": 39,
                 "expected_replay": 39, "reason": "未见离群"}]
        lines = block(rows)
        self.assertTrue(lines)
        text = "\n".join(lines)
        self.assertIn("ok", text)
        self.assertNotIn("需要处理", text)

    def test_jump_and_no_anchor_are_flagged(self):
        """这两类才是需要用户动手的。"""
        block = self._block()
        rows = [
            {"segment": 3, "verdict": "jump", "replay_frames": 39,
             "expected_replay": 39, "reason": "不受控跳跃"},
            {"segment": 5, "verdict": "no_anchor", "replay_frames": 0,
             "expected_replay": 39, "reason": "锚定没生效"},
        ]
        text = "\n".join(block(rows))
        self.assertIn("需要处理", text)
        self.assertIn("段3", text)
        self.assertIn("段5", text)

    def test_hard_cut_is_not_flagged(self):
        """★ 硬切是刻意的，不该让用户去重渲。"""
        block = self._block()
        rows = [{"segment": 2, "verdict": "hard_cut", "replay_frames": 0,
                 "expected_replay": 0, "reason": "刻意硬切"}]
        text = "\n".join(block(rows))
        self.assertNotIn("需要处理", text)


class DegradationTests(unittest.TestCase):
    """降级路径：探针必须永远不把出片带崩。"""

    def test_missing_file_degrades_to_unknown(self):
        v = C.probe_files("D:/definitely/not/here_a.mp4",
                          "D:/definitely/not/here_b.mp4",
                          expected_replay=39)
        self.assertEqual(v["verdict"], "unknown")
        self.assertEqual(v["expected_replay"], 39)
        self.assertIn("无法解码", v["reason"])

    def test_missing_av_degrades_to_unknown(self):
        """★ 没有 PyAV 时也不能抛 —— 探针是可选增强，不是出片依赖。"""
        import builtins
        import sys as _sys
        real_import = builtins.__import__
        saved = {m: _sys.modules[m] for m in list(_sys.modules) if m == "av"}

        def fake(name, *a, **kw):
            if name == "av":
                raise ImportError("simulated: no av")
            return real_import(name, *a, **kw)

        for m in saved:
            del _sys.modules[m]
        builtins.__import__ = fake
        try:
            v = C.probe_files("x.mp4", "y.mp4", expected_replay=0)
        finally:
            builtins.__import__ = real_import
            _sys.modules.update(saved)
        self.assertEqual(v["verdict"], "unknown")

    def test_probe_files_never_raises(self):
        """无论输入多离谱，probe_files 都不该抛异常。"""
        for a, b in ((None, None), ([], []),
                     (np.zeros((0, 4, 4, 3)), np.zeros((2, 4, 4, 3)))):
            v = C.probe_files(a, b)
            self.assertIn(v["verdict"], ("ok", "unknown", "hard_cut", "jump",
                                         "stutter", "no_anchor"))


class PerformanceGuardTests(unittest.TestCase):
    """★ 性能守卫：探针绝不能变成出片瓶颈。

    第一版的探针解 rgb24 全分辨率，一段 8 秒 960x544 要 **16.56 秒** ——
    8 段链跑 7 道接缝就是 2 分钟，比渲一段还贵。现在是 0.55 秒（30 倍）。

    慢的三个来源，各自有对应的修法：
      · RGB24 转换与全分辨率数组  → 灰度 + 2 倍降采样
      · 逐帧 NCC 的 O(n²) 循环     → 向量化的 ``_window_ncc``
      · 重复解码同一段            → 头尾各只解一次
    """

    def test_probe_is_fast_enough(self):
        import tempfile
        import time
        import av

        tmp = tempfile.mkdtemp(prefix="h3_perf_")
        w, h, n = 480, 272, 96
        frames = []
        for i in range(n):
            f = np.full((h, w, 3), 40, dtype=np.uint8)
            f[:, (i * 5) % w:(i * 5) % w + 20] = 120
            frames.append(f)
        path = os.path.join(tmp, "seg.mp4")
        with av.open(path, "w") as c:
            st = c.add_stream("libx264", rate=24)
            st.width, st.height, st.pix_fmt = w, h, "yuv420p"
            for a in frames:
                for p in st.encode(av.VideoFrame.from_ndarray(a, format="rgb24")):
                    c.mux(p)
            for p in st.encode():
                c.mux(p)

        start = time.time()
        C.probe_files(path, path, expected_replay=39)
        elapsed = time.time() - start
        # 4 秒素材的探针必须远快于 1 秒；给足余量以免慢机器偶发超时
        self.assertLess(elapsed, 1.0,
                        "探针耗时 %.2fs —— 慢了，别让体检变成出片瓶颈" % elapsed)

    def test_window_ncc_matches_the_scalar_version(self):
        """★ 向量化必须与逐帧版**逐项一致** —— 优化不能改变判据。"""
        rng = np.random.RandomState(3)
        a = rng.rand(24, 16, 16).astype(np.float32)
        b = rng.rand(24, 16, 16).astype(np.float32)
        b[:6] = a[-6:]                      # 前 6 帧是 a 尾部的复现
        vec = C._window_ncc(a, b)
        for k in range(2, 13):
            scalar = min(C._frame_ncc(a[-k + i], b[i]) for i in range(k))
            self.assertAlmostEqual(float(vec[k - 2]), scalar, places=4,
                                   msg="窗口 k=%d 的向量化结果与逐帧版不一致" % k)


if __name__ == "__main__":
    unittest.main(verbosity=2)
