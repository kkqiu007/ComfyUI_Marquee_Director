# -*- coding: utf-8 -*-
"""v54 回归：**成本模型**（2026-12-11，回答"分镜渲染时间持续增加"到底能不能算出来）。

用户要的是"提高渲染速度"，但要先说清**慢在哪**。三天的 ``comfyui_perf.log`` 给出了
一张干净的表（相邻 ``BlockSparseAttention`` 行的时间戳差 + ``本段实测`` 行）：

    总 seq_len  帧数   视频 token   段平均 s/步      复现次数
    44 709      192    30 096       39               3 趟（10:13 / 10:56 / 11:52）
    54 551      294    46 398       48.5             4 趟（09:53 / 10:36 / 11:31 / 12:10）
    68 285      345    54 549       468 / 477 / 687  12-11 12:09 起（当日 09 点单步 1578）

**同一 token 档在三天里步时完全一致**（54 551 那档四趟都是 63-66 秒），而 1.25 倍的
token 换来 7-10 倍的步时 —— 所以"越往后越慢"不是内存泄漏、不是我的 v50/v51 改动，
是**段长跨过了二次方注意力的显存墙**（68 285² × fp16 ≈ 9.3 GB，单头，卡只有 8.5 GB），
而剧本的分镜越到后面越长。

本模块只把这张表变成代码里的一等事实，并保证三件事：

1. **口径唯一**：锚点是"段平均 s/步 =（本段实测 − 段固定开销）/ 步数"，固定开销另算。
   同一件事两份账是本包栽过四次的坑（v27 / v35 / v47 / v51）。
2. **模型要对得上日志**：:func:`test_4` 拿预测值去贴 12-11 实测的 17.3 / 20.5 分钟，
   贴不上就是锚点写错了 —— 成本模型一旦不能复现历史，它就只是许愿。
3. **下界必须说成下界**：换页档只有 dense 窗口的实测（段从没跑完过），所以出声必须带
   "至少"。把下界写成点估计，是这类模型最常见的撒谎方式。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v54_cost_model.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import costmodel as C   # noqa: E402  纯 stdlib

#: 日志里 (帧数, 总 seq_len, latent 形状) 的三组真值。latent 是 (B, C, T, H, W)，
#: 本画幅每 latent 帧 19×33 = 627 token（38//2 × 66//2）。
MEASURED = (
    (192, 44709, (1, 16, 48, 38, 66), 30096),
    (294, 54551, (1, 16, 74, 38, 66), 46398),
    (345, 68285, (1, 16, 87, 38, 66), 54549),
)

#: 日志里 ``本段实测`` 的分钟数（12-11 11:51:24 / 12:08:46 两行）。
WALL_MINUTES = {192: 17.3, 294: 20.5}


class CostModelTests(unittest.TestCase):
    def test_1_video_tokens_reproduce_the_log(self):
        """从 latent 形状量出来的视频 token 必须 ≤ 日志总数，差额就是条件开销。"""
        for frames, total, shape, video in MEASURED:
            got = C.video_tokens(shape)
            self.assertEqual(got, video, "%d 帧：期望 %d，实得 %d" % (frames, video, got))
            self.assertLess(got, total, "视频 token 不该超过总 seq_len：%d vs %d" % (got, total))
            overhead = total - got
            self.assertGreater(overhead, 3000,
                               "%d 帧的条件开销只有 %d，小到不像话" % (frames, overhead))
            self.assertLess(overhead, 15000,
                            "%d 帧的条件开销 %d —— 大到说明形状认错了" % (frames, overhead))

    def test_2_video_tokens_is_the_conservative_half(self):
        """条件开销是实测 8.2k~14.6k 的浮动量，所以拿**视频 token**判档是下界而非点估计。

        三档 (总 − 视频) = 14 613 / 8 153 / 13 736（192 / 294 / 345 帧）—— 差 1.8 倍，
        正是"为什么不能拿帧数直接算 seq_len"的证据：帧数几乎线性，条件项却随参考图
        数量、文本长度、音频 tick 跳。所以这里只要求它是**浮动的、且被门槛的余量罩住**。
        """
        overheads = [total - C.video_tokens(shape) for _f, total, shape, _v in MEASURED]
        self.assertGreater(max(overheads), 1.5 * min(overheads),
                           "三档条件开销应当是浮动的（实测 %r）" % (overheads,))
        self.assertGreater(min(overheads), 3000, "条件开销小到不像话：%r" % (overheads,))
        # 门槛留了余量：线性上限 47k 加上实测最大开销也只有 61.6k，而 65 690 那档
        # （12-09）已经开始弯 —— 也就是说按视频 token 判"线性"时，真实 seq_len 仍
        # 落在没炸过的区间里，这个判据不会因为条件膨胀而误放行。
        self.assertLess(C.LINEAR_VIDEO_TOKENS + max(overheads), 66000)

    def test_3_regime_bands_are_closed(self):
        self.assertEqual(C.regime(0), "unknown")
        self.assertEqual(C.regime(None), "unknown")
        self.assertEqual(C.regime(C.LINEAR_VIDEO_TOKENS), "linear")
        self.assertEqual(C.regime(C.LINEAR_VIDEO_TOKENS + 1), "knee")
        self.assertEqual(C.regime(C.PAGED_VIDEO_TOKENS - 1), "knee")
        self.assertEqual(C.regime(C.PAGED_VIDEO_TOKENS), "paged")
        self.assertEqual(C.regime(MEASURED[2][3]), "paged",
                         "345 帧那一档必须被判成 paged —— 它就是炸掉的那一段")
        self.assertEqual(C.regime(MEASURED[1][3]), "linear",
                         "294 帧那一档实测四趟复现，判成非线性就是门槛写严了")

    def test_4_model_reproduces_measured_wall_clock(self):
        """★ 这条是整张表的质检：预测 + 固定开销应当贴得上 12-11 的 ``本段实测``。"""
        tail = C.fixed_tail_minutes()
        for frames, _total, shape, video in MEASURED:
            if frames not in WALL_MINUTES:
                continue
            pred = C.predict_minutes(video, 20) + tail
            want = WALL_MINUTES[frames]
            self.assertLess(abs(pred - want) / want, 0.10,
                            "%d 帧：预测 %.1f 分钟 vs 实测 %.1f 分钟（差 %.0f%%）"
                            % (frames, pred, want, abs(pred - want) / want * 100))

    def test_5_tail_is_three_measured_log_deltas(self):
        """固定开销 = 文本编码器 47s + 三路 tile 解码 3×46s + 落盘 70s，全都取自时间戳。"""
        want = (47.0 + 3 * 46.0 + 70.0) / 60.0
        self.assertAlmostEqual(C.fixed_tail_minutes(), want, places=3)
        self.assertAlmostEqual(C.fixed_tail_minutes(passes=1), (47.0 + 46.0 + 70.0) / 60.0,
                               places=3)
        self.assertGreater(C.fixed_tail_minutes(), 4.0, "单价低于 4 分钟说明数抄错了")

    def test_6_step_seconds_is_monotone_and_unocalibred(self):
        vals = [C.per_step_seconds(n) for n in (10_000, 30_096, 46_398, 50_000, 54_549, 90_000)]
        self.assertEqual(vals, sorted(vals), "token 越多步时不该更便宜：%r" % (vals,))
        self.assertAlmostEqual(C.per_step_seconds(30_096), 39.0, places=6)
        self.assertAlmostEqual(C.per_step_seconds(46_398), 48.5, places=6)
        # 换页档是**下界**：只有 dense 窗口实测，绝不能高于观测到的最小值
        self.assertLessEqual(C.per_step_seconds(54_549), 468.0)

    def test_7_paged_advice_says_at_least(self):
        line = C.advice(54_549, 20)
        self.assertIn("陡增门槛", line)
        self.assertIn("至少", line, "下界写成点估计就是在骗人：%s" % line)
        self.assertIn("MARQUEE_MAX_GEN_SECONDS", line, "建议必须指向那个真正生效的闸门")
        # 拆段的账要真的更便宜，否则这条建议没有意义
        self.assertIn("拆成 2 段", line)
        self.assertEqual(C.advice(0, 20), "", "token 未知时不许编出一句话")
        self.assertIn("步数未知", C.advice(46_398, 0))
        self.assertIn("线性档", C.advice(30_096, 20))

    def test_7b_paged_advice_carries_the_measured_tail(self):
        """12-11 实测：换页档连**解码尾**都换页（345 帧第一路 >25 分钟没解完，
        线性档三段只要 2.3--3.8 分钟）。只报去噪账会把整段总账说得轻一个量级，
        而 :func:`fixed_tail_minutes` 的 4.25 分钟是线性档单价 —— 挪到换页档就得改名。
        """
        line = C.advice(54_549, 20)
        self.assertIn("解码尾", line, "换页分支必须提尾：实得 %s" % line)
        self.assertIn(">25 分钟", line, "尾要用实测数，不许写成估计：%s" % line)
        self.assertIn("2.3--3.8", line, "对照数也要在，否则读者不知道放大了多少：%s" % line)
        # 线性档那句仍然按实测单价报固定项（这条改动不许把它一起改掉）
        self.assertIn("固定项", C.advice(30_096, 20))
        self.assertIn("分钟固定开销", line)
        self.assertIn("线性档的实测单价", line,
                      "4.2 分钟这个数必须自带口径标签：%s" % line)

    def test_8_max_video_frames_round_trips(self):
        shape = (1, 16, 74, 38, 66)
        n = C.max_video_frames(shape, C.LINEAR_VIDEO_TOKENS)
        self.assertGreater(n, 0)
        self.assertLessEqual(n * C.video_tokens(shape) / 74, C.LINEAR_VIDEO_TOKENS,
                             "反算出来的 latent 帧数超出预算：%d" % n)
        self.assertEqual(C.max_video_frames(None), 0)
        self.assertEqual(C.max_video_frames((1, 16)), 0)

    def test_9_no_second_copy_of_the_step_table(self):
        """★ 单一口径：步时表只能活在 costmodel 里。引擎和节点要是又手抄一份数字，
        下一次日志一变就有两份真相 —— 本包的老坑。"""
        for name in ("engine.py", "nodes.py"):
            with open(os.path.join(ROOT, "marquee_director", name), "r", encoding="utf8") as fh:
                src = fh.read()
            for lit in ("468", "477", "687"):
                self.assertNotIn("= %s" % lit, src, "%s 里出现了抄下来的步时 %s" % (name, lit))
        with open(os.path.join(ROOT, "marquee_director", "stepclock.py"), "r",
                  encoding="utf8") as fh:
            src = fh.read()
        self.assertIn("from . import costmodel", src,
                      "步时钟的档位与秒数应当借 costmodel，而不是自己再摆一张表")

    def test_10_costmodel_stays_importable_offline(self):
        """这一路要能被 tests/tools 用 AST 或直接 import 拿走：不许拖 torch / comfy。"""
        with open(os.path.join(ROOT, "marquee_director", "costmodel.py"), "r",
                  encoding="utf8") as fh:
            src = fh.read()
        for banned in ("import torch", "import comfy", "numpy", "sys.exit", "raise "):
            self.assertNotIn(banned, src, "成本模型里出现了 %s" % banned)
        self.assertTrue(hasattr(C, "advice") and hasattr(C, "video_tokens"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
