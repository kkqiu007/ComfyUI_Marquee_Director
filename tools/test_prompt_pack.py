# -*- coding: utf-8 -*-
"""Offline unit tests for marquee_director.prompt_pack.

Run from repo root with any Python that has the standard library:
    python tools/test_prompt_pack.py

★ 2026-09-20：固件已从**双语/中文**迁移到 **EN 单版**（RULE_VERSION
``en-single-v3``）。旧固件喂的是「[1] 中文版」双语 PACK，而解析器现在只认
英文单版 —— 除 ``<d>[Chinese] 原文</d>`` 台词块外出现任何中文都会报 issue，
``pack_text`` 也只出 ``/ EN`` 段头。三个用例因此红了很久，根因是固件停在旧规范，
不是解析器坏了。

写固件要守的两条硬规则（都在 prompt_pack 的校验里）：
  * 中文只允许出现在 ``<d>…</d>`` 台词块内；
  * 每段 ``summary`` 必须以官方任务前缀 ``[xxx]`` 开头。
"""
from __future__ import annotations

import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "marquee_director"))

from prompt_pack import (  # noqa: E402
    MUSIC_BLOCK_TEMPLATE,
    parse_pack,
    to_shots_json,
    pack_text,
    pack_dur_spec,
    grid_seconds,
    chain_seconds,
    header_declared_drift,
    HANDOFF_SECONDS,
    SHOT_SCRIPT_LAYOUT,
)

# 写作提示 ≠ 结构性问题。合成固件不可能也不该满足这些「动笔写」的规范：
#   * 缺少 PACK 头部 —— 整段式 [Shot N] 脚本天生没有头部；
#   * 英文词数 —— 350–500 词是给**写提示词的人**的区间，解析器 tolerant 下限
#     是 200 词（EN_WORDS_TOLERANCE），合成固件凑够它只会让断言测的是长度
#     而不是解析。
#   * ★ 2026-12-12 新增时长偏短 / 超过规范单段上限 —— 这两条同样是指给作者的
#     （"在剧本里把这一镜写成两镜"）。节点不再拆段/并段，所以它们**必然**出现在
#     越界固件里；把它们算成结构性问题，等于让回归去要求节点改分镜。
# 真正的结构性问题（中文混入、缺任务前缀）仍然必须为零。
WRITING_NOTES = ("缺少 PACK 头部", "英文词数", "新增时长")


def structural(issues):
    return [i for i in issues if not any(n in i for n in WRITING_NOTES)]


# The MUSIC block comes from the module, not from a copy in this file.
# It used to be copied verbatim, which made the fixture a second source
# of truth: changing the template then broke two tests that were only
# asserting the old wording back at itself.
_MUSIC_EN = MUSIC_BLOCK_TEMPLATE.format(style="restrained ambient")

# ★ 头部 `Total duration` 必须是**段标题新增秒数之和**（11 + 11 = 22），不是
#   `11 + 12.6`（那是把 S02 的段首回放也算进片长）。以前这里写 00:23，正好是
#   那种把重叠算成时长的写法 —— `header_declared_drift` 现在会报它（第 5 轮 F7）。
#   网格吸附后的真实片长更长（各段向上取到 39+51n），那是节点行为，写在解析报告里，
#   不进头部声明。
SAMPLE_PACK = f"""\
==========================================================
MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包
Project / 项目         : 曹贼的性价比
Mode / 模式            : Ref2VA (full reference)
Total duration / 总时长 : 00:22
Segments / 段数        : 2
Aspect / 画幅          : 16:9 / 2K / 24fps
Music / 配乐           : Per MUSIC block
Version / 版本         : v1
Date / 日期            : 2026-09-14
==========================================================

==========================================================
ENGLISH VERSION / 英文版（本文件唯一语言版本）
==========================================================


########## S01 / 11s / EN ##########
subject_definitions:
<Subject 1> is the person in <Picture 1> (Wang, S1): his appearance, clothing, build and face are taken solely from <Picture 1> and never change.
<Subject 2> is the person in <Picture 2> (Zhang, S2): his appearance, clothing, build and face are taken solely from <Picture 2> and never change.
<Picture 1> is the appearance reference for <Subject 1>, identical in every frame.
<Picture 2> is the appearance reference for <Subject 2>, identical in every frame.
<Picture 3> is the bedroom scene reference; the set, props, colour temperature and light direction are strictly identical to it and nothing new is added.
summary:
[reference generation] A night scene opens in an ancient bedroom.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identical to <Picture 1>.
<Subject 2> (appears in [Shot 1]): fully_preserved - identical to <Picture 2>.
<Picture 3> ([Shot 1] first frame): fully_preserved - the scene is kept whole.
detailed_description:
No text, subtitles, captions, timecodes, watermarks or any graphic overlay appear anywhere in the frame at any time.
STYLE: naturalistic period drama, handheld medium shot, visible film grain, shallow depth of field, no stylisation.
CAMERA: static 35mm medium shot at eye level, locked off, no push, no pull, no pan, no whip.
LIGHTING: a single warm candle off frame left, deep unlit shadow to the right, no fill light, no motivated second source.
[Shot 1] At 00:00.000, <Subject 1> stands in the doorway with his shoulders squared and stops there.
At 00:02.000, (S1) <d>[Chinese] 汝与曹贼何异？</d>
At 00:06.000, <Subject 2> rises from the bed edge and turns his head toward the doorway.
At 00:09.000, the candle flame bends as the door settles and neither man moves again.
overall_soundscape:
Distant watch drums, a candle wick splitting, cloth shifting.
non_diegetic_music:
{_MUSIC_EN}

########## S02 / 11s+1.6=12.6 / EN ##########
subject_definitions:
<Subject 1> is the person in <Picture 1> (Wang, S1): his appearance, clothing, build and face are taken solely from <Picture 1> and never change.
<Subject 2> is the person in <Picture 2> (Zhang, S2): his appearance, clothing, build and face are taken solely from <Picture 2> and never change.
<Picture 1> is the appearance reference for <Subject 1>, identical in every frame.
<Picture 2> is the appearance reference for <Subject 2>, identical in every frame.
<Picture 3> is the bedroom scene reference; the set, props, colour temperature and light direction are strictly identical to it and nothing new is added.
summary:
[video continuation + reference generation] This segment continues the previous take.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identical to <Picture 1>.
<Subject 2> (appears in [Shot 1]): fully_preserved - identical to <Picture 2>.
<Picture 3> ([Shot 1] first frame): fully_preserved - the scene is kept whole.
detailed_description:
No text, subtitles, captions, timecodes, watermarks or any graphic overlay appear anywhere in the frame at any time.
STYLE: naturalistic period drama, handheld medium shot, visible film grain, shallow depth of field, no stylisation.
CAMERA: static 35mm medium shot at eye level, locked off, no push, no pull, no pan, no whip.
LIGHTING: a single warm candle off frame left, deep unlit shadow to the right, no fill light, no motivated second source.
[Shot 1] At 00:00.000, this segment opens on an exact replay of the closing 1.6 seconds of the preceding take and carries that motion straight through.
At 00:02.000, (S2) <d>[Chinese] 丞相给的实在是多。</d>
At 00:08.000, <Subject 1> freezes and his jaw tightens without turning away.
At 00:10.000, the candle guttering throws both faces into shadow and the beat holds.
overall_soundscape:
Distant watch drums receding, a candle wick splitting.
non_diegetic_music:
{_MUSIC_EN}

==========================================================
END OF PACK / 文件结束
==========================================================
"""


class TestPromptPack(unittest.TestCase):
    def _parse(self):
        return parse_pack(SAMPLE_PACK, language="auto",
                          default_duration=11.0, auto_fix=True)

    def test_parse_en_pack(self):
        segments, meta, issues = self._parse()
        self.assertEqual(len(segments), 2)
        # 现行交付形态：PACK 头部 + ENGLISH VERSION + EN 段。
        # "bilingual-pack" 是**旧格式**（解析器只取英文侧），不再是我们要的。
        self.assertEqual(meta.get("layout"), "en-pack", meta)
        self.assertEqual(len(structural(issues)), 0, structural(issues))

    def test_segment_durations(self):
        segments, _meta, _issues = self._parse()
        # ★ 2026-09-30：`_build_segment` 把 gen 对齐到 H3 的帧网格，`new` 取
        #   **真实贡献**（网格帧 − 回放帧）。
        # ★ 2026-10-18：网格从 17k+5 换成**双时钟**的 39+51n —— 段长还必须
        #   是 3 的倍数，否则模型的音频潜在（40 Hz 对 24 fps）只能四舍五入，
        #   接缝处每段差 8.3 ms 且逐段累积。11s = 264 帧在 17k+5 上是 277 帧
        #   （11.542s），在双时钟上是 **294 帧（12.25s）**。
        #   判据直接走生产函数，别在本文件里再手搓一份 —— 两份实现会各自漂移。
        #   ★ 注意分工：**回放窗仍走 `grid_seconds`**（锚点只要 17k+5，
        #     1.6 → 1.625 = 39 帧本来就在双时钟上）；只有段长走 `chain_seconds`。
        handoff = grid_seconds(HANDOFF_SECONDS)
        self.assertEqual(segments[0]["new_seconds"], round(chain_seconds(11.0), 3))
        self.assertEqual(segments[0]["gen_seconds"], round(chain_seconds(11.0), 3))
        self.assertEqual(segments[0]["replay_in"], 0.0)
        self.assertEqual(segments[1]["gen_seconds"],
                         round(chain_seconds(11.0 + handoff), 3))
        self.assertEqual(segments[1]["new_seconds"],
                         round(chain_seconds(11.0 + handoff) - handoff, 3))
        self.assertEqual(segments[1]["replay_in"], handoff)

    def test_header_declared_drift(self):
        """头部声明比的是**段标题名义值**，不是吸附后的合计（第 5 轮 F7）。

        反例是真链实测：头部 00:45 = 10.6+5.2+11+10.8+7.4，作者一个数没错，
        而吸附后合计 52.625s —— 拿吸附后的去比，每个写法正确的 PACK 都会挨一条
        "改头部或调分镜"，判据就废了。
        """
        segments, meta, issues = self._parse()
        nominal = sum(s["new_seconds_nominal"] for s in segments)
        aligned = sum(s["new_seconds"] for s in segments)
        self.assertAlmostEqual(nominal, 22.0, places=3)
        self.assertGreater(aligned - nominal, 0.5, (nominal, aligned))
        self.assertNotIn("header_total_drift",
                         [getattr(i, "code", "") for i in issues], issues)
        # 作者真算错（头部写 00:30）必须出声。
        drift = header_declared_drift(dict(meta, **{"Total duration": "00:30"}),
                                      segments)
        self.assertEqual([getattr(i, "code", "") for i in drift],
                         ["header_total_drift"], drift)

    def test_to_shots_json(self):
        segments, _meta, _issues = self._parse()
        board = to_shots_json(segments, session_name="test")
        self.assertIn("session_name", board)
        self.assertEqual(len(board["shots_info"]), 2)
        handoff = grid_seconds(HANDOFF_SECONDS)
        first = board["shots_info"][0]
        self.assertEqual(first["duration"], round(chain_seconds(11.0), 3))
        # 回放窗是**网格对齐后**的值（1.625），不是规范名义值 1.6。
        self.assertEqual(first["handoff_seconds"], handoff)
        self.assertEqual(first["replay_in"], 0.0)
        self.assertEqual(first["tail_out"], handoff)
        second = board["shots_info"][1]
        # 第二段同样走双时钟网格；只有回放窗是 17k+5 的 1.625。
        self.assertEqual(second["duration"],
                         round(chain_seconds(11.0 + handoff) - handoff, 3))
        # last segment has no tail to hand off
        self.assertEqual(second["handoff_seconds"], 0.0)
        self.assertEqual(second["replay_in"], handoff)
        self.assertEqual(second["tail_out"], 0.0)

    def test_no_text_first_sentence(self):
        segments, _meta, _issues = self._parse()
        for seg in segments:
            detail = seg["fields"].get("detailed_description") or ""
            first = re.split(r"(?<=[。！？.!?])\s+", detail.strip())[0]
            self.assertIn("text", (first or "").lower())

    def test_speaker_numbers(self):
        segments, _meta, _issues = self._parse()
        for seg in segments:
            detail = seg["fields"].get("detailed_description") or ""
            for line in detail.splitlines():
                if "<d>" in line:
                    self.assertRegex(line, r"\(S\d+\)")

    def test_pack_text_roundtrip(self):
        segments, meta, _issues = self._parse()
        text = pack_text(segments, meta, version="v1", date="2026-09-14",
                         project="曹贼的性价比", mode="Ref2VA (full reference)",
                         aspect="16:9 / 2K / 24fps")
        self.assertIn("Project / 项目", text)
        # ★ 2026-09-30：段头时长是**网格对齐后**的生成值，与渲染真正吐出的
        #   帧数逐帧一致。2026-10-18 起段长走双时钟网格：11.0s → 294 帧 =
        #   12.25s（17k+5 上是 277 帧 / 11.542s，音频落不上 40 Hz）。
        self.assertIn("########## S01 / %gs / EN ##########"
                      % round(chain_seconds(11.0), 3), text)
        # ★ 2026-09-27：段头里的回放窗是**网格对齐后**的 1.625（不是名义 1.6），
        #   与 gen 一致。旧断言写 11s+1.6=12.6，正是「解析层 38 帧 / 渲染层
        #   39 帧」不一致的化石。判据直接走生产格式化器 pack_dur_spec，别在本
        #   文件里再手搓一份 —— 两份实现就会各自漂移。
        _h = grid_seconds(HANDOFF_SECONDS)
        _spec = pack_dur_spec({"new_seconds": 11.0, "gen_seconds": 11.0 + _h})
        self.assertEqual(_spec, "11s+%g=%g" % (_h, 11.0 + _h))
        # 回写出来的段头必须与段对象自己的三个数一致（新增/回放/生成）
        self.assertIn("########## S02 / %s / EN ##########" % pack_dur_spec(segments[1]),
                      text)
        self.assertIn("END OF PACK / 文件结束", text)
        # 台词块是唯一允许出现中文的地方，回写后必须还在
        self.assertIn("<d>[Chinese]", text)


class TestShotScript(unittest.TestCase):
    # [Shot N] 整段式脚本：英文正文 + 台词块内的中文原文
    SCRIPT = """\
subject_definitions:
<Subject 1> is the person in Picture 1 (Wang).
<Subject 2> is the person in Picture 2 (Zhang).
<Picture 3> is the reference image for the scene, an ancient bedroom at night.
summary:
[reference generation] A night scene in an ancient bedroom.
retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - identical to Picture 1.
<Subject 2> (appears in [Shot 1]): fully_preserved - identical to Picture 2.
<Picture 3> ([Shot 1] first frame): fully_preserved - the scene is kept whole.
detailed_description:
No text, subtitles, captions, timecodes, watermarks or any graphic overlay appear anywhere in the frame.
CAMERA: static 35mm medium shot at eye level, locked off, no push, no pull.
LIGHTING: a single warm candle off frame left, deep shadow to the right, no fill.
[Shot 1] At 00:00.000, <Subject 1> stands in the doorway with his shoulders squared.
At 00:02.000, (S1) <d>[Chinese] 汝与曹贼何异？</d>
[Shot 2] At 00:10.000, <Subject 2> sits down on the edge of the bed.
[Shot 3] At 00:12.000, <Subject 2> pulls his coat on over his shoulders.
[Shot 4] At 00:25.000, <Subject 1> freezes and his jaw tightens.
overall_soundscape:
Distant watch drums, a candle wick splitting.
non_diegetic_music:
N/A
"""

    def test_one_shot_one_segment_no_rebalance(self):
        segments, meta, issues = parse_pack(self.SCRIPT, language="en",
                                            default_duration=11.0, auto_fix=True)
        # ★ 2026-12-12：这条以前叫"不齐的 10/2/13/5 应当被重排成 11/11/11/7"，
        #   验的是拆段器（``split_shot_prompt`` + ``_coalesce_short_segments`` +
        #   ±3s 边界滑动）。用户口径翻转后那些组件整条删除 —— 一镜一段，段界逐位
        #   等于脚本时间码，越界只出声。所以钉反面：段数、名义段长、越界必报但不改。
        self.assertEqual(meta.get("layout"), SHOT_SCRIPT_LAYOUT)
        self.assertEqual(len(segments), 4)
        self.assertEqual([s["new_seconds_nominal"] for s in segments],
                         [10.0, 2.0, 13.0, 11.0])
        band = [i for i in issues if "新增时长" in i]
        self.assertEqual(len(band), 2, band)
        self.assertTrue(any("偏短" in i for i in band), band)
        self.assertTrue(any("超过规范单段上限" in i for i in band), band)
        # 报的是"你在剧本里怎么改"，不是"节点替你改了"。
        self.assertTrue(all("剧本" in i for i in band), band)
        for seg in segments:
            # 网格只会把段**放大**到 17k+5，不会把作者写的切点挪走。
            self.assertGreaterEqual(seg["new_seconds"],
                                    seg["new_seconds_nominal"] - 0.001)
        # 上限那一侧**不再断言**：作者写 13 秒就是 13 秒（网格只会把它抬到 14.875），
        # 以前的 "≤ MAX_NEW + GRID_SLACK" 之所以成立，是因为拆段器会替作者切一刀。
        # 现在越界变成一条 issue（上面已断言），段长本身照抄原文。
        # 中文混入 / 缺任务前缀这些**结构性**问题必须为零；「缺少 PACK 头部」「英文词数」
        # 「新增时长」是写作提示，不算（见头部说明）。
        self.assertEqual(len(structural(issues)), 0, structural(issues))


if __name__ == "__main__":
    unittest.main()
