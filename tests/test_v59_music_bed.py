# -*- coding: utf-8 -*-
"""v59 回归：2026-12-12 第 33 轮的「配乐没节奏」与「台词落点/剧本外人声」两条修复。

用户报的是三件事：成片「乱说话、没和脚本一一对应」「背景音/拟音是不是没传进模型」
「感觉没有节奏」。取证结论（曹贼的性价比v3，54.75 s / 1314 帧 / 7 段）：

* **文字确实进了模型** —— 7/7 段的 manifest 提示词里都能逐字找到配乐块（偏移
  7459–11864，无截断），所以"节点没传入"这个猜测对文本侧不成立；
* 但 node 361 那五段 `non_diegetic_music` 是**旧稿**，三条互斥禁令并存：
  「continues only through the replayed 1.6-second opening」+「stays silent for
  the entire duration of every line」+「stops 1.6 seconds before the end of each
  shot」。求交集 ⇒ 整段唯一允许有音乐的位置是段首 1.625 s —— 正是拼接在每一处
  接缝裁掉的回放窗（首段除外）。54.75 = 64.5 − 6 × 1.625 证明片头之外一秒配乐
  都没交付。量出来：onset 自相关峰 **0.058**（判据 0.12 ⇒ 无稳定节拍），
  高于底噪 6 dB 的最长连续段 5.25 s / 54.75 s；
* 包里的 ``elif not re.search("ducks to clearly below|…")`` 守卫被作者句子**恰好
  含**这个短语骗过 ⇒ 既不补规范块也不记日志，整轮 0 条配乐 ``_auto_fix`` 记录；
* 语音侧两处盲区：``declared_start`` 存进报告后没人比对（seg_03 声明段内
  5.500 s、实测段内 4.0 s 开口，压在纯手部特写上仍拿满分 recall）；无 ``<d>``
  的段在跑 ASR **之前**就 return（seg_06 在 42.0–44.4 s 那句乱说话记成
  ``skipped``，读起来像"核对过、是干净的"）。

本文件钉的是这四条。全部离线：不需要模型，也不需要真实素材 —— 落点与无台词段
用假 ``_asr``/假 ``_read_mono16`` 顶替，量的是 `scan` 的**流程**（跑没跑、判决动没动）。

跑法（ComfyUI 的 python）::

    python tests/test_v59_music_bed.py
"""
import ast
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director import dialogue_qc as Q          # noqa: E402
from marquee_director import prompt_pack as P          # noqa: E402

#: node 361 里那段**逐字**的旧配乐文本（v3 七个段一字不差都是它）。
V3_MUSIC = (
    "A single low, sustained Peking-opera percussion-and-string bed at low level: "
    "bangu clapper and drum, da-luo and xiao-luo gongs, nao-bo cymbals, a jinghu "
    "and a sanxian, all tuned to the room. It continues only through the replayed "
    "1.6-second opening; no new music cue, no BGM swell and no sound effect starts "
    "before 00:01.600. It ducks to clearly below the voice one second before every "
    "spoken line and stays silent for the entire duration of every line unless the "
    "user explicitly asks for music under dialogue. It stops 1.6 seconds before the "
    "end of each shot; the closing 1.6 seconds of every shot carry no music, no BGM "
    "and no sound effects."
)
#: 作者乐器清单那句 —— 修完之后必须一个字不少地留着。
V3_INSTRUMENTS = V3_MUSIC.split(". It continues")[0] + "."

#: 真提示词里的一句台词行（``from/to`` 在 ``</d>`` 之后 ~600 字符处，隔着整句
#: AUDIO-ONLY 禁令 —— 现场量过，所以窗口搜索必须跨过它）。
REAL_LINE = (
    "[Shot 4] At 00:05.500 a hard cut to a close at 50 mm of <Subject 2>. "
    '(S2) says: <d>[Chinese] 这叫资源优化配置！</d> AUDIO-ONLY LINE: the dialogue '
    "written just before this sentence is spoken sound and mouth movement only - "
    "never typeset it, or any of its words, onto the frame as subtitles. "
    "from 00:05.700 to 00:10.400, unhurried and clinical, one pluck of a sanxian "
    "per clause."
)


# ---------------------------------------------------------------------------
# 1. 矛盾检测与按句摘除
# ---------------------------------------------------------------------------
class MusicConflictTests(unittest.TestCase):
    def test_verbatim_v3_field_is_flagged(self):
        labels = P.music_field_conflicts(V3_MUSIC)
        for want in ("台词期间静音", "段尾停乐", "底噪无乐", "回放窗独奏",
                     "旧 1.6s 口径"):
            self.assertIn(want, labels, V3_MUSIC[:80])

    def test_only_the_conflicting_sentences_go(self):
        kept, dropped = P.strip_music_conflicts(V3_MUSIC)
        self.assertEqual(len(dropped), 3, "三条禁令各占一句：%r" % (dropped,))
        self.assertEqual(kept.strip(), V3_INSTRUMENTS.strip(),
                         "乐器清单必须原样留下：%r" % kept)
        for phrase in ("stays silent", "stops 1.6 seconds", "continues only through",
                       "00:01.600", "carry no music"):
            self.assertNotIn(phrase, kept, kept)

    def test_canonical_blocks_are_not_flagged(self):
        """★ 误报闸门：包内现行规范模板自己不能被判成矛盾，否则每轮都改写一次。"""
        for block in (P.build_music_block("", style="percussive"),
                      P.build_music_block("", sfx_only=True)):
            self.assertEqual(P.music_field_conflicts(block), [], block[:120])

    def test_repair_is_idempotent(self):
        once, _d = P.strip_music_conflicts(V3_MUSIC)
        twice, dropped = P.strip_music_conflicts(once)
        self.assertEqual(dropped, [])
        self.assertEqual(twice, once)

    def test_silent_gap_wording_is_not_a_ban(self):
        """口型纪律里的 ``inside the silent gap`` 是留白，不是静音禁令。"""
        self.assertEqual(P.music_field_conflicts(
            "Large moves land only after the line ends, inside the silent gap."), [])

    def test_other_lines_survive_byte_identical(self):
        field = "Room tone: candle flare, distant night insects.\n" + V3_MUSIC
        kept, _dropped = P.strip_music_conflicts(field)
        self.assertIn("Room tone: candle flare, distant night insects.", kept)

    def test_everything_conflicting_leaves_no_text(self):
        kept, dropped = P.strip_music_conflicts("The bed stays silent under dialogue.")
        self.assertEqual(kept, "")
        self.assertEqual(len(dropped), 1)


# ---------------------------------------------------------------------------
# 2. 走真实的 _auto_fix
# ---------------------------------------------------------------------------
def _seg(music_field):
    return {"index": 4, "shots": [4], "gen_seconds": 8.0, "replay_in": 0.0,
            "fields": {"summary": "[reference generation] x",
                       "detailed_description": "[Shot 1] At 00:00.000 bla",
                       "non_diegetic_music": music_field,
                       "overall_soundscape": "night room", "subject_definitions": ""}}


class AutoFixMusicTests(unittest.TestCase):
    HIT = ("音乐词", "拟音/音效词")

    def test_duck_phrase_alone_no_longer_suppresses_the_repair(self):
        """老守卫就是栽在这里：作者句**含** duck 短语 ⇒ 判"已合规" ⇒ 什么都不做。"""
        self.assertTrue(P._MUSIC_DUCK_OK_RE.search(V3_MUSIC))
        seg = _seg(V3_MUSIC)
        fixed = P._auto_fix(seg, music_hit=self.HIT, music_style="percussive")
        note = [f for f in fixed if "自相矛盾" in f]
        self.assertEqual(len(note), 1, fixed)
        out = seg["fields"]["non_diegetic_music"]
        self.assertIn(V3_INSTRUMENTS.strip(), out)
        self.assertIn("never stops for a line", out)
        self.assertIn("1.625-second", out)
        self.assertEqual(P.music_field_conflicts(out), [],
                         "修完还留着静音句等于没修：%r" % out[-200:])

    def test_clean_music_field_logs_nothing(self):
        """已经合规的字段不许被反复追加（幂等，也是"日志别淹掉"的前提）。"""
        good = P.build_music_block("", style="percussive")
        seg = _seg(good)
        fixed = P._auto_fix(seg, music_hit=self.HIT, music_style="percussive")
        self.assertNotIn(good, [seg["fields"]["non_diegetic_music"][:-1]])
        self.assertEqual(seg["fields"]["non_diegetic_music"], good)
        self.assertFalse([f for f in fixed if "MUSIC" in f or "配乐" in f], fixed)

    def test_all_silencing_field_falls_back_to_the_block_alone(self):
        seg = _seg("The music stays silent for the entire duration of every line. "
                   "It stops 1.6 seconds before the end of each shot.")
        P._auto_fix(seg, music_hit=self.HIT, music_style="percussive")
        out = seg["fields"]["non_diegetic_music"]
        self.assertEqual(P.music_field_conflicts(out), [])
        self.assertIn("A continuous low, sustained percussive bed", out)

    def test_note_is_fully_formatted(self):
        seg = _seg(V3_MUSIC)
        for note in P._auto_fix(seg, music_hit=self.HIT, music_style="percussive"):
            for token in ("%d", "%s", "%.1f", "%%", "None", "[", "（）"):
                self.assertNotIn(token, note, note)


# ---------------------------------------------------------------------------
# 2b. 镜头正文里的接缝停乐（``non_diegetic_music`` 之外的第二个矛盾源）
# ---------------------------------------------------------------------------
BOUNDARY_BODY = (
    "[Shot 1] 00:00.000 The segment opens on an exact replay of the closing 1.6 "
    "seconds of the preceding take.\n"
    "[Shot 2] At 00:01.600 the door bangs open; a fast percussion pattern strikes up.\n"
    "From 00:05.200 to 00:06.800 his chest heaves in silence; no spoken word, music "
    "or cut occurs in the closing 1.6 seconds.\n"
    "From 00:09.000 to 00:10.600 the take holds; no spoken word, no music and no cut "
    "occur in the closing 1.6 seconds.\n"
    "The final 1.6 seconds (00:07.400 to 00:09.000) hold no spoken word, no music, "
    "no effect and no cut.\n"
    "Only the bedroom ambience returns—candle flames crackling, night insects "
    "chirping low, and the distant watchman's drum striking twice.\n"
    "The subject holds the exact body pose carried in by the replayed opening. "
    "<d>No music, no dancing tonight.</d> She continues without a cut.\n")


class BoundaryMusicStopTests(unittest.TestCase):
    """按**项**摘：配乐禁令去掉，台词与切点的留白纪律必须原样留着。"""

    def test_the_three_clause_forms_lose_only_the_music_term(self):
        out, stop, num = P.strip_boundary_music_silence(BOUNDARY_BODY)
        self.assertEqual(stop, 3, out)
        self.assertIn("no spoken word or cut occurs in the closing", out)
        self.assertIn("no spoken word and no cut occur in the closing", out)
        self.assertIn("hold no spoken word, no effect and no cut", out)
        self.assertNotIn("music", out.split("\n")[2])
        self.assertNotIn("music", out.split("\n")[3])

    def test_the_discipline_sentences_survive(self):
        """不许学 ``strip_music_conflicts`` 整句删 —— 那会连口型/切点留白一起删掉。"""
        out, _stop, _num = P.strip_boundary_music_silence(BOUNDARY_BODY)
        self.assertIn("no spoken word", out)
        self.assertIn("no cut", out)
        self.assertIn("no effect and no cut", out)
        self.assertEqual(len(out.splitlines()), len(BOUNDARY_BODY.splitlines()))

    def test_arrangement_prose_is_left_alone(self):
        """带音乐词但不是停乐禁令的编曲叙事，一个字不动。"""
        out, _stop, _num = P.strip_boundary_music_silence(BOUNDARY_BODY)
        self.assertIn("Only the bedroom ambience returns—candle flames crackling", out)
        self.assertIn("a fast percussion pattern strikes up", out)

    def test_dialogue_blocks_are_never_rewritten(self):
        out, _stop, _num = P.strip_boundary_music_silence(BOUNDARY_BODY)
        self.assertIn("<d>No music, no dancing tonight.</d>", out)

    def test_window_numbers_follow_the_grid_constant(self):
        """窗号必须现算自 ``grid_seconds(HANDOFF_SECONDS)``，不是写死的 1.625。"""
        win = P._fmt_handoff_seconds(P.grid_seconds(P.HANDOFF_SECONDS))
        clock = P._fmt_clock(P.grid_seconds(P.HANDOFF_SECONDS))
        out, _stop, num = P.strip_boundary_music_silence(BOUNDARY_BODY)
        self.assertEqual(num, 5, out)
        self.assertIn("closing %s seconds" % win, out)
        self.assertIn("The final %s seconds" % win, out)
        self.assertIn("At %s" % clock, out)
        self.assertNotIn("00:01.600", out)
        self.assertNotIn("1.6 seconds", out)

    def test_second_pass_changes_nothing(self):
        once, _s1, _n1 = P.strip_boundary_music_silence(BOUNDARY_BODY)
        twice, s2, n2 = P.strip_boundary_music_silence(once)
        self.assertEqual(twice, once)
        self.assertEqual((s2, n2), (0, 0))

    def test_auto_fix_rewrites_the_body_and_logs_it(self):
        """真实链路：``_auto_fix`` 会动正文，并且留一条能看懂的修复说明。"""
        seg = _seg(P.build_music_block("", style="percussive"))
        seg["fields"]["detailed_description"] = BOUNDARY_BODY
        notes = P._auto_fix(seg, music_hit=("音乐词",), music_style="percussive")
        hit = [n for n in notes if "接缝留白" in n]
        self.assertEqual(len(hit), 1, notes)
        self.assertNotIn("music or cut", seg["fields"]["detailed_description"])
        self.assertIn("<d>No music, no dancing tonight.</d>",
                      seg["fields"]["detailed_description"])
        for token in ("%d", "%s", "%%", "None"):
            self.assertNotIn(token, hit[0], hit[0])

    def test_auto_fix_covers_the_soundscape_field(self):
        """那句停乐真正住在 ``overall_soundscape``：只摘正文等于什么都没摘。

        2026-12-12 的 v5 单段重渲就栽在这里 —— 交付给模型的 prompt 里仍有
        "The closing 1.625 seconds hold room tone alone."，实测压低还是 +0.1 dB，
        于是"改完没效果"被误读成"模型不响应配乐文本"。
        """
        seg = _seg(P.build_music_block("", style="percussive"))
        seg["fields"]["detailed_description"] = "[Shot 1] At 00:00.000 a locked bed.\n"
        seg["fields"]["overall_soundscape"] = (
            "Struck sounds only in the room. The closing 1.625 seconds hold"
            " room tone alone.\n")
        notes = P._auto_fix(seg, music_hit=("音乐词",), music_style="percussive")
        hit = [n for n in notes if "接缝留白" in n]
        self.assertEqual(len(hit), 1, notes)                 # 正文那句没动，不该记账
        self.assertIn("声场字段", hit[0], hit[0])
        txt = seg["fields"]["overall_soundscape"]
        self.assertNotIn("alone", txt)
        self.assertIn("The closing 1.625 seconds hold room tone.", txt)
        self.assertIn("Struck sounds only in the room.", txt)   # 非交接窗的 only 不动
        # 正文里那句停乐不存在，所以它只该被「no on-screen text」那条通用规则动过
        self.assertIn("a locked bed.", seg["fields"]["detailed_description"])

    def test_auto_fix_logs_both_fields_separately(self):
        """两个字段都藏着停乐句时留两条记录，读者才知道改了几处、改在哪。"""
        seg = _seg(P.build_music_block("", style="percussive"))
        seg["fields"]["detailed_description"] = BOUNDARY_BODY
        seg["fields"]["overall_soundscape"] = (
            "The closing 1.625 seconds hold room tone alone.\n")
        notes = P._auto_fix(seg, music_hit=("音乐词",), music_style="percussive")
        hit = [n for n in notes if "接缝留白" in n]
        self.assertEqual(len(hit), 2, notes)
        self.assertIn("镜头正文", hit[0])
        self.assertIn("声场字段", hit[1])
        for txt in (seg["fields"]["detailed_description"],
                    seg["fields"]["overall_soundscape"]):
            self.assertNotIn("room tone alone", txt)


class ShippedTemplateCleanTests(unittest.TestCase):
    """随包模板是用户开新项目的起点：面板里的配乐纪律必须就是送进模型的那套。

    运行时 ``_auto_fix`` 现在会改写，所以旧文本*跑起来*不再有问题；但模板留着它意味着
    每次解析都要记一条修复日志，而且用户在面板里读到的纪律与真正生效的口径是两套话。
    只扫 PACK 节点（``widgets_values[0]`` 带随包标题头），导演阐述那种展示节点归作者。
    """

    def test_pack_templates_carry_no_boundary_stop_or_stale_window(self):
        root = os.path.join(ROOT, "workflows")
        if not os.path.isdir(root):
            self.skipTest("随包 workflows 目录不存在")
        seen = 0
        for name in sorted(os.listdir(root)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                wf = json.load(fh)
            nodes = wf if isinstance(wf, list) else wf.get("nodes", [])
            for nd in nodes:
                wv = nd.get("widgets_values")
                first = wv[0] if isinstance(wv, list) and wv else None
                if not isinstance(first, str) or "SHOT PROMPT PACK" not in first:
                    continue
                seen += 1
                _out, stop, num = P.strip_boundary_music_silence(first)
                self.assertEqual((stop, num), (0, 0),
                                 "%s / node %s 仍有 %d 句接缝停乐、%d 处旧窗号"
                                 % (name, nd.get("id"), stop, num))
        self.assertGreater(seen, 0, "一个 PACK 节点都没找到，判据形同虚设")


class SoloToneTailTests(unittest.TestCase):
    """真正在跑的那份剧本不写 ``no music``，它写 ``hold room tone alone``。

    排他词与 ``no music`` 是同一件事的两种写法：都把手工配乐从交接窗里赶出去，都与
    同一份 PACK 自己那句 "carry ongoing beds and ambience through … the closing
    handoff" 对冲。摘的是 ``only`` / ``alone``，环境声清单一个字不删，也不新增字。
    """
    BODY = (
        "The closing 1.625 seconds hold room tone alone.\n"
        "The closing 1.625 seconds hold only the hollow room tone and the wicks.\n"
        "In the closing 1.625 seconds only the room tone and her quiet breathing "
        "remain.\n"
        "The closing 1.625 seconds hold room tone and wicks alone.\n"
        "The camera pushes in very slowly and the frame holds on his face to the end "
        "of the segment, his chest heaving, room tone only.\n")

    def test_every_exclusive_form_loses_only_the_particle(self):
        out, stop, num = P.strip_boundary_music_silence(self.BODY)
        self.assertEqual(stop, 5, out)
        self.assertEqual(num, 0)
        self.assertIn("hold room tone.", out)
        self.assertIn("hold the hollow room tone and the wicks", out)
        self.assertIn("the room tone and her quiet breathing remain", out)
        self.assertIn("hold room tone and wicks.", out)
        self.assertIn("his chest heaving, room tone.", out)
        for token in ("alone", "only the room tone", "room tone only",
                      "hold only the hollow"):
            self.assertNotIn(token, out)

    def test_no_content_word_is_invented_or_dropped(self):
        """环境声清单与动作描述必须原样还在（摘排他词，不是删句子）。"""
        out, _stop, _num = P.strip_boundary_music_silence(self.BODY)
        for token in ("room tone", "wicks", "her quiet breathing", "his chest heaving",
                      "The camera pushes in very slowly"):
            self.assertIn(token, out)

    def test_picture_exclusivity_is_not_a_music_ban(self):
        """``the frame holds only the two hands`` 是画面独占，不许被当成停乐。"""
        line = ("[Shot 3] At 00:03.600 a hard cut to a detail close-up at 85 mm: "
                "the frame holds only the two hands of <Subject 2> and the cloth.\n")
        out, stop, num = P.strip_boundary_music_silence(line)
        self.assertEqual((stop, num), (0, 0), out)
        self.assertEqual(out, line)

    def test_ambience_arrangement_without_a_window_is_left_alone(self):
        line = ("Only the bedroom ambience returns—candle flames crackling, night "
                "insects chirping low.\n")
        out, stop, num = P.strip_boundary_music_silence(line)
        self.assertEqual((stop, num), (0, 0), out)
        self.assertEqual(out, line)

    def test_a_metaphorical_closing_is_not_a_handoff_window(self):
        """``…as if closing the curtain on this performance`` 是收尾的比喻。

        早先的判据只看句子里有没有 ``closing``，于是把 ``Only the bedroom ambience
        returns`` 的 ``Only`` 摘了 —— 创作说明被当成停乐禁令改写。窗判据现在要求
        窗短语本身（``closing seconds`` / ``handoff`` / ``replayed`` / 段末）。
        """
        line = ('Only the bedroom ambience returns—candle flames crackling, night '
                'insects chirping low, and the distant watchman\'s drum striking '
                '"bang—bang" twice, as if closing the curtain on this performance.\n')
        out, stop, num = P.strip_boundary_music_silence(line)
        self.assertEqual((stop, num), (0, 0), out)
        self.assertEqual(out, line)

    def test_the_canonical_block_is_untouched(self):
        """规范块自己带着 "carry ongoing beds and ambience … closing handoff"，不许自改。"""
        block = P.build_music_block("", style="percussive")
        out, stop, num = P.strip_boundary_music_silence(block)
        self.assertEqual((stop, num), (0, 0), out[:400])
        self.assertEqual(out, block)


class StaleWindowShorthandTests(unittest.TestCase):
    """``1.6s`` 缩写与 ``1.6 seconds`` 长写法同权（2026-12-12 补）。

    ``_stale_window_res()`` 一直备着 ``\\b1\\.6s\\b`` 的重写规则，可守门的
    ``_STALE_WINDOW_ANY_RE`` 只认 ``1.6 second`` / ``1.6-second`` —— 那条规则永远
    跑不到：作者随手写的缩写既不重编窗号，也不被判成矛盾。窗判据同样只认长写法，
    于是 ``The first 1.6s hold room tone alone`` 整句漏网（"first" 是段首回放窗，
    与 "closing" 是同一件事的两端）。
    """
    GRID = "%ss" % P._fmt_handoff_seconds(P.grid_seconds(P.HANDOFF_SECONDS))

    def test_shorthand_window_is_renumbered(self):
        out, stop, num = P.strip_boundary_music_silence(
            "The first 1.6s hold room tone alone.")
        self.assertEqual((stop, num), (1, 1), out)
        self.assertIn(self.GRID, out)
        self.assertNotIn("1.6s", out)
        self.assertNotIn("alone", out)

    def test_shorthand_counts_as_a_conflict(self):
        self.assertIn("旧 1.6s 口径",
                      P.music_field_conflicts("the first 1.6s of every cut"))
        self.assertIn("旧 1.6s 口径",
                      P.music_field_conflicts("the first 1.6 seconds of every cut"))

    def test_enumeration_and_shorthand_rewritten_together(self):
        out, stop, num = P.strip_boundary_music_silence(
            "closing 1.6s: no music, no dialogue")
        self.assertEqual((stop, num), (1, 1), out)
        self.assertIn(self.GRID, out)
        self.assertNotIn("no music", out.lower())
        self.assertIn("no dialogue", out.lower())

    def test_long_form_still_works(self):
        out, stop, num = P.strip_boundary_music_silence(
            "The closing 1.6 seconds hold room tone alone.")
        self.assertEqual((stop, num), (1, 1), out)
        self.assertIn("%s seconds" % self.GRID[:-1], out)   # 长写法保持长写法
        self.assertNotIn("1.6 seconds", out)

    def test_a_shot_that_is_not_a_window_is_left_alone(self):
        """``The first seconds of the performance`` 没有秒数也不是交接窗。"""
        line = "The first seconds of the performance hold only her breathing.\n"
        out, stop, num = P.strip_boundary_music_silence(line)
        self.assertEqual((stop, num), (0, 0), out)
        self.assertEqual(out, line)


# ---------------------------------------------------------------------------
# 3. 声明窗解析（台词自己的 from/to）
# ---------------------------------------------------------------------------
class LineWindowTests(unittest.TestCase):
    def test_declared_window_is_parsed(self):
        rows = Q._extract_lines(REAL_LINE)
        self.assertEqual(len(rows), 1, rows)
        start, end, text = rows[0]
        self.assertEqual((start, end), (5.5, 10.4))
        self.assertEqual(text, "这叫资源优化配置！")

    def test_extract_lines_contract_unchanged(self):
        """老调用方（``test_v29``、``nodes``）拿的仍是二元组 —— 不许顺手改形状。"""
        for row in Q.extract_lines(REAL_LINE):
            self.assertEqual(len(row), 2, row)

    def test_line_without_window_has_no_end(self):
        self.assertEqual(Q._extract_lines("[Shot 1] At 00:02.000 (S1) <d>话</d>"),
                         [(2.0, None, "话")])

    def test_window_overrunning_the_segment_is_visible(self):
        """"窗口尾巴超出段长"只有在**抽出终点之后**才量得出来（S04 拆段的现场）。"""
        timing = Q.line_timing([(5.5, 9.6, "太棒了兄弟们")], [], 8.0)
        self.assertEqual(timing["lines"][0]["window_overruns_tail"], 1.6)


# ---------------------------------------------------------------------------
# 4. 落点比对（只报告）
# ---------------------------------------------------------------------------
class TimingTests(unittest.TestCase):
    def test_early_onset_is_reported(self):
        windows = [(3.5, "这叫资源优化配置", -0.4, 0.62),
                   (4.0, "这叫资源优化配置赔点钱", -0.3, 0.71)]
        got = Q.line_timing([(5.5, 10.4, "这叫资源优化配置！")], windows, 12.25)
        row = got["lines"][0]
        self.assertEqual(row["measured_start"], 3.5)
        self.assertEqual(row["offset"], -2.0)
        self.assertEqual(row["class"], "提前 2.0s")
        self.assertEqual(got["worst_abs_offset"], 2.0)

    def test_within_tolerance_counts_as_on_time(self):
        got = Q.line_timing([(5.5, 10.4, "汝与曹贼何异")],
                            [(6.0, "如雨草地才合意", -0.2, 0.70)], 12.0)
        self.assertEqual(got["lines"][0]["class"], "准点")

    def test_not_heard_is_said_plainly(self):
        got = Q.line_timing([(5.5, 10.4, "记得找我也行")], [], 8.0)
        self.assertEqual(got["lines"][0]["class"], "没听到")
        self.assertIsNone(got["lines"][0]["measured_start"])

    def test_switch_is_on_by_default(self):
        saved = os.environ.pop("MARQUEE_DIALOGUE_QC_TIMING", None)
        try:
            self.assertTrue(Q.timing_enabled())
        finally:
            if saved is not None:
                os.environ["MARQUEE_DIALOGUE_QC_TIMING"] = saved


# ---------------------------------------------------------------------------
# 5. 无台词段也要跑 ASR；两者都不许改判决
# ---------------------------------------------------------------------------
class _FakeMono(object):
    def __init__(self, seconds, voice_upto=None):
        import numpy as np
        self.array = np.zeros(int(seconds * 16000), dtype="float32")
        if voice_upto:
            self.array[:int(voice_upto * 16000)] = 0.8
        self.size = self.array.size

    def __getitem__(self, sl):
        return self.array[sl]


class BlindSpotTests(unittest.TestCase):
    """流程层的钉子：``scan`` 在无台词段里**必须**跑到 ASR，且**不许**动判决。"""

    def _run_scan(self, prompt, heard, seconds=8.0, head_s=None, voice_upto=None):
        import numpy as np
        saved = (Q._MODEL, Q._read_mono16, Q._asr, Q._voice_band_ratio,
                 Q.asr_hallucination)
        fh, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fh)
        try:
            Q._MODEL = (object(), object())
            mono = _FakeMono(seconds, voice_upto=voice_upto)
            Q._read_mono16 = lambda _p: (mono, 16000)
            Q._asr = lambda _p, _m, chunk: (
                (heard, -0.4) if voice_upto is None
                or float(np.abs(np.asarray(chunk)).mean()) > 0.05
                else ("", float("nan")))
            Q._voice_band_ratio = lambda _c: 0.66
            # ★ 2026-12-13：本文件测的是**流程层**（无台词段必须跑到 ASR、回放窗里的
            #   话归上一段）。幻觉对照由 ``test_v67_tail_hallucination.py`` 钉 ——
            #   这里关掉它，否则"整窗是桩给的常量/零数组"会被可听度判据判成幻觉，
            #   于是这几条断言测的就不再是流程。
            Q.asr_hallucination = lambda *a, **k: None
            return Q.scan(path, prompt, seconds=seconds, head_s=head_s)
        finally:
            os.unlink(path)
            (Q._MODEL, Q._read_mono16, Q._asr, Q._voice_band_ratio,
             Q.asr_hallucination) = saved

    def test_line_free_segment_reports_the_stray_voice(self):
        rep = self._run_scan("[Shot 1] At 00:00.000 nothing is authored here.",
                            "李靖仁慧頭奮")
        self.assertEqual(rep["verdict"], "skipped", "用户口径：只报告，不触发重渲")
        uns = rep["unscripted"]
        self.assertTrue(uns["found"], uns)
        self.assertGreaterEqual(uns["spans"][0]["lexical_syllables"], 2, uns)
        self.assertFalse(uns["spans"][0]["in_script"])
        # 2026-12-12（第 34 轮）：区段起点不再从 0.0 算 —— 段首 1.625 s 是上一段
        # 尾巴的复播，拼接时裁掉，本段只为窗**之后**的话负责。
        self.assertEqual(uns["spans"][0]["span"][0], 1.625, uns["spans"][0])
        self.assertEqual(uns["spans"][0]["clipped_from_head"], 1.625)

    def test_voice_inside_the_head_replay_is_not_this_segments(self):
        """乱说话只发生在回放窗里 → 归给上一段尾巴，本段 ``found`` 为假。"""
        rep = self._run_scan("[Shot 1] At 00:00.000 nothing is authored here.",
                            "李靖仁慧頭奮", head_s=3.0, voice_upto=1.2)
        uns = rep["unscripted"]
        self.assertFalse(uns["found"], uns)
        self.assertEqual(uns["spans"], [])
        self.assertTrue(uns["head_spans"], "窗里那句必须点名，不能当没听见")
        self.assertIn("段首回放窗里有人声", Q.summary(rep))

    def test_head_window_can_be_switched_off(self):
        """首段（handoff=0）没有回放窗，一切照旧从头算。"""
        rep = self._run_scan("[Shot 1] At 00:00.000 nothing is authored here.",
                            "李靖仁慧頭奮", head_s=0.0)
        self.assertEqual(rep["unscripted"]["spans"][0]["span"][0], 0.0)
        self.assertNotIn("clipped_from_head", rep["unscripted"]["spans"][0])

    def test_extra_run_that_lives_in_the_head_replay_is_downgraded(self):
        """seg_05 实测形状：整段转写开头多出 3 音节，切掉回放窗就没了 → 不判 mismatch。"""
        import numpy as np
        script = "太棒了不用娶没彩礼还能白得一个孩子兄弟们以前结婚真的是为了发昏吗"
        saved = (Q._MODEL, Q._read_mono16, Q._asr, Q._voice_band_ratio)
        fh, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fh)
        try:
            Q._MODEL = (object(), object())
            mono = _FakeMono(8.0)
            full = int(8.0 * 16000)
            Q._read_mono16 = lambda _p: (mono, 16000)

            def fake(_p, _m, chunk):
                # 整段那次拿到的是 ``_FakeMono``（有自己的 .size），切片回来的是 ndarray
                if int(getattr(chunk, "size", 0)) == full:
                    return ("是零年" + script, -0.4)
                return (script, -0.4)

            Q._asr = fake
            Q._voice_band_ratio = lambda _c: 0.66
            rep = Q.scan(path, "(S1) says: <d>[Chinese] %s</d>" % script, seconds=8.0)
            self.assertEqual(rep["verdict"], "clean", rep.get("extra"))
            self.assertFalse(rep["extra"]["flagged"])
            self.assertEqual(rep["extra"]["head_replay_s"], 1.625)
            self.assertIn("段首回放窗", Q.summary(rep))
        finally:
            os.unlink(path)
            (Q._MODEL, Q._read_mono16, Q._asr, Q._voice_band_ratio) = saved

    def test_quiet_line_free_segment_reports_nothing(self):
        rep = self._run_scan("[Shot 1] At 00:00.000 nothing is authored here.", "")
        self.assertEqual(rep["verdict"], "skipped")
        self.assertFalse((rep["unscripted"] or {}).get("found"))
        self.assertEqual((rep["unscripted"] or {}).get("spans"), [])

    def test_timing_block_cannot_touch_the_verdict(self):
        """AST 核对：``out["timing"]`` 那条赋值所在的语句里没有 ``bad``。"""
        src = open(os.path.join(ROOT, "marquee_director", "dialogue_qc.py"),
                   encoding="utf-8").read()
        tree = ast.parse(src, filename="dialogue_qc.py")
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "scan")
        blocks = [n for n in ast.walk(fn)
                  if isinstance(n, (ast.Assign, ast.Try))
                  and "timing" in ast.dump(n) and "line_timing" in ast.dump(n)]
        self.assertTrue(blocks, "scan 里找不到落点核对的调用点")
        for node in blocks:
            names = {t.id for t in ast.walk(node) if isinstance(t, ast.Name)}
            self.assertNotIn("bad", names,
                             "落点是只报告量，不许参与判决：%s" % ast.dump(node)[:200])

    def test_scan_still_measures_speech_when_there_are_no_lines(self):
        """老代码在 ASR 之前就 return —— 这条把顺序钉死。"""
        src = open(os.path.join(ROOT, "marquee_director", "dialogue_qc.py"),
                   encoding="utf-8").read()
        fn = next(n for n in ast.walk(ast.parse(src, filename="x"))
                  if isinstance(n, ast.FunctionDef) and n.name == "scan")
        guards = [n for n in ast.walk(fn) if isinstance(n, ast.If)
                  and not n.orelse and "lines" in ast.dump(n.test)]
        bodies = [ast.dump(n) for n in guards if not n.orelse]
        self.assertTrue(bodies, "找不到 `if not lines:` 分支")
        self.assertIn("speech_windows", bodies[0],
                      "无台词段必须仍然滑窗听一遍，否则 skipped 又读成干净")

    def test_repair_node_refreshes_stats_and_verdict(self):
        """单段修复重渲之后，manifest 不许留着上一代 take 的判决与统计量。

        现场：v3→v4 只换配乐口径重渲 seg_05，记录里 ``signature`` / ``dialogue_qc`` /
        ``dialogue_qc_reason`` / ``wall`` 与旧 take 一字不差（转写序号都一样）。
        """
        src = open(os.path.join(ROOT, "marquee_director", "nodes.py"),
                   encoding="utf-8").read()
        tree = ast.parse(src, filename="nodes.py")
        fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                   and "repairing segment" in ast.dump(n)), None)
        self.assertIsNotNone(fn, "找不到单段修复那条 execute_prepared")
        dump = ast.dump(fn)
        for needle in ("signature_to_record", "dialogue_qc", "latent_signature"):
            self.assertIn(needle, dump, "修复段落没刷新 %s" % needle)


# ---------------------------------------------------------------------------
# 6. summary 里的"报告项"
# ---------------------------------------------------------------------------
class SummaryTests(unittest.TestCase):
    def test_report_items_are_surfaced(self):
        text = Q.summary({"verdict": "skipped", "reason": "该段提示词里没有 <d> 台词",
                          "unscripted": {"found": True, "coverage_s": 2.4,
                                          "spans": [{"span": [42.0, 44.4],
                                                     "text": "李靖仁慧頭奮",
                                                     "lexical_syllables": 6}]}})
        self.assertIn("未核对：该段提示词里没有 <d> 台词", text)
        self.assertIn("报告项", text)
        self.assertIn("李靖仁慧頭奮", text)

    def test_offset_shows_up_next_to_a_clean_verdict(self):
        text = Q.summary({"verdict": "clean",
                          "lines": [{"recall": 0.9, "ok": True}],
                          "timing": {"lines": [{"class": "提前 1.5s",
                                                "declared_start": 5.5,
                                                "measured_start": 4.0,
                                                "window_overruns_tail": 1.6}]}})
        self.assertTrue(text.startswith("clean（"), text)
        self.assertIn("提前 1.5s", text)
        self.assertIn("超出段尾 1.60s", text)

    def test_on_time_lines_add_no_noise(self):
        text = Q.summary({"verdict": "clean", "lines": [{"recall": 0.9, "ok": True}],
                          "timing": {"lines": [{"class": "准点"}]},
                          "unscripted": {"found": False, "spans": []}})
        self.assertEqual(text, "clean（recall 0.90）", text)

    def test_no_unformatted_placeholders(self):
        for rep in ({}, {"verdict": "skipped"},
                    {"verdict": "clean", "lines": [{"recall": 0.8, "ok": True}],
                     "unscripted": {"found": True, "coverage_s": 1.0,
                                    "spans": [{"span": [0, 1], "text": "啊",
                                               "lexical_syllables": 1}]}},
                    {"verdict": "clean", "timing": {"lines": [
                        {"class": "迟到 2.0s", "declared_start": 1.0,
                         "measured_start": 3.0}]}}):
            for token in ("%d", "%s", "%.1f", "None", "{'"):
                self.assertNotIn(token, Q.summary(rep), Q.summary(rep))


if __name__ == "__main__":
    unittest.main(verbosity=2)
