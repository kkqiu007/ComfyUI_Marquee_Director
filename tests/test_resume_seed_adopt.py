# -*- coding: utf-8 -*-
"""断点续渲遇到「只有种子不同」的已渲段（第 8 轮）。

现场（2026-12-05，会话 PROJECT_NAME_FIX3，5 段链）：用户点「断点渲染」想接着盘上
已渲好的 3 段往下走，日志却是

    segment 1: 本次不复用 —— 缓存键对不上：种子 349836402982245 → 317020

于是第 1 段重烧，而 ``prev`` 把每一段和它前一段的键绑在一起 —— **整条链从头重烧**，
约 30 分钟 GPU 花在已经躺在盘上的片子上。用户看到的"断点渲染没效果"就是这个。

根因是 ``segment_key`` 把 ``resolved_seed`` 当成分，而"这段要不要重烧"与"这段当初用
哪个种子烧的"是两件事：复用意味着本次运行根本不读它做扩散。修法是**除种子外全都
一致时把记录里的种子领回来**，判据不许在这儿重算，只问最终命中用的同一个谓词
``Session.cached``。同一口径必须同时落在渲染节点（真决定重烧的地方）和
``director._why_not_reused``（面板上那句"本次不复用"），否则日志会对着一段正在复用
的段说它没复用 —— 用户于是去点全部渲染，把整条链再烧一遍。

跑法（离线，用 ComfyUI 的 python）::

    python tests/test_resume_seed_adopt.py
"""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT.parent), str(ROOT.parent.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import folder_paths  # noqa: F401
except ImportError:
    _fp = types.ModuleType("folder_paths")
    _fp.get_output_directory = lambda: str(ROOT)
    sys.modules["folder_paths"] = _fp

from marquee_director import session as S            # noqa: E402
from marquee_director.core.env import env_int        # noqa: E402

NODES_SRC = (ROOT / "marquee_director" / "nodes.py").read_text(encoding="utf-8")
DIRECTOR_SRC = (ROOT / "marquee_director" / "director.py").read_text(encoding="utf-8")

RENDER_ID = "render-id-under-test"
RECORDED_SEED = 349836402982245
WIDGET_SEED = 317020


class _Sampler(object):
    sampler_function = staticmethod(lambda *a, **k: None)
    extra_options = {}


class _Model(object):
    model = None
    patches = {}


def _touch(path, size=1):
    with open(path, "wb") as fh:
        fh.write(b"\0" * size)


def _settings():
    return {
        "width": 544, "height": 960, "ref_image_size": "match",
        "sigmas": [1.0, 0.5, 0.0], "sampler": _Sampler(), "model": _Model(),
    }


def _segment(prompt="a wide street", seed=WIDGET_SEED, length=124):
    return {"prompt": prompt, "length": length, "resolved_seed": seed,
            "images": [], "videos": [], "video_audios": [], "audios": []}


class SeedAdoptionCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.sess = S.Session.from_dir(self._tmp.name)
        self.settings = _settings()

    def disk_segment(self, index, prompt="a wide street", seed=RECORDED_SEED,
                     length=124, key=None):
        """把「盘上已有这一段」摆出来：文件在，账本记的是它当初的键。"""
        _touch(self.sess.segment_path(index))
        seg = _segment(prompt, seed, length)
        return {"index": index, "seed": seed, "length": length, "handoff": 0,
                "prompt": prompt, "render": RENDER_ID,
                "key": (key if key is not None
                        else S.segment_key(self.settings, seg, 0, None))}, seg

    def manifest(self, record):
        return {"version": 2, "segments": [record]}


class KeyStillSeparatesSeed(SeedAdoptionCase):
    """先钉住前提：种子确实是键的成分，所以旧行为必然整链重烧。"""

    def test_seed_is_a_key_component(self):
        recorded = S.segment_key(self.settings, _segment(seed=RECORDED_SEED), 0, None)
        current = S.segment_key(self.settings, _segment(seed=WIDGET_SEED), 0, None)
        self.assertNotEqual(recorded, current)
        # ……而 prev 让第 1 段的 miss 顺着链传到后面每一段。
        tail = S.segment_key(self.settings, _segment(), 0, current)
        self.assertNotEqual(tail, S.segment_key(self.settings, _segment(), 0, recorded))

    def test_seed_only_mismatch_misses_the_old_way(self):
        record, seg = self.disk_segment(0)
        manifest = self.manifest(record)
        hit = S.segment_key(self.settings, seg, 0, None)
        miss = S.segment_key(self.settings, _segment(seed=WIDGET_SEED), 0, None)
        self.assertFalse(self.sess.cached(manifest, 0, miss, needs_tail=False,
                                         render_id=RENDER_ID, expected_length=124),
                         "只有种子不同却命中 = 这条测试没钉住 bug")
        self.assertTrue(self.sess.cached(manifest, 0, hit, needs_tail=False,
                                         render_id=RENDER_ID, expected_length=124))


class AdoptionPredicate(SeedAdoptionCase):
    """领回记录种子必须只认 ``cached`` 的点头，不能在这儿重算键的成分。"""

    def test_adopt_recorded_seed_when_only_seed_differs(self):
        record, seg = self.disk_segment(0)
        manifest = self.manifest(record)
        adopted = S.segment_key(self.settings, seg, 0, None)
        self.assertTrue(self.sess.cached(manifest, 0, adopted, needs_tail=False,
                                        render_id=RENDER_ID, expected_length=124))

    def test_prompt_change_still_misses_after_adopting_seed(self):
        record, _ = self.disk_segment(0, prompt="a wide street")
        manifest = self.manifest(record)
        # 换了内容又换了种子：领回记录种子也救不回来，照旧重烧。
        seg = _segment(prompt="a wide street AT NIGHT", seed=RECORDED_SEED)
        self.assertFalse(self.sess.cached(
            manifest, 0, S.segment_key(self.settings, seg, 0, None),
            needs_tail=False, render_id=RENDER_ID, expected_length=124),
            "领回种子不能把别的剧本的旧片悄悄拼进这一版")

    def test_stale_render_identity_still_misses_after_adopting_seed(self):
        record, seg = self.disk_segment(0)
        manifest = self.manifest(record)
        self.assertFalse(self.sess.cached(
            manifest, 0, S.segment_key(self.settings, seg, 0, None),
            needs_tail=False, render_id="a-newer-render-pipeline",
            expected_length=124), "渲染代码换了就不是同一段产物，种子对上也得重烧")

    def test_missing_file_still_misses_after_adopting_seed(self):
        record, seg = self.disk_segment(0)
        os.remove(self.sess.segment_path(0))
        self.assertFalse(self.sess.cached(
            self.manifest(record), 0, S.segment_key(self.settings, seg, 0, None),
            needs_tail=False, render_id=RENDER_ID, expected_length=124))


class EnvGuard(unittest.TestCase):
    def test_env_knob_defaults_on_and_clamps(self):
        self.assertEqual(S.RESUME_ADOPT_SEED, 1, "默认必须续得上，否则这轮改动没有意义")
        with mock.patch.dict(os.environ, {"MARQUEE_RESUME_ADOPT_SEED": "0"}):
            self.assertEqual(env_int("MARQUEE_RESUME_ADOPT_SEED", 1, lo=0, hi=1), 0)
        for bad in ("abc", "", "  ", "1.5"):
            with mock.patch.dict(os.environ, {"MARQUEE_RESUME_ADOPT_SEED": bad}):
                self.assertEqual(env_int("MARQUEE_RESUME_ADOPT_SEED", 1, lo=0, hi=1), 1,
                                 "%r 写错了也不能把续渲关掉" % bad)
        with mock.patch.dict(os.environ, {"MARQUEE_RESUME_ADOPT_SEED": "9"}):
            self.assertEqual(env_int("MARQUEE_RESUME_ADOPT_SEED", 1, lo=0, hi=1), 1,
                             "钳进 [0,1]，9 不能变成一个第三态")


class BothSidesAgree(unittest.TestCase):
    """渲染节点与面板必须同口径 —— 一个改了另一个没改就会互相打脸。"""

    def _block(self, src, marker, lines=26):
        at = src.index(marker)
        start = src.rindex("\n", 0, at)
        return "".join(src[start:].splitlines(True)[1:lines])

    def test_renderer_asks_cached_before_adopting(self):
        body = self._block(NODES_SRC, "elif session_mod.RESUME_ADOPT_SEED:")
        self.assertIn("_adopted = _segment_cache_key", body)
        self.assertIn("sess.cached(manifest, index, _adopted", body,
                      "领回种子前必须问最终命中用的同一个谓词")
        self.assertIn("segment[\"resolved_seed\"] = _kept", body,
                      "没命中就要把本次解析出的种子还回去，别把用户的种子吞了")
        self.assertIn("render_id=render_id", body)

    def test_panel_does_not_claim_a_reused_segment_was_missed(self):
        body = self._block(DIRECTOR_SRC, "session_mod.RESUME_ADOPT_SEED):", lines=8)
        self.assertIn("diffs = []", body,
                      "只有种子不同时面板不能说「本次不复用」")
        self.assertIn("startswith(\"种子 \")", DIRECTOR_SRC)


class RecoveredGeneration(SeedAdoptionCase):
    """沿用种子让链不断 —— 于是磁盘补齐的记录更常被翻出来用，代际检查得跟上。

    2026-12-06 现场：00:34 重烧的 ``seg_01.mp4`` 比盘上 23:06 的 ``seg_02.mp4`` 新，
    而 ``seg_02`` 没有账本记录、只能靠 ``reconcile`` 补齐。补齐记录证明不了它接的是
    哪一代前段（``resume_intact`` 只看"本次有没有重烧过"，跨趟的混代它看不见），
    原样拼就会在接缝处把两代素材接在一起。
    """

    def recovered(self, index):
        _touch(self.sess.segment_path(index))
        return {"index": index, "recovered": True, "key": None, "prompt": "",
                "seed": 0, "length": 124, "handoff": 0, "render": RENDER_ID}

    def ages(self, prev_at, here_at):
        """把两段的落盘时间摆成前段更晚 / 更早。**要在记录造好之后调** ——
        ``recovered()`` 自己会 touch 文件，顺序反了时间就被它盖回当下。"""
        _touch(self.sess.segment_path(0))
        os.utime(self.sess.segment_path(0), (prev_at, prev_at))
        os.utime(self.sess.segment_path(1), (here_at, here_at))

    def test_newer_previous_take_vetoes_the_recovered_record(self):
        manifest = {"version": 2, "segments": [self.recovered(1)]}
        self.ages(9e8, 8e8)                     # 前段更晚重拍，本段是上一代的产物
        with mock.patch.object(S, "warn") as w:
            self.assertFalse(self.sess.cached(
                manifest, 1, "any-key", needs_tail=False, render_id=RENDER_ID,
                expected_length=124), "接的是上一代尾巴，不能当本段命中")
        self.assertTrue(any("混代" in (a[0] % tuple(a[1:]))
                            for a in (c.args for c in w.call_args_list)),
                        "否决要出声，否则用户只看到白烧一段")

    def test_older_previous_take_still_reuses(self):
        manifest = {"version": 2, "segments": [self.recovered(1)]}
        self.ages(8e8, 9e8)
        with mock.patch.object(S, "warn"):
            self.assertTrue(self.sess.cached(
                manifest, 1, "any-key", needs_tail=False, render_id=RENDER_ID,
                expected_length=124), "顺序正常时这条检查不该多咬一口")

    def test_first_segment_has_no_predecessor_to_compare(self):
        manifest = {"version": 2, "segments": [self.recovered(0)]}
        os.utime(self.sess.segment_path(0), (9e8, 9e8))
        with mock.patch.object(S, "warn"):
            self.assertTrue(self.sess.cached(
                manifest, 0, "any-key", needs_tail=False, render_id=RENDER_ID,
                expected_length=124))

    def test_unreadable_mtimes_keep_the_old_verdict(self):
        # 探不到 mtime（前段文件不在、被占用、时钟异常）时这条检查**弃权**：
        # 它只负责否决，判不动就维持升级前的行为，不额外多烧一段。
        manifest = {"version": 2, "segments": [self.recovered(1)]}
        self.assertFalse(self.sess._prev_take_newer(1),
                         "前段文件不在：探不到就是探不到，不能猜成「更晚重拍」")
        with mock.patch.object(self.sess, "segment_path",
                               side_effect=OSError("locked")):
            self.assertFalse(self.sess._prev_take_newer(1))
        with mock.patch.object(S, "warn"):
            self.assertTrue(self.sess.cached(
                manifest, 1, "any-key", needs_tail=False, render_id=RENDER_ID,
                expected_length=124), "弃权要走原路径，别把正常补齐的段挤掉")

    def test_adoption_plus_recovered_do_not_silently_mix_generations(self):
        """第 1 段靠沿用种子命中之后，第 2 段的补齐记录仍要过代际这道闸。"""
        record, seg = self.disk_segment(0)
        manifest = {"version": 2, "segments": [record, self.recovered(1)]}
        self.ages(9e8, 8e8)                     # 00:34 重烧 vs 23:06 那一代
        adopted = S.segment_key(self.settings, seg, 0, None)
        self.assertTrue(self.sess.cached(manifest, 0, adopted, needs_tail=False,
                                        render_id=RENDER_ID, expected_length=124),
                        "第 1 段该被沿用种子救回来")
        with mock.patch.object(S, "warn"):
            self.assertFalse(self.sess.cached(
                manifest, 1, "whatever", needs_tail=False, render_id=RENDER_ID,
                expected_length=124), "第 1 段复用不等于第 2 段可以跨代拼")


if __name__ == "__main__":
    unittest.main(verbosity=2)
