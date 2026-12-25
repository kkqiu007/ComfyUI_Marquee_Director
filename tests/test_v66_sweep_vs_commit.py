# -*- coding: utf-8 -*-
"""v66 回归：**清理不许吃掉正在提交的暂存边车**（2026-12-13 03:21:06）。

现场（``user/comfyui_8189.log`` 第 604-608 行，全链跑了 01:46:09 之后）::

    03:00:16  segment 6: [!] 质检不过（…'字幕by索兰娅'…）—— 种子 366885 → … 重渲（语音 1/1）
    03:20:40  audio master: -8.3 -> -16.0 LUFS
    03:21:06  !!! Exception during processing !!! [WinError 2] 系统找不到指定的文件。:
              '…\\v7\\seg_06.lufs.tmp' -> '…\\v7\\seg_06.lufs'

第 6 段第一次在 02:57 落盘，03:00 质检不过触发重渲；重渲那 20 分钟在 03:20 写完，
提交时 :func:`video_io.save_clip` 的窗口是"标记已写、暂存边车还没 ``os.replace``"。
就在这几秒里，另一个进程的 ``cleanup.sweep(force=True)``（``nodes.py:1972`` 挂在
atexit 上的那一次）把 ``seg_06.lufs.tmp`` 当中间产物扫走了 —— 于是 ``replace``
抛 ``FileNotFoundError``，节点上抛，整条链断在第 6 段：**106 分钟 + 20 分钟重渲报废**，
目录里只留下一个 ``seg_06.sidecars.pending``（读侧因此一直回退旧 mp4）。

为什么旧判据会放行：``_session_done`` 只问"目录里有没有 ``<会话>.mp4``"。而 v7 那个
成片是 **01:26 上一趟**留下的（只拼到第 1 段），"有成片"在这里等于"有过成片"。
``install()`` 的 atexit 用 ``force=True``，正是为了跨重启也能收尾，于是 busy 与
``_dir_idle`` 两道闸全被绕过 —— 剩下唯一能识别"还在干活"的信号就是那个提交标记，
而标记**只**被 :func:`_is_keep` 列进白名单不删，旁边的暂存文件照删。同一个信号，
读侧（``frames_cache.commit_pending``）当"别信边车"，清理侧当"一条普通保留文件"。
本包为这类"一个信号两套解读"栽过 v27/v35/v47/v51 四次，这次是第五次。

修法只有一条：``_session_done`` = 有成片**且没有** ``*.sidecars.pending``。所以本文件
既验修好之后的行为，也**验这个用例本身抓得住老 bug**（最后一条把判据退回旧规则，
断言现场会复现）—— 否则回归用例只是给新代码盖了个章。

跑法（离线，需要 ffmpeg，但不需要 GPU）::

    python tests/test_v66_sweep_vs_commit.py
"""
import os
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, os.path.dirname(ROOT), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ComfyUI_Marquee_Director.marquee_director import cleanup as C   # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import frames_cache as FC  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import session as SESS  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import video_io as VI  # noqa: E402

SESSION = "v1"


def _images(seed, frames=6):
    import torch
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(frames, 32, 24, 3, generator=generator)


def _audio(seed):
    import torch
    generator = torch.Generator().manual_seed(seed)
    return {"waveform": torch.rand(1, 1, 2048, generator=generator) * 0.2 - 0.1,
            "sample_rate": 32000}


def _old(path, minutes=60):
    """把 mtime 推到过去：否则 ``_dir_idle`` 先挡住，就验不到 ``force`` 绕闸那一段。"""
    stamp = time.time() - minutes * 60
    os.utime(path, (stamp, stamp))
    return path


class SweepVsCommit(unittest.TestCase):
    """``save_clip`` 的提交窗口 × ``cleanup`` 的巡检 —— 同一目录里的正面相撞。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="marquee_v66_")
        self.addCleanup(self.tmp.cleanup)
        out = os.path.join(self.tmp.name, "output")
        self.store = os.path.join(out, SESS.ROOT)
        self.session_dir = os.path.join(self.store, "剧本X", SESSION)
        os.makedirs(self.session_dir)
        self.clip = os.path.join(self.session_dir, "seg_01.mp4")

        # 上一趟留下的"完整交付"：新判据之前，这一条就让整个目录变成可扫状态。
        final = os.path.join(self.session_dir, SESSION + ".mp4")
        with open(final, "wb") as handle:
            handle.write(b"previous pass")
        _old(final)
        with mock.patch.object(VI, "_master_audio", return_value=(_audio(9), -16.0)):
            VI.save_clip(self.clip, _images(7), _audio(9), fps=VI.FPS,
                         exact_audio=True, master_audio=True, lossless_frames=False)
        for name in os.listdir(self.session_dir):
            _old(os.path.join(self.session_dir, name))
        self.paths = (out, self.store)

    def _sweep_here(self):
        fake = types.ModuleType("marquee_director.common")
        fake.log = lambda *args, **kwargs: None
        with mock.patch.object(C, "_session_root", return_value=self.store), \
                mock.patch("marquee_director.session.output_root", return_value=self.paths[0]), \
                mock.patch.dict(sys.modules, {"marquee_director.common": fake}):
            return C.sweep(force=True), C.preview(force=True)

    def _commit_with_sweep_inside(self):
        """在提交窗口正中跑一次 force 巡检（``_remove_sidecar`` 是窗口内的调用点）。

        位置必须精确：标记已经写下去、暂存边车还没 ``os.replace`` —— 03:21 就死在
        这两行之间。写成"先 sweep 再 save"验不到任何东西。
        """
        hits = []
        real = VI._remove_sidecar

        def hook(path):
            if not hits:
                hits.append(self._sweep_here())
            return real(path)

        with mock.patch.object(VI, "_remove_sidecar", side_effect=hook):
            with mock.patch.object(VI, "_master_audio", return_value=(_audio(9), -13.0)):
                VI.save_clip(self.clip, _images(13), _audio(9), fps=VI.FPS,
                             exact_audio=True, master_audio=True, lossless_frames=False)
        self.assertEqual(len(hits), 1, "钩子没落进提交窗口，用例无效")
        return hits[0]

    def test_1_in_flight_sweep_removes_nothing(self):
        stats, preview = self._commit_with_sweep_inside()
        self.assertEqual(stats["removed"], 0, stats)
        self.assertEqual(stats["skipped_ongoing"], 1, stats)
        row = next(item for item in preview["sessions"] if item["session"] == SESSION)
        self.assertFalse(row["done"], "标记在飞时预览也不该报「成片已出」")
        self.assertEqual(row["remove"], [])

    def test_2_commit_then_publishes_the_new_take(self):
        """被保下来的暂存边车真的换成了新值（不是"没删但也没提交"）。"""
        self._commit_with_sweep_inside()
        self.assertAlmostEqual(VI._read_lufs_target(self.clip), -13.0, places=3)
        self.assertFalse(FC.commit_pending(self.clip))
        leftovers = [n for n in os.listdir(self.session_dir) if ".tmp" in n]
        self.assertEqual(leftovers, [], leftovers)
        self.assertTrue(VI._sidecar_is_current(self.clip, VI._lufs_path(self.clip)))

    def test_3_closed_commit_is_swept_as_before(self):
        """闸门只挡住"在飞"，闭合之后老口径必须照旧，否则清理形同禁用。"""
        stats, _ = self._commit_with_sweep_inside()
        self.assertEqual(stats["removed"], 0)
        doomed = os.path.join(self.session_dir, "seg_01.replaced.mp4")
        with open(doomed, "wb") as handle:
            handle.write(b"x")
        _old(doomed)
        stats = self._sweep_here()[0]
        self.assertFalse(os.path.exists(doomed), stats)
        self.assertTrue(os.path.isfile(self.clip), "成片与状态必须留下")
        self.assertTrue(os.path.isfile(os.path.join(self.session_dir, SESSION + ".mp4")))

    def test_4_the_fixture_reproduces_the_incident(self):
        """把 :func:`_session_done` 退回旧规则 → 现场必须复现，用例才算真在守门。

        这条是"验回归用例本身"：如果删掉 ``cleanup.py`` 里的标记判据后本文件还全绿，
        那它就什么都没守。
        """
        def old_done(path, session):
            try:
                return os.path.isfile(os.path.join(path, session + ".mp4"))
            except Exception:
                return False

        with mock.patch.object(C, "_session_done", old_done):
            with self.assertRaises(FileNotFoundError) as ctx:
                self._commit_with_sweep_inside()
        self.assertIn(".lufs.tmp", str(ctx.exception))
        # 现场残留：标记留在目录里，读侧从此一直回退旧 mp4。
        self.assertTrue(any(n.endswith(FC.COMMIT_MARKER_SUFFIX)
                            for n in os.listdir(self.session_dir)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
