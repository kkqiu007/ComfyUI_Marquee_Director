# -*- coding: utf-8 -*-
"""v30 回归：``engine.audio_latent_report`` —— 音频 latent 只报数、不改数。

背景：成片里量到 29 处高频噪声爆（爆音；2026-12-05 实测能量压在 8--12 kHz，旧名
"近奈奎斯特"是错的），限幅器 / join / AAC 都被排除，
剩下的假设是「音频 latent 里有有限但过大的 token」。视频侧 2026-12-02 就是这个病，
而 ``_repair_latent_spikes`` 只修视频流。这个函数只负责**把量级报出来**。

这里钉死四件事：

1. **只读**：调用后输入张量一个字节都不能变（它要是顺手「修」了，日志就不可信）；
2. **正常就报正常**，并带上 absmax —— 下一轮要靠这个数校准阈值；
3. **越界要给出 token 数 / 元素数 / 位置**，且 token 口径与视频侧一致
   （一个 (h,t) 位置的全部通道算一个 token）；
4. **拿不到音频流就返回空串**，绝不能抛 —— 渲染已经跑完，诊断失败不该毁掉成片。

跑法（ComfyUI 的 python，离线）::

    python tests/test_v30_audio_latent_report.py
"""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"

ENGINE_DEFS = ("_av_streams", "audio_latent_report")
ENGINE_CONSTS = ("AUDIO_LATENT_WATCH",)


def _load(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    picked = [node for node in tree.body
              if (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                  and node.name in names)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in namespace
                          for t in node.targets))]
    missing = set(names) - {n.name for n in picked if hasattr(n, "name")}
    if missing:
        raise AssertionError("missing defs in %s: %s" % (path, missing))
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


def _engine_namespace():
    import torch
    ns = {name: None for name in ENGINE_CONSTS}
    ns.update({"torch": torch})
    _load(SOURCE / "engine.py", ENGINE_DEFS, ns)
    return ns


NS = _engine_namespace()
report = NS["audio_latent_report"]
WATCH = NS["AUDIO_LATENT_WATCH"]


class _Nested:
    """够 ``_av_streams`` 用的最小替身：只有 is_nested / unbind。"""

    is_nested = True

    def __init__(self, parts):
        self._parts = parts

    def unbind(self):
        return self._parts


def _pair(audio):
    import torch
    video = torch.zeros(1, 24, 2, 4, 4)
    return _Nested([video, audio])


class AudioLatentReport(unittest.TestCase):
    def test_watch_threshold_is_separate_from_video_limit(self):
        self.assertEqual(WATCH, 8.0)

    def test_clean_audio_reports_normal_with_absmax(self):
        import torch
        audio = torch.full((1, 32, 2, 65), 0.25)
        audio[0, 3, 1, 7] = -2.4
        note = report(_pair(audio), "一采后")
        self.assertIn("正常", note)
        self.assertIn("absmax 2.400", note)
        self.assertIn("一采后", note)
        self.assertIn("无越界", note)

    def test_clean_audio_is_not_modified(self):
        import torch
        audio = torch.rand(1, 32, 2, 16) * 2.0
        before = audio.clone()
        report(_pair(audio), "")
        self.assertTrue(torch.equal(before, audio))

    def test_single_spike_counts_one_token_and_all_channels(self):
        import torch
        audio = torch.zeros(1, 32, 2, 65)
        audio[0, :, 1, 9] = 30.0            # 32 个通道一起爆 = 一个 token
        note = report(_pair(audio), "")
        self.assertIn("越界", note)
        self.assertIn("1 个 token", note)
        self.assertIn("32 个元素", note)
        self.assertIn("h1/t9", note)
        self.assertIn("30", note)

    def test_nonfinite_is_reported(self):
        import torch
        audio = torch.zeros(1, 32, 2, 8)
        audio[0, 0, 0, 0] = float("nan")
        audio[0, 1, 0, 0] = float("inf")
        note = report(_pair(audio), "")
        self.assertIn("越界", note)
        self.assertIn("2 个非有限", note)
        self.assertIn("1 个 token", note)

    def test_watch_override(self):
        import torch
        audio = torch.zeros(1, 32, 2, 8)
        audio[0, 0, 0, 0] = 5.0
        self.assertIn("正常", report(_pair(audio), ""))
        self.assertIn("越界", report(_pair(audio), "", watch=4.0))

    def test_missing_audio_stream_returns_empty(self):
        import torch
        self.assertEqual(report(torch.zeros(1, 24, 2, 4, 4), ""), "")
        self.assertEqual(report(None, ""), "")
        self.assertEqual(report(_Nested([torch.zeros(1, 24, 2, 4, 4)]), ""), "")

    def test_empty_or_non_tensor_audio_returns_empty(self):
        import torch
        self.assertEqual(report(_pair(torch.zeros(1, 32, 2, 0)), ""), "")
        self.assertEqual(report(_pair([[1.0, 2.0]]), ""), "")

    def test_all_nonfinite_does_not_crash(self):
        import torch
        audio = torch.full((1, 32, 2, 8), float("nan"))
        note = report(_pair(audio), "")
        self.assertIn("越界", note)
        # 全部非有限时没有有限元素可取最大值，报 0（%.3g 格式，不补零）
        self.assertIn("absmax 0，", note)
        self.assertIn("512 个非有限", note)


if __name__ == "__main__":
    unittest.main(verbosity=2)
