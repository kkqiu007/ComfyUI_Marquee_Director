# -*- coding: utf-8 -*-
"""Regression tests for the v21 clip/sidecar commit protocol.

Run with ComfyUI's venv (video_io imports comfy and PyAV):
    <ComfyUI>/.venv/Scripts/python.exe tests/test_sidecar_atomic_v21.py
"""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for candidate in (os.path.dirname(os.path.dirname(PKG)), os.path.dirname(PKG), PKG):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

try:
    from ComfyUI_Marquee_Director.marquee_director import frames_cache as FC
    from ComfyUI_Marquee_Director.marquee_director import video_io as VI
except ModuleNotFoundError as exc:
    if exc.name not in ("ComfyUI_Marquee_Director", "ComfyUI_Marquee_Director.marquee_director"):
        raise
    from ComfyUI_Marquee_Director_v21.marquee_director import frames_cache as FC
    from ComfyUI_Marquee_Director_v21.marquee_director import video_io as VI


FPS = 8
FRAMES = 4
HEIGHT = 32
WIDTH = 48


def _images(seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(FRAMES, HEIGHT, WIDTH, 3, generator=generator)


def _audio(seed):
    generator = torch.Generator().manual_seed(seed)
    waveform = torch.rand(1, 1, 4096, generator=generator) * 0.2 - 0.1
    return {"waveform": waveform, "sample_rate": 32000}


def _quantized(images):
    return (images.float().clamp(0, 1) * 65535.0).round() / 65535.0


def _sidecars(path):
    return (VI._wav_path(path), VI._lufs_path(path), FC.frames_path(path))


def _assert_no_temps(test, directory):
    leftovers = [p.name for p in Path(directory).glob("*.tmp*")]
    test.assertEqual(leftovers, [], "temporary files leaked: %s" % leftovers)


class SidecarAtomicV21Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="marquee_sidecar_atomic_")
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "seg.mp4")
        self.old_frames = _images(11)
        self.new_frames = _images(29)
        self.old_audio = _audio(31)
        self.new_audio = _audio(47)
        self._save(self.old_frames, self.old_audio, -16.0)

    def _save(self, images, audio, target=-16.0):
        with mock.patch.object(VI, "_master_audio", return_value=(audio, target)):
            return VI.save_clip(self.path, images, audio, fps=FPS,
                                exact_audio=True, master_audio=True,
                                lossless_frames=True)

    def test_normal_save_commits_sidecars_before_mp4_and_remains_readable(self):
        real_replace = os.replace
        commits = []

        def record_replace(src, dst):
            commits.append(Path(dst))
            return real_replace(src, dst)

        with mock.patch.object(VI.os, "replace", side_effect=record_replace):
            self._save(self.new_frames, self.new_audio, -14.0)

        mp4_index = commits.index(Path(self.path))
        for sidecar in _sidecars(self.path):
            self.assertTrue(Path(sidecar).is_file(), sidecar)
            self.assertLess(commits.index(Path(sidecar)), mp4_index)
            self.assertTrue(FC.matches_commit(self.path, sidecar))
        self.assertEqual(VI._read_lufs_target(self.path), -14.0)
        self.assertFalse(FC.commit_pending(self.path))
        _assert_no_temps(self, self.tmp.name)

        images, audio = VI.load_clip(self.path, prefer_wav=True)
        self.assertTrue(torch.equal(images, _quantized(self.new_frames)))
        self.assertTrue(torch.allclose(audio["waveform"], self.new_audio["waveform"],
                                       atol=1e-7, rtol=0.0))
        self.assertEqual(audio["sample_rate"], self.new_audio["sample_rate"])

    def test_disabled_sidecars_are_removed_before_mp4_commit(self):
        for sidecar in _sidecars(self.path):
            self.assertTrue(Path(sidecar).is_file(), sidecar)

        real_replace = os.replace

        def checked_replace(src, dst):
            if Path(dst) == Path(self.path):
                for sidecar in _sidecars(self.path):
                    self.assertFalse(Path(sidecar).exists(),
                                     "stale sidecar survived until mp4 commit: %s" % sidecar)
            return real_replace(src, dst)

        with mock.patch.object(VI.os, "replace", side_effect=checked_replace):
            VI.save_clip(self.path, self.new_frames, None, fps=FPS,
                         exact_audio=False, master_audio=False,
                         lossless_frames=False)

        for sidecar in _sidecars(self.path):
            self.assertFalse(Path(sidecar).exists(), sidecar)
        images, audio = VI.load_clip(self.path)
        self.assertEqual(tuple(images.shape), tuple(self.new_frames.shape))
        self.assertIsNone(audio)
        _assert_no_temps(self, self.tmp.name)

    def test_sidecar_temp_failures_leave_no_partial_files(self):
        # WAV failure aborts before any commit: the old clip and its sidecars stay
        # byte-for-byte intact, while the half-written WAV temp is removed.
        with tempfile.TemporaryDirectory(prefix="marquee_wav_fail_") as directory:
            path = os.path.join(directory, "seg.mp4")
            with mock.patch.object(VI, "_master_audio",
                                   return_value=(self.old_audio, -16.0)):
                VI.save_clip(path, self.old_frames, self.old_audio, fps=FPS,
                             exact_audio=True, lossless_frames=True)
            old_mp4 = Path(path).read_bytes()
            old_sidecars = {p: Path(p).read_bytes() for p in _sidecars(path)}

            def fail_wav(tmp_path, audio):
                Path(tmp_path).write_bytes(b"half a wav")
                raise OSError("disk full while writing wav")

            with mock.patch.object(VI, "_master_audio",
                                   return_value=(self.new_audio, -14.0)), \
                    mock.patch.object(VI, "_write_wav", side_effect=fail_wav):
                with self.assertRaises(OSError):
                    VI.save_clip(path, self.new_frames, self.new_audio, fps=FPS,
                                 exact_audio=True, lossless_frames=True)
            self.assertEqual(Path(path).read_bytes(), old_mp4)
            for sidecar, payload in old_sidecars.items():
                self.assertEqual(Path(sidecar).read_bytes(), payload)
            _assert_no_temps(self, directory)

        # lufs is best-effort, as before. Its failed temp and stale committed
        # companion must disappear, while the new mp4/WAV/FFV1 remain usable.
        with tempfile.TemporaryDirectory(prefix="marquee_lufs_fail_") as directory:
            path = os.path.join(directory, "seg.mp4")
            with mock.patch.object(VI, "_master_audio",
                                   return_value=(self.old_audio, -16.0)):
                VI.save_clip(path, self.old_frames, self.old_audio, fps=FPS,
                             exact_audio=True, lossless_frames=True)

            def fail_lufs(tmp_path, target):
                Path(tmp_path).write_text("-1")
                raise OSError("disk full while writing lufs")

            with mock.patch.object(VI, "_master_audio",
                                   return_value=(self.new_audio, -14.0)), \
                    mock.patch.object(VI, "_write_lufs_temp", side_effect=fail_lufs):
                VI.save_clip(path, self.new_frames, self.new_audio, fps=FPS,
                             exact_audio=True, lossless_frames=True)
            self.assertFalse(Path(VI._lufs_path(path)).exists())
            self.assertTrue(FC.matches_commit(path, VI._wav_path(path)))
            self.assertTrue(FC.matches_commit(path, FC.frames_path(path)))
            images, _ = VI.load_clip(path, prefer_wav=True)
            self.assertTrue(torch.equal(images, _quantized(self.new_frames)))
            _assert_no_temps(self, directory)

        # FFV1 is also best-effort. A failed cache write must remove the old cache
        # before the new mp4 is published, never pair old pixels with new video.
        with tempfile.TemporaryDirectory(prefix="marquee_ffv1_fail_") as directory:
            path = os.path.join(directory, "seg.mp4")
            with mock.patch.object(VI, "_master_audio",
                                   return_value=(self.old_audio, -16.0)):
                VI.save_clip(path, self.old_frames, self.old_audio, fps=FPS,
                             exact_audio=True, lossless_frames=True)

            def fail_ffv1(clip_path, images, fps=FPS):
                tmp_path = FC.frames_path(clip_path) + ".tmp.mkv"
                Path(tmp_path).write_bytes(b"half an ffv1")
                raise OSError("disk full while writing ffv1")

            with mock.patch.object(VI, "_master_audio",
                                   return_value=(self.new_audio, -14.0)), \
                    mock.patch.object(FC, "_write_temp", side_effect=fail_ffv1):
                VI.save_clip(path, self.new_frames, self.new_audio, fps=FPS,
                             exact_audio=True, lossless_frames=True)
            self.assertFalse(Path(FC.frames_path(path)).exists())
            expected = VI.VideoFromFile(path).get_components().images
            images, _ = VI.load_clip(path, prefer_wav=True)
            self.assertTrue(torch.equal(images, expected))
            _assert_no_temps(self, directory)

    def test_interruption_before_mp4_commit_falls_back_to_old_mp4(self):
        old_mp4 = Path(self.path).read_bytes()
        expected_images = VI.VideoFromFile(self.path).get_components().images
        expected_audio = VI.read_audio(self.path)

        real_replace = os.replace

        def interrupt_mp4(src, dst):
            if Path(dst) == Path(self.path):
                raise KeyboardInterrupt("stop before mp4 commit")
            return real_replace(src, dst)

        with mock.patch.object(VI, "_master_audio",
                               return_value=(self.new_audio, -14.0)), \
                mock.patch.object(VI.os, "replace", side_effect=interrupt_mp4):
            with self.assertRaises(KeyboardInterrupt):
                VI.save_clip(self.path, self.new_frames, self.new_audio, fps=FPS,
                             exact_audio=True, lossless_frames=True)

        self.assertEqual(Path(self.path).read_bytes(), old_mp4)
        self.assertTrue(FC.commit_pending(self.path))
        for sidecar in _sidecars(self.path):
            self.assertTrue(Path(sidecar).is_file(), sidecar)
            self.assertFalse(FC.matches_commit(self.path, sidecar))
        images, audio = VI.load_clip(self.path, prefer_wav=True)
        self.assertTrue(torch.equal(images, expected_images))
        self.assertTrue(torch.allclose(audio["waveform"], expected_audio["waveform"],
                                       atol=1e-7, rtol=0.0))
        _assert_no_temps(self, self.tmp.name)

    def test_pending_marker_makes_load_and_join_ignore_sidecars(self):
        expected_images = VI.VideoFromFile(self.path).get_components().images
        expected_audio = VI.read_audio(self.path)
        Path(FC.commit_marker_path(self.path)).write_text("pending\n", encoding="ascii")
        for sidecar in _sidecars(self.path):
            self.assertFalse(FC.matches_commit(self.path, sidecar))

        images, audio = VI.load_clip(self.path, prefer_wav=True)
        self.assertTrue(torch.equal(images, expected_images))
        self.assertTrue(torch.allclose(audio["waveform"], expected_audio["waveform"],
                                       atol=1e-7, rtol=0.0))
        self.assertIsNone(VI._read_lufs_target(self.path))

        calls = []
        captured = {}
        real_read_audio = VI.read_audio

        def recording_read_audio(path):
            calls.append(Path(path))
            return real_read_audio(path)

        # join 早就不走 ``VideoFromComponents.save_to`` 了（v22 起由本包的
        # ``_save_h264`` 直接编码，短 GOP + 无 B 帧，见 video_io 顶部说明）。
        # 所以这里拦的是交给编码器的那批帧 —— 断言的对象没变：拼接读的必须是
        # mp4 的像素，而不是一条未提交的边车。
        def capture_save(path, images, audio, fps=FPS, crf=None, **kwargs):
            captured["frames"] = torch.stack(list(images), dim=0)
            captured["audio"] = audio
            Path(path).write_bytes(b"joined")

        out_path = os.path.join(self.tmp.name, "joined.mp4")
        with mock.patch.object(VI.audio_master, "ENABLED", False), \
                mock.patch.object(VI, "read_audio", side_effect=recording_read_audio), \
                mock.patch.object(VI, "_save_h264", side_effect=capture_save):
            out, count = VI.join([(self.path, 0)], out_path, fps=FPS)

        self.assertEqual(out, out_path)
        self.assertEqual(count, FRAMES)
        self.assertEqual(calls, [Path(self.path)], "join read a stale WAV sidecar")
        self.assertTrue(torch.equal(captured["frames"], expected_images))
        self.assertIsNotNone(captured["audio"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
