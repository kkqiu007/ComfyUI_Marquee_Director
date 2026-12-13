# -*- coding: utf-8 -*-
"""v25 回归：2026-12-02 第二轮自查修掉的、**会静默产出错东西**的路径。

每一条都对应一个"节点报成功、成片不对"的实测病灶，不是风格问题：

1. **续渲绕过花屏修复**：缓存键只指纹输入，不指纹渲染代码。三路中值解码写好之后
   续渲，旧代码烧出来的坏 ``seg_NN.mp4`` 照样命中 ——「代码改了还是花的」。
2. **小画幅裸奔**：``_decode_video`` 的分派和 ``render_segment`` 的补丁修复门查的是
   两个条件，480×640 这种画幅两边都不满足，谁也没修。
3. **黑场凭空判出复现窗口**：纯色帧的 NCC 退路在去均值**之后**取亮度，
   ``abs(0-0)`` 恒等于 1.0 = 完美一致。
4. **修脸的掩码落在背景上**：``face_rect`` 假设脸在裁切框正中，而框原点被画面
   边界钳过（贴边的脸）→ 修脸节点跑了、日志正常、脸一个字没变。
5. **修脸把特写修成另一个人**：``_denoise_for_faces`` 把 ``(x,y,bw,bh)`` 当
   ``(x0,y0,x1,y1)`` 读，脸越靠画面下方估出来越小 → denoise 越接近全强度。
6. **短段 fade 吃掉尾钉**：``head + tail > n`` 时旧写法把 tail 归零，丢掉"下一段
   开头会原样打开的那一帧"。
7. **质检异常 = 通过**：混合形状的 crops 两两相减是广播 ``ValueError``，调用方把
   异常吞在一行日志里，这段从没被质检过却按"通过"交付。
8. **一个环境变量笔误炸掉整包**：``MARQUEE_*`` 全在模块顶层求值，``int("abc")`` 在
   import 期抛错 → 整个节点包报 import failed，所有节点从菜单里消失。

跑法（不需要 ComfyUI / 模型）::

    python tests/test_v25_fixes.py
"""
import importlib
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "marquee_director"
TESTS = Path(__file__).resolve().parent
for _path in (str(ROOT), str(ROOT.parent), str(TESTS)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

try:
    import folder_paths  # noqa: F401
except ImportError:
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(ROOT)
    sys.modules["folder_paths"] = folder_paths

# 复用 v21 的离线桩（_load_defs / _node_namespace / _Session / _settings）。
FLOW = importlib.import_module("test_director_flow_v21")


class _NodeHelpers:
    """``node_helpers.conditioning_set_values`` 的离线替身（12-11，第 12 轮）。

    ``engine._reference_conditioning`` 在"参考图/参考视频"那条分支上调它（engine.py:124），
    而本套件的桩以前**没有 ``node_helpers`` 这个名字** —— 那条分支没被走到，所以 v25 一直
    是绿的，直到 v53 的别名闸学会看 ``FLOW._load_defs(...)`` 这种复用写法才现形（漏名 =
    走到就是 ``NameError``，与 v51 的 ``stepclock_mod`` 同一类）。
    不 import 真模块：``node_helpers`` 顶部带 ``import torch`` 与 ``comfy.cli_args``（它
    在导入时就解析 argv），把 ComfyUI 核心拖进离线套件正是这批桩要避免的事。
    语义照抄 node_helpers.py:9：逐条 ``(cond, ref)`` 复制 ref 再写键，``append=True`` 时
    同键**追加**而非覆盖。元数与返回形状必须与真节点一致，否则替身比真货宽松。
    """

    @staticmethod
    def conditioning_set_values(conditioning, values=None, append=False):
        out = []
        for entry in conditioning:
            ref = dict(entry[1])
            for key, val in (values or {}).items():
                if append and ref.get(key) is not None:
                    val = ref[key] + val
                ref[key] = val
            out.append((entry[0], ref))
        return out


_NODE_HELPERS = _NodeHelpers      # 桩里挂的名字仍是 node_helpers（engine.py 的真引用）

# session.py 单独装一份（不经由 nodes.py，避免拖进 ComfyUI 运行时）。
PKG = "_marquee_v25"
_pkg = sys.modules.get(PKG) or types.ModuleType(PKG)
_pkg.__path__ = [str(SOURCE)]
_pkg.__package__ = PKG
sys.modules[PKG] = _pkg
S = importlib.import_module(PKG + ".session")


def _tmp(self):
    holder = tempfile.TemporaryDirectory()
    self.addCleanup(holder.cleanup)
    return holder.name


class RenderIdentityTests(unittest.TestCase):
    """① 记录必须携带"这段是哪版渲染代码烧的"，命中前对账。"""

    def test_identity_covers_the_decode_and_encode_knobs(self):
        got = FLOW._node_namespace(FLOW._Session(_tmp(self), []))["_render_identity"]()
        for token in ("pipe:v2", "decode:3", "tiles:256/384/192",
                      "crf:10.0", "gop:24/bf:0"):
            self.assertIn(token, got, "渲染身份漏了 %s —— 改这项时旧段不会被重渲" % token)

    def test_identity_changes_when_a_knob_changes(self):
        root = _tmp(self)
        base = FLOW._node_namespace(FLOW._Session(root, []))["_render_identity"]()
        for mutate in (lambda ns: setattr(ns["video_io"], "SEGMENT_CRF", 12.0),
                       lambda ns: ns.__setitem__("DECODE_PASSES", 1),
                       lambda ns: ns.__setitem__("DECODE_TILE_SIZES", (256,))):
            ns = FLOW._node_namespace(FLOW._Session(root, []))
            mutate(ns)
            self.assertNotEqual(base, ns["_render_identity"](),
                                "这个旋钮变了却没进身份 —— 旧段会继续命中")

    def test_cached_rejects_records_without_a_render_id(self):
        """v25 之前写的记录：键对得上也不算命中（旧片子必须重烧一次）。"""
        with tempfile.TemporaryDirectory() as tmp:
            sess = S.Session.from_dir(tmp)
            Path(sess.segment_path(0)).write_bytes(b"x")
            manifest = {"segments": [{"index": 0, "key": "k0"}]}
            self.assertFalse(sess.cached(manifest, 0, "k0", needs_tail=False,
                                         render_id="pipe:v2|decode:3"))
            self.assertTrue(sess.cached(manifest, 0, "k0", needs_tail=False),
                            "不传 render_id 时必须与升级前逐比特等价")

    def test_cached_rejects_a_stale_render_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            sess = S.Session.from_dir(tmp)
            Path(sess.segment_path(0)).write_bytes(b"x")
            manifest = {"segments": [{"index": 0, "key": "k0", "render": "old"}]}
            self.assertFalse(sess.cached(manifest, 0, "k0", needs_tail=False,
                                         render_id="new"))
            manifest["segments"][0]["render"] = "new"
            self.assertTrue(sess.cached(manifest, 0, "k0", needs_tail=False,
                                        render_id="new"))

    def test_render_node_records_the_identity(self):
        sess = FLOW._Session(_tmp(self), [])
        ns = FLOW._node_namespace(sess)
        chain = {"sess_obj": sess, "index": 0, "key": None, "anchor": None,
                 "segments": []}
        ns["H3RenderSegmentNode"].execute(
            FLOW._settings(), False, "prompt", 8.0, 1.625, 0, 0, chain_state=chain)
        records, _extra = sess.saved
        self.assertEqual(records[0]["render"], ns["_render_identity"](),
                         "段记录没写渲染身份 —— 下一轮续渲无从对账")


class DecodeGateTests(unittest.TestCase):
    """② 解码分派与补丁修复门必须同源，小画幅至少被其中一道护住。"""

    def _load(self, extra=None):
        ns = {"os": os, "torch": importlib.import_module("torch"),
              "log": lambda *a, **k: None, "DECODE_PASSES": 3,
              "DECODE_TILE_SIZES": (256, 384, 192),
              "DECODE_CONSENSUS_MIN_PIXELS": 300_000}
        ns.update(extra or {})
        FLOW._load_defs(SOURCE / "engine.py",
                        {"_decode_pixels", "_consensus_applies", "_dequant_applies",
                         "_decode_video"}, ns)
        return ns

    @staticmethod
    def _vae(tile_size=256, ratio=16):
        return types.SimpleNamespace(
            device=types.SimpleNamespace(type="cuda"),
            first_stage_model=types.SimpleNamespace(vae_ratio=ratio,
                                                    tile_size=tile_size))

    def test_pixels_use_the_latent_ratio(self):
        ns = self._load()
        latent = types.SimpleNamespace(shape=(1, 24, 1, 30, 40))
        self.assertEqual(ns["_decode_pixels"](self._vae(), latent), 30 * 16 * 40 * 16)

    def test_small_canvas_skips_consensus_so_the_repair_gate_takes_it(self):
        """480×640 = 307,200 px ≤ 门槛：不走中值，那修复门就必须接管。"""
        ns = self._load()
        small = types.SimpleNamespace(shape=(1, 24, 1, 30, 38))     # 480x608
        low_load = types.SimpleNamespace(shape=(1, 24, 1, 26, 46))  # 416x736
        big = types.SimpleNamespace(shape=(1, 24, 1, 30, 54))       # 480x864
        self.assertLessEqual(ns["_decode_pixels"](self._vae(), small),
                             ns["DECODE_CONSENSUS_MIN_PIXELS"])
        self.assertFalse(ns["_consensus_applies"](self._vae(), small),
                         "小画幅被判成「已受中值保护」—— 修复门一关它就裸奔")
        self.assertTrue(ns["_consensus_applies"](self._vae(), low_load),
                        "736x416 低负载画布应启用三路解码保护")
        self.assertTrue(ns["_consensus_applies"](self._vae(), big))

    def test_gate_follows_the_knobs_not_just_resolution(self):
        ns = self._load()
        big = types.SimpleNamespace(shape=(1, 24, 1, 30, 54))
        self.assertFalse(ns["_consensus_applies"](self._vae(tile_size=None), big),
                         "这份 VAE 不按 tile 切，换 tile_size 只是重复解同一几何")
        ns["DECODE_PASSES"] = 2
        self.assertFalse(ns["_consensus_applies"](self._vae(), big))
        ns["DECODE_PASSES"] = 3
        ns["DECODE_TILE_SIZES"] = (256,)
        self.assertFalse(ns["_consensus_applies"](self._vae(), big),
                         "不足三路几何却仍判「走中值」—— 报告会说谎")

    def test_decode_video_routes_single_geometry_when_the_gate_is_off(self):
        ns = self._load({"_decode_with_attention": lambda vae, latent: "native",
                         "_decode_video_consensus": lambda vae, latent: "consensus",
                         "_decode_video_gpu_unquantized": lambda vae, latent: "dequant"})
        # ★ fixture 必须真的低于共识门槛：门槛 12-02 从 320k 降到 300k（把
        #   736x416 = 306,176 px 纳入三路保护），480x640 = 307,200 px 因此**应该**
        #   走中值 —— 本条验的是分派接线，不是门槛语义，画幅取 480x608 = 291,840 px。
        small = types.SimpleNamespace(shape=(1, 24, 1, 30, 38))
        big = types.SimpleNamespace(shape=(1, 24, 1, 30, 54))
        self.assertEqual(ns["_decode_video"](self._vae(), small), "native")
        self.assertEqual(ns["_decode_video"](self._vae(), big), "consensus")


class FlatFrameNccTests(unittest.TestCase):
    """③ 纯色帧的退路只能比亮度，不能恒等于"完美一致"。"""

    def test_only_the_luminance_gap_is_left_to_judge_with(self):
        from marquee_director import continuity as C
        black = np.zeros((8, 8), np.float32)
        white = np.ones((8, 8), np.float32)
        grey = np.full((8, 8), 0.25, np.float32)
        self.assertLess(C._frame_ncc(black, white), 0.0,
                        "黑场与白场判成一致 —— find_replay_window 会凭空认出一段回放")
        self.assertAlmostEqual(C._frame_ncc(black, black), 1.0, places=6,
                               msg="同一纯色帧仍应算一致")
        # 纯色之间只剩亮度可依据，所以必须随亮度差单调下降。
        self.assertGreater(C._frame_ncc(grey, black), C._frame_ncc(grey, white))
        # 有纹理的帧仍走真正的 NCC（不受整帧亮度偏移影响）。
        rng = np.random.RandomState(7)
        tex = rng.rand(8, 8).astype(np.float32)
        self.assertAlmostEqual(C._frame_ncc(tex, tex), 1.0, places=5)
        self.assertAlmostEqual(C._frame_ncc(tex, tex * 0.3 + 0.4), 1.0, places=5)

    def test_window_fallback_tracks_luminance(self):
        from marquee_director import continuity as C
        a = np.zeros((3, 8, 8), np.float32)
        same = float(C._window_ncc(a, np.zeros((3, 8, 8), np.float32))[0])
        diff = float(C._window_ncc(a, np.ones((3, 8, 8), np.float32))[0])
        self.assertGreater(same, diff,
                           "整窗纯色比较对亮度差毫无分辨力 —— 回放长度会被瞎判")
        self.assertLess(diff, 0.5)


class _Boxes(object):
    """ultralytics 的 ``result.boxes``：既要能 ``len()``，也要带 ``xyxy.tolist()``。"""

    def __init__(self, items):
        self._items = items
        self.xyxy = types.SimpleNamespace(tolist=lambda: list(self._items))

    def __len__(self):
        return len(self._items)


class _FakeResult(object):
    def __init__(self, boxes):
        self.boxes = _Boxes(boxes)


class _FakeDetector(object):
    def __init__(self, boxes):
        self._boxes = boxes

    def predict(self, image, conf=None, verbose=False):
        return [_FakeResult(self._boxes)]


class FaceRectProjectionTests(unittest.TestCase):
    """④ 掩码要跟着**真实脸位**走，而不是假设脸在裁切框正中。"""

    def _track(self, face_xyxy):
        import torch
        from marquee_director import face_refine as F
        frames = torch.zeros((3, 100, 200, 3))          # 3 帧同一张脸，平滑后数值不变
        pack = {"detector": "fake.pt", "confidence": 0.1, "crop_factor": 2.5,
                "select": "largest_face", "canvas_mode": "manual",
                "canvas_width": 64, "canvas_height": 64}
        with mock.patch.object(F, "load_detector",
                               return_value=_FakeDetector([list(face_xyxy)])):
            crops, transform, note = F.track_and_crop(frames, pack)
        self.assertIsNotNone(transform, note)
        self.assertEqual(tuple(crops.shape), (3, 64, 64, 3))
        return transform

    def test_centered_face_lands_on_the_face(self):
        tr = self._track((90.0, 40.0, 110.0, 60.0))
        fx, fy, fw, fh = tr["face_rect"][0]
        # 脸中心 (100,50) 在框 (75,25,50,50) 的正中 -> 画布正中。
        self.assertAlmostEqual(fx + fw / 2.0, 32.0, places=3)
        self.assertAlmostEqual(fy + fh / 2.0, 32.0, places=3)
        self.assertAlmostEqual(fw, 20.0 / 50.0 * 64.0, places=3)

    def test_edge_face_is_not_pushed_to_the_canvas_centre(self):
        tr = self._track((0.0, 40.0, 20.0, 60.0))
        fx, fy, fw, fh = tr["face_rect"][0]
        # 框原点被画面左边界钳过：脸实际贴在裁片最左侧（源 0..20 -> 画布 0..25.6）。
        self.assertAlmostEqual(fx, 0.0, places=3,
                               msg="掩码按「框正中」摆放 —— 真实脸位被挪到背景上")
        self.assertAlmostEqual(fx + fw, 20.0 / 50.0 * 64.0, places=3)
        for rect in tr["face_rect"]:
            x, y, w, h = rect
            self.assertGreaterEqual(x, 0.0)
            self.assertGreaterEqual(y, 0.0)
            self.assertLessEqual(x + w, 64.0 + 1e-3)
            self.assertLessEqual(y + h, 64.0 + 1e-3)

    def test_mask_actually_covers_the_projected_face(self):
        """端到端一句：掩码必须盖在**投影后的脸**上，而不是背景上。"""
        import torch
        from marquee_director import face_refine as F
        tr = self._track((0.0, 40.0, 20.0, 60.0))
        fx, fy, fw, fh = tr["face_rect"][0]
        mask = F.face_region_mask(64, 64, (fx, fy, fw, fh), 0, 0,
                                  "rectangle", "cpu", torch.float32)[0, 0]
        self.assertGreater(float(mask[25, 5]), 0.0, "掩码没盖到贴边的脸")
        self.assertEqual(float(mask[25, 50]), 0.0, "掩码盖到了背景上")


class FaceBoxFormatTests(unittest.TestCase):
    """⑤ 框是 (x, y, bw, bh)：脸高来自 bh，与它离画面顶部多远无关。"""

    def _pack(self, **kw):
        base = {"adaptive_denoise": True, "crop_factor": 2.5, "face_px_small": 30.0,
                "face_px_large": 120.0, "strength_small_face": 1.0,
                "strength_large_face": 0.35}
        base.update(kw)
        return base

    def test_denoise_ignores_the_box_origin(self):
        from marquee_director import face_refine as F
        # 同一张 120px 高的脸（框高 300 / crop_factor 2.5），一个贴顶、一个沉底。
        top = F._denoise_for_faces(self._pack(), {"boxes": [[100, 10, 300, 300]]})
        bottom = F._denoise_for_faces(self._pack(), {"boxes": [[100, 500, 300, 300]]})
        self.assertAlmostEqual(top, bottom, places=6,
                               msg="位置影响了 denoise —— 框格式又被读成 (x0,y0,x1,y1)")
        self.assertAlmostEqual(bottom, self._pack()["strength_large_face"], places=6)
        small = F._denoise_for_faces(self._pack(), {"boxes": [[0, 400, 75, 75]]})
        self.assertAlmostEqual(small, self._pack()["strength_small_face"], places=6)

    def test_bad_boxes_fall_back_instead_of_raising(self):
        from marquee_director import face_refine as F
        for boxes in ([], [[None, 2]], [[1, 2]], "junk", None):
            self.assertEqual(F._denoise_for_faces(self._pack(), {"boxes": boxes}), 1.0)


class FadeStitchTailTests(unittest.TestCase):
    """⑥ 段比 fade 短的时候，头尾两个钉子都得保住。"""

    def test_short_segment_keeps_the_tail_pin(self):
        import torch
        from marquee_director import face_refine as F
        n = 8
        stitched = torch.ones((n, 8, 8, 3))
        base = torch.zeros((n, 8, 8, 3))
        # fade 开得比段还长：旧写法 head=n 时把 tail 直接归零。
        out = F.fade_stitch_at_seams(stitched, base, head_frames=n, tail_frames=n)
        self.assertLess(float(out[0].max()), 0.05, "第 0 帧没钉回原图")
        self.assertLess(float(out[-1].max()), 0.05,
                        "最后一帧没钉回原图 —— 下一段开头会脸上跳一下")
        # 两头钉住不等于整段废掉：中段仍应是修脸结果。
        self.assertGreater(float(out[n // 2 - 1].min()), 0.4,
                           "对半分之后整段都被淡回原图，修脸等于没做")

    def test_oversized_fade_still_pins_both_ends(self):
        import torch
        from marquee_director import face_refine as F
        n = 4
        stitched = torch.ones((n, 8, 8, 3))
        base = torch.zeros((n, 8, 8, 3))
        out = F.fade_stitch_at_seams(stitched, base, head_frames=99, tail_frames=99)
        self.assertLess(float(out[0].max()), 0.05)
        self.assertLess(float(out[-1].max()), 0.05)
        self.assertEqual(tuple(out.shape), (n, 8, 8, 3))


class FaceQcShapeTests(unittest.TestCase):
    """⑦ 质检遇到混合形状的样本要跳过那一对，而不是炸掉整次质检。"""

    def test_mismatched_shapes_are_skipped(self):
        from marquee_director import face_qc as Q
        same = [np.zeros((16, 16, 3), np.uint8), np.full((16, 16, 3), 8, np.uint8)]
        self.assertAlmostEqual(Q._pairwise_mean_abs_diff(same), 8.0, places=4)
        mixed = [np.zeros((16, 16, 3), np.uint8), np.zeros((64, 64, 3), np.uint8)]
        self.assertEqual(Q._pairwise_mean_abs_diff(mixed), 0.0,
                         "不同形状相减会抛广播异常，调用方吞掉 = 这段从没被质检")
        self.assertEqual(Q._pairwise_mean_abs_diff([np.zeros((4, 4, 3), np.uint8)]), 0.0)
        self.assertEqual(Q._pairwise_mean_abs_diff([]), 0.0)


class EnvKnobTests(unittest.TestCase):
    """⑧ 一个环境变量写错不能把整包从菜单里抹掉。"""

    def test_env_int_survives_garbage(self):
        from marquee_director.core import env as C   # 环境变量守卫住在 core.env
        cases = {"abc": 24, "": 24, " 12\r": 12, "900": 120, None: 24}
        for raw, want in cases.items():
            with mock.patch.dict(os.environ, {"MARQUEE_T_INT": "" if raw is None else raw}):
                got = C.env_int("MARQUEE_T_INT", 24, lo=0, hi=120)
            self.assertEqual(got, want, "MARQUEE_T_INT=%r -> %r" % (raw, got))

    def test_env_float_survives_garbage(self):
        from marquee_director.core import env as C   # 同上
        for raw, want in (("fast", 10.0), ("-3", 0.0), ("7.5", 7.5), ("", 10.0)):
            with mock.patch.dict(os.environ, {"MARQUEE_T_FLT": raw}):
                self.assertEqual(C.env_float("MARQUEE_T_FLT", 10.0, lo=0.0, hi=51.0), want)

    def test_video_io_module_level_knobs_go_through_the_guard(self):
        """真正的病灶在 import 期：那几个常量必须走 env_int / env_float。"""
        src = (SOURCE / "video_io.py").read_text(encoding="utf-8")
        for name, kind in (("MARQUEE_H264_GOP", "env_int"),
                           ("MARQUEE_H264_BFRAMES", "env_int"),
                           ("MARQUEE_JOIN_CRF", "env_float"),
                           ("MARQUEE_SEAM_WELD_MS", "env_float")):
            self.assertIn('%s("%s"' % (kind, name), src,
                          "%s 还在裸 int()/float() —— 写错一次整包 import 失败" % name)

    def test_engine_decode_knobs_go_through_the_guard(self):
        src = (SOURCE / "engine.py").read_text(encoding="utf-8")
        self.assertIn('env_int("MARQUEE_VAE_DECODE_PASSES"', src)

    def test_every_env_knob_is_documented(self):
        """README 那张表是唯一声称完整的清单 —— 漏了新旋钮就让它变红。"""
        import re
        sources = "\n".join(p.read_text(encoding="utf-8") for p in SOURCE.glob("*.py"))
        knobs = set(re.findall(
            r'(?:os\.environ\.get|env_int|env_float)\(\s*"([A-Z][A-Z0-9_]+)"', sources))
        knobs |= set(re.findall(r'os\.environ\.get\(\s*\n\s*"([A-Z][A-Z0-9_]+)"', sources))
        documented = set(re.findall(r"^\| `(MARQUEE_[A-Z0-9_]+)`",
                                    (ROOT / "README.md").read_text(encoding="utf-8"), re.M))
        self.assertGreater(len(knobs), 5, "没扫到几个旋钮 —— 正则失效了")
        self.assertGreater(len(documented), 5, "README 里没有旋钮表")
        missing = sorted(knobs - documented)
        self.assertEqual(missing, [],
                         "这些 MARQUEE_* 在代码里生效、README 查不到：%s" % missing)


class ReferenceSlotTests(unittest.TestCase):
    """⑩ 参考素材的槽位空洞 / 视频与原声的配对不能靠"各自压实"。"""

    @staticmethod
    def _autogrow(values):
        """桩：ComfyUI 的 Autogrow 交回 ``{"image_0": t, "image_2": t}``。"""
        return sorted((int(str(k).rsplit("_", 1)[-1]), v)
                      for k, v in (values or {}).items() if v is not None)

    def _ns(self, seen):
        ns = {"ordered_autogrow": self._autogrow, "log": lambda *a, **k: seen.append(a)}
        FLOW._load_defs(SOURCE / "nodes.py", {"_reference_slots"}, ns)
        return ns

    def test_contiguous_slots_stay_quiet(self):
        seen = []
        ns = self._ns(seen)
        got = ns["_reference_slots"]({"image_0": "a", "image_1": "b"}, "参考图",
                                     "<Picture>")
        self.assertEqual(got, [(0, "a"), (1, "b")])
        self.assertEqual(seen, [], "连续接满时不该打扰用户（也会白重渲）")

    def test_hole_is_reported(self):
        seen = []
        ns = self._ns(seen)
        got = ns["_reference_slots"]({"image_0": "a", "image_2": "c"}, "参考图",
                                     "<Picture>")
        self.assertEqual(got, [(0, "a"), (2, "c")])
        self.assertTrue(seen, "中间空一口会让 <Picture 3> 拿错脸，却一句都没说")
        self.assertIn("2", str(seen[0]))

    def test_first_slot_missing_is_reported(self):
        seen = []
        ns = self._ns(seen)
        ns["_reference_slots"]({"image_1": "b", "image_2": "c"}, "参考图", "<Picture>")
        self.assertTrue(seen, "从第 2 口起接会让所有编号整体前移")

    def test_video_soundtrack_pairing_keeps_the_slot_number(self):
        """只接 video_2 + video_audio_2 时，键名必须仍是 2，不能压成 0。"""
        seen = {}

        def _execute(clip=None, vae=None, audio_vae=None, prompt=None, width=None,
                     height=None, length=None, ref_image_size=None, ref_images=None,
                     ref_videos=None, ref_video_audios=None, ref_audios=None):
            seen.update({"images": ref_images, "videos": ref_videos,
                         "video_audios": ref_video_audios, "audios": ref_audios})
            # 核心节点本来就返回 (positive, latent)（nodes_minimax_h3.py 的
            # MiniMaxH3ReferenceToVideo 是 OUTPUT_TYPES=("CONDITIONING","LATENT")），
            # 替身必须照抄这个元数，否则替身比真节点宽松，engine 的解包没人验。
            return "cond", "lat"

        ns = {"MiniMaxH3ReferenceToVideo": types.SimpleNamespace(execute=_execute),
              "node_helpers": _NODE_HELPERS}
        FLOW._load_defs(SOURCE / "engine.py", {"_reference_conditioning"}, ns)
        segment = {"images": ["img1"], "videos": [(1, "v1"), (2, "v2")],
                   "video_audios": [(2, "a2")], "audios": ["aud1"],
                   "prompt": "p", "length": 39}
        settings = {"clip": "c", "vae": "v", "audio_vae": "av", "width": 864,
                    "height": 480, "ref_image_size": "match"}
        ns["_reference_conditioning"](settings, segment)
        self.assertEqual(sorted(seen["videos"]), ["ref_video_1", "ref_video_2"])
        self.assertEqual(list(seen["video_audios"]), ["ref_video_audio_2"],
                         "原声压成 0 号就会挂到第一条视频上 —— 整片参考音频错一位")


class ClockFormatTests(unittest.TestCase):
    """⑨ PACK 头部的总时长不能写出 00:60。"""

    def test_subsecond_carry_promotes_the_minute(self):
        from marquee_director import prompt_pack as P
        for value, want in ((59.6, "01:00"), (59.4, "00:59"), (0, "00:00"),
                            (None, "00:00"), (-4, "00:00"), (119.9, "02:00")):
            self.assertEqual(P._fmt_mmss(value), want, "_fmt_mmss(%r)" % value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
