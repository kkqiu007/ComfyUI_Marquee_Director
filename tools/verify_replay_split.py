# -*- coding: utf-8 -*-
"""拿**真实成片素材**验一遍新的段首回放窗分家（seg_02.mp4，192 帧）。

跑法（离线，不碰 GPU，不打断在渲的段）::

    D:/ComfyUI_windows_portable/python_embeded/python.exe tools/verify_replay_split.py
"""
import ast
import sys
import types
from pathlib import Path

import av
import torch

PKG = Path(r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director")
SOURCE = PKG / "marquee_director"
VIDEO = (PKG.parent.parent / "output" / "h3_continuous" /
         "曹贼的性价比_影视级运镜_连续衔接版" / "PROJECT_NAME_FIX3" / "seg_02.mp4")

DEFS = ("_percentile", "_gain_fit", "_is_gain_step", "_block_corr",
        "lighting_stability", "lighting_stability_note",
        "lighting_replay_note")
CONSTS = ("LIGHTING_WINDOW_SECONDS", "LIGHTING_DRIFT_LUMA", "LIGHTING_DRIFT_TINT",
          "LIGHTING_SHARP_SPREAD", "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
          "LIGHTING_CUT_DELTA", "LIGHTING_CUT_MEANABS", "LIGHTING_REPLAY_D2",
          "LIGHTING_REPLAY_RATIO", "LIGHTING_REPLAY_BODY_FLOOR")


def _load(path, names, namespace):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    picked = [node for node in tree.body
              if (isinstance(node, (ast.FunctionDef, ast.ClassDef))
                  and node.name in names)
              or (isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in namespace
                          for t in node.targets))]
    got = {n.name for n in picked if hasattr(n, "name")}
    missing = set(names) - got
    if missing:
        raise AssertionError("missing defs in %s: %s" % (path, missing))
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace


def _fps():
    # 2026-12-04 那次并行重构把 common.py 拆成了 core/grid.py 等，FPS 搬了家。
    # 探针跟着两处都找一遍：找不到就炸，别拿 24 兜底 —— 兜底就等于没测。
    for rel in ("common.py", "core/grid.py"):
        path = SOURCE / rel
        if not path.exists():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "FPS":
                        return ast.literal_eval(node.value)
    raise AssertionError("no FPS in common.py / core/grid.py")


def _decode(path, limit=400):
    container = av.open(str(path))
    stream = container.streams.video[0]
    frames = []
    for frame in container.decode(stream):
        arr = frame.to_ndarray(format="rgb24")          # 已是 (H, W, 3)
        # ★ 不要再 permute：lighting_stability 要 [T,H,W,3]，(H,W,3) 直接叠就对。
        #   上一版手滑 permute(1,2,0) 把 (960,544,3) 拧成 (544,3,960)，
        #   通道当成了宽度 —— 量出来的"亮度"是横着切的，全不可信。
        frames.append(torch.from_numpy(arr))
        if len(frames) >= limit:
            break
    container.close()
    return torch.stack(frames)


def main():
    fps = _fps()
    ns = {name: None for name in CONSTS}
    ns.update({"torch": torch, "math": __import__("math"), "FPS": fps})
    _load(SOURCE / "engine.py", DEFS, ns)
    stability = ns["lighting_stability"]
    alarm = ns["lighting_stability_note"]
    explain = ns["lighting_replay_note"]

    keys = ("flicker_frames_measured", "flicker_abs_d2_mean", "flicker_abs_d2_p95",
            "flicker_share_ge_limit", "luma_drift", "luma_drift_shot",
            "tint_drift", "sharpness_spread", "hard_cuts",
            "replay_frames", "replay_abs_d2_mean", "replay_abs_d2_p95",
            "replay_vs_body_d2")
    for name in (sys.argv[1:] or ["seg_02.mp4"]):
        video = VIDEO.parent / name if not Path(name).is_absolute() else Path(name)
        images = _decode(video)
        print("decoded %s: %s @ %g fps（回放窗 = 日志 pinned 的 39 帧）\n"
              % (video.name, tuple(images.shape), fps))
        for rf in (0, 39):
            m = stability(images, fps=fps, replay_frames=rf)
            print("== replay_frames=%d ==" % rf)
            for k in keys:
                v = m.get(k)
                if isinstance(v, float):
                    v = round(v, 4)
                print("   %-24s %r" % (k, v))
            print("   ⚠ 报警句: %s" % (alarm(m) or "（None：不报警）"))
            print("   说明句  : %s\n" % (explain(m) or "（None）"))


if __name__ == "__main__":
    sys.exit(main())
