# -*- coding: utf-8 -*-
"""把**节点自己的**光照指标喂真实成片分段，看新加的频闪归因在实拍素材上说什么。

`tools/film_qc.py` 证明的是"成片里没有曝光频闪"（粗筛 25 个事件、增益口径 0 个）。那只
说明了我这个探针；用户看到的是节点日志，所以这里跑的是**交付代码**：
``engine.lighting_stability`` + ``lighting_stability_note``（含 2026-12-05 新加的
``flicker_gain_*`` 三字段）。

不 import engine（那条链要拉起 comfy 全套），照 `cut_plan_real.py` 的老办法用 AST 把
这几个函数和常量抽出来执行 —— 这也顺带证明新增代码没有偷偷依赖 numpy。

内存：按段解码成 uint8（一段 345 帧 × 544×960×3 ≈ 539 MB），逐段算完就释放。
``lighting_stability`` 内部每 16 帧才转 float，所以峰值就是这一份 uint8。

跑法::

    D:/.../python_embeded/python.exe tools/lighting_real.py [seg_01 seg_03]
"""
import ast
import io
import json
import math
import os
import sys

import numpy as np
import torch

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
DEFS = ("_percentile", "_gain_fit", "_is_gain_step", "_block_corr", "lighting_stability",
        "lighting_stability_note", "lighting_replay_note")
CONSTS = ("LIGHTING_WINDOW_SECONDS", "LIGHTING_DRIFT_LUMA", "LIGHTING_DRIFT_TINT",
          "LIGHTING_SHARP_SPREAD", "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
          "LIGHTING_CUT_DELTA", "LIGHTING_CUT_MEANABS", "LIGHTING_REPLAY_D2",
          "LIGHTING_REPLAY_RATIO", "LIGHTING_REPLAY_BODY_FLOOR",
          "LIGHTING_GAIN_MIN", "LIGHTING_GAIN_IQR_MAX", "LIGHTING_GAIN_CORR_MIN",
          "LIGHTING_GAIN_GRID")

path = os.path.join(PROJ, "marquee_director", "engine.py")
tree = ast.parse(io.open(path, encoding="utf-8").read(), filename=path)
ns = {c: None for c in CONSTS}
ns.update({"math": math, "torch": torch})
sys.path.insert(0, PROJ)
from marquee_director.core.grid import FPS as GRID_FPS            # noqa: E402
ns["FPS"] = GRID_FPS
picked = [n for n in tree.body
          if (isinstance(n, ast.FunctionDef) and n.name in DEFS)
          or (isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id in ns for t in n.targets))]
missing = set(DEFS) - {n.name for n in picked if hasattr(n, "name")}
if missing:
    raise SystemExit("抽不到：%s" % sorted(missing))
exec(compile(ast.fix_missing_locations(ast.Module(body=picked, type_ignores=[])),
             path, "exec"), ns)


def decode_uint8(mp4):
    import av
    frames = []
    with av.open(mp4) as container:
        st = next(s for s in container.streams if s.type == "video")
        st.thread_type = "AUTO"
        for fr in container.decode(st):
            frames.append(torch.from_numpy(fr.to_ndarray(format="rgb24")))
    return torch.stack(frames)


man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
# ★ manifest 的 `handoff` 是**出向**尾巴（本段交给下一段重演的帧数，seg_05 是 0）。
#   lighting_stability 要的 `replay_frames` 是**入向**窗 —— 本段开头被钉住的那几十帧，
#   等于**上一段**的 handoff（节点自己就是这么取的：director.py:1640
#   `skip = int(prev.get("handoff") or 0)`）。原先按本段 handoff 写死，seg_01 白扣了
#   一个它根本不有的 39 帧头，seg_05 反而拿不到窗 —— 回放窗 |d2| 那行整列都是错的。
_segs = sorted(man["segments"], key=lambda r: int(r["index"]))
replay = {r["file"]: (int(_segs[i - 1].get("handoff") or 0) if i else 0)
          for i, r in enumerate(_segs)}
want = sys.argv[1:] or ["seg_%02d" % (i + 1) for i in range(len(man["segments"]))]
print("门槛：|log g|≥%.2f  块间 IQR/g≤%.2f  相关≥%.2f  网格 %d×%d  |d2|≥%.1f"
      % (ns["LIGHTING_GAIN_MIN"], ns["LIGHTING_GAIN_IQR_MAX"],
         ns["LIGHTING_GAIN_CORR_MIN"], ns["LIGHTING_GAIN_GRID"],
         ns["LIGHTING_GAIN_GRID"], ns["LIGHTING_FLICKER_D2"]))
for seg in want:
    mp4 = os.path.join(RUN, seg + ".mp4")
    if not os.path.exists(mp4):
        print("%s: 没有文件" % seg)
        continue
    images = decode_uint8(mp4)
    m = ns["lighting_stability"](images, fps=24,
                                 replay_frames=replay.get(seg + ".mp4", 0))
    del images
    print("\n==== %s  %d 帧 %dx%d" % (seg, m["frames"], 544, 960))
    print("   硬切 %d 处 @ %s" % (len(m["hard_cuts"]), m["hard_cuts"]))
    print("   段身 |d2| 均值 %.3f / p95 %.3f，≥%.1f 的帧占 %.0f%%"
          % (m["flicker_abs_d2_mean"], m["flicker_abs_d2_p95"],
             ns["LIGHTING_FLICKER_D2"], m["flicker_share_ge_limit"] * 100.0))
    print("   归因：整幅增益台阶 %d   画面在动 %d   来回翻转事件 %d"
          % (m["flicker_gain_steps"], m["flicker_motion_steps"],
             m["flicker_gain_events"]))
    if m["replay_frames"]:
        print("   回放窗 %d 帧 |d2| 均值 %.3f / p95 %.3f（段身 %.3f 的 %.1f 倍，门槛 均值≥%.1f 且 倍数≥%.1f）"
              % (m["replay_frames"], m["replay_abs_d2_mean"], m["replay_abs_d2_p95"],
                 m["flicker_abs_d2_mean"], m["replay_vs_body_d2"],
                 ns["LIGHTING_REPLAY_D2"], ns["LIGHTING_REPLAY_RATIO"]))
    else:
        print("   回放窗 0 帧（第一段没有入向窗，段身从 f0 起算）")
    note = ns["lighting_stability_note"](m)
    print("   LOG:", note or "（无告警）")
    rnote = ns["lighting_replay_note"](m)
    print("   回放窗说明:", rnote or "（无）")
