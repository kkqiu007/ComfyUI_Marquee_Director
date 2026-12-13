# -*- coding: utf-8 -*-
"""验收：把**上线版** engine.lighting_stability 直接跑在真实成片上。

阈值（LIGHTING_*）是在旧的"整段首尾比"口径下校准的，本轮改成了**按连续镜头**算，
所以必须重跑真实素材确认：
  ① 数字仍然对得上 tools/analyze_flicker.py 的独立测量（色温滑到 1.32、段首 |d2| 3.5）；
  ② 不再把镜头硬切当成亮度慢漂（seg_04 的 ΔY +35.9 是跨切比出来的，不是漂）；
  ③ 段首回放窗的真闪烁仍然报得出来（切点"站得住"判据不能把它当成一串硬切抹掉）。

只读：解一遍视频、算指标、打表，不改任何文件、不碰显存里的渲染任务。
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import av
import torch

ROOT = Path(r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director")
SOURCE = ROOT / "marquee_director" / "engine.py"
SESSION = Path(r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous"
               r"/曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME")

DEFS = ("_percentile", "_gain_fit", "_is_gain_step", "_block_corr",
        "lighting_stability", "lighting_stability_note")
CONSTS = ("LIGHTING_WINDOW_SECONDS", "LIGHTING_DRIFT_LUMA", "LIGHTING_DRIFT_TINT",
          "LIGHTING_SHARP_SPREAD", "LIGHTING_FLICKER_D2", "LIGHTING_FLICKER_SHARE",
          "LIGHTING_CUT_DELTA", "LIGHTING_CUT_MEANABS", "FPS")


def load_engine_metrics():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    picked = [n for n in tree.body
              if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in DEFS)
              or (isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in CONSTS for t in n.targets))]
    got = {n.name for n in picked if hasattr(n, "name")}
    missing = set(DEFS) - got
    if missing:
        raise SystemExit("engine.py 里缺定义：%s" % missing)
    ns = {"math": __import__("math"), "torch": torch}
    # FPS 不在 engine.py 的模块级字面量里，它住在 core/grid.py（engine 从那儿 import）
    # —— 单独去那一层取。★ 这里以前读的是拆分前的 `common` 模块（盘上已无此文件）
    #   了，路径不在盘上，本工具一跑就是 FileNotFoundError（2026-12-05 收拢进 tools/ 后
    #   第一次真跑才暴露；docs §21.10 第 15 条那一类）。
    grid = ast.parse((ROOT / "marquee_director" / "core" / "grid.py").read_text(
        encoding="utf-8"), filename="grid.py")
    for node in grid.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "FPS" for t in node.targets):
            ns["FPS"] = ast.literal_eval(node.value)
    exec(compile(ast.fix_missing_locations(ast.Module(body=picked, type_ignores=[])),
                 str(SOURCE), "exec"), ns)
    for name in CONSTS:
        if name not in ns:
            raise SystemExit("engine.py 里缺常量：%s" % name)
    return ns


def decode(path, as_uint8=False):
    container = av.open(str(path))
    frames = []
    for frame in container.decode(video=0):
        data = torch.from_numpy(frame.to_ndarray(format="rgb24"))
        frames.append(data if as_uint8 else data.float() / 255.0)
    container.close()
    return torch.stack(frames)


def main():
    ns = load_engine_metrics()
    targets = [SESSION / ("seg_0%d.mp4" % i) for i in range(1, 6)]
    film = sorted(SESSION.glob("*.mp4"))
    film = [p for p in film if not p.name.startswith("seg_")]
    rows = []
    for path in targets + film:
        if not path.exists():
            print("skip (missing)", path.name, flush=True)
            continue
        images = decode(path)
        metrics = ns["lighting_stability"](images, fps=24)
        note = ns["lighting_stability_note"](metrics)
        rows.append({"video": path.name, "metrics": metrics, "note": note})
        print("== %s  %d 帧" % (path.name, metrics["frames"]), flush=True)
        print("   镜头数 %d · 硬切 %s" % (metrics["shots"], metrics["hard_cuts"]))
        print("   亮度 %.1f--%.1f · 镜头内慢漂 %+.1f（%s）"
              % (metrics["luma_range"][0], metrics["luma_range"][1],
                 metrics["luma_drift"], metrics["luma_drift_shot"]))
        print("   色温 Δ(R/G) %+.2f（%s）R/G %.2f--%.2f · B/G %.2f--%.2f"
              % (metrics["tint_drift"], metrics["tint_drift_shot"],
                 metrics["tint_range"][0], metrics["tint_range"][1],
                 metrics["blue_tint_range"][0], metrics["blue_tint_range"][1]))
        print("   清晰度 p5 %.2f / p50 %.2f / p95 %.2f = %.1f 倍（%s）"
              % (metrics["sharpness_p05"], metrics["sharpness_p50"],
                 metrics["sharpness_p95"], metrics["sharpness_spread"],
                 metrics["sharpness_shot"]))
        print("   镜头内 |d2| 均值 %.3f p95 %.3f · ≥%.1f 的帧占 %.0f%%（计量 %d 帧）"
              % (metrics["flicker_abs_d2_mean"], metrics["flicker_abs_d2_p95"],
                 ns["LIGHTING_FLICKER_D2"],
                 metrics["flicker_share_ge_limit"] * 100.0,
                 metrics["flicker_frames_measured"]))
        print("   告警：%s" % (note or "（无）"), flush=True)
        del images, metrics

    # uint8 与 float 必须给同一套数字（真实调用点是 float，缓存复检可能拿到 uint8）
    seg = targets[1]
    if seg.exists():
        a = ns["lighting_stability"](decode(seg), fps=24)
        b = ns["lighting_stability"](decode(seg, as_uint8=True), fps=24)
        print("\nuint8 对照 %s：亮度 %.2f vs %.2f · 慢漂 %+.2f vs %+.2f · 清晰度倍数 %.2f vs %.2f"
              % (seg.name, a["luma_range"][1], b["luma_range"][1],
                 a["luma_drift"], b["luma_drift"],
                 a["sharpness_spread"], b["sharpness_spread"]))
        assert abs(a["luma_drift"] - b["luma_drift"]) < 1.0, "uint8 归一化没对上"

    out = Path(__file__).resolve().parent / "lighting_metric_real.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
