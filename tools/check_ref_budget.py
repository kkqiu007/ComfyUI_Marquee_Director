# -*- coding: utf-8 -*-
"""只读验证：_ref_effective_size / _ref_budget_notes 的算术是否对上核心的真实行为。

对照物是 comfy_extras/nodes_minimax_h3.py:317-323（实测行号，2026-12-04）。
"""
import ast
import sys
from pathlib import Path

ROOT = Path(r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director")
SRC = ROOT / "marquee_director" / "director.py"
CORE = Path(r"D:/ComfyUI_windows_portable/ComfyUI/comfy_extras/nodes_minimax_h3.py")

NAMES = {"_ref_mode_text", "_ref_effective_size", "_ref_budget_notes"}
tree = ast.parse(SRC.read_text(encoding="utf-8"), filename=str(SRC))
body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
missing = NAMES - {n.name for n in body}
if missing:
    raise SystemExit("missing defs: %s" % missing)

import math

REF_SIZE_MATCH = "match"
REF_SIZE_MAX = "max"
REF_SIZE_OPTIONS = [REF_SIZE_MATCH, "512", "768", "1024", "1536", REF_SIZE_MAX]
REF_IMAGE_SHORT_EDGE = 2048
CANVAS_STRIDE = 32

ns = {"math": math, "REF_SIZE_MATCH": REF_SIZE_MATCH, "REF_SIZE_MAX": REF_SIZE_MAX,
      "REF_SIZE_OPTIONS": REF_SIZE_OPTIONS, "REF_IMAGE_SHORT_EDGE": REF_IMAGE_SHORT_EDGE,
      "CANVAS_STRIDE": CANVAS_STRIDE}
module = ast.Module(body=body, type_ignores=[])
exec(compile(ast.fix_missing_locations(module), str(SRC), "exec"), ns)


def core_effective(width, height, ref_image_size, canvas_w, canvas_h):
    """逐字复刻核心 execute 的那三行（外加 32 对齐）。"""
    w, h = width, height
    if ref_image_size == "match":
        scale = min(1.0, math.sqrt((canvas_w * canvas_h) / (w * h)))
    else:
        scale = min(1.0, 2048 / min(w, h))
    tw = max(32, round(w * scale / 32) * 32)
    th = max(32, round(h * scale / 32) * 32)
    return tw, th


CASES = [
    # (交付给 conditioning 的 (w,h), ref_image_size, 画布 (w,h))
    ((2048, 1088), "match", (480, 864)),
    ((2048, 1088), "max", (480, 864)),
    ((864, 448), "match", (480, 864)),
    ((1536, 864), "1536", (480, 864)),
    ((512, 288), "512", (480, 864)),
    ((4000, 3000), "max", (480, 864)),
    ((1024, 1024), "match", (1024, 1024)),
    ((768, 768), "MATCH", (480, 864)),        # 大小写：核心不认 -> 走短边支
    ((768, 768), 1, (480, 864)),              # 非法值（工作流错位的历史形态）
    ((448, 864), "match", (480, 864)),        # 已经是竖的
]

fails = 0
for (w, h), mode, (cw, ch) in CASES:
    settings = {"width": cw, "height": ch}
    ours = ns["_ref_effective_size"]((w, h), mode, settings)
    theirs = core_effective(w, h, mode, cw, ch)
    ok = ours == theirs
    if not ok:
        fails += 1
    print("%-6s %5dx%-5d -> 我们 %s / 核心 %s  %s"
          % (repr(mode), w, h, ours, theirs, "OK" if ok else "MISMATCH"))
    notes = ns["_ref_budget_notes"]("Picture 1", (w, h), mode, settings)
    for kind, text in notes:
        print("        [%s] %s" % (kind, text[:120].replace("\n", " ")))

print()
print("mismatches:", fails)

# 真实链路：先过本包 _fit_ref_image（只降 + 32 对齐），再过核心那一缩。
def fit(w, h, max_edge):
    scale = 1.0
    if max_edge and max(h, w) > max_edge:
        scale = float(max_edge) / float(max(h, w))
    return (max(32, int(round(w * scale / 32)) * 32),
            max(32, int(round(h * scale / 32)) * 32))

print()
print("端到端（原始 → 本包交付 → 进模型）：")
for (w, h), mode, (cw, ch) in CASES:
    settings = {"width": cw, "height": ch}
    max_edge = {"match": max(cw, ch), "max": None,
                "512": 512, "768": 768, "1024": 1024, "1536": 1536}.get(mode, max(cw, ch))
    delivered = fit(w, h, max_edge)
    eff = ns["_ref_effective_size"](delivered, mode, settings)
    print("  %-8s %5dx%-5d -> %-10s -> %s  核心对照 %s  %s"
          % (repr(mode), w, h, "%dx%d" % delivered, eff,
             core_effective(delivered[0], delivered[1], mode, cw, ch),
             "OK" if eff == core_effective(delivered[0], delivered[1], mode, cw, ch)
             else "MISMATCH"))
    for kind, text in ns["_ref_budget_notes"]("Picture 1", delivered, mode, settings):
        print("        [%s] %s" % (kind, text[:150].replace("\n", " ")))

sys.exit(1 if fails else 0)
