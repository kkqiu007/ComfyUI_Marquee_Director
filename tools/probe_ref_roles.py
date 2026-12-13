# -*- coding: utf-8 -*-
"""离线验证：剧本角色对账能不能在**真实参考图**上抓出槽 3/4 接反。

用 AST 抽出 ``_white_background_fraction`` / ``_ref_role_notes``，喂真实的四张
参考图（与正在渲的工作流同一批文件），看告警是否如预期只报槽 3。
"""
import ast
import io
import json
import re
import sys
import types
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import torch
import numpy as np
from PIL import Image

ROOT = Path(r"D:\ComfyUI_windows_portable\ComfyUI\custom_nodes\ComfyUI_Marquee_Director")
SOURCE = ROOT / "marquee_director"
INPUT = Path(r"D:\ComfyUI_windows_portable\ComfyUI\input")

WANT_FUNCS = {"_white_background_fraction", "_ref_role_notes"}
WANT_ASSIGNS = {"_WHITE_BG_SCENE_LIMIT"}


def load():
    tree = ast.parse((SOURCE / "director.py").read_text(encoding="utf-8"))
    picked = [n for n in tree.body
              if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in WANT_FUNCS)
              or (isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in WANT_ASSIGNS
                          for t in n.targets))]
    ns = {"torch": torch,
          "ref_images_mod": types.SimpleNamespace(slot_label=lambda i: "图片%d" % i)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=picked, type_ignores=[])),
                 "director.py", "exec"), ns)
    return ns


NS = load()
white = NS["_white_background_fraction"]
notes = NS["_ref_role_notes"]
LIMIT = NS["_WHITE_BG_SCENE_LIMIT"]

FILES = {
    1: "Qwen_four_view__00014.png",
    2: "Qwen_four_view__00013.png",
    3: "Qwen_four_view__00005.png",
    4: "image_sensenova_u16_t2i_00001_.png",
}
ROLES = {"1": {"subject": "1", "scene": False},
         "2": {"subject": "2", "scene": False},
         "3": {"subject": None, "scene": True},
         "4": {"subject": "3", "scene": False}}

slots = {}
print("=== 白底占比（阈值 %.2f）===" % LIMIT)
for slot, name in FILES.items():
    im = Image.open(INPUT / name).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).unsqueeze(0)
    slots[slot] = t
    frac = white(t)
    print("  槽%d %-40s %s  白底 %.3f" % (slot, name, tuple(t.shape), frac))

print()
print("=== 告警 ===")
out = notes(slots, {"ref_roles": ROLES}, labels=None)
if not out:
    print("  （无）")
for line in out:
    print("  · " + line)

print()
print("=== 反事实：把场景图换到槽 3 之后应当一条都不报 ===")
swapped = {1: slots[1], 2: slots[2], 3: slots[4], 4: slots[3]}
out2 = notes(swapped, {"ref_roles": ROLES}, labels=None)
print("  （无）" if not out2 else "  仍然报了 %d 条：%s" % (len(out2), out2))

print()
print("=== 边界：剧本没声明角色 / 没有接图 / 缺 ref_roles ===")
print("  no roles   ->", notes(slots, {}, labels=None))
print("  no slots   ->", notes({}, {"ref_roles": ROLES}, labels=None))
print("  info None  ->", notes(slots, None, labels=None))
print("  roles list ->", notes(slots, {"ref_roles": []}, labels=None))
print("  bad shape  ->", notes({1: torch.zeros(1, 4, 4, 3)}, {"ref_roles": ROLES},
                               labels=None))
print("  None image ->", notes({1: None}, {"ref_roles": ROLES}, labels=None))
