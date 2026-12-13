# -*- coding: utf-8 -*-
"""只读：用**包内**的 engine.dark_grid_blocking 量真实段，和一次性探针对账。

探针（probe_block_signature / probe_reencode_real）量的是「列方向 mod16 / 非网格」，
包内函数同时量横纵两个方向。这里把同一段文件整段喂进去，看两套口径是否对得上 ——
对不上就说明包内指标写错了（方向、归一化、暗部判据都可能）。
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import av
import numpy as np
import torch

ROOT = Path(r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director")
SOURCE = ROOT / "marquee_director"
DEFS = ("_percentile", "dark_grid_blocking", "dark_grid_note")
CONSTS = ("GRID_STEP", "GRID_DARK_LEVEL", "GRID_MIN_PAIRS")


def load():
    tree = ast.parse((SOURCE / "engine.py").read_text(encoding="utf-8"))
    picked = [n for n in tree.body
              if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in DEFS)
              or (isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id in CONSTS for t in n.targets))]
    ns = {name: None for name in CONSTS}
    ns.update({"math": __import__("math"), "torch": torch})
    module = ast.Module(body=picked, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "engine.py", "exec"), ns)
    return ns


def frames_of(path):
    out = []
    with av.open(str(path)) as box:
        stream = box.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in box.decode(stream):
            out.append(frame.to_ndarray(format="rgb24"))
    return np.stack(out)


def main():
    ns = load()
    for path in sys.argv[1:]:
        arr = frames_of(path)
        tensor = torch.from_numpy(arr)                      # uint8，走归一化分支
        metrics = ns["dark_grid_blocking"](tensor)
        print(json.dumps({
            "file": Path(path).name, "frames": int(arr.shape[0]),
            "size": [int(arr.shape[2]), int(arr.shape[1])],
            "metrics": metrics,
            "note": ns["dark_grid_note"](metrics),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
