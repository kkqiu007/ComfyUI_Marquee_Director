# -*- coding: utf-8 -*-
"""只读对照实验（第二步）：哪些 x264 参数真能压掉暗部 16px 网格台阶。

沿用 probe_encoder_grid 的干净合成源（编码前 ratio ≈ 1.00），只改 x264-params，
逐个量「编码后 mod16/非网格 相邻亮度差比值」。比值越接近 1 越好。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PY = r"D:/ComfyUI_windows_portable/python_embeded/python.exe"

CANDIDATES = [
    ("baseline", ""),
    ("aq3", "aq-mode=3"),
    ("aq3+str1.3", "aq-mode=3:aq-strength=1.3"),
    ("aq3+nodecimate", "aq-mode=3:no-dct-decimate=1"),
    ("deblock11", "deblock=1,1"),
    ("deblock22", "deblock=2,2"),
    ("deadzone6", "trellis=0:deadzone-inter=6:deadzone-intra=6"),
    ("aq3+deblock11", "aq-mode=3:deblock=1,1"),
    ("aq3+nodecimate+deblock11", "aq-mode=3:no-dct-decimate=1:deblock=1,1"),
    ("crf6-baseline", "MARKER_CRF6"),
    ("crf6+aq3", "MARKER_CRF6:aq-mode=3"),
]


def run(crf, params):
    proc = subprocess.run(
        [PY, str(HERE / "probe_encoder_grid.py"), "synthetic", str(crf), "medium", params],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return {"error": (proc.stderr or "")[-400:]}
    try:
        return json.loads(proc.stdout[proc.stdout.index("{"):proc.stdout.rindex("}") + 1])
    except Exception as exc:                        # pragma: no cover
        return {"error": "%s: %s" % (type(exc).__name__, exc)}


def main():
    rows = []
    for name, params in CANDIDATES:
        crf = 10.0
        if params.startswith("MARKER_CRF6"):
            crf = 6.0
            params = params.split(":", 1)[1] if ":" in params else ""
        res = run(crf, params)
        row = {
            "name": name, "crf": crf, "params": params,
            "ratio_median": res.get("after_ratio_median"),
            "ratio_max": res.get("after_ratio_max"),
            "delta_median": res.get("after_delta_median"),
            "error": res.get("error"),
        }
        rows.append(row)
        print("%-28s crf=%-4s median=%-8s max=%-8s delta=%s%s" % (
            name, crf, row["ratio_median"], row["ratio_max"], row["delta_median"],
            "  ERR " + row["error"] if row["error"] else ""))
        sys.stdout.flush()
    (HERE / "_x264_sweep.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
