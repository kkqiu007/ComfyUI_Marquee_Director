# -*- coding: utf-8 -*-
"""离线验证 ``smooth_dark_grid_lattice``：真的把暗部 16px 台阶压下去了吗？动到块内了吗？

出厂判据是**逐帧量**才看得见闪烁的（`tools/grid_flicker.py` 那套），所以这里同样从 mp4
解帧、喂给压制函数、再用同一个 `dark_grid_blocking` 量前后。刻意量两份：

* **合成**：已知形状的网格（每 16 列一个台阶）—— 用来钉"压得下去"和"只动边界像素"；
* **实拍**：真段解码帧 —— 合成太听话，真实画面里台阶和内容边缘混在一起，
  只有它能量出"有没有顺手把内容边缘抹平"。

跑法（ComfyUI 的内嵌解释器，离线，不需要 GPU）::

    python tools/grid_deblock_probe.py <video.mp4> [...] --frames 40 --out bf6
"""
import argparse
import json
import math
import os
import sys

import av
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astpull import pull  # noqa: E402

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "marquee_director", "engine.py")


def _env_int(name, default, lo=None, hi=None):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _env_float(name, default, lo=None, hi=None):
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        return default


def load_ns():
    return pull(ENGINE,
                ("dark_grid_blocking", "dark_grid_note", "grid_ratio_jitter",
                 "smooth_dark_grid_lattice", "_grid_boundary_parts",
                 "_grid_lattice_weights"),
                base={"torch": torch, "math": math,
                      "env_int": _env_int, "env_float": _env_float,
                      "log": lambda *a: None})


def frames_from(path, count):
    ctn = av.open(path)
    st = ctn.streams.video[0]
    buf = []
    for fr in ctn.decode(st):
        buf.append(torch.from_numpy(fr.to_ndarray(format="rgb24")).float() / 255.0)
        if len(buf) >= count:
            break
    ctn.close()
    return torch.stack(buf)


def synth_grid(ns, frames=24, height=544, width=960, step=0.012):
    """暗部平滑底 + 每 16 列一个台阶 —— 和 tests/test_v28_grid_blocking 同一个形状。"""
    gen = torch.Generator().manual_seed(11)
    y = torch.linspace(0.05, 0.17, height).view(1, height, 1, 1)
    x = torch.linspace(-0.01, 0.01, width).view(1, 1, width, 1)
    base = (y + x).expand(frames, height, width, 1).clone()
    noise = torch.randn((frames, height, width, 1), generator=gen) * 0.004
    img = (base + noise).clamp(0.02, 0.19).repeat(1, 1, 1, 3)
    cols = torch.arange(width)
    return img + (((cols % 16) == 0).to(img.dtype) * step).view(1, 1, width, 1)


def synth_edge(frames=12, height=544, width=960, cut=470):
    """暗部 + 一条硬内容边缘（左 0.05、右 0.16）。``cut`` 决定它在不在 16 的倍数上。

    ``cut=480`` 是最狠的情形：真台阶**正好**压在网格线上，判据看到的 step / 平段电位差
    全都来自内容 —— 这时 ``content`` 项必须把权重扣光，否则压制就是在抹真实边缘。
    """
    img = torch.full((frames, height, width, 3), 0.05)
    img[:, :, cut:] = 0.16
    gen = torch.Generator().manual_seed(5)
    return (img + torch.randn(img.shape, generator=gen) * 0.004).clamp(0.0, 1.0)


def report(tag, before, after):
    print("  %-10s 横 %.3f→%.3f  纵 %.3f→%.3f  峰 %.3f→%.3f  |Δr| %.4f→%.4f  越线 %.1f%%→%.1f%%"
          % (tag,
             before["x_median"], (after or before)["x_median"],
             before["y_median"], (after or before)["y_median"],
             before["max"], (after or before)["max"],
             (ns_jit(before) or {}).get("median", -1), (ns_jit(after) or {}).get("median", -1),
             100 * (ns_jit(before) or {}).get("share_over", -1),
             100 * (ns_jit(after) or {}).get("share_over", -1)))


_JIT_NS = {}


def ns_jit(metrics):
    if not metrics:
        return None
    return _JIT_NS["grid_ratio_jitter"](metrics)


def interior_check(src, out, grid=16):
    """块**内部**（去掉每条边界左右各一个像素）必须一个像素都没动。"""
    H, W = src.shape[1], src.shape[2]
    keep = torch.ones(W, dtype=torch.bool)
    idx = torch.arange(1, W // grid) * grid
    keep[idx - 1] = False
    keep[idx] = False
    kh = torch.ones(H, dtype=torch.bool)
    idy = torch.arange(1, H // grid) * grid
    kh[idy - 1] = False
    kh[idy] = False
    a = src[:, kh][:, :, keep]
    b = out[:, kh][:, :, keep]
    return float((a - b).abs().max())


def dump_pair(src, out, row, col, out_dir, name, zoom=6):
    from PIL import Image
    y0, x0 = row * 16, col * 16
    h = min(src.shape[1] - y0, 96)
    w = min(src.shape[2] - x0, 160)
    a = np.clip(src[0, y0:y0 + h, x0:x0 + w].numpy() * 255, 0, 255).astype("uint8")
    b = np.clip(out[0, y0:y0 + h, x0:x0 + w].numpy() * 255, 0, 255).astype("uint8")
    ia = Image.fromarray(a).resize((w * zoom, h * zoom), Image.NEAREST)
    ib = Image.fromarray(b).resize((w * zoom, h * zoom), Image.NEAREST)
    ia = ia.point(lambda v: min(255, int(v * 255 / max(1, (a.max())))))
    ib = ib.point(lambda v: min(255, int(v * 255 / max(1, (b.max())))))
    canvas = Image.new("RGB", (w * zoom, h * zoom * 2 + 6), (255, 0, 0))
    canvas.paste(ia, (0, 0))
    canvas.paste(ib, (0, h * zoom + 6))
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, name)
    canvas.save(p)
    return p


def variant_apply(ns, img, mode, strength=0.7, grid=16, plateau=4, dark=0.20,
                  max_shift=0.06):
    """同一套写入逻辑，只换**权重公式** —— 用来选判据，不是出厂路径。

    出厂走 :func:`engine.smooth_dark_grid_lattice`。这里把 ``relief`` 的三种扣法、以及
    完全不扣（``plain``，等价于 h264 环路 deblock 的做法）摆在一起量，是因为真实暗部
    有颗粒：逐边界"这块台阶是不是白给的"在合成图上成立，在实拍上会把权重压到 0。
    """
    torch_ = torch
    out = img.clone()
    luma = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    mean_w = []
    for dim in (2, 1):
        l_px, r_px, m_l, m_r, s_l, s_r = ns["_grid_boundary_parts"](luma, dim, grid, plateau)
        step = (r_px - l_px).abs()
        content = (m_r - m_l).abs()
        spread = torch_.maximum(s_l, s_r)
        gate = ((l_px < dark) & (r_px < dark)).to(step.dtype)
        if mode == "plain":
            w = gate
        elif mode == "sqrt":
            w = gate.sqrt()
        elif mode == "relief":
            relief = (step - content - spread).clamp(min=0.0)
            w = gate * (relief / (step + 1e-6)).clamp(max=1.0)
        elif mode == "relief_nospread":
            relief = (step - content).clamp(min=0.0)
            w = gate * (relief / (step + 1e-6)).clamp(max=1.0)
        elif mode == "relief_half":
            relief = (step - content - 0.5 * spread).clamp(min=0.0)
            w = gate * (relief / (step + 1e-6)).clamp(max=1.0)
        elif mode == "level":
            # 扣内容，但**不除以 step**：位移 = w*(px-lvl)，w 直接是"台阶里有多少是白给的"
            w = gate * (step - content - spread).clamp(min=0.0) / max(step.mean(), 1e-6)
        else:
            raise SystemExit("unknown mode %r" % mode)
        wp = torch_.cat([w[:1], w, w[-1:]])
        w = ((wp[:-2] + wp[1:-1] + wp[2:]) / 3.0) * strength
        n = int(out.shape[dim]) // grid
        pos = torch_.arange(1, n) * grid
        mean_w.append(float(w.mean()))
        for start in range(0, int(out.shape[0]), 16):
            seg = out[start:start + 16]
            wl = w[start:start + 16].clamp(max=1.0)
            lp, rp, ml, mr, _, _ = ns["_grid_boundary_parts"](seg, dim, grid, plateau)
            for p, px, lv in ((pos - 1, lp, ml), (pos, rp, mr)):
                idx = [slice(None)] * seg.ndim
                idx[dim] = p
                delta = (wl.unsqueeze(-1) * (px - lv)).clamp(-max_shift, max_shift)
                seg[tuple(idx)] = (seg[tuple(idx)] - delta).clamp(0.0, 1.0)
    return out, mean_w


def ab(tag, ns, img, modes, strengths):
    """同一份像素、不同权重公式，摆在一张表里看。"""
    base = ns["dark_grid_blocking"](img, series=True)
    jb = ns["grid_ratio_jitter"](base)
    print("  [%s] 原始 横 %.3f 纵 %.3f 峰 %.3f |Δr| %.4f 越线 %.0f%%"
          % (tag, base["x_median"], base["y_median"], base["max"],
             jb["median"], 100 * jb["share_over"]))
    for mode in modes:
        for s in strengths:
            out, mw = variant_apply(ns, img, mode, strength=s)
            aft = ns["dark_grid_blocking"](out, series=True)
            ja = ns["grid_ratio_jitter"](aft)
            print("    %-15s s=%.2f  横 %.3f 纵 %.3f 峰 %.3f |Δr| %.4f 越线 %.0f%%  "
                  "均权 %.2f  最大位移 %.4f 块内 %.6f"
                  % (mode, s, aft["x_median"], aft["y_median"], aft["max"],
                     ja["median"], 100 * ja["share_over"], max(mw),
                     float((img - out).abs().max()), interior_check(img, out)))
    return base


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--out", default="bf6")
    ap.add_argument("--modes", default="plain,sqrt,relief,relief_nospread,relief_half")
    a = ap.parse_args()
    ns = load_ns()
    _JIT_NS.update(ns)
    modes = [m for m in a.modes.split(",") if m]

    os.makedirs(a.out, exist_ok=True)
    print("== 合成网格（每 16 列 +0.012，块内高斯颗粒 σ=0.004）")
    ab("synth-grid", ns, synth_grid(ns), modes, (0.7,))
    print("== 合成内容边缘 cut=480（真台阶正好压在网格线上，最容易被误伤）")
    ab("synth-cut480", ns, synth_edge(cut=480), modes, (0.7,))
    print("== 合成内容边缘 cut=470（真台阶不在网格线上）")
    ab("synth-cut470", ns, synth_edge(cut=470), modes, (0.7,))

    for v in a.videos:
        stem = os.path.splitext(os.path.basename(v))[0]
        print("== 实拍 %s" % v)
        fr = frames_from(v, a.frames)
        base = ab(os.path.basename(os.path.dirname(v)) + "/" + stem, ns, fr, modes, (0.7,))
        # 出厂函数（relief 版）在实拍上的整段数字，附一张前后对照图
        out2, info2 = ns["smooth_dark_grid_lattice"](fr)
        print("  出厂函数: applied=%s %s" % (info2["applied"], info2.get("note")))
        if info2["applied"]:
            p = dump_pair(fr, out2, 20, 20, a.out, "%s_%s_pair.png"
                          % (os.path.basename(os.path.dirname(v)), stem))
            print("  对照图（上=前 下=后）: %s" % p)
        json.dump({"video": os.path.abspath(v), "frames": int(fr.shape[0]),
                   "before": {k: val for k, val in base.items() if not k.endswith("series")},
                   "shipped": {"applied": info2["applied"], "reason": info2["reason"],
                               "note": info2["note"],
                               "after": {k: val for k, val in (info2["after"] or {}).items()
                                         if not k.endswith("series")}}},
                  open(os.path.join(a.out, "%s_%s_deblock.json"
                                    % (os.path.basename(os.path.dirname(v)), stem)), "w"),
                  ensure_ascii=False, indent=1)

