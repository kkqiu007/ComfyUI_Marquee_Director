# -*- coding: utf-8 -*-
"""逐帧量节点自己的「暗部 16px 网格台阶」，把**网格的时间抖动**单独称出来。

`dark_grid_blocking` 在渲染路径只回一段的中位/最大，读者看不到"这个台阶是不是每帧都
一样"。用户投诉的是**闪烁**，所以关键量不是比值本身，而是比值的**帧间抖动**：
如果第 t 帧 1.05、第 t+1 帧 1.75，那 16px 接缝本身在跳，就是"小方块在闪"。

判据（全部逐帧）：
  r[t]      该帧暗部 16px 边界/内部梯度比（横纵各一条，取较大的那条为 r）
  d[t]      |r[t+1] - r[t]|  网格时间抖动
  切点邻域   整帧中位绝对帧间差前 1% 分位的帧（切点/淡入淡出）—— 报"剔除切点后"的数

用法::

    python tools/grid_flicker.py <mp4> [<mp4> ...] [--grid 16] [--dark 0.20]

跑法（便携包嵌入式解释器，Git Bash）::

    PYTHONIOENCODING=utf-8 PYTHONUTF8=1 \
      D:/ComfyUI_windows_portable/python_embeded/python.exe tools/grid_flicker.py \
      "D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/.../v2/seg_01.mp4"
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astpull import pull    # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ns = pull(os.path.join(PROJ, "marquee_director", "engine.py"),
          ("dark_grid_blocking",), base={"math": math, "torch": torch})


def decode(mp4, start=0, stop=None):
    import av
    frames = []
    with av.open(mp4) as container:
        st = next(s for s in container.streams if s.type == "video")
        st.thread_type = "AUTO"
        for i, fr in enumerate(container.decode(st)):
            if i < start or (stop is not None and i >= stop):
                continue
            frames.append(torch.from_numpy(fr.to_ndarray(format="rgb24")))
    c = torch.stack(frames)
    return c, start


def per_frame(images, grid, dark):
    """逐帧调用出厂函数：返回 (rx, ry) 两条序列。"""
    rx, ry = [], []
    for i in range(images.shape[0]):
        m = ns["dark_grid_blocking"](images[i:i + 1], grid=grid, dark=dark)
        rx.append(m["x_median"] if m else float("nan"))
        ry.append(m["y_median"] if m else float("nan"))
    return torch.tensor(rx), torch.tensor(ry)


def cut_frames(images, frac=0.01):
    """整帧平均绝对帧间差最大的前 frac 比例帧 —— 切点/淡变，网格抖动的已知假阳性来源。"""
    y = images.float()[..., :3]
    y = (0.299 * y[..., 0] + 0.587 * y[..., 1] + 0.114 * y[..., 2])
    d = (y[1:] - y[:-1]).abs().mean((1, 2))
    k = max(1, int(len(d) * frac))
    idx = torch.argsort(d, descending=True)[:k]
    return set((idx + 1).tolist()), d


def stats(name, images, grid, dark):
    rx, ry = per_frame(images, grid, dark)
    r = torch.maximum(rx, ry)
    cuts, dsw = cut_frames(images)
    ok = torch.isfinite(r)
    near = set()
    for f in cuts:
        near.update(range(max(0, f - 2), min(len(r), f + 3)))
    keep = ok & torch.tensor([i not in near for i in range(len(r))])
    j = (r[1:] - r[:-1]).abs()
    valid = keep[1:] & keep[:-1]
    jj = torch.where(valid, j, torch.full_like(j, float("nan")))
    print("== %s  (%d 帧, 网格 %dpx, 暗部 <%.2f)" % (name, images.shape[0], grid, dark))
    print("   比值 r=max(横,纵): 中位 %.3f  p10 %.3f  p90 %.3f  最大 %.3f  最小 %.3f"
          % (r[keep].median(), r[keep].quantile(0.10), r[keep].quantile(0.90),
             r[keep].max(), r[keep].min()))
    print("   横 %.3f / 纵 %.3f（中位）" % (rx[keep].median(), ry[keep].median()))
    print("   ★ 时间抖动 |Δr|: 中位 %.3f  p90 %.3f  最大 %.3f   （剔除切点±2 后）"
          % (torch.nanmedian(jj), torch.nanquantile(jj, 0.90), float(jj.nan_to_num(float("-inf")).max())))
    print("   含切点在内 |Δr|: 中位 %.3f  p90 %.3f  最大 %.3f"
          % (j.median(), j.quantile(0.90), j.max()))
    hi = int((r > 1.45).sum())
    print("   r>1.45 的帧: %d 个 (%.1f%%)；r>1.75: %d 个"
          % (hi, 100.0 * hi / len(r), int((r > 1.75).sum())))
    order = torch.argsort(torch.nan_to_num(jj, nan=-1.0), descending=True)[:8]
    print("   抖动最大的帧:", [int(i) + 1 for i in order.tolist()])
    return r


def worst_dark_crop(img, size=128):
    """本帧里**最暗**的 ``size×size`` 窗口左上角 —— 网格只在暗部看得见，别随机取。"""
    y = img.float()[..., :3]
    y = 0.299 * y[..., 0] + 0.587 * y[..., 1] + 0.114 * y[..., 2]
    H, W = y.shape
    if H < size or W < size:
        return 0, 0
    s = torch.nn.functional.avg_pool2d(y[None, None], size, size)[0, 0]   # 步长=size → 块对齐
    i = int(torch.argmin(s))
    return (i // s.shape[1]) * size, (i % s.shape[1]) * size


def dump_frame(path, images, idx, r, out_dir, zoom=4, wide=480):
    """上=整帧缩略，下=同帧最暗处的放大块（放大到能数清 16px 台阶）。"""
    import os
    from PIL import Image
    os.makedirs(out_dir, exist_ok=True)
    fr = images[idx].numpy()
    H, W = fr.shape[:2]
    y0, x0 = worst_dark_crop(images[idx])
    thumb = Image.fromarray(fr).resize((wide, max(1, int(H * wide / W))), Image.LANCZOS)
    crop = Image.fromarray(fr[y0:y0 + min(160, H - y0), x0:x0 + min(200, W - x0)])
    crop = crop.resize((crop.width * zoom, crop.height * zoom), Image.NEAREST)
    canvas = Image.new("RGB", (max(thumb.width, crop.width), thumb.height + crop.height + 6),
                       (255, 0, 0))
    canvas.paste(thumb, (0, 0))
    canvas.paste(crop, (0, thumb.height + 6))
    tag = "%s_%s" % (os.path.basename(os.path.dirname(path)), os.path.splitext(
        os.path.basename(path))[0])
    p = os.path.join(out_dir, "%s_f%03d_r%.2f.png" % (tag, idx, float(r[idx])))
    canvas.save(p)
    return p, (y0, x0)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    grid = 16
    dark = 0.20
    dump = 0
    out_dir = "bf12"
    for a in sys.argv[1:]:
        if a.startswith("--grid"):
            grid = int(a.split("=")[1]) if "=" in a else grid
        if a.startswith("--dark"):
            dark = float(a.split("=")[1])
        if a.startswith("--dump"):
            dump = int(a.split("=")[1]) if "=" in a else 6
        if a.startswith("--out"):
            out_dir = a.split("=")[1] if "=" in a else out_dir
    for p in args:
        im, off = decode(p)
        r = stats(os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p),
                  im, grid, dark)
        if dump:
            order = [int(i) for i in torch.argsort(
                torch.nan_to_num(r, nan=-1.0), descending=True)[:dump].tolist()]
            print("   网格最重的帧（上=整帧 下=该帧最暗处 ×4 放大）:")
            for i in order:
                path, where = dump_frame(p, im, i, r, out_dir)
                print("     %s  暗窗 @%s" % (path, where))
