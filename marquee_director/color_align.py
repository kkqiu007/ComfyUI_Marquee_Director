# -*- coding: utf-8 -*-
"""LAB 色度逐段对齐（P0 · 借鉴「真·上下文无缝无色差长视频」的 ColorTransfer）。

本模块补足本机 ``stabilize`` 的一个真实缺口：

* ``stabilize``（``video_io.drift_profile``）是**逐通道 RGB gain**，把长链缓慢
  漂移压平到首段水平 —— 它只能按 R/G/B 缩放，搬不动色度对立方向（偏绿 / 偏品红
  / 偏黄）的偏移，且只对齐到首段；
* 本模块是 **CIELAB 的 a*/b* 色度对齐**，把第 N 段开头对齐到第 N-1 段末尾的
  色度水平（参考工作流 ``ColorTransfer(mkl_lab, target_frame, 0.75)`` 的
  target_frame），专治接缝两侧的色温 / 色度跳变。

设计取舍（都是刻意的，避免和 ``stabilize`` 打架）：

1. **只搬 a*/b*，不碰 L***。亮度交给 ``stabilize`` 的 gain，这里绝不二次调亮度，
   所以两者可叠加且互不覆盖；单独开 ``lab_align`` 也不改变画面明暗。
2. **只搬均值偏移，不搬标准差**。Reinhard 全量 mean/std 迁移会改帧内对比度与
   饱和度，在 H3 成片上容易引入色块；mean-only 是最保守的偏色对齐，保对比度。
3. **每段一个常数偏移**，不做逐帧跟随。逐帧 ``(target - 本帧)`` 会把段内真实的
   色彩变化（日落、灯光切换）当成偏色抹掉；段内常数只搬「这段相对上一段尾帧
   偏了多少」，段内演进原样保留。
4. **锚点是累积的**：第 i 段对齐到第 i-1 段**已经校正后**的尾帧水平，所以整条链
   收敛到第 1 段的色度，而不是每段只吃掉 25% 残差后继续往下漂。强度 <1 时
   残差按 ``0.75^n`` 衰减。
5. **偏移在接缝处是硬跳变，这是对的**：源素材在切点本来就有台阶，偏移正好把它
   抵消掉；跨切点做平滑等于把一半的跳变又放回来。
6. **淡变帧豁免**：整帧平均 L* 低于 ``FADE_LUMA_FLOOR`` 的帧按亮度比例缩放偏移
   （淡到全黑时色度没有意义，硬搬会把残影染上颜色），与 ``drift_profile`` 的
   ``_fade_weight`` 同一类处置。
7. **默认关（强度 0）**，零成本；全程 CPU、纯 torch，不依赖 cv2、不烧显存。

内存口径（本机实测出来的约束，不是洁癖）
------------------------------------------
逐帧色度统计**必须**分块 + 像素抽样：``rgb_to_lab`` 每像素要多吃约 102 B 的提交
额度（本机实测，见 ``tests/test_p0_sigma_and_lab.py``），整段 230 帧 768x1344 一次
算完要 ~27 GB 同时驻留 —— 正好是本机 12-20 记过的 ``os error 1455``（页面文件太小）
那一类死法。抽样后单段的峰值降到几十 MB。
"""

from __future__ import annotations

import torch

from .core.log import log, warn

# sRGB(D65) -> XYZ -> CIELAB 的标准矩阵与白点。
_RGB_TO_XYZ = torch.tensor([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=torch.float32)
_XYZ_TO_RGB = torch.tensor([
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
], dtype=torch.float32)
_D65 = torch.tensor([0.95047, 1.00000, 1.08883], dtype=torch.float32)
_DELTA = 6.0 / 29.0
_DELTA3 = _DELTA ** 3
_DELTA_DENOM = 3.0 * (_DELTA ** 2)

#: 单帧色度偏移的钳位上限（LAB a*/b* 单位）。真实偏色是小量，钳位防止某一段
#: 整体跑偏时把整段拉出可辨识的色阶台阶。
CHROMA_CLAMP = 12.0
#: 色度均值按每 ``CHROMA_STRIDE`` 行/列取一个像素就够稳（搬的是均值，不是细节）。
CHROMA_STRIDE = 3
#: 一次算多少帧，决定统计阶段的峰值内存。
CHROMA_CHUNK = 24
#: 段首 / 段尾各取几帧算锚点。太少会被单帧转场拖走，太多会把段内真实的色彩
#: 变化算进锚点里。
EDGE_FRAMES = 8
#: 整帧平均 L* 低于这个值就当它还在淡入淡出里。
FADE_LUMA_FLOOR = 8.0
#: 偏移小于这个量就当没校（LAB 单位，肉眼完全看不出来），省掉整帧往返转换。
CHROMA_EPS = 1e-3


def _lab_f(t):
    return torch.where(t > _DELTA3, torch.pow(t.clamp_min(1e-12), 1.0 / 3.0),
                       t / _DELTA_DENOM + 4.0 / 29.0)


def _lab_finv(w):
    w3 = w.pow(3)
    return torch.where(w3 > _DELTA3, w3, _DELTA_DENOM * (w - 4.0 / 29.0))


def rgb_to_lab(images):
    """[..., 3] float [0,1] sRGB -> [..., 3] float CIELAB (L* 0..100, a*/b* ~ -128..127)。"""
    orig_shape = images.shape
    rgb = images.float().reshape(-1, 3).clamp(0.0, 1.0)
    linear = torch.where(rgb <= 0.04045, rgb / 12.92,
                         ((rgb + 0.055) / 1.055).pow(2.4))
    xyz = (linear @ _RGB_TO_XYZ.T) / _D65
    fx, fy, fz = _lab_f(xyz[:, 0]), _lab_f(xyz[:, 1]), _lab_f(xyz[:, 2])
    lab = torch.stack([116.0 * fy - 16.0,
                       500.0 * (fx - fy),
                       200.0 * (fy - fz)], dim=-1)
    return lab.reshape(*orig_shape)


def lab_to_rgb(lab):
    """[..., 3] float CIELAB -> [..., 3] float [0,1] sRGB。"""
    orig_shape = lab.shape
    l = lab.reshape(-1, 3)
    fy = (l[:, 0] + 16.0) / 116.0
    fx = fy + l[:, 1] / 500.0
    fz = fy - l[:, 2] / 200.0
    xyz = torch.stack([_lab_finv(fx) * _D65[0],
                       _lab_finv(fy) * _D65[1],
                       _lab_finv(fz) * _D65[2]], dim=-1)
    linear = (xyz @ _XYZ_TO_RGB.T).clamp(0.0, 1.0)
    rgb = torch.where(linear <= 0.0031308, linear * 12.92,
                      1.055 * linear.pow(1.0 / 2.4) - 0.055)
    return rgb.clamp(0.0, 1.0).reshape(*orig_shape)


def apply_chroma_offset(frame, offset):
    """单帧 [H,W,3] float [0,1] 加 ``offset=[da, db]`` 的 a*/b* 偏移。

    L* 原样保留，因此明暗不变；往返用 float32，输出 clamp 回 [0,1]。
    """
    da, db = float(offset[0]), float(offset[1])
    if abs(da) < CHROMA_EPS and abs(db) < CHROMA_EPS:
        return frame
    lab = rgb_to_lab(frame)
    lab[..., 1] = lab[..., 1] + da
    lab[..., 2] = lab[..., 2] + db
    return lab_to_rgb(lab).to(frame.dtype)


def _images_only(loaded):
    """``video_io.load_clip`` 给的是 ``(IMAGE, AUDIO)``；也接受裸 IMAGE。

    ★ 这里必须认元组：12-23 第一版直接把 ``loader=load_clip`` 接进去，拿到的是
      元组，形状判据当场返回 None —— ``lab_align`` 拉到 0.75 也一帧都没校，
      报告里只留一个空串。离线桩给的是裸张量，所以测试全绿而生产静默失效。
    """
    if isinstance(loaded, (tuple, list)) and loaded:
        loaded = loaded[0]
    return loaded


def _segment_chroma(images, skip, gains=None, base=0):
    """该段可见帧的逐帧 (a*, b* 均值, L* 均值)。分块 + 抽样，峰值内存在 MB 级。

    ``gains``（``drift_profile`` 的逐帧 RGB gain）在这里就乘上去：亮度稳定本身
    会顺带搬色度，偏移必须按**实际要写出去的那些帧**估计，否则两个校正会互相
    打架（一个按原帧算、一个按改过的帧写）。
    """
    skip = max(0, int(skip))
    n = max(0, int(images.shape[0]) - skip)
    if n < 1:
        return torch.zeros((0, 2), dtype=torch.float32), torch.zeros(0)
    px = images[skip:skip + n, ::CHROMA_STRIDE, ::CHROMA_STRIDE, :]
    chroma = torch.empty((n, 2), dtype=torch.float32)
    luma = torch.empty((n,), dtype=torch.float32)
    for i0 in range(0, n, CHROMA_CHUNK):
        cnt = min(CHROMA_CHUNK, n - i0)
        batch = px[i0:i0 + cnt]
        if gains is not None and base + i0 < int(gains.shape[0]):
            g = gains[base + i0:base + i0 + cnt].to(torch.float32)
            g = g.reshape(cnt, 1, 1, int(g.shape[-1]))
            batch = (batch * g).clamp(0.0, 1.0)
        flat = batch.reshape(-1, 3).float()
        lab = rgb_to_lab(flat).reshape(cnt, -1, 3)
        chroma[i0:i0 + cnt] = lab[..., 1:3].mean(dim=1)
        luma[i0:i0 + cnt] = lab[..., 0].mean(dim=1)
        del batch, flat, lab
    return chroma, luma


def _edge_level(chroma, luma, count, tail=False):
    """段首（或段尾）``count`` 个**非淡变帧**的色度中位；整段都在淡变就退回前 count 帧。

    淡入淡出的帧不能定锚点 —— 12-21/12-22 那次「段首淡入把全片压暗」的教训
    （``_drift_anchor``）在这里是同一类毛病，只是表现在色度上。
    """
    n = int(chroma.shape[0])
    count = max(1, min(int(count), n))
    idx = list(range(n - 1, -1, -1)) if tail else list(range(n))
    picked = [i for i in idx if float(luma[i]) >= FADE_LUMA_FLOOR][:count]
    if not picked:
        picked = idx[:count]
    return chroma[torch.tensor(picked, dtype=torch.long)].median(dim=0).values


def lab_chroma_profile(parts, strength, loader=None, gains=None,
                       tail_frames=EDGE_FRAMES, clamp=CHROMA_CLAMP,
                       stats=None):
    """逐帧 a*/b* 偏移表 ``[frames, 2]``；无需校正时返回 None。

    ``parts`` 是 ``[(path, skip_frames), ...]``（与 ``video_io.join`` 同口径，
    必须传**校准过裁切点之后**的那份，否则锚点算在被丢掉的回放帧上）。
    ``loader(path)`` 接受 ``load_clip`` 的 ``(IMAGE, AUDIO)`` 或裸 IMAGE。
    ``gains`` 是 ``drift_profile`` 的逐帧 RGB gain（开着亮度稳定时传进来）。
    第 0 段不校正；第 i 段的目标 = 第 i-1 段校正后的尾帧色度水平。
    ``stats`` 传字典就地把每段读数写进去，给成片报告用。
    """
    strength = float(strength or 0.0)
    if strength <= 0.0 or not parts or loader is None:
        return None

    seg_chroma = []
    seg_luma = []
    seg_counts = []
    base = 0
    for path, skip in parts:
        images = _images_only(loader(path))
        if getattr(images, "shape", None) is None or int(images.ndim) != 4:
            warn("lab 色度对齐没跑成：%s 读不出帧张量（拿到 %s）",
                 str(path).replace("\\", "/").rsplit("/", 1)[-1],
                 type(images).__name__)
            return None
        chroma, luma = _segment_chroma(images, skip, gains=gains, base=base)
        del images
        seg_chroma.append(chroma)
        seg_luma.append(luma)
        seg_counts.append(int(chroma.shape[0]))
        base += int(chroma.shape[0])

    total = base
    if total < 3:
        return None

    offsets = torch.zeros((total, 2), dtype=torch.float32)
    cursor = 0
    anchor = None          # 上一段**校正后**的尾帧色度水平
    clamped = 0
    faded = 0
    per_seg = []
    for i, chroma in enumerate(seg_chroma):
        count = seg_counts[i]
        if count <= 0:
            continue
        luma = seg_luma[i]
        if anchor is None:
            # 首段是全链的色度基准，自己不校正。
            anchor = _edge_level(chroma, luma, tail_frames, tail=True)
            per_seg.append("1:基准")
            cursor += count
            continue
        head = _edge_level(chroma, luma, tail_frames)
        # anchor / head 都是 [2]（a*, b* 各一个数），want 因此也是 [2]，
        # 不是逐帧矩阵 —— ★ 12-23 第一版把它当 [count, 2] 写 ``.any(dim=1)``，
        # 生产里第二段一进这里就 IndexError，整条 join 崩掉。
        want = (anchor - head) * strength
        got = want.clamp(-clamp, clamp)
        clamped += int((want.abs() > clamp).sum())
        tail = _edge_level(chroma, luma, tail_frames, tail=True)
        anchor = tail + got            # 下一段对齐到「这段校正完」的水平
        seg = got.reshape(1, 2).expand(count, 2).clone()
        # 淡变帧豁免：L* 越低越不搬色度，淡入淡出的残影不会被染上颜色。
        w = ((luma - FADE_LUMA_FLOOR) / max(FADE_LUMA_FLOOR, 1e-6)
             ).clamp(0.0, 1.0)
        faded += int((w < 1.0).sum())
        seg = seg * w.reshape(-1, 1)
        offsets[cursor:cursor + count] = seg
        per_seg.append("%d:%+.2f/%+.2f" % (i + 1, float(got[0]), float(got[1])))
        cursor += count

    if anchor is None:
        return None
    max_abs = float(offsets.abs().max())
    if max_abs <= 0.0:
        return None
    if stats is not None:
        stats.update({"segments": per_seg, "frames": total,
                      "max_abs": max_abs, "clamped": clamped,
                      "faded": faded, "strength": strength})
    log("lab 色度对齐：强度 %.2f，%d 段 / %d 帧，最大 |Δa/Δb| %.2f，"
        "%d 帧淡变豁免%s", strength, len(parts), total, max_abs, faded,
        "，%d 帧顶到 ±%.1f 钳位" % (clamped, clamp) if clamped else "")
    log("lab 色度对齐：每段 Δa/Δb %s",
        "  ".join(per_seg[:12]) + (" …" if len(per_seg) > 12 else ""))
    return offsets


def lab_align_report(offsets, stats=None):
    """给成片报告用的一行摘要；offsets 为 None 时返回空串。"""
    if offsets is None or not getattr(offsets, "shape", None):
        return ""
    if offsets.shape[0] == 0:
        return ""
    mag = offsets.abs().max().item()
    active = int((offsets.abs().sum(dim=1) > CHROMA_EPS).sum())
    text = "lab 色度对齐：%d/%d 帧有色度偏移，最大 |Δa/Δb| %.2f" % (
        active, int(offsets.shape[0]), mag)
    if isinstance(stats, dict) and stats.get("segments"):
        text += " · 每段 Δa/Δb %s" % "  ".join(stats["segments"][:12])
        if stats.get("clamped"):
            text += " · %d 帧顶钳位" % int(stats["clamped"])
    return text
