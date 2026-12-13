# -*- coding: utf-8 -*-
"""成片逐帧体检（流式，不吃内存）：画质 + 声音 + **接缝处的声音有没有咔一下**。

    D:/.../python_embeded/python.exe tools/film_qc.py [mp4 路径]

存在的理由：分段文件的质检（``tools/check_joins.py``、各段 flicker）说明不了**交付那
一份**的样子 —— 拼接把每段前 39 帧裁掉了，画面里能看见的东西（运动突然加速、亮度台阶）
和音频里的东西（join 点上那条不连续线）都只在成片里以最终时序出现一次。所以这里只读
``PROJECT_NAME_FIX3.mp4`` 本身。

也可以直接喂分段文件（边渲边检就靠这个）：文件名是 ``seg_NN.mp4`` 时，切点换算到**本段
自己的坐标**（回放窗结束那一帧）。否则成片坐标的切点在这份只有几百帧的文件里要么落在
空处、要么把拼接边界错报成段身异常 —— 见 :func:`local_cut_frames`。

八项各自独立，都不做修复、只给数：

1. **逐帧亮度** ``|d1|`` / ``|d2|``（二阶差分）—— 频闪与光线不稳的主指标，
   与节点里 ``lighting_stability`` 同一口径（灰度 0..255 归一后求均值）。
2. **逐帧锐度**（拉普拉斯方差）与**块效应**（8 像素边界梯度比）—— 模模糊糊与
   小方块花屏的量化。两者都报分布 + 最差 10 帧，落在接缝附近要单独点名；平均亮度
   < 2 灰阶的行另标「黑场」—— 淡出帧上"最糊"和"块最重"都是除法噪声（实测 v9 的
   ``block.max`` 2.73 就是一帧全黑），不标就会被拿去和正片比画质。
3. **音频全局**：削顶、连续削顶段、``audio_master.noise_bursts`` 的成片口径命中。
4. **接缝音频**：四个切点 ±120 ms 内的最大样本跳变，与全文件跳变分布对比 ——
   拼接处只要有一条不连续线，人耳听到的就是"咔"一声，画面再顺也没用。
5. **台阶归因**：大亮度台阶里有多少是"跳过去又跳回来"（频闪），多少是"不回"
   （换机位/硬切）。本轮实测 13 处大台阶**全部**是后者 —— 用户说的"频闪"里，
   有一部分其实是模型多切了一刀（剧本外跳切），那是剧本/采样侧的事，不是亮度稳定器。
6. **镜头内部亮度来回** ``luma_oscillation_within_shots``：把台阶当切点切成镜头，在
   镜头**内部**数亮度方向反转（20 帧窗里峰峰值 ≥5 灰阶且反转 ≥4 次）。★ 这一格实测
   **会夸大**：#988~1015 报了 36 灰阶的"闪"，逐帧看图其实是从男人摇到空床再摇到女人
   （均值 48.9→31.8→66.3 全是内容变化），末尾 1223~1248 那段是淡出。它只能当粗筛。
7. **增益频闪** ``gain_flicker``（本探针的权威口径）：相邻两帧切成 16×16=256 块，
   若 B_t ≈ g·B_{t-1}（|log g|≥0.05、块间 IQR/g≤0.06、块均值相关≥0.95），说明**内容
   没动、整幅一起变亮变暗** = 真频闪；运镜/换机位靠相关和一致性挡掉。反过来数**方向
   相反**的连续台阶才是"闪"，单次台阶只是光线渐变。
8. **肤色对账** ``skin_vs_reference``：把若干帧的 ROI 与**定妆图**在同一口径下比色度
   —— ROI 内 YCrCb 皮肤门（Cr 133--180 / Cb 77--128）→ 最大连通块 → 块内中位 RGB/LAB
   → 看 ``R/G``、``G/B`` 两个比值加 ``dL/da/db``。★ 前七项一个颜色都不量，所以 v7 那种
   "皮肤被场景烛光整体重画"能连着六轮全绿：定妆 R/G 1.52 → 成片 1.76~1.78、Lab 色度
   19.8 → 29.8，而 L 只掉 2~4 —— 是**偏色**不是变暗，亮度门槛根本拦不住。
   ``--skin-rois`` 手钉框、``--skin-ref`` 指定定妆图、``--skin-frames`` 控采样帧数、
   ``--no-skin`` 整项跳过；缺 cv2/ffmpeg 或参考图没处可寻，本项打「跳过」就完事，
   前七项与退出码一律不变。

跑法用 ComfyUI 的 python（要 torch/av；第八项另要 cv2 + imageio_ffmpeg）。默认拿本轮交付那份。

    D:/.../python_embeded/python.exe tools/film_qc.py <mp4> \\
        --skin-ref S1=D:/.../ComfyUI/input/h3ref_S1_face.png:150,190,200,200 \\
        --skin-rois "S1@1161-2=1161-2:270,125,210,175"
"""
import json
import math
import os
import re
import sys

import numpy as np

DEFAULT = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
           "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3/"
           "PROJECT_NAME_FIX3.mp4")
PKG = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
sys.path.insert(0, PKG)
from marquee_director.core import join_plan   # noqa: E402  拼接口径的唯一出处

FPS = 24.0
# ★ 2026-12-05（第 7 轮）：下面两个数以前是**某一轮会话的抄本**，切点完全由它们算 ——
#   换一部剧本或另一个会话，切点整套错位，报告照样给"接缝附近"的数字，只是量的位置
#   是错的。现在默认读成片旁边的 manifest（与 tools/check_joins.py、film_integrity.py
#   同一份事实），这两个只在 manifest 读不到时兜底，并且会在输出里说明用的哪一份。
HANDOFF = 39
LENGTHS = [294, 192, 345, 345, 243]


def load_records(path):
    """成片目录里的 ``manifest.json`` → 按 index 排好的段记录；读不到返回 ``None``。"""
    man = os.path.join(os.path.dirname(os.path.abspath(path)), "manifest.json")
    if not os.path.exists(man):
        return None
    try:
        with open(man, encoding="utf-8") as fh:
            segs = (json.load(fh).get("segments") or [])
    except Exception as exc:
        print("manifest 读不了（%s）—— 切点退回 film_qc 顶部的常数" % exc)
        return None
    if not segs:
        return None
    segs.sort(key=lambda r: int(r.get("index") or 0))
    return segs


def cut_frames(records=None):
    """成片里每个 join 的第一帧（与 tools/check_joins.py 同一算法）。

    裁多少帧走 :func:`marquee_director.core.join_plan.seam_skip` —— 与拼接真用的那份
    口径一致（``hard_cut`` 段不裁、``handoff`` 属于交出方），所以这里的切点不会因为
    逐镜尾巴不等长或链上有硬切而整体错位。
    """
    cuts, cut = [], 0
    if records:
        for i in range(len(records) - 1):
            cut += int(records[i].get("length") or 0) - join_plan.seam_skip(records, i)
            cuts.append(cut)
        return cuts
    for i, n in enumerate(LENGTHS[:-1]):
        cut += n - (HANDOFF if i else 0)
        cuts.append(cut)
    return cuts


def segment_number(path):
    """``seg_07.mp4`` → 6；不是分段文件返回 ``None``。"""
    m = re.match(r"^seg_(\d+)\.mp4$", os.path.basename(os.path.abspath(path)))
    return int(m.group(1)) - 1 if m else None


def local_cut_frames(records, index):
    """分段文件自己坐标系里的接缝帧号 —— 只可能有一个，就是回放窗结束那一帧。

    ★ 分段文件**不能**直接用 :func:`cut_frames` 的数：那份坐标是成片的，第 3 段的
      切点落在 500 多帧上，而手里这个文件只有 345 帧 —— 于是整份"接缝附近"的标注
      全部落空，最大的那个台阶（往往是回放窗边界，实测第 2 段这里 |d1| 65.9 灰阶）
      会被当成段身异常去追。2026-12-06 逐段体检时踩到的就是这个。
    """
    if not records or index is None:
        return []
    if index >= len(records):
        # 边渲边检时 manifest 可能还差本段这条记录：裁的帧数本来就记在**上一段**身上。
        prev = records[index - 1] if index >= 1 else None
        skip = int(prev.get("handoff") or 0) if prev else 0
    else:
        skip = join_plan.seam_skip(records, index)
    length = int((records[index] or {}).get("length") or 0) if index < len(records) else 0
    return [skip] if skip and (not length or skip < length) else []


def lap_var(g):
    """拉普拉斯方差（灰度 0..255）：锐度的粗量，整幅一起比才有意义。"""
    lap = (g[0:-2, 0:-2] + g[2:, 2:] + g[0:-2, 2:] + g[2:, 0:-2] - 4 * g[1:-1, 1:-1])
    return float(lap.var())


def block_metric(g):
    """8 像素边界梯度 ÷ 边界内侧梯度：<1 表示块比内容平，就是小方块花屏。"""
    dv = np.abs(np.diff(g, axis=1))
    dh = np.abs(np.diff(g, axis=0))
    edges_v = dv[:, 7::8].mean()
    inner_v = dv[:, ~np.isin(np.arange(dv.shape[1]), np.arange(7, dv.shape[1], 8))].mean()
    edges_h = dh[7::8, :].mean()
    inner_h = dh[~np.isin(np.arange(dh.shape[0]), np.arange(7, dh.shape[0], 8)), :].mean()
    e = float((edges_v + edges_h) / 2.0)
    i = float((inner_v + inner_h) / 2.0)
    return (e / i) if i > 1e-6 else 0.0


def video_pass(path):
    import av
    rows, blocks = [], []
    prev = prev2 = None
    with av.open(path) as container:
        st = next(s for s in container.streams if s.type == "video")
        st.thread_type = "AUTO"
        for fr in container.decode(st):
            a = fr.to_ndarray(format="gray").astype(np.float64)   # 0..255
            d1 = float(np.abs(a - prev).mean()) if prev is not None else 0.0
            d2 = (float(np.abs(a - 2 * prev + prev2).mean())
                  if prev is not None and prev2 is not None else 0.0)
            rows.append((d1, d2, lap_var(a), block_metric(a),
                         float(a.mean()), float(a.min()), float(a.max())))
            blocks.append(block_means(a))
            prev2, prev = prev, a
    return np.asarray(rows, dtype=np.float64), np.asarray(blocks, dtype=np.float64)


def block_means(g, grid=16):
    """把整幅灰度切成 grid×grid 块，返回每块均值（一维）。

    为什么要这个：亮度台阶有两种完全不同的来源 —— **曝光在抖**（所有块同比例变亮变暗，
    画面内容不动）和**内容在动**（运镜、换机位、入画出画）。只看全图均值会把两者算成
    同一个数，本轮就差点把"从男人摇到空床"报成频闪（#988~1015，均值 48.9→31.8→66.3，
    看图就是一次摇镜）。块均值保留了空间结构：曝光抖的时候 256 块整体缩放，运镜的时候
    块与块各变各的。
    """
    h, w = g.shape
    bh, bw = h // grid, w // grid
    return g[:bh * grid, :bw * grid].reshape(grid, bh, grid, bw).mean(axis=(1, 3)).ravel()



def gain_fit(p, q, keep_min=64):
    """相邻两帧的块均值拟合一个整体增益，返回 ``(log g, 块间 IQR/g, 空间相关)`` 或 None。

    ``p``/``q`` 是前后两帧的 ``block_means`` 向量。死黑块（``p<=1``）的比值是纯噪声，
    剔掉；剔完不足 ``keep_min`` 块（黑场、淡入淡出到尽头）就不给结论，宁缺毋滥。
    """
    keep = p > 1.0
    if int(keep.sum()) < keep_min:
        return None
    ratios = q[keep] / p[keep]
    g = float(np.median(ratios))
    if not np.isfinite(g) or g <= 0:
        return None
    return (math.log(g),
            float((np.percentile(ratios, 75) - np.percentile(ratios, 25)) / g),
            float(np.corrcoef(p, q)[0, 1]))


def gain_flicker(blocks, lum, gmin=0.05, gcv=0.06, gcorr=0.95):
    """**增益频闪**：把"曝光在抖"和"画面在动"真正分开（本探针的权威口径）。

    相邻两帧的 256 块均值满足 ``B_t ≈ g·B_{t-1}`` 时，说明内容没动、**整幅一起变亮变暗**
    —— 那才是用户说的"光线不稳/频闪"。三个门槛各挡一种混淆：

      * ``|log g| ≥ gmin`` —— 变化至少 5%，肉眼才看得见；
      * 块间 ``IQR/g ≤ gcv`` —— 增益在 256 块上**一致**（不一致 = 局部内容在动）；
      * ``corr(B_t, B_{t-1}) ≥ gcorr`` —— 空间结构没换（换机位/摇镜会掉相关）。

    一次"闪" = 方向相反的增益台阶连着出现（帧距 ≤3、至少 2 次翻转）。单调变暗是淡出
    或走位，不是闪 —— 本轮实测 12 处增益台阶全部落在 1244~1256 的片尾淡出里且同号，
    所以事件数是 0；而上面那格粗筛报的 25 个"镜头内闪"里，#988~1015 那段其实是把镜头
    从男人摇到空床再摇到女人，相关一掉就被这里挡掉了。

    返回 ``(steps, runs)``：``steps`` 每行 ``[帧号, log g, IQR/g, 相关, 亮度差]``；
    ``runs`` 是**长度 ≥2** 的翻转段（真·频闪候选）。
    """
    steps = []
    for i in range(1, blocks.shape[0]):
        fit = gain_fit(blocks[i - 1], blocks[i])
        if fit is None:
            continue
        lg, rcv, cc = fit
        if abs(lg) >= gmin and rcv <= gcv and cc >= gcorr:
            steps.append([i, lg, rcv, cc, round(float(lum[i] - lum[i - 1]), 2)])
    runs, cur = [], None
    for st in steps:
        if cur and st[0] - cur[-1][0] <= 3 and (st[1] > 0) != (cur[-1][1] > 0):
            cur.append(st)
        else:
            if cur:
                runs.append(cur)
            cur = [st]
    if cur:
        runs.append(cur)
    return steps, [r for r in runs if len(r) >= 2]



def top(arr, col, k=10, largest=True):
    order = np.argsort(arr[:, col])
    order = order[::-1] if largest else order
    return [[int(i), round(float(arr[i, col]), 4)] for i in order[:k]]


def near_cut(idx, cuts, w=2):
    return any(abs(int(idx) - c) <= w for c in cuts)


#: 平均亮度低于这个灰阶就当作黑场（实测 v9 淡出末尾 4 帧全 0）。
DARK_LUMA = 2.0


def dark_note(arr, idx):
    """黑场帧上的块效应与锐度**不作数**：分母趋零，量到的极值是除法噪声，不是画质。

    2026-12-13 实测：v9 的 ``block.max`` = 2.73 落在第 1414 帧 —— 那是一帧全黑
    （平均亮度 0.00），而 v7 同类极值只有 1.315。不标注就会让人拿淡出去比画质。
    """
    return "黑场" if float(arr[int(idx), 4]) < DARK_LUMA else ""


def audio_pass(path):
    import av
    with av.open(path) as container:
        st = next((s for s in container.streams if s.type == "audio"), None)
        if st is None:
            return None, 0, []
        rate = int(st.rate)
        chunks = []
        for fr in container.decode(st):
            a = fr.to_ndarray().astype(np.float64)
            chunks.append(a.T if a.ndim == 2 and a.shape[0] < a.shape[1]
                          else (a.reshape(-1, 1) if a.ndim == 1 else a))
        x = np.concatenate(chunks, axis=0)
    mix = x.mean(axis=1) if x.ndim == 2 and x.shape[1] > 1 else x.reshape(-1)
    return x, rate, mix


# ===========================================================================
# ★ 第八项（2026-12-13）：肤色对账
# ===========================================================================
# 补的是**盲区**而不是精度：v7 交付那份把人物皮肤整体刷成了场景的烛光色，前七项连着六轮
# 全绿，因为它们量的全是亮度/锐度/接缝 —— 一个颜色都不量。实测（口径见
# diag/skin_v7.py、diag/roi_skin.py）：定妆 R/G 1.52 → 成片 1.76~1.78、Lab 色度
# 19.8 → 29.8，而 L 只掉 2~4。所以判据是 **R/G、G/B 两个比值**（偏色），亮度只作旁证。
#
# ★ 框必须核对，这条是踩过才知道的：第一轮框歪去量了演员身后的白幔与门口高光，中位数
#   全被背景带跑，给出的数**自信且错**。本机 cv2 是 5.1 —— ``cv2.CascadeClassifier``
#   已经不存在，insightface 也装不上（包内 ``marquee_director/face_qc.py:238-242`` 正是
#   为此把身份判据降级），没有检测器可用，于是只能拿**最大皮肤块的几何**当证据：
#   占比、块心偏移（1.0 = 贴边）、长宽比。三条任一超线就把该行降级成"不可信"，
#   绝不当成偏色结论报出去 —— 宁可少给一行，也不给一行假的。
SKIN_CR, SKIN_CB = (133, 180), (77, 128)
SKIN_MIN_PX = 60          # 块不足这么多像素 = 框里基本没皮肤，量什么都行就是量不到脸
SKIN_COVER_MIN = 0.20     # 实测 v7 里框歪的那几行占比掉到 26% 以下，正常脸 44%~87%
SKIN_OFF_MAX = 0.60       # 块心偏移；v7 里歪框 0.58，正框 ≤0.42
SKIN_AR = (0.55, 1.80)    # 脸/上半身的长宽比带；歪框量到门缝会掉出这条带
SKIN_FRAMES = 2           # 每镜默认 2 帧：全片解一遍已经按分钟计，肤色只是粗筛
SKIN_MAX_FRAMES = 24      # 硬顶，防手滑写成 --skin-frames 20 把体检跑成渲染
FACE_SCORE_MIN = 0.60     # YuNet 分数阈：实测烛光小脸 0.6 以上都是真脸，0.5 以下开始出幔布
FACE_MAX_PER_FRAME = 3    # 每帧最多量几张脸：本片是双人同框，三张足够，再多就是误检
FACE_MAX_AREA_FRAC = 0.30  # 框面积占画面超过这个数就不是脸（幔布剪影会骗过检测器）
QC_DIR = os.path.dirname(os.path.abspath(__file__))

_BOX_RE = re.compile(r"^(?:(?P<label>[^=]+)=)?(?P<tgt>.+?)"
                     r":(?P<x>-?\d+),(?P<y>-?\d+),(?P<w>\d+),(?P<h>\d+)$")
_FRAME_RE = re.compile(r"^(?P<a>\d+)(?P<off>[+-]\d+)?$")


def _cv():
    """cv2 只有第八项要；缺了就让它自己跳过，别连累前七项（文件头那句"只给数"）。"""
    try:
        import cv2
    except Exception as exc:                                # noqa: BLE001
        raise RuntimeError("没装 cv2（%r）" % (exc,))
    return cv2


def skin_mask(crop):
    """ROI 内的 YCrCb 皮肤门 —— 与 diag/skin_v7.py:51 逐字同口径，换数就没法跨轮对账。"""
    cv2 = _cv()
    ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    return ((ycc[..., 1] >= SKIN_CR[0]) & (ycc[..., 1] <= SKIN_CR[1]) &
            (ycc[..., 2] >= SKIN_CB[0]) & (ycc[..., 2] <= SKIN_CB[1]))


def skin_blob(mask):
    """掩膜里的最大连通块 → ``(blob, 面积, bbox)``；一块都没有返回 ``(None, 0, None)``。

    为什么取最大块而不是掩膜全体：这道门是**色度**门，暖木桌、烛光高光、白幔的边都能漏进
    碎斑（第一轮整帧掩膜占了半幅，量出来的根本不是皮肤）。最大块既甩掉碎斑，本身又是
    "这个框到底框住了什么"的唯一证据 —— 上面那三条几何判据全写在它身上。
    """
    cv2 = _cv()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None, 0, None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bb = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
          int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
    return (labels == i), int(stats[i, cv2.CC_STAT_AREA]), bb


def skin_box_check(blob, crop_shape, area):
    """框位几何核对 → ``(cover, off, aspect, 可疑原因)``；``可疑原因`` 为 None 就是 ✓。

    ``off`` 用"块心到 ROI 中心的距离 ÷ 半宽/半高"归一，所以 1.0 的含义是**块已经贴到
    框边** —— 脸不会贴边，贴边说明框住的是背景，或者脸被框切掉了一半。
    """
    ys, xs = np.nonzero(blob)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    cw, ch = crop_shape[1] / 2.0, crop_shape[0] / 2.0
    off = (round(abs((x0 + x1) / 2.0 - cw) / cw, 2), round(abs((y0 + y1) / 2.0 - ch) / ch, 2))
    aspect = round(w / float(h), 2)
    cover = area / max(crop_shape[0] * crop_shape[1], 1)
    why = None
    if cover < SKIN_COVER_MIN:
        why = "皮肤只占框内 %.0f%%（<%.0f%%）" % (100 * cover, 100 * SKIN_COVER_MIN)
    elif max(off) > SKIN_OFF_MAX:
        why = "块心偏 ROI 中心 %s（>%.2f，已贴边）" % (list(off), SKIN_OFF_MAX)
    elif not SKIN_AR[0] <= aspect <= SKIN_AR[1]:
        why = "块长宽比 %.2f 出 %s（细长=量到背景条）" % (aspect, list(SKIN_AR))
    return round(cover, 3), list(off), aspect, why


def skin_measure(im, roi):
    """一张图 + 一个框 → ``{rgb, lab, rg, gb, cover, off, aspect, why, err}``。

    RGB / LAB 取的是**最大块的中位数**（不是均值）：框边漏进几十像素背景时均值会被拖走，
    中位数要过半才动得了。LAB 的换算（L×100/255、a/b −128）照抄 diag/skin_v7.py:96，
    跨轮比的是同一把尺。
    """
    cv2 = _cv()
    x, y, w, h = roi
    x1, y1 = min(max(int(x), 0) + int(w), im.shape[1]), min(max(int(y), 0) + int(h), im.shape[0])
    x, y = max(int(x), 0), max(int(y), 0)
    crop = im[y:y1, x:x1]
    if crop.size == 0:
        return {"err": "框出界 %s" % (list(roi),)}
    blob, area, _ = skin_blob(skin_mask(crop))
    out = {"roi": [x, y, x1 - x, y1 - y], "skin_px": area}
    if blob is None or area < SKIN_MIN_PX:
        return {"err": "框内皮肤不足（%d px）" % area, "skin_px": area}
    out["cover"], out["off"], out["aspect"], out["why"] = skin_box_check(blob, crop.shape, area)
    px = crop[blob]
    rgb = [round(float(np.median(px[:, 2])), 1), round(float(np.median(px[:, 1])), 1),
           round(float(np.median(px[:, 0])), 1)]
    lab = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2LAB).astype(np.float32)
    out["rgb"] = rgb
    out["lab"] = [round(float(np.median(lab[..., 0])) * 100.0 / 255.0, 1),
                  round(float(np.median(lab[..., 1])) - 128.0, 1),
                  round(float(np.median(lab[..., 2])) - 128.0, 1)]
    out["rg"] = round(rgb[0] / max(rgb[1], 1e-6), 3)
    out["gb"] = round(rgb[1] / max(rgb[2], 1e-6), 3)
    return out


def face_detector(opts):
    """YuNet 人脸检测器 → ``(detector, 说明)``；拿不到就返回 ``(None, 原因)``。

    ★ 为什么值得为它加一条路：``auto_skin_roi`` 的自动框只证明"框里有一坨皮肤色的东西"，
      而本片是**双人同框 + 烛光**，全片最大皮肤块经常是胸口或透光幔 —— 2026-12-13 两轮
      手钉框 + 一轮三通道模板匹配都判不出可信的肤色行，肤色这笔账因此结不掉。本机
      cv2 5.1 没有 ``CascadeClassifier``、也没装 insightface，但**有** ``FaceDetectorYN``，
      只差一个 232 KB 的 onnx（OpenCV Zoo 的 ``face_detection_yunet_2023mar.onnx``）。
      实测同一批 v7/v8q 帧：手钉框 12 行里 6 行几何判据 ✗（其中一行 L=5.7，量的是阴影），
      YuNet 每帧都稳定给出 2 张脸。

    模型**不进包**（不往仓库塞二进制）：路径从 ``--skin-face`` 或环境变量
    ``MARQUEE_FACE_MODEL`` 给；两者都没有就退回自动框，并在输出里说明为什么退。
    """
    model = opts.get("face_model") or os.environ.get("MARQUEE_FACE_MODEL") or ""
    if not model:
        return None, "没给 --skin-face / MARQUEE_FACE_MODEL（模型不在包内，需自行下载）"
    if not os.path.isfile(model):
        return None, "人脸模型路径不存在：%s" % model
    try:
        cv2 = _cv()
        det = cv2.FaceDetectorYN_create(model, "", (320, 320), FACE_SCORE_MIN, 0.3, 500)
    except Exception as exc:                                # noqa: BLE001
        return None, "FaceDetectorYN 建不起来（%r）—— 本机 cv2 版本 %s" % (
            exc, getattr(cv2, "__version__", "?"))
    return det, "YuNet %s（分数阈 %.2f）" % (os.path.basename(model), FACE_SCORE_MIN)


def face_boxes(det, im, limit=4):
    """一张帧 → 人脸框列表 ``[(x,y,w,h,score)]``，按面积从大到小，最多 ``limit`` 个。"""
    h, w = im.shape[:2]
    det.setInputSize((w, h))
    try:
        _, boxes = det.detect(im)
    except Exception:                                       # noqa: BLE001
        return []
    out = []
    for b in (boxes if boxes is not None else []):
        x, y, bw, bh = (int(round(float(v))) for v in b[:4])
        if bw < 8 or bh < 8 or x < 0 or y < 0 or x + bw > w or y + bh > h:
            continue
        # 占画面 30% 以上的"脸"不是脸：实测 v7 头一帧是幔布后两个剪影，检测器给的是半幅框，
        # 拿它当脸量出来的 95% 覆盖其实是幔布。宁可这行走自动框并写明"没检出脸"。
        if bw * bh > FACE_MAX_AREA_FRAC * w * h:
            continue
        out.append((x, y, bw, bh, round(float(b[4]), 3)))
    out.sort(key=lambda t: -(t[2] * t[3]))
    return out[:limit]


def auto_skin_roi(im):
    """没手钉框时的兜底：整幅跑皮肤门 → 最大块的外接框 → 外扩成正方框。

    ★ 自动框的几何判据只能证明"框里确实有一坨皮肤色的东西"，**不能**证明那是脸 ——
      全片最大的皮肤块可能是手臂、胸口或一扇透光的幔。所以自动模式下每行都要在输出里
      带上这句提醒，并且值得为可疑行手钉一次 ``--skin-rois``。
    """
    blob, area, bb = skin_blob(skin_mask(im))
    if blob is None or area < SKIN_MIN_PX * 4:
        return None
    x, y, w, h = bb
    side = int(min(max(round(max(w, h) * 1.35), 24), min(im.shape[0], im.shape[1])))
    cx, cy = x + w // 2, y + h // 2
    return (min(max(cx - side // 2, 0), im.shape[1] - side),
            min(max(cy - side // 2, 0), im.shape[0] - side), side, side)


def stream_fps(path):
    """视频流的平均帧率；拿不到退回文件头的 :data:`FPS`（拼接口径本来就是 24）。"""
    import av
    with av.open(path) as container:
        st = next((s for s in container.streams if s.type == "video"), None)
        if st is None:
            raise RuntimeError("没有视频流")
        rate = st.average_rate or st.base_rate
        return float(rate) if rate else FPS


def grab_frame(path, frame, fps, tmpdir):
    """按**成片帧号**抓一张 PNG 到临时目录，走 imageio_ffmpeg 自带的那个 ffmpeg。

    为什么不顺手从 :func:`video_pass` 那次解码里截：那条路只有灰度，留着 BGR 帧就等于
    把 1416×800×448×3 塞进内存。也不假设 PATH 上有 ffmpeg —— 本仓库的可执行文件一律
    问 ``imageio_ffmpeg`` 要。
    ★ 秒数写 ``%.3f`` 与抓帧稿逐字一致（``diag/grab_v7.py:33``）：多给几位小数或改成
      帧号直取都会落到**相邻帧**上，色差数字跟着跳 0.03 左右，跨轮就没法对账了。
    """
    import subprocess
    try:
        import imageio_ffmpeg
    except Exception as exc:                                # noqa: BLE001
        raise RuntimeError("没装 imageio_ffmpeg（%r）" % (exc,))
    dst = os.path.join(tmpdir, "f%05d.png" % frame)
    if not os.path.exists(dst):
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                        "-ss", "%.3f" % (frame / float(fps)), "-i", path,
                        "-frames:v", "1", "-y", dst], check=True, timeout=180)
    return dst


def parse_boxed(text):
    """``标签=目标:x,y,w,h`` / ``标签=目标`` → ``(标签, 目标, 框或 None)``。

    目标既认**成片帧号**（``1159``，也认 ``1161-2`` 这种"切点+偏移"，与取证稿的行标签
    同一套坐标），也认**已经抽好的 PNG 路径** —— 于是 ``diag/skin_v7.py`` 那份 TARGETS
    可以原样贴进命令行，不必二次誊抄（誊抄正是第一轮把框写歪的来路之一）。
    """
    m = _BOX_RE.match(text.strip())
    if m:
        label, tgt = m.group("label"), m.group("tgt")
        box = (int(m.group("x")), int(m.group("y")), int(m.group("w")), int(m.group("h")))
    else:
        t = text.strip()
        if "=" in t:
            label, tgt = t.split("=", 1)
        else:
            label, tgt = os.path.splitext(os.path.basename(t))[0], t
        box = None
    return (label or tgt).strip(), tgt.strip(), box


def target_frame(tgt):
    """目标串 → 成片帧号（不是帧号就返回 None，交给 PNG 那条路）。"""
    m = _FRAME_RE.match(tgt)
    return int(m.group("a")) + int(m.group("off") or 0) if m else None


def discover_skin_refs(film_dir):
    """会话目录里**已经记着**的参考图 → ``([(标签, 路径)], 说明)``。

    唯一出处是 ``storyboard.json``：``marquee_director/prompt_pack.py`` 的
    ``to_shots_json`` 把 ``shot["ref_images"] = list(seg["pictures"])`` 与
    ``shot["image_paths"]`` 写进存档，而 ``marquee_director/director.py`` 的
    ``_shot_ref_images`` 说明这两栏**既可以是 ``<Picture N>`` 槽号也可以是路径**。
    这里只认能直接 ``isfile`` 的字符串条目：v7 那六个镜存的都是 ``[1, 2, 3, 4]``
    槽号，盘上没有任何地方把槽号还原成文件名，硬猜等于自己编一套路径约定 ——
    所以槽号一律报"取不到"，让操作员改用 ``--skin-ref``。
    """
    js = os.path.join(film_dir, "storyboard.json")
    if not os.path.exists(js):
        return [], "会话目录里没有 storyboard.json"
    try:
        with open(js, encoding="utf-8") as fh:
            shots = (json.load(fh).get("shots_info") or [])
    except Exception as exc:                                # noqa: BLE001
        return [], "storyboard.json 读不了（%r）" % (exc,)
    found, slots = [], 0
    for sh in shots:
        for key in ("image_paths", "ref_images"):
            for item in (sh.get(key) or []):
                if isinstance(item, (int, float)) and not isinstance(item, bool):
                    slots += 1                              # 槽号：只知道是 <Picture N>
                    continue
                path = os.path.abspath(str(item).strip())
                if os.path.isfile(path) and path not in [p for _, p in found]:
                    found.append((os.path.splitext(os.path.basename(path))[0], path))
    if not found:
        return [], ("storyboard.json 的 ref_images 记的是 <Picture N> 槽号（%d 个），"
                    "不是文件名 —— 用 --skin-ref 指定定妆图" % slots)
    return found, "取自 storyboard.json 的 shots_info[*].ref_images/image_paths"


def skin_frames_to_sample(cuts, total, per_shot):
    """按切点表把成片切成镜头，每镜取 ``per_shot`` 帧（镜内均分，别都挤在接缝上）。

    镜内均分而不是"每镜一帧"：肤色漂移在**同一段里**也会走（烛光打到一个角度才染色），
    一帧看不出走向；也不取到接缝 ±1 帧 —— 那里的画面正在硬切，量到的是过渡糊帧。
    """
    bounds = [0] + [c for c in cuts if 0 < c < total] + [total]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 8:
            continue
        for k in range(max(1, per_shot)):
            out.append(a + int((k + 1) * (b - a) / (max(1, per_shot) + 1)))
    return out[:SKIN_MAX_FRAMES]


def skin_pass(path, opts, cuts, total):
    """第八项主体：逐行打印 ``R/G``、``G/B``、``L/a/b`` 与对基准的差 + 框位判定。

    **只报数**：可疑框只把该行降级成"不可信、请手钉 --skin-rois"，绝不上升成缺陷；
    色差多大都不改前七项的退出码 —— 判"过/不过"要拿定妆图与交付稿一起看，脚本没这个上下文。
    """
    cv2 = _cv()
    film_dir = os.path.dirname(os.path.abspath(path))
    det, det_why = face_detector(opts)

    # ---- 1) 参考图：命令行优先，其次会话目录里记着的那份 ----
    # 先查参考图再开视频：配置写错时不必先花几秒钟解流，报的那句话也更像人话。
    refs = []
    for text in opts["refs"]:
        label, tgt, box = parse_boxed(text)
        refs.append({"label": label, "png": tgt, "box": box})
    src = "--skin-ref 指定"
    if not refs:
        found, why = discover_skin_refs(film_dir)
        refs = [{"label": lb, "png": p, "box": None} for lb, p in found]
        src = "自动发现：" + why
    if not refs:
        raise RuntimeError("没有可用的参考定妆图（%s）" % src)
    for r in refs:
        im = cv2.imread(r["png"], cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError("参考图读不到：%s" % r["png"])
        # 定妆图的基线框同样优先走人脸检测：手钉过的一次实测把 S2 的框钉在了发髻+白底上
        # （量出 L 72.9），基线一歪，后面每一行的 Δ 都是错的。
        fb = face_boxes(det, im, limit=1) if det else []
        box = r["box"] or (fb[0][:4] if fb else None) or auto_skin_roi(im)
        r["m"] = skin_measure(im, box)
        r["roi_from"] = ("手钉" if r["box"] else
                         ("YuNet 人脸框" if fb else "自动（最大皮肤块外扩正方框）"))
    fps = stream_fps(path)

    # ---- 2) ROI 来源：手钉优先，否则每镜自动抽帧 ----
    tmp = os.path.join(QC_DIR, "_skin_frames")
    made, rows, cells = [], [], []
    try:
        os.makedirs(tmp, exist_ok=True)
    except OSError:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="film_qc_skin_")
    try:
        jobs = []
        for text in opts["rois"]:
            for part in text.split(";"):
                if not part.strip():
                    continue
                label, tgt, box = parse_boxed(part)
                if box is None:
                    raise RuntimeError("--skin-rois 少框（坐标 x,y,w,h）：%s" % part)
                fr = target_frame(tgt)
                png = tgt if fr is None else None
                if png is not None and not os.path.isfile(png):
                    raise RuntimeError("--skin-rois 的目标既不是帧号也不是盘上的文件：%s" % tgt)
                jobs.append({"label": label, "frame": fr, "png": png, "box": box})
        auto = not jobs
        if auto:
            frames = skin_frames_to_sample(cuts, total, opts["frames"])
            jobs = [{"label": "#%d 帧%d" % (i, f), "frame": f, "png": None, "box": None}
                    for i, f in enumerate(frames)]
        roi_src = ("手钉 --skin-rois（%d 行）" % len(jobs) if not auto else
                   ("YuNet 人脸框（每镜 %d 帧 × ≤%d 张脸，共 %d 帧）"
                    % (opts["frames"], FACE_MAX_PER_FRAME, len(jobs)) if det else
                    "自动（全帧最大皮肤块外扩正方框；每镜 %d 帧，共 %d 帧）"
                    % (opts["frames"], len(jobs))))

        print("  ROI 来源：%s" % roi_src)
        print("  参考图：%s" % src)

        for job in jobs:
            if job["png"]:
                png = job["png"]
            else:
                png = grab_frame(path, job["frame"], fps, tmp)
                made.append(png)
            im = cv2.imread(png, cv2.IMREAD_COLOR)
            if im is None:
                rows.append({"row": job["label"], "err": "读不到 %s" % png})
                continue
            # 一帧可能有好几张脸（双人同框），所以这里是**候选框列表**而不是一个框：
            # 手钉 → 一个；有检测器 → 每张脸一个；都没有 → 退回最大皮肤块。
            if job["box"]:
                cands = [("", job["box"], "手钉 --skin-rois")]
            elif det:
                fb = face_boxes(det, im, limit=FACE_MAX_PER_FRAME)
                cands = ([(" 脸%d" % (i + 1), b[:4], "YuNet 人脸框")
                          for i, b in enumerate(fb)]
                         or [("", auto_skin_roi(im), "自动（本帧没检出脸）")])
            else:
                cands = [("", auto_skin_roi(im), "自动（最大皮肤块）")]
            for suffix, box, how in cands:
                label = job["label"] + suffix
                if box is None:
                    rows.append({"row": label, "err": "整帧找不到皮肤块，无从定框"})
                    continue
                m = skin_measure(im, box)
                cells.append((im, box, label))
                if "err" in m:
                    rows.append({"row": label, "err": m["err"]})
                    continue
                # 行标签里带得上某个参考标签就只跟它比（S1 的脸别去对 S2 的定妆），
                # 一个都没带（自动模式的 "#3 帧412 脸1"）就每个参考各出一行 —— 报告要摊开算。
                hit = [r for r in refs if r["label"].lower() in label.lower()]
                for r in (hit or refs):
                    if "err" in r["m"]:
                        continue
                    b = r["m"]
                    row = {"row": label, "base": r["label"],
                           "roi": m["roi"], "roi_from": how,
                           "rg": m["rg"], "gb": m["gb"], "lab": m["lab"],
                           "d_rg": round(m["rg"] - b["rg"], 3),
                           "d_gb": round(m["gb"] - b["gb"], 3),
                           "dL": round(m["lab"][0] - b["lab"][0], 1),
                           "da": round(m["lab"][1] - b["lab"][1], 1),
                           "db": round(m["lab"][2] - b["lab"][2], 1),
                           "skin_px": m["skin_px"], "cover": m["cover"],
                           "off": m["off"], "aspect": m["aspect"],
                           "reliable": m["why"] is None, "why": m["why"],
                           "frame": job["frame"], "png": os.path.basename(png)}
                    rows.append(row)
                    print("  %-18s %-4s R/G=%.3f G/B=%.3f L/a/b=%.1f/%.1f/%.1f  "
                          "ΔR/G=%+.3f ΔG/B=%+.3f ΔL=%+.1f Δa=%+.1f Δb=%+.1f  "
                          "皮肤 %dpx(%.0f%%)  %s"
                          % (row["row"], row["base"], row["rg"], row["gb"],
                             row["lab"][0], row["lab"][1], row["lab"][2],
                             row["d_rg"], row["d_gb"], row["dL"], row["da"], row["db"],
                             row["skin_px"], 100 * row["cover"],
                             ("✗ 可疑 " + row["why"]) if row["why"] else "✓"))
        grid = skin_grid(cells, os.path.join(QC_DIR, "_skin_boxes.png")) if cells else None
        bad = [r for r in rows if r.get("reliable") is False]
        suspect = sorted({r["row"] for r in bad})
        # ---- 中位数汇总（**仍然只报数**）----
        # 逐行看 32 个数看不出"失真多少"，而中位数一眼就能跨轮对账。只统计几何判据 ✓ 的
        # 行，且按（帧, 基准）配对，于是双人同框的两张脸各归各的。均值不用：一帧框歪就能
        # 把整段拽走（第一轮 L=5.7 那行量的是阴影，正是这种行）。
        pairs = {}
        for r in rows:
            if r.get("reliable") and "d_rg" in r:
                pairs.setdefault(r["base"], []).append(r)
        for base, rs in sorted(pairs.items()):
            rg = sorted(x["d_rg"] for x in rs)
            gb = sorted(x["d_gb"] for x in rs)
            dl = sorted(x["dL"] for x in rs)
            print("  中位数（%s，可信 %d 行）：ΔR/G %+.3f  ΔG/B %+.3f  ΔL %+.1f"
                  % (base, len(rs), rg[len(rg) // 2], gb[len(gb) // 2], dl[len(dl) // 2]))
        print("  基准：" + "  ".join(
            "%s R/G=%.3f G/B=%.3f L=%.1f（%s）"
            % (r["label"], r["m"]["rg"], r["m"]["gb"], r["m"]["lab"][0], r["roi_from"])
            for r in refs if "rg" in r["m"]))
        if suspect:
            print("  ⚠ %d 行框位可疑（%s）：这些行的色差**不可信**，量到的可能是人后面的东西。"
                  % (len(suspect), ", ".join(suspect[:6])))
            print("    本项不据此判偏色；要给结论请手钉 --skin-rois 再跑一次。")
        if det:
            print("  人脸定位：%s —— 每帧最多 %d 张脸（行标签「脸N」）。检测框也要拿下面那张"
                  "复核图看一眼：烛光下的侧脸、被幔布挡半张的脸，框位仍可能不合适。"
                  % (det_why, FACE_MAX_PER_FRAME))
        elif auto:
            print("  ⚠ 没用人脸检测（%s）：自动框只证明框里有一坨皮肤色的东西，**不证明那是脸**"
                  "（最大块可能是手臂、胸口或透光幔），可疑行同理需人工复核。" % det_why)
        if grid:
            print("  ✓ 框位复核图（人眼看这张，几何判据只是粗筛）：%s" % grid)
        return {"roi_source": roi_src, "ref_source": src, "fps": round(fps, 4),
                "rows": len(rows), "reliable_rows": len(rows) - len(bad),
                "suspect_rows": suspect, "review_png": grid,
                "temp_dir": tmp, "detail": rows}
    finally:
        if not opts["keep"]:
            for p in set(made):
                try:
                    os.remove(p)
                except OSError:
                    pass
            # 只清自己建的目录；``ComfyUI/output`` 一个字都不写（tests/run_all.py 把那里
            # 的改动判成泄漏），抽出来的帧留在包内 tools/ 下，与 blockiness.py 同一处。
            try:
                os.rmdir(tmp)
            except OSError:
                pass


def skin_grid(cells, dst):
    """把每行的框画回去、拼一张复核图。取证稿里这一步是权威（几何判据只是它的粗筛）。"""
    cv2 = _cv()
    tiles = []
    for im, (x, y, w, h), label in cells[:16]:
        cell = im.copy()
        cv2.rectangle(cell, (x, y), (x + w, y + h), (0, 255, 0), 2)
        s = 180.0 / cell.shape[0]
        cell = cv2.resize(cell, (int(round(cell.shape[1] * s)), 180))
        for org, col in (((5, 16), (0, 0, 0)), ((5, 16), (255, 255, 255))):
            cv2.putText(cell, label[:26], org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, col,
                        3 if col[0] == 0 else 1, cv2.LINE_AA)
        pad = np.zeros((180, 320, 3), np.uint8)
        pad[:, :min(cell.shape[1], 320)] = cell[:, :320]
        tiles.append(pad)
    if not tiles:
        return None
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    cv2.imwrite(dst, np.vstack(rows))
    return dst


def parse_args(argv):
    """位置参数还是那个 mp4（老命令一字不改照跑），``--skin-*`` 只服务第八项。"""
    o = {"path": DEFAULT, "no_skin": False, "frames": SKIN_FRAMES,
         "rois": [], "refs": [], "keep": False, "face_model": ""}

    def take(i, name):
        a = argv[i]
        if "=" in a:
            return a.split("=", 1)[1], i + 1
        if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            return argv[i + 1], i + 2
        raise SystemExit("%s 要带一个值" % name)

    i, rest = 0, []
    while i < len(argv):
        a = argv[i]
        if a == "--no-skin":
            o["no_skin"], i = True, i + 1
        elif a == "--skin-keep":
            o["keep"], i = True, i + 1
        elif a == "--skin-face":
            val, i = take(i, a)
            o["face_model"] = val
        elif a.startswith(("--skin-frames", "--skin-rois", "--skin-ref")):
            val, i = take(i, a)
            key = ("frames" if a.startswith("--skin-frames") else
                   "rois" if a.startswith("--skin-rois") else "refs")
            if key == "frames":
                try:
                    o["frames"] = max(1, int(val))
                except ValueError:
                    raise SystemExit("--skin-frames 要一个整数，收到：%s" % val)
            else:
                o[key] += [p for p in val.split(";") if p.strip()]
        elif a in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        elif a.startswith("--"):
            # 未识别的开关**不许**掉进"位置参数"里 —— 那样 ``--skin-frame 3``（少个 s）
            # 会被当成 mp4 路径，报出来的是一句 no such file，谁也看不出是拼错了开关。
            raise SystemExit("不认识这个开关：%s（第八项只认 --no-skin / --skin-ref / "
                             "--skin-rois / --skin-frames / --skin-face / --skin-keep）" % a)
        else:
            rest.append(a)
            i += 1
    if rest:
        o["path"] = rest[0]
    return o


def skin_item(out, opts, path, cuts, total):
    """第八项的**只报数**外壳：任何失败都只在 ``out`` 里留一句话，不许冒到 ``main``。

    与 ``audio`` 那格 ``detector failed`` 同一口径：探针挂了要说得出挂了，
    但不许把一次成片体检判死 —— 交付判定另有其人。
    """
    if opts["no_skin"]:
        out["skin_vs_reference"] = {"status": "跳过（--no-skin）"}
        print("\n=== 8. 肤色对账：跳过（--no-skin） ===")
        return
    print("\n=== 8. 肤色对账（与定妆图比色度；判据是 R/G、G/B，不是亮度） ===")
    try:
        out["skin_vs_reference"] = skin_pass(path, opts, cuts, total)
    except Exception as exc:                                # noqa: BLE001
        out["skin_vs_reference"] = {"status": "跳过：%r" % (exc,)}
        print("  跳过：%r（前七项与本退出码都不受影响）" % (exc,))


def main():
    opts = parse_args(sys.argv[1:])
    path = opts["path"]
    if not os.path.exists(path):
        raise SystemExit("no such file: %s" % path)
    records = load_records(path)
    cuts = cut_frames(records)
    seg_no = segment_number(path)
    scope = "成片坐标"
    if seg_no is not None and records:
        cuts = local_cut_frames(records, seg_no)
        scope = "第 %d 段自己的坐标（回放窗 %s 帧处拼接时被裁掉）" % (
            seg_no + 1, cuts[0] if cuts else "0")
    if records:
        drops = [join_plan.seam_skip(records, i) for i in range(len(records))]
        print("切点来自 %d 段的 manifest，%s（各接缝裁 %s，期望成片 %d 帧）"
              % (len(records), scope, drops[1:], join_plan.film_frame_count(records)))
    else:
        print("⚠ 切点来自 film_qc 顶部的常数（%s）—— 旁边没有可读的 manifest.json，"
              "换会话请先核对 LENGTHS/HANDOFF，否则下面所有\"接缝附近\"都是错的位置"
              % LENGTHS)
    out = {"file": os.path.basename(path), "cuts": cuts,
           "cut_scope": scope,
           "cuts_from_manifest": bool(records)}

    arr, blocks = video_pass(path)
    if os.environ.get("FILM_QC_NPZ"):
        # 给 tools/gain_flicker_detail.py 用：整套判据都在 (lum, blocks) 上算，落一次盘
        # 就不用为了扫门槛再花三分钟重解一遍视频。纯可选，默认不写。
        np.savez(os.environ["FILM_QC_NPZ"], rows=arr, blocks=blocks)
    names = ["d1", "d2", "sharp", "block", "luma", "luma_min", "luma_max"]
    out["frames"] = int(arr.shape[0])
    stats = {}
    for j, nm in enumerate(names):
        col = arr[:, j]
        stats[nm] = {"median": round(float(np.median(col)), 4),
                     "p95": round(float(np.percentile(col, 95)), 4),
                     "max": round(float(col.max()), 4),
                     "min": round(float(col.min()), 4)}
    out["video_stats"] = stats

    # 亮度二阶差分（频闪）最差的帧：是不是都堆在接缝附近？
    worst_d2 = top(arr, 1, 12, largest=True)
    out["worst_d2_frames"] = [[i, v, near_cut(i, cuts)] for i, v in worst_d2]
    out["worst_d2_near_cut"] = sum(1 for i, v in worst_d2 if near_cut(i, cuts))
    # 锐度最差 = 最糊（黑场帧一律标出来：全黑的拉普拉斯方差是 0，排在最糊的第一个）
    out["worst_sharp_frames"] = [[i, v, near_cut(i, cuts), dark_note(arr, i)]
                                 for i, v in top(arr, 2, 12, largest=False)]
    # 块效应最高 = 小方块最重
    out["worst_block_frames"] = [[i, v, near_cut(i, cuts), dark_note(arr, i)]
                                 for i, v in top(arr, 3, 12, largest=True)]
    # 亮度台阶（可能是硬切，也可能是频闪的一次大跳）
    jumps = np.abs(np.diff(arr[:, 4]))
    out["luma_steps"] = [[int(i + 1), round(float(j), 3), near_cut(i + 1, cuts)]
                         for i, j in sorted(enumerate(jumps), key=lambda p: -p[1])[:8]]

    # ★ 频闪 vs 硬切：**会不会跳过去又跳回来**。硬切是 A→B 不回（换机位），频闪是
    # A→B→A（同机位亮度来回翻）。只看 |d1| 的分布会把两者混成一个数，而这两者的
    # 修法完全不同 —— 本轮实测：成片最大的几处亮度台阶（#180 +51、#205 +52、#967 +44）
    # 逐帧看图全是换机位，不是闪。所以这里单独给一个"来回翻"的计数。
    # 注意这里只抓**单帧**来回（A→B→A，B 占一帧）；连闪两帧以上不在这一格里。
    lum = arr[:, 4]
    med = float(np.median(jumps)) if jumps.size else 0.0
    K = max(3.0 * med, 8.0)                       # 8/255 ≈ 肉眼可辨的一次台阶
    strobe = []
    for i in range(1, len(lum) - 1):
        step_in = abs(lum[i] - lum[i - 1])
        step_out = abs(lum[i + 1] - lum[i])
        if step_in < K or step_out < K:
            continue
        # 跳过去又跳回来：两跳方向相反，且落点回到出发点亮度附近
        if (lum[i] - lum[i - 1]) * (lum[i + 1] - lum[i]) < 0 and \
                abs(lum[i + 1] - lum[i - 1]) < 0.5 * K:
            strobe.append([i, round(step_in, 2), round(step_out, 2),
                           round(float(lum[i - 1]), 1), round(float(lum[i]), 1),
                           round(float(lum[i + 1]), 1)])
    out["strobe_A_B_A"] = {"threshold": round(K, 2), "count": len(strobe),
                           "frames": strobe[:20]}
    # 反向：大台阶里有多少"不回来"（= 换机位/硬切），给人对账用
    big = [i + 1 for i, j in enumerate(jumps) if j >= K]
    strobe_frames = {row[0] for row in strobe}
    out["big_steps"] = {"count": len(big), "reversing": len(strobe_frames),
                        "hard_cut_like": len(big) - len(strobe_frames),
                        "worst": [[int(i + 1), round(float(j), 1),
                                   int(i + 1) in strobe_frames]
                                  for i, j in sorted(enumerate(jumps),
                                                    key=lambda p: -p[1])[:20]]}

    # ★ 真正的**频闪**是"同一个镜头里亮度来回翻"，不是换机位。所以先把大台阶当切点，
    # 把片子切成镜头，再在**镜头内部**数方向反转：20 帧窗里峰峰值 ≥ FLICKER_PTP 灰阶
    # 且反转 ≥ FLICKER_TURNS 次才算闪。这样"模型自己多切的一刀"（本轮 seg_01 第 180 帧
    # 那种剧本外跳切）不会被误报成频闪，反之频闪也不会被换机位掩盖掉。
    # ★ 这一格是**粗筛**，会夸大：#988~1015 报了 36 灰阶的"闪"，逐帧看图其实是从男人
    #   摇到空床再摇到女人（均值 48.9→31.8→66.3 全是内容变化）。所以别只看这一格，
    #   下面 gain_flicker 那格才是拿块均值拟合增益之后的结论。
    bounds = sorted({0, len(lum) - 1} | {i + 1 for i, j in enumerate(jumps) if j >= K}
                    | set(cuts))
    shots = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 20]
    FLICKER_PTP, FLICKER_TURNS, WIN = 5.0, 4, 20
    worst = []
    for a, b in shots:
        for s in range(a, max(a, b - WIN) + 1):
            w = lum[s:s + WIN]
            ptp = float(w.max() - w.min())
            dev = w - float(np.median(w))
            turns = int(np.sum(np.diff(np.sign(dev[1:] - dev[:-1])) != 0))
            if ptp >= FLICKER_PTP and turns >= FLICKER_TURNS:
                worst.append([s, round(ptp, 2), turns])
    # 滑窗是重叠的，一个闪会连着命中很多窗；按起点连续段并成"事件"再报数，
    # 否则 windows_flagged 会把一次 1 秒的闪说成 15 次。
    events, cur = [], None
    for s, ptp, turns in sorted(worst):
        if cur and s - cur[0] <= WIN:
            cur[1] = s + WIN
            cur[2] = max(cur[2], ptp)
            cur[3] = max(cur[3], turns)
        else:
            cur = [s, s + WIN, ptp, turns]
            events.append(cur)
    out["luma_oscillation_within_shots"] = {
        "shots": len(shots), "window_frames": WIN,
        "ptp_min_gray": FLICKER_PTP, "turns_min": FLICKER_TURNS,
        "windows_flagged": len(worst), "events": len(events),
        "worst": [[int(a), int(b), round(float(p), 2), int(t),
                   round(a / FPS, 2), round(b / FPS, 2)]
                  for a, b, p, t in sorted(events, key=lambda e: -e[2])[:15]],
        "near_cut": sum(1 for a, b, p, t in events if near_cut((a + b) // 2, cuts, WIN)),
    }

    # ★★ **增益频闪**（本探针的权威口径）：判据见 gain_flicker() 的注释。
    GAIN_MIN, GAIN_CV, GAIN_CORR = 0.05, 0.06, 0.95
    gain_steps, flickers = gain_flicker(blocks, lum, GAIN_MIN, GAIN_CV, GAIN_CORR)
    out["gain_flicker"] = {
        "thresholds": {"abs_log_gain_min": GAIN_MIN, "block_iqr_over_gain_max": GAIN_CV,
                       "block_corr_min": GAIN_CORR},
        "gain_steps": len(gain_steps),
        "flicker_events": len(flickers),
        "steps_worst": [[int(i), round(float(lg), 3), round(float(rc), 3),
                         round(float(cc), 3), dl]
                        for i, lg, rc, cc, dl in
                        sorted(gain_steps, key=lambda s: -abs(s[1]))[:20]],
        "events": [[int(r[0][0]), int(r[-1][0]), len(r),
                    round(max(abs(x[1]) for x in r), 3),
                    round(r[0][0] / FPS, 2), round(r[-1][0] / FPS, 2),
                    near_cut((r[0][0] + r[-1][0]) // 2, cuts, 12)]
                   for r in sorted(flickers, key=lambda r: -len(r))[:15]],
    }



    # 接缝附近 d2 与全局对比：接缝真比画面本身更抖吗？
    # ★ 只有一段（或 manifest 里 cuts 为空）时 win 是空数组 —— 以前这里直接把空切片
    #   喂给 np.median/np.percentile，报 IndexError: index -1 is out of bounds for
    #   axis 0 with size 0，整个探针在"单段成片"上跑不完（2026-12-06 实测 seg_01）。
    #   没有接缝就没有"接缝 vs 段身"可谈，该格写 None，别把整份报告带崩。
    win = [i for c in cuts for i in range(max(0, c - 12), min(len(arr), c + 12))]
    inwin = set(win)
    body = [i for i in range(len(arr)) if i not in inwin]

    def _q(idx, col, how, nd):
        if len(idx) == 0:
            return None
        v = arr[idx, col]
        if how == "median":
            return round(float(np.median(v)), nd)
        if how == "mean":
            return round(float(np.mean(v)), nd)
        return round(float(np.percentile(v, 95)), nd)

    out["seam_vs_body"] = {
        "seams": len(cuts),
        "seam_frames": len(win),
        "d2_median_seam": _q(win, 1, "median", 4),
        "d2_median_body": _q(body, 1, "median", 4),
        "d1_p95_seam": _q(win, 0, "p95", 4),
        "d1_p95_body": _q(body, 0, "p95", 4),
        "sharp_median_seam": _q(win, 2, "median", 1),
        "sharp_median_body": _q(body, 2, "median", 1),
        "block_median_seam": _q(win, 3, "median", 3),
        "block_median_body": _q(body, 3, "median", 3),
    }

    x, rate, mix = audio_pass(path)
    if x is None:
        out["audio"] = {"status": "no audio track"}
        # 没有声轨就到此为止：前四项里跟声音有关的没了，但第八项与声音无关，
        # 不能因为"这部片子静音"就连肤色都不量（静音片照样能被调偏色）。
        skin_item(out, opts, path, cuts, int(arr.shape[0]))
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    out["audio"] = {"channels": int(x.shape[1]), "rate": rate,
                    "seconds": round(x.shape[0] / float(rate), 3),
                    "peak": round(float(np.abs(x).max()), 4),
                    "clipped_samples": int(np.sum(np.abs(x) >= 0.999))}
    clip = np.abs(mix) >= 0.999
    runs, k = [], 0
    for i, v in enumerate(clip):
        if v:
            k += 1
        elif k:
            runs.append((i - k, k))
            k = 0
    if k:
        runs.append((len(clip) - k, k))
    out["audio"]["clip_runs"] = [[int(a), int(b), round(a / float(rate), 3)]
                                 for a, b in runs if b >= 3][:10]
    out["audio"]["clip_runs_total"] = len([1 for a, b in runs if b >= 3])

    try:
        from marquee_director import audio_master as am
        hits = am.noise_bursts(x.T.astype(np.float32), rate)
        out["audio"]["bursts"] = [[round(h["start"], 3), round(h["end"], 3),
                                   round(h["peak"], 3), round(h["hf_share"], 3),
                                   h.get("channels"),
                                   (None if h.get("prominence") is None or
                                    not np.isfinite(h["prominence"])
                                    else round(float(h["prominence"]), 2))]
                                  for h in hits]
        out["audio"]["burst_note"] = am.noise_burst_note(hits, rate, channels=x.shape[1])
    except Exception as exc:                                # 探针挂了不许假装没测到
        out["audio"]["bursts"] = "detector failed: %r" % (exc,)

    # 接缝音频不连续：切点 ±120ms 内的最大样本跳变 vs 全文件跳变分布
    d = np.abs(np.diff(mix))
    p999 = float(np.percentile(d, 99.9))
    per = []
    for c in cuts:
        a = max(0, int((c / FPS - 0.12) * rate))
        b = min(len(d), int((c / FPS + 0.12) * rate))
        seg = d[a:b]
        per.append({"cut_frame": c, "cut_s": round(c / FPS, 3),
                    "max_step": round(float(seg.max()), 5),
                    "max_step_ms": round(1000.0 * (a + int(np.argmax(seg))) / rate, 1),
                    "file_p99_9": round(p999, 5),
                    "ratio": round(float(seg.max()) / max(p999, 1e-9), 2),
                    "worst_elsewhere": round(float(np.delete(
                        d, slice(a, b)).max()), 5)})
    out["audio_seam_steps"] = per

    # ---- 第八项：肤色对账（前七项都算完了才跑，它要 :func:`cut_frames` 那份镜头表）----
    skin_item(out, opts, path, cuts, int(arr.shape[0]))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
