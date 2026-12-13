# -*- coding: utf-8 -*-
"""第 29 轮回归：AV1 交付编码 + 多视图参考图拆分注入。

现场（2026-12-06）
------------------
两条独立的需求，各自都踩过坑：

**AV1**（本机 RTX 4070 Laptop + PyAV 19.1 / libavcodec 63 / SVT-AV1 4.x 实测）：
  * 97 帧真实素材同 CRF 对比：x264 8-bit crf14 = 4.19 MB / PSNR 53.98 dB，
    SVT-AV1 10-bit crf14 = 3.15 MB / 57.33 dB；
  * 294 帧 544×960：preset 8 = 1.7 s、preset 6 = 3.7 s、preset 0 = 74 s（体积只
    再省 7%）—— 相对单段 80 分钟的渲染，编码耗时是零头；
  * ★ 参数表必须按编码器分开：libsvtav1 会**静默忽略**不认识的私有项，NVENC 却
    直接让 ``avcodec_open2`` 返回 22（Invalid argument）。所以 AV1 只传
    ``crf/preset/g/keyint_min``，x264 才传 ``bf/sc_threshold``。

**多视图拆分**：三张 2048×1088 的 Qwen 四视图拼贴，白底占 47--52%，整张走
``match`` 只剩 992×512（每格约 17 万像素）。**先切格再送**，每格按自己的比例各拿
一份面积预算，代价每格约 +500 参考 token。

★ 第 31 轮订正收益口径（原来这里写 "×3.1"）：那个数是**原型脚本**量出来的，
  生产日志（2026-12-06 16:09/16:14/16:26）三次都是「多视图拆分=replace：没检出
  可拆的拼贴」—— 线上从来没切过。真实素材实测：00013 没有竖缝（每列内容占比最低
  0.083）、00014 的段宽不等（506/370/207/386，一格越界就把能用的格子一起扔掉）、
  00005 检出的格子比例不合规。修好 ``_merge_short_runs`` + 加均匀网格兜底之后，
  能切开的两张是 **×2**（每视图 12.7 万 → 约 25 万像素），00005 仍然只能手工裁。
  另：三张真按 ×2 全切开时，追加视图的总像素会顶到出厂 ``ref_view_budget=3000``。

这个文件守九条：
  ① AV1 真编出来的流：codec / 10-bit / 颜色标记 / 关键帧间隔 / 音轨；
  ② 参数表分路：AV1 不得携带 x264 私有项；CRF 越低文件越大；
  ③ 五个新控件的容错：老工作流在那里存的是**空串**，不能让整个节点校验失败；
     其中 ref_anchor 的空串必须回落 **None**（不是 0.999）—— 进了 settings 就进缓存键；
  ④ schema：新控件必须**追加在末尾**（``widgets_values`` 是按位置对齐的）；
  ⑤ ``validate_inputs``：CRF 上界随编码器变（AV1 到 63，x264 到 51）；
  ⑥ 拼贴检测：缝路径只切"真有白缝、每格都合规"的图；均分兜底只在**两轴都看不出
     任何缝**且白底过线时上场，切点必须落在真空谷上。误切比不切更糟；
  ⑦ 拆分与 ``<Picture N>`` 改写**永远成对**：编号按列表位置而非槽号，
     脚本路径那几张也要跟着挪位，槽位已满 / 预算为 0 时一格都不追加；
  ⑧ ``ref_multiview=off`` 时取图结果与提示词逐字节不变（默认路径零影响）；
  ⑨ 参考锚定强度真把 ``minimax_visual_cond_noise_aug`` 写进 conditioning（键名写错
     不会报错，只会静默无效），且不填时一次都不写。

跑法（必须用 ComfyUI 的 venv）：
    <ComfyUI>/python_embeded/python.exe tests/test_v43_av1_multiview.py
"""
import ast
import os
import re
import shutil
import sys
import tempfile

import av
import torch

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PKG))
sys.path.insert(0, PKG)

from ComfyUI_Marquee_Director.marquee_director import director as DI  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import ref_images as RI  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import video_io as VI  # noqa: E402

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  [FAIL]", msg)
    return bool(cond)


AV1_DECODERS = ("av1", "libsvtav1", "libdav1d")


def _is_av1(name):
    """PyAV 报的是**解码器**名：本盘上是 libdav1d，别处可能是 av1/libsvtav1。

    断言写死一个名字会在别的 PyAV 构建里假失败；能确定的是"这条流是 AV1"。
    """
    return str(name or "").lower() in AV1_DECODERS


def _probe(path):
    container = av.open(path)
    stream = next(s for s in container.streams if s.type == "video")
    ctx = stream.codec_context
    info = {"codec": ctx.name, "pix_fmt": ctx.pix_fmt,
            "color_range": int(ctx.color_range), "colorspace": int(ctx.colorspace),
            "audio": any(s.type == "audio" for s in container.streams),
            "keyframes": [i for i, f in enumerate(container.decode(stream))
                          if f.key_frame]}
    container.close()
    return info


def _sheet(rows, cols, cell=300, gap=24, seed=3):
    """白底 ``rows x cols`` 网格拼贴，每格填一片内容（亮度 0.15--0.75）。"""
    h = rows * cell + (rows - 1) * gap
    w = cols * cell + (cols - 1) * gap
    img = torch.ones(1, h, w, 3)
    g = torch.Generator().manual_seed(seed)
    for r in range(rows):
        for c in range(cols):
            y0 = r * (cell + gap)
            x0 = c * (cell + gap)
            blob = torch.rand(cell, cell, 1, generator=g) * 0.6 + 0.15
            img[0, y0:y0 + cell, x0:x0 + cell, :] = blob
    return img


def _blank_cells(img, boxes):
    """把给定格子里的内容擦成纯白，用来构造"某格几乎没内容"的误切场景。"""
    out = img.clone()
    for (y0, y1, x0, x1) in boxes:
        out[0, y0:y1, x0:x1, :] = 1.0
    return out


def _sheet_margins(rows, cols, cell=380, gap=24, margin=80, seed=7):
    """**带白边**的网格拼贴 —— 真实四视图定妆照的形状（格间有白、四周也有白）。

    ``_sheet`` 那种贴边的网格白底只有 3%，走不到均匀网格兜底那道门
    （``REF_VIEW_UNIFORM_WHITE``）。
    """
    h = rows * cell + (rows - 1) * gap + 2 * margin
    w = cols * cell + (cols - 1) * gap + 2 * margin
    img = torch.ones(1, h, w, 3)
    g = torch.Generator().manual_seed(seed)
    for r in range(rows):
        for c in range(cols):
            y0 = margin + r * (cell + gap)
            x0 = margin + c * (cell + gap)
            img[0, y0:y0 + cell, x0:x0 + cell, :] = (
                torch.rand(cell, cell, 1, generator=g) * 0.6 + 0.15)
    return img


def _bridged(img, cell=380, gap=24, margin=80, bridge_h=60):
    """每条竖缝糊上一条 ``bridge_h`` 高的桥 → 竖缝从此不存在（现场 00013 的形状）。"""
    out = img.clone()
    h = int(out.shape[1])
    cols = int((int(out.shape[2]) - 2 * margin + gap) // (cell + gap))
    for c in range(1, cols):
        x0 = margin + c * cell + (c - 1) * gap
        out[0, h - bridge_h - margin:h - margin, x0:x0 + gap, :] = 0.4
    return out


# ---------------------------------------------------------------------------
# 合成素材
# ---------------------------------------------------------------------------
g_frames = torch.Generator().manual_seed(4)
FRAMES = torch.rand(40, 96, 128, 3, generator=g_frames)
AUDIO = {"waveform": (torch.rand(1, 2, 40 * 24, generator=g_frames) * 0.2) - 0.1,
         "sample_rate": 24000}
SHEET22 = _sheet(2, 2)                    # 4 格 × 300，缝宽 24 —— 该切
SHEET23 = _sheet(2, 3, cell=240)          # 格宽 240 < 256 —— 不该切
SHEET33 = _sheet(3, 3, cell=260)          # 9 格 > 6 —— 不该切
SHEET_WIDE = _sheet(2, 1, cell=760, gap=24, seed=8)   # 上下两格（每格 760×760）
PHOTO = torch.rand(1, 648, 648, 3, generator=g_frames)   # 内容连成一片 —— 不该切
# 现场 00013 那一类：白底拼贴，但每条竖缝都被人物/道具连住 → 缝路径空手，
# 只有均匀网格兜底切得开（第 31 轮加）。
BRIDGED = _bridged(_sheet_margins(1, 2, cell=380, gap=24, margin=80))
# 大片白底、内容只有一个居中块：均分的每一刀都落在这块上 → 必须否掉。
SINGLE_BLOB = torch.ones(1, 700, 700, 3)
SINGLE_BLOB[0, :, 250:450, :] = 0.4

tmp = tempfile.mkdtemp(prefix="marquee_v43_")
try:
    # ------------------------------------------------------------------
    print("① AV1 编码流：codec / 10-bit / 颜色标记 / GOP / 音轨")
    av1_path = os.path.join(tmp, "av1.mp4")
    VI._encode_av1(av1_path, FRAMES, AUDIO, crf=14, gop=12, preset=12)
    info = _probe(av1_path)
    check(_is_av1(info["codec"]),
          "AV1 流应是 AV1 家族（本机解码走 libdav1d），实得 %s" % info["codec"])
    check(info["pix_fmt"] == "yuv420p10le",
          "AV1 应走 10-bit（暗部斜坡的码字密度是 8-bit 的 4 倍），实得 %s"
          % info["pix_fmt"])
    check(int(info["color_range"]) == 1, "颜色范围应为 MPEG(1)，实得 %s"
          % info["color_range"])
    check(int(info["colorspace"]) == 1, "色彩空间应为 BT709_NCL(1)，实得 %s"
          % info["colorspace"])
    ks = info["keyframes"]
    check(ks and ks[0] == 0, "AV1 第 0 帧必须是关键帧")
    check(max([b - a for a, b in zip(ks, ks[1:])] or [0]) <= 12,
          "AV1 关键帧间隔应 ≤ 设定 GOP(12)，实得 %s" % ks)

    print("①-b save_clip(codec='av1') 也写音轨；默认仍是 h264 逐比特不变")
    clip_av1 = os.path.join(tmp, "clip_av1.mp4")
    VI.save_clip(clip_av1, FRAMES, AUDIO, codec="av1", crf=18,
                 preset=12, master_audio=False)
    info_av1 = _probe(clip_av1)
    check(_is_av1(info_av1["codec"]),
          "save_clip(codec='av1') 应产出 AV1，实得 %s" % info_av1["codec"])
    check(info_av1["audio"], "AV1 成片仍应带 AAC 音轨")
    clip_h264 = os.path.join(tmp, "clip_h264.mp4")
    VI.save_clip(clip_h264, FRAMES, AUDIO, crf=18, master_audio=False)
    check(_probe(clip_h264)["codec"] == "h264",
          "不传 codec 时必须仍是 H.264（老工作流默认行为不能变）")

    print("② 参数表分路 + CRF 单调")
    src_vi = open(os.path.join(PKG, "marquee_director", "video_io.py"),
                  encoding="utf-8").read()
    body = src_vi[src_vi.index("def _encode_video"):src_vi.index("def _encode_h264")]
    m = re.search(r"if is_av1:\s*(.*?)\n\s*else:", body, re.S)
    check(m is not None, "找不到 AV1 的参数表分支（_encode_video 结构变了）")
    if m:
        av1_block = m.group(1)
        for bad in ("bf", "sc_threshold", "tune", "film_grain"):
            check('"%s"' % bad not in av1_block,
                  "AV1 参数表不该带 x264/私有项 %r（NVENC 会因此 open2 失败，"
                  "SVT 也只是静默忽略）" % bad)
    # float→uint8 的取整方向：截断（裸 `.byte()`）实测吃掉 1.57 dB / 0.66 dB，
    # 体积不变（round_probe.py，2026-12-06）。这类"看不见的 1 级偏置"最容易回退。
    check("(rgb.float() * 255 + 0.5).floor()" in body,
          "_encode_video 的 float→uint8 必须四舍五入，不能向零截断")
    check("* 255).clamp(0, 255).byte()" not in body,
          "_encode_video 里不该再出现裸截断写法 `* 255).clamp(0, 255).byte()`")
    small = os.path.join(tmp, "av1_crf40.mp4")
    big = os.path.join(tmp, "av1_crf24.mp4")
    VI._encode_av1(small, FRAMES, None, crf=40, gop=24, preset=12)
    VI._encode_av1(big, FRAMES, None, crf=24, gop=24, preset=12)
    check(os.path.getsize(big) > os.path.getsize(small),
          "CRF 应从低到高让文件变小（crf24=%d vs crf40=%d）—— "
          "说明 crf 真的传给了 SVT-AV1"
          % (os.path.getsize(big), os.path.getsize(small)))

    # ------------------------------------------------------------------
    print("③ 后加控件的空串容错（老工作流在这些位置存 \"\"）")
    for value in ("", None, "  "):
        check(DI._coerce_out_codec(value) == "h264",
              "out_codec=%r 应回落 h264" % (value,))
        check(DI._coerce_av1_preset(value) == 6, "av1_preset=%r 应回落 6" % (value,))
        check(DI._coerce_ref_view_budget(value) == 3000,
              "ref_view_budget=%r 应回落 3000" % (value,))
        check(DI._coerce_ref_multiview(value) == "off",
              "ref_multiview=%r 应回落 off（它会改像素，绝不能默认开）" % (value,))
        # ★ ref_anchor 与上面四个不同：空必须回落 **None**（= 什么都不写），不是 0.999。
        #   写 0.999 就等于把它算进 segment_key 的 payload —— 每个既有会话升级后全量重渲。
        check(DI._coerce_ref_anchor(value) is None,
              "ref_anchor=%r 必须是 None（留空 = 不动核心默认，也不进缓存键）" % (value,))
    check(DI._coerce_ref_anchor("0") == 0.0 and DI._coerce_ref_anchor(1) == 1.0,
          "锚定强度边界 0 / 1 应通过")
    for bad in ("abc", 1.2, -0.1):
        try:
            DI._coerce_ref_anchor(bad)
            check(False, "ref_anchor=%r 应被拒绝（越界会写出无意义的 timestep 标签）"
                  % (bad,))
        except ValueError:
            pass
    check(DI._coerce_out_codec("AV1") == "av1", "大小写不敏感")
    check(DI._coerce_av1_preset("0") == 0 and DI._coerce_av1_preset(12) == 12,
          "preset 边界 0 / 12 应通过")
    check(DI._coerce_ref_view_budget(0) == 0, "预算 0 = 不限，应原样保留")
    for bad in ("abc", 13, -1):
        try:
            DI._coerce_av1_preset(bad)
            check(False, "av1_preset=%r 应被拒绝" % (bad,))
        except ValueError:
            pass
    for bad in ("abc", -5):
        try:
            DI._coerce_ref_view_budget(bad)
            check(False, "ref_view_budget=%r 应被拒绝" % (bad,))
        except ValueError:
            pass
    for bad in ("on", "split", "append2"):
        try:
            DI._coerce_ref_multiview(bad)
            check(False, "ref_multiview=%r 应被拒绝" % (bad,))
        except ValueError:
            pass
    try:
        DI._coerce_out_codec("hevc")
        check(False, "out_codec='hevc' 应被拒绝（没验过的编码器不冒充支持）")
    except ValueError:
        pass

    # ------------------------------------------------------------------
    print("④ schema：新控件必须追加在末尾 + 核心类型必须是 STRING/Combo")
    dsrc = open(os.path.join(PKG, "marquee_director", "director.py"),
                encoding="utf-8").read()
    names = re.findall(r'io\.\w+\.Input\(\s*\n?\s*"([a-z_0-9]+)"', dsrc)
    check(names[-5:] == ["out_codec", "av1_preset", "ref_multiview",
                         "ref_view_budget", "ref_anchor"],
          "五个新控件必须是 define_schema 输入的**最后五项**（widgets_values 按位置"
          "对齐，插在中间会让老工作流从这一点起所有控件串位）：实得 %s"
          % names[-5:])
    for pat, label in ((r'io\.String\.Input\(\s*\n?\s*"av1_preset"',
                        "av1_preset 核心类型必须是 STRING"),
                       (r'io\.String\.Input\(\s*\n?\s*"ref_view_budget"',
                        "ref_view_budget 核心类型必须是 STRING"),
                       (r'io\.String\.Input\(\s*\n?\s*"ref_anchor"',
                        "ref_anchor 核心类型必须是 STRING")):
        check(re.search(pat, dsrc), "%s（int('') 会在节点执行前炸）" % label)
    check(re.search(r'io\.String\.Input\(\s*\n?\s*"ref_anchor"'
                    r'[^)]*"widgetType": "FLOAT"', dsrc)
          and re.search(r'visual_cond_aug=ref_anchor', dsrc)
          and dsrc.count("if ref_anchor is not None:") == 1,
          "ref_anchor 前端是浮点框，且**只有填了才写** settings["
          "visual_cond_aug]（无条件写入 = 每个既有会话升级后全量重渲）")
    check(dsrc.count('"widgetType": "INT"') >= 3,
          "前端仍是数字输入框（h264_gop + 两个新数值控件）")
    check(re.search(r'io\.Combo\.Input\(\s*\n?\s*"out_codec"'
                    r'[^)]*options=\["h264", "av1"\], default="h264"', dsrc),
          "out_codec 应是 Combo，默认 h264")
    check(re.search(r'io\.Combo\.Input\(\s*\n?\s*"ref_multiview"'
                    r'[^)]*options=\["off", "append", "replace"\], default="off"',
                    dsrc),
          "ref_multiview 应是 Combo，默认 off")

    print("⑤ validate_inputs：CRF 上界随编码器变")
    Node = DI.H3DirectorNode
    check(Node.validate_inputs(crf=63.0, out_codec="av1") is True,
          "AV1 的 CRF 值域到 63（SVT-AV1），排队阶段不该拦")
    msg = Node.validate_inputs(crf=63.0, out_codec="h264")
    check(isinstance(msg, str) and "CRF" in msg,
          "x264 的 CRF 上界仍是 51，实得 %r" % msg)
    check(Node.validate_inputs(crf=51.0, out_codec="h264") is True,
          "x264 crf51 合法")
    check(Node.validate_inputs(crf=-1.0, out_codec="av1") is not True,
          "负 CRF 两种编码器都该拒")
    # 整条旧工作流：新控件全为空串，validate_inputs 必须放行
    check(Node.validate_inputs(crf=10.0, h264_gop="", av1_preset="",
                               ref_multiview="", ref_view_budget="",
                               out_codec="") is True,
          "老工作流（新控件为空串）应通过校验，否则节点根本没机会运行")
    check(Node.validate_inputs(av1_preset=13) is not True,
          "校验阶段也要拦住越界 preset")

    # ------------------------------------------------------------------
    print("⑥ 拼贴检测：只切真有白缝且每格合规的图")
    boxes = DI._ref_view_boxes(SHEET22)
    check(len(boxes) == 4, "2×2 拼贴应切出 4 格，实得 %s" % (boxes,))
    if len(boxes) == 4:
        ys = sorted({b[0] for b in boxes})
        xs = sorted({b[2] for b in boxes})
        check(len(ys) == 2 and len(xs) == 2,
              "格子边界应落在两条行列缝上：y=%s x=%s" % (ys, xs))
        for (y0, y1, x0, x1) in boxes:
            check(y1 - y0 >= 256 and x1 - x0 >= 256,
                  "每格每边应 ≥256，实得 %dx%d" % (x1 - x0, y1 - y0))
    check(DI._ref_view_boxes(PHOTO) == [], "实拍式连片内容不该被误切")
    check(DI._ref_view_boxes(SHEET23) == [], "有格边 <256 时整张不该切")
    check(DI._ref_view_boxes(SHEET33) == [], "9 格 > 上限 6，不该切")
    row_boxes = DI._ref_view_boxes(SHEET_WIDE)
    check(len(row_boxes) == 2, "上下两行的拼贴也要靠行投影切出来，实得 %s"
          % (row_boxes,))
    washed = _blank_cells(SHEET22, boxes[:1] or [(0, 1, 0, 1)])
    check(DI._ref_view_boxes(washed) == [],
          "有一格被擦白（fill<0.12）时整张不该切 —— 切出来是残缺图")
    # ★ 第 31 轮：均匀网格兜底只能在"看不出任何缝"时上场。上面那条 washed 就是
    #   这条规则的靶子 —— 漏了否决，兜底会把擦掉一格的 2×2 重新切成两个半空柱。
    bridged_boxes = DI._ref_view_boxes(BRIDGED)
    check(len(bridged_boxes) == 2,
          "竖缝被窄桥糊住（现场 00013 的形状）时均分兜底要切出 2 格，实得 %s"
          % (bridged_boxes,))
    check(DI._ref_view_boxes(SINGLE_BLOB) == [],
          "大片白底但只有一个居中块：均分切点落在人物上，必须否掉")
    check(DI._ref_view_boxes(PHOTO) == [], "实拍单图（白底不到 30%）连兜底那道门都进不去")
    split = DI._split_ref_views({2: SHEET22, 1: PHOTO})
    check(list(split) == [2], "只有拼贴槽进表，实得 %s" % list(split))
    if list(split) == [2]:
        cells = split[2]
        check(len(cells) == 4, "应给出 4 个单视图，实得 %d" % len(cells))
        check(all(t.ndim == 4 and t.shape[0] == 1 and t.shape[3] == 3
                  for t in cells), "每格都要保持 (N,H,W,3) 轴序")
        y0, y1, x0, x1 = DI._ref_view_boxes(SHEET22)[0]
        check(torch.equal(cells[0], SHEET22[:, y0:y1, x0:x1, :]),
              "拆分必须是**未经缩放的原图**切片（先缩放再切等于白切）")

    # ------------------------------------------------------------------
    print("⑦ 追加与 <Picture N> 改写成对：编号按列表位置，不按槽号")
    s2, s3 = SHEET22.clone(), _sheet(1, 2, cell=300, seed=5)
    v2 = DI._split_ref_views({2: SHEET22})[2]
    views = {2: v2}
    # 接的是槽 2、3（不是从 1 开始）：列表第 1 张就是槽 2。
    out, mapping, used = RI.plan_shot_references(
        [s2, s3], [2, 3], views, max_images=9)
    check(used == 3, "4 格里第 0 格就是原拼贴，应追加 3 张，实得 %d" % used)
    check(len(out) == 2 + used, "列表长度应 = 已接槽 + 追加，实得 %d" % len(out))
    check(mapping == {1: [1, 2, 3, 4], 2: [5]},
          "mapping 的键必须是**改写前的 <Picture N>**（槽 2 是列表第 1 张 → 键 1），"
          "实得 %s" % mapping)
    text = "A is <Picture 1>, B is <Picture 2>, C is <Picture 3>"
    new = RI.rewrite_picture_tags(text, mapping)
    check(new == ("A is <Picture 1><Picture 2><Picture 3><Picture 4>, "
                  "B is <Picture 5>, C is <Picture 3>"),
          "改写结果不符：槽 2 的标签展开成它的四格，槽 3 那张整体挪到 5，"
          "而根本不存在的 <Picture 3> 保持原样。实得 %r" % new)
    check(len(RI.PICTURE_TAG_RE.findall(new)) == 6,
          "改写后每个标签都要能落到一张真实存在的图上")

    print("⑦-b 脚本路径那几张（无槽号）只挪位、不展开")
    tail = torch.ones(1, 300, 300, 3)
    out2, mapping2, used2 = RI.plan_shot_references(
        [s2, tail], [1], views={1: v2}, max_images=9)
    check(used2 == 3 and len(out2) == 5, "应为 1 槽 + 3 格 + 1 张脚本图，实得 %d"
          % len(out2))
    check(out2[-1] is tail, "脚本路径那张要留在列表末尾")
    check(mapping2.get(2) == [5],
          "脚本图的编号必须从 2 挪到 5（否则 <Picture 2> 指到拆分出来的视图 = 换脸）"
          "，实得 %s" % mapping2.get(2))

    print("⑦-c 上限与预算只砍追加的视图，已接的槽永远保留")
    out3, mapping3, used3 = RI.plan_shot_references(
        [s2, s3], [2, 3], views, max_images=3)
    check(used3 == 1 and len(out3) == 3,
          "只剩 1 个空位时应只追加 1 格，实得 used=%d len=%d" % (used3, len(out3)))
    check(sorted(mapping3[1]) == [1, 2] and mapping3[2] == [3],
          "编号映射要与实际列表一致：实得 %s" % mapping3)
    check(len(out3) <= 3, "任何情况下都不能越过 max_images")
    out4, mapping4, used4 = RI.plan_shot_references(
        [s2, s3], [2, 3], views, max_images=9, token_budget=600,
        token_of=lambda t: RI.ref_token_cost(t.shape[2], t.shape[1]))
    check(used4 <= 1,
          "token 预算 600 之下每格约 800 token，应几乎不追加，实得 %d" % used4)
    check(len(out4) >= 2, "预算再紧也不能砍掉已接的槽")
    out5, mapping5, used5 = RI.plan_shot_references([s2, s3], [2, 3], {})
    check(out5 == [s2, s3] and mapping5 == {} and used5 == 0,
          "没有拆分结果（开关 off）时列表与编号逐字节不变")
    check(RI.rewrite_picture_tags(text, {}) == text,
          "空 mapping 时提示词必须一个字符都不动")

    # ------------------------------------------------------------------
    print("⑧ _prepare_shot_images 端到端：off 零影响 / append 提示词与图数对齐")
    pool = {2: SHEET22, 3: SHEET23}
    settings = {"width": 544, "height": 960}
    prompt = "Subject <Picture 1> walks into <Picture 2>"

    def run(mode, budget=3000):
        item = {"shot": {"ref_images": [2, 3]}, "prompt": prompt}
        warns = []
        views = (DI._split_ref_views(pool)
                 if mode in ("append", "replace") else {})
        images = DI._prepare_shot_images(
            {}, item, pool, settings, "match", warns, [], set(), set(), 1,
            ref_views=views, ref_view_budget=budget, ref_view_mode=mode)
        return images, item, warns

    imgs_off, item_off, warns_off = run("off")
    check(len(imgs_off) == 2, "off 时应取到两张（槽 2、3），实得 %d" % len(imgs_off))
    check(item_off["prompt"] == prompt, "off 时提示词必须不动")
    check(not any("多视图" in w for w in warns_off), "off 时不该播拆分告警")

    imgs_app, item_app, warns_app = run("append")
    tags = RI.PICTURE_TAG_RE.findall(item_app["prompt"])
    check(len(imgs_app) >= 2, "append 后图数不能少于已接槽数")
    check(len(imgs_app) <= RI.MAX_REFERENCE_IMAGES,
          "append 后仍要守住官方 9 张上限，实得 %d" % len(imgs_app))
    check(all(1 <= int(t) <= len(imgs_app) for t in tags),
          "改写后的每个 <Picture N> 都必须指向真实存在的图，实得 %s / %d 张"
          % (tags, len(imgs_app)))
    check(any("多视图" in w for w in warns_app) or len(imgs_app) == 2,
          "追加成功要在报告里留话；一格都没追加则说明预算/合规判据起作用了")

    imgs_rep, item_rep, _ = run("replace", budget=3000)
    check(len(imgs_rep) == len(imgs_app) or len(imgs_rep) == 2,
          "replace 与 append 的差别只在整张拼贴换成第一格：图数应同量级"
          "（append=%d replace=%d）" % (len(imgs_app), len(imgs_rep)))
    check(all(1 <= int(t) <= len(imgs_rep)
              for t in RI.PICTURE_TAG_RE.findall(item_rep["prompt"])),
          "replace 的编号同样不能悬空")

    print("⑧-b 幂等：修复路径再过一次同一个 item，不能展开第二遍")
    prompt_once = item_app["prompt"]
    raw_once = item_app.get("prompt_raw")
    check(raw_once == prompt, "第一次改写必须把原提示词留在 prompt_raw")
    again = DI._prepare_shot_images(
        {}, item_app, pool, settings, "match", [], [], set(), set(), 1,
        ref_views=DI._split_ref_views(pool), ref_view_budget=3000,
        ref_view_mode="append")
    check(item_app["prompt"] == prompt_once,
          "第二次改写必须从 prompt_raw 重放，不能把已经展开的标签再展开一次："
          "%r" % item_app["prompt"])
    check(len(again) == len(imgs_app), "重放不能改变取图数量")

    print("⑧-c 预算为 0（=不限）时仍要守住 9 张上限")
    imgs_many, item_many, _ = run("append", budget=0)
    check(len(imgs_many) <= RI.MAX_REFERENCE_IMAGES,
          "预算不限时靠 max_images 兜住，实得 %d" % len(imgs_many))
    check(all(1 <= int(t) <= len(imgs_many)
              for t in RI.PICTURE_TAG_RE.findall(item_many["prompt"])),
          "不限预算的改写同样不能悬空")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("⑨ 参考锚定强度：填了才把 minimax_visual_cond_noise_aug 写进 conditioning")
# engine 是重模块（要 comfy），这里只把那一个函数抠出来跑 —— 与
# tests/test_v25_fixes.py 同一口径，桩照抄核心的返回元数 (positive, latent)。
import ast
import types as _types
_esrc = open(os.path.join(PKG, "marquee_director", "engine.py"),
             encoding="utf-8").read()
_fn = next(n for n in ast.parse(_esrc).body
           if isinstance(n, ast.FunctionDef) and n.name == "_reference_conditioning")
_calls = []


def _set_values(cond, kv):
    _calls.append(dict(kv))
    return cond


_ns = {"MiniMaxH3ReferenceToVideo": _types.SimpleNamespace(
           execute=lambda **kw: ("cond", "lat")),
       "node_helpers": _types.SimpleNamespace(
           conditioning_set_values=_set_values)}
exec(compile(ast.fix_missing_locations(
    ast.Module(body=[_fn], type_ignores=[])), "engine.py", "exec"), _ns)
_seg = {"images": ["i1"], "videos": [], "video_audios": [], "audios": [],
        "prompt": "p", "length": 39}
_set = {"clip": "c", "vae": "v", "audio_vae": "av", "width": 64, "height": 64,
        "ref_image_size": "match"}
_ret = _ns["_reference_conditioning"](_set, _seg)
check(_ret == ("cond", "lat") and not _calls,
      "没填这个开关 → 一次都不写，返回值仍是 (positive, latent)：实得 %r / 调用 %r"
      % (_ret, _calls))
_ns["_reference_conditioning"](dict(_set, visual_cond_aug=0.9), _seg)
check(_calls[-1:] == [{"minimax_visual_cond_noise_aug": 0.9}],
      "填 0.9 → 核心的键名与数值必须原样抵达 conditioning（键名写错=静默无效）：%r"
      % (list(_calls[-1:]),))
_ns["_reference_conditioning"](dict(_set, visual_cond_aug="0.75"), _seg)
check(_calls[-1] == {"minimax_visual_cond_noise_aug": 0.75},
      "控件是 STRING，字符串数值也得 float 化：%r" % (_calls[-1],))

if FAIL:
    print("\n发现 %d 处问题：" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("\n全部通过：AV1 交付契约成立，多视图拆分与 <Picture N> 改写成对且不悬空，"
      "锚定强度只在填了时才动 conditioning 与缓存键。")
