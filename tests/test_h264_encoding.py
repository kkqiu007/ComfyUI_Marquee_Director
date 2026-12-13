# -*- coding: utf-8 -*-
"""2026-11-29 回归：H.264 短 GOP / 无 B 帧，消除成片的小方块花屏。

背景：ComfyUI 的 ``VideoFromComponents.save_to`` 用 libx264 默认值
（keyint=250、bframes=3）。8 秒段只有段首一个 IDR，拼接处快运动或硬切时
P/B 帧参考跟不上，解码出来就是 16×16 的宏块花屏。本包改用自己的编码器：
每 fps 帧一个 IDR、默认关 B 帧、显式 BT.709/MPEG 颜色标记。

这个文件守四条：
  ① 视频流 pix_fmt=yuv420p、无 B 帧、颜色标记正确；
  ② 关键帧间隔不超过设定的 GOP；0 = 回到上游默认 250；
  ③ save_clip 走新编码器且仍写 AAC 音轨；
  ④ join 的惰性 _StreamedFrames 路径也走新编码器（成片同样无 B 帧）。

跑法（必须用 ComfyUI 的 venv）：
    <ComfyUI>/.venv/Scripts/python.exe tests/test_h264_encoding.py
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

from ComfyUI_Marquee_Director.marquee_director import video_io as VI  # noqa: E402

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  [FAIL]", msg)
    return cond


def _probe(path):
    container = av.open(path)
    stream = next(s for s in container.streams if s.type == "video")
    ctx = stream.codec_context
    info = {"pix_fmt": ctx.pix_fmt, "bframes": ctx.has_b_frames,
            "color_range": ctx.color_range, "colorspace": ctx.colorspace}
    info["keyframes"] = [i for i, f in enumerate(container.decode(stream))
                         if f.key_frame]
    container.close()
    return info


tmp = tempfile.mkdtemp(prefix="marquee_h264_")
try:
    n, h, w = 60, 64, 96
    g = torch.Generator().manual_seed(11)
    frames = torch.rand(n, h, w, 3, generator=g)
    clip = os.path.join(tmp, "seg_01.mp4")
    audio = {"waveform": torch.zeros(1, 2, n * 24), "sample_rate": 24000}

    print("① 编码格式 / B 帧 / 颜色标记")
    VI.save_clip(clip, frames, audio)
    info = _probe(clip)
    check(info["pix_fmt"] == "yuv420p", "pix_fmt 应为 yuv420p，实得 %s" % info["pix_fmt"])
    check(not info["bframes"], "默认不应有 B 帧")
    check(int(info["color_range"]) == 1, "颜色范围应为 MPEG(1)，实得 %s" % info["color_range"])
    check(int(info["colorspace"]) == 1, "色彩空间应为 BT709_NCL(1)，实得 %s" % info["colorspace"])

    print("② 关键帧间隔 / GOP=0 回退上游默认")
    gaps = [b - a for a, b in zip(info["keyframes"], info["keyframes"][1:])]
    check(info["keyframes"][0] == 0, "第 0 帧必须是关键帧")
    check(max(gaps or [0]) <= 24, "关键帧间隔应 ≤24，实得 %s" % gaps)
    gop0 = os.path.join(tmp, "gop0.mp4")
    VI._encode_h264(gop0, frames, None, gop=0)
    info0 = _probe(gop0)
    check(info0["keyframes"] == [0], "gop=0 应回到 libx264 默认 250，60 帧片只有首帧 IDR")

    print("③ save_clip 音轨")
    c = av.open(clip)
    check(any(s.type == "audio" for s in c.streams), "save_clip 应写入 AAC 音轨")
    c.close()

    print("③-b AAC 码率：默认 192 kbps，0 回到编码器默认（第 22 轮）")
    # 静音轨会被 AAC 压到几百 bps，量不出码率差异 —— 用噪声轨。
    g2 = torch.Generator().manual_seed(7)
    noise = (torch.rand(1, 2, n * 24, generator=g2) * 0.2) - 0.1
    noisy = {"waveform": noise, "sample_rate": 24000}
    got = {}
    for kbps in (0, 192):
        saved = VI.AAC_KBPS
        VI.AAC_KBPS = kbps
        try:
            p = os.path.join(tmp, "aac_%d.mp4" % kbps)
            VI._encode_h264(p, frames, noisy, crf=20)
            cc = av.open(p)
            got[kbps] = (cc.streams.audio[0].codec_context.bit_rate,
                         os.path.getsize(p))
            cc.close()
        finally:
            VI.AAC_KBPS = saved
    check(VI.AAC_KBPS == 192, "AAC_KBPS 默认值应为 192，实得 %r" % (VI.AAC_KBPS,))
    check(got[192][0] > got[0][0] * 1.3,
          "192 kbps 档实测码率应明显高于默认档：%r vs %r" % (got[192][0], got[0][0]))
    check(got[192][1] > got[0][1],
          "192 kbps 档文件应更大：%r vs %r" % (got[192][1], got[0][1]))

    print("④ join 的流式路径")
    second = os.path.join(tmp, "seg_02.mp4")
    VI.save_clip(second, frames * 0.5, audio)
    film = os.path.join(tmp, "film.mp4")
    out, total = VI.join([(clip, 0), (second, 10)], film, crf=18)
    check(total == 2 * n - 10, "成片帧数应为 %d，实得 %d" % (2 * n - 10, total))
    info_film = _probe(out)
    check(not info_film["bframes"], "成片也不应有 B 帧")
    check(info_film["keyframes"][0] == 0, "成片第 0 帧必须是关键帧")

    print("⑤ 老工作流空串 GOP：不能让整个 H3Director 校验失败")
    src = open(os.path.join(PKG, "marquee_director", "director.py"),
               encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "_coerce_h264_gop")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<director>", "exec"), ns)
    coerce = ns["_coerce_h264_gop"]
    check(coerce("") == 24, "空串应回落默认 24")
    check(coerce("  ") == 24, "纯空格应回落默认 24")
    check(coerce(None) == 24, "None 应回落默认 24")
    check(coerce(24) == 24 and coerce("0") == 0, "数字/数字串按原值解析")
    check(coerce(600) == 600, "上边界 600 应通过")
    for bad in ("abc", 601, -1):
        try:
            coerce(bad)
            check(False, "%r 应被拒绝" % bad)
        except ValueError:
            pass
    check(bool(re.search(r'io\.String\.Input\(\s*"h264_gop"', src)),
          "h264_gop 核心 IO 类型必须是 STRING（str('') 安全）")
    check(not bool(re.search(r'io\.Int\.Input\(\s*"h264_gop"', src)),
          "h264_gop 不应再用 INT（int('') 会在节点执行前炸）")
    check('"widgetType": "INT"' in src, "前端仍应是数字输入框")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

if FAIL:
    print("\n发现 %d 处问题：" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("\n全部通过：H.264 短 GOP / 无 B 帧编码契约成立。")
