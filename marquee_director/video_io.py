"""Reading and writing the session's clips.

Segments are held on disk as ordinary mp4s so they can be scrubbed, dragged into
an editor, or handed back to the repair node. They are written at CRF 10 -- near
enough to lossless that a re-anchored tail measures the same ~30 dB as a plain VAE
round trip, which is the accuracy the seamless join depends on.

"Near enough" is doing work in that sentence, though: the join decodes those mp4s
and encodes them *again* at CRF 14, so the finished film carries two generations of
loss per segment while the raw decode only ever saw one. ``lossless_frames`` on
``save_clip`` puts a bit-exact FFV1 sidecar next to the mp4 and ``load_clip`` reads
that instead, dropping the film back to the single encode it was always going to
need. Audio already solved this with the WAV sidecar; this is the video half.
"""

import math
import os
import time
from fractions import Fraction

import av
import comfy.utils
import numpy as np
import torch

from comfy_api.input_impl import VideoFromComponents, VideoFromFile
from comfy_api.util import VideoCodec, VideoComponents, VideoContainer

from . import audio_master
from . import frames_cache
from .core.grid import FPS
from .core.env import (
    env_float,
    env_int,
)
from .core.log import (
    log,
    warn,
)

SEGMENT_CRF = 10.0

# ---------------------------------------------------------------------------
# H.264 编码：短 GOP + 无 B 帧，堵住拼接处的 16×16 小方块花屏
# ---------------------------------------------------------------------------
#: ComfyUI 自带的 ``VideoFromComponents.save_to`` 用 libx264 的**默认值**：
#: keyint=250、bframes=3。8 秒段（192 帧）往往只有段首一个 IDR，拼接处的
#: 快速运动 / 硬切只能靠 P/B 帧预测；参考帧一旦对不上，解码出来的就是
#: 16×16 的宏块花屏 —— 正是"渲染输出视频里的小方块"。
#:
#: 这里在本包内自己编码：每 ``fps`` 帧一个 IDR、默认关掉 B 帧、显式打上
#: BT.709 / MPEG（limited）颜色标记。**不碰 comfy_api 源码** —— Desktop 更新
#: 会把 core 文件还原（见 __init__.py 里 TE 预取 shim 的同款理由）。
#: 编码参数可用环境变量覆盖；0 / 负数表示回到上游默认值。
#:
#: ★ 一律走 :func:`core.env.env_int` / :func:`core.env.env_float`：这些求值发生在
#:   **import 期**，`MARQUEE_H264_GOP=abc` 用裸 ``int()`` 会让整个节点包 import
#:   失败（ComfyUI 只报一句 import failed，所有 H3 节点从菜单里消失），而写这个
#:   变量的人本意只是调一个编码参数。GOP 另外钳到 ``lo=0``：负数进 x264 的
#:   ``keyint`` 是非法值，会让首次编码抛异常、静默回落到 comfy_api 的长 GOP 路径
#:   —— 也就是把这里注释里那条花屏防线整条关掉，还不留日志。
H264_GOP = env_int("MARQUEE_H264_GOP", 24, lo=0)
H264_BFRAMES = env_int("MARQUEE_H264_BFRAMES", 0, lo=0, hi=8)
H264_PRESET = str(os.environ.get("MARQUEE_H264_PRESET") or "medium").strip() or "medium"

#: ---------------------------------------------------------------------------
#: AV1（SVT-AV1）成片档位 —— 2026-12-06 第 29 轮，实测出来的三个数
#: ---------------------------------------------------------------------------
#: 本机 PyAV 19.0.2 / libavcodec 63.1.102 的编码器实测（``av1_probe.py``）：
#:   ``libsvtav1`` ✅（``av1`` 是它的别名）、``av1_nvenc`` ✅、
#:   ``libaom-av1`` ❌ 没有、``rav1e`` ❌ 没有。
#:   → 所以本包只认 SVT-AV1，抄上游"libaom 更高画质"的攻略在这台机器上会直接崩。
#:   ``yuv420p10le`` 在 MP4 / WebM / MKV 三种容器都能写、都能读回来。
#:   私有选项里**只有 ``g`` 真的改变关键帧数**（``keyint_min``/``sc_threshold``/
#:   ``bf`` 单独传不报错也不改变观测结果）；``b=``（码率模式）会让
#:   ``avcodec_open2`` 直接返回 EINVAL —— 所以 CRF-only，别给码率上限。
#:   preset 的耗时差是真实的：48 帧 256×144 上 preset 0 = 8.9 s、6 = 0.31 s、
#:   12 = 0.13 s，而 crf 22 下 12 反而比 8 更大更糊。**0 是给"不在乎时间"的
#:   母带用的，不是给 8GB 笔记本的**（那条链的墙钟被 70 分钟的 VAE 解码支配，
#:   但 CPU 慢档还要搬运 38 GB 权重）。
#: CRF 14：暗场带状的止损点。第 28 轮实测成片 Y 只有 16--46（只用了 13.7% 量程），
#: 8-bit + CRF14 在这种平坦斜坡上必然出带状；10-bit 把同一斜坡摊到 4 倍码字上。
#: ★ 10-bit 的 CRF 比 8-bit **更激进**（同样数值下量化误差更大，AOM 的 AV1 比特流
#:   工具页明确写了这点），所以从 8-bit 的"透明档 15--17"往下取到 14。
#: 覆盖口径：面板「成片画质」的 crf 优先；否则 ``MARQUEE_AV1_CRF``。
AV1_CRF = env_float("MARQUEE_AV1_CRF", 14.0, lo=0.0, hi=63.0)
#: preset 6 = SVT 的"平衡"档，也是 ComfyUI 核心 SaveWEBM 自己选的那个数
#: （comfy_extras/nodes_video.py:62 ``stream.options["preset"] = "6"``）。
#: 0--4 在 1080p 级别会慢到不像同一条链，12 明显更糊（见上面的实测）。
AV1_PRESET = env_int("MARQUEE_AV1_PRESET", 6, lo=0, hi=12)
#: SVT-AV1 清晰度与细节保留参数：默认关闭 PSNR 过度平滑，开启 variance boost 与
#: sharpness=2（2026-12-25 实测 32 帧 seg_01 FFV1 lap=90.40：无参数 crf10 p6 掉到
#: 84.71 / crf14 p6 掉到 81.66，加此参数后 crf10 p6 恢复至 90.87）。
#: 设为空串 ``MARQUEE_AV1_SVT_PARAMS=""`` 可回退 SVT-AV1 默认行为。
AV1_SVT_PARAMS = str(
    os.environ.get("MARQUEE_AV1_SVT_PARAMS",
                   "tune=0:enable-variance-boost=1:sharpness=2")
).strip()

#: 成片原本是 crf14。降到 10 与段缓存同档，少一代量化；仍可用 Director 的
#: 「成片画质」控件或 MARQUEE_JOIN_CRF 覆盖。
FILM_CRF = env_float("MARQUEE_JOIN_CRF", 10.0, lo=0.0, hi=51.0)

#: BT.709 non-constant luminance，与 comfy_api 的 set_video_color_properties 同值。
_BT709_NCL = 1

#: 段缓存 / 成片的 AAC 码率（kbps）。**0 = 回到 libavcodec 的默认 128 kbps。**
#:
#: ★ 2026-12-06（第 22 轮）：整条交付链上音轨一直是最细的那一根 —— 视频是
#:   CRF 10 / 7--8 Mbps，音轨却是 ``add_stream("aac", ...)`` 不带 ``bit_rate``
#:   时 libavcodec 自己挑的 **128 kbps @ 32 kHz 立体声**。实测盘上的
#:   ``seg_01.mp4`` 就是 129012 bps、``seg_02.mp4`` 是 128745 bps。
#:   32 kHz 下 128 kbps 折合每样本每声道约 2 bit：对白齿音、镲片、低频冲击
#:   都在这里先糊一层，而这一步的损失在拼接/母带之后**再也补不回来**
#:   （母带是浮点，编码器是有损终态）。
#:   192 kbps 折合约 3 bit/样本/声道，是 32 kHz AAC-LC 的常见透明档；文件只
#:   多约 0.8 MB / 10 秒，相对 7 Mbps 的视频流是 1% 量级。
#:
#: ★ 只影响**新编码的段与成片**：已渲好的段文件一个字节都不动，也不需要重渲
#:   —— 缓存键里没有音频码率这一项（它是编码器参数，不是渲染输入）。
#:   想要旧行为：``MARQUEE_AAC_KBPS=0``。
AAC_KBPS = env_int("MARQUEE_AAC_KBPS", 192, lo=0, hi=512)


def _encode_video(path, images, audio, fps=FPS, crf=SEGMENT_CRF,
                  gop=None, bframes=None, preset=None,
                  codec="libx264", ten_bit=None):
    """把一段 RGB 帧编成 MP4。``codec`` 决定参数表与像素格式，其余口径两条路共用。

    ``images`` 可以是 4-D float tensor，也可以是 ``_StreamedFrames`` 那种只提供
    ``.shape`` 和迭代的惰性批次 —— 与 ComfyUI ``save_to`` 的依赖面保持一致，
    所以拼接仍然可以一段一段地喂，不必把整条片子摊进内存。

    失败时抛异常，由调用方决定是否回落到 ``VideoFromComponents.save_to``：
    成片比编码参数重要，不能因为一个编码器选项让整条链交付不出来。
    """
    import av
    from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc

    is_av1 = codec in ("libsvtav1", "av1", "av1_nvenc")
    if ten_bit is None:
        # ★ 10-bit 只对 AV1 开：实测本机 PyAV 的 libsvtav1 接受 yuv420p10le 且能塞进
        #   MP4（av1_probe.py，2026-12-06）。开它的理由不是"参数更好看"，而是第 28 轮
        #   量到的病灶 —— seg_01 的 Y 平面只有 16--46，中间调 28 级，8-bit 量化在
        #   暗部直接给出可见带状；10-bit 把同一斜坡摊到 4 倍码字上。
        ten_bit = bool(is_av1)
    elif bool(ten_bit) and not is_av1:
        # ★ 第 31 轮订正：原来这句注释写的是"libx264 的 High 档不支持
        #   yuv420p10le"——**错**，本 PyAV 构建实测编得出来（glass_encode_ab.py，
        #   2026-12-06）。仍然回落 8-bit 的真实理由是两条：① 10-bit H.264 要
        #   High10 解码端，手机/网页播放器的兼容性不是我们能一句话保证的交付面；
        #   ② 量过了 —— 10-bit **没有**把色度高频买回来（成片保留率 0.713 那档
        #   损失是 4:2:0 子采样本身，不是位深）。要 10-bit 请走 AV1。
        ten_bit = False

    # 0 = 显式回到 libx264 的 keyint 默认值 250（面板「关键帧间隔」的 0 档）。
    # ★ 环境变量进来的值也要过同一条规则，否则 ``MARQUEE_H264_GOP=0`` 表示
    #   「用默认」而 ``gop=0`` 表示「回到 250」，同一个 0 两种含义，短 GOP 这层
    #   防线会随调用路径漂移。
    gop = H264_GOP if gop is None else int(gop)
    gop = 250 if gop <= 0 else gop
    rate = Fraction(round(float(fps) * 1000), 1000)
    n = int(images.shape[0])
    height, width = int(images.shape[1]), int(images.shape[2])
    pix_fmt = "yuv420p10le" if ten_bit else "yuv420p"

    if is_av1:
        preset = AV1_PRESET if preset is None else int(preset)
        crf = AV1_CRF if crf is None else float(crf)
        options = {
            "crf": str(crf),
            # ★ ``preset`` 只对 AV1 传**数字**：它在 SVT-AV1 里是私有编码选项
            #   （0--12），而在通用 AVOptions 层它是 muxer 的 ``-preset`` 名字，
            #   给非 AV1 编码器传数字会串到容器那层去。
            "preset": str(int(preset)),
            # 实测 ``g`` 是唯一能改变关键帧数的控件（48 帧 + g=24 → 2 个关键帧），
            # 但 ffmpeg 7/8 的 AV1 封装**不会**像 x264 那样自动抬高 min-keyint，
            # 只给 ``g`` 有让关键帧变稀的风险 —— 所以 keyint_min 显式钉成同一个值。
            "g": str(gop),
            "keyint_min": str(gop),
        }
        if codec in ("libsvtav1", "av1") and AV1_SVT_PARAMS:
            options["svtav1-params"] = AV1_SVT_PARAMS
        # ★ 刻意**不传** ``film_grain`` / ``sc_threshold`` / ``log_complexity``：
        #   实测这三个在 PyAV 19 + libavcodec 63 上"不报错但也不改变任何观测结果"，
        #   而 PyAV 遇到未知私有选项只打日志、不抛异常（静默生效失败）。
        #   写进参数表会让人以为调过它。要开 SVT 的私参请走 ``svtav1-params`` 串。
    else:
        bframes = H264_BFRAMES if bframes is None else max(0, int(bframes))
        preset = H264_PRESET if preset is None else str(preset)
        options = {
            "crf": str(float(crf)),
            "preset": preset,
            "g": str(gop),
            "keyint_min": str(max(1, gop // 2)),
            "bf": str(bframes),
            "sc_threshold": "40",     # 场景切换强制插 IDR，硬切处不靠 P 帧跨过去
        }

    with av.open(path, "w", format="mp4",
                 options={"movflags": "use_metadata_tags+faststart"}) as output:
        stream = output.add_stream(codec, rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, pix_fmt
        stream.options = options
        ctx = stream.codec_context
        ctx.color_primaries = ColorPrimaries.BT709
        ctx.color_trc = ColorTrc.BT709
        ctx.colorspace = _BT709_NCL
        ctx.color_range = ColorRange.MPEG

        # MP4 音轨与上游 save_to 同口径：AAC、源采样率、按帧数截到画面时长。
        audio_stream = None
        waveform = None
        layout = "stereo"
        sr = 0
        if isinstance(audio, dict) and audio.get("waveform") is not None:
            try:
                sr = int(audio.get("sample_rate") or 0)
            except (TypeError, ValueError):
                sr = 0
            if sr > 0:
                waveform = audio["waveform"]
                if hasattr(waveform, "detach"):
                    waveform = waveform.detach().cpu()
                if waveform.ndim == 2:
                    waveform = waveform[None, ...]
                if waveform.ndim == 3:
                    waveform = waveform[0]
                want = math.ceil(sr / float(rate) * n)
                waveform = waveform[:, :want]
                layout = {1: "mono", 2: "stereo", 6: "5.1"}.get(
                    int(waveform.shape[0]), "stereo")
                audio_stream = output.add_stream("aac", rate=sr, layout=layout)
                # ★ 不设 bit_rate 时 libavcodec 自己挑 128 kbps（见 AAC_KBPS 注释）。
                #   设不上就退回默认 —— 码率是锦上添花，不能让整段编码失败。
                if AAC_KBPS > 0:
                    try:
                        audio_stream.codec_context.bit_rate = int(AAC_KBPS) * 1000
                    except Exception:                        # pragma: no cover
                        warn("AAC 码率设不上（%d kbps），用编码器默认值", AAC_KBPS)

        for frame in images:
            rgb = frame[..., :3]
            if hasattr(rgb, "detach"):
                rgb = rgb.detach().cpu()
            if getattr(rgb, "dtype", None) == torch.uint8:
                img = rgb.numpy() if hasattr(rgb, "numpy") else np.asarray(rgb)
            else:
                # ★ **四舍五入，不是截断**：原本直接 ``* 255).byte()``，而
                #   ``byte()`` 是向零取整。同一批帧、同一个编码器、只改这一行
                #   （round_probe.py，2026-12-06）：x264 crf10 PSNR 39.73 → 41.30
                #   dB，SVT-AV1 crf14 43.68 → 44.34 dB，体积几乎不变（x264 两跑
                #   都是 3.61 MB）。截断给每个像素强加一层 −1 级偏置，编码器把它
                #   当真实细节去还原，换来的是纯损失。用 ``+ 0.5).floor()`` 不用
                #   ``round()``：向上取半，与上面那组测量的口径严格一致。
                img = (rgb.float() * 255 + 0.5).floor().clamp(
                    0, 255).byte().numpy()
            img = np.ascontiguousarray(img, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            try:
                vf = vf.reformat(format=pix_fmt, dst_colorspace=_BT709_NCL)
            except (TypeError, ValueError):
                vf = vf.reformat(format=pix_fmt)
            vf.color_primaries = ColorPrimaries.BT709
            vf.color_trc = ColorTrc.BT709
            vf.colorspace = _BT709_NCL
            vf.color_range = ColorRange.MPEG
            for packet in stream.encode(vf):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)

        if audio_stream is not None:
            af = av.AudioFrame.from_ndarray(
                waveform.float().cpu().contiguous().numpy(),
                format="fltp", layout=layout)
            af.sample_rate = sr
            af.pts = 0
            for packet in audio_stream.encode(af):
                output.mux(packet)
            for packet in audio_stream.encode(None):
                output.mux(packet)
    return path


def _encode_h264(path, images, audio, fps=FPS, crf=SEGMENT_CRF,
                 gop=None, bframes=None, preset=None):
    """H.264 入口（薄封装，签名与老测试/老调用方保持一致）。"""
    return _encode_video(path, images, audio, fps=fps, crf=crf, gop=gop,
                         bframes=bframes, preset=preset, codec="libx264")


def _encode_av1(path, images, audio, fps=FPS, crf=None, gop=None, preset=None):
    """AV1（SVT-AV1）入口。CRF 默认取 ``AV1_CRF``（14）、10-bit、无码率上限模式。

    ★ 与 H.264 那条防线同源：每 ``gop`` 帧一个关键帧（实测 ``g`` 有效），
      拼接处的快运动因此不会只靠一个段首参考帧。AV1 的 B 帧由 SVT 自己按
      预设决定（``tune=PSNR / random access``），本包不再干预 —— 实测传
      ``bf`` 不会报错也没有可观测差异，写进参数表只会让人以为它生效了。
    """
    return _encode_video(path, images, audio, fps=fps, crf=crf, gop=gop,
                         preset=preset, codec="libsvtav1")


def _save_h264(path, images, audio, fps, crf,
               gop=None, bframes=None, preset=None):
    """优先用本包的短-GOP 编码器；任何意外都退回 ComfyUI 官方路径。"""
    try:
        return _encode_h264(path, images, audio, fps=fps, crf=crf,
                            gop=gop, bframes=bframes, preset=preset)
    except Exception as exc:                             # pragma: no cover - 兜底
        warn("H.264 短 GOP 编码失败（%s: %s）—— 回落到 ComfyUI 默认编码",
             type(exc).__name__, exc)
        components = VideoComponents(images=images, audio=audio,
                                     frame_rate=Fraction(fps))
        VideoFromComponents(components).save_to(
            path, format=VideoContainer.MP4, codec=VideoCodec.H264, crf=crf)
        return path


def _save_av1(path, images, audio, fps, crf, gop=None, preset=None):
    """AV1 优先，失败回落 **H.264 短 GOP**，最后才是 ComfyUI 默认路径。

    两级回落是刻意的：AV1 只在盘上没有编码器 / 参数被上游改掉时才会崩，而
    "交付一条 H.264 成片"永远好过"交付一条失败"。回落会打日志 —— 成片编码
    换了口径必须让人知道，不能静默。
    """
    try:
        return _encode_av1(path, images, audio, fps=fps, crf=crf,
                           gop=gop, preset=preset)
    except Exception as exc:                             # pragma: no cover - 兜底
        warn("AV1(libsvtav1) 编码失败（%s: %s）—— 回落到本包 H.264 短 GOP",
             type(exc).__name__, exc)
        return _save_h264(path, images, audio, fps, crf, gop=gop, preset=None)


def _save_clip_codec(path, images, audio, fps, crf, codec,
                     gop=None, bframes=None, preset=None):
    """按 ``codec``（``h264`` / ``av1``）分派，其它值一律按 h264 处理。"""
    if str(codec or "").strip().lower() in ("av1", "libsvtav1", "svtav1"):
        return _save_av1(path, images, audio, fps, crf, gop=gop, preset=preset)
    return _save_h264(path, images, audio, fps, crf,
                      gop=gop, bframes=bframes, preset=preset)



# ---------------------------------------------------------------------------
# 接缝音频焊接（2026-09-29，吸收 ComfyUI-H3-Multishot v2.7 的 40 ms seam weld）
# ---------------------------------------------------------------------------
#: 每侧淡出/淡入宽度（毫秒）。设 0（或 MARQUEE_SEAM_WELD_MS=0）关闭。
#:
#: ★ 2026-12-04 由 20.0 改成 2.0 —— 这是本次实测里**最响的那一声**。
#:
#: 原注释说 20+20 = 40 ms「与 H3-Multishot 的 seam weld 同宽」。那个 40 ms 在
#: 原版里是**交叉淡化**：两段音频重叠 40 ms 一起播，电平连续。这里做不到重叠
#: （接缝按帧精确对齐、不能缩短），于是改成「前段末尾淡出到 0 + 后段开头从 0
#: 淡入」。**同样 40 ms，但中间是 40 ms 的数字静音** —— 注释说的「过渡」在代码里
#: 是一个坑。实测成片四道接缝，每一道中间都掉 31.6-38.9 dB：
#:
#:     接缝 1→2 @12.250s  坑前 -22.8 dBFS -> 坑底 -56.9 dBFS -> 坑后 -11.6 dBFS
#:     接缝 2→3 @18.625s  坑前  -8.3 dBFS -> 坑底 -47.1 dBFS -> 坑后 -20.7 dBFS
#:     接缝 3→4 @31.375s  坑前 -21.7 dBFS -> 坑底 -53.4 dBFS -> 坑后 -16.8 dBFS
#:     接缝 4→5 @44.125s  坑前 -25.4 dBFS -> 坑底 -59.8 dBFS -> 坑后 -24.1 dBFS
#:
#: 第二道是从 -8.3 dBFS 的响亮配乐在 20 ms 内掉到 -47 dBFS 再回来 —— 听感上就是
#: 一声硬「咔」。
#:
#: 真正要处理的只有「两遍采样之间的波形不连续」，那只需要**毫秒级**的拼接淡变：
#: 2 ms/侧（64 样本 @32 kHz）是硬拼接的常规量级，远低于「听得出一个缺口」的
#: ~10 ms 门槛。实测「|x| 连续低于 -40 dBFS 的宽度」：旧 20 ms/侧 是
#: **5.1 / 5.3 / 7.2 / 9.9 ms**，新 2 ms/侧 是 **0.6 / 0.8 / 0.6 / 1.0 ms**。
#:
#: ★ 更正（2026-12-04）：上一版注释在这里写过「接缝两侧内容本来是连续的
#:   （相关系数 0.972-0.992）」。**那是重放对的数，不是接缝对的数。**
#:   0.9722-0.9922 实测的是「前段最后 39 帧 vs 后段前 39 帧」—— 后段开头那
#:   39 帧本来就是前段尾巴的重放，相关高是设计保证的。但 ``_join_audio``
#:   **把重放裁掉了**（``skip=39``），所以接缝两侧是「前段尾巴 vs 后段第 40 帧
#:   之后的新内容」，实测互相关只有 **-0.16 / -0.28 / -0.07 / +0.01**
#:   （±5 ms 内最佳 lag 也不超过 0.32）。接缝是**内容边界**，不是同一段波形的
#:   两个电平 —— 这条更正直接推翻了 ``_ride_seam_levels`` 默认开启的前提，
#:   见那里的注释。
SEAM_WELD_MS = env_float("MARQUEE_SEAM_WELD_MS", 2.0, lo=0.0, hi=500.0)

#: 17k+5 末组（1+4 token = 5 帧）视频接缝 NCC 门控 S 曲线融合宽度；0 = 回退硬切。
SEAM_BLEND_FRAMES = env_int("MARQUEE_SEAM_BLEND_FRAMES", 5, lo=0, hi=17)
SEAM_BLEND_MIN_NCC = env_float("MARQUEE_SEAM_BLEND_MIN_NCC", 0.92, lo=0.5, hi=0.999)
SEAM_BLEND_MAX_LUMA_DIFF = env_float("MARQUEE_SEAM_BLEND_MAX_LUMA_DIFF", 0.08, lo=0.01, hi=0.5)

#: 利用后段 skip 重放音频前导重叠窗做等功率交叉淡化的宽度（毫秒）；0 = 回退 2ms 微淡变。
SEAM_XFADE_MS = env_float("MARQUEE_SEAM_XFADE_MS", 15.0, lo=0.0, hi=100.0)


def _crossfade_seam_audio(pieces, leads, rate):
    """用后段被裁掉的 skip 重放前导音频做等功率重叠交叉淡化，返回已处理接缝下标集合。

    总采样数严格保持不变；仅当接缝存在 ``leads[i+1]`` 且与 ``pieces[i]`` 通道兼容时启用，
    其余（硬切 / skip=0 / 过短段）留给 :func:`_weld_seam_fades` 做 2ms 微淡变。
    """
    xfaded = set()
    if SEAM_XFADE_MS <= 0 or len(pieces) < 2 or not leads:
        return xfaded
    for i in range(len(pieces) - 1):
        a = pieces[i]
        lead = leads[i + 1] if i + 1 < len(leads) else None
        if a is None or lead is None:
            continue
        if not getattr(a, "is_floating_point", lambda: True)():
            continue
        if tuple(a.shape[:-1]) != tuple(lead.shape[:-1]):
            continue
        w = int(lead.shape[-1])
        if w < 2 or int(a.shape[-1]) < w * 2:
            continue
        theta = (torch.arange(w, dtype=a.dtype, device=a.device) + 0.5) / float(w) * (math.pi * 0.5)
        cos_w = torch.cos(theta)
        sin_w = torch.sin(theta)
        a[..., -w:] = a[..., -w:] * cos_w + lead.to(device=a.device, dtype=a.dtype) * sin_w
        xfaded.add(i)
    if xfaded:
        log("join audio: equal-power overlap crossfade on %d join(s) (%.0f ms)",
            len(xfaded), SEAM_XFADE_MS)
    return xfaded


def _weld_seam_fades(pieces, rate, skip_joins=None):
    """在相邻段的接缝上做**原位**余弦微淡入淡出，杀掉硬拼接的咔哒声。

    H3-Multishot 的原版是 40 ms 等功率交叉淡化（overlap-add，音频总长缩短一个
    焊宽）。这里的接缝音频是按帧**精确**对齐的（``_join_audio`` 的结构性承诺：
    音频哪怕跑长一点，误差也会跨接缝累积），不能缩短，所以改成两侧各
    ``SEAM_WELD_MS`` 的原位淡出/淡入 —— 总过渡宽度相同，总长一个采样都不动。

    段尾 1.6 s 无台词的设计让接缝基本落在呼吸/配乐里；这里处理的是配乐与
    环境声在拼接点的波形相位不连续 —— 那是每道接缝一声「咔」的来源。
    ``skip_joins`` 里已由 :func:`_crossfade_seam_audio` 完成重叠交叉淡化的接缝不再重复淡出。
    """
    if SEAM_WELD_MS <= 0 or len(pieces) < 2:
        return pieces
    width = int(round(rate * SEAM_WELD_MS / 1000.0))
    if width <= 0:
        return pieces
    skip_set = set(skip_joins or ())
    welded = 0
    for i, piece in enumerate(pieces):
        if piece is None or not getattr(piece, "is_floating_point", lambda: True)():
            continue
        n = piece.shape[-1]
        # 一侧焊宽最多吃掉本段的 1/4：极短段不被淡成静音。
        w_cap = max(0, n // 4)
        w_in = min(width, w_cap) if (i != 0 and (i - 1) not in skip_set) else 0
        w_out = min(width, w_cap) if (i != len(pieces) - 1 and i not in skip_set) else 0
        if w_in:
            t = torch.arange(w_in, dtype=piece.dtype)
            piece[..., :w_in] = piece[..., :w_in] * (
                0.5 - 0.5 * torch.cos(math.pi * (t + 1) / (w_in + 1)))
            welded += 1
        if w_out:
            t = torch.arange(w_out, dtype=piece.dtype)
            piece[..., n - w_out:] = piece[..., n - w_out:] * (
                0.5 - 0.5 * torch.cos(math.pi * (w_out - t) / (w_out + 1)))
            welded += 1
    if welded:
        log("join audio: seam weld on %d join(s) "
                     "(%.0f ms cosine fade per side)",
                     sum(1 for j in range(len(pieces) - 1) if j not in skip_set),
                     SEAM_WELD_MS)
    return pieces


def latent_path(path):
    """Sidecar holding a handoff's latent, next to the mp4 of the same clip."""
    return os.path.splitext(path)[0] + ".latent.safetensors"


def save_latent_tail(path, anchor):
    """Persist a latent handoff so a resumed run can pin it without a VAE.

    Written as fp16: this is a 39-frame slice of a diffusion latent, and half
    precision costs about 1e-4 of its own standard deviation -- three orders of
    magnitude below what a VAE round trip costs, which is the thing the latent
    handoff exists to avoid. At 480x864 it is 0.9 MB a segment.
    """
    if anchor is None or anchor.get("video_latent") is None:
        return None
    target = latent_path(path)
    payload = {"video": anchor["video_latent"].contiguous().cpu().half()}
    audio = anchor.get("audio_latent")
    if audio is not None:
        payload["audio"] = audio.contiguous().cpu().half()
    tmp = target + ".tmp"
    comfy.utils.save_torch_file(payload, tmp)
    os.replace(tmp, target)
    return target


def load_latent_tail(path):
    """The latent handoff for a clip, or None if this session predates them."""
    target = latent_path(path)
    if not os.path.exists(target):
        return None
    try:
        payload = comfy.utils.load_torch_file(target, safe_load=True)
    except Exception as exc:  # a truncated sidecar must not kill a whole chain
        warn("could not read %s (%s); falling back to the "
                        "pixel handoff", os.path.basename(target), exc)
        return None
    video = payload.get("video")
    if video is None:
        return None
    return {"video_latent": video.float(),
            "audio_latent": payload["audio"].float() if "audio" in payload else None}


def _master_audio(audio):
    """Bring ``audio`` to delivery level, returning ``(audio_or_input, target)``.

    ``target`` is the per-segment loudness this take was mastered to (see
    ``audio_master.profile_target``) -- the caller writes it next to the clip so
    the join reads back the *same* number and never re-classifies the already
    mastered audio. When mastering is skipped, ``target`` is ``None``.

    The soundtrack is mastered **here**, at save time, and not only at the join.
    The finished film is not the reason -- the join handles that either way. The
    reason is the single segment: segments are reviewed one at a time, and a raw
    one measures 7-8 LU below delivery level, which is exactly what reads as
    thin and weak on its own. See ``audio_master.master_segment``.

    Never mutates its input. The caller's ``audio`` stays the raw signal, and
    that matters: ``take_tail`` cuts the handoff from it, and the handoff is the
    next segment's conditioning input rather than an excerpt for listening.
    """
    if not audio_master.ENABLED or not isinstance(audio, dict):
        return audio, None
    waveform = audio.get("waveform")
    rate = int(audio.get("sample_rate") or 0)
    if waveform is None or rate <= 0 or not hasattr(waveform, "ndim"):
        return audio, None
    try:
        # profile_target 内部是 ``np.asarray``：VAE 解码结果在
        # ``--gpu-only`` 下留在 CUDA 上，直接传会抛 TypeError，被下面的
        # except 吞掉 → 每段母带静默不执行、``.lufs`` 也不写，join 的
        # "两次同一目标"不变量随之失效。兄弟调用点都先 detach 到 CPU，
        # 这里补齐。
        target = audio_master.profile_target(
            waveform.detach().cpu().numpy()
            if hasattr(waveform, "detach") else waveform, rate)
        mastered = _master_tensor(waveform, rate, audio_master.master_segment,
                                  target_lufs=target)
    except Exception as exc:
        # A finished render is worth more than a loud one: anything unexpected
        # leaves the soundtrack exactly as the model produced it.
        warn("segment mastering skipped (%s: %s)",
                        type(exc).__name__, exc)
        return audio, None
    if mastered is waveform:          # _master_tensor declines rather than raise
        return audio, None
    out = dict(audio)
    out["waveform"] = mastered
    return out, target


#: 噪声爆**试听件**导出（默认关）。开的理由不是"多写几个文件"，而是这条质检自己
#: 承认过的问题：2026-12-05 逐样本量被点名的五个爆窗，有三个的峰值只有邻域 RMS 的
#: 1.0--1.6 倍（``tools/burst_prominence.py``），也就是"正在说的一段齿音里高频占比高"。
#: 人照日志里的坐标去听，听到的是一句正常台词，于是**整条音频质检的可信度**就没了。
#: 把命中窗连上下文切成 WAV 放在成片旁边，读日志的人不必信我的数字，他自己能听。
#: 判据本身不动（实测突出度 0.95--2.48 连续分布，卡任何门槛都会把真爆一起漏掉），
#: 这一步只补"可复核"。
BURST_CLIP = env_int("MARQUEE_BURST_CLIP", 0, lo=0, hi=1)
BURST_CLIP_PAD_MS = env_float("MARQUEE_BURST_CLIP_PAD_MS", 350.0, lo=50.0, hi=2000.0)
BURST_CLIP_MAX = env_int("MARQUEE_BURST_CLIP_MAX", 4, lo=1, hi=12)


def export_burst_clips(audio, bursts, base, pad_ms=None, limit=None):
    """把命中的爆窗连 ±`pad_ms` 上下文写成 ``<base>_burstNN.wav``，返回写出的文件名。

    ★ 切的是**母带之后**这份（用户听到的那一份），一个样本都不改、不做任何修复；
    ``noise_bursts`` 给的 start/end 已经是秒，别再乘一遍采样率（本轮踩过）。
    ★ 文件名里的秒数是**窗起点**（10ms hop 对齐），实测毛刺放在 1.500s、切出来叫
    ``..._burst01_1.490s.wav`` —— 它不是"第一个坏样本的时刻"，所以 ±pad 是给足
    上下文而不是用来对齐波形的。
    写失败只跳过这一条：试听件是附加品，不能因为它把成片写作卡住。
    """
    try:
        waveform = audio.get("waveform") if isinstance(audio, dict) else None
        rate = int((audio or {}).get("sample_rate") or 0)
        if waveform is None or rate <= 0 or not bursts:
            return []
        arr = (waveform.detach().cpu().float().numpy()
               if hasattr(waveform, "detach") else np.asarray(waveform))
        arr = _channels_first(arr)
        pad = float(BURST_CLIP_PAD_MS if pad_ms is None else pad_ms) * rate / 1000.0
        cap = int(BURST_CLIP_MAX if limit is None else limit)
        names = []
        for i, hit in enumerate(list(bursts)[:cap]):
            a = max(0, int(round(float(hit["start"]) * rate - pad)))
            b = min(arr.shape[-1], int(round(float(hit["end"]) * rate + pad)))
            if b - a < 16:
                continue
            out = "%s_burst%02d_%.3fs.wav" % (base, i + 1, float(hit["start"]))
            try:
                _write_wav(out, {"waveform": arr[..., a:b], "sample_rate": rate})
            except Exception as exc:                 # 单条失败不影响其余
                warn("噪声爆试听件 %s 写入跳过（%s: %s）", os.path.basename(out),
                     type(exc).__name__, exc)
                continue
            names.append(os.path.basename(out))
        return names
    except Exception as exc:
        warn("噪声爆试听件导出跳过（%s: %s）", type(exc).__name__, exc)
        return []


def _log_burst_clips(path, audio):
    """成片落盘**之后**导试听件，并把文件名打成一行人能直接点开的日志。

    放在提交之后是有原因的：``save_clip`` 的失败路径会把临时文件清掉、旧成片留着，
    如果试听件在提交前就写出去，一次崩掉的 take 会在目录里留下坐标属于"上一代像素"
    的孤儿 WAV —— 人拿它对照成片听，对不上，比不导更糟。

    整段自吞异常：开关默认关（``MARQUEE_BURST_CLIP=0``），开着时它也只是附加品，
    任何失败都不能让已经写好的成片变成节点报错。
    """
    if not BURST_CLIP or not isinstance(audio, dict):
        return
    try:
        waveform = audio.get("waveform")
        rate = int(audio.get("sample_rate") or 0)
        if waveform is None or rate <= 0:
            return
        arr = (waveform.detach().cpu().float().numpy()
               if hasattr(waveform, "detach") else np.asarray(waveform))
        arr = _channels_first(arr)
        hits = audio_master.noise_bursts(arr, rate)
        if not hits:
            return
        names = export_burst_clips(
            {"waveform": arr, "sample_rate": rate}, hits,
            os.path.splitext(path)[0])
        if not names:
            return
        log("★ 噪声爆试听件（%d/%d 处，各带 ±%.0fms 上下文）: %s",
            len(names), len(hits), BURST_CLIP_PAD_MS, ", ".join(names))
        log("  ↑ 重渲前先听这几秒：判据只看「峰值 + 高频占比 + 符号翻转率」，"
            "齿音也可能命中（实测被点名窗的峰值/邻域 RMS 最低 0.95），"
            "耳朵说没问题就别烧显卡重渲那一段")
    except Exception as exc:
        warn("噪声爆试听件跳过（%s: %s）", type(exc).__name__, exc)


def _burst_note_after_master(audio):
    """母带**之后**的噪声爆复查 —— 用户听到的是这一份，不是 VAE 刚吐出来的那一份。

    ★ 2026-12-04：engine.py 里那道 ``⚠ 音频质检`` 测的是 ``vae_decode_audio`` 的原稿
    （母带前）。同一轮 seg_01 两个口径不重合——母带前报 2 处（5.260~5.280s 峰值 0.87
    / 7.790~7.820s 峰值 0.62），落到盘上的 WAV（-13 LUFS 归一 + 40 Hz 高通 + shaping）
    只剩 1 处（7.800~7.820s 峰值 0.55 高频占 65%）。所以"母带前有几处"并不等于
    "成片里有几处"。只留前一行的话，人会照着 5.26s 去重渲一段其实已经干净的位置。
    两处都留，各自标清口径，谁也别冒充谁。

    ★ 2026-12-05 复查修正**为什么会少一处**（原先写的"归一把整段按比例压低，那条
    毛刺跟着掉到判据之下"是错的 —— 比例增益改不了频谱占比，物理上不成立）。逐窗复算
    那条 5.260s：母带前峰值 0.87、>8 kHz 占 72%；母带后峰值 0.548、占比掉到 57%，
    而翻转率仍是 44%（判据 peak≥0.02 / hf>60% / flip>40%）—— 掉下去的是**高频占比**
    这一项，来源是 shaping 里 −3.5 dB @2 kHz 的高架衰减；三段 ``audio master`` 日志
    全是 ``lim 0.0 dB``，限幅器根本没介入，所以与"整体压低"无关。也就是说这条毛刺
    **没有被修小**，只是被 EQ 抠掉高频后不再符合判据，人耳听到的还是同一处脏声 ——
    要重渲就照母带前那一行，本行只说明"盘上这份现在长这样"。

    只读、只报不修，且任何意外都吞掉返回 ``None`` —— 母带已经算完了，不该因为
    一行诊断把成片写坏。
    """
    try:
        if not isinstance(audio, dict):
            return None
        waveform = audio.get("waveform")
        rate = int(audio.get("sample_rate") or 0)
        if waveform is None or rate <= 0:
            return None
        arr = (waveform.detach().cpu().float().numpy()
               if hasattr(waveform, "detach") else np.asarray(waveform))
        shape = tuple(getattr(arr, "shape", ()) or ())
        if not shape or arr.shape[-1] < 16:
            return None
        channels = shape[1] if len(shape) >= 3 else shape[0] if len(shape) == 2 else 1
        hits = audio_master.noise_bursts(arr, rate)
        if not hits:
            # ★ 2026-12-05（第 7 轮）：空命中分两种 —— 真扫过且干净，或判据压根没跑。
            #   后者必须出声：这一行测的是**写进盘的那一份**，它没跑就等于成片口径的
            #   爆音复查是空的，而日志上看着像"成片里没有爆音"。
            if not audio_master.noise_bursts_can_measure(arr, rate):
                warn("成片口径的噪声爆复查**没跑成**（形状/采样率/长度不满足判据）—— "
                     "没有告警行不等于没有爆音")
            return None
        return audio_master.noise_burst_note(
            hits, rate, duration_s=float(arr.shape[-1]) / rate, channels=int(channels))
    except Exception as exc:
        warn("成片口径的噪声爆复查跳过（%s: %s）", type(exc).__name__, exc)
        return None


def _cleanup_temp(path):
    """Best-effort removal of an uncommitted temporary file."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _replace_with_retry(src, dst, attempts=6):
    """Windows 上缩略图服务/杀毒扫描可能短暂占用目标文件导致 os.replace 报 PermissionError。"""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _remove_sidecar(path):
    """Remove a disabled sidecar before committing its replacement mp4."""
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def save_clip(path, images, audio, fps=FPS, crf=SEGMENT_CRF, exact_audio=False,
              master_audio=True, lossless_frames=False,
              gop=None, bframes=None, preset=None, codec="h264"):
    """Write a clip.

    ``exact_audio`` adds a sidecar WAV -- see ``_wav_path``.

    ``master_audio`` brings the soundtrack to delivery level *before* the mux, so
    the mp4 and the sidecar carry the same signal and a single segment is already
    listenable when it is opened on its own. Pass ``False`` for a handoff tail:
    that file is the next segment's conditioning input, not an excerpt, and
    mastering it would move the condition.

    ``lossless_frames`` adds the FFV1 sidecar next to the mp4 -- see
    ``frames_cache``. The invariant that makes that sidecar safe to read
    preferentially is enforced here: **a clip file and its sidecar are always
    written together or not at all.** Turning the option off re-saves a segment
    without deleting the old sidecar would leave ``load_clip`` serving last
    take's pixels for this take's mp4 -- a silently wrong render, not a
    degraded one.

    All replacement files are staged first. Enabled sidecars are committed
    before the mp4; disabled sidecars are removed before that final replace.
    A commit marker makes readers ignore sidecars until the mp4 is in place.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    lufs_target = None
    if audio is not None and master_audio:
        audio, lufs_target = _master_audio(audio)
        _burst_note = _burst_note_after_master(audio)
        if _burst_note:
            log("⚠ 音频质检（成片口径）: %s", _burst_note)
    tmp = path + ".tmp.mp4"
    pending = []                 # (temporary sidecar, committed sidecar)
    stale = []                   # sidecars disabled for this take
    temps = [tmp]
    marker = frames_cache.commit_marker_path(path)
    commit_started = False
    try:
        _save_clip_codec(tmp, images, audio, fps, crf, codec,
                         gop=gop, bframes=bframes, preset=preset)

        # 把这段的母带响度目标写进 .lufs 伴生文件：拼接时原样读回，save 与 join
        # 永远用同一个目标，避免对已母带化的音频二次分档、重复处理。
        lufs_path = _lufs_path(path)
        if lufs_target is not None:
            lufs_tmp = lufs_path + ".tmp"
            temps.append(lufs_tmp)
            try:
                _write_lufs_temp(lufs_tmp, lufs_target)
            except OSError as exc:
                _cleanup_temp(lufs_tmp)
                stale.append(lufs_path)
                warn("could not write lufs target for %s (%s)",
                     os.path.basename(path), exc)
            else:
                pending.append((lufs_tmp, lufs_path))
        else:
            stale.append(lufs_path)

        wav_path = _wav_path(path)
        if exact_audio and audio is not None:
            wav_tmp = wav_path + ".tmp.wav"
            temps.append(wav_tmp)
            _write_wav(wav_tmp, audio)
            pending.append((wav_tmp, wav_path))
        else:
            stale.append(wav_path)

        frames_path = frames_cache.frames_path(path)
        if lossless_frames:
            frames_tmp = frames_path + ".tmp.mkv"
            temps.append(frames_tmp)
            try:
                frames_cache._write_temp(path, images, fps=fps)
            except Exception as exc:
                # The mp4 is still staged, so a cache failure can safely degrade
                # to mp4-only rather than publishing a new clip with stale pixels.
                _cleanup_temp(frames_tmp)
                stale.append(frames_path)
                warn("lossless frame cache skipped for %s "
                     "(%s: %s)", os.path.basename(path),
                     type(exc).__name__, exc)
            else:
                pending.append((frames_tmp, frames_path))
        else:
            stale.append(frames_path)

        # The marker makes the commit crash-safe without forcing file mtimes into
        # the future. Readers ignore every sidecar while it exists; it is removed
        # only after the replacement mp4 is in place.
        with open(marker, "w", encoding="ascii") as handle:
            handle.write("pending\n")
        commit_started = True
        for sidecar_path in dict.fromkeys(stale):
            _remove_sidecar(sidecar_path)
        for sidecar_tmp, sidecar_path in pending:
            _replace_with_retry(sidecar_tmp, sidecar_path)
        for _attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if _attempt >= 5:
                    raise
                time.sleep(0.05 * (_attempt + 1))
        _cleanup_temp(marker)
        commit_started = False
    except BaseException:
        for temp_path in temps:
            _cleanup_temp(temp_path)
        if commit_started:
            # Sidecars may already have changed. Keep the marker so readers fall
            # back to the old mp4 instead of combining two generations.
            try:
                with open(marker, "w", encoding="ascii") as handle:
                    handle.write("pending\n")
            except OSError:
                pass
        else:
            _cleanup_temp(marker)
        raise
    _log_burst_clips(path, audio)
    return path


def _wav_path(path):
    """Sidecar for a handoff clip's soundtrack.

    AAC is not sample-exact on the way back in: the decoder hands you the encoder's
    priming samples, about 20-30 ms of them. That is a fifth of an audio latent frame
    of slip on every anchor, for no reason -- the tail is small, so keep it as
    float PCM and read that instead.
    """
    return os.path.splitext(path)[0] + ".wav"


def _lufs_path(path):
    """Companion that records the per-segment delivery loudness.

    Written by ``save_clip`` whenever a segment is mastered, read by the join so
    it can match each piece against the *same* target it was saved with. Without
    it the join would re-classify the already-mastered audio -- whose spectrum
    the chain has reshaped -- and could double-process a segment.
    """
    return os.path.splitext(path)[0] + ".lufs"


def _write_lufs_temp(path, target_lufs):
    """Write a loudness target to an uncommitted temporary file."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("%.3f" % float(target_lufs))


def _write_lufs_target(path, target_lufs):
    """Atomically persist the per-segment loudness target next to the clip."""
    target = _lufs_path(path)
    tmp = target + ".tmp"
    try:
        _write_lufs_temp(tmp, target_lufs)
        os.replace(tmp, target)
    except OSError as exc:
        _cleanup_temp(tmp)
        warn("could not write lufs target for %s (%s)",
             os.path.basename(path), exc)


def _sidecar_is_current(path, sidecar_path):
    """Whether a WAV/lufs sidecar belongs to the mp4's committed take."""
    if not os.path.exists(sidecar_path):
        return False
    if frames_cache.matches_commit(path, sidecar_path):
        return True
    warn("边车 %s 尚未完成提交或与当前 mp4 不配套 —— 回退到 mp4",
         os.path.basename(sidecar_path))
    return False


def _read_lufs_target(path):
    """Read the per-segment loudness target, or None when absent/garbled/stale."""
    p = _lufs_path(path)
    if not _sidecar_is_current(path, p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return float(fh.read().strip())
    except (OSError, ValueError):
        return None


def _drop_lufs_target(path):
    """Remove a stale companion; absence is the normal case, so never raise."""
    try:
        os.remove(_lufs_path(path))
    except OSError:
        pass


_LAYOUTS = {1: "mono", 2: "stereo", 3: "2.1", 4: "quad", 5: "5.0", 6: "5.1",
            7: "6.1", 8: "7.1"}


def _channels_first(waveform):
    """Normalise any waveform we are handed into a (channels, samples) array.

    ComfyUI's AUDIO is nominally (batch, channels, samples), but nodes in this
    package build mono tracks as (1, samples) and some paths hand back a bare
    (samples,). The old code did ``waveform[0]`` first, which on those 2-D
    inputs strips the *channel* axis instead of the batch -- leaving a 1-D array
    whose shape[0] is the sample count, so the layout lookup below always missed
    and every sidecar was written as stereo (double length, garbled, and twice
    the duration of the anchor it is supposed to carry).
    """
    arr = waveform
    if arr.ndim == 3:                      # (batch, channels, samples)
        arr = arr[0]
    if arr.ndim == 1:                      # (samples,) -> mono
        arr = arr[None, :]
    if arr.ndim == 2 and arr.shape[0] > 8 and arr.shape[1] <= 8:
        arr = arr.T                        # (samples, channels) -> (channels, samples)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _write_wav(path, audio):
    """Write WAV bytes to an explicit temporary or final path."""
    waveform = audio["waveform"]
    if hasattr(waveform, "detach"):        # torch tensor
        waveform = waveform.detach().cpu().float().numpy()
    else:                                  # already ndarray
        waveform = np.asarray(waveform, dtype=np.float32)
    waveform = _channels_first(waveform)
    rate = int(audio["sample_rate"])
    channels = int(waveform.shape[0])
    layout = _LAYOUTS.get(channels, "stereo")
    with av.open(path, "w", format="wav") as container:
        stream = container.add_stream("pcm_f32le", rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(waveform, format="fltp", layout=layout)
        frame.sample_rate = rate
        frame.pts = 0
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def _adopt_clip_timestamp(sidecar_path, clip_path):
    """让边车穿上与它所属 clip 相同的 mtime。

    ★ 2026-12-01：这个函数**从来没被定义过**，而 ``save_wav`` 一直在调它 ——
      于是 ``save_wav`` 每次都以 ``NameError`` 结束，两个维护工具
      （``tools/rebuild_film_audio.py`` 重建成片音轨、``tools/remaster_segments.py``
      批量重灌段响度）**一条 WAV 都写不出来**。而它们正是「成片音轨坏了」时
      唯一的修复通道。``save_clip`` 走的是 ``_write_wav``，不经过这里，所以
      渲染主链路一直正常，缺陷只在需要救火的时候才现形。

    语义：边车和它描述的 clip 是**同一次提交**，mtime 一致，任何按时间戳判断
    「这两个文件是不是一对」的路径（清理巡检的 idle 判定、人工排查）都不会
    把它们看成一新一旧。取不到 clip 的 stat 就什么都不做 —— 边车本身有效，
    时间戳只是元数据。
    """
    try:
        st = os.stat(clip_path)
        os.utime(sidecar_path, (st.st_atime, st.st_mtime))
    except OSError:
        pass


def save_wav(path, audio):
    """Atomically write a float-PCM WAV sidecar."""
    tmp = path + ".tmp.wav"
    try:
        _write_wav(tmp, audio)
        _adopt_clip_timestamp(tmp, os.path.splitext(path)[0] + ".mp4")
        os.replace(tmp, path)
    except BaseException:
        _cleanup_temp(tmp)
        raise
    return path


def _read_video_only(path):
    """复用 ComfyUI ``VideoFromFile`` 的视频解码路径，但传 ``audio_stream=None`` 跳过音轨。

    这样色彩空间（``gbrpf32le`` / ``rgb24``）、32 像素对齐与方向处理都与
    ``VideoFromFile(path).get_components()`` 逐像素一致，同时不浪费 CPU 解码并丢弃音频。
    """
    from comfy_api.input_impl import video_types as _vt
    vf = VideoFromFile(path)
    with av.open(path, mode="r") as container:
        video_stream = vf._get_first_video_stream(container)
        video_stream.thread_type = "AUTO"
        frames = _vt.frame_store()
        alphas = _vt.frame_store()
        return _vt.frames_to_tensor(
            vf._decode_frames(container, video_stream, None, [], alphas),
            frames,
        )


def _stream_rgb_means(path, skip=0, expect_frames=None):
    """流式计算每帧 RGB 均值 ``[T-skip, 3]``，不把整段 float32 视频驻留内存。

    复用 ``VideoFromFile._decode_frames``（传 ``audio_stream=None``）保证色彩空间
    与 ``load_clip`` 逐像素一致，同时跳过音轨解码。
    """
    skip = max(0, int(skip))
    if os.path.exists(frames_cache.frames_path(path)):
        frames = frames_cache.read_if_present(
            path, expect_frames=expect_frames if expect_frames is not None else frame_count(path))
        if frames is not None:
            if frames.shape[0] <= skip:
                return None
            return frames[skip:].mean(dim=(1, 2)).float().cpu()
    means = []
    try:
        from comfy_api.input_impl import video_types as _vt
        vf = VideoFromFile(path)
        with av.open(path, mode="r") as container:
            video_stream = vf._get_first_video_stream(container)
            video_stream.thread_type = "AUTO"
            alphas = _vt.frame_store()
            for idx, img in enumerate(
                vf._decode_frames(container, video_stream, None, [], alphas)
            ):
                if idx < skip:
                    continue
                if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
                    means.append(img.mean(axis=(1, 2), dtype=np.float64))
                else:
                    scale = 255.0 if img.dtype == np.uint8 else 1.0
                    means.append(img.mean(axis=(0, 1), dtype=np.float64) / scale)
    except Exception:
        images, _ = load_clip(path, include_audio=False, expect_frames=expect_frames)
        if images.shape[0] <= skip:
            return None
        return images[skip:].mean(dim=(1, 2)).float().cpu()
    if not means:
        return None
    return torch.tensor(np.stack(means, axis=0), dtype=torch.float32)


def load_clip(path, prefer_wav=False, include_audio=True, expect_frames=None):
    """Whole clip back as (IMAGE, AUDIO).

    The lossless FFV1 sidecar wins whenever it is there: it carries the exact
    frames the mp4 was encoded from, so reading it removes the segment's own
    generation of H.264 loss from everything downstream -- the join, and the
    pixel handoff a repair anchors on. Absent, incomplete or unreadable, this is
    the mp4 path unchanged; the frame count is checked against the mp4 because a
    truncated Matroska decodes *shorter* rather than louder.
    """
    frames = None
    if os.path.exists(frames_cache.frames_path(path)):
        expect = expect_frames if expect_frames is not None else frame_count(path)
        frames = frames_cache.read_if_present(path, expect_frames=expect)
    if frames is not None:
        if not include_audio:
            return frames, None
        if prefer_wav and _sidecar_is_current(path, _wav_path(path)):
            return frames, read_audio(_wav_path(path))
        return frames, read_audio(path)
    if not include_audio:
        try:
            return _read_video_only(path), None
        except Exception:
            pass
    components = VideoFromFile(path).get_components()
    if not include_audio:
        return components.images, None
    audio = components.audio
    if audio is not None and not isinstance(audio, dict):
        audio = dict(audio)
    if prefer_wav and _sidecar_is_current(path, _wav_path(path)):
        audio = read_audio(_wav_path(path)) or audio
    return components.images, audio


_ORIGINAL_LOAD_CLIP = load_clip


def read_audio(path):
    """Audio only, without paying to decode the video stream.

    The join needs every segment's soundtrack up front but only one segment's
    frames at a time, so the two are read separately.
    """
    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return None
        resampler = av.audio.resampler.AudioResampler(format="fltp")
        chunks = []
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray())
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray())
    if not chunks:
        return None
    data = np.concatenate(chunks, axis=1)  # (channels, samples)
    return {"waveform": torch.from_numpy(data).unsqueeze(0),
            "sample_rate": int(stream.sample_rate or 1)}


#: A frame this far below its own segment's median level is inside a fade, not at
#: the exposure the stabiliser should be aiming the chain at. See ``_drift_anchor``.
DRIFT_ANCHOR_FADE_RATIO = 0.65


def _rgb_luma(rgb):
    """[..., 3] RGB -> [...] Rec.709 相对亮度（避免误把 R 通道当亮度）。"""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _drift_anchor(smooth, first_frames):
    """The level the whole chain gets anchored to, from segment 1 alone.

    Segment 1 is the only shot rendered from the prompt and the reference alone, so
    it is the one place in a chain that has not yet drifted -- but *where a timeline
    happens to start* is not the same as *what that shot looks like*. Taking the mean
    of the opening frames trusts the first couple of seconds to be representative,
    and a chain that opens on a fade-in or on a held dark frame has no such thing.

    Measured on the 2026-12-21 ``曹贼的性价比v12`` run: segment 1 opened on a fade, its
    first 24 frames sat at luma 0.247 with warmth (V-U) +0.016 against the same
    segment's own median 0.310 / +0.037, so every later frame was multiplied down to
    the clamp (luma gain 0.797..0.886, warmth 0.40..0.75) and the whole second half of
    the film went grey and cold. The same code on the v9 take -- whose opening frames
    *were* its median (0.288 vs 0.286) -- produced a flat, harmless curve, which is
    why the failure looked random instead of structural.

    So the anchor is the **median** of segment 1's smoothed curve, with frames still
    inside a fade dropped from the estimate. Median handles the common case (a fade
    covering a minority of the segment); the fade filter handles the case where the
    fade is most of the opening. Returns ``(anchor, used, dropped)``.
    """
    head = smooth[:max(3, min(int(first_frames), int(smooth.shape[0])))]
    luma = _rgb_luma(head)
    keep = luma >= float(luma.median()) * DRIFT_ANCHOR_FADE_RATIO
    if int(keep.sum()) >= 3:
        return (head[keep].median(dim=0).values, int(keep.sum()),
                int(head.shape[0] - keep.sum()))
    return head.median(dim=0).values, int(head.shape[0]), 0


def _fade_weight(smooth, anchor, window):
    """Frames that may be corrected at all: 1.0 outside a fade, 0.0 inside one.

    A fade is authored, not drift. Left alone the gain curve lifts a fade-from-black
    toward the anchor and the opening dissolve simply disappears (measured on v12's
    tail: the source's last second sits at luma 0.144, a full-strength gain of 1.25
    took it to 0.164 -- the clamp is the only reason it was not worse). So the
    correction is faded out over the fade itself and ramped back in over ``window``
    frames, which keeps the curve continuous -- no step at the edge of the exemption.

    Only *deep* excursions count as fades: below ``DRIFT_ANCHOR_FADE_RATIO`` of the
    anchor level. A shot that merely opens a little dark and settles within a second
    is exactly what the stabiliser exists for, and the two cannot be told apart from
    the smoothed curve alone. Returns ``(weight, faded_frames)``.
    """
    luma = _rgb_luma(smooth)
    frames = int(luma.shape[0])
    weight = torch.ones(frames)
    floor = float(_rgb_luma(anchor)) * DRIFT_ANCHOR_FADE_RATIO
    if floor <= 0 or frames < 4:
        return weight, 0
    head = 0
    while head < frames and float(luma[head]) < floor:
        head += 1
    tail = frames - 1
    while tail > head and float(luma[tail]) < floor:
        tail -= 1
    if head == 0 and tail == frames - 1:
        return weight, 0
    ramp = max(2, int(window))
    if head:
        weight[:head] = 0.0
        for k in range(head, min(frames, head + ramp)):
            weight[k] = (k - head + 1) / float(ramp)
    if tail < frames - 1:
        weight[tail + 1:] = 0.0
        for k in range(max(head + ramp, tail + 1 - ramp), tail + 1):
            weight[k] = min(float(weight[k]), (tail + 1 - k) / float(ramp))
    return weight, head + (frames - 1 - tail)


def drift_profile(parts, strength, window_seconds=2.0, fps=FPS, clamp=0.25,
                  frame_counts=None):
    """Per-frame gains that flatten a chain's slow cross-segment exposure/colour drift.

    2026-12-25 重构（段级锚定 + 接缝平滑 + 色彩保真限幅）：
    旧版用 2 秒滑窗跨过段内硬切逐帧拉平并无约束独立缩放 R/G/B，在 `v18` 首段内部就把
    明亮的人物特写压出 `[R:0.881, G:0.842, B:0.835]` 增益（单段清晰度 −8.5%、肤色发黄）。
    新版首段段增益恒为 1.0，后续每段按自身稳健中位电平对齐到首段并限制单通道相对色偏比，
    再只在段边界做 `window` 宽度的平滑过渡，既消跨段漂移又保留段内镜头光影与肤色通透度。

    Returns None when there is nothing to do, so the caller can skip pass two.
    """
    if strength <= 0 or not parts:
        return None

    means = []
    use_stream = (load_clip is _ORIGINAL_LOAD_CLIP)
    for path, skip in parts:
        if use_stream:
            expect = frame_counts.get(path) if frame_counts is not None else None
            seg_means = _stream_rgb_means(path, skip=skip, expect_frames=expect)
            if seg_means is not None:
                means.append(seg_means)
        else:
            images, _ = load_clip(path)
            if images.shape[0] > skip:
                means.append(images[skip:].mean(dim=(1, 2)).float().cpu())
            del images
    if not means:
        return None
    series = torch.cat(means, dim=0)  # [frames, 3]
    if series.shape[0] < 3:
        return None
    if len(means) == 1:
        return torch.ones_like(series)

    window = max(3, int(round(window_seconds * fps)) | 1)
    padded = torch.cat([series[:1].repeat(window // 2, 1), series,
                        series[-1:].repeat(window // 2, 1)], dim=0)
    kernel = torch.ones(window) / window
    smooth = torch.stack([
        torch.nn.functional.conv1d(padded[:, c].view(1, 1, -1),
                                   kernel.view(1, 1, -1)).view(-1)
        for c in range(series.shape[1])], dim=1)

    # The target is segment 1's own level, robustly: see ``_drift_anchor`` for why the
    # opening frames are not it.
    seg0_len = int(means[0].shape[0])
    target, used, dropped = _drift_anchor(smooth, seg0_len)
    target_luma = _rgb_luma(target).clamp_min(1e-4)
    chroma_cap = min(0.06, float(clamp) * 0.4)

    raw_gains = torch.ones_like(series)
    offset = seg0_len
    for seg_means in means[1:]:
        seg_len = int(seg_means.shape[0])
        if seg_len <= 0:
            continue
        seg_smooth = smooth[offset:offset + seg_len]
        seg_med, _, _ = _drift_anchor(seg_smooth, seg_len)
        raw_g = target / seg_med.clamp_min(1e-4)
        luma_g = target_luma / _rgb_luma(seg_med).clamp_min(1e-4)
        chroma_ratio = (raw_g / luma_g.clamp_min(1e-4)).clamp(
            1.0 - chroma_cap, 1.0 + chroma_cap)
        raw_gains[offset:offset + seg_len] = (luma_g * chroma_ratio).view(1, -1)
        offset += seg_len

    # 仅在段边界处做 window 宽度的连续过渡，段内远离接缝处保持平坦不压平镜头反差。
    pad_g = torch.cat([raw_gains[:1].repeat(window // 2, 1), raw_gains,
                       raw_gains[-1:].repeat(window // 2, 1)], dim=0)
    smooth_gains = torch.stack([
        torch.nn.functional.conv1d(pad_g[:, c].view(1, 1, -1),
                                   kernel.view(1, 1, -1)).view(-1)
        for c in range(series.shape[1])], dim=1)

    gains = 1.0 + (smooth_gains - 1.0) * float(strength)
    demanded = gains
    gains = gains.clamp(1.0 - clamp, 1.0 + clamp)
    weight, faded = _fade_weight(smooth, target, window)
    gains = 1.0 + (gains - 1.0) * weight.view(-1, 1)
    # 顶到钳位 = 链子的真实漂移比 ``clamp`` 允许的还大，画面会留下没修完的台阶。
    # 这一行以前只有 gain 区间，看不出区间是被钳位剪出来的还是量出来的。
    clamped = int(((demanded <= 1.0 - clamp) | (demanded >= 1.0 + clamp)).sum())
    log("drift stabiliser: gain %.4f..%.4f across %d frames",
                 float(gains.min()), float(gains.max()), gains.shape[0])
    log("drift stabiliser: 锚点取第 1 段 luma %.4f / 色温偏移 %+.4f（%d 帧参与%s），"
        "另有 %d/%d 帧的需求超出 ±%.2f 钳位，%d 帧按淡入淡出豁免不修",
        float(_rgb_luma(target)), float(target[0] - target[2]), used,
        "，已排除 %d 帧淡入淡出" % dropped if dropped else "",
        clamped, gains.shape[0], float(clamp), faded)
    return gains


def _seam_overlap_aligned(tail_a, head_b, min_ncc=SEAM_BLEND_MIN_NCC,
                          max_luma_diff=SEAM_BLEND_MAX_LUMA_DIFF):
    """门控检测：两段重叠帧是否内容一致且亮度稳定（防止对硬切/黑坑盲混出重影）。

    返回 ``(aligned: bool, worst_ncc: float, max_luma_diff: float)``。
    """
    if tail_a is None or head_b is None:
        return False, 0.0, 1.0
    if tuple(tail_a.shape) != tuple(head_b.shape) or tail_a.ndim != 4 or tail_a.shape[0] < 1:
        return False, 0.0, 1.0
    step = 4 if min(int(tail_a.shape[1]), int(tail_a.shape[2])) >= 16 else 1
    a_s = tail_a[:, ::step, ::step, :3].detach().float()
    b_s = head_b[:, ::step, ::step, :3].detach().float()
    ya = _rgb_luma(a_s)
    yb = _rgb_luma(b_s)
    worst_ncc = 1.0
    max_diff = 0.0
    for idx in range(int(ya.shape[0])):
        fa = ya[idx].reshape(-1)
        fb = yb[idx].reshape(-1)
        ma = float(fa.mean())
        mb = float(fb.mean())
        diff = abs(ma - mb)
        if diff > max_diff:
            max_diff = diff
        da = fa - ma
        db = fb - mb
        na = float(torch.sqrt((da * da).sum()))
        nb = float(torch.sqrt((db * db).sum()))
        if na < 1e-5 or nb < 1e-5:
            # 纯黑帧不对黑坑盲混
            if min(ma, mb) < 0.05:
                return False, 0.0, max_diff
            ncc = 1.0 - diff * 4.0
        else:
            ncc = float((da * db).sum() / (na * nb))
        if ncc < worst_ncc:
            worst_ncc = ncc
    aligned = bool(worst_ncc >= float(min_ncc) and max_diff <= float(max_luma_diff))
    return aligned, worst_ncc, max_diff


class _StreamedFrames:
    """A stand-in for the joined IMAGE batch that never exists all at once.

    ``VideoFromComponents.save_to`` only ever asks for ``.shape`` and then iterates,
    so the join can hold one segment's frames at a time instead of the whole cut.
    Eight 8-second segments at 768x1344 would otherwise be about 12 GB of float32.
    """

    def __init__(self, parts, height, width, gains=None, chroma_offsets=None,
                 seam_blend=None, frame_counts=None):
        self.parts = parts  # [(path, skip_frames)]
        self.gains = gains
        self._frame_counts = frame_counts
        # P0 · LAB 色度逐段对齐：逐帧 [da, db] 偏移，None = 关闭（零成本）。
        self.chroma_offsets = chroma_offsets
        self.seam_blend = max(
            0, int(SEAM_BLEND_FRAMES if seam_blend is None else seam_blend))
        # 每帧一次 LAB 往返，别把 import 放在迭代体里（1161 帧查 1161 次 sys.modules）。
        self._chroma_apply = None
        if chroma_offsets is not None:
            from . import color_align
            self._chroma_apply = color_align.apply_chroma_offset
        self.total = 0
        self._counts = []
        for path, skip in parts:
            fc = (frame_counts[path]
                  if frame_counts is not None and path in frame_counts
                  else frame_count(path))
            n = max(0, fc - skip)
            self._counts.append(n)
            self.total += n
        self.shape = (self.total, height, width, 3)
        # 两条逐帧表都按 ``load_clip`` 实际解码出来的帧序数编号，而 ``self.total``
        # 读的是容器头。FFV1 边车被截短时两者会差几帧 —— 差了就等于整条校正往后
        # 错位，必须说出来，不能让人以为稳像是按帧对齐的。
        for _name, _prof in (("亮度稳定", gains),
                             ("lab 色度对齐", chroma_offsets)):
            if _prof is not None and int(_prof.shape[0]) != self.total:
                warn("join: %s 的逐帧表长 %d 与拼接帧数 %d 不一致（有段实际解码的帧数"
                     "和容器头不一样），校正会从某段起错位。",
                     _name, int(_prof.shape[0]), self.total)

    def __len__(self):
        return self.total

    def _apply(self, frame, index):
        if self.gains is not None and index < self.gains.shape[0]:
            frame = (frame * self.gains[index].to(frame.dtype)).clamp(0.0, 1.0)
        if self.chroma_offsets is not None and index < self.chroma_offsets.shape[0]:
            frame = self._chroma_apply(frame, self.chroma_offsets[index])
        return frame

    def __iter__(self):
        index = 0
        pending_frames = None
        pending_indices = None
        blended_seams = 0
        blend_n = self.seam_blend
        n_parts = len(self.parts)
        for p_idx, (path, skip) in enumerate(self.parts):
            if load_clip is _ORIGINAL_LOAD_CLIP:
                expect = (self._frame_counts.get(path)
                          if self._frame_counts is not None else None)
                images, _ = load_clip(path, include_audio=False, expect_frames=expect)
            else:
                images, _ = load_clip(path)
            if pending_frames is not None:
                ov_len = int(pending_frames.shape[0])
                can_blend = (skip >= ov_len and int(images.shape[0]) >= skip)
                if can_blend:
                    cur_ov = images[skip - ov_len:skip]
                    aligned, worst_ncc, max_diff = _seam_overlap_aligned(
                        pending_frames, cur_ov)
                else:
                    cur_ov = None
                    aligned, worst_ncc, max_diff = False, 0.0, 0.0
                if aligned:
                    for j in range(ov_len):
                        alpha = 0.5 - 0.5 * math.cos(math.pi * (j + 1) / float(ov_len + 1))
                        g_idx = pending_indices[j]
                        fa = self._apply(pending_frames[j], g_idx).float()
                        fb = self._apply(cur_ov[j], g_idx).float()
                        mixed = (fa * (1.0 - alpha) + fb * alpha).clamp(0.0, 1.0)
                        yield mixed.to(pending_frames.dtype)
                    blended_seams += 1
                    log("join video: 接缝 %d→%d S 曲线融合 %d 帧（NCC 最低 %.3f，亮度差最大 %.3f）",
                        p_idx, p_idx + 1, ov_len, worst_ncc, max_diff)
                else:
                    for j in range(ov_len):
                        yield self._apply(pending_frames[j], pending_indices[j])
                pending_frames = None
                pending_indices = None

            seg_len = int(images.shape[0])
            emit_end = seg_len
            next_skip = int(self.parts[p_idx + 1][1]) if p_idx + 1 < n_parts else 0
            if (blend_n > 0 and p_idx + 1 < n_parts
                    and next_skip >= blend_n
                    and (seg_len - skip) >= blend_n):
                emit_end = seg_len - blend_n

            for i in range(skip, emit_end):
                yield self._apply(images[i], index)
                index += 1

            if emit_end < seg_len:
                pending_frames = images[emit_end:seg_len].clone()
                pending_indices = list(range(index, index + (seg_len - emit_end)))
                index += seg_len - emit_end
            del images

        if pending_frames is not None:
            for j in range(int(pending_frames.shape[0])):
                yield self._apply(pending_frames[j], pending_indices[j])
        if blended_seams:
            log("join video: %d join(s) blended across %d-frame overlap",
                blended_seams, blend_n)

    def materialize(self):
        return torch.cat([f.unsqueeze(0) for f in self], dim=0)


def sidecar_paths(clip_path):
    """这条 clip 的**全部**伴生文件（不含 mp4 本身）。

    硬切（``nodes._clear_tail``）要把一段尾巴彻底断干净，就不能只删 mp4：
    ``.wav`` / ``.lufs`` / ``.frames.mkv`` 都在 ``cleanup`` 的白名单里，会
    永久留在会话目录，而 ``load_clip`` / ``_join_audio`` 的口径是「文件在就信
    它」—— 任何一处按路径直读 tail 的调用都会拿到被硬切掉的那段旧尾巴的音频。
    路径的推导只写在这里，调用方不要自己拼后缀。
    """
    return (latent_path(clip_path),
            _wav_path(clip_path),
            _lufs_path(clip_path),
            frames_cache.frames_path(clip_path),
            frames_cache.commit_marker_path(clip_path))


def frame_count(path):
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        if stream.frames:
            return int(stream.frames)
        return sum(1 for _ in container.decode(stream))


def video_size(path):
    """``(width, height)`` from the container header — no decoding.

    ``join`` needs the canvas once, and it used to get it by ``load_clip()``-ing
    the whole first segment: a full decode (and possibly an FFV1 sidecar read) of
    ~200 frames just to read two integers the header already has. The same call
    is what lets the join refuse a mixed-resolution chain with a sentence that
    names the problem, instead of a PyAV ``from_ndarray`` size error from inside
    the encoder several minutes in.
    """
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        ctx = stream.codec_context
        return int(ctx.width or 0), int(ctx.height or 0)


# 裁切必须严格等于回放帧数：回放是上一段尾部的**重复**，多留一帧画面就往回
# 退一帧（跳帧），少裁一帧就多播一次同样的动作（重复）。所以这里不能"找最像
# 的那一帧"—— 那会把相位差掩盖成运动倒退。帧数由 17k+5 网格唯一决定。
_ALIGN_STEP = 4              # 诊断比较用的降采样倍数


def _head_frames_gray(path, count, step=_ALIGN_STEP):
    """解出前 ``count`` 帧的灰度缩略图，只为接缝对齐用，不占内存。"""
    out = []
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i >= count:
                break
            arr = frame.to_ndarray(format="gray")
            out.append(torch.from_numpy(
                np.ascontiguousarray(arr[::step, ::step])).float().div_(255.0))
    return out


def _last_frame_gray(path, step=_ALIGN_STEP):
    frame = last_frame(path)
    if frame is None:
        return None
    arr = frame
    if arr.dim() == 3 and arr.shape[-1] == 3:      # (H, W, C) -> 亮度
        arr = arr.float().mean(dim=-1)
    elif arr.dim() == 3:                            # (C, H, W)
        arr = arr.float().mean(dim=0)
    return arr[::step, ::step].float()


def resolve_join_points(parts, fps=FPS):
    """严格按回放帧数去重，并如实报告接缝质量。

    ``parts`` 里每段的 skip 就是它开头那段「回放」的长度。回放是上一段尾部的
    重复，所以必须**不多不少正好裁掉**：
      · 少裁 k 帧 → 多播 k 帧已经看过的动作，成片在这里原地打结
      · 多裁 k 帧 → 吃掉 k 帧新内容，动作跳一大步
    两者都是跳帧，所以这里不找"最像的那一帧"，只按帧数裁。

    曾经在这里加过一个 ±N 帧的相位搜索（"找最像的那一帧当切点"），实测是错
    的：回放不是上一段尾部的逐帧拷贝，模型会重演一遍，帧与帧之间本就有相位
    差。搜索会把这个相位差吸收成位移，画面看起来接缝更"像"了，运动却往回退
    一截 —— 肉眼正是判定为跳帧。真正让接缝严丝合缝的是生成端把尾部 latent
    硬写进下一段并 mask 住（``engine.apply_latent_continue``），不是在这里挪
    切点。所以这段搜索已删除，切点唯一由 17k+5 网格决定。

    接缝质量靠诊断报告：把上一段末帧与下一段裁切点那帧比一下，差异远超段内
    基线就告警 —— 那通常意味着剧本里回放镜头的时长写错了（比如写成 1.8s，
    而 1.6s 回放按 17k+5 网格实际是 39 帧 = 1.625s），模型生成的回放长度和
    镜头描述对不上。这种错改剧本才治本，在裁切上动手脚只会把问题挪个地方。
    """
    if len(parts) < 2:
        return list(parts), []

    aligned = [parts[0]]
    notes = []
    for idx, ((prev_path, _prev_skip), (path, skip)) in enumerate(zip(parts, parts[1:]), start=1):
        seam_diff, inner_base = None, None
        try:
            tail = _last_frame_gray(prev_path)
            heads = _head_frames_gray(path, skip + 25)
            if tail is not None and len(heads) > skip:
                seam_diff = float((heads[skip] - tail).abs().mean())
                inner = [float((heads[j] - heads[j - 1]).abs().mean())
                         for j in range(skip + 1, min(len(heads), skip + 25))]
                inner_base = float(np.median(inner)) if inner else 0.0
        except Exception as exc:  # 诊断失败不影响出片
            warn("接缝诊断跳过段 %d (%s)", idx + 1, exc)

        if seam_diff is not None:
            # 只记录，不判定。段内本来就有硬切（实测段内 p99 可达 0.18，比接缝
            # 还大），拿"段内中位数"当基线必然误报 —— 判定要放到能看全段帧间差
            # 分布的地方做（tools/check_joins.py 用接缝前后局部窗口的中位数比）。
            note = {"segment": idx + 1, "skip_frames": skip,
                    "seam_diff": round(seam_diff, 5),
                    "inner_median": round(inner_base or 0.0, 5)}
            log("段%d 接缝差异 %.4f（段内中位数 %.4f，"
                         "注意段内硬切天然更大，判定请看 tools/check_joins.py）",
                         idx + 1, seam_diff, inner_base or 0.0)
            notes.append(note)

        # ★ 连续性探针（marquee_director/continuity.py）：回答"这是不是事故"。
        #   像素差回答不了 —— 刻意的硬切跳变大是对的，不受控的跳跃跳变大是
        #   事故，两者像素表现一模一样。探针靠**逐帧 NCC 对齐**找出复现窗口
        #   （我们的接缝在复现窗口末尾，不在下一段第一帧），再结合规划里的
        #   回放帧数（skip）判定：规划说有回放而画面里找不到 → 锚定没生效。
        #   失败只记不报，绝不影响出片。
        try:
            from . import continuity as _continuity

            verdict = _continuity.probe_files(prev_path, path,
                                              expected_replay=int(skip))
            # ★ 2026-12-05（第 7 轮）：判决**一律写进 note**，包括 "unknown"。以前
            #   unknown 被这个 if 挡在门外，于是"探针跑不了"的接缝在报告里连一行都没有，
            #   与"探针跑过且没问题"（那会写 ok）在报表上倒是不同——但不同在于前者彻底
            #   消失，读报告的人以为每道接缝都测过。
            _v = verdict.get("verdict")
            if _v:
                note = next((n for n in notes
                             if n.get("segment") == idx + 1), None)
                if note is None:
                    note = {"segment": idx + 1, "skip_frames": skip}
                    notes.append(note)
                note["expected_replay"] = int(skip)
                note["verdict"] = _v
                note["replay_frames"] = verdict.get("replay_frames")
                note["reason"] = verdict.get("reason")
                if _v == "unknown":
                    warn("段%d 接缝连续性**没测成**：%s", idx + 1,
                         verdict.get("reason") or "探针没有画面可比")
                log("段%d 接缝连续性 %s（复现 %s 帧 / 预期 %d 帧）：%s",
                    idx + 1, _v,
                    verdict.get("replay_frames"), int(skip),
                    verdict.get("reason"))
        except Exception as exc:                                  # pragma: no cover
            warn("接缝连续性探针跳过段 %d (%s)", idx + 1, exc)
        aligned.append((path, skip))
    return aligned, notes


def _seam_times(parts, fps, frame_counts=None):
    """Seconds at which each seam lands in the joined timeline.

    Part 0 contributes ``frames - skip`` frames; the seam in front of part *i*
    sits at the sum of everything before it. ``skip`` is the replay window the
    join trims off the front of every segment after the first.
    """
    out = []
    at = 0
    for i, (path, skip) in enumerate(parts):
        if i:
            out.append(at / float(fps))
        try:
            fc = (frame_counts[path]
                  if frame_counts is not None and path in frame_counts
                  else frame_count(path))
            at += max(0, fc - int(skip))
        except Exception:
            pass
    return out


def _film_audio_report(parts, audio, total_frames, fps, frame_counts=None):
    """Measure the finished film's audio track. Read-only; never fails a join.

    Every other audio check in this package ran on a *segment*. The film is
    assembled afterwards -- trimmed by frame, re-welded at each seam, mastered
    as a whole -- so those numbers describe the parts, not the deliverable.
    A failing probe must never lose a finished render, so every error here is
    swallowed and reported as "not measured".
    """
    if not audio:
        return None
    try:
        return audio_master.film_audio_report(
            audio["waveform"], audio["sample_rate"],
            seam_seconds=_seam_times(parts, fps, frame_counts=frame_counts),
            picture_seconds=(float(total_frames) / float(fps))
            if total_frames else None)
    except Exception as exc:
        warn("成片音轨体检没跑成（%s: %s）—— 成片照常发布",
             type(exc).__name__, exc)
        return None


def join(parts, out_path, fps=FPS, crf=None, stabilize=0.0,
         gop=None, bframes=None, preset=None, report=None, codec="h264",
         lab_align=0.0):
    """Concatenate segments, dropping each one's replayed opening.

    ``parts`` is ``[(path, skip_frames), ...]``. Segment N opens on an exact replay
    of segment N-1's last ``skip_frames`` frames -- that replay is the join -- so
    those frames come off the front of every segment after the first or the motion
    stutters once per cut.

    ``stabilize`` additionally flattens the chain's slow drift away from its own
    opening; see ``drift_profile``. It costs one extra decoding pass and no GPU.

    ``lab_align`` (P0, default 0 = off) additionally aligns each segment's CIELAB
    a*/b* chroma to the previous segment's anchor tail; see ``color_align``. It
    only moves chroma, never L*, so it composes with ``stabilize`` without double
    correcting brightness -- and it is measured on the *stabilised* frames, which
    is why ``drift_profile`` runs first. Costs one extra decoding pass (no GPU).
    Off by default: zero cost and byte-identical output.

    ``report`` is an optional dict filled in place with what the join learned, so
    the caller can put it in the run report instead of leaving it in the log:

    ``{"seams": [{"segment", "skip_frames", "seam_diff", "inner_median"}, ...],
       "frames": int}``

    Every entry is the difference between the previous segment's last frame and
    the frame the next one was cut at, next to the median frame-to-frame
    difference just inside that next segment. A seam that measures *far* above
    its own inner baseline is a real splice -- usually a replay window whose
    length in the script does not match the frame grid -- and that is exactly the
    thing that is invisible in the log and obvious in the finished film.
    """
    if not parts:
        raise ValueError("nothing to join")
    if crf is None and str(codec or "").strip().lower() not in (
            "av1", "libsvtav1", "svtav1"):
        # ★ AV1 走 None，让 ``_encode_video`` 取 AV1_CRF —— FILM_CRF=10 是 H.264
        #   的刻度，原样搬到 SVT-AV1 上会得到一个又大又没必要的那一档。
        crf = FILM_CRF

    # 裁切点按实测校准（回放的运动相位会漂几帧）；音频同样用校准后的值，
    # 否则画面接上了、声音还差半句。
    parts, _join_notes = resolve_join_points(parts, fps=fps)

    # ★ 画布从容器头读，不解码整段（见 video_size）。顺带把「各段分辨率不一致」
    #   在这里拦下：混合分辨率的链在 pixel 交接模式下是**合法**的（那个模式可以
    #   重编码缩放），但拼接必须在同一画布上编码，PyAV 只会在编码到第 N 段时
    #   报一个 from_ndarray 的形状错误，离根因很远。
    sizes = {}
    for path, _skip in parts:
        try:
            sizes[path] = video_size(path)
        except Exception as exc:                                  # pragma: no cover
            warn("join: 读不出 %s 的尺寸（%s: %s）",
                 os.path.basename(path), type(exc).__name__, exc)
    distinct = sorted({s for s in sizes.values() if s[0] and s[1]})
    if len(distinct) > 1:
        raise ValueError(
            "拼接失败：各段分辨率不一致（%s）。H3 一条链的成片只能有一种画布 —— "
            "中途改过输出宽高，或某段是在 pixel 交接模式下重编码成别的尺寸。"
            "把「H3 链路设置」/「H3 导演」的宽高统一，并用「选择渲染段」把"
            "尺寸不对的段重渲一遍。"
            % "、".join("%dx%d" % wh for wh in distinct))
    if distinct:
        width, height = distinct[0]
    else:                                       # 头里读不到尺寸的极端情况
        probe, _ = load_clip(parts[0][0])
        height, width = int(probe.shape[1]), int(probe.shape[2])
        del probe

    # 一次性读取每段帧数，避免 drift / audio / _StreamedFrames / _seam_times 重复打开容器。
    frame_counts = {}
    for path, _skip in parts:
        if path not in frame_counts:
            frame_counts[path] = frame_count(path)

    # 顺序是**先稳像定全局、再按校正后的帧估色度**：drift_profile 的逐通道 RGB gain
    # 本身就会顺带搬色度，lab 必须看同一批真正要写出去的帧，否则两道校正各修一半、
    # 在接缝上互相拉扯。两者都不动采样，只多解一遍盘上的段。
    gains = drift_profile(parts, stabilize, fps=fps, frame_counts=frame_counts)
    chroma_offsets = None
    if float(lab_align or 0.0) > 0.0:
        from . import color_align
        lab_stats = {}
        _lab_loader = (
            (lambda p: load_clip(p, include_audio=False, expect_frames=frame_counts.get(p)))
            if load_clip is _ORIGINAL_LOAD_CLIP else load_clip
        )
        chroma_offsets = color_align.lab_chroma_profile(
            parts, lab_align, loader=_lab_loader, gains=gains, stats=lab_stats)
        note = color_align.lab_align_report(chroma_offsets, lab_stats)
        if not note:
            # 开着却什么都没做必须说清楚是哪种情况，不能留一个空串让人自己猜。
            note = "lab 色度对齐：开着，但没有要搬的偏色（单段链，或各段色度已在阈值内）"
        log("join: %s" % note)
        if report is not None:
            report["lab_align"] = note

    audio = _join_audio(parts, fps, frame_counts=frame_counts)
    frames = _StreamedFrames(parts, height, width, gains=gains,
                             chroma_offsets=chroma_offsets,
                             frame_counts=frame_counts)
    # The film is the only thing that ships, and it is assembled here -- so the
    # audio checks that ran on the segments say nothing about it. Measure the
    # joined track once, before the muxer, and put the numbers in the report.
    audio_report = _film_audio_report(
        parts, audio, frames.total, fps, frame_counts=frame_counts)
    if audio_report is not None:
        note = audio_master.film_audio_note(audio_report)
        if note:
            log("%s", note)

    out_parent = os.path.dirname(out_path)
    if out_parent:
        os.makedirs(out_parent, exist_ok=True)
    tmp = out_path + ".tmp.mp4"
    # _save_h264 既支持惰性 _StreamedFrames，也支持真 tensor，所以不再需要
    # 先 components 再 save_to 那一层；失败时它自己回落到 ComfyUI 官方路径。
    # ★ 2026-12-03：编码/发布都要么完整成功、要么不留痕迹。
    #   以前 ``_save_h264`` 抛错会把 ``.tmp.mp4`` 永久留在会话目录；而旧成片的
    #   边车是**先删后发布**，``os.replace`` 一旦被播放器占用而失败，就只剩
    #   一个没有音轨/帧缓存的 mp4。这里把边车删除挪到发布成功之后，失败时
    #   清掉临时文件并原样保留旧成片与其边车。
    try:
        _save_clip_codec(tmp, frames, audio, fps, crf, codec,
                         gop=gop, bframes=bframes, preset=preset)
        _replace_with_retry(tmp, out_path)
    except BaseException:
        _cleanup_temp(tmp)
        raise
    # A joined film has no sidecars of its own. Remove the previous take's
    # caches only after the replacement is published, so a failed publish
    # cannot strip the old film of its own companions.
    for sidecar_path in (_wav_path(out_path), _lufs_path(out_path),
                         frames_cache.frames_path(out_path),
                         frames_cache.commit_marker_path(out_path)):
        _remove_sidecar(sidecar_path)
    if report is not None:
        report["seams"] = list(_join_notes or [])
        report["frames"] = int(frames.total)
        report["width"] = int(width)
        report["height"] = int(height)
        if audio_report is not None:
            report["audio"] = audio_report
    return out_path, frames.total


def _resample_waveform(waveform, sr_in, sr_out):
    """(batch, ch, samples) float tensor: ``sr_in`` → ``sr_out``，dtype/device 保留。

    ★ scipy 而不是 torchaudio（2026-10-18 第三轮自查，借鉴 ComfyUI 核心
      2026-09-22 提交 b16023b「Remove torchaudio dependency」的方向）：核心已
      把 torchaudio 从依赖里拿掉，本 venv 里它还在，但 requirements 不再钉它
      —— 下一次 Desktop 重建环境它就没了，届时 ``import torchaudio`` 会在
      join 遇到混合采样率段时把整条成片路径打崩，报错点离根因十万八千里。
      scipy 已是 ``audio_master`` 的硬依赖；``resample_poly``（Kaiser 窗
      sinc，多相 FIR）与 ``torchaudio.functional.resample`` 同类，44100→32000
      这种整数比化简后直接可用。
    """
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out)) or 1
    x = waveform.detach().cpu().numpy()
    y = resample_poly(x, int(sr_out) // g, int(sr_in) // g, axis=-1)
    out = torch.from_numpy(np.ascontiguousarray(y))
    return out.to(device=waveform.device, dtype=waveform.dtype)


def _master_tensor(waveform, rate, entry, **kwargs):
    """Run one of ``audio_master``'s numpy entry points on a ComfyUI waveform.

    Takes and returns (batch, channels, samples) -- or (channels, samples), which
    some callers hand over. Returns the input **untouched** if the shapes do not
    line up, and raises only what the caller should see, so the caller can decide
    how loudly to complain.
    """
    batched = waveform.ndim == 3
    signal = waveform[0] if batched else waveform
    out = entry(signal.detach().cpu().numpy(), rate, **kwargs)
    if np.shape(out) != tuple(signal.shape):
        return waveform
    out = torch.from_numpy(np.ascontiguousarray(out))
    return out.unsqueeze(0) if batched else out


def _is_mastered_tensor(waveform, rate, target_lufs=None):
    """True when a ComfyUI waveform already sits at the delivery target.

    ``target_lufs`` is the per-segment target read from the clip's ``.lufs``
    companion (or classified at save time); passing it keeps this check and the
    mastering pass in agreement so a segment is never shaped twice. Same shape
    handling as ``_master_tensor``, and deliberately total: an unmeasurable
    signal answers *no*, so the caller masters it. That is the safe direction --
    the cost of mastering twice is a little shaping, the cost of not mastering is
    a segment 8 LU down in the finished film.
    """
    try:
        batched = waveform.ndim == 3
        signal = waveform[0] if batched else waveform
        return audio_master.is_mastered(signal.detach().cpu().numpy(), rate,
                                        target_lufs=target_lufs)
    except Exception:
        return False


def _join_audio(parts, fps, frame_counts=None):
    """Concatenate the soundtracks, each cut to exactly its own kept frames.

    Every part is trimmed or padded to its video length before it is appended.
    Letting audio run even a fraction long is how a chain drifts: the error is not
    corrected at the next join, it accumulates across all of them.

    Two things happen here beyond concatenation, both of them structural rather
    than cosmetic -- see ``audio_master`` for the measurements behind them:

    * Each segment is read from its **WAV sidecar** when one exists. The segment
      mp4 carries AAC, and reading that back means the soundtrack is encoded
      twice on its way to the finished film (once per segment, once for the
      join). The sidecars are already written for handoff tails; writing them for
      segments too removes one whole generation.
    * Each segment is loudness-matched **before** it is appended. H3 renders every
      segment in its own pass and the per-segment normaliser in ComfyUI never
      fires on this model, so the segments arrive 7.8 LU apart. A single gain over
      the joined track cannot repair that; it only moves the whole film.
    * Segments that are *already* at the target are left alone. They reach that
      state by being mastered in ``save_clip`` when they were written, which is
      what makes a single segment listenable before the film exists; re-shaping
      them here would spend their headroom a second time. ``is_mastered`` is the
      test, so a segment written by an older build -- still raw -- is still fixed.
    """
    rate = None
    pieces = []
    from_sidecar = 0
    for idx, (path, skip) in enumerate(parts):
        # Prefer the float-PCM sidecar: reading the mp4 means a second AAC
        # generation on the way to the finished film.
        sidecar = _wav_path(path)
        clip_audio = (read_audio(sidecar)
                      if _sidecar_is_current(path, sidecar) else None)
        if clip_audio is not None:
            from_sidecar += 1
        else:
            clip_audio = read_audio(path)
        fc = (frame_counts[path]
              if frame_counts is not None and path in frame_counts
              else frame_count(path))
        kept = max(0, fc - skip)
        want_seconds = kept / float(fps)
        if clip_audio is None:
            # ★ 2026-12-05（第 7 轮）：这里以前一声不吭 —— 一段"读不出音轨"的段在
            #   成片里就是一段纯静音，而报告与日志都写着成功。用户听到 3 秒没声音，
            #   回头查什么也查不到（下面按长度补零那条同理）。
            warn("join audio: %s 读不出音轨 —— 这段在成片里是 %.2fs **纯静音**",
                 os.path.basename(path), want_seconds)
            pieces.append((path, None, None, want_seconds))
            continue
        if rate is None:
            rate = int(clip_audio["sample_rate"])
        waveform = clip_audio["waveform"]
        if int(clip_audio["sample_rate"]) != rate:
            waveform = _resample_waveform(
                waveform, int(clip_audio["sample_rate"]), rate)
        start = int(round(skip / float(fps) * rate))
        want = int(round(want_seconds * rate))
        xfade_samples = (int(round(rate * SEAM_XFADE_MS / 1000.0))
                         if SEAM_XFADE_MS > 0 else 0)
        lead = None
        if idx > 0 and skip > 0 and xfade_samples > 0 and start >= xfade_samples:
            lead = waveform[..., start - xfade_samples:start].clone()
        cut = waveform[..., start:start + want]
        if cut.shape[-1] < want:
            # 音频流比画面短（截断的段文件、或尾锚被裁掉的那几帧）：补静音到画面长度。
            warn("join audio: %s 的音轨比画面短 %.1f ms —— 段尾补静音，"
                 "画面对齐不受影响，但那几帧没有声音",
                 os.path.basename(path),
                 (want - cut.shape[-1]) * 1000.0 / rate)
            cut = torch.cat(
                [cut, torch.zeros(cut.shape[:-1] + (want - cut.shape[-1],), dtype=cut.dtype)],
                dim=-1)
        pieces.append((path, cut, lead, want_seconds))

    if rate is None:
        # 没有任何一段读得出音轨（上面循环已逐段 warn 过）。以前这里直接 return None，
        # 于是成片是一条**没有音轨**的 mp4，日志里除了几段"读不出音轨"之外没有任何一句
        # 说到成片没声音 —— 拼接本身还是绿的。
        warn("join audio: ⚠ %d 段全都读不出音轨 —— 成片**没有声音**" % len(parts))
        return None

    log("join audio: %d/%d segment(s) from WAV sidecar "
                 "(no second AAC generation), %d from mp4",
                 from_sidecar, len(parts), len(parts) - from_sidecar)

    channels = next((p.shape[1] for _, p, _, _ in pieces if p is not None), 1)
    filled = []
    leads = []
    matched = 0
    # ★ 四元组带着各自的 ``path`` 与 ``lead``：``.lufs`` 伴生文件是**每段一个**目标。
    for path, piece, lead, seconds in pieces:
        if piece is None:
            # A segment with no audio track still occupies time in the cut.
            piece = torch.zeros(1, channels, int(round(seconds * rate)))
            lead = None
        target = _read_lufs_target(path)
        # 有伴生 = 保存时已母带化（已过 40 Hz 高通与 tonal shaping）。
        was_mastered = target is not None
        if target is None and audio_master.ENABLED:
            # 无伴生（旧版本产物，或成片后清理扫掉了伴生再重建音轨）：
            # **先吸附**到最近的规范档位 —— 已母带化的音频离 -11/-13/-16
            # 很近，吸附命中就按「已母带」对待，守卫放行或仅做电平校正；
            # 吸不上（离所有档都远）才是原始段，按音频自身分类走完整处理。
            # ★ 顺序是实测出来的（v17 重建，2026-10-18）：直接对已母带化
            #   音频跑 profile_target 会分错档 —— 一条裁剪后 -14.3 LUFS 的
            #   中性段被判战场档、回来烫 +5.9 dB，三条对白段被拉高 +3.4 dB。
            #   高通与 shaping 已经改过频谱，分类器看到的不是原始信号。
            try:
                np_piece = piece.detach().cpu().numpy()
                target = audio_master.snap_target(np_piece, rate)
                if target is None:
                    target = audio_master.profile_target(np_piece, rate)
                else:
                    was_mastered = True
            except Exception:
                target = None
        if audio_master.ENABLED:
            try:
                # Segments are mastered when they are saved, so most of them are
                # already at the target by the time they get here and re-shaping
                # them would only spend their headroom a second time. The guard
                # is what lets both passes coexist: a segment an older build
                # wrote is still raw and gets fixed, a current one is left alone.
                # ``target`` is the same number ``save_clip`` wrote, so the two
                # passes can never disagree on what "already mastered" means.
                if _is_mastered_tensor(piece, rate, target):
                    matched += 1
                else:
                    # 将 lead 与 piece 拼接后一起过 master_segment 再拆回，确保重叠前导与正文
                    # 经过完全一致的增益与滤波状态。
                    lead_len = int(lead.shape[-1]) if lead is not None else 0
                    work = (torch.cat([lead, piece], dim=-1)
                            if lead_len > 0 else piece)
                    work = _master_tensor(work, rate,
                                          audio_master.master_segment,
                                          target_lufs=target,
                                          hp_hz=None if was_mastered
                                          else audio_master.HIGHPASS_HZ,
                                          shape_tone=not was_mastered,
                                          pre_limit=not was_mastered)
                    if lead_len > 0:
                        lead = work[..., :lead_len]
                        piece = work[..., lead_len:]
                    else:
                        piece = work
            except Exception as exc:
                warn("segment mastering skipped (%s: %s)",
                                type(exc).__name__, exc)
        filled.append(piece)
        leads.append(lead)
    # 接缝处理顺序：
    #   1) ``_crossfade_seam_audio`` 用后段 skip 重放音频前导窗做等功率重叠交叉淡化；
    #   2) ``_weld_seam_fades`` 对未走重叠交叉淡化的接缝（如硬切）做 2ms 微淡变。
    xfaded_joins = _crossfade_seam_audio(filled, leads, rate)
    filled = _weld_seam_fades(filled, rate, skip_joins=xfaded_joins)
    waveform = torch.cat(filled, dim=-1)

    if audio_master.ENABLED and matched:
        log("join audio: %d/%d segment(s) already at "
                     "delivery level (mastered when saved), %d matched here",
                     matched, len(pieces), len(pieces) - matched)

    # Last stop before the muxer, and the only point where the finished
    # soundtrack exists as one signal. The high-pass is skipped because the
    # per-segment pass already did it (two 2nd-order sections at the same corner
    # are a 4th-order high-pass, whose step overshoot measurably *raises* the
    # true peak), the tone shaping is skipped because the per-segment pass
    # already applied it (applying a 2.5 dB shelf and a 3.5 dB dip twice makes a
    # 5 dB shelf and a 7 dB dip), and the pre-limiter is skipped because the
    # segments are already mastered -- applying it again cost 3.6 dB of headroom
    # for nothing.
    if audio_master.ENABLED:
        try:
            # normalize=False: each segment was already brought to *its own*
            # per-segment target when it was saved (see profile_target /
            # master_segment). Re-normalising the whole film to one LUFS would
            # flatten the very dynamics this change introduces, so the join only
            # applies the final true-peak safety clamp and leaves the levels as
            # the segments left them.
            waveform = _master_tensor(waveform, rate, audio_master.master,
                                      hp_hz=None, pre_limit=False,
                                      shape_tone=False, normalize=False)
        except Exception as exc:
            # Losing a finished render to an audio polish step would be a bad
            # trade, so anything unexpected leaves the mix exactly as it was.
            warn("audio mastering skipped (%s: %s)",
                            type(exc).__name__, exc)

    return {"waveform": waveform, "sample_rate": rate}


def last_frame(path):
    """Decode just the final frame of a clip, without reading the whole thing.

    Used for the per-segment preview of a segment that was reused from cache: the
    footage is already on disk and decoding 192 frames of 480x864 to show one
    thumbnail would cost a gigabyte for nothing.
    """
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
        if duration > 0.5:
            try:
                container.seek(int((duration - 0.5) / stream.time_base), stream=stream)
            except av.error.PyAVError:
                pass
        frame = None
        for frame in container.decode(stream):
            pass
        if frame is None:  # seek overshot a very short clip; start over
            container.seek(0, stream=stream)
            for frame in container.decode(stream):
                pass
        if frame is None:
            return None
        # gbrpf32le, not rgb24: it is what ComfyUI's own decoder uses, and it carries the
        # stream's BT.709 tagging through the conversion. Going via rgb24 picks up
        # swscale's default matrix instead and shifts saturated colours by up to 0.09.
        return torch.from_numpy(frame.to_ndarray(format="gbrpf32le").copy())
