"""The current nodes.

★ **命名规范（2026-10-10 全量统一）**：``node_id`` 一律 ``H3`` + 大驼峰，
``display_name`` 一律 ``H3 中文名（一句话说明）``，不带 emoji、不带包名。
节点 ID 是工作流 JSON 里 ``"type"`` 的那个字符串，也是 ``/h3/*`` 路由、
前端 ``findNodeByClass`` 和 README 对照表用的同一个词 —— 同一个节点在六处
（注册表 / 画布标题 / 面板文案 / 报错指路 / 文档 / 工作流 JSON）必须叫同一个
名字，否则用户按文档找不到节点。

**节点 ID ↔ 中文名 ↔ 产出目录**（目录都相对 ComfyUI 自己的输出目录；
``session.output_root()`` 是全包唯一解析它的地方）：

* ``1 · 核心流程``
  - ``H3ChainSettings``   = 「H3 链路设置」（含内置低噪补步） —— 不写盘
  - ``H3PromptPackParser`` = 「H3 分镜提示词 PACK」（含内置自动存档） —— 可选写 ``storyboard.json``
  - ``H3Director``        = 「H3 导演」 —— ``h3_continuous/<剧本名>_vN/``
    （段 mp4、manifest.json、成片、时间线）；开「逐段导出」时另写
    ``h3_seg_export/<时间戳>/``，**故意在总根之外**（那是交付物，清理不碰）
* ``2 · 画质与剧本增强``
  - ``H3Refine``          = 「H3 二采精修」（含可选 3D Latent 放大） —— 不写盘
  - ``H3FaceRefine``      = 「H3 脸部修复」 —— 不写盘
  - ``H3ScriptTranslate`` = 「H3 剧本英译」 —— 不写盘
* ``3 · 独立工具``
  - ``H3StoryboardIO``    = 「H3 剧本读写（存档/读档合一）」 —— 读写 ``h3_continuous/<剧本名>_vN/storyboard.json``
  - ``H3Export``          = 「H3 成片导出」 —— 独立拼接 / 编码 / 稳像 / 质检导出

* ``H3RenderSegment`` / ``H3RepairSegment`` = 「H3 渲染单段」/「H3 修复单段」 ——
  **引擎类，不注册**：``H3Director`` 直接调它们的 ``execute_prepared()``，所以类留在包里，
  但"一个镜头接一个节点"那种接线范式已经没有了。修复单段写回同一个会话目录。

已下线的旧节点（2026-09-20）：``H3ScriptBatchRender`` / ``H3ScriptRepairSegment`` /
``H3ChainToVideo`` / ``H3LoadSession`` / ``H3SegmentTimeline`` /
``H3ShotPrompt`` / ``H3ShotsBoard`` / ``H3ShotRenderer``；
以及已整合移除的重复节点：``H3StoryboardSave`` / ``H3StoryboardLoad``（合并为 ``H3StoryboardIO``）、
``H3SigmaRefine``（内置进 ``H3ChainSettings``）、
``H3VideoShotSplit``（保留在 ``H3Director`` 源视频自动切分）、
``H3Preflight``（统一由前端诊断面板与 ``/h3/preflight`` 提供）。

Every ``H3RenderSegment`` is its own node execution, so its ``video`` output
populates -- and can feed a Preview Video node, or anything else -- the moment
that one segment finishes, independent of how many more are still to come. That
is also what makes resume robust to a hard kill: the manifest is rewritten after
every segment's own execute() returns, not once at the end of a run that might
not reach one.
"""

import gc
import os
import shutil
import time

import comfy.utils
from comfy_api.input_impl import VideoFromFile
from comfy_api.latest import ComfyExtension, io

from . import session as session_mod
from . import video_io
from . import frames_cache
from . import subtitle_qc
# ★ 2026-12-04：语音内容质检（说话内容与剧本对不对得上）。**默认关闭**
#   （MARQUEE_DIALOGUE_QC=0），所以默认既不加载 whisper 也不写任何判决字段。
from . import dialogue_qc
# ★ 2026-12-11：段慢的判据只有一个数（``STEP_SLOW_MULT``）。下面「本段实测」那条
#   是**事后**按帧数判，stepclock 是**事中**按单步秒数判，同一件事的两端，各写一份
#   就等于两份真相（本包为这个栽过 v27 / v35 / v47 / v51 四次）。
from . import stepclock as stepclock_mod
from .core.grid import (
    FPS,
    MAX_ASPECT_RATIO,
    MIN_ASPECT_RATIO,
    audio_clock_error_ms,
    audio_latent_frames,
    guide_length_up,
    nearest_chain_length,
    on_both_clocks,
    seconds_to_frames,
)
from .core.log import log
from .core.inputs import ordered_autogrow
from .core import join_plan
from .engine import (
    DECODE_CONSENSUS_MIN_PIXELS,
    DECODE_PASSES,
    DECODE_TILE_SIZES,
    DRIFT_RAMP,
    HANDOFF_PROFILE,
    REPLAY_EXIT_MASK,
    anchor_frames,
    arrest_drift,
    color_noise_limits,
    describe,
    decoder_color_noise,
    free_between_segments,
    latent_signature,
    latent_tail,
    picture_only,
    push_preview,
    render_segment,
    tail_signature,
    take_tail,
    unload_due,
    unload_every_int,
)
from . import wardrobe as wardrobe_mod
from .core.env import env_int
from .h3.vram import residency_line, vram_pressure_note
from .storyboard import segment_frames

CATEGORY = "ComfyUI_Marquee_Director/1 · 核心流程"

#: 防字幕质检不可用的告警**整条链只出一次**（每段都刷会盖掉真正的日志）。
#: 状态本身每段都记进 manifest（subtitle_qc=skipped），所以不靠刷屏也不会丢。
#: ★ 刻意用容器而不是裸布尔量：函数体里给模块级名字赋值会让**整个函数**把它当
#:   局部变量，先读的那一句直接 UnboundLocalError（2026-12-04 10:16 实测崩在这）。
_QC_SKIP_STATE = {"warned": False}

#: 语音内容质检不可用的告警同样**整条链只出一次**，理由与 _QC_SKIP_STATE 相同。
_DIALOGUE_QC_STATE = {"warned": False}


def _lossless_frames(settings):
    """这一段要不要写 FFV1 无损边车（H3Director 的「段缓存像素」控件决定）。

    单独一个函数而不是到处写 `settings.get(...) == "ffv1"`：段与尾锚两处都必须用
    同一个判断，两边漂移一寸，就会出现「段有边车、尾锚没有」这种读起来精度不一致
    的会话。
    """
    return frames_cache.enabled_for(settings)


def _qc_picture_seconds(segment, frames=None):
    """这段的**画面**时长（秒），给语音质检切段尾窗用。

    ★ 2026-12-05（第 7 轮）：``dialogue_qc.scan`` 的 ``seconds`` 参数声明了却一次都
      没被传过，窗尾因此落在 AAC 解码出来的样本数上 —— 实测 seg_01 画面 294 帧 =
      12.250s，容器里的音频 393216 样本 = 12.288s，窗比画面晚 38ms 结束，核对的是
      "音频尾巴"而不是剧本最后一句所在的画面窗。接缝回放窗（39 帧 = 1.625s）以画面
      为准，两处必须同一个时钟。
    ★ 用 ``length``（网格帧数）而不是用户填的 ``seconds``：后者会被网格向上对齐，
      两者不等时真相在帧数那边。
    ★ ``frames`` 给了就用它 —— 渲染**之后**那处调用点手上就是真帧数，而规划和真帧数
      可以不一致（引擎自己换种子重采、snap 之外丢掉尾帧）。同一轮里"成片秒数"也是按
      这个口径改的（见 ``video_io.join`` 的 ``report["frames"]``）：能测就别猜。
    """
    if frames is None:
        try:
            frames = segment.get("length")
        except AttributeError:
            return None
    try:
        frames = int(frames)
    except (TypeError, ValueError):
        return None
    return frames / float(FPS) if frames > 0 else None


def _head_replay_seconds(anchor):
    """本段**段首**复播上一段尾巴的秒数，给语音质检的段首免检窗用。

    ★ 2026-12-13：唯一出处。以前三处调用点各拿各的数，其中两处拿的是 ``handoff``
      —— 那是本段**交给下一段**的尾巴（``core/join_plan.seam_skip`` 的口径，
      "这个字段属于交出方"），不是本段开头复播的那一截。两个含义在"全片只有一个
      全局回放秒数"时恰好相等，所以一直没出事；一旦逐镜 ``replay_in/tail_out``
      不同（``storyboard._timing:320-326`` 同时给了 ``replay_frames`` 与
      ``tail_frames``），或者修的是**最后一段**（它没有尾巴可交 → ``handoff`` 为
      0），免检窗就静默失效：实测同一份 seg_06 同一份提示词，``head_s=0`` 判
      "剧本外多说 8 音节 '真的是为了发婚吗'（转写第 1/19 音节处）"，
      ``head_s=1.625`` 同一段落被 ``dialogue_qc:806-815`` 认成复播、不再计多说。
      那次误判换来的是一整段 20 分钟的重渲。

    口径：**看真正喂给引擎的那段锚点有多长**（``start_anchor`` / ``anchor``），
    没有锚点就没有复播，窗就是 0 —— 首段因此不再白白免检掉开头 1.625 秒
    （那是过去 ``head_s=handoff/FPS`` 的副作用：把不存在的复播也免了）。
    """
    return max(0, int(anchor_frames(anchor))) / float(FPS)


def _render_identity(vae=None):
    """这一版**渲染代码自身**的身份，写进每条 manifest 记录，命中前对账。

    与缓存键的分工：``segment_key`` 指纹的是**输入**（提示词、种子、参考图、画布、
    模型、渲染旋钮），它对"代码升级"完全失明。这里收集的是那些**改了就改变段文件像素
    本身**的实现常量：解码路数 / tile 几何 / 共识门槛 / 段编码 GOP 与 B 帧。

    ★ 只收模块级常量，**不收面板控件**：画质、关键帧间隔这些控件在 Director 上，
      注释里明确写着"不进 segment_key、不会触发重渲"（director.py:1928 / :1938）。把它们
      卷进来会让一次随手调节变成整片重烧（每段约 8 分钟）。
    ★ 不做哈希：这个字符串会出现在「这一段为什么没复用」的报表里，可读优先。

    ★ 2026-12-10：加了 ``vae``，它是这条身份里**唯一**的例外（也是唯一被哈希的一项）。
      VAE 是面板控件，但它不是"随手调节"那一类 —— 解码器换一份权重就是换掉每一帧的
      像素，和换 tile 几何同级。缓存键那边 ``model_digest`` 只看 DiT 的类名与 LoRA
      补丁（同类的另一份权重文件它看不见），所以在换 VAE 这件事上键和身份原本都是
      瞎的。实测：换成另一份权重后前两段全部「复用磁盘缓存」，新权重一帧没解出来。
      不传 ``vae``（旧调用点、离线测试）时这一项整个不出现，于是旧记录必然对不上、
      判为重渲 —— 这正是想要的方向：旧记录无从证明自己是哪份权重解出来的。

    旧记录里没有这个字段 —— 那正是 2026-12-02 之前、三路中值解码还不存在时渲染的
    产物，必须判为不可信、重渲一次；此后每条新记录都带身份，自动维持一致。
    """
    parts = (
        "pipe:%s" % (session_mod.RENDER_PIPELINE_ID or "v2"),
        "decode:%d" % DECODE_PASSES,
        "tiles:%s" % "/".join(str(s) for s in DECODE_TILE_SIZES),
        "gate:%d" % int(DECODE_CONSENSUS_MIN_PIXELS),
        "crf:%s" % video_io.SEGMENT_CRF,
        "gop:%d/bf:%d" % (video_io.H264_GOP, video_io.H264_BFRAMES),
        # 交接 mask 曲线的形状与 drift 的施加方式，和 tile 几何同级：它们决定下一段
        # 从什么样的锚里长出来，改一次就等于所有段换了接缝。2026-12-11 这两项都变了
        # （head 1.0 -> release 曲线、drift 由整段平铺改为尾窗斜坡），所以旧记录必然
        # 判为过期 —— 那是正确的判决，不是误报。
        "handoff:%s%.2f" % (HANDOFF_PROFILE, REPLAY_EXIT_MASK),
        "drift:%s" % ("ramp" if DRIFT_RAMP else "flat"),
    )
    if vae is not None:
        parts += ("vae:%s" % session_mod.vae_digest(vae),)
    return "|".join(parts)


def _identity_vae_only(old, new):
    """两串渲染身份**只有 VAE 那一项**不同吗？

    旧记录压根没有 ``vae:`` 这一项时必须是 False：那不是"换了 VAE"，是"无从对账"，
    两者说成一回事会让面板指错方向（用户会去翻 VAELoader，而该翻的是旧记录本身）。
    """
    old, new = str(old or ""), str(new or "")
    if "vae:" not in old or old == new:
        return False

    def without_vae(value):
        return [item for item in value.split("|") if not item.startswith("vae:")]

    return without_vae(old) == without_vae(new)


def _cached_frame_artifact(path):
    """Scan the exact cached pixels before resume can bless them as a good segment.

    ★ 复检必须和渲染路径用**同一条否决线**（含 env 覆盖）。灰区素材在渲染时是
      "留证放行"的，若这里还按旧的 0.20 单级线判坏，就会把刚放行、本来就干净的
      成片每轮强制重渲一遍 —— 复检比首渲更严格是没有道理的。
    """
    images, _audio = video_io.load_clip(path)
    try:
        return decoder_color_noise(images,
                                   fraction_limit=color_noise_limits()[1])
    finally:
        del images, _audio


def _segment_cache_key(settings, segment, handoff, previous_key, hard_cut=False):
    """普通段保持旧键不变；硬切段显式断开前段并标记自己的缓存语义。"""
    key = session_mod.segment_key(settings, segment, handoff, previous_key)
    return "hard_cut|" + key if hard_cut else key


def _clear_tail(sess, index):
    """硬切段不留下可被后续修复误读的像素 / latent 尾巴。

    ★ 2026-12-01：边车（``.wav`` / ``.lufs`` / ``.frames.mkv``）以前没跟着删。
      ``seg_NN.tail.wav`` 与 ``.lufs`` 都在 ``cleanup`` 的白名单里，于是 tail.mp4
      消失之后它们会**永久留在会话目录**；而 ``load_clip`` / ``_join_audio`` 的
      取值口径是「文件在就信它」，任何一处按路径直接读 tail 的调用都会拿到一段
      属于被硬切掉的旧尾巴的音频。硬切的语义是「这里断开」，边车也得一起断。
    """
    tail = sess.tail_path(index)
    for path in (tail,) + tuple(video_io.sidecar_paths(tail)):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


# 2026-09-20 清理：STABILIZE_TOOLTIP 是旧节点下线后遗留的（全包零引用），
# 但它记的东西没处可查 —— 已回收进 director.py 的 stabilize 控件 tooltip
# （译成中文，与其余控件一致），不是删掉。

DRIFT_ARREST_TOOLTIP = (
    "Pull each handoff's colour and exposure back toward SEGMENT 1's before pinning "
    "it, as a fraction of the measured error. 0 is off.\n\n"
    "Chained generation has no absolute reference: each segment is told only to "
    "continue from the last, so wherever segment N ended up becomes the truth for "
    "N+1 and a small bias compounds. Left alone a six-shot chain loses about 8 L* of "
    "face brightness and 0.24 of ArcFace cosine, none of it visible at any one join.\n\n"
    "★ 2026-12-11: both sides of the error are now measured over the **handoff "
    "window** and the shift is ramped in across it (0 at the far end, full at the "
    "seam). It used to be measured over the whole segment and applied flat, which "
    "does not correct drift -- measured on a live chain, whole-segment gaps and tail "
    "gaps had Pearson r = -0.008, and 10 of the 24 channels were pushed away from "
    "where they needed to go. Do not read the old numbers across this change.\n\n"
    "0.3-0.5 is the useful range now: that closes 30-50% of the real tail gap per "
    "join. It is deliberately a fraction and not a reset -- the previous segment "
    "really did end where it ended and the cut keeps those frames, so correcting the "
    "whole error would put a visible step at every join. Below about 0.1 the whole "
    "thing is a no-op (0.05 measured a 0.011 shift against a 0.34 gap). Large "
    "per-channel corrections are also clamped, so a shot that is genuinely darker "
    "because the light changed is not fought.\n\n"
    "Needs handoff_mode 'latent' -- the correction is applied to the latent that gets "
    "pinned, and the pixel path has no latent to correct."
)

HANDOFF_MODE_TOOLTIP = (
    "How the previous segment's ending is carried into the next one.\n\n"
    "'latent' (default) slices the tail out of the previous segment's own sampled "
    "latent and pins that. No VAE in the handoff at all, so the anchor is exact by "
    "construction rather than 30 dB of a round trip -- and it skips a 39-frame VAE "
    "encode per segment, so it is also faster.\n\n"
    "'pixel' decodes, writes the tail as an mp4, reads it back and re-encodes it "
    "with MiniMaxH3AddGuide. Slower and lossy, but it is the only path that can "
    "rescale, so use it if you change resolution partway through a session.\n\n"
    "Both tails are always written to disk, so a session can be resumed in either "
    "mode. Sessions rendered before latent tails existed have only the mp4 and fall "
    "back to 'pixel' automatically, with a line in the log."
)

SEAM_REDRAW_TOOLTIP = (
    "交接窗**远端**的钉合深度（对应 Director 的「重绘幅度」continuity_redraw）。\n\n"
    "★ 2026-12-11 这条曲线换了方向，本值的落点也跟着搬了家。现在窗内 mask 从本值"
    "（远离接缝的一端）沿余弦升到接缝处的 engine.REPLAY_EXIT_MASK（默认 0.80），"
    "自由区仍是 1.0。旧曲线是「回放头 1.0 + 末 4 token 降到本值」，两头都被实测否证：\n"
    "  · 采样器是 out = out*mask + latent_image*(1-mask)，mask=1.0 意味着锚点**一点都没"
    "混进去** —— 那 8 个 token 不是重演，是重新想象。旧曲线窗内 |Δ亮度| 均值 0.0190，"
    "同段钉合区只有 0.0025；换 release 后同一窗复测 0.0003 / 0.0006，窗内逐帧 NCC "
    "最低从 0.9759 抬到 0.9981（同种子 A/B，段一 lum 0.2489 vs 0.2493 作对照）。\n"
    "  · 把接缝钉到 0.10 换不来忠实度（0.775 那一档已经在 0.0025 里）；旧曲线在窗尾留"
    "0.10→1.00 的控制权跳变，新曲线只留 0.20。\n"
    "  ★ 但**别把窗后那记大 MAD 算成这条跳变的账**（我第一版就是这么归因错的）：跳到 "
    "0.20 之后那记仍在，只是从第 44 帧挪到第 48 帧（8.1x/NCC 0.66 → 8.4x/NCC 0.63）。"
    "同一轮的切点核对直接点名第 48 帧 = 剧本 S2@1.625s 迟到 +0.38s 的**切镜**，"
    "第 136 帧 = S4@5.200s 迟到 +0.47s —— 两记都是镜头切换，不是交接踉跄。要动的是"
    "剧本那句的写法与采样强度，不是这里的 mask；「落在窗内」与「同刻撞车」这两类剧本"
    "问题现在在规划阶段就报（engine.cut_plan_preflight），不必等渲完才知道。\n"
    "  · 成片真正那一刀（段一末帧 → 段二第 39 帧，整窗已裁掉）三轮都量过：MAD 只有"
    "段内中位的 0.77 / 0.84 / 0.93x，NCC ≥0.995 —— 就是普通一帧的运动量，"
    "接缝本身没有台阶，两种曲线都一样。\n"
    "  · 0.10（默认，与 Director 一致）→ 远端 90% 沿用上一段 latent，窗内最大步长 0.10\n"
    "  · 调大 → 整窗更自由，接缝更松，过渡更活但模型更容易另起一笔\n\n"
    "仅在 handoff_mode='latent' 时生效（走 apply_latent_continue 的 noise_mask）。\n\n"
    "改动会进缓存键，相关段会重渲。"
)

SEAM_RELEASE_TOOLTIP = (
    "交接窗**贴着接缝那一端**的放行幅度（接缝端释放量）。\n\n"
    "★ 2026-12-21 新增。这个值原来是 engine.REPLAY_EXIT_MASK 这个写死的常量，"
    "面板上动不了 —— 而观众看到的那一刀（段一末帧 → 段二第 39 帧，整窗已裁掉）"
    "恰恰由它决定：窗尾那几帧交给模型多少自由，就等于接缝有多松。\n\n"
    "  · 0.80（默认）= 现在这条链实测过的值。窗内 mask 从「重绘幅度」沿余弦升到 "
    "0.80，窗尾留 20% 的锚。\n"
    "  · 调低 → 窗尾更贴住上一段的真末帧，接缝更紧（但模型续写的余地也变小，"
    "接缝后那记运动突跳可能来得更急）。\n"
    "  · 调高 → 窗尾更早交给模型，接缝更松、动作更连贯（但模型更容易另起一笔）。\n\n"
    "★ 本机只测过 0.80 这一档 —— 其余取值**没有**本机实测支撑，请当成 A/B 旋钮用，"
    "拿同一颗种子渲两遍比接缝，别凭观感下结论。\n\n"
    "仅在 handoff_mode='latent' 时生效（走 apply_latent_continue 的 noise_mask）；"
    "pixel 模式没有这条窗。\n\n"
    "改动会进缓存键，相关段会重渲。"
)

SEAM_REMASK_TOOLTIP = (
    "逐 step 重绘掩码（借鉴 ComfyUI_MiniMaxH3_Director 的 _PrefixRemask）。\n\n"
    "关（默认）：整个采样过程用同一张 noise_mask —— 第 1 步和最后 1 步对回放区的"
    "重绘余量完全相同。\n\n"
    "开：每一步在静态曲线**之上**追加自由余量（按「下一步 σ / 当前步 σ」抬向 1.0）。"
    "采样前期噪声大，前缀允许重写（此时硬锁反而会与噪声打架）；后期比值趋 0，权重回到"
    "静态曲线本身 —— 曲线绝不随采样下探，接缝那一端的放行因而贯穿全程。\n"
    "（旧规则是「静态值 × 比值，再按 seam 兜底」，末段会把整窗压到 seam，等于在像素已定"
    "的那几步重新造出 0.10→1.00 的跳变。2026-12-11 改掉。engine.HANDOFF_PROFILE="
    "\"legacy\" 时仍是旧规则。）\n\n"
    "★ 默认关是刻意的：它改变的是成片本身，开着会让既有会话的所有段重渲一次，"
    "这不该由一次升级替你决定。新会话想追求更稳的接缝可以打开。\n\n"
    "仅在 handoff_mode='latent' 且本段确实有上一段锚点时生效（首段没有锚点）。\n\n"
    "形状判断失败会自动回退静态掩码并在日志里留一行，不会把画面画坏。\n\n"
    "ComfyUI v0.50+ 的 MiniMax H3 已通过 denoise_mask_conds 原生支持逐 token "
    "时间步与速度缩放，该类模型会自动跳过外层逐 step 掩码以避免回放窗频闪。"
)


def _anchor_from_disk(sess, index, handoff_mode):
    """The anchor segment ``index`` hands to ``index+1``, read back off disk.

    Latent first when asked for, but never fatally: a session from before latent
    tails existed has only the mp4, and falling back to it is strictly better than
    refusing to resume.
    """
    tail = sess.tail_path(index)
    if handoff_mode == "latent":
        anchor = video_io.load_latent_tail(tail)
        if anchor is not None:
            return anchor
        log("no latent tail for %s -- resuming this handoff through the VAE instead",
            os.path.basename(tail))
    images, audio = video_io.load_clip(tail, prefer_wav=True)
    return {"images": images, "audio": audio}


def _manifest_record(manifest, index):
    """manifest 里第 ``index`` 段的记录，找不到给空 dict。

    ★ 2026-12-05（第 7 轮）：以前两处直接 ``manifest["segments"][index]``。列表比 index
      短就 ``IndexError`` 崩在"复用这一段"的路上（前面渲好的段全白费），而记录**自带段号**
      时按位置取还可能读到隔壁段（见 ``session._record_at`` 那条）。manifest 是用户可编辑
      文件，两个都不能靠运气。
    """
    segments = (manifest or {}).get("segments")
    if not isinstance(segments, list):
        return {}
    return session_mod._record_at(segments, index) or {}


def _session_anchor(sess, index, settings):
    record = _manifest_record(sess.load(), index)
    if record.get("hard_cut") or not record.get("handoff"):
        return None
    tail = sess.tail_path(index)
    if os.path.exists(tail):
        return _anchor_from_disk(sess, index, settings["handoff_mode"])
    images, audio = video_io.load_clip(sess.segment_path(index), prefer_wav=True)
    keep = min(int(record["handoff"]), len(images))
    return {"images": images[-keep:], "audio": audio} if keep > 0 else None


def _handoff_anchor_frames(segment, frames=None):
    """一段的回放锚应该取多少帧（用于 tail 缺失时现场从 seg_NN.mp4 切）。

    ``frames`` 是**权威值**：调用方从 manifest 记录里取来的那个数 ——
    段首锚要用**上一段**记录的 handoff（那才是当初被钉进段首的长度），段尾锚
    要用**本段**记录的 handoff。不传时退回本段 segment 里的规划值。

    ★ 2026-12-01：以前两个调用点都只传 segment，于是段首锚用的是**本段**的
      tail_out。默认全局回放 1.625s 时两个数恰好相等，看不出问题；但 PACK
      允许逐镜写 replay_in / tail_out，一旦两者不同，段首切出来的回放长度
      就不是当初钉进去的那个长度 —— 接缝处多播或少播一截，而错的方向取决于
      哪个数更大。

    ★ segment 里**根本没有 handoff_seconds 这个键** ——
      _segment_from_widgets 生成的是已经算成帧数的 "handoff"
      （= guide_length_up(seconds_to_frames(handoff_seconds))），磁盘补齐的记录
      （Session.reconcile）也只有 "handoff"。以前代码直接
      ``segment.get("handoff_seconds")`` 恒为 None，一进 tail 缺失的兜底分支
      就 TypeError: float() argument must be ... not 'NoneType'。
      也就是说：**只要 tail 文件缺失，单段修复必崩**。

    取值顺序：调用方给的权威帧数 → 现成的帧数 → handoff_seconds → 默认网格值
    1.625s（39 帧）。用 ``if not frames`` 而不是 ``is None``：补回的记录在 tail
    缺失时会写 handoff=0，0 帧锚等于没锚，必须一并走默认值。

    ★ 兜底算帧也用 **guide_length_up**：这里切出来的锚要喂给下一段的回放，
      而下一段的回放帧数是 _shot_plan 按**向上**对齐算的（1.6s → 39 帧）。
      用 guide_length（向下，1.6s → 22 帧）会少 17 帧，接缝直接错位。
    """
    try:
        if frames and int(frames) > 0:
            return int(frames)
    except (TypeError, ValueError):
        pass
    frames = segment.get("handoff")
    if not frames:
        secs = segment.get("handoff_seconds")
        frames = guide_length_up(seconds_to_frames(secs) if secs
                                 else seconds_to_frames(1.625))
    return int(frames)

H3Settings = io.Custom("H3_SETTINGS")
H3Chain = io.Custom("H3_CHAIN")


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------
class H3ChainSettingsNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3ChainSettings",
            display_name="H3 链路设置（模型/采样器/画布/种子）",
            category=CATEGORY,
            description="Everything the chain and the repair node both need: models, "
                        "sampler, canvas and seed. Wire one of these into either.\n\n"
                        "session_name is read by H3 渲染单段 (for the first segment "
                        "of a chain; later ones inherit it via chain_state) but NOT by H3 "
                        "Repair Segment, which keeps its own session_name -- a repair "
                        "targets a session by name explicitly and does not have to match "
                        "whatever this settings bundle's chain is currently rendering.",
            inputs=[
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Vae.Input("vae", tooltip="The H3 *video* VAE."),
                io.Vae.Input("audio_vae", tooltip="The H3 *audio* VAE."),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                # 960x544 = 16:9 @ 0.5 MP，正好是 ResolutionSelector 的预设值。
                # 不要手填非标尺寸：H3 的 VAE 先 /16 再 2x2 patchify，两条边都得是
                # 32 的倍数，且 latent 边长必须是偶数（496px -> 31 会让 patchify 崩）。
                io.Int.Input("width", default=960, min=32, max=16384, step=32,
                             tooltip="Canvas width. Prefer a ResolutionSelector preset "
                                     "(16:9 / 0.5 MP -> 960x544) over a hand-typed size."),
                io.Int.Input("height", default=544, min=32, max=16384, step=32,
                             tooltip="Canvas height. 960x544 is 16:9 at 0.5 MP."),
                # Deliberately not called "seed": the frontend bolts a
                # control_after_generate widget onto any widget with that name, and its
                # default is "randomize" -- which would silently re-roll the seed after
                # every run and re-render the entire chain from scratch each time.
                io.Int.Input("chain_seed", default=0, min=0, max=0xffffffffffffffff,
                             tooltip="Each segment derives its own seed from this one, so "
                                     "changing it re-renders the whole chain."),
                io.String.Input(
                    "session_name", display_name="会话名（版本）", default="",
                    multiline=False,
                    tooltip="落盘文件夹名（一级）：output/h3_continuous/<剧本名称>_vN/，成片同名。填 v5 即 <剧本名称>_v5，留空自动取下一号。\n\n"
                            "Live here, not on each H3RenderSegment, because a chain only "
                            "ever has one session no matter how many segment nodes are wired "
                            "into it -- the first segment (the one with chain_state "
                            "unconnected) reads it from here; every segment after that "
                            "inherits the session object it already resolved, off the "
                            "chain_state wire.\n\n"
                            "留空 = 自动 r1/r2…（接了「剧本名称」时），或 h3_pack（两个都空）。\n\n"
                            "★ 接「H3 导演」时这一项**不生效**：导演的会话名一律取自"
                            "分镜 JSON 的 session_name（H3 分镜提示词 PACK 会把它写成 PACK "
                            "头部的 Project）。要换会话目录，改 PACK 头部的 Project，"
                            "别改这里 —— 两边不一致时日志与运行报告里会明确告警。"),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                               tooltip="核心侧的参考图缩放档位（仅影响直接传给核心的那一次缩放，只降不升）。\n\n"
                                       "'match' 按生成画布像素面积缩放；'max' 使用 2048 短边。\n\n"
                                       "★ 单一真源说明：接「H3 导演」时，若在导演节点选了数字预设（512/768/1024/1536），"
                                       "导演节点会自动将核心侧放行至 'max'，避免预设被二次压缩抵消；"
                                       "若导演节点选的是 'match' 或 'max'，请保持两处一致。"),
                io.Combo.Input("handoff_mode", options=["latent", "pixel"], default="latent",
                               advanced=True, tooltip=HANDOFF_MODE_TOOLTIP),
                io.Float.Input("drift_arrest", default=0.0, min=0.0, max=1.0, step=0.05,
                               round=False, advanced=True, tooltip=DRIFT_ARREST_TOOLTIP),
                # 借鉴 ComfyUI_MiniMaxH3_Director 的 continuity_redraw（「重绘幅度」）。
                # 只影响段间回放区的 mask 下限，与任务模式无关，ref2va 线上通用。
                # 必须挂在列表**末尾**：本节点全 required 段，widget 顺序即 schema
                # 顺序，插在中间会让已存工作流的 widgets_values 整体错位。
                io.Float.Input("seam_redraw", default=0.10, min=0.0, max=0.95,
                               step=0.05, round=False, advanced=True,
                               tooltip=SEAM_REDRAW_TOOLTIP),
                # 逐 step 重绘掩码。同样挂**末尾**（本节点全 required 段）。
                io.Boolean.Input("seam_remask", default=False, advanced=True,
                                 tooltip=SEAM_REMASK_TOOLTIP),
                # 剧本名 = 落盘第一层文件夹。**必须挂在列表最末尾**：widget 顺序就是
                # 已存工作流 widgets_values 的对齐顺序，插在中间会让既有控件整体错位
                # 一格（advanced 也一样）。
                io.String.Input(
                    "script_name", display_name="剧本名称（目录/成片名前缀）", default="",
                    multiline=False, advanced=True,
                    tooltip="目录与成片名的前缀：output/h3_continuous/<剧本名称>_vN/。\n\n"
                            "接「H3 导演」时通常**不用填**：剧本名自动取 PACK 头部的 "
                            "Project（源视频模式下自动取视频文件名），中文片名直接就是文件夹名。\n"
                            "这里留空且上游也没给名字时，产出落在 "
                            "output/h3_continuous/<会话名>/（升级前的单层布局）。\n\n"
                            "★ 会话名留空时，全新渲染（复用关掉）会自动开下一号 "
                            "_v2/_v3…，上一版产出一个字节都不动 —— 这就是「同一部剧本的多条 "
                            "take 分开放」的入口。"),
                # TeaCache 时间步缓存（融合 Icyoung/ComfyUI-MiniMaxH3-TeaCache，MIT）：
                # 输入 rel-L1 累积量低于阈值时复用上一步输出，跳过真实的 DiT forward。
                # 上游实测 H3 20 步采样 306s → 102s（3.0×），只走官方
                # set_model_unet_function_wrapper，不改 comfy/ 源码。
                # ★ 必须挂在列表**最末尾**（script_name 之后）：本节点全 required 段，
                #   widget 顺序即 schema 顺序，插在中间会让已存工作流的
                #   widgets_values 整体错位。
                # 0 = 关（默认）：不 clone model、不挂 wrapper，行为与加这个控件之前
                # 逐比特一致；开了之后进 segment_key，改阈值会正确触发重渲。
                io.Float.Input("teacache_thresh", default=0.0, min=0.0,
                               max=0.5, step=0.01, round=False, advanced=True,
                               tooltip="TeaCache 时间步缓存的 rel-L1 阈值。0 = 关。\n\n"
                                       "相邻时间步的 DiT 输出高度相似，累积输入差低于"
                                       "这个值时直接复用上一步输出、跳过真实 forward，"
                                       "上游实测 20 步采样约 3 倍加速。\n\n"
                                       "★ 它不是纯粹的免费加速：**跳掉的步数就是没跑的"
                                       "去噪**。本机实测 10 步 @0.15 只真跑 5 步、"
                                       "20 步 @0.10 真跑 9 步、13 步 @0.10 真跑 4 步 —— "
                                       "步数控件显示的是调度表长度，不是去噪预算。成片"
                                       "发闷、像蒙一层玻璃就是这个（色彩没掉，掉的是亮度"
                                       "上端与细节）。**交付段用 0 或 ≤0.04**；0.1–0.2 "
                                       "只适合能接受一半画面靠复用撑起来的粗筛与预览。\n"
                                       "每段开工前的 ⚠ 给「最多跳掉几步」，段末日志给"
                                       "「实际真跑几步」，别照抄步数控件。\n"
                                       "步数守卫：≥12 步用上游默认（前 2 步/后 2 步"
                                       "不跳）；6–11 步收紧为前 1 步/后 1 步；少于 6 步"
                                       "（如 turbo 4 步链）自动不启用。\n"
                                       "★ 它改变成片本身：开关与阈值都进 segment_key，"
                                       "切换会让相关段重渲。"),
                # 接缝端释放量：交接窗贴着接缝那一端的放行幅度。
                # ★ 必须挂在列表**最末尾**（teacache_thresh 之后）：本节点全 required 段，
                #   widget 顺序即 schema 顺序，插在中间会让已存工作流的 widgets_values
                #   整体错位。
                io.Float.Input(
                    "seam_release", display_name="接缝端释放", default=0.80,
                    min=0.0, max=0.95, step=0.05, round=False, advanced=True,
                    tooltip=SEAM_RELEASE_TOOLTIP),
                # 吸收 H3SigmaRefine 高频低噪补步（严格追加在末尾且 optional，旧图零错位）。
                io.Int.Input(
                    "sigma_extra_steps", display_name="低噪补步数（0=关）",
                    default=0, min=0, max=15, step=1, optional=True,
                    advanced=True,
                    tooltip="内置低噪补步（替代独立 H3SigmaRefine 节点）："
                            "0 = 原 sigma 表逐字节直通；>0 时仅在低噪区加密采样步，"
                            "高噪区一步不动。典型配方：simple 8 步 + 补 1 步 cosine / 0.7。"),
                io.Float.Input(
                    "sigma_refine_start", display_name="补步起始 sigma",
                    default=0.7, min=0.05, max=1.0, step=0.05, round=False,
                    optional=True, advanced=True,
                    tooltip="仅当「低噪补步数」> 0 时生效：sigma ≤ 该阈值的尾部区间被加密。"),
                io.Combo.Input(
                    "sigma_refine_spacing", display_name="补步分布",
                    options=["cosine", "linear"], default="cosine",
                    optional=True, advanced=True,
                    tooltip="仅当「低噪补步数」> 0 时生效：cosine 尾段更密，linear 均匀分布。"),
            ],
            outputs=[H3Settings.Output(display_name="settings")],
        )

    @classmethod
    def validate_inputs(cls, **kwargs):
        """在排队前拦下会烧掉一整条链的画布错误。

        以前非法宽高一路走到采样中途才在 ``patchify_video`` 里崩，报错点离
        根因十万八千里。这里只做**确定错**的判断（不是建议）：32 倍数与
        画幅范围都是 H3 的硬约束，误报不了。

        ★ 2026-12-05：接了线的输入在校验阶段是 ``None``（``execution.get_input_data``
          对 link 只给 ``(None,)``，再被 ``_async_map_node_over_list`` 映射成 None）。
          所以"取不到"是**常态**而不是错误：两条都接线时这里本来就什么都验不了
          （照旧放行，排队时上游节点会先跑完）；而**只接一条**时旧写法会
          ``int(None)`` 抛 TypeError → 返回「输出宽高必须是数字。」，把一个完全合法
          的画布拦在排队之前。现在按轴分别验，缺的那一轴不算错。
        """
        raw_w, raw_h = kwargs.get("width"), kwargs.get("height")
        axes = [(name, value) for name, value in (("宽", raw_w), ("高", raw_h))
                if value is not None]
        if not axes:
            return True          # 占位调用 / 两条都接线：验不了就不拦
        nums = {}
        for name, value in axes:
            try:
                nums[name] = int(value)
            except (TypeError, ValueError):
                return "输出%s必须是数字。" % name
        for name, value in nums.items():
            if value <= 0:
                return "输出%s必须为正数（当前 %d）。" % (name, value)
            if value % 32:
                return ("输出%s必须是 32 的倍数（当前 %d）—— H3 的 VAE 先 ÷16 再 "
                        "2×2 patchify，非 32 倍数会在采样中途崩。" % (name, value))
        if len(nums) == 2:
            ratio = nums["宽"] / float(nums["高"])
            if ratio < MIN_ASPECT_RATIO or ratio > MAX_ASPECT_RATIO:
                return ("画幅 %d×%d = %.3f:1 超出 H3 训练范围 1:4 – 4:1。"
                        % (nums["宽"], nums["高"], ratio))
        return True

    @classmethod
    def execute(cls, model, clip, vae, audio_vae, sampler, sigmas, width, height,
                chain_seed, session_name, ref_image_size, handoff_mode="latent",
                drift_arrest=0.0, seam_redraw=0.10, seam_remask=False,
                script_name="", teacache_thresh=0.0,
                seam_release=0.80, sigma_extra_steps=0,
                sigma_refine_start=0.7, sigma_refine_spacing="cosine") -> io.NodeOutput:
        extra_steps = int(sigma_extra_steps or 0)
        if extra_steps > 0 and sigmas is not None:
            from . import sigma_refine as _sigma_refine
            sigmas = _sigma_refine.refine_sigmas(
                sigmas,
                extra_steps=extra_steps,
                start_at_sigma=float(0.7 if sigma_refine_start is None else sigma_refine_start),
                spacing=str(sigma_refine_spacing or "cosine"),
            )
        return io.NodeOutput({
            "model": model, "clip": clip, "vae": vae, "audio_vae": audio_vae,
            "sampler": sampler, "sigmas": sigmas,
            "width": width, "height": height, "seed": chain_seed,
            "session_name": session_name, "ref_image_size": ref_image_size,
            "script_name": script_name,
            "handoff_mode": handoff_mode, "drift_arrest": float(drift_arrest),
            "seam_redraw": float(seam_redraw),
            "seam_remask": bool(seam_remask),
            "teacache_thresh": float(teacache_thresh or 0.0),
            "seam_release": float(seam_release),
        })


# ---------------------------------------------------------------------------
# render one segment
# ---------------------------------------------------------------------------
PROMPT_TOOLTIP = (
    "H3 prompt for this segment. Reference tags are numbered per type in socket "
    "order: image_0 is <Picture 1>, video_0 is <Video 1>, audio_0 is <Audio 1>.\n\n"
    "The clip carried in from the previous segment gets NO tag -- it never reaches "
    "the tokenizer -- so describe it in prose (\"the segment opens on an exact "
    "replay of the preceding shot and carries straight on from it\") and never "
    "label it. A <Video 1> written for it would be an unresolved reference.\n\n"
    "Nothing new can be scheduled inside the replayed opening: with a 1.63s "
    "handoff, an entrance written for \"the one-second mark\" lands in frames that "
    "are already pinned."
)

HANDOFF_TOOLTIP = (
    "How much of THIS segment's ending is replayed as the opening of the NEXT one.\n\n"
    "Snapped down to a valid guide length: 5, 22, 39 or 56 frames (0.21s, 0.92s, "
    "1.63s, 2.33s). 39 is the sweet spot -- guide fidelity peaks exactly at frames "
    "0, 17 and 34 and sags between, which is the latent grouping showing through.\n\n"
    "KEEP IT NEAR A FIFTH OF THE SEGMENT. 1.63s is 20% of an 8s segment and joins "
    "cleanly; the same 1.63s is 31% of a 5s segment, and there the seams measurably "
    "degrade -- too little free runway is left after the pinned region. Shorten the "
    "handoff for short segments, or lengthen the segments.\n\n"
    "A longer handoff also costs you that much new footage: at 8s segments with a "
    "1.63s handoff, each segment after the first contributes 6.37s to the finished "
    "cut. Upstream's context-window work (ComfyUI PR #17993, kijai) measured carry "
    "length as near-irrelevant when a joint pass finishes the window -- \"the carry "
    "length only matters without joint steps\" -- so 22 frames is a legitimate A/B "
    "for cost. Ours is a full re-solve of the window, not a joint step, so the "
    "39-frame guide-fidelity curve above is what governs here.\n\n"
    "DO NOT shrink it to chase the wind-down. The window is the segment's LAST N "
    "frames, and a clip's last frames are where H3 stops moving: measured 2026-12-11 "
    "on a live chain, seg_01's outgoing 39 frames ran at 0.33x of its own body motion "
    "while seg_02's ran at 1.84x. Cutting the window to 5 frames pins only the most "
    "settled frames of all. If a join feels dead, the fix is upstream of this number "
    "-- end the shot on movement -- and the per-segment 交接尾巴运动量 line in the log "
    "is what tells you which shots wind down.\n\n"
    "On the LAST segment of a take, set this to 0 -- there is no next segment to hand "
    "off to, and a nonzero value here just writes a tail clip nothing will ever read."
)


SEGMENT_MODEL_TOOLTIP = (
    "A MODEL for THIS SHOT ONLY, overriding the one on H3 链路设置. Leave it "
    "unconnected and the segment renders on the settings model, which is what every "
    "segment did before this input existed.\n\n"
    "This is where a per-shot LoRA goes: wire H3ChainSettings' own model source "
    "through a LoraLoaderModelOnly (or any LoRA stacker) and into here, and only "
    "this segment sees it. Different LoRAs on different segments is the point -- a "
    "character LoRA that carries the whole take, a motion or style LoRA that comes "
    "in for one shot and leaves again.\n\n"
    "Keep the turbo LoRA (and anything else the chain relies on) in the stack you "
    "wire in: this input REPLACES the settings model rather than adding to it, so a "
    "segment fed a bare checkpoint would sample at 4 steps' worth of sigmas without "
    "the LoRA those sigmas were chosen for.\n\n"
    "MODEL only, by design. H3 LoRAs are diffusion-side, and routing one through "
    "the Qwen3-VL text encoder as well is not something they are trained for.\n\n"
    "Changing the LoRA or its strength re-renders this segment, and every segment "
    "after it, even with resume on -- the cache key sees the patch list."
)


def _segment_schema():
    """The shot fields shared by H3RenderSegment and H3RepairSegment."""
    return [
        io.String.Input("prompt", multiline=True, dynamic_prompts=False,
                        tooltip=PROMPT_TOOLTIP),
        io.Float.Input(
            "seconds", default=8.0, min=0.25, max=15.0, step=0.25, round=False,
            tooltip="Length of this segment, snapped up to H3's 17k+5 frame grid at "
                    "24 fps (8s -> 192 frames). The trained range is about 5-15s."),
        io.Float.Input("handoff_seconds", default=1.625, min=0.0, max=4.0, step=0.125,
                       round=False, advanced=True, tooltip=HANDOFF_TOOLTIP),
        io.Int.Input(
            "seed_override", default=0, min=0, max=0xffffffffffffffff, advanced=True,
            tooltip="0 = derive this segment's seed from the chain seed. Set anything "
                    "else to re-roll just this segment. (Not named 'seed' on purpose "
                    "-- that name gets an automatic randomise control, which would "
                    "re-render this segment on every run.)"),
        io.Model.Input("model", optional=True, tooltip=SEGMENT_MODEL_TOOLTIP),
        io.Autogrow.Input(
            "images", optional=True,
            tooltip="Reference images -> <Picture 1..9>.",
            template=io.Autogrow.TemplatePrefix(
                input=io.Image.Input("image", optional=True,
                                     tooltip="Reference image for this segment."),
                prefix="image_", min=1, max=9)),
        io.Autogrow.Input(
            "videos", optional=True,
            tooltip="Reference videos (frames at 24 fps, 2-15s) -> <Video 1..3>.",
            template=io.Autogrow.TemplatePrefix(
                input=io.Image.Input("video", optional=True,
                                     tooltip="Reference video frames."),
                prefix="video_", min=0, max=3)),
        io.Autogrow.Input(
            "video_audios", optional=True,
            tooltip="Soundtrack of the same-numbered reference video. Each one is "
                    "presented as its own <Audio j>, right before its <Video k>.",
            template=io.Autogrow.TemplatePrefix(
                input=io.Audio.Input("video_audio", optional=True,
                                     tooltip="Soundtrack of the same-numbered video."),
                prefix="video_audio_", min=0, max=3)),
        io.Autogrow.Input(
            "audios", optional=True,
            tooltip="Standalone reference audio -> <Audio 1..3>.",
            template=io.Autogrow.TemplatePrefix(
                input=io.Audio.Input("audio", optional=True,
                                     tooltip="Standalone reference audio."),
                prefix="audio_", min=0, max=3)),
    ]


def _reference_slots(values, what, tag):
    """Autogrow 参考输入 → 按槽号升序的 ``[(槽号, 值), …]`，**空洞要出声**。

    ★ 核心 ref2va 的 ``<Picture N>`` / ``<Video k>`` / ``<Audio j>`` 编号来自
      **接进来的顺序**，不是面板上的口号（``comfy_extras/nodes_minimax_h3.py:313``
      ``for img in (ref_images or {}).values()``）。所以中间空一只口，后面每一张
      都整体前移一号：接 image_0 与 image_2、提示词写 ``<Picture 3>``，实际拿到的
      是 image_2 之外那张的脸 —— 静默换脸。「H3 分镜导演」为此在
      :func:`ref_images.resolve_shot_refs` 里做过对齐，单段渲染/修复节点这两组口
      以前只是 ``ordered_autogrow`` 压实，一句话都没说。这里把它说出来
      （编号错位无法凭空补图，压实是唯一的表示方式，所以只告警不改数据）。
    """
    pairs = ordered_autogrow(values)
    if not pairs:
        return pairs
    slots = [slot for slot, _ in pairs]
    holes = [n for n in range(slots[0], slots[-1] + 1) if n not in slots]
    if slots[0] != 0 or holes:
        missing = sorted(set([0] * (slots[0] != 0) + holes))
        log("⚠ %s：槽位 %s 空着 —— H3 的 %s 编号按**接进来的顺序**数，不是面板口号。"
            "空洞之后的每一张都会整体前移，提示词里的 %s 会对不上人/素材。"
            "从第 1 口起连续接满即可。", what,
            "/".join(str(n + 1) for n in missing), tag, tag)
    return pairs


def _segment_from_widgets(prompt, seconds, handoff_seconds, seed_override,
                          images=None, videos=None, video_audios=None, audios=None):
    # ★ 与 ``director._shot_plan`` 同口径：段长走双时钟网格（39+51n）。
    #   下面 ``handoff_seconds`` 与本函数是**互斥输入** —— 这里给出的是段长，
    #   ``handoff`` 才是锚点窗口（17k+5）。段长不落 3 的倍数时模型音频只能
    #   四舍五入，接缝音画每段差 8.3 ms 并逐段累积。
    length, handoff = segment_frames(seconds, handoff_seconds)
    # ★ 音频时钟：17k+5 只管视频网格，音频潜在是 40 Hz。这一段要交出回放帧
    #   （即它处在接缝上）而长度又不是 3 的倍数时，音频与画面就差几毫秒，
    #   每道接缝都差这么多、逐段累积到能听出来。只提示，不改长度。
    if handoff and not on_both_clocks(length):
        _nearest = nearest_chain_length(length)
        log("⚠ %d 帧满足 17k+5，但不是 3 的倍数 —— 音频 40 Hz 只能落 %d 步，"
            "与画面差 %.1f ms，每道接缝都差这么多并逐段累积。最近的合法长度是 "
            "%d 帧（%.2fs）。",
            length, audio_latent_frames(length),
            abs(audio_clock_error_ms(length)), _nearest, _nearest / float(FPS))
    return {
        "prompt": prompt, "seconds": seconds, "length": length, "handoff": handoff,
        "seed": int(seed_override),
        "images": [t for _, t in _reference_slots(images, "参考图", "<Picture>")],
        "videos": _reference_slots(videos, "参考视频", "<Video>"),
        "video_audios": _reference_slots(video_audios, "参考视频原声", "<Audio>"),
        "audios": [a for _, a in _reference_slots(audios, "独立参考音频", "<Audio>")],
    }


def _with_model(settings, model):
    """The settings bundle this shot renders on, with its own model swapped in.

    A copy, never a mutation: one H3ChainSettings node feeds every segment in the
    chain, so writing into it would leak this shot's LoRA into all the others -- and
    into their cache keys, re-rendering the lot.
    """
    if model is None:
        return settings
    return dict(settings, model=model)


def _with_wardrobe_fixes(prompt):
    """渲染前的服装兜底：先**转换冲突词**，再**补锚定**。两件事都内建。

    具体逻辑已抽到 ``wardrobe.process_prompt``，这里只做日志包装，保持两端
    （H3RenderSegmentNode / H3RepairSegmentNode）的调用方式不变。

    ★ 为什么必须内建：以前靠离线脚本补，换一次剧本就漏一次（2026-09-19
      段 1 就是漏了才渲出自造服装）。内建后**任何**输入路径
      （PACK / 分镜 JSON / 手填提示词）都自动生效。
    """
    if not prompt or not isinstance(prompt, str):
        return prompt

    try:
        new, notes = wardrobe_mod.process_prompt(prompt)
    except Exception as exc:                                  # pragma: no cover
        log("wardrobe: 兜底跳过（%s）", exc)
        return prompt

    for note in notes:
        log("wardrobe: %s", note)
    return new


CHAIN_STATE_TOOLTIP = (
    "Wire in the PREVIOUS H3RenderSegment's chain_state to continue its take. Leave "
    "unconnected on the first segment of a session, or to start a new one.\n\n"
    "Also accepts H3Director's chain output -- wiring that in here appends new "
    "segments onto a session that was already finished, without re-rendering it."
)


def _resolve_seed(settings, segment, index):
    if segment["seed"]:
        return int(segment["seed"])
    # 9973 is prime, so neighbouring segments never collide on a nearby chain seed.
    return (int(settings["seed"]) + (index + 1) * 9973) % (1 << 63)


def _summarize(chain):
    records = chain["segments"]
    # core.join_plan 是唯一口径：硬切接缝不裁帧，手写 sum(handoff[:-1]) 会算短。
    total = join_plan.film_frame_count(records)
    lines = ["%d segments -> %.2fs (%d frames) once the replayed handoffs come off"
             % (len(records), total / float(FPS), total)]
    for r in records:
        notes = "  (repaired)" if r.get("repaired") else ""
        if r.get("drift_correction"):
            notes += "  drift -%.3f" % r["drift_correction"]
        lines.append("  %2d  %5.2fs  handoff %4.2fs  seed %d%s"
                     % (r["index"] + 1, r["seconds"], r["handoff"] / float(FPS), r["seed"],
                        notes))
    lines.append("  in %s" % chain["dir"])
    return "\n".join(lines)


def _output_canvas_size(settings, images=None):
    """Actual output (width, height) written to disk (accounts for SelfLift / 3D latent upscale)."""
    if images is not None and hasattr(images, "shape") and len(images.shape) >= 3:
        h, w = int(images.shape[1]), int(images.shape[2])
        if w > 0 and h > 0:
            return w, h
    refine = (settings or {}).get("refine")
    if isinstance(refine, dict) and refine.get("latent_upscale_model") is not None:
        uw = int(refine.get("upscale_width") or 0)
        uh = int(refine.get("upscale_height") or 0)
        if uw > 0 and uh > 0:
            return uw, uh
    return int(settings["width"]), int(settings["height"])


class H3RenderSegmentNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3RenderSegment",
            display_name="H3 渲染单段（链上的一段）",
            category=CATEGORY,
            description="One shot in a continuous take: a prompt, its references, how long "
                        "it runs -- and it renders right here. Chain shots by wiring this "
                        "node's chain_state output into the next H3RenderSegment's "
                        "chain_state input; each one after the first opens on an exact "
                        "replay of the one before it, anchored with MiniMaxH3AddGuide, so "
                        "the cut is invisible.\n\n"
                        "This node's video output is real the moment THIS segment finishes "
                        "-- you do not wait for the rest of the chain to preview, save or "
                        "post-process it. The segment is also written to "
                        "output/h3_continuous/<剧本名>/<会话名>/ and reused on the next "
                        "queue, so a crash, an interrupt or an edited prompt only costs "
                        "the segments that actually changed.",
            inputs=[
                H3Settings.Input("settings"),
                H3Chain.Input("chain_state", optional=True, tooltip=CHAIN_STATE_TOOLTIP),
                io.Boolean.Input("resume", default=True,
                                 tooltip="Reuse this segment if it is already rendered in the "
                                         "session with unchanged settings. A segment's "
                                         "fingerprint includes the one before it, so editing "
                                         "an earlier segment's prompt still invalidates this "
                                         "one even with resume on."),
                *_segment_schema(),
                io.Int.Input("unload_every", default=2, min=0, max=99, step=1,
                             advanced=True,
                             tooltip="每渲染满 N 段卸载一次模型（卸载会强制从磁盘重载 "
                                     "UNet 与文本编码器，加载时间在 8G 卡上占大头）。\n"
                                     "0 = 从不卸载；1 = 每段都卸（旧行为）；2 = 每两段卸一次（默认）。\n"
                                     "计数器挂在 chain_state 上，所以一串 Render Segment 节点与 "
                                     "Director 内部循环走的是同一套语义；命中磁盘缓存的段不计数。\n"
                                     "链尾无条件卸一次，给后面的拼接/编码让出显存。"),
            ],
            outputs=[io.Video.Output(display_name="video"),
                     H3Chain.Output(display_name="chain_state"),
                     io.String.Output(display_name="summary")],
        )

    @classmethod
    def execute(cls, settings, resume, prompt, seconds, handoff_seconds,
                seed_override, unload_every, chain_state=None, model=None,
                images=None, videos=None, video_audios=None,
                audios=None) -> io.NodeOutput:
        # Before segment_key: model_digest reads settings["model"], so swapping it
        # here is what makes changing a shot's LoRA invalidate that shot's cache.
        settings = _with_model(settings, model)
        # 服装锚定兜底：必须在算 segment_key **之前**改 prompt，
        # 否则锚定进不了缓存键，改了文案也不会重渲（实测会一直吃旧缓存）。
        prompt = _with_wardrobe_fixes(prompt)
        segment = _segment_from_widgets(prompt, seconds, handoff_seconds, seed_override,
                                        images, videos, video_audios, audios)
        return cls.execute_prepared(settings, resume, segment, unload_every, chain_state)

    @classmethod
    def execute_prepared(cls, settings, resume, segment, unload_every, chain_state=None):
        handoff = segment["handoff"]
        hard_cut = bool(settings.get("hard_cut"))
        if hard_cut:
            # 规划层已把 replay/tail 归零；这里再切断 chain_state 带来的锚点，
            # 并强制不落尾，避免调用方漏传时仍继承上一段。
            handoff = 0
            segment["handoff"] = 0

        if chain_state is None:
            sess = session_mod.Session.from_settings(settings)
            index, previous_key, anchor, records = 0, None, None, []
            reference = None
        else:
            sess = chain_state["sess_obj"]
            index = chain_state["index"] + 1
            previous_key = chain_state["key"]
            anchor = chain_state["anchor"]
            records = list(chain_state["segments"])
            # Segment 1's signature, carried down the whole chain. It is the only
            # absolute reference a chain has: the one shot rendered from the prompt
            # and the reference image alone, with no inherited anchor to be wrong about.
            reference = chain_state.get("reference")
            if hard_cut:
                anchor = None
                previous_key = None

        segment["resolved_seed"] = _resolve_seed(settings, segment, index)
        key = _segment_cache_key(settings, segment, handoff, previous_key, hard_cut)
        render_id = _render_identity(settings.get("vae"))
        manifest = sess.load() if resume else None
        # 断点续渲：manifest 可能比磁盘落后（少记了已经渲好的段），先按磁盘补齐，
        # 那些段才会被判定为命中而不是重渲。resume 关闭时完全不碰。
        if resume:
            manifest = sess.reconcile(manifest)
            # ★ 防字幕质检换过的种子要**从 manifest 领回来**：segment_key 含种子，
            #   不领回的话本次解析出的永远是原始种子，key 对不上，已通过质检的段
            #   每次队列都被判为失效、白白重烧（2026-09-30）。
            _rec = _manifest_record(manifest, index)
            if _rec:
                if (_rec.get("seed_qc") or _rec.get("nan_reseed")) and _rec.get("seed"):
                    segment["resolved_seed"] = int(_rec["seed"])
                    key = _segment_cache_key(
                        settings, segment, handoff, previous_key, hard_cut)
                elif session_mod.RESUME_ADOPT_SEED:
                    # ★ 换过种子不等于换了内容（2026-12-05 实测：5 段续渲全 miss，
                    #   约 30 分钟 GPU 在重烧盘上已有的段）。判据不在这儿重算键的
                    #   任何成分，直接问最终命中用的同一个谓词 ``sess.cached`` ——
                    #   它点头才领回记录种子，所以除种子以外的东西只要有一项变了，
                    #   这段照旧重渲，不可能把别的剧本的旧片悄悄拼进来。
                    try:
                        _rec_seed = int(_rec.get("seed") or 0)
                    except (TypeError, ValueError):
                        _rec_seed = 0
                    if _rec_seed and _rec_seed != int(segment["resolved_seed"] or 0):
                        _kept = segment["resolved_seed"]
                        segment["resolved_seed"] = _rec_seed
                        _adopted = _segment_cache_key(
                            settings, segment, handoff, previous_key, hard_cut)
                        if sess.cached(manifest, index, _adopted,
                                       needs_tail=bool(handoff), render_id=render_id,
                                       expected_length=segment.get("length")):
                            key = _adopted
                            log("segment %d: 断点续渲沿用已渲段的记录种子 %s"
                                "（本次解析出的是 %s）—— 除种子外缓存键一致，本段复用、不重烧。"
                                "要按新种子重拍请改用全部渲染。", index + 1,
                                _rec_seed, _kept)
                        else:
                            segment["resolved_seed"] = _kept

        # 防字幕质检的两个状态量：缓存命中分支不进质检循环，但下面的 record
        # 组装两个分支共用 —— 必须在分支之前初始化（否则复用段一进来就
        # UnboundLocalError，2026-09-30 实证）。
        #
        # ★ qc_retries 与 _exhausted 必须在**同一处**初始化。分开写在 else 分支里
        #   会漏：record 组装读的是这两个名字，任何一个只在渲染分支赋值，命中
        #   磁盘缓存的段就会 UnboundLocalError —— 而 resume 命中恰恰是断点续渲
        #   最常见的路径，等于「续渲必崩」。
        qc_retries = 0
        _exhausted = False
        _nan_reseeded = False
        # ★ 2026-12-04：防字幕兜底**能不能真跑**要单独记一笔。OCR 库缺失时
        #   ``scan()`` 返回空命中，调用方分不清「扫过且干净」和「压根没扫」——
        #   2026-12-04 实测 09:20 落盘的 seg_02 第 60 帧烧进了「汝与曹贼何异」
        #   （剧本硬规则：NO text of any kind），日志里只有一行「跳过扫描」，
        #   成片照常交付。现在：不可用时 manifest 记 ``subtitle_qc=skipped``
        #   （**不是**干净），并且下次 OCR 装好后这种段不会被静默复用。
        #   ``max_attempts()==0`` 是用户显式关掉质检，不算失效、不出声。
        _qc_enabled = subtitle_qc.max_attempts() > 0
        _qc_ready = _qc_enabled and subtitle_qc.available()
        _qc_skipped = _qc_enabled and not _qc_ready
        #: 这段**验过且干净**时写进 manifest 的判决（见下面缓存补扫与质检循环）。
        #: 没有判决的记录，和「OCR 缺失没扫过」在旧数据里长得一模一样 —— 正是
        #: 2026-12-04 那批坏片被静默复用的原因，所以三态必须都落成字段。
        _qc_stamp = None
        # ★ 2026-12-24 台词复现型烧字（见下面 dialogue_copy 那一段）的两个标记。
        #   与 ``_qc_stamp`` 同一条纪律：**必须**落在无条件块里 —— ``_sub_stop`` 一旦
        #   只在渲染分支赋值，命中缓存的段在 record 组装处就 UnboundLocalError
        #   （test_director_flow_v21 的续渲用例当场就撞上了）。
        #   两个名字分开：``_sub_copy`` = 认出了这一类（旋钮关着也认），
        #   ``_sub_stop`` = 真的按 MARQUEE_SUBTITLE_QC_COPY 止损交付了。
        #   判决只能反映盘上那段片子的事实，拿前者当凭据等于把"报了警但继续重烧"
        #   也标成"不烧了"。
        _sub_copy = False
        _sub_stop = False
        _sub_stop_detail = None
        #: 复用段从旧记录带下去的 ``subtitle_qc_copy`` 明细（见下面的复用判决沿用段）。
        _qc_copy_detail = None
        # ★ 用**字典容器**而不是 `global` 布尔量：写 `global _QC_SKIP_WARNED` 也能修，
        #   但下次有人在这儿再写一个同名赋值、忘了 global，就又是同一个坑
        #   （2026-12-04 10:16 实测崩在这里：函数体里赋值会让整个函数把该名字当局部，
        #   读的那一句直接 UnboundLocalError，而且 `_qc_skipped` 为假时短路求值还
        #   会把它藏起来 —— 离线测试的桩把 max_attempts 打成 0，于是全绿）。
        #   容器只做下标赋值，不重新绑定名字，同类错误写不出来。
        if _qc_skipped and not _QC_SKIP_STATE["warned"]:
            _QC_SKIP_STATE["warned"] = True
            log("⚠ 防字幕质检不可用（OCR 库缺失）—— 本轮不扫描、不因烧字重渲，"
                "烧进画面的字幕会原样交付；manifest 记 subtitle_qc=skipped。"
                "装上 rapidocr-onnxruntime 后这些段会强制重渲。")
        # ★ 2026-12-04：语音内容质检（说出来的台词与剧本对不对得上）。
        #   **默认关闭**（MARQUEE_DIALOGUE_QC=0）：默认既不加载 whisper（不吃 CPU/
        #   内存），也不写任何判决字段 —— 缺字段 = 未验，与字幕质检同一条纪律，
        #   绝不出现「没核对过却写着干净」。
        #   1 = 只报告（判决照写进 manifest，不重渲）；2 = 判决不过时重渲该段。
        #   判决只用拼音音节 recall 与段尾人声置信度（实测有余量的两个量），
        #   整段 precision 与起点偏移只进报告 —— 见 dialogue_qc 的模块 docstring。
        _dlg_mode = dialogue_qc.mode()
        _dlg_enabled = _dlg_mode > 0
        _dlg_ready = _dlg_enabled and dialogue_qc.available()
        _dlg_retries = dialogue_qc.max_retries() if _dlg_mode == 2 else 0
        _dlg_stamp = None          # clean / mismatch / skipped，写进 manifest
        _dlg_exhausted = False     # mode 2 重渲用尽仍不一致
        _dlg_report = None         # 最近一次 scan() 的完整报告（供日志与 reason 用）
        if _dlg_enabled and not _dlg_ready:
            # 开了质检但跑不起来：**明写 skipped**，别让「没核对」和「核对过」在
            # manifest 里长得一样（字幕那道门 2026-12-04 就是这么漏的）。
            _dlg_stamp = "skipped"
        if _dlg_enabled and not _dlg_ready and not _DIALOGUE_QC_STATE["warned"]:
            _DIALOGUE_QC_STATE["warned"] = True
            log("⚠ 语音内容质检不可用（%s）—— 本轮不核对台词，说错/漏说的台词会"
                "原样交付；manifest 记 dialogue_qc=skipped",
                dialogue_qc.unavailable_reason() or "模型或依赖缺失")
        # ★ 1002 层三：上次字幕质检耗尽仍烧字的段（manifest subtitle_qc=exhausted）
        #   **不允许静默复用** —— v25 实证：QC 重渲途中队列被取消时，烧字段留在
        #   盘上且 manifest 带标，下一次续渲会不扫描直接拿去拼成片。命中即强制
        #   重走质检循环（成功后新记录会覆盖掉 exhausted 标）。
        _rec0 = _manifest_record(manifest, index)
        _qc_flag = (_rec0.get("subtitle_qc") or _rec0.get("qc")) if _rec0 else None
        if _qc_flag == "exhausted":
            log("segment %d: ⚠ 上次字幕质检耗尽仍烧字 —— 不复用旧文件，强制重渲",
                index + 1)
        elif _qc_flag == "skipped" and _qc_ready:
            # 当时没扫过、现在能扫了：按「未质检」处理，别让一段从没验过的片
            # 悄悄进成片。OCR 仍然缺失时不强制重渲（否则每次续渲都白烧一遍）。
            log("segment %d: ⚠ 上次记录 subtitle_qc=skipped（当时 OCR 不可用，"
                "这段从没扫过）—— 现在能扫了，不复用旧文件，强制重渲", index + 1)
        # ★ 语音侧同样的补扫，但**只补扫、不因为扫不动就重渲**：语音核对是 CPU 侧
        #   十几秒的事，而重渲一段是 7-13 分钟显卡；补扫失败（解码/内存/模型问题）
        #   重渲也未必能解决，还白烧一段好片。所以失败只记 skipped 并照常复用，
        #   下次 resume 还会再试一次。只有 mode 2 且真的扫出「与剧本不一致」才拒收。
        #   已标 clean 的段不重复扫（判决已经写死，和字幕那条同一条纪律）。
        _dlg_flag = _rec0.get("dialogue_qc") if _rec0 else None
        if _dlg_flag == "exhausted" and _dlg_mode == 2:
            log("segment %d: ⚠ 上次语音质检重渲用尽仍与剧本不一致 —— "
                "不复用旧文件，强制重渲", index + 1)
        # ★ 键一致而渲染身份不一致 = 这段是**旧版渲染代码**的产物（三路中值解码之前
        #   烧出来的花屏段）。不写出来的话，用户看到的是"缓存没生效、整片重烧"，
        #   而真相恰恰相反：缓存一直生效着，只是它护着的就是坏文件（2026-12-02）。
        if resume and _rec0:
            if (_rec0.get("key") == key and not _rec0.get("recovered")
                    and _rec0.get("render") != render_id):
                log("segment %d: ⚠ 缓存键一致，但这段的渲染代码身份已变 —— "
                    "记录 %s / 当前 %s —— 重渲本段（此后记录会带上新身份，不会反复重渲）",
                    index + 1, _rec0.get("render") or "(旧记录无此字段)", render_id)
        _force_rerender = (_qc_flag == "exhausted"
                           or (_qc_flag == "skipped" and _qc_ready)
                           or (_dlg_flag == "exhausted" and _dlg_mode == 2))
        _cache_hit = bool(resume and not _force_rerender and sess.cached(
            manifest, index, key, needs_tail=bool(handoff), render_id=render_id,
            expected_length=segment.get("length")))
        _rendered_size = None
        if _cache_hit:
            # 缓存键只证明输入没变，不证明旧文件没有花屏。2026-12-03 实测一段
            # 含 89 帧大面积彩色块的 mp4 也有完整 manifest、有效缓存键和渲染身份；
            # 不复检就会永远复用坏片。只扫描本来就要复用的段，不碰正常重渲路径。
            try:
                _frame_artifact = _cached_frame_artifact(sess.segment_path(index))
            except Exception as exc:
                _cache_hit = False
                log("segment %d: ⚠ 缓存画面复检失败（%s）—— 不复用，按重渲处理",
                    index + 1, exc)
            else:
                if _frame_artifact:
                    _cache_hit = False
                    log("segment %d: ⚠ 缓存检出大面积彩色块/雪花（%d/%d 帧，范围 %s）"
                        "—— 拒绝复用旧花屏，强制重渲本段",
                        index + 1, _frame_artifact["count"], _frame_artifact["frames"],
                        _frame_artifact["ranges"])
        # ★ 2026-12-04：上面那条复检只管花屏，**不管烧字**，而 ``_force_rerender``
        #   只认 skipped/exhausted 两种标记 —— 于是第三种状态漏了：**记录里压根没有
        #   字幕质检字段**。那是 OCR 库缺失那阵子渲的段（scan() 空转、也没写判决），
        #   「没判决」被当成了「扫过且干净」。实测盘上 seg_01..05 五条记录
        #   subtitle_qc/qc 全为 None，而 seg_02 第 60 帧就烧着「汝与曹贼何异」——
        #   装上 OCR 后直接 resume，烧字段会被原样拼进成片，用户看到的正是
        #   「质检装好了却没拦住字幕」。
        #   修法：对**没有判决**的缓存段补扫一次。补扫是 CPU 侧（2026-12-04 实测
        #   16-33s；2026-12-24 把检测输入从 3168×736 改回 736×171 后实测 3.3-5.2s/段，
        #   见 subtitle_qc._ocr），比重渲一段（7-13 分钟显卡）便宜两个数量级；干净就
        #   当场补标 clean，此后续渲不再重复扫。
        # ★ 2026-12-24：``copy`` 与 clean 一样**不重扫**。这条门的本意是"没判决的段
        #   别当成干净"，而 copy 是有判决的 —— 判决就是"这段烧着台词，人工选择交付"。
        #   重扫必然再命中 → 拒绝复用 → 整段重烧（12-24 实测单段 27–51 分钟），
        #   等于每一次 resume 都把用户明确要求止损的那一刀再砍一遍。
        if _cache_hit and _qc_ready and _qc_flag not in ("clean", "copy"):
            try:
                _qc_recheck = subtitle_qc.scan(sess.segment_path(index))
            except Exception as exc:
                _cache_hit = False
                log("segment %d: ⚠ 缓存段补扫字幕失败（%s）—— 没有判决就不复用，"
                    "按重渲处理", index + 1, exc)
            else:
                if _qc_recheck:
                    _cache_hit = False
                    log("segment %d: ⚠ 缓存段从没做过字幕质检，现在扫出烧字 %s"
                        " —— 拒绝复用旧片，强制重渲本段", index + 1, _qc_recheck)
                elif _qc_recheck is None:
                    # ★ 第 7 轮：``None`` = 这一遍**没扫成**（文件解不开、半损坏）。
                    #   过去它和"扫过且干净"一样是空列表，于是坏片被补标 clean、
                    #   此后续渲直接领用 —— 而连解码都失败的文件，拼接那步同样读不出。
                    #   不复用，交给重渲重出一遍。
                    _cache_hit = False
                    log("segment %d: ⚠ 缓存段补扫没跑成（这个 mp4 解不开）—— "
                        "既不能算扫过，也不能拿去拼接，按重渲处理", index + 1)
                else:
                    _qc_stamp = "clean"
                    log("segment %d: 缓存段补做字幕质检（OCR 现已可用）：干净 —— "
                        "照常复用，manifest 补标 subtitle_qc=clean", index + 1)
        # ★ 2026-12-24：复用段重写记录时把已有判决带下去。上面的"补扫"只在**没判决**
        #   的段上赋 ``_qc_stamp``，而本来就是 clean / copy 的段走复用直接跳过那段，
        #   记录组装只认 ``_qc_stamp`` / ``_sub_stop`` —— 于是新记录把 ``subtitle_qc``
        #   字段整个丢掉：下一次 resume 又看到"缺字段"补扫一遍；``copy`` 更糟，重扫
        #   必命中 → 拒收 → 整段重烧（正是 12-24 花了一下午才修掉的那一刀）。
        #   判决是盘上那段片子的事实，复用不改变它，所以原样沿用。
        if _cache_hit and _qc_stamp is None and _qc_flag in ("clean", "copy"):
            _qc_stamp = _qc_flag
            if _qc_flag == "copy":
                _qc_copy_detail = _manifest_record(manifest, index).get(
                    "subtitle_qc_copy")
        # ★ 语音侧同样的补扫，但**只补扫、不因为扫不动就重渲**：语音核对是 CPU 侧
        #   十几秒的事，而重渲一段是 7-13 分钟显卡；补扫失败（解码/内存/模型问题）
        #   重渲也未必能解决，还白烧一段好片。所以失败只记 skipped 并照常复用，
        #   下次 resume 还会再试一次。只有 mode 2 且真的扫出「与剧本不一致」才拒收。
        #   已标 clean 的段不重复扫（判决已经写死，和字幕那条同一条纪律）。
        if _cache_hit and _dlg_ready and _dlg_flag != "clean":
            try:
                # seconds = 这段的**画面**时长（网格帧数/FPS，不是用户填的请求秒数）：
                # 段尾窗要落在画面上，不传则退回 AAC 解码长度（实测比画面晚 38ms）。
                _dlg_report = dialogue_qc.scan(sess.segment_path(index),
                                               segment["prompt"],
                                               seconds=_qc_picture_seconds(segment),
                                               head_s=_head_replay_seconds(anchor))
            except Exception as exc:
                _dlg_report = {"verdict": "skipped",
                               "reason": "补扫异常（%s）" % type(exc).__name__}
                _dlg_stamp = "skipped"
                log("segment %d: ⚠ 缓存段补做语音质检异常（%s）—— 照常复用，"
                    "manifest 记 dialogue_qc=skipped", index + 1, exc)
            else:
                _dlg_stamp = _dlg_report.get("verdict") or "skipped"
                if _dlg_stamp == "mismatch" and _dlg_mode == 2:
                    _cache_hit = False
                    log("segment %d: ⚠ 缓存段语音与剧本不一致（%s）—— 拒绝复用旧片，"
                        "强制重渲本段", index + 1,
                        dialogue_qc.summary(_dlg_report))
                else:
                    log("segment %d: 缓存段补做语音质检：%s", index + 1,
                        dialogue_qc.summary(_dlg_report))
        if _cache_hit:
            log("%s -- reusing %s", describe(segment, index, anchor is not None),
                os.path.basename(sess.segment_path(index)))
            # ★ 2026-12-01：``frame_count`` 会去开容器。文件在、但被截断 / 被杀
            #   进程写坏时它会抛 —— 而这条分支是**断点续渲最常走的路径**，一个
            #   坏 mp4 就能让整条链在"复用"这一步直接死掉，连带着前面渲好的段
            #   全部白费。退回 manifest 里记的长度：它至少让拼接算得出总长，
            #   而画面本身下面会由 load_clip 的兜底去处理。
            try:
                rendered_length = int(video_io.frame_count(sess.segment_path(index)))
            except Exception as exc:
                rendered_length = int(_manifest_record(manifest, index).get("length") or 0)
                log("segment %d: 读不出 %s 的帧数（%s）—— 按 manifest 记的 %d 帧继续",
                    index + 1, os.path.basename(sess.segment_path(index)),
                    exc, rendered_length)
            new_anchor = (_anchor_from_disk(sess, index, settings["handoff_mode"])
                          if handoff else None)
            signature = session_mod.signature_from_record(
                _manifest_record(manifest, index))
            # 复用段也要有交接窗统计量，否则续渲到这一段之后 drift 又拿整段值顶替。
            # 旧会话没记这个字段 —— 退回整段签名，与本模块一贯的"缺就少做一件事"一致。
            handoff_sig = (session_mod.signature_from_record(
                _manifest_record(manifest, index), "tail_signature")
                or signature)
            # A reused segment still gets a thumbnail, so a resumed run visibly walks
            # through what it is keeping instead of appearing to stall.
            preview_frame = video_io.last_frame(sess.segment_path(index))
            rendered_now = False
        else:
            log("%s", describe(segment, index, anchor is not None))
            # ★ 第 7 轮：真正要烧显卡的那一行后面，先把"这一轮的显存够不够分页"说清。
            #   现场那条链在第 3 段开渲后 53 分钟零日志、零字节，而 API 里的
            #   vram_free 一直只有 303 MB —— 这个读数本来就可读，节点却不说，
            #   于是"显存被别的程序占了"在用户端只表现为"渲染特别慢"。只提醒，不拦。
            _vram_note = vram_pressure_note()
            if _vram_note:
                log("%s", _vram_note)
            # 这一段是真的要烧显卡了 —— 它后面靠"磁盘上有文件"判定命中的段
            # 全部作废，否则会出现新旧尾巴接不上的片子。
            sess.note_render()
            # ★ 第 8 轮：本段的**墙钟**从这一行走表，含质检触发的重渲（那些时间同样
            #   是从用户账上扣的）。2026-12-05 现场那条链跑了 2:39:30，而 manifest 的
            #   ``render`` 字段只是配置指纹、不记耗时——于是「到底慢在哪一段」只能事后
            #   拿日志时间戳一格一格反推，慢得最离谱的段连一行证据都不留。
            _wall0 = time.monotonic()
            # ★ 防字幕质检（2026-09-30，通用兜底层）：每次渲完（**含最后一次**）
            #   立刻 OCR 扫底部字幕带，烧了字就换种子重渲**本段**，上限
            #   MARQUEE_SUBTITLE_QC（默认 3）次。重试次数用尽仍烧字时大声记录、
            #   manifest 打标 —— 静默放行等于把已知缺陷藏进成片（S02 三种子
            #   连烧的教训）。提示词层的逐句禁令只能降概率，这里才是确定性
            #   保证 —— 与剧本语言/内容无关，换任何脚本都自动生效。
            _last_hits = []
            # 这一遍到底扫成没有（``scan()`` 返回 None = 没扫成）。与 _last_hits
            # 一样必须在循环外初始化：命中缓存的分支不进这个循环，而下面的记录
            # 组装两个分支共用。
            _qc_ran = False
            _orig_prompt = segment["prompt"]
            # ★ 2026-12-04：语音内容质检与防字幕质检**共用一个重渲循环**，但预算各算
            #   各的。共用的理由：语音重渲出来的新片必须重新过一遍字幕扫描，否则
            #   「为修台词换种子重渲」会把烧字带进成片 —— 字幕那道门只在它自己的循环
            #   里跑，分成两个循环就漏了。分开算的理由：MARQUEE_SUBTITLE_QC 的上限
            #   是实测校准过的（3），不能被语音那道门悄悄撑大；反之亦然。
            #   循环上限取两者之和：每次重渲最多同时消耗两边各一次预算，最坏情况下
            #   也跑不出各自的预算（各道门的退出条件才是权威）。
            _sub_budget = subtitle_qc.max_attempts()
            _dlg_budget = _dlg_retries
            _sub_used = 0
            _dlg_used = 0
            for _attempt in range(_sub_budget + _dlg_budget + 1):
                # ★ 快照必须**贴着这一次渲染调用**，不能记在循环外（2026-12-02 自查）：
                #   循环体下面的防字幕质检自己就会换种子，循环外的快照在质检重渲之后
                #   必然对不上，于是每一段"质检后通过"的片子都被误打成
                #   ``nan_reseed``、日志写着"采样 NaN 引擎换种子"—— 而那次崩坏根本没
                #   发生过。用户按这条日志去查数值崩坏，永远查不到东西。
                _seed_pre_render = int(segment["resolved_seed"])
                images_out, audio_out, samples = render_segment(
                    settings, segment, start_anchor=anchor)
                rendered_length = int(images_out.shape[0])
                if int(segment["resolved_seed"]) != _seed_pre_render:
                    # 引擎数值/花屏质检重采（与防字幕质检并列的另一条静默换种子路径）：
                    # 引擎在 latent 数值崩坏时自己换种子重采并写回 segment，而 manifest
                    # 若仍记旧种子，续渲就按旧种子重抽 —— 既可能再次崩坏，也让那段好片
                    # 被判失效重烧。这里打标 + 重算缓存键，让续渲领回真正出片的那颗种子。
                    _nan_reseeded = True
                    log("segment %d: 采样/解码质检换种子 %d → %d —— 缓存键重算，"
                        "manifest 记 nan_reseed",
                        index + 1, _seed_pre_render, int(segment["resolved_seed"]))
                # exact_audio: also drop a float-PCM sidecar next to the mp4. The join
                # reads that instead of decoding the mp4's AAC back, which is what kept
                # the soundtrack from being encoded twice on its way to the finished
                # film. Same reason the handoff tails below already ask for it.
                # lossless_frames: the same argument for the picture -- the join and
                # any later repair read the FFV1 sidecar instead of decoding crf10
                # pixels and re-encoding them. Off unless the Director asks (「段缓存
                # 像素」= 无损 FFV1), and off means any stale sidecar is deleted here.
                video_io.save_clip(sess.segment_path(index), images_out, audio_out,
                                   exact_audio=True,
                                   lossless_frames=_lossless_frames(settings))
                _hits = subtitle_qc.scan(sess.segment_path(index))
                _qc_ran = _hits is not None
                # 语音侧：mode 0（默认）**完全不扫**，既不加载模型也不写判决字段。
                # 用**原提示词**抽台词 —— 重试追加的禁令只作用于渲染调用。
                if _dlg_mode:
                    try:
                        _dlg_report = dialogue_qc.scan(
                            sess.segment_path(index), _orig_prompt,
                            seconds=_qc_picture_seconds(segment,
                                                        frames=rendered_length),
                            head_s=_head_replay_seconds(anchor))
                    except Exception as exc:
                        _dlg_report = {"verdict": "skipped",
                                       "reason": "扫描异常（%s）" % type(exc).__name__}
                        log("segment %d: ⚠ 语音内容质检异常（%s）—— 本段按未核对处理",
                            index + 1, exc)
                    _dlg_stamp = _dlg_report.get("verdict") or "skipped"
                _sub_bad = bool(_hits)
                _dlg_bad = bool(_dlg_mode == 2 and _dlg_stamp == "mismatch")
                if not _sub_bad and not _dlg_bad:
                    if qc_retries:
                        if _dlg_mode:
                            log("segment %d: 质检通过（累计 %d 次重渲后）",
                                index + 1, qc_retries)
                        else:
                            log("segment %d: 防字幕质检通过（第 %d 次重渲后）",
                                index + 1, qc_retries)
                    break
                _last_hits = _hits
                # ★ 2026-12-24：**先分诊再花钱**。OCR 命中的字若是本段台词的复现
                #   （12-24 段 2 实测：烧出「汝与曹贼何异」，本段台词行正是
                #   ``<d>[Chinese] 汝与曹贼何异？</d>``），那重渲是在赌一次随机性，
                #   不是在修一个缺陷 —— 本包模块头早写着"H3 把 <d> 台词当字幕画进画面"，
                #   12-24 那趟为这句话付了账：段 3、段 4 各连烧 4 次，每刀 30--90 分钟。
                #   但同是复现型的段 2 **第 1 次重渲就好了**，所以默认**不砍预算**
                #   （砍了等于把本可修好的段直接交付成烧字段），只做三件事：
                #   ① 明写这一类是台词复现、② 用**这一次尝试的实测步时**报剩下几次要花
                #   多久、③ 给止损旋钮 MARQUEE_SUBTITLE_QC_COPY=1。
                _copy = subtitle_qc.dialogue_copy(_hits, _orig_prompt) if _sub_bad else []
                if _copy:
                    _sub_copy = True
                    # 单价取**这一次尝试自己**的步时账：engine 在每趟采样结束时把中位
                    # 秒/步记进 stepclock 的会话账（engine.py 的 ``_clock_note``），所以
                    # 走到这里拿到的就是刚烧完的这一版的价格。不用本段累计墙钟除以次数
                    # —— 那正好把"越重渲越贵"这个真信号摊平（12-24 同一段实测
                    # 50.6 → 82.8 → 152.7 秒/步）。也不在这里另开一次计时读数：本包的
                    # 段墙钟账（``_wall0`` → ``_wall``）只允许那两个读数，多一个就把
                    # 已有用例里"一段 = 一次时钟步进"的模型打歪。
                    _step_secs, _step_calls = stepclock_mod.latest_price()
                    _left = max(0, _sub_budget - _sub_used)
                    _take = (_step_secs * _step_calls / 60.0
                             if _step_secs and _step_calls else 0.0)
                    if _take:
                        _price = ("本次尝试实测 %.1f 秒/步 × %d 次调用 ≈ %.0f 分钟，"
                                  "剩下 %d 次重渲按这个价 ≈ %.0f 分钟"
                                  % (_step_secs, _step_calls, _take, _left,
                                     _take * _left))
                    else:
                        _price = ("本次尝试的步时没记进账（采样包装未接上），报不出这一刀"
                                  "多久；预算还剩 %d 次" % _left)
                    log("segment %d: 烧出来的字就是本段台词：%s —— 这是 H3 把 <d> 台词当"
                        "字幕画进画面，换种子只挪位置、不保证消掉。%s。要止损设 "
                        "MARQUEE_SUBTITLE_QC_COPY=1；要真修得改这一句的写法（缩短 / 改"
                        "口语 / 把当面说改成画外），后期遮罩是另一条路。",
                        index + 1,
                        "；".join("画面「%s」←台词「%s」" % (c["text"], c["line"][:24])
                                  for c in _copy[:2]),
                        _price)
                    if _left and env_int("MARQUEE_SUBTITLE_QC_COPY", 0, 0, 1) and _sub_used >= 1:
                        _sub_stop = True
                        _sub_stop_detail = _copy
                        log("segment %d: ⚠ MARQUEE_SUBTITLE_QC_COPY=1 止损 —— 不再重渲，"
                            "manifest 记 subtitle_qc=copy，请人工复核该段", index + 1)
                        break
                _sub_can = _sub_bad and _sub_used < _sub_budget
                _dlg_can = _dlg_bad and _dlg_used < _dlg_budget
                if not _sub_can and not _dlg_can:
                    if _sub_bad:
                        _exhausted = True
                        log("segment %d: ⚠⚠ 防字幕质检重试 %d 次仍烧字 %s —— 已按上限"
                            "交付，manifest 记 subtitle_qc=exhausted，请人工复核该段",
                            index + 1, _sub_budget, _hits)
                    if _dlg_bad:
                        _dlg_exhausted = True
                        log("segment %d: ⚠⚠ 语音内容质检重渲 %d 次仍与剧本不一致"
                            "（%s）—— 已按上限交付，manifest 记 "
                            "dialogue_qc=exhausted，请人工复核该段",
                            index + 1, _dlg_budget,
                            dialogue_qc.summary(_dlg_report))
                    break
                _old = int(segment["resolved_seed"])
                # ★ 2026-12-24：重渲**开始前**先把这一次失败尝试的解码结果放掉。
                #   以前三个张量一直活到下一次 ``render_segment`` 返回才随重新赋值掉，
                #   于是整趟重渲期间都白占着上一版的像素：243 帧 × 448×800 × float32
                #   ≈ 1.05 GB，加上 ``samples`` 的 latent 与音频，而 v16 实测那一刻
                #   可用物理内存只有 4.4 GB（同段首采 83.3 秒/步 → 重渲 151.3 秒/步）。
                #   判决用的是磁盘上那段 mp4（``_hits`` 来自 ``scan(segment_path)``），
                #   段尾交接窗与预览帧在**循环之外**才从最终那一版取（见下面的
                #   ``take_tail`` / ``preview_frame``），所以这里放掉不影响任何后续读数。
                #   循环的迭代数 = 字幕预算 + 语音预算 + 1，而走到这一行时两边都还有
                #   余额（上面 ``_sub_can`` / ``_dlg_can`` 已判过），下一轮必定再渲一次
                #   并重新赋值 —— 名字不会悬空。
                images_out = audio_out = samples = None
                gc.collect()
                # ★ LCG 跳变而非加常数：S02 实测 +104729 的三个样本高度相关
                #   （同一句连烧三次），乘法跳变去相关更有效。
                segment["resolved_seed"] = (_old * 1103515245 + 12345) % (1 << 63)
                # ★ 种子 + 措辞双变化：对该段近乎确定的烧字（提示词诱发），
                #   只换种子去相关不够 —— 每次重渲追加一条更重的禁令。
                #   record 用**原提示词**（下面循环后恢复），缓存契约不破。
                #   阶梯按**字幕自己**用掉的次数走：语音重渲不该把字幕的禁令提前用光。
                _variant = (subtitle_qc.retry_variant(_sub_used + 1)
                            if _sub_bad else "")
                if _variant:
                    segment["prompt"] = _orig_prompt + "\n" + _variant
                _sub_used += 1 if _sub_bad else 0
                _dlg_used += 1 if _dlg_bad else 0
                qc_retries += 1
                _why = []
                if _sub_bad:
                    _why.append("烧字 %s" % (_hits,))
                if _dlg_bad:
                    _why.append("台词与剧本不一致（%s）"
                                % dialogue_qc.summary(_dlg_report))
                log("segment %d: ⚠ 质检不过（%s）—— 种子 %d → %d 重渲"
                    "（字幕 %d/%d，语音 %d/%d）",
                    index + 1, "；".join(_why), _old, segment["resolved_seed"],
                    _sub_used, _sub_budget, _dlg_used, _dlg_budget)
                # ★ 2026-12-24：重渲是**整段重烧**，是本链最贵的一次自作主张，所以把
                #   按下重渲键那一刻的内存实况记在同一行下面。v16 实测：段 2 首采 27.1
                #   分钟、重渲 50.9 分钟，同一段同 token 数差 1.9 倍 —— 没有这一行，
                #   用户只知道"又慢了一次"，不知道为什么，也无从决定要不要现在停。
                #   上一版像素已在上面放掉，这里的读数就是放掉之后的实况。
                _res = residency_line()
                if _res:
                    log("segment %d: 重渲前内存实况：%s", index + 1, _res)
            # 真跑过质检且干净通过（含重试后通过）：把判决**写死**进记录。
            # 不写的话下一次 resume 只能靠"字段缺失"猜，而缺失正是 2026-12-04
            # 那批烧字段被静默复用的入口。上限用尽仍烧字走 exhausted，不在这里标。
            # ★ 2026-12-05（第 7 轮）：``_qc_ran`` 是条件。以前只要 OCR 装着就一律标
            #   clean —— 而 scan() 在**解码失败**时也是空命中，于是"扫不动"的段带着
            #   clean 进 manifest，续渲照单复用、永不再扫。clean 现在只说真扫过且
            #   没命中；扫不动写 skipped（与 OCR 缺失同态，装了能用的解码后续渲会
            #   强制重扫，见上面 _force_rerender）。
            # ★ 2026-12-24：止损退出（``_sub_stop``）也不能标 clean。那条 break 是在
            #   ``_sub_bad`` 为真时走的 —— 盘上那段**此刻就烧着字**，而 OCR 明明扫到了。
            #   本包为「把没验过的当验过了」修过三轮（12-04 skipped、12-05 解码失败、
            #   12-05 缺字段），这是同一条漏洞的第四个入口，只是这次是明知故犯：
            #   判决写 copy（见下面的记录组装），既不是 clean 也不是 exhausted。
            if _qc_ready and not _exhausted and not _sub_stop:
                _qc_stamp = "clean" if _qc_ran else "skipped"
                if not _qc_ran:
                    log("segment %d: ⚠ 字幕质检这一遍没扫成（文件解不开）—— manifest "
                        "记 subtitle_qc=skipped，**不是** clean，请人工看一眼这段",
                        index + 1)
            # ★ mode 1（只报告）时循环里不会走「质检不过」那条分支 —— 不重渲就没有
            #   那行日志，用户只能去翻 manifest 才知道这一段说错了。补一行报告。
            #   exhausted 已经在那条分支里大声喊过了，这里不重复。
            if _dlg_mode and _dlg_stamp == "mismatch" and not _dlg_exhausted:
                log("segment %d: ⚠ 语音内容质检：说出来的台词与剧本对不上（%s）"
                    " —— MARQUEE_DIALOGUE_QC=%d 不重渲，manifest 记 "
                    "dialogue_qc=mismatch",
                    index + 1,
                    dialogue_qc.summary(_dlg_report) if _dlg_report else "无报告",
                    _dlg_mode)
            if qc_retries:
                # 种子被质检换过：key 必须跟着重算，manifest 记录才能与磁盘一致，
                # 下次 resume 才能命中缓存（种子领回逻辑见上面 cached() 之前）。
                # record 写**原提示词**（重试追加的强化禁令只作用于渲染调用），
                # 缓存键 = 原提示词 + 最终权重种子，续渲可复现。
                segment["prompt"] = _orig_prompt
            if qc_retries or _nan_reseeded:
                key = _segment_cache_key(
                    settings, segment, handoff, previous_key, hard_cut)

            # Both forms of the handoff go to disk whatever mode rendered it, so the
            # session can be resumed, repaired or extended in either mode later.
            pixel_tail = take_tail(images_out, audio_out, handoff)
            lat_tail = latent_tail(samples, handoff)
            signature = latent_signature(samples)
            # drift 对账用的是交接窗自己的统计量，不是整段的（见 engine.tail_signature：
            # 实测整段差与尾部差 r = -0.008，拿整段去修尾部等于随机推）。
            handoff_sig = tail_signature(samples, handoff)
            if pixel_tail is not None:
                # master_audio=False: this file is not an excerpt, it is the
                # conditioning signal the next segment renders against. Bringing
                # it to delivery level would move the condition itself.
                video_io.save_clip(sess.tail_path(index), pixel_tail[0], pixel_tail[1],
                                   exact_audio=True, master_audio=False,
                                   lossless_frames=_lossless_frames(settings))
                # Saved uncorrected, deliberately: the file on disk is what this
                # segment actually ended on, which is what the repair node has to pin
                # against. Drift correction is applied when the anchor is consumed.
                video_io.save_latent_tail(sess.tail_path(index), lat_tail)

            if handoff:
                new_anchor = (lat_tail if settings["handoff_mode"] == "latent"
                              else {"images": pixel_tail[0], "audio": pixel_tail[1]})
            else:
                new_anchor = None
            _rendered_size = _output_canvas_size(settings, images_out)
            preview_frame = images_out[-1].clone()
            del images_out, audio_out, samples, pixel_tail, lat_tail
            rendered_now = True

        if hard_cut:
            _clear_tail(sess, index)

        # ---- 「每 N 段卸载一次模型」（2026-09-19 起取代布尔 unload_models_after） ----
        # 计数器挂在 chain_state 上，于是**一串 Render Segment 节点**与 Director 内部
        # 的循环走的是同一套语义：累计真渲满 unload_every 段才卸一次。
        # 命中磁盘缓存的段根本没加载过模型，不推进计数器（否则缓存段会把配额吃掉，
        # 真正的连续重渲之间反而不会释放）。
        # 判定放在两个分支之后，缓存命中路径也顺带做一次 gc + 死槽清理 —— 以前这条
        # 路径完全不清理，只有 Director 在外面补一刀，单独串节点时是漏的。
        since_unload = int((chain_state or {}).get("since_unload") or 0)
        if rendered_now:
            since_unload += 1
        do_unload = unload_due(since_unload, unload_every)
        if do_unload:
            since_unload = 0
        free_between_segments(do_unload)
        # ★ 两个分支都要出声。以前只在「真的卸了」时打日志，于是段间毫无动静，
        #   根本分不清是「策略在攒着还没到点」还是「这个开关压根没生效」——
        #   2026-09-19 就是被这一点误导，白查了一轮。
        #   现在每段都留一行判决，日志里直接能数出节奏。
        every_n = unload_every_int(unload_every)
        if do_unload:
            log("segment %d: unload_every=%d 到点 -> 卸载模型、清显存（计数器归零）",
                index + 1, every_n)
        elif every_n > 0:
            log("segment %d: unload_every=%d 未到点 -> 保留模型（距上次卸载 %d 段）",
                index + 1, every_n, since_unload)
        else:
            log("segment %d: unload_every=%d（<=0）-> 从不卸载，模型常驻显存",
                index + 1, every_n)

        # Segment 1 seeds the reference and then it rides the chain unchanged: it is
        # the only shot rendered from the prompt and the reference image alone, with
        # no inherited anchor that could already be wrong. Both sides of the error are
        # handoff-window statistics -- the whole-segment signature describes the shot,
        # not the frames that get carried, and measured against the tail it is
        # uncorrelated (engine.arrest_drift).
        reference = reference or handoff_sig
        correction = 0.0
        if new_anchor is not None and settings.get("drift_arrest"):
            if new_anchor.get("video_latent") is None:
                log("drift_arrest is set but handoff_mode is 'pixel', which has no "
                    "latent to correct -- segment %d's handoff is going out uncorrected",
                    index + 1)
            corrected = arrest_drift(new_anchor, reference, handoff_sig,
                                     settings["drift_arrest"])
            correction = corrected.get("drift_correction", 0.0) if corrected else 0.0
            if correction:
                log("segment %d: drift correction %.4f per latent channel ramped in "
                    "across the handoff (full at the seam, 0 at the far end)",
                    index + 1, correction)
            new_anchor = corrected

        pbar = comfy.utils.ProgressBar(1)
        push_preview(pbar, preview_frame, 1, 1)
        del preview_frame

        # 语音质检不干净时留一句证据进记录（干净就不写，别给 manifest 添噪声）。
        # ★ 2026-12-13：这里以前是 ``summary(...)[:200]`` —— 硬截断会把**排在行尾的
        #   幻觉降级理由**（「段尾 'X' 判为 ASR 幻觉：−34.1 dBFS…／倒放后一字不差…」）
        #   截成半句，等于把"这条为什么不算数"抹掉。改走 ``dialogue_qc.reason``：
        #   按分句边界截，只省只报告项，判决项永不截半句。
        _dlg_reason = None
        if _dlg_stamp and _dlg_stamp != "clean":
            if _dlg_report:
                _dlg_reason = (dialogue_qc.reason(_dlg_report) or None)
            elif _dlg_stamp == "skipped":
                _dlg_reason = (dialogue_qc.unavailable_reason() or "")[:200] or None

        # ★ 第 8 轮的速度读数，只在**真渲**的这一支出声（命中缓存的段根本没烧显卡）。
        #   拿本会话此前记下的每帧成本做对照，是为了把「慢」分成两类：这一段本来就长，
        #   还是这台机器的显存/内存状态变了。2026-12-05 现场实测：192 帧 2.26 秒/帧、
        #   294 帧 1.74 秒/帧、345 帧 14.29 秒/帧 —— 帧数只多 1.2 倍，每帧却贵 8 倍。
        # ★ 2026-12-24 改文案：只报实测读数（倍数、帧数比、驻留/pinned/可用物理），
        #   不点未证实根因（原「页面文件来回搬」与「锁在物理内存里」两句均已撤回）。
        _wall = None
        if rendered_now:
            _wall = time.monotonic() - _wall0
            if rendered_length > 0:
                _per_frame = _wall / float(rendered_length)
                _line = "segment %d: 本段实测 %.1f 分钟（%d 帧，%.2f 秒/帧）" % (
                    index + 1, _wall / 60.0, rendered_length, _per_frame)
                _hist = [_r["wall"] / float(_r["length"])
                         for _r in records[:index]
                         if isinstance(_r, dict) and _r.get("wall")
                         and _r.get("length")]
                if _hist and _per_frame > stepclock_mod.STEP_SLOW_MULT * min(_hist):
                    _ref_len = next(
                        (_r.get("length") for _r in records[:index]
                         if isinstance(_r, dict) and _r.get("wall")
                         and _r.get("length")
                         and _r["wall"] / float(_r["length"]) == min(_hist)), None)
                    _frame_ratio = (rendered_length / float(_ref_len)
                                    if _ref_len else None)
                    _line += ("；比本会话已渲段最快的一次（%.2f 秒/帧 / %s 帧）贵 %.1f 倍，"
                              "帧数比为 %s。此刻实测：%s。"
                              % (min(_hist), _ref_len if _ref_len else "未知",
                                 _per_frame / min(_hist),
                                 ("%.2f 倍" % _frame_ratio) if _frame_ratio else "对不上",
                                 residency_line()))
                    _line += ("可对照：段长上限 MARQUEE_MAX_GEN_SECONDS；核心 pinned 上限旋钮 "
                              "MARQUEE_MAX_PIN_GB（见 README 参数表）。")
                log("%s", _line)

        # 真渲的段记这次的墙钟；命中缓存的段这次没烧显卡，把 manifest 里**上一次**记的
        # 值带下去，免得一次续渲就把整条链的历史耗时清空。缺字段 = 从没测过，不等于 0。
        _wall_rec = round(_wall, 1) if _wall is not None else None
        if _wall_rec is None and not rendered_now:
            _wall_rec = _manifest_record(manifest, index).get("wall")

        _prev_rec = _manifest_record(manifest, index) if not rendered_now else {}
        _keep_seed_qc = bool(qc_retries or _prev_rec.get("seed_qc"))
        _keep_nan_reseed = bool(_nan_reseeded or _prev_rec.get("nan_reseed"))

        record = {
            "index": index, "key": key, "length": rendered_length, "handoff": handoff,
            "seconds": round(rendered_length / float(FPS), 3),
            "seed": segment["resolved_seed"], "prompt": segment["prompt"],
            "file": os.path.basename(sess.segment_path(index)),
            # 渲染代码身份（见 ``_render_identity``）：续渲命中前对账，旧版代码烧出来
            # 的段不会被当成"已经渲好了"直接领回成片。
            "render": render_id,
            # 本段实测墙钟（秒，见上面的 _wall0）—— 慢在哪一段从此有据可查。
            **({"wall": _wall_rec} if _wall_rec else {}),
            # 防字幕质检换过种子时打标（seed_qc）：续渲时据此把种子领回来，
            # 缓存键才能对上（见上面 reconcile 处的领回逻辑）。复用时一并保留。
            **({"seed_qc": True} if _keep_seed_qc else {}),
            # 重试次数用尽仍烧字：明写进 manifest，复核/重渲有据可查
            **({"subtitle_qc": "exhausted"} if _exhausted else {}),
            # OCR 不可用、这段**没扫过**：明写进 manifest，别把「没扫」当「干净」。
            # 装上 OCR 后 resume 会据此强制重渲（见上面 _force_rerender）。
            **({"subtitle_qc": "skipped"} if _qc_skipped else {}),
            # 扫过且干净：明写判决。缺字段 = 「从没验过」（缓存路径会补扫，见上面），
            # 有 clean = 「验过、可以复用」，两者不能混为一谈。
            **({"subtitle_qc": _qc_stamp} if _qc_stamp else {}),
            # ★ 2026-12-24：第四种判决 ``copy`` = 扫到了、认出来了（就是本段台词被
            #   画进画面），但按 MARQUEE_SUBTITLE_QC_COPY=1 主动止损、不再重烧。
            #   它**必须**与 clean 区分：clean 说"这段没字"，copy 说"这段有字且知道
            #   是哪句"。带上命中明细，复核的人不必重跑 OCR 就知道要挡哪一句。
            #   记在 _qc_stamp 之后：止损那条 break 已让 _qc_stamp 保持 None，这里
            #   是这段唯一的判决；顺序也保证将来若两条同时成立，显式判决覆盖默认值。
            **({"subtitle_qc": "copy"} if _sub_stop else {}),
            **({"subtitle_qc_copy": ([{"text": c["text"], "line": c["line"][:40],
                                      "t": c["t"], "ratio": c["ratio"]}
                                     for c in (_sub_stop_detail or [])[:4]]
                                    if _sub_stop else _qc_copy_detail)}
               if (_sub_stop or _qc_copy_detail) else {}),
            # ★ 语音内容质检判决（2026-12-04）。默认关闭 → **压根不写这个字段**，
            #   缺字段 = 未验。开了之后三态齐全：clean（核对过且一致）、
            #   mismatch（核对过但对不上，mode 1 只报告）、skipped（没核对成）、
            #   exhausted（mode 2 重渲用尽仍不一致）—— exhausted 必须写在 stamp
            #   之后，否则它会被同一段的 mismatch 判决盖掉。
            **({"dialogue_qc": _dlg_stamp} if _dlg_stamp else {}),
            **({"dialogue_qc": "exhausted"} if _dlg_exhausted else {}),
            # 不干净时把「听到了什么」留一句在记录里，人工复核不用重跑 ASR。
            **({"dialogue_qc_reason": _dlg_reason} if _dlg_reason else {}),
            # 采样 NaN 引擎静默换过种子：打标，续渲据此把出片种子领回来（见上面 cached() 之前）
            **({"nan_reseed": True} if _keep_nan_reseed else {}),
            # Kept so a resumed run can still measure how far it has drifted without
            # decoding every segment it is reusing.
            "signature": session_mod.signature_to_record(signature),
            # ... but drift is *closed* on the handoff window, so that one is recorded
            # too, or a resumed run silently falls back to correcting against a
            # statistic that does not describe the frames it carries.
            "tail_signature": session_mod.signature_to_record(handoff_sig),
            **({"hard_cut": True} if hard_cut else {}),
        }
        if correction:
            record["drift_correction"] = round(correction, 6)
        # Slicing to `index` rather than appending covers rewiring in a shorter earlier
        # segment upstream of a session that used to be longer.
        records = records[:index] + [record]
        # ★ 2026-12-24：复用段把 reconcile() 刚补齐、段号在**本段之后**的记录留进
        #   manifest。以前一律 ``records[:index] + [record]`` 写盘 —— 补齐记录（index+1..）
        #   被截掉，下一次循环 load() 又看不到它们 → 再 reconcile → 同一批缓存段被
        #   OCR 反复重扫一遍。12-24 现场：3 段里 2 段走补齐复用，同一批 OCR 扫了 8 遍
        #   （每遍 ~90 s）才轮到重渲，渲染前干等 11 分钟、GPU 一直 P8/3W。
        #   只留 ``recovered`` 的：普通记录仍按原语义截断 —— 这次写盘若是重渲
        #   （``rendered_now``）或改写了上游段，后面那些旧记录本就该作废。
        _save_records = records
        if not rendered_now:
            _have = set()
            for _r in records:
                _have.add(session_mod._rec_index(_r, None))
            # 复用本段未改动上游，保留后续既有记录（含 wall / QC / seed_qc 等）避免续渲截断丢失。
            _tail = []
            for _r in ((manifest or {}).get("segments") or []):
                if not isinstance(_r, dict):
                    continue
                _ri = session_mod._rec_index(_r, None)
                if _ri is None or _ri <= index or _ri in _have:
                    continue
                _tail.append(_r)
            if _tail:
                _save_records = sorted(
                    records + _tail,
                    key=lambda _r: session_mod._rec_index(_r, 10 ** 9))
        # Written every segment, not once at the end: a hard kill (not just a clean
        # interrupt) still leaves the manifest exactly matching what is on disk, so the
        # next queue's resume never re-renders something that actually finished.
        _out_w, _out_h = (_rendered_size if _rendered_size is not None
                          else _output_canvas_size(settings))
        sess.save(_save_records, extra={"width": _out_w,
                                        "height": _out_h, "fps": FPS})

        chain = {"session": sess.name, "dir": sess.dir, "segments": records,
                 "sess_obj": sess, "anchor": new_anchor, "index": index, "key": key,
                 "reference": reference,
                 # ★ 这一段是**复用磁盘缓存**还是**真烧了显卡**（2026-09-20 第 44 轮）。
                 #   渲染节点内部已经知道（rendered_now），但以前只有日志能看出来，
                 #   上游（Director / 前端时间线）无从得知 —— 于是「断点渲染到底
                 #   复用了哪些段」只能靠翻日志。多带一个键，调用方就能如实显示。
                 #   新增键向后兼容：chain 的其它消费方只读自己认识的键。
                 "reused": not rendered_now,
                 # 「每 N 段卸载一次」的计数器，随链传递（不落盘：manifest 里没有它，
                 # 一次新 queue 从 0 起算正是我们要的语义）。
                 "since_unload": since_unload}
        summary = _summarize(chain)
        log("%s", summary.replace("\n", " | "))
        return io.NodeOutput(VideoFromFile(sess.segment_path(index)), chain, summary)


# ---------------------------------------------------------------------------
# repair
# ---------------------------------------------------------------------------
class H3RepairSegmentNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3RepairSegment",
            display_name="H3 修复单段（原地重渲那一段）",
            category=CATEGORY,
            description="Re-render one segment of a finished session, in place.\n\n"
                        "Normally regenerating segment N changes its ending, so every segment "
                        "after it has to be re-rendered too. This node pins BOTH ends: the "
                        "opening to the previous segment's handoff clip, and the ending to the "
                        "very clip the next segment already opens on. Nothing downstream moves.",
            inputs=[
                H3Settings.Input("settings"),
                io.String.Input(
                    "session_name", display_name="会话名（版本）", default="",
                    multiline=False,
                    tooltip="要修的那一条 take：output/h3_continuous/<剧本名称>_vN/。\n\n"
                            "留空 = 修该剧本最新的 vN。想修旧版本就填 v2 或确切"
                            "文件夹名。\n"
                            "★ 剧本名那一层从 settings 取，与整条渲染同一个来源。"),
                io.Int.Input("segment_number", default=2, min=1, max=32,
                             tooltip="1-based, matching seg_NN.mp4 in the session folder."),
                *_segment_schema(),
                io.Boolean.Input("pin_ending", default=True,
                                 tooltip="Keep the ending the next segment continues from. Turn "
                                         "this off only for the last segment, or when you mean "
                                         "to re-render everything after this one."),
                H3Chain.Input(
                    "chain_state", optional=True,
                    tooltip="Wire the LAST H3RenderSegment's chain_state in here and the "
                            "chain is guaranteed to have rendered before this node runs -- "
                            "which is what lets one queue render a session and repair a "
                            "segment of it in one go. Without it this node can only repair a "
                            "session whose manifest is already on disk, and it raises if it "
                            "is not. Segments already on disk are still reused (resume), so "
                            "wiring this in costs a model load and nothing else on a session "
                            "that has not changed."),
            ],
            outputs=[io.Video.Output(display_name="video"),
                     H3Chain.Output(display_name="chain"),
                     io.String.Output(display_name="summary")],
        )

    @classmethod
    def execute(cls, settings, session_name, segment_number, prompt, seconds,
                handoff_seconds, seed_override, pin_ending, model=None, images=None,
                videos=None, video_audios=None, audios=None,
                chain_state=None) -> io.NodeOutput:
        settings = _with_model(settings, model)
        # 与整条渲染同一条兜底：单段修复也要带锚定，否则修出来照样是错的服装。
        prompt = _with_wardrobe_fixes(prompt)
        segment = _segment_from_widgets(prompt, seconds, handoff_seconds, seed_override,
                                        images, videos, video_audios, audios)
        return cls.execute_prepared(
            settings, session_name, segment_number, segment, seed_override,
            pin_ending, chain_state)

    @classmethod
    def execute_prepared(cls, settings, session_name, segment_number, segment,
                         seed_override, pin_ending, chain_state=None):
        hard_cut = bool(settings.get("hard_cut"))
        if hard_cut:
            segment["handoff"] = 0
        # 剧本名那一层从 settings 拿：Director 已经解析过一次，这里照同一个输入
        # 重算必然得到同一个目录。少了它就是"渲染写 <剧本>/<版本>、修复读 <版本>"
        # —— 修复会在总根下另起一个同名单层目录，把刚修好的段写到成片够不着的地方。
        sess = session_mod.Session(
            session_name, script=(settings or {}).get("script_name"))
        manifest = sess.load()
        # 磁盘上渲好的段可能比 manifest 里记录的多（见 Session.reconcile）。
        # 不补齐的话，修第 3 段会因为 manifest 只有 1 条记录而直接报越界。
        manifest = sess.reconcile(manifest)
        if not manifest and chain_state is not None:
            # The chain rendered earlier in this very run: its segments are on disk and
            # its manifest is in memory, even though nothing has been written yet for a
            # session that has never completed a run before.
            if chain_state.get("session") != sess.name:
                raise ValueError(
                    "chain_state is session '%s' but this repair node targets '%s'. Pick "
                    "one: leave chain_state unconnected and repair a session from disk, or "
                    "name the session the chain is actually rendering."
                    % (chain_state.get("session"), sess.name))
            sess = chain_state["sess_obj"]
            _rep_w, _rep_h = _output_canvas_size(settings)
            manifest = {"version": session_mod.MANIFEST_VERSION, "session": sess.name,
                        "segments": list(chain_state["segments"]),
                        "width": _rep_w, "height": _rep_h,
                        "fps": FPS}
            log("no manifest on disk yet -- repairing against the chain just rendered "
                "in this run (%d segments)", len(manifest["segments"]))
        if not manifest:
            raise FileNotFoundError(
                "no manifest in %s -- run the chain workflow for this session first, or "
                "wire the last H3RenderSegment's chain_state into this node so both "
                "happen in one queue." % sess.dir)
        records = manifest["segments"]
        index = int(segment_number) - 1
        if index < 0 or index >= len(records):
            raise ValueError("session '%s' has %d segments; segment_number %d is out of range."
                             % (sess.name, len(records), segment_number))

        start_anchor = None
        if (index > 0 and not hard_cut
                and not records[index - 1].get("hard_cut")):
            previous_tail = sess.tail_path(index - 1)
            if os.path.exists(previous_tail):
                start_anchor = _anchor_from_disk(sess, index - 1, settings["handoff_mode"])
            else:
                # 尾接片段缺了不等于没法修：段 N-1 的 ``seg_NN.mp4`` 本身通常还在
                # （tail 是额外产物，老会话、被清理过的会话、或只渲了一部分的
                # 会话都可能没有）。这里退化成"用上一段的最后一段像素当锚"，
                # 与 ``_anchor_from_disk`` 的 pixel 回落是同一条路。
                #
                # 以前的写法是直接 raise FileNotFoundError，把"可恢复"当"致命"，
                # 结果是：只要第 1 段的 tail 缺失，修第 2 段就整个跑不动，而错误
                # 信息 ("segment 1 has no handoff clip") 完全没透露其实还能救。
                prev_file = sess.segment_path(index - 1)
                if not os.path.exists(prev_file):
                    raise FileNotFoundError(
                        "segment %d has neither a handoff clip (%s) nor its own render "
                        "(%s), so segment %d has nothing to open on."
                        % (index, previous_tail, prev_file, segment_number))
                images, audio = video_io.load_clip(prev_file, prefer_wav=True)
                if images is None or len(images) == 0:
                    raise FileNotFoundError(
                        "segment %d's render (%s) is unreadable, so segment %d has "
                        "nothing to open on." % (index, prev_file, segment_number))
                # 锚长必须与"正常渲染时 tail 会取多少帧"一致，否则接缝处回放区
                # 对不上。见 _handoff_anchor_frames（第 30 轮：以前这里读
                # segment["handoff_seconds"]，而该键根本不存在 → 恒 None → 崩溃）。
                # 权威长度 = **上一段**记录的 handoff：那才是当初被钉进本段段首
                # 的回放长度。本段自己的 handoff 是往下一段交出去的尾巴，
                # 逐镜不同时两者不相等（见 _handoff_anchor_frames）。
                keep = min(_handoff_anchor_frames(
                    segment, records[index - 1].get("handoff")), len(images))
                if keep <= 0:
                    raise FileNotFoundError(
                        "segment %d's render (%s) is too short to anchor a handoff "
                        "from." % (index, prev_file))
                log("segment %d has no handoff clip -- anchoring the opening on the "
                    "last %d frame(s) of %s instead",
                    segment_number, keep, os.path.basename(prev_file))
                start_anchor = {"images": images[-keep:], "audio": audio}

        end_anchor = None
        is_last = index == len(records) - 1
        if pin_ending and not is_last and not hard_cut:
            own_tail = sess.tail_path(index)
            if os.path.exists(own_tail):
                end_anchor = picture_only(
                    _anchor_from_disk(sess, index, settings["handoff_mode"]))
            else:
                # ★ 第 30 轮：与上面 opening 分支对等 —— tail 的语义就是
                #   "本段视频的最后 N 帧"，既然 seg_NN.mp4 还在，就现场切一段
                #   出来当结尾锚，而不是直接 raise。
                #   以前直接 raise 的后果：老会话 / 产物被清理过的会话
                #   （本机会话连一个 tail 都没有）**根本没法单段重渲**，
                #   而报错只说 "no handoff clip"，完全没透露其实还能救。
                #   这不是降级 —— 数据源语义等价，锚长同样按回放网格取。
                own_file = sess.segment_path(index)
                if not os.path.exists(own_file):
                    raise FileNotFoundError(
                        "segment %d has neither a handoff clip (%s) nor its own "
                        "render (%s), so its ending cannot be pinned."
                        % (segment_number, own_tail, own_file))
                e_images, _ = video_io.load_clip(own_file, prefer_wav=True)
                if e_images is None or len(e_images) == 0:
                    raise FileNotFoundError(
                        "segment %d's render (%s) is unreadable, so its ending "
                        "cannot be pinned."
                        % (segment_number, os.path.basename(own_file)))
                # 段尾锚的权威长度 = **本段**记录的 handoff（下一段开头钉的就是它）。
                e_keep = min(_handoff_anchor_frames(
                    segment, records[index].get("handoff")), len(e_images))
                if e_keep <= 0:
                    raise FileNotFoundError(
                        "segment %d's render (%s) is too short to pin an ending "
                        "from." % (segment_number, os.path.basename(own_file)))
                log("segment %d has no handoff clip -- pinning the ending on the "
                    "last %d frame(s) of %s instead",
                    segment_number, e_keep, os.path.basename(own_file))
                end_anchor = picture_only(
                    {"images": e_images[-e_keep:], "audio": None})
            end_frames = anchor_frames(end_anchor)
            if end_frames >= segment["length"]:
                raise ValueError(
                    "the pinned ending is %d frames but the replacement segment is only %d "
                    "long. Give the segment at least its original length."
                    % (end_frames, segment["length"]))

        # ★ 2026-12-01 修复：``seed_override`` 以前**只用来打 ``reseeded`` 标**，
        #   从没进过采样。``segment`` 由 ``director`` 用 ``prepared_segment()`` 造出来，
        #   它的 ``seed`` 字段恒为 0，于是 ``_resolve_seed`` 一路走回
        #   ``chain_seed + (index+1)*9973`` —— 与上一次**逐比特相同**的采样轨迹。
        #   后果正是 ``director._repair_reseed`` 存在要消灭的那个：单段修复把
        #   同一个瑕疵原样复现一遍，日志却写着「换种子 A → B」（B 从未被使用）。
        #   实测：A=41126、B=45383167978215，实际采样仍是 41126。
        #   现在 override 优先；为 0（未指定）时才按链种子推导，与旧行为一致。
        resolved_seed = (int(seed_override) if seed_override
                         else _resolve_seed(settings, segment, index))
        resolved = dict(segment, resolved_seed=resolved_seed)
        # 种子必须进这一行：修复的全部意义是「换一个种子重抽」，而日志里没有
        # 它就分不清「换过了但结果一样」和「根本没换」——上面那个 bug 正是
        # 靠这行才查得出来。
        log("repairing segment %d of '%s'%s%s (seed %d)",
            segment_number, sess.name,
            " (opening pinned)" if start_anchor is not None else "",
            " (ending pinned)" if end_anchor is not None else "",
            resolved_seed)

        pbar = comfy.utils.ProgressBar(1)
        images_out, audio_out, samples = render_segment(
            settings, resolved, start_anchor=start_anchor, end_anchor=end_anchor)
        push_preview(pbar, images_out[-1], 1, 1)

        target = sess.segment_path(index)
        if os.path.exists(target):
            # Back the sidecars up with the mp4, not just the mp4. The join reads
            # the WAV sidecar whenever one exists, so replacing a segment without
            # replacing its sidecar would splice the *previous* take's audio into
            # the film -- and keep a stale file around to do it again. Same for the
            # FFV1 pixels: a stale frame cache is read **ahead of** the new mp4, so
            # it would silently pin the repair's seams to the take being replaced.
            for src in (target, video_io._wav_path(target),
                        frames_cache.frames_path(target)):
                if os.path.exists(src):
                    shutil.copyfile(src, os.path.join(
                        sess.dir, "seg_%02d.replaced%s"
                        % (index + 1, os.path.splitext(src)[1])))
        # exact_audio=True: a repaired segment must leave a sidecar in step with
        # its own mp4, for the reason above. master_audio stays on -- it is a
        # deliverable segment, exactly like one the render node wrote.
        video_io.save_clip(target, images_out, audio_out, exact_audio=True,
                           lossless_frames=_lossless_frames(settings))
        length = int(images_out.shape[0])

        # ★ 2026-12-08：纯画面结尾锚的代价以前只写在 ``picture_only`` 的文档里，
        #   修复日志里一个字都没有，于是成片里那道接缝跳了也没人知道源头在这儿。
        #   实测（v2 会话 seg_01，ending_pinned=true）：本段末 39 帧 vs 下一段钉的
        #   那条尾巴 画面 PSNR 只有 20.29 dB（其余各段 45.7~46.7 dB），本段末 1.625 s
        #   声音与那条尾巴的相关 -0.061（其余各段 0.73~0.99），而下一段开头仍在回放
        #   那条**旧**尾巴（相关 0.7527）。锚是条件、不是拷贝，画面同样对不齐。
        if end_anchor is not None:
            log("⚠ 段 %d 的结尾锚是**纯画面**的（picture_only）：下一段开头回放的是"
                "**被替换掉的那一版**的声音，锚本身也只是条件、不是拷贝。实测 v2 "
                "会话 seg_01：本段末 39 帧 vs 下一段钉的尾巴 PSNR 仅 20.29 dB"
                "（其余各段 45.7~46.7 dB），声音相关 -0.061（其余各段 0.73~0.99）—— "
                "这道接缝两侧是**两条不同的 take**，2 ms 焊点接得上波形、接不上内容。"
                "要两边都对齐，只能关掉 pin_ending 把下游一起重渲（关掉时尾巴才会"
                "被重写）。", segment_number)

        # The handoff clip is NOT rewritten while the ending is pinned: the file on disk
        # is what segment N+1 actually opens on, and the new ending was pinned to it.
        _tsig = None
        if hard_cut:
            records[index]["handoff"] = 0
            _clear_tail(sess, index)
        elif not pin_ending and not is_last:
            # manifest / reconcile 的 handoff 与 take_tail / latent_tail 同为单位：帧。
            handoff = int(records[index].get("handoff") or 0)
            if not handoff and os.path.exists(sess.tail_path(index)):
                # 磁盘补齐的记录没有原始 handoff。用现有尾巴的帧数反推，
                # 免得写出去一个 0 帧的衔接片段，把下一段的开头带歪。
                handoff = int(video_io.frame_count(sess.tail_path(index)))
                records[index]["handoff"] = handoff
            tail = take_tail(images_out, audio_out, handoff)
            if tail is not None:
                # master_audio=False for the same reason as the render node's
                # tail: it is a condition, not a deliverable.
                video_io.save_clip(sess.tail_path(index), tail[0], tail[1],
                                   exact_audio=True, master_audio=False,
                                   lossless_frames=_lossless_frames(settings))
                video_io.save_latent_tail(sess.tail_path(index),
                                          latent_tail(samples, handoff))
                # 尾巴被重写 ⇒ 尾锚统计量跟着换（pin_ending 下不重写，记录保持原值，
                # 因为盘上那条尾巴就是记录描述的那一条）。
                _tsig = tail_signature(samples, handoff)
            log("pin_ending was off: segment %d's ending has moved, so segments %d..%d no "
                "longer join and have to be re-rendered.",
                segment_number, segment_number + 1, len(records))
            # ★ 这句承诺必须真的执行（2026-12-02 自查）：尾巴换了新画面，而
            #   ``Session.cached`` 只看**本段自己**那条记录，看不见上一段的尾巴变了；
            #   下游那些段的提示词/种子一个字没改，键照样命中 —— 于是成片里出现
            #   「旧尾巴 → 新起点」的跳帧，而日志已经说过它们要重渲。清空下游记录的
            #   缓存键，让它们如实判为失效。
            sess.note_render()
            for _later in records[index + 1:]:
                if not isinstance(_later, dict):
                    continue
                if _later.get("key") or _later.get("recovered"):
                    _later["key"] = None
                    _later.pop("recovered", None)

        # ★ 2026-12-12（第 34 轮）：修复段落的**统计量与判决**以前一律留旧值。
        #   实测：v3→v4 只换配乐口径重渲 seg_05，manifest 里 ``signature`` /
        #   ``dialogue_qc`` / ``dialogue_qc_reason`` / ``wall`` 与上一代一字不差
        #   （连"剧本外多说 3 音节"的转写序号都一样）—— 面板于是把旧 take 的判决
        #   读成新 take 的，而 drift 对账拿的是**旧画面**的统计量。尾巴有明确的
        #   保留理由（见上），这四样没有。
        _sig = latent_signature(samples)
        _dlg_report = None
        if dialogue_qc.mode() and dialogue_qc.available():
            try:
                _dlg_report = dialogue_qc.scan(
                    target, resolved["prompt"],
                    seconds=_qc_picture_seconds(resolved, frames=length),
                    head_s=_head_replay_seconds(start_anchor))
            except Exception as exc:
                _dlg_report = {"verdict": "skipped",
                               "reason": "修复段质检异常（%s）" % type(exc).__name__}
                log("segment %d: ⚠ 修复段语音质检异常（%s）—— manifest 记 skipped，"
                    "不参与判决", segment_number, exc)
        _dlg_reason = (dialogue_qc.reason(_dlg_report) or None)
        del images_out, audio_out, samples
        free_between_segments(False)

        # ★ 2026-12-13：修好的这段以前**永远带着** ``recovered: True`` + ``key: None``
        #   （那条记录是 ``Session.reconcile`` 从磁盘合成的）。而 ``Session.cached`` 对
        #   ``recovered`` 记录走宽松分支（session.py:1193-1227：只比长度、时间戳、渲染
        #   身份，**从不比提示词与种子**）—— 于是改词或换种子后续渲照样"命中"，把这段
        #   静默拼进成片，正是 2026-12-05 为磁盘恢复记录关掉的「静默错片」洞对修复段
        #   还开着。下面 1847-1852 早就懂得给**下游**段清 ``recovered``＋置空键，
        #   本段却漏了。
        #   现在按正常路径同一个函数重算键：两条路都用 ``storyboard.prepared_segment``
        #   造段（director.py:3848 与 :3982），提示词/长度/尾巴一字不差，所以键算得出
        #   来。``previous_key`` 只能取**上一条记录**的键 —— ``chain_state["key"]`` 在
        #   修复入口是 ``None``、跑起来之后是**最后一段**的键（director.py:3826-3831），
        #   拿它算必然对不上。
        #   误建的后果不对称：假失配 = 多烧一段（可见、安全），假命中 = 静默错片，
        #   所以这里宁缺毋滥 —— 输入凑不齐就让它判失效，绝不沿用旧值。
        _prev_key = (records[index - 1].get("key")
                     if index and isinstance(records[index - 1], dict) else None)
        _repaired_key = _segment_cache_key(
            settings, resolved, int(records[index].get("handoff") or 0),
            _prev_key, hard_cut)

        # 清掉旧 take 遗留的判决与条件标记，避免新修出的片子背着旧 take 的
        # exhausted/clean/copy/audio_handoff_stale 等状态进下次 resume。
        for _stale_key in (
            "wall", "recovered", "subtitle_qc", "qc", "subtitle_qc_copy",
            "seed_qc", "nan_reseed", "audio_handoff_stale", "reseeded",
            "hard_cut", "dialogue_qc", "dialogue_qc_reason",
        ):
            records[index].pop(_stale_key, None)
        # pin_ending 下盘上那条尾巴没动，tail_signature 仍描述它，必须保留；
        # 只有硬切把尾巴删掉了，统计量才跟着作废。
        if hard_cut:
            records[index].pop("tail_signature", None)

        records[index].update({
            "length": length,
            "seconds": round(length / float(FPS), 3),
            "seed": resolved["resolved_seed"],
            "prompt": resolved["prompt"],
            "repaired": True,
            "key": _repaired_key,
            "ending_pinned": end_anchor is not None,
            # ★ 2026-12-08：纯画面结尾锚 ⇒ 下一段开头的声音仍是被替换掉的那一版。
            #   拼接时据此点名（见 director 的 join 报告），免得成片里那道接缝跳了
            #   还要回去翻修复日志。
            **({"audio_handoff_stale": True} if end_anchor is not None else {}),
            # 这段现在是**当前这版渲染代码**的产物了，身份跟着写上新值；否则续渲会把
            # 刚修好的段判成"身份过期"再烧一遍（修复白做，2026-12-02）。
            "render": _render_identity(settings.get("vae")),
            # ★ 2026-09-30：``seed_override`` 非 0 ⇒ 这次修复是**换了种子**重渲的
            #   （由 director 的修复路径传入）。打标后 `_seed_diff_reason` 不再
            #   按种子对账，整链重跑时该段保持复用，修复不会白做。
            **({"reseeded": True} if seed_override else {}),
            **({"hard_cut": True} if hard_cut else {}),
            # 新画面的整段统计量（drift 对账拿的就是它）；尾锚统计量只在尾巴被
            # 重写时换。语音判决**只报告**：修复节点没有重渲循环，mismatch 不再
            # 触发第二次重烧（用户口径 2026-12-12）。
            "signature": session_mod.signature_to_record(_sig),
            **({"tail_signature": session_mod.signature_to_record(_tsig)}
               if _tsig is not None else {}),
            **({"dialogue_qc": _dlg_report.get("verdict") or "skipped"}
               if _dlg_report else {}),
            **({"dialogue_qc_reason": _dlg_reason} if _dlg_reason else {}),
        })
        sess.save(records, extra={k: v for k, v in manifest.items()
                                  if k not in ("version", "session", "segments")})

        last_index = len(records) - 1
        last_record = records[last_index]
        chain = {
            "session": sess.name,
            "dir": sess.dir,
            "segments": records,
            "sess_obj": sess,
            "index": last_index,
            "key": last_record.get("key"),
            "anchor": _session_anchor(sess, last_index, settings),
            "reference": (chain_state or {}).get("reference")
                         or session_mod.signature_from_record(records[0],
                                                              "tail_signature")
                         or session_mod.signature_from_record(records[0]),
            "reused": False,
            "since_unload": int((chain_state or {}).get("since_unload") or 0),
        }
        summary = _summarize(chain)
        log("%s", summary.replace("\n", " | "))
        return io.NodeOutput(VideoFromFile(target), chain, summary)


class MarqueeDirectorExtension(ComfyExtension):
    async def get_node_list(self):
        # Imported lazily: `director` pulls symbols back out of this module, so a
        # module-level import would be circular.
        from . import director
        from . import json_io_nodes
        from . import pack_nodes
        from . import refine_nodes
        from . import face_refine
        from . import translate_nodes
        from . import export_nodes
        # 注册表只保留 8 个职责正交、零重复的现役节点（3 个分组）：
        #   1 · 核心流程：H3ChainSettings / H3PromptPackParser / H3Director
        #   2 · 画质与剧本增强：H3Refine / H3FaceRefine / H3ScriptTranslate
        #   3 · 独立工具：H3StoryboardIO / H3Export
        # H3RenderSegment / H3RepairSegment 的类保留供 H3Director 内部调用，不注册。
        return [
            H3ChainSettingsNode,
        ] + director.register_with_extension(self) \
            + pack_nodes.register_with_extension(self) \
            + translate_nodes.register_with_extension(self) \
            + json_io_nodes.register_with_extension(self) \
            + refine_nodes.register_with_extension(self) \
            + face_refine.register_with_extension(self) \
            + export_nodes.register_with_extension(self)


# ---------------------------------------------------------------------------
# HTTP routes for the Director frontend panels (PACK module, reference-image
# classifier, shot timeline). Registered here because this module is imported
# as part of extension loading -- by then PromptServer.instance exists.
# A failure here must never take the nodes down with it: worst case the panels
# have no live data and everything else still renders.
# ---------------------------------------------------------------------------
try:
    from . import routes as _h3_routes

    _h3_routes.register()
except Exception as _exc:                                      # pragma: no cover
    try:
        from .core.log import log

        log("routes: not registered (%s)", _exc)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# 会话目录清理：只留分镜分段视频 + 完整拼接视频，中间产物在关 ComfyUI /
# 重启电脑后自动删掉（install() 里同时挂了 atexit、启动补清、定时巡检）。
# 同样是"失败也不能拖垮节点"。
# ---------------------------------------------------------------------------
try:
    from . import cleanup as _h3_cleanup

    _h3_cleanup.install()
except Exception as _exc:                                      # pragma: no cover
    try:
        from .core.log import log

        log("cleanup: not installed (%s)", _exc)
    except Exception:
        pass
