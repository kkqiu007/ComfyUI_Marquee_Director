# -*- coding: utf-8 -*-
"""二采精修（Refine）—— 借鉴 ComfyUI_MiniMaxH3_Director 的 ``refine`` 外接形态。

那个包把后处理做成**可选外接节点**：导演台留一个 ``refine`` 口，不接就是原来
的单次采样，接了才多跑一遍。这里照搬同一条契约——``H3 二采精修`` 节点把二采配置
打包成一个 ``H3_REFINE`` 对象，接到 ``H3Director`` 的 ``refine`` 口；不接时
``settings`` 里根本没有 ``refine`` 键，``engine.render_segment`` 的分支进不去，
行为与加这个功能之前**逐字节相同**。

没有抄它的实现，只抄了契约。原因：它的 refine 与自己的 ``plan``/``seg`` 体系、
``h3_motion_context`` 关键帧重钉、RTX VSR / 3D latent 放大权重深度耦合，那些
依赖这台机器上没有（``models/latent_upscale_models/`` 里没有 3D 权重、
``nvidia-vfx`` 没装），搬过来是搬一堆跑不了的分支。所以这里只落地**同分辨率
二采**这一条不需要任何外部权重、可以在本机验证的路径。

二采在链条里的位置是这半个功能里唯一需要想清楚的事：

    一采 →【二采】→ latent_tail / latent_signature / VAE 解码

二采必须排在**切尾巴和解码之前**。段间锚点是从采样结果里切出去的，如果继续从
一采结果里切，下一段开头钉住的就是一采画质的帧，而成片里前一段是二采画质——
接缝处会有一记画质跳变，正好毁掉这个包唯一存在的理由。放在解码之前，尾巴、
漂移签名、成片三者天然都来自同一份（二采后的）latent，不需要额外对齐。

段首锁不用重建：一采的 ``positive`` 里带着 ``minimax_keyframes``（上一段尾帧的
钉子），二采复用同一个 ``positive``，所以精修过程中接缝那一段仍被引导锁住，
不会把钉死的开头画飘。这也是 MiniMaxH3_Director ``keep_existing_keyframes``
的同一个决定。
"""

from __future__ import annotations

import comfy.samplers
from comfy_api.latest import io

from .core.refine_spec import (
    REFINE_FOLLOW_SAMPLER,
    REFINE_MODE_POST,
    REFINE_MODE_SELFLIFT,
    REFINE_MODES,
    REFINE_SEED_FOLLOW,
    REFINE_SEED_MODES,
    SELFLIFT_DEFAULT_SCALE,
    SELFLIFT_DEFAULT_STEP,
    SELFLIFT_TILING_AUTO,
    SELFLIFT_TILING_MODES,
)
from .nodes import CATEGORY

# 二采配置的载体。Director 的 ``refine`` 口与这个节点的输出口是同一类型。
H3Refine = io.Custom("H3_REFINE")

# 二采次数上限。refine 是**整段重采**，每段每次都要走一遍 UNET，设成 unbounded
# 只会让人误触一次跑一晚上。精修超过 3 次的收益也已经很小。
MAX_REFINE_PASSES = 8

_SIGMAS_TOOLTIP = (
    "二采噪声表。接 BasicScheduler（denoise 调小，如 0.35~0.5）或 ManualSigmas。\n\n"
    "必须带 denoise<1：二采是「在已有画面上再降一次噪」，不是从头生成。接了 "
    "denoise=1 的表等于把一采结果当纯噪声重画一遍，画面会整体偏移、段间直接跳。\n\n"
    "BasicScheduler 的 model 口请接**二采用的那套模型**（接了 refine_model 就接它，"
    "没接就接 H3 链路设置 的 model），H3 的 SigmaShift 由模型那侧带上。\n\n"
    "不接这个口 = 关闭二采（即便节点已接到 Director）。"
)

_MODEL_TOOLTIP = (
    "二采用的 UNET。不接则用 H3 链路设置 的主模型。\n\n"
    "典型用法：一采挂 Turbo LoRA（步数少、构图快），二采换成不带 LoRA 的原模型或"
    "另一套，用细节换回速度。换模型会进缓存键，相关段会重渲。\n\n"
    "MODEL only——H3 的 LoRA 都在扩散侧，把它塞进 Qwen3-VL 文本编码器不是它被"
    "训练过的用法。"
)

_PASSES_TOOLTIP = (
    "精修遍数。每一遍都用上面同一张噪声表再采一次，画面逐级收敛。\n\n"
    "1 就够用；2~3 在细节上还能看出来，再往上基本是白烧显卡。每段每遍都是完整"
    "的一次 UNET 前向，8 段 × 3 遍 = 24 次采样。"
)

_SAMPLER_TOOLTIP = (
    "二采采样器。「%s」= 跟一采用同一个（H3 链路设置 的 sampler 口）。\n\n"
    "官方 H3 模板一采用 res_multistep；二采常用 euler，收敛更稳。\n\n"
    "跟随一采时改上游采样器会连带改二采，且会进缓存键触发重渲 —— 这是对的，"
    "采样器变了产物本来就变了。"
    % REFINE_FOLLOW_SAMPLER
)

_SEED_TOOLTIP = (
    "二采噪声的种子从哪来。\n\n"
    "「跟随一采」= 与本段一采同种子：两次采样落在同一条噪声轨迹上，二采是在"
    "一采的结果上继续收敛，画面最稳，也是默认。\n"
    "「一采+1」= 与本段错开一号：想让二采真正引入一点新变化时用。\n"
    "「独立种子」= 完全用下面那个 seed，与一采无关。\n\n"
    "种子进缓存键，改了会重渲这一段。"
)

_CLEAR_VRAM_TOOLTIP = (
    "一采结束后、二采开始前卸载模型并清空显存缓存。默认关。\n\n"
    "同一段里一采的 UNET 还驻留着，二采紧接着就开始 —— 一旦接了「二采模型」"
    "（另一套 UNET），两套模型会同时占着显存，8GB 卡上峰值就在这里。勾上能把"
    "一采那套先卸掉，峰值降下来。\n\n"
    "代价是每段多一次模型加载。本包实测加载就是 8GB 机器上的大头，所以默认关；"
    "显存够、或者一采/二采确实是两套不同 UNET 时才值得勾。\n\n"
    "不进缓存键：这是显存策略，不改变画面 —— 勾与不勾产出的段应当逐像素相同。"
)


CATEGORY_ENHANCE = "ComfyUI_Marquee_Director/2 · 画质与剧本增强"


class H3RefineNode(io.ComfyNode):
    """Pack a second-sample pass. Wire ``refine`` into ``H3Director``'s ``refine``."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3Refine",
            display_name="H3 二采精修（二次采样提画质）",
            category=CATEGORY_ENHANCE,
            description=(
                "Optional second sample pass for H3Director. Connect "
                "`sigmas` (a denoise<1 schedule) and wire `refine` into the "
                "H3Director `refine` input; every segment is then sampled once "
                "more before it is decoded, its handoff tail is cut, and the "
                "cut is joined. Unwired (or wired without `sigmas`) H3Director "
                "behaves exactly as before: one sample per segment.\n\n"
                "The second pass reuses the first pass' conditioning, so the "
                "pinned seam at a segment's head stays locked while the rest of "
                "the shot is refined. Because the pass runs before the tail is "
                "cut, the next segment anchors on refined frames -- not on "
                "first-pass ones -- so no quality step appears at a join."
            ),
            inputs=[
                io.Sigmas.Input("sigmas", optional=True, tooltip=_SIGMAS_TOOLTIP),
                io.Model.Input("refine_model", display_name="二采模型",
                               optional=True, tooltip=_MODEL_TOOLTIP),
                io.Int.Input("passes", display_name="精修遍数", default=1,
                             min=1, max=MAX_REFINE_PASSES, step=1,
                             tooltip=_PASSES_TOOLTIP),
                io.Combo.Input(
                    "sampler", display_name="采样器",
                    options=[REFINE_FOLLOW_SAMPLER]
                            + list(comfy.samplers.KSampler.SAMPLERS),
                    default=REFINE_FOLLOW_SAMPLER, tooltip=_SAMPLER_TOOLTIP),
                io.Combo.Input("seed_mode", display_name="种子来源",
                               options=list(REFINE_SEED_MODES),
                               default=REFINE_SEED_FOLLOW,
                               tooltip=_SEED_TOOLTIP),
                io.Int.Input(
                    "refine_seed", display_name="二采种子", default=0, min=0,
                    max=0xffffffffffffffff, advanced=True,
                    tooltip="仅「种子来源 = 独立种子」时生效。"),
                # ★ 追加在**末尾**：widget 顺序即 widgets_values 的对齐顺序，
                #   插在中间会让已存工作流的控件整体错位。默认 False = 旧行为。
                io.Boolean.Input(
                    "clear_vram", display_name="二采前清显存", default=False,
                    advanced=True, tooltip=_CLEAR_VRAM_TOOLTIP),
                io.LatentUpscaleModel.Input(
                    "latent_upscale_model", display_name="潜空间放大模型",
                    optional=True,
                    tooltip="接 ComfyUI v0.50 原生 LatentUpscaleModelLoader 载入的 MiniMax H3 3D 潜空间放大权重；"
                            "与下面的放大宽/高配合，先低分一采再 3D 潜空间放大（可纯放大或接 sigmas 二采精修）。"),
                io.Int.Input(
                    "upscale_width", display_name="放大宽度（0=不放大）", default=0,
                    min=0, max=16384, step=32, optional=True, advanced=True,
                    tooltip="3D 潜空间放大目标宽度（须为 32 的倍数）；0 = 不放大。"),
                io.Int.Input(
                    "upscale_height", display_name="放大高度（0=不放大）", default=0,
                    min=0, max=16384, step=32, optional=True, advanced=True,
                    tooltip="3D 潜空间放大目标高度（须为 32 的倍数）；0 = 不放大。"),
                # SelfLift 渐进分辨率采样参数严格追加在末尾，保持既有 widgets_values 位置零错位。
                io.Combo.Input(
                    "refine_mode", display_name="放大/精修模式",
                    options=list(REFINE_MODES), default=REFINE_MODE_POST,
                    optional=True, advanced=True,
                    tooltip="post_refine = 一采完再放大/二采（默认，100% 兼容旧图）；"
                            "selflift = 在单次 N 步内完成「低分前 K 步 → 3D 潜空间 Lift → 高分后 N-K 步」，总 NFE 不变。"),
                io.Float.Input(
                    "selflift_lowres_scale", display_name="SelfLift 低分比例",
                    default=SELFLIFT_DEFAULT_SCALE, min=0.35, max=0.95, step=0.025,
                    optional=True, advanced=True,
                    tooltip="低分前缀相对目标分辨率的缩放比例（自动吸附 32px 网格，如 1024×576 × 0.625 → 640×352）。"),
                io.Int.Input(
                    "selflift_transition_step", display_name="SelfLift 低分步数",
                    default=SELFLIFT_DEFAULT_STEP, min=1, max=100, step=1,
                    optional=True, advanced=True,
                    tooltip="在低分辨率执行的步数（DMAD 8 步推荐 6 步低分 + 2 步高分；运行期自动钳位到 [1, N-1]）。"),
                io.Combo.Input(
                    "selflift_highres_tiling", display_name="SelfLift 高分分块",
                    options=list(SELFLIFT_TILING_MODES), default=SELFLIFT_TILING_AUTO,
                    optional=True, advanced=True,
                    tooltip="auto = 高分 token ≤54k 全图直跑，>54k（如 1280×704 12s）自动分块避开 8GB 换页墙；"
                            "off = 强制全图；on = 强制至少 2 分块。"),
            ],
            outputs=[H3Refine.Output(display_name="refine")],
        )

    @classmethod
    def execute(cls, passes=1, sampler=REFINE_FOLLOW_SAMPLER,
                seed_mode=REFINE_SEED_FOLLOW, refine_seed=0, sigmas=None,
                refine_model=None, clear_vram=False,
                latent_upscale_model=None, upscale_width=0,
                upscale_height=0, refine_mode=REFINE_MODE_POST,
                selflift_lowres_scale=SELFLIFT_DEFAULT_SCALE,
                selflift_transition_step=SELFLIFT_DEFAULT_STEP,
                selflift_highres_tiling=SELFLIFT_TILING_AUTO) -> io.NodeOutput:
        out = {
            "sigmas": sigmas,
            "model": refine_model,
            "passes": max(1, int(passes or 1)),
            # None = 跟随一采。存字符串名字而不是 sampler 对象：对象是每次运行
            # 新建的，repr 带内存地址，直接进缓存键会让缓存永远不命中。
            "sampler": None if sampler == REFINE_FOLLOW_SAMPLER else sampler,
            "seed_mode": seed_mode,
            "seed": int(refine_seed or 0),
            # 显存策略，不是渲染参数 —— session.segment_key 逐项枚举 refine 字段，
            # 没有这一项，所以勾/不勾不会让已渲段失效。
            "clear_vram": bool(clear_vram),
        }
        uw = int(upscale_width or 0)
        uh = int(upscale_height or 0)
        if refine_mode == REFINE_MODE_SELFLIFT:
            if latent_upscale_model is None:
                raise ValueError(
                    "SelfLift 模式需要接入 latent_upscale_model —— 请用原生 "
                    "LatentUpscaleModelLoader 载入 minimax_h3_latent_upscaler_3d_v1_bf16.safetensors。")
            if uw > 0 or uh > 0:
                if uw <= 0 or uh <= 0 or uw % 32 or uh % 32:
                    raise ValueError(
                        "H3Refine 放大尺寸必须是正数且为 32 的倍数（当前 %dx%d）—— "
                        "H3 的 VAE 先 ÷16 再 2×2 patchify。" % (uw, uh))
            out["latent_upscale_model"] = latent_upscale_model
            out["upscale_width"] = uw
            out["upscale_height"] = uh
            out["refine_mode"] = REFINE_MODE_SELFLIFT
            out["selflift_lowres_scale"] = float(selflift_lowres_scale)
            out["selflift_transition_step"] = int(selflift_transition_step)
            out["selflift_highres_tiling"] = str(selflift_highres_tiling)
        elif latent_upscale_model is not None and uw > 0 and uh > 0:
            if uw % 32 or uh % 32:
                raise ValueError(
                    "H3Refine 放大尺寸必须是 32 的倍数（当前 %dx%d）—— "
                    "H3 的 VAE 先 ÷16 再 2×2 patchify。" % (uw, uh))
            out["latent_upscale_model"] = latent_upscale_model
            out["upscale_width"] = uw
            out["upscale_height"] = uh
        return io.NodeOutput(out)


def register_with_extension(ext):
    """Return node classes for MarqueeDirectorExtension.get_node_list()."""
    return [H3RefineNode]
