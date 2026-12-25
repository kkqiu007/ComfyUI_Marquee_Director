"""Rendering one segment.

The whole seamless-join trick lives in ``render_segment``: the previous segment's
tail is anchored at frame 0 as a ``minimax_keyframes`` entry, so the new video
*opens on those exact frames* rather than being asked to imagine a plausible
continuation.

Why not ``ref_videos``? Because that is reference conditioning. H3 is trained to
continue from it, but it reconstructs the continuation instead of copying it: the
framing and the light carry over, the head pose pops. Measured against the source
clip, ``ref_videos`` joins land at about 17 dB PSNR -- the number you get for
unrelated imagery. A keyframe pins the clip instead: about 30 dB, and it costs no
sequence length, because it writes into frames the latent already has.

Two ways to build that keyframe, and the difference is the point of ``handoff_mode``:

``latent``  slice the tail straight out of the previous segment's *sampled* latent
            and pin it. No VAE anywhere in the handoff. This is the model's own
            representation of its own ending, so the anchor is exact by
            construction, and it saves a 39-frame VAE encode per segment.
``pixel``   what this pack did first: decode, write an mp4, read it back, and let
            ``MiniMaxH3AddGuide`` VAE-encode it again. Kept because it is the only
            path that survives a resolution change mid-session, and because a
            session rendered before latent tails existed has nothing else to
            resume from.
"""

import math
import os
import sys

import comfy.model_management
import node_helpers
import torch
import torch.nn.functional as functional
from comfy.ldm.minimax import vae as minimax_vae
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_custom_sampler import (
    Guider_Basic,
    Noise_RandomNoise,
    SamplerCustomAdvanced,
)

from .core.grid import (
    FPS,
    audio_latent_frames,
)
from .h3.core_nodes import (
    FRAME_RESCALE,
    MiniMaxH3AddGuide,
    MiniMaxH3LatentUpscaleWithModel,
    MiniMaxH3ReferenceToVideo,
    video_latent_t,
)
from .core.refine_spec import (
    REFINE_SEED_FOLLOW,
    REFINE_SEED_INDEPENDENT,
    REFINE_SEED_OFFSET,
)
from .h3.probe import assert_clip_guides_supported
from .h3.vram import (
    clear_prefetch_queues,
    commit_axis_is_binding,
    evict_dead_loaded_models,
    free_commit_bytes,
    free_ram_bytes,
    headroom_bytes,
    memory_readout,
    pin_bookkeeping,
    reclaim_ram,
)
from .core.env import env_float, env_int
from .core.log import log
from .h3.tensors import slice_audio

# 延迟到模块尾部导入：face_refine 在模块层要建 comfy_api 的节点类，而本模块
# 又被 nodes.py 在模块层导入。放在这里能确保 comfy_extras 与本包的 h3 层都已就绪。
from .face_refine import apply_face_refine  # noqa: E402  (见上)
from . import teacache as teacache_mod  # noqa: E402  (TeaCache 时间步缓存)
from . import stepclock as stepclock_mod  # noqa: E402  (段内去噪墙钟：每步真实秒数)
from . import sparse_guard as sparse_guard_mod  # noqa: E402  (稠密判据去 GPU 同步)
from . import session as session_mod  # noqa: E402  (digest for per-run ref VAE cache)
# 只借它的**测量**函数（noise_bursts / noise_burst_note）做音频质检，不碰母带链。
# video_io 本来就在模块层硬依赖 audio_master，这里不多引一个新依赖。
from . import audio_master as audio_master_mod  # noqa: E402  (见上)


def _reference_conditioning(settings, segment):
    """Hand the segment's references to the core ref2va node in tag order.

    Only ``ref_images`` / ``ref_videos`` / ``ref_audios`` reach the tokenizer, and
    the tags are numbered 1-based per type in wiring order: the first image is
    ``<Picture 1>``, the second ``<Picture 2>``, and so on. That is why the segment
    node keeps its inputs in ordinal order -- the prompt's tag numbers are the
    socket numbers.
    """
    ref_images = {"ref_image_%d" % i: t for i, t in enumerate(segment["images"])}
    # ★ 视频与原声必须按**槽号**配对，不能各压一次各数一遍（2026-12-02 自查）：
    #   核心 ref2va 是拿键的后缀去找配方的
    #   （nodes_minimax_h3.py:335 ``ref_video_audios.get("ref_video_audio_" + 后缀)``），
    #   而旧写法对两只口分别 ``enumerate`` —— 只接 video_2 + 它的原声 video_audio_2
    #   时，压出来的键是 ``ref_video_0`` / ``ref_video_audio_0``，看着对上了；可一旦
    #   第 1 条视频没原声、第 2 条有，压实后原声就挂到了**第一条**视频上，
    #   整片的参考音频静默错一位。``segment["videos"]`` 本来就是 ``(槽号, 值)``，
    #   直接把槽号写进键名，配对就与核心的后缀约定严格一致。
    ref_videos = {"ref_video_%d" % slot: t for slot, t in segment["videos"]}
    ref_video_audios = {"ref_video_audio_%d" % slot: a
                        for slot, a in segment["video_audios"]}
    ref_audios = {"ref_audio_%d" % i: a for i, a in enumerate(segment["audios"])}

    positive, latent = MiniMaxH3ReferenceToVideo.execute(
        clip=settings["clip"],
        vae=settings["vae"],
        audio_vae=settings["audio_vae"],
        prompt=segment["prompt"],
        width=settings["width"],
        height=settings["height"],
        length=segment["length"],
        ref_image_size=settings["ref_image_size"],
        ref_images=ref_images or None,
        ref_videos=ref_videos or None,
        ref_video_audios=ref_video_audios or None,
        ref_audios=ref_audios or None,
    )
    # ★ 参考锚定强度（导演节点「参考锚定强度」；不填 = 不写这个键 = 核心 0.999）。
    #   零 token：参考图的数量与尺寸都不变，变的只是这些行掺多少噪声、被标成哪个
    #   timestep（comfy/ldm/minimax/model.py:570 ``r = a*r + (1-a)*noise``）。
    aug = settings.get("visual_cond_aug")
    if aug is not None:
        positive = node_helpers.conditioning_set_values(
            positive, {"minimax_visual_cond_noise_aug": float(aug)})
    aud_aug = settings.get("audio_cond_aug")
    if aud_aug is not None:
        positive = node_helpers.conditioning_set_values(
            positive, {"minimax_audio_cond_noise_aug": float(aud_aug)})
    return positive, latent


def _env_audio_cond_aug():
    """Read optional MARQUEE_AUDIO_COND_AUG in [0.0, 1.0]; empty/invalid -> None."""
    raw = os.environ.get("MARQUEE_AUDIO_COND_AUG", "").strip()
    if not raw:
        return None
    try:
        return min(max(float(raw), 0.0), 1.0)
    except (TypeError, ValueError):
        return None


def _ensure_audio_feather_compat():
    """Lazily enable installed ComfyUI-MiniMax-H3-Audio-Guide-Feather runtime hook."""
    cached = sys.modules.get("marquee_ext_audio_guide_feather_compat")
    if cached is not None:
        fn = getattr(cached, "ensure_h3_audio_feather_compat", None)
        if callable(fn):
            fn()
            return True
    for mod_name, mod in list(sys.modules.items()):
        if mod_name.endswith(".compat") and "Audio-Guide-Feather" in mod_name:
            fn = getattr(mod, "ensure_h3_audio_feather_compat", None)
            if callable(fn):
                fn()
                return True
    try:
        custom_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        compat_path = os.path.join(
            custom_root, "ComfyUI-MiniMax-H3-Audio-Guide-Feather", "compat.py")
        if os.path.isfile(compat_path):
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "marquee_ext_audio_guide_feather_compat", compat_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["marquee_ext_audio_guide_feather_compat"] = mod
                spec.loader.exec_module(mod)
                fn = getattr(mod, "ensure_h3_audio_feather_compat", None)
                if callable(fn):
                    fn()
                    return True
    except Exception:
        pass
    return False


def _patcher_of(holder):
    """返回 holder 对应的 ModelPatcher：CLIP/VAE 挂在 ``.patcher``，DiT 本身即 patcher。"""
    if holder is None:
        return None
    if (callable(getattr(holder, "partially_unload_ram", None))
            or callable(getattr(holder, "partially_unload", None))):
        return holder
    return getattr(holder, "patcher", None)


def _release_patcher_ram(holder):
    patcher = _patcher_of(holder)
    fn = getattr(patcher, "partially_unload_ram", None)
    if fn is None:
        return 0
    sync_fn = getattr(comfy.model_management, "sync_all_offload_streams", None)
    if callable(sync_fn):
        try:
            sync_fn()
        except Exception:
            pass
    return int(fn(1 << 40) or 0)


def _release_patcher_vram(holder):
    patcher = _patcher_of(holder)
    fn = getattr(patcher, "partially_unload", None)
    if fn is None:
        return 0
    load_dev = getattr(patcher, "load_device", None)
    if load_dev is not None and getattr(load_dev, "type", None) == "cpu":
        return 0
    sync_fn = getattr(comfy.model_management, "sync_all_offload_streams", None)
    if callable(sync_fn):
        try:
            sync_fn()
        except Exception:
            pass
    offload = getattr(patcher, "offload_device", None)
    return int(fn(offload, 1 << 40) or 0)


def _clear_stream_cast_buffers():
    """清理 ComfyUI v0.50 只增不减的 offload 流 cast 缓冲，不动 dynamic_pins。"""
    mm = comfy.model_management
    scb = getattr(mm, "STREAM_CAST_BUFFERS", None)
    sacb = getattr(mm, "STREAM_AIMDO_CAST_BUFFERS", None)
    if not isinstance(scb, dict) and not isinstance(sacb, dict):
        return 0
    streams = set()
    if isinstance(scb, dict):
        streams.update(scb.keys())
    if isinstance(sacb, dict):
        streams.update(sacb.keys())
    if not streams:
        return 0

    for stream in streams:
        if stream is not None and callable(getattr(stream, "synchronize", None)):
            try:
                stream.synchronize()
            except Exception:
                pass
    sync_offload = getattr(mm, "sync_all_offload_streams", None)
    if callable(sync_offload):
        try:
            sync_offload()
        except Exception:
            pass
    sync_all = getattr(mm, "synchronize", None)
    if callable(sync_all):
        try:
            sync_all()
        except Exception:
            pass

    freed = 0
    if isinstance(scb, dict):
        for buf in scb.values():
            try:
                nb = getattr(buf, "nbytes", None)
                if nb is not None:
                    freed += max(0, int(nb))
                else:
                    freed += max(0, int(buf.numel() * buf.element_size()))
            except Exception:
                pass
        scb.clear()
    if isinstance(sacb, dict):
        for buf in sacb.values():
            try:
                size_fn = getattr(buf, "size", None)
                if callable(size_fn):
                    freed += max(0, int(size_fn() or 0))
            except Exception:
                pass
        sacb.clear()

    if hasattr(mm, "LARGEST_CASTED_WEIGHT"):
        mm.LARGEST_CASTED_WEIGHT = (None, 0)
    if hasattr(mm, "LARGEST_AIMDO_CASTED_WEIGHT"):
        mm.LARGEST_AIMDO_CASTED_WEIGHT = (None, 0)
    return int(freed)


def _release_stage_vram(holders, stage_label):
    """阶段切换时释放指定动态模型的 GPU 显存残留与 offload 流缓冲。"""
    if not env_int("MARQUEE_RELEASE_STAGE_VRAM", 1, 0, 1):
        return 0
    seen = set()
    model_freed = 0
    for holder in holders:
        patcher = _patcher_of(holder)
        if patcher is None:
            continue
        pid = id(patcher)
        if pid in seen:
            continue
        seen.add(pid)
        try:
            model_freed += max(0, _release_patcher_vram(patcher))
        except Exception as exc:
            log("⚠ 显存清场（%s）失败（%s: %s）", stage_label, type(exc).__name__, exc)
    cast_freed = 0
    try:
        cast_freed = max(0, int(_clear_stream_cast_buffers() or 0))
    except Exception as exc:
        log("⚠ 流缓冲清场（%s）失败（%s: %s）", stage_label, type(exc).__name__, exc)
    total = model_freed + cast_freed
    if total > 0:
        try:
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass
        if model_freed > 0 and cast_freed > 0:
            log("显存清场（%s）：释放残留显存 %.0f MB（模型 %.0f + 流缓冲 %.0f；MARQUEE_RELEASE_STAGE_VRAM=0 可关）",
                stage_label, total / 2 ** 20, model_freed / 2 ** 20, cast_freed / 2 ** 20)
        else:
            log("显存清场（%s）：释放残留显存 %.0f MB（MARQUEE_RELEASE_STAGE_VRAM=0 可关）",
                stage_label, total / 2 ** 20)
    return total


def _release_dit_pin_before_te(settings):
    """在 TE（15 GB）上场前，按内存/pin 压力释放常驻 DiT 的 pinned RAM。

    第 2 段起 ``unload_every=0`` 会让 DiT 仍占满 12.7 GB pinned 预算；此时 TE
    进来会把 DiT 的注册页卸载却留着 hostbuf 物理页，同时把可用物理内存压到 4~5 GB，
    导致 DiT 后续单步从 46s 退化到 124s（慢 2.7 倍）。这里只释放 pinned RAM，
    绝不调 ``unload_all_models()`` 或 ``cleanup_models()``，模型对象与 LoRA 补丁原样保留。
    """
    raw_mode = str(os.environ.get("MARQUEE_RELEASE_DIT_PIN_BEFORE_TE", "auto")).strip().lower()
    if raw_mode in ("0", "off", "false", "no"):
        return 0
    model = (settings or {}).get("model")
    patcher = _patcher_of(model)
    if patcher is None:
        return 0
    dit_ram = 0
    for attr in ("pinned_memory_size", "loaded_ram_size"):
        fn = getattr(patcher, attr, None)
        if callable(fn):
            try:
                dit_ram = max(dit_ram, int(fn() or 0))
            except Exception:
                pass
    if dit_ram <= 0:
        return 0
    if raw_mode not in ("1", "on", "true", "yes"):
        avail_phys = free_ram_bytes()
        low_phys = avail_phys is not None and avail_phys < 18 * 2 ** 30
        pb = pin_bookkeeping()
        max_pin = pb.get("max_pin")
        total_pinned = pb.get("total_pinned")
        high_pin = (isinstance(max_pin, (int, float)) and max_pin > 0
                    and isinstance(total_pinned, (int, float))
                    and total_pinned >= 0.7 * max_pin)
        if not (low_phys or high_pin):
            return 0
    try:
        freed = _release_patcher_ram(model)
    except Exception as exc:
        log("⚠ 文本编码前释放 DiT pinned 内存失败（%s: %s）",
            type(exc).__name__, exc)
        return 0
    if freed > 0:
        log("文本编码前：先放掉常驻 DiT 的 %.1f GB pinned 主机内存"
            "（为 TE 腾出预算，避免第 2 段起争抢换页；"
            "MARQUEE_RELEASE_DIT_PIN_BEFORE_TE=0 可关）；%s",
            freed / 2 ** 30, memory_readout() or "内存读数取不到")
    return freed


def _cached_reference_conditioning(settings, segment):
    """Per-run ref image VAE encode cache wrapper around ``_reference_conditioning``.

    The cache dict lives only on ``settings["_ref_vae_cache"]`` for a single
    ``H3Director.execute`` call and is cleared once the segment loop finishes.
    """
    if settings.get("audio_cond_aug") is None:
        env_aud_aug = _env_audio_cond_aug()
        if env_aud_aug is not None:
            settings = dict(settings, audio_cond_aug=env_aud_aug)
    cache = settings.get("_ref_vae_cache")
    images = segment.get("images") or []
    vae = settings.get("vae")
    if (not env_int("MARQUEE_CACHE_REF_VAE", 1, 0, 1)
            or not isinstance(cache, dict)
            or not images
            or bool(segment.get("videos"))
            or vae is None
            or not callable(getattr(vae, "encode", None))):
        return _reference_conditioning(settings, segment)

    try:
        from comfy_extras.nodes_minimax_h3 import (
            CANVAS_MULTIPLE,
            REF_IMAGE_SHORT_EDGE,
            _resize,
        )
    except Exception:
        return _reference_conditioning(settings, segment)

    width, height = int(settings["width"]), int(settings["height"])
    ref_size = settings.get("ref_image_size", "match")
    image_blocks = []
    hits = 0
    misses = 0

    for img in images:
        if not torch.is_tensor(img) or img.ndim < 3:
            return _reference_conditioning(settings, segment)
        h, w = int(img.shape[1]), int(img.shape[2])
        if h <= 0 or w <= 0:
            return _reference_conditioning(settings, segment)
        if ref_size == "match":
            scale = min(1.0, math.sqrt((width * height) / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        ckey = (id(vae), width, height, ref_size, tuple(img.shape),
                session_mod.digest(img[:1]))
        if ckey in cache:
            z = cache[ckey]
            hits += 1
        else:
            resized = _resize(img[:1], tw, th, "disabled")
            z = vae.encode(resized)
            if len(cache) >= 32:
                cache.pop(next(iter(cache)))
            cache[ckey] = z
            misses += 1
        image_blocks.append({
            "kind": "image",
            "latent_h": th // 16,
            "latent_w": tw // 16,
            "latent": z,
        })

    if hits > 0:
        log("参考图 VAE 缓存：复用 %d 张、新编 %d 张（跳过重复 VideoVAE 挂载）",
            hits, misses)

    # 分离 DiT VAE 高清参考与 Qwen3-VL 语义参考分辨率：
    # comfy/text_encoders/minimax.py 默认 max_pixels=12845056，大图直喂 32B VLM 会让
    # 每段 TE 预填充从 ~1 分钟暴涨到 8.5~9 分钟；DiT 已经拿到上方按 ref_size 独立编码
    # 的高清 minimax_refs VAE latent，TE 默认走 "match" 即可显著提速且不损画质。
    te_mode = str(os.environ.get("MARQUEE_TE_REF_SIZE", "match")).strip().lower()
    te_settings = dict(settings, vae=None)
    if te_mode == "match" and ref_size != "match":
        te_settings["ref_image_size"] = "match"
        log("参考图语义编码：TE 走 match（避免 32B VLM 大图预填充耗时 8+ 分钟），"
            "DiT VAE 仍保持 %s 高清（MARQUEE_TE_REF_SIZE=same 可切回同尺寸）", ref_size)
    elif te_mode in ("max",):
        te_settings["ref_image_size"] = "max"

    positive, latent = _reference_conditioning(te_settings, segment)
    existing = (
        list(positive[0][1].get("minimax_refs", []))
        if (positive and len(positive[0]) > 1 and isinstance(positive[0][1], dict))
        else []
    )
    positive = node_helpers.conditioning_set_values(
        positive, {"minimax_refs": image_blocks + existing})
    return positive, latent


class _LatentNonFiniteError(RuntimeError):
    """采样出的 latent 含 NaN/Inf —— 可换种子重试，不该直接毁掉整条链。"""


# 单个 latent 元素的合理上界。实测正常段整段 |x| < 12（24 通道）；爆掉的 token
# 是 1e28~1e30，两者隔着二十多个数量级，所以阈值取多少都不敏感。
LATENT_SPIKE_LIMIT = 60.0
# 允许「就地修」的孤立尖峰上限，以 token（一个 t,h,w 位置）计。超过这个规模
# 说明是整段数值崩坏，换种子重采才对，硬修只会得到一片糊。
LATENT_SPIKE_MAX_TOKENS = 64
# 音频 latent 的「正常」量级上界。实测 4 段尾巴锚点（各 1×32×2×65）absmax 2.03~2.48、
# p99.9 2.0~2.4 —— 正常音频 latent 离 8 还差得远，越过 8 只可能是数值异常。
# 与 LATENT_SPIKE_LIMIT 分开取：视频正常量级 ~4.4，音频 ~2.4，共用一个 60 的阈值
# 等于对音频放行 25 倍的尖峰。
AUDIO_LATENT_WATCH = 8.0


def audio_latent_report(samples, label="", watch=AUDIO_LATENT_WATCH):
    """只读：报出音频 latent 的量级，用来判断「爆音是不是 latent 尖峰解出来的」。

    2026-12-04 实测（864×480 那条成片，52.6 s）：成片里有 29 处 20~45 ms 的高频
    满幅噪声爆，最典型的一处 8~12 kHz 占窗口能量 76%、64 个样本里 39 次符号翻转。
    ★ 口径修正（2026-12-05）：这类爆的能量压在 **8~12 kHz**，不在奈奎斯特邻域
    （五段成片 8 处命中重测：命中窗的 >12 kHz 只有 1--32%、>14 kHz ≤3%），所以旧注释里的
    「近奈奎斯特」是名字写错了 —— 反镜像低通对它无效，别再照那个词去加滤波器。
    限幅器的瞬降增益、join 的二次母带、AAC 编码都被逐一排除（见
    ``docs/selfcheck-2026-12-03-v26.md`` §15），剩下的假设只有这一个：音频 latent 里有
    **有限但过大**的 token，被音频 VAE 解成噪声爆 —— 视频侧 2026-12-02 就是这么病的，
    而 ``_repair_latent_spikes`` 只修视频流，音频流原样放行。

    所以这里**只报数、不改数**：正常就报「正常」并给出 absmax（下一轮据此校准阈值），
    越界就给出量级、元素数、token 数和最坏位置。修不修、怎么修，等真实量级出来再定
    —— 视频那次也是先量到 1e28 才敢动手的，凭空给音频加修复只会把好声音改坏。

    返回一行字；拿不到音频流就返回空串，调用方照「没测」处理。
    """
    try:
        _, audio = _av_streams(samples)
    except Exception:
        return ""
    if not torch.is_tensor(audio) or audio.numel() == 0:
        return ""
    a = audio.detach().float()
    finite = torch.isfinite(a)
    n_nonfinite = int((~finite).sum())
    over = (~finite) | (a.abs() > float(watch))
    absmax = float(a[finite].abs().max()) if bool(finite.any()) else 0.0
    if not bool(over.any()):
        return ("%s音频 latent 正常：absmax %.3f，%d 个元素，无越界（阈值 %g）"
                % (label, absmax, a.numel(), watch))
    # token = 一个 (h, t) 位置的全部通道，与视频侧同一口径（实测视频是 24 通道一起爆）
    token_bad = over.any(dim=1)
    positions = token_bad.nonzero().tolist()[:8]
    where = ", ".join("h%d/t%d" % (p[-2], p[-1]) if len(p) >= 2 else str(p)
                      for p in positions)
    return ("%s音频 latent 越界：%d 个 token / %d 个元素（其中 %d 个非有限），"
            "absmax %.3g，阈值 %g，位置 %s"
            % (label, int(token_bad.sum()), int(over.sum()), n_nonfinite,
               absmax, watch, where))


def _sampler_label(settings):
    """返回实际一采配置（采样器 + 真实 forward 步数），供事前/事后诊断共用。

    ★ 这个函数必须**自足**：包里有几个离线测试按 AST 把 `_sampler_label` 单独抠出来
      执行（``tests/test_v03_teacache_steps.py`` 等），它一旦去调别的模块级函数，
      那些测试就会变成 NameError 而不是断言失败。采样器名字的取法因此留在本函数
      内部，需要单独拿到名字时走 :func:`_sampler_name`（从本函数的输出里取）。
    """
    sampler = (settings or {}).get("sampler")
    fn = getattr(sampler, "sampler_function", None)
    implementation = fn if fn is not None else type(sampler)
    name = (getattr(implementation, "__name__", None)
            or getattr(implementation, "__qualname__", None)
            or type(implementation).__name__)
    if name.startswith("sample_"):
        name = name[len("sample_"):]
    try:
        steps = max(0, len((settings or {}).get("sigmas")) - 1)
    except (TypeError, ValueError):
        steps = 0
    label = "%s + %s" % (name, ("%d 步" % steps) if steps else "未知步数")
    # ★ 第 8 轮：TeaCache 的开关状态进行标签。现场那条链 2:39:30 里绝大部分是采样，
    #   而「H3 链路设置」的 teacache_thresh 一直是 0 = **关** —— 本包自带、零安装、
    #   上游实测约 3 倍的那一刀就这么放着，日志里却完全看不出来。读数只取 settings
    #   里已有的键：tests 用 AST 抽这个函数，多一个模块级自由名就是 NameError。
    try:
        _tc = float((settings or {}).get("teacache_thresh") or 0.0)
    except (TypeError, ValueError):
        _tc = 0.0
    label += (" · TeaCache 关" if _tc <= 0.0 else " · TeaCache %.2f" % _tc)
    # ★ 低噪补步（``H3SigmaRefine``）把表变长：读数必须先报**实跑**的 forward 次数，
    #   再补一句标称 —— 「写 8 步实跑 10 步」那类标题与实际值不一致的账是 12-05 记的。
    #   只用 getattr：本函数要被离线测试单独 AST 抠出来执行（见上面的 ★）。
    _sig = (settings or {}).get("sigmas")
    _nom = getattr(_sig, "h3_sigma_nominal_steps", None)
    _add = getattr(_sig, "h3_sigma_extra_steps", None)
    if _nom and _add:
        label += " · 标称 %d 步 + 低噪补 %d 点" % (int(_nom), int(_add))
    return label


def _sampler_risk_note(settings):
    """已知会烧掉整段采样的配置，必须在开工时可见，而不是 8 步跑完才说。"""
    label = _sampler_label(settings)
    # 比**采样器那半截**：第 8 轮起 label 尾巴上还挂着 TeaCache 状态，拿整条
    # 字符串相等去判"是不是 euler + 8 步"会在看不见的地方失灵。
    name = str(label).split(" + ", 1)[0]
    # ★ 步数那半截要按**标称**比：低噪补步（H3SigmaRefine）把表变长但不换轨迹，
    #   NaN 那笔账记的是 euler 跑 TurboFusion w6a8 那条链，补几步都还在同一条链上。
    #   直接比 label 里的实跑步数，补一步这条护栏就静默消失 —— 丢的是护栏不是噪音。
    #   标称取不到（没接补步节点，或张量属性被 ``.to()`` 磨掉）就退回实跑步数，
    #   与补步前的行为一致。
    sig = (settings or {}).get("sigmas")
    steps = teacache_mod._steps_of(sig)
    nominal = int(getattr(sig, "h3_sigma_nominal_steps", 0) or 0) or steps
    if name == "euler" and nominal == 8:
        return ("当前一采是 %s。TurboFusion w6a8 在这条组合上已有整段 NaN/Inf "
                "实测；建议开工前改成 res_multistep + simple。若坚持本次配置，"
                "数值与花屏守卫仍会拦截坏片，不会把通过解码当成通过质检。" % label)
    # ★ 第 31 轮（「输出像蒙着一层玻璃」那次自查）：步数控件说的是 **sigma 调度表
    #   长度**，不是去噪预算。2026-12-06 现场交付段是 10 步 + TeaCache 0.15，日志
    #   只写「res_multistep + 10 步」，而同一行下面 3 分钟后的实测是**真实 5 步 +
    #   复用 5 步**（log 421）—— 一半的去噪预算没了，而成片观感就是"隔了层玻璃"。
    #   TeaCache 打开时这条极限必须事前可见（上界，真实值见采样结束后的 teacache 行）。
    #   步数口径走 ``teacache._steps_of``（上面已经按它数过一次 ``steps``）而不是
    #   ``len()-1``：它对 str/bytes 给 0，本函数自己数会把 "not-a-schedule" 数成
    #   13 步、凭空报一条警告。
    try:
        thresh = float((settings or {}).get("teacache_thresh") or 0.0)
    except (TypeError, ValueError):
        thresh = 0.0
    bound = teacache_mod.reuse_bound(steps, thresh)
    # 只在**有实测支撑的那一档**开口：窗口上界对任何阈值都一样（0.03 也"最多能跳
    # 16 步"），拿它当警告就等于每个开 TeaCache 的会话每段都挨一句一样的话 —— 那种
    # ⚠ 三天后就是噪音。0.05 以下没有本机数据，交给事后那条实测警告说话。
    if bound is not None and thresh >= teacache_mod.TEACACHE_NOTE_THRESH:
        real_min, reuse_max = bound
        return ("当前一采是 %s：TeaCache 在这条 %d 步链上最多跳掉 %d 步，"
                "真实去噪最少只剩 %d 步。后半段步数负责高频与质感，跳掉的不会"
                "被编码器补回来（本机实测：crf 10→6 亮度高频保留率只从 0.685 抬到 "
                "0.737）。当天 20 步 @0.10 实跑真实 9/复用 11，10 步 @0.15 实跑真实 "
                "5/复用 5 —— 交付段建议把阈值压到 %.2f 以下或直接置 0，预览段再用"
                "激进值；这一趟的真账会在采样结束后按实测步数再报一次。"
                % (label, steps, reuse_max, real_min,
                   teacache_mod.TEACACHE_NOTE_THRESH))
    return ""


# ---------------------------------------------------------------------------
# 采样配方核对：底板 / 蒸馏 LoRA 各自的官方配方
# ---------------------------------------------------------------------------
#
# ComfyUI 自己就带着 H3 的官方工作流模板（``comfyui_workflow_templates_json/
# templates/video_minimax_h3_*.json`` 与 ``video_pika_h3_flex_*.json``），模板
# 里写死了每个底板 / LoRA 该配哪个采样器、哪条 sigma 表。本包交付的每条链都
# 跑在这些模板之上，所以**那些数字是发布方的规格，不是本包的经验值**。
#
# ★ 为什么要在渲染前核对：蒸馏出来的权重只在它自己那条采样轨迹上是对的。
#   ``pika_h3_flex_*`` 是蒸馏 LoRA，官方给的是 LCM 采样器 + 一条固定的 6 步
#   sigma 表；拿底板的 ``res_multistep`` + ``simple`` 调度去跑它，跑的是另一条
#   轨迹 —— 结构还在、质感不在，而**渲染日志里一个字都没有**：步数写着 10 或 20、
#   采样器写着 res_multistep、TeaCache 关着，一切看着都正常。
#
# 数字逐位取自官方模板的 ``ManualSigmas`` 控件值（``KSamplerSelect`` = 'lcm'）。

OFFICIAL_SAMPLER_RECIPES = {
    "flex_lcm": {
        "label": "pika_h3_flex 蒸馏 LoRA",
        "sampler": "lcm",
        "sigmas": (1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0),
    },
}

#: 认出 LoRA 家族的判据。**这些是从本机真实 LoRA 文件里读出来的**（2026-12-21
#: 实测 ``D:\\models\\loras``），不是猜的：
#:
#:   ``pika_h3_flex_ref2va_v1_bf16.safetensors``
#:     ``converted_layout = comfyui_minimax_h3``、``baked_scale = 1.0``、
#:     ``conversion = "qkv block-diag fused ...; alpha folded into lora_B"``、
#:     ``base_model = MiniMaxAI/MiniMax-H3``
#:
#:   ``minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors``
#:     ``source_format = "Diffusers PEFT LoRA"``、``training_rank`` /
#:     ``training_alpha``、``swi_glu_mapping``
#:
#: ★ **两个文件的 metadata 里都没有自己的文件名**（没有 ``ss_output_name`` 这类
#:   键），也没有 "flex" / "pika" 这类字样 —— 早期版本按"文件名里带 flex"来匹配，
#:   在本机**永远不会开口**。所以判据必须落在真正存在的键上。
LORA_FAMILY_BY_METADATA = (
    # (family, key, value fragment; the key must be present)
    ("flex_lcm", "converted_layout", "comfyui_minimax_h3"),
    ("flex_lcm", "baked_scale", ""),
)

#: 名字里带这些片段的 LoRA（万一将来有一个把名字写进了 metadata）也按对应配方核对。
RECIPE_BY_LORA_MARKER = (
    ("flex", "flex_lcm"),
)

#: sigma 表比对的容差。官方表是十进制字面量，本地调度节点重算出来的值会有
#: 末位差；1e-4 足以分开"同一条表"与"另一条表"。
SIGMA_TABLE_TOLERANCE = 1e-4


def _sampler_name(settings):
    """The sampler's own name, without the step count the label carries.

    Derived from :func:`_sampler_label` rather than re-extracted here: the
    sampler's name is decided in one place, and that place has to stay
    self-contained for the AST-extracted offline tests (see its docstring).
    """
    label = _sampler_label(settings or {})
    return str(label).split(" + ", 1)[0].strip()


def _lora_metadata(settings):
    """The loaded LoRA's safetensors metadata, if the core told us.

    ComfyUI's ``LoraLoader`` hangs it on the model patcher
    (``comfy/sd.py:129`` -- ``set_attachments("lora_metadata", ...)``), and
    ``ModelPatcher.clone`` copies the attachments along (``model_patcher.py:
    463-469``), so it survives every node in the chain between the LoRA loader
    and the settings node. Only the **last** LoRA loaded survives: a chain of
    LoRA loaders overwrites the attachment each time.

    No metadata means no answer. That is not the same as "there is no LoRA" --
    it just means this package has nothing to check against, so it says
    nothing.
    """
    model = (settings or {}).get("model")
    getter = getattr(model, "get_attachment", None)
    if getter is None:
        return None
    try:
        meta = getter("lora_metadata")
    except Exception:
        return None
    return meta if isinstance(meta, dict) else None


def _lora_family(settings):
    """Which published recipe family this LoRA belongs to, or ``None``.

    ``None`` means "I don't know what this is" -- a base checkpoint, an
    unrelated LoRA, or a metadata block this package has no rule for. All
    three stay silent.
    """
    meta = _lora_metadata(settings)
    if not meta:
        return None
    for family, key, fragment in LORA_FAMILY_BY_METADATA:
        if key not in meta:
            continue
        value = meta.get(key)
        if fragment and fragment not in str(value):
            continue
        return family
    blob = " ".join(str(v) for v in meta.values()).lower()
    for marker, family in RECIPE_BY_LORA_MARKER:
        if marker in blob:
            return family
    return None


def _sigmas_match(actual, expected):
    """Do two sigma tables describe the same schedule?"""
    actual = [float(v) for v in (actual or ())]
    expected = [float(v) for v in (expected or ())]
    if len(actual) != len(expected):
        return False
    return all(abs(a - b) <= SIGMA_TABLE_TOLERANCE
               for a, b in zip(actual, expected))


def _sigma_low_noise_refine(actual, expected):
    """Is `actual` the official table with **only its low-noise tail re-spaced**?

    Exactly the shape ``sigma_refine.refine_sigma_values`` produces, and every
    part of it is a measured fact about the two tables:

    * same starting sigma and same ending sigma;
    * a head preserved point-for-point within ``SIGMA_TABLE_TOLERANCE``, covering
      at least half of the official points (the whole point of the node is that
      the high-noise region stays untouched);
    * strictly more points than the official table (补步只会加长);
    * monotone non-increasing after the head (a schedule, not noise).

    Used by :func:`sampler_recipe_note` so the low-noise supplement -- a
    deliberate P0 feature -- is not diagnosed as "user changed the recipe", and
    so the advice never tells anyone to delete the extra steps.  A different
    sampler schedule, a hand-made table, or a threshold so high that the whole
    table got re-spaced still get reported, because their head does not survive.
    """
    actual = [float(v) for v in (actual or ())]
    expected = [float(v) for v in (expected or ())]
    if len(actual) < 3 or len(expected) < 3:
        return False
    if len(actual) <= len(expected):
        return False
    if abs(actual[0] - expected[0]) > SIGMA_TABLE_TOLERANCE:
        return False
    if abs(actual[-1] - expected[-1]) > SIGMA_TABLE_TOLERANCE:
        return False
    head = 0
    while head < len(expected) and head < len(actual) and \
            abs(actual[head] - expected[head]) <= SIGMA_TABLE_TOLERANCE:
        head += 1
    if head < max(2, (len(expected) + 1) // 2):
        return False
    tail = actual[head - 1:]
    return all(tail[i] >= tail[i + 1] - SIGMA_TABLE_TOLERANCE
               for i in range(len(tail) - 1))


def sampler_recipe_note(settings):
    """Compare the live sampling recipe against the official one for this LoRA.

    Speaks only when it can be certain: the LoRA family is recognisable, and
    the sampler or the sigma table differs from the published recipe for it.
    A base checkpoint, a missing metadata block, or a matching recipe all stay
    silent.

    The wording stays on the facts: what the published recipe is, and what
    this run is using. Whether the mismatch is what made the footage look
    flat is a separate question -- that one needs an A/B on the same seed.

    ★ 低噪补步（``H3SigmaRefine``）是唯一被**豁免**的表差异：它按设计只重排官方表
      的低噪尾段。把这种表报成"换配方"、再建议用户"sigma 表接成官方那条"，等于让
      用户把刚装的 P0 功能退回 -- 12-23 第一版就是这么误报的。豁免只认
      :func:`_sigma_low_noise_refine` 能量出来的形状，高噪区一旦动过照旧开口。
    """
    recipe_id = _lora_family(settings)
    if recipe_id is None:
        return ""
    recipe = OFFICIAL_SAMPLER_RECIPES[recipe_id]
    expected = tuple(recipe["sigmas"])

    actual = _schedule_values((settings or {}).get("sigmas"))
    sampler = _sampler_name(settings)
    table_ok = _sigmas_match(actual, expected)
    sampler_ok = (sampler == recipe["sampler"])
    refined_tail = (not table_ok) and _sigma_low_noise_refine(actual, expected)
    if table_ok and sampler_ok:
        return ""
    if refined_tail and sampler_ok:
        return ""

    problems = []
    if not sampler_ok:
        problems.append("采样器是 %s，官方给的是 %s" % (sampler, recipe["sampler"]))
    if not table_ok and not refined_tail:
        problems.append("sigma 表是 %d 步 %s，官方给的是 %d 步 %s"
                        % (max(0, len(actual) - 1),
                           _fmt_sigmas(actual),
                           len(expected) - 1,
                           _fmt_sigmas(expected)))
    fix = ("这一族是蒸馏 LoRA，只在它自己那条采样轨迹上是对的；换配方即可改，"
           "不必换底板或换种子。要改就把采样器接成 %s" % recipe["sampler"])
    if not table_ok and not refined_tail:
        fix += "、sigma 表接成 %s" % _fmt_sigmas(expected)
    fix += "（官方工作流模板 video_pika_h3_flex_ref2va.json 就是这么给的）。"
    return "⚠ 采样配方与官方规格不一致（%s）：%s。%s" % (
        recipe["label"], "，".join(problems), fix)


def _fmt_sigmas(values):
    """A short, readable rendering of a sigma table."""
    values = [float(v) for v in (values or ())]
    if not values:
        return "(空)"
    return "/".join(("%g" % v) for v in values)


def _latent_retry_message(segment, settings, retry_exc):
    """三次重采仍未通过质检后的可执行结论；不要误导成纯随机坏种子。

    ★ 建议必须按**这一趟真正跑的配置**说。2026-12-05 现场：浏览器里的实际值是
      20 步 + LoRA 强度 0，而存盘 JSON 是 8 步 + LoRA 1（LazySwitch 的开关值只存
      在浏览器里，节点看到的 sigmas 才是真相）。照着写死的文案让用户"把 TurboFusion
      w6a8 的 8 步链改成 res_multistep"，等于让他去改一条根本没在跑的链。
    """
    first_seed = int(segment.get("resolved_seed") or 0)
    label = _sampler_label(settings)
    # 「是不是那条 8 步 Turbo 链」按**标称**判，理由同 ``_sampler_risk_note``：
    # 低噪补步把 label 里的实跑步数抬到 9/10，比 endswith("8 步") 等于把这条最有用的
    # 建议一起删掉。取不到标称就退回 label 原样，与补步前一致。
    _nom = int(getattr((settings or {}).get("sigmas"),
                        "h3_sigma_nominal_steps", 0) or 0)
    if _nom == 8 or (not _nom and label.split(" · ")[0].endswith("8 步")):
        advice = ("不要再盲目换种子：TurboFusion w6a8 的 8 步链请改成 "
                  "res_multistep + simple，然后只重渲失败段；若仍失败，"
                  "再降低或暂时关闭 LoRA。"
                  + ("（读数里步数比 8 大是低噪补步加的，标称仍是这条 8 步链）"
                     if _nom else ""))
    else:
        advice = ("这不是 8 步 Turbo 链的已知病灶（本次实际是 %s），别再换种子：\n"
                  "  ① 先按上面留证图确认到底是画面坏了还是判据误报；\n"
                  "  ② 真坏 → 先回头看本段开工前的「开工检查」那几行：参考图方向/画幅"
                  "与画布不一致（横排多视图拼图被压进竖画布）是这类满屏码块的头号来源，"
                  "把多视图裁成单张比调任何采样参数都管用；其次再关 ④ 组那几个近似"
                  "（稀疏注意力 / 分块前馈 / 低显存注意力），只重渲本段；\n"
                  "  ③ 误报 → 用 MARQUEE_COLOR_NOISE_VETO 把否决线抬到留证读数之上，"
                  "或 MARQUEE_COLOR_NOISE_GATE=0 临时关掉这道闸。" % label)
    return ("连续 3 次采样/解码质检均未通过（种子 %d/%d/%d）。"
            "当前一采：%s。%s 最后一次错误：%s"
            % (first_seed, first_seed + 1, first_seed + 2,
               label, advice,
               str(retry_exc).strip().splitlines()[0]))


def _av_streams(samples):
    """The (video, audio) pair inside an H3 AV latent, each with a batch axis."""
    parts = samples.unbind() if samples.is_nested else (samples,)
    if len(parts) < 2:
        raise ValueError("not a MiniMax H3 joint AV latent: no audio stream")
    video, audio = parts[0], parts[1]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if audio.ndim == 3:
        audio = audio.unsqueeze(0)
    return video, audio


def _assert_finite_latent(samples, label):
    """采样结果一旦含 NaN/Inf 就地失败，绝不把坏 latent 送进 VAE。

    2026-12-02 实测：TurboFusion w6a8 + euler + 8 步的那条链，采样器正常返回
    `8/8`，但 video latent 里 214656/466560 个元素是 NaN；VAE 把它们解成
    黑屏 + 彩色噪声，整条链表面"成功"，5 段全废。与其静默产出坏片，不如在
    解码前把具体原因与修法直接抛给用户。
    """
    video, audio = _av_streams(samples)
    bad_v = int((~torch.isfinite(video)).sum())
    bad_a = int((~torch.isfinite(audio)).sum())
    if bad_v or bad_a:
        raise _LatentNonFiniteError(
            "采样结果出现 NaN/Inf（%s）：video %d/%d，audio %d/%d。"
            "这通常是采样器/调度器与量化模型或 LoRA 不兼容 —— "
            "H3 8 步链请用 res_multistep + simple；"
            "若仍出现，降低 LoRA 强度或暂时关掉 LoRA 再试。"
            % (label, bad_v, video.numel(), bad_a, audio.numel()))


def _repair_latent_spikes(samples, label="", limit=LATENT_SPIKE_LIMIT,
                          max_tokens=LATENT_SPIKE_MAX_TOKENS):
    """把 latent 里爆掉的孤立 token 用邻域中值替换掉，返回 ``(samples, note)``。

    2026-12-02 实测（PROJECT_NAME 会话，480x864 / 294 帧 / res_multistep 20 步）：
    每一段都**恰好有一个** 2x2 空间块、24 个通道**同时**从正常的 ~1 爆到
    1e28~1e30 —— seg_01 在 (t=0, h42-43, w14-15)，seg_02 在 (t=10, h38-39, w14-15)。
    H3 的 latent 空间下采样是 16x，所以这一个块解码出来正好是画面上一簇
    16x16 彩色方块，也就是用户报的花屏。A/B 还证明换种子只是把这个块挪到别处，
    换解码路径（CPU 反量化 / 原生量化 VAE）两条都照样花 —— 因为病根在采样结果，
    不在解码。

    这些值是**有限**的，所以 NaN 守卫会放行，然后同时毁掉三件事：

      1. VAE 解码 —— 一个爆掉的 latent 元素 = 一个饱和的 16x16 像素块；
      2. ``latent_signature`` —— 单个 1e30 就能把 24 通道的 std 抬到 1e28，
         ``arrest_drift`` 的 ``clamp_sigma`` 是按 std 算的，于是钳制彻底失效，
         drift correction 算出 4.36e22 灌进下一段的 handoff（日志里那行
         ``drift correction 43650238668363058380800.0000``）；
      3. 尾巴锚点 —— 污染顺着 latent continue 直接传给下一段。

    所以修必须发生在**解码和切尾巴之前**，而且在 latent 空间：一个 token 坏了，
    它周围的 token 是好的，用 3x3x3 邻域的中值补上，解码出来就是一块正常的
    画面，不需要任何像素级后处理（那些后处理之所以只能部分改善，就是因为它们
    在修一个本来就被正确解码出来的饱和块）。

    面积超过 ``max_tokens`` 就不修了 —— 那是整段数值崩坏，抛
    ``_LatentNonFiniteError`` 交给上层换种子重采才是对的。
    """
    is_nested = bool(getattr(samples, "is_nested", False))
    video, audio = _av_streams(samples)
    if not torch.is_tensor(video) or video.numel() == 0:
        return samples, ""

    finite = torch.isfinite(video)
    spike = (~finite) | (video.abs() > float(limit))
    if not bool(spike.any()):
        return samples, ""

    # 以 token 为单位判定：只要一个通道爆了，这个 (t,h,w) 位置整块就是垃圾
    # （实测确实是 24 个通道一起爆，不是零星几个通道）。
    token_bad = spike.any(dim=1)                       # [B, T, H, W]
    n_tokens = int(token_bad.sum())
    n_bad = int(spike.sum())
    if n_tokens > int(max_tokens):
        raise _LatentNonFiniteError(
            "latent 数值崩坏范围过大（%s）：%d 个 token / %d 个元素越界（|x| > %g 或非有限）。"
            "这不是孤立尖峰，换种子重采更可能成功。" % (label, n_tokens, n_bad, limit))

    raw_video = samples.unbind()[0] if is_nested else samples
    had_batch = raw_video.ndim == 5

    fixed = video.clone()
    _, _, t_steps, h_steps, w_steps = fixed.shape
    positions = token_bad.nonzero().tolist()
    unrepaired = 0
    for b, t, h, w in positions:
        t0, t1 = max(0, t - 1), min(t_steps, t + 2)
        h0, h1 = max(0, h - 1), min(h_steps, h + 2)
        w0, w1 = max(0, w - 1), min(w_steps, w + 2)
        patch = video[b, :, t0:t1, h0:h1, w0:w1]        # [C, dt, dh, dw]
        keep_mask = ~token_bad[b, t0:t1, h0:h1, w0:w1]
        keep = patch[:, keep_mask]                      # [C, N]
        if keep.shape[1] == 0:
            unrepaired += 1
            continue
        fixed[b, :, t, h, w] = keep.median(dim=1).values

    if not had_batch:
        fixed = fixed.squeeze(0)
    out = _nested(fixed, audio, samples) if is_nested else fixed

    # ★ F14（2026-12-05）：复核必须按**同一个 limit**，不能放宽到 4×limit。
    #   原先写 ``> limit * 4``（=240），于是"没有干净邻域而被跳过"的那些 token
    #   只要落在 60–240 之间，函数照样返回 OK —— 而 60 已经是正常量级（~4.4）的
    #   14 倍，解码出来仍是那簇 16×16 色块：这条路径等于"报了修复、片子里还在花"。
    #   替换值取的是**干净邻域**的中值，本身就 ≤ limit，所以按 limit 复核只会拦住
    #   真没修掉的那些，不会把好端端的修复误判成失败。
    still_over = int((fixed.abs() > float(limit)).sum())
    still_nonfinite = int((~torch.isfinite(fixed)).sum())
    still_bad = still_over + still_nonfinite
    note = ("latent 尖峰修复：%d 个 token（%d 个元素，最大 %.3g）用邻域中值替换%s"
            % (n_tokens, n_bad, float(video.abs().max()),
               "，%d 个位置无干净邻域可用" % unrepaired if unrepaired else ""))
    if still_bad:
        raise _LatentNonFiniteError(
            "latent 尖峰修复后仍有 %d 个元素越界（%s：> %g 的 %d 个、非有限的 %d 个，"
            "无干净邻域的位置 %d 个）—— 邻域也被污染，放弃本段。"
            % (still_bad, label, float(limit), still_over, still_nonfinite,
               unrepaired))
    return out, note


def latent_tail(samples, handoff):
    """The last ``handoff`` frames of a sampled AV latent, as an anchor.

    The slice is always token-aligned. H3's frame grid is 17k+5 frames -> 5k+2
    latent steps, and a valid handoff is 17m+5 -> 5m+2, so the tail starts at
    5(k-m): a multiple of 5, which is cycle position 0 of the 1/4/4/4/4
    frames-per-token pattern. That matters -- start anywhere else and the tail's
    first token claims to cover 4 frames where a fresh encode would cover 1, and
    the anchor lands 3 frames out.
    """
    if handoff <= 0:
        return None
    video, audio = _av_streams(samples)
    tokens = video_latent_t(handoff)
    total = int(video.shape[2])
    if tokens > total:
        raise ValueError("handoff of %d frames needs %d latent steps, segment has %d"
                         % (handoff, tokens, total))
    start = total - tokens
    if start % 5 != 0:
        raise RuntimeError("tail starts at cycle position %d, not 0 -- the frame grid "
                           "and the handoff have gone out of phase" % (start % 5))
    rt = audio_latent_frames(handoff)
    return {
        "video_latent": video[:1, :, start:].clone(),
        "audio_latent": audio[:1, ..., max(0, int(audio.shape[-1]) - rt):].clone(),
    }


def _channel_stats(video, limit=LATENT_SPIKE_LIMIT):
    """Per-channel mean/std of a [B,C,T,H,W] video latent, blown elements dropped.

    The statistics **exclude** blown elements instead of clamping them. A single
    blown token (see ``_repair_latent_spikes``) is 1e28, which by itself lifts the
    24-channel std to 1e28 -- and ``arrest_drift`` sizes its per-channel clamp off
    that std, so one bad token silently disables the clamp it is supposed to be
    bounded by. Clamping the outlier would still bias the spread (24 values of 60
    in 466560 move std by ~13%); dropping them does not. On a clean latent nothing
    is excluded and this is ``mean``/``std`` exactly as before.
    """
    video = video.detach().float()
    valid = torch.isfinite(video) & (video.abs() <= float(limit))
    mask = valid.to(video.dtype)
    clean = torch.nan_to_num(video, nan=0.0, posinf=0.0, neginf=0.0)
    count = mask.sum(dim=(0, 2, 3, 4)).clamp(min=1.0)
    mean = (clean * mask).sum(dim=(0, 2, 3, 4)) / count
    centred = (clean - mean.view((1,) + (mean.numel(),) + (1, 1, 1))) * mask
    denom = (count - 1.0).clamp(min=1.0)
    var = (centred * centred).sum(dim=(0, 2, 3, 4)) / denom
    return {"mean": mean.cpu(), "std": var.clamp(min=0.0).sqrt().cpu()}


def latent_signature(samples, limit=LATENT_SPIKE_LIMIT):
    """Per-channel mean and std of a segment's whole video latent.

    24 numbers each. This is what "the look of this shot" reduces to: exposure and
    colour balance live in the channel means, contrast in the spreads. Taken over
    the *whole* segment rather than its tail, so that a specific pose, gesture or
    expression at the moment of the handoff averages out and only the shot's
    standing appearance is left.

    That makes it the right description of *a shot* and the wrong basis for
    correcting *a handoff*, which is a slice of 12 tokens at one end of it. Measured:
    whole-segment gaps and tail gaps in those slices are uncorrelated (r = -0.008).
    ``tail_signature`` is the one ``arrest_drift`` needs.
    """
    video, _ = _av_streams(samples)
    return _channel_stats(video, limit)


def tail_signature(samples, handoff, limit=LATENT_SPIKE_LIMIT):
    """``latent_signature`` over the handoff window only.

    Same 24 means and spreads, taken across exactly the frames that get pinned into
    the next segment, so the error ``arrest_drift`` closes is the error that is
    actually carried forward. Falls back to the whole-segment signature when there
    is no window to measure (``handoff`` 0, or a latent too short for it).
    """
    try:
        tail = latent_tail(samples, int(handoff or 0))
    except (RuntimeError, ValueError):
        tail = None
    video = (tail or {}).get("video_latent")
    if video is None:
        return latent_signature(samples, limit)
    return _channel_stats(video, limit)


def arrest_drift(anchor, reference, current, strength, clamp_sigma=0.35,
                 max_abs=3.0, ramp=None):
    """Pull a handoff's channel means back toward the opening shot's.

    Chained generation drifts because nothing in it is absolute. Each segment is
    told only "continue from this", so wherever segment N ended up *is* the truth
    for segment N+1, and a small bias repeats until the take has walked somewhere
    else entirely -- measurably, on a six-shot chain, about 8 L* of face brightness
    and 0.24 of ArcFace cosine.

    Closing that loop needs an absolute reference, and segment 1 is the only one
    available: it is the shot that was rendered from the prompt and the reference
    image alone, with no inherited anchor to be wrong about. So each handoff is
    shifted back toward segment 1's channel means before it is pinned.

    ★ Both signatures have to be measured over the **handoff window**, and
    ``nodes`` passes ``tail_signature`` for that reason. Whole-segment means do not
    describe the tail: measured on a live two-segment chain, Pearson r between the
    whole-segment gap and the tail gap was -0.008, i.e. the error vector the code
    was building was uncorrelated with the error that exists, and pushed 10 of the
    24 channels the wrong way. The real tail-to-tail gap averaged 0.34 latent units
    (max 0.84); the applied shift averaged 0.011. Raising the strength to what this
    node's tooltip used to recommend (0.4-0.6) would not have fixed drift, it would
    have injected a 0.11-0.41 uniform DC shift along a direction that is wrong on
    40% of the channels -- manufacturing a visible step at every join.

    Three deliberate limits:

    ``strength`` is a fraction, not a reset. Correcting the whole error would put a
    step at every join -- the previous segment really did end where it ended, and
    the cut keeps those frames. A fraction leaves a residual small enough to hide
    under the join while still bounding the walk, which is the difference between
    drift that accumulates and drift that settles.

    ``ramp`` fades the shift in from 0 at the far end of the window to full at the
    seam, so the corrected tokens are the ones the next segment continues from and
    the shift cannot put a brightness step inside the window.

    ``clamp_sigma`` caps any single channel's correction at a fraction of that
    channel's own spread. It is there for the case this function cannot tell apart
    from drift: a shot that is *legitimately* darker because she walked away from
    the window. A real lighting change is large, and the clamp stops it being
    fought; accumulated drift is small, and passes through untouched.

    Only the video stream is touched. Audio does not drift this way, and shifting
    its latent would detune the voice.
    """
    if anchor is None or reference is None or current is None or strength <= 0:
        return anchor
    video_latent = anchor.get("video_latent")
    if video_latent is None:
        return anchor

    error = (reference["mean"] - current["mean"]) * float(strength)
    limit = reference["std"] * float(clamp_sigma)
    error = torch.clamp(error, -limit, limit)
    # ``limit`` is only as trustworthy as the reference signature. A latent with a
    # blown token used to hand this function a std of 1e28, which made the clamp
    # above a no-op and pushed a 4.36e22 shift into the next segment's handoff.
    # ``latent_signature`` now clamps before measuring, but a cap that does not
    # depend on the measurement at all is the actual guarantee: drift on a six-shot
    # chain is a fraction of a latent unit, so nothing legitimate reaches 3.0.
    error = torch.clamp(error, -float(max_abs), float(max_abs))

    shift = error.to(device=video_latent.device, dtype=video_latent.dtype)
    corrected = dict(anchor)
    if ramp is None:
        ramp = DRIFT_RAMP
    t_tokens = int(video_latent.shape[2])
    if ramp and t_tokens > 1:
        # 0 at the far end of the window, 1 at the seam: the tokens the next segment
        # actually continues from get the whole correction, the ones that get trimmed
        # get none, so no uniform DC step appears inside the handoff.
        fade = torch.linspace(0.0, 1.0, t_tokens, device=video_latent.device,
                              dtype=video_latent.dtype)
        applied = shift.view(1, -1, 1, 1, 1) * fade.view(1, 1, t_tokens, 1, 1)
    else:
        applied = shift.view(1, -1, 1, 1, 1)
    corrected["video_latent"] = video_latent + applied
    corrected["drift_correction"] = float(error.abs().mean())
    return corrected


def anchor_frames(anchor):
    """How many pixel frames an anchor covers, whichever form it is in."""
    if anchor is None:
        return 0
    video_latent = anchor.get("video_latent")
    if video_latent is not None:
        return sum(1 if k % 5 == 0 else 4 for k in range(int(video_latent.shape[2])))
    return int(anchor["images"].shape[0])


def picture_only(anchor):
    """The same anchor with its soundtrack dropped.

    The repair node pins a segment's ending to the clip the *next* segment already
    opens on. That clip's audio belongs to the render being thrown away, so
    re-anchoring it would drag back the very take the repair exists to replace --
    which is how a shot with no dialogue of its own ends up speaking the previous
    shot's lines.
    """
    if anchor is None:
        return None
    if anchor.get("video_latent") is not None:
        return {"video_latent": anchor["video_latent"], "audio_latent": None}
    return {"images": anchor["images"], "audio": None}


def _pin_latent(positive, latent, anchor, frame_idx=0):
    """Pin a pre-encoded tail as a keyframe, the way AddGuide would if it took one.

    This is the one place the pack builds an H3 conditioning entry itself instead
    of calling the core node, because ``MiniMaxH3AddGuide`` only accepts pixels and
    always VAE-encodes them. The dict is exactly the shape ``PackedLayout`` reads:
    a resolved frame index, a video latent, and an audio latent placed on the same
    t-axis.
    """
    target_video, target_audio = _av_streams(latent["samples"])
    frame_count = sum(1 if k % 5 == 0 else 4 for k in range(int(target_video.shape[2])))

    video_latent = anchor["video_latent"]
    if tuple(video_latent.shape[3:]) != tuple(target_video.shape[3:]):
        raise ValueError(
            "latent handoff cannot resize: the anchor is %dx%d but this segment is "
            "%dx%d. Re-render the session at one resolution, or set handoff_mode to "
            "'pixel', which re-encodes through the VAE and can rescale."
            % (int(video_latent.shape[4]) * 16, int(video_latent.shape[3]) * 16,
               int(target_video.shape[4]) * 16, int(target_video.shape[3]) * 16))

    guide_frames = sum(1 if k % 5 == 0 else 4 for k in range(int(video_latent.shape[2])))
    resolved = frame_idx if frame_idx >= 0 else frame_count + frame_idx
    if resolved < 0 or resolved + guide_frames > frame_count:
        raise ValueError("a %d frame anchor at frame_idx %d does not fit in %d frames"
                         % (guide_frames, frame_idx, frame_count))

    keyframe = {
        "resolved_frame_index": resolved,
        "latent": video_latent.to(device=target_video.device, dtype=target_video.dtype),
    }
    audio_latent = anchor.get("audio_latent")
    if audio_latent is not None and audio_latent.shape[-1] > 0:
        # Same clamp AddGuide applies: the guide's audio cannot outrun the target's
        # own remaining track. Letting it would anchor a whole soundtrack into a
        # segment that has room for part of one, which is how a segment ends up
        # replaying the previous segment's dialogue.
        max_rt = math.floor(int(target_audio.shape[-1]) - FRAME_RESCALE * resolved)
        if max_rt >= 1:
            if audio_latent.shape[-1] > max_rt:
                audio_latent = audio_latent[..., :max_rt]
            keyframe["audio_latent"] = audio_latent.to(
                device=target_audio.device, dtype=target_audio.dtype)
            feather_ticks = env_int("MARQUEE_AUDIO_GUIDE_FEATHER", 0, lo=0, hi=256)
            if feather_ticks > 0:
                keyframe["audio_feather_ticks"] = feather_ticks
                _ensure_audio_feather_compat()

    keyframes = list(positive[0][1].get("minimax_keyframes", []))
    keyframes.append(keyframe)
    return node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})


def _pin_pixels(settings, positive, latent, images, audio, frame_idx):
    return MiniMaxH3AddGuide.execute(
        positive=positive,
        latent=latent,
        frame_idx=frame_idx,
        vae=settings["vae"],
        audio_vae=settings["audio_vae"] if audio is not None else None,
        image=images,
        audio=audio,
    )[0]


def _pin(settings, positive, latent, anchor, frame_idx):
    """Anchor whichever form this anchor arrived in."""
    # Both forms pin a clip, and a clip is what a pre-0.34.0 core mis-sizes; the
    # check is here rather than in either branch so neither path can skip it.
    if anchor_frames(anchor) > 1:
        assert_clip_guides_supported()
    if anchor.get("video_latent") is not None:
        return _pin_latent(positive, latent, anchor, frame_idx)
    return _pin_pixels(settings, positive, latent, anchor["images"],
                       anchor.get("audio"), frame_idx)


# ---------------------------------------------------------------------------
# Latent continue: write the previous tail into the samples, not just the conds
#
# ``_pin_latent`` puts the previous tail in *conditioning*. Conditioning is advice:
# H3 is free to re-imagine those frames, and measured against the source clip a
# cond-only handoff drifted by about 7% (cur[38] vs prev[-1] = 0.073, ~22.7 dB)
# rather than the ~30 dB this module's header claims. ComfyUI_MiniMaxH3_Director
# solves the same problem from the other end -- it copies the tail straight into the
# target latent's samples and hands the sampler a ``noise_mask``. A mask is not
# advice; ``sampling_function`` computes
# ``out = out * mask + latent_image * (1 - mask)``, so mask=1 is "redraw this" and
# mask=0 is "leave exactly what I wrote".
#
# The shape of the mask used to be reasoned about backwards: "the replayed head is
# thrown away at join time, so it costs nothing to let the model redraw it". Those
# frames are thrown away as *pixels* but not as *conditioning* -- at mask 1.0 the
# anchor is never blended in, so 8 of the 12 pinned tokens were the model's own
# invention, and the surviving segment then continues from an invention instead of
# from the previous take. Meanwhile the seam got pinned to 0.10, and the join trims
# the whole window, so that pin bought fidelity in frames that get cut while the
# 0.10 -> 1.00 step it created sat right on the edge of the frames that survive.
# (That step is *not* what produced the post-window motion spike -- disproved by the
# A/B below; the spike is a scripted cut landing ~0.4s late.) See
# ``prefix_token_weights`` for the measurements behind the current curve.
# ---------------------------------------------------------------------------
SEAM_TAPER_TOKENS = 4
SEAM_MIN_MASK = 0.10
SEAM_MIN_FLOOR = 0.0
SEAM_MIN_CEIL = 0.95
AUDIO_SOFT_RELEASE_TICKS = 8

# 交接 mask 曲线的形状（2026-12-11 实测改版，见 ``prefix_token_weights``）。
#   "release" —— 远离接缝的一端钉得最深，贴着接缝的一端放到 ``REPLAY_EXIT_MASK``。
#   "legacy"  —— 2026-12-11 之前那条：整段回放头 mask=1.0，末 4 token 线性收到 seam。
HANDOFF_PROFILE = "release"
# 贴着接缝那个 token 的 mask。采样器那边是 out = out*m + latent_image*(1-m)，所以
# 0.80 仍然带 20% 的锚，而窗尾到自由区只剩 0.20 的跳变（legacy 是 0.90）。
REPLAY_EXIT_MASK = 0.80

#: 接缝端释放量的可调下限 / 上限。0 = 窗尾也完全钉死（整窗保持上一段的画面），
#: 0.95 = 几乎完全交给模型重写。
SEAM_RELEASE_FLOOR = 0.0
SEAM_RELEASE_CEIL = 0.95
# drift 修正沿窗内 T 从 0 抬到 1：修正只落在贴接缝的一侧，窗头保持原值。
DRIFT_RAMP = True

# 逐 step 重绘掩码（见 ``install_prefix_remask``）在 latent 字典上留的两个标记。
# 采样器只认 ``samples`` / ``noise_mask``，多出来的键会被原样忽略，所以这里
# 是「把这一段的接缝参数带给采样钩子」的唯一通道 —— 否则渲染节点算出的
# seam 值要在 render_segment 里照着公式重算一遍，那就是两处真相。
PREFIX_STEPS_KEY = "_marquee_continue_prefix_steps"
CONTINUE_SEAM_KEY = "_marquee_continue_seam_min"
CONTINUE_RELEASE_KEY = "_marquee_continue_seam_release"


def clamp_seam_min_mask(value):
    """User-facing「重绘幅度」. Higher = more redraw, less literal copy of the tail."""
    try:
        n = float(value)
    except (TypeError, ValueError):
        return SEAM_MIN_MASK
    if not math.isfinite(n):
        return SEAM_MIN_MASK
    return max(SEAM_MIN_FLOOR, min(SEAM_MIN_CEIL, n))


def clamp_seam_release_mask(value):
    """User-facing「接缝端释放」. Higher = the frames right before the join are
    handed back to the model sooner, so the join is softer but less faithful.

    The window is trimmed away at stitch time, so what survives is the first
    free frame after it. Releasing it earlier gives the model more freedom to
    keep moving (less of a freeze at the join); releasing it later keeps the
    last replayed frames closer to the previous take (a tighter join).
    """
    try:
        n = float(value)
    except (TypeError, ValueError):
        return REPLAY_EXIT_MASK
    if not math.isfinite(n):
        return REPLAY_EXIT_MASK
    return max(SEAM_RELEASE_FLOOR, min(SEAM_RELEASE_CEIL, n))


def prefix_token_weights(prefix_steps, taper_steps=SEAM_TAPER_TOKENS, seam_min=None,
                         profile=None, release=None):
    """Per-token handoff mask: deepest hold far from the seam, releasing toward it.

    The curve is keyed on distance from the window edge, which is what ComfyUI's own
    context-window fusion does (``comfy/context_windows.py:create_weights_pyramid``
    and ``create_weights_overlap_linear``, both from FreeNoise). It is *not* a copy of
    either, and the difference is the point: those shapes are symmetric -- every context
    window has a neighbour on both sides, so each edge can fade to near-zero contribution
    and another window takes over. A latent handoff has nothing on the right (that is the
    new content), so a symmetric taper would fade the replay at the exact end where the
    anchor is the only source of truth. Mechanically the far end is the segment's first
    frame with no generated frames to its left, so the pin is all it has; approaching the
    seam the model already has up to 38 replayed frames as local context and keeps the
    motion itself, which is where the mask can be released.

    Two measured reasons to move both ends off the old profile (2026-12-11, 曹贼的性价比v1, seg_01 frames
    255-293 against seg_02 frames 0-38):

    * the old head sat at 1.0, and ``out = out*m + latent_image*(1-m)`` with m=1 means
      the anchor is not blended in *at all* -- those frames were re-imagined, not
      replayed. Measured against the anchor frames the old curve deviated by a mean
      |dLuma| of 0.0190 across the head against 0.0025 inside the old taper; the
      release curve re-measured on the same seeds (317020/326993, segment 1 held flat
      as the control at lum 0.2489 vs 0.2493) gives 0.0003 / 0.0006, and the worst
      in-window frame NCC goes 0.9759 -> 0.9981.
    * the old seam floor of 0.10 bought no extra fidelity (0.775 was already inside
      the 0.0025 band) and left a 0.10 -> 1.00 control step at the boundary.
      **That step is not what caused the post-window motion spike** -- that was my
      first reading and the A/B killed it: with the exit at 0.80 the spike is still
      there, only four frames later (f44 8.1x at NCC 0.66 -> f48 8.4x at NCC 0.63).
      The same render's cut-plan audit names both frames: S2@1.625s lands at 48
      (+0.38s) and S4@5.200s at 136 (+0.47s). They are scripted shots arriving late,
      not the model paying back withheld motion; fix them in the script, not here.
      Keeping the exit below 1.0 is still right -- it just removes a control step
      that had no measured benefit, rather than a lurch.
    * the join the audience actually sees is seg_01's last frame against **seg_02 frame
      39** (the whole window is trimmed at stitch), so the window numbers above are not
      what ships. Measured across the stitched boundary in all three renders: 0.77x /
      0.84x / 0.93x of the body's median inter-frame MAD at NCC >= 0.995 -- an ordinary
      frame, no step, old curve and new alike. Round 2 (same code, same seeds) lands
      inside round 1's spread on every one of these readouts.

    ``seam_min`` is now the far-end hold (it stays "how little of the handoff gets
    redrawn"), ``taper_steps`` only matters for ``profile="legacy"``.

    ``release`` is the mask value at the end of the window -- the frame right
    before the join. It was a hard-coded constant (``REPLAY_EXIT_MASK``) until
    2026-12-21, which left the seam strength un-A/B-able from the panel: the
    window is trimmed at stitch time, so what the audience sees is decided by
    how much freedom the last replayed frame gets. Lower holds the window
    closer to the previous take; higher lets the model keep moving into the
    join. The measurements above were taken at 0.80; other values have not
    been measured on this machine.
    """
    n = int(prefix_steps)
    if n < 1:
        return ()
    floor = clamp_seam_min_mask(SEAM_MIN_MASK if seam_min is None else seam_min)
    if str(profile or HANDOFF_PROFILE).strip().lower() == "legacy":
        taper = max(1, min(int(taper_steps), n))
        head = n - taper
        weights = [1.0] * head
        weights.extend(1.0 + (floor - 1.0) * (float(i + 1) / float(taper))
                       for i in range(taper))
        return tuple(weights)
    # Monotone non-decreasing toward the seam even if the user pushes the hold above
    # the exit value; the exit stays below 1.0 so the boundary step never reopens.
    exit_ = min(SEAM_MIN_CEIL, max(floor, clamp_seam_release_mask(
        REPLAY_EXIT_MASK if release is None else release)))
    if n == 1:
        return (exit_,)
    last = float(n - 1)
    return tuple(floor + (exit_ - floor) * (0.5 - 0.5 * math.cos(math.pi * i / last))
                 for i in range(n))


def pixel_frames_for_tokens(tokens):
    """Inverse of ``video_latent_t``: how many pixel frames N latent tokens cover.

    H3 packs 1 frame into every fifth token and 4 into the others, so this walks the
    cycle instead of multiplying. Used to assert the pinned prefix really is the
    17k+5 handoff (1.6s -> 39 frames -> 12 tokens) and not an off-grid slice, which
    is the one mistake that shows up as a frame jump at the join.
    """
    return sum(1 if k % 5 == 0 else 4 for k in range(int(tokens)))


def _nested(video, audio, template=None):
    try:
        from comfy.nested_tensor import NestedTensor

        return NestedTensor((video, audio))
    except Exception:
        cls = type(template) if template is not None else None
        if cls is not None:
            return cls((video, audio))
        raise


def _spatial_video_mask(t_steps, prefix_steps, *, height, width, device, dtype,
                        weights=None):
    """[B,1,T,H,W] -- H3 reads its temporal mask laid out spatially."""
    t = int(t_steps)
    h = max(1, int(height))
    w = max(1, int(width))
    mask = torch.ones((1, 1, t, h, w), device=device, dtype=dtype)
    n = max(0, min(int(prefix_steps), t))
    if n < 1:
        return mask
    if weights is None:
        ramp = torch.tensor(prefix_token_weights(n), device=device, dtype=dtype)
    else:
        ramp = weights[:n].to(device=device, dtype=dtype)
    mask[:, :, :n] = ramp.view(1, 1, n, 1, 1)
    return mask


def _soft_audio_mask(like, pin_t, release=AUDIO_SOFT_RELEASE_TICKS):
    """Same shape as the audio stream: 0 = keep the previous tail, 1 = redraw.

    The pinned ticks are hard zero (this is the previous segment's own voice, it
    must not be re-invented) with a cosine release over the last few, so the handoff
    does not click.
    """
    mask = torch.ones_like(like)
    n = max(0, min(int(pin_t), int(like.shape[-1])))
    if n < 1:
        return mask
    mask[..., :n] = 0.0
    rel = min(int(release), n)
    if rel < 1:
        return mask
    idx = torch.arange(1, rel + 1, device=like.device, dtype=mask.dtype)
    ramp = 0.5 - 0.5 * torch.cos(math.pi * idx / float(rel))
    mask[..., n - rel:n] = ramp.reshape((1,) * (mask.ndim - 1) + (rel,))
    return mask


def apply_latent_continue(latent, anchor, seam_min_mask=None, seam_release=None):
    """Copy ``anchor``'s tail into ``latent`` samples and mask it against redraw.

    Returns ``(latent, video_tokens, audio_ticks)``.
    """
    video, audio = _av_streams(latent["samples"])
    tail_video = anchor.get("video_latent")
    if tail_video is None:
        raise ValueError("latent continue needs a latent anchor, got pixels")
    if tail_video.ndim == 4:
        tail_video = tail_video.unsqueeze(0)
    if tuple(tail_video.shape[3:]) != tuple(video.shape[3:]):
        raise ValueError(
            "latent handoff cannot resize: the anchor is %dx%d but this segment is "
            "%dx%d. Re-render the session at one resolution, or set handoff_mode to "
            "'pixel', which re-encodes through the VAE and can rescale."
            % (int(tail_video.shape[4]) * 16, int(tail_video.shape[3]) * 16,
               int(video.shape[4]) * 16, int(video.shape[3]) * 16))

    t_tail = min(int(tail_video.shape[2]), int(video.shape[2]) - 1)
    if t_tail < 1:
        raise ValueError("latent continue: empty video prefix")
    covered = pixel_frames_for_tokens(t_tail)
    if covered % 17 != 5:
        # Not fatal -- the join still trims by the handoff the manifest recorded --
        # but it means the prefix is not the 1.6s/39f window and the seam lands
        # between frames instead of on one.
        log("latent continue: prefix is %d frames (%d tokens), off the 17k+5 grid -- "
            "the join's de-dup will still cut %d frames but the seam may sit mid-"
            "token", covered, t_tail, covered)

    patched_video = video.clone()
    patched_video[:, :, :t_tail] = tail_video[:, :, :t_tail].to(
        device=patched_video.device, dtype=patched_video.dtype)

    patched_audio = audio.clone()
    tail_audio = anchor.get("audio_latent")
    audio_pin_t = 0
    if tail_audio is not None and int(tail_audio.shape[-1]) > 0:
        audio_pin_t = min(int(tail_audio.shape[-1]), int(patched_audio.shape[-1]))
        if audio_pin_t > 0:
            patched_audio[..., :audio_pin_t] = tail_audio[..., :audio_pin_t].to(
                device=patched_audio.device, dtype=patched_audio.dtype)

    samples = latent["samples"]
    out = dict(latent)
    out["samples"] = _nested(patched_video, patched_audio, samples)

    seam = clamp_seam_min_mask(SEAM_MIN_MASK if seam_min_mask is None else seam_min_mask)
    release = clamp_seam_release_mask(
        REPLAY_EXIT_MASK if seam_release is None else seam_release)
    weights = prefix_token_weights(t_tail, seam_min=seam, release=release)
    video_mask = _spatial_video_mask(
        int(patched_video.shape[2]),
        t_tail,
        height=int(patched_video.shape[3]),
        width=int(patched_video.shape[4]),
        device=patched_video.device,
        dtype=torch.float32,
        weights=torch.tensor(weights, dtype=torch.float32),
    )
    audio_mask = _soft_audio_mask(patched_audio, audio_pin_t)
    out["noise_mask"] = _nested(video_mask, audio_mask, samples)
    out[PREFIX_STEPS_KEY] = int(t_tail)
    out[CONTINUE_SEAM_KEY] = float(seam)
    out[CONTINUE_RELEASE_KEY] = float(release)
    # ★ 钉住的这几帧在**稀疏注意力**下得不到特殊待遇（2026-12-11 查上游 + 查本机图）。
    #   社区里针对这件事的做法叫 "sparse hold"（ComfyUI-H3-Motion-Context：接缝附近
    #   carried head + 之后 24 帧保持 dense）。core 0.48.1 的 BlockSparseAttention
    #   没有这个开关：它的 ``dense_blocks`` 是**transformer 层号**（comfy_extras/
    #   nodes_sparse_attention.py:248 取 transformer_options["block_index"]，而该值由
    #   comfy/ldm/minimax/model.py:666 逐层写入），不是 token 区间；它的 sink 精确 KV
    #   只覆盖 video 段**之前**的条件前缀，不含被钉住的视频行。
    #   所以在这张图上能动的只有 start_percent（前若干比例整层走 dense）。本包不去
    #   补这个开关——那要改 core 的稀疏内部分支，超出一个自定义节点该碰的边界。
    log("latent continue: pinned %d video tokens (%d frames) + %d audio ticks; "
        "mask %s head %.2f -> seam %.2f",
        t_tail, covered, audio_pin_t,
        str(HANDOFF_PROFILE).strip().lower(),
        weights[0] if weights else 0.0, weights[-1] if weights else 0.0)
    return out, t_tail, audio_pin_t


# ---------------------------------------------------------------------------
# 逐 step 重绘掩码（借鉴 ComfyUI_MiniMaxH3_Director 的 _PrefixRemask，Apache-2.0）
#
# 静态 noise_mask 的问题不是"锁不锁"，而是"从头锁到尾用的是同一个值"。
# 采样第 1 步时 x 几乎是纯噪声，把前缀硬锁成上一段的真实帧，等于要求模型在
# 一片噪声里先认出一帧画面；采样最后几步时模型已经收敛，此时前缀若还是
# head=1.0（随便重画），模型就会把「上一段的真实结尾」当成可改区域描一遍
# —— 于是接缝那一帧不是被钉住，而是被重新想象了一次。
#
# 改成随 σ 缩放。采样从高噪走到低噪，比值前期约 0.8、末段趋近 0。
#
# 2026-12-11 改了方向：原来是「静态权重 × 比值，再按 seam_min 兜底」，于是末段
# 整个窗都被压到 seam_min —— 可窗的另一侧（自由区）始终是 1.0，这一压等于在
# 采样收敛、像素已定的那几步把接缝处的跳变重新造出来（0.10 -> 1.00）。现在
# "release" 档把早期自由**加在静态曲线之上**（高 σ 抬向 1.0，低 σ 回到曲线本身），
# 静态曲线本身绝不许跌破，接缝那一端的放行因而贯穿整个采样。
# 旧逻辑要解决的"末段还在重画上一段结尾"已经不存在了 —— 窗头本来就钉在 seam_min。
# ---------------------------------------------------------------------------


def _schedule_values(sigmas):
    """Descending, deduped, finite, non-negative sigma values."""
    if torch.is_tensor(sigmas):
        raw = sigmas.detach().float().reshape(-1).cpu().tolist()
    else:
        raw = list(sigmas or ())
    return tuple(sorted({float(v) for v in raw
                         if math.isfinite(float(v)) and float(v) >= 0.0},
                        reverse=True))


def next_sigma_ratio(current, sigmas):
    """``next_sigma / current_sigma`` in [0, 1] -- 1 early in sampling, 0 at the end."""
    cur = float(current)
    if not math.isfinite(cur) or cur <= 0.0:
        return 0.0
    tol = max(1e-7, abs(cur) * 1e-6)
    for cand in _schedule_values(sigmas):
        if cand < cur - tol:
            return max(0.0, min(1.0, cand / cur))
    return 0.0


def live_prefix_weights(prefix_steps, ratio, seam_min=None,
                        taper_steps=SEAM_TAPER_TOKENS, lift=1.0, release=None):
    """Per-step prefix weights: the static curve plus extra freedom early.

    Under ``profile="release"`` the step scaling is applied *above* the static curve
    (high sigma lifts every token toward full redraw, and the curve is what remains
    once sigma is low), never below it. The old rule -- static value times
    ``next_sigma/current_sigma``, floored at ``seam_min`` -- drove the whole window
    down to that floor by the last steps, which put the 0.10 -> 1.00 control step
    back precisely where the output stops moving and therefore decides the pixels.
    With the far end of the window already held deep statically, "lock it late" is no
    longer doing anything useful; what the early steps want is room to redraw.

    ``profile="legacy"`` keeps the original scale-toward-floor rule bit for bit.
    """
    floor = clamp_seam_min_mask(SEAM_MIN_MASK if seam_min is None else seam_min)
    ratio = max(0.0, min(1.0, float(ratio)))
    lift = max(0.0, min(1.0, float(lift)))
    legacy = str(HANDOFF_PROFILE).strip().lower() == "legacy"
    out = []
    for base in prefix_token_weights(prefix_steps, taper_steps, seam_min=floor,
                                     release=release):
        base = max(0.0, min(1.0, float(base)))
        if legacy:
            value = base * ratio
            out.append(max(0.0, min(1.0, max(floor, value) if floor > 0.0 else value)))
            continue
        out.append(base + (1.0 - base) * ratio * lift)
    return tuple(out)


def _unbind_mask(mask):
    """The (video, audio) pair inside a possibly-nested mask."""
    if torch.is_tensor(mask):
        return [mask]
    if hasattr(mask, "unbind"):
        return list(mask.unbind())
    if hasattr(mask, "tensors"):
        return list(mask.tensors)
    if isinstance(mask, (tuple, list)):
        return list(mask)
    return None


class _PrefixRemask:
    """Per-step prefix redraw weights, installed as a model denoise-mask hook.

    Any shape it does not recognise is handed straight back untouched -- a wrong
    guess about the mask layout must degrade to the static mask, never to a
    corrupted frame.
    """

    def __init__(self, prefix_steps, sigmas, video_shape, seam_min=None, release=None):
        self.prefix_steps = max(0, int(prefix_steps))
        self.sigmas = _schedule_values(sigmas)
        self.video_shape = tuple(int(x) for x in video_shape)
        self.seam_min = clamp_seam_min_mask(SEAM_MIN_MASK if seam_min is None else seam_min)
        self.release = clamp_seam_release_mask(
            REPLAY_EXIT_MASK if release is None else release)
        self.steps_seen = 0

    def _weights(self, sigma, extra_options=None):
        schedule = self.sigmas or _schedule_values(
            (extra_options or {}).get("sigmas", ()))
        ratio = next_sigma_ratio(sigma, schedule)
        return torch.tensor(
            live_prefix_weights(self.prefix_steps, ratio, self.seam_min,
                                release=self.release),
            dtype=torch.float32)

    def _write(self, mask, weights):
        """Write along the temporal axis of a 5D [B,C,T,H,W] video mask."""
        n = min(int(weights.numel()), int(mask.shape[2]), self.prefix_steps)
        if n < 1:
            return mask
        out = mask.clone()
        view = [1] * out.ndim
        view[2] = n
        sl = [slice(None)] * out.ndim
        sl[2] = slice(0, n)
        out[tuple(sl)] = weights[:n].to(device=out.device, dtype=out.dtype).view(*view)
        return out

    def denoise_mask_function(self, sigma, denoise_mask, extra_options=None):
        self.steps_seen += 1
        try:
            weights = self._weights(sigma, extra_options)
            # H3 packs the AV latent into [B,1,elems]; the video stream is the
            # first ``prod(video_shape[1:])`` of it.
            if (torch.is_tensor(denoise_mask) and denoise_mask.ndim == 3
                    and len(self.video_shape) == 5):
                elems = int(math.prod(self.video_shape[1:]))
                if int(denoise_mask.shape[-1]) < elems:
                    return denoise_mask
                packed = denoise_mask.clone()
                video = packed[..., :elems].reshape(self.video_shape)
                video = self._write(video, weights)
                packed[..., :elems] = video.reshape(
                    packed.shape[0], 1, elems).to(dtype=packed.dtype)
                return packed
            if torch.is_tensor(denoise_mask) and denoise_mask.ndim == 5:
                return self._write(denoise_mask, weights)
            streams = _unbind_mask(denoise_mask)
            if streams and torch.is_tensor(streams[0]) and streams[0].ndim == 5:
                video = self._write(streams[0], weights)
                rest = list(streams[1:])
                if rest:
                    return _nested(video.to(dtype=streams[0].dtype), rest[0],
                                   denoise_mask)
                return video.to(dtype=streams[0].dtype)
            return denoise_mask
        except Exception as exc:                     # never break a render
            log("seam remask: 本步回退静态掩码（%s）", exc)
            return denoise_mask


def install_prefix_remask(model, prefix_steps, sigmas, video_shape, seam_min=None,
                          release=None):
    """Return ``(model_with_hook_or_the_original, state_or_None)``.

    The model is *cloned*: a denoise-mask hook is per-render state, and writing
    it onto the caller's model would leak it into every later segment (and into
    the first segment, which has no prefix at all).
    """
    if model is None or int(prefix_steps or 0) < 1:
        return model, None
    if not callable(getattr(model, "clone", None)):
        return model, None
    try:
        patched = model.clone()
        if not callable(getattr(patched, "set_model_denoise_mask_function", None)):
            return model, None
        state = _PrefixRemask(prefix_steps, sigmas, video_shape, seam_min=seam_min,
                              release=release)
        patched.set_model_denoise_mask_function(state.denoise_mask_function)
        setattr(patched, "_marquee_prefix_remask", state)
        log("seam remask: 已安装逐 step 掩码（前缀 %d token，seam_min %.2f，"
            "接缝端释放 %.2f）",
            state.prefix_steps, state.seam_min, state.release)
        return patched, state
    except Exception as exc:
        log("seam remask: 安装失败，本次用静态掩码（%s）", exc)
        return model, None


def uninstall_prefix_remask(model):
    """Drop the hook so the clone can be garbage collected after the segment."""
    if model is None:
        return
    state = getattr(model, "_marquee_prefix_remask", None)
    if state is not None:
        try:
            state.steps_seen = 0
            delattr(model, "_marquee_prefix_remask")
        except Exception:
            pass
    try:
        options = getattr(model, "model_options", None)
        if isinstance(options, dict):
            options.pop("denoise_mask_function", None)
    except Exception:
        pass


def _refine_seed(pack, first_pass_seed):
    """The seed the refine pass samples on.

    ``跟随一采`` is the default and the safe one: the second pass then walks the
    same noise trajectory as the first, so it reads as *continuing to converge on
    the same image* rather than as a second opinion on it. ``一采+1`` and
    ``独立种子`` deliberately break that, which is what you want when the point of
    the refine pass is to shake a detail loose.
    """
    mode = pack.get("seed_mode") or REFINE_SEED_FOLLOW
    if mode == REFINE_SEED_INDEPENDENT:
        return int(pack.get("seed") or 0)
    if mode == REFINE_SEED_OFFSET:
        return (int(first_pass_seed) + 1) % (1 << 63)
    return int(first_pass_seed)


def _refine_sampler(settings, pack):
    """The SAMPLER object for the refine pass. Follows pass 1 by default."""
    name = pack.get("sampler")
    if not name:
        return settings["sampler"]
    return comfy.samplers.sampler_object(name)


def _video_spatial(samples):
    """Return ``(latent_h, latent_w)`` for a video tensor or H3 AV NestedTensor."""
    if samples is None:
        return None
    video = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
    if not torch.is_tensor(video) or video.ndim < 4:
        return None
    return (int(video.shape[-2]), int(video.shape[-1]))


def _upscale_av_latent(upscale_model, samples, width, height):
    """Upscale an H3 video or AV latent using ComfyUI v0.50 native 3D upscaler."""
    if MiniMaxH3LatentUpscaleWithModel is None:
        raise RuntimeError(
            "3D 潜空间放大需要 ComfyUI v0.50+ 的 MiniMaxH3LatentUpscaleWithModel 节点。")
    out = MiniMaxH3LatentUpscaleWithModel.execute(
        model=upscale_model,
        samples={"samples": samples},
        width=int(width),
        height=int(height),
    )[0]
    return out["samples"]


def _upscale_positive_keyframes(upscale_model, positive, width, height):
    """Clone ``positive`` and upscale any ``minimax_keyframes`` video latents to ``width x height``."""
    target = (int(height) // 16, int(width) // 16)
    updated = []
    for cond_tensor, meta in positive:
        new_meta = dict(meta) if isinstance(meta, dict) else meta
        kfs = new_meta.get("minimax_keyframes") if isinstance(new_meta, dict) else None
        if kfs:
            new_kfs = []
            for kf in kfs:
                nkf = dict(kf)
                kf_lat = nkf.get("latent")
                if kf_lat is not None and _video_spatial(kf_lat) != target:
                    nkf["latent"] = _upscale_av_latent(upscale_model, kf_lat, width, height)
                new_kfs.append(nkf)
            new_meta["minimax_keyframes"] = new_kfs
        updated.append([cond_tensor, new_meta])
    return updated


def refine_samples(settings, samples, positive, seed):
    """Optional second sample pass (and/or v0.50 native 3D latent upscale).

    Returns ``(samples, note)`` — ``note`` is empty when refine is off, which is
    the case that has to stay byte-identical to the old behaviour.

    The pass reuses pass 1's conditioning wholesale: it carries the
    ``minimax_keyframes`` pins that lock a segment's opening to the previous
    segment's tail, so refining cannot drift the seam. It deliberately does NOT
    carry pass 1's ``noise_mask`` — that mask existed to protect the *replayed*
    prefix while it was being generated, and by the time we are here that prefix
    is a finished picture, not an input to protect.
    """
    pack = settings.get("refine")
    if not isinstance(pack, dict):
        return samples, ""
    sigmas = pack.get("sigmas")
    upscale_model = pack.get("latent_upscale_model")
    up_w = int(pack.get("upscale_width") or 0)
    up_h = int(pack.get("upscale_height") or 0)
    do_upscale = upscale_model is not None and up_w > 0 and up_h > 0
    if sigmas is None and not do_upscale:
        # Wired but no schedule and no upscale: treat as off rather than sampling
        # with pass 1's sigma table, which would be a full re-generation at denoise=1.
        return samples, ""

    # ★ 二采前清显存（可选，默认关；借鉴 AIMixer/ComfyUI_MiniMaxH3_Director
    #   的 clear_vram_before_refine）。同一段里一采的 UNET 还驻留着，二采紧接着
    #   就开始 —— 接了另一套「二采模型」时两套同时在显存里，峰值就在这里。
    #   卸载后 ComfyUI 按需重载，代价是每段多一次加载，所以做成开关而不是默认。
    #   这是显存策略，不进缓存键（session.segment_key 逐项枚举 refine 字段）。
    vram_note = ""
    if pack.get("clear_vram"):
        free_between_segments(unload_models=True)
        vram_note = "二采前已卸载模型"
        log("refine: 二采前卸载模型（clear_vram）")

    upscale_note = ""
    if do_upscale:
        samples = _upscale_av_latent(upscale_model, samples, up_w, up_h)
        if sigmas is not None and positive:
            positive = _upscale_positive_keyframes(upscale_model, positive, up_w, up_h)
        if env_int("MARQUEE_RELEASE_TE_RAM", 1, 0, 1):
            try:
                _release_patcher_ram(upscale_model)
            except Exception:
                pass
            try:
                comfy.model_management.soft_empty_cache()
            except Exception:
                pass
        upscale_note = "3D latent upscale → %dx%d" % (up_w, up_h)
        log("refine: %s", upscale_note)
        if sigmas is None:
            return samples, (upscale_note + ("；" + vram_note if vram_note else ""))

    passes = max(1, int(pack.get("passes") or 1))
    base_model = pack.get("model") or settings["model"]
    sampler = _refine_sampler(settings, pack)
    refine_seed = _refine_seed(pack, seed)

    notes = []
    # ★ 2026-12-01：TeaCache 的步数守卫必须按**这一趟的** sigmas 推导。
    #   以前直接传 ``settings``，而 ``settings["sigmas"]`` 是**一采**的噪声表；
    #   二采用的是另一条更短的 schedule（典型 20 步一采 / 8~10 步二采）。
    #   于是 ``total_steps`` 被算大，``end_step=-2`` 展开成 "倒数第 2 步" 时
    #   整体后移 —— 缓存会打到本该真实 forward 的末几步上，而末几步正是定
    #   细节的步。三处口径（总步数 / 起止守卫 / 实际 schedule）现在同源。
    refine_settings = dict(settings, sigmas=sigmas)
    for i in range(passes):
        # A fresh noise object per pass: two passes sharing one seed would
        # start from literally the same noise, which is not "more refining",
        # it is the same step twice.
        #
        # TeaCache：每个 pass 是一次独立的 sample()，state 必须新建 ——
        # 共享 state 会让第二个 pass 的 step_idx 接着第一个往下数，
        # end_step 的负偏移整体算错，缓存打到不该打的步上。
        # 阈值 = 0（默认）时 wrap() 原样返回同一个 model，行为不变。
        model, tc_state = teacache_mod.wrap(base_model, refine_settings)
        guider = Guider_Basic(model)
        guider.set_conds(positive)
        try:
            out = SamplerCustomAdvanced.execute(
                noise=Noise_RandomNoise(refine_seed + i),
                guider=guider,
                sampler=sampler,
                sigmas=sigmas,
                latent_image={"samples": samples},
            )[0]
            samples = out["samples"]
            del out
        finally:
            del guider, model
            teacache_mod.release(tc_state)
            note = teacache_mod.counts_note(tc_state)
            if note:
                notes.append("pass %d：%s" % (i + 1, note))
                log("refine teacache: pass %d %s", i + 1, note)
            warn = teacache_mod.reuse_warning(tc_state)
            if warn:
                # 精修这一趟本来就是去买高频的，跳掉一半等于白跑一遍显存。
                notes.append("pass %d 真实去噪 %d/%d（低于一半）" % (
                    i + 1, tc_state.real_count, tc_state.step_idx))
                log("⚠ refine teacache: pass %d %s", i + 1, warn)
            tc_state = None

    if hasattr(sigmas, "shape"):
        shape = "x".join(str(int(s)) for s in sigmas.shape)
    else:
        try:
            shape = "%d steps" % len(sigmas)
        except TypeError:                                    # pragma: no cover
            shape = "?"
    note = "%d pass(es), sigmas %s, %s" % (
        passes, shape,
        "跟随一采模型" if pack.get("model") is None else "二采模型")
    if upscale_note:
        note = upscale_note + "；" + note
    if vram_note:
        note += "；" + vram_note
    if notes:
        note += "；teacache " + "；".join(notes)
    return samples, note


def _gb(value):
    """给日志用的字节读数；``None`` 必须说成"未知"，不许印成 0。"""
    return "未知" if value is None else "%.1f GB" % (value / 2 ** 30)


#: 与 "illegal memory access" 同族的另外**五个**签名（2026-12-21 实测）。
#:   * ``cuDNN_STATUS_EXECUTION_FAILED`` —— 14:28 那次**第一个**异常就是它，
#:     紧接着在清理阶段（节点包外面）的第一次 CUDA 同步上才浮出 illegal access；
#:   * ``CUSOLVER_STATUS_EXECUTION_FAILED`` —— 14:52 那次**第一个**异常：一次
#:     线性代数（特征分解）调用失败，随后浮出 device-side assert；
#:   * ``device-side assert`` —— 同族，措辞里带这个短语；
#:   * ``hostbuf_file_reader_read failed`` / ``HostBuffer.truncate failed`` ——
#:     aimdo 权重搬运层**自己**的返回值检查（16:23 / 12-20 15:24 各实测一次）。
#: 只认这五个，不把别的 CUDA 错误套进来。
#:
#: ★ 下面这个元组必须**保持成纯字面量**：``tests/test_director_flow_v21.py`` 的
#:   抽取 harness 只会把「可 literal_eval 的模块级常量」自动搬进命名空间，元组里
#:   一旦引用别的名字就搬不动 —— 那个 harness 正好会拦下来提醒，但那是别人的
#:   报错，不是这里该留的坑。同名的两个常量与元组里的字面量必须一致，
#:   ``tests/test_v71_seam_release_audio_qc.py`` 钉住了这一条。
_CUDA_ALIAS_CUSOLVER = "cusolver"
_CUDA_ALIAS_DEVICE_ASSERT = "cuda error: device-side assert"
#: ★ 2026-12-21 16:23 补的第四族：aimdo 自己**报名字**的搬运失败。
#:   前一版只认三个签名，于是这一趟本包**全程没开口**（日志里没有 ``[x]`` 那行），
#:   用户拿到的是 ComfyUI 的通用文案「请更新 GPU 驱动程序」—— 正是最该说话的一次。
_CUDA_ALIAS_HOSTBUF_READ = "hostbuf_file_reader_read failed"
_CUDA_ALIAS_HOSTBUF_TRUNCATE = "hostbuffer.truncate failed"
_CUDA_FATAL_ALIASES = (
    "cudnn_status_execution_failed",
    "cusolver",
    "cuda error: device-side assert",
    "hostbuf_file_reader_read failed",
    "hostbuffer.truncate failed",
)


def _exception_chain_text(exc, depth=6):
    """The messages of ``exc`` and everything it was raised from.

    Python keeps the "during handling of the above exception" chain in
    ``__context__`` / ``__cause__``. A sticky CUDA error often only shows up
    **later** in that chain than the message the caller sees, so a diagnostic
    that reads one string misses it.
    """
    out = []
    seen = set()
    node = exc
    while node is not None and depth > 0 and id(node) not in seen:
        seen.add(id(node))
        try:
            out.append(str(node).lower())
        except Exception:                                     # noqa: BLE001
            pass
        node = node.__cause__ or node.__context__
        depth -= 1
    return "\n".join(out)


def _exc_frame_markers(exc, depth=6):
    """沿异常链把栈帧的**函数名与文件名**收成一个小写集合。

    消息文本分不出"崩在流水线的哪一站"：12:44 / 14:28 / 15:54 三趟的
    ``illegal memory access`` 一字不差，而站点分别是文本编码器、VAE conv3d、
    VAE ``blend`` —— 只有帧里写着。只读 ``__traceback__``，不格式化、不打印，
    摸不到就返回空集（诊断退回通用那一档，绝不瞎猜站点）。
    """
    names = set()
    node = exc
    while node is not None and depth > 0:
        tb = getattr(node, "__traceback__", None)
        while tb is not None:
            try:
                code = tb.tb_frame.f_code
                names.add(code.co_name.lower())
                names.add(os.path.basename(code.co_filename).lower())
            except Exception:                                     # noqa: BLE001
                pass
            tb = tb.tb_next
        node = node.__cause__ or node.__context__
        depth -= 1
    return names


def _is_oom(exc):
    """是不是显存/内存耗尽（**含 Windows 的提交额度耗尽**）。

    ComfyUI 抛的是 ``torch.OutOfMemoryError``（``RuntimeError`` 的子类），但不同
    torch 版本、以及 CUDA 分配器自己抛的消息措辞不一，所以按关键字判定，别只认
    一个类型名。

    ★ 2026-12-05：这里原来只认 ``out of memory``，于是**提交额度耗尽整条漏网**。
    Windows 给 safetensors 读进来的权重记账用的是提交上限（物理内存 + 页面文件），
    超了抛的是 ``OSError: 页面文件太小，无法完成操作。 (os error 1455)`` ——
    既不是 ``RuntimeError`` 也不是 ``OutOfMemoryError``，调用方那一句
    ``except RuntimeError`` 根本接不住。同场崩还有更狠的一种形态：torch_cpu.dll
    里 0xc0000005，进程连异常都不给（16:11 那次就是这样没的）。

    所以这里同时认类型与措辞，而调用方**不能**只 ``except RuntimeError``。
    """
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    text = str(exc).lower()
    if "out of memory" in text:
        return True
    # ★ 2026-12-10：cuBLAS 建 handle 失败是 ``CUBLAS_STATUS_ALLOC_FAILED``（= 1），
    #   措辞里没有 "out of memory"，于是 09:41 那次整条漏网 —— 它要的是 pinned 主机
    #   内存，而那时可用物理内存只剩 1.74 GB。紧跟其后的是 aimdo 的
    #   ``malloc_graph_abort`` 失败（"aimdo memory compile error"），再往后就是
    #   ``Fatal Python error: Aborted``：服务直接挂，没有第二次机会。这两个签名必须
    #   走 ``reclaim_ram()`` 那条自愈路径，而不是原样抛给 execution.py 去清理。
    if "cublas handle creation error" in text or "aimdo memory compile error" in text:
        return True
    if isinstance(exc, OSError):
        if getattr(exc, "winerror", None) == 1455:
            return True
        if any(m in text for m in ("页面文件太小", "paging file",
                                   "not enough memory", "无法完成操作")):
            return True
    return False


def _cuda_illegal_access_message(exc):
    """CUDA 非法访存的一句**可执行的**诊断；不是这类崩溃 → 空串。

    ★ 这条诊断**只报观测到的事实，不下根因结论**（2026-12-21）。

    本机 2026-12-21 同一族崩过**十二次**（11:59 / 12:01 / 12:44 / 14:28 / 15:24 /
    15:54 / 16:23 / 17:08 / 17:31 / 17:52 / 17:53 / 18:02），除 17:31 那趟报的是 ``an illegal
    instruction``，其余全是 ``CUDA error: an illegal memory access`` 收场，都落在
    **模型前向**里，但站点与报错帧五花八门（14:28 与 18:02 都落在视频 VAE 的 conv3d 上）、
    模型两个、量化布局两种、稀疏两种、注意力后端两种：

    * 11:59：Krea2 扩散模型采样第 5/8 步（``comfy/ldm/krea2/model.py:219`` 的
      注意力前向），``NUM_STREAMS=2``，报错帧是 ``prefetch_queue_pop → core()``
      里的 block forward；
    * 12:01：H3 文本编码器前向（``comfy/text_encoders/llama.py:1169``），
      ``NUM_STREAMS=2``，报错帧是 ``prefetch_queue_pop → pin_modules →
      sync_stream → wait_stream → record_event``；
    * 12:44：H3 文本编码器前向，``NUM_STREAMS=0``（启动参数已带
      ``--disable-async-offload``），报错帧是 TE 前向**已经返回之后**
      ``sd1_clip.py:69`` 的那次 D2H 拷贝。
    * 14:28：第一个异常是 cuDNN 执行失败，落在**参考图条件化**的
      ``minimax_h3.py:328 vae.encode``；illegal access 在包外的清理路径
      （``execution.py:577 reset_cast_buffers``）才浮出 —— 见下面 cuDNN 那一档。
    * 15:24：**稀疏已退回 Sol-Attn** 的一趟（v5 工作流）。前两步跑完
      （第 1 步 dense 45.6s、第 2 步 sparse producer 65.4s），第 3 步跑了 22 秒崩，
      报错帧停在 ``nodes_sparse_attention.py:101 float(sigmas[0])`` —— 那是一次
      CPU 侧读张量，同样只是同步点。**这一趟把"退回 Sol 就不崩"证伪了。**
    * 15:54：**Spark-Attn** + 拆分 off 的一趟（本包新加的开工检查行当场把它读出来了，
      所以这一趟不是 v5/v6）。崩在 ``minimax/vae.py:713`` ``blend`` 里那句
      ``torch.arange``，**整趟只跑了 4.23 秒、一个采样步都没开始** ⇒ 这一站稀疏
      注意力压根没上场，走的是上面**单独一档**措辞。
    * 16:23：包看到的**第一个**异常不是 illegal access，而是 aimdo 自己抛的
      ``RuntimeError: hostbuf_file_reader_read failed``（``comfy_aimdo/host_buffer.py:78``，
      在 DiT MLP 权重的流式搬运上）；illegal access 要等到包外
      ``execution.py:577 reset_cast_buffers`` 的同步才浮出 —— 与 14:28 同形。
      旧元组只认三个签名，于是这一趟本包**全程没开口**。★ 关键对照细节：
      它 ``min_tokens=20000`` 而序列是 38889 tokens，``sparse producer path``
      照样打了一次 ⇒ 这一趟**不是** dense 对照，稀疏真的上场了。步时行「一采：3 次去噪
      调用，最快 32.6 / 中位 45.7 / 最慢 55.6 秒，累计 2.2 分钟」⇒ **前 3 步跑完、第 4 步
      崩**（不是此前记的"第 3 步"；15:24 才是 2 步崩在第 3 步）。这趟在 Desktop 后端上。
    * 17:08：与 16:57 那一趟**同一段、同一颗种子、同一条路径** —— 都是
      ``repairing segment 1 of 'v1' (ending pinned)``、seed 349836402982245、
      43075 tokens、``ref_multiview=replace``，只差 ``min_tokens``（那边 1048576、
      这边 20000）。死相是 ``0/6 [00:28]``：第 1 步的 dense 窗里，
      ``sigma 1 outside the start/end window`` 之后**一条** ``sparse producer path``
      都没打，报错帧还是 ``nodes_sparse_attention.py:101 float(sigmas[0])``。
      ⇒ 这一趟既没定罪稀疏、也没定罪参考图；它打破的是另一条旧账 ——
      "崩的都是本进程第 1 个 job"（这是 16:48 重启后同进程的**第 2 个** job）。
      正因如此包现在把"本进程第 N 次执行"打进开工检查里。
    * 17:31：**唯一一颗字面不同的** —— ``CUDA error: an illegal instruction was
      encountered``（不是 illegal memory access）。这趟与 Run C 只差
      ``ModelAttentionBackend``（kitchen INT8 → ``pytorch attention``），其余逐字相同。
      死相在**一采末尾**：进度条 ``1/6 [01:38, 98.10s/it]`` 走到 ``5/6 [04:32]`` 就断、
      ``6/6`` 那格没出现（Run C 用同样的重定向方式打过），而包自己的步时行却记到
      **6 次去噪调用**（最快 3.4 / 中位 49.6 / 最慢 98.1 秒，累计 5.1 分钟）——
      这两样**对不齐，我没解释掉**；能确定的只有崩在 ``audio latent`` 体检**之前**。
      按步时行看，它与 kitchen 那两趟的累计**同为
      5.1 分钟**（Run A 49.3/50.3/53.0，Run C 47.0/49.2/65.3），差别只在步型：
      第一格 98.1 s 对 kitchen 的 51.65 / ~52 s，被后面的快步补平；``sparse producer
      path: 43075 tokens`` 照旧上场（稀疏没被这颗旋钮压掉）。之后包先看到的
      是 aimdo 的 ``hostbuf_file_reader_read failed``，清理同步上才浮出上面那句 ——
      站点与 14:28 / 16:23 同形。
      ⇒ ★ 这颗旋钮**已经落过一刀，落点是「没有任何可观测收益」**：只读第一格进度条
      会误判成「慢近一倍」，按包自己的一采累计看它没变慢，也没跑完、也没 OOM
      （各 n=1）。它既没被定罪也没洗清，别再把它当「还没试的止血开关」。
    * 17:52 / 17:53 / 18:02：**Desktop 托管后端**上的三趟（三个进程，各自「本进程第 1
      次执行」；pid 16364 / 25268 / 20532），同一份工作流：5 段、``segment 1: 294
      frames (12.25s)``、lcm + 6 步、TeaCache 关、``unload_every=0``、``NUM_STREAMS=0``、
      那批 38885／38889 tokens 的参考图、**同一个 checkpoint**
      （``minimax_h3_ref2va_pruned_int8_convrot.safetensors`` —— 与本会话 16:57 / 17:08 /
      17:10 / 17:31 四趟逐字相同，所以模型不是这几趟的混杂因素）。三趟的可见差别只有
      拆分档与稀疏方法：
      * 17:52 = 拆分 **replace** + **spark-attn**（keep_percent=20 min_tokens=20000）⇒
        死在**参考图条件化**，``0/6`` 一个采样步都没开始，包先看到的是 illegal access
        本身（不是 hostbuf）。最内层帧在视频 VAE 编码的 conv3d 上（``comfy/ldm/minimax/
        vae.py:676 _adaptive_encode → :745 tiled_encode → :649 _encode_moments → :108 →
        comfy/ops.py:704 _conv_forward``）—— 与 14:28 同一 op 族。
        ★ 这一趟是「拆分=replace 的都过了这一站」这条相关的**第一个反例**（见下）。
      * 17:53 = 拆分 **replace** + **sol-attn**（tau=1.0 extra_tokens=256 min_tokens=20000）
        ⇒ 过了这一站，``sparse producer path: 38889 tokens`` 在 ``1/6 [00:46, 46.12s/it]``
        之后打了一次，包自己的步时行「一采：2 次去噪调用，最快 21.9 秒、中位 46.1 秒、
        累计 1.1 分钟；视频 token 30450」⇒ **前 2 步跑完、第 3 步崩**（与 15:24 同步，
        比 16:23 早一步；包先看到的是 aimdo ``hostbuf_file_reader_read failed``，站点在
        稀疏 producer 的 ``qkv_proj`` 搬运上 —— 见上面 hostbuf 那一档）。
      * 18:02 = 拆分 **off** + **spark-attn** ⇒ 又死在**参考图条件化**（``0/6``），
        最内层帧仍是 ``minimax/vae.py`` 的 conv3d 那一族。⇒ 它把 off 那一侧补成 4/4。
      ★ **归属要说清楚**：这三趟（以及 15:24 / 15:30 / 16:23）都在 Desktop 的后端上，
      本会话 16:57 之后那四趟（16:57 / 17:08 / 17:10 / 17:31）在**自己起的命令行后端**上
      （日志重定向是 GBK，UTF-8 grep 抓不到中文行 —— 别再据此判"没有步时行"）。
      ⇒ 于是「哪批参考图」「哪个后端进程」「单段还是 5 段」这几件事在今天的样本里
      **完全绑在一起**，谁按的 Queue 也无法从日志分辨。

    ★ **同一条对照线的三趟（16:57 / 17:08 / 17:10，全部本机日志实证）**：
      A ``min_tokens=1048576`` 每步留在 dense（日志两条 dense 通知、零条
      ``sparse producer path``）6/6 走完 5:01、整趟 510s 成功；C 换新进程重跑
      ``min_tokens=20000``，``sparse producer path: 43075 tokens, sinks
      (0, 198)/(181, 198)`` 真的上场，6/6 走完 5:21、整趟 785s 成功；
      B 夹在中间死在第 1 步。⇒ **稀疏 / dense 这一刀没把成败切开**：两种设置
      在"各自进程第一个 job"上都跑完过 6/6。★ 这三趟用的是**替位参考图**
      （原图已不在 ``D:/input``），所以只能回答采样层跑不跑得完，
      **不能**拿来判画面、拼缝、声音的质量。

    从这十二条能确定的只有一件事：**报错帧不是出错点**，它是 sticky error 的
    第一个同步点。**越界的确切位置没有定论** —— 旧版本把这条诊断写成
    "DynamicVRAM 的异步权重搬运（cast_modules_with_vbar）"，那是照着 11:59/12:01
    那两个报错帧猜的：12:44 那一跑把异步搬运流整个关掉（``NUM_STREAMS=0``）
    照样崩在同一个位置，把那个猜测证伪了。所以这里不再点名任何根因 ——
    报了就是把人往一条没验证的路上引。同理也不再推任何开关：``--disable-async-offload``
    本机带着崩过、去掉也崩过；页面文件那条本机实测从未成为瓶颈。

    ★ 相关性**出现了第一个反例**（不再是 3 对 4+2，17:52）：多视图拆分 **off** 的四趟
      （12:44 / 14:28 / 15:54 / 18:02）都死在参考图条件化；拆分 **replace** 的十趟里，
      此前八趟（14:52 / 15:24 / 15:30 / 16:23 / 17:08 / 17:31 死进采样，16:57 dense /
      17:10 sparse 整段跑完）都**过了**这一站 —— 但 **17:52 那趟 replace 也死在参考图条件化**
      （spark-attn、``0/6`` 一步没采）。⇒ 这一站的计数从「off 4/4 死、replace 0/6 死」
      变成「off 4/4 死、replace 1/10 死」。拆开拼贴板在多数趟里把死亡点往后推了一步，
      但"打开 replace 就过得了这一站"本机已证伪一次 —— 别再写成确定结论。

    ★ **不重试**：CUDA 上下文一旦 illegal access 就已经损坏（sticky），同进程
      里后续任何 CUDA 调用都会继续报错 —— 本机日志里连 ``reset_cast_buffers``
      的 ``offload_stream.synchronize()`` 都跟着抛，最后 ``Fatal Python error:
      Aborted``，整个进程没的。所以这里只给诊断、原样抛给上层，绝不再跑一次。

    命中条件刻意收窄到"illegal memory access"这几个字（torch 抛的是
    ``torch.AcceleratorError``，``RuntimeError`` 的子类，但 ``_is_oom`` 那套关键
    字不认它）—— 别把无关的 CUDA 错误都套成这个结论。

    ★ 2026-12-21 14:28 补了一族签名：**第一个**异常有时**不是** illegal access，
      而是 ``RuntimeError: cuDNN error: CUDNN_STATUS_EXECUTION_FAILED`` ——
      紧接着在清理路径的第一次 CUDA 同步（``execution.py`` 的
      ``reset_cast_buffers()``）上才浮出 illegal memory access。那条清理路径在
      节点包的**外面**，所以包里这一层只看得到 cuDNN 那一句，照旧按"非法访存"
      的措辞判就会漏判，用户拿到的是 ComfyUI 的通用文案「请更新 GPU 驱动」。
      所以这里多认一族，并**沿异常链**（``__cause__`` / ``__context__``）一起看。
    """
    text = str(exc).lower()
    chain = _exception_chain_text(exc)
    # ★ 17:31 实测到同族的**第二种字面**：``CUDA error: an illegal instruction was
    #   encountered``（那趟把 ``ModelAttentionBackend`` 换成 pytorch，步时行记到 6 次去噪调用之后
    #   包先看到的是 aimdo 的 hostbuf 失败）。上下文一样已经损坏，所以两样都认。
    if any(k in chain for k in (
            "illegal memory access", "cudaerrorillegaladdress",
            "illegal instruction", "cudaerrorillegalinstruction")):
        # 17:31 实测：同族有两种字面。别把 illegal instruction 说成"非法访存" ——
        # 那是把一条没出现过的错误名报给用户。
        label = ("CUDA 非法指令" if ("illegal instruction" in chain
                 and "illegal memory access" not in chain
                 and "cudaerrorillegaladdress" not in chain)
                 else "CUDA 非法访存")
        if "_reference_conditioning" in _exc_frame_markers(exc):
            return (
                label + "：这一趟**一个采样步都没开始** —— 栈里带着 "
                "``_reference_conditioning``，也就是崩在参考图条件化（文本编码器 /"
                " 视频 VAE 编码）里，还没进采样器。\n"
                "★ 稀疏注意力在这一站**根本没上场**：它挂在 DiT 的 attention 块上，"
                "参考图条件化只跑文本编码器与 VAE。所以这一趟既不能算 dense 对照"
                "（v6）失败，也**不能**拿来给稀疏洗清 —— 判对照成不成立的前提是它"
                "先过了这一站、日志里出现 ``step N/6``。\n"
                "本机死在这一站的趟数：拆分 = **off** 的四趟全死在这儿（12:44 在 TE 前向"
                "返回后的 D2H 拷贝、14:28 在 ``minimax/vae.py`` 的 conv3d、15:54 在 "
                "``minimax/vae.py:713`` ``blend`` 里一句 ``torch.arange``、18:02 又在 "
                "``minimax/vae.py:676 _adaptive_encode → :745 tiled_encode → :649 "
                "_encode_moments → :108 → comfy/ops.py:704 _conv_forward``）—— 消息一模一样、"
                "帧四样，这正是**报错帧只是同步点**的现场证据。拆分 = **replace** 的十趟里"
                "九趟过了这一站（14:52 / 15:24 / 15:30 / 16:23 / 17:08 / 17:31 死进采样，"
                "16:57 dense / 17:10 sparse 整段跑完），**17:52 那趟是反例**：带 replace 仍死"
                "在这一站（spark-attn、一步没采）。⇒ 计数是 off 4/4 对 replace 1/10，"
                "**相关性，不是因果**，而且反例已经出现。\n"
                "也不是显存不够：15:54 报错时 VRAM 还剩 7.41 / 8.59 GB，"
                "距 ``MiniMaxH3VideoVAE prepared for dynamic VRAM loading`` 那行 0.9 秒；"
                "17:52 / 18:02 两趟同样在模型刚 staged 完就崩。\n"
                "★ 已经落过、**没换到结果**的三刀：**(a)** 拆分换 replace —— 16:57 / 17:10 "
                "带着它整段跑完，但 17:52 带着同一档仍死在这一站；**(b)** 17:31 把注意力后端"
                "换成 pytorch —— 那一趟过了这一站、死在一采末尾；**(c)** 17:52↔17:53 换过 "
                "Sol-Attn↔Spark-Attn —— spark 那趟死在这一站、sol 那趟过了这一站死在第 3 步，"
                "但这一站**根本不跑稀疏**（上面第一段），所以这个先后顺序没有机理，"
                "别把它读成「换回 sol 就能过」。三刀都别再当「接下来该试的开关」。\n"
                "★ 这一站之后对得最齐的相关是**序列长度 / 参考图那批**（38885／38889 零跑通 "
                "对 43075 四趟两跑通），但它**不能读成因果**：今天的样本把「哪批参考图」「哪个"
                "后端进程」「单段还是 5 段」「谁按的 Queue」四件事**完全绑在一起**，"
                "没有一趟拆开过。⇒ 最省的一刀是"
                "在同一个后端、同一份工作流上**只换参考图**（``D:/input`` 里现成的 "
                "``Qwen_four_view__00054/00069/00056.png`` + ``Krea2_base_00097_.png``）。"
                "v6 与 15:24 只差 ``min_tokens`` 一项 —— 别拿 15:54 当基准，"
                "它俩差了站点和两个控件。\n"
                "CUDA 上下文已经损坏，同进程重试无效 —— 请重启 ComfyUI 后再跑。"
            )
        return (
            label + "：崩在模型前向里。报错那一帧只是**第一个同步点**、"
            "不是出错的地方（sticky error 在这里才被抛出）—— "
            "越界的确切位置**目前没有定论**。\n"
            "本机 2026-12-21 这一族崩过十二趟，**站点并不相同**（11:59 在 Krea2 采样第 "
            "5/8 步、12:01 与 12:44 在 H3 文本编码器前向、14:28 / 15:54 / 18:02 在参考图"
            "条件化的视频 VAE、15:24 在 H3 采样 3/6 步；16:23 在第 4 步（步时行 3 次调用），"
            "但那趟包先看到的是 aimdo 的 hostbuf 失败、走上面另一档；17:08 死在第 1 步的 "
            "dense 窗里；17:31 崩在一采末尾（步时行记到 6 次调用）、字面是 illegal "
            "instruction；17:53 又在第 3 步、同样是 hostbuf 那一档）："
            "两种量化布局、NUM_STREAMS 取 2 与 0 各有、稀疏注意力 Sol-Attn 与 Spark-Attn "
            "各有、注意力后端 kitchen-INT8 与 pytorch 各有 —— "
            "15:24 那一趟**已经退回 Sol-Attn**，cusolver 没再出现，但仍在 "
            "3/6 步崩掉，报错帧换了个地方。所以别把希望寄托在\"换个开关/调参数\"上，"
            "那类路本机都排除过了。\n"
            "还能收窄范围的一步（跑一次就够，崩在段首几分钟内）：\n"
            "  ① 带 CUDA_LAUNCH_BLOCKING=1 再跑 —— 它会指出出错的确切 kernel；\n"
            "★ 已经落过的两刀，都没换到能判读的结果：**(a)** 17:31 把 "
            "``ModelAttentionBackend`` 从 ``comfy kitchen attention``（核心 tooltip 原文："
            "quantized INT8 attention）换成 ``pytorch attention`` —— 那一趟**一采计到 6 次去噪调用**"
            "（包自己的步时行：最快 3.4 / 中位 49.6 / 最慢 98.1 秒，累计 5.1 分钟，"
            "与 kitchen 两趟的累计 5.1 分钟同级，只是第一格 98.1 s 对 kitchen 的 "
            "51.65 s）之后**崩在同一处 aimdo hostbuf 站点**（先 ``hostbuf_file_reader_read "
            "failed``，清理同步上浮出 ``an illegal instruction``，站点与 14:28／16:23 同形）"
            "⇒ 没提速、没跑完、也没 OOM，各 n=1，所以这颗旋钮**既没定罪也没洗清**，"
            "只是确认它不是待做的对照；**(b)** 关不关稀疏（16:57~17:19）**没把成败切开** —— 见下条。\n"
            "★ 「关不关稀疏」这一刀本机已经落过，答案是**没区分开**（16:57~17:19 实测）："
            "同一段、同一颗种子、同走 repairing 路径、各自进程的第一个 job —— "
            "``min_tokens=1048576``（每步 dense）6/6 走完（5:01，整趟 510s 成功）；"
            "``min_tokens=20000``（``sparse producer path: 43075 tokens`` "
            "真的上场）也 6/6 走完（5:21，整趟 785s 成功，音频 absmax 2.140）。"
            "⇒ **别把 v6 那份当止血档**，"
            "它排除的是「稀疏 vs dense」这条假设，不是崩溃本身。n=1 每档，"
            "510s／785s 的差只说明这一趟，不构成速度结论。\n"
            "★ 对照的坑留着：min_tokens=20000 看着像\"拉满了\"，实际拦不住 38889／43075 "
            "tokens 的序列，稀疏照样上场；要当 dense 对照就得比整条序列还大。\n"
            "★ 于是 15:24 崩在第 3 步、16:23 崩在第 4 步这件事**还没有解释**。剩下没对上的"
            "差异有三样，而且今天的样本把它们**绑在一起没法拆开**：参考图那批（38885／38889 "
            "对 43075）、后端进程（Desktop 托管 对 本会话命令行起的）、段数（5 段 对 单段 "
            "repairing）。最省的一刀是只动**其中一样**：在 Desktop 那份 5 段工作流上把四个 "
            "LoadImage 换成 ``D:/input`` 现成的 ``Qwen_four_view__00054/00069/00056.png`` + "
            "``Krea2_base_00097_.png``（就是跑通过两趟的那批 43075）。还崩 ⇒ 与图无关；"
            "跑通 ⇒ 才轮到图。\n"
            "CUDA 上下文已经损坏，同进程重试无效 —— 请重启 ComfyUI 后再跑。"
        )
    alias = ""
    for candidate in _CUDA_FATAL_ALIASES:
        if candidate in text:
            alias = candidate
            break
    if not alias:
        return ""
    if alias == _CUDA_ALIAS_CUSOLVER:
        return (
            "数学库 kernel 失败（cusolver / CUSOLVER_STATUS_EXECUTION_FAILED）。\n"
            "这不是显存不够、也不是 OOM —— 它发生在一次**线性代数**调用上。\n"
            "★ 本机 2026-12-21 复现**两次**（14:52 / 15:30），同一条路："
            "Sparse-Attn 的 key 相似度分组 comfy_kitchen ``sol_attn_chunked`` → "
            "``_key_order_from_carriers`` → ``_group_rows`` → ``torch.linalg.eigh``"
            "（批量对称特征分解）失败，随后 CUDA 上下文损坏、在下一处同步上"
            "浮出 device-side assert。\n"
            "★ **走到这一条 = 面板上选的是 Spark-Attn**，这是代码级判据不是猜："
            "``_group_rows`` 只在 ``reorder`` 为真时被调，而 ComfyUI 的 H3 路径从不传 "
            "``order``，``key_order_from`` 的三处赋值全在 ``if patch.spark_attn`` 分支里"
            "（nodes_sparse_attention.py:268 / 345 / 439）。所以本包日志里"
            "「退回 Sol-Attn」这句方向是对的 —— 但它只消掉 cusolver 这一族。\n"
            "★ 两条出路：① 把稀疏注意力退回 Sol-Attn（本机 15:24 带 Sol 跑，cusolver "
            "确实没再出现）；② 或把 min_tokens 拉到上限（本包样例 v6）—— "
            "``dense_reason`` 的闸门排在选块**之前**，两种方法都被它掐成 dense。\n"
            "★ 报错原文自己还给了一条本机**未验**的：PyTorch 建议用 "
            "``torch.backends.cuda.preferred_linalg_library()`` 换 linalg 后端试试；"
            "这只是厂商提示，不是本机的实测结论。\n"
            "★ 这一类**库级**失败，CUDA_LAUNCH_BLOCKING=1 帮不上忙 —— 它不是 kernel "
            "启动参数错，是库自己算不出来。\n"
            "★ 但上面两条出路只消掉 cusolver 这一族：本机 15:24 带着 Sol-Attn 跑，"
            "cusolver 确实没再出现，却在 3/6 步崩成了 illegal memory access。"
            "所以\"退回 Sol\"是绕开一次具体失败，不等于修好稀疏注意力。\n"
            "CUDA 上下文一旦损坏，同进程重试无效 —— 请重启 ComfyUI 后再跑。"
        )
    if alias in (_CUDA_ALIAS_HOSTBUF_READ, _CUDA_ALIAS_HOSTBUF_TRUNCATE):
        shown = ("hostbuf_file_reader_read failed"
                 if alias == _CUDA_ALIAS_HOSTBUF_READ else "HostBuffer.truncate failed")
        return (
            "CUDA 崩在 **aimdo 的权重搬运层**：aimdo 自己的返回值检查抛了 "
            "``%s``（磁盘 → pinned 主机环 → 显存 的流式搬运失败）。\n"
            "★ 本机 2026-12-21 见到这一族**三回**（16:23 / 17:31 / 17:53）：包能拿到的第一个"
            "异常是搬运层自己点名抛的；更早那几趟，包看到的都是底层库的状态"
            "（cuDNN / cusolver / "
            "illegal access），那只是 sticky error 的第一个同步点。这一趟的 CUDA "
            "状态字（``illegal memory access`` 或 17:31 那种 "
            "``illegal instruction``）同样在**包外**才浮出（``execution.py:577 reset_cast_"
            "buffers``），跟 14:28 一个形状。但**仍不能据此定根因**：上下文若已被"
            "更早的异步越界毒掉，这里的读盘/拷贝同样会失败；12-20 就见过 aimdo 的"
            "二次错误顶掉主异常（``malloc_graph.py:16`` 的 abort 报成 "
            "``aimdo memory compile error``）。\n"
            "★ 报错那一帧在搬**哪一层权重，三回不一样**，别把它读成固定站点："
            "16:23 / 17:31 走 kjnodes ``minimax_nodes.py:31`` 的 fc2 → "
            "``comfy/ops.py:1186 linear_input_act`` → ``cast_bias_weight``；"
            "**17:53 那趟是从稀疏注意力里面出来的** —— "
            "``nodes_sparse_attention.py:361 h3_sparse_attention`` → ``:85 sol_attn_"
            "chunked`` → kitchen ``sol_attn_chunked:3729 produce`` → ``:350 chunks`` 里的 "
            "``attn.qkv_proj`` → ``ops.py:1675 MixedPrecisionOp.forward`` → "
            "``cast_bias_weight`` → ``handle_pin`` → ``cast_maybe_lowvram_patch`` → "
            "``comfy/lora.py:572 prefetch_prepared_value``（LoRA 预取那一层）→ "
            "``cast_to_gathered`` → ``read_tensor_file_slice_into``。"
            "⇒ 这一趟**不能再说「站点在注意力之外」**：搬运调用发生在稀疏 producer 的"
            "分块回调里，搬的是 ``qkv_proj`` 权重。能确定的只有一件：失败点在**权重"
            "流式读取**（aimdo hostbuf），它会被不同层的调用触发。所以这一趟"
            "既不能给稀疏定罪，也不能给它洗清（上下文一坏，谁先同步谁背锅）；"
            "但它是本机第一次「失败点的**调用方**在稀疏 producer 里面」——"
            "这条只记成待查的形状，不算证据。\n"
            "★ 16:23 实测形状：拆分=replace、稀疏=sol-attn 且**真的上场了**"
            "（``sparse producer path: 38889 tokens``，min_tokens=20000 拦不住它 —— "
            "这正是样例 **v5** 的原样配置；v6 那一刀把 min_tokens 拉到 1048576 才是 "
            "dense 对照）、``NUM_STREAMS=0``（启动参数带 --disable-async-offload）、"
            "**前 3 步跑完、第 4 步崩**（步时行「一采：3 次去噪调用，最快 32.6 / 中位 "
            "45.7 / 最慢 55.6 秒，累计 2.2 分钟」）—— 比 15:24 多走一步，**不是**同一形状。"
            "★ 这一趟跑在 **Desktop 托管的后端**上（日志在 ``Comfy Desktop/logs``），5 段那份"
            "工作流；本机后来把归因写成「命令行投的」是错的 —— 见下面「四个变量绑在一起」。\n"
            "★ 17:31 第二回的形状**只差一颗旋钮**：与 17:10 那趟（整趟跑完 785s）逐字"
            "相同，只把 ``ModelAttentionBackend`` 换成 ``pytorch attention`` ⇒ 一采的步时"
            "行记到 6 次去噪调用（累计 5.1 分钟，与 kitchen 两趟同级；第一格 98.1 s 对 "
            "kitchen 51.65 s）之后崩在这里 —— 进度条却停在 ``5/6``，这两样对不齐"
            "**我没解释掉**。⇒ 换的是注意力后端、崩的是权重搬运，这一条 17:53 又复现一次"
            "（但调用方换成稀疏 producer，见下条），样本各只有 1 趟。\n"
            "★ 17:53 第三回也在 **Desktop 托管的后端**上、同样是 5 段那份工作流"
            "（拆分=replace、sol-attn 真上场、``sparse producer path: 38889 tokens``、"
            "``NUM_STREAMS=0``），步时行记「一采：2 次去噪调用，最快 21.9 秒、中位 46.1 秒、"
            "累计 1.1 分钟」⇒ **前 2 步跑完、第 3 步崩** —— 站点与 15:24 同形、与 16:23 差一步。"
            "★ 按**序列长度**分组，这是目前对得最齐的一条相关：**38885／38889 这批（Desktop "
            "后端、5 段、那批参考图）到 18:03 为止零跑通**（15:24 / 16:23 / 17:52 / 17:53 / "
            "18:02 全崩）；**43075 那批（本会话命令行后端、单段 repairing）四趟跑通两趟**"
            "（16:57 dense / 17:10 sparse 成功，17:08 / 17:31 崩）。\n"
            "★ 但这条相关**不能读成「是参考图害的」**：今天的样本里四件事完全绑在一起 —— "
            "**哪批参考图 / 哪个后端进程 / 单段还是 5 段 / 谁按的 Queue**。⇒ 要把它拆开，"
            "最省的一刀是在**同一个 Desktop 后端、同一份 5 段工作流**上只换参考图：把四个 "
            "LoadImage 换成 ``D:/input`` 里现成的 ``Qwen_four_view__00054/00069/00056.png`` + "
            "``Krea2_base_00097_.png``（就是 43075 那批，跑通过两趟）。换了还崩 ⇒ 与图无关，"
            "嫌疑落在 5 段链或 Desktop 进程；换了就跑通 ⇒ 才是那批图（或它们的 token 数）。\n"
            "★ 这一层的两个 hostbuf 站点，``--disable-pinned-memory`` 只堵得上一个："
            "12-20 实测 pin=None 时 ``handle_pin`` 仍走 ``cast_maybe_lowvram_patch → "
            "read_file_to_device``，照样以这一句崩。只有 ``--disable-dynamic-vram`` "
            "同时关掉两个，但 8 GB 卡上 H3 有约 20 GB 权重（本机日志："
            "``Model MiniMaxH3 prepared for dynamic VRAM loading. 19995MB Staged``），"
            "关动态显存要么极慢要么直接 OOM —— 它是**判层用的对照**，不是日常档。\n"
            "能降故障面的方向：减少同屏常驻模型数、减小每段流式体积"
            "（``unload_every``、参考图尺寸、段长）；**别调大** pinned／cache-ram 上限，"
            "上游 issue 里调大反而更早崩。\n"
            "CUDA 上下文已经损坏，同进程重试无效 —— 请重启 ComfyUI 后再跑。"
        ) % shown
    if alias == _CUDA_ALIAS_DEVICE_ASSERT:
        return (
            "CUDA device-side assert。\n"
            "这不是显存不够、也不是 OOM —— assert 是 kernel 里检查到了越界的索引。\n"
            "★ 本机 2026-12-21 两次实测（14:52 / 15:30）：它**不是**第一个异常，前一个"
            "异常都是 cusolver 的批量特征分解失败（见 cusolver 那一档）；assert 是"
            "上下文损坏后在下一处同步上浮出来的，不是出错点 —— 所以别照这一条去找"
            "越界索引，那是清理路径上的假信号。\n"
            "★ 同一次失败里 CUDA_LAUNCH_BLOCKING=1 也不会指出更有用的位置"
            "（第一个异常已经是库级失败，不是 kernel 参数错）。\n"
            "CUDA 上下文已经损坏，同进程重试无效 —— 请重启 ComfyUI 后再跑。"
        )
    return (
        "cuDNN 内核执行失败（CUDNN_STATUS_EXECUTION_FAILED）。\n"
        "这不是显存不够 —— 崩溃时的显存读数还有富余；也不是 OOM。\n"
        "★ 这句话**不是**越界的确切位置：这类失败之后，CUDA 上下文通常已经损坏，"
        "真正露出来的 illegal memory access 通常出现在稍后**第一次 CUDA 同步**上"
        "（ComfyUI 清理路径的 ``reset_cast_buffers()``），那是 sticky error 的第一个"
        "同步点，不是出错点。越界的确切位置**目前没有定论**。\n"
        "本机 2026-12-21 实测：同一天在这个包的**参考图条件化**这一步上崩过两次"
        "（12:44 崩在 H3 文本编码器、14:28 崩在 H3 视频 VAE 编码器），两次的共同"
        "变量是**接进来的参考图本身**。\n"
        "唯一能把范围收窄的一步：用 CUDA_LAUNCH_BLOCKING=1 再跑一次，"
        "它会指出出错的确切 kernel（崩在段首 30 秒内，一次就够）。\n"
        "CUDA 上下文一旦损坏，同进程重试无效 —— 请重启 ComfyUI 后再跑。"
    )


def render_segment(settings, segment, start_anchor=None, end_anchor=None):
    """Render one segment. Returns ``(images, audio, samples)``.

    ``start_anchor`` is the previous segment's tail, pinned at frame 0, in either
    anchor form. ``end_anchor`` is picture only, pinned at the end -- see the repair
    node for why its audio is deliberately dropped.

    ``samples`` is the sampled AV latent, handed back so the caller can cut the next
    handoff out of it without a VAE round trip.

    ★ OOM 自愈（2026-09-26）
    ------------------------
    参考图的视觉 token 要过一次 26 GB 的文本编码器，这是整条链里显存峰值最高、
    也最容易崩的一步：实测 3070 8GB 在**第 5 段**这里 OOM，前 4 段都正常，整条
    链跑了 50 分钟才死，前 4 段全部白烧。

    单段的 OOM 不该毁掉整条链。这里在进入条件编码前先清一次死槽、预取队列与
    缓存碎片（成本几乎为零），失败后再**强制释放显存并原样重试一次**。

    只退显存、不做 ``cleanup_models()`` 的整包内存清理：本包权重约 49 GB 而对
    象机内存约 40 GB，把权重从内存里丢掉就得从磁盘整包重读，实测会在重载阶段
    100% CPU 空转卡死十几分钟 —— 那是比 OOM 更坏的结局（见
    ``free_between_segments`` 的护栏说明）。重试只此一次，再失败就如实抛出。
    """
    # ★ 每段开工先把**这一趟真正会用的**采样配置写出来。2026-12-05 现场：存盘
    #   JSON 是 8 步 + LoRA 强度 1，浏览器里被改成 20 步 + 强度 0，而 LazySwitch
    #   的值只活在前端；于是"跑了 16 分钟才被彩块闸打回"到底该怪哪条链，日志里
    #   一个字都没有，只能靠 tqdm 的 20/20 反推。事前一行，事后所有诊断才有落点。
    log("一采配置：%s（sigmas 来自上游调度节点，不是存盘 JSON 的显示值）",
        _sampler_label(settings))
    sampler_risk = _sampler_risk_note(settings)
    if sampler_risk:
        log("⚠ %s", sampler_risk)
    recipe_note = sampler_recipe_note(settings)
    if recipe_note:
        log("%s", recipe_note)
    evict_dead_loaded_models()
    clear_prefetch_queues()
    comfy.model_management.soft_empty_cache()
    try:
        return _render_segment_once(settings, segment, start_anchor, end_anchor)
    except _LatentNonFiniteError as exc:
        # 2026-12-02 实测：NaN 是间歇性的，同一会话第 1 段能出有限 latent、
        # 第 2 段却 NaN；换种子后有机会正常。最多重采两次，不无限重试。
        for attempt in range(1, 3):
            retry = dict(segment)
            retry["resolved_seed"] = int(segment.get("resolved_seed") or 0) + attempt
            log("采样/解码质检未通过 —— 换种子 %d 重采（%d/2）：%s",
                retry["resolved_seed"], attempt,
                str(exc).strip().splitlines()[0][:160])
            comfy.model_management.soft_empty_cache()
            try:
                out = _render_segment_once(settings, retry, start_anchor, end_anchor)
            except _LatentNonFiniteError as retry_exc:
                if attempt == 2:
                    raise _LatentNonFiniteError(_latent_retry_message(
                        segment, settings, retry_exc)) from retry_exc
                exc = retry_exc
                continue
            # 换种子成功采样用的是 retry 里的新种子，而调用方（manifest / 缓存键 / 面板）
            # 读的是**原 dict** 的 ``resolved_seed`` —— 不写回去就出现「日志说重采了 317021、
            # manifest 却记 317020」这种记录与现实对不上的静默分叉（2026-12-02 FIX5 实测）。
            # 写回后调用方据以重算缓存键并打标，续渲才能复用这段好片而不是重抽。
            segment["resolved_seed"] = retry["resolved_seed"]
            return out
        raise exc
    except (RuntimeError, OSError, MemoryError) as exc:
        # ★ 2026-12-21：非法访存先给可执行诊断再抛。不能走下面的 OOM 重试 ——
        #   CUDA 上下文已损坏（sticky），重试只会再崩一次并以 Fatal Aborted 收场。
        cast_hint = _cuda_illegal_access_message(exc)
        if cast_hint:
            log("✗ %s", cast_hint)
            raise RuntimeError(cast_hint) from exc
        if not _is_oom(exc):
            raise
        # ★ 这里以前只 unload_all_models()（= 只退显存），主机内存/提交额度一点没动，
        #   所以"重试一次"在提交额度耗尽时必然原地再崩一次。现在走 reclaim_ram，
        #   它才会真的把 pinned host buffer 放掉。
        # ★ 2026-12-21：OOM/非法访存重试前加 reset_cast_buffers —— 上游 v0.49.x
        #   这一步同步所有异步权重搬运流、清掉 aimdo 的 16 GB cast buffer 预留
        #   与跨段状态；不清它，重试很可能踩着上一段还在飞的搬运原地再崩一次。
        #   这里反正要整段重来，放掉 patches 的代价已经付过了。
        report = reclaim_ram(reset_casts=True)
        clear_prefetch_queues()
        log("内存/显存耗尽：%s —— 已强制释放（pinned 权重 %s、缓存输出 %s、"
            "死槽 %d 个，异步搬运流 %s），余量 %s → %s，原样重试一次。",
            str(exc).strip().splitlines()[0][:160], _gb(report["pins"]),
            _gb(report["cached"]), report["evicted"],
            "已同步" if report["casts_reset"] else "核心无此接口",
            _gb(report["before"]), _gb(report["after"]))
        hint = memory_readout()
        if hint:
            log("%s", hint)
        return _render_segment_once(settings, segment, start_anchor, end_anchor)


def _decode_with_attention(vae, latent):
    enabled = minimax_vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE
    minimax_vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = False
    try:
        return vae.decode(latent)
    finally:
        minimax_vae.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE = enabled


def _decode_video_gpu_unquantized(vae, latent):
    old_patcher = vae.patcher
    old_device = vae.device
    old_model = vae.first_stage_model
    old_dtype = vae.vae_dtype
    old_patcher.detach(unpatch_all=False)
    comfy.model_management.soft_empty_cache()
    # ★ 2026-12-01 实测：反量化后的 VAE 约 5 GB fp16。8 GB 卡跑完采样后
    #   可用显存只剩几百 MB，ComfyUI 会把整份 VAE 全部 offload —— 日志是
    #   "loaded partially; 0.00 MB usable ... 4966 MB offloaded"，同时伴随
    #   几十条 Pin error（想 pin 的 CPU 权重太多）。解码因此退化成逐层换页，
    #   GPU 100% 但日志十几分钟不动，看起来像卡死。
    #   这里**只退显存、不 cleanup_models()**：权重仍在内存里，下一段从 RAM
    #   重载，不会像清内存那样磁盘重读卡死（见 free_between_segments 护栏）。
    #   显存宽裕的机器（>6 GB free）不打扰，照原路径走。
    try:
        free_mb = float(comfy.model_management.get_free_memory(old_device)) / (1024.0 ** 2)
    except Exception:
        free_mb = 0.0
    if free_mb < 6000.0 and hasattr(comfy.model_management, "unload_all_models"):
        log("video VAE: 可用显存 %.0f MB —— 先退显存再解码"
            "（反量化 VAE 约 5 GB；权重仍留内存）", free_mb)
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
    gpu_patcher = (old_patcher.clone(disable_dynamic=True)
                   if old_patcher.is_dynamic() else old_patcher.clone())
    gpu_patcher.load_device = old_device
    gpu_patcher.offload_device = old_patcher.offload_device
    # ★ 2026-12-03：``ModelPatcher.clone()`` 共用同一棵 module 树（非 dynamic
    #   分支直接 ``model_override=self.model``），所以下面 setattr 改的是
    #   **原 VAE** 的参数。以前 finally 只还原 patcher/dtype 引用，被换掉的
    #   量化参数永久留在模型上：之后每次默认解码都拿到 fp16 权重，量化路径
    #   名存实亡，且再 load 时补丁会叠在已反量化的权重上。这里记住每个被
    #   替换的 (module, name, 原参数)，finally 原位换回。
    replaced = []
    dequantized = 0
    for module in gpu_patcher.model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if isinstance(parameter, comfy.quant_ops.QuantizedTensor):
                # ★ 2026-12-02：必须反量化到 **CPU**，不是 old_device。
                #   若先把 5 GB fp16 权重放到 GPU 上，ComfyUI 的 load_models_gpu
                #   会把它们算进 loaded_memory，低显存预算被减成 0.1 MB，
                #   反过来把刚放上去的权重全卸回 CPU（日志：
                #   "loaded partially; 0.00 MB usable ... 4966 MB offloaded"），
                #   几十条 Pin error 也是同一件事。留在 CPU 上，让 ComfyUI
                #   按低显存预算逐层流送，才是真正能跑完的路径。
                plain = parameter.dequantize().to(device="cpu", dtype=torch.float16)
                replaced.append((module, name, parameter))
                setattr(module, name, torch.nn.Parameter(plain, requires_grad=False))
                dequantized += 1
    gpu_patcher.model.to(torch.float16)
    weight_types = sorted({type(parameter).__name__
                           for parameter in gpu_patcher.model.parameters()})
    log("video VAE: dequantized %d CPU tensors; weight types=%s",
        dequantized, ",".join(weight_types))
    vae.patcher = gpu_patcher
    vae.first_stage_model = gpu_patcher.model
    vae.device = old_device
    vae.vae_dtype = torch.float16
    log("video VAE: high-resolution decode with fp16 weights streamed from CPU to avoid patch corruption")
    try:
        return _decode_with_attention(vae, latent)
    finally:
        # 原位换回量化参数：clone 与 old_patcher 共用 module 树（见上面
        # ``replaced`` 的说明），不换回就是把实验路径的副作用永久留在
        # 默认 VAE 上。
        for module, name, parameter in replaced:
            setattr(module, name, parameter)
        vae.patcher = old_patcher
        vae.first_stage_model = old_model
        vae.device = old_device
        vae.vae_dtype = old_dtype


#: 多路解码用的 tile 几何（像素）。
#:
#: 为什么换 tile 尺寸能让坏块换位置：H3 的 VAE 解码器是 16x patchify 的 ViT，
#: 注意力是**局部窗口**的，而 ``tiled_decode`` 按 ``tile_size`` 把画面切成若干
#: 块、各自独立前向再线性混合。tile 边界落在哪里，决定了每个窗口能看见多少
#: 上下文 —— 边界一换，解坏的那几个 patch 就换一批。三路取中值，只在某一路
#: 出现的坏块会被投票淘汰，三路都坏的位置才留下来（实测三路取中值后肉眼已
#: 看不到任何方块）。
DECODE_TILE_SIZES = (256, 384, 192)
#: 1 = 退回单路解码（快，但会留下解码器自身的块状伪影）。
#: ★ ``env_int`` 而不是裸 ``int()``：这一行在 import 期求值，写错一个字符会让整个
#:   节点包 import 失败（所有 H3 节点从菜单消失）。上限 3 = ``DECODE_TILE_SIZES``
#:   只有三种几何，多要几遍只会重复解同一份 tile 布局、白烧一倍时间。
DECODE_PASSES = env_int("MARQUEE_VAE_DECODE_PASSES", 3, lo=1, hi=3)
#: 共识解码的启用门槛（像素）。三路中值的峰值显存约 3.7 GB。门槛按实测画布面积
#: 设定；736×416（306,176 px）已出现单路解码补丁，必须纳入三路保护。
#: ★ 这个名字必须被 :func:`_consensus_applies` 和 :func:`_decode_video` **共用**：
#:   2026-12-02 自查发现修复门写的是 ``if DECODE_PASSES < 3``（一个全局常量），
#:   而解码门写的是「像素数 > 320k AND 路数 >= 3」两个条件 —— 于是 480x640 /
#:   480x480 这类小画幅既拿不到共识解码（没过像素门槛），也拿不到时域补丁修复
#:   （全局路数 =3 让它以为已经修过了），**两层防护同时为空**。
DECODE_CONSENSUS_MIN_PIXELS = 300_000


def _decode_pixels(vae, latent):
    """这一份 latent 解码出来是多少像素（单帧面积）。"""
    ratio = int(getattr(getattr(vae, "first_stage_model", None), "vae_ratio", 16))
    return int(latent.shape[-2]) * int(latent.shape[-1]) * ratio * ratio


def _consensus_applies(vae, latent):
    """本段是否**真的**会走到多几何中值解码（唯一权威判据）。

    三个条件缺一不可，且必须与 :func:`_decode_video` 的分派、
    ``render_segment`` 里那道补丁修复门同源 —— 否则「以为修过了」就是小画幅
    裸奔的直接原因（见 DECODE_CONSENSUS_MIN_PIXELS 的注释）。
    """
    if DECODE_PASSES < 3 or len(DECODE_TILE_SIZES) < 3:
        return False
    if getattr(getattr(vae, "first_stage_model", None), "tile_size", None) is None:
        return False          # 这份 VAE 不按 tile 切，换 tile_size 等于重复解同一几何
    return _decode_pixels(vae, latent) > DECODE_CONSENSUS_MIN_PIXELS


def _dequant_applies(vae, latent):
    """本段是否会走 ``MARQUEE_VAE_DEQUANT=1`` 的单路反量化解码。

    ★ 2026-12-03：``_decode_video`` 的分派条件必须和 ``render_segment`` 的
      补丁修复门同源。以前修复门只看 ``_consensus_applies``，而反量化分支
      在共识条件成立时**抢在它前面**返回 —— 实际只解了一遍，却被判成
      "已受多路中值保护"，``repair_decoder_patches`` 不跑，正是注释里说的
      「以为修过了」。这条路径是实验开关，但开关一旦打开就更需要补丁兜底。
    """
    device = getattr(vae, "device", None)
    if getattr(device, "type", None) != "cuda":
        return False
    if os.environ.get("MARQUEE_VAE_DEQUANT", "0") != "1":
        return False
    return _decode_pixels(vae, latent) > DECODE_CONSENSUS_MIN_PIXELS


def _assert_finite_pixels(images, where):
    """解码出来的像素必须全是有限值，否则后面 ``clamp().byte()`` 是未定义行为。

    ★ latent 侧有 :func:`_assert_finite_latent`，像素侧一道都没有 —— 而实测病灶恰恰
      出在像素上：CPU 反量化路径会在**latent 完全干净**的情况下自己解出 NaN
      （:func:`_decode_video` 里 2026-12-02 第二次 A/B 的记录写着「转 uint8 时报
       invalid value，离线复现整帧全黑」）。
      NaN 过 ``clamp(0,255).byte()`` 得到的是垃圾字节块，一路编进 mp4，节点还报成功
      —— 这就是「日志干净、成片有方块」里最难查的那一类。
      这里按**帧**统计（``frames``），调用方据此决定是整段重采样还是只修坏帧。
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    flat = images.reshape(-1, images.shape[-1]) if images.ndim == 1 else images.reshape(
        int(images.shape[0]), -1)
    bad = ~torch.isfinite(flat)
    per_frame = bad.flatten(1).sum(dim=1) if bad.ndim > 1 else bad.sum().reshape(1)
    total = int(per_frame.sum().item())
    if not total:
        return None
    bad_frames = int((per_frame > 0).sum().item())
    raise _LatentNonFiniteError(
        "%s: 解码像素含 %d 个非有限值（分布在 %d/%d 帧）—— 拒绝写成 uint8"
        % (where, total, bad_frames, int(flat.shape[0])))


#: 层次塌陷的判据：**中间 50% 像素**（p75 − p25）在 0--255 标度上占多少级。
#:
#: ★ 为什么不用 ``p99.9 − p1``（我第一版就是这么写的，被真实素材否掉了）：
#:   现场 seg_01 的 ``p99.9 − p1`` 是 **152 级**，看着"完全正常" —— 因为画面里有
#:   几支烛火把高分位拉到了 150+，而 ``p1 = 0`` 是黑场被压到 0。两头都正常，
#:   中间是空的：p50 只有 13/255，p75 只有 35/255。真实分布是「一团黑 + 几个亮点」，
#:   而 p1--p99 这个量纲对这种形状完全免疫。四分位跨度量的正是"中间那半个画面"，
#:   才是"有没有层次"的正确量纲。
#:
#: 实测（294 帧，逐帧 p25/p75）：IQR 中位 **26.9**，p90 33.2，前 4 帧只有 1.5--4.4。
#: 正常摄影素材的 IQR 在 60--100；45 是"还能分辨层次"的下限，低于它就开始板结/色带。
#: 0 = 关闭这项检查。
TONAL_IQR_MIN = env_float("MARQUEE_TONAL_IQR_MIN", 45.0, lo=0.0, hi=255.0)


def tonal_range(images, max_frames=48):
    """整段画面的层次分布（0--255 标度）；形状不对返回 ``None``。

    逐帧算 ``p1 / p25 / p50 / p75 / p99``，取**中位亮度那一帧**作为整段代表 ——
    单帧的淡入淡出、黑场不会把一段正常素材判成塌陷。抽样 ``max_frames`` 帧。

    只测量、只报告：**不改任何像素**。曝光是创作决定，节点没有资格替导演调色；
    它只负责把"这一段中间 50% 的像素只占 27 级"这句话说出来 —— 以前没人说这句话，
    用户只能看到一张糊图，然后怀疑是节点把画面弄坏了。
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim != 4 or images.shape[0] < 1 or images.shape[-1] < 3:
        return None
    n = int(images.shape[0])
    stride = max(1, n // max(1, int(max_frames)))
    idx = list(range(0, n, stride))[:max_frames]
    is_fp = images.is_floating_point()
    q_levels = torch.tensor([0.01, 0.25, 0.5, 0.75, 0.99], dtype=torch.float32)
    rows = []
    for start in range(0, len(idx), 16):
        chunk = idx[start:start + 16]
        frame = images[chunk, :, :, :3].detach().float()
        # 与 decoder_color_noise 同一套归一化：整数张量一律按 0--255 解释。
        if not is_fp:
            frame = frame / 255.0
        else:
            per_max = frame.amax(dim=(1, 2, 3), keepdim=True)
            frame = torch.where(per_max > 1.5, frame / 255.0, frame)
        frame = frame.clamp(0.0, 1.0)
        y = (0.299 * frame[..., 0] + 0.587 * frame[..., 1]
             + 0.114 * frame[..., 2]).reshape(len(chunk), -1)
        q = torch.quantile(y, q_levels.to(y.device), dim=1).transpose(0, 1) * 255.0
        rows.extend(q.tolist())
    order = sorted(range(len(rows)), key=lambda k: rows[k][2])
    rep = rows[order[len(rows) // 2]]        # 中位亮度那一帧，不是中位序号
    p1, p25, p50, p75, p99 = rep
    return {"p1": round(p1, 1), "p25": round(p25, 1), "p50": round(p50, 1),
            "p75": round(p75, 1), "p99": round(p99, 1),
            "iqr": round(p75 - p25, 1), "span": round(p99 - p1, 1),
            "frames": len(idx), "of": n}


def tonal_range_note(images, where=""):
    """层次塌陷时返回一句人话，否则 ``None``。只读。"""
    stats = tonal_range(images)
    if not stats or TONAL_IQR_MIN <= 0:
        return None
    tag = ("（%s）" % where) if where else ""
    if stats["iqr"] >= TONAL_IQR_MIN:
        log("层次分布%s：p25--p75 = %.0f--%.0f（跨 %.0f/255），中位亮度 %.0f，"
            "两端 %.0f--%.0f", tag, stats["p25"], stats["p75"], stats["iqr"],
            stats["p50"], stats["p1"], stats["p99"])
        return None
    return (
        "⚠ 层次塌陷%s：中间 50%% 的像素只落在 %.0f--%.0f（跨 %.0f/255 = %.0f%%），"
        "中位亮度 %.0f/255，黑场压到 %.0f —— 画面是一团黑加几个亮点，中间调几乎是空的，"
        "运动段主体会糊成一团。判据：四分位跨度 < %.0f 级（MARQUEE_TONAL_IQR_MIN）。"
        "★ 解码侧没有动过像素，这是**生成结果本身**的曝光；对照方向按代价排："
        "①提示词里写清光源与亮度（\"烛火照亮面部\"比\"昏暗\"有效）；"
        "②加步数 / 关 TeaCache（暗部有东西可显示，才谈得上细节）；"
        "③换掉 int8 量化的 VAE（本机只有 int8，fp16 需另下 2 GB）。"
        "别去调节点的对比度——把 %.0f 级硬拉成两倍只会让色带更明显。"
        % (tag, stats["p25"], stats["p75"], stats["iqr"],
           100.0 * stats["iqr"] / 255.0, stats["p50"], stats["p1"],
           TONAL_IQR_MIN, stats["iqr"]))


def decoder_color_noise(images, block=16, residual_limit=0.045,
                        neighbor_limit=0.075, fraction_limit=0.45):
    """Return widespread 16x16 colour-block evidence, or None for a clean clip.

    2026-12-03 实测 PROJECT_NAME/seg_01：latent 只剩 20 个孤立尖峰且已修复，
    三路 tile 中值解码与 NaN/Inf 门也都通过，帧 35--123 仍是大面积彩色块。
    因此「latent 有限」和「文件能解码」都不能替代像素内容质检。

    指标在 16x16 块均值网格上计算，不看单像素噪点：
      * residual：块颜色与 3x3 邻域中值的偏差；
      * neighbor：块颜色与上下左右邻块的平均偏差。
    两个条件同时成立才记为坏块，避免把正常线条、文字或平滑的鲜艳画面误报成
    花屏；一帧坏块覆盖率超过 fraction_limit 才算命中。

    ★ 阈值只能按**分带**用，不能当画质评分。2026-12-05 用本函数的当前实现复算
      本机肉眼正常的素材（重采样到本轮画布 544x960，脚本见
      ``analysis/testlogs-step8/qc_repro.py``）：覆盖率 0.013--0.293 —— 原来那个
      "正常 ≤0.114" 是在一小批帧上量的，静帧换一张细节多的就穿帮。真花屏那批
      的历史读数是 0.53--0.70，但成片早已不在盘上，无法复验。所以中间这一段是
      **灰区**：调用方在这里只留证、不否决（见 :func:`_assert_no_decoder_color_noise`）。

    该函数只报告，不修补。大面积彩色块没有可恢复的原画面，不能靠模糊、
    中值滤波或拷贝邻帧伪装成好片。
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim != 4 or images.shape[0] < 1 or images.shape[-1] < 3:
        return None
    frames, height, width = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    block = int(block)
    if block < 2 or height < block or width < block:
        return None

    fractions = []
    masks = []
    # 分批是为了避免为整段再复制一份 GB 级 float32 像素；指标本身逐帧独立。
    # 掩膜留下来只为拒绝时画图举证（每块 1 字节，294 帧 ≈ 0.6 MB），不参与判定。
    for start in range(0, frames, 16):
        source = images[start:start + 16, :, :, :3].detach()
        batch = source.float()
        # 整数张量始终按 0--255 解释；全黑/近黑 uint8 也不能被当成 [0,1]。
        if not source.is_floating_point() or float(batch.max()) > 1.5:
            batch = batch / 255.0
        batch = batch.clamp(0.0, 1.0)
        blocks = torch.nn.functional.avg_pool2d(
            batch.permute(0, 3, 1, 2), kernel_size=block, stride=block)
        padded = torch.nn.functional.pad(blocks, (1, 1, 1, 1), mode="replicate")
        neighbourhoods = padded.unfold(2, 3, 1).unfold(3, 3, 1)
        median = neighbourhoods.reshape(*blocks.shape, 9).median(dim=-1).values
        residual = (blocks - median).abs().mean(dim=1)       # [T, GH, GW]

        neighbours = torch.nn.functional.pad(blocks, (1, 1, 1, 1), mode="replicate")
        centre = neighbours[:, :, 1:-1, 1:-1]
        neighbour = (
            (centre - neighbours[:, :, :-2, 1:-1]).abs()
            + (centre - neighbours[:, :, 2:, 1:-1]).abs()
            + (centre - neighbours[:, :, 1:-1, :-2]).abs()
            + (centre - neighbours[:, :, 1:-1, 2:]).abs()
        ).mean(dim=1) / 4.0
        bad = (residual > float(residual_limit)) & (neighbour > float(neighbor_limit))
        fractions.extend(bad.float().mean(dim=(1, 2)).cpu().tolist())
        grid = (int(bad.shape[1]), int(bad.shape[2]))
        masks.append(bad.to(torch.uint8).cpu())

    bad_frames = [i for i, value in enumerate(fractions) if value > float(fraction_limit)]
    if not bad_frames:
        return None
    ranges = []
    first = previous = bad_frames[0]
    for index in bad_frames[1:] + [None]:
        if index is not None and index == previous + 1:
            previous = index
            continue
        ranges.append((first, previous))
        if index is not None:
            first = previous = index
    worst = max(bad_frames, key=lambda i: fractions[i])
    return {
        "bad_frames": bad_frames,
        "ranges": ranges,
        "fractions": fractions,
        "count": len(bad_frames),
        "frames": frames,
        "worst_frame": worst,
        "max_fraction": float(fractions[worst]),
        # ★ 2026-12-05（第 7 轮，现场监控）：只有"最差帧"读不出**分布**。今天三轮真实段
        #   都是 294/294、192/192 帧超线、最差 27.7%--34.9% —— 中位数与最差值几乎相等，
        #   也就是"整段均匀如此"，那是这台 VAE 的 16px 网格在彩色通道上的另一种读法
        #   （同一段的暗部台阶那行：真实段从不落在 1.00），不是某几帧崩了。反过来
        #   中位 ≪ 最差才是"个别帧花屏"，那种才值得换种子。一个数就把两种情况分开了。
        "median_fraction": _percentile(fractions, 50),
        # 拒绝时要把"被判成坏块的是哪些像素"画出来给人看，否则下一轮只能猜。
        "block": block,
        "grid": grid,
        "masks": torch.cat(masks, 0) if masks else None,
    }


def color_noise_limits(warn=0.15, veto=0.45):
    """彩块闸的三级旋钮：``(告警线, 否决线, 闸是否启用)``。

    否决线 0.45 卡在两个实测带之间：真花屏那批的历史读数 0.53--0.70，本机
    肉眼正常素材（重采样到实际画布）0.013--0.293。灰区不再打回整段重采 ——
    一次重采实测 ~16 分钟，赌错三次就是 48 分钟加一次整条链失败。

    阈值读在**函数体**里而不是模块级常量：tests 用 AST 把这段抠出来离线跑，
    命名空间里只有 ``torch`` / ``os`` / ``log``，模块级 env 常量会直接 NameError。
    """
    def _num(raw, default):
        try:
            value = default if raw is None or not str(raw).strip() else float(raw)
        except (TypeError, ValueError):
            value = default                      # 写错一次不该让整条链判不动
        return min(max(value, 0.01), 0.99)
    return (_num(os.environ.get("MARQUEE_COLOR_NOISE_WARN"), warn),
            _num(os.environ.get("MARQUEE_COLOR_NOISE_VETO"), veto),
            os.environ.get("MARQUEE_COLOR_NOISE_GATE", "1").strip() != "0")


#: 证据 PNG 的保留上限（张）。★ 2026-12-05（第 7 轮，F-B）：这个目录以前**只增不减** ——
#:   一次命中写 3 张、每张约 1MB，长期会话能把系统盘吃掉几个 G，而老证据早就没有价值
#:   （坏边的判据每轮都在校准）。超上限按 mtime 删最旧的，且**只删本函数自己写的**
#:   ``colornoise_*.png``：目录里出现别的东西就一概不碰。``0`` = 不清理。
QC_EVIDENCE_KEEP = env_int("MARQUEE_QC_EVIDENCE_KEEP", 120, lo=0)


def _prune_evidence(root):
    """把 ``root`` 里的噪声证据删到 :data:`QC_EVIDENCE_KEEP` 张以内，返回删掉的张数。"""
    if QC_EVIDENCE_KEEP <= 0:
        return 0
    try:
        names = [n for n in os.listdir(root)
                 if n.startswith("colornoise_") and n.endswith(".png")]
        dated = sorted(((os.path.getmtime(os.path.join(root, n)), n) for n in names),
                       reverse=True)
    except OSError:
        return 0
    removed = 0
    for _mtime, name in dated[QC_EVIDENCE_KEEP:]:
        try:
            os.remove(os.path.join(root, name))
            removed += 1
        except OSError:
            break        # 文件被占用/权限问题：留着下次再清，绝不为它把留证弄失败
    return removed


def _dump_color_noise_evidence(images, hit, where, tag=""):
    """把最差几帧和"被判坏的到底是哪些块"画成 PNG 落盘，返回路径列表。

    拒绝写盘是对的，把画面一起丢掉是错的：2026-12-05 那轮整段被判 34.7%，
    现场一张图都没留下，于是"模型真崩"和"判据误报"两种结论只能各烧 16 分钟
    重跑来赌。留证永远不该把渲染弄失败，所以整段包在 try 里。
    """
    try:
        import folder_paths
        import time
        from PIL import Image
    except Exception:
        return []
    try:
        block = int(hit.get("block") or 16)
        masks = hit.get("masks")
        root = os.path.join(folder_paths.get_output_directory(), "marquee_qc")
        os.makedirs(root, exist_ok=True)
        stamp = time.strftime("%m%d-%H%M%S")
        order = sorted(hit["bad_frames"], key=lambda i: -hit["fractions"][i])[:3]
        paths = []
        for index in order:
            # images 是 [T, H, W, C]：通道只能在最后一维切，写成 [:, :3] 会砍到 H。
            frame = images[index][..., :3].detach().float().clamp(0.0, 1.0)
            if frame.ndim != 3 or frame.shape[-1] != 3:
                continue
            tinted = frame
            if masks is not None and index < int(masks.shape[0]):
                m = masks[index].to(device=frame.device, dtype=frame.dtype)
                m = m.repeat_interleave(block, 0).repeat_interleave(block, 1)
                m = m[:frame.shape[0], :frame.shape[1]].unsqueeze(-1)
                red = torch.tensor([1.0, 0.0, 0.0], dtype=frame.dtype,
                                   device=frame.device)
                tinted = frame * (1.0 - 0.65 * m) + red * (0.65 * m)
            pair = torch.cat([frame, tinted], dim=1)   # 左：原图  右：红=被判坏块
            array = (pair * 255.0).byte().cpu().numpy()
            name = "colornoise_%s_%s_f%03d_%.3f.png" % (
                tag or "seg", stamp, index, hit["fractions"][index])
            path = os.path.join(root, name)
            Image.fromarray(array).save(path)
            paths.append(path)
        dropped = _prune_evidence(root)
        if dropped:
            log("%s: 彩块留证清理了 %d 张最旧的 PNG（上限 %d 张，"
                "MARQUEE_QC_EVIDENCE_KEEP=0 可关掉清理）", where, dropped,
                QC_EVIDENCE_KEEP)
        return paths
    except Exception as exc:
        log("%s: 彩块留证失败（%s）—— 不影响判决", where, exc)
        return []


def _assert_no_decoder_color_noise(images, where, tag=""):
    """两级彩块闸：灰区留证放行，超过否决线才走既有的换种子重采路径。"""
    warn, veto, gate = color_noise_limits()
    hit = decoder_color_noise(images, fraction_limit=min(warn, veto))
    if not hit:
        return None
    paths = _dump_color_noise_evidence(images, hit, where, tag)
    numbers = ("%d/%d 帧超线，最差帧 %d 覆盖率 %.1f%%（全段中位 %.1f%%）"
               % (hit["count"], hit["frames"], hit["worst_frame"],
                  hit["max_fraction"] * 100.0, hit["median_fraction"] * 100.0))
    ranges = ",".join(str(a) if a == b else "%d-%d" % (a, b)
                      for a, b in hit["ranges"][:8])
    evidence = (u"%s（%s）" % (os.path.dirname(paths[0]),
                              u"、".join(os.path.basename(p) for p in paths))
                if paths else u"写盘失败")
    if not gate:
        log("%s: 彩块闸已关（MARQUEE_COLOR_NOISE_GATE=0）—— %s（范围 %s），"
            "证据图 %s —— 放行", where, numbers, ranges, evidence)
        return None
    if hit["max_fraction"] < veto:
        # 灰区这行的**用处全在分布**：一个"覆盖率 30%"既可能是"294 帧里挑出 3 帧"，
        # 也可能是"每一帧都 30%"。前者值得换种子，后者换十颗种子也是同一个数
        # （2026-12-05 现场三轮：294/294、281/294、192/192 帧超线，中位与最差同量级）。
        shape = (u"整段都在这个水平，不是某几帧崩了 —— 与同段那行「暗部 16px 网格台阶」"
                 u"是同一个 16px 周期的两种读法，换种子改不动它"
                 if hit["median_fraction"] > 0.6 * hit["max_fraction"] else
                 u"只有零星几帧越线（中位远低于最差），这一类才值得换种子")
        log("%s: ⚠ %s（范围 %s）落在灰区：告警线 %.0f%%、否决线 %.0f%% —— "
            "不换种子重采，%s。证据图 %s（要否决请抬 MARQUEE_COLOR_NOISE_VETO）",
            where, numbers, ranges, warn * 100.0, veto * 100.0, shape, evidence)
        return None
    raise _LatentNonFiniteError(
        "%s: 解码画面发现大面积 16x16 彩色块/雪花（%s，范围 %s）—— 超过否决线 "
        "%.0f%%，拒绝保存，按现有策略换种子重采。证据图：%s。"
        "latent 有限和三路解码完成都不代表像素内容可用。"
        % (where, numbers, ranges, veto * 100.0, evidence))


def _percentile(values, q):
    """线性插值分位数（与 ``numpy.percentile`` 默认口径一致）。

    本包 engine.py 不引 numpy，光照指标又只需要逐帧标量统计 —— 自己实现七行，
    顺带让离线 AST 抽取测试能直接跑这段，不用给 numpy 打桩。
    """
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(q) / 100.0
    low = int(position)                     # position 恒 >= 0，floor 就是截断
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


LIGHTING_WINDOW_SECONDS = 2.0
#: 下面四道阈值来自 2026-12-04 PROJECT_NAME 五段实测：正常镜头内部的帧间二阶
#: 亮度差只有 0.06--0.29 灰阶，而**出问题**的段首回放窗是 3.5 灰阶、色温在同一个
#: 无切点镜头里从 r/g 2.21 滑到 1.32、清晰度方差在 10 秒内摆动 8 倍。阈值卡在
#: 正常值与实测病灶之间偏保守的一侧，只用来**报告**，不用来拒片。
LIGHTING_DRIFT_LUMA = 20.0      # 首尾各 2 秒的平滑亮度差（8bit 灰阶）
LIGHTING_DRIFT_TINT = 0.25      # 首尾各 2 秒的 R/G 比值差（色温漂移）
LIGHTING_SHARP_SPREAD = 3.0     # Laplacian 方差 p95 / p5（清晰度忽高忽低）
LIGHTING_FLICKER_D2 = 1.0       # 帧间二阶亮度差的判定幅度
LIGHTING_FLICKER_SHARE = 0.30   # 有多少比例的帧在来回摆
LIGHTING_CUT_DELTA = 12.0       # 硬切判据：整帧亮度台阶
LIGHTING_CUT_MEANABS = 4.0      # 硬切判据：逐像素平均绝对差

#: ── 频闪**归因**（2026-12-05，成片逐帧实测）─────────────────────────────────
#: ``|d2|`` 大不等于"光线在闪"。把镜头从男人摇到空床再摇到女人，帧间亮度台阶一样能到
#: ±6 灰阶 —— 成片上那格粗筛因此报了 25 个"镜头内闪"，逐帧看图**一个都不成立**
#: （``tools/film_qc.py`` → ``luma_oscillation_within_shots`` vs ``gain_flicker``）。
#: 区分两者看**空间一致性**：整幅曝光在抖时，8×8 块均值同比例缩放（块间 IQR/g 小、
#: 前后帧空间相关高）；运镜/换机位时块与块各变各的，两个量一起崩。
#: 门槛来自真实成片上的扫档：``gmin`` 从 0.08 一路放到 0.02、``gcorr`` 放到 0.85、
#: ``gcv`` 放到 0.15，成片命中事件数始终是 0，而**合成**的 ±8% 逐帧来回（对照 A）
#: 立刻出 24 台阶 / 1 事件 —— 所以门槛是活的、且卡得偏松。
LIGHTING_GAIN_MIN = 0.05        # |log g| ≥ 5% 才算一次整幅明暗变化
LIGHTING_GAIN_IQR_MAX = 0.06    # 块间 IQR/g ≤ 6%：增益得在 64 块上一致
LIGHTING_GAIN_CORR_MIN = 0.85   # 空间结构没换（比成片探针的 0.95 松一档，宁多归因）
LIGHTING_GAIN_GRID = 8          # 8×8 = 64 块；再细就把压缩噪声当内容了

#: 段首"回放窗"闪烁的判定：窗内 |d2| 既要在绝对意义上摆得起来（看 **p95**，见下），
#: 又要是段身的若干倍。只满足前者会把一个本来就抖的镜头误报成交接问题，只满足后者会在
#: 轻微波动上放大题。
#: ★ 2026-12-05 绝对幅度这条从"均值"换成"p95"：真实成片 seg_05 量到窗内 |d2| 均值 1.30
#:   而 p95 4.28（段身 0.195 / 0.550，5.2 倍）—— 交接重演就是**几帧很凶 + 三十帧很平**，
#:   均值会被那三十帧稀释掉，于是这句解释永远不出现，而它要防的"打开分段文件以为崩了"
#:   恰好就是那种形状。p95 只有 37 个样本里的第 2 大，不会把单帧噪声抬进判决。
LIGHTING_REPLAY_D2 = 1.5        # 回放窗内 |d2| **p95** 的绝对下限（灰阶）
LIGHTING_REPLAY_RATIO = 3.0     # 回放窗 / 段身 的倍数下限
#: 段身本身几乎冻住（实测 seg_02 段身 |d2| 均值 0.17）时，除数得有个地板，否则
#: 比值要么爆要么被判成 0 —— 而"段身纹丝不动、段首狂抖"恰恰是最该解释的那一种。
LIGHTING_REPLAY_BODY_FLOOR = 0.25

#: ── 剧本切点核对（2026-12-05）───────────────────────────────────────────────
#: 判"这里到底有没有切"用**段身帧间 MAD 的 p90** 当基线，倍数取 2.0。口径来自
#: 本轮三段成片逐帧实测（seg_01 294 / seg_02 192 / seg_03 345 帧）：
#:   剧本切点**落了地**的位置，实测 MAD / p90 = 2.4--5.0（38.9 / 40.0 / 46.2 /
#:   46.9 / 49.8 / 63.0 / 64.6 灰阶）；**没落地**的位置取 ±2 帧内最大值，只有
#:   0.3--1.0 倍（4.7 / 7.2 / 16.6）。中间空着一倍以上的空档，2.0 卡在空档偏严的
#:   一侧 —— 宁可报"这一刀没实现"，也不把一次快速运镜算成切点。
#: 基线下限 4.0 灰阶：真正静止的段 p90 会掉到 1 以下，不设地板噪声就能凑够倍数、
#: 被报成切点；实测段身 p50 有 4.15--9.34，所以这个下限咬不到真素材。
CUT_MAD_BASE_FLOOR = 4.0
CUT_MAD_BODY_MULT = 2.0          # 切点成立：MAD ≥ 基线 × 此倍数
CUT_MAD_UNSCRIPTED_MULT = 3.0    # 剧本没写的跳要更硬才点名，避免把运镜说成乱切
#: 上面那条倍数门槛有一个它自己看不见的失败模式：**基线是段身 p90**，所以一段本来就忙
#: （多刀、大动作）的镜头会把自己的门槛抬起来，把紧接着的真断裂压到线以下。2026-12-11
#: 实机三段就是这样：第 189/208 帧 53.7 / 52.8 灰阶，门槛 67 灰阶，日志一个字没提，
#: 而那两帧与前一帧的结构相关只有 0.24 / 0.03 —— 观众说的"画面不稳定"正是这两下。
#: 于是加第二条**不看幅度**的路：局部极大、已过 ``CUT_MAD_BODY_MULT`` 的切点线，且块
#: 结构塌到该值以下，就点名。0.5 的取值来自同一批实测：真切点 0.20--0.61，快速摇镜
#: 0.69--0.80 —— 空档在 0.61--0.69 之间，取中线偏严的一侧，且只在"剧本没写"时用。
CUT_UNSCRIPTED_CORR_MAX = 0.50
#: 模型按 video token 网格生成，切点天然带 ±12 帧量化（实测偏差 0.008--0.167 s），
#: 所以 ±0.5 s 内算"按剧本切了"。再远只能算"切晚/切早"，上限 1.0 s：实测真正迟到
#: 的两刀是 +0.55s、+0.79s，而 seg_01 第 180 帧那种离最近标号 1.1--1.9s 的跳，是模型
#: 自己另起的一刀，硬说成"某镜切晚了"就会把同一位置该对的镜头挤掉（见 DP 那段）。
CUT_PLAN_TOLERANCE_S = 0.5
CUT_PLAN_LATE_S = 1.0

#: 「落点了」与「落点还在 token 网格允许的偏差里」是两件事，以前共用 0.5 s 一个数。
#: 视频 latent 的时间格是 **4 帧/token**（H3 的 1/4/4/4/4），这才是量化下限；上面那条
#: 注释自己引的实测残差也只有 0.008--0.167 s。0.5 s 是剧本侧「同一时刻的多个标号并成
#: 一组」用的语义（模型在那半秒里只可能落一刀），拿它当达标线，seg_02 第 136 帧那一刀
#: —— 计划 5.200 s、实测晚 11 帧（0.458 s ≈ 3 个 token）—— 就被判成「全部落地」，而
#: 用户在成片里看到的正是这种「没排却跳」。**别调这个数去改判据**，要动的是剧本标号。
#: 刻意按**帧**而不是秒表达：判据要除以该段实际帧率，模块级的 24 未必是成片那一段的。
CUT_PLAN_GRID_FRAMES = 4

#: 暗部网格台阶（"小方块"）的测量口径。``GRID_STEP`` 取 16：VAE latent 网格与
#: H.264 宏块网格都落在 16 的倍数上，量这一个位置就能同时覆盖两种成因。
GRID_STEP = 16
GRID_DARK_LEVEL = 0.20          # 亮度（0--1）低于此值才算暗部 —— 方块只在暗部看得见
#: ★ 2026-12-07 第 23 轮新增**下限**。原先只有上限，于是淡入淡出的黑场（整幅 y≈0.01）
#: 全量进来了：那种帧里相邻像素差就是 8bit 量化步长 1/255 的整数倍，"边界/块内"比值完全
#: 由量化噪声决定。实测新片 v2/seg_01 里 r 最大的 6 帧有 5 帧的最暗窗落在画边 x=0，r=2.29
#: 那一帧（f000）整幅就是淡入黑场；把下限设到 0.02 后，越过 1.45 的帧从 75 个（25.5%）
#: 掉到 50 个（17.0%），而基线段 7 个 → 7 个纹丝不动（`tools/grid_floor.py`，lo=0 时
#: 逐帧复现出厂值，最大偏差 0.014）。**三分之一的告警是判据自己在黑场上造数**。
GRID_DARK_FLOOR = 0.02          # 亮度低于此值算黑场，不是"暗部"，不参与测量
GRID_MIN_PAIRS = 200            # 一帧里暗部样本太少就不算这一帧（避免噪声比值）

#: 暗部 16px 网格**压制**（2026-12-07，第 23 轮）。上面三行是口径，这几行是动手。
#:
#: ★★ **默认关掉**，因为本轮把它按在实拍上量过，三种做法都让出厂指标**变差**
#: （`tools/grid_deblock_probe.py` / `tools/grid_dc_probe.py`，96 帧 v2/seg_01）：
#:   * 只动边界两个像素、拉向**本侧块内**均值（``plain``）：横 1.364 → **2.368**；
#:   * 同上但按"台阶有多少是白给的"加权（``relief``，本函数的实现）：1.364 → 1.343，
#:     平均权重 0.02 —— 等于没动；
#:   * 把**块电平**向块空间 3×3 中值靠（块间电平差才是大头：4.47 灰阶 vs 块内 1.15）：
#:     cap=8 灰阶时 1.319 → **1.804**，cap=14 → 2.273，越线帧 22% → 100%。
#:   原因在 `tools/grid_shape_probe.py` 的逐相位数据里：跨界像素步长（1.6 灰阶）**远小于**
#:   块电平差（4.5 灰阶）—— 解码器本来就把块间差**摊成了块内斜坡**，边界上的不连续是被
#:   那个"杯形"残差部分抵消之后的结果。任何把块电平抹平/把边界像素钉到块电平的操作都是
#:   **拆掉这层抵消**，把 4.5 灰阶的块间差原样暴露成边界台阶，指标立刻变差。
#:   唯一朝好方向动的是**减去平稳杯形**（1.320/1.296、峰值 2.288 → 2.067），但代价是全图
#:   含亮部一起改 0.3--0.7 灰阶，换 0.02 的比值不值。
#: 所以这条留在包里只有两个用途：``MARQUEE_GRID_DEBLOCK=1`` 时的**对照实验开关**，以及
#: 它的判据本身（边界形状）以后还能复用。要真修这个 artifact，得在解码侧（int8 VideoVAE
#: 的转置卷积上采样）或者换精度，而不是在像素域打补丁 —— 见 :func:`dark_grid_blocking`
#: 文档末尾"三种形状"那一段。
GRID_DEBLOCK = env_int("MARQUEE_GRID_DEBLOCK", 0, lo=0, hi=1)
#: 低于这个比值不动手：无网格地板是 1.00，真实段常年 1.1--1.6，抬到 1.6 就等于关。
GRID_DEBLOCK_MIN_RATIO = env_float("MARQUEE_GRID_DEBLOCK_MIN_RATIO", 1.10, lo=1.0, hi=3.0)
#: 每条边界最多把边界像素拉回本侧平段电位的比例。1.0 = 完全拉平（会糊边缘）。
GRID_DEBLOCK_STRENGTH = env_float("MARQUEE_GRID_DEBLOCK_STRENGTH", 0.70, lo=0.0, hi=1.0)
#: 平段取样宽度（边界像素往里数这么多像素取均值当"本侧电位"）。
GRID_DEBLOCK_PLATEAU = env_int("MARQUEE_GRID_DEBLOCK_PLATEAU", 4, lo=2, hi=8)
#: 跨界台阶至少多大才值得动手（0--1 标度，0.01 ≈ 2.6 灰阶）。没有这道地板时
#: ``relief/step`` 会在**极小的噪声台阶**上也接近 1：分子分母同时趋零，判据却把它
#: 读成"整条台阶都是网格"。位移本身确实很小（受 step 约束），但动过的像素数会虚高，
#: 日志里的"动到 x% 像素"就没有解释力了。
GRID_DEBLOCK_MIN_STEP = env_float("MARQUEE_GRID_DEBLOCK_MIN_STEP", 0.010, lo=0.0, hi=0.5)
#: 单像素位移上限（0--1 标度）：判据再怎么误判，一个像素最多被挪这么多。
GRID_DEBLOCK_MAX_SHIFT = env_float("MARQUEE_GRID_DEBLOCK_MAX_SHIFT", 0.06, lo=0.0, hi=0.5)


def _gain_fit(prev_blocks, blocks):
    """相邻两帧的块均值拟合一个**整幅增益**，返回 ``(log g, 块间 IQR/g, 空间相关)``。

    ``prev_blocks`` / ``blocks`` 是 ``LIGHTING_GAIN_GRID²`` 个块均值（0--255 灰度）。
    判"这一段亮度变化是曝光在抖还是画面在动"只要这三个数：``log g`` 给幅度、
    ``IQR/g`` 给"64 块是不是同比例"、相关给"画面结构换没换"。

    返回 ``None`` 表示这一对帧没法谈增益（太暗、亮块不够）。刻意纯 python +
    :func:`_percentile`：本模块不引 numpy，测试要能用 AST 把这段抽出来离线跑。
    """
    if not prev_blocks or not blocks:
        return None
    ratios = [q / p for p, q in zip(prev_blocks, blocks) if p > 1.0]
    if len(ratios) < max(8, len(blocks) // 4):
        return None
    g = _percentile(ratios, 50)
    if g <= 1e-6:
        return None
    spread = (_percentile(ratios, 75) - _percentile(ratios, 25)) / g
    count = len(blocks)
    mean_p = sum(prev_blocks) / count
    mean_q = sum(blocks) / count
    var_p = sum((a - mean_p) ** 2 for a in prev_blocks)
    var_q = sum((b - mean_q) ** 2 for b in blocks)
    if var_p <= 1e-9 or var_q <= 1e-9:
        # 至少一帧**没有空间结构**（纯色、黑场）：相关系数在这里没有定义。取 1.0 而不是
        # 0.0 —— "一整幅纯色被整体调亮"正是最典型的频闪形状，判成"结构换了"就等于把
        # 频闪漏掉。真要从纯色里长出内容，比值离散度那道门槛先就崩了，不会靠这一句过关。
        corr = 1.0
    else:
        cov = sum((a - mean_p) * (b - mean_q) for a, b in zip(prev_blocks, blocks))
        corr = cov / math.sqrt(var_p * var_q)
    return (math.log(g), spread, corr)


def _is_gain_step(fit):
    """一次帧间增益是不是"整幅一起明/暗"（= 频闪的样子，不是运镜的样子）。"""
    return bool(fit) and abs(fit[0]) >= LIGHTING_GAIN_MIN \
        and fit[1] <= LIGHTING_GAIN_IQR_MAX \
        and fit[2] >= LIGHTING_GAIN_CORR_MIN


def _block_corr(prev, cur):
    """相邻两帧在 ``LIGHTING_GAIN_GRID²`` 个块均值上的 Pearson r —— "还是不是同一幅画面"。

    和 :func:`_gain_fit` 里的相关项同一个算法，但**不受"能不能拟合增益"那道门槛影响**：
    暗场面拟不出增益，空间结构的相关照样有意义。任一整幅无结构（纯色、黑场）时取 1.0
    而不是 0.0 —— 理由与 :func:`_gain_fit` 同处注释一致：相关在这里没定义，宁可不说，
    也不把"没定义"报成"画面塌了"。
    """
    if not prev or not cur or len(prev) != len(cur):
        return 1.0
    count = len(cur)
    mean_p = sum(prev) / count
    mean_q = sum(cur) / count
    var_p = sum((a - mean_p) ** 2 for a in prev)
    var_q = sum((b - mean_q) ** 2 for b in cur)
    if var_p <= 1e-9 or var_q <= 1e-9:
        return 1.0
    cov = sum((a - mean_p) * (b - mean_q) for a, b in zip(prev, cur))
    return cov / math.sqrt(var_p * var_q)


def lighting_stability(images, fps=FPS, replay_frames=0):
    """逐帧量光照慢漂 / 色温漂移 / 清晰度抖动 / 帧间闪烁 —— **只测量，不动像素**。

    2026-12-04 用户反馈「画质很差、光线不稳定还有频闪」。成片逐帧量下来发现三件
    事必须分开说，混在一起就会得出「没有频闪」的错误结论：

    1. **硬切不是频闪**。段内本来就有镜头切换，切点处亮度台阶可以到 40 灰阶。
       所以闪烁指标先把切点前后各 2 帧剔掉，只统计连续镜头内部。反过来也成立：
       **整幅来回摆的频闪也不是硬切** —— 判切点还多要求"台阶站得住"（切点前后各
       两帧的均值差留得住），否则逐帧明暗交替会被当成一连串切镜头，再被自己的
       剔除逻辑抹掉，等于把最该报的症状判成"没有症状"。
    2. **全局亮度其实很稳**（镜头内 |d2| 0.06--0.29 灰阶），用户说的"频闪"绝大
       部分是**清晰度**和**色温**在动：同一个镜头里 Laplacian 方差能摆 8 倍、
       r/g 能从 2.21 滑到 1.32。肉眼看就是"一会儿糊一会儿锐、一会儿暖一会儿白"。
       因此慢漂/色温/清晰度这三个趋势量都**按连续镜头各算一遍、报最严重那个**，
       而不是拿整段首尾比 —— 段内一切镜头，整段首尾比出来的永远是"剪辑"不是"漂"。
    3. **真正的帧间闪烁确实存在，但集中在段首回放窗**（实测某段前 14 帧 |d2|
       均值 3.5，是正常镜头的 12 倍）—— 那是锚定交接区，不是整段。

    ★ 2026-12-04 把上面第 3 条落成参数：``replay_frames`` 是这一段开头那段
      「交接回放窗」的帧数（``apply_latent_continue`` 钉进 latent 的上一段尾巴，
      实测 12 token = 39 帧 = 1.625s）。它**不是**这一段的内容 —— 拼接时
      ``video_io.resolve_join_points`` 按 skip 正好裁掉，成片里一帧都不播。而模型
      对它是"重演一遍"而不是逐帧拷贝：同一批尾巴 latent 解出来，回放窗内 |d2|
      均值 2.51 灰阶、段身只有 0.17（实测 PROJECT_NAME_FIX3 seg_01 尾 39 帧 vs
      seg_02 头 39 帧，逐帧平均绝对差最大 25.7 灰阶）。以前这个窗口和段身混在
      一起统计，于是两头都出错：**该报的没报**（段首在闪，被段身的平稳摊薄到阈值
      以下），**不该报的报了**（用户打开 seg_0N.mp4 看到前 1.6 秒在闪，日志却说
      一切正常）。现在段身指标只量 skip 之后，回放窗单独量、单独由
      :func:`lighting_replay_note` 出一句**说明**（不是报警，不进
      :func:`lighting_stability_note` 的建议句）。``replay_frames=0``（第一段、
      像素交接、或调用方没给）时行为与以前逐字节一致。

    指标逐帧算，分批只到 16 帧，不复制整段 float32。返回 ``None`` 表示帧数太少
    （<8 帧）没法谈稳定性，调用方按"没测"处理，不要当成"通过"。
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim != 4 or int(images.shape[0]) < 8 or images.shape[-1] < 3:
        return None
    frames = int(images.shape[0])
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                          dtype=torch.float32)
    luma, tint, blue, sharp, mean_abs, grid_blocks = [], [], [], [], [], []
    previous = None
    for start in range(0, frames, 16):
        source = images[start:start + 16, :, :, :3].detach()
        batch = source.float()
        # 与 decoder_color_noise 同一套归一化：整数张量一律按 0--255 解释。
        if not source.is_floating_point() or float(batch.max()) > 1.5:
            batch = batch / 255.0
        batch = batch.clamp(0.0, 1.0).permute(0, 3, 1, 2)
        red, green, blue_channel = batch[:, 0:1], batch[:, 1:2], batch[:, 2:3]
        y = (0.299 * red + 0.587 * green + 0.114 * blue_channel) * 255.0
        laplacian = torch.nn.functional.conv2d(
            y, kernel.view(1, 1, 3, 3).to(y.device))
        y2d = y[:, 0]
        luma.extend(y2d.mean(dim=(1, 2)).tolist())
        sharp.extend(laplacian[:, 0].var(dim=(1, 2)).tolist())
        r_means = red[:, 0].mean(dim=(1, 2)).tolist()
        g_means = green[:, 0].mean(dim=(1, 2)).tolist()
        b_means = blue_channel[:, 0].mean(dim=(1, 2)).tolist()
        for r_m, g_m, b_m in zip(r_means, g_means, b_means):
            gm = g_m or 1e-6
            tint.append(r_m / gm)
            blue.append(b_m / gm)
        if previous is None:
            mean_abs.append(0.0)
        else:
            mean_abs.append(float((y2d[0] - previous).abs().mean()))
        if int(y2d.shape[0]) > 1:
            mean_abs.extend((y2d[1:] - y2d[:-1]).abs().mean(dim=(1, 2)).tolist())
        # 频闪归因用的 8×8 块均值：一次批算替代逐帧调用。
        grid_blocks.extend(torch.nn.functional.adaptive_avg_pool2d(
            y, LIGHTING_GAIN_GRID).flatten(1).tolist())
        previous = y2d[-1].clone()      # 仅保留批末帧，避免把整批像素钉在显存上
        del source, batch, red, green, blue_channel, y, y2d, laplacian

    # 后面全是逐帧标量序列上的统计，用纯 python 就够（最多 ~360 帧），
    # 这样本函数不依赖 numpy，离线 AST 测试抽出来也能直接跑。
    # ★ 逐帧**结构相关**（``frame_corr[i]`` = 第 i-1 帧 → 第 i 帧，8×8 块均值上的
    #   Pearson）。MAD 量"动了多少"，这个量"画面还是不是同一幅"：快速摇镜能把 MAD 顶到
    #   基线 3 倍而结构不动（2026-12-11 实机：0.69--0.80），一次真正的换机位 MAD 未必更
    #   大但结构一定塌（实测剧本内切点 0.20/0.61，剧本外的断裂 0.03/0.24）。切点核对以
    #   前只有幅度一条腿，忙镜头把自己的 p90 抬起来，紧随其后的真断裂就掉到点名线以下。
    #   64 个数在频闪归因里已经取过，这里不多走一遍像素。
    frame_corr = [1.0]
    for index in range(1, frames):
        frame_corr.append(_block_corr(grid_blocks[index - 1], grid_blocks[index]))
    delta = [luma[i + 1] - luma[i] for i in range(frames - 1)]
    second = [0.0] * frames
    for i in range(1, frames - 1):
        second[i] = luma[i] - 0.5 * (luma[i - 1] + luma[i + 1])
    cuts = []
    # 前后各留满 2 帧才谈得上"台阶站不站得住"：首尾 1 帧处的切点判不准，宁可不判
    # （那里的差异本来也落在段首回放窗里，由闪烁指标负责报）。
    for index in range(2, frames - 1):
        if abs(delta[index - 1]) < LIGHTING_CUT_DELTA:
            continue
        if mean_abs[index] < LIGHTING_CUT_MEANABS:
            continue
        # ★ 台阶得**站得住**才算硬切。逐帧明暗交替的整幅频闪每一步都是大台阶，
        #   但它没有"新场景"：再往后两帧的平均又摆回切点前那个电平。真硬切之后
        #   画面在新电平上继续，前后两帧的均值差留得住。少了这一条判据，段首那种
        #   整幅闪烁会被整段认成"全是硬切"，然后被下面的 near_cut 剔除逻辑把闪烁
        #   指标自己关掉 —— 最该报的问题反而没声音了。
        before = luma[index - 2:index]
        after = luma[index:index + 2]
        shift = abs(sum(after) / 2.0 - sum(before) / 2.0)
        if shift < 0.5 * abs(delta[index - 1]):
            continue
        cuts.append(index)

    near_cut = set()
    for cut in cuts:
        for i in range(max(0, cut - 2), min(frames, cut + 3)):
            near_cut.add(i)
    # 段首回放窗（交接重演区）不进段身统计：它会被拼接整段裁掉，成片里一帧都没有。
    # 跨界那一帧两边都不算 —— |d2| 要吃 i-1/i/i+1 三帧，任一帧落在窗外就同时污染
    # 两侧（段身第一帧的 d2 会一直够到窗外最后一帧，实测把静止段身的均值抬到 0.34）。
    head = int(max(0, min(int(replay_frames or 0), frames - 8)))
    quiet = [i for i in range(1, frames - 1)
             if i not in near_cut and i > head]
    quiet_second = sorted(abs(second[i]) for i in quiet)
    replay_second = sorted(abs(second[i]) for i in range(1, max(1, head - 1)))

    # ★★ 频闪**归因**（2026-12-05）：上面那三个 flicker_* 只回答"摆得多大"，回答不了
    #   "是曝光在抖还是镜头在动"。成片实测这个区别是决定性的 —— 粗筛在 PROJECT_NAME_FIX3
    #   上报了 25 个"镜头内闪"，逐帧看图全是摇镜与淡出，一处真频闪都没有；节点日志要是
    #   只丢一句"帧间亮度来回摆"，用户就会去改采样/加步数，而那个方向根本不解决问题。
    #   所以这里拿块均值给每一处大 |d2| 定性：**只加判决用的数字，不动任何既有阈值**。
    gains = [None] * frames
    for index in range(1, frames):
        gains[index] = _gain_fit(grid_blocks[index - 1], grid_blocks[index])
    big_steps = [index for index in quiet if abs(second[index]) >= LIGHTING_FLICKER_D2]
    gain_steps = []
    for index in big_steps:
        step = gains[index] if _is_gain_step(gains[index]) else (
            gains[index + 1] if index + 1 < frames and _is_gain_step(gains[index + 1])
            else None)
        if step:
            gain_steps.append((index, step[0]))
    # 一次"闪" = 方向相反的整幅增益连着来（帧距 ≤3、至少 2 次翻转）。单调变暗是淡出
    # 或走位，不是闪 —— 成片片尾那 12 处增益台阶就是这么被排除掉的。
    gain_runs, current = [], []
    for index, log_gain in gain_steps:
        if current and index - current[-1][0] <= 3 and (
                log_gain > 0) != (current[-1][1] > 0):
            current.append((index, log_gain))
        else:
            if current:
                gain_runs.append(current)
            current = [(index, log_gain)]
    if current:
        gain_runs.append(current)
    gain_flickers = [run for run in gain_runs if len(run) >= 2]

    window = max(3, int(round(LIGHTING_WINDOW_SECONDS * float(fps))))
    half = max(1, window // 2)

    def smoothed(series):
        """居中滑动平均。慢漂的定义就是"2 秒尺度上剩下的趋势"，窗口太短会把
        真实闪烁当漂移，太长又看不见漂移。"""
        if len(series) < window:
            return list(series)
        padded = ([series[0]] * half + list(series)
                  + [series[-1]] * (window - half - 1))
        return [sum(padded[i:i + window]) / window for i in range(len(series))]

    # ★ 慢漂 / 色温 / 清晰度必须**按连续镜头**量，不能拿整段头尾比。
    #   段内有一刀硬切时，整段首尾亮度自然差出一截 —— 那是剪辑，不是"光线不稳"。
    #   而 2026-12-04 用户的实际主诉恰恰是"同一个镜头里光在慢慢变"（实测某段
    #   无切点长镜头里 r/g 从 2.21 滑到 1.32）。所以逐镜头各算一遍，报最严重那个，
    #   并把镜头区间一起交出去，让告警能说清是哪一段帧在漂。
    shots = []
    cursor = 0
    for cut in cuts:
        if cut > cursor:
            shots.append((cursor, cut))
        cursor = cut
    shots.append((cursor, frames))
    shots = [(lo, hi) for lo, hi in shots if hi - lo >= 4] or [(0, frames)]
    if head > 0:
        # 整段落在回放窗里的镜头不参与漂/色温/清晰度统计（那些帧不进成片）；
        # 跨界的镜头从 head 起算。head=0 时这一句等价于原样，行为不变。
        shots = [((head if lo < head else lo), hi) for lo, hi in shots
                 if hi - head >= 4] or [(head, frames)]

    def _drift(series, lo, hi):
        smooth = smoothed(series[lo:hi])
        reach = min(half, max(1, (hi - lo) // 2))
        return (sum(smooth[-reach:]) / reach) - (sum(smooth[:reach]) / reach)

    stats = []
    for lo, hi in shots:
        p05 = _percentile(sharp[lo:hi], 5)
        p95 = _percentile(sharp[lo:hi], 95)
        stats.append({
            "range": (lo, hi),
            "luma_drift": _drift(luma, lo, hi),
            "tint_drift": _drift(tint, lo, hi),
            "tint_range": [min(tint[lo:hi]), max(tint[lo:hi])],
            "sharpness_p05": p05, "sharpness_p50": _percentile(sharp[lo:hi], 50),
            "sharpness_p95": p95, "sharpness_spread": p95 / max(p05, 1e-6),
        })
    worst_y = max(stats, key=lambda item: abs(item["luma_drift"]))
    worst_t = max(stats, key=lambda item: abs(item["tint_drift"]))
    worst_s = max(stats, key=lambda item: item["sharpness_spread"])
    body_d2 = (sum(quiet_second) / len(quiet_second)) if quiet_second else 0.0
    replay_d2 = (sum(replay_second) / len(replay_second)) if replay_second else 0.0

    # ★ 子帧读出周期（2026-12-10）：H3 的视频 VAE 解码器是 patchify 的 —— 一个 token
    #   一次读出 4 帧 × 16×16 像素，四个子帧各走 proj_out 的一组行。有一份权重在这里
    #   不对称：每 17 帧里那 4 帧（子帧 3）比其余 13 帧锐，成片看就是清晰度以 0.71 秒
    #   为周期在呼吸。**采样侧改不动它**（同一份 latent 换权重就消失），所以它必须单独
    #   量出来，否则「清晰度忽高忽低」会被整个归给采样，用户白烧一遍显卡。
    #   17 = tokens_chunk_size(5) × vae_ratio_t(4) − frame_pre_padding(3)；写出的第 n 帧
    #   对应子帧 ((n % 17) + 3) % 4。实测两段成片：18/18 与 12/12 个周期都是子帧 3 最锐。
    #   逐周期比而不是整段按子帧分组：一个周期之内内容近似常数，整段的清晰度却能差
    #   好几倍，分组后各组的取样位置并不均衡，组间差会被内容冒充成子帧效应。
    #
    #   ★ 两个口径上的坑（2026-12-11 复测时定位，别照着旧注释推理）：
    #   1. 类 3 装的是 **5 个相位**（0/4/8/12/16），不是"那 4 帧 vs 其余 13 帧"。
    #      (p+3)%4 对 p≥1 恰好等于「组内第几帧」，可 p=0 那个**单帧 token** 也被折进了
    #      同一类。所以这个统计说的是「组末帧这一族更锐」，它没法把单帧 token 从组末帧
    #      里择出来 —— 下面另开 ``subframe_singleton`` 专门量它，别拿类号当机制结论。
    #   2. **「换一份 VAE 权重就消失」从未被跨段证实**。同一份权重、同一条解码路径，
    #      seg_01 峰/谷 1.658（相位 0 = 1.228×）而 seg_02 只有 1.108（相位 0 = 0.978×），
    #      两段同相位锐度比的互相关 −0.117。周期确实存在，但它不是解码器的不变量，
    #      更可能是「段长/内容 + 读出位置」的联合。归因写死成解码器，用户换完权重
    #      发现没变，就再不会信这个节点的其它诊断了。
    sub_pairs = []
    sub_singles = []
    for base in range(0, frames, 17):
        # 周期首帧 = 那个**单帧 token**（1/4/4/4/4 里的 1）。它被 ((n%17)+3)%4 折进了
        # 类 3，光看类号分不清呼吸是它带来的还是组末帧带来的，所以单独量一份。
        if base > head and base not in near_cut:
            _rest = [sharp[n] for n in range(base + 1, min(base + 17, frames))
                     if n > head and n not in near_cut]
            if len(_rest) >= 8:
                _rf = sum(_rest) / len(_rest)
                if _rf > 0.0:
                    sub_singles.append(sharp[base] / _rf)
        by_class = {}
        for n in range(base, min(base + 17, frames)):
            if n <= head or n in near_cut:
                continue
            by_class.setdefault(((n % 17) + 3) % 4, []).append(sharp[n])
        if len(by_class) < 3:
            continue
        means = {key: sum(values) / len(values) for key, values in by_class.items()}
        best = max(means, key=means.get)
        others = [value for key, value in means.items() if key != best]
        floor = sum(others) / len(others)
        if floor <= 0.0 or means[best] <= 0.0:
            continue                      # 纯色/静止帧：没有可比的清晰度，弃权
        sub_pairs.append((best, means[best] / floor))
    sub_class, sub_share, sub_ratio = None, 0.0, 1.0
    if sub_pairs:
        tally = {}
        for best, _ in sub_pairs:
            tally[best] = tally.get(best, 0) + 1
        sub_class = max(tally, key=tally.get)
        sub_share = tally[sub_class] / float(len(sub_pairs))
        _gains = [gain for best, gain in sub_pairs if best == sub_class]
        sub_ratio = sum(_gains) / len(_gains)
    sub_singleton = (sum(sub_singles) / len(sub_singles)) if sub_singles else 1.0

    return {
        "frames": frames, "fps": float(fps),
        "hard_cuts": cuts,
        "shots": len(stats),
        "luma_range": [min(luma), max(luma)],
        "luma_drift": worst_y["luma_drift"],
        "luma_drift_shot": worst_y["range"],
        "tint_drift": worst_t["tint_drift"],
        "tint_drift_shot": worst_t["range"],
        "tint_range": worst_t["tint_range"],
        "blue_tint_range": [min(blue), max(blue)],
        "sharpness_p05": worst_s["sharpness_p05"],
        "sharpness_p50": _percentile(sharp, 50),
        "sharpness_p95": worst_s["sharpness_p95"],
        "sharpness_spread": worst_s["sharpness_spread"],
        "sharpness_shot": worst_s["range"],
        "flicker_frames_measured": len(quiet),
        "flicker_abs_d2_mean": body_d2,
        "flicker_abs_d2_p95": _percentile(quiet_second, 95) if quiet_second else 0.0,
        "flicker_share_ge_limit": (
            sum(1 for value in quiet_second if value >= LIGHTING_FLICKER_D2)
            / float(len(quiet_second))) if quiet_second else 0.0,
        # ★ 上面那处的**归因**（2026-12-05）：大 |d2| 里有多少是整幅增益在摆（真频闪）、
        #   有多少只是画面在动（摇镜/换机位/淡出）。``flicker_gain_events`` 是"方向相反
        #   且连着来"的次数 —— 报"频闪"要看这个数，前两个数只说明摆幅。
        #   既有阈值一个没动，这三个字段只加不改，日志与旧工作流都不受影响。
        "flicker_gain_steps": len(gain_steps),
        "flicker_motion_steps": len(big_steps) - len(gain_steps),
        "flicker_gain_events": len(gain_flickers),
        # ★ 段首回放窗单独量。它不进成片，但它是用户"打开 seg_02.mp4 一看就崩了"
        #   的那个东西，不报出来就只能靠人肉背锅。
        "replay_frames": head,
        "replay_abs_d2_mean": replay_d2,
        "replay_abs_d2_p95": _percentile(replay_second, 95) if replay_second else 0.0,
        "replay_vs_body_d2": (replay_d2 / max(body_d2, LIGHTING_REPLAY_BODY_FLOOR)
                              if replay_d2 else 0.0),
        # ★ 逐帧帧间平均绝对差原样带出去（``mean_abs[i]`` = 第 i-1 帧 → 第 i 帧）。
        #   这是 :func:`cut_plan_match` 唯一的输入：核剧本切点要的是**每一帧**的
        #   跳变幅度，而上面所有指标都是聚合量，回答不了"5.600s 那一刀切了没"。
        #   复用已算好的序列，切点核对因此不多走一遍像素。帧号口径以 0 为基底。
        "frame_mad": mean_abs,
        # ★ 与 ``frame_mad`` 同底数的结构序列（口径见上面 ``frame_corr`` 的注释）：
        #   :func:`cut_plan_match` 用它把"忙镜头里被幅度门槛藏住的断裂"捞回来。缺它
        #   就等于退回只看幅度 —— 老调用方、老存档都不受影响。
        "frame_corr": frame_corr,
        # ★ 子帧读出周期的读数（2026-12-10）。三个数一起看：``subframe_cycles`` 够不够
        #   多（判决门槛在 :func:`lighting_stability_note`，那里的"赢数比随机多 6 次以上"
        #   才是真正管住误报的那一条），``subframe_sharp_share`` 是"多少个周期投给同一个
        #   子帧"，``subframe_sharp_ratio`` 是那个子帧比其余子帧锐多少。单独一个比值会被
        #   内容骗：某段正好在子帧 3 的取样位置上换了个更锐的镜头。
        "subframe_period": 17,
        "subframe_cycles": len(sub_pairs),
        "subframe_sharp_class": sub_class,
        "subframe_sharp_share": sub_share,
        "subframe_sharp_ratio": sub_ratio,
        "subframe_singleton": sub_singleton,
    }


def lighting_replay_note(metrics):
    """段首**回放窗的说明**（刻意不是报警）；看不出明显重演就 ``None``。

    2026-12-04：用户报「画面崩了」，量出来是每段开头 39 帧（12 个 video token）的
    交接重演 —— 段身 |d2| 均值 0.18，回放窗 2.51（10 倍），逐帧 MAD 最大 25.7 灰阶。
    拼接时 ``video_io.resolve_join_points`` 把整窗裁掉，成片里一帧都不留，所以这**不是
    故障**；但分段文件本身就长这样，不说一句就会被当成崩了。

    单独一个函数、单独一行日志（不带 ⚠），因为它不该和"加步数/接参考图"那段建议混在
    一起 —— 那套建议对这个窗是完全错的：窗本来就是拿来重演的。
    门槛要**绝对幅度 + 相对段身倍数**同时成立：只有前者会把本来就抖的镜头说成交接问题
    （那种情况由 :func:`lighting_stability_note` 自己报），只有后者会在轻微波动上放大题。
    绝对幅度量 **p95 不量均值**：重演的形状是"几帧很凶 + 几十帧很平"，均值会被平的那
    几十帧稀释（2026-12-05 真实 seg_05：均值 1.30 不过 1.5 的门槛，p95 4.28），于是这句
    解释在最该出现的时候沉默。倍数仍用均值/均值，因为"是不是比段身夸张"要的是整体水位。
    """
    if not metrics:
        return None
    if not (metrics.get("replay_frames", 0) >= 8
            and metrics.get("replay_abs_d2_p95", 0.0) >= LIGHTING_REPLAY_D2
            and metrics.get("replay_vs_body_d2", 0.0) >= LIGHTING_REPLAY_RATIO):
        return None
    return ("本段前 %d 帧（%.2fs）是段间交接的**回放窗**：|d2| 均值 %.2f（p95 %.2f），是段身 "
            "%.2f 的 %.1f 倍 —— 模型把上一段尾部重演了一遍，这几帧画面会明显跳。拼接时整窗"
            "裁掉，成片里没有这些帧；直接播这个分段文件看着像崩了，属正常。"
            % (int(metrics["replay_frames"]),
               int(metrics["replay_frames"]) / max(metrics.get("fps") or FPS, 1.0),
               metrics["replay_abs_d2_mean"], metrics["replay_abs_d2_p95"],
               metrics["flicker_abs_d2_mean"], metrics["replay_vs_body_d2"]))


def lighting_stability_note(metrics):
    """把 :func:`lighting_stability` 的数值翻成一句可执行的中文告警；没问题就 None。

    刻意**不**在这里给"帮你修好"的选项：糊、色温漂、清晰度摆动都是采样与条件侧的
    问题，后期锐化/白平衡/中值只能把症状抹平，还会把细节本身抹掉。所以告警只说
    实测数字 + 该去改哪个开关。

    ★ 2026-12-10 加了一个**反例**：清晰度按 17 帧一个周期呼吸**不是**采样问题，是视频
    VAE 解码器的子帧读出不对称。那一句接在建议句之后单独说，不触发时返回值逐字节不变。
    以前没有它，用户拿到"清晰度忽高忽低 → 加步数"的建议会白烧一遍显卡（同一份 latent
    换权重就消失，加多少步都不变）。
    """
    if not metrics:
        return None
    parts = []

    def tag(key):
        """把"漂的是哪个镜头"标出来；整段只有一个镜头时不必啰嗦。"""
        span = metrics.get(key)
        if not span or metrics.get("shots", 1) <= 1:
            return ""
        return "（第 %d--%d 帧内）" % (int(span[0]), int(span[1]) - 1)

    if abs(metrics["luma_drift"]) >= LIGHTING_DRIFT_LUMA:
        parts.append("镜头内亮度慢漂 %+.1f 灰阶%s"
                     % (metrics["luma_drift"], tag("luma_drift_shot")))
    if abs(metrics["tint_drift"]) >= LIGHTING_DRIFT_TINT:
        parts.append("色温漂移 Δ(R/G) %+.2f%s，R/G 跨 %.2f--%.2f"
                     % (metrics["tint_drift"], tag("tint_drift_shot"),
                        metrics["tint_range"][0], metrics["tint_range"][1]))
    if metrics["sharpness_spread"] >= LIGHTING_SHARP_SPREAD and metrics["sharpness_p50"] > 0:
        parts.append("清晰度忽高忽低（Laplacian 方差 p5 %.1f / p95 %.1f，%.1f 倍%s）"
                     % (metrics["sharpness_p05"], metrics["sharpness_p95"],
                        metrics["sharpness_spread"], tag("sharpness_shot")))
    if (metrics["flicker_abs_d2_mean"] >= LIGHTING_FLICKER_D2
            or metrics["flicker_share_ge_limit"] >= LIGHTING_FLICKER_SHARE):
        parts.append("连续镜头内部帧间亮度来回摆（|d2| 均值 %.2f、p95 %.2f 灰阶，"
                     "%.0f%% 的帧 ≥%.1f；已排除 %d 个硬切前后各 2 帧）"
                     % (metrics["flicker_abs_d2_mean"], metrics["flicker_abs_d2_p95"],
                        metrics["flicker_share_ge_limit"] * 100.0,
                        LIGHTING_FLICKER_D2, len(metrics["hard_cuts"])))
        # ★ 归因跟着上面那句走（2026-12-05）。没有它，"帧间亮度来回摆"会被自动翻译成
        #   "加步数/换采样"，而成片实测那种摆动其实是摇镜 —— 方向错了，重渲一遍也不会变。
        gain_steps = metrics.get("flicker_gain_steps")
        motion_steps = metrics.get("flicker_motion_steps")
        gain_events = metrics.get("flicker_gain_events")
        if gain_steps is None or motion_steps is None:
            pass                      # 老 metrics 字典（手搓的/别处生成的）：不猜，少说一句
        elif gain_events:
            parts.append("其中 %d/%d 处是**整幅明暗在来回**（翻向 %d 次）—— 这才是频闪"
                         % (gain_steps, gain_steps + motion_steps, gain_events))
        elif not gain_steps:
            parts.append("可这 %d 处大摆动里**没有一处**是整幅同缩放（8×8 块均值拟合：各块"
                         "各变各的、前后帧结构在换）—— 那是运镜与换机位，不是曝光频闪，"
                         "加步数换采样对它无效，要改的是剧本的运镜写法与镜头长度"
                         % (gain_steps + motion_steps))
        else:
            parts.append("%d/%d 处是整幅一起明/暗、但**没翻回来**（单向台阶，像淡出或走位，"
                         "不是频闪）" % (gain_steps, gain_steps + motion_steps))

    if not parts:
        advice = None
    else:
        advice = ("%s。这是采样/条件侧的问题，后期锐化或白平衡只会把细节一起抹掉："
                  "优先按上面的采样器建议加步数、把场景参考图接到剧本点名的槽位、"
                  "并把参考图尺寸从 match 换成 max（**两处都要改**：导演节点 与 "
                  "H3 链路设置；只改链路设置不生效，因为导演节点会先压一次；"
                  "代价是显存与时间）。" % "；".join(parts))

    # ★ 子帧读出周期（2026-12-10）：这是**解码器权重**的毛病，上面那句「加步数/换参考图」
    #   对它一点用都没有 —— 同一份 latent 换一份 VAE 就消失。所以单独成句、接在建议句
    #   **之后**，建议句一个字不改：不触发时返回值与改动前逐字节相同。
    #
    #   门槛四道，缺一不可，其中前两条是「别把内容当成结构」：
    #   * ``cycles >= 8``：再少就凑不出四个子帧都取到样的周期，说了也没法查。
    #   * ``share >= 0.60``：只有这个占比以上才谈得上「每 17 帧一个样」。
    #   * ``wins - cycles/4 >= 6``：占比是相对量，周期一多它就不够了 —— 20 个周期里
    #     赢 12 个，占比 0.60 看着够，可那比随机多不了多少。随机（没有子帧结构）时
    #     每个周期谁最锐近似四选一，赢数期望是 cycles/4；超出 6 次以上才叫有结构。
    #     实测 seg_02：段首回放窗 39 帧被剔掉后只剩 10 个周期，旧的「cycles>=12」门槛
    #     正好把它挡在外面 —— 那是一段**真有**毛玻璃的片子，漏报比误报贵得多。
    #   * ``ratio >= 1.03``：那个子帧得真的更锐。纯色/静止帧比值恒等于 1，本来就
    #     进不了（周期层面就弃权了），这条挡的是"四个子帧几乎一样"的弱结构。
    #
    #   误报率是**实测**的（2026-12-10）：拿真实成片的帧在**每个 17 帧周期内部**打乱
    #   顺序 —— 子帧与位置的对应关系被打断，画面内容与时间连续性都还在 —— 800 次里报出
    #   2 次（0.25%），两次的余量是 6.00 与 6.75，正好压在线上；全局打乱（连连续性也没了）
    #   400 次 0 次。同一批帧不动的时候余量是 13.50（seg_01，18/18 个周期）与 7.50
    #   （seg_02，10/10 个周期）。余量线定在 6 而不是 7：误报的代价只是日志里多一句，
    #   漏报的代价是用户照着"加步数"白烧 20 分钟；而 10 个周期赢 9 个（余量 6.5）这种
    #   真实弱样本必须报得出来。周期内部的打乱比干净 VAE 更难 —— 干净 VAE 的清晰度压根
    #   不随子帧变，所以上面这个 0.25% 是**上限**。
    _cycles = int(metrics.get("subframe_cycles", 0))
    _share = float(metrics.get("subframe_sharp_share", 0.0))
    _wins = int(round(_share * _cycles))
    sub_note = None
    if (_cycles >= 8 and _share >= 0.60 and _wins - 0.25 * _cycles >= 6.0
            and metrics.get("subframe_sharp_ratio", 1.0) >= 1.03):
        sub_note = ("另：清晰度按 **每 %d 帧一个周期**在呼吸 —— %d 个周期里有 %d 个都是"
                    "第 %s 个子帧最锐，比其余子帧平均锐 %.1f%%。这与**视频 VAE 解码器**"
                    "的 token 网格（1/4/4/4/4，5 个 token ↔ 17 帧）同相位，不是采样问题："
                    "加步数、换参考图、后期锐化都改不动它。周期首帧那个**单帧 token** "
                    "相对同周期其余帧是 %.2f× —— 明显大于 1 说明呼吸出自单帧 token，"
                    "接近 1 说明出自组末帧。读数只证明「周期存在」，不证明它由权重决定："
                    "实测同一份权重、同一条解码路径在另一段并不重现（两段同相位锐度比"
                    "互相关 −0.12），所以别为它重渲已经满意的段。"
                    % (int(metrics.get("subframe_period", 17)), _cycles, _wins,
                       metrics.get("subframe_sharp_class"),
                       (metrics.get("subframe_sharp_ratio", 1.0) - 1.0) * 100.0,
                       float(metrics.get("subframe_singleton", 1.0))))

    if advice is None:
        return sub_note
    return advice + (sub_note or "")


def _shot_boundaries(prompt):
    """把剧本里的 ``[Shot N] At 00:MM.mmm`` 读成期望切点。

    返回 ``[(最早秒, [镜号], [组内每个标号自己的秒])]``，按时间升序。刻意不用正则：
    本模块从头到尾没有 ``re``，字符串扫描够用，离线 AST 抽函数测试也不用打桩。
    三个口径值得记下：

    * **同一时刻（相差 ≤ ``CUT_PLAN_TOLERANCE_S``）的多个镜号并成一组**。实测剧本
      真写过 ``[Shot 3] At 00:02.200`` 与 ``[Shot 4] At 00:02.200``，也写过只隔
      0.4 s 的 ``10.600`` / ``11.000`` —— 模型在那半秒里只可能落一刀，拆成两个期望
      就会凭空多报"没切"。合并的同时记成剧本自身的问题（见 collisions）。
    * **组内每个标号自己的秒都要留着**：判"切偏多少"是对**最近的**那个标号算的。
      否则一组 10.600/11.000 的期望、画面 11.792 s 才跳，会按 10.600 记成偏 1.19 s
      （超出迟到窗 →"没切"+"剧本外乱跳"），而真相只是偏 0.79 s 的"切晚了"。
    * 第 1 镜的 ``00:00.000`` 是段首、不是切点，丢掉（留着它还会把 0.5 s 处的真
      切点并进它那一组吃掉）。
    """
    marks = []
    for raw in (prompt or "").splitlines():
        line = raw.strip()
        if not line.startswith("[Shot"):
            continue                       # 连续性说明里的 (appears in [Shot 2]) 不算
        close = line.find("]")
        digits = line[5:close].strip() if close > 5 else ""
        if not digits.isdigit():
            continue
        tail = line[close + 1:].lstrip()
        if tail[:2].lower() == "at":
            tail = tail[2:].lstrip()
        stamp = ""
        for char in tail[:12]:             # 取 "00:01.600"，后面紧跟的正文停在此
            if char.isdigit() or char in ":.":
                stamp += char
            else:
                break
        bits = stamp.split(":")
        if len(bits) != 2 or "." not in bits[1]:
            continue                       # 没写时间戳的镜头标号不作为切点
        try:
            second = int(bits[0]) * 60 + float(bits[1])
        except ValueError:
            continue
        if second <= 0.0:
            continue      # 第 1 镜的 00:00.000 是段首；留着它会把 0.5s 的真切点并掉
        marks.append((second, int(digits)))
    grouped = []
    for second, num in sorted(marks):
        if grouped and second - grouped[-1][2][-1] <= CUT_PLAN_TOLERANCE_S:
            grouped[-1][1].append(num)
            grouped[-1][2].append(second)
        else:
            grouped.append([second, [num], [second]])
    return [(item[0], item[1], item[2]) for item in grouped]


# ============================================================================
# 成片首帧 vs 参考图 —— "参考板被当内容渲出来"的核对
# ============================================================================
#
# 门槛是 2026-12-12 现场标定的（曹贼的性价比v2 seg_01，294 帧 @24fps，四张参考全接，
# 736×416）。逐帧对四张参考量 128×72 灰度归一化互相关，取每帧的最大值：
#
#   帧号   0     1     2     3     4     5     6     7     8     9
#   相关  0.660 0.708 0.150 0.146 0.142 0.139 0.138 0.133 0.128 0.126
#   最佳  P4    P4    P4    P4    P4    P4    P4    P4    P2    P2
#
# 段身（第 3 帧起 291 帧）分布 p50 **0.120** / p90 **0.258** / p99 0.350、全程最大
# **0.355**。也就是说"残留"（0.66--0.71）与"正常"（≤0.355）之间空着 0.30 的带宽 ——
# 门槛放 0.50 时两边各有 ~0.15 余量，不是勉强切开。
#
# ★ 为什么还要 ``gap`` 这一条：段首过线本身不够。一张大面积中性灰的场景板、或一段
#   本来就在拍参考图同机位的镜头，都可能让段首相关抬到 0.5 上下而画面完全正常。
#   残留的定义是**只有段首像参考、切走之后就不像了**，所以要求段首比段身 p90 高出
#   0.20 以上。上面那组数 gap 是 0.45，是门槛的两倍多。
#
# ★ 口径写死在这里，别与别的指标混读：灰度（丢色，白板与彩板同分）、固定 128×72
#   （参考板与画布比例不同，两边都硬拉进同一格 —— 残留本来就是"整块板被铺满画幅"，
#   硬拉正是它成立的方式）、逐帧取"对全部参考的最大值"（不知道用户接了几张相似图）。
#   量的是**成片张量**（进编码器之前），与从 mp4 量的脚本差一代编码，方向见
#   :func:`dark_grid_blocking` 那段"三级实测"的教训。
REF_RESIDUE_SIZE = 128            # 灰度比对图宽度，高度按画布比例
REF_RESIDUE_HEAD_FRAMES = 8       # 只看段首这几帧：残留是"头几帧"，不是整段
REF_RESIDUE_CORR = 0.50           # 段首与某张参考的相关过线才算可疑
REF_RESIDUE_GAP = 0.20            # 且要比段身 p90 至少高出这么多才算残留
REF_RESIDUE_BODY_QUANTILE = 90    # 段身对照用的分位


def _ref_residue_vectors(batch, size):
    """一批 ``(n,H,W,>=3)`` -> 每帧一条**去均值并归一**的灰度向量（NCC 的行）。

    归一化与 :func:`lighting_stability` / :func:`dark_grid_blocking` 同一套：非浮点
    或最大值 >1.5 就按 0--255 读。搬到 CPU 做：这只是 128×72 的比对，不值得在渲染
    路径上占显存，而质检绝不该把显存顶到 OOM。
    """
    rgb = batch[..., :3].detach().to("cpu", torch.float32)
    if float(rgb.max()) > 1.5:
        rgb = rgb / 255.0
    gray = (rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587
            + rgb[..., 2] * 0.114).unsqueeze(1)
    flat = functional.interpolate(gray, size=size, mode="area")
    flat = flat.reshape(flat.shape[0], -1)
    flat = flat - flat.mean(dim=1, keepdim=True)
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-6)


def ref_residue(images, refs, fps=FPS, head_frames=REF_RESIDUE_HEAD_FRAMES,
                skip=0):
    """段首几帧是不是**参考图本身** —— 只测量、只报告，不动一个像素。

    动机（2026-12-12 用户反馈「输出的视频和参考图没啥关系」+「故障首帧残留参考图」）：
    四张 2048×1088 的四视图白板接进导演台，``ref_multiview`` 是 off，于是整块板
    作为一路参考 token 进了模型；成片头 2 帧（0.083s）**就是那块板**，第 2 帧一次
    MAD 141 的硬切才进 Shot 1，此后画面与参考几乎无关（相关 0.12）。而包里此前
    **没有任何一处**把成片帧和参考图放在一起比 —— ``_check_ref_slots`` 只数槽位、
    ``_ref_role_notes`` 只看声明与图对不对得上、:func:`cut_plan_match` 只看帧间跳。
    结果那一刀被报成"剧本没写却跳了"，症状被归因成了剪辑问题。本函数补上这个盲区。

    ``skip``：段首「交接回放窗」的帧数（调用方传 ``replay_frames``）。它拼接时会被
    整窗裁掉、**不进成片**，所以这里从它之后开始量 —— 本函数要回答的是"用户打开
    seg_0N.mp4 看到的前几帧像不像参考图"，与 :func:`lighting_stability` 对回放窗的
    处理同一个口径。第一段 ``skip=0``，行为不变。

    和光照、网格、切点三条一样**不做成质量门**：段首那几帧已经是既成像素，删掉它
    就是删内容，替一帧上去就是伪造。真正能修的地方在注入侧（拆分开关、参考图裁切），
    所以文案直接指回导演节点那一档。

    返回 ``None`` 表示"没测"（帧数 <8、没有可用参考、段身被段首吃光），调用方按
    没测处理，**不要当成通过**。
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim != 4 or int(images.shape[0]) < 8 or images.shape[-1] < 3:
        return None
    if int(skip or 0) > 0:
        images = images[int(skip):]
        if int(images.shape[0]) < 8:
            return None
    height, width = int(images.shape[1]), int(images.shape[2])
    if height < 8 or width < 8:
        return None
    tw = REF_RESIDUE_SIZE                             # 宽度固定，高度跟画布比例
    th = max(8, int(round(tw * height / float(width))))
    size = (th, tw)
    rows = []
    for ref in list(refs or []):
        if not torch.is_tensor(ref) or ref.ndim != 4 or int(ref.shape[0]) < 1:
            continue
        if int(ref.shape[1]) < 8 or int(ref.shape[2]) < 8:
            continue
        rows.append(_ref_residue_vectors(ref[:1], size)[0])
    if not rows:
        return None
    mat = torch.stack(rows)
    best, which = [], []
    frames = int(images.shape[0])
    for start in range(0, frames, 16):
        corr = _ref_residue_vectors(images[start:start + 16], size) @ mat.T
        high, idx = corr.max(dim=1)
        best.extend(float(v) for v in high)
        which.extend(int(v) for v in idx)
    head = best[:max(1, head_frames)]
    body = best[len(head):]
    if not body:
        return None
    head_max = max(head)
    head_at = head.index(head_max)
    body_p90 = _percentile(body, REF_RESIDUE_BODY_QUANTILE)
    residue = 0
    for value in head:
        if value < REF_RESIDUE_CORR:
            break
        residue += 1
    return {
        "frames": frames, "fps": float(fps), "refs": len(rows),
        "skip": int(skip or 0),
        "head_measured": len(head), "head": head,
        "head_max": head_max, "head_frame": head_at,
        # ``<Picture N>`` 是**接线顺序** 1 起的编号（见 _reference_conditioning 文档），
        # 这里就是 refs 列表的下标 +1，与提示词里的标签同一口径。
        "head_ref": which[head_at] + 1,
        "residue_frames": residue, "residue_seconds": residue / float(fps),
        "body_n": len(body), "body_p50": _percentile(body, 50),
        "body_p90": body_p90, "body_max": max(body),
        "gap": head_max - body_p90,
        "alarm": (head_max >= REF_RESIDUE_CORR
                  and (head_max - body_p90) >= REF_RESIDUE_GAP),
    }


def ref_residue_note(res):
    """把 :func:`ref_residue` 翻成一句日志正文（前缀由调用方加）。``None`` = 没测。"""
    if not res:
        return None
    window = ("（已跳过段首回放窗 %d 帧，量的就是成片里的头几帧）" % res["skip"]
              if res.get("skip") else "")
    if res["alarm"]:
        return ("段首第 0--%d 帧（%.3fs）**就是 <Picture %d> 这块参考图本身**%s："
                "与它的灰度相关 %.2f，段身 %d 帧只有 p50 %.2f / p90 %.2f（最大 %.2f），"
                "差 %.2f —— 这不是色调接近，是参考板被当成内容渲了出来。第 %d 帧一次"
                "硬切才进正片，之后画面与参考基本无关。成因在注入侧不在剪辑侧："
                "接进来的是多格拼贴而「多视图拆分」关着（导演节点的拼贴告警），"
                "或参考图本身就是不该整张喂的版面。开 replace/append，或把参考图"
                "手工裁成单张再接。"
                % (res["residue_frames"] - 1, res["residue_seconds"], res["head_ref"],
                   window, res["head_max"], res["body_n"], res["body_p50"],
                   res["body_p90"], res["body_max"], res["gap"],
                   res["residue_frames"]))
    return ("段首 %d 帧对 %d 张参考的灰度相关最高 %.2f（最佳 <Picture %d>），段身 %d 帧 "
            "p50 %.2f / p90 %.2f —— 没有参考板被当内容渲出来的迹象。%s"
            % (res["head_measured"], res["refs"], res["head_max"], res["head_ref"],
               res["body_n"], res["body_p50"], res["body_p90"], window))


def cut_plan_match(prompt, metrics, fps=None):
    """剧本写明的硬切 vs 成片真实的帧间跳变 —— **只测量、只归档，不动一个像素**。

    动机（2026-12-05，本轮三段成片逐帧取证）：剧本的 14 个带时间标号并成 12 个期望切点，
    其中只有 **7 个按时间落地**，2 个迟到 0.55--0.79 s，3 个**根本没切**（如 seg_01
    ``S6@5.600s``，那一刀位置实测帧间差只有 16.6 灰阶），另外还多出剧本没写的跳
    （seg_01 第 180 帧 64.6 灰阶）。这类问题既不是花屏也不是频闪，此前的日志一个字都不提：:func:`lighting_stability`
    只给聚合量，``video_io.resolve_join_points`` 只裁段首回放窗，
    ``tools/check_joins.py`` 只判焊点那一步。于是"镜头对不上剧本"只能人肉逐帧看，
    而节点报的是**渲成功了**。

    做法：段身帧间 MAD 的 p90 当基线（倍数见 ``CUT_MAD_BODY_MULT`` 的实测校准），
    过门槛的局部极大帧当"实测切点"，再和剧本标号做**保序最优指派**（DP）。保序是因为
    切点不会在时间上倒着走；用全局最优而不是"逐个就近抓"是因为后者会把迟到的跳错配给
    前面的镜头，连带把后面本该对上的镜头挤成"没切" —— 实测 seg_01 就近抓会把第 180 帧
    判给 ``S6@5.600``，于是 S7、S8 双双误报，而真相是 S8 对上了、180 是剧本外的跳。

    段首回放窗内的期望切点单独归到 ``in_window``：拼接时那些帧整窗裁掉，成片里本来
    就没有这一刀，不能算模型的错，但值得说一句（剧本把第一刀写在 1.6 s，正好和交接窗
    同宽，等于白写）。段**末**之外的标号同理归到 ``out_of_range``（2026-12-12 加，
    实测剧本把收束刀写成 ``S5@14.375s`` 而本段正好 14.375 s）：以前它进 ``missed``，
    日志把作者的段界记账错读成模型的漏刀，指的方向（改写法、加步数）修不了它。

    ★ "剧本没写却跳了"（``unscripted``）走**两条**判据，任一成立即点名：幅度够
    ``CUT_MAD_UNSCRIPTED_MULT`` 倍（2026-12-05 的原口径），或者这一帧的块结构相关塌到
    ``CUT_UNSCRIPTED_CORR_MAX`` 以下（2026-12-11 补）。补它是因为第一条判据有个自己看不见
    的死角：基线是**本段** p90，一段本来就忙、刚连切几刀的镜头会把线抬到自己头上——实测
    第 189/208 帧 53.7 / 52.8 灰阶、结构相关 0.24 / 0.03，门槛 67 灰阶，于是日志安静、
    用户看见的正是这两下。相关这一路不看幅度，忙不起来。调用方没给 ``frame_corr``
    （老存档、自定义指标字典）时自动退回只看幅度，判据与 2026-12-05 一致。

    返回 ``None`` 表示无从核对：剧本没有带时间戳的 ``[Shot N]``、指标里没有
    ``frame_mad``（老调用方 / 自定义指标字典），或帧数太少。
    """
    mad = list((metrics or {}).get("frame_mad") or [])
    corrs = list((metrics or {}).get("frame_corr") or [])
    frames = len(mad)
    if frames < 12:
        return None
    rate = float(fps or (metrics or {}).get("fps") or FPS)
    head = int((metrics or {}).get("replay_frames") or 0)
    wants = _shot_boundaries(prompt)
    if not wants:
        return None
    body = mad[head:] if head + 12 < frames else mad
    base = max(_percentile(body, 90), CUT_MAD_BASE_FLOOR)
    thresh = base * CUT_MAD_BODY_MULT
    hard = base * CUT_MAD_UNSCRIPTED_MULT
    tol_frames = int(round(CUT_PLAN_TOLERANCE_S * rate))
    runs = []
    for index in range(max(head, 1), frames - 1):
        value = float(mad[index])
        if value < thresh:
            continue
        if value < float(mad[index - 1]) or value < float(mad[index + 1]):
            continue                       # 要当"这一刀"就得是局部极大，不是爬坡中段
        if runs and index - runs[-1][-1] <= tol_frames:
            # 同一切点的上下两帧都过门槛（实测 seg_01 第 197/205 帧 58.8/63.0），
            # 合并间距必须和"期望切点合并"用同一个 ``CUT_PLAN_TOLERANCE_S`` ——
            # 否则一刀会被数成两刀，多出来的那根尖还会被点名成"剧本没写却跳了"。
            runs[-1].append(index)
        else:
            runs.append([index])
    peaks = [max(run, key=lambda i: float(mad[i])) for run in runs]
    edge = head - tol_frames               # 回放窗里被裁掉的帧不该算模型的账
    tail_edge = frames - 1e-6              # 本段只到第 frames-1 帧，再往后的标号渲不出来
    in_window = [{"shots": nums, "at": lo}
                 for lo, nums, times in wants if max(times) * rate < edge]
    # ★ 段**末**之外的标号（2026-12-12 v7 段 4：剧本写 S5@14.375s，本段正好 14.375s /
    #   345 帧，末帧 14.333s）：模型没有第 345 帧可切，拼接也不会把它带进下一段。
    #   和 in_window 同类 —— 是剧本的段界账。以前它直接落进 ``missed``，于是日志写成
    #   "剧本 4 刀没切 3"、指向"改剧本写法与采样强度"，用户照做去重渲，一万次也切不出来。
    out_of_range = [{"shots": nums, "at": lo}
                    for lo, nums, times in wants
                    if max(times) * rate >= edge and min(times) * rate >= tail_edge]
    targets = [(lo, nums, times) for lo, nums, times in wants
               if max(times) * rate >= edge and min(times) * rate < tail_edge]
    collisions = [{"at": lo, "shots": nums} for lo, nums, _ in wants
                  if len(nums) > 1]

    def nearest_frame(frame, times):
        """峰值帧到**组内最近标号**的带符号偏差（秒）。合并组里的 10.600/11.000
        对模型来说是同一刀，量迟到多少要贴最近的那个，不然会把"切晚 0.79s"
        误判成"没切 + 剧本外乱跳"。"""
        moment = frame / rate
        target = min(times, key=lambda t: abs(moment - t))
        return target, moment - target

    n_w, n_p = len(targets), len(peaks)
    penalty = CUT_PLAN_LATE_S + 1.0        # "这一刀没实现"比"切晚了"更贵，指派才会先救后者
    inf = float("inf")
    best = [[inf] * (n_p + 1) for _ in range(n_w + 1)]
    came = [[None] * (n_p + 1) for _ in range(n_w + 1)]
    best[0][0] = 0.0
    for step in range(n_w + 1):
        for used in range(n_p + 1):
            cur = best[step][used]
            if cur == inf or step == n_w:
                continue
            if cur + penalty < best[step + 1][used]:
                best[step + 1][used] = cur + penalty
                came[step + 1][used] = ("drop", (used, None))
            for j in range(used, n_p):
                _, offset = nearest_frame(peaks[j], targets[step][2])
                if offset > CUT_PLAN_LATE_S:
                    break                  # 峰值递增，后面的只会更晚
                if offset < -CUT_PLAN_LATE_S:
                    continue
                if cur + abs(offset) < best[step + 1][j + 1]:
                    best[step + 1][j + 1] = cur + abs(offset)
                    came[step + 1][j + 1] = ("take", (used, j))
    used = min(range(n_p + 1), key=lambda u: best[n_w][u])
    pairs = {}
    step = n_w
    while step:
        move = came[step][used]
        if move is None:
            break
        kind, (prev_used, j) = move
        if kind == "take":
            pairs[step - 1] = peaks[j]
        step, used = step - 1, prev_used
    realized, late_hits, missed, taken = [], [], [], set()
    for index, (lo, nums, times) in enumerate(targets):
        entry = {"shots": nums, "at": lo}
        if index in pairs:
            frame = pairs[index]
            taken.add(frame)
            target, offset = nearest_frame(frame, times)
            entry.update({"frame": frame, "target": target, "offset": offset,
                          "grid_slip": abs(offset) * rate > CUT_PLAN_GRID_FRAMES,
                          "mad": float(mad[frame])})
            (realized if abs(offset) <= CUT_PLAN_TOLERANCE_S
             else late_hits).append(entry)
        else:
            span = [i for i in range(int(math.floor(min(times) * rate)) - 2,
                                      int(math.ceil(max(times) * rate)) + 3)
                    if 0 <= i < frames]
            entry["local_mad"] = max(float(mad[i]) for i in span)
            missed.append(entry)
    unscripted = []
    for frame in peaks:
        if frame in taken:
            continue
        value = float(mad[frame])
        corr = corrs[frame] if 0 <= frame < len(corrs) else None
        # 两条路，任一成立即点名：幅度够硬（老口径，一个数没动），或者画面结构换了
        # （新口径，专门接住"忙镜头把自己的 p90 抬起来"那一类漏报）。
        if value >= hard or (corr is not None and corr <= CUT_UNSCRIPTED_CORR_MAX):
            unscripted.append({"frame": frame, "at": frame / rate, "mad": value,
                               "corr": corr})
    return {
        "fps": rate, "frames": frames, "replay_frames": head,
        "expected": len(targets) + len(in_window) + len(out_of_range), "base": base,
        "threshold": thresh, "unscripted_threshold": hard, "peaks": len(peaks),
        "realized": realized, "late": late_hits, "missed": missed,
        "unscripted": unscripted, "collisions": collisions,
        "in_window": in_window, "out_of_range": out_of_range,
    }


def cut_plan_clean(match):
    """切点是不是全对上了（调用方用它决定日志要不要带 ⚠）。"""
    if not match:
        return True
    return not any(match.get(key) for key in
                   ("missed", "late", "unscripted", "collisions", "in_window",
                    "out_of_range"))


def cut_plan_note(match, residue=None):
    """把 :func:`cut_plan_match` 翻成一行日志；对得上就一句短话，对不上才点名。

    和光照质检同样的克制：**不拒片、不修画面**。切点是剧本与画面的对应关系，像素侧
    没有任何可恢复的"原画面"能让它对上 —— 用邻帧替换或补一帧黑场来"实现这一刀"就是
    伪造画面。所以这里只把数字摆出来，指向真正能改的地方（剧本写法与采样）。

    ``residue``（第 32 轮加，可选）：:func:`ref_residue` 的结果，**只在它报警时**改变
    这里的说法。动机是 2026-12-12 那轮：段首两块参考板被当内容渲出来，切出去的那一刀
    （第 2 帧 MAD 141）在这里被报成"剧本没写却跳了" —— 症状是真的，归因是错的，用户
    照着"剪辑"去改剧本就白改。落在残留边界上（``frame <= residue_frames``）的那些跳
    现在单独成句、点名是残留，不再混进"乱切"。门槛与标定见 :func:`ref_residue`。
    """
    if not match or not match.get("expected"):
        return None
    missed = match.get("missed") or []
    late_hits = match.get("late") or []
    unscripted = match.get("unscripted") or []
    collisions = match.get("collisions") or []
    in_window = match.get("in_window") or []
    out_range = match.get("out_of_range") or []
    realized = match.get("realized") or []
    # ★ 先摘掉"其实是参考残留"的那几刀，再决定说什么。只摘报警的残留、且只摘落在
    #   残留区间上的 —— 段身里真正的乱切一条都不会被这条吞掉。
    residue_jumps = []
    if residue and residue.get("alarm") and unscripted:
        edge = int(residue.get("residue_frames") or 0)
        keep = [e for e in unscripted if int(e.get("frame", -1)) > edge]
        residue_jumps = [e for e in unscripted if int(e.get("frame", -1)) <= edge]
        unscripted = keep

    def name(entry):
        return "%s@%.3fs" % ("/".join("S%d" % num for num in entry["shots"]),
                             entry["at"])

    total = match["expected"]
    if cut_plan_clean(match):
        spread = max([abs(e["offset"]) for e in realized] or [0.0])
        slip = [e for e in realized if e.get("grid_slip")]
        if slip:
            return ("剧本 %d 个切点全部落地（偏差 ≤%.3fs，实测 %d 处大跳与剧本一一对应）"
                    "—— 但其中 %d 刀偏出 token 网格 ±%d 帧：%s。一格只有 4 帧宽，"
                    "这多出来的是没照标号切，不是量化误差。"
                    % (total, spread, match.get("peaks", len(realized)), len(slip),
                       CUT_PLAN_GRID_FRAMES,
                       "、".join("%s→第 %d 帧 %+.2fs"
                                 % (name(e), e["frame"], e["offset"]) for e in slip)))
        return ("剧本 %d 个切点全部落地（偏差 ≤%.3fs，实测 %d 处大跳与剧本一一对应）。"
                % (total, spread, match.get("peaks", len(realized))))
    parts = ["剧本 %d 刀：按点落地 %d、迟到/早 %d、没切 %d%s"
             % (total, len(realized), len(late_hits), len(missed),
                ("、写在段外 %d" % len(out_range)) if out_range else "")]
    slipped = [e for e in realized if e.get("grid_slip")]
    if slipped:
        parts.append("落地点里 %d 刀偏出 token 网格 ±%d 帧：%s"
                     % (len(slipped),
                        CUT_PLAN_GRID_FRAMES,
                        "、".join("%s→第 %d 帧 %+.2fs"
                                  % (name(e), e["frame"], e["offset"]) for e in slipped)))
    if missed:
        worst = max(entry["local_mad"] for entry in missed)
        parts.append("没切的 %s（这些位置±2 帧内最大帧间差只有 %.1f 灰阶，门槛 %.1f）"
                     % ("、".join(name(e) for e in missed), worst,
                        match.get("threshold", 0.0)))
    if late_hits:
        parts.append("切偏了 %s" % "、".join(
            "%s→第 %d 帧（%s偏 %+.2fs，MAD %.1f）"
            % (name(e), e["frame"],
               ("贴 %.3fs 标号" % e["target"])
               if abs(e.get("target", e["at"]) - e["at"]) > 1e-6 else "",
               e["offset"], e["mad"]) for e in late_hits))
    if unscripted:
        hard_line = match.get("unscripted_threshold") or 0.0
        parts.append("剧本没写却跳了 %s%s" % (
            "、".join("第 %d 帧(%.2fs) MAD %.1f%s" % (
                e["frame"], e["at"], e["mad"],
                ("、结构相关 %.2f" % e["corr"]) if e.get("corr") is not None else "")
                for e in unscripted),
            # 只走结构那条路被点名的，得说清凭什么——否则读者拿幅度门槛一比就觉得是误报。
            ("（其中第 %s 帧幅度没过 %.1f 的倍数门槛，是 8×8 块结构塌了才点的名——"
             "忙镜头会把自己的 p90 抬成门槛，这一路不看幅度）"
             % ("、".join(str(e["frame"]) for e in unscripted
                          if e["mad"] < hard_line), hard_line))
            if any(e["mad"] < hard_line for e in unscripted) else ""))
    if residue_jumps:
        parts.append("剧本没写却跳的 %s 是**首帧参考残留**切出去的，不是乱切 —— "
                     "别去改剧本，改注入（详见上一条首帧残留核对）" % ("、".join(
                         "第 %d 帧(%.2fs) MAD %.1f" % (e["frame"], e["at"], e["mad"])
                         for e in residue_jumps)))
    if collisions:
        parts.append("剧本自身撞车 %s —— 同一时刻写了两个镜头，模型在那一秒只可能落一刀"
                     % "、".join("%s@%.3fs" % (
                         "/".join("S%d" % num for num in e["shots"]), e["at"])
                         for e in collisions))
    if in_window:
        parts.append("%s 落在段首回放窗（前 %d 帧拼接时整窗裁掉），成片里没有这一刀"
                     % ("、".join(name(e) for e in in_window),
                        match.get("replay_frames", 0)))
    if out_range:
        parts.append("%s 标号在本段末帧之后（本段 %d 帧，末帧 %.3fs）—— 模型没有那一帧可切，"
                     "拼接也不会把它带进下一段，这是剧本的段界账，不是漏刀"
                     % ("、".join(name(e) for e in out_range), match.get("frames", 0),
                        max(0.0, (int(match.get("frames") or 1) - 1)
                            / float(match.get("fps") or FPS))))
    return ("%s。这一类问题像素侧修不了（拿邻帧替、插黑场都是伪造画面）："
            "该切没切要去改剧本那一句的写法与采样强度 —— 把 \"hard cut\" 写在那句开头、"
            "别把两个镜头塞在同一时刻、按建议加步数；"
            "拼接只裁段首回放窗，以上都会**原样进成片**。%s" % (
                "；".join(parts),
                "" if not out_range else
                ("写在段外的 %d 刀不适用上面这条：它不在本段的时间轴上，"
                 "加步数、换种子、改写法都渲不出来，要它成真得把镜号挪到下一段那句开头。"
                 % len(out_range))))


def cut_plan_preflight(prompt, replay_seconds, fps=None, segment_seconds=None):
    """**渲之前**用同一份剧本解析，点名结构上落不了地的刀 —— 只读，不改一个参数。

    动机（2026-12-11 接缝对账）：:func:`cut_plan_match` 要等一段渲完（本机 8 秒素材
    约 20 分钟）才知道"这一刀写在会被裁掉的回放窗里"或"两刀撞在同一秒"，而这两件事
    **纯靠剧本时间戳和窗长做算术就能发现**，不需要一个像素。归到 Director 的报告里，
    省掉一次整段重渲。

    口径与 :func:`cut_plan_match` 严格一致，免得出现两份真相：同样走
    :func:`_shot_boundaries`（同刻 ≤ ``CUT_PLAN_TOLERANCE_S`` 并组、丢掉 Shot 1 的
    ``00:00.000``），窗内判据也用 ``edge = 窗帧数 - 容差帧数``，即贴着窗尾那几帧
    不当成"被裁掉"。

    返回 ``[{"kind", "at", "shots", "frames"}, ...]``，kind 三种：

    * ``"window"``    标号落在段首回放窗里 → 拼接整窗裁掉，成片里没有这一刀。
    * ``"collision"`` 同一时刻（≤ 容差）写了两个镜号 → 模型在那一秒只可能落一刀。
    * ``"beyond"``    标号 ≥ 段长（本段没有第 ``frames`` 帧）→ 这一刀在本段里
      **不存在可落的帧**，它其实是下一段的段首。给 ``segment_seconds`` 才查。
      判据取"整帧"而不含落在末帧上的刀 —— 末帧那一刀虽然只剩一帧新镜头，但它渲得出来，
      本函数只报渲不出来的。

      ★ 这条是 2026-12-12 段 4 实测逼出来的：剧本写 ``S5@14.375s``，本段正好
        14.375 s / 345 帧，最后一帧是 14.333 s —— 那刀永远不可能"没切"，因为它
        从来就没在这段里。质检把它算进漏刀率，报告就说成"剧本 4 刀没切 3"，
        把作者的记账错误读成了模型的执行失败。

★ 这里**刻意不报**"刚出窗的刀会往后拖"：同种子三轮实测第一刀拖 +0.21--0.38 s，
      但同一段里远离窗口的刀（``S4@5.200s``）拖 +0.47 s，量级一样 —— 迟到是这份剧本
      的共性，不是窗口的账。没有对照证据的因果不写进警告。
    """
    rate = float(fps or FPS)
    wants = _shot_boundaries(prompt)
    if not wants or rate <= 0:
        return []
    head = int(round(max(0.0, float(replay_seconds or 0.0)) * rate))
    edge = head - int(round(CUT_PLAN_TOLERANCE_S * rate))
    seg_frames = (int(round(max(0.0, float(segment_seconds)) * rate))
                  if segment_seconds else 0)
    out = []
    for lo, nums, times in wants:
        if len(nums) > 1:
            out.append({"kind": "collision", "at": lo, "shots": list(nums)})
        if seg_frames and lo * rate >= seg_frames - 1e-6:
            out.append({"kind": "beyond", "at": lo, "shots": list(nums),
                        "frames": seg_frames, "end_at": (seg_frames - 1) / rate})
        elif max(times) * rate < edge:
            out.append({"kind": "window", "at": lo, "shots": list(nums),
                        "frames": head})
    return out


def cut_preflight_note(items):
    """预检结果 → 一行文案；没可报的返回 ``None``（与 :func:`cut_plan_note` 同口径）。"""
    if not items:
        return None

    def name(entry):
        return "%s@%.3fs" % ("/".join("S%d" % n for n in entry["shots"]), entry["at"])

    window = [e for e in items if e["kind"] == "window"]
    collide = [e for e in items if e["kind"] == "collision"]
    beyond = [e for e in items if e["kind"] == "beyond"]
    parts = []
    if window:
        parts.append("%s 写在段首回放窗（前 %d 帧拼接时整窗裁掉）—— 成片里没有这一刀，等于白写"
                     % ("、".join(name(e) for e in window), window[0]["frames"]))
    if collide:
        parts.append("%s 撞在同一时刻 —— 相差不到 %.1fs，模型在那一秒只可能落一刀"
                     % ("、".join(name(e) for e in collide), CUT_PLAN_TOLERANCE_S))
    if beyond:
        parts.append("%s 标号在本段最后一帧之后（本段只有 %d 帧，末帧 %.3fs）—— "
                     "这一刀在本段里根本没有可落的帧，它写的是下一段的段首；"
                     "别指望重渲能把它渲出来，要它成真得把镜号挪到下一段那句开头"
                     % ("、".join(name(e) for e in beyond), beyond[0]["frames"],
                        beyond[0]["end_at"]))
    if not parts:
        return None
    return ("%s。这是剧本时间戳与窗长、段长的算术关系，改剧本那几句的标号就能修，"
            "不必重渲也别指望采样步数。" % "；".join(parts))


def dark_grid_blocking(images, grid=GRID_STEP, dark=GRID_DARK_LEVEL,
                       floor=GRID_DARK_FLOOR, series=False):
    """暗部 16px 网格台阶比值 —— **只测量，不动一个像素**。

    2026-12-04 用户反馈「花屏有小方块」。逐帧取证后确认它既不是彩色块花屏
    （块噪声门零命中、isolated 覆盖率 ≤0.009），也不是三路 tile 解码的接缝
    （台阶位置不在 192/256/384/512/576/640/768 这些接缝上），而是**暗部**相邻
    像素差在 16 的倍数位置上系统性偏高：那批素材实测横向 1.19--1.26、纵向 1.34--1.51，
    逐帧最大 2.20（seg_01 294 帧 / seg_02 192 帧 / seg_03 345 帧）。这个比值就是
    "小方块"的量化口径 —— 1.00 表示没有网格。

    ★ 2026-12-05 换素材重量（PROJECT_NAME_FIX3 五段，`tools/grid_real.py` 走的就是本函数）：
      横向 1.29--1.33、纵向 1.52--1.61、逐帧最大 2.80。**比值随素材浮动**，所以别把任何
      一轮的区间当门槛读，能比的只有"同一批像素前后差多少"与"1.00 这个地板"。
      ★★ 更要分清**量的是哪一份像素**：渲染路径里本函数吃的是**进编码器之前**的张量，
      而任何从 mp4 量的脚本（含 `tools/` 探针与 docs 第 18 节那行日志的对照）多吃了
      H.264 那一代。seg_01 同一段的三级实测：张量 1.29/1.53（当时的日志）→ 编一代后的
      文件 1.33/1.59 → 成片里同一批帧（编两代）1.29/1.52。方向**不是单调的**：这个指标
      对环路 deblocking 敏感（压得更狠反而更低，见 `tools/blockiness.py` 的 crf 阶梯
      1.2524 → 1.2666 → 1.2351 → 1.1193），所以它只够回答"网格在不在、量级多少"，
      不够回答"编码加了多少方块" —— 后者要靠 §21.4 那套逐相位分组（8 的奇数倍线不涨）。

    归因（本轮全部可复现，见 docs/selfcheck-2026-12-03-v26.md 第 10 节）：
    * 干净合成源直接 crf10 编码就会长出 1.47 —— 编码器**有能力**造这种网格；
    * 但真实段**再编一代**只把比值抬 +0.03（1.257 → 1.290），降到 crf6 或开
      ``aq-mode=3:aq-strength=1.3`` 都没有可测的改善（1.275 / 1.279），码率却要
      涨 11%--51%；``deblock=1,1`` 在这个指标上完全无效（crf10 下环路滤波本来
      就几乎不动作）；
    * 参考图按**原生分辨率**量是 0.96--1.00，没有网格（缩放后量出的 1.14 是重采样
      周期，别当成网格）。
    * ★ 周期拆开看（2026-12-05 ``tools/grid_period.py``，同一段逐帧量 size=4/5/7/8/16/32）：
      成片 5px **1.003** / 7px **1.005**，但 8px 1.25--1.51、16px 1.30--1.78、32px 同量级
      —— 台阶**只锁在 2 的幂上**。内容纹理或指标偏差不会挑周期，所以这不是"画面里
      刚好有 16px 纹理"，是真的网格；且 16 > 8 > 4 的递减说明**基频是 16px**（8/4 是
      被稀释的采样集），与 2026-12-02「同一份干净 latent 拼到 96 token 再解就长出
      16×16 块」对上。未压缩参考图同尺量是 0.99--1.11（全周期平），指标本身无偏。
    → 网格在**进编码器之前**就在像素里（VAE 解码侧），与 2026-12-02 那条独立结论
      「编码器往返块级差 max 2.92（编码无辜）」一致。所以本函数只报数：**不改编码
      参数** —— 改了没有可测收益，还要白烧码率并让全部段缓存失效。

    ★★ 2026-12-07（第 23 轮）**这个比值到底在量什么** —— 之前只当它是一个"有没有网格"的
      标量，结果三种像素域打法全部把它**推高**（数据见 :data:`GRID_DEBLOCK`）。逐相位拆开
      量（``tools/grid_shape_probe.py``，96 帧，暗部，v2/seg_01）才知道它是三种成分的叠加：
      1. **块电平差**：``|mean(块i) − mean(块i−1)|`` 横 **4.47** / 纵 4.21 灰阶，而同位置的
         块内相邻列差只有 1.15 / 1.18 灰阶 —— 块与块的电平差是块内起伏的近 4 倍，**这是主体**；
      2. **平稳杯形**：109,000 个暗块"去掉自身均值后的平均残差"留下清清楚楚的 16×16 形状
         （列均值两端 +1.41/+1.29、中心 −0.98，幅度 2.06--3.69 灰阶），即每块**两边亮中间暗**。
         它是相位锁定、跨帧不变的（所以不是闪烁来源，也是可以整段减掉的那部分）；
      3. **边界像素台阶**：本函数的分子量的就是这个 —— 横 1.60 / 纵 1.56 灰阶，只有块间
         电平差的三分之一。**解码器已经把块间差摊成块内斜坡了**，边界上剩的是被杯形部分
         抵消之后的残值。
      → 结论：**别在像素域修它**。抹平块电平（3×3 中值）或把边界像素钉回本侧块电平，都是
        拆掉那层自我抵消，把 4.5 灰阶的块间差重新暴露成边界台阶，本比值立刻从 1.32 涨到
        1.80--2.37。真要降它只有两条路：换 VAE/UNet 精度（本函数原来的用途），或者去动
        解码器的上采样核。而用户报的**闪烁**对应的是成分 1 的**跨帧变化**，不是成分 3。

    返回 ``None`` 表示有效帧太少（暗部样本不足），调用方按「没测」处理，不要当成
    「通过」。与 :func:`lighting_stability` 一样不引 numpy，离线 AST 抽取可直接跑。

    ★ 2026-12-07 加 ``series=True``：额外带回 ``x_series`` / ``y_series`` =
    ``[(全局帧号, 比值), ...]``。中位数把"整段都有网格"和"网格在帧间跳"压成同一个数，
    而用户报的是"小方块在闪"，所以逐帧序列是必须的（口径见 :func:`grid_ratio_jitter`）。
    默认关掉，所有老调用点与日志不变。

    ★★ 2026-12-07 同一轮**追加两条修正**，都是被实测逼出来的：

    1. **暗部加下限** :data:`GRID_DARK_FLOOR`。淡入淡出的黑场以前整幅算"暗部"，那里
       相邻像素差就是 1/255 的整数倍，比值由量化噪声决定。新片 r 最大的 6 帧里 5 帧的
       最暗窗在画边 x=0，r=2.29 那帧（f000）整幅是淡入黑场。加下限后越过 1.45 的帧
       75 → 50（新片）而基线 7 → 7 不动（``tools/grid_floor.py``；lo=0 时逐帧复现出厂值，
       最大偏差 0.014，所以差的那部分是判据自己造的）。
    2. **同时报绝对阶梯** ``x_ladder_gray`` / ``y_ladder_gray``。以前只有比值，于是
       "新片 1.317 vs 基线 1.179"读起来像网格重了 12%；绝对阶梯实测 **6.25 vs 6.91
       灰阶 —— 方块没变重**（``tools/grid_shape_probe.py``，同 96 帧同口径）。比值涨是
       两个素材侧原因：新片更暗（暗部占比 0.673 vs 0.565 → 更多像素落在判据窗口里，
       也更看得见）且块内更平（块内步长 1.41 vs 1.91 灰阶 → 分母掉了）。
       → **比值只能用于同一批像素的前后对照；跨素材比较必须读灰阶。** 这条是本函数
       最容易误用的地方，因为它的用途恰恰是"换 VAE/UNet 精度有没有变好"。

    用户看到的"小方块闪烁"确认是真的：暗部平坦区逐帧放大（``tools/contact_sheet.py
    --crop``，v2 f196--199，y288 x32 128×176）能看见一片**棋盘**，块与块电平互相差
    约 6 灰阶、图案逐帧重排。它不是坏 latent token（彩色块跳变全片只有 2 块·帧），不是
    编码来的，也不是本轮某次改动引入的 —— 基线段同一把尺子量出来是 6.91 灰阶。
    """
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim != 4 or int(images.shape[0]) < 1 or images.shape[-1] < 3:
        return None
    frames = int(images.shape[0])
    height, width = int(images.shape[1]), int(images.shape[2])
    if width < grid * 2 or height < grid * 2:
        return None
    col_on = (torch.arange(1, width) % grid) == 0
    # 纵向的判据要按**行**广播：(h-1, w) 的掩膜与 (h-1,) 直接相与会按最后一维对齐，
    # 只有 h-1 == w 时才不报错 —— 那就把纵向量错到横向上去了。
    row_on = ((torch.arange(1, height) % grid) == 0).view(-1, 1)

    ratios_x, ratios_y = [], []
    ladder_x, ladder_y = [], []
    seq_x, seq_y = [], []
    for start in range(0, frames, 16):
        source = images[start:start + 16, :, :, :3].detach()
        batch = source.float()
        # 与 lighting_stability / decoder_color_noise 同一套归一化。
        if not source.is_floating_point() or float(batch.max()) > 1.5:
            batch = batch / 255.0
        batch = batch.clamp(0.0, 1.0)
        y = 0.299 * batch[..., 0] + 0.587 * batch[..., 1] + 0.114 * batch[..., 2]
        dark_mask = (y < dark) & (y >= floor)
        dx = (y[:, :, 1:] - y[:, :, :-1]).abs()
        mx = dark_mask[:, :, 1:] & dark_mask[:, :, :-1]
        dy = (y[:, 1:, :] - y[:, :-1, :]).abs()
        my = dark_mask[:, 1:, :] & dark_mask[:, :-1, :]
        # ★ 块电平阶梯（灰阶）：分块均值相邻差，是**绝对量**。比值 = 跨界步长 / 块内步长，
        # 分母是"画面有多毛"，素材一变它就动。本轮实测：新片比值 1.317、基线 1.179（看着
        # 像退步 12%），但绝对阶梯 6.25 vs 6.91 灰阶 —— 方块**没变重**，是新素材更暗
        # （暗部占比 0.673 vs 0.565）也更平（块内步长 1.41 vs 1.91 灰阶），分母掉了把比值
        # 顶上去了。只报比值就会把"换了段更黑的素材"读成"网格变严重了"，而这两件事的修法
        # 完全不同。
        nh, nw = height // grid, width // grid
        blocks = y[:, : nh * grid, : nw * grid].reshape(
            int(y.shape[0]), nh, grid, nw, grid).mean((2, 4))
        bok = (blocks < dark) & (blocks >= floor)
        for i in range(int(y.shape[0])):
            for diff, mask, on, sink, seq in ((dx[i], mx[i], col_on, ratios_x, seq_x),
                                              (dy[i], my[i], row_on, ratios_y, seq_y)):
                edge = diff[mask & on]
                inner = diff[mask & ~on]
                if edge.numel() < GRID_MIN_PAIRS or inner.numel() < GRID_MIN_PAIRS:
                    continue
                value = float(edge.mean()) / max(float(inner.mean()), 1e-9)
                sink.append(value)
                seq.append((start + i, value))
            for step, ok, sink in ((blocks[i, :, 1:] - blocks[i, :, :-1],
                                    bok[i, :, 1:] & bok[i, :, :-1], ladder_x),
                                   (blocks[i, 1:] - blocks[i, :-1],
                                    bok[i, 1:] & bok[i, :-1], ladder_y)):
                if int(ok.sum()) >= GRID_MIN_PAIRS:
                    sink.append(float(step[ok].abs().mean()) * 255.0)
        del source, batch, y, dark_mask, dx, mx, dy, my, blocks, bok

    if not ratios_x and not ratios_y:
        return None
    values = ratios_x + ratios_y
    out = {
        "x_median": _percentile(ratios_x, 50) if ratios_x else 0.0,
        "y_median": _percentile(ratios_y, 50) if ratios_y else 0.0,
        "max": max(values),
        "frames": max(len(ratios_x), len(ratios_y)),
        "x_ladder_gray": _percentile(ladder_x, 50) if ladder_x else 0.0,
        "y_ladder_gray": _percentile(ladder_y, 50) if ladder_y else 0.0,
    }
    if series:
        out["x_series"] = seq_x
        out["y_series"] = seq_y
    return out


def dark_grid_note(metrics):
    """把 :func:`dark_grid_blocking` 的数值翻成一句日志；没测到就 ``None``。

    刻意**每段都出一行**（不像光照质检那样只在越阈时告警）：这条链上真实段的比值
    本来就全都落在"无网格地板"之上（区间写在下面那句文案里，会随素材浮动），阈值
    怎么卡都会响；它的用处是**给对照实验一个可比的数** ——
    换了 VAE / UNet 精度之后，到底有没有变好，日志里能直接读出来。仍然只报数、不拦
    片、不改像素。

    ★ 2026-12-05：**"量的是哪一份像素"不能再写死**。同一个 `dark_grid_note` 有两个读者
      —— 渲染路径（本文件末尾那处调用）量的是**进编码器之前**的张量，离线探针
      （`tools/grid_real.py`）量的是**从 mp4 解出来**的帧，中间多了一代编码。原先文案写
      "本行量的是进编码器之前的张量"，探针把它印在解码帧的数字后面就是一句假话，而探针
      恰恰是这行数字最常用的读者。同时删掉本段原先写死的老区间 1.19--1.51（和文案的
      1.11--1.33 / 1.32--1.61 已经是两套数，见 docs 第 21.10 节第 8 条）。
    ★ 2026-12-07：**只报比值会让人误判，所以把绝对阶梯也印出来**。新片比值 1.317 vs
      基线 1.179 读起来像"网格重了 12%"，而绝对阶梯是 6.25 vs 6.91 灰阶 —— 方块没变重，
      涨的是分母（新片更暗、块内更平）。跨素材比较只能读灰阶。同一轮还给暗部加了
      :data:`GRID_DARK_FLOOR` 下限，黑场帧不再造数（理由见上面两个函数的文档）。
    """
    if not metrics:
        return None
    lx = float(metrics.get("x_ladder_gray") or 0.0)
    ly = float(metrics.get("y_ladder_gray") or 0.0)
    return ("暗部 16px 网格台阶 横向 %.2f / 纵向 %.2f（逐帧最大 %.2f，%d 帧有效）"
            "—— 1.00 = 无网格；绝对阶梯 横 %.2f / 纵 %.2f 灰阶（暗块电平相邻差，"
            "**跨素材只能比这个数**：比值会随素材变暗变平而虚高）。对照锚点：未压缩参考图原生分辨率 0.96--1.00、"
            "缩到画布后最高 1.11（那是重采样周期，不是网格）；真实段三轮实测"
            "横向 1.11--1.33 / 纵向 1.32--1.61，**没有一段落在无网格区间**。"
            "渲染路径这行量的是**进编码器之前**的张量，从编好的 mp4 离线量会多过一代"
            "编码 —— 实测那代只让同类比值动 ±0.07 且方向不定（crf6 / aq-mode=3 / deblock "
            "同样无可测改善），而参考图无网格，所以网格来自进编码器之前的像素"
            "（VAE 解码侧），换 VAE/UNet 精度才是对照方向"
            % (metrics["x_median"], metrics["y_median"], metrics["max"],
               metrics["frames"], lx, ly))


def grid_ratio_jitter(metrics, over=1.45):
    """从 :func:`dark_grid_blocking` 的逐帧序列里算**帧间抖动**（需要 ``series=True``）。

    为什么单独要这一个数：比值本身每段都在"无网格地板"之上（归因见
    :func:`dark_grid_blocking` 的文档），用户能看见的却是"方块在闪"——那是**同一批边界
    跨帧的幅度变化**，中位数把它和"整段都有网格"压成同一个数。本轮实测正是这样：
    两轮的比值中位只差 0.14，而 |Δr| 中位 0.031 → 0.050、越过 ``over`` 的帧占比
    2.4% → 25.5%（``tools/grid_flicker.py``）。所以"有没有网格"看中位，"闪不闪"看这里。

    ★ 2026-12-07 两处**必须一起读**的限定，否则这个数会把人带偏：
    1. 上面那组 2.4% → 25.5% 是**没有暗部下限**时量的。加上 :data:`GRID_DARK_FLOOR`
       之后新片是 25.5% → 17.0%，而基线 7 帧不变 —— 也就是说那 10 倍差距里
       约三分之一是淡入淡出的黑场在量化噪声上造的数（``tools/grid_floor.py``）。
    2. 这个函数只看**比值**序列，所以它继承了比值的素材相关性：新片更暗更平，
       r 整体抬高，|Δr| 也随之变大。跨素材判断"闪不闪有没有变严重"，
       配合 ``x_ladder_gray``（绝对阶梯）和 ``tools/block_blink.py``（块电平帧间跳）看。
    3. ★ **已知未修的假阳性**：淡入淡出的**整幅斜坡**会让 |Δr| 成片变大。本轮实测
       v2 里"最闪的非切点帧"是 f3--f16，而那段整帧均值 0.0427 → 0.1258 单调爬升 21 帧
       —— 那是片头淡入，每个暗块的电平都在往上走，不是方块在闪。探针侧已经处理
       （``tools/block_blink.py`` 扣掉本帧所有平坦暗块跳变的中位数，再要求邻块不跟着跳），
       节点侧要修就得先回答"淡入淡出期间到底要不要报网格闪烁"。**没回答之前这个数
       不许当告警用**，只能当对照实验的读数。

    跳帧（暗部样本不足、返回 None 的那些帧）按"相邻两个**有值**的帧"算，不做插值：
    宁可把一帧的差摊到一段间隔上，也不编造一个没量过的值。返回
    ``{"x": {...}, "y": {...}, "median": 更大的那个轴, "share_over": 同}``，没序列时 ``None``。
    """
    if not metrics:
        return None
    out = {}
    for key, name in (("x_series", "x"), ("y_series", "y")):
        seq = [float(v) for _, v in (metrics.get(key) or [])]
        if len(seq) < 3:
            continue
        steps = [abs(b - a) for a, b in zip(seq, seq[1:])]
        out[name] = {"median": _percentile(steps, 50),
                     "p90": _percentile(steps, 90),
                     "share_over": sum(1 for v in seq if v > over) / float(len(seq)),
                     "frames": len(seq)}
    if not out:
        return None
    axes = list(out.values())
    out["median"] = max(axes, key=lambda s: s["median"])["median"]
    out["share_over"] = max(s["share_over"] for s in axes)
    return out


def _grid_boundary_parts(t, dim, grid, plateau):
    """沿 ``dim`` 把 ``t`` 切成 ``grid`` 宽的条带，取出每条边界两侧的六样东西。

    返回 ``(边界像素_左, 边界像素_右, 平段电位_左, 平段电位_右, 平段起伏_左, 平段起伏_右)``，
    边界编号 ``i`` 指条带 ``i-1`` 与 ``i`` 之间那条缝（首尾条带没有两侧，丢掉，所以边界数
    = ``n-1``）。``t`` 是 ``[T,H,W]``（亮度）或 ``[T,H,W,C]``（彩色，通道轴在最后，原样保留）。

    "平段"= 边界像素往内数 ``plateau`` 个像素，**不含边界像素本身**：坏边界的证据是"块内
    平、跨界跳"，把边界像素算进电平就等于自己给自己抹平，测不出台阶。
    """
    n = int(t.shape[dim]) // grid
    cut = [slice(None)] * t.ndim
    cut[dim] = slice(0, n * grid)
    v = t[tuple(cut)].reshape(list(t.shape)[:dim] + [n, grid] + list(t.shape)[dim + 1:])

    def ax(sl):
        ii = [slice(None)] * v.ndim
        ii[dim + 1] = sl
        return v[tuple(ii)]

    return (ax(grid - 1).narrow(dim, 0, n - 1),
            ax(slice(0, 1)).squeeze(dim + 1).narrow(dim, 1, n - 1),
            ax(slice(grid - 1 - plateau, grid - 1)).mean(dim + 1).narrow(dim, 0, n - 1),
            ax(slice(1, 1 + plateau)).mean(dim + 1).narrow(dim, 1, n - 1),
            (lambda z: (z - z.mean(dim + 1, keepdim=True)).abs().mean(dim + 1))(
                ax(slice(grid - 1 - plateau, grid - 1))).narrow(dim, 0, n - 1),
            (lambda z: (z - z.mean(dim + 1, keepdim=True)).abs().mean(dim + 1))(
                ax(slice(1, 1 + plateau))).narrow(dim, 1, n - 1))


def _grid_lattice_weights(y, dim, grid, plateau, dark, chunk=16, min_step=0.0):
    """逐条边界算「这一跳是网格而不是内容」的证据比例，再做 3 帧时域平滑。

    ``step`` 是跨界那一步的大小，但内容边缘（轮廓、明暗交界）也满足"跳一下"，所以把
    两侧平段**电位差** ``content`` 和**块内起伏** ``spread`` 当作合法内容扣掉，剩下的
    ``relief`` 才是白给的台阶。证据比例 = ``relief / step``：台阶全是内容 → 0，台阶全是
    网格 → 1。最后乘暗部门闸（亮部看不到方块，也就不该被动）与 ``min_step`` 地板
    （见 :data:`GRID_DEBLOCK_MIN_STEP`：分子分母同时趋零时这条比值没有意义）。

    ★ 时域 3 帧平滑是**必需的**而不是装饰：判据逐帧独立时，同一批边界会在相邻帧
    之间反复进出"被压/没压"，那本身就变成一种 16px 闪烁 —— 而闪烁恰是要修的东西。
    """
    frames = int(y.shape[0])
    out = []
    for start in range(0, frames, chunk):
        l_px, r_px, m_l, m_r, s_l, s_r = _grid_boundary_parts(
            y[start:start + chunk], dim, grid, plateau)
        step = (r_px - l_px).abs()
        relief = (step - (m_r - m_l).abs() - torch.maximum(s_l, s_r)).clamp(min=0.0)
        gate = (((l_px < dark) & (r_px < dark)) & (step >= min_step)).to(relief.dtype)
        out.append((relief / (step + 1e-6)).clamp(max=1.0) * gate)
    w = torch.cat(out)
    wp = torch.cat([w[:1], w, w[-1:]])
    return (wp[:-2] + wp[1:-1] + wp[2:]) / 3.0


def smooth_dark_grid_lattice(images, grid=GRID_STEP, dark=GRID_DARK_LEVEL,
                            strength=GRID_DEBLOCK_STRENGTH,
                            min_ratio=GRID_DEBLOCK_MIN_RATIO,
                            plateau=GRID_DEBLOCK_PLATEAU,
                            min_step=GRID_DEBLOCK_MIN_STEP,
                            max_shift=GRID_DEBLOCK_MAX_SHIFT):
    """把暗部 16px 网格台阶压回去 —— 每条边界只动它自己那**两个像素**。

    ★ **默认关掉**（:data:`GRID_DEBLOCK` = 0）：本轮把它按在实拍上量过，**它是无效的那一个**。
    96 帧 v2/seg_01：本函数（``relief`` 档）横 1.364 → 1.343、平均权重 0.02，等于没动；
    去掉加权只做边界拉平（``plain`` 档）反而 1.364 → **2.368**；连"块电平向 3×3 中值靠"
    也是 1.319 → 1.804。机理与全部数据在 :data:`GRID_DEBLOCK` 与
    :func:`dark_grid_blocking` 的文档里 —— 真实网格是**块电平差摊成的块内斜坡**加上一个
    平稳杯形，而边界那 2 个像素上的台阶（1.6 灰阶）已经比块间电平差（4.5 灰阶）小，
    把边界像素钉回本侧块电平等于拆掉解码器自己做的抵消。**要修它得在解码侧，不是像素域。**
    所以这里保留实现（判据正确、合成数据上有效：2.408 → 1.794）只作为环境变量
    ``MARQUEE_GRID_DEBLOCK=1`` 的对照实验入口。

    做法（开关打开时）：对每条 16 的整数倍边界，把左边界像素拉向左块平段电位、右边界
    像素拉向右块平段电位，位移 = ``w × (边界像素 − 本侧平段电位)``，``w`` 由
    :func:`_grid_lattice_weights` 给（暗部门闸 + 内容扣除 + 3 帧时域平滑），再夹在
    ``±max_shift`` 里。只改边界那一列/一行，块内纹理一个像素都不动。

    为什么不是 :func:`repair_decoder_patches`：那个只处理**孤立单帧**的整块异常，
    而这里的网格是**每帧都在**、跨帧幅度还会抖（``tools/grid_flicker.py``：帧间 |Δr|
    中位 0.031 → 0.050），并且它在共识解码开着的时候被刻意跳过。也不是
    :func:`_decode_video_consensus`：那条对付的是 tile 几何相关的**坏块**（换切块尺寸
    就换位置），而本台阶是 16px 下采样的**基频晶格**，换几何它照旧在原地。

    返回 ``(images, info)``。任何不满足条件的情况都**原样返回**并把原因写进
    ``info["reason"]``；``info["applied"]`` 为真时 ``images`` 是新张量，``info["note"]``
    是渲染路径直接打印的那行对账数字（前后中位、前后峰值、前后 |Δr| 抖动、越线帧占比、
    动到的像素比例）。非有限值一律先被夹掉（本函数在 :func:`_assert_finite_pixels`
    之后调用，但离线探针会直接喂进来）。
    """
    info = {"applied": False, "reason": "", "note": "", "before": None,
            "after": None, "jitter": None}
    if not GRID_DEBLOCK:
        info["reason"] = "MARQUEE_GRID_DEBLOCK=0（只报数）"
        return images, info
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if images.ndim != 4 or int(images.shape[0]) < 1 or images.shape[-1] not in (3, 4):
        info["reason"] = "不是 [T,H,W,3|4]"
        return images, info
    height, width = int(images.shape[1]), int(images.shape[2])
    if min(height // grid, width // grid) < 2 or strength <= 0.0:
        info["reason"] = "画面太小或强度为 0"
        return images, info
    was_int = not images.is_floating_point()
    scale = 255.0 if (was_int or float(images.float().amax()) > 1.5) else 1.0
    work = images[..., :3].detach().float() / scale
    work = torch.nan_to_num(work, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    base = dark_grid_blocking(work, grid=grid, dark=dark, series=True)
    info["before"] = base
    if not base:
        info["reason"] = "暗部样本不足，没测到比值"
        return images, info
    ratio = max(float(base["x_median"]), float(base["y_median"]))
    if ratio < min_ratio:
        info["reason"] = "比值 %.2f < 门槛 %.2f，不动像素" % (ratio, min_ratio)
        return images, info

    luma = 0.299 * work[..., 0] + 0.587 * work[..., 1] + 0.114 * work[..., 2]
    out = work.clone()
    touched = []
    for dim in (2, 1):
        w = _grid_lattice_weights(luma, dim, grid, plateau, dark,
                                  min_step=min_step) * strength
        n = int(out.shape[dim]) // grid
        pos = torch.arange(1, n, device=out.device) * grid
        moved = w > 0.02
        for start in range(0, int(out.shape[0]), 16):
            seg = out[start:start + 16]
            wl = w[start:start + 16].clamp(max=1.0)
            l_px, r_px, m_l, m_r, _, _ = _grid_boundary_parts(seg, dim, grid, plateau)
            for p, px, lv in ((pos - 1, l_px, m_l), (pos, r_px, m_r)):
                idx = [slice(None)] * seg.ndim
                idx[dim] = p
                delta = (wl.unsqueeze(-1) * (px - lv)).clamp(-max_shift, max_shift)
                # 减号：目标是把边界像素**拉回**本侧平段，加号等于把台阶放大一倍。
                seg[tuple(idx)] = (seg[tuple(idx)] - delta).clamp(0.0, 1.0)
        touched.append((float(w.mean()), float(moved.float().mean())))
        del w
    out = out.clamp(0.0, 1.0)
    after = dark_grid_blocking(out, grid=grid, dark=dark, series=True)
    info["after"] = after
    out = out * scale
    if was_int:
        out = out.round().clamp(0, 255).to(images.dtype)
    else:
        out = out.to(images.dtype)
    if images.shape[-1] == 4:
        out = torch.cat([out, images[..., 3:4].to(out.dtype)], dim=-1)
    jit_a = grid_ratio_jitter(base)
    jit_b = grid_ratio_jitter(after)
    info["jitter"] = ((jit_a or {}).get("median"), (jit_b or {}).get("median"))
    info["applied"] = True
    info["note"] = ("压制前 %.2f/%.2f → 压制后 %.2f/%.2f（横/纵中位，峰值 %.2f → %.2f），"
                    "帧间抖动 |Δr| 中位 %.3f → %.3f，越线帧占比 %.0f%% → %.0f%%；"
                    "动到的边界像素 %.1f%% / %.1f%%，平均权重 %.2f / %.2f"
                    % (base["x_median"], base["y_median"],
                       (after or base)["x_median"], (after or base)["y_median"],
                       base["max"], (after or base)["max"],
                       (jit_a or {}).get("median", 0.0), (jit_b or {}).get("median", 0.0),
                       100.0 * (jit_a or {}).get("share_over", 0.0),
                       100.0 * (jit_b or {}).get("share_over", 0.0),
                       100.0 * touched[0][1], 100.0 * touched[1][1],
                       touched[0][0], touched[1][0]))
    return out, info


def _decode_video_consensus(vae, latent):
    """同一份 latent 用几种 tile 几何各解一遍，逐像素取中值。

    2026-12-02 取证（全部可复现）：同一份干净 latent（0 个非有限值、std 0.986）
    解 39 帧肉眼干净，把内容拼到 96 token 再解就出现 8 个 16x16 块差 >15；
    编码器往返块级差 max 2.92（编码无辜）、``repair_decoder_patches`` 只判 1 块
    （后处理无辜）。也就是说**损坏发生在 VAE 解码内部，且与输入长度 / 切块方式
    有关**，不是 latent 也不是编码。

    不能去改 ComfyUI 核心（Desktop 更新会把 core 文件还原），所以在插件这一层
    做「多几何一致性解码」：坏块是**几何相关**的，换 tile 尺寸就换一批位置，
    取中值即可把单路偶发的坏块投出去。中值只用 ``min``/``max`` 实现
    （``median(a,b,c) = max(min(a,b), min(max(a,b), c))``），两者在 fp16 下
    都是精确运算，所以三路都存 fp16 也不会引入量化误差，峰值内存约 3.7 GB。
    """
    model = getattr(vae, "first_stage_model", None)
    original = getattr(model, "tile_size", None)
    if original is None or DECODE_PASSES < 3 or len(DECODE_TILE_SIZES) < 3:
        return _decode_with_attention(vae, latent)

    p0 = lo = hi = None
    seen = 0
    try:
        for index, size in enumerate(DECODE_TILE_SIZES[:DECODE_PASSES]):
            model.tile_size = int(size)
            part = _decode_with_attention(vae, latent)
            if not torch.is_tensor(part):
                part = torch.as_tensor(part)
            part = part.to(dtype=torch.float16)
            seen = index + 1
            # 边解边归并：内存中最多同时保留 2 份整段视频（原实现需 3 份），省 33% 峰值 RAM。
            if index == 0:
                p0 = part
            elif index == 1:
                lo = torch.minimum(p0, part)
                hi = torch.maximum(p0, part)
                del p0
                p0 = None
            else:
                torch.minimum(hi, part, out=hi)
                torch.maximum(lo, hi, out=lo)
                del hi
                hi = None
            del part
            try:
                comfy.model_management.soft_empty_cache()
            except Exception:
                pass
    finally:
        model.tile_size = original

    if seen < 3:
        return (p0 if p0 is not None else lo).float()
    log("video VAE: %d 路 tile 几何中值解码（tile %s px）",
        len(DECODE_TILE_SIZES), "/".join(str(s) for s in DECODE_TILE_SIZES))
    return lo.float()


def _decode_video(vae, latent):
    # ★ 2026-12-02 第二次 A/B（这次是**受控**的，结论与第一次相反）：
    #   第一次比较用的是两次不同的渲染（种子不同、而且当时 latent 里还带着爆掉的
    #   token），把「latent 有毒」错算到了原生路径头上。这次拿同一份 latent
    #   （PROJECT_NAME_FIX3 的 seg_01.tail，0 个非有限值）分别喂两条路径：
    #     · 原生量化 VAE（vae.decode）：画面干净，肉眼看不到任何块状花屏；
    #     · CPU 反量化路径：输出里出现 NaN（转 uint8 时报 invalid value），
    #       离线复现整帧全黑；生产日志里则是 "repaired 766 transient 16x16
    #       decoder patch(es)" —— 那 766 个「补丁」根本不是补丁，是这条路径
    #       自己解坏出来的方块。
    #   所以默认改回原生量化路径：它更干净，也省掉那份 5 GB fp16 权重，
    #   显存压力小得多。反量化路径保留在 MARQUEE_VAE_DEQUANT=1 下，仅作对照。
    if _dequant_applies(vae, latent):
        return _decode_video_gpu_unquantized(vae, latent)
    # 高分辨率解码一律走多几何中值：单路解码器自身会按 16x16 块损坏几个位置。
    # 判据与 render_segment 里那道补丁修复门共用 :func:`_consensus_applies`。
    if _consensus_applies(vae, latent):
        return _decode_video_consensus(vae, latent)
    return _decode_with_attention(vae, latent)


def repair_decoder_patches(images):
    """Replace isolated one-frame 16x16 decoder patches with the nearest neighbor.

    H3 的 VAE 是 16x 下采样 + patchify，解码器偶尔会把**单个 16x16 像素块**
    解成随机颜色（实测 0.4x 之后的新版 ComfyUI 上出现）。特征非常固定：
    同一坐标在相邻帧都正常，只有这一帧跳变 —— 因此判据是
    「当前帧与前后帧都差得远，而前后帧彼此接近」。

    ★ 2026-11-29 重写判据：旧版用 ``score > 0.30`` 且 ``base < 0.045``，
      但坏块同时污染了 diff[i-1] 和 diff[i]，``base`` 取的是
      max(min(diff[i-2],diff[i-1]), min(diff[i],diff[i+1]))，其中
      min(diff[i],diff[i+1]) 仍被坏块抬高 ⇒ ``base`` 永远大于 0.045，
      掩码恒 False。实测给 frame 3 注入一个 (0.9,0.05,0.7) 的品红块：
      score=0.45、base=0.13，旧判据 ``repaired=0`` —— 补丁从未生效过。

      新版直接比较 ``|cur-prev|``、``|cur-next|`` 与 ``|prev-next|``：
      真运动是三者都大或 prev/next 差异大；孤立坏块只有前两项大。
      阈值按经验取 0.16 / 0.06，同时要求坏块在**空间上孤立**
      （相邻网格块没有同步跳变），避免误伤真实的快速运动。
    """
    frames, height, width, channels = images.shape
    patch = 16
    if frames < 3 or height % patch or width % patch:
        return images, 0
    grid_h, grid_w = height // patch, width // patch
    patches = images.reshape(frames, grid_h, patch, grid_w, patch, channels).permute(0, 1, 3, 2, 4, 5)

    # 每个 16x16 网格块的均值色，保留通道维：(T, gh, gw, C)
    mean = patches.mean(dim=(-2, -3))
    repaired = 0
    for index in range(1, frames - 1):
        cur, prev, nxt = mean[index], mean[index - 1], mean[index + 1]
        # 时间上孤立：当前块与前后帧都差得远，而前后帧彼此接近
        d_prev = (cur - prev).abs().mean(dim=-1)
        d_next = (cur - nxt).abs().mean(dim=-1)
        d_skip = (nxt - prev).abs().mean(dim=-1)
        jump = torch.minimum(d_prev, d_next)
        # 空间上孤立：当前块与上下左右邻居的均值色接近（坏块是单块孤立）
        # ★ 只用时间判据：坏块自己与空间邻居当然差得远（那正是它的特征），
        #   任何基于「cur 与邻居接近」的空间判据都会把坏块自己排除掉。
        #   时间上「当前≠前后 且 前后≈相同」已经足够干净：真实运动中前后帧
        #   通常也在变（d_skip 大），不会被误伤。
        mask = (jump > 0.16) & (d_skip < 0.06)
        for row, col in mask.nonzero().tolist():
            source = index - 1 if d_prev[row, col] <= d_next[row, col] else index + 1
            y, x = row * patch, col * patch
            images[index, y:y + patch, x:x + patch].copy_(
                images[source, y:y + patch, x:x + patch])
            repaired += 1
    return images, repaired


def _render_segment_once(settings, segment, start_anchor=None, end_anchor=None):
    _release_dit_pin_before_te(settings)
    _release_stage_vram((settings.get("model"),), "进 TE 前")
    positive, latent = _cached_reference_conditioning(settings, segment)

    # ★ 2026-12-10：文本编码器到这里已经用完，它那 15 GB pinned host buffer 必须在
    #   采样器请求 DiT **之前**放掉 —— 没人会替我们放：ComfyUI 的 ``free_memory`` 对
    #   dynamic 模型是 ``memory_to_free = 0``（"works on-demand"），日志里只有一行
    #   "0 models unloaded."。09:41 实测崩在采样第一步：TE 14956MB + DiT 19995MB +
    #   VAE 2677MB = 37.6 GB 同时驻留在 32.5 GB 物理内存上，可用物理内存只剩 1.74 GB，
    #   cuBLAS 建 handle 要 pinned 主机内存 → ``cuBLAS handle creation error: 1``，
    #   随后 aimdo 的 malloc_graph_abort 失败把进程带进 ``Fatal Python error:
    #   Aborted``，服务整个挂掉。放掉 TE 之后峰值降到 ~22.7 GB。
    #   只点名 TE 与 VideoVAE，**不碰 DiT** —— unload_every=0 的常驻是本包的设计。
    #   旋钮 ``MARQUEE_RELEASE_TE_RAM``（默认开），关掉即回到 2026-12-10 之前的行为。
    if env_int("MARQUEE_RELEASE_TE_RAM", 1, 0, 1):
        # 直接调 TE 与 VideoVAE 自己的 partially_unload_ram，**不**走
        # h3.vram.release_staged_ram：那里的 _iter_patchers 除了点名对象还会遍历
        # mm.current_loaded_models，等于把 unload_every=0 常驻的 DiT 也一起放掉，
        # 每段白读 20 GB 磁盘。
        _te_freed = 0
        try:
            _te_freed = _release_patcher_ram(settings.get("clip"))
        except Exception as exc:
            # 静默失效等于每段都踩回 37.6 GB 的坑（核心换签名时尤其）。
            log("⚠ 放掉文本编码器主机内存失败（%s: %s）—— 本段峰值仍是 "
                "TE+DiT+VAE 全驻留", type(exc).__name__, exc)
        _vae_freed = 0
        try:
            _vae_freed = _release_patcher_ram(settings.get("vae"))
        except Exception as exc:
            log("⚠ 放掉 VideoVAE 主机内存失败（%s: %s）—— 采样期间 VAE 仍占驻留",
                type(exc).__name__, exc)
        _total_freed = _te_freed + _vae_freed
        if _total_freed > 0:
            if _total_freed < 100 * 2 ** 20:
                log("文本编码器用完 —— 放掉 %.1f MB pinned 主机内存；%s",
                    _total_freed / 2 ** 20, memory_readout() or "内存读数取不到")
            elif _vae_freed > 0:
                log("文本编码器用完 —— 放掉 %.1f GB pinned 主机内存（TE %.1f + VAE %.1f）；%s",
                    _total_freed / 2 ** 30,
                    _te_freed / 2 ** 30, _vae_freed / 2 ** 30,
                    memory_readout() or "内存读数取不到")
            else:
                log("文本编码器用完 —— 放掉 %.1f GB pinned 主机内存；%s",
                    _te_freed / 2 ** 30, memory_readout() or "内存读数取不到")

    _release_stage_vram(
        (settings.get("clip"), settings.get("vae"), settings.get("audio_vae")),
        "进 DiT 前")

    remask_model = None
    if start_anchor is not None:
        positive = _pin(settings, positive, latent, start_anchor, 0)
        # The cond above tells the model what the previous segment ended on; this
        # writes those frames into the samples and masks them, so the model cannot
        # quietly re-imagine them. Only the latent form can be written directly --
        # a pixel anchor would have to round-trip through the VAE first, which is
        # exactly the re-encode ``handoff_mode='latent'`` exists to avoid.
        # ★ ``handoff_remask`` 是**故意不做成控件**的逃生口（F10，2026-12-05 记录）：
        #   没有任何节点会写这个键，只有手改的工作流 JSON 或别的 pack 塞进来的
        #   settings 才带得动它。别"顺手"加个开关 —— 控件一存在，键就恒在
        #   settings 里，``session.segment_key`` 会把它算进 payload（那里按
        #   「只在显式出现时进键」处理），于是升级后**每个既有会话全量重渲**。
        #   真要给用户可配，得先按 seam_remask 那条"等于默认不进键"的规矩改键逻辑。
        if (settings.get("handoff_remask", True)
                and start_anchor.get("video_latent") is not None):
            seam = settings.get("seam_redraw")
            if seam is None:
                seam = settings.get("seam_min_mask")      # 旧名兼容
            latent, _pinned_tokens, _pinned_ticks = apply_latent_continue(
                latent, start_anchor, seam_min_mask=seam,
                seam_release=settings.get("seam_release"))
            # 逐 step 掩码是**可选**的（H3 链路设置 的 seam_remask）。
            # 默认关：它改变的是成片本身，开着会让既有会话的段全部重渲，
            # 而这不该由一次升级替用户决定。参数从 latent 上读（不是重算），
            # 保证和上面写进 noise_mask 的是同一套。
            if settings.get("seam_remask"):
                _video_stream, _ = _av_streams(latent["samples"])
                remask_model, _remask_state = install_prefix_remask(
                    settings["model"],
                    int(latent.get(PREFIX_STEPS_KEY) or 0),
                    settings["sigmas"], tuple(_video_stream.shape),
                    seam_min=latent.get(CONTINUE_SEAM_KEY),
                    release=latent.get(CONTINUE_RELEASE_KEY))

    if end_anchor is not None:
        positive = _pin(settings, positive, latent, end_anchor,
                        -anchor_frames(end_anchor))

    # 接了逐 step 掩码就用带钩子的那份 clone（它是 model.clone()，权重是同一套，
    # 只是多了一个 model_options 钩子）；没接就是原来的 model，一分不差。
    # TeaCache 同理：阈值 > 0 时这里再 clone 一份挂上时间步缓存 wrapper，
    # 钩子只活在这个 clone 上，随本段一起销毁；阈值 = 0（默认）时 wrap()
    # 原样返回上面那个 model，一个 clone 都不做。
    # ★ 挂在 remask clone 的**下游**（包着它），这样两个钩子同时生效时
    #   TeaCache 的复用判断看到的是已经打过 remask 钩子的模型的输出。
    # BlockSparseAttention 的 dense_reason 在核心默认实现里先对 CUDA sigmas 做
    # float(sigmas[0])（每次调都全流同步），再查纯 CPU 的 min_tokens。KJNodes
    # head_chunks 与 h3_eligible 叠加后每块要同步好几次；在实例上换成等价的无同步版。
    if sparse_guard_mod.install(settings["model"], logger=log):
        log("稀疏注意力稠密判据：已切到无逐块 GPU 同步版（MARQUEE_SPARSE_DENSE_NOSYNC=1）")
    model, tc_state = teacache_mod.wrap(remask_model or settings["model"],
                                        settings)
    # ★ 2026-12-11：步时钟挂在 TeaCache **外层**，因为
    #   ``set_model_unet_function_wrapper`` 写的是同一个槽位
    #   （comfy/model_patcher.py:658 ``model_options["model_function_wrapper"]``），
    #   一个模型只能挂一个 —— stepclock.wrap 会先读出旧的再链进去，所以两个钩子
    #   同时生效。它只取时间、记数、转调，不跳步、不同步 CUDA；判据见
    #   marquee_director/stepclock.py（本机 345 帧段单步 44→687→477 秒，192 帧段
    #   一直是 47~71 秒，而这一段在日志里可以连哑两小时）。
    model, clock_state = stepclock_mod.wrap(model, settings,
                                            emit=lambda line: log("%s", line))
    guider = Guider_Basic(model)
    guider.set_conds(positive)

    try:
        sampled = SamplerCustomAdvanced.execute(
            noise=Noise_RandomNoise(segment["resolved_seed"]),
            guider=guider,
            sampler=settings["sampler"],
            sigmas=settings["sigmas"],
            latent_image=latent,
        )[0]
    finally:
        # 钩子是这一段专属的：不卸掉，这个 clone 就带着指向本段 latent 的闭包
        # 活到下一次 gc，等于每段往内存里留一份模型。
        uninstall_prefix_remask(remask_model)
        remask_model = None
        guider = None
        model = None
        # 末步的耗时只有在采样返回之后才闭合得上，所以小结放在 finally：
        # 采样抛异常时这行照样出，"跑到第几步炸的"从此看得见。
        stepclock_mod.close(clock_state)
        _clock_note = stepclock_mod.note(clock_state)
        if _clock_note:
            log("%s", _clock_note)
        clock_state = None
        teacache_mod.release(tc_state)
        tc_note = teacache_mod.counts_note(tc_state)
        tc_warn = teacache_mod.reuse_warning(tc_state)
        tc_state = None
        if tc_note:
            log("teacache: %s", tc_note)
        if tc_warn:
            # 事前那条 ⚠ 说的是上界，这里说的是**这一趟的真账** —— 用户对着成片
            # 找原因时，需要的是这行数字，不是配置里那个"10 步"。
            log("⚠ teacache 去噪预算：%s", tc_warn)

    samples = sampled["samples"]
    # ★ 尖峰修复排在 NaN 守卫**之前**：守卫只认 NaN/Inf，而实测的病是「有限但
    #   大到 1e30」的孤立 token —— 守卫会放行，然后它一路解成 16x16 花屏、把
    #   drift 钳制算爆、再顺着尾巴锚点传给下一段。修在这里，三处一起断掉。
    samples, spike_note = _repair_latent_spikes(samples, "一采后")
    if spike_note:
        log("video latent: %s", spike_note)
    _assert_finite_latent(samples, "一采后")
    # ★ 音频流只报数、不改数：视频侧有尖峰修复，音频侧没有，而成片里量到了
    #   高频噪声爆（见 audio_latent_report 的注释，2026-12-05 已把"近奈奎斯特"
    #   这个错误命名改成 8~12 kHz）。这条日志是判断
    #   「爆音是不是 latent 尖峰解出来的」的唯一依据，下一轮渲染就会给出答案。
    audio_note = audio_latent_report(samples, "一采后")
    if audio_note:
        # ★ 限定语必须两行都带：这行是渲染路径里**最早**出现的"音频正常"，读者
        #   最先看到的就是它。只给二采那行加「仅 latent」等于把误导留在第一句上
        #   （2026-12-04 实测日志就是这样的：一采行光秃秃，二采行才带限定语）。
        log("audio latent: %s（仅 latent，不代表解码后无爆音）", audio_note)
    # ★ 二采必须排在**切尾巴和解码之前**（借鉴 MiniMaxH3_Director 的 refine 口）。
    #   段间锚点（latent_tail）是从 samples 里切出去的，若继续从一采结果里切，
    #   下一段开头钉的就是一采画质的帧，而成片里前一段是二采画质 —— 接缝处
    #   会出现一记画质跳变，正好毁掉这个包存在的理由。
    #   放在解码之前，尾巴 / 漂移签名 / 成片三者天然同源，不需要额外对齐。
    pre_refine = samples
    samples, refine_note = refine_samples(
        settings, samples, positive, segment["resolved_seed"])
    if refine_note:
        log("refine: %s", refine_note)
    samples, spike_note = _repair_latent_spikes(samples, "二采后")
    if spike_note:
        log("video latent: %s", spike_note)
    _assert_finite_latent(samples, "二采后")
    # ★ 二采没跑就别说"二采后测过"：``refine_samples`` 关闭时原样返回同一个对象，
    #   再报一次等于把同一份 latent 量两遍，读日志的人会以为两条通道都过了体检。
    #   17:05 实测过这个形状：dense 对照那趟 refine 是关的，"一采后"与"二采后"
    #   两行的 absmax 逐字相同（2.334 / 31360 元素）—— 那就是同一次测量。
    audio_note = ("" if samples is pre_refine
                  else audio_latent_report(samples, "二采后"))
    if audio_note:
        # ★ 「正常」只覆盖 latent 层。爆音实测出在解码之后的波形里（latent 完全干净），
        #   所以这行不能读成「音频没问题」—— 真正的波形口径在下面的「⚠ 音频质检」。
        log("audio latent: %s（仅 latent，不代表解码后无爆音）", audio_note)
    _release_stage_vram((settings.get("model"),), "进 VAE 解码前")
    video_latent = samples.unbind()[0] if samples.is_nested else samples
    images = _decode_video(settings["vae"], video_latent)
    if images.ndim == 5:
        images = images.reshape(-1, *images.shape[-3:])
    # ★ 像素级数值守卫（2026-12-02）：latent 干净 ≠ 像素干净 —— 上面注释里那条
    #   CPU 反量化路径就是在 0 个非有限 latent 的输入上自己解出 NaN 的。NaN 走到
    #   video_io 的 ``clamp(0,255).byte()`` 是未定义行为（实测整帧全黑 + numpy
    #   "invalid value encountered"），而且节点照样报成功。抛 _LatentNonFiniteError
    #   正好落进 render_segment 已有的换种子重采循环（966-990），与 latent 崩坏同一条
    #   处置路径；重采两次仍坏就如实抛出，绝不把垃圾字节编进成片。
    _assert_finite_pixels(images, "解码后")
    _assert_no_decoder_color_noise(
        images, "解码后", tag="seed%s" % segment.get("resolved_seed"))
    # ★ 2026-12-06（第 22 轮）：曝光塌陷。像素全有限、没有彩色块、latent 也干净，
    #   画面照样可以是"糊成一片"—— 因为整段的亮度只用了 16--46 这 30 级（实测）。
    #   以前没有任何一行日志说这件事，用户只能看到一张糊图然后怀疑节点坏了。
    #   只报告、不改像素：曝光是创作决定，节点没有资格替导演调色。
    try:
        _tonal_note = tonal_range_note(images, where="seed%s"
                                       % segment.get("resolved_seed"))
        if _tonal_note:
            log("%s", _tonal_note)
    except Exception as _tonal_exc:                           # pragma: no cover
        log("曝光量程测不了（%s: %s）—— 不影响出片",
            type(_tonal_exc).__name__, _tonal_exc)
    # ★ 这道时域补丁修复只在**这一段实际没拿到多几何中值**时才跑。
    #   判据是「本段的共识解码是否生效」，不是全局 ``DECODE_PASSES < 3``
    #   （2026-12-02 自查修正）：原写法两个条件不同源，小画幅（480x640 = 307,200 px
    #   没过门槛）既没过共识解码、又被全局路数 =3 挡在修复门外，两层防护同时为空。
    #   修复本身的判据（"当前帧与前后帧都差得远、前后帧彼此接近"）抓不到时间上连续
    #   存在的真病灶，反而在干净画面上误报（FIX5 实测每段 343 次误判）—— 所以共识
    #   解码生效时**不要**跑它，单路时才是唯一还能拦一层的机会。
    if (_dequant_applies(settings["vae"], video_latent)
            or not _consensus_applies(settings["vae"], video_latent)):
        images, repaired_patches = repair_decoder_patches(images)
        if repaired_patches:
            log("video VAE: repaired %d transient 16x16 decoder patch(es)",
                repaired_patches)

    # ★ 修脸排在**解码之后**：它改的是像素，不是 latent。
    #   段间锚点 latent_tail 依然从上面那份未修的 samples 里切出去 —— 这是刻意的。
    #   下一段开头钉的是「没修过脸的尾帧」，所以本段成片必须在段首/段尾把修脸
    #   结果淡回原图（fade_stitch_at_seams），否则接缝处脸会跳一下。
    #   反过来，若为了让锚点也带上修脸结果而把整段重新编码，代价是每段多一次
    #   VAE encode + 一次重采，且接缝两侧变成两次编码的误差叠加，不划算。
    # ★ 回放窗帧数在这里算一次，修脸和光照质检共用：两者都要知道「段首哪些帧是
    #   模型重演出来的、反正会被 resolve_join_points 裁掉」。第一段 / 像素交接
    #   时没有 start_anchor，窗宽 0，两个函数都退回原行为。
    replay_frames = (pixel_frames_for_tokens(
        start_anchor["video_latent"].shape[2])
        if (isinstance(start_anchor, dict)
            and start_anchor.get("video_latent") is not None) else 0)
    images, face_note = apply_face_refine(
        settings, segment, images,
        prompt=segment.get("prompt") or "",
        replay_frames=replay_frames)
    if face_note:
        log("face_refine: %s", face_note)
        # 修脸也是像素写入路径；若它引入同类块噪声，不能绕过刚写盘前的质检。
        _assert_no_decoder_color_noise(
            images, "修脸后", tag="seed%s" % segment.get("resolved_seed"))

    # ★ 暗部 16px 网格压制（2026-12-07，第 23 轮）：**默认关**（``MARQUEE_GRID_DEBLOCK=0``）。
    #   实拍 A/B 证明像素域打法全都让出厂指标变差（数据与机理见 GRID_DEBLOCK 与
    #   smooth_dark_grid_lattice 的文档）。留着这条调用是为了能一行环境变量复现那组对照，
    #   关掉时**不打日志**，免得每段多一行噪音。它写在修脸之后、质检之前，所以真开着时
    #   下面 dark_grid_note 那行量的就是压制后的像素。
    if GRID_DEBLOCK:
        try:
            images, _grid_fix = smooth_dark_grid_lattice(images)
            if _grid_fix.get("applied"):
                log("暗部 16px 网格压制: %s", _grid_fix["note"])
            else:
                log("暗部 16px 网格压制跳过（%s）", _grid_fix.get("reason") or "未知")
        except Exception as _grid_exc:    # 这条会写像素，绝不能连累出片
            log("暗部 16px 网格压制失败（%s: %s）—— 原样出片",
                type(_grid_exc).__name__, _grid_exc)

    # ★ 光照稳定性质检（2026-12-04）：**只测量、只报告**，不改一个像素、不拒片。
    #   用户反馈「光线不稳定还有频闪」，而这类问题在日志里此前完全看不见 ——
    #   段内亮度慢漂、色温漂移、清晰度忽高忽低、以及硬切被当成频闪，全靠事后
    #   逐帧脚本才量得出来（实测某段首尾 2 秒亮度差 36 灰阶、同一个无切点镜头里
    #   R/G 从 2.21 滑到 1.32、清晰度方差摆 8 倍）。把它挪进渲染路径，每段落盘
    #   前就有一行可对账的数字，用户不用为了"到底哪一段在闪"再渲一遍。
    #   刻意不做成质量门：慢漂与摆动是采样/条件侧的问题，像素侧没有可恢复的
    #   "原画面"，任何"顺手修一下"（白平衡、锐化、中值）都是在伪造画面。
    try:
        _lighting_metrics = lighting_stability(images, replay_frames=replay_frames)
        # 先给说明、再给报警：段首那段抖动是交接回放窗，不进成片（见 lighting_replay_note）。
        _replay_note = lighting_replay_note(_lighting_metrics)
        if _replay_note:
            log("光照质检: %s", _replay_note)
        _lighting_note = lighting_stability_note(_lighting_metrics)
        if _lighting_note:
            log("⚠ 光照质检: %s", _lighting_note)
        # ★ 暗部"小方块"测量（2026-12-04）：同样只测量、只报告。这条链上真实段
        #   本来就有网格（张量 1.29--1.53；从编好的 mp4 量是 1.33--1.61），所以它每段都
        #   出一行数字，用来做换 VAE / UNet 精度前后的对照 —— 归因结论与"为什么这三组
        #   数不能互相顶替"见 dark_grid_blocking 的文档。
        #   ★ 2026-12-07 起这行数字是**压制之后**的（上面 smooth_dark_grid_lattice 已经
        #   动过像素），压制前的同一口径在 "暗部 16px 网格压制:" 那行里；开着
        #   ``MARQUEE_GRID_DEBLOCK=0`` 时两者合一，仍是历史上那套数，可直接对照。
        _grid_note = dark_grid_note(dark_grid_blocking(images))
        if _grid_note:
            log("%s", _grid_note)
        # ★ 剧本切点核对（2026-12-05）：同样**只测量、只报告**。复用上面已经量好的
        #   ``frame_mad``，所以这里不多走一遍像素。动机是本轮逐帧取证发现"剧本写了
        #   硬切、画面没切"（12 组期望切点里 3 组没切、2 组切晚 0.55--0.79s、另有
        #   1 处剧本没写的跳）在日志里完全不可见，而它和花屏、频闪是三种不同的病，
        #   混在"画面崩了"里就没法定责。刻意不做成质量门：像素侧没有可恢复的原画面，
        #   任何"替一帧上去"都是伪造。归因与阈值校准见 cut_plan_match 的文档。
        # ★ 首帧残留核对（2026-12-12，第 32 轮）：**只测量、只报告**。用户报「首帧残留
        #   参考图」+「输出的视频和参考图没啥关系」，而包里此前没有任何一处把**成片帧**
        #   和**参考图**放在一起比 —— 槽位对账、角色对账、切点核对全都不看像素内容，于是
        #   那块被渲进头两帧的四视图白板，只在切点核对里留下一句"剧本没写却跳了"。
        #   这条补上那个盲区，并且**排在切点核对之前**：下面把结果传给 cut_plan_note，
        #   让落在残留边界上的那一刀归因成"参考残留"，不再冒充剪辑问题。
        #   门槛是现场标定的（0.50 相关 + 0.20 段身差，实测残留 0.66--0.71 / 段身最大
        #   0.355），标定数据与口径见 :func:`ref_residue`。
        _residue = ref_residue(images, segment.get("images"), skip=replay_frames)
        _residue_note = ref_residue_note(_residue)
        if _residue_note:
            log("%s首帧残留核对: %s", "⚠ " if _residue["alarm"] else "", _residue_note)
        _cut_match = cut_plan_match(segment.get("prompt") or "", _lighting_metrics)
        _cut_note = cut_plan_note(_cut_match, residue=_residue)
        if _cut_note:
            if cut_plan_clean(_cut_match):
                log("镜头切点核对: %s", _cut_note)
            else:
                log("⚠ 镜头切点核对: %s", _cut_note)
        # ★ 交接**尾巴**的运动量（2026-12-11，来自 GitHub 侧的 geiru_drop 说法）：本段
        #   末尾这几帧就是下一段要钉住的东西。模型按"把镜头收尾"的训练习惯收尾，实测
        #   seg_01 的尾巴只有段身的 0.33 倍，seg_02 的却是 1.84 倍 —— 差 5 倍，而此前
        #   日志对这个数完全无感。和上面几条一样**只测量、只报告**：像素侧没有"原动作"
        #   能补回去。判据与 :mod:`continuity` 的复现窗静止判据共用 ``REPLAY_STATIC_RATIO``，
        #   两处不许各写一份（本项目在 v27 / v35 / v47 上反复栽过同一个坑）。
        from .continuity import tail_wind_down as _wind_down, tail_wind_note as _wind_note
        _wind = _wind_down(_lighting_metrics.get("frame_mad"), replay_frames)
        _wind_line = _wind_note(_wind)
        if _wind_line:
            log("%s", _wind_line)
    except Exception as _lighting_exc:        # 指标本身失败绝不能拖垮出片
        log("光照质检跳过（%s: %s）", type(_lighting_exc).__name__, _lighting_exc)

    # ★ 2026-12-03：必须解**二采之后**的 samples。以前这里用的是 ``sampled``
    #   （一采返回值），于是开着「H3 二采精修」时：成片/WAV 的音频是一采的，
    #   而切给下一段的 latent 尾巴是二采的 —— 下一段钉在一条成片从未播放过的
    #   音轨上，二采对音频的降噪也被静默丢弃。samples 在此处已过尖峰修复与
    #   refine_samples，且与 video_latent、latent_tail 同源，三段产物才对得上。
    audio = vae_decode_audio(settings["audio_vae"], {"samples": samples})

    # ★ 高频噪声爆测量（2026-12-04 起，口径名 2026-12-05 改：能量在 8~12 kHz，
    #   不是近奈奎斯特）：**只测量、只报告**，一个样本都不改。
    #   用户三轮反馈「有爆音」。这条链上已被逐层排除：限幅器（实测 lim 0.0 dB，
    #   全程未介入）、拼接焊点（5.1--9.9 ms → 0.6--1.0 ms，20 ms 窗抓不到）、AAC 往返
    #   （分段 WAV 直读就有）、以及上一轮的「音频 latent 尖峰」假设 —— 两轮独立运行
    #   latent absmax 都在 3.0 上下，远低于 8 的阈值。剩下的只有音频 VAE 解码自己
    #   吐出来的毛刺：本轮 seg_02 实测 2 处（3.510~3.540s 高频占 86%、3.940~4.010s
    #   占 90%），且落在成片真正使用的区间里，所以它**会**进成片。
    #   上面 ``audio_latent_report`` 那句「音频 latent 正常」只说明 latent 没炸，
    #   以前它是渲染路径里唯一一行音频质检，读起来像全面放行 —— 这里补上解码之后
    #   的真实波形口径。声音侧同样没有可恢复的「原声」：带通衰减、邻段插值、拷贝
    #   对侧声道都是伪造声音，所以只点名，不修、也不拒片。
    _waveform = audio.get("waveform") if isinstance(audio, dict) else None
    _rate = int(audio.get("sample_rate") or 0) if isinstance(audio, dict) else 0
    _wav = None
    if _waveform is not None and _rate > 0:
        try:
            _wav = (_waveform.detach().cpu().numpy()
                    if torch.is_tensor(_waveform) else _waveform)
        except Exception as _wav_exc:
            log("音频质检跳过（波形转换失败：%s: %s）",
                type(_wav_exc).__name__, _wav_exc)

    try:
        if _wav is not None:
            # 声道数从形状拿：AUDIO 是 (B,C,N)，(C,N) 也收。noise_bursts 现在逐声道
            # 跑判据（先混音会把单侧毛刺压低 6 dB 直接漏检），这里把腿数告诉措辞，
            # 才能分清「两条腿一起响（声源）」和「只有一条腿响（我们写入坏了）」。
            _shape = tuple(getattr(_wav, "shape", ()) or ())
            _ch = (_shape[1] if len(_shape) >= 3
                   else _shape[0] if len(_shape) == 2 else 1)
            _bursts = audio_master_mod.noise_bursts(_wav, _rate)
            # ★ 2026-12-05（第 7 轮）：空列表有两种来源 —— 扫过且干净，或者判据
            #   根本没跑（形状不认识 / 采样率不合法 / 信号短过一个窗）。第二种以前
            #   一声不吭，日志与"这段没有爆音"完全一样。
            if not _bursts and not audio_master_mod.noise_bursts_can_measure(
                    _wav, _rate):
                log("音频质检（母带前）：⚠ 这一段**没测成**（波形形状 / 采样率 / "
                    "长度不满足判据）—— 不是没有爆音，是压根没跑判据")
            _burst_note = audio_master_mod.noise_burst_note(
                _bursts, _rate,
                duration_s=(float(_wav.shape[-1]) / _rate
                            if getattr(_wav, "ndim", 0) else None),
                channels=_ch)
            if _burst_note:
                # ★ 「母带前」三个字要说出口：这一行测的是 vae_decode_audio 的原稿，
                #   写盘前还要过 -13 LUFS 归一 + 40 Hz 高通 + shaping，母带后判据结果
                #   可能变（本轮 seg_01：原稿 2 处、成片口径只剩 1 处）。变的**原因不是
                #   "归一按比例压低"**（2026-12-05 复查修正，比例增益改不了频谱占比）：
                #   那条 5.260s 母带后峰值仍 0.548，是 shaping 的 −3.5 dB @2 kHz 高架把
                #   >8 kHz 占比从 72% 抠到 57%、跌破 60% 判据，限幅器全程 lim 0.0 dB。
                #   毛刺没被修小，只是不再命中 —— 要重渲照这一行，别信"母带修好了"。
                #   成片口径由 video_io.save_clip 另报一行，两处都留。
                log("⚠ 音频质检（母带前）: %s", _burst_note)
    except Exception as _audio_exc:            # 渲染已经跑完，诊断失败不该毁掉成片
        log("音频质检跳过（%s: %s）", type(_audio_exc).__name__, _audio_exc)

    # ★ 2026-12-08：低频独大 / 谐波带缺失，**只测量、只报告**，与上面那条同口径
    #   （母带前、vae_decode_audio 的原稿）。
    try:
        if _wav is not None:
            _collapse = audio_master_mod.spectrum_collapse(_wav, _rate)
            if _collapse is None:
                log("音频质检（母带前）：⚠ 低频/谐波判据**没测成**（波形形状 / "
                    "采样率 / 长度不满足）—— 不是频谱正常，是压根没跑判据")
            else:
                _collapse_note = audio_master_mod.spectrum_collapse_note(_collapse)
                if _collapse_note:
                    log("⚠ 音频质检（母带前）: %s", _collapse_note)
                else:
                    log("音频质检（母带前）：频谱正常（%d/%d 窗低频独大且谐波带缺失，"
                        "报警门槛 %.0f%%）", _collapse["hits"], _collapse["windows"],
                        100.0 * audio_master_mod.COLLAPSE_REPORT_SHARE)
    except Exception as _collapse_exc:         # 同上：诊断失败不该毁掉成片
        log("音频质检（低频/谐波）跳过（%s: %s）",
            type(_collapse_exc).__name__, _collapse_exc)

    if env_int("MARQUEE_RELEASE_TE_RAM", 1, 0, 1):
        try:
            _vae_tail_freed = _release_patcher_ram(settings.get("vae"))
        except Exception:
            _vae_tail_freed = 0
        try:
            _avae_tail_freed = _release_patcher_ram(settings.get("audio_vae"))
        except Exception:
            _avae_tail_freed = 0
        if _vae_tail_freed + _avae_tail_freed > 0:
            if _avae_tail_freed > 0:
                log("视频解码用完 —— 放掉 %.1f GB VAE pinned 主机内存（视频 %.1f + 音频 %.1f）",
                    (_vae_tail_freed + _avae_tail_freed) / 2 ** 30,
                    _vae_tail_freed / 2 ** 30, _avae_tail_freed / 2 ** 30)
            else:
                log("视频解码用完 —— 放掉 %.1f GB VAE pinned 主机内存",
                    _vae_tail_freed / 2 ** 30)

    _release_stage_vram(
        (settings.get("vae"), settings.get("audio_vae")),
        "解码后")

    # 若启用了 3D latent upscale，成片解码用放大后的 samples，但交给下一段一采的
    # 交接锚点必须维持一采分辨率（否则 apply_latent_continue 会因尺寸不匹配报错）。
    handoff_samples = samples
    _pre_spatial = _video_spatial(pre_refine)
    _ref_spatial = _video_spatial(samples)
    if _pre_spatial and _ref_spatial and _pre_spatial != _ref_spatial:
        if (getattr(pre_refine, "is_nested", False)
                and getattr(samples, "is_nested", False)):
            _pre_vid, _pre_aud = _av_streams(pre_refine)
            _, _ref_aud = _av_streams(samples)
            if _pre_aud is not None and _ref_aud is not None and _pre_aud.shape == _ref_aud.shape:
                handoff_samples = _nested(_pre_vid, _ref_aud, pre_refine)
            else:
                handoff_samples = pre_refine
        else:
            handoff_samples = pre_refine
        log("latent upscale: 交接锚点保持一采分辨率 %dx%d（成片解码用放大后的 %dx%d）",
            _pre_spatial[1] * 16, _pre_spatial[0] * 16,
            _ref_spatial[1] * 16, _ref_spatial[0] * 16)

    del sampled, video_latent, positive, latent, guider
    return images, audio, handoff_samples


def take_tail(images, audio, handoff, fps=FPS):
    """The last ``handoff`` frames and exactly their own audio.

    ``.clone()`` is not optional: a view keeps the whole decoded segment alive, and
    the point of writing each segment to disk is to stop holding it in memory.
    """
    if handoff <= 0:
        return None
    total = int(images.shape[0])
    start = max(0, total - handoff)
    tail_images = images[start:].clone()
    tail_audio = slice_audio(audio, start / float(fps), (total - start) / float(fps))
    return tail_images, tail_audio


def free_between_segments(unload_models=False):
    """段间清理：默认清显存；``unload_models=True`` 时显存 + 内存一起清。

    顺序照 ComfyUI_MiniMaxH3_Director 的 cleanup_segment_vram，另加本包自己的
    内存护栏（见下）。除护栏外还多一步 ``clear_prefetch_queues``：循环内的每一段
    都要再过一次 26 GB 文本编码器，预取队列不清会让后续段的权重读取退化成同步
    host-to-device 拷贝。

    关键在**死槽必须先清**：``is_dead()`` 的 LoadedModel 会一直占着
    ``current_loaded_models``，而 ``unload_all_models()`` 碰不到它们，被钉住的
    模型权重就留在 RAM 里。这个包跑的是 ~49GB 权重 vs ~40GB 物理内存，每段留
    一个槽就足以把长链推进换页 —— 表现是某段文本编码从 ~70 秒涨到 5-12 分钟，
    而显存明明是空的（GPU 根本没在算，是在等换页）。

    先 ``gc.collect()`` 是让 ModelPatcher 的 weakref 有机会真的死掉，
    否则 ``is_dead()`` 判断不出来、清不掉。

    ★ 内存护栏（2026-09-19 加）
    ----------------------------
    清内存是有代价的：权重被丢掉之后，下一段要**从磁盘整包读回**
    （UNet ~20GB + 文本编码器 ~26GB）。内存本来就装不下这套权重时，
    读回的过程会把 ComfyUI 的动态显存/内存压力缓存推进自旋 —— 实测
    **CPU 100% + 磁盘读 0 MB/s 卡死 15 分钟以上**，链再也走不下去。

    用户的诉求是「既要清显存也要清内存，之后**继续**把未渲的段渲完」——
    关键词是"继续"。所以这里加一道护栏：

      * 装得下的余量 **足够** → 照办，显存 + 内存一起清（真正释放权重）。
      * 余量 **不够** → 只清显存，**保留内存里的权重**，并打一行告警。

    ★ "余量"= 物理内存与**提交内存**里较小的那个（``vram.headroom_bytes``）。
    2026-12-05 那一轮崩在 UNETLoader 的 ``os error 1455``（页面文件太小）上，
    当时同一刻物理还剩 15.3 GB、提交只剩 9.3 GB：只看物理内存的护栏会把"能装下"
    说错 6 GB，所以这条轴必须一起看。Linux 启发式 overcommit 下提交那轴不可信，
    helper 自己会退回物理轴（见 ``parse_commit_limit``）。

    这样"清内存"在安全时一定会发生，不安全时也不会把整条链拖死 ——
    宁可少清一次内存，也不能让剩下的段渲不完。
    """
    import gc

    mm = comfy.model_management
    gc.collect()
    try:
        mm.cleanup_models_gc()
    except Exception:
        pass
    evict_dead_loaded_models()
    if unload_models:
        # 先算「待会儿重装要多少钱」：当前驻留模型的总大小。
        need = 0
        try:
            for cur in getattr(mm, "current_loaded_models", None) or []:
                need += int(getattr(cur, "model_memory", 0) or 0)
        except Exception:
            need = 0
        avail_phys, avail_commit = free_ram_bytes(), free_commit_bytes()
        avail = headroom_bytes()
        # 护栏：余量得能装下"重装后的峰值"，留 1.25 倍余量给碎片与激活。
        # avail 取不到（None）时不拦 —— 没数据就别自作主张降级。
        if avail is not None and need > 0 and avail < int(need * 1.25):
            # ★ 两轴里哪一根先卡住，话就说哪一根：Windows 拒的是**提交内存**
            #   （物理内存还多着也照样 os error 1455 / 页面文件太小），只报
            #   "可用物理内存"会让人去关后台程序，而真正要动的是页面文件。
            axis = ("可用提交内存（页面文件余量）"
                    if commit_axis_is_binding(avail_phys, avail_commit)
                    else "可用物理内存")
            log("⚠ 跳过本次内存清理：%s %.1f GB，重装这 %.1f GB 权重"
                "会装不下（曾在此处卡死；Windows 下装不下就是 os error 1455"
                "「页面文件太小」）。本次只清显存，权重留在内存里，"
                "下一段照常继续渲染。", axis, avail / 2 ** 30, need / 2 ** 30)
            # 只退显存。对照 comfy/model_management.py 源码核过：
            #   unload_all_models() -> free_memory(1e30, device) 只把模型挪出显存；
            #   cleanup_models() 只 pop 掉 real_model() 已经**死了**的记账项 ——
            #   权重被本包 settings 与 ComfyUI 输出缓存一起引用着，永远不死，
            #   所以这一步在本包的场景里恒等于 0。
            # 所以这里**故意不调** cleanup_models()，内存里的权重得以保留。
            mm.unload_all_models()
            clear_prefetch_queues()
            mm.soft_empty_cache()
            return
        # 真的清内存。★ 2026-12-05 修：以前这里只 unload_all_models() +
        # cleanup_models()，而这两步**都不动主机内存**（见上面注释），却照样打
        # "内存均已释放（约 X GB 权重）" —— 日志在说一件没发生的事，用户据此以为
        # 下一段会从磁盘重载、其实权重一直钉在 pinned host buffer 里。现在走
        # reclaim_ram（销毁 pinned + 让 RAM 压力缓存丢输出），并按**实测**余量报账。
        # 这里已经决定整段重载（"下一段将从磁盘重载"），所以顺带把上游
        # v0.49.x 的异步搬运流同步掉、cast buffer 预留清掉。
        report = reclaim_ram(reset_casts=True)
        mm.cleanup_models()
        for _ in range(3):
            gc.collect()
        try:
            mm.cleanup_models_gc()
        except Exception:
            pass
        mm.soft_empty_cache()
        log("已卸载模型：显存已退，主机内存放掉 pinned 权重 %s、缓存输出 %s，"
            "余量 %s → %s；下一段将从磁盘重载。",
            _gb(report["pins"]), _gb(report["cached"]),
            _gb(report["before"]), _gb(report["after"]))
    clear_prefetch_queues()
    mm.soft_empty_cache()


def unload_every_int(every):
    """把 ``unload_every`` 归一成 int。

    老工作流存的是布尔（``unload_models_after`` 时代）：``True``→1、``False``→0，
    正好等于旧语义。垃圾值（``None`` / 字符串 / 对象）→ 0 = 从不卸载。

    ★ 判定与日志**必须走同一个入口**：以前 ``unload_due`` 里自己 try/int 一次、
    调用点又各写一套，两处口径一旦不一致，就会出现「日志说没到点、其实已经卸了」
    这种自相矛盾的输出。统一到这一个函数，谁也不许再自己 int()。
    """
    try:
        return int(every)
    except (TypeError, ValueError):
        return 0


def unload_due(rendered_since_unload, every, is_last=False):
    """「每 N 段卸载一次模型」的判定。

    ``every`` 语义（2026-09-19 起取代原来的布尔 ``unload_models_after``）：

    ====== ==========================================================
     ``0`` 从不卸载 —— 连链尾也不卸，完全交给 ComfyUI 自己的收尾释放
     ``1`` 每段都卸 = 旧 ``unload_models_after=True`` 的行为
     ``2`` 每渲染满两段卸一次（默认；把加载开销摊薄一半）
     ``N`` 每渲染满 N 段卸一次
    ====== ==========================================================

    ``rendered_since_unload`` 是「距上次卸载已经渲了几段」（含本段）。
    **只数真的烧了显卡的段**：命中磁盘缓存的段不加载模型，不该推进计数器。

    ``is_last=True`` 时无条件卸（``every>0`` 的前提下）—— 这一条是旧行为的保留项：
    以前每段都卸，链尾自然也卸；链尾释放给后面的拼接 / 编码让出显存，不卸会改变
    末段之后那一小段的表现。

    ``every`` 收 bool 也认，归一规则见 ``unload_every_int``。
    """
    every = unload_every_int(every)
    if every <= 0:
        return False
    if is_last:
        return True
    return int(rendered_since_unload) >= every


def describe(segment, index, anchored):
    seconds = segment["length"] / float(FPS)
    return "segment %d: %d frames (%.2fs)%s" % (
        index + 1, segment["length"], seconds,
        ", opening on the previous segment's tail" if anchored else "")


def push_preview(pbar, frame, done, total):
    """Show a finished segment on the node while the chain is still running.

    A chain is one node execution that can run for hours, so without this the canvas
    sits apparently idle from the first segment to the last. ProgressBar's preview
    channel is the same one latent previews use, and the executor resolves the node
    id from the running context, so the image lands on the chain node itself.

    The frame shown is the segment's LAST one, deliberately: that is the frame the
    next segment opens on, so what you are watching is the state being handed
    forward.
    """
    if pbar is None:
        return
    preview = None
    if frame is not None:
        try:
            from PIL import Image
            import latent_preview
            array = (frame.clamp(0, 1) * 255).byte().cpu().numpy()
            preview = ("JPEG", Image.fromarray(array), latent_preview.MAX_PREVIEW_RESOLUTION)
        except Exception:
            preview = None  # a preview is never worth failing a render over
    pbar.update_absolute(done, total, preview)
