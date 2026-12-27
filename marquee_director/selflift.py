# -*- coding: utf-8 -*-
"""Native SelfLift progressive-resolution sampling for MiniMax H3.

Integrates progressive sampling (low-res prefix -> ComfyUI v0.50 native 3D
``MiniMaxH3LatentUpscaler`` lift -> high-res finish) with Marquee Director's
dual-scale multi-segment handoff, ``lcm`` (DMAD/Flex) and standard ``euler``
samplers, and optional 8GB-friendly high-res spatial tiling.
"""

from __future__ import annotations

from functools import partial
import inspect
import math

import torch
import torch.nn.functional as F

from . import costmodel
from .core.env import env_int
from .core.refine_spec import (
    SELFLIFT_TILING_OFF,
    SELFLIFT_TILING_ON,
    resolve_selflift_plan,
)

#: 8 GB 显存 dense 注意力的安全总序列长度上限（2026-12-26 实测：v14 67,276 tokens 未换页，
#: v15 67,921 / 67,944 tokens 连续触发换页墙，步时由 ~100s 陡增至 211–462s）。
AUTO_TOTAL_TOKEN_CEILING = 64_000
#: 开启稀疏注意力（4K 分块流式 QKV Producer，实测 67,944 tokens 峰值仅 3.16 GB）后的
#: 全帧安全上限；超过它才回退到空间分块兜底。
AUTO_SPARSE_TOKEN_CEILING = 96_000


def _auto_total_token_ceiling():
    return env_int("MARQUEE_SELFLIFT_MAX_TOKENS", AUTO_TOTAL_TOKEN_CEILING, 20_000, 500_000)


def estimate_packed_tokens(video_shape, audio_shape=None, conds=None):
    """Estimate ``(tiled_tokens, fixed_tokens)`` matching ComfyUI ``PackedLayout``.

    ``tiled_tokens`` covers the target video stream plus spatially-tiled keyframe
    video tokens; ``fixed_tokens`` covers audio, text, ref images/videos/audios,
    and keyframe audio tokens that remain full-size on every spatial tile.
    """
    vid_tokens = costmodel.video_tokens(video_shape)
    fixed_tokens = 0
    if audio_shape and len(audio_shape) >= 1 and int(audio_shape[-1]) > 0:
        fixed_tokens += int(audio_shape[-1]) * 2

    max_kf_tiled = 0
    max_cond_fixed = 0
    for item in (conds or ()):
        cross_attn = None
        meta = None
        if isinstance(item, (tuple, list)) and len(item) >= 2 and isinstance(item[1], dict):
            cross_attn, meta = item[0], item[1]
        elif isinstance(item, dict):
            meta = item
            cross_attn = meta.get("cross_attn")
        if meta is None:
            continue

        kf_tiled = 0
        cond_fixed = 0
        shape = getattr(cross_attn, "shape", None)
        if shape is not None and len(shape) >= 2:
            cond_fixed += int(shape[-2])
        for kf in meta.get("minimax_keyframes") or ():
            if not isinstance(kf, dict):
                continue
            lat = kf.get("latent")
            lat_shape = getattr(lat, "shape", None)
            if lat_shape is not None and len(lat_shape) >= 5:
                kf_tiled += costmodel.video_tokens(lat_shape)
            aud = kf.get("audio_latent")
            aud_shape = getattr(aud, "shape", None)
            if aud_shape is not None and len(aud_shape) >= 1 and int(aud_shape[-1]) > 0:
                cond_fixed += int(aud_shape[-1]) * 2
        for ref in meta.get("minimax_refs") or ():
            if not isinstance(ref, dict):
                continue
            lat = ref.get("latent")
            lat_shape = getattr(lat, "shape", None)
            if lat_shape is not None and len(lat_shape) >= 3:
                cond_fixed += costmodel.video_tokens(lat_shape)
            aud = ref.get("audio_latent")
            aud_shape = getattr(aud, "shape", None)
            if aud_shape is not None and len(aud_shape) >= 1 and int(aud_shape[-1]) > 0:
                cond_fixed += int(aud_shape[-1]) * 2
        if kf_tiled + cond_fixed > max_kf_tiled + max_cond_fixed:
            max_kf_tiled = kf_tiled
            max_cond_fixed = cond_fixed

    return vid_tokens + max_kf_tiled, fixed_tokens + max_cond_fixed


def _active_sparse_attention(model, total_tokens):
    """Return active sparse attention method name for ``total_tokens``, or ``None``."""
    from . import sparse_guard

    patch = sparse_guard.find_sparse_patch(model)
    if patch is None:
        return None
    try:
        min_tokens = int(getattr(patch, "min_tokens", 0) or 0)
    except (TypeError, ValueError):
        return None
    if min_tokens >= (1 << 20) or int(total_tokens) < min_tokens:
        return None
    try:
        if float(getattr(patch, "sigma_start", 1.0)) <= float(getattr(patch, "sigma_end", 0.0)):
            return None
    except (TypeError, ValueError):
        return None
    if getattr(patch, "vsa", False):
        return "vsa"
    if getattr(patch, "spark_attn", False):
        return "spark-attn"
    if not float(getattr(patch, "topk_ratio", 0.0) or 0.0):
        return "sol-attn"
    return "sla"


def choose_highres_tiles(video_shape, tiling_mode="auto", *,
                         audio_shape=None, conds=None, sparse_active=False):
    """Select spatial tile count (1..4) for the high-res SelfLift stage."""
    mode = str(tiling_mode or "auto").strip().lower()
    if mode == SELFLIFT_TILING_OFF:
        return 1
    vid_tokens = costmodel.video_tokens(video_shape)
    tiled_tokens, fixed_tokens = estimate_packed_tokens(
        video_shape, audio_shape=audio_shape, conds=conds
    )
    total_tokens = tiled_tokens + fixed_tokens
    if mode == "auto" and sparse_active:
        ceiling = max(_auto_total_token_ceiling(), AUTO_SPARSE_TOKEN_CEILING)
        if total_tokens <= ceiling:
            return 1
    else:
        ceiling = _auto_total_token_ceiling()
        if (mode == "auto"
                and vid_tokens <= costmodel.PAGED_VIDEO_TOKENS
                and total_tokens <= ceiling):
            return 1
    for n in (2, 3, 4):
        if ((vid_tokens / float(n)) * 1.15 <= costmodel.LINEAR_VIDEO_TOKENS
                and (tiled_tokens / float(n)) * 1.15 + fixed_tokens <= ceiling):
            return n
    return (4 if (mode == SELFLIFT_TILING_ON
                  or vid_tokens > costmodel.PAGED_VIDEO_TOKENS
                  or total_tokens > ceiling)
            else 1)


def _tile_regions(length, tile_count=2):
    """2x2-patch-aligned overlapping spatial tile spans along one axis."""
    patches = (int(length) + 1) // 2
    tile_count = max(1, min(int(tile_count), max(1, patches // 2)))
    if patches < 4 or tile_count <= 1:
        return [(0, int(length))]
    overlap = min(4, max(1, patches // 8))
    regions = []
    for idx in range(tile_count):
        start = max(0, idx * patches // tile_count - overlap) * 2
        end = min(patches, (idx + 1) * patches // tile_count + overlap) * 2
        regions.append((start, min(end, int(length))))
    regions[-1] = (regions[-1][0], int(length))
    return regions


def _packed_layout(signature, payload):
    from comfy.ldm.minimax.model import PackedLayout

    options = {"keyframes": payload.get("keyframes"), "refs": payload.get("refs")}
    if "frame_count" in inspect.signature(PackedLayout).parameters:
        options["frame_count"] = payload.get("frame_count")
    return PackedLayout(*signature, **options)


def _tile_payload(payload, context, video, audio, axis, start, end):
    import comfy.ldm.common_dit

    height, width = int(video.shape[-2]), int(video.shape[-1])
    padded_h = (height + 1) // 2 * 2
    padded_w = (width + 1) // 2 * 2
    full_layout = payload.get("layout")
    signature = (context.shape[1], video.shape[2], padded_h, padded_w, audio.shape[-1])
    if full_layout is None or full_layout.signature != signature:
        full_layout = _packed_layout(signature, payload)

    tiled = payload.copy()
    if payload.get("keyframes"):
        keyframes = []
        for kf in payload["keyframes"]:
            lat = kf.get("latent")
            if lat is None:
                keyframes.append(kf)
                continue
            if tuple(lat.shape[-2:]) != (height, width):
                raise ValueError("SelfLift 分块要求关键帧与目标高分 latent 空间尺寸一致")
            region = lat.narrow(axis, start, end - start)
            keyframes.append({
                **kf,
                "latent": comfy.ldm.common_dit.pad_to_patch_size(region, (1, 2, 2)).contiguous(),
            })
        tiled["keyframes"] = keyframes
        # 按 comfy/model_base.py:_cond_latents 顺序重建 cond_video_latents（先关键帧、后参考图）；
        # 旧逻辑在存在 refs 时跳过重建，导致 ~img_update（已分块）与 cond_video_rows（未分块）错配崩溃。
        refs = payload.get("refs") or ()
        tiled["cond_video_latents"] = (
            [kf["latent"] for kf in keyframes if kf.get("latent") is not None]
            + [r["latent"] for r in refs if "latent" in r]
        )

    tile_h = (end - start) if axis == 3 else height
    tile_w = (end - start) if axis == 4 else width
    layout = _packed_layout(
        (context.shape[1], video.shape[2], (tile_h + 1) // 2 * 2, (tile_w + 1) // 2 * 2, audio.shape[-1]),
        tiled,
    )
    for (src_s, src_e, kind), (dst_s, dst_e, _) in zip(full_layout.segments, layout.segments):
        pos = full_layout.position_ids[src_s:src_e]
        if kind in ("cond", "video"):
            pos = pos.reshape(-1, padded_h // 2, padded_w // 2, 3)
            pos = pos.narrow(axis - 2, start // 2, (end - start + 1) // 2).reshape(-1, 3)
        layout.position_ids[dst_s:dst_e].copy_(pos)
    tiled["layout"] = layout
    return tiled


def _tiled_forward(executor, streams, timestep, context, transformer_options,
                   minimax_payload=None, tile_count=2, **kwargs):
    video, audio = streams
    axis = 3 if (video.shape[3] + 1) // 2 >= (video.shape[4] + 1) // 2 else 4
    length = int(video.shape[axis])
    regions = _tile_regions(length, tile_count)
    if len(regions) == 1:
        return executor(streams, timestep, context, transformer_options,
                        minimax_payload=minimax_payload, **kwargs)
    if kwargs.get("control") is not None:
        raise ValueError("SelfLift 高分空间分块暂不支持 ControlNet")

    video_out = torch.zeros(video.shape, dtype=torch.float32, device="cpu")
    audio_out = None
    weights = torch.zeros(length, dtype=torch.float32, device="cpu")
    window_shape = [1] * video.ndim
    for idx, (start, end) in enumerate(regions):
        tile = video.narrow(axis, start, end - start).contiguous()
        payload = _tile_payload(minimax_payload or {}, context, video, audio, axis, start, end)
        tile_kwargs = dict(kwargs)
        dm = tile_kwargs.get("denoise_mask")
        if torch.is_tensor(dm) and dm.ndim == video.ndim and int(dm.shape[axis]) == length:
            tile_kwargs["denoise_mask"] = dm.narrow(axis, start, end - start).contiguous()
        pred_v, pred_a = executor(
            [tile, audio], timestep, context, transformer_options.copy(),
            minimax_payload=payload, **tile_kwargs,
        )
        win = torch.ones(end - start, device="cpu", dtype=torch.float32)
        if idx > 0:
            ov = min(end, regions[idx - 1][1]) - start
            win[:ov] *= (torch.arange(ov, dtype=torch.float32) + 0.5) / ov
        if idx + 1 < len(regions):
            ov = end - regions[idx + 1][0]
            win[-ov:] *= 1.0 - (torch.arange(ov, dtype=torch.float32) + 0.5) / ov
        weights[start:end].add_(win)
        window_shape[axis] = end - start
        video_out.narrow(axis, start, end - start).addcmul_(pred_v.float().cpu(), win.view(window_shape))
        if audio_out is None:
            audio_out = pred_a.float().clone()
        else:
            audio_out.add_(pred_a.float())
        del tile, payload, tile_kwargs, pred_v, pred_a, win

    window_shape[axis] = length
    video_out.div_(weights.view(window_shape))
    audio_out.div_(float(len(regions)))
    return [video_out.to(device=video.device, dtype=video.dtype), audio_out.to(audio.dtype)]


def _prepare_tiled_sampling(executor, model, noise_shape, conds, model_options=None,
                            force_full_load=False, force_offload=False, *,
                            latent_shapes, tile_count=2):
    import comfy.sampler_helpers

    video_shape, audio_shape = latent_shapes
    axis = 3 if (video_shape[3] + 1) // 2 >= (video_shape[4] + 1) // 2 else 4
    regions = _tile_regions(video_shape[axis], tile_count)
    if len(regions) == 1 or force_offload:
        return executor(model, noise_shape, conds, model_options=model_options,
                        force_full_load=force_full_load, force_offload=force_offload)
    full_elements = math.prod(video_shape[1:]) + math.prod(audio_shape[1:])
    tile_shape = list(video_shape)
    tile_shape[axis] = max(end - start for start, end in regions)
    tile_shape[3] = (tile_shape[3] + 1) // 2 * 2
    tile_shape[4] = (tile_shape[4] + 1) // 2 * 2
    tile_elements = math.prod(tile_shape[1:]) + math.prod(audio_shape[1:])
    cond_elements = 0
    for group in (conds or {}).values():
        for cond in (group or ()):
            elems = 0
            text = cond.get("cross_attn")
            if text is not None:
                elems += text.shape[-2] * video_shape[1] * 4
            for kf in cond.get("minimax_keyframes") or ():
                s = kf["latent"].shape
                elems += s[1] * s[2] * tile_shape[3] * tile_shape[4]
            for ref in cond.get("minimax_refs") or ():
                lat = ref.get("latent")
                if lat is not None:
                    s = lat.shape
                    elems += s[1] * s[2] * ((s[3] + 1) // 2 * 2) * ((s[4] + 1) // 2 * 2)
                aud = ref.get("audio_latent")
                if aud is not None:
                    elems += math.prod(aud.shape[1:])
            if elems > cond_elements:
                cond_elements = elems
    buffer_bytes = full_elements * 4 * 8
    bytes_per_elem = model.model.memory_required((1, 1, 1))
    budget_shape = (noise_shape[0], 1, tile_elements + cond_elements + math.ceil(buffer_bytes / bytes_per_elem))
    return executor(model, budget_shape, conds, model_options=model_options,
                    force_full_load=force_full_load, force_offload=force_offload)


def tiled_h3_model(model, latent_shapes, tile_count):
    """Wrap an H3 ModelPatcher with spatial tiling when ``tile_count > 1``."""
    if int(tile_count) <= 1 or len(latent_shapes) != 2 or len(latent_shapes[0]) != 5:
        return model
    axis = 3 if (latent_shapes[0][3] + 1) // 2 >= (latent_shapes[0][4] + 1) // 2 else 4
    if len(_tile_regions(latent_shapes[0][axis], tile_count)) <= 1:
        return model
    import comfy.patcher_extension

    patched = model.clone()
    patched.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
        "marquee_selflift_tiling",
        partial(_tiled_forward, tile_count=int(tile_count)),
    )
    patched.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING,
        "marquee_selflift_tiling",
        partial(_prepare_tiled_sampling, latent_shapes=tuple(tuple(s) for s in latent_shapes),
                tile_count=int(tile_count)),
    )
    return patched


def rescale_anchor_for_spatial(anchor, target_lh, target_lw):
    """Resize a latent anchor's video stream to ``(target_lh, target_lw)`` if needed."""
    if not isinstance(anchor, dict):
        return anchor
    v = anchor.get("video_latent")
    if v is None or not torch.is_tensor(v):
        return anchor
    if v.ndim == 4:
        v = v.unsqueeze(0)
    if v.ndim != 5 or (int(v.shape[3]), int(v.shape[4])) == (int(target_lh), int(target_lw)):
        return anchor
    resized = F.interpolate(
        v.float(),
        size=(int(v.shape[2]), int(target_lh), int(target_lw)),
        mode="trilinear",
        align_corners=False,
    ).to(dtype=v.dtype)
    out = dict(anchor)
    out["video_latent"] = resized
    return out


def sampler_kind(sampler):
    """Return ``"lcm"`` or ``"euler"`` for SelfLift-compatible samplers, else raise."""
    fn = getattr(sampler, "sampler_function", None)
    fn_name = getattr(fn, "__name__", None) or str(fn or "unknown")
    if fn_name == "sample_lcm":
        return "lcm"
    if fn_name == "sample_euler":
        extra = getattr(sampler, "extra_options", None) or {}
        if float(extra.get("s_churn", 0.0) or 0.0) != 0.0:
            raise ValueError("SelfLift 的 euler 路径要求 s_churn=0；请将 s_churn 归零或改用 lcm。")
        return "euler"
    raise ValueError(
        "SelfLift 渐进采样仅支持 lcm（DMAD/Flex 蒸馏 LoRA）或标准 euler（s_churn=0）；"
        "当前采样器为 %s，请切换采样器或将 H3Refine 模式切回 post_refine。" % fn_name
    )


def _sigmas_len(sigmas):
    if sigmas is None:
        return 0
    try:
        return max(0, int(sigmas.shape[-1]) - 1) if hasattr(sigmas, "shape") else max(0, len(sigmas) - 1)
    except Exception:
        return 0


def is_selflift_active(settings):
    """Return the resolved SelfLift plan dict for ``settings``, or ``None``."""
    if not isinstance(settings, dict):
        return None
    return resolve_selflift_plan(
        settings.get("refine"),
        settings.get("width"),
        settings.get("height"),
        _sigmas_len(settings.get("sigmas")),
    )


def _unbind_av(samples):
    if getattr(samples, "is_nested", False):
        streams = list(samples.unbind())
        return streams[0], (streams[1] if len(streams) > 1 else None), True
    return samples, None, False


def _pack_av(video, audio, is_nested):
    if is_nested and audio is not None:
        if audio.device != video.device or audio.dtype != video.dtype:
            audio = audio.to(device=video.device, dtype=video.dtype)
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor((video, audio))
    return video


def _move_av(obj, device, dtype=None):
    if obj is None:
        return None
    vid, aud, is_nested = _unbind_av(obj)
    if torch.is_tensor(vid):
        vid = vid.to(device=device, dtype=dtype if dtype is not None else vid.dtype)
    if aud is not None and torch.is_tensor(aud):
        aud = aud.to(device=device, dtype=dtype if dtype is not None else aud.dtype)
    return _pack_av(vid, aud, is_nested)


def _euler_step(state, denoised, sigma, sigma_next):
    step = ((sigma_next - sigma) / sigma).to(device=state.device, dtype=state.dtype)
    return state + (state - denoised.to(state)) * step


def _process_latent_out(base_model, samples):
    inner = getattr(base_model, "model", None)
    fn = getattr(inner, "process_latent_out", None)
    return fn(samples) if callable(fn) else samples


def _make_noise(seed, latent_dict):
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
    return Noise_RandomNoise(int(seed)).generate_noise(latent_dict)


def _make_guider(model, positive):
    from comfy_extras.nodes_custom_sampler import Guider_Basic
    guider = Guider_Basic(model)
    guider.set_conds(positive)
    return guider


def _default_preview_callback(model, total_steps):
    try:
        import latent_preview
        return latent_preview.prepare_callback(model, total_steps)
    except Exception:
        return None


def progressive_sample_h3(
    settings,
    segment,
    positive,
    latent,
    *,
    start_anchor=None,
    end_anchor=None,
    pin_fn,
    apply_continue_fn,
    apply_tail_pin_fn,
    upscale_fn,
    release_vram_fn,
    release_ram_fn,
    wrap_teacache_fn,
    release_teacache_fn,
    wrap_stepclock_fn,
    close_stepclock_fn,
    remask_install_fn,
    remask_uninstall_fn,
    note_stepclock_fn=None,
    prefix_weights_fn=None,
    log_fn=None,
    guider_factory=None,
    noise_factory=None,
    preview_factory=None,
    soft_empty_cache_fn=None,
):
    """Run SelfLift progressive sampling (low-res prefix -> 3D lift -> high-res finish)."""
    log = log_fn or (lambda *args, **kwargs: None)
    plan = is_selflift_active(settings)
    if plan is None:
        raise ValueError("SelfLift 未激活或参数不完整")

    sampler = settings["sampler"]
    kind = sampler_kind(sampler)
    sigmas = settings["sigmas"]
    seed = int(segment["resolved_seed"])
    refine = settings["refine"]
    upscale_model = refine["latent_upscale_model"]
    base_model = settings["model"]

    low_w, low_h = plan["low_w"], plan["low_h"]
    target_w, target_h = plan["target_w"], plan["target_h"]
    low_lw, low_lh = low_w // 16, low_h // 16
    target_lw, target_lh = target_w // 16, target_h // 16
    k = plan["transition_step"]
    total_steps = plan["total_steps"]

    guider_fn = guider_factory or _make_guider
    noise_fn = noise_factory or _make_noise
    preview_fn = preview_factory or _default_preview_callback
    if soft_empty_cache_fn is None:
        try:
            import comfy.model_management as _mm
            soft_empty_cache_fn = _mm.soft_empty_cache
        except Exception:
            soft_empty_cache_fn = lambda: None

    template_vid, template_aud, is_nested = _unbind_av(latent["samples"])
    batch, channels, t_len = int(template_vid.shape[0]), int(template_vid.shape[1]), int(template_vid.shape[2])
    low_vid = torch.zeros((batch, channels, t_len, low_lh, low_lw),
                          device=template_vid.device, dtype=template_vid.dtype)
    low_aud = torch.zeros_like(template_aud) if template_aud is not None else None
    low_latent = {"samples": _pack_av(low_vid, low_aud, is_nested)}

    positive_low = positive
    handoff_remask = settings.get("handoff_remask", True)
    seam = settings.get("seam_redraw")
    if seam is None:
        seam = settings.get("seam_min_mask")
    seam_release = settings.get("seam_release")

    if start_anchor is not None:
        low_start = rescale_anchor_for_spatial(start_anchor, low_lh, low_lw)
        positive_low = pin_fn(settings, positive_low, low_latent, low_start, 0)
        if handoff_remask and low_start.get("video_latent") is not None:
            low_latent, _, _ = apply_continue_fn(
                low_latent, low_start, seam_min_mask=seam, seam_release=seam_release)

    if end_anchor is not None:
        low_end = rescale_anchor_for_spatial(end_anchor, low_lh, low_lw)
        from .engine import anchor_frames
        positive_low = pin_fn(settings, positive_low, low_latent, low_end, -anchor_frames(low_end))
        if handoff_remask and low_end.get("video_latent") is not None:
            low_latent, _ = apply_tail_pin_fn(
                low_latent, low_end, seam_min_mask=seam, seam_release=seam_release)

    low_sigmas = sigmas[:k + 1]
    high_sigmas = sigmas[k:]
    low_settings = dict(settings, sigmas=low_sigmas)
    log("SelfLift 计划：%dx%d (%d步) → 3D 潜空间 Lift → %dx%d (%d步) · 采样器 %s · 分块 %s",
        low_w, low_h, k, target_w, target_h, total_steps - k, kind, plan["tiling"])

    remask_low = None
    if start_anchor is not None and settings.get("seam_remask"):
        lv, _ = _unbind_av(low_latent["samples"])[:2]
        remask_low, _ = remask_install_fn(
            base_model,
            int(low_latent.get("marquee_prefix_steps") or 0),
            low_sigmas,
            tuple(lv.shape),
            seam_min=low_latent.get("marquee_continue_seam"),
            release=low_latent.get("marquee_continue_release"),
        )

    preview_cb = preview_fn(base_model, total_steps)
    captured = {}

    def _callback_low(step, x0, x, total):
        if int(step) == k - 1:
            captured["x0"] = x0
            captured["state"] = x
        if preview_cb is not None:
            return preview_cb(step, x0, x, total_steps)
        return None

    model_low, tc_low = wrap_teacache_fn(remask_low or base_model, low_settings)
    model_low, clk_low = wrap_stepclock_fn(model_low, low_settings,
                                           label="SelfLift 低分",
                                           emit=lambda line: log("%s", line),
                                           include_tail=False)
    guider_low = guider_fn(model_low, positive_low)
    noise_low = noise_fn(seed, low_latent)
    try:
        guider_low.sample(
            noise_low,
            low_latent["samples"],
            sampler,
            low_sigmas,
            denoise_mask=low_latent.get("noise_mask"),
            callback=_callback_low,
            disable_pbar=False,
            seed=seed,
        )
    finally:
        remask_uninstall_fn(remask_low)
        close_stepclock_fn(clk_low)
        if note_stepclock_fn is not None:
            _clk_msg = note_stepclock_fn(clk_low, record_session=False)
            if _clk_msg:
                log("%s", _clk_msg)
        release_teacache_fn(tc_low)
        remask_low = None
        guider_low = None
        model_low = None

    if "x0" not in captured:
        raise RuntimeError("SelfLift 低分阶段未捕获到第 %d 步端点 x0（回调未触发）" % k)

    target_dev = template_vid.device
    target_dtype = template_vid.dtype
    captured["x0"] = _move_av(captured["x0"], target_dev, target_dtype)
    if "state" in captured:
        captured["state"] = _move_av(captured["state"], target_dev, target_dtype)

    release_vram_fn((base_model,), "SelfLift 过渡前")

    x0_out = _process_latent_out(base_model, captured["x0"])
    z0_low_vid, z0_low_aud, x0_nested = _unbind_av(x0_out)
    z0_high_vid = upscale_fn(upscale_model, z0_low_vid, target_w, target_h)
    z0_high_vid = z0_high_vid.to(device=target_dev, dtype=target_dtype)
    if z0_low_aud is not None:
        z0_low_aud = z0_low_aud.to(device=target_dev, dtype=target_dtype)
    try:
        release_ram_fn(upscale_model)
    except Exception:
        pass
    try:
        soft_empty_cache_fn()
    except Exception:
        pass

    positive_high = positive
    high_start = None
    high_end = None
    if start_anchor is not None:
        high_start = rescale_anchor_for_spatial(start_anchor, target_lh, target_lw)
        positive_high = pin_fn(
            settings,
            positive_high,
            {"samples": _pack_av(z0_high_vid, z0_low_aud, x0_nested)},
            high_start,
            0,
        )
    if end_anchor is not None:
        high_end = rescale_anchor_for_spatial(end_anchor, target_lh, target_lw)
        from .engine import anchor_frames
        positive_high = pin_fn(
            settings,
            positive_high,
            {"samples": _pack_av(z0_high_vid, z0_low_aud, x0_nested)},
            high_end,
            -anchor_frames(high_end),
        )

    if kind == "lcm":
        high_latent = {"samples": _pack_av(z0_high_vid, z0_low_aud, x0_nested)}
        if high_start is not None and handoff_remask and high_start.get("video_latent") is not None:
            high_latent, _, _ = apply_continue_fn(
                high_latent, high_start, seam_min_mask=seam, seam_release=seam_release)
        if high_end is not None and handoff_remask and high_end.get("video_latent") is not None:
            high_latent, _ = apply_tail_pin_fn(
                high_latent, high_end, seam_min_mask=seam, seam_release=seam_release)
        stage2_noise = noise_fn((seed + 1) % (1 << 63), high_latent)
        stage2_mask = high_latent.get("noise_mask")
        stage2_samples = high_latent["samples"]
    else:
        z0_vid = z0_high_vid
        if high_start is not None and handoff_remask and high_start.get("video_latent") is not None:
            tail_v = high_start["video_latent"].to(device=z0_vid.device, dtype=z0_vid.dtype)
            t_tail = min(int(tail_v.shape[2]), int(z0_vid.shape[2]) - 1)
            if t_tail >= 1 and prefix_weights_fn is not None:
                ws = prefix_weights_fn(t_tail, seam_min=seam, release=seam_release)
                alpha = (1.0 - torch.tensor(ws, device=z0_vid.device, dtype=z0_vid.dtype)).view(1, 1, t_tail, 1, 1)
                z0_vid = z0_vid.clone()
                z0_vid[:, :, :t_tail] = z0_vid[:, :, :t_tail] * (1.0 - alpha) + tail_v[:, :, :t_tail] * alpha
        sigma_k = sigmas[k - 1]
        sigma_next = sigmas[k]
        model_sampling = base_model.get_model_object("model_sampling")
        latent_format = base_model.get_model_object("latent_format")
        z0_in = latent_format.process_in(z0_vid)
        video_noise = noise_fn((seed + 1) % (1 << 63), {"samples": z0_in}).to(z0_in)
        video_state = model_sampling.noise_scaling(sigma_k, video_noise, z0_in)
        next_vid = _euler_step(video_state, z0_in, sigma_k, sigma_next)

        state_aud = _unbind_av(captured.get("state"))[1]
        x0_aud_raw = _unbind_av(captured["x0"])[1]
        next_aud = (_euler_step(state_aud.to(next_vid.device), x0_aud_raw.to(next_vid.device),
                                sigma_k, sigma_next)
                    if state_aud is not None and x0_aud_raw is not None else None)
        res_vid = model_sampling.inverse_noise_scaling(sigma_next, next_vid).to(device=target_dev, dtype=target_dtype)
        res_aud = (model_sampling.inverse_noise_scaling(sigma_next, next_aud).to(device=target_dev, dtype=target_dtype)
                   if next_aud is not None else None)
        stage2_samples = _process_latent_out(base_model, _pack_av(res_vid, res_aud, x0_nested))
        high_latent = {"samples": stage2_samples}
        stage2_noise = _pack_av(
            torch.zeros_like(z0_vid),
            torch.zeros_like(z0_low_aud) if z0_low_aud is not None else None,
            x0_nested,
        )
        stage2_mask = None

    high_shapes = [tuple(z0_high_vid.shape)] + ([tuple(z0_low_aud.shape)] if z0_low_aud is not None else [])
    high_audio_shape = tuple(z0_low_aud.shape) if z0_low_aud is not None else None
    tiled_est, fixed_est = estimate_packed_tokens(
        tuple(z0_high_vid.shape), audio_shape=high_audio_shape, conds=positive_high
    )
    total_est = tiled_est + fixed_est
    sparse_name = _active_sparse_attention(base_model, total_est)
    tiles = choose_highres_tiles(
        tuple(z0_high_vid.shape),
        plan["tiling"],
        audio_shape=high_audio_shape,
        conds=positive_high,
        sparse_active=bool(sparse_name),
    )
    high_settings = dict(settings, sigmas=high_sigmas)
    model_high = tiled_h3_model(base_model, high_shapes, tiles) if tiles > 1 else base_model
    if tiles > 1:
        log("SelfLift 高分空间分块已启用：%d 块（目标 %dx%d，估算总序列 %d tokens，规避 8GB 换页墙）",
            tiles, target_w, target_h, total_est)
    elif sparse_name:
        log("SelfLift 高分将走 %s 全帧推理（目标 %dx%d，估算总序列 %d tokens，免空间分块）",
            sparse_name, target_w, target_h, total_est)

    def _callback_high(step, x0, x, total):
        if preview_cb is not None:
            return preview_cb(step + k, x0, x, total_steps)
        return None

    remask_high = None
    if kind == "lcm" and start_anchor is not None and settings.get("seam_remask"):
        remask_high, _ = remask_install_fn(
            model_high,
            int(high_latent.get("marquee_prefix_steps") or 0),
            high_sigmas,
            tuple(z0_high_vid.shape),
            seam_min=high_latent.get("marquee_continue_seam"),
            release=high_latent.get("marquee_continue_release"),
        )

    model_high, tc_high = wrap_teacache_fn(remask_high or model_high, high_settings)
    model_high, clk_high = wrap_stepclock_fn(model_high, high_settings,
                                             label="SelfLift 高分",
                                             emit=lambda line: log("%s", line))
    guider_high = guider_fn(model_high, positive_high)
    try:
        out_samples = guider_high.sample(
            stage2_noise,
            stage2_samples,
            sampler,
            high_sigmas,
            denoise_mask=stage2_mask,
            callback=_callback_high,
            disable_pbar=False,
            seed=seed,
        )
    finally:
        remask_uninstall_fn(remask_high)
        close_stepclock_fn(clk_high)
        if note_stepclock_fn is not None:
            _clk_msg = note_stepclock_fn(clk_high, record_session=False)
            if _clk_msg:
                log("%s", _clk_msg)
        release_teacache_fn(tc_high)
        remask_high = None
        guider_high = None
        model_high = None

    note = "SelfLift %dx%d (%d步) → 3D Lift → %dx%d (%d步) · %s · tiles=%d" % (
        low_w, low_h, k, target_w, target_h, total_steps - k, kind, tiles)
    return out_samples, note
