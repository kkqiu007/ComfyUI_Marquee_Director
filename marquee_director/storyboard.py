"""Canonical storyboard parsing and per-shot planning."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from PIL import Image, ImageOps, ImageSequence

from .core.grid import (
    FPS,
    chain_length,
    guide_length_up,
    seconds_to_frames,
)

#: 单次生成的长度上限（秒）。H3 宣传口径是 15 秒，`core.grid.MAX_LENGTH` 换算过来
#: 是 362 帧 = 15.083 秒 —— 两者取小的这个 15.0 是**段长唯一**的硬边界：新增内容 +
#: 段首回放超过它就必须让路（多出来的内容进不了画面，见 :func:`shot_plan`）。
#: 这里保留 15.0 而不是 15.083：吸附到双时钟网格后两条都落在 396 帧，改数字只会
#: 让既有链子的缓存键漂一遍，拿不到任何收益。
MAX_GEN_SECONDS = 15.0

#: "内容真的少了"的最小可分辨单位 = 一帧。差不到一帧的 ``content_short_seconds`` 是
#: 17k+5 网格的 snap 余量（实测 14.38 秒 = 345.12 帧 → 落在 345 帧 = 14.375 秒，报告
#: 里就写着 0.005 秒），不是丢了台词。量内容的这把尺（:func:`shot_plan` 报的
#: ``content_short_seconds``）与叫停的那道闸（``director._oversize_guard``）**共用这一个
#: 数**：否则会出现"闸门说没超、报告却喊缺一帧"这种两边各自对得上、合起来对不上的口径。
CONTENT_SHORT_TOLERANCE = 1.0 / float(FPS)


def strip_fences(text):
    raw = str(text or "").strip()
    if not raw:
        return raw
    start = raw.find("{")
    return raw[start:] if start >= 0 else raw


def parse_asset(text, require_shots=True):
    raw = str(text or "").strip()
    if not raw:
        if require_shots:
            raise ValueError("分镜资产结果JSON为空。请连接 H3 剧本转换器或分镜拆解节点。")
        return {"duration": 0, "shots_info": []}
    raw = strip_fences(raw)
    start = raw.find("{")
    if start < 0:
        raise ValueError("分镜资产结果JSON没有 JSON 对象。")
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as exc:
        raise ValueError("分镜资产结果JSON无效：%s" % exc) from exc
    if not isinstance(data, dict):
        raise ValueError("分镜资产结果JSON必须是对象。")
    shots = data.get("shots_info") or []
    if require_shots and (not isinstance(shots, list) or not shots):
        raise ValueError("分镜资产结果JSON没有 shots_info；请先完成剧本拆解。")
    # ★ 2026-12-05（第 7 轮）：只检查"是不是非空列表**装得下**"不够 —— 上游把
    #   ``shots_info`` 写成 ``["S01", "S02"]``（或混进一个数字、写成字符串/字典）时这里
    #   放行，一路走到 ``segment_text`` / ``segment_images`` 的 ``shot.get(...)`` 才炸出
    #   ``AttributeError: 'str' object has no attribute 'get'``：那是几分钟准备之后的
    #   崩溃，报文里既没有段号也没有字段名，用户只能猜。字符串还会被逐字符迭代，
    #   于是"3 个镜头"变成"3 个字符的镜头"，交付一条谁也没要的片子。
    #   边界上就该说清"第几项、是什么类型、要什么"。
    if shots and not isinstance(shots, list):
        raise ValueError(
            "分镜资产结果JSON 的 shots_info 是 %s，不是数组 —— 它必须是"
            " [{\"shot\": …, \"duration\": …}, …]（没有分镜就留空）。"
            % type(shots).__name__)
    if isinstance(shots, list):
        bad = [(i, item) for i, item in enumerate(shots)
               if not isinstance(item, dict)]
        if bad:
            raise ValueError(
                "分镜资产结果JSON 的 shots_info 第 %s 项不是对象（是 %s）—— 每个镜头"
                "必须是一个对象，里面至少有 \"shot\"（提示词）与 \"duration\"（秒）。"
                % ("、".join(str(i + 1) for i, _ in bad[:5]),
                   type(bad[0][1]).__name__))
    return data


def names_from_payload(text):
    try:
        payload = json.loads(str(text or ""))
    except (TypeError, ValueError):
        return "", ""
    if not isinstance(payload, dict):
        return "", ""
    return (
        str(payload.get("session_name") or payload.get("session") or "").strip(),
        str(payload.get("script_name") or payload.get("project") or "").strip(),
    )


def session_name(data, fallback=""):
    name = str(fallback or "").strip()
    return name or str(data.get("session_name") or data.get("session") or "")


def script_name(data, fallback=""):
    name = str(fallback or "").strip()
    return name or str(data.get("script_name") or data.get("project")
                       or data.get("项目") or "")


def segment_text(asset, shot, include_global_prompt=True):
    prompt = str(shot.get("shot") or "").strip()
    if not prompt:
        raise ValueError("分镜 %s 没有 H3 提示词。" % (shot.get("id") or "?"))
    global_assets = asset.get("global") if isinstance(asset.get("global"), dict) else {}
    global_prompt = str(global_assets.get("global_prompt") or "").strip()
    if include_global_prompt and global_prompt and "overall_soundscape:" not in prompt.lower():
        prompt += "\n\n" + global_prompt
    try:
        seconds = float(shot.get("duration") or 0)
    except (TypeError, ValueError):
        seconds = 0.0
    if seconds <= 0:
        raise ValueError("分镜 %s 的时长无效。" % (shot.get("id") or "?"))
    return prompt, seconds


def load_script_image(path, label):
    path = os.path.abspath(str(path or "").strip())
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError("%s 的参考图不存在：%s" % (label, path))
    # with 保证文件句柄关闭：一段剧本可能引用几十张参考图，靠 GC 回收会让
    # Windows 在后续清理/覆盖同一路径时碰到共享冲突（PermissionError）。
    with Image.open(path) as image:
        frames = []
        for frame in ImageSequence.Iterator(image):
            rgb = ImageOps.exif_transpose(frame).convert("RGB")
            frames.append(torch.from_numpy(np.asarray(rgb).astype(np.float32) / 255.0)[None, ...])
    if not frames:
        raise RuntimeError("无法解码 %s 的参考图：%s" % (label, path))
    return torch.cat(frames, dim=0)


def segment_images(asset, shot, ref_images_override=None):
    if ref_images_override is not None:
        return list(ref_images_override)
    images = []
    image_paths = shot.get("image_paths")
    if image_paths:
        for path in image_paths:
            tensor = load_script_image(path, "local shot ref")
            if tensor is not None:
                images.append(tensor)
        return images

    global_assets = asset.get("global") if isinstance(asset.get("global"), dict) else {}
    by_kind = {}
    for kind in ("roles", "prop", "scene"):
        by_kind[kind] = {
            int(item.get("id")): item
            for item in (global_assets.get(kind) or [])
            if isinstance(item, dict) and str(item.get("id", "")).strip().lstrip("-").isdigit()
        }
    appear = shot.get("appear") if isinstance(shot.get("appear"), dict) else {}
    for kind in ("roles", "prop", "scene"):
        for raw_id in appear.get(kind) or []:
            try:
                item = by_kind[kind].get(int(raw_id))
            except (TypeError, ValueError):
                item = None
            if not item:
                continue
            tensor = load_script_image(
                item.get("bing_image_path") or item.get("image_path"),
                "%s %s" % (kind, item.get("name") or raw_id))
            if tensor is not None:
                images.append(tensor)
    return images


def resolve_segment(asset, shot, include_global_prompt=True, ref_images_override=None):
    prompt, seconds = segment_text(asset, shot, include_global_prompt)
    images = segment_images(asset, shot, ref_images_override)
    return prompt, seconds, images


def images_autogrow(images):
    if not images:
        return None
    return {"image_%d" % i: tensor for i, tensor in enumerate(images)}


def safe_handoff(seconds, requested, is_last):
    if is_last:
        return 0.0
    requested = max(0.0, float(requested))
    length = chain_length(seconds_to_frames(seconds))
    handoff = guide_length_up(seconds_to_frames(requested))
    return requested if handoff < length else 0.0


def shot_windows(shot, index, total, default):
    if isinstance(shot, dict) and shot.get("hard_cut"):
        return 0.0, 0.0
    default = max(0.0, float(default or 0.0))

    def read(key):
        if not isinstance(shot, dict):
            return None
        raw = shot.get(key)
        if raw is None:
            return None
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return None

    replay = read("replay_in")
    tail = read("tail_out")
    if replay is None and tail is None:
        legacy = read("handoff_seconds")
        if legacy is not None and legacy > 0:
            replay = legacy
    if replay is None:
        replay = 0.0 if index == 0 else default
    if tail is None:
        tail = 0.0 if index >= total - 1 else default
    return max(0.0, replay), max(0.0, tail)


def segment_frames(seconds, handoff_seconds):
    length = chain_length(seconds_to_frames(seconds))
    handoff = guide_length_up(seconds_to_frames(handoff_seconds))
    if handoff >= length:
        raise ValueError(
            "handoff_seconds (%.2fs -> %d frames) must be shorter than the segment "
            "itself (%.2fs -> %d frames), or the next segment would be nothing but "
            "replay." % (handoff_seconds, handoff, seconds, length))
    return length, handoff


def gen_limit():
    """本包生效的段长上限（秒）。**唯一口径**：``shot_plan`` 的闸门与
    ``director._oversize_guard`` 的叫停判据都读这里 —— 否则"压到 12 秒"和
    "按 12 秒叫停"会变成两个数（本包的老坑）。

    只许压低：放宽会越过模型自己的生成长度上限，那是会静默丢内容的。
    """
    limit = MAX_GEN_SECONDS
    raw = str(os.environ.get("MARQUEE_MAX_GEN_SECONDS", "") or "").strip()
    if raw:
        try:
            env_limit = float(raw)
        except (TypeError, ValueError):
            env_limit = 0.0
        if 0.0 < env_limit < MAX_GEN_SECONDS:
            limit = env_limit
    return limit


def shot_plan(seconds, replay_in=0.0, tail_out=0.0, duration_is_new_content=True):
    """把一个镜头算成 17k+5 / 双时钟上的段计划。

    ``content_short_seconds`` > 0 表示剧本要的新增内容**装不进单次生成上限**。
    ★ 2026-12-12：本函数是**尺子，不是刀** —— 上限那一格仍然把 ``gen_seconds`` 压在
      ``gen_limit()`` 以内并如实报出缺口，但**没有任何人再拿它去截断或拆段**：
      缺口由 ``director._oversize_guard`` 读，超上限的镜直接中断报错，请作者改剧本
      或改 ``MARQUEE_MAX_GEN_SECONDS``。段界是分镜本身，节点无权重排。
      一帧以内的缺口算网格余量，不算丢内容：:data:`CONTENT_SHORT_TOLERANCE`。
    """
    length = chain_length(seconds_to_frames(seconds))
    replay = safe_handoff(seconds, replay_in, False)
    replay_frames = guide_length_up(seconds_to_frames(replay)) if replay else 0
    if replay_frames:
        replay = replay_frames / float(FPS)

    tail = safe_handoff(seconds, tail_out, False) if tail_out else 0.0
    tail_frames = guide_length_up(seconds_to_frames(tail)) if tail else 0
    if tail_frames:
        tail = tail_frames / float(FPS)
    if tail_frames >= length:
        tail, tail_frames = 0.0, 0

    gen_seconds = float(seconds)
    capped = False
    # ★ 第 8 轮：段长上限**可以往下压**（``MARQUEE_MAX_GEN_SECONDS``，默认仍是 15.0）。
    #   开这个口子的理由在现场：同一条链 192 帧一段 7.2 分钟、345 帧一段 82 分钟 ——
    #   在权重装不进物理内存的机器上，段长不是时间的线性项，而是「要不要开始换页」
    #   的开关。★ 2026-12-12：压低之后的出口是**报错停下**（``_oversize_guard``），
    #   不再是"替你拆成两段" —— 段数是分镜本身，节点无权重排；要短就自己改剧本。
    #   只许压低：放宽会越过模型自己的生成长度上限，那是会静默丢内容的（见上面
    #   ``content_short_seconds`` 那条判决）。
    limit = gen_limit()
    # ★ 第 8 轮开的口子（``MARQUEE_MAX_GEN_SECONDS``）；第 12 轮（12-11）把那段读数
    #   抽成 :func:`gen_limit`，因为叫停闸（``director._oversize_guard``）必须读同一个
    #   数 —— "压到 12 秒"与"按 12 秒叫停"若是两份口径，报告就会一边喊超一边放行。
    #   闸门对**每一段**都要成立，第一段也不例外：段首没有回放，``replay`` 是 0，
    #   早先写成 ``if duration_is_new_content and replay`` 让第一段完全绕开上限——
    #   把上限压到 10 秒后日志仍打 ``segment 1: 294 frames (12.25s)``，偏偏第一段是
    #   整条链里最长最贵的那一段。
    if duration_is_new_content:
        wanted = gen_seconds + float(replay)
        capped = wanted > limit
        gen_seconds = min(wanted, limit)
    else:
        # ★ 第 12 轮（12-11）补的洞：``duration_is_new_content=False`` 时 duration 直接
        #   就是**生成长度**，上面那条早先没有 else，于是老口径的链子**完全绕开闸门**——
        #   实测 env=12 下 legacy 段照样给 14.38 秒 / 345 帧，正是掉进换页档的那一档。
        #   段长上限存在的理由是"别让一段掉进 paged 区"，跟时长字段按哪种口径解释无关。
        #   默认 15.0 时这条 else 与旧行为逐比特一致（min(15.0, 15.0)），只有压低才见效。
        capped = gen_seconds > limit
        gen_seconds = min(gen_seconds, limit)
    requested = seconds_to_frames(gen_seconds)
    frames = chain_length(requested)
    new_frames = max(0, frames - replay_frames)
    # ★ 剧本要的新增内容到底有没有全进画面（F15）。
    #   ``duration_is_new_content`` 关掉时 duration 是**生成**长度，新增 = duration
    #   - 回放；开着时新增 = duration。两种口径都得减掉回放才知道缺了多少。
    expected_new = float(seconds) - (0.0 if duration_is_new_content else replay)
    return {
        "replay_in": replay,
        "replay_frames": replay_frames,
        "tail_out": tail,
        "tail_frames": tail_frames,
        "handoff": replay,
        "handoff_frames": replay_frames,
        "handoff_raised": bool(replay_frames) and abs(
            replay - float(replay_in or 0.0)) > 0.001,
        "gen_seconds": gen_seconds,
        # 本段实际生效的段长上限（秒）：默认 15.0，被 MARQUEE_MAX_GEN_SECONDS 压低时
        # 是压后的值。报告用它，不再印模块常量，否则改了环境变量日志还在说 15 秒。
        "gen_limit": limit,
        "requested_frames": requested,
        "frames": frames,
        "new_frames": new_frames,
        "new_seconds": new_frames / float(FPS),
        # gen_capped：15 秒上限这一刀有没有砍到本段；content_short_seconds：砍掉之后
        # 剧本要的新增内容还差多少**没进画面**。报告据此出声（见 director._plan_warnings）。
        "gen_capped": capped,
        "content_short_seconds": round(
            max(0.0, expected_new - new_frames / float(FPS)), 3),
    }


def prepared_segment(prompt, images, plan):
    return {
        "prompt": prompt,
        "seconds": plan["gen_seconds"],
        "length": plan["frames"],
        "handoff": plan["tail_frames"],
        "seed": 0,
        "images": list(images or []),
        "videos": [],
        "video_audios": [],
        "audios": [],
    }
