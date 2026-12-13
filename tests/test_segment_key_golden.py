# -*- coding: utf-8 -*-
"""``session.segment_key`` 的金标准测试：把缓存键的**字节**钉死。

为什么必须有这份测试
--------------------
段缓存键是本包最危险的代码。它今天的形态是一串**刻意条件式**的并入规则（等于默认值
就不进键、没接功能就不进键），目的只有一个 —— 升级后既有会话不因为"多了一个功能"而
整片重烧。改错它的后果分两种，且都**不会报错**：

* 少并一个键 → 改了参数却判定"未变" → **静默复用旧像素**，成片与设置不符；
* 多并一个键 → 所有既有会话的段全部 miss → 用户为一行配置烧掉四十分钟显卡。

把 ``settings`` 换成 typed dataclass、把 ``isinstance(x, dict)`` 换成协议判断、给
payload 加一个字段 —— 任何一步都可能悄悄改掉其中一个分支。所以：

1. ``golden_segment_key.json`` 钉住每组输入的 20 位十六进制摘要，重构前后逐字节相同；
2. ``MUST_EQUAL`` / ``MUST_DIFF`` 把**键语义本身**写成配对断言。

两者缺一不可：只改 payload 形态时配对仍全绿（两边一起变），是金标准抓住它；只改语义
而不慎时，金标准的 diff 会逼着你解释"这会让多少既有段重渲"。

跑法
----
    python tests/test_segment_key_golden.py            # 校验金标准 + 键语义配对
    python tests/test_segment_key_golden.py --record   # 重新生成金标准

``--record`` 只在**你确认键语义本就该变**时才跑，且跑完必须逐处解释 diff。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch                                                      # noqa: E402
from marquee_director import session                              # noqa: E402

GOLDEN_PATH = os.path.join(HERE, "golden_segment_key.json")
PREV = "aaaaaaaaaaaaaaaaaaaa"        # 任意的"上一段键"，只为走 previous_key 分支
HAND = 39                            # 锚点帧数（nodes._segment_from_widgets 给的是 int）


# ── 替身：只需要满足 session 里那几个 digest 读的属性形状 ──────────────────
class _Model:
    """像 ModelPatcher：有 ``model`` 与 ``patches``。"""

    def __init__(self, name="MiniMaxH3", patches=None):
        self.model = type(name, (), {})()
        self.patches = patches or {}


class _Sampler:
    def __init__(self, qualname="sample_euler", extra=None):
        self.sampler_function = type(qualname, (), {
            "__qualname__": qualname, "__module__": "comfy.sample"})()
        self.extra_options = extra or {}


def _sigmas(*vals):
    return torch.tensor([[v] for v in vals], dtype=torch.float32)


def _audio(n=64, rate=24000):
    return {"waveform": torch.zeros(1, 2, n, dtype=torch.float32), "sample_rate": rate}


def _base_settings(**over):
    """``H3ChainSettings.execute`` 今天真实下发的 17 键载荷。"""
    s = {
        "model": _Model(), "clip": object(), "vae": object(), "audio_vae": object(),
        "sampler": _Sampler(), "sigmas": _sigmas(1.0, 0.8, 0.5),
        "width": 512, "height": 896, "seed": 4242,
        "session_name": "曹贼的性价比", "ref_image_size": "match", "script_name": "caozei",
        "handoff_mode": "latent", "drift_arrest": 0.0, "seam_redraw": 0.10,
        "seam_remask": False, "teacache_thresh": 0.0,
    }
    s.update(over)
    return s


def _segment(**over):
    seg = {
        "prompt": "  段落提示词 <Picture 1> <Video 1> <Audio 1>  ",
        "length": 192, "resolved_seed": 4242,
        "images": [torch.zeros(1, 3, 1, 8, 8)],
        "videos": [(0, torch.zeros(1, 3, 2, 8, 8))],
        "video_audios": [(0, _audio(32))],
        "audios": [_audio(64)],
    }
    seg.update(over)
    return seg


def _refine(**over):
    r = {"sigmas": _sigmas(0.5, 0.3), "model": None, "passes": 1, "sampler": None,
         "seed_mode": "跟随一采", "seed": 0, "clear_vram": False}
    r.update(over)
    return r


def _face(**over):
    f = {
        "sigmas": _sigmas(0.4, 0.2), "detector": "yolo", "confidence": 0.35,
        "select": "largest", "crop_factor": 1.6, "canvas_mode": "auto",
        "canvas_width": 512, "canvas_height": 512, "sampler": "euler",
        "seed_mode": "跟随一采", "paste_region": "face", "feather": 24,
        "blend": 0.85, "seam_fade": 0.5, "mask_dilation": 16, "colour_match": 1.0,
        "quality_check": True, "max_attempts": 2, "identity_floor": 0.72,
        "detail_floor": 0.92, "stability_floor": 0.55, "adaptive_denoise": True,
        "strength_small_face": 0.35, "strength_large_face": 0.55,
        "face_px_small": 192, "face_px_large": 512,
    }
    f.update(over)
    return f


def cases():
    """每个键名对应一条可核对的键语义；输入矩阵覆盖全部条件并入分支。"""
    two = [torch.zeros(1, 3, 1, 8, 8), torch.ones(1, 3, 1, 8, 8)]
    return {
        # ── 15 个必进键（KEY-01） ──
        "seg1_no_prev": (_base_settings(), _segment(), HAND, None),
        "seg2_base": (_base_settings(), _segment(), HAND, PREV),
        "prompt_other_text": (_base_settings(), _segment(prompt="另一段完全不同的提示词"),
                              HAND, PREV),
        "prompt_trimmed_equiv": (_base_settings(),
                                 _segment(prompt="段落提示词 <Picture 1> <Video 1> <Audio 1>"),
                                 HAND, PREV),
        "length_192_vs_243": (_base_settings(), _segment(length=243), HAND, PREV),
        "handoff_39_vs_22": (_base_settings(), _segment(), 22, PREV),
        "handoff_zero": (_base_settings(), _segment(), 0, PREV),
        "resolved_seed": (_base_settings(), _segment(resolved_seed=99), HAND, PREV),
        "global_seed_ignored": (_base_settings(seed=7), _segment(), HAND, PREV),
        "width_512_vs_448": (_base_settings(width=448), _segment(), HAND, PREV),
        "ref_image_size_scale": (_base_settings(ref_image_size="scale"),
                                 _segment(), HAND, PREV),
        "sigmas_content": (_base_settings(sigmas=_sigmas(1.0, 0.8, 0.4)),
                           _segment(), HAND, PREV),
        "sampler_impl": (_base_settings(sampler=_Sampler("sample_dpm_2")),
                         _segment(), HAND, PREV),
        "sampler_extra_options": (_base_settings(sampler=_Sampler(extra={"k": 2})),
                                  _segment(), HAND, PREV),
        "model_patch_strength": (_base_settings(
            model=_Model(patches={"lora": [(0.8, None, "a")]})),
            _segment(), HAND, PREV),
        # 不进键的 settings 项（clip / vae / audio_vae / session_name / script_name /
        # unload_every / handoff_remask 缺省）—— 换掉它们键必须保持不变
        "clip_vae_swapped": (_base_settings(clip=object(), vae=object(),
                                           audio_vae=object()),
                             _segment(), HAND, PREV),
        "session_renamed": (_base_settings(session_name="另一个会话",
                                          script_name="other"),
                            _segment(), HAND, PREV),
        # ── 参考图 / 视频 / 音频的张量摘要（KEY-06、KEY-08） ──
        "image_content": (_base_settings(), _segment(images=[torch.ones(1, 3, 1, 8, 8)]),
                          HAND, PREV),
        "image_tail_only": (_base_settings(),
                            _segment(images=[torch.cat([torch.zeros(1, 3, 1, 4, 8),
                                                        torch.ones(1, 3, 1, 4, 8)])]),
                            HAND, PREV),
        "images_both": (_base_settings(), _segment(images=two), HAND, PREV),
        "images_swapped": (_base_settings(), _segment(images=two[::-1]), HAND, PREV),
        "video_index_only": (_base_settings(),
                             _segment(videos=[(3, torch.zeros(1, 3, 2, 8, 8))]),
                             HAND, PREV),
        "video_content": (_base_settings(),
                          _segment(videos=[(0, torch.ones(1, 3, 2, 8, 8))]),
                          HAND, PREV),
        "audio_content": (_base_settings(), _segment(audios=[_audio(64, 16000)]),
                          HAND, PREV),
        "video_audio_content": (_base_settings(),
                                _segment(video_audios=[(0, _audio(32, 16000))]),
                                HAND, PREV),
        # ── 刻意"等于默认就不并入"（升级不重烧） ──
        "seam_redraw_nonzero": (_base_settings(seam_redraw=0.30),
                                _segment(), HAND, PREV),
        "seam_redraw_legacy_name": (_base_settings(seam_min_mask=0.30, seam_redraw=None),
                                    _segment(), HAND, PREV),
        "seam_redraw_zero": (_base_settings(seam_redraw=0.0),
                             _segment(), HAND, PREV),
        "teacache_on": (_base_settings(teacache_thresh=0.25), _segment(), HAND, PREV),
        "drift_arrest_on": (_base_settings(drift_arrest=0.5), _segment(), HAND, PREV),
        "drift_arrest_5dp": (_base_settings(drift_arrest=0.50001),
                             _segment(), HAND, PREV),
        "drift_arrest_first_seg": (_base_settings(drift_arrest=0.5), _segment(),
                                   HAND, None),
        "seam_remask_on": (_base_settings(seam_remask=True), _segment(), HAND, PREV),
        "seam_remask_first_seg": (_base_settings(seam_remask=True), _segment(),
                                  HAND, None),
        "handoff_mode_first_seg": (_base_settings(handoff_mode="pixel"), _segment(),
                                   HAND, None),
        "handoff_remask_present": (_base_settings(handoff_remask=True), _segment(),
                                   HAND, PREV),
        # ── 二采精修（SEAM-04、KEY-11） ──
        "refine_no_sigmas": (_base_settings(refine=_refine(sigmas=None)),
                             _segment(), HAND, PREV),
        "refine_wired": (_base_settings(refine=_refine()), _segment(), HAND, PREV),
        "refine_clear_vram": (_base_settings(refine=_refine(clear_vram=True)),
                              _segment(), HAND, PREV),
        "refine_passes_2": (_base_settings(refine=_refine(passes=2)),
                            _segment(), HAND, PREV),
        "refine_own_model": (_base_settings(refine=_refine(model=_Model("RefineUNet"))),
                             _segment(), HAND, PREV),
        "refine_named_sampler": (_base_settings(refine=_refine(sampler="euler")),
                                 _segment(), HAND, PREV),
        "refine_seed_mode": (_base_settings(refine=_refine(seed_mode="独立", seed=11)),
                             _segment(), HAND, PREV),
        # ── 修脸（26 个参数全进键） ──
        "face_wired": (_base_settings(face_refine=_face()), _segment(), HAND, PREV),
        "face_no_sigmas": (_base_settings(face_refine=_face(sigmas=None)),
                           _segment(), HAND, PREV),
        "face_strength_changed": (_base_settings(face_refine=_face(strength_small_face=0.9)),
                                  _segment(), HAND, PREV),
        "face_detector_changed": (_base_settings(face_refine=_face(detector="other")),
                                  _segment(), HAND, PREV),
        "face_qc_floor_changed": (_base_settings(face_refine=_face(identity_floor=0.4)),
                                  _segment(), HAND, PREV),
        "face_canvas_changed": (_base_settings(face_refine=_face(canvas_width=768)),
                                _segment(), HAND, PREV),
        "both_refine_and_face": (_base_settings(refine=_refine(), face_refine=_face()),
                                 _segment(), HAND, PREV),
        # 首段（无 previous_key）：只有**消费锚点**的参数被豁免。refine / face /
        # seam_redraw 改的是本段自己的像素，与有没有锚点无关，所以照样进键 ——
        # 这条不对称是代码里的有意分支，不是遗漏。
        "first_seg_anchor_params": (
            _base_settings(drift_arrest=0.5, seam_remask=True, handoff_mode="pixel"),
            _segment(), HAND, None),
        "first_seg_refine": (_base_settings(refine=_refine()), _segment(), HAND, None),
        "first_seg_seam_redraw": (_base_settings(seam_redraw=0.30), _segment(),
                                  HAND, None),
        "first_seg_face": (_base_settings(face_refine=_face()), _segment(), HAND, None),
    }


# 语义配对：把"为什么不进键"写成断言，而不是靠人读注释。
MUST_EQUAL = {
    "提示词首尾空白不是渲染差异（KEY-01 的 strip）":
        ("seg2_base", "prompt_trimmed_equiv"),
    "clear_vram 不是渲染差异（KEY-11）": ("refine_wired", "refine_clear_vram"),
    "drift_arrest 四位取整吸收浮点噪声": ("drift_arrest_on", "drift_arrest_5dp"),
    "视频索引只是元数据，张量相同不重渲（KEY-04）": ("seg2_base", "video_index_only"),
    "clip / vae / audio_vae 不参与出片，不进键（KEY-01）": ("seg2_base", "clip_vae_swapped"),
    "会话名与脚本名不进键，改名不重渲（KEY-01）": ("seg2_base", "session_renamed"),
    "未接噪声表时 refine 整块不进键": ("seg2_base", "refine_no_sigmas"),
    "未接噪声表时 face 整块不进键": ("seg2_base", "face_no_sigmas"),
    "段 1 不消费锚点 ⇒ 锚点参数全不进键（开关同时打开）":
        ("seg1_no_prev", "first_seg_anchor_params"),
    "段 1 的 handoff_mode 不进键（KEY-01 注释里那条豁免）":
        ("seg1_no_prev", "handoff_mode_first_seg"),
    "段 1 的 seam_remask 不进键（首段没有锚点）":
        ("seg1_no_prev", "seam_remask_first_seg"),
    "段 1 的 drift_arrest 不进键": ("seg1_no_prev", "drift_arrest_first_seg"),
    "全局 seed 不参与：只有 resolved_seed 进键（KEY-02）": ("seg2_base", "global_seed_ignored"),
    "旧键名 seam_min_mask 与 seam_redraw 归一到同一项（KEY-03）":
        ("seam_redraw_nonzero", "seam_redraw_legacy_name"),
}

MUST_DIFF = {
    "上一段键变了必须连带失效（KEY-01 的 prev）": ("seg2_base", "seg1_no_prev"),
    "锚点帧数变了必须变键（SEAM-01）": ("seg2_base", "handoff_39_vs_22"),
    "本段交不交尾必须区分（SEAM-02 首段边界）": ("seg2_base", "handoff_zero"),
    "参考图换脸必须变键（KEY-06）": ("seg2_base", "image_content"),
    "参考图槽位对调必须变键（KEY-06 的 ordinal）": ("images_both", "images_swapped"),
    "只改像素后半段也要发现（KEY-06 禁 hash()）": ("seg2_base", "image_tail_only"),
    "接一张 vs 接两张参考图必须不同": ("seg2_base", "images_both"),
    "配音换了必须变键（KEY-08）": ("seg2_base", "audio_content"),
    "视频自带音轨换了必须变键（KEY-08）": ("seg2_base", "video_audio_content"),
    "采样器实现换了必须变键（KEY-07）": ("seg2_base", "sampler_impl"),
    "自定义采样参数换了必须变键": ("seg2_base", "sampler_extra_options"),
    "噪声表换了必须变键（KEY-07）": ("seg2_base", "sigmas_content"),
    "LoRA 强度换了必须变键（KEY-07）": ("seg2_base", "model_patch_strength"),
    "分辨率变了必须变键": ("seg2_base", "width_512_vs_448"),
    "参考图画布策略换了必须变键": ("seg2_base", "ref_image_size_scale"),
    "逐段种子独立后 resolved_seed 必须进键（KEY-02）": ("seg2_base", "resolved_seed"),
    "提示词正文变了必须变键": ("seg2_base", "prompt_other_text"),
    "段长变了必须变键": ("seg2_base", "length_192_vs_243"),
    "接了 refine 必须进键（SEAM-04）": ("seg2_base", "refine_wired"),
    "二采轮数必须进键": ("refine_wired", "refine_passes_2"),
    "二采换了模型必须进键": ("refine_wired", "refine_own_model"),
    "二采采样器名进键（对象 repr 带地址会永不命中）":
        ("refine_wired", "refine_named_sampler"),
    "二采种子模式与种子必须进键": ("refine_wired", "refine_seed_mode"),
    "接了修脸必须进键": ("seg2_base", "face_wired"),
    "首段接了 refine 照样进键（改的是本段像素）":
        ("seg1_no_prev", "first_seg_refine"),
    "首段接了修脸照样进键": ("seg1_no_prev", "first_seg_face"),
    "首段调过 seam_redraw 照样进键（不受 previous_key 豁免）":
        ("seg1_no_prev", "first_seg_seam_redraw"),
    "改修脸强度必须变键，否则静默复用旧像素": ("face_wired", "face_strength_changed"),
    "改质检判据必须变键": ("face_wired", "face_qc_floor_changed"),
    "换人脸检测器必须变键": ("face_wired", "face_detector_changed"),
    "修脸画布尺寸必须进键": ("face_wired", "face_canvas_changed"),
    "调过 seam_redraw 必须变键": ("seg2_base", "seam_redraw_nonzero"),
    "seam_redraw 归零（完全不重绘）与默认值必须区分":
        ("seam_redraw_nonzero", "seam_redraw_zero"),
    "TeaCache 开了必须变键（改的是成片本身）": ("seg2_base", "teacache_on"),
    "打开逐 step 重绘掩码必须变键（SEAM-06）": ("seg2_base", "seam_remask_on"),
    "开 handoff_remask 这个键就必须存在": ("seg2_base", "handoff_remask_present"),
}

def compute():
    c = cases()
    out = {}
    for name, (settings, segment, handoff, prev) in sorted(c.items()):
        out[name] = session.segment_key(settings, segment, handoff, prev)
    # 渲染身份（KEY-05）：RENDER_PIPELINE_ID 一旦置值，全链路键必须变 —— 这是
    # "改渲染流程但不改任何参数"时唯一的重渲开关，必须验证它真的接上了。
    old = session.RENDER_PIPELINE_ID
    try:
        session.RENDER_PIPELINE_ID = "h3_render_probe"
        out["pipe_bumped"] = session.segment_key(*c["seg2_base"])
    finally:
        session.RENDER_PIPELINE_ID = old
    return out


def determinism_errs():
    """同一输入算两遍必须同值。

    拦的是这一类回归：payload 里混进了带内存地址的 repr（对象、未摘要的采样器）
    —— 那样缓存**永远不命中**，用户看到的是"每次运行全片重烧"。
    """
    errs = []
    once = cases()
    again = cases()          # 第二遍是**新建的张量与替身对象**
    for name in sorted(once):
        a = session.segment_key(*once[name])
        b = session.segment_key(*again[name])
        if a != b:
            errs.append("等价输入（新建对象）不同值：%s → %s / %s" % (name, a, b))
    return errs


def _check_pairs(got, errs):
    for why, (a, b) in sorted(MUST_EQUAL.items()):
        if a not in got or b not in got:
            errs.append("配对缺失：%s（%s / %s）" % (why, a, b))
        elif got[a] != got[b]:
            errs.append("应当相同却不同：%s\n      %s=%s  vs  %s=%s"
                        % (why, a, got[a], b, got[b]))
    for why, (a, b) in sorted(MUST_DIFF.items()):
        if a not in got or b not in got:
            errs.append("配对缺失：%s（%s / %s）" % (why, a, b))
        elif got[a] == got[b]:
            errs.append("应当不同却相同（**静默复用旧像素**）：%s —— %s/%s 都是 %s"
                        % (why, a, b, got[a]))


def compare(want, got):
    """金标准比对 —— 抽成函数是为了能被下面的 selftest 反向验证。"""
    return [(k, want.get(k), got.get(k))
            for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)]


def selftest(got):
    """确认**裁判本身**是坏的就会响。

    金标准测试最大的失效模式不是键变，而是比对写错（拿错字段、比了同一个对象、
    异常被吞）—— 那样它会永远绿。这里人为制造三处破坏，要求都能被抓到。
    """
    errs = []
    flipped = dict(got)
    k = sorted(flipped)[0]
    flipped[k] = "0" * 20
    if not compare(got, flipped):
        errs.append("篡改一组摘要，compare() 却没报差异")
    if compare(got, dict(got)):
        errs.append("相同输入 compare() 却报差异")
    missing = dict(got)
    missing.pop(k)
    if not compare(got, missing):
        errs.append("少了一组输入，compare() 却没报差异")
    broken = dict(got)
    broken["refine_clear_vram"] = broken["refine_wired"] + "0"   # 破坏一条等价断言
    caught = []
    _check_pairs(broken, caught)
    if not caught:
        errs.append("破坏 MUST_EQUAL 后 _check_pairs() 没有报错")
    return errs


if __name__ == "__main__":
    got = compute()
    if "--record" in sys.argv:
        with open(GOLDEN_PATH, "w", encoding="utf-8") as fh:
            json.dump(got, fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
        print("已记录 %d 组金标准 → %s" % (len(got), GOLDEN_PATH))
        for k, v in sorted(got.items()):
            print("  %-32s %s" % (k, v))
        sys.exit(0)

    if not os.path.exists(GOLDEN_PATH):
        print("缺 %s —— 先跑 --record" % GOLDEN_PATH)
        sys.exit(1)
    want = json.load(open(GOLDEN_PATH, encoding="utf-8"))
    errs = []
    diff = compare(want, got)
    if diff:
        errs.append("缓存键与金标准不一致（%d 处）—— 先解释每一处为什么会变、"
                    "会让多少既有段重渲，再跑 --record：" % len(diff))
        for k, a, b in diff:
            errs.append("  %-32s golden=%s now=%s" % (k, a, b))
    _check_pairs(got, errs)
    errs.extend(determinism_errs())
    errs.extend(selftest(got))
    if got.get("pipe_bumped") == got.get("seg2_base"):
        errs.append("RENDER_PIPELINE_ID 没接进 payload（KEY-05 的重渲开关失效）")
    if errs:
        print("FAIL：")
        for e in errs:
            print("  - " + e)
        sys.exit(1)
    print("PASS：%d 组输入的段缓存键与金标准逐字节一致；"
          "%d 组等价 / %d 组差异 / %d 组确定性断言全部成立。"
          % (len(got), len(MUST_EQUAL), len(MUST_DIFF), len(cases())))
