"""Dialogue mastering for H3 segments and the joined soundtrack.

Where the level is lost -- and where it is not
----------------------------------------------
It is the model, not the node chain. Measured directly: a raw segment written by
this build (``曹贼的性价比_v18_en_v12/seg_01.mp4``) decodes at

    integrated loudness   -21.0 LUFS     LRA 5.9 LU     true peak +0.3 dBFS
    the single loudest instant    t = 0.306-0.330 s    (0.19% of all samples)
    spectrum of that instant      81% of its energy below 150 Hz
    spectrum of the dialogue      73% of its energy at 600-1200 Hz
    dialogue RMS / peak RMS       -20.6 dB
    same take's float-PCM sidecar -20.6 LUFS   (the copy the join reads)

and ``engine.py`` hands the VAE decode straight to ``save_clip``: the only
amplitude operation anywhere in ``marquee_director`` outside this file is none.
So the model emits a **loud, transient low-frequency component** that sits well
above the dialogue, and the segment is not "quiet" on a peak meter -- the
headroom is simply spent on it before the first line of dialogue.

That low end is **content, not an artifact.** This module used to call it a
"front-loaded sub-bass thump" and high-passed it away at 90 Hz. Both halves of
that were wrong, and the second one was audible:

* *Front-loaded* was wrong. Measured on a raw segment, the 20-150 Hz band runs
  15 dB above the 600 Hz-3 kHz band at t ~ 0.3 s, t ~ 3 s **and** t ~ 5 s, then
  falls below -60 dB once the music ducks out from under the dialogue. It is
  transient throughout, not one thump at the start.
* *Artifact* was wrong. The workflow's own prompt asks for it -- the
  ``overall_soundscape`` line requests "the muffled thud of a boot on the door
  panel and the echo of the panel slamming into the wall", and
  ``non_diegetic_music`` requests "a single low, sustained Peking-opera
  percussion and strings bed". Deleting it deletes the sound design, and the
  segment comes back sounding weightless.

Measured cost of the old 90 Hz corner, on that same raw segment: the chain took
the share of energy below 150 Hz from **43.5% to 10.5%**, and the high-pass
alone accounted for 2.1 dB of the 6.2 dB lost. Dropping the corner to 40 Hz
gives 2.1 dB of it back with **no** change to loudness, true peak or crest
factor -- the ceiling limiter simply does the work instead. See
``HIGHPASS_HZ``.

What is *not* fixed here: the voice itself is thin at the source. Measured with
the low band empty (t > 7 s, music ducked), the model's dialogue holds 42% of
its energy at 150-600 Hz where a real film's dialogue holds 67%, and 2.8x the
reference's share at 1.2-6 kHz. Its 80-150 Hz band is 0.03% -- the vocoder
produces essentially no voice energy below 150 Hz, so there is nothing for a
high-pass to preserve and nothing for a gain stage to restore. Fixing that
means EQ, which is a design decision and not a parameter tweak.

That is why no amount of gain fixes the level. Turning the whole segment up hits
the ceiling on the low end; ComfyUI's own ``vae_decode_audio`` does not help: its
normaliser is a *safety* attenuator (``std[std < 1.0] = 1.0``, so it can only
ever divide down, and only when ``5*std > 1``), and H3's decode has std
0.019-0.052, so it never fires at all.

The delivery benchmark is a real film release (47 min, HEVC,
three stereo tracks). Its three audio tracks measure:

    a:0  eac3  "DDP 2.0"         -22.5 LUFS   LRA  8.6 LU   peak  -4.8 dBFS
    a:1  aac   "AAC 2.0 HIFI"    -12.6 LUFS   LRA 15.0 LU   peak  +0.6 dBFS
    a:2  aac   "AAC 2.0"         -14.6 LUFS   LRA 15.1 LU   peak  -0.5 dBFS

(The two loud mixes are a:1 and a:2; an earlier note in this file attributed
-12.6 to a:0, which is the quiet DDP track. The numbers were right, the labels
were swapped.) The loud mixes sit ~1.4 LU above the -14 platform figure and
just under 0 dBFS, which is what the constants below encode: a loudness target
a little above -14, and a lossy master near 0 dBFS true peak being normal rather
than something to avoid.

The chain, in order
-------------------
1. **High-pass at 40 Hz.** Removes DC and sub-audio rumble only. It used to be
   90 Hz, on the mistaken belief that the low end was an artifact -- see above.
   Second order on purpose: a 4th-order Butterworth has enough step overshoot to
   push the true peak *up* (+1.1 dBTP measured), which is the opposite of
   helpful.
2. **Spectral shaping** -- a low shelf, a dip and a high shelf, all sized from a
   measured gap against a real film mix. This stage did not exist until
   2026-09-23: the chain was spectrally *neutral* (before/after differ by under
   2 dB in every 1/3-octave band), so the tone was whatever the model produced,
   and the model produces a voice that is thin and boxy. See ``shape``.
3. **Pre-limiter at -9.1 dBFS.** Tames the low-frequency transients so the gain
   in step 4 has somewhere to go, without applying the old -14 dBFS threshold
   that audibly pumped the dialogue. The delivery ceiling limiter below still
   handles the final true-peak constraint. This pre-stage is deliberately mild:
   it is a headroom aid, not a second audible mastering stage.
4. **Loudness normalisation** to ``TARGET_LUFS`` by *linear* gain, computed from
   an ITU-R BS.1770-4 integrated measurement. Linear, not the gated dynamic mode,
   because time-varying gain pumps on continuous dialogue.
4. **Gain/ceiling iteration.** Measure, apply the linear gain the target asks
   for, then let a limiter at ``CEILING_DBTP`` take back whatever that gain
   pushed past the ceiling, and repeat. This is the step that makes the target
   reachable at all. The material arrives with a ~21 dB crest factor and the
   ceiling only permits 12, so the difference has to come off the peaks
   somewhere; the limiter takes it from the peaks alone, whereas scaling the
   whole track down to fit would have cost 2.19 LU across the entire render.

It runs twice, at two different times
-------------------------------------
``master_segment`` is applied when a **segment is saved**, so that a single
segment is listenable on its own -- which is how the work actually gets
reviewed, one segment at a time, and it used to sound thin until the whole film
was joined. The join then measures each piece and masters only the ones that are
still raw (``is_mastered``), so a segment cached by an older build is repaired
and a current one is not reshaped twice.

Everything is measured with the same K-weighting the broadcast standard defines,
so the numbers here line up with ``ffmpeg -af ebur128`` -- see
``tools/check_audio_master.py`` for the cross-check.

``CEILING_DBTP`` is a **true** peak. The limiter is driven by a 4x-oversampled
envelope (BS.1770-4 Annex 2's factor), so the ceiling holds in the decoded file
and not merely on the sample grid. Driving it from sample peaks instead leaves
the delivered track about 1 dB above the number asked for -- that is how a
"-2 dBTP" master decodes at -1.0 dBTP with no error anywhere to warn you.
"""

import math
import os

import numpy as np
from scipy.signal import lfilter, resample_poly

from .core.log import log, warn

# ---------------------------------------------------------------------------
# Tunables. Module constants rather than node widgets on purpose: adding an
# input changes every saved workflow's widget order, and a soundtrack that is
# simply *correct* by default does not need a knob in the UI.
# ---------------------------------------------------------------------------

#: Integrated loudness target.
#:
#: -14 LUFS is what YouTube and most short-video platforms normalise playback
#: to, and that was the value here. It was raised to -13.0 after measuring a
#: real film release (47 min, HEVC + 3 stereo tracks) as the
#: delivery benchmark:
#:
#:     a:0 (eac3, DDP 2.0)   -22.5 LUFS   LRA  8.6 LU   true peak -4.8 dBFS
#:     a:1 (aac, HIFI)       -12.6 LUFS   LRA 15.0 LU   true peak +0.6 dBFS
#:     a:2 (aac)             -14.6 LUFS   LRA 15.1 LU   true peak -0.5 dBFS
#:
#: So a professionally finished film sits ~1.4 LU above the platform target, and
#: -14 was the one place in this chain where the output was measurably quieter
#: than the reference. -13.0 takes most of that back while staying a little
#: under the reference, which leaves room for a platform to turn it *down*
#: rather than up. The delivery spec is a floor for loudness normalisation, not
#: a ceiling to sit exactly on.
TARGET_LUFS = -13.0

#: 按段设定响度（2026-10-18 起）
#: ---------------------------------------------------------------------------
#: 「语气语速都平缓、没有感情节奏」的节点侧根因：旧逻辑把**每一段**都归一化到
#: 同一个 ``TARGET_LUFS``，于是对话段和战场段听感一样响、一样平。修复方式是给
#: 不同性质的片段维持不同的交付响度，让成片有「轻—重」的呼吸：
#:
#:   * 战场 / 强冲击 / 重配乐  -> BATTLE_LUFS   （更响、更有压迫感）
#:   * 对话 / 静默 / 私密     -> DIALOGUE_LUFS （更轻、更近、留白）
#:   * 中性片段               -> DEFAULT_LUFS  （= TARGET_LUFS 兜底）
#:
#: 判定见 ``profile_target``：用片段自身的低频冲击能量占比来分档，不依赖模型是否
#: 写对提示词，也不改变缓存契约（目标写在每段旁边的 ``.lufs`` 伴生文件里，拼接时
#: 原样读回，save 与 join 永远一致）。
#:
#: ★ 2026-12-04：``BATTLE_LUFS`` 由 -8.0 降到 -11.0。-8.0 比本模块自己引用的
#: 院线参考片最响的那条音轨（a:1，-12.6 LUFS）还响 4.6 LU，而实测证明它在这份
#: 材料上只能靠限幅器削掉 6 dB 峰值来凑（见 ``MAX_LIMIT_DB``）。-11.0 仍然比
#: ``DEFAULT_LUFS`` 高 2 LU、比对白档高 5 LU，「轻—重」的呼吸还在，但落在参考片
#: 的量程之内。旧会话的 ``.lufs`` 伴生写的是 -8.0，join 读回同一个数，
#: ``is_mastered`` 照旧放行 —— **已渲好的段不会被重母带**，只有新渲的段走新档。
BATTLE_LUFS = -11.0
DIALOGUE_LUFS = -16.0
DEFAULT_LUFS = TARGET_LUFS

#: 交付限幅器允许吃掉的最大峰值量（dB）。
#:
#: ★ 2026-12-04 实测（曹贼的性价比 / PROJECT_NAME，5 段）逼出来的常量。
#: 旧值 ``BATTLE_LUFS = -8.0`` 配 ``CEILING_DBTP = -1.0``，在真实材料上根本
#: 达不到：seg_02 的原始尾巴峰值因子 13.55 dB，纯线性增益最多只能把它抬到
#: ``-1.0 - 13.55 = -14.55 LUFS``；要凑到 -8 就得让限幅器**削掉 6.4 dB 峰值**。
#: 实测后果（用 ``seg_02.tail.wav`` 原始尾巴对比 ``seg_02.wav`` 已母带尾巴）：
#:
#:     峰值因子  raw 13.55 dB  ->  母带后 7.62 dB   （6 dB 动态被压掉）
#:     峰值      raw 0.855     ->  母带后 0.889      （正好顶在 -1 dBTP 天花板）
#:
#: 而 ``limiter`` 的增益下降是**瞬时**的（``prev = t if t < prev``，没有 attack
#: 斜坡），释放 50 ms —— 削 6 dB 就是每一下重击都带一声可闻的失真。这正是
#: 用户报的「爆音」在段内的来源（接缝那一层是另一个原因，见
#: ``video_io._weld_seam_fades``）。
#:
#: 4.0 dB 是「听不出来」的常用上限，也是本模块自己给预限幅定的调子（旧
#: -14 dBFS 预限幅实测最多削 12.7 dB，注释里写的是 "not nearly transparent"）。
#: 超过预算时 ``master`` **降低目标响度**重跑整条链，而不是硬削 —— 目标响度
#: 是设计意图，动态被压垮不是。
MAX_LIMIT_DB = 4.0
#: 目标回落最多试几轮。每轮至少降 ``MAX_LIMIT_DB`` 的超出量，实测 1-2 轮收敛。
_MAX_TARGET_BACKOFFS = 3
#: ★ 2026-12-08：预限幅超预算时最多抬几次天花板。抬到交付天花板就到头了（再抬
#: 等于这一级不介入），所以这个数只决定"几次之内收敛"，实测一次就够。
_MAX_PRE_CEIL_RAISES = 3

#: True-peak ceiling.
#:
#: The reference film decodes at **+0.6 dBFS** true peak -- above full scale,
#: which is normal for a lossy consumer master and is not clipping in practice.
#: -2.0 dBTP was therefore 2.6 dB of headroom given away for nothing, and the
#: comment that used to sit here ("raising this to -1.0 costs nothing in
#: loudness on this material") was wrong: with the sub-bass onset now taken off
#: by the high-pass, the ceiling is exactly what bounds the loudness, so every
#: dB of ceiling is a dB of loudness.
#:
#: -1.0 dBTP, with ComfyUI's AAC adding ~+1.1 dB on decode (measured at 128k:
#: -2.0 in, -1.4 out; at 192k: -1.1), delivers around 0 dBFS -- the same place
#: the reference sits. ``add_stream("aac", ...)`` is called with no bitrate,
#: which is libavcodec's default of 128 kbps at 32 kHz stereo.
CEILING_DBTP = -1.0

#: High-pass corner. Removes DC and sub-audio rumble, and nothing else.
#:
#: It was 90 Hz, justified by calling the low end a "front-loaded sub-bass thump"
#: -- a model artifact. That was wrong twice over: the 20-150 Hz band runs 15 dB
#: above the 600 Hz-3 kHz band at t ~ 0.3, 3 **and** 5 s (transient throughout,
#: not one thump), and the workflow's prompt *asks* for it (a boot on the door
#: panel, the panel slamming into the wall, a low Peking-opera percussion bed).
#: So the old corner was deleting sound design.
#:
#: Measured on a raw segment, the whole chain takes the share of energy below
#: 150 Hz from 43.5% to 10.5%, and the high-pass accounts for 2.1 dB of that
#: 6.2 dB. At 40 Hz the chain gives 2.1 dB of it back with **no** change to
#: loudness (-13.18 vs -13.17 LUFS), true peak (-1.00 either way) or crest
#: factor (16.03 vs 16.21 dB) -- the ceiling limiter absorbs the difference.
#:
#: 40 Hz sits well below the lowest speech fundamental (male ~85 Hz) and below
#: the body of a door thud, so the sound design survives, while DC and the
#: sub-audio rumble the model also produces do not.
HIGHPASS_HZ = 40.0

#: Spectral shaping, derived from a measured gap against a real film mix.
#: See ``shape`` for the three measurements behind each number. Set every gain to
#: 0.0 to disable the stage; ``SHAPE_ENABLED`` turns it off in one place.
SHAPE_ENABLED = True
SHAPE_LOW_HZ = 90.0        # low shelf corner -- recovers what the film has
#: Kept at 2.0, not more. The 20-80 Hz gap against the film is large (-11 dB) but
#: it is a *content* gap -- the film's is music, ours is intermittent hits -- and
#: pushing the shelf harder measured an overshoot in the neighbouring 80-160 Hz
#: band (+2.3 dB at +3.0 dB of shelf). EQ cannot add energy that is not there;
#: see the module docstring on the generation-side cause.
SHAPE_LOW_DB = 2.0
SHAPE_DIP_HZ = 700.0       # the boxy region the model puts into its dialogue
SHAPE_DIP_DB = -3.5
#: Narrow on purpose. A wide dip drags the *neighbouring* bands down with it, so
#: the boxiness is only partly removed -- a dip has to be narrower than the thing
#: it is cutting. Measured on the real segment: -4.0 dB at Q 1.4 left the band
#: essentially as boxy as before, -3.5 dB at Q 1.8 does not.
SHAPE_DIP_Q = 1.6
SHAPE_HIGH_HZ = 2000.0     # presence/air shelf -- pulls back the excess
SHAPE_HIGH_DB = -3.5

#: ★ 2026-12-08：``shape`` 的准入门槛 —— 原稿 20~150 Hz 的**能量**占比到了这条线，
#: 这一级就整级跳过。三刀（+2 dB 低架 / −3.5 dB @700 Hz / −3.5 dB @2 kHz）是照
#: 「低频缺失的薄人声」标的，碰上低频本来就占大头的素材只会把音乐与拟音压得更低
#: （实测 v2 尾段：低频占比 68.8% → 76.0%，600~3000 Hz 0.3% → 0.1%）。
#: 阈值与 ``profile_target`` 的战场档同一条线，含义一致：这段不是薄人声。
SHAPE_GATE_SHARE = 0.20

#: Pre-limiter threshold, linear. 0.35 == -9.1 dBFS.
#:
#: Softened from 0.20 (-14 dBFS) on 2026-09-23. On the four-segment render the old
#: value engaged on 17.4% of samples with up to -12.7 dB of reduction -- the note
#: below already called it "not nearly transparent" -- which pumps the dialogue and
#: reads as an artificial / "weird" voice timbre. 0.35 still tames the
#: low-frequency transients enough for the gain loop to reach TARGET_LUFS (verified
#: on a synthetic raw signal), while leaving far more of the voice's natural
#: dynamics intact. The ceiling limiter at CEILING_DBTP does the final peak work
#: either way, so this only trades a little crest headroom for a less processed
#: sound.
LIMITER_CEIL = 0.35

#: Limiter envelope times.
LIMITER_ATTACK_MS = 5.0
LIMITER_RELEASE_MS = 50.0

#: Gain/ceiling iteration. See ``master`` for why one pass is not enough.
_MAX_GAIN_PASSES = 4
_GAIN_TOLERANCE_LU = 0.2

#: How close to the target a piece has to be before it counts as already
#: mastered and is left alone. See ``is_mastered``.
#:
#: This exists because the segment pass moved to *save* time: ``seg_01.mp4`` is
#: now mastered when it is written, so that a single segment is listenable on
#: its own instead of only sounding right after the join. The join therefore has
#: to tell "already done" from "raw", and it has to be able to do so for a
#: segment that was rendered by an older build and cached on disk.
#:
#: 1.0 LU is far wider than the 0.2 LU the gain loop converges to and far
#: narrower than the 7-9 LU a raw segment arrives at, so the two cases cannot be
#: confused. Re-running the pass on finished material is not free: the high-pass
#: is a 2nd-order section (a second one makes 4th-order, whose step overshoot
#: pushes the true peak *up*), and the pre-limiter is not idempotent.
MASTERED_TOLERANCE_LU = 1.0

#: Largest total correction either pass will apply, in dB. It exists so a segment
#: that is almost entirely silence cannot ask for a +60 dB boost that would drag
#: its noise floor up into the join -- not to trim legitimate material.
#:
#: It was 18.0, and that was too tight to be safe: the four-segment render needed
#: +8.4 to +16.2 dB, leaving under 2 dB of headroom, so any take a little quieter
#: than the quietest one seen would be capped and shipped *below* the rest --
#: which is the exact "the sound is still weak" symptom this module exists to
#: remove. 30 dB covers segments down to about -44 LUFS, comfortably past
#: anything a real render produces, while still refusing to amplify near-silence.
#:
#: Note that this is the budget for the *whole* correction, and the shaping stage
#: spends about 3 dB of it (it removes energy, so the loop must add more back).
#: Measured on the 2026-09-22 render: a segment needing +14.7 dB needs +17.9 with
#: shaping on. Still 12 dB of margin, but the two knobs are not independent.
_MAX_TOTAL_GAIN_DB = 30.0

#: Set MARQUEE_AUDIO_MASTER=0 to disable mastering entirely (escape hatch if a
#: future model already outputs correctly mastered audio, or if a take needs to
#: be heard exactly as the vocoder produced it).
#:
#: Read from the environment at import time. The comment here used to promise
#: this switch while no code read it -- the module only ever tested the constant
#: below -- so the documented escape hatch did nothing. An escape hatch that
#: does not open is worse than none, because it is the thing you reach for when
#: you have already decided the feature is in the way.
ENABLED = os.environ.get("MARQUEE_AUDIO_MASTER", "1").strip().lower() not in (
    "0", "false", "no", "off")

# ---------------------------------------------------------------------------
# Biquads
# ---------------------------------------------------------------------------

# ITU-R BS.1770-4 K-weighting design parameters. The standard tabulates
# coefficients at 48 kHz only; these are the underlying analog prototypes, from
# which the biquads are rebuilt for whatever rate the model actually runs at
# (32 kHz here). check_audio_master.py asserts the 48 kHz rebuild reproduces the
# tabulated values to within float noise.
_SHELF_F0, _SHELF_GAIN_DB, _SHELF_Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
_HPF_F0, _HPF_Q = 38.13547087602444, 0.5003270373238773

#: The shelf's transition-sharpness exponent, fixed by the standard.
_VB_EXP = 0.4996667741545416


def _k_shelf(fs):
    """Stage 1 of BS.1770-4 K-weighting, the high-shelf pre-filter.

    **Not** the RBJ "high shelf" cookbook formula. Both are a shelf, both use a
    4 dB lift near 1.7 kHz, and they disagree in the third decimal of every
    coefficient -- the RBJ version reproduces the standard's 48 kHz table only
    to ~5e-2, which is audible as a systematic error in the measurement. The
    standard's own design is a bilinear transform of an analog prototype with
    ``K = tan(pi*f0/fs)`` and a transition sharpness of ``Vh**0.4996667741545416``
    rather than ``alpha = sin(w0)/(2Q)``. This is Brecht De Man's reconstruction
    (github.com/BrechtDeMan/loudness.py), the same one ``pyloudnorm`` ships as
    its ``DeMan`` filter class; use it, not the cookbook, whenever the number
    has to agree with ``ffmpeg -af ebur128``.
    """
    K = np.tan(np.pi * _SHELF_F0 / fs)
    Vh = 10.0 ** (_SHELF_GAIN_DB / 20.0)
    Vb = Vh ** _VB_EXP
    a0 = 1.0 + K / _SHELF_Q + K * K
    b = np.array([(Vh + Vb * K / _SHELF_Q + K * K) / a0,
                  2.0 * (K * K - Vh) / a0,
                  (Vh - Vb * K / _SHELF_Q + K * K) / a0])
    a = np.array([1.0,
                  2.0 * (K * K - 1.0) / a0,
                  (1.0 - K / _SHELF_Q + K * K) / a0])
    return b, a


def _k_high_pass(fs):
    """Stage 2 of BS.1770-4 K-weighting, the RLB high-pass.

    Numerator is exactly ``[1, -2, 1]`` as tabulated -- the standard leaves it
    unnormalised, so this stage carries a ~+0.04 dB passband lift. That is part
    of the standard, not a bug to correct.
    """
    K = np.tan(np.pi * _HPF_F0 / fs)
    d = 1.0 + K / _HPF_Q + K * K
    return (np.array([1.0, -2.0, 1.0]),
            np.array([1.0,
                      2.0 * (K * K - 1.0) / d,
                      (1.0 - K / _HPF_Q + K * K) / d]))


def _rbj_high_pass(fs, f0, q):
    """RBJ cookbook 2nd-order high-pass, unity gain in the passband.

    Used for the *dialogue* high-pass, where the job is tone shaping rather
    than standards compliance, and exact unity passband gain is what you want.
    Deliberately kept separate from ``_k_high_pass`` so nobody swaps one for
    the other: the K-weighting one is a measurement filter and must match the
    tabulated coefficients, this one must not.
    """
    w0 = 2.0 * np.pi * f0 / fs
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    b = np.array([(1 + cw) / 2.0, -(1 + cw), (1 + cw) / 2.0])
    a_ = np.array([1 + alpha, -2 * cw, 1 - alpha])
    return b / a_[0], a_ / a_[0]


def _k_weighting(fs):
    """The two cascaded biquads of BS.1770-4, designed for ``fs``."""
    return (_k_shelf(fs), _k_high_pass(fs))


def _rbj_peaking(fs, f0, gain_db, q):
    """RBJ cookbook peaking EQ. Used to take a resonance out, not to voice."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cw = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    b = np.array([1 + alpha * A, -2 * cw, 1 - alpha * A])
    a_ = np.array([1 + alpha / A, -2 * cw, 1 - alpha / A])
    return b / a_[0], a_ / a_[0]


def _rbj_shelf(fs, f0, gain_db, high):
    """RBJ cookbook shelving filter, slope S = 1, unity in the flat region.

    A shelf, not a peaking band, is the right tool for the two ends of a tilt:
    the correction is a *slope* over several octaves, and a wide peaking band
    would leave the extremes untouched while overshooting in the middle.
    """
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / fs
    cw = np.cos(w0)
    alpha = np.sin(w0) / 2.0 * np.sqrt(2.0)          # S = 1
    tsa = 2.0 * np.sqrt(A) * alpha
    if high:
        b = np.array([A * ((A + 1) + (A - 1) * cw + tsa),
                      -2 * A * ((A - 1) + (A + 1) * cw),
                      A * ((A + 1) + (A - 1) * cw - tsa)])
        a_ = np.array([(A + 1) - (A - 1) * cw + tsa,
                       2 * ((A - 1) - (A + 1) * cw),
                       (A + 1) - (A - 1) * cw - tsa])
    else:
        b = np.array([A * ((A + 1) - (A - 1) * cw + tsa),
                      2 * A * ((A - 1) - (A + 1) * cw),
                      A * ((A + 1) - (A - 1) * cw - tsa)])
        a_ = np.array([(A + 1) + (A - 1) * cw + tsa,
                       -2 * ((A - 1) + (A + 1) * cw),
                       (A + 1) + (A - 1) * cw - tsa])
    return b / a_[0], a_ / a_[0]


def shape(x, fs, low_db=SHAPE_LOW_DB, dip_db=SHAPE_DIP_DB,
          high_db=SHAPE_HIGH_DB):
    """Tilt the tone toward a real film mix, from a measured gap.

    The chain used to be spectrally **neutral** -- measured, the difference
    between a segment before and after it is within +-2 dB in every 1/3-octave
    band -- so any tonal problem is either in the source or has to be added
    here. It is in the source, and three measurements say so:

    1. Compared with a real film mix's long-term average spectrum, normalised at
       1 kHz, our segment is **-5.7 dB below 80 Hz**, level from 160-600 Hz, and
       **+3.0 dB from 600 Hz to 3 kHz**.
    2. It carries a **narrow peak at 630 Hz that stands 14 dB above its own
       315-1250 Hz trend**. A film's dialogue sits at -1 dB there, i.e. flat. A
       peak like that is a resonance: it is what makes a voice read as hollow or
       "boxy" rather than full, and it is present in the model's raw output
       (+14.1 dB) and after the chain (+14.3 dB) alike.
    3. The model puts essentially no energy below 150 Hz into its dialogue at
       all -- 0.03% in the 80-150 Hz band, against 2.58% for real film dialogue
       -- so the lift in (1) is recovering the *sound design* the prompt asked
       for (a boot on a door, the panel slamming, a percussion bed), not voice.

    Three moves, all conservative, and all on the measured gap:

        low shelf  +2.0 dB @ 90 Hz     -- recover some of the low end the film has
        peaking    -3.5 dB @ 700 Hz    -- take the boxiness out
        high shelf -3.5 dB @ 2 kHz     -- pull back the presence excess

    Measured on the real segment, against the film mix: the sub gap goes -11.3 ->
    -8.0 dB, presence +3.1 -> +2.6, air +2.1 -> +0.3, body -1.3 -> -0.4, with no
    band changing sign (an overshoot would just be the same error mirrored).

    **This stage is a polish, not the cure.** The largest single difference
    against the film is the low end, and it is a *content* difference, not a
    tonal one: during dialogue this chain's output carries almost nothing below
    150 Hz because the generation side was told to keep the music silent under
    every line and the room tone it was given is all high-frequency (candles,
    insects, a draught). EQ cannot add energy that is not in the signal. Fixing
    that means changing what the model is asked to generate -- see
    ``prompt_pack.MUSIC_BLOCK_TEMPLATE`` and the ``overall_soundscape`` spec.

    Runs *before* the gain/ceiling loop, so the loudness normalisation accounts
    for it -- applying EQ after mastering instead leaves the file about 1 dB
    hot, which is enough to make an A/B meaningless.
    """
    if not ENABLED:
        return x
    y = x
    if abs(low_db) > 1e-9:
        y = _apply(y, _rbj_shelf(fs, SHAPE_LOW_HZ, low_db, high=False))
    if abs(dip_db) > 1e-9:
        y = _apply(y, _rbj_peaking(fs, SHAPE_DIP_HZ, dip_db, SHAPE_DIP_Q))
    if abs(high_db) > 1e-9:
        y = _apply(y, _rbj_shelf(fs, SHAPE_HIGH_HZ, high_db, high=True))
    return y


def _apply(x, coeffs):
    """Run a biquad along the last axis of a (channels, samples) array."""
    b, a = coeffs
    return lfilter(b, a, x, axis=-1)


# ---------------------------------------------------------------------------
# True peak
# ---------------------------------------------------------------------------

#: Oversampling factor for true-peak work. BS.1770-4 Annex 2 specifies 4x.
_OVERSAMPLE = 4


def true_peak(x, fs, factor=_OVERSAMPLE):
    """True peak, linear, of a (channels, samples) array.

    The sample peak is not the peak of the signal. Between two samples the
    reconstructed waveform overshoots, and a lossy encoder reproduces that
    overshoot faithfully -- so a track whose samples sit at -2.00 dBFS can
    decode at -1.0 dBTP and clip a downstream converter. Measured on the
    four-segment render, that gap was exactly 1.0 dB. Any ceiling that calls
    itself dBTP has to be evaluated here, not on ``abs(x).max()``.

    The signal is oversampled **before** the absolute value is taken. Doing it
    the other way round -- rectify, then resample -- silently loses the peak:
    ``abs`` of a cosine is a rectified cosine at twice the frequency, and
    interpolating that is not interpolating the original. It reads about 20%
    low on a fs/4 cosine, which is exactly what the detector test in
    ``tools/check_audio_master.py`` is built to catch.

    Accuracy, so nobody "fixes" this later: on a fs/4 cosine whose samples sit
    at +-0.7071 and whose ideal true peak is 1.000, this returns 1.092 and
    ``ffmpeg -af ebur128`` returns 1.109, while Fourier-method resampling gives
    exactly 1.000. FIR-based 4x oversampling -- the method BS.1770-4 Annex 2
    specifies, and what every commercial true-peak meter uses -- over-reads
    intersample peaks by up to ~0.8 dB on such signals. That is a property of
    the method rather than of this code, it is the number the delivery spec is
    checked against, and it errs toward a lower ceiling rather than a clipped
    file. Do not swap in an FFT resampler to chase the ideal: it would make
    this disagree with ffmpeg and with every other meter.
    """
    if x.shape[-1] == 0:
        return 0.0
    if factor <= 1:
        return float(np.abs(x).max())
    return float(np.abs(resample_poly(x, factor, 1, axis=-1)).max())


def _true_peak_envelope(x, fs, factor=_OVERSAMPLE):
    """Per-sample true-peak envelope, for driving the limiter.

    Same oversampling as ``true_peak``, reduced back to the original length by
    taking the max over each group of ``factor`` interpolated samples, so it can
    stand in for ``abs(x).max(axis=0)`` inside the limiter. Falls back to the
    sample envelope if anything about the resampling is off -- a slightly loose
    ceiling beats a failed render.
    """
    mono = np.abs(x).max(axis=0)
    if factor <= 1 or mono.shape[0] < factor * 4:
        return mono
    try:
        # Oversample first, *then* rectify -- see true_peak.
        up = np.abs(resample_poly(x, factor, 1, axis=-1)).max(axis=0)
    except Exception:
        return mono
    usable = (up.shape[0] // factor) * factor
    grouped = up[:usable].reshape(-1, factor).max(axis=1)
    n = mono.shape[0]
    if grouped.shape[0] >= n:
        return grouped[:n]
    return np.concatenate([grouped, np.full(n - grouped.shape[0], grouped[-1])])


# ---------------------------------------------------------------------------
# Loudness (ITU-R BS.1770-4)
# ---------------------------------------------------------------------------

_BLOCK_S = 0.400      # gating block
_BLOCK_STEP_S = 0.100  # 75% overlap
_ABS_GATE = -70.0     # LKFS
_REL_GATE_LU = 10.0


def measure_lufs(waveform, fs):
    """Integrated loudness in LUFS for a (channels, samples) array.

    Gated exactly as the standard specifies: 400 ms blocks at 100 ms hop, an
    absolute -70 LKFS gate, then a relative gate 10 LU below the ungated mean of
    the surviving blocks. Gating is what makes the number insensitive to the
    silence between lines -- without it a sparse dialogue track measures far
    quieter than it sounds.
    """
    x = np.atleast_2d(np.asarray(waveform, dtype=np.float64))
    if x.shape[-1] < int(_BLOCK_S * fs):
        return float("nan")

    for coeffs in _k_weighting(fs):
        x = _apply(x, coeffs)

    block = int(round(_BLOCK_S * fs))
    step = int(round(_BLOCK_STEP_S * fs))
    n = x.shape[-1]
    starts = range(0, n - block + 1, step)
    # z_j = mean square summed over channels (all channel weights are 1.0)
    z = np.array([float(np.mean(np.sum(x[:, s:s + block] ** 2, axis=0)))
                  for s in starts])
    if z.size == 0:
        return float("nan")

    loudness = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-12))

    keep = loudness > _ABS_GATE
    if not keep.any():
        return float("nan")
    rel = (-0.691 + 10.0 * np.log10(np.mean(z[keep]))) - _REL_GATE_LU
    keep &= loudness > rel
    if not keep.any():
        return float("nan")
    return float(-0.691 + 10.0 * np.log10(np.mean(z[keep])))


def _band_energy_ratio(waveform, sample_rate, f_lo, f_hi):
    """Return the share of a (channels, samples) signal's energy in [f_lo, f_hi].

    Used by ``profile_target`` to tell impact-heavy audio (boot on a door, a
    percussion bed, a slammed panel) from clean dialogue, which the model leaves
    almost empty below 150 Hz. Mono-summed, rfft only -- this is a classifier,
    not a measurement, so a coarse band is fine.

    ★ 2026-12-08 修正：这里以前加的是**幅度谱**（``np.abs(rfft)``）而不是功率谱，
      与本函数自己的文档、``profile_target`` 里那两个校准数（战场档 40~50%、
      对白档 <3%，都是能量占比）以及 ``noise_bursts`` 的口径（功率谱）都相反。
      幅度和会被宽带高频**逐 bin 累加**压过去：一段低频轰鸣 + 几颗高频毛刺的
      素材，功率上低频占 41~72%，幅度和却只量到 24~49%；反过来一段干净对白
      功率占 3.0%，幅度和量到 9.6% —— 正好落在 ``profile_target`` 那条
      「<3% 判对白档」的线的另一侧。实测后果（v2 会话）：seg_03/04/05 的
      低频功率占 32~49%，却被判成对白档 −16 LUFS，比设计意图低 5 LU。
    """
    if not np.isfinite(np.asarray(waveform, dtype=np.float64)).all():
        return 0.0
    mono = np.mean(np.asarray(waveform, dtype=np.float64), axis=0)
    n = mono.shape[-1]
    if n < 16:
        return 0.0
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / float(sample_rate))
    band = (freqs >= f_lo) & (freqs <= f_hi)
    total = float(spec.sum())
    if total <= 0.0:
        return 0.0
    return float(spec[band].sum()) / total


def profile_target(waveform, sample_rate):
    """Pick the delivery loudness for one segment from the audio itself.

    Returns ``BATTLE_LUFS``, ``DIALOGUE_LUFS`` or ``DEFAULT_LUFS``. The split is
    the low-frequency impact share: a raw segment that carries a door thud or a
    percussion bed sits at ~40-50% energy below 150 Hz, while dialogue sits at
    under 3% (see the module docstring's measurement). A wide no-man's-land
    between 6% and 20% keeps the two classes from ever flipping on a borderline
    take, and the chosen target is written next to the segment so the join reads
    back the *same* number instead of re-classifying the already-mastered audio.
    """
    if not ENABLED:
        return TARGET_LUFS
    x = np.asarray(waveform, dtype=np.float64)
    if x.ndim == 3:
        x = x[0]
    if x.ndim != 2 or x.shape[-1] == 0:
        return TARGET_LUFS
    low = _band_energy_ratio(x, sample_rate, 20.0, 150.0)
    if low >= 0.20:
        target, tier = BATTLE_LUFS, "战场/冲击档"
    elif low <= 0.06:
        target, tier = DIALOGUE_LUFS, "对白档"
    else:
        target, tier = DEFAULT_LUFS, "默认档"
    # ★ 2026-12-08：档位必须带着它量出来的那个数进日志。以前这里只返回一个浮点，
    #   「为什么这段被判成对白档」在日志里无迹可寻 —— v2 会话 seg_03/04/05 就是
    #   这样被判成 −16 LUFS 的，而它们的低频功率其实占三到五成。
    log("audio master: 交付档位 %s %.1f LUFS（20~150 Hz 能量占比 %.1f%%）",
        tier, target, 100.0 * low)
    return target


#: 规范交付档位，与「离档位多近算已母带化」的吸附容差。
CANONICAL_TARGETS = (BATTLE_LUFS, DEFAULT_LUFS, DIALOGUE_LUFS)
MASTERED_SNAP_LU = 2.0


def snap_target(waveform, sample_rate, tolerance=MASTERED_SNAP_LU):
    """信号已贴近某个规范档位时返回该档位，否则 ``None``。

    这是 ``.lufs`` 伴生缺失时的**第一**回退（旧版本产物，或成片后清理扫掉了
    伴生再重建音轨）。没有它，join 只能对**已母带化**的音频跑
    ``profile_target``，而实测定量证明那会分错档：v17 重建里一条裁剪后
    -14.3 LUFS 的中性段被判成战场档、回来烫了 +5.9 dB，三条对白档段被拉高
    +3.4 dB —— 高通与 tonal shaping 已经改过频谱，分类器看到的不再是它
    被训练判定的那种原始信号。

    吸附逻辑：离某档 ≤ ``tolerance`` 就视为「已母带化到那一档」，守卫会
    原样放行（或仅做电平校正）；离所有档都远才是原始段，交给
    ``profile_target`` 正常分类。2.0 LU 足够吸收裁剪漂移 + 一代 AAC 解码
    （v17 实测最大 1.4）。

    ★ 2026-12-04：档位表跟着 ``BATTLE_LUFS`` 从 -8.0 降到 -11.0 一起变了，
    现在是 -11 / -13 / -16，**相邻间距是 2.0 / 3.0**，不再是原来注释写的
    「-8/-13/-16，间距 ≥3.0」。BATTLE↔DEFAULT 只差 2.0 LU，正好等于
    ``MASTERED_SNAP_LU``，所以一个落在 -12.0 附近的信号两档都吸得上 ——
    行为仍然正确（最近者胜出，残余校正 ≤ tolerance），但**注释里「间距 ≥3.0
    不会交叠」的说法不再成立**。若以后再收紧档位，先复核这里。

    ★ 2026-12-04（同一轮）：正中间那个平局（-12.0 / -14.5）以前靠元组顺序
    悄悄落到更响的那一档。距离一样时**显式取更安静的档**：把电平往上拉是
    唯一有削波风险的方向，往下拉最多是轻一点。平局只有恰好落在两档正中的
    测量值才会碰到（浮点测量下几乎不会发生），所以这是把隐含行为写明，
    不是改判决。
    """
    x = np.asarray(waveform, dtype=np.float64)
    if x.ndim == 3:
        x = x[0]
    if x.ndim != 2 or x.shape[-1] == 0:
        return None
    current = measure_lufs(x, sample_rate)
    if not np.isfinite(current):
        return None
    nearest = min(CANONICAL_TARGETS, key=lambda t: (abs(t - current), t))
    return nearest if abs(current - nearest) <= tolerance else None


def is_mastered(waveform, sample_rate, target_lufs=None,
                tolerance=MASTERED_TOLERANCE_LU):
    """True when ``waveform`` already sits at the target, within ``tolerance``.

    Used by the join to tell a segment that was mastered when it was saved from
    one that is still raw -- including a segment an older build left on disk.
    A signal that cannot be measured counts as *not* mastered, so the safe
    direction is to master it.

    ``target_lufs`` is the per-segment target: when ``None`` it is classified from
    the signal itself via ``profile_target``, so the join (which passes the target
    read from the clip's ``.lufs`` companion) and the save pass always agree.
    """
    if target_lufs is None:
        target_lufs = profile_target(waveform, sample_rate)
    current = measure_lufs(waveform, sample_rate)
    if not np.isfinite(current):
        return False
    return bool(abs(current - target_lufs) <= tolerance)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def highpass(x, fs, f0=HIGHPASS_HZ):
    return _apply(x, _rbj_high_pass(fs, f0, 0.7071067811865476))


def limiter(x, fs, ceil=LIMITER_CEIL,
            attack_ms=LIMITER_ATTACK_MS, release_ms=LIMITER_RELEASE_MS,
            oversample=_OVERSAMPLE, return_gain=False):
    """True-peak limiter with lookahead, driven by a smoothed peak envelope.

    Offline, so the envelope is a *centred* running maximum over the attack
    window -- that is real lookahead, and it is what keeps the gain curve from
    overshooting on a sharp transient. A one-pole release then holds the
    reduction down between peaks so the gain does not chatter.

    The envelope is built from the *oversampled* signal, so ``ceil`` is a true
    peak and not a sample peak. With a sample-peak envelope the output decodes
    about 1 dB above the ceiling; see ``true_peak``.

    ``return_gain=True`` also hands back the applied gain curve (one value per
    sample, <= 1.0). ``master`` uses it to measure **how hard the limiter had to
    work** so it can lower an unreachable loudness target instead of crushing
    the material -- see ``MAX_LIMIT_DB``. Default stays ``False`` so every
    existing caller keeps its single return value.
    """
    if x.shape[-1] == 0:
        return (x, np.ones(0)) if return_gain else x
    env = _true_peak_envelope(x, fs, oversample) if oversample > 1 \
        else np.abs(x).max(axis=0)

    win = max(1, int(round(attack_ms * 1e-3 * fs)))
    if win > 1:
        # Odd window, so that padding by win//2 on *both* sides leaves exactly
        # ``n`` windows and each one is centred on its sample. With an even
        # window the centred padding is asymmetric (win-1 must be split as
        # win//2-1 and win//2) and forgetting that yields n+1 gains, which then
        # fails to broadcast against the signal.
        if win % 2 == 0:
            win += 1
        # Centred running max == lookahead. np.maximum.accumulate twice would be
        # cheaper but asymmetric; this is a 41 s track, not a realtime path.
        pad = win // 2
        padded = np.pad(env, pad, mode="edge")
        strides = np.lib.stride_tricks.sliding_window_view(padded, win)
        env = strides.max(axis=-1)

    target = np.minimum(1.0, ceil / np.maximum(env, 1e-12))

    # one-pole release: rise instantly, fall with tau = release
    tau = max(1.0, release_ms * 1e-3 * fs)
    alpha = float(np.exp(-1.0 / tau))
    out = np.empty_like(target)
    prev = 1.0
    # np.frompyfunc-free running min-plus-one-pole; vectorised via lfilter would
    # need the min() first, so keep it explicit and readable.
    for i, t in enumerate(target):
        prev = t if t < prev else t + (prev - t) * alpha
        out[i] = prev
    if return_gain:
        return x * out, out
    return x * out


def master(waveform, sample_rate, target_lufs=TARGET_LUFS,
           ceiling_dbtp=CEILING_DBTP, hp_hz=HIGHPASS_HZ,
           limiter_ceil=LIMITER_CEIL, pre_limit=True,
           max_gain_db=_MAX_TOTAL_GAIN_DB, shape_tone=True,
           normalize=True):
    """Return the waveform mastered to ``target_lufs``.

    ``waveform`` is a (channels, samples) float array; ``sample_rate`` an int.
    A (batch, channels, samples) array is accepted too and is mastered per item --
    see the batch note below, it is the shape ``_join_audio`` actually passes.
    Shape is preserved. Never raises on odd input -- a soundtrack that cannot be
    measured is returned untouched, because losing a finished render to an
    audio polish step would be a bad trade.

    Three flags exist so the same routine can serve both passes of the join:

    ``hp_hz=None``
        Skip the high-pass. Pass this on the *join* when the pieces were already
        high-passed by the per-segment pass. Doing it twice is not harmless: two
        2nd-order sections at the same corner are a 4th-order high-pass, and the
        step overshoot of a 4th-order Butterworth was measured pushing the true
        peak *up* to +1.14 dBTP -- the opposite of the point.

    ``shape_tone=False``
        Skip the spectral shaping. Same reason as the high-pass: the per-segment
        pass already applied it, and applying a 2.5 dB low shelf plus a 3.5 dB
        dip twice is a 5 dB shelf and a 7 dB dip. See ``shape``.

    ``pre_limit=False``
        Skip the -9.1 dBFS pre-limiter, which exists to tame the low-frequency
        transients in raw vocoder output so the loudness gain has somewhere to
        go. Applying it to an already-mastered signal still crushes it, so the
        joined-film pass keeps this disabled and only performs the final
        gain/ceiling iteration.
    """
    if not ENABLED:
        return waveform

    x = np.asarray(waveform, dtype=np.float64)
    squeeze = x.ndim == 1
    if squeeze:
        x = x[None, :]

    # A batch is mastered item by item rather than handed back. The signal
    # ``_join_audio`` assembles is always 3-D -- it is a ``torch.cat`` over
    # (1, channels, samples) pieces -- and until now this function answered a
    # 3-D input by returning it *untouched*, before measuring anything and
    # therefore without logging. The join worked around that by squeezing
    # inline; the point of handling it here is that the workaround was a second
    # copy of the same logic, and any future caller that forgot it would get a
    # silent no-op instead of an error. A failure with no log line is the one
    # kind worth engineering out.
    if x.ndim == 3:
        if x.shape[0] == 0:
            return waveform
        items = [master(x[i], sample_rate, target_lufs, ceiling_dbtp, hp_hz,
                        limiter_ceil, pre_limit, max_gain_db, shape_tone,
                        # ★ 逐个调用必须带上**全部**参数：``normalize`` 是第 10 个，
                        #   漏掉它以后，批量（3-D）输入即使明写 ``normalize=False``
                        #   也会被逐段归一化 —— 而 2-D 输入听话。同一个开关在两种
                        #   形状下语义不同，正是"批处理悄悄改写每段响度曲线"的来源。
                        normalize=normalize)
                 for i in range(x.shape[0])]
        return np.stack(items, axis=0).astype(np.float32, copy=False)

    if x.ndim != 2 or x.shape[-1] == 0:
        return waveform

    before = measure_lufs(x, sample_rate)
    if not np.isfinite(before):
        # ★ 2026-12-05（第 7 轮）：量不出响度 = 这段**一帧都没处理过**，原样进成片。
        #   以前直接 return，日志里"电平对齐了"和"根本没跑母带"长得一模一样；而数字
        #   静音段（-inf）在成片里就是没人怀疑的静音。
        warn("audio master: ⚠ 这一段响度量不出来（%s）—— 未做母带处理，原样交付",
             "数字静音" if np.isneginf(before) else "非有限值（NaN/空）")
        return waveform

    y = x if hp_hz is None else highpass(x, sample_rate, hp_hz)
    # 交付天花板先算出来：下面预限幅"抬到头"要拿它当上限。
    ceil = 10.0 ** (ceiling_dbtp / 20.0)
    # Tone shaping sits between the high-pass and the limiter on purpose: the
    # limiter must see the signal that will actually be shipped, or it will
    # spend its reduction on peaks the shelf was about to remove.
    if shape_tone and SHAPE_ENABLED:
        # ★ 2026-12-08：这一级以前是**无条件**跑的。它是照着一段"人声又薄又闷"的
        #   素材标定的（见 ``shape``：低频比电影混音低 5.7 dB、700 Hz 有个 14 dB 的
        #   箱音峰、2 kHz 以上多 3 dB），所以低架是 +2 dB、中/高架各 −3.5 dB。碰上
        #   低频本来就占大头的素材，这三刀正好砍反：实测 v2 的尾段，低频功率占比
        #   68.8% → 76.0%，600~3000 Hz（音乐/拟音所在的带）0.3% → 0.1%，相对被压掉
        #   约 4.8 dB。EQ 补不了信号里没有的能量，但也不该再去削已经缺的那一块。
        #   判据用**原稿**（高通之前）的低频能量占比，阈值与 ``profile_target`` 的
        #   战场档同一条线 —— 那条线的含义本来就是"这段不是薄人声"。
        low_share = _band_energy_ratio(x, sample_rate, 20.0, 150.0)
        if low_share >= SHAPE_GATE_SHARE:
            shape_note = "skipped(低频 %.0f%%)" % (100.0 * low_share)
            log("audio master: ⚠ 跳过 tonal shaping —— 原稿 20~150 Hz 能量已占 "
                "%.1f%%，不是 ``shape`` 标定时那种「低频缺失的薄人声」；照原样加 "
                "+2 dB 低架、再削 700 Hz / 2 kHz 只会把音乐与拟音压得更低",
                100.0 * low_share)
        else:
            y = shape(y, sample_rate)
            shape_note = "on"
    else:
        shape_note = "off"

    # ★ 2026-12-08：预限幅的削减量以前**既不量也不报也不设预算**。日志里那列
    #   ``lim`` 只统计增益循环里那道天花板限幅器，所以 v2 的四段全是「lim 0.0 dB」
    #   —— 读起来像"限幅器全程没介入"，而实测预限幅在 seg_04 的尾段最多削了
    #   8.98 dB、11.8% 的样本被削超过 1 dB。天花板限幅器有 ``MAX_LIMIT_DB`` 预算 +
    #   目标回落，预限幅没有，等于把最伤的那一级排除在唯一的护栏之外。现在预限幅
    #   也吃同一个预算：超了就**抬它的天花板**（上限是交付天花板），而不是硬削材料
    #   —— 抬到头就等于这一级不介入，削峰交给后面那道有预算的限幅器。
    pre_ceil = float(limiter_ceil)
    pre_reduction_db = 0.0
    if pre_limit:
        # ★ 每一轮都必须从**同一份**预限幅输入重跑。第一版把 ``y`` 直接喂回去，
        #   于是第二轮量的是「已经削过的信号」—— 削减量恒为 0，抬天花板成了只写
        #   日志的空操作：实测 v3 seg_01 日志报「抬到 -6.1 dBFS 重来、pre 0.0 dB」，
        #   而第一轮其实已经硬削了 7.1 dB（43% 的样本被削超过 1 dB）。
        #   ``limiter`` 返回 ``x * out``（新数组、不改输入），所以留一份输入即可。
        _pre_input = y
        for _raise in range(_MAX_PRE_CEIL_RAISES + 1):
            y, _pre_gain = limiter(_pre_input, sample_rate, pre_ceil, return_gain=True)
            pre_reduction_db = -20.0 * np.log10(max(float(_pre_gain.min()), 1e-9))
            if pre_reduction_db == 0.0:
                pre_reduction_db = 0.0  # 增益恰为 1 时是 -0.0，会打成 "pre -0.0 dB"
            if pre_reduction_db <= MAX_LIMIT_DB + 1e-6 or pre_ceil >= ceil - 1e-9:
                break
            _from = pre_ceil
            pre_ceil = min(
                pre_ceil * 10.0 ** ((pre_reduction_db - MAX_LIMIT_DB) / 20.0), ceil)
            log("audio master: 预限幅 %.1f dBFS 要削 %.1f dB（预算 %.1f dB）—— "
                "天花板抬到 %.1f dBFS 重来，不硬削材料",
                20.0 * np.log10(_from), pre_reduction_db, MAX_LIMIT_DB,
                20.0 * np.log10(pre_ceil))

    # ★ 2026-12-05：把"高通 + 整形之后、增益之前"的响度也量出来。以前日志只有
    # ``before``（原稿）和 ``after``（成品）两个数，配一个 ``+3.9 dB`` 的增益，读起来
    # 像 -12.1 + 3.9 = -13.0 —— 怎么算都不对，因为那个增益是**整形之后**才加的（实测
    # seg_01 原稿 -12.1 → 整形后约 -16.9 → +3.9 → -13.0）。少了中间这个数，日志就在
    # 暗示"整轨被抬了 3.9 dB"，而那正是 §19.3 里被我写错的机制。
    shaped = measure_lufs(y, sample_rate)

    # Gain and ceiling interact, so do it more than once. A single pass has only
    # two outcomes and both are wrong: if the ceiling does not bind, the target
    # is missed; if it does bind, the only way to honour it with one pass is to
    # scale the *whole* track down, which throws away exactly the loudness the
    # gain was there to add. Measured on the four-segment render, one pass cost
    # 2.19 LU that way. Iterating lets the limiter take back only the peaks that
    # poke through, and converges on the loudest the material can be at this
    # ceiling -- 3 rounds in practice, 4 allowed.
    #
    # ``max_gain_db`` bounds the *total* correction so that a segment which is
    # almost entirely silence cannot ask for a +60 dB boost that drags its noise
    # floor up into the join. See ``_MAX_TOTAL_GAIN_DB`` for why it is 30 and not
    # 18 -- at 18 the real render's quietest segment had 1.8 dB of margin.
    #
    # ★ 2026-12-04：外层再套一个「目标回落」循环。增益循环本身只保证响度达标，
    #   不保证限幅器**没把材料压坏**。实测 seg_02 在 -8.0 LUFS 目标下要削 6.4 dB
    #   峰值（峰值因子 13.55 -> 7.62 dB），而限幅器的下降是瞬时的、释放 50 ms，
    #   削这么多每一下重击都带可闻失真。所以量出限幅器实际吃了多少，超过
    #   ``MAX_LIMIT_DB`` 就**把目标响度降下来重跑整条链**（从 ``base`` 开始，
    #   不是在压坏的结果上再修）—— 目标响度是设计意图，动态被压垮不是。
    #   只在 ``normalize=True`` 时生效：成片趟（normalize=False）压根不跑增益
    #   循环，限幅器只做最后那道真峰保险，不适用这个预算。
    base = y
    applied_db = 0.0
    reduction_db = 0.0
    target = float(target_lufs)
    if normalize:
        for _attempt in range(_MAX_TARGET_BACKOFFS + 1):
            y = np.array(base, dtype=np.float64, copy=True)
            applied_db = 0.0
            reduction_db = 0.0
            for _ in range(_MAX_GAIN_PASSES):
                current = measure_lufs(y, sample_rate)
                if not np.isfinite(current):
                    break
                error = float(np.clip(target - current,
                                      -max_gain_db - applied_db,
                                      max_gain_db - applied_db))
                if abs(error) < _GAIN_TOLERANCE_LU:
                    break
                y *= 10.0 ** (error / 20.0)
                applied_db += error
                y, _gain = limiter(y, sample_rate, ceil, return_gain=True)
                reduction_db = max(
                    reduction_db,
                    -20.0 * np.log10(max(float(_gain.min()), 1e-9)))
            if reduction_db <= MAX_LIMIT_DB + 1e-6:
                break
            backoff = reduction_db - MAX_LIMIT_DB
            log("audio master: 目标 %.1f LUFS 需要限幅器削 %.1f dB 峰值"
                "（预算 %.1f dB）—— 目标降到 %.1f LUFS 重跑，"
                "不硬削材料", target, reduction_db, MAX_LIMIT_DB,
                target - backoff)
            target -= backoff

    # The limiter guarantees peak <= ceil, so this only ever catches the case
    # where the loop bailed out on a measurement failure or hit the gain cap.
    #
    # ★ 钳制必须在**真峰**域（2026-10-18 实机取证）：旧实现看的是
    #   ``abs(y).max()`` —— 一个采样峰 ceiling 戴着 dBTP 的标签。两条路径上
    #   这是真缺口：① gain 循环中途 bail（测量失败/增益帽）时，留下的信号
    #   只被采样峰钳住，inter-sample 峰照穿；② ``normalize=False`` +
    #   ``pre_limit=False``（join 的成片趟）时限幅器**从头到尾没跑过**，
    #   若某段经 ``_join_audio`` 的异常路径带着原始峰值进成片，没有任何一道
    #   真峰保障。v17 成片恰好没事（全部段在 save 时已被真峰限幅，拼接不
    #   产生新峰），但那是运气好，不是结构对。
    #   先 limiter（只花峰值、不花响度），残余才整轨缩 —— 旧实现直接整轨
    #   缩，正是 gain-cap 场景下白扔响度的那种让法。
    tp = true_peak(y, sample_rate)
    if tp > ceil:
        y = limiter(y, sample_rate, ceil)
        tp = true_peak(y, sample_rate)
        if tp > ceil:                 # limiter 释放尾的残余
            y *= ceil / tp
            tp = ceil

    after = measure_lufs(y, sample_rate)
    short = "" if not np.isfinite(after) else (
        "" if abs(after - target) < 1.0 else " [ceiling-bound]")
    # ``hp`` is in the line on purpose: the corner is a constant that gets
    # changed, and without it in the log there is no way to tell from a render
    # whether the running process picked the change up. The pass that runs on
    # the film reports ``hp None``, which also distinguishes the two callers.
    # ``peak`` is now the measured **true** peak (was ``abs(y).max()`` wearing
    # a dBTP label) -- same number the clamp above enforced, so the log and
    # the mechanism can no longer disagree about the domain.
    # ★ ``lim`` 是限幅器实际吃掉的最大峰值量：只看响度和真峰都看不出材料被
    #   压坏过（真峰恰好等于天花板，响度也达标），这一列才是「有没有硬削」。
    # ★ 2026-12-08：``lim`` 以前**只算增益循环里那道天花板限幅器**，预限幅吃了
    #   多少一个字都不提 —— v2 四段因此全是「lim 0.0 dB」，而预限幅实测最多削了
    #   8.98 dB。现在预限幅单列 ``pre``，``shape`` 那列也不再只会说 on/off。
    log("audio master: %.1f -> %.1f LUFS "
             "(target %.1f, 整形后 %.1f, 增益 %+.1f dB, peak %.2f dBTP, "
             "lim %.1f dB, pre %.1f dB, hp %s, shape %s)%s%s",
             before, after, target, shaped, applied_db,
             20.0 * np.log10(max(tp, 1e-12)), reduction_db, pre_reduction_db,
             "off" if hp_hz is None else "%.0f Hz" % hp_hz,
             shape_note, short,
             "" if normalize else " [no normalize]")

    y = np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)
    return y[0] if squeeze else y


def master_segment(waveform, sample_rate, target_lufs=None,
                   hp_hz=HIGHPASS_HZ, ceiling_dbtp=CEILING_DBTP,
                   shape_tone=True, pre_limit=True):
    """Master **one segment** before the segments are joined.

    ``target_lufs`` defaults to ``None`` -- the per-segment delivery loudness is
    then classified from the audio itself via ``profile_target`` (battlefield /
    impact audio is mastered louder, dialogue quieter; see the module-level
    ``BATTLE_LUFS`` / ``DIALOGUE_LUFS`` constants). The chosen target is written
    next to the clip by ``video_io.save_clip`` so the join reads back the *same*
    number and never re-classifies the already-mastered audio.

    Why this has to happen per segment and not once at the end
    ---------------------------------------------------------
    H3 renders each segment in its own sampling pass, and the normaliser in
    ``comfy_extras/nodes_audio.py`` never fires on this model. Its guard is

        std = torch.std(audio, dim=[1, 2], keepdim=True) * 5.0
        std[std < 1.0] = 1.0
        audio /= std

    -- the divisor can only be >= 1.0, so it can only attenuate, and it only
    engages once ``5*std > 1``, i.e. above std 0.2. Measured on the 2026-09-22
    four-segment render, every segment decodes at std 0.019-0.052, an order of
    magnitude *below* that threshold:

        seg_01 std 0.0519 (5*std 0.259)   seg_02 std 0.0251 (0.126)
        seg_03 std 0.0278 (0.139)         seg_04 std 0.0188 (0.094)

    So the guard clamps to 1.0 for all four and the audio reaches disk at
    whatever level the vocoder happened to produce. The resulting per-segment
    loudness was:

        seg_01  -22.5 LUFS   seg_02  -27.6   seg_03  -27.5   seg_04  -30.3

    **7.8 LU of spread.** One gain over the joined track -- which is what the
    first version of this module did -- raises the whole film but leaves those
    jumps intact, and the jumps are what make the quieter segments read as thin
    and weak no matter how loud the film is overall. Hence: match the segments,
    then master the join.

    The same measurement shows seg_01 carrying 52% of its energy below 150 Hz
    against 0.2-2.9% for the other three, which is why the high-pass lives here
    rather than only at the end.

    This is ``master`` -- same iteration, same ceiling -- applied to a shorter
    signal. It is a separate name only so the *reason* it runs per segment has
    somewhere to live.

    The shape contract
    ------------------
    ``waveform`` may be (channels, samples) **or** (batch, channels, samples);
    the shape comes back unchanged. Both occur in practice -- ``_join_audio``
    hands over the batch form and ``save_clip`` does too -- so this stays
    shape-agnostic instead of demanding one, and ``master`` already masters a
    batch item by item. A one-item batch is not a special case of anything: it is
    just a segment.

    Where it runs, and where it must not
    ------------------------------------
    It runs **when a segment is saved** (``video_io.save_clip``), so a single
    segment already sits at delivery level when it is played on its own. That is
    the whole point: the work gets reviewed one segment at a time, and a raw
    segment measures 7-8 LU low, which is what reads as thin and weak before the
    film is ever joined. ``_join_audio`` then calls the same entry point per
    piece behind an ``is_mastered`` guard, so a segment an older build left on
    disk still gets repaired while a current one is not shaped twice.

    It must **not** be applied to a handoff tail. The tail is not an excerpt for
    listening; it is the conditioning signal the next segment is rendered
    against, and ``engine.py`` deliberately clamps it so the guide cannot outrun
    its target. Mastering it would move the condition itself, and the following
    segment would then be pinned to audio the film never contained. Both tail
    writes in ``nodes.py`` therefore pass ``master_audio=False``.
    """
    if target_lufs is None:
        target_lufs = profile_target(waveform, sample_rate)
    return master(waveform, sample_rate, target_lufs=target_lufs,
                  ceiling_dbtp=ceiling_dbtp, hp_hz=hp_hz,
                  shape_tone=shape_tone, pre_limit=pre_limit)


# ---------------------------------------------------------------------------
# 高频（8 kHz 以上宽带）噪声爆检测（**只测量、只报告**，一个样本都不改）
#
# 2026-12-04 定案。用户三次反馈"爆音"，母带链侧的原因已经排干净了：
#
#   * 限幅器硬削 —— ``MAX_LIMIT_DB = 4.0`` + 战场档 -8 改 -11 之后，实测
#     ``lim 0.0 dB``（限幅器根本没介入），仍然有爆音；
#   * 接缝二次母带 / 40 ms 数字静音坑 —— 焊接宽度已从 5.1~9.9 ms 压到
#     0.6~1.0 ms，仍然有；
#   * AAC 编码 —— 直接量盘上的 WAV 就有；
#   * 音频 latent 尖峰 —— ``engine.audio_latent_report`` 连续两轮都报
#     absmax 3.0~3.2，离阈值 8 很远。
#
# 最后一项尤其要命：那是渲染路径上**唯一**一条音频质检日志，它说"正常"，
# 于是所有人（包括用户）都以为声音没问题。可盘上的 PCM 实测是这样的 ——
#
#     PROJECT_NAME      seg_01  1 处窗口命中   seg_02  11 处（2 簇）
#     PROJECT_NAME_FIX3 seg_01  0 处           seg_02   8 处（2 簇）
#
# 命中窗口的特征是"能量几乎全在 8 kHz 以上 + 符号每样本翻一次"，也就是
# 贴着奈奎斯特频率的满带宽毛刺，不是任何自然发声（人声辅音、烛火、打击
# 乐都不会把 86~90% 的能量推到 8 kHz 以上）。它来自音频 VAE 的解码本身，
# 和 latent 量级无关，所以 latent 那条日志永远拦不住它。
#
# 判据沿用 ``docs/selfcheck-2026-12-03-v26.md`` §15 里用合成信号验证过的
# 那一套（满幅阶跃瞬态不触发、真噪声爆触发），这里只是把它从"事后脚本"
# 挪进渲染路径，让每段落盘前就有一行可对账的数字。
#
# 刻意**不做成质量门**：噪声爆是采样/解码侧的产物，像素侧没有"原声音"可
# 恢复，任何"顺手修一下"（带通衰减、邻段插值、拷贝对侧声道）都是在伪造声
# 音，而且会把真正的齿音一起削掉。这里只报时刻，重渲哪一段由人决定。
# ---------------------------------------------------------------------------

#: 分析窗长。20 ms = 32 kHz 下 640 样本，够分辨"贴着奈奎斯特的振荡"，
#: 又短到不会被同窗口里的正常语音低频稀释掉高频占比。
BURST_WINDOW_MS = 20.0
#: 窗移 10 ms（50% 重叠）：短毛刺不会正好落在整窗边界上。
BURST_HOP_MS = 10.0
#: 高频分界。正常语音在这里基本没有能量（实测三段成片 50ms 窗的 >8 kHz 占比
#: 中位数只有 0.0000--0.0001），一旦占大头就是数字毛刺。
BURST_HF_HZ = 8000.0
#: 第二道分界，**只用于报告**（不参与判据）：把 8 kHz 以上再切成"贴着奈奎斯特"
#: 与"8--12 kHz 宽带"两半。2026-12-05 拿本轮三段落盘 WAV 逐窗量的结果：
#:     seg_01 7.800s  >8k 61%  >12k 12%  >14k 0.4%   主峰 233 Hz
#:     seg_02 3.510s  >8k 88%  >12k  3%              主峰 ~10 kHz
#:     seg_03 4.790s  >8k 54%  >12k 24%  >14k 3%     主峰 50 Hz
#:     seg_03 8.580s  >8k 62%  >12k 1%  >14k 0%      主峰 10 kHz
#:     seg_04 8.540s  >8k 78%  >12k 18% >14k 3%     主峰 10140 Hz
#: （seg_04 母带前那行还报了 4.410s 一处 62%，落到盘上的 WAV 只有 35% —— 判据的
#:  「高频占比」被 shaping 的 2 kHz 高架削掉后就掉出门槛了，见 ``video_io`` 的
#:  成片口径。两个口径的处数从来不该互相引用。）
#: 也就是说命中窗的能量压在 **8--12 kHz**，不是 16 kHz 邻域 —— 老措辞
#: 「近奈奎斯特」会让人（也包括写注释的我）以为"上一道反镜像低通就能修"，
#: 实测那道低通（>14 kHz）动到的能量不到 3%。这条数字进报告，修不修由人判断。
BURST_HF2_HZ = 12000.0
#: 高频能量占比门限（功率谱，不是幅度谱）。实测噪声爆 0.62~0.92，
#: 正常齿音/烛火 <0.10，中间有整整一个量级的空档。
BURST_HF_SHARE = 0.6
#: 符号翻转率门限：窗口内相邻样本变号的次数占比。纯正弦在奈奎斯特邻域
#: 接近 1.0，语音共振区 <0.2。
BURST_FLIP_RATE = 0.4
#: 太轻的窗口不谈：峰值低于 -34 dBFS 的毛刺听不见，报出来只会淹掉日志。
BURST_MIN_PEAK = 0.02
#: 相邻命中窗合并成"一处"的最大间隔。噪声爆是连续的，跨 30 ms 以上才算
#: 两起独立事件。
BURST_MERGE_MS = 30.0
#: **突出度**的邻域半径：爆窗峰值 ÷ 窗两侧各 150 ms（扣掉窗本身）的 RMS。
#: 这个量不参与判据，只参与报告，理由是被点名的位置**听起来不一定是爆音**：
#: 2026-12-05 拿四段落盘 WAV 逐声道量（``tools/burst_prominence.py``）——
#:     seg_01 7.800s 突出度 2.48   seg_02 3.510s 1.86   seg_02 3.930s 1.27
#:     seg_03 4.790s 1.87   seg_03 7.970s 1.24   seg_03 8.580s **0.95**
#:     seg_04 8.540s **0.36**（峰值 0.074 比邻域 RMS 0.205 还轻，就是一段齿音）
#: 分布是**连续**的（0.36~2.48，中间没有空档），所以不能拿它当门槛——卡 1.0 会连着
#: 把 seg_03 8.580s 这种真毛刺一起漏掉。但它必须写进报告：读者拿到"峰值 0.07"
#: 这个数字并不知道那算响还是算轻，加上"÷邻域 = 0.36"他自己就能判断要不要重渲。
#: 与判据正交的另一层：判据看**频谱**，突出度看**相对响度**。
BURST_NEIGHBOR_MS = 150.0
#: **单侧命中**的指认门槛。判据是逐声道跑的，所以"只有一条腿过门"这件事本身没有信息量
#: —— 必须量另一腿同一时刻到底有没有那颗毛刺，才有资格说"像是我们写坏的"。
#: 2026-12-05 这句话第一次落到真实素材上：seg_05 3.920~3.940s 只报了右腿（突出度 2.3），
#: 老判词据此说"更像写入/交织出了问题，先查本包"。拿检测器自己的窗把两腿都量一遍
#: （``tools/probe_singleleg.py``）：
#:     峰值 L 0.641 / R 0.642（比 0.999）   高频占比 L 0.51 / R 0.55（比 0.93）
#:     rms 比 1.0015（差 0.013 dB）   全文件互相关峰值在 0 lag、逐样本相同的比例 0.0
#: 两腿内容几乎一致，右腿只是运气好过了 60% 那道门。这既不是"声像偏右"，更不是交织坏了
#: —— 真的交织/复制故障有**全文件**特征（两腿互相关峰值不在 0 lag，或本该立体声却逐样本
#: 相同）。
#:
#: ★ 不能拿峰值比或 ``hf_share`` 比来判单侧 —— 那是本轮第一版写法，被合成数据当场否掉
#:   （数字来自 ``tools/scratch_near_threshold.py`` 与 ``tools/probe_singleleg.py``；
#:    「能量比」= 另一腿 ÷ 命中腿在命中窗内 >8 kHz 带通后的 RMS，「相关」= 同一量的互相关）：
#:     A 只往一条腿注入毛刺            能量比 0.000  相关 −0.01  → 真单侧，该指认本包
#:     B 两腿同一颗、另一腿叠 60 Hz    能量比 1.000  相关 1.00   → 同一条毛刺，不该指认
#:         老口径在那里看到的是 hf_share 比 0.47、峰值比 1.89 —— 低频把高频占比稀释下去
#:         （这正是判据漏掉一条腿的原因）、把原始峰抬上来，两个都是**内容差**不是**毛刺差**
#:     F 两腿同一颗、音量只剩 0.2~0.3  能量比 0.20~0.30 相关 1.00 → 同源，靠相关挡住
#:     真实 seg_05 3.920s              能量比 0.922  相关 0.42   → 同源，不该指认本包
#: 唯一稳的量是**带通（>8 kHz）之后的波形本身**。``BURST_SOLO_HF_ENERGY_RATIO`` 取在
#: A(0.000) 与 B/真实素材(0.92~1.00) 中间的空档上，并且还要求互相关也低
#: （``BURST_SOLO_HF_CORR``）才算单侧 —— F 那种「衰减但同源」的声像差异能量比能低到 0.2，
#: 只有第二道能挡住它。两条比值都不参与爆音判定，只决定判词说哪一句。
BURST_SOLO_HF_ENERGY_RATIO = 0.5
BURST_SOLO_HF_CORR = 0.6


def _burst_channels(waveform):
    """把 (C,N) / (B,C,N) / (N,) / 嵌套 list 拆成**逐声道**的一维 float64 列表。

    拿不到信号（形状不认识、太短）返回 ``None``。某条声道整条非有限就丢掉那条
    （NaN/Inf 另有守卫去报，别在这儿给假结论），全丢光也返回 ``None``。
    """
    try:
        x = np.asarray(waveform, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if x.ndim == 1:
        x = x.reshape(1, -1)
    elif x.ndim == 3:
        x = x[0]
    if x.ndim != 2 or x.shape[-1] < 16:
        return None
    chans = [np.asarray(row, dtype=np.float64) for row in x
             if np.isfinite(row).all()]
    return chans or None


def _leg_window_stats(trace, rate, win, hop, hf_hz, start_s, end_s,
                      hf2_hz=BURST_HF2_HZ):
    """一条轨迹在 ``[start_s, end_s]`` 区间（含压到区间边缘的窗）里的最大窗量。

    只为**归因**存在：``noise_bursts`` 逐声道跑判据，另一条腿没过门时报告里就只剩
    "仅左/右声道"五个字，而读者需要知道另一腿是**真的没有**还是**差一点**。返回
    ``{"peak","hf_share","hf_share_12k","flip_rate","windows"}``，铺不开窗就 None。
    判据本身一行都不看这个结果。
    """
    trace = np.asarray(trace, dtype=np.float64)
    count = 1 + (trace.shape[-1] - int(win)) // int(hop)
    if count < 1:
        return None
    starts = np.arange(count) * int(hop)
    a = int(round(float(start_s) * float(rate)))
    b = int(round(float(end_s) * float(rate)))
    keep = np.flatnonzero((starts < b) & (starts + int(win) > a))
    if keep.size == 0:
        return None
    idx = starts[keep][:, None] + np.arange(int(win))[None, :]
    frames = trace[idx]
    spec = np.abs(np.fft.rfft(frames * np.hanning(int(win)), axis=1)) ** 2
    freqs = np.fft.rfftfreq(int(win), 1.0 / float(rate))
    total = spec.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total > 0.0,
                         spec[:, freqs >= float(hf_hz)].sum(axis=1) / total, 0.0)
        share2 = np.where(total > 0.0,
                          spec[:, freqs >= float(hf2_hz)].sum(axis=1) / total, 0.0)
    flip = (np.diff(np.signbit(frames), axis=1) != 0).mean(axis=1)
    return {"peak": float(np.abs(frames).max()),
            "hf_share": float(share.max()), "hf_share_12k": float(share2.max()),
            "flip_rate": float(flip.max()), "windows": int(keep.size)}


def _band_high(trace, rate, hf_hz=BURST_HF_HZ):
    """把 ``hf_hz`` 以下清零再逆变换。**只用来量，绝不写回任何信号。**

    判「另一腿到底有没有这颗毛刺」必须拿带通后的波形比：毛刺就在高频，而
    ``hf_share`` 会被同窗的低频内容稀释、原始峰值会被低频内容抬高 —— 拿这两个数
    判单侧，实测会把「两腿同一条毛刺」误说成「只有一只耳朵有」（见
    ``BURST_SOLO_HF_ENERGY_RATIO`` 的三组实测）。
    """
    x = np.asarray(trace, dtype=np.float64)
    if x.size < 8:
        return np.zeros_like(x)
    spec = np.fft.rfft(x)
    spec[np.fft.rfftfreq(x.size, 1.0 / float(rate)) < float(hf_hz)] = 0.0
    return np.fft.irfft(spec, n=x.size)


def _burst_leg_hf(hit, chans, rate, hf_hz=BURST_HF_HZ, ref=None):
    """命中窗内每条腿的 >``hf_hz`` 成分：能量 + 与参考腿的互相关。

    窗两侧各留半个窗的余量（``pad``）：毛刺被切在中间会让两腿的相位对不上，
    互相关假低。``ref`` 传命中腿，返回 ``{i: {"rms", "corr"}}``，长度不够铺窗就 None。
    """
    traces = [np.asarray(t, dtype=np.float64) for t in chans]
    n = min(int(t.shape[-1]) for t in traces)
    a = int(round(float(hit["start"]) * float(rate)))
    b = int(round(float(hit["end"]) * float(rate)))
    pad = max(16, (b - a) // 2)
    a, b = max(0, a - pad), min(n, b + pad)
    if b - a < 32:
        return None
    legs = [_band_high(t[a:b], rate, hf_hz) for t in traces]
    loud = int(ref) if ref is not None and 0 <= int(ref) < len(legs) else int(
        max(range(len(legs)), key=lambda i: float(np.sqrt(np.mean(legs[i] ** 2)))))
    out = {}
    for i, l in enumerate(legs):
        rms = float(np.sqrt(np.mean(l ** 2)))
        if i == loud:
            out[i] = {"rms": rms, "corr": 1.0}
            continue
        den = float(np.linalg.norm(l) * np.linalg.norm(legs[loud]))
        out[i] = {"rms": rms,
                  "corr": float(np.dot(l, legs[loud]) / den) if den > 1e-12 else 0.0}
    return out


def _burst_solo_share(hit):
    """命中只有一条腿时，量另一腿**同一时刻到底有没有这颗毛刺**。

    返回 ``{"rms_ratio","corr","quiet_peak_ratio","quiet_hf_share"}``，``solo`` 字段给
    结论：带通后另一腿的能量 ≤ 命中腿的 ``BURST_SOLO_HF_ENERGY_RATIO`` **且**互相关
    ≤ ``BURST_SOLO_HF_CORR`` 才算「真单侧」（另一腿没有这颗毛刺 → 指向写入/交织）；
    带通后两腿同源或只差音量，就是「同一条毛刺、另一腿没过门」，不该指认本包。
    量不到（调用方手拼的命中、单声道输入）返回 None —— 没量过就不改判词，保持旧措辞。
    """
    stats = hit.get("leg_stats") or {}
    hf = hit.get("leg_hf") or {}
    chs = list(hit.get("channels") or [])
    if len(stats) < 2 or len(hf) < 2 or len(chs) != 1:
        return None
    loud, quiet = hf.get(chs[0]), next((v for k, v in sorted(hf.items())
                                        if k not in chs), None)
    loud_stats = stats.get(chs[0])
    quiet_stats = next((v for k, v in sorted(stats.items()) if k not in chs), None)
    if not loud or not quiet or not loud_stats or not quiet_stats:
        return None
    rms_ratio = float(quiet["rms"]) / max(float(loud["rms"]), 1e-12)
    return {"rms_ratio": rms_ratio, "corr": float(quiet.get("corr", 0.0)),
            "quiet_peak_ratio": float(quiet_stats["peak"]) /
            max(float(loud_stats["peak"]), 1e-9),
            "quiet_hf_share": float(quiet_stats["hf_share"]),
            "loud_hf_share": float(loud_stats["hf_share"]),
            "solo": rms_ratio <= BURST_SOLO_HF_ENERGY_RATIO
            and float(quiet.get("corr", 0.0)) <= BURST_SOLO_HF_CORR}


def _burst_shape(waveform):
    """把任意形状统一成单条一维 float64（各声道均值）；拿不到就 None。

    ★ 这函数只留给"要一条轨迹"的场合（响度、母带侧）。**判噪声爆不能用它的输出
    当唯一依据**：均值把两声道各 30 ms 的单侧毛刺压低 6 dB，实测一条腿 0.55 峰值的
    注入爆，混音后检不出来（tools/verify_burst_channels.py 的 seg_B 就是这个反例）。
    爆音检测走 :func:`noise_bursts` 的逐声道口径。
    """
    chans = _burst_channels(waveform)
    if chans is None:
        return None
    return np.mean(np.stack(chans, axis=0), axis=0)


def _bursts_1d(trace, rate, win, hop, hf_hz, hf_share, flip_rate,
               min_peak, merge_ms, hf2_hz=BURST_HF2_HZ):
    """对**一条**一维轨迹跑窗式判据，返回按时间升序的命中区间（不含声道标注）。

    `trace` 是整条信号的一维切片，这里就地铺窗：`(count, win)`。判据本身和
    拆分前逐字一致，唯一变化是"跑在谁身上"。

    除了判据用的 ``hf_share``（>``hf_hz``），另外量一份 ``hf_share_12k``
    （>``hf2_hz``）**只为报告**：判据把 8 kHz 以上整块看成一个数，读者就没法知道
    这颗毛刺到底是"贴着奈奎斯特"还是"8--12 kHz 宽带" —— 而这两者的修法完全不同
    （前者一道反镜像低通就能压掉，后者压不动，见 ``BURST_HF2_HZ`` 的实测表）。
    """
    count = 1 + (trace.shape[-1] - win) // hop
    idx = (np.arange(win)[None, :] + hop * np.arange(count)[:, None])
    frames = trace[idx]                                     # (count, win)
    peak = np.abs(frames).max(axis=1)
    spec = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1)) ** 2
    freqs = np.fft.rfftfreq(win, 1.0 / rate)
    total = spec.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(total > 0.0,
                         spec[:, freqs >= float(hf_hz)].sum(axis=1) / total,
                         0.0)
        share2 = np.where(total > 0.0,
                          spec[:, freqs >= float(hf2_hz)].sum(axis=1) / total,
                          0.0)
    flip = (np.diff(np.signbit(frames), axis=1) != 0).mean(axis=1)
    hit = (peak >= float(min_peak)) & (share > float(hf_share)) \
        & (flip > float(flip_rate))
    where = np.flatnonzero(hit)
    if where.size == 0:
        return []
    gap = max(1.0, float(merge_ms) * rate / 1000.0) / float(hop)
    out = []
    group = [int(where[0])]
    for k in where[1:]:
        if int(k) - group[-1] <= gap:
            group.append(int(k))
        else:
            out.append(group)
            group = [int(k)]
    out.append(group)
    bursts = []
    neighbor = int(round(BURST_NEIGHBOR_MS * rate / 1000.0))
    for group in out:
        g = np.asarray(group)
        start = g[0] * hop / rate
        end = (g[-1] * hop + win) / rate
        # 突出度：爆窗峰值 ÷ 两侧邻域 RMS（邻域扣掉窗本身，否则分子给自己加分母）。
        # trace 是一维切片，长度与率都用样本轴，别再乘一次 1000。
        a = max(0, int(round(start * rate)))
        b = min(trace.shape[-1], int(round(end * rate)))
        pool = np.concatenate([trace[max(0, a - neighbor):a],
                               trace[b:b + neighbor]])
        base = float(np.sqrt(np.mean(pool ** 2))) if pool.size else 0.0
        bursts.append({
            "start": float(start), "end": float(end),
            "windows": int(g.size),
            "peak": float(peak[g].max()),
            "hf_share": float(share[g].max()),
            "hf_share_12k": float(share2[g].max()),
            "flip_rate": float(flip[g].max()),
            "neighbor_rms": base,
            "prominence": (float(peak[g].max()) / base) if base > 1e-9
            else float("inf"),
            "rms_dbfs": float(20.0 * math.log10(
                max(float(np.sqrt((frames[g] ** 2).mean())), 1e-9))),
        })
    return bursts


def _burst_setup(waveform, sample_rate, window_ms=BURST_WINDOW_MS,
                 hop_ms=BURST_HOP_MS):
    """``noise_bursts`` 的"这批改得了吗"前置：能测返回 ``(chans, rate, win, hop)``。

    ★ 2026-12-05（第 7 轮）：这些门槛以前埋在 :func:`noise_bursts` 肚子里，函数对
      "扫过且没命中"和"压根没扫"都返回空列表 —— 调用方只能把前者当后信用。现在门槛
      单独可查（:func:`noise_bursts_can_measure`），空列表的含义才干净。
    """
    try:
        rate = float(sample_rate or 0.0)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rate) or rate <= 0.0:
        return None
    chans = _burst_channels(waveform)
    if chans is None:
        return None
    try:
        win = int(round(float(window_ms) * rate / 1000.0))
        hop = max(1, int(round(float(hop_ms) * rate / 1000.0)))
    except (TypeError, ValueError, OverflowError):
        return None
    if win < 16:
        return None                # 窗短到铺不出像样的 FFT，别给假结论
    if all(int(trace.shape[-1]) < win for trace in chans):
        return None                # 信号比一个窗还短：一条判据都没跑过
    return chans, rate, win, hop


def noise_bursts_can_measure(waveform, sample_rate, window_ms=BURST_WINDOW_MS,
                             hop_ms=BURST_HOP_MS):
    """这批样本**能不能**跑爆音判据。``False`` = 没测过，**不等于**没有爆音。"""
    return _burst_setup(waveform, sample_rate, window_ms, hop_ms) is not None


def noise_bursts(waveform, sample_rate, window_ms=BURST_WINDOW_MS,
                 hop_ms=BURST_HOP_MS, hf_hz=BURST_HF_HZ,
                 hf_share=BURST_HF_SHARE, flip_rate=BURST_FLIP_RATE,
                 min_peak=BURST_MIN_PEAK, merge_ms=BURST_MERGE_MS):
    """定位 8 kHz 以上的宽带噪声爆，返回按时间升序的 ``[{"start","end","channels",...}, ...]``。

    命中条件（三条同时成立，缺一不可）：窗口峰值 >= ``min_peak``、
    ``hf_hz`` 以上的功率占比 > ``hf_share``、符号翻转率 > ``flip_rate``。
    返回值里每处给出起止秒、命中窗数、峰值、最大高频占比和最大翻转率，
    够写日志也够人工复核。另外给 ``prominence`` / ``neighbor_rms``（爆窗峰值 ÷
    两侧各 150ms 的 RMS）—— **只报不判**，见 :data:`BURST_NEIGHBOR_MS` 的实测分布。

    ★ **逐声道**跑判据，再把同一时刻的命中并成一条，`channels` 记下命中落在哪几条腿。
    早先是先把两声道求均值再测，那样单侧毛刺会被压低 6 dB：合成反例里一条腿注入
    0.55 峰值的近奈奎斯特爆，均值口径直接漏检（tools/verify_burst_channels.py seg_B）。
    漏掉的那一类恰好是"可能是我们自己写坏"的那一类，不能瞎。单声道输入行为不变。

    只读：不改输入、不写回。拿不到信号（太短、非有限、形状不认识）一律
    返回空列表 —— 空列表**分不清**"没测"与"测了且干净"，要分清就问
    :func:`noise_bursts_can_measure`（调用方必须问，别把"没测"当"通过"）。
    """
    setup = _burst_setup(waveform, sample_rate, window_ms, hop_ms)
    if setup is None:
        return []
    chans, rate, win, hop = setup
    args = (rate, win, hop, hf_hz, hf_share, flip_rate, min_peak, merge_ms)
    tagged = []
    for i, trace in enumerate(chans):
        if win > trace.shape[-1]:
            continue
        for hit in _bursts_1d(trace, *args):
            hit["channels"] = [i]
            tagged.append(hit)
    if not tagged:
        return []
    pad = float(merge_ms) / 1000.0
    merged = []
    for hit in sorted(tagged, key=lambda d: (d["start"], d["end"])):
        prev = merged[-1] if merged else None
        if prev is not None and hit["start"] <= prev["end"] + pad:
            prev["end"] = max(prev["end"], hit["end"])
            prev["windows"] = max(prev["windows"], hit["windows"])
            prev["peak"] = max(prev["peak"], hit["peak"])
            prev["hf_share"] = max(prev["hf_share"], hit["hf_share"])
            prev["hf_share_12k"] = max(prev.get("hf_share_12k", 0.0),
                                       hit.get("hf_share_12k", 0.0))
            prev["flip_rate"] = max(prev["flip_rate"], hit["flip_rate"])
            prev["rms_dbfs"] = max(prev["rms_dbfs"], hit["rms_dbfs"])
            # 突出度连同它的分母一起搬：取"最像孤立冲击的那条腿"，这样报告里的
            # 数字是同一声道量出来的，不会拿 A 腿的峰值除 B 腿的底噪。
            if hit.get("prominence", 0.0) >= prev.get("prominence", 0.0):
                prev["prominence"] = hit.get("prominence", 0.0)
                prev["neighbor_rms"] = hit.get("neighbor_rms", 0.0)
            prev["channels"] = sorted(set(prev["channels"]) | set(hit["channels"]))
        else:
            merged.append(dict(hit, channels=list(hit["channels"])))
    if len(chans) >= 2:
        # 只有多腿输入才谈得上"单侧"。给每条命中补一份**全部腿**的同窗量，
        # 判词才有据可引（见 BURST_SOLO_PEAK_RATIO 的实测）。开销是命中窗那几个
        # FFT，跟整段扫描比可以忽略。
        for hit in merged:
            hit["leg_stats"] = {i: _leg_window_stats(t, rate, win, hop, hf_hz,
                                                     hit["start"], hit["end"])
                                for i, t in enumerate(chans)}
            chs = list(hit.get("channels") or [])
            hit["leg_hf"] = _burst_leg_hf(hit, chans, rate, hf_hz,
                                          ref=chs[0] if len(chs) == 1 else None)
    return merged


def noise_burst_note(bursts, sample_rate, duration_s=None, label="", channels=None):
    """把 :func:`noise_bursts` 的结果翻成一行可执行的中文告警；没命中就 None。

    措辞刻意把"这不是响度问题"写进去：本包音频侧的历史修复全在响度与限幅上，
    用户看到"爆音"二字很容易以为又是削顶。这里直接给出该重渲哪一段。

    `channels` 传进来（调用方从波形形状拿）才能报**单侧命中**：只有左/右一条腿响的
    毛刺不是模型发声的方式，那是写入或交织出问题的形状，值得单独点名。不传就从命中
    里推，推不出（所有命中都只见声道 0）就不瞎猜 —— 单声道输入措辞与以前逐字一致。

    ★ 2026-12-05：那句"值得单独点名"现在**要先量另一腿**才说。多腿输入时
      :func:`noise_bursts` 会给每条命中补 ``leg_stats``（同窗逐窗量）和 ``leg_hf``
      （命中窗 >8 kHz 带通后的能量与互相关）。带通之后两腿同源，就改报"只有 X 腿过门 +
      同一条毛刺"，不再指认写入/交织；另一腿确实没有这颗毛刺（同时满足
      ``BURST_SOLO_HF_ENERGY_RATIO`` 与 ``BURST_SOLO_HF_CORR``）才继续点名本包。
      动因是 seg_05 3.920s 第一次以"单侧"落到真实素材，而带通之后两腿能量比 0.92 ——
      老判词会在一份没坏的文件上指控本包。没有 ``leg_hf`` 的命中（调用方手拼）仍走旧措辞。

    ★ 2026-12-04 两处措辞是被实测改掉的，不是润色：
      * 原来写"母带链改不动它" —— 错。同一颗种子 seg_01 母带前混音口径 2 处（0.87 /
        0.62），落盘 WAV 只剩 1 处（0.508），母带确实会改它，所以那句改成"压小一点、
        去不掉源头"，也正因为如此才需要**成片口径**那一行（见 ``video_io``）。
      * 原来只写"只能重渲点名这几段" —— 不完整。seg_02 跨轮复现到毫秒（3.510~3.540 /
        3.940~4.010，混音口径峰值 0.266/0.276 → 0.276/0.287），所以不换种子的重渲
        （用户手点"再运行一次"）白烧显卡；QC 修复路径本来就换种子，那句话只在那条路上成立。

    ★ 2026-12-13 那句"且要换种子"也被实测削掉了一半：**换种子只挪位置，不消命中**。
      曹贼的性价比 seg_02（12.25 s）同一份判据量了四次 —— v7 首轮 6.080/8.170/9.240、
      v7 落盘那份（seed 360841760520630）6.670/8.290/9.380、v8q（seed 326993）
      6.600/8.190/9.230、v9（链上种子 307047 → 419002，整段重渲）6.860/8.160/9.150。
      三个不同种子，**每次都是 3 处**，只在 6.1~6.9 / 8.2~8.4 / 9.2~9.4 s 之间漂 ——
      命中跟着这段的台词瞬态走，不是随机撒。所以判词现在写成"必须换种子（否则逐比特复现）
      + 换种子不保证消掉"，别再让人以为点一次重渲就干净了。同一轮还实测到母带把毛刺**顶高**：
      v9 seg_02 母带日志 ``增益 +10.5 dB, lim 3.1 dB``，母带前 0.26 → 成片 0.84、
      突出度 1.5 → 3.1（语音被限幅压回、毛刺没压），所以"顶多把它压小一点"也不成立。
      复量脚本 ``diag/burst_gain.py``（落盘的 ``segNN.wav`` 就是母带**后**那份，
      与 ``segNN.mp4`` 的声轨同数值，别拿它当原稿；同一份文件被断点渲染重复量两次时，
      日志里会出现两行一模一样的数字 —— 那是**复用**，不是"换种子也能复现"的证据，
      2026-12-13 的 03:20 与 04:17 两行就是这个形状）。
    """
    if not bursts:
        return None
    span = ("（本段 %.2fs）" % float(duration_s)) if duration_s else ""
    heard = int(channels) if channels else max(
        (max(item.get("channels") or [0]) for item in bursts), default=0) + 1
    names = {0: "左", 1: "右"}
    parts = []
    solo = 0
    near = 0
    for item in bursts[:6]:
        chs = list(item.get("channels") or [])
        tag = ""
        if heard >= 2 and len(chs) == 1:
            name = names.get(chs[0], "声道%d" % chs[0])
            lone = _burst_solo_share(item)
            if lone is None:
                # 没量过另一腿（调用方手拼的命中）：照旧措辞，宁可信其有。
                tag = "，仅%s声道" % name
                solo += 1
            elif lone["solo"]:
                tag = ("，仅%s声道（另一腿 >8k 带通后能量只有 %.0f%%、相关 %.2f）"
                       % (name, 100.0 * lone["rms_ratio"], lone["corr"]))
                solo += 1
            else:
                tag = ("，只有%s腿过门（另一腿带通后能量 %.0f%%、相关 %.2f —— 毛刺在，"
                       "只是没过门）"
                       % (name, 100.0 * lone["rms_ratio"], lone["corr"]))
                near += 1
        prom = item.get("prominence")
        prom_txt = ""
        if prom is not None:
            prom_txt = "突出度%s" % ("∞" if not math.isfinite(prom) else "%.1f" % prom)
        parts.append("%.3f~%.3fs 峰值%.2f 高频占%.0f%%（其中>%.0fk %.0f%%）%s%s"
                     % (item["start"], item["end"], item["peak"],
                        item["hf_share"] * 100.0, BURST_HF2_HZ / 1000.0,
                        item.get("hf_share_12k", 0.0) * 100.0, prom_txt, tag))
    more = "" if len(bursts) <= 6 else "，另有 %d 处" % (len(bursts) - 6)
    solo_note = (
        "。其中 %d 处另一腿带通（>8 kHz）之后确实没有这颗毛刺（能量比、互相关都极低）—— "
        "模型不会只往一只耳朵里塞毛刺，这形状指向本包的写入/交织，先查本包再重渲"
        % solo) if solo else ""
    near_note = (
        "。其中 %d 处只有一条腿过门，但**说不了「另一腿没有这颗毛刺」**：要另一腿带通后能量不到"
        "命中腿的一半、且带通波形互相关也低，才敢指认单侧（门槛 %d%% / %.2f，逐处的数字在括号里）。"
        "没过门那条更可能是被同窗的低频内容把高频**占比**稀释下去了 —— 不是「只有一只耳朵有毛刺」，"
        "**不指向写入/交织**。★ 互相关不能当免责证据：毛刺只有几毫秒，带通窗里其余高频内容主导相关，"
        "2026-12-05 实测 seg_05 3.920s 两腿带通能量比 0.92（明显同源），相关却只有 0.42 —— 老判词只看"
        "占比，在那份**没有坏**的文件上会指认错人。真要查交织看的是全文件特征：两腿互相关峰值不在 "
        "0 lag，或本该立体声却逐样本相同。"
        % (near, 100.0 * BURST_SOLO_HF_ENERGY_RATIO, BURST_SOLO_HF_CORR)) if near else ""
    band_note = (
        "。★ 括号里另给 >%.0f kHz 的占比，是因为判据只看 8 kHz 以上整块，读者分不出"
        "毛刺贴着奈奎斯特还是压在 8--12 kHz —— 2026-12-05 实测五段成片 8 处命中，命中窗的 "
        ">12 kHz 只有 1--32%%、>14 kHz ≤3%%，也就是**反奈奎斯特低通修不动它**，"
        "别照老名字去加那道滤波器。" % (BURST_HF2_HZ / 1000.0,))
    prom_note = (
        "。★ 「突出度」= 爆窗峰值 ÷ 窗两侧各 %.0fms 的 RMS，**只报不判**：2026-12-05 实测"
        "五段 8 处命中连续落在 0.6--2.9，中间没有空档，所以拿它卡门槛会连着漏掉真毛刺；"
        "最低那处（seg_04 8.540s，突出度 0.6）峰值 0.11，比它窗两侧邻域的 RMS（0.2 上下）"
        "还轻 —— 那是齿音不是爆音。**重渲前先听**：MARQUEE_BURST_CLIP=1 会把命中窗"
        "连上下文写成 WAV 放在成片旁边。" % (BURST_NEIGHBOR_MS,)
    ) if any(item.get("prominence") is not None for item in bursts) else ""
    return ("%s检出 %d 处高频噪声爆%s：%s%s。判据是窗口能量 %.0f%% 以上压在 "
            "%.1f kHz 之外且符号逐样本翻转 —— 这是音频 VAE 解码出来的毛刺，"
            "不是响度或限幅问题（限幅器管的是整段天花板，既造不出也消不掉它：2026-12-13 "
            "v9 seg_02 实测 lim 3.1 dB 确实介入了，毛刺照旧）；母带链改的只是它**量起来的"
            "样子**，两个方向都实测过 —— 压小见过（2026-12-05 一处 0.87→0.548，掉下去的"
            "是高频占比这一项判据，毛刺本身没变小），顶高也见过（2026-12-13 v9 seg_02 "
            "归一 +10.5 dB 后 0.26→0.84、突出度 1.5→3.1：邻域语音被限幅压回、毛刺没压）。"
            "源头在音频 VAE 解码，本包只测不改；要动它只能重渲点名这几段，**且必须换种子**"
            "（同种子换一轮，命中位置照旧分毫不差 —— 2026-12-04 实测跨轮复现到毫秒）—— "
            "但换种子只挪位置、**不保证消掉**：同一段 seg_02 跨 v7/v8q/v9 换过 "
            "3 个种子，命中恒为 3 处，只在 6.1~6.9 / 8.2~8.4 / 9.2~9.4s 之间漂。换完种子"
            "请走**全部渲染** —— 断点渲染在除种子外缓存键一致时会沿用记录里的旧种子、"
            "把这段原样复用，见 MARQUEE_RESUME_ADOPT_SEED）%s%s%s%s"
            % (label, len(bursts), span, "、".join(parts), more,
               BURST_HF_SHARE * 100.0, BURST_HF_HZ / 1000.0, solo_note, near_note,
               band_note, prom_note)).replace("。。", "。")


# ---------------------------------------------------------------------------
# 低频独大 / 谐波带缺失（★ 2026-12-08）。**只测量、只报告**，一个样本都不改。
#
# 动因：用户报「除了台词人声，背景乐拟音崩了」。母带链确实会把它压得更低
# （``shape`` 的三刀、预限幅硬削、分类器按幅度谱判错档），但**源头不在母带** ——
# 母带前的原稿就已经是这样了。实测 v2 会话四段 1.625 s 原始尾巴：
#
#     20~150 Hz 功率占 72.1 / 69.0 / 65.3 / 41.4 %
#     600~3000 Hz 功率占 0.25 / 0.34 / 0.18 / 1.62 %
#     低频带主峰 66.5 / 67.1 / 67.1 / 67.1 Hz
#
# 同一节点包另一次会话（PROJECT_NAME_FIX3）的原始尾巴是 3.0~6.9 % / 1.3~17.0 %，
# 主峰 173~253 Hz。也就是说模型在 v2 那次**根本没吐出音乐与拟音的谐波**，只吐了
# 一条 67 Hz 的持续低音。母带链修不出不存在的东西，所以这条判据的作用是：让退化
# 在**落盘之前**就在日志里有一行可对账的数字，别再靠人耳在成片里发现。
#
# 判据（逐窗，两条同时成立）：20~150 Hz 功率占比 ≥ ``COLLAPSE_LOW_SHARE`` 且
# 600~3000 Hz 功率占比 ≤ ``COLLAPSE_MID_SHARE``。这两条一旦成立，低/中能量比
# 自动 ≥ 11.8 dB（0.30 ÷ 0.02 = 15），所以不必再单列一条比值门槛。
#
# 刻意**不做成质量门**，理由与 ``noise_bursts`` 同：低频独大本身不是错误信号 ——
# 一段只有「门被踹开、门板撞墙」的镜头在音乐进来之前就是这个形状。所以报告里必须
# 同时给出**命中窗占全段的比例**与**低频主峰频率**，由人判断：
#   * 零星几窗 + 主峰到处跑 → 就是冲击音效，别当故障；
#   * 两成以上的窗 + 主峰钉在同一个频率（v2：34~65 % 的窗、66~68 Hz）→ 退化。
# ---------------------------------------------------------------------------

#: 分析窗长。0.5 s 在 32 kHz 下是 16000 样本（2 Hz 分辨率），够把「这一小段只有
#: 低频」和「这一小段有台词」分开；比 20 ms 的噪声爆窗长得多，因为这里量的是
#: **占比**而不是瞬态，窗太短会被单个音节的共振峰带着跑。
COLLAPSE_WINDOW_S = 0.5
#: 低频带上界。``profile_target`` 用的是同一条 150 Hz 线（见 ``_band_energy_ratio``
#: 的口径），这里沿用，两处数字才能互相引用。
COLLAPSE_LOW_HZ = 150.0
#: 谐波带：音乐与拟音的泛音、人声的清晰度都在这里。600~3000 Hz 这个区间取自
#: 母带归因时用的同一组频带（v2 原稿这里只有 0.18~1.62 %，FIX3 是 1.3~17.0 %）。
COLLAPSE_MID_LO_HZ = 600.0
COLLAPSE_MID_HI_HZ = 3000.0
#: 低频占比门槛。v2 原稿尾巴最低的一段是 41.4 %，FIX3 最高的一段是 6.9 % ——
#: 中间有整整 34 个百分点。
COLLAPSE_LOW_SHARE = 0.30
#: 谐波带占比门槛。v2 原稿尾巴最高 1.62 %；FIX3 seg_01 母带后逐窗量出来的「低频
#: 独大」窗是 2.4~4.4 %（冲击音效），只有 1 窗（5.00s，0.20 %）掉到这条线以下。
COLLAPSE_MID_SHARE = 0.02
#: 命中窗占全段多少才报警。v2 五段母带后逐窗量是 34~65 %；FIX3 seg_01 那一窗是
#: 1/24 = 4 %，FIX3 seg_02~05 是 0 %。门槛放在 20 %，是为了让「零星几窗冲击音效」
#: 闭嘴、让「整段塌成一条低音」开口。
COLLAPSE_REPORT_SHARE = 0.20
#: 至少两个窗才谈得上「占比」。比一个窗还短的信号返回 ``None``（没测成）。
COLLAPSE_MIN_WINDOWS = 2


def _collapse_channels(waveform):
    """把 (B,C,N)/(C,N)/(N,) 统一成 (C,N)；不认识就 ``None``。"""
    try:
        x = np.asarray(waveform, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if x.ndim == 3:
        x = x[0]
    elif x.ndim == 1:
        x = x[np.newaxis, :]
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[-1] < 1:
        return None
    if not np.isfinite(x).all():
        return None
    return x


def _collapse_window_stats(win, sample_rate):
    """一个窗的 (低频占比, 谐波带占比, 低频带主峰 Hz)。"""
    mono = np.mean(win, axis=0)
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(mono.shape[-1], 1.0 / float(sample_rate))
    total = float(spec.sum())
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    low_mask = (freqs >= 20.0) & (freqs <= COLLAPSE_LOW_HZ)
    low = float(spec[low_mask].sum()) / total
    mid_mask = (freqs >= COLLAPSE_MID_LO_HZ) & (freqs <= COLLAPSE_MID_HI_HZ)
    mid = float(spec[mid_mask].sum()) / total
    peak = float(freqs[int(np.argmax(np.where(low_mask, spec, 0.0)))])
    return low, mid, peak


def spectrum_collapse(waveform, sample_rate, window_s=COLLAPSE_WINDOW_S):
    """逐窗量「低频独大 + 谐波带缺失」，返回测量字典；**测不了返回 None**。

    ``None`` 与 ``{"collapsed": False, ...}`` 是两回事：前者是没跑成判据（形状
    不认识、采样率不合法、比两个窗还短、含非有限值），后者是跑了且干净。调用方
    必须分开报 —— 这是 ``noise_bursts`` 那一课（空列表曾经同时表示「没测」与
    「测了且干净」）在这里的等价写法。

    返回键：``windows`` / ``hits`` / ``share``（命中窗占比）/ ``collapsed``（是否
    过报警门槛）/ ``ranges``（合并后的命中时间段，升序）/ ``peak_hz``（命中窗低频
    主峰的中位数）/ ``low_share`` / ``mid_share``（命中窗的中位数）。命中为 0 时
    三个中位数是 0.0。
    """
    try:
        rate = float(sample_rate or 0.0)
        win_s = float(window_s)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(rate) or rate <= 0.0:
        return None
    if not math.isfinite(win_s) or win_s <= 0.0:
        return None
    x = _collapse_channels(waveform)
    if x is None:
        return None
    win = int(round(win_s * rate))
    if win < 16:
        return None
    count = int(x.shape[-1]) // win
    if count < COLLAPSE_MIN_WINDOWS:
        return None
    hits, lows, mids, peaks = [], [], [], []
    for k in range(count):
        low, mid, peak = _collapse_window_stats(x[:, k * win:(k + 1) * win], rate)
        if low >= COLLAPSE_LOW_SHARE and mid <= COLLAPSE_MID_SHARE:
            hits.append(k)
            lows.append(low)
            mids.append(mid)
            peaks.append(peak)
    ranges = []
    for k in hits:
        if ranges and k == ranges[-1][1]:
            ranges[-1][1] = k + 1
        else:
            ranges.append([k, k + 1])
    share = float(len(hits)) / float(count)
    return {
        "windows": count,
        "hits": len(hits),
        "share": share,
        "collapsed": share >= COLLAPSE_REPORT_SHARE,
        "ranges": [(a * win_s, b * win_s) for a, b in ranges],
        "peak_hz": float(np.median(peaks)) if peaks else 0.0,
        "low_share": float(np.median(lows)) if lows else 0.0,
        "mid_share": float(np.median(mids)) if mids else 0.0,
        "window_s": win_s,
    }


def spectrum_collapse_note(report, label=""):
    """把 :func:`spectrum_collapse` 的结果翻成一行中文告警；没触发返回 ``None``。

    措辞刻意不说「母带链修不好」—— 母带链**能**把它压得更低（``shape`` 的 +2 dB
    低架与两刀 −3.5 dB、预限幅硬削、分类器判错档），这一轮已经把那三处改掉了；
    修不出的是模型压根没吐出来的谐波。所以这里点名的是**重渲**与**换种子**，
    并且把命中比例与主峰频率一并给出，让「这是冲击音效还是退化」由数字决定。
    """
    if not report or not report.get("collapsed"):
        return None
    ranges = report.get("ranges") or []
    parts = ["%.2f~%.2fs" % (a, b) for a, b in ranges[:6]]
    more = "" if len(ranges) <= 6 else "，另有 %d 段" % (len(ranges) - 6)
    return ("%s检出低频独大 / 谐波带缺失：%.0f%% 的窗（%d/%d，窗长 %.1fs）里 "
            "20~150 Hz 功率占 %.0f%% 而 600~3000 Hz 只占 %.2f%%，低频主峰钉在 "
            "%.0f Hz 附近 —— %s%s。★ 这**不是**响度或限幅问题，母带链也修不出"
            "模型没吐出来的谐波（母带前的原稿就已经是这个形状）；能做的只有换种子"
            "重渲这几段。★ 判据本身分不清「只有冲击音效的镜头」与「整段塌成一条"
            "低音」：前者是零星几窗、主峰到处跑，后者是两成以上的窗、主峰钉在同一个"
            "频率（门槛 %.0f%%）。先听再决定要不要重渲。"
            % (label, 100.0 * report["share"], report["hits"], report["windows"],
               report["window_s"], 100.0 * report["low_share"],
               100.0 * report["mid_share"], report["peak_hz"],
               "、".join(parts) or "（无）", more,
               100.0 * COLLAPSE_REPORT_SHARE))


# ---------------------------------------------------------------------------
# 成片级体检（join 之后）
# ---------------------------------------------------------------------------
#
# 包里原有的每一个音频检查都跑在**单段**上：noise_bursts / spectrum_collapse 在
# 解码后、母带前跑；LUFS 与真峰在母带里算。可是成片是**之后**才有的东西 ——
# 每段按自己的目标响度各母带一遍、join 时按帧裁切、每道接缝再焊一次、最后整片
# 只补一次真峰钳位。于是段级全绿对成片什么也证明不了：段是分开母带的，接缝是
# join 时新造的。成片音轨此前**一项检查都没有**（``video_io.join`` 在
# ``_join_audio`` 之后直接进 muxer），退化既没人拦，也没人能对账。

#: 接缝两侧的电平差（dB）达到这个量就值得打印出来。不设成阻断条件：接缝两侧
#: 的内容实测互相关只有 -0.16 / -0.28 / -0.07 / +0.01，本来就几乎不相关，台阶
#: 多半来自内容变化而不是母带。
SEAM_STEP_REPORT_DB = 6.0

#: 接缝处的样本跳变相对全片 p99.9 的倍数。离线工具 ``tools/film_qc.py`` 用的是
#: 同一个口径（切点 ±120 ms 内的最大样本跳变 vs 全文件 p99.9），这里照抄，让
#: 渲染链里的数字与离线工具的数字可比。
SEAM_JUMP_REPORT_RATIO = 3.0

#: 测「焊点留下多宽的零」时的静音门限（dBFS）。
SEAM_GAP_FLOOR_DBFS = -40.0

#: 焊点零区的搜索半径（秒）。接缝两侧各 120 ms 内找连续低于门限的样本。
SEAM_GAP_SEARCH_S = 0.12


def _dbfs(value):
    """A linear amplitude to dBFS; silence maps to -inf, not to an exception."""
    try:
        amp = float(value)
    except (TypeError, ValueError):
        return float("-inf")
    if not np.isfinite(amp) or amp <= 0.0:
        return float("-inf")
    return 20.0 * float(np.log10(amp))


def film_audio_report(waveform, sample_rate, seam_seconds=(), picture_seconds=None,
                      gap_floor_dbfs=SEAM_GAP_FLOOR_DBFS):
    """Measure the joined film's audio track.

    Why this exists: every audio check in this package ran on a *segment*. The
    film is assembled afterwards -- trimmed by frame, re-welded at each seam,
    re-mastered as a whole -- so the segment numbers say nothing about the file
    that ships.

    What it measures (facts, no verdicts):

    * duration, integrated loudness, true peak, clipped samples
    * per seam: the level step across the cut, the width of the silent gap the
      weld leaves, and the largest sample-to-sample jump at the cut against the
      same statistic over the whole film
    * the difference between the audio length and the picture length

    Nothing here names a cause. A -9 dB level step across a seam is a
    measurement; whether it is a mastering artefact or simply the next shot
    being quieter is not something this function can tell, because the two
    sides of a seam are usually uncorrelated anyway.
    """
    if hasattr(waveform, "detach"):     # a torch tensor from the join path
        waveform = waveform.detach().cpu().numpy()
    x = np.asarray(waveform, dtype=np.float64)
    if x.ndim == 3:                     # (batch, channels, samples) -> first item
        x = x[0] if x.shape[0] else np.zeros((0, 0))
    if x.ndim == 1:
        x = x.reshape(1, -1)
    rate = int(sample_rate or 0)
    out = {
        "channels": int(x.shape[0]) if x.ndim == 2 else 0,
        "samples": int(x.shape[-1]) if x.ndim == 2 else 0,
        "seconds": 0.0,
        "lufs": float("nan"),
        "true_peak_dbtp": float("nan"),
        "clipped_samples": 0,
        "seams": [],
    }
    if x.ndim != 2 or x.shape[-1] < 1 or rate < 1:
        return out

    out["seconds"] = float(x.shape[-1]) / float(rate)
    out["lufs"] = measure_lufs(x, rate)
    try:
        peak = true_peak(x, rate)
    except Exception:
        peak = float(np.abs(x).max()) if x.size else 0.0
    out["true_peak_dbtp"] = _dbfs(peak)
    out["clipped_samples"] = int(np.sum(np.abs(x) >= 0.999))

    if picture_seconds is not None:
        try:
            out["picture_seconds"] = float(picture_seconds)
            out["av_delta_ms"] = (out["seconds"] - float(picture_seconds)) * 1000.0
        except (TypeError, ValueError):
            pass

    if not len(seam_seconds):
        return out

    mix = np.mean(x, axis=0) if x.shape[0] else x.reshape(-1)
    steps = np.abs(np.diff(mix)) if mix.size > 1 else np.zeros(0)
    p999 = float(np.percentile(steps, 99.9)) if steps.size else 0.0
    gap_floor = 10.0 ** (float(gap_floor_dbfs) / 20.0)

    for at in seam_seconds:
        try:
            centre = int(round(float(at) * rate))
        except (TypeError, ValueError):
            continue
        if centre < 1 or centre >= x.shape[-1]:
            continue
        seam = {"at_s": round(float(at), 3)}

        half = int(round(0.25 * rate))
        lo = max(0, centre - half)
        hi = min(x.shape[-1], centre + half)
        guard = max(1, int(round(0.005 * rate)))
        left = x[:, lo:max(lo, centre - guard)]
        right = x[:, min(x.shape[-1], centre + guard):hi]
        if left.size:
            seam["left_rms_dbfs"] = _dbfs(np.sqrt(np.mean(left ** 2)))
        if right.size:
            seam["right_rms_dbfs"] = _dbfs(np.sqrt(np.mean(right ** 2)))
        if "left_rms_dbfs" in seam and "right_rms_dbfs" in seam:
            seam["level_step_db"] = seam["right_rms_dbfs"] - seam["left_rms_dbfs"]

        # The weld leaves a short silent gap; measure how wide it actually is.
        width = 0
        probe = centre
        while probe > 0 and abs(mix[probe - 1]) < gap_floor:
            width += 1
            probe -= 1
        probe = centre
        while probe < mix.size and abs(mix[probe]) < gap_floor:
            width += 1
            probe += 1
        seam["zero_gap_ms"] = 1000.0 * width / float(rate)

        if steps.size:
            a = max(0, centre - int(round(SEAM_GAP_SEARCH_S * rate)))
            b = min(steps.size, centre + int(round(SEAM_GAP_SEARCH_S * rate)))
            if b > a:
                worst = float(steps[a:b].max())
                seam["max_step"] = worst
                seam["file_p99_9"] = p999
                seam["jump_ratio"] = (worst / p999) if p999 > 1e-9 else None
        out["seams"].append(seam)
    return out


def film_audio_note(report):
    """把 :func:`film_audio_report` 的结果翻成一行中文；没有异常就返回 ``None``。

    只报**观测到的事实**：响度、真峰、削顶、每道接缝的电平台阶与样本跳变倍数。
    不点名根因 —— 段级与成片级的差别是"多了一次拼接"，但接缝两侧内容本来就不
    相关（实测互相关 −0.16 ~ +0.01），所以一个台阶到底是母带造成的还是下一镜
    本身更小声，这份数据分不出来。
    """
    if not report:
        return None
    bits = []
    lufs = report.get("lufs")
    if lufs is not None and np.isfinite(lufs):
        bits.append("整片 %.1f LUFS" % lufs)
    peak = report.get("true_peak_dbtp")
    if peak is not None and np.isfinite(peak):
        bits.append("真峰 %+.1f dBTP" % peak)
    clipped = int(report.get("clipped_samples") or 0)
    if clipped:
        bits.append("削顶 %d 个样本" % clipped)
    delta = report.get("av_delta_ms")
    if delta is not None and abs(float(delta)) >= 20.0:
        bits.append("音轨比画面长 %+.0f ms" % float(delta))

    flagged = []
    for seam in report.get("seams") or []:
        step = seam.get("level_step_db")
        ratio = seam.get("jump_ratio")
        reasons = []
        if step is not None and abs(step) >= SEAM_STEP_REPORT_DB:
            reasons.append("电平台阶 %+.1f dB" % step)
        if ratio is not None and ratio >= SEAM_JUMP_REPORT_RATIO:
            reasons.append("样本跳变 %.1f×全片 p99.9" % ratio)
        if reasons:
            flagged.append("%.1fs（%s）" % (seam.get("at_s", 0.0), "、".join(reasons)))
    if flagged:
        bits.append("接缝 " + "；".join(flagged))
    if not bits:
        return None
    return "成片音轨：" + "，".join(bits)
