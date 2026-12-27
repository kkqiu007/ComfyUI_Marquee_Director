# -*- coding: utf-8 -*-
"""成本模型 —— 本机 MiniMax-H3 的「token 数 → 每步秒数」实测表（2026-12-11）。

来历是 ``comfyui_perf.log`` 里三天的相邻 dense/sparse 时间戳差（同一台机器、同一条链、
同 20 步，脚本见 ``tools/perf_steps.py``）。把 12-09 / 12-10 / 12-11 三天的数摞在
一起，"越往后越慢"这件事就不是感觉了：

    总 seq_len  帧数   每 latent 帧   视频 token   实测 s/步        采样次数
    44 709      192    627            30 096       46-51            3 趟（10:13 / 10:56 / 11:52）
    54 551      294    627            46 398       60-66            4 趟（09:53 / 10:36 / 11:31 / 12:10）
    65 690      —      —              —            105-122          2 次（12-09）
    68 285      345    627            54 549       468 / 477 / 687  12-11 12:09 起（当日 09 点单步 1578）

★ 结论一：**这不是算力曲线，是二次方的显存墙。** 44.7k → 54.6k 是 1.22 倍 token、
  1.31 倍步时，基本线性；54.6k → 68.3k 是 1.25 倍 token、**7.2 倍**步时。dense 注意力
  要按 ``seq_len²`` 摆分数矩阵（68 285² × fp16 ≈ 9.3 GB，单头），8.5 GB 的卡在这一步
  只能把权重挤出去换进换出 —— 所以跨过某个长度不是"贵一点"，是**换个量级**。
★ 结论二：**同一 token 档在三天里完全可复现**（54 551 三次都是 63-66 秒）。所以"这一
  段比上一段慢"不是玄学，就是段长（准确说是 token 数）跨了门槛。
★ 结论三：门槛在**总 seq_len** 上，而总 seq_len = 视频 + 文本 + 音频 + 参考图条件。
  本包算得出的是视频那部分（latent 形状在自己手里），条件是浮动量：实测三档
  (总 − 视频) = 14 613 / 8 153 / 13 736，差 1.8 倍 —— 所以**帧数推不出 seq_len**。
  因此门槛一律用视频 token 表达，把实测复现过最好的一档（46 398 → 段平均 48.5 秒/步）
  整档装进"线性"，让条件开销有余量：47 000 + 14 613 = 61.6k，仍低于 12-09 开始弯的
  65.7k。也就是说按视频 token 判"线性"时，真实 seq_len 还在没炸过的区间里。

★ 结论四（12-11 12:09→14:02 把 68 285 那一档跑完了，段内分相读数）：
      dense 前缀 5 步 = 45.1 分钟（687/477/468/367/706 秒，均值 9.0 分/步）
      sparse 后 15 步 = 67.4 分钟（均值 4.5 分/步）   → 采样合计 ≈ 112.5 分钟
  对照 54 551 档（294 帧）整段采样只有 15.9 分钟。**换页的账不只记在 dense 窗口上**：
  同一档里 sparse 步也比 54 551 贵 6 倍。所以调小 ``start_percent``（少跑几步 dense）
  最多收回那 45 分钟里的 36 分钟 = 整段的三分之一，剩下三分之二照旧 —— 想躲开这一档
  只有把段长压回线性区，这条是本模块存在的理由。
  ★ 上面两个数**不进** :data:`ANCHORS`：那张表的口径是"段平均"（含固定项之前的一整段），
    分相读数是另一份账（本包为混口径栽过 v27/v35/v47/v51 四次）。等 ``本段实测`` 落盘
    再按段平均补一条真锚点。

★ 结论五（12-11 14:01:59 起，**换页档把解码尾也一起吃掉**）：解码尾不是常数。同一条链、
  同一个三路 tile 中值解码（``MARQUEE_VAE_DECODE_PASSES=3``），按日志时间戳量三段：

      294 帧 11:47:37 → 11:49:55 中值完成 = 2.30 分；→ 11:51:24 ``本段实测`` = 3.78 分
      192 帧 12:06:04 → 12:07:38 = 1.57 分；→ 12:08:46 = 2.70 分
      345 帧 14:01:59 起 **第一路到 14:27 仍未解完**（>25 分钟，日志里没有 ``中值解码`` 行）

  帧数只差 1.17 倍，尾差 **6.6 倍以上且还没封顶** —— 原因在容量不在算力：中值解码要同时
  按住三路 fp16 像素（608×1056×345 ≈ 1.33 GB/路 → 约 4 GB），而那一刻物理内存只剩
  3.3 GB、进程私有 36.1 GB 里只有 9.5 GB 还在工作集内（其余已被削进 D 盘页面文件），
  ``vram_free`` 只剩约 400 MB，于是每一路都要从页面文件重挂 2.68 GB 的 VideoVAE。
  忙态读数 ``24.7 W / GPU util 100% / 显存带宽 util 2%`` 就是"SM 在等数据"的形状
  （与 12-09 按功率分箱那次一致：<40 W 段的耗时全在搬数据）。
  ★ 所以 :func:`fixed_tail_minutes` 那 4.25 分钟**只在实测过的那两档成立**：判"拆不拆"时
    它是净账，判"整段要多久"时它低估一个量级。这也是 :func:`advice` 的换页分支把
    "这一镜在剧本里写成两镜"当唯一出路的原因 —— 拆开的每段落回线性档，连解码尾一起
    省掉。★ 2026-12-12：刀不在节点手上（节点不拆段），建议只是**给作者的算术**。

★ 为什么不在这里直接改 ``start_percent`` / 段长上限：那是**改画面**的决策（dense 前
  几步定结构，砍段长会丢剧本内容）。本模块只负责把"这么跑要多久"算清楚并说出口，
  数字给到用户，刀由用户落。唯一自动做的是 :func:`advice` 里那条建议。
"""
from __future__ import annotations

#: 每个 latent 帧的空间 token：latent 维再 patchify 2（本画幅实测 19×33 = 627，
#: 与三档实测独立吻合，见 :func:`video_tokens`）。
PATCH = 2

#: 实测「步时仍在量级上」的最高视频 token 档：46 398 → 段平均 48.5 秒/步（4 趟复现，
#: 相邻 dense 行差 63-66 秒）。取 **47 000** 而不是 46 000：门槛必须把已证实安全的那一档
#: 整个装进去，否则 :func:`regime` 会把实测复现过的 294 帧段判成非线性（v54 的
#: ``test_3`` 就是为这件事写的，第一次跑就把它抓出来了）。和 :data:`ANCHORS` 上界同数，
#: 一张表只有一个口径。
LINEAR_VIDEO_TOKENS = 47_000

#: 实测已经炸档的最低视频 token：54 549 → 468-687 秒/步（同一段 20 步要两小时以上）。
#: 这一条是**观测到的下界**，不是理论拐点（拐点在 46.4k 与 54.5k 之间，没测到更细）。
PAGED_VIDEO_TOKENS = 54_000

#: 实测锚点 ``(视频 token 上界, 段平均 s/步)``，从小到大。
#:
#: ★ **口径 = 段平均**，即 ``(本段实测总时长 − 段固定开销) / 20 步``，两个数都直接来自
#:   日志（``本段实测`` 那一行的分钟数，减去 :func:`fixed_tail_minutes` 里那三项时间戳）。
#:   不用"相邻 dense 行之间的差"当口径 —— 那个数只覆盖前 5 步，比段平均贵 30%+，和
#:   ``本段实测`` 摆在一起就是**同一件事两份账**，本包为这个栽过四次（v27/v35/v47/v51）。
ANCHORS = (
    (31_000, 39.0),     # 192 帧 / 44 709 总 token：实测 17.3 分钟 → (1038-255)/20
    (47_000, 48.5),     # 294 帧 / 54 551 总 token：实测 20.5 分钟 → (1230-255)/20
)

#: 超过 :data:`PAGED_VIDEO_TOKENS` 后的取值。这一档**只有 dense 窗口的实测**
#: （12-11 12:09 起 468 / 477 / 687 秒），段没跑完就没人知道段平均是多少 —— 所以
#: 这是一个**下界**，出声时必须带"至少"。取三行里最小的 468，宁可预测短了被现实打脸。
PAGED_STEP_SECONDS = 468.0

#: 弯折区（线性上限与陡增门槛之间）的取值：12-09 的 65 690 总 token 档相邻步差
#: 105-122 秒，换算到段平均口径要乘 dense→段平均的比（≈0.75）→ 约 80 秒。
KNEE_STEP_SECONDS = 80.0

#: 锚点表**真的量过**的最高视频 token 数（12-11 的 345 帧 / 1056×608 档）。超过它一截
#: 就没有任何实测可依据了 —— 而 ``regime`` 是阶梯取值，读数一旦越线就一路判成 ``paged``。
MEASURED_TOKEN_CEILING = 54_549

#: 判"这个读数本身不可能是一段视频的 latent"的倍数。为什么需要它：2026-12-13 01:19 起
#: 整批六段每段都报 ``视频 token 967840 ~ 1477280``、一律 ``paged``、一律"至少 78 分钟"，
#: 而**同一行**的实测是 30--62 秒/步、整段 13--15 分钟。本包写盘的 tail latent 是
#: ``[1, 24, 12, 28, 50]``（800×448 → 16× 下采样），294 帧一段最多 74×14×25 ≈ **2.6 万**
#: token —— 报出来的数比它大 57 倍，比历史上最贵的那一档还大 27 倍。所以错的是**读数**
#: （:func:`stepclock._latent_of` 摸到的不是视频 latent），不是这台机器变快了：换页墙是
#: 二次方的显存墙，1.25 倍 token 贵 7--10 倍，不存在"越界 27 倍还更快"这种事。
#: 拿这种读数去贴档位、预测分钟、触发慢步告警，三件全是撒谎。
SCALE_DOUBTFUL_MULT = 8.0


def scale_doubtful(tokens):
    """这个 token 读数是否已经大到不可能是本画幅的视频 latent（``True`` = 别信估算）。"""
    try:
        return int(tokens) > MEASURED_TOKEN_CEILING * SCALE_DOUBTFUL_MULT
    except (TypeError, ValueError):
        return False


def video_tokens(latent_shape):
    """从 latent 张量形状算视频部分的 attention token 数。

    ``latent_shape`` 是 ``(B, C, T, H, W)``（H3 的 video latent）。文本/音频/参考图的
    条件 token 不在这里 —— 它们由模型在 forward 里拼，本包拿不到确定值（见模块头
    结论三），所以这里只给**下界**，判定档位时按"真实值只会更大"来用。
    """
    try:
        dims = tuple(int(v) for v in latent_shape)
    except (TypeError, ValueError):
        return 0
    if len(dims) < 3:
        return 0
    t, h, w = dims[-3], dims[-2], dims[-1]
    if t <= 0 or h <= 0 or w <= 0:
        return 0
    return int(t) * max(1, int(h) // PATCH) * max(1, int(w) // PATCH)


def regime(tokens):
    """``"linear"`` / ``"knee"`` / ``"paged"`` / ``"unknown"``。"""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return "unknown"
    if n <= 0:
        return "unknown"
    if n <= LINEAR_VIDEO_TOKENS:
        return "linear"
    if n < PAGED_VIDEO_TOKENS:
        return "knee"
    return "paged"


def per_step_seconds(tokens):
    """该 token 档的段平均 s/步（阶梯取值，不做插值 —— 没测过的长度不许装成测过）。"""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return 0.0
    if n <= 0:
        return 0.0
    for ceiling, secs in ANCHORS:
        if n <= ceiling:
            return float(secs)
    if n < PAGED_VIDEO_TOKENS:
        return KNEE_STEP_SECONDS
    return PAGED_STEP_SECONDS


#: 本段实测中位超过锚点这么多倍，就在文案里点出来（stepclock 用）。
REGIME_DRIFT_MULT = 1.5


def per_step_seconds_measured(tokens, steps=None):
    """这一段该按多少秒/步估 —— **优先本会话实测**，没有实测才退回锚点表。

    返回 ``(秒/步, 来源文本)``。锚点表是 12-11 那天在这台机器上量的，只能当第一段的
    先验：12-24 那一趟 token 从 35235 **跌到** 29160，实测中位却从 50.7 涨到 83.3、
    重渲涨到 151.3 秒/步，而 ETA 行照旧写"≈ 39 秒/步 / 本段总账 ≈ 17.2 分钟"，
    真烧了 50.9 分钟。用本会话最近一次的实测当单价，是当场就能对上的数。

    取最近一次而不是取最小：本机的每步成本在一段链里单调变贵，最小值属于过去。
    """
    from . import stepclock as _sc      # 惰性：stepclock 也只在函数体里 import 本模块
    tokens_seen, secs = _sc.latest_measurement()
    if secs:
        return float(secs), "本会话实测中位（第 %d 次实测，%s token，不是锚点表）" % (
            len(_sc.session_measurements()), tokens_seen)
    return per_step_seconds(tokens), "锚点表"


def predict_minutes(tokens, steps, use_session=False):
    """这一段光去噪要多少分钟（不含 TE / VAE / 落盘那 ~4 分钟固定项）。

    ``use_session=True`` 时单价走 :func:`per_step_seconds_measured`（本会话实测优先）。
    """
    try:
        n_steps = int(steps)
    except (TypeError, ValueError):
        n_steps = 0
    if n_steps <= 0:
        return 0.0
    price = per_step_seconds_measured(tokens)[0] if use_session else per_step_seconds(tokens)
    return price * n_steps / 60.0


def fixed_tail_minutes(passes=3, decode=46.0, encode=70.0, te=47.0):
    """段里跟帧数无关的固定开销（分钟）：文本编码器 + VAE 多路解码 + 质检 + 落盘。

    三个数都来自 12-11 的日志时间戳：``文本编码器用完`` 在 ``segment N`` 之后 47 秒；
    三路 tile 解码各约 46 秒（11:47:37 / 11:48:24 / 11:49:09）；``已落盘`` 到
    ``本段实测`` 差 70 秒。之所以要单独摆出来：**192 帧一段 17.3 分钟、294 帧一段
    20.5 分钟**，帧数差 1.53 倍而时间只差 1.18 倍 —— 因为固定项摊在短段上更贵。
    拆段不是免费的，这个数就是它的单价。
    """
    return (float(te) + max(0, int(passes)) * float(decode) + float(encode)) / 60.0


def max_video_frames(latent_shape, tokens_budget=LINEAR_VIDEO_TOKENS):
    """给定 latent 空间尺寸，预算内最多多少个 latent 帧（→ 像素帧 ≈ ×4）。"""
    try:
        dims = tuple(int(v) for v in latent_shape)
    except (TypeError, ValueError):
        return 0
    if len(dims) < 3:
        return 0
    per_frame = max(1, dims[-2] // PATCH) * max(1, dims[-1] // PATCH)
    return max(0, int(tokens_budget) // per_frame)


def advice(tokens, steps, include_tail=True):
    """一句话：这一段该不该跑、怎么跑便宜。

    只说**实测过**的东西：档位、按锚点估的分钟数、以及"拆成几段"的算术。拆段的单价用
    :func:`fixed_tail_minutes`，所以这里给的是净账，不是"越短越好"的空话。
    """
    kind = regime(tokens)
    if kind == "unknown":
        return ""
    if scale_doubtful(tokens):
        return ("本段视频 token 读数 %d 超出锚点表实测上界（%d）%.0f 倍以上 —— 本画幅"
                "（800×448 → latent 28×50，每 latent 帧 350 token）一段 294 帧只有约 2.6 万，"
                "所以这个读数不是视频 latent，档位/分钟/拆段算术**一律不采信**。"
                "真实步时请看「步时 一采」那一行的实测值。要定位读数从哪来，"
                "开 MARQUEE_COST_DEBUG=1 重跑，它会把摸到的张量形状打出来"
                % (int(tokens), MEASURED_TOKEN_CEILING, SCALE_DOUBTFUL_MULT))
    try:
        steps = int(steps)
    except (TypeError, ValueError):
        steps = 0
    if steps <= 0:
        return ("本段视频 token %d，档位 %s，该档实测 ≈ %.0f 秒/步（步数未知，总时长待采样开始后再算）"
                % (int(tokens), kind, per_step_seconds(tokens)))
    mins = predict_minutes(tokens, steps)
    tail = fixed_tail_minutes()
    if kind == "linear":
        price, src = per_step_seconds_measured(tokens)
        mins = price * steps / 60.0
        anchor = per_step_seconds(tokens)
        note = "" if src == "锚点表" else "（单价来源：%s；锚点是 %.0f 秒/步）" % (src, anchor)
        if not include_tail:
            return ("本段视频 token %d，在实测线性档（≤%d）—— 段平均 ≈ %.0f 秒/步 × %d 步，"
                    "本阶段去噪 ≈ %.1f 分钟（不含段固定项）%s"
                    % (int(tokens), LINEAR_VIDEO_TOKENS, price, steps, mins, note))
        return ("本段视频 token %d，在实测线性档（≤%d）—— 段平均 ≈ %.0f 秒/步 × %d 步，"
                "本段总账 ≈ %.1f 分钟（去噪 %.1f + 固定项 %.1f）%s"
                % (int(tokens), LINEAR_VIDEO_TOKENS, price, steps,
                   mins + tail, mins, tail, note))
    if kind == "knee":
        if not include_tail:
            return ("本段视频 token %d，已进弯折区（线性上限 %d，陡增门槛 %d）—— 按 12-09 该档"
                    "实测 ≈ %.0f 秒/步，本阶段去噪 ≈ %.1f 分钟（不含段固定项）；再长单步还会陡增，"
                    "段长上限见 MARQUEE_MAX_GEN_SECONDS"
                    % (int(tokens), LINEAR_VIDEO_TOKENS, PAGED_VIDEO_TOKENS,
                       KNEE_STEP_SECONDS, mins))
        return ("本段视频 token %d，已进弯折区（线性上限 %d，陡增门槛 %d）—— 按 12-09 该档"
                "实测 ≈ %.0f 秒/步，本段 ≈ %.1f 分钟；再长单步还会陡增，段长上限见 "
                "MARQUEE_MAX_GEN_SECONDS" % (int(tokens), LINEAR_VIDEO_TOKENS,
                                             PAGED_VIDEO_TOKENS, KNEE_STEP_SECONDS,
                                             mins + tail))
    halves = 2
    per_half = predict_minutes(max(1, int(tokens) // halves), steps) + tail
    return ("本段视频 token %d，跨过实测陡增门槛（%d 起）—— 12-11 实测该档 dense 窗口单步 "
            "468/477/687 秒（只报实测下界，不指定机制），按最小的 %.0f 秒算整段去噪**至少** %.0f 分钟；该档的**解码尾**"
            "在 12-11 那一趟也显著变慢（345 帧实测第一路 >25 分钟仍未解完，线性档三段只要 2.3--3.8 分钟），"
            "所以整段总账只会比这个数更大。同样内容拆成 %d 段 ≈ %.0f 分钟"
            "（每段多付 %.1f 分钟固定开销，那是线性档的实测单价）。"
            "★ 拆这刀由你在剧本里把这一镜写成两镜，节点不替你拆。"
            "段长上限见 MARQUEE_MAX_GEN_SECONDS"
            % (int(tokens), PAGED_VIDEO_TOKENS, PAGED_STEP_SECONDS, mins,
               halves, per_half * halves, tail))
