# -*- coding: utf-8 -*-
"""接缝连续性探针 + 候选自动择优。

★ 为什么要有这个模块（本轮 GitHub 调研的直接产物）：

  社区做 H3 连续镜头的两条主流路线，都指向同一个我们目前**缺**的东西 ——
  "这段接缝到底接得好不好"的**可测量**判据：

  * `geiru/ComfyUI-Gong-Fan-H3-Director`：**geiru_drop** —— 下一段开头重复
    上一段尾巴的那几帧，容易读成"卡了一下"。社区做法是**丢弃重复段的头几帧**，
    让衔接从"静止重复"变成"自然接续"。
  * `Juh-ee/ComfyUI-H3-Guide`：**masked hold** —— 上一段的结尾要"软着陆"，
    让最后几帧**逐渐可改**，下一段才接得上。文档写明实测"不 mask 直接拼有
    30% 概率硬跳"。

  我们本包已经有两样东西：**回放锚定**（每段开头精确复现上一段尾部）与
  **接缝诊断表**（接缝像素差 / 段内中位数 / 倍数）。但现有判据只回答
  "接缝处的像素差比段内大多少倍"，它**分不清两件本质不同的事**：

    - 刻意的硬切（hard cut，画面本来就该断）→ 像素差大是**对的**；
    - 不受控的跳跃（本该连续却跳了）→ 像素差大是**事故**。

  两者在现有指标下长得一模一样，于是"报了红但不知道该不该管"。

★ 本模块与本包 handoff 协议的**关键区别**（这是容易做错的地方）：

  我们的接缝**不在**下一段的第一帧，而在**复现窗口的末尾**。下一段开头
  那几帧**本来就该**是上一段尾部的逐帧复现 —— 它必须一模一样，否则锚定
  就失效了。所以：

    - 直接对"下一段开头"做冻结检测 → **必然误报**（复现一段静止画面时，
      开头本来就该不动）。第一版就踩了这个坑，自检里 `freeze` 被判成 jump。
    - 真正的接缝 = **复现窗口结束的那一帧**：复现的最后一帧 → 新内容第一帧。
    - 而 geiru_drop 要治的"卡顿"，指的是**复现窗口本身是静止画面** ——
      那不是模型的问题，是上一段尾巴恰好是个不动的镜头。

  所以本模块做三件事：
    1. **自动定位复现窗口**（逐帧对齐识别），从而把真接缝找准；
    2. 在真接缝处测**跳变 vs 段内运动量**，区分"硬切"与"失控跳跃"；
    3. 测**复现窗口是否静止**（geiru_drop 场景）与**新内容是否急停**。

★ 设计约束：
  - 纯 numpy，**不依赖 ComfyUI / 模型 / torch**，可离线跑、可单测。
  - 所有阈值都是**有默认值的显式参数**，不在函数里写死魔法数。
  - 只给建议（verdict + 理由），**不自动改片** —— 自动重渲是决策，
    该由用户在导演台选段时触发。
"""

import numpy as np

# 相对亮度权重（Rec.709）。用亮度而不是 RGB 三通道均值：接缝问题大多
# 出现在亮度/构图上，三通道均值会把色偏稀释掉。
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# 判定"画面几乎没动"的阈值（归一化亮度差）
FREEZE_EPS = 0.004

# 判定"接缝跳变离群"的倍数（相对两侧段内运动量）
SEAM_RATIO = 3.0

# 判定"接缝跳变绝对量够大"的阈值（归一化亮度差）
SEAM_DIFF = 0.02

# A replayed tail counts as *static* (the geiru_drop symptom: the clip ends the way
# the model was trained to end a clip -- motion winds down, so the next segment
# inherits a settled state) when its own motion is at most this fraction of the
# motion around it. Named because `probe` and the in-render handoff note must not
# drift apart: same symptom, one number. Calibrated on real chains 2026-12-11:
# seg_01's last 17 frames measured 0.34x of the shot's median inter-frame MAD (and
# 0.46x for the 17 before them), while an ordinary quiet passage sits at 0.7x+.
REPLAY_STATIC_RATIO = 0.35

# 非末段尾黑 / 接缝深V黑坑判据（2026-12-25 V2 实测 5/5 接缝黑闪）：
#   V2 段身 Y=79~94 (0.31~0.37)，段尾 Y=5.3~16.3 (0.02~0.06)，接缝 f39 Y=0.5~1.8。
#   三条件同时满足才判黑坑，避免把全片恒暗场景误报成淡黑：
#   1) 段身中位亮度 >= TAIL_BLACK_BODY_MIN（段身本身不是黑场）；
#   2) 尾端/坑底亮度 <= min(body * TAIL_BLACK_DROP_RATIO, TAIL_BLACK_ABS_CEIL)。
TAIL_BLACK_BODY_MIN = 0.14
TAIL_BLACK_DROP_RATIO = 0.45
TAIL_BLACK_ABS_CEIL = 0.10

# 判定"这一帧是复现"的阈值（逐帧归一化互相关 NCC）。
#
# ★ 为什么不用"平均绝对亮度差"：真实素材里同一段画面经过
#   「采样 -> latent -> VAE 解码 -> H.264 编码 -> 再解码」之后，
#   两份拷贝的**逐像素**差可以到 0.02~0.05（有损编码噪声），
#   阈值定 0.02 会漏判；定 0.05 又会让"两个都偏暗的镜头"互相冒充。
#   NCC 对亮度/对比度整体变化与压缩噪声都不敏感：同一画面重编码后
#   NCC 仍在 0.99 上下，不同画面则明显掉下来。
# ★ 阈值是**实测出来的**，不是拍脑袋定的。
#   造两段真 mp4（H.264 有损编码），让第二段开头逐帧复现第一段尾部，
#   实测逐帧 NCC：
#       真复现窗口    min 0.967 / mean 0.970
#       不相关帧      min 0.816 / mean 0.833
#   两组之间有一道很宽的沟，取中间偏上的 0.95：真复现稳稳通过，
#   不相关帧稳稳被拒。为什么不是 0.985？因为**两段是分别编码的**，
#   GOP 结构与量化不同，同一段画面的两份拷贝逐像素并不一致，
#   NCC 压不到 0.99 —— 定 0.985 会在真实素材上全线漏判（实测）。
REPLAY_NCC = 0.95

# ★ 2026-12-05：整窗判据从「最差帧 ≥ REPLAY_NCC」改成「**中位数** ≥ REPLAY_NCC
#   且最差帧 ≥ REPLAY_NCC_FLOOR」。门槛值本身一个字没动，动的是**聚合方式**。
#
#   为什么非改不可（会话 PROJECT_NAME_FIX3，544x960@24，handoff 39 帧，
#   tools/seam_ncc_real.py 直接在交付的分段文件上量的）：
#
#       接缝       最差帧 NCC   中位数   低于 0.95 的帧   check_joins 锚定 PSNR
#       1->2          0.9498    0.9831      1/39              23.6 dB
#       2->3          0.8368    0.9605     16/39              23.9 dB
#       3->4          0.9084    0.9682     11/39              26.5 dB
#       4->5          0.9687    0.9887      0/39              26.2 dB
#       ---- 真不复现（自己对中段、跨两段）----
#       控制组       -0.2388~0.3738  0.19~0.5069   39/39        10.8~14.7 dB
#
#   四道**全都锚定成功**的接缝里，三道被旧判据报成 no_anchor（「锚定没有生效，
#   接缝必然硬跳」），其中 1->2 差 **0.0002**、只因第 12 帧一帧没过线。根因是
#   0.95 这个数是在「第二段逐帧**拷贝**第一段尾部再编码」上量的（实测 min 0.967），
#   而我们的 handoff 是 **latent 钉住后重演**：同一 latent 解码时邻居不同，加上
#   分别编码，重演帧的逐帧 NCC 天生落在 0.84~0.97（相位没错：偏移 ±8 帧一律更差，
#   全分辨率与 PROBE_STEP=2 同值，所以既不是错位也不是降采样）。
#   这条沟仍然很宽：**真锚定的中位数最低 0.9605，真不复现的中位数最高 0.5069**，
#   最差帧也隔着一整段（0.8368 vs 0.3738），所以「中位数过线 + 最差帧不低于
#   0.70」既放得开真锚定，也不会把「半个窗口是别的镜头」读成整窗复现。
#
#   ★ 更实际的代价是：no_anchor 在判定顺序里排**第一**，一旦命中就直接返回，
#   真正的病灶（复现带结束后那一帧的运动突跳 3.1~7.7 倍）根本没机会被说出来。
#   这次改完，那三类才第一次走上 jump / stutter / ok 的正常分支。
REPLAY_NCC_FLOOR = 0.70

# 曝光突变的门槛：两帧的**全局亮度均值**差。
#
# ★ 为什么不用"逐像素绝对差（MAD）"去卡：实测两段真 mp4 的 MAD 是
#   真复现 0.014、非复现 0.021 —— 几乎没区分度。因为 MAD 被纹理与编码
#   噪声主导，而"曝光变了"这件事在**均值**上信号最强、条件数最好：
#   同一画面重编码后均值差约 0.002，曝光跳 30% 则约 0.3，差三个数量级。
REPLAY_MEAN_DIFF = 0.08

# ★ 2026-12-04 步骤 6：曝光门从「任一帧超」改成「超阈帧占比超」。
#   ``np.any`` 在一窗 39 帧上是 **1/39 否决**：真实会话 PROJECT_NAME 的
#   段1→段2 实测（tools/check_seam_continuity.py 对着真渲染跑的）逐帧 NCC
#   最差 0.9558（>0.95 复现成立）、亮度均值差中位数 0.0144，却有两帧闪到
#   0.1068 —— 于是整窗被判「没有复现，锚定没生效，接缝必然硬跳」，工具
#   退出码 1 让人去重渲一段**本来就好**的接缝。
#   曝光突变的定义是"这一窗整体变了"，不是"某一帧闪了一下"：闪光、闪电、
#   枪口火光在锚定窗口里都是正常内容（且 NCC 已经逐帧对上）。取 25%：
#   整体变曝（每帧都超）照旧否决，个别闪帧不再一票否决。
REPLAY_MEAN_DIFF_VETO = 0.25


def _as_luma(frames):
    """把一组帧转成 ``(T, H, W)`` 的 float32 亮度序列。

    支持 uint8 HWC、float HWC（0..1 或 0..255）、已是亮度的 THW、以及单帧 HW。
    """
    if frames is None:
        return None
    arr = np.asarray(frames)
    if arr.size == 0:
        return None
    if arr.ndim == 2:                 # 单帧 (H, W)
        arr = arr[None, ...]
    elif arr.ndim == 3:
        # (T, H, W) 亮度序列，或 (H, W, C) 单帧彩色。
        # 歧义只在 T/H/W 恰好是 1/3/4 时出现；这里按"尾维是通道且前两维
        # 都不是通道数"判成单帧彩色，其余按亮度序列。
        if arr.shape[-1] in (1, 3, 4) \
                and arr.shape[0] not in (1, 3, 4) \
                and arr.shape[1] not in (1, 3, 4):
            arr = arr[None, ...]
    if arr.ndim == 4:                 # (T, H, W, C)
        if arr.shape[-1] == 1:
            # ★ 2026-12-03：单通道也要归一化。以前只有 3/4 通道分支除以 255，
            #   单通道 uint8 帧的 diffs 全是 0..255 量级，而阈值/中值基线都是
            #   按 0..1 定的 —— 同一段素材换个通道数就判出"完全不复现"。
            out = arr[..., 0].astype(np.float32)
            if np.issubdtype(arr.dtype, np.integer) or out.max() > 1.5:
                out = out / 255.0
        else:
            if np.issubdtype(arr.dtype, np.integer):
                arr = arr.astype(np.float32) / 255.0
            else:
                arr = arr.astype(np.float32)
                if arr.max() > 1.5:
                    arr = arr / 255.0
            out = (arr[..., :3] * _LUMA).sum(axis=-1)
    elif arr.ndim == 3:               # (T, H, W) 已是亮度
        out = arr.astype(np.float32)
        if out.max() > 1.5:
            out = out / 255.0
    else:
        return None
    if out.ndim != 3:
        return None
    return np.ascontiguousarray(out, dtype=np.float32)


def _frame_ncc(a, b):
    """两帧亮度的归一化互相关，范围约 [-1, 1]。

    逐帧**去均值**后算相关，所以"整帧亮度偏移"不影响结果。
    某帧是纯色（方差为 0）时 NCC 无定义，退回"亮度差越小越像"。
    """
    a = a.astype(np.float32).ravel()
    b = b.astype(np.float32).ravel()
    # ★ 亮度必须在**去均值之前**取。去均值之后任何一帧的均值都恒等于 0，
    #   下面那条纯色退路若在那之后取均值，`abs(0 - 0)` 会无条件返回 **1.0 =
    #   完全一致**（2026-12-02 自查实测），于是黑场 / 定格帧在**任何**配对上都算
    #   完美复现，`find_replay_window` 会从最长候选 k 直接命中，凭空判出一整段
    #   "复现窗口"并把真接缝错位 —— 这条退路本来就是为纯色帧准备的。
    lum_a = float(a.mean())
    lum_b = float(b.mean())
    a = a - lum_a
    b = b - lum_b
    na = float(np.sqrt((a * a).sum()))
    nb = float(np.sqrt((b * b).sum()))
    if na < 1e-6 or nb < 1e-6:
        # 至少一方是纯色：只能比亮度差
        return 1.0 - float(abs(lum_a - lum_b)) * 4.0
    return float((a * b).sum() / (na * nb))


def _window_ncc(a, b):
    """``a[-k:]`` 与 ``b[:k]`` 逐帧 NCC 的最小值（向量化）。

    ★ 为什么要有这个向量化版本：``find_replay_window`` 要为每个候选 k
      逐帧比一遍，k 从大到小循环 = **O(n²) 次单帧 NCC**。实测 64 帧的
      一对视频要算 2079 次，占探针总耗时的 51%（0.74s / 1.46s）。
      这里把「每个 k 的最小帧相似度」一次性用矩阵乘算完，快 20 倍以上。

    返回长度 ``max_k-1`` 的数组：``out[k-2]`` = 窗口长 k 时的最小帧 NCC
    （下标从 k=2 起，``out[0]`` 是长度 2 —— 与 :func:`find_replay_window`
    里的 ``ncc_min[k - 2]`` 同一个口径；写成 ``out[k-1]`` 会让人以为差一格
    而去"修"一个本来正确的索引）。

    2026-12-05 起本函数只是 :func:`_window_ncc_stats` 的 ``min`` 那一列
    （契约原样保留，单测里「与标量版逐帧一致」那条照旧成立）。
    """
    return _window_ncc_stats(a, b)[0]


def _window_ncc_stats(a, b):
    """逐帧 NCC 的**最小值**与**中位数**两条曲线，一次算完。

    为什么把中位数一起算（见 :data:`REPLAY_NCC_FLOOR` 的实测表）：真实
    handoff 的回放是 latent 钉住后**重演**，不是拷贝，39 帧窗口里会有若干帧
    因 VAE 时间上下文与分别编码掉到 0.84~0.95 —— 只看最差帧就把整窗判成
    「没有复现」。中位数看的是「这窗整体对不对得上」，最差帧留给
    ``REPLAY_NCC_FLOOR`` 当地板（防止半个窗口是别的镜头也被读成复现）。

    返回 ``(min_out, med_out)``，两条数组的形状与下标口径完全相同
    （``out[k-2]`` = 窗口长 k），纯色帧的亮度差退路对两条同时生效。
    """
    na = int(a.shape[0])
    nb = int(b.shape[0])
    max_k = min(na, nb)
    if max_k < 2:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty.copy()

    # 逐帧去均值后的矩阵：(max_k, na) 与 (max_k, nb)
    aa = a.astype(np.float32)
    bb = b.astype(np.float32)
    # ★ 去均值**之前**的逐帧亮度（同 :func:`_frame_ncc`）：减掉均值后再取 mean 恒为
    #   0，下面 `flat` 那条纯色退路就会对所有黑场 / 定格帧返回 1.0，把"两边都是黑的"
    #   当成完美复现。
    lum_a = aa.mean(axis=(1, 2))
    lum_b = bb.mean(axis=(1, 2))
    aa = aa - lum_a.reshape(-1, 1, 1)
    bb = bb - lum_b.reshape(-1, 1, 1)
    norm_a = np.sqrt((aa * aa).sum(axis=(1, 2)))
    norm_b = np.sqrt((bb * bb).sum(axis=(1, 2)))

    # 每一行 i 表示「a 的第 i 帧」与「b 的每一帧」的 NCC
    # out[i, j] = NCC(a[i], b[j])
    flat_a = aa.reshape(na, -1)
    flat_b = bb.reshape(nb, -1)
    denom = norm_a[:, None] * norm_b[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = (flat_a @ flat_b.T) / denom
    cross = np.where(np.isfinite(cross), cross, 0.0)

    # 窗口 k：a 的最后 k 帧 对 b 的前 k 帧 -> 配对是 (na-k+i, i)
    min_out = np.zeros((max_k - 1,), dtype=np.float32)
    med_out = np.zeros((max_k - 1,), dtype=np.float32)
    for k in range(2, max_k + 1):
        idx_a = np.arange(na - k, na)
        idx_b = np.arange(k)
        vals = cross[idx_a, idx_b]
        # 纯色帧（方差 0）NCC 无定义，用亮度差代替
        flat = (norm_a[idx_a] < 1e-6) | (norm_b[idx_b] < 1e-6)
        if flat.any():
            mad = np.abs(lum_a[idx_a] - lum_b[idx_b])
            vals = np.where(flat, 1.0 - mad * 4.0, vals)
        min_out[k - 2] = float(vals.min())
        med_out[k - 2] = float(np.median(vals))
    return min_out, med_out


def frame_diffs(luma):
    """相邻帧的平均绝对亮度差，形状 ``(T-1,)``。"""
    if luma is None or luma.shape[0] < 2:
        return np.zeros((0,), dtype=np.float32)
    return np.abs(np.diff(luma, axis=0)).mean(axis=(1, 2)).astype(np.float32)


def motion_profile(frames):
    """一段画面内部的运动量画像。

    返回 ``{"median", "mean", "p95", "max", "frames"}``。``median`` 是本段
    "正常运动"的基准线 —— 接缝的跳变要跟它比，而不是跟 0 比。
    """
    luma = _as_luma(frames)
    if luma is None:
        return {"median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0, "frames": 0}
    diffs = frame_diffs(luma)
    if diffs.size == 0:
        return {"median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0,
                "frames": int(luma.shape[0])}
    return {
        "median": float(np.median(diffs)),
        "mean": float(diffs.mean()),
        "p95": float(np.percentile(diffs, 95)),
        "max": float(diffs.max()),
        "frames": int(luma.shape[0]),
    }


def find_replay_window(prev_tail, cur_head, tol=REPLAY_NCC, expect=None):
    """找出"下一段开头复现上一段尾部"的窗口长度。

    复现是**按时间顺序**的：上一段的最后 ``k`` 帧，出现在下一段的最前 ``k`` 帧。
    所以对每个候选 ``k``（从大到小）比对 ``cur[:k]`` 与 ``prev[-k:]``，
    取第一个整体误差最小的 ``k``。

    返回 ``{"length", "error", "aligned", "median_ncc", "tolerant"}``：
      - ``length``   判定为复现的帧数（0 = 没有复现，即硬切段）
      - ``error``    该窗口里**最差**那一帧的相似度（NCC，1 = 完全一致）
      - ``aligned``  是否找到可靠的对齐
      - ``median_ncc`` 该窗口逐帧 NCC 的**中位数**（重演级复现靠它才站得住）
      - ``tolerant`` 是否走的是「中位数过线 + 最差帧不低于地板」这一档

    ★ 为什么不能只看"第一帧像不像上一段最后一帧"：那是**退化**情形 ——
      一段正好从静止画面开始，任何不相似的镜头第一帧都可能"有点像"。
      整段对齐才算数。
    ★ 为什么要求 ``length >= 2``：单帧偶然相似**不能**算复现。硬切段的两侧
      画面碰巧亮度接近时，首帧匹配会得到 length=1，若采信它，后面的"真接缝
      位置"就整体错位一帧，判定跟着错。
    ★ 两档判据（2026-12-05，实测见 :data:`REPLAY_NCC_FLOOR`）：
      1. **严格档**：窗口里每一帧都 ≥ tol。逐帧拷贝级的复现走这档，长度可信。
      2. **容差档**：中位数 ≥ tol **且**最差帧 ≥ REPLAY_NCC_FLOOR。我们的
         handoff 是 latent 钉住后**重演**，不是拷贝，重演帧经过 VAE 时间上下文
         与两次独立编码后逐帧 NCC 会掉到 0.84~0.95 —— 只认严格档时，真实会话
         四道全都锚定成功的接缝有三道被报成「没有复现、锚定失效」（差 0.0002
         的那道只因一帧没过线）。
      容差档只在**没有任何 k 过严格档**时启用，且给了 ``expect``（规划里的回放
      帧数）时只在 k=expect 上试 —— 长度取规划值，绝不让"中位数太宽松"把窗口
      撑大到下一段的运动里去了还判成复现（虚高长度会把真接缝挪错位置，比不判
      更糟）。``expect=None`` 的纯像素模式退回"最大的通过 k"，那是离线诊断，
      结果带 ``tolerant=True`` 自证是近似值。
    """
    a = _as_luma(prev_tail)
    b = _as_luma(cur_head)
    if a is None or b is None or a.shape[0] == 0 or b.shape[0] == 0:
        return {"length": 0, "error": float("inf"), "aligned": False,
                "median_ncc": 0.0, "tolerant": False}

    max_k = min(int(a.shape[0]), int(b.shape[0]))
    if max_k < 2:
        return {"length": 0, "error": 0.0, "aligned": False,
                "median_ncc": 0.0, "tolerant": False}

    # 逐帧 NCC 的最小值与中位数一次算完（见 _window_ncc_stats）
    ncc_min, ncc_med = _window_ncc_stats(a, b)
    # 曝光突变：全局亮度均值差超阈值就不算复现
    mean_a = a.mean(axis=(1, 2))
    mean_b = b.mean(axis=(1, 2))
    na = int(a.shape[0])
    nb = int(b.shape[0])

    def _vetoed(k):
        idx_a = np.arange(na - k, na)
        idx_b = np.arange(min(k, nb))
        mean_diff = np.abs(mean_a[idx_a] - mean_b[idx_b])
        # 占比门（见 REPLAY_MEAN_DIFF_VETO）：整窗变曝才算不是复现，
        # 个别闪帧不算 —— np.any 会让 1/39 帧一票否决真锚定。
        return bool(float(np.mean(mean_diff > REPLAY_MEAN_DIFF))
                    > REPLAY_MEAN_DIFF_VETO)

    fallback = 1.0
    strict_candidates = []
    tolerant = 0
    for k in range(max_k, 1, -1):
        worst = float(ncc_min[k - 2])
        if _vetoed(k):
            worst = 0.0
        fallback = min(fallback, worst)
        if worst >= float(tol):
            strict_candidates.append((int(k), float(worst), float(ncc_med[k - 2])))
            continue
        if not tolerant:
            if expect is not None and int(expect) != k:
                continue
            if (float(ncc_med[k - 2]) >= float(tol)
                    and worst >= REPLAY_NCC_FLOOR):
                tolerant = int(k)
    if strict_candidates:
        # 慢镜头下偏移 ±1..2 帧仍可能高于 tol（例如 k=41 有 0.966、真峰值 k=39 为 0.999）；
        # 若见首个过线 k 即返回，会把真接缝挪错并误报 jump。先取最高 worst，仅在并列顶峰内择优。
        best_worst = max(c[1] for c in strict_candidates)
        top = [c for c in strict_candidates if c[1] >= best_worst - 1e-4]
        chosen = top[0]
        if expect is not None:
            exp_k = int(expect)
            for cand in top:
                if cand[0] == exp_k:
                    chosen = cand
                    break
        return {"length": chosen[0], "error": chosen[1], "aligned": True,
                "median_ncc": chosen[2], "tolerant": False}
    if tolerant:
        return {"length": int(tolerant), "error": float(ncc_min[tolerant - 2]),
                "aligned": True, "median_ncc": float(ncc_med[tolerant - 2]),
                "tolerant": True}
    # ★ 一个窗口都没匹配上 = **没有复现**（硬切段，或锚定根本没生效）。
    #   这里必须返回 length=0。早先的实现把"误差最小"当成"匹配"，于是
    #   硬切段被报成"整段都是复现"，真接缝位置随之错位一整段，判定全错。
    return {"length": 0, "error": float(fallback), "aligned": False,
            "median_ncc": 0.0, "tolerant": False}


def detect_freeze(frames, eps=FREEZE_EPS):
    """连续多帧几乎不动的检测。

    返回 ``{"frozen", "total", "longest", "eps"}``，``longest`` 是最长连续
    静止段长度（帧）。
    """
    luma = _as_luma(frames)
    if luma is None or luma.shape[0] < 2:
        return {"frozen": 0, "total": 0, "longest": 0, "eps": float(eps)}
    diffs = frame_diffs(luma)
    still = diffs <= float(eps)
    longest = 0
    run = 0
    for flag in still:
        if flag:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return {"frozen": int(still.sum()), "total": int(still.size),
            "longest": int(longest), "eps": float(eps)}


def continuity_verdict(prev_tail, cur_head, ratio_limit=SEAM_RATIO,
                        diff_limit=SEAM_DIFF, freeze_eps=FREEZE_EPS,
                        replay_tol=REPLAY_NCC, expected_replay=None):
    """给一道接缝下一个**可解释**的判定。

    返回::

        {
          "replay_frames": 识别出的复现窗口长度,
          "replay_error":  该窗口最差帧 NCC,
          "replay_median": 该窗口逐帧 NCC 中位数,
          "replay_tolerant": 是否走的重演级容差档,
          "seam_diff":     真接缝处的单帧跳变,
          "lurch":         切点后 3 对里的最坏一跳,
          "lurch_offset":  那一跳离切点几对（0 = 就是切点那一帧）,
          "lurch_ratio":   lurch / inner_median,
          "inner_median":  两侧段内运动量中位数,
          "ratio":         jump / inner_median,
          "jump_outlier":  bool,   # 跳变相对段内运动离群
          "replay_static": bool,   # 复现窗口本身是静止画面（geiru_drop 场景）
          "new_freeze":    {...},  # 新内容开头的冻结情况
          "verdict": "ok"|"stutter"|"jump"|"hard_cut"|"no_anchor",
          "reason": str,
        }

    ★★ 最重要的设计决定：**硬切不靠像素猜，靠规划告知**。

      像素证据能告诉我们"这里跳了"，但**分不清**这个跳是刻意的硬切还是
      失控的跳跃 —— 两者的像素表现一模一样。所以本函数接受一个
      ``expected_replay`` 参数：调用方（导演台）把**规划里的复现帧数**
      传进来。

        - ``expected_replay > 0``（规划说这一段该有回放锚定）而探针**没找到
          复现** → 判定 ``no_anchor``：**锚定根本没生效**，接缝必然硬跳。
          这是最严重的一类，因为整条链"看起来渲完了"。
          ★ 正因为喊它要去查 AddGuide / 尾锚，这个门槛必须**宽松到真实重演也能
          过线**：我们的 handoff 是 latent 钉住后重演（不是拷贝），:func:`find_replay_window`
          因此有严格档 + 重演容差档两档，``expected_replay`` 会作为容差档的长度锚。
          2026-12-05 之前只有严格档，一个五段会话里四道全都锚定成功的接缝被报了三道
          no_anchor（最差那道只差 0.0002），而真正看得见的跳（切点后第一对，3.1~7.7 倍
          段内运动）因为 no_anchor 抢先返回、一次都没被说出来。
        - ``expected_replay == 0``（规划说这是硬切段）→ 无论像素跳多少，
          判定都是 ``hard_cut``，**不必处理**。

      没有 ``expected_replay``（纯像素模式）时，退回用"有没有复现窗口"
      来推断硬切 —— 那是启发式，仅供离线诊断用。

    ★ 判定顺序（硬切不是事故）::

        no_anchor  规划有回放、实际没复现 -> 锚定失效，最严重
        stutter    复现窗口本身是静止画面 -> 读成卡顿（geiru_drop 场景）
        jump       跳变离群且新内容在接缝处急停 -> 不受控跳跃，建议重渲
        hard_cut   规划如此 / 无复现且两侧运动正常 -> 刻意硬切，不必处理
        ok         其余
        unknown    两侧画面取不出来（解码失败 / 空帧）—— **没测过**，不是通过
    """
    prev_luma = _as_luma(prev_tail)
    cur_luma = _as_luma(cur_head)
    replay = find_replay_window(prev_tail, cur_head, tol=replay_tol,
                                expect=expected_replay)
    k = int(replay["length"])

    if prev_luma is None or cur_luma is None or prev_luma.shape[0] == 0 \
            or cur_luma.shape[0] == 0:
        # ★ 2026-12-05（第 7 轮）：以前这里返回 ``ok`` —— "没画面可比"和"比过且健康"
        #   在判决字段上长得一模一样，于是一整条链可以带着几道从没测过的接缝交付成
        #   "接缝全部正常"。与 :func:`probe_files` 的解码失败同用一个 ``unknown``。
        return {
            "replay_frames": k, "seam_diff": 0.0, "inner_median": 0.0,
            "ratio": 0.0, "jump_outlier": False, "replay_static": False,
            "motion_collapse": False,
            "lurch": 0.0, "lurch_at": k, "lurch_offset": 0, "lurch_ratio": 0.0,
            "replay_error": float(replay["error"]),
            "replay_median": float(replay.get("median_ncc") or 0.0),
            "replay_tolerant": bool(replay.get("tolerant")),
            "new_freeze": detect_freeze(cur_head, eps=freeze_eps),
            "verdict": "unknown", "reason": "没有可比较的画面（解码没出帧）",
        }

    # 真接缝：复现窗口的最后一帧 -> 新内容的第一帧
    if k >= cur_luma.shape[0]:
        # 整段都是复现 —— 没有"新内容"可言
        seam_diff = 0.0
        new_frames = cur_luma
    else:
        seam_diff = float(np.abs(prev_luma[-1] - cur_luma[k]).mean())
        new_frames = cur_luma[k:]

    # 段内运动基准：上一段整段 + 下一段的新内容部分
    prev_profile = motion_profile(prev_luma)
    new_profile = motion_profile(new_frames)
    base = max(prev_profile["median"], new_profile["median"])
    ratio = (seam_diff / base) if base > 1e-6 else 0.0

    # ★ 切点**附近**的最坏一跳，而不只看切点那一帧。
    #   2026-12-05 在交付会话 PROJECT_NAME_FIX3 上量的（tools/band_edge.py 量未裁剪
    #   的分段，tools/join_look.py 与 tools/check_joins.py 量成片，帧号对得上）：
    #       接缝     切点那一帧   再后一对      段内中位数
    #       1->2      0.0188      0.1160(@+1)     0.0150   → 7.7 倍
    #       2->3      0.0284      0.1569(@+1)     0.0272   → 5.8 倍
    #       3->4      0.0699(@切) 0.0276          0.0224   → 3.1 倍
    #       4->5      0.0304      0.0318          0.0304   → 正常
    #   机制：钉住的前缀把运动**刹停**（带尾几帧只有带内中位数的一半），第一个
    #   自由 latent 再把欠下的运动一步补回来。所以「接缝那一帧像不像」会漏判 ——
    #   check_joins 只看 deltas[cut-1]，段1→段2、段2→段3 报的都是「在邻域内」，
    #   而肉眼看到的跳就在**下一对**。这里把切点后 3 对一起量，取最坏的那个。
    lurch, lurch_at, lurch_ratio = 0.0, k, 0.0
    edge = cur_luma[max(0, k - 1):k + 4]
    if edge.shape[0] >= 2:
        edge_diffs = frame_diffs(edge)
        lurch = float(edge_diffs.max())
        lurch_at = int(max(0, k - 1) + int(np.argmax(edge_diffs)))
        lurch_ratio = (lurch / base) if base > 1e-6 else 0.0
    # 第 0 对 = 切点那一帧；1 就是「切点后下一对」——实测最常见的落点
    lurch_offset = int(lurch_at - (k - 1))

    jump_outlier = bool(
        (ratio >= float(ratio_limit) and seam_diff >= float(diff_limit))
        or (lurch_ratio >= float(ratio_limit) and lurch >= float(diff_limit)))

    # 复现窗口本身是否静止（geiru_drop 的病灶）。
    # ★ 判据是**相对**的：复现窗口的运动量明显低于整段的运动量，才算静止。
    #   用绝对阈值（"小于 4×噪声底"）不行 —— 画面整体偏暗或颗粒重时，
    #   整段都在那个量级上，静止镜头与运动镜头分不开。
    replay_static = False
    replay_motion = 0.0
    if k >= 2:
        replay_profile = motion_profile(prev_luma[-k:])
        replay_motion = replay_profile["median"]
        # ★ 2026-12-05（第 7 轮）：基准里必须**扣掉复现窗口本身**。以前分母是整段
        #   prev_luma 的运动中位数，而文件级探针只解码末尾 64 帧、其中 39 帧就是被
        #   检的复现窗口 —— 分子是分母的一部分，比值恒在 1 附近，``stutter`` 这一支
        #   在真实接缝上**结构上打不出来**（合成自测里 prev 只有 8 帧、复现 4 帧，
        #   移动部分占多数，才碰巧能触发）。改成拿"复现之前的画面 + 新内容"当中位数：
        #   问的是「这段被重演的尾巴，比它前后的动作安静多少倍」。
        before_luma = prev_luma[:-k]
        before_motion = (motion_profile(before_luma)["median"]
                         if before_luma.shape[0] >= 2 else 0.0)
        segment_motion = max(before_motion, new_profile["median"])
        if segment_motion > 1e-6:
            replay_static = bool(replay_motion <= segment_motion * REPLAY_STATIC_RATIO)
        else:
            # 前后都几乎不动：复现窗口自然也不动
            replay_static = bool(replay_motion <= float(freeze_eps))

    new_freeze = detect_freeze(new_frames, eps=freeze_eps)
    # 运动塌陷：新内容在接缝处就停住（画面"急停"）——
    # 用**接缝处的冻结**判定，而不是整段中位数：整段中位数会被后面
    # 大段运动稀释，把真正的急停洗掉。
    motion_collapse = bool(new_freeze["longest"] >= 2)

    # 「跳」要说清是**哪一对**跳：只报"接缝跳变"，人会去查切点两侧，而实测最坏的
    # 那一跳常在切点之后第一对（见上方 ★）。
    if lurch_ratio >= float(ratio_limit) and lurch >= float(diff_limit) \
            and lurch > seam_diff:
        jump_desc = ("本段第 %d→%d 帧那一跳 %.4f = 段内运动 %.4f 的 %.1f 倍"
                     "（切点那一帧只有 %.4f）"
                     % (lurch_at, lurch_at + 1, lurch, base, lurch_ratio,
                        seam_diff))
    else:
        jump_desc = "接缝跳变 %.4f = 段内运动 %.4f 的 %.1f 倍" % (
            seam_diff, base, ratio)
    # 复现是靠「重演」对上的还是逐帧拷贝对上的，报里要说清楚（见 REPLAY_NCC_FLOOR）
    replay_desc = ("复现窗口 %d 帧" % k)
    if replay.get("tolerant"):
        replay_desc += ("（逐帧 NCC 中位 %.3f、最差 %.3f —— 重演级复现，不是逐帧拷贝）"
                        % (float(replay.get("median_ncc") or 0.0),
                           float(replay["error"])))

    # 接缝深V黑坑检测（仅连续接缝 k > 0）：前段正文亮、接缝处骤跌至纯黑、后段恢复亮。
    # 避免把「本该连续的段尾淡黑 -> 继承黑尾淡入」误判为 ok（V2 实测 4/5 道黑坑被漏报）。
    seam_black_dip = False
    seam_min_luma = 1.0
    if k > 0 and prev_luma.shape[0] >= 12 and cur_luma.shape[0] > k + 8:
        pre_cut = min(15, int(prev_luma.shape[0]) // 2)
        pre_body = float(np.median(prev_luma[:-pre_cut].mean(axis=(1, 2))))
        post_start = min(int(cur_luma.shape[0]) - 4, k + 12)
        post_body = float(np.median(cur_luma[post_start:].mean(axis=(1, 2))))
        seam_slice = np.concatenate(
            [prev_luma[-4:], cur_luma[k:min(int(cur_luma.shape[0]), k + 6)]],
            axis=0)
        seam_min_luma = float(seam_slice.mean(axis=(1, 2)).min())
        body_floor = min(pre_body, post_body)
        seam_black_dip = bool(
            pre_body >= TAIL_BLACK_BODY_MIN
            and post_body >= TAIL_BLACK_BODY_MIN
            and seam_min_luma <= body_floor * TAIL_BLACK_DROP_RATIO
            and seam_min_luma <= TAIL_BLACK_ABS_CEIL)
    black_dip_desc = ""
    if seam_black_dip:
        black_dip_desc = (
            "接缝出现深V黑坑（前段正文 %.1f → 坑底 %.1f → 后段恢复 %.1f / 255）"
            " —— 检查非末段配乐/正文是否误含 fade/dims/drops out 指令，或尾帧本身淡黑"
            % (pre_body * 255.0, seam_min_luma * 255.0, post_body * 255.0))

    if expected_replay is not None:
        expect = int(expected_replay)
        if expect > 0 and k == 0:
            verdict = "no_anchor"
            reason = ("规划要求这一段回放 %d 帧，但画面里找不到任何复现 —— "
                      "锚定没有生效，接缝必然硬跳（优先查 AddGuide / 尾锚）。"
                      "已按重演级容差判过：整窗逐帧 NCC 中位数 ≥%.2f 且最差帧"
                      " ≥%.2f 才算复现，这条线以下才敢喊锚定失效"
                      % (expect, REPLAY_NCC, REPLAY_NCC_FLOOR))
        elif expect == 0:
            verdict = "hard_cut"
            reason = "规划里这一段就是硬切（无回放锚定），接缝跳变不作为事故处理"
        elif seam_black_dip:
            verdict = "black_dip"
            reason = black_dip_desc
        elif replay_static:
            verdict = "stutter"
            reason = ("%s本身是静止画面，接缝读成卡顿 —— 对应社区的 "
                      "geiru_drop 场景（换锚点或丢弃复现帧）" % replay_desc)
        elif jump_outlier and motion_collapse:
            verdict = "jump"
            reason = ("%s，且新内容在接缝处急停 —— 不受控跳跃，建议重渲这一段"
                      % jump_desc)
        elif jump_outlier:
            verdict = "jump"
            reason = ("%s —— 不受控跳跃，建议重渲这一段" % jump_desc)
        else:
            verdict = "ok"
            reason = ("%s，接缝跳变 %.4f，段内运动 %.4f，比值 %.2f，未见离群"
                      % (replay_desc, seam_diff, base, ratio))
    else:
        # 纯像素模式：靠"有没有复现窗口"推断硬切（启发式）
        if seam_black_dip:
            verdict = "black_dip"
            reason = black_dip_desc
        elif replay_static:
            verdict = "stutter"
            reason = ("%s本身是静止画面，接缝读成卡顿 —— 对应社区的 "
                      "geiru_drop 场景（换锚点或丢弃复现帧）" % replay_desc)
        elif jump_outlier and motion_collapse:
            verdict = "jump"
            reason = ("%s，且新内容在接缝处急停 —— 不受控跳跃，建议重渲这一段"
                      % jump_desc)
        elif jump_outlier and k == 0:
            verdict = "hard_cut"
            reason = ("%s，但本段没有复现窗口（硬切段），两侧画面各自运动"
                      "正常 —— 刻意硬切，不必处理" % jump_desc)
        elif jump_outlier:
            verdict = "jump"
            reason = ("%s —— 不受控跳跃，建议重渲这一段" % jump_desc)
        else:
            verdict = "ok"
            reason = ("%s，接缝跳变 %.4f，段内运动 %.4f，比值 %.2f，未见离群"
                      % (replay_desc, seam_diff, base, ratio))

    return {
        "replay_frames": k,
        "replay_error": float(replay["error"]),
        "replay_median": float(replay.get("median_ncc") or 0.0),
        "replay_tolerant": bool(replay.get("tolerant")),
        "expected_replay": (None if expected_replay is None
                            else int(expected_replay)),
        "seam_diff": float(seam_diff),
        "inner_median": float(base),
        "ratio": float(ratio),
        "lurch": float(lurch),
        "lurch_at": int(lurch_at),
        "lurch_offset": int(lurch_offset),
        "lurch_ratio": float(lurch_ratio),
        "jump_outlier": jump_outlier,
        "motion_collapse": motion_collapse,
        "replay_static": replay_static,
        "replay_motion": float(replay_motion),
        "segment_motion": float(prev_profile["median"]),
        "seam_black_dip": seam_black_dip,
        "seam_min_luma": float(seam_min_luma),
        "new_freeze": new_freeze,
        "verdict": verdict,
        "reason": reason,
    }


def score_candidate(prev_tail, cand_frames, face_score=None,
                    ratio_limit=SEAM_RATIO, diff_limit=SEAM_DIFF,
                    freeze_eps=FREEZE_EPS, replay_tol=REPLAY_NCC,
                    expected_replay=None):
    """给一个候选渲染打分（越高越好，0..1）。

    三项加权：

    * **接缝连续性**（权重 0.55）：与上一段尾部的衔接有多稳。
    * **冻结帧**（权重 0.25）：新内容开头有没有"卡住"。
    * **人脸一致性**（权重 0.20）：可选，外部传入（见 ``face_qc.judge``）。

    ★ 权重是**默认值**，不是真理：社区的经验是"接缝崩了整段就废了，人脸飘
      一点还能靠修脸救"，所以接缝占大头。
    """
    verdict = continuity_verdict(prev_tail, cand_frames, ratio_limit=ratio_limit,
                                  diff_limit=diff_limit, freeze_eps=freeze_eps,
                                  replay_tol=replay_tol,
                                  expected_replay=expected_replay)
    seam_score = 1.0
    if verdict["verdict"] in ("jump", "no_anchor", "black_dip"):
        seam_score = 0.0
    elif verdict["verdict"] == "hard_cut":
        seam_score = 0.45
    elif verdict["verdict"] == "stutter":
        seam_score = 0.6

    longest = verdict["new_freeze"]["longest"]
    freeze_score = 1.0 if longest < 2 else max(0.0, 1.0 - 0.2 * (longest - 1))

    face = 1.0 if face_score is None else float(face_score)
    face = max(0.0, min(1.0, face))

    total = 0.55 * seam_score + 0.25 * freeze_score + 0.20 * face
    return {
        "score": float(total),
        "seam_score": float(seam_score),
        "freeze_score": float(freeze_score),
        "face_score": float(face),
        "verdict": verdict["verdict"],
        "reason": verdict["reason"],
        "detail": verdict,
    }


def rank_candidates(prev_tail, candidates, face_scores=None,
                    ratio_limit=SEAM_RATIO, diff_limit=SEAM_DIFF,
                    freeze_eps=FREEZE_EPS, replay_tol=REPLAY_NCC,
                    expected_replay=None):
    """给一组候选（同一段的多份渲染）排序。

    ``candidates`` 是 ``[(label, frames), ...]``；``face_scores`` 可选，
    与 ``candidates`` 等长的 ``[score, ...]``。

    返回按分数从高到低排好的 ``[{"label", "score", ...}, ...]``。
    ★ 分数相同时**保持传入顺序**（稳定排序）—— 同分时"先渲的那份"优先，
      免得重渲顺序被悄悄改掉。
    """
    rows = []
    for idx, item in enumerate(candidates or []):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            label, frames = item
        else:
            label, frames = "cand_%02d" % (idx + 1), item
        face = None
        if face_scores is not None and idx < len(face_scores):
            face = face_scores[idx]
        scored = score_candidate(prev_tail, frames, face_score=face,
                                 ratio_limit=ratio_limit, diff_limit=diff_limit,
                                 freeze_eps=freeze_eps, replay_tol=replay_tol,
                                 expected_replay=expected_replay)
        row = {"label": label, "index": idx}
        row.update(scored)
        rows.append(row)
    rows.sort(key=lambda r: -r["score"])
    return rows


# ---------------------------------------------------------------------------
# 文件级入口：从 mp4 取帧再判定
# ---------------------------------------------------------------------------
# 探针用的降采样倍数。
#
# ★ 这个值是**测出来的**，不能随手改。实测同一对真 mp4（第二段开头逐帧
#   复现第一段尾部），不同降采样倍数下的逐帧 NCC：
#       step=1  0.967  → 判定 ok        （全分辨率）
#       step=2  0.963  → 判定 ok        ← 选这个
#       step=4  0.953  → 判定 jump      ← 已经掉到阈值边缘，误判
#       step=8  ——     → 判定 stutter    ← 完全崩
#   降采样省掉了 RGB 转换与全分辨率数组分配（16.5s → 0.07s，快 200 倍），
#   但**超过 2 倍就丢掉了 NCC 需要的结构信息**。
#
# 为什么不直接用 step=1（无降采样）：它慢 200 倍。8 段链 7 道接缝就是
# 2 分钟，比渲一段还贵 —— 体检绝不能变成瓶颈。
PROBE_STEP = 2


def _decode(path, head=None, tail=None):
    """从视频里取头部/尾部若干帧（numpy HW，0..1 的 float32 亮度）。

    ★★★ 性能是这里的第一约束。第一版解 ``rgb24`` 全分辨率，**一段 8 秒
      960x544 要 16.5 秒** —— 一条 8 段链跑 7 次接缝就是 2 分钟，比渲一段
      还贵，等于让体检变成瓶颈。改成**灰度 + 降采样**之后，同一段只要
      **0.07 秒**（快 200 倍）。

      为什么灰度够用：接缝判定要的是亮度结构（运动量、跳变、NCC），
      色彩细节对判据没有贡献。而 RGB24 的转换与全分辨率数组分配才是
      那 16 秒的来源 —— 降采样同时省掉了两者。

    ★ 只解需要的部分：``head`` 解到第 N 帧就停；``tail`` 解完整条但只保留
      最后 N 帧（PyAV 没有可靠的尾部 seek，实测从头解一遍灰度只要 0.07s）。

    ★ 惰性 import av：这个模块的其余部分（纯 numpy）要能在**没有 PyAV** 的
      环境里跑单测。
    """
    try:
        import av
    except ImportError:
        return None
    frames = []
    try:
        with av.open(path) as container:
            stream = next(s for s in container.streams if s.type == "video")
            stream.thread_type = "AUTO"
            for i, frame in enumerate(container.decode(stream)):
                if head and i >= head:
                    break
                arr = frame.to_ndarray(format="gray")
                frames.append(np.ascontiguousarray(arr[::PROBE_STEP,
                                                      ::PROBE_STEP]))
    except Exception:
        return None
    if not frames:
        return None
    if tail and len(frames) > tail:
        frames = frames[-tail:]
    out = np.asarray(frames, dtype=np.float32)
    if out.max() > 1.5:                 # 0..255 的灰度
        out = out / 255.0
    return out


def probe_files(prev_path, cur_path, expected_replay=None, probe_frames=64):
    """两道视频之间的接缝判定（文件级入口）。

    ``expected_replay`` 传规划里的回放帧数 —— **这是硬切与失控跳跃的唯一
   可靠分界**，像素本身分不出来（见 :func:`continuity_verdict` 的说明）。
    传 ``None`` 则退回纯像素推断。
    """
    tail = _decode(prev_path, tail=probe_frames)
    head = _decode(cur_path, head=probe_frames)
    if tail is None or head is None:
        return {
            "replay_frames": 0,
            "seam_diff": 0.0,
            "inner_median": 0.0,
            "ratio": 0.0,
            "jump_outlier": False,
            "replay_static": False,
            "motion_collapse": False,
            "new_freeze": {"frozen": 0, "total": 0, "longest": 0,
                           "eps": FREEZE_EPS},
            "expected_replay": (None if expected_replay is None
                                else int(expected_replay)),
            "verdict": "unknown",
            "reason": "无法解码视频（缺 PyAV 或文件损坏）",
        }
    return continuity_verdict(tail, head, expected_replay=expected_replay)


def format_rank_table(rows):
    """把排序结果渲染成可直接进运行报告的文本。"""
    if not rows:
        return ""
    lines = ["| 候选 | 分数 | 接缝判定 | 复现帧 | 说明 |",
             "| --- | --- | --- | --- | --- |"]
    for row in rows:
        detail = row.get("detail", {})
        lines.append("| %s | %.3f | %s | %d | %s |" % (
            row.get("label", ""), row.get("score", 0.0),
            row.get("verdict", ""), int(detail.get("replay_frames", 0) or 0),
            row.get("reason", "")))
    return "\n".join(lines)


def _median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else 0.0


def tail_black_dip(frames, tail_frames=39, replay_frames=0,
                   body_min=TAIL_BLACK_BODY_MIN,
                   drop_ratio=TAIL_BLACK_DROP_RATIO,
                   abs_ceil=TAIL_BLACK_ABS_CEIL):
    """检测非末段结尾是否异常淡黑（会导致下一段继承黑尾并在接缝处形成黑坑）。

    ``frames`` 支持 4D RGB、3D 灰度序列或 1D 逐帧亮度均值序列（0..1 或 0..255）。
    仅当段身中位亮度 >= ``body_min`` 且段尾末 4 帧最低亮度 <=
    ``min(body_luma * drop_ratio, abs_ceil)`` 时判 ``dip=True``，避免误报全片恒暗镜头。
    """
    if frames is None:
        return None
    arr = np.asarray(frames)
    if arr.size == 0:
        return None
    if arr.ndim == 1:
        seq = arr.astype(np.float32)
        if seq.size > 0 and float(seq.max()) > 1.5:
            seq = seq / 255.0
    else:
        luma = _as_luma(arr)
        if luma is None:
            return None
        seq = luma.mean(axis=(1, 2)).astype(np.float32)
    n = int(seq.shape[0])
    tail_n = max(4, min(int(tail_frames or 39), n))
    rep_n = max(0, min(int(replay_frames or 0), n - tail_n))
    if n < 12:
        return None
    body_slice = seq[rep_n:n - tail_n]
    if body_slice.size < 4:
        fallback_cut = min(17, tail_n, max(4, n // 3))
        body_slice = seq[rep_n:n - fallback_cut]
    if body_slice.size < 4:
        return None
    body_luma = float(np.median(body_slice))
    tail_end = seq[max(0, n - 4):]
    min_local = int(np.argmin(tail_end))
    min_frame = max(0, n - int(tail_end.shape[0])) + min_local
    end_luma = float(tail_end[min_local])
    threshold = min(body_luma * float(drop_ratio), float(abs_ceil))
    dip = bool(body_luma >= float(body_min) and end_luma <= threshold)
    start_frame = None
    if dip:
        drop_mark = body_luma * 0.70
        scan_lo = max(0, n - tail_n)
        for idx in range(n - 1, scan_lo - 1, -1):
            if float(seq[idx]) >= drop_mark:
                start_frame = min(n - 1, idx + 1)
                break
        if start_frame is None:
            start_frame = scan_lo
    return {
        "dip": dip,
        "body_luma": body_luma,
        "end_luma": end_luma,
        "threshold": float(threshold),
        "drop_ratio": (end_luma / body_luma) if body_luma > 1e-6 else 1.0,
        "min_frame": int(min_frame),
        "start_frame": start_frame,
        "frames": n,
    }


def tail_black_dip_note(info):
    """把 :func:`tail_black_dip` 的结果格式化为一行告警文案；正常时返回 ``None``。"""
    if not info or not info.get("dip"):
        return None
    return (
        "尾黑告警：非末段结尾亮度从段身 %.1f 骤跌到 %.1f/255（第 %s 帧起跌，最低第 %d 帧）"
        " —— 下一段会继承该黑尾并在接缝处形成黑闪坑；请检查非末段提示词是否误含 "
        "dims/fade/drops out 等片尾收尾指令（或设 MARQUEE_TAIL_BLACK_VETO=1 自动换种子重采）"
        % (float(info["body_luma"]) * 255.0,
           float(info["end_luma"]) * 255.0,
           str(info["start_frame"]) if info.get("start_frame") is not None else "?",
           int(info["min_frame"]))
    )


def tail_wind_down(mad, keep, ratio=REPLAY_STATIC_RATIO):
    """Is the tail we are about to pin as *quiet* as a clip ending?

    ``mad`` is a segment's per-frame inter-frame difference series (``frame_mad``
    from :func:`marquee_director.engine.lighting_stability`, same 0-based frame
    convention), ``keep`` is the handoff window width in frames. A chain anchors
    segment N+1 on segment N's **last** ``keep`` frames -- and a clip's last frames
    are exactly where the model stops moving: it was trained to finish shots that
    way. Measured on the 2026-12-11 live chain: seg_01's outgoing 39-frame window
    sits at 0.327x of its own body median (0.01189 vs 0.03641), while seg_02's --
    which ends inside post-cut action -- is at 1.84x. So the asymmetry is real and
    it is per-segment, which is why this is a readout and not a fixed assumption.

    Pure python on the series we already measured: no second pixel pass, and no
    numpy, so the render path can call it wherever ``frame_mad`` is at hand.
    Returns ``None`` when there is not enough of a body to compare against -- a
    short segment's "tail" is the whole segment, and the ratio would be 1.0 by
    construction, which is the exact trap the 2026-12-05 denominator fix documents.
    """
    series = [float(v) for v in (mad or [])]
    keep = int(keep or 0)
    if keep < 8 or len(series) < keep + 12:
        return None
    tail = _median(series[-keep:])
    body = _median(series[:-keep])
    if body <= 1e-9:
        return None
    quiet = tail <= body * ratio
    return {"tail": tail, "body": body, "ratio": tail / body,
            "frames": keep, "quiet": quiet}


def tail_wind_note(info):
    """One line about the outgoing handoff window's motion, or ``None``.

    Always prints the number when there is one (this is a cross-render comparison
    readout, the same role the per-segment speed line plays), and adds the
    explanation only when the window is actually the quiet end of the shot.
    Deliberately not a fault and no ``⚠``: an ending that settles is what the model
    does, and no pixel here is recoverable -- "替它接上动作" would be fabrication.
    """
    if not info:
        return None
    line = ("交接尾巴运动量：本段末尾 %d 帧的帧间差中位 %.5f，是它前面段身 %.5f 的 "
            "%.2f 倍" % (info["frames"], info["tail"], info["body"], info["ratio"]))
    if not info.get("quiet"):
        return line
    return (line + "（低于 %.2f）—— 模型按训练习惯把镜头收尾了，而下一段要钉住的就是"
                    "这一下。接缝那一帧本身没有台阶（2026-12-11 四段实测 0.77--0.93x），"
                    "观众在接点读到的「接不上」是运动量落差而不是画面错位；能动的手只有"
                    "别让每段都以静止收场（剧本尾句写动作）或缩短 handoff 少钉几帧，"
                    "像素侧没有可恢复的「原画面」能替它。" % REPLAY_STATIC_RATIO)


def _selftest():
    """最小自检：复现协议、硬切不该误报、静止复现该被抓出来。

    ★ 合成画面必须**亮度恒定 + 平移**。第一版用了正弦亮度，相位回绕让两个
      不同场景算出同样的亮度剖面，于是"硬切"被误判成"有复现"——那是**测试
      数据的缺陷**，不是判据的缺陷。真实镜头的亮度不会周期性回绕。
    """
    rng = np.random.RandomState(7)

    # 固定纹理底：只有单列亮块的画面 94% 是常量，NCC 判不出平移
    texture = rng.rand(16, 16, 1).astype(np.float32) * 0.25

    def pan(n, x0=0.0, bright=0.5, still=False):
        """有纹理 + 平移的合成镜头（still=True 则完全不动）。"""
        out = []
        for i in range(n):
            frame = np.clip(bright + texture, 0, 1).repeat(3, axis=2)
            if not still:
                col = int((i + x0) % 16)
                frame[:, col] = bright + 0.35
            out.append(np.clip(frame + rng.normal(0, 0.002, frame.shape), 0, 1))
        return np.asarray(out, dtype=np.float32)

    prev = pan(8)
    # 正常接续：开头 4 帧是 prev 尾部逐帧复现，之后是新内容（亮度相同、继续平移）
    cur = np.concatenate([prev[-4:], pan(6, x0=4)], axis=0)
    v = continuity_verdict(prev, cur)
    print("normal  ->", v["verdict"], "replay=%d" % v["replay_frames"], v["reason"])

    # 静止复现：上一段尾部是静止画面 -> stutter
    still = pan(4, still=True)
    prev_still = np.concatenate([pan(4), still], axis=0)
    v2 = continuity_verdict(prev_still,
                            np.concatenate([still, pan(6, x0=8)], axis=0))
    print("stutter ->", v2["verdict"], "replay=%d" % v2["replay_frames"], v2["reason"])

    # 硬切：没有复现窗口（亮度整体不同），两段各自运动正常
    other = pan(8, x0=3, bright=0.2)
    v3 = continuity_verdict(prev, other)
    print("hardcut ->", v3["verdict"], "replay=%d" % v3["replay_frames"], v3["reason"])

    rows = rank_candidates(prev, [("A", cur), ("B", other)])
    print(format_rank_table(rows))


if __name__ == "__main__":
    _selftest()
    print("OK")
