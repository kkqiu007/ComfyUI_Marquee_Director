# -*- coding: utf-8 -*-
"""第 22 轮回归：层次塌陷（四分位跨度）检测。

现场（2026-12-06，PROJECT_NAME_FIX3/seg_01）
--------------------------------------------
用户报"成像崩溃"。逐帧量下来，**不是**花屏、不是压缩块、不是坏帧：

* 编码后的 Y 平面只占 **16--46**（limited 合法区间 16--235）—— 整段只用了
  13.7% 的亮度量程；
* 60.6% 的 16x16 块内部 std < 0.01（不到 2 个量化级）；
* 频谱上没有 period-16 的峰（1.02，平坦）→ **没有** 16px 网格，日志里那个
  「暗部网格台阶 1.36/1.39」是低亮度下这个指标本身的偏置，不是马赛克；
* 运动段（帧 41--60）主体融成一团白糊。

所以真正缺的那句话是"这一段的亮度只用了 12%"。像素有限、latent 有限、无彩色块，
三道现成的门全都会放行 —— 这就是本文件要钉的第 22 轮新门。

守六条：
  ① 真实那种暗段（16--46）必须命中，且理由里给出量程百分比；
  ② 正常量程（0--255 全用）不许误报；
  ③ float[0,1] 与 uint8[0,255] 两种输入口径一致；
  ④ 一段里夹一帧全黑不能把整段判成塌陷（取中位亮度那一帧）；
  ⑤ `MARQUEE_TONAL_IQR_MIN=0` 时整体关闭；
  ⑥ 形状不对返回 None 而不是炸。

跑法：``python tests/test_v42_tonal_range.py``
"""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from marquee_director import engine as E  # noqa: E402

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  [FAIL]", msg)
    return bool(cond)


def _gradient(n=24, h=64, w=96, lo=16, hi=46):
    """一段横向渐变，亮度落在 [lo, hi] —— 复刻现场那种"只用了 30 级"的暗段。"""
    ramp = torch.linspace(lo / 255.0, hi / 255.0, w)
    frame = ramp.view(1, w, 1).expand(h, w, 3)
    return frame.unsqueeze(0).repeat(n, 1, 1, 1).contiguous()


def test_dark_clip_is_flagged():
    print("① 暗段（16--46）必须命中")
    clip = _gradient()
    stats = E.tonal_range(clip)
    check(stats is not None, "tonal_range 不该返回 None")
    if stats:
        check(stats["iqr"] < 45, "四分位跨度应小于门槛，实得 %.1f" % stats["iqr"])
        check(abs(stats["p1"] - 16) < 2, "p1 应接近 16，实得 %.1f" % stats["p1"])
        check(abs(stats["p75"] - 38.5) < 4, "p75 应接近 38.5（线性渐变），实得 %.1f" % stats["p75"])
    note = E.tonal_range_note(clip, where="seed1")
    check(note is not None, "暗段应产出一句告警")
    if note:
        check("层次塌陷" in note, "告警里要出现「层次塌陷」这个词")
        check("%" in note, "告警里要给出量程百分比")
        check("生成结果本身" in note,
              "告警必须说明这不是解码侧弄坏的（否则用户会去改编码参数）")


def test_normal_clip_stays_quiet():
    print("② 正常量程不许误报")
    clip = _gradient(lo=0, hi=255)
    stats = E.tonal_range(clip)
    check(stats is not None and stats["iqr"] > 100,
          "全量程素材的 IQR 应 > 100，实得 %r" % (stats and stats["iqr"],))
    check(E.tonal_range_note(clip) is None, "全量程素材不该告警")


def test_uint8_matches_float():
    print("③ uint8 与 float 两种口径一致")
    f = _gradient()
    u = (f * 255.0).round().clamp(0, 255).to(torch.uint8)
    sf, su = E.tonal_range(f), E.tonal_range(u)
    check(sf is not None and su is not None, "两种输入都要能测")
    if sf and su:
        check(abs(sf["iqr"] - su["iqr"]) <= 2.0,
              "两种口径的 IQR 应一致：%.1f vs %.1f" % (sf["iqr"], su["iqr"]))


def test_one_black_frame_does_not_flip_verdict():
    print("④ 夹一帧全黑不改变整段判决")
    clip = _gradient(lo=0, hi=255)
    clip[0] = 0.0
    check(E.tonal_range_note(clip) is None,
          "首帧黑场不该把一段全量程素材判成曝光塌陷")


def test_switch_off():
    print("⑤ MARQUEE_TONAL_IQR_MIN=0 关闭")
    old = E.TONAL_IQR_MIN
    E.TONAL_IQR_MIN = 0.0
    try:
        check(E.tonal_range_note(_gradient()) is None, "门槛设 0 时应完全不报")
    finally:
        E.TONAL_IQR_MIN = old


def test_bad_shape():
    print("⑥ 形状不对返回 None")
    check(E.tonal_range(torch.zeros(8, 32, 32)) is None, "3 维应返回 None")
    check(E.tonal_range(torch.zeros(0, 32, 32, 3)) is None, "0 帧应返回 None")
    check(E.tonal_range_note(torch.zeros(8, 32, 32)) is None, "告警函数也要能容忍")


for fn in (test_dark_clip_is_flagged, test_normal_clip_stays_quiet,
           test_uint8_matches_float, test_one_black_frame_does_not_flip_verdict,
           test_switch_off, test_bad_shape):
    fn()

if FAIL:
    print("\n发现 %d 处问题：" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("\n全部通过：层次塌陷可测、可解释、不误报、可关闭。")
