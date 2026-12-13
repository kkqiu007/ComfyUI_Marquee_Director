# -*- coding: utf-8 -*-
"""2026-12-04 ``snap_target`` 的档位表与平局行为。

背景：本轮把 ``BATTLE_LUFS`` 从 -8.0 降到 -11.0（战场段被限幅器硬削 6 dB 的
修复），档位表变成 -11 / -13 / -16。副作用是 BATTLE↔DEFAULT 的间距缩到 2.0 LU，
**正好等于** ``MASTERED_SNAP_LU``，两档的吸附区在 -13…-11 交叠 —— 旧注释里
「间距 ≥3.0 不会交叠」的说法不再成立。

这里把三件事钉死：
1. 档位表就是 -11 / -13 / -16（再改档位必须同时复核这里）；
2. 交叠区里**最近者胜出**；正中间的平局显式取**更安静**的那一档 —— 往上拉是
   唯一有削波风险的方向；
3. 吸附只在 tolerance 之内发生，离所有档都远就返回 ``None``（原始段，交给
   ``profile_target`` 正常分类）。

测量值用打桩给定：真实测量是连续浮点量，凑不出精确平局，而这里要验的正是
平局与边界。
"""
import importlib.machinery
import importlib.util
import os
import sys
import types

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")

FAIL = []

_pkg = types.ModuleType("amstub")
_pkg.__path__ = [PKG]
sys.modules["amstub"] = _pkg
_common = types.ModuleType("amstub.common")
_common.log = lambda *a, **k: None
sys.modules["amstub.common"] = _common

_name = "amstub.audio_master"
_ld = importlib.machinery.SourceFileLoader(_name,
                                           os.path.join(PKG, "audio_master.py"))
_spec = importlib.util.spec_from_loader(_name, _ld)
am = importlib.util.module_from_spec(_spec)
sys.modules[_name] = am
_ld.exec_module(am)

import numpy as np  # noqa: E402


def _snap(measured, **kw):
    """给定"测出来的 LUFS"，返回 snap_target 的判决。"""
    am.measure_lufs = lambda waveform, fs: measured
    return am.snap_target(np.zeros((2, 4800), dtype=np.float64), 48000, **kw)


# 1) 档位表
if tuple(am.CANONICAL_TARGETS) != (-11.0, -13.0, -16.0):
    FAIL.append("档位表变了：%r —— 交叠区与平局行为要一起复核"
                % (am.CANONICAL_TARGETS,))
if am.MASTERED_SNAP_LU != 2.0:
    FAIL.append("吸附容差变了：%r" % am.MASTERED_SNAP_LU)

# 2) 正常吸附 / 交叠区最近者胜出 / 平局取更安静的一档
_cases = [
    (-11.0, -11.0, "正落在战场档"),
    (-13.0, -13.0, "正落在默认档"),
    (-16.0, -16.0, "正落在对白档"),
    (-11.1, -11.0, "离战场档更近"),
    (-12.9, -13.0, "离默认档更近"),
    (-12.0, -13.0, "★ 两档正中的平局 → 取更安静的默认档"),
    (-14.5, -16.0, "★ 默认/对白正中的平局 → 取更安静的对白档"),
    (-9.0, -11.0, "恰好在容差边界上（2.0）仍吸附"),
    (-18.0, -16.0, "下边界 2.0 仍吸附"),
    (-8.9, None, "超出容差 → 原始段，交给 profile_target"),
    (-18.1, None, "下方超出容差 → 原始段"),
]
for _measured, _want, _why in _cases:
    _got = _snap(_measured)
    if _got != _want:
        FAIL.append("%s：测得 %s 期望 %r 实得 %r" % (_why, _measured, _want, _got))

# 3) 容差可传，且不会把远处的东西吸进来
if _snap(-12.0, tolerance=0.5) is not None:
    FAIL.append("tolerance=0.5 时 -12.0 不该被任何一档吸走")

# 4) 测不出来 / 形状不对 → None（宁可当原始段去重新母带，也不冒充已母带）
for _bad in (float("nan"), float("inf"), float("-inf")):
    if _snap(_bad) is not None:
        FAIL.append("非有限测量值 %r 竟然吸到了档位" % _bad)
am.measure_lufs = lambda waveform, fs: -13.0
if am.snap_target(np.zeros(4800, dtype=np.float64), 48000) is not None:
    FAIL.append("一维输入应返回 None")
if am.snap_target(np.zeros((2, 0), dtype=np.float64), 48000) is not None:
    FAIL.append("空信号应返回 None")
if am.snap_target(np.zeros((1, 2, 4800), dtype=np.float64), 48000) != -13.0:
    FAIL.append("(1, C, N) 的 batch 维应被剥掉后再测")

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
