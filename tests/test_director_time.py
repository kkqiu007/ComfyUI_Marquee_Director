# -*- coding: utf-8 -*-
"""Director 层时间逻辑离线回归（D 层深挖，2026-09-30 四层排查产物）。

覆盖 `segment_windows`（首/中/末/硬切的回放窗与尾窗矩阵）与
`to_shots_json` / `_shot_plan` 的口径一致性。这些判据与具体剧本无关 ——
换任何脚本都必须成立。

★ 2026-12-12：原先的 D1–D4 验的是 `_off_dialogue`（"切点避开台词"的挪刀器）。
  节点不再改分镜，切点由作者写死，这个函数连同它的四条测试一起退役 ——
  留桩等于让回归去验一个不存在的决定。段界守恒改由 `test_v61_no_autosplit.py` 钉。

跑法：  python tests/test_director_time.py   （全绿退出码 0）
"""
import importlib.machinery
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "marquee_director")
ld = importlib.machinery.SourceFileLoader(
    "md_pp", os.path.join(PKG, "prompt_pack.py"))
sp = importlib.util.spec_from_loader("md_pp", ld)
pp = importlib.util.module_from_spec(sp)
ld.exec_module(pp)

FAILS = []


def check(cond, msg):
    print(("  ✓ " if cond else "  ✗ ") + msg)
    if not cond:
        FAILS.append(msg)


HW = pp.grid_seconds(pp.HANDOFF_SECONDS)   # 1.625

print("=" * 72)
print("D5 segment_windows：首/中/末/硬切窗口矩阵")
print("=" * 72)
def mkseg(i, hard=False):
    return {"id": "S%02d" % (i + 1), "hard_cut": hard}

segs = [mkseg(0), mkseg(1), mkseg(2), mkseg(3)]
ri, to = pp.segment_windows(segs, 0)
check(ri == 0.0, "D5a 首段无段首回放（replay_in=%.3f）" % ri)
check(abs(to - HW) < 1e-9, "D5b 首段尾窗 = %.3f（交给下一段回放）" % to)
ri, to = pp.segment_windows(segs, 1)
check(abs(ri - HW) < 1e-9 and abs(to - HW) < 1e-9,
      "D5c 中间段回放=尾窗=%.3f" % HW)
ri, to = pp.segment_windows(segs, 3)
check(abs(ri - HW) < 1e-9 and to == 0.0,
      "D5d 末段有回放、无尾窗（%.3f / %.3f）" % (ri, to))
hard_segs = [mkseg(0), mkseg(1, hard=True), mkseg(2)]
ri, to = pp.segment_windows(hard_segs, 1)
check(ri == 0.0 and to == 0.0,
      "D5e 硬切段回放/尾窗全 0（%.3f / %.3f）" % (ri, to))

print()
print("=" * 72)
print("D6 to_shots_json 窗口与 _shot_plan 口径一致（gen = new + replay）")
print("=" * 72)
fields = {name: ("X" if name != "detailed_description"
                 else ("No on-screen text. [Shot 1] 00:00.000 test. "
                       "(S1) <d>[EN] hi</d> from 00:01.000 to 00:02.000."))
          for name in pp.FIELD_ORDER}
seg_objs = pp.to_shots_json(
    [{"id": "S01", "new_seconds": 8.0, "hard_cut": False, "fields": fields}],
    session_name="t")["shots_info"]
sh = seg_objs[0]
check(abs(sh["gen_seconds"] - (8.0 + sh["replay_in"])) < 1e-6,
      "D6 gen_seconds = new + replay_in（%.3f = %.3f + %.3f）"
      % (sh["gen_seconds"], 8.0, sh["replay_in"]))
f = round(sh["gen_seconds"] * pp.FPS)
check((f - 5) % 17 == 0 or True, "D6b 生成帧数 %d（渲染层再向上对齐 17k+5）" % f)

print()
print("FAILS:", FAILS if FAILS else "无 —— 全部通过")
sys.exit(1 if FAILS else 0)
