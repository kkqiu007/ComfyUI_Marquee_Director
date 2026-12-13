# -*- coding: utf-8 -*-
"""v57 回归：**进度条闭合之后，心跳不许再说「卡在同一个 step 里」**（2026-12-11，14:08 那条）。

现场：段 3（345 帧）在 14:01:59 采完 20/20，接着进 AV 解码。14:08 与 14:18 两次心跳都写
「自上次报时 step 计数**没变** —— 要么卡在同一个 step 里换页……要么真的停了」。可 step
已经不可能是「同一个 step」：计数到头了，剩下的是进度条**管不到**的那几路（VAE 解码、
质检、写盘、whisper）。这句话把「正在解码」说成「疑似死锁」，而本包判「要不要人工干预
队列」的唯一硬证据就是它 —— 误报的代价是用户停掉一段已经跑完 112 分钟采样的活。

所以 :func:`routes._slow_phase_note` 必须按 **step 是否已经到头** 分岔：到头 → 说清
剩下的是解码/质检；没到头且计数没动 → 才保留换页/停滞那句话。首报分支不动。

跑法（ComfyUI 的内嵌解释器，离线，不需要显卡）::

    python tests/test_v57_closed_phase_heartbeat.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from marquee_director import routes  # noqa: E402

FAIL = []
PHASE = "条件编码 → 采样 → AV 解码 → 质检"


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  [FAIL]", msg)
    return cond


def _note(step, first_now, later_now):
    """同一节点连问两次：首次报时 + 一次 ``_SLOW_PHASE_REPEAT_S`` 之后的复述。"""
    routes._slow_state.clear()
    kw = dict(step_reader=lambda _nid: step, vram_reader=lambda: 409 * 2 ** 20)
    routes._slow_phase_note("700", PHASE, first_now, first_now, **kw)
    return routes._slow_phase_note("700", PHASE, later_now, later_now, **kw)


print("① 进度条闭合（20/20 不动）：说「剩下的是解码/质检」，不说「疑似卡住」")
line = _note((20.0, 20.0), 7800.0, 8400.0) or ""
check(line, "闭合之后仍要出心跳（本相位确实跑了 130 分钟）")
check("采样已经走到 20/20" in line, "应当点明计数已到头上，实得：%s" % line[:200])
check("要么真的停了" not in line, "闭合形状不许再写卡死二选一：%s" % line[:200])
check("卡在同一个 step 里" not in line, "同上：换页那句只属于没到头的形状")

print("② 还没闭合（3/20 不动）：保留换页/停滞那句话，别顺手吞掉真信号")
line = _note((3.0, 20.0), 7800.0, 8400.0) or ""
check("step 计数**没变**" in line, "未闭合且计数没动，仍须按原样报警：实得 %s" % line[:200])
check("要么真的停了" in line, "这条判词不能因为①的分岔一起改掉：实得 %s" % line[:200])

print("③ 计数在动（18/20 → 20/20）：走「在推进，只是慢」，不进任何走形分支")
routes._slow_state.clear()
state = {"v": (18.0, 20.0)}


def _reader(_nid):
    v = state["v"]
    state["v"] = (20.0, 20.0)
    return v


kw = dict(step_reader=_reader, vram_reader=lambda: 409 * 2 ** 20)
routes._slow_phase_note("700", "采样", 7800.0, 7800.0, **kw)
line = routes._slow_phase_note("700", "采样", 8400.0, 8400.0, **kw) or ""
check("从 step 18 走到 20" in line, "计数在动就是推进，实得 %s" % line[:200])

print("④ 静态：闭合判词必须在「没变」报警之前判（顺序写反等于这条修复不存在）")
src = open(os.path.join(ROOT, "marquee_director", "routes.py"), encoding="utf-8").read()
body = src[src.index("def _slow_phase_note("):]
body = body[:body.index("\ndef ")]
# ★ 三条都锚在**要发出去的句面**上，不锚在散文本上：注释里引用过「没变」那句话，
#   拿散字符串当顺序哨兵会先命中注释，静态断言就会把正确的代码判成错的。
check(body.index("（首次报时：下一次会说明这") < body.index("step[0] >= step[1]")
      < body.index("step 计数**没变**"), "分岔顺序：首报 → 闭合 → 没变")
check(body.index("elif step is None or prev.get") < body.index("step[0] >= step[1]"),
      "闭合判词必须嵌在「计数没动」那一支里——提到它外面就会盖掉推进证据")
routes._slow_state.clear()

if FAIL:
    print("\n发现 %d 处问题：" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("\n全部通过：闭合的心跳说「剩下是解码/质检」，未闭合才说换页或停滞。")
