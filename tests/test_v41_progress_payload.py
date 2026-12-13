# -*- coding: utf-8 -*-
"""第 22 轮回归：相位心跳要带上「第几步 / 每步多久 / 还剩多久」。

背景（2026-12-06 现场）
-----------------------
8 GB 卡上一段 H3 采样跑了 13 分钟。``core_step_progress`` 早就能从核心的
``comfy_execution.progress`` 登记表里读到 ``(value, max)``，但它只被
``_slow_phase_note`` 用去写**文本日志**；面板拿到的心跳里一个 step 字段都没有。
于是状态栏在整个采样期只有「本阶段 789s」这个一直在涨的数 ——
"在慢慢推进"和"卡死了"在面板上长得一模一样，用户没法回答"还要等多久"。

这个文件守五条：
  ① 第一次读数只报步数，**不报 ETA**（没有增量就没有速率，没测到的不编）；
  ② 第二次读数步数前进 → 报 ``rate_s`` 与 ``eta_s``，且速率是**两次之间**的增量
     算出来的（不是 ``elapsed / step``，那会把 ETA 说快一倍）；
  ③ 换段（step 回退）→ 本轮不给速率，下一轮重新起算；
  ④ 拿不到 step / max=0 → 返回 ``{}``，**不补 0**（0/0 会被前端画成 0% 进度条）；
  ⑤ ``_heartbeat_sweep`` 真的把 step 字段广播出去，孤儿相位清理时把速率表一起清掉。

跑法：``python tests/test_v41_progress_payload.py``
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from marquee_director import routes  # noqa: E402

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  [FAIL]", msg)
    return cond


def _reset():
    routes._step_rate.clear()
    routes._slow_state.clear()
    routes._phases.clear()
    routes._hb_started = True


def test_first_read_has_no_eta():
    print("① 首次读数：报步数，不报 ETA")
    _reset()
    p = routes._step_progress_payload("700", (3.0, 10.0), 1000.0)
    check(p.get("step") == 3.0, "step 应原样下发，实得 %r" % (p.get("step"),))
    check(p.get("step_max") == 10.0, "step_max 应原样下发，实得 %r" % (p.get("step_max"),))
    check("eta_s" not in p, "首次读数没有增量可算，不许给 ETA（实得 %r）" % (p.get("eta_s"),))
    check("rate_s" not in p, "首次读数没有增量可算，不许给速率")


def test_second_read_reports_rate_and_eta():
    print("② 第二次读数：速率来自两次之间的增量")
    _reset()
    routes._step_progress_payload("700", (2.0, 10.0), 1000.0)
    p = routes._step_progress_payload("700", (5.0, 10.0), 1030.0)
    # 3 步用了 30s → 10s/步；还剩 5 步 → 50s
    check(p.get("rate_s") == 10.0, "每步应为 10.0s，实得 %r" % (p.get("rate_s"),))
    check(p.get("eta_s") == 50.0, "剩余应为 50.0s，实得 %r" % (p.get("eta_s"),))
    # ★ 若误用 elapsed/step 会得到 1030/5 = 206s/步 —— 这条断言就是防它的
    check(p.get("rate_s") != 206.0, "速率不能用 elapsed/step 算（那会把 ETA 说快）")


def test_ema_smooths_a_slow_sample():
    print("③ 一次变慢不会把 ETA 直接甩出去（0.6/0.4 平滑）")
    _reset()
    routes._step_progress_payload("700", (1.0, 10.0), 1000.0)
    routes._step_progress_payload("700", (2.0, 10.0), 1010.0)      # 10s/步
    p = routes._step_progress_payload("700", (3.0, 10.0), 1050.0)  # 这一次 40s
    rate = p.get("rate_s")
    check(rate is not None and 10.0 < rate < 40.0,
          "平滑后应落在 10--40 之间，实得 %r" % (rate,))


def test_segment_restart_drops_rate():
    print("④ 换段（step 回退）→ 本轮不给速率")
    _reset()
    routes._step_progress_payload("700", (9.0, 10.0), 1000.0)
    routes._step_progress_payload("700", (10.0, 10.0), 1010.0)
    p = routes._step_progress_payload("700", (0.0, 10.0), 1020.0)
    check("rate_s" not in p, "步数回退时不该拿负数增量算速率")
    check("eta_s" not in p, "步数回退时不该给 ETA")


def test_missing_step_is_empty_not_zero():
    print("⑤ 拿不到 step 一律空字典，不补 0")
    _reset()
    check(routes._step_progress_payload("700", None, 1.0) == {},
          "step=None 应返回 {}")
    check(routes._step_progress_payload("700", (0.0, 0.0), 1.0) == {},
          "max=0 应返回 {}（0/0 会被画成 0% 进度条）")
    check(routes._step_progress_payload("700", ("?", "?"), 1.0) == {},
          "非数字读数应返回 {}")
    # ★ 重启后第一次实测踩到的形状：采样没开始时核心登记表是 (0, 1)
    check(routes._step_progress_payload("700", (0.0, 1.0), 1.0) == {},
          "(0,1) 是 ProgressBar 初值，不是采样进度 —— 照它下发会把小马钉在段首")
    check(routes._step_progress_payload("700", (1.0, 1.0), 1.0) == {},
          "(1,1) 同理：max<=1 一律不算步进")


def test_sweep_broadcasts_step_fields():
    print("⑥ _heartbeat_sweep 把 step 字段真的广播出去")
    _reset()
    events = []
    original_emit = routes.emit_progress
    original_step = routes.core_step_progress
    routes.emit_progress = lambda node_id, **payload: events.append((node_id, payload))
    reading = {"v": (2.0, 10.0)}
    routes.core_step_progress = lambda nid: reading["v"]
    try:
        routes.set_phase("700", "条件编码 → 采样", index=3, total=5)
        events.clear()
        routes._heartbeat_sweep(now=1000.0)
        phase = [p for _, p in events if p.get("event") == "phase"]
        check(len(phase) == 1, "应广播一条 phase，实得 %d" % len(phase))
        if phase:
            check(phase[0].get("step") == 2.0, "广播里应有 step，实得 %r" % (phase[0],))
            check(phase[0].get("step_max") == 10.0, "广播里应有 step_max")
            check(phase[0].get("index") == 3, "set_phase 的 extra 不许被 step 字段挤掉")
        # 走两步再扫一次：这次要带 ETA
        reading["v"] = (5.0, 10.0)
        events.clear()
        routes._heartbeat_sweep(now=1030.0)
        phase = [p for _, p in events if p.get("event") == "phase"]
        if phase:
            check(phase[0].get("rate_s") == 10.0,
                  "第二次扫描应报每步 10s，实得 %r" % (phase[0].get("rate_s"),))
            check(phase[0].get("eta_s") == 50.0,
                  "第二次扫描应报剩余 50s，实得 %r" % (phase[0].get("eta_s"),))
    finally:
        routes.emit_progress = original_emit
        routes.core_step_progress = original_step
        routes._phases.clear()


def test_orphan_phase_clears_rate():
    print("⑦ 孤儿相位清理时速率表一起清（不然下一次运行会顶着上一段的速率）")
    _reset()
    original_emit = routes.emit_progress
    original_step = routes.core_step_progress
    routes.emit_progress = lambda node_id, **payload: None
    routes.core_step_progress = lambda nid: (1.0, 10.0)
    try:
        routes.set_phase("700", "采样")
        routes._heartbeat_sweep(now=2000.0)
        check("700" in routes._step_rate, "正常相位应留下速率记录")
        routes._phases["700"]["t0"] = 2000.0 - routes._PHASE_MAX_LIVE_S - 5
        routes._heartbeat_sweep(now=2000.0)
        check("700" not in routes._step_rate, "孤儿相位清理后速率表不该还留着 700")
        check("700" not in routes._phases, "孤儿相位应被移除")
    finally:
        routes.emit_progress = original_emit
        routes.core_step_progress = original_step
        routes._phases.clear()


def test_slow_phase_note_uses_measured_rate():
    """⑧ 慢相位日志的「每步约 N 秒」必须用测出来的速率，不能用 elapsed/step。

    现场实测：采样 10 步只用 5 分钟、之后 AV 解码 23 分钟，30 分钟时那行日志写
    「每步约 180 秒」（真值 31 秒）—— 差 6 倍。同一份错误估计若进了面板，ETA 就废了。
    """
    print("⑧ 慢相位日志用 rate_s，不用 elapsed/step")
    _reset()
    line = routes._slow_phase_note(
        "700", "采样", 1800.0, 10000.0,
        step_reader=lambda _nid: (10.0, 10.0), vram_reader=lambda: 300 * 2 ** 20,
        rate_s=31.0)
    check(line is not None, "跑了 30 分钟应该出一行日志")
    if line:
        check("每步约 31 秒" in line,
              "应报测出来的 31 秒/步，实得：%s" % line[:160])
        check("每步约 180 秒" not in line,
              "不许用 elapsed/step 算（1800/10 = 180 秒，真值 31 秒）")


for fn in (test_first_read_has_no_eta, test_second_read_reports_rate_and_eta,
           test_ema_smooths_a_slow_sample, test_segment_restart_drops_rate,
           test_missing_step_is_empty_not_zero, test_sweep_broadcasts_step_fields,
           test_orphan_phase_clears_rate, test_slow_phase_note_uses_measured_rate):
    fn()

if FAIL:
    print("\n发现 %d 处问题：" % len(FAIL))
    for f in FAIL:
        print("  - " + f)
    sys.exit(1)
print("\n全部通过：相位心跳带 step / 每步耗时 / ETA，且取不到时不编。")
