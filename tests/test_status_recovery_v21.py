# -*- coding: utf-8 -*-
"""v21 运行状态恢复与并发相位回归。"""
import asyncio
import json
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from marquee_director import routes
from marquee_director.director import H3DirectorNode

FAIL = []


def check(condition, message):
    if not condition:
        FAIL.append(message)


def test_phase_isolation():
    routes._hb_started = True
    events = []
    original_emit = routes.emit_progress
    routes.emit_progress = lambda node_id, **payload: events.append((node_id, payload))
    try:
        routes._phases.clear()
        routes.set_phase("700", "采样", index=2, total=5)
        routes.set_phase("701", "解码", index=1, total=3)
        check(set(routes._phases) == {"700", "701"}, "两个 Director 的相位应同时存在")
        check(routes._phases["700"]["extra"]["index"] == 2, "700 的相位元数据不应被 701 覆盖")
        routes.set_phase("700", None)
        check("700" not in routes._phases, "清除 700 后不应留下幽灵相位")
        check(routes._phases["701"]["phase"] == "解码", "清除 700 不应影响 701")
    finally:
        routes.emit_progress = original_emit
        routes._phases.clear()


class FakeQueue:
    def __init__(self):
        self.running = []
        self.pending = []
        self.history = {}

    def get_current_queue_volatile(self):
        return self.running, self.pending

    def get_history(self, max_items=None):
        return dict(list(self.history.items())[:max_items])


class FakeRouter:
    def __init__(self):
        self.handlers = {}

    def get(self, path):
        return self._decorate(path)

    def post(self, path):
        return self._decorate(path)

    def _decorate(self, path):
        def decorate(fn):
            self.handlers[path] = fn
            return fn
        return decorate


class FakeRequest:
    def __init__(self, query):
        self.query = query


def prompt(node_id="700", session="s21"):
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": "ref.png"}},
        node_id: {"class_type": "H3Director", "inputs": {
            "session_name": session, "resume": True,
            "run_segments": "", "repair_segment": 0,
        }},
    }


def call_handler(handler, query):
    response = asyncio.run(handler(FakeRequest(query)))
    return json.loads(response.text)


def test_status_route():
    queue = FakeQueue()
    queue.pending = [(1, "prompt-21", prompt())]
    router = FakeRouter()
    server = types.SimpleNamespace(routes=router, prompt_queue=queue)
    fake_server = types.ModuleType("server")
    fake_server.PromptServer = types.SimpleNamespace(instance=server)
    original_server = sys.modules.get("server")
    original_registered = routes._registered
    sys.modules["server"] = fake_server
    routes._registered = False
    try:
        check(routes.register() is True, "状态路由应注册成功")
        handler = router.handlers["/h3/status"]
        active = call_handler(handler, {"node_id": "700", "name": "s21"})
        check(active.get("active") is True and active.get("state") == "queued",
              "排队中的 Director 应恢复为 active")
        check(active.get("prompt_id") == "prompt-21", "状态响应应保留 prompt_id")
        other = call_handler(handler, {"node_id": "999", "name": "s21"})
        check(other.get("active") is False and other.get("state") == "idle",
              "节点过滤不应匹配其它 Director")

        # ★ F12（2026-12-05）：同一块面板也挂在 H3PromptPackParser 上，前端把自己
        #   所在节点的 id 传过来 —— 挂在 PACK 节点时那个 id **不是** Director 的 id。
        #   旧写法要求 class_type 与 id 同时相等，于是图上明明在渲染，刷新后面板显示
        #   "没有任务"（进度条、单段修复对号全丢）。
        pack_prompt = dict(prompt())
        pack_prompt["800"] = {"class_type": "H3PromptPackParser",
                              "inputs": {"session_name": "s21"}}
        queue.pending = [(2, "prompt-pack", pack_prompt)]
        mounted = call_handler(handler, {"node_id": "800", "name": "s21"})
        check(mounted.get("active") is True,
              "面板挂在 PACK 解析器上时也要按会话名认领到任务")
        check(mounted.get("node_id") == "700",
              "认领到的必须是 Director 的 id，实际 %r" % mounted.get("node_id"))
        # 没给会话名、图上只有一个 Director：可以认领（否则挂 PACK 的面板全瞎）
        solo = call_handler(handler, {"node_id": "800"})
        check(solo.get("active") is True,
              "图上只有一个 Director 时按它认领，实际 %r" % solo.get("state"))
        # 两个 Director、没会话名：谁都不许认领 —— 报错别人的进度比显示未知更糟
        two = dict(pack_prompt)
        two["701"] = {"class_type": "H3Director", "inputs": {"session_name": "other"}}
        queue.pending = [(3, "prompt-two", two)]
        ambiguous = call_handler(handler, {"node_id": "800"})
        check(ambiguous.get("active") is False,
              "多个 Director 且没有会话名时必须不认领")
        claimed = call_handler(handler, {"node_id": "800", "name": "s21"})
        check(claimed.get("active") is True and claimed.get("node_id") == "700",
              "带会话名就该从多个 Director 里挑对那一个")

        queue.pending = [(1, "prompt-21", prompt())]
        queue.pending = []
        queue.history["done-21"] = {
            "prompt": [None, None, prompt()],
            "status": {"completed": True, "status_str": "success"},
        }
        done = call_handler(handler, {"node_id": "700", "name": "s21"})
        check(done.get("active") is False and done.get("state") == "success",
              "最近成功任务应返回非活动状态")

        # ★ 用户点「取消」这一档必须与"节点崩了"分开。
        #   ComfyUI 主循环把 status_str 写成 `'success' if e.success else 'error'`
        #   （main.py:389-393），中断时 e.success 是 False —— 于是**主动停止和真实
        #   崩溃在 status_str 上是同一个值**。区别只在 messages 里的事件名：
        #   execution_interrupted（execution.py:719）对 execution_error（:732）。
        #   以前 /h3/status 只看 status_str，面板就把"我停的"报成「渲染失败」，
        #   用户接着就不敢点断点续渲了（以为链子坏了）。
        queue.history = {
            "stop-21": {
                "prompt": [None, None, prompt()],
                "status": {"completed": False, "status_str": "error",
                           "messages": [("execution_interrupted",
                                         {"prompt_id": "stop-21"})]},
            },
        }
        stopped = call_handler(handler, {"node_id": "700", "name": "s21"})
        check(stopped.get("state") == "interrupted",
              "被用户中断的历史任务应返回 interrupted，实际 %r" % stopped.get("state"))

        # 数据库里绕一圈回来（重启 ComfyUI 后读历史）元组会变成列表：两种形状都得认。
        queue.history["stop-21"]["status"]["messages"] = [
            ["execution_interrupted", {"prompt_id": "stop-21"}]]
        stopped2 = call_handler(handler, {"node_id": "700", "name": "s21"})
        check(stopped2.get("state") == "interrupted",
              "messages 是列表形状时也应认出 interrupted，实际 %r"
              % stopped2.get("state"))

        # 真崩溃不能被误分类成"用户停的"—— 那是把故障藏起来。
        queue.history["stop-21"]["status"]["messages"] = [
            ("execution_error", {"prompt_id": "stop-21"})]
        crashed = call_handler(handler, {"node_id": "700", "name": "s21"})
        check(crashed.get("state") == "error",
              "execution_error 必须仍然是 error，实际 %r" % crashed.get("state"))

        # PromptQueue.get_history 按时间从旧到新返回尾部记录；最新成功记录必须
        # 盖过更早被取消的记录（不能把已完成的任务仍显示为 interrupted）。
        queue.history = {
            "old-stop": {
                "prompt": [None, None, prompt()],
                "status": {"completed": False, "status_str": "error",
                           "messages": [("execution_interrupted",
                                         {"prompt_id": "old-stop"})]},
            },
            "new-done": {
                "prompt": [None, None, prompt()],
                "status": {"completed": True, "status_str": "success"},
            },
        }
        latest = call_handler(handler, {"node_id": "700", "name": "s21"})
        check(latest.get("active") is False
              and latest.get("state") == "success"
              and latest.get("prompt_id") == "new-done",
              "最新成功记录应覆盖较早的中断记录，实际 %r" % latest)
    finally:
        routes._registered = original_registered
        if original_server is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = original_server


def test_phase_orphan_window():
    """★ 整段渲染不能被心跳判死（2026-12-05 实测教训）。

    ``set_phase`` 是**每段一次**（段首打相位、段末 finally 清），所以心跳量的是整段
    墙钟。本轮 seg_04：00:22:10 打相位 → 采样 20 步跑到 00:51:55（29 分钟）→ 之后是
    AV 解码；01:22:14 刚好 3600s，旧上限照章把**正在渲**的段清成 idle，那一刻 GPU
    一直 100%。前端显示"未在跑"、elapsed 冻住 —— 这是把活着的报成死的。
    上限抬到 4 小时后，这里钉三件事：正常长段活着、真孤儿仍然会被清、旋钮能抬。
    """
    routes._hb_started = True
    events = []
    original_emit = routes.emit_progress
    original_vram = routes.vram.free_vram_bytes
    routes.emit_progress = lambda node_id, **payload: events.append((node_id, payload))
    # 心跳现在顺带读一眼显存；测试进程里那次调用会建 CUDA 上下文（自己就占几百 MB，
    # 等于从用户正在渲的卡上偷内存），而这条用例断言的是相位判死，用不上这个读数。
    routes.vram.free_vram_bytes = lambda device=None: None
    limit = routes._PHASE_MAX_LIVE_S
    try:
        check(limit >= 4.0 * 3600.0,
              "相位判死上限必须容得下一整段（实测整段 63 分钟）：现在 %ss" % limit)
        routes._phases.clear()
        now = time.time()
        routes._phases["700"] = {"node_id": "700", "phase": "采样",
                                 "t0": now - 3900.0, "extra": {"index": 4}}
        routes._phases["701"] = {"node_id": "701", "phase": "解码",
                                 "t0": now - (limit + 600.0), "extra": None}
        snaps = routes._heartbeat_sweep(now)
        check({s["node_id"] for s in snaps} == {"700"},
              "跑了 65 分钟的相位还在渲，不该被清：%r" % (snaps,))
        check("700" in routes._phases and "701" not in routes._phases,
              "超过上限的孤儿要清掉，没超过的要留着")
        dead = [(nid, p) for nid, p in events if p.get("dead")]
        live = [(nid, p) for nid, p in events if not p.get("dead")]
        check(len(dead) == 1 and dead[0][0] == "701"
              and dead[0][1]["phase"] == "idle", "只有孤儿该收到一次 idle：%r" % dead)
        check(len(live) == 1 and live[0][0] == "700"
              and abs(live[0][1]["elapsed"] - 3900.0) < 0.6,
              "活着的那条要照实报 elapsed：%r" % live)
        # 环境变量能抬（大画布/慢显卡的人不必改代码）；非法值退回默认、并且不炸
        from marquee_director.core import env as env_mod
        old = os.environ.get("MARQUEE_PHASE_MAX_LIVE_S")
        try:
            os.environ["MARQUEE_PHASE_MAX_LIVE_S"] = "7200"
            check(env_mod.env_float("MARQUEE_PHASE_MAX_LIVE_S", 14400.0, lo=60.0)
                  == 7200.0, "MARQUEE_PHASE_MAX_LIVE_S 应能覆盖上限")
            os.environ["MARQUEE_PHASE_MAX_LIVE_S"] = "abc"
            check(env_mod.env_float("MARQUEE_PHASE_MAX_LIVE_S", 14400.0, lo=60.0)
                  == 14400.0, "写错值要退回默认而不是抛（import 期炸掉会让整包失联）")
            os.environ["MARQUEE_PHASE_MAX_LIVE_S"] = "-5"
            check(env_mod.env_float("MARQUEE_PHASE_MAX_LIVE_S", 14400.0, lo=60.0)
                  == 60.0, "负数要钳在下限，否则每 4 秒就把相位清一次")
        finally:
            if old is None:
                os.environ.pop("MARQUEE_PHASE_MAX_LIVE_S", None)
            else:
                os.environ["MARQUEE_PHASE_MAX_LIVE_S"] = old
    finally:
        routes.emit_progress = original_emit
        routes.vram.free_vram_bytes = original_vram
        routes._phases.clear()


def test_slow_phase_note():
    """★ 慢相位必须在**文本日志**里说话（2026-12-05 第 7 轮现场）。

    第 3 段 19:50:33 开采、21:12:43 才出现下一行 —— 81 分钟里日志一个字没有，而它
    其实一直在推进（显存被别的程序挤到 303 MB，权重换页把一段拖成 11 倍慢）。面板
    那边 elapsed 每 4 秒在长，看日志的人却什么都看不见，"慢"和"死"就此分不开 ——
    代价是人会去中断一个快出片的段。钉九条：没到点不吭声、到点报一次、重复间隔内
    静默、同一个 step 要点名"没变"、推进了要说"在动只是慢"、读数拿不到不许报成 0、
    首次报时给整段平均的每步耗时与剩余、报过时用差值而不是平均、算不出来就不许编。
    """
    step = {"v": (3.0, 10.0)}
    base = 1000.0
    routes._slow_state.clear()
    routes._slow_warned.clear()
    read = lambda node_id: step["v"]
    vram_free = lambda: 303 * 2 ** 20
    check(routes._slow_phase_note("9", "采样", 100.0, base,
                                  step_reader=read, vram_reader=vram_free) is None,
          "没到 MARQUEE_SLOW_PHASE_S 不该占日志")
    first = routes._slow_phase_note("9", "采样", routes._SLOW_PHASE_S + 1.0,
                                    base + 1.0, step_reader=read,
                                    vram_reader=vram_free)
    check(first and "step 3/10" in first and "303 MB" in first, first)
    check("首次报时" in first, "第一次没有前值，不该断言 step 变没变：%r" % first)
    check("每步约 600 秒" in first and "还剩约 70.0 分钟" in first,
          "首次报时要按整段平均给出每步耗时与剩余 —— 那 82 分钟里没人答得出"
          "「还要等多久」：%r" % first)
    check(routes._slow_phase_note("9", "采样", 2000.0, base + 20.0,
                                  step_reader=read, vram_reader=vram_free) is None,
          "重复间隔内要静默 —— 心跳每 4 秒跑一次，不然日志会被刷满")
    same = routes._slow_phase_note("9", "采样", 2621.0, base + 621.0,
                                   step_reader=read, vram_reader=vram_free)
    check(same and "没变" in same,
          "step 没推进必须点名：这是「卡在同一个 step 里换页」唯一的硬证据：%r" % same)
    check("每步" not in same,
          "step 一步没动就算不出速度，不许现编一个「每步 N 秒」：%r" % same)
    step["v"] = (5.0, 10.0)
    moved = routes._slow_phase_note("9", "采样", 3301.0, base + 1301.0,
                                    step_reader=read, vram_reader=vram_free)
    check(moved and "在推进，只是慢" in moved and "step 5/10" in moved, moved)
    check("每步约 340 秒" in moved and "还剩约 28.3 分钟" in moved,
          "报过时之后要用**两次报时之间**的差值算速度（换页时差值远大于整段平均）：%r"
          % moved)
    blind = routes._slow_phase_note("10", "采样", 2000.0, base,
                                    step_reader=lambda i: None,
                                    vram_reader=lambda: None)
    check(blind and "读数拿不到" in blind and "step 0" not in blind,
          "step 读不到要说「没测到」，不许报成停在第 0 步：%r" % blind)
    check(blind and "没测到" in blind.split("可用显存")[1],
          "显存同样不许当 0：%r" % blind)
    check("每步" not in blind, "step 读不到就不该有速度读数：%r" % blind)
    routes._slow_phase_note("9", "采样", 10.0, base + 2000.0,
                            step_reader=read, vram_reader=vram_free)
    check("9" not in routes._slow_state, "回到正常节奏后要把去重状态清掉")
    # 接线：心跳真的会说话，而不只是有个能说话的函数。
    original_emit, original_warn = routes.emit_progress, routes.warn
    original_vram = routes.vram.free_vram_bytes
    notes = []
    routes.emit_progress = lambda *a, **k: None
    routes.warn = lambda msg, *a, **k: notes.append(msg % a if a else msg)
    # 别在这条用例里真去问显存：那会在测试进程里建一个 CUDA 上下文，而它自己就要占
    # 几百 MB —— 用户那边正在渲，等于测试从他的卡上偷内存（读数本身也用不上）。
    routes.vram.free_vram_bytes = lambda device=None: None
    try:
        routes._slow_state.clear()
        routes._phases["702"] = {"node_id": "702", "phase": "采样",
                                 "t0": base - 2100.0, "extra": None}
        routes._heartbeat_sweep(base)
        check(any("已经跑了 35.0 分钟" in n for n in notes),
              "慢相位要从 _heartbeat_sweep 里出来：%r" % (notes,))
        check(any("没测到" in n for n in notes),
              "显存读不到要写「没测到」，不能省掉这一句：%r" % (notes,))
    finally:
        routes.emit_progress, routes.warn = original_emit, original_warn
        routes.vram.free_vram_bytes = original_vram
        routes._phases.clear()
        routes._slow_state.clear()
    print("PASS 慢相位：到点说话、变没变分开说、读不到不当 0、心跳里真接上了")


test_phase_isolation()
test_phase_orphan_window()
test_slow_phase_note()
test_status_route()
check(H3DirectorNode.validate_inputs(settings=None) is True,
      "验证阶段不应把尚未解析的 settings 连线误判为缺失")
check(H3DirectorNode.validate_inputs(settings={}) is True,
      "提供 settings 后应通过校验")
check(H3DirectorNode.validate_inputs(source="分镜JSON") is True,
      "逐输入校验其他字段时不应误报 settings 缺失")
if FAIL:
    for message in FAIL:
        print("FAIL:", message)
    raise SystemExit(1)
print("ALL PASS (phase isolation + status recovery)")
