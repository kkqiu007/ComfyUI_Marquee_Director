# -*- coding: utf-8 -*-
"""实时监控正在跑的 ComfyUI / H3 导演任务（不开浏览器也能看）。

用法：
    python tools/monitor_live.py                # 监听 60s，端口 8189
    python tools/monitor_live.py 300            # 监听 300s
    python tools/monitor_live.py 300 8188       # 指定端口
    python tools/monitor_live.py 0              # 一直监听，Ctrl-C 停

它连 ComfyUI 的 ``/ws``，把这几类事件打成一行行可读日志：

    executing / executed            核心节点进出（哪一段在跑、跑完了没）
    progress                        核心 ProgressBar（采样步）
    h3.director.progress            plan / segment_start / segment_done /
                                    phase（含 step / 每步耗时 / ETA）/ finish
    execution_error / interrupted   失败与中断

为什么单独写一个：面板里的进度只有开着浏览器才看得见。排查"跑了 40 分钟
到底卡在哪一步"时，命令行比 F12 快得多 —— 而且面板挂掉时它还能用。

★ 事件字段是**按后端实际下发**的，不是猜的（2026-12-06 实测抓包）：
  ``{"event": "phase", "phase": "条件编码 → 采样 → AV 解码 → 质检",
     "elapsed": 637.0, "index": 3, "total": 5, "node_id": "700",
     "step": 3, "step_max": 10, "rate_s": 12.4, "eta_s": 87.1}``
  第一版这个脚本读 ``data.text`` / ``data.message``，于是每一行都是空的 ——
  明明有事件、看起来像没事件。字段名错就是"监控失效"，所以注释写在这里。
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid

import aiohttp

PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8189
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
BASE = "http://127.0.0.1:%d" % PORT


def _fmt(sec) -> str:
    try:
        sec = max(0.0, float(sec))
    except (TypeError, ValueError):
        return "?"
    if sec >= 3600:
        return "%dh%02dm" % (sec // 3600, (sec % 3600) // 60)
    if sec >= 60:
        return "%dm%02ds" % (sec // 60, sec % 60)
    return "%.0fs" % sec


def _say(elapsed, text):
    print("[%7.1fs] %s" % (elapsed, text), flush=True)


async def _vram(session):
    """一行显存读数；拿不到就说拿不到，不编。"""
    try:
        async with session.get(BASE + "/system_stats", timeout=4) as r:
            d = await r.json()
        dev = (d.get("devices") or [{}])[0]
        sysd = d.get("system") or {}
        return "VRAM 空闲 %.2f/%.2f GB · RAM 空闲 %.1f/%.1f GB" % (
            dev.get("vram_free", 0) / 1e9, dev.get("vram_total", 1) / 1e9,
            sysd.get("ram_free", 0) / 1e9, sysd.get("ram_total", 1) / 1e9)
    except Exception as exc:
        return "显存读数拿不到（%s）" % type(exc).__name__


async def main() -> None:
    cid = "mon-%s" % uuid.uuid4().hex[:8]
    t0 = time.time()
    node_t0 = {}
    counts = {"segment_done": 0, "error": 0, "phase": 0}
    last_beat = 0.0
    async with aiohttp.ClientSession() as s:
        _say(0.0, "已连接 %s（监听 %s）" % (BASE, "直到 Ctrl-C" if SECONDS <= 0
                                           else _fmt(SECONDS)))
        _say(0.0, await _vram(s))
        async with s.ws_connect("%s/ws?clientId=%s" % (BASE, cid), heartbeat=15) as ws:
            while SECONDS <= 0 or time.time() - t0 < SECONDS:
                try:
                    msg = await ws.receive(timeout=2.0)
                except asyncio.TimeoutError:
                    # 没有事件也要定期报一次水位：H3 一段能跑十几分钟，
                    # 期间只有 4s 一次的心跳，显存才是"是不是快炸了"的唯一信号。
                    if time.time() - last_beat >= 30:
                        last_beat = time.time()
                        _say(time.time() - t0, "… " + await _vram(s))
                    continue
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    _say(time.time() - t0, "!! websocket 断开（服务重启了？）")
                    break
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                try:
                    pkt = json.loads(msg.data)
                except Exception:
                    continue
                kind = pkt.get("type")
                d = pkt.get("data") or {}
                el = time.time() - t0

                if kind == "executing":
                    nid = d.get("node")
                    if nid is None:
                        _say(el, "执行结束")
                    else:
                        node_t0[str(nid)] = time.time()
                        _say(el, "▶ 节点 %s 开始" % nid)
                elif kind == "executed":
                    nid = str(d.get("node"))
                    spent = time.time() - node_t0[nid] if nid in node_t0 else None
                    _say(el, "✔ 节点 %s 完成%s" % (
                        nid, ("（%s）" % _fmt(spent)) if spent else ""))
                elif kind == "progress":
                    v, m = d.get("value") or 0, d.get("max") or 0
                    _say(el, "  核心进度 %s/%s" % (v, m))
                elif kind == "execution_error":
                    counts["error"] += 1
                    _say(el, "✘ 错误 %s：%s" % (d.get("node_type"),
                                               str(d.get("exception_message"))[:160]))
                elif kind == "execution_interrupted":
                    _say(el, "⏹ 已中断")
                elif kind == "h3.director.progress":
                    ev = d.get("event")
                    if ev == "plan":
                        _say(el, "◆ 规划：%s 段（磁盘已有 %s 段）"
                             % (d.get("total"), d.get("done_count")))
                    elif ev == "segment_start":
                        _say(el, "◆ 第 %s/%s 段开始 · %s · %s 帧 · 参考图 %s 张%s" % (
                            d.get("index"), d.get("total"), d.get("shot_id"),
                            d.get("frames"), d.get("refs"),
                            (" · " + d["resume_note"]) if d.get("resume_note") else ""))
                    elif ev == "segment_done":
                        counts["segment_done"] += 1
                        _say(el, "◆ 第 %s/%s 段完成（%s s）"
                             % (d.get("index"), d.get("total"), d.get("elapsed")))
                    elif ev == "phase":
                        counts["phase"] += 1
                        if d.get("dead") or d.get("phase") == "idle":
                            _say(el, "◆ 相位心跳判死（elapsed %s）"
                                 % _fmt(d.get("elapsed")))
                            continue
                        bits = [str(d.get("phase") or "")]
                        if d.get("index") is not None:
                            bits.append("第 %s/%s 段" % (d.get("index"), d.get("total")))
                        bits.append("本阶段 " + _fmt(d.get("elapsed")))
                        if d.get("step") is not None and d.get("step_max"):
                            bits.append("采样 %s/%s" % (
                                int(float(d["step"])), int(float(d["step_max"]))))
                        if d.get("rate_s"):
                            bits.append("每步 " + _fmt(d["rate_s"]))
                        if d.get("eta_s") is not None:
                            bits.append("剩余约 " + _fmt(d["eta_s"]))
                        _say(el, "◆ " + " · ".join(bits))
                    elif ev == "finish":
                        _say(el, "◆ 全部完成 · 复用 %s 段 / 重渲 %s 段"
                             % (d.get("reused_count"), d.get("rendered_count")))
        _say(time.time() - t0, "小结：段完成 %d 个 · 相位心跳 %d 条 · 错误 %d 个"
             % (counts["segment_done"], counts["phase"], counts["error"]))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n已停止。", flush=True)
