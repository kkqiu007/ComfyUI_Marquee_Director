# -*- coding: utf-8 -*-
"""断线续传抓 openai/whisper-small 的权重（dialogue_qc 唯一还缺的那一个文件）。

为什么不用 snapshot_download：2026-12-04 23:35 那一轮，它在 model.safetensors
下到 67,006,243 字节后**彻底挂住** —— 45 秒零增长，进程还活着但 socket 没有读
超时，永远不会自己重试。huggingface_hub 的流式下载不带 timeout，所以"重试循环"
包不住卡死，只能自己拿 requests 发带超时的 Range 请求。

纪律：
* 每 30 s 无字节就算超时，重来；Range 续传，服务端不认 Range（回 200）就整段重写；
* 旧的 snapshot_download .incomplete 是同文件的前缀，直接拿来做种子，别浪费 67 MB；
* 只有 size 对得上才改名落地，半截文件绝不冒充成品（dialogue_qc 会以为模型就位）。

跑法（后台）::

    "D:/ComfyUI_windows_portable/python_embeded/python.exe" tools/get_whisper.py
"""
import os
import sys
import time

import requests

BASE = "https://hf-mirror.com"
REPO = "openai/whisper-small"
NAME = "model.safetensors"
TARGET_DIR = r"D:/ComfyUI_windows_portable/ComfyUI/models/whisper/whisper-small"
TARGET = os.path.join(TARGET_DIR, NAME)
PART = TARGET + ".part"
SEEDS = [
    os.path.join(TARGET_DIR, ".cache", "huggingface", "download"),
]
EXPECTED_MIN = 900_000_000          # 实测该仓库 model.safetensors ≈ 966 MB
READ_TIMEOUT = 30
MAX_ATTEMPTS = 400


def _log(*a):
    print("[%s]" % time.strftime("%H:%M:%S"), *a, flush=True)


def _seed_from_incomplete():
    """把上一次 snapshot_download 留下的 .incomplete 搬来当断点（同文件前缀）。"""
    if os.path.exists(PART) and os.path.getsize(PART) > 0:
        return os.path.getsize(PART)
    best = None
    for d in SEEDS:
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.endswith(".incomplete"):
                p = os.path.join(d, fn)
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                if sz and (best is None or sz > best[0]):
                    best = (sz, p)
    if not best:
        return 0
    _log("seed from %s (%d bytes)" % (os.path.basename(best[1]), best[0]))
    try:
        os.replace(best[1], PART)
    except OSError as exc:
        _log("seed move failed: %s" % exc)
        return 0
    return os.path.getsize(PART)


def _attempt(url, have):
    headers = {"Range": "bytes=%d-" % have} if have else {}
    with requests.get(url, headers=headers, stream=True,
                      timeout=(10, READ_TIMEOUT)) as r:
        if r.status_code == 416:
            return "already-complete"
        if r.status_code not in (200, 206):
            raise RuntimeError("HTTP %d" % r.status_code)
        if r.status_code == 200 and have:
            _log("server ignored Range, restarting from 0")
            have = 0
        cl = int(r.headers.get("Content-Length") or 0)
        total = cl + have if r.status_code == 206 else cl
        mode = "ab" if (have and r.status_code == 206) else "wb"
        started = time.time()
        last_report = started
        with open(PART, mode) as f:
            if mode == "wb":
                f.truncate(0)
            for chunk in r.iter_content(1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                have += len(chunk)
                now = time.time()
                if now - last_report >= 20:
                    rate = have / max(1.0, now - started) if started else 0
                    _log("%d / %s bytes (%.1f%%)" % (
                        have, total or "?",
                        100.0 * have / total if total else 0.0))
                    last_report = now
        return ("complete", have, total)


def main():
    os.makedirs(TARGET_DIR, exist_ok=True)
    url = "%s/%s/resolve/main/%s" % (BASE, REPO, NAME)
    have = _seed_from_incomplete()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        have = _seed_from_incomplete()
        _log("attempt %d resume at %d" % (attempt, have))
        try:
            res = _attempt(url, have)
        except Exception as exc:
            _log("attempt %d failed: %s: %s" % (attempt, type(exc).__name__,
                                                str(exc)[:160]))
            time.sleep(2)
            continue
        if isinstance(res, tuple) and res[0] == "complete":
            _, got, total = res
            _log("stream done got=%d total=%d" % (got, total))
            break
        _log("server says range exhausted (%s)" % res)
        break
    else:
        _log("GIVEUP after %d attempts" % MAX_ATTEMPTS)
        return 1

    size = os.path.getsize(PART) if os.path.exists(PART) else 0
    if size < EXPECTED_MIN:
        _log("REFUSE: only %d bytes, too small to be the real weights" % size)
        return 1
    if os.path.exists(TARGET):
        _log("target already exists (%d), keeping the fresh copy as .part" %
             os.path.getsize(TARGET))
        return 1
    os.replace(PART, TARGET)
    _log("DONE %s (%d bytes)" % (TARGET, os.path.getsize(TARGET)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
