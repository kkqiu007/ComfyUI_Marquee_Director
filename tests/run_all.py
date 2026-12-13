# -*- coding: utf-8 -*-
"""离线回归入口：把 ``tests/test_*.py`` 与 ``tools/test_*.py`` 一次跑完。

为什么不是 pytest：本包的测试要**在真实的 ComfyUI 环境里**验证真行为（``torch``、
``comfy.model_management``、``folder_paths``、``nodes``、``server``），用桩件反而测不到
东西；每个文件自带 ``sys.path`` 引导，所以它们本来就是**独立脚本**。这个 runner 只做
三件事：按文件名排序、逐个用**同一解释器**起子进程、汇总成退出码。

子进程是必须的，不是风格选择：这些脚本会在导入期改 ``sys.modules``、装 ``server.PromptServer``
替身、往 ``folder_paths`` 里挂目录，同进程连跑必然互相污染 —— 而互相污染的测试会在真正
回归时给出假绿。

第四个职责是**查泄漏**：跑每个 ``tests/`` 文件前后比对真实的 ``ComfyUI/output`` 树，动过
就判红。这条不是洁癖 —— 2026-12-05 一天之内两类泄漏各自烧掉了"全绿"的可信度：抽出来的
留证函数把 8 张 PNG 写进 ``output/marquee_qc/``，``test_pack_io`` 因为只 patch 了输入根，
把 ``storyboard.json`` 写进 ``output/h3_continuous/测试剧/r3/``。**套件在用户的素材目录里
留了东西，就等于套件没在隔离环境里跑过**。``tools/`` 下的实机脚本要写真素材，不参与比对。
跑测试期间别同时在渲染：那会让比对误报（mtime 变了也算改动）。

用法：
    python tests/run_all.py                # tests/ 全跑
    python tests/run_all.py --tools        # 连 tools/ 一起
    python tests/run_all.py -k layering    # 只跑文件名含 layering 的
    python tests/run_all.py --only test_segment_key_golden.py
退出码：0 全绿；1 有失败/空跑/泄漏；2 有用例超时（默认 900s，``MARQUEE_TEST_TIMEOUT`` 可改）。

★ 2026-12-06（第 22 轮）：**用错解释器会把 69 个用例里的 40 个判成失败**。
  本包的用例要真的 ``import torch / numpy / psutil``（见文件头第二段：桩件测不到
  东西），而机器上通常还有另一个系统 Python。用系统 Python 跑这个 runner，
  输出是一屏 ``ModuleNotFoundError`` + 「合计 69：通过 29，失败 40」——
  看上去像代码塌了，其实一个缺陷都没有。所以现在开跑前先探一次依赖：
  当前解释器缺 torch/numpy 时，自动找 ComfyUI 便携版的 ``python_embeded``
  （包目录往上两级的兄弟目录，也认 ``MARQUEE_PYTHON`` 显式指定），找到就
  **exec 自己**换解释器重跑。找不到才按原样跑，并把「这次结果不可信」印在最前面。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

# ★ 第 31 轮：失败详情里带「⚠」这类 cp936 编不出的字符时，**runner 自己**抛
#   UnicodeEncodeError 死掉 —— 一个用例的红变成"后面 40 个文件的结果全看不见"。
#   报告不该被它报告的东西打死，所以这里只做 errors=replace（编码保持控制台原样，
#   中文照旧可能是问号，但一定跑得完）。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except Exception:                                   # noqa: BLE001
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
TIMEOUT = int(os.environ.get("MARQUEE_TEST_TIMEOUT", "900"))
#: 被测包住在 ``<ComfyUI>/custom_nodes/`` 下，所以 output 是再往上两级。
OUTPUT_ROOT = os.environ.get(
    "MARQUEE_TEST_OUTPUT", os.path.join(os.path.dirname(os.path.dirname(PKG)), "output"))

#: 本包用例的硬依赖。缺任何一个，跑出来的红都不是代码的红。
NEEDED = ("torch", "numpy")


def _has_deps(python: str) -> bool:
    """这个解释器能不能真的跑本包用例。只探 import，不 import 本体（快）。"""
    code = "import " + ", ".join(NEEDED)
    try:
        p = subprocess.run([python, "-c", code], timeout=90,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0


def _find_embedded_python() -> str | None:
    """找 ComfyUI 便携版自带的解释器；找不到返回 None。

    候选顺序：``MARQUEE_PYTHON`` → ``<ComfyUI>/python_embeded/python.exe``
    → ``<ComfyUI>/venv/Scripts/python.exe``（非便携版常见布局）。
    ★ 便携版的实际布局是 ``<portable>/ComfyUI`` 与 ``<portable>/python_embeded``
      **平级**，所以 ComfyUI 根目录的**父目录**也必须找一遍 —— 只找 ComfyUI
      里面那一层的话，这台机器上就永远找不到（实测）。
    只返回**真的有依赖**的那个 —— 存在但装不全的解释器跟没有一样。
    """
    comfy_root = os.path.dirname(os.path.dirname(PKG))       # …/ComfyUI
    portable_root = os.path.dirname(comfy_root)              # …/ComfyUI_windows_portable
    cands = []
    explicit = (os.environ.get("MARQUEE_PYTHON") or "").strip()
    if explicit:
        cands.append(explicit)
    for root in (comfy_root, portable_root):
        cands += [
            os.path.join(root, "python_embeded", "python.exe"),
            os.path.join(root, "python_embeded", "python"),
            os.path.join(root, "venv", "Scripts", "python.exe"),
            os.path.join(root, "venv", "bin", "python"),
        ]
    me = os.path.abspath(sys.executable)
    for path in cands:
        if not path or not os.path.isfile(path):
            continue
        if os.path.abspath(path) == me:
            continue
        if _has_deps(path):
            return path
    return None


def ensure_runtime() -> None:
    """确保当前解释器能跑用例；不能就换 ComfyUI 自带的那个（exec 自己）。"""
    if _has_deps(sys.executable):
        return
    alt = _find_embedded_python()
    if alt:
        print("[run_all] 当前解释器缺 %s —— 换用 ComfyUI 自带的 %s 重跑。"
              % ("/".join(NEEDED), alt), flush=True)
        os.execv(alt, [alt, os.path.abspath(__file__)] + sys.argv[1:])
    print("[run_all] ⚠ 当前解释器缺 %s，也没找到 ComfyUI 自带的 python_embeded。"
          % "/".join(NEEDED), flush=True)
    print("[run_all] ⚠ 下面的红是**环境**造成的，不是代码 —— "
          "用 ComfyUI 的 Python 跑，或用 MARQUEE_PYTHON=<路径> 指定。", flush=True)


def snapshot(root):
    """``{路径: (字节数, mtime_ns)}``；扫不动的目录跳过，不许让守卫本身炸掉回归。"""
    seen, stack = {}, [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                    else:
                        st = entry.stat()
                        seen[entry.path] = (st.st_size, st.st_mtime_ns)
        except OSError:
            continue
    return seen


def snapshot_diff(before, after):
    added = ["+ " + p for p in sorted(set(after) - set(before))]
    gone = ["- " + p for p in sorted(set(before) - set(after))]
    changed = ["~ " + p for p in sorted(p for p in set(before) & set(after)
                                        if before[p] != after[p])]
    return added + gone + changed


def discover(tools: bool, pattern: str | None, only: set[str] | None):
    """tools=False 时只收 tests/；True 时**追加** tools/ 下的实机验证脚本 —— 后者需要
    真实模型权重与显存，默认不跑（见 04-test-baseline.md 里那条"跑通≠全绿"）。

    ★ 2026-12-06：``test_*.js`` 也收。以前只收 ``.py``，于是 ``test_v03_frontend.js``
      在没人跑的情况下**烂了两轮**（它还在按中文正则匹配「会话目录不存在」，
      而前端早换成 ``SESSION_NOT_FOUND`` error_code 了）—— 一个永远红、也永远
      没人看见的断言，比没有断言更糟：它让人以为前端有静态守护。
    """
    files = [os.path.join(HERE, n) for n in sorted(os.listdir(HERE))
             if n.startswith("test_") and n.endswith((".py", ".js"))]
    if tools:
        tdir = os.path.join(PKG, "tools")
        files += [os.path.join(tdir, n) for n in sorted(os.listdir(tdir))
                  if n.startswith("test_") and n.endswith(".py")]
    if pattern:
        files = [f for f in files if pattern in os.path.basename(f)]
    if only:
        files = [f for f in files if os.path.basename(f) in only]
    return files


def _node_bin() -> str | None:
    """``node`` 可执行文件；没有就返回 None（静态 JS 断言需要它）。"""
    import shutil
    return shutil.which("node")


def run(path):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    t0 = time.time()
    if path.endswith(".js"):
        node = _node_bin()
        if not node:
            return "skip", "[run_all] 没有 node，跳过前端静态断言\n".encode("utf-8"), time.time() - t0
        cmd = [node, path]
    else:
        cmd = [sys.executable, path]
    try:
        p = subprocess.run(cmd, cwd=PKG, env=env, timeout=TIMEOUT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired:
        return "timeout", b"", time.time() - t0
    out = p.stdout or b""
    if p.returncode == 0:
        return ("pass" if not _smells_hollow(out) else "hollow"), out, time.time() - t0
    return "fail", out, time.time() - t0


def _smells_hollow(out: bytes) -> bool:
    """绿得可疑：一句断言都没打印。

    本包的测试约定是每条守卫自己打一行 OK/通过。一个既不报错也不输出的文件，绝大
    概率是**导入失败被静默吞掉**、或整个文件被 if 短路了 —— 那不是通过。
    """
    text = out.decode("utf-8", "replace")
    if not text.strip():
        return True
    markers = ("OK", "PASS", "通过", "全绿", "一致", "无失败", "✓", "no-op", "跳过")
    return not any(m in text for m in markers)


if __name__ == "__main__":
    ensure_runtime()
    argv = sys.argv[1:]
    tools = "--tools" in argv
    pattern = None
    only = None
    if "-k" in argv:
        pattern = argv[argv.index("-k") + 1]
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1:])
    files = discover(tools, pattern, only)
    if not files:
        print("没有匹配的用例")
        sys.exit(1)

    results, fails, timeouts, hollows, leaks, skips = [], 0, 0, 0, 0, 0
    guarding = os.path.isdir(OUTPUT_ROOT)
    for f in files:
        name = os.path.relpath(f, PKG).replace("\\", "/")
        # tools/ 下的实机脚本按设计要写真素材，不参与泄漏比对
        snap = snapshot(OUTPUT_ROOT) if (guarding and f.startswith(HERE)) else None
        state, out, dt = run(f)
        if snap is not None and state == "pass":
            moved = snapshot_diff(snap, snapshot(OUTPUT_ROOT))
            if moved:
                state, leaks = "leak", leaks + 1
                out += ("\n[test-run] 真实 output 被改动（根：%s）：\n" % OUTPUT_ROOT
                        + "\n".join(moved[:15])
                        + ("\n…" if len(moved) > 15 else "")).encode("utf-8")
        results.append((name, state, dt))
        if state == "fail":
            fails += 1
        elif state == "timeout":
            timeouts += 1
        elif state == "hollow":
            hollows += 1
        elif state == "skip":
            skips += 1
        flag = {"pass": "ok  ", "fail": "FAIL", "timeout": "TIME",
                "hollow": "?????", "leak": "LEAK ", "skip": "SKIP "}[state]
        print("%-5s %-46s %6.1fs" % (flag, name, dt), flush=True)
        if state in ("fail", "timeout", "hollow", "leak", "skip"):
            tail = out.decode("utf-8", "replace").strip().splitlines()[-25:]
            for line in tail:
                print("        | " + line)

    passed = len(files) - fails - timeouts - hollows - leaks - skips
    print("\n合计 %d：通过 %d，失败 %d，超时 %d，可疑空跑 %d，泄漏 %d，跳过 %d"
          % (len(files), passed, fails, timeouts, hollows, leaks, skips))
    sys.exit(2 if timeouts else (1 if (fails or hollows or leaks) else 0))
