# -*- coding: utf-8 -*-
"""分层守卫：``core/`` 必须保持零 GPU / 零 comfy 依赖，``common.py`` 门面不许回来。

为什么值得单独立一个测试：重写前的 ``common.py`` 把日志、环境变量、帧网格、音频剪裁、
核心转发、显存簿记塞在同一个文件里，顶部还 ``import torch``。于是**任何**模块只要想
``from .common import log``，就被迫满足"这台机器装得下 ComfyUI + torch"这个条件 ——
一个纯 scipy DSP 模块和一个纯字符串归一化函数都因此离线测不了。这种耦合不会自己
长回去，但它会在下一次"顺手在 common 里加个小函数"时**悄悄**长回来，而那时没人会
想到是分层问题。

断言五条：
  ① ``core/*.py`` 与 ``contracts/*.py`` 里不许出现 torch / comfy / comfy_extras /
     folder_paths / nodes 的导入（含函数体内的延迟导入）；
  ② **门面已经删掉，且不许长回来**：``common.py`` 不许存在；任何模块都不许
     ``from .common import`` / ``from . import common``；包内除 ``core/naming.py``
     之外不许再出现第二份 ``sanitize`` / ``safe_session_name`` 定义；
  ③ 真正用这些名字的模块（``session`` / ``routes``）绑的是 ``core`` 里的**同一个
     对象**（identity，不是相等）—— 没有门面替它们决定语义之后，这条才真正有意义；
  ④ 只取 ``log()`` 的子进程不许把 torch 拖进来（拆分层的目的本身）。

跑法（必须用 ComfyUI 的 venv）：
    <ComfyUI>/.venv/Scripts/python.exe tests/test_layering.py
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

SRC = os.path.join(PKG, "marquee_director")
FORBIDDEN = {"torch", "comfy", "comfy_extras", "folder_paths", "nodes", "server",
             "PIL", "numpy", "scipy", "ultralytics", "cv2"}

# 门面里允许出现的功能性定义：只有惰性转发需要的这两个。
_NAME_ATTRS = ("sanitize", "safe_session_name")

# 门面层的各种"复活名"：删了 common 又建个 _compat 顶上是同一件事。
FACADE_NAMES = {"common", "_compat", "compat"}

_fails = []


def check(cond, msg):
    if not cond:
        _fails.append(msg)
        print("  FAIL " + msg)


def imported_roots(tree):
    """AST 里出现的所有顶层包名（含函数体内的延迟导入）。"""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                out.add(node.module.split(".")[0])
    return out


def iter_pkg_py():
    for root, dirs, names in os.walk(SRC):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in sorted(names):
            if fn.endswith(".py"):
                yield os.path.join(root, fn)


def test_core_is_pure():
    """① ``core/`` 与 ``contracts/`` 只依赖标准库。

    ``contracts/`` 一起管是因为它定义了缓存键的字段归属 —— 一旦它能 import torch，
    "离线断言键语义"这件事就没了，金标准测试也就得装 ComfyUI 才能跑。
    """
    for sub in ("core", "contracts"):
        d = os.path.join(SRC, sub)
        files = sorted(f for f in os.listdir(d) if f.endswith(".py"))
        check(bool(files), "%s/ 里一个模块都没有" % sub)
        for fn in files:
            path = os.path.join(d, fn)
            tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
            hits = imported_roots(tree) & FORBIDDEN
            check(not hits, "%s/%s 导入了重型依赖：%s" % (sub, fn, sorted(hits)))
    print("PASS ① core/ + contracts/ 的模块零 GPU / 零 comfy 依赖")


def test_facade_is_gone():
    """② 门面删干净了，而且不许以任何形式长回来。

    三条各自防的是不同的"复活路径"：

      a. ``common.py`` 又被建回来（最直白的一种）；
      b. 有人嫌改导入麻烦，重新写一个 ``from .core.grid import *`` 式的转发模块；
      c. 有人在自己的模块里**另抄一份** ``sanitize`` —— 这条最阴，因为它是静默的：
         渲染写 A 目录、面板查 B 目录，表现为"断点渲染又从第 1 段开始"。
         门面在的时候还能靠"转发的是同一个对象"间接兜住，门面没了必须直接查。
    """
    # a. 文件不许存在
    check(not os.path.exists(os.path.join(SRC, "common.py")),
          "marquee_director/common.py 又出现了 —— 实现应当从 core/ 或 h3/ 直接取")

    hits, dup_defs = [], []
    for path in iter_pkg_py():
        base = os.path.basename(path)
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        # 门面式导入用 AST 认，不按文本匹配：`from . import common` 与
        # `from .common import log` 是同一种病，正则只认得后者（旧闸门就是这么漏的）。
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                mod = (node.module or "").split(".")[-1]
                if mod in FACADE_NAMES:
                    hits.append("%s:%d from .%s import …" % (base, node.lineno, mod))
                for a in node.names:
                    if a.name in FACADE_NAMES:
                        hits.append("%s:%d from . import %s" % (base, node.lineno, a.name))
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name in _NAME_ATTRS and base != "naming.py":
                dup_defs.append("%s:%d %s()" % (base, node.lineno, node.name))
    check(not hits, "出现了门面式导入（common 或同类转发层）：%s" % hits)
    check(not dup_defs,
          "包内出现了第二份归一化实现：%s —— 只允许 core/naming.py 定义它们" % dup_defs)
    print("%s ② 门面式导入 %d 处、第二份归一化定义 %d 处"
          % ("PASS" if not (hits or dup_defs) else "FAIL", len(hits), len(dup_defs)))


def test_consumers_bind_the_real_objects():
    """③ 用这些名字的模块绑的是 core 里的同一个对象。

    以前这条测的是"门面转发的还是不是本尊"。现在没有中间层了，测的是**真实
    消费者**：``session`` 与 ``routes`` 都必须绑到 ``core.naming`` 的那个函数对象上。
    identity 而不是相等：两个"行为一样的"正则是这套分叉最典型的死法。
    """
    from marquee_director import routes as _routes
    from marquee_director import session as _session
    from marquee_director.core import env, grid, inputs, log, naming, refine_spec
    checks = [
        ("session.sanitize", _session.sanitize, naming.sanitize),
        ("routes.safe_session_name", _routes.safe_session_name, naming.safe_session_name),
        ("session.UNNAMED", _session.UNNAMED, naming.UNNAMED),
    ]
    for name, a, b in checks:
        check(a is b, "%s 不是 core.naming 里那个对象（有人另抄了一份？）" % name)

    # 门面时代测试可以从门面拿名字，模块里其实没有也算过。删了门面之后，
    # 每个名字必须真的住在 core 层里 —— 这条是"测试改指新家"之后的地基检查。
    for mod, names in ((grid, ("on_both_clocks", "chain_length", "chain_lengths",
                               "nearest_chain_length", "audio_clock_error_ms",
                               "guide_length_up", "AUDIO_LATENT_FPS",
                               "MIN_CHAIN_LENGTH")),
                       (env, ("env_int", "env_float")),
                       (log, ("log", "warn", "LOG_PREFIX")),
                       (naming, ("sanitize", "safe_session_name", "UNNAMED",
                                 "WIN_RESERVED", "VERSION_PREFIX")),
                       (inputs, ("ordered_autogrow",)),
                       (refine_spec, ("REFINE_SEED_FOLLOW", "REFINE_SEED_MODES"))):
        missing = [n for n in names if not hasattr(mod, n)]
        check(not missing, "%s 里没有 %s —— 以前靠门面补，现在没人补了"
              % (mod.__name__.split(".")[-1], missing))
    print("PASS ③ session/routes 绑的是 core.naming 的本尊（%d 项）" % len(checks))


def test_torch_not_pulled_by_log_only_import():
    """④ 只取 log() 的模块不该把 torch 拖进来。

    这是拆分的**目的**本身，直接测它，而不是测结构再推断效果。② 把门面删了，
    所以这里改从 ``core.log`` 取 —— 这条断言的价值不在"能不能导入"，在于
    **"取一个纯字符串函数不会顺带把整条重型依赖挂上"**。
    """
    code = ("import sys;"
            "sys.path.insert(0, %r); sys.path.insert(0, %r);"
            "from marquee_director.core.log import log, warn;"
            "from marquee_director.core.naming import safe_session_name;"
            "log('ignored: 根 logger 默认 WARNING，INFO 不会打到 stdout');"
            "assert safe_session_name('曹贼 的 片名') == '曹贼_的_片名';"
            "print('IMPORTED');"
            "print('TORCH' if 'torch' in sys.modules else 'CLEAN')" % (COMFY_ROOT, PKG))
    import subprocess
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=180)
    out = (proc.stdout or "") + (proc.stderr or "")
    # 只断言"导入成功"（IMPORTED 那行）—— log() 本身是 INFO 级，根 logger 默认
    # WARNING，消息不会出现在 stdout，拿它当哨兵会把自己骗了。
    check("IMPORTED" in out, "子进程里 from marquee_director.core.log import log 失败：%s"
          % out[-500:])
    check("CLEAN" in out,
          "只 from .core.log import log 也把 torch 导进来了 —— 瓶颈没有拆掉：%s" % out[-500:])
    print("PASS ④ 单取 log()/safe_session_name() 不加载 torch（子进程验证）")


if __name__ == "__main__":
    test_core_is_pure()
    test_facade_is_gone()
    test_consumers_bind_the_real_objects()
    test_torch_not_pulled_by_log_only_import()
    if _fails:
        print("\n发现 %d 处分层问题：" % len(_fails))
        for f in _fails:
            print("  - " + f)
        sys.exit(1)
    print("\n全部通过：core/ 保持纯净，门面没有复活，归一化只有一套实现。")
