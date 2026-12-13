# -*- coding: utf-8 -*-
"""从一份源码里**按名字**抽出函数，并自动把它们用到的模块级名字带全。

为什么要有这个：`cut_plan_real.py` / `lighting_real.py` / `grid_real.py` 都靠
``ast.parse`` + 手写名单抠出被测函数，好在不开 comfy 那条链也能跑出厂代码。手写名单
已经连着咬人三次 —— 先是 ``tests/test_v27_quality.py`` 漏了 ``LIGHTING_GAIN_GRID``
（``NameError``，docs 第 21.10 节第 7 条），再是 ``grid_real.py`` 漏了
``GRID_MIN_PAIRS``（函数内部用的常量，名单里只列了默认参数那两个）。而且
``exec`` 之前的"抽到了吗"检查只会永远报"没抽到"（名单里的值本来就是先塞 None 再靠
exec 填的），把调试指向错误的方向。

这里改成**闭包**：选中一个函数后，扫描它函数体里所有 ``ast.Name`` 读取，凡是在模块
顶层有定义的（函数或赋值）就一起带上，递归到不动点；最后**按源码原序**排出要执行的
节点 —— 原序保证"赋值在函数之前"，默认参数才不会绑成 None。用法::

    from astpull import pull
    ns = pull(ENGINE, ("dark_grid_blocking", "dark_grid_note"),
              base={"torch": torch, "math": math})
    print(ns["GRID_STEP"], ns["dark_grid_note"](m))

★ 这仍然只是**探针**用的加载器：它不执行模块级 import，也不带你没点到的副作用。
真要验"节点在 ComfyUI 里说了什么"，看控制台日志，别拿这个当交付路径。
"""
import ast
import io


def _top_level_defs(tree):
    """``{名字: [节点, ...]}``：模块顶层的函数、类，以及单目标/多目标的普通赋值。"""
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.setdefault(node.name, []).append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in ([node.target] if isinstance(node, ast.AnnAssign)
                           else node.targets):
                for name in _target_names(target):
                    out.setdefault(name, []).append(node)
    return out


def _target_names(target):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            for name in _target_names(item):
                yield name


def pull(path, names, base=None, extra=()):
    """抽出 ``names`` 及其闭包，返回可直接取用的 namespace。

    ``base`` 是外部依赖（``torch`` / ``math`` / ``FPS`` 之类）；``extra`` 允许再补几个
    顶层名字。抽不到任何一个点名函数会 ``NameError`，而不是安静地少跑。
    """
    src = io.open(path, encoding="utf-8").read()
    tree = ast.parse(src, filename=path)
    defs = _top_level_defs(tree)
    wanted = set(names) | set(extra)
    missing = sorted(n for n in wanted if n not in defs)
    if missing:
        raise NameError("%s 里没有这些顶层定义：%s"
                        % (path.rsplit("/", 1)[-1], ", ".join(missing)))
    picked = set()
    queue = sorted(wanted)
    while queue:
        name = queue.pop()
        if name in picked or name not in defs:
            continue
        picked.add(name)
        for node in defs[name]:
            for used in _reads(node):
                if used in defs and used not in picked:
                    queue.append(used)
    chosen = {id(n) for n in _flatten(defs, picked)}
    nodes = [n for n in tree.body if id(n) in chosen]     # 保持源码原序
    ns = dict(base or {})
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 path, "exec"), ns)
    absent = sorted(n for n in wanted if n not in ns)
    if absent:
        raise NameError("exec 之后仍然没有：%s" % ", ".join(absent))
    return ns


def _flatten(defs, picked):
    for name in picked:
        for node in defs.get(name, []):
            yield node


def _reads(node):
    """一个定义里**被读取**的名字。

    刻意不做"属性名/内层参数名"排除：多带一个顶层赋值没有代价（它本来就只是重新执行
    一次），漏带一个就会在函数体里炸 ``NameError`` —— 而那种炸法报的是引擎的行号，
    排查方向看着像引擎的错。真正的过滤靠调用方 ``used in defs`` 这一步。
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            yield sub.id
