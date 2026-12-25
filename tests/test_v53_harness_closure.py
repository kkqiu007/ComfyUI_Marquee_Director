# -*- coding: utf-8 -*-
"""v53 回归：**AST 抽取手的依赖闭包**（2026-12-11，本轮自己被咬到的那类故障）。

来历不是猜的。v50 给 ``lighting_stability`` 加了逐帧结构相关，顺手抽了一个新函数
``_block_corr`` —— 引擎本身跑得好好的，可**四个**离线抽取手当场炸：

    tests/test_v38_flicker_attribution.py  NameError: name '_block_corr' is not defined
    tests/test_v47_subframe_readout.py     同上
    tests/test_v27_quality.py              同上
    tools/{lighting_real,run_lighting_metric,verify_replay_split}.py  同上

原因在这批工具的做法：它们不把 ``marquee_director.engine`` 整条 import 进来（那要
拖起 comfy / torch / 显存），而是用 ``ast`` 从 engine.py 里**按名字挑几个顶层定义**
``exec`` 进一个手搓的 namespace。挑的名字是一张**手抄清单**（``DEFS``），而 Python
到**调用时**才解析全局名 —— 所以 ``exec`` 本身永远不报错，只有真跑到那一行才炸。
`exec` 不报错 + 清单靠人抄 = 每次给被测函数加一个私有辅助，就会静默打断一批回归，
而被打断的那批恰恰是"证据在哪"的那几个（v27/v38/v47 全是成片口径的取证测试）。

本测试**不重跑**那些工具（它们要解视频、要 av、要几十分钟），只做静态闭包检查：
每张 ``DEFS`` 清单里被挑中的顶层函数，它在 engine/continuity/... 里真用到的**同层
顶层名字**，必须也在这张清单里。这就是把"手抄清单"这件事变成机器的事。

* **函数**闭包只查 ``XXX_DEFS`` 那一派（它们手抄名单，漏一个就是静默 NameError）。
  ``_load_defs`` 那一派自带传递闭包，不欠这笔账。
* **模块别名**两边都查（test_5）：``from .x import y as Y`` 既不是 def 也不是 Assign，
  所以 v21 自带的自由名守卫看不见它，v53 第一版也看不见 —— 2026-12-11 ``stepclock_mod``
  让两个套件一起红、本闸全绿，就是这个盲区被现实抓出来的。
* 不查常量：常量漏抄会在 namespace 里留 ``None``，真跑到算术那行必然 ``TypeError`` ——
  那是**响**的失败，不需要这道闸。函数名/别名的失败是 NameError，只在特定分支才出现，才需要。
* 局部名（参数、赋值、for/with/推导式目标、except as、嵌套 def）一律放过，宁可漏报不误报：
  一个会随机变红的守卫闸，最后只会被人 ``skip`` 掉。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v53_harness_closure.py
"""
import ast
import re
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "marquee_director")
HARNESS_DIRS = (os.path.join(ROOT, "tests"), os.path.join(ROOT, "tools"))

#: 抽取手可能指向的模块（engine 之外还有 continuity / prompt_pack 等纯模块）。
SEARCH_ORDER = ("engine.py", "continuity.py", "prompt_pack.py", "director.py",
                "storyboard.py", "video_io.py", "session.py", "wardrobe.py",
                "teacache.py", "stepclock.py")

#: 别名闸要多看一眼的模块：节点层不在 SEARCH_ORDER 里（抽取手不 exec 它），但
#: **它**的别名照样会漏进桩 —— 2026-12-11 的 `stepclock_mod` 就是这么红的两个套件。
ALIAS_MODULES = SEARCH_ORDER + ("nodes.py",)
SRC_NODES = os.path.join(PKG, "nodes.py")


def _module_aliases(name):
    """模块顶层 ``import X as Y`` 绑定的名字 → 真模块路径（``"a.b"``）。

    v53 第一版只查**函数**依赖，漏了这类名字，于是它对自己当天造成的故障是瞎的：
    ``nodes.py`` 把判据常量收进 stepclock 之后引用了 ``stepclock_mod.STEP_SLOW_MULT``，
    桩里没有这个别名 —— 函数名的闭包查不到它（它不是顶层函数），常量名的闭包又故意
    不查（漏抄常量会 ``TypeError``，是响的），结果 v21 和复用同一张桩的 v28 一起
    ``NameError``，而本闸全绿。**别名是第三种抄法**，得单独钉。
    """
    path = os.path.join(PKG, name)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for al in node.names:
                out[al.asname or al.name.split(".")[0]] = al.name
        elif isinstance(node, ast.ImportFrom):
            # ★ 相对 import 也算：本包两个文件写的都是 ``from . import stepclock as
            #   stepclock_mod``（nodes.py:63 / engine.py:76）。第一版只认 ``level == 0``，
            #   于是这道刚为 stepclock_mod 而建的闸，认不出 stepclock_mod —— 守卫自己
            #   也得被当天的案底考一次，不然它就是另一种"一直绿"。
            base = node.module or "marquee_director"
            for al in node.names:
                out[al.asname or al.name] = "%s.%s" % (base, al.name)
    return out



def _module_tops(name):
    path = os.path.join(PKG, name)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out.setdefault(t.id, None)
    return out


def _bound_names(fn):
    """函数体内可能被局部绑定的名字。宽一点算，宁可少查。"""
    bound = set()
    args = getattr(fn, "args", None)
    if args is not None:
        for a in list(getattr(args, "posonlyargs", [])) + list(args.args) + list(args.kwonlyargs):
            bound.add(a.arg)
        for field in ("vararg", "kwarg"):
            a = getattr(args, field)
            if a is not None:
                bound.add(a.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for al in node.names:
                bound.add((al.asname or al.name).split(".")[0])
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
    return bound


def _top_deps(fn, tops):
    """这个顶层函数用到了同模块的哪些**其它**顶层函数/类。"""
    bound = _bound_names(fn)
    out = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in bound or node.id == fn.name:
                continue
            if tops.get(node.id) is not None:
                out.add(node.id)
    return out


def _harnesses():
    """扫出所有 ``XXX_DEFS = ("...", ...)`` 清单，返回 (文件, 清单名, 名字列表)。"""
    rows = []
    for folder in HARNESS_DIRS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            with open(path, "r", encoding="utf8") as fh:
                src = fh.read()
            if not _is_harness(src):          # ★ 复用别人的抽取手也算（见 _is_harness）
                continue
            try:
                tree = ast.parse(src, filename=path)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                for t in node.targets:
                    if not (isinstance(t, ast.Name) and t.id.upper().endswith("DEFS")):
                        continue
                    if not isinstance(node.value, (ast.Tuple, ast.List)):
                        continue
                    names = [e.value for e in node.value.elts
                             if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                    if names:
                        rows.append((os.path.relpath(path, ROOT).replace(os.sep, "/"), t.id, names))
    return rows


def _string_collection(node):
    """``{"a", "b"}`` / ``("a", "b")`` / ``["a", "b"]`` → 字符串集合，否则 ``None``。"""
    if isinstance(node, (ast.Set, ast.Tuple, ast.List)):
        vals = {e.value for e in node.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)}
        return vals or None
    return None


def _callee_name(func_node):
    """``_load_defs(...)`` → ``"_load_defs"``；``FLOW._load_defs(...)`` → ``"_load_defs"``。"""
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        return func_node.attr
    return None


def _is_harness(src):
    """这个文件是不是 AST 抽取手。

    ★ 光看 ``"ast.parse"`` 只认**自己动手 parse** 的文件；复用别的套件 ``_load_defs`` 的
      桩（``FLOW._load_defs``）一次 ``ast.parse`` 都不写，于是整份桩连清单都不进闸。
      第 12 轮加 ``prompt_pack_mod`` 时 v22/v55 当场 NameError 而本闸全绿，就是这一条。
    """
    return "ast.parse" in src or "load_defs" in src


def _extraction_calls(path):
    """v21 那一派写法：``_load_defs(SOURCE / "nodes.py", names, ns)``，清单是**就地字面量**
    或一个简单变量。返回 ``[(模块名 "nodes", 名字集合), ...]``。

    ``*_DEFS = (...)`` 只是这张闸一开始认识的形态；当天真正漏掉 ``stepclock_mod`` 的
    那个桩用的是就地集合，所以闸得两种都看得懂，否则它只会一直绿。
    """
    with open(path, "r", encoding="utf8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    named = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    got = _string_collection(node.value)
                    if got:
                        named[t.id] = got
    out = []
    for node in ast.walk(tree):
        # ★ 12-11（第 12 轮）：``FLOW._load_defs(...)`` 也是抽取。只认 ``ast.Name`` 的话，
        #   凡是**复用**别的套件抽取手的桩（v22/v55 都这么写）整个从闸眼里消失 —— 它给
        #   的错觉比漏查更糟："别名闸 6 条全绿"，而 director 新引用的 prompt_pack_mod
        #   在那两个桩里一个都没挂。
        if not (isinstance(node, ast.Call) and len(node.args) >= 2
                and _callee_name(node.func) and "load_defs" in _callee_name(node.func)):
            continue
        src_arg, names_arg = node.args[0], node.args[1]
        mod = None
        if (isinstance(src_arg, ast.BinOp) and isinstance(src_arg.right, ast.Constant)
                and isinstance(src_arg.right.value, str)):
            mod = src_arg.right.value.rsplit(".", 1)[0]
        names = _string_collection(names_arg)
        if names is None and isinstance(names_arg, ast.Name):
            names = named.get(names_arg.id)
        if mod and names:
            out.append((mod, names))
    return out


def _used_aliases(fn, alias_map):
    bound = _bound_names(fn)
    return {n.id for n in ast.walk(fn)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            and n.id not in bound and n.id in alias_map}


def _provided_alias_keys(src):
    """这个抽取手在自己文件里**提供**过的别名：``"x_mod":`` 键、``ns["x_mod"] =``、
    顶层 ``x_mod =`` 绑定，以及 ``*_CONSTS = ("FPS", ...)``（v27/v49/v50 用
    ``ns = {name: None for name in ENGINE_CONSTS}`` 给常量占位 —— 名字在场就算提供）。
    宽容匹配 —— 会随机误报的闸最后只会被人的 ``skip`` 掉。
    """
    keys = set(re.findall(r'["\']([A-Za-z_][A-Za-z0-9_]*)["\']\s*:', src))
    keys |= set(re.findall(r'\[\s*["\']([A-Za-z_][A-Za-z0-9_]*)["\']\s*\]\s*=', src))
    keys |= set(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*)\s*=', src, re.M))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return keys
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id.upper().endswith("CONSTS"):
                keys |= _string_collection(node.value) or set()
    return keys


def _harness_lists():
    """所有抽取清单，两种形态一起：``XXX_DEFS = ("a", ...)`` 与就地
    ``_load_defs(SOURCE / "nodes.py", names, ns)``。

    返回 ``[(rel, 标签, 模块或 None, 名字集合), ...]``。v53 第一版只认前一种，于是
    当天真正漏了 ``stepclock_mod`` 的那个桩（用的是就地集合）从头绿到尾 —— 一张只
    认识一半写法的闸，比没有闸更糟，因为它给"已经查过了"的错觉。
    """
    rows = []
    for folder in HARNESS_DIRS:
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            with open(path, "r", encoding="utf8") as fh:
                src = fh.read()
            if not _is_harness(src):          # ★ 复用别人的抽取手也算（见 _is_harness）
                continue
            try:
                tree = ast.parse(src, filename=path)
            except SyntaxError:
                continue
            rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
            for node in ast.walk(tree):
                if not isinstance(node, ast.Assign):
                    continue
                for t in node.targets:
                    if not (isinstance(t, ast.Name) and t.id.upper().endswith("DEFS")):
                        continue
                    names = _string_collection(node.value)
                    if names:
                        rows.append((rel, t.id, None, names))
            for mod, names in _extraction_calls(path):
                rows.append((rel, "load_defs(%s)" % mod, mod, names))
    return rows


class HarnessClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tops = {m[:-3]: _module_tops(m) for m in ALIAS_MODULES}

    def _resolve(self, name):
        for mod, tops in self.tops.items():
            if name in tops and tops[name] is not None:
                return mod, tops[name]
        return None, None

    def test_1_every_harness_covers_its_dependency_closure(self):
        """被挑中的顶层函数，它用到的同层顶层名字也必须在同一张清单里。"""
        bad = []
        seen = 0
        for rel, field, hint, names in _harness_lists():
            # ``_load_defs`` 那一派**自带**传递闭包（v21 的 ``_closure``：抽一个 def 就
            # 把它在同文件引用的 def 一起搬进来），所以就地清单不欠"函数名抄全"这笔账 ——
            # 硬要它列全会把 ``_gb``、``_is_oom`` 这类已被自动补齐的名字报成漏抄。
            # 它欠的是**别名**：``from .x import y`` 既不在 defs 也不在 assigns，
            # 自动闭包和自由名守卫都跳过 —— 那正是 test_5 的职责。
            if hint:
                continue
            for n in sorted(names):
                mod, fn = self._resolve(n)
                if mod is None or fn is None:
                    continue
                for dep in _top_deps(fn, self.tops[mod]):
                    if dep in self.tops[mod] and dep not in names:
                        bad.append("%s[%s] 抽了 %s.%s，却没抽它调用的 %s"
                                   % (rel, field, mod, n, dep))
                    seen += 1
        self.assertEqual(bad, [], "AST 抽取手的清单缺依赖：\n  " + "\n  ".join(sorted(set(bad))))
        self.assertGreater(seen, 20, "扫描到的抽取关系太少，说明这张闸根本没在工作：%d" % seen)

    def test_2_block_corr_regression_stays_closed(self):
        """本轮真实炸过的那四处，逐个点名钉住（清单被删名字时这条最先红）。"""
        wanted = {"tests/test_v38_flicker_attribution.py",
                  "tests/test_v47_subframe_readout.py",
                  "tests/test_v27_quality.py"}
        rows = {rel: names for rel, _f, names in _harnesses()}
        hit = {r for r in wanted if r in rows}
        self.assertEqual(hit, wanted, "三个取证测试的 DEFS 清单找不到了：%s" % sorted(hit))
        for rel in sorted(hit):
            self.assertIn("lighting_stability", rows[rel], rel)
            self.assertIn("_block_corr", rows[rel],
                          "%s 抽了 lighting_stability 却没抽 _block_corr（v50 的逐帧结构相关）" % rel)
        for tool in ("tools/lighting_real.py", "tools/run_lighting_metric.py",
                     "tools/verify_replay_split.py"):
            self.assertIn("_block_corr", rows[tool], "%s 仍然少抄 _block_corr" % tool)

    def test_3_new_helper_needs_a_harness_update(self):
        """``lighting_stability`` 现在到底依赖谁 —— 将来再加私有辅助，这条会把清单
        和引擎的差集直接打出来，免得又靠 NameError 现场发现。"""
        tops = self.tops["engine"]
        deps = _top_deps(tops["lighting_stability"], tops)
        self.assertIn("_percentile", deps)
        self.assertIn("_block_corr", deps)
        self.assertIn("_gain_fit", deps)
        self.assertIn("_is_gain_step", deps)
        cut = _top_deps(tops["cut_plan_match"], tops)
        self.assertIn("_shot_boundaries", cut)

    def test_5_module_aliases_are_stubbed_too(self):
        """★ 本轮补的盲区：抽取清单的**第三种抄法**是模块别名（``engine.py`` 里的
        ``stepclock_mod`` / ``teacache_mod``，``nodes.py`` 里的 ``session_mod`` 等）。
        它们既不是顶层函数（test_1 查不到），也不是字面常量（漏了会 ``TypeError``，
        响的），漏了就是"某条分支一跑到就 ``NameError``"—— 静默，且只在真跑时出现。

        "已提供"认四种：字典键 ``"x":``、``ns["x"] =``、顶层 ``x =``、以及本文件**自己
        抽取过**的名字（``segment_frames`` 这类经由 ``_load_defs`` 进 ns 的就不算漏）。
        不静态还原 namespace 的叠加链 —— ``_load_defs`` 层层往同一个 dict 里加，静态
        还原必然误报，而会误报的闸最后只会被 ``skip``。
        """
        tops = {m[:-3]: _module_tops(m) for m in ALIAS_MODULES}
        alias_maps = {m[:-3]: _module_aliases(m) for m in ALIAS_MODULES}
        rows = _harness_lists()
        picked_by_file = {}
        for rel, _field, _mod, names in rows:
            picked_by_file.setdefault(rel, set()).update(names)
        bad, checked = [], 0
        for rel, field, hint, names in rows:
            path = os.path.join(ROOT) + "/" + rel
            with open(path, "r", encoding="utf8") as fh:
                src = fh.read()
            provided = _provided_alias_keys(src) | picked_by_file.get(rel, set())
            for n in sorted(names):
                mod = hint or next((m for m, t in tops.items()
                                    if t.get(n) is not None), None)
                amap = alias_maps.get(mod or "")
                if not amap or mod not in tops or tops[mod].get(n) is None:
                    continue
                for alias in sorted(_used_aliases(tops[mod][n], amap)):
                    checked += 1
                    if alias not in provided:
                        bad.append("%s[%s] 抽了 %s.%s，它用模块别名 %s（= %s），桩里没提供"
                                   % (rel, field, mod, n, alias, amap[alias]))
        self.assertEqual(bad, [], "AST 抽取手漏了模块别名：\n  " + "\n  ".join(sorted(set(bad))))
        self.assertGreater(checked, 5,
                           "别名闸一条都没扫到，多半是 _extraction_calls 的形态没跟上：%d" % checked)

    def test_6_stepclock_alias_is_present_where_it_is_used(self):
        """点名钉住 2026-12-11 真红的那两处：``nodes.execute_prepared`` 用
        ``stepclock_mod.STEP_SLOW_MULT``，而 v28 复用 v21 的 ``_node_namespace``。
        桩被删名字时这条最先红（test_5 是通稿，这条是案底）。
        """
        with open(SRC_NODES, "r", encoding="utf8") as fh:
            tree = ast.parse(fh.read(), filename=SRC_NODES)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "execute_prepared")
        self.assertIn("stepclock_mod", _used_aliases(fn, _module_aliases("nodes.py")))
        with open(os.path.join(ROOT, "tests", "test_director_flow_v21.py"),
                  "r", encoding="utf8") as fh:
            v21 = fh.read()
        self.assertIn('"stepclock_mod"', v21,
                      "v21 的节点桩又没有了 stepclock_mod（v28 靠同一张桩，会一起红）")
        self.assertNotIn('"stepclock_mod": types.SimpleNamespace(STEP_SLOW_MULT=2.5', v21,
                         "桩里抄了一份 2.5 —— 应当挂真模块，否则判据就有两份真相")


    def test_7_reused_extractor_calls_are_visible(self):
        """★ 案底（12-11，第 12 轮）：**复用**别人的抽取手的那些桩，以前整条不在闸眼里。

        两道筛子各漏一次：文件判据只认 ``"ast.parse" in src``（v22/v55 自己一次都不 parse，
        只在 ``FLOW._load_defs`` 里被借走），调用点判据只认 ``ast.Name``（``FLOW._load_defs``
        是 ``ast.Attribute``）。于是 director 新引用的 ``prompt_pack_mod`` 在两个桩里一个都
        没挂，本闸照样 6 条全绿 —— 先红的是 v22 当场 ``NameError``。
        一张只认识一半写法的闸，比没有闸更糟：它给"已经查过了"的错觉。
        """
        rows = [r for r in _harness_lists() if "_plan_script_shots" in r[3]]
        self.assertGreaterEqual(len(rows), 2,
                                "复用式抽取（FLOW._load_defs）没进闸眼：%r" % (rows,))
        for rel, _field, _hint, names in rows:
            with open(os.path.join(ROOT, rel), "r", encoding="utf8") as fh:
                src = fh.read()
            # ★ 2026-12-12：`_plan_script_shots` 末尾挂的是**闸**（_oversize_guard +
            #   storyboard_mod 的容差/上限），不再是拆刀（split_shot / prompt_pack_mod）。
            #   桩里少挂一个，超限那一镜就跑成 NameError/AttributeError —— 正是这条闸
            #   当初要抓的形状，只是名字换了一个。
            self.assertIn("_oversize_guard", names,
                          "%s 抽了 _plan_script_shots，却没把闸一起抽出来：%r"
                          % (rel, sorted(names)))
            self.assertIn("storyboard_mod", _provided_alias_keys(src),
                          "%s 抽了 _plan_script_shots，却没给 storyboard_mod 挂桩" % rel)

    def test_4_stepclock_is_not_a_secret_dependency(self):
        """engine 的抽取手不许顺手把 stepclock 的判据抄成第二份。

        ★ 这里只钉"接线在不在"，不钉整行字面：v54 给 ``wrap`` 加了 ``emit=``（把
        ``verdict()`` 那条死代码接上 log），逐字钉住会让每次加参数都红一次 —— 精确的
        文本锁由 v52 的 ``test_10`` 负责，它就在同一个文件里读同一处。
        """
        with open(os.path.join(PKG, "engine.py"), "r", encoding="utf8") as fh:
            src = fh.read()
        self.assertIn("stepclock_mod.wrap(model, settings", src)
        body = src[src.index("def _render_segment_once("):]
        self.assertNotIn("STEP_SLOW_MULT =", body, "engine.py 里又写了一份步时门槛")
        self.assertNotIn("PAGED_VIDEO_TOKENS =", body,
                         "engine.py 里又抄了一份陡增门槛（应当 import costmodel）")


if __name__ == "__main__":
    unittest.main(verbosity=2)
