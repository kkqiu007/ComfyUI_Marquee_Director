# -*- coding: utf-8 -*-
"""2026-12-05（第 7 轮）：可以填 0 的旋钮，不许用 ``or`` 回落默认值。

症状：PACK 面板上明明写着 0，跑出来的行为却是默认值。根因是一条 Python 老坑 ——
``pack.get("k") or default`` 在 ``k = 0`` / ``0.0`` 时会短路到 default，而这些滑块的
``min`` 就是 ``0.0``：

  * ``identity_floor`` / ``stability_floor``  填 0 = 这条不判（face_qc.judge 比的是
    ``identity < floor``，0 恒不触发）；
  * ``feather`` 填 0 = 接缝不糊边；``blend`` 填 0 = 完全不贴回；
  * ``strength_small_face`` / ``strength_large_face`` 填 0 = 这类脸不注入。

静默改写用户输入比读不到更糟：面板上显示的就是用户填的那个数，用户没有任何
地方能看出它没生效。修法是把判据从「真值」换成「is None」（face_refine._knob）。

这里守两层：
1. **实例**：``_knob`` 对 0 / "0" / None / 空串 / 缺失分别给什么；
2. **类**：全包扫一遍 —— 凡是声明了 ``min=0.0`` 的数值旋钮，都不许再出现在
   ``get("k") or X`` 里（X 不是 0 的那一种）。新增旋钮忘了走 _knob 会在这里红。

跑法: python tests/test_zero_valued_knobs.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "marquee_director")
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, ROOT, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)


# ---------------------------------------------------------------------------
# 1) _knob 本体：0 是用户的话，不是"没填"
# ---------------------------------------------------------------------------
# face_refine 顶层要 torch / comfy_extras（离线跑测试不该把这些拖进来），而 _knob
# 是一个纯函数 —— 用 AST 从源码里摘出这一个定义单独 exec，测的就是文件里那份。
import ast

FR_SRC = open(os.path.join(PKG, "face_refine.py"), encoding="utf-8").read()
_fn = [n for n in ast.parse(FR_SRC).body
       if isinstance(n, ast.FunctionDef) and n.name == "_knob"]
check(len(_fn) == 1, "face_refine._knob 没找到（改名了？第 1 组没跑）")
fr = type(sys)("face_refine_probe")
if _fn:
    exec(compile(ast.Module(body=_fn, type_ignores=[]), "face_refine.py", "exec"),
         fr.__dict__)

if _fn:
    check(fr._knob({"feather": 0}, "feather", 24) == 0,
          "填 0 被换成了默认值：_knob({'feather': 0}) → %r"
          % fr._knob({"feather": 0}, "feather", 24))
    check(fr._knob({"identity_floor": 0.0}, "identity_floor", 0.72) == 0.0,
          "浮点 0.0 同样不许被吞")
    check(fr._knob({}, "blend", 1.0) == 1.0, "没填时应回落默认值")
    check(fr._knob({"blend": None}, "blend", 1.0) == 1.0, "None = 没填")
    check(fr._knob({"blend": ""}, "blend", 1.0) == 1.0, "空串 = 没填")
    check(fr._knob({"blend": "0"}, "blend", 1.0) == "0",
          "字符串 '0' 不是空值，得原样交给调用方去 float()")
    check(fr._knob(None, "blend", 1.0) == 1.0, "pack 整个是 None 时不能炸")
    # 而且它得**真的被用在**这些 0 值旋钮上 —— 只在测试里活着的 helper 不算修好。
    for key in ("feather", "blend", "strength_small_face", "strength_large_face",
                "identity_floor", "detail_floor", "stability_floor"):
        check('_knob(pack, "%s"' % key in FR_SRC,
              "%s 还是老写法（0 会被 or 吞掉）" % key)

# ---------------------------------------------------------------------------
# 2) 类：全包扫「min 允许 0 的旋钮」+ `or` 回落的组合
# ---------------------------------------------------------------------------
WIDGET = re.compile(r'io\.(?:Float|Int)\.(?:Input|Optional)\(\s*"([a-z0-9_]+)"(.*?)\)\s*,?\s*\n',
                    re.S)
# `x.get("k") or 默认`。or 只允许在**同一行**或换行后直接续行（老代码两种写法都有），
# 不许跨过一条语句 —— 否则会把 `(seg or {}).get("k")` 后面那条无关语句当成回落值。
OR_READ = re.compile(r'get\(\s*"([a-z0-9_]+)"\s*\)[ \t]*(?:\n[ \t]*)?or[ \t]+([^\n]{0,80})')

zeroable = {}
sources = {}
for dirpath, dirnames, filenames in os.walk(PKG):
    dirnames[:] = [d for d in dirnames if d != "__pycache__"]
    for fn in sorted(filenames):
        if not fn.endswith(".py"):
            continue
        path = os.path.join(dirpath, fn)
        src = open(path, encoding="utf-8").read()
        sources[os.path.relpath(path, PKG).replace("\\", "/")] = src
        for m in WIDGET.finditer(src):
            mm = re.search(r"\bmin=(-?[\d.]+)", m.group(2))
            if mm and float(mm.group(1)) <= 0.0:
                zeroable.setdefault(m.group(1), []).append(fn)

check(len(zeroable) >= 15,
      "min<=0 的旋钮只扫出 %d 个，多半是正则没匹配上控件声明（第 2 组等于没守）"
      % len(zeroable))

offenders = []
for rel, src in sources.items():
    for m in OR_READ.finditer(src):
        key = m.group(1)
        if key not in zeroable:
            continue
        # 回落链上每一项只看**它自己那一段**（到第一个右括号/逗号/换行为止），
        # 再把链上的数字凑起来：整条链只落到 0（`x or asset.get(k) or 0` 这种
        # 「查不到就是不知道」的写法）就不算吞用户的 0；链上出现任何非 0 默认值
        # （`or 1.0` / `or grid_seconds(...)`）才是本测试要抓的东西。
        vals = []
        for term in re.split(r"\bor\b", m.group(2))[0:]:
            frag = re.split(r"[),;\n]", term)[0]
            vals.extend(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", frag))
        if vals and all(v == 0.0 for v in vals):
            continue
        offenders.append("%s:%d %s → or %s"
                         % (rel, src[:m.start()].count("\n") + 1, key,
                            m.group(2).strip()[:40]))

check(not offenders,
      "这些可以填 0 的旋钮仍被 `or` 回落（填 0 = 静默失效）：\n      "
      + "\n      ".join(sorted(offenders)))

if FAIL:
    print("FAIL:")
    for m in FAIL:
        print("  -", m)
    sys.exit(1)
print("全部通过：0 值旋钮走 _knob（实例 7 条），全包 min<=0 的 %d 个旋钮没有一处"
      "再用 `or` 吞用户的 0。" % len(zeroable))
