# -*- coding: utf-8 -*-
"""2026-12-05 补的第三道判决：整段里**连成一段**的剧本外音节（``extra_runs``）。

实测背景（本轮 PROJECT_NAME_FIX3 四段成片，``tools/trailing_extra.py`` +
``tools/extra_runs_real.py``）：

    seg_01  最长未匹配连段 0 音节   recall 1.000  precision 1.000
    seg_02  1 音节（「屬」）        recall 0.833  precision 0.833
    seg_03  1 音节（「遇」←「代孕」）recall 0.952  precision 0.952
    seg_04  **4 音节「是秋车啊」**   recall 1.000  precision 0.889  ← 剧本外的一句话

seg_04 那句「是修车啊」用旧的两道门**抓不住**：段尾窗（最后 1.625 s）只听到剧本
要求的笑声，而 precision 0.889 还站在好段那一侧（好段最低 0.688）——于是判决是
``clean``。用户投诉的「台词声音和脚本不一样」要的正是这一类，所以判决加了第三个量：
**未匹配连段的长度**。它是结构量，与 precision 那个比率正交（实测缝是 1 vs 4）。

这里钉住六件事：

1. 真实四段的判决不许漂（好段仍然 clean，seg_04 必须被点名，且点名的就是那 4 音节）。
2. **同音字散着错不算多说**：whisper 会把好段听成一堆互不相邻的错字（实测最长 1 音节）。
3. **剧本自己要求的笑声不算多说**：靠 ``lexical_tail`` 剥拟声，实测 seg_04 段尾
   「哈哈哈哈」logp −0.40 / 语音带 0.46，两个置信度判据都稳稳过线。
4. **漏说的段不重复计罪**：recall 不够时对齐本身就不可信，那属于第一道门的事。
5. 只多 2 音节不判（判错的代价是把一条好段重渲一遍 —— 本轮实测单段显卡 15~79 分钟，
   这个量级下"宁可漏判"是划算的）。
6. ``summary`` 只在**参与判决**时才提它，且给出相对位置让人去听。

dialogue_qc 顶层只依赖 ``.core.log``，所以照 v29 的做法用桩包按文件加载。
"""
import importlib.machinery
import importlib.util
import os
import sys
import types

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAIL = []


def _load_module():
    for name in list(sys.modules):
        if name == "mdstub36" or name.startswith("mdstub36."):
            del sys.modules[name]
    pkg = types.ModuleType("mdstub36")
    pkg.__path__ = [PKG]
    sys.modules["mdstub36"] = pkg
    core = types.ModuleType("mdstub36.core")
    core.__path__ = []
    sys.modules["mdstub36.core"] = core
    clog = types.ModuleType("mdstub36.core.log")
    clog.warn = lambda fmt, *a, **k: None
    clog.log = lambda fmt, *a, **k: None
    sys.modules["mdstub36.core.log"] = clog
    core.log = clog
    name = "mdstub36.dialogue_qc"
    ld = importlib.machinery.SourceFileLoader(name,
                                              os.path.join(PKG, "dialogue_qc.py"))
    spec = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


mod = _load_module()
try:
    import pypinyin  # noqa: F401
except Exception as exc:                                   # pragma: no cover
    print("FAIL: 无 pypinyin，本文件全部断言依赖拼音（%s）" % exc)
    sys.exit(1)

# ---------------------------------------------------------------------------
# 1) 真实四段：判决不许漂
# ---------------------------------------------------------------------------
#: (段名, 剧本 <d> 正文, whisper 整段转写, 期望 flagged, 期望点名的文本)
REAL = [
    ("seg_01", "张三，我就问问……总惦记别人老婆，法律上得啥责？",
     "张三我就问问总惦记别人老婆法律上得啥则", False, ""),
    ("seg_02", "汝与曹贼何异？", "屬于曹賊合意", False, ""),
    ("seg_03", "这叫资源优化配置！赔点钱十几万，比代孕划算多了！",
     "这叫资源优化配置,赔点钱十几万比待遇划算多了。", False, ""),
    ("seg_04", "太棒了！不用娶，没彩礼，还能白得一个孩子？兄弟们，以前结婚真的是为了发昏吗？",
     "太棒了不用娶没才礼还能白得一个孩子兄弟们以前结婚真的是为了发婚吗是秋车啊",
     True, "是秋车啊"),
]
for _seg, _script, _heard, _want, _text in REAL:
    _r = mod.extra_runs(_script, _heard, min_run=3)
    if bool(_r["flagged"]) is not _want:
        FAIL.append("%s 判决应 %r，实得 %r（最长连段 %d / 剥拟声 %d / %s）"
                    % (_seg, _want, _r["flagged"], _r["longest"],
                       _r["longest_lexical"], _r["why"]))
    if _want and _r["text"] != _text:
        FAIL.append("%s 点名内容应是 %r，实得 %r" % (_seg, _text, _r["text"]))
    if _want and _r["longest"] != 4:
        FAIL.append("%s 连段长度应为 4 音节，实测 %r" % (_seg, _r["longest"]))
    if not _want and _r["longest"] >= 3:
        FAIL.append("%s 好段被量出 ≥3 音节连段（%r）—— 门槛失效" % (_seg, _r["text"]))
    if _seg == "seg_04" and (_r["start_index"], _r["heard_syllables"]) != (32, 36):
        # 位置是给人去听的那半个证据，序号错了就等于指错地方（实测：转写 36 音节，
        # 多余那 4 个从第 33 个开始）。
        FAIL.append("seg_04 连段位置应落在第 33/36 音节，实测 %r/%r"
                    % (_r["start_index"], _r["heard_syllables"]))

# seg_02 必须是因为"对齐不可信"才不判，而不是"没有多余音节"：它确实多了一个字。
_r2 = mod.extra_runs(REAL[1][1], REAL[1][2], min_run=3)
if _r2["count"] < 1 or "漏说" not in (_r2["why"] or ""):
    FAIL.append("seg_02 应走 recall 不可信那条腿：%r" % (_r2,))

# ---------------------------------------------------------------------------
# 2) 合成对照：缝的两侧各放一个用例，改阈值就会炸
# ---------------------------------------------------------------------------
_BASE = "今天天气不错我们去逛街"
CASES = [
    ("逐字一致", _BASE, _BASE, False),
    ("同音字散着错 4 处", "今天天汽不错我门去逛接", _BASE, False),
    ("结尾多说 4 音节", _BASE, _BASE + "是修车啊", True),
    ("中间多说 4 音节", _BASE, "今天天汽是修车啊不错我门去逛接", True),
    ("结尾是笑声", _BASE, _BASE + "哈哈哈哈哈哈", False),
    ("剧本漏说大半", _BASE, "今天天气", False),
    ("只多 2 音节", _BASE, _BASE + "走走", False),
    ("门槛关掉（min_run=0）", _BASE, _BASE + "是修车啊", False),
]
for _name, _s, _h, _want in CASES:
    _min = 0 if "门槛关掉" in _name else 3
    _r = mod.extra_runs(_s, _h, min_run=_min)
    if bool(_r["flagged"]) is not _want:
        FAIL.append("%s：期望 flagged=%r，实得 %r（%s）"
                    % (_name, _want, _r["flagged"], _r["why"]))

# 「多说一句」不要求出现在结尾 —— 段中多说同样算（旧的门只看段尾窗，正因为如此漏了）。
_mid = mod.extra_runs(_BASE, "今天天汽是修车啊不错我门去逛接", min_run=3)
if _mid["at"] is None or _mid["at"] > 0.5:
    FAIL.append("中间多说的相对位置应偏前半段，实测 %r" % (_mid["at"],))

# ---------------------------------------------------------------------------
# 3) 脏输入不许抛
# ---------------------------------------------------------------------------
for _bad in ((None, None), ("", ""), (_BASE, ""), ("", _BASE),
             (u"，。！？", u"，。！？"), (_BASE, None)):
    try:
        _r = mod.extra_runs(_bad[0], _bad[1], min_run=3)
    except Exception as exc:
        FAIL.append("extra_runs(%r) 抛了 %s" % (_bad, type(exc).__name__))
        continue
    if _r["flagged"]:
        FAIL.append("空/脏输入被判成多说：%r → %r" % (_bad, _r))

# ---------------------------------------------------------------------------
# 4) summary：只在参与判决时说，且给出可去听的位置
# ---------------------------------------------------------------------------
_rep = {"verdict": "mismatch", "lines": [{"recall": 1.0, "ok": True}],
        "tail": {"extra_speech": False, "text": "哈哈哈哈"},
        "extra": {"flagged": True, "longest": 4, "text": "是秋车啊",
                  "start_index": 32, "heard_syllables": 36}}
_sum = mod.summary(_rep)
if "剧本外多说" not in _sum or "是秋车啊" not in _sum or "第 33/36 音节" not in _sum:
    FAIL.append("summary 没把剧本外连段说清楚：%r" % _sum)
if "%" in _sum.replace("%%", ""):
    FAIL.append("summary 不该把音节序号折成秒/百分比（下标折算的秒数是错的）：%r" % _sum)
_rep2 = dict(_rep)
_rep2["extra"] = {"flagged": False, "longest": 1, "text": "遇", "at": 0.76,
                  "why": "最长连段剥掉拟声后 1 音节 < 门槛 3"}
if "剧本外多说" in mod.summary(_rep2):
    FAIL.append("没参与判决的连段不该进日志：%r" % mod.summary(_rep2))

# ---------------------------------------------------------------------------
# 5) 结构契约：旋钮、默认值、判决里不许出现 precision
# ---------------------------------------------------------------------------
_src = open(os.path.join(PKG, "dialogue_qc.py"), encoding="utf-8").read()
if '_env_float("MARQUEE_DIALOGUE_QC_EXTRA", 3.0)' not in _src:
    FAIL.append("MARQUEE_DIALOGUE_QC_EXTRA 默认值必须是 3.0（实测缝 1 vs 4 的中间）")
if 'bad = bad or bool(ex["flagged"])' not in _src:
    FAIL.append("scan 没把连段判决并进 bad")
_scan = _src.split("def scan(")[-1].split("def summary(")[0]
for _line in _scan.splitlines():
    _t = _line.strip()
    if _t.startswith("bad ") and "precision" in _t:
        FAIL.append("判决里又用了 precision（%r）—— 实测没有安全的缝" % _t)
_readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
if "`MARQUEE_DIALOGUE_QC_EXTRA`" not in _readme:
    FAIL.append("README 的旋钮表缺 MARQUEE_DIALOGUE_QC_EXTRA（test_v25 也会拦）")

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
