# -*- coding: utf-8 -*-
"""2026-12-13 段尾假阳性回归：画面外的接缝音频 + ASR 幻觉对照。

实测背景（两条，都是**判决级**的）：

1. **段尾窗吃过了画面末尾。** ``scan`` 里 ``chunk = mono[int(a*16000):]`` 一路吃到音频
   流末尾，而音频比画面长：v9 seg_02 画面 12.250 s、容器 13.875 s（307/22050 的 AAC
   块对齐）。报告写的窗是 ``[10.625, 12.250]``，实际转写的是 ``[10.625, 13.875]``。
   那句「字幕by索兰娅」实测住在 12.25–13.875 s（``seg_02.tail.wav`` 整窗 logprob
   −0.64）—— 拼接时每段只取 ``seconds − 1.625``，那一截**从来不在成片里**。
   mode 2 却照它判了 mismatch：v9 seg_02 自动换种子重渲一次，约 14 分钟显卡。
2. **旧判据只问"有没有类人声能量"，不问"这串字从哪来"。** logprob（−0.62 ~ −0.73，
   比真台词还高）与 300–3400 Hz 占比（35–75%）全部过线。倒放（保谱、只毁音素顺序）
   之后 8 个窗复量：3 个可疑尾窗一字不差，4 个真台词窗 + 1 个弱窗全部换字并崩。

这里钉住五件事：段尾窗只吃画面内音频、越界部分只报告不判决、倒放/低通不变时降级、
真声音不被误降级、无台词段的人声同样分流。全程用桩 ``_asr``，不加载 whisper。
"""
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import types

import numpy as np

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")
FAIL = []
WARNED = []

PHANTOM = "字幕by索兰娅"
LINE = "汝与曹贼何异"
RATE = 16000
N = int(13.875 * RATE)          # 容器音频长度（实测 v9 seg_02）
DUR = 12.25                     # **画面**长度（length/FPS）
A = DUR - 1.625                 # 段尾窗起点


def _load_module():
    for name in list(sys.modules):
        if name == "mdstub67" or name.startswith("mdstub67."):
            del sys.modules[name]
    pkg = types.ModuleType("mdstub67")
    pkg.__path__ = [PKG]
    sys.modules["mdstub67"] = pkg
    core = types.ModuleType("mdstub67.core")
    core.__path__ = []
    sys.modules["mdstub67.core"] = core
    clog = types.ModuleType("mdstub67.core.log")
    clog.warn = lambda fmt, *a, **k: WARNED.append(fmt % a if a else fmt)
    clog.log = lambda fmt, *a, **k: None
    sys.modules["mdstub67.core.log"] = clog
    core.log = clog
    name = "mdstub67.dialogue_qc"
    ld = importlib.machinery.SourceFileLoader(name, os.path.join(PKG, "dialogue_qc.py"))
    spec = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


mod = _load_module()
for _key in ("MARQUEE_DIALOGUE_QC", "MARQUEE_DIALOGUE_QC_TAIL_S",
             "MARQUEE_DIALOGUE_QC_RECALL", "MARQUEE_DIALOGUE_QC_TAIL_LOGP",
             "MARQUEE_DIALOGUE_QC_TAIL_BAND", "MARQUEE_DIALOGUE_QC_EXTRA",
             "MARQUEE_DIALOGUE_QC_TIMING", "MARQUEE_DIALOGUE_QC_TAIL_RMS",
             "MARQUEE_DIALOGUE_QC_HALLUC_LP", "MARQUEE_DIALOGUE_QC_HALLUC_REV"):
    os.environ.pop(_key, None)
os.environ["MARQUEE_DIALOGUE_QC_EXTRA"] = "99"      # 只留段尾这一条腿，别把两件事混在一个断言里
os.environ["MARQUEE_DIALOGUE_QC_TIMING"] = "0"

MONO = (np.arange(N, dtype=np.float64) / N).astype(np.float32)   # 斜坡：样本值=位置


def _key(chunk):
    return (round(float(chunk[0]), 6), round(float(chunk[-1]), 6), int(chunk.size))


class FakeASR(object):
    """按**切片位置**查表的转写桩：同一个窗不管倒放/滤波都查得到自己那一行。"""

    def __init__(self, table, default=("", -3.0)):
        self.table = dict(table)
        self.default = default
        self.calls = []

    def __call__(self, _processor, _model, chunk):
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        k = _key(chunk)
        self.calls.append(k)
        return self.table.get(k, self.default)


def _install(fake, band=0.60):
    mod._model = lambda: (object(), object())
    mod._read_mono16 = lambda path: (MONO, 48000)
    mod._asr = fake
    mod._voice_band_ratio = lambda chunk: band


def _tmp():
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    return path


TAIL = MONO[int(A * RATE):int(DUR * RATE)]
SEAM = MONO[int(DUR * RATE):]
assert TAIL.size == int((DUR - A) * RATE), "样例窗口算错了"

# ---------------------------------------------------------------------------
# 1) 段尾窗不得越过画面末尾；越界那一截只报告
# ---------------------------------------------------------------------------
# 判据本身：任何**含画面外样本**的窗都返回水印串。修好之后段尾窗取不到它，只有
# 接缝溢出那一窗能取到 —— 于是判决干净、报告里仍看得见这串字。
_fake = FakeASR({_key(SEAM): (PHANTOM, -0.64), _key(MONO): (LINE, -0.40)},
                default=(PHANTOM, -0.62))
_install(_fake)
_p = _tmp()
try:
    rep = mod.scan(_p, "<d>%s</d>" % LINE, seconds=DUR)
finally:
    os.remove(_p)
tail = rep.get("tail") or {}
if tail.get("window") != [round(A, 3), round(DUR, 3)]:
    FAIL.append("段尾窗声明的位置不对：%r" % (tail.get("window"),))
# 关键断言：**判决用的那次转写**不能吃进画面外的样本。段尾窗与接缝溢出窗**一样长**
# （都是 1.625 s），所以只能按窗起点区分，不能按长度。
_judged = [k for k in _fake.calls
           if k[2] == TAIL.size and abs(k[0] - float(TAIL[0])) < 1e-6]
if not _judged:
    FAIL.append("段尾窗压根没被转写（窗口切法变了？）：%r" % (_fake.calls[:6],))
for _first, _last, _size in _judged:
    if _last > float(SEAM[0]) + 1e-9:
        FAIL.append("段尾转写吃到了画面外样本（窗尾 %.6f > 画面末 %.6f）—— "
                    "拼接时那一截整段裁掉，判决说的声音根本不在成片里"
                    % (_last, float(SEAM[0])))
if tail.get("extra_speech"):
    FAIL.append("画面外的串被当成了段尾多余人声：%r" % (tail,))
if tail.get("seam_overflow_text") != PHANTOM:
    FAIL.append("接缝溢出没被报告出来（量到就该看得见）：%r" % (tail.get("seam_overflow_text"),))
if tail.get("seam_overflow_s") is None:
    FAIL.append("seam_overflow_s 缺失：%r" % (tail,))
if rep.get("verdict") != "clean":
    FAIL.append("窗裁对之后该段应判 clean，实得 %r（%s）"
                % (rep.get("verdict"), mod.summary(rep)))
if "裁掉" not in mod.summary(rep):
    FAIL.append("summary 要把接缝溢出说成「拼接时裁掉」，否则读的人以为丢了信息：%r"
                % mod.summary(rep))

# ---------------------------------------------------------------------------
# 2) 幻觉对照：倒放/低通一字不差 → 降级，但证据留在报告里
# ---------------------------------------------------------------------------
_fake = FakeASR({_key(TAIL): (PHANTOM, -0.62),
                 _key(mod._reversed(TAIL)): (PHANTOM, -0.61),
                 _key(mod._lowpass(TAIL, 400.0)): (PHANTOM, -0.71),
                 _key(SEAM): (PHANTOM, -0.64),
                 _key(MONO): (LINE, -0.40)})
_install(_fake)
_p = _tmp()
try:
    rep2 = mod.scan(_p, "<d>%s</d>" % LINE, seconds=DUR)
finally:
    os.remove(_p)
t2 = rep2.get("tail") or {}
if not t2.get("measured_extra_speech"):
    FAIL.append("降级前必须留下「原始判据确实命中了」的记录：%r" % (t2,))
if t2.get("extra_speech"):
    FAIL.append("倒放与低通都不变时没有降级：%r" % (t2,))
if rep2.get("verdict") != "clean":
    FAIL.append("幻觉降级后判决应翻成 clean，实得 %r" % (rep2.get("verdict"),))
hall = t2.get("asr_hallucination") or {}
if "倒放" not in (hall.get("why") or ""):
    FAIL.append("降级理由应点名倒放这一条主力判据：%r" % (hall,))
if hall.get("rev_text") != PHANTOM or hall.get("rms") is None:
    FAIL.append("理由里要带上量到的数字（否则无法复核）：%r" % (hall,))
_s2 = mod.summary(rep2)
if "幻觉" not in _s2 or PHANTOM not in _s2:
    FAIL.append("summary 必须把这串字和降级理由一起打出来：%r" % _s2)

# ---------------------------------------------------------------------------
# 3) 真声音不许被误降级（各对照都换字、logprob 崩）
# ---------------------------------------------------------------------------
_fake = FakeASR({_key(TAIL): ("兄弟们快跑", -0.30),
                 _key(mod._reversed(TAIL)): ("泡要块们第", -2.40),
                 _key(mod._lowpass(TAIL, 400.0)): ("跑", -2.10),
                 _key(SEAM): ("", -3.0),
                 _key(MONO): (LINE, -0.40)})
_install(_fake)
_p = _tmp()
try:
    rep3 = mod.scan(_p, "<d>%s</d>" % LINE, seconds=DUR)
finally:
    os.remove(_p)
t3 = rep3.get("tail") or {}
if not t3.get("extra_speech"):
    FAIL.append("真人声被幻觉对照误降级了：%r" % (t3,))
if rep3.get("verdict") != "mismatch":
    FAIL.append("这种段就该判 mismatch（mode 2 要重渲），实得 %r" % (rep3.get("verdict"),))
if (t3.get("asr_hallucination") or {}).get("why"):
    FAIL.append("不该有降级理由：%r" % (t3,))

# ---------------------------------------------------------------------------
# 4) 可听度下限：电平低于下限直接降级，不做第二次转写
# ---------------------------------------------------------------------------
quiet = (TAIL * 0.01).astype(np.float32)          # RMS ≈ 0.008，与 v7 seg_06 尾窗同量级
_fake = FakeASR({_key(quiet): (PHANTOM, -0.73)})
_install(_fake)
info = mod.asr_hallucination(object(), object(), quiet, PHANTOM)
if not info or "dBFS" not in (info.get("why") or ""):
    FAIL.append("听不见的电平应被可听度判据降级：%r" % (info,))
if any(k[2] == quiet.size for k in _fake.calls):
    FAIL.append("可听度判据命中后不该再跑对照转写（省一次 ASR）：%r" % (_fake.calls,))
# 关掉下限之后，同一窗只能靠"内容换掉还照旧"来降级（这里的桩对任何输入都吐同一串字）
_fake_all = FakeASR({}, default=(PHANTOM, -0.70))
_install(_fake_all)
info_off = mod.asr_hallucination(object(), object(), quiet, PHANTOM, rms_floor=0.0)
if not info_off or "dBFS" in (info_off.get("why") or ""):
    FAIL.append("rms_floor=0 之后不该再用可听度降级：%r" % (info_off,))
if not info_off or ("倒放" not in info_off.get("why", "") and "低通" not in info_off.get("why", "")):
    FAIL.append("关掉下限后应改由内容对照降级：%r" % (info_off,))
if mod.asr_hallucination(object(), object(), TAIL, "") is not None:
    FAIL.append("空文本/纯拟声不该进对照")
if mod.asr_hallucination(object(), object(), TAIL, "哈哈哈哈") is not None:
    FAIL.append("剥掉拟声之后没剩音节 → 不是对照的对象")

# ---------------------------------------------------------------------------
# 5) 无台词段的人声同样分流（v7 seg_01 那条「本段无台词却有人声」就从这里来）
# ---------------------------------------------------------------------------
wins = [(round(A, 3), PHANTOM, -0.62, 0.60)]
# 区段是滑窗并出来的（``_merge_spans`` 会把端点**舍入到 0.01 s**，与段尾那 1.625 s
# 不是同一个窗）—— 直接问函数要区段，别在测试里重算一遍它的取整口径。
_span = mod._merge_spans(wins, limit=DUR)[0]
SPAN = MONO[int(_span[0] * RATE):int(_span[1] * RATE)]
_fake = FakeASR({_key(SPAN): (PHANTOM, -0.62),
                 _key(mod._reversed(SPAN)): (PHANTOM, -0.61),
                 _key(mod._lowpass(SPAN, 400.0)): (PHANTOM, -0.71)})
_install(_fake)
rep5 = mod.unscripted_speech(wins, "", DUR, head_s=0.0, mono=MONO,
                             guard=lambda c, t: mod.asr_hallucination(None, None, c, t))
if rep5.get("found"):
    FAIL.append("幻觉区段不该计入「有人声」：%r" % (rep5,))
if not rep5.get("hallucinated"):
    FAIL.append("被剔除的区段必须留在报告里：%r" % (rep5,))
if rep5["hallucinated"][0]["text"] != PHANTOM:
    FAIL.append("报告要留原文：%r" % (rep5["hallucinated"][0],))
_s5 = mod.summary({"verdict": "skipped", "reason": "该段提示词里没有 <d> 台词",
                   "unscripted": rep5})
if "幻觉" not in _s5:
    FAIL.append("summary 要说明这是幻觉不是人声：%r" % _s5)
# 没有 mono/guard 时行为不变（旧调用点）
rep5b = mod.unscripted_speech(wins, "", DUR, head_s=0.0)
if not rep5b.get("found") or rep5b.get("hallucinated"):
    FAIL.append("不传 guard 时不该有任何分流：%r" % (rep5b,))
# ★ 回放窗的归属**先于**幻觉对照：head_spans 只报告、不判决，拿对照吃掉它只会少一行
#   证据（2026-12-13 第一版就是把顺序搞反，v59 那三条"窗里那句必须点名"当场变空）。
#   窗要**罩住整个区段**（``_merge_spans`` 并出来的窗有 1.5 s 宽，取 3.0 才在窗内）。
_head_wins = [(0.20, PHANTOM, -0.62, 0.60)]
_hspan = mod._merge_spans(_head_wins, limit=DUR)[0]
_HSPAN = MONO[int(_hspan[0] * RATE):int(_hspan[1] * RATE)]
_fake = FakeASR({_key(_HSPAN): (PHANTOM, -0.62),
                 _key(mod._reversed(_HSPAN)): (PHANTOM, -0.61),
                 _key(mod._lowpass(_HSPAN, 400.0)): (PHANTOM, -0.71)})
_install(_fake)
rep5c = mod.unscripted_speech(_head_wins, "", DUR, head_s=3.0, mono=MONO,
                              guard=lambda c, t: mod.asr_hallucination(None, None, c, t))
if not rep5c.get("head_spans"):
    FAIL.append("段首回放窗里的那句被幻觉对照吃掉了（它本来就不算本段的）：%r" % (rep5c,))
if rep5c.get("hallucinated"):
    FAIL.append("窗内区段该归「上一段尾巴」，不该再挂一遍降级理由：%r" % (rep5c,))
if rep5c.get("found"):
    FAIL.append("窗内区段计入了本段人声：%r" % (rep5c,))
if "段首回放窗里有人声" not in mod.summary(
        {"verdict": "skipped", "reason": "无台词", "unscripted": rep5c}):
    FAIL.append("summary 仍要点名窗里那句：%r" % (rep5c,))

# ---------------------------------------------------------------------------
# 6) 结构契约：开关名、默认值、判据条数
# ---------------------------------------------------------------------------
_src = open(os.path.join(PKG, "dialogue_qc.py"), encoding="utf-8").read()
for _needle in ("MARQUEE_DIALOGUE_QC_TAIL_RMS", "MARQUEE_DIALOGUE_QC_HALLUC_LP",
                "MARQUEE_DIALOGUE_QC_HALLUC_REV", "measured_extra_speech",
                "seam_overflow_text"):
    if _needle not in _src:
        FAIL.append("源码里找不到 %s" % _needle)
_body = _src.split("def scan(")[-1].split("def summary(")[0]
if "mono[int(a * 16000):]" in _body:
    FAIL.append("段尾窗又退回到「吃到音频末尾」的切法了")
if "asr_hallucination(processor, model, chunk" not in _body:
    FAIL.append("scan 里没接幻觉对照")
if mod.DEFAULT_HALLUC_RMS >= mod._rms(TAIL):
    FAIL.append("可听度下限默认值高过实测真台词窗（会误杀）：%s" % mod.DEFAULT_HALLUC_RMS)

# ---------------------------------------------------------------------------
# 7) manifest 那一行不许把降级理由截掉半句
# ---------------------------------------------------------------------------
# 判决理由住在 summary 的**行尾**（幻觉降级、接缝溢出都是后挂的），而 nodes.py 曾经
# 直接 ``summary(...)[:200]``：实测一条正常降级 218 字 → 截到 200 正好把
# 「判为 ASR 幻觉（…dBFS…）」砍掉，等于把这条修复在产物里抹掉。
_long = {"verdict": "clean",
         # 六句台词的段：recall 几条就把行首撑到 130+ 字，降级理由正落在老预算 200 字附近
         # （实测老写法 ``[:200]`` 的残句是「…；画面外接缝 1.625 s 有转写 '字幕by」——
         #  半句被砍，读起来像"确认有多余人声、只是没写完"。见 diag/reason_mut.py）
         "lines": [{"recall": r, "ok": r >= 0.8} for r in
                   (0.94, 0.88, 1.0, 0.62, 0.91, 0.83)],
         "tail": {"text": PHANTOM, "measured_extra_speech": True, "extra_speech": False,
                  "window": [round(A, 3), round(DUR, 3)],
                  "seam_overflow_s": 1.625, "seam_overflow_text": PHANTOM,
                  "asr_hallucination": {"why": "电平 −34.1 dBFS（RMS 0.0180，语音带 74%）"
                                               "低于可听度下限 —— 听不见；倒放后一字不差；"
                                               "400 Hz 低通后一字不差",
                                         "rms": 0.018, "rms_dbfs": -34.1,
                                         "rev_text": PHANTOM, "rev_logprob": -0.61,
                                         "lp_text": PHANTOM, "lp_logprob": -0.71}},
         "unscripted": {"found": False, "hallucinated": [
             {"text": PHANTOM, "span": [1.0, 2.6],
              # 只报告项写长：真实报告里「落点偏移 + 幻觉分流」几条就有 400+ 字
              "asr_hallucination": {"why": "倒放一字不差；400 Hz 低通一字不差" * 14}}],
             "spans": [], "head_spans": [{"text": "坐", "span": [0.0, 1.6]}]}}
_full = mod.summary(_long)
_cut = mod.reason(_long)
if len(_full) <= mod.REASON_LIMIT:
    FAIL.append("用例失效：这条报告压根没超长（%d 字 ≤ %d），测不到截断"
                % (len(_full), mod.REASON_LIMIT))
for _needle in ("幻觉", "dBFS", "倒放"):
    if _needle not in _cut:
        FAIL.append("截断把降级理由「%s」截掉了 —— 产物里看不见理由，等于没降级：%r"
                    % (_needle, _cut[-120:]))
if "接缝" not in _cut:
    FAIL.append("截断把接缝溢出那条也截了（只该省「报告项」组）：%r" % (_cut[-120:],))
if _cut.endswith("；") or "；；" in _cut:
    FAIL.append("截断处留了半个分隔符：%r" % (_cut[-40:],))
if "报告项省略" not in _cut:
    FAIL.append("超长时必须明说省了什么，否则读的人以为这就是全部：%r" % (_cut[-60:],))
if mod.reason({"verdict": "clean", "lines": [{"recall": 0.94, "ok": True}]}) != \
        mod.summary({"verdict": "clean", "lines": [{"recall": 0.94, "ok": True}]}):
    FAIL.append("不超长时 reason 不该改一个字")
_nodes = open(os.path.join(PKG, "nodes.py"), encoding="utf-8").read()
if 'dialogue_qc.summary(_dlg_report) or "")[:200]' in _nodes:
    FAIL.append("nodes.py 又回到硬截 [:200] 了（该走 dialogue_qc.reason）")

# ---------------------------------------------------------------------------
# 8) 降级不许连测量一起吞掉：可听窗的理由要带上电平，报告项要带上位置
# ---------------------------------------------------------------------------
# v7 seg_01 实测 [7.0, 8.0] RMS 0.2336（−12.7 dBFS）—— 倒放一字不差只说明"这串字不是
# 话"，不说明"这里没响"。本模块的纪律是「量了不打印等于没量」（见 summary 的 docstring）：
# 降级之后这条是唯一的出口，藏掉电平就等于把一次真实的可听人声说成静音。
_fake8 = FakeASR({_key(TAIL): (PHANTOM, -0.62),
                  _key(mod._reversed(TAIL)): (PHANTOM, -0.61)})
_install(_fake8)
info8 = mod.asr_hallucination(object(), object(), TAIL, PHANTOM)
if not info8:
    FAIL.append("用例失效：可听窗没被倒放腿降级")
else:
    if info8.get("audible") is not True:
        FAIL.append("可听窗该留 audible=True：%r" % (info8,))
    if "高于可听下限" not in (info8.get("why") or ""):
        FAIL.append("可听窗的降级理由该说明这里仍然响着：%r" % (info8.get("why"),))
    if str(info8.get("rms_dbfs")) not in info8.get("why", ""):
        FAIL.append("降级理由要带上量到的 dBFS，否则读的人以为听不见：%r" % (info8["why"],))
# 反过来：已经用电平降级的窗（第 4 节 quiet），不该再声称自己响着
if "高于可听下限" in (info.get("why") or ""):
    FAIL.append("被可听度判据降级的窗不该再声称自己响：%r" % (info["why"],))
# 低通腿同理：它降级的是"这串字的来历"，不是"这里响不响"
_fake8b = FakeASR({_key(TAIL): (PHANTOM, -0.62),
                   _key(mod._reversed(TAIL)): ("娅索兰by幕字", -0.60),
                   _key(mod._lowpass(TAIL, 400.0)): (PHANTOM, -0.71)})
_install(_fake8b)
info8b = mod.asr_hallucination(object(), object(), TAIL, PHANTOM, with_reverse=False)
if not info8b or "低通" not in info8b.get("why", ""):
    FAIL.append("用例失效：这窗没走低通腿降级：%r" % (info8b,))
if info8b and "高于可听下限" not in info8b.get("why", ""):
    FAIL.append("低通腿也不许把可听电平藏起来：%r" % (info8b.get("why"),))
# rms_floor=0（关掉这一条）时既不知道可听也不知道不可听 → 不写这句断言
if "高于可听下限" in (info_off.get("why") or ""):
    FAIL.append("下限关掉后不该对可听性下结论：%r" % (info_off["why"],))

_line8 = mod.summary({"verdict": "skipped", "reason": "无台词", "unscripted": {
    "found": False, "spans": [], "head_spans": [],
    "hallucinated": [{"text": PHANTOM, "span": [7.0, 8.0],
                      "asr_hallucination": {"why": "倒放一字不差", "audible": True}}]}})
if "7.00–8.00s" not in _line8:
    FAIL.append("降级报告项没给出位置，读的人不知道该去听哪一秒：%r" % (_line8,))

# skipped 那一行**只有**报告项：省略它们等于把"查过但没判"说成"什么都没查"
_sk = {"verdict": "skipped", "reason": "无台词", "unscripted": {
    "found": False, "spans": [], "head_spans": [],
    "hallucinated": [{"text": PHANTOM, "span": [7.0, 8.0],
                      "asr_hallucination": {"why": "倒放一字不差" * 90}}]}}
if len(mod.summary(_sk)) <= mod.REASON_LIMIT:
    FAIL.append("用例失效：这条 skipped 行没超长，测不到省略")
if mod.reason(_sk) != mod.summary(_sk):
    FAIL.append("skipped 的行不许省略报告项（那里没有判决句可留）：%r" % (mod.reason(_sk)[-60:],))

# 全是判决项、没有报告项可省 → 宁可超长也不在数字上下刀
_j = {"verdict": "clean", "lines": [{"recall": 0.94, "ok": True}], "tail": {
    "text": PHANTOM, "measured_extra_speech": True, "extra_speech": False,
    "asr_hallucination": {"why": "整窗 RMS 0.1199（-18.4 dBFS）高于可听下限 0.0200，"
                                 "倒放一字不差" * 30}}}
_js = mod.summary(_j)
if len(_js) <= mod.REASON_LIMIT:
    FAIL.append("用例失效：这条判决行没超长")
if mod.reason(_j) != _js:
    FAIL.append("没有报告项可省时 reason 动了判决句：%r" % (mod.reason(_j)[-60:],))

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)
