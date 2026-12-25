# -*- coding: utf-8 -*-
"""2026-12-04 语音内容质检（说话内容 vs 剧本）回归。

实测背景：用户反馈「台词声音和脚本剧本不一样」。排查结论是成片台词与**实际送进
渲染**的剧本 5/5 逐句一致，「不一样」来自工作流里一块显示旧剧本的面板。但排查过程
暴露了一个真缺口：语音侧**全链路没有任何校验** —— 「整句没说 / 说错 / 段尾多说了
话」这三类故障只能靠人耳。``dialogue_qc`` 补的就是这个缺口。

这里钉住五件事：

1. **默认关闭**：``MARQUEE_DIALOGUE_QC`` 默认 0，此时 nodes.py 既不扫、也不写任何
   ``dialogue_qc`` 字段 —— 缺字段 = 未验，绝不能出现「没核对过却写着干净」。
2. **同音字不算错**：相似度一律在拼音音节上算（实测 ``汝与曹贼何异`` 被 whisper 听成
   ``如雨草地才合意``，逐字 0/6、拼音 5/6）。
3. **判决只用有余量的量**：recall（好段 ≥0.833 / 错句 0.000）与段尾人声置信度；
   precision 在好段（最低 0.688）与「多说一半」（0.355）之间没有安全的缝，只进报告。
4. **两道门的预算各算各的**：语音重渲不许把字幕的重试上限撑大，反之亦然；语音重渲
   出来的新片必须重新过字幕扫描。
5. **不可用 = skipped**：模型只从本地加载（``local_files_only=True``），没有模型就是
   「未验」，并且必须出声。

dialogue_qc 顶层只依赖 ``.common``，所以这里用桩包加载，不碰 comfy 环境。
"""
import importlib.machinery
import importlib.util
import os
import sys
import tempfile
import types
from unittest.mock import Mock

PKG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "marquee_director")
TESTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "tests")

FAIL = []
WARNED = []


def _load_module():
    """按文件加载 dialogue_qc，``core.log`` 用桩（只要 warn）。"""
    for name in list(sys.modules):
        if name == "mdstub" or name.startswith("mdstub."):
            del sys.modules[name]
    pkg = types.ModuleType("mdstub")
    pkg.__path__ = [PKG]
    sys.modules["mdstub"] = pkg
    # dialogue_qc 现在只 from .core.log import warn（FPS 早就不问门面要了，
    # 桩里那行 common.FPS = 24 是遗留包袱，删）。桩打在真正住人的那一层。
    core = types.ModuleType("mdstub.core")
    core.__path__ = []
    sys.modules["mdstub.core"] = core
    clog = types.ModuleType("mdstub.core.log")
    clog.warn = lambda fmt, *a, **k: WARNED.append(fmt % a if a else fmt)
    clog.log = lambda fmt, *a, **k: None
    sys.modules["mdstub.core.log"] = clog
    core.log = clog
    name = "mdstub.dialogue_qc"
    ld = importlib.machinery.SourceFileLoader(name,
                                              os.path.join(PKG, "dialogue_qc.py"))
    spec = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1) 模块自身：默认关闭、阈值旋钮、台词抽取
# ---------------------------------------------------------------------------
mod = _load_module()

for _key in ("MARQUEE_DIALOGUE_QC", "MARQUEE_DIALOGUE_QC_RETRIES",
             "MARQUEE_DIALOGUE_QC_MODEL", "MARQUEE_DIALOGUE_QC_RECALL",
             "MARQUEE_DIALOGUE_QC_TAIL_LOGP", "MARQUEE_DIALOGUE_QC_TAIL_BAND",
             "MARQUEE_DIALOGUE_QC_TAIL_S", "MARQUEE_DIALOGUE_QC_EXTRA"):
    os.environ.pop(_key, None)

if mod.mode() != 0:
    FAIL.append("MARQUEE_DIALOGUE_QC 默认必须是 0（关闭），实测 %r" % mod.mode())
if mod.max_retries() != 1:
    FAIL.append("MARQUEE_DIALOGUE_QC_RETRIES 默认应是 1，实测 %r" % mod.max_retries())
os.environ["MARQUEE_DIALOGUE_QC"] = "9"
if mod.mode() != 2:
    FAIL.append("mode() 必须夹到 [0,2]，实测 %r" % mod.mode())
os.environ["MARQUEE_DIALOGUE_QC"] = "junk"
if mod.mode() != 0:
    FAIL.append("mode() 遇到脏值应回落 0，实测 %r" % mod.mode())
os.environ["MARQUEE_DIALOGUE_QC_RETRIES"] = "0"
if mod.max_retries() != 0:
    FAIL.append("max_retries() 应读环境变量")
for _key in ("MARQUEE_DIALOGUE_QC", "MARQUEE_DIALOGUE_QC_RETRIES"):
    os.environ.pop(_key, None)

_PROMPT = """subject_definitions:
<Subject 1> is the man in <Picture 1> (the client, S1).

[Shot 1] At 00:02.900 (S1) <d>[Chinese] 张三，我就问问……总惦记别人老婆，法律上得啥责？</d>
[Shot 2] At 00:06.400 (S2) <d>[Chinese] 汝与曹贼何异？</d>
AFTER THE LAST LINE: no further dialogue.
overall_soundscape: quiet room tone.
[Shot 3] At 00:09.000 (S1) <d>[Chinese] 页脚之后的这句不该算台词</d>
"""
_lines = mod.extract_lines(_PROMPT)
if _lines != [(2.9, "张三，我就问问……总惦记别人老婆，法律上得啥责？"),
              (6.4, "汝与曹贼何异？")]:
    FAIL.append("extract_lines 抽错：%r" % (_lines,))
if mod.extract_lines("no dialogue at all") != []:
    FAIL.append("没有 <d> 的提示词应抽出空列表")
if mod.extract_lines(None) != []:
    FAIL.append("extract_lines(None) 应返回空列表而不是抛")

# 语言标签必须剥掉，否则 [Chinese] 会被当成台词正文参与比对。
if any("[" in text for _s, text in mod.extract_lines(_PROMPT)):
    FAIL.append("台词正文里还留着语言标签")

# ---------------------------------------------------------------------------
# 2) 相似度：拼音音节级，同音字不算错
# ---------------------------------------------------------------------------
try:
    import pypinyin  # noqa: F401
except Exception as exc:                                   # pragma: no cover
    print("SKIP 拼音断言：pypinyin 不可用（%s）" % exc)
else:
    # 实测：whisper-small 把「汝与曹贼何异」听成「如雨草地才合意」——逐字 0/6，
    # 拼音 5/6。这一条如果按汉字比就会把好段判成错句。
    _same = mod.similarity("汝与曹贼何异？", "如雨草地才合意")
    if not _same or _same["recall"] < 0.6:
        FAIL.append("同音字被当成了错句：%r" % (_same,))
    _wrong = mod.similarity("张三，我就问问……总惦记别人老婆，法律上得啥责？",
                            "今天天气不错啊")
    if not _wrong or _wrong["recall"] > 0.2:
        FAIL.append("完全说错的句子 recall 应接近 0：%r" % (_wrong,))
    _extra = mod.similarity("汝与曹贼何异？", "汝与曹贼何异另外我还多说了一大段废话")
    if not _extra or _extra["recall"] < 0.99 or _extra["precision"] >= 0.99:
        FAIL.append("多说一半时 recall 应仍为 1、precision 应明显下降：%r" % (_extra,))
    if mod.similarity("", "随便什么") is not None:
        FAIL.append("剧本为空时 similarity 应返回 None（无从判断）")

# ---------------------------------------------------------------------------
# 3) summary()：只说参与判决的量
# ---------------------------------------------------------------------------
_s = mod.summary({"verdict": "skipped", "reason": "本地没有模型"})
if "未核对" not in _s:
    FAIL.append("skipped 的 summary 必须明说未核对：%r" % _s)
_s = mod.summary({"verdict": "mismatch",
                  "lines": [{"recall": 0.0, "ok": False}],
                  "tail": {"extra_speech": True, "text": "啊"}})
if "recall 0.00" not in _s or "段尾" not in _s:
    FAIL.append("mismatch 的 summary 漏了判决依据：%r" % _s)
if mod.summary(None) != "":
    FAIL.append("summary(None) 应返回空串")

# ---------------------------------------------------------------------------
# 4) 结构契约：只从本地加载模型，判决字段的写入顺序
# ---------------------------------------------------------------------------
_src = open(os.path.join(PKG, "dialogue_qc.py"), encoding="utf-8").read()
if "local_files_only=True" not in _src:
    FAIL.append("模型必须只从本地加载（渲染期间外网不可达，且不该偷偷下载）")
if "precision" in _src.split("def scan(")[-1].split("def summary(")[0]:
    # scan 里允许把 precision 写进报告，但**不允许拿它参与判决** —— 判决只有
    # ``bad = ...`` 那几行，逐行查。
    _scan_body = _src.split("def scan(")[-1].split("def summary(")[0]
    for _line in _scan_body.splitlines():
        _stripped = _line.strip()
        if _stripped.startswith("bad ") and "precision" in _stripped:
            FAIL.append("判决里用了 precision（%r）—— 实测好段与坏例之间没有安全的缝"
                        % _stripped)

nodes_src = open(os.path.join(PKG, "nodes.py"), encoding="utf-8").read()
if "from . import dialogue_qc" not in nodes_src:
    FAIL.append("nodes.py 没有 import dialogue_qc")
if '**({"dialogue_qc": _dlg_stamp} if _dlg_stamp else {})' not in nodes_src:
    FAIL.append("语音判决没有写进 manifest 记录")
# exhausted 必须写在 stamp 之后：同一段既 mismatch 又用尽预算时，exhausted 要赢。
_stamp_at = nodes_src.find('**({"dialogue_qc": _dlg_stamp} if _dlg_stamp else {})')
_exh_at = nodes_src.find('**({"dialogue_qc": "exhausted"} if _dlg_exhausted else {})')
if _stamp_at < 0 or _exh_at < 0 or _exh_at < _stamp_at:
    FAIL.append("dialogue_qc=exhausted 必须写在判决字段之后，否则会被 mismatch 盖掉")
if 'or (_dlg_flag == "exhausted" and _dlg_mode == 2)' not in nodes_src:
    FAIL.append("上次语音质检用尽的段没有被禁止静默复用")

# ---------------------------------------------------------------------------
# 5) 运行时：默认关闭 → 不扫、不写字段
# ---------------------------------------------------------------------------
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)
flow = importlib.import_module("test_director_flow_v21")


def _run(dlg, subtitle=None, records=None, resume=False, cached=False,
         logs=None):
    """跑一次 H3RenderSegmentNode.execute，返回 (记录, 命名空间, 日志)。"""
    logs = [] if logs is None else logs
    with tempfile.TemporaryDirectory() as root:
        sess = flow._Session(root, records if records is not None else [])
        if cached:
            sess.cached = Mock(return_value=True)
        ns = flow._node_namespace(sess)
        ns["video_io"].load_clip = Mock(return_value=(object(), None))
        ns["dialogue_qc"] = dlg
        if subtitle is not None:
            ns["subtitle_qc"] = subtitle
        ns["_QC_SKIP_STATE"] = {"warned": False}
        ns["_DIALOGUE_QC_STATE"] = {"warned": False}
        ns["log"] = lambda fmt, *a, **k: logs.append(fmt % a if a else fmt)
        out = ns["H3RenderSegmentNode"].execute(
            flow._settings(), resume, "prompt", 8.0, 1.625, 0, 0,
            chain_state={"sess_obj": sess, "index": -1, "key": None,
                         "anchor": None, "segments": []})
        return out[1]["segments"][0], ns, logs


def _dlg(mode=0, verdicts=(), available=True, retries=1):
    """语音质检桩：verdicts 依次返回，用尽后重复最后一个。

    ``seconds`` 是**画面时钟**的段尾窗（第 7 轮：AAC 样本数比画面晚 38ms，
    核对错窗），桩必须接得住这个关键字参数 —— 接不住就是 ``TypeError`` 被
    nodes.py 的 ``except`` 吞成 skipped，看起来像"没扫"，其实是桩自己坏了。
    """
    seq = list(verdicts) or ["skipped"]
    calls = []

    def _scan(path, prompt, seconds=None, head_s=None):
        calls.append(seconds)
        return {"verdict": seq.pop(0) if len(seq) > 1 else seq[0],
                "reason": "stub", "lines": [], "tail": None, "path": path,
                "heard": ""}

    return types.SimpleNamespace(
        mode=lambda: mode, max_retries=lambda: retries,
        available=lambda: available,
        unavailable_reason=lambda: "stub 不可用",
        scan=Mock(side_effect=_scan),
        seconds_calls=calls,
        summary=lambda report: "%s（stub）" % (report or {}).get("verdict", "?"),
        # nodes.py 写 manifest 用的是 ``reason``（2026-12-13 起），桩里两个都得在，
        # 且口径一致 —— 这个文件断言的正是 ``dialogue_qc_reason`` 那一行。
        reason=lambda report: "%s（stub）" % (report or {}).get("verdict", "?"))


def _sub(hits=(), attempts=0):
    return types.SimpleNamespace(
        max_attempts=lambda: attempts, available=lambda: True,
        scan=Mock(return_value=list(hits)),
        retry_variant=lambda n: "RENDER NOTE (retry %d)" % n if 1 <= n <= 3 else "",
        # 2026-12-24 的分诊判据（烧的字是不是本段台词）走**真**函数：纯字符串比对，
        # 桩掉它 nodes.py 那条 dialogue_copy 分支在本套件里就永远是死代码。
        dialogue_copy=flow._subtitle_qc_mod.dialogue_copy)


# 5a) 默认关闭：不扫、不写字段、不重渲
_d = _dlg(mode=0)
_rec, _ns, _logs = _run(_d)
if _d.scan.call_count:
    FAIL.append("mode 0 竟然扫了 %d 次 —— 默认必须完全不碰语音质检" % _d.scan.call_count)
if "dialogue_qc" in _rec:
    FAIL.append("mode 0 往记录里写了 dialogue_qc=%r —— 没核对过就不该有判决"
                % _rec.get("dialogue_qc"))
if _ns["render_segment"].call_count != 1:
    FAIL.append("mode 0 不该触发重渲")

# 5b) mode 1：只报告，不重渲
_d = _dlg(mode=1, verdicts=["mismatch"])
_rec, _ns, _logs = _run(_d)
if _ns["render_segment"].call_count != 1:
    FAIL.append("mode 1 只该报告，却重渲了 %d 次"
                % _ns["render_segment"].call_count)
if _rec.get("dialogue_qc") != "mismatch":
    FAIL.append("mode 1 的判决没写进记录：%r" % _rec.get("dialogue_qc"))
if not _rec.get("dialogue_qc_reason"):
    FAIL.append("不干净时没留证据（dialogue_qc_reason），人工复核得重跑 ASR")
if not any("语音内容质检" in line for line in _logs):
    FAIL.append("mode 1 判决不过却没有日志 —— 只报告的模式必须出声")

# 5c) mode 2：第一次不一致 → 换种子重渲 → 第二次干净
_d = _dlg(mode=2, verdicts=["mismatch", "clean"], retries=1)
_rec, _ns, _logs = _run(_d)
if _ns["render_segment"].call_count != 2:
    FAIL.append("mode 2 应在不一致后重渲一次，实测渲染 %d 次"
                % _ns["render_segment"].call_count)
if _rec.get("dialogue_qc") != "clean":
    FAIL.append("重渲后干净的判决没写进记录：%r" % _rec.get("dialogue_qc"))
if not _rec.get("seed_qc"):
    FAIL.append("语音质检换过种子却没打 seed_qc —— 续渲会按旧种子重抽")
if _d.scan.call_count != 2:
    FAIL.append("每次渲染后都该扫一次，实测 %d 次" % _d.scan.call_count)

# 5c') 段尾窗用的是**画面**时钟（第 7 轮）：网格帧数/FPS，不是用户填的名义秒数，
#      也不是 AAC 解码出来的样本数（实测 seg_01 画面 12.250s vs 音频 12.288s）。
_picture = _rec.get("length")
if _picture and any(s is not None and abs(s - _picture / 24.0) > 1e-9
                    for s in _d.seconds_calls):
    FAIL.append("段尾窗不等于 帧数/FPS：%r vs 帧数 %r —— 又用回容器时钟了"
                % (_d.seconds_calls, _picture))
if _picture and _picture / 24.0 != 8.0 and 8.0 in _d.seconds_calls:
    FAIL.append("段尾窗落回名义 8.0s，而这段的画面是 %.3fs" % (_picture / 24.0))

# 5d) mode 2：一直不一致 → 用尽 → exhausted（且不无限重渲）
_d = _dlg(mode=2, verdicts=["mismatch"], retries=1)
_rec, _ns, _logs = _run(_d)
if _ns["render_segment"].call_count != 2:
    FAIL.append("预算 1 次却渲染了 %d 次" % _ns["render_segment"].call_count)
if _rec.get("dialogue_qc") != "exhausted":
    FAIL.append("用尽后应记 exhausted，实测 %r" % _rec.get("dialogue_qc"))
if not any("dialogue_qc=exhausted" in line for line in _logs):
    FAIL.append("用尽时没有出声")

# 5e) 预算各算各的：字幕 1 次 + 语音 1 次，两边都坏 → 只渲 2 次，两边都 exhausted
_d = _dlg(mode=2, verdicts=["mismatch"], retries=1)
_s = _sub(hits=[{"t": 1.0, "text": "烧字", "conf": 0.9}], attempts=1)
_rec, _ns, _logs = _run(_d, subtitle=_s)
if _ns["render_segment"].call_count != 2:
    FAIL.append("两道门各 1 次预算，渲染应停在 2 次，实测 %d 次"
                % _ns["render_segment"].call_count)
if _rec.get("subtitle_qc") != "exhausted" or _rec.get("dialogue_qc") != "exhausted":
    FAIL.append("两边都该记 exhausted：subtitle=%r dialogue=%r"
                % (_rec.get("subtitle_qc"), _rec.get("dialogue_qc")))

# 5f) 语音重渲不许撑大字幕预算：语音坏、字幕好 → 字幕扫描次数 = 渲染次数
_d = _dlg(mode=2, verdicts=["mismatch", "mismatch", "clean"], retries=2)
_s = _sub(hits=(), attempts=1)
_rec, _ns, _logs = _run(_d, subtitle=_s)
if _ns["render_segment"].call_count != 3:
    FAIL.append("语音预算 2 次应渲 3 次，实测 %d 次" % _ns["render_segment"].call_count)
if _s.scan.call_count != 3:
    FAIL.append("语音重渲出来的新片必须重新过字幕扫描（实测扫 %d 次 / 渲 %d 次）"
                % (_s.scan.call_count, _ns["render_segment"].call_count))
if _rec.get("subtitle_qc") == "exhausted":
    FAIL.append("字幕一次都没坏，却被记成 exhausted")

# 5g) 台词抽取用的是**原提示词**（重试追加的禁令只作用于渲染调用）
_d = _dlg(mode=2, verdicts=["clean"], retries=1)
_s = _sub(hits=[{"t": 1.0, "text": "烧字", "conf": 0.9}], attempts=1)
_rec, _ns, _logs = _run(_d, subtitle=_s)
if _d.scan.call_count != 2:
    FAIL.append("字幕重渲后也该扫一次语音，实测 %d 次" % _d.scan.call_count)
for _call in _d.scan.call_args_list:
    if "RENDER NOTE" in (_call.args[1] if len(_call.args) > 1 else ""):
        FAIL.append("语音质检用了带重试禁令的提示词 —— 台词抽取会被污染")
        break

# 5h) 不可用：明写 skipped + 出声，且整条链只出一次
_d = _dlg(mode=1, available=False)
_rec, _ns, _logs = _run(_d)
if _rec.get("dialogue_qc") != "skipped":
    FAIL.append("模型不可用时必须记 skipped（不是干净）：%r" % _rec.get("dialogue_qc"))
if not any("语音内容质检不可用" in line for line in _logs):
    FAIL.append("不可用时没有出声")
_before = len([l for l in _logs if "语音内容质检不可用" in l])
_rec2, _ns2, _logs2 = _run(_dlg(mode=1, available=False))
_after = len([l for l in _logs2 if "语音内容质检不可用" in l])
if _after != _before:
    FAIL.append("告警每段都刷一遍（%d → %d），会盖掉真正的日志" % (_before, _after))

# ---------------------------------------------------------------------------
# 6) 缓存命中：已判 clean 的不重复扫；没判决的补扫；mode 2 扫出不一致就拒收
# ---------------------------------------------------------------------------
_judged = [flow._record(0, 0)]
_judged[0]["dialogue_qc"] = "clean"
_d = _dlg(mode=1, verdicts=["clean"])
_rec, _ns, _logs = _run(_d, records=_judged, resume=True, cached=True)
if _d.scan.call_count:
    FAIL.append("已标 clean 的缓存段又扫了一遍（%d 次）—— 补扫该是一次性的"
                % _d.scan.call_count)
if _ns["render_segment"].call_count:
    FAIL.append("标过 clean 的段被无端重渲")

_d = _dlg(mode=1, verdicts=["clean"])
_rec, _ns, _logs = _run(_d, records=[flow._record(0, 0)], resume=True, cached=True)
if _d.scan.call_count != 1:
    FAIL.append("没判决的缓存段应补扫一次，实测 %d 次" % _d.scan.call_count)
if _rec.get("dialogue_qc") != "clean":
    FAIL.append("补扫干净的缓存段没补标 clean：%r" % _rec.get("dialogue_qc"))
if _ns["render_segment"].call_count:
    FAIL.append("补扫干净的段不该重渲（白烧显卡）")

_d = _dlg(mode=2, verdicts=["mismatch"], retries=0)
_rec, _ns, _logs = _run(_d, records=[flow._record(0, 0)], resume=True, cached=True)
if not _ns["render_segment"].call_count:
    FAIL.append("mode 2 扫出不一致却没重渲 —— 错台词照样进成片")
if not any("拒绝复用" in line for line in _logs):
    FAIL.append("拒收缓存段时没有出声")

# 上次用尽仍不一致的段：mode 2 必须强制重渲，不许静默复用
_exhausted_rec = flow._record(0, 0)
_exhausted_rec["dialogue_qc"] = "exhausted"
_d = _dlg(mode=2, verdicts=["clean"], retries=1)
_rec, _ns, _logs = _run(_d, records=[_exhausted_rec], resume=True, cached=True)
if not _ns["render_segment"].call_count:
    FAIL.append("上次语音质检用尽的段被静默复用了")

# ---------------------------------------------------------------------------
# 7) 段尾判据：剧本自己要求的笑声不算「多说了一句台词」
# ---------------------------------------------------------------------------
# ★ 2026-12-04 实测误报：seg_04 的提示词写着 "cracking into laughter"，段尾
# 1.625 s 里的「哈哈哈哈」被 whisper 以 logprob -0.43 / 语音带 51.2% 听出来 ——
# 两个判据都稳稳过线。判成 mismatch 的话，mode 2 会拿 7-13 分钟显卡去重渲一段
# 完全符合剧本的片子。
for _raw, _want in (("哈哈哈哈", ""), ("我看你", "我看你"), ("哈哈好啊", "好"),
                    ("", ""), ("啊", ""), ("！！！", "")):
    if mod.lexical_tail(_raw) != _want:
        FAIL.append("lexical_tail(%r) 期望 %r 实得 %r"
                    % (_raw, _want, mod.lexical_tail(_raw)))

_tail_cases = [
    # (文本, logprob, 语音带, 剧本 recall, 期望 extra, 说明)
    ("哈哈哈哈", -0.43, 0.512, 0.0, False, "★ 剧本要求的笑声，不该判"),
    ("我看你", -0.30, 0.60, 0.0, True, "置信 + 语音带 + 台词音节 → 判"),
    ("我看你", -2.96, 0.027, 0.0, False, "配乐幻觉：置信度与语音带都不够"),
    ("我看你", -0.30, 0.10, 0.0, False, "语音带不够"),
    ("好", -0.30, 0.60, 0.0, False, "只多一个音节：宁可不判，也不烧显卡"),
    ("张三我就问问", -0.30, 0.60, 0.9, False, "段尾说的是剧本里本来就有的台词"),
    ("我看你", float("nan"), 0.60, 0.0, False, "置信度测不出来 → 不判"),
    ("", -0.30, 0.60, 0.0, False, "空文本 → 不判"),
]
for _text, _lp, _band, _recall, _want, _why in _tail_cases:
    _extra, _lex = mod.tail_extra_speech(_text, _lp, _band, _recall, -1.0, 0.30)
    if _extra is not _want:
        FAIL.append("%s：%r → extra=%r（lexical=%r）" % (_why, _text, _extra, _lex))

print("FAIL:", FAIL if FAIL else "无 —— 全部通过")
sys.exit(1 if FAIL else 0)