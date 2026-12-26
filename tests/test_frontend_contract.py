# -*- coding: utf-8 -*-
"""前后端契约闸门：``web/js/h3_director.js`` 读的后端键，必须真的存在。

为什么要这么一道闸（第 4 步的教训，2026-12-04）
------------------------------------------------
面板和路由是**两个语言、两份真相**：后端改个键名，Python 侧的测试全绿，
浏览器里那块 UI 静默少一栏 —— 没有任何工具会报错，因为 JS 读不存在的键
只会得到 ``undefined``。第 4 步清出来的三类问题全是这个形状：

  * ``seg.fields`` 被读了 4 次，而 ``_pack_preview`` **从来没有**这个键
    → 时间线的"分镜提示词"整排不渲染（用户报的「不见了」）；
  * ``pack.project`` / ``pack.mode`` 恒为 undefined，真正的值住在 ``pack.header`` 里；
  * JS 拿 ``/会话目录不存在/`` 去匹配后端的**中文提示**，措辞一改，
    「断点渲染」就把"这会话还没渲过"误判成"读状态失败"并拒绝清空进度；
  * JS 等 ``state === "cancelled"``，后端从来没发过这个词 —— 而"用户点了取消"
    这件事后端其实一直分得出来（``messages`` 里的 ``execution_interrupted``），
    只是没往 ``state`` 上映射，于是主动停止被报成「渲染失败」。

所以这里钉七件事：
  ① 后端 payload 里**确实**有 JS 读的那些键（真跑一次 ``_pack_preview``）；
  ② 已经清掉的死读法不许长回来（按"代码行"扫，注释里提到没关系）；
  ③ 两边共享的字面量（错误码、LoadImage 控件名）逐字相同，且控件名在
     ComfyUI 里真有依据；
  ④ 面板 DOM 控件的 ``h3_director`` 前缀约定两头都成立（后端不许占这个前缀，
     自家面板控件不许改出这个前缀）；
  ⑤ 致命判定只认机器码：``H3_FATAL_ISSUE_RE`` 那条中文子串正则已随 ``issues``
     结构化一起退役，这里保证它不许回来、每个致命码在生产点就带着、面板真的读 fatal。
  ⑥ ``phase`` 事件的段号是可选的（后端不带 extra 的相位很多），面板不许裸拼
     ``d.index`` —— 拼出来就是状态栏一路写「第 undefined/undefined 段」（第 6 轮 N4）。
  ⑦ 「排上队了」要看 ``app.queueItems`` 有没有变长，不能只看 ``queuePrompt()`` 的
     返回值 —— 新版前端的队列泵忙时是**先入队再返回 false**，把它当拒绝会让渲染中
     的四颗按钮集体报假错，顺带把时间线的小马按停（第 8 轮用户报的两条症状）。

跑法（不需要 ComfyUI 跑起来，纯离线）：
    <ComfyUI>/python_embeded/python.exe tests/test_frontend_contract.py
"""
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "marquee_director")
COMFY_ROOT = os.path.dirname(os.path.dirname(ROOT))
for _p in (COMFY_ROOT, ROOT, PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

JS_PATH = os.path.join(ROOT, "web", "js", "h3_director.js")
NODES_PY = os.path.join(COMFY_ROOT, "nodes.py")

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


from _frontend_source import read_frontend_js
JS = read_frontend_js(ROOT)

# 注释行（``// x`` / ``/* x`` / JSDoc 的 `` * x``）。本文件的断言针对**代码**：
# 上面那些教训恰恰是写在注释里的，按原文匹配会把"解释为什么删掉"当成"还在读"。
CODE_LINES = "\n".join(
    ln for ln in JS.splitlines()
    if not re.match(r"^\s*(//|/\*|\*)", ln))


def code_has(needle, msg):
    check(needle not in CODE_LINES, msg)


# ---------------------------------------------------------------------------
# ① 后端真的下发 JS 读的那些键
# ---------------------------------------------------------------------------
# 最小可解析的英文单版 PACK（一段、六字段齐、段头写死时长）。
PACK = "\n".join([
    "==========================================================",
    "MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包",
    "Project / 项目         : 契约回归",
    "Mode / 模式            : Ref2VA (full reference)",
    "Total duration / 总时长 : 00:08.000",
    "Segments / 段数        : 1",
    "Aspect / 画幅          : 16:9",
    "Music / 配乐           : N/A",
    "",
    "==========================================================",
    "ENGLISH VERSION / 英文版",
    "==========================================================",
    "",
    "########## S01 / 8.000s / EN ##########",
    "",
    "subject_definitions:",
    "<Subject 1> (S1): a woman in a grey coat, <Picture 1>.",
    "",
    "summary:",
    "[reference generation] She walks to the gate.",
    "",
    "retention_analysis:",
    "<Subject 1> keeps the cloak from S01.",
    "",
    "detailed_description:",
    "[Shot 1] At 00:00.000, medium tracking shot, <Subject 1> walks to the gate.",
    "",
    "overall_soundscape:",
    "Boots on packed snow, low wind.",
    "",
    "non_diegetic_music:",
    "N/A",
    "",
    "END OF PACK / 文件结束",
])


def test_preview_payload_matches_reads():
    from marquee_director import routes as R
    res = R._pack_preview(PACK, "契约回归")
    check(res.get("ok") is True, "_pack_preview 没跑通：夹具或后端坏了")
    segs = res.get("segments") or []
    check(bool(segs), "最小 PACK 一个段都没解析出来（夹具坏了，不是契约问题）")

    # 顶层：JS 读的 header / session_name / issues / has_* / segments 必须在。
    # ★ 这份名单**不包含** pack_text / primary_lang —— 它们以前列在这里，是误记：
    #   JS 里的 ``pack_text`` 是 H3PromptPackParser 的**输入端口名**
    #   （h3_director.js:7138 ``upstream(parser, "pack_text")``），不是响应键；
    #   ``primary_lang`` 面板一次都没读过。两者现在都住在响应的 ``debug`` 子树里。
    #   完整的双向核对（发没发、谁在读、有没有越界读 debug）在
    #   ``tests/test_api_contract.py`` + ``marquee_director/contracts/api.py``。
    for key in ("header", "segments", "session_name", "issues", "has_en", "has_zh"):
        check(key in res, "pack_preview 顶层没有 %s —— 面板在读一个不存在的键" % key)
    for key in ("pack_text", "primary_lang"):
        check(key not in res,
              "pack_preview 顶层又平铺了诊断键 %s —— 它该在 debug 里，面板读了 debug "
              "就等于把'给人看的'变成契约" % key)
        check(key in (res.get("debug") or {}),
              "%s 不在 debug 里了：curl 排查时它是最有用的一项" % key)
    # 顶层**不该**有平铺的 project / mode（它们住在 header 里）。
    # 这条不是洁癖：JS 曾经写 `pack.project` 当第二顺位兜底，恒 undefined，
    # 于是 header 里明明有片名，标题仍显示"未命名项目"。
    for key in ("project", "mode"):
        check(key not in res,
              "pack_preview 顶层出现了平铺的 %s —— 若真要加，得同时把 JS 的"
              "兜底顺序写清楚，别留两个真相" % key)
    check(res["header"].get("project") == "契约回归",
          "header.project 没解析出片名，面板标题会退回「未命名项目」")

    for seg in segs:
        check("fields" not in seg,
              "段里又出现了 fields 键 —— 要么后端加了新契约（那就得同步 JS 的读法），"
              "要么是把那个死读法复活了")
        for key in ("full_fields", "prompt"):
            check(key in seg, "段里没有 %s，而 segBrief/segAllText 靠它" % key)


def test_unified_session_name_finds_disk_session():
    """面板展示名（<剧本名>_vN，可能带副标题）必须能找回已渲段。

    时间线取视频 URL 走 ``/h3/session?name=<sessionName()>``；面板从 ①-A 源 PACK
    算出来的剧本名常带「（副标题）」，而 ①-B 上游的英译节点改写后才落盘，剧本名
    短一截。以前 ``_find_session`` 只试原名 → SESSION_NOT_FOUND → 时间线永远
    空白、已渲视频一张都不回填。
    """
    from marquee_director import routes as R

    tmp = tempfile.mkdtemp(prefix="h3_unified_name_")
    script = os.path.join(tmp, "曹贼的性价比")
    v6 = os.path.join(script, "v6")
    v5 = os.path.join(script, "v5")
    os.makedirs(v6)
    os.makedirs(v5)
    with open(os.path.join(v6, "seg_01.mp4"), "wb") as fh:
        fh.write(b"x")
    with open(os.path.join(v5, "seg_01.mp4"), "wb") as fh:
        fh.write(b"x")
    # 让 v6 明确是新的一版（同秒创建的目录 mtime 可能倒着来）
    os.utime(v5, (time.time() - 100, time.time() - 100))
    orig = R._session_dirs
    try:
        R._session_dirs = lambda: [tmp]
        shown = "曹贼的性价比_影视级运镜_连续衔接版_v1"
        check(R._find_session(shown) == v6,
              "带副标题的展示名找不到最新会话目录 —— 时间线视频不会回填")
        out = R._session_state(shown, 1)
        check(out.get("ok") is True and out.get("disk_count") == 1,
              "展示名查 /h3/session 拿不到已渲段")
        check(R._find_session("曹贼的性价比_v5") == v5,
              "精确版本名 v5 被当成最新一版 —— 旧版视频会张冠李戴")
        check(R._find_session("../..") is None,
              "补候选后目录穿越参数仍能命中目录 —— 安全边界被打破")
    finally:
        R._session_dirs = orig


def test_timeline_render_state_contract():
    """render() 短路不能钉死坏状态，几何归位不许清空状态栏文案。"""
    body = _function_body("function render(force)")
    check(body is not None, "找不到 timeline 的 render(force)")
    if body:
        i = body.find("renderInner();")
        j = body.find("_lastRenderSig = sig")
        check(i >= 0 and j >= i,
              "render() 在 renderInner() 成功前就记签名：一次异常会让时间线永久停更")
    pony = _function_body("function setPony(running, text)")
    check(pony is not None, "找不到 setPony(running, text)")
    if pony:
        check("text !== undefined" in pony,
              "setPony(false) 的无文字归位又把状态栏清空了 —— 时间线看着像没联动")


def test_session_state_error_code():
    """``/h3/session`` 的"没有这个会话"必须能被代码判定，而不是靠中文正则。"""
    from marquee_director import routes as R
    tmp = tempfile.mkdtemp(prefix="h3_contract_")
    orig = R._session_dirs
    try:
        R._session_dirs = lambda: []          # 保证查不到任何会话
        out = R._session_state("根本不存在_的会话名")
    finally:
        R._session_dirs = orig
    check(out.get("ok") is False, "不存在的会话应返回 ok=False")
    check(out.get("error_code") == R.SESSION_NOT_FOUND,
          "_session_state 没带 error_code=%r，面板只能正则匹配中文措辞"
          % R.SESSION_NOT_FOUND)
    check('error_code' in out and out["error_code"] in JS,
          "error_code 的值在 JS 里找不到对应字面量")


# ---------------------------------------------------------------------------
# ② 清掉的死读法不许长回来
# ---------------------------------------------------------------------------
def test_dead_reads_stay_dead():
    code_has("seg.fields", "JS 里重新出现了 seg.fields 读取（后端从不发这个键）")
    code_has("pack.project", "JS 又读平铺的 pack.project —— 它在 pack.header.project")
    code_has("pack.mode", "JS 又读平铺的 pack.mode —— 它在 pack.header.mode")
    code_has('state === "cancelled"',
             "JS 又等 state === \"cancelled\"：后端任何路径都不发这个词，"
             "取消走的是 interrupted（routes.history_state）")
    # 位置式控件读写：一旦出现在代码行里就是"猜第一个控件"，而猜错的代价是
    # 把工作流存档写坏（详见 h3LoadImageWidget 的注释）。
    code_has("widgets[0]", "JS 里出现了按位置取 widget（widgets[0]）")
    code_has("|| ws[0]", "JS 里出现了按位置兜底取 widget（|| ws[0]）")
    # h3WritePackSource 只许写它认定的那一个控件。用函数体切片查，别全局查
    # forEach —— 面板里合法遍历控件的地方多得很。
    body = _function_body("function h3WritePackSource")
    check(body is not None, "找不到 h3WritePackSource")
    if body:
        check("forEach" not in body,
              "h3WritePackSource 又回到遍历全部控件写：那里的 w.callback(text, …) 对"
              "非文本控件也会调用，等于把整份 PACK 塞进别人的值里")
        check("hit.widget" in body,
              "h3WritePackSource 不再写 h3PackTextSource() 认定的那个控件 —— "
              "读写必须同一个口径")


def _function_body(header, text=None):
    """从 ``header`` 起截到与之配对的右花括号（按花括号计数，不解析字符串）。

    够用就行：这几个函数体里没有裸花括号字符串，真要更精细就该上 JS 解析器，
    而本仓库没有 JS 工具链（见 04-test-baseline.md）。
    """
    src = text if text is not None else CODE_LINES
    i = src.find(header)
    if i < 0:
        return None
    j = src.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[j:k + 1]
    return None


# ---------------------------------------------------------------------------
# ③ 两边共享的字面量
# ---------------------------------------------------------------------------
def test_shared_literals_agree():
    from marquee_director import routes as R
    m = re.search(r'^(?:export\s+)?const SESSION_NOT_FOUND\s*=\s*"([^"]+)"', JS, re.M)
    check(m is not None, 'JS 里找不到 const SESSION_NOT_FOUND = "…"')
    if m:
        check(m.group(1) == R.SESSION_NOT_FOUND,
              "错误码两边不一致：JS=%r routes=%r —— 面板会把"
              "「还没渲过」当成「读状态失败」" % (m.group(1), R.SESSION_NOT_FOUND))
    # 面板按代码判会话不存在，就不该再留中文正则兜底（留一份就有人继续加措辞）。
    check("会话目录不存在" not in CODE_LINES,
          "JS 里仍有拿「会话目录不存在」做匹配的分支：那是后端给人看的文案，"
          "不是契约（用 data.error_code === SESSION_NOT_FOUND）")

    names = re.search(r"const H3_FILE_WIDGET_NAMES\s*=\s*\[([^\]]*)\]", JS)
    check(names is not None, "JS 里找不到 H3_FILE_WIDGET_NAMES")
    if names:
        listed = re.findall(r'"([^"]+)"', names.group(1))
        check(bool(listed), "H3_FILE_WIDGET_NAMES 是空表：h3LoadImageWidget 永远返回 null")
        src = _read(NODES_PY)
        for n in listed:
            hit = re.search(r'"%s"\s*:\s*\(\s*sorted\(\s*files' % re.escape(n), src)
            check(hit is not None,
                  "H3_FILE_WIDGET_NAMES 里的 %r 在 ComfyUI nodes.py 里不是"
                  "「(sorted(files), …)」式的上传控件名 —— 按名字写会写空" % n)


# ---------------------------------------------------------------------------
# ④ 面板 DOM 控件的"自家名字"约定
# ---------------------------------------------------------------------------
# _h3TextBoxOf() 靠 `name.indexOf("h3_director") === 0` 跳过**我们自己挂的**面板
# 控件（H3 系节点都挂着面板，面板里也有 textarea —— 是分镜提示词编辑器）。
# 这个前缀约定两头都会静默坏：
#   · 后端哪天声明一个名字以 h3_director 开头的输入/控件 → 它被当成"自家面板"
#     跳过，PACK 源永远找不到（表现：编辑器说"没接文本框"）；
#   · 前端把面板控件改名成不以 h3_director 开头 → 认不出自家面板，于是
#     **写 PACK 时写进分镜编辑器那个 textarea**（比读错更坏：污染用户正在编的那段）。
def test_panel_widget_prefix_holds():
    for fn in sorted(os.listdir(PKG)):
        if not fn.endswith(".py"):
            continue
        src = _read(os.path.join(PKG, fn))
        stolen = re.findall(r"""(?:"|')(h3_director[^"']*)["']\s*:
                                 |Input\(\s*(?:"|')(h3_director[^"']*)""",
                           src, re.X)
        flat = [a or b for a, b in stolen]
        check(not flat,
              "%s 声明了以 h3_director 开头的控件/输入名 %s —— 会被 JS 的自家面板"
              "判定跳过" % (fn, flat))
    dom_names = re.findall(r'addDOMWidget\(\s*"([^"]+)"', JS)
    check(len(dom_names) >= 2,
          "只找到 %d 个 addDOMWidget 名字，JS 结构是不是被动过了" % len(dom_names))
    for n in dom_names:
        check(n.startswith("h3_director"),
              "自家面板控件改名成 %r 了：_h3TextBoxOf 认不出它，PACK 会被写进"
              "分镜编辑器的 textarea" % n)


# ---------------------------------------------------------------------------
# ⑤ 致命判定走机器码，不走中文措辞（2026-12-04 步骤 5 落地）
# ---------------------------------------------------------------------------
# 这一节原本是 ``FATAL_COUPLING`` 那张表：把三条中文措辞逐条钉在**生产语句**上，
# 因为面板用 ``H3_FATAL_ISSUE_RE`` 拿子串认"这段废了"。它的 docstring 自己写着
# "真正的解法是把 issues 结构化（{code, text}）……在那之前，这条闸门至少保证改措辞
# 的人会变红"。步骤 5 把那个解法落地了（``prompt_pack.Issue`` +
# ``routes._pack_preview`` 的 ``as_issue_payload``），于是正则和那张表一起退役。
#
# 留下的三件事，每一件都比原来那条松闸门强：
#   1) ``H3_FATAL_ISSUE_RE`` 不许回来 —— 面板再按文案猜严重级别就是静默失效的老路；
#   2) 每个致命码在**生产点**就得带上（``issue(..., code="x", fatal=True)``），
#      不在下发前补标：漏标的表现正是"坏了但不标红"；
#   3) 面板必须真的读 ``fatal``，否则它只能继续猜文案。


def test_fatal_issues_are_coded():
    from marquee_director.prompt_pack import FATAL_CODES

    # ★ 按代码行扫（本文件的既定口径，见 CODE_LINES 上面那段注释）：
    #   js:7042 的注释里留着"这里曾有 H3_FATAL_ISSUE_RE"的退役说明，那是**文档**。
    check("H3_FATAL_ISSUE_RE" not in CODE_LINES,
          "JS 代码里又出现了 H3_FATAL_ISSUE_RE —— 判红必须看 issues[].fatal/code")
    check(re.search(r"\.\s*fatal\b", CODE_LINES) is not None,
          "面板没读 issues[*].fatal —— 那它一定还在用中文文案猜严重级别")
    check(re.search(r"\bitem\.code\b|it\.code\b|\.code\b", CODE_LINES) is not None,
          "面板没读 issues[*].code，机器码白下发")

    producers = _read(os.path.join(PKG, "prompt_pack.py")) + \
        _read(os.path.join(PKG, "routes.py"))
    for code in FATAL_CODES:
        check(('code="%s"' % code) in producers,
              "致命码 %s 没有任何生产点带它（issue(..., code=%r)）—— "
              "要么生产点被改了，要么这个码该从 FATAL_CODES 删掉" % (code, code))



def test_severity_tiers_render():
    """①-C 头部三档（红=有阻断 / 黄=只有注意 / 绿=通过）+ 类名必须有样式。

    ★ 2026-12-04 步骤 6 的浏览器实测抓出来的两处：
      1. 头部写的是 ``issues.length ? is-bad`` —— 一条"面板显示源文"的纯提醒
         也顶红字，而 ①-A 那边早已按 ``fatal`` 判红，同一个问题两个版块
         一个红一个绿；实测一份缺 detailed_description 的稿子（1 阻断 + 4 提醒）
         头部显示的是笼统的"6 项注意"，阻断被这个词压平。
      2. ``"is-warn"`` 在 js:8125 用了好几轮，CSS 里**从来没有**这条规则 ——
         表现是"已改 N 段"一直和中性灰分不出来。类名写了没样式，等于没写。
    """
    body = _function_body("function buildScriptQcPanel")
    check(body is not None, "找不到 buildScriptQcPanel —— ①-C 版块被改名或删掉了")
    if body:
        check(re.search(r"\.fatal\)?\s*\.length|filter\(\s*\(?\w*\)?\s*=>\s*\w+\.fatal\s*\)", body)
              is not None,
              "①-C 头部没有按 issues[*].fatal 计数 —— 它又会拿 issues.length 判红了")
        check(re.search(r"issues\.length\s*\?\s*\"is-bad\"", body) is None,
              "①-C 头部退回「有条目就红」：只有提醒的稿子也会标成阻断")

    kinds = set()
    for m in re.finditer(r'"h3d-tag\b', CODE_LINES):
        kinds |= set(re.findall(r"is-[a-z]+",
                                CODE_LINES[m.start():m.start() + 240].split(";")[0]))
    check(kinds, "JS 里没有 h3d-tag 的三档类名，这条闸门无事可查")
    for kind in sorted(kinds):
        check(re.search(r"[^\n{}]*h3d-tag[^\n{}]*\.%s\b" % re.escape(kind), JS)
              is not None,
              "面板给 h3d-tag 赋了 .%s，但 CSS 里没有这条规则 —— "
              "灰到底的类名等于没分级（样式在文件开头的 CSS 块里加）" % kind)


def test_phase_status_never_invents_a_segment_number():
    """⑥（第 6 轮 N4）``phase`` 事件的段号是**可选**的，面板不许裸拼它。

    后端 ``set_phase(node_id, label)`` 多数调用点不带 ``index``/``total``（导演只在
    每段那一次带），而 4 秒一次的心跳会把同一个相位反复重播（``routes.py`` 的
    ``_heartbeat_sweep``）。以前分支里无条件写 ``"第 " + d.index + "/" + d.total``，
    于是「解析剧本 / 加载视频」「拼接导出」这两段——拼接动辄几分钟——状态栏一路写
    「第 undefined/undefined 段」。闸门要求：读 ``d.index`` 之前必须有 null 判定，
    或者退回本次运行已经记住的 ``activeIndex``。
    """
    i = CODE_LINES.find('d.event === "phase"')
    check(i >= 0, "找不到 phase 事件分支 —— WS 处理函数被改了？")
    if i < 0:
        return
    nxt = CODE_LINES.find('d.event ===', i + 10)
    body = CODE_LINES[i:nxt if nxt > i else len(CODE_LINES)]
    if "d.index" in body:
        check(re.search(r"d\.index\s*(!=|!==)\s*(null|undefined)", body) is not None,
              "phase 分支裸读 d.index —— 后端不带 extra 的相位会显示"
              "「第 undefined/undefined 段」")
        check("activeIndex" in body,
              "phase 分支没有段号兜底：取不到 d.index 时该用本次运行记住的 activeIndex，"
              "而不是拼一个 undefined")


def test_queue_acceptance_is_measured_not_assumed():
    """⑦（第 8 轮）排队成功与否要看**队列条目变长**，不能只看返回值。

    2026-12 的前端重写里 ``app.queuePrompt`` 是这个形状：先 ``queueItems.push(...)``，
    然后 ``if (this.processingQueue) return false`` —— 泵在跑（= 正在渲染）时的
    ``false`` 意思是"已经交给泵了"，任务**照样入队**。面板以前写
    ``if (accepted === false) throw new Error("ComfyUI 未接受任务")``，于是渲染进行中
    点「断点渲染 / 全部渲染 / 重渲已改段 / 单段修复」四颗按钮都会：报一条假错误 +
    ``setPony(false)`` 把小马按停。用户报的两条症状（"点了断点渲染不动"、
    "小马也不动了"）是同一个成因。

    闸门要求：
      · 必须读 ``app.queueItems`` 的长度变化作为主判据；
      · 不许回到"只凭 ``accepted === false`` 就判失败"的老写法；
      · 排队失败分支必须再问一次后端（``refreshStatus``），渲染还在跑时
        不许无条件把动画按停；
      · 动画的自愈判据必须包含"帧有没有真的落地"（``_lastFrameAt``），只看
        ``_running`` 是不够的 —— 帧里抛错或标签页被冻结时 ``_running`` 仍为 true。
    """
    body = _function_body("async function queueDirector")
    check(body is not None, "找不到 queueDirector —— 排队入口被改名了？")
    if body is None:
        return
    check("app.queueItems" in body,
          "queueDirector 不再对照 app.queueItems 的长度 —— 会退回把 processingQueue"
          " 的 false 当成拒绝（渲染中点按钮 = 假错误 + 小马按停）")
    check("refreshStatus()" in body,
          "排队失败后没有回查后端真实状态 —— 渲染其实还在跑时会误停动画")
    i = CODE_LINES.find("if (accepted === false) throw")
    check(i < 0, "「accepted === false 就抛错」的老写法长回来了（新版前端里 false ≠ 拒绝）")

    j = CODE_LINES.find("async function refreshStatus")
    k = CODE_LINES.find("\n  function ", j + 10) if j >= 0 else -1
    watch = CODE_LINES[j:k] if j >= 0 and k > j else ""
    check("_lastFrameAt" in watch,
          "refreshStatus 的自愈只看 _running —— 动画链断了（帧抛错）或标签页被冻结时"
          "永远不会重连，小马从此静止")
    step_body = CODE_LINES[CODE_LINES.find("function step()"):]
    step_body = step_body[:step_body.find("\n  }")] if "\n  }" in step_body else step_body
    check("_lastFrameAt = gaitClock()" in step_body,
          "step() 不再记录落帧时刻 —— 上面的 _lastFrameAt 判据会永远判成 stalled")
    check("if (_running) _raf = requestAnimationFrame(step);" in step_body,
          "step() 末尾不再无条件重排下一帧 —— 帧里一次抛错就会永久停住")


if __name__ == "__main__":
    test_preview_payload_matches_reads()
    test_unified_session_name_finds_disk_session()
    test_timeline_render_state_contract()
    test_session_state_error_code()
    test_dead_reads_stay_dead()
    test_shared_literals_agree()
    test_panel_widget_prefix_holds()
    test_fatal_issues_are_coded()
    test_severity_tiers_render()
    test_phase_status_never_invents_a_segment_number()
    test_queue_acceptance_is_measured_not_assumed()
    print("=" * 62)
    if FAIL:
        for m in FAIL:
            print("FAIL:", m)
        print("test_frontend_contract: %d 项未通过" % len(FAIL))
        sys.exit(1)
    print("test_frontend_contract: 全绿（payload 键、死读法、共享字面量、致命码、"
          "严重级别三档、相位段号不裸拼、排队判据看队列增长）")
    sys.exit(0)
