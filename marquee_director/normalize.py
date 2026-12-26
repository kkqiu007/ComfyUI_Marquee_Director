# -*- coding: utf-8 -*-
"""把「不像规范」的输入**转化成**规范 PACK（``marquee_director/skill/`` 那套规则的执行层）。

为什么要这一层
--------------
``prompt_pack`` 的读入本来就宽容（en-pack / en-single / 整段式脚本 / 旧双语），
但它的产物是 ``shots_json``，**不是一份能再交付、再粘回去的 PACK 文本**。用户手上
的稿子常常是半成品：没有头部、没有段标题、镜号从 7 开始、段长 3 秒或 15 秒、
台词写在回放区里……过去这些只能靠解析报告一条条念给用户听，让他自己改。

本模块做两件事，且**只做能安全做的那些**：

1. **形态转化**（自动、无损）：任意可识别输入 → 规范 ``en-pack``
   （头部 8 行 + ``ENGLISH VERSION`` 分区 + ``########## S01 / 11s / EN ##########``
   + ``END OF PACK``）。
2. **格式转化**（自动、幂等）：段内镜号重编 + ``appears in`` 同步、段标题时长写回
   名义值（不写网格吸附后的值，那会让作者以为自己写了 12.75 秒）。
3. **本机上限贴合**（自动、2026-12-13）：段长超 ``MARQUEE_MAX_GEN_SECONDS``
   能渲出来的那一格时，把**段标题的名义预算数**压到可写上限（11 → 10.6），
   同步 summary 时长句与越界的段末时间码。这不是改分镜：段界、切点、台词、
   描述文本一个字不动 —— 动的只是"这一格物理上装不下"的数值。

**不做的事（刻意）**：改写作者的描述文本、翻译中文、合并/拆分段、补台词标签。
理由与本包一路的纪律一致——描述文本只读（``author_text_drift``），翻译归 743，
段长与台词的取舍是创作决定。**例外只有第 3 条**：那不是创作取舍，是本机渲
不出来的物理上限；裸解析路径（``fit_ceiling=False``）仍然只报不改。

模块是纯标准库 + ``prompt_pack``，不 import comfy / torch，可以单测。
"""

from __future__ import annotations

import re

from . import prompt_pack as pp

# 形态标签（与 prompt_pack 的 layout 对齐，另加两个"看不出来"的）
FORM_PACK = "en-pack"          # 头部 + 段标题 + 英文六段（唯一该交付的形态）
FORM_SINGLE = "en-single"      # 只有英文六段，无头部无段标题
FORM_SHOTS = "shot-script"     # 整段式 [Shot N] At 00:XX.XXX 一路写到片尾
FORM_BILINGUAL = "bilingual"   # 旧双语 PACK（[1] 中文版 / [2] 英文版）
FORM_UNKNOWN = "unknown"       # 认不出来（多半是自由格式剧本 / 中文分场稿）

#: 段长区间与容差（与 SKILL §2 / prompt_pack 常量同源，改一处必须改另一处）
MIN_NEW_SECONDS = pp.MIN_NEW_SECONDS
MAX_NEW_SECONDS = pp.MAX_NEW_SECONDS
GRID_SLACK_SECONDS = pp.GRID_SLACK_SECONDS
HANDOFF_SECONDS = pp.HANDOFF_SECONDS

_SHOT_TAG_RE = re.compile(
    r"^(?P<pre>\s*(?:#{1,6}\s*)?(?:[-*>]\s*)?)\[\s*Shot\s*(?P<no>\d+)\s*\]",
    re.I | re.M)
_APPEARS_RE = re.compile(r"appears in ((?:\[Shot \d+\]\s*,?\s*)+)", re.I)
_SEG_TITLE_RE = re.compile(
    r"^(\s*#{3,}\s*)(?P<id>S?\d+[A-Za-z]?)(\s*/\s*)(?P<dur>[^/#]*?)"
    r"((?:\s*/\s*[^#/]*?)?\s*#{3,}\s*)$", re.M)
_SHOT_TIME_RE = re.compile(r"^(?P<head>\s*(?:#{1,6}\s*)?(?:[-*>]\s*)?\[\s*Shot\s*\d+\s*\]\s*(?:At\s+)?)"
                           r"(?P<time>\d{1,2}:[0-5]\d\.\d{1,3})", re.I | re.M)
_CLOCK_RE = re.compile(r"(\d{1,2}):([0-5]\d)\.(\d{1,3})")


class Result:
    """规范化结果。``segments`` / ``meta`` / ``issues`` 就是解析结果，直接喂下游。"""

    __slots__ = ("form", "pack_text", "changes", "segments", "meta", "issues",
                 "source_text")

    def __init__(self, form, pack_text, changes, segments, meta, issues,
                 source_text=""):
        self.form = form
        self.pack_text = pack_text
        self.changes = list(changes or ())
        self.segments = list(segments or ())
        self.meta = meta or {}
        self.issues = list(issues or ())
        self.source_text = source_text

    @property
    def converted(self) -> bool:
        return bool(self.changes)

    def summary(self) -> str:
        if not self.changes:
            return "输入已符合规范（%s），未做任何转化。" % self.form
        return "已按规范转化 %d 处：%s" % (len(self.changes), "；".join(self.changes))


def detect_form(text) -> str:
    """输入是哪一种形态。判据全部来自 ``prompt_pack`` 自己的分词口径。"""
    raw = str(text or "")
    if not raw.strip():
        return FORM_UNKNOWN
    if re.search(r"^\s*\[\s*1\s*\]\s*\S", raw, re.M) and re.search(
            r"^\s*\[\s*2\s*\]\s*\S", raw, re.M):
        return FORM_BILINGUAL
    if re.search(r"^\s*#{3,}\s*S?\d+[A-Za-z]?\s*(/|#)", raw, re.M):
        return FORM_PACK
    # ★ 字段名优先于 [Shot N]：en-single 的 detailed_description 里本来就有
    #   ``[Shot 1]``，先认 [Shot] 会把"一份完整六段、只是没头部"的稿子判成
    #   整段式脚本（段界来源完全不同：前者认段标题，后者一镜一段）。
    if pp.FIELD_ORDER[0] in raw.lower():
        return FORM_SINGLE
    if re.search(r"^\s*(?:#{1,6}\s*)?(?:[-*>]\s*)?\[\s*Shot\s*\d+\s*\]", raw, re.M):
        return FORM_SHOTS
    return FORM_UNKNOWN


# ---------------------------------------------------------------------------
# 格式转化
# ---------------------------------------------------------------------------
def _renumber_shots(detail, replay_in=0.0):
    """段内 ``[Shot N]`` 重编为连续编号（首段 1..M，接续段 2..M+1）。

    只在编号**已经不是**目标序列时动手（合规稿逐字不动，保证幂等）。
    返回 ``(新正文, 旧号→新号, 变更说明 or "")``；映射要给 ``appears in`` 用，
    那一句在 ``retention_analysis`` 里，不在正文里。
    """
    nums = [int(m.group("no")) for m in _SHOT_TAG_RE.finditer(detail)]
    if not nums:
        return detail, {}, ""
    # 两种**本来就对**的编号都不动：
    #   ① 段内从 1 起（分段 PACK 口径，作者没给回放镜单独编号）；
    #   ② 接续段从 2 起（回放镜占 [Shot 1]）。
    # 只有明显乱掉（从 5 起、重号、倒序）才重编为 1..M —— 如果作者本意是
    # 给回放镜留 1，上面 ② 已经原样放行，不会误伤。
    start = 1
    want = list(range(1, len(nums) + 1))
    if nums == want:
        return detail, {}, ""
    if (float(replay_in or 0.0) > 0.001
            and nums == [n + 2 for n in range(len(nums))]):
        return detail, {}, ""
    counter = [0]

    def _sub(m):
        counter[0] += 1
        return "%s[Shot %d]" % (m.group("pre"), counter[0])

    # 同一个旧号出现两次时，用**最后一次**的位置（作者多半是从头写到尾，
    # 中途复制粘贴留下重号）；``setdefault`` 会把它映到第一处，反而错得更远。
    mapping = {}
    for idx, old in enumerate(nums):
        mapping[old] = start + idx

    out = _SHOT_TAG_RE.sub(_sub, detail)
    return out, mapping, "镜号 %s → %d..%d" % (
        ",".join(str(n) for n in nums), want[0], want[-1])


def _fix_appears(text, mapping):
    """把 ``appears in [Shot N]`` / ``([Shot N] first frame)`` 跟着映射改。"""
    if not mapping or not text:
        return text

    def _sub(m):
        found = [int(x) for x in re.findall(r"\d+", m.group(1))]
        mapped = [mapping.get(n) for n in found]
        if any(v is None for v in mapped):
            return m.group(0)                      # 引用了本段没有的镜号，原样留
        uniq = sorted(set(mapped))
        return "appears in " + ", ".join("[Shot %d]" % v for v in uniq)

    return _APPEARS_RE.sub(_sub, text)


def _fix_scene_anchor(text, mapping):
    """``<Picture 3> ([Shot 1] first frame)`` 里的镜号同样要跟着改。"""
    if not mapping or not text:
        return text

    def _sub(m):
        new = mapping.get(int(m.group(1)))
        return "([Shot %d] first frame)" % new if new else m.group(0)

    return re.sub(r"\(\[Shot (\d+)\] first frame\)", _sub, text)


def _tidy_shot_timeline(detail, seg):
    """Spread crowded shot starts without changing shot count or dialogue text.

    A cut can move only into a free interval. If no interval remains before the
    segment tail, leave it untouched so the parser can report the conflict.
    """
    matches = list(_SHOT_TIME_RE.finditer(detail or ""))
    if len(matches) < 2:
        return detail, []
    gen = float(seg.get("gen_seconds") or seg.get("new_seconds") or 0.0)
    tail = float(seg.get("tail_window") or (0.0 if seg.get("is_last") else pp.grid_seconds(HANDOFF_SECONDS)))
    limit = max(0.0, gen - tail)
    lines = (detail or "").splitlines()
    occupied = []
    for line in lines:
        if "<d>" in line:
            spans = pp._talk_spans([line])
            occupied.extend(spans)
    edits = []
    replacements = []
    previous = -1.0
    for index, match in enumerate(matches):
        clock = _CLOCK_RE.fullmatch(match.group("time"))
        current = int(clock.group(1)) * 60 + int(clock.group(2)) + int(clock.group(3)) / 1000
        target = max(current, previous + pp.SHOT_STAMP_MIN_GAP)
        if target > current + 1e-6:
            while target <= limit + 1e-6:
                conflict = next(((a, b) for a, b in occupied
                                 if target > a - 0.05 and target < b + 0.05), None)
                if conflict is None:
                    break
                target = conflict[1] + 0.05
            if target > limit + 1e-6:
                edits.append("镜头 %d 时间冲突未自动移动：合法空档不足" % (index + 1))
                previous = current
                continue
            new_time = "%02d:%06.3f" % (int(target // 60), target % 60)
            replacements.append((match.start("time"), match.end("time"), new_time))
            edits.append("镜头 %d：%s → %s（错开切点，分镜数量不变）" %
                         (index + 1, match.group("time"), new_time))
            previous = target
        previous = target if target > current + 1e-6 and target <= limit + 1e-6 else current
    for start, end, value in reversed(replacements):
        detail = detail[:start] + value + detail[end:]
    return detail, edits


def _nominal_title(seg):
    """段标题里的时长写法，用**名义值**（不写网格吸附后的值）。

    吸附后的值（11s → 12.25s）虽然是真的生成长度，但它写进交付稿会让作者以为
    自己写错了 —— 而且再粘回来时名义值仍然是 11，两边来回改只会互相打脸。
    名义值写回标题、吸附值留在 ``new_seconds`` 字段里，各归各位。
    """
    new = seg.get("new_seconds_nominal")
    if new is None:
        new = seg.get("new_seconds")
    new = float(new or 0.0)
    replay = float(seg.get("replay_in") or 0.0)
    if seg.get("hard_cut") or replay <= 0.001:
        return "%gs" % round(new, 3)
    # 回放窗的**名义值**是 1.6（SKILL §1 的段标题写法 ``11s+1.6=12.6``），
    # 实际渲染是网格对齐后的 1.625。标题写名义值、字段里留 1.625，
    # 与 ``pack_dur_spec`` 的"只有新增带 s"写法一致，也是人眼读得懂的那个。
    if abs(replay - pp.grid_seconds(HANDOFF_SECONDS)) < 1e-6:
        replay = HANDOFF_SECONDS
    return "%gs+%g=%g" % (round(new, 3), round(replay, 3), round(new + replay, 3))


def _apply_titles(text, segments):
    """把 ``pack_text`` 吐出来的段标题换成名义时长。"""
    spec_by_id = {str(s.get("id")): _nominal_title(s) for s in segments}

    def _sub(m):
        spec = spec_by_id.get(m.group("id"))
        if not spec:
            return m.group(0)
        return "%s%s%s%s%s" % (m.group(1), m.group("id"), m.group(3), spec,
                               m.group(5))

    return _SEG_TITLE_RE.sub(_sub, text)


def _duration_advice(segments):
    """段长越界的**可执行**建议（不自动合并/拆分，那是创作决定）。"""
    out = []
    for seg in segments:
        new = float(seg.get("new_seconds_nominal")
                    or seg.get("new_seconds") or 0.0)
        sid = seg.get("id")
        if new < MIN_NEW_SECONDS - 0.001:
            need = round(MIN_NEW_SECONDS - new, 3)
            out.append("%s：新增 %.2fs < %.0fs（H3 上容易退化成近乎静止镜头）。"
                       "把切点前移 %.2fs 并入上一段，或给这一段补 %.2fs 的内容"
                       % (sid, new, MIN_NEW_SECONDS, need, need))
        elif new > MAX_NEW_SECONDS + GRID_SLACK_SECONDS + 0.001:
            out.append("%s：新增 %.2fs > 上限 %.0fs。在这一段的台词间隙处切一刀，"
                       "把超出的 %.2fs 挪到下一段（别切进台词）"
                       % (sid, new, MAX_NEW_SECONDS,
                          round(new - MAX_NEW_SECONDS, 3)))
    return out


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def normalize(text, *, language="auto", default_duration=11.0, auto_fix=True,
              project="", aspect="", gen_limit=None) -> Result:
    """任意可识别输入 → 规范 PACK 文本 + 解析结果。

    转化顺序固定（每一步都幂等，跑两遍结果相同）：

    1. ``parse_pack``（宽容读入 + 既有 ``_auto_fix``：no-text 首句、台词块前言语
       动词锚点、回放句、MUSIC block、summary 前缀、台词平移出窗、尾窗/零台词
       静音句、说话人推断、台词块外中文剥离）
    2. 段内镜号重编 + ``appears in`` 同步
    3. ``pack_text`` 重排（头部 + 分区 + 段标题 + 六段顺序 + END OF PACK）
    4. 段标题时长写回名义值
    5. 段长越界 → 建议（进 ``changes`` 之外的 ``issues`` 之外的第三条通道？
       不：直接追加到 ``changes`` 的末尾，前缀「建议」）
    """
    raw = str(text or "")
    form = detect_form(raw)
    segments, meta, issues = pp.parse_pack(
        raw, language=language, default_duration=float(default_duration or 11.0),
        auto_fix=bool(auto_fix), gen_limit=gen_limit,
        # ★ 2026-12-13：本机上限压低之后，「11s 新增」这种段物理上渲不出来
        #   （345 帧那一档单步耗时数倍增长）。段界、切点、台词一个不动，
        #   只把段标题名义预算数压到「最多可写」——这是数值对齐，不是创作取舍。
        #   裸解析路径（parse_pack 直调）默认关着，仍是只报不改。
        fit_ceiling=True)

    # ★ 形态以**解析结果**的 layout 为准：一份带 ``[Shot N]`` 的六段稿子，
    #   光看文本分不清"en-single 里有个镜头标记"和"整段式脚本"，而两者的段界
    #   来源完全不同 —— 这个判断 prompt_pack 已经做过一次，不要在这里重猜。
    _layout_form = {pp.EN_PACK_LAYOUT: FORM_PACK,
                    pp.SHOT_SCRIPT_LAYOUT: FORM_SHOTS}
    form = _layout_form.get(str(meta.get("layout") or ""), form)

    changes = []
    if str(meta.get("layout") or "") == "pack-single":
        changes.append("形态 pack-single → en-pack（补 ENGLISH VERSION 分区与标准收尾）")
    elif form == FORM_SINGLE:
        changes.append("形态 en-single → en-pack（补头部 8 行与段标题）")
    elif form == FORM_SHOTS:
        changes.append("形态 shot-script → en-pack（一镜一段，按镜头边界补段标题）")
    elif form == FORM_BILINGUAL:
        changes.append("形态 双语 PACK → en-pack（只取英文侧）")

    for seg in segments:
        if seg.get("shorthand_expanded"):
            changes.append(
                "%s：展开跨段省略占位符（%s）→ 补全首段完整内容（SKILL §4）"
                % (seg.get("id"), "、".join(seg["shorthand_expanded"]))
            )

    for seg in segments:
        fields = seg.get("fields") or {}
        detail = fields.get("detailed_description") or ""
        if auto_fix:
            detail, timeline_changes = _tidy_shot_timeline(detail, seg)
            if timeline_changes:
                fields["detailed_description"] = detail
                changes.extend("%s：%s" % (seg.get("id"), item)
                               for item in timeline_changes)
        new_detail, mapping, note = _renumber_shots(
            detail, seg.get("replay_in") or 0.0)
        if not note:
            continue
        fields["detailed_description"] = new_detail
        for key in ("retention_analysis", "subject_definitions"):
            if fields.get(key):
                fields[key] = _fix_scene_anchor(
                    _fix_appears(fields[key], mapping), mapping)
        changes.append("%s：%s" % (seg.get("id"), note))

    # ★ 2026-12-13：段长贴合本机上限的事实进【已按 skill 规范转化】一节。
    #   parse_pack 已经把段标题 / summary 时长句 / 段末时间码对齐了，这里只汇报。
    for seg in segments:
        fit = seg.get("ceiling_fit")
        if fit:
            changes.append(
                "%s：段长超本机生成上限，名义新增 %gs → %gs（可写 %gs，"
                "生成 %gs）；段界、切点、台词未动"
                % (seg.get("id"), fit["from"], fit["to"],
                   fit["writable"], fit["gen"]))

    if not segments:
        return Result(form, "", changes, [], meta, issues, raw)

    # ★ 头部 ``Music / 配乐`` 必须写**真实状态**：``pack_text`` 的默认值是
    #   "Per MUSIC block"，而配乐判据把"头部写了非 N/A"也算一条命中 —— 一份
    #   全片 N/A 的稿子，规范化产物再解析一次就会凭空长出配乐床。全段 N/A 时
    #   这里写 N/A，与 SKILL §5 的头部写法一致。
    has_music = any(
        "N/A" not in str((seg.get("fields") or {}).get("non_diegetic_music") or
                         "N/A").upper()
        for seg in segments)
    meta["Music"] = "Per MUSIC block" if has_music else "N/A"
    body = pp.pack_text(segments, meta, project=project or None,
                        aspect=aspect or None)
    body = _apply_titles(body, segments)
    if not body.rstrip().endswith(pp.PACK_END):
        body = body.rstrip() + "\n"

    advice = _duration_advice(segments)
    for item in advice:
        changes.append("建议：" + item)

    return Result(form, body, changes, segments, meta, issues, raw)


def is_conformant(res: Result) -> bool:
    """输入是否**本来就**符合规范（没有任何形态/格式转化，也没有段长建议）。"""
    return not res.changes
