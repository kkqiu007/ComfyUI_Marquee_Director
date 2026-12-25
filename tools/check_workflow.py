# -*- coding: utf-8 -*-
"""Check a workflow JSON against this pack's **live** node schemas.

    python tools/check_workflow.py                     # every workflows/*.json
    python tools/check_workflow.py path/to/wf.json     # one file
    python tools/check_workflow.py --fix wf.json       # append missing widgets

Why this exists: the pack's nodes change (inputs added, widgets renamed), and a
saved workflow does not change with them. The failure is silent and looks like
something else entirely — a widget that reads 1.625 where its schema now caps at
1.0, a prompt that vanishes, a value that silently reverts on reload. The two
copies of every widget value (``widgets_values`` by position, ``widgets_values_named``
by name) make it worse: they can disagree with each other, and which one wins
depends on a browser setting.

So this checks the graph the way the server will read it:

1. **Links.** Every link's two ends resolve to a node and a slot that exist, the
   slot types line up, no socket is fed twice, no output index runs off the end.
2. **Widgets.** The positional array and the named object are compared against
   the schema *and against each other*. For node types that are **not** from this
   pack (core nodes like ``BlockSparseAttention``) there is no local schema, so
   that same two-copy agreement is checked through the installed
   ``comfy_cli_slim.workflow_to_api`` converter against ``/object_info``; if the
   converter or the server is unavailable the tool **says so** instead of passing
   silently — a silent pass is exactly the shape of the miss this closes.

3. **Sockets.** Every wired input on one of this pack's nodes matches the type
   that node declares.
4. **Wasted model links.** A model socket the node will not read (its own switch
   is off) still drags the whole file into the commit charge. See
   ``MODEL_WIRING``.
5. **Reference files still on disk.** Every ``LoadImage`` / ``LoadImageMask``
   filename is looked up in the ComfyUI input directory (``--input`` /
   ``COMFY_INPUT_DIR`` / ``<root>/input``, in that order). A sample workflow that
   bakes in a one-off filename is a sample that fails at validation with
   ``Invalid image file`` before a single step runs -- that is how the shipped
   v5/v6 samples were found to be unrunnable on this machine. If the input
   directory cannot be resolved the check **says so** rather than passing.

``--fix`` fills missing widget defaults into both copies: into the **named** copy
by name, and into the positional array at the slot the schema gives that widget
(its real slot, not simply the tail -- the array may end with a front-end DOM
widget, and appending after it shifts everything below the insertion point). It
never reorders and never touches existing values, because rewriting a saved
value is the one edit a workflow cannot survive silently.
"""

import argparse
import asyncio
import json
import os
import sys

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}

#: 只在这些节点的 ``image`` 控件上做"文件还在不在"的核对。别的节点的字符串控件
#: 长得像文件名但不是输入目录里的图（LoRA 名、模型名），查它们只会误报。
IMAGE_NODES = {"LoadImage", "LoadImageMask"}

# 本包**以前**注册过、现在已改名的节点 ID。2026-10-10 统一命名时不留别名，
# 所以旧图里的 ``type`` 会直接变成红色 missing node —— 而更坏的情况是它并不红：
# 另一个已安装的包 ``Comfyui-MinimaxH3-Ref2VA-Auto-Video`` 恰好也注册这两个 ID，
# 于是节点"看起来在"，实际是别人家的实现，槽位完全不同、连线静默错位。
#
# 但反过来也成立：那张 Ref2VA 自己的看板图里，``MinimaxH3LoadJson`` **就是**
# 它自己的节点，不是我们的旧节点，改它等于把好端端的图改坏。离线检查拿不到
# 全机注册表，所以判据换成图级的：同一张图里还有本包在用的其它节点类型，那个
# 旧 ID 才是我们的（旧 Director 图必然整串都用本包）；一张都不剩，就是别人家的
# 图，闭嘴。
RETIRED_IDS = {
    "MinimaxH3SaveJson": "H3StoryboardIO",
    "MinimaxH3LoadJson": "H3StoryboardIO",
    "H3StoryboardSave": "H3StoryboardIO",
    "H3StoryboardLoad": "H3StoryboardIO",
    "H3SigmaRefine": "H3ChainSettings",
    "H3VideoShotSplit": "H3Director",
    "H3Preflight": "H3Director",
}

# ---------------------------------------------------------------------------
# 白占提交内存的模型连线（2026-12-05）
# ---------------------------------------------------------------------------
# 实测（同机同解释器，analysis/testlogs-step7/probe_one.py、probe_commit_wall.py）：
# ``safetensors.safe_open`` 建映射那一刻就把**整个文件大小**记进提交额 —— 14.97 GiB 的
# w6a8 让已提交 24.40 -> 39.42 GB（+15.03），32B 文本编码器 +14.64，视频 VAE +2.62，
# 分毫不差；``get_tensor`` 只是建视图（1148 个张量 0.14s 走完，一页都不踩）。
# 顶穿提交额有两种死法，这台机器上都撞见过：safe_open 直接抛 OSError 1455「页面文件
# 太小」（用户那轮，报在 UNETLoader）；或者映射"给了"却踩不出页 —— 第一次读就在
# torch_cpu.dll 里 0xc0000005，**整个服务器进程没了**（加载 A/B 两轮 + 撞墙探针各一次）。
# 所以一根"节点自己不会读"的线，代价是几 GB 到十几 GB 的提交额，而凶手看着在别处。
#
# 现场：样例图里 H3ScriptTranslate 的 enabled=False、model_source=openai_api，
# ``clip`` 明明是 optional 输入，却仍连着 qwen3vl_8b —— 白占 8.71 GB。整套 H3 int8
# 模型的映射要 46.11 GB，而空闲时提交上限只有 49.74 GB（18 GB 自动管理的页面文件），
# 开机后别的程序已经吃掉 ~20 GB。拔掉这根线是**必要**的，但不足以单独救回来：剩下
# 37.40 GB 加上基线仍然超上限，得把页面文件固定到 64 GB 左右才真有余量。
#
# (节点类型, 模型槽位, 判据用的控件名（按 widgets_values 的位置序）, 该接的条件, 人话标签)
MODEL_WIRING = (
    ("H3ScriptTranslate", "clip", ("enabled", "model_source"),
     lambda w: bool(w.get("enabled")) and str(w.get("model_source")) == "local",
     "「启用英译」+「模型来源=local」才读的文本模型"),
)

# 加载器类型 → 它的文件名控件（用来报出到底占了多少 GB）
MODEL_NAME_WIDGET = {
    "CLIPLoader": "clip_name",
    "UNETLoader": "unet_name",
    "VAELoader": "vae_name",
    "CheckpointLoaderSimple": "ckpt_name",
    "LoraLoaderModelOnly": "lora_name",
    "LoraLoader": "lora_name",
}

# ---------------------------------------------------------------------------
# 白占内存却什么都不改变的加载器（2026-12-05，第 8 步之后加）
# ---------------------------------------------------------------------------
# 强度 0 的 LoRA 不是"省了点算力"，是**纯亏**：`comfy/lora.py:509` 走
# ``weight *= strength_model``，0 就是恒等；而 `LoraLoaderModelOnly`（nodes.py:761）
# 对强度 0 **没有任何提前跳过** —— 文件照样 mmap 进提交额（实测本机那个
# ``pika_h3_flex_ref2va_v1_bf16`` 是 1.82 GiB）。第 8 步现场就是：总开关把
# LazySwitch 指到"套 LoRA"那一支，而支上的强度写着 0。
#
# 但**未选中的那一支根本不执行**：``LazySwitchKJ`` 把 on_false/on_true 声明成
# ``{"lazy": True}`` 并实现 ``check_lazy_status``（comfyui-kjnodes/nodes/nodes.py:2761），
# 所以"强度 0"要不要报，取决于开关此刻指向哪一支 —— 不判这一层就会误杀
# （把"已经用开关绕开"的图判成故障，正是本项目最忌的那种噪声）。
# (节点类型, 位置序, 必须全为 0 的强度控件)
# ★ 第二项是**从第 0 格起的真实控件序**，不是只有强度：``_widget_view`` 兜底时按
#   ``widgets_values[i]`` 对位，序写短一格就会把文件名读成强度 —— 静默错判。
ZERO_STRENGTH_LOADERS = (
    ("LoraLoaderModelOnly",
     ("lora_name", "strength_model"), ("strength_model",)),
    ("LoraLoader",
     ("lora_name", "strength_model", "strength_clip"),
     ("strength_model", "strength_clip")),
)
LAZY_SWITCH_TYPES = {"LazySwitchKJ", "LazySwitch"}
# 只认这两种"值就是那个 bool"的源头；换成别的节点（自定义、表达式）判不准，宁可不报。
BOOLEAN_CONST_TYPES = {"BOOLConstant", "PrimitiveBoolean"}


_size_cache = {}


def _model_gib(name):
    """模型文件的 GiB 大小；找不到返回 None（别的机器/换了文件名）。"""
    if name in _size_cache:
        return _size_cache[name]
    root = os.path.join(_comfy_root(), "models")
    gig = None
    for dirpath, _dirs, files in os.walk(root):
        if name in files:
            try:
                gig = os.path.getsize(os.path.join(dirpath, name)) / 2.0 ** 30
            except OSError:
                gig = None
            break
    _size_cache[name] = gig
    return gig


def _widget_view(node, order):
    """按位置序取控件值，优先用命名副本（数组会被前端截断/移位）。"""
    out = {}
    named = node.get("widgets_values_named")
    if isinstance(named, dict):
        for key in order:
            if key in named:
                out[key] = named[key]
    values = node.get("widgets_values") or []
    for i, key in enumerate(order):
        if key not in out and i < len(values):
            out[key] = values[i]
    return out


def model_wiring_problems(data):
    """返回"模型线白占提交内存"的问题列表。只读图，不读 schema，可离线单测。"""
    nodes = {n["id"]: n for n in data.get("nodes", []) if isinstance(n, dict)}
    by_link = {}
    for link in data.get("links") or []:
        if isinstance(link, (list, tuple)) and len(link) > 4 and link[0] is not None:
            by_link[link[0]] = link
    out = []
    for node in nodes.values():
        for ntype, socket, widgets, need, label in MODEL_WIRING:
            if node.get("type") != ntype:
                continue
            inlet = next((s for s in node.get("inputs") or []
                          if str(s.get("name")) == socket), None)
            lid = inlet.get("link") if inlet else None
            wired = bool(lid) and lid in by_link
            view = _widget_view(node, widgets)
            wants = need(view)
            if wired and not wants:
                src = nodes.get(by_link[lid][1], {})
                name_key = MODEL_NAME_WIDGET.get(src.get("type"))
                fname = (_widget_view(src, (name_key,)).get(name_key)
                         if name_key else None)
                gig = _model_gib(fname) if fname else None
                # 用户实测状态是 enabled=True + model_source=openai_api（翻译在跑，只是
                # 走 API），这时候说"把开关打开"等于没说 —— 该怎么改要看差在哪个开关上。
                if not view.get("enabled"):
                    how = u"要真用本地翻译就把「启用英译」打开并把「模型来源」设成 local"
                else:
                    how = u"把「模型来源」切成 local（现在是 %r，clip 没人读）" % (
                        view.get("model_source"),)
                out.append(
                    "node %s (%s): %s 现在用不上，但 %r 仍连着 node %s (%s%s) —— "
                    "safetensors 按整个文件大小占提交内存，这根线白占 %s。"
                    "拔掉连线（该输入是 optional），或%s。"
                    % (node.get("id"), ntype, label, socket, src.get("id"),
                       src.get("type"),
                       "" if not fname else ", %s" % fname,
                       "%.2f GB" % gig if gig else "数 GB", how))
            elif wants and not wired:
                out.append(
                    "node %s (%s): %s 用得上，但 %r 没接线 —— 运行到这一步才报错。"
                    % (node.get("id"), ntype, label, socket))
    return out


def _is_zero(val):
    """强度控件可能是 int、float、字符串或 None —— 只有**确凿为 0** 才算恒等。"""
    try:
        return float(val) == 0.0
    except (TypeError, ValueError):
        return False


def _switch_branch_taken(nodes, by_link, sw):
    """这个 ``LazySwitch`` 当前会执行哪一支：``'on_true'`` / ``'on_false'`` / None。

    ``switch`` 先看连线（样例图里它是从 ``BOOLConstant`` 拉的），没连才看控件。
    **取不到判定值就返回 None** —— 判错一支会把一张好图说成故障，也会把真故障
    压掉，这一层不确定就不报。
    """
    inlet = next((s for s in sw.get("inputs") or []
                  if str(s.get("name")) == "switch"), None)
    lid = inlet.get("link") if inlet else None
    src = nodes.get(by_link[lid][1]) if lid in by_link else None
    if src is not None:
        if src.get("type") not in BOOLEAN_CONST_TYPES:
            return None
        val = _widget_view(src, ("value",)).get("value")
    else:
        val = _widget_view(sw, ("switch",)).get("switch")
    if val is None:
        return None
    return "on_true" if val else "on_false"


def zero_strength_loader_problems(data):
    """强度全 0 的 LoRA 加载器：数学上恒等，文件却照样进提交额。

    ``comfy/lora.py`` 里是 ``weight *= strength_model``，0 就是原样；而
    ``LoraLoaderModelOnly`` 对强度 0 **没有提前跳过** —— 映射照样建（实测本机
    ``pika_h3_flex_ref2va_v1_bf16`` = 1.82 GiB）。

    ★ 会不会真的执行，取决于上游 ``LazySwitch``：它把 on_false/on_true 声明成
      ``{"lazy": True}`` 并实现 ``check_lazy_status``，**没选中的那一支根本不跑**。
      所以必须先看开关此刻指向哪一支，否则就会把"已经用开关绕开"的图判成故障。
    """
    nodes = {n["id"]: n for n in data.get("nodes", []) if isinstance(n, dict)}
    by_link = {}
    for link in data.get("links") or []:
        if isinstance(link, (list, tuple)) and len(link) > 4 and link[0] is not None:
            by_link[link[0]] = link

    taken = {}          # link id -> 这一支会不会被执行；没被开关挡着的一律算"会"
    for sw in nodes.values():
        if sw.get("type") not in LAZY_SWITCH_TYPES:
            continue
        pick = _switch_branch_taken(nodes, by_link, sw)
        for slot in ("on_true", "on_false"):
            inlet = next((s for s in sw.get("inputs") or []
                          if str(s.get("name")) == slot), None)
            if inlet and inlet.get("link") is not None:
                # 开关判不准时记 ``None`` = "不知道"，后面按不执行处理。
                # 漏报只是少一句提示，误报会让人开始无视整个检查器 —— 不等价。
                taken[inlet["link"]] = (slot == pick) if pick else None

    out = []
    for node in nodes.values():
        for ntype, order, strength_keys in ZERO_STRENGTH_LOADERS:
            if node.get("type") != ntype:
                continue
            view = _widget_view(node, order)
            got = [view.get(k) for k in strength_keys if k in view]
            if not got or any(not _is_zero(x) for x in got):
                continue
            live = any(taken.get(lid, True)
                       for o in node.get("outputs") or []
                       for lid in (o.get("links") or []))
            if not live:
                continue
            fname = view.get(MODEL_NAME_WIDGET.get(ntype, "lora_name"))
            gig = _model_gib(fname) if fname else None
            out.append(
                "node %s (%s): %s 全为 0 = 恒等，但它挂在**会被执行的那一支**上 —— "
                "%s 仍要整文件 mmap 进提交内存（%s），白付。修法：把上游开关切到不含"
                "这个 LoRA 的一支（本包的样例图里 ③-3 的 false = 直连），或者把强度"
                "真的调上去；「先挂着以后用」在这台机器上不是零成本。"
                % (node.get("id"), ntype, " / ".join(strength_keys),
                   fname or "LoRA",
                   "%.2f GB" % gig if gig else "大小未查到"))
    return out


def _comfy_root():
    # tools/ lives at <ComfyUI>/custom_nodes/ComfyUI_Marquee_Director/tools/
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def load_schemas():
    """Import the pack the way ComfyUI does and read its node schemas."""
    comfy = _comfy_root()
    sys.path.insert(0, comfy)
    sys.path.insert(0, os.path.join(comfy, "custom_nodes"))
    pkg = __import__("ComfyUI_Marquee_Director")
    classes = asyncio.run(pkg.MarqueeDirectorExtension().get_node_list())

    out = {}
    for cls in classes:
        schema = cls.define_schema()
        widgets, raw_widgets, sockets = [], [], []
        for item in schema.inputs:
            io_type = getattr(item, "io_type", "")
            if io_type in WIDGET_TYPES and not getattr(item, "force_input", False):
                raw_widgets.append(item)
            else:
                sockets.append(item)
        # ComfyUI create_input_dict_v1 把 required 排在 optional 之前。
        req_w = [w for w in raw_widgets if not getattr(w, "optional", False)]
        opt_w = [w for w in raw_widgets if getattr(w, "optional", False)]
        widgets = req_w + opt_w
        out[schema.node_id] = {
            "display": schema.display_name,
            "widgets": widgets,
            "raw_widgets": raw_widgets,
            "sockets": sockets,
            "outputs": list(schema.outputs or []),
        }
    return out


def schema_order_problems(schemas):
    """检查节点 schema 是否存在 required widget 排在 optional widget 之后的倒挂。"""
    problems = []
    for node_id in sorted(schemas):
        info = schemas[node_id]
        raw = info.get("raw_widgets") or info.get("widgets") or []
        ordered = info.get("widgets") or []
        if [w.id for w in raw] == [w.id for w in ordered]:
            continue
        seen_opt = None
        inverted = []
        for w in raw:
            if getattr(w, "optional", False):
                if seen_opt is None:
                    seen_opt = w.id
            elif seen_opt is not None:
                inverted.append("%s(在 optional %s 之后)" % (w.id, seen_opt))
        problems.append(
            "schema %s: required widget 排在 optional widget 之后 —— ComfyUI 会把 "
            "required 提到前面导致 widgets_values 整体错位：%s"
            % (node_id, "、".join(inverted) or [w.id for w in ordered]))
    return problems


def widget_default(item):
    d = getattr(item, "default", None)
    return d


def _default_for_slot(widgets, slot_name):
    """槽位名 → 默认值。``control_after_generate`` 不是 widget，没有 default。"""
    if slot_name == "control_after_generate":
        return "fixed"
    for item in widgets:
        if item.id == slot_name:
            return widget_default(item)
    return None


def widget_slots(item):
    """这一项在前端 ``widgets_values`` 里占**几个**槽位。

    ★ 2026-09-26 修正：种子类 Int 控件（``control_after_generate=True``）在
    数组式 ``widgets_values`` 里是**两个**槽位 —— 值 + 一个
    ``control_after_generate`` 的下拉（"fixed" / "randomize" / …）。
    旧代码拿「widget 个数」去比「数组长度」，于是任何带种子的节点都报
    「N+1 widget values for N widgets」，并把后面的数组值与命名副本逐项
    错位比较，一口气刷出 8 条假的 "disagrees"。

    DOM widget（本包的 ``h3_director_panels``）与手加的虚拟控件不在 schema 里，
    它们只出现在数组末尾 —— 单独按「额外槽位」报，不判成移位。
    """
    slots = [item.id]
    if getattr(item, "control_after_generate", False):
        slots.append("control_after_generate")
    return slots


def check_file(path, schemas, fix=False):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    nodes = {n["id"]: n for n in data.get("nodes", [])}
    links = data.get("links", [])
    problems = []
    fixed = []

    # 这张图是不是本包的图（见 RETIRED_IDS 那段）：只要还有任一在用的类型是本包的，
    # 图里残留的旧 ID 就归我们管。全是别的包的类型 —— 那是别人的图，不改。
    is_ours = any(n.get("type") in schemas for n in data.get("nodes", []))

    # ---- links ----------------------------------------------------------
    seen_targets = {}
    for link in links:
        # [id, origin_node, origin_slot, target_node, target_slot, type]
        # ★ 断开连线时前端把这个槽位写成 ``null`` 而**不缩短数组**（下标就是 link id
        #   的历史位置）。所以空洞是合法常态，不是故障 —— 不挡这里的话，任何一张
        #   手工摘过线的图都会在检查器里直接抛 TypeError。
        if not link:
            continue
        if len(link) < 5:
            problems.append("link %s is malformed" % (link,))
            continue
        _lid, o_node, o_slot, t_node, t_slot = link[:5]
        ltype = link[5] if len(link) > 5 else "?"
        if o_node not in nodes:
            problems.append("link %s: origin node %s does not exist" % (_lid, o_node))
            continue
        if t_node not in nodes:
            problems.append("link %s: target node %s does not exist" % (_lid, t_node))
            continue
        key = (t_node, t_slot)
        if key in seen_targets:
            problems.append("node %s (%s) input slot %s is fed twice (links %s and %s)"
                            % (t_node, nodes[t_node].get("type"), t_slot,
                               seen_targets[key], _lid))
        seen_targets[key] = _lid

        o_schema = schemas.get(nodes[o_node].get("type"))
        if o_schema is not None and o_slot >= len(o_schema["outputs"]):
            problems.append(
                "link %s: %s has %d outputs, link reads output %d"
                % (_lid, nodes[o_node].get("type"), len(o_schema["outputs"]), o_slot))

    # ---- nodes ----------------------------------------------------------
    for node in data.get("nodes", []):
        ntype = node.get("type")
        if ntype in RETIRED_IDS and is_ours:
            new = RETIRED_IDS[ntype]
            problems.append(
                "node %s: type %r 已被本包改名为 %r —— 图里这个现在解析到"
                "**别的包**的同名节点（槽位不同），或直接是红色 missing node"
                % (node.get("id"), ntype, new))
            if fix:
                node["type"] = new
                props = node.get("properties") or {}
                if props.get("Node name for S&R") == ntype:
                    props["Node name for S&R"] = new
                fixed.append("node %s: type %s -> %s"
                             % (node.get("id"), ntype, new))
                ntype = new
        schema = schemas.get(ntype)
        if schema is None:
            # 别家包的节点：本包的 schema 还原不出槽位序，这里判不了。
            # ★ 但"两副本互不一致"这一维**不再漏**：`cross_copy_problems()` 借装机自带的
            #   官方转换器按 /object_info 对账，专补这一格（2026-12-21 实测：v6 对照档
            #   的 `min_tokens` 数组 1048576 / 命名副本仍是 20000，旧版在这里 continue
            #   于是整份文件报 ok —— 一份"每步 dense"的对照图可以悄悄跑成稀疏上场）。
            continue

        # socket types, matched by name because slot order is not stable
        declared = {s.id: s for s in schema["sockets"]}
        widget_names = {w.id for w in schema["widgets"]}
        for slot in node.get("inputs") or []:
            name = str(slot.get("name") or "")
            base = name.split(".")[0]     # autogrow slots: ref_images.ref_image_0
            got = slot.get("type")
            if base in declared:
                want = declared[base].io_type
                if want != "COMFY_AUTOGROW_V3" and got != want:
                    problems.append(
                        "node %s (%s): input %r is typed %s, schema says %s"
                        % (node.get("id"), ntype, name, got, want))
            elif base in widget_names:
                # A widget promoted to an input (right-click → Convert to input).
                # Legal, and common: ResolutionSelector driving width/height.
                # The value stays in widgets_values as the unwired fallback.
                pass
            elif slot.get("link") is not None and name != "h3_director_panels":
                problems.append(
                    "node %s (%s): wired input %r is not in the schema"
                    % (node.get("id"), ntype, name))

        # widgets: positional array vs schema
        # 命名副本先读 —— 数组是按位置存的，只有命名副本带名字，数组的真实槽位
        # 表要靠它来还原（见下面 slots）。
        names = [n for w in schema["widgets"] for n in widget_slots(w)]
        named = node.get("widgets_values_named")
        named = named if isinstance(named, dict) else None
        values = node.get("widgets_values")
        if values is None:
            values = []

        # 数组里排在 schema 控件**之后**的那几格是前端自己挂的 DOM widget
        # （本包是 ``h3_director_panels``：面板展开状态）。它不在 schema 里，
        # 只在命名副本里有名字，所以按位置比对的真实槽位表是 ``names + 那些
        # 认不出来的键``。以前把"多出来的格子"当成异常单独判断，结果是一个控件
        # 缺席 + 一个 DOM 槽 = 数组长度刚好"对得上"，两条副本互相打掩护。
        dom_keys = [k for k in (named or {}) if k not in names]
        slots = names + dom_keys

        # 文件是在某个控件被加进 schema **之前**存的：那个控件在数组和命名副本
        # 里都缺席。补默认值必须插回它在 schema 里的那一格 —— 追加会插到 DOM 槽
        # 之后，从那里起整条数组全部错位，而 ComfyUI 读的就是数组这一份。
        absent = [n for n in names if named is not None and n not in named]
        if absent and len(values) == len(names) - len(absent) + len(dom_keys):
            problems.append(
                "node %s (%s): array predates %s -- %d values for %d slots "
                "(%d of them DOM keys)"
                % (node.get("id"), ntype, ", ".join(absent), len(values),
                   len(slots), len(dom_keys)))
            if fix:
                for name in absent:
                    at = min(names.index(name), len(values) - len(dom_keys))
                    values.insert(at, _default_for_slot(schema["widgets"], name))
                node["widgets_values"] = values
                fixed.append("node %s (%s): inserted %s at their schema slot"
                             % (node.get("id"), ntype, ", ".join(absent)))
        elif len(values) > len(slots):
            problems.append(
                "node %s (%s): %d widget values for %d slots -- %d extra "
                "(%d explained as DOM keys); values from here on may be shifted"
                % (node.get("id"), ntype, len(values), len(slots),
                   len(values) - len(slots), len(dom_keys)))
        elif len(values) < len(slots):
            missing = [n for n in slots[len(values):] if n in names]
            if missing:
                problems.append(
                    "node %s (%s): %d widget values for %d slots -- missing %s "
                    "(front-end falls back to schema defaults)"
                    % (node.get("id"), ntype, len(values), len(slots),
                       ", ".join(missing)))
                if fix:
                    for name in missing:
                        values.append(_default_for_slot(schema["widgets"], name))
                    node["widgets_values"] = values
                    fixed.append("node %s (%s): appended %s"
                                 % (node.get("id"), ntype, ", ".join(missing)))

        # widgets: named copy vs schema, and vs the positional copy
        if named is not None:
            stale = [k for k in named if k not in names and k != "h3_director_panels"]
            if stale:
                problems.append(
                    "node %s (%s): named copy has stale keys %s"
                    % (node.get("id"), ntype, ", ".join(map(str, stale))))
            if absent:
                problems.append(
                    "node %s (%s): named copy is missing %s"
                    % (node.get("id"), ntype, ", ".join(absent)))
                if fix:
                    for name in absent:
                        named[name] = _default_for_slot(schema["widgets"], name)
                    fixed.append("node %s (%s): named += %s"
                                 % (node.get("id"), ntype, ", ".join(absent)))
            # the two copies must agree where both are present -- walked through
            # ``slots`` so a DOM key never borrows a schema widget's array value
            for i, name in enumerate(slots):
                if name not in names:
                    continue
                if i < len(values) and name in named and named[name] != values[i]:
                    problems.append(
                        "node %s (%s): %s disagrees -- array %r vs named %r"
                        % (node.get("id"), ntype, name, values[i], named[name]))

    # ---- 白占提交内存的模型线（与 schema 无关，单独一条通道）------------
    problems.extend(model_wiring_problems(data))
    problems.extend(zero_strength_loader_problems(data))

    if fix and fixed:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
    return problems, fixed


def cross_copy_problems(path, pack_types):
    """**别家包节点**的两副本对账 —— 补 ``check_file`` 里那格 ``continue`` 的盲区。

    ★ 为什么要单独走一条通道（2026-12-21 实测逼出来的）：`check_file` 只认**本包**
      的 schema，`BlockSparseAttention` 这类核心节点在上面直接 `continue`，于是
      v6 对照档出现了"数组 1048576 / 命名副本仍是 20000"而校验器报 **ok** ——
      一份号称 dense 的对照图很可能悄悄跑成稀疏上场。

    不自己推槽位序：装机自带的官方转换器 ``comfy_cli_slim.workflow_to_api`` 已经
    按 ``/object_info`` 做了这件事（DynamicCombo 的子控件也算得对），而且它**本来就
    会 warn** 两副本不一致。这里把它的 logger 记录收回来当本工具的发现，
    只留"别家包节点"那几条（本包节点的同一件事由 schema 路径报，避免重复）。

    ★ 拿不到东西时**必须说话**：转换器不在、服务没起、转换抛异常 —— 都当成一条
      发现打印出来，绝不静默通过（静默通过正是这次漏判的形状）。
    """
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    foreign = {str(n["id"]): n.get("type") for n in data.get("nodes", [])
               if n.get("type") and n.get("type") not in pack_types}
    if not foreign:
        return []
    try:
        import logging
        import urllib.parse
        import urllib.request

        from comfy_cli_slim.workflow_to_api import convert_ui_to_api
    except Exception as exc:                                     # noqa: BLE001
        return ["跨副本对账**没跑**：导入 comfy_cli_slim 失败（%s）" % exc]

    base = os.environ.get("COMFY_API", "http://127.0.0.1:8188")
    obj = {}
    for t in sorted({v for v in foreign.values()}):
        quoted = urllib.parse.quote(t, safe="")
        fetched = False
        for path_tpl in ("%s/api/object_info/%s", "%s/object_info/%s"):
            url = path_tpl % (base, quoted)
            try:
                with urllib.request.urlopen(url, timeout=20) as r:
                    obj.update(json.loads(r.read().decode("utf-8")))
                fetched = True
                break
            except Exception:                                    # noqa: BLE001
                continue
        if not fetched:
            return ["跨副本对账**没跑**：拿不到 /api/object_info（%s 未响应？）" % base]

    records = []

    class _Cap(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("comfy_cli_slim.workflow_to_api")
    handler = _Cap(level=logging.WARNING)
    logger.addHandler(handler)
    try:
        convert_ui_to_api(data, obj)
    except Exception as exc:                                     # noqa: BLE001
        return ["跨副本对账**没跑完**：转换抛了 %s: %s" % (type(exc).__name__, exc)]
    finally:
        logger.removeHandler(handler)

    out = []
    for msg in records:
        if "disagrees with widgets_values" not in msg:
            continue
        nid = ""
        head = msg.split()
        if len(head) >= 2 and head[1].isdigit():
            nid = head[1]
        if nid in foreign:
            out.append("node %s (%s，非本包节点) 两副本不一致 —— %s"
                       % (nid, foreign.get(nid, "?"), msg))
    return out


def resolve_input_dir(cli_value=None):
    """参考图存在性检查要在哪个目录里查 —— **拿不准就大声说**，不许静默通过。

    优先级：``--input`` > 环境变量 ``COMFY_INPUT_DIR`` > ``<ComfyUI 根>/input``。
    本机 Desktop 是用 `--input-directory D:\\input` 起的，所以默认那条**不是**本机真值；
    查错目录会把"文件其实存在"报成缺失，比不查更糟。
    """
    cand = cli_value or os.environ.get("COMFY_INPUT_DIR") or \
        os.path.join(_comfy_root(), "input")
    cand = os.path.abspath(cand)
    return cand, os.path.isdir(cand)


def missing_image_problems(path, input_dir, dir_ok):
    """样例里焊死的 ``LoadImage`` 文件名是否真的还在输入目录里。

    16:5x 实测踩过：v5/v6 的四个 ``LoadImage`` 指向已经不在 `D:\\input` 的图，
    直接投 `/prompt` 得到的是校验阶段的 ``Invalid image file`` ×4 —— 图**根本跑不起来**。
    这一条查的就是那种"样例在自己机器上才成立"的焊死路径。
    """
    if not dir_ok:
        return ["查不到输入目录 ``%s``：这一项**没有核对**（用 ``--input`` 或 "
                "``COMFY_INPUT_DIR`` 指到真值，别信默认推导）" % input_dir]
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    nodes = data.get("nodes")
    if not isinstance(nodes, list):                     # API 格式：{id: {class_type, inputs}}
        out = []
        for nid, node in (data or {}).items():
            if not isinstance(node, dict):
                continue
            if str(node.get("class_type", "")).split("/")[-1] not in IMAGE_NODES:
                continue
            val = (node.get("inputs") or {}).get("image")
            out += _one_image_problem(nid, val, input_dir)
        return out
    out = []
    for node in nodes:
        if str(node.get("type", "")).split("/")[-1] not in IMAGE_NODES:
            continue
        named = node.get("widgets_values_named")
        vals = node.get("widgets_values") or []
        if isinstance(named, dict) and "image" in named:
            val = named["image"]
            if isinstance(vals, list) and vals and isinstance(vals[0], str) \
                    and vals[0] != val:
                # 两份副本各说各话时，转换器读的是 named —— 说清读哪份，别让人猜。
                out.append("节点 %s（%s）两份副本不一致：named=%r vs widgets_values[0]=%r"
                           "（官方转换器优先读 named，实际生效的是前者）"
                           % (node.get("id"), node.get("type"), val,
                              vals[0] if vals else None))
        else:
            val = vals[0] if vals and isinstance(vals[0], str) else None
        out += _one_image_problem(node.get("id"), val, input_dir)
    return out


def _one_image_problem(nid, val, input_dir):
    if not isinstance(val, str) or not val.strip():
        return []
    if val in ("<BILLED>", "<None>", "None"):
        return []
    full = os.path.join(input_dir, *str(val).replace("\\", "/").split("/"))
    if os.path.isfile(full):
        return []
    return ["节点 %s 的参考图 ``%s`` **不在输入目录** ``%s`` 里 —— 投 /prompt 会得到"
            " ``Invalid image file``，这一趟根本跑不起来（换文件名或把图放进目录）"
            % (nid, val, input_dir)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", help="workflow JSON(s); default workflows/*.json")
    ap.add_argument("--fix", action="store_true",
                    help="append missing widget defaults to both copies")
    ap.add_argument("--input", default=None,
                    help="ComfyUI input directory for the LoadImage existence check")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    paths = args.paths or [
        os.path.join(here, "..", "workflows", f)
        for f in sorted(os.listdir(os.path.join(here, "..", "workflows")))
        if f.endswith(".json")
    ]

    schemas = load_schemas()
    pack_types = set(schemas)
    print("pack nodes: %s\n" % ", ".join(sorted(pack_types)))
    input_dir, dir_ok = resolve_input_dir(args.input)
    print("input dir: %s%s\n" % (input_dir, "" if dir_ok else "   ← **查不到这个目录**"))

    bad = 0
    order_errs = schema_order_problems(schemas)
    if order_errs:
        print("== schema order")
        for line in order_errs:
            print("   ! %s" % line)
        print("")
        bad += len(order_errs)
    for path in paths:
        path = os.path.abspath(path)
        problems, fixed = check_file(path, schemas, fix=args.fix)
        if not args.fix:
            problems = list(problems) + cross_copy_problems(path, pack_types)
            problems += missing_image_problems(path, input_dir, dir_ok)
        print("== %s" % os.path.basename(path))
        for line in problems:
            print("   ! %s" % line)
        for line in fixed:
            print("   + %s" % line)
        if not problems and not fixed:
            print("   ok")
        bad += len(problems)
    print("\n%s" % ("all clean" if not bad else "%d problem(s)" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
