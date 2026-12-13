# -*- coding: utf-8 -*-
"""钉住"加速链路"的工作流配置 —— 这批值全是量出来的，串位或回退都得报。

第 30 轮（docs/selfcheck-2026-12-06-v30-稀疏加速与8GB效率.md）的实测依据：

* 37,740 token（544x960 / 294 帧，段尾 latent 实算）单层单次注意力：
  dense bf16 1079 ms / dense int8 377 ms / sol tau=1.0 161–192 ms。
  → ``ModelAttentionBackend`` 必须是 comfy kitchen attention（int8），2.85x 白捡。
* head 组数 1→4 让 int8 的瞬时峰值 1808→1548 MB（省 260 MB），耗时只差 0.6%；
  4→8→14 再省不出东西。→ ``MiniMaxLowVRAMAttention`` 就停在 4。
* sol-attn 在 12,288 token 上只有 1.35x（等于没有），37,740 上才有 2.3–2.7x。
  → ``min_tokens`` 抬到 20000，短段/精修/参考通道一律 dense，别拿画质换不存在的时间。
* 节点在拿不到内核时会**静默退回 dense**（nodes_sparse_attention.py:158/235）。
  → ``verbose=True``，让"没生效"和"生效了但没收益"在日志里可分辨。
* 链路必须是 LowVRAM → AttnBackend → BlockSparse → settings：稀疏包在 int8 外面，
  所以稀疏不生效时退回的是 int8，不是 bf16。顺序反了这条链的收益就没了。

另外①段是防我自己上一轮踩的坑：桌面工作流的 ``widgets_values`` 长度（32）和
H3Director 的 schema 控件数（33）本来就对不上（两个已连线的 STRING 控件不占槽），
靠肉眼数会数错。所以这里**从活的 schema 推导**控件顺序再比对，不硬数。

第 31 轮（玻璃感自查）在这个文件里追加了两件事，因为那轮的错误都在"没人钉"的地方：

* ``teacache_thresh`` 从 ``0.1 / 0.15`` 改成钉 **``0.0 / 0.0``**，⑦ 段那条"两份都非 0"
  也一并倒过来 —— 0.15 那份实测只真跑 4~5 步（192 帧段是 4），是"玻璃感"的成因之一。
* 新增⑧段：**底板文件名 + 底板↔LoRA 成对**。起因是发现存盘 JSON 与 ``/queue`` 在跑的图
  漂了两格（底板、``strength_model``），而①~⑦ 全都看不出这件事 —— 检查器只看文件自洽。
  日志的硬证据是 ``15240MB Staged. 0 patches attached`` 对 ``19995MB Staged.
  208 patches attached``；"0 强度"与"这条线没走"互不蕴含，所以只能钉配对关系。
  变异验证过（把 quality 误同步成 int8、强度改 0、③-3 切 false，三种都会红）。

跑法（ComfyUI 的内嵌解释器，离线，不需要 GPU）::

    D:/ComfyUI_windows_portable/python_embeded/python.exe tests/test_v44_sparse_config.py
"""
import importlib.machinery
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

_ld = importlib.machinery.SourceFileLoader(
    "md_check_workflow", os.path.join(PKG, "tools", "check_workflow.py"))
_sp = importlib.util.spec_from_loader("md_check_workflow", _ld)
CW = importlib.util.module_from_spec(_sp)
sys.modules["md_check_workflow"] = CW
_ld.exec_module(CW)

WORKFLOWS = {
    "quality_20step": os.path.join(PKG, "workflows", "h3_director_quality_20step.json"),
    "turbofusion8": os.path.join(PKG, "workflows",
                                 "h3_director_unlimited_storyboard_w6a8_turbofusion8.json"),
}
DESKTOP = r"C:\Users\kk\Desktop\h3_director_quality_20step.json"

# 第 30 轮实测的甜点值（顺序 = schema 控件顺序，见 section ①）
SPARSE_WANTED = ["sol-attn", 1.0, 0.2, 1.0, "", 20000, 256, "exact_kv_and_rows", True]
# 步间缓存阈值（H3ChainSettings 的命名副本）：第 31 轮把两份都**显式关掉**了。
# 原来是 0.1 / 0.15 —— 那份 0.15 正是"10 步只真跑 4~5 步"、也就是"玻璃感"的元凶之一
# （docs/selfcheck-2026-12-06-v31-玻璃感自查.md §2 ①）。
TEACACHE = {"quality_20step": 0.0, "turbofusion8": 0.0}
WIDGET_TYPES = {"STRING", "INT", "FLOAT", "BOOLEAN", "COMBO", "COMFY_DYNAMICCOMBO_V3"}

fails = []


def check(cond, msg):
    if cond:
        print("  OK   " + msg)
    else:
        print("  FAIL " + msg)
        fails.append(msg)


def load(relpath):
    """按文件路径加载 comfy_extras 里的核心模块（服务器没起，拿不到 /object_info）。"""
    path = os.path.join(CW._comfy_root(), relpath)
    name = os.path.splitext(os.path.basename(path))[0]
    ld = importlib.machinery.SourceFileLoader(name, path)
    sp = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


def widget_order(cls, chosen="sol-attn"):
    """从活的 schema 推导 widgets_values 的槽位顺序。

    DynamicCombo 占**两个**槽：先选中的方法名，再那个方法自己的子控件
    （sol-attn → tau；sla/vsa → keep_percent）。这是文件里 9 个值对 8 个入参的
    唯一解释，猜不得。
    """
    order = []
    for item in cls.define_schema().inputs:
        io_type = getattr(item, "io_type", "")
        if io_type not in WIDGET_TYPES:
            continue
        order.append(item.id)
        if io_type == "COMFY_DYNAMICCOMBO_V3":
            opt = next((o for o in (item.options or []) if o.key == chosen), None)
            check(opt is not None, "DynamicCombo %s 里有方法 %r" % (item.id, chosen))
            if opt is not None:
                for sub in (opt.inputs or []):
                    order.append("%s.%s" % (chosen, sub.id))
    return order


def node(data, ntype):
    got = [n for n in data.get("nodes", []) if n.get("type") == ntype]
    return got[0] if got else None


def src_of(data, node_row, socket="model"):
    """顺着 links 找某个输入槽的上游节点行。"""
    by_id = {n["id"]: n for n in data["nodes"]}
    for inp in node_row.get("inputs", []):
        if inp.get("name") == socket and inp.get("link") is not None:
            # ``links`` 里**允许有 null 槽**：前端断开一条线时只把那格清成 null，
            # 数组不缩短（下标要留给别的线）。10 步图把 🎛→③-3 摘掉就是这么一张图。
            link = next((l for l in data["links"]
                         if l and l[0] == inp["link"]), None)
            if link:
                return by_id.get(link[1])
    return None


print("== ① 稀疏节点的控件顺序（活的 schema 推导，不是硬数）==")
NSA = load(os.path.join("comfy_extras", "nodes_sparse_attention.py"))
order = widget_order(NSA.BlockSparseAttention)
print("     " + " | ".join("%d:%s" % (i, n) for i, n in enumerate(order)))
check(len(order) == len(SPARSE_WANTED),
      "schema 推导出 %d 个控件槽，与钉住的 %d 个值等长（错位就报）"
      % (len(order), len(SPARSE_WANTED)))
check(order[0] == "selection" and "sol-attn.tau" in order,
      "selection 在第一槽，且 sol-attn 展开出 tau 子槽")

def director_widgets(schemas):
    """H3Director 在 widgets_values 里占槽的控件名（按 schema 顺序）。

    数出来的，不是硬数的：包自己的 ``widget_slots`` 会把种子类控件算成两槽，
    已连线的控件不占槽。第 30 轮我拿位置去猜尾 6 项，把 ``out_codec`` 当成
    ``dw[-6]`` 读 —— 数组末尾还多一个前端留下的空串，位置推论一崩就把好图判成坏图。
    """
    return [name for w in schemas["H3Director"]["widgets"]
            for name in CW.widget_slots(w)]


def director_values(row, all_names):
    linked = {i["name"] for i in row.get("inputs", [])
              if i.get("link") is not None}
    names = [n for n in all_names if n not in linked]
    vals = row.get("widgets_values") or []
    return dict(zip(names, vals)), vals[len(names):]


SCHEMAS = CW.load_schemas()
D_NAMES = director_widgets(SCHEMAS)
print("\n== ①b H3Director 有 %d 个控件槽，交付相关的：%s =="
      % (len(D_NAMES), [n for n in D_NAMES
                        if any(k in n for k in ("codec", "crf", "preset"))]))
check("out_codec" in D_NAMES and "seg_cache_codec" in D_NAMES and "crf" in D_NAMES,
      "按名字取编码器三件套，不靠数组下标")

for label, path in WORKFLOWS.items():
    print("\n== ② %s ==" % label)
    data = json.load(open(path, encoding="utf-8"))
    sparse = node(data, "BlockSparseAttention")
    backend = node(data, "ModelAttentionBackend")
    lowmem = node(data, "MiniMaxLowVRAMAttention")
    chunkff = node(data, "MiniMaxChunkFeedForward")
    director = node(data, "H3Director")
    check(sparse is not None, "图里有 BlockSparseAttention")
    wv = list((sparse or {}).get("widgets_values") or [])
    check([float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x
           for x in wv] == SPARSE_WANTED,
          "稀疏配置 = %s（实测甜点，别回出厂默认）" % (SPARSE_WANTED,))
    check(backend is not None and (backend.get("widgets_values") or [""])[0]
          == "comfy kitchen attention",
          "dense 兜底是 comfy kitchen attention（实测 2.85x，L2 0.017）")
    check(lowmem is not None and (lowmem.get("widgets_values") or [0])[0] == 4,
          "head_chunks=4（1→4 省 260 MB，4→14 不再省，耗时只差 0.6%）")
    check(chunkff is not None, "MiniMaxChunkFeedForward 还在链上（FFN 分块是等价变换）")
    # 链路顺序：稀疏包在 int8 外面，int8 在 head 分块外面
    check(src_of(data, sparse) is backend, "稀疏的上游就是 int8 后端 → 不生效时退回 int8")
    check(src_of(data, backend) is lowmem, "int8 的上游就是 head 分块 → 分块对兜底也生效")
    settings = node(data, "H3ChainSettings")
    check(src_of(data, settings, "model") is sparse,
          "H3ChainSettings.model 来自稀疏节点（链路没被绕过）")
    # 步间缓存：本轮我先犯了"这机器没装 TeaCache"的错（grep 了已安装包名，没 grep
    # marquee_director/teacache.py）。钉住"包自己带着它 + 两份图的阈值就是有值"，
    # 下次谁再按"要装第三方"给建议，这里先红。
    thresh = ((settings or {}).get("widgets_values_named") or {}).get("teacache_thresh")
    check(os.path.exists(os.path.join(PKG, "marquee_director", "teacache.py")),
          "TeaCache 在包内（marquee_director/teacache.py），不是外接节点")
    check(thresh == TEACACHE[label],
          "%s：teacache_thresh=%s（改动它 = 进 segment_key = 全量重渲，必须显式改）"
          % (label, thresh))    # 交付编码：av1 出片必须配无损段缓存（否则"成片糊了"查不出是渲染还是编码）
    dv, tail = director_values(director, D_NAMES)
    codec, cache = dv.get("out_codec"), dv.get("seg_cache_codec")
    check(not (codec == "av1") or cache == "ffv1",
          "%s：out_codec=%s / 段缓存=%s（av1 出片只有配 ffv1 边车才谈得上"
          "「二次真值」，h264 快速档不受此约束）" % (label, codec, cache))
    check(codec in ("av1", "h264") and isinstance(dv.get("crf"), int)
          and dv.get("crf") <= 18,
          "%s：crf=%s 在交付档（≤18），不是随手留的 23 默认" % (label, dv.get("crf")))
    if label == "quality_20step":
        check(codec == "av1" and cache == "ffv1" and dv.get("crf") == 12
              and str(dv.get("av1_preset")) == "6",
              "quality 图交付档钉死 av1/ffv1/crf12/preset6（第 29 轮量的那组）")
    check(all(str(t) == "" for t in tail),
          "%s：数组末尾多出的 %s 只是前端的空串占位，没藏第 32 个真控件" % (label, tail))

print("\n== ⑥ 桌面副本与包内副本不许漂 ==")
if os.path.exists(DESKTOP):
    desk = json.load(open(DESKTOP, encoding="utf-8"))
    ship = json.load(open(WORKFLOWS["quality_20step"], encoding="utf-8"))
    for ntype in ("BlockSparseAttention", "ModelAttentionBackend",
                  "MiniMaxLowVRAMAttention", "MiniMaxChunkFeedForward",
                  "H3ChainSettings"):
        a = (node(desk, ntype) or {}).get("widgets_values")
        b = (node(ship, ntype) or {}).get("widgets_values")
        check(a == b, "%s：桌面与包内一致 %s" % (ntype, a))
    da = (node(desk, "H3Director") or {}).get("widgets_values")
    db = (node(ship, "H3Director") or {}).get("widgets_values")
    check(da == db, "H3Director 的控件值桌面与包内一致")
else:
    print("     SKIP 桌面副本不存在（换机器的正常情况）：%s" % DESKTOP)

print("\n== ⑦ 两份出厂图的分工（回答「本机跑哪份」用的就是这张表）==")
# 这两份加载的是**同一个** w6a8 TurboFusion merge（UNETLoader 同一文件），画质天花板
# 相同，差别全在控件。这里把差异钉住：谁哪天顺手把交付档或多视图拆分改了，表就红。
rows = {}
for label, path in WORKFLOWS.items():
    d = json.load(open(path, encoding="utf-8"))
    dir_named = ((node(d, "H3Director") or {}).get("widgets_values_named") or {})
    sch_named = ((node(d, "H3ChainSettings") or {}).get("widgets_values_named") or {})
    sched = node(d, "BasicScheduler") or {}
    rows[label] = {
        "steps": (sched.get("widgets_values") or [None, None])[1],
        "步数可切": node(d, "LazySwitch") is not None,
        "teacache": sch_named.get("teacache_thresh"),
        "unload_every": dir_named.get("unload_every"),
        "out_codec": dir_named.get("out_codec"),
        "crf": dir_named.get("crf"),
        "seg_cache": dir_named.get("seg_cache_codec"),
        "multiview": dir_named.get("ref_multiview"),
        "view_budget": dir_named.get("ref_view_budget"),
    }
    print("  %-14s %s" % (label, json.dumps(rows[label], ensure_ascii=False)))
check(rows["quality_20step"]["steps"] == 20 and rows["turbofusion8"]["steps"] == 10,
      "步数：quality=20 固定 / turbo=10（经 ⑤-7 开关，另一支是 20）")
check(rows["quality_20step"]["multiview"] == "replace"
      and rows["turbofusion8"]["multiview"] == "off",
      "多视图拆分只在 quality 那份开着（第 29 轮的 3.1x 有效像素那颗）")
check(rows["turbofusion8"]["out_codec"] == "av1"
      and rows["turbofusion8"]["seg_cache"] == "ffv1"
      and rows["turbofusion8"]["crf"] == 14,
      "turbo 那份已统一到 av1/ffv1 交付（第 31 轮）—— 剩下的有意差异是 crf 14 对 12")
check(all(r["teacache"] == 0.0 for r in rows.values()),
      "两份的 teacache_thresh 都显式为 0：交付段和粗筛段都不缓存。★ 这里曾经是"
      "「都非 0」（0.1/0.15），0.15 那份实测只真跑 4~5 步 —— 粗筛档当时被我判成"
      "「可以接受」，而用户看到的成片就是它出的。")

print("\n== ⑧ 底板 ↔ ③-2 LoRA 必须成对（第 31 轮撞出来的：存盘与在跑的图漂了）==")
# 官方 int8 convrot 底板**没内置** Turbo-Fusion → flex ref2va LoRA 是必需项（强度 1.0，
# ③-3 切到吃 LoRA 那一支）；w6a8 TurboFusion 合并反过来（LoRA 冗余 → 强度 0 或直接不接）。
# 混搭的两种下场都在这台机器上真出现过：int8 + 零强度/没接线 = 丢 ref2va 参考控制，
# w6a8 + 强度 1.0 = 白付 1.82 GiB 映射还叠加两次同类微调。日志的硬证据是
# 「15240MB Staged. 0 patches」对「19995MB Staged. 208 patches」。
def named_of(data, ntype, key):
    row = node(data, ntype)
    return ((row or {}).get("widgets_values_named") or {}).get(key)


def lora_switch_of(data):
    """③-3 那个开关：按标题认，不按出现顺序（图里有三个 LazySwitch）。"""
    sw = next((n for n in data["nodes"] if n.get("type") == "LazySwitch"
               and "LoRA" in str(n.get("title") or "")), None)
    return ((sw or {}).get("widgets_values_named") or {}).get("switch")


BASE_PIN = {
    "quality_20step": "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_"
                      "realism_pruned_w6a8_g32.safetensors",
    "turbofusion8": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
}

for label, path in WORKFLOWS.items():
    d = json.load(open(path, encoding="utf-8"))
    base = named_of(d, "UNETLoader", "unet_name") or ""
    strength = named_of(d, "LoraLoaderModelOnly", "strength_model")
    has_lora = node(d, "LoraLoaderModelOnly") is not None
    pick = lora_switch_of(d)
    print("  %-14s base=%s… strength=%s switch=%s"
          % (label, base[:28], strength, pick))
    check(base == BASE_PIN[label],
          "%s：底板就是 %s（换底板 = 换画质天花板，得连着 ③-2/③-3 一起改）"
          % (label, BASE_PIN[label]))
    if "int8" in base:
        check(has_lora and strength == 1.0 and pick is not False,
              "%s：int8 底板配 ③-2 强度 1.0 且 ③-3 吃 LoRA（否则参考控制丢失）" % label)
    else:
        check(not has_lora or strength == 0.0 or pick is False,
              "%s：w6a8 TurboFusion 底板的 LoRA 必须旁路（强度 0 或 ③-3 切直连），"
              "不然映射白付" % label)

if os.path.exists(DESKTOP):
    desk_d = json.load(open(DESKTOP, encoding="utf-8"))
    check(named_of(desk_d, "UNETLoader", "unet_name")
          == named_of(json.load(open(WORKFLOWS["quality_20step"], encoding="utf-8")),
                      "UNETLoader", "unet_name"),
          "桌面副本与包内 quality 图**底板同名**（⑥ 那张表从前不比 UNETLoader，"
          "本轮的 int8 误同步就是它放过去的）")

print()
if fails:
    print("%d 条失败" % len(fails))
    sys.exit(1)
print("全绿：控件顺序由 schema 推导 + 三份副本甜点值一致 + 加速链路顺序不可绕过 + 底板与 LoRA 成对")
