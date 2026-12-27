# -*- coding: utf-8 -*-
"""钉住两份现役工作流的加速链路、交付档位、底板↔LoRA 配对与核心参数不变量。

现役工作流（2 份）：
- ``workflows/h3_director_integrated_fast_quality_optimized_v6_dense_only.json``
  （Flex Ref2VA 6+1 步快速档 / W6A8 TurboFusion 8 步质量档，dense-only 稳态主图）
- ``workflows/h3_director_integrated_dmad_8step_8gb.json``
  （DMAD 8step full_critic LoRA + MiniMaxH3SigmaShift(12, 2) + simple 8 步 8GB 专用图）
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
    "v6_dense_only": os.path.join(
        PKG, "workflows",
        "h3_director_integrated_fast_quality_optimized_v6_dense_only.json"),
    "dmad_8step_8gb": os.path.join(
        PKG, "workflows",
        "h3_director_integrated_dmad_8step_8gb.json"),
    "dmad_8step_selflift_8gb": os.path.join(
        PKG, "workflows",
        "h3_director_integrated_dmad_8step_selflift_8gb.json"),
}

# dense-only 基线图统一使用 min_tokens=1048576；SelfLift 专用图高分阶段启用 Spark-Attn 25%
SPARSE_WANTED = ["sol-attn", 1.0, 0.2, 1.0, "", 1048576, 256, "exact_kv_and_rows", True]
SPARSE_SELFLIFT_WANTED = ["spark-attn", 25.0, 0.0, 1.0, "", 36000, 0, "exact_kv_and_rows", True]
WIDGET_TYPES = {"STRING", "INT", "FLOAT", "BOOLEAN", "COMBO", "COMFY_DYNAMICCOMBO_V3"}

fails = []


def check(cond, msg):
    if cond:
        print("  OK   " + msg)
    else:
        print("  FAIL " + msg)
        fails.append(msg)


def load(relpath):
    path = os.path.join(CW._comfy_root(), relpath)
    name = os.path.splitext(os.path.basename(path))[0]
    ld = importlib.machinery.SourceFileLoader(name, path)
    sp = importlib.util.spec_from_loader(name, ld)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    ld.exec_module(mod)
    return mod


def widget_order(cls, chosen="sol-attn"):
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


def node(data, ntype, nid=None):
    for n in data.get("nodes", []):
        if n.get("type") == ntype and (nid is None or n.get("id") == nid):
            return n
    return None


def src_of(data, node_row, socket="model"):
    by_id = {n["id"]: n for n in data["nodes"]}
    for inp in node_row.get("inputs", []):
        if inp.get("name") == socket and inp.get("link") is not None:
            link = next((l for l in data["links"] if l and l[0] == inp["link"]), None)
            if link:
                return by_id.get(link[1])
    return None


def named_of(row, key):
    return ((row or {}).get("widgets_values_named") or {}).get(key)


print("== ① 稀疏节点的控件顺序（活的 schema 推导）==")
NSA = load(os.path.join("comfy_extras", "nodes_sparse_attention.py"))
order = widget_order(NSA.BlockSparseAttention)
check(len(order) == len(SPARSE_WANTED),
      "schema 推导出 %d 个控件槽，与 %d 个值等长" % (len(order), len(SPARSE_WANTED)))
check(order[0] == "selection" and "sol-attn.tau" in order,
      "selection 在第一槽，且 sol-attn 展开出 tau 子槽")
spark_order = widget_order(NSA.BlockSparseAttention, "spark-attn")
check(len(spark_order) == len(SPARSE_SELFLIFT_WANTED) and "spark-attn.keep_percent" in spark_order,
      "spark-attn 展开出 9 个槽位且含 keep_percent 子槽")

SCHEMAS = CW.load_schemas()
D_NAMES = [name for w in SCHEMAS["H3Director"]["widgets"]
           for name in CW.widget_slots(w)]
check("out_codec" in D_NAMES and "seg_cache_codec" in D_NAMES and "crf" in D_NAMES,
      "按名字取 H3Director 编码器三件套")

for label, path in WORKFLOWS.items():
    print("\n== ② %s ==" % label)
    data = json.load(open(path, encoding="utf-8"))
    sparse = node(data, "BlockSparseAttention")
    backend = node(data, "ModelAttentionBackend")
    lowmem = node(data, "MiniMaxLowVRAMAttention")
    chunkff = node(data, "MiniMaxChunkFeedForward")
    settings = node(data, "H3ChainSettings", 9)
    director = node(data, "H3Director", 700)
    clip = node(data, "CLIPLoader", 4)
    save_vid = node(data, "SaveVideo", 18)

    check(sparse is not None, "图里有 BlockSparseAttention")
    wv = [float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x
          for x in (sparse.get("widgets_values") or [])]
    if label == "dmad_8step_selflift_8gb":
        check(wv == SPARSE_SELFLIFT_WANTED, "SelfLift 稀疏配置为 Spark-Attn 25%% (min_tokens=36000): %s" % (wv,))
    else:
        check(wv == SPARSE_WANTED, "稀疏配置为 dense-only 稳态: %s" % (wv,))
    check(backend is not None and (backend.get("widgets_values") or [""])[0] == "comfy kitchen attention",
          "注意力后端为 comfy kitchen attention")
    check(lowmem is not None and (lowmem.get("widgets_values") or [0])[0] == 4,
          "MiniMaxLowVRAMAttention head_chunks=4")
    check(chunkff is not None, "MiniMaxChunkFeedForward 在链上")
    check(src_of(data, sparse) is backend, "稀疏上游是注意力后端")
    check(src_of(data, backend) is lowmem, "注意力后端上游是 LowVRAM 分块")
    check(src_of(data, settings, "model") is sparse, "H3ChainSettings.model 来自稀疏节点")
    check(save_vid is not None and src_of(data, save_vid, "video") is director,
          "SaveVideo #18 直连 H3Director #700 video 输出")

    check(named_of(clip, "clip_name") == "qwen3vl_32b_minimax_h3_learned_compact_w4w6int8.safetensors"
          and "nvfp4" not in str(clip.get("title") or "").lower(),
          "CLIPLoader #4 加载 w4w6int8 且标题无误导 nvfp4 字样")
    check(named_of(settings, "teacache_thresh") == 0.0, "teacache_thresh=0.0")
    check(named_of(settings, "drift_arrest") == 0.0, "drift_arrest=0.0")
    check(named_of(settings, "seam_remask") is False, "seam_remask=False")
    check(named_of(settings, "ref_image_size") == "max", "H3ChainSettings ref_image_size='max'")
    check(named_of(director, "handoff_seconds") == 1.625, "handoff_seconds=1.625 (17k+5 ∩ 3n)")
    check(named_of(director, "stabilize") == 0.35, "stabilize=0.35")
    check(named_of(director, "ref_image_size") == "1024", "H3Director ref_image_size='1024'")
    check(named_of(director, "ref_multiview") == "replace", "ref_multiview='replace'")
    check(named_of(director, "out_codec") == "av1", "out_codec='av1'")
    check(named_of(director, "seg_cache_codec") == "ffv1", "seg_cache_codec='ffv1'")
    check(float(named_of(director, "crf")) == 10.0, "crf=10.0")
    check(named_of(node(data, "UNETLoader", 2), "unet_name") == "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
          "快速档底板为 int8_convrot")
    check(named_of(node(data, "UNETLoader", 752), "unet_name")
          == "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w6a8_g32.safetensors",
          "质量档底板为 w6a8 TurboFusion")

    if label == "v6_dense_only":
        check(named_of(node(data, "LoraLoaderModelOnly", 3), "lora_name") == "pika_h3_flex_ref2va_v1_bf16.safetensors"
              and named_of(node(data, "LoraLoaderModelOnly", 3), "strength_model") == 1.0,
              "v6_dense_only 配 Flex Ref2VA LoRA (1.0)")
        check(node(data, "ManualSigmas", 8) is not None, "v6_dense_only 快速档使用 ManualSigmas #8")
        check(named_of(settings, "sigma_extra_steps") == 1, "v6_dense_only sigma_extra_steps=1")
    else:
        check(named_of(node(data, "LoraLoaderModelOnly", 3), "lora_name") == "dmad_minimax_h3_8step_full_critic_comfyui.safetensors"
              and named_of(node(data, "LoraLoaderModelOnly", 3), "strength_model") == 1.0,
              "dmad_8step_8gb 配 DMAD 8step full_critic LoRA (1.0)")
        shift = node(data, "MiniMaxH3SigmaShift", 909)
        check(shift is not None and shift.get("widgets_values") == [12.0, 2.0],
              "dmad_8step_8gb 含 MiniMaxH3SigmaShift #909 [12.0, 2.0]")
        sched = node(data, "BasicScheduler", 8)
        check(sched is not None and sched.get("widgets_values") == ["simple", 8, 1],
              "dmad_8step_8gb 快速档使用 BasicScheduler #8 ['simple', 8, 1]")
        check(named_of(settings, "sigma_extra_steps") == 0, "dmad_8step_8gb sigma_extra_steps=0")

print()
if fails:
    print("%d 条失败" % len(fails))
    sys.exit(1)
print("全绿：两份现役工作流加速链、标题、交付档位、底板↔LoRA 与参数不变量全部一致")
