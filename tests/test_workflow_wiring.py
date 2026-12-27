# -*- coding: utf-8 -*-
"""样例工作流不许把"节点自己不会读"的模型接进来 —— 一根线就是几 GB 提交内存。

背景（2026-12-05 现场，用户的渲染死在 ``UNETLoader``）::

    OSError: 页面文件太小，无法完成操作。 (os error 1455)

这不是核心节点的毛病：safetensors 的映射走 ``CreateFileMapping(SEC_COMMIT)``，
**整个文件的大小在建立映射那一刻就记进提交额**，不是用到才记。这台机器
提交上限 59.65 GB（32 GB 物理 + 自动管理的 27.9 GB 页面文件），而样例图同时映射：

| 加载器 | 文件 | GiB |
|---|---|---|
| UNETLoader | ``Minimax-H3-…-int8_convrot`` | 19.61 |
| CLIPLoader(32B) | ``qwen3vl_32b_minimax_h3_nvfp4_awq`` | 14.61 |
| CLIPLoader(8B) | ``qwen3vl_8b_int8_convrot`` | 8.71 |
| VAELoader ×2 | video int8 + audio fp32 | 3.18 |
| 合计 | | **46.11** |

实测 ``safe_open`` 建映射时就把整文件计入提交额（14.97 GiB 的 w6a8 -> +15.03 GB，
32B -> +14.64 GB，视频 VAE -> +2.62 GB；``get_tensor`` 只建视图，1148 个张量 0.14s
走完）。再加上 python 进程自身 ~5 GB 与别的程序 ~15 GB，这套图的峰值 ~66 GB，
而空闲提交上限只有 49.74 GB（18 GB 自动管理的页面文件）—— 所以**必须**先把页面文件
固定到 64 GB 左右。而其中那根 8.71 GB 的线是**纯浪费**：``H3ScriptTranslate`` 的
``enabled=False``、``model_source=openai_api``，``clip`` 又是 ``optional`` 输入，
节点运行时一次都不碰它，ComfyUI 却照样把整个 8B 文本编码器计入提交额。拔掉它是必要
的（省 8.71 GB），但不足以单独救回来（仍差 ~17 GB）。

所以这里钉两件事：

1. **样例图当前是干净的**（真文件，不是夹具）；把线塞回去必须报，且报出的 GB 与
   磁盘上的真实文件大小一致（否则"占多少"是编的）；
2. **判据三个方向都对**：该接时接了不报、该接时没接要报、不该接时接了要报 ——
   少一个方向，下一次工作流编辑就会把 8.7 GB 带回来。

跑法（ComfyUI 的内嵌解释器，离线，不需要 GPU）::

    python tests/test_workflow_wiring.py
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

SHIPPED_WORKFLOWS = [
    os.path.join(PKG, "workflows",
                 "h3_director_integrated_fast_quality_optimized_v6_dense_only.json"),
    os.path.join(PKG, "workflows",
                 "h3_director_integrated_dmad_8step_8gb.json"),
    os.path.join(PKG, "workflows",
                 "h3_director_integrated_dmad_8step_selflift_8gb.json"),
]

fails = []


def check(cond, msg):
    if cond:
        print("  OK   " + msg)
    else:
        print("  FAIL " + msg)
        fails.append(msg)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def node_by_id(data, nid):
    return next(n for n in data["nodes"] if n["id"] == nid)


def clip_graph(enabled, source, wired):
    """一张最小图：CLIPLoader(#1) → H3ScriptTranslate(#2)。"""
    return {
        "nodes": [
            {"id": 1, "type": "CLIPLoader",
             "widgets_values": ["qwen3vl_8b_int8_convrot.safetensors", "boogu",
                                "default"]},
            {"id": 2, "type": "H3ScriptTranslate",
             "inputs": [{"name": "clip", "type": "CLIP",
                         "link": 1 if wired else None},
                        {"name": "text", "type": "STRING", "link": None}],
             "widgets_values": [enabled, source]},
        ],
        "links": [[1, 1, 0, 2, 0, "CLIP"]] if wired else [],
    }


def problems(data):
    return CW.model_wiring_problems(data)


print("=== ① 判据三个方向 ===")
check(not problems(clip_graph(True, "local", True)),
      "启用英译 + 本地模式 + 接了线：不该报（误报会让人把有用的线拔了）")
check(bool(problems(clip_graph(False, "openai_api", True))),
      "关掉英译却仍接线：该报（这就是样例图当初的样子）")
check(bool(problems(clip_graph(True, "openai_api", True))),
      "开着英译但走 API，仍接线：该报（clip 在 API 模式下无人读）")
check(bool(problems(clip_graph(True, "local", False))),
      "本地模式却没接线：该报（运行时才炸，等于没有闸门）")

print("=== ①b 改法要针对差在哪个开关 ===")
# 用户实测的那份是 enabled=True + openai_api（翻译在跑，只是走 API）。这句如果只会说
# "把开关打开"，等于没给可执行的建议 —— 而它是决定用户下一步动作的那行字。
off = (problems(clip_graph(False, "openai_api", True)) or [u""])[0]
api = (problems(clip_graph(True, "openai_api", True)) or [u""])[0]
check(u"把开关打开" not in off and u"把「启用英译」打开" in off,
      "开关本身关着 → 建议打开它：%s" % off[-60:])
check(u"把「模型来源」切成 local" in api and "openai_api" in api,
      "开关开着但走 API → 建议切来源并点名现值：%s" % api[-60:])

print("=== ② 报的 GB 是真的 ===")
hit = problems(clip_graph(False, "openai_api", True))
text = hit[0] if hit else ""
name = "qwen3vl_8b_int8_convrot.safetensors"
real = CW._model_gib(name)
on_disk = None
for dirpath, _dirs, files in os.walk(os.path.join(CW._comfy_root(), "models")):
    if name in files:
        on_disk = os.path.getsize(os.path.join(dirpath, name)) / 2.0 ** 30
        break
# 换台机器/改过文件名，这个模型就不一定在了。缺文件只跳过对账，不算失败：
# 这条测试钉的是"报的字节数不许是编的"，不是"这台机器装了哪个 checkpoint"。
if on_disk is None:
    check(real is None, "模型文件不在本机时 _model_gib 返回 None，而不是猜一个数")
    print("  SKIP %s 不在 models/ 里 —— 跳过大小对账" % name)
else:
    check(abs(real - on_disk) < 1e-9,
          "_model_gib 与磁盘大小一致（%.2f GiB）" % on_disk)
    check(("%.2f GB" % on_disk) in text,
          "报文中出现的字节数就是真实文件大小：%s" % text[:80])

print("=== ③ 命名副本优先（数组会被前端截断/移位）===")
shifted = clip_graph(False, "openai_api", True)
shifted["nodes"][1]["widgets_values"] = ["openai_api", False]   # 数组是错位的
shifted["nodes"][1]["widgets_values_named"] = {"enabled": True,
                                               "model_source": "local"}
check(not problems(shifted),
      "命名副本说该接 → 以命名副本为准，不因数组移位误报")
shifted["nodes"][1]["widgets_values_named"] = {"enabled": False,
                                               "model_source": "local"}
check(bool(problems(shifted)), "命名副本说用不上 → 报")

print("=== ④ 样例工作流本体 ===")
for wf_path in SHIPPED_WORKFLOWS:
    wf_name = os.path.basename(wf_path)
    data = load(wf_path)
    check(not problems(data), "%s 干净（无白占提交内存的模型线）：%s"
          % (wf_name, problems(data)[:1]))
    n_tr = node_by_id(data, 743)
    clip_inp = next((i for i in n_tr.get("inputs", []) if i.get("name") == "clip"), {})
    check(clip_inp.get("link") is None, "%s 里 #743 H3ScriptTranslate 的 clip 未接线" % wf_name)

# 反向对照：在 v6_dense_only 内存副本中注入 CLIPLoader #742 并连到 #743.clip，必须被逮住。
back = json.loads(json.dumps(load(SHIPPED_WORKFLOWS[0])))
back["nodes"].append({
    "id": 742,
    "type": "CLIPLoader",
    "outputs": [{"name": "CLIP", "type": "CLIP", "links": [999]}],
    "widgets_values": ["qwen3vl_8b_int8_convrot.safetensors", "boogu", "default"],
})
nt = node_by_id(back, 743)
clip_in = next((i for i in nt.get("inputs", []) if i.get("name") == "clip"), None)
if clip_in is None:
    clip_in = {"name": "clip", "type": "CLIP", "link": 999}
    nt["inputs"].insert(0, clip_in)
else:
    clip_in["link"] = 999
back["links"].append([999, 742, 0, 743, 0, "CLIP"])
again = problems(back)
check(len(again) == 1 and "742" in again[0]
      and (("%.2f" % on_disk) in again[0] if on_disk else "GB" in again[0]),
      "线塞回去就报，且点名 742 与它占的字节数：%s" % (again[:1],))

print("=== ⑤ 规则不许变成僵尸（节点改名后没人发现）===")
src = ""
for root, _dirs, files in os.walk(os.path.join(PKG, "marquee_director")):
    for f in files:
        if f.endswith(".py"):
            try:
                src += open(os.path.join(root, f), encoding="utf-8",
                            errors="replace").read()
            except OSError:
                pass
for ntype, socket, _widgets, _need, _label in CW.MODEL_WIRING:
    check(('node_id="%s"' % ntype) in src,
          "%s 仍在包里注册，且仍声明 %r 这个槽位：%s"
          % (ntype, socket, ('"%s"' % socket) in src))

print()
if fails:
    print("%d 条失败" % len(fails))
    sys.exit(1)
print("全绿：模型连线规则 4 个方向 + 大小真实性 + 命名副本优先 + 样例图本体 + 僵尸规则")
