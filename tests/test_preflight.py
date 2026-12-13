# -*- coding: utf-8 -*-
"""preflight 的纯逻辑回归 —— 不需要 ComfyUI / torch / av 即可运行。

运行：python tests/test_preflight.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SPEC = importlib.util.spec_from_file_location(
    "md_preflight", os.path.join(PKG, "marquee_director", "preflight.py"))
pf = importlib.util.module_from_spec(SPEC)
sys.modules["md_preflight"] = pf
SPEC.loader.exec_module(pf)

_fails = []


def check(cond, msg):
    if not cond:
        _fails.append(msg)
        print("  FAIL " + msg)


def good_context():
    return {
        "python": "3.12.7",
        "comfy": "0.42.1",
        "core_nodes": set(pf.REQUIRED_CORE_NODES) | set(pf.OPTIONAL_CORE_NODES),
        "models": {
            "diffusion_models": ["minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                                 "minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
            "vae": ["minimax_h3_video_vae_fp16.safetensors",
                    "minimax_h3_audio_vae_fp32.safetensors"],
            "text_encoders": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        },
        "output": {"path": "/ignored", "writable": True,
                   "free_bytes": 100 * 1024 ** 3},
        "codec": {"av": True, "torch": True},
        # 高分辨率解码路径：None = 未设环境变量 = 默认 3 路中值解码 = OK。
        "decode": None,
        # 可选依赖：两项都在 → 体检全绿；缺任一项只是 warn（功能静默降级）。
        "optional": {"rapidocr": True, "scenedetect": True},
        "clip_guides": True,
        "clock": {
            "chain_length": lambda n: 39 if n <= 39 else 39 + ((n - 39 + 50) // 51) * 51,
            "guide_length_up": lambda n: 39 if n <= 39 else n + (5 - n % 17) % 17,
            "on_both_clocks": lambda n: n % 17 == 5 and n % 3 == 0,
        },
    }


def main():
    # ① 版本判定边界
    check(pf.check_python("3.9.9")["status"] == pf.ERROR, "Python 3.9 必须报错")
    check(pf.check_python("3.10.0")["status"] == pf.OK, "Python 3.10 必须放行")
    check(pf.check_python(None)["status"] == pf.UNKNOWN, "缺版本应为 unknown")
    check(pf.check_comfy("0.33.0")["status"] == pf.ERROR, "0.33 必须报错")
    check(pf.check_comfy("0.34.0")["status"] == pf.OK, "0.34 必须放行")
    check(pf.check_comfy("v0.42.1+desktop")["status"] == pf.OK,
          "带前缀/后缀的版本号应能解析")
    print("PASS ① 版本判定边界")

    # ② 节点 / guide / 模型 / 时钟 / 输出 / 依赖
    check(pf.check_core_nodes(set())["status"] == pf.ERROR, "缺核心节点必须报错")
    check(pf.check_core_nodes(None)["status"] == pf.UNKNOWN, "无法枚举应降级")
    check(pf.check_clip_guides(False)["status"] == pf.ERROR, "半更新必须报错")
    check(pf.check_clip_guides(None)["status"] == pf.UNKNOWN, "探测失败应 unknown")
    check(pf.check_models({"diffusion_models": [], "vae": [], "text_encoders": []})[
        "status"] == pf.WARN, "缺模型应为 warn 而不是 error")
    bad_clock = dict(good_context()["clock"])
    bad_clock["guide_length_up"] = lambda n: 22
    check(pf.check_clock(bad_clock)["status"] == pf.ERROR,
          "回放窗向下取 22 帧必须报错（历史 P1）")
    check(pf.check_output_dir({"writable": False, "free_bytes": 10**12})[
        "status"] == pf.ERROR, "不可写必须报错")
    check(pf.check_output_dir({"writable": True, "free_bytes": 10**9})[
        "status"] == pf.ERROR, "低于 5GB 必须报错")
    check(pf.check_codec({"av": True, "torch": False})["status"] == pf.ERROR,
          "缺依赖必须报错")
    check(pf.check_optional({"rapidocr": True, "scenedetect": True})["status"] == pf.OK,
          "可选依赖齐全应为 ok")
    check(pf.check_optional({"rapidocr": False, "scenedetect": True})["status"] == pf.WARN,
          "缺质检依赖只应 warn（还能出片）")
    check(pf.check_optional(None)["status"] == pf.UNKNOWN, "探测不到应为 unknown")
    print("PASS ② 各检查项判定")

    # ③ 报告契约 + 隐私
    report = pf.collect(good_context())
    check(report["schema_version"] == pf.SCHEMA_VERSION, "schema_version 错误")
    check(report["status"] == pf.OK, "全绿上下文应返回 ok，实际 %s" % report["status"])
    check(len(report["checks"]) == 10, "应有 10 条检查，实际 %d" % len(report["checks"]))
    check(sum(report["counts"].values()) == len(report["checks"]), "计数不闭合")
    ids = [c["id"] for c in report["checks"]]
    check(len(ids) == len(set(ids)), "check id 有重复")
    for c in report["checks"]:
        check(set(("id", "label", "status", "detail", "fix", "severity")) <= set(c),
              "check 字段缺失：%s" % c.get("id"))
    blob = json.dumps(report, ensure_ascii=False)
    for secret in ("C:\\\\Users", "/home/", ".ssh", "id_rsa"):
        check(secret not in blob, "报告泄露了路径信息：%s" % secret)
    print("PASS ③ 报告契约与隐私边界")

    # ④ 坏上下文也不能让体检崩掉
    report2 = pf.collect({
        "python": "3.11", "comfy": None, "core_nodes": None,
        "models": None, "output": None, "codec": None,
        "clip_guides": None, "clock": None,
    })
    check(report2["status"] in (pf.UNKNOWN, pf.ERROR), "坏上下文应降级而不是 ok")
    check(isinstance(pf.format_report(report2), str) and "体检" in
          pf.format_report(report2), "文本报告格式异常")
    print("PASS ④ 降级路径")

    if _fails:
        print("\nFAILED %d 项" % len(_fails))
        sys.exit(1)
    print("\nALL PASS · preflight")


if __name__ == "__main__":
    main()
