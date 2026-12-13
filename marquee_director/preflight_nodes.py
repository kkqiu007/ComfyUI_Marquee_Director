# -*- coding: utf-8 -*-
"""H3Preflight —— 把面板上的「体检」也做成一个可接线节点。

为什么单独成节点而不是只在面板里放个按钮
----------------------------------------
面板里的体检是**交互**（点一下、看结果）；节点里的体检是**流程**（可以在
Queue 前先跑、可以把结论接到 downstream 做判断、可以写进运行报告）。两者
共用 :mod:`marquee_director.preflight` 的同一份判定逻辑，不会出现「面板说
OK、节点说不行」的双向真相。

ComfyUI 会缓存输入未变的节点，所以这里必须留一个 ``refresh_token``：用户
改一下这个值（或接一个随机数）就是明确要求重新体检。这不是多余控件，而是
ComfyUI 执行模型的客观要求 —— 没有它，装好模型后节点仍会返回上次那份
「缺模型」的旧结论。
"""

from __future__ import annotations

import json

from comfy_api.latest import io

from .nodes import CATEGORY
from .preflight import collect, format_report


class H3PreflightNode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3Preflight",
            display_name="H3 渲染前体检（环境/模型/时钟）",
            category=CATEGORY,
            # 体检节点的输出常只用于阅读（或悬空），标成 output node 才不会被
            # ComfyUI 当成"没有产出的死枝"在执行前裁掉。
            is_output_node=True,
            description=(
                "只读体检：Python / ComfyUI 版本、官方 H3 核心节点、多帧 Guide "
                "支持、模型文件、双时钟段长网格、输出目录与编解码依赖。\n\n"
                "不加载模型、不写文件、不泄露路径或会话名 —— 只回状态、文件名 "
                "与修复建议。面板「诊断」页签调用的是同一套逻辑。\n\n"
                "★ 改 refresh_token 才是重新体检：ComfyUI 会缓存输入未变的节点。"
            ),
            inputs=[
                io.Int.Input(
                    "refresh_token", default=0, min=0, max=0x7fffffff,
                    advanced=True,
                    tooltip="改动这个值 = 重新体检一次。ComfyUI 会缓存输入未变的节点，"
                            "不改动时重复 Queue 拿到的是上次结果。",
                ),
            ],
            outputs=[
                io.String.Output("status", display_name="体检结论"),
                io.String.Output("report", display_name="体检报告"),
                io.String.Output("report_json", display_name="体检报告JSON"),
            ],
        )

    @classmethod
    def execute(cls, refresh_token=0):
        report = collect()
        return io.NodeOutput(
            str(report.get("status", "unknown")),
            format_report(report),
            json.dumps(report, ensure_ascii=False, sort_keys=True),
        )


def register_with_extension(ext):
    """Return node classes for MarqueeDirectorExtension.get_node_list()."""
    return [H3PreflightNode]
