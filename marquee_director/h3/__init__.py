# -*- coding: utf-8 -*-
"""T2 层 —— 与 ComfyUI 核心（torch / comfy / comfy_extras）相关的一切。

分包时把"碰核心"的语句全部收到这里，为的是把两件本来散落在 30 个模块里的事集中：

1. **版本门槛只报一次。** 本包要求 ComfyUI ≥ 0.34.0（有 ``MiniMaxH3AddGuide``）。
   以前这条检查住在 ``common`` 顶部，于是任何只想要一个 ``log()`` 的纯 DSP 模块也得
   先满足它 —— 装不上、也测不了，离线测试只能靠往 ``sys.modules`` 里塞替身来短路。
2. **核心符号有唯一出口。** 上游改了名字或改了语义，只有这里需要动。

模块分工：

    h3/core_nodes.py   转发核心的 H3 节点与常量（``FRAME_RESCALE`` 等）
    h3/probe.py        对核心能力做**探测**（多帧 guide 是否被支持）
    h3/vram.py         显存 / 内存簿记（驱逐死槽、清预取队列、读可用内存）
    h3/tensors.py      在 torch 张量 / AUDIO dict 上做的剪裁

本层**不做**的事：不 patch 核心文件。运行时的补丁（文本编码器预取）住在
``te_prefetch.py``，理由写在那里的 docstring 里。
"""
