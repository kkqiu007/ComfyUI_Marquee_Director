# -*- coding: utf-8 -*-
"""T0 层 —— 与 torch / comfy 无关的纯逻辑。

这个包的存在意义是**把"能不能 import"和"显卡上有没有东西"解耦**：

    core/*      只依赖标准库。可以在没有 ComfyUI、没有 torch 的进程里被导入和测试。
    h3/*        碰 comfy / comfy_extras。
    chain/*     渲染与续跑编排（依赖上面两层）。
    nodes/*     ComfyUI 节点外壳（schema 声明 + execute 入口）。

以前这些全挤在 ``common.py`` 里，后果是具体的：``audio_master``、``cleanup``、
``dialogue_qc``、``wardrobe`` 这些只想要一个 ``log()`` 的模块，都要经由
``common`` 去 import torch 和 ``comfy_extras.nodes_minimax_h3`` —— 一个纯 DSP
模块因此装不上、测不了，离线测试只能靠往 ``sys.modules`` 里塞替身来短路它。

``tests/test_layering.py`` 会扫本层源码，出现 ``torch`` / ``comfy`` / ``folder_paths``
导入即失败。
"""
