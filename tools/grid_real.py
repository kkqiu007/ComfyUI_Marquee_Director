# -*- coding: utf-8 -*-
"""把**节点自己的** 16px 网格质检喂真实成片分段：交付代码在实拍素材上到底说什么。

用户三轮投诉里有"画面有小方块"。§10 已经判定网格来自**进编码器之前**的像素（VAE 解码侧），
依据是当时那批段；本轮换了素材（PROJECT_NAME_FIX3 五段 + 拼接成片），也换了**更狠的估计量**
（`tools/grid_fundamental.py`：把"8 的奇数倍线"单独分组称重），所以要确认出厂函数说的是
同一件事 —— 它只量暗部、周期固定 16，口径不同，结论必须同向，否则就是我的探针在骗人。

配对实验刻意做成"同一批像素"：``PROJECT_NAME_FIX3@0:294`` 与 ``seg_01`` 是**同一批帧**
（拼接裁的是段首回放窗，第一段没有窗），只差**多过一遍编码**（段 crf10 → 成片 FILM_CRF）。
这个差值才是"第二遍编码加了多少方块"的直接答案。

加载走 `astpull`（闭包自动带全顶层名字）：手写名单已经咬人三次，见那个文件的开头。
跑法::

    D:/.../python_embeded/python.exe tools/grid_real.py seg_01 "PROJECT_NAME_FIX3@0:294"
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from astpull import pull    # noqa: E402

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")

ns = pull(os.path.join(PROJ, "marquee_director", "engine.py"),
          ("dark_grid_blocking", "dark_grid_note"),
          base={"math": math, "torch": torch})


def decode_uint8(mp4, start=0, stop=None):
    """按帧区间解码成 uint8。★ 整片一次进内存是 1263×544×960×3 ≈ 2.0 GB，
    `check_joins.py` 那轮就是这么 OOM 的（docs §21.1），所以支持区间。"""
    import av
    frames = []
    with av.open(mp4) as container:
        st = next(s for s in container.streams if s.type == "video")
        st.thread_type = "AUTO"
        for i, fr in enumerate(container.decode(st)):
            if i < start or (stop is not None and i >= stop):
                continue
            frames.append(torch.from_numpy(fr.to_ndarray(format="rgb24")))
    return torch.stack(frames)


want = sys.argv[1:] or ["seg_%02d" % (i + 1) for i in range(5)]
print("出厂门槛：周期 %d px，暗部 luma < %g，每方向样本下限 %d 对"
      % (ns["GRID_STEP"], ns["GRID_DARK_LEVEL"], ns["GRID_MIN_PAIRS"]))
# ★ `dark_grid_note` 是**渲染路径**和这个探针**共用**的输出函数，而两边吃的像素不同：
#   日志那行是进编码器之前的张量，下面每行是从 mp4 解出来的帧（多过一代 H.264）。
#   文案本身已经把两边都说清（见 engine.py 里那句"渲染路径这行量的是…"），这里再显式
#   提醒一次，免得把两个口径的数当成同一份像素对比（§21.4 / §21.10 第 14 条）。
print("★ 下面各行量的是**从 mp4 解出来的帧**，比渲染日志里同一函数那行多过一代编码"
      "（实测那一代只让比值动 ±0.07 且方向不定）—— 别把两个口径直接相减当成"
      "「第二遍编码加了多少方块」。")
prev = None
for name in want:
    # ``PROJECT_NAME_FIX3@0:294`` = 只量成片第 0--293 帧，与 seg_01 同一批像素。
    rng = None
    if "@" in name:
        name, rng = name.split("@", 1)
        lo, hi = rng.split(":")
        rng = (int(lo), int(hi))
    mp4 = name if os.sep in name else os.path.join(RUN, name + ".mp4")
    if not os.path.exists(mp4):
        print("%s: 没有文件" % name)
        continue
    images = decode_uint8(mp4, *(rng or (0, None)))
    m = ns["dark_grid_blocking"](images)
    del images
    tag = "" if not rng else "  帧 %d--%d" % rng
    if not m:
        print("==== %s%s: 暗部样本不足（返回 None，按『没测』处理）" % (name, tag))
        continue
    print("==== %s%s: %d 帧有效，横向 %.4f 纵向 %.4f 逐帧最大 %.4f"
          % (name, tag, m["frames"], m["x_median"], m["y_median"], m["max"]))
    if prev and prev[0] == m["frames"]:          # 只有帧数相同才谈得上配对
        print("     与上一行差（横向 %+.4f / 纵向 %+.4f）"
              % (m["x_median"] - prev[1], m["y_median"] - prev[2]))
    prev = (m["frames"], m["x_median"], m["y_median"])
    print("     LOG:", ns["dark_grid_note"](m))
