# -*- coding: utf-8 -*-
"""回放带内 / 带外的逐帧运动量 —— 判「接缝后第一帧突然加速」是不是锚定造成的。

成片上量到的是（tools/check_joins.py + join_look.py，544x960@24，接缝帧号见
cut_frame）：
    join1 切点 294：|293-294| = 0.0188（段内中位数同量级）
                    |294-295| = 0.1155  ← 切点后**第二对**才是尖峰（5.8 倍）
    join2 切点 447：|446-447| = 0.0288
                    |447-448| = 0.1558  ← 同样形态，且亮度在这一对跳了 0.09
    join3 切点 753：|752-753| = 0.0695  ← 这道是**切点本身**跳（3.4 倍）
    join4 切点 1059：0.0312 vs 局部 0.0297 —— 正常
成片里回放带已经被裁掉，看不到带内的运动形状，所以回到**未裁剪的分段文件**上量：
  · 带内（frame 0..38）逐帧 MAD 若接近 0 → 模型把回放**冻成静止画**，动作没被重
    演，切点后又得把欠下的运动一次性补上 → join1/join2 的「切点后第二对尖峰」
  · 带内 MAD 与段内正常运动同量级 → 回放是**真重演**，尖峰另有原因（内容跳）
这两种在成片上看起来一模一样（都是接缝附近一跳），修法完全不同，必须在带内量。

跑法：PYTHONIOENCODING=utf-8 python band_edge.py
"""

import json
import os

import numpy as np

SESSION = (r"D:\ComfyUI_windows_portable\ComfyUI\output\h3_continuous"
           r"\曹贼的性价比_影视级运镜_连续衔接版\PROJECT_NAME_FIX3")
BAND = 39
FPS = 24


def gray(path, upto=120):
    import av
    frames = []
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "video")
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i >= upto:
                break
            frames.append(frame.to_ndarray(format="gray")[::2, ::2]
                          .astype(np.float32) / 255.0)
    return np.stack(frames)


def prof(arr):
    return np.abs(np.diff(arr, axis=0)).mean(axis=(1, 2))


def main():
    out = []
    for i in (1, 2, 3, 4, 5):
        path = os.path.join(SESSION, "seg_%02d.mp4" % i)
        arr = gray(path)
        p = prof(arr)
        whole = float(np.median(p))
        row = {"seg": i, "frames": int(arr.shape[0]),
               "median_all": round(whole, 4)}
        if i == 1:
            tail = p[-BAND - 2:-1]
            row["tail_band_zone"] = [round(float(x), 4) for x in tail]
            row["tail_median"] = round(float(np.median(tail)), 4)
        if i > 1:
            band = p[:BAND]
            after = p[BAND:BAND + 12]
            body = p[BAND:max(arr.shape[0], BAND + 2)]
            row["band_median"] = round(float(np.median(band)), 4)
            row["band_median_over_body_median"] = round(
                float(np.median(band)) / (float(np.median(body)) or 1e-9), 3)
            row["band_profile"] = [round(float(x), 4) for x in band]
            row["first12_after_band"] = [round(float(x), 4) for x in after]
            row["max_after_band"] = round(float(after.max()), 4)
            row["argmax_after_band"] = int(BAND + int(np.argmax(after)))
            row["band_last6"] = [round(float(x), 4) for x in band[-6:]]
        out.append(row)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "band_edge.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
