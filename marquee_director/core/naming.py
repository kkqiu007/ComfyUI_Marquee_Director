# -*- coding: utf-8 -*-
"""会话名 / 剧本名的归一化（T0，零依赖）。

``sanitize`` 原来住在 ``session.py``，而 ``common`` 里另抄了一份正则、两边靠 import
期的 monkey-patch 对齐 —— 那是**导入顺序相关**的：任何只导入 ``session`` 而未触发
``common`` 的路径都会拿到另一套规则，同一个名字算出两个目录，于是"渲染写 A、面板查
B"，表现为「断点渲染又从第 1 段开始」+ 修复节点报 ``segment 1 has no handoff clip``。

现在它住在最底层，``session`` 和 ``common`` 都从这里取**同一个函数对象**，谁先导入都
不影响结果（``tests/test_path_safety.py`` 断言的正是这个同一性）。
"""

from __future__ import annotations

import re

# 剧本名与会话名都拿不到时的兜底目录。**全包只有这一个兜底常量** —— 以前
# Director 兜到 ``my_chain``、存档节点兜到 ``h3_pack``，同一份没带 session_name
# 的分镜 JSON 会写进两个不同目录，面板因此查不到自己刚存的档。
UNNAMED = "h3_pack"

#: 边车提交标记的后缀。**存在期间 = 这一段正在提交**：读侧（
#: ``frames_cache.commit_pending``）只信 mp4，清理侧（``cleanup._session_done``）
#: 整个目录冻结。2026-12-13 03:21 就是清理侧只把它列进白名单不删、却照删旁边的
#: ``*.tmp`` 暂存边车，``os.replace`` 当场 ``FileNotFoundError`` —— 一个信号必须
#: 只有一个口径（同 v27/v35/v47/v51）。放在这里而不是 ``frames_cache``，是因为
#: 那个模块拉 numpy 与 torch，而清理钩子在 import 期就要拿到判据。
COMMIT_MARKER_SUFFIX = ".sidecars.pending"

# 自动版本号的词头：<剧本>/r1、<剧本>/r2 …
VERSION_PREFIX = "r"

# Windows 设备名。这些名字**即使带扩展名**也不能当目录名用：``os.makedirs``
# 不抛异常，但目录根本没被创建，之后每一次写段都变成 FileNotFoundError。
# 实测（2026-10-17 自检）：CON/COM1/aux/CON.txt 在本机反而能建出来，NUL 建不出来
# —— 正是这种"看运气"的差异最该在入口一刀切掉，而不是等某次渲染写到一半失败。
WIN_RESERVED = (
    {"CON", "PRN", "AUX", "NUL"}
    | {"COM%d" % i for i in range(1, 10)}
    | {"LPT%d" % i for i in range(1, 10)}
)

_MAX_NAME = 60


def sanitize(name: str) -> str:
    """把会话名 / 剧本名归一成一个安全的目录名。**全包唯一的归一化实现**。

    ★ 必须保留 CJK：会话名与剧本名常常就是中文片名
      （``曹贼的性价比_v18_en_v10``），保留它 = 磁盘上那个文件夹名就是人看得懂的片名。
      ``\\w`` 在 Python 3 下是 Unicode 的，已包含 CJK，不必另列 ``\\u4e00-\\u9fff``。
    """
    out = re.sub(r"[^\w.-]+", "_", (name or "").strip(), flags=re.UNICODE)
    out = re.sub(r"\.{2,}", "_", out)          # 绝不让会话名往上跳目录
    out = out.strip("._") or UNNAMED
    # ★ 先截断再清尾（2026-12-03）：以前是先 strip 后 cut，名字恰好截在第 60 位
    #   的点/下划线时，会留下 Windows 不接受、或以 "." 结尾的目录名（资源管理器能建，
    #   但部分 API / 打包工具会把它归一成另一个名字，断点续渲于是找不到原有目录）。
    out = out[:_MAX_NAME].strip("._") or UNNAMED
    # Windows 设备名兜底：只看第一个点之前的部分（CON.txt 同样是设备名）。
    # 加下划线前缀而不是替换 —— 前缀后仍可读，且不会与别的会话撞名。
    if out.split(".", 1)[0].upper() in WIN_RESERVED:
        out = "_" + out
    return out


def safe_session_name(*candidates: object) -> str:
    """按候选顺序挑第一个有意义的名字，交 :func:`sanitize`。

    同一个名字会被好几处用到，必须算出同一个结果：

    1. ``H3PromptPackParser`` —— 解析 PACK 时定下剧本名与会话名，写进 shots_json；
    2. ``H3Director`` —— 拿它们定位 ``h3_continuous/<剧本>/<版本>/``；
    3. 修复 / 选择性重渲 —— 定位会话目录；
    4. ``/h3/pack_preview`` + ``/h3/session`` —— 面板查"这个会话渲到第几段"；
    5. ``session.Session`` 的落盘目录名。

    候选顺序**必须**与 ``pack_nodes`` / ``routes`` 里的调用点一致（控件 → Project），
    否则解析器和预览会算出两个名字。
    """
    for raw in candidates:
        text = str(raw or "").strip()
        if not text:
            continue
        cleaned = sanitize(text)
        if cleaned and cleaned != UNNAMED:
            return cleaned
    return UNNAMED
