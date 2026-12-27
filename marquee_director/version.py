"""版本号的**唯一真源**（single source of truth）。

★ 为什么要单列一个模块：版本号以前散在三处 —— ``pyproject.toml`` 的
  ``version``、前端 ``h3_director.js`` 里的 console 水印、README 的标题段。
  三处各写各的，改了一处忘了另一处，用户在浏览器里看到的还是旧版号，
  却以为新包没生效 —— 历史上就是这么排查了半天"为什么我的改动没反应"。
  现在：``pyproject.toml`` 与前端水印都必须与本文件一致，由
  ``tests/test_version_contract.py`` 强制（改版本号只改这三行）。

★ **不要动数据格式版本**：``session.MANIFEST_VERSION`` / ``pack.PACK_VERSION`` /
  ``prompt_pack.RULE_VERSION`` 是**磁盘契约**，改了会让旧会话目录读不出来，
  与"包版本号"是两回事，刻意不放在这里。
"""

# 包版本号（PEP 440 语义化）。v0.1 = 第一次以独立包形态公开发布；
# v0.2 = 2026-12 全链路实测打磨（v70–v81）+ 8 节点精简流 + 画质保真；
# v0.3 = P0–P3 四阶段收口（事件循环 / 解码防崩 / 模块化 / 归档与统一测试）；
# v0.3.01 = SelfLift 渐进升分接入与若干边界 Bug 修复（小更新）。
PACKAGE_VERSION = "0.3.01"

# 展示用短版本号：面板、文档标题、commit 标签。
VERSION_TAG = "v0.3.01"

# 前端 console 水印。用户在 DevTools 第一行看到它，就知道浏览器加载的是
# 新包而不是缓存。**必须与 ``web/js/h3_director.js`` 里的字符串逐字相同**
# （由 tests/test_version_contract.py 校验）。
FRONTEND_WATERMARK = "v0.3.01 h3-director"

# 上游出处：本包派生自 loopforge0/ComfyUI-H3-Continuous（MIT）。
# 保留这一行是为了让"重置版本号"不会让人误以为抹掉了上游署名。
UPSTREAM = "loopforge0/ComfyUI-H3-Continuous (MIT)"
