# -*- coding: utf-8 -*-
"""前端 JS 模块合并读取辅助：保持契约测试覆盖拆分为 ES modules 后的全部源码。"""

from pathlib import Path


def read_frontend_js(root=None) -> str:
    base = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    js_dir = base / "web" / "js"
    parts = [(js_dir / "h3_director.js").read_text(encoding="utf-8")]
    h3_dir = js_dir / "h3"
    if h3_dir.is_dir():
        for path in sorted(h3_dir.glob("*.js")):
            parts.append(path.read_text(encoding="utf-8"))
    return "\n\n".join(parts)
