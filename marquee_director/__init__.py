# -*- coding: utf-8 -*-
"""包命名空间。

★ 这里**不许**在模块顶部 import 任何子模块。

以前这一行是 ``from .nodes import MarqueeDirectorExtension``，于是
``import marquee_director.ref_images``（一个纯标准库的模块）会把整棵节点树拉起来：
``nodes`` → ``common`` → ``torch`` + ``comfy_extras.nodes_minimax_h3``。后果不止是慢：

* 离线单元测试必须先把 ``sys.modules`` 塞满替身才能 import 任何东西
  （``tests/test_v22_fixes.py`` 的 ``_load_module`` 配方就是为绕开它而写的）；
* 任何一个模块在 import 期出错，全包一起报 import failed。

现在改成 PEP 562 惰性属性：外层 ``__init__.py`` 的
``from .marquee_director import MarqueeDirectorExtension`` 照旧有效（from-import 会走
``__getattr__``），但只有真取这个名字时才加载 ``nodes``。
"""

from __future__ import annotations

__all__ = ["MarqueeDirectorExtension"]


def __getattr__(name: str):
    if name == "MarqueeDirectorExtension":
        from .nodes import MarqueeDirectorExtension as _cls

        globals()[name] = _cls
        return _cls
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(__all__))
