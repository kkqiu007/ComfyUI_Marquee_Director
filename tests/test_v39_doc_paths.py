# -*- coding: utf-8 -*-
"""文档里指向仓库文件的引用，必须真的在盘上。

2026-12-05 收拢探针时抓出的整类缺陷（docs 第 21.10 节第 15 条）：

* README 说样例工作流"**不在**包内 `workflows/` 目录，那里目前是空的" —— 而包内 12-04 就放了
  `h3_director_unlimited_storyboard_w6a8_turbofusion8.json`；
* README 两处把 `chain_length` 等规则说成住在 `marquee_director/common.py` —— 这个模块**早就
  拆进 `core/`** 了，盘上没有 `common.py`；
* 本轮 docs 有 41 个 `qc/xxx.py` 引用指向**会话临时目录**（会话一清就全断），其中一个名字
  （`dialogue_gate_all.py`）从来没存在过。

引用断掉不会让任何渲染出错，所以没有别的测试会响 —— 只能专门钉一条。口径刻意收得很窄：

1. 只查**带目录前缀**的反引号路径（`marquee_director/`、`tools/`、`tests/`、`docs/`、
   `workflows/`、`core/`、`h3/`、`chain/`）。裸文件名（`` `probe_encoder_grid.py` ``）不查 ——
   那些是历史取证记录，写的是"当时在会话目录里跑的东西"，本来就不承诺在仓库里。
2. 只查 README 与本轮那份 v26 自检文档。更早的 selfcheck 是**当时为真**的快照（12-02 那份
   写"包内 `workflows/` 是空的"在当天是对的），事后改它等于伪造历史。
3. 产物引用（`qc/xxx.json`、`qc/_hist.json`）不算缺陷：文档里写明是"会话工作区"，它们不进仓库。
   但**脚本**引用（`qc/xxx.py`）算 —— 脚本要么进 `tools/`，要么别写路径。
4. 反引号之外，**markdown 链接** `[文字](相对路径)` 也查（见 `test_relative_links_resolve`）：
   12-21 包内 `workflows/` 少了一批样例，README 的链接当场变死链，而第 1 条口径看不见它。
"""
import os
import re
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 只查**本轮那份文档的 §21 起**与 README。更早的自检（含 v26 的 §10--§20）是**当天为真**的
# 历史快照 —— 里面 `marquee_director/common.py` 那类引用记的是拆分前的家，事后改它等于伪造历史。
CURRENT_DOC = os.path.join("docs", "selfcheck-2026-12-03-v26.md")
CURRENT_FROM = "\n## 21. "
PREFIXES = ("marquee_director", "tools", "tests", "docs", "workflows",
            "core", "h3", "chain")
# 反引号里**整段**路径。只认带斜杠的：裸文件名（`probe_encoder_grid.py`）是"当时在会话目录里
# 跑的东西"的记录，不承诺在仓库里，所以不查。
PATH_RE = re.compile(r"`((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|md|json))`")
SCRATCH_SCRIPT_RE = re.compile(r"`qc/([a-z_0-9]+\.py)`")
IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")   # markdown 图片：断链就是读者看到的裂图标
# 非图片的 markdown 链接（前面的 `!` 用负向后顾排除，避免和 IMG_RE 重复计一条）
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)\)")


def roots_for(ref):
    """该引用可以落在哪几个根（任一存在即算通过）。"""
    yield ROOT                                        # 包根
    yield os.path.join(ROOT, "marquee_director")      # `core/grid.py` 这类省略包名的写法
    yield os.path.abspath(os.path.join(ROOT, "..", "..", ".."))  # `ComfyUI/user/...`：便携包根


class DocPathTests(unittest.TestCase):
    def setUp(self):
        self.docs = {}
        for rel in ("README.md", CURRENT_DOC):
            path = os.path.join(ROOT, rel)
            self.assertTrue(os.path.exists(path), "被测文档本身不在：%s" % rel)
            with open(path, "rb") as fh:
                text = fh.read().decode("utf-8").replace("\r\n", "\n")
            if rel == CURRENT_DOC:
                cut = text.find(CURRENT_FROM)
                self.assertGreater(cut, 0, "本轮文档里没有 §21，测试范围要跟着改")
                text = text[cut:]
            self.docs[rel] = text

    def test_every_pathed_reference_exists(self):
        missing = []
        for rel, text in self.docs.items():
            for ref in sorted(set(PATH_RE.findall(text))):
                if ref.split("/", 1)[0] not in PREFIXES and "user/default" not in ref:
                    continue                                  # 外部仓库 / comfy 核心 / 产物目录
                if not any(os.path.exists(os.path.join(r, ref)) for r in roots_for(ref)):
                    missing.append("%s → %s" % (rel, ref))
        self.assertEqual([], missing,
                         "本轮文档引用了盘上不存在的文件（重构或删档后没回来改引用）")

    def test_markdown_images_exist(self):
        """README / 本轮文档里的每个 `![](路径)` 都必须真的在盘上（相对该文档所在目录）。"""
        dead = []
        for rel, text in self.docs.items():
            base = os.path.join(ROOT, os.path.dirname(rel)) or ROOT
            for src in sorted(set(IMG_RE.findall(text))):
                if src.startswith(("http://", "https://", "data:")):
                    continue
                if not os.path.exists(os.path.normpath(os.path.join(base, src))):
                    dead.append("%s → %s" % (rel, src))
        self.assertEqual([], dead, "有图片文件不存在：要么补图，要么把插图删掉")

    def test_no_scratch_directory_script_reference_survives(self):
        dangling = []
        for rel, text in self.docs.items():
            for name in sorted(set(SCRATCH_SCRIPT_RE.findall(text))):
                if not os.path.exists(os.path.join(ROOT, "tools", name)):
                    dangling.append("%s → qc/%s（tools/ 里没有同名脚本）" % (rel, name))
        self.assertEqual([], dangling,
                         "还在指向会话临时目录的脚本：要么收进 tools/，要么改成 tools/ 引用")

    def test_shipped_example_workflows_are_named_as_such(self):
        """README 关于样例工作流的那段必须与盘上一致（它曾经说"包内是空的"）。"""
        pkg = os.path.join(ROOT, "workflows")
        shipped = sorted(f for f in os.listdir(pkg) if f.endswith(".json")) \
            if os.path.isdir(pkg) else []
        self.assertTrue(shipped, "包内 workflows/ 没有 json，README 的措辞要跟着改")
        readme = self.docs["README.md"]
        for name in shipped:
            self.assertIn(name, readme,
                          "包内带着 %s，README 却没提它（读者只会去找工作流库那份）" % name)
        self.assertNotIn("which is currently empty", readme)


    def test_no_live_reference_to_the_retired_common_module(self):
        """``common.py`` 已拆进 ``core/``，文档再属性式指向它（``common.chain_length``）
        就是让读者找一个盘上不存在的模块。本轮真实命中：README 两处、
        ``preflight.py`` 的两句修复建议（"检查 common.py 是否被改动"）、以及
        ``tools/run_lighting_metric.py`` 直接去读 ``marquee_director/common.py``
        —— 最后那条不是"不好看"，是一跑就 ``FileNotFoundError``。

        口径收在**文档面**（README + 本轮 §21）：代码注释里同样的写法既可能是历史叙述
        （"以前写死 24.0，与 common.FPS 是两份真相"），也可能是局部别名
        （``common = types.ModuleType(...)``、``_common.log = …``），文本扫描分不清真假，
        天天误报的门比不设门更糟。盘上路径由下面那条门管。
        """
        dead = []
        attr = re.compile(r"(?<![A-Za-z0-9_.])common\.(?!py\b)[a-z_]+")
        for rel, text in self.docs.items():
            for hit in sorted(set(m.group(0) for m in attr.finditer(text))):
                dead.append("%s → %s" % (rel, hit))
        self.assertEqual([], dead,
                         "文档还在把属性指到已删除的 common 模块：改成 core/ 里的真地址")

    def test_probe_tools_read_only_modules_that_exist(self):
        """`tools/` 里的探针按路径读包内源码（ast 取定义），路径写死了就得有人钉。

        只认拼出来的 ``marquee_director/<...>.py`` 这种形状 —— 正是
        `run_lighting_metric.py` 崩过的那一处。写不全前缀的（``"core"/"grid.py"``）
        也一起认，宁可窄报也别漏。
        """
        pat = re.compile(r'"marquee_director"\s*/\s*"((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.py)"'
                         r"|marquee_director/([A-Za-z0-9_./-]+\.py)")
        tools = os.path.join(ROOT, "tools")
        missing = []
        for fn in sorted(os.listdir(tools)):
            if not fn.endswith(".py"):
                continue
            with open(os.path.join(tools, fn), "rb") as fh:
                text = fh.read().decode("utf-8", "replace")
            for m in pat.finditer(text):
                rel = (m.group(1) or m.group(2)).split("marquee_director/", 1)[-1]
                if not os.path.exists(os.path.join(ROOT, "marquee_director", rel)):
                    missing.append("%s → marquee_director/%s" % (fn, rel))
        self.assertEqual([], missing,
                         "探针按不存在的模块路径读源码，一跑就 FileNotFoundError")


    def test_relative_links_resolve(self):
        """非图片的 `[文字](相对路径)` 也必须指向盘上文件（锚点 `#…` 只剥掉再比）。

        钉这条的当天正好用得上：17:51 包内 `workflows/` 少了一批样例 json，README 里
        指向它们的链接当场变死链 —— 而上面那条 `PATH_RE` 只扫**反引号**路径，markdown
        链接一条都不看。链接死了渲染看不出来（README 照样排版漂亮），只能专门钉。
        """
        dead = []
        for rel, text in self.docs.items():
            base = os.path.join(ROOT, os.path.dirname(rel)) or ROOT
            for src in sorted(set(LINK_RE.findall(text))):
                if src.startswith(("http://", "https://", "data:", "#", "mailto:")):
                    continue
                target = os.path.normpath(os.path.join(base, src.split("#", 1)[0]))
                if not os.path.exists(target):
                    dead.append("%s → %s" % (rel, src))
        self.assertEqual([], dead,
                         "文档链接指向盘上不存在的文件：要么把文件补回来，要么改成纯文本")


if __name__ == "__main__":
    unittest.main(verbosity=2)
