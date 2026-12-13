# -*- coding: utf-8 -*-
"""v60 回归：把 ``⚠`` 这类 legacy 码表写不下的字符关在 handler 之外（2026-12-12）。

来历是这一趟 v5 渲染自己产出的控制台日志。段 5 跑得很顺（同种子、20/20 步、
音频 latent 无越界），可日志里有七坨这样的东西：

    [INFO] [H3 Director] 解码后: ⚠ 1/192 帧超线，最差帧 101 覆盖率 15.1%…
    --- Logging error ---
    Traceback (most recent call last):
      File "D:\\ComfyUI_windows_portable\\ComfyUI\\app\\logger.py", line 70, in write
        super().write(data)
    UnicodeEncodeError: 'gbk' codec can't encode character '\\u26a0' in position 35

起因是启动器把 stdout/stderr 重定向进 ``comfyui_console.log``，中文 Windows 上那条流
按 cp936 编码；包里的告警习惯用 ``⚠`` 起头，而 ``⚠`` 不在 GBK 码表里。
**被吞掉的正是告警本身**：``logging`` 抓到 handler 异常后只留一句 ``Logging error``
加一坨栈，正文再也不会出现 —— 于是"层次塌陷""切点核对""音频质检""结尾锚
picture_only"这些恰恰要在事后读到的行，全变成了没人看的 traceback。

钉住六件事：

1. GBK 控制台上发 ``⚠`` 不再产生 ``Logging error``，正文以 ``[!]`` 落地，**内容不丢**。
2. 只替换目标编码写不下的字符：``→`` ``≥`` ``≈`` ``·`` 这些 GBK 本来就有的，原样穿过。
3. 中文永远原样 —— 这是编码兜底，不是 ASCII 化（那是另一种丢信息）。
4. 码表外的漏网字符（emoji）走 ``backslashreplace``，宁可看见 ``\\U0001f3ac`` 也不要栈。
5. UTF-8 控制台上**不改写**：修的是崩溃，不是把 ``⚠`` 从包里赶走。
6. 占位符对不上、handler 的流没有 ``.encoding``，都不许把消息弄丢。

跑法（ComfyUI 的 python，离线，不需要显卡）::

    python tests/test_v60_log_encoding.py
"""
import io
import locale
import logging
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from marquee_director.core import log as L                              # noqa: E402

VS16 = "\ufe0f"                       # 变体选择符：肉眼看不见，GBK 也写不下


def _stream(encoding):
    raw = io.BytesIO()
    text = io.TextIOWrapper(raw, encoding=encoding, errors="strict", newline="")
    text._raw = raw
    return text


def _capture(handler_encoding, console_encoding):
    """handler 的流用 ``handler_encoding``，控制台（stdout + 首选编码）用另一个。

    返回 ``(读回正文, 读回 stderr, 收尾)``。收尾把 root logger、两个标准流、
    ``locale.getpreferredencoding`` 全装回去 —— 本文件只碰这三样，且都成对还原。
    """
    handler = logging.StreamHandler(_stream(handler_encoding))
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    saved = (root.handlers[:], root.level, sys.stdout, sys.stderr,
             locale.getpreferredencoding)
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)
    sys.stdout = _stream(console_encoding)          # 有 .encoding，模拟真终端
    sys.stderr = io.StringIO()                      # 无 .encoding，兼收 logging 的报错
    locale.getpreferredencoding = lambda preferred=False: console_encoding

    def cleanup():
        (root.handlers, root.level, sys.stdout, sys.stderr,
         locale.getpreferredencoding) = saved

    def body():
        handler.stream.flush()
        return handler.stream._raw.getvalue().decode(handler_encoding, "replace")

    def noise():
        return sys.stderr.getvalue()

    return body, noise, cleanup


class GbkConsoleTests(unittest.TestCase):

    def test_control_plain_logging_does_break(self):
        """先证明这个坑是真的：绕过 :func:`log` 直调 logging，同一条消息必炸。"""
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        logging.warning("[H3 Director] ⚠ 不走包内日志出口")
        self.assertIn("Logging error", noise())
        self.assertNotIn("不走包内日志出口", read())

    def test_warn_glyph_lands_as_ascii(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.warn("⚠ 段 %d 的结尾锚是**纯画面**的（picture_only）", 5)
        self.assertEqual(noise(), "")
        out = read()
        self.assertIn("[H3 Director] [!] 段 5 的结尾锚是**纯画面**的（picture_only）", out)
        self.assertNotIn("⚠", out)

    def test_every_offending_glyph_in_the_pack(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("✅ 完成 ❌ 失败 ⛔ 停止 ✓ 对 ✗ 错 ↔ 双向 ⇒ 推出 ≪ 远小 − 负 ² 方 "
              + VS16 + "变体")
        self.assertEqual(noise(), "")
        out = read()
        for token in ("[ok]", "[x]", "[no]", "<->", "=>", "<<", "-", "^2"):
            self.assertIn(token, out)
        self.assertNotIn(VS16, out)                 # 变体选择符直接消失
        for glyph in "✅❌⛔✓✗↔⇒≪−²":
            self.assertNotIn(glyph, out)

    def test_glyphs_the_codepage_can_write_stay(self):
        """只做"写不下"的替换：GBK 有 ``→`` ``≥`` ``≈`` ``·``，就不该动它们。"""
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("接缝 1.625s → 39 帧：duck ≥ 12 dB ≈ 一次呼吸 · 两拍 ★")
        self.assertEqual(noise(), "")
        out = read()
        self.assertIn("→ 39 帧", out)
        self.assertIn("duck ≥ 12 dB", out)
        self.assertIn("≈ 一次呼吸 · 两拍 ★", out)

    def test_unlisted_glyph_falls_back_not_crashes(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("🎬 分镜板：%d 格", 6)                  # emoji 不在替代表里
        self.assertEqual(noise(), "")
        out = read()
        self.assertIn("分镜板：6 格", out)
        self.assertIn("\\U0001f3ac", out)             # 看得见"这里本来有个字符"

    def test_utf8_console_is_left_alone(self):
        """修的是崩溃，不是审美。整条 UTF-8 链路上 ``⚠`` 照原样写进去。"""
        read, noise, bye = _capture("utf-8", "utf-8")
        self.addCleanup(bye)
        L.warn("⚠ 音频质检（母带前）: 检出 1 处高频噪声爆")
        self.assertEqual(noise(), "")
        self.assertIn("⚠ 音频质检（母带前）", read())

    def test_utf8_logfile_with_gbk_console_is_still_sanitized(self):
        """真实形状：写文件的 handler 是 UTF-8，控制台却是 GBK —— 取最严的那个。"""
        read, noise, bye = _capture("utf-8", "gbk")
        self.addCleanup(bye)
        L.warn("⚠ 接缝提示：第 %d 段钉着纯画面结尾锚", 5)
        self.assertEqual(noise(), "")
        out = read()
        self.assertIn("[!] 接缝提示：第 5 段钉着纯画面结尾锚", out)
        self.assertNotIn("⚠", out)

    def test_prefix_and_levels(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("join audio: 12 段")
        L.warn("⚠ cleanup: 释放 %s", "pagefile")
        self.assertEqual(noise(), "")
        lines = [x for x in read().splitlines() if x.strip()]
        self.assertEqual(lines[0], "[H3 Director] join audio: 12 段")
        self.assertEqual(lines[1], "[H3 Director] [!] cleanup: 释放 pagefile")

    def test_bad_placeholder_still_emits(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("⚠ 这里有个 %d 却没给参数")             # 有占位符、无参数
        self.assertEqual(noise(), "")
        out = read()
        self.assertIn("[!]", out)
        self.assertIn("%d", out)

    def test_percent_in_payload_is_not_refired(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("⚠ 中间 50%% 的像素只落在 11--56（跨 45/255 = 18%%），覆盖率 %s",
              "15.1%")
        self.assertEqual(noise(), "")
        self.assertIn("中间 50% 的像素只落在 11--56（跨 45/255 = 18%），覆盖率 15.1%",
                      read())

    def test_extra_args_do_not_drop_the_message(self):
        read, noise, bye = _capture("gbk", "gbk")
        self.addCleanup(bye)
        L.log("⚠ 只给一个坑：%s", "第一", "第二")
        self.assertEqual(noise(), "")
        out = read()
        self.assertIn("[!]", out)
        self.assertIn("第二", out)                    # 对不上也要把内容留在日志里


class EncodeSafeUnitTests(unittest.TestCase):

    def test_idempotent(self):
        # 自己套一层 GBK 控制台：`-X utf8` 下首选编码已是 UTF-8，那就没什么可收敛的
        _, _, bye = _capture("utf-8", "gbk")
        self.addCleanup(bye)
        once = L._encode_safe("⚠ 接缝 → 1.625s，duck ≥ 12 dB")
        self.assertIn("[!]", once)
        self.assertIn("→ 1.625s", once)
        self.assertEqual(L._encode_safe(once), once)

    def test_plain_text_untouched(self):
        self.assertEqual(L._encode_safe("纯中文一行字"), "纯中文一行字")
        self.assertEqual(L._encode_safe("plain ascii"), "plain ascii")
        self.assertEqual(L._encode_safe(""), "")

    def test_handler_stream_without_encoding_attribute(self):
        """ComfyUI 自己包的流未必暴露 ``.encoding``，此时靠首选编码兜底。"""
        class Plain(logging.Handler):
            def __init__(self):
                logging.Handler.__init__(self)
                self.lines = []

            def emit(self, record):
                self.lines.append(record.getMessage().encode("gbk").decode("gbk"))

        root = logging.getLogger()
        saved = (root.handlers[:], root.level, sys.stdout, sys.stderr,
                 locale.getpreferredencoding)
        handler = Plain()
        root.handlers = [handler]
        root.setLevel(logging.DEBUG)
        sys.stdout = _stream("gbk")
        sys.stderr = io.StringIO()
        locale.getpreferredencoding = lambda preferred=False: "gbk"
        self.addCleanup(lambda: (
            setattr(root, "handlers", saved[0]), setattr(root, "level", saved[1]),
            setattr(sys, "stdout", saved[2]), setattr(sys, "stderr", saved[3]),
            setattr(locale, "getpreferredencoding", saved[4])))
        L.warn("⚠ 层次塌陷（seed%d）：中间 50%% 的像素只落在 11--56", 393857833135785)
        self.assertEqual(sys.stderr.getvalue(), "")
        self.assertEqual(len(handler.lines), 1)
        self.assertIn("[!] 层次塌陷（seed393857833135785）", handler.lines[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
