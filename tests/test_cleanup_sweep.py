# -*- coding: utf-8 -*-
"""``cleanup.py`` 的删除纪律回归。

清理是本项目**唯一会删用户文件**的自动逻辑，而且它在 import 时、退出时、每
10 分钟各跑一次 —— 判据错了不会报错，只会静默少掉断点续渲需要的锚点，或者把
还能用的音源扫掉。所以这个文件守的都是"删多/删少各是什么代价"：

  ① **``_queue_busy()`` 读的属性名必须是真名**。0.46 的 ``PromptQueue`` 只有
     ``currently_running`` / ``queue``（``execution.py:1340-1341``），
     ``queue_running`` / ``current_task`` 只在 ``/queue`` 的 **HTTP 响应**里
     （``server.py:1160``）。旧实现在**对象**上读这两个名字 → 恒 ``False`` →
     "正在渲染就别删中间文件"这道闸从头到尾没合上过，巡检可以在一段渲染写到一半
     时把上一段的 tail 锚点删掉。这条是本次改动要钉住的回归。
  ② 排队但没开跑的任务**不算忙** —— 否则排了几十条队列的人永远清不了中间文件。
  ③ 成片没出的会话**整个目录跳过**；剧本那层分组夹**不算会话目录**，
     否则整部剧本的产出会被当"没成片的中间文件"处理。
  ④ 成片之后，断点/修复状态（manifest / shots / tail / 分段 PCM / .lufs /
     sidecars.pending）必须留下；只有 ``*.frames.mkv``、``*.replaced.*``、
     ``*.tmp`` 这类真中间产物才删。``seg_NN.remastered.wav`` 留、
     ``seg_NN.replaced.wav`` 删 —— 这两者只差一个后缀，写成
     ``seg_\\d+(\\.\\.)*\\.wav`` 就永远删不掉备份了。
  ⑤ 预览与删除必须读**同一个根**，且只删自己写出的时间线前缀。
  ⑥ 空壳会话目录（F6）：崩在加载模型那一步、目录建了一段没落盘的残壳要收掉，
     但只用 ``os.rmdir``，且**队列在跑时不动**；``preview`` 必须把它一起列出来。
  ⑦ **``*.sidecars.pending`` 存在 = 提交在飞 = 目录整个冻结，``force`` 也不例外**
     （v66）。"有成片"从来不等于"没在干活"：重跑某段时目录里躺着的是**上一趟**的
     成片，而 ``save_clip`` 此刻正在暂存 ``*.tmp``。03:21 就是被 force 巡检把暂存
     边车扫走，``os.replace`` 当场 ``FileNotFoundError``，整趟 106 分钟报废。读侧
     （``frames_cache.commit_pending``）早就拿这个标记当"别信边车"，清理侧以前只
     把它列进白名单不删、却照删旁边的文件 —— 一个信号两套解读。

跑法（不需要 GPU，也不需要 ComfyUI 在跑）：
    <ComfyUI>/.venv/Scripts/python.exe tests/test_cleanup_sweep.py
"""
import os
import shutil
import sys
import tempfile
import time
import types

# 本包在 <ComfyUI>/custom_nodes/ 下，所以上两级就是 ComfyUI 根目录。
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
for _p in (COMFY_ROOT, os.path.dirname(PKG), PKG):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import folder_paths  # noqa: E402

from ComfyUI_Marquee_Director.marquee_director import cleanup as CLEAN  # noqa: E402
from ComfyUI_Marquee_Director.marquee_director import session as SESS  # noqa: E402

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
    return bool(cond)


# ---------------------------------------------------------------------------
# 脚手架：把产出根指向临时目录（走 folder_paths，与线上一条路径）
# ---------------------------------------------------------------------------
_original_getoutput = folder_paths.get_output_directory
_original_server = sys.modules.get("server")
_temp = []


def use_root(path):
    """让 output_root() 指向临时树；cleanup 与 session 都经由它。"""
    os.makedirs(store(path), exist_ok=True)
    folder_paths.get_output_directory = lambda: path
    return path


def store(path):
    return os.path.join(path, SESS.ROOT)


def touch(path, age_minutes=120, size=8):
    """写一个小文件并把 mtime 推到过去（否则 _dir_idle 判定"在渲染"）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"x" * size)
    stamp = time.time() - age_minutes * 60
    os.utime(path, (stamp, stamp))
    return path


def fake_queue(**attrs):
    """装一个和 0.46 PromptQueue 同名同形的假队列。"""
    mod = types.ModuleType("server")
    mod.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(prompt_queue=types.SimpleNamespace(**attrs)))
    sys.modules["server"] = mod
    return mod


def no_queue_obj():
    mod = types.ModuleType("server")
    mod.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace())
    sys.modules["server"] = mod
    return mod


def broken_server():
    """import 得到的模块里根本没有 PromptServer → 走 except 分支。"""
    sys.modules["server"] = types.ModuleType("server")


def restore():
    if _original_server is None:
        sys.modules.pop("server", None)
    else:
        sys.modules["server"] = _original_server


# ---------------------------------------------------------------------------
# ① ② busy 闸认的属性名
# ---------------------------------------------------------------------------
def test_busy_guard_reads_real_attributes():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)

    fake_queue(currently_running={"prompt-1": object()}, queue=[])
    check(CLEAN._queue_busy() is True,
          "currently_running 非空必须算忙（这是 0.46 的真名；旧实现读不到 → 恒 False）")

    fake_queue(currently_running={}, queue=[("prompt-2", {}, None, None)])
    check(CLEAN._queue_busy() is False,
          "只排队没开跑不算忙：否则排长队列的用户永远清不了中间文件")

    fake_queue(queue_running=[object()], currently_running={}, queue=[])
    check(CLEAN._queue_busy() is True,
          "候选名 queue_running 仍要认（核心改名时宁可不删）")

    fake_queue(current_task=object(), currently_running={}, queue=[])
    check(CLEAN._queue_busy() is True, "候选名 current_task 仍要认")

    fake_queue(currently_running={}, queue=[])
    check(CLEAN._queue_busy() is False, "队列真空闲时应放行清理")

    no_queue_obj()
    check(CLEAN._queue_busy() is False, "没有 prompt_queue 属性时放行（不是当作忙）")

    broken_server()
    check(CLEAN._queue_busy() is True, "拿不到 server 时保守当作忙，宁可不删")

    restore()


# ---------------------------------------------------------------------------
# ③ ④ 白名单与跳过条件
# ---------------------------------------------------------------------------
DELIVERABLE = ["r1.mp4", "seg_01.mp4", "seg_02.mp4",
               "seg_01.tail.mp4", "seg_01.tail.wav",
               "seg_01.tail.latent.safetensors",
               "manifest.json", "shots.json", "panel.json", "storyboard.json",
               "seg_01.wav", "seg_01.remastered.wav", "seg_01.lufs"]
# ★ 2026-12-13（v66）：``*.sidecars.pending`` 不再放进这组样本 —— 它的存在现在
#   意味着"提交在飞"，整个目录会被 sweep 跳过（见
#   test_pending_marker_freezes_the_session）。标记本身仍受 :func:`_is_keep`
#   保护，那条由新用例直接断言。
INTERMEDIATE = ["seg_01.frames.mkv", "seg_02.frames.mkv",
                "seg_02.replaced.mp4", "seg_02.replaced.wav",
                "seg_01.wav.bak", "draft.tmp", "notes.txt"]


def build_done_session(base, script="剧本A", version="r1"):
    d = os.path.join(store(base), script, version)
    for name in DELIVERABLE + INTERMEDIATE:
        touch(os.path.join(d, name))
    return d


def test_sweep_keeps_state_and_deletes_intermediates():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = build_done_session(root)
    restore()  # 无 server → 保守当作忙 → 必须用 force 才动（顺带验这条）

    stats = CLEAN.sweep(force=True)
    left = set(os.listdir(d))
    for name in DELIVERABLE:
        check(name in left, "成片后应保留断点/交付状态: %s" % name)
    for name in INTERMEDIATE:
        check(name not in left, "应删掉中间产物: %s" % name)
    check(stats["removed"] == len(INTERMEDIATE),
          "删除计数应等于中间产物个数，实得 %s" % stats["removed"])
    check(stats["skipped_ongoing"] == 0, "已成片的会话不该算 ongoing")
    check(stats["skipped_busy"] == 0, "force 应绕过 idle/busy 两道闸")


def test_sweep_refuses_without_force_when_queue_unavailable():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = build_done_session(root)
    broken_server()                       # 拿不到 server → 当作忙
    stats = CLEAN.sweep()
    check(stats["skipped_busy"] == 1, "拿不到队列状态时应按'忙'跳过")
    check(all(os.path.isfile(os.path.join(d, n)) for n in INTERMEDIATE),
          "保守分支里一个中间文件都不该被删")
    restore()


def test_ongoing_session_untouched():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = os.path.join(store(root), "剧本B", "r1")
    for name in ("seg_01.mp4", "seg_01.frames.mkv", "manifest.json"):
        touch(os.path.join(d, name))
    restore()
    stats = CLEAN.sweep(force=True)
    check(stats["skipped_ongoing"] == 1, "没成片的会话应计入 skipped_ongoing")
    check(os.path.isfile(os.path.join(d, "seg_01.frames.mkv")),
          "渲染中的中间文件绝不能删（成片还没拼出来）")


def test_pending_marker_freezes_the_session():
    """``*.sidecars.pending`` = 提交在飞 = 连 ``force`` 也不许动这个目录。

    对得上 2026-12-13 03:21:06 那一炸的每一步：会话目录里有**上一趟**（01:26）留下
    的成片 ``v7.mp4``，所以"成片已出"这一判据为真；``save_clip`` 刚把标记写下去、
    暂存边车还没 ``os.replace``，另一个进程的 atexit ``sweep(force=True)`` 就绕过
    busy 与 idle 两道闸把 ``seg_06.lufs.tmp`` 当中间产物扫走 —— 于是 ``replace``
    抛 ``FileNotFoundError``，106 分钟那一趟连同第 6 段 20 分钟的重渲一起报废。
    现在唯一被信任的"在飞"信号是标记本身，而读侧早就认它，清理侧必须同口径。
    """
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = build_done_session(root)
    marker = os.path.join(d, "seg_06.sidecars.pending")
    staged = os.path.join(d, "seg_06.lufs.tmp")
    doomed = os.path.join(d, "seg_02.replaced.mp4")
    for path in (marker, staged):
        touch(path)
    restore()
    check(os.path.isfile(doomed), "样本里该有一个平时会被扫掉的中间产物")

    CLEAN.sweep(force=True)
    check(os.path.isfile(marker), "提交标记必须还在（它由在飞判据保住）")
    check(os.path.isfile(staged), "提交窗口内暂存的边车不许被扫走（v66 的现场）")
    check(os.path.isfile(doomed), "标记存在期间整个目录一个字节都不动")
    check(CLEAN._is_keep("seg_06.sidecars.pending", "r1"),
          "标记还应在成片后白名单里（force 之外的第二道保险）")

    pv = CLEAN.preview(force=True)
    row = next(item for item in pv["sessions"] if item["session"] == "r1")
    check(row["done"] is False and row["remove"] == [],
          "预览与删除同口径：在飞的会话既不该报 done，也不该列删除清单")

    os.remove(marker)                        # 提交闭合，目录重新"可清"
    stats = CLEAN.sweep(force=True)
    check(not os.path.isfile(doomed) and not os.path.isfile(staged),
          "没有标记之后应按老口径扫中间产物：%s" % stats)
    check(stats["removed"] >= 2, "扫掉的应是暂存与中间产物，实得 %s" % stats["removed"])


def test_script_folder_is_not_a_session():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    script = os.path.join(store(root), "剧本C")
    stray = touch(os.path.join(script, "leftover.frames.mkv"))
    d = build_done_session(root, script="剧本C", version="r1")
    restore()
    CLEAN.sweep(force=True)
    check(os.path.isfile(stray),
          "剧本那层是分组夹，不该当会话目录扫（误判=整部剧本产出被删）")
    check(os.path.isfile(os.path.join(d, "r1.mp4")), "同层真会话仍应正常处理")


def test_idle_guard_blocks_fresh_session():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = build_done_session(root)
    touch(os.path.join(d, "seg_02.mp4"), age_minutes=0)   # 刚写过 = 在渲染
    fake_queue(currently_running={}, queue=[])            # 队列空闲，只剩 idle 闸
    stats = CLEAN.sweep()
    check(stats["skipped_busy"] == 1, "目录 mtime 新鲜应判'在渲染'并跳过")
    check(os.path.isfile(os.path.join(d, "seg_01.frames.mkv")),
          "idle 闸合上时不该删任何东西")
    restore()


# ---------------------------------------------------------------------------
# ⑤ 时间线缩略图 + 预览/删除同源
# ---------------------------------------------------------------------------
def test_timeline_png_only_own_prefix():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    keep = [touch(os.path.join(root, n)) for n in
            ("h3_timeline_abc.png", "h3_timeline_7.png", "video_00001.png",
             "h3_timeline_notes.txt")]
    gone = touch(os.path.join(root, "h3_timeline_7_.png"))
    restore()
    stats = CLEAN.sweep(force=True)
    check(not os.path.exists(gone), "h3_timeline_<n>_.png 应删除")
    check(stats["timeline_removed"] == 1, "时间线计数应为 1，实得 %s"
          % stats["timeline_removed"])
    for p in keep:
        check(os.path.exists(p), "输出根里别人的文件不该动: %s"
              % os.path.basename(p))


def test_preview_and_sweep_share_one_root_and_one_verdict():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = build_done_session(root)
    touch(os.path.join(root, "h3_timeline_3_.png"))
    fake_queue(currently_running={}, queue=[])            # 空闲队列，走非 force 分支

    check(os.path.normcase(CLEAN._session_root())
          == os.path.normcase(os.path.join(CLEAN._output_root(), SESS.ROOT)),
          "预览与删除必须同源：会话根 == 输出根/h3_continuous")

    view = CLEAN.preview()
    check(view["busy"] is False, "空闲队列下 preview 不该标记 busy")
    sess = [s for s in view["sessions"] if s["session"] == "r1"]
    check(len(sess) == 1, "preview 应看到那一个会话目录")
    listed = {item["file"] for item in sess[0]["remove"]}
    check(listed == set(INTERMEDIATE),
          "preview 列的删除清单应与 sweep 真删的一致，差集 %s"
          % (listed ^ set(INTERMEDIATE)))
    check(set(sess[0]["keep"]) >= set(DELIVERABLE), "keep 清单应含全部保留项")
    check(sess[0]["done"] is True and sess[0]["skipped"] is False,
          "空闲且已成片的会话不该标记为跳过")
    check(view["timeline"] == ["h3_timeline_3_.png"],
          "preview 的时间线清单应与 sweep 同一判据")

    stats = CLEAN.sweep(force=True)
    actually = set(INTERMEDIATE) - set(os.listdir(d))
    check(stats["removed"] == len(actually),
          "预览承诺的删除数应被真正兑现：%s vs %s" % (stats["removed"], len(actually)))


def test_session_root_follows_output_directory_change():
    """Desktop 改 --output-directory 后，渲染与清理必须跟着搬到新根。"""
    a = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    b = tempfile.mkdtemp(prefix="h3clean-")
    os.makedirs(store(b), exist_ok=True)
    _temp.extend((a, b))
    folder_paths.get_output_directory = lambda: a
    first = CLEAN._session_root()
    folder_paths.get_output_directory = lambda: b
    check(os.path.normcase(CLEAN._session_root()) != os.path.normcase(first),
          "换输出根后清理必须跟着换（旧代码硬编码 → 渲染写新根、清理扫旧根）")
    check(SESS.store_root() == os.path.join(b, SESS.ROOT),
          "根只应有 session.store_root() 一处推导")


# ---------------------------------------------------------------------------
# 段文件识别：session.is_session_dir 与 cleanup 的白名单不能各说各话
# ---------------------------------------------------------------------------
def test_recognisers_agree_on_segment_files():
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)
    d = os.path.join(store(root), "剧本D", "r1")
    touch(os.path.join(d, "seg_01.frames.mkv"))
    check(SESS.is_session_dir(d) is True,
          "只有段文件（无 manifest）也应认作会话目录，否则该目录逃过巡检")
    check(SESS.is_session_dir(os.path.join(store(root), "剧本D")) is False,
          "只含子目录的分组夹不该认作会话")


# ---------------------------------------------------------------------------
# ⑥ 空壳会话目录：崩在"加载模型"那一步的会话，目录建了、一段没落盘
# ---------------------------------------------------------------------------
def test_empty_session_skeletons_are_reclaimed():
    """F6：面板按从宽口径列它，清理必须也把它收掉，且只能 rmdir 真空目录。"""
    root = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root)

    # 现行两层布局里的空壳（Session.__init__ 先 makedirs 再渲）
    two = os.path.join(store(root), "剧本E", "r1")
    os.makedirs(two)
    # 升级前单层布局里的空壳
    one = os.path.join(store(root), "老会话")
    os.makedirs(one)
    # 有产出的会话（成片了 → 走正常清理），以及"有文件但不是产物"的目录
    done = build_done_session(root, script="剧本F", version="r1")
    stray_dir = os.path.join(store(root), "剧本G", "r9")
    touch(os.path.join(stray_dir, "notes.txt"))
    fake_queue(currently_running={}, queue=[])

    check(SESS.is_session_dir(two) is False,
          "空目录按产物判不该是会话（清理扫描的从紧口径，别改）")
    check(SESS.is_session_dir(two, allow_empty=True) is True,
          "面板的从宽口径必须认它，否则正在渲的新会话显示不出目录")
    check(SESS.is_session_dir(os.path.join(store(root), "剧本E")) is False,
          "只含子目录的分组夹两种口径都不算会话")

    found = {os.path.normpath(p) for p in SESS.empty_session_skeletons(store(root))}
    check(os.path.normpath(two) in found and os.path.normpath(one) in found,
          "两种布局的空壳都要收到，实得 %s" % sorted(found))
    check(os.path.normpath(os.path.join(store(root), "剧本E")) not in found,
          "还有子目录的分组夹不算空壳")
    check(not any("剧本F" in p for p in found), "有产出的会话不该进空壳清单")

    stats = CLEAN.sweep(force=True)
    check(stats["empty_dirs"] == 2,
          "空壳应删掉 2 个，实得 %s" % stats["empty_dirs"])
    check(not os.path.exists(two) and not os.path.exists(one),
          "空壳目录必须真的没了")
    check(os.path.isdir(os.path.join(store(root), "剧本E")),
          "子目录空了以后剧本那层留到**下一轮**再收（这一轮它还不是空目录）")
    check(os.path.isfile(os.path.join(stray_dir, "notes.txt")),
          "空壳回收只许 rmdir 空目录 —— 有文件的目录一个字节都不许动")
    check(os.path.isfile(os.path.join(done, "seg_01.mp4")),
          "正常会话的交付段不能被这一步带坏")

    # 预览与删除同源：sweep 会 rmdir 的那批，preview 必须一起列出来
    root2 = use_root(tempfile.mkdtemp(prefix="h3clean-"))
    _temp.append(root2)
    pending = os.path.join(store(root2), "剧本H", "r1")
    os.makedirs(pending)
    view = CLEAN.preview(force=True)
    check([p.replace("/", os.sep) for p in view["empty"]]
          == [os.path.relpath(pending, store(root2))],
          "preview 的 empty 清单必须就是 sweep 要删的那批，实得 %s" % view["empty"])

    # busy 闸同样管着这一步：正在跑的时候连空壳都不该动（会话可能刚建目录）
    os.makedirs(pending, exist_ok=True)
    fake_queue(currently_running={"1": [None, None, {}, None]}, queue=[])
    stats = CLEAN.sweep()
    check(stats["empty_dirs"] == 0 and os.path.isdir(pending),
          "队列在跑时空壳必须留着")
    restore()


if __name__ == "__main__":
    for fn in (test_busy_guard_reads_real_attributes,
               test_sweep_keeps_state_and_deletes_intermediates,
               test_sweep_refuses_without_force_when_queue_unavailable,
               test_ongoing_session_untouched,
               test_pending_marker_freezes_the_session,
               test_script_folder_is_not_a_session,
               test_idle_guard_blocks_fresh_session,
               test_timeline_png_only_own_prefix,
               test_preview_and_sweep_share_one_root_and_one_verdict,
               test_session_root_follows_output_directory_change,
               test_recognisers_agree_on_segment_files,
               test_empty_session_skeletons_are_reclaimed):
        fn()

for path in _temp:
    shutil.rmtree(path, ignore_errors=True)
folder_paths.get_output_directory = _original_getoutput
restore()

if FAIL:
    for msg in FAIL:
        print("FAIL:", msg)
    print("cleanup 回归: %d 条未过" % len(FAIL))
    raise SystemExit(1)
print("ALL PASS (cleanup 删除纪律 + busy 闸属性名)")
