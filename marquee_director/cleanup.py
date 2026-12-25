# -*- coding: utf-8 -*-
"""会话目录清理：保留交付视频，以及断点续渲/修复必需的状态。

成片后保留：
    seg_<NN>.mp4                              —— 分镜分段视频
    <会话名>.mp4                              —— 完整拼接视频
    manifest.json / shots.json                —— 断点记录与分镜锚点
    panel.json / storyboard.json              —— 面板与时间线元数据
    seg_<NN>.tail.mp4                         —— 下一段像素回放锚点
    seg_<NN>.tail.wav                         —— 下一段音频回放锚点
    seg_<NN>.tail.latent.safetensors          —— 下一段 latent 锚点
    seg_<NN>.wav / seg_<NN>.remastered.wav    —— 分段精确 PCM（重建/重母带用）
    *.lufs                                    —— 分段交付响度目标
    *.sidecars.pending                        —— 未完成提交标记（保留才能继续回退 mp4）

删除会话目录里的其它非状态文件，包括 ``*.frames.mkv``（可由 mp4 回退）、
``*.replaced.*`` 修复备份、``*.tmp`` 临时文件等。输出根目录下的
``h3_timeline_*.png`` 仍删除。

会话目录有两种布局，都要扫到（见 ``session.resolve_session_dir``）：
    <总根>/<剧本名>/<版本名>/      现行两层
    <总根>/<会话名>/               升级前的单层
**只有"有产出的目录"才算会话目录**（``session.is_session_dir``）。剧本那一层
只是分组夹，里面没有段文件；把它误当会话目录扫，等于把整部剧本的产出当
"没成片的中间文件"处理。

**只在成片出来之后才清理非状态文件**（见 ``_session_done``）。成片还没出时
整个目录跳过；成片出来后也不能删 manifest 或 tail，否则重启后的 repair/resume
仍会丢锚点、被迫从头重渲。

触发时机（三重保险，覆盖"关闭 ComfyUI"和"重启电脑"两种场景）：
    1. atexit      —— ComfyUI 正常退出时清一遍
    2. import 时   —— 下次启动补清上次残留（覆盖"重启电脑"和强杀进程）
    3. 定时巡检     —— 兜底；**会跳过正在渲染的会话**

安全守卫（很重要，别把正在跑的渲染删了）：
    · 只扫 <output>/h3_continuous/<session>/，绝不碰用户的其它文件
    · 会话目录里最新文件 mtime 在 IDLE_MINUTES 分钟内 → 当作在渲染，跳过
    · ComfyUI 队列里有任务在跑 → 整个巡检跳过
    · 输出根目录只删 h3_timeline_*.png 这一个我们自己产出的前缀
"""

import atexit
import glob
import os
import re
import threading
import time

from .core.naming import COMMIT_MARKER_SUFFIX as _MARKER_SUFFIX

# 会话目录里最近文件在这么多分钟内有改动，就认为还在渲染，跳过清理
IDLE_MINUTES = 15
# 定时巡检间隔（秒）
SWEEP_INTERVAL = 600

_SEG_RE = re.compile(r"^seg_(\d+)\.mp4$", re.I)
_TAIL_STATE_RE = re.compile(
    r"^seg_(\d+)\.tail\.(?:mp4|wav|latent\.safetensors)$", re.I)
# 分段精确 PCM（``seg_01.wav`` / 修复工具写的 ``seg_01.remastered.wav``）。
# ★ 2026-12-03：tools/rebuild_film_audio.py 与 remaster_segments.py **优先**
#   读这条边车（src="wav"），没有才退回 mp4 的 AAC。以前清理把它扫掉，成片后
#   想重建/重母带就只剩"已过一代有损编码"的音源 —— 而 .lufs 目标还留着，
#   等于给了个回不去的目标。
# ★ 只认「分段本身」和 remaster 工具的那一个后缀；不能写成
#   ``seg_\d+(?:\.[^\\/]+)*\.wav`` —— 那样修复节点写的 ``seg_01.replaced.wav``
#   备份也会被当成 PCM 永久留下，清理再也删不掉它。
_SEG_WAV_RE = re.compile(r"^seg_\d+(?:\.remastered)?\.wav$", re.I)
# 局部重渲（repair_segment / run_segments）写新成片前留下的原成片备份。
# 命名：<session>.prev-YYYYMMDD_HHMMSS[_N].mp4
_PREV_FILM_SUFFIX_RE = re.compile(r"^\.prev-\d{8}_\d{6}(?:_\d+)?\.mp4$", re.I)
# H3Export 使用 filename_suffix 另存的 A/B 交付成片：<session>.export-<suffix>.mp4
_EXPORT_FILM_SUFFIX_RE = re.compile(r"^\.export-[\w.-]+\.mp4$", re.I | re.UNICODE)
_TIMELINE_RE = re.compile(r"^h3_timeline_\d+_\.png$", re.I)

_installed = False
_timer = None


def _is_prev_film(name: str, session: str) -> bool:
    """是否是局部重渲保护生成的原成片备份，或 H3Export 的带后缀导出副本。"""
    prefix = str(session or "")
    if not prefix or len(name) <= len(prefix):
        return False
    if name[:len(prefix)].lower() != prefix.lower():
        return False
    suffix = name[len(prefix):]
    return bool(_PREV_FILM_SUFFIX_RE.match(suffix)
                or _EXPORT_FILM_SUFFIX_RE.match(suffix))


# ---------------------------------------------------------------------------
# 判定：这个文件该留还是该删
# ---------------------------------------------------------------------------
# 成片后仍要保留的断点/修复状态。manifest 记录每段 key 与 handoff，shots 保留
# 分镜计划，tail 是下一段已经接续的权威锚点；删掉它们等于把 repair/resume
# 打回全量重渲。面板元数据也保留，否则时间线会失去计划信息。
PANEL_KEEP = {"storyboard.json", "panel.json"}
STATE_KEEP = PANEL_KEEP | {"manifest.json", "shots.json"}
_STATE_KEEP_LOWER = {name.lower() for name in STATE_KEEP}


def _is_keep(name: str, session: str) -> bool:
    """保留交付视频与断点/修复状态；其它文件均为可清理中间产物。"""
    if _SEG_RE.match(name) or _TAIL_STATE_RE.match(name) or _SEG_WAV_RE.match(name):
        return True
    if _is_prev_film(name, session):
        return True
    # ``.lufs`` 是 seg_NN.mp4 的响度伴生（每段 7 字节）：成片后的音轨重建
    # （tools/rebuild_film_audio.py）靠它读回每段自己的交付目标。扫掉它就
    # 逼重建走无伴生回退，而那一代音频已经过 AAC，目标再错一次就回不去了。
    if name.lower().endswith(".lufs"):
        return True
    if name.lower() == (session + ".mp4").lower():
        return True
    if name.lower() in _STATE_KEEP_LOWER:
        return True
    if name.lower().endswith(_MARKER_SUFFIX.lower()):
        return True
    return False


def _session_done(path: str, session: str) -> bool:
    """这个会话出成片**并且没有提交在飞**了吗？

    没成片 = 会话还在进行中 = 整个目录跳过，一个字节都不动。成片后也只
    删除非状态中间产物；manifest / shots / tail 等断点与修复状态继续保留，
    供之后的 repair/resume 使用。

    ★ 第二道判据（2026-12-13）：目录里只要有一个 ``*.sidecars.pending``，就说明
    某一段正处在 :func:`video_io.save_clip` 的提交窗口内 —— 边车已经暂存、mp4
    还没换上去。这时"有成片"只可能是**上一趟**留下的：本会话重跑第 6 段时，
    01:26 那个旧 ``v7.mp4`` 让目录看起来"已完结"，而 ``install()`` 挂在 atexit 的
    ``sweep(force=True)`` 绕过 busy 与 idle 两道闸，把正在暂存的 ``seg_06.lufs.tmp``
    当垃圾扫走，于是 ``os.replace`` 当场 ``FileNotFoundError``，106 分钟那一趟连同
    第 6 段的 20 分钟重渲一起报废。读侧早就认这个标记（"存在期间只信 mp4"），
    清理侧以前只把它列进白名单不删、却照删周围的文件 —— 同一个信号两套解读，
    正是 v27/v35/v47/v51 那个形状。所以这里直接复用 :data:`_MARKER_SUFFIX`，
    不写第二份判据。
    """
    try:
        if not os.path.isfile(os.path.join(path, session + ".mp4")):
            return False
        for name in os.listdir(path):
            if name.lower().endswith(_MARKER_SUFFIX.lower()):
                return False
        return True
    except Exception:
        return False


def _session_root():
    """跟随 ComfyUI 自己配置的输出目录，绝不硬编码。

    ★ 根的计算统一走 ``session.store_root()`` —— 全包只有那一处读
      ``folder_paths.get_output_directory()``。以前这里自己拼了一遍，
      Desktop 一改 outputDir 就会出现"渲染写新根、清理扫旧根"的分叉。
    """
    try:
        from . import session as _sess

        root = _sess.store_root()
    except Exception:
        return None
    return root if os.path.isdir(root) else None


def _session_dirs(root):
    """总根下的会话目录（两层布局的 ``<剧本>/<版本>`` 与老的单层都算）。"""
    try:
        from . import session as _sess

        return _sess.iter_session_dirs(root)
    except Exception:
        # 拿不到 helper 就退回单层扫描，**绝不退回"扫所有子目录"**：
        # 剧本分组夹里没有 seg_NN.mp4，把它当会话扫会因为"没成片"而跳过，
        # 但把它当会话又去删文件是另一回事 —— 少扫比错扫安全。
        return [os.path.join(root, entry) for entry in sorted(os.listdir(root))
                if os.path.isdir(os.path.join(root, entry))]


def _queue_busy() -> bool:
    """ComfyUI 当前有没有任务**正在执行**。

    ★ 名字要读对：0.46 的 ``PromptQueue`` 属性是 ``currently_running``（dict）与
      ``queue``（list），见 ``execution.py:1340-1341``；``queue_running`` 只存在于
      ``/queue`` 的 **HTTP 响应**里（``server.py:1160``）。旧代码在对象上
      ``getattr(q, "queue_running")`` / ``"current_task"`` —— 两个都不存在，于是这道
      闸**恒为 False**，"正在渲染就别删中间文件"从头到尾没合上过。剩下三个候选名
      全试一遍，这样核心改名时是"多算忙"（宁可不删）而不是"永远不忙"。

    排队的任务**不算忙**：它还没碰文件。算进去会让排了几十条队列的用户永远清不了
    中间文件，而真正会被删坏的是"正在跑的那条"。
    """
    try:
        # 别在这里 import 任何可能不存在的符号：一旦抛异常就会走到
        # return True（保守当作忙），结果就是清理永远不执行。
        from server import PromptServer

        srv = PromptServer.instance
        q = getattr(srv, "prompt_queue", None)
        if q is None:
            return False
        for name in ("currently_running", "queue_running", "current_task"):
            if getattr(q, name, None):
                return True
        return False
    except Exception:
        # 拿不到就保守当作忙，宁可不删也别删错
        return True


def _dir_idle(path: str) -> bool:
    """目录里最新文件是否在 IDLE_MINUTES 分钟内被改过。改过 = 可能在渲染。"""
    try:
        newest = 0.0
        for name in os.listdir(path):
            try:
                m = os.path.getmtime(os.path.join(path, name))
            except OSError:
                continue
            newest = max(newest, m)
        if newest <= 0:
            return True
        return (time.time() - newest) > IDLE_MINUTES * 60
    except OSError:
        return True


# ---------------------------------------------------------------------------
# 清理动作
# ---------------------------------------------------------------------------
def sweep(force: bool = False) -> dict:
    """扫一遍并删除非白名单中间文件；断点/修复状态始终保留。返回统计。"""
    from .core.log import log

    stats = {"sessions": 0, "removed": 0, "bytes": 0, "skipped_busy": 0,
             "skipped_ongoing": 0, "timeline_removed": 0, "empty_dirs": 0}

    root = _session_root()
    if not root:
        return stats

    busy = (not force) and _queue_busy()

    for path in _session_dirs(root):
        entry = os.path.basename(os.path.normpath(path))
        stats["sessions"] += 1
        # 成片没出来 = 会话还在进行中 = 不动（见 _session_done 的说明）
        if not _session_done(path, entry):
            stats["skipped_ongoing"] += 1
            continue
        if busy or (not force and not _dir_idle(path)):
            stats["skipped_busy"] += 1
            continue

        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if _is_keep(name, entry):
                continue
            if not os.path.isfile(full):
                continue
            try:
                size = os.path.getsize(full)
                os.remove(full)
                stats["removed"] += 1
                stats["bytes"] += size
            except OSError as exc:
                log("cleanup: 删不掉 %s (%s)", full, exc)

    # 输出根目录：只清我们自己写出去的时间线缩略图。渲染进行中不删 —— 那张图正是
    # 画布上 Director 节点的预览输出，巡检把它删掉，面板就显示一张裂图。
    if not busy:
        try:
            from . import session as _sess

            out = _sess.output_root()
            for p in glob.glob(os.path.join(out, "h3_timeline_*.png")):
                if not _TIMELINE_RE.match(os.path.basename(p)):
                    continue
                try:
                    os.remove(p)
                    stats["timeline_removed"] += 1
                except OSError:
                    pass
        except Exception:
            pass

    # ★ 2026-12-05：空壳目录单独收一遍。渲染死在**加载模型那一步**（os error 1455
    #   那次就是这样）时，``Session.__init__`` 已经把目录建出来了、一段都没落盘 ——
    #   ``is_session_dir`` 按产物判它"不是会话"，所以上面那个循环从头到尾看不见它，
    #   而面板按从宽口径一直列着「0 段」。删除只用 ``os.rmdir``：非空即失败，
    #   这一步在原理上删不掉任何数据。
    if not busy:
        try:
            from . import session as _sess

            skeletons = _sess.empty_session_skeletons(root)
        except Exception:
            skeletons = []
        for path in skeletons:
            try:
                os.rmdir(path)
                stats["empty_dirs"] += 1
            except OSError as exc:
                log("cleanup: 空壳目录删不掉 %s (%s)", path, exc)

    if stats["removed"] or stats["timeline_removed"] or stats["empty_dirs"]:
        log("cleanup: 清掉 %d 个中间文件（%.1f MB）+ %d 张时间线图 + %d 个空壳会话目录",
            stats["removed"], stats["bytes"] / 1e6, stats["timeline_removed"],
            stats["empty_dirs"])
    return stats


def preview(force: bool = False) -> dict:
    """只列出"会删什么"，不真删。用来在动手前先看一眼。"""
    root = _session_root()
    out = {"sessions": [], "timeline": [], "empty": [], "busy": False}
    if not root:
        return out

    busy = (not force) and _queue_busy()
    out["busy"] = busy

    for path in _session_dirs(root):
        entry = os.path.basename(os.path.normpath(path))
        idle = _dir_idle(path)
        done = _session_done(path, entry)
        would = []
        keep = []
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            if not os.path.isfile(full):
                continue
            if _is_keep(name, entry):
                keep.append(name)
            elif done:
                would.append({"file": name,
                              "kb": round(os.path.getsize(full) / 1024, 1)})
            else:
                keep.append(name)      # 会话没成片 → 全部按"保留"显示
        from . import session as _sess

        out["sessions"].append({
            "session": entry,
            "script": _sess.script_of(path, root),
            "idle": idle,
            "done": done,
            "skipped": (not done) or busy or (not force and not idle),
            "keep": keep,
            "remove": would,
        })

    if not busy:
        try:
            from . import session as _sess

            # 与 sweep() 共用 session.output_root()，保证预览与删除同源。
            for p in glob.glob(os.path.join(_sess.output_root(),
                                           "h3_timeline_*.png")):
                if _TIMELINE_RE.match(os.path.basename(p)):
                    out["timeline"].append(os.path.basename(p))
        except Exception:
            pass

    # 空壳会话目录：sweep 会 rmdir 的就是这一批，预览必须一起列出来，否则
    # "动手前先看一眼"恰好漏掉它唯一会删的一类东西。
    if not busy:
        try:
            from . import session as _sess

            out["empty"] = [os.path.relpath(p, root).replace(os.sep, "/")
                            for p in _sess.empty_session_skeletons(root)]
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# 安装：atexit + 启动补清 + 定时巡检
# ---------------------------------------------------------------------------
def _on_exit():
    try:
        sweep(force=True)
    except Exception:
        pass


def _periodic():
    global _timer
    try:
        sweep()
    except Exception as exc:
        # ★ 不能静默吞掉。这个定时器**只在 install() 时挂一次**，之后靠自身
        #   递归续期：一旦这里抛出且不记日志，巡检就**永久停摆**，而用户毫无
        #   察觉 —— 会话目录再也不会被自动清理（只有下次重启才恢复）。
        from .core.log import log
        log("cleanup: 定时巡检失败（%s），本轮跳过、下轮继续", exc)
    _timer = threading.Timer(SWEEP_INTERVAL, _periodic)
    _timer.daemon = True
    _timer.start()


def install() -> bool:
    """注册清理。可重复调用；失败不影响节点本身可用。"""
    global _installed
    if _installed:
        return True
    _installed = True
    try:
        atexit.register(_on_exit)          # 1) 关闭 ComfyUI
    except Exception:
        pass
    # 2) 启动补清 + 3) 定时兜底：_periodic 的第一跳就是启动补清。以前这里先同步
    #    sweep() 一次、紧接着 _periodic() 又同步 sweep() 一次，在节点加载的主线程
    #    上把整棵输出树扫两遍。放到后台线程：清理本来就有 busy/idle 两道闸。
    global _timer
    try:
        _timer = threading.Timer(0, _periodic)
        _timer.daemon = True
        _timer.start()
    except Exception:
        pass
    return True
