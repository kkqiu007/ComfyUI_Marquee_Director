# -*- coding: utf-8 -*-
"""分镜 JSON 的落盘 / 读回：``H3StoryboardSave`` / ``H3StoryboardLoad``。

这两个节点最初是按更早的 H3 工作流里的槽位契约实现的——图里一直挂着 351
（② 剧本存档 JSON）和 340（⑭-D 读取存档 JSON），而**全机没有任何已安装的包
提供它们**，ComfyUI 里就是两个红色 missing node，点运行直接失败。槽位名与
输出顺序照原样实现，旧图不用改线。

===========  ==============  ==========================================
节点         槽位             说明
===========  ==============  ==========================================
Save         入 shots_json    只能接线（`force_input`，不占 widgets_values）
            出 文件名 / 保存路径 / 分镜资产结果JSON
Load         入 filename      下拉（启动时生成）+ path（手填路径兜底）
            出 分镜资产结果JSON / 文件名 / 文件路径
===========  ==============  ==========================================

★ 2026-10-10 节点 ID 统一成包内一致的 ``H3*`` 风格（原名 ``MinimaxH3SaveJson``
  / ``MinimaxH3LoadJson``）。改名不是好看：另一个已安装的包
  ``Comfyui-MinimaxH3-Ref2VA-Auto-Video`` **注册了同样的 ID**，谁后加载谁赢，
  于是这两个节点在同一个安装里显示成哪个包的哪个名字取决于目录扫描顺序。
  已存工作流里如果用到它们，把类型名换成 ``H3StoryboardSave`` /
  ``H3StoryboardLoad`` 即可，槽位一个没动。

存档落在会话目录里，和 Director 的 manifest、分段 mp4 同目录，方便一起打包
带走：``<输出目录>/h3_continuous/<剧本名>/<版本名>/storyboard.json``。
"""

from __future__ import annotations

import json
import ntpath
import os
import time

from comfy_api.latest import io

from .core.log import log
# ★ 路径与名字都从 session 拿：**同一个函数**，不再自己拼 ``<output>/h3_continuous``。
#   以前这里独立算了一份根、Director 又算一份，ComfyUI 的 outputDir 一改，
#   存档写新根、渲染留旧根，面板就查不到自己刚存的那份。
from .session import MANIFEST_NAME, output_root, resolve_session_dir, store_root

CATEGORY = "ComfyUI_Marquee_Director/3 · 独立工具"

ARCHIVE_NAME = "storyboard.json"
NO_FILE = "(暂无 JSON)"
MAX_OPTIONS = 80
MAX_ARCHIVE_SIZE = 16 * 1024 * 1024

# 报错/日志里的人话名字：与 display_name 同源，用户看得见的就这一个词。
SAVE_LABEL = "H3 剧本存档"
LOAD_LABEL = "H3 剧本读档"


def write_storyboard(directory, text):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, ARCHIVE_NAME)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt >= 5:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                raise
            time.sleep(0.05 * (attempt + 1))
    return path


# --------------------------------------------------------------------------
# 路径
# --------------------------------------------------------------------------
def list_archives(limit=MAX_OPTIONS):
    """``output/h3_continuous/`` 下所有 .json，按修改时间倒序，返回相对路径。

    ``manifest.json`` 不算存档：它和 storyboard.json 住在同一个目录，按 mtime 排序
    时**永远排在刚渲过的会话档前面**，选中它只会让 Director 报「没有 shots_info」。
    """
    root = store_root()
    found = []
    if os.path.isdir(root):
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                if not name.lower().endswith(".json") or name == MANIFEST_NAME:
                    continue
                full = os.path.join(dirpath, name)
                try:
                    mtime = os.path.getmtime(full)
                except OSError:
                    continue
                rel = os.path.relpath(full, root).replace("\\", "/")
                found.append((mtime, rel))
    found.sort(reverse=True)
    rels = [rel for _m, rel in found[:limit]]
    return rels or [NO_FILE]


def _allowed_roots():
    """允许读档的根，全部先解析成真实路径。"""
    roots = []
    for base in (output_root(), store_root()):
        try:
            roots.append(os.path.realpath(base))
        except (OSError, ValueError):
            pass
    return roots


def _inside_allowed_roots(real):
    """用 commonpath 判断真实路径是否仍在 output/store 根内。"""
    for root in _allowed_roots():
        try:
            if os.path.normcase(os.path.commonpath((root, real))) == os.path.normcase(root):
                return True
        except (OSError, ValueError):
            continue
    return False


def _is_absolute_path(text):
    # ntpath 让 C:/...、UNC 在 POSIX 上也不会被误当成相对路径。
    return (os.path.isabs(text) or ntpath.isabs(text)
            or text.startswith(("/", "\\")) or bool(ntpath.splitdrive(text)[0]))


def _relative_path(text):
    """归一化相对路径，并拒绝任何父目录跳转。"""
    normalized = text.replace("/", os.sep).replace("\\", os.sep)
    if ".." in normalized.split(os.sep) or "\x00" in normalized:
        raise ValueError(
            "%s：路径不能包含 ../ 或父目录跳转。" % LOAD_LABEL)
    return normalized


def _validate_archive(real, requested):
    """校验候选真实路径：JSON 后缀、普通文件、16MB 上限。"""
    for value in (requested, real):
        if os.path.splitext(value)[1].lower() != ".json":
            raise ValueError("%s：只允许读取 .json 存档。" % LOAD_LABEL)
    try:
        if os.path.exists(real):
            if not os.path.isfile(real):
                raise ValueError("%s：路径指向目录或非普通文件。" % LOAD_LABEL)
            if os.path.getsize(real) > MAX_ARCHIVE_SIZE:
                raise ValueError(
                    "%s：存档超过 %.0f MB 上限。"
                    % (LOAD_LABEL, MAX_ARCHIVE_SIZE / 1024 / 1024))
    except OSError as exc:
        raise ValueError("%s：无法检查存档文件：%s" % (LOAD_LABEL, exc)) from exc
    return real


def _confine_candidate(candidate, requested):
    real = os.path.realpath(candidate)
    if not _inside_allowed_roots(real):
        raise ValueError(
            "%s：路径必须位于 ComfyUI 输出目录内（防止读档节点读任意文件）。"
            % LOAD_LABEL)
    return _validate_archive(real, requested)


def resolve_candidate(filename, path=""):
    """把下拉文件名与手填路径合成为一个受约束的真实路径。

    相对 ``path`` 保持旧行为：先找输出根，再找 store 根；``filename`` 只从
    store 根解析。所有分支都先 realpath，再用 commonpath 限制在 output/store
    内，因此 ``../``、绝对路径越界和符号链接越界都不能读到根外文件。
    """
    text = str(path or "").strip()
    if text:
        if _is_absolute_path(text):
            return _confine_candidate(text, text)
        normalized = _relative_path(text)
        for base in (output_root(), store_root()):
            candidate = os.path.join(base, normalized)
            real = _confine_candidate(candidate, normalized)
            if os.path.exists(real):
                return real
        # 都没命中：代表路径取**用户写的那种**解释（输出根 + 相对路径）。以前回
        # store 根，于是填 h3_continuous/x/storyboard.json 会得到
        # output/h3_continuous/h3_continuous/x/storyboard.json —— 一个永远不可能
        # 存在的重复前缀路径，用户照着它找文件只会更迷糊（实测 2026-12-05）。
        return _confine_candidate(os.path.join(output_root(), normalized), normalized)

    name = str(filename or "").strip()
    if not name or name == NO_FILE:
        return ""
    if _is_absolute_path(name):
        raise ValueError("%s：filename 必须使用 store 内的相对路径。" % LOAD_LABEL)
    normalized = _relative_path(name)
    return _confine_candidate(os.path.join(store_root(), normalized), normalized)


def _names_from_payload(text):
    """从分镜 JSON 里取出 ``(会话名, 剧本名)`` —— 与 Director 读的是同两个键。

    ★ 存档必须落到**渲染所在的目录**里。以前这里只认 ``session_name``，兜底
      ``h3_pack``；Director 兜底却是另一个名字，于是同一份剧本的存档和段文件
      分居两个目录，面板查不到、"拷给别人复用"也拷不到东西。现在两边共用
      ``session.resolve_session_dir``，同一个输入必然同一个目录。
    """
    try:
        payload = json.loads(text)
    except (ValueError, TypeError):
        return "", ""
    if not isinstance(payload, dict):
        return "", ""
    return (str(payload.get("session_name") or payload.get("session") or "").strip(),
            str(payload.get("script_name") or payload.get("project") or "").strip())


# --------------------------------------------------------------------------
# Save / Load core functions
# --------------------------------------------------------------------------
def save_storyboard_json(shots_json):
    """校验并原子写入 storyboard.json，返回 ``(shots_json, filename, path)``。"""
    text = str(shots_json or "").strip()
    if not text:
        raise ValueError(
            "%s：shots_json 是空的，没有东西可以存档。" % SAVE_LABEL)

    # 解析失败绝不落盘，避免写进兜底目录造成与渲染目录分叉。
    try:
        payload = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "%s：shots_json 不是合法的 JSON（%s）—— 没有存档。"
            "上游（H3 导演 / H3 分镜 PACK）的输出一定是 JSON 对象；"
            "这里收到别的文本通常说明这个槽位接错了线。" % (SAVE_LABEL, exc))
    if not isinstance(payload, dict):
        raise ValueError(
            "%s：shots_json 解析出来是 %s，不是 JSON 对象 —— 没有存档。"
            "分镜 JSON 的顶层必须是对象（含 session_name / script_name / shots）。"
            % (SAVE_LABEL, type(payload).__name__))

    version, script = _names_from_payload(text)
    directory, _script, name = resolve_session_dir(version, script=script)
    path = write_storyboard(directory, text)

    log("%s: %s (%d chars, 剧本=%s, 会话=%s)",
        SAVE_LABEL, path, len(text), _script or "（单层）", name)
    return text, ARCHIVE_NAME, path


def fingerprint_storyboard(filename=NO_FILE, path=""):
    """读档指纹：文件会被改写，绝不能吃缓存。"""
    try:
        cand = resolve_candidate(filename, path)
        return "%s:%s" % (cand, os.path.getmtime(cand))
    except (OSError, ValueError):
        return "missing"


def load_storyboard_json(filename=NO_FILE, path=""):
    """安全校验并读回分镜 JSON，返回 ``(shots_json, filename, path)``。"""
    cand = resolve_candidate(filename, path)
    if not cand:
        raise FileNotFoundError(
            "%s：还没选文件。先跑一遍「%s」节点，"
            "或在路径兜底里填上 JSON 的路径。" % (LOAD_LABEL, SAVE_LABEL))
    if not os.path.exists(cand):
        raise FileNotFoundError(
            "%s：文件不存在 —— %s" % (LOAD_LABEL, cand))

    with open(cand, "rb") as handle:
        raw = handle.read(MAX_ARCHIVE_SIZE + 1)
    if len(raw) > MAX_ARCHIVE_SIZE:
        raise ValueError(
            "%s：存档超过 %.0f MB 上限。"
            % (LOAD_LABEL, MAX_ARCHIVE_SIZE / 1024 / 1024))
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    log("%s: %s (%d chars)", LOAD_LABEL, cand, len(text))
    return text, os.path.basename(cand), cand


# --------------------------------------------------------------------------
# Unified Save / Load
# --------------------------------------------------------------------------
class H3StoryboardIO(io.ComfyNode):
    """合并后的剧本读写节点：mode=load 读回分镜 JSON，mode=save 落盘存档。"""

    @classmethod
    def define_schema(cls):
        options = list_archives()
        return io.Schema(
            node_id="H3StoryboardIO",
            display_name="H3 剧本读写（存档/读档合一）",
            category=CATEGORY,
            is_output_node=True,
            description=(
                "统一的剧本存档/读档节点：\n"
                "· mode=load：从 h3_continuous/**/*.json 读回定稿分镜 JSON；\n"
                "· mode=save：将接入的 shots_json 写到 "
                "output/h3_continuous/<剧本名>_vN/storyboard.json。\n\n"
                "内置完整路径安全校验与原子写入实现。"
            ),
            inputs=[
                io.Combo.Input(
                    "mode", display_name="模式",
                    options=["load", "save"], default="load",
                    tooltip="load = 读档（读回已有 JSON）；save = 存档（将 shots_json 落盘）。"),
                io.String.Input(
                    "shots_json", display_name="分镜JSON（存档用）",
                    default="", force_input=True, optional=True,
                    tooltip="mode=save 时接入 H3 导演 / H3 分镜 PACK 的 shots_json。"),
                io.Combo.Input(
                    "filename", display_name="存档文件（读档用）",
                    options=options, default=options[0] if options else NO_FILE,
                    optional=True,
                    tooltip="mode=load 时的存档下拉（启动时扫描，新文件可填下面 path）。"),
                io.String.Input(
                    "path", display_name="路径兜底（读档用）",
                    default="", optional=True, advanced=True,
                    tooltip="mode=load 时手填路径（绝对路径或相对输出根路径，"
                            "如 h3_continuous/茜色_v1/storyboard.json），填了优先使用。"),
            ],
            outputs=[
                io.String.Output("shots_json", display_name="分镜资产结果JSON"),
                io.String.Output("filename", display_name="文件名"),
                io.String.Output("path", display_name="文件路径"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, mode="load", shots_json=None,
                           filename=NO_FILE, path=""):
        if str(mode or "load").strip().lower() == "load":
            return fingerprint_storyboard(filename, path)
        return None

    @classmethod
    def execute(cls, mode="load", shots_json=None, filename=NO_FILE,
                path="") -> io.NodeOutput:
        m = str(mode or "load").strip().lower()
        if m == "save":
            return io.NodeOutput(*save_storyboard_json(shots_json))
        if m == "load":
            return io.NodeOutput(*load_storyboard_json(filename=filename, path=path))
        raise ValueError("H3 剧本读写：不支持的模式 %r（只认 load / save）。" % mode)


def register_with_extension(ext):
    """Return node classes for MarqueeDirectorExtension.get_node_list()."""
    return [H3StoryboardIO]
