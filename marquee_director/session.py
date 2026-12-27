"""On-disk state for one chain.

A chain is not a single render, it is N renders that each take minutes. Keeping
them in a session folder is what makes the pack usable:

* **Resume.** Re-queueing after a crash, an OOM or a Ctrl-C reuses every segment
  whose settings did not change and only renders the rest.
* **Edit one segment.** Change segment 4's prompt and segments 1-3 are reused;
  4 onward re-render, because each cache key folds in the key of the segment
  before it.
* **Repair.** The repair node needs the previous segment's tail and the tail the
  *next* segment already continued from. Both are on disk.

布局（**全包只有 ``output_root()`` 这一处碰 ComfyUI 的输出目录**）::

    <ComfyUI 输出目录>/h3_continuous/<剧本名>/<版本名>/     现行
    <ComfyUI 输出目录>/h3_continuous/<会话名>/              升级前的单层布局

剧本名取 PACK 头部的 Project（或「H3 链路设置」上显式填的「剧本名称」），
会话名取「会话名」控件（裸 ``vN`` 补成 ``<剧本名>_vN``）；留空时自动取下一号，所以同一部剧本每次
**全新渲染**（复用关掉）都开一个新文件夹，上一版的产出原封不动还在。

★ 老的单层目录**原位沿用、不搬**。缓存键算的是内容而不是路径，但段文件躺在
  哪个目录是断点续渲的立足点：换了根，已渲的 18 段对新一轮而言不存在，
  等于凭空一次全量重渲。所以 ``resolve_session_dir`` 先认旧目录，只有旧目录
  没有产出（或本次明确要重开一轮）才落到两层布局。
"""

import hashlib
import json
import os
import re
import time

import folder_paths

from .contracts.payloads import (
    Digests,
    FaceRefine,
    Refine,
    cache_view,
    from_wire,
)
from .core.env import env_int
from .core.grid import FPS
from .core.log import warn
from .core.naming import (  # noqa: F401  （归一化只有一套实现，见 core/naming.py）
    UNNAMED,
    VERSION_PREFIX,
    WIN_RESERVED,
    sanitize,
)

ROOT = "h3_continuous"
MANIFEST_VERSION = 2
#: 会话目录里的断点记录文件名。存档下拉（``json_io_nodes.list_archives``）要靠它
#: 把账本从「剧本存档」里剔出去 —— 渲染过的会话一定有这么一个 json。
MANIFEST_NAME = "manifest.json"
#: 磁盘补齐（``recovered``）的记录按段长对账时允许的帧数误差。正常是逐帧相等，
#: 留 2 帧是给容器探测的边界情况；分镜真被改过时差的是几十上百帧，判得开。
RECOVERED_LENGTH_SLACK = 2
#: 断点续渲遇到「除种子外全都一致」的已渲段时，是否沿用记录里的种子、把这段当成复用
#: 产物（1 = 是，默认）。
#:
#: ★ 为什么默认要开（2026-12-05 实测）：种子是 :func:`segment_key` 的一个成分，而
#:   段与段之间还靠 ``prev`` 串成链 —— 于是用户换了种子（上一次是随机种子、这一次
#:   填了固定值）时**第一段就 miss**，后面段段的 ``prev`` 跟着变，整条链从头重烧。
#:   实测一次 5 段续渲全 miss，约 30 分钟 GPU 花在重烧已经躺在盘上的段上。
#:   而"这段不用重烧"和"这段的种子是多少"是两件事：复用意味着本运行根本不读它去做
#:   扩散，它对成片后面的画面没有任何影响 —— 与 ``seed_qc`` / ``nan_reseed`` /
#:   ``reseeded`` 那几条"从 manifest 领回种子"是同一条理由。
#:   想按新种子重拍就别开断点续渲（用全部渲染），别在续渲里期望换内容。
#:   设 0 恢复严格口径：种子不同 = 整链重烧。改后需重启 ComfyUI 才生效。
RESUME_ADOPT_SEED = env_int("MARQUEE_RESUME_ADOPT_SEED", 1, lo=0, hi=1)


def output_root():
    """全包唯一的产出根。

    ComfyUI Desktop 的 ``--output-directory`` 是**可变的**（这台机器上它就换过
    几次），所以任何写死的输出根都会在某次改设置之后把产出分到两棵树里 ——
    表现就是老问题：面板说「会话目录不存在」、断点渲染从第 1 段重来。
    只有这一个函数碰 ``folder_paths``，其余模块（cleanup / json_io / director /
    routes）一律经由它。
    """
    return folder_paths.get_output_directory()


def store_root():
    """``<输出目录>/h3_continuous``，节点包全部产出的总根。"""
    return os.path.join(output_root(), ROOT)


# ``seg_01.mp4`` / ``seg_01.tail.wav`` / ``seg_01.frames.mkv`` … 都算段产物。
_SEG_FILE_RE = re.compile(r"^seg_\d+([._].+)?$")


def is_session_dir(path, allow_empty=False):
    """这个目录本身是一个会话的产出目录吗（而不是「剧本」那层分组夹）？

    判据只看产物，不看名字：有 manifest.json、有任一 ``seg_NN.*``、或者有和
    目录同名的成片，就算。剧本夹里只有 ``vN`` 子目录，没有这些文件，
    于是不会被误当成会话 —— 一旦误认，清理扫描会把整部剧本的产出当"没成片
    的中间文件"扫掉。

    ★ ``allow_empty``：**没有产物也没有子目录**的目录算不算。默认不算（清理
      扫描的口径 —— 宁可少扫）。面板要传 True：刚开始渲、一段都还没落盘的新
      会话正是这个形态，判成剧本夹的话，面板对一个正在渲的会话永远显示不出
      目录（routes 的 ``_find_session`` 就是为这个才从宽的）。

    ★ 2026-12-05：这个参数就是为了**消灭第二套判据**。以前 routes 自己抄了一份
      （"没子目录就当会话"），和这里的"看产物"在空目录上判得不一样 —— 渲染死在
      加载模型那一步时 ``Session`` 已经建好了目录，于是面板说"这是个会话、0 段"，
      而清理扫描说"这不是会话"，那个空壳就**永远留在那儿**（见
      :func:`empty_session_skeletons`）。两边读同一个函数，分歧只剩这一个开关。
    """
    if not os.path.isdir(path):
        return False
    try:
        names = os.listdir(path)
    except OSError:
        return False
    if not names:
        return bool(allow_empty)
    here = os.path.basename(os.path.normpath(path))
    has_sub = False
    for name in names:
        if name == MANIFEST_NAME or _SEG_FILE_RE.match(name):
            return True
        if name == here + ".mp4":
            return True
        if not has_sub and os.path.isdir(os.path.join(path, name)):
            has_sub = True
    return bool(allow_empty) and not has_sub


def empty_session_skeletons(root=None):
    """总根下**完全空着**的会话目录：建了目录却一段都没落盘的残壳。

    怎么来的：``Session.__init__`` 先 ``makedirs`` 再渲，所以"崩在加载模型那一
    步"（2026-12-05 的 os error 1455 就是）每次都会留下一个空壳。它有名字没产物
    —— 面板按从宽口径认它是会话（于是显示「0 段」），``is_session_dir`` 按产物判
    它不是，清理扫描因此永远看不见它。

    只收**真的空**的目录，且深度限在总根下两层（``<剧本>/<版本>`` 与老的单层），
    再深不碰 —— 那不是本包建的。调用方用 ``os.rmdir`` 删：非空即失败，所以这一
    步**在原理上删不掉任何数据**。
    """
    root = root or store_root()
    out = []
    if not os.path.isdir(root):
        return out
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return out
    for entry in entries:
        path = os.path.join(root, entry)
        if not os.path.isdir(path):
            continue
        try:
            if not os.listdir(path):
                out.append(path)
        except OSError:
            continue
        try:
            children = sorted(os.listdir(path))
        except OSError:
            continue
        for child in children:
            sub = os.path.join(path, child)
            if not os.path.isdir(sub):
                continue
            try:
                if not os.listdir(sub):
                    out.append(sub)
            except OSError:
                continue
    return out


def iter_session_dirs(root=None):
    """列出总根下所有会话目录：新的两层（``<剧本>/<版本>``）与老的单层都认。

    深度刻意封在 2 —— 再深没有意义，而且会让清理扫描走进用户的其它目录。
    """
    root = root or store_root()
    out = []
    if not os.path.isdir(root):
        return out
    try:
        entries = sorted(os.listdir(root))
    except OSError:
        return out
    for entry in entries:
        path = os.path.join(root, entry)
        if not os.path.isdir(path):
            continue
        if is_session_dir(path):
            out.append(path)
            continue
        try:
            subs = sorted(os.listdir(path))
        except OSError:
            continue
        for sub in subs:
            leaf = os.path.join(path, sub)
            if os.path.isdir(leaf) and is_session_dir(leaf):
                out.append(leaf)
    return out


def script_of(session_dir, root=None):
    """会话目录归属的剧本名。

    现行一级布局 ``<剧本名>_vN`` 从目录名里剥；老的两层布局取上一层；
    老的单层、自定义名取不出来，返回 ''。
    """
    path = os.path.normpath(str(session_dir))
    parent = os.path.dirname(path)
    if os.path.normcase(parent) == os.path.normcase(root or store_root()):
        return split_v_serial(os.path.basename(path))[0]
    return os.path.basename(parent)


#: 「没填 / 占位数」的会话名 —— 这些不算用户指定，交给自动命名。
_PLACEHOLDER_SESSIONS = frozenset(("", "auto", "h3_pack", "project_name_fix3"))
#: 会话名里的 v 序列号（``v5`` / ``剧本名_v5``）
_V_SERIAL_RE = re.compile(r"^(?P<script>.*)_v(?P<no>\d+)$", re.I)
_PLAIN_V_RE = re.compile(r"^v(?P<no>\d+)$", re.I)


def is_placeholder_session(name) -> bool:
    """这个会话名是"没填"或模板占位数吗？"""
    text = str(name or "").strip().lower()
    if not text or text in _PLACEHOLDER_SESSIONS:
        return True
    return text.startswith("project_name") or text.startswith("unnamed")


def split_v_serial(name):
    """``<剧本名>_v5`` → ``(剧本名, 'v5')``；``v5`` → ``('', 'v5')``。"""
    text = str(name or "").strip()
    m = _PLAIN_V_RE.match(text)
    if m:
        return "", "v" + m.group("no")
    m = _V_SERIAL_RE.match(text)
    if m:
        return m.group("script"), "v" + m.group("no")
    return "", ""


def _highest_serial(script):
    """该剧本已有的最大 v 序列号：一级 ``<剧本>_vN`` 与老两层 ``<剧本>/vN`` 都算。"""
    highest = 0
    store = store_root()
    try:
        flat = os.listdir(store) if os.path.isdir(store) else []
    except OSError:
        flat = []
    for entry in flat:
        ps, serial = split_v_serial(entry)
        if serial and ps == script and os.path.isdir(os.path.join(store, entry)):
            highest = max(highest, int(serial[1:]))
    legacy = os.path.join(store, script)
    try:
        subs = os.listdir(legacy) if os.path.isdir(legacy) else []
    except OSError:
        subs = []
    for sub in subs:
        m = _PLAIN_V_RE.match(sub) or _V_SERIAL_RE.match(sub)
        if m and os.path.isdir(os.path.join(legacy, sub)):
            highest = max(highest, int(m.group("no")))
    return highest


def derive_session_name(script, explicit="", fresh=False):
    """统一的会话名 = 目录名 = 成片名：**剧本名 + v 序列号**。

    1. 用户填了**明确的自定义名**（不是占位、也不是裸 ``vN``）→ 原样 sanitize；
    2. 填的是裸 ``vN`` 或 ``<剧本名>_vN`` → ``<剧本名>_vN``；
    3. 没填 / 占位 → 取该剧本已有的最大序列号接着用，``fresh=True``（复用关掉）
       永远另开下一号。

    ``script`` 为空时退回 ``explicit``（源视频切分 / 手搓 JSON，没处取剧本名）。
    """
    s = sanitize(script) if str(script or "").strip() else ""
    raw = str(explicit or "").strip()
    explicit_clean = sanitize(raw) if raw else ""

    if explicit_clean and not is_placeholder_session(raw):
        serial = split_v_serial(explicit_clean)[1]
        if serial:
            return ("%s_%s" % (s, serial)) if s else serial
        return explicit_clean                     # 真·自定义名，尊重用户

    if not s:
        return explicit_clean or UNNAMED
    highest = _highest_serial(s)
    return "%s_v%d" % (s, highest + 1 if fresh or highest == 0 else highest)


def resolve_session_dir(version="", script="", fresh=False):
    """``(会话名, 剧本名)`` -> ``(目录, 生效的剧本名, 生效的会话名)``。

    现行布局只有一级：``h3_continuous/<剧本名>_vN/``，成片 ``<剧本名>_vN.mp4``。
    老布局**原位沿用、不搬**（搬了等于已渲段全部失效、整条重渲），除非本次
    明确重开一轮（``fresh``）：

    1. 老单层 ``h3_continuous/<会话名>/`` 有产出 → 沿用；
    2. 老两层 ``h3_continuous/<剧本名>/vN/`` 有产出 → 沿用；
    3. 否则 ``h3_continuous/<derive_session_name(...)>/``。
    """
    v = sanitize(version) if str(version or "").strip() else ""
    s = sanitize(script) if str(script or "").strip() else ""
    store = store_root()
    if s and v:
        _ps, _serial = split_v_serial(v)
        if _serial and (_ps == s or not _ps):
            v = _serial

    name = derive_session_name(s, v, fresh)
    if not fresh:
        for cand in (v, s):
            if cand and is_session_dir(os.path.join(store, cand)):
                return os.path.join(store, cand), "", cand
        serial = split_v_serial(name)[1]
        if s and serial:
            legacy = os.path.join(store, s, serial)
            if is_session_dir(legacy):
                return legacy, s, serial
    return os.path.join(store, name), (s if split_v_serial(name)[1] else ""), name


# 每个 CPU 块最多搬运/转换的元素数。直接 ``cpu().numpy().tobytes()`` 会为整段
# 参考视频一次性复制数十 MB，且 numpy 不支持 bfloat16；按块 view(uint8) 既保留
# f16/bf16 的完整位模式，也把主机内存峰值限制在一个块内。
_TENSOR_HASH_CHUNK_ELEMENTS = 1 << 20


def _tensor_chunks(tensor, limit=_TENSOR_HASH_CHUNK_ELEMENTS):
    """按逻辑顺序切出小块，不先 flatten/contiguous 整个 tensor。"""
    if tensor.numel() <= limit:
        yield tensor
        return
    axis = 0
    while axis < tensor.ndim and tensor.shape[axis] == 1:
        axis += 1
    if axis >= tensor.ndim:  # 标量不可能超过 limit，保守兜底
        yield tensor
        return
    # 此轴每一片后面的元素数；若一片仍超限，递归继续切后面的轴。
    inner = tensor.numel() // tensor.shape[axis]
    step = max(1, limit // inner)
    for start in range(0, tensor.shape[axis], step):
        yield from _tensor_chunks(
            tensor.narrow(axis, start, min(step, tensor.shape[axis] - start)),
            limit)


def digest(value):
    """Stable short digest of anything a segment input can be.

    Tensor content is hashed in full, never sampled: a change in any frame must
    invalidate the cache. Shape and dtype are part of the fingerprint. Chunks are
    made contiguous and moved to CPU one at a time, then viewed as raw bytes so
    bfloat16 and float16 work without numpy dtype support or one huge bytes copy.
    torch remains optional for non-tensor values.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover
        torch = None

    if torch is not None and isinstance(value, torch.Tensor):
        h = hashlib.sha1()
        h.update(repr((tuple(value.shape), str(value.dtype), value.numel()))
                 .encode("utf-8", "replace"))
        for piece in _tensor_chunks(value):
            cpu = piece.detach().contiguous().cpu()
            # uint8 view preserves f16/bf16 bit patterns exactly and gives numpy
            # a dtype it always understands. h.update consumes the buffer without
            # materialising another whole-tensor bytes object.
            raw = cpu.reshape(-1).view(torch.uint8).numpy()
            h.update(raw)
        return h.hexdigest()[:16]
    if isinstance(value, dict) and "waveform" in value:
        return "audio:%s:%s" % (digest(value["waveform"]), value.get("sample_rate"))
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(digest(v) for v in value) + "]"
    return hashlib.sha1(repr(value).encode("utf-8", "replace")).hexdigest()[:16]


def _option_key(value):
    """Mixed-type option keys still get a deterministic, collision-resistant order."""
    return (type(value).__module__, type(value).__qualname__, repr(value))


def _option_value(value):
    """Stable token for an extra option; tensors use the full-content digest."""
    if isinstance(value, dict):
        items = sorted(value.items(), key=lambda item: _option_key(item[0]))
        return "dict:" + repr([(_option_key(k), _option_value(v))
                               for k, v in items])
    if isinstance(value, (list, tuple)):
        return type(value).__name__ + ":" + repr(
            [_option_value(v) for v in value])
    if isinstance(value, (set, frozenset)):
        return type(value).__name__ + ":" + repr(
            sorted((_option_value(v) for v in value)))
    try:
        return "digest:" + digest(value)
    except Exception:
        return "repr:" + repr(value)


def sampler_digest(sampler):
    """Stable fingerprint of a SAMPLER implementation and all extra options.

    ``repr()`` alone carries memory addresses, while a name alone collides across
    modules. Include the callable's module/qualified name and stably sorted option
    keys plus value tokens so changing an option cannot silently reuse old video.
    """
    fn = getattr(sampler, "sampler_function", None)
    implementation = fn if fn is not None else type(sampler)
    name = (getattr(implementation, "__qualname__", None)
            or getattr(implementation, "__name__", None)
            or type(implementation).__qualname__)
    module = getattr(implementation, "__module__", None) \
        or type(implementation).__module__
    extra = getattr(sampler, "extra_options", None) or {}
    items = [(_option_key(key), _option_value(value))
             for key, value in extra.items()]
    items.sort(key=lambda item: item[0])
    payload = repr((module + "." + name, items))
    return hashlib.sha1(payload.encode("utf-8", "replace")).hexdigest()[:16]


def model_digest(model):
    """Fingerprint the model patcher well enough to notice a LoRA change.

    Weights themselves are never hashed -- far too slow. This sees the model class
    and every patch key with its strengths, which covers adding, removing or
    re-weighting a LoRA. It does *not* see a swapped checkpoint file of the same
    class: rename the session or turn ``resume`` off when you change one.
    """
    try:
        parts = [type(getattr(model, "model", model)).__name__]
        for key, patches in sorted(getattr(model, "patches", {}).items()):
            strengths = []
            for patch in patches:
                strengths += [round(float(v), 6) for v in patch[:1] + patch[2:3]
                              if isinstance(v, (int, float))]
            parts.append("%s:%s" % (key, strengths))
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]
    except Exception:  # never let a cache key break a render
        return "unknown"


def vae_source_path(vae):
    """Which checkpoint file a loaded VAE came from, when ComfyUI recorded one.

    ``VAELoader.load_vae`` (comfy ``nodes.py``) sets
    ``vae.patcher.cached_patcher_init = (load_vae_patcher, (vae_path, metadata, device))``
    whenever the VAE is backed by a single file -- so the path is already in the
    object, it just was not being read. That is the identity which does not move:
    the in-memory tensors get offloaded, requantised and re-uploaded between
    segments by comfy-aimdo, and the file on disk does not care.
    """
    init = getattr(getattr(vae, "patcher", None), "cached_patcher_init", None)
    if isinstance(init, (tuple, list)) and len(init) >= 2:
        args = init[1]
        if isinstance(args, (tuple, list)) and args and isinstance(args[0], str):
            return args[0], (args[1] if len(args) > 1 else None)
    return None, None


def _checkpoint_digest(path, metadata=None, windows=6, span=65536):
    """Hash a safetensors file cheaply enough to run on every identity call.

    The header (every tensor name, shape, dtype and offset) plus a fixed set of
    byte windows spread through the data section. That is both cheaper and
    *stronger* than sampling live tensor heads: it separates two checkpoints with
    the same architecture and different weights -- here
    ``minimax_h3_mt_video_vae_int8_convrot`` against ``minimax_h3_video_vae_int8_convrot``,
    712 bytes apart -- which no name/shape sampling can ever see.
    """
    h = hashlib.sha1()
    h.update(os.path.basename(path).encode("utf-8", "replace"))
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as fh:
        head = fh.read(8)
        n = int.from_bytes(head, "little") if len(head) == 8 else 0
        if n <= 0 or n > (1 << 24):
            n = 0
        h.update(fh.read(n))
        body = max(0, size - 8 - n)
        if body:
            step = max(span, body // max(1, windows))
            for i in range(windows):
                fh.seek(8 + n + min(i * step, max(0, body - span)))
                h.update(fh.read(span))
    if metadata:
        h.update(repr(sorted((str(k), str(v)) for k, v in dict(metadata).items()))
                 .encode("utf-8", "replace"))
    return h.hexdigest()[:16]


_VAE_DIGEST_MEMO = {}


def vae_digest(vae):
    """Fingerprint the VAE weights well enough to notice a swapped checkpoint.

    ``model_digest`` 刻意不碰权重，``nodes._render_identity`` 只收模块级常量，于是
    两者都看不见**决定解码出什么样像素的那一样东西**：加载的是哪一份 VAE 权重。
    2026-12-10 实测：把 VAELoader 换成另一份权重后，前两段全部「复用磁盘缓存」，
    新权重一帧都没解出来 —— 换 VAE 在缓存眼里等于什么都没发生。

    ★ 2026-12-11 改成读**磁盘上的那份 checkpoint**，不再读活的张量。原来那版取每个
    参数头 256 个元素，docstring 自己就警告过「直接哈希 QuantizedTensor 会随模型处于
    刚建好 / 在显卡上 / 已卸载而变，那是把缓存判据变成掷骰子」—— 加了 ``_qdata``
    仍然中招：同一条链、同一个 VAELoader、同一个文件，段 1 与段 2 记下的身份是
    ``cca252eb04007218`` 与 ``e05993644ea02039``（工作流里只有 node 5 一个视频
    VAE，指向 ``minimax_h3_mt_video_vae_int8_convrot.safetensors``，无分支）。
    骰子已经掷出去了：``nodes._identity_vae_only`` 把这种抖动判成"换了另一份解码
    权重"，``director`` 于是要求整段重渲 —— 而 2026-12-05 那条注释骂的正是这种
    白烧。附带后果更难看：manifest 里的身份说谎，排查时被引向"你换过 VAE 吗"。

    文件不可得（pixel_space、image TAESD 这类没有单一 backing file 的 VAE）时才退回
    采样活张量，那条路确实和显存状态有关，见 ``_live_tensor_digest``。
    """
    try:
        path, metadata = vae_source_path(vae)
        if path and os.path.isfile(path):
            key = os.path.abspath(path)
            hit = _VAE_DIGEST_MEMO.get(key)
            if hit is not None:
                return hit
            digest = _checkpoint_digest(key, metadata)
            _VAE_DIGEST_MEMO[key] = digest
            return digest
    except Exception:  # never let a cache key break a render
        pass
    return _live_tensor_digest(vae)


def _live_tensor_digest(vae):
    """Fallback fingerprint from live parameters, for VAEs with no backing file.

    全量哈希太慢（2.8 GB）。这里取每个参数的头 256 个元素，连同名字与形状一起
    哈希：足以把两份权重分开，但**只差在张量尾部深处**的权重会漏掉。量化权重走
    ``_qdata``（int8 原始存储）读：``QuantizedTensor`` 的 ``detach`` / ``cpu`` /
    ``float`` 返回的仍是 ``QuantizedTensor``，直接哈希它会随模型处于"刚建好 / 在
    显卡上 / 已卸载"而变 —— 所以有文件就别走这条。
    """
    try:
        import torch
        model = getattr(vae, "first_stage_model", vae)
        h = hashlib.sha1()
        for name, param in sorted(model.named_parameters()):
            source = getattr(param, "_qdata", None)
            if source is None:
                source = param
            head = source.detach().reshape(-1)[:256]
            h.update(name.encode("utf-8", "replace"))
            h.update(str(tuple(param.shape)).encode())
            h.update(head.to(torch.float32).cpu().numpy().tobytes())
        return h.hexdigest()[:16]
    except Exception:  # never let a cache key break a render
        return "unknown"


# 渲染管线标识。改动 render_segment 的**渲染逻辑本身**（不是可调参数）时必须
# bump：它进缓存键，bump 会让所有段重渲 —— 这正是目的，旧缓存是旧逻辑的产物。
#
# 历史：
#   v1  cond 引导（_pin_latent 只写 minimax_keyframes）
#   v2  cond 引导 + latent 直写 + noise_mask（apply_latent_continue，2026-09-15）
#
# ⚠️ 已知混合产物：会话 v18_en_v5 的段 1/2 是 v1 渲染的、段 3/4 是 v2 渲染的。
#    尾巴 latent 与渲染路径无关所以成片仍能接上，但不算干净。想让整条链一致，
#    把这个值改成 "h3_render_v2" 即可强制段 1..N 全部重渲（约 8 分钟/段）。
#    平时保持 None：既有会话的 payload 保持字节一致，不会因升级而无故重渲。
RENDER_PIPELINE_ID = None

# seam_redraw 的默认值，必须与 engine.SEAM_MIN_MASK 一致。
# session.py 不 import engine（避免循环依赖），所以在这里再写一遍。
SEAM_REDRAW_DEFAULT = 0.10

# 接缝端释放量的默认值，必须与 engine.REPLAY_EXIT_MASK 一致（同上，理由相同）。
SEAM_RELEASE_DEFAULT = 0.80


def payload_ctx(settings):
    """把本模块的摘要后端交给载荷层，免得 ``contracts`` 反向 import 回来成环。"""
    return Digests(digest=digest, model_digest=model_digest,
                   main_model=settings.get("model"))


def segment_key(settings, segment, handoff, previous_key):
    """Fingerprint of everything that changes what this segment renders.

    ``previous_key`` is in the hash on purpose: a segment is a continuation of the
    one before it, so editing segment 2 must invalidate 3..N even though their own
    prompts are untouched.
    """
    payload = {
        "prev": previous_key,
        "prompt": segment["prompt"].strip(),
        "length": segment["length"],
        "handoff": handoff,
        "seed": segment["resolved_seed"],
        "width": settings["width"],
        "height": settings["height"],
        "ref_image_size": settings["ref_image_size"],
        "sigmas": digest(settings["sigmas"]),
        "sampler": sampler_digest(settings["sampler"]),
        "model": model_digest(settings["model"]),
        "images": [digest(t) for t in segment["images"]],
        "videos": [digest(t) for _, t in segment["videos"]],
        "video_audios": [digest(a) for _, a in segment["video_audios"]],
        "audios": [digest(a) for a in segment["audios"]],
    }
    # Only a segment that actually consumes an anchor cares how that anchor was
    # built, and the key is left byte-identical when it does not. That keeps the
    # first segment of every pre-existing session cached across this upgrade -- the
    # segment renders the same either way, and its own outgoing tail is now written
    # in both forms regardless. Segments 2..N do change, because their handoff
    # genuinely did.
    if previous_key and settings.get("handoff_mode"):
        payload["handoff_mode"] = settings["handoff_mode"]
    if previous_key and settings.get("drift_arrest"):
        payload["drift_arrest"] = round(float(settings["drift_arrest"]), 4)
    # 逐 step 重绘掩码（seam_remask）：与上面两项同一条规则 —— 只有**真的开了**
    # 且这一段确实消费锚点时才并入。默认关，所以升级后既有会话一段都不用重渲；
    # 打开后只有段 2..N 重渲，首段没有锚点、不受影响，缓存照旧命中。
    if previous_key and settings.get("seam_remask"):
        payload["seam_remask"] = True
    # 渲染方式参数：只在**显式设置**时才并入。既有会话的 settings 没有这两个键，
    # payload 就保持字节一致、不会因升级而无故重渲；一旦真设了，改动才会正确
    # 触发重渲 —— 否则改了渲染方式缓存却认为没变，会拿到旧路径渲染的结果。
    # 参考锚定强度（导演节点「参考锚定强度」）：**没填时不并入**。核心默认的 0.999
    # 是模型训练时的口径，我们不传就根本没有这个键，payload 与旧版逐字节一致；
    # 一旦填了，它改的是参考行进 Transformer 的数值 → 必须进键，否则改了还拿旧片。
    if settings.get("visual_cond_aug") is not None:
        payload["visual_cond_aug"] = round(float(settings["visual_cond_aug"]), 4)
    if settings.get("audio_cond_aug") is not None:
        payload["audio_cond_aug"] = round(float(settings["audio_cond_aug"]), 4)
    if "handoff_remask" in settings:
        payload["handoff_remask"] = bool(settings["handoff_remask"])
    # seam_redraw 默认 0.10（== engine.SEAM_MIN_MASK）。**等于默认值时不并入
    # payload**：H3ChainSettings 现在总是传出这个键，无条件并入会让所有既有
    # 会话的段 2..N 全部重渲。只有真的调过才进键、才触发重渲。
    seam = settings.get("seam_redraw")
    if seam is None:
        seam = settings.get("seam_min_mask")          # 旧名兼容
    if seam is not None and abs(float(seam) - SEAM_REDRAW_DEFAULT) > 1e-6:
        payload["seam_redraw"] = round(float(seam), 4)
    # 接缝端释放量：与 seam_redraw 同一条规矩 —— **等于默认值时不并入 payload**。
    # 控件是 2026-12-21 才加的，H3ChainSettings 现在总是传出这个键；无条件并入会让
    # 所有既有会话的段 2..N 全部重渲。真的调过才进键、才触发重渲。
    release = settings.get("seam_release")
    if release is not None and abs(float(release) - SEAM_RELEASE_DEFAULT) > 1e-6:
        payload["seam_release"] = round(float(release), 4)
    # TeaCache 阈值（H3 链路设置）：**等于 0（默认=关）时不并入** ——
    # H3ChainSettings 现在总是传出这个键，无条件并入会让所有既有会话的段
    # 全量重渲。开了之后改阈值会正确触发重渲：它改变成片本身（被跳过的
    # 步输出的是复用值，不是真实 forward 的结果）。
    tc = settings.get("teacache_thresh")
    if tc is not None and float(tc) > 0.0:
        payload["teacache_thresh"] = round(float(tc), 4)
    if RENDER_PIPELINE_ID:
        payload["pipe"] = RENDER_PIPELINE_ID
    # 二采精修（H3 二采精修）：同样只在**接了 refine 且给了噪声表**时才并入。
    # 没接时 payload 保持字节一致 —— 既有会话不会因为多出这个功能而全量重渲。
    # 接了之后改任何一个二采参数都会正确触发重渲（二采改的是成片本身）。
    #
    # 字段清单住在 ``contracts.payloads.Refine``：哪些进键、以什么形态进，写在字段
    # 自己的 metadata 上，这里不再逐项枚举（旧写法抄了两份，``clear_vram`` 就是靠
    # "没抄进来"才没进键 —— KEY-11）。摘要后端由 session 注入，避免 contracts 反向
    # import 本模块。逐字节等价由 tests/test_segment_key_golden.py 钉住。
    ctx = payload_ctx(settings)
    refine = from_wire(Refine, settings.get("refine"))
    is_selflift = (
        refine is not None
        and refine.refine_mode == "selflift"
        and refine.latent_upscale_model is not None
    )
    has_upscale = (
        refine is not None
        and refine.latent_upscale_model is not None
        and int(refine.upscale_width or 0) > 0
        and int(refine.upscale_height or 0) > 0
    )
    if refine is not None and (refine.sigmas is not None or has_upscale or is_selflift):
        ref_payload = cache_view(refine, ctx) if refine.sigmas is not None else {}
        if is_selflift:
            ref_payload["selflift"] = {
                "model": model_digest(refine.latent_upscale_model),
                "size": [int(refine.upscale_width or 0), int(refine.upscale_height or 0)],
                "scale": round(float(refine.selflift_lowres_scale or 0.625), 4),
                "step": int(refine.selflift_transition_step or 6),
                "tiling": str(refine.selflift_highres_tiling or "auto"),
            }
        elif has_upscale:
            ref_payload["upscale"] = {
                "model": model_digest(refine.latent_upscale_model),
                "size": [int(refine.upscale_width), int(refine.upscale_height)],
            }
        payload["refine"] = ref_payload
    # 脸部修复（H3 脸部修复）：与 refine 同一条规则 —— 只在接了且给了噪声表时
    # 才并入。它改的是本段解码后的像素（贴回的人脸特写），段间锚点仍来自未修的
    # latent，所以**不会**连带影响下一段；改修脸参数只需要本段重渲。
    # 注意 detector / confidence / crop_factor 这些也必须进键：换检测器框出来的
    # 脸不一样，成片就不一样，缓存不能认为没变。
    face = from_wire(FaceRefine, settings.get("face_refine"))
    if face is not None and face.sigmas is not None:
        payload["face"] = cache_view(face, ctx)
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def signature_to_record(signature):
    """A latent signature as plain JSON -- 24 means and 24 spreads."""
    if not signature:
        return None
    return {"mean": [round(float(v), 6) for v in signature["mean"]],
            "std": [round(float(v), 6) for v in signature["std"]]}


def signature_from_record(record, field="signature"):
    """The inverse, for a segment being reused from cache.

    Returns None for a session rendered before signatures existed, which simply
    means drift arrest has no reference to work from until something re-renders.

    ``field`` picks which stored signature: ``"signature"`` is the whole-segment
    look, ``"tail_signature"`` is the handoff window that ``arrest_drift`` closes
    against. Sessions rendered before the tail window was recorded simply return
    None and the caller falls back to the whole-segment one.
    """
    import torch

    payload = (record or {}).get(field)
    if not isinstance(payload, dict) or not payload:
        return None
    # ★ 2026-12-05（第 7 轮）：以前直接 ``payload["mean"] / payload["std"]``。manifest
    #   是用户可编辑文件，598 行只保证**顶层**是 dict；一条只有 mean 的记录（手改、
    #   半截写入、只有 spread 的旧版）会在续渲进行到这一段的**那一刻**抛 KeyError ——
    #   与根因无关的地方崩，且报文里没有段号。缺任一半就是"没有参考值"，正是上面
    #   docstring 已经允许的状态，出声即可。
    mean = payload.get("mean")
    std = payload.get("std")
    if not isinstance(mean, list) or not isinstance(std, list) or not mean or not std:
        warn("session: 段记录里的 %s 残缺（mean/std 要都是非空数组，实际是 "
             "%s/%s）—— 本段不做漂移止损，其余照常。", field,
             type(mean).__name__, type(std).__name__)
        return None
    return {"mean": torch.tensor(mean), "std": torch.tensor(std)}


def _rec_index(rec, fallback=None):
    """记录自己的段号；读不出来返回 ``fallback``（None = 未知）。

    ``.get("index", i)`` 只对**缺键**兜底：手改过的 ``"index": null`` 或 ``"x"``
    会把 ``int()`` 抛在 reconcile 的循环里，而那条循环是整个补齐路径的第一步。
    """
    raw = rec.get("index") if isinstance(rec, dict) else None
    if raw is None:
        return fallback
    try:
        return int(raw)
    except (TypeError, ValueError):
        return fallback


def _record_at(segments, index):
    """在 manifest 的段列表里找**第 index 段**的记录；没有就返回 None。

    ★ 2026-12-05（第 7 轮）：以前是 ``segments[index]`` —— 按列表位置取一条**自带段号**
      的列表。两处都能让位置和段号分叉：``reconcile`` 自己就用 ``int(rec.get("index", i))``
      认段（见那里），而 ``nodes`` 写盘是 ``records[:index] + [record]``（nodes.py:1312），
      一次"只渲第 3 段"的排队就能留下 [0, 2] 这种列表。错位以后，``cached`` 拿隔壁段
      的记录当本段命中；补齐记录又只看段长对账（``RECOVERED_LENGTH_SLACK``），均匀分镜
      每段长度都一样 —— 于是错误素材被原样拼进成片，静默。
    """
    tagged = False
    for rec in segments or []:
        if not isinstance(rec, dict):
            continue
        if rec.get("index") is None:
            continue
        tagged = True
        if _rec_index(rec) == index:
            return rec
    if tagged:
        # 这份账按段号记账，而里面**没有**这一段：不能退回位置去猜隔壁那条。
        return None
    if 0 <= int(index) < len(segments or []):
        rec = segments[index]
        return rec if isinstance(rec, dict) else None
    return None


class Session:
    """一个会话的磁盘目录。

    ``Session(会话名)`` 与升级前完全等价（单层）。传了 ``script`` 才走
    ``<剧本>/<版本>`` 两层，并且只在目标目录还没有产出时才生效 —— 见
    :func:`resolve_session_dir` 第 1 条规矩。
    """

    def __init__(self, name, script=None, fresh=False):
        self.dir, self.script, version = resolve_session_dir(
            name, script=script or "", fresh=fresh)
        # 目录名就是版本名，成片名跟着目录走（``<版本>.mp4``）。以前成片名取
        # ``sanitize(name)``，一旦目录被旧布局截胡，两者就会分叉 —— 面板和清理
        # 都是按"目录同名 mp4"认成片的，那里用 basename、这里用 name，
        # 成片就永远认不出来。现在两边由同一个表达式推出。
        self.name = version
        os.makedirs(self.dir, exist_ok=True)
        # 断点续渲的"链条完整性"开关。见 ``note_render`` / ``cached``：
        # 磁盘补齐的记录是靠"文件还在"判定命中的，一旦本次运行真的重渲了
        # 某一段，它后面所有补齐的段都不能再算命中 —— 否则会出现"第 3 段
        # 是新渲的、第 4 段却接着老的第 3 段尾巴"这种接不上的片子。
        self.resume_intact = True

    @classmethod
    def from_dir(cls, path):
        """直接认领一个**已经算好的**会话目录（chain 里带着它走）。

        两层布局以后，光凭"会话名"三个字推不出目录 —— 还差剧本名那一层。
        chain 里既然已经带了 ``dir``，就照它来，不再重新解析一遍：重算的每一次
        机会都是一次分叉（渲染写 ``<剧本>_v2``、读档去 ``<剧本>_v1``）。
        """
        self = cls.__new__(cls)
        self.dir = os.path.normpath(str(path))
        self.name = os.path.basename(self.dir)
        self.script = script_of(self.dir)
        self.resume_intact = True
        return self

    @classmethod
    def from_settings(cls, settings, fresh=False):
        """按 settings 里 carries 的 (会话名, 剧本名) 打开会话。

        ★ **所有构造点都必须走这里**：Director 主循环、修复分支、渲染节点、
          时间线行都得到同一个目录。以前五处各自 ``Session(settings["session_name"])``，
          剧本名一旦参与进来，漏传的那处就会算出另一个目录，
          修好的段和渲染的段分居两地。
        """
        return cls(str((settings or {}).get("session_name") or ""),
                   script=(settings or {}).get("script_name"), fresh=fresh)

    # --- paths -----------------------------------------------------------------
    def segment_path(self, index):
        return os.path.join(self.dir, "seg_%02d.mp4" % (index + 1))

    def tail_path(self, index):
        """The clip segment index+1 opens on. Kept even when a segment is repaired:
        it is the thing downstream already continues from."""
        return os.path.join(self.dir, "seg_%02d.tail.mp4" % (index + 1))

    def joined_path(self):
        return os.path.join(self.dir, "%s.mp4" % self.name)

    @property
    def manifest_path(self):
        return os.path.join(self.dir, MANIFEST_NAME)

    # --- manifest --------------------------------------------------------------
    def load(self):
        # ★ 2026-12-05（第 7 轮）：**读不出来**和**没有 manifest**是两件事，以前混在
        #   一个 ``except (OSError, ValueError): return None`` 里。真出过：上一轮被杀在
        #   ``os.replace`` 中间、杀毒/网盘扫到（PermissionError）、用户手改 version ——
        #   每一种都让调用方以为"这个会话一段没渲"，于是 18 段全部重烧。段文件的字节
        #   还在盘上，只是账本读不动；这必须是**一条出声的降级**，不是静默的全量重渲
        #   （本模块 docstring 第 23-26 行写的正是这条规矩）。
        try:
            with open(self.manifest_path, encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            return None
        except OSError as exc:
            warn("session: manifest.json 读不出来（%s: %s）—— 本轮按"
                 "\"没渲过\"处理，磁盘上已有的段会被重新烧一遍。%s",
                 type(exc).__name__, exc, self.manifest_path)
            return None
        except ValueError as exc:
            warn("session: manifest.json 不是合法 JSON（%s）—— 多半是写的时候被截断。"
                 "本轮按\"没渲过\"处理，已有段会重烧。%s", exc, self.manifest_path)
            return None
        # ★ 2026-12-03：manifest 是用户可编辑文件，也可能被磁盘故障截断成
        #   合法但非对象的 JSON（``[]`` / ``"x"`` / ``3``）。以前直接
        #   ``data.get``，在这些输入上抛 AttributeError —— 而调用方只把
        #   manifest 当"可缺省状态"，一个坏文件不该让整条续渲路径崩在
        #   与根因无关的地方。非对象一律按"没有 manifest"处理。
        if not isinstance(data, dict):
            warn("session: manifest.json 是 %s 而不是对象 —— 按\"没渲过\"处理。%s",
                 type(data).__name__, self.manifest_path)
            return None
        if data.get("version") != MANIFEST_VERSION:
            warn("session: manifest.json 的 version 是 %r，本包认的是 %s —— "
                 "不读这份账，已有段会重烧。%s",
                 data.get("version"), MANIFEST_VERSION, self.manifest_path)
            return None
        return data

    def save(self, records, extra=None):
        data = {"version": MANIFEST_VERSION, "session": self.name,
                "segments": records}
        if self.script:
            # 只记剧本名，**不记绝对路径**：整棵 output 树是可以被用户搬走/改
            # --output-directory 的，manifest 里一旦出现绝对路径就变成第二次
            # "目录分叉"的源头。
            data["script"] = self.script
        data.update(extra or {})
        tmp = self.manifest_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        # ★ Windows 上 ``os.replace`` 会因"另一个进程正打开目标文件"而抛
        #   PermissionError（杀毒/索引器/网盘同步扫到 manifest 时很常见）。
        #   这不是状态错误，重试几十毫秒几乎总能过去；一次失败就上抛会让
        #   整段渲染在最后一步白费。重试仍失败才把临时文件清掉再抛。
        for attempt in range(6):
            try:
                os.replace(tmp, self.manifest_path)
                break
            except PermissionError:
                if attempt >= 5:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                    raise
                time.sleep(0.05 * (attempt + 1))
        return data

    def disk_segments(self, limit=9999):
        """How many segments are already on disk, counting up from the first.

        Only a *contiguous* run counts: a session with 1, 2, 3 and 5 is four
        segments of progress, not five, because 4 is missing and 5 no longer
        continues from anything.
        """
        count = 0
        while count < limit and os.path.exists(self.segment_path(count)):
            count += 1
        return count

    def disk_segment_indices(self):
        """1-based indices that actually have a ``seg_NN.mp4`` on disk.

        Unlike :meth:`disk_segments` this does not stop at the first gap, so an
        orphaned segment (say 5 when 4 is missing) is still reported. That file
        is real output: the timeline shows its preview, so the "rendered" count
        must not silently exclude it and then disagree with the previews.
        Resuming still uses :meth:`disk_segments`, which is the contiguous run.
        """
        out = []
        try:
            for fn in os.listdir(self.dir):
                m = re.match(r"^seg_(\d+)\.mp4$", fn)
                if m:
                    out.append(int(m.group(1)))
        except OSError:
            return []
        return sorted(set(out))

    def probe_tail_frames(self, index):
        """Frame count of segment ``index``'s handoff clip, or None when unknown.

        Only used to fill in the ``handoff`` of a record being recovered from
        disk. Without it the join does not know how many replayed frames to drop
        and every cut stutters. Imported lazily: this module is otherwise
        importable without torch, which keeps it testable on its own.

        ★ 2026-12-05（第 7 轮）：探失败以前返回 **0**，而 0 在下游是一个测量值，不是
          "没测"。``join_plan.seam_skip``（core/join_plan.py:52）拿到 handoff=0 就一帧
          不裁 —— 每个接缝把上一段尾部的 ~39 帧重播一遍。改成 None + 一条 warn，
          由 ``reconcile`` 标成 ``tail_unknown``、``cached`` 判不命中：宁可重渲一段。
        """
        try:
            from . import video_io
            return int(video_io.frame_count(self.tail_path(index)))
        except Exception as exc:   # 探不到不能打断续渲，但也不能假装是 0
            warn("session: seg_%02d 的尾锚帧数探不出来（%s: %s）—— 交接窗按**未测**"
                 "处理，这一段不会作为磁盘补齐命中（会重渲，而不是让接缝重播段首）。",
                 index + 1, type(exc).__name__, exc)
            return None

    def probe_segment_frames(self, index):
        """Frame count of segment ``index``'s own render, or None when unknown.

        Needed by ``reconcile()``: a record rebuilt from disk used to carry a
        hard-coded ``length=0``, and ``director`` sums ``length`` to size the
        join (``total = sum(length) - sum(handoff[:-1])``). With every recovered
        record contributing 0, a session restored after its manifest was swept
        joined to <= 0 frames. Probe the real file instead -- it is the same
        lazy-import contract as ``probe_tail_frames``.

        ★ 同一轮：返回 0 只解决了"硬编码 0"，没解决"探测**抛异常**也算 0"。半损坏的
          mp4（尾部截断）在 ``av`` 那里是异常不是短读数，于是成片比剧本短一段、
          没有任何一处抱怨。现在这种失败是 None（未知），补齐记录带上 unknown 标记，
          ``cached`` 拒绝命中。
        """
        try:
            from . import video_io
            return int(video_io.frame_count(self.segment_path(index)))
        except Exception as exc:
            warn("session: seg_%02d 的帧数探不出来（%s: %s）—— 长度按**未测**处理，"
                 "这一段不作为磁盘补齐命中（会重渲，而不是让成片少一段）。",
                 index + 1, type(exc).__name__, exc)
            return None

    def reconcile(self, manifest, limit=9999):
        """补齐 manifest 里缺失的段记录：磁盘上有 seg_NN.mp4，manifest 却没记。

        怎么会发生：段是每段跑完就落盘的，manifest 也每段写一次，但一次
        「只渲 1 段」的排队（或画完之后被截断的 shots_json）会把
        ``records[:index] + [record]`` 写成只有一条，而 seg_02..seg_04 早就
        躺在磁盘上了。此时重跑，2..4 会被当成"没渲过"重新烧一遍显卡。

        补齐的记录打 ``recovered`` 标记。原始缓存键已经无从复原（它是
        prompt/参考图/上一段 key 的哈希），所以只要文件还在就认为这一段
        已完成，见 ``cached``。本次运行命中时会带着真实 key 重新写回
        manifest，下一次排队就回到普通的键比对。
        """
        on_disk = self.disk_segments(limit)
        # 既没有 manifest 又一段都没渲：没什么可补的，返回 None，别伪造一个空
        # manifest 出来 —— 调用方（比如修复节点）靠 None 判断"会话还没跑过"。
        if not manifest and not on_disk:
            return None
        if not manifest:
            manifest = {"version": MANIFEST_VERSION, "session": self.name,
                        "segments": [], "recovered": 0}
        segments = list(manifest.get("segments") or [])
        # 补齐的记录自己没带渲染身份（那段文件是哪一版代码烧的，manifest 里没记）。
        # 但同一份 manifest 里**其它**记录带着身份时，可以合理推断这批文件是同一版
        # 代码烧出来的 —— 段是同一轮排队里连着渲的。推断不出来就留 None，
        # ``cached`` 会按"旧记录无此字段 = 一次都不算命中"处理（2026-12-02 花屏那条
        # 纪律），宁可重渲一段也不把旧代码的产物当成本版可用。
        session_render = manifest.get("render")
        if not session_render:
            for _rec in segments:
                if isinstance(_rec, dict) and _rec.get("render"):
                    session_render = _rec["render"]
                    break
        known = set()
        for i, rec in enumerate(segments):
            if isinstance(rec, dict):
                # 段号读不出来（``"index": "x"``）时退回列表位置，和升级前一致；
                # 关键是不能让 ``int()`` 抛在补齐循环里。
                known.add(_rec_index(rec, fallback=i))
        # 录的是帧数（和真实记录一致）。拼接靠它跳过回放帧，写 0 会让
        # 每个接口都多出一段重复的开头；而 director 又拿 sum(length) 定拼接
        # 总长，写 0 会让总长算成 0。所以这里必须真的去探一下文件。
        # ★ 2026-12-05（第 7 轮）：兜底以前是 0.0，而 ``save()`` 只在真实写入时带 fps
        #   （nodes.py:1317）—— 走上面那条"伪造一个空 manifest"的路径时 `_fps` 就是 0，
        #   于是每条补齐记录的 ``seconds`` 全成 0.0，而同一条报告行另一边用常量 FPS 除
        #   handoff（nodes.py:716）：一行两个时钟。会话的帧率本来就是常量，缺字段时
        #   照它来。
        try:
            _fps = float(manifest.get("fps") or 0) or float(FPS)
        except (TypeError, ValueError):
            _fps = float(FPS)
        added = 0
        _burned_dropped = 0
        for i in range(on_disk):
            if i in known:
                continue
            # ★ 2026-10-02：采纳无记录的磁盘段前，先 OCR 扫一遍底部字幕带。
            #   烧字的段（典型：字幕质检重渲途中队列被取消，烧字段留在盘上、
            #   manifest 记录又丢失）一旦被采纳就会静默拼进成片 —— v25 实测。
            #   命中即删段文件（连同尾锚），让本段走正常重渲。宁可重烧，不可带伤交付。
            # ★ 2026-12-04：扫不了也要**明说**。OCR 库缺失时 scan() 返回空命中，
            #   与「扫过且干净」在返回值上完全一样 —— 被采纳的段于是带着未验状态
            #   进了成片（实测 seg_02 烧进中文字幕）。这里给采纳记录打
            #   subtitle_qc=skipped，装上 OCR 后 resume 会强制重渲（见 nodes.py）。
            _qc_verdict = None
            try:
                from . import subtitle_qc as _sqc
                _qc_hits = _sqc.scan(self.segment_path(i))
                # 判决只在**质检开着**时写：MARQUEE_SUBTITLE_QC=0 是用户显式关掉，
                # 标 clean 等于谎称验过。关着时留空字段（nodes.py 的补扫也被
                # _qc_ready 挡住，不会白扫）。
                if _sqc.max_attempts() > 0:
                    # ★ 第 7 轮：判决看 scan() 的**返回值三态**，不再只问 available()。
                    #   OCR 装着但这段解不开（半损坏的 mp4）以前会被标成 clean 采纳，
                    #   于是"没扫过"的坏段拼进成片；None 一律按未验处理（skipped），
                    #   装上能用的解码后续渲会强制重扫（见 nodes.py _force_rerender）。
                    _qc_verdict = "clean" if _qc_hits is not None else "skipped"
            except Exception:
                _qc_hits = []
                _qc_verdict = "skipped"
            if _qc_hits:
                _burned_dropped += 1
                try:
                    os.remove(self.segment_path(i))
                    _tp = self.tail_path(i)
                    if os.path.exists(_tp):
                        os.remove(_tp)
                except OSError:
                    pass
                warn("reconcile: seg_%02d 采纳前 OCR 命中烧字 %s"
                     " —— 已删除，本段将重渲", i + 1, _qc_hits)
                continue
            has_tail = os.path.exists(self.tail_path(i))
            _len = self.probe_segment_frames(i)
            _tail = self.probe_tail_frames(i) if has_tail else 0
            segments.append({
                "index": i,
                "key": None,
                "file": os.path.basename(self.segment_path(i)),
                # ★ 探不到（None）时 length/handoff 仍写 0 —— 下游把它们当数字加，
                #   一个 None 会让 join_plan 直接崩。真正的意思记在下面两个 unknown
                #   标记上，由 ``cached`` 拒绝命中：这一段会重渲，账本里随后就是真读数。
                #   所以"0"在这里最多存在一次排队，不会带进成片。
                "length": _len or 0,
                "handoff": _tail or 0,
                "length_unknown": _len is None,
                "tail_unknown": bool(has_tail and _tail is None),
                "seconds": round(_len / _fps, 3) if (_len and _fps) else 0.0,
                "seed": 0,
                "prompt": "", "signature": None,
                "has_tail": has_tail,
                "recovered": True,
                "render": session_render,
                **({"subtitle_qc": _qc_verdict} if _qc_verdict else {}),
            })
            added += 1
        if added:
            # 段号读不出来的记录排在最前，**不许在排序键里抛**：这条 sort 走的是
            # 用户可编辑的 manifest，``"index": null`` 就能把整次续渲崩掉（与上面
            # ``known`` 那处同一个来路）。
            segments.sort(key=lambda r: _rec_index(r, 0) if isinstance(r, dict) else 0)
            manifest = dict(manifest)
            manifest["segments"] = segments
            manifest["recovered"] = int(manifest.get("recovered") or 0) + added
        return manifest

    def note_render(self):
        """这一段是真的重渲了 —— 后面所有"磁盘补齐"的段都不再可信。"""
        self.resume_intact = False

    def _prev_take_newer(self, index, slack=2.0):
        """本段的前一段是否比本段**更晚落盘** —— 补齐记录的代际检查。

        ``recovered`` 只证明"盘上有这个文件"，证明不了它接的是哪一代前段。上一段
        的 mp4 比本段新，就说明本段是**更早那一趟**的产物：把它接在新拍的前段后面，
        接缝处拼的是两代素材（2026-12-06 现场：``seg_01.mp4`` 于 00:34 被重烧，盘上
        的 ``seg_02.mp4`` 还是前一天 23:06 那一代，而账本里只有第 1 段的记录）。
        ``resume_intact`` 拦不住这种跨趟的混代 —— 它只看"本次有没有重烧过"。

        mtime 能支持的只有顺序，所以这条**只用来否决**：探不到、相等、或前段更旧时
        一律维持原行为。slack 2 s 是留给文件系统时间粒度与"同一段内先后写两个文件"
        的余量，不改变结论方向。
        """
        if index <= 0:
            return False
        try:
            return (os.path.getmtime(self.segment_path(index - 1))
                    > os.path.getmtime(self.segment_path(index)) + slack)
        except OSError:
            return False

    def cached(self, manifest, index, key, needs_tail, render_id=None,
               expected_length=None):
        """True when segment ``index`` on disk is still exactly what we would render.

        ``render_id`` 是**渲染代码自身的身份**（解码路数 / tile 几何 / 编码 GOP…，
        见 ``nodes._render_identity``）。它不进 ``segment_key``，而是单独记在每条
        manifest 记录上，命中前对一次账。

        ★ 为什么必须有它（2026-12-02，花屏修不掉的正解）：缓存键指纹的是**输入**
          （提示词、种子、参考图、画布、模型、渲染旋钮），没有一项描述"这一版解码
          代码长什么样"。于是三路中值解码修好之后续渲，旧代码产出的坏 ``seg_NN.mp4``
          照样按键命中 —— 用户看到的正是"代码明明改了，重渲出来还是花的"。
          以前唯一的补救手段是把 ``RENDER_PIPELINE_ID`` 手动 bump 一次（它进键，
          代价是所有段一起重渲），但它从 v2 之后就没动过，也没有任何东西提醒改渲染
          逻辑时要动它。现在这层身份由记录自己携带，**旧记录没有这个字段 = 一次都
          不算命中**：旧片子会被新代码重渲一次，此后自动维持一致，不需要再手动 bump。

        ``expected_length`` 是本次规划给这一段的帧数。★ 2026-12-05 补：它只对
        ``recovered`` 记录起作用，而那正是原先唯一**完全不看计划**就能命中的路径。
        """
        if not isinstance(manifest, dict):
            return False
        segments = manifest.get("segments")
        # manifest 是外部可编辑文件：``segments`` 可能是字符串/字典（手改、
        # 旧版本、磁盘截断），非列表直接判"不命中"（重渲一次），不能让续渲崩在
        # 类型错误上。记录本身按**段号**找，不按列表位置（见 :func:`_record_at`）。
        if not isinstance(segments, list):
            return False
        record = _record_at(segments, index)
        if record is None:
            return False
        if not os.path.exists(self.segment_path(index)):
            return False
        if needs_tail and not os.path.exists(self.tail_path(index)):
            return False
        if record.get("recovered"):
            # 磁盘补齐的记录（见 ``reconcile``）：键无从复原，文件还在就算完成，
            # 前提是本次运行到这儿为止一段都没重渲过（否则链条已经断了）。
            #
            # ★ 2026-12-05：这两条**都不看计划有没有变过**。补齐记录 ``key=None``、
            #   ``prompt=""``、``seed=0``，所以改了分镜后续渲，盘上那段属于另一个
            #   剧本的旧片会被原样拼进这一版成片 —— 静默错片，比重渲一段坏得多。
            #   段长是缓存键的成分（见 ``segment_key``），对不上就说明分镜变过。
            if not self.resume_intact:
                return False
            if self._prev_take_newer(index):
                warn("resume: seg_%02d 是磁盘补齐的，但它前面那段（seg_%02d）比它更晚"
                     "重拍 —— 本段接的是**上一代**那条尾巴，直接拼会在接缝混代。不命中，"
                     "重渲这一段。", index + 1, index)
                return False
            # ★ 2026-12-05（第 7 轮）：**没测到**不能当"测到 0"放过（见 reconcile 的
            #   unknown 标记）。长度未知 → join 少算一整段（成片比剧本短）；交接窗未知
            #   而这次拼接又要用它 → 每个接缝重播 ~39 帧。两种都比重渲一段贵。
            if record.get("length_unknown"):
                warn("resume: seg_%02d 是磁盘补齐的，但帧数没探出来 —— 不命中，重渲这一段"
                     "（否则会按 0 帧算进拼接，成片短一截）。", index + 1)
                return False
            if needs_tail and record.get("tail_unknown"):
                warn("resume: seg_%02d 的尾锚帧数没探出来，而下一段要从它接 —— 不命中，"
                     "重渲这一段（否则会一帧不裁，接缝重播段首）。", index + 1)
                return False
            if expected_length is not None:
                try:
                    on_disk = int(record.get("length") or 0)
                    want = int(expected_length)
                except (TypeError, ValueError):
                    on_disk = want = 0
                if on_disk and want and abs(on_disk - want) > RECOVERED_LENGTH_SLACK:
                    return False
        elif record.get("key") != key:
            return False
        # ★ 渲染身份对补齐记录**同样生效**（原先被 ``recovered`` 分支整个绕过）。
        #   ``reconcile`` 会把同一份 manifest 里其它记录的身份推断给它；推断不出来
        #   就是 None，按上面 docstring 的纪律一次都不算命中。
        if render_id is not None and record.get("render") != render_id:
            return False
        return True
