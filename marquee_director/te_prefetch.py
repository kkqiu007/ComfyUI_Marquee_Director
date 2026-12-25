"""Put the text encoder's weight prefetch back, without editing ComfyUI.

The problem
-----------
``comfy/text_encoders/llama.py`` builds its layer prefetch queue like this::

    prefetch_queue = comfy.model_prefetch.make_prefetch_queue(
        list(self.layers), x.device,
        {"prefetch_dynamic_vbars": self.prefetch_dynamic_vbars
                                   and past_key_values is not None})

``Qwen3VL_32BConfig.prefetch_dynamic_vbars`` is ``True`` -- the config *asks* for
prefetch -- but when a prompt is being encoded there is no KV cache yet, so
``past_key_values is None`` and the whole 25.88 GB text encoder is streamed layer
by layer with zero overlap. Measured on this machine, that is the single largest
wasted block in an H3 render: ~9-10 minutes per segment, about 35 minutes of a
1h41 render, with the GPU at 27% of its power limit, the disk at 2-6% of its
bandwidth, and the CPU near idle. py-spy landed in ``model_prefetch.py:184`` --
inside ``if queue is None:`` -- on 3 of 3 samples. ``gemma4.py`` carries the same
gate.

Why this is a shim and not a patch
----------------------------------
Editing ``comfy/**`` does not survive. Tried on 2026-09-22, and on 2026-09-23 the
07:49 restart auto-updated the install (``comfyVersion`` v0.37.0 -> v0.37.1),
restored ``llama.py`` to upstream, and deleted the ``.bak`` next to it. Anything
that has to keep working has to live in this pack.

How it works
------------
Wrap ``comfy.model_prefetch.make_prefetch_queue``. When it arrives with the flag
off, look one frame up the stack, at the caller:

* read the caller's own ``self.prefetch_dynamic_vbars``. If the model's config
  does **not** want prefetch, leave the call alone -- this shim only restores a
  flag the KV-cache gate cleared, it does not override a config decision.
* only act for the two text-encoder files that carry the gate.

So the override is narrow by construction, and it is self-cancelling: if upstream
ever drops the gate, the flag arrives ``True``, the shim does nothing, and
behaviour is upstream's.

Switch it off with ``MARQUEE_TE_PREFETCH=0``.
"""

import inspect
import os
import sys

from .core.log import (
    log,
    warn,
)

#: ``MARQUEE_TE_PREFETCH=0`` disables the shim entirely.
ENABLED = os.environ.get("MARQUEE_TE_PREFETCH", "1").strip().lower() not in (
    "0", "false", "no", "off")

#: Only these files gate prefetch on the KV cache. Matched on the tail of the
#: path, so it works whatever ComfyUI's install root happens to be.
_GATED_SOURCES = ("text_encoders/llama.py", "text_encoders/gemma4.py")

_installed = False
_reported = False


def _is_gated_source(path):
    return any(str(path).replace("\\", "/").endswith(tail)
               for tail in _GATED_SOURCES)


def should_restore(incoming_flag, wants_prefetch, source_file):
    """Whether to turn the flag back on. Pure, so it can be tested directly.

    All three conditions have to hold, and each one rules out a different
    mistake:

    * ``incoming_flag`` already on -> nothing to do. This is what makes the shim
      self-cancelling once upstream drops the gate.
    * ``wants_prefetch`` false -> the model's config does not want prefetch, and
      that is a decision, not an accident. Overriding it would be this pack
      changing someone else's model behaviour.
    * the caller is not one of the two gated files -> not our business.
    """
    if incoming_flag:
        return False
    if not wants_prefetch:
        return False
    return _is_gated_source(source_file)


def _restore(transformer_options):
    """Return options with the flag restored, or the input unchanged."""
    try:
        caller = sys._getframe(2)           # _restore -> wrapper -> forward
    except ValueError:                      # pragma: no cover - depth changed
        return transformer_options
    model = caller.f_locals.get("self")
    wants = bool(getattr(model, "prefetch_dynamic_vbars", False))
    if not should_restore(transformer_options.get("prefetch_dynamic_vbars",
                                                  False),
                          wants, caller.f_code.co_filename):
        return transformer_options
    out = dict(transformer_options)
    out["prefetch_dynamic_vbars"] = True
    _report_once(wants)
    return out


def _report_once(wants):
    global _reported
    if _reported:
        return
    _reported = True
    log("text-encoder prefetch: restored the flag the "
             "KV-cache gate cleared (config asked for prefetch: %s). This is "
             "the shim that replaces the comfy/text_encoders/llama.py patch, "
             "which a ComfyUI update reverts. Set MARQUEE_TE_PREFETCH=0 to "
             "disable.", wants)
    # ★ 2026-12-21：flag 打开 ≠ 上游会建队列。上游 make_prefetch_queue 的第一道
    #   门是 ``NUM_STREAMS == 0`` —— 启动参数带 --disable-async-offload 时它恒为 0，
    #   于是整条预取搬运路径都不会建立，shim 恢复的这个 flag 实际上没有效果。
    #   不把这件事说出来，用户会看到"shim 装了"却等不到提速，日志里查不到原因。
    try:
        import comfy.model_management as mm
        streams = int(getattr(mm, "NUM_STREAMS", 0) or 0)
    except Exception:
        return
    if streams == 0:
        warn("text-encoder prefetch: 但上游现在**不会建预取队列**"
             "（NUM_STREAMS=0，通常是启动参数里的 --disable-async-offload），"
             "所以这次恢复的 flag 实际不生效 —— TE 编码仍然是逐层串行搬运，"
             "没有搬运/计算重叠。去掉那个启动参数即可恢复"
             "（速度上的事）。"
             "★ 它跟 2026-12-21 那种 CUDA 非法访存**无关**：本机带着这个参数崩过、"
             "去掉也崩过，同一类崩法 —— 它只影响速度，不影响会不会崩。")


def install():
    """Wrap ``make_prefetch_queue`` once. Returns True if the shim is in place."""
    global _installed
    if _installed:
        return True
    if not ENABLED:
        log("text-encoder prefetch shim disabled by "
                 "MARQUEE_TE_PREFETCH")
        return False
    try:
        import comfy.model_prefetch as mp
    except Exception as exc:
        warn("text-encoder prefetch shim skipped, could not "
                    "import comfy.model_prefetch (%s: %s)",
                    type(exc).__name__, exc)
        return False

    original = getattr(mp, "make_prefetch_queue", None)
    if original is None:
        warn("text-encoder prefetch shim skipped: "
                    "comfy.model_prefetch.make_prefetch_queue is gone "
                    "(upstream changed); nothing was patched")
        return False
    if getattr(original, "_marquee_te_prefetch", False):
        _installed = True
        return True

    try:
        orig_sig = inspect.signature(original)
    except (TypeError, ValueError):
        orig_sig = None

    # ★ *args/**kwargs 而不是写死三个位置参数（2026-12-03）：上游只要多一个
    #   参数、或调用方按关键字传 device=，写死签名会在**进入 try 之前**就
    #   TypeError —— 那是整个文本编码路径，不是"少省几分钟"。宽签名把任何
    #   形态原样转给上游；真正要改的 transformer_options 从绑定后的实参里取。
    def make_prefetch_queue(*args, **kwargs):
        bound = None
        opt_key = None
        options = None
        if orig_sig is not None:
            try:
                bound = orig_sig.bind(*args, **kwargs)
                if "transformer_options" in bound.arguments:
                    opt_key = "transformer_options"
                    options = bound.arguments["transformer_options"]
                elif "options" in bound.arguments:
                    opt_key = "options"
                    options = bound.arguments["options"]
            except Exception:
                bound = None
        if bound is None or not isinstance(options, dict):
            # 认不出参数形态就原样放行 —— shim 绝不能连累渲染。
            return original(*args, **kwargs)
        call_args, call_kwargs = args, kwargs
        try:
            if not options.get("prefetch_dynamic_vbars", False):
                options = _restore(options)
            bound.arguments[opt_key] = options
            call_args, call_kwargs = bound.args, bound.kwargs
        except Exception as exc:
            # A shim that can take down a render is worse than the wasted
            # minutes it saves, so any surprise falls back to upstream exactly.
            warn("text-encoder prefetch shim skipped this "
                        "call (%s: %s)", type(exc).__name__, exc)
        return original(*call_args, **call_kwargs)

    make_prefetch_queue._marquee_te_prefetch = True
    mp.make_prefetch_queue = make_prefetch_queue
    _installed = True
    log("text-encoder prefetch shim installed "
             "(wraps comfy.model_prefetch.make_prefetch_queue; no ComfyUI file "
             "was modified)")
    return True
