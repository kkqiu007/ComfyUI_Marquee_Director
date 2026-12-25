"""BlockSparseAttention ``dense_reason`` 的无冗余 GPU 同步实现。

核心 ``comfy_extras/nodes_sparse_attention.py`` 的 ``dense_reason`` 先算
``float(sigmas[0])``（CUDA 张量上等同 ``.item()``，会同步当前整条计算流），
再查 ``tokens < min_tokens`` 和 ``dense_blocks``。这个方法同时被
``h3_eligible``（每个 DiT 块 1 次）和 ``optimized_attention_override``
（KJNodes ``head_chunks=N`` 时每块 N 次）调用，于是一个本来就必走稠密的步，
每个块也要白白做 ``1 + head_chunks`` 次全流同步。

控制流等价依据：两个调用方都只判 ``reason is not None``，字符串只进 ``log_once``。
纯 CPU 判据（``seamless_tiling``、``tokens < min_tokens``、``dense_blocks``）与
sigma 窗口判据同属一个 OR，先查纯 CPU 判据不会改变「是否回退稠密」的结果；
只有纯 CPU 判据都放行时才需要读 sigma，而同一次去噪步内所有块共享同一个
``transformer_options["sigmas"]`` 张量对象，按弱引用缓存后每步最多读 1 次。
"""
from __future__ import annotations

import types
import weakref

from .core.env import env_int

_CACHE_ATTR = "_md_sigma_cache"
_ORIG_ATTR = "_md_orig_dense_reason"
_FLAG_ATTR = "_md_dense_reason_installed"


def _read_sigma(patch, sigmas):
    """Read ``float(sigmas[0])`` with at most one sync per ``sigmas`` tensor."""
    dev_type = getattr(getattr(sigmas, "device", None), "type", None)
    if dev_type is None or dev_type == "cpu":
        return float(sigmas[0])
    cached = getattr(patch, _CACHE_ATTR, None)
    if cached is not None:
        ref, val = cached
        try:
            if ref() is sigmas:
                return val
        except TypeError:
            pass
    val = float(sigmas[0])
    try:
        ref = weakref.ref(sigmas)
        setattr(patch, _CACHE_ATTR, (ref, val))
    except TypeError:
        pass
    return val


def fast_dense_reason(self, transformer_options, tokens, block_index):
    """Drop-in replacement for ``SparseAttnPatch.dense_reason`` (same truthiness)."""
    transformer_options = transformer_options or {}
    if transformer_options.get("seamless_tiling"):
        return "seamless tiling is on"
    min_tokens = getattr(self, "min_tokens", 0) or 0
    if min_tokens and tokens < min_tokens:
        return "%s tokens < min_tokens %s" % (tokens, min_tokens)
    dense_blocks = getattr(self, "dense_blocks", None)
    if dense_blocks:
        if block_index is None:
            log_once = getattr(self, "log_once", None)
            if callable(log_once):
                log_once("no_block_index",
                         "this model does not report block indices; dense_blocks ignored")
        elif block_index in dense_blocks:
            return "block %s in dense_blocks" % (block_index,)
    sigmas = transformer_options.get("sigmas")
    if sigmas is not None:
        sigma = _read_sigma(self, sigmas)
        if sigma > self.sigma_start or sigma < self.sigma_end:
            return "sigma %.3g outside the start/end window" % sigma
    return None


def find_sparse_patch(model):
    """Locate the SparseAttnPatch instance captured in BlockSparseAttention callbacks."""
    try:
        callbacks = model.get_callbacks("on_cleanup", "block_sparse_attention")
    except Exception:
        return None
    for fn in callbacks or []:
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                obj = cell.cell_contents
            except Exception:
                continue
            if (hasattr(obj, "spark_attn") and hasattr(obj, "vsa")
                    and hasattr(obj, "min_tokens")
                    and callable(getattr(obj, "dense_reason", None))):
                return obj
    return None


def install(model, logger=None):
    """Bind ``fast_dense_reason`` on this model's SparseAttnPatch instance (idempotent).

    Knob ``MARQUEE_SPARSE_DENSE_NOSYNC`` (default 1). Returns True when the instance
    is guarded after the call (already guarded or newly installed).
    """
    if not env_int("MARQUEE_SPARSE_DENSE_NOSYNC", 1, 0, 1):
        return False
    patch = find_sparse_patch(model)
    if patch is None:
        return False
    if getattr(patch, _FLAG_ATTR, False) and getattr(patch, "dense_reason", None) is not None:
        bound = getattr(patch, "dense_reason")
        if getattr(bound, "__func__", None) is fast_dense_reason:
            return True
    orig = getattr(patch, "dense_reason", None)
    try:
        setattr(patch, _ORIG_ATTR, orig)
        setattr(patch, "dense_reason", types.MethodType(fast_dense_reason, patch))
        setattr(patch, _FLAG_ATTR, True)
    except Exception as exc:
        if logger is not None:
            try:
                logger("稀疏注意力 dense 判据挂载失败（保持核心原样）：%s: %s",
                       type(exc).__name__, exc)
            except Exception:
                pass
        return False
    return True
