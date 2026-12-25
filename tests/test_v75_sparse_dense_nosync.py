# -*- coding: utf-8 -*-
"""sparse_guard：与核心 SparseAttnPatch.dense_reason 真值等价 + 去掉逐块 GPU 同步。

离线可跑：不 import torch / comfy，用带 ``.device.type='cuda'`` 的假张量记录
``float()`` 被调次数，验证：
1. 四种纯 CPU 闸门与 sigma 窗口的全部组合下，返回值的「是否非 None」与核心逐字等价；
2. ``tokens < min_tokens`` 或 ``dense_blocks`` 命中时一次 sigma 都不读；
3. 同一张 sigmas 张量读多次只调 1 次 float，换一张 sigmas（下一步）必然重读新值；
4. install 幂等、只绑在传入 model 的 patch 实例上、旋钮 MARQUEE_SPARSE_DENSE_NOSYNC=0 时不改；
5. README 参数表有 MARQUEE_SPARSE_DENSE_NOSYNC 行。
"""
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from marquee_director import sparse_guard  # noqa: E402


def reference_dense_reason(self, transformer_options, tokens, block_index):
    """逐行对应核心 comfy_extras/nodes_sparse_attention.py 的 dense_reason。"""
    transformer_options = transformer_options or {}
    if transformer_options.get("seamless_tiling"):
        return "seamless tiling is on"
    sigmas = transformer_options.get("sigmas")
    if sigmas is not None:
        sigma = float(sigmas[0])
        if sigma > self.sigma_start or sigma < self.sigma_end:
            return "sigma %.3g outside the start/end window" % sigma
    if tokens < self.min_tokens:
        return "%s tokens < min_tokens %s" % (tokens, self.min_tokens)
    if self.dense_blocks:
        if block_index is not None and block_index in self.dense_blocks:
            return "block %s in dense_blocks" % block_index
    return None


class _FakeScalar:
    def __init__(self, val, owner):
        self._val = val
        self._owner = owner

    def __float__(self):
        self._owner.float_calls += 1
        return self._val


class _FakeCudaTensor:
    def __init__(self, val):
        self._val = val
        self.device = types.SimpleNamespace(type="cuda")
        self.float_calls = 0

    def __getitem__(self, idx):
        assert idx == 0
        return _FakeScalar(self._val, self)


class _Patch:
    def __init__(self, min_tokens=12288, sigma_start=0.98, sigma_end=0.05,
                 dense_blocks=(3, 7)):
        self.min_tokens = min_tokens
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.dense_blocks = list(dense_blocks)
        self.spark_attn = True
        self.vsa = False
        self.dense_reason = types.MethodType(reference_dense_reason, self)


class _FakeModel:
    def __init__(self, patch):
        self._patch = patch

    def get_callbacks(self, kind, key):
        if kind == "on_cleanup" and key == "block_sparse_attention":
            holder = self._patch
            def cb(_m, _h=holder):
                return _h
            # put patch into a real closure cell
            def cb2(_m):
                return holder
            return [cb2]
        return []


class SparseDenseNoSyncTest(unittest.TestCase):
    def test_truthiness_equivalent_across_matrix(self):
        for min_tokens in (0, 12288, 1048576):
            for dense_blocks in ([], [3, 7]):
                for sigma_start, sigma_end in ((0.98, 0.05), (0.5, 0.2)):
                    for tokens in (100, 12288, 40569, 1048576, 2000000):
                        for block_index in (None, 0, 3, 7):
                            for tiling in (False, True):
                                patch = _Patch(min_tokens, sigma_start, sigma_end, dense_blocks)
                                for sig in (None, 0.0, 0.1, 0.3, 0.6, 0.979, 0.98, 1.0):
                                    to = {"seamless_tiling": tiling}
                                    if sig is not None:
                                        to["sigmas"] = _FakeCudaTensor(sig)
                                    ref = reference_dense_reason(patch, to, tokens, block_index) is not None
                                    got = sparse_guard.fast_dense_reason(patch, to, tokens, block_index) is not None
                                    self.assertEqual(ref, got,
                                                     "mismatch %s %s %s %s %s" % (min_tokens, dense_blocks, tokens, block_index, sig))

    def test_no_sigma_read_when_cpu_gate_blocks(self):
        patch = _Patch(min_tokens=1048576)
        t = _FakeCudaTensor(1.0)
        for _ in range(100):
            self.assertIsNotNone(sparse_guard.fast_dense_reason(patch, {"sigmas": t}, 45000, 0))
        self.assertEqual(t.float_calls, 0)
        patch2 = _Patch(min_tokens=0, dense_blocks=[2])
        t2 = _FakeCudaTensor(1.0)
        for _ in range(100):
            self.assertIsNotNone(sparse_guard.fast_dense_reason(patch2, {"sigmas": t2}, 45000, 2))
        self.assertEqual(t2.float_calls, 0)

    def test_sigma_cached_per_tensor_identity_not_value(self):
        patch = _Patch(min_tokens=12288)
        t1 = _FakeCudaTensor(0.6)
        for _ in range(250):
            self.assertIsNone(sparse_guard.fast_dense_reason(patch, {"sigmas": t1}, 45000, 0))
        self.assertEqual(t1.float_calls, 1, "同一 sigmas 张量读了不止一次")
        # next denoise step: new tensor object with a different sigma
        t2 = _FakeCudaTensor(1.0)
        self.assertIsNotNone(sparse_guard.fast_dense_reason(patch, {"sigmas": t2}, 45000, 0))
        self.assertEqual(t2.float_calls, 1)
        # same value but fresh object must still be re-read (no value-keyed stale hit)
        t3 = _FakeCudaTensor(1.0)
        self.assertIsNotNone(sparse_guard.fast_dense_reason(patch, {"sigmas": t3}, 45000, 0))
        self.assertEqual(t3.float_calls, 1)

    def test_install_instance_scoped_idempotent_and_knob(self):
        p1, p2 = _Patch(), _Patch()
        m1, m2 = _FakeModel(p1), _FakeModel(p2)
        orig1 = p1.dense_reason
        old = os.environ.get("MARQUEE_SPARSE_DENSE_NOSYNC")
        try:
            os.environ["MARQUEE_SPARSE_DENSE_NOSYNC"] = "0"
            self.assertFalse(sparse_guard.install(m1))
            self.assertEqual(p1.dense_reason.__func__, reference_dense_reason)

            os.environ["MARQUEE_SPARSE_DENSE_NOSYNC"] = "1"
            self.assertTrue(sparse_guard.install(m1))
            self.assertTrue(sparse_guard.install(m1))
            self.assertEqual(p1.dense_reason.__func__, sparse_guard.fast_dense_reason)
            self.assertEqual(p2.dense_reason.__func__, reference_dense_reason)
            self.assertTrue(hasattr(p1, sparse_guard._ORIG_ATTR))
        finally:
            if old is None:
                os.environ.pop("MARQUEE_SPARSE_DENSE_NOSYNC", None)
            else:
                os.environ["MARQUEE_SPARSE_DENSE_NOSYNC"] = old
        del orig1

    def test_readme_knob_row(self):
        readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
        self.assertIn("| `MARQUEE_SPARSE_DENSE_NOSYNC` |", readme)


if __name__ == "__main__":
    unittest.main(verbosity=2)
