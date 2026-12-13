# -*- coding: utf-8 -*-
"""只读微基准：H3 真实注意力形状上，块稀疏（sol-attn）到底比 int8 dense 快多少、
错多少，以及这些数在**合成数据**上有多少是数据自己的锅。

形状与口径都来自磁盘/源码证据，不是估的：

* 序列长度 37,740 = 544x960 / 294 帧的视频 token（74x30x17），段尾 latent
  ``h3_continuous/*/*/tail_latent.pt`` 实测 (1,24,12,60,34)；前缀按 3,000 估。
* ``num_attention_heads=56, attention_head_dim=128``（comfy/ldm/minimax/model.py:509），
  工作流那份权重头里 ``blocks.0..49`` = **50 个 DiT block**。
* 稀疏走 ``ck.sol_attn``，参数与 comfy_extras/nodes_sparse_attention.py:206 一致；
  head 分组与 KJNodes minimax_nodes.py:132 一致（``head_chunks`` 是**组数**）。
* int8 dense 就是工作流里 ModelAttentionBackend='comfy kitchen attention' 的那条路。

两种模式::

    # ① 速度/显存：不同序列长度 x head 组数，dense bf16 / dense int8 / sol-attn
    D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_sparse_attention.py

    # ② 误差的可解释性：把注意力的"局部性"当自变量扫，看 sol 的误差怎么随它变
    D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_sparse_attention.py --locality [N]

★ 三条别越界的读法：
  1. 这里只量**单层单次注意力**。整步收益 = 注意力占比 x 本表收益，占比本轮没测
     （要 profiler），所以别把倍数直接当端到端加速比。
  2. ①里的 L2=0.57~0.74 是 iid 高斯 q/k 的必然结果（那种注意力近乎均匀，扔掉 84%
     的 key 块当然打烂输出），**不能**拿去说"sol-attn 会毁画质"。②就是为此而写。
  3. 真实的 H3 稀疏路是 ``ck.sol_attn_chunked`` 生产器路（qkv 分块直进 int8 载体，
     不物化全量 Q/K/V），本脚本量的是 ``ck.sol_attn``，所以**显存那一列对生产器路
     是偏保守的估计**，速度那一列同形状可比但也不等价。
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, "D:/ComfyUI_windows_portable/ComfyUI")

import torch                                      # noqa: E402
import comfy_kitchen as ck                        # noqa: E402
import comfy.ldm.modules.attention as A           # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HEADS, DIM, BLOCK = 56, 128, 64
PREFIX = 3000                                    # text + 参考 + audio 前缀（估算）
SINK = [0, (PREFIX + BLOCK - 1) // BLOCK]        # 前缀块永远精确参与
GROUPS = [1, 4, 8, 14]                           # MiniMaxLowVRAMAttention 的组数
DEV = torch.device("cuda")
TAUS = (1.0, 1.3, 2.0, 3.0)


def group_sizes(heads, n):
    return [heads // n + (1 if i < heads % n else 0) for i in range(n)]


def run_groups(fn, q, k, v, groups):
    """按组切 head（KJNodes 口径），拼回 BNHD。"""
    outs, hs = [], 0
    for size in group_sizes(HEADS, groups):
        he = hs + size
        outs.append(fn(q[:, :, hs:he], k[:, :, hs:he], v[:, :, hs:he], size))
        hs = he
    return torch.cat(outs, dim=2)


def dense_pytorch(q, k, v, n):
    o = A.attention_pytorch(*(t.transpose(1, 2) for t in (q, k, v)), n,
                            skip_reshape=True, skip_output_reshape=True)
    return o.transpose(1, 2)


def dense_int8(q, k, v, n):
    o = A.attention_comfy_kitchen_int8(*(t.transpose(1, 2) for t in (q, k, v)), n,
                                       skip_reshape=True, skip_output_reshape=True)
    return o.transpose(1, 2)


def sol(q, k, v, tau, aug=256):
    """实测：ck.sol_attn 是 BNHD 进 BNHD 出（节点里 194/211 行的转置就是为此）。"""
    out = ck.sol_attn(q, k, v, tau=tau, sink_blocks=list(SINK), sink_q=list(SINK),
                      topk_ratio=0.0, token_aug=aug)
    assert tuple(out.shape) == tuple(q.shape), ("sol_attn 出口轴序变了", tuple(out.shape))
    return out.to(q.dtype)


def exact_fp32(q, k, v):
    """分块 fp32 精确注意力（不物化 N^2），只在小 N 当绝对参考。"""
    b, n, h, d = q.shape
    out = torch.empty((b, n, h, d), dtype=torch.float32, device=q.device)
    for i in range(0, n, 256):
        s = (q[:, i:i + 256].permute(0, 2, 1, 3) @
             k.permute(0, 2, 3, 1)) * (d ** -0.5)
        p = s.softmax(dim=-1)
        out[:, i:i + 256] = (p @ v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
        del s, p
    return out


def err(out, ref):
    d = out.float() - ref
    assert d.shape == ref.shape, (tuple(d.shape), tuple(ref.shape))
    return (float((d.pow(2).sum() / ref.pow(2).sum()).sqrt()),
            float(d.abs().max()),
            float(torch.nn.functional.cosine_similarity(
                out.float().flatten().unsqueeze(0), ref.flatten().unsqueeze(0), dim=1)))


def timed(fn, *a):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*a)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0, out


def probe_speed(seqs):
    gen = torch.Generator(device="cpu").manual_seed(317020)
    print("GPU %s  sol_attn=%s  int8=%s  sink_blocks=%s"
          % (torch.cuda.get_device_name(0), ck.sol_attn_is_available(DEV),
             A.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE, SINK))
    for N in seqs:
        print("\n== N=%d ==" % N)
        qkv = [(torch.randn((1, N, HEADS, DIM), generator=gen) * 1.0)
               .to(DEV, torch.bfloat16) for _ in range(3)]
        q, k, v = qkv
        ref = run_groups(dense_pytorch, q, k, v, 14).float()
        for g in GROUPS:
            for tag, fn in (("dense bf16", dense_pytorch), ("dense int8", dense_int8)):
                torch.cuda.empty_cache()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                try:
                    for _ in range(2):
                        out = run_groups(fn, q, k, v, g)
                    ms, out = timed(run_groups, fn, q, k, v, g)
                    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                    rel, mx, cos = err(out, ref)
                    print("   %-13s 组%-3d %8.1f ms  瞬时 %6.0f MB  L2 %.4f  cos %.5f"
                          % (tag, g, ms, peak, rel, cos))
                    del out
                except torch.cuda.OutOfMemoryError:
                    print("   %-13s 组%-3d OOM" % (tag, g))
        for g in (4,):
            for tau in (1.0, 1.3, 1.5, 2.0, 3.0, 4.0):
                for aug in ((256,) if N > 20000 else (0, 256)):
                    torch.cuda.empty_cache()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    try:
                        ms, out = timed(run_groups,
                                        lambda a, b, c, n, tau=tau, aug=aug: sol(a, b, c, tau, aug),
                                        q, k, v, g)
                        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
                        rel, mx, cos = err(out, ref)
                        print("   %-13s 组%-3d %8.1f ms  瞬时 %6.0f MB  L2 %.4f  cos %.5f"
                              % ("sol tau%.1f a%d" % (tau, aug), g, ms, peak, rel, cos))
                        del out
                    except Exception as exc:
                        print("   sol tau=%.1f 组%d 失败 %s: %s" % (tau, g, type(exc).__name__, exc))
        del q, k, v, ref, qkv
        torch.cuda.empty_cache()
    print("\n★ 这里的 L2 对 sol 行**不可用于画质判断**：iid 高斯没有局部性，稀疏必错。")
    print("  要问误差随注意力集中度怎么变，跑 --locality。")


# ---------- ② 局部性扫：sol 的误差是数据的锅还是 kernel 的锅 ----------

def rms_norm(t):
    return t / t.pow(2).mean(dim=-1, keepdim=True).sqrt()


def smooth_traj(n, rank=48, gen=None):
    """每 head 一条随 token 索引低频平滑的 D 维轨迹 → 注意力有局部性。"""
    i = torch.arange(n, dtype=torch.float32)
    f = torch.rand(rank, generator=gen) * 0.02 + 0.0006
    p = torch.rand(rank, generator=gen) * 6.2831853
    coef = torch.cos(i[:, None] * f[None, :] + p[None, :])
    out = coef @ torch.randn(rank, HEADS * DIM, generator=gen)
    return out.view(n, HEADS, DIM).transpose(0, 1).unsqueeze(0)          # (1,H,n,D)


def make_bhnd(T, N, gen):
    """q/k 先按 head RMSNorm（H3 真有 q_norm/k_norm），再乘温度 T 控集中度。

    第一版直接拿幅度缩放，T>=1 时分数冲到 1e6，连 int8 dense 参考都失稳（L2>1）——
    那是我自己造出来的数值事故。RMSNorm 之后分数有界，T 才只表示"局部性强弱"。
    """
    base = smooth_traj(N, gen=gen)
    krot = torch.eye(DIM) + 0.3 * torch.randn(DIM, DIM, generator=gen)
    q = rms_norm(base) * T + torch.randn(1, HEADS, N, DIM, generator=gen)
    k = rms_norm(base @ krot) * T + torch.randn(1, HEADS, N, DIM, generator=gen)
    v = torch.randn(1, HEADS, N, DIM, generator=gen)
    return tuple(t.to(DEV, torch.bfloat16) for t in (q, k, v))


def concentration(q, k, N, rows=64):
    """±256 窗口内的注意力质量占比。0 = 完全均匀，1 = 全贴在对角线上。"""
    idx = torch.linspace(1000, N - 1001, rows).long()
    qq = q[0][:, idx, :].float()
    kk = k[0].float().permute(0, 2, 1)
    p = torch.softmax(qq @ kk * DIM ** -0.5, dim=-1)
    j = torch.arange(N)[None, None, :]
    win = (j - idx[None, :, None]).abs() <= 256
    return float((p * win.to(p.device)).sum(-1).mean())


def bhnd_to_sol(q, k, v, tau, aug=256):
    """BHND 进（模型口径），转 BNHD 给内核，再转回 BHND。"""
    b, h, n, d = q.shape
    o = ck.sol_attn(*(t.transpose(1, 2) for t in (q, k, v)), tau=tau,
                    sink_blocks=list(SINK), sink_q=list(SINK),
                    topk_ratio=0.0, token_aug=aug)
    assert tuple(o.shape) == (b, n, h, d), tuple(o.shape)
    return o.transpose(1, 2).to(q.dtype)


def probe_locality(N):
    gen = torch.Generator(device="cpu").manual_seed(911)
    print("N=%d  heads=%d  dim=%d  T=0 即纯高斯（均匀注意力）" % (N, HEADS, DIM))
    print("int8 L2>0.05 的行是数值失稳，整行作废，别读。")
    for T in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        q, k, v = make_bhnd(T, N, gen)
        ref = A.attention_pytorch(q, k, v, HEADS, skip_reshape=True,
                                  skip_output_reshape=True).float()
        conc = concentration(q, k, N)
        mi, oi = timed(lambda: A.attention_comfy_kitchen_int8(
            q, k, v, HEADS, skip_reshape=True, skip_output_reshape=True))
        rei, _, cosi = err(oi, ref)
        gate = "   ← int8 已失稳，本行作废" if rei > 0.05 else ""
        print("\nT=%-5.1f 窗口内质量 %5.1f%%  int8 dense %5.1fms L2%.4f cos%.5f%s"
              % (T, 100.0 * conc, mi, rei, cosi, gate))
        for tau in TAUS:
            ms, os_ = timed(bhnd_to_sol, q, k, v, tau)
            rel, _, cos = err(os_, ref)
            print("        tau=%.1f  %5.1fms  L2 %.4f  cos %.5f" % (tau, ms, rel, cos))
        del q, k, v, ref, oi, os_
        torch.cuda.empty_cache()
    print("""
结论怎么读：
- 误差应随"窗口内质量"单调下降。本机实测（N=12288）：4.2%%→L2 0.60，16%%→0.32，
  55%%→0.09。也就是**注意力越局部，稀疏越安全**。
- 所以 H3 该不该开稀疏，取决于 H3 真实注意力的集中度，这个值本脚本给不出来，
  只能同 seed A/B：跑「接 BlockSparseAttention」与「不接」两版工作流，再按
  probe_encode_rounding.py 的 gray16le 口径算两者成片 PSNR。
""")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    if args and args[0] == "--locality":
        probe_locality(int(args[1]) if len(args) > 1 else 12288)
    else:
        probe_speed([int(x) for x in (args[0].split(",") if args
                                      else "12288,24576,37740")])
