# 第 30 轮 · 稀疏加速与 4070 8GB 效率（内核实测 / 合成数据的坑 / 权重档证据）

对象：`workflows/h3_director_quality_20step.json`（+ 桌面同名副本）。
机器：RTX 4070 Laptop 8GB（capability 8.9）+ 32GB 内存，ComfyUI 便携版，PyAV 19.1。
本轮**没有改动包内 Python 代码**，只改工作流的三个控件值；其余全是测量与取证。
工具：`tools/probe_sparse_attention.py`（两种模式，见文内命令）。

---

## 1. 现场取证：这条链路上到底跑了什么

| 事实 | 证据 | 为什么重要 |
| --- | --- | --- |
| 当前 DiT 是 **w6a8_int8_g32_convrot**，16.1 GB | 直接读 `models/diffusion_models/Sulphur3_..._pruned_w6a8_g32.safetensors` 的 `__metadata__` | 权重档已是最省的那一档，不用再动 |
| 该权重**已经把 8 步 turbo LoRA 烧进去了** | 同一份 metadata 的 `loras` 字段：`minimax_h3_ref2v_turbo_fusion_8step_v1.0_comfyui.safetensors@1.0` | 见 §5，这是本轮最大的一个疑问 |
| DiT 有 **50 个 block** | 权重头里 `blocks.0..49` | 把"单层单次的内核耗时"换算成"每步注意力耗时"就靠这个数 |
| 视频 token = **37,740** | 段尾 latent `(1,24,12,60,34)` → patch 网格 (74,30,17) | 稀疏的 `min_tokens=12288` 一定会被越过，稀疏真的会生效 |
| `sol-attn` 内核在这张卡上**可用** | `ck.sol_attn_is_available(cuda) -> True`；`COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE -> True` | 排除了"静默退回 dense"这个最常见的假收益 |
| 本机**没有** VSA 权重，也**没有** SLA 蒸馏 LoRA | `models/` 全目录搜 `*vsa* *sla* *fasth3*` 为空 | `BlockSparseAttention` 的 `sla`/`vsa` 两档**在这里根本不可达**，只有 sol-attn 可谈 |
| 本机**没装** sageattention / flash-attn | `importlib` 探测：两个都 ModuleNotFoundError（triton 3.9 在） | 网上"H3 上 Sage 约 2×"的那类方案，这里要先装包才能谈 |
| 链路顺序 2→41→42→35→59→9 | 工作流连线 | 稀疏包在 int8 dense 外面，所以"不生效时退回的是 int8"，不是 bf16 |

---

## 2. 内核实测：单层单次，H3 真实形状

`tools/probe_sparse_attention.py 37740`，两组独立跑（笔记本 GPU 有降频，所以给区间不给单点）：

| 变体 | 耗时（两次跑） | 瞬时显存 | 相对 L2 vs bf16 |
| --- | --- | --- | --- |
| dense bf16（pytorch SDPA） | 1079 / 1087 ms | 1548 MB | 0 |
| **dense int8（comfy kitchen）** | 377 / 374 ms | 1548–1808 MB | **0.0169**（cos 0.99986） |
| sol-attn tau=1.0 aug=256 | 161 / 192 ms | 1032 MB | 0.699（合成数据，见 §3） |
| sol-attn tau=1.3 aug=256 | 140 / 166 ms | 1032 MB | 0.720 |
| sol-attn tau=2.0 aug=256 | 114 / 146 ms | 1032 MB | 0.741 |
| sol-attn tau=3.0 / 4.0 | 109 / 139 ms（已平台期） | 1032 MB | 0.746 |

四条能落的结论：

1. **`ModelAttentionBackend='comfy kitchen attention'` 是真收益**：注意力这一层 **2.85×**，
   代价是相对 L2 0.017。50 block × 37,740 token 折算下来 **每步注意力 18.7 s（int8）
   vs 53.9 s（bf16）**；20 步就是 6.2 分钟 vs 18.0 分钟。这颗是白捡的，保持默认。
2. **`MiniMaxLowVRAMAttention(head_chunks=4)` 的作用是显存不是速度**：组数 1→4 时
   int8 的瞬时峰值 **1808 → 1548 MB（省 260 MB）**，耗时只差 0.6%（376.7 vs 376.2 ms）。
   组数 4→8→14 **再省不出东西**（1548 MB 不动）。所以工作流里这个 4 就是甜点，不用调大。
3. **sol-attn 的收益只在长序列**：N=12,288 时 sol tau1.3 是 32 ms vs int8 dense 44 ms（1.35×，
   含内核调度抖动，基本等于没有）；N=37,740 时是 **2.3–2.7×**。这就是把 `min_tokens`
   从默认 12288 抬到 20000 的全部理由 —— 短序列上开稀疏只引入风险不换来时间。
4. **tau 超过 3 之后时间不再降**（139 → 138 ms），也就是"更激进"在 kernel 这一层已经
   买不到东西，只剩画质风险。所以**要开就开 tau=1.0**（本轮实测里每一档误差都是它最小）。

⚠ 上面这些是**单层单次注意力**，不含 qkv/out_proj 的 GEMM、不含 FFN、不含 VAE，
也**不含权重搬运**。别把它读成端到端加速比。

---

## 3. 我差点把合成数据的锅算到 kernel 头上

第一版探针用 iid 高斯造 q/k/v，量到 sol tau=1.3 相对 L2 = **0.72、cos = 0.70**，
按这个数写"sol-attn 会打烂画质"是顺手的事。它是错的，原因在数据不在 kernel：
**iid 高斯的 softmax 几乎是均匀的**（每个 key 块贡献一样），扔掉 84% 的块必然打烂输出；
而块稀疏赌的正是真实注意力的**局部性**。

于是加了 `--locality` 模式：q/k 先按 head 做 RMSNorm（H3 本来就有 `q_norm`/`k_norm`，
comfy/ldm/minimax/model.py:196），再乘温度 T 控集中度，同时把"±256 窗口内的注意力质量
占比"当自变量打印出来。N=8,192 实测：

| 窗口内质量（集中度） | int8 dense 的 L2 | sol tau=1.0 的 L2 | sol tau=1.3 |
| --- | --- | --- | --- |
| 6.3%（≈纯高斯，无局部性） | 0.016 | 0.475 | 0.493 |
| 8.5% | 0.019 | 0.419 | 0.448 |
| 20.5% | 0.025 | 0.202 | 0.239 |
| **59.3%** | 0.037 | **0.058** | 0.079 |
| 71.9% | 0.067 ← 失稳 | 0.060 | 0.068 |

三个读数：

- 误差随集中度**单调崩塌**：0.48 → 0.058。所以 0.72 那个数确实是我为它造的数值环境，
  撤回，不写进任何结论。
- 门槛可以量化了：**注意力集中度到 ~55% 以上时，sol tau=1.0 的误差（0.058）和 int8
  量化自身的误差（0.037）已经同一量级** —— 稀疏基本"免费"；集中度只有 ~20% 时
  稀疏误差是 int8 的 8 倍，不能开。
- H3 真实注意力有多集中，**本机测不出来**（要跑真模型抓激活）。所以 §4 的工作流改动
  配的是"可观测 + 可一键退回"，而不是"我替你判断安全"。

⚠ 71.9% 那一行 int8 dense 自己 L2 已经 0.067，说明那种温度下 bf16/int8 都在数值边界上，
整行只能看趋势不能取值 —— 这也是为什么脚本会把 int8 L2>0.05 的行直接标"作废"。

---

## 4. 落到工作流：只改了 `BlockSparseAttention` 三个控件

改前三份文件都是出厂默认 `[sol-attn, 1.3, 0.2, 1.0, '', 12288, 256, exact_kv_and_rows, False]`。

| 控件 | 旧 | 新 | 依据 |
| --- | --- | --- | --- |
| `tau` | 1.3 | **1.0** | §2/§3：每一档里 tau=1.0 误差都最小，而 37,740 token 上时间只多 20–30 ms/层，端到端是秒级 |
| `min_tokens` | 12288 | **20000** | §2 第 3 条：12k 上稀疏不省钱；抬到 20k 让它**只**在长视频流生效，短段/精修/参考通道一律 dense |
| `verbose` | False | **True** | 节点在拿不到内核时会**静默退回 dense**（`nodes_sparse_attention.py:158/235`）。开着日志才能区分"没生效"和"生效了但没收益" |
| `start_percent` / `end_percent` | 0.2 / 1.0 | 不动 | 官方默认，本轮没有证据支持改 |
| `extra_tokens` | 256 | 不动 | 实测 aug=256 比 aug=0 误差**更小**（0.5891 vs 0.5958）且只多 ~3 ms |
| `sink_conditioning` | exact_kv_and_rows | 不动 | 它是"生成音频那几行走 dense"的开关，关掉省不了多少，风险是音频 |

改后三份（桌面 + `workflows/` 两个出厂工作流）都由 `tools/check_workflow.py` 判 `ok`。

**要一键关掉稀疏**：把 `min_tokens` 抬到 999999（比任何序列都长）即可，不用拆线 ——
节点仍在链路里，退回的是 int8 dense，不是 bf16。

**如果 A/B 之后发现人物对不上参考**：先试 `dense_blocks='0-3'`（前 4 个 block 恒 dense，
成本约为稀疏收益的 8%），这是最便宜的缓解；再退 `tau` 没用（已经 1.0）。

---

## 5. 顺手挖到的两个更大杠杆（**都没动**，等用户拍板）

效率问题的正确答案大概率不在注意力这一层：

1. **20 步 vs 这个 checkpoint 的 8 步身份**。§1 已证权重里烧了
   `turbo_fusion_8step_v1.0@1.0`，而 `BasicScheduler` 仍是 `['simple', 20, 1.0]`。
   如果 8 步就够，这是**整段 2.5×**，比稀疏那 5% 量级高一个数量级。
   但工作流名字就叫 quality_20step，说明步数是有意选的 —— **本轮不改**，
   建议做法：同 seed 同脚本渲 8 / 12 / 20 三版，用 `tools/probe_encode_rounding.py`
   那套 gray16le 口径互相比 PSNR + 肉眼看结构，再定。
2. **步间缓存：★ 我上一条结论说错了，这里更正**。我在报告里写过"TeaCache /
   SageAttention 本机都没装"——TeaCache 那句是错的，**它在包自己里**：
   `marquee_director/teacache.py`（267 行，融自 Icyoung/ComfyUI-MiniMaxH3-TeaCache，
   走核心 `set_model_unet_function_wrapper`，不改 `comfy/` 一行）。我当时 grep 的是
   已安装**包名**，没 grep `marquee_director/` 内部——一次"查了个自己没找对地方"的错。
   事实是两份出厂图的 `teacache_thresh` 都不是 0：

   | 副本 | `teacache_thresh` | 含义（`nodes.py:451` 控件） |
   | --- | --- | --- |
   | `h3_director_quality_20step.json` | **0.1** | 已开，20 步下守卫 `(2,-2)` → 16 步可缓存 |
   | `..._turbofusion8.json` | **0.15** | 开得更激进；第 27 轮日志实测 10 步只有 **4 次真实 forward** |

   上游同代 H3 实测 20 步 306.22 s → 102.08 s（**3.0×**）。所以"采样这段有多快"这个
   问题，答案不是"去装个缓存"，而是**它已经在跑了**——而且正因为它在跑，上面第 1 条的
   "20 步"要重新读一遍：那不是一个 20 次真算的 20 步。
   ★ 两个实操后果：① `teacache_thresh` 进 `segment_key`（`session.py:490`），
   调它 = 既有会话全量重渲；② 想做"8 步对 20 步"的画质 A/B，**先把阈值置 0**，
   否则比的是缓存策略而不是步数。
   SageAttention 那句仍然成立（本机确实没装）。
3. 参考 token 才是每步都要陪跑的固定成本：`ref_view_budget=3600`（上一轮为多视图
   画质定的）在 20 步下要乘 20，动它等于同时动画质与时间 —— 留作画质决策。

---

## 6. 复现命令

```bat
:: ① 速度/显存（默认 12288,24576,37740）
D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_sparse_attention.py
D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_sparse_attention.py 37740

:: ② 误差 vs 注意力集中度
D:/ComfyUI_windows_portable/python_embeded/python.exe tools/probe_sparse_attention.py --locality 8192
```

跑之前确认 ComfyUI 服务是停的：这两条都要几百 MB 到 1.8 GB 显存，和渲染抢卡会把
两边的数都测脏（本文两次跑的 ms 差 15–20% 就是笔记本降频，不是代码差异）。

---

## 7. 回归闸门与一处顺带发现的不一致

`tests/test_v44_sparse_config.py` 把上面这些钉住。值得单说的是**它怎么读控件**：
`BlockSparseAttention` 有 8 个入参却占 **9** 个槽，因为 `selection` 是
`COMFY_DYNAMICCOMBO_V3` —— 选中方法自己展开出的子控件（sol-attn → `tau`；
sla/vsa → `keep_percent`）单独占一槽。这个顺序是**从活的 schema 推出来的**，不是我数的：
闸门的第一版我拿位置猜 `H3Director` 的尾 6 项，把 `out_codec` 当成 `dw[-6]` 读，而数组末尾
还挂着一个前端留下的空串（31 个槽 vs 32 个值）—— 位置推论一崩就会把好图判成坏图（它确实
崩了：两份文件都报 FAIL，其中一份的值其实完全正常）。所以现在所有断言都是"名字 → 值"。

顺带量到的一处不一致（**没改**，因为它是交付口味不是效率）：

| 副本 | `out_codec` | `crf` | `seg_cache_codec` |
| --- | --- | --- | --- |
| `h3_director_quality_20step.json`（含桌面副本） | av1 | 12 | ffv1 |
| `h3_director_unlimited_storyboard_w6a8_turbofusion8.json` | h264 | 14 | h264 |

第 29 轮的 AV1 结论只落到了 quality 那一份。turbofusion8 仍是 h264 快速档 —— 要统一
就把它也切 av1/crf12/ffv1，但**注意 QuickTime 与旧版 PowerPoint 放不了 AV1**（README
v29 那条警告同样适用）。闸门只钉硬约束：`out_codec=av1` 时 `seg_cache_codec` 必须是
`ffv1`，否则"成片糊了"就分不清是渲染还是拿有损边车当了二次真值。
