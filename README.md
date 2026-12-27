# ComfyUI_Marquee_Director

Pack name: `ComfyUI_Marquee_Director`

> 派生自 [`loopforge0/ComfyUI-H3-Continuous`](https://github.com/loopforge0/ComfyUI-H3-Continuous)
> （MIT，© 2026 Greg Henry），本仓库在其基础上改名并继续维护。
> 出处与许可详见文末 [Credits](#credits)。
>
> ★ **2026-10-10 起，节点 ID 与落盘目录都主动偏离了上游**（见下两张表）。
> 段文件与 manifest 的**内容格式**仍然完全兼容，所以旧素材不用重渲：
> `h3_continuous/<会话名>/` 单层与 `h3_continuous/<剧本名>/vN/` 两层老目录都会被**原位沿用**，不会被搬进新布局 ——
> 搬动等于让断点续渲看不见已渲好的段，凭空一次全量重渲。

Chain any number of MiniMax H3 renders into **one unbroken take**.

> **许可提示 / License notice**：本仓库**禁止未经授权的商业销售与商业使用**。
> 个人、学习、研究、评测等非商业用途免费；任何商业用途须事先取得版权人
> kkqiu007 的**书面授权**，请通过本仓库 GitHub Issues 申请。上游 MIT /
> Apache-2.0 代码原有的权利不受影响。详见 [License](#license) 与
> [LICENSE](LICENSE)。这不是 OSI 认证的开源许可证。
>
> Free for personal, educational and research use. **No commercial sale or
> commercial use without prior written authorization from kkqiu007** (request
> via GitHub Issues). Upstream MIT / Apache-2.0 rights are unaffected. See
> [License](#license). Not an OSI-approved open-source license.

## v0.3.01 · 小更新：SelfLift 渐进升分接入与边界 Bug 修复 · 2026-12-26

v0.3 之后的补丁更新，不改动磁盘契约、不动主流程结构，只做一处能力补齐和几处边界修复：

* **★ SelfLift 渐进分辨率采样落地**：新增 `marquee_director/selflift.py` 与 `core/refine_spec.py` 计划解析，
  低分前几步 → 原生 3D `MiniMaxH3LatentUpscaler` 升分 → 高分后几步；8 GB 下按 token 上限自动分块。
  配套 `engine` / `director` / `session` / `nodes` / `refine_nodes` 全链路接通。
* **★ 兼容与正确性小修**：SelfLift 参数严格追加在控件末尾，既有 `widgets_values` 位置零错位；
  缓存键纳入 `selflift` 参数避免复用旧段；实际落盘尺寸正确计入 3D 升分；保留 `seam_min_mask` 旧名兼容。
* **★ 工作流与回归**：新增 `workflows/h3_director_integrated_dmad_8step_selflift_8gb.json` 与
  `tests/test_v84_selflift_upscaler.py`；`tools/run_tests.py --fast --js-check` 全绿（20/20 回归 + 5/5 JS 语法）。
* 清理测试缓存与临时产物，版本号统一为 `0.3.01`（`version.py` / `pyproject.toml` / 前端水印三处同步）。

## v0.3 · 四阶归位：事件循环不阻塞、解码防崩、前端 ES 模块化与统一测试入口 · 2026-12-26

本轮按 **P0 → P3** 四个阶段系统收口，把「卡、崩、乱、散」四类问题一次归位：

### 阶段一（P0）· 事件循环阻塞、上传限额与规范修复

* 面板全部同步重活（预检、PACK 预览/重建、输入图与 LoRA 扫描、output 树扫描与清理、导出建包、上传解压校验）统一放进 `asyncio.to_thread`，aiohttp 事件循环不再被磁盘 I/O 和解码卡住。
* 上传链路加上 `MAX_UPLOAD_BYTES` 限额与分块落盘，配合规范 PACK 转换修复，避免超限包与异常规范化把面板打挂。

### 阶段二（P1）· 拼接多轮解码优化、共识解码防崩与环境变量工具收口

* 拼接与段末解码改为多轮解码（`MARQUEE_VAE_DECODE_PASSES`，1–3 轮），共识解码按实测画布面积设门槛，小画幅与异常轮次都有防护，避免共识路径误判与崩溃。
* 所有 `MARQUEE_*` 旋钮统一收口到 `core/env.py`（`env_int` / `env_float` / `env_bool`）：写错值只告警并回默认、钳进区间，不再在 import 期抛异常让整个节点包消失。

### 阶段三（P2）· 死代码清理、导演主流程拆分与前端 ES 模块化

* 清理死代码与重复路径，导演主流程按职责拆分，单文件膨胀与耦合度下降。
* 前端 `web/js/h3_director.js` 拆成 `web/js/h3/` 下的 ES 模块（constants / styles / pack_io / preflight_panel），入口只保留装配与状态；契约测试改为合并读取全部模块，保证拆分不漏检。

### 阶段四（P3）· 仓库归档与统一测试入口

* 一次性探针/实验脚本归档到 `tools/probes/`，仓库根目录回归干净。
* 新增零依赖统一入口 `tools/run_tests.py`：`--fast`（核心契约与近期回归，默认）、`--all`、`--js-check`（node 语法校验全量前端 JS），并补齐 v82 / v83 回归用例。
* 清理测试缓存与临时产物，版本号统一为 `0.3.0`（`version.py` / `pyproject.toml` / 前端水印三处同步）；磁盘契约版本未动，旧会话与旧导演包照常可读。

## v0.2 · 稳如一条片：v70–v81 全链路打磨、8 节点精简与画质保真 · 2026-12-25

自 v0.1.0（2026-12-13）以来的十二轮实测打磨一次同步。这一版的主线不是「又多了几个开关」，
而是把**跑得稳、判得准、看得清**三件事一件件钉死在回归上：

* **★ 核心接口对齐 v0.49 / v0.50**：接上上游 `reset_cast_buffers()` 异步搬运同步，融合社区
  H3 优化；新增对照旋钮 `MARQUEE_MAX_PIN_GB`，专治 Windows 上 20 GB UNet 触发的
  26 GB pinned 宿主缓冲与「越跑越慢」（`v70` / `v73` / `v78`）。
* **★ 三处故障查到底，且把结论变成检查**：采样配方核对（蒸馏 LoRA 用错 sigma/采样器会
  **静默离分布**）、成片级音轨体检、`seam_release` 接缝端释放量从写死常量变成控件；
  亮度锚点不再落在段首淡入帧（`v71` / `test_drift_anchor`）。
* **★ 8 节点精简流 + Material Design 3 面板**：节点合并精简、时间线/分镜界面重排，
  剧本 `<Picture N>` 与 `ref_classify` 交叉校验，断点续渲不再重复 OCR 空转 15 分钟
  （`v72` / `v76` / `v79` / `v80`）。
* **★ 清晰度与肤色通透度修复**：`v81` 成片画质修复、分层阶段显存释放、稀疏守卫与核心
  `dense_reason` 真值等价且去掉逐块 GPU 同步（`v75` / `v77` / `v81`）。
* **★ 回归与交付**：新增 v70–v81 共十余组离线回归用例与 v6 dense-only 对照工作流；
  清理 168 个 `.pyc` 与测试临时产物，仓库与本地安装完全一致。

版本号统一为 `0.2.0`（`version.py` / `pyproject.toml` / 前端水印三处同步，由
`tests/test_version_contract.py` 强制）。磁盘契约版本（manifest / pack / rule）不动，
历史会话与旧导演包照常可读。

## v71 · 三处故障的自查（生成劣化 / 拼缝大 / 声音劣化）· 2026-12-21

用户报了三个故障：**生成劣化**、**拼接拼缝大**、**声音劣化**。这一轮把三个都查到底，
改了四样东西，另有两件事**没有**改 —— 没有改的原因比改的理由更值得读。

### 一、生成劣化：采样配方与官方规格不符（本轮最实的一条）

ComfyUI 自己就带着 H3 的官方工作流模板
（`.venv/Lib/site-packages/comfyui_workflow_templates_json/templates/video_pika_h3_flex_*.json`），
模板里写死了每个底板 / 蒸馏 LoRA 该配哪个采样器、哪条 sigma 表。**那些数字是发布方的
规格，不是本包的经验值** —— 本包交付的每条链都跑在这些模板之上。

`pika_h3_flex_*` 这一族是**蒸馏 LoRA**，官方给的配方是：

| | 官方 | 本包自带工作流 |
| --- | --- | --- |
| 采样器 | `lcm` | `res_multistep` |
| sigma 表 | `ManualSigmas`：`1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0`（6 步） | `BasicScheduler('simple', 10, 1.0)` |

蒸馏出来的权重只在它自己那条采样轨迹上是对的。拿另一条轨迹去跑，跑出来的是**离分布**
的采样 —— 结构还在、质感不在，而且**渲染日志里一个字都没有**：步数写着 10、采样器写着
res_multistep、TeaCache 关着，一切看着都正常。

> ⚠ **`h3_director_quality_20step.json` 走的是另一个底板**（`UNETLoader` 载的是
> `Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w6a8_g32.safetensors`，
> **没有**挂 flex LoRA）。它和另外两份不是同一条链 —— 「20 步交付档」这个名字会让人
> 以为是同一条链多渲几步，其实底板都换了。这一条**本轮没有动**（底板是什么只有本机能
> 确认），请自己核一下它是不是你以为的那个。

改动：

* **`engine.sampler_recipe_note()`** —— 渲染前核对当前采样器与 sigma 表是否与官方规格
  一致。**只在能确定的时候开口**：认得出 LoRA 家族（从 ComfyUI 挂在模型 patcher 上的
  `lora_metadata` 读）**且**配方不一致才报一句；认不出（没有元数据 / 是别的 LoRA /
  是底板）一律闭嘴。误报比不报更坏 —— 一条每段都喊的警告，三天后就是噪音。
  * ★ 判据是**从本机真实 LoRA 文件读出来的**，不是猜的：2026-12-21 实测
    `pika_h3_flex_ref2va_v1_bf16.safetensors` 的 metadata 里
    **既没有自己的文件名，也没有 "flex" / "pika" 字样**（只有 `converted_layout =
    comfyui_minimax_h3`、`baked_scale`、`conversion`、`base_model =
    MiniMaxAI/MiniMax-H3`）—— 按名字匹配的旧判据在本机**永远不会开口**。
    同一批盘上的 `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` 是
    另一套 schema（`source_format` / `training_rank` / `swi_glu_mapping`），两者的
    配方不同，不能互相套。
* **三份优化工作流**（原文件一个字没动）：
  * `h3_director_integrated_fast_quality_optimized_v2.json`
    —— 稀疏换 Spark + 补上 v71 新增的「接缝端释放」控件 + `crf` 14→10、
    `stabilize` 0→1.0（后两个**只发生在拼接/编码阶段**，不烧显卡、不触发重渲）。
  * `h3_director_integrated_fast_quality_optimized_v3_ref1024.json`
    —— 再把参考图尺寸提上去（导演节点 1024 + 链路设置 max，见下）。
  * `h3_director_integrated_fast_quality_optimized_v4_multiview.json`
    —— **推荐先跑这一份**：把「多视图拆分」打开成 `replace`。

  v2 把原来那两个 `LazySwitch` 分支（底板 + 20 步 / flex LoRA + 10 步）**收成一条**：
  一个采样器没法同时服务两套已公布的配方，所以变体里只留官方 flex 配方那一条。

### 一之二 · 稀疏注意力换 Spark-Attn：接缝锚点从此走稠密 —— **但本机跑不过去**

ComfyUI 0.49.x 的稀疏注意力多了一个最新的 **Spark-Attn** 方法（arXiv 2611.24256）。
从**代码**看，它对本包不只是更快，而且是**接缝**上的一个实打实的改进：

`comfy_extras/nodes_sparse_attention.py:131` 的 `_sink_ranges` 在 spark 下返回
`(blocks, blocks)` —— 也就是**整条条件前缀**（文本 + 参考行 + **本包钉进去的上一段
尾巴**）都落进 dense-query 区间。于是：

| | Sol-Attn | Spark-Attn |
| --- | --- | --- |
| 条件前缀的 key | 全体精确 | 全体精确 |
| 条件行的 query | **稀疏**（只有音频行走稠密） | **全体稠密** |

而本包 `engine.py` 里那段注释早就记着这件事：「钉住的这几帧在稀疏注意力下得不到特殊
待遇……core 没有这个开关」（社区管这叫 *sparse hold*）。**从代码看，Spark 正好把这个
洞补上** —— 被钉在段首的那条尾巴，跑的是稠密注意力。

**★ 但 2026-12-21 14:52 实测：Spark 在本机崩了，而崩的是它自己的分组 kernel。**

```
comfy_kitchen/backends/cuda/__init__.py:3443  _group_rows
  dirs = torch.linalg.eigh(gram)[1][:, :, -nd:].flip(-1)
RuntimeError: cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED
  (cusolverDnXsyevBatched)  → 随后 device-side assert（sticky）
```

`_group_rows` 是 **Spark-Attn 的 key 相似度分组**（按主成分把行聚成同类块）。
comfy-kitchen 只在 `key_order_from` 被设时才走它，而 ComfyUI **只对 spark-attn** 设这个
键（`nodes_sparse_attention.py:268 / 345 / 439`）⇒ **Sol-Attn 永远碰不到这条路**。
所以这是 **spark 独有的失败**：不是 H3、不是参考图、不是采样器。

本机 comfy-kitchen 0.2.44 已是最新（pip 查过），没有修版可升。同一份库里
`_feature_basis` 的那次 `eigh` 有 fp64 重试兜底，而 `_group_rows` 的这次没有 ——
同一个失败模式，一处防了一处没防。**为什么 cusolver 在这一处算不出来，目前没有定论**
（本机只此一例，且不是显存不够、也不是 OOM）。

⇒ **本机交付档继续用 Sol-Attn。** Spark 留在实验档里。

配置上的注意点（留给试它的人）：

* `extra_tokens` 对 spark **无效**（核心把它强制置 0：未被选中的块由逐行摘要代替），
  控件上写着的 256 是死的。
* `sink_conditioning` 保持 `exact_kv_and_rows`。spark 下它与 `text_and_audio` 的
  sink 区间**相同**，而这个不会重排 packed 行；`text_and_audio` 反而会把
  **guide frames（即本包钉的尾巴）推回稀疏**。
* `keep_percent` 是新的旋钮：越高越接近稠密（越慢越好）。旧的 `tau=1.0` 大约
  相当于 16% 的块精确，Spark 的默认 20% 略高一点。

工作流侧的交付（都在 `workflows/` 下，用户自己的副本在 `C:\Users\kk\Downloads\`）：

* [`workflows/h3_director_integrated_dmad_8step_8gb.json`](workflows/h3_director_integrated_dmad_8step_8gb.json)（**DMAD 8 步 8GB 专用工作流**：`dmad_minimax_h3_8step_full_critic_comfyui.safetensors` LoRA + `MiniMaxH3SigmaShift(12/2)` + `BasicScheduler(simple, 8)` + `ref_image_size=1024` / `handoff_seconds=1.625` / `stabilize=0.35` / `AV1+FFV1`）。
* [`workflows/h3_director_integrated_dmad_8step_selflift_8gb.json`](workflows/h3_director_integrated_dmad_8step_selflift_8gb.json)（**DMAD 8 步 + SelfLift 3D 潜空间渐进升分工作流**：挂载原生 `LatentUpscaleModelLoader`（`minimax_h3_latent_upscaler_3d_v1_bf16.safetensors`）与 `H3Refine(refine_mode="selflift")`，默认 `640×352` 前 5 步 → 3D Lift → `1024×576` 后 3 步，支持 `auto` 高分分块保护 8GB 显存）。
* [`workflows/h3_director_integrated_fast_quality_optimized_v6_dense_only.json`](workflows/h3_director_integrated_fast_quality_optimized_v6_dense_only.json)（**双档一体化主工作流**：Flex Ref2VA 6+1 步快速档 / W6A8 TurboFusion 8 步质量档，dense-only 稳态，`ref_image_size=1024` / `handoff_seconds=1.625` / `stabilize=0.35` / `AV1+FFV1`）。
* 历史说明：`h3_director_integrated_fast_quality_optimized_v6_dense_only.json`
  —— 只作**对照实验档**，17:16 之后**不再建议当"下一趟该跑的那一份"**：它与 v5 只差一个控件
  （`min_tokens` 20000 → 1048576 ⇒ 每一步都留在 dense，Sol 与 Spark 两条一起掐掉）。
  ★ 实测（17:06 / 17:16，同一批替位参考图、各自身为进程第一个 job）：**dense 6/6 走完（5:01），
  sparse 也 6/6 走完（5:21）** ⇒ 这一档要回答的问题有了答案，而答案是"没区分开"：
  `min_tokens` 既不是崩溃的原因，也不是止血的开关（详见「四之九」）。
  ★ 顺带一条效率实测：这两趟里稀疏**没有省时间**（43075 tokens 上 5:21 vs 5:01，各只跑一次、
  不作结论）—— 本机此前"稀疏=提速"的印象在这一档上没有证据。
* **`h3_director_integrated_fast_quality_optimized_v5_multiview_sol.json`
  ——  仍是**候选日常档**：多视图拆分 `replace` + **稀疏留在 Sol-Attn** +
  接缝端释放 0.80 + `crf` 10 + `stabilize` 1.0。
  ★ 本机带这一份崩过两趟（15:24 / 16:23，都在 3/6 步），而 17:16 用**替位参考图**跑同样的
  稀疏配置跑完了 6/6 ⇒ "崩"与"跑完"之间的差异目前落在**参考图内容／序列长度**上，
  不再落在开关上。要定这一条只能拿**出问题那批图原样**复现（`tools/check_workflow.py`
  现在能先查出那批图还在不在，见「四之九之三」）。
* `h3_director_integrated_fast_quality_optimized_v2.json` —— 稀疏换 Spark +
  补上 v71 新增的「接缝端释放」控件 + `crf` 14→10、`stabilize` 0→1.0。
* `h3_director_integrated_fast_quality_optimized_v3_ref1024.json` —— 再把
  参考图尺寸提上去（见下）。
* `h3_director_integrated_fast_quality_optimized_v4_multiview.json` ——
  多视图拆分 `replace` + 稀疏是 Spark。

**v2 / v3 / v4 三份都带 Spark**，本机在 Spark 的 key 分组上崩过两趟（14:52 / 15:30，
同一个 `_group_rows → eigh → cusolver`）—— 它们留在盘上是为了留证据，不是交付档。

### 一之三 · 参考图：核心那一缩是「只降不升」，所以链路设置写 max 永远不吃亏

本机的四视图定妆照是 **2048×1280**，画布是 768×448。参考图要过**两次**缩放：
导演节点先按自己的「参考图尺寸」压一次长边，核心再按「H3 链路设置」上的值压一次
面积，**只降不升**。

按核心 `nodes_minimax_h3.py:318-325` 的公式与 32 对齐实算，同一张 2048×1280 四视图：

| 导演节点 | 链路设置 | 进模型的尺寸 | 参考行数 | 每格（两格板） |
| --- | --- | --- | --- | --- |
| `match` | `match` | 736×448 | 322 | ≈368×224 |
| `match` | `max` | 768×480 | 360 | ≈384×240 |
| `1024` | `match` | **736×448** ← 预设被完全抵消 | 322 | ≈368×224 |
| **`1024`** | **`max`** | **1024×640** ← 预设生效 | 640 | ≈512×320 |
| `max` | `match` | 736×448 ← 实际等同 match | 322 | ≈368×224 |
| `max` | `max` | 2048×1280 | 2560 | ≈1024×640 |

两件事从这里直接读出来：

* **链路设置写 `max` 永远不吃亏** —— 核心那一档是 2048 短边、只降不升，导演节点压完
  它就不再动。写 `match` 才会被按画布面积再压一次，把导演节点的数字预设**完全抵消**
  （`1024` + `match` 与 `match` + `match` 落点一模一样）。
* **数字预设必须在链路设置也是 `max` 时才生效**，否则白设。

四张参考图时，`1024`+`max` 比 `match` 多约 **4.5%** 的 token；`max`+`max` 多约
**30%**，且参考行每一步采样都要带着走 —— 8 GB 上这一档很可能是 OOM 的来源。

**但先别动这一档。** 见下文「四之二 / 四之五之二 / 四之九之五」：12-21 有**四趟**崩溃落在
**参考图条件化**那一步（12:44 / 14:28 / 15:54 / 18:02），而开工检查已经点名三张参考图都是
**多格拼贴板**。此前这里写的是"把拆分打开成 `replace` 是证据最强的单变量改动"——
**17:52 那一趟带着 replace 也死在同一站**，这句话已降级成"多数趟把死亡点往后推了一步"
（`off 4/4 死` 对 `replace 1/10 死`，仍是相关、不是因果）。参考图尺寸是第二刀，
同样没配对。

### 二、声音劣化：成片音轨此前**一项检查都没有**

包里原有的每一个音频检查都跑在**单段**上（`noise_bursts`、`spectrum_collapse`、LUFS、
真峰）。可是成片是**之后**才有的东西：每段按自己的目标响度各母带一遍 → join 时按帧裁切
→ 每道接缝再焊一次 → 整片只补一次真峰钳位。段级全绿对成片什么也证明不了。

而 `video_io.join` 在 `_join_audio` 之后**直接进 muxer** —— 成片音轨上没有任何一项检查。
退化既没人拦，也没人能对账。

* **新增 `audio_master.film_audio_report()` / `film_audio_note()`**：在 join 之后、muxer
  之前量一次成片音轨 —— 整片响度、真峰、削顶、音轨与画面的长度差，以及**每道接缝**的
  电平台阶、焊点零区宽度、样本跳变相对全片 p99.9 的倍数。
* 接缝那一项的口径与离线工具 `tools/film_qc.py` 一致（切点 ±120 ms 内的最大样本跳变 vs
  全文件 p99.9），所以渲染链里的数字与离线工具的数字可比。
* 报告进 `report["audio"]`，日志给一行摘要。
* **只报事实，不点名根因**：接缝两侧的内容实测互相关只有 −0.16 ~ +0.01，本来就几乎不
  相关，一个电平台阶到底是母带造成的还是下一镜本身更小声，这份数据分不出来。

### 三、拼缝大：把「接缝端释放量」从写死的常量变成控件

观众看到的那一刀 = **段 N 的真末帧 → 段 N+1 的第 39 帧**（中间那 39 帧的回放窗在拼接时
被整段裁掉）。所以接缝好不好，取决于**窗尾那几帧交给模型多少自由**。

这个数以前是 `engine.REPLAY_EXIT_MASK = 0.80` 这个写死的常量，面板上动不了，也没法 A/B。

* **新增「H3 链路设置 → 接缝端释放」**（advanced，默认 0.80 = 现有实测档）。
  调低 → 窗尾更贴住上一段的真末帧，接缝更紧；调高 → 窗尾更早交给模型，动作更连贯。
* 改动进 `segment_key`（**不等于默认值时不进键**）—— 既有会话一段都不用重渲，真调过
  才触发重渲。
* ★ 本机**只测过 0.80 这一档**。其余取值没有本机实测支撑，请当成 A/B 旋钮用：拿同一颗
  种子渲两遍比接缝，别凭观感下结论。窗尾不能低于远端钉合度（否则曲线倒挂），所以
  「释放 0」的实际含义是"整窗保持远端那一档"。

### 四、GitHub 侧的方案对照（AIMixer/ComfyUI_MiniMaxH3_Director）

本包早就从这个仓库拿过五样东西（二采精修、脸部修复、`seam_remask` 逐 step 掩码、
FFV1 段缓存、`clear_vram`，见 [Credits](#credits)）。2026-12-21 又把整棵树读了一遍，
对照下来是这样：

**它有、本包没有的**

| 机制 | 是什么 | 对本包的意义 |
| --- | --- | --- |
| `director/h3_context_patches.py` | 给**核心**打补丁：让钉住的上下文拿到**正确的时间坐标**（keyframe 的时间原点必须与目标片段的时间原点一致），并让 keyframe 与参考行共存 | ★ 本包把尾帧钉在 `resolved_frame_index=0`，核心给的时间原点**恰好**就等于目标原点，所以首帧锚这一路不需要它。但本包的**修复路径**把尾锚钉在最后一帧（`-anchor_frames`），而核心对"最后一帧"另有一条公式 —— 那条路径上的尾锚时间坐标是偏的。**本机没有实测**，只能算一个值得 A/B 的点，不能当成接缝大的根因。 |
| 上下文窗 **22 帧** | 社区 Motion Context 的官方基线；本包用 **39 帧**，理由是"导引保真度在 0/17/34 帧达到峰值" | 两边都说自己有依据。**这是现成的 A/B 点**：`handoff_seconds` 从 1.625 改到 0.917 就是 22 帧，零代码改动。 |
| 显式接 `MiniMaxH3SigmaShift`（12 / 3） | 它每个仓库都接 | 本机底板 `minimax_h3_ref2va` **自带** 12/3（核心 `MiniMaxH3Model.__init__` 的默认值），所以不接是等价的。但换 fasth3 / fastvideo 那些官方模板要求 shift=10/12 的底板时，缺这一步就跑错调度。 |
| **25 步** | 官方模板是 20 步 | 本包交付档 20 步（与官方一致），粗筛档 10 步。 |
| 源视频原声直通（v2v / rv2v） | 保留原片声音 | 本包没有这个任务模式。 |
| `selflift/` | 低分辨率生成 + latent 放大 | 另一条"降劣化"路线，与本包的"换更贵的底板"不同思路。 |

**本包比它强的（本轮复核后确认，不是自夸）**

* **音频母带链**：`audio_master.py` 1872 行 —— LUFS 分档、真峰限幅、噪声爆点与频谱塌陷质检。
  它的 `director/audio_export.py` 里 **lufs / limiter / peak / crossfade 一个词都没有**，
  接缝处是**硬切**（本包有 2 ms 余弦焊点）。
* **交接掩码曲线**：本包 2026-12-11 改成了实测过的 release 档（远端钉死、接缝端放开），
  它的 `prefix_token_weights` 还是老的 taper 曲线（窗头 1.0、末 4 token 收到 seam）。
* 本包自带 `tools/` 下 80 多个探针脚本、`tools/check_seam_continuity.py` 的五档判定、
  `tools/film_qc.py` 的离线体检 —— 它没有对应物。

**顺手排除的两个"疑似根因"**（免得下次又有人去查）：

* 「官方模板有 `MiniMaxH3SigmaShift`、本包没有，所以调度错了」—— **不成立**。官方
  `minimax_h3_*` 与 `pika_h3_flex_*` 模板**都没有**这个节点，底板自带 12/3；
  只有 fasth3 / fastvideo 模板才接。
* 「keyframe 的时间坐标被排错了」—— **对首帧锚不成立**。核心里 keyframe 的时间原点
  (`text_len + Σ ref spans`) 与目标视频段的时间原点是同一个数，钉在第 0 帧就是第 0 帧。

### 四之二 · 12-21 14:28 那次崩溃：两次同位置的崩溃，共同变量是**参考图**

14:28 的报错单子（`torch.AcceleratorError: CUDA error: an illegal memory access`）
看上去像老问题复发。把当天三份日志并排看，结论比"老问题复发"具体得多：

| 时间 | 第一个异常 | 崩在哪一步 | 参考图尺寸 |
| --- | --- | --- | --- |
| 12:44 | illegal memory access | `MiniMaxH3ReferenceToVideo.execute` → **文本编码器**（`text_encoders/minimax.py:143`） | match（无冲突告警） |
| 14:28 | **cuDNN_STATUS_EXECUTION_FAILED** | `MiniMaxH3ReferenceToVideo.execute` → **视频 VAE 编码器**（`minimax/vae.py` 的 conv3d） | 导演=1024 / 链路=max |

⇒ **两次都在同一个调用里**：`MiniMaxH3ReferenceToVideo.execute` —— 也就是
**参考图条件化**这一步，一次死在 Qwen 视觉塔，一次死在 H3 视频 VAE 的编码器。
两次的共同变量是**接进来的参考图本身**（本机是 2048×1280 的两格拼贴板）。
12:44 那次用的是 match 尺寸 ⇒ **参考图尺寸不是变量**。

⇒ 而开工检查在同一份日志里已经点名了：**「多视图拆分」是 off**，三张参考图都是
**多格拼贴**，后果不是"约束弱"，是**板子本身被当内容渲进成片**（本包 2026-12-12
的实测：成片头 2 帧就是那块参考板，第 2 帧一次 MAD 141 的硬切才进 Shot 1，
此后与参考的灰度相关只有 0.12）。**同一批素材既是"生成劣化"的真凶，也和两次
崩溃的共同变量对得上。**

所以这一轮给的工作流把**「多视图拆分」打开成 `replace`**（把整块板换成单视图），
并且把参考图尺寸改回 `match`（见下面那张表）。

**本轮顺带修的三处：**

1. **`engine._cuda_illegal_access_message` 多认一族签名。** 14:28 那次的**第一个**
   异常是 `RuntimeError: cuDNN error: CUDNN_STATUS_EXECUTION_FAILED` ——
   illegal memory access 要等到清理阶段（节点包**外面**）的第一次 CUDA 同步才浮出来。
   照旧按字面判，这一条**整条漏网**，用户拿到的是 ComfyUI 的通用文案
   「显卡或其驱动程序报告了错误。请更新 GPU 驱动程序」—— 而驱动是好的。
   现在这一族会给一条说人话的诊断，并且**沿异常链**（`__cause__` / `__context__`）一起看。
2. **`director._ref_size_conflict_note` 的文案原来有一句假话。** 它只有"导演节点=match"
   与"导演节点≠match"两支，于是**数字预设**（512/768/1024/1536）也被当成了
   "导演节点不预缩"那一支 —— 而 `_ref_edge_limit` 对数字预设是**长边封顶**，它预缩了。
   后果是告警把 1024 说成"实际效果等同 max"，还建议"把「H3 链路设置」也改成 1024"
   —— 那个控件只有 match / max 两档，**照着改不了**。真实行为（本机 2048×1280 四视图、
   画布 768×448 实算）：

   | 导演节点 | 链路设置 | 进模型的尺寸 |
   | --- | --- | --- |
   | match | match | 736×448 |
   | 1024 | match | 736×448 ← 预设被完全抵消 |
   | **1024** | **max** | **1024×640** ← 预设生效 |
   | max | match | 736×448 ← 实际等同 match |
   | max | max | 2048×1280 |

   ⇒ **数字预设 + 链路设置=max 是没有冲突的**（核心那一档是 2048 短边、只降不升），
   现在不报；只有"数字预设 + 链路设置=match"才报，且说清要改成 max。
3. **`engine._exception_chain_text()`**：沿异常链取全部措辞，供上一条用。


### 四之三 · 14:52 那次：多视图拆分把前两次的崩溃放过去了，Spark 崩在自己的分组 kernel

14:52 跑的是 v4（多视图拆分 `replace`）。它**过了参考图条件化** —— 12:44 与 14:28
两次都死在那一步的两趟都过去了 —— 死在**第二次去噪调用**的稀疏注意力里：

```
comfy_kitchen/backends/cuda/__init__.py:3443  _group_rows
  dirs = torch.linalg.eigh(gram)[1][:, :, -nd:].flip(-1)
RuntimeError: cusolver error: CUSOLVER_STATUS_EXECUTION_FAILED
  (cusolverDnXsyevBatched)  → 随后 device-side assert（sticky）
```

⇒ **多视图拆分 replace 确实把参考图那一步的崩溃放过去了**（一次观察，不是结论）。
⇒ 而这一步是 **Spark 独有**的：`_group_rows` 是 Spark-Attn 的 key 相似度分组，
comfy-kitchen 只在 `key_order_from` 被设时才走它，ComfyUI 只对 spark-attn 设它。

同一份日志里还有一条本包自己的读数，说清楚那一步在算什么：

* `BlockSparseAttention: dense (38849 tokens): sigma 1 outside the start/end window`
  —— 第一次去噪（sigma 1）按 `start_percent=0.2` 走稠密，46 秒；第二次才进稀疏窗口，
  就在那里炸了。

⇒ 因此先把稀疏退回 **Sol-Attn**（v5）。★ 但这一档随后被证明**没能把成片救回来**，
见下面「四之四」；本机现在该跑的是 v6 对照档。

### 四之四 · 15:24 与 15:30 两趟：Spark 的 cusolver 复现了两次，Sol 的崩法没被带走

同一天紧接着又崩两趟，两趟的**方法不同**，这正好把上一节的推断验了一遍：

| 时刻 | 稀疏方法 | 判据（不是猜） | 死点 |
|---|---|---|---|
| 14:52 | Spark | 栈进 `_group_rows` | eigh → cusolver |
| 15:24 | **Sol** | 日志打 `sinks (0, 132)/(116, 132)`，**无** `key-grouped from row` 后缀（该后缀只在 `patch.spark_attn` 时追加，`nodes_sparse_attention.py:366-367`） | 3/6 步，illegal memory access，帧停在 `float(sigmas[0])` |
| 15:30 | **Spark** | 栈从 `sol_attn_chunked:3783` 进 `_key_order_from_carriers` ⇒ `reorder` 为真；而 `reorder = order is not None or key_order_from is not None`，H3 路径从不传 `order`，`key_order_from` 三处赋值全在 `if patch.spark_attn` 里（268 / 345 / 439） | eigh → cusolver（与 14:52 **同一条**） |
| 15:54 | **Spark** | 新加的开工检查行当场读出来（`**spark-attn**`），且 `min_tokens=20000` ⇒ 既不是 v5 也不是 v6 | **没到采样**：崩在 `minimax/vae.py:713` `blend` 的 `torch.arange`，整趟 4.23 秒 |

⇒ **Spark 的失败从"单次样本"升级成"本机复现两次"**，站点一模一样：
`comfy_kitchen` 的 `sol_attn_chunked` → `_key_order_from_carriers` → `_group_rows`
→ `torch.linalg.eigh(gram)` → `CUSOLVER_STATUS_EXECUTION_FAILED`。
comfy-kitchen 0.2.44 已是最新（pip 查过），同库的 `_feature_basis` 那次 eigh 有
fp64 重试兜底、`_group_rows` 这次没有 —— 同一个失败模式，一处防了一处没防。

⇒ **但"退回 Sol"并没有把成片救回来**。15:24 那一趟 cusolver 确实不再出现（Sol
根本不进 `_group_rows`，这是代码级的事实），却在 3/6 步崩成了 illegal memory access。
所以「退回 Sol」= 绕开一次具体失败，≠ 修好稀疏注意力。这句话在 15:00 那版里说得
偏乐观了，本轮按实测收窄。

⇒ 因此新增**对照档 v6**：
`workflows/h3_director_integrated_fast_quality_optimized_v6_dense_only.json`。
相对 v5 只改一个控件 —— `min_tokens` 20000 → 1048576（该输入的上限）。
`SparseAttnPatch.dense_reason` 的闸门排在选块**之前**，所以它把 **Sol 与 Spark 两条
一起**掐成 dense：面板上挂着哪种方法都不进稀疏 producer。这一步不烧显卡重渲 ——
`min_tokens` 是稀疏节点的控件，不进 Director 的 `segment_key`。

判读有一个**前提**：这一趟得先过了参考图条件化、日志里出现 `step N/6`。
15:54 那一趟就是反面教材 —— 它 4.23 秒就死在 `vae.encode` 里，**稀疏一次都没上场**
（补丁挂在 DiT 的 attention 块上，参考图条件化只跑文本编码器与 VAE）。拿这种一趟去判
对照，要么误判成"dense 也崩"，要么误判成"稀疏被洗清了"，两个方向都会引向错的动作。
剩下的判读只看一件事：日志里 `sparse producer path` 一次都不该出现，且段落要跑完 6 步。
（15:30 那趟也没打这行，但它是死在内核里、`log_once` 在调用返回之后 —— 所以"没打印"
不能当生效证据，要看段是否跑完。）

★ 对照的**基准是 15:24 那一趟**（sol + replace），v6 与它只差 `min_tokens` 一项。
不要拿 15:54 当基准：那两趟差了站点和两个控件。

* 6 步跑完 ⇒ 稀疏 producer 是共犯；日常档回 v5，把 `start_percent` 抬到 1.0 再 A/B。
* 仍在 2~3 步崩 ⇒ 稀疏洗清，下一个单变量是 `ModelAttentionBackend`：本机写的是
  **comfy kitchen attention**，按 `nodes_model_advanced.py:417` 那是**量化 INT8 注意力**。
  ★ 这一条同时是「生成劣化」的**同一个旋钮** —— INT8 注意力是近似算法，
  不只影响崩不崩，也影响画质。换 `pytorch attention` 是下一个对照。

### 四之五 · 因此新增一条开工检查：把「图里实际挂的稀疏方法」打进日志

15:30 那一趟烧掉一次重启，原因很朴素：**稀疏方法不在 Director 的面板上**，它挂在
图里另一个节点（`BlockSparseAttention`）上，而面板上看不见 —— 打开哪份 JSON、
或者手滑动过下拉，从 Director 侧完全看不出来。

`director.sparse_method_note()` 现在在采样前把实际生效的那一种连参数一起打出来。
15:54 那一趟**真实打出来的**就是这一行（它当场证明用户跑的不是 v5/v6）：

```
[H3 Director] 开工检查：⚠ 图里挂的稀疏注意力实际是 **spark-attn**：keep_percent=20
min_tokens=20000 窗口 sigma 0.979591836734694→0.0 …
★ 本机在它自己的 key 相似度分组（comfy_kitchen `_group_rows` → `torch.linalg.eigh`
  → cusolver）上崩过两趟（14:52 / 15:30）。
```

★ 这一行**第一版自己就是个假读数**，本轮修掉：原来无脑打 `tau=… topk_ratio=…
extra_tokens=…`，而 `BlockSparseAttention` 的 method 是 **DynamicCombo** —— 只有
`sol-attn` 分支带 `tau` 控件，其余分支带的是 `keep_percent`。核心那句
`tau=selection.get("tau", 1.3)`（`nodes_sparse_attention.py:564`）在非 sol 时取到的是
**默认值**，于是 15:54 图里明明是 `keep_percent=20`，日志却打出 `tau=1.3`。
★ 而这一行的全部意义就是「把面板上看不见的那一项写得能被逐字对账」——报出一个
对不上任何控件的数字，等于把核对入口堵死。现在按方法只打它真正读的旋钮
（`extra_tokens` 同理：控件说明原话 "ignored by spark-attn and vsa"）。

名字按 `BlockSparseAttention.execute` 的映射还原（`vsa` 位 / `spark_attn` 位 /
`topk_ratio == 0` → sol / 否则 sla），不是另起一套口径。v6 那份会额外跟一句
「min_tokens 已拉到上限 ⇒ 本次每步都走 dense」，对照档能自证。

★ 实现上唯一的脏处：核心不把 patch 暴露出来，它只活在两个回调 lambda 的闭包里
（`nodes_sparse_attention.py:464-467`）。所以这里按**属性组合**从闭包里认它，
不 import 那个模块、不比对类名；认不出就整行安静 —— **只读**，不碰渲染路径。

### 四之五之二 · 15:54： illegal access 分出了「采样前」这一档

同一天第六次 illegal access 崩在了**另一个站点**，而原来的措辞会误导：
`_cuda_illegal_access_message` 一律说"崩在模型前向里 / 去把稀疏关掉对照"，可这一趟
死在 `_reference_conditioning` → `vae.encode` → `minimax/vae.py:713 blend`，
**一个采样步都没开始**，稀疏根本没上场。

所以按**栈帧**分档（新增 `engine._exc_frame_markers`，沿 `__cause__` / `__context__`
收帧名，只读不格式化，摸不到返回空集回到通用档）。消息文本在这里没有分辨力 ——
12:44 / 14:28 / 15:54 三趟的 `illegal memory access` **一字不差**，站点却分别是
文本编码器、VAE conv3d、VAE `blend`，只有帧里写着。

⇒ 拆分 **off** 死在参考图条件化的趟数从 2 升到 **3**（12:44 / 14:28 / 15:54），
拆分 **replace** 过了这一站的升到 **3**（14:52 / 15:24 / 16:23）—— 相关性 3/3 对 3/3，
**依旧不是因果**。新文案给的下一步是把拆分换成 `replace`（v5/v6 都带着它），
它同时是这一站的单变量对照，也顺手修掉那条「拼贴板被整块当内容渲进成片」的告警。

### 四之七 · 16:23：包第一次看到 aimdo 搬运层自己报的错，而我的签名表漏了它

当天第七次崩。这一趟的**异常顺序**和 14:28 一模一样（第一个异常在包里，
`illegal memory access` 要等到包外的清理同步才浮出），但第一个异常**换了家族**：

```
RuntimeError: hostbuf_file_reader_read failed        ← comfy_aimdo/host_buffer.py:78
  ... read_tensor_file_slice_into (comfy/memory_management.py:79)
  ... cast_to_gathered (comfy/model_management.py:1630)
  ... handle_pin → cast_modules_with_vbar → cast_bias_weight → linear_input_act (comfy/ops.py:1186)
  ... minimax_mlp_chunked_forward (custom_nodes/comfyui-kjnodes/nodes/minimax_nodes.py:31)
During handling of the above exception, another exception occurred:
torch.AcceleratorError: CUDA error: an illegal memory access was encountered
  ... execution.py:577 reset_cast_buffers → synchronize()
```

⇒ **本包这一趟一个字都没说**：`_CUDA_FATAL_ALIASES` 只有 cuDNN / cusolver /
device-side assert 三个签名，`hostbuf_file_reader_read failed` 一个都不挨，
而 illegal access 那句在包外才出现 —— 用户拿到的是 ComfyUI 的通用文案
「显卡或其驱动程序报告了错误。请更新 GPU 驱动程序」。这正是最该说话的一次
（当天第一次拿到**由 ComfyUI 自己的代码点名**、而不是底层库状态码的失败点）。
⇒ 补了两个签名（`hostbuf_file_reader_read failed` / `hostbuffer.truncate failed`，
后者是 12-20 见过的同层姊妹站点）和专门一档措辞。按本包口径，这一档**只报站点**：
16:23 / 17:31 两趟搬的是 DiT 的 **MLP 权重**（在注意力之外），
**17:53 那趟的调用方却在稀疏 producer 里面**（`sol_attn_chunked` → `chunks` 里的
`attn.qkv_proj`）—— 所以「站点在注意力**之外**」这句当时就写早了，已改掉（见四之九之五）。
仍然**不点根因** —— 上下文若已被更早的异步越界毒掉，这里的读盘/拷贝同样会失败。

⇒ 16:23 的形状：`sol-attn` + 拆分 `replace` + `min_tokens=20000` + `NUM_STREAMS=0`，
`sparse producer path: 38889 tokens` 打过一次，**前 3 步跑完、第 4 步崩**
（步时行「一采：3 次去噪调用，最快 32.6 / 中位 45.7 / 最慢 55.6 秒，累计 2.2 分钟」）。
★ 早先这里记成"第 3 步、与 15:24 同一形状"是**错的**：15:24 才是 2 步崩在第 3 步。
★ 也记错了归属：这一趟跑在 **Desktop 托管的后端**上（`Comfy Desktop/logs`），不是
本会话命令行起的那个后端 —— 见四之九之五的「四个变量绑在一起」。

### 四之八 · 自查顺出来两处我自己的缺陷（都是这次实测逼出来的）

1. **v6 对照档"名存实亡"**：我只改了 `widgets_values[5]`（20000 → 1048576），
   却漏了同节点里的 `widgets_values_named.min_tokens` 仍是 **20000**。官方转换器
   `comfy_cli_slim.workflow_to_api.convert_ui_to_api` 明确**优先读 named 那份**
   （它自己会 warn：`widgets_values_named disagrees with widgets_values`）——
   也就是说这份"每步都 dense"的对照图，很可能悄悄跑成稀疏上场。
   已把 repo 与 `C:\Users\kk\Downloads` 两个副本都同步成 1048576（`.bak-min20000` 留底）。
2. **样例把一次性参考图焊死在图里**：v5/v6 的四个 `LoadImage` 指向
   `Qwen_four_view__00005/00013/00014.png` 与 `image_sensenova_u16_t2i_00001_.png`，
   这些文件**现在不在 `D:\input`**（目录里只剩 00030/00042/00054/00056/00066/00069/00072/00077，
   全是 2048×1280）。直接投 `/prompt` 的报错是 `Invalid image file` ×4 ——
   样例在**本机上已经跑不起来**，更别提交付给别人。本轮先用现存同规格图替位跑对照，
   「开工检查里加一条参考图存在性核对」记作待办。

⇒ 另记一条**判据级别的实测**：`min_tokens` 与序列长度是硬碰硬的比较
  （`SparseAttnPatch.dense_reason`：`tokens < min_tokens` 才留 dense）。本机一段
  38889 tokens，所以 20000 这个"看着很大"的值**拦不住**任何东西；要当 dense 对照
  就得比整条序列还大（1048576 = 该控件上限）。

### 四之九 · 授权实测（17:00 起）：三趟单段对照，以及「第几个 job」这个混杂怎么塌掉的

用户授权「启动 comfyui 测试」后，用重启好的后端（16:48:31 手动起；命令行是从崩溃前那个进程的
`Win32_Process.CommandLine` 抄的，逐字一致 —— 含 `--disable-comfy-compiler
--disable-async-offload --disable-cuda-malloc --vram-headroom 1 --cuda-device 0`，
`NUM_STREAMS=0`）连投三趟单段对照（A = dense；B = 同进程第二趟的 sparse；C = **新进程第一趟**的 sparse）。参考图用的是**替位图**（见「四之八」第 2 条），所以两趟都**只能回答
采样层的问题，不能判拼缝与声音质量**。

**Run A · dense 对照**（`07a5bc92`，16:57:57 → 17:06:28，**510 s，status success**）：

* `min_tokens=1048576` → 日志 `BlockSparseAttention: dense (43075 tokens):
  43075 tokens < min_tokens 1048576`，`sparse producer path` **整趟 0 次**；
* 进度条**只有一条** `100%|██████████| 6/6 [05:01<00:00, 50.30s/it]`（同一条渲染两次，
  不是两趟各 5 分钟）⇒ 一采 6 步跑完；`illegal memory access` / `hostbuf` / `cusolver` /
  `!!! Exception` **全 0**；
* 之后解码、音频都出来了：`audio latent: … absmax 2.334，31360 个元素`、
  `MiniMaxH3VideoVAE … 2677MB Staged`、`seg_01.mp4` 12,725,884 B @17:05:23。
  ⇒ **本机今天第一次看到一段 H3 采样走完 6/6 并解出音频**（此前四趟都死在半路）。

⚠ 但 Run A 有一处我自己没料到的副作用，必须写清：`run_segments=1` 只重刷第 1 段，
节点**照旧把盘上现存的 seg_02–05 拼成 v1.mp4** 并覆盖了 12-20 23:32 那份成片。
已把混合品改名 `v1/dense-control-1705/v1.MIXED-ident-do-not-use.mp4`，原 v1.mp4
（11,836,709 B / 12-20 23:32）**已复位**。⇒ 因此这一趟日志里的接缝体检
（第 2 缝 `no_anchor` 拿到 0 帧、第 3/4 缝 `jump`、第 5 缝 `stutter`）**不是拼缝质量证据** ——
它跨的是新旧素材，且第 1 段换了参考图。

**Run B · sparse 配对**（`424396b4`，17:08:17，同一进程里的**第二个** job）：
与 Run A 只差 `min_tokens=20000`（< 43075 ⇒ 稀疏该上场）。结果崩在
**`0/6 [00:28]`，第 1 步都没走完**，报错帧是
`nodes_sparse_attention.py:101 dense_reason → sigma = float(sigmas[0])`，
而崩溃前本包只打过一条 `dense (43075 tokens): sigma 1 outside the start/end window`、
**一条 `sparse producer path` 都没有**。

⇒ **这一趟不能给稀疏定罪**：第 1 步（sigma=1）本来就被核心留在 dense 窗口里，
`sparse` 那次 kernel 还没跑过；`dense_reason` 只是 sticky error 撞上的第一个同步点。
⇒ 它与 15:24 / 16:23（稀疏**真的上场**、死在 3/6）也不同形状。
⇒ 诚实的结论是：今天的新事实只有「**重启后的第一个 job 跑完了 6/6**」这一条，
而 Run A 与 Run B 之间**同时**差了 `min_tokens` 与「第几个 job」两个变量 ——
配对对照没做成。于是补 Run C。

**★ 但「第几个 job」这个混杂因素，查完 Desktop 自己的日志就塌了。**
`%APPDATA%\Comfy Desktop\logs\app.log*` 每趟后端启动会打 12 条 `startup step start`，
把今天的启动时刻与崩溃台账对上：

| 后端启动 | 本进程第一个 job 的结局 |
|---|---|
| 11:56:47 | 11:59 崩（Krea2 采样 5/8） |
| 12:00:10 | 12:01 崩（TE 前向） |
| 12:43:01 | 12:44 崩 |
| 14:24:17 | 14:28 崩（参考图 VAE） |
| 14:49:35 | 14:52 崩（spark 分组 kernel） |
| 15:21:14 | 15:24 崩（3/6 步，sol-attn 上场） |
| 15:30:31 | 15:30 崩 |
| 15:53:51 / 15:54:46 | 15:54 崩（参考图 VAE） |
| 16:19:10 | 16:23 崩（3/6 步，sol-attn 上场） |
| 16:48:31（我手动起的，命令行逐字相同） | **17:06 Run A：dense 跑完 6/6** —— 同为首个**执行**的 job（16:5x 那次提交卡在校验：`Invalid image file` ×4，没进 GPU）；同进程**第 2 个** job 17:08 崩 |
| 17:10:42（我手动起，Run C） | **785 s 整趟成功**（sparse 上场并跑完 6/6） |
| 17:29:xx（我手动起，Run D） | 17:31 崩 —— 一采末尾（步时行记 6 次调用、进度条停在 `5/6`）死在 aimdo hostbuf 站点，字面是 `an illegal instruction`（见「四之九之二」） |

⇒ **上表十次崩溃（非法访存七次 + spark cusolver 两次 + 17:31 的非法指令一次）每一次都落在"刚起来的后端接的第一个
job"里**（★ 这条 17:08 之后**不再成立**：见下面 Run B 的补记，它是 16:48 那个进程里的**第二个**
job；17:31 那趟也是新进程的第一个 job）。所以"跑得完是因为它是第一个 job"这个替代解释站不住：15:24 / 16:23 同样是第一个
job，同样死了。
⇒ Run A（dense，第一个 job）跑完 vs 这两趟（sparse，第一个 job）死在 3/6 ——
`min_tokens` 与参考图两处仍不同，所以还是**相关**而非因果，但**唯一没被排除的开关就剩稀疏这一路**
（Run C 专门钉它）。

**Run C · 干净配对**（`0230249b`，17:10:47，**全新进程的第一个 job**、`min_tokens=20000`）：
这是把「第几个 job」钉住、只留稀疏开关的那一刀。判读口径写死在这里 ——

* 崩在 2~3 步且日志出现 `sparse producer path` ⇒ Run A 的"第一个 job 才活得下来"被推翻，
  稀疏升为配对证据下的首要嫌疑，**日常档用 v6（dense）**；
* 6/6 跑完 ⇒ 稀疏洗清，`min_tokens` 与成败无关，**下一个单变量是
  `ModelAttentionBackend`（当前 = comfy kitchen attention，即 INT8 量化注意力，
  它同时也是「生成劣化」那颗旋钮）**，而 v6 不该当交付档。

★ **实测落在第二条上**（17:16）：日志里 `BlockSparseAttention: sparse producer path:
43075 tokens, sinks (0, 198)/(181, 198)` 打过一次，进度条 `100%|…| 6/6 [05:21<00:00]`，
`illegal memory access` / `!!! Exception` / `hostbuf` **全 0**，音频 latent 这次量到
`absmax 2.140`（Run A 是 2.334 —— 确实是另一份数据，不是复读）。

⇒ **稀疏洗清**：dense 与 sparse 在"各自进程第一个 job"上**都跑完了 6/6**。
⇒ **v6 不是止血档**：它排除的是「稀疏 vs dense」这条假设，不是崩溃本身。15:24 / 16:23
死在 3/6 这件事**目前没有被解释**，剩下没对上的差异只有两处：
① 参考图内容与序列长度（**38889 vs 43075 tokens**）—— 这一条只能拿用户自己那批图复现，
替位图已经把身份换了；② 进程由谁起（Desktop 托管 vs 我这条命令行）—— 参数逐字相同。
⇒ 下一刀应该切 ①，不是继续切开关。非法访存那一档的文案已按此改写（不再把"关掉稀疏"
当成待做的对照，改为点名 `ModelAttentionBackend` 与 `CUDA_LAUNCH_BLOCKING`），
★ 而 `ModelAttentionBackend` 这一颗在 17:31 也**已经落过刀**（结论见「四之九之二」：
没提速、没跑完、没 OOM ⇒ 不再是待做的对照），文案里同样不再把它写成待做的动作，
并由 `test_8_illegal_access_reports_the_dense_control_as_excluded` 钉住。

★ 顺带**活体验证**了「四之九之四」：Run C 的日志里 `audio latent` 只有 **1 行**
（Run A 是 2 行）—— 这一趟的进程起于改动之后，二采没跑就不再谎报第二次测量。
而"本进程第 N 次执行"那行当时**还没在本机出现过**：Run C 的进程起于 17:10:42，
早于改 `director.py`（17:13），要下一趟才看得到 —— 别把它读成已验证。
★ **17:29:41 已补上验证**：新起的后端（Run D，`comfyui-manual-1742attn.log` —— 文件名是估时，
实际起于 17:29）第一个 job 就打出
`开工检查：本进程第 1 次执行（pid 5680，包在 17:29:41 第一次看到这个进程）`，
逐字与 `test_start_warnings_include_canvas_and_reach_the_log` 期望的形状一致。

**★ 收尾（17:19~17:24）：Run C 的终局，以及三次跑到底配不配对得上。**

日志把 `0230249b` 这一趟走完到了底：`6/6 [05:21]` 之后是拼接、四条缝的差值行、
`join audio: 5/5 segment(s) from WAV sidecar`、`seam weld on 4 join(s)`，
`seg_01.mp4` 落盘 17:18:19、`v1.mp4` 重写 17:19:27 ⇒ **整趟成功，785 秒**
（Run A 的 dense 那趟 510 秒）。n=1 每档，**这两个数只描述那一次，不是速度结论**
—— 稀疏没有带来可见的提速，这一点和「四之八」里"省下的是显存搬运不是时间"的口径一致。

**两档的读数并排看**（同一种子、同一批替位图、同一条 repairing 路径，只差 `min_tokens`）：

| 读数 | Run A `min_tokens=1048576`（每步 dense） | Run C `min_tokens=20000`（稀疏上场） |
|---|---|---|
| 采样 6 步墙钟 | `6/6 [05:01]` | `6/6 [05:21]` |
| 整趟 | 510 s，成功 | 785 s，成功 |
| 音频 latent absmax | 2.334 | **2.140** |
| Laplacian 锐度 p5 / p95 | 59.5 / 532.8（**9.0×**） | 103.9 / 319.7（**3.1×**，包当场报了"层次偏平"） |
| 第 2 缝差值（唯一碰新段的那条） | 0.2037 | 0.1984 |
| 第 3 / 4 / 5 缝差值 | 0.2016 / 0.0984 / 0.2012 | **逐字相同** |

⇒ **①这条缝差值指标是确定性的**：没被重渲的三段，三条缝的读数在两个进程里一模一样，
只有真正换了素材的第 2 缝动了 ⇒ 以后判拼缝可以拿它做隔离，不用靠肉眼。
⇒ **②稀疏这一档不是"画质中性"开关**：同一颗种子、同一条路径，锐度分布从 9.0× 掉到 3.1×、
音频 latent 幅度从 2.334 变到 2.140。★ 但这两行**只是 n=1 的相关**，我**没做同配置复跑**，
所以排不掉 LCM 6 步本身的混沌与 GPU 原子操作的抖动 —— 要说"sparse 让画面变平"，
得先拿同一档配置再跑一趟把噪声底量出来。
⇒ 合起来的取舍口径变了：崩溃这边稀疏**没被定罪**，画质这边稀疏**有嫌疑** ⇒
**日常档按画质定，不按"能不能止血"定**；要定画质这一条，下一趟该做的是
**同配置重复一次**（拿到噪声底），而不是继续换开关。

拿日志逐行对过之后，这三次跑**比我当初以为的更配**：三趟打的都是同一行
`repairing segment 1 of 'v1' (ending pinned) (seed 349836402982245)`，同一颗种子、
同一条 repairing 路径、同样 43075 tokens、同样 `ref_multiview=replace`，
**只差 `min_tokens`（A=1048576 / B、C=20000）与「是不是新进程的第一个 job」**。
而 B 死、C 活 ⇒ 这两个变量里真正起作用的是后者，可 A 也是第一个 job ——
于是三趟合起来只能说：**在这台机器上 `min_tokens` 取哪一头都能跑完，也都能死**。

另外两条只能记成"当时看到的样子"：

* **17:08 那份崩溃报告里的文案是旧的** —— 它还在说"崩过七趟"、还推荐"把稀疏整个关掉再跑"、
  还说那是"唯一没排除的变量"。因为起后端的进程 16:48 就 import 了 `engine.py`，
  我 17:1x 的改写没进那一趟。★ 新文案要**重启后端之后**的崩溃才会打出来；
  翻旧报告时别按新逻辑读它。
* Run C 里**首帧残留核对仍然报警**（`第 0--7 帧与 <Picture 5> 接近`，灰度差 0.93）——
  这一趟 `ref_multiview` 已经是 `replace`。但替位图本身就带拼贴性质，
  所以这条**不能**读成"replace 修不掉首帧残留"，只能读成"这条告警在 replace 下也会响"。
  要判它得回到用户自己那批参考图。

产物已经收拾干净（详见 `D:\output\...\v1\ARCHIVE-NOTE-1221.txt`）：
两次控制实验的输出各自进 `dense-control-1705/`、`sparse-control-1716/`，
两趟混身份拼出来的 `v1.MIXED-ident-do-not-use.mp4` 都标了别用；
`v1/seg_01.mp4|.wav` 换回 12-20 夜里那份原件，`v1/v1.mp4` 从 ComfyUI 另存的编号副本
`D:\output\video\h3_continuous_00001_.mp4`（12-20 23:32）复制回来 ——
`ffmpeg` 探得它与今天两次拼接产物**时长同为 48.38s**，但字节数与就地原件不同（另一次 mux），
就地那份 11,836,709 字节的原件已在两次重写中丢失，这条记在这儿，不含糊。
恢复用的编号副本也另存了一份到会话目录（`logs\v1.1220-twin-backup.mp4`），
下一次单段控制实验前先按这条口径备份，别再靠 `output\video` 的副本找回。

### 四之九之二 · Run D：把最后一颗没排除的旋钮切下去（`ModelAttentionBackend`）

Run C 洗清稀疏之后，非法访存那一档点名剩下的唯一没测过的变量就是这颗：
`ModelAttentionBackend.attention` 当前是 ``comfy kitchen attention``，核心 `object_info` 里
它的 tooltip 原文是 *"The dense attention backend. Comfy Kitchen attention uses quantized
INT8 attention"*，控件 `default` 是 ``pytorch attention`` ⇒ 这一颗**同时**是「生成劣化」的
嫌疑旋钮（INT8 量化注意力）与崩溃归因的最后一个开关。

配对做法：`logs/submit_attn_seg1.py` 把 Run C 的载荷**逐字**复制（同 4 张替位图、同
`min_tokens=20000`、同 `ref_multiview=replace`、同 `run_segments=1`、同一颗种子），
只把 `attention` 改成 ``pytorch attention``（落盘 `v6c-pytorch-attn-seg1.api.json`，
提交时 `node_errors: {}`）。判读口径也先写死：

* **跑完** ⇒ 拿到同种子同参考图的第二组 QC 读数（层次 IQR / Laplacian 锐度 / 音频 absmax /
  逐缝差值），「生成劣化 = INT8 注意力」这条第一次有本机数字可比；
* **OOM** ⇒ 8GB 上 INT8 注意力是必需品而不是可省的旋钮，工作流该继续带着它，
  这条也顺手把「为什么样例工作流默认 kitchen」写清楚。

**★ 17:31 实测结果：两条口径都没命中。** 既没跑完，也不是 OOM —— 崩在半路，
站点还是那个 aimdo 的 `hostbuf_file_reader_read failed`（`comfyui-manual-1742attn.log`，
`prompt_id 0c8dfd17…`，与 14:28 / 16:23 同形）。逐字对过日志之后的读数是：

| 读数 | Run A kitchen（dense） | Run C kitchen（sparse 上场） | Run D pytorch（sparse 上场） |
|---|---|---|---|
| 步时行「一采」最快 / 中位 / 最慢 | 49.3 / 50.3 / 53.0 s | 47.0 / 49.2 / 65.3 s | **3.4 / 49.6 / 98.1 s** |
| 一采累计 | 5.1 分钟 | 5.1 分钟 | **5.1 分钟** |
| 进度条最后一格 | `6/6 [05:01]` | `6/6 [05:21]` | `5/6 [04:32]`，**`6/6` 那格没出现** |
| 结局 | 整趟 510 s 成功 | 整趟 785 s 成功 | **未跑完**，`an illegal instruction` |

★ 这两行**对不齐，我没解释掉**，照实记在这儿：包的步时行数到 **6 次去噪调用**，
而进度条停在 `5/6` —— Run C 用同样的重定向方式**打出过** `6/6`，所以不能推成"日志刷新丢了"。
能确定的只有：崩点紧接一采末尾，且在 `audio latent` 体检**之前**（这一档一趟未打，
Run A／C 都在这里打了行）。⇒ 因此下面那句"一采跑满"是按步时行说的，不是按进度条说的。

⇒ ①**这颗旋钮没有把总时长拉长**：三趟的一采累计都记 5.1 分钟，中位 49.6 / 49.2 / 50.3
基本持平；差别只在**步型**——第一格 98.1 s 对 kitchen 的 51.65 s，被后面几步更快的
补回来了（这趟还有一步只 3.4 s）。
⇒ ②★ **这条是我自己先读错的**：`engine.py` 的第一版文案写的是「死在第 2 步、
慢了近一倍」，那是只看了进度条**第一格**就下的结论，包自己打的「步时 一采」行一查就不成立。
文案与 hostbuf 那一档的形状段都已按上表改写，并由 `test_8` 新增的
`assertNotIn("慢了近一倍")` / `assertNotIn("死在第 2 步")` / `assertIn("5.1 分钟")` 钉住 ——
**错的读数比没有读数更贵**，因为它会把人支去做一个已经有答案的实验。
⇒ ③QC 读数**一个都没拿到**：这一趟没走到保存，`v1/seg_01.mp4` 的 md5 仍是 Run A 那份
（`4a09fc26…`，与 `dense-control-1705/seg_01.replaced.mp4` 逐字节相同），
`seg_01.tail.*` 仍是 12-20 22:46，`v1.mp4` 仍是恢复回来的那份 12-20 编号副本
（`f3e8fb9f…`，与会话目录的 `logs\v1.1220-twin-backup.mp4` 相同）⇒
「INT8 注意力 = 生成劣化」这条**到现在仍然没有本机数字**，不能拿今天任何一趟替位图
的运行去判它。

⇒ **取舍**：`comfy kitchen attention` 继续留着，理由**不是**它被证明更好，而是换到
`pytorch attention` 这一趟**没换来任何可观测收益**（n=1：没提速、没跑完、没 OOM），
它既没被定罪也没洗清 ⇒ 这颗旋钮**不再是待做的对照**。剩下没对上的差异还是那一条：
**参考图内容与序列长度**（出事的 38889 tokens / 跑通的 43075 tokens），
而那只能拿用户自己那批图复现 —— 那批图现在不在 `D:\input`（见「四之九之三」）。

顺带一条：**aimdo 那一档诊断第二次在真崩溃里响起**（第一次 16:23），所以文案里的
计数已改成「本机两回」；开工检查那行「本进程第 N 次执行」也在这趟真打出来了（见上）。
★ 但 17:31 那份报告里印的还是**改写前**的措辞（它写着"这是本机今天**第一次**看到"）——
后端 17:29 就 import 了 `engine.py`，我 17:3x 的改动进不了那一趟。和 17:08 那份同理：
**翻崩溃报告时先对时间戳，别按新逻辑读旧报告**。

★ **「同配置复跑拿噪声底」这一趟我核过输入状态，决定先不跑**：它看着干净（载荷能逐字复用
`logs/v6b-sparse-seg1.api.json`，种子也确实还钉在 `349836402982245`），但**会话的磁盘状态
已经不是 Run C 那趟的输入**了 —— `seg_01.mp4|.wav` 被我换回 Run A 那份（md5 `4a09fc26…`）、
`v1.mp4` 换回 12-20 的另一次 mux（`f3e8fb9f…`），而 `manifest.json` 还是 Run C 17:18 写的。
⇒ 拿它测出来的是"换了输入锚的同配置"，不是噪声底，**读不出能归因给稀疏的东西**。
要拿噪声底，得先把会话状态摆回某一趟的起点（或干脆用用户自己那批参考图重开一个会话）——
这条记在这儿，别让它被误读成"我已经测过重复性了"。


### 四之九之三 · 把这次踩的坑变成检查：`check_workflow.py` 现在会查参考图还在不在

`tools/check_workflow.py` 新增第 5 项 `missing_image_problems()`：扫图里每个
`LoadImage` / `LoadImageMask` 的 `image` 值（**优先读 `widgets_values_named`，
两份副本不一致时直接报出来**），到输入目录里逐个 `isfile`。目录取
`--input` > `COMFY_INPUT_DIR` > `<ComfyUI 根>/input`；**取不到目录就说"没核对"**，
不静默通过（本机 Desktop 是 `--input-directory D:\input` 起的，默认推导会查错地方）。
当场对本机两个样例生效：

```
== h3_director_integrated_fast_quality_optimized_v6_dense_only.json
   ! 节点 731 的参考图 ``Qwen_four_view__00014.png`` **不在输入目录** ``D:\input`` 里 …
   ! 节点 732 / 734 / 733 同（00013 / 00005 / image_sensenova_u16_t2i_00001_）
8 problem(s)
```

⇒ 「四之八」第 2 条那条待办就此落地：样例焊死一次性文件名这件事，**开工前一条命令就能查出来**，
不用等 `/prompt` 在校验阶段吐 `Invalid image file` ×4。

### 四之九之四 · 日志里那条「二采后音频 latent 正常」是同一次测量

Run A 的日志出现两行音频体检，数字**逐字相同**：

```
audio latent: 一采后音频 latent 正常：absmax 2.334，31360 个元素，无越界（阈值 8）…
audio latent: 二采后音频 latent 正常：absmax 2.334，31360 个元素，无越界（阈值 8）…
```

根因不是巧合：这一趟 `refine` 是**关**的（日志里没有 `refine:` 行），
而 `refine_samples` 关闭时是 `return samples, ""` —— **同一个张量原样返回**。
所以第二行量的是第一行那份数据，却挂着"二采后"的标签。按本包口径这就是**写了没测过的事实**：
读者会以为一采与二采两道通道各自过了音频体检，而"声音劣化"这一项恰恰要靠这几行下判断。
⇒ 修法：在调用点抓 `pre_refine = samples`，二采那一行改成
`"" if samples is pre_refine else audio_latent_report(...)` —— **认张量身份，不认
`refine_note` 的措辞**（note 为空还包含"跑了但没有任何可报"的情形，措辞不可靠）。
一采那一行不动，所以"最早出现的音频读数"仍在。
⇒ 四例 AST 闸门钉住它（见「回归」），全部零 GPU。

### 四之九之五 · Desktop 后端上的三趟（17:52 / 17:53 / 18:02）：反例出现了

上面所有对照都跑在**本会话自己起的命令行后端**上（日志 `logs/comfyui-manual-*.log`，
**GBK 编码** —— 用 UTF-8 的 grep 抓中文行会一无所获，别再据此判"包没打印步时行"）。
这三趟是 Desktop 托管后端的，日志在 `C:\Users\kk\AppData\Roaming\Comfy Desktop\logs\app.log*`：
文件名是**轮出时间**，内容到下一轮为止（例：`…T09-28-27Z.log` 覆盖本机 16:19→17:28，
所以 16:23 那一趟在里面）。三趟都是用户那份 **5 段**工作流（`本次共 5 段`、
`segment 1: 294 frames (12.25s)`）、同一个 checkpoint
`minimax_h3_ref2va_pruned_int8_convrot.safetensors`、`unload_every=0`、`NUM_STREAMS=0`、
序列 **38885／38889 tokens**。

| 时刻 | 拆分 | 稀疏 | 结果 |
|---|---|---|---|
| 17:52（pid 16364） | **replace** | spark-attn | 死在**参考图条件化**，`0/6` 一步没采；最内层帧 `minimax/vae.py:676 _adaptive_encode → :745 tiled_encode → :649 _encode_moments → :108 → comfy/ops.py:704 _conv_forward` |
| 17:53（pid 25268） | **replace** | sol-attn | `producer path: 38889` 在 `1/6 [00:46, 46.12s/it]` 后打了一次；步时行「一采：2 次去噪调用，最快 21.9 / 中位 46.1 秒，累计 1.1 分钟；视频 token 30450」⇒ **第 3 步崩**，hostbuf 站点在**稀疏 producer 的 `qkv_proj` 搬运上** |
| 18:02（pid 20532） | **off** | spark-attn | 又死在**参考图条件化**（`0/6`），仍是 `minimax/vae.py` conv3d 那一族 |

★ **两条旧账被这三趟打掉**：

1. **「拆分换 replace 就过得了参考图条件化」——证伪一次**。这一站的计数从
   `off 3/3 死、replace 0/3 死` 变成 **`off 4/4 死、replace 1/10 死`**。拆开拼贴板在多数趟里
   把死亡点往后推了一步，但 17:52 带着 replace 仍死在这一站 ⇒ 这句话在 README、开工检查、
   诊断文案里都已改成"相关性 + 反例"，不再是"证据最强的单变量改动"（见「一」那节修订）。
2. **「hostbuf 站点在注意力之外」——17:53 直接反例**：那一趟的搬运调用发生在
   `nodes_sparse_attention.py:361 h3_sparse_attention → :85 sol_attn_chunked → comfy_kitchen
   sol_attn_chunked:3729 produce → :350 chunks` 里面，搬的是 `attn.qkv_proj`。
   ⇒ 能说的只有"失败点在**权重流式读取**，会被不同层的调用触发"。这一条**既不给稀疏定罪、
   也不给它洗清**（上下文一坏，谁先同步谁背锅）。

★ 顺带一条**必须写下来的混杂**：今天的样本里，「哪批参考图（38885／38889 对 43075）」、
「哪个后端进程（Desktop 托管 对 命令行自起）」、「单段 repairing 对 5 段整链」、
「谁按的 Queue」这四件事**从头到尾绑在一起，没有任何一趟把它们拆开**。所以
「38889 那批零跑通、43075 那批四趟两跑通」这条相关**不能读成"是参考图害的"**。
⇒ 最省的一刀是只动一样：**在 Desktop 那份 5 段工作流上，把四个 `LoadImage` 换成
`D:\input` 现成的 `Qwen_four_view__00054/00069/00056.png` + `Krea2_base_00097_.png`**
（就是 43075 那批、跑通过两趟的图；12-21 18:50 核对过这四张**都还在 `D:\input`**）。
还崩 ⇒ 与图无关，嫌疑落到 5 段链或后端进程；跑通 ⇒ 才轮到图。
⇒ 反向那一刀**不用等用户动手**（Desktop 里那份 5 段图是**未存盘的 UI 状态**，我读不到文件）：
脚本在会话目录 `logs/submit_fiveseg_runF.py`，逐字照抄 17:10 跑通过的 Run C
（同 43075 那批图、`min_tokens=20000`、`comfy kitchen attention`、命令行后端），
**只把 `run_segments` 从 1 改成 5**。崩 ⇒ 段数单独就够把死亡点带回来；过 ⇒ 段数洗清。
★ 截至 18:50 本机 **8188 没人监听**（18:02 崩完那个后端没起回来），所以这一趟**只是备好、尚未投**；
CUDA 是 sticky error，进程内不能重试，必须先重启后端再投。

### 四之九之六 · 包内 `workflows/` 在 17:51 被抹掉七份样例：救回来了，但过程里两处值得钉

**事实（只写盘上能查的）**：

* 17:51 前后包内 `workflows/` 少了一批样例 json（目录 mtime 就停在 17:51，与那次
  Desktop 后端重启同一分钟）。**为什么少**：本机没有能证明这件事的日志，
  `ComfyUI` 仓库也不跟踪 `custom_nodes/` 里的节点包（改完 `git status` 干净是常态），
  所以这里**不指认任何一方** —— 只记"少了"与"怎么补的"。
* 补法分两段，第一段**补错了基线**：先拿 Downloads 与 `D:\` 根目录的副本顶上，
  结果 `tests/test_v44_sparse_config.py` 报「2 条失败」——两条同一个根因，
  那份 `h3_director_unlimited_storyboard_w6a8_turbofusion8.json` 的
  `teacache_thresh` 是 **0.15**，而包内基线在 v31b 已按用户点头改成 **0.0**（§v31b 记着）。
  逐节点比下来两支的差异不止这一颗旋钮：**9:16 竖屏 + 非 mt 的 VAE + 稀疏节点没旁路**
  对包内的 **16:9 + `minimax_h3_mt_video_vae_int8_convrot.safetensors` + node 59 旁路**。
  那两份是**用户的工作副本**，不是包内样例。
* 第二段找对了：12-13 做过一次整包审计快照，里面这三份的 mtime 都是 **12-13 11:01**，
  与上文样例说明里写的"file mtime 2026-12-13"对得上 ⇒ 按字节换回来，
  `tests/test_v44_sparse_config.py` 全绿。换之前把 Downloads 支的副本留在
  `C:/Users/kk/Documents/Qoder/2026-12-21/f61907f6/logs/workflows-restore-1830/`（不是包内，别当交付物）。
* ★ **顺带查出一条会静默失效的守卫**：`tests/test_v44_sparse_config.py` 的桌面副本比对
  （第 ⑦ ⑧ 段，"存盘 ≠ 在跑"那条坑的守卫）写的是 `C:\Users\kk\Desktop\h3_director_quality_20step.json`，
  这个文件今天已经不在桌面上 ⇒ 脚本走 `SKIP 桌面副本不存在（换机器的正常情况）` 并**以 0 退出**，
  全量套件把它记成绿。也就是说"包内与桌面一致"这条今天**根本没比**。
  ⇒ 这不是测试写错（换机器就该 SKIP），但**读数时别把这条 SKIP 当成通过**；
  哪天要真比，得先把在跑的那份从 `/queue` 导出到那个路径。

### 四之六 · 顺带修的一处假读数（成本 token）

14:52 那份日志里本包自己的一条读数是**错的**：

* `成本 一采：本段视频 token 读数 1477280 超出锚点表实测上界（54549）8 倍以上` ——
  根因：采样器把 H3 的 AV latent **打包**成 `[B, 1, elems]` 再交给模型
  （`comfy/samplers.py:1300` `pack_latents`），并把每条流的原始形状挂在模型
  wrapper 上（`inner_model.latent_shapes`）；而 `costmodel.video_tokens` 认的是
  **未打包**的 `(B, C, T, H, W)`。读打包形状算出来的就是 elems/2 —— 本机
  **1477280**，而那一段（294 帧 / 800×448 / latent 28×50）的真实值是 **30450**。
  成本模块自己把这个数判成"不采信"，于是那一趟**整段没有成本估算**。
  现在 `stepclock._video_shape()` 先按 `latent_shapes` 拆回视频流再数 token
  （`comfy/samplers.py` 把形状挂在 wrapper 上，wrapper 就是 `apply_model.__self__`）。

⇒ 这一条本机已经**验到线上**：15:24 与 15:30 两趟的日志都打了
`成本 一采：本段视频 token 30450，在实测线性档（≤47000）`，与离线复算的 30450 一致。

### 五、这一轮**没有**改的两件事（原因比改动更重要）
1. **`drift_arrest`（默认 0.0）与 `stabilize`（默认 0.0）没动。** 它们的 tooltip 自己
   写了 0.3–0.5 / 0.7–1.0 才是有效区间，默认值等于没开 —— 但这两个键都进 `segment_key`，
   **改默认值会让所有既有会话全量重渲**。这是替用户决定要不要重渲，不该由一次升级做。
   要开就在面板上开。
2. **`REPLAY_EXIT_MASK` 的默认值没动。** 包里 2026-12-11 那轮 A/B 已经把「窗尾 0.80
   → 1.00 的控制权跳变」证伪过一次了（那记窗后的大 MAD 是剧本的切镜迟到，不是 mask
   的账）。本轮把它变成控件就是为了让**用户**去量，而不是再替用户猜一个数。

### 回归

新增 `tests/test_v71_seam_release_audio_qc.py`（**52 例**）：接缝端释放量的端点 / 单调 /
不越界 / 夹取；采样配方核对的三种开口与三种闭嘴 + 按**真实** LoRA metadata 认家族；
成片音轨体检的四项读数；CUDA 诊断的开口与闭嘴（含"非法访存那档必须点名
`min_tokens` 对照"、"cusolver 那档必须说清它只在 spark 分支可达"、**"栈里带
`_reference_conditioning` 时必须走『采样还没开始』那一档、且不得给稀疏定罪或洗清"、
"没有那一帧时必须留在采样档"、"`_exc_frame_markers` 无栈返回空集并沿 `__context__` 也能收"、
"aimdo 的 `hostbuf_file_reader_read failed` / `HostBuffer.truncate failed` **不得再沉默**、
且这一档要说清站点在注意力之外（不许串进 cusolver 的措辞）"、
"五个别名常量与 `_CUDA_FATAL_ALIASES` 元组必须逐字对齐"**）；
★ 17:31 新加三例钉「同族两种字面不能混报」：`an illegal instruction` 必须**开口**、
必须写成「CUDA 非法指令」而**不是**「非法访存」（报一条没出现过的 CUDA 错误名 = 谎报），
链上两种字面同时出现时以 `illegal memory access` 的措辞为准；外加两条**防我自己复读旧结论**的
断言（`assertNotIn("慢了近一倍")` / `assertNotIn("死在第 2 步")` / `assertIn("5.1 分钟")`，
见「四之九之二」）；
两个「参考图尺寸」控件的三支冲突判定；开工检查里那条「图里实际挂的稀疏方法」——
四种方法各自的名字、没挂节点时保持安静、spark 档带上两次复现的站点、v6 对照档自证
dense、**spark 档不得打假 `tau` 而要能打 `keep_percent=20`、sol 档反之**；
最后四例是 17:05 实测逼出来的**「二采后音频」假体检**（见「四之九之四」）：
标签顺序、守卫必须认**张量身份**而不是认 `refine_note` 的措辞、身份相同时取空串、
`pre_refine` 必须赋在 `refine_samples` **之前** —— 全部走 AST 读 engine.py，零 GPU。
AST harness 为此补了 `os` 依赖（`_exc_frame_markers` 用 `os.path.basename`），
并把两个 hostbuf 别名加进 `ENGINE_CONSTS` —— 少加一个就是 `NameError`，
而 `test_7` 那条"常量与元组对齐"正是为了在这种地方**先红给我看**。
`tests/test_v48_handoff_curve.py` 与 `tests/test_v31_canvas_ref_conflicts.py` 的
AST 抽取补上了新依赖（否则是 NameError 而不是断言失败）。
全量离线回归（本轮诊断与开工检查改完之后重跑）`合计 103：通过 102，失败 0，跳过 1`
（跳过的是 `test_v03_frontend.js`）。非法访存台账改写、`check_workflow` 补图检、`test_8` 换名
之后**又跑了一遍全量**，同一张成绩单：`合计 103：通过 102，失败 0，超时 0，可疑空跑 0，
泄漏 0，跳过 1`（落盘 17:22:39；文件名写的 1720 是我起任务时的估时，按落盘时间算）。
★ Run D 之后（把 `illegal instruction` 认进同一族、并改掉「慢了近一倍 / 死在第 2 步」
那两句误读）**第三次跑全量**：同一张成绩单 `合计 103：通过 102，失败 0，超时 0，
可疑空跑 0，泄漏 0，跳过 1`（`logs/run_all-1745.txt`，17:47 前落盘），
其中 `test_v71_seam_release_audio_qc.py` 从 50 例涨到 **52 例**、单独复跑也全绿。
收尾再对**动了文案的那两个文件**单独复跑
（`test_v71_seam_release_audio_qc.py` / `test_director_flow_v21.py`，加 `test_layering` /
`test_v39_doc_paths` / `test_version_contract`）全绿。
★ 但跑 `run_all.py` 时 **ComfyUI 根必须在 `PYTHONPATH` 里** —— runner 只把 `os.environ`
原样继承给子进程（`run_all.py:178` 只补了 `PYTHONIOENCODING` / `PYTHONUTF8`），
**不**替测试补这一项。漏了会得到 `合计 103：通过 94，失败 8` 的**假红**：8 个文件全红在
`import` 那一行（`comfy` / `comfy_extras` / `folder_paths`），断言一条没执行，
真实缺陷为零。本轮实测踩过一次，别把它读成回归退化。

### 顺带修的一处假话

`director._ref_size_conflict_note` 原来只有"导演节点=match"与"导演节点≠match"两支，
于是**数字预设**（512/768/1024/1536）也被当成了"导演节点不预缩"那一支 —— 而
`_ref_edge_limit` 对数字预设是**长边封顶**，它预缩了。告警因此把 1024 说成
"实际效果等同 max"，还建议"把「H3 链路设置」也改成 1024" —— 那个控件只有
match / max 两档，**照着改不了**。真实行为见「一之三」那张表。现在按三支写：
**数字预设 + 链路设置=max 是没有冲突的**（核心那一档是 2048 短边、只降不升），
不报；只有"数字预设 + 链路设置=match"才报，且说清要改成 max。

## v70 · ComfyUI v0.49.3 接口对齐（2026-12-21）

本机 12-21 连续三次（11:59 / 12:01 / 12:44）崩于 `CUDA error: an illegal memory access`，
三次都落在**模型前向**里，但**报的帧三样、模型两个**：11:59 是 Krea2 扩散模型采样
第 5/8 步（`comfy/ldm/krea2/model.py:219` 的注意力前向），12:01 与 12:44 是 H3 的
文本编码器前向（`comfy/text_encoders/llama.py:1169`）。

★ 那只是当天**上午**的三次。同一族到本机 18:03 已经**十二次**（11:59 / 12:01 / 12:44 /
14:28 / 15:24 / 15:54 / 16:23 / 17:08 / 17:31 / 17:52 / 17:53 / 18:02），逐趟台账在
上面 v71 那一节与 `engine._cuda_illegal_access_message()` 的文档串里 —— 下面这一段
按**当时**的认知写，别当成全天的结论。

结论只有一条是能确定的：

* **报错帧不是出错点** —— 它只是 sticky error 的第一个同步点。12:44 那次的报错帧
  是 TE 前向**已经返回之后** `sd1_clip.py:69` 的那次 D2H 拷贝；12:01 那次是
  `prefetch_queue_pop → pin_modules → sync_stream → wait_stream → record_event`；
  11:59 那次是 `prefetch_queue_pop → core()`。

**越界的确切位置目前没有定论**，本包不再给根因结论。三次跨两个模型、两种量化布局
（Krea2 是 fp8、H3 的 TE 是 nvfp4）、两种 `NUM_STREAMS`（2 与 0），旧版诊断把根因
点名成"DynamicVRAM 的异步权重搬运（`cast_modules_with_vbar`）"，那是照着 11:59/12:01
那两个报错帧猜的 —— 12:44 那一跑把异步搬运流整个关掉照样崩在同一个位置，把它证伪了。
同理也不推任何开关：`--disable-async-offload` 本机带着崩过、去掉也崩过；页面文件那条
本机实测从未成为瓶颈（提交额度全程富余）。唯一能把范围收窄的一步是
`CUDA_LAUNCH_BLOCKING=1` 跑一次。

本轮把包里停在老口径的几处对齐到新接口：

* **异步搬运流在段间真正收尾**：v0.49.3 新增 `comfy.model_management.reset_cast_buffers()`，
  一次同步所有 offload stream、清掉 aimdo 的 **16 GB** cast buffer 预留与跨段状态。
  本包原来的 `reclaim_ram()` 只做 pinned 释放 + unload，一次都没调它。现在给
  `reclaim_ram(reset_casts=True)` 加了开关，只在**已经决定整段重载**的两条路径
  （OOM 重试 / 主动清内存）里调 —— 默认关，`unload_every=0` 的速度设计不变。
  老核心没有这个函数时静默降级。
* **非法访存给可执行诊断，不盲目重试**：`torch.AcceleratorError` 虽是 `RuntimeError`
  子类，但 `_is_oom()` 的关键字不认 "illegal memory access"，原先直接重抛、进程以
  `Fatal Python error: Aborted` 收场。现在 `_cuda_illegal_access_message()` 命中这类
  签名就给出一条明确诊断，并且**不重试** —— CUDA 上下文已损坏（sticky），同进程
  重试只会再崩一次。诊断**只报观测到的事实**：崩在模型前向里、报错那一帧只是第一个
  同步点、越界位置没有定论；唯一给出的下一步是 `CUDA_LAUNCH_BLOCKING=1` 再跑一次把
  出错 kernel 钉死（崩在段首 30 秒内，一次就够）。
  旧版诊断里的"加 `--disable-async-offload`"、"检查页面文件"与"根因是
  `cast_modules_with_vbar`"三条全部删除：前两条本机都排除过，第三条被 12:44
  那一跑证伪。
* **预取门控不再撒谎**：`te_prefetch` 只把上游刻意关掉的 flag 打开，而 v0.49.x 的
  `make_prefetch_queue()` 第一道门是 `NUM_STREAMS == 0`。启动参数带
  `--disable-async-offload` 时队列根本不建，日志以前却说"已恢复 flag"。现在
  `h3/vram.py::prefetch_gate_state()` 读真实状态，shim 也会明说"这次 flag 不生效"。
  注意这**不是**"速度与稳定性的二选一"：本机带着 `--disable-async-offload`
  照样崩在同一类位置，所以去掉它换回预取速度并不等于回到稳定态 —— 只是把报错点
  从 TE 前向挪到 `prefetch_queue_pop`。
* **物理内存口径用上游的**：`free_ram_bytes()` 优先走 `comfy.system_memory.virtual_memory_available()`
  —— 它认 cgroup v1/v2 限额（容器里"物理内存还很多"是假的），缺 psutil 时退回
  本包原来的 `GlobalMemoryStatusEx` / `/proc/meminfo` 实现，不给整包加硬依赖。
* **没重复接稀疏注意力**：工作流里本来就有上游 `BlockSparseAttention` 节点
  （sol-attn / tau 1.0 / min_tokens 20000，按本机单层实测调过）。往 settings 节点
  里再加一组稀疏控件会重复打补丁并让 widget 顺序漂移，已撤回。上游新增的
  `text_and_audio` sink 口径（H3 专用）留在工作流里由用户自行 A/B。
* **保住上游白捡的优化**：上游 fb589eb5 把 H3 的 DiTBlock MLP 按 token 数拆两半降
  峰值显存。本包不覆盖 `DiTBlock.forward`，回归测试钉住这一点。

回归：`tests/test_v70_v49_compat.py`（13 例全绿）；`test_segment_key_golden` /
`test_node_contracts` / `test_api_contract` / `test_frontend_contract` /
`test_v44_sparse_config` 全绿 —— settings 的 schema 与控制顺序**逐字未动**。

## v31 · 「像蒙着一层玻璃」自查（2026-12-06）

用户拿 `seg_01.mp4` 提的判据是**观感**，本轮把它翻成可测的量再找根因；完整取证、
被我自己推翻的假设清单、以及"没做的对照实验"都记在
[`docs/selfcheck-2026-12-06-v31-玻璃感自查.md`](docs/selfcheck-2026-12-06-v31-玻璃感自查.md)。

* **不是色彩被洗掉**。同一口径（HSV 饱和）下成片 **124.2** 对 光照权威参考图 **124.0**；
  真正矮一档的是**上端动态**：亮度 p75 **84** 对 **127**、p99.9 **209** 对 **250**。
  ★ 我先前那句"饱和只有 20–39"是**跨域误标**——那是 YCbCr 色度偏移，不是饱和。
* **根因 ①：那一段只真跑了 5 步，日志却写"10 步"**。`res_multistep + 10 步 ·
  TeaCache 0.15` 实测 `真实 5 步 + 复用 5 步`（同批日志另一段 `真实 4 + 复用 6`）。
  **步数控件说的是 sigma 调度表长度，不是去噪预算** —— 而 20 步 @0.10 当天也只真跑
  9 步，所以"加步数不动阈值"等于再送一半出去。新增 `teacache.reuse_bound()` /
  `reuse_warning()`，事前 ⚠ 给"最多跳掉几步、最少真跑几步"，一采与精修每个 pass
  结束后再用**实测计数**响一次。顺带改了 `teacache_thresh` 的 tooltip（纯文案）：
  原文"0.1–0.2 是常用区间"正是把交付段推进 5 步有效去噪的那句话。
  ★ 没动 `_render_identity()`：它决定缓存段是否重渲。
* **根因 ②：v29 的多视图拆分在生产里一次都没生效**。三次运行日志全是
  「没检出可拆的拼贴」—— 那个 ×3.1 是原型脚本的数字。真实形状是：00005/00013
  **没有竖缝**（每列最低内容占比 0.050/0.083），00014 段宽不等（506/370/207/386）
  而旧实现"一格越界整张作废"。修完 `_merge_short_runs`（贪心并入邻居）+ 均匀网格
  兜底（白底 ≥30%、切点邻域 ≤列中位 ×0.4）后：**00013→2 格、00014→2 格、
  00005→0 格（只能手工裁）**，12 张实拍负例全 0 格。可实现增益按实测写 **×2**。
* **根因 ③：声明的光照权威是竖构图喂横画布**（1536×2720 → 960×544），match 按面积
  缩放后短边被压掉一半以上。预检文案原来一律猜"多半是横排多视图拼图"，方向正好
  说反 —— 改成**先看证据再说哪句**（切得出格 / 白底过线但切不出 / 是单张图）。
* **编码器已排除**：`dct_decimate=0` 无差异（0.685→0.689）；crf 10→6 亮度高频只从
  0.685 抬到 **0.737**；成片色度高频保留 **0.713** 是 8-bit 4:2:0 的**结构**损失。
  `chroma_qp_offset=-2` = 色度高频 **+4.5%** 换体积 **+7.5%**，要不要加由用户定。
  ★ 顺带纠正一条老注释：本 PyAV 构建里 libx264 **能**编 `yuv420p10le`（只是买不回
  色度高频）。10-bit / AV1 / NVENC 一律保持**用户可见的选择**，不做旁路。
* 回归：新增 `tests/test_v45_teacache_budget.py`（12 例）；`test_v27_quality`
  cross_axis 三档 + 桥接正例；`test_v43_av1_multiview` 补 washed 否决 / BRIDGED /
  SINGLE_BLOB；`test_director_flow_v21` 三处命名空间补 `teacache_mod` 桩。
  ★ 桩第一版**漏了 `_steps_of`**，全量套件把 NaN 重采那条打成 `AttributeError`
  —— 单跑 `test_v45` 是绿的，看不见这个红，所以"改完只跑新用例"不够。
  ★ `tests/run_all.py` 顺手修了一个**会掩蔽成绩单**的毛病：失败详情里带「⚠」时
  cp936 控制台的 `print` 抛 `UnicodeEncodeError`，runner 死在第一个红用例上，
  后面几十个文件的结果一行都看不见 —— 现在 stdout/stderr 走 `errors="replace"`。
* ★ `tests/test_v03_frontend.js` 在本机**跑不进套件**：便携版只带 Python，`node`
  不在 PATH，runner 把它记成 SKIP（不是通过）。本轮用 Qoder 自带的 node 运行时
  手动验了一次，**全绿**：
  `ELECTRON_RUN_AS_NODE=1 "C:/Users/kk/AppData/Local/Programs/Qoder/Qoder.exe" tests/test_v03_frontend.js`
  → `FAIL: 无 —— 前端静态断言全部通过`（v24.22.1）。要它自动进守卫，就给
  `run_all._node_bin()` 加这道 fallback（连带 spawn 时设 `ELECTRON_RUN_AS_NODE=1`）。
* ★ **已按建议改工作流**（用户点头后）：交付档
  `h3_director_quality_20step.json`
  与桌面副本的 node 9 `teacache_thresh` **0.1 → 0**；存盘 JSON 每个控件值有**两份拷贝**
  （`widgets_values` 按位置 + `widgets_values_named` 按名字，谁生效看浏览器设置），
  所以两份一起改，只改一份会被另一份顶回去。节点标题的"8步"是错标签（调度器 20 步）
  一并改掉；`tools/check_workflow.py` 全绿。粗筛档
  `h3_director_unlimited_storyboard_w6a8_turbofusion8.json` **保持 0.15** —— 一半画面
  靠复用撑起来对粗筛可以接受。实测代价（当天日志 + manifest）：294 帧一采
  7.3 分钟 → **约 16–23 分钟**；真正的时间杀手不是阈值而是换页（同一天出现过
  "每步约 1800 秒"），单段压在 300 帧以内比调阈值有效。
* ★ **还欠一次对照实验**：同种子 `10 步+0.15` 对 `20 步+0.03` 对 `20 步+关`。
  当时 GPU 在跑（`/queue running=1`），所以本轮的因果链是"配置 + 像素取证"，
  **渲染级 A/B 未做**，不拿它当已证实。

## v31b · 量化 10 步那份也优化（同日续）

用户接着要求把粗筛档
`h3_director_unlimited_storyboard_w6a8_turbofusion8.json`
也过一遍 —— 那份正是跑出"玻璃感"成片的配置。动手前先撞上一件更要紧的事。

* ★ **存盘 ≠ 在跑**。`GET /queue` 里正在渲染的图，底板是官方
  `minimax_h3_ref2va_pruned_int8_convrot.safetensors`、③-2 的 `strength_model = 1.0`；
  而 JSON 文件写的是 w6a8 TurboFusion 合并 + 强度 **0.0**。日志两行把差别钉死：
  `Model MiniMaxH3 prepared … 15240MB Staged. 0 patches attached`（w6a8，合并已内置）对
  `19995MB Staged. 208 patches attached`（int8 + LoRA 真吃进去了）。
  → **我原先的计划"摘掉 ③-3 把恒零 LoRA 旁路掉，省 1.82 GiB"在这张在跑的图上会把渲染做坏**：
  LoRA 只有在 w6a8 TurboFusion 底板上才冗余。改成**按 live 同步文件**，而不是按文件改 live。
* ★ **顺手发现我上一轮把交付档改错了**：上一轮"同步底板"时我把
  `h3_director_quality_20step.json` 的 ③-1 也换成了官方 int8 convrot —— 但那份**没有
  ③-2 LoRA 节点**（底板合并已内置 ref2va），单换底板等于把参考图控制整个丢掉。
  本轮已按桌面副本回滚成 `Sulphur3_…_w6a8_g32.safetensors`（`widgets_values` +
  `widgets_values_named` + `properties.models` 三处一起）。★ 这件事检查器当场看不见：
  ⑥ 那张"桌面 vs 包内不许漂"的表**不比对 UNETLoader**，而两副本一致性只看文件自洽 ——
  它绿着，我错着。
* 所以 `tests/test_v44_sparse_config.py` 加了**⑧段**：底板文件名逐字钉住（两份各有各的
  合法名）、**底板 ↔ LoRA 成对**（int8 必须强度 1.0 且 ③-3 吃 LoRA；w6a8 必须旁路）、
  桌面副本底板同名。四种错法都做了变异验证（误同步 int8 / 强度改 0 / ③-3 切 false /
  改名），全部会红；不改的那份保持绿。同时把①~⑦ 里过期的钉子倒了：`TEACACHE` 两份都改
  **0.0**、⑦ 段"turbo 仍按 h264 交付"改成"已统一 av1/ffv1，剩下的有意差异是 crf 14 对 12"、
  ⑦ 段"两份 teacache 都非 0"这条**整句作废**（它钉的正是我上一轮的错误判断）。
* 该文件实际改动（每处 `widgets_values` + `widgets_values_named` **两份一起**）：
  ③-1 底板 → int8 convrot（含 `properties.models` 的 name/url/directory）；③-2 强度
  0.0 → **1.0**；摘掉 link 76 让 ③-3 独立（从前 🎛 一个 bool **同时**切步数和 LoRA，
  所以"10 步"必然连带吃 LoRA，改不动）；⑤-9 `teacache_thresh` 0.15 → **0**；
  ⑦ 交付 `out_codec` h264 → **av1** 且 `seg_cache_codec` → **ffv1**（crf 14 不动）。
  刻意留着：`ref_multiview off`、`unload_every 0`、`width/height 0`（自动）、`ref_anchor ''`。
* 关阈值的花费用用户补的日志重算，比我上一轮的估法准：**真实前向是 4–5 步而不是恒定 5**
  （同一张图，294 帧那段 `真实 5 + 复用 5`，192 帧那段 `真实 4 + 复用 6`），采样墙钟
  `05:04 / 03:47 / 07:37`。10 步全真跑 ≈ ×2.0–2.5 → **每段 +3 到 +8 分钟**。但看整段耗时
  10.9 / 7.4 / 58.7 分钟：58.7 那个大头是 AV 解码 + QC 换页（心跳里进度卡 `10/10` 十几分钟、
  `vram_free` 181–845 MB），所以**短段相对涨幅最大**（+47% / +77%），长段只涨 10–14%。
  粗筛档要不要关，取决于你是在挑镜头还是在比清透度 —— 我把交付档和粗筛档都关了，
  因为这两份现在的分工是"画质天花板相同的两份"（同一个 merge 加载点，只差控件）。
* 备选（**没做**，留给用户按内存压力决定）：③-1 切回 w6a8 + ③-3 切 false →
  回到 `15240MB Staged. 0 patches`，约省 **−6.5 GiB 提交内存**（4.7 GB 底板差 + 1.82 GiB LoRA）。
  在这台 32 GB 机器上，换页才是时间杀手，所以这条比任何采样旋钮都可能更值钱。
* ★ **校验器加了一条规矩**：`check_workflow.zero_strength_loader_problems()` ——
  强度为 0 的 LoRA 若挂在**会被执行的分支**上就报，因为 `comfy/lora.py` 是
  `weight *= strength_model`、**没有 0 早退**，`safetensors` 那 1.82 GiB 映射照付。
  判定必须看 LazySwitch 落点：`switch` 有连线时**连线赢过控件值**（本图就是），
  源头只认 `BOOLConstant`/`PrimitiveBoolean`，认不出就记 `None` 按不执行处理 ——
  **宁可不报**：漏报只是少一句提示，误报会让人开始无视整个检查器。
  `tools/test_workflow_check.py` 补 10 例 + 一条"links 有空洞不许崩"。
* ★ 同一颗雷炸到两处：LiteGraph 断线时把 `links[i]` 写成 **`null` 而不缩短数组**
  （下标是 link id 的历史位置，别的线还要用）。`check_workflow.py` 建 `by_link` 表和
  `tests/test_v44_sparse_config.py` 的 `src_of()` 都直接 `l[0]` → `TypeError`。
  **空洞是合法常态，不是故障**；不挡这里，任何一张手工摘过线的图都进不了检查器。
* ★ **我自己踩的坑**（记下来，因为本包文档反复警告过同一件事）：改 node 700 时拿
  `widgets_values_named` 的**键序**算数组下标，把 `av1_preset` 和 `h264_gop` 覆盖了。
  H3Director 的数组里夹着 DOM 键 `h3_director_panels`，**键序 ≠ 槽序**；而且**已连线的
  控件不占槽**。回滚后改用 `load_schemas()` + `widget_slots()` 推导真槽位（21 与 26）。
  第一版 `check_workflow.py` 当场报 4 条不一致 —— 这个检查器第一次替我挡了我自己。
* **校验器的边界**（`check_workflow.py` 的注释引用了这一节）：① 两副本一致性只覆盖
  **包自己认得 schema 的节点**；别家包节点还原不出槽位序，已知盲区是 10 步图 node 59
  `BlockSparseAttention`（命名副本长期错位），改过别家包的控件后**手工对一遍两副本**，
  或像 `tests/test_v44_sparse_config.py` 那样从活的 schema 推导顺序再比对。
  ② `widgets_values` 末尾前端可能多留空串占位，数长度会数出"第 N+1 个控件"。
  ③ 检查器只看**文件自洽**，不看 live 与文件的漂移 —— 本轮底板差异正是它看不见的那类：
  文件本身全绿，只是过期。所以"这机器实际在跑什么"必须回 `GET /queue` + 日志的
  `patches attached` 计数去问，不能只读 JSON。

## v30 · 稀疏加速与 8 GB 显存下的效率（2026-12-06）

目标是"4070 Laptop 8 GB + 32 GB 内存"这条硬件线上把注意力这段榨干。全部数字是**本机
单层实测**（`tools/probe_sparse_attention.py`，合成数据 + 真实 token 长度），口径与
被推翻的结论一起记在
[`docs/selfcheck-2026-12-06-v30-稀疏加速与8GB效率.md`](docs/selfcheck-2026-12-06-v30-稀疏加速与8GB效率.md)。

* **一次单层注意力的耗时**（N=37,740，即 544×960 / 294 帧的段尾 latent；56 heads ×
  d128；两组独立跑，笔记本 GPU 会降频）：dense bf16 `1079 / 1087 ms`、
  dense int8 `377 / 374 ms`、sol-attn tau=1.0 `161 / 192 ms`。折算到 50 个 DiT 块 =
  **每步注意力 18.7 s（int8）对 53.9 s（bf16）**。**int8 是 2.85 倍，代价相对 L2 0.017**；
  sol-attn 再快 2.3 倍，但那是拿画质换的，见下两条。
* **`min_tokens` 从 12288 抬到 20000**：sol-attn 在 12k 上只有 **1.35 倍**（等于没赚），
  37.7k 上才有 2.3--2.7 倍。短段、精修、参考通道因此继续走 dense int8。
* **`tau` 从 1.3 降到 1.0**，并把 `verbose` 打开：核心在拿不到内核时**静默退回 dense**
  （`comfy_extras/nodes_sparse_attention.py:158/235`），不开 verbose 就没法把"没生效"
  和"生效了但没收益"区分开。
* ★ **推翻了自己上一轮的一句话**。我先前拿合成 q/k 量出"sol-attn 相对误差 0.72，
  画质不可接受"——那是**夹具的毛病**：iid 高斯 q/k 的 softmax 接近均匀，任何丢块都毁输出。
  换成 RMS 归一化 + 温度控制**局部性**之后（真实注意力是局部的），tau=1.0 的误差随
  局部性从 0.475 一路降到 0.058。可用判据：**Top-256 窗口质量占比 ≈ 55% 时，
  sol-attn 的误差与 int8 自身的误差同级**；低于这个占比才谈得上"额外损失"。
  真实层的占比**没有测**（需要挂 hook 跑一次 80 分钟的渲染），所以这条是方向而非结论。
* **head 组数停在 4**：1→4 让 int8 的瞬时峰值从 1808 MB 掉到 1548 MB（省 260 MB），
  耗时只差 0.6%；4→8→14 再省不出东西，反而更多 kernel 启动。
* 回归 `tests/test_v44_sparse_config.py`：稀疏控件顺序**从活的 schema 推导**
  （DynamicCombo 占两槽）再比对，链路顺序 LowVRAM → int8 → 稀疏 → settings 不可绕过，
  以及 `out_codec=av1` 必须配 `seg_cache_codec=ffv1`。
* ★ 还有更大的杠杆，**没动**：三份图加载的都是同一个 merge，其 safetensors 头里
  写着 `minimax_h3_ref2v_turbo_fusion_8step_v1.0@1.0` —— **8 步蒸馏已经烘进权重**，
  而 `BasicScheduler #8` 仍在跑 20 步。要拍板前先知道一件事：**TeaCache 早就在包里**
  （`marquee_director/teacache.py`，融自 Icyoung/ComfyUI-MiniMaxH3-TeaCache），
  两份出厂图的 `teacache_thresh` 分别是 **0.1 / 0.15 = 已经开着**，采样这段的 3× 已经
  付过了。所以"20 步"实际烧的真实 forward 远少于 20（第 27 轮日志：阈值 0.15 下
  10 步只做了 4 次真算）。★ 本段原来写的是"TeaCache 本机没装"——**错**：我 grep 了已安装
  包名，没 grep 包自己的 `marquee_director/teacache.py`。它进 `segment_key`，
  改阈值等于让既有会话全量重渲。
  收尾跑 `tests/run_all.py`：**74 个用例，73 通过、0 失败、0 泄漏、1 跳过**
  （跳过的仍是 `tests/test_v03_frontend.js`，需要浏览器环境）。

## v29 · AV1 交付 + 多视图参考注入（2026-12-06）

两个新开关都**默认关闭**，既有工作流的取图、缓存键、输出文件逐比特不变。测量口径
与失败项记在 [`docs/selfcheck-2026-12-06-v29-av1与多视图注入.md`](docs/selfcheck-2026-12-06-v29-av1与多视图注入.md)。

* **顺手修掉一条纯损失：喂帧给编码器时在向零截断**。`_encode_video` 原本把
  float 帧 `* 255` 之后直接 `.byte()`（向零取整），同一段真实素材、同一个编码器、
  只改这一行：x264 crf10 PSNR **39.73 → 41.30 dB**，SVT-AV1 crf14 **43.68 →
  44.34 dB**，体积不变。改成 `* 255 + 0.5).floor()`。动的是成片不是渲染 ——
  FFV1 边车不变，所以**不会触发重渲**，只有重新交付那一次重编（秒级）。
* **交付编码器可选 AV1**（H3Director 末尾「交付编码器」）。本机实测（PyAV 19.1 /
  libavcodec 63 / SVT-AV1 4.2，RTX 4070 Laptop）：同一次运行、同一批 49 帧 544×960
  真实素材，对着自己的 FFV1 无损边车量，两条路都走包内交付口径 ——
  AV1 10-bit crf14 = **1.17 MB / PSNR 44.34 dB**，x264 crf10 = **3.61 MB / 41.30 dB**，
  也就是**小 3.1 倍、高 3.0 dB**；两者都把色调量程保住了（IQR 47.6 vs 无损 47.7）。
  ★ 更早一版这里写的是「1.16 MB / 44.5 dB 对 x264 3.10 MB / 41.2 dB，小 2.7 倍」——
  那组 x264 数字来自一张手拼的参数表，`bf` 没钉住，解出来 33 个 B 帧，**不是本包的
  交付路径**（`bf=0` 贵 16% 体积、换 0.2 dB 与帧号↔PTS 的一一对应）。归因见自检文档
  §3.2。编码耗时是零头：294 帧 preset 6 用 3.7 秒，而单段渲染要 80 分钟。
  ★ AV1 走 MP4 封装，Chrome / Edge / VLC / mpv 直接放，**QuickTime 与旧版
  PowerPoint 放不了** —— 要交给苹果生态就留 h264。
  ★ 刻意不碰 `av1_nvenc`：它在这台机器上能编（3.6 MB / 26 Mbps / 0.3 秒），但默认
  码率失控，且任何不认识的私参都会让 `avcodec_open2` 直接返回 22 —— 一条只在
  特定驱动上稳的路不该变成用户的默认坑。
  ★ SVT 的 `svav1_params`（`tiling-ratio=0:enable-overlays=1`）实测**被静默忽略**
  （体积、PSNR、逐区间偏差全部逐位不变），所以没有做成控件。
* **多视图拼贴拆分**（「多视图拆分」= off / append / replace + 「参考 token 预算」）。
  病灶是量出来的：三张 2048×1088 的 Qwen 四视图拼贴，白底占 **47--52%**，整张走
  核心 `match`（逐张按生成面积缩放）后只剩 992×512，三格每格约 17 万像素 —— 脸
  不到一万像素。**先切格再送**：每格按自己的比例各拿一份面积预算，单视图有效像素
  按格数翻，代价每格约 +500 参考 token。
  ★ **第 31 轮订正收益口径**：这一段原来写「约 52 万像素/格 = ×3.1、+520 token」，
  那是**原型脚本**的数字；生产日志（2026-12-06 16:09 / 16:14 / 16:26）三次都是
  「多视图拆分=replace：没检出可拆的拼贴」—— 线上一次都没切开过。修好 `_merge_short_runs`
  （一格越界不再整张作废）并加上均匀网格兜底之后，三张真素材实测 **00013 → 2 格、
  00014 → 2 格、00005 → 0 格（只能手工裁）**，可实现的增益是 **×2**（12.7 万 →
  约 25 万像素/视图，token ≈ 473/格 对 整张 496）。★ 三张都能切时，追加视图的总像素
  会顶到出厂 `ref_view_budget=3000` —— 这个默认值现在才真的紧。
  ★ 这不需要把链路改成 `max` —— `max` 按 2048 短边算，整张拼贴反而涨到
  2.2 MP / 2176 token，更贵更糊。
  ★ 拆分会挪动 `<Picture N>`（核心按**接图顺序**编号，不是按槽号），所以节点
  同步改写提示词，且改写永远从 `prompt_raw` 重放 —— 修复路径过第二次不会展开两遍。
  编号按列表位置而非槽号，是因为"接 2、3 两槽"这种正常写法下槽号≠编号，按槽号
  改写就是把视图挂到别人的脸上。
  ★ 两条路径，先严后宽（第 31 轮加了第二条）：① 缝路径 —— 行列投影按**内容占比**
  取段（`REF_VIEW_COL_INK=0.08`，不是"这列有没有像素"，后者对 JPEG 噪声零抗性），
  每格每边 ≥256、宽高比 0.4--2.5、内容占比够；② 均分兜底 —— **两个轴都看不出任何
  缝**且白底占比 ≥30% 时，按长轴均分试 k=6..2，每个切点邻域必须是真空谷（≤列中位
  的 0.4 倍）。缝路径检出缝却判不合格是**否决**，不再兜底（否则会把擦掉一格的图切成
  半空柱 —— `tests/test_v43` 的 washed 负例就是这么抓到的）。
  实拍照片白底实测 0.0--0.7%（拼贴是 47--52%），进不了第二道门；12 张实拍负例全 0 格。
  检测失败退回不切，绝不拖垮渲染。
* **参考锚定强度**（「参考锚定强度」，留空 = 不动）。这是"强化参考注入"里唯一
  **零 token** 的一颗：核心有一条未公开但已接线的拨盘
  （`comfy/model_base.py:2282` → `comfy/ldm/minimax/model.py:570`），参考的 latent 行
  先做 `r = a*r + (1-a)*noise`，再被标成 timestep `a`。`a=1` → 参考当**事实**；调低 →
  参考退化成**草稿**，模型敢自己重画细节。默认留空是纪律：一旦写进 settings 它就是
  像素级参数（进 `segment_key`），无条件写入会让每个既有会话升级后全量重渲。
  ★ 本机**没做过 A/B 渲染对比**（一次对比 = 80 分钟），所以这里只报机制与方向，
  不报收益。
* **`validate_inputs` 的 CRF 上界随编码器变**：x264 仍是 0--51，AV1 放到 0--63
  （SVT-AV1 的真实值域）。写死 51 会把"把 AV1 推到接近无损"在排队阶段就判死。
* 回归：`tests/test_v43_av1_multiview.py`（编码流 / 参数表分路 / **喂帧取整方向** /
  空串容错 / schema 追加位置 / CRF 值域 / 拼贴检测六种误切场景 / 编号改写成对且不
  悬空 / off 与幂等 / 锚定强度真的写进 conditioning 且不填时一次都不写），外加
  `tests/test_segment_key.py` 的「填了才进缓存键、量化到 4 位」与
  `tests/test_segment_key_golden.py` 的 55 组金标准（证明默认路径逐字节没变）。
  本轮收尾跑 `tests/run_all.py`：**73 个用例，72 通过、0 失败、0 泄漏、1 跳过**
  （跳过的仍是 `tests/test_v03_frontend.js`，需要浏览器环境）。

## v27 · 监控看得见、画质查得清（2026-12-06）

现场是一条**正在跑**的工作流（节点 700，5 段，第 3 段 10:53 开采）。三个改动：

* **相位心跳带上「第几步 / 每步多久 / 还剩多久」**。`core_step_progress()` 早就能
  从核心的进度登记表读到 `(value, max)`，但它只喂文本日志，面板一个 step 字段都没有 ——
  8 GB 卡上一段采样 5 分钟、AV 解码 16 分钟，状态栏全程只有「本阶段 1000s」一个在涨的数，
  "在推进"和"卡死了"长得一模一样。现在状态栏写「采样 3/10 · 每步 12.4s · 剩余约 1m27s」，
  step 走到头改写「采样已完成 · AV 解码 / 质检中」。
  ★ **小马与轨道实线改由真实采样进度驱动**（以前是按马的位置反推的装饰，实线 90%
  时可能才第 2 步）；没有 step 的相位自动退回旧行为。
  ★ 速率用**两次心跳之间的增量**算，不是 `elapsed / step`（后者含编码/解码，会把 ETA 说快一倍）；
  拿不到 step 就**不说**，不补 0/0 的假进度条。新 `tools/monitor_live.py` 是同一套事件
  的命令行版本（`python tools/monitor_live.py 300`）。
* **画质：查出三处静默降质**。① 12-05 的提速把 20 步压到 10 步，同时把 TeaCache 阈值
  0.0 抬到 0.15 —— 日志实测 `真实 4 步 + 复用 6 步（共 10）`，也就是一个没蒸馏的模型
  只做了 4 次真实 forward。② 工作流里 `LoraLoaderModelOnly` 强度是 **0.0**，但
  `LazySwitch` 的 `switch=true` 选的是 **LoRA 那一支**（`on_true`），标题却写「模型直连」——
  1.8 GB LoRA 照样读、每个权重照样打一次乘 0 的补丁，在一台因提交额度崩过的机器上不是洁癖。
  已把 `switch` 改成 `false`（真直连），备份 `*.json.bak-20261206-lora`。
  ③ 三个节点标题与实际值不一致（写 8 步实跑 10 步），已对齐。
  ★ 步数档位（10 快 / 20 稳）是时间换画质的取舍，**没替你改**，改法见
  [`docs/selfcheck-2026-12-06-v27.md`](docs/selfcheck-2026-12-06-v27.md) §2.1。
* **声音：交付 AAC 从 128 提到 192 kbps**（`MARQUEE_AAC_KBPS`）。盘上实测
  `seg_01.mp4` 129012 bps / `seg_02.mp4` 128745 bps —— 视频 7.7 Mbps，音轨 129 kbps，
  32 kHz 立体声折合每样本每声道约 2 bit，齿音与低频冲击先在这里糊一层，而这是**有损终态**。
  只影响新编码的文件（编码器参数，不进 `segment_key`，不触发重渲）。
* **`tests/run_all.py` 自动切到 ComfyUI 自带解释器**：用系统 Python 跑会得到
  「合计 69：通过 29，失败 40」的**假红**（缺 torch/numpy），一个缺陷都没有。
  ★ 顺带把 `test_*.js` 收进套件 —— `test_v03_frontend.js` 因为一直没人跑，
  烂了两轮（还在按中文正则匹配「会话目录不存在」，而前端早换成 `SESSION_NOT_FOUND`）。
* **新增重写版工作流** `h3_director_quality_20step.json`（保留旧图不动）：
  20 步唯一调度、TeaCache 0.15→0.10、成片 CRF 14→10、段缓存 `ffv1`、
  `unload_every` 0→2、两个「参考图尺寸」统一为 match；删掉强度 0.0 的
  LoRA 与两条互指的 LazySwitch/BOOLConstant 死分支（34→30 节点）。
  两张图都过 `tools/check_workflow.py`（all clean）。
* 回归：**71 个用例全绿**（新增 `test_v41_progress_payload.py`，`test_h264_encoding`
  加 ③-b 码率档，`test_v03_frontend.js` 修好后首次入套）。像素链路一行未改；
  前端 UI/Apple 设计语言复核结论见
  [`docs/selfcheck-2026-12-06-v27.md`](docs/selfcheck-2026-12-06-v27.md) §4
  （令牌层 / Liquid Glass 四规则 / 无障碍三件套全部通过；浅色模式是**明确没做**的一项，附理由）。

## v25 · 让修复真的生效（2026-12-02 第二轮自查）

* **花屏为什么"修了还在"**：缓存键指纹的是**输入**（提示词、种子、参考图、画布、
  模型、渲染旋钮），没有一项描述"这一版解码/编码代码长什么样"。于是三路中值解码写好
  后续渲，旧代码烧出来的坏 `seg_NN.mp4` 照样按键命中。现在每条 manifest 记录携带
  **渲染代码身份**（`nodes._render_identity()`：解码路数 / tile 几何 / 共识门槛 /
  段 CRF / GOP / B 帧），命中前对一次账，不符就重渲那一段。
  ★ **旧记录没有这个字段 → 判为不可信**：下一次续渲会把旧段逐段重烧一次，此后自动
  维持一致。**不需要再删文件，也不需要再手动 bump `RENDER_PIPELINE_ID`。**
* **小画幅裸奔**：解码分派与补丁修复门以前查的是两个不同条件，480×640 这类画幅
  两边都不满足 —— 既没走多几何中值，也没跑补丁修复，而日志一切正常。现在两道门共用
  唯一判据 `engine._consensus_applies()`，并在解码后加一道像素级有限性检查
  （NaN 过 `clamp().byte()` 得到的是垃圾字节块，节点还报成功）。
* **修脸"跑了但脸没变"**：`face_rect` 以前假设脸在裁切框正中，而框原点被画面边界钳过
  （贴边的脸）→ 掩码最多偏半个画布落在背景上，贴回时真实那张脸一个字没改，质检只看
  贴回结果可读照样判通过。同时修掉自适应 denoise 的框格式误读（把 `(x,y,bw,bh)` 当
  `(x0,y0,x1,y1)`，导致**特写被重画成另一个人的脸**）与短段 fade 吃掉尾钉。
* **黑场凭空判出复现窗口**：纯色帧的 NCC 退路在去均值**之后**取亮度，`abs(0-0)` 恒等于
  1.0 = 完全一致，`find_replay_window` 会从最长候选直接命中并把真接缝错位。
* **一个环境变量笔误炸掉整包**：`MARQUEE_*` 全在模块顶层求值，`int("abc")` 在 import 期
  抛错 → ComfyUI 把整个节点包报成 import failed、所有节点从菜单消失。现在统一走
  `core/env.py` 的 `env_int` / `env_float`（告警 + 退回默认值 + 夹范围）。
* **参考素材编号会静默前移**：核心的 `<Picture N>` / `<Video k>` 编号来自**接进来的顺序**
  而不是面板口号（`comfy_extras/nodes_minimax_h3.py:313`），跳着接就会整体前移一号。
  现在空洞会出声（`nodes._reference_slots`）。参考视频与原声的配对改为**按槽号命名**，
  不再各压各的（以前"第 1 条视频没原声、第 2 条有"会让原声挂到第 1 条上）。
* **其余 8 条**（质检混合形状异常被吞、单段修复后下游仍吃旧尾锚、拼接侧 GOP 归一化
  不对称、母带 `normalize`/`pre_limit` 没按注释透传、PACK 头部写出 `00:60`、
  NaN 重采标记可能是假的、体检报告不记插件版本、一批路由缺跨站守卫）见
  [`docs/selfcheck-2026-12-02-v25.md`](docs/selfcheck-2026-12-02-v25.md)。
* 回归：新增 `tests/test_v25_fixes.py`（28 条，覆盖以上每一条），全套
  **34 个测试文件离线全绿**。11 条"把修复退回缺陷"的变异注入全部让对应用例变红。

## v0.1 · 版本重定基线 + 接缝连续性探针（2026-12-01）

* **版本号重新认定为 v0.1**：包版本号从 `2.3.0` 重置为 **`0.1.0`**，
  前端水印改为 `v0.1.0 h3-director`，面板标题栏显示 `v0.1`。
  版本号从此有**唯一真源** `marquee_director/version.py`，`pyproject.toml`
  与前端水印都必须与它一致，由 `tests/test_version_contract.py` 强制 ——
  以前版本号散在三处各写各的，改一处忘另一处，浏览器里看到的还是旧水印，
  很容易误判成"新包没生效"。
  ★ **磁盘契约版本不动**：`MANIFEST_VERSION` / `PACK_VERSION` / `RULE_VERSION`
  决定旧会话目录与旧导演包还能不能读，跟着包版本一起降会让历史素材全部失效。
* **接缝连续性探针**（新增 `marquee_director/continuity.py`）：
  现有的「接缝诊断」表只回答"接缝像素差比段内大多少倍"，**分不清两件本质
  不同的事** —— 刻意的硬切（跳变大是对的）与不受控的跳跃（跳变大是事故）。
  新探针补三件事：
  - **自动定位复现窗口**：我们的接缝不在下一段第一帧，而在**复现窗口末尾**
    （下一段开头本来就该逐帧复现上一段尾部）。用逐帧 NCC 对齐识别，
    匹配上"有损重编码后仍有 NCC ≥ 0.985 且亮度差 ≤ 0.05"。
  - **区分硬切与失控**：硬切**不是事故**，不该触发重渲。判据不再靠像素猜，
    而是**由规划告知**（`expected_replay`）—— 规划说有回放而画面里找不到，
    判定 `no_anchor`（锚定没生效，接缝必然硬跳，整条链却"看起来渲完了"）。
  - **静止复现检测**：复现窗口本身是静止画面时接缝读成卡顿，
    对应社区 `geiru_drop` 的场景。
* **候选自动择优**（`continuity.rank_candidates`）：同一段渲多份后，
  按「接缝连续性 0.55 / 冻结帧 0.25 / 人脸一致性 0.20」自动排序，
  接缝占大头 —— 接缝崩了整段就废了，人脸飘一点还能靠修脸救。
  只给建议，不自动改片：重渲是决策，该由导演台选段时触发。
* **社区方案再融合**（本轮 GitHub 调研）：`geiru/ComfyUI-Gong-Fan-H3-Director`、
  `Juh-ee/ComfyUI-H3-Guide`、`Heyll0-com/ComfyUI-H3-Camera-Control` 等
  5 个新仓库已核验，详见
  [`docs/selfcheck-2026-12-01-v0.1.md`](docs/selfcheck-2026-12-01-v0.1.md)。
* **历史数据清理**：清掉 242 个文件、释放 **538 MB**（输出目录里的渲染成果图
  与诊断图、`output/video` 成片、节点包的 `__pycache__`、旧日志、
  本节点的测试残留会话）。`input/`、`models/`、`workflows/`、`docs/`
  与所有源码**一个字节未动**，删除清单存档在
  `cleanup_manifest_2026-12-01.txt`。
* **又修了 5 个真故障**（累计 19 个）：`save_wav` 调用未定义函数、
  修脸质检没裁到人脸、修复分支不参与卸载计数、TeaCache 步数差 1 导致末步
  守卫失效、前端会话同步的过期响应抹掉新会话进度。
* 回归：`tests/test_version_contract.py`（6 条）、
  `tests/test_v03_teacache_steps.py`（8 条）、
  `tests/test_v03_continuity.py`（31 条）、`tests/test_v03_frontend.js`，
  以及全量 33 个 `tests/test_*.py` 脚本全绿。

> 上一轮的 14 个真故障修复见
> [`docs/selfcheck-2026-12-01-v23.md`](docs/selfcheck-2026-12-01-v23.md)。
> v0.1 的版本号重定基线**不改变**节点 ID、schema 控件顺序、会话目录布局与
> manifest 格式，既有工作流不需要重新接线。

## v22 · 编码抗花屏与节点校验（2026-11-29）

* **小方块花屏**：`VideoFromComponents.save_to` 用 libx264 默认值（keyint=250、
  bframes=3），8 秒段常常只有段首一个 IDR，拼接处的快运动/硬切靠 P/B 帧预测，
  参考帧跟不上就解出 16×16 宏块。段缓存与成片改走本包的 `_encode_h264`：
  默认每 24 帧一个 IDR、关 B 帧、显式 BT.709 / MPEG 颜色标记。不修改 ComfyUI
  核心文件（Desktop 更新会还原）。成片默认 CRF 从 14 降到 10。
* **新控件**：H3Director 末尾新增两个 advanced 控件「关键帧间隔（帧，0=默认）」
  与「允许 B 帧（关=抗花屏）」。它们是编码参数，**不进 `segment_key`**，改了不会
  让已渲好的段重渲。环境变量 `MARQUEE_H264_GOP` / `MARQUEE_H264_BFRAMES` /
  `MARQUEE_H264_PRESET` / `MARQUEE_JOIN_CRF` 可覆盖。
* **节点设计**：`H3 链路设置` 新增排队前校验（宽高必须是 32 倍数、画幅 1:4–4:1）；
  `H3 导演` 的 `validate_inputs` 原先恒返回 True，现在会检查 CRF / GOP / 镜头时长范围。
* **启动参数**（RTX 4070 Laptop 8 GB + DynamicVRAM）：在原有的
  `--enable-manager --force-upcast-attention --disable-comfy-compiler
  --disable-async-offload --disable-cuda-malloc --cpu-vae` 之后追加
  `--vram-headroom 0.3 --mmap-torch-files`，给桌面/浏览器留 0.3 GB 显存余量，
  并让 `.pt/.ckpt` 以 mmap 加载。原参数是为黑图/显存崩溃逐项加上的，全部保留。
* 回归测试：`tests/test_h264_encoding.py`（新增）、`tests/test_node_contracts.py`、
  `tests/test_director_flow_v21.py` 全部通过。

> 仍需注意：低于 5 秒的分镜在 H3 训练区间外，可能产生**模型生成层面**的小方块，
> 编码参数修不了那一种。`_plan_warnings` 会照旧告警；把分镜加长到 5 秒以上、画幅
> 用 960×544 才是根治。

## v21 · 可靠性整合与 Apple 项目总览（2026-11-28）

* **故障修复**：读档/导演包路径越界、自动清理丢失断点状态、缓存指纹漏检、
  硬切继承旧锚点、追加模式修错段、并发 Director 相位互相覆盖、体检误报核心节点缺失。
* **任务恢复**：新增 `GET /h3/status`，刷新页面后可重新挂载队列/运行状态；会话同步失败
  不再清空已有进度，排队失败会显示可执行错误。
* **Apple 风格重设计**：「总览」改为紧凑项目仪表盘，集中展示分镜、时长、画幅、参考图、
  渲染进度、下一步与本地/API 边界；准备、剧本、渲染、诊断按任务进入。
* **社区方案整合**：借鉴官方 MiniMax 节点的模式分层、状态归一化与输入校验，以及 Reddit
  工作流中的持久恢复、单镜重渲和前置诊断经验；不混入云端 API 密钥契约。
* **兼容性**：节点 ID、`/h3/*` 路由、`h3.director.progress` 事件和现有工作流保持兼容。
  翻译 Key 推荐通过 `H3_TRANSLATE_API_KEY` 环境变量提供。
  完整自查与社区取舍见 [`docs/selfcheck-2026-11-28-v21.md`](docs/selfcheck-2026-11-28-v21.md)。

> 直填的翻译 API Key 仍会随旧工作流 JSON 明文保存（ComfyUI 的控件机制决定）。
> v21 保留 `api_key_env` 的既有控件顺序并强化告警与默认值；分享工作流前请清空直填 Key，
  改用环境变量。未设置 `H3_TRANSLATE_API_KEY` 时仍兼容回退到旧的 `AGNES_API_KEY`。
  自动清理现在保留 `manifest.json` 与尾锚，牺牲少量中间文件换取可靠断点恢复。

## v20 · 体检与导演台导航（2026-11-28）

* **渲染前体检**：新增 `H3Preflight` 节点与 Director 面板的「诊断」页签，共用
  `GET /h3/preflight`。只读、不加载模型、不回传绝对路径或会话名；检查
  Python/ComfyUI 版本、官方 H3 核心节点、多帧 Guide 支持、模型文件、
  `39+51n` 双时钟网格、输出目录与编解码依赖。节点输出 `status` / `report` /
  `report_json`；改 `refresh_token` 才会重新体检（ComfyUI 会缓存输入未变的节点）。
* **Apple HIG 导航壳**：面板顶部新增 segmented control（总览 / 准备 / 剧本 /
  渲染 / 诊断）与体检状态胶囊。默认「总览」= v19 的一屏全展开，既有工作流
  行为不变；`←/→`、`Home/End` 可切换页签。v19 的 Liquid Glass 令牌层全部保留。
* **安全与契约修复**：`/h3/dump_refs` 的相对 URL、async 路由里的同步 `ffprobe`、
  读档节点的任意路径读取、`shots_json` 可选/必填自相矛盾、状态变更 POST 的
  跨站守卫、陈旧版本水印等均已修复。详见 [`docs/selfcheck-2026-11-28-v20.md`](docs/selfcheck-2026-11-28-v20.md)。

> 直填的翻译 API Key 仍会随工作流 JSON 明文保存（ComfyUI 的控件机制决定）。
> v20 会在服务端日志里明确提醒；分享工作流前请清空该字段，改用环境变量。

## 节点命名与产出目录（唯一对照表）

`node_id` 是工作流 JSON 里 `"type"` 的那个字符串，也是画布搜索、`/h3/*` 路由和
前端脚本用的同一个词；「节点名」是画布上看得见的标题。两者一一对应，**没有别名**
（2026-10-10 统一命名时删掉了旧 ID，旧工作流里的 `MinimaxH3SaveJson` /
`MinimaxH3LoadJson` 会被 `tools/check_workflow.py` 报出来并可用 `--fix` 改写）。

> 判定是**按图**的，不是按 ID：这两个 ID 同时也是已安装的
> `Comfyui-MinimaxH3-Ref2VA-Auto-Video` 的现役节点。图里还有本包任一在用的节点类型
> 才认作我们的旧图；一张都没有（比如那张 Ref2VA 看板流）就不报、`--fix` 也不动它。

| node_id | 菜单分组 | 节点名 | 产出目录（相对 ComfyUI 输出目录） |
| --- | --- | --- | --- |
| `H3ChainSettings` | `1 · 核心流程` | H3 链路设置（模型/采样器/画布/种子，内置低噪补步） | 不写盘 |
| `H3PromptPackParser` | `1 · 核心流程` | H3 分镜提示词 PACK（文本→分镜 JSON，支持自动存档） | 不写盘（勾「自动存档」写 `h3_continuous/<剧本名>_vN/storyboard.json`） |
| `H3Director` | `1 · 核心流程` | H3 导演（剧本/源视频 → 渲染 → 时间线 → 成片） | `h3_continuous/<剧本名>_vN/`；开「逐段导出」时另写 `h3_seg_export/<时间戳>/` |
| `H3Refine` | `2 · 画质与剧本增强` | H3 二采精修（二次采样 / 3D 潜空间放大） | 不写盘 |
| `H3FaceRefine` | `2 · 画质与剧本增强` | H3 脸部修复（逐帧检测重采贴回） | 不写盘 |
| `H3ScriptTranslate` | `2 · 画质与剧本增强` | H3 剧本英译（中文 → 英文单版） | 不写盘 |
| `H3StoryboardIO` | `3 · 独立工具` | H3 剧本读写（存档/读档合一） | `h3_continuous/<剧本名>_vN/storyboard.json` |
| `H3Export` | `3 · 独立工具` | H3 成片导出（拼接/编码/稳像/质检） | 同会话目录（可带 `.export-<后缀>.mp4`） |
| `H3RenderSegment` / `H3RepairSegment` | — | H3 渲染单段 / H3 修复单段 | **引擎类，不注册**；Director 直接调其 `execute()`，写回同一个会话目录 |

> **已精简至 8 个零重复现役节点（3 个分组，取消「旧版兼容」菜单）。**
> 此前冗余的 `H3StoryboardSave` / `H3StoryboardLoad` 已合并为 `H3StoryboardIO`；
> `H3SigmaRefine` 已内置进 `H3ChainSettings`（低噪补步）；
> `H3VideoShotSplit` 已收敛回 `H3Director`（源视频自动切分）；
> `H3Preflight` 已统一由前端「诊断」面板与 `/h3/preflight` 提供。
> 现行注册的 8 个节点：
>
> | 节点 | 作用 |
> | --- | --- |
> | `H3 链路设置` | 模型 / 采样器 / 画布 / 种子 / 会话名 / 剧本名 / 内置低噪补步 |
> | `H3 分镜提示词 PACK` | 分镜提示词 PACK → 分镜 JSON（可选自动存档） |
> | `H3 导演` | 剧本 / 源视频 → 分段渲染 → 时间线 → 成片 |
> | `H3 二采精修` | 二采精修 / 可选 3D 潜空间放大（可选外接） |
> | `H3 脸部修复` | 脸部修复（可选外接） |
> | `H3 剧本英译` | 剧本英译：中文剧本 → 英文单版（可选外接） |
> | `H3 剧本读写` | 分镜 JSON 存档 / 读档合一 |
> | `H3 成片导出` | 接 `H3Director.chain`，独立拼接/编码/稳像/质检/导出 |
>
> 三个可选外接（`H3 二采精修` / `H3 脸部修复` / `H3 剧本英译`）都不接就
> 不参与渲染，注册它们不会改变任何既有链路的行为。
>
> `H3 二采精修` 借鉴 `ComfyUI_MiniMaxH3_Director` 的 `refine` 外接形态：接到
> `H3 导演` 的 `refine` 口才生效，不接就是原来的一采成片。二采发生在每段
> **一采之后、解码之前**，段间锚点因此也来自二采结果 —— 接缝不会出现画质跳变。
>
> 它上面还有一个 **`二采前清显存`**（advanced，默认关）。同一段里一采的 UNET 还
> 驻留着，二采紧接着就开始；一旦接了另一套 **`二采模型`**，两套 UNET 会同时占着
> 显存，8GB 卡上峰值就在这里。勾上会把一采那套先卸掉，代价是每段多一次加载。
> 这是显存策略不是渲染参数，**不进缓存键** —— 勾与不勾产出的段逐像素相同。
>
> 同样借鉴来的还有 `H3 链路设置` 上的 **逐 step 重绘掩码**（`seam_remask`，
> advanced）。默认**关**：整段采样用同一张 `noise_mask`；打开后回放区的重绘余量
> 按「下一步 σ / 当前步 σ」逐步收紧，采样末期把前缀锁回上一段的真实尾帧，而
> 接缝那几个 token 全程不低于 `seam_redraw`。默认关是刻意的 —— 它改变成片本身，
> 开着会让既有会话重渲一次，这不该由一次升级替你决定。
>
> **无损段缓存**（`H3 导演` 上的 `段缓存像素 = ffv1`，advanced）借鉴
> `ComfyUI_MiniMaxH3_Director` 的 `lib/frames_ffv1.py`（Apache-2.0）。打开后每段除了 mp4
> 再多写一份 FFV1 边车 `seg_NN.frames.mkv`，拼接时读边车而不是 mp4。不开的话每段先被
> crf10 压损一次、拼接时再被 crf14 压损一次，成片是**两代有损**。实测拼接画质
> PSNR **+1.12 dB**（34.35 → 35.46）。代价在磁盘：864×480 高噪声内容每 60 帧约 123 MB，
> 实拍画面压得好一些，但仍然可观。默认 `h264` 是刻意的，两点：它改变成片，而且
> **只对打开之后真烧显卡重渲的段生效** —— 这个开关刻意不进缓存指纹，
> 从磁盘复用的段不会有边车，拼接照样读它的 mp4。清理会话会删掉 FFV1 边车，
> 于是拼片退回 mp4；manifest 与回放尾锚仍保留用于断点恢复。
> ★ 2026-12-13：目录里只要还有 `seg_NN.sidecars.pending`，清理就把这个会话读成
> **仍在提交**，`force`（关 ComfyUI / 重启电脑那两次补清）也不例外 —— 之前正是
> 那次补清把正在暂存的 `seg_06.lufs.tmp` 当中间产物扫走，`os.replace` 当场报错，
> 106 分钟那一趟断在最后一段。标记随提交闭合自动消失，之后清理恢复原口径。
>
> `H3 脸部修复` 借鉴 `ComfyUI_MiniMaxH3_Director` 的 `face_refine`（那又改编自
> `ComfyUI-H3-FaceRefine`，MIT, Carasibana）。接到 `H3 导演` 的 `face_refine`
> 口才生效，**且那个节点自己必须接 `sigmas`** —— 不接噪声表就等于关。链路是：
> 解码成片 → 逐帧检测跟踪人脸 → 仿射裁出特写画布 → 注入 AV latent 视频流 →
> 低 denoise 重采 → 解码 → 逆变换贴回 → 接缝处淡回原图。
>
> ★ **接缝淡出是这里唯一需要自己想的地方。** 修脸改的是**像素**，而段间锚点是
> **latent**：下一段开头钉的是上一段未修脸的采样尾帧。整段照直修，接缝就是
> 「上一段没修过的脸 → 这一段修过的脸」的一记跳变，脸会在每个接口处呼吸一下。
> 所以段首/段尾各 N 帧要把修脸结果 lerp 回未修原图。原版 N 固定 12 帧（它的
> 上下文窗口是 22 帧），这里改成**跟随本段回放帧数**（默认 1.625s ≈ 39 帧）——
> Marquee 的段首是整段回放并钉死在 latent 里，12 帧盖不住，接缝照样跳。
>
> 依赖：`ultralytics` + `ComfyUI/models/ultralytics/bbox/` 下的 YOLO 权重
> （本机已装 `face_yolov8m.pt`）。**检测不到脸的段原样放过**，不报错也不改画面。
>
> **TeaCache 时间步缓存**（`H3 链路设置` 上的 `teacache_thresh`，advanced）融合
> `Icyoung/ComfyUI-MiniMaxH3-TeaCache`（MIT）。相邻时间步的 DiT 输出高度相似，
> 输入 rel-L1 累积量低于阈值时直接复用上一步输出、跳过真实 forward。上游实测
> H3 20 步采样总墙钟 306.22s → 102.08s（**3.0×**），A/B 观感无差。它只走 ComfyUI
> 官方的 `set_model_unet_function_wrapper`（`comfy/samplers.py` 的
> `calc_cond_batch` 消费），**不改 comfy/ 一行**；本包的内建版还把
> `total_steps` 改成从 sigmas 表真实长度推导（上游要求手填、且必须与调度器一致），
> 并按步数设守卫：≥12 步沿用上游（前 2 步/后 2 步不跳），6–11 步收紧为前 1/后 1，
> 少于 6 步（turbo 4 步链）自动不启用。
> **默认 0 = 关**：不 clone model、不挂 wrapper，行为与加这个控件之前逐比特一致。
> 开了之后它**改变成片本身**，所以开关与阈值都进 `segment_key` —— 改阈值会正确
> 触发相关段重渲，不会拿到旧路径的产物。每段采样结束日志会报
> 「teacache: 真实 N 步 + 复用 M 步」，加速有没有生效一眼可查。开与关也会写在
> 每段开工前的「一采配置」那行（`… · TeaCache 关` / `… · TeaCache 0.15`），不用
> 翻到控件上确认。
> 本机（RTX 4070 Laptop / 140 W）2026-12-05 实机 A/B：同一段 294 帧、
> `res_multistep` + 10 步，0.0 → 0.15 把采样相位从 747 s 压到 379 s（**1.97×**），
> 整段（含三路解码、音频、母带、x264）从 12 min 57 s 到 7 min 5 s（**1.8×**）。
> 没到 2.5× 是因为每段有一笔 TeaCache 碰不到的固定开销；日志报的
> `真实 4 步 + 复用 6 步` 说明跳步比例本身就是 10 步里的 6 步。
>
> **只开一层缓存**：本包的 TeaCache 走 `unet_function_wrapper`（跳过整个 forward），
> 而 `ComfyUI-MiniMaxH3-FirstBlockCache`、EasyCache、CacheDiT、T8 Block Cache 这类
> 走 `double_block` 补丁。两套机制**互相检不出来**，同时挂上等于把两层近似叠在
> 同一条轨迹上，掉细节的方式也不好排查。二选一；要用第三方的那一类，就把
> `teacache_thresh` 改回 0。
>
> 2026-10-13 生态调研记录：`loopforge0/ComfyUI-H3-Continuous`（本包分叉前的上游）
> 与 `luxu1999/…ChainDirector`、`xiaolibai-sys/…MiniMaxH3`、
> `comfyui-h3-motion-context`、`ComfyUI-MiniMaxH3-TimelineDirector` 等均已比对，
> 其余可借鉴点（per-segment LoRA、latent 直切、音频在接缝处收尾、二采/FFV1/remask）
> 本包早已吸收；`yichengup/ComfyUI-YCNodes-MiniMax-H3` 的六个采样级补丁
> （Prompt Relay / Distance Attention / 动态 CFG / Sigma Refiner / Tiled Sampler）
> 作用于官方采样节点链，与本包的渲染路径正交，用外接节点即可，不入包。
>
> 2026-12-05 复查（提速专项）：`duckyshell/ComfyUI-MiniMaxH3-FirstBlockCache`（MIT）
> 是同一思路的另一种实现——每步只真跑第 1 个 block，其余按残差差值跳过；作者实测
> RTX 5090 + INT8 ConvRot + 0.5 MP + 20 步：原生注意力 90.64s → 60.82s（1.49×），
> SageAttention2 57.96s → 40.26s（1.44×）。它换 `double_block`、档位按 20 步标定，
> 与本包的 wrapper 式 TeaCache **不叠加**（见上一段），要试就把它当 TeaCache 的替代
> 项做 A/B；`signerzwb/Comfyui-minimaxh3-FBcache-shendumao` 属同族实现。
> 注意力后端侧：本机已由 `comfy_kitchen` int8 + sol-attn 覆盖，`--enable-triton-backend`
> 的 28 条能力是 cuda 后端 62 条的子集，都测不出增益，故不入推荐清单。
>
> 被取代的旧节点已删除，只服务于它们的样例工作流与开发脚本一并移除。
> 现行样例工作流：**同一条 35 节点面板驱动导演链路**（12-05 实测时盘上有两份，
> **2026-12-21 复核：现在只剩包内这一份**）：
> · ComfyUI **工作流库**里的 `h3_director_unlimited_storyboard.json`（`User → workflows`，
>   12-01 的基线）—— **12-21 复核时那个目录已经空了**，本机也搜不到同名文件。
>   下面凡是提到"库内那份"的地方，都是 12-05 当天的历史对照，不是当前盘上状态。
> · 本包 `h3_director_unlimited_storyboard_w6a8_turbofusion8.json`
>   （盘上文件 mtime 2026-12-13）—— **现在唯一可复现的一份**。
>   ★ **2026-12-21 按盘上文件复核过**：35 个节点 / 34 条连线；节点 2 `UNETLoader`
>   载的是 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（**int8 底板**），
>   节点 3 挂 `pika_h3_flex_ref2va_v1_bf16.safetensors` LoRA（强度 1.0）；
>   节点 8 `BasicScheduler` = 10 步、节点 9 `H3ChainSettings` 的 TeaCache 阈值 = **0.0（关）**。
>   ⇒ 12-05 那句"包内这份换成 Sulphur3 w6a8"与"teacache 0.0 → 0.15"**都已不成立**，
>   现在的配置是 int8 底板 + flex LoRA、TeaCache 关着。照它复现就照这个口径。
> · 剧本正文不在工作流文件里（面板现填），UI 里未保存的改动无从核对 ——
>   上面那几行是**从盘上文件反推**出来的。
> · **12-05 提速改动的原样备份 `.bak-20261205-speed` 已不在盘上**（12-21 复核），
>   那次实测本身仍成立：同一段 294 帧，关 TeaCache 12 min 57 s → 开 **7 min 5 s**
>   （纯采样 747 s → 379 s），日志自证 `teacache: 真实 4 步 + 复用 6 步（共 10）`。
>   要复现那份提速配置，把节点 9 的 TeaCache 阈值手动填 0.15 即可（12-13 的文件
>   已把它关回去了）。
>   ★ 段长**不要**改节点 700 的 `max_shot_seconds`：那个控件只作用于「源视频切分」，
>   「分镜JSON / PACK」的段长由每段 `duration` 说了算（开工检查会明说）。要压段长用
>   `MARQUEE_MAX_GEN_SECONDS`（见 §环境变量），需要重启。
>   ★★ **2026-12-12 口径翻转**：12-11 那套"超限就均摊成多段、用回放接缝连起来"
>   （`storyboard.split_shot` + `prompt_pack.split_shot_prompt` + ±3 s 边界滑动 + 短段
>   合并）**已整条删除**——实测后果是脚本头部写着 `Segments / 段数 : 5` 却渲出 7 段，
>   段数与段界是作者的分镜，不是节点可以自由重排的预算。今天的行为：
>   **一镜一段、段界逐位等于脚本时间码**；某一镜装不进单次生成上限就**中断报错**
>   （`director._oversize_guard`），报文点名是哪几镜、差多少秒，出路只有 ① 在剧本里
>   把它自己写成两镜（切点你定）② 抬高或删掉 `MARQUEE_MAX_GEN_SECONDS`。节点侧不留开关。
>   下面 12-11 那张表是**当时的实测净账**（同一台机器、同一条链、`steps=20`、
>   `teacache_thresh=0`，5 个镜头的 PACK 用包内口径算出，前两段与实际日志逐帧对上：
>   S01 294 帧 / S02 192 帧）。那是**拆段口径**下的数字，今天把上限压到 12 只会让
>   S03/S04 报错停下、不会多出两段，所以此表仅作"拆与不拆差多少钱"的算术参考：
>
>   | `MARQUEE_MAX_GEN_SECONDS` | 段数 | 每段帧数 | 全片 |
>   |---|---|---|---|
>   | 15（默认，今天实际在跑） | 5 | 294 / 192 / **345** / **345** / 243 | **≈ 378.6 分** |
>   | 12 / 11 | 7 | 294 / 192 / 192×4 / 243 | **≈ 127.1 分** |
>   | 10 / 9 | 8 | 192×7 / 243 | ≈ 141.2 分 |
>
>   12 与 11 给出**完全相同**的切法（往下再压一刀才开始多付），所以这不是刀刃上的选择。
>   差别全在那两段 345 帧上：单段 ≈ 160 分 → 拆成 2×192 帧后 34.4 分，**每段多付的
>   4.25 分固定开销远小于换页那一档的涨价**。345 帧那段的分相实测（12-11 12:09→14:02）：
>   `start_percent=0.2` 排定的前 5 步走 dense，共 **45.1 分钟**（687/477/468/367/706 秒），
>   后 15 步走 sparse，共 **67.4 分钟**（均值 4.5 分/步）——同一档 sparse 也比 54 551
>   总 token 贵 6 倍，所以**换页的账不只记在 dense 窗口上**：调小 `start_percent` 最多收回
>   整段的三分之一，躲开这一档只有把段长压回线性区。数字口径见 `marquee_director/costmodel.py`。
>   ★ **尾也换页**（12-11 14:01:59 起，同一台账新增一行）：三路 tile 中值解码的耗时不是常数——
>   294 帧整段尾 3.78 分、192 帧 2.70 分，而 345 帧到 14:29 **第一路都没解完（>28 分）**。
>   帧数只差 1.17 倍，尾差 6.6 倍以上。原因在容量：中值要同时按住三路 fp16 像素（约 4 GB），
>   那一刻物理内存剩 3.3 GB、进程私有 36.1 GB 只有 9.5 GB 还在工作集里（其余已进页面文件），
>   `vram_free` 约 400 MB，每路都要从页面文件重挂 2.68 GB 的 VideoVAE；忙态读数
>   `24.7 W / GPU util 100% / 显存带宽 util 2%` 是"SM 在等数据"的形状。所以上表 345 帧那格
>   ≈160 分是**按线性尾估的下限**，实际更长；而 `fixed_tail_minutes()` 那 4.25 分只在线性档成立。
>   ★ 别用节点 40 那个 `BOOLConstant` 去"关掉 LoRA"：它同时喂节点 38（LoRA 通不通）
>   与节点 44（10 步还是 20 步），拨到 false 会把步数悄悄换成 20。

Each segment opens on an exact replay of the last ~1.6 seconds of the segment before
it, so the joins are invisible — not "similar framing", the same frames. Write a prompt
per shot, wire the references, hit Run once.

---

## It runs on 8 GB

**Reference machine: RTX 3070, 8192 MB VRAM, 40 GB system RAM.** Every number below was
measured on it, at **864×480 (0.4 MP, 16:9)**, turbo LoRA, 8 steps.

The model is 20 GB and the text encoder is another 25 GB. Neither fits in 8 GB, and
neither is supposed to — ComfyUI streams both, staging them in system RAM and pulling
weights in per step. The card is not the wall; the activation peak is.

| | measured on the 8 GB RTX 3070 |
| --- | --- |
| One 11.5 s shot — 277 frames, 8 steps | **5 min 34 s – 5 min 37 s** |
| A 4-shot chain → 41 s finished take | **25 min 38 s** |
| Sampling, per step, at this size | **37 – 48 s/it** |

For reference, the same pack's own benchmark table further down was taken on a 12 GB
RTX 3060. 8 GB costs you time, not capability — a four-shot continuous take still lands
under half an hour.

### The two nodes that make it fit

On 8 GB, put these between the LoRA loader and the model input. This is exactly what the
shipped director workflow already does:

```
LoraLoaderModelOnly ──► MiniMaxChunkFeedForward ──► MiniMaxLowVRAMAttention ──► ModelAttentionBackend
                          chunks = 4                   head_chunks = 4
```

| Node | Ships in | Setting | What it buys |
| --- | --- | --- | --- |
| `MiniMaxChunkFeedForward` | [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | `chunks` **4**, `seq_threshold` **2048** | Chunks the H3 feedforward (SwiGLU) over the packed token dim. More chunks = lower peak VRAM, slightly more overhead. |
| `MiniMaxLowVRAMAttention` | [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | `head_chunks` **4** | Splits the attention call into head groups, so the kernel's internal transients — the int8 q/k copies and the fp32 accumulator — shrink by the chunk count, and frees the fused qkv buffer as soon as it is consumed. |

Both are `KJNodes/experimental`, and both are **lossless**: their author documents each
as *"Output is identical to the unpatched model."* You are trading speed for headroom,
not quality. The director workflow wires them through a `LazySwitch` driven by a
`BOOLConstant`, so the low-VRAM path can be switched out in one click once you move to a
bigger card.

### If you do run out

* Drop the megapixel budget on **ResolutionSelector**. `0.3` MP (736×416 in 16:9) is the
  next step down and roughly a third less to compute.
* Raise `chunks` / `head_chunks` to 6 or 8. Overhead rises, output does not change.
* Turn `unload_every` down to `1` (unload after every segment) — see
  [the knobs that matter](#the-knobs-that-matter).

---

## Setup

Two steps, about 42 GB of downloads, and a `git clone`. There is nothing to
`pip install` — this pack has no dependencies of its own.

You need **ComfyUI 0.34.0 or newer**. *Settings → About* shows your version. Older
builds have no MiniMax H3 nodes at all, so nothing here will load.

> ★ 2026-10-14 上游对标（comfyanonymous/ComfyUI）：0.36 之后官方自己做了两件对
> 小显存机器直接有益的事 —— 释放 embedding 临时量降低 H3 峰值显存、VAE offload
> 修复与 `qk_norm_scale` 卸载崩溃修复。新版 ComfyUI 即使不为本包升级也是净收益；
> 本包段间的死槽清理与预取队列清理与之叠加，不是替代。

### 1. Get the nodes

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kkqiu007/ComfyUI_Marquee_Director.git
```

That is the whole install — this pack has no dependencies of its own and is not
on the ComfyUI registry.

Keep the folder name exactly as it comes out of the clone. ComfyUI derives the
package name from the directory name, so renaming it breaks the pack.

Already have it installed and just want to update? `git pull` in that folder.
There is no build step; a restart picks the change up.

Restart ComfyUI. To check it worked, double-click the empty canvas and type
`H3 Chain` — if **H3 链路设置** comes up, the nodes are installed.

Model download list, mirror URLs and the output layout live in
[INSTALL_STATUS.md](INSTALL_STATUS.md).

### 2. Get the models

Five files, all from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3):

| Download | Put it in |
| --- | --- |
| [`minimax_h3_ref2va_pruned_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) (20 GB) | `ComfyUI/models/diffusion_models/` |
| [`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) (15 GB) | `ComfyUI/models/text_encoders/` |
| [`minimax_h3_video_vae_fp16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_video_vae_fp16.safetensors) | `ComfyUI/models/vae/` |
| [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/vae/minimax_h3_audio_vae_fp32.safetensors) | `ComfyUI/models/vae/` |
| [`minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/blob/main/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors) | `ComfyUI/models/loras/` |

It must be the **ref2va** model, not `fl2va`. This pack chains *reference*-conditioned
renders; the fl2va model does not take reference images and the workflow will not run
on it.

The last one is the turbo LoRA. It is optional but you almost certainly want it: it
cuts sampling from 20 steps to 4. On a 12 GB card that is the difference between
**5 minutes a shot and 31 minutes a shot**.

On 8 GB it is not a trade-off at all — it is the difference between a take you can
iterate on and one you cannot. Measured figures on the 8 GB reference card are in
[It runs on 8 GB](#it-runs-on-8-gb).

Once the files are in place, hit **R** on the ComfyUI canvas (or restart it) so the
loader dropdowns pick them up.

The workflow carries this same list in a blue **Models** note on its canvas, and each
loader node carries its download URL in `properties.models` the way ComfyUI's own
templates do — so a missing file is something ComfyUI can offer to fetch on open,
rather than an unexplained empty dropdown.

### 3. Open a workflow

The panel-driven director workflow described below exists **in this package**
(`h3_director_unlimited_storyboard_w6a8_turbofusion8.json` — the package
directory is no longer empty). Measured on disk 2026-12-21: **35 nodes / 34 links**,
file mtime 2026-12-13; node 2 `UNETLoader` loads
`minimax_h3_ref2va_pruned_int8_convrot.safetensors` (the INT8 base), node 3 adds
`pika_h3_flex_ref2va_v1_bf16.safetensors` as a LoRA at strength 1.0, node 8
`BasicScheduler` is 10 steps, and node 9 `H3ChainSettings` has its TeaCache
threshold at **0.0 (off)**.

★ **A second copy used to exist and is gone.** On 2026-12-05 there were two copies
(35 nodes each) — the library baseline under the ComfyUI workflow library plus this
in-package one, and the in-package copy then loaded the Sulphur3 w6a8 checkpoint with
TeaCache at 0.15. On **2026-12-21 the library directory was empty** (no file of that
name anywhere on this machine), the in-package copy had been edited on 12-13 to the
INT8 base + flex LoRA configuration with TeaCache off, and the `.bak-20261205-speed`
backup no longer exists. Treat every "library copy" statement above as a
2026-12-05 historical comparison, not as current disk state — and reproduce
sections 20–21 from the in-package file, whose configuration is the INT8 one above.

Note this is inferred from the files on disk: unsaved UI edits cannot be checked, and
the story text is not in the file (it is typed into the director panel at run time).

The package also ships two panel-driven derivatives of the same chain:
`h3_director_quality_20step.json`
(the 20-step delivery tune, see the v31 changelog above — 30 nodes / 27 links on
disk) and
`h3_director_integrated_fast_quality.json`
(36 nodes / 35 links on disk, file mtime 2026-12-13 — the integrated fast-quality
take of the same chain, with four extra image loaders added as face/body crop slots
the operator fills at run time; the copy this film was rendered from.
**★ 2026-12-21：这一份连同样例一共七份，在 17:51 前后从包内 `workflows/` 消失了**
（目录 mtime 与那次 Desktop 后端重启同一分钟；`D:\`、Downloads、安装目录当时都找过，没有）。
18:40 从 12-13 的审计快照 `C:/Users/kk/Documents/Qoder/2026-12-20/b8c32d62/audit/md1213/`
逐字节恢复回来 —— 快照里这一份 + `h3_director_quality_20step.json` +
`h3_director_unlimited_storyboard_w6a8_turbofusion8.json` 的 mtime 都是
12-13 11:01，和这里写的"file mtime 2026-12-13"对得上，所以它们就是被抹掉之前包里的原物。
★ 但这次能救回来靠的是**当天恰好做过审计拷贝**，不是包自己的机制（本包不在任何 git 仓库里），
别把它当备份方案。中途从 `D:\` 根目录 / Downloads 拿的那两份是**另一支**（9:16 竖屏 +
非 mt 的 VAE + 稀疏节点没旁路 + `teacache_thresh` 仍是 0.15），不是包内基线，已换回来。
后继配置留在 workflows 目录里：h3_director_integrated_fast_quality_optimized_v5_multiview_sol.json
与 h3_director_integrated_fast_quality_optimized_v6_dense_only.json —— 上面
「四之二 ~ 四之九」的实测就是照着 v5 那档的配置复现的。）

> **The earlier hand-wired example is gone.** `h3_continuous.json` — one
> **H3 渲染单段** node per shot, wired in a line — referenced the retired node
> set and was removed along with it, so that path deliberately does not exist. **H3 导演** does that job in one node, so the
> example to copy is the director workflow.

---

#### A — `h3_director_unlimited_storyboard_w6a8_turbofusion8.json` · panel-driven, needs setup

(The same 35-node chain used to sit in ComfyUI's workflow library as well; that copy
is **no longer on disk** — verified 2026-12-21. The in-package copy above is the one
to use — see section 3 for its measured configuration.)

You do not hand-wire one **H3 渲染单段** per shot. You write
the script, the **H3 导演** panel parses it into a storyboard, and the chain
renders from that. This is the one to copy once you are doing real multi-shot work.

![the director workflow](docs/director-workflow.png)

> **⚠️ It does not run out of the box.** It is published as a reference for how the
> panel is wired, and it loads checkpoints and reference images that are not in this
> repo. Before it will render you have to touch three things:

**1. The checkpoints.** Three of the six loaders point at files that are not
published here:

| Loader | Ships pointing at | What to do |
| --- | --- | --- |
| `UNETLoader` | `Minimax_H3/Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | reselect → `minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| `CLIPLoader` (main) | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | already the published file |
| `VAELoader` (video) | `minimax_h3_mt_video_vae_int8_convrot.safetensors` | already the published file — **do not** point it back at `minimax_h3_video_vae_int8_convrot.safetensors`, see below |
| `VAELoader` (audio) | `minimax_h3_audio_vae_fp32.safetensors` | already the published file |
| `LoraLoaderModelOnly` | `H3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` | the same file, minus the `H3/` folder — drop it into `models/loras/` and reselect |
| `CLIPLoader` (translate) | `qwen3vl_8b_int8_convrot.safetensors` | only read when **H3 剧本英译** is on `local`; leave that node on `openai_api` (it ships that way) and this loader is unused |

The five H3-chain files in the middle column are the ones listed under **Get the
models** above, so if you set those up you already have them. The 8B translate
encoder is the exception — it is not part of that list.

> **Why the video VAE row changed (2026-12-10).** The workflows used to ship on
> `minimax_h3_video_vae_int8_convrot.safetensors`. Measured frame by frame on a real
> render: every 17 frames the same one of the four sub-frames the patchify decoder
> emits comes out sharper than the other three, and the other three carry a 16-pixel
> lattice in the darks — the picture breathes in sharpness on a 0.71 s cycle, which is
> what "it looks like it has frosted glass over it" turned out to be. The cause is the
> checkpoint, not the sampler: the same latents decoded with
> `minimax_h3_mt_video_vae_int8_convrot.safetensors` lose both. The swap is not free —
> the mt file measures 10–30% lower in energy above ~3.2 px wavelength (Laplacian
> variance 73.7 vs 83.2 on the same latents), so fine texture is a little softer than
> the broken file's sharpest frames, but it is *uniformly* soft rather than
> periodically sharp-and-frosted.
>
> If you already rendered with the old file, swapping the VAE alone is not enough: the
> segment cache does not look at VAE weights, so a resumed session happily replays the
> old segments. Since 2026-12-10 the render identity carries a VAE fingerprint and a
> record without one is treated as unverifiable and re-rendered.

**2. The reference images.** All eight `Load Image` nodes ship **blank** —
nothing generated on the author's machine is published here. `image_0` … `image_3`
are wired to the Director, `image_4` … `image_7` are spares. Drop in your own.

**3. The translate branch.** Group ① runs the PACK through **H3 剧本英译**
before the parser, so the storyboard is built from the English single version rather
than from your Chinese source. It ships on `model_source = openai_api` with the key
field **empty** — the node reads it from the `AGNES_API_KEY` environment variable
instead, so no key is baked into the file. Point `api_base_url` / `api_model` at your
own endpoint, set that variable, or switch `model_source` to `local` and load the 8B
encoder. With **启用英译** off the node passes its input straight through.

The wiring, the Director settings and the storyboard JSON format are the part worth
copying. The assets are not.

**Needs:** this pack, ComfyUI's own nodes, and three community packs —

| Pack | Used for |
| --- | --- |
| [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | `BOOLConstant`, `MiniMaxChunkFeedForward`, `MiniMaxLowVRAMAttention` |
| [ComfyUI-Execution-Inversion](https://github.com/akatz-ai/ComfyUI-Execution-Inversion) | `LazySwitch` |
| [comfyui-custom-scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts) | `ShowText` |

---

## Your first run

Open the workflow and work left to right through group **A**.

**1 — Models (the blue group).** Point the five loaders at the files you just
downloaded. Most of them will already be right if you only have one of each.

Then decide your quality/speed trade-off:

* **Fast (recommended to start):** set **🎛 总开关 LoRA+步数** to `true`. One switch
  does both jobs — the Turbo LoRA goes inline and the 8-step schedule is picked.
* **Best quality:** set it to `false` — no LoRA, 20-step schedule. Nothing has to be
  bypassed by hand; both branches stay wired and the switch chooses between them.

Set the canvas size on **ResolutionSelector** — pick an aspect ratio and a megapixel
budget. `0.41` MP (480×864 in 9:16) is a good, safe starting point on 12 GB. On 8 GB,
**`0.4` MP / 16:9 → 864×480** is the setting every figure in
[It runs on 8 GB](#it-runs-on-8-gb) was measured at.

**2 — Shots (the purple group).** One **H3 渲染单段** node per shot, wired in a
line: each node's `chain_state` output goes into the next node's `chain_state` input.
The first node's `chain_state` input stays empty.

On each node:

* **`prompt`** — the example's real prompts are in here. Rewrite them, but keep the
  section headings (`subject_definitions:`, `summary:`, and so on); H3 expects them.
* **`seconds`** — how long this shot runs.
* **reference images** — every shot is wired to the same two `Load Image` nodes,
  `kate.png` on `image_0` and `stage.png` on `image_1`. Click a filename to pick your
  own (anything in `ComfyUI/input/`, or the node's **choose file to upload** button).
  `image_0` becomes `<Picture 1>` in your prompt, `image_1` is `<Picture 2>`, and so on.
  **Feed the same image into every shot** — that is what keeps a character looking like
  the same person.

Two rules that will bite you if you skip them:

* **Repeat your camera, lighting and character descriptions word for word in every
  shot.** Not paraphrased. That verbatim repetition is what holds the look together
  across the joins.
* **Nothing new can happen in the first ~1.6 seconds of any shot after the first.**
  Those frames are a fixed replay of the previous shot. Schedule your first new action
  after the 1.7-second mark.

**3 — Name the session.** Set `session_name`（会话名 = 版本名）on **H3 链路设置** to
anything you like, plus `script_name`（剧本名）when the graph has no PACK header to
read a `Project` from. Everything lands in
`ComfyUI/output/h3_continuous/<剧本名>_vN/`（只有一级目录）；会话名留空则自动取下一个 vN。
两个都没填才落到 `h3_continuous/h3_pack/`（全包唯一的兜底名）。
**H3 导演**不用你填：它从分镜 JSON 读这两个名字（PACK 解析器写进去的），源视频模式
下则拿视频文件名当剧本名。

**4 — Hit Run.** Once. That is the whole thing.

Shots render one at a time and each is written to disk the moment it finishes, so you
can watch the take build up in the session folder. When the last one is done,
**H3 导演** stitches them into `<剧本名>_vN.mp4`（永远与它所在的目录同名）。

If you stop it, change your mind, or crash: **just hit Run again.** Only the shots
whose settings actually changed get re-rendered. See
[It resumes](#it-resumes-and-that-changes-how-you-work).

### How long it takes

**8 GB — the author's own machine.** RTX 3070, 8192 MB, 40 GB RAM, 864×480, turbo LoRA
at 8 steps:

| | measured |
| --- | --- |
| One 11.5 s shot (277 frames) | **5 min 34 s – 5 min 37 s** |
| A 4-shot chain → 41 s take | **25 min 38 s** |
| Per sampling step | **37 – 48 s/it** |

**12 GB — the pack's original benchmark.** RTX 3060 at 480×864, per shot:

| | 4-second shot | 8-second shot |
| --- | --- | --- |
| turbo LoRA, 4 steps | ~5 min | ~9 min |
| no LoRA, 20 steps | ~18 min | ~31 min |

The model is 20 GB and the text encoder is 25 GB. **Neither fits in 12 GB, and neither
fits in 8 GB** — it streams weights every step, on both. That is why a 12 GB card and an
8 GB card land within a factor of two of each other rather than 10×: the bottleneck is
how fast weights can be pulled, not how much room you have to hold them. More VRAM is
still a large speed-up, because it cuts the streaming.

On 8 GB specifically, wire in `MiniMaxChunkFeedForward` and `MiniMaxLowVRAMAttention` —
see [The two nodes that make it fit](#the-two-nodes-that-make-it-fit). They cap the
activation peak, which is the part 8 GB actually runs out of.

If you hit out-of-memory partway through a long chain, drop `unload_every` to `1` so the
models are released after every segment instead of every two.

**Sampling itself can be made ~3× faster.** On **H3 链路设置**, set
`teacache_thresh`（advanced，default 0 = off）to `0.15`: adjacent timesteps reuse the
previous DiT output while the accumulated rel-L1 input delta stays under the threshold.
Measured upstream at 20 steps: 306 s → 102 s per shot. It changes the picture slightly
(a skipped step is a reused one), so it goes into the segment cache key — flip it on and
the affected segments re-render once, then cache normally. Guards: ≥12 steps keep the
upstream window (first 2 / last 2 never skipped), 6–11 steps tighten to first 1 / last 1,
and below 6 steps (turbo 4-step chains) it stays off by itself.

---

## The knobs that matter

| Setting | Where | What it does |
| --- | --- | --- |
| `seconds` | Render Segment | Length of this shot. Snapped up to H3's both-clocks grid `39 + 51n` — 8 s → 192 frames, 11 s → 294 frames. Trained range ≈ 5–15 s. |
| `handoff_seconds` | Render Segment, advanced | How much of **this** shot's ending the **next** one opens on. Snapped down to 5 / 22 / 39 / 56 frames. Set to 0 on the last shot of a take. |
| `seed_override` | Render Segment, advanced | 0 derives from the chain seed. Set it to re-roll one shot. |
| `model` | Render Segment | Optional. A MODEL for this shot only, overriding the Settings one — this is where a per-shot LoRA goes. |
| `chain_seed` | Settings | Changing it re-renders everything. |
| `resume` | Render Segment | Reuse this segment if unchanged (see below). |
| `handoff_mode` | Settings, advanced | `latent` (default) slices the handoff out of the sampled latent — no VAE, exact anchor, faster. `pixel` is the old decode/re-encode route; use it only to change resolution mid-session. |
| `seam_release` | Settings, advanced | How much freedom the **last replayed frames** get before the join (0 = hold them with the previous take, 0.80 = the shipped default, 0.95 = hand the window to the model). The replay window is trimmed at stitch time, so this is what decides how loose the cut is. Only measured at 0.80 on this machine — treat the rest as an A/B knob and compare two renders on the same seed. |
| `stabilize` | Chain to Video, advanced | 1.0 flattens the take's slow colour drift away from its own opening. Costs no GPU. **Leave it on.** |
| `drift_arrest` | Settings, advanced | Ships at 0 (off). Pulls each handoff's colour and exposure back toward **segment 1's**, as a fraction of the measured tail gap — a six-shot chain otherwise loses about 8 L\* of face brightness and 0.24 of ArcFace cosine. **0.3–0.5 is the useful range** (it closes 30–50 % of the real gap per join); below ~0.1 it is a no-op. Needs `handoff_mode` `latent`. Changing it re-renders segments 2..N. |
| `unload_every` | Render Segment / Director / Script Batch Render, advanced | Unload the models after every N rendered segments. `0` = never, `1` = every segment (the old `unload_models_after=true`), **`2` = every two segments (default)**. Unloading forces a full reload of the UNet and text encoder from disk, which dominates runtime on a small box, so `2` halves that cost while still bounding the peak. Only segments that actually rendered count — segments reused from disk cache do not, since they never loaded anything. The end of a chain always unloads once (unless `0`) to leave VRAM to the join/encode step. |
| `段缓存像素` (`seg_cache_codec`) | Director, advanced | `h264` (default) is the old behaviour: a segment lives as a crf10 mp4 and the join re-encodes it at crf14, so the finished cut carries **two generations of loss**. `ffv1` additionally writes a lossless `.frames.mkv` sidecar per segment and reads that back when joining — measured **+1.12 dB PSNR** on the cut (34.35 → 35.46). Costs roughly 123 MB per 60 frames at 864×480 for high-noise content (real footage compresses better, but it is still material). Deliberately **not** part of a segment's fingerprint: switching it on re-renders nothing, and only segments rendered afterwards get a sidecar — the rest keep joining from their mp4. |

**Set `handoff_seconds` to about a fifth of `seconds`.** That is the one rule. The
1.625 s default is right for 8-second shots and wrong for short ones — on a 4-second
shot it is 36 % of the whole thing, past the point where the model has too little free
footage left and the seam starts to show.

| shot length | use |
| --- | --- |
| 8 s | **1.625 s** (the default) |
| 5-6 s | 0.917 s |
| 4 s | **0.917 s** |
| under 4 s | 0.917 s, and consider longer shots instead |

Longer handoffs also cost you finished footage: at 8 s shots with a 1.625 s handoff,
every shot after the first contributes 6.375 s to the cut. The reasons behind the exact
numbers — why 39 frames in particular, and what the audio grid has to do with it — are
in [how it works](docs/how-it-works.md#1-anchor-the-tail-dont-reference-it).

### Environment knobs (none of them are in the panel)

Everything below is read at **import time**. Since v25 a typo can no longer take the
whole node pack down: the numeric ones go through `core/env.py` (`env_int` / `env_float`),
which log a warning, fall back to the default, and clamp to the range below. They still
change output silently, so treat this table as the only list that is guaranteed current
(`tests/test_v25_fixes.py` fails if a knob leaves it).

| Variable | Default | Range | What it moves |
|---|---|---|---|
| `MARQUEE_VAE_DECODE_PASSES` | `3` | 1–3 | Multi-geometry median decode. **Below 3 re-enables the 16×16 macroblock glitch** on high-resolution segments; 「H3 渲染前体检」 flags it before you burn 40 minutes. |
| `MARQUEE_RELEASE_DIT_PIN_BEFORE_TE` | auto | `0`/`1` | Release DiT pinned host RAM before text encoding when system headroom is tight; `0` disables. |
| `MARQUEE_RELEASE_STAGE_VRAM` | `1` | `0`/`1` | Release staged VRAM buffers after decode/QC before moving to the next stage; `0` disables. |
| `MARQUEE_TE_REF_SIZE` | `auto` | `auto`/`match`/`same` | Controls reference image sizing fed to the text encoder (`auto` caps long edge via `MARQUEE_TE_REF_MAX_EDGE` while keeping VAE high-res). |
| `MARQUEE_TE_REF_MAX_EDGE` | `768` | ≥128 | Maximum long edge (px) for text-encoder reference images when `MARQUEE_TE_REF_SIZE=auto`. |
| `MARQUEE_TAIL_BLACK_VETO` | `1` | `0`/`1` | Veto and reseed segments that end with a black-dip tail fade (non-final segments only); `0` warns without rejecting. |
| `MARQUEE_COLOR_NOISE_WARN` | `0.15` | 0.01–0.99 | Per-frame 16×16 bad-block coverage that starts *logging and dumping evidence* (`output/marquee_qc/*.png`, original next to the mask). No reseed. |
| `MARQUEE_COLOR_NOISE_VETO` | `0.45` | 0.01–0.99 | Coverage that rejects the segment and reseeds. The two bands it splits are measured, not guessed: visually reviewed macroblock garbage read 0.53–0.70, while ordinary clean stills resized to the render canvas reach 0.29. Between them is a grey zone — rejecting there burned 3 × 16 min per segment on 2026-12-05 for a picture nobody could inspect, because the rejection discarded the frames. |
| `MARQUEE_COLOR_NOISE_GATE` | `1` | `0`/`1` | `0` disables the veto (the grey-zone log line still prints). Escape hatch for when you have looked at the evidence images and disagree with the gate. |
| `MARQUEE_QC_EVIDENCE_KEEP` | `120` | ≥0 | How many evidence images `output/marquee_qc/` keeps. A grey-zone hit writes three (~1 MB each) and a long session overflows gigabytes, so the dump prunes itself — oldest first, and **only** files it wrote itself (`colornoise_*.png`); `0` disables pruning. |
| `MARQUEE_TONAL_IQR_MIN` | `45` | 0–255 | Lower bound on the **interquartile luma span** (p75−p25, 0–255 scale). Below it the clip is reported as 层次塌陷 — the middle half of the picture lives in a handful of levels, so motion turns into a smear. `0` disables. Not `p99.9−p1`: a few candle highlights made that read 152/255 on a clip whose median frame was 13/255. Only reports, never touches pixels — exposure is a creative decision. |
| `MARQUEE_H264_GOP` | `24` | ≥0 | IDR interval for segment clips. Small GOP is the anti-glitch knob; `0` means "let x264 decide" (250), which is what produced the original confetti. |
| `MARQUEE_H264_BFRAMES` | `0` | 0–8 | B-frames in segment clips. Off is the anti-glitch default. Measured on a real 49-frame segment at crf10: `bf=0` costs **+16% size** (3.11 → 3.61 MB) and buys **+0.20 dB**, plus an exact frame-index↔PTS mapping that the director's frame-level addressing relies on. Raise it only if delivery size dominates. |
| `MARQUEE_H264_PRESET` | `medium` | any x264 preset | Encode speed vs. size. |
| `MARQUEE_AV1_CRF` | `14.0` | 0–63 | Quality of the AV1 delivery path (`交付编码器 = av1`). SVT-AV1's CRF goes to 63 where x264 stops at 51; the node's slider still tops at 51, values above it only arrive from a hand-written workflow. Measured in one run on a real 49-frame 544×960 segment against its own FFV1 lossless sidecar, both paths through the node's delivery settings: AV1 10-bit crf14 = 1.17 MB / PSNR 44.34 dB, x264 crf10 = 3.61 MB / 41.30 dB — 3.1× smaller **and** 3.0 dB better. Both keep the tonal range intact (IQR 47.6 vs 47.7 lossless). Encoder knob, not a render input: not in `segment_key`, so switching it re-encodes nothing. |
| `MARQUEE_AV1_PRESET` | `6` | 0–12 | SVT-AV1 speed preset: `0` slowest/smallest, `12` fastest (v4.2 maps 12→11 and logs it). Measured on 294 frames @ 544×960: p8 = 1.7 s, p6 = 3.7 s, p0 = 74.4 s for ~7% fewer bytes. A single segment takes ~80 min to render, so encode time here is noise — 6 is a default, not a tradeoff you need to spend attention on. |
| `MARQUEE_AV1_SVT_PARAMS` | `tune=0:enable-variance-boost=1:sharpness=2` | SVT params string | Extra SVT-AV1 options preserving fine detail and sharpness; set empty string to restore libsvtav1 defaults. |
| `MARQUEE_JOIN_CRF` | `10.0` | 0–51 | Quality of the joined film re-encode. |
| `MARQUEE_AAC_KBPS` | `192` | 0–512 | AAC bitrate for segment clips and the joined film; `0` restores libavcodec's own default (128 kbps @ 32 kHz stereo, measured 129012/128745 bps on the delivered segments). 32 kHz stereo at 128 kbps is ≈2 bit/sample/channel — sibilants and low-end transients lose detail there and nothing downstream can get it back, because this encode is the lossy end of the chain. Only affects **newly encoded** files: it is an encoder knob, not a render input, so it is not in `segment_key` and no segment re-renders. |
| `MARQUEE_SEAM_WELD_MS` | `2.0` | 0–500 | In-place cosine micro-fade per side at each audio seam; `0` disables it. Was `20.0`, which produced a 40 ms digital-silence pit (measured 31.6–38.9 dB deep) at every seam. |
| `MARQUEE_SEAM_BLEND_FRAMES` | `5` | 0–17 | Width (frames) of the NCC-gated S-curve overlap blend across aligned video seams (`17k+5` tail group); `0` falls back to hard cut. |
| `MARQUEE_SEAM_BLEND_MIN_NCC` | `0.92` | 0.5–0.999 | Minimum frame NCC required before video seam blending activates (guards deliberate hard cuts). |
| `MARQUEE_SEAM_BLEND_MAX_LUMA_DIFF` | `0.08` | 0.01–0.5 | Maximum mean luma delta allowed for video seam blending. |
| `MARQUEE_SEAM_XFADE_MS` | `15.0` | 0–100 | Equal-power overlap audio crossfade width (ms) using the trimmed replay lead-in window; `0` falls back to `MARQUEE_SEAM_WELD_MS`. |
| `MARQUEE_SUBTITLE_QC` | `3` | ≥0 | Burned-in-subtitle re-render attempts per segment. |
| `MARQUEE_SUBTITLE_QC_STEP` | `3` | ≥1 | Frames trimmed between subtitle-QC attempts. |
| `MARQUEE_SUBTITLE_QC_COPY` | `0` | `0`/`1` | Stop-loss for the one burned-subtitle class that reseeding does not reliably clear: the OCR hit **is** the segment's own `<d>` dialogue painted into the picture (matched by `subtitle_qc.dialogue_copy`, overlap ≥ 0.62). `1` stops after the first re-render and ships the segment with `subtitle_qc=copy` — a fourth verdict, deliberately *not* `clean`: it says “there is text and we know which line”. Added after the 2026-12-24 run, where segments 3 and 4 exhausted all 4 takes on exactly this class at a measured 150–350 s/step (30–90 min per cut). Default **off** because the same run also measured segment 2 — same class, clean after one retry — so cutting the budget by rule would ship fixable segments as burned. A `copy` segment is not re-scanned on resume (the verdict already records the text); re-scanning would reject the file and re-render it on every resume, i.e. re-pay the cut the operator asked to stop paying.

| `MARQUEE_DIALOGUE_QC` | `0` | `0`–`2` | Speech-content check against the script (whisper + pinyin). `0` = off (default: nothing is scanned and no verdict is written), `1` = report only, `2` = re-render the segment when the spoken lines do not match. Judged on pinyin-syllable recall and tail voice confidence only — homophones are not errors. |
| `MARQUEE_DIALOGUE_QC_RETRIES` | `1` | ≥0 | Re-render attempts when `MARQUEE_DIALOGUE_QC=2`. Not calibrated against real data; one attempt is enough to expose a systematic mismatch instead of burning GPU on it. |
| `MARQUEE_DIALOGUE_QC_MODEL` | `openai/whisper-small` | local dir or cached id | Model used by the speech-content check. Loaded with `local_files_only=True` — no network, so a missing local copy means "not verified", never "clean". |
| `MARQUEE_DIALOGUE_QC_RECALL` | `0.60` | 0–1 | Minimum share of the script's pinyin syllables that must be heard, in order. Measured: good segments ≥ 0.833, wrong lines 0.000. |
| `MARQUEE_DIALOGUE_QC_TAIL_LOGP` | `-1.0` | ≤0 | Tail-window extra-speech test: whisper average logprob floor. Measured real laughter −0.61, music hallucinations −1.91 … −3.12. The tail is only flagged when at least two non-vocalization syllables remain — laughter the script itself asks for is not extra speech (measured false positive on seg_04). |
| `MARQUEE_DIALOGUE_QC_TAIL_BAND` | `0.30` | 0–1 | Tail-window extra-speech test: minimum 300–3400 Hz energy share. Measured real voice 73.6 %, music hallucinations 1.6–9.3 %. |
| `MARQUEE_DIALOGUE_QC_TAIL_S` | `1.625` | >0 | Tail window in seconds. Defaults to the handoff replay window, so anything spoken there is heard twice in the finished film. |
| `MARQUEE_DIALOGUE_QC_EXTRA` | `3` | ≥0 (`0` = report only) | Off-script extra speech anywhere in the segment, judged by the longest **contiguous run** of heard pinyin syllables the script cannot account for (homophones and onomatopoeia stripped first). Measured 2026-12-05 on four delivered segments: good segments' longest run is 1 syllable, the bad one 4 (`是修车啊` spoken where the script has nothing, at ~10.2 s — outside the tail window, so the two older gates called that segment clean). A structural quantity, orthogonal to the precision ratio, which is still report-only. Also requires script recall ≥ 0.90 (a segment that dropped lines is not double-counted) and the `MARQUEE_DIALOGUE_QC_TAIL_LOGP` floor on the whole-file pass. |
| `MARQUEE_DIALOGUE_QC_TIMING` | `1` | `0`/`1` | `1` also measures **when** each line is actually spoken and whether a line-free segment contains any speech at all — both **report-only** fields (`timing`, `unscripted` in the segment's `dialogue_qc` entry and log line), never part of the verdict, never a re-render. Measured 2026-12-12 on a delivered film: the whole-file transcript answers "was this line said", never "when", so a line starting 1.5 s early — over a hands-only insert shot — scored full recall; and the segment with no `<d>` returned before ASR ran, so an off-script utterance at 42.0–44.4 s (mouth visibly moving, lower-face frame-difference 0.0107 vs that segment's median 0.0035) shipped as `skipped`, which reads like "checked and clean". `0` skips roughly 20 ASR calls per segment and re-blinds both checks. |
| `MARQUEE_DIALOGUE_QC_TAIL_RMS` | `0.02` | ≥0 (`0` = off) | Audibility floor for the downgrade below: a tail window quieter than ≈ −34 dBFS is reported but never judged. Measured 2026-12-13: real lines 0.0381 … 0.2341 (−28.4 … −12.6 dBFS) versus the flagged windows at 0.0063 … 0.0180 — and the single '字幕by索兰娅' hit in the delivered film measures −36.2 / −49.8 / −64.6 LUFS against a −13.5 LUFS body, i.e. inaudible. |
| `MARQUEE_DIALOGUE_QC_HALLUC_REV` | `1` | `0`/`1` | Decoder-prior control, the primary leg: transcribe the window **time-reversed** — magnitude spectrum untouched, only phoneme order destroyed, so the input is exactly as hard — and if the string comes back identical, those words came from the decoder, not from the audio. Measured over 8 windows: the 3 suspicious tail windows were identical (Δlogprob +0.08 / −0.31), all 4 real-line windows plus 1 weak window changed text and collapsed (−0.11→−2.24, −0.57→−1.25, −0.52→−2.02, −0.39→−1.07, −2.69→−2.52). |
| `MARQUEE_DIALOGUE_QC_HALLUC_LP` | `400` | Hz (`0` = off) | Same control with a 400 Hz low-pass (consonants gone). **Auxiliary only**: it catches v9 seg_02's tail window word-for-word but v7 seg_01's tail window *changed* text under the same filter — one string, opposite behaviour in two windows, so it cannot carry a verdict alone. |
| `MARQUEE_REF_STRICT` | `0` | `0`/`1` | `1` raises instead of warning when a shot's `<Picture N>` cannot be honoured. |
| `MARQUEE_WARDROBE_REWRITE` | `0` | `0`/`1` | `1` restores the old behaviour of rewriting conflicting wardrobe words; default only reports them. |
| `MARQUEE_AUDIO_MASTER` | `1` | `0`/`1` | The whole per-segment mastering chain (loudness, tone shaping, limiter). Off means the soundtrack ships as the model produced it. |
| `MARQUEE_BURST_CLIP` | `0` | `0`/`1` | `1` writes audition WAVs next to each delivered clip for the flagged noise bursts (`<clip>_burst01_7.800s.wav`, ±`MARQUEE_BURST_CLIP_PAD_MS` of context, `MARQUEE_BURST_CLIP_MAX` files). The burst criterion is spectral — measured prominence of the flagged windows ranges 0.95–2.48× the neighbouring RMS, so a hit can be an ordinary sibilant. Export happens **after** the clip is committed, and the audio is copied sample-for-sample: nothing is repaired, and one bad take leaves no orphan files. |
| `MARQUEE_BURST_CLIP_PAD_MS` | `350` | 50–2000 | Context padding for those audition clips. |
| `MARQUEE_BURST_CLIP_MAX` | `4` | 1–12 | How many of the flagged bursts get clipped per segment (the note still reports every one). |
| `MARQUEE_TE_PREFETCH` | `1` | `0`/`1` | The text-encoder weight-prefetch shim (`__init__.py`). |
| `MARQUEE_RELEASE_TE_RAM` | `1` | `0`/`1` | Release the text encoder's and `VideoVAE`'s pinned host RAM **before** the sampler asks for the DiT (once conditioning is built), and release `VideoVAE`'s pinned host RAM again after decoding/QC finishes. Nothing else does it: the core's `free_memory` reports `memory_to_free = 0` for dynamic models, so the log shows only `0 models unloaded.` Added after the 09:41 crash on the first sampling step — `TE 14956MB + DiT 19995MB + VAE 2677MB = 37.6 GB` resident on 32.5 GB of physical RAM, 1.74 GB free, and cuBLAS needs pinned host memory to build its handle (`cuBLAS handle creation error: 1`), after which `malloc_graph_abort` takes the whole server down (`Fatal Python error: Aborted`). Only the TE and VideoVAE are named, never the DiT — `unload_every=0` residency is this package's design, which is also why it calls `partially_unload_ram` directly instead of `h3.vram.release_staged_ram` (that path also walks `current_loaded_models`, i.e. it would page the DiT back in from ~20 GB of disk every segment). `0` restores the pre-2026-12-10 behaviour. |
| `MARQUEE_CACHE_REF_VAE` | `1` | `0`/`1` | Per-`H3Director.execute` in-memory cache for reference-image VAE latents (`settings["_ref_vae_cache"]`, cleared when the segment loop ends — no module-level persistent store). Avoids re-staging the 2.68 GB `VideoVAE` and re-encoding identical reference images on every segment; bypasses automatically when reference videos are present. `0` disables the cache and always calls `MiniMaxH3ReferenceToVideo` with the live `vae`. |
| `MARQUEE_AUDIO_COND_AUG` | off | `0.0`–`1.0` | Optional passthrough for ComfyUI v0.50 native `minimax_audio_cond_noise_aug` (audio condition noise augmentation applied in `MiniMaxH3.extra_conds`). Empty/unset leaves conditioning untouched and keeps existing segment cache keys unchanged. |
| `MARQUEE_AUDIO_GUIDE_FEATHER` | `0` | `0`–`256` | Number of final 40-Hz audio guide tokens given a half-cosine release (`keyframe["audio_feather_ticks"]`) when pinning a latent handoff tail. When `> 0`, lazily invokes the installed `ComfyUI-MiniMax-H3-Audio-Guide-Feather` compatibility hook if present. `0` keeps the audio guide hard and unchanged. |
| `MARQUEE_SPARSE_DENSE_NOSYNC` | on (`1`) | `0`/`1` | Replaces core `BlockSparseAttention` `SparseAttnPatch.dense_reason` on Director-rendered models with a truthiness-equivalent version that checks pure-CPU gates (`seamless_tiling`, `tokens < min_tokens`, `dense_blocks`) **before** `float(sigmas[0])` and caches that scalar read per `sigmas` tensor object. Core `dense_reason` reads `float(sigmas[0])` on a CUDA tensor on every H3 block (`h3_eligible`) and on every head chunk (`override` × `head_chunks`), forcing a full compute-stream `.item()` sync each time even when sparse is permanently disabled by `min_tokens`. Callers only branch on `reason is not None`; the string is log-only. `0` restores the stock method on next render call. Measured A/B on this box (12-24, full `H3Director` chain, 6 steps/segment, identical launch flags): stock `dense_reason` gave seg 1 median 50.0 s/step and seg 2 steps 0–1 of 90.41 / 90.78 s with GPU starved at 66.6–67.4 W (py-spy: 75.7% MainThread leaf samples at `dense_reason` line 101); with guard active seg 2 ran 47.15–49.14 s (median 48.6 s, GPU 108–114 W) and seg 3's first 5 steps were flat at 59.7–61.0 s (seg 3 has 50857 total tokens vs 46519 in seg 1). Remaining step wall time is dominated by core weight streaming (`pin_modules` → `read_file_to_device`): ~46.5 s of a 49 s step in seg 2 and ~57 s of a ~60 s step in seg 3, while physical disk reads were ~0 MB/s (pages already in OS cache). |
| `MARQUEE_MAX_PIN_GB` | off | GB > 0 | A/B knob for the core's pinned-memory budget ceiling, applied at import in `__init__.py`. v0.50.x sets `MAX_PINNED_MEMORY = ram × 0.40` on Windows; it caps core pin registration budgets and also feeds `pinned_hostbuf_size` (`min(model, cap) × 2`, passed to `HostBuffer` as `max_mmap_size` — a virtual address reservation ceiling, **not** a physical RAM pre-allocation), read **at call time**, so lowering the global before the big model stages shrinks that pin budget. Measured on this box: 32503 MB RAM → cap 13001 MB (startup line `Enabled pinned memory 13001.0`); on the 12-24 v16 run per-step medians climbed 50.7 → 83.3 → 151.3 → 369.0 s while available physical RAM stayed at 4.4–6.1 GB; calling `POST /free` on the idle queue raised available physical RAM from 6.67 to 22.12 GB and cut backend private commit from 19.73 to 5.15 GB (the unloaded cache was holding non-working-set pinned host RAM, not TE-only RAM). It does **not** touch `DISABLE_PINNED_MEMORY`; `0`/unset leaves the core untouched. Lowering the ceiling is not automatically faster (smaller pinned pool → more unpinned copies), so it is an A/B knob, not a default.
| `MARQUEE_VRAM_PRESSURE_GB` | `1.5` | 0–4096 | **Warning floor only — never blocks a render.** Before each segment that is actually going to be rendered, the chain reads free VRAM (`comfy.model_management.get_free_memory`, i.e. what the driver has left *after every other process on the box*) and logs one line when it drops under this floor. Added after 2026-12-05, when segment 3 sat for 53 minutes with zero log lines and zero bytes written: `system_stats` reported `vram_free` 303 MB of 8188 MB while `MiniMaxH3` needed ~20 GB staged through dynamic VRAM loading. Nothing raises in that state — the allocator spins, the GPU idles at 24 W, and the only user-visible symptom is "this round is slow". `0` disables the note. A VRAM reading that cannot be taken (no CUDA, older core) stays silent: *not measured* is not *0 MB*. |
| `MARQUEE_PHASE_MAX_LIVE_S` | `14400` | ≥60 | Wall-clock ceiling after which the progress heartbeat treats a segment's phase as orphaned: it logs the clear and broadcasts one `idle`. A phase spans a **whole** segment (conditioning → sampling → AV decode → QC), not just sampling — a measured 8 GB segment ran 63 minutes (29 min of 20-step sampling + 34 min decode), so the old 3600 s cut off a render whose GPU was still at 100 %: the panel said "not running" and `elapsed` froze. That is a false report about live work, which is worse than a stale phase lingering. Raise it on slower cards or bigger canvases; the normal path clears the phase in `finally` anyway. |
| `MARQUEE_SLOW_PHASE_S` | `1800` | ≥60 | After a phase has been live this long, the heartbeat also writes a line to the **text log** (the panel has been broadcasting `elapsed` every 4 s all along; the file used to say nothing between the segment's start and end). The line names what is measured — phase wall-clock, the core's own `step i/N` from `comfy_execution.progress`, and free VRAM — and whether the step counter moved since the previous note. Added after 2026-12-05: segment 3 sampled from 19:50:33 to 21:12:43 with **zero** log lines while it was in fact advancing (VRAM squeezed to 303 MB by other processes made the segment ~11× slower); with nothing in the log, "slow" and "dead" are indistinguishable, and the cost of that guess is interrupting a render that was nearly done. A step reading that cannot be taken is printed as *not measured*, never as step 0. |
| `MARQUEE_SLOW_PHASE_REPEAT_S` | `600` | ≥5 | How often `MARQUEE_SLOW_PHASE_S` re-states itself per node — also the window over which "the step counter did not move" is judged. From 2026-12-05 (round 8) the same line also carries **seconds per step and an extrapolated remaining time**: on the first note it is the whole-phase average (`elapsed / step`), afterwards the delta between two notes — because during those 82 minutes nobody, including the API, could answer "how much longer". When the step counter cannot be read, or has not moved, no speed figure is invented. |
| `MARQUEE_STEP_CLOCK` | `1` | `0`/`1` | In-segment denoise wall clock (`stepclock.py`, wrapped around `model_function_wrapper`). `1` logs, per segment: the real seconds of every denoise call, a **mid-run** ⚠ once when the slowest step exceeds `STEP_SLOW_MULT = 2.5`× the fastest (with a 30 s absolute floor so 2 s → 6 s jitter stays quiet), and a closing `步时 …` line carrying min/median/max plus the measured **video-token band** from `costmodel`. `0` disables it entirely — no `model.clone()`, no wrapper, not one bit of behaviour change. Measurement only: it never skips a step, never syncs CUDA, never edits tensors, and chains *outside* an existing TeaCache wrapper instead of overwriting the single `model_function_wrapper` slot. Added 2026-12-11 because the 345-frame tier burned 44 → 687 → 477 s per step and, with tqdm absent from `comfyui_perf.log`, the only readout came **after** the segment — 2 h later. Same 2.5× threshold now also drives the existing `本段实测` line in `nodes.py` (one definition, not two). |
| `MARQUEE_COST_DEBUG` | `0` | `0`/`1` | `1` makes `stepclock.observe` log, once per segment, the **tensor shape it actually sniffed** and the video-token count derived from it (`成本 一采：摸到的张量 shape=… → 视频 token …`). Added 2026-12-13 after the six-segment batch labelled *every* segment `paged` and predicted 「至少 78 分钟」 while the same log line measured 30–62 s/step: the reported readings were 0.97–1.48 M tokens, but the session's own `seg_NN.tail.latent.safetensors` is `[1, 24, 12, 28, 50]` (800×448 → 16× VAE → 350 tokens per latent frame), so a 294-frame segment can only be ≈26 k tokens — inside `LINEAR_VIDEO_TOKENS`. The number `_latent_of` picks is therefore not the video latent. Out-of-range readings are now refused rather than trusted: `costmodel.scale_doubtful()` (tokens > `MEASURED_TOKEN_CEILING × 8`) makes `advice()` and the closing `步时 …` line say 「不采信」 instead of quoting a band, and suppresses the `slow > per_step × 2` alarm, which a bogus 468 s/step baseline had silently disarmed. Read-only; no sampling path changes. |
| `MARQUEE_MAX_GEN_SECONDS` | `15.0` | **only lowers** the 15 s cap | Per-segment generation ceiling, read once in `storyboard.gen_limit()` so the ruler (`shot_plan`) and the stop gate (`director._oversize_guard`) cannot drift apart. Values `>= 15.0`, `<= 0` and unparsable strings are ignored (widening the cap would cross the model's own generation ceiling, which is what `content_short_seconds` exists to report). **★ 2026-12-12: a shot that no longer fits is a hard error, not a split.** `_plan_script_shots` plans exactly one segment per authored shot — no splitting, no coalescing, no ±3 s boundary sliding — and `_oversize_guard` aborts the run naming the shots and the missing seconds. Two ways out, neither of them a node switch: rewrite that shot as two shots in the script (you pick the cut point), or raise/remove this variable and restart ComfyUI. Lowering it is still the lever against the paging cliff measured on 2026-12-05 on this chain: 192 frames = 433 s of sampling, 294 frames = 511 s, **345 frames = 4930 s** — 1.2× the frames for 9.6× the time, because segment length is not a linear cost term on a box that cannot hold the weights in RAM; it is the switch that decides whether paging starts. The 345-frame shot's decode tail was still running 120 min after ``segment 3`` (phase heartbeat, 12-11); an earlier "≈ 82 min" here was an estimate, not a measurement. What splitting *would* have bought, for reference only: 2 × 192 frames ≈ 35 min instead of ≈ 160 min for the same shot, each piece paying `fixed_tail_minutes()` (~4.25 min) plus one extra replay window. Whether a shot needs the author's attention is decided by `shot_plan`'s own `content_short_seconds` against a one-frame tolerance (`storyboard.CONTENT_SHORT_TOLERANCE`) — a raw seconds comparison cries over the grid's own snap remainder, and this film's 10.6 s shot (12.25 s with replay, 294 frames) is the case that proves it. |
| `MARQUEE_RESUME_ADOPT_SEED` | `1` | `0`/`1` | When 断点渲染 finds an already-rendered segment whose cache key differs **only** in the seed, adopt the recorded seed and reuse the file instead of burning the whole chain again. The seed is a `segment_key` component and `prev` chains every segment to the key before it, so one changed seed used to invalidate segment 1 and therefore every segment: measured on 2026-12-05, a 5-segment resume re-rendered all of them (`segment 1: 本次不复用 —— 缓存键对不上：种子 349836402982245 → 317020`) — about 30 minutes of GPU spent on clips already on disk, which is what "断点渲染没反应" actually was. Adoption is decided by `Session.cached` itself (the same predicate that makes the final hit/miss call), never by re-deriving key parts here, so a prompt/reference/model/`render`-identity change still re-renders as before. `director._why_not_reused` reads the same flag so the log cannot say "本次不复用" about a segment that is being reused. Set `0` for the strict rule (different seed = re-burn the chain); restarting ComfyUI is required either way. To take a genuinely new take on a new seed, use 全部渲染. |
| 每段真实耗时 (`wall`) | — | manifest 字段 | A rendered segment now writes its own wall-clock seconds into the manifest record and logs `本段实测 X 分钟（N 帧，Y 秒/帧）`. Reused segments keep the previously measured value (they burned no GPU this run); a segment never measured has **no field** rather than a 0. When the per-frame cost exceeds 2.5× the fastest segment already recorded in the session, the line says so and names the mechanism (weights moving between RAM and the page file) instead of leaving "is it slow or is it dead" to guesswork — `render` in the manifest was always a config fingerprint, never a timing, so the 2 h 39 m run left no per-segment cost at all. |
| `MARQUEE_COMMIT_FLOOR_GB` | `16.0` | 1–4096 | A **warning floor only — it never blocks a render**. 「H3 分镜提示词 PACK」 prints both memory axes at the start of every run (free commit / commit ceiling / free physical RAM) and flags the line when free commit falls under this floor. Added after 2026-12-05, when the chain died 2.6 s into `UNETLoader` with `OSError: 页面文件太小 (os error 1455)` while **15.3 GB of physical RAM was still free**: Windows charges weight allocations against **commit** (RAM + page file), and with an automatically managed page file that ceiling *shrinks between boots* — measured 59.7 GB on 2026-12-04 (a run that fit) down to 49.7 GB, the page file itself going 28.6 GB → 20.4 GB — because automatic sizing keys off page file *usage* (peak 6.6 GB, since weights that fit in RAM never touch it), not off the reservation the loaders demand. 16 GB is the smallest H3 UNet in this box's lineup (`…TurboFusion_realism_pruned_w6a8_g32` = 16.1 GB alone, while the same graph also pins `qwen3vl_32b…nvfp4_awq` 14.6 GB + `qwen3vl_8b_int8_convrot` 8.7 GB + both VAEs 3.2 GB). The same axis is what the inter-segment RAM guard reads now (`h3/vram.headroom_bytes` = min of the two), so a "there is plenty of RAM" reading can no longer authorise an unload the OS will refuse. |

The three `MARQUEE_DIALOGUE_QC_TAIL_RMS` / `_HALLUC_REV` / `_HALLUC_LP` rows rest on what
changed in how the tail is judged, and all of it is worth stating plainly:

* **A tail window never reads past the picture end.** The container audio of an H3 clip is
  longer than its picture (measured: 13.875 s of audio behind 12.250 s of picture, AAC
  block alignment at 307/22050), and concat keeps only `seconds − 1.625` of every segment,
  so that overflow is trimmed away and never reaches the finished film. `scan` transcribes
  `[dur − tail_s, dur]` and reports the overflow separately (`seam_overflow_s` /
  `seam_overflow_text`) — visible, never judged. Before this, a report saying the window was
  `[10.625, 12.250]` had actually transcribed `[10.625, 13.875]`, and one segment was
  re-rendered on GPU (~14 min) over a sentence living entirely in audio the audience never hears.
* **A downgrade stays visible.** When the audibility floor or a control leg fires, the
  verdict becomes `clean` while the original reading, both control readings and the reason
  remain in the report (`tail.measured_extra_speech`, `tail.asr_hallucination`) and in the
  log line. A silent downgrade is the same blind spot as a false positive, with the extra
  cost that nobody can audit it afterwards.
* **A downgrade never erases the measurement.** Reversal-invariance says *those words are not
  speech*; it does not say *nothing is audible there*. v7 seg_01 is the case that keeps the
  two apart: its no-dialogue window reads `字幕by索兰娅` at RMS 0.2336 (−12.7 dBFS) — inside
  the range real lines occupy — so when the reversal leg downgrades an audible window, the
  reason line appends the measured level and the report item carries the span
  (`无台词段 7.00–8.00s …`), and `asr_hallucination()` returns `audible`. Re-measured on the
  delivered files (`diag/halluc_guard.py`, 2026-12-13): v9 seg_02 `exhausted → clean`,
  v7 seg_02 `exhausted → clean`, v7 seg_06 `mismatch → clean`, v7 seg_01 keeps its audible
  reading inside the `skipped` line.
* **The manifest's one-line reason is a soft budget.** `dialogue_qc.reason()` drops whole
  *report-only* clauses when a line exceeds `REASON_LIMIT`, and never cuts inside a judgment
  clause — an over-budget judgment line stays over budget rather than ending as
  `…；画面外接缝 1.625 s 有转写 '字幕by`. That dangling half-clause is what the old
  `summary(...)[:200]` in `nodes.py` produced, and it reads as "extra speech confirmed,
  reason elided".

### A LoRA on one shot

**H3 渲染单段** has an optional `model` input. Wire one in and that segment
renders on it instead of the model on **H3 链路设置**; leave it unconnected and
nothing changes. There is no LoRA widget on the node, because ComfyUI already has good
LoRA nodes and this way you get all of them:

```
Load Diffusion Model ─┬─ LoraLoaderModelOnly (turbo) ─┬─ H3 链路设置 . model
                      │                               ├─ H3 渲染单段 2 . model
                      │                               └─ LoraLoaderModelOnly (dance) ─ H3 渲染单段 3 . model
```

Two things to hold on to:

**Chain the turbo LoRA through, don't replace it.** The input swaps the model out
rather than adding to it, so a segment handed a bare checkpoint samples on 4-step
sigmas without the LoRA those sigmas exist for — 4 steps of a 20-step model, which
looks like a render that gave up half way.

**MODEL only.** H3 LoRAs are diffusion-side; there is no CLIP input here, and routing
one through Qwen3-VL is not what they are trained for.

Changing a LoRA or its strength re-renders that segment and every segment after it even
with `resume` on — the cache key reads the model's patch list, so it sees the swap. That
is also the cost: a style LoRA dropped onto shot 2 of a six-shot take re-renders five
shots. Settle the take first, then decorate.

---

## It resumes, and that changes how you work

Every finished segment is written to `output/h3_continuous/<剧本名>_vN/`（一级）:

```
seg_01.mp4          the segment
seg_01.frames.mkv   lossless pixel cache — only when 段缓存像素 = ffv1 (see the knobs)
seg_01.tail.mp4     the clip segment 2 opens on
seg_01.tail.wav     that clip's soundtrack, sample-exact
manifest.json       what was rendered, and the fingerprint of each segment
storyboard.json     剧本存档节点写的清洗后分镜 JSON
<剧本名>_vN.mp4       the joined cut — 名字永远等于它所在的目录名
```

`<剧本名>` 取自 PACK 头部的 `Project`（源视频模式下取视频文件名），`vN` 取自
会话名控件（填 `v5` 即 `<剧本名>_v5`）；会话名留空时自动取下一号，所以**同一部剧本每次全新渲染都会另开一个 `_vN`**，
上一版的产出原封不动还在。两个名字都由 `session.resolve_session_dir()` 一次算定。

A sidecar and its mp4 are always written together or not at all, and the join reads a
sidecar only when it decodes to exactly the frame count the mp4 reports. A missing,
unreadable or short `.frames.mkv` falls back to that segment's mp4 with a warning — it
never silently shortens the film.

**Each shot is its own node execution**, not one loop hidden inside a container node, so
`seg_03.mp4` and `manifest.json` are both written to disk the moment segment 3 finishes —
not when the whole chain finally does. Wire a Preview Video node (or anything else) to
any segment's `video` output and it plays as soon as that one segment is done, while
later segments are still rendering. The manifest is rewritten after *every* segment, so
even a hard kill — not just a clean interrupt — leaves it exactly matching what is on
disk: the next queue never re-renders something that actually finished.

Reused segments still post a thumbnail on their node, so a resumed run visibly walks
through what it is keeping.

Re-running reuses everything that has not changed. A segment's fingerprint includes the
fingerprint of the one before it, so:

* Edit **segment 3's prompt** → 3, 4, 5… re-render. 1 and 2 are reused untouched.
* **Interrupt** mid-chain → the next run picks up at the segment that was in flight.
* Change the resolution, the sampler or the LoRA → everything re-renders.
* Change **only `chain_seed`** → the segments already on disk are *kept*, and the run
  continues where it stopped. The seed is part of the fingerprint, but a reused segment
  is never sampled, so its seed cannot change this run's picture; refusing to reuse one
  used to re-burn the entire chain (measured: 5 segments, ~30 min of GPU on clips that
  were already on disk). `MARQUEE_RESUME_ADOPT_SEED=0` restores the strict rule, and
  全部渲染 (resume off) always re-takes everything on the new seed.
* A segment that is on disk but missing from the ledger is backfilled (`recovered`) and reused
  only when nothing has been re-rendered during this run **and** the segment before it on disk
  is not *newer* than it. Reusing the seed keeps the chain alive, so those backfilled records
  get consulted more often — and a file whose predecessor was re-shot afterwards continues an
  **earlier take**, which would splice two generations at the seam. That one segment re-renders
  instead, with `resume: seg_NN 是磁盘补齐的，但它前面那段比它更晚重拍` in the log.

Swapping the checkpoint file for a *different file of the same architecture* is the one
change the fingerprint cannot see. Rename the session or turn `resume` off when you do
that.

Need to add more shots to a session that already finished? **H3 Load Session**'s `chain`
output wires straight into another **H3 渲染单段**'s `chain_state` input, same as
chaining live segments — it renders on, without touching what is already there.

---

## Repairing one bad shot

It is already on the canvas, in the **B - REPAIR** groups below the chain, shipped
**bypassed** so it costs nothing until you want it. To switch over: select the repair
nodes and press **Ctrl+B** to un-bypass them, then select the shots in group **A** and
**Ctrl+B** those off. Run with both halves live and you render — and pay GPU time for —
both.

It shares the **H3 链路设置** node with the chain, so the models, sampler, canvas
size and `chain_seed` are already the ones your session used. They have to be.

One segment came out wrong — a fluffed line, a hand through a lamppost. Normally
re-rendering segment N changes its ending, so every segment after it stops joining and
has to be re-rendered too. On a seven-shot chain, fixing shot 2 costs you six renders.

**H3 修复单段 pins both ends.** The opening is pinned to the previous segment's
handoff clip; the ending is pinned to *the very clip the next segment already opens on*.
The replacement lands between two fixed points and nothing downstream moves.

1. Type the `session_name` into **H3 Load Session**. It prints what is in that session.
2. Set `segment_number` (1-based, matching `seg_NN.mp4`).
3. Rebuild that shot on the **H3 修复单段** node — same references, same length,
   fixed prompt.
4. Run. The old file is kept as `seg_NN.replaced.mp4`, the node's own `video` output
   plays the replacement immediately, and the whole cut is re-joined.

Two details worth knowing:

* The pinned ending is anchored as **picture only**. Its audio comes from the render you
  are throwing away, and re-anchoring that would drag back exactly what you are
  removing. (This is not hypothetical: it is how a shot with no dialogue of its own ends
  up replaying the previous shot's lines.)
* `seg_NN.tail.mp4` is deliberately **not** rewritten. It is what segment N+1 actually
  opens on, and the repair was pinned to it.

**Rendering an arbitrary set of segments (Director).** Set `run_segments` — or the
director panel's **选择渲染段** field — to a list such as `1,3` or `1,3,5-7` and only
those segments are re-rendered; every other segment is reused from disk untouched.

Each selected segment goes through the same double-ended pinning described above, which
is what makes an *arbitrary* set safe: because both ends are pinned, re-rendering
segment 1 does not invalidate segment 2's cache, so there is no seam drift.

> **Changed in 2026-09-19.** `run_segments` used to degrade to "re-render from the
> lowest selected segment to the end" — `1,3` on a four-shot chain re-rendered 1, 2, 3
> and 4. That was a consequence of the causal coupling, not a policy: segment N+1 opens
> by replaying segment N's tail, so re-rendering N without pinning makes N+1's cached
> opening stale. Double-ended pinning removes the coupling, so the list is now taken at
> face value.
>
> Prerequisite: the session must already have been rendered once, so the neighbouring
> segments' handoff clips are on disk.

Leave `pin_ending` on. Turn it off only for the last segment, or when you mean to
re-render everything after this one — the node will tell you what that invalidated.

---

## 导演包：把一部剧交给别人 / 换台机器

分镜提示词 PACK 与「这个剧本该喂哪几张参考图」分散在两个地方：PACK 原文在一个
文本框里，参考图在画布的一排 **LoadImage** 节点上。**导出导演包**把两者连同样
由服务端按存档节点同源函数生成的 `storyboard.json` 打成一个 `.hpack.zip`，
**导入导演包**拆回来 —— 借鉴 `AIMixer/ComfyUI_MiniMaxH3_Director` 的 `director/pack.py`，
包格式与安全纪律（zip 路径穿越 / 条目数 / 解压总量 / 单文件大小 / 扩展名白名单）
照搬它的做法，测试见 `tests/test_pack_io.py`。

包结构（ASCII 路径 —— Windows 下中文条目名会在某些解压工具里乱码，故统一英文）：

```
pack.json            格式 / 版本 / 剧本名 / 会话名 / 段数 / 时间戳 / 槽位表
storyboard.json      与「H3 剧本存档」同款，「H3 剧本读档」直接吃
script.txt           PACK 原文（六段格式源文本）
refs/Picture1..N     参考图，槽位号 = 提示词里的 <Picture N> = ref_image_(N-1) 口
```

两个按钮在导演面板「功能规划」那一行的工具栏右侧。**导出**收集当前 PACK 原文与
各 `ref_image` 槽位实际接的图（后端只认 tensor，认不到文件名，所以由面板读
LoadImage 的 `widgets_values`）；zip 经 `/h3/pack_download` **分块流式**下发
（Windows 上 FileResponse 会给 200 + 空 body，浏览器存出 0 字节坏包）。
**导入**解到 `input/h3_director_packs/<包名>/`，`storyboard.json` 写进它真正的
会话目录（`h3_continuous/<剧本名>/<版本名>/`，与渲染产物同目录），参考图按槽位
**自动回填 LoadImage 节点**（节点上可 Ctrl+Z 撤销）；没接线槽的图会在提示里报
`written/total`，剩下的自己拖。成片与分段 mp4 **不进包** —— 那是 GB 级产物，
包的意义是“复现一份渲染所需的最小材料”。

---

## Writing the prompts

H3's reference format wants six sections: `subject_definitions`, `summary`,
`retention_analysis`, `detailed_description`, `overall_soundscape`,
`non_diegetic_music`. Every segment in the shipped workflow carries a real one.

What matters for *chaining*, beyond the two rules at the top:

* **Repeat the camera and lighting rules verbatim** in every segment. Not paraphrased —
  word for word. That repetition is what keeps the look identical across the joins.
* **Restate the subject definitions in full** every time. A segment is generated on its
  own; it knows nothing about the last one except the frames you pinned.
* Add a line telling the shot to *continue* the pose it inherits: "holds the exact body
  pose, head angle, gaze direction and facial expression carried in by the replayed
  opening, continuing them without any reset."
* Set `non_diegetic_music` to `N/A` and score the finished cut in post. Independently
  generated music beds will not match across a join.

For dialogue: speakers must face the lens, delight belongs in the eyes and brows (a held
smile is an open mouth that overrides articulation), and gestures go *after* the line —
under it, the motion budget goes to the gesture and the mouth freezes.

The three shipped prompts show all of the above in one place — the repeated blocks, the
replayed openings, and the sing-then-move alternation that keeps the mouth and the body
from competing. The reasoning behind each choice is written up in
[`tools/kate_stage_prompts.py`](tools/kate_stage_prompts.py).

### Twenty seven worked examples

[`prompts/`](prompts) holds every prompt behind the takes in the video walkthrough, one file
per render, copied byte for byte from what was sent rather than tidied up afterwards: a
seven-render walk down Market Street built twice at two resolutions, a four-render piece to
camera, a six-render one, and the three-render stage song that ships as the example workflow.

Each folder carries a README with the thing a prompt cannot carry itself — **which reference
image was wired into which `<Picture N>` slot**. Those numbers are positional, taken from the
order the images enter the node, so a prompt read without that table has unresolvable
references. Seeds, frame counts and handoff lengths are in the same tables, and the reference
images are in each folder's `refs/`.

---

## The nodes

（ID ↔ 中文名 ↔ 产出目录 的权威对照表在文首[「节点命名与产出目录」](#节点命名与产出目录唯一对照表)；
下面只说各自干什么。）

| Node | Does |
| --- | --- |
| **H3 链路设置** `H3ChainSettings` | Models, sampler, canvas, seed, session name and script name in one bundle. Every other node here takes it. |
| **H3 导演** `H3Director` | The one node most workflows use: a script (`shots_json`) plus reference media in, a finished timeline and a single continuous cut out — render, seam, export and report all in a single pass. `refine` and `face_refine` are optional inputs; leave them out and the Director renders exactly as it always did. |
| **H3 分镜提示词 PACK** `H3PromptPackParser` | Turns a PACK script into `shots_json`, validating it as it goes. |
| **H3 剧本英译** `H3ScriptTranslate` | Chinese script → one English version, with three fallbacks (self-check → re-translate → salvage) so a failed call never silently drops a line. |
| **H3 二采精修** `H3Refine` | Optional second sample pass and/or ComfyUI v0.50 native 3D latent upscale (`MiniMaxH3LatentUpscaleWithModel`). Wire `sigmas` (a `denoise` < 1 schedule) and/or `latent_upscale_model` + target `upscale_width`/`upscale_height`, then connect `refine` into the Director. |
| **H3 脸部修复** `H3FaceRefine` | Optional face pass: tracks and crops each face, re-samples it, stitches it back, and fades the join so the seam does not step. **Quality self-check** is on by default — see below. |
| **H3 剧本读写** `H3StoryboardIO` | Unified save/load node (`mode=save` / `mode=load`) for `h3_continuous/<剧本名>_vN/storyboard.json`. |

> `H3 Chain to Video`, `H3 Load Session`, `H3 Shot Board`, `H3 Shot Renderer`,
> `H3 Segment Timeline`, `H3 Shot Prompt`, `H3 Script Batch Render` and
> `H3 Script Repair Segment` were removed on 2026-09-20 — the Director replaced
> all of them. `H3RenderSegment` and `H3RepairSegment` still exist as classes
> and are called by the Director internally, but are not registered as nodes.

### Face quality self-check

H3 renders a face as a smear whenever the head is a small fraction of the frame —
a property of head-size-in-frame, not of resolution, so it survives 720p and up.
`H3 脸部修复` fixes that by cropping the face to fill the canvas and re-sampling
it. The trap is that nothing in that chain looks at the result: `denoise` goes up
one notch, the face turns to wax, and the pipeline carries on regardless.

**质量自检** (Quality self-check, default **off** in the node, on from the panel)
closes that loop. After each pass it measures the result against the *same frame
before the pass* — deliberately not against your reference image, because the job
is to make this face clearer and more like itself, not to turn it into someone
else's:

| Measure | Catches | Needs |
| --- | --- | --- |
| High-frequency energy, before vs after | the face was smoothed into wax | — |
| ArcFace cosine (InsightFace) | the face became a *different* person | `insightface` |
| Adjacent-frame cosine | the face is boiling frame to frame | `insightface` |

A failed pass is retried with a fresh seed (multiplicative jump — adding a
constant yields highly correlated samples) and progressively lower `denoise`,
up to the retry cap. If every attempt fails, the **best** attempt is kept, not the
last, and the run report says which attempt won and why.

If `insightface` is missing the check degrades to the pixel measures rather than
failing — it still catches the wax-face case, it just cannot see identity drift.
ArcFace runs on CPU on purpose: it shares `onnxruntime` with ComfyUI, and a
second CUDA session on the same GPU either fights for VRAM or **silently falls
back to CPU**, turning a few seconds of measurement into minutes with no error.

**Adaptive denoise** (on by default) picks the strength from how large the face
actually is. A small face has no detail worth keeping and needs a near-full
repaint; a large close-up already has real detail and the same strength would
rewrite it into someone slightly wrong. One global value cannot serve both.

The chain calls ComfyUI's own `MiniMaxH3ReferenceToVideo`, `MiniMaxH3AddGuide` and
`SamplerCustomAdvanced` rather than reimplementing them, so a ComfyUI update carries
straight through.

---

## The panel

The Director panel is not a stock ComfyUI widget stack. It is built on Apple's
**Liquid Glass** design language — the iOS 26 / macOS Tahoe material introduced at
WWDC25 (Session 219, *Meet Liquid Glass*) — applied to a ComfyUI node.

![the director panel](docs/director-panel.png)

### The rules, and where they land

Apple's guidance is unusually specific, so the panel implements it literally rather
than approximately:

| Apple's rule | In the panel |
| --- | --- |
| *"Liquid Glass forms a distinct functional layer for controls and navigation elements… Don't use Liquid Glass in the content layer."* | Glass appears only on functional overlays: the reference-image hover card, the PACK preview, the right-click menu, the `@`-mention popup, the floating segment bar. Thumbnails, video and prompt text — the **content** — are never put behind glass. |
| *"The regular variant blurs and adjusts the luminosity of background content to maintain legibility."* | `blur(12px) brightness(.94) saturate(165%)`. The `brightness` term is not decoration — blur alone still leaves white text unreadable over a light background. |
| *"If the underlying content is bright, consider adding a dark…"* — Apple's one hard number | A **35 %** black dimming layer. It is the only literal percentage in the documentation, and it is implemented as one. |
| *"Use Liquid Glass effects sparingly."* | Buttons carry **no** `backdrop-filter`. They already sit on a glassy section, so a second blur would be glass-on-glass — which Apple explicitly warns against. They are *pressed into* the glass instead: translucent fill, 1px top highlight, no blur. |

### The three visual signatures

* **Specular rim** — a 1px light line on the top edge and a 1px dark line on the bottom.
  That is what reads as thickness: light comes from above. Two strengths, `.14/.28` for
  small elements and `.20/.30` for large floating layers, because a bigger surface needs
  a stronger highlight before the eye registers it at all.
* **Saturation pull** — `saturate(165%)` lets the glass take on the colour behind it.
  This is what keeps it from reading as a fixed grey rectangle; the panel tints with the
  canvas underneath it.
* **One easing curve** — `cubic-bezier(.32, .72, 0, 1)` for every transition, Apple's
  preferred decelerating curve. `ease` and `linear` both feel mechanical beside it.

Corner radii run as a single graded scale — `6px` controls, `7px` inputs, `10px` cards,
`12px` panels, `999px` pills — rather than each element choosing its own number.

### Accessibility is a constraint, not a patch

Liquid Glass is defined to respect the system's accessibility settings. The CSS
equivalents are wired across **every** floating layer, not just the obvious one — miss
one and turning a setting on leaves you with a panel that is half opaque and half
transparent:

| Setting | What the panel does |
| --- | --- |
| **Reduce Motion** | Every transition and animation drops to `0.001ms`; glass stops morphing and pulsing, hover states stop translating. |
| **Reduce Transparency** | `backdrop-filter` is removed and glass becomes near-opaque `rgba(18,18,20,.96)`. Pressed controls get a more solid fill so they stop reading as "dirty" against it. |
| **Increase Contrast** | Glass darkens to `rgba(0,0,0,.78)`, edges gain a 1px white inset, text goes to pure white, and the timeline dots gain a white ring. |

### Why it lives in a token layer

The first pass had Liquid Glass on one card with the numbers inlined. Spreading it to
twenty sections that way guarantees drift — twenty independent `rgba()` values that
disagree within a month. Everything now comes from `--h3d-glass-*`, `--h3d-rim-*`,
`--h3d-tint-*`, `--h3d-r-*` and `--h3d-ease`, so changing the material is one edit.
`-webkit-backdrop-filter` is written alongside `backdrop-filter` for WebKit and older
Chromium builds.

> This layer is **not** derived from upstream. The chaining engine and the node set come
> from [`loopforge0/ComfyUI-H3-Continuous`](https://github.com/loopforge0/ComfyUI-H3-Continuous);
> the panel's interface is this repository's own work.

---

## Troubleshooting

**Clicking 断点渲染 does nothing, and the pony on the timeline stops walking.** Both are
the panel, not the render. The 2026 frontend's `app.queuePrompt` pushes the prompt into
`app.queueItems` and then `return false` whenever its queue pump is busy — which it always
is during a render. The panel read that return value as *rejection*: a false 「排队失败」
notice plus `setPony(false, …)` freezing the animation while the segment kept burning
normally (`/h3/status` says `active: true`, `/h3/session` keeps counting). It now measures
the queue instead of trusting the return value, re-arms the animation when a frame has not
painted for 6 s (a background tab gets throttled by the browser; 减少动画 in the OS does the
same, and now says so in the console), and cannot let one exception inside the frame
callback kill the whole `requestAnimationFrame` chain. Hard-refresh the tab (Ctrl+F5) to get
the new JS. If the log line right after the click reads
`本次不复用 —— 缓存键对不上：种子 …`, the render *is* running, it just started over — see
`MARQUEE_RESUME_ADOPT_SEED` above.

**Segment 1 renders, segment 2 dies with `shape mismatch: value tensor of shape
[A, 96] cannot be broadcast to indexing result of shape [B, 96]`.** Your ComfyUI is
half updated. Segment 1 pins nothing, so it never touches the code that is wrong;
segment 2 opens on a 39-frame handoff, and a core from before `MiniMaxH3AddGuide`
(ComfyUI 0.34.0) reserves room for **one** latent frame of guide however long the guide
actually is — so twelve frames' worth of rows go into a slot sized for one, and torch
says so.

The odd part is that such a core cannot have `MiniMaxH3AddGuide` at all, and this pack
refuses to load without it. Both arrived in the same commit. So if you are seeing this,
`comfy_extras/nodes_minimax_h3.py` updated and `comfy/ldm/minimax/model.py` did not.
Update ComfyUI, restart it fully — not just "reload the frontend" — and check:

```bash
grep "vt = video_latent.shape\[2\]" ComfyUI/comfy/ldm/minimax/model.py
```

One line back means you are fixed. Nothing back means the file is still the old one; if
it prints the line and the error persists, delete `ComfyUI/comfy/ldm/minimax/__pycache__`
and restart. From this version on the pack checks for this before it starts sampling, so
you get this explanation instead of a tensor shape, in the first second rather than the
fifth minute.

**A later segment replays the previous segment's dialogue.** The handoff clip's audio is
longer than its video. A guide's audio is cropped against the *target's* remaining
duration, never against the picture beside it, so an over-long soundtrack gets anchored
whole. On the pixel path the pack writes handoff audio as a sample-exact sidecar WAV
precisely to stop this — check that `seg_NN.tail.wav` exists next to `seg_NN.tail.mp4`.
On the latent path the audio tail is cut on the 40 Hz latent grid and cannot run long
in the first place.

**The join stutters.** The replayed opening is not being dropped. Only **H3 Chain to
Video** knows how many frames to cut off each segment; joining the `seg_NN.mp4` files by
hand in an editor will repeat 1.6 s at every cut.

**File → Open does nothing and the canvas stays blank.** A **ComfyUI-Manager** bug, not
this pack. Manager patches `app.handleFile` — the code behind File → Open *and*
drag-and-drop — and reads `.datetime` off the first value in the file; when that value
is `null` it throws inside an async callback, so the open silently never happens, with no
error toast. It hits any workflow whose `id` is `null`, which is every workflow ComfyUI
itself saves. The workflow here ships with a real `id` and is unaffected. For any other
file that will not open: load it from the **Workflows sidebar** instead (that path skips
Manager's hook), or set its `"id"` to any string.

**The workflow opens but the canvas looks empty, or the nodes are unreadable grey
boxes.** The graph is off-screen or zoomed out. Press **`.`** (period) with nothing
selected — that fits the whole workflow to the window. A workflow stores its own saved
viewport, so this is about where you are looking, not whether it loaded; the node count
bottom-left tells you what is actually there.

**The model dropdowns are empty, or say `null`.** ComfyUI has not seen the files yet.
Confirm each one is in the exact folder from the table above — not a subfolder — then
press **R** on the canvas to refresh, or restart ComfyUI.

**The nodes show up red, saying "missing node types".** The pack is not loaded. Check
that the folder you cloned sits directly in `ComfyUI/custom_nodes/`, and look at
ComfyUI's startup console for an import error from `ComfyUI_Marquee_Director`.

**Everything re-renders every run.** Something in the fingerprint moved — most often a
seed widget set to randomize somewhere upstream, or a resolution change.

**Out of memory partway through a long chain.** Drop `unload_every` (advanced) to `1` so
the models are released after every segment instead of every two. It costs a full model
reload before each segment starts, so go back to `2` once the chain fits. `0` disables
unloading altogether.

> **Can't tell whether it took effect?** Every run now announces the policy once at the
> top (`unload_every=2 (every 2 segments); N segments in this run`) and logs a verdict
> after every segment — `未到点 -> 保留模型（距上次卸载 1 段）` or
> `到点 -> 卸载模型、清显存（计数器归零）`. Read those lines before concluding the
> switch is broken: with the default `2`, **nothing is unloaded after the first
> segment**, which is exactly the intended behaviour, not a failure.

> **⚠️ Unloading drops the RAM-resident copy of the weights too.** `unload_every` frees
> **both** VRAM and RAM: `unload_all_models()` moves the model off the GPU, and
> `cleanup_models()` + `gc` releases the weights from RAM, so the next segment re-reads
> them from disk. This pack's weights are roughly 49 GB (UNet ~20 GB + text encoder
> ~26 GB). On a box with 40 GB of RAM that reload does not fit, and a run was observed
> to **spin at 100% CPU with zero disk I/O for 15+ minutes** and never recover.
>
> Because of that the node has a **RAM guard**: before dropping the weights it measures
> free physical memory and the size of what is resident. If the weights cannot be read
> back, it frees VRAM only, keeps the weights in RAM, and logs
> `⚠ 跳过本次内存清理：…` — the chain keeps going instead of hanging. So `unload_every`
> now means "free as much as is safe, then carry on with the remaining segments".
>
> ComfyUI 0.36 already moves weights between VRAM and RAM on its own (`DynamicVRAM
> support detected and enabled`), so on a small box `0` is both safer and faster: the
> per-segment hygiene — `gc`, dead-slot eviction, `soft_empty_cache` — still runs every
> segment, it simply never throws the weights away.
>
> ★ 2026-10-14 起段间清理多一步 `comfy.model_prefetch.cleanup_prefetch_queues()`
> （借鉴 `AIMixer/ComfyUI_MiniMaxH3_Director` 的 `vram_cleanup`）。节点自己的
> finally 只清一次预取队列，而 Director 在**一次执行内循环每一段**、每段都要再过
> 26 GB 文本编码器；队列不清，后续段对权重的读取会退化成同步 host-to-device 拷贝。
> 拿不到该入口的旧 ComfyUI 上静默跳过，不影响其它清理。
>
> If you do want periodic unloading (for example a machine with 64 GB+ of RAM), raise it
> gradually and watch the reload, not the VRAM number.

> **Renamed in 2026-09-19.** This used to be the boolean `unload_models_after` (on = every
> segment, off = never). It is now the integer `unload_every`: `1` is exactly the old
> "on" and `0` exactly the old "off", so old workflows keep their behaviour; the new
> default is `2`. The bundled templates were then normalised to `2` as well — including
> the ones that stored `false` — so every shipped example unloads after two segments.
> Workflows you authored yourself were left untouched.

**A segment errors and the run stops.** Everything already finished is on disk and in
the manifest — written after every segment, not just at the end — so fixing the problem
and re-queueing resumes from the segment that failed.

**Three things render fine and are still wrong.** ComfyUI's core only snaps the frame
count onto the `17k+5` grid (`align_frame_count`) and the canvas onto multiples of 32
(`adapt_canvas`). Its `length` socket accepts up to 3600 and `adapt_canvas` resolves any
aspect ratio at all, so the following three limits are enforced nowhere and fail
silently. The run report names each one. **The first two are advisory only; the third
now rewrites the segment length** — see the note under the third item.

- **Canvas outside `1:4 – 4:1`.** That is the aspect range the released checkpoint was
  trained over (diffusers' `MINIMAX_H3_MIN/MAX_ASPECT_RATIO`). A 8:1 canvas still
  samples — composition and anatomy are what break, and you only see it in the finished
  cut. Landscape is `960×544`, portrait `544×960`.
- **A segment longer than 362 frames.** The trained ceiling is 362 (15.083 s); core's
  3600-frame socket is not. Longer is untested rather than forbidden. Split it into two
  segments joined by a handoff instead.
- **A segment length that is on the video grid but not on the audio clock.** Video is
  24 fps and the audio latent is 40 Hz, so the two only divide exactly when the frame
  count is a multiple of 3. `158` frames is `6.583 s` of picture but `263` audio steps —
  `6.575 s`. Each seam is off by 8.3 ms, in the same direction, and it accumulates;
  lip-sync tolerance is around 100 ms. Only **39, 90, 141, 192, 243, 294, 345** frames
  satisfy both clocks below the ceiling (362 itself does not), and above the ceiling the
  grid simply continues `+51` at a time.

  > **Changed 2026-10-18 — this one is no longer advisory.** Segment lengths used to be
  > snapped to `17k+5` only, and a real 10-shot chain was rendering with 8 of 10 shots
  > off the audio clock for a cumulative **+41.67 ms** of seam drift. Segment length now
  > goes through `chain_length` (`39 + 51n`) in `marquee_director/core/grid.py`, mirrored on the parse side
  > by `chain_seconds` in `prompt_pack.py` so the prompt timeline and the real frame
  > count stay one source. **Cost:** a segment may now gain up to **50 frames ≈ 2.08 s**
  > (it was 16 frames ≈ 0.67 s). On the 汴京军议 v9 chain this moved 2090 → 2277
  > generated frames (+7.79 s) and the accumulated seam drift to exactly **0.00 ms**.
  > Because every frame count changed, **existing segment caches no longer match and the
  > chain re-renders.** Handoff/replay windows deliberately stayed on the `17k+5` grid —
  > a 1.6 s replay is 39 frames, already on both grids, and forcing a custom 2.0 s
  > replay onto the chain grid would stretch it to 90 frames.

The warning text is `分镜 N：…`; the rules live in `marquee_director/core/grid.py`
(`chain_length`, `on_both_clocks`, `chain_lengths`, `audio_clock_error_ms`,
`MIN_ASPECT_RATIO`) and are covered by `tests/test_h3_limits.py`.

**The log says brightness swings inside a shot (`镜头内亮度来回摆`) — is that flicker?**
Maybe not, and which it is decides whether anything can be done about it.
`lighting_stability` now fits each frame's 8×8 block means against the previous frame as
`B_t ≈ g·B_{t-1}` and reports three numbers: `flicker_gain_steps` (the whole picture was
scaled brighter/darker), `flicker_motion_steps` (blocks moved on their own — a camera move
or a new angle) and `flicker_gain_events` (a gain step that reverses within 3 frames).
Only the third is exposure flicker; a gain step that never comes back is a fade or a walk
into light. Gates: `|log g| ≥ 0.05`, block-to-block `IQR/g ≤ 0.06`, spatial correlation
`≥ 0.85`. Measured on a delivered film (five segments, 1263 joined frames): the node's own
`lighting_stability` found 67 large in-shot `|d2|` swings and **not one** of them was a
whole-frame gain step. Run against the joined picture, the only 12 gain steps in 52 seconds
are the end fade getting darker every frame — one direction, never a reversal, so
`flicker_gain_events` is still 0. A naive within-shot oscillation counter called 25 of those
swings flicker, because a pan and an end fade look exactly like a light that cannot make up
its mind. **So:** more sampling steps retarget sampler noise, they cannot retarget a camera
move. If the note says 不是曝光频闪, the thing to change is the script's camera wording and
shot length, not the sampler. All three fields are report-only: no threshold in the pipeline (`LIGHTING_FLICKER_D2`, `LIGHTING_FLICKER_SHARE`, `LIGHTING_CUT_DELTA`,
`LIGHTING_CUT_MEANABS`) reads them, and no pixel is touched — this pack does not "fix"
brightness by blurring, median-filtering or copying neighbouring frames, because that
destroys the thing you were trying to see.

**The picture has small squares (`小方块`) — is the encoder or the join doing it?**
No. Three independent measurements on one delivered film (five segments, 544×960@24, joined
at crf 10):

* **Frame-matched**: the joined file is *less* blocky than the segments it was decoded from.
  Comparing only frames that are the same picture in both (per the manifest's frame mapping),
  the 16 px vertical median difference is −0.072 / −0.053 / −0.045 / −0.065 for seg_01–04.
* **Region-matched inside the film**: the first GOP after a join sits within −0.038 … +0.090
  of the same segment two GOPs later, with both signs occurring, and the blockiest region in
  52 s is a mid-shot with no join at all (1.465, 100 % of its frames above 1.25).
* **Phase-matched**: boundary lines that are multiples of 8 but *not* of 16 barely clear the
  interior floor (1.02–1.19 vs 0.95–0.98), while 16 px and 32 px lines run 1.23–1.50 and sit
  level with each other. 8×8 DCT blocking has the opposite signature — 8 px highest, coarser
  periods flat. So the squares are the model's 16 px latent lattice (544/16 = 34, 960/16 = 60),
  present in the pixels before any encode, which an earlier self-check round measured
  independently ([docs/selfcheck-2026-12-03-v26.md](docs/selfcheck-2026-12-03-v26.md) 第 10 节:
  the steps lock onto powers of two only, non-integer periods 5 px / 7 px read 1.003 / 1.005).

Why you cannot read any of these as "amount of blocking": re-encoding the *same decoded frames*
at crf 10 / 14 / 20 moves the 8 px vertical median 1.2524 → 1.2666 → 1.2351 → 1.1193 — harder
quantization measures **lower**, because x264's in-loop deblocker smooths exactly the lines
being counted. That is why `dark_grid_note` says which pixels it measured — the tensors before
the encoder on the render path, one extra generation when an offline probe decodes
the mp4 (see `tools/grid_real.py`) — and why the encode settings were left alone: `crf 6`, `aq-mode=3` and `deblock`
produce no measurable change here and cost 11–51 % more bitrate. What can move it is
decode-side tile geometry and the reference/canvas chain, or a VAE / UNet precision A/B — which
is what the per-segment `暗部 16px 网格台阶` line exists to be compared against. Report-only,
no filtering.

**Opening a segment file, the first second and a half looks broken — is that a fault?**
Usually it is the handoff replay window, and the log now says so out loud (`光照质检: 本段前 39
帧… 是段间交接的**回放窗**`, cropped entirely by `resolve_join_points`, so none of those frames
reach the film). The absolute-amplitude half of that gate measures the window's `|d2|` **p95**,
not its mean: a real replay is "a few violent frames plus thirty calm ones", and the mean of a
delivered seg_05 was 1.30 — under the 1.5 floor — while its p95 was 4.28 against a body of 0.20
(5.2×). Judging that by the mean is exactly why the explanation used to stay silent and the
file got reported as "画面崩了". The relative half still compares means, so a segment that is
genuinely moving throughout (seg_04: ratio 2.6×) is *not* excused as a handoff.

---

## Under the hood

[**docs/how-it-works.md**](docs/how-it-works.md) is the background: why a keyframe
anchor beats `ref_videos`, where the 39-frame handoff number comes from, what colour
drift does over a long chain and what `stabilize` does about it. Every number in it was
measured, and the scripts that measured it are in `tools/` — `check_joins.py`,
`face_drift.py` and `latent_drift.py`.

The handoff itself is frame arithmetic on a latent, which is the kind of thing that is
silently three frames wrong for a month. `tools/test_latent_handoff.py` asserts the
slice lands where it should across every legal shape, and needs no GPU and no models:

```bash
python tools/test_latent_handoff.py --comfy /path/to/ComfyUI
```

`tools/check_workflow.py` validates every workflow in `workflows/` against this
pack's own schemas — it imports the nodes the way ComfyUI does, so no server is
needed, and widget order and socket names cannot drift away from the nodes. Use
`--fix` to fill widgets a saved workflow is missing (into the named copy by name,
into the positional array at that widget's real schema slot).

Its own rules are pinned by `tools/test_workflow_check.py` — hand-made schemas,
no server, no GPU:

```bash
python tools/test_workflow_check.py
```

---

## Credits

**This pack is a derivative work.** It started as
[`loopforge0/ComfyUI-H3-Continuous`](https://github.com/loopforge0/ComfyUI-H3-Continuous),
MIT licensed, © 2026 Greg Henry — the chain engine, the node set, and the measurement
work described below all originate there. This repository renames the pack and carries
it forward; node IDs and the output directory were deliberately left unchanged so
existing workflows and already-rendered material keep working.

The original, unrenamed pack is still available upstream. If you want to credit or cite
the method, cite it there.

**Licensing note:** the non-commercial terms of this repository apply to its own
contributions and to the repository distributed as a whole. They do not withdraw
the MIT rights already granted for the upstream pack, nor the Apache-2.0 rights
for code from the other sources credited here; their copyright and license
notices are preserved. See [License](#license).

The notes below come with that history.

---

Built out of the Market Street walk project — a 46-second continuous H3 shot assembled
from seven chained renders. The measurements behind the defaults here (17 dB vs 30 dB,
the 0/17/34 fidelity peaks, the audio-anchor failure) came out of building it, and are
written up in [how it works](docs/how-it-works.md).

The drift work came later, out of asking why a chain that joins perfectly can still
end up somewhere else. Everything in that section was measured on a 12 GB RTX 3060 at
480×864 — five six-shot chains rendered for the comparison, plus three earlier ones
re-measured.

The **8 GB figures** in [It runs on 8 GB](#it-runs-on-8-gb) and
[How long it takes](#how-long-it-takes) are separate, and are this repository's own
measurements — an RTX 3070 with 8192 MB at 864×480, read out of ComfyUI's own
`Prompt executed in` lines and sampler progress bars, not extrapolated from the 12 GB
numbers above.

---

Five capabilities here are borrowed from
[`AIMixer/ComfyUI_MiniMaxH3_Director`](https://github.com/AIMixer/ComfyUI_MiniMaxH3_Director),
Apache-2.0: the external **`H3 二采精修`** second-pass form, **`H3 脸部修复`** (which that
pack itself adapts from `ComfyUI-H3-FaceRefine`, MIT, Carasibana), the per-step seam redraw
mask **`seam_remask`**, the lossless segment cache
(`marquee_director/frames_cache.py`, after its `lib/frames_ffv1.py`), and the opt-in
**`二采前清显存`** (`clear_vram`, after its `clear_vram_before_refine`). Reimplemented rather
than copied — the frame cache here goes through PyAV instead of a spawned `ffmpeg`, and
stores 16-bit planar RGB because PyAV's `ffv1` encoder refuses 8-bit `rgb24`/`gbrp` — but
the ideas, and in places the constant choices, are theirs.

---

## License

**禁止未经授权的商业销售。** 本仓库采用自定义的
[Marquee Director Non-Commercial License](LICENSE)（**非** OSI 认证的开源许可证）：

| 用途 | 是否允许 |
| --- | --- |
| 个人、学习、研究、评测等非商业用途：使用、复制、修改、分发 | ✅ 免费，须保留署名与许可声明 |
| **出售本软件、收费分发、打包进付费产品/服务、付费托管 / SaaS 等商业用途** | ❌ **须事先取得 kkqiu007 的书面授权** |
| 用本软件生成的图片、视频、音频等输出物 | ✅ 不受本许可证限制 |

**商业授权申请**：在本仓库
[GitHub Issues](https://github.com/kkqiu007/ComfyUI_Marquee_Director/issues)
提交申请（或经 GitHub 私下联系仓库所有者）。授权由版权人自行决定，可能另签商业
许可协议并收取费用；fork、star、提问回复或提交 PR 都不构成默示授权。

**上游权利不受影响**：本仓库派生自 MIT 许可的
`loopforge0/ComfyUI-H3-Continuous`（© 2026 Greg Henry），并借鉴 Apache-2.0 的
`AIMixer/ComfyUI_MiniMaxH3_Director` 等实现。上述限制**只适用于本仓库自有贡献及
本仓库整体分发**，不能、也不试图撤销上游 MIT / Apache-2.0 已授予的权利；上游代码
仍按其原许可使用，其版权与许可声明（MIT 全文见 [LICENSE](LICENSE) 附录）必须保留。

完整条款见 [LICENSE](LICENSE)；以英文条款为准，文件内附中文摘要。

### English summary

Free for non-commercial use (personal, educational, research and evaluation).
**Any commercial use — including selling the software, paid distribution,
bundling it into paid products or services, and paid hosting — requires prior
written authorization from kkqiu007**, requested via
[GitHub Issues](https://github.com/kkqiu007/ComfyUI_Marquee_Director/issues);
a separate commercial license and fees may apply. Output generated by the
software is not restricted. Upstream MIT (© 2026 Greg Henry) and Apache-2.0
rights are unaffected and their notices are preserved. This is **not** an
OSI-approved open-source license. The English text in [LICENSE](LICENSE)
governs.
