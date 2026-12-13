# 官方 Ref2VA 六段规范（提炼）

> 权威契约是 MiniMax 官方 `VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`（全参考模式）。
> 本文件是它的**可执行提炼**，只保留写 PACK 时真正用得到的判据。
> 官方另有 base 版（`integrated_multimodal_description` 三字段），**本节点不用**——节点认的是六段 Ref2VA。

---

## 1 六段结构与分工

| 段 | 写什么 | 不写什么 |
|---|---|---|
| `subject_definitions` | 每个引用标签**是什么**、绑哪张图、哪些特征保留 | 剧情、镜头、时间码 |
| `summary` | 任务类型前缀 + 目标视频一句话 + 主要参考关系 | 镜头运动细节（焦距/半径/角度/速度/景别） |
| `retention_analysis` | 每个标签一行：官方 token + 保留/不保留的具体项 | `(Sx)` 说话人编号 |
| `detailed_description` | 视觉、动作、镜头、声音、对白，**按播放顺序** | 剧情摘要、未解析的标签 |
| `overall_soundscape` | 环境声 + 物理动作声 + 非语言人声（1–4 句） | 对白、歌唱、画内音乐（已在 detailed 里） |
| `non_diegetic_music` | 观众能听到、角色听不到的音乐（1–3 句） | 抽象情绪词、情感功能解释、画内音乐 |

**先定义后引用**：标签一经分配，在六段里含义不变。`summary` 里**不得引入新标签**。

---

## 2 引用标签（四套命名空间，各自从 1 数）

| 标签 | 指什么 | 本节点支持 |
|---|---|---|
| `<Subject N>` | 可复用的可见内容（角色 / 道具 / 场景 / 光效） | ✅ |
| `<Picture N>` | 具体帧 / 分镜锚点（首帧、末帧、关键帧、构图锚） | ✅ 1–9，槽位 N ↔ `ref_image_(N-1)` |
| `<Video N>` | 整段视频（编辑 / 续写 / 时间结构） | ❌ **节点没这个口，写了直接报 issue** |
| `<Audio N>` | 复制或参考的音频信号 | ❌ 同上 |

`<Subject N>` 与 `<Picture N>` 是**两套独立编号**，可以同时存在 `<Subject 4>` 与 `<Picture 4>`。
歧义靠"位置锚定"消除（left / right / top / bottom / front / side）。

**参考图角色判据**：
- 图作首帧 / 末帧 / 关键帧 / 构图锚 → **独立成 `<Picture N>`**
- 图作角色 / 服装 / 环境 / 风格来源 → **内联进对应 `<Subject N>` 的定义**（"…是 `<Picture N>` 中的…"）

---

## 3 任务前缀（`summary` 首行，方括号）

| 前缀 | 适用 |
|---|---|
| `keyframe completion` | 图像作首帧 / 关键帧 / 末帧 / 具体帧锚点 |
| `reference generation` | 图/视频/音频为角色、场景、风格、动作、运镜提供生成指导，但不作具体帧 |
| `video editing` | 直接修改已有源视频 |
| `video continuation` | 新内容接续、延伸、恢复或过渡自已有源视频 |
| `audio reuse` | 同一音频信号整体或部分复用 |
| `audio reference` | 只参考音色 / 节奏 / 风格 / 质感 |

多重关系用 ` + ` 连接，不重复同一类型：`[video continuation + reference generation]`。

**本节点的实际用法**：首段 `[reference generation]`；接续段（有回放）**必须** `[video continuation + reference generation]`。

---

## 4 保留标记（`retention_analysis` 只能用这八个）

**可见内容**（`<Subject N>` / `<Picture N>`）：

| 标记 | 含义 |
|---|---|
| `fully_preserved` | 既定作用被完整保留 |
| `partially_preserved` | 仍被使用，但部分特征被改变或只部分保留 |
| `attribute_transfer` | 引用特征被转移到另一可识别目标上 |
| `weak_reference` | 只保留风格 / 类别 / 构图 / 氛围的宽泛相似 |

**音频**（`<Audio N>`）：`fully_copy` / `partially_copy` / `reference` / `weak_reference`。

书写格式（逐字照这个形状）：

```text
<Subject 1> (appears in [Shot 1], [Shot 3]): fully_preserved - ...
<Picture 2> (scene reference): fully_preserved - the scene, its layout, props, colour temperature and light direction are fully retained; every person's skin tone stays as that person's own reference picture shows it.
<Picture 1>: fully_preserved - The appearance of Subject 1 is consistent with the reference image in all shots.
```

**场景那一行的边界**：布景/场景参考图只锁**空间布局、陈设、色温、光位**；它**从不**锁人物肤色。
每个人的肤色、妆面与服装颜色只跟**各自的人物参考图**，两张图的口径分开各写一句，不要合成一句。
`([Shot 1] first frame)` 只在它确实是本镜首帧**且与画布同比例**时才写，否则写 `(scene reference)`——
首帧标注等于让整镜的曝光与色彩从这张图起算。
★ 2026-12-13 措辞收紧的原因：实测 v7 定妆图肤色 R/G 1.52 → 成片 1.76~1.78、Lab 色度 19.8 → 29.8 而 L 只掉 2~4，
是场景调色被涂到人物身上（不是变暗）；节点侧的兜底见 `prompt_pack._SKIN_BOUNDARY` / `_SKIN_TAIL_NOTE`，口径见 SKILL §6.7。

**两条易错**
1. 只能在该标签既定引用角色范围内选标记。目标视频新增的动作 / 背景 / 情节**不算**引用保真度的损失。
2. **没有"删除"这个标记**。自造 `removed` 属违规；要去掉某物，写进正文的正向替代句，不要指望 retention。

`fully_preserved` 只是**保真声明**，不控制形变与硬度——想让机械翼"柔韧"，改正文的材质与动作用词，
不要把 `fully_preserved` 降级成 `partially_preserved`（后者反而让形态漂移）。

---

## 5 `detailed_description` 的写法

- **词数 350–500 英文词**（生成类任务）。对白密集的内容优先满足完整口播时间线，不必机械凑字数。
  本节点只报"过短"（<200 词），写得长不算错。
- `[Shot 1]` 开头必须声明**整体风格与初始构图**；风格词：`Cinematic` / `live-action` / `2D-animated` /
  `3D CG` / `claymation` / `watercolor` / `vintage film`。
- **第一个镜头不加时间码**；后续镜头顺序编号，以严格递增的切点开头：`[Shot 2] At 00:03.500, the camera cuts to …`
- 切镜动词（五种等价）：`the camera cuts to` / `the shot cuts to` / `the shot transitions to` /
  `the shot changes to` / `the shot switches to`。叠化 / 淡入淡出 / 划像**必须明说**，否则不做。
- **切镜必须引入新信息**（主体 / 空间 / 状态 / 视角 / 时间）。只改距离或微调角度 → **用镜头运动，不要切**。
- 镜头运动三维度：**类型 + 幅度 + 速度**，中等幅度与常速省略，写成自然英文句，不要句尾堆标签。

| 类型 | 表达 |
|---|---|
| 变焦 | `Zoom In` / `Zoom Out`（机身不动） |
| 推拉 | `Push In` / `Pull Out`（机身前移/后移） |
| 摇 | `Pan Left` / `Pan Right`（机身不动，镜头水平转） |
| 移 | `Truck Left` / `Truck Right`（机身水平平移） |
| 俯仰 | `Tilt Up` / `Tilt Down` |
| 升降 | `Pedestal Up` / `Pedestal Down` |
| 环绕 | `Arc Shot` |
| 跟随 | `Tracking Shot` |
| 静止 | `Static Shot` |
| 晃动 | `Shake Slightly` / `Shake Strongly` |
| 主观 | `POV` |
| 翻滚 | `Roll Clockwise` / `Roll Counterclockwise` |
| 幅度 | `with small amplitude` / `with large amplitude` |
| 速度 | `at slow speed` / `at fast speed` |

示例：`The camera pushes in with small amplitude at slow speed toward the folded letter in her hands.`

---

## 6 对白、歌唱、屏幕文字

- 说话人用**稳定 ID**：`(S1)` `(S2)`；同时发声 `(S1,S2)`；同一人跨镜保持同一 ID；**从未发声的角色不给 ID**。
- 首次出现时给建立身份的信息：角色类型、年龄、性别、是否在画内、音高、音色、语速、口音。
- `<d>` 内**只放语言标签 + 逐字原文**，不翻译、不改写、不加英文翻译：
  `The young woman with a quiet, breathy voice (S1) says: <d>[English] I get off at the next station.</d>`
- 画外音必须用固定短语 `says in an off-screen voiceover`，并在**每个** `<d>` 之后立即声明嘴唇闭合。
- 跨切镜台词用 `<scenetrans>`；被片尾截断用 `<cutoff>`。
- 屏幕文字（招牌、横幅、字幕）官方要求放**英文双引号**并逐字保留。
  ⚠️ **本节点禁用双引号**（`"` `“` `”` 一律报 issue），且全片 no-text 是硬规则——
  所以屏幕文字这条路在本节点里**走不通**：需要招牌/文字的场景，改写为无字形态（纯图形、无字灯箱），
  或接受节点报 issue。

---

## 7 特殊标记（分词器冻结，拼错就坏）

| 标记 | ID | 用途 |
|---|---|---|
| `<d>` / `</d>` | 151669 / 151670 | 对白定界符（`<d>[Language] … </d>`） |
| `<\|lyrics_start\|>` / `<\|lyrics_end\|>` | 151672 / 151673 | 歌词定界符（与对白同法包 `[Language]`） |
| `<\|caption_start\|>` / `<\|caption_end\|>` | 151674 / 151675 | 屏幕字幕 / 排版文字 |
| `<\|cutoff\|>` | 151671 | 截断标记（硬分段边界 / 段尾） |

说话人身份、动作、语气一律放在标记**外**。

---

## 8 与本节点的三处口径差异（照本节点走）

| 官方 | 本节点 | 为什么 |
|---|---|---|
| 屏幕文字用双引号 | **禁双引号** | 节点校验直接报；且 no-text 是全片硬规则 |
| 支持 `<Video N>` / `<Audio N>` | **不支持** | 节点没有接参考视频/音频的口 |
| 单条 4–15 s | **单段新增 5–11 s**，生成 ≤15 s | 段是链上的一环，靠 1.625 s 回放缝合 |
| 可交付中文或英文 | **只交付英文单版** | 743 负责英译，720 不翻译；`<d>` 块外零中文 |
