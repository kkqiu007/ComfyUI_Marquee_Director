# PACK 模板（四种段，可直接复制）

> 规则：**方括号 `[...]` 是填空位，尖括号 `<...>` 是官方标签（原样保留）**。
> 标了「固定句」的段落**逐字复制，不要改写、不要精简、不要换同义词**——它们是节点判据的锚点。

---

## 头部（每次都要，8 行）

```text
==========================================================
MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包
Project / 项目         : [项目名]
Mode / 模式            : Ref2VA (full reference)
Total duration / 总时长 : [00:40]
Segments / 段数        : [4]
Aspect / 画幅          : 16:9 / 2K / 24fps
Music / 配乐           : [N/A 或 Per MUSIC block]
Version / 版本         : v1
Date / 日期            : [YYYY-MM-DD]
==========================================================

==========================================================
ENGLISH VERSION / 英文版（本文件唯一语言版本）
==========================================================
```

`Total duration` 与 `Segments` 必须与实际一致（`header_total_drift` / `header_segments_drift` 会查）。
`Total duration` = 各段**新增**之和，不是生成时长之和。

---

## 模板 A · 首段（S01，无回放、无前置）

```text
########## S01 / [11]s / EN ##########
subject_definitions:
<Subject 1> is [人物身份] in <Picture 1>, [年龄段]，[发型/发色]，[肤色/瞳色]，[眉]，[体型]，
wearing [服装逐件描述]. Only [脸/发/配色/服装] are taken from <Picture 1>; [参考图里的姿态/表情/构图]
are not retained, because [本段实际在做什么].
<Subject 2> is the [场景/道具] in <Picture 3>: [空间结构]、[材质]、[关键道具及其位置] — the scene, its layout, props, colour temperature and light direction only; every person's skin tone stays as that person's own reference picture shows it.

summary:
[reference generation]
[一句剧情：谁、在哪、做什么、结果]. This is the opening segment with no preceding take to replay;
generated duration [11] seconds.

retention_analysis:
<Subject 1> (appears in [Shot 1]): fully_preserved - [脸、发、瞳色、服装逐项] are retained exactly;
[参考图里的姿态] is not retained.
<Subject 2> (appears in [Shot 1]): fully_preserved - [场景结构、陈设、光位] are fully retained, no jumps and no new props; the colour of the set grades the room, not the people.
<Picture 3> (scene reference): fully_preserved - the scene, its layout, props, colour temperature and light direction are fully retained; every person's skin tone stays as that person's own reference picture shows it.（光/色归谁，见 SKILL §6.7；这一行只是**声明边界**，锁定句真正起作用的位置在 `detailed_description` 末行，见下）

detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame. The spoken
lines exist only as audio for lip-sync and must never be drawn, burned in or displayed on screen in any form.
[STYLE / CAMERA / LIGHTING 纪律段 —— 全链逐字复用，见下节]
[Shot 1] [景别 + 机位 + 镜头运动（类型/幅度/速度写成自然句）+ 主体姿态与位置 —— 不写 `reduced to warm silhouettes by the candle` / `his face held in shadow` 这类把环境色刷到人脸上的措辞；确实要这层光，就**在本行末尾就地**补 `skin stays as their own reference picture shows`]. [动作一拍]. [台词块]. [本镜收尾状态].
Keep every person's skin tone exactly as their own reference picture shows it: the set's colour and the light grade the room, not the people.

overall_soundscape:
[1–4 句画内声：环境底噪 / 物理动作声 / 非语言人声].

non_diegetic_music:
N/A
```

> ★ 2026-12-13 上面几处措辞改过（接续段与硬切段同理）：实测 v7 定妆图肤色 R/G 1.52 → 成片 1.76~1.78、Lab 色度 19.8 → 29.8，而 L 只掉 2~4 —— 是**场景调色被涂到人物身上**，不是变暗。原先肤色锁只写在 `retention_analysis`（位置在 ~300 词正文之前），段内一句 `both reduced to warm silhouettes by the candle` 按「书写顺序=演绎顺序」（SKILL.md:376-381）把它压了过去。所以：场景那一行只锁布景/光位并把肤色明确交回人物参考图，不写 `([Shot 1] first frame)`（首帧标注等于让整镜曝光与色彩从场景图起算，见 §4.3 与 §6.7），锁定句写在每段 `detailed_description` **末行**。节点在同一位置有兜底加法（`prompt_pack._SKIN_TAIL_NOTE`），作者写到位就不再重复补。

**首段三条硬点**
1. `summary` 必须 `[reference generation]` 开头，且**收尾句逐字**：`This is the opening segment with no preceding take to replay; generated duration [X] seconds.`
2. `detailed_description` 首句必须是 no-text 声明（判据：首句含 `on-screen text`）。
3. 没有回放区，但**尾窗照样有**（最后 1.625 s 不给下一段留台词/切点）。

---

## 模板 B · 接续段（S02 及以后）

```text
########## S02 / [11]s+1.6=12.6 / EN ##########
subject_definitions:
[与首段逐字相同 —— 段是独立生成的，它不知道上一段存在]

summary:
[video continuation + reference generation]
[一句本段剧情]. This segment continues from the end of the preceding take. New duration [11] seconds,
replaying [1.625] seconds at the top, generated duration [12.6] seconds.

retention_analysis:
[只列本段出现的对象；appears in 的镜号按"回放镜占 [Shot 1]"来数]

detailed_description:
No on-screen text, subtitles, captions, timecodes, or any graphics overlays anywhere in the frame. …
[STYLE / CAMERA / LIGHTING 纪律段 —— 与首段逐字相同]
[Shot 1] The segment opens on an exact replay of the closing [1.625] seconds of the preceding take and
carries that motion straight through, so the join is invisible. The subject holds the exact body pose, head
angle, gaze direction, arm position and facial expression carried in by the replayed opening and continues
out of it without any reset or restart; no new action, no new spoken word and no new cut begins before the
[1.625]-second mark.
[Shot 2] At 00:0[1].625, [回放结束后的第一个镜头：景别 + 机位 + 主体状态 + 本镜动作一拍].

overall_soundscape:
[按本段时间窗切片写，不要照抄全片声景].

non_diegetic_music:
[MUSIC block 逐字复用，或 N/A]
```

**接续段四条硬点**
1. `summary` 前缀必须是 `[video continuation + …]`——本段段首回放上一段结尾，那就是"接续"。
   写成 `[reference generation]` 而正文写着 "Continuing …"，前缀与正文自相矛盾，该段最容易"计划台词没说出来"。
2. 回放句里的秒数写 **1.625**（或让节点填）。写 1.6 会与真实渲染的 39 帧差 1 帧。
3. 回放句写在 `[Shot 1]` 里（**分段 PACK 路径节点不重编号、也不替你插这一行**）；
   镜号按你自己的顺序数，`appears in [Shot N]` 与它对齐。
4. 回放区（0–1.625 s）与尾窗（`gen−1.625` 之后）内**不得有新台词、不得有切点**。

---

## 模板 C · 硬切段

```text
########## S03 / [8]s / hard cut ##########
subject_definitions:
[同前]

summary:
[video continuation + reference generation] HARD CUT [一句剧情：空间/时间/视角已经换了].
New duration [8] seconds, generated duration [8] seconds.

retention_analysis:
[只列本段出现的对象 —— 硬切段不继承上一段的机位与姿态]

detailed_description:
No on-screen text, …
[STYLE / CAMERA / LIGHTING 纪律段 —— 仍逐字复用]
[Shot 1] [新空间的第一个镜头：景别 + 机位侧 + 主体状态 + 本镜动作].
```

硬切段：**无段首回放、无尾窗**。summary 里写 `HARD CUT`，段头语言槽写 `hard cut`，两处写一处即可（节点两处都认）。
新空间必须重写背景与光位——"反打"只写词不写机位侧，背景会继承上一刀。

---

## 模板 D · 零台词段

`detailed_description` 里一条 `<d>` 都没有时，必须显式写"这段不说话"（留空会让模型即兴发声）：

```text
DIALOGUE: This segment contains NO dialogue at all. No character speaks, whispers, hums, laughs or makes
any vocal sound; no mouth movement and no lip-sync anywhere in this segment. Audio is limited to the score,
ambient room tone and non-vocal sound effects only.
```

段里**有**台词、但最后一句说完后到段尾还空着一大段（> 0.3 s），补：

```text
AFTER THE LAST LINE: once the last spoken line above has ended, this segment contains no further speech of
any kind - no character speaks, whispers, hums, laughs, sighs or makes any vocal sound, and no mouth movement
or lip-sync from that point to the end of the segment. Only the score, ambient room tone and non-vocal sound
effects continue.
```

---

## STYLE / CAMERA / LIGHTING 纪律段（全链逐字复用）

这是每段开头、六段里唯一"跨段必须一模一样"的一段。写成 `summary` 里可识别的段落，节点会自动前置到每段
（判据词：`取景纪律` / `视听风格` / `一致性纪律` / `风格总纲` / `180 度轴线` / `节奏对位` / `光色沿用` /
`质感` / `景深` / `framing discipline` / `no on-screen text`）。

骨架（用英文填写；每段逐字复用，按项目填完就冻住）。这些标签属于作者组织提示词的结构，`framing discipline` 会触发节点把整段前置到各段正文：

```text
framing discipline: [主角在画幅中的占幅和头部/脚下留白]。Screen direction: [180-degree axis, who is frame-left/right, eyelines and movement direction]。Visual style: [one coherent medium and restrained look]。Camera language: [default shot stability and the one movement style used when motivated]。Lighting continuity: [motivated key-light direction, color temperature and contrast]。Image texture: [grain/lens/depth-of-field treatment, only if visible and useful]。Rhythm: [how shot duration and movement respond to action and dialogue].
```

**一段 8 秒的段里也要写全**——每段都是独立成片，它收不到别段的纪律。

每项都写成画面可见的关系，删掉占位符后不应留下抽象词堆。不要在这段写每镜的具体运镜或灯光变化；它只定义全片/本场基线，局部变化写在对应 `[Shot N]`。

---

## 台词块写法（逐字对账用）

```text
The young woman (S1) looks straight down the lens and says: <d>[Chinese] 汝与曹贼何异</d>.
She begins the line at 00:03.200 and must finish it before 00:05.400.
```

- `(S1)` 与 `<d>` **缺一不可**；`<d>` 内只放语言标签 + 逐字原文，不翻译、不改写、不追加英文翻译。
- 说话人身份 / 动作 / 语气在 `<d>` **外**。
- 一句只说一次：行内给起止时间码，并写"必须于 X 前说完"。
- `DELIVERY: … EXACTLY ONCE` / `AUDIO-ONLY LINE …` / 口型句（`Lip-sync is exact: …`）是**节点自动挂的**，
  不要自己写——写了会被再挂一遍。
- 两个说话人同时发声：`(S1,S2)`；从未发声的角色不给 ID。

---

## 声景与配乐（写进提示词的声音不能被省略）

- `overall_soundscape` 写画内的空间底床、同步拟音和非语言人声；`non_diegetic_music` 单独写观众听到的配乐。
- 每个关键声音事件都写清**来源/触发动作、声音质地、发生时刻或持续区间、强弱/远近**。持续声床与一次性拟音分开写。
- 声景与 `[Shot N]` 的动作逐条对账。PACK 写了的事件不要压缩成“少数音效”；没有写的事件也不要凭空添加。
- 接续段开头的 1.625 秒是回放：让已有声音连续通过，不启新声源。尾窗按剧本保留持续声和安排好的拟音，不要加“尾窗全静音”规则。
- 配乐的进入、退出、变奏要与段落时间轴一致；对白期间写相对层级（压低但持续），不要一边要求全程音乐、一边要求对白时静音。

---

## 一个最小可跑的四段骨架（照抄改字即可）

```text
[头部 8 行]

########## S01 / 11s / EN ##########
[模板 A 全文]

########## S02 / 11s+1.6=12.6 / EN ##########
[模板 B 全文，回放句 1.625]

########## S03 / 11s+1.6=12.6 / EN ##########
[模板 B 全文]

########## S04 / 7s+1.6=8.6 / EN ##########
[模板 B 全文，末段：无尾窗，但回放区照样有]

==========================================================
END OF PACK / 文件结束
==========================================================
```

四段共 11+11+11+7 = 40 s 新增；总生成 11+12.6+12.6+8.6 = 44.8 s（多出来的是回放重叠）。
