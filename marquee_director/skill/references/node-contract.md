# 节点契约（代码级）

> 全部数字与判据来自 `ComfyUI_Marquee_Director/marquee_director/` 的 `prompt_pack.py`、
> `pack.py`、`storyboard.py`、`pack_nodes.py`。改代码前先读这一份，别凭记忆改。

---

## 1 常量台账

| 常量 | 值 | 位置 | 含义 |
|---|---|---|---|
| `FPS` | 24 | prompt_pack | 帧率 |
| `_GRID_REMAINDER` / `_GRID_STEP` | 5 / 17 | prompt_pack | 视频网格 `17k+5` 帧 |
| `_CHAIN_MIN` / `_CHAIN_STEP` | 39 / 51 | prompt_pack | 链网格 `39+51n` 帧（≡39 mod 51） |
| `HANDOFF_SECONDS` | 1.6（名义） | prompt_pack | 段首回放；落盘前一律过 `grid_seconds()` → 1.625 |
| `MAX_NEW_SECONDS` | 11.0 | prompt_pack | 单段新增上限（**建议带**，越界只报 issue，节点不拆段） |
| `MIN_NEW_SECONDS` | 5.0 | prompt_pack | 单段新增下限（建议带，<5 s 只报 issue，不再并段） |
| `GRID_SLACK_SECONDS` | (51−1)/24 ≈ 2.083 | prompt_pack | 网格吸附容差，只用于校验 |
| `MAX_GEN_SECONDS` | 15.0 | storyboard | 单次生成上限（新增 + 回放）；`MARQUEE_MAX_GEN_SECONDS` 只许压低。**硬闸**：超限的镜由 `director._oversize_guard` 中断报错，不拆段（2026-12-12）。2026-12-13 起 normalize 路径**先自动贴合**（`fit_segment_to_ceiling`，压名义新增到可写值、同步 summary 时长句与越界段末时间码），段界/切点/台词不动；裸解析路径仍只报不改（`gen_over_limit`） |
| `RULE_VERSION` | `en-single-v3` | prompt_pack | 现行规范版本号，写进报告 |
| `EN_WORDS_SPEC` | (350, 500) | prompt_pack | 规范词数区间 |
| `EN_WORDS_TOLERANCE` | (200, 700) | prompt_pack | 只报低于 200 的"过短" |
| `TAIL_SILENCE_MIN_GAP` | 0.3 | prompt_pack | 最后一句结束→段尾超过它才补段末无人声纪律句（只禁人声，不是尾窗全静音） |
| 参考图槽位 | 1–9 | pack | `<Picture N>` ↔ `ref_image_(N-1)`，ref2va 硬上限 9 |

**网格秒表（链网格，直接背）**：1.625 / 3.75 / 5.875 / 8.0 / 10.125 / 12.25 / 14.375 s
= 39 / 90 / 141 / 192 / 243 / 294 / 345 帧。

> 为什么两套网格：`grid_seconds()` 对齐 `17k+5`（视频）；`chain_seconds()` 再要求帧数是 3 的倍数
> （音频潜在 40 Hz 对 24 fps，不落在这个条件上时**段内**音画最多差 12.5 ms，每段同号累积）。
> 锚窗/回放窗只要求 `17k+5`，**不要**拿 `chain_seconds` 去对齐 2.0 s 的用户自定义锚（48 帧会被抬到 90 帧，
> 锚窗直接吃掉半段）。

---

## 2 校验项全表（`validate_segment` / `validate_chain`）

| # | 判据 | code | fatal |
|---|---|---|---|
| 1 | 六个字段都非空 | `missing_field` | 仅 `detailed_description` |
| 2 | `detailed_description` 首句含 `on-screen text`（或 `不出现文字`） | — | — |
| 3 | 全字段无 `"` `“` `”` | — | — |
| 4 | 每个 `<d>` 行同时有 `(Sx)` 与语言标签 | — | — |
| 5 | 台词时间窗两两不重叠（容差 0.3 s） | — | — |
| 6 | 切镜时间码不与台词起点同刻（±0.05 s） | — | — |
| 7 | `<d>` 块之外无 CJK 字符 | — | — |
| 8 | `detailed_description` 英文词数 ≥ 200 | — | — |
| 9 | `summary` 以 `[` 开头 | — | — |
| 10 | `retention_analysis` 无 `(Sx)` | — | — |
| 11 | `retention_analysis` 含官方 token | — | — |
| 12 | 行内时间码严格递增（只比节拍标记） | — | — |
| 13 | 行首时间码严格递增 | — | — |
| 14 | 最大时间码 ≤ `gen_seconds` | — | — |
| 15 | 回放区（< `replay_in`）内无切点 | — | — |
| 16 | 尾窗（>`gen − tail`）内无切点（末段跳过） | — | — |
| 17 | `new_seconds` ∈ [5, 11+2.083] | — | — |
| 18 | 无 `<Video N>` | — | — |
| 19 | 命中配乐判据时 `non_diegetic_music` 不得是 `N/A` | — | — |
| 20 | 接续段正文含 `replay`/`回放` | — | — |
| 21 | 回放区内无新台词 | — | — |
| 22 | 尾窗内无台词（末段跳过） | — | — |
| 23 | 头部 `Total duration` 与段时长之和一致 | `header_total_drift` | — |
| 24 | 头部 `Segments` 与实段数一致 | `header_segments_drift` | — |

`validate_chain` 另查跨段的接缝一致性（上一段尾窗与下一段回放区的时长/内容对账）。

---

## 3 自动修正（`_auto_fix`，顺序固定）

1. 段头语言槽声明 `hard cut` → 按硬切段处理（无回放、无尾窗）。
2. 接续段 summary 前缀缺 `video continuation` → 补成 `[video continuation + <原token>]`。
3. 首句不是 no-text → 前置 `NO_TEXT_EN`。
4. 台词块前没有言语动词 → 在 `(Sx)` 与 `<d>` 之间补 `says:`（`_inject_dialogue_speech_verb`，
   只动块**前**一截；作者写了 `says:` / `问道：` 一类一律原样保留）。防烧字幕的结构侧，
   见 SKILL §4.4 与 `prompt_pack._inject_dialogue_speech_verb` 的实测记录。
   ★ `to_shots_json` 出口再幂等跑一遍，所以 `auto_fix=off` 或旧解析产物喂进来也带着锚点。
5. 接续段缺回放句 → 插在首句之后（保留原有换行/空行分段）。
6. 台词/切点落在回放区或尾窗 → **整行时间码平移**（台词原文一个字不动）；挪不动的留给 issue。
7. 最后一句结束后留白 > 0.3 s → 追加段末无人声纪律句（`TAIL_SILENCE_EN`：只禁人声，配乐 / 环境声 / 拟音照旧延续）。
8. 零台词段 → 追加 `NO_DIALOGUE_EN`（"这段不说话"）。
9. 命中配乐判据但写 `N/A` → 换成 MUSIC block。
10. 台词块外中文 → 剥离（并记一条"已自动修复"）。

修正过的项写进 `fixes`，与 `issues` 分开显示。

### 3.1 两条路径的注入差异（写之前必须知道）

`_build_segment`（en-pack 分段路径）在 `_auto_fix` **之前**就做了这些**纯补全**注入：

| 注入 | 做什么 |
|---|---|
| `_tag_speakers` | 按段内推断补 `(Sx)` 编号（所以交付稿一句 `(Sx)` 都没写也能跑，但 QC 对位会变松） |
| `_inject_lipsync(hoist=False)` | 台词行后挂口型同步句 |
| `_inject_dialogue_once` | 挂 `DELIVERY: … EXACTLY ONCE …` |
| `_inject_dialogue_no_text` | 挂 `AUDIO-ONLY LINE …`（防烧字幕） |
| `_normalize_dialogue_spans` | 台词窗 `from/to` 补齐毫秒位 |

言语动词锚点 `_inject_dialogue_speech_verb` **不在这一层**：它挂在 `_auto_fix`
（§3 第 4 步）与 `to_shots_json` 出口，所以 en-pack 分段与整段式两条路径、
以及 `auto_fix=off` 的产物都覆盖得到；插在 `(Sx)` 与 `<d>` **之间**，
上面那些挂在 `</d>` **之后**的位置契约完全不受影响。

**en-pack 路径刻意不做**：`_renumber_shots`（不重编号）、`[Shot 1] [single continuous shot, …]` 回放镜插行、
`_hoist_dialogue_clock` / `_normalize_entry_clocks`（不改写行首结构）。
→ 结论：**分段 PACK 里回放句要自己写在 `[Shot 1]` 里，镜号自己数**；
整段式 `[Shot N]` 脚本才由节点重编号、插回放镜（段界仍逐位等于脚本时间码，**一镜一段、不拆段**）。

两条路径的注入器都**幂等**，所以你在交付稿里再写一遍不会炸，只是显得啰嗦。

---

## 4 三种输入形态（读入是宽容的）

| 形态 | 长相 | 节点怎么处理 |
|---|---|---|
| `en-pack`（**唯一该交付的**） | 头部 + `ENGLISH VERSION` + `########## S01 / 11s / EN ##########` | 直接吃 |
| `en-single` | 只有英文六段、无头部 | 吃，段长走 `default_duration` |
| `shot-script` | 整段式 `[Shot N] At 00:XX.XXX` 一路写到片尾 | 吃，但**一镜一段**：段界逐位等于脚本时间码，节点不拆段、不并段、不挪边界（2026-12-12）。装不进上限就中断报错，所以拿不到镜头表的创作意图这件事仍然成立 |
| 旧双语 PACK | `[1] 中文版` / `[2] 英文版` | 只取英文侧 |

**结论**：整段式脚本能跑但拿不到最优解——按 §1 的形态交付分段 PACK。

---

## 5 段标题与头部（逐字）

```
PACK_SEP      = "=" * 58
PACK_TITLE    = "MiniMax H3 SHOT PROMPT PACK / H3 分镜提示词包"
PACK_EN_HEADING = "ENGLISH VERSION / 英文版（本文件唯一语言版本）"
PACK_END      = "END OF PACK / 文件结束"
```

头部行格式 `"%-21s: %s"`（列宽 21 是对着交付样本逐字对齐的，改成别的宽度 diff 会整片飘红）。
时长写法 `pack_dur_spec`：`11s` / `11s+1.6=12.6`（只有新增带 `s`）。

段标题正则认两种：`### S01 / 11s / EN ###`（斜杠形态）与 `### S01 ###`（裸形态，走缺省段长）。
`##########` 与 `###` 都行，只要 ≥3 个 `#`。

---

## 6 导演包（`.h3pack.zip`）

| 成员 | 内容 |
|---|---|
| `pack.json` | `format` / `version` / `created` / `script_name` / `session_name` / `refs` 槽位表 |
| `storyboard.json` | 与「H3 剧本存档」同款，读档节点直接吃 |
| `script.txt` | PACK 原文 |
| `refs/PictureN.png` | 参考图，槽位号 = `<Picture N>` = `ref_image_(N-1)` |

安全纪律（别绕开）：路径必须 ASCII 相对路径、无 `..`、无盘符；扩展名白名单
（图片 + mp4/mov/webm/mkv + json/txt）；条目 ≤ 2000、解压总量 ≤ 8 GB、单文件 ≤ 2 GB。

导入后参考图落 `input/h3_director_packs/<包名>/`，`storyboard.json` 落真正的会话目录
（`h3_continuous/<剧本名>/<版本名>/`），前端按槽位回填 `LoadImage`。
