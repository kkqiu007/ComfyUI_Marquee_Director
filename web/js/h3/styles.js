/* Zero-side-effect stylesheet module for ComfyUI_Marquee_Director. */
export const CSS = `
/* ========= 双模式对齐：Nodes 2.0 多一层 .lg-node-widget 栅格（窄 4px），
   这里补回，使两种模式下面板宽度一致。 ========= */
.lg-node-widget .h3d { margin-right: -4px; }

/* ============================================================
 * ★ v22（2026-12-25）：Google Material Design 3 (M3 Dark Tonal)
 * ------------------------------------------------------------
 * 遵循 Material Design 3 Dark Theme 规范：
 *   1. Tonal Surface Elevation：用层级色阶替代重度 backdrop-filter
 *      毛玻璃，画布缩放平移零合成开销且对比度稳定达标 (WCAG AA)。
 *   2. Google Blue 主色令牌 + M3 语义色（success/warning/error），
 *      旧 --h3d-* 令牌全部映射到 M3 体系，既有组件无缝继承。
 *   3. Pill 主/次按钮、Outlined 输入框、M3 Emphasized 动效曲线、
 *      底部主色指示条 Tab Bar 与 4 步管线步进条。
 * ============================================================ */
.h3d {
  /* ---- M3 Tonal Surface & Outline Tokens ---- */
  --md-surface: #131316;
  --md-surface-container-low: #1b1b1f;
  --md-surface-container: #1f1f24;
  --md-surface-container-high: #292930;
  --md-surface-container-highest: #34343c;
  --md-on-surface: #e3e2e6;
  --md-on-surface-variant: #c4c6d0;
  --md-outline: #8e9099;
  --md-outline-variant: rgba(142,144,153,.24);
  --md-primary: #a8c7fa;
  --md-on-primary: #062e6f;
  --md-primary-container: #0842a0;
  --md-on-primary-container: #d3e3fd;
  --md-secondary-container: #334b63;
  --md-on-secondary-container: #c2e7ff;
  --md-success: #81c995;
  --md-success-container: rgba(129,201,149,.16);
  --md-warning: #fdd663;
  --md-warning-container: rgba(253,214,99,.16);
  --md-error: #f2b8b5;
  --md-error-container: rgba(242,184,181,.16);

  /* ---- 映射旧令牌名至 M3 体系（保持全部既有组件无缝继承） ---- */
  --h3d-glass-blur: 0px;
  --h3d-glass-blur-strong: 0px;
  --h3d-glass-bright: 1;
  --h3d-glass-sat: 100%;
  --h3d-glass-bg: var(--md-surface-container);
  --h3d-glass-bg-strong: var(--md-surface-container-high);
  --h3d-glass-dim: rgba(0, 0, 0, .42);

  /* M3 Tonal Elevation：轻描边 + 极克制阴影 */
  --h3d-rim: inset 0 1px 0 rgba(255,255,255,.04);
  --h3d-rim-lg: inset 0 1px 0 rgba(255,255,255,.05);
  --h3d-rim-hi: none;
  --h3d-lift: 0 2px 10px rgba(0,0,0,.32);
  --h3d-lift-sm: 0 1px 2px rgba(0,0,0,.24);

  /* 按钮/胶囊状态层（M3 state layer） */
  --h3d-press-bg: var(--md-surface-container-high);
  --h3d-press-bd: var(--md-outline-variant);
  --h3d-press-bg-hi: var(--md-surface-container-highest);
  --h3d-press-bd-hi: rgba(168,199,250,.48);

  /* 焦点环（M3 Google Blue focus indicator） */
  --h3d-focus: var(--md-primary);
  --h3d-focus-ring: 2px solid #a8c7fa;
  --h3d-focus-glow: 0 0 0 3px rgba(168,199,250,.22);

  /* 语义色（M3 Dark 色板） */
  --h3d-char:  var(--md-success); --h3d-char-a:  rgba(129,201,149,.38);
  --h3d-prop:  #d0bcff;           --h3d-prop-a:  rgba(208,188,255,.38);
  --h3d-scene: #7fcfff;           --h3d-scene-a: rgba(127,207,255,.38);
  --h3d-other: var(--md-outline); --h3d-other-a: rgba(142,144,153,.32);
  --h3d-warn:  var(--md-warning); --h3d-bad:     var(--md-error);
  --h3d-acc:   var(--md-primary);
  --h3d-blue:  var(--md-primary);
  --h3d-blue-a: rgba(168,199,250,.18);
  --h3d-info-a: rgba(168,199,250,.44);
  --h3d-danger-a: rgba(242,184,181,.48);
  --h3d-card-bg: var(--md-surface-container);
  --h3d-card-bd: var(--md-outline-variant);

  /* M3 Shape Scale */
  --h3d-r-xs: 8px;
  --h3d-r-sm: 10px;
  --h3d-r-md: 12px;
  --h3d-r-lg: 16px;
  --h3d-r-pill: 999px;

  /* M3 Type Scale（节点面板紧凑投影） */
  --h3d-fs-foot: 11px;
  --h3d-fs-cap: 12px;
  --h3d-fs-body: 12px;
  --h3d-fs-subhead: 13px;

  /* M3 Emphasized Easing */
  --h3d-ease: cubic-bezier(.2, 0, 0, 1);
  --h3d-ease-spring: cubic-bezier(.2, 0, 0, 1);
  --h3d-dur: .2s;
  --h3d-dur-fast: .14s;

  --h3d-txt-shadow: none;
}
/* 高性能 M3 Tonal Surface 容器：移除 backdrop-filter，画布缩放平移丝滑不发灰 */
.h3d .h3d-glass,
.h3d-glass {
  background: var(--md-surface-container);
  border: 1px solid var(--md-outline-variant);
  box-shadow: var(--h3d-lift-sm);
}
.h3d .h3d-glass--strong,
.h3d-glass--strong {
  background: var(--md-surface-container-high);
  border: 1px solid var(--md-outline-variant);
}

/* ========= 外框：只是排版容器，不画任何背景/边框 ========= */
/* ★ 底部 padding 归零：用户要「背景层紧跟文本框」——节点紫底的下边缘要贴着
 *   textarea 的下边框，中间不留多余空白。此处一旦留白（哪怕是 6px/14px），
 *   视觉上就是"文本框浮在背景上、底下空一截"。
 *   留白的正当来源只剩 textarea 自身的 padding(7px) + border(1px)，那属于
 *   文本框本体，保留。 */
.h3d { font: 11px/1.55 ui-sans-serif, system-ui, -apple-system, sans-serif;
       color: #e0e0e0; background: transparent; border: 0;
       padding: 4px 0 0; box-sizing: border-box;
       display: flex; flex-direction: column; gap: 9px;
       min-width: 0;
       container-type: inline-size; container-name: h3d; }
.h3d *, .h3d *::before, .h3d *::after { box-sizing: border-box; }

/* ========= 版块：细分隔线分区，不做成独立卡片 ========= */
/* ★ flex: none 必须有：.h3d 是 flex column，默认 flex-shrink:1 会把版块压扁
 *   去凑容器的高度（实测「7 参考图」被从 1116px 压到 148px）。一旦压缩，
 *   root.scrollHeight 量到的就是"被压缩后"的高度而不是内容真实高度 ——
 *   折叠/展开时压缩一解除，内容弹回自然高度，节点高度就一路棘轮上涨
 *   （实测 1381 → 2470 → 2857）。禁掉收缩后 scrollHeight 恒为真实值。 */
.h3d-sec { display: flex; flex-direction: column; gap: 6px; min-width: 0;
           flex: none; }
/* 版块之间：从实线改为**渐隐分隔线** —— 两端淡出比一条硬线更安静，
 * 也和玻璃的柔和边缘语言一致（第 18 轮）。 */
.h3d-sec:not([hidden]) ~ .h3d-sec:not([hidden]) { border-top: 0; padding-top: 9px; position: relative; }
.h3d-sec:not([hidden]) ~ .h3d-sec:not([hidden])::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 1px;
  background: linear-gradient(90deg, transparent, #2c2c2e 18%, #2c2c2e 82%, transparent);
  pointer-events: none; }

.h3d-hd { display: flex; align-items: center; gap: 8px; min-height: 22px;
          min-width: 0; }
.h3d-hd .h3d-title { font-size: 11px; font-weight: 600; color: #d8d8d8;
                     letter-spacing: .02em; cursor: pointer; user-select: none;
                     transition: color var(--h3d-dur-fast); }
.h3d-hd .h3d-title:hover { color: #fff; }
.h3d-hd .h3d-tag { font-size: 10px; color: #7d7d7d; }
.h3d-hd .h3d-tag.is-ok  { color: var(--h3d-acc); }
.h3d-hd .h3d-tag.is-bad { color: var(--h3d-bad); }
/* is-warn 以前只是个被赋值却没人样化的类名（js:8125 的"已改 N 段"一直是灰的，
   与未解析的中性灰分不清）。三档齐全，①-C 的严重级别才有地方落。 */
.h3d-hd .h3d-tag.is-warn { color: var(--h3d-warn); }
.h3d-hd .h3d-spacer { flex: 1 1 auto; min-width: 0; }

.h3d-bd { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
.h3d-bd.collapsed { display: none; }

/* ========= 按钮（第 18 轮：Liquid Glass interactive 玻璃）=========
 * Apple 把按钮归为"控件层"，正是 Liquid Glass 的适用对象。
 * ★ 但按钮**不带 backdrop-filter** —— 它们浮在已经有玻璃的版块上，
 *   再叠一层就是 glass-on-glass（Apple 明确要求节制）。改用
 *   「半透明填充 + 顶部亮线 + 描边」在玻璃面上**压印**出立体感。 */
.h3d-btn { height: 28px; padding: 0 13px; font-size: 11px; font-weight: 500; line-height: 1;
           background: var(--md-surface-container-high); color: var(--md-on-surface);
           border: 1px solid var(--md-outline-variant); border-radius: var(--h3d-r-pill);
           cursor: pointer; white-space: nowrap;
           transition: background var(--h3d-dur-fast) var(--h3d-ease),
                       border-color var(--h3d-dur-fast) var(--h3d-ease),
                       color var(--h3d-dur-fast) var(--h3d-ease),
                       transform .1s var(--h3d-ease); }
.h3d-btn:focus { outline: 0; }
.h3d-btn:focus-visible { outline: var(--h3d-focus-ring);
                          outline-offset: -2px;
                          box-shadow: var(--h3d-focus-glow); }
.h3d-btn:hover { background: var(--md-surface-container-highest);
                 border-color: rgba(168,199,250,.48); color: #fff; }
.h3d-btn:active { transform: scale(.97); }
.h3d-btn.is-primary { background: var(--md-primary); border-color: transparent;
                      color: var(--md-on-primary); font-weight: 600; }
.h3d-btn.is-primary:hover { background: #c2d8fc; border-color: transparent;
                            color: var(--md-on-primary); }
.h3d-btn:disabled { opacity: .38; cursor: default; transform: none;
                    box-shadow: none; }
/* 批量模式进行中：M3 Primary Container 态 */
.h3d-btn.is-on { background: var(--md-primary-container);
                 border-color: var(--md-primary); color: var(--md-on-primary-container); }
.h3d-btn.is-on:hover { background: #0c52c3; }

/* ========= 1) 项目信息：一行紧凑键值（不再套卡片，直接贴在节点上） ========= */
.h3d-meta { display: flex; flex-wrap: wrap; gap: 3px 18px;
            padding: 1px 0 2px; background: transparent;
            border: 0; border-radius: 0; min-width: 0; }
.h3d-item { display: flex; align-items: baseline; gap: 6px; min-width: 0; }
.h3d-item .k { font-size: 10px; color: #7d7d7d; flex: none; }
.h3d-item .v { font-size: 12px; font-weight: 500; color: #eaeaea;
               font-variant-numeric: tabular-nums;
               overflow-wrap: anywhere; word-break: break-word; min-width: 0; }
.h3d-item .v.is-empty { color: #555; font-weight: 400; }
.h3d-item .v .sub { font-size: 10px; font-weight: 400; color: #7d7d7d; }

/* 元信息行（原「规则版本 / 布局 / 会话 / 参考图槽」扩展行）已于
   2026-09-24 18:23 按用户要求**删除**：面板只保留 6 项头部，
   CSS 一并移除，不留死样式。 */

/* ========= 修脸质检（2026-10-06）=========
 * 一行开关 + 两枚压印钮 + 一条报告。材质全部走既有 --h3d-* 令牌，
 * 所以它和参考图卡片、段块玻璃是同一套语言（README 的 Liquid Glass 规则：
 * 内容层不玻璃，这里只有按钮与文字，没有缩略图）。
 * 无障碍：报告色不单独承载语义 —— 失败时除了红色还带「未通过」字样，
 * 纯文字/高对比模式下仍然可读（Increase Contrast 下白描边见下）。 */
.h3d-fqc-label { font: 10px/1 system-ui, sans-serif; color: #9a9a9a;
                 min-width: 76px; }
.h3d-fqc-ctrls { display: flex; align-items: center; gap: 5px; min-width: 0; }
.h3d-fqc-num { font: 10.5px/1 system-ui, sans-serif; color: #d8d8d8;
               min-width: 14px; text-align: center; font-variant-numeric: tabular-nums; }
.h3d-fqc-report { margin-top: 8px; font: 9.5px/1.5 system-ui, sans-serif;
                  color: #8a8a8a; white-space: pre-wrap; word-break: break-word;
                  padding: 6px 8px; border-radius: var(--h3d-r-sm);
                  background: rgba(255,255,255,.04);
                  border: 1px solid rgba(255,255,255,.07); }
.h3d-fqc-report.is-ok  { color: var(--h3d-acc);  border-color: rgba(48,209,88,.28); }
.h3d-fqc-report.is-bad { color: var(--h3d-bad);  border-color: rgba(255,139,139,.30); }

/* ========= 2) 参考图（2026-09-16 第 17 轮：Apple Liquid Glass 设计语言）=========
 *
 * 第 16 轮的遮罩式 hover 面板方向已确认正确，本轮按 Apple Liquid Glass 规范
 * 逐条打磨材质本身。规范来源（都是实测查证的，不是凭印象）：
 *   · developer.apple.com/documentation/technologyoverviews/liquid-glass
 *   · developer.apple.com/design/human-interface-guidelines/materials
 *   · WWDC25 Session 219「Meet Liquid Glass」+ 219/356/323 系列
 *
 * ---- 抄过来的四条硬规则 ----
 *
 * ① **玻璃是「漂浮的功能层」，不是内容层材质。**
 *    Apple 原文："Liquid Glass forms a distinct functional layer for controls and
 *    navigation elements ... Don't use Liquid Glass in the content layer."
 *    → 应用在这里：**缩略图本身是内容，绝不上玻璃**（保持纯粹的照片）。
 *      玻璃只给「覆盖在内容之上的功能层」——即 hover 遮罩、操作按钮、批量条。
 *      这是本轮最重要的一条：第 16 轮遮罩用的是"深灰蒙版"，本质是把内容压暗；
 *      Liquid Glass 的做法是**用玻璃浮在内容上**，让缩略图透过玻璃仍然可辨。
 *
 * ② **regular 变体：模糊 + 调整背景亮度（luminosity）以保证可读性。**
 *    Apple 原文："The regular variant blurs and adjusts the luminosity of background
 *    content to maintain legibility."
 *    → 应用：backdrop-filter 用 blur() + brightness() + saturate() 三件套。
 *      brightness 是关键 —— 只模糊不调亮度，浅色照片上的白字仍然看不清。
 *
 * ③ **明亮背景下加 35% 深色变暗层（这是 Apple 文档里唯一的硬性数字）。**
 *    Apple 原文："If the underlying content is bright, consider adding a dark
 *    dimming layer of 35% opacity."
 *    → 应用：遮罩底色用 rgba(0,0,0,.35)，叠在玻璃层之内（不是替代模糊）。
 *
 * ④ **节制使用；不要 glass-on-glass 嵌套。**
 *    Apple 原文："Use Liquid Glass effects sparingly."
 *    实践笔记的检查清单："是否出现 glass-on-glass 的嵌套层叠"
 *    → 应用：**一层玻璃，中间不开洞**。.veil 是唯一玻璃面，
 *      里面的按钮不再各自带玻璃 —— 改用「高光描边 + 半透明白填充」在玻璃上"压印"，
 *      视觉上仍是玻璃的一部分，但没有第二层 backdrop-filter（那会又慢又脏）。
 *
 * ---- 视觉三要素（Liquid Glass 的招牌）----
 *
 *  · **specular rim（边缘高光）**：玻璃边缘有一道 1px 的亮线，模拟真实玻璃
 *    边缘的折射高光。实现在 .h3d-ref::after —— 用 inset 0 0 0 1px 的
 *    **渐变边框**（上亮下暗、左亮右暗），比纯色 border 更像玻璃。
 *
 *  · **lensing（透镜感）**：玻璃边缘会让背后内容轻微位移/放大。
 *    CSS 做不到真正的光路折射，用两个近似手段叠加：
 *    backdrop-filter: blur() 给空间感 + 边缘高光给厚度感。
 *    刻意**不用** filter: url(#displacement) —— 那在 ComfyUI 的
 *    litegraph 画布（本身有 transform 缩放）里会产生错位，得不偿失。
 *
 *  · **背景自适应**：玻璃颜色不能写死。底下用半透明黑 + saturate() 吸背景色，
 *    再加 brightness() 自适应亮度 —— 深色缩略图自动变暗，浅色自动提亮，
 *    这就是 Apple 说的 "颜色会受到背后内容影响，而不是一块固定的半透明灰色"。
 *
 * ---- 圆角升级 ----
 * 第 16 轮是 5px（偏锐利、像老式桌面软件）。Liquid Glass 是 iOS 26 / macOS Tahoe
 * 的语言，圆角明显更大更松弛。卡片从 5px → **10px**；内部按钮是正圆不受影响。
 * 圆角变大后 overflow: hidden 的裁切必须继续成立，否则图片四角会露出来。
 */
.h3d-refs { display: grid; gap: 6px;
            grid-template-columns: repeat(auto-fill, minmax(93px, 1fr));
            min-width: 0; }
.h3d-ref { position: relative; aspect-ratio: 1 / 1; border-radius: var(--h3d-r-md);
           overflow: hidden; background: #1a1a1a;
           border: 1px solid #2e2e2e;
           transition: border-color var(--h3d-dur-fast), box-shadow var(--h3d-dur); }
.h3d-ref:hover { border-color: #4a4a4a; }
.h3d-ref.is-empty { border-style: dashed; border-color: #333; }
.h3d-ref img { width: 100%; height: 100%; object-fit: cover; display: block; }
.h3d-ref .ph { width: 100%; height: 100%; display: flex; align-items: center;
               justify-content: center; color: #4a4a4a; font-size: 16px; }

/* 左侧色边 = 状态条（缺图红 / 未引用黄 / 正常无）。
 * 放在最底层（z-index 1），hover 遮罩盖上来时它仍然可见 —— 状态是
 * "这张图有没有问题"的常驻信息，不该被 hover 面板吞掉。 */
.h3d-ref::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0;
                   width: 4px; z-index: 1; pointer-events: none;
                   background: transparent; }
.h3d-ref.is-unused::before { background: rgba(232,184,58,.9); }   /* 未引用 → 黄 */
.h3d-ref.is-missing::before { background: rgba(224,82,82,.9); }   /* 缺图 → 红 */
.h3d-ref.is-missing { border-style: dashed; border-color: #e05252; }

/* ★ specular rim 边缘高光（Liquid Glass 招牌）
 * 用 inset box-shadow 画一道 1px 亮线贴在卡片内边。之所以用 box-shadow 而不是
 * border，是因为它能**只在内侧**、且能和状态色边（::before）共存不打架。
 * 上边亮（模拟光从上方来）、下边暗，这就是玻璃的"厚度感"。
 * z-index 2：压在图片之上、遮罩之下 —— 遮罩浮现时高光被玻璃自己接管。 */
.h3d-ref::after { content: ""; position: absolute; inset: 0; z-index: 2;
                  border-radius: inherit; pointer-events: none;
                  box-shadow: var(--h3d-rim); }
.h3d-ref:hover::after { box-shadow: inset 0 1px 0 rgba(255,255,255,.22),
                                    inset 0 -1px 0 rgba(0,0,0,.32); }

/* 分类圆点 = 左下角 8px 色点。**默认态唯一的徽标**，颜色即分类
 * （角色绿 / 环境蓝 / 道具紫 / 自行判断灰），手动指定 = 外加白圈。
 * hover 时整卡进遮罩，圆点隐去（分类大字会顶上来，不必重复）。 */
.h3d-ref .dot { position: absolute; left: 8px; bottom: 8px; z-index: 2;
                width: 9px; height: 9px; border-radius: 50%;
                background: transparent; cursor: help;
                box-shadow: 0 0 0 1px rgba(0,0,0,.45);
                transition: opacity .12s; }
.h3d-ref .dot.k-char  { background: var(--h3d-char);  }
.h3d-ref .dot.k-prop  { background: var(--h3d-prop); }
.h3d-ref .dot.k-scene { background: var(--h3d-scene); }
.h3d-ref .dot.k-other { background: var(--h3d-other); }
.h3d-ref .dot.is-manual { box-shadow: 0 0 0 1.5px #fff, 0 0 0 2.5px rgba(0,0,0,.6); }
.h3d-ref:hover .dot { opacity: 0; }        /* 进遮罩后让位给分类大字 */

/* ---- 遮罩层 .veil：唯一的一层 Liquid Glass（regular 变体）----
 * 玻璃 = 模糊(blur) + 亮度自适应(brightness) + 饱和度吸收(saturate)
 *        + Apple 的 35% 变暗层 + 一道边缘高光。
 * 全部叠在同一个 backdrop-filter 里 —— **只做一层**，不嵌套。 */
.h3d-ref .veil { position: absolute; inset: 0; z-index: 3;
                 display: flex; flex-direction: column;
                 padding: 6px 7px;
                 border-radius: inherit;
                 background: rgba(16, 18, 22, .76);
                 /* specular rim：边缘高光，层次清晰不模糊 */
                 box-shadow: var(--h3d-rim-lg);
                 opacity: 0; pointer-events: none;
                 /* 出现用 Apple 偏爱的平滑曲线，不是生硬的 linear */
                 transition: opacity var(--h3d-dur) var(--h3d-ease); }
.h3d-ref:hover .veil { opacity: 1; pointer-events: auto; }
.h3d-ref.is-selecting .veil { display: none; }   /* 多选模式：遮罩让位给勾选 */

/* ① 顶部细行：左=引用次数，右=槽位号。字号压到 9.5px，不抢主信息。
 * 玻璃上的文字靠"vibrancy"等效手段保证可读：略高的字重 + 极淡的暗色投影
 * （投影只为了让文字从玻璃的亮度变化里浮出来，不是装饰）。 */
.h3d-ref .veil .vtop { display: flex; align-items: center;
                       justify-content: space-between;
                       font-size: 9.5px; line-height: 1.5;
                       color: rgba(255,255,255,.62);
                       font-variant-numeric: tabular-nums;
                       text-shadow: 0 1px 2px rgba(0,0,0,.5); }
.h3d-ref .veil .vtop .cnt { color: rgba(255,255,255,.92); font-weight: 600; }
.h3d-ref .veil .vtop .cnt.is-warn { color: #ff9f0a; }
.h3d-ref .veil .vtop .cnt.is-bad  { color: #ff453a; }
.h3d-ref .veil .vtop .sid { color: rgba(255,255,255,.5); }

/* ② 中间：分类大字（自动占满剩余高度并居中）——主信息，最醒目。
 * 玻璃上做大字要更亮更实：字号 14px、字重 700、双层 text-shadow
 * （近处一道深色压边 + 远处一道扩散）——这是让文字"贴在玻璃表面"的关键。 */
.h3d-ref .veil .vkind { flex: 1 1 auto;
                        display: flex; align-items: center; justify-content: center;
                        font-size: 14px; font-weight: 700; line-height: 1;
                        letter-spacing: .3px; color: #fff;
                        text-shadow: 0 1px 2px rgba(0,0,0,.55),
                                     0 0 8px rgba(0,0,0,.35); }
.h3d-ref .veil .vkind.k-char  { color: #30d158; }
.h3d-ref .veil .vkind.k-prop  { color: #bf5af2; }
.h3d-ref .veil .vkind.k-scene { color: #64d2ff; }
.h3d-ref .veil .vkind.k-other { color: #dcdcdc; }
/* 判不出来 → 提示可手动指定，用暗灰小字，别冒充一个分类 */
.h3d-ref .veil .vkind.is-none { font-size: 10px; font-weight: 400;
                                color: rgba(255,255,255,.55); letter-spacing: 0;
                                text-shadow: 0 1px 2px rgba(0,0,0,.5); }

/* ③ 底部：三个圆形操作按钮横排。
 * ★ 宽度预算（第 16 轮实测）：卡片最小宽 93px，去 2px 边框 + veil 左右各 7px 内边距
 *   → 可用 77px。按钮 22px + 间距 4px = 3×22 + 2×4 = 74px，**留 3px 余量**
 *   防止亚像素取整 / 滚动条挤占导致换行或裁切。
 *   最初写的 30px + 8px 间距 = 106px 会横向溢出（被 verify_veil_geometry.js 抓到），
 *   后来 22px + 5px = 76px 只剩 1px 余量、太贴边 —— 这就是"设计稿好看、
 *   真机溢出"的典型坑：数字必须按**最窄卡**算，且要留缓冲，不能顶格。
 * 22px 命中区与第 15 轮侧边钮持平，但三枚集中成排、整卡遮罩可点，
 * 指针不必离开卡片就能命中，实际点击难度低得多。
 *
 * ★ 规则④：按钮**不再各带一层玻璃**（避免 glass-on-glass）。
 *   改用「半透明白填充 + 高光描边 + 顶部亮线」在玻璃面上"压印"出立体感 ——
 *   视觉上仍是同一块玻璃的一部分，但没有第二层 backdrop-filter。
 *   这也解决了浅色缩略图上的可读性：玻璃已经统一压暗 + 调亮度了，
 *   按钮只需在玻璃之上再区分一层即可。 */
.h3d-ref .veil .vacts { flex: none;
                        display: flex; align-items: center; justify-content: center;
                        gap: 4px; }
.h3d-ref .veil .vact { width: 22px; height: 22px; border-radius: 50%;
                       cursor: pointer; flex: none;
                       display: flex; align-items: center; justify-content: center;
                       /* interactive 玻璃的按压感：半透明白填充 + 顶部亮线 */
                       background: rgba(255,255,255,.16);
                       border: 1px solid rgba(255,255,255,.30);
                       box-shadow: inset 0 1px 0 rgba(255,255,255,.28),
                                   0 1px 2px rgba(0,0,0,.28);
                       color: #fff; font-size: 11px; line-height: 1;
                       text-shadow: 0 1px 2px rgba(0,0,0,.45);
                       transition: background .12s, border-color .12s,
                                   box-shadow .12s, transform .1s; }
/* hover = 玻璃被"点亮"：填充变亮、高光变强、轻微上浮 */
.h3d-ref .veil .vact:hover { background: rgba(255,255,255,.30);
                             border-color: rgba(255,255,255,.55);
                             box-shadow: inset 0 1px 0 rgba(255,255,255,.45),
                                         0 2px 5px rgba(0,0,0,.35);
                             transform: translateY(-1px); }
/* active = 按下去，回弹到原位，符合 macOS 物理直觉 */
.h3d-ref .veil .vact:active { transform: translateY(0) scale(.94);
                              box-shadow: inset 0 1px 2px rgba(0,0,0,.3); }
/* 三枚各自的语义色（都用同一个"玻璃 tint"手法：半透明色填充，不换材质） */
.h3d-ref .veil .vact.is-cycle:hover  { background: rgba(55,138,221,.55);
                                       border-color: rgba(163,201,245,.75); }
.h3d-ref .veil .vact.is-danger:hover { background: rgba(224,75,58,.55);
                                       border-color: rgba(255,139,139,.75); }

/* 圆点轻量反馈：刚被点过的卡片，圆点外圈 0.55s 出现一道细色环后收回。
 * 不靠 hover 永久保持（用户反馈：点完回头看画面，啥痕迹都没）。 */
.h3d-ref .dot::after { content: ""; position: absolute;
                       left: 50%; top: 50%;
                       width: 9px; height: 9px; border-radius: 50%;
                       transform: translate(-50%, -50%) scale(1);
                       border: 1.5px solid currentColor; opacity: 0;
                       color: transparent; }
.h3d-ref.is-just-clicked .dot::after {
  animation: h3d-dot-pulse .55s ease-out;
  color: var(--h3d-dot-ring, #30d158);   /* 默认绿，JS 会按分类色覆写 */
}
@keyframes h3d-dot-pulse {
  0%   { opacity: 0; transform: translate(-50%, -50%) scale(1); }
  20%  { opacity: .95; }
  100% { opacity: 0; transform: translate(-50%, -50%) scale(2.6); }
}

/* 卡片底部的「图片N」独立条已取消：槽位号挪进遮罩层右上角，
 * 常驻态只留圆点 —— 零遮挡看全图。 */

/* ---- 无障碍降级三件套（Apple 要求"不是补丁，而是默认约束"）----
 * Liquid Glass 会自动尊重系统无障碍设置。CSS 侧的等效实现：
 * ★ 第 18 轮起作用域提到**全包**（原来只在 .h3d-ref 上）——
 *   现在每个浮层都是玻璃（veil / pveil / ctx / mention / pop / bulkbar），
 *   无障碍约束必须一起跟上，否则"参考图正常、右键菜单糊成一片"。 */

/* ① Reduce Motion：关掉所有过渡/动画，玻璃变静态（不 morph、不脉冲） */
@media (prefers-reduced-motion: reduce) {
  .h3d, .h3d *, .h3d *::before, .h3d *::after,
  .h3d-ctx, .h3d-ctx *, .h3d-mention, .h3d-mention *,
  .h3d-pop, .h3d-pop * {
    animation-duration: .001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: .001ms !important;
  }
  .h3d-ref .veil .vact:hover, .h3d-ref .veil .vact:active,
  .h3d-plan-card .pveil .pact:hover,
  .h3d-plan-card .pveil .pact:active,
  .h3d-lang-tab:hover, .h3d-lang-tab:active,
  .h3d-seg:hover, .h3d-bulkbar .pill:hover,
  .h3d-bulkbar .pill:active, .h3d-hd .h3d-ix:hover,
  .h3d-btn:hover, .h3d-btn:active { transform: none; }
}

/* ② Reduce Transparency：玻璃转成不透明磨砂 —— 保证阅读对比度。
 *    Apple 原文："开启后，玻璃会更偏磨砂、更不透明，以保证阅读对比度。"
 *    做法：把 backdrop-filter 关掉、背景改成接近实色的深色。
 *    ★ 覆盖全部浮层：漏一个就会在开启该设置时"一半实一半透"。 */
@media (prefers-reduced-transparency: reduce) {
  .h3d-ref .veil,
  .h3d-plan-card .h3d-plan-bd.is-preview .pveil,
  .h3d-ctx, .h3d-mention, .h3d-pop, .h3d-bulkbar,
  .h3d-glass, .h3d-glass--strong {
    background: rgba(18, 18, 20, .96);
    backdrop-filter: none;
    -webkit-backdrop-filter: none;
  }
  .h3d-ref::after { box-shadow: none; }
  /* 压印控件（按钮/胶囊）本身没 blur，但半透明白底在全不透明模式下
     会显得"脏"—— 提高不透明度让它读起来像实体按钮。 */
  .h3d-btn, .h3d-lang-tab, .h3d-bulkbar .pill,
  .h3d-ref .veil .vact, .h3d-plan-card .pveil .pact {
    background: rgba(255,255,255,.20);
    border-color: rgba(255,255,255,.34);
  }
}

/* ③ Increase Contrast：整体更高对比、边界更清晰。
 *    做法：加深玻璃底色、加强高光描边、文字提到纯白、圆点加白圈。 */
@media (prefers-contrast: more) {
  .h3d-ref .veil,
  .h3d-plan-card .h3d-plan-bd.is-preview .pveil,
  .h3d-ctx, .h3d-mention, .h3d-pop, .h3d-bulkbar {
    background: rgba(0, 0, 0, .78);
    box-shadow: inset 0 0 0 1px rgba(255,255,255,.5);
  }
  .h3d-ref .veil .vtop,
  .h3d-plan-card .pveil .ptop { color: rgba(255,255,255,.9); }
  .h3d-ref .veil .vtop .cnt,
  .h3d-ref .veil .vkind,
  .h3d-plan-card .pveil .pkind,
  .h3d-plan-card .pveil .pkind .sub,
  .h3d-ctx-item, .h3d-mention-item { color: #fff; }
  .h3d-ref .veil .vact,
  .h3d-plan-card .pveil .pact,
  .h3d-btn, .h3d-lang-tab, .h3d-bulkbar .pill {
    background: rgba(255,255,255,.28);
    border-color: rgba(255,255,255,.7); }
  .h3d-ref .dot { box-shadow: 0 0 0 1.5px #fff, 0 0 0 2.5px rgba(0,0,0,.8); }
  .h3d-ctx-sep { background: rgba(255,255,255,.34); }
}

/* 多选模式 = 卡片四周描边变绿，浮出左上角勾选圈
 * 多选模式下点击 = 选中/取消选中，不再是切分类 */
.h3d-ref.is-selecting { cursor: pointer; }
.h3d-ref.is-selected { border-color: #30d158; box-shadow: inset 0 0 0 1.5px #30d158; }
.h3d-ref .pick { display: none;
                 position: absolute; top: 4px; left: 4px; z-index: 4;
                 width: 18px; height: 18px; border-radius: 50%;
                 background: rgba(0,0,0,.78); border: 1.5px solid #aaa;
                 color: #fff; font-size: 12px; line-height: 1;
                 align-items: center; justify-content: center; }
.h3d-ref.is-selecting .pick { display: flex; }
.h3d-ref.is-selected .pick { background: #30d158; border-color: #30d158; color: #0d1a11; }
.h3d-ref.is-selected .pick::after { content: "✓"; font-weight: 700; }

/* 「添加图片」占位卡片（第 17 轮：圆角跟卡片一起升到 10px，
 * hover 时给一道 glass 高光，和参考图卡片的 specular rim 呼应） */
.h3d-ref-add { position: relative;
               aspect-ratio: 1 / 1; border-radius: 10px; cursor: pointer;
               border: 1px dashed #3a3a3a; background: #171717;
               display: flex; flex-direction: column; align-items: center;
               justify-content: center; gap: 2px; color: #6f6f6f; font-size: 9.5px;
               transition: border-color .12s, color .12s, background .12s; }
.h3d-ref-add::after { content: ""; position: absolute; inset: 0;
                      border-radius: inherit; pointer-events: none;
                      box-shadow: inset 0 1px 0 rgba(255,255,255,.14);
                      transition: box-shadow .12s; }
.h3d-ref-add:hover { border-color: #30d158; color: #30d158; background: #1a1f1a; }
.h3d-ref-add:hover::after { box-shadow: inset 0 1px 0 rgba(48,209,88,.35); }
.h3d-ref-add .plus { font-size: 17px; line-height: 1; }
.h3d-file { display: none; }

/* 顶部「参考图 N / M」+ 缺失警示条 */
.h3d-hd .h3d-refstat { display: inline-flex; align-items: center; gap: 6px;
                        font-size: 10px; color: #8a8a8a; margin-left: 2px; }
.h3d-hd .h3d-refstat .num { color: #d8d8d8; font-weight: 600;
                            font-variant-numeric: tabular-nums; }
.h3d-hd .h3d-refstat .sep { color: #555; }
.h3d-hd .h3d-refstat .miss { padding: 1px 5px; border-radius: 3px;
                              background: rgba(232,184,58,.18); color: #e8b83a;
                              font-size: 9.5px; line-height: 1.4; }
/* 「已齐」用暗绿，跟「缺 N」的黄形成对比；不是错误态就不该抢视线 */
.h3d-hd .h3d-refstat .miss.is-ok { background: rgba(48,209,88,.14); color: #30d158; }

/* 批量应用条：进入多选 + 至少选一张时，从面板底部滑出。
 * 第 17 轮：这是**第二处浮在内容之上的功能层**，按规则①也算 Liquid Glass 的适用范围
 * （它是"控件层"，不是内容层）。所以换成玻璃材质，但用**偏绿 tint** 表达"应用态"。
 * ★ 关键是几何：这是浮动条，必须离边缘留白（Apple 的 floating 控件从不贴边），
 *   所以加 margin 而不是贴死底部。 */
/* 批量操作条：玻璃浮层 + 绿色 tint（表示"多选态"）。
   ★ 第 18 轮起改吃令牌 —— 与 .h3d-ctx / .h3d-pop / .veil 完全同源，
     改 --h3d-glass-blur 一处，全包玻璃一起变。 */
.h3d-bulkbar { position: sticky; bottom: 0; z-index: 10;
               display: flex; align-items: center; gap: 8px;
               margin: 6px 2px 2px; padding: 7px 10px;
               border-radius: var(--h3d-r-lg);
               background: rgba(20, 40, 28, .92);
               border: 1px solid rgba(79, 255, 143, .34);
               box-shadow: var(--h3d-rim-lg), 0 6px 18px rgba(0,0,0,.45);
               color: #e2f7e7; font-size: 11px;
               transition: background var(--h3d-dur-fast),
                           box-shadow var(--h3d-dur-fast); }
.h3d-bulkbar .lbl { color: #9fd8ae; }
.h3d-bulkbar .pill { padding: 4px 11px; border-radius: var(--h3d-r-pill);
                     cursor: pointer;
                     background: var(--h3d-press-bg);
                     border: 1px solid var(--h3d-press-bd);
                     box-shadow: var(--h3d-rim-hi);
                     color: #eaf7ec; font-size: 10.5px; line-height: 1.5;
                     transition: background var(--h3d-dur-fast),
                                 box-shadow var(--h3d-dur-fast), transform .1s; }
.h3d-bulkbar .pill:hover { background: var(--h3d-press-bg-hi);
                           border-color: var(--h3d-press-bd-hi);
                           box-shadow: inset 0 1px 0 rgba(255,255,255,.36),
                                       var(--h3d-lift-sm);
                           transform: translateY(-1px); }
.h3d-bulkbar .pill:active { transform: translateY(0) scale(.95); }
/* 四类分类胶囊：同一个玻璃 tint 手法，只换色相 —— 色值走 --h3d-* 令牌，
   与参考图卡片的分类圆点/大字**永远同色**。 */
.h3d-bulkbar .pill.k-char:hover  { background: var(--h3d-char-a);  border-color: var(--h3d-char);  color: #fff; }
.h3d-bulkbar .pill.k-prop:hover  { background: var(--h3d-prop-a);  border-color: var(--h3d-prop);  color: #fff; }
.h3d-bulkbar .pill.k-scene:hover { background: var(--h3d-scene-a); border-color: var(--h3d-scene); color: #fff; }
.h3d-bulkbar .pill.k-other:hover { background: var(--h3d-other-a); border-color: var(--h3d-other); color: #fff; }
.h3d-bulkbar .cancel { margin-left: auto; cursor: pointer;
                       color: rgba(255,255,255,.6);
                       font-size: 14px; line-height: 1; padding: 0 4px;
                       transition: color .12s; }
.h3d-bulkbar .cancel:hover { color: #fff; }

.h3d-hint { font-size: 10px; color: #6f6f6f; line-height: 1.45; }

/* ========= 3) 分镜时间线 ========= */
.h3d-bar-row { display: flex; align-items: center; gap: 9px; min-width: 0; }
.h3d-bar { flex: 1 1 auto; height: 5px; background: #2a2a2a;
           border-radius: 3px; overflow: hidden; min-width: 40px; }
.h3d-bar > i { display: block; height: 100%; width: 0;
               background: linear-gradient(90deg, #2a6b4a, #30d158);
               border-radius: 3px; transition: width .15s ease; }
.h3d-bar-text { font-size: 10px; color: #8a8a8a; flex: none;
                font-variant-numeric: tabular-nums; }

/* 段块：未渲=静态缩略图；渲完=实时视频替换
   ★ Liquid Glass 第 1 条：玻璃**不上内容层** —— 段块里的缩略图/视频是内容，
     所以只把"外框"做成玻璃语言（圆角 + rim 高光 + 状态描边），
     绝不给缩略图本身套 backdrop-filter。 */
.h3d-segs { display: flex; gap: 3px; min-width: 0; }
.h3d-seg { position: relative; flex: 1 1 0; min-width: 30px; height: 87px;
           /* ★ 第 21 轮：与 .h3d-ref 同款玻璃语言。rim 改走 ::after —— 这样
              状态色 glow（is-active）才能独占 cell 的 box-shadow 而不打架。
              hover 也不再 lift（translateY -1px）—— 玻璃层要"稳"，微跳动
              反而破坏 Liquid Glass 的厚度感。 */
           border-radius: var(--h3d-r-md); overflow: hidden;
           background: rgba(255,255,255,.04);
           border: 1px solid rgba(255,255,255,.10);
           cursor: pointer;
           transition: border-color var(--h3d-dur-fast),
                       box-shadow var(--h3d-dur-fast); }
/* ★ 与参考图同款：rim 由 ::after 承担，inset 上下渐变（亮上暗下），玻璃厚度感。
   z-index 2 —— 压在图片/视频之上、状态点/勾选框之下，hover 浮现时高光自动接管。 */
.h3d-seg::after { content: ""; position: absolute; inset: 0; z-index: 2;
                  border-radius: inherit; pointer-events: none;
                  box-shadow: var(--h3d-rim);
                  transition: box-shadow var(--h3d-dur-fast); }
.h3d-seg:hover { border-color: rgba(255,255,255,.24); }
.h3d-seg:hover::after { box-shadow: inset 0 1px 0 rgba(255,255,255,.22),
                                    inset 0 -1px 0 rgba(0,0,0,.32); }
/* ★ 与 .h3d-ref .dot 同款：渲染状态点用参考图同色令牌（--h3d-acc / --h3d-bad /
   灰中点），统一两个区域的状态语言。 */
.h3d-seg.is-done   { border-color: rgba(48,209,88,.42); }
/* is-active 的发光已经不在 rim 那一层（rim 搬去了 ::after），这里只剩 glow。
   与 .h3d-seg:hover 的 rim 升级叠加即可："正在渲 + 被悬停"时同时亮。 */
.h3d-seg.is-active { border-color: var(--h3d-acc);
                     box-shadow: 0 0 0 1px rgba(48,209,88,.35),
                                 0 0 12px rgba(48,209,88,.22); }
.h3d-seg video, .h3d-seg img { width: 100%; height: 100%; object-fit: cover;
                               display: block; }
.h3d-seg .blank { width: 100%; height: 100%; opacity: .5;
                  background: repeating-linear-gradient(45deg,
                    transparent 0 5px, rgba(255,255,255,.045) 5px 6px); }
.h3d-seg .no { position: absolute; top: 2px; left: 4px; z-index: 2;
               font-size: 9.5px; font-weight: 700; color: #fff;
               text-shadow: 0 1px 3px rgba(0,0,0,.95); }
/* 段块右上"绿勾 ✓" —— 用户第 23 轮明确要求保留不动，沿用旧写法 */
.h3d-seg .st { position: absolute; top: 2px; right: 4px; z-index: 2;
               font-size: 9.5px; line-height: 1; }
.h3d-seg .st.is-done   { color: #30d158; }
.h3d-seg .st.is-todo   { color: #6a6a6a; }
.h3d-seg .st.is-active { color: #30d158; animation: h3d-blink .9s infinite; }
@keyframes h3d-blink { 50% { opacity: .25; } }
/* ★ 第 23 轮新增：参考图同款圆形状态点。
   位置：缩略图右下角（避开 .no 段号左上 / .st 状态右上 / .dur 时长右下=其实会撞，
   但参考图也是 dot 在左下，所以这里换到右下跟时长并排更对称；时长在 bottom:16px，
   dot 放 bottom:4px 贴底）。
   语义：渲染状态（done=实心绿 / todo=灰 / active=蓝闪烁）—— 与 .st 字符绿勾并存，
   绿勾是"字符徽标"，dot 是"参考图同款状态色块"。 */
.h3d-seg .dot { position: absolute; left: 6px; bottom: 6px; z-index: 2;
                width: 9px; height: 9px; border-radius: 50%;
                background: transparent;
                box-shadow: 0 0 0 1px rgba(0,0,0,.55);
                transition: opacity .12s; }
.h3d-seg .dot.is-done   { background: var(--h3d-acc); }
.h3d-seg .dot.is-todo   { background: #6a6a6a; }
.h3d-seg .dot.is-active { background: #4aa9ff; animation: h3d-blink .9s infinite; }
.h3d-seg:hover .dot { opacity: .9; }     /* 参考图:hover .dot 是 opacity:0，这里
                                            改成 .9 让 hover 时也可见（段块没有遮罩）。 */
/* 「提示词已改、待重渲」角标：段块右上琥珀色 ✎（让开状态 ●/✓/○ 的 right:4px），
   段块加一圈琥珀描边，一眼看出哪几段改过、需要重渲。 */
.h3d-seg .dirty { position: absolute; top: 2px; right: 14px; z-index: 3;
                  font-size: 9.5px; line-height: 1; color: #ffcf6b;
                  text-shadow: 0 1px 3px rgba(0,0,0,.95); }
.h3d-seg.is-dirty { box-shadow: 0 0 0 1px #ffcf6b99 inset; }
/* 质检不干净的段：右下角 ⚠（躲开右上 ✎ 与底部 .dur 那一排）。红色描边和上面
   琥珀的 .is-dirty（提示词已改待重渲）是两件事 —— 一个说"内容改了要重烧"，
   一个说"烧出来质检没放过"。 */
.h3d-seg .qc { position: absolute; bottom: 16px; right: 4px; z-index: 5;
               font-size: 10px; line-height: 1; color: #ff6b6b;
               text-shadow: 0 1px 3px rgba(0,0,0,.95); }
.h3d-seg.is-qc { box-shadow: 0 0 0 1px #ff6b6b99 inset; }

/* ★ 第 28 轮：段块「重渲」按钮改成参考图同款 Liquid Glass 浮窗 + 圆形按钮。
   之前是底部横条（"↻ 重渲该段"），占满段宽、跟视频画面抢戏；
   现在缩成右下角玻璃面板，里面一个 22px 圆形 ↻ 按钮 —— 与 .h3d-ref .vact
   完全同源（背景 + 模糊 + 高光都用同一组 --h3d-* 令牌），视觉语言统一。
   段块太矮放不下参考图的"顶部细行 + 中间大字 + 底部按钮"三段式，
   所以**只保留圆形按钮**这个核心视觉元素，玻璃材质照搬。 */
.h3d-seg .re-glass { position: absolute; inset: 0; z-index: 4;
                     padding: 5px;
                     /* ★ 第 39 轮：勾选框搬走后玻璃里只剩 ↻，回到第 32 轮
                        「单按钮居中」形态。hover 显现后只露 ↻ 入口。 */
                     display: flex; align-items: center; justify-content: center;
                     border-radius: inherit;
                     /* ★ 第 43 轮（2026-09-19）：与参考图 .h3d-ref .veil **完全同源**。
                        用户要求「鼠标滑过缩略图要玻璃模糊背景，和参考图缩略图统一」，
                        所以这里直接用同一组令牌 —— 模糊 + 亮度 + 饱和度 + 35% 变暗
                        + rim-lg，跟 .veil 一字不差。想调强度改 --h3d-glass-blur
                        一处即可，两边同时生效，不会再出现两个区域材质不一样。

                        ⚠ 历史留档：第 42 轮曾把它改成「只压暗、不模糊」，原因是
                        用户实测「hover 时画面一团模糊」。本轮按用户明确要求翻回来。
                        若再次觉得糊，只需把 --h3d-glass-blur 调小（例如 6px），
                        **不要**再单独给 .re-glass 写一套 —— 那正是两个区域
                        视觉分裂的根源。
                        覆盖范围仍是 inset:0（第 29 轮要求：铺满整个缩略图）。 */
                     background: rgba(16, 18, 22, .74);
                     box-shadow: var(--h3d-rim-lg);
                     opacity: 0; pointer-events: none;
                     transition: opacity var(--h3d-dur) var(--h3d-ease); }
.h3d-seg:hover .re-glass { opacity: 1; pointer-events: auto; }
/* 复用参考图 .h3d-ref .veil .vact 的圆形按钮写法 —— 半透明白填充 + 高光描边
   + 顶部亮线，绝不再叠一层 backdrop-filter（玻璃上盖玻璃 = 噪点叠叠乐）。
   ★ 第 32 轮：圆形按钮位置由 .re-glass 的 flex 推到中心（与本卡片
     「重渲该段」按钮 + 参考图卡片的「↻」圆形按钮三处保持一致 —— 同语义
     的入口在同一视觉位置，鼠标记一次就够）。 */
/* ★ 第 43 轮：与 .run 同层级 —— 两个都是段块上的**交互件**，之前一个是
   28px 圆形、另一个是 20px 方框，尺寸和材质都不在同一层，看起来像两类东西。
   现在统一到 22px：.vact 保持圆形（动作按钮的语义），.run 保持 3px 圆角方框
   （勾选框的语义），但**尺寸档位、描边、玻璃底料三者一致**。 */
.h3d-seg .re-glass .vact { width: 22px; height: 22px; border-radius: 50%;
                            cursor: pointer; flex: none;
                            /* ★ 第 33 轮：z-index: 6 只在 .re-glass 自己的
                               stacking context 内生效 —— 它带
                               position:absolute + z-index:4，本身就是独立
                               context，所以 .vact 实际最高到 z:4，
                               不会真的覆盖 z:5 的 .run。
                               视觉上 .run 与 .vact 横向错开 22px，本来就不重叠，
                               这个 z-index 留着是为了将来 .re-glass 内再添别的
                               子元素时（如「✗ 取消重渲」）.vact 排在最上。
                               ★ 第 42 轮：模糊滤镜已从 .re-glass 移除
                               （媒体层不许糊），stacking context 改由
                               position:absolute + z-index 提供，结论不变。 */
                            z-index: 6;
                            display: flex; align-items: center; justify-content: center;
                            background: rgba(255,255,255,.16);
                            border: 1px solid rgba(255,255,255,.30);
                            box-shadow: inset 0 1px 0 rgba(255,255,255,.28),
                                        0 1px 2px rgba(0,0,0,.28);
                            color: #fff; font-size: 14px; line-height: 1;
                            text-shadow: 0 1px 2px rgba(0,0,0,.45);
                            transition: background .12s, border-color .12s,
                                        box-shadow .12s, transform .1s; }
.h3d-seg .re-glass .vact:hover { background: rgba(255,255,255,.30);
                                  border-color: rgba(255,255,255,.55);
                                  box-shadow: inset 0 1px 0 rgba(255,255,255,.45),
                                              0 2px 5px rgba(0,0,0,.35);
                                  transform: translateY(-1px); }
.h3d-seg .re-glass .vact:active { transform: translateY(0) scale(.94);
                                   box-shadow: inset 0 1px 2px rgba(0,0,0,.3); }
/* ★ 第 29 轮：玻璃铺满（z-index 4）后，下层角标默认 z-index 2-3 会被盖住。
   把所有角标提到 z-index 5 浮在玻璃之上 —— 段号、状态、时长等关键信息
   hover 时仍清晰可读。视频/图片 z-index 保持默认（被玻璃柔和调暗），
   这是参考图的视觉语言：hover 看段信息 + 操作入口，不看视频细节。 */
.h3d-seg .no, .h3d-seg .st, .h3d-seg .dot,
.h3d-seg .dirty, .h3d-seg .dur, .h3d-seg .run { z-index: 5; }
/* ★ 第 39 轮：勾选框常驻在段块左下角（参考 ComfyUI_MiniMaxH3_Director 的
   canvas 自绘勾选框位置）—— 上一轮装进 .re-glass，必须 hover 段块才能看见/点，
   用户原话「同时勾选多个不同分镜缩略图」需要一眼就看见全部勾选框。
   改为：绝对定位左下角 4px（与 .h3d-seg 的 .dot 同侧但不重叠 —— .dot 在右下、
   .run 在左下，互不挤占）。
   集合语义、aria-checked / data-run="on" 触发绿底白勾与上轮一致。 */
.h3d-seg .run {
              position: absolute; left: 4px; bottom: 4px;
              /* ★ 第 43 轮：20px → 22px，与 .vact 同一尺寸档位（见 .vact 注释） */
              width: 22px; height: 22px; margin: 0; padding: 0;
              flex: none; cursor: pointer;
              border: 1px solid rgba(255,255,255,.55);
              border-radius: 3px;
              background: rgba(0,0,0,.55);
              color: #fff;
              font-size: 13px; font-weight: 700; line-height: 1;
              display: flex; align-items: center; justify-content: center;
              /* ★ 与 .vact 一样加一层轻玻璃底料：两个交互件在缩略图上
                 都该"浮"起来，而不是一个玻璃一个纯色。 */
              box-shadow: var(--h3d-rim-hi);
              transition: background .12s, border-color .12s, color .12s; }
.h3d-seg .run:hover { background: rgba(255,255,255,.18);
                border-color: rgba(255,255,255,.85); color: #fff; }
/* 勾选态：绿底白勾（data-run="on" 触发）—— 用户明确要求还原成这个可勾选的小框 */
.h3d-seg .run[data-run="on"] {
                background: #30d158; border-color: #30d158;
                color: #0d1a11; }
.h3d-seg .run[data-run="on"]::before { content: "✓"; font-weight: 700; }
.h3d-seg.is-run { box-shadow: inset 0 0 0 1px rgba(48,209,88,.5); }

/* 本段没有解析到提示词正文（数据缺口，不是显示故障）：红边提示，与
   .is-dirty（提示词已改待重渲）的琥珀色区分开。 */
.h3d-seg.is-noprompt { border-color: #7a3a3a; box-shadow: inset 0 0 0 1px rgba(160,60,60,.35); }

/* 借鉴融合：段块右键菜单 + 时间线键盘焦点（参考 AIMixer 的 contextmenu/keydown 交互）。
   菜单挂 body 下用 fixed 定位，避免被面板的 overflow / transform 裁掉。 */
/* 右键菜单：这是**悬浮功能层**，Liquid Glass 最正统的用武之地
   （Apple 自己的菜单就是玻璃）。用 strong 底色 —— 菜单里字多，要更实。 */
.h3d-ctx { position: fixed; z-index: 9999; min-width: 138px; padding: 5px;
           border-radius: var(--h3d-r-lg);
           background: rgba(28, 31, 38, .96);
           border: 1px solid rgba(255,255,255,.12);
           box-shadow: var(--h3d-rim-lg), 0 10px 30px rgba(0,0,0,.55);
           font-size: 11px;
           transform-origin: top left;
           animation: h3d-ctx-in .13s var(--h3d-ease); }
@keyframes h3d-ctx-in {
  from { opacity: 0; transform: scale(.96) translateY(-2px); }
  to   { opacity: 1; transform: scale(1) translateY(0); }
}
.h3d-ctx-item { padding: 6px 9px; border-radius: var(--h3d-r-xs); color: #e4e4ea;
                cursor: pointer; white-space: nowrap;
                transition: background var(--h3d-dur-fast), color var(--h3d-dur-fast); }
.h3d-ctx-item:hover { background: var(--h3d-press-bg-hi); color: var(--h3d-acc); }
.h3d-ctx-sep { height: 1px; margin: 4px 2px;
               background: linear-gradient(90deg, transparent,
                           rgba(255,255,255,.14) 18%,
                           rgba(255,255,255,.14) 82%, transparent); }
.h3d-segs { outline: none; }
.h3d-segs:focus-visible { outline: 1px solid #30d158; outline-offset: 2px; }

/* ========= 分镜时间线：可缩放 + 横向滚动 =========
 * 参考 ComfyUI-Video-Frame-Extractor 的 DAW 式交互：
 *   · 滚轮 = 以光标为中心缩放时间线
 *   · Shift + 滚轮（或带水平 delta 的滚轮）= 左右平移
 *   · 也提供拖拽平移与顶部缩放滑块，方便触屏/无滚轮场景。
 * 标尺、段块、轨道三线共用同一宽度，全部包在一个 overflow-x:auto 的
 * 轨道里，滚动天然同步，不需要 JS 逐帧同步 scrollLeft。 */
.h3d-timeline-wrap { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
/* 段数漂移横幅：磁盘段数 ≠ 当前分镜段数时常驻（状态栏提示会被覆盖，这里躲不掉） */
.h3d-driftbar { flex: none; padding: 3px 8px; border-radius: 4px;
                font-size: 10px; line-height: 1.5; color: #ffd27d;
                background: rgba(255, 178, 44, .10);
                border: 1px solid rgba(255, 178, 44, .38); }
.h3d-timeline-track {
  display: flex; flex-direction: column; gap: 3px;
  min-width: 0;
  overflow-x: auto; overflow-y: hidden;
  scrollbar-width: thin;
  scrollbar-color: rgba(255,255,255,.22) transparent;
  cursor: grab; }
.h3d-timeline-track.is-dragging { cursor: grabbing; }
.h3d-timeline-track::-webkit-scrollbar { height: 6px; }
.h3d-timeline-track::-webkit-scrollbar-track { background: transparent; }
.h3d-timeline-track::-webkit-scrollbar-thumb {
  background: rgba(255,255,255,.22); border-radius: 3px; }
/* 轨道内三行：标尺 / 段块 / 轨道 都按内容宽度撑开，禁止压缩 */
.h3d-timeline-track > .h3d-ruler,
.h3d-timeline-track > .h3d-segs,
.h3d-timeline-track > .h3d-rail {
  flex: none; min-width: 0; }
/* 段块：由 flex 均分改为固定基础宽度，配合 zoom 因子伸缩 */
.h3d-segs { display: flex; gap: 3px; min-width: 0; }
.h3d-seg { flex: 0 0 auto; min-width: 56px; height: 87px; }

/* 缩放控制条 */
.h3d-zoombar { display: flex; align-items: center; gap: 6px; flex: none; min-width: 0; }
.h3d-zoombar .h3d-btn { padding: 0 7px; }
.h3d-zoombar input[type="range"] {
  flex: 1 1 auto; min-width: 60px; height: 14px; margin: 0;
  accent-color: var(--h3d-acc);
  background: transparent; cursor: pointer; }
.h3d-zoombar .h3d-zoom-value {
  font-size: 10px; color: #9a9a9a; min-width: 38px;
  text-align: right; font-variant-numeric: tabular-nums; }

/* 提示词 <Picture N> / <Video K> / <Audio J> 胶囊（B1，只读，可点定位参考图） */
.h3d-tok { display: inline-flex; align-items: center; gap: 4px; height: 16px;
           padding: 0 5px 0 2px; border-radius: 3px; vertical-align: middle;
           background: #243024; border: 1px solid #2f6b45; color: #9fe8b8;
           font-size: 10px; white-space: nowrap; cursor: pointer; }
.h3d-tok img { width: 12px; height: 12px; border-radius: 2px; object-fit: cover; }
.h3d-tok.is-missing { background: #2a2222; border-color: #6b3a3a; color: #e8a0a0; }
.h3d-tok:hover { border-color: #30d158; color: #fff; }

/* @ 提及菜单（B2）：挂在 body 下、position: fixed，避免被面板 overflow 裁切。
   与 .h3d-ctx 同为悬浮功能层 → 同一套 Liquid Glass 材质（strong 变体）。 */
.h3d-mention { position: fixed; z-index: 9999; max-height: 224px; overflow-y: auto;
               background: rgba(28, 31, 38, .96);
               border: 1px solid rgba(255,255,255,.12);
               border-radius: var(--h3d-r-lg);
               box-shadow: var(--h3d-rim-lg), 0 10px 30px rgba(0,0,0,.55);
               padding: 5px; min-width: 184px;
               transform-origin: top left;
               animation: h3d-ctx-in .13s var(--h3d-ease); }
.h3d-mention-item { display: flex; align-items: center; gap: 7px; padding: 5px 7px;
                    border-radius: var(--h3d-r-xs); cursor: pointer;
                    font-size: 10.5px; color: #e2e2e2;
                    transition: background var(--h3d-dur-fast); }
.h3d-mention-item.is-cur { background: var(--h3d-press-bg-hi); }
.h3d-mention-item img { width: 18px; height: 18px; border-radius: 3px;
                        object-fit: cover; flex: none; }
.h3d-mention-item .nm { color: #7d7d7d; margin-left: auto; font-size: 9.5px;
                        overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
                        max-width: 96px; }
.h3d-mention-item.is-missing { color: #b98a8a; }
/* 菜单底部提示：还有 N 个槽位没接图（信息告知，不参与选择） */
.h3d-mention-empty { padding: 5px 7px; margin-top: 2px; font-size: 9.5px;
                     color: #8a8a8a; border-top: 1px solid #2e2e2e;
                     line-height: 1.35; cursor: default; }

/* 提示词胶囊预览条（B2）：把 prompt_lines 里写的 <Picture N> 渲染成胶囊，
 * 手打了不存在的槽位会显示成红框胶囊 + 一行警告。只在真的写了 token 时出现。 */
.h3d-tokview { display: none; flex-wrap: wrap; align-items: center; gap: 4px;
               margin-top: 4px; padding: 4px 6px; border-radius: 5px;
               background: #141519; border: 1px solid #26282e;
               max-height: 92px; overflow-y: auto; }
.h3d-tokview.is-on { display: flex; }
.h3d-tokwarn { width: 100%; font-size: 9.5px; color: #e8a0a0; line-height: 1.4; }
.h3d-tokok { width: 100%; font-size: 9.5px; color: #6f7f74; line-height: 1.4; }
/* 参考图卡片被胶囊/提及点中时的高亮闪一下 */
.h3d-ref.is-flash { border-color: #30d158 !important;
                    box-shadow: 0 0 0 2px rgba(48,209,88,.5); transition: none; }

/* hover 视频预览。★ 必须用 position: fixed —— 面板长在节点内部，从 DOM
 * widget 容器到画布层普遍带 overflow 裁剪，absolute 浮层会被切掉一半。
 * 坐标在 mouseenter 里按段块的实际屏幕位置算（见 render()）。 */
/* 段块 hover 弹出的视频预览：又一个悬浮功能层 → Liquid Glass strong。
   ★ 但 video 本体是内容，不进玻璃层 —— 玻璃只做"相框"。 */
.h3d-pop { position: fixed; z-index: 99999; display: none;
           transform: translate(-50%, -100%);
           background: rgba(24, 27, 34, .97);
           border: 1px solid rgba(255,255,255,.13);
           border-radius: var(--h3d-r-lg); padding: 4px;
           box-shadow: var(--h3d-rim-lg), 0 14px 36px rgba(0,0,0,.68);
           pointer-events: none;
           animation: h3d-ctx-in .13s var(--h3d-ease); }
.h3d-pop.is-on { display: block; }
.h3d-pop video { display: block; width: 340px; max-height: 220px;
                 border-radius: var(--h3d-r-sm); background: #000; }
.h3d-pop .meta { font-size: 10px; color: #cfcfcf; text-align: center;
                 padding: 4px 4px 2px; line-height: 1.35; }
.h3d-pop .meta .tip { display: block; color: #7d7d7d; font-size: 9px; }

/* ── 时间标尺（A2 → 第 40 轮重写 → 第 41 轮统一到 Apple Liquid Glass）────
   ★ 第 40 轮为什么重写：上一版把 0…总时长的所有刻度**绝对定位**成一整行 <i>，
     而 .h3d-ruler 当时**连一条 CSS 都没有**（没有 position:relative /
     height / overflow），N 个 "0s 2s 4s 6s…" 全部叠在同一处 —— 用户看到
     的就是那一串"乱码"。刻度本身没错，是容器把字压到了一起。
   ★ 第 40 轮的新结构：标尺与 .h3d-segs **同构**（同样的 display:flex /
     gap:3px / 每格同样的 flexGrow = 该段真实时长），所以每一格压在它对应的
     分镜缩略图正上方；刻度用**百分比**画在格子内部，段数再多也不互相压字。
   ★ 第 41 轮两处调整（用户要求）：
     1) **取消格子里的段号** —— 段块左上角 .no 已经有段号，标尺上再来一份是
        重复信息，还白占一整行高度。段号取消后，"对应缩略图"这条仍然成立：
        靠**段分界竖线**对齐，分界线正对着缩略图之间那 3px 的缝。
     2) **标尺本体做成与 .h3d-ref 同款的玻璃条** —— 同圆角（--h3d-r-md）、
        同描边（1px #2e2e2e）、同 specular rim（::after + --h3d-rim），
        材质照抄 .h3d-glass 工具类的三条令牌（blur + brightness + saturate）。
        改令牌即全站生效，不在这里写死 rgba。 */
.h3d-ruler { position: relative; display: flex; gap: 3px;
             flex: none; height: 22px; margin: 0 0 3px; min-width: 0;
             border-radius: var(--h3d-r-md);
             overflow: hidden;
             /* 玻璃材质 = 与 .h3d-glass 工具类同一套令牌 */
             background: var(--md-surface-container-high);
             border: 1px solid var(--md-outline-variant); }
/* specular rim：与 .h3d-ref::after 同款手法 —— 用 inset box-shadow 而不是
   border，才能只画在内侧、且不被上面的 overflow:hidden 影响。
   上边亮、下边暗 = 光从上方来 = 玻璃的"厚度感"。
   z-index 3：压在所有刻度之上（刻度是 1/2 层），但不吃指针事件。
   ★ 那条 1px 描边也画在这里，**不能**写成 .h3d-ruler 的 border：border 会把
     格子整体右推 1px，而 .h3d-segs 没有 border —— 实测标尺每一格都比它下方
     的缩略图偏右 1px，段分界竖线于是压不到缩略图之间那条缝上。inset shadow
     不占布局，两行才逐像素同列。 */
.h3d-ruler::after { content: ""; position: absolute; inset: 0; z-index: 3;
                    border-radius: inherit; pointer-events: none;
                    box-shadow: inset 0 0 0 1px #2e2e2e, var(--h3d-rim); }
.h3d-rul-cell { position: relative; flex: 0 0 auto; min-width: 0; height: 100%; }
/* 该段真实时长（new+handoff）：格子右上角，与段块右下 .dur 的"新增秒数"互补。
   段号取消后顶部那条让它独占，只在格子够宽时出现 */
.h3d-rul-len { position: absolute; right: 3px; top: 1px;
               height: 9px; line-height: 9px;
               font-size: 8px; color: rgba(255,255,255,.36);
               text-shadow: var(--h3d-txt-shadow);
               font-variant-numeric: tabular-nums; }
/* 段分界：格子左边界一根竖线，**不带数字** —— 段界是 11.0 / 23.6 / 36.2s
   这类小数，写出来会紧贴 10s / 20s 变成新的乱码。
   它唯一的任务就是"对齐下面的缩略图分界"，所以比主刻度更亮一档。 */
.h3d-rul-t0 { position: absolute; left: 0; bottom: 3px; width: 0; height: 9px;
              border-left: 1px solid rgba(255,255,255,.34); }
/* 整数秒主刻度（带数字）：间隔由 rulerStep() 保证 ≥46px，永不互相压字 */
.h3d-rul-maj { position: absolute; bottom: 3px; width: 0; height: 9px;
               border-left: 1px solid rgba(255,255,255,.24); }
.h3d-rul-maj > span { position: absolute; left: 3px; top: -1px;
                      font-size: 8.5px; line-height: 10px; color: #b9b9b9;
                      text-shadow: var(--h3d-txt-shadow);
                      white-space: nowrap; font-variant-numeric: tabular-nums; }
/* 格内细刻度：只画小竖线不写字，不参与标签排布，所以再密也不会变乱码 */
.h3d-rul-min { position: absolute; bottom: 3px; width: 0; height: 4px;
               border-left: 1px solid rgba(255,255,255,.13); }
/* 收尾：最右端的终点线 + 总时长（各段真实时长之和）。
   ★ height:100% 不能省 —— 它是 0 宽的 flex item，不撑高的话里面的
     bottom:3px 会相对一个 0 高的盒子算，数字会飘到条子外面去。 */
.h3d-rul-end { position: relative; flex: 0 0 auto; width: 0; min-width: 0;
               height: 100%; }
.h3d-rul-end > i { position: absolute; right: 0; bottom: 3px; width: 0; height: 9px;
                   border-right: 1px solid rgba(255,255,255,.34); }
.h3d-rul-end > span { position: absolute; right: 3px; bottom: 3px;
                      font-size: 8.5px; line-height: 10px; color: #b9b9b9;
                      text-shadow: var(--h3d-txt-shadow);
                      white-space: nowrap; font-variant-numeric: tabular-nums;
                      z-index: 5; }
/* 格子窄到放不下字（段数很多时）：只留刻度线，数字全隐 */
.h3d-rul-cell.is-tiny .h3d-rul-len,
.h3d-rul-cell.is-tiny .h3d-rul-maj > span { display: none; }
/* ── 动态游标（2026-10-14，用户报「标尺没有动态跟随分镜」）──────────────
   一根跟随渲染进度的时间游标：与轨道小马同源同一个 _x（rail-line 全局 px，
   三线 cell 边界逐像素一致），小马跑到哪儿它就在标尺同一位置画一根线，并
   读出当前累计秒数。渲染中它实时跟当前段走；空闲时停在小马所在的「已渲
   前沿」，同样对得起"标尺=时间轴语义"。z-index 压在段分界线(2)与玻璃 rim
   (3)之上，不吃指针事件。 */
.h3d-rul-cursor { position: absolute; top: 0; bottom: 0; width: 0;
                  border-left: 2px solid var(--h3d-acc);
                  z-index: 4; pointer-events: none; }
.h3d-rul-cursor > span { position: absolute; left: 4px; top: 1px;
                         font-size: 9px; line-height: 10px;
                         color: var(--h3d-acc); font-weight: 600;
                         font-variant-numeric: tabular-nums;
                         text-shadow: 0 1px 2px rgba(0, 0, 0, .65);
                         white-space: nowrap; }

/* 轨道：小马脚下这条线 —— 两层叠在一起：
 *   .base = 暗虚线（未渲染），.fill = 实线（已跑到），宽和亮度由 JS 按进度给。
 *   小马跑到哪儿，.fill 就长到哪儿：由虚到实、由暗到亮。
 *
 * ★ 第 43 轮试过给轨道加"卡片化"外观（圆角 + 1px 描边 + specular rim + 底色），
 *   用户两轮反馈后**全部撤掉**：
 *     1. 不要 background（轨道不是卡片，铺实心底会盖住面板层次）
 *     2. 不要 border / 圆角 / rim（"小马没用边框，只有脚下的线"）
 *   结论：轨道就是**一条线**，不是容器。视觉重量全部交给那条
 *   由虚到实、由暗到亮的进度线本身，别再往上堆框。
 *   这里保留这段记录，免得以后又想给它加框。 */
.h3d-rail { position: relative; height: 38px; margin-top: 1px;
            overflow: visible; display: flex; align-items: flex-end; }
.h3d-rail-line { position: relative; flex: none;
                 display: flex; height: 1px; margin-bottom: 5px; }
.h3d-rail-seg { position: relative; flex: 0 0 auto; min-width: 4px; height: 1px; }
.h3d-rail-seg > .base { position: absolute; inset: 0;
  background: repeating-linear-gradient(90deg,
    #3a3a3a 0 4px, transparent 4px 7px); }
.h3d-rail-seg > .fill { position: absolute; left: 0; top: 0; height: 1px;
  width: 0; background: #30d158; box-shadow: none;
  transition: width .08s linear, background .08s linear; }

/* 蹄印：奔马每跑一段落一只，落下后自己淡出，不堆积 */
.h3d-hoofs { position: absolute; inset: 0; pointer-events: none; }
.h3d-hoof { position: absolute; display: block; width: 4px; height: 5px;
            border-radius: 52% 52% 42% 42% / 64% 64% 36% 36%;
            background: #8aa63f; opacity: 0;
            animation: h3d-hoof-fade 2.4s ease-out forwards; }
.h3d-hoof::after { content: ""; position: absolute; left: 50%; top: 14%;
                   width: 1px; height: 68%; margin-left: -.5px;
                   background: rgba(0,0,0,.5); }
@keyframes h3d-hoof-fade {
  0%   { opacity: 0;   transform: scale(.5); }
  14%  { opacity: .85; transform: scale(1); }
  100% { opacity: 0;   transform: scale(1.04); }
}

/* 小马：32px，单向向前跑（不回头）。SVG 原图马头朝左，翻过来朝右。
 * bottom 是 11px（不是 7px）：viewBox 换成 94 160 834 704 之后，剪影底边
 * 正好落在 viewBox 底边上（马蹄最低点 y=864），马脚贴住 div 底；要维持
 * 原来「马蹄距轨道线约 10.75px」的位置，bottom 就得跟着抬 3.75px。 */
.h3d-pony { position: absolute; bottom: 11px; left: 0;
            width: 32px; height: 27px; will-change: left; }
.h3d-pony svg { width: 100%; height: 100%; display: block;
                transform: scaleX(-1); }

/* 状态行 —— 整体去掉「黑底硬块」，改成跟其他控件同语言的 pill：
 *   - 默认：透明底 + 1px 灰描边 + 左侧 3px 灰 accent
 *   - 渲染中：accent 变绿且呼吸，边框深绿，文字浅绿
 *   - 完成：accent 实绿，边框深绿，文字柔和绿
 *   - 错误：accent 红，边框深红，文字浅红
 * 内容按 " · " 拆成 caption / shot_id 徽标 / task 绿色徽标三档。 */
.h3d-status { font-size: 10.5px; color: #9a9a9a; line-height: 1.45;
              padding: 5px 9px 5px 11px; background: transparent;
              border: 1px solid #2a2a2a; border-radius: 4px; min-height: 24px;
              display: flex; align-items: center; gap: 7px; flex-wrap: wrap;
              font-variant-numeric: tabular-nums; min-width: 0;
              overflow-wrap: anywhere; word-break: break-word; }
.h3d-status::before { content: ""; flex: none; width: 3px; height: 14px;
                      border-radius: 2px; background: #3a3a3a;
                      transition: background .15s, box-shadow .15s; }
.h3d-status .h3d-c   { color: #9a9a9a; }
.h3d-status .h3d-ix   { color: #dcdcdc; font-weight: 600;
                        padding: 1px 6px; border-radius: 3px;
                        background: #242424; border: 1px solid #343434;
                        font-size: 10px; letter-spacing: .02em; }
.h3d-status .h3d-pill { color: #30d158; font-weight: 600;
                        padding: 1px 6px; border-radius: 3px;
                        background: #1d3a26; border: 1px solid #2c4a38;
                        font-size: 10px; letter-spacing: .02em; }

.h3d-status.is-rendering { color: #c8ffd6; border-color: #2c4a38; }
.h3d-status.is-rendering::before { background: #30d158;
                                   animation: h3d-pulse 1.6s ease-in-out infinite; }
.h3d-status.is-rendering .h3d-c   { color: #c8ffd6; }

.h3d-status.is-done { color: #9ed7b5; border-color: #2c4a38; }
.h3d-status.is-done::before { background: #30d158; }
.h3d-status.is-done .h3d-c   { color: #9ed7b5; }

.h3d-status.is-error { color: #ffb8b8; border-color: #4a2c2c; }
.h3d-status.is-error::before { background: #ff8080; }
.h3d-status.is-error .h3d-c   { color: #ffb8b8; }

@keyframes h3d-pulse {
  0%, 100% { opacity: 1;    box-shadow: 0 0 0   #30d15800; }
  50%      { opacity: .4;   box-shadow: 0 0 6px #30d15888; }
}
.h3d-empty { font-size: 10.5px; color: #6f6f6f; padding: 4px 0; }

/* ========= 功能规划：左栏提示词 + 右栏分镜预览 =========
 * ★ 不是独立版块：整块挂在「8 分镜时间线」的 .h3d-bd 里，跟着时间线一起
 *   折叠/展开，所以没有 .h3d-sec、没有序号徽标、没有「功能规划」标题。
 *   只用一条虚线 + 一行小标题跟上面的时间线轨道分开，视觉上属于它的下一层。
 * 两栏等宽 flex，gap 9px（跟面板其它处一致）。每栏都是带卡片头的容器：
 *   - 头：shot_id 中性徽标 + caption + 右侧小状态字
 *   - 体：左=滚动文本 / 右=video 元素或首帧 placeholder
 *
 * ---- 第 18 轮：Liquid Glass ----
 * ★ 关键判断：**两栏一视同仁会出事**。
 *   左栏内容区是可编辑 textarea、右栏是 video 控件 —— 都有原生交互。
 *   整卡铺遮罩会挡住点击/输入/拖选择，那就不是美化是破坏。
 *   所以按 Apple "玻璃是功能层"的原则分开处理：
 *     · 左栏（提示词）→ 玻璃**只做外框**：圆角 + 边缘高光 + focus 时点亮
 *       边框。不加遮罩（会挡输入）。
 *     · 右栏（视频/首帧预览）→ 这是**只读媒体**，可以整卡遮罩：
 *       hover 时浮起一层 Liquid Glass，居中显示本段信息（与参考图卡片同语言）。
 *   左栏 textarea / 右栏 video 的交互区一律不吃 pointer-events。 */
.h3d-plan-inline { margin-top: 9px; padding-top: 8px;
                   border-top: 1px dashed #2e2e2e; min-width: 0; }
.h3d-plan-inline.is-standalone { margin-top: 0; padding-top: 0; border-top: 0; }
/* ★ 2026-09-19：标题、语言/写回工具栏、重选（或 parser 段按钮）**同处一行**。
   此前工具栏（.h3d-plan-tools）自己占第二行，导致「重选」孤挂在标题行右端、
   与下方 4 个胶囊错开一行，视觉上不成组（用户截图反馈「按钮没水平对齐」）。
   现在合并成一条水平线；flex-wrap 兜底：节点拖窄时按行折行，仍是左对齐。
   gap 用「行 6px / 列 8px」两值写法，折行后行距不会撑成 8px。 */
.h3d-plan-bar { display: flex; align-items: center; gap: 6px 8px;
                flex-wrap: wrap; margin-bottom: 8px; min-width: 0; }
.h3d-plan-bar-lb { font-size: 10px; color: #7d7d7d; letter-spacing: .02em;
                   margin-right: 2px; }
.h3d-plan-bar .h3d-btn { margin-left: auto; }
.h3d-seg-btns { max-width: 100%; max-height: 76px; overflow-y: auto;
                padding: 2px; scrollbar-width: thin;
                scrollbar-color: #343434 transparent; }
.h3d-plan-grid { display: flex; gap: 9px; min-width: 0; }
.h3d-plan-card { flex: 1 1 0; min-width: 0; display: flex; flex-direction: column;
                 border: 1px solid rgba(255,255,255,.10);
                 border-radius: var(--h3d-r-lg); background: rgba(255,255,255,.03);
                 overflow: hidden;
                 box-shadow: var(--h3d-rim);
                 transition: border-color var(--h3d-dur-fast),
                             box-shadow var(--h3d-dur); }
/* 选中态：accent 绿描边 + 外发光。第 18 轮从 4px 圆角升到 12px，
 * 圆角变大后描边也要跟着柔化，硬描边在大圆角上会显脏。 */
.h3d-plan-card.is-selected { border-color: rgba(48,209,88,.45);
                             box-shadow: var(--h3d-rim),
                                         0 0 0 1px rgba(48,209,88,.22) inset,
                                         0 0 10px rgba(48,209,88,.12); }
.h3d-plan-card .h3d-plan-hd { display: flex; align-items: center; gap: 7px;
                              padding: 5px 9px;
                              background: rgba(255,255,255,.03);
                              border-bottom: 1px solid rgba(255,255,255,.07);
                              font-size: 10.5px; color: #9a9a9a; }
.h3d-plan-card .h3d-plan-hd .lb { font-size: 10px; color: #7d7d7d; }
.h3d-plan-card .h3d-plan-hd .who { color: #dcdcdc; font-weight: 600;
                                   font-variant-numeric: tabular-nums; }
/* 段号徽标：玻璃压印胶囊（第 18 轮从 3px 方块改成胶囊） */
.h3d-plan-card .h3d-plan-hd .who .h3d-ix { color: #e8e8e8; font-weight: 600;
                                            padding: 1px 7px;
                                            border-radius: var(--h3d-r-pill);
                                            background: var(--h3d-press-bg);
                                            border: 1px solid var(--h3d-press-bd);
                                            box-shadow: var(--h3d-rim-hi);
                                            font-size: 10px; letter-spacing: .02em; }
/* 分镜时间统计（取自 PACK 段头，如 11s / 11s+1.6=12.6），段号徽标右侧 */
.h3d-plan-card .h3d-plan-hd .who .h3d-time { color: #8fe0b0; font-weight: 600;
                                             font-size: 10px;
                                             font-variant-numeric: tabular-nums; }
.h3d-plan-card .h3d-plan-hd .stat { margin-left: auto; font-size: 9.5px;
                                     color: #6f6f6f; letter-spacing: .02em; }
.h3d-plan-card .h3d-plan-hd .stat.is-ok  { color: #30d158; }
.h3d-plan-card .h3d-plan-hd .stat.is-bad { color: #ff8080; }
.h3d-plan-card .h3d-plan-bd { padding: 8px 10px 9px; flex: 1 1 auto;
                              min-height: 0; min-width: 0; }
.h3d-plan-card .h3d-plan-bd.is-prompt {
  font-size: 10.5px; line-height: 1.6; color: #c8c8c8;
  max-height: 230px; overflow-y: auto; white-space: pre-wrap;
  word-wrap: break-word; font-variant-numeric: tabular-nums;
  scrollbar-width: thin; scrollbar-color: #343434 transparent;
}
.h3d-plan-card .h3d-plan-bd.is-prompt::-webkit-scrollbar { width: 6px; }
.h3d-plan-card .h3d-plan-bd.is-prompt::-webkit-scrollbar-thumb {
  background: #343434; border-radius: 3px; }
.h3d-plan-card .h3d-plan-bd.is-empty {
  display: flex; align-items: center; justify-content: center;
  min-height: 96px; color: #6f6f6f; font-size: 10.5px; text-align: center;
}
/* 预览区：内容（video / 首帧图 / 占位）**撑满整块**，与左栏提示词框等高。
   左栏 textarea 撑多高，右栏卡片就被 flex 拉到同高；预览区用 flex:1 吃掉卡片
   除标题外的全部高度，video/img 用 width/height:100% + object-fit:contain
   保持比例铺满（★ max-height:100% 在 flex item 上不可靠，实测视频会卡在旧高度）。 */
.h3d-plan-card .h3d-plan-bd.is-preview { padding: 0; position: relative;
                                          background: #0c0c0c;
                                          min-height: 158px;
                                          flex: 1 1 auto;
                                          overflow: hidden; }
.h3d-plan-card .h3d-plan-bd.is-preview video,
.h3d-plan-card .h3d-plan-bd.is-preview img {
  display: block; width: 100%; height: 100%;
  object-fit: contain; background: #000;
}

/* ---- ★ 预览卡片的整卡遮罩（第 18 轮：与参考图卡片同一套交互语言）----
 * 这是只读媒体，可以放心铺遮罩。结构和 .h3d-ref .veil 完全同构：
 *   .pveil 整卡玻璃浮层 → .ptop 顶部细行 / .pkind 中间大字 / .pacts 底部操作
 * 复用同一组设计令牌，所以两处玻璃**永远一致**（改令牌即同时生效）。
 * ★ 用"卡片的 :hover"驱动 .pveil 的透明度，而不是给 video 套 hover，
 *   因为遮罩和 video 是同一个 .is-preview 里的兄弟/父子，hover 卡片更稳。 */
.h3d-plan-card .h3d-plan-bd.is-preview .pveil {
  position: absolute; inset: 0; z-index: 3;
  display: flex; flex-direction: column;
  padding: 9px 11px;
  /* ★ 第 42 轮（2026-09-17）：这层铺在首帧参考图 / 视频画面上，原来的模糊
     滤镜会把画面糊掉（第 23 轮只处理了「已渲染」分支，未渲染分支漏了）。
     同样改成只压暗、不模糊 —— 文字/按钮靠 text-shadow + 白描边保持可读。
     ★ 本块内不得再出现任何模糊滤镜 —— 见回归断言。 */
  background: rgba(0, 0, 0, .26);
  box-shadow: var(--h3d-rim-lg);
  opacity: 0; pointer-events: none;
  transition: opacity var(--h3d-dur) var(--h3d-ease); }
.h3d-plan-card .h3d-plan-bd.is-preview:hover .pveil { opacity: 1; }
/* ★ 只有按钮复活 pointer-events —— 遮罩本体放行，video 的原生 controls
   （播放/进度条/音量）在 hover 时仍可点。这条不加，遮罩一浮上来就成"死玻璃"。 */
.h3d-plan-card .pveil .pact { pointer-events: auto; }
/* 顶部细行：左=渲染状态，右=段号 */
.h3d-plan-card .pveil .ptop { display: flex; align-items: center;
                              justify-content: space-between;
                              font-size: 10px; line-height: 1.5;
                              color: rgba(255,255,255,.62);
                              font-variant-numeric: tabular-nums;
                              text-shadow: var(--h3d-txt-shadow); }
.h3d-plan-card .pveil .ptop .pst { color: rgba(255,255,255,.92); font-weight: 600; }
.h3d-plan-card .pveil .ptop .pst.is-ok  { color: var(--h3d-acc); }
.h3d-plan-card .pveil .ptop .pst.is-bad { color: var(--h3d-bad); }
.h3d-plan-card .pveil .ptop .psid { color: rgba(255,255,255,.5); }
/* 中间大字：本段操作提示（主信息，最大最亮） */
.h3d-plan-card .pveil .pkind { flex: 1 1 auto;
                               display: flex; flex-direction: column;
                               align-items: center; justify-content: center;
                               gap: 4px;
                               font-size: 13px; font-weight: 700; line-height: 1.3;
                               color: #fff; text-align: center;
                               letter-spacing: .3px;
                               text-shadow: 0 1px 2px rgba(0,0,0,.55),
                                            0 0 8px rgba(0,0,0,.35); }
.h3d-plan-card .pveil .pkind .sub { font-size: 10px; font-weight: 400;
                                    color: rgba(255,255,255,.6);
                                    letter-spacing: 0;
                                    text-shadow: var(--h3d-txt-shadow); }
/* 底部操作：与参考图卡片同款的"压印"圆钮 */
.h3d-plan-card .pveil .pacts { flex: none;
                               display: flex; align-items: center;
                               justify-content: center; gap: 8px; }
.h3d-plan-card .pveil .pact { min-width: 30px; height: 24px; padding: 0 10px;
                              border-radius: var(--h3d-r-pill);
                              cursor: pointer; flex: none;
                              display: flex; align-items: center;
                              justify-content: center; gap: 4px;
                              background: var(--h3d-press-bg);
                              border: 1px solid var(--h3d-press-bd);
                              box-shadow: var(--h3d-rim-hi);
                              color: #fff; font-size: 10.5px; line-height: 1;
                              text-shadow: var(--h3d-txt-shadow);
                              transition: background var(--h3d-dur-fast),
                                          border-color var(--h3d-dur-fast),
                                          box-shadow var(--h3d-dur-fast),
                                          transform .1s; }
.h3d-plan-card .pveil .pact:hover { background: var(--h3d-press-bg-hi);
                                    border-color: var(--h3d-press-bd-hi);
                                    box-shadow: inset 0 1px 0 rgba(255,255,255,.45),
                                                var(--h3d-lift-sm);
                                    transform: translateY(-1px); }
.h3d-plan-card .pveil .pact:active { transform: translateY(0) scale(.95);
                                     box-shadow: inset 0 1px 2px rgba(0,0,0,.3); }
.h3d-plan-card .pveil .pact.is-play:hover { background: rgba(47,158,68,.72);
                                            border-color: rgba(106,255,160,.8); }
.h3d-plan-card .h3d-plan-bd.is-preview .ph {
  position: absolute; inset: 0;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  gap: 6px; color: #6f6f6f; font-size: 10px;
}
.h3d-plan-card .h3d-plan-bd.is-preview .ph .lb { color: #9a9a9a; font-size: 10.5px; }
.h3d-plan-card .h3d-plan-bd.is-preview .ph img {
  max-height: 55%; max-width: 88%; opacity: .55; object-fit: contain;
  border-radius: 3px; border: 1px solid #2a2a2a;
}
.h3d-plan-card .h3d-plan-bd.is-preview .ph .ic {
  width: 28px; height: 28px; opacity: .35;
}
.h3d-plan-card .h3d-plan-bd.is-preview .ph-row {
  display: flex; align-items: center; gap: 6px;
}

/* 工具栏组（语言 EN/ZH + 写回模式）：**内联**在标题行里，不再自占一行。
   仍是「语言组 ↔ 模式组」14px 的分组间距，只是整组跟着标题走。
   注意别放回左栏卡片内 —— 那样左栏内容区会被推低、右栏视频却紧贴标题。 */
.h3d-plan-tools { display: inline-flex; align-items: center; gap: 14px;
                  flex-wrap: wrap; min-width: 0; }
.h3d-lang-tabs { display: flex; gap: 4px; }
/* 语言标签：与 .h3d-btn 同族的"压印"控件 —— 半透明白填充 + 顶部亮线，
   不各带 backdrop-filter（Apple：不要 glass-on-glass 嵌套）。
   选中态用 accent 绿描边点亮，与参考图卡片的 is-cycle 同一语言。 */
.h3d-lang-tab { flex: 0 0 auto; font: 10px/1 system-ui, sans-serif;
  /* ★ 2026-09-19：与 .h3d-btn 统一 24px 高度 —— 二者现在同排，一高一矮会明显错位。
     原先靠 padding:4px 10px 撑出约 20px，比 .h3d-btn 矮 4px。改用固定高 +
     inline-flex 居中，文字基线不再受 padding 与字体行高互相牵扯。
     左右内边距保持 10px（比 .h3d-btn 的 9px 略宽，胶囊形按钮留白更舒服）。 */
  display: inline-flex; align-items: center; justify-content: center;
  height: 24px; padding: 0 10px;
  color: rgba(255,255,255,.62);
  background: var(--h3d-press-bg);
  border: 1px solid var(--h3d-press-bd);
  border-radius: var(--h3d-r-pill);
  cursor: pointer; letter-spacing: .02em;
  box-shadow: var(--h3d-rim-hi);
  transition: background var(--h3d-dur-fast), border-color var(--h3d-dur-fast),
              color var(--h3d-dur-fast), transform .1s; }
.h3d-lang-tab:hover { color: #fff; background: var(--h3d-press-bg-hi);
                      border-color: var(--h3d-press-bd-hi);
                      transform: translateY(-1px); }
.h3d-lang-tab:active { transform: translateY(0) scale(.95); }
.h3d-lang-tab.is-active { color: #dfffee; background: rgba(47,158,68,.42);
  border-color: rgba(106,255,160,.62);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.28), 0 0 10px rgba(48,209,88,.22); }
/* 左栏内容区 padding 归零：textarea 铺满内容区，边界与右栏视频一致（齐平）。
   textarea 自己的 padding 7px 9px 保证文字不贴边，视觉上不受影响。
   ★ flex column + textarea flex:1 —— 让 textarea **填满**整个内容区：
     内容区（.h3d-plan-bd）在卡片里是 flex:1 1 auto，会被卡片（进而被右栏
     等高逻辑）拉高；textarea 若只是普通 block + min-height:260，就停在
     260~380px，卡片底部剩下一截**没有内容却仍带节点紫底**的空白 —— 用户
     报的「外下边框没跟随文本框」就是这个。填满后 textarea 下边框 = 内容区
     下边框 = 卡片下边框，紫底紧贴文本框，中间不再空一截。 */
.h3d-plan-card .h3d-plan-bd.h3d-ed { padding: 0;
  display: flex; flex-direction: column;
  scrollbar-width: thin; scrollbar-color: #343434 transparent; }
.h3d-plan-card .h3d-plan-bd.h3d-ed::-webkit-scrollbar { width: 6px; }
.h3d-plan-card .h3d-plan-bd.h3d-ed::-webkit-scrollbar-thumb { background: #343434;
  border-radius: 3px; }
/* 整段六段式提示词：一个 textarea 装全文，可纵向拉伸。
   ★ flex:1 1 auto（承接上面 .h3d-ed 的 flex column）—— 高度跟着内容区走，
     而不是钉在自己的 min-height 上。max-height 一并去掉：留着它会在内容区
     更高时把 textarea 卡在 460px，下方又空出一截（同一个病）。 */
.h3d-block-ta { display: block; width: 100%; box-sizing: border-box;
  flex: 1 1 auto; resize: vertical; min-height: 260px;
  background: #151515; color: #cfcfcf;
  border: 1px solid #2e2e2e; border-radius: 3px; padding: 7px 9px;
  font: 11px/1.6 "SF Mono", "Cascadia Code", Consolas, monospace;
  white-space: pre-wrap; word-wrap: break-word; outline: none;
  scrollbar-width: thin; scrollbar-color: #343434 transparent; }
.h3d-block-ta::-webkit-scrollbar { width: 7px; }
.h3d-block-ta::-webkit-scrollbar-thumb { background: #343434; border-radius: 3px; }
.h3d-block-ta:focus { border-color: #3a5a44; background: #181818; }
.h3d-block-ta.is-zh { color: #cdbfae; }

/* 分镜时间线缩略图被选中态：边框 + 内阴影 + 微小放大 */
.h3d-seg.is-plan-selected {
  outline: 1px solid #30d158;
  outline-offset: -1px;
  box-shadow: 0 0 0 1px #2c4a3888 inset, 0 0 8px #30d15833;
}

/* ========= 版块头：序号徽标 + 标题（顺序即操作顺序）=========
 * 第 18 轮：序号徽标也是"控件"（可点击折叠），换成玻璃压印材质。
 * 15px 的小方块用 6px 圆角（--h3d-r-xs）—— 圆角再大在这么小的尺寸上
 * 会显得像药丸，反而失去"方块数字"的辨识度。 */
.h3d-hd .h3d-ix { flex: none; width: 15px; height: 15px; border-radius: var(--h3d-r-xs);
                  background: var(--h3d-press-bg); border: 1px solid var(--h3d-press-bd);
                  color: #a5a5a5; font-size: 9.5px; font-weight: 700;
                  line-height: 13px; text-align: center; cursor: pointer;
                  user-select: none;
                  box-shadow: var(--h3d-rim-hi);
                  transition: background var(--h3d-dur-fast), color var(--h3d-dur-fast),
                              border-color var(--h3d-dur-fast), transform .1s; }
.h3d-hd .h3d-ix:hover { background: rgba(47,158,68,.82); border-color: var(--h3d-acc);
                        color: #fff; transform: translateY(-1px); }
.h3d-hd .h3d-ix:active { transform: translateY(0) scale(.94); }

/* ========= 4) 输出规格：一行一设置，标签 / 控件 / 结果（同样不套卡片） ========= */
.h3d-fields { display: flex; flex-direction: column; gap: 6px;
              padding: 1px 0 2px; background: transparent;
              border: 0; border-radius: 0; min-width: 0; }
.h3d-field { display: flex; align-items: center; gap: 7px; min-width: 0;
             flex-wrap: wrap; }
.h3d-field > .lb { flex: none; width: 52px; font-size: 10px; color: #7d7d7d; }
.h3d-field .unit { font-size: 10px; color: #6f6f6f; white-space: nowrap; }
/* v19：网格吸附提示（→ N 帧）。footnote 级、弱化，hover 有 title 全文 ——
   它是"数据的注释"不是控件，绝不能抢输入框的注意力。 */
.h3d-gridhint { font-size: var(--h3d-fs-foot); color: #6f6f6f;
               white-space: nowrap; font-variant-numeric: tabular-nums;
               cursor: help; }
.h3d-field .arrow { font-size: 11px; color: #4a4a4a; padding: 0 1px; }
/* 多行字段：标签在上、控件占满整行（textarea 塞进 52px 标签右边太窄） */
.h3d-field.is-block { flex-direction: column; align-items: stretch; gap: 3px; }
.h3d-field.is-block > .lb { width: auto; }
/* 输入框：玻璃语言里的"内凹"面 —— 与按钮的"压印外凸"互补。
   inset 阴影代替实心 border，聚焦时 accent 绿描边 + 外发光点亮
   （与卡片 is-selected / 标签 is-active 同一套 emphasis 语言）。 */
.h3d-in { height: 22px; padding: 0 7px; font-size: 10.5px; color: #eaeaea;
          background: rgba(0,0,0,.32);
          border: 1px solid rgba(255,255,255,.10);
          border-radius: var(--h3d-r-xs);
          outline: none; font-family: inherit;
          font-variant-numeric: tabular-nums;
          box-shadow: inset 0 1px 2px rgba(0,0,0,.42);
          transition: border-color var(--h3d-dur-fast),
                      box-shadow var(--h3d-dur-fast),
                      background var(--h3d-dur-fast); }
.h3d-in:hover { border-color: rgba(255,255,255,.20); }
.h3d-in:focus { background: rgba(0,0,0,.46);
                border-color: rgba(48,209,88,.66);
                box-shadow: inset 0 1px 2px rgba(0,0,0,.42),
                            0 0 0 2px rgba(48,209,88,.16); }
.h3d-in:disabled { opacity: .4; cursor: default; }
.h3d-in.is-num { width: 60px; text-align: right; }
select.h3d-in.is-sel { width: 150px; cursor: pointer; }
/* 多行文本 / 勾选：和单行控件共用同一套视觉，避免节点上"两种风格" */
textarea.h3d-in { height: auto; min-height: 42px; padding: 4px 7px;
                  resize: vertical; line-height: 1.45; width: 100%;
                  font-family: inherit; }
.h3d-chk { display: inline-flex; align-items: center; gap: 6px; cursor: pointer;
           font-size: 10.5px; color: #c8c8c8; user-select: none; }
.h3d-chk input { width: 13px; height: 13px; margin: 0; cursor: pointer;
                 accent-color: #2f9e44; }
.h3d-chk:hover { color: #eee; }
.h3d-out { font-size: 11.5px; font-weight: 600; color: #30d158;
           font-variant-numeric: tabular-nums; letter-spacing: .01em; }
.h3d-out.is-mute { color: #5f5f5f; font-weight: 400; }
.h3d-note { font-size: 9.5px; color: #666; line-height: 1.5;
            padding-left: 75px; }
.h3d-note.is-warn { color: #c9a227; }
/* ★ 第 30 轮：致命诊断（整段 PACK 正文为空）比普通提醒更扎眼 —— 红字。
   以前这类坏数据完全不显示，用户只能对着空提示词框猜。 */
.h3d-note.is-warn.is-fatal { color: #ff8080; font-weight: 600; }
.h3d-note.is-link { cursor: pointer; }
/* ★ 第 31 轮：「已自动修复」用绿色与黄字警告分开 —— 修过的不算 bug，不该让
   用户误以为满屏都是问题（以前混在 issues 里打成「注意：…已自动补…台词行
   缺少 (Sx)…」一长串，根本分不清哪条是 bug 哪条是节点代改好的）。 */
.h3d-note.is-fix { color: #4f9d6a; }
.h3d-note.is-link:hover { color: #30d158; }

/* ============================================================
 * v22 · Google Material Design 3 导航壳与仪表盘
 * ------------------------------------------------------------
 * 信息架构按真实制作动线重排：总览 → 剧本 → 准备 → 渲染 → 诊断。
 * 切视图只改 hidden，不销毁 DOM，后台监听与进度事件始终保持活跃。
 * ============================================================ */
.h3d-shell-hd { position: sticky; top: 0; z-index: 20;
                background: var(--md-surface-container-low);
                padding: 6px 8px 0; margin: 0 0 8px;
                border-radius: var(--h3d-r-md) var(--h3d-r-md) 0 0;
                border-bottom: 1px solid var(--md-outline-variant); }
.h3d-appbar { display: flex; align-items: center; justify-content: space-between;
              gap: 10px; margin: 0 0 6px; padding: 2px 4px; }
.h3d-appbar-titles { min-width: 0; line-height: 1.3; }
.h3d-appbar-title { font-size: 14px; font-weight: 600;
                    color: var(--md-on-surface); letter-spacing: .01em; }
.h3d-appbar-sub { font-size: 11px; color: var(--md-outline); margin-top: 1px; }
.h3d-health-pill { display: inline-flex; align-items: center; gap: 6px; min-height: 30px;
                   padding: 4px 11px; border-radius: var(--h3d-r-pill, 999px);
                   font-size: 11px; font-weight: 500; white-space: nowrap;
                   border: 1px solid var(--md-outline-variant);
                   background: var(--md-surface-container-high); color: var(--md-on-surface-variant);
                   cursor: pointer; font-variant-numeric: tabular-nums;
                   transition: background var(--h3d-dur-fast) var(--h3d-ease),
                               border-color var(--h3d-dur-fast) var(--h3d-ease); }
.h3d-health-pill:hover { background: var(--md-surface-container-highest);
                         border-color: rgba(168,199,250,.45); }
.h3d-health-pill:focus-visible { outline: var(--h3d-focus-ring); outline-offset: 2px; }
.h3d-health-pill .dot { width: 7px; height: 7px; border-radius: 50%;
                        background: var(--md-outline); flex: none; }
.h3d-health-pill.is-ok { border-color: rgba(129,201,149,.35); background: var(--md-success-container); color: var(--md-success); }
.h3d-health-pill.is-ok .dot { background: var(--md-success); }
.h3d-health-pill.is-warn { border-color: rgba(253,214,99,.38); background: var(--md-warning-container); color: var(--md-warning); }
.h3d-health-pill.is-warn .dot { background: var(--md-warning); }
.h3d-health-pill.is-error { border-color: rgba(242,184,181,.40); background: var(--md-error-container); color: var(--md-error); }
.h3d-health-pill.is-error .dot { background: var(--md-error); }
.h3d-health-pill.is-unknown .dot { background: var(--md-outline); }

/* M3 Primary Tab Bar（独立类名 .h3d-tabbar，避免与时间线分段卡片 .h3d-seg 碰撞） */
.h3d-tabbar { display: flex; gap: 2px; padding: 0 2px; margin: 0;
              border-radius: 0; background: transparent; border: 0;
              overflow-x: auto; scrollbar-width: none; }
.h3d-tabbar::-webkit-scrollbar { display: none; }
.h3d-tabbar button { position: relative; flex: 1 0 auto; min-width: 56px; min-height: 32px;
                     display: inline-flex; align-items: center; justify-content: center; gap: 5px;
                     padding: 7px 10px 9px; border: 0; border-radius: 8px 8px 0 0;
                     background: transparent; color: var(--md-on-surface-variant);
                     font: inherit; font-size: 12px; font-weight: 500; cursor: pointer;
                     transition: background var(--h3d-dur) var(--h3d-ease),
                                 color var(--h3d-dur) var(--h3d-ease); }
.h3d-tabbar button:hover { color: var(--md-on-surface); background: rgba(168,199,250,.08); }
.h3d-tabbar button[aria-selected="true"] { color: var(--md-primary); background: transparent;
                     font-weight: 600; box-shadow: none; }
.h3d-tabbar button[aria-selected="true"]::after {
  content: ""; position: absolute; left: 16%; right: 16%; bottom: 0; height: 3px;
  border-radius: 3px 3px 0 0; background: var(--md-primary); }
.h3d-tabbar button:focus-visible { outline: var(--h3d-focus-ring); outline-offset: -2px; }
.h3d-tab-dot { width: 6px; height: 6px; border-radius: 50%; flex: none;
               background: var(--md-outline); display: none; }
.h3d-tab-dot.is-ok { display: inline-block; background: var(--md-success); }
.h3d-tab-dot.is-warn { display: inline-block; background: var(--md-warning); }
.h3d-tab-dot.is-error { display: inline-block; background: var(--md-error); }
.h3d-tab-count { display: none; min-width: 16px; height: 16px; padding: 0 4px;
                 border-radius: 999px; font-size: 10px; font-weight: 600; line-height: 16px;
                 background: var(--md-warning-container); color: var(--md-warning);
                 font-variant-numeric: tabular-nums; }
.h3d-tab-count.is-on { display: inline-block; }
.h3d-tab-count.is-error { background: var(--md-error-container); color: var(--md-error); }
.h3d-view[hidden], .h3d-sec[hidden] { display: none !important; }
.h3d-view { display: flex; flex-direction: column; }

.h3d-pf { display: flex; flex-direction: column; gap: 6px; }
.h3d-pf-row { display: grid; grid-template-columns: 14px 1fr auto; gap: 8px;
              align-items: start; padding: 9px 11px; border-radius: var(--h3d-r-md);
              background: var(--md-surface-container);
              border: 1px solid var(--md-outline-variant); }
.h3d-pf-row.is-error { border-color: rgba(242,184,181,.38);
                       background: var(--md-error-container); }
.h3d-pf-row.is-warn { border-color: rgba(253,214,99,.34);
                      background: var(--md-warning-container); }
.h3d-pf-dot { width: 7px; height: 7px; border-radius: 50%; margin-top: 4px;
              background: var(--md-outline); }
.h3d-pf-row.is-ok .h3d-pf-dot { background: var(--md-success); }
.h3d-pf-row.is-warn .h3d-pf-dot { background: var(--md-warning); }
.h3d-pf-row.is-error .h3d-pf-dot { background: var(--md-error); }
.h3d-pf-name { font-size: var(--h3d-fs-body); color: var(--md-on-surface); font-weight: 500; }
.h3d-pf-detail { font-size: var(--h3d-fs-foot); color: var(--md-on-surface-variant);
                 line-height: 1.5; margin-top: 2px; word-break: break-word; }
.h3d-pf-fix { font-size: var(--h3d-fs-foot); color: var(--md-primary);
              line-height: 1.5; margin-top: 3px; }
.h3d-pf-count { font-size: var(--h3d-fs-foot); color: var(--md-outline);
                font-variant-numeric: tabular-nums; white-space: nowrap; }
.h3d-pf-actions { display: flex; gap: 8px; margin: 0 0 8px; }
.h3d-pf-btn { border: 1px solid var(--md-outline-variant); border-radius: var(--h3d-r-pill);
              background: var(--md-surface-container-high); color: var(--md-on-surface);
              padding: 6px 14px; font: inherit; font-size: 11px; font-weight: 500;
              cursor: pointer; transition: background var(--h3d-dur-fast) var(--h3d-ease); }
.h3d-pf-btn:hover { background: var(--md-surface-container-highest); }
.h3d-pf-btn:active { transform: scale(.97); }
.h3d-pf-btn:focus-visible { outline: var(--h3d-focus-ring); outline-offset: 2px; }
.h3d-pf-btn:disabled { opacity: .45; cursor: default; }

/* M3 4 步工作流管线步进条（总览页顶部引导） */
.h3d-stepper { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; }
.h3d-step { display: flex; align-items: center; gap: 8px; padding: 9px 10px;
            border-radius: var(--h3d-r-md); border: 1px solid var(--md-outline-variant);
            background: var(--md-surface-container); color: var(--md-on-surface);
            font: inherit; text-align: left; cursor: pointer;
            transition: background var(--h3d-dur-fast) var(--h3d-ease),
                        border-color var(--h3d-dur-fast) var(--h3d-ease); }
.h3d-step:hover { background: var(--md-surface-container-high);
                  border-color: rgba(168,199,250,.45); }
.h3d-step:focus-visible { outline: var(--h3d-focus-ring); outline-offset: -2px; }
.h3d-step-no { width: 20px; height: 20px; border-radius: 50%; flex: none;
               display: inline-flex; align-items: center; justify-content: center;
               font-size: 10.5px; font-weight: 700;
               background: var(--md-surface-container-highest); color: var(--md-on-surface-variant); }
.h3d-step.is-ok .h3d-step-no { background: var(--md-success-container); color: var(--md-success); }
.h3d-step.is-warn .h3d-step-no { background: var(--md-warning-container); color: var(--md-warning); }
.h3d-step.is-error .h3d-step-no { background: var(--md-error-container); color: var(--md-error); }
.h3d-step.is-active .h3d-step-no { background: var(--md-primary); color: var(--md-on-primary); }
.h3d-step-copy { min-width: 0; display: flex; flex-direction: column; gap: 1px; }
.h3d-step-title { font-size: 11.5px; font-weight: 600; color: var(--md-on-surface); }
.h3d-step-sub { font-size: 10px; color: var(--md-outline); overflow: hidden;
                text-overflow: ellipsis; white-space: nowrap; }

.h3d-overview { gap: 10px; }
.h3d-hero {
  position: relative; overflow: hidden; padding: 15px 16px;
  border-radius: var(--h3d-r-lg); border: 1px solid var(--md-outline-variant);
  background: linear-gradient(135deg, var(--md-surface-container-high), var(--md-surface-container));
  box-shadow: var(--h3d-lift-sm);
}
.h3d-eyebrow { color: var(--md-primary); font-size: 10px; font-weight: 700;
               letter-spacing: .12em; margin-bottom: 4px; }
.h3d-hero-title { color: var(--md-on-surface); font-size: 18px; line-height: 1.25;
                 font-weight: 600; letter-spacing: -.01em; overflow-wrap: anywhere; }
.h3d-hero-sub { color: var(--md-on-surface-variant); font-size: 12px; line-height: 1.5; margin-top: 4px; }
.h3d-badges { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.h3d-badge { display: inline-flex; align-items: center; min-height: 22px;
             padding: 2px 10px; border-radius: 999px; border: 1px solid var(--md-outline-variant);
             background: var(--md-surface-container-highest); color: var(--md-on-surface-variant);
             font-size: 11px; font-weight: 500; white-space: nowrap; }
.h3d-badge.is-blue { color: var(--md-on-primary-container); border-color: rgba(168,199,250,.38);
                     background: var(--md-primary-container); }
.h3d-badge.is-ok { color: var(--md-success); border-color: rgba(129,201,149,.36);
                   background: var(--md-success-container); }
.h3d-badge.is-warn { color: var(--md-warning); border-color: rgba(253,214,99,.36);
                     background: var(--md-warning-container); }
.h3d-badge.is-error { color: var(--md-error); border-color: rgba(242,184,181,.38);
                      background: var(--md-error-container); }
.h3d-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 8px; }
.h3d-metric { min-width: 0; padding: 11px 12px; border-radius: var(--h3d-r-md);
              border: 1px solid var(--h3d-card-bd); background: var(--h3d-card-bg); }
.h3d-metric-k { color: var(--md-outline); font-size: 10.5px; margin-bottom: 4px; }
.h3d-metric-v { color: var(--md-on-surface); font-size: 15px; line-height: 1.2;
                font-weight: 600; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.h3d-metric-sub { color: var(--md-outline); font-size: 10px; margin-top: 3px; }
.h3d-card { padding: 14px; border-radius: var(--h3d-r-lg); border: 1px solid var(--h3d-card-bd);
            background: var(--h3d-card-bg); }
.h3d-card-hd { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.h3d-card-title { color: var(--md-on-surface); font-size: 12.5px; font-weight: 600; margin-bottom: 8px; }
.h3d-card-hd .h3d-card-title { margin-bottom: 0; }
.h3d-run-text { color: var(--md-on-surface-variant); font-size: 12px; line-height: 1.5; margin: 4px 0 10px;
                overflow-wrap: anywhere; }
.h3d-progress { height: 6px; border-radius: 999px; overflow: hidden;
                background: var(--md-surface-container-highest); }
.h3d-progress-fill { height: 100%; width: 0; border-radius: inherit;
                     background: var(--md-primary);
                     transition: width .25s var(--h3d-ease); }
.h3d-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.h3d-actions.is-compact { margin-top: 10px; }
.h3d-btn-hero { min-height: 36px; padding: 0 18px; font-size: 12px; border-radius: 999px; }
.h3d-btn-hero.is-primary { background: var(--md-primary); border-color: transparent; color: var(--md-on-primary); }
.h3d-btn-hero.is-primary:hover { background: #c2d8fc; color: var(--md-on-primary); }
.h3d-detail-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.h3d-next { display: flex; flex-direction: column; gap: 4px; }
.h3d-next-row { display: grid; grid-template-columns: 7px 1fr auto; align-items: center; gap: 9px;
                width: 100%; min-height: 42px; padding: 7px 4px; text-align: left;
                border: 0; border-radius: 10px; background: transparent; color: inherit;
                cursor: pointer; font: inherit; }
.h3d-next-row:hover { background: rgba(255,255,255,.06); }
.h3d-next-row:focus-visible { outline: var(--h3d-focus-ring); outline-offset: -2px; }
.h3d-next-dot { width: 7px; height: 7px; border-radius: 50%; background: #64d2ff; }
.h3d-next-copy { min-width: 0; display: flex; flex-direction: column; gap: 2px; }
.h3d-next-label { color: #e5e5ea; font-size: 11.5px; font-weight: 550; }
.h3d-next-detail { color: #8e8e93; font-size: 10px; line-height: 1.4; overflow-wrap: anywhere; }
.h3d-next-arrow { color: #636366; font-size: 18px; }
.h3d-output-list { display: flex; flex-direction: column; gap: 7px; }
.h3d-output-row { display: flex; align-items: flex-start; justify-content: space-between;
                  gap: 10px; font-size: 10.5px; line-height: 1.4; }
.h3d-output-k { color: #8e8e93; flex: none; }
.h3d-output-v { color: #d1d1d6; text-align: right; overflow-wrap: anywhere; }
.h3d-lang-tab:hover, .h3d-hd .h3d-ix:hover { transform: none; }
.h3d-lang-tab, .h3d-hd .h3d-ix { min-width: 28px; min-height: 28px; }
.h3d-btn, .h3d-pf-btn { min-height: 30px; }
button.vact { font: inherit; }
.h3d-title:focus-visible, .h3d-ix:focus-visible { outline: var(--h3d-focus-ring); outline-offset: 2px; }
@container h3d (max-width: 640px) {
  .h3d-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .h3d-stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .h3d-detail-grid { grid-template-columns: 1fr; }
}
@media (max-width: 720px) {
  .h3d-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .h3d-stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .h3d-detail-grid { grid-template-columns: 1fr; }
}
/* 屏蔽 ComfyUI v0.50 Vue 节点内被本面板接管的原生/动态文本覆盖层（含 $$node-text-preview、
   WidgetTextPreview、WidgetMarkdown、多行 textarea），避免悬浮/重渲染时盖在分镜预览上。
   仅匹配包含 .h3d.is-director 的节点，绝不碰 socket 行或 .h3d 自身。 */
[data-node-id]:has(.h3d.is-director) .widget-text-preview,
[data-node-id]:has(.h3d.is-director) .widget-markdown,
[data-node-id]:has(.h3d.is-director) [data-part="widget-textarea"],
[data-node-id]:has(.h3d.is-director) .comfy-multiline-input,
[data-node-id]:has(.h3d.is-director) [data-widget-name="$$node-text-preview"],
[data-node-id]:has(.h3d.is-director) [data-widget-name="global_prompt"],
[data-node-id]:has(.h3d.is-director) [data-widget-name="prompt_lines"],
[data-node-id]:has(.h3d.is-director) [data-widget-name="fallback_prompt"],
[data-node-id]:has(.h3d.is-director) [data-widget-name="ref_classify"] {
  display: none !important;
}
@media (prefers-reduced-motion: reduce) {
  .h3d *, .h3d *::before, .h3d *::after {
    animation-duration: .001ms !important; animation-iteration-count: 1 !important;
    transition-duration: .001ms !important; scroll-behavior: auto !important;
  }
}
`;

export function injectCss() {
  if (document.getElementById("h3d-css")) return;
  const style = document.createElement("style");
  style.id = "h3d-css";
  style.textContent = CSS;
  document.head.appendChild(style);
}

