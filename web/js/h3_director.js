/*
 * ComfyUI-Marquee-Director 面板：PACK 解析 / 参考图 / 分镜时间线（含奔马动画）。
 * 四个模块都挂在 H3Director 节点上，共享同一份 PACK / 参考图 / 进度数据。
 * 数据来源：PACK 解析 POST /h3/pack_preview；进度来自 ws 事件
 *          h3.director.progress（Director 每段开始/结束各广播一次）。
 * 版本水印见文件末尾 console.log —— 看不到就 Ctrl+Shift+R 强刷清缓存。
 */

/* ------------------------------------------------------------------ */
/* app / api 解析                                                      */
/* ------------------------------------------------------------------ */
/* 不从 scripts/app.js 静态 import：1.51.x 的 shim 在模块求值那一刻读
 * window.comfyAPI，未挂上时即抛 TypeError、整模块静默失效。
 * 改为从 window 上取，取不到用 null 顶着，后台异步补 shim 只作兜底。 */
function _fromWindow(kind) {
  try {
    if (typeof window === "undefined") return null;
    const capi = window.comfyAPI && window.comfyAPI[kind];
    if (capi && capi[kind]) return capi[kind];
    if (window[kind]) return window[kind];
  } catch (e) { /* 拿不到就返回 null */ }
  return null;
}

let app = _fromWindow("app");
let api = _fromWindow("api");

const EXT = "ComfyUI.H3Continuous.Director";

/** 上游节点上「装上传文件名」的 widget 名。**按名字定位，绝不按位置猜**：
 *  见 h3LoadImageWidget。本机所有 loader（nodes.py:1754 LoadImage / LoadImageMask /
 *  kjnodes 的 picker）都叫 image，所以这份名单是有依据的，不是猜的宽度。 */
const H3_FILE_WIDGET_NAMES = ["image"];

/** /h3/session 在"会话目录不存在"时带的 error_code（routes.SESSION_NOT_FOUND）。
 *  ★ 以前这里写的是 /会话目录不存在/ 去匹配后端的中文提示：后端改一个字，
 *    「断点渲染」就会把"没有历史"误判成"读状态失败"，然后拒绝清空进度、
 *    弹一个 error toast —— 用户看到的是"我无法确认断点"，而真相是"这会话本来就还没渲过"。
 *    字符串两边都由 tests/test_frontend_contract.py 钉住。 */
const SESSION_NOT_FOUND = "session_not_found";

console.log("[H3 Director] 扩展已载入 — app:%s api:%s",
            !!(app && app.registerExtension), !!api);

// 后台补一份 shim 的值（仅当 window 上没拿到时才有意义）；用动态 import，
// 失败只是打条 warn，不会像静态 import 那样把整个模块炸在第一行。
(async () => {
  try {
    if (!app) app = (await import("../../scripts/app.js")).app || app;
    if (!api) api = (await import("../../scripts/api.js")).api || api;
  } catch (e) {
    console.warn("[H3 Director] scripts/*.js shim 不可用，只用 window 上的 app/api：", e);
  }
})();

/** 面板构建失败时，把错误直接画在节点上（不依赖开 devtools 才能看到）。 */
function showPanelError(node, err) {
  console.error("[H3 Director] 面板构建失败：", err);
  try {
    const box = document.createElement("div");
    box.style.cssText = "padding:6px 8px;border:1px solid #a33;border-radius:6px;"
      + "background:rgba(120,20,20,.35);color:#fdd;font:11px/1.5 system-ui;"
      + "white-space:pre-wrap;word-break:break-all;";
    box.textContent = "ComfyUI-Marquee-Director 面板加载失败：\n" + (err && err.message ? err.message : String(err))
      + "\n（详细堆栈见浏览器控制台）";
    node.addDOMWidget("h3_director_error", "div", box, {
      serialize: false,
      hideOnZoom: false,
      getValue() { return ""; },
      setValue() {},
    });
  } catch (e) { /* 连错误框都画不出来就只能靠控制台了 */ }
}

/* ------------------------------------------------------------------ */
/* 样式：面板不画独立外框，透明底、无边框，只靠细横线分区，宽吃满节点。 */
/* ------------------------------------------------------------------ */
const CSS = `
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
@media (prefers-reduced-motion: reduce) {
  .h3d *, .h3d *::before, .h3d *::after {
    animation-duration: .001ms !important; animation-iteration-count: 1 !important;
    transition-duration: .001ms !important; scroll-behavior: auto !important;
  }
}
`;

function injectCss() {
  if (document.getElementById("h3d-css")) return;
  const style = document.createElement("style");
  style.id = "h3d-css";
  style.textContent = CSS;
  document.head.appendChild(style);
}

/* ------------------------------------------------------------------ */
/* 小工具                                                              */
/* ------------------------------------------------------------------ */
function h(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

/** 渲染分镜时间线状态行内容。
 *  结构化文本（"第 N/M 段 · SXX · NNN 帧 · task · 参考图 N 张"）拆成 caption + shot_id 徽标 + 绿色 task 徽标；
 *  纯文字（"空闲" / "↻ 断点渲染：..." / 错误信息）走兜底，保持单文本节点。
 *  同时负责加 is-rendering / is-done / is-error 类名。 */
function _renderStatusText(status, text, running) {
  status.replaceChildren();
  status.className = "h3d-status"
    + (running ? " is-rendering"
       : /^✓/.test(text) ? " is-done"
       : /^⚠/.test(text) ? " is-error" : "");

  let body = String(text || "");
  let prefix = "";
  const m = body.match(/^([✓⚠↻])\s*/);
  if (m) { prefix = m[1]; body = body.slice(m[0].length); }

  if (prefix) status.appendChild(document.createTextNode(prefix + " "));

  const shotRe = /^S\d+$/;
  const taskRe = /^(r2v|t2v|i2v|t2i|r2v_edit|t2v_edit)$/;
  if (body.includes(" · ")) {
    const parts = body.split(/\s*·\s*/).filter(Boolean);
    for (const p of parts) {
      if (shotRe.test(p)) {
        status.appendChild(h("span", "h3d-ix", p));
      } else if (taskRe.test(p)) {
        status.appendChild(h("span", "h3d-pill", p));
      } else {
        status.appendChild(h("span", "h3d-c", p));
      }
    }
  } else if (body) {
    status.appendChild(document.createTextNode(body));
  }
}

function findWidget(node, name) {
  return (node.widgets || []).find((w) => w.name === name) || null;
}

/** 标量松散比较：字符串 "1" 与数字 1 视为相等（widgets_values_named 里数字是字符串）。 */
function h3SameScalar(a, b) {
  if (a === b) return true;
  if (typeof a === "boolean" || typeof b === "boolean") {
    const nb = (v) => (typeof v === "boolean" ? v : String(v).toLowerCase() === "true");
    return nb(a) === nb(b);
  }
  const na = Number(a), nbb = Number(b);
  if (isFinite(na) && isFinite(nbb) && String(a).trim() !== "" && String(b).trim() !== "") {
    return na === nbb;
  }
  return String(a) === String(b);
}

/** ★★ 数据体检：`widgets_values` 与「可序列化控件」是否对得上。
 *
 *  背景（2026-09-20 实测，坑 49）：ComfyUI 前端 `configure` 是**按位置**把
 *  `widgets_values` 灌给可序列化控件的：
 *      else if (e.widgets_values) {
 *        let t = 0;
 *        for (let n of this.widgets ?? []) {
 *          if (n.serialize === false) continue;
 *          n.value = e.widgets_values[t++];
 *        }
 *      }
 *  所以数组长度必须 == 可序列化控件数。而历史工作流里它可能被写成
 *  「**全部输入位**」序（socket 槽填空串）—— H3Director 就是 25 vs 19，
 *  于是从 `sensitivity` 起全体错位，`ref_classify` 读到了 `crf` 的 14.0：
 *  参考图面板整块渲染失败、时间线第 N 格一起炸，而界面只会说"某个版块坏了"，
 *  用户完全看不出根因是**保存的数据本身错位**。
 *
 *  这里做一次对账（名字表是权威，位置表是前端实际灌进去的），
 *  错位就在面板顶部挂一条红字 —— 这类问题以后不可能再静默。
 */
function h3WidgetAlignment(node) {
  const raw = node && node.widgets_values;
  if (!Array.isArray(raw) || !raw.length) return null;      // 新建节点：没有历史值
  const ws = (node.widgets || []).filter((w) => w && w.serialize !== false);
  if (!ws.length) return null;
  const named = node.widgets_values_named;
  const bad = [];
  if (named && typeof named === "object") {
    ws.forEach((w, i) => {
      if (!w.name || !(w.name in named)) return;
      if (!h3SameScalar(named[w.name], raw[i])) {
        bad.push({ i: i, name: w.name, pos: raw[i], named: named[w.name] });
      }
    });
    if (bad.length) return { got: raw.length, want: ws.length, bad: bad };
    return null;
  }
  return raw.length === ws.length ? null : { got: raw.length, want: ws.length, bad: [] };
}

/** 把原生 widget 的值转成 `<input type="number">` 能接受的字面量。
 *
 *  ★ 为什么必须过这一道：老工作流里某个槽位可能还留着**布尔**——
 *    `unload_every` 的前身 `unload_models_after` 存的就是 true/false。
 *    `String(true)` === "true" 会被浏览器直接拒收，`<input type="number">`
 *    于是渲染成**空白**，看起来就像「这个参数没生效 / 填不进去」。
 *    布尔按旧语义等价折算（true→1、false→0）；其它非法值退回 ""，
 *    让 placeholder（如「0 = 从不」）兜底说明默认口径。
 */
function numText(v) {
  if (v == null || v === "") return "";
  if (typeof v === "boolean") return v ? "1" : "0";
  const n = parseFloat(v);
  return isFinite(n) ? String(n) : "";
}

function graphNodes() {
  const g = app.graph;
  return (g && (g._nodes || g.nodes)) || [];
}

function inputLink(node, inputName) {
  const inputs = (node && node.inputs) || [];
  const index = inputs.findIndex((input) => input && input.name === inputName);
  if (index < 0) return null;
  if (typeof node.getInputLink === "function") {
    try { return node.getInputLink(index); } catch (e) { return null; }
  }
  const input = inputs[index];
  const id = input && input.link;
  if (id == null) return null;
  const links = app.graph && app.graph.links;
  if (links && typeof links.get === "function") return links.get(id) || null;
  return links && links[id] || null;
}

function upstream(node, inputName) {
  const link = inputLink(node, inputName);
  if (!link) return null;
  const g = app.graph;
  const originId = link.origin_id != null ? link.origin_id
    : (link.originId != null ? link.originId : link[1]);
  try {
    return g.getNodeById(originId);
  } catch (e) {
    return null;
  }
}

/** ref_image_0..8 输入口 → 上游 LoadImage 选的文件名
 *
 *  ★ 带一层极短的记忆化（默认 100ms）。
 *    这个函数一次要遍历 node.inputs（9 次 find）+ 沿连线回溯上游节点拿控件值，
 *    而它被调用的地方密度很高：参考图轮询（1s 一次）、时间线每段块建缩略图
 *    （N 段 = N 次）、参考图面板 renderInner（两次）、提示词胶囊、@ 提及菜单。
 *    渲染途中这些会被成倍放大。
 *    100ms 的窗口足以把"同一次重绘里的 N 次调用"合并成 1 次，同时短到用户
 *    换图后下一帧就能看到 —— 上游 onConnectionsChange 与 refWatch 的签名
 *    轮询都会主动调 invalidateRefSlots()，所以换图不会被缓存挡住。
 */
const REF_SLOTS_TTL_MS = 100;
const _refSlotsMemo = new WeakMap();     // node -> { stamp, slots }

function invalidateRefSlots(node) {
  if (node) _refSlotsMemo.delete(node);
}

function refSlotImages(node) {
  if (!node) return [];
  const now = (typeof performance !== "undefined" && performance.now)
    ? performance.now() : Date.now();
  const memo = _refSlotsMemo.get(node);
  // WeakMap 的 value 里带时间戳；节点被回收时整条记录随之消失，不会泄漏。
  if (memo && (now - memo.stamp) < REF_SLOTS_TTL_MS) return memo.slots;
  const out = [];
  for (let i = 0; i < 9; i++) {
    const input = (node.inputs || []).find((x) => x.name === `ref_images.ref_image_${i}`);
    if (!input) continue;
    const src = upstream(node, input.name);
    let file = "";
    if (src) {
      // 同一个解析器，读写口径必须一致。以前这里是 src.widgets[0]：上游换成
      // 别的类时把 frame_rate / prompt 当成"文件名"显示，面板于是报"这一槽
      // 已有图"，而那个值根本不是图片路径（点了预览打不开）。
      const w = h3LoadImageWidget(src);
      if (w && typeof w.value === "string") file = w.value;
    }
    out.push({ slot: i + 1, file, linked: !!inputLink(node, input.name), node: src });
  }
  try { _refSlotsMemo.set(node, { stamp: now, slots: out }); }
  catch (e) { /* WeakMap 不可用就退化成每次都算 */ }
  return out;
}

/** 一段的「一句话摘要」—— 时间线缩略图下方的 cap、右键菜单的复制项都用它。
 *
 *  ★ 数据源必须是 /h3/pack_preview **真实返回**的键，不能想当然。
 *    后端 _pack_preview 下发的是：
 *      - ``full_fields``  : {subject_definitions, summary, retention_analysis,
 *                           detailed_description, overall_soundscape,
 *                           non_diegetic_music}（FIELD_ORDER）
 *      - ``prompt``       : detailed_description 正文（[Shot N] 脚本形态下是全文）
 *    它**从来没有** ``fields`` 这个键。以前的实现读 seg.fields.scene/action →
 *    永远 undefined → 时间线上"分镜提示词"整排不渲染（用户报的「不见了」）。
 *    这里按「full_fields 的具体字段 → prompt 正文 → 空」逐级回落，两种形态
 *    （六字段 PACK / [Shot N] 脚本 PACK）都能出摘要。
 *    ★ 不要再"顺手兼容 seg.fields"（2026-12-04 清）：那个键任何后端路径都不
 *      会产生，留着只会让下一个读代码的人以为存在两种字段形态，然后把回落
 *      顺序改错。契约由 tests/test_frontend_contract.py 钉住。
 */
function segBrief(seg) {
  if (!seg) return "";
  const norm = (s) => String(s || "").replace(/\s+/g, " ").trim();
  const ff = seg.full_fields || {};
  // 六字段形态：summary 最像"这一段讲什么"，其次 detailed_description
  // ★ summary 规范要求以 [reference generation] 之类开头（后端校验会查），
  //   但时间线那一行容不下这个前缀 —— 展示层剥掉，数据层不动。
  const fromFields = norm(ff.summary || ff.detailed_description
    || ff.subject_definitions);
  if (fromFields) return stripTaskPrefix(fromFields);
  // [Shot N] 脚本形态：full_fields 只有 detailed_description 被填，
  // 拿不到时退回解析器给的 prompt 正文
  return stripTaskPrefix(norm(seg.prompt));
}

/* 官方任务前缀：后端 summary 规范**要求**以 [xxx] 开头（校验里那条
 *  "summary 没有用官方任务前缀开头"），所以原文必须保留、绝不能改。
 * 但时间线缩略图那一行只有一行高度、宽度又窄，前缀纯属噪音 ——
 * 用户要的是"这段讲什么"，不是"这是什么任务类型"。
 * → 只在**展示层**剥掉，数据层一个字不动。
 * ★ 只认行首 + 只认下面登记过的那几种前缀，不能全局删中括号
 *   （正文里可能有作者自己写的中括号，那是有意义的）。
 * ★ 这份清单现在是**唯一一份**：后端 prompt_pack 里那个 TASK_PREFIXES 常量
 *   全包零引用，2026-09-20 已删（两份真相迟早对不上）。改前缀要改这里。
 *   注意后端校验只查了行首是不是 `[`，比这份清单宽松。 */
const TASK_PREFIX_RE = /^\s*\[\s*(?:keyframe completion|reference generation|video editing|video continuation|audio reuse|audio reference)[^\]]*\]\s*/i;

/** 剥掉展示用的任务前缀。可能重复出现（"video continuation + reference generation"
 *  是一个前缀；但若有人写了两层，这里循环剥干净）。 */
function stripTaskPrefix(text) {
  let s = String(text || "");
  // 最多剥 3 层，防病态输入把正则跑成死循环
  for (let i = 0; i < 3; i++) {
    const next = s.replace(TASK_PREFIX_RE, "");
    if (next === s) break;
    s = next;
  }
  return s;
}

/** 本段**全部会送进模型的文本**拼一起 —— 用于抠 <Picture N> / <Video K>。
 *
 *  ★ 为什么不能只看 seg.prompt（第 19 轮的真 bug）：
 *    `routes.py` 把 `seg.prompt` 取成 `fields["detailed_description"]`，
 *    而**角色定义块 `subject_definitions` 不在这个字段里** ——
 *    `<Picture 1>/<Picture 2>/<Picture 4>` 这些角色引用全写在那个块。
 *    只扫 seg.prompt 就永远抠不到角色图（实测 manifest：
 *    detailed_description 只含 <Picture 3> 场景，
 *    subject_definitions 才含 1,2,3,4）。
 *    后端 `_picture_slots()` 扫的是全部字段 —— 前端口径必须对齐，
 *    否则「后端确认识别到了、前端显示识别不到」的鬼打墙。 */
function segAllText(seg) {
  if (!seg) return "";
  const parts = [];
  const push = (o) => {
    if (o && typeof o === "object") {
      Object.keys(o).forEach((k) => {
        const v = o[k];
        if (typeof v === "string" && v) parts.push(v);
      });
    }
  };
  push(seg.full_fields);
  push(seg.full_fields_zh);
  if (typeof seg.prompt === "string" && seg.prompt) parts.push(seg.prompt);
  return parts.join("\n");
}

/** ★★ 本段**逐段变化**的字段拼文本 —— 剔掉 `subject_definitions`。
 *
 *  为什么必须剔（第 19 轮实测，这是"缩略图全都一样"的真根因）：
 *  `subject_definitions`（角色定义块）是**全片共享**的一块文本，每一段里
 *  都原样重复，且里面一口气写着 `<Picture 1> … <Picture 2> … <Picture 3> …
 *  <Picture 4>`。于是：
 *    · 只扫 seg.prompt（= detailed_description）→ 抠不到角色图（旧 bug 1）
 *    · 改成扫「全部字段」（含这个共享块）→ 每段都得到同一组 [1,2,3,4]
 *      → 排序后每段都取同一个槽 → **还是每段同图**（换了个层复发）
 *  两者都不对。**真正能区分的信号只在逐段变化的字段里**：
 *  `detailed_description` / `retention_analysis` / `summary` —— 这些才是
 *  "这一段在哪儿、拍到了谁、用了什么道具"。
 *
 *  所以：缩略图取图优先走「逐段字段」，共享块只作为**最后**的兜底。
 */
function segPerShotText(seg) {
  const parts = [];
  try {
    const put = (o) => {
      if (!o || typeof o !== "object") return;
      Object.keys(o).forEach((k) => {
        if (k === "subject_definitions") return;   // ★ 共享块，剔除
        const v = o[k];
        if (typeof v === "string" && v) parts.push(v);
      });
    };
    put(seg.full_fields);
    put(seg.full_fields_zh);
  } catch (e) { /* 取不到就当空 */ }
  // prompt = detailed_description 正文（本身就是逐段字段），也纳入
  if (typeof seg.prompt === "string" && seg.prompt) parts.push(seg.prompt);
  return parts.join("\n");
}

/** 本段逐段字段里出现的 <Picture N>（按出现顺序、去重）。
 *  这是「按剧情匹配」的主信号 —— 每段不同才是正常的。 */
function perShotPicSlots(seg) {
  const out = [];
  const tags = segPerShotText(seg).match(/<Picture\s+(\d+)\s*>/gi) || [];
  tags.forEach((t) => {
    const n = Number(String(t).replace(/\D+/g, ""));
    if (n > 0 && out.indexOf(n) < 0) out.push(n);
  });
  return out;
}

/* ---- 「按分段剧情」给缩略图排序所需的两个信号（第 20 轮）----------- *
 *
 * 官方 PACK 的字段分工（本机实测 60616 字符双语 PACK，4 段）：
 *
 *   | 字段                   | 谁在演 / 在哪儿演        | 逐段变化 |
 *   |------------------------|--------------------------|----------|
 *   | subject_definitions    | <Subject K> 定义在 <Picture M> | ✗ 全片共享 |
 *   | summary                | <Subject K> 指人          | ✓ 剧情   |
 *   | detailed_description   | <Subject K> 指人、<Picture M> 指景 | ✓ 剧情 |
 *   | retention_analysis     | 把本段保留的主体**全列一遍** | ✓ 但近似均匀 |
 *
 * ★ 两点必须记住：
 *   ① 剧情字段里指人用的是 **<Subject K>**，不是 <Picture M> ——
 *      所以必须先拿共享块建 Subject→Picture 映射，否则统计不到角色。
 *   ② retention_analysis **不计入**权重：它是合规清单，每段都把
 *      <Subject 1/2/3> 和 <Picture 1/2/4> 列满，区分度趋近于零，
 *      算进去只会把剧情差异抹平。
 */

/** 从共享的 subject_definitions 里抠 <Subject K> → <Picture M> 映射表。
 *  官方写法是**一行一条定义**（中英皆然），形如：
 *    <Subject 2> is the person in <Picture 2> (Zhang San, S2; ...)
 *    <Subject 2> 是 <Picture 2> 中的人（张三，S2；...）
 *  取行内**第一个** <Picture M> 作映射；同一 Subject 只建一次
 *  （后面还有 "<Picture 1> is the appearance reference for <Subject 1>" 这类
 *   反向引用句，不能让它们覆盖正确映射）。抠不出返回空表，不阻断缩略图。 */
function subjectPicMap(seg) {
  const map = new Map();
  try {
    const ff = seg.full_fields || {};
    const fz = seg.full_fields_zh || {};
    const src = String(ff.subject_definitions || fz.subject_definitions || "");
    if (!src) return map;
    src.split(/\n+/).forEach((line) => {
      const sk = line.match(/<\s*Subject\s*(\d+)\s*>/i);
      if (!sk) return;                       // 没有 <Subject K> 的行不是定义行
      const pm = line.match(/<\s*Picture\s*(\d+)\s*>/i);
      if (!pm) return;
      const k = Number(sk[1]);
      if (!map.has(k)) map.set(k, Number(pm[1]));
    });
  } catch (e) { /* 抠不出就当没有映射 */ }
  return map;
}

/** 本段的「剧情权重」：槽号 → 该槽在本段剧情里被提及的次数。
 *
 *  统计范围只有 summary + detailed_description（逐段剧情），
 *  口径 = <Subject K> 出现次数（经映射换算成槽号）+ <Picture M> 出现次数。
 *
 *  为什么这个能区分段落：同一组参考图在不同段里的戏份不同 ——
 *  S01 开场是王总踹门，S03 是张三算账，各自的主角提及次数自然不同。
 *  返回空 Map = 本段剧情里一个引用都没有 → 调用方退回「保原序」。 */
function segPlotPicScores(seg) {
  const scores = new Map();
  const bump = (n) => {
    if (!(n > 0)) return;
    scores.set(n, (scores.get(n) || 0) + 1);
  };
  try {
    const ff = seg.full_fields || {};
    const fz = seg.full_fields_zh || {};
    const text = [ff.summary, ff.detailed_description,
                  fz.summary, fz.detailed_description]
      .filter((v) => typeof v === "string" && v).join("\n");
    if (!text) return scores;
    const subjToPic = subjectPicMap(seg);
    (text.match(/<\s*Subject\s*(\d+)\s*>/gi) || []).forEach((t) => {
      bump(subjToPic.get(Number(String(t).replace(/\D+/g, ""))));
    });
    (text.match(/<\s*Picture\s*(\d+)\s*>/gi) || []).forEach((t) => {
      bump(Number(String(t).replace(/\D+/g, "")));
    });
  } catch (e) { /* 抠不出就当没有剧情权重 */ }
  return scores;
}

/** 本段"角色定义"里引用的 <Picture N> 集合 —— 这些是**角色图**。
 *
 *  ★ 为什么要把角色图挑出来：① 没有作者分类元数据时，它是判定"这张图是不是人"
 *    的兜底依据；② 用户口径是「首选角色人物」，所以这个集合直接决定排序优先级。
 *  ⚠ 但**不能**直接拿它当缩略图：subject_definitions 每段一字不差，
 *    直接取它只会让每段同图（第 19 轮踩过）。所以它只参与"是不是人"的判定，
 *    真正的区分靠 orderPicsForThumb 里的逐段引用 + 剧情权重。
 *  来源：subject_definitions（中英任一版）。抠不到返回空集，不影响顺序。 */
function segSubjectPicSlots(seg) {
  const out = new Set();
  try {
    const ff = seg.full_fields || {};
    const fz = seg.full_fields_zh || {};
    const src = String(ff.subject_definitions || fz.subject_definitions || "");
    if (!src) return out;
    // 按句切分，只看含 <Subject K> 的那些句子 —— 角色定义块是一条一条列出来的
    const sentences = src.split(/(?<=\.)\s+/);
    for (const s of sentences) {
      if (!/<Subject\s+\d+>/i.test(s)) continue;
      (s.match(/<Picture\s+(\d+)\s*>/gi) || []).forEach((t) => {
        const n = Number(String(t).replace(/\D+/g, ""));
        if (n > 0) out.add(n);
      });
    }
  } catch (e) { /* 抠不出就当没有，不阻断缩略图 */ }
  return out;
}

/* ---- 参考图槽位的「人 / 景」判定 ---------------------------------- *
 * 缩略图要按剧情匹配，就必须知道哪个槽是**人**（角色）、哪个是**景/物**。
 * 两个信息源，优先级从高到低：
 *
 *   ① 作者手填的分类（`ref_classify` → {slot, kind, name}）—— 最权威
 *   ② 名字里的语义线索 —— 因为①**不可靠**：实测真实工作流里
 *      slot 4 = "路人甲（古装男·krea2_identity_edit）" 却被标成"场景"，
 *      slot 5 是空占位（kind="" name=""）。只看 kind 会把一个"人"
 *      当成环境图排到最前面 —— 正好违背用户"匹配角色/环境/道具"的意图。
 *
 * 所以判定规则是「**先看名字，再看 kind**」：名字里有人物词 → 算人（角色），
 * 无论作者把它标成什么；名字里没有线索时才信 kind。 */

/** 名字里的人物线索。中英都认：中文靠词，英文靠整词（\\b 防止 man 命中 manner）。 */
const _PERSON_NAME_RE = new RegExp([
  "角色", "人物", "男主", "女主", "路人", "群众", "演员", "主持", "老[爷师板婆]",
  "小王", "小姐", "先生", "女[士人]", "少女", "家伙",
  "\\b(?:man|woman|boy|girl|guy|lady|male|female|person|people|character|"
  + "actor|actress|subject|portrait|headshot)\\b",
].join("|"), "i");

/** 名字里的环境/道具线索：命中这些就明确**不是**人（避免"古代卧房"被判成人）。 */
const _PLACE_NAME_RE = new RegExp([
  "场景", "环境", "背景", "布景", "室内", "室外", "房间", "卧房", "卧室", "客厅",
  "街道", "街景", "广场", "山", "河", "海", "树", "天空", "建筑", "城", "村",
  "道具", "物件", "武器", "车", "剑", "刀", "灯", "桌子", "椅子", "场景图",
  "\\b(?:scene|scenery|landscape|background|environment|room|interior|exterior|"
  + "street|building|set\\b|prop|object|vehicle|weapon|furniture)\\b",
].join("|"), "i");

/** 这个参考图槽位代表"人"吗？
 *  meta = 作者填的 {slot, kind, name}（可能缺）。 */
function slotRepresentsPerson(meta) {
  const kind = String((meta && meta.kind) || "");
  const name = String((meta && meta.name) || "");
  // ① 名字优先：环境词命中 → 不是人（"古代卧房·夜" 不能被 kind 拽成人）
  if (name && _PLACE_NAME_RE.test(name)) return false;
  // ② 名字里有人物词 → 是人，不管 kind 写什么（修"路人甲被标成场景"）
  if (name && _PERSON_NAME_RE.test(name)) return true;
  // ③ 名字没线索 → 才信作者填的 kind
  if (kind.indexOf("角色") >= 0) return true;
  if (kind.indexOf("场景") >= 0 || kind.indexOf("道具") >= 0) return false;
  return false;   // 未知（含空占位）默认当"非人"，让景/物优先
}

/** 把候选槽位重排成"更适合当缩略图"的顺序。
 *
 *  ★★ 排序总目标（第 20 轮按用户口径修订）：
 *     1. **逐段变化的引用优先** —— 只有它们才能让各段缩略图不同；
 *        共享的角色定义块引用（每段都一样）必须排到最后，
 *        否则无论怎么排，每段首图都会是同一张。（第 19 轮结论，保留）
 *     2. 同一档内 **首选角色人物，其次是环境/场景图**（用户原话）。
 *     3. 同为角色（或同为场景）时，**按本段剧情权重降序** ——
 *        「这段的戏是谁的」由 summary / detailed_description 里
 *        <Subject K> 的提及次数决定（见 segPlotPicScores）。
 *        权重相同则保持原序 → 结果稳定可预期，不引入随机性。
 *
 *  ⚠ 第 19 轮曾按「环境/道具优先、角色最后」排，本机真实 PACK 实测的后果是
 *    **四段首图全是同一个卧房场景**：四段的 detailed_description 都写着
 *    <Picture 3>（卧房），景一优先就全段同图。用户明确要求改成角色优先，
 *    并且要「根据分段剧情分配」，所以这里把主次反转 + 引入剧情权重。
 *
 *  @param seg   本段
 *  @param nums  候选槽位号
 *  @param metas 可选：[{slot, kind, name}]，作者填的分类元数据
 *  @param perShotNums 可选：**逐段字段**里出现的槽位（第 1 档）。
 *         不传则内部用 perShotPicSlots(seg) 现算。
 *         传空数组 = 本段逐段字段一个引用都没有 → 全部落到第 2 档。 */
function orderPicsForThumb(seg, nums, metas, perShotNums) {
  const arr = [];
  (nums || []).forEach((n) => {
    const v = Number(n);
    if (v > 0 && arr.indexOf(v) < 0) arr.push(v);
  });
  if (arr.length <= 1) return arr;

  const metaOf = new Map();
  (metas || []).forEach((m) => {
    if (m && m.slot != null) metaOf.set(Number(m.slot), m);
  });
  const subjPics = segSubjectPicSlots(seg);
  const isPerson = (n) => {
    if (metaOf.has(n)) return slotRepresentsPerson(metaOf.get(n));
    return subjPics.has(n);   // 没有元数据时退回"角色定义块引用过 = 角色图"
  };
  // ★ 本段剧情权重（每段不同）—— 角色之间靠它分出「这段是谁的戏」
  const scores = segPlotPicScores(seg);

  // 第 1 档：本段**逐段字段**里真正引用到的槽（每段不同 → 天然产生差异）
  const perShot = (perShotNums && perShotNums.length)
    ? perShotNums.map(Number).filter((n) => arr.indexOf(n) >= 0)
    : perShotPicSlots(seg).filter((n) => arr.indexOf(n) >= 0);
  const inPerShot = new Set(perShot);

  const tierA = arr.filter((n) => inPerShot.has(n));   // 逐段引用到的
  const tierB = arr.filter((n) => !inPerShot.has(n));  // 只剩共享块引用的

  // 每档内部：① 角色优先（人=0 / 景=1） ② 剧情权重降序 ③ 原序兜底。
  // 显式带上原序下标，就不依赖 sort 的稳定性（老引擎 sort 不稳定）。
  const rank = (list) => {
    const at = new Map();
    list.forEach((n, i) => at.set(n, i));
    return list.slice().sort((a, b) => {
      const ka = [isPerson(a) ? 0 : 1, -(scores.get(a) || 0), at.get(a)];
      const kb = [isPerson(b) ? 0 : 1, -(scores.get(b) || 0), at.get(b)];
      for (let i = 0; i < 3; i++) { if (ka[i] !== kb[i]) return ka[i] - kb[i]; }
      return 0;
    });
  };
  return rank(tierA).concat(rank(tierB));
}

/* ★ 必须与后端 prompt_pack.py 的 _PIC_RE 同语义：
 *    后端 re.compile(r"<\s*Picture\s*(\d+)\s*>", re.I) —— 忽略大小写、尖括号内
 *    允许任意空白。前端若更严格（比如要求 <Picture 后必须有空格、且大小写敏感），
 *    就会出现"胶囊显示一切正常、后端其实根本没解析到这个引用"的鬼打墙。
 *    这里多认 Video/Audio 是前端展示用的（脚本里可能出现），后端目前只解析 Picture。 */
const TOK_RE = /<\s*(Picture|Video|Audio)\s*(\d+)\s*>/gi;

/** 点击提示词胶囊 / 时间线参考引用，让左侧参考图网格里对应槽位高亮并滚入视野。
 *  只做视觉定位，不改任何渲染数据（数据源仍是 PACK 文本）。 */
function highlightRefSlot(node, slot) {
  try {
    const card = document.querySelector('.h3d-ref[data-slot="' + slot + '"]');
    if (!card) return;
    card.classList.add("is-flash");
    try { card.scrollIntoView({ block: "nearest", behavior: "smooth" }); } catch (e) {}
    setTimeout(() => { try { card.classList.remove("is-flash"); } catch (e) {} }, 1100);
  } catch (e) { /* 找不到就算了 */ }
}

/** 构造一颗原子胶囊：<Picture N> / <Video K> / <Audio J>。
 *  slot 编号按本地 PACK 约定 = 标签里的数字（<Picture N> 即 ref_image_{N-1}）。 */
function makeTokenChip(kind, ordinal, slots, node) {
  const el = h("span", "h3d-tok");
  // ★ 只有 <Picture N> 能拿参考图槽位去校验。本包没有 Video/Audio 输入口，
  //   若一并比对，这两种 token 会被永久标记成"缺失"红框 —— 那是误报，不是故障。
  const checkable = kind === "Picture";
  const hit = checkable ? slots.find((s) => s.slot === ordinal && s.file) : null;
  if (hit) {
    const img = document.createElement("img");
    try { img.src = viewUrl(hit.file, "input"); } catch (e) {}
    img.alt = kind + " " + ordinal;
    el.appendChild(img);
  } else if (checkable) {
    el.classList.add("is-missing");   // 该槽位没关联图片：红框提示
  }
  const label = (kind === "Picture" ? "图" : kind === "Video" ? "视频" : "音频") + " " + ordinal;
  el.appendChild(document.createTextNode(label));
  el.title = "<" + kind + " " + ordinal + ">"
    + (hit ? " · " + hit.file
      : checkable ? " · 该参考槽位未关联图片"
      : " · 本包无此类型参考输入口，后端按脚本原样下发");
  el.onclick = (e) => {
    e.stopPropagation();
    if (checkable && node) highlightRefSlot(node, ordinal);
  };
  return el;
}

/** 把提示词里引用到的 <Picture N> / <Video K> / <Audio J> 渲染成胶囊（去重）。
 *
 *  ★ 原先叫 renderTokens，是「文本 + 胶囊」混合渲染，但**从未被任何地方调用**
 *    （死代码）。这里按预览条的实际需要重写：
 *      - 只出胶囊，不重复铺一遍提示词全文 —— 全文就在上面的 textarea 里，
 *        PACK 全文动辄几千字，铺进预览条只会把它挤爆、且淹没了真正要看的信息；
 *      - 同一 token 重复出现只画一次，预览条回答的是"引用了哪些槽位"而非频次；
 *      - 返回缺失槽位清单，交给调用方出警告行。
 *  @returns {{total: number, missing: number[]}} total=去重后引用数，missing=没接图的槽号 */
function renderTokenChips(host, text, node) {
  host.replaceChildren();
  const slots = refSlotImages(node);
  const seen = new Set();
  const missing = [];
  let m;
  TOK_RE.lastIndex = 0;
  while ((m = TOK_RE.exec(text))) {
    const n = Number(m[2]);
    if (!Number.isFinite(n)) continue;
    // ★ TOK_RE 带 i 标志，可能匹配出 picture / PICTURE。必须先规范化成首字母
    //   大写再往下传 —— 否则 makeTokenChip 里的 kind === "Picture" 比较失效，
    //   小写写法的胶囊既不显示缩略图、也不标缺失，整条判定静默失灵。
    const kind = m[1].charAt(0).toUpperCase() + m[1].slice(1).toLowerCase();
    const key = kind + "#" + n;
    if (seen.has(key)) continue;
    seen.add(key);
    host.appendChild(makeTokenChip(kind, n, slots, node));
    // 只有图片槽位才谈得上"接没接图"，Video/Audio 不进缺失清单（见 makeTokenChip）
    if (kind === "Picture" && !slots.some((s) => s.slot === n && s.file)) {
      missing.push(n);
    }
  }
  TOK_RE.lastIndex = 0;
  missing.sort((a, b) => a - b);
  return { total: seen.size, missing };
}

/** 所有提示词胶囊预览条的注册表。
 *
 *  参考图换图 / 断线时，已经写在提示词里的 <Picture N> 状态会变（有图↔没图），
 *  而 textarea 自身不会触发 input 事件 —— 必须有外部刷新入口。
 *  这条对应参照包 minimax_prompt_mentions.js 的 refreshTokenStates()：
 *  那边是在 contenteditable 里就地重刷 chip，这边是 textarea 真源 + 只读预览条，
 *  所以改成注册表统一重绘。
 *  （本包不照搬参照包的 contenteditable 方案：它为此带了 52KB/52 个函数处理
 *   caret 序列化、selection 映射、剪贴板钩子，属于编辑器整体替换，不是定向修。） */
const TOKEN_VIEWS = new Set();

function refreshTokenViews() {
  TOKEN_VIEWS.forEach((v) => {
    // 面板销毁后节点会脱离文档，顺手回收，避免注册表无限增长
    if (!v.host || !v.host.isConnected) { TOKEN_VIEWS.delete(v); return; }
    try { v.render(); } catch (e) { /* 一个预览条坏了别拖垮其余 */ }
  });
}

/* ---- 时间标尺自适应刻度（A2）---- */function rulerStep(totalSec, px) {
  const pxPerSec = px / Math.max(0.001, totalSec);
  const steps = [0.5, 1, 2, 5, 10, 15, 30, 60];
  for (const s of steps) if (s * pxPerSec >= 46) return s;   // 标签不挤在一起
  return steps[steps.length - 1];
}

/* 标尺刻度字。★ 2026-10-14：≥60s 不再折算成 "1m20s" —— 分钟格式让长轴的
   刻度读起来"最多到一分钟就没了"（用户原话），而且与缩略图视频的真实秒数
   对不上号。时间线总长通常只有几分钟，纯秒反而最好对账。 */
function fmtRuler(sec) {
  return (Math.round(sec * 10) / 10) + "s";
}

/* 末端总览用的分钟格式（"3m2s"）：总长度一眼可读，不对账逐格用它。 */
function fmtRulerLong(sec) {
  sec = Math.round(sec * 10) / 10;
  if (sec >= 60) {
    const m = Math.floor(sec / 60);
    const s = Math.round(sec - m * 60);
    return m + "m" + (s ? s + "s" : "");
  }
  return sec + "s";
}

/* 一段分镜的**真实时长** = 新增内容 + 锚定尾巴（第 40 轮）。
   ★ 为什么不是只看 new_seconds：H3 连续分镜里，第 N 段生成的视频是
     「上一段末尾 handoff_seconds 的重放 + 本段 new_seconds 的新内容」，
     落盘帧数就是 (new + handoff) × fps —— 段块里的缩略图 / 视频正是这么长。
     标尺要"对应下方分镜缩略图"，就得用同一个口径，否则尺子和缩略图对不齐。
   ★ 字段缺失（老 PACK / 后端没给）时退回 new_seconds，再没有就退回 1s，
     保证 flexGrow 永远是个正数，不会出现 0 宽段块。 */
function segTotalSec(seg) {
  /* ★ 优先用后端下发的 gen_seconds —— 它才是「这一段落盘的视频有多长」的
     权威值：prompt_pack._build_segment 把 gen 按 17k+5 帧与音频 40Hz 两张
     网格吸附过（chain_seconds），new_seconds 是吸附后反算的。正常情况下
     new + handoff 与它逐段相等（实测 9 段稿子两边都是 99.625s），但解析层
     一旦改网格口径，前端自己再加一遍就会和真实帧数错开 —— 标尺要「对应
     下方缩略图」，就必须和后端用同一个数。 */
  const gen = Number(seg && seg.gen_seconds) || 0;
  if (gen > 0) return gen;
  const nw = Number(seg && seg.new_seconds) || 0;
  const ho = Number(seg && seg.handoff_seconds) || 0;
  return nw + ho > 0 ? nw + ho : nw > 0 ? nw : 1;
}

/* ---- 段号选择解析（A5，与后端 _parse_run_segments 同语法："1,3,5-7"）----
   语义：run_segments 是**段号集合**（任选多段，空=全部）。
   后端 `run_from = min(run_set)`：只要勾中最小段号 ≥ N，后段都会跟着重渲
   （首尾锚定耦合，物理事实不可改）。所以这里只维护集合，起点由后端自己算。 */
function parseRunSegments(text, total) {
  const set = new Set();
  if (!text) return set;
  String(text).split(",").forEach((tok) => {
    tok = tok.trim();
    if (!tok) return;
    if (tok.indexOf("-") >= 0) {
      const parts = tok.split("-");
      let a = parseInt(parts[0], 10), b = parseInt(parts[1], 10);
      if (!isNaN(a) && !isNaN(b)) {
        if (a > b) { const t = a; a = b; b = t; }
        for (let i = a; i <= b; i++) if (i >= 1 && i <= total) set.add(i);
      }
    } else {
      const n = parseInt(tok, 10);
      if (!isNaN(n) && n >= 1 && n <= total) set.add(n);
    }
  });
  return set;
}

/* ---- @ 提及菜单（B2，轻量版：不上 contenteditable）---- */
/** 在 prompt_lines 的代理 textarea 上挂 @ 提及菜单。
 *  输入 @ 弹菜单（来自已关联图片的 refSlotImages），↑↓ 选择 / Enter 确认 / Esc 关闭；
 *  确认时把 <Picture N> 插入光标处，并 dispatchEvent("input") 回灌原生 widget
 *  （否则 ComfyUI 原生 widget 的值不会同步，Queue 时拿到旧值）。 */
function attachMentionMenu(ta, node) {
  let menu = null, items = [], cur = 0, atPos = -1;

  function close() {
    if (menu) { try { menu.remove(); } catch (e) {} menu = null; }
    items = []; cur = 0; atPos = -1;
  }

  function position() {
    if (!menu) return;
    const r = ta.getBoundingClientRect();
    const mh = menu.offsetHeight || (Math.min(items.length, 7) * 30 + 8);
    let top = r.top - mh - 6;
    if (top < 4) top = r.bottom + 6;   // 上方放不下就翻到 textarea 下方
    menu.style.top = top + "px";
    menu.style.left = (r.left + 4) + "px";
  }

  function paintCur() {
    if (!menu) return;
    menu.querySelectorAll(".h3d-mention-item").forEach((el, i) =>
      el.classList.toggle("is-cur", i === cur));
    const curEl = menu.children[cur];
    if (curEl && curEl.scrollIntoView) curEl.scrollIntoView({ block: "nearest" });
  }

  function open(at) {
    atPos = at;
    const all = refSlotImages(node);
    // ★ 只列已接图的槽位 —— 这是"引用的槽位一定存在"的第一道保证：
    //   从这里插进去的 <Picture N> 必然有图。空槽绝不进可选列表。
    const slots = all.filter((s) => s.file);
    const q = ta.value.slice(at + 1).replace(/\s+/g, "").toLowerCase();
    items = slots
      .map((s) => ({ slot: s.slot, file: s.file, img: viewUrl(s.file, "input") }))
      .filter((it) => !q || (String(it.slot) === q) || ("p" + it.slot) === q);
    cur = 0;
    menu = h("div", "h3d-mention");
    items.forEach((it, i) => {
      const row = h("div", "h3d-mention-item" + (i === 0 ? " is-cur" : ""));
      const img = document.createElement("img");
      try { img.src = it.img; } catch (e) {}
      row.appendChild(img);
      row.appendChild(document.createTextNode("<Picture " + it.slot + ">"));
      row.appendChild(h("span", "nm", it.file));
      row.onmousedown = (e) => { e.preventDefault(); choose(i); };
      menu.appendChild(row);
    });
    // ★ 空状态：以前无可选项就静默 close()，用户敲了 @ 却毫无反应，
    //   只会以为功能坏了。对齐参照包 minimax_prompt_mentions.js
    //   （mention.emptyNoUpload / mention.emptyFilter）改成明说。
    if (!items.length) {
      const empty = h("div", "h3d-mention-empty");
      empty.textContent = !all.some((s) => s.file)
        ? "还没有槽位接图 —— 先在左侧参考图区选图，再回来输入 @"
        : "没有匹配「" + q + "」的槽位";
      menu.appendChild(empty);
    }
    // 有空槽时告知一声，但**不把它们列成可选项**：列了就能选到一个不存在的
    // <Picture N>，那正好毁掉"引用一定存在"的保证。
    const blanks = all.filter((s) => !s.file).map((s) => s.slot);
    if (blanks.length) {
      menu.appendChild(h("div", "h3d-mention-empty",
        "图片" + blanks.join("、") + " 未接图，未列入可选"));
    }
    document.body.appendChild(menu);
    position();
  }

  function choose(i) {
    const it = items[i];
    if (!it) return close();
    const tag = "<Picture " + it.slot + ">";
    const v = ta.value;
    const afterAt = v.slice(atPos + 1);
    const cut = afterAt.search(/\s/);          // 第一个空白；-1 表示到结尾
    const end = cut < 0 ? afterAt.length : cut;
    ta.value = v.slice(0, atPos) + tag + v.slice(atPos + 1 + end);
    const pos = atPos + tag.length;
    try { ta.setSelectionRange(pos, pos); } catch (e) {}
    ta.dispatchEvent(new Event("input", { bubbles: true }));  // 回灌原生 widget
    close();
  }

  function onInput() {
    paintView();                       // 胶囊预览跟着输入实时刷新
    const pos = ta.selectionStart;
    if (pos == null) return;
    const before = ta.value.slice(0, pos);
    const at = before.lastIndexOf("@");
    if (at < 0 || /\s/.test(before.slice(at + 1))) { if (menu) close(); return; }
    open(at);
  }

  function onKey(e) {
    if (!menu) return;
    // ★ 菜单现在可能为"空状态"（无任何候选项），此时 items.length === 0，
    //   下面的 % items.length 会算出 NaN 让选择彻底失灵 —— 至少要能 Esc 关掉。
    if (!items.length) {
      if (e.key === "Escape" || e.key === "Enter") { e.preventDefault(); close(); }
      return;
    }
    if (e.key === "ArrowDown") { e.preventDefault(); cur = (cur + 1) % items.length; paintCur(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); cur = (cur - 1 + items.length) % items.length; paintCur(); }
    else if (e.key === "Enter") { e.preventDefault(); choose(cur); }
    else if (e.key === "Escape") { e.preventDefault(); close(); }
  }

  ta.addEventListener("input", onInput);
  ta.addEventListener("keydown", onKey);
  ta.addEventListener("blur", () => setTimeout(close, 120));  // 失焦缓关，允许点击菜单项

  /* ---- 胶囊预览条（B2 补全）：手打的 <Picture N> 到底接没接图，一眼看见 ----
   * @ 菜单只能保证"从这里插进去的一定存在"，挡不住手打一个不存在的编号；
   *  而手打错的后果最隐蔽 —— 后端不报错，H3 自己脑补一个人塞进画面。
   *  这条就是第二道保证：引用了空槽的胶囊显示红框，并在下方明说缺哪几个。
   *  没写任何 <Picture N> 时整条隐藏，不制造噪音。 */
  const view = h("div", "h3d-tokview");
  function paintView() {
    const r = renderTokenChips(view, ta.value || "", node);
    if (!r.total) { view.classList.remove("is-on"); return; }
    view.classList.add("is-on");
    view.appendChild(r.missing.length
      ? h("div", "h3d-tokwarn",
          "⚠ 图片" + r.missing.join("、") + " 还没接图 —— 后端不会报错，"
          + "H3 会自己脑补人物/场景，出来的不是你想要的那个人。")
      : h("div", "h3d-tokok",
          "引用的 " + r.total + " 个槽位都已接图。"));
  }
  TOKEN_VIEWS.add({ host: view, render: paintView });
  paintView();

  return view;   // 交给调用方插到 textarea 下面
}

/** 造一个 /view 预览 URL。
 *
 *  ★ `bust` 默认 **false** —— URL 保持稳定（同样的输入 → 同样的字符串）。
 *   以前无条件拼 `&t=Date.now()`，看起来是为了"换图后立刻看到新图"，实际
 *   代价大得多：URL 每帧都在变 → 浏览器缓存永远命中不了 → 每重建一次面板
 *   就把参考图、分段视频的字节全部重拉一遍。分段视频动辄几 MB，渲染途中
 *   每 4 秒一次心跳重建，那就是每 4 秒重下一次整排视频。
 *
 *   真正需要破缓存的只有一种情况：**同一个文件名对应的内容被换掉了**
 *   （用户在 LoadImage 上换了图、某段被重渲）。ComfyUI 的 /view 不看
 *   mtime，所以那时才需要显式 bust —— 调用方（换图 / 重渲完成路径）传
 *   true 即可，代价只落在真正变化的那一次。
 */
function viewUrl(name, type, subfolder, bust) {
  let filename = name || "";
  let sub = subfolder || "";
  if (!sub && filename.includes("/")) {
    const cut = filename.lastIndexOf("/");
    sub = filename.slice(0, cut);
    filename = filename.slice(cut + 1);
  }
  let url = `/view?filename=${encodeURIComponent(filename)}&type=${type}`;
  if (sub) url += `&subfolder=${encodeURIComponent(sub)}`;
  return bust ? url + `&t=${Date.now()}` : url;
}

function debounce(fn, ms) {
  let t = null;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

/* ---- 版块骨架：序号徽标 + 标题 + 右侧状态/按钮，点标题折叠 ---- */
function sectionHead(ix, titleText) {
  const hd = h("div", "h3d-hd");
  const badge = h("span", "h3d-ix", String(ix));
  const title = h("span", "h3d-title", titleText);
  const tag = h("span", "h3d-tag", "");
  hd.appendChild(badge);
  hd.appendChild(title);
  hd.appendChild(tag);
  hd.appendChild(h("span", "h3d-spacer"));
  return { hd, badge, title, tag };
}

let _h3dBodySeq = 0;

/** 点标题（或序号徽标）折叠这个版块。折叠后节点高度要跟着缩，所以走 refit。 */
function collapsible(node, bd, ...clickables) {
  const bodyId = "h3d-body-" + (++_h3dBodySeq);
  bd.id = bodyId;
  const fn = () => {
    const collapsed = bd.classList.toggle("collapsed");
    clickables.forEach((el) => {
      if (el) el.setAttribute("aria-expanded", collapsed ? "false" : "true");
    });
    refit(node);
  };
  const key = (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      fn();
    }
  };
  clickables.forEach((el) => {
    if (!el) return;
    el.setAttribute("role", "button");
    el.setAttribute("tabindex", "0");
    el.setAttribute("aria-controls", bodyId);
    el.setAttribute("aria-expanded", "true");
    el.onclick = fn;
    el.addEventListener("keydown", key);
  });
}

/* ---- 在整张画布上按节点类型找节点 ---- */
function findNodeByClass(cls) {
  return graphNodes().find((n) => nodeClass(n) === cls) || null;
}

function readWidget(node, name) {
  const w = node ? findWidget(node, name) : null;
  return w || null;
}

function readStr(node, name, dflt) {
  const w = readWidget(node, name);
  const v = w ? w.value : null;
  return (v == null || v === "") ? dflt : String(v);
}

function readNum(node, name, dflt) {
  const v = Number(readWidget(node, name)?.value);
  return Number.isFinite(v) ? v : dflt;
}

/**
 * 写一个 widget 的值。ComfyUI 序列化时直接读 `widget.value`，所以只改它就能
 * 生效；但 DOM 里的 <input>/<select> 不会自己跟着变，得一起刷一遍，
 * 否则用户会看到"我改了数值但框里还是旧的"。
 */
function setWidget(node, name, value) {
  const w = readWidget(node, name);
  if (!w) return false;
  const prev = w.value;
  w.value = value;
  try {
    if (w.element && w.element.value !== undefined) w.element.value = String(value);
  } catch (e) { /* 没有 DOM 元素就算了 */ }
  if (String(prev) !== String(value) && typeof w.callback === "function") {
    try { w.callback(value, app && app.canvas, node, [0, 0], null); } catch (e) { /* 回调可选 */ }
  }
  try { node.setDirtyCanvas(true, true); } catch (e) { /* 老版本没有 */ }
  return true;
}

function isFocused(el) {
  try { return document.activeElement === el; } catch (e) { return false; }
}

/** 内容变了之后把节点高度重新贴合内容：等一帧让 DOM 落位，再按
 *  node.computeSize() 对齐高度（宽度不动，那是用户拖的）。 */
function refit(node) {
  const run = () => {
    try {
      if (typeof node.computeSize !== "function") {
        node.setDirtyCanvas(true, true);
        return;
      }
      const need = node.computeSize();
      const h = Math.max(Math.ceil(need[1] || 0), 80);
      if (Math.abs((node.size[1] || 0) - h) > 1) node.setSize([node.size[0], h]);
      else node.setDirtyCanvas(true, true);
      // 内容高度变了 → 面板 DOM widget 报给布局层的高度也得跟着变，
      // 否则 Nodes 2.0 那边仍按旧高度裁切（时间线只露出一半）。
      try { if (node.__h3dRelayout) node.__h3dRelayout(); } catch (e2) { /* 还没挂上 */ }
    } catch (e) { /* 老版本没有 */ }
  };
  try { requestAnimationFrame(run); } catch (e) { setTimeout(run, 16); }
}

/** 把节点上的原生 widget 收起来（值照旧、只是不画）。
 *
 *  为什么要收：H3Director 自己有十几个原生 widget，ComfyUI 用 canvas 画它们，
 *  样式没法用 CSS 统一 —— 节点上就会同时出现"canvas 画的老控件"和"面板里的
 *  新控件"两套观感。把原生收起、在面板里用同一套 DOM 控件代理，视觉才统一。
 *  只用「布局尺寸归零 + 隐藏 DOM + 标记 hidden」几条路，**不动 w.value / w.type**，
 *  所以存盘、加载、连线都不受影响。
 *
 *  ★ Nodes 2.0（设置项 Comfy.VueNodes.Enabled）走的是另一套布局：
 *    Vue 的 DOMWidgetImpl/BaseWidget 不再问 computeSize，而是问
 *    computeLayoutSize() —— 只把 computeSize 归零的话，Vue 那边照旧给
 *    这个控件留出 minHeight（默认 50px），于是「面板控件 + 原生控件」
 *    两套同时出现，正是「重复项」的来源。
 *    所以这里两条路都堵：legacy 归零 computeSize，Nodes 2.0 归零
 *    computeLayoutSize + computedHeight。反过来关掉 Nodes 2.0 也照样成立，
 *    哪条路存在就走哪条，不存在的那条直接跳过。
 *
 *  ★★ 非 Nodes 2.0 下"堆叠乱象"（十几条极窄的原生控件行手风琴一样叠在
 *    一起）的真身：较新的 ComfyUI 前端（Comfy-Org 维护的 litegraph fork）
 *    把"是否画出来"和"是否占布局位置"拆成了两套独立判断 —— 布局那层
 *    （getLayoutWidgets）只认 widget.hidden 这个显式标志，根本不看
 *    computeSize 是不是归零。以前只归零 computeSize，这些控件在这套新
 *    布局逻辑下依然被当成"可见、要占位"的普通控件，各自留一条自己的
 *    最小原生行高——十几个这种控件挤在一起，就是截图里那种一条条极窄
 *    横线堆成的"手风琴"。补上 w.hidden = true 让新布局逻辑也认账；
 *    同时把 draw 短路成空函数兜底，不管哪个版本的前端，这个控件都不会
 *    再画出任何像素。 */
function hideWidget(node, name) {
  const w = findWidget(node, name);
  if (!w) return null;
  // ★ 不再"只应用一次就跳过"：Nodes 2.0 下 Vue 组件在自己重渲染时会把我们
  //   手动改的行内样式 / computeLayoutSize 覆盖回去（响应式框架重绘时按
  //   自己的状态重新计算 style，不知道也不关心我们手动打的补丁）——只应用
  //   一次的话，一旦被 Vue 覆盖回去就再也不会重新隐藏，节点上原生的"全局
  //   提示词 / 分镜提示词"复活，和面板里的代理控件内容重复。这里的操作全部
  //   是幂等的（重复设成同一个值无副作用），所以允许被反复调用，靠外层的
  //   定时重钉（见 mountPanels 里的 reassertHidden）来对抗 Vue 的覆盖。
  w.__h3dHidden = true;
  // ① legacy litegraph（画布画的 canvas 控件）
  //    返回 [0, 0]（不是 [0, -4]）：隐藏控件本就不占位，-4 会让 node.computeSize
  //    累加一个负值，refit 据此把 node.size[1] 算得比面板 DOM 元素（hhReport）
  //    矮，导致节点紫色背景盖不到底部（时间线/功能规划掉到画布深色上）。
  try { w.computeSize = () => [0, 0]; } catch (e) { /* 只读就算了 */ }
  try { if (w.element) w.element.style.display = "none"; } catch (e) { /* 没有 DOM */ }
  // ① .5 新版 litegraph 的布局判断只看这个标志，不看 computeSize；老版本
  //    没这个属性，多写一个也无害（不会被任何地方读到）。
  try { w.hidden = true; } catch (e) { /* 只读就算了 */ }
  // ① .6 双重保险：不管布局层认不认 hidden，画的时候直接短路成不画。
  try { w.draw = () => {}; } catch (e) { /* 只读就算了 */ }
  // ② Nodes 2.0 / Vue 节点：布局走 computeLayoutSize，返回全 0 就不占位
  try {
    if (typeof w.computeLayoutSize === "function" || w.computeLayoutSize === undefined) {
      w.computeLayoutSize = () => ({ minHeight: 0, maxHeight: 0, minWidth: 0 });
    }
    w.computedHeight = 0;
  } catch (e) { /* 只读就算了 */ }
  return w;
}

/** 面板 DOM widget 高度：legacy 走 computeSize、Nodes 2.0 走 computeLayoutSize，
 *  两者都显式给 root 真实高度（否则被压成 50px、时间线被裁）。 */
/* ★ 面板高度硬上限（px）——「加载工作流后整个界面卡死」的总闸门。
 * 背景：2026-09-15 实测，画布上 H3PromptPackParser 的面板内容塌宽时，
 *   root.scrollHeight 按「字符数 × 行高」算出 2,693,023px，节点被撑成
 *   269 万像素高；litegraph 把这个值写回 node.size 并存进工作流 JSON，
 *   于是下次一加载，画布就要为这个 269 万像素高的 DOM widget 做布局与合成，
 *   整界面直接卡住（拖不动、滚轮没反应）。
 * 策略：自然高度超过上限时钳住高度、让面板**内部滚动**，绝不让节点上天。
 *   6000 对现有面板（实测 1300~2500）有充分余量，又远在「会卡」的量级之下。 */
const H3D_PANEL_MAX_H = 6000;

function panelLayout(dom, root, node) {
  // ★ 高度必须量 scrollHeight，不能量 offsetHeight。
  //   legacy（Nodes 2.0 关掉时）litegraph 会把 DOM widget 元素的高**直接
  //   设成自己上一次算出来的尺寸**，于是「量 offsetHeight → 报给布局 → 元素
  //   被设成这个高度 → 再量」形成负反馈：面板被压到 64px，内容 1111px 全被
  //   裁掉，就是"关掉 Nodes 2.0 后节点状态异常"的真身。
  //   scrollHeight 是内容的真实高度，不受容器钳制，两种模式下都成立
  //   （实测：关 1111 / 开 1116，同一份内容）。
  // ComfyUI 给 DOM widget 元素挂了 Tailwind 的 h-full/w-full。
  // h-full = height:100% 会让 scrollHeight 永远 ≥ 容器高度，报尺寸时**只增
  // 不减** —— legacy 下节点会被一路撑到 1831px（Vue 下是 1334）。
  // 内联 height:auto 压过 class，让高度回到"由内容决定"。
  try {
    root.style.height = "auto";
    root.style.minHeight = "0px";
    root.style.maxHeight = "none";
    root.style.boxSizing = "border-box";
  } catch (e) { /* 不支持就算了 */ }
  /* ★ 宽度锚点 —— 折叠引发的"越折越高"就出在这儿：
   *   legacy 的 .dom-widget 容器宽度是**由内容量出来的**（ComfyUI 直接把
   *   style.width 写成量到的值）。平时靠时间线轨道把容器撑到满宽（1080px）；
   *   一旦折叠「8 分镜时间线」，轨道 display:none，容器就塌到剩余最宽内容
   *   的宽度（实测 1080 → 178），参考图 grid 的 auto-fill 从 5 列掉到 1 列，
   *   12 张图竖着堆 → 内容反而从 1357 涨到 2446，节点被越折越高。
   *   按节点宽钉一个 min-width，容器量到的永远是满宽，折叠不再塌。
   *   （Vue 那边容器宽度由布局给定，不会塌，设了也无害。） */
  try {
    const wrap = root.parentElement;
    if (wrap) {
      const nw = Number(node && node.size ? node.size[0] : 0) || 0;
      const want = nw > 240 ? nw - 20 : 0;
      // ★ 原实现里 wrap.__h3dMaxW 是个"只涨不跌"的棘轮：折叠版块导致容器
      //   自然塌宽时靠它兜底（防塌缩到 178px 反而把内容顶高），但代价是
      //   —— 用户把节点从宽拖窄之后，这个历史最大值永远不会跟着变小，
      //   min-width 依旧钉在旧的更宽的值上：节点本身（紫色背景）已经变窄，
      //   面板内容却还留在旧宽度，于是内容右侧露在背景外面 ——「背景不
      //   跟随」在拉窄方向上的真身。
      //   区分两种触发场景：
      //   · 节点宽度本身变了（nw 和上次记的不一样）→ 这是用户在拖边，
      //     必须以最新的 nw 为准，历史棘轮直接归零重记，不能再兜底旧值；
      //   · 节点宽度没变（nw 和上次一样）→ 是内容自己把容器量塌了（比如
      //     折叠了时间线），这时才用历史最宽值兜底，防止 auto-fill 网格
      //     因为容器变窄又把内容顶高。
      const lastNw = wrap.__h3dLastNodeW || 0;
      if (Math.abs(nw - lastNw) > 0.5) {
        wrap.__h3dMaxW = want;
        wrap.__h3dLastNodeW = nw;
      } else {
        const cur = wrap.offsetWidth || 0;
        if (cur > 240 && cur > (wrap.__h3dMaxW || 0)) wrap.__h3dMaxW = cur;
      }
      const target = Math.max(want, wrap.__h3dMaxW || 0, 240);
      if (target > 240) {
        // ComfyUI 每次都会把容器的 style.width 重写成量到的值（折叠后是
        // 178px），但它不动 min-width —— 钉住 min-width 容器才不塌。
        wrap.style.minWidth = target + "px";
        root.style.minWidth = target + "px";
      } else {
        // target 落回 0/240 以下说明连"最小可用宽度"都撑不住了（节点被
        // 拖到极窄），此时不该再留着旧的 minWidth 硬顶着，否则又是背景
        // 比内容窄的老问题——直接清掉交给 CSS 自然值。
        wrap.style.minWidth = "";
        root.style.minWidth = "";
      }
    }
  } catch (e) { /* 拿不到就算了 */ }
  // ★ 只信 scrollHeight，不要 max(scrollHeight, offsetHeight)：
  //   wrapper 上一轮被设成 H 后，父级 flex 会把 root 的 offsetHeight 反向拉到
  //   H，再 max 回去 → 每次 refit +4px 的棘轮（实测 1352 → 1356 → 1376）。
  //   scrollHeight 是内容真实高度，不受容器钳制；只有它拿不到时才退回 offset。
  // ★ 但必须再钳一道 H3D_PANEL_MAX_H：内容塌宽时 scrollHeight 会算出天文数字
  //   （实测 2,693,023），照单全收就把节点和画布一起撑死。超限时给 root 加
  //   max-height + 内部滚动 —— 内容一寸不少，只是改在面板里滚。
  try {
    const natural = Math.max(root.scrollHeight || root.offsetHeight || 0, 80);
    if (natural > H3D_PANEL_MAX_H) {
      root.style.maxHeight = H3D_PANEL_MAX_H + "px";
      root.style.overflowY = "auto";
      root.style.overflowX = "hidden";
    } else {
      root.style.maxHeight = "none";
      root.style.overflowY = "";
      root.style.overflowX = "";
    }
  } catch (e) { /* 拿不到就算了 */ }
  const hh = () => Math.min(
    Math.max(root.scrollHeight || root.offsetHeight || 0, 80), H3D_PANEL_MAX_H);
  // ComfyUI DOMWidgetImpl 在 legacy（Nodes 2.0 关）下，定位 DOM 控件时硬扣
  // (computedHeight - 4) - (2*margin - 4) = computedHeight - 2*margin —— 实测
  // margin=10，所以总扣减 = 4 + 16 = 20。computedHeight 必须多报 20 才能让
  // wrapper 等于内容自然高度 hh()，否则最后一段会露出节点底边（实测 legacy
  // "9 功能规划" 头部被截在紫底外）。★ 只影响 legacy：
  //   - computeSize = hhReport()：保证 litegraph 在 node.computeSize() 里调
  //     widget.computeSize(width) 把返回值写回 widget.computedHeight 时不会
  //     把 inflation 抹掉；
  //   - computeLayoutSize / CSS var = hh()：Vue 那边没这 20px 扣减，不能加，
  //     否则 Vue 的 wrapper 会多出 20px 空白。
  // ★ isLegacy **不能靠 class 判**：Nodes 2.0 的 DOM widget 容器同样叫
  //   "dom-widget"（前端 DomWidget.vue: class="dom-widget size-full"），
  //   用 contains("dom-widget") 会把 Vue 模式误判成 legacy，多报 20px ——
  //   而 Vue 那边没有这 20px 扣减，底边就多出一条空白。
  //   官方标志是 LiteGraph.vueNodesMode（LGraphNode._arrangeWidgets 里就是
  //   用它区分两种模式的）。拿不到时退回原来的 class 判定。
  const LG = (typeof LiteGraph !== "undefined" && LiteGraph)
    || (typeof window !== "undefined" && window.LiteGraph);
  const isVue = !!(LG && LG.vueNodesMode);
  const isLegacy = (LG && typeof LG.vueNodesMode === "boolean")
    ? !LG.vueNodesMode
    : !!root.parentElement?.classList?.contains("dom-widget");
  /* ★ Nodes 2.0「背景不跟随版块」的真身 —— 容器被 100% 高度钉死了：
   *   DomWidget.vue 的容器是 `class="dom-widget size-full"`，即 height:100%，
   *   这个 100% 是相对**父级 grid 行高**的，而行高来自 layout store 上一次
   *   记录的高度。于是形成死锁：面板内容长高 → 溢出容器 → 但容器高度是
   *   100%（旧值）不动 → 节点根元素高度不变 → useVueNodeResizeTracking 的
   *   共享 ResizeObserver 量不到变化 → layout store 不更新 → 背景停在旧高度，
   *   版块一路画到紫底外面。
   *   （对照 legacy：_arrangeWidgets 里 `if (!LiteGraph.vueNodesMode && y >
   *   bodyHeight) this.setSize(...)` —— Vue 模式下 litegraph **根本不 setSize**，
   *   背景高度只认 DOM，所以必须让 DOM 真的被撑开。）
   *   修法：容器高度回到 auto，并用 min-height 钉住内容高度。这样内容比
   *   分配到的行高更高时能把容器（进而把节点）撑开，RO 才量得到。
   *   legacy 下不动它 —— 那边容器高度由 litegraph 自己写，插手会打架。 */
  try {
    const wrapH = root.parentElement;
    if (wrapH) {
      if (isVue) {
        // ★ 只设 height:auto，不加 min-height：
        //   min-height = hh() 看起来是"保底"，实际上 hh() 包含了 textarea 的
        //   CSS min-height:260px 等所有内容元素的"最小值"，内容少时 hh() 就
        //   远超真实需要的高度 → 容器被锁在过大的最小值上 → 节点背景底部空
        //   出一大片（实测 textarea 13 行、root 实际 ~270，hh() 却算到 ~480，
        //   结果节点背景比内容高 ~220px，正是用户截图里的现象）。
        //   height:auto 本身已经能让容器由内容撑开（flex/grid item 的
        //   height:auto 会按内容算），且 ResizeObserver 会量到新高度反馈给
        //   layout store —— 上一轮担心"grid 行高不给内容撑开"是多余的，实测
        //   auto 即可。
        wrapH.style.height = "auto";
        wrapH.style.minHeight = "";
        /* align-self:start —— 不让 grid 把容器拉伸到行高，避免「显示高级
         * 输入」按钮下方出现节点背景空段（grid 行高 > 容器内容高度时容器被
         * 撑大、底部露白）。详情见坑9 沉淀。 */
        wrapH.style.alignSelf = "start";
      } else {
        wrapH.style.height = "";
        wrapH.style.minHeight = "";
        wrapH.style.alignSelf = "";
      }
    }
  } catch (e) { /* 拿不到就算了 */ }
  const hhReport = () => hh() + (isLegacy ? 20 : 0);
  // ★ 用户拖节点边缘时 litegraph 会调 dom.computeSize() 重新计算布局，
  //   但不会主动调 panelLayout。节点拉宽后 min-width 没跟上，紫底就只覆盖
  //   左半边。在这里 schedule 一次 panelLayout 异步重钉：
  //   - Promise.resolve() 让 panelLayout 在 litegraph 的写入之后跑
  //   - __layoutSync 节流：连调 100 次只刷一次
  dom.computeSize = (width) => {
    const w = Math.max(Number(width) || 0, 240);
    if (!dom.__layoutSync) {
      dom.__layoutSync = true;
      Promise.resolve().then(() => {
        dom.__layoutSync = false;
        try { panelLayout(dom, root, node); } catch (e) { /* 节点没了 */ }
      });
    }
    return [w, hhReport()];
  };
  try {
    dom.computeLayoutSize = () => {
      const v = hh();
      return { minHeight: v, maxHeight: v, minWidth: 0 };
    };
    dom.computedHeight = hhReport();
  } catch (e) { /* 老版本没有这套 */ }
  try {
    root.style.setProperty("--comfy-widget-height", hh() + "px");
    root.style.setProperty("--comfy-widget-min-height", hh() + "px");
    root.style.setProperty("--comfy-widget-max-height", hh() + "px");
  } catch (e) { /* 不支持自定义属性就算了 */ }
}

/* ---- 分辨率：复刻 comfy_extras/nodes_resolution.py 的 ResolutionSelector ---- */
const ASPECT_RATIOS = {
  "1:1 (Square)": [1, 1],
  "2:3 (Portrait Photo)": [2, 3],
  "3:2 (Photo)": [3, 2],
  "3:4 (Portrait Standard)": [3, 4],
  "4:3 (Standard)": [4, 3],
  "9:16 (Portrait Widescreen)": [9, 16],
  "16:9 (Widescreen)": [16, 9],
  "21:9 (Ultrawide)": [21, 9],
};

const DEFAULT_ASPECT = "16:9 (Widescreen)";

/** 与 ResolutionSelector.execute() 完全同一套算式，前端只是提前显示。 */
function calcResolution(aspect, megapixels, multiple) {
  const r = ASPECT_RATIOS[aspect] || ASPECT_RATIOS[DEFAULT_ASPECT];
  const m = Math.max(1, Math.round(Number(multiple) || 8));
  const scale = Math.sqrt(((Number(megapixels) || 1) * 1024 * 1024) / (r[0] * r[1]));
  return [Math.round((r[0] * scale) / m) * m, Math.round((r[1] * scale) / m) * m];
}

/** 从 PACK 的「画幅」文本猜比例："16:9 / 2K / 24fps" → "16:9 (Widescreen)"。 */
function guessAspect(text) {
  const m = /(\d{1,2})\s*[:：]\s*(\d{1,2})/.exec(String(text || ""));
  if (!m) return "";
  const want = m[1] + ":" + m[2];
  return Object.keys(ASPECT_RATIOS).find((k) => k.indexOf(want + " ") === 0) || "";
}

/* ------------------------------------------------------------------ */
/* 小马 SVG —— 用户提供的奔马剪影（dancinghorse.svg）                   */
/* ------------------------------------------------------------------ */
/* viewBox 是剪影的紧致包围框（无头 Chromium 量轮廓 + Pillow 扫 bbox：
 * x 115..907 / y 160..864，切缝 y0=604，剪影 bbox 见 PONY_LEGS 注释）。
 * 原图马头朝左，CSS 用 scaleX(-1) 翻成朝右（跟轨道前进方向一致）。
 *
 * ★ 单条 path 的整马剪影，腿和身子长在一起 —— 腿只能从剪影里「切」出来，
 *   绝不能另画直棍（位置/粗细/朝向对不上，会错位）。每条腿用一个矩形
 *   （PONY_LEGS 的 x0/x1/y0/y1）从身子掩膜挖掉，矩形必须盖过蹄子最低点
 *   （y1 给足），否则那截腿留在身子里、看着像多一块。
 * ★ 腿用**水平剪切**动（见 legShear），不用旋转 —— 绕切缝 y=y0 错切，
 *   切缝处位移恒为 0，腿和身子永远合缝，无尖刺/台阶。
 * ★ 摆动不用 CSS transform（transform-origin 各家解释不一），直接在 rAF
 *   里 setAttribute("transform", …)。 */
const PONY_VIEWBOX = "94 160 834 704";
const PONY_PATH = "M140.8 162.95936l25.76384 34.34496-2.53952-38.01088 27.0336 35.57376c155.83232-28.20096 209.77664 155.81184 209.77664 155.81184 80.97792 76.0832 202.4448 50.29888 202.4448 50.29888 100.63872-18.41152 153.31328 49.07008 153.31328 49.07008 103.03488 6.12352 107.99104 128.79872 107.99104 128.79872-1.26976 67.50208 44.15488 109.19936 44.15488 109.19936-100.61824 1.20832-117.78048-127.56992-117.78048-127.56992-8.6016-96.93184-27.01312-82.2272-27.01312-82.2272 19.68128 76.06272-77.29152 153.33376-77.29152 153.33376 3.70688 12.26752 20.93056 15.95392 20.93056 15.95392 46.57152 25.76384 19.61984 35.59424 19.61984 35.59424-15.93344 25.78432-39.30112 20.86912-39.30112 20.86912 2.43712 29.45024-29.45024 51.52768-29.45024 51.52768-18.39104 44.15488-57.61024 77.29152-57.61024 77.29152-7.35232 0-11.03872 8.6016-11.03872 8.6016 0 23.30624-30.69952 23.28576-30.69952 23.28576-20.91008 0-23.30624-6.12352-23.30624-6.12352 3.6864-30.67904 49.07008-39.23968 49.07008-39.23968 18.39104-13.49632 4.93568-17.2032 4.93568-17.2032-28.24192 7.35232-11.03872-31.90784-11.03872-31.90784 1.2288-46.592 39.2192-56.44288 39.2192-56.44288 15.93344-3.6864 17.2032-12.24704 17.2032-12.24704-24.576-20.86912-35.59424-87.1424-35.59424-87.1424-14.72512 2.43712-35.5328-13.47584-35.5328-13.47584-74.87488 39.23968-219.62752-8.6016-219.62752-8.6016 0 35.55328-18.41152 83.43552-18.41152 83.43552 8.56064 87.1424-2.4576 117.78048-2.4576 117.78048-9.8304 22.07744-11.03872 20.84864-11.03872 20.84864 18.37056 24.53504-7.3728 28.22144-7.3728 28.22144h-23.28576c-39.28064-2.47808-14.72512-22.07744-14.72512-22.07744 37.9904-24.55552 33.11616-56.4224 33.11616-56.4224-1.20832-19.61984-6.16448-110.42816-6.16448-110.42816-2.4576-39.23968-15.91296-51.54816-15.91296-51.54816-13.5168 18.41152-93.22496 26.97216-93.22496 26.97216-25.76384 45.38368 34.32448 88.33024 34.32448 88.33024 11.0592-19.64032 28.2624 3.6864 28.2624 3.6864 17.12128 35.57376 6.08256 36.80256 6.08256 36.80256-14.72512 1.20832-39.2192-20.84864-39.2192-20.84864-46.63296-9.80992-71.20896-93.26592-71.20896-93.26592-14.72512-45.40416 56.48384-56.4224 56.48384-56.4224 58.90048-22.07744 36.80256-40.48896 36.80256-40.48896-33.13664-47.84128-6.144-76.0832-6.144-76.0832 13.5168-14.72512 12.24704-42.94656 12.24704-42.94656-24.55552-52.75648-23.30624-117.76-23.30624-117.76-7.33184 26.99264-40.48896 47.84128-40.48896 47.84128s7.3728-46.61248 0 4.9152c-7.33184 51.52768-49.0496 24.51456-49.0496 24.51456-29.45024-18.39104-4.95616-63.7952-4.95616-63.7952-1.29024-50.31936 24.55552-107.95008 24.55552-107.95008l-8.54016-52.67456z";

/* 腿用水平剪切（shear）而非旋转：绕切缝 y=y0 做 x' = x + s·(y−y0)，
 * 切缝处位移恒为 0 → 腿与身子永不合缝。SVG 写法 matrix(1 0 s 1 (−s·y0) 0)，
 * s = −tan(θ)（马头朝左，往左推取负）。矩形需比腿宽且 y1 盖过蹄子最低点，
 * 否则腿边留碎边 / 蹄子被截一截留在身子里。三条腿矩形见 PONY_LEGS。 */
const PONY_LEGS = [
  { x0: 138, x1: 277, y0: 604, y1: 766, base: 0, amp:  13, phase: 0.00 }, // 抬起的前腿
  { x0: 277, x1: 348, y0: 604, y1: 850, base: 0, amp:  13, phase: 0.50 }, // 着地的前腿
  { x0: 530, x1: 742, y0: 604, y1: 872, base: 0, amp: -13, phase: 0.25 }, // 后腿
];
/* 步态周期。摆幅要按**显示尺寸**倒推：viewBox 834 宽塞进 32px，
 * 1 个单位 ≈ 0.038px —— 所以 1px 的视觉位移要 26 个单位，别按直觉给小数。
 * 13° 的剪切让蹄子横扫 ≈ tan13° × 140 ≈ 32 单位 ≈ 1.2px。 */
const PONY_GAIT_MS = 430;
/* 整体起伏：bob 上下颠（单位）、pitch 绕肚线俯仰（度） */
const PONY_BOB = 26;
const PONY_PITCH = 2.6;
const PONY_PITCH_AT = [511, 512];
/* 腿的裁剪矩形往上多留这么多单位，压住身子的切边、消掉抗锯齿细线 */
const PONY_CUT_OVERLAP = 3;
let _ponyMaskSeq = 0;

/** 建一个矩形元素（掩膜里当"白底全留 / 黑块全挖"用） */
function svgRect(NS, x, y, w, hh, fill) {
  const r = document.createElementNS(NS, "rect");
  r.setAttribute("x", x); r.setAttribute("y", y);
  r.setAttribute("width", w); r.setAttribute("height", hh);
  r.setAttribute("fill", fill);
  return r;
}

/** 一条腿的剪切矩阵：绕 y=y0 做水平错切，角度 a（度，正=朝马头方向） */
function legShear(L, a) {
  const s = -Math.tan(a * Math.PI / 180);
  return "matrix(1 0 " + s.toFixed(5) + " 1 " + (-s * L.y0).toFixed(2) + " 0)";
}

/** 建一张 userSpaceOnUse 的掩膜，画布盖住整条 viewBox 并留出剪切位移的余量。
 *  余量是必须的：腿剪切后下端会横移（13° ≈ 60 单位），掩膜画布太窄会把
 *  蹄子切掉。这里取 x 60..960 / y 140..880，包住剪影 115..907 × 160..864
 *  以及剪切后的极限位置。 */
function svgMask(NS, id) {
  const m = document.createElementNS(NS, "mask");
  m.setAttribute("id", id);
  m.setAttribute("maskUnits", "userSpaceOnUse");
  m.setAttribute("x", "60"); m.setAttribute("y", "140");
  m.setAttribute("width", "900"); m.setAttribute("height", "740");
  return m;
}

function ponySvg() {
  const NS = "http://www.w3.org/2000/svg";
  const FILL = "#afcd50";
  const wrap = h("div", "h3d-pony");
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", PONY_VIEWBOX);

  const seq = ++_ponyMaskSeq;
  const defs = document.createElementNS(NS, "defs");

  // 身子：整条剪影，把每条腿的矩形挖掉（腿的位置就空了）
  // 白底 rect 必须**和掩膜画布一样大**，否则身子会被自己掩膜的边缘切掉。
  const bodyMaskId = "h3d-body-" + seq;
  const bm = svgMask(NS, bodyMaskId);
  bm.appendChild(svgRect(NS, 60, 140, 900, 740, "#fff"));
  PONY_LEGS.forEach((L) => {
    bm.appendChild(svgRect(NS, L.x0, L.y0, L.x1 - L.x0, L.y1 - L.y0, "#000"));
  });
  defs.appendChild(bm);

  // 每条腿一张掩膜：矩形比身子那边的切口**往上多留 3 单位**，
  // 让腿压住身子的切边 —— 两条同色路径严格贴边时抗锯齿会留一条细白线，
  // 叠一点就没了。3 单位在剪切下只横移 0.7 单位，看不出来。
  const rig = PONY_LEGS.map((L, i) => {
    const rectId = "h3d-leg-" + seq + "-" + i;
    const rm = svgMask(NS, rectId);
    rm.appendChild(svgRect(NS, L.x0, L.y0 - PONY_CUT_OVERLAP,
                           L.x1 - L.x0, L.y1 - L.y0 + PONY_CUT_OVERLAP, "#fff"));
    defs.appendChild(rm);
    return { rectId };
  });
  svg.appendChild(defs);

  // bob：整体起伏的容器；腿放它里面，才会跟着身子一起颠
  const bob = document.createElementNS(NS, "g");

  const body = document.createElementNS(NS, "path");
  body.setAttribute("fill", FILL);
  body.setAttribute("d", PONY_PATH);
  body.setAttribute("mask", "url(#" + bodyMaskId + ")");
  bob.appendChild(body);

  // 腿：剪影 ∩ 矩形，整组做水平剪切。剪切不移动切缝（y=y0 处位移恒为 0）
  // → 不管腿怎么动，和身子的接缝都严丝合缝，永远不会露出缝或尖刺。
  const legs = rig.map((D, i) => {
    const g = document.createElementNS(NS, "g");
    const p = document.createElementNS(NS, "path");
    p.setAttribute("fill", FILL);
    p.setAttribute("d", PONY_PATH);
    p.setAttribute("mask", "url(#" + D.rectId + ")");
    g.appendChild(p);
    g.setAttribute("transform", legShear(PONY_LEGS[i], 0));
    bob.appendChild(g);
    return { g, i };
  });

  svg.appendChild(bob);
  wrap.appendChild(svg);
  return { wrap, svg, bob, legs };
}

/** 按时间把身子和三条腿摆到位（ms 是自起跑起的毫秒数） */
function ponyGait(pony, ms) {
  const t = (ms % PONY_GAIT_MS) / PONY_GAIT_MS;   // 0..1
  const w = t * Math.PI * 2;
  if (pony.bob) {
    pony.bob.setAttribute("transform",
      "translate(0 " + (Math.sin(w) * PONY_BOB).toFixed(1) + ") "
      + "rotate(" + (Math.sin(w + 0.7) * PONY_PITCH).toFixed(2)
      + " " + PONY_PITCH_AT[0] + " " + PONY_PITCH_AT[1] + ")");
  }
  (pony.legs || []).forEach((leg, i) => {
    const L = PONY_LEGS[i];
    if (!L) return;
    const a = L.base + L.amp * Math.sin((t + L.phase) * Math.PI * 2);
    leg.g.setAttribute("transform", legShear(L, a));
  });
}

/* ------------------------------------------------------------------ */
/* 版块：节点参数 —— 把 H3Director 原生 widget 全部代理成统一 DOM 控件。
 *  原生控件排在 DOM 面板前会把面板顶到下半截，故收起（hideWidget）后由面板
 *  代理；读写走 setWidget，值仍是原生 widget 的值，存盘/加载/连线不变。
 *  设一次就不动的两组（渲染设置/输出选项）默认折叠。                      */
/* ------------------------------------------------------------------ */
/** kind: sel=下拉 / txt=单行 / num=数字 / area=多行 / chk=勾选
 *  fold: true = 默认折叠。下列 SILENT_WIDGETS 参数不进面板（只留值），
 *  避免"面板一份 + 节点原生一份"重复；如需恢复，从 SILENT_WIDGETS 摘掉并
 *  在 fields 加回即可。 */
const PARAM_SECTIONS = [
  {
    title: "渲染设置",
    fold: true,
    note: "画质与显存策略。CRF 在 AV1 下支持 0–63（H.264 为 0–51）；选段与断点续接统一在「渲染」页操作。",
    fields: [
      { name: "crf", label: "成片质量", kind: "num",
        min: 0, max: 63, step: 1, ph: "越小越清晰" },
      { name: "stabilize", label: "亮度稳定", kind: "num",
        min: 0, max: 1, step: 0.05 },
      { name: "unload_every", label: "每 N 段卸载模型", kind: "num",
        unit: "段", min: 0, max: 99, step: 1, int: true, ph: "0 = 从不" },
      { name: "duration_is_new_content", label: "duration = 新增时长", kind: "chk" },
    ],
  },
  {
    title: "输出选项",
    fold: true,
    note: "编码格式、段缓存与参考图规格（收拢原生控件，避免面板顶部散落）。",
    fields: [
      { name: "out_codec", label: "交付编码器", kind: "sel" },
      { name: "seg_cache_codec", label: "段缓存像素", kind: "sel" },
      { name: "ref_image_size", label: "参考图尺寸", kind: "sel" },
      { name: "ref_multiview", label: "多视图拆分", kind: "sel" },
      { name: "build_timeline", label: "生成时间线", kind: "chk" },
      { name: "export_segments", label: "逐段导出 MP4", kind: "chk" },
      { name: "av1_preset", label: "AV1 速度档", kind: "txt", ph: "0-12，默认 6" },
      { name: "h264_gop", label: "关键帧间隔", kind: "txt", ph: "默认 24，0=250" },
      { name: "h264_bframes", label: "启用 B 帧（H.264）", kind: "chk" },
      { name: "ref_view_budget", label: "参考 token 预算", kind: "txt", ph: "默认 3000，0=不限" },
      { name: "ref_anchor", label: "参考锚定强度", kind: "txt", ph: "空=默认，0-0.5" },
    ],
  },
  {
    title: "提示词",
    fold: true,
    sourceOnly: true,
    note: "仅「源视频自动切分」模式使用；当前若为分镜 JSON 模式，这些参数不生效。",
    fields: [
      { name: "global_prompt", label: "全局提示词", kind: "area",
        ph: "追加到每个分镜提示词后面（整体风格 / 声音氛围）" },
      { name: "prompt_lines", label: "分镜提示词", kind: "area",
        ph: "仅「源视频自动切分」生效：一行一个镜头" },
    ],
  },
  {
    title: "分镜切分",
    fold: true,
    sourceOnly: true,
    note: "仅「源视频自动切分」模式使用（回放衔接已收口到「输出规格」统一管理，避免双控件冲突）。",
    fields: [
      { name: "source", label: "剧本来源", kind: "sel" },
      { name: "video_path", label: "源视频路径", kind: "txt", ph: "仅源视频自动切分模式使用" },
      { name: "sensitivity", label: "切点灵敏度", kind: "sel" },
      { name: "min_shot_seconds", label: "最短镜头", kind: "num",
        unit: "秒", min: 0.1, step: 0.1, grid: "chain" },
      { name: "max_shot_seconds", label: "最长镜头", kind: "num",
        unit: "秒", min: 0.1, step: 0.1, grid: "chain" },
      { name: "max_shots", label: "最多分镜", kind: "num",
        unit: "段", min: 0, step: 1, int: true, ph: "0 = 全部" },
      { name: "fallback_prompt", label: "缺省提示词", kind: "area" },
    ],
  },
];

/** 纯数据字段 + 删繁就简后收起的参数：不露出来，也不让它们把面板顶下去。
 *
 *  前半是本来就不该见的（连线进来的 JSON / PACK / 面板自己写回的分类）；
 *  后半是用户点名要删的 9 个 —— 它们在面板里有代理、节点上又有原生控件，
 *  两套并存就是「重复项」。值都还在（存盘照旧），只是不再占版面。 */
const SILENT_WIDGETS = [
  // 纯数据：由连线 / 面板自己写入，不需要人改
  "shots_json", "pack_info", "ref_classify",
  // 渲染执行状态：只由时间线命令写回，准备页不再重复代理
  "run_segments", "resume",
  // 已由「输出规格」定制面板完整代理，隐藏原生重复控件
  "width", "height", "handoff_seconds",
  // ComfyUI 核心收到 send_progress_text 后会动态追加 $$node-text-preview
  // （Vue 渲染为 WidgetTextPreview，带右上角复制图标），会叠在「分镜预览」上。
  // 本面板已有自绘状态栏与总览进度条，直接屏蔽该冗余浮层。
  "$$node-text-preview",
  // 纯内部驱动：只被 repairSegment() 用 setWidget() 直接改值，面板里没有
  // 对应的代理控件，用户也不该手填——之前漏掉了，非 Nodes 2.0 下就是「单段
  // 修复 (0=关闭)」这个原生控件裸露在节点上的来源。
  "repair_segment",
];

/** 所有该被隐藏的原生控件名 = 参数面板已经做了代理的 + 纯静默的。
 *  给 mountPanels 里的定时重钉用，对抗 Nodes 2.0 下 Vue 重渲染把隐藏
 *  样式覆盖回去的问题。 */
const ALL_HIDDEN_WIDGET_NAMES = PARAM_SECTIONS
  .flatMap((spec) => spec.fields.map((f) => f.name))
  .concat(SILENT_WIDGETS);

/* ------------------------------------------------------------------ */
/* 双时钟网格的吸附预览（v19，2026-11-28）                              */
/* ------------------------------------------------------------------ */
/* 后端把段长**向上**吸附到 39+51n 帧（17k+5 视频网格 ∩ 音频 40Hz 网格，
 * 两张钟只在 39+51n 上重合），回放衔接**向上**吸附到 17k+5（5/22/39/56…）。
 * 用户填 5.0s 实际渲 5.875s（141 帧），填 1.6s 实际锚 39 帧 —— 以前这
 * 只在渲完后的时间线/报告里才可见，输入的那一刻面板一声不吭。
 *
 * ★ 权威永远在后端（prompt_pack._build_segment / common.chain_length，
 *   两处有 16000 采样点的同源测试钉死），这里只是**只读镜像**，用于显示。
 *   前后端一旦漂移：显示会与时间线对不上，而渲染行为不受任何影响 ——
 *   这条注释和后端 common.py 的网格表就是两处必须一起改的地方。
 */
const H3_FPS = 24;
function snapUpTo(frames, base, step) {          // base + step*n，向上吸附
  frames = Math.round(frames);
  if (frames <= base) return base;
  return base + Math.ceil((frames - base) / step) * step;
}
/** 回放衔接：17k+5（guide_length_up） */
function gridHandoffFrames(seconds) {
  return snapUpTo(Math.max(1, seconds * H3_FPS), 5, 17);
}
/** 段长：39+51n（chain_length，双时钟网格） */
function gridChainFrames(seconds) {
  return snapUpTo(Math.max(39 / H3_FPS, seconds) * H3_FPS, 39, 51);
}

function buildWidgetSection(node, spec) {
  const sec = h("div", "h3d-sec");
  if (spec.sourceOnly) sec.dataset.sourceOnly = "1";
  const head = sectionHead(0, spec.title);      // 序号由 mountPanels 统一发
  const hd = head.hd, tag = head.tag;
  const btnSync = h("button", "h3d-btn", "刷新");
  hd.appendChild(btnSync);
  const bd = h("div", "h3d-bd");
  const srcWidget = findWidget(node, "source");
  const isVideoSource = srcWidget && String(srcWidget.value || "").indexOf("源视频") >= 0;
  if (spec.fold || (spec.sourceOnly && !isVideoSource)) bd.classList.add("collapsed");

  const box = h("div", "h3d-fields");
  bd.appendChild(box);
  if (spec.note) bd.appendChild(h("div", "h3d-note", spec.note));

  const ctrls = [];

  spec.fields.forEach((f) => {
    const w = findWidget(node, f.name);
    if (!w) {
      // ★ v19（2026-11-28 selfcheck P2）：以前是静默 return —— 后端 schema 改名 /
      //   删字段后，面板上这一行直接消失，无任何提示，「面板代理清单与节点
      //   schema 漂移」这个问题（SILENT_WIDGETS 注释里自己承认漏过
      //   repair_segment 一次）就永远埋在不可见处。现在大声报：
      //   console 留痕 + diag 面板计数。
      //   ★ 只对 H3Director 报：本面板同时挂到 H3PromptPackParser 上
      //   （isDirector 两个都认），而 PARAM_SECTIONS 的字段清单是按
      //   H3Director 的 schema 写的 —— PACK 节点上少字段是设计，不是漂移。
      const ownSchema = String(node.comfyClass || node.type || "") === "H3Director";
      const wired = (node.inputs || []).some((i) => i && i.name === f.name);
      if (ownSchema && !wired) {
        const msg = "面板代理字段在节点上找不到: " + f.name;
        if (typeof console !== "undefined" && console.warn) console.warn("[h3d] " + msg);
        diag.drift = (diag.drift || 0) + 1;
        diag.lastErr = msg;
      }
      return;
    }
    const row = h("div", "h3d-field");

    if (f.kind === "chk") {
      const el = document.createElement("input");
      el.type = "checkbox";
      const lab = h("label", "h3d-chk");
      lab.appendChild(el);
      lab.appendChild(document.createTextNode(f.label));
      row.appendChild(lab);
      el.checked = !!w.value;
      el.onchange = () => setWidget(node, f.name, el.checked);
      ctrls.push({ w, write: () => { el.checked = !!w.value; } });
      box.appendChild(row);
      return;
    }

    row.appendChild(h("span", "lb", f.label));
    let el;
    if (f.kind === "sel") {
      const raw = w.options && (w.options.values || w.options);
      const opts = Array.isArray(raw) ? raw : [];
      if (opts.length) {
        el = document.createElement("select");
        el.className = "h3d-in is-sel";
        opts.forEach((o) => {
          const op = document.createElement("option");
          op.value = String(o);
          op.textContent = String(o);
          el.appendChild(op);
        });
        el.value = w.value == null ? "" : String(w.value);
        el.onchange = () => setWidget(node, f.name, el.value);
      } else {
        // 拿不到选项就别做成死下拉 —— 退化成文本框，至少还改得动
        el = document.createElement("input");
        el.className = "h3d-in";
        el.type = "text";
        el.value = w.value == null ? "" : String(w.value);
        const push = () => setWidget(node, f.name, el.value);
        el.oninput = push; el.onchange = push;
      }
    } else if (f.kind === "num") {
      el = document.createElement("input");
      el.className = "h3d-in is-num";
      el.type = "number";
      if (f.min != null) el.min = String(f.min);
      if (f.max != null) el.max = String(f.max);
      el.step = String(f.step != null ? f.step : 0.1);
      if (f.ph) el.placeholder = f.ph;
      // numText：非法值（老工作流残留的布尔等）不能让数字框变成空白，见该函数注释。
      el.value = numText(w.value);
      const push = () => {
        let n = parseFloat(el.value);
        if (!isFinite(n)) return;
        // f.int：后端是 Int 控件的字段（max_shots / unload_every）。
        // 不取整的话手输 1.5 会以浮点写进 Int 控件，存盘与工作流 diff 都难看。
        if (f.int) n = Math.round(n);
        setWidget(node, f.name, n);
      };
      el.oninput = push; el.onchange = push;
    } else {
      el = document.createElement(f.kind === "area" ? "textarea" : "input");
      el.className = "h3d-in";
      if (f.kind === "area") row.classList.add("is-block");
      else el.type = "text";
      if (f.ph) el.placeholder = f.ph;
      el.value = w.value == null ? "" : String(w.value);
      const push = () => setWidget(node, f.name, el.value);
      el.oninput = push;
      el.onchange = push;
      // B2：仅为 prompt_lines 挂 @ 提及菜单（<Picture N> 是这里引用的约定）
      // B2：仅为 prompt_lines 挂 @ 提及菜单 + 胶囊预览条（<Picture N> 是这里引用的约定）
      if (f.name === "prompt_lines") el.__h3TokView = attachMentionMenu(el, node);
    }

    if (f.kind === "num" && f.unit) {
      const wrap = h("span", "h3d-numwrap");
      wrap.appendChild(el);
      wrap.appendChild(h("span", "unit", f.unit));
      row.appendChild(wrap);
    } else {
      row.appendChild(el);
      // 胶囊预览条紧跟在 textarea 下面（prompt_lines 才有）
      if (el.__h3TokView) row.appendChild(el.__h3TokView);
    }

    // v19：网格吸附提示。f.grid ∈ {"handoff" | "chain"}，见上方镜像函数
    // 注释。只挂提示，不改值 —— 吸附发生在后端，这里让它"可见"。
    if (f.kind === "num" && f.grid) {
      const hint = h("span", "h3d-gridhint");
      const upd = () => {
        const v = parseFloat(el.value);
        if (!isFinite(v) || v <= 0) { hint.textContent = ""; hint.title = ""; return; }
        const fr = f.grid === "handoff" ? gridHandoffFrames(v) : gridChainFrames(v);
        hint.textContent = "→ " + fr + " 帧";
        hint.title = "吸附到双时钟网格 " + (f.grid === "handoff" ? "17k+5" : "39+51n")
          + "：实际渲 " + fr + " 帧 ≈ " + (fr / H3_FPS).toFixed(2) + "s";
      };
      el.addEventListener("input", upd);
      el.addEventListener("change", upd);
      // write() 路径（外部改值/载入 PACK）不派发事件，挂到元素上让它捎带刷新
      el.__h3GridUpd = upd;
      upd();
      row.appendChild(hint);
    }

    ctrls.push({
      w,
      write: () => {
        const v = w.value == null ? "" : String(w.value);
        if (isFocused(el)) return;                   // 别打断正在输入的人
        if (el.value !== v) {
          el.value = v;
          // 值被外部改写（载入 PACK / 切换会话）不会触发 input 事件，得手动重画胶囊
          if (el.__h3TokView) refreshTokenViews();
        }
        // v19：网格吸附提示同步刷新（write 路径不派发事件）
        if (el.__h3GridUpd) el.__h3GridUpd();
      },
    });
    box.appendChild(row);
  });

  // 这个节点上没有任何一个字段 → 整个版块没必要存在（别留空壳）
  if (!ctrls.length) return null;

  collapsible(node, bd, head.title, head.badge);

  function render() {
    ctrls.forEach((c) => c.write());
    // 面板确实建出来了才收原生控件 —— 万一构建失败，原生还在，用户不至于没得改
    spec.fields.forEach((f) => hideWidget(node, f.name));
    tag.textContent = ctrls.length + " 项";
    tag.className = "h3d-tag";
    refit(node);
  }
  btnSync.onclick = (e) => { e.stopPropagation(); render(); };
  sec.appendChild(hd);
  sec.appendChild(bd);
  return { sec, badge: head.badge, render };
}

/* ------------------------------------------------------------------ */
/* 版块 2：剧本 PACK —— 头部 6 项 + 诊断 issues / fixes                 */
/* ------------------------------------------------------------------ */
/* 用户定版（2026-09-24 18:23）：面板**只要这 6 项** ——
 *   项目 / 模式 / 总时长 / 段数 / 画幅 / 配乐
 * 版本 / 日期 / 规则版本 / 布局 / 会话 / 参考图槽 一律**不显示**
 * （后端照样算、照样下发，只是面板不渲染 —— 想要看去 ①-C 报告）。
 *
 * 顺序与 PACK 头部块（prompt_pack.pack_text 拼写）前 6 行一致，避免
 * 「面板看到 A B D，文件里写 A B C D」这种错位。 */
function buildPackPanel(node, state) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead(0, "剧本 PACK");
  const hd = head.hd, tag = head.tag;
  tag.textContent = "未解析";
  const btn = h("button", "h3d-btn is-primary", "解析 PACK");
  hd.appendChild(btn);
  const bd = h("div", "h3d-bd");

  /* === PACK 头部 6 项，键名与后端 header 字典 1:1 === */
  const meta = h("div", "h3d-meta");
  const cells = {};
  const HEAD_ROWS = [
    ["项目", "project"],
    ["模式", "mode"],
    ["总时长", "total_duration"],
    ["段数", "segments"],
    ["画幅", "aspect"],
    ["配乐", "music"],
  ];
  HEAD_ROWS.forEach(([label, key]) => {
    const it = h("div", "h3d-item");
    it.appendChild(h("span", "k", label));
    const v = h("span", "v is-empty", "—");
    cells[key] = v;
    it.appendChild(v);
    meta.appendChild(it);
  });
  bd.appendChild(meta);

  /* ★ 用户定版（2026-09-24 18:33）：面板**只**显示 6 项头部
   （项目 / 模式 / 总时长 / 段数 / 画幅 / 配乐），issues / fixes
   诊断区一律**不渲染**。要看诊断信息去 ①-C 报告。
   issueBox / fixBox DOM 已**删除** —— 连「读不到 PACK 文本」、
   「解析失败」的兜底文字也不再显示，徽标 + console.error 即够。
   fatal 致命判定（整段正文为空）仍用于把徽标变红，避免误以为解析成功。 */

  collapsible(node, bd, head.title, head.badge);

  let parseRequest = 0;
  async function parse() {
    const req = ++parseRequest;
    const text = state.packText();
    if (!text || !text.trim()) {
      if (req !== parseRequest) return;
      // 「读不到 PACK 文本」兜底：徽标 + console.error，不写 issueBox
      // （issueBox 已被用户要求删除）。
      tag.textContent = "无 PACK";
      tag.className = "h3d-tag is-bad";
      console.warn("[H3 Director] 读不到 PACK 文本："
        + "上游 H3PromptPackParser 的 pack_text 口没接文本框，或文本框为空。");
      state.onPackFail("读不到 PACK 文本（pack_text 口没接文本框，或文本框为空）");
      refit(node);
      return;
    }
    tag.textContent = "解析中…";
    tag.className = "h3d-tag";
    try {
      // 把画布上 H3PromptPackParser 的**全部解析参数**带过去（不只是会话名）：
      //   · session_name —— 后端算会话名时「控件 > PACK 头部 Project」这个顺序
      //     必须和那个节点一致，否则面板查的会话和落盘的会话会是两个名字；
      //   · default_duration / language / auto_fix / pack_override —— 节点
      //     execute 就是按它们解析的，预览不带上就等于两边各算一套（详见
      //     h3ParseArgs 的注释）。
      const pkArgs = h3ParseArgs();
      const res = await api.fetchApi("/h3/pack_preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.assign({ text: text }, pkArgs)),
      });
      if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "网络错误"));
      const data = await res.json();
      if (req !== parseRequest) return;
      if (!data.ok) throw new Error(data.error || "解析失败");
      const head = data.header || {};

      // 只显示头部 6 项：项目 / 模式 / 总时长 / 段数 / 画幅 / 配乐。
      //   版本 / 日期 / 规则版本 / 布局 / 会话 / 参考图槽 一律不渲染
      //   （用户定版 2026-09-24 18:23，后端照样算、①-C 报告里照样能看）。
      const headerData = data.header || {};
      const writeCell = (el, raw, afterNode) => {
        if (!raw) {
          el.textContent = "—";
          el.className = "v is-empty";
          return;
        }
        el.textContent = "";
        el.className = "v";
        el.appendChild(document.createTextNode(String(raw)));
        if (afterNode) el.appendChild(afterNode);
      };

      ["project", "mode", "total_duration", "segments",
       "aspect", "music"].forEach((key) => {
        const el = cells[key];
        if (!el) return;
        let raw = key === "segments"
          ? (headerData.segments || String(data.segments.length))
          : headerData[key];
        let after = null;
        if (key === "total_duration") {
          const tn = data.total_new_seconds, tg = data.total_gen_seconds;
          if (tn != null && tg != null) {
            const sub = h("span", "sub");
            sub.textContent = "  " + tn.toFixed(1) + "s 新增 / "
                              + tg.toFixed(1) + "s 生成";
            after = sub;
          }
        }
        writeCell(el, raw, after);
      });

      // ★ 用户定版（2026-09-24 18:33）：面板只显示框中 6 项头部，
      //   issues / fixes **不在面板渲染**（要看去 ①-C 报告）。
      //   这里只保留致命判定的徽标变红提示，避免用户误以为「解析成功」其实首段
      //   是空的。判据 = 后端下发的 ``fatal``（见 h3IssueList）。
      const fatal = h3IssueList(data.issues).filter((it) => it.fatal);

      // ★ 0 段必须按失败处理（2026-09-25）：后端 ok=true 却一段都没有时，
      //   徽标若还是绿的「0 段」，用户看到的就是「剧本 PACK / 参考图 /
      //   分镜时间线」三块全空且毫无提示 —— 最常见的成因是 h3PackTextSource()
      //   认错了文本框（上游夹了纯计算节点时，容易拿到别的控件的值）。
      const nSeg = (data.segments || []).length;
      if (nSeg === 0) {
        const srcHit = h3PackTextSource();
        const srcNode = srcHit ? srcHit.node : null;
        const label = srcNode
          ? ("节点 #" + srcNode.id + " " + (srcNode.title || srcNode.type || "")
             + " 的控件「" + String((srcHit.widget && srcHit.widget.name) || "?") + "」")
          : "（没找到源节点）";
        console.warn("[H3 Director] PACK 解析出 0 段 —— 源文本长度 "
          + text.length + "，取自 " + label + "，开头 120 字符："
          + JSON.stringify(text.slice(0, 120))
          + "。若这段不是剧本，说明面板找错了文本框。");
      }
      const segBad = fatal.length > 0 || nSeg === 0;
      tag.textContent = nSeg + " 段" + (segBad ? " ⚠" : "");
      tag.className = segBad ? "h3d-tag is-bad" : "h3d-tag is-ok";
      // ★ 语言可用性必须在 onPack 之前落进 state：onPack 会触发 plan.render()，
      //   而 render() 要靠这两个标志决定「中文 ZH」标签藏不藏。
      state.hasEn = data.has_en !== false;
      state.hasZh = !!data.has_zh;
      state.onPack(data);
    } catch (err) {
      if (req !== parseRequest) return;
      const msg = (err && err.message) || String(err);
      tag.textContent = "解析失败";
      tag.className = "h3d-tag is-bad";
      // 「解析失败」兜底：徽标 + console.error，不写 issueBox。
      console.error("[H3 Director] PACK 解析失败：", err,
        "—— 面板上的段数 / 参考图引用是上一次成功解析的结果。");
      state.onPackFail("PACK 解析失败：" + msg);
      h3PackToast("error", "PACK 解析失败", msg + "；已保留上一次成功结果。");
    }
    refit(node);   // PACK 解析完，项目信息那行会变宽，节点要跟着贴合
  }
  btn.onclick = (e) => { e.stopPropagation(); parse(); };

  sec.appendChild(hd);
  sec.appendChild(bd);
  return { sec, badge: head.badge, parse };
}

/* ------------------------------------------------------------------ */
/* 版块 2：输出规格 —— 分辨率（画幅比 + 像素量）+ 时长（代理上游节点）   */
/* ------------------------------------------------------------------ */
/* 分辨率读/写 ResolutionSelector（无则直写 H3 链路设置）；时长读/写
 * PACK 解析器的 default_duration 与 H3Director 的 handoff_seconds。 */
/* ------------------------------------------------------------------ */
/* 修脸质检 —— H3FaceRefine 的开关与报告                                 */
/* ------------------------------------------------------------------ */
/* ★ 为什么这块面板要挂在 H3Director 上、却操作**另一个节点**：
 *   修脸是可选外接的（Director 的 face_refine 口接不接 H3FaceRefine 都合法），
 *   开关与阈值天然长在 H3FaceRefine 上。面板放在时间线后面，是因为
 *   「调画质」正好是这条操作链的下一站：定规格 → 看进度 → 调画质。
 *   找不到 H3FaceRefine 节点时**如实说没找到**，而不是给一个点不动的开关 ——
 *   静默失效的开关比没有开关更糟（用户会以为质检开着）。 */
function buildFaceQcPanel(node, state) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead(0, "修脸质检");
  const hd = head.hd, tag = head.tag;
  const bd = h("div", "h3d-bd");
  sec.appendChild(head.hd);
  sec.appendChild(bd);

  const faceNode = () => findNodeByClass("H3FaceRefine");

  /* 开关本体：与 .h3d-btn 同族的「压印」控件，不加 backdrop-filter
     （README 的 Liquid Glass 规则：按钮不叠玻璃，避免 glass-on-glass）。
     开态复用既有的 .is-on（与 .h3d-lang-tab 选中态同一语言），不用
     .is-primary —— 那个是「主操作」语义（解析/运行），这里是「一个状态」。 */
  const btnQc = h("button", "h3d-btn", "质检：关");
  const bdFields = h("div", "h3d-fields");
  const noteWired = h("div", "h3d-note", "");
  const report = h("div", "h3d-fqc-report", "");
  bd.appendChild(bdFields);
  bd.appendChild(report);

  const btnRow = h("div", "h3d-field");
  btnRow.appendChild(h("div", "lb", "质量自检"));
  const ctrls = h("div", "h3d-fqc-ctrls");
  ctrls.appendChild(btnQc);
  btnRow.appendChild(ctrls);
  bdFields.appendChild(btnRow);

  /* 另两枚：最大遍数 + 自适应强度。做成两枚 .h3d-btn（而不是裸 input）
     是因为数字输入在这个面板里出现频率极低，值域又只有 1..3，
     「−/＋」比输入框更少误触 —— 也省掉一处 input 焦点与面板重绘的耦合。 */
  const btnAttemptsDown = h("button", "h3d-btn", "−");
  const btnAttemptsUp = h("button", "h3d-btn", "＋");
  const attemptsVal = h("span", "h3d-fqc-num", "3");
  const rowAttempts = h("div", "h3d-field");
  rowAttempts.appendChild(h("div", "lb", "最多修几遍"));
  const ctrlsA = h("div", "h3d-fqc-ctrls");
  ctrlsA.appendChild(btnAttemptsDown);
  ctrlsA.appendChild(attemptsVal);
  ctrlsA.appendChild(btnAttemptsUp);
  rowAttempts.appendChild(ctrlsA);
  bdFields.appendChild(rowAttempts);

  const btnAdaptive = h("button", "h3d-btn", "自适应强度：开");
  const rowAdaptive = h("div", "h3d-field");
  rowAdaptive.appendChild(h("div", "lb", "按脸大小"));
  const ctrls2 = h("div", "h3d-fqc-ctrls");
  ctrls2.appendChild(btnAdaptive);
  rowAdaptive.appendChild(ctrls2);
  bdFields.appendChild(rowAdaptive);

  function qcWidget() {
    const fn = faceNode();
    return fn ? findWidget(fn, "quality_check") : null;
  }
  function adaptiveWidget() {
    const fn = faceNode();
    return fn ? findWidget(fn, "adaptive_denoise") : null;
  }
  function attemptsWidget() {
    const fn = faceNode();
    return fn ? findWidget(fn, "max_attempts") : null;
  }

  function render() {
    const fn = faceNode();
    if (!fn) {
      btnQc.textContent = "质检：未接";
      btnQc.disabled = true;
      btnQc.className = "h3d-btn";
      btnAdaptive.disabled = true;
      btnAttemptsDown.disabled = true;
      btnAttemptsUp.disabled = true;
      noteWired.textContent =
        "画布上还没有 H3FaceRefine 节点。加一个并把它的 face_refine 接到 "
        + "H3Director 的同名口，这里才能开质检。";
      noteWired.className = "h3d-note is-warn";
      tag.textContent = "未接";
      report.textContent = "";
      report.className = "h3d-fqc-report";
      return;
    }
    const w = qcWidget();
    const on = !!w && w.value === "开启";
    btnQc.disabled = false;
    btnAdaptive.disabled = false;
    btnAttemptsDown.disabled = !on;
    btnAttemptsUp.disabled = !on;
    btnQc.textContent = "质检：" + (on ? "开" : "关");
    btnQc.className = "h3d-btn" + (on ? " is-on" : "");

    const wa = adaptiveWidget();
    const ad = !wa || !!wa.value;
    btnAdaptive.textContent = "自适应强度：" + (ad ? "开" : "关");
    btnAdaptive.className = "h3d-btn" + (ad ? " is-on" : "");

    const wm = attemptsWidget();
    attemptsVal.textContent = String(wm && wm.value != null ? wm.value : 3);

    /* sigmas 口才是修脸的总开关：不接 = 整段不修。这里如实反映，
       免得用户在面板上开着质检、实际一条脸都没修。 */
    let hasSig = false;
    try { hasSig = !!upstream(fn, "sigmas"); } catch (e) { hasSig = false; }
    noteWired.className = hasSig ? "h3d-note" : "h3d-note is-warn";
    noteWired.textContent = hasSig
      ? "已接噪声表 —— 修脸生效中。"
      : "H3FaceRefine 的 sigmas 口没接 —— 修脸整体不生效（此时质检开关无意义）。";
    tag.textContent = hasSig ? (on ? "质检开" : "质检关") : "未生效";
  }

  /* 改完控件要通知 ComfyUI「这个节点脏了」，否则运行按钮可能不亮。
   * 宿主版本之间钩子位置不一致，逐一尝试、失败就算了断：
   * 控件值已经写进 widget，运行时会照新值走，只是按钮可能要点两下。 */
  function dirty() {
    const fn = faceNode();
    if (!fn) return;
    try { if (typeof fn.setDirtyCanvas === "function") { fn.setDirtyCanvas(true, true); return; } } catch (e) { /* 换下一种 */ }
    try {
      const g = app && app.graph;
      if (g && typeof g.beforeChange === "function") { g.beforeChange(); return; }
    } catch (e) { /* 没有图级钩子 */ }
  }

  btnQc.onclick = () => {
    const w = qcWidget();
    if (!w) return;
    w.value = w.value === "开启" ? "关闭" : "开启";
    dirty();
    render();
  };
  btnAdaptive.onclick = () => {
    const w = adaptiveWidget();
    if (!w) return;
    w.value = !w.value;
    dirty();
    render();
  };
  const bumpAttempts = (delta) => {
    const w = attemptsWidget();
    if (!w) return;
    let v = parseInt(w.value, 10);
    if (!isFinite(v)) v = 3;
    v = Math.min(3, Math.max(1, v + delta));
    w.value = v;
    dirty();
    render();
  };
  btnAttemptsDown.onclick = () => bumpAttempts(-1);
  btnAttemptsUp.onclick = () => bumpAttempts(1);

  /** 渲染后由 Director 的运行报告调用：把每段的质检结论摊开给人看。 */
  function setReport(text, ok) {
    if (text == null || text === "") {
      report.textContent = "";
      report.className = "h3d-fqc-report";
      return;
    }
    report.textContent = text;
    report.className = "h3d-fqc-report" + (ok === false ? " is-bad" : " is-ok");
  }

  return { sec, bd, badge: head.badge, render, setReport, node: faceNode };
}

function buildOutputPanel(node, state) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead(0, "输出规格");
  const hd = head.hd, tag = head.tag;
  const btnSync = h("button", "h3d-btn", "同步");
  hd.appendChild(btnSync);
  const bd = h("div", "h3d-bd");

  const box = h("div", "h3d-fields");
  bd.appendChild(box);

  const resRow = h("div", "h3d-field");
  const durRow = h("div", "h3d-field");
  const noteRes = h("div", "h3d-note", "");
  const noteDur = h("div", "h3d-note", "");

  const csNode = () => findNodeByClass("H3ChainSettings");
  const pkNode = () => findNodeByClass("H3PromptPackParser");
  /** 图上可能有多个 ResolutionSelector；优先取真正接到画布上的那一个。 */
  const rsNode = () => {
    const all = graphNodes().filter((n) => nodeClass(n) === "ResolutionSelector");
    if (all.length <= 1) return all[0] || null;
    const c = csNode();
    if (c) {
      const feed = all.find((r) => {
        try { return upstream(c, "width") === r; } catch (e) { return false; }
      });
      if (feed) return feed;
    }
    return all[0];
  };

  /* ★★ 导演节点自己的画布控件（2026-10-18 后端新增 width / height）。
   *
   *   为什么这一层必须存在：上游那条 ResolutionSelector → H3 链路设置 的路
   *   看着是通的，但它有两个**静默失效**的口子：
   *     · 链路设置的 width/height 一旦接了线，控件值在运行时就被连线覆盖，
   *       面板直写控件等于写进一个没人读的地方（面板显示变了、成片没变）；
   *     · 连线识别一旦在某个前端版本上失手，面板会掉进 "direct" 分支，
   *       同样写的是被连线占用的控件。
   *   导演节点自己的 width/height 不接线、后端 `_resolve_canvas` 又把它排在
   *   第一优先级，所以写这里一定进成片 —— 这才是「真控制」。
   *
   *   返回 null = 运行中的后端还没有这两个控件（旧进程），调用方回落到旧逻辑，
   *   所以这份 JS 在新旧后端下都不会炸。 */
  function dirWH() {
    const w = findWidget(node, "width");
    const hh = findWidget(node, "height");
    if (!w || !hh) return null;
    const nw = Number(w.value) || 0;
    const nh = Number(hh.value) || 0;
    return { w: nw, h: nh, owned: nw > 0 && nh > 0 };
  }

  /** 宽高 → 下拉里最接近的画幅键；对不上返回 ""（自定义）。
   *
   *  ★ 容差必须是**相对**的（2026-10-18 白盒自查）：32 对齐会把比例挤偏，
   *    16:9 在 0.4MP 下对齐成 864×480，比值 1.8 而 16:9 是 1.7778，
   *    绝对差 0.022 —— 旧的 0.02 绝对容差会把刚选过的 16:9 判成「自定义」，
   *    下拉自己跳走，用户会以为面板没记住。相对差只有 1.25%。
   *    4% 不会串档：相邻预设（4:3 与 3:2）相对差 12.5%，远大于它。 */
  function aspectOf(w, hh) {
    if (!w || !hh) return "";
    const ratio = w / hh;
    let best = "", diff = 0.04;
    Object.keys(ASPECT_RATIOS).forEach((k) => {
      const r = ASPECT_RATIOS[k];
      const want = r[0] / r[1];
      const d = Math.abs(want - ratio) / want;
      if (d < diff) { diff = d; best = k; }
    });
    return best;
  }

  /** 下拉里没有这个键时补一个临时项（自定义画幅 / 非标准比例）。 */
  function ensureOption(sel, key) {
    if (!sel || !key) return;
    if (Array.prototype.some.call(sel.options, (o) => o.value === key)) return;
    const o = document.createElement("option");
    o.value = key;
    o.textContent = key;
    sel.appendChild(o);
  }

  let mode = "";
  let selAspect = null, inMp = null, outRes = null;   // 模式 A：ResolutionSelector
  let inW = null, inH = null;                         // 模式 B：直接写画布宽高
  let inDur = null, inHand = null;                    // 时长

  /* ---- 分辨率控件：按图上有没有 ResolutionSelector 决定形态 ---- */
  /** ResolutionSelector 是否真的在驱动画布：它的 width 输出有没有接到 Chain Settings。 */
  function selectorFeedsChain(r, c) {
    if (!r || !c) return false;
    try { return upstream(c, "width") === r; } catch (e) { return false; }
  }

  function detectMode() {
    // 导演节点持有画布控件时永远走 "director"：后端 _resolve_canvas 的优先级
    // 也是「导演节点 > 源视频 > 链路设置」，面板必须与之一致，否则面板显示的
    // 是一个数、成片是另一个数。
    if (dirWH()) return "director";
    const r = rsNode(), c = csNode();
    if (!c) return r ? "selector" : "none";
    return selectorFeedsChain(r, c) ? "selector" : "direct";
  }

  function buildRes() {
    const next = detectMode();
    if (next === mode) return;
    mode = next;
    resRow.innerHTML = "";
    resRow.appendChild(h("span", "lb", "分辨率"));
    selAspect = inMp = outRes = inW = inH = null;

    if (next === "selector" || next === "director") {
      // director 与 selector 共用同一套形态（画幅下拉 + 像素量 → 结果），
      // 只是写回目标不同：director 写节点自己的 width/height。
      selAspect = document.createElement("select");
      selAspect.className = "h3d-in is-sel";
      Object.keys(ASPECT_RATIOS).forEach((k) => {
        const o = document.createElement("option");
        o.value = k;
        o.textContent = k;
        selAspect.appendChild(o);
      });
      resRow.appendChild(selAspect);

      inMp = document.createElement("input");
      inMp.type = "number";
      inMp.className = "h3d-in is-num";
      inMp.min = "0.1"; inMp.max = "16"; inMp.step = "0.1";
      inMp.title = next === "director"
        ? "目标总像素量（写进导演节点的输出宽高，32 对齐）"
        : "目标总像素量（ResolutionSelector 的 megapixels）";
      resRow.appendChild(inMp);
      resRow.appendChild(h("span", "unit", "MP"));
      resRow.appendChild(h("span", "arrow", "→"));
      outRes = h("span", "h3d-out is-mute", "— × —");
      resRow.appendChild(outRes);

      selAspect.onchange = pushRes;
      inMp.onchange = pushRes;
    } else if (next === "direct") {
      inW = document.createElement("input");
      inW.type = "number";
      inW.className = "h3d-in is-num";
      inW.min = "32"; inW.step = "32";
      resRow.appendChild(inW);
      resRow.appendChild(h("span", "unit", "×"));
      inH = document.createElement("input");
      inH.type = "number";
      inH.className = "h3d-in is-num";
      inH.min = "32"; inH.step = "32";
      resRow.appendChild(inH);
      resRow.appendChild(h("span", "unit", "px"));
      inW.onchange = pushRes;
      inH.onchange = pushRes;
    } else {
      resRow.appendChild(h("span", "h3d-out is-mute", "图上没有分辨率节点"));
    }
  }

  /* ---- 时长控件 ---- */
  (function buildDur() {
    durRow.appendChild(h("span", "lb", "时长"));
    inDur = document.createElement("input");
    inDur.type = "number";
    inDur.className = "h3d-in is-num";
    inDur.min = "0.25"; inDur.max = "15"; inDur.step = "0.25";
    inDur.title = "PACK 段标题没写时长时的缺省段长（秒）";
    durRow.appendChild(inDur);
    durRow.appendChild(h("span", "unit", "s 缺省段长"));

    inHand = document.createElement("input");
    inHand.type = "number";
    inHand.className = "h3d-in is-num";
    inHand.min = "0"; inHand.max = "4"; inHand.step = "0.125";
    inHand.title = "本段结尾回放给下一段的秒数（H3Director 的回放衔接）";
    durRow.appendChild(inHand);
    durRow.appendChild(h("span", "unit", "s 回放衔接"));

    inDur.onchange = () => {
      const p = pkNode();
      if (p) setWidget(p, "default_duration", Math.max(0.25, Number(inDur.value) || 10));
      render();
    };
    inHand.onchange = () => {
      setWidget(node, "handoff_seconds", Math.max(0, Number(inHand.value) || 0));
      render();
    };
  })();

  box.appendChild(resRow);
  box.appendChild(noteRes);
  box.appendChild(durRow);
  box.appendChild(noteDur);

  /* ---- 把面板上的值写回图上的节点 ---- */
  function pushRes() {
    const r = rsNode(), c = csNode();
    if (mode === "director") {
      const aspect = selAspect.value || "";
      // 选中的是「自定义」临时项（图上是非标准比例）—— 没有可写的算式，
      // 等用户主动挑一个标准比例。
      if (!ASPECT_RATIOS[aspect]) { render(); return; }
      const mp = Math.min(16, Math.max(0.1, Number(inMp.value) || 0.4));
      // 32 是硬要求：H3 的 VAE ÷16 后再 2×2 patchify，非 32 倍数会在采样
      // 中途崩在 patchify_video。后端 _resolve_canvas 也会再对齐一次，
      // 这里先对齐只是为了让面板显示的数就是最终落盘的那个数。
      const [w, hh] = calcResolution(aspect, mp, 32);
      setWidget(node, "width", w);
      setWidget(node, "height", hh);
      render();
      return;
    }
    if (mode === "selector" && r) {
      const aspect = selAspect.value || DEFAULT_ASPECT;
      const mp = Math.min(16, Math.max(0.1, Number(inMp.value) || 0.5));
      setWidget(r, "aspect_ratio", aspect);
      setWidget(r, "megapixels", mp);
      const [w, hh] = calcResolution(aspect, mp, readNum(r, "multiple", 8));
      // 顺手同步到 H3 链路设置：那边是连线驱动，值本来就等于算式结果，
      // 同步一下只是让节点上显示的宽高不再停留在旧数字上。
      if (c) { setWidget(c, "width", w); setWidget(c, "height", hh); }
    } else if (mode === "direct" && c) {
      const snap = (v, d) => Math.max(32, Math.round((parseInt(v, 10) || d) / 32) * 32);
      setWidget(c, "width", snap(inW.value, 960));
      setWidget(c, "height", snap(inH.value, 544));
    }
    render();
  }

  function render() {
    buildRes();
    const r = rsNode(), c = csNode(), p = pkNode();

    // ---- 分辨率 ----
    if (mode === "director") {
      /* 生效画布 = 导演节点填了就用它，否则回落到上游。
       * 这与后端 _resolve_canvas 的优先级逐条对应，面板显示的数就是成片的数。 */
      const d = dirWH();
      let w = 0, hh = 0, owned = false, src = "";
      if (d && d.owned) {
        w = d.w; hh = d.h; owned = true; src = "导演节点";
      } else if (r) {
        const [rw, rh] = calcResolution(readStr(r, "aspect_ratio", DEFAULT_ASPECT),
          readNum(r, "megapixels", 1), readNum(r, "multiple", 32));
        w = rw; hh = rh; src = "上游 ResolutionSelector";
      } else if (c) {
        w = readNum(c, "width", 0); hh = readNum(c, "height", 0);
        src = "H3 链路设置";
      }

      /* ★ 面板必须按 32 对齐后再显示（2026-10-18 白盒自查）：后端
       *   `_resolve_canvas` 会把画布就近取整到 32 的倍数，而**上游
       *   ResolutionSelector 的 multiple 可能是 8**（默认就是 8）—— 9:16 0.4MP
       *   在 multiple=8 下算出来是 432×768，432 不是 32 的倍数，后端会渲成
       *   448×768。不在这里对齐，面板就会显示一个成片永远不会出现的尺寸。
       *   原生控件里手填的非 32 值同理。 */
      const rawW = w, rawH = hh;
      if (w && hh) {
        w = Math.max(32, Math.round(w / 32) * 32);
        hh = Math.max(32, Math.round(hh / 32) * 32);
      }
      const snapped = !!(w && hh && (w !== rawW || hh !== rawH));

      const key = aspectOf(w, hh);
      const custom = (w && hh && !key) ? ("自定义 " + w + "×" + hh) : "";
      if (!isFocused(selAspect)) {
        const want = key || custom;
        if (want) { ensureOption(selAspect, want); selAspect.value = want; }
      }
      if (!isFocused(inMp) && w && hh) {
        inMp.value = (w * hh / (1024 * 1024)).toFixed(1);
      }

      outRes.textContent = (w && hh) ? (w + " × " + hh) : "— × —";
      outRes.className = (w && hh) ? "h3d-out" : "h3d-out is-mute";
      outRes.title = "画布来源：" + (src || "未解析");

      /* 与 PACK 声明的画幅对账：对不上就点一下按 PACK 对齐（和 selector 分支
       * 同一套交互）。没分歧时，owned 状态下点一下 = 清回 0（跟随上游）。 */
      const packRaw = String((state.packData?.header?.aspect) || "").trim();
      const hit = guessAspect(packRaw);
      const mismatch = !!(hit && key && hit !== key);

      let note;
      if (owned) {
        note = "画布由导演节点控制（" + w + "×" + hh + "），压过上游";
      } else {
        note = "跟随上游 " + (w && hh ? (w + "×" + hh + " · " + src) : "")
          + " —— 改比例或像素量即由导演节点接管";
      }
      let warn = false;
      if (w && hh) {
        const ratio = w / hh;
        if (ratio < 1 / 4 || ratio > 4) {
          note += " · 比例超出 H3 训练区间（1:4–4:1），构图与人体会走样";
          warn = true;
        } else if (w * hh > 768 * 1344) {
          note += " · " + (w * hh / 1048576).toFixed(2)
            + " MP 超出训练面积（约 1.03 MP），质量会走样";
          warn = true;
        }
      }
      if (mismatch) {
        note += " · PACK 声明 " + packRaw.split("/")[0].trim() + " ✗ 点此对齐";
        warn = true;
      } else if (owned) {
        note += " · 点此恢复跟随上游";
      }
      if (snapped) {
        note += " · 已按 32 对齐（" + rawW + "×" + rawH + " → " + w + "×" + hh + "）";
      }

      noteRes.textContent = note;
      noteRes.className = "h3d-note"
        + ((owned || mismatch) ? " is-link" : "")
        + (warn ? " is-warn" : "");
      noteRes.title = mismatch ? "点一下按 PACK 的画幅重算画布"
        : (owned ? "点一下把输出宽高清零 = 跟随上游" : "");
      noteRes.onclick = mismatch ? () => {
        ensureOption(selAspect, hit);
        selAspect.value = hit;
        pushRes();
      } : (owned ? () => {
        setWidget(node, "width", 0);
        setWidget(node, "height", 0);
        render();
      } : null);

      tag.textContent = (w && hh) ? (w + "×" + hh) : "";
      tag.className = "h3d-tag " + ((w && hh) ? "is-ok" : "");
    } else if (mode === "selector" && r) {
      const aspect = readStr(r, "aspect_ratio", DEFAULT_ASPECT);
      const mp = readNum(r, "megapixels", 1);
      const mul = readNum(r, "multiple", 8);
      if (!isFocused(selAspect)) selAspect.value = aspect;
      if (!isFocused(inMp)) inMp.value = String(mp);
      const [w, hh] = calcResolution(aspect, mp, mul);
      // 画布节点上残留的旧值（比如从别的工作流抄过来的尺寸）跟算式不一致时
      // 对齐一次，免得"节点上写着一个数、实际渲出来另一个数"。
      if (c) {
        if (readNum(c, "width", 0) !== w) setWidget(c, "width", w);
        if (readNum(c, "height", 0) !== hh) setWidget(c, "height", hh);
      }
      outRes.textContent = w + " × " + hh;
      outRes.className = "h3d-out";
      outRes.title = "ResolutionSelector：" + aspect + " · " + mp
        + " MP · 对齐 " + mul + "px";

      // 与 PACK 声明的画幅对账
      const packRaw = String((state.packData?.header?.aspect) || "").trim();
      const hit = guessAspect(packRaw);
      let note = "对齐 " + mul + "px · 0.1–16 MP，非标比例不提供";
      if (packRaw) {
        note = "PACK 声明 " + packRaw.split("/")[0].trim()
          + (hit ? (hit === aspect ? " ✓ 一致" : " ✗ 与当前不一致") : "")
          + " · 对齐 " + mul + "px";
      }
      noteRes.textContent = note;
      const bad = !!(hit && hit !== aspect);
      noteRes.className = "h3d-note" + (bad ? " is-warn is-link" : "");
      noteRes.onclick = bad ? () => { selAspect.value = hit; pushRes(); } : null;
      noteRes.title = bad ? "点一下按 PACK 的画幅对齐" : "";
      tag.textContent = w + "×" + hh;
      tag.className = "h3d-tag is-ok";
    } else if (mode === "direct" && c) {
      const w = readNum(c, "width", 0), hh = readNum(c, "height", 0);
      if (!isFocused(inW)) inW.value = w ? String(w) : "";
      if (!isFocused(inH)) inH.value = hh ? String(hh) : "";
      noteRes.textContent = r
        ? "画布由「H3 链路设置」自己决定（ResolutionSelector 没接到它上面）"
        : "图上没有 ResolutionSelector，直接写「H3 链路设置」的宽高（自动对齐 32）";
      noteRes.className = "h3d-note";
      tag.textContent = w && hh ? w + "×" + hh : "";
      tag.className = "h3d-tag " + (w && hh ? "is-ok" : "");
    } else {
      noteRes.textContent = "图上没有 ResolutionSelector，也没有「H3 链路设置」";
      noteRes.className = "h3d-note is-warn";
      tag.textContent = "";
      tag.className = "h3d-tag";
    }

    // ---- 时长 ----
    if (p) {
      inDur.disabled = false;
      if (!isFocused(inDur)) inDur.value = String(readNum(p, "default_duration", 10));
    } else {
      inDur.disabled = true;
      inDur.value = "";
    }
    if (!isFocused(inHand)) inHand.value = String(readNum(node, "handoff_seconds", 1.625));

    const segs = (state.packData && state.packData.segments) || [];
    if (segs.length) {
      const list = segs.map((s) => (Number(s.new_seconds) || 0).toFixed(1)).join(" / ");
      noteDur.textContent = "实际每段新增：" + list + " s —— 单段时长改 PACK 段标题的 "
        + "「10s+1.6=11.6」即可；没写才用上面的「缺省段长」";
    } else {
      noteDur.textContent = "PACK 段标题写明了时长的（如 10s+1.6=11.6）以 PACK 为准；没写才用「缺省段长」。";
    }
    noteDur.className = "h3d-note";
    state.outputInfo = { label: (outRes && outRes.textContent) || tag.textContent || "" };

    refit(node);   // 分辨率/时长行数会随模式变，节点高度跟着贴合
  }

  btnSync.onclick = (e) => { e.stopPropagation(); render(); };
  collapsible(node, bd, head.title, head.badge);

  sec.appendChild(hd);
  sec.appendChild(bd);
  return { sec, badge: head.badge, render };
}

/* ------------------------------------------------------------------ */
/* 版块 3：参考图 —— 缩略图网格，可替换 / 添加 / 移除                  */
/* ------------------------------------------------------------------ */
function buildRefPanel(node, state) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead(0, "参考图");
  const hd = head.hd, tag = head.tag;
  const btnAdd = h("button", "h3d-btn", "添加图片");
  btnAdd.title = "上传一张新图，接到下一个空着的参考图槽位";
  hd.appendChild(btnAdd);

  /* 批量改分类（第 14 轮）：进入多选模式，勾选多张后一次性应用同一分类 */
  const btnBulk = h("button", "h3d-btn", "批量改分类");
  btnBulk.title = "勾选多张参考图，一次性把它们设成同一个分类（ESC 退出）";
  btnBulk.onclick = () => { if (bulk.on) exitBulk(); else enterBulk(); };
  hd.appendChild(btnBulk);

  /* 顶部统计（第 14 轮）：挂在 tag 里 —— tag 的位置正好是标题右侧，
   * 而 tag 原本只放「需 1/2/3/4」那一坨。现在拆成两个语义明确的部分：
   *   [已接 N / 需 M]  主信息，中性灰
   *   [缺 1/2/3/4]     警示，黄底，只在真缺时出现
   * 用固定子节点 + 只改 textContent，避免每次刷新重建 DOM。
   * ⚠ 不用 insertBefore：离线测试桩的假 DOM 没实现它，会 TypeError。 */
  const statEl = h("span", "h3d-refstat");
  const statNum = h("span", "num", "0");
  const statSep = h("span", "sep", "/");
  const statNeed = h("span", "num", "0");
  statEl.appendChild(statNum);
  statEl.appendChild(statSep);
  statEl.appendChild(statNeed);
  statEl.title = "已接进画布的参考图数 / 剧本里引用的 <Picture N> 总数";
  const missEl = h("span", "miss", "");
  statEl.appendChild(missEl);
  tag.appendChild(statEl);
  // 「选已有」按钮已按用户要求移除（2026-09-16 第 11 轮）。
  // 面板头部只保留「添加图片」一个入口，换已有的图请直接改画布上的 LoadImage。
  const bd = h("div", "h3d-bd");

  const grid = h("div", "h3d-refs");
  bd.appendChild(grid);

  const noteRef = h("div", "h3d-note", "");
  bd.appendChild(noteRef);

  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.className = "h3d-file";
  bd.appendChild(fileInput);
  let _targetSlot = null;   // null = 追加到新槽；数字 = 替换该槽

  /* ---- 批量改分类（2026-09-16 第 14 轮）----
   * 场景：4 张参考图里 3 张都是角色，一张张点太累。
   * 交互：顶部「批量改分类」→ 进入多选模式（卡片浮出勾选圈、hover 工具条让位）
   *      → 勾选若干张 → 底部应用条选一个分类 → 一次性写入并退出。
   * 退出三条路：按 ESC / 点应用条右侧 × / 再点一次顶部按钮。 */
  const bulk = { on: false, sel: new Set() };

  const bulkBar = h("div", "h3d-bulkbar");
  bulkBar.style.display = "none";
  const bulkLbl = h("span", "lbl", "");
  bulkBar.appendChild(bulkLbl);
  // 四个分类胶囊：点一个 = 对选中卡片统一应用
  [["角色", "k-char"], ["环境", "k-scene"], ["道具", "k-prop"], ["自行判断", "k-other"]]
    .forEach(([label, cls]) => {
      const pill = h("div", "pill " + cls, label);
      pill.onclick = () => applyBulk(label);
      bulkBar.appendChild(pill);
    });
  const bulkCancel = h("div", "cancel", "×");
  bulkCancel.title = "退出批量模式（ESC）";
  bulkCancel.onclick = () => exitBulk();
  bulkBar.appendChild(bulkCancel);
  bd.appendChild(bulkBar);

  function KIND_OF_LABEL(lbl) {   // 面板文案 → 内部 kind 值
    return lbl === "环境" ? "场景" : lbl === "自行判断" ? "其它" : lbl;
  }

  function syncBulkBar() {
    const n = bulk.sel.size;
    bulkLbl.textContent = n ? "已选 " + n + " 张 →" : "勾选要改的参考图";
  }

  function applyBulk(label) {
    const kindVal = KIND_OF_LABEL(label);
    grid.querySelectorAll(".h3d-ref[data-slot]").forEach((card) => {
      const n = parseInt(card.dataset.slot, 10);
      if (!bulk.sel.has(n)) return;
      card.dataset.mode = kindVal;
      card.dataset.kind = kindVal;
    });
    save();
    exitBulk();
    render();
  }

  function enterBulk() {
    bulk.on = true;
    bulk.sel.clear();
    btnBulk.textContent = "完成";
    btnBulk.classList.add("is-on");
    grid.querySelectorAll(".h3d-ref[data-slot]").forEach((c) => c.classList.add("is-selecting"));
    bulkBar.style.display = "flex";
    syncBulkBar();
  }

  function exitBulk() {
    bulk.on = false;
    bulk.sel.clear();
    btnBulk.textContent = "批量改分类";
    btnBulk.classList.remove("is-on");
    grid.querySelectorAll(".h3d-ref[data-slot]").forEach((c) => {
      c.classList.remove("is-selecting");
      c.classList.remove("is-selected");
    });
    bulkBar.style.display = "none";
  }

  /* ESC 退出多选；只在批量模式下拦截，别抢 ComfyUI 自己的快捷键。
   * ⚠ 加能力判断：离线测试桩的假 DOM 没实现 addEventListener，直接调会 TypeError。
   *   真浏览器里 bd 是正常 div，行为不受影响。 */
  if (typeof bd.addEventListener === "function") {
    bd.addEventListener("keydown", (e) => {
      if (bulk.on && e.key === "Escape") { e.stopPropagation(); exitBulk(); }
    });
  }

  /* 面板里的「从已有图片里挑一张」下拉已按用户要求移除（2026-09-16 第 11 轮）。
   * 移除理由：它和画布上的 LoadImage 是**同一件事的两条路径**，而下拉这条路径
   * 改的是 refOverride/上游控件，容易和画布状态打架，正是「换图没反应」的温床。
   * 现在只剩一条路：画布上的 LoadImage 选图 → 面板自动刷新（见 mountPanels 的
   * 参考图变化统一监听）。要加新图才用面板的「添加图片」上传。 */

  collapsible(node, bd, head.title, head.badge);

  function classify() { return state.classify(); }
  function save() {
    const rows = [];
    const covered = new Set();
    grid.querySelectorAll(".h3d-ref[data-slot]").forEach((card) => {
      const slot = parseInt(card.dataset.slot, 10);
      const kind = card.dataset.kind || "";
      const name = card.dataset.name || "";
      // mode 一起存：不存的话下次 render 会退回 auto，手动指定的分类就白点了
      const mode = card.dataset.mode || "auto";
      covered.add(slot);
      rows.push({ slot, kind, name, mode });
    });
    // ★ 空槽不再渲染（见 render()），但**不能因为它这次没画出来就把以前存的
    // 分类抹掉** —— save() 是从 grid 里扫卡片的，空槽没卡片就会被静默丢弃，
    // 下次接上图分类就丢了。这里把没被覆盖到的历史行补回去。
    classify().forEach((r) => {
      if (r && Number.isFinite(r.slot) && !covered.has(r.slot)) rows.push(r);
    });
    rows.sort((a, b) => (a.slot || 0) - (b.slot || 0));
    const w = findWidget(node, "ref_classify");
    if (w) w.value = JSON.stringify(rows);
    state.onClassify(rows);
    refreshTag();
  }

  /** 把本地图片上传到 ComfyUI 的 input 目录 */
  async function uploadLocal(file) {
    const fd = new FormData();
    fd.append("image", file, file.name);
    fd.append("type", "input");
    fd.append("overwrite", "true");
    const res = await api.fetchApi("/upload/image", { method: "POST", body: fd });
    const data = await res.json();
    if (!data || !data.name) throw new Error("上传未返回文件名");
    return data.name;
  }

  /* 找第一个**可用**的参考图槽位（1 起）。
   *
   * 坑 1："输入口存在"不等于"槽位被占用" —— AutoGrow 会预生成一串空口，
   *   光看 input 存在会把 5 个空口全算成已占，然后跑去找第 6 个不存在的口。
   *   空位判定：没接线，或者接了但上游还没选图。
   * 坑 2（★ 本次修的）："输入口不存在"也不等于"槽位满了"。AutoGrow 上限是 9，
   *   但节点上**当前只建了几个口**是另一回事（本工作流存盘时只有 5 个：
   *   ref_image_0..4）。原实现遇到不存在的口就 `continue`，扫完 return 0，
   *   于是第 5 个口接满后面板直接报「9 个参考图槽位都满了，先移除一张再加」
   *   —— 实际上 9 个口连建都没建出来，永远加不到第 6/7 张。
   *   正确做法：已建的口全占满时，返回「下一个待建的口」，交给 refPush 去
   *   addInput 补齐（refPush 本来就会建口，只是从来没人给它这个机会）。 */
  function firstFreeRefSlot() {
    let built = 0;                       // 节点上已经建出来的口数
    for (let i = 0; i < 9; i++) {
      const name = "ref_images.ref_image_" + i;
      const inp = (node.inputs || []).find((x) => x.name === name);
      if (!inp) break;                   // 再往后的口都还没建，不用找了
      built = i + 1;
      let up = null;
      try { up = upstream(node, name); } catch (e) { up = null; }
      const file = up ? String(readWidget(up, "image") || "") : "";
      if (!up || !file) return i + 1;    // 已建但空着 → 优先复用，不新建
    }
    return built < 9 ? built + 1 : 0;    // 全占满 → 开一个新口；真到 9 才是满
  }

  /* 把文件名**真正写回画布上**的参考图节点。
   * 槽位是 1 起的（面板显示 P1/P2…），对应输入 ref_images.ref_image_{slot-1}。
   *   - 上游已经有节点 → 直接改它的 image 控件（LoadImage 的真身）
   *   - 上游是空的   → 现建一个 LoadImage，接到这个输入口上
   *   - 连输入口都没有 → 给节点补一个（AutoGrow 上限 9）
   * 返回 null 表示成功；否则返回一句给用户看的错误说明。
   * （以前只写 state.refOverride，那只是面板内存里的影子，
   *   渲染读的是 LoadImage 的 widget，所以"换了图没反应"。） */
  function refPush(slot, filename) {
    const inputName = "ref_images.ref_image_" + (slot - 1);
    let inp = (node.inputs || []).find((x) => x.name === inputName);

    if (!inp) {
      if (slot > 9) return "参考图最多 9 张";
      if (typeof node.addInput !== "function") {
        return "画布上没有 " + inputName + " 这个输入口";
      }
      try {
        node.addInput(inputName, "IMAGE");
      } catch (e) {
        return "补输入口失败：" + ((e && e.message) || e);
      }
      inp = (node.inputs || []).find((x) => x.name === inputName);
      if (!inp) return "补了输入口但没找到 " + inputName;
    }

    let up = null;
    try { up = upstream(node, inputName); } catch (e) { up = null; }

    if (up) {
      if (setWidget(up, "image", filename)) return null;
      return "上游是 " + (nodeClass(up) || "未知节点") + "，没有 image 控件，改不了";
    }

    const LG = (typeof LiteGraph !== "undefined" && LiteGraph)
      || (typeof window !== "undefined" && window.LiteGraph);
    if (!LG || typeof LG.createNode !== "function") {
      return "拿不到 LiteGraph，建不了 LoadImage 节点";
    }
    let ln = null;
    try { ln = LG.createNode("LoadImage"); } catch (e) { ln = null; }
    if (!ln) return "画布上没有 LoadImage 这个节点类型";

    try {
      app.graph.add(ln);
      ln.pos = [(node.pos ? node.pos[0] : 0) - 300,
                (node.pos ? node.pos[1] : 0) + 40 + (slot - 1) * 90];
      setWidget(ln, "image", filename);
      ln.connect(0, node, (node.inputs || []).indexOf(inp));
    } catch (e) {
      return "接线失败：" + ((e && e.message) || e);
    }
    return null;
  }

  let _refErr = "";

  /* 参考图「刚换过」的槽位 → 这些槽位的预览图必须绕过浏览器缓存。
 *
 * ★ 为什么需要它：viewUrl() 默认返回**稳定 URL**（不拼时间戳），这样面板
 *   重绘时才能命中缓存、不重拉字节。但同名文件被覆盖时（用户把新的
 *   kate.png 覆盖到 input 目录、或 ComfyUI 复用了同一个输出名），文件名
 *   没变、URL 就没变，浏览器会继续显示旧图 —— 用户表现为"换图没反应"，
 *   而实际渲染用的已经是新图。
 *   所以只在**真正发生过替换**的槽位上打这个标记，作用域精确到那一格；
 *   下次该槽位渲染完就清掉，不会让整排参考图永久放弃缓存。 */
  const _refFresh = new Set();
  function markRefFresh(slot) {
    _refFresh.add(Number(slot));
    // 一帧之后清掉：本次重绘用破缓存 URL，之后回到稳定 URL。
    setTimeout(() => _refFresh.delete(Number(slot)), 0);
  }

  function assign(slot, filename) {
    _refErr = refPush(slot, filename) || "";
    // 只有"写不回画布"时才退回面板内存里存着（至少缩略图能看），
    // 并在下面那行提示里说清楚 —— 免得用户以为换成功了。
    state.refOverride = state.refOverride || {};
    if (_refErr) state.refOverride[slot] = { file: filename };
    else delete state.refOverride[slot];
    markRefFresh(slot);          // 内容可能同名被覆盖 → 这一次要破缓存
    save();
    render();
  }

  btnAdd.onclick = (e) => { e.stopPropagation(); _targetSlot = null; fileInput.click(); };
  fileInput.onchange = async () => {
    const f = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    if (!f) return;
    try {
      const name = await uploadLocal(f);
      if (typeof _targetSlot === "number") {
        assign(_targetSlot, name);
      } else {
        // 复用已存在但空着的输入口，别去找第 6 个不存在的槽位
        const free = firstFreeRefSlot();
        if (!free) {
          _refErr = "9 个参考图槽位都满了，先移除一张再加";
          render();
          return;
        }
        assign(free, name);
      }
    } catch (err) {
      const msg = (err && err.message) || String(err);
      _refErr = "上传失败：" + msg;
      console.error("[H3 Director] 参考图上传失败：", err);
      h3PackToast("error", "参考图上传失败", msg);
      render();
    }
  };

  function refreshTag() {
    // 参考图这边一有变动（换图 / 断线 / 上传），提示词里手写的 <Picture N>
    // 胶囊状态就要跟着变 —— textarea 自己不会发 input 事件，这里是刷新入口。
    refreshTokenViews();
    const used = new Set((state.packData?.segments || [])
      .flatMap((s) => s.pictures || []));
    const have = new Set(refSlotImages(node).filter((s) => s.file).map((s) => s.slot));
    Object.keys(state.refOverride || {}).forEach((k) => have.add(parseInt(k, 10)));
    const missing = [...used].filter((n) => !have.has(n)).sort((a, b) => a - b);
    // ★ 剧本未知（没解析 / 解析失败）时，"需 M"是问号，不是 0 —— 把 used.size=0
    //   当成"剧本不需要参考图"会把整块统计隐藏掉，用户看到的是"没有需求"，
    //   而事实是"还不知道"。接了图却看不见"需 ?"，正是误判的起点。
    const packKnown = state.packKnown();

    /* 顶部统计（第 14 轮重设计）：
     * 旧版是「7 参考图 需 1/2/3/4」—— 数量和缺失挤成一坨，分不清哪个是哪个。
     * 现在拆成两个语义明确的东西：
     *   refStat = 「已接 N / 剧本需 M」（主信息，灰底中性）
     *   tag     = 「缺 1/2/3/4」警示条（只在真缺时出现，黄底，不抢主信息） */
    // 有剧本需求 → 正常显示；没需求但有图且剧本未知 → 也要显示（需 ?）
    statEl.style.display = (used.size || (have.size && !packKnown)) ? "" : "none";
    statNum.textContent = String(have.size);
    statSep.textContent = "/";
    statNeed.textContent = packKnown ? String(used.size) : "?";

    if (!packKnown) {
      // 未知 ≠ 已齐，也 ≠ 缺图。中性措辞，不冒充任何结论。
      missEl.className = "miss";
      missEl.textContent = state.packError ? "剧本未解析" : "待解析";
      missEl.title = state.packError
        ? (state.packError + " —— 无法判断剧本引用了哪些 <Picture N>")
        : "剧本还没解析出分镜，无法判断引用了哪些 <Picture N>。"
          + "点「剧本 PACK」里的「解析 PACK」。";
      return;
    }
    if (!used.size) { missEl.className = "miss is-ok"; missEl.textContent = ""; return; }
    if (missing.length) {
      missEl.className = "miss";
      missEl.textContent = "缺 " + missing.join("/");
      missEl.title = "剧本引用了这些 <Picture N>，但对应槽位还没接图 —— H3 会自己补出角色";
    } else {
      missEl.className = "miss is-ok";
      missEl.textContent = "已齐";
      missEl.title = "剧本引用的 <Picture N> 全部有对应参考图";
    }
  }

  const KIND_CLS = { "角色": "k-char", "场景": "k-scene",
                     "道具": "k-prop", "其它": "k-other" };
  /* 内部类名 → 面板上用户看到的叫法。"场景"在提示词里是场景，
   * 面板上叫"环境"；"其它"是兜底，用户原话叫"自行判断"。
   * ⚠ 只改徽标文案，KIND_CLS / 存盘的 kind 值一律不动 —— 后者是数据。 */
  const KIND_LABEL = { "角色": "角色", "场景": "环境",
                       "道具": "道具", "其它": "自行判断" };

  /* ---- 参考图分类「自动检测」（2026-09-16 第 11 轮）----
   * 旧实现：要一张张点卡片，循环切 角色→场景→道具→其它。纯手工、容易忘，
   * 而且换图后分类不会自己变，滞后于实际内容。
   *
   * 改成从 PACK 自己的文本里读，三级信号叠加投票，取票数最高的；都没命中就
   * 返回空（不显示分类）—— **宁可不标，也不乱标**：猜错的标签比没有标签更糟，
   * 因为它会进 ref_classify 并被后端 slot_labels 当成显示名用。
   *
   *   信号 2（主力，每次命中 1 票）：扫全部六段字段，取 <Picture N> 前后各 60 字的
   *       窗口，按下面的关键词表投票。窗口而不是全文 —— 全文会把别的图的
   *       修饰词也算进来。
   *   信号 1（仅兜底）：信号 2 一票都没投出来时，才看 <Picture N> 是否出现在
   *       subject_definitions，是就判角色。**不能反过来让信号 1 加权** ——
   *       官方 PACK 会把场景也写进这块（本机 <Picture 3> 就是卧室场景）。
   *   信号 3（兜底）：文件名关键词（有些文件名自带 scene / char 之类）。
   *
   * 手动点卡片仍然可以覆盖，覆盖值连同 mode 一起存进 ref_classify，
   * 后端 slot_labels 只看 kind 字段，不受影响。 */
  const KIND_WORDS = [
    ["角色", ["角色", "人物", "主角", "主人公", "男子", "女子", "男人", "女人",
              "少年", "老人", "女孩", "男孩", "主播", "老师", "学生", "肖像",
              "character", "person", "protagonist", "hero", "heroine", "man",
              "woman", "boy", "girl", "host", "figure", "portrait", "face"]],
    ["场景", ["场景", "背景", "环境", "房间", "卧室", "客厅", "街道", "室外", "室内",
              "城市", "森林", "办公室", "咖啡", "远景", "空镜", "全景",
              "scene", "background", "environment", "room", "bedroom", "street",
              "landscape", "city", "office", "interior", "exterior"]],
    ["道具", ["道具", "物品", "物件", "手机", "杯子", "背包", "书本", "武器",
              "手表", "特写", "产品",
              "prop", "object", "item", "phone", "cup", "bag", "book",
              "weapon", "watch", "product"]],
  ];

  /* 英文词必须按**词边界**匹配，否则 "car" 命中 "camera"、"man" 命中 "woman"。
   * 允许 s / es 复数后缀（characters / props 也能认）；中文没有词边界，走子串。
   * （这个坑和后端 prompt_pack 里 <Picture N> 的正则必须同语义是同一类问题。）
   *
   * 正则**预编译一次**：autoKind 每次 render 要对「9 个槽 × <Picture N> 每处出现 ×
   * 全部关键词」跑一遍，在循环里现造 RegExp 是白白的开销。 */
  function compileMatcher(w) {
    const lw = String(w || "").toLowerCase();
    if (!lw) return null;
    if (/^[a-z0-9]+$/.test(lw)) {
      return new RegExp("(^|[^a-z0-9])" + lw + "(s|es)?([^a-z0-9]|$)");
    }
    return lw;                       // 中文：存字符串，匹配时走 indexOf
  }
  function matchWord(m, hay) {
    if (m == null) return false;
    return typeof m === "string" ? hay.indexOf(m) >= 0 : m.test(hay);
  }
  const KIND_MATCHERS = KIND_WORDS.map(
    (pair) => [pair[0], pair[1].map(compileMatcher)]);

  /** 某个段里六个字段的文本（没有 full_fields 就退回 prompt 正文）。 */
  function segTexts(seg) {
    const ff = seg && seg.full_fields;
    if (ff && typeof ff === "object") {
      return Object.keys(ff).map((k) => String(ff[k] || ""));
    }
    return [String((seg && seg.prompt) || "")];
  }

  function autoKind(slot, file) {
    const votes = new Map();
    const bump = (kind, n) => votes.set(kind, (votes.get(kind) || 0) + n);
    const segs = (state.packData && state.packData.segments) || [];
    if (!segs.length && !file) return "";

    // 信号 2：全部字段里 <Picture N> 前后 60 字窗口投票
    segs.forEach((seg) => {
      segTexts(seg).forEach((t) => {
        if (!t) return;
        const rx = new RegExp("<\\s*Picture\\s*" + slot + "\\s*>", "gi");
        let m;
        while ((m = rx.exec(t))) {
          const win = t.slice(Math.max(0, m.index - 60),
                              m.index + m[0].length + 60).toLowerCase();
          KIND_MATCHERS.forEach((pair) => {
            pair[1].forEach((mm) => { if (matchWord(mm, win)) bump(pair[0], 1); });
          });
        }
      });
    });

    /* 信号 1：官方「主体定义」块 —— **只在上下文完全没词可依时才用**。
     *
     * ★ 这里踩过一个真实的坑：最早的实现是无条件 bump("角色", 3)，结果本机这份
     * 工作流直接翻车 —— <Picture 3> 在 subject_definitions 里写的是
     * "<Picture 3> is the bedroom set reference; the room, its props..."，
     * 它明明是**卧室场景**，却因为"出现在主体定义块"被 +3 压成了角色。
     * 官方 PACK 会把场景也写进这一块，所以**块名不是可靠的类别信号**。
     *
     * 修法：subject_definitions 只在关键词投票**一票都没有**时兜底。
     * 有票就让票说话 —— 票是从 <Picture N> 前后 60 字的真实描述里来的，更准。 */
    if (!votes.size) {
      const rxSub = new RegExp("<\\s*Picture\\s*" + slot + "\\s*>", "i");
      const inSubject = segs.some((seg) => {
        const ff = seg && seg.full_fields;
        const t = ff ? String(ff.subject_definitions || "") : "";
        return !!t && rxSub.test(t);
      });
      if (inSubject) return "角色";
    }

    let best = "", bestN = 0;
    votes.forEach((n, k) => { if (n > bestN) { bestN = n; best = k; } });
    if (best) return best;

    // 信号 3：文件名关键词兜底（剧本没提这张图时，只看名字能看出什么）
    const fn = String(file || "").toLowerCase();
    for (let i = 0; i < KIND_MATCHERS.length; i++) {
      if (KIND_MATCHERS[i][1].some((mm) => matchWord(mm, fn))) return KIND_MATCHERS[i][0];
    }
    return "";
  }

  /** 剧本里每个 <Picture N> 被多少分镜引用过。槽位编号与 N 一一对应。
   *
   *  ★ ``known`` 必须一起返回：pictures 空可能是"剧本真的没引用"，也可能是
   *    "剧本压根没解析出来"。调用方（卡片徽标 / 说明行）只有拿到 known 才能
   *    决定说「0 镜 · 未被引用」还是「? · 待解析」—— 前者是断言，后者是实情。 */
  function pictureUsage() {
    const counts = new Map();
    const needed = new Set();
    (state.packData?.segments || []).forEach((seg) => {
      (seg.pictures || []).forEach((raw) => {
        const n = Number(raw);
        if (!Number.isFinite(n)) return;
        needed.add(n);
        counts.set(n, (counts.get(n) || 0) + 1);
      });
    });
    return { counts, needed, known: state.packKnown() };
  }

  function makeCard(slot, savedRow, slotInfo, usage) {
    const ov = state.refOverride && state.refOverride[slot];
    const file = (ov && ov.file) || (slotInfo && slotInfo.file) || "";
    const count = (usage && usage.counts.get(slot)) || 0;
    const needed = !!(usage && usage.needed.has(slot));
    // ★ 剧本未知时**不能**说「未被引用」。以前 count=0 就直接打黄标
    //   「0 镜 · 未被引用：剧本里没有任何 <Picture N> 指向它」—— 那是在
    //   "不知道剧本写了什么"的前提下编出来的断言（解析失败时每次都会出现）。
    const known = !!(usage && usage.known);
    const card = h("div", "h3d-ref");
    card.dataset.slot = String(slot);
    card.dataset.kind = (savedRow && savedRow.kind) || "";
    card.dataset.name = (savedRow && savedRow.name) || "";
    if (!file) card.classList.add("is-empty");
    // ★ 剧本点名了 <Picture N> 但这槽没图：以前是静默的，H3 会自己补人。
    if (!file && needed) card.classList.add("is-missing");

    if (file) {
      const img = document.createElement("img");
      // 该槽刚被换过图 → 这一帧破缓存，保证用户立刻看到新图（见 markRefFresh）。
      img.src = viewUrl(file, "input", null, _refFresh.has(slot));
      img.onerror = () => { img.style.visibility = "hidden"; };
      card.appendChild(img);
    } else {
      card.appendChild(h("div", "ph", "∅"));
    }

    /* 状态条：左侧 4px 色边（::before），替代旧版压在脸上的文字徽标。
     * 未引用（接了图但剧本没点名）= 黄；缺图（剧本点名但没接）= 红。 */
    if (!file && needed) card.classList.add("is-missing");
    else if (file && !count && known) card.classList.add("is-unused");

    /* ---- 遮罩层 .veil（第 16 轮）：hover 时整卡压半透明灰底，数据+功能居中排列 ----
     * 第 14/15 轮把「引用次数」放右上角标、「操作按钮」放右侧竖排工具条，
     * 结果是四个角都有东西，用户要满卡找。现在全部收进一层遮罩：
     *   ① .vtop  顶部细行：左=引用次数，右=槽位号「图片N」
     *   ② .vkind 中间大字：分类（主信息，最醒目）
     *   ③ .vacts 底部横排：三枚 30px 圆钮
     * 默认 opacity:0，hover 才整体浮现 —— 「单一 hover 层」原则。 */
    const veil = h("div", "veil");

    /* ① 顶部细行：引用次数（左）+ 槽位号（右）。
     * 次数语义：有引用=次数，接了图没被引用=黄「0 镜」，缺图=红「! 缺图」。 */
    const vtop = h("div", "vtop");
    const cnt = h("span", "cnt");
    if (count) {
      cnt.textContent = count + " 镜";
      cnt.title = "被 " + count + " 个分镜引用（<Picture " + slot + ">）";
    } else if (file && known) {
      cnt.textContent = "0 镜";
      cnt.className = "cnt is-warn";
      cnt.title = "未被引用：剧本里没有任何 <Picture " + slot + "> 指向它，H3 不会把它画进画面";
    } else if (file) {
      // 剧本未知：中性问号，不下结论。
      cnt.textContent = "?";
      cnt.className = "cnt";
      cnt.title = "剧本还没解析出分镜，无法判断 <Picture " + slot
        + "> 有没有引用它。点「剧本 PACK」里的「解析 PACK」重试。";
    } else if (needed) {
      cnt.textContent = "! 缺图";
      cnt.className = "cnt is-bad";
      cnt.title = "缺图：剧本引用了 <Picture " + slot + ">，但这个槽位还没接图";
    } else {
      cnt.textContent = "—";
      cnt.title = "空槽位：既没接图，剧本也没点名";
    }
    vtop.appendChild(cnt);
    const sid = h("span", "sid", "图片" + slot);
    sid.title = "槽位序号 " + slot + " —— 提示词里用 <Picture " + slot + "> 引用它";
    vtop.appendChild(sid);
    veil.appendChild(vtop);

    /* ② 中间分类大字（内容由 paintKind 在 kind 声明之后填） */
    const vkind = h("div", "vkind");
    veil.appendChild(vkind);

    /* ③ 底部操作按钮横排：↻ 替换 / ⇄ 切分类 / × 删除。
     * ▾「从 input 已有图里挑一张」**不恢复** —— 它和画布上的 LoadImage 是同一件
     * 事的两条路径，两条路径互相打架正是「换图没反应」的根源。 */
    const vacts = h("div", "vacts");
    const rep = h("button", "vact", "↻");
    rep.type = "button";
    rep.setAttribute("aria-label", "替换参考图");
    rep.title = "替换这张参考图（上传新文件，直接写回画布上的 LoadImage）";
    rep.onclick = (e) => { e.stopPropagation(); _targetSlot = slot; fileInput.click(); };
    vacts.appendChild(rep);
    const cyc = h("button", "vact is-cycle", "⇄");
    cyc.type = "button";
    cyc.setAttribute("aria-label", "切换参考图分类");
    cyc.title = "切换分类（自动 / 角色 / 环境 / 道具 / 自行判断）";
    cyc.onclick = (e) => { e.stopPropagation(); cycleKind(); };
    vacts.appendChild(cyc);
    const del = h("button", "vact is-danger", "×");
    del.type = "button";
    del.setAttribute("aria-label", "移除参考图");
    del.title = "移除这张参考图（断开画布上的连线，不删文件）";
    del.onclick = (e) => {
      e.stopPropagation();
      // 光删 refOverride 没用 —— 得把这条连线真的断掉，渲染才不再用它
      const list = node.inputs || [];
      const idx = list.indexOf(
        list.find((x) => x.name === "ref_images.ref_image_" + (slot - 1)));
      if (idx >= 0) {
        try { node.disconnectInput(idx); } catch (err) { /* 本来就没连 */ }
      }
      if (state.refOverride) delete state.refOverride[slot];
      _refErr = "";
      save();
      render();
    };
    vacts.appendChild(del);
    veil.appendChild(vacts);

    card.appendChild(veil);

    /* 分类：默认**自动检测**，手动点过就以手动值为准。
     * mode 存进 ref_classify（"auto" / "角色" / "场景" / "道具" / "其它"），
     * kind 是解析后的显示值 —— 后端 slot_labels 只读 kind，不受影响。 */
    const MODES = ["auto", "角色", "场景", "道具", "其它"];
    /* ★ 老数据兼容：以前只有 kind 没有 mode。如果一律当成 auto，自动检测会把
     * 用户早就手工标好的分类（本机这份工作流里就有
     * {"slot":1,"kind":"角色","name":"王总（S1·男）"}）**静默覆盖掉** —— 那是要命的。
     * 所以：有 mode 用 mode；没有 mode 但 kind 非空 → 视为手工，原样保留；
     * 两者都没有（或值非法）才是 auto。想让某张卡改成自动，点它切回「自动」即可。 */
    let mode = "auto";
    if (savedRow) {
      if (MODES.indexOf(savedRow.mode) >= 0) mode = savedRow.mode;
      else if (MODES.indexOf(savedRow.kind) >= 0) mode = savedRow.kind;
    }
    const kind = mode === "auto" ? autoKind(slot, file) : mode;
    card.dataset.mode = mode;
    card.dataset.kind = kind;

    /* 分类一图两态（第 16 轮）：
     *   · 默认态 → 左下角 9px 色点（唯一的常驻徽标，颜色即分类）
     *   · hover 态 → 圆点隐去，遮罩中间浮出分类大字
     * 两个元素承载同一份数据，所以**必须走同一个 paintKind 刷**，
     * 否则点了切换只更新一个、另一个停在旧分类（第 13 轮踩到过）。
     * 手动覆盖 = 圆点外加白圈，一眼区分"系统判的 / 自己定的"。
     * ★ 必须在 kind/mode 声明之后：const 有 TDZ，放前面会抛
     *   "Cannot access 'kind' before initialization"（第 13 轮踩过）。 */
    let dot = null;

    /* 把 (mode, kind) 同时刷到圆点 + 遮罩分类大字，并触发「刚被点过」色环。
     * 初次渲染和点击切换**必须走同一个函数**。 */
    function paintKind(m, k) {
      // ① 圆点：没分类就整个隐藏（宁可不标，也不冒充一个分类）
      if (dot) {
        if (!k) { dot.style.display = "none"; }
        else {
          dot.style.display = "";
          dot.className = "dot " + (KIND_CLS[k] || "k-other") +
                          (m !== "auto" ? " is-manual" : "");
          dot.title = kindTitle(m, k);
          // 第 15 轮：把环颜色设成分类色，配合 is-just-clicked 触发脉冲
          // ⚠ 能力判断：离线测试桩的假 DOM 没实现 setProperty
          if (typeof dot.style.setProperty === "function") {
            dot.style.setProperty("--h3d-dot-ring",
              ({"k-char":"#30d158","k-prop":"#bf5af2","k-scene":"#64d2ff","k-other":"#b0b0b0"}
                [KIND_CLS[k] || "k-other"]) || "#30d158");
          }
        }
      }
      // ② 遮罩分类大字：面板文案用 KIND_LABEL（内部"场景"→显示"环境"）
      if (k) {
        vkind.className = "vkind " + (KIND_CLS[k] || "k-other");
        vkind.textContent = KIND_LABEL[k] || k;
        vkind.title = kindTitle(m, k);
      } else {
        vkind.className = "vkind is-none";
        vkind.textContent = "未分类 · 点卡片指定";
        vkind.title = kindTitle(m, k);
      }
    }

    if (file && kind) {
      dot = h("div", "dot");
      card.appendChild(dot);
    }
    paintKind(mode, kind);
    if (!file) {   // 空槽位：圆点本就不该有，遮罩里给个"未接图"提示而不是"未分类"
      vkind.className = "vkind is-none";
      vkind.textContent = needed ? "缺图 · 拖图进来" : "空槽位";
    }

    /* 「刚被点过」反馈：圆点外圈 0.5s 出现一道细色环然后收回。
     * 不靠 hover 永久保持（用户反馈：点完回头看画面，啥痕迹都没）。
     * 通过添加 is-just-clicked 类启动 CSS @keyframes，事件结束自动移除。
     * 这里用 onanimationend 而非固定 setTimeout(550) —— 不同时长自动跟上 CSS。 */
    function flashJustClicked() {
      card.classList.remove("is-just-clicked");   // 重启动画
      void card.offsetWidth;                      // 强制 reflow
      card.classList.add("is-just-clicked");
    }

    function kindTitle(m, k) {
      if (m === "auto") {
        return k
          ? "自动判定为「" + k + "」—— 点卡片可手动改（自动 / 角色 / 场景 / 道具 / 其它）"
          : "自动判定不出来（剧本没提它或关键词没命中）—— 点卡片手动指定";
      }
      return "手动指定为「" + m + "」—— 点卡片继续切换，或切回自动";
    }
    // ⚠ 加能力判断：测试桩的假 DOM 没实现 addEventListener
    if (typeof card.addEventListener === "function") {
      card.addEventListener("animationend", (e) => {
        if (e.animationName === "h3d-dot-pulse") card.classList.remove("is-just-clicked");
      });
    }

    /* caption（底部「图片N」条）已取消（第 15 轮）。
     * 理由：① 编号已挪进遮罩层右上角；② 引用次数也在遮罩顶部；
     * ③ 圆点承担分类—— caption 多写一遍只是占用缩略图底部那一块本该干净留白的区域。 */

    /* 多选勾选圈：只在批量模式显形（.is-selecting 时 CSS 才 display:flex） */
    const pick = h("div", "pick");
    card.appendChild(pick);

    /* 切分类：自动 → 角色 → 场景 → 道具 → 其它 → 自动（第 14 轮抽成函数）。
     * 两个入口共用：点卡片本体、遮罩里的 ⇄ 按钮。
     * 就地更新不重渲染，所以圆点 / 遮罩分类大字 / card.title 都要手动刷 ——
     * 走 paintKind，然后触发「刚被点过」色环脉冲动画。 */
    function cycleKind() {
      const cur = MODES.indexOf(card.dataset.mode || "auto");
      const nxt = MODES[(cur + 1) % MODES.length];
      applyKind(nxt);
    }

    /* 写入分类（批量模式和单张切换共用同一条路，避免两处逻辑发散）。 */
    function applyKind(nxt) {
      const k = nxt === "auto" ? autoKind(slot, file) : nxt;
      card.dataset.mode = nxt;
      card.dataset.kind = k;
      if (!dot && k && file) {   // 之前判不出来没建圆点，现在有了 → 补建
        dot = h("div", "dot");
        card.appendChild(dot);
      }
      paintKind(nxt, k);
      card.title = kindTitle(nxt, k);
      flashJustClicked();          // 第 15 轮：色环反馈
      save();
    }

    card.onclick = () => {
      // 批量模式：点卡片 = 勾选/取消，不再是切分类
      if (bulk.on) {
        const n = parseInt(card.dataset.slot, 10);
        if (bulk.sel.has(n)) bulk.sel.delete(n); else bulk.sel.add(n);
        card.classList.toggle("is-selected", bulk.sel.has(n));
        syncBulkBar();
        return;
      }
      cycleKind();
    };
    card.title = kindTitle(mode, kind);
    return card;
  }

  function makeAdd() {
    const tile = h("div", "h3d-ref-add");
    tile.appendChild(h("div", "plus", "+"));
    tile.appendChild(h("div", null, "添加"));
    tile.onclick = () => { _targetSlot = null; fileInput.click(); };
    return tile;
  }

  /** 参考图面板重绘。**外层只做一件事：把 renderInner 的异常接住并显式报出来。**
   *
   *  ★ 为什么必须这样（2026-09-20 第 42 轮实测）：
   *    以前 render() 第一句就是 `grid.innerHTML = ""`，然后一张张 appendChild。
   *    只要**任何一张卡片**在构造途中抛异常，grid 就永久停在空白 ——
   *    用户看到的是「参考图版块整个丢了」（4 张图明明都接好了）。
   *    而调用方 onPack 里的 catch 是空的，一个字都不报，排查时完全无迹可寻。
   *    现在：卡片先建在游离 fragment 里、建完才整体提交（要么全有要么全不动），
   *    并且把异常写成面板上的红字 + 控制台堆栈。 */
  function render() {
    try {
      renderInner();
    } catch (err) {
      console.error("[H3 Director] 参考图面板渲染失败：", err);
      noteRef.textContent = "⚠ 参考图面板渲染失败：" + ((err && err.message) || err)
        + "　—— 卡片保持上一次的样子（没有丢），详细堆栈见浏览器控制台。";
      noteRef.className = "h3d-note is-warn is-fatal";
    }
  }

  function renderInner() {
    const slots = refSlotImages(node);
    const saved = classify();
    /* ★ 空槽不再占位（2026-09-16 第 11 轮）。
     * 旧逻辑是把所有**已建出来的输入口**都塞进 list，于是没接图的 ref_image_4..8
     * 会渲染成一排「∅」占位卡片（用户截图里 图片5/6/7 那一排）。
     * 现在只画**真的有图**的槽：接了图的 slot + refOverride 里带 file 的兜底。
     * 注意别改成「只画 needed 的」：接了图但剧本没引用（未引用徽标）也是要看到的，
     * 那正是「换图没反应」的诊断信息。
     * 缺图告警不会因此丢失 —— 下面 noteRef 仍然会列出 <Picture N> 没接图。 */
    const list = [];
    const seen = new Set();
    slots.forEach((s) => {
      if (!s || !s.file || seen.has(s.slot)) return;
      seen.add(s.slot);
      list.push(s.slot);
    });
    Object.keys(state.refOverride || {}).forEach((k) => {
      const n = parseInt(k, 10);
      const ov = state.refOverride[n];
      if (!Number.isFinite(n) || !ov || !ov.file || seen.has(n)) return;
      seen.add(n);
      list.push(n);
    });
    list.sort((a, b) => a - b);

    const usage = pictureUsage();
    /* ★ 原子提交：整批卡片先建在**游离 fragment** 里，全部建完才一次性换上去。
     *   以前是 `grid.innerHTML = ""` 之后逐个 appendChild —— 中途抛异常就只剩
     *   空白网格（"参考图版块丢了"）。现在失败时旧卡片原样保留，信息不丢。 */
    const frag = document.createDocumentFragment();
    list.forEach((slot) => {
      const info = slots.find((s) => s.slot === slot) || null;
      const row = saved.find((r) => r.slot === slot) || {};
      frag.appendChild(makeCard(slot, row, info, usage));
    });
    frag.appendChild(makeAdd());
    grid.replaceChildren(frag);      // ← 只有走到这里，界面才真的换新
    refreshTag();
    // 把"到底有没有接进画布"说清楚 —— 这一步以前是静默的
    if (_refErr) {
      noteRef.textContent = "⚠ " + _refErr + " —— 图已上传，但没接进画布，渲染不会用它";
      noteRef.className = "h3d-note is-warn";
    } else {
      const slotsNow = refSlotImages(node);
      const n = slotsNow.filter((s) => s.file).length;
      const usage = pictureUsage();
      // ★ 剧本是否**已知**。packData 为 null（还没解析 / 解析失败）或解出来是
      //   空的时候，needed 必然是空集 —— 但那是"我们不知道"，不是"剧本没写"。
      //   以前不区分，于是每次解析失败/首屏还没解析完，参考图面板都会打出
      //   「⚠ 槽 1/2/3/4 接了图但剧本没引用 —— H3 不会把它画进画面」，
      //   把用户引到"剧本坏了"的错误方向（实测截图原文）。
      const packKnown = state.packKnown();
      // 双向对账，和后端 ref_images.reconcile 说同一件事：
      // 剧本点名了却没图 → H3 自己补人；接了图剧本没提 → H3 不会画它。
      const missing = [...usage.needed].filter(
        (s) => !slotsNow.some((x) => x.slot === s && x.file)).sort((a, b) => a - b);
      const unused = slotsNow.filter((s) => s.file && !usage.needed.has(s.slot))
        .map((s) => s.slot);
      const notes = [];
      if (n) notes.push("已接入画布 " + n + " 张 · 换图直接写回上游 LoadImage");
      if (missing.length) {
        notes.push("⚠ 剧本引用了 <Picture " + missing.join("/")
          + ">，对应槽位没接图 —— H3 会自己补出角色");
      }
      if (unused.length) {
        if (packKnown) {
          notes.push("⚠ 槽 " + unused.join("/")
            + " 接了图但剧本没引用 —— H3 不会把它画进画面");
        } else {
          // 措辞必须中性：这是"没解析出来"，不是"剧本没引用"。
          // packError 本身就是一句完整的话（"PACK 解析失败：…" / "读不到 PACK 文本…"），
          // 直接接上，别再套一层括号 —— 套了会变成「PACK 解析失败（PACK 解析失败：x）」。
          notes.push("槽 " + unused.join("/") + " 接了图 —— "
            + (state.packError || "剧本还没解析出分镜")
            + "，暂时无法确认有没有被 <Picture N> 引用。"
            + "点「剧本 PACK」里的「解析 PACK」重试。");
        }
      }
      if (!notes.length) {
        notes.push("还没接参考图。「添加图片」= 上传新文件；"
          + "要换已有的图，改画布上 LoadImage 的 image 控件，面板会自动跟上。");
      }
      noteRef.textContent = notes.join("　");
      // ★ 黄底告警只在**真的**发现问题时给：unused 但剧本未知不算问题，
      //   给黄底就等于把"读不到剧本"渲染成"剧本有毛病"，还是误导。
      noteRef.className = "h3d-note"
        + ((missing.length || (unused.length && packKnown)) ? " is-warn" : "");
    }
    refit(node);   // 参考图增删会改变行数，节点高度跟着贴合
  }

  /* 参考图变化监听**不在这里**做了 —— 提到 mountPanels() 统一调度。
   * 原因：分镜时间线的缩略图也吃 refSlotImages()，只在参考图面板里监听的话，
   * 会出现「参考图卡片换了、时间线缩略图还是旧的」这种半新半旧。
   * 见 mountPanels 里的「参考图变化统一监听」。 */

  sec.appendChild(hd);
  sec.appendChild(bd);
  return { sec, badge: head.badge, render };
}

/* ------------------------------------------------------------------ */
/* 版块 4：分镜时间线 —— 实线已渲/虚线未渲，小马单向奔过并留下蹄印     */
/* ------------------------------------------------------------------ */
function buildTimelinePanel(node, state) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead(0, "分镜时间线");
  const hd = head.hd, tag = head.tag;
  hd.style.flexWrap = "wrap";   // 渲染按钮 + 缩放条太宽时允许换行

  // 渲染模式按钮组：放刷新状态左侧，按钮间 10px 间隔（用户要求）。
  // 「全部渲染」= resume=false，忽略缓存整条重渲；「断点渲染」= resume=true，
  // 从上次 manifest 继续。点完按钮 2s 后自动复位 resume=true（安全的默认），
  // 避免一次点击把后续整条渲染也强制改成不缓存。
  const renderBtns = h("span");
  renderBtns.style.cssText = "display:inline-flex;align-items:center;gap:10px;";
  const btnFull = h("button", "h3d-btn", "全部渲染");
  const btnResume = h("button", "h3d-btn", "断点渲染");
  // 「重渲已改段」：把编辑过提示词的段（及因链式缓存键失效而必须一起重渲的
  // 后续段）从最早那段起重渲，未改的前段复用磁盘缓存。
  const btnRerunDirty = h("button", "h3d-btn", "重渲已改段");
  btnRerunDirty.title = "只重渲编辑过提示词的选中段；后端用首尾双端锚定，未选中段原样复用。";
  renderBtns.appendChild(btnFull);
  renderBtns.appendChild(btnResume);
  renderBtns.appendChild(btnRerunDirty);
  // ★ 第 21 轮：「刷新状态」也放进同一个 renderBtns —— 之前单独 appendChild
  //   到 hd，导致它和 renderBtns 之间的间距是 hd 的 8px，而内部 3 个按钮的间距
  //   是 10px，**视觉上不在同一层级**。现在四个按钮同一容器、同一间距。
  const btnRefresh = h("button", "h3d-btn", "刷新状态");
  renderBtns.appendChild(btnRefresh);
  hd.appendChild(renderBtns);

  // ★ 时间线缩放控制条（参考 ComfyUI-Video-Frame-Extractor 的滚轮缩放交互）
  const ZOOM_MIN = 0.35, ZOOM_MAX = 4.0, ZOOM_STEP = 0.08;
  const PX_PER_SEC = 18;   // 1.0  zoom 时每秒占 18px
  const MIN_SEG_W = 56;    // 段块最窄不要低于 56px，保证缩略图/段号可读
  let timelineZoom = 1.0;
  /* ★ 2026-10-24：pack 换版本时自动把整条时间轴铺进视口（用户定版：自适应铺满）。
   *   以前 zoom 恒为 1.0：9 段 99.6s = 1793px，而轨道只有 ~1000px，右端那个
   *   总时长标签（"99.6s · 成片 86.6s"）默认在视口外 —— 拿标尺去对 pack 头部
   *   的「Total duration」时永远对不上，看上去就是"标尺时长没联动剧本时长"。
   *   触发条件收紧到**分镜身份变化**（段数或总生成时长变了）且用户没手动缩放
   *   过；滚轮 / 滑块 / ±按钮一旦碰过就再也不抢用户的视图，「适配」按钮则把
   *   主动权交回来。实测这份 9 段稿子 fit 出 zoom≈0.55、最窄段 78px，仍高于
   *   MIN_SEG_W=56，不会触发等宽钳制、比例不失真。 */
  let _userZoomed = false;
  let _fittedSig = "";
  function maybeAutoFit() {
    const segs = state.segments();
    if (!segs.length) return;
    const total = segs.reduce((a, s) => a + Math.max(0.55, segTotalSec(s)), 0);
    const sig = segs.length + ":" + total.toFixed(3);
    if (sig === _fittedSig) return;
    if (!(timelineTrack.clientWidth > 0)) return;   // 还没布局：等下一次重绘再试
    _fittedSig = sig;
    if (_userZoomed) return;
    // 放到本轮重绘之后：fitZoom→setZoom→render(true) 不能嵌在 renderInner 里跑
    setTimeout(() => { try { fitZoom(); } catch (e) { /* 折叠/卸载中就算了 */ } }, 0);
  }
  const zoombar = h("span", "h3d-zoombar");
  const btnZoomOut = h("button", "h3d-btn", "−");
  btnZoomOut.title = "缩小时间线";
  const btnZoomIn = h("button", "h3d-btn", "+");
  btnZoomIn.title = "放大时间线";
  const btnZoomFit = h("button", "h3d-btn", "适配");
  btnZoomFit.title = "适配宽度：把所有分镜塞进当前节点宽度";
  const zoomSlider = document.createElement("input");
  zoomSlider.type = "range";
  zoomSlider.min = String(Math.round(ZOOM_MIN * 100));
  zoomSlider.max = String(Math.round(ZOOM_MAX * 100));
  zoomSlider.value = "100";
  zoomSlider.title = "拖动缩放时间线";
  const zoomValue = h("span", "h3d-zoom-value", "100%");
  zoombar.appendChild(btnZoomOut);
  zoombar.appendChild(zoomSlider);
  zoombar.appendChild(btnZoomIn);
  zoombar.appendChild(btnZoomFit);
  zoombar.appendChild(zoomValue);
  hd.appendChild(zoombar);

  const bd = h("div", "h3d-bd");

  // 进度条
  const barRow = h("div", "h3d-bar-row");
  const bar = h("div", "h3d-bar");
  const barFill = h("i");
  bar.appendChild(barFill);
  const barText = h("span", "h3d-bar-text", "0 / 0");
  barRow.appendChild(bar);
  barRow.appendChild(barText);
  bd.appendChild(barRow);

  // 段块（先创建，稍后包进可滚动轨道）
  const segsRow = h("div", "h3d-segs");

  /* ★ 第 39 轮：run_segments 脏串兜底标志 —— syncRunSegmentsToUI 首次发现
     raw 是脏的（parseRunSegments 解出空集 + raw 非空）就写回 "" 一次，
     之后不再触发（避免 setWidget → dirty → 渲染 → 再次 sync 触发循环）。 */
  let _h3RunSegSanitized = false;

  /* ★ 第 35 轮：run_segments → 段块勾选框视觉同步 —— widget 真值主导。
     任何入口（段块 chk click、工具栏"重渲已改段"、后端回推）改了
     run_segments 后，调用本函数立即把 segsRow 里所有 .run 的 checked
     同步到 widget 真值，不等 panel 全量重绘。
     之前只有 chk.onclick 里手动同步 —— 工具栏按钮改了 widget 之后，
     段块视觉没动，用户以为"勾选不了"或"联动坏了"。 */
  function syncRunSegmentsToUI() {
    // run_segments 是**集合语义**（"1,3,5-7"）—— 勾哪些段号就高亮哪些段块。
    // 后端会按 min(run_set) 自动决定从哪段开始重渲（首尾锚定耦合不可改）。
    // 这里只忠实反映"用户勾了哪些段"，不替用户决定起点。
    const cells = segsRow.querySelectorAll(".h3d-seg");
    const raw = readStr(node, "run_segments", "");
    const set = parseRunSegments(raw, cells.length);
    // ★ 第 39 轮：widget 脏串兜底 —— 浏览器端偶有「0s2s4s6s…」这种垃圾值
    //   留在 run_segments 输入框里（不是 JSON/磁盘问题，是 ComfyUI 运行时状态），
    //   parseRunSegments 已隐式过滤（parseInt("0s…")=0 被 n>=1 守卫挡掉），
    //   但**显示**还是那条脏字符串。等用户**首次**点击任何 chk 时 chk handler
    //   就会写回干净值；下面这个一次性 sanitize 是为了「用户没点也能立刻干净」，
    //   只在 syncRunSegmentsToUI **首次**调用时触发，且只在 raw != "" 且解析为空集
    //   且未 sanitize 过时才写回 ""（避免循环 + 避免误清用户真要清空的「全空」状态）。
    if (!_h3RunSegSanitized && raw && !set.size) {
      _h3RunSegSanitized = true;
      try { setWidget(node, "run_segments", ""); } catch (e) {}
    }
    cells.forEach((c) => {
      const i = Number(c.dataset.index);
      const on = set.has(i);                // ★ 第 38 轮：集合语义，按段号查表
      const cb = c.querySelector(".run");
      if (cb) {
        cb.setAttribute("aria-checked", on ? "true" : "false");
        cb.dataset.run = on ? "on" : "";     // ★ 重新启用：on=勾选、空=未选
      }
      c.classList.toggle("is-run", on);
      // 不再使用 is-run-start —— 集合语义下没有"起点"概念，
      // 起点由后端按 min(run_set) 在执行时确定。
    });
    // 勾选集进 render() 的重建签名：run_segments 变了，段块的 .is-run 高亮
    // 就必须重画。这里在**写控件之后**再记 —— setWidget 引发的重绘读到的
    // 已经是新值，不会出现「高亮慢一拍」的中间态。
    state.runSetSig = Array.from(set).sort((a, b) => a - b).join(",");
  }

  /* ── 借鉴融合：键盘 + 滚轮导航（参考 AIMixer 时间线的 keydown / wheel）──
     segsRow 加 tabIndex 才能聚焦；键盘只挂在它身上且要求焦点确实在它身上，
     绝不做全局监听 —— 否则会跟 ComfyUI 自身快捷键、提示词 @ 菜单的 keydown
     抢事件。段块 mousedown 时把焦点交回 segsRow，点完即可连续用键盘操作。 */
  segsRow.tabIndex = 0;
  function segCells() {
    return Array.prototype.slice.call(segsRow.querySelectorAll(".h3d-seg"));
  }
  function selectSeg(idx) {
    const cells = segCells();
    if (!cells.length) { return; }
    if (idx < 1) { idx = 1; }
    if (idx > cells.length) { idx = cells.length; }
    // 走既有真相源 state.planSelect（时间线与「功能规划」面板共用同一份），
    // 缺失时才降级为纯视觉选中 —— 绝不绕过真相源自行加/删 class。
    if (state.planSelect) { state.planSelect(idx); }
    else {
      cells.forEach(function (c) {
        c.classList.toggle("is-plan-selected", Number(c.dataset.index) === idx);
      });
    }
    activeIndex = idx;
    const cur = cells[idx - 1];
    if (cur && cur.scrollIntoView) {
      cur.scrollIntoView({ block: "nearest", inline: "nearest" });
    }
  }
  segsRow.addEventListener("keydown", function (e) {
    if (document.activeElement !== segsRow) { return; }
    const cells = segCells();
    if (!cells.length) { return; }
    const cur = activeIndex > 0 ? activeIndex : 1;
    if (e.key === "ArrowRight") { selectSeg(cur + 1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { selectSeg(cur - 1); e.preventDefault(); }
    else if (e.key === "Home") { selectSeg(1); e.preventDefault(); }
    else if (e.key === "End") { selectSeg(cells.length); e.preventDefault(); }
    else if (e.key === "Escape") { activeIndex = -1; e.preventDefault(); }
    else if (e.key === "r" || e.key === "R") { repairSegment(cur); e.preventDefault(); }
  });
  // 滚轮交互后移到 timelineTrack 上（缩放 + 平移统一处理）。

  /* 第 26 轮起：段块右键菜单整体移除。showSegMenu 函数不再保留——
     cell.oncontextmenu 只 preventDefault 屏蔽浏览器原生菜单，不再挂浮层。
     段块交互入口收敛到三个：单击选中 / 双击全屏 / hover-.re 重渲。 */

  // 时间标尺（A2 → 第 40 轮重写）：段块上方一行秒刻度。只展示、不参与渲染。
  // ★ 与 .h3d-segs 同构：同样的 flex + gap + 每格同样的宽度（= 该段真实时长），
  //   所以尺子上的每一格都压在它对应的分镜缩略图正上方。
  //   刻度间隔由 rulerStep() 决定，保证带数字的刻度不会挤在一起。
  const ruler = h("div", "h3d-ruler");

  // 轨道 + 蹄印层 + 小马（蹄印在马下面，免得盖住马腿）
  const rail = h("div", "h3d-rail");
  const railLine = h("div", "h3d-rail-line");
  rail.appendChild(railLine);
  const hoofs = h("div", "h3d-hoofs");
  rail.appendChild(hoofs);
  const pony = ponySvg();
  rail.appendChild(pony.wrap);

  // ★ 把标尺、段块、轨道包进同一个横向滚动轨道，三线天然同步滚动
  const timelineWrap = h("div", "h3d-timeline-wrap");
  // 段数漂移横幅（2026-10-14）：磁盘段数与当前分镜段数不一致时常驻显示。
  // 状态栏红字用户基本看不见（渲染完就被别的文案盖掉），时间线区域内的
  // 常驻条才躲不掉 —— 这正是"标尺与缩略图总时间对不上"最可能的上游成因。
  const driftBar = h("div", "h3d-driftbar");
  driftBar.style.display = "none";
  timelineWrap.appendChild(driftBar);
  const timelineTrack = h("div", "h3d-timeline-track");
  timelineTrack.appendChild(ruler);
  timelineTrack.appendChild(segsRow);
  timelineTrack.appendChild(rail);
  timelineWrap.appendChild(timelineTrack);
  bd.appendChild(timelineWrap);

  // ── 缩放 / 平移交互 ────────────────────────────────────────────────
  function segWidthFor(grow) {
    return Math.max(MIN_SEG_W, grow * PX_PER_SEC * timelineZoom);
  }
  function setZoom(z, centerRatio) {
    z = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, z));
    if (Math.abs(z - timelineZoom) < 0.001) return;
    const track = timelineTrack;
    const oldScroll = track.scrollLeft;
    const viewW = track.clientWidth || 1;
    centerRatio = typeof centerRatio === "number" ? centerRatio : 0.5;
    timelineZoom = z;
    zoomSlider.value = String(Math.round(z * 100));
    zoomValue.textContent = Math.round(z * 100) + "%";
    // 重绘段块、标尺、轨道宽度
    render(true);
    // 以 centerRatio 处为锚点保持视口稳定：
    // oldScroll + viewW*ratio 这一点在缩放后应仍位于 viewW*ratio
    const contentW = track.scrollWidth || viewW;
    const newScroll = oldScroll + (contentW - viewW) * centerRatio - viewW * centerRatio;
    track.scrollLeft = Math.max(0, Math.min(newScroll, contentW - viewW));
    // 缩放后若正在渲某一段，把它收回复见（缩放可能把它甩出视口）
    if (_running && activeIndex >= 1) scrollSegIntoView(activeIndex);
  }
  function zoomBy(factor, centerRatio) {
    setZoom(timelineZoom * factor, centerRatio);
  }
  /** 把第 ``idx`` 段滚进视口中央（渲染中段切换时调）。
   *
   *  ★ 为什么需要：20 段的时间线比节点宽得多，正在渲的那段经常在**视口外** ——
   *    小马、标尺游标、段块高亮全画在看不见的地方，用户看到的就是"标尺没有
   *    动态跟随渲染分镜"。段切换时替用户把那一截搬进来，比让小马自己跑出
   *    视野再让用户手动找强。
   *  ★ 只动 scrollLeft，不重建 DOM —— render() 不会碰 scrollLeft，两者不冲突。 */
  function scrollSegIntoView(idx) {
    const track = timelineTrack;
    const el = railSpans[idx - 1];
    if (!track || !el || !el.offsetWidth) return;
    const center = (el.offsetLeft || 0) + el.offsetWidth / 2;
    const view = track.clientWidth || 0;
    const max = Math.max(0, (track.scrollWidth || 0) - view);
    const target = center - view / 2;
    track.scrollLeft = Math.max(0, Math.min(target, max));
  }
  function fitZoom() {
    const segs = state.segments();
    if (!segs.length) return;
    const lens = segs.map((s) => Math.max(0.55, segTotalSec(s)));
    const totalGrow = lens.reduce((a, b) => a + b, 0);
    // gap 数取 **N** 而不是 N-1：标尺行在 N 个格子之后还有一个 0 宽的
    // .h3d-rul-end（总时长标签），它同样吃一个 3px gap。按 N-1 算会让标尺比
    // fit 目标宽 3px，末端标签正好被挤出视口一截 —— 而它恰恰是用户要对账的数。
    const gaps = segs.length * 3;
    const avail = (timelineTrack.clientWidth || 300) - gaps;
    const zFit = avail / Math.max(1, totalGrow * PX_PER_SEC);
    /* ★ 下限不是 ZOOM_MIN，而是"最窄那段刚好不被等宽钳制"的 zoom。
     *   segWidthFor 有 MIN_SEG_W=56 下限：一旦某段的 gen*pxPerSec 低于 56，
     *   它就被撑到 56px，这一格的 秒→px 比例与邻格不同 —— 标尺从"等比时间轴"
     *   退化成"分段等比"，拿两格的宽度比时长就对不上了（实测 462px 轨道上
     *   fit 到 ZOOM_MIN=0.35 时 8s 段 56px=7.0px/s、12.25s 段 77.2px=6.3px/s）。
     *   宁可留横向滚动，也不能让比例失真：用户要拿标尺对 pack 的时长。
     *   轨道够宽时（~1000px，9 段 99.6s → z≈0.54）这个下限不起作用，整条轴
     *   照样一眼铺满。 */
    const minGen = Math.min.apply(null, lens);
    const zNoClamp = MIN_SEG_W / (PX_PER_SEC * Math.max(0.001, minGen));
    _userZoomed = false;      // 主动"适配"= 把自动铺满的主动权交还给面板
    setZoom(Math.max(ZOOM_MIN, zNoClamp, Math.min(ZOOM_MAX, zFit)), 0);
  }
  // ★ 以下四条是**用户手动**改视图的入口：碰过之后自动铺满就让位，
  //   免得用户刚调好的缩放被下一次重绘抢回去。
  btnZoomOut.addEventListener("click", () => { _userZoomed = true; zoomBy(1 / 1.15, 0.5); });
  btnZoomIn.addEventListener("click", () => { _userZoomed = true; zoomBy(1.15, 0.5); });
  btnZoomFit.addEventListener("click", fitZoom);
  zoomSlider.addEventListener("input", () => {
    _userZoomed = true;
    const v = Number(zoomSlider.value) / 100;
    setZoom(v, 0.5);
  });

  // 滚轮：普通滚轮缩放，Shift/水平滚轮平移
  timelineTrack.addEventListener("wheel", function (e) {
    const isPan = e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY);
    if (isPan) {
      timelineTrack.scrollLeft += (e.deltaX || e.deltaY);
      e.preventDefault();
      return;
    }
    _userZoomed = true;
    // 缩放：以光标在轨道内的位置为锚点
    const rect = timelineTrack.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / (rect.width || 1)));
    const factor = e.deltaY > 0 ? 1 / 1.12 : 1.12;
    zoomBy(factor, ratio);
    e.preventDefault();
  }, { passive: false });

  // 拖拽平移（按住空白处左右拖）
  let _dragStartX = 0, _dragStartScroll = 0, _dragging = false;
  timelineTrack.addEventListener("mousedown", function (e) {
    // 只在点击轨道空白处（不是段块、不是按钮）时启动拖拽
    if (e.target.closest(".h3d-seg, .h3d-btn, .run, input, button")) return;
    _dragging = true;
    _dragStartX = e.clientX;
    _dragStartScroll = timelineTrack.scrollLeft;
    timelineTrack.classList.add("is-dragging");
    e.preventDefault();
  });
  function timelineMouseMove(e) {
    if (!_dragging) return;
    timelineTrack.scrollLeft = _dragStartScroll - (e.clientX - _dragStartX);
  }
  function timelineMouseUp() {
    if (!_dragging) return;
    _dragging = false;
    timelineTrack.classList.remove("is-dragging");
  }
  window.addEventListener("mousemove", timelineMouseMove);
  window.addEventListener("mouseup", timelineMouseUp);

  const status = h("div", "h3d-status", "空闲");
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");
  status.setAttribute("aria-atomic", "true");
  bd.appendChild(status);

  // 让「在跟踪哪个会话」可见 —— 会话名错了时间线就是空的，而这以前
  // 是静默的（面板猜 my_chain、后端落盘却是 PACK 的 Project）。
  const noteSess = h("div", "h3d-note", "");
  bd.appendChild(noteSess);

  collapsible(node, bd, head.title, head.badge);

  let activeIndex = -1;
  let doneSet = new Set();
  let railSpans = [];          // 每段的轨道块（小马按段跑 + 填充都要用）
  // 段数漂移警示文案（磁盘段数 ≠ 当前分镜段数时非空）——刷新后显示在状态栏
  let panelDriftHint = "";
  // 质检待复核警示文案（有段带着不干净的判决时非空），见 absorbSession
  let panelQcHint = "";
  // /h3/session 每段的 ``qc`` 标记 → 人话。后端只发 ASCII 标记：改这里的措辞
  // 不会改坏判据（第 7 轮 F-A，见 marquee_director/contracts/api.py）。
  const SEG_QC_TEXT = {
    subtitle_skipped: "烧字没扫过（OCR 没装或不可用）",
    subtitle_exhausted: "烧字重渲到次数用尽仍在",
    subtitle_copy: "烧的就是这句台词，按止损档交付",
    dialogue_skipped: "台词没核对成（ASR 不可用）",
    dialogue_mismatch: "台词与剧本对不上",
    dialogue_exhausted: "台词不符，重渲到次数用尽仍在",
  };
  // 未知标记照原样露出来，别静默吞掉：后端加了新判决而这里没跟上时，
  // 看得见一个怪词比"这段明明有问题却显示干净"好查得多。
  function qcFlagText(flag) {
    return SEG_QC_TEXT[flag] || ("质检标记 " + flag);
  }
  // 标尺上的动态游标元素（paintRuler 每次重建时换新，详见其后的注释）
  let rulerCursor = null;
  // 三行的 px↔秒 映射表（paintRuler 量完真实几何后重建，详见 buildRulerMap）
  let _rulerMap = null;

  /* ---- 小马：只朝一个方向跑，并且**只在当前这一段的轨道区间里跑** ---- */
  /* 以前是 ping-pong（撞到边界就掉头），看起来像"来回踱步"；后来改成一律
   * 向右、跑出右端回左端。现在是更准的一条：正在渲第 N 段，小马就只在第 N
   * 段那截轨道上来回跑，跑到段尾回到段首 —— 一眼能看出"在渲哪一段、渲到
   * 这一段的哪儿"，而不是满轨道乱窜。没在渲（准备 / 空闲）时才跑全程。 */
  const PONY_W = 32;
  const PONY_SPEED = 1.5;      // px / 帧（≈90 px/秒）
  const HOOF_STEP = 14;        // 每前进 14px 落一只蹄印
  const HOOF_MAX = 60;         // 蹄印数量上限（animationend 没触发时的兜底）
  let _raf = null, _x = 0, _running = false, _hoofAcc = 0, _hoofAlt = false;
  // 上一次**真的画过一帧**的时刻。_running 只代表"我们打算跑"，不代表 rAF 还在跑：
  // 背景标签页会冻结 rAF、step() 里任何一次抛错会把递归调度整条掐断 —— 两种情况下
  // _running 都还是 true，于是只看 _running 的自愈分支永远不会重启动画（第 8 轮
  // 用户报的「小马不动了」就是这个形状：状态栏的字还在按事件跳，马停在 0px）。
  let _lastFrameAt = 0;
  const motionReduced = () => {
    try { return window.matchMedia("(prefers-reduced-motion: reduce)").matches; }
    catch (e) { return false; }
  };
  let _t0 = 0;                 // 起跑时刻，用来算步态相位
  /* 当前段已跑比例（0..1）。render() 会把段块 DOM 整个重建，重建后必须按这个值
   * 把当前段的实线重画回去 —— 以前 render() 在跑动中写死 paintRail(0)，每次
   * 重画都把当前段已经长出来的实线清零（进度事件一来一次，看着像闪断）。 */
  let _progress = 0;
  /* 真实采样进度（0..1），来自心跳里的 step/step_max；null = 这个相位没有步进
   * 可报（拼接 / 解码 / 质检 / 老后端），此时退回"马跑到哪儿算哪儿"的装饰行为。
   * ★ 为什么单开一个变量而不是直接写 _progress：step() 每帧都会重算 _progress，
   *   直接写进去下一帧就被覆盖，等于什么都没做。 */
  let _trueProgress = null;

  function span() { return Math.max(0, (railLine.offsetWidth || 0) - PONY_W); }

  /** 当前正在渲的那一截轨道的 [起点, 终点]（小马左边界的可跑范围）。
   *  没在渲任何一段时返回 null —— 那就跑全程。 */
  function activeRange() {
    const el = activeIndex >= 1 ? railSpans[activeIndex - 1] : null;
    if (!el || !el.offsetParent) return null;
    const total = railLine.offsetWidth || 0;
    const w = el.offsetWidth || 0;
    if (!total || w <= 0) return null;
    const a = Math.max(0, Math.min(el.offsetLeft || 0, total - PONY_W));
    const maxX = Math.max(0, total - PONY_W);
    const end = Math.min(maxX, a + w - PONY_W);
    // 窄分镜容不下整只小马时，把小马停在该段中心；不能把它误判成
    // "没有活动段"，否则步进逻辑会退回整条轨道。
    if (end <= a) {
      const center = Math.max(0, Math.min(maxX, a + w / 2 - PONY_W / 2));
      return [center, center];
    }
    return [a, end];
  }

  /** 小马脚下的线：p=0 全是暗虚线，p=1 整段是亮实线。
   *  由虚到实 —— .fill 盖在 .base 上，宽从 0 长到 100%；
   *  由暗到亮 —— 颜色从 #1e5a38 插值到 #30d158，辉光同步变强。 */
  const RAIL_DIM = [30, 90, 56];
  const RAIL_LIT = [79, 255, 143];

  function setFill(fill, p) {
    if (!fill) return;
    p = Math.min(1, Math.max(0, Number(p) || 0));
    fill.style.width = (p * 100).toFixed(1) + "%";
    const c = RAIL_DIM.map((v, i) =>
      Math.round(v + (RAIL_LIT[i] - v) * p));
    fill.style.background = "rgb(" + c[0] + "," + c[1] + "," + c[2] + ")";
    fill.style.boxShadow = p > 0.02
      ? "0 0 " + (3 + 5 * p).toFixed(1) + "px rgba(48,209,88,"
        + (0.12 + 0.5 * p).toFixed(2) + ")"
      : "none";
  }

  /** 按 doneSet / activeIndex 重画整条轨道。activeProgress 只给当前段。
   *
   *  ★ 顺序很重要：**正在渲的那一段优先**，哪怕它以前渲过（doneSet 里有）。
   *    否则重渲已渲染的段时，轨道会直接画成 100% 亮实线，完全不跟小马走 ——
   *    "由虚到实 / 由暗到亮"就看不见了（真浏览器抓到过：fill 恒为 100%）。
   *    正在渲 = 这一段的进度由小马位置决定，渲完才归到 doneSet 那条分支。 */
  function paintRail(activeProgress) {
    railSpans.forEach((el, i) => {
      if (!el) return;
      const idx = i + 1;
      const fill = el.querySelector ? el.querySelector(".fill") : null;
      if (!fill) return;
      if (idx === activeIndex) setFill(fill, activeProgress || 0);
      else if (doneSet.has(idx)) setFill(fill, 1);
      else setFill(fill, 0);
    });
  }

  function clearHoofs() {
    hoofs.innerHTML = "";
    _hoofAcc = 0;
  }

  function dropHoof(x) {
    _hoofAlt = !_hoofAlt;
    const el = h("i", "h3d-hoof");
    el.style.left = Math.round(x + 2) + "px";
    // 左右蹄交错：一只落在线上，一只稍低，读起来才像四蹄交替
    el.style.bottom = (_hoofAlt ? 7 : 9) + "px";
    el.addEventListener("animationend", () => {
      try { el.remove(); } catch (e) { /* 已经没了 */ }
    });
    hoofs.appendChild(el);
    // 超上限就摘掉最老的一只（remove() 已经从父节点摘走，别再 removeChild）
    if (hoofs.children.length > HOOF_MAX) {
      const old = hoofs.children[0];
      if (old) {
        try {
          if (typeof old.remove === "function") old.remove();
          else hoofs.removeChild(old);
        } catch (e) { /* 已经被 animationend 摘掉了 */ }
      }
    }
  }

  /* 步态时钟。rAF 回调的 ts 参数在不同环境（含离线 mock）不一定有，
   * 用 performance.now() 更稳，再退一步 Date.now()。 */
  function gaitClock() {
    try {
      if (typeof performance !== "undefined" && performance.now) return performance.now();
    } catch (e) { /* 没有就没有 */ }
    return Date.now();
  }

  function step() {
    _lastFrameAt = gaitClock();
    try {
      // 正在渲第 N 段 → 只在这一段里跑；否则（准备 / 未知）跑全程
      const hasActiveSegment = activeIndex >= 1;
      const r = activeRange();
      // 活动分镜的 DOM 可能正处于重排或隐藏状态。等待几何恢复，不能
      // 把"区间暂不可测"当成准备阶段并放开到全轨道。
      if (hasActiveSegment && !r) {
        ponyGait(pony, gaitClock() - _t0);
      } else {
      const from = r ? r[0] : 0;
      const to = r ? r[1] : span();
      if (to > from) {
        // 段切换 / 段块重排后 _x 可能落在区间外，先拉回段首
        if (_x < from || _x > to) _x = from;
        if (_trueProgress != null) {
          /* 有真实采样进度：位置由 step/step_max 决定，不再自由跑。
           * 蹄印仍然按位移落 —— 但只在真的往前走了才落，否则进度不动时
           * 地上会持续掉蹄印，读起来像"在跑"（正是要消掉的那种错觉）。 */
          const target = from + (to - from) * _trueProgress;
          const moved = target - _x;
          _x = target;
          if (moved > 0) {
            _hoofAcc += moved;
            if (_hoofAcc >= HOOF_STEP) { _hoofAcc = 0; dropHoof(_x); }
          }
          pony.wrap.style.left = Math.round(_x) + "px";
          paintRulerCursor(_x);
          _progress = _trueProgress;
          paintRail(_progress);
        } else {
          _x += PONY_SPEED;
          if (_x >= to) {                // 跑到段尾 → 回到段首再跑一圈
            _x = from;
            clearHoofs();
          }
          pony.wrap.style.left = Math.round(_x) + "px";
          // 标尺动态游标：跟小马同一个 x 走（渲染中 = 该段实时位置）
          paintRulerCursor(_x);
          _hoofAcc += PONY_SPEED;
          if (_hoofAcc >= HOOF_STEP) { _hoofAcc = 0; dropHoof(_x); }
          // 脚下的线跟着小马走：跑到哪儿，实线就长到哪儿、亮到哪儿
          // ★ 有当前段（r）时按小马位置画；没进任何段（准备阶段跑全程）时也要画一次，
          //   否则 render() 重建 DOM 之后新段块的填充没人管，会一直停在 0。
          _progress = r ? (_x - from) / (to - from) : 0;
          paintRail(_progress);
        }
      } else {
        _x = from;
        pony.wrap.style.left = Math.round(_x) + "px";
        _progress = _trueProgress == null ? 0 : _trueProgress;
        paintRail(_progress);
      }
      ponyGait(pony, gaitClock() - _t0);   // 四蹄交替 + 身子起伏
      }
    } catch (e) {
      // 帧里抛错**不能**断掉递归调度：早先出错的那一帧走到哪里算哪里，下一帧不再
      // 排，_running 却还是 true —— 结果是一条永久静止的小马，而且没有任何地方说
      // 过为什么。报一次（同一页面里只报一次，免得刷日志），然后继续跑。
      if (!step._errored) {
        step._errored = 1;
        console.warn("[H3 Director] 进度动画帧出错（本页面只报这一次）：", e);
        setPonyText("⚠ 进度动画出错（小马会卡住，渲染本身不受影响）："
          + String((e && e.message) || e).slice(0, 60));
      }
    }
    if (_running) _raf = requestAnimationFrame(step);
  }

  /* prefers-reduced-motion 下的替身：1 Hz 离散步进。
   * 只挪位置、画轨道、动游标 —— 不做步态（四蹄固定）、不掉蹄印、不走 rAF。
   * 平均速度与连续动画一致（PONY_SPEED 像素/帧 × 60 帧/秒），所以两种模式下
   * "马走到段尾"的耗时是可比的，用户换设置不会换出一套不同的进度语义。 */
  let _stepTimer = null;
  function stepTick() {
    if (!_running) { stopStepTick(); return; }
    _lastFrameAt = gaitClock();
    try {
      const hasActiveSegment = activeIndex >= 1;
      const r = activeRange();
      if (hasActiveSegment && !r) return;
      const from = r ? r[0] : 0;
      const to = r ? r[1] : span();
      if (to > from) {
        if (_x < from || _x > to) _x = from;
        if (_trueProgress != null) {
          // 减少动效模式下同样按真实进度定位（不位移、不掉蹄印）
          _x = from + (to - from) * _trueProgress;
          pony.wrap.style.left = Math.round(_x) + "px";
          paintRulerCursor(_x);
          _progress = _trueProgress;
          paintRail(_progress);
        } else {
          _x += PONY_SPEED * 60;
          if (_x >= to) { _x = from; clearHoofs(); }
          pony.wrap.style.left = Math.round(_x) + "px";
          paintRulerCursor(_x);
          _progress = (_x - from) / (to - from);
          paintRail(_progress);
        }
      } else if (r) {
        _x = from;
        pony.wrap.style.left = Math.round(_x) + "px";
        _progress = _trueProgress == null ? 0 : _trueProgress;
        paintRail(_progress);
      }
      ponyGait(pony, 0);
    } catch (e) {
      console.warn("[H3 Director] 进度步进出错（已停止步进，渲染本身不受影响）：", e);
      stopStepTick();
    }
  }
  function startStepTick() {
    if (_stepTimer) return;
    stepTick();
    _stepTimer = setInterval(stepTick, 1000);
  }
  function stopStepTick() {
    if (_stepTimer) { clearInterval(_stepTimer); _stepTimer = null; }
  }

  /** 只更新状态栏文案，**不碰小马**（位置 / rAF / 轨道填充 / 蹄印都不动）。
   *  为什么需要它：渲染途中有一些"顺手刷新"（每段完成后的 /h3/session 拉取、
   *  用户点「刷新状态」）不该把小马按停，但状态栏仍应如实反映最新计数。 */
  function setPonyText(text) {
    if (!text) return;
    // 解析成 caption / shot_id 徽标 / task 绿色徽标；纯文字（空闲/错误/断点提示）走兜底。
    _renderStatusText(status, text, _running);
    node.setDirtyCanvas(true, true);
    if (state.onTimeline) state.onTimeline();
  }

  function setPony(running, text) {
    _running = !!running;
    if (_raf) { cancelAnimationFrame(_raf); _raf = null; }
    if (_running) {
      _t0 = gaitClock();
      _progress = 0;
      if (motionReduced()) {
        /* 系统/浏览器开了「减少动效」时的正确做法**不是把马钉住**。
         * 钉住 = 用户看到"动画坏了、进度死了"（第 8 轮、2026-12-06 两次报的都是这个，
         * 实测 `matchMedia("(prefers-reduced-motion: reduce)").matches === true`，
         * 而 rAF 本身每秒几百次正常触发）。
         * reduced-motion 要减的是**连续动画**，不是**进度**：所以这里改成 1 Hz 的
         * 离散步进 —— 马不动腿、不刷蹄印、不做逐帧位移，但每秒按真实进度挪一格，
         * 轨道实线与游标照常跟着走。渲染与进度数据完全不受影响。 */
        console.info("[H3 Director] prefers-reduced-motion：连续动画按系统设置停用，"
          + "进度改为每秒步进（小马不动腿，但会沿轨道往前走）。");
        _progress = 0;
        startStepTick();
      } else {
        stopStepTick();
        _raf = requestAnimationFrame(step);
      }
    } else {
      stopStepTick();
      // 空闲时停在「已渲染前沿」，蹄印收干净，四蹄回到静止张角
      const segs = state.segments();
      const frac = segs.length ? (doneSet.size / segs.length) : 0;
      _x = Math.round(span() * frac);
      clearHoofs();
      pony.wrap.style.left = _x + "px";
      // 游标同步停到「已渲前沿」对应的秒数；0 段（无时间轴）时隐藏
      if (!segs.length) {
        if (rulerCursor) rulerCursor.style.display = "none";
      } else {
        if (rulerCursor) rulerCursor.style.display = "";
        paintRulerCursor(_x);
      }
      ponyGait(pony, 0);
      _progress = 1;
      paintRail(1);   // 停下来了：当前段（如果有）算跑满，其余按 done 画
    }
    /* ★ 没给文字 = 纯几何归位（render / resize / ResizeObserver 都在调）。
     *   以前这里无条件 setPonyText(undefined)，把「✓ 全部完成」「✓ 刷新：已渲
     *   N 段」这些刚写好的状态行一帧之内清空 —— 用户看到的就是「渲染完了时间线
     *   却一片安静，像没联动」。真正的文案更新都有显式 text 走这里。 */
    if (text !== undefined && text !== null) setPonyText(text);
  }

  /** 会话名 —— 决定时间线去查哪个会话目录，**必须和后端落盘用的同名**。
   *
   *  解析顺序（**与解析动作解耦**，见下）：
   *    1. 本节点自己的 session_name 控件（老工作流还能手动覆盖）
   *    2. 画布上 H3PromptPackParser 的 session_name 控件 —— 这就是后端
   *       H3PromptPackParser.execute / H3Director 落盘时用的**同一份来源**
   *    3. PACK 解析下发的 session_name（点过「解析 PACK」才有）
   *    4. 留空（**不再自己猜兜底名**）
   *
   *  ★ 为什么必须补第 2 步：H3Director 已经把 session_name 控件删了（冗余 widget
   *    清理），而 state.packData 只有点过「解析 PACK」才会被填充。于是"先渲染、
   *    隔天再点断点渲染"这条最正常的路径下，第 3 步拿不到值 → 面板退回
   *    my_chain → 去查一个不存在的会话目录 → done=0 → 表面看就是"断点渲染
   *    又从第 1 段开始了"。直接从画布 parser 控件读，和是否点过解析无关。
   *
   *  ★ 第 4 步为什么是空串而不是某个字面量：兜底名全包只有一个
   *    （``session.UNNAMED`` = ``h3_pack``），而它由后端
   *    ``routes._find_session("")`` 应用。前端再抄一份字面量，就是第五套名字 ——
   *    上面那条 bug 的成因正是"两处各自兜底"。
   */
  function sessionName() {
    const w = findWidget(node, "session_name");
    const v = w && String(w.value || "").trim();
    if (v) return v;
    // 第 2 步：与后端同源 —— 画布上 PACK 解析器的会话名控件
    try {
      const pkNode = findNodeByClass("H3PromptPackParser");
      const pkSess = readStr(pkNode, "session_name", "");
      if (pkSess) return pkSess;
    } catch (e) { /* parser 不在画布上：继续往下退 */ }
    const pk = state.packData;
    return (pk && String(pk.session_name || "").trim()) || "";
  }

  /** 新窗口/新标签打开这一段的完整视频（ComfyUI 的 /view 直链）。 */
  function openFullVideo(url) {
    try {
      const a = document.createElement("a");
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener";
      document.body.appendChild(a);
      a.click();
      a.remove();
      return;
    } catch (e) { /* 走不通就退回 window.open */ }
    try { window.open(url, "_blank", "noopener"); } catch (e) { /* 被拦就算了 */ }
  }

  /** 本段缩略图：优先用本段 pictures 槽位挂的参考图。
   *
   *  ★ 兜底链是必须的：解析出来的 pictures 可能是空的 —— 典型两种情况：
   *    (a) PACK 里那一段本来就没写 <Picture N>（例如英文版 S01 段落为空，
   *        解析出来 pictures=[] 且 prompt 也空）；
   *    (b) 只写了解析不出的槽位。
   *    没有兜底时时间线那一格就画 .blank 空白，只有同节点的「功能规划」栏
   *    看得见图（那边有兜底）—— 用户看到的就是"时间线缩略图不见了"。
   *
   *  ★★ 第 19 轮修正（用户："分镜缩略图在 pack 后可以根据剧情分镜匹配不同的
   *     角色 环境 道具图，没必要全部都一样"）—— 两个真 bug：
   *
   *   bug 1：抠 <Picture N> 时只扫了 `seg.prompt`。而 routes.py 把 seg.prompt
   *          取成 `fields["detailed_description"]`，**角色定义块
   *          （subject_definitions）不在里面** —— 偏偏 <Picture 1/2/4> 这些
   *          角色引用全写在那个块里。于是永远抠不到角色图，
   *          一路掉到下面的兜底 → 每段都拿同一张。
   *          实测 manifest：detailed_description 只有 <Picture 3>（场景），
   *          subject_definitions 才有 <Picture 1,2,3,4>。
   *          → 改成扫**本段全部字段**（full_fields + full_fields_zh + prompt），
   *            口径与后端 `_picture_slots()` 对齐（它也是扫全部字段）。
   *
   *   bug 2：兜底"本节点第一张已接参考图"是**与段落无关的常量** ——
   *          只要本段抠不到，就必然和别段同图，正是用户看到的"全部都一样"。
   *          → 删掉这个兜底。抠不到就返回空，让调用方画 .blank。
   *            "显示空白"是诚实的信息（这段没绑图），"显示错的图"是撒谎。
   *
   *  ★ 还有一个必须避开的坑（A17）：如果直接扫描文本里出现的**第一个**
   *    <Picture N>，角色图（角色定义块里第一个就是 <Subject 1> 的
   *    <Picture 1>）会永远胜出 —— 用户要的是"角色/环境/道具按剧情匹配"，
   *    而角色定义在每一段都一样，于是又变回"每段同一张"。
   *    → 排序规则：**先场景/道具（能体现这段"在哪儿、干什么"），
   *      再角色**。角色图只在本段确实没有环境/道具引用时才当缩略图。 */
  function refThumbFor(seg) {
    if (!seg) return "";
    const slots = refSlotImages(node);
    const pick = (n) => slots.find((s) => s.slot === n && s.file);
    // 作者填的分类元数据（{slot,kind,name}）—— 最权威，决定谁是"人"谁"非人"
    const metas = segRefMetas();
    // ★★ 第 19 轮修正 2（关键）：**逐段字段**里真正引用到的槽位优先。
    //   （剔掉了每段都一样的 subject_definitions 共享块）
    const perShot = perShotPicSlots(seg);

    // ① 后端已算好的 pictures（就是 _picture_slots 的产出：全字段口径）
    //    —— 但用 perShot 排序，让"逐段引用到的"排最前
    const pics = (seg && seg.pictures) || [];
    for (const p of orderPicsForThumb(seg, pics, metas, perShot)) {
      const hit = pick(p);
      if (hit) return viewUrl(hit.file, "input");
    }

    // ② 兜底 A：本段逐段字段抠到的 <Picture N>（最贴剧情，优先用）
    for (const n of orderPicsForThumb(seg, perShot, metas, perShot)) {
      const hit = pick(n);
      if (hit) return viewUrl(hit.file, "input");
    }

    // ③ 兜底 B：连逐段字段都没有引用 → 才动用全字段（含共享角色块）
    const tags = segAllText(seg).match(/<Picture\s+(\d+)\s*>/gi) || [];
    const nums = [];
    for (const tag of tags) {
      const n = Number(String(tag).replace(/\D+/g, ""));
      if (n && nums.indexOf(n) < 0) nums.push(n);
    }
    for (const n of orderPicsForThumb(seg, nums, metas, perShot)) {
      const hit = pick(n);
      if (hit) return viewUrl(hit.file, "input");
    }

    // ④ 抠不到就留空（★ 不再退到"第一张已接图" —— 那会让所有段同图）
    return "";
  }

  /** 参考图槽位的分类元数据（作者在参考图面板里填的 kind / name）。
   *  可能在 state 里（点过面板后缓存）、也可能只在 ref_classify 控件里。 */
  function segRefMetas() {
    try {
      if (state.classify) {
        const rows = state.classify();
        if (rows && rows.length) return rows;
      }
    } catch (e) { /* state 未就绪：继续读控件 */ }
    try {
      const w = findWidget(node, "ref_classify");
      if (w && w.value) return JSON.parse(w.value) || [];
    } catch (e) { /* 解析失败就当没有元数据 */ }
    return [];
  }

  /* 时间标尺重绘（A2 → 第 40 轮重写）。
     ★ 旧实现的坑：把 0…总时长 的所有 major 刻度**绝对定位**成一整行 <i>，
       而 .h3d-ruler 当时没有一条 CSS（缺 position:relative / height /
       overflow），于是 "0s 2s 4s 6s…40s" 全部叠在一起 —— 用户报的"乱码"
       就是这么来的（数字本身没错，是容器把它们压到了同一处）。
     ★ 新实现：标尺与 segsRow **同构** —— 一样的 display:flex / gap:3px，
       每格一样的 flexGrow（= segTotalSec(seg)，与下面段块**同一个口径**），
       所以每格严丝合缝压在它对应的分镜缩略图正上方。刻度用**百分比**画在
       格子内部：段数变多、节点拉宽拉窄都不会再出现标签互相压字。
     ★ 第 41 轮：格子里**不再写段号**（段块左上角 .no 已有），"对应缩略图"
       改由段分界竖线承载 —— 分界线正对缩略图之间那 3px 的缝。
     宽度随节点宽度变，所以挂到 _railRO（rail 尺寸变化）与每次 render()。 */
  function paintRuler() {
    if (!ruler) return;
    if (bd.classList.contains("collapsed")) { _rulerMap = null; return; }   // 折叠时不量、不画
    ruler.replaceChildren();
    const segs = state.segments();
    if (!segs.length) { _rulerMap = null; return; }
    // ★ 与段块宽度同一个口径、同一个下限：new_seconds + handoff_seconds
    //   （段真实时长），且和 render() 里的 grow 逐字一致，否则尺子和缩略图
    //   会错开几像素。
    const lens = segs.map((s) => Math.max(0.55, segTotalSec(s)));
    const total = lens.reduce((a, b) => a + b, 0);
    if (total <= 0) return;
    // 缩放后每格宽度直接由 segWidthFor() 决定，刻度密度按实际像素宽判断。
    const pxPerSec = PX_PER_SEC * timelineZoom;
    // 主刻度间隔：rulerStep() 保证相邻两个**带数字**的刻度至少隔 46px，
    // 所以标签永远不会互相压字（这正是旧版"0s2s4s…"乱码的解药）。
    const step = rulerStep(total, total * pxPerSec);
    // 细刻度 = 主刻度的 1/5，只画竖线不写字；46/5 ≈ 9px 一根，再挤就不画
    const minor = step / 5;
    const drawMinor = minor * pxPerSec >= 4;
    let acc = 0;
    // ★ 第 41 轮：改遍历 lens 而不是 segs —— 段号取消后本循环不再需要 seg
    //   对象本身（段宽早就折进 lens 了）。
    lens.forEach((len, i) => {
      const start = acc;
      acc += len;
      const cellW = segWidthFor(len);   // 实际像素宽，用来决定这一格放得下几个字
      const pct = (t) => (((t - start) / len) * 100).toFixed(3) + "%";
      const rc = h("div", "h3d-rul-cell" + (cellW < 20 ? " is-tiny" : ""));
      rc.style.width = cellW + "px";
      rc.dataset.index = String(i + 1);
      // ★ 第 41 轮：段号取消 —— 段块左上角 .no 已经有 S01/S02…，标尺上不再
      //   重复一份。标尺靠下面的段分界竖线对齐缩略图，不靠文字。
      // 该段真实时长（右上角小字，与段块右下 .dur 的"新增秒数"互补）
      if (cellW >= 42) rc.appendChild(h("span", "h3d-rul-len", fmtRuler(len)));
      // 段分界：只画一根竖线，**不写数字** ——
      // 段界秒数（11.0 / 23.6 / 36.2…）不是整数，写出来既不好读又容易
      // 和下面的整数主刻度（10s / 20s / 30s）贴在一起变成新"乱码"。
      // 它唯一的任务就是"对齐下面的缩略图分界"。
      // ★ 左移半个 gap（1.5px）才真的压在两格缩略图中间那条缝上：格子是从
      //   缝的**右沿**起算的。第 1 格例外 —— 它左边没有缝，而 .h3d-ruler 是
      //   overflow:hidden，负值会被裁掉，所以留在 0（那正好是时间轴原点）。
      const t0 = h("i", "h3d-rul-t0");
      if (i > 0) t0.style.left = "-1.5px";
      rc.appendChild(t0);
      if (drawMinor && cellW >= 14) {
        for (let t = Math.ceil(start / minor) * minor; t < start + len - 1e-6;
             t += minor) {
          if (Math.abs(t - start) < 1e-6) continue;   // 段界已经有竖线了
          const m = h("i", "h3d-rul-min");
          m.style.left = pct(t);
          rc.appendChild(m);
        }
      }
      // 整数秒主刻度（带数字）：落在本格区间内的 step 整数倍
      for (let t = Math.ceil(start / step - 1e-9) * step;
           t < start + len - 1e-6; t += step) {
        const m = h("i", "h3d-rul-maj");
        m.style.left = pct(t);
        m.appendChild(h("span", null, fmtRuler(t)));
        rc.appendChild(m);
      }
      ruler.appendChild(rc);
    });
    // 收尾：最右端终点线 + 总时长
    // ★ 双口径（2026-10-14，用户报「标尺没有显示渲染分镜总时长」）：
    //   total = Σ(new+handoff) = **生成**时间轴（标尺格与段块缩略图就是这个
    //   长度）；另给 Σnew = **成片**净时长（拼接时各段回放重叠被裁掉）。两个
    //   数字差的就是全链的 handoff 重叠，进度条「成片 141.2s」用的是后者——
    //   只显示一个口径，看的人总会拿它去对另一个。
    const filmSec = segs.reduce((a, s) => a + (Number(s && s.new_seconds) || 0), 0);
    const end = h("div", "h3d-rul-end");
    end.appendChild(h("i"));
    const endLabel = fmtRulerLong(total);
    const endLbl = h("span", null,
      (filmSec > 0 && Math.abs(filmSec - total) > 0.05)
        ? endLabel + " · 成片 " + fmtRulerLong(filmSec) : endLabel);
    end.appendChild(endLbl);
    ruler.appendChild(end);
    // 动态游标：与本行刻度同一个坐标系（rail-line 全局 px——三线 cell 边界
    // 逐像素一致）。小马每帧移动时由 paintRulerCursor() 摆它的位置。
    rulerCursor = h("div", "h3d-rul-cursor");
    rulerCursor.appendChild(h("span", null, ""));
    ruler.appendChild(rulerCursor);
    // 格子全部落位之后再量真实几何，建 px↔秒 映射表（游标定位与秒数反查用）。
    buildRulerMap(lens);
    // ★ 游标元素每次重绘都是**新建**的，left 与标签都是空的 —— 不立刻按小马
    //   当前位置摆一次，它就停在标尺原点、秒数也不显示，要等小马下一次移动才
    //   归位。空闲态尤其明显：调用顺序是 setPony(false) 先跑、paintRuler() 后
    //   跑（见 _railRO 与 render 的短路分支），正好把归位那一下漏在新元素之前。
    _cursorSec = -1;                 // 标签随元素一起换了，缓存必须作废
    try { paintRulerCursor(_x); } catch (e) { /* 小马还没挂上就算了 */ }
  }

  /* 三行的 px↔秒 映射表。★ 为什么必须**实测布局**、不能拿公式算：
   *   · 标尺与段块行有 gap:3px，而轨道行（.h3d-rail-line）**没有** gap ——
   *     小马的 x 是轨道坐标，直接摆进标尺就每段偏左 3px。实测一份 9 段的
   *     稿子累积到 −24px，按 18px/s 就是 **−1.33s**，段数越多偏得越远；
   *     这正是"标尺上的时间没和参考缩略图对应"的成因。
   *   · segWidthFor() 有 MIN_SEG_W=56px 下限：窄段被撑宽后，这一格里"1 秒
   *     占多少 px"就不再等于 PX_PER_SEC×zoom，旧的均匀除法 x/pxPerSec 必然
   *     算错秒数（段多时 fitZoom 会一路压到 ZOOM_MIN=0.35，8s 段只有 50.4px
   *     → 被撑到 56px，实测会进入这个分支）。
   *   · 标尺是 position:relative 的容器，绝对定位的游标以它的 padding box 为
   *     原点；子格的 offsetLeft 也是同一个原点，所以两者天然可比。
   * 取 offsetLeft / offsetWidth 的真实值，CSS 以后怎么改都跟得上。 */
  function buildRulerMap(lens) {
    const rcEls = ruler ? ruler.querySelectorAll(".h3d-rul-cell") : [];
    const cells = [];
    let sec0 = 0;
    for (let i = 0; i < lens.length; i++) {
      const rc = rcEls[i], rl = railSpans[i];
      const len = lens[i];
      if (rc && rl) {
        cells.push({
          railX: rl.offsetLeft || 0, railW: rl.offsetWidth || 0,
          rulerX: rc.offsetLeft || 0, rulerW: rc.offsetWidth || 0,
          sec0: sec0, len: len,
        });
      }
      sec0 += len;
    }
    _rulerMap = cells.length ? cells : null;
  }

  /** 把**轨道坐标** ``x`` 换算成累计秒数 + 对应的**标尺坐标**。
   *  落在哪一段就按那一段的实测宽度做线性插值，所以 gap 与 MIN_SEG_W 撑宽
   *  都不会让秒数跑偏。没有映射表（折叠 / 0 段 / 尚未布局）时返回 null。 */
  function rulerAtRailX(x) {
    const m = _rulerMap;
    if (!m) return null;
    let c = m[m.length - 1];
    for (let i = 0; i < m.length; i++) {
      if (x < m[i].railX + m[i].railW) { c = m[i]; break; }
    }
    const f = c.railW > 0 ? Math.min(1, Math.max(0, (x - c.railX) / c.railW)) : 0;
    return { sec: c.sec0 + f * c.len, rulerX: c.rulerX + f * c.rulerW };
  }

  /** 把动态游标摆到轨道坐标 ``x`` 处，并读出对应的累计秒数。
   *
   *  ★ 换算必须走 ``rulerAtRailX()``（实测几何表），**不能**像以前那样
   *    ``x / (PX_PER_SEC × zoom)`` 均匀除：轨道行没有 gap 而标尺行有 3px gap，
   *    且窄段会被 MIN_SEG_W 撑宽 —— 均匀除法在两处都错（实测 9 段稿子末段
   *    偏 −24px = −1.33s）。表里没有这一段时（折叠 / 0 段 / 尚未布局）
   *    直接不动，别把游标甩到 0 上去骗人。
   *  ★ ``x`` 传的是小马**左边界**（rail 坐标），游标线压小马中心：+PONY_W/2，
   *    否则看着像"游标在小马后面半个身位"，跟用户直觉对不上。 */
  let _cursorSec = -1;      // 上次写进 label 的秒数，避免每帧白写 textContent
  function paintRulerCursor(x) {
    if (!ruler || !rulerCursor) return;
    const hit = rulerAtRailX(x + PONY_W / 2);   // 对准小马中心
    if (!hit) return;
    const sec2 = Math.round(hit.sec * 10) / 10;
    if (sec2 !== _cursorSec) {
      _cursorSec = sec2;
      const label = rulerCursor.firstChild;
      if (label) label.textContent = Math.round(hit.sec) + "s";
    }
    rulerCursor.style.left = Math.round(hit.rulerX) + "px";
  }

  /** 时间线重绘。外层只负责把 renderInner 的异常接住并**显式报出来**。
   *
   *  ★ 为什么（2026-09-20 第 42 轮实测）：以前 render() 第一句是
   *    `segsRow.innerHTML = ""`，之后一段段 appendChild。只要**某一段**在构造
   *    途中抛异常，段块就永远缺在后面 —— 实测用户截图里「4 段的分镜只画出
   *    3 个段块、进度条还停在 0 / 0」，而且 onPack 的 catch 是空的、一个字
   *    都不报，看上去就像"pack 没注入"。
   *    现在：异常写进状态栏红字 + 控制台堆栈，且段块循环里每段独立兜底，
   *    一格坏掉不会再拖垮整排。 */
  /* ★ 重建签名 —— render() 的短路判据。
     renderInner() 会 `segsRow.innerHTML = ""` 再逐段重建：每个段块要建 DOM、
     要建 <video>（已渲染的段）、还要在 body 上挂一个 hover 浮层。渲染一跑
     几十分钟，事件（phase 心跳每 4s、segment_done、finish、refreshRendered）
     一直在调 render()，而**大多数时候段块的可见状态压根没变** —— 变的只有
     小马位置和状态栏文案，那两样本来就不走 render()。

     不短路的后果：每 4 秒把整排段块连同所有 <video> 元素销毁重建一次。
     <video> 被换掉 = 播放中断、重新缓冲，用户看段缩略图会看到画面反复闪；
     而 ComfyUI 的 /view 又不给强缓存，重建的 video 还会重新拉一遍字节。

     签名必须覆盖**所有会改变段块外观的输入**：段数与各自时长、已完成集合、
     当前段、已改待重渲集合、已渲染 URL（段落盘后缩略图要换）、run_segments
     勾选集。任何一项变了都必须重建，所以宁可多算几项也不能漏。 */
  function renderSignature() {
    const segs = state.segments();
    const parts = [
      "n" + segs.length,
      "d" + Array.from(doneSet).sort((a, b) => a - b).join(","),
      "a" + activeIndex,
      "r" + (state.runSetSig || ""),
      "g" + Array.from(state.dirtySegs || []).sort((a, b) => a - b).join(","),
      "z" + timelineZoom.toFixed(3),
    ];
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i] || {};
      parts.push(
        i + ":" + (seg.id || "") + ":" + (seg.new_seconds || 0) + ":"
        + (seg.handoff_seconds || 0) + ":" + (state.renderedUrl(i + 1) || ""));
    }
    return parts.join("|");
  }

  function render(force) {
    // 签名没变 = 段块外观一模一样，重建只会闪断 <video>，直接跳过。
    // force=true 用于「宁可重画一次也不要陈旧」的调用点。
    // ★ 签名只在 renderInner() **成功之后**才记：以前先记再画，任何一次
    //   段块渲染异常（某段数据坏 / 布局量测抛错）都会把签名钉在坏状态上，
    //   之后所有事件都被短路掉 —— 表面就是「时间线再也不更新、视频不回填」。
    const sig = renderSignature();
    if (!force && sig === _lastRenderSig) {
      /* ★ 短路不等于「什么都不做」。renderInner() 末尾除了重建 DOM，还做三件
       *   与段块无关的事；跳过重建就必须把它们补上，否则会留下"上一帧的残局"：
       *     · 空闲态把小马摆回已渲前沿（renderInner 末尾的 setPony(false)）——
       *       漏掉的话渲染刚停、小马还停在跑动的位置，用户看到"停了但马在跑"；
       *     · paintRuler() —— 标尺要在折叠/展开、节点拉宽后重排，而那两条
       *       路径正是"DOM 没变、标尺该变"的典型；
       *     · refit(node) —— 高度贴合。
       *   paintRail 在跑动中不能碰（小马位置归它自己的 rAF 管），这里只在
       *   空闲时动 setPony(false)，与 renderInner 的口径一致。 */
      if (!_running) { try { setPony(false); } catch (e) { /* 还没挂上 */ } }
      try { paintRuler(); } catch (e) { /* 折叠中会自行跳过 */ }
      try { refit(node); } catch (e) { /* 老版本没有 */ }
      return;
    }
    try {
      renderInner();
      _lastRenderSig = sig;   // 画成功了才算数，失败留着下次重试
    } catch (err) {
      console.error("[H3 Director] 时间线渲染失败：", err);
      status.textContent = "⚠ 时间线渲染失败：" + ((err && err.message) || err)
        + "　—— 详细堆栈见浏览器控制台。";
      status.className = "h3d-status is-error";
      node.setDirtyCanvas(true, true);
    }
  }
  let _lastRenderSig = null;
  // 本面板建在 body 上的 hover 浮层清单（每个已渲染段块一个）。
  // 登记在这里而不是靠全文档选择器清理：A 节点重画时不该删掉 B 节点的浮层。
  let _pops = [];

  function renderInner() {
    segsRow.innerHTML = "";
    railLine.innerHTML = "";
    railSpans = [];
    // 浮层挂在 body 上，重建段块时得顺手把上一批清掉，否则会越积越多。
    // ★ 用本面板自己登记的清单，而不是 `document.querySelectorAll(".h3d-pop")`
    //   —— 那是全文档扫描，而画布上每个 H3 节点都有一套浮层：A 节点重画时
    //   会把 B、C 节点正在显示的 hover 浮层一起删掉（用户正看着另一段的
    //   预览，它凭空消失）。范围收回到"本面板建的"，两边的问题一起消掉。
    _pops.forEach((el) => { try { el.remove(); } catch (e) { /* 已没了 */ } });
    _pops = [];
    const segs = state.segments();
    // 不再渲染会话名标签 —— 跟下面的「已渲 X / Y」进度条、§9 功能规划头部
    // 重复，且 session name 错了也只是时间线空、不会再误导操作。
    noteSess.textContent = "";
    noteSess.style.display = "none";

    if (!segs.length) {
      segsRow.appendChild(h("div", "h3d-empty",
        "还没有分镜 —— 先点「解析 PACK」"));
      barFill.style.width = "0%";
      barText.textContent = "0 / 0";
      tag.textContent = "";
      // ★ 渲染途中绝不在这里按停小马：这一段 render() 只是"没分镜可画"，
      //   不代表渲染结束。停由 finish / segment_done(末段) 负责。
      if (!_running) setPony(false);
      return;
    }

    // A5：从 run_segments 控件读当前选择集（集合语义："1,3,5-7"），
    //   用于段块勾选框的初始态。后端按 min(run_set) 自决定起点（首尾锚定耦合），
    //   界面只如实显示"勾了哪几段"。
    const runSet = parseRunSegments(readStr(node, "run_segments", ""), segs.length);

    /** 单段段块的构造。★ 抽成独立函数是为了让**每一段各自兜底**：
     *  以前整段逻辑直接写在 forEach 回调里，只要第 N 段一抛异常，后面就再也
     *  没有段块了 —— 实测"4 段的分镜只画出 3 个段块，进度条还停在 0 / 0"，
     *  看上去就像"pack 没注入"。现在一格坏掉只坏那一格（并在格子上写明），
     *  其余照常画完。 */
    function buildCell(seg, i) {
      const idx = i + 1;
      const done = doneSet.has(idx);
      const active = activeIndex === idx;
      const cell = h("div", "h3d-seg "
        + (active ? "is-active" : done ? "is-done" : ""));
      cell.dataset.index = String(idx);
      // 段宽按时长成比例 —— 时间线要反映时间。
      // ★ 第 40 轮：口径从"只算新增"改成"新增 + 锚定尾巴"（segTotalSec），
      //   也就是这一段落盘视频的真实长度（帧数 / fps 就是这个值）。
      //   标尺 paintRuler() 用同一个函数算宽度，尺子才能压在缩略图正上方。
      const grow = Math.max(0.55, segTotalSec(seg));
      cell.style.width = segWidthFor(grow) + "px";
      // ★ 第 27 轮：段块 tooltip 完全清空。
      //   之前这里写的是「段号 · 新增 Xs · 生成 Ys · 任务类型」——
      //   用户要求 hover 段块时**什么 tooltip 都不要弹**。
      //   信息不丢：段号在左上角 .no、时长在右下 .dur、状态在 .st 绿勾
      //   与 .dot 圆点 —— 全都在画面上，不依赖 tooltip。
      cell.removeAttribute("title");

      // 已渲染 → 用真实视频替换静态缩略图，并且在时间线上就循环播放
      const url = state.renderedUrl(idx);
      if (url) {
        const v = document.createElement("video");
        v.src = url;
        v.muted = true;
        v.loop = true;
        v.autoplay = true;
        v.playsInline = true;
        v.preload = "metadata";
        cell.appendChild(v);
        // 某些环境里 autoplay 属性不生效（省电模式 / 未交互），补一脚
        try { const pr = v.play(); if (pr && pr.catch) pr.catch(() => {}); }
        catch (e) { /* 播不动就当静态封面 */ }
      } else {
        const src = refThumbFor(seg);
        if (src) {
          const img = document.createElement("img");
          img.src = src;
          cell.appendChild(img);
        } else {
          cell.appendChild(h("div", "blank"));
        }
      }

      cell.appendChild(h("div", "no", seg.id));
      const st = h("div", "st "
        + (active ? "is-active" : done ? "is-done" : "is-todo"),
        active ? "●" : done ? "✓" : "○");
      cell.appendChild(st);
      // ★ 第 23 轮新增：参考图同款圆形渲染状态点（与 .st 字符绿勾并存）。
      //   .st 是右上角徽标，.dot 是左下角圆点——同一信息两种视觉语言，
      //   强化参考图与时间线两个区域的视觉一致性。
      const dot = h("div", "dot "
        + (active ? "is-active" : done ? "is-done" : "is-todo"));
      cell.appendChild(dot);
      // 「提示词已改、待重渲」角标：编辑分镜提示词后出现在段块上，提示这段
      // 需要重渲（缓存键含 prompt，重渲时后端会自动重烧该段及其后所有段）。
      if (state.dirtySegs && state.dirtySegs.has(idx)) {
        const dm = h("div", "dirty", "✎");
        // ★ 第 27 轮：tooltip 清空 —— 原说明含"提示词"字样，一律不弹。
        //   状态本身仍可见：段块琥珀描边 .is-dirty + 右上 ✎ 角标。
        cell.appendChild(dm);
        cell.classList.add("is-dirty");
      }
      // ★ 2026-12-05（第 7 轮 F-A）：质检不干净的段标 ⚠（右下角，躲开右上 ✎ 与
      //   .dur）。这段画面/声音照常交付，只是质检没放过它 —— 判决原本只写在控制台
      //   日志里，而日志会轮转，于是"重渲三次仍烧字"的段在时间线上看着和干净的
      //   段没两样。现在标记从 /h3/session 的 qc 来（ASCII 码，文案见 SEG_QC_TEXT）。
      const qcFlags = state.segQc && state.segQc.get(idx);
      if (qcFlags && qcFlags.length) {
        const qm = h("div", "qc", "⚠");
        qm.title = qcFlags.map(qcFlagText).join("；");
        cell.appendChild(qm);
        cell.classList.add("is-qc");
      }

      // A4：段块时长角标（新增时长），选中态（.is-plan-selected）下由 CSS 反白强调
      cell.appendChild(h("div", "dur", (seg.new_seconds || 0).toFixed(1) + "s"));

      // A5：段块勾选框（勾选=本次渲染这段；与选中=只看 区分）。写入 run_segments
      // 控件（后端按 "1,3,5-7" 解析），stopPropagation 避免触发段块选中/打开视频。
      //
      // ★ 第 36 轮：换成 <button type="button" role="checkbox" aria-checked>。
      //   原 <input type="checkbox"> 有几个坑：浏览器自动翻 checked +
      //   preventDefault 时机 + addEventListener click 的组合在不同 Chromium
      //   版本上行为不一致；用户报「勾不动 / 取消不了」就是这条链上的状态机
      //   没收敛。改成 button + aria-checked 后，状态完全自己掌控：点 → 我的
      //   handler 跑 → 算 next → setWidget + syncRunSegmentsToUI → aria-checked
      //   同步。没有浏览器原生 toggle，没有隐藏状态翻转，取消路径 100% 走我的代码。
      const chk = document.createElement("button");
      chk.type = "button";
      chk.setAttribute("role", "checkbox");
      chk.className = "run";
      // ★ 第 38 轮：集合语义 —— runSet 里有的段号 = 勾选。
      //   上一轮搞错成"起点/跟随"分层、把用户多选体验变成强制一串，
      //   用户反馈是想要"勾哪个就亮哪个"，不是"勾一个就自动亮一串"。
      //   后端会按 min(run_set) 自动选起点（首尾锚定耦合），我们这里只如实高亮用户的选择。
      const willRun = runSet.has(idx);
      chk.setAttribute("aria-checked", willRun ? "true" : "false");
      chk.dataset.run = willRun ? "on" : "";
      chk.title = willRun
        ? "已选：第 " + idx + " 段在本次渲染清单里。再点一次 = 取消（从清单移除）"
        : "加入本次渲染清单：把第 " + idx + " 段写进 run_segments 集合，"
          + "之后点工具栏「重渲已改段」会按这个集合触发。";
      cell.classList.toggle("is-run", willRun);

      // ★ 第 35 轮：抽出 syncRunSegmentsToUI —— widget 真值主导，所有改
      //   run_segments 的入口（段块 chk click + 工具栏"重渲已改段"按钮 + 后端
      //   回推）都走这一个出口同步视觉。否则工具栏按钮点了之后段块 chks 不动，
      //   用户以为"联动坏了"。chk click 和 toolbar 都直接调它。
      //
      // ★ 第 36 轮：chk 已是 <button> 而非 <input type="checkbox">，状态完全
      //   自己掌控 —— 没有浏览器原生 toggle，preventDefault 不再是必需的；
      //   但仍然留着以防万一（按下时也能阻断 form 提交等副作用）。
      chk.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        // ★ 第 38 轮：集合语义 —— 从 run_segments 集合里 toggle 当前段号，
        //   重新序列化为 "1,3,5-7" 写回 widget。勾哪个亮哪个，互不连带。
        //   后端 min(run_set) 会自动决定起点（首尾锚定耦合），与界面选择一致。
        const total = Number(segsRow.children.length) || 0;
        const set = parseRunSegments(readStr(node, "run_segments", ""), total);
        if (set.has(idx)) { set.delete(idx); }
        else { set.add(idx); }
        const serialized = Array.from(set).sort(function (a, b) { return a - b; }).join(",");
        setWidget(node, "run_segments", serialized);
        // 立即同步所有段块视觉（不等画布重绘）
        syncRunSegmentsToUI();
      });
      // 键盘：Space/Enter 切勾选（<button> 原生 click 已经会触发；这里留个
      //   keydown 兜底让 Enter/Space 都能切，preventDefault 防止页面滚动）。
      chk.addEventListener("keydown", (e) => {
        if (e.key === " " || e.key === "Enter") {
          e.preventDefault();
          chk.click();
        }
      });
      // ★ 第 39 轮：勾选框常驻（参考 ComfyUI_MiniMaxH3_Director 的 canvas 自绘位置）
      //   之前装进 .re-glass：hover 才显现，用户嫌麻烦（要"同时勾选多个不同分镜缩略图"得一个一个 hover）
      //   现在直接 cell.appendChild(chk)，绝对定位左下角 4px 常驻；
      //   .re-glass 只剩 ↻ 按钮，仍 hover 显现（防遮挡缩略图）。
      //   集合语义保持不变（toggle 段号 → Set → sort join），CSS/aria 与上轮一致。
      const reGlass = h("div", "re-glass");
      const bRe = h("button", "vact", "↻");
      bRe.title = "只重渲第 " + idx + " 段（首尾锚定，前段复用缓存）";
      bRe.onclick = (e) => { e.stopPropagation(); repairSegment(idx); };
      reGlass.appendChild(bRe);
      cell.appendChild(reGlass);
      // ★ 关键：chk 挂 cell 而不是 reGlass —— 由绝对定位 CSS 推到左下角常驻
      cell.appendChild(chk);

      // ── 缩略图与提示词一一对应 ────────────────────────────────────
      // 时间线原本只有画面，看不出这段讲什么。这里给每段常驻一行提示词摘要
      // （取该段最具信息量的字段，见 segBrief），并让整块可点选：
      // 选中后 .is-plan-selected 加深边框（样式见 CSS），提示词面板跟着联动。
      const _brief = segBrief(seg);
      // ★ 第 26 轮：段块上**完全不显示任何提示词文本**——
      //   之前的策略是「中文摘要画 .cap / 英文摘要写进 tooltip」，
      //   但用户明确要求「鼠标滑过禁止出现提示词」。
      //   hover 段块时画面只有 .re（"↻ 重渲该段"）按钮，干净。完整提示词
      //   在下面的「分镜提示词」面板里，那里才是正经入口。
      // ★ 第 27 轮：连 tooltip 也清空 —— 诊断文字也不再写进 cell.title。
      //   数据缺口信号只剩**红边 .is-noprompt**（纯视觉，不弹任何文字）。
      //   要查是哪段正文为空，看「分镜提示词」面板对应段（那里有明确的
      //   "本段没有解析到提示词正文" 占位，见 setPrompt 的 ta.placeholder）。
      if (!_brief) {
        cell.classList.add("is-noprompt");
      }
      cell.style.cursor = "pointer";
      cell.onclick = () => {
        // 走既有联动：state.planSelect 更新 state.planSelectedIndex 并触发
        // setPlanHighlight()，时间线与「功能规划」面板共用同一真相源，两边自动同步。
        // ★ 这里绝不能自行 add/remove .is-plan-selected —— 那会绕过真相源，
        //   让时间线高亮和面板选中各说各话。只在 planSelect 缺失时降级为纯视觉选中。
        if (state.planSelect) { state.planSelect(idx); return; }
        const prev = segsRow.querySelector(".h3d-seg.is-plan-selected");
        if (prev) prev.classList.remove("is-plan-selected");
        cell.classList.add("is-plan-selected");
      };
      // 借鉴融合：双击 = 新窗口打开完整视频；右键 = 段操作菜单。
      // mousedown 把焦点交回 segsRow，保证点完段块能直接用 ←→ 连续键盘操作。
      cell.onmousedown = () => {
        try { segsRow.focus({ preventScroll: true }); } catch (e) {}
      };
      cell.ondblclick = (e) => {
        e.stopPropagation();
        if (url) { try { window.open(url, "_blank"); } catch (err) {} }
      };
      cell.oncontextmenu = (e) => {
        // 第 26 轮：右键菜单整体移除 —— 仅 preventDefault 屏蔽浏览器原生菜单，
        // 不再触发任何东西。段块所有交互入口：单选 / 双击 / hover-.re。
        e.preventDefault();
        e.stopPropagation();
      };

      // hover 视频预览：浮层挂在 <body> 下（不是段块里）—— 面板长在节点内部，
      // 祖先容器带 overflow / transform，absolute 会被裁、fixed 会被带偏，
      // 只有挂到 body 才是真正的视口定位。坐标按段块的屏幕位置现算。
      if (url) {
        const pop = h("div", "h3d-pop is-body");
        const pv = document.createElement("video");
        pv.src = url;
        pv.muted = false;          // 悬停是"要看这一段"，给声音
        pv.loop = true;
        pv.playsInline = true;
        pv.controls = true;        // 悬停时也能拖进度 / 暂停
        pv.preload = "auto";
        pop.appendChild(pv);
        const meta = h("div", "meta",
          seg.id + " · 第 " + idx + " 段 · 新增 "
          + (seg.new_seconds || 0).toFixed(1) + "s");
        meta.appendChild(h("span", "tip", "点击段块 = 新窗口打开完整视频"));
        pop.appendChild(meta);
        document.body.appendChild(pop);
        _pops.push(pop);          // 登记到本面板清单，重建时只清自己那批
        cell.addEventListener("mouseenter", () => {
          const r = cell.getBoundingClientRect();
          // 浮层默认向正上方弹；上方顶到屏幕外就翻到段块下方
          const above = r.top - 8;
          const flip = above < 240;
          pop.style.left = Math.round(r.left + r.width / 2) + "px";
          pop.style.top = Math.round(flip ? r.bottom + 8 : above) + "px";
          pop.style.transform = flip
            ? "translate(-50%, 0)" : "translate(-50%, -100%)";
          pop.classList.add("is-on");
          try { pv.currentTime = 0; pv.play().catch(() => {}); } catch (e) {}
        });
        cell.addEventListener("mouseleave", () => {
          pop.classList.remove("is-on");
          try { pv.pause(); } catch (e) {}
        });
      }

      // 有视频 → 切换「功能规划」版块到这一段（plan 面板右栏会
      // 渲染带控件的 video，左栏显示对应提示词）；
      // 没渲染 → 同上 + 右栏显示首帧占位图。
      // 老逻辑「打开完整视频」改成 hover 弹层（仍在）+ 「功能规划」右栏
      // 的 controls；「单段重渲」改成 hover 弹出来的"↻ 重渲该段"按钮。
      cell.onclick = () => state.planSelect && state.planSelect(idx);
      segsRow.appendChild(cell);

      // 轨道：暗虚线打底 + 亮实线填充（小马跑到哪儿填到哪儿，与段块同宽）
      const rl = h("div", "h3d-rail-seg");
      rl.style.width = segWidthFor(grow) + "px";
      rl.appendChild(h("i", "base"));
      rl.appendChild(h("i", "fill"));
      railLine.appendChild(rl);
      railSpans[idx - 1] = rl;
    }

    segs.forEach((seg, i) => {
      try {
        buildCell(seg, i);
      } catch (err) {
        // 一格坏掉不能让整排消失。画出"失败格"占位，并把原因写在 title 上，
        // 同时打到控制台 —— 以前这里没有兜底，异常直接冒到 onPack 的空 catch，
        // 界面上留下"少了几格"的残骸而没有任何解释。
        console.error("[H3 Director] 第 " + (i + 1) + " 段块渲染失败：", err);
        const grow = Math.max(0.55, segTotalSec(seg));
        const bad = h("div", "h3d-seg is-bad");
        bad.dataset.index = String(i + 1);
        bad.style.width = segWidthFor(grow) + "px";
        bad.appendChild(h("div", "no", (seg && seg.id) || ("S" + (i + 1))));
        bad.appendChild(h("div", "dur", "渲染失败"));
        bad.title = "这一段块渲染失败：" + ((err && err.message) || err)
          + " —— 详细堆栈见浏览器控制台";
        segsRow.appendChild(bad);
        const rl = h("div", "h3d-rail-seg");
        rl.style.width = segWidthFor(grow) + "px";
        rl.appendChild(h("i", "base"));
        rl.appendChild(h("i", "fill"));
        railLine.appendChild(rl);
        railSpans[i] = rl;
      }
    });

    const total = segs.reduce((a, s) => a + (s.new_seconds || 0), 0);
    const pct = Math.round((doneSet.size / segs.length) * 100);
    barFill.style.width = pct + "%";
    // 数字自解释 —— 不加前缀 "4 / 6" 容易被读成"当前在第 4 段（共 6）"，
    // 跟状态栏里"第 5/6 段"撞到一起。明确写"已渲"后与状态栏分工清晰。
    // ★ 第 40 轮：这里的 total 只累加 new_seconds（锚定尾巴是重放，成片里
    //   不算新内容），所以标尺末端的"总时长"会比这里大一截（多了各段
    //   handoff）。加"成片"二字，两个数字就不会被当成互相矛盾。
    barText.textContent = "已渲 " + doneSet.size + " / " + segs.length
      + " · 成片 " + total.toFixed(1) + "s";
    tag.textContent = doneSet.size === segs.length ? "✓ 完成"
      : "已渲 " + doneSet.size + "/" + segs.length;
    tag.className = "h3d-tag "
      + (doneSet.size === segs.length ? "is-ok" : "");

    // 轨道重画：已渲=亮实线铺满，当前段按小马当前跑到的比例画，未渲=暗虚线。
    // ★ 跑着的时候用 _progress（小马当下的位置）重画，**不能写死 0** ——
    //   render() 会把段块 DOM 整个重建，写死 0 就等于每来一个进度事件都把当前段
    //   已经长出来的实线清零（实测表现为"实线反复闪断"）。
    if (_running) paintRail(_progress); else setPony(false);
    paintRuler();   // A2：标尺刻度随段数 / 宽度重排
    maybeAutoFit(); // pack 换版本（段数/总时长变了）时把整条轴铺进视口
    refit(node);   // 段数/进度变了，时间线块会换行，节点高度跟着贴合
    if (state.onTimeline) state.onTimeline();
  }

  /* ★ 段完成即刷新（第 20 轮）：后端 segment_done 事件**不带**视频 url，
     前端必须重拉 /h3/session 才知道这一段已经落盘 —— 时间线才能把参考图
     换成真实的分段视频。原来只在「最后一段完成」时才拉，于是：
       · 整条渲染跑到一半时，已完成的段仍挂着参考图；
       · 单段修复（total=1 之外的情形）压根不触发。
     多次事件合并成一次请求 —— 只做合流、不设上限，保证最后一次一定发出去。 */
  let _refreshTimer = null;
  let _sessionReqSeq = 0;
  let _statusTimer = null;
  let _statusInFlight = false;
  let _lastStatusState = "";
  // 连续拉不到 /h3/status 的次数。后端进程没了的时候 fetch 直接 reject，
  // 老代码只在 !_running 时 console.warn 一句，渲染中（_running=true）则**完全静默**：
  // 于是小马停在原地、文案停在最后一次 segment_start，用户看到的是"UI 卡死"，
  // 而真相是"ComfyUI 已经不在了"（2026-12-06 那次报的就是这个）。
  let _statusFails = 0;
  // 5s 一跳，4 次 ≈ 20s 才定性 —— 短时间的 HTTP 抖动、整页 GC 卡顿不该误报。
  const STATUS_FAIL_LIMIT = 4;
  let _lastSessionName = "";
  let _visHandler = null;
  function scheduleRefreshRendered(delay) {
    if (_refreshTimer) clearTimeout(_refreshTimer);
    _refreshTimer = setTimeout(() => {
      _refreshTimer = null;
      refreshRendered();
    }, typeof delay === "number" ? delay : 400);
  }

  /** 把 /h3/session 的返回灌进 state.rendered / doneSet。
   *
   *  ``total`` 是面板当前分镜段数。磁盘段号是**渲染顺序号**，与面板段序号同义
   *  的前提是 PACK 版本没变；用户改过 PACK（切分点漂移）后，磁盘 21 段 vs
   *  面板 20 段，seg_NN 与面板第 NN 段不再对应 —— 直接把 index 灌进
   *  rendered/doneSet 会 dual bug：越界的第 21 段成"幽灵已渲"（进度条虚高），
   *  而 1..20 的视频其实是旧版的张冠李戴。幽灵段在这里剔除；张冠李戴无法
   *  在无 manifest 时自动纠正（manifest 可能已被清理扫掉），由 drift 警示
   *  明确告知用户"缩略图可能错位，需重跑该会话"。
   *
   *  ★ 刷新与「断点渲染」按钮原本各写了一份同样的三行（取 url → 拼缓存键 →
   *    填 doneSet），两处都还在拼 ``Date.now()``。合成一处后缓存键只有一种
   *    口径，mtime 键改一次两处同时生效 —— 不会再出现「刷新后视频是新的、
   *    点断点又退回旧缓存」这种前后不一致。
   */
  function absorbSession(data, total) {
    const rows = data.segments || [];
    const limit = (typeof total === "number" && total > 0) ? total : Infinity;
    state.rendered.clear();
    state.segQc.clear();
    const idxs = [];
    let dropped = 0;
    rows.forEach((s) => {
      // 质检判决与"这段渲好没渲好"是两回事，所以在两道剔除门**之前**收：0 字节的
      // 壳子与越界幽灵段也留个标记。段块只在面板真有这一段时才画角标，多出来的
      // 键读不到，不会串号。
      if (Array.isArray(s.qc) && s.qc.length) state.segQc.set(s.index, s.qc);
      // ★ 2026-12-05（第 6 轮 N3）：0 字节的是"崩在编码中途"留下的壳子，不算已渲。
      //   /view 本来就不服务空文件，把它算进来只是多一个坏播放器 + 断点续渲跳过它。
      //   `size` 这个键在 contracts/api.py 里登记的就是这条判据（"0 字节坏片一眼
      //   能看出来"），以前没人读。缺 size 的旧后端按原样处理，不改变行为。
      if (!s.url || s.size === 0) return;
      if (s.index > limit) { dropped++; return; }   // 幽灵段：磁盘有、面板没有
      state.rendered.set(s.index,
        s.url + "&t=" + (s.mtime != null ? s.mtime : "0"));
      idxs.push(s.index);
    });
    doneSet = new Set(idxs);
    const drift = !!data.drift;
    if (drift || dropped) {
      console.warn("[H3 Director] 段数漂移：磁盘 %d 段 vs 当前分镜 %d 段"
        + "（改了 PACK？切分段 a/b 会改变段号对应）。%s"
        + (dropped ? "已剔除 " + dropped + " 个越界段。" : ""),
        Number(data.disk_count || rows.length), Number.isFinite(limit) ? limit : -1,
        "缩略图与标尺/段号可能错位 —— 需要对齐就重跑该会话"
        + "（段缓存按内容判定，会自动从变化段起重渲）。");
    }
    // ★ 2026-10-18：渲染途中磁盘段数按 1..N 递增是**正常进度**——首渲从
    //   0 涨到 planned 全程 disk != planned，后端 drift 判据（两边都非空
    //   才比对）放行的 1..N vs planned 不该误报成「PACK 改过」。常驻横幅
    //   只在空闲时亮：进行中的计数差距由进度条自己说。console.warn 仍照实。
    //   disk_count==0 一并挡掉：磁盘上没有已渲段，「缩略图错位」无从谈起
    //   （ComfyUI 重启前旧后端判据仍会对 0 段置 drift，这条前端门刷新即生效）。
    const diskN = (data.disk_count != null ? data.disk_count : rows.length);
    const showDrift = drift && !_running && diskN > 0;
    panelDriftHint = showDrift
      ? ("⚠ 磁盘 " + diskN
         + " 段 ≠ 当前分镜 " + (Number.isFinite(limit) ? limit : "?")
         + " 段（PACK 改过？）：已渲缩略图与段号可能错位，重跑该会话可对齐")
      : "";
    // ★ 2026-12-05（第 7 轮 F-A）：质检不干净的段。判决原本只进控制台日志，而
    //   日志按大小轮转 —— 「重渲三次仍烧字」的段和干净的段在面板上一模一样。
    //   这里只列面板真有的一段（越界的不喊），标记文案见 SEG_QC_TEXT。
    const qcIdx = Array.from(state.segQc.keys())
      .filter((i) => i > 0 && i <= limit).sort((a, b) => a - b);
    panelQcHint = qcIdx.length
      ? ("⚠ 第 " + qcIdx.join("、") + " 段质检没通过（段块右下角 ⚠ 写了哪一项）："
         + "画面照常交付，需人工复核或单独重渲这几段")
      : "";
    // 时间线区域内的常驻横幅：状态栏提示会被后续文案覆盖，这里躲不掉
    if (driftBar) {
      // 段数错位排在质检前：错位时段块对的是另一段的内容，⚠ 打在哪一段都不可信。
      const barText = panelDriftHint || panelQcHint;
      if (barText) {
        driftBar.textContent = barText;
        driftBar.style.display = "";
      } else {
        driftBar.style.display = "none";
        driftBar.textContent = "";
      }
    }
  }

  /** 拉一次 /h3/session，把「磁盘上已渲好的段」同步进时间线。
   *
   *  ``silent`` = 只更新缩略图/计数，不改状态栏文案（给 finish 收尾用，
   *  免得把「✓ 全部完成」覆盖成「✓ 刷新：…」）。
   *
   *  ★ 视频 URL 用后端下发的 ``mtime`` 做缓存键，**不再**拼 ``Date.now()``。
   *    mtime 只在这一段被真正重渲时才会变：内容不变 → URL 不变 → 浏览器
   *    命中缓存、``<video>`` 也不必重建（时间线 render() 的签名因此稳定，
   *    分段视频不会每 4 秒闪一次）。重渲那一段 mtime 变 → URL 变 → 破缓存
   *    生效，用户照样立刻看到新画面。这就是破缓存该有的粒度。
   *  ★ ``segs`` 参数（2026-10-14）：把面板当前段数带给后端做段数漂移探测，
   *    见 absorbSession。丢这个参数 = 放弃幽灵段剔除与 drift 警示。
   */
  async function refreshRendered(silent) {
    const req = ++_sessionReqSeq;
    try {
      const planned = state.segments();
      const res = await api.fetchApi(
        "/h3/session?name=" + encodeURIComponent(sessionName())
        + "&segs=" + encodeURIComponent(planned.length));
      if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "网络错误"));
      const data = await res.json();
      const currentSession = sessionName();
      if (data && data.ok === false && data.error_code === SESSION_NOT_FOUND) {
        // ★ 与正常分支一样必须有序号守卫：这条分支会**清空** state.rendered /
        //   doneSet / state.done。若一次更早的请求（旧会话名）晚返回，撞上用户
        //   已经切到新会话且新请求先返回了数据，旧响应会把新会话的进度抹成 0 —
        //   — 面板显示「已渲 0/Y」，用户以为要重渲整条链。
        //   序号守卫让过期响应只被丢弃，不碰任何共享状态。
        if (req !== _sessionReqSeq) return;
        if (currentSession !== _lastSessionName) {
          state.rendered.clear();
          doneSet = new Set();
        }
        _lastSessionName = currentSession;
        state.done = 0;
        absorbSession({ segments: [], done: 0, disk_count: 0 }, planned.length);
        render();
        if (!silent && !_running) setPony(false, "尚无已渲分段，可从第 1 段开始");
        return;
      }
      if (!data || data.ok === false) {
        throw new Error((data && data.error) || "服务端未返回会话数据");
      }
      _lastSessionName = currentSession;
      if (req !== _sessionReqSeq) return;
      state.done = Number(data.done || 0);
      absorbSession(data, planned.length);
      render();
      if (silent || _running) return;
      const segs = state.segments();
      if (panelDriftHint || panelQcHint) {
        // 段数错位优先：错位时段块对的是另一段的内容，⚠ 打在哪一段都不可信。
        setPony(false, panelDriftHint || panelQcHint);
        return;
      }
      setPony(false, segs.length
        ? "✓ 刷新：已渲 " + doneSet.size + " / " + segs.length + " 段"
        : "✓ 刷新：磁盘上没有已完成的段");
    } catch (e) {
      if (req !== _sessionReqSeq) return;
      const msg = (e && e.message) || String(e);
      console.error("[H3 Director] 会话同步失败：", e);
      h3PackToast("error", "会话同步失败", msg + "；已保留上次结果，可稍后重试。");
      if (!_running) setPony(false, "⚠ 会话同步失败：" + msg.slice(0, 100));
    }
  }

  async function refreshStatus() {
    if (_statusInFlight || !sec.isConnected) return;
    _statusInFlight = true;
    try {
      const res = await api.fetchApi(
        "/h3/status?node_id=" + encodeURIComponent(node.id)
        + "&name=" + encodeURIComponent(sessionName()));
      if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "网络错误"));
      const data = await res.json();
      if (!data || data.ok === false) throw new Error((data && data.error) || "状态不可用");
      _statusFails = 0;
      const signature = [data.state, data.prompt_id, data.node_id].join("|");
      if (data.active) {
        // ★ `_running` 只代表"我们打算跑"，不代表 rAF 还在跑：背景标签页会冻结 rAF，
        //   帧里任何一次抛错也会把递归调度掐断（见 `_lastFrameAt`）。后端说在渲、
        //   这里却几分钟没落过一帧 —— 那就按"停过"处理，把动画重新拉起来，否则
        //   用户看到的是一条永久静止的小马（第 8 轮报的「小马不动了」）。
        //   reduced-motion 走的是 1 Hz 步进，`stepTick()` 同样会更新 `_lastFrameAt`，
        //   所以这里不需要为它开特例：步进器万一死了（setInterval 被节流/打断），
        //   这一样能把它的时钟救回来。
        const stalled = _running && (gaitClock() - _lastFrameAt > 6000);
        if (!_running || stalled) {
          activeIndex = data.repair_segment > 0 ? data.repair_segment : -1;
          render();
          setPony(true, stalled ? "▶ 进度动画已重连 · 任务正在渲染"
            : (data.state === "queued"
              ? "⏳ 已恢复：任务仍在队列中"
              : "▶ 已恢复：任务正在渲染"));
        }
        if (signature !== _lastStatusState) {
          setPonyText(data.state === "queued"
            ? "⏳ 已排队 · 任务 " + String(data.prompt_id || "").slice(0, 8)
            : "▶ 正在渲染 · 任务 " + String(data.prompt_id || "").slice(0, 8));
        }
        scheduleRefreshRendered(250);
      } else if (_running) {
        activeIndex = -1;
        render();
        // state 的取值集合由后端 history_state() 决定（success / error /
        // interrupted / unknown，外加在跑的 running / queued）。后端过去把
        // "用户点取消"也归到 error，所以这里显示过「渲染失败」；现在 interrupted
        // 是真的会下发的一档。"cancelled" 从来没有哪个生产者发过，删掉。
        const label = data.state === "error" ? "渲染失败"
          : data.state === "interrupted" ? "已中断"
          : data.state === "success" ? "全部完成" : "执行结束";
        setPony(false, label + " · 已渲 " + doneSet.size + " 段，可点「断点渲染」继续");
        scheduleRefreshRendered(0);
      }
      _lastStatusState = signature;
    } catch (e) {
      _statusFails++;
      const msg = String((e && e.message) || e || "未知").slice(0, 60);
      if (!_running) {
        console.warn("[H3 Director] 运行状态恢复失败：", e);
      } else if (_statusFails === STATUS_FAIL_LIMIT) {
        // 定性：后端问不到答案，进度就不能再"装作在跑"。小马按实况停到
        // 已渲前沿，把原因写在状态栏里；之后任意一次 /h3/status 成功都会由
        // data.active 分支重新拉起动画（"▶ 已恢复"），无需用户刷新页面。
        console.warn("[H3 Director] 连续 " + _statusFails + " 次拉不到 /h3/status：", e);
        activeIndex = -1;
        render();
        setPony(false, "⚠ 后端无响应（连续 " + _statusFails + " 次 · " + msg
          + "）：无法确认任务是否还在跑 —— 多半是 ComfyUI 已退出。"
          + "已渲 " + doneSet.size + " 段还在盘上，服务起来后点「断点渲染」继续");
        h3PackToast("error", "后端无响应",
          "连续 " + _statusFails + " 次问不到 /h3/status（" + msg
          + "）。进度动画已按实况停住；若 ComfyUI 控制台窗口已关闭，重新启动后点「断点渲染」继续。");
      }
    } finally {
      _statusInFlight = false;
    }
  }

  function startStatusWatch() {
    if (_statusTimer) return;
    refreshStatus();
    _statusTimer = setInterval(() => {
      if (!sec.isConnected || document.hidden) return;
      refreshStatus();
    }, 5000);
    // 标签页在后台时上面那一跳是空转的（浏览器同时也会冻结 rAF），所以切回前台
    // 的这一刻必须立刻补一次，否则用户看到的是"切回来小马还停在几分钟前的位置"。
    if (!_visHandler) {
      _visHandler = () => {
        if (document.visibilityState !== "visible" || !sec.isConnected) return;
        _statusFails = 0;
        refreshStatus();
        scheduleRefreshRendered(0);
      };
      document.addEventListener("visibilitychange", _visHandler);
    }
  }

  async function queueDirector(message) {
    setPony(true, message);
    /* ★ 第 8 轮：`queuePrompt()` 的**返回值**不能单独当"接受 / 拒绝"判据。
       新版前端（2026-12 的 Vue 重写队列）的实现是先 `app.queueItems.push(...)`，
       **然后**如果队列泵正在跑就 `return false` —— 这个 false 的意思是"泵已经在处理
       了，你不用管"，任务**已经排上了**。老写法把它读成"未接受任务"，于是在渲染进行
       中点「断点渲染 / 全部渲染 / 重渲已改段 / 单段修复」= 报一条假错误 + 把小马按停
       + 界面看上去什么都没发生（用户报的「点了断点渲染不动」）。
       判据换成看队列条目有没有变长：变长 = 已入队；`return false` 且没变长才是真拒绝
       （现在唯一已知的真拒绝是 `trigger_source === "auto_queue"` 那条早退，它在 push
       **之前**返回）。老前端没有 `queueItems` 时退回原判断，不至于把成功当失败。 */
    const qBefore = (app && Array.isArray(app.queueItems)) ? app.queueItems.length : -1;
    let accepted = null;
    let queueErr = null;
    try {
      accepted = await app.queuePrompt(0, 1);
    } catch (e) {
      queueErr = e;
    }
    const qAfter = (app && Array.isArray(app.queueItems)) ? app.queueItems.length : -1;
    const enqueued = qBefore >= 0 ? qAfter > qBefore : accepted !== false;
    if (queueErr || (!enqueued && accepted === false)) {
      const msg = queueErr ? ((queueErr && queueErr.message) || String(queueErr))
        : "ComfyUI 未接受任务，请检查缺失节点或参数";
      /* 顺序要紧：先按真实状态决定动画，再报错文。渲染其实还在跑时**不该**把小马
         按停（这次的假错误正是这么把动画弄"死"的），refreshStatus 会按后端的
         active 重新拉起；拿不到状态才落到 ⚠ 空闲文案。 */
      setPony(false, "⚠ 排队失败：" + String(msg).slice(0, 120));
      h3PackToast("error", "任务未加入队列", msg);
      refreshStatus();
      refreshRendered(true);
      return false;
    }
    startStatusWatch();
    return true;
  }

  /* 单段修复：直接驱动本 Director 的 repair_segment 控件，只重渲那一段。
     复用后端 H3RepairSegmentNode 的首尾锚定逻辑，写回同一会话并更新 manifest，
     再走统一的拼接 / 时间线收尾。跑完自动复位为 0，不影响下次整条渲染。 */
  async function repairSegment(index) {
    const w = findWidget(node, "repair_segment");
    if (!w) {
      setPony(false, "⚠ 本 Director 没有「单段修复」控件，请更新 H3Director 节点");
      return;
    }
    const sess = sessionName();
    w.value = index;
    if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    await queueDirector("⏳ 已排队：重渲第 " + index + " 段（"
      + (sess || "自动：最新一版") + "）");
    setTimeout(() => {
      // 还原：避免下一次整条渲染时只渲了一段
      if (w && w.value === index) w.value = 0;
      if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    }, 2000);
  }

  // 全部渲染：force-all（resume=false）排队
  async function fullRender(e) {
    if (e) e.stopPropagation();
    const w = findWidget(node, "resume");
    if (w) w.value = false;
    if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    await queueDirector("▶ 已排队：全部渲染（忽略缓存，整条重渲）");
    setTimeout(() => {
      if (w && w.value === false) w.value = true;
      if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    }, 2000);
  }
  btnFull.onclick = fullRender;
  /* 断点渲染：先问后端「这个会话在磁盘上渲到第几段」，再按 resume=true 排队。
     进度取自 output\h3_continuous\<会话>\ 下真实存在的 seg_NN.mp4，而不是
     manifest —— manifest 可能比磁盘落后（少记了已经渲好的段），后端这次会
     按磁盘补齐记录，那些段就不再重烧。 */
  async function resumeRender(e) {
    if (e) e.stopPropagation();
    let done = 0;
    try {
      const segs = state.segments();
      const res = await api.fetchApi(
        "/h3/session?name=" + encodeURIComponent(sessionName())
        + "&segs=" + encodeURIComponent(segs.length));
      if (!res || !res.ok) throw new Error("HTTP " + (res ? res.status : "网络错误"));
      const data = await res.json();
      if (!data || data.ok === false) {
        const e = new Error((data && data.error) || "状态不可用");
        // 错误码挂在 Error 上带到 catch：那边要区分"这个会话确实还没渲过"和
        // "后端真的读不到"，靠正则匹配那句给人看的中文是契约错位。
        e.code = (data && data.error_code) || "";
        throw e;
      }
      done = Number(data.done || 0);
      state.done = done;
      absorbSession(data, segs.length);
      render();
      if (panelDriftHint || panelQcHint) {
        // 段数错位优先：错位时段块对的是另一段的内容，⚠ 打在哪一段都不可信。
        setPony(false, panelDriftHint || panelQcHint);
      }
    } catch (err) {
      const msg = (err && err.message) || String(err);
      if ((err && err.code) === SESSION_NOT_FOUND) {
        done = 0;
        state.rendered.clear();
        doneSet = new Set();
        absorbSession({ segments: [], done: 0, disk_count: 0 }, state.segments().length);
        render();
      } else {
        setPony(false, "⚠ 无法确认断点：" + msg.slice(0, 100));
        h3PackToast("error", "断点渲染已取消", "读取会话失败，未清空现有进度：" + msg);
        return;
      }
    }

    const total = (state.segments() || []).length || 0;

    // ★ 第 21 轮：断点 = 从磁盘上的 last done 段接着渲。
    //   run_segments / repair_segment 若有残留值（来自「重渲已改段」或时间线
    //   勾选框），后端会按「选择渲染段」或「单段修复」走 —— 表面上点的是「断点」，
    //   实际渲的是另一个子集。这是用户报「断点渲染逻辑错了」的根本原因：
    //   之前没清这两个 widget，所以一键断点从来都跑不出预期的"从 last done 继续"。
    //   ★ 修这个的同时把它们清空，再同步段块视觉，免得下次还残留。
    const wSeg = findWidget(node, "run_segments");
    if (wSeg && wSeg.value !== "") { wSeg.value = ""; }
    const wRepair = findWidget(node, "repair_segment");
    if (wRepair && wRepair.value !== 0) { wRepair.value = 0; }
    syncRunSegmentsToUI();   // 段块 chks 同步：去掉勾选

    const w = findWidget(node, "resume");
    if (w) w.value = true;
    if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    await queueDirector(done > 0
      ? "↻ 断点渲染：已识别 " + done + " 段，从第 " + (done + 1) + " 段继续"
        + (total ? "（共 " + total + " 段）" : "")
      : "↻ 断点渲染：磁盘上没有已完成的段，从第 1 段开始");
    setTimeout(() => {
      // 断点本来就是默认；万一用户事先把它关过，这里还原
      if (w && w.value !== true) w.value = true;
      if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    }, 2000);
  }
  btnResume.onclick = resumeRender;

  /* 只重渲编辑过提示词的选中段；未选中段通过双端锚定原样复用。 */
  async function rerunDirty(e) {
    if (e) e.stopPropagation();
    const dirty = Array.from(state.dirtySegs || []).filter((i) => i > 0);
    if (!dirty.length) {
      setPony(false, "没有「已改待重渲」的段 —— 先在分镜提示词框里改内容");
      return;
    }
    const sorted = dirty.slice().sort(function (a, b) { return a - b; });
    const total = (state.segments() || []).length || 0;
    setWidget(node, "run_segments", sorted.join(","));
    syncRunSegmentsToUI();
    const w = findWidget(node, "resume");
    if (w) w.value = true;
    if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    await queueDirector("↻ 已排队：只重渲第 " + sorted.join(",") + " 段"
      + "（共 " + sorted.length + " 个已改段"
      + (total ? "，时间线共 " + total + " 段" : "")
      + "；未选中段原样复用）");
    setTimeout(() => {
      if (w && w.value !== true) w.value = true;
      if (node.setDirtyCanvas) node.setDirtyCanvas(true, true);
    }, 2000);
  }
  btnRerunDirty.onclick = rerunDirty;

  btnRefresh.onclick = (e) => { e.stopPropagation(); refreshRendered(); };

  /* Director 进度推送 */
  function timelineIndexForEvent(d) {
    const explicit = Number(d.timeline_index);
    if (explicit >= 1) return explicit;
    const segs = state.segments() || [];
    const shotId = String(d.shot_id || "").trim();
    if (shotId) {
      const found = segs.findIndex((seg) => String(seg.id || "").trim() === shotId);
      if (found >= 0) return found + 1;
      const numbered = shotId.match(/^第\s*(\d+)\s*镜$/);
      if (numbered && Number(numbered[1]) <= segs.length) return Number(numbered[1]);
    }
    const index = Number(d.index);
    return index >= 1 && index <= segs.length ? index : -1;
  }

  function timelineProgressHandler(ev) {
    const d = ev.detail || {};
    if (String(d.node_id) !== String(node.id)) return;
    if (d.event === "plan") {
      // 后端会把磁盘上已有的段数（done_count）一起推过来。断点模式下如果
      // 只清零 doneSet，进度条会从「已渲 4/6」瞬间掉回「已渲 0/6」再慢慢
      // 往上爬 —— 而且爬得还不对（被清掉的 4 段永远不会被加回来）。
      // 优先用后端下发的真实段号列表（含中间缺段时后面的孤立段），这样跟
      // /h3/session 的 segments 口径一致，刷新面板时「已渲 X/Y」不会跳变。
      // 老后端没这个字段时退回 1..done_count。
      if (d.done_indices && d.done_indices.length) {
        doneSet = new Set(d.done_indices);
      } else {
        doneSet = new Set();
        const n = Number(d.done_count || 0);
        for (let i = 1; i <= n; i++) doneSet.add(i);
      }
      activeIndex = -1;
      _trueProgress = null;      // 新一版规划：上一版的采样进度不能带到这一段上
      render();
      /* `recovered` = manifest 里靠**磁盘补齐**的段数
       * （它们没有原始缓存键，只能按
       * 段长/链条完整性判复用）。这个数字原先只进运行报告，面板不读 → 用户看到
       * 「已渲 4/6」并不知道其中 2 段是补出来的，等它们被重渲时完全没有心理准备。 */
      setPony(true, "准备渲染 " + d.total + " 段"
        + (Number(d.recovered || 0)
          ? "（磁盘补齐 " + d.recovered + " 段：没有原始缓存键，段长对不上就重渲）"
          : "") + "…");
    } else if (d.event === "segment_start") {
      /* ★★ 不再把这一段从 doneSet 删掉（2026-09-20 第 44 轮，断点渲染）。
       *
       * 旧行为：`doneSet.delete(d.index)` —— 理由是"这一段正在渲，不该同时算已渲"。
       * 但它带来的后果是**进度倒退**：plan 刚广播「已渲 3/4」，紧接着
       * segment_start(1) 就把它删成「已渲 2/4」，段块上的 ✓ 也一起消失。
       * 磁盘上 seg_01.mp4 明明还在，用户看到的就是"面板把已完成状态弄丢了"
       * （实测截图：已渲 2/4，S01 无 ✓ 却带着绿框在渲）。
       *
       * 「正在重渲」这件事由 activeIndex（段块高亮 + 状态栏「第 N/M 段」）表达
       * 已经足够，不必靠删计数 —— 两个信息本来就不冲突：**磁盘上有** 和
       * **本次正在重做** 是两回事，各自如实显示即可。
       * 真渲完时 segment_done 会再 add 一次，计数不会错。 */
      const timelineIndex = timelineIndexForEvent(d);
      const wasDone = doneSet.has(timelineIndex);
      activeIndex = timelineIndex;
      // 上一段留下的采样进度必须清掉：不清的话新段在第一个 phase 事件到达前
      // 会顶着"上一段 100%"的实线，读起来像"这段一秒就渲完了"。
      _trueProgress = null;
      render();
      // 视口跟随：正在渲的这段搬进视口中央（它在视口外的话，小马/游标/高亮
      // 全都看不见 —— 用户看到的就是"没有动态跟随"）
      if (timelineIndex >= 1) scrollSegIntoView(timelineIndex);
      /* ★ 2026-12-05（第 5 轮排查 F16）：后端在 segment_start 里一直带
       *   `resume_note`（= 日志那行「本次不复用 —— …」，出自 `_why_not_reused`），
       *   面板却一个字都没读。于是勾了「断点续渲」却整条重渲时，用户看到的是
       *   「已渲 3/6 · 正在跑第 4 段」这种**没有任何理由**的重做，只能去翻日志；
       *   而最典型的原因（参考图被压成 32×32 → digest 全变）恰恰是日志里才有的。
       *   只在磁盘上本来有这一段时说 —— 全新的一段没什么好解释的，报出来是噪音。 */
      setPony(true, "第 " + d.index + "/" + d.total + " 段 · " + d.shot_id
        + " · " + d.frames + " 帧 · " + (d.task || "")
        + " · 参考图 " + d.refs + " 张"
        + (wasDone ? (" · 重渲已渲段"
          + (d.resume_note ? "（" + d.resume_note + "）" : "")) : ""));
    } else if (d.event === "segment_done") {
      const timelineIndex = timelineIndexForEvent(d);
      const shotPart = Array.isArray(d.shot_part) ? d.shot_part : null;
      if (!shotPart || Number(shotPart[0]) >= Number(shotPart[1])) {
        doneSet.add(timelineIndex >= 1 ? timelineIndex : d.index);
      }
      // 该段已用新提示词重渲完成 → 清掉「已改待重渲」角标
      if (state.dirtySegs && timelineIndex >= 1) state.dirtySegs.delete(timelineIndex);
      activeIndex = -1;
      _trueProgress = null;
      render();
      if (d.index < d.total) {
        setPony(true, "✓ 第 " + d.index + "/" + d.total + " 段完成（"
          + d.elapsed + "s）");
      } else {
        setPony(false, "✓ 全部完成（共 " + d.total + " 段）");
      }
      // ★ 每段完成都拉一次 /h3/session（第 20 轮）：只有这样才能拿到该段
      //   刚落盘的 seg_NN.mp4，把时间线上的参考图换成真实分段视频。
      //   末段多留 1.2s 给后端收尾（拼接 / 写 manifest）。
      scheduleRefreshRendered(d.index >= d.total ? 1200 : 400);
    } else if (d.event === "phase") {
      if (d.dead || d.phase === "idle") {
        activeIndex = -1;
        render();
        setPony(false, "⚠ 渲染心跳超时，已停止进度动画；请检查日志后断点续渲");
        refreshStatus();
        return;
      }
      /* ★ 2026-12-05（第 6 轮 N4）：段号只有**带 extra 的那次** set_phase 才有
       *   （导演每段一次，index/total 跟着下来）。「解析剧本 / 加载视频」「拼接导出」
       *   这些相位走的是 ``set_phase(node_id, label)``，没有 extra —— 于是状态栏在这
       *   两段里一路写「第 undefined/undefined 段」，而 4 秒一次的心跳还会把它反复重播
       *   （拼接动辄几分钟）。退回去用本次运行已经记住的段号（segment_start 设的
       *   activeIndex）与当前分镜段数；都没有就只报阶段名 —— 没得说的时候不编一个。
       *   后面那个数是**本阶段**已经跑了多久（routes 的 t0），不是"已渲"多少秒，
       *   以前写「已渲 3s」会让人以为这段只用 3 秒就出来了。 */
      const segNo = (d.index != null && d.total != null)
        ? ("第 " + d.index + "/" + d.total + " 段 · ")
        : (activeIndex >= 1
            ? ("第 " + activeIndex + "/"
               + ((state.segments && state.segments().length) || "?") + " 段 · ")
            : "");
      /* ★ 2026-12-06（第 22 轮）：核心的 step 计数以前只喂文本日志，面板拿不到。
       *   8 GB 卡上一段采样 13 分钟，状态栏只有「本阶段 789s」这个一直在涨的数 ——
       *   "在推进"与"卡死了"在面板上长得一模一样。现在心跳把 step/step_max/
       *   rate_s/eta_s 一起带下来（见 routes._step_progress_payload），这里直接说人话：
       *   「采样 3/10 · 每步 12.4s · 剩余约 1m27s」。
       *   拿不到就**不说**（拼接 / 解码 / 质检这些相位本来没有 step），
       *   绝不补一个 0/0 的假进度条。 */
      /* ★ 2026-12-06：核心登记表在采样真正开始前是 (0,1)（ProgressBar 初值），
       *   照它算会把小马钉在段首 —— 条件编码那 1–2 分钟里马一动不动，像卡死。
       *   H3 没有 1 步的采样表（turbo 也是 4 步），所以 step_max<=1 不算进度。 */
      const hasStep = (d.step != null && Number(d.step_max) > 1);
      const stepDone = hasStep && Number(d.step) >= Number(d.step_max);
      /* ★ 采样走完但相位名还挂着「条件编码 → 采样 → AV 解码 → 质检」时，
       *   最容易被误读成"还在采样"。实测（2026-12-06）8 GB 卡 + --cpu-vae 上
       *   AV 解码比采样本身还长：第 3 段采样 10 步 5 分钟，解码跑了 20 分钟以上。
       *   step 走到 max 就说明采样这一关已经过了，直接写明后面在干什么 ——
       *   用户不用再去猜"为什么 step 不动了"。 */
      const stepTxt = !hasStep ? ""
        : (stepDone
            ? ("采样已完成（" + Math.round(Number(d.step_max)) + " 步）· AV 解码 / 质检中")
            : ("采样 " + Math.round(Number(d.step)) + "/" + Math.round(Number(d.step_max))
               + (Number(d.rate_s) > 0 ? (" · 每步 " + fmtRulerLong(d.rate_s)) : "")
               + (Number(d.eta_s) > 0 ? (" · 剩余约 " + fmtRulerLong(d.eta_s)) : "")));
      /* 小马与轨道实线改为**按真实采样进度**走（_trueProgress），没有 step 时才
       * 退回原来的自由跑。以前那段实线只是"马跑到哪儿就画到哪儿"的装饰，
       * 与真实进度无关 —— 用户看到 90% 的实线以为快好了，其实才第 2 步。 */
      _trueProgress = hasStep
        ? Math.min(1, Math.max(0, Number(d.step) / Number(d.step_max)))
        : null;
      setPonyText(segNo + (d.phase || "")
        + " · 本阶段 " + (d.elapsed != null ? Math.round(d.elapsed) + "s" : "")
        + (stepTxt ? (" · " + stepTxt) : ""));
    } else if (d.event === "finish") {
      activeIndex = -1;
      _trueProgress = null;
      render();
      /* ★ 断点续渲到底复用了没有（2026-09-20 第 44 轮）。
       * 后端随 finish 一起报上来。以前「没从已有的继续渲染」这件事在面板上
       * **完全看不出来** —— 只能去翻 ComfyUI 日志里的 `-- reusing seg_NN.mp4`，
       * 而那行只在**命中**时才有，没命中时一片沉默。现在收尾直接写明。 */
      const rc = Number(d.reused_count);
      const rd = Number(d.rendered_count);
      const tail = (isFinite(rc) && isFinite(rd) && (rc + rd) > 0)
        ? " · 复用 " + rc + " 段 / 重渲 " + rd + " 段" : "";
      setPony(false, "✓ 全部完成" + tail);
      // silent：收尾这一次只同步缩略图，别把「✓ 全部完成」覆盖成「✓ 刷新：…」。
      refreshRendered(true);
    }
  }
  api.addEventListener("h3.director.progress", timelineProgressHandler);

  /* ★★ 第 41 轮：渲染"死掉"也必须让小马停下来。
     面板原来只监听自定义的 h3.director.progress —— 而那条链只在 Director 正常
     走到底时才会发出 finish 事件。于是两种最常见的收场都收不到任何通知：
       · 后端抛异常（OOM / patchify / ValueError）→ finish 永不触发；
       · 用户点「取消」→ execution_interrupted，同样没有 finish。
     两种情况下小马都会**一直跑**、状态栏永远停在最后那一段 —— 用户看到的就是
     「小马不联动了 / 一直在跑但画面早就不动了」。
     （本机 2026-09-20 那次 seg_04 从未落盘，日志停在 decode 阶段，就是这一种。）
     这里补上 ComfyUI 自己的执行结束事件兜底。 */
  function executionEndHandler(kind, detail) {
    const d = detail || {};
    // 有 node_id 就只认本节点；老前端不带时兜底处理 —— 同一时刻只跑一张图。
    if (d.node_id != null && String(d.node_id) !== String(node.id)) return;
    if (!_running) return;             // 没在跑就不抢（别覆盖空闲态的"✓ 刷新"）
    activeIndex = -1;
    _trueProgress = null;
    render();
    if (kind === "interrupted") {
      setPony(false, "⏹ 已中断（已渲 " + doneSet.size + " 段，"
        + "点「断点渲染」可从这里继续）");
    } else if (kind === "error") {
      const msg = String(d.exception_message || d.exception_type || "未知错误")
        .split("\n")[0].slice(0, 120);
      setPony(false, "⚠ 渲染失败：" + msg
        + "（已渲 " + doneSet.size + " 段，可点「断点渲染」继续）");
    } else {
      // execution_success 兜底：正常路径已由 finish 收尾，走到这里说明
      // finish 没来（老后端 / 事件丢失），补一次收尾，别让小马空转。
      // ★ 不能无脑写「✓ 全部完成」：ComfyUI 的 execution_success 是**整张图**
      //   级别的事件、**不带 node_id**（execution_error / interrupted 才带），
      //   所以用户跑一张不含本节点的图时也会打到这里。按磁盘实况说人话。
      const segs = state.segments();
      const all = segs.length > 0 && doneSet.size >= segs.length;
      setPony(false, all ? "✓ 全部完成"
        : "✓ 执行结束（已渲 " + doneSet.size + " / "
          + (segs.length || "?") + " 段）");
    }
    // 失败 / 中断后磁盘上可能已经多出几段，静默同步时间线
    refreshRendered(true);
  }
  const _onExecError = (e) => executionEndHandler("error", e && e.detail);
  const _onExecInterrupted = (e) => executionEndHandler("interrupted", e && e.detail);
  const _onExecSuccess = (e) => executionEndHandler("success", e && e.detail);
  try { api.addEventListener("execution_error", _onExecError); } catch (e) { /* 老前端没有 */ }
  try { api.addEventListener("execution_interrupted", _onExecInterrupted); } catch (e) { /* 老前端没有 */ }
  try { api.addEventListener("execution_success", _onExecSuccess); } catch (e) { /* 老前端没有 */ }

  function windowResizeHandler() { if (!_running) setPony(false); }
  if (typeof window !== "undefined") {
    window.addEventListener("resize", windowResizeHandler);
  }

  // ★ 小马"飞出节点"的根因：小马静止（未在渲染）时，它的 left 像素坐标
  //   是 setPony(false) 那一刻按 span()（= rail.clientWidth - PONY_W）算好
  //   就定死的，没有任何东西会在之后重新贴合。以前唯一会重算的时机是
  //   window 的 resize 事件——但拖节点边缘、折叠/展开版块都是画布内部操作，
  //   根本不会触发浏览器 window 的 resize，于是小马停在"按旧的、更宽的
  //   轨道宽度"算出来的坐标上；节点被拖窄之后，这个坐标落在新轨道之外，
  //   由于 rail 原来没裁切，小马就视觉上"飞"到了节点右侧的空白画布里
  //   （overflow:hidden 是兜底，这里才是真正让坐标重新跟上轨道宽度）。
  //   直接观察 rail 自身尺寸变化，不管是谁引起的宽度变化都能重新贴合。
  let _railRO = null;
  try {
    if (typeof ResizeObserver !== "undefined") {
      _railRO = new ResizeObserver(() => { if (!_running) { setPony(false); paintRuler(); } });
      _railRO.observe(rail);
    }
  } catch (e) { /* 不支持就算了 */ }

  function cleanupTimeline() {
    try { api.removeEventListener("h3.director.progress", timelineProgressHandler); } catch (e) { /* 不支持移除就算了 */ }
    try { api.removeEventListener("execution_error", _onExecError); } catch (e) { /* 同上 */ }
    try { api.removeEventListener("execution_interrupted", _onExecInterrupted); } catch (e) { /* 同上 */ }
    try { api.removeEventListener("execution_success", _onExecSuccess); } catch (e) { /* 同上 */ }
    try { window.removeEventListener("resize", windowResizeHandler); } catch (e) { /* 不支持移除就算了 */ }
    try { window.removeEventListener("mousemove", timelineMouseMove); } catch (e) { /* 忽略 */ }
    try { window.removeEventListener("mouseup", timelineMouseUp); } catch (e) { /* 忽略 */ }
    try { if (_railRO) _railRO.disconnect(); } catch (e) { /* 已断开就算了 */ }
    if (_raf) { cancelAnimationFrame(_raf); _raf = null; }
    stopStepTick();
    // 面板销毁后别再往 /h3/session 打请求（节点删除 / 折叠重建时走这里）
    if (_refreshTimer) { clearTimeout(_refreshTimer); _refreshTimer = null; }
    if (_statusTimer) { clearInterval(_statusTimer); _statusTimer = null; }
    if (_visHandler) {
      try { document.removeEventListener("visibilitychange", _visHandler); } catch (e) { /* 同上 */ }
      _visHandler = null;
    }
    // 浮层挂在 body 上，不随节点 DOM 一起消失 —— 必须显式清掉，否则删节点
    // 之后这些浮层会永远留在页面上（还各自持着一个 <video>）。
    _pops.forEach((el) => { try { el.remove(); } catch (e) { /* 已没了 */ } });
    _pops = [];
    _running = false;
  }

  /** 同步「功能规划」选中态到时间线缩略图（轻量，不重建 DOM）。
   *  在 mountPanels 里被 state.planSelect 调一下，状态栏那边变了
   *  这边就能立刻高亮当前段，不重新跑 render() 的 innerHTML 整段清空。 */
  function setPlanHighlight() {
    const sel = Number(state.planSelectedIndex) || 0;
    const cells = segsRow.querySelectorAll(".h3d-seg");
    cells.forEach((c) => {
      const idx = Number(c.dataset.index);
      if (idx === sel && sel > 0) c.classList.add("is-plan-selected");
      else c.classList.remove("is-plan-selected");
    });
  }

  sec.appendChild(hd);
  sec.appendChild(bd);
  startStatusWatch();
  // bd 一并暴露：「功能规划」的内容要挂进来，才能跟着本版块一起折叠。
  // refreshDirty：提示词被改后由 state.onDirty 回调，重绘段块刷新「✎ 已改」角标。
  return { sec, bd, badge: head.badge, render, refreshRendered, setPlanHighlight,
           refreshDirty: render, cleanup: cleanupTimeline,
           full: fullRender, resume: resumeRender, rerunDirty,
           repairSegment, refresh: () => refreshRendered(),
           getStatus: () => ({ running: _running, done: doneSet.size,
             total: state.segments().length, activeIndex,
             text: status.textContent || "空闲" }) };
}

/* ==================================================================== */
/* 分镜提示词编辑：模块级共用逻辑                                        */
/* -------------------------------------------------------------------- */
/* 「从 PACK 原文切段 / 整段替换 / 时间标注 / 写回」这套函数原来都埋在     */
/* buildPlanPanel 闭包里，只有 H3Director 的面板能用。现在提到模块级，    */
/* 让 H3PromptPackParser 上的编辑器也能复用同一份实现 —— 原来那套独立的   */
/* web/js/h3_shot_editor.js 已停用（能力并入本文件），避免两个文件各挂    */
/* 一套面板互相打架。                                                    */
/* ==================================================================== */
const H3_FIELD_ORDER = ["subject_definitions", "summary", "retention_analysis",
  "detailed_description", "overall_soundscape", "non_diegetic_music"];

/** /h3/pack_preview 的 ``issues`` 归一化：后端下发 ``{text, code, fatal}``。
 *
 *  ★ 为什么还兼容裸字符串：ComfyUI 更新时**浏览器缓存的 JS 与后端不是同一次
 *    部署**（面板文件带版本、后端进程可能还是旧的，或反之）。旧后端的字符串
 *    照旧显示文案，只是致命档退化成黄色「注意」——这比整块报告渲染成
 *    ``[object Object]`` 好得多。判红**只看 ``fatal``**，绝不看文案。
 *  ★ 这里曾有 ``H3_FATAL_ISSUE_RE = /(正文为空|缺少\\s*detailed_description|
 *    没有解析到任何分镜)/``：后端把任一句改成同义词，面板就静默不再标红
 *    （剧本明明坏了，用户看到的仍是黄色）。判据已下沉到生产点
 *    ``prompt_pack.Issue``，见 tests/test_api_contract.py。
 */
function h3IssueList(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.map((it) => (typeof it === "string"
    ? { text: it, code: "", fatal: false }
    : { text: String((it && it.text) || ""),
        code: String((it && it.code) || ""),
        fatal: !!(it && it.fatal === true) }));
}

/** 找画布上的 H3PromptPackParser 节点（工作流里就是 720）。 */
function h3FindParser() {
  const nodes = graphNodes();
  return nodes.find((n) => n.comfyClass === "H3PromptPackParser"
    || n.type === "H3PromptPackParser") || null;
}

/** 一个字符串值看起来像不像「整份剧本」。
 *
 *  ★★ 不能只用「长度 > 20」判（2026-09-25 修的真实故障）：
 *    ①-A 与 ①-B 之间夹了「剧本英译」(H3ScriptTranslate) 之后，
 *    h3PackTextSource() 走到它身上，而它的第一个长字符串控件是
 *    api_base_url（"https://apihub.agnes-ai.com/v1"，29 字符）—— 被当成
 *    PACK 文本框 → 面板拿 API 地址去 POST /h3/pack_preview → **0 段** →
 *    「剧本 PACK / 参考图 / 分镜时间线」三块同时全空，且**没有任何报错**
 *    （0 段时后端 ok=true，徽标还是绿的）。
 *    同一个误判还会让 h3WritePackSource() 把整份 PACK 写进 api_base_url
 *    控件，静默改坏英译节点的接口地址。
 *
 *  判据：够长 +（有换行 或 带 PACK 特征标记），且排除纯 URL / 纯密钥串。
 *  空串返回 false —— 空文本框要靠下面的 textarea 分支认出来。 */
function _h3LooksLikePackText(v) {
  const s = String(v == null ? "" : v);
  if (!s.trim()) return false;
  if (s.length < 120) return false;
  const one = s.trim();
  if (/^https?:\/\/\S+$/.test(one)) return false;                       // api_base_url
  if (/^(?:sk-|Bearer\s+)?[A-Za-z0-9_\-]{24,}$/.test(one)) return false; // api_key / token
  return /[\r\n]/.test(s)
    || /(?:SHOT\s+PROMPT\s+PACK|subject_definitions|<Picture\s*\d+|<Subject\s*\d+|\[\s*Shot\s*\d+\s*\])/i.test(s);
}

/** 某个节点本身是不是「装 PACK 的文本框」？是就返回 {node, widget, textarea}。
 *
 *  顺序（2026-09-25 修订：textarea 提到最前，长字符串改成特征判定）：
 *   ① 有 textarea 的控件 —— 这才是真正的多行文本框（PrimitiveStringMultiline）。
 *      长度为 0 的空文本框也要认得出来，面板才能报「文本框是空的」而不是
 *      「没接文本框」（指错方向最坑）。
 *   ② 没有 textarea（①-A 用单行 STRING 控件时）—— 按 _h3LooksLikePackText
 *      的内容特征认，**不能只看长度**。
 *
 *  ★ 两处都要跳过我们自己挂的面板 DOM 控件（h3_director_panels /
 *    h3_director_error）：它们内部也有 textarea（分镜提示词编辑器），
 *    而 H3 系节点都会挂面板 —— 认错的话拿到的是编辑器里那一段，不是源文。 */
function _h3TextBoxOf(node) {
  const widgets = (node && node.widgets) || [];
  const isOwnPanel = (x) => !!x && String(x.name || "").indexOf("h3_director") === 0;
  for (const x of widgets) {
    if (!x || isOwnPanel(x)) continue;
    if (!x.element || typeof x.element.querySelector !== "function") continue;
    const ta = x.element.querySelector("textarea");
    if (ta) return { node, widget: x, textarea: ta };
  }
  const w = widgets.find(
    (x) => x && !isOwnPanel(x) && typeof x.value === "string"
      && _h3LooksLikePackText(x.value));
  if (w) return { node, widget: w, textarea: null };
  return null;
}

/** 从 ①-B 的 ``pack_text`` 口往上游走，找到**真正装 PACK 的文本框**。
 *
 *  ★★ 不能只看**直接**上游（2026-09-24 修的）：①-A 与 ①-B 之间可能夹着
 *    「剧本英译」这类**纯计算节点** —— 它的输出才是 ①-B 真正吃的文本，
 *    而 PACK 原文在它上游的文本框里。夹了节点之后，原来那三处「取直接上游」
 *    全都会错：
 *      · ``h3PackText()``        取不到文本 → 面板报「读不到 PACK 文本」，
 *                                参考图 / 分镜时间线跟着全空；
 *      · ``h3WritePackSource()`` 会把整份 PACK 塞进中间节点的字符串 widget
 *                                （例如英译节点的 ``extra_rules``）—— 静默写坏控件；
 *      · ``bindPackSource()``    把「改文本→重新解析」的监听挂到中间节点上，
 *                                于是改 ①-A 不触发解析、改别的才触发。
 *
 *  遍历策略：先看当前节点是不是文本框；不是就往上游走，
 *  **STRING 类型的输入口优先**（PACK 是字符串，英译节点的 text 口是 STRING、
 *  clip 口是 CLIP），其余口排后面。带环保护与节点数上限。
 */
function h3PackTextSource() {
  const parser = h3FindParser();
  if (!parser) return null;
  const seen = new Set();
  const queue = [];
  const first = upstream(parser, "pack_text");
  if (first) queue.push(first);
  let guard = 0;
  while (queue.length && guard++ < 40) {
    const node = queue.shift();
    const key = (node.id != null) ? node.id : node;
    if (seen.has(key)) continue;
    seen.add(key);
    const hit = _h3TextBoxOf(node);
    if (hit) return hit;
    const ins = (node.inputs || []).filter((i) => i && inputLink(node, i.name));
    ins.sort((a, b) => (String(a.type) === "STRING" ? 0 : 1)
                     - (String(b.type) === "STRING" ? 0 : 1));
    for (const i of ins) {
      const up = upstream(node, i.name);
      if (up) queue.push(up);
    }
  }
  return null;
}

/** 当前 PACK 源文本：H3PromptPackParser 的 pack_text 上游文本框（如 361）。
 *  中间夹了纯计算节点（如剧本英译）也能穿透找到真正的文本框。 */
function h3PackText() {
  const hit = h3PackTextSource();
  if (!hit) return "";
  if (hit.textarea) return hit.textarea.value;
  return String(hit.widget.value || "");
}

/** 本次真正参与解析的 PACK 文本：后端开了「按 skill 自动转化」时是规范 PACK。
 *  编辑器的切段与写回必须用它，不能拿 ①-A 源文（段标题/行数都可能不同）。 */
function h3EffectivePackText(state) {
  const d = state && state.packData;
  return String((d && d.effective_text)
    || (state && state.packText && state.packText()) || "");
}

/** 画布上 H3PromptPackParser 的**全部解析参数** —— 必须与后端 execute 同口径。
 *
 *  ★ 为什么一个都不能漏（2026-10-23 实测）：面板以前只把 session_name 传上去，
 *    /h3/pack_preview 于是永远按「缺省段长 11 / 自动修正开 / 英文侧 / 无视
 *    override」解析，而节点 execute 是按控件值渲染的。两边静默分叉的表现就是
 *    「时间线的秒数和 PACK 对不上」：段标题没写时长的稿子，改缺省段长后节点
 *    渲的是新时长、面板画的还是旧的。现在四项一起传，预览与渲染同源。
 *  ★ pack_override 是前端「分镜提示词编辑器」的 override 写回模式落的值：
 *    非空时它**代替** pack_text 参与解析（后端同口径，且带 _looks_like_pack
 *    守卫，防 widgets_values 错位塞进来的 "warn" 被当成 PACK）。
 */
function h3ParseArgs() {
  const pk = h3FindParser();
  const w = (name) => (pk ? findWidget(pk, name) : null);
  const val = (name) => { const x = w(name); return x ? x.value : null; };
  const dd = Number(val("default_duration"));
  const afRaw = val("auto_fix");
  const af = afRaw == null ? true
    : (typeof afRaw === "boolean" ? afRaw : String(afRaw).toLowerCase() !== "false");
  const nzRaw = val("normalize");
  const nzOn = nzRaw == null ? true
    : (typeof nzRaw === "boolean" ? nzRaw : String(nzRaw).toLowerCase() !== "false");
  return {
    normalize: nzOn,
    session_name: String(val("session_name") || ""),
    default_duration: Number.isFinite(dd) && dd > 0 ? dd : 11.0,
    language: String(val("language") || "auto"),
    auto_fix: af,
    pack_override: String(val("pack_override") || ""),
  };
}

/** 解析参数的指纹 —— 与 h3PackText() 的文本指纹拼在一起，任一项变了就重解析。
 *  pack_override 可能是一整份 PACK，只取长度 + 头 48 字符，够区分"换了一版"。 */
function h3ParseArgsSig(a) {
  const ov = String((a && a.pack_override) || "");
  return [a ? a.session_name : "", a ? a.default_duration : "",
          a ? a.language : "", (a && a.auto_fix) ? 1 : 0,
          (a && a.normalize) ? 1 : 0,
          ov.length + ":" + ov.slice(0, 48)].join("~");
}

/** 把一段的六字段拼成标准六段式正文（与后端 _format_segment_fields 同格式：
 *  字段名行 + 内容，字段间空行）。fields 为空时退回 fallback 正文。 */
function h3SegToBlock(fields, fallback) {
  const parts = [];
  H3_FIELD_ORDER.forEach((f) => {
    const v = fields ? fields[f] : "";
    if (v && String(v).trim()) {
      parts.push(f + ":\n" + String(v).replace(/\n+$/, ""));
    }
  });
  if (parts.length) return parts.join("\n\n");
  return String(fallback || "").trim();
}

/** 这份 PACK 里**真的有**哪几侧语言内容。
 *  与后端 ``prompt_pack.lang_section_available`` 同口径：
 *   - 双语 PACK（``[1] 中文版`` / ``[2] 英文版`` 分块）→ 按分块算；
 *   - 单语 PACK（现行 minimax-h3-shot-segment 技能只交付英文版，没有任何
 *     语言分块）→ 按正文推断，``<d>…</d>`` 台词块里的中文不算（台词本来就是
 *     原语言，不能拿它当"这版是中文"的证据）。
 *  返回 ``Set``，元素是 ``"zh"`` / ``"en"``。 */
/** 官方六段字段名（与后端 prompt_pack.FIELD_ORDER 同源）。 */
const H3_FIELD_NAMES = [
  "subject_definitions", "summary", "retention_analysis",
  "detailed_description", "overall_soundscape", "non_diegetic_music",
];

/** 一行是不是「段名行」→ 返回字段名，否则 ""。
 *  ★ 与后端 prompt_pack._match_field 同口径，必须拆三种写法分别判：
 *    写成"可选标记 + 可选冒号"会让正文里 `summary of the scene: …`
 *    被当成段名行，整段正文被劈开。 */
function h3FieldNameOf(line) {
  const s = String(line || "").trim();
  const pick = (n) => (H3_FIELD_NAMES.indexOf(String(n || "").toLowerCase()) >= 0
    ? String(n).toLowerCase() : "");
  let m = s.match(/^([A-Za-z_][A-Za-z0-9_]*)\s*[:：]/);
  if (m) return pick(m[1]);
  m = s.match(/^#{1,6}\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:：]?/);
  if (m) return pick(m[1]);
  m = s.match(/^(?:\*\*|__)\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\*\*|__)\s*[:：]?/);
  if (m) return pick(m[1]);
  return "";
}

/** 取 PACK 里 detailed_description 那一节的正文（含 [Shot N] 行）。找不到返回 ""。
 *  推语言用：整段式 [Shot N] 脚本没有段标题，只能靠这一节 —— 绝不能拿整篇，
 *  PACK 头尾都带中文（"Project / 项目"、"文件结束"）会把英文稿判成中文版。 */
function h3DetailSectionText(lines) {
  const arr = lines || [];
  let start = -1;
  for (let i = 0; i < arr.length; i++) {
    if (h3FieldNameOf(arr[i]) === "detailed_description") { start = i + 1; break; }
  }
  if (start < 0) return "";
  let end = arr.length;
  for (let i = start; i < end; i++) {
    if (h3FieldNameOf(arr[i])) { end = i; break; }
  }
  return arr.slice(start, end).join("\n").trim();
}

function h3PackLangs(lines) {
  const langs = new Set();
  let marked = 0;
  (lines || []).forEach((ln) => {
    const m = String(ln).trim().match(/^\[\s*([12])\s*\]\s*(.*)$/);
    if (!m) return;
    const name = m[2] || "";
    const l = /中文/.test(name) ? "zh"
      : (/英文/.test(name) || /\ben\b/i.test(name)) ? "en" : null;
    if (l) { marked++; langs.add(l); }
  });
  if (marked) return langs;
  /* ★ 千万别拿整篇文本去推断 —— PACK 的头尾都带中文：
     头部 `Project / 项目 : 曹贼的性价比`、尾部 `END OF PACK / 文件结束`，
     会被误判成中文版（实测那样 has_zh 为真、守卫形同虚设，lang="zh" 照样把
     英文段块清空）。只取**第一段正文**：首个段标题行 → 下一个段标题行
     （或 END OF PACK 之前）。 */
  const segRe = /^\s*#{3,}\s*S?\d+[A-Za-z]?\s*\/.*?#{3,}\s*$/;
  const endRe = /^END\s+OF\s+(?:PROMPTS|PACK)\b.*$/i;
  const heads = [];
  (lines || []).forEach((ln, i) => {
    if (segRe.test(String(ln).trim())) heads.push(i);
  });
  let body;
  if (!heads.length) {
    /* ★ 整段式 [Shot N] 脚本没有 ########## 段标题，这里以前退回**整篇** ——
       与后端 lang_section_available 的老毛病同一个：PACK 头尾都带中文
       （"Project / 项目"、"文件结束"），英文稿会被判成中文版，has_en/has_zh
       正好反。只取 detailed_description 那一节推语言。 */
    const detail = h3DetailSectionText(lines);
    body = detail || (lines || []).join("\n");
  } else {
    const start = heads[0];
    let end = heads.length > 1 ? heads[1] : (lines || []).length;
    for (let i = start + 1; i < end; i++) {
      if (endRe.test(String(lines[i]).trim())) { end = i; break; }
    }
    body = (lines || []).slice(start, end).join("\n");
  }
  body = body.replace(/<d>[\s\S]*?<\/d>/g, "");
  langs.add(/[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/.test(body) ? "zh" : "en");
  return langs;
}

/** 定位「某段某语言版」在 PACK 行数组里的字段区范围 [start, end)（不含段头行）。
 *  返回 null 表示没找到。双语 PACK 按 lang 限定在 [1] 中文版 / [2] 英文版 版块内。 */
function h3LocateSegRange(lines, segId, lang, packRange) {
  const num = (s) => { const m = String(s || "").match(/\d+/); return m ? m[0] : ""; };
  const target = num(segId);
  if (!target) return null;
  let lo = 0, hi = lines.length;
  const marks = [];
  lines.forEach((ln, i) => {
    const m = ln.trim().match(/^\[\s*([12])\s*\]\s*(.*)$/);
    if (!m) return;
    const name = m[2] || "";
    const l = /中文/.test(name) ? "zh"
      : (/英文/.test(name) || /\ben\b/i.test(name)) ? "en" : null;
    if (l) marks.push([i, l]);
  });
  if (lang === "zh" || lang === "en") {
    let hit = false;
    for (let k = 0; k < marks.length; k++) {
      if (marks[k][1] === lang) {
        lo = marks[k][0] + 1;
        hi = (k + 1 < marks.length) ? marks[k + 1][0] : lines.length;
        hit = true;
        break;
      }
    }
    /* ★ 这份 PACK 里**没有**这一侧内容 → 直接判「找不到」，绝不退回全篇定位。
       退回的话，英文单版 PACK（现行技能只交付英文版，没有任何 [1]/[2] 语言
       分块）上只要 lang="zh" 命中，替换就会打到**英文段块**上 —— 实测
       PACK 44079 → 31643 字符、S01 英文正文 8469 → 0，界面表现就是
       "提示词莫名消失"。
       单语 PACK 里 lang 与正文语言一致时（如英文单版传 "en"）仍然退回全篇：
       没有分块可依据，"全篇"就是那一侧，行为与 lang=null 相同。 */
    if (!hit && !h3PackLangs(lines).has(lang)) return null;
  }
  const segRe = /^\s*#{3,}\s*(S?\d+[A-Za-z]?)\s*\/.*?#{3,}\s*$/;
  let start = -1, end = hi;
  for (let i = lo; i < hi; i++) {
    const m = lines[i].trim().match(segRe);
    if (!m) continue;
    if (start < 0) {
      if (num(m[1]) === target) start = i + 1;
    } else {
      end = i;
      break;
    }
  }
  if (start < 0) {
    /* ★ 整段式 [Shot N] 脚本**没有** ########## 段标题：段是"时间切片"，正文块
       只能靠后端 /h3/pack_preview 算好的行区间定位（shot_script_segment_ranges，
       与解析时的分段同源）。
       没有它以前就是 return null —— 时间线上每段提示词切出来是空的，编辑器只能
       显示后端兜底拼的内容，而且 doWrite 会因为 fromFallback 拒绝写回
       （表现：在分镜时间线上改了提示词，什么都没发生）。
       区间非法就仍然返回 null：调用方退回"只读兜底"，绝不瞎写。 */
    if (Array.isArray(packRange) && packRange.length === 2) {
      const s = Number(packRange[0]), e = Number(packRange[1]);
      if (Number.isFinite(s) && Number.isFinite(e)
          && s >= 0 && e > s && e <= lines.length) {
        return { start: s, end: e, byRange: true };
      }
    }
    return null;
  }
  for (let i = start; i < end; i++) {
    const s = lines[i].trim();
    if (/^={5,}$/.test(s) || /^END\s+OF\s+PROMPTS$/i.test(s)) { end = i; break; }
  }
  return { start, end };
}

/** 从 PACK 原文切出「某段某语言版」的六段式正文。不依赖后端 full_fields ——
 *  改 JS 立即生效，且显示的就是 PACK 原文，保真度最高。
 *  ``packRange`` 是整段式 [Shot N] 脚本的兜底行区间（见 h3LocateSegRange）。 */
function h3ExtractSegBlock(packText, segId, lang, packRange) {
  const text = String(packText || "");
  if (!text) return "";
  const lines = text.split("\n");
  const r = h3LocateSegRange(lines, segId, lang, packRange);
  if (!r) return "";
  return lines.slice(r.start, r.end).join("\n").trim();
}

/** 用编辑后的整段正文替换 PACK 里对应段的字段区（纯前端字符串操作）。 */
function h3ReplaceSegBlock(packText, segId, lang, newBody, packRange) {
  const text = String(packText || "");
  if (!text) return text;
  const lines = text.split("\n");
  const r = h3LocateSegRange(lines, segId, lang, packRange);
  if (!r) return text;
  const bodyLines = String(newBody || "").replace(/\n+$/, "").split("\n");
  /* ★ 整段式脚本的区间里就是**该段那段正文**（不含全片共享的五段），所以：
     · 不额外加空行 —— 区间首尾本身就是正文行，加空行会在原稿里留出空洞；
     · 但要把区间**原有的首尾空行保留下来**（extract 会 .trim() 掉它们）。
       不保留的话 extract→replace 就不幂等：每写一次都会吃掉一个空行。 */
  if (r.byRange) {
    let s = r.start, e = r.end;
    const head = [], tail = [];
    while (s < e && !String(lines[s]).trim()) { head.push(lines[s]); s++; }
    while (e - 1 >= s && !String(lines[e - 1]).trim()) { tail.push(lines[e - 1]); e--; }
    return lines.slice(0, s).concat(head, bodyLines, tail.reverse(), lines.slice(r.end)).join("\n");
  }
  const out = lines.slice(0, r.start).concat([""], bodyLines, [""], lines.slice(r.end));
  return out.join("\n");
}

/** 段在**原文**里的行区间（整段式 [Shot N] 脚本才有；分段 PACK 为 null）。
 *  来自后端 /h3/pack_preview 的 ``pack_range``，与解析时的分段同源。 */
function h3SegPackRange(seg) {
  const r = seg && seg.pack_range;
  return (Array.isArray(r) && r.length === 2) ? r : null;
}

/** 分镜时间统计：取 PACK 段头 ########## S02 / 11s+1.6=12.6 / EN ##########
 *  里 `/` 之间的时长标注（与段头同源）。取不到返回空串 —— 调用方会按
 *  new/handoff/gen 秒数拼等价文本（整段式 [Shot N] 脚本走的就是这条）。 */
function h3SegTimeLabel(packText, segId, lang) {
  const text = String(packText || "");
  if (!text) return "";
  const lines = text.split("\n");
  const r = h3LocateSegRange(lines, segId, lang);
  if (!r || r.start <= 0) return "";
  const head = lines[r.start - 1] || "";
  const m = head.match(
    /^\s*#{3,}\s*S?\d+[A-Za-z]?\s*\/\s*(.*?)\s*(?:\/.*)?\s*#{3,}\s*$/);
  return m ? String(m[1]).trim() : "";
}

/** 把整份 PACK 写回上游文本框（PrimitiveStringMultiline，如 361）。
 *  ★ 四路同步：只改 DOM textarea 而不改 widget.value 的话，Queue 时节点仍读旧值。 */
function h3WritePackSource(text) {
  const hit = h3PackTextSource();
  if (!hit || !hit.widget) return;
  const src = hit.node;
  // ★ 只写 h3PackTextSource() 认定的**那一个** widget（2026-12-04 改）。
  //   以前是 forEach 整份 src.widgets：条件写成 `typeof w.value === "string"`
  //   只护住了赋值那一行，**w.callback(text, …) 是无条件调用的** —— 于是同节点
  //   上任何别的 widget（哪怕是 COMBO / 数字）都会收到整份 PACK 当新值。用户看
  //   到的是"我改了一句，另一个控件凭空变成了几万字"，而存档里已经是那样了。
  //   读写必须同口径：h3PackText() 只读这一个，写也只写这一个。
  const w = hit.widget;
  const ta = hit.textarea || (w.element && w.element.querySelector
    ? w.element.querySelector("textarea") : null);
  const isText = typeof w.value === "string" || !!ta;
  if (!isText) {
    console.warn("[H3 Director] PACK 源节点 %s 上认定的控件 %s 不是文本控件，"
      + "没有写入（值类型：%s）", (src && src.type) || "?", w.name, typeof w.value);
    return;
  }
  if (w.value !== text) w.value = text;
  if (ta && ta.value !== text) ta.value = text;
  if (typeof w.callback === "function") {
    try { w.callback(text, app && app.canvas, src, [0, 0], null); }
    catch (e) { /* callback 签名不同，失败不影响 */ }
  }
  if (ta) {
    try { ta.dispatchEvent(new Event("input", { bubbles: true })); }
    catch (e) { /* 忽略 */ }
  }
  try { src.setDirtyCanvas(true, true); } catch (e) { /* 老版本没有 */ }
}

/** 把整份 PACK 写进 H3PromptPackParser 的 pack_override（覆盖通道）：
 *  execute 里 pack_override 非空时优先用它，不污染外侧 PACK 文本框。
 *  值必须是"看起来像 PACK"的文本，否则后端守卫会忽略（见 pack_nodes.py）。 */
/** 把一个字符串控件写成新值（widget.value / textarea / callback 三处同步）。 */
function h3SetWidgetText(node, name, value) {
  if (!node) return false;
  const w = (node.widgets || []).find((x) => x && x.name === name);
  if (!w) return false;
  const val = String(value || "");
  if (String(w.value || "") === val) return false;
  w.value = val;
  const ta = (w.element && w.element.querySelector)
    ? w.element.querySelector("textarea") : null;
  if (ta && ta.value !== val) ta.value = val;
  if (typeof w.callback === "function") {
    try { w.callback(val, app && app.canvas, node, [0, 0], null); } catch (e) {}
  }
  if (ta) {
    try { ta.dispatchEvent(new Event("input", { bubbles: true })); } catch (e) {}
  }
  try { node.setDirtyCanvas(true, true); } catch (e) {}
  return true;
}

function h3WritePackOverride(text) {
  const parser = h3FindParser();
  if (!parser) return;
  const w = (parser.widgets || []).find((x) => x && x.name === "pack_override");
  if (!w) return;
  if (typeof w.value === "string" && w.value !== text) w.value = text;
  const ta = (w.element && w.element.querySelector)
    ? w.element.querySelector("textarea") : null;
  if (ta && ta.value !== text) ta.value = text;
  if (typeof w.callback === "function") {
    try { w.callback(text, app && app.canvas, parser, [0, 0], null); }
    catch (e) { /* 忽略 */ }
  }
  if (ta) {
    try { ta.dispatchEvent(new Event("input", { bubbles: true })); }
    catch (e) { /* 忽略 */ }
  }
  try { parser.setDirtyCanvas(true, true); } catch (e) { /* 忽略 */ }
}

/* ------------------------------------------------------------------ */
/* 分镜提示词与预览：共用选中态，分别挂到「剧本」和「渲染」页。       */
/* ------------------------------------------------------------------ */
function buildPlanPanel(node, state) {
  const parserMode = isParserNode(node);

  function makeSection(titleText) {
    const sec = h("div", "h3d-sec");
    const head = sectionHead(0, titleText);
    const bd = h("div", "h3d-bd");
    sec.appendChild(head.hd);
    sec.appendChild(bd);
    collapsible(node, bd, head.title, head.badge);
    return { sec, bd, badge: head.badge, tag: head.tag };
  }

  const editorWrap = makeSection(parserMode ? "分镜提示词编辑器" : "分镜提示词");
  const previewWrap = parserMode ? null : makeSection("分镜预览");
  const body = h("div", "h3d-plan-inline is-standalone");
  editorWrap.bd.appendChild(body);

  const barTop = h("div", "h3d-plan-bar");
  barTop.appendChild(h("span", "h3d-plan-bar-lb",
    parserMode ? "剧本转换分镜 · 完整分镜提示词" : "编辑选中分镜的六段式提示词"));

  /* ★ 2026-09-19：语言 / 写回模式工具栏的**落点**（DOM 在下面才建）。
     插在标题之后、重选之前，于是「标题 · 语言组 · 模式组 · 重选」同处一行。
     此前 .h3d-plan-tools 是 grid 之上独立的一行（body.appendChild(toolRow)），
     结果「重选」孤挂在标题行右端、与下方 4 个胶囊错开一行 —— 用户截图
     反馈的「按钮没水平对齐」就是这个。 */
  const toolSlot = h("span", "h3d-plan-tools");
  barTop.appendChild(toolSlot);

  // 剧本页没有时间线，用紧凑段按钮完成选段；渲染页仍以时间线为主。
  const segBtns = h("span", "h3d-seg-btns");
  segBtns.style.cssText = "display:inline-flex;gap:4px;flex-wrap:wrap;margin-left:auto;";
  barTop.appendChild(segBtns);
  const btnReset = h("button", "h3d-btn", "重选");
  if (!parserMode) barTop.appendChild(btnReset);

  const btnGoRender = parserMode ? null : h("button", "h3d-btn is-primary", "前往渲染");
  if (btnGoRender) {
    btnGoRender.type = "button";
    btnGoRender.title = "提示词写回 PACK 后，到渲染页检查时间线并执行渲染";
    btnGoRender.onclick = () => state.navigate && state.navigate("render");
    barTop.appendChild(btnGoRender);
  }

  // 导演包含义只在总览保留一份；parser 没有总览，因此仍放在编辑器工具栏。
  if (parserMode) {
    const btnExport = h("button", "h3d-btn", "导出导演包");
    btnExport.type = "button";
    btnExport.title = "把 PACK 原文 + 分镜 JSON + 参考图打成一个 .hpack.zip";
    btnExport.onclick = () => h3ExportPack(node);
    barTop.appendChild(btnExport);
    const btnImport = h("button", "h3d-btn", "导入导演包");
    btnImport.type = "button";
    btnImport.title = "导入 .hpack.zip，并回填参考图与 PACK";
    btnImport.onclick = () => h3ImportPack(node);
    barTop.appendChild(btnImport);
  }

  body.appendChild(barTop);

  const previewBar = previewWrap ? h("div", "h3d-plan-bar") : null;
  let previewBody = null;
  if (previewWrap && previewBar) {
    previewBar.appendChild(h("span", "h3d-plan-bar-lb", "查看选中分镜的成片或首帧参考图"));
    const btnBackScript = h("button", "h3d-btn", "返回剧本");
    btnBackScript.type = "button";
    btnBackScript.onclick = () => state.navigate && state.navigate("script");
    previewBar.appendChild(btnBackScript);
    previewBody = h("div", "h3d-plan-inline is-standalone");
    previewBody.appendChild(previewBar);
    previewWrap.bd.appendChild(previewBody);
  }

  // 左栏只负责提示词编辑；预览独立到渲染页，避免两个页签复刻同一块复合面板。
  const grid = h("div", "h3d-plan-grid");

  // ===== 左栏：分镜提示词（整段六段式实时编辑） =====
  // 借鉴工作流 bilingual-pack 逻辑：英文版 EN 给 Director 直接渲染，中文版 ZH
  // 作为对照源 / 可编辑后写回中文版块。每段把六段式正文（subject_definitions
  // … non_diegetic_music）整体放进**一个**文本框，编辑后**纯前端**替换该段正文
  // 并写回 PACK 源（doWrite → h3WritePackSource / override 模式写
  // h3WritePackOverride）→ 触发 input → 重解析 → 面板刷新，不经过后端。
  // ★ 服务端 /h3/pack_apply_block / /h3/pack_rebuild 是给 curl / 外部脚本的
  //   等价 HTTP 能力，面板**不调用**（改纯前端路径后这两个端点就没接线了）。
  let edLang = "en";              // 当前编辑语言侧（en / zh）
  let editorEls = null;           // {en: textarea, zh: textarea}
  /* ★ 当前文本框里装的到底是「哪一段 / 哪一语言」的内容。
     没有这个身份标记，就会出这种事（实测把用户的英文版整段清空）：
       1. 选中 S01（它在 PACK 里的英文块是空的）→ h3ExtractSegBlock 返回 ""，
          于是 3583 行兜底用 full_fields 拼出「自动修正模板」填进文本框；
       2. 焦点还在文本框里（activeElement 守卫拦住重填），用户点 S04；
       3. doWrite 拿到的 body 其实是 **S01 的模板**，而 current 是 **S04 的真身**，
          两者不等 → 判定「用户改了内容」→ 把 S04 的 33 行英文块覆写成 1 个字段。
     写入前必须比对身份：只有「文本框装的就是当前 (段号,语言)」才允许回写。 */
  let editorLoaded = { seg: 0, lang: "", fromFallback: false };
  /* 最近一次 setPrompt 渲染的段号（供切语言时重填用）。 */
  const loadedRef = { current: 0 };

  const cardPrompt = h("div", "h3d-plan-card");
  const hdPrompt = h("div", "h3d-plan-hd");
  hdPrompt.appendChild(h("span", "lb", "提示词"));
  const who = h("span", "who");
  who.appendChild(document.createTextNode("—"));
  hdPrompt.appendChild(who);
  hdPrompt.appendChild(h("span", "stat", "未选"));
  cardPrompt.appendChild(hdPrompt);

  // 语言切换标签：EN=Director 直接渲染；ZH=对照源/编辑后写回中文版块
  const tabBar = h("div", "h3d-lang-tabs");
  const tabEn = h("button", "h3d-lang-tab is-active", "英文 EN");
  const tabZh = h("button", "h3d-lang-tab", "中文 ZH");
  tabBar.appendChild(tabEn);
  tabBar.appendChild(tabZh);
  tabEn.onclick = () => { edLang = "en"; tabEn.classList.add("is-active"); tabZh.classList.remove("is-active"); applyLang(); };
  tabZh.onclick = () => { edLang = "zh"; tabZh.classList.add("is-active"); tabEn.classList.remove("is-active"); applyLang(); };

  /* ★ 只有 PACK 里**真的有**那一侧内容，才显示对应的语言标签。
     现行 minimax-h3-shot-segment 技能只交付英文单版（没有 [1] 中文版 /
     [2] 英文版 分块），此时藏掉「中文 ZH」—— 否则点进去看到的是**英文内容**
     （zh 侧解析在单语 PACK 上会退回英文），一编辑还会把英文段块整段覆写掉。
     可用性来自后端 /h3/pack_preview 的 has_en / has_zh（见 parse()）。 */
  function syncLangTabs() {
    const zhOk = !!state.hasZh;
    const enOk = state.hasEn !== false;
    tabZh.style.display = zhOk ? "" : "none";
    tabEn.style.display = enOk ? "" : "none";
    tabZh.title = zhOk
      ? "编辑 PACK 里 [1] 中文版 分块（Director 实际渲染的是英文版）"
      : "这份 PACK 没有中文版分块（现行技能只交付英文单版），已隐藏";
    if (editorEls) editorEls.zh.title = tabZh.title;
    // 当前语言侧已不可用 → 强制回到还可用的一侧，并重填文本框。
    const want = (edLang === "zh" && !zhOk && enOk) ? "en"
      : (edLang === "en" && !enOk && zhOk) ? "zh" : edLang;
    if (want !== edLang) {
      edLang = want;
      tabEn.classList.toggle("is-active", edLang === "en");
      tabZh.classList.toggle("is-active", edLang === "zh");
      applyLang();
    }
  }
  // 语言 + 写回模式两组胶囊挂进标题行的 toolSlot（见上，barTop 已 append 到 body）。
  // 仍然**不进左栏卡片**：那样左栏内容区会被推低、右栏视频却紧贴标题，左右上下都错位。
  toolSlot.appendChild(tabBar);

  // 写回模式切换（吸收原 h3_shot_editor.js 的「写回PACK文本框 / 覆盖Parser」）：
  //   pack     —— 重拼后的整份 PACK 写回外侧文本框，所见即所得（默认）
  //   override —— 写进 parser 的 pack_override，不动原文，execute 优先读它
  const modeBar = h("div", "h3d-lang-tabs");
  const modePack = h("button", "h3d-lang-tab is-active", "写回PACK");
  const modeOv = h("button", "h3d-lang-tab", "覆盖Parser");
  const modeClear = h("button", "h3d-lang-tab", "清覆盖");
  modePack.title = "编辑后重拼整份 PACK，写回外侧 PACK 文本框（所见即所得，默认）";
  modeOv.title = "编辑后写入 H3PromptPackParser 的 pack_override —— 不改原文，"
    + "execute 优先读它；适合只想临时试提示词、不想动源文本框的场合";
  modeClear.title = "把「PACK覆盖(内部)」清空，让面板与节点都回到 ①-A 的源 PACK。"
    + "编辑器只剩最后一段配乐、正文显示 0 词时，先点这个。";
  modeClear.onclick = () => {
    h3WritePackOverride("");
    modeClear.textContent = "已清覆盖";
    setTimeout(() => { try { modeClear.textContent = "清覆盖"; } catch (e) {} }, 1200);
  };
  modeBar.appendChild(modePack);
  modeBar.appendChild(modeOv);
  modeBar.appendChild(modeClear);
  const applyMode = () => {
    modePack.classList.toggle("is-active", state.writeMode !== "override");
    modeOv.classList.toggle("is-active", state.writeMode === "override");
  };
  modePack.onclick = () => { state.writeMode = "pack"; applyMode(); };
  modeOv.onclick = () => { state.writeMode = "override"; applyMode(); };
  toolSlot.appendChild(modeBar);
  // 工具栏已并入 barTop（body.appendChild(barTop) 在上方完成），不再单独占一行。
  applyMode();

  const bdPrompt = h("div", "h3d-plan-bd is-empty h3d-ed");
  bdPrompt.textContent = "还没解析 PACK，或者还没选中分镜。";
  cardPrompt.appendChild(bdPrompt);
  grid.appendChild(cardPrompt);

  // 首次构建编辑区：EN/ZH 各一个 textarea（各自装整段六段式），按 lang 显隐。
  function buildEditor() {
    bdPrompt.className = "h3d-plan-bd h3d-ed";
    bdPrompt.textContent = "";
    editorEls = {};
    [["en", "英文版六段式提示词（subject_definitions: … non_diegetic_music:）"],
     ["zh", "中文版六段式提示词（subject_definitions: … non_diegetic_music:）"]]
      .forEach(([lang, ph]) => {
        const ta = document.createElement("textarea");
        ta.className = "h3d-block-ta is-" + lang;
        ta.dataset.lang = lang;
        ta.placeholder = ph;
        ta.spellcheck = false;
        ta.addEventListener("input", scheduleWrite);
        bdPrompt.appendChild(ta);
        editorEls[lang] = ta;
      });
    applyLang();
  }

  function applyLang() {
    if (!editorEls) return;
    editorEls.en.style.display = edLang === "en" ? "" : "none";
    editorEls.zh.style.display = edLang === "zh" ? "" : "none";
    /* ★ 切语言 = 换了一份正文。必须把新语言的文本框重新按当前段号填一遍，
       并刷新身份标记。否则旧语言残留的内容会在下一次 doWrite 时被写进
       新语言的版块（把英文块写成中文内容，或反向）。
       refillOnly 防止 setPrompt → applyLang → setPrompt 递归。 */
    if (loadedRef.current && !applyLang.refilling) {
      applyLang.refilling = true;
      try { setPrompt(loadedRef.current); }
      finally { applyLang.refilling = false; }
    }
  }

  // 编辑防抖写回：停手 800ms 才回写整份 PACK，避免每键一次重解析。
  let writeTimer = 0;
  /* ★ 防抖期间若用户切了段 / 切了语言，这次待写的编辑就属于「上一段」,
     必须丢弃 —— 否则 800ms 后 doWrite 会拿旧内容配新段号。这里记下
     排队时那一刻的身份，doWrite 再核一次。 */
  let writeTicket = null;
  function scheduleWrite() {
    writeTicket = { seg: state.planSelectedIndex, lang: edLang };
    if (writeTimer) clearTimeout(writeTimer);
    writeTimer = setTimeout(() => { writeTimer = 0; doWrite(); writeTicket = null; }, 800);
  }

  function doWrite() {
    const idx = state.planSelectedIndex;
    if (!idx || idx <= 0) return;
    /* ★ 排队时与落笔时的身份必须一致（防抖期间用户切段 → 丢弃这次待写）。 */
    if (writeTicket && (writeTicket.seg !== idx || writeTicket.lang !== edLang)) return;
    const segs = state.segments();
    const seg = segs[idx - 1];
    if (!seg || !editorEls) return;
    /* ★ 写入前身份校验（防「清空英文版」事故，见 editorLoaded 注释）。
       ① 文本框装的内容必须就是当前 (段号, 语言)。焦点还在文本框里时，
          setPrompt 不会重填，用户点别的段 → 这里的 seg 已变、文本框没变，
          不拦就会把上一段的正文写到这一段上。
       ② 兜底拼出来的正文（PACK 里本来没这一块）绝不能回写 —— 那会把后端
          自动修正生成的模板当成用户输入，覆盖 PACK 原文。 */
    if (editorLoaded.seg !== idx || editorLoaded.lang !== edLang) return;
    if (editorLoaded.fromFallback) return;
    const body = editorEls[edLang].value;
    const packText = h3EffectivePackText(state);
    if (!packText) return;
    // 内容没真变就不写（用户只是聚焦/失焦、或改回原样），避免误标「已改」。
    const current = h3ExtractSegBlock(packText, seg.id, edLang, h3SegPackRange(seg));
    if (body.trim() === current.trim()) return;
    // ★ 空正文 + 原文非空 = 误伤（文本框还没填上就被判定为「用户删光了」）。
    //   真要清空请手动全选删除 —— 那种情况下 body 会带用户的操作痕迹，
    //   这里只拦「写入瞬间 body 为空、而磁盘上原文非空」这种明显的时序错位。
    if (!body.trim() && current.trim()) return;
    // 纯前端替换该段正文 → 写回 PACK 源（同步 widget.value）→ 触发 input →
    // 重解析 → 面板刷新。不经过后端，改 JS 后刷新浏览器即可生效。
    const next = h3ReplaceSegBlock(packText, seg.id, edLang, body, h3SegPackRange(seg));
    if (next !== packText) {
      // 写回模式（面板右上角切换）：
      //   pack     —— 写回外侧 PACK 文本框（所见即所得，默认）
      //   override —— 写进 parser 的 pack_override（不动原文，execute 优先读它）
      if (state.writeMode === "override") h3WritePackOverride(next);
      else h3WritePackSource(next);
      // 联动：标记该段提示词已改 → 时间线打「✎ 已改」角标 + 可一键重渲
      if (state.onDirty) state.onDirty(idx);
    }
  }

  // ===== 分镜预览（仅 H3Director，独立到渲染页） =====
  const showPreview = !parserMode;
  let cardPrev = null, hdPrev = null, whoPrev = null, bdPrev = null;
  if (showPreview) {
    cardPrev = h("div", "h3d-plan-card");
    hdPrev = h("div", "h3d-plan-hd");
    hdPrev.appendChild(h("span", "lb", "分镜预览"));
    whoPrev = h("span", "who");
    whoPrev.appendChild(document.createTextNode("—"));
    hdPrev.appendChild(whoPrev);
    hdPrev.appendChild(h("span", "stat", "未选"));
    cardPrev.appendChild(hdPrev);
    bdPrev = h("div", "h3d-plan-bd is-empty");
    bdPrev.textContent = "选中分镜后这里会显示对应视频 / 首帧。";
    cardPrev.appendChild(bdPrev);
  }

  body.appendChild(grid);
  if (previewBody && cardPrev) {
    const previewGrid = h("div", "h3d-plan-grid");
    previewGrid.appendChild(cardPrev);
    previewBody.appendChild(previewGrid);
  }

  // 占位图查找：本段引用的槽位 → 该 slot 上挂的参考图
  // ★ 第 19 轮：与时间线那处 refThumbFor **口径完全一致**（两处不在同一闭包，
  //   改动必须同步，否则"时间线对了、分栏还是老样子"= 改一半）。
  function refThumbFor(seg) {
    if (!seg) return "";
    const slots = refSlotImages(node);
    const pick = (n) => slots.find((s) => s.slot === n && s.file);
    // 作者填的分类元数据（{slot,kind,name}）—— 和时间线那处同源，决定"人/非人"
    const metas = localRefMetas();
    const perShot = perShotPicSlots(seg);   // ★ 逐段引用（剔掉共享角色块）

    const pics = (seg && seg.pictures) || [];
    for (const p of orderPicsForThumb(seg, pics, metas, perShot)) {
      const hit = pick(p);
      if (hit) return viewUrl(hit.file, "input");
    }
    // 兜底 A：逐段字段抠到的 <Picture N>
    for (const n of orderPicsForThumb(seg, perShot, metas, perShot)) {
      const hit = pick(n);
      if (hit) return viewUrl(hit.file, "input");
    }
    // 兜底 B：全字段（含共享角色块）
    const tags = segAllText(seg).match(/<Picture\s+(\d+)\s*>/gi) || [];
    const nums = [];
    for (const tag of tags) {
      const n = Number(String(tag).replace(/\D+/g, ""));
      if (n && nums.indexOf(n) < 0) nums.push(n);
    }
    for (const n of orderPicsForThumb(seg, nums, metas, perShot)) {
      const hit = pick(n);
      if (hit) return viewUrl(hit.file, "input");
    }
    // 抠不到就留空。★ 不再退到"本节点第一张已接图" —— 那是与段落无关的
    //   常量，会让所有段显示同一张（用户报的"全部都一样"就是这么来的）。
    return "";
  }

  /** 与 segRefMetas() 同口径，但用本闭包内可见的 refSlotImages/控件读取，
   *  避免跨作用域引用（这处 refThumbFor 与时间线那处不在同一闭包）。 */
  function localRefMetas() {
    try {
      if (state.classify) {
        const rows = state.classify();
        if (rows && rows.length) return rows;
      }
    } catch (e) { /* state 未就绪：继续读控件 */ }
    try {
      const w = findWidget(node, "ref_classify");
      if (w && w.value) return JSON.parse(w.value) || [];
    } catch (e) { /* 解析失败就当没有元数据 */ }
    return [];
  }

  function setPrompt(idx) {
    const segs = state.segments();
    const seg = idx > 0 ? segs[idx - 1] : null;
    who.replaceChildren();
    if (!seg) {
      who.appendChild(document.createTextNode("—"));
      hdPrompt.querySelector(".stat").textContent = "未选";
      bdPrompt.className = "h3d-plan-bd is-empty";
      bdPrompt.textContent = "还没解析 PACK，或者还没选中分镜。";
      // ★ 第 31 轮：把 editorEls 也清掉，配合下方存在分支的兜底守卫，
      //   双重保险 ——「plan 事件导致 setPrompt(0) → finish 切回 valid」这类
      //   中段回滚，不再卡在 placeholder 上。
      editorEls = null;
      return;
    }
    // shot_id 走中性徽标
    const ix = h("span", "h3d-ix", seg.id);
    who.appendChild(document.createTextNode("第 " + idx + " / " + segs.length + " 段 · "));
    who.appendChild(ix);

    // 分镜时间统计：取 PACK 段头 ########## S02 / 11s+1.6=12.6 / EN ##########
    // 里的时长标注（与段头同源）；取不到就按 new/handoff/gen 秒数拼等价文本。
    let tLabel = h3SegTimeLabel(state.packText(), seg.id, edLang);
    if (!tLabel) {
      const f = (v) => {
        const n = Number(v || 0);
        return Math.abs(n - Math.round(n)) < 1e-6 ? String(Math.round(n))
                                                  : String(Number(n.toFixed(2)));
      };
      const nS = Number(seg.new_seconds || 0);
      const hS = Number(seg.handoff_seconds || 0);
      const gS = Number(seg.gen_seconds || 0);
      tLabel = hS > 1e-6 ? f(nS) + "s+" + f(hS) + "=" + f(gS) : f(nS) + "s";
    }
    if (tLabel) {
      const tEl = h("span", "h3d-time", " · " + tLabel);
      tEl.title = Number(seg.handoff_seconds || 0) > 1e-6
        ? "分镜时间（取自 PACK 段头）：新增时长 + 段首回放 = 生成时长"
        : "分镜时间（取自 PACK 段头）：本段新增时长";
      who.appendChild(tEl);
    }

    // 整段六段式编辑区：EN/ZH 各一个 textarea，按当前 lang 显隐。
    // 正文优先**直接从 PACK 原文切**（不依赖后端 full_fields，改 JS 立即生效，
    // 且就是 PACK 原文）；切不到时退回 full_fields 拼接，再退回 seg.prompt。
    // ★ 第 31 轮：守卫不能只看 editorEls —— `!seg` 分支会把 bdPrompt 重置成
    //   placeholder，但忘了把 editorEls 也清掉；下次回到有效段时 buildEditor
    //   不跑，bdPrompt 一直卡在 placeholder。现象：点了「重渲该段」后端
    //   execute 一开始发 `event="plan"` → select(0) → setPrompt(0) 把 bdPrompt
    //   占了，再 finish 切回去 → setPrompt(valid) 走存在分支 → editorEls 非 null
    //   → bdPrompt 还是 placeholder，stat 却写出了有效段的词数。两种状态同时
    //   出现就是这条守卫没考虑过的"中段回滚"。
    //   改用「bdPrompt 当前是不是 placeholder 状态」当兜底触发：还在 placeholder
    //   就重跑一次 buildEditor，把 textarea 重新挂回去。
    if (!editorEls || bdPrompt.classList.contains("is-empty")) buildEditor();
    // 记下本次渲染的段号：切语言时要按它重填（见 applyLang）。
    loadedRef.current = idx;
    // ★ EN / ZH 两侧**都填**（不只当前 edLang 侧）。
    //   原来只填当前侧，切到从未填过的一侧就是空白 ——「中文 ZH 没内容」就是这么来的。
    //   现在一次把两版都填好，切 tab 立即有内容，也不依赖 tab 点击时再补。
    ["en", "zh"].forEach((lang) => {
      const ta = editorEls[lang];
      if (!ta) return;
      let block = h3ExtractSegBlock(h3EffectivePackText(state), seg.id, lang,
                                    h3SegPackRange(seg));
      let fromFallback = false;
      if (!block) {
        // 兜底：PACK 里切不到该语言版块时，用后端解析出的字段拼；
        // 英文侧再退一步用 seg.prompt（detailed_description）。
        const ff = lang === "en" ? (seg.full_fields || {}) : (seg.full_fields_zh || {});
        block = h3SegToBlock(ff, lang === "en" ? seg.prompt : "");
        // ★ 标记「这段正文不是 PACK 原文，是后端拼出来的」。doWrite 绝不把它
        //   写回 PACK —— 否则自动修正生成的模板会顶掉用户原文（实测清空过英文块）。
        fromFallback = !!block;
      }
      // 中文版切不出来时给明确提示：新版技能默认只交付英文版 PACK，没有中文源，
      // 别让用户对着空框猜是不是坏了。
      ta.placeholder = block
        ? (lang === "zh"
            ? "中文版六段式提示词（subject_definitions: … non_diegetic_music:）"
            : "英文版六段式提示词（subject_definitions: … non_diegetic_music:）")
        : (lang === "zh"
            ? "本 PACK 没有中文版分块（新版技能默认只交付英文版）—— 英文内容见「英文 EN」。"
            : "本段没有解析到提示词正文。");
      /* ★ 重填判定：只有当「文本框装的就是这一段这一语言」且「正在编辑它」时
         才跳过。换段/换语言一律强制重填 —— 否则残留内容会被写到错误的段上。
         同时记下身份与来源，供 doWrite 写入前校验。 */
      const sameTarget = editorLoaded.seg === idx && editorLoaded.lang === lang;
      const editing = sameTarget && ta === document.activeElement;
      if (!editing && ta.value !== block) ta.value = block;
      if (lang === edLang) {
        editorLoaded = { seg: idx, lang: lang, fromFallback: fromFallback };
      }
    });
    applyLang();

    const body = String(seg.prompt || "").trim();
    const words = body ? body.split(/\s+/).filter(Boolean).length : 0;
    const pics = (seg.pictures || []).length;
    /* ★ 第 30 轮：正文为空必须**看得见**。
       以前只是安静地写 "0 词 · 0 图"，和正常段长得一模一样 —— 用户以为
       是自己没选对段，反复点缩略图。实测踩过：PACK 在工作流 JSON 里存了
       两份（widgets_values / widgets_values_named），ComfyUI 加载了 S01
       英文块被清空的那一份，界面零提示。
       现在转红并说明原因；详情看「剧本 PACK」版块那条红字诊断。 */
    const stEl = hdPrompt.querySelector(".stat");
    if (words === 0) {
      const noSrc = !String((state.packText && state.packText()) || "").trim();
      const hasOv = !!String(h3ParseArgs().pack_override || "").trim();
      stEl.textContent = "⚠ " + words + " 词 · " + pics + " 图 · 正文为空"
        + (noSrc ? "（①-A 剧本框为空）" : "")
        + (hasOv ? "（来自「PACK覆盖」）" : "");
      stEl.className = "stat is-bad";
      stEl.title = "本段没解析到正文。先看两种最常见状态：\n"
        + "① ①-A 剧本框为空 → 把 PACK 粘回去；\n"
        + "② 正在读「PACK覆盖(内部)」的旧稿 → 点上面的「清覆盖」。\n"
        + "上述都排除后，再看工作流 JSON 里 widgets_values 与\n"
        + "widgets_values_named 是否一致（加载到了被清空的一侧）。";
    } else {
      stEl.textContent = words + " 词 · " + pics + " 图";
      stEl.className = "stat";
      stEl.removeAttribute("title");
    }
  }

  function setPreview(idx) {
    if (!cardPrev) return;      // parser：没挂预览栏，直接跳过
    const segs = state.segments();
    const seg = idx > 0 ? segs[idx - 1] : null;
    whoPrev.replaceChildren();
    bdPrev.replaceChildren();
    if (!seg) {
      whoPrev.appendChild(document.createTextNode("—"));
      hdPrev.querySelector(".stat").textContent = "未选";
      bdPrev.className = "h3d-plan-bd is-empty";
      bdPrev.textContent = "选中分镜后这里会显示对应视频 / 首帧。";
      return;
    }
    const ix = h("span", "h3d-ix", seg.id);
    whoPrev.appendChild(document.createTextNode("第 " + idx + " / " + segs.length + " 段 · "));
    whoPrev.appendChild(ix);

    const url = state.renderedUrl(idx);
    const nS = Number(seg.new_seconds || 0);

    /* ★ 整卡遮罩（.pveil）：与参考图卡片同一套交互语言 —— 图库类产品做法。
       这是**只读媒体**，铺遮罩不会挡住原生交互（左栏 textarea 就不铺）。
       结构同构于 .h3d-ref .veil：.ptop 顶部细行 / .pkind 中间大字 / .pacts 底部操作。
       ★ 遮罩层 pointer-events:none，只有按钮复活 pointer-events:auto
         —— 否则 hover 时 video 的 controls 会被整层吃掉，拖不了进度。 */
    function buildVeil() {
      const veil = h("div", "pveil");
      const top = h("div", "ptop");
      top.appendChild(h("span", "pst " + (url ? "is-ok" : "is-bad"),
        url ? "已渲染" : "未渲染"));
      top.appendChild(h("span", "psid", "第 " + idx + " / " + segs.length + " 段"));
      const kind = h("div", "pkind");
      kind.appendChild(document.createTextNode(seg.id || ("S" + idx)));
      kind.appendChild(h("span", "sub", nS.toFixed(1) + "s · 新增时长"));
      const acts = h("div", "pacts");
      if (url) {
        const bPlay = h("button", "pact is-play", "⤢ 全屏");
        bPlay.title = "在新窗口打开本段完整视频（同段块双击）";
        bPlay.onclick = (e) => { e.stopPropagation(); window.open(url, "_blank"); };
        const bRe = h("button", "pact", "↻ 重渲");
        bRe.title = "只重渲第 " + idx + " 段（首尾锚定，前段复用缓存）";
        bRe.onclick = (e) => { e.stopPropagation(); if (state.repairSegment) state.repairSegment(idx); };
        acts.appendChild(bPlay);
        acts.appendChild(bRe);
      } else {
        const bRe = h("button", "pact is-play", "↻ 渲染本段");
        bRe.title = "只渲染第 " + idx + " 段（首尾锚定，前段复用缓存）";
        bRe.onclick = (e) => { e.stopPropagation(); if (state.repairSegment) state.repairSegment(idx); };
        acts.appendChild(bRe);
      }
      veil.appendChild(top);
      veil.appendChild(kind);
      veil.appendChild(acts);
      return veil;
    }

    if (url) {
      // 已渲染：默认静默首帧 + 不显示原生控件（避免截图里那种「一上来就
      // 出现播放/进度条/音量/全屏/三点菜单」的全套播放器 UI）。
      // 用户要求"鼠标滑过是点击播放视频的"——所以默认无控件、hover 视频
      // 才显示 controls 并自动播放；离开即暂停 + 回首帧 + 控件收回。
      // ★ muted=true 是 Chrome/Safari 自动播放策略硬要求（即使 mouseenter
      //   也算 user gesture，但「跨元素连续触发 + 同时显示控件」路径上
      //   多家浏览器仍然要求 muted；非 muted 会被拒掉并打印 not-allowed）。
      const v = document.createElement("video");
      v.src = url;
      v.muted = true;
      v.loop = true;
      v.playsInline = true;
      v.controls = false;
      v.preload = "metadata";
      // 强制首帧：设完 src 后把 currentTime 钉到 0；并禁用 autoplay。
      v.addEventListener("loadedmetadata", () => {
        try { v.currentTime = 0; } catch (e) {}
      }, { once: true });
      // hover 显示控件 + 自动播放；离开即停。每次 setPreview 创建新 <video>，
      // 旧元素随 bdPrev.replaceChildren() 被丢弃，listener 自动释放，无累积。
      v.addEventListener("mouseenter", () => {
        v.controls = true;
        try { v.play().catch(() => {}); } catch (e) {}
      });
      v.addEventListener("mouseleave", () => {
        try { v.pause(); } catch (e) {}
        try { v.currentTime = 0; } catch (e) {}
        v.controls = false;
      });
      bdPrev.className = "h3d-plan-bd is-preview";
      bdPrev.appendChild(v);
      // ★ 已渲染分支不再铺 buildVeil() 玻璃浮层 —— 它会把视频画面
      //   "罩"在 backdrop-filter 模糊层下面，hover 时看上去一团糊，
      //   跟"鼠标滑过能看到视频"的诉求冲突。重渲入口走顶部"重渲已改段"，
      //   单段重渲也可以点时间线段块右键菜单（已存在），不需要在视频上
      //   浮按钮。未渲染分支继续铺，那里没视频、遮罩合理。
      hdPrev.querySelector(".stat").textContent = "已渲 · 悬停预览";
      hdPrev.querySelector(".stat").className = "stat is-ok";
      cardPrev.classList.remove("is-bad");
    } else {
      // 未渲染：本段首张参考图 + "未渲染" 提示，同样铺遮罩
      bdPrev.className = "h3d-plan-bd is-preview";
      const ph = h("div", "ph");
      const row = h("div", "ph-row");
      const phImg = document.createElement("img");
      const phSrc = refThumbFor(seg);
      if (phSrc) phImg.src = phSrc;
      const ic = h("div", "lb", "▶");
      ic.style.cssText = "font-size:18px;color:#30d158;opacity:.6;";
      const lb = h("div", "lb", "未渲染 · 显示首帧参考图");
      row.appendChild(ic);
      row.appendChild(lb);
      ph.appendChild(row);
      if (phSrc) ph.appendChild(phImg);
      bdPrev.appendChild(ph);
      bdPrev.appendChild(buildVeil());
      hdPrev.querySelector(".stat").textContent = "未渲染";
      hdPrev.querySelector(".stat").className = "stat is-bad";
    }
  }

  // 选中状态视觉：高亮左/右卡片 + 时间线缩略图
  function applySelection() {
    const idx = state.planSelectedIndex;
    if (idx > 0) {
      cardPrompt.classList.add("is-selected");
      if (cardPrev) cardPrev.classList.add("is-selected");
    } else {
      cardPrompt.classList.remove("is-selected");
      if (cardPrev) cardPrev.classList.remove("is-selected");
    }
  }

  // parser 段按钮：点哪个就切到哪一段的完整提示词
  function refreshSegBtns() {
    if (!segBtns) return;
    const segs = state.segments() || [];
    segBtns.replaceChildren();
    segs.forEach((s, i) => {
      const idx = i + 1;
      const b = h("button",
        "h3d-lang-tab" + (idx === state.planSelectedIndex ? " is-active" : ""), s.id);
      b.title = "第 " + idx + "/" + segs.length + " 段 · 新增 "
        + Number(s.new_seconds || 0).toFixed(1) + "s";
      b.onclick = () => select(idx);
      segBtns.appendChild(b);
    });
  }

  function render() {
    // 语言标签可用性先对齐（PACK 换过之后 has_en / has_zh 可能变）
    syncLangTabs();
    const segs = state.segments() || [];
    let idx = state.planSelectedIndex || 0;
    if (idx > segs.length) {
      idx = segs.length;
      state.planSelectedIndex = idx;
    }
    // idx = 0 表示"未选"，>0 是真正选中的段号。
    // parser 上没有时间线跟随，PACK 一解析出来就默认展示第 1 段，
    // 免得「完整分镜提示词」区一直空着等用户点（Director 保持未选语义不变）。
    if (idx === 0 && parserMode && segs.length > 0) {
      idx = 1;
      state.planSelectedIndex = 1;
    }
    refreshSegBtns();
    setPrompt(idx);
    setPreview(idx);
    applySelection();
    const dirty = state.dirtySegs ? state.dirtySegs.size : 0;
    editorWrap.tag.textContent = segs.length
      ? (dirty ? "已改 " + dirty + " 段" : segs.length + " 段")
      : "未解析";
    editorWrap.tag.className = "h3d-tag "
      + (segs.length ? (dirty ? "is-warn" : "is-ok") : "");
    if (btnGoRender) btnGoRender.disabled = !segs.length;
    if (previewWrap) {
      previewWrap.tag.textContent = idx > 0 && segs[idx - 1]
        ? String(segs[idx - 1].id || ("S" + idx)) : "未选";
      previewWrap.tag.className = "h3d-tag " + (idx > 0 ? "is-ok" : "");
    }
    refit(node);
  }

  // 暴露给 mountPanels：被 timeline 缩略图 click 调用
  function select(idx) {
    state.planSelectedIndex = idx > 0 ? idx : 0;
    render();
  }

  // 监听 Director 进度推送：渲染中的段自动成为"选中"
  function planProgressHandler(ev) {
    const d = ev.detail || {};
    if (String(d.node_id) !== String(node.id)) return;
    if (d.event === "segment_start") {
      // 用户没手动选过时（-1 / 0），跟随 activeIndex；已手动选过则不抢
      if (!state.planSelectedIndex || state.planSelectedIndex < 0) {
        select(d.index);
      }
    } else if (d.event === "finish") {
      // 全部完成：选最后一段
      const last = state.segments().length;
      if (last > 0) select(last);
    } else if (d.event === "plan") {
      // 重新规划时清掉旧选择（state.planSelectedIndex 保持 0）
      select(0);
    }
  }
  api.addEventListener("h3.director.progress", planProgressHandler);

  // 重选按钮：回到空闲
  btnReset.onclick = (e) => { e.stopPropagation(); select(0); };

  // 初次渲染
  render();

  // 剧本页与渲染页共享同一份选中态，但各自只挂载自己的视图。
  return {
    editorSec: editorWrap.sec,
    previewSec: previewWrap ? previewWrap.sec : null,
    editorBadge: editorWrap.badge,
    previewBadge: previewWrap ? previewWrap.badge : null,
    render, select,
    cleanup: () => {
      try { api.removeEventListener("h3.director.progress", planProgressHandler); }
      catch (e) { /* 不支持移除就算了 */ }
    },
  };
}

/* ------------------------------------------------------------------ */
/* 装配                                                                */
/* ------------------------------------------------------------------ */
// app 拿不到时不要让它把整个模块炸掉：换成空实现，至少别的节点不受影响，
// 控制台也能看到明确原因。
/* ------------------------------------------------------------------ */
/* 挂载时机：自定义节点 JS 是异步 import 的，等它跑起来时画布节点早已建好，
 *  nodeCreated 不会补触发已存在的节点。故三条路全挂（init/afterConfigureGraph
 *  + 轮询兜底 + nodeCreated），靠 node.__h3dMounted 做幂等。             */
/* ------------------------------------------------------------------ */

/** 节点类型：1.51.10 内部一律读 constructor.comfyClass，这里三种都试。 */
function nodeClass(node) {
  try {
    return ((node && node.constructor && node.constructor.comfyClass)
            || (node && node.comfyClass) || (node && node.type)) || "";
  } catch (e) {
    return "";
  }
}

// 面板挂载目标：H3Director 挂完整面板；H3PromptPackParser 只挂「剧本 PACK +
// 分镜提示词编辑器」（parser 没有 run_segments / 进度事件这些 Director 专属控件）。
// 原来两套编辑器（h3_shot_editor.js 挂 parser+director、h3_director.js 挂 director）
// 在 700 上叠成两个 DOM widget 面板互相打架 —— 现在统一由本文件承担。
function isDirector(node) {
  const c = nodeClass(node);
  return c === "H3Director" || c === "H3PromptPackParser";
}

/** 当前节点是不是 H3PromptPackParser（决定挂完整面板还是精简面板）。 */
function isParserNode(node) {
  return nodeClass(node) === "H3PromptPackParser";
}

/**
 * 单独构建一个子面板。崩了就返回一个"这个模块挂了"的占位块 + 空方法，
 * 保证另外两个子面板和整个 DOM widget 都还能出来。
 */
function safePanel(name, fn) {
  try {
    return fn();
  } catch (e) {
    const msg = (e && e.message) || String(e);
    diag.lastErr = name + " 面板: " + msg;
    console.error("[H3 Director] 子面板[" + name + "] 构建失败：", e);
    const sec = h("div", "h3d-sec");
    const hd = h("div", "h3d-hd");
    const badge = h("span", "h3d-ix", "!");
    hd.appendChild(badge);
    hd.appendChild(h("span", "h3d-title", "⚠ " + name));
    hd.appendChild(h("span", "h3d-tag is-bad", "构建失败"));
    const bd = h("div", "h3d-bd");
    bd.appendChild(h("div", "h3d-status is-error", msg));
    sec.appendChild(hd);
    sec.appendChild(bd);
    return { sec, badge, parse() {}, render() {}, refreshRendered() {} };
  }
}

/* ---- 诊断条：默认关闭 ----
 * 这个右下角浮层本来就只是"不开 devtools 也能看到跑到哪一步"的临时脚手架，
 * 平时碍事，所以默认不插 DOM。真要排查时，在 DevTools Console 里跑一行：
 *     localStorage.setItem("h3d.diag", "1")
 * 然后刷新页面（Ctrl+Shift+R）即可重新出现；排查完删掉：
 *     localStorage.removeItem("h3d.diag")
 */
const DIAG_ENABLED = (() => {
  try { return String(localStorage.getItem("h3d.diag") || "") === "1"; }
  catch (e) { return false; }
})();

const diag = { appOk: !!(app && app.registerExtension), graphOk: false,
               found: 0, mounted: 0, drift: 0, lastErr: "", el: null };

function diagRender() {
  const el = diag.el;
  if (!el || !el.isConnected) return;
  const lines = [
    "app 可用: " + ((app && app.registerExtension) ? "是" : "否  (还没注册上)"),
    "画布已就绪: " + (diag.graphOk ? "是" : "否"),
    "图上 H3Director: " + diag.found + " 个",
    "已挂上面板: " + diag.mounted + " 个",
  ];
  // v19：面板代理字段与节点 schema 的漂移计数（见 buildWidgetSection）。
  if (diag.drift > 0) lines.push("schema 漂移字段: " + diag.drift + " 个（console 有名单）");
  if (diag.lastErr) lines.push("最近错误: " + diag.lastErr);
  el.textContent = "";
  // 挂上了就别一直杵在屏幕上：6 秒后自己消失。
  // （原逻辑还要求 !diag.lastErr，结果一旦记过一次错误就永远不消失 —— 这正是
  //   "常驻标签"的直接原因。错误改走 console，屏幕上不再赖着。）
  if (diag.lastErr && typeof console !== "undefined") {
    console.warn("[H3 Director] diag:", diag.lastErr);
  }
  if (diag.mounted > 0 && !diag._armed) {
    diag._armed = true;
    setTimeout(() => { if (diag.el) { diag.el.remove(); diag.el = null; } }, 6000);
  }
  const title = h("div");
  title.textContent = "ComfyUI-Marquee-Director 诊断";
  title.style.cssText = "font-weight:700;margin-bottom:4px;";
  el.appendChild(title);
  lines.forEach((s) => { const d = h("div"); d.textContent = s; el.appendChild(d); });
}

function diagInit() {
  if (!DIAG_ENABLED) return;
  if (diag.el || typeof document === "undefined" || !document.body) return;
  const el = h("div");
  el.id = "h3d-diag";
  el.style.cssText = "position:fixed;right:14px;bottom:14px;z-index:99999;"
    + "min-width:200px;max-width:300px;padding:8px 12px 10px;"
    + "border:1px solid #4a9;border-radius:8px;"
    + "background:rgba(8,20,18,.94);color:#bfe;font:11px/1.7 system-ui,sans-serif;"
    + "white-space:pre-wrap;word-break:break-all;box-shadow:0 4px 18px rgba(0,0,0,.5);";
  const x = h("div");
  x.textContent = "×";
  x.style.cssText = "position:absolute;top:1px;right:7px;cursor:pointer;"
    + "opacity:.65;font-size:15px;line-height:1;";
  x.onclick = () => { el.remove(); diag.el = null; };
  el.appendChild(x);
  diag.el = el;
  document.body.appendChild(el);
  diagRender();
}

/** 扫一遍画布，给所有还没挂面板的 H3Director 挂上。 */
function sweep() {
  try {
    if (!app) app = _fromWindow("app");
    const g = app && app.graph;
    if (!g) return 0;
    diag.graphOk = true;
    const list = g._nodes || g.nodes || [];
    let found = 0;
    for (const n of list) {
      if (!isDirector(n)) continue;
      found += 1;
      mountPanels(n);
    }
    diag.found = found;
  } catch (e) {
    diag.lastErr = "sweep: " + ((e && e.message) || e);
  }
  diagRender();
  return diag.found;
}

/* ------------------------------------------------------------------ */
/* v20 · Apple 导航壳 + 渲染前体检                                       */
/* ------------------------------------------------------------------ */
/** 取体检报告。走 ComfyUI 的 api.fetchApi（同源、带正确 base），没有就用 fetch。 */
function h3dFetchPreflight(force) {
  const route = "/h3/preflight" + (force ? "?refresh=1" : "");
  if (api && typeof api.fetchApi === "function") {
    return api.fetchApi(route).then((r) => r.json());
  }
  return fetch("/api" + route).then((r) => r.json());
}

const H3D_PF_LABEL = { ok: "正常", warn: "注意", error: "错误", unknown: "未知" };

/** 「诊断」版块：调用 /h3/preflight 只读体检接口。 */
function buildPreflightPanel(node, state) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead("•", "渲染前体检");
  const bd = h("div", "h3d-bd");
  const actions = h("div", "h3d-pf-actions");
  const btn = h("button", "h3d-pf-btn", "重新检查");
  btn.type = "button";
  actions.appendChild(btn);
  const note = h("span", "h3d-pf-count", "只读 · 不回传路径 / 会话名");
  actions.appendChild(note);
  const rows = h("div", "h3d-pf");
  bd.appendChild(actions);
  bd.appendChild(rows);
  sec.appendChild(head.hd);
  sec.appendChild(bd);
  collapsible(node, bd, head.hd);

  let report = null;
  let busy = false;

  function paint(data) {
    report = data || report;
    state.preflightReport = report;
    rows.textContent = "";
    if (!report || !Array.isArray(report.checks)) {
      rows.appendChild(h("div", "h3d-pf-detail", "还没有体检结果，点「重新检查」。"));
      return;
    }
    report.checks.forEach((c) => {
      const row = h("div", "h3d-pf-row is-" + (c.status || "unknown"));
      row.appendChild(h("span", "h3d-pf-dot"));
      const mid = h("div");
      mid.appendChild(h("div", "h3d-pf-name", c.label || c.id || "检查项"));
      mid.appendChild(h("div", "h3d-pf-detail",
        (H3D_PF_LABEL[c.status] || c.status || "") + " · " + (c.detail || "")));
      if (c.fix) mid.appendChild(h("div", "h3d-pf-fix", "建议：" + c.fix));
      row.appendChild(mid);
      row.appendChild(h("span", "h3d-pf-count",
        H3D_PF_LABEL[c.status] || c.status || ""));
      rows.appendChild(row);
    });
    const env = report.environment || {};
    rows.appendChild(h("div", "h3d-pf-detail",
      "环境：Python " + (env.python || "未知") + " · ComfyUI " + (env.comfy || "未知")
      + " · " + (env.plugin || "")));
    if (state && state.onPreflight) state.onPreflight(report);
  }

  async function refresh(force) {
    if (busy) return;
    busy = true;
    btn.disabled = true;
    btn.textContent = "检查中…";
    try {
      const data = await h3dFetchPreflight(!!force);
      // ★ 点了「重新检查」却拿回缓存，说明 ?refresh=1 没真的生效（服务端 TTL
      //   或参数名改了）。这种情况下旧结果会顶着"刚检查过"的脸显示 —— 这正是
      //   /h3/preflight 下发 ``cached`` 的意义，别把它当装饰删掉。
      if (force && data && data.cached === true) {
        note.textContent = "· 这次返回的仍是缓存，并未重新检查";
      } else {
        note.textContent = "只读 · 不回传路径 / 会话名";
      }
      paint(data && data.ok === false && data.report ? data.report
            : (data && data.report) || null);
    } catch (err) {
      paint({ status: "error", environment: {}, checks: [{
        id: "transport", label: "体检服务", status: "error",
        detail: (err && err.message) || String(err),
        fix: "确认 ComfyUI 已重启，且 /h3/preflight 路由注册成功。",
      }] });
    } finally {
      busy = false;
      btn.disabled = false;
      btn.textContent = "重新检查";
    }
  }

  btn.addEventListener("click", () => refresh(true));
  refresh(false);                       // 打开面板时自动体检一次（30s 服务端缓存）
  return {
    sec, badge: head.badge,
    render: () => paint(report),
    refresh: () => refresh(true),
  };
}

function buildScriptQcPanel(node, state, pack) {
  const sec = h("div", "h3d-sec");
  const head = sectionHead("•", "剧本质检");
  const bd = h("div", "h3d-bd");
  const actions = h("div", "h3d-pf-actions");
  const btn = h("button", "h3d-pf-btn", "重新解析");
  btn.type = "button";
  actions.appendChild(btn);
  actions.appendChild(h("span", "h3d-pf-count", "PACK 问题与自动修复记录"));
  const rows = h("div", "h3d-pf");
  bd.appendChild(actions);
  bd.appendChild(rows);
  sec.appendChild(head.hd);
  sec.appendChild(bd);
  collapsible(node, bd, head.hd);

  function addRow(kind, title, detail) {
    const row = h("div", "h3d-pf-row is-" + kind);
    row.appendChild(h("span", "h3d-pf-dot"));
    const mid = h("div");
    mid.appendChild(h("div", "h3d-pf-name", title));
    mid.appendChild(h("div", "h3d-pf-detail", detail));
    row.appendChild(mid);
    row.appendChild(h("span", "h3d-pf-count", H3D_PF_LABEL[kind] || kind));
    rows.appendChild(row);
  }

  function render() {
    rows.textContent = "";
    const data = state.packData;
    if (!data) {
      head.tag.textContent = state.packError ? "解析失败" : "未解析";
      head.tag.className = "h3d-tag " + (state.packError ? "is-bad" : "");
      addRow(state.packError ? "error" : "unknown", "等待有效 PACK",
        state.packError || "解析成功后，这里会集中显示剧本问题与自动修复记录。");
      return;
    }
    const issues = h3IssueList(data.issues);
    const fixes = Array.isArray(data.fixes) ? data.fixes : [];
    // ★ 头部徽标按后端的 ``fatal`` **分档**，不是"有条目就红、且一律叫注意"：
    //   实测一份缺 detailed_description 的稿子（1 条阻断 + 4 条提醒）顶着的却是
    //   "5 项注意"绿色以下——阻断被这个词压平；反过来只有提醒的稿子（源文提示）
    //   红得像要失败。行已经分红黄了，头部必须说同一件事。
    const nFatal = issues.filter((it) => it.fatal).length;
    const nWarn = issues.length - nFatal;
    head.tag.textContent = state.packError ? "解析失败"
      : (nFatal ? nFatal + " 项阻断"
                  + (nWarn ? " · " + nWarn + " 项注意" : "")
                : (nWarn ? nWarn + " 项注意" : "通过"));
    head.tag.className = "h3d-tag "
      + (state.packError || nFatal ? "is-bad" : (nWarn ? "is-warn" : "is-ok"));
    if (state.packError) addRow("error", "本次解析失败", state.packError);
    if (!issues.length && !state.packError) {
      addRow("ok", "未发现阻断问题", "PACK 结构、时长与提示词字段通过当前规则检查。");
    }
    // ★ 红/黄由后端的 ``fatal`` 决定（旧写法拿中文子串 test，后端一改措辞就
    //   全线变黄）。行名带上 ``code``：截图来排查时能直接看出是哪条规则。
    issues.forEach((item) => {
      addRow(item.fatal ? "error" : "warn",
        item.code ? "剧本问题 · " + item.code : "剧本问题", item.text);
    });
    fixes.forEach((item) => addRow("ok", "已自动修复", String(item)));
  }

  btn.addEventListener("click", () => {
    if (pack && typeof pack.parse === "function") pack.parse();
  });
  render();
  return { sec, badge: head.badge, render };
}

function buildOverviewPanel(node, state, timeline) {
  const sec = h("section", "h3d-sec h3d-overview");
  sec.setAttribute("aria-label", "项目总览");
  const hero = h("div", "h3d-hero");
  const eyebrow = h("div", "h3d-eyebrow", "LOCAL MINIMAX H3");
  const title = h("div", "h3d-hero-title", "未命名项目");
  const sub = h("div", "h3d-hero-sub", "先连接 PACK 与参考图，再开始连续长镜头渲染。");
  const badges = h("div", "h3d-badges");
  hero.appendChild(eyebrow);
  hero.appendChild(title);
  hero.appendChild(sub);
  hero.appendChild(badges);
  sec.appendChild(hero);

  // M3 4 步工作流管线步进条：剧本 → 准备 → 渲染 → 诊断，点击直达对应页签
  const stepper = h("div", "h3d-stepper");
  const stepEls = {};
  [
    ["script", "1", "剧本", "待解析"],
    ["setup", "2", "准备", "参考图/画幅"],
    ["render", "3", "渲染", "等待开始"],
    ["health", "4", "诊断", "未检查"],
  ].forEach(([view, no, label, subText]) => {
    const btn = h("button", "h3d-step");
    btn.type = "button";
    const num = h("span", "h3d-step-no", no);
    const copy = h("span", "h3d-step-copy");
    copy.appendChild(h("span", "h3d-step-title", label));
    const subEl = h("span", "h3d-step-sub", subText);
    copy.appendChild(subEl);
    btn.appendChild(num);
    btn.appendChild(copy);
    btn.addEventListener("click", () => navigate(view));
    stepEls[view] = { btn, subEl };
    stepper.appendChild(btn);
  });
  sec.appendChild(stepper);

  const metrics = h("div", "h3d-metrics");
  const metricDefs = [
    ["shots", "分镜", "—", ""],
    ["duration", "成片时长", "—", ""],
    ["canvas", "输出画幅", "—", ""],
    ["refs", "参考图", "—", ""],
  ];
  const metricEls = {};
  metricDefs.forEach(([key, label, value, note]) => {
    const card = h("div", "h3d-metric");
    card.appendChild(h("div", "h3d-metric-k", label));
    const v = h("div", "h3d-metric-v", value);
    const n = h("div", "h3d-metric-sub", note);
    metricEls[key] = { v, n };
    card.appendChild(v);
    card.appendChild(n);
    metrics.appendChild(card);
  });
  sec.appendChild(metrics);

  const runCard = h("div", "h3d-card");
  const runHead = h("div", "h3d-card-hd");
  runHead.appendChild(h("div", "h3d-card-title", "渲染状态"));
  const runState = h("span", "h3d-badge is-neutral", "空闲");
  runHead.appendChild(runState);
  runCard.appendChild(runHead);
  const runText = h("div", "h3d-run-text", "等待开始");
  runCard.appendChild(runText);
  const progress = h("div", "h3d-progress");
  progress.setAttribute("role", "progressbar");
  progress.setAttribute("aria-label", "分镜渲染进度");
  const progressFill = h("div", "h3d-progress-fill");
  progress.appendChild(progressFill);
  runCard.appendChild(progress);
  const actions = h("div", "h3d-actions");
  const primary = h("button", "h3d-btn h3d-btn-hero is-primary", "继续渲染");
  primary.type = "button";
  const secondary = h("button", "h3d-btn h3d-btn-hero", "编辑分镜");
  secondary.type = "button";
  const health = h("button", "h3d-btn h3d-btn-hero", "渲染前检查");
  health.type = "button";
  actions.appendChild(primary);
  actions.appendChild(secondary);
  actions.appendChild(health);
  runCard.appendChild(actions);
  sec.appendChild(runCard);

  const detailGrid = h("div", "h3d-detail-grid");
  const nextCard = h("div", "h3d-card");
  nextCard.appendChild(h("div", "h3d-card-title", "下一步"));
  const nextList = h("div", "h3d-next");
  nextCard.appendChild(nextList);
  detailGrid.appendChild(nextCard);
  const outputCard = h("div", "h3d-card");
  outputCard.appendChild(h("div", "h3d-card-title", "输出与恢复"));
  const outputList = h("div", "h3d-output-list");
  outputCard.appendChild(outputList);
  const packActions = h("div", "h3d-actions is-compact");
  const exportBtn = h("button", "h3d-btn", "导出导演包");
  exportBtn.type = "button";
  const importBtn = h("button", "h3d-btn", "导入导演包");
  importBtn.type = "button";
  packActions.appendChild(exportBtn);
  packActions.appendChild(importBtn);
  outputCard.appendChild(packActions);
  detailGrid.appendChild(outputCard);
  sec.appendChild(detailGrid);

  function badge(text, kind) {
    // 自动规范化 kind，避免传入 "is-blue" 时拼出 "is-is-blue" 导致着色失效
    const k = String(kind || "neutral").replace(/^is-/, "");
    const el = h("span", "h3d-badge is-" + k, text);
    badges.appendChild(el);
    return el;
  }

  function navigate(id) {
    if (state.navigate) state.navigate(id);
  }

  function addNext(label, detail, view, action) {
    const row = h("button", "h3d-next-row");
    row.type = "button";
    const dot = h("span", "h3d-next-dot");
    const copy = h("span", "h3d-next-copy");
    copy.appendChild(h("span", "h3d-next-label", label));
    copy.appendChild(h("span", "h3d-next-detail", detail));
    row.appendChild(dot);
    row.appendChild(copy);
    row.appendChild(h("span", "h3d-next-arrow", "›"));
    row.addEventListener("click", () => action ? action() : navigate(view));
    nextList.appendChild(row);
  }

  function render() {
    const pack = state.packData;
    const header = (pack && pack.header) || {};
    const segments = state.segments() || [];
    // ★ project / mode 只住在 pack.header 里（routes._pack_preview 的顶层键是
    //   header / segments / session_name / issues…，没有平铺的 project、mode）。
    //   以前写的 `(pack && pack.project)` 恒为 undefined，看着像"两种后端形态都
    //   兼容"，实际是把兜底顺序排了个 never 在中间。
    const project = header.project || "未命名项目";
    title.textContent = project;
    badges.textContent = "";
    badge("本地推理", "is-blue");
    badge(header.mode || "MiniMax H3", "is-neutral");
    if (state.packError) badge("PACK 待修复", "is-error");
    else if (segments.length) badge("剧本已就绪", "is-ok");

    let refs = [];
    try { refs = refSlotImages(node).filter((s) => s.file); } catch (e) { refs = []; }
    const used = new Set();
    segments.forEach((s) => (s.pictures || []).forEach((n) => used.add(Number(n))));
    const missing = [...used].filter((n) => !refs.some((s) => s.slot === n)).sort((a, b) => a - b);
    const outputLabel = state.outputInfo && state.outputInfo.label;
    const totalNew = segments.reduce((sum, s) => sum + Number(s.new_seconds || 0), 0);
    const durationSeconds = Math.max(0, Math.round(totalNew));
    const duration = totalNew > 0
      ? String(Math.floor(durationSeconds / 60)).padStart(2, "0") + ":"
        + String(durationSeconds % 60).padStart(2, "0")
      : (header.total_duration || "—");
    metricEls.shots.v.textContent = segments.length ? String(segments.length) : "—";
    metricEls.shots.n.textContent = segments.length ? "连续分段" : "等待 PACK";
    metricEls.duration.v.textContent = duration;
    metricEls.duration.n.textContent = totalNew > 0 ? "不含段间回放" : "新增内容时长";
    metricEls.canvas.v.textContent = outputLabel || header.aspect || "—";
    metricEls.canvas.n.textContent = outputLabel ? "实际输出尺寸" : (header.aspect || "跟随上游");
    metricEls.refs.v.textContent = refs.length + " / " + (used.size || "?");
    metricEls.refs.n.textContent = missing.length ? "缺 " + missing.join("/") : "已连接槽位";
    sub.textContent = segments.length
      ? (header.aspect ? header.aspect + " · " : "") + segments.length + " 个分镜 · 本地 ComfyUI 渲染"
      : "先连接 PACK 与参考图，再开始连续长镜头渲染。";

    const st = timeline && timeline.getStatus ? timeline.getStatus()
      : { running: false, done: 0, total: segments.length, text: "空闲" };
    const total = st.total || segments.length;
    const done = Math.min(st.done || 0, total || 0);
    const pct = total > 0 ? Math.round(done * 100 / total) : 0;
    progressFill.style.width = pct + "%";
    progress.setAttribute("aria-valuemin", "0");
    progress.setAttribute("aria-valuemax", String(total || 100));
    progress.setAttribute("aria-valuenow", String(total ? done : 0));
    progress.setAttribute("aria-valuetext", total ? done + " / " + total + " 段" : "尚无分镜");
    runText.textContent = st.text || "等待开始";
    runState.textContent = st.running ? "渲染中" : (total > 0 && done >= total ? "已完成" : "空闲");
    runState.className = "h3d-badge " + (st.running ? "is-blue" : (total > 0 && done >= total ? "is-ok" : "is-neutral"));
    primary.textContent = st.running ? "查看渲染进度"
      : (!segments.length ? "先编辑 PACK" : (total > 0 && done >= total ? "重新渲染" : "继续渲染"));

    nextList.textContent = "";
    const pf = state.preflightReport;
    const counts = (pf && pf.counts) || {};
    primary.disabled = !!counts.error;
    primary.title = counts.error
      ? "请先到「诊断」解决 " + counts.error + " 项渲染前错误"
      : "按当前断点状态继续渲染";
    if (state.packError) addNext("修复 PACK 解析", state.packError, "script");
    else if (!segments.length) addNext("连接并解析 PACK", "剧本是分镜、参考图与时间线的唯一数据源。", "script");
    if (counts.error) addNext("解决渲染前错误", counts.error + " 项错误会阻止可靠渲染。", "health");
    else if (counts.warn) addNext("查看渲染前注意", counts.warn + " 项注意需要确认。", "health");
    if (missing.length) addNext("补齐参考图", "剧本引用了图片 " + missing.join("/") + "。", "setup");
    if (state.dirtySegs && state.dirtySegs.size) {
      addNext("重渲已改分镜", state.dirtySegs.size + " 段提示词已修改。", "render",
        () => timeline && timeline.rerunDirty());
    }
    if (!nextList.children.length) addNext("开始连续渲染", "所有必需输入已就绪。", "render",
      () => timeline && timeline.resume());

    // 更新 4 步管线步进条与 Tab 角标
    const setStep = (key, cls, detail) => {
      const s = stepEls[key];
      if (!s) return;
      s.btn.className = "h3d-step" + (cls ? " is-" + cls : "");
      s.subEl.textContent = detail;
    };
    const scriptState = state.packError ? "error" : (segments.length ? "ok" : "warn");
    const setupState = missing.length ? "warn" : (refs.length ? "ok" : "active");
    const renderState = st.running ? "active"
      : (state.dirtySegs && state.dirtySegs.size ? "warn"
        : (total > 0 && done >= total ? "ok" : ""));
    const healthState = counts.error ? "error"
      : (counts.warn ? "warn" : (pf && pf.status === "ok" ? "ok" : ""));
    setStep("script", scriptState, state.packError ? "解析错误" : (segments.length ? segments.length + " 段就绪" : "待连接 PACK"));
    setStep("setup", setupState, missing.length ? "缺图 " + missing.join("/") : (refs.length ? refs.length + " 张已接" : "待核对画幅"));
    setStep("render", renderState, st.running ? "渲染中 " + done + "/" + total
      : (state.dirtySegs && state.dirtySegs.size ? state.dirtySegs.size + " 段待重渲"
        : (total > 0 ? done + "/" + total + " 段" : "空闲")));
    setStep("health", healthState, counts.error ? counts.error + " 项错误"
      : (counts.warn ? counts.warn + " 项注意" : (pf && pf.status === "ok" ? "全部通过" : "未检查")));
    if (state.updateTabBadges) {
      state.updateTabBadges({
        script: { dot: scriptState === "ok" ? "ok" : (scriptState === "error" ? "error" : "warn"), count: 0 },
        setup: { dot: missing.length ? "warn" : (refs.length ? "ok" : ""), count: missing.length },
        render: { dot: st.running ? "ok" : (state.dirtySegs && state.dirtySegs.size ? "warn" : ""), count: state.dirtySegs ? state.dirtySegs.size : 0 },
        health: { dot: healthState, count: (counts.error || 0) },
      });
    }

    outputList.textContent = "";
    const rows = [
      ["引擎", "本地 MiniMax H3"],
      ["费用", "无云端 API 费用"],
      ["恢复", "自动保留 manifest 与尾锚"],
      ["会话", sessionNameForOverview() || "渲染时自动解析"],
    ];
    rows.forEach(([k, v]) => {
      const row = h("div", "h3d-output-row");
      row.appendChild(h("span", "h3d-output-k", k));
      row.appendChild(h("span", "h3d-output-v", v));
      outputList.appendChild(row);
    });
  }

  function sessionNameForOverview() {
    try {
      const w = findWidget(node, "session_name");
      if (w && w.value) return String(w.value);
      const parser = findNodeByClass("H3PromptPackParser");
      const value = readStr(parser, "session_name", "");
      if (value) return value;
      return state.packData && state.packData.session_name || "";
    } catch (e) { return ""; }
  }

  primary.addEventListener("click", async () => {
    const st = timeline && timeline.getStatus ? timeline.getStatus() : null;
    if (st && st.running) { navigate("render"); return; }
    if (!state.segments().length) { navigate("script"); return; }
    if (st && st.total > 0 && st.done >= st.total) await timeline.full();
    else await timeline.resume();
  });
  secondary.addEventListener("click", () => navigate("script"));
  health.addEventListener("click", () => navigate("health"));
  exportBtn.addEventListener("click", () => h3ExportPack(node));
  importBtn.addEventListener("click", () => h3ImportPack(node));
  render();
  return { sec, render };
}

/** 五个任务视图（按真实导演制作动线排列）：总览 → 剧本 → 准备 → 渲染 → 诊断。 */
const H3D_VIEWS = [
  { id: "all", label: "总览" },
  { id: "script", label: "剧本" },
  { id: "setup", label: "准备" },
  { id: "render", label: "渲染" },
  { id: "health", label: "诊断" },
];

/** 把导航壳插到 root 最前面，返回 { setView, pill }。 */
function mountAppShell(node, root, sections, groups, state) {
  const bar = h("div", "h3d-appbar");
  const titles = h("div", "h3d-appbar-titles");
  titles.appendChild(h("div", "h3d-appbar-title", "Marquee Director"));
  titles.appendChild(h("div", "h3d-appbar-sub", "连续长镜头 · 本地分镜导演台"));
  const pill = h("button", "h3d-health-pill is-unknown");
  pill.type = "button";
  pill.title = "查看渲染前体检结果";
  pill.appendChild(h("span", "dot"));
  pill.appendChild(h("span", "text", "体检 · 未检查"));
  bar.appendChild(titles);
  bar.appendChild(pill);

  const tabbar = h("div", "h3d-tabbar");
  tabbar.setAttribute("role", "tablist");
  tabbar.setAttribute("aria-label", "导演台视图");
  const buttons = {};
  let panelSeq = 0;
  sections.forEach((s) => {
    if (s && !s.id) s.id = "h3d-panel-" + (++panelSeq);
  });
  H3D_VIEWS.forEach((v) => {
    const b = h("button", "");
    b.type = "button";
    b.id = "h3d-tab-" + v.id;
    b.dataset.view = v.id;
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", v.id === "all" ? "true" : "false");
    b.setAttribute("aria-controls", [...(groups[v.id] || [])].map((s) => s.id).join(" "));
    b.tabIndex = v.id === "all" ? 0 : -1;
    b.appendChild(h("span", "h3d-tab-label", v.label));
    const dot = h("span", "h3d-tab-dot");
    const cnt = h("span", "h3d-tab-count");
    b.appendChild(dot);
    b.appendChild(cnt);
    b.__h3dDot = dot;
    b.__h3dCount = cnt;
    if (!groups[v.id] || groups[v.id].size === 0) b.hidden = true;
    tabbar.appendChild(b);
    buttons[v.id] = b;
  });
  state.updateTabBadges = (map) => {
    Object.keys(map || {}).forEach((id) => {
      const b = buttons[id];
      if (!b || !b.__h3dDot || !b.__h3dCount) return;
      const info = map[id] || {};
      const n = Number(info.count || 0);
      b.__h3dDot.className = "h3d-tab-dot" + (info.dot && !n ? " is-" + info.dot : "");
      b.__h3dCount.textContent = n > 0 ? String(n) : "";
      b.__h3dCount.className = "h3d-tab-count" + (n > 0 ? " is-on" : "")
        + (info.dot === "error" ? " is-error" : "");
    });
  };

  function setView(id, focus) {
    if (!groups[id]) return;
    state.view = id;
    Object.keys(buttons).forEach((k) => {
      const on = k === id;
      buttons[k].setAttribute("aria-selected", on ? "true" : "false");
      buttons[k].tabIndex = on ? 0 : -1;
    });
    const show = groups[id];
    const visibleSecs = [];
    sections.forEach((s) => {
      if (!s) return;
      const visible = show.has(s);
      s.hidden = !visible;
      if (visible) {
        s.setAttribute("role", "tabpanel");
        s.setAttribute("aria-labelledby", buttons[id].id);
        visibleSecs.push(s);
      } else {
        s.removeAttribute("role");
        s.removeAttribute("aria-labelledby");
      }
    });
    // 切换页签时，若非源视频专属的可见版块全部折叠，自动展开首个主版块避免空页感。
    const mainBodies = visibleSecs
      .filter((s) => s.dataset.sourceOnly !== "1")
      .map((s) => s.querySelector(".h3d-bd"))
      .filter(Boolean);
    if (mainBodies.length > 0 && mainBodies.every((bd) => bd.classList.contains("collapsed"))) {
      mainBodies[0].classList.remove("collapsed");
      const firstSec = mainBodies[0].closest(".h3d-sec");
      if (firstSec) {
        firstSec.querySelectorAll("[aria-controls='" + mainBodies[0].id + "']").forEach((el) => {
          el.setAttribute("aria-expanded", "true");
        });
      }
    }
    if (focus && buttons[id]) buttons[id].focus();
    try { if (node.__h3dRelayout) node.__h3dRelayout(); else refit(node); }
    catch (e) { /* 布局层还没挂上，下次会补 */ }
  }

  H3D_VIEWS.forEach((v, i) => {
    buttons[v.id].addEventListener("click", () => setView(v.id));
    buttons[v.id].addEventListener("keydown", (ev) => {
      // Apple 的 tablist 操作逻辑：←/→ 切换，Home/End 跳两端。
      const order = H3D_VIEWS.filter((x) => groups[x.id] && groups[x.id].size > 0);
      const cur = order.findIndex((x) => x.id === v.id);
      if (cur < 0) return;
      let next = -1;
      if (ev.key === "ArrowRight") next = (cur + 1) % order.length;
      else if (ev.key === "ArrowLeft") next = (cur - 1 + order.length) % order.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = order.length - 1;
      if (next >= 0) {
        ev.preventDefault();
        const id = order[next].id;
        setView(id, true);
      }
    });
  });
  pill.addEventListener("click", () => {
    if (groups.health && groups.health.size) setView("health");
  });
  state.navigate = (id) => setView(id);
  state.onPreflight = (report) => {
    const counts = report.counts || {};
    const st = report.status || "unknown";
    pill.className = "h3d-health-pill is-" + st;
    const text = pill.querySelector(".text");
    if (text) {
      text.textContent = st === "ok"
        ? "体检 · 全部正常"
        : "体检 · " + (counts.error || 0) + " 错误 / " + (counts.warn || 0) + " 注意";
    }
    if (state.onPreflightApplied) state.onPreflightApplied(report);
  };

  const shellHd = h("div", "h3d-shell-hd");
  shellHd.appendChild(bar);
  shellHd.appendChild(tabbar);
  root.insertBefore(shellHd, root.firstChild);
  if (!groups.health || groups.health.size === 0) {
    // parser 节点没有体检版块，藏掉这个页签与顶栏体检按钮而不是留空。
    buttons.health.hidden = true;
    pill.hidden = true;
  }
  const visibleTabs = H3D_VIEWS.filter((v) => groups[v.id] && groups[v.id].size > 0).length;
  if (visibleTabs <= 1) tabbar.hidden = true;
  return { setView, pill };
}

/** 把面板装到一个 H3Director 节点上。幂等：装过就不重复装。 */
function mountPanels(node) {
    if (!node || node.__h3dMounted) return;
    try {
    injectCss();

    let overview = null;
    let scriptQc = null;
    const state = {
      packData: null,
      classifyRows: [],
      rendered: new Map(),
      // 段号 → 这段「质检不干净」的标记数组（/h3/session 的 qc 字段）。与
      // rendered 同生命周期，只在 absorbSession 里整体重建，别在别处往里写。
      segQc: new Map(),
      // 磁盘上「从 1 开始连续渲完」的段数，来自 /h3/session 的 done 字段。
      // 断点渲染前先问一次，好把"从第几段继续"写在提示里。
      done: 0,
      // 当前「功能规划」版块选中的段号（0 = 未选；1..N 才是真段号）。
      // 默认跟随正在渲染的分镜；用户点击分镜缩略图会改写它。
      planSelectedIndex: 0,
      // 「提示词已改、待重渲」的段号集合（1-based）。编辑提示词写回 PACK 后加进来；
      // 时间线据此打「✎ 已改」角标并提供一键重渲；该段真的开始重渲时清掉。
      dirtySegs: new Set(),
      // 提示词写回模式：
      //   "pack"     —— 写回外侧 PACK 文本框（PrimitiveStringMultiline，默认）
      //   "override" —— 写进 H3PromptPackParser 的 pack_override（不动原文，
      //                 execute 里优先读它）。原来是 h3_shot_editor.js 的独立开关，
      //                 现并入本文件统一管理。
      writeMode: "pack",
      // ★ 这份 PACK 里**真的有**哪几侧语言内容（后端 /h3/pack_preview 的
      //   has_en / has_zh）。现行 minimax-h3-shot-segment 技能只交付英文单版，
      //   此时 hasZh=false —— 「中文 ZH」标签必须藏掉。
      //   以前不区分：zh 侧在单语 PACK 上会退回英文内容，"中文"标签里显示的
      //   其实是英文；用户在那儿一编辑，lang="zh" 的替换还会打到英文段块上
      //   （实测 PACK 44079 → 31643 字符、S01 英文正文清零）。
      hasEn: true,
      hasZh: false,
      // 上一次解析失败的原因（""= 没失败）。★ 为什么需要它：
      //   parse() 失败时以前走 onPack(null)，把已解析的结果整个清空 —— 于是
      //   参考图面板拿不到 pictures，就把「不知道剧本写了什么」渲染成
      //   「⚠ 槽 1/2/3/4 接了图但剧本没引用 —— H3 不会把它画进画面」。
      //   那是在用"我不知道"冒充"剧本没写"，用户会以为剧本坏了。
      //   现在失败**保留**上一次结果，并把原因显式说出来。
      packError: "",
      // 剧本是否**已知**：解析成功且真的解出了分镜。
      //   packData 为 null（还没解析 / 解析失败）或 segments 为空，都算"未知"，
      //   此时任何「剧本没引用 <Picture N>」的结论都是无中生有。
      packKnown: () => !!(state.packData && (state.packData.segments || []).length),
      // 当前 PACK 源文本：统一走模块级 h3PackText()，与编辑器 / 写回共用同一份实现
      // （原来这里内联了一份一模一样的查找逻辑，两处容易走偏）。
      packText: () => h3PackText(),
      classify: () => {
        if (Array.isArray(state.classifyRows) && state.classifyRows.length) {
          return state.classifyRows;
        }
        const w = findWidget(node, "ref_classify");
        const raw = w ? w.value : null;
        if (raw == null || raw === "") return [];
        try {
          const parsed = JSON.parse(raw);
          /* ★★ 必须校验是**数组**。以前只写 `|| []`，只能兜住 falsy：
           *   JSON.parse 返回数字 / 字符串 / true / 对象时会被原样返回，
           *   下游 `saved.find(...)` 立刻 TypeError。
           *   实测（2026-09-20）：工作流里本节点的 widgets_values 被写成了
           *   "全部输入位"序（25 项），而前端是**按位置**灌给可序列化控件的
           *   （19 个），于是 ref_classify 拿到的是 crf 的 14.0 →
           *   JSON.parse("14") === 14 → `saved.find is not a function`
           *   → 参考图面板整块渲染失败、时间线第 N 格也一起炸
           *   （段块走 refThumbFor → segRefMetas → classify()）。
           *   这里兜住它：分类表只能是数组，不是数组就当没有分类，
           *   别让一个坏值把两块面板拖下水。 */
          if (Array.isArray(parsed)) return parsed;
          // 单个对象（{slot,kind,name}）是历史脏数据，包一层还能救回来
          if (parsed && typeof parsed === "object" && "slot" in parsed) return [parsed];
          console.warn("[H3 Director] ref_classify 不是数组，已按「无分类」处理：", raw);
          return [];
        } catch (e) {
          return [];
        }
      },
      onPack: (d) => {
        state.packData = d;
        state.packError = "";
        /* ★ 会话名统一：脚本剧本名 + v 序列号（<剧本名>_vN），由后端一处推导。
           PACK 一解析完就把这个名字同步给「H3 链路设置」和「PACK 解析器」两处
           session_name 控件 —— 以前链路设置停在 PROJECT_NAME_FIX3、解析器用 v5，
           Director 每次开工都报"会话名不一致"。目录仍剥回 vN，已渲段照旧命中。 */
        try {
          const unified = String((d && d.session_name) || "").trim();
          if (unified) {
            ["H3ChainSettings", "H3PromptPackParser"].forEach((cls) => {
              const n = findNodeByClass(cls);
              if (n) h3SetWidgetText(n, "session_name", unified);
            });
          }
        } catch (e) { console.warn("[H3 Director] 会话名同步失败", e); }
        /* ★ 「清覆盖」自动做：pack_override 里留着一份正文被清空的旧稿时，
           面板和节点都会读它，编辑器只剩最后一段配乐、正文 0 词。
           后端给了 stale_pack_override 这个机器码；只要 ①-A 源文还在，
           就自动清空 override 并立刻重解析，不用用户自己找按钮。 */
        try {
          const codes = ((d && d.issues) || []).map((i) => i && i.code);
          const ov = String(h3ParseArgs().pack_override || "");
          const src = String((state.packText && state.packText()) || "").trim();
          if (ov && codes.indexOf("stale_pack_override") >= 0) {
            h3WritePackOverride("");
            console.warn("[H3 Director] pack_override 里是正文为空的旧稿，已自动清空并重新解析"
              + (src ? "" : "；①-A 剧本框也是空的，请把 PACK 粘回去"));
            setTimeout(() => {
              try { if (pack && pack.parse) pack.parse(); } catch (e) {}
            }, 60);
            return;
          }
        } catch (e) { /* 自动清理失败不打断面板渲染 */ }
        // 子面板可能构建失败（那时它是个空壳）、parser 上部分面板压根不挂（null），
        // 所以每个都要判空，别让回调把整条链打断。
        // ★ 但**必须打日志**：以前这里的 catch 是空的（`catch (e) {}`），
        //   于是"某个子面板刷新时抛异常"完全无声 —— 界面留下一半新一半旧的
        //   残骸（实测：输出规格显示 4 段、时间线却停在 3 段、参考图说未解析），
        //   排查时完全看不出是谁炸的。静默失败比崩溃更难查。
        try { output && output.render && output.render(); }
        catch (e) { console.error("[H3 Director] 输出规格刷新失败：", e); }
        try { timeline && timeline.render && timeline.render(); }
        catch (e) { console.error("[H3 Director] 时间线刷新失败：", e); }
        try { faceQc && faceQc.render && faceQc.render(); }
        catch (e) { console.error("[H3 Director] 修脸质检刷新失败：", e); }
        try { refs && refs.render && refs.render(); }
        catch (e) { console.error("[H3 Director] 参考图刷新失败：", e); }
        // 功能规划版块的「分镜提示词」编辑区要从最新解析结果刷新内容
        // （尤其 PACK 被外部/写回接口改过之后），否则显示会陈旧。
        try { plan.render && plan.render(); }
        catch (e) { console.error("[H3 Director] 分镜提示词刷新失败：", e); }
        try { scriptQc && scriptQc.render && scriptQc.render(); }
        catch (e) { console.error("[H3 Director] 剧本质检刷新失败：", e); }
        if (overview) overview.render();
        // PACK 解析完才知道会话名（session_name 控件空着时用它），所以
        // 「已渲染到第几段」必须等这一下再拉 —— 首屏那次 refreshRendered
        // 是在 pack 解析之前跑的，名字还是空串（后端退到 h3_pack），拉回来是空的。
        try { timeline && timeline.refreshRendered && timeline.refreshRendered(); }
        catch (e) { console.error("[H3 Director] 时间线拉取已渲段失败：", e); }
      },
      /** 解析失败（网络抖动 / 读不到文本框 / 后端 400）。
       *
       *  ★ 与 onPack(null) 的关键区别：**不动 state.packData**。
       *    一次失败就把已解析的结果清空，代价是整块面板集体失忆 ——
       *    参考图面板会把"不知道剧本写了什么"说成"剧本没引用 <Picture N>"，
       *    时间线清空、输出规格回退。上一次成功的结果永远比"什么都不知道"
       *    更有用，所以这里只标记原因、照常重绘，让各面板自己决定怎么措辞。 */
      onPackFail: (msg) => {
        state.packError = String(msg || "解析失败");
        try { output && output.render && output.render(); }
        catch (e) { console.error("[H3 Director] 输出规格刷新失败：", e); }
        try { timeline && timeline.render && timeline.render(); }
        catch (e) { console.error("[H3 Director] 时间线刷新失败：", e); }
        try { faceQc && faceQc.render && faceQc.render(); }
        catch (e) { console.error("[H3 Director] 修脸质检刷新失败：", e); }
        try { refs && refs.render && refs.render(); }
        catch (e) { console.error("[H3 Director] 参考图刷新失败：", e); }
        try { plan.render && plan.render(); }
        catch (e) { console.error("[H3 Director] 分镜提示词刷新失败：", e); }
        try { scriptQc && scriptQc.render && scriptQc.render(); }
        catch (e) { console.error("[H3 Director] 剧本质检刷新失败：", e); }
        if (overview) overview.render();
      },
      onClassify: (rows) => {
        state.classifyRows = rows;
      },
      segments: () => (state.packData ? state.packData.segments : []),
      renderedUrl: (i) => state.rendered.get(i) || "",
    };

    // 节点删除时统一清理监听器 / 观察器，避免内存泄漏和删节点后报错。
    const cleanups = [];
    function addCleanup(fn) { cleanups.push(fn); }

    const root = h("div", "h3d");
    // ★ 自愈历史脏值：老工作流里存过被撑爆的高度（实测 2,693,023px），加载
    //   瞬间画布就卡住，等不及第一次 panelLayout 把它压回来。挂载前先收回安全
    //   范围；正常工作流（高度本来就 < 上限）不受影响。
    try {
      if (node && node.size && node.size[1] > H3D_PANEL_MAX_H * 2) {
        node.size[1] = H3D_PANEL_MAX_H;
      }
    } catch (e) { /* 忽略 */ }

    /* ★★ 数据体检横幅（2026-09-20 坑 49）。
     *  `widgets_values` 与「可序列化控件」对不上 → 前端**按位置**灌值会整体错位，
     *  面板读到的参数根本不是你以为的那个（实测 ref_classify 读成了 crf 的 14.0）。
     *  这类问题以前只会表现成"某个版块坏了"，根因完全看不出来 —— 现在直接挂在
     *  面板最顶上。放这里而不是某个子面板里：它是**节点级**的数据问题，
     *  不该让某一个版块背锅，也免得被子面板的渲染异常连带吞掉。 */
    try {
      const mis = h3WidgetAlignment(node);
      if (mis) {
        const el = h("div", "h3d-note is-warn is-fatal");
        el.style.margin = "0 0 8px 0";
        el.textContent = "⚠ 本节点保存的 widgets_values 与控件数对不上（"
          + mis.got + " 项 vs " + mis.want + " 个控件）—— 参数会整体错位，"
          + "面板读到的值可能不是你以为的那个"
          + (mis.bad.length
             ? "（例如 " + mis.bad[0].name + " 读到的是 " + JSON.stringify(mis.bad[0].pos)
               + "，按名字应该是 " + JSON.stringify(mis.bad[0].named) + "）"
             : "")
          + "。修法二选一：① 把该节点的 widgets_values 按「只含可序列化控件」重排"
          + "（去掉 settings / shots_json / pack_info / video / chain_state / ref_images "
          + "这些 socket 槽位）；② 打开设置 Comfy.Workflow.NamedValuesRestore，"
          + "让 ComfyUI 按名字还原。";
        root.appendChild(el);
        console.error("[H3 Director] widgets_values 与控件数对不上（参数会整体错位）：", mis);
      }
    } catch (e) { /* 体检失败不影响面板 */ }

    // 版块顺序 = 人的操作顺序：先填参数 → 定怎么切 → 读剧本 →
    // 定成片规格 → 调画质 → 输出开关 → 核参考图 → 看渲染进度 → 核当前规划。
    // 每个子面板各自独立构建：任何一个崩掉都只坏它自己，其余照常显示。
    // （以前是一整块 try，时间线里一个 SVG 画不出来就整个面板都没了。）
    // parser 节点（720）：没有 run_segments / 进度事件等 Director 专属控件，
    // 只挂「剧本 PACK + 分镜提示词编辑器」，参数 / 输出规格 / 参考图 / 时间线全跳过。
    const parserOnly = isParserNode(node);
    const built = [];
    if (!parserOnly) {
      PARAM_SECTIONS.forEach((spec) => {
        built.push(safePanel(spec.title, () => buildWidgetSection(node, spec)));
      });
    }
    // 「剧本 PACK」概览版块：Director 上正常显示；parser 上**不显示**（头部信息
    // 项目/模式/时长/段数/画幅与「完整分镜提示词」区功能重复），但仍要构建它
    // 当「解析触发器」——它的 parse() 负责 POST /h3/pack_preview 并把结果推给
    // plan.render()，去掉会断掉「改 PACK → 编辑器刷新」这条链。
    const pack = safePanel("剧本 PACK", () => buildPackPanel(node, state));
    const output = parserOnly ? null
      : safePanel("输出规格", () => buildOutputPanel(node, state));
    const refs = parserOnly ? null
      : safePanel("参考图", () => buildRefPanel(node, state));
    const timeline = parserOnly ? null
      : safePanel("分镜时间线", () => buildTimelinePanel(node, state));
    // 修脸质检：只在 Director 上挂（parser 没有修脸口）。
    const faceQc = parserOnly ? null
      : safePanel("修脸质检", () => buildFaceQcPanel(node, state));
    const plan = safePanel("分镜提示词", () => buildPlanPanel(node, state));
    const editorPanel = plan && plan.editorSec
      ? { sec: plan.editorSec, badge: plan.editorBadge, render: plan.render }
      : plan;
    const previewPanel = plan && plan.previewSec
      ? { sec: plan.previewSec, badge: plan.previewBadge, render: plan.render }
      : null;
    // 子面板注册的全局监听器在节点删除时统一清理。
    if (timeline && timeline.cleanup) addCleanup(timeline.cleanup);
    if (plan && plan.cleanup) addCleanup(plan.cleanup);
    // 序号统一在这里发：某个版块因为"这个节点上没这几个参数"被跳过时，
    // 后面的编号会自动顶上来，不会出现 1 / 3 / 4 这种断号。
    if (!parserOnly) built.push(pack, editorPanel, output, refs, timeline, previewPanel);
    else built.push(editorPanel);
    if (faceQc) built.push(faceQc);

    /* v21：总览只展示项目仪表盘，编辑控件按任务进入准备/剧本/渲染/诊断。 */
    const preflight = parserOnly ? null
      : safePanel("渲染前体检", () => buildPreflightPanel(node, state));
    scriptQc = parserOnly ? null
      : safePanel("剧本质检", () => buildScriptQcPanel(node, state, pack));
    overview = parserOnly ? null
      : safePanel("项目总览", () => buildOverviewPanel(node, state, timeline));
    state.onPreflightApplied = () => { if (overview) overview.render(); };
    const allSections = built.map((p) => p && p.sec).filter(Boolean);
    if (overview && overview.sec) allSections.push(overview.sec);
    if (preflight && preflight.sec) allSections.push(preflight.sec);
    if (scriptQc && scriptQc.sec) allSections.push(scriptQc.sec);
    const paramSet = new Set((parserOnly ? []
      : built.slice(0, PARAM_SECTIONS.length)).filter((p) => p && p.sec)
      .map((p) => p.sec));
    const setOf = (...items) => new Set(items.filter(Boolean).map((x) => x.sec || x));
    // 序号与 DOM 顺序按真实操作动线排列：
    //   准备页优先呈现高频「参考图 → 输出规格 → 渲染设置/输出选项 → (折叠)源视频」
    //   剧本页汇总「剧本 PACK → 分镜提示词编辑器 → 剧本质检」（边改边查）
    const orderedBuilt = parserOnly
      ? [editorPanel]
      : [refs, output, ...built.slice(0, PARAM_SECTIONS.length), pack, editorPanel, timeline, previewPanel, faceQc];
    const groups = {
      all: setOf(overview),
      script: setOf(pack, editorPanel, scriptQc),
      setup: setOf(refs, output, ...paramSet),
      render: setOf(timeline, previewPanel, faceQc),
      health: setOf(preflight),
    };
    if (parserOnly) {
      groups.script = setOf(editorPanel);
      groups.setup = new Set();
      groups.render = new Set();
      groups.health = new Set();
    }
    state.reparse = () => { if (pack && pack.parse) pack.parse(); };
    state.repairSegment = (idx) => {
      if (timeline && timeline.repairSegment) timeline.repairSegment(idx);
    };
    state.onTimeline = () => { if (overview) overview.render(); };

    // 「功能规划」选中态要在时间线缩略图上同步高亮——
    // 时间线 click 也得回头通知 plan，两边都用 state.planSelectedIndex 当真相源。
    // 切段时不要 timeline.render() 整段重建（会重置所有 hover 弹层和 video），
    // 只走 timeline.setPlanHighlight() 翻一翻 className。
    state.planSelect = (idx) => {
      state.planSelectedIndex = idx > 0 ? idx : 0;
      plan.render();
      if (timeline && timeline.setPlanHighlight) timeline.setPlanHighlight();
    };
    // 提示词被编辑后由「功能规划」左栏回调：记下待重渲的段号，并让时间线打角标。
    // 用回调而不是让 buildPlanPanel 直接引用 timeline —— 两个子面板互不认识，
    // 统一走 state 这个共享真相源（和 planSelect 一个套路）。
    state.onDirty = (idx) => {
      if (!idx || idx <= 0) return;
      state.dirtySegs.add(idx);
      if (timeline && timeline.refreshDirty) timeline.refreshDirty();
      try { plan.render && plan.render(); } catch (e) {}
      if (overview) overview.render();
    };

    /* ---- 参考图变化「统一监听」：换图 / 断线 / 新接 → 所有用图的地方一起刷 ----
     *
     * 需求：「加载图片或换图后，参考图面板 + 分镜时间线缩略图 + 参与渲染的
     *        参考图全部自动刷新，逻辑连贯」。
     *
     * ★★ 为什么放在 mountPanels 这一层，而不是各面板内部：
     *   分镜时间线的缩略图（refThumbFor）和参考图卡片**吃的是同一个
     *   refSlotImages(node)**。如果监听只挂在参考图面板里，就会出现
     *   「卡片换成新图了、时间线缩略图还是旧的」这种半新半旧 —— 反而更迷惑。
     *   所以在这里统一监听，一处变化、通知全部视图。
     *
     * 双保险（两条路缺一不可）：
     *   ① onConnectionsChange —— 连线变动（新接 / 断开），即时。
     *   ② 轮询签名 —— widget 值变动。★ 换图**往往不动线**，只改 LoadImage 的
     *      image 控件值，① 完全抓不到。改动途径又特别多（画布下拉、拖入上传、
     *      API、Ctrl+Z 撤销），逐个给上游 widget 挂 callback 会在节点重渲染时
     *      丢失 —— 轮询签名是唯一覆盖全部途径的稳妥办法。
     *
     * 签名 = 各槽位「槽号:文件名」拼串；只在签名真的变了才重绘，避免每秒白刷。
     */
    function refSigNow() {
      try {
        return refSlotImages(node).map((s) => s.slot + ":" + (s.file || "")).join("|");
      } catch (e) {
        return "";
      }
    }
    let _refSig = refSigNow();
    let _refWatch = null;

    /** 参考图相关的所有视图一起重绘（顺序：先轻后重） */
    function renderAllRefViews() {
      invalidateRefSlots(node);                            // 主动全刷 = 状态已变
      try { refreshTokenViews(); } catch (e) {}                    // 提示词胶囊
      try { if (refs && refs.render) refs.render(); } catch (e) {}  // 参考图卡片
      try { if (timeline && timeline.render) timeline.render(); } catch (e) {}  // 时间线缩略图
      try { plan.render && plan.render(); } catch (e) {}          // 预览首帧参考图
      if (overview) overview.render();
    }
    function stopRefWatch() {
      if (_refWatch) { clearInterval(_refWatch); _refWatch = null; }
    }

    if (!parserOnly) {
      _refWatch = setInterval(() => {
        // 面板已脱离文档（节点删了 / 折叠重建）→ 停表，别越积越多越跑越慢
        if (!root.isConnected) { stopRefWatch(); return; }
        // ★ 轮询要读的是**真实**槽位状态，所以每次都比对前先把记忆化打掉 ——
        //   否则 refSlotImages() 在 100ms TTL 内直接返回旧值，这条轮询就成了
        //   拿缓存跟缓存比，签名永远不变，换图永远刷不出来。
        invalidateRefSlots(node);
        let sig = "";
        try { sig = refSigNow(); } catch (e) { return; }
        if (sig === _refSig) return;
        _refSig = sig;
        renderAllRefViews();
      }, 1000);
      addCleanup(stopRefWatch);        // 节点删除时统一停表

      // 连线变动：不等下一次轮询，立刻全量刷新
      try {
        const _prevConn = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
          try { if (_prevConn) _prevConn.apply(this, args); } catch (e) {}
          try {
            invalidateRefSlots(node);  // 连线变了，记忆化必然过期
            _refSig = refSigNow();     // 先同步签名，免得紧接着又重绘一次
            renderAllRefViews();
          } catch (e) {}
        };
      } catch (e) { /* 老版本 litegraph 没有这个钩子 */ }
    }
    state.clearDirty = (idx) => {
      if (idx && idx > 0) state.dirtySegs.delete(idx);
      else state.dirtySegs.clear();
      if (timeline && timeline.refreshDirty) timeline.refreshDirty();
      try { plan.render && plan.render(); } catch (e) {}
      if (overview) overview.render();
    };
    // 按各 Tab 页签内部真实顺序独立编号（从 1 开始），避免切页后看到 6、7、8 这类跨页序号。
    const tabOrder = {
      script: [pack, editorPanel, scriptQc],
      setup: [refs, output, ...built.slice(0, PARAM_SECTIONS.length)],
      render: [timeline, previewPanel, faceQc],
      health: [preflight],
    };
    Object.values(tabOrder).forEach((list) => {
      let tabNo = 0;
      list.forEach((p) => {
        if (!p || !p.sec) return;
        const ixEl = p.badge || p.sec.querySelector(".h3d-ix");
        if (!ixEl) return;
        tabNo += 1;
        ixEl.textContent = String(tabNo);
      });
    });
    // v22：M3 导航壳 + 管线步进总览；版块按高频优先级排列。
    const shell = mountAppShell(node, root, allSections, groups, state);
    if (overview && overview.sec) root.appendChild(overview.sec);
    orderedBuilt.forEach((p) => {
      if (p && p.sec) root.appendChild(p.sec);
    });
    if (scriptQc && scriptQc.sec) root.appendChild(scriptQc.sec);
    if (preflight && preflight.sec) root.appendChild(preflight.sec);
    shell.setView(parserOnly ? "script" : "all");
    // 参数面板 = built 里前 PARAM_SECTIONS.length 个（可能有个别为 null）。
    // parser 上压根没挂参数版块，直接空数组，别把 pack/plan 误当参数面板重复 render。
    const paramPanels = parserOnly ? []
      : built.slice(0, PARAM_SECTIONS.length).filter((p) => p && p.sec);
    // 纯数据字段：不用露出来，但也不能让它们把面板顶到下面去
    SILENT_WIDGETS.forEach((nm) => hideWidget(node, nm));
    // parser 上额外藏掉 pack_override —— 它是编辑器内部用的覆盖通道，
    // 露出来只会让用户误改（详见 pack_nodes.py 的 schema 注释）。
    if (parserOnly) hideWidget(node, "pack_override");
    // ★ Nodes 2.0 下 Vue 会在自己重渲染时（比如触发一次 props/state 更新）
    //   把我们手动打的隐藏样式覆盖回去，被代理的原生控件（"全局提示词"
    //   "分镜提示词"这些）就会复活，跟面板里的代理内容重复。只在挂载时
    //   隐藏一次治不了这个——只能定时重钉。500ms 够快，肉眼看不出"先露出
    //   来一下又被藏起来"的闪烁；hideWidget 内部全是幂等操作，没有额外副作用。
    try {
      /* ★ 面板离开视口 / 标签页切走时不做重钉。
       *   panelLayout 内部要读 root.scrollHeight —— 那是**强制同步布局**
       *   （forced reflow）：浏览器必须立刻把布局算完才能给值。500ms 一次、
       *   每个 H3 节点一次，画布上有五六个 H3 节点就是每半秒十几次强制回流，
       *   全程跟渲染抢主线程，而 ComfyUI 画布本身也在重绘。
       *   这里只在节点真的可见时做：不在视口里就跳过（反正没人看得见），
       *   标签页切到后台也跳过（rAF 本身都停了）。
       *   注意 hideWidget 的重钉**不能省** —— 它防的是 Vue 把隐藏样式覆盖
       *   回去，那个与可见性无关；但它全是幂等的样式/属性写入，不触发布局。 */
      const panelVisible = () => {
        if (!root.isConnected) return false;
        if (typeof document !== "undefined" && document.hidden) return false;
        // 节点被折叠/移出视口时 root 仍 connected，但完全不可见。
        try {
          if (typeof node.visible === "boolean" && !node.visible) return false;
        } catch (e) { /* 老版本没有 visible */ }
        const r = root.getBoundingClientRect ? root.getBoundingClientRect() : null;
        if (r && (r.bottom < 0 || r.top > (window.innerHeight || 0) * 4
                  || r.right < 0 || r.left > (window.innerWidth || 0) * 4)) {
          return false;
        }
        return true;
      };
      const hiddenTimer = setInterval(() => {
        ALL_HIDDEN_WIDGET_NAMES.forEach((nm) => hideWidget(node, nm));
        const _ptIdx = (node.widgets || []).findIndex(
          (w) => w && w.name === "$$node-text-preview");
        if (_ptIdx >= 0) {
          const _ptW = node.widgets[_ptIdx];
          hideWidget(node, "$$node-text-preview");
          try { if (_ptW.onRemove) _ptW.onRemove(); } catch (e) { /* 忽略 */ }
          node.widgets.splice(_ptIdx, 1);
          try { node.setDirtyCanvas(true, true); } catch (e) { /* 忽略 */ }
        }
        /* ★ 容器尺寸也要一起重钉 —— 「显示/隐藏高级输入」两套状态空白不
         *   一样就是漏了这条：
         *   切换 advanced 会改变节点上原生控件的数量 → Vue 重渲染 → 我们在
         *   panelLayout 里打在容器上的 height:auto 被覆盖回 size-full 的
         *   100% → 容器高度不再由内容决定，而是「吃掉 grid 行剩余空间」。
         *   于是隐藏高级输入时原生控件变少、容器分到的空间反而变大 → 底部
         *   凭空多出一截空白；显示时控件多、容器分到的空间刚好≈内容高度，
         *   看起来就正常。两个状态一对比，空白明显不一样。
         *   和 hideWidget 同理：一次性补丁扛不住框架重渲染，必须持续重钉。
         *   __h3dRelayout 就是 panelLayout，内部会重新写 height:auto。 */
        if (!panelVisible()) return;
        try { if (node.__h3dRelayout) node.__h3dRelayout(); } catch (e) { /* 还没挂上 */ }
      }, 500);
      addCleanup(() => { try { clearInterval(hiddenTimer); } catch (e) { /* 忽略 */ } });
    } catch (e) { /* 不支持定时器就算了 */ }

    const dom = node.addDOMWidget("h3_director_panels", "div", root, {
      serialize: false,
      hideOnZoom: false,
      getValue() { return ""; },
      setValue() {},
    });
    // ★ 尺寸必须**跟着节点走**，不能自己定死：
    //   · 宽度用 ComfyUI 传进来的 width（就是节点内容宽），不要再自己减边距 ——
    //     减了面板就比节点窄一圈，看着像"浮在节点上的独立面板"；
    //   · 高度用内容真实高度，节点才会随内容长高/收窄（折叠版块时也会跟着缩）。
    //   root 没有设 height，offsetHeight 就是内容高度，不会和容器互相套娃。
    //   panelLayout 同时喂 legacy(computeSize) 和 Nodes 2.0(computeLayoutSize)
    //   两条路 —— 只喂一条的话，切换 Nodes 2.0 开关时高度就会算错。
    panelLayout(dom, root, node);
    node.__h3dRelayout = () => {
      try { panelLayout(dom, root, node); } catch (e) { /* 还没挂上 */ }
      try { node.setDirtyCanvas(true, true); } catch (e) { /* 老版本没有 */ }
    };
    /* 内容尺寸变了（版块展开/折叠、时间线换行、参考图增删、拖动节点边缘）
     * 都要跟上。★ 这里必须走 refit（重设节点高度），不能只刷 panelLayout ——
     *   只刷布局的话节点高度还停在旧值，面板照样被裁。
     * ★ 原来给 refit 加过"30ms 合流 + 40 次上限 + 3 秒静置重置"的节流，
     *   代价是：连续拖动节点边缘时每次 mousemove 都会触发一次观察，30ms
     *   合流下 40 次上限不到 1.5 秒就打满，之后 refit 被直接吞掉、不再
     *   执行 —— 拖拽期间背景/尺寸卡住不跟，松手后也不会再补一次，正是
     *   「背景不跟随」的另一个源头。改成纯 30ms 尾随合流、不设调用次数
     *   上限；refit() 内部本来就有"高度没变就不 setSize"的早退判断，
     *   去掉次数上限也不会跑出死循环。
     * ★ 同时观察 root（内容自身高度变化）和 wrap/.dom-widget 容器（节点
     *   整体宽度变化会反映到它身上）——legacy 下 node.onResize 会触发，
     *   但 Nodes 2.0/Vue 节点走的是另一套布局路径，不一定会调用底层
     *   LGraphNode.onResize，这层 ResizeObserver 是兜底，两条腿走路。 */
    try {
      if (typeof ResizeObserver !== "undefined") {
        let roTimer = 0;
        const scheduleRefit = () => {
          if (roTimer) return;
          roTimer = setTimeout(() => {
            roTimer = 0;
            try { if (node.__h3dRelayout) node.__h3dRelayout(); } catch (e) { /* 忽略 */ }
            try { refit(node); } catch (e) { /* 忽略 */ }
          }, 30);
        };
        const ro = new ResizeObserver(scheduleRefit);
        ro.observe(root);
        const wrapEl = root.parentElement;
        if (wrapEl && wrapEl !== root) ro.observe(wrapEl);
        addCleanup(() => { try { ro.disconnect(); } catch (e) { /* 忽略 */ } });
      }
    } catch (e) { /* 不支持就算了 */ }

    if (node.size[0] < 420) node.setSize([Math.max(480, node.size[0]), node.size[1]]);
    // 节点宽度刚被调整过，必须让面板布局立即跟上，否则首屏会出现紫底比面板宽。
    try { if (node.__h3dRelayout) node.__h3dRelayout(); } catch (e) { /* 忽略 */ }
    // 用户拖动节点边缘改变大小时，computeSize 不一定实时刷宽度，这里补一个钩子。
    try {
      const origResize = node.onResize;
      node.onResize = function(...args) {
        // 先同步宽度锚点（min-width），再 refit：拖宽/拖窄都可能因为
        // 参考图网格 auto-fill 换行而改变内容高度，只刷宽度不刷高度的话
        // 高度要等 ResizeObserver 30ms 之后才补上，肉眼可见地"背景先宽
        // 后高，跟手感差一拍"。
        try { if (node.__h3dRelayout) node.__h3dRelayout(); } catch (e) { /* 忽略 */ }
        try { refit(node); } catch (e) { /* 忽略 */ }
        if (typeof origResize === "function") return origResize.apply(this, args);
      };
    } catch (e) { /* 忽略 */ }
    // 对"早就创建好"的节点，光加 widget 不会触发重排，得手动要求重画一次，
    // 否则面板挂在节点上了但节点没长高，看起来还是没有。
    try { node.setDirtyCanvas(true, true); } catch (e) { /* 老版本没有这方法 */ }

    // 首屏解析 + 监听上游 PACK 文本框（边改边刷新）
    setTimeout(() => {
      try {
        paramPanels.forEach((p) => p.render && p.render());
      } catch (e) { console.error("[H3 Director] 节点参数首屏失败：", e); }
      try { pack.parse && pack.parse(); } catch (e) { console.error("[H3 Director] PACK 首屏解析失败：", e); }
      try { output && output.render && output.render(); } catch (e) { console.error("[H3 Director] 输出规格首屏失败：", e); }
      try { refs && refs.render && refs.render(); } catch (e) { console.error("[H3 Director] 参考图首屏渲染失败：", e); }
      try { timeline && timeline.refreshRendered && timeline.refreshRendered(); } catch (e) { console.error("[H3 Director] 时间线首屏失败：", e); }
      try { faceQc && faceQc.render && faceQc.render(); } catch (e) { console.error("[H3 Director] 修脸质检首屏失败：", e); }
      try {
        /* 监听上游 PACK 文本框（边改边刷新）—— parser 查找统一走模块级 h3FindParser()。
         *
         * ★ 2026-09-19 修「换了 6 段 PACK，面板还停在 4 段」：
         *   旧代码只在挂载后 400ms 试一次 `querySelector("textarea")`。ComfyUI 的
         *   DOM widget 是按需渲染的，那一刻 textarea 常常还没建出来，监听就永远
         *   绑不上 —— 于是 packData 一直是首屏那次解析的结果，段数纹丝不动，
         *   只有手动点「解析 PACK」才会更新。分镜提示词编辑器与分镜时间线读的是
         *   同一份 packData，于是一起停在旧段数上。
         *
         *   改成**三重触发源**，任一条命中都会刷新，不再依赖单一时机：
         *     ① widget.callback —— ComfyUI 自己的值变更回调（包装原回调，不改行为）
         *     ② textarea input  —— 用户打字（textarea 晚建好也要等到，最多等 5s）
         *     ③ 指纹轮询        —— 前两条都漏时的兜底（外部接口改值 / widget 被
         *                          替换 / 监听挂到旧 DOM）。只比对指纹，不变不发请求。
         */
        const scheduleParse = debounce(
          () => {
            // ★ 真发请求之前先把指纹记下来。lastFp 原来只在轮询里更新，于是
            //   控件回调触发的那一发解析过后，3s 轮询仍会看到"指纹变了"再补
            //   一发 —— 同一次改动解析两遍。后端有内容缓存，第二发是命中，
            //   但白跑一趟往返，日志里也看不出到底是哪条路径触发的。
            try { lastFp = packFingerprint(); } catch (e) { /* ignore */ }
            try { pack.parse && pack.parse(); } catch (e) { /* 解析失败不打断面板 */ }
          },
          1200);
        const packFingerprint = () => {
          const t = String((state.packText && state.packText()) || "");
          // 全长 + 首尾各 64 字符：够区分"换了一份 PACK"，又不必每次算整串哈希
          // ★ 还必须带上 H3PromptPackParser 的解析参数（缺省段长 / 取哪一版 /
          //   自动修正 / 会话名 / pack_override）：它们同样决定解析结果，只盯
          //   文本的话，改控件后面板一动不动，用户只能去点「解析 PACK」。
          //   实测（2026-10-23）：改这三项后 29 秒内 /h3/pack_preview 请求数 = 0。
          return t.length + "|" + t.slice(0, 64) + "|" + t.slice(-64)
               + "|" + h3ParseArgsSig(h3ParseArgs());
        };
        let lastFp = packFingerprint();

        const bindPackSource = (tries) => {
          // ★ 用 h3PackTextSource() 穿透纯计算节点（如剧本英译），
          //   否则监听会挂到中间节点上：改 ①-A 不触发解析、改别的才触发。
          const hit = h3PackTextSource();
          const src = hit ? hit.node : null;
          // 解析器节点自己也要挂：pack_override / default_duration / language /
          // session_name 都在它身上，而这些控件的变动同样必须触发重解析。
          const parser = h3FindParser();
          if (!src && !parser) {
            if (tries > 0) setTimeout(() => bindPackSource(tries - 1), 500);
            return;
          }
          let bound = false;
          const hookWidgets = (node) => {
            (node && node.widgets || []).forEach((w) => {
              if (!w || String(w.name || "").indexOf("h3_director") === 0) return;
              // ① 值变更回调：包装而非覆盖，ComfyUI 自己的行为照旧
              if (!w.__h3dPackHook) {
                w.__h3dPackHook = true;
                const origCb = w.callback;
                w.callback = function (...args) {
                  try { if (typeof origCb === "function") origCb.apply(this, args); } catch (e) { /* ignore */ }
                  scheduleParse();
                };
              }
              // ② DOM textarea：此刻可能还不存在，交给下一次重试
              if (w.element && w.element.querySelector) {
                const ta = w.element.querySelector("textarea");
                if (ta && !ta.__h3dPackHook) {
                  ta.__h3dPackHook = true;
                  ta.addEventListener("input", scheduleParse);
                  bound = true;
                }
              }
            });
          };
          hookWidgets(src);
          hookWidgets(parser);
          if (!bound && tries > 0) setTimeout(() => bindPackSource(tries - 1), 500);
        };
        bindPackSource(10);                    // 最多等 5s，等 textarea 建出来

        // ③ 指纹兜底：前两条监听都没命中时，它也能让面板跟上
        // ★ 2026-09-20 第 42 轮补「自愈重试」：指纹轮询原来只在**指纹变化**
        //   时才解析。于是首屏那一次请求只要失败一次（后端还没就绪 / 网络抖动 /
        //   400），而文本此后一直没变 → 指纹永远相同 → **再也不会重试**，
        //   面板就永久停在「剧本还没解析出分镜」、时间线停在「0 / 0」，
        //   用户看到的就是「pack 没有正确注入」。
        //   现在：文本读得到、结果却还是空 → 主动补解析，最多 5 次
        //   （有上限，坏 PACK 时不会变成每 3 秒刷一次请求）。
        let healTries = 0;
        const packPoll = setInterval(() => {
          try {
            /* ★ 每轮都补挂一次监听（幂等：靠 __h3dPackHook 标记）。
             *   bindPackSource 原来只在挂载后重试 10 次 × 500ms = 5s，之后
             *   **永久放弃**。于是两种常见情况只剩 3s 轮询兜底、拿不到即时触发：
             *     · H3PromptPackParser / PACK 文本框是面板挂载**之后**才接上的
             *       （用户说的"注入"就是这条路径）；
             *     · ComfyUI 把 DOM widget 重建了（折叠展开 / 重载图），
             *       监听随旧 textarea 一起进了垃圾。
             *   补挂的成本是一次 widgets 遍历，3 秒一次可以忽略。 */
            bindPackSource();
            const fp = packFingerprint();
            if (fp !== lastFp) { lastFp = fp; healTries = 0; scheduleParse(); return; }
            const len = parseInt(fp.split("|")[0], 10) || 0;
            if (len > 0 && !state.packKnown() && healTries < 5) {
              healTries += 1;
              console.warn("[H3 Director] PACK 文本在、但还没解析出分镜，第 "
                + healTries + " 次补解析…");
              scheduleParse();
            }
          } catch (e) { /* ignore */ }
        }, 3000);
        cleanups.push(() => clearInterval(packPoll));
      } catch (e) { /* 找不到就只知道手动点解析 */ }
    }, 400);

    // 节点被从画布上删除时，把本节点注册的全局监听器、观察器全部摘掉。
    try {
      const origRemoved = node.onRemoved;
      node.onRemoved = function(...args) {
        cleanups.forEach((fn) => { try { fn(); } catch (e) { /* 清理失败不影响删除 */ } });
        if (typeof origRemoved === "function") return origRemoved.apply(this, args);
      };
    } catch (e) { /* 老版本没有 onRemoved */ }

    node.__h3dMounted = true;
    diag.mounted += 1;
    } catch (err) {
      node.__h3dMounted = true;   // 失败也标记，免得每轮 sweep 重复报错刷屏
      diag.lastErr = (err && err.message) || String(err);
      showPanelError(node, err);
    }
    diagRender();
}

/* 注册是可以重试的：模块求值时 app 可能还没挂上，这时候不能就这么算了，
 * 得让轮询每轮再试一次，直到注册成功。 */
let _registered = false;

/** 支持按 widgets_values_named 自动对齐控件的本包节点（避免位置错位）。 */
const H3_MIGRATE_CLASSES = new Set([
  "H3Director",
  "H3ChainSettings",
  "H3PromptPackParser",
  "H3Refine",
  "H3FaceRefine",
  "H3StoryboardIO",
]);

function _h3WidgetValueEqual(a, b) {
  if (a === b) return true;
  if (typeof a === "number" && typeof b === "number" && Number.isNaN(a) && Number.isNaN(b)) {
    return true;
  }
  return false;
}

/** 在 node.configure(info) 之后优先用 widgets_values_named 按名字回填 widget。
 *  解决工作流里 widgets_values 顺序与当前 schema 不一致时的静默错位问题，
 *  并为后续安全重排控件打基础。只改本包节点，不触碰自家 h3_director* 面板控件。 */
function installWidgetNameMigration(nodeType, nodeData) {
  const cls = (nodeData && nodeData.name) || (nodeType && nodeType.comfyClass) || "";
  if (!H3_MIGRATE_CLASSES.has(cls)) return;
  const proto = nodeType && nodeType.prototype;
  if (!proto || proto.__h3dNamedMigrate) return;
  proto.__h3dNamedMigrate = true;

  const origConfigure = proto.configure;
  proto.configure = function (info) {
    const ret = typeof origConfigure === "function" ? origConfigure.apply(this, arguments) : undefined;
    try {
      const named = info && info.widgets_values_named;
      if (named && typeof named === "object" && !Array.isArray(named) && Array.isArray(this.widgets)) {
        const fixed = [];
        for (const w of this.widgets) {
          if (!w || !w.name) continue;
          if (String(w.name).indexOf("h3_director") === 0) continue;
          if (!Object.prototype.hasOwnProperty.call(named, w.name)) continue;
          const wanted = named[w.name];
          if (wanted === undefined) continue;
          if (wanted === null && typeof w.value === "string") continue;
          if (!_h3WidgetValueEqual(w.value, wanted)) {
            w.value = wanted;
            fixed.push(w.name);
          }
        }
        if (fixed.length) {
          console.info("[H3 Director] 已按 widgets_values_named 自动对齐 %s 控件：%s",
                       cls, fixed.join(", "));
        }
        if (this.properties && typeof this.properties === "object") {
          this.properties.h3_schema_version = 1;
        }
      }
    } catch (e) {
      console.warn("[H3 Director] 控件按名称迁移跳过（%s）：", cls, e);
    }
    return ret;
  };
}

function registerNow() {
  if (_registered) return true;
  if (!app) app = _fromWindow("app");
  if (!app || typeof app.registerExtension !== "function") return false;
  try {
    app.registerExtension({
      name: EXT,

      beforeRegisterNodeDef(nodeType, nodeData) {
        installWidgetNameMigration(nodeType, nodeData);
      },

      // 画布恢复/初始化完成后立刻补扫（这是重启后能看到面板的关键）
      init() { diagInit(); queueSweep(); },
      setup() { diagInit(); queueSweep(); },
      afterConfigureGraph() { setTimeout(sweep, 300); },

      // 这条路只对之后"新建/新拖进来"的节点有效
      nodeCreated(node) {
        if (isDirector(node)) mountPanels(node);
      },
    });
    _registered = true;
    return true;
  } catch (e) {
    diag.lastErr = "registerExtension: " + ((e && e.message) || e);
    return false;
  }
}

/** 注册晚于画布恢复时，靠这几拍把已经存在的节点补上。 */
function queueSweep() {
  setTimeout(sweep, 0);
  setTimeout(sweep, 800);
  setTimeout(sweep, 2500);
}

if (!registerNow()) {
  console.warn("[H3 Director] app 暂不可用，扩展还没注册上；轮询会持续重试。");
}

/* 兜底轮询：注册重试 + 节点补扫。万一上面几个 hook 都没轮到，这里也能扫到。
 * ★ 180 拍后**真正把表停掉**（原来只是 `return`，表还在每 1s 空转一辈子）。
 *   而且提前收工：一旦扩展注册成功、且画布上每个 H3 节点都挂过面板，这条
 *   兜底路已经没有存在意义 —— 每秒遍历一次整张图去发现"没什么要做的"，
 *   在大工作流上是白给的开销。只有真的还有节点没挂上（节点后加载、插件
 *   慢启动）才继续跑。 */
let _ticks = 0;
let _sweepTimer = setInterval(() => {
  _ticks += 1;
  if (_ticks > 180) {                 // 三分钟后停，别一直占着
    clearInterval(_sweepTimer);
    _sweepTimer = null;
    return;
  }
  if (!_registered) { if (registerNow()) queueSweep(); }
  const found = sweep();
  // 注册成功 + 画布上每个 H3 节点都已挂上面板 → 兜底使命完成，停表。
  if (_registered && found > 0 && found === diag.mounted) {
    clearInterval(_sweepTimer);
    _sweepTimer = null;
  }
}, 1000);

if (typeof document !== "undefined") {
  if (document.body) diagInit();
  else document.addEventListener("DOMContentLoaded", diagInit, { once: true });
}

/* ★ 版本水印 —— 在 DevTools Console 第一行就能看到。
 *   看到 "v0.2.0 h3-director" = 新版已生效。
 *   看不到 = 浏览器用了缓存，Ctrl+Shift+R 强刷一下。
 *   ★ 字符串必须与 marquee_director/version.py 的 FRONTEND_WATERMARK 逐字相同
 *     （tests/test_version_contract.py 会校验，改一处必须改另一处）。
 *   （这行加在 IIFE 外，模块顶层，重复 import 也只会跑一次。） */
if (typeof console !== "undefined") {
  console.log("%c[h3-director] v0.2.0 h3-director",
    "color:#30d158;font-weight:bold;");
}

/* ------------------------------------------------------------------ */
/* 导演包导入 / 导出（借鉴 ComfyUI_MiniMaxH3_Director/director/pack.py） */
/* ------------------------------------------------------------------ */
/* 为什么由面板发起（而不是后端一把梭）：本包的参考图是工作流里的 LoadImage
 * 节点，后端（路由）只认 tensor，拿不到文件名；LoadImage 的 widgets_values[0]
 * 就是 input 相对路径，只有前端读得到。所以导出由面板收集文本与文件名、
 * POST 给 /h3/pack_export 由服务端打包（storyboard 也用服务端
 * pp.to_shots_json 生成，与存档节点同规格）；导入后由面板把
 * input/h3_director_packs/ 下的图写回对应槽位的 LoadImage 节点。        */

/** 轻提示：优先 ComfyUI 官方 toast，退化 console。 */
function h3PackToast(severity, summary, detail) {
  try {
    if (app && app.extensionManager && app.extensionManager.toast
        && typeof app.extensionManager.toast.add === "function") {
      app.extensionManager.toast.add({
        severity: severity, summary: summary, detail: detail || "",
        life: severity === "error" ? 9000 : 4500,
      });
      return;
    }
  } catch (e) { /* 落到 console */ }
  console.log("[H3 Director][pack] " + summary + (detail ? " — " + detail : ""));
}

/** 画布上的 H3Director 节点（面板挂在 Director / Parser 上都可能）。 */
function h3DirectorNode() {
  return findNodeByClass("H3Director");
}

/** LoadImage 类节点上「装图片文件名」的那个 widget —— 只认 H3_FILE_WIDGET_NAMES。
 *
 *  ★ 为什么不再 `|| ws[0]`（2026-12-04）：这条路径是**写**，不是读。老写法在标准
 *    LoadImage 上碰巧对（它的第一个 widget 就是 image），但只要上游换成别的类，
 *    `ws[0]` 可能是 frame_rate、seed、甚至一段 prompt —— 导入参考图于是把一个
 *    文件名**写进完全不相干的控件**。这不在界面上显现，只体现在存档里，等发现时
 *    工作流已经存盘了。
 *  ★ 认不出来返回 null：调用方本来就跳过无 widget 的节点。少写一张参考图 =
 *    面板报"这一槽没填"，可恢复；写坏一个控件 = 工作流坏档，不可恢复。
 */
function h3LoadImageWidget(node) {
  const ws = (node && node.widgets) || [];
  for (const name of H3_FILE_WIDGET_NAMES) {
    const w = ws.find((x) => x && x.name === name);
    if (w) return w;
  }
  return null;
}

/** Director 的 ``ref_image_N`` 口 → 上游 LoadImage 的文件名。
 *  返回 ``{槽位号(1 起): input 相对路径}``；没有接线 / 找不到图返回 {}。 */
function h3PackRefSlots(director) {
  const out = {};
  if (!director || !director.inputs || !app || !app.graph) return out;
  for (const inp of director.inputs) {
    const m = /^ref_images\.ref_image_(\d+)$/.exec(inp.name || "");
    if (!m) continue;
    const src = upstream(director, inp.name);
    if (!src) continue;
    const w = h3LoadImageWidget(src);
    const fn = w && w.value != null ? String(w.value) : "";
    if (fn) out[parseInt(m[1], 10) + 1] = fn;
  }
  return out;
}

/** 把导入包里的图写回 Director 各 ref_image 槽位的 LoadImage 节点。
 *  返回 ``{written, total}``——total 是包里的槽位数，written 是真正写进去的。 */
function h3WritePackRefs(slots) {
  const director = h3DirectorNode();
  if (!director || !app || !app.graph) return { written: 0, total: (slots || []).length };
  const bySlot = {};
  for (const s of slots || []) bySlot[Number(s && s.slot)] = String((s && s.path) || "");
  let written = 0;
  for (const inp of director.inputs || []) {
    const m = /^ref_images\.ref_image_(\d+)$/.exec(inp.name || "");
    if (!m) continue;
    const path = bySlot[parseInt(m[1], 10) + 1];
    if (!path) continue;
    const src = upstream(director, inp.name);
    if (!src) continue;
    const w = h3LoadImageWidget(src);
    if (!w) {
      // 宁可不写也不瞎写（见 h3LoadImageWidget）。这条必须说出来，否则用户只
      // 看到"导入完成"，实际那一槽还是旧图 —— 静默失败正是这套面板的老毛病。
      console.warn("[H3 Director] 槽 %s 的上游节点 %s 上没有 %s 控件（现有：%s），"
        + "这一张没写入", m[1], (src && src.type) || "?",
        H3_FILE_WIDGET_NAMES.join("/"),
        (src.widgets || []).map((x) => x && x.name).join(","));
      continue;
    }
    if (String(w.value) !== path) {
      w.value = path;
      if (typeof w.callback === "function") {
        try { w.callback(path, app.canvas, src, [0, 0], null); } catch (e) { /* 忽略 */ }
      }
    }
    written++;
    try { src.setDirtyCanvas(true, true); } catch (e) { /* 忽略 */ }
  }
  return { written: written, total: Object.keys(bySlot).length };
}

/** 导出：PACK 原文 + LoadImage 文件 → /h3/pack_export → 浏览器下载 zip。 */
async function h3ExportPack(node) {
  const script = h3PackText();
  if (!script || !script.trim()) {
    h3PackToast("warn", "导出失败：读不到 PACK 原文",
      "上游 H3PromptPackParser 的 pack_text 口没接文本框，或文本框为空。");
    return;
  }
  const parser = h3FindParser();
  const session = parser ? readStr(parser, "session_name", "") : "";
  const refs = h3PackRefSlots(h3DirectorNode());
  const nRef = Object.keys(refs).length;
  try {
    const res = await api.fetchApi("/h3/pack_export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ script: script, session_name: session, refs: refs }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "导出失败");
    const a = document.createElement("a");
    // ★ 必须过 api.apiURL：本文件其余请求都走 api.fetchApi（它自己会补
    //   apiBase），只有这种"给 <a> 当 href"的写法绕过去了。ComfyUI 挂在子路径
    //   （反代 /comfyui/）下时，根绝对路径会打到站点根，导出按钮点了没反应。
    const dlRoute = "/h3/pack_download?name=" + encodeURIComponent(data.name);
    a.href = api.apiURL ? api.apiURL(dlRoute) : ("/api" + dlRoute);
    a.download = data.name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    h3PackToast("success", "导演包已导出（" + (data.bytes / 1e6).toFixed(1) + " MB）",
      "含 PACK 原文、分镜 JSON 与 " + nRef + " 张参考图。");
  } catch (err) {
    h3PackToast("error", "导出导演包失败", (err && err.message) || String(err));
  }
}

/** 导入：选 .zip → /h3/pack_import → 参考图回填 LoadImage + toast 报路径。 */
function h3ImportPack(node) {
  const inp = document.createElement("input");
  inp.type = "file";
  inp.accept = ".zip,.hpack.zip,application/zip";
  inp.style.display = "none";
  document.body.appendChild(inp);
  inp.onchange = async () => {
    const file = inp.files && inp.files[0];
    inp.remove();
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file, file.name);
    try {
      const res = await api.fetchApi("/h3/pack_import", { method: "POST", body: fd });
      const data = await res.json();
      if (!data.ok) throw new Error(data.error || "导入失败");
      const r = h3WritePackRefs(data.slots);
      const tail = data.script
        ? ("PACK 原文 " + data.script.length + " 字符已随包导入"
           + "（需要时从分镜提示词编辑器粘回文本框）。")
        : "（这个包里没有 PACK 原文。）";
      h3PackToast("success", "导演包已导入",
        "分镜 JSON 已写入 " + (data.storyboard_path || "会话目录")
        + "，用「H3 剧本读档」选它即可复跑；参考图回填 " + r.written
        + "/" + r.total + " 个 LoadImage 槽位。" + tail);
    } catch (err) {
      h3PackToast("error", "导入导演包失败", (err && err.message) || String(err));
    }
  };
  inp.click();
}
