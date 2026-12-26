/* Zero-side-effect shared constants for ComfyUI_Marquee_Director. */

export const H3_FILE_WIDGET_NAMES = ["image"];

/** /h3/session 在"会话目录不存在"时带的 error_code（routes.SESSION_NOT_FOUND）。
 *  ★ 以前这里写的是 /会话目录不存在/ 去匹配后端的中文提示：后端改一个字，
 *    「断点渲染」就会把"没有历史"误判成"读状态失败"，然后拒绝清空进度、
 *    弹一个 error toast —— 用户看到的是"我无法确认断点"，而真相是"这会话本来就还没渲过"。
 *    字符串两边都由 tests/test_frontend_contract.py 钉住。 */
export const SESSION_NOT_FOUND = "session_not_found";


export const PARAM_SECTIONS = [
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
export const SILENT_WIDGETS = [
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
export const ALL_HIDDEN_WIDGET_NAMES = PARAM_SECTIONS
  .flatMap((spec) => spec.fields.map((f) => f.name))
  .concat(SILENT_WIDGETS);


export const H3D_VIEWS = [
  { id: "all", label: "总览" },
  { id: "script", label: "剧本" },
  { id: "setup", label: "准备" },
  { id: "render", label: "渲染" },
  { id: "health", label: "诊断" },
];


export const H3D_PF_LABEL = { ok: "正常", warn: "注意", error: "错误", unknown: "未知" };
