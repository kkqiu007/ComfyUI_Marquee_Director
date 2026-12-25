# -*- coding: utf-8 -*-
"""2026-12-05 全面排查（第 3–7 轮）修复的回归。

修的都是**当时日志说得过去、实际没发生**的那一类：

  ① ``release_staged_ram`` 真的会调 ``partially_unload_ram``，并对同一份权重去重；
  ② ``reclaim_ram`` 的承重顺序：销毁 pins **必须**在 ``unload_all_models`` 之前
     —— 一旦被 pop 出记账，``free_pins`` 就再也够不着那些模型了；
  ③ ``free_between_segments(True)`` 现在真碰得到 RAM（以前只 unload + cleanup_models，
     两步都不动主机内存，却照样打「内存均已释放（约 X GB 权重）」）；
  ④ ``_is_oom`` 认 Windows 的**提交额度**耗尽（os error 1455 / 页面文件太小）——
     那是 ``OSError``，``except RuntimeError`` 接不住，进程就是这么没的；
  ⑤ ``Session.cached`` 对磁盘补齐（``recovered``）的记录不再无条件放行：段长漂移、
     渲染身份不符都要拦住；
  ⑥ ``Session.reconcile`` 把同一份 manifest 里推断出的渲染身份盖到补齐记录上，
     推断不出来就是 None → 按「旧记录无此字段 = 不算命中」处理；
  ⑦ ``H3ChainSettings.validate_inputs``：只接一条画布线不再误拦（接线的输入在校验
     阶段是 ``None``）；
  ⑧ ``H3StoryboardSave``：shots_json 不是合法 JSON 时**不落盘**、直接报错；
  ⑨ ``_plan_warnings``：首段不再报「使用自己的回放 0.000s，未跟随全局 1.625s」。
  ⑩ ``header_declared_drift``：PACK 头部声明的总时长/段数与**段标题写的时长**对不上
     时才报（F7）。第 5 轮先把它写成了比"吸附后的合计"，于是真链那份头部 00:45、
     合计 52.625s 的正确剧本也挨一条假警 —— 名义值与网格值必须分清。
  ⑪ ``_auto_fix`` 的尾窗兜底走网格值 1.625s（F8）：缺 ``handoff_seconds`` 时原先退
     回名义 1.6s，落在尾窗第一帧里的台词于是**不动**，判据说干净、成片仍重复一句。
  ⑫ ``_repair_latent_spikes`` 修完后按**同一个 limit** 复核（F14）：原先放宽到
     4×limit=240，于是"邻域也被污染、一个都没修掉"的 60–240 尖峰照样返回 OK ——
     报告说修了，片子里那簇 16×16 色块还在。
  ⑬ ``_shot_range_note``（F9）：「最短/最长镜头」在分镜JSON 模式下不生效，改了旋钮
     或有段越界时必须报一条，其余情况保持安静（不刷屏、也不静默失效）。
  ⑭ ``shot_plan`` / ``_plan_warnings``（F15）：段长 + 段首回放超过单次生成上限
     15.0s 时，``storyboard`` 里那刀一直存在但从不出声 —— 15.0s 的段实际只给
     14.875s 新增（少 3 帧）、20.0s 的段少 5.125s，而帧数两种情况都停在 396，
     报告读起来像"全渲了"。现在 ``content_short_seconds`` 把缺口算出来并点名。
  ⑮ ``_drift_arrest_note``（第 6 轮 N1）：「防漂移」修的是交给下一段的 latent，
     交接模式选 pixel 时压根没有 latent 可修 —— 以前只有 ``nodes.py`` 每段一行的
     服务器日志，报告与面板全程安静。
  ⑯ 0 字节的 ``seg_NN.mp4``（第 6 轮 N3，断言在 ``tests/test_api_contract.py``）：
     崩在编码中途留下的壳子以前照被算成"已渲"（面板 doneSet 只认 url），断点续渲
     因此跳过它、坏片永远留在链子里。现在后端的 ``done`` 与面板都按 ``size`` 判。
  ⑰ ``extra_rules``（第 6 轮 T5，断言在 ``tests/test_translate_pipeline.py``）：
     「追加规则」只拼进首翻与批量两条提示词，二翻 ``RETRY_PROMPT`` 和逐行救捞
     ``LINE_SALVAGE_PROMPT`` 走的是裸模板 —— 用户写的规则在最容易出错的兜底轮里
     消失，而机械自查（占位符/事实项/残留中文）根本不知道有这条规则，于是全程安静。

第 7 轮（2026-12-05 全包自查 + 现场渲染监控）修的都集中在同一句话上：**"没测"不是
"通过"**，以及**报告念的数必须是量出来的**。各自的回归钉在括号里：

  ⑱ 质检判决只进控制台（F-A，``tests/test_session_drift.py`` +
     ``tests/test_api_contract.py``）：字幕/语音/种子三条 QC 的结论以前只打在日志里，
     manifest 与 ``/h3_status`` 都不知道，面板上"这轮干净"是默认印象。现在每条判决
     进 manifest（clean/skipped/exhausted），状态路由带出来，日志轮转也追得回。
  ⑲ ``subtitle_qc.scan`` 的三态（``tests/test_v28_subtitle_skip.py``）：文件不存在 /
     OCR 不可用返回 ``None`` 而不是"没发现违禁字幕"；``clean`` 只在真扫过时盖章。
  ⑳ 噪声爆"没测成"（``tests/test_v33_noise_bursts.py``）：``noise_bursts`` 空命中
     既可能是真干净，也可能是形状/采样率/长度不满足判据直接返回空表。新增
     ``noise_bursts_can_measure`` 把两者分开，判据没跑时日志明说"没有告警行 ≠ 没有爆音"。
     同一函数也负责 LUFS 量不出来（非有限值）时不做母带、原样交付并报告。
  ㉑ ``continuity`` 两件事（``tests/test_v03_continuity.py``）：两侧画面取不出来时
     verdict 是 ``unknown``（旧写法 ``"pass"``）；卡顿基准要**扣掉复现窗口本身**，
     否则复现窗占满探针窗时，段身的运动统计被 39 帧回放稀释，真卡顿判不出来。
  ㉒ 填 0 的旋钮（``tests/test_zero_valued_knobs.py``）：``pack.get("k") or default``
     在 ``k=0`` 时短路回默认值，而这些滑块 ``min=0.0`` —— 面板显示 0、行为是默认。
     除逐个实例，还有一条**类**检查：全包声明了 ``min=0.0`` 的旋钮不许再出现在
     ``get("k") or X`` 里，新增旋钮忘了走 ``_knob`` 会在这里红。
  ㉓ 彩块留证目录只增不减（``tests/test_color_noise_gate_tiers.py::test_08``）：
     ``output/marquee_qc/`` 每次灰区留证写 3 张、每张约 1MB，长期会话能吃掉几个 G。
     现在按 ``MARQUEE_QC_EVIDENCE_KEEP``（默认 120）钳上限，且**只删自己写的**
     ``colornoise_*.png``，0 = 不清理。
  ㉔ 修脸质检三条"报告说谎"（``tests/test_face_qc_verdicts.py``）：稳定性曾拿过滤后
     列表的 ``i``/``i+1`` 当"相邻帧"（识别失败的帧被跳过后，跨镜头的两帧也算相邻，
     量的其实不是沸腾）；``format_report`` 用 ``get("detail_ratio", 1.0)`` 把"判据
     没跑"印成"细节 100%"；``IDENTITY_FLOOR`` 旁边的注释引用了一条不可比的业界线。
  ㉕ 成片帧数与语音段尾窗（``tests/test_measured_vs_planned.py``）：报告的「成片
     %.2fs」是规划值的回声（``video_io.join`` 的实测 ``report["frames"]`` 被
     ``joined_path, _frames`` 丢掉）；``dialogue_qc.scan`` 的 ``seconds`` 声明了却
     从没传过，段尾窗落在 AAC 样本数上，比画面晚 38ms —— 两处现在都以画面为准
     （渲染后那处用**实测**帧数，缓存命中那处只有规划值可用），量不到就不出这一行。
  ㉖ 解码彩噪只有"最差一帧"（``tests/test_color_noise_gate_tiers.py::test_09``）：
     灰区文案报 294/294 帧超线、最差 33.9%，读者无从判断这是"某几帧崩了"（值得换
     种子）还是"整段都在这水平"（换种子改不动，源头是 VAE 解码的 16px 周期）。现在
     多报一个全段中位数，并按 ``median > 0.6 * max`` 直接给出是哪一种。
  ㉗ 抽取式测试的静默 NameError（``tests/test_director_flow_v21.py`` 的
     ``_load_defs`` / ``_check_free_names``）：线上真出过一次 —— ``nodes.py`` 加了
     ``_qc_picture_seconds``，harness 的桩名单里没有，语音质检每次都"异常 → skipped"，
     而测试只看见"扫了 0 次"。现在被抽函数引用的模块级名字会顺着闭包一起带进来，
     带不进来的（模块常量）在**装载时**就报"请补桩"，不等测试静默空跑。
  ㉘ 分镜资产 JSON 的形状不在入口判（``tests/test_asset_json_shape.py``）：
     ``parse_asset`` 以前只问"shots_info 是不是非空列表"，于是 ``["S01","S02"]``
     一路跑到 ``segment_text`` 的 ``shot.get(...)`` 才 ``AttributeError`` —— 几分钟
     准备之后的崩溃，报文里没有段号也没有字段名；字符串还会被逐字符迭代，"3 个镜头"
     变成"3 个字符的镜头"。现在坏形状进门就 ValueError 并点名第几项、什么类型。
  ㉙ 续渲里"读不出来"被当成"读出来是 0"（``tests/test_resume_silent_zero.py``）：
     manifest 截断/被占用/版本不认静默等于"没渲过"（整条链重烧且零输出）；段长与交接
     窗探测失败记 0（成片少一段 / 每个接缝重播 39 帧）；补齐记录没有 fps（同一行报告
     两个时钟）；``segments[index]`` 按位置取一条自带段号的列表（隔壁段顶命中）。
     现在 unknown 与 0 分开，unknown 一律不命中。
  ㉚ h3 层同形状的三条（同一个回归文件）：``slice_audio`` 补零的 ``torch.zeros`` 漏
     ``device``（CUDA 音频在 ``cat`` 处崩）、``sample_rate`` 为 0 时算出"一个样本的
     音频"（该段几乎静音且不报错）；``evict_dead_loaded_models`` /
     ``clear_prefetch_queues`` 把"探测抛异常"和"这个核心没这个入口"报成同一个读数。
     另：``reclaim_ram(target_bytes=0)`` 以前会倒空整块输出缓存（0 是 falsy）。
  ㉛ 无损边车读回把整段像素存两份（``tests/test_frames_cache.py``）：每帧转 float32
     攒进列表再 ``torch.stack``，277×480×864 一段峰值近翻倍 —— 写侧按帧分块省下的
     内存全还在读侧。现在按 ``stream.frames`` 预分配逐帧写入，往返数值一字节不变。
  ㉜ 显存那一轴在**开渲前**没人读过（``tests/test_vram_cleanup.py`` ⑧⑨ +
     ``tests/test_director_flow_v21.py`` 的调用点断言）：现场那条链第 3 段
     ``Model MiniMaxH3 prepared … 19995MB Staged`` 之后 60 分钟零日志、零字节（结论见
     ㉝ 的更正：那 60 分钟它**在推进**，只是每步 516 秒），
     服务端自己的 ``vram_free`` 一直是 303 MB / 8188 MB —— 这个数从 API 就能读到，
     节点却一个字不说，于是"显存被别的程序占满"在用户端只表现为"这一轮特别慢"。
     现在真渲染分支每段开跑前打一行点名 MB 数（``MARQUEE_VRAM_PRESSURE_GB``，默认
     1.5，只提醒不拦）；读不到 → 静默，绝不按 0 报假警报；缓存命中分支不打（复用不占显存）。
  ㉝ 慢相位在**文本日志**里是哑的（``tests/test_status_recovery_v21.py``
     ``test_slow_phase_note``）：第 3 段 19:50:33 开采，21:12:43 的进度条才给出真相
     ``10/10 [1:26:04<00:00, 516.48s/it]`` —— 每步 516 秒（正常约 40 秒），**一直在推进**，
     只是被显存挤到慢 11 倍。上一轮我据此把它读成"卡死"，方向对了、结论重了。
     面板那边 elapsed 每 4s 在长，看日志的人什么都没有，于是只能靠 nvidia-smi 猜；
     现在心跳每 ``MARQUEE_SLOW_PHASE_REPEAT_S`` 把核心的 ``step i/N``（来自
     ``comfy_execution.progress.get_progress_state``）连同墙钟与可用显存写一行，并明确
     说这一回之间 step **变没变** —— 那才是"在动"与"没动"的硬证据。读数拿不到照旧
     写"没测到"，不许报成停在第 0 步。
  ㉞ 每段的**真实耗时从来没有被量过**（``tests/test_director_flow_v21.py``
     ``test_render_records_measured_wall_clock`` 等三条）：manifest 的 ``render`` 字段
     是配置指纹（``pipe:v2|decode:3|tiles:…``），一条链跑了 2:39:30，盘上**一个数字**
     都没记下"这段花了多久"。本轮 82 分钟那一段的预算，全部是事后拿日志时间戳一格
     一格反推出来的 —— 也就是说，慢成那样的段连自己慢的证据都不会留下。现在真渲的段
     走表并把秒数写进记录的 ``wall``，日志同时印「本段实测 X 分钟（N 帧，Y 秒/帧）」；
     复用段没烧显卡，沿用**上一次**的实测值而不是现编；从没测过的段就是**没有这个字段**，
     不是 0。每帧成本超过本会话最快一段 2.5 倍时点名机制：现场 192 帧 2.26 秒/帧、
     294 帧 1.74 秒/帧、345 帧 14.29 秒/帧 —— 帧数只多 1.2 倍而每帧贵 8 倍，那就不是
     算力，是 38.2 GB 权重装在 31.7 GB 内存里（空载可用只有 7.7 GB）必然发生的换页。
  ㉟ 本包自带的 TeaCache 在这条链上**一直是关的**：``H3 链路设置`` 的
     ``teacache_thresh`` 工作流里是 0.0，而 ``engine._sampler_label`` 以前只报
     「采样器 + 步数」，日志里看不出这刀没开（``tests/test_v03_teacache_steps.py``
     ``test_sampler_label_names_the_teacache_state`` 钉住三种样子：关 / 开 / 写坏都
     不许当成开）。采样占这条链 67 %，这是零安装能拿到的最大一项。

跑法（需要 ComfyUI 的 venv，engine / nodes 依赖 comfy）：
    <ComfyUI>/python_embeded/python.exe tests/test_v40_ram_release.py
"""
import json
import os
import sys
import tempfile
from unittest import mock

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_ROOT = os.path.dirname(os.path.dirname(PKG))
sys.path.insert(0, COMFY_ROOT)
sys.path.insert(0, os.path.dirname(PKG))
sys.path.insert(0, PKG)

import comfy.model_management as mm                                   # noqa: E402
from marquee_director import engine, session as S                     # noqa: E402
from marquee_director.h3 import vram                                  # noqa: E402


class _Patcher(object):
    """假 ModelPatcher：只记录 partially_unload_ram 被调了几次、传了多大。

    刻意用**普通方法**而不是 ``MagicMock``：mock 的默认返回值会被 ``int()`` 接受，
    那样 ① 就没在测"真的把字节数加起来了"。
    """

    def __init__(self, freed):
        self.freed = freed
        self.calls = []

    def partially_unload_ram(self, ram_to_unload, subsets=None):
        self.calls.append(ram_to_unload)
        return self.freed


class _Slot(object):
    def __init__(self, patcher, memory=0):
        self.model = patcher
        self.model_memory = memory

    def is_dead(self):
        return False


def test_release_staged_ram_sums_and_dedupes():
    a = _Patcher(10 << 30)
    b = _Patcher(4 << 30)
    slot = _Slot(a)
    with mock.patch.object(mm, "current_loaded_models", [slot]):
        # a 同时从记账与显式 targets 进来 —— 只能算一次，否则同一份权重报两遍。
        got = vram.release_staged_ram(targets=[a, b])
    assert got == 14 << 30, got
    assert len(a.calls) == 1, a.calls
    assert len(b.calls) == 1, b.calls
    # 没有 partially_unload_ram 的老 patcher：静默跳过，不炸。
    class _Old(object):
        pass
    with mock.patch.object(mm, "current_loaded_models", [_Slot(_Old())]):
        assert vram.release_staged_ram() == 0
    print("PASS ① release_staged_ram 累加、去重、缺方法时降级")


def test_reclaim_ram_destroys_pins_before_unload():
    order = []
    p = _Patcher(7 << 30)
    p.partially_unload_ram = lambda n, subsets=None: (order.append("pins"), 7 << 30)[1]
    slot = _Slot(p)

    def _unload():
        order.append("unload")

    with mock.patch.object(mm, "current_loaded_models", [slot]):
        with mock.patch.object(mm, "unload_all_models", _unload):
            with mock.patch.object(mm, "soft_empty_cache", lambda: None):
                with mock.patch.object(mm, "cleanup_models_gc", lambda: None):
                    report = vram.reclaim_ram()
    assert order == ["pins", "unload"], order
    assert report["pins"] == 7 << 30, report
    # ★ 语义锁"报告里必须带哪几个量"，不是锁键集逐字相等（2026-12-21）：
    #   v70 给 reclaim_ram 的报告加了 casts_reset（上游到底有没有 reset_cast_buffers），
    #   精确键集断言会把这个新增量当成"多余的键"而误报 —— 那是测法在锁拼写，
    #   不是被测行为变了。
    for key in ("before", "after", "pins", "cached", "evicted", "casts_reset"):
        assert key in report, (key, report)
    assert isinstance(report["casts_reset"], bool), report
    print("PASS ② reclaim_ram 先销毁 pins 再退显存（顺序是承重的）")


def test_free_between_segments_actually_touches_ram():
    """真卸载路径必须调 partially_unload_ram。

    以前这条路径是 unload_all_models + cleanup_models —— 核过核心源码：前者只挪
    显存，后者只 pop 已经死了的记账项，**都不动主机内存**，而日志照打
    "显存 + 内存均已释放（约 %.1f GB 权重）"。这条测试钉住"别再退回那句谎话"。
    """
    hit = []

    class _P(_Patcher):
        def partially_unload_ram(self, ram_to_unload, subsets=None):
            hit.append(ram_to_unload)
            return 3 << 30

    slot = _Slot(_P(0), memory=1 << 30)
    with mock.patch.object(mm, "current_loaded_models", [slot]):
        with mock.patch.object(mm, "unload_all_models", lambda: None):
            with mock.patch.object(mm, "cleanup_models", lambda: None):
                with mock.patch.object(mm, "cleanup_models_gc", lambda: None):
                    with mock.patch.object(mm, "soft_empty_cache", lambda: None):
                        with mock.patch.object(engine, "headroom_bytes",
                                               return_value=64 << 30):
                            engine.free_between_segments(True)
    assert hit, "真卸载路径必须销毁 pinned host buffer"
    print("PASS ③ free_between_segments(True) 真的释放了主机内存里的权重")


def test_is_oom_recognizes_commit_exhaustion():
    assert engine._is_oom(MemoryError()) is True

    class _OSError1455(OSError):
        def __init__(self):
            super().__init__("页面文件太小，无法完成操作。 (os error 1455)")
            self.winerror = 1455

    assert engine._is_oom(_OSError1455()) is True
    assert engine._is_oom(OSError("页面文件太小")) is True
    assert engine._is_oom(RuntimeError("CUDA out of memory")) is True
    # 不是内存问题的 OSError 绝不能被当成 OOM —— 否则读不到文件也会触发一次
    # 昂贵的"释放 + 重试"，把真正的故障藏起来。
    assert engine._is_oom(FileNotFoundError("seg_01.mp4")) is False
    assert engine._is_oom(ValueError("bad sigma")) is False
    print("PASS ④ _is_oom 认提交额度耗尽，不认无关的 OSError")


def _session(tmp):
    return S.Session.from_dir(tmp)


def test_recovered_records_are_checked_now():
    with tempfile.TemporaryDirectory() as tmp:
        sess = _session(tmp)
        open(sess.segment_path(0), "wb").close()
        ident = "pipe:v2|decode:3|tiles:256/384/192|gate:2048|crf:19|gop:24/bf:0"

        def rec(**over):
            record = {"index": 0, "key": None, "recovered": True,
                      "file": "seg_01.mp4", "length": 240, "handoff": 39,
                      "render": ident}
            record.update(over)
            return {"segments": [record]}

        base = dict(needs_tail=False, render_id=ident, expected_length=240)
        assert sess.cached(rec(), 0, "whatever", **base) is True

        drift = dict(base, expected_length=300)
        assert sess.cached(rec(), 0, "whatever", **drift) is False, \
            "补齐记录的段长与本次规划对不上 = 分镜改过，绝不能拼进这一版成片"

        stale = rec(render=None)
        assert sess.cached(stale, 0, "whatever", **base) is False, \
            "补齐记录推不出渲染身份时按「旧记录无此字段」处理：一次都不算命中"

        sess.note_render()
        assert sess.resume_intact is False
        assert sess.cached(rec(), 0, "whatever", **base) is False
        print("PASS ⑤ Session.cached 对 recovered 记录做段长/身份/链完整性三重对账")


def test_reconcile_infers_render_identity():
    with tempfile.TemporaryDirectory() as tmp:
        sess = _session(tmp)
        ident = "pipe:v2|decode:3|tiles:256|gate:2048|crf:19|gop:24/bf:0"
        open(sess.segment_path(1), "wb").close()
        manifest = {"version": S.MANIFEST_VERSION, "fps": 24.0, "segments": [
            {"index": 0, "key": "k0", "file": "seg_01.mp4", "length": 192,
             "handoff": 39, "render": ident},
        ]}
        with mock.patch.object(sess, "disk_segments", return_value=2):
            with mock.patch.object(sess, "probe_segment_frames", return_value=240):
                with mock.patch.object(sess, "probe_tail_frames", return_value=39):
                    out = sess.reconcile(manifest)
        rec = out["segments"][1]
        assert rec.get("recovered") is True
        assert rec.get("render") == ident, rec
        # 一份身份都推不出来（全是补齐记录）时必须留 None，不能凭空造一个。
        with mock.patch.object(sess, "disk_segments", return_value=2):
            with mock.patch.object(sess, "probe_segment_frames", return_value=240):
                blank = sess.reconcile({"version": S.MANIFEST_VERSION, "fps": 24.0,
                                        "segments": []})
        assert blank["segments"][0].get("render") is None, blank["segments"][0]
        print("PASS ⑥ reconcile 把同会话推断的渲染身份盖到补齐记录，推不出则留 None")


def test_canvas_validation_survives_a_wired_axis():
    from marquee_director.nodes import H3ChainSettingsNode as N

    # 两条都接线：校验期两个都是 None，什么都验不了 → 放行（排队时上游先跑完）。
    assert N.validate_inputs(width=None, height=None) is True
    # 只接一条：旧写法 int(None) 抛 TypeError → 「输出宽高必须是数字。」把合法
    # 画布拦在排队之前。现在验接进来的那一轴。
    assert N.validate_inputs(width=None, height=544) is True
    assert N.validate_inputs(width=960, height=None) is True
    assert N.validate_inputs(width=None, height=545) is not True
    # 两条都是实值时，原来的三项硬约束一条都不能松。
    assert N.validate_inputs(width=960, height=544) is True
    assert "32 的倍数" in N.validate_inputs(width=960, height=496)
    assert "正数" in N.validate_inputs(width=0, height=544)
    assert "训练范围" in N.validate_inputs(width=4096, height=32)
    assert "数字" in N.validate_inputs(width="abc", height=544)
    print("PASS ⑦ 画布校验：接线的那一轴不再被当成类型错误")


def test_storyboard_save_refuses_non_json():
    from marquee_director import json_io_nodes as J

    with mock.patch.object(J, "write_storyboard") as w:
        try:
            J.save_storyboard_json(json.dumps({"shots": []}) + " <<<截断")
        except ValueError as exc:
            assert "不是合法的 JSON" in str(exc), exc
        else:
            raise AssertionError("非法 JSON 必须报错，不能悄悄落盘")
        assert w.call_count == 0, "报错路径绝不能写盘"
        # 顶层不是对象（数组/字符串）也不行：读档那侧只认对象。
        try:
            J.save_storyboard_json("[1, 2, 3]")
        except ValueError as exc:
            assert "不是 JSON 对象" in str(exc), exc
        else:
            raise AssertionError("顶层不是对象也必须报错")
        assert w.call_count == 0
        # 合法对象照旧落盘，且原文/文件名/路径三个输出都在。
        text = json.dumps({"script_name": "S", "session_name": "r1", "shots": []})
        with mock.patch.object(J, "resolve_session_dir",
                               return_value=("dir", "S", "r1")):
            with mock.patch.object(J, "write_storyboard",
                                   return_value=os.path.join("dir", "storyboard.json")):
                out = J.H3StoryboardIO.execute(mode="save", shots_json=text)
        assert tuple(getattr(out, "args", out))[0] == text
    print("PASS ⑧ 剧本存档：解析失败不落盘、不报成功")


def test_first_shot_no_longer_warns_about_replay():
    from marquee_director import director as D

    def item(replay_in):
        plan = {"frames": 240, "requested_frames": 240, "handoff": 39,
                "handoff_frames": 39, "tail_frames": 39, "replay_frames": 39,
                "gen_seconds": 10.0, "new_seconds": 8.35}
        return {"shot": {}, "plan": plan, "replay_in": replay_in,
                "tail_out": 1.625, "seconds": 8.0}

    first = []
    D._plan_warnings(item(0.0), 0, 5, 1.625, first)
    assert not [w for w in first if "回放" in w], first
    later = []
    D._plan_warnings(item(0.0), 1, 5, 1.625, later)
    assert [w for w in later if "未跟随全局" in w], later
    cut = []
    D._plan_warnings({"shot": {"hard_cut": True}, "plan": item(0.0)["plan"],
                      "replay_in": 0.0, "tail_out": 0.0, "seconds": 8.0},
                     2, 5, 1.625, cut)
    assert [w for w in cut if "HARD CUT" in w], cut
    assert not [w for w in cut if "未跟随全局" in w], cut
    print("PASS ⑨ 首段/硬切段不再为「按定义没有回放」报一条假警")


def test_pack_header_declared_total_is_checked():
    """⑩ PACK 头部声明的总时长/段数与**段标题**不符必须报（F7）。"""
    from marquee_director import prompt_pack as P

    # 实测过的形态：头部 00:45，段表逐段吸到网格后合计 52.625s
    segs = [{"new_seconds": v} for v in (10.042, 10.042, 10.042, 10.042, 12.457)]
    assert abs(sum(s["new_seconds"] for s in segs) - 52.625) < 0.01
    out = P.header_declared_drift({"Total duration": "00:45"}, segs)
    assert [str(x) for x in out] and out[0].code == "header_total_drift"
    assert out[0].fatal is False, "总数不符是提示，不该把面板判红"
    assert "52.625" in str(out[0]), out[0]

    # ★★ 第 5 轮把这条判据写成**假阳性**的回归守卫：比的是段标题里的名义值，
    #    不是吸附后的合计。本机真链头部 00:45 = 10.6+5.2+11+10.8+7.4，作者一个
    #    数没错，而吸附后合计 52.625s —— 拿合计去比，每个写法正确的 PACK 都会挨
    #    一条"改头部或调分镜"，判据当场作废（真实剧本永远静音 ↔ 永远刷屏，都不对）。
    authored = [{"new_seconds": a, "new_seconds_nominal": b} for a, b in
                ((12.250, 10.6), (6.375, 5.2), (12.750, 11.0),
                 (12.750, 10.8), (8.500, 7.4))]
    assert abs(sum(s["new_seconds"] for s in authored) - 52.625) < 0.01
    assert P.header_declared_drift({"Total duration": "00:45"}, authored) == [], \
        "作者算对了就不许报：吸附零头由解析报告那行说，不在这儿"
    # 同一个段表，头部写错（少加一段）→ 必须出声
    wrong = P.header_declared_drift({"Total duration": "00:38"}, authored)
    assert [x.code for x in wrong] == ["header_total_drift"], wrong

    # 头部没写 = 反推值，天然自洽 → 不许报（报了就是每条 shot-script 都红）
    assert P.header_declared_drift({}, segs) == []
    assert P.header_declared_drift({"Total duration": ""}, segs) == []
    # 网格零头（≤0.5s）不刷屏
    assert P.header_declared_drift({"总时长": "45s"},
                                  [{"new_seconds": 45.2}]) == []
    # 声明与段表一致
    assert P.header_declared_drift({"Total duration": "52.625s"}, segs) == []
    # 段数：整数字段零容差
    n = P.header_declared_drift({"Segments": "3"}, segs)
    assert [x.code for x in n] == ["header_segments_drift"], n
    assert P.header_declared_drift({"Segments": "5 段"}, segs) == []
    # 没有段就没什么可比
    assert P.header_declared_drift({"Total duration": "00:45"}, []) == []
    # 解析不出来的声明文本（"约一分钟"）不猜、不报
    assert P.header_declared_drift({"Total duration": "约一分钟"}, segs) == []
    # ★ 真链实测写法：声明后面挂着括注。整串解析读不出来 → 判据必须自己取第一个
    #   时长，否则对真实剧本完全失明（作者算错账时也一声不响）。
    annotated = {"Total duration":
                 "00:45 (sum of new content; 1.6s replay per join is overlap, "
                 "not counted)"}
    hit = P.header_declared_drift(annotated, segs)
    assert [x.code for x in hit] == ["header_total_drift"], hit
    # 同一条声明落在**写法正确的段表**上必须静音 —— 上面 authored 那组的真实形态。
    assert P.header_declared_drift(annotated, authored) == []
    assert P._declared_seconds("00:45 (…)") == 45.0
    assert P._declared_seconds("约一分钟") is None
    assert P._declared_seconds("52.625s") == 52.625
    # 段数那行同样带括注时不许误报
    assert P.header_declared_drift(
        {"Total duration": "00:45", "Segments": "5  (continuous 1.6s handoff)"},
        [{"new_seconds": 9.0}] * 5) == []
    print("PASS ⑩ 头部声明 vs 段标题名义值：作者算错才报，网格零头与反推值不报")


def test_tail_window_fallback_is_grid_aligned():
    """⑪ 尾窗兜底（F8）：缺 handoff_seconds 时按网格 1.625s，不按名义 1.6s。"""
    from marquee_director import prompt_pack as P

    assert P.grid_seconds(P.HANDOFF_SECONDS) == 39 / 24.0
    assert P.grid_seconds(P.HANDOFF_SECONDS) != P.HANDOFF_SECONDS

    def seg(**over):
        s = {"id": "S02", "gen_seconds": 10.0, "replay_in": 0.0,
             "fields": {"detailed_description":
                        "At 00:08.390 <d>最后一句</d> must finish by 00:08.390."}}
        s.update(over)
        return s

    # 真正的尾窗起点 = 10.0 - 1.625 = 8.375；8.390 落在窗内 1 帧不到
    one = seg()
    P._auto_fix(one, is_last=False)
    codes = P._timecodes(one["fields"]["detailed_description"])
    assert max(codes) <= 8.375 + 0.001, (
        "缺 handoff_seconds 时台词没被挪出尾窗（兜底仍是名义 1.6s？）：%s" % codes)
    assert "最后一句" in one["fields"]["detailed_description"], "平移不许动台词原文"

    # 反向对照：本段自己声明 1.6（作者口径）→ 判据按 1.6，不动这一行
    keep = seg(handoff_seconds=1.6)
    P._auto_fix(keep, is_last=False)
    assert max(P._timecodes(keep["fields"]["detailed_description"])) == 8.390
    print("PASS ⑪ 尾窗兜底走网格值；本段声明值仍优先")


def test_spike_repair_rechecks_at_the_same_limit():
    """⑫ 尖峰修复的复核必须按 limit 本身，不按 4×limit（F14）。"""
    import torch

    from marquee_director import engine as E

    class _Samples(object):
        is_nested = True

        def __init__(self, video, audio=None):
            if audio is None:
                video, audio = video
            self._video, self._audio = video, audio

        def unbind(self):
            return (self._video, self._audio)

    limit = E.LATENT_SPIKE_LIMIT
    assert limit * 4 > limit

    # ① 孤立尖峰：邻域干净 → 就地补平，照旧返回说明、不抛
    torch.manual_seed(0)
    video = torch.randn(1, 4, 6, 8, 10) * 0.8
    audio = torch.randn(1, 2, 1, 6)
    video[0, :, 2, 3:5, 4:6] = limit + 40.0        # 100：>limit 但 <4×limit
    out, note = E._repair_latent_spikes(_Samples(video, audio), "测试")
    assert "尖峰修复" in note, note
    assert float(out.unbind()[0].abs().max()) < limit

    # ② 整块都爆、一个干净邻域都没有（张量本身就是那 2×2×2 块：每个 token 的
    #   3×3×3 窗口都被这块包住）。旧写法按 4×limit 复核 → still_bad = 0 →
    #   **返回 OK**，片子带着色块交付；现在必须抛，交给上层换种子重采。
    cube = torch.full((1, 4, 2, 2, 2), limit + 40.0)
    n_tokens = int((cube.abs() > limit).any(dim=1).sum())
    assert 0 < n_tokens <= E.LATENT_SPIKE_MAX_TOKENS, n_tokens
    try:
        E._repair_latent_spikes(_Samples(cube, audio), "测试")
    except E._LatentNonFiniteError as exc:
        assert "修复后仍有" in str(exc), exc
        assert "无干净邻域的位置 %d 个" % n_tokens in str(exc), exc
    else:
        raise AssertionError("60–240 之间的未修复尖峰仍被当成通过（复核还放宽到 4×？）")
    print("PASS ⑫ 修复后按 limit 复核：没修掉的一律抛，不再 4×limit 放行")


def test_inert_shot_range_control_speaks():
    """⑬「最短/最长镜头」在分镜JSON 模式不生效时必须说出来（F9），但不许刷屏。"""
    from marquee_director import director as D

    plans = [{"seconds": 8.0}, {"seconds": 12.5}]
    # 源视频模式：控件真起作用 → 一句都不该说
    assert D._shot_range_note("video", plans, 1.0, 15.0) == ""
    # 分镜JSON + 默认值 + 段长都在区间内 → 保持安静（否则每次跑都多一条长文案）
    assert D._shot_range_note("json", plans, 1.0, 15.0) == ""
    # 用户动过旋钮 → 说明"这个数在这条路上不生效"
    note = D._shot_range_note("json", plans, 4.0, 15.0)
    assert "不参与「分镜JSON」的段长" in note, note
    assert "在你声明的区间之外" not in note, note
    # 段长越界 → 点名是哪几段（这才是要动手改的东西）
    long_one = [{"seconds": 8.0}, {"seconds": 20.0}]
    note = D._shot_range_note("json", long_one, 1.0, 15.0)
    assert "在你声明的区间之外" in note and "第 2 段" in note, note
    # 脏输入不许炸（控件是 optional，老工作流里可能是 None / 空串）
    assert D._shot_range_note("json", plans, None, None) == ""
    assert D._shot_range_note("json", plans, "", "") == ""
    assert D._shot_range_note("json", None, "abc", 15.0) == ""
    print("PASS ⑬ 不生效的控件会说话，且只在会误导人时说话")


def test_generation_ceiling_clips_content_out_loud():
    """⑭ 装不进上限的镜：**尺子照样量到缺口，但后果从"截断警告"变成叫停**（2026-12-12）。

    F15（12-05）那条"砍掉的内容不会出现在成片里"的警告，前提是节点会渲到上限为止。
    12-11 改成自动拆段，警告又变成"拆成两镜"的建议 —— 两代口径都在替用户改分镜。
    现在 ``_plan_warnings`` 对缺口一个字不多说（说了就等于默认接受截断），
    真正说话的是 ``director._oversize_guard``：同一份 ``content_short_seconds`` 读数，
    到量就抛 ``ValueError``。这里两条都钉：尺子没钝、警告不再空头承诺。
    """
    from marquee_director import director as D
    from marquee_director import storyboard as SB

    def warned(plan, seconds, index=1):
        bag = []
        D._plan_warnings({"shot": {}, "plan": plan, "replay_in": plan["replay_in"],
                          "tail_out": plan["tail_out"], "seconds": seconds},
                         index, 5, 1.625, bag)
        return [x for x in bag if "不会出现在成片里" in x], bag

    # 正常段：8.5 + 1.625 装得下 → 一个字的报警都不该有
    ok = SB.shot_plan(8.5, 1.625, 1.625, True)
    assert ok["gen_capped"] is False and ok["content_short_seconds"] == 0.0, ok
    hit, _ = warned(ok, 8.5)
    assert not hit, hit

    # 15.0s 正是「源视频自动切分·最长镜头」的默认值：加上回放装不下，只给 14.875s 新增。
    # 尺子仍要量得出来（闸读的就是这个数），但警告层不再承诺"截掉就算了"。
    clip = SB.shot_plan(15.0, 1.625, 1.625, True)
    assert clip["gen_capped"] is True and clip["frames"] == 396, clip
    assert abs(clip["content_short_seconds"] - 0.125) < 1e-6, clip
    hit, bag = warned(clip, 15.0)
    assert not hit, bag
    assert any("超过 H3 训练上限" in x for x in bag), bag

    # 同一个缺口在闸那里是事故，不是提示
    try:
        D._oversize_guard([{"shot": {}, "plan": clip, "seconds": 15.0}], ["分镜 1"])
    except ValueError as exc:
        assert "MARQUEE_MAX_GEN_SECONDS" in str(exc), str(exc)
        assert "不会替你拆段" in str(exc), str(exc)
    else:
        raise AssertionError("超限的镜没有叫停：%r" % (clip,))

    # 更长的段缺口要跟着变大（20s → 少 5.125s），否则报错里的"差多少"没有依据
    big = SB.shot_plan(20.0, 1.625, 1.625, True)
    assert big["frames"] == clip["frames"], (big, clip)
    assert abs(big["content_short_seconds"] - 5.125) < 1e-6, big

    # 老口径（duration 直接当生成长度）：新增本来就 = duration - 回放，装得下 → 别误报
    legacy = SB.shot_plan(15.0, 1.625, 1.625, False)
    assert legacy["content_short_seconds"] == 0.0, legacy

    # 一帧以内的差不叫停：14.9s 只少 1 帧，那是网格零头，不是丢内容
    tiny = SB.shot_plan(14.9, 1.625, 1.625, True)
    assert abs(tiny["content_short_seconds"] - 0.025) < 1e-6, tiny
    hit, _ = warned(tiny, 14.9)
    assert not hit, hit
    D._oversize_guard([{"shot": {}, "plan": tiny, "seconds": 14.9}], ["分镜 1"])
    print("PASS ⑭ 上限缺口仍是可量的数，但后果改成叫停；装得下的段保持安静")


def test_drift_arrest_speaks_under_pixel_handoff():
    """⑮ 「防漂移」在 pixel 交接下不起作用时必须说出来（第 6 轮 N1，同 ⑬ 那条原则）。

    ``engine.arrest_drift`` 只在 anchor 带 ``video_latent`` 时动手 —— pixel 交接交
    出去的是解出来的画面，压根没有 latent 可修正。以前这件事只有 ``nodes.py`` 每段
    一行的服务器日志，报告与面板全程安静：用户看到的就是"旋钮开了，链子照样越走越偏"。
    """
    from marquee_director import director as D

    assert D._drift_arrest_note({"drift_arrest": 0.05,
                                 "handoff_mode": "pixel"}).startswith("「防漂移」")
    # 真实工作流这份就是 latent + 0.05 —— 必须安静，否则每条链多一条没用的长文案
    assert D._drift_arrest_note({"drift_arrest": 0.05, "handoff_mode": "latent"}) == ""
    # 控件缺位（老链子的 settings 里没这两个键）按默认值判：latent + 0 = 不出声
    assert D._drift_arrest_note({}) == ""
    assert D._drift_arrest_note(None) == ""
    # 旋钮归零 = 用户明确关了它，即使交接是 pixel 也没什么可说的
    assert D._drift_arrest_note({"drift_arrest": 0, "handoff_mode": "pixel"}) == ""
    # 脏值不许抛：这是个播报函数，不该成为渲染路径上的新故障点
    assert D._drift_arrest_note({"drift_arrest": "junk",
                                 "handoff_mode": "pixel"}) == ""
    print("PASS ⑮ 防漂移在 pixel 交接下会说出来，latent 下保持安静")


if __name__ == "__main__":
    test_release_staged_ram_sums_and_dedupes()
    test_reclaim_ram_destroys_pins_before_unload()
    test_free_between_segments_actually_touches_ram()
    test_is_oom_recognizes_commit_exhaustion()
    test_recovered_records_are_checked_now()
    test_reconcile_infers_render_identity()
    test_canvas_validation_survives_a_wired_axis()
    test_storyboard_save_refuses_non_json()
    test_first_shot_no_longer_warns_about_replay()
    test_pack_header_declared_total_is_checked()
    test_tail_window_fallback_is_grid_aligned()
    test_spike_repair_rechecks_at_the_same_limit()
    test_inert_shot_range_control_speaks()
    test_generation_ceiling_clips_content_out_loud()
    test_drift_arrest_speaks_under_pixel_handoff()
    print("\n全部通过：内存释放真的发生、补齐记录不再免检、三处误拦/误报修好。")
