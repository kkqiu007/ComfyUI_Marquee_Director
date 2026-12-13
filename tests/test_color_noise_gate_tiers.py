# -*- coding: utf-8 -*-
"""彩块闸必须"灰区留证、否决带打回"，而且那条线本身要能被证伪。

现场（2026-12-05，用户的渲染跑到第 1 段 16 分钟后被打回）::

    [H3 Director] 采样/解码质检未通过 —— 换种子 317021 重采（1/2）：解码后: 解码画面
    发现大面积 16x16 彩色块/雪花（234/294 帧，…；最差帧 42 覆盖率 34.7%）

``docs/selfcheck-2026-12-03-v26.md`` §8.1 写着那批**人工逐帧复核过**的真花屏读数
是 0.53--0.70，而用包里当前判据复算本机肉眼正常的静帧（重采样到实际画布 544x960，
``analysis/testlogs-step8/qc_repro.py``）能到 **0.013--0.293**。34.7% 正好落在两个
带中间的灰区 —— 而原来只有单级 0.20 一条线，于是"模型真崩"和"判据误报"都会得到
同一个判决，并且**画面被直接丢掉**（拒绝发生在写盘之前，现场无图可看），只能再各
烧 16 分钟去赌。本轮实测的三次重采就是 48 分钟 + 整条链失败。

所以这里钉四件事：

1. 灰区只留证 + 记日志，超过否决线才走换种子重采；
2. 拒绝时**必须**把最差几帧和坏块掩膜写成 PNG —— 没有证据的判决不可复核；
3. ``MARQUEE_COLOR_NOISE_VETO`` / ``_GATE`` 真的接在判决路径上（不是摆设旋钮）；
4. 0.45 这条线本身可证伪：干净素材 < 线 < 合成花屏，用合成块阵 (stride=3 → 0.333、
   stride=2 → 0.538) 复现两个实测带，而不是引用一个查不到的历史数字。

缓存复检（``nodes.py:_cached_frame_artifact``）也断言用同一条否决线：灰区素材在
渲染时是放行的，复检却判坏，就会把本来就干净的成片每轮强制重渲。

拒绝文案还要跟着**这一趟真跑的配置**走：现场那轮的报文在写着「当前一采：
res_multistep + 20 步」之后接「8 步链请改成 res_multistep + simple」——那是条根本没
在跑的链，等于把用户的下一步动作堵死（第 5 条钉这个）。

跑法（内嵌解释器，离线，不需要 GPU）::

    python tests/test_color_noise_gate_tiers.py
"""
import ast
import io
import os
import shutil
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SOURCE = os.path.join(PKG, "marquee_director", "engine.py")
NODES = os.path.join(PKG, "marquee_director", "nodes.py")

import torch  # noqa: E402  (放最后：上面全是零依赖的 stdlib)

NAMES = {"_LatentNonFiniteError", "decoder_color_noise", "color_noise_limits",
         "_dump_color_noise_evidence", "_assert_no_decoder_color_noise",
         # 覆盖率分布的中位数（第 7 轮：灰区那行要靠它分"整段均匀"与"零星几帧"）
         "_percentile", "_prune_evidence"}
#: 留证函数要读的模块级旋钮：跟着函数一起抠出来执行，测试里就不是抄本。
CONSTANTS = {"QC_EVIDENCE_KEEP"}
BLOCK = 16


def load_ns(out_dir=None, lines=None, names=None):
    """按 AST 抠出真函数执行，避免阈值抄一份到测试里跟线上漂移。"""
    wanted = NAMES if names is None else set(names)
    with io.open(SOURCE, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    funcs = [n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    consts = [n for n in tree.body
              if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id in CONSTANTS for t in n.targets)]
    body = funcs + consts
    missing = wanted - {n.name for n in funcs}
    if missing:
        raise AssertionError("engine.py 里缺这些定义：%s" % sorted(missing))
    got = {t.id for n in consts for t in n.targets if isinstance(t, ast.Name)}
    if CONSTANTS - got:
        raise AssertionError("engine.py 里缺这些模块级旋钮：%s"
                             % sorted(CONSTANTS - got))
    ns = {
        "torch": torch, "os": os,
        # 模块级旋钮用 env_int 读：桩只要语义一致（读不到给默认、非法退回默认），
        # 这样测试里设 MARQUEE_QC_EVIDENCE_KEEP 就能真的影响线上那段代码。
        "env_int": lambda name, default, lo=None, hi=None: (
            default if not str(os.environ.get(name, "")).lstrip("-").isdigit()
            else max(int(lo or -1 << 62), min(int(hi or (1 << 62)),
                                              int(os.environ[name])))),
        "log": (lambda fmt, *a: lines.append(fmt % a)) if lines is not None
        else (lambda fmt, *a, **k: None),
    }
    if out_dir is not None:
        # 桩必须在 import 之前进 sys.modules：留证函数里是真的 import folder_paths，
        # 不打桩就会往用户真正的 output/ 里写测试图。
        sys.modules["folder_paths"] = types.SimpleNamespace(
            get_output_directory=lambda: out_dir)
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
                 SOURCE, "exec"), ns)
    return ns


def blocked(stride, grid=15, seed=5):
    """把 1/``stride`` 的 16x16 块换成随机纯色，块间留好正常块 —— 覆盖率可控。

    grid=15、stride=3 时每个坏块的 8 邻都是好块，3x3 中值必然是正常色，所以
    residual/neighbor 两项都稳；实测读数 stride=3 -> 0.333、stride=2 -> 0.538，
    正好分别复现"今天被误杀的灰区"和"人工复核过的真花屏带"。
    """
    total = grid * BLOCK
    canvas = torch.full((1, total, total, 3), 0.5)
    gen = torch.Generator().manual_seed(seed)
    colors = torch.rand((grid, grid, 3), generator=gen)
    for i in range(grid):
        for j in range(grid):
            if (i * grid + j) % stride == 0:
                canvas[0, i * BLOCK:(i + 1) * BLOCK,
                       j * BLOCK:(j + 1) * BLOCK] = colors[i, j]
    return canvas


def quiet_env(case):
    """把三个旋钮恢复成"没设过"，否则上一轮的 env 会串到这一轮。"""
    saved = {}
    for key in ("MARQUEE_COLOR_NOISE_WARN", "MARQUEE_COLOR_NOISE_VETO",
                "MARQUEE_COLOR_NOISE_GATE"):
        saved[key] = os.environ.get(key)
        os.environ.pop(key, None)
    case.addCleanup(lambda: [os.environ.__setitem__(k, v)
                             for k, v in saved.items() if v is not None])


class ColorNoiseGateTiers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="md_qc_")
        globals()["EVIDENCE_DIR"] = os.path.join(self.tmp, "marquee_qc")
        self.lines = []
        quiet_env(self)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        sys.modules.pop("folder_paths", None)

    def test_01_grey_zone_logs_and_dumps_without_veto(self):
        """灰区（实测干净素材也能到 0.29）必须放行，但不能悄悄放行。"""
        ns = load_ns(self.tmp, self.lines)
        hit = ns["decoder_color_noise"](blocked(3), fraction_limit=0.0)
        self.assertTrue(0.15 < hit["max_fraction"] < 0.45,
                        "合成灰区样本落到了带外（%.3f）—— 这条测试和阈值一起失效"
                        % hit["max_fraction"])
        self.assertIsNone(ns["_assert_no_decoder_color_noise"](blocked(3), "解码后"))
        self.assertTrue(any(u"灰区" in line for line in self.lines),
                        "灰区必须留下一行可对账的日志：%s" % self.lines)
        pngs = os.listdir(EVIDENCE_DIR)          # <output>/marquee_qc/，路径也是契约
        self.assertTrue(pngs, "灰区必须留证据图，否则下一轮还是只能猜")
        self.assertTrue(any("0.3" in f for f in pngs),
                        "证据图文件名要带覆盖率，人才知道被拦得多狠：%s" % pngs)
        # "文件存在"放过过一次真 bug：帧切片写成 ``images[index, :, :3]`` 时砍到的是
        # H 而不是通道，落盘的图只有 6 像素宽。所以这里逐像素对账左半 = 原帧。
        import numpy
        from PIL import Image
        sample = blocked(3)
        paths = ns["_dump_color_noise_evidence"](sample, hit, "对账")
        with Image.open(paths[0]) as handle:
            saved = numpy.asarray(handle.convert("RGB"))
        # 与 ComfyUI 自己的 SaveImage 同口径（``*255`` 后直接 byte() 截断），
        # 这里若 .round() 就会差 1 灰阶，把"实现正确"当成"测试失败"。
        expected = (sample[0] * 255.0).byte().numpy()
        self.assertEqual(saved.shape, (240, 480, 3),
                         "证据图必须是「原帧 | 掩膜」左右并排：%s" % (saved.shape,))
        numpy.testing.assert_array_equal(saved[:, :240], expected)
        self.assertFalse(numpy.array_equal(saved[:, 240:], expected),
                         "右半一张像素都没变，说明掩膜根本没画上")

    def test_02_veto_band_still_rejects_and_names_the_evidence(self):
        """真花屏带（0.53--0.70）仍然一票否决，并把证据图名字写进错误里。"""
        ns = load_ns(self.tmp, self.lines)
        with self.assertRaises(ns["_LatentNonFiniteError"]) as ctx:
            ns["_assert_no_decoder_color_noise"](blocked(2), "解码后", tag="seed317020")
        text = str(ctx.exception)
        self.assertIn(u"拒绝保存", text)
        self.assertIn("colornoise_", text)
        self.assertIn("seed317020", text)
        pngs = os.listdir(EVIDENCE_DIR)
        self.assertTrue(any("seed317020" in f for f in pngs),
                        "重采每换一颗种子就该有一张自己的证据图：%s" % pngs)

    def test_03_env_knobs_are_actually_wired(self):
        """旋钮不接进判决路径就是摆设 —— 用户被误杀时唯一的自救出口。"""
        ns = load_ns(self.tmp, self.lines)
        os.environ["MARQUEE_COLOR_NOISE_VETO"] = "0.25"
        with self.assertRaises(ns["_LatentNonFiniteError"]):
            ns["_assert_no_decoder_color_noise"](blocked(3), "解码后")
        os.environ["MARQUEE_COLOR_NOISE_GATE"] = "0"
        self.assertIsNone(ns["_assert_no_decoder_color_noise"](blocked(2), "解码后"))
        self.assertTrue(any(u"已关" in line for line in self.lines),
                        "关掉闸必须留一行说明，不能伪装成「画面干净」：%s" % self.lines)

    def test_04_the_line_sits_between_measured_bands(self):
        """0.45 不是拍脑袋：干净素材与合成花屏分别落在两侧。"""
        ns = load_ns(self.tmp, self.lines)
        warn, veto, _ = ns["color_noise_limits"]()
        self.assertEqual((warn, veto), (0.15, 0.45))
        clean = torch.full((1, 240, 240, 3), 0.5)
        self.assertIsNone(ns["decoder_color_noise"](clean),
                          "纯平场都命中，说明判据本身坏了")
        real = os.path.join(r"D:/ComfyUI_windows_portable/ComfyUI/input",
                            "image_sensenova_u16_t2i_00001_.png")
        if os.path.exists(real):
            from PIL import Image
            import numpy
            arr = numpy.asarray(Image.open(real).convert("RGB").resize((544, 960)))
            frame = torch.from_numpy(arr.copy()).float() / 255.0
            hit = ns["decoder_color_noise"](frame[None], fraction_limit=0.0)
            self.assertLess(hit["max_fraction"], veto,
                            "肉眼正常的静帧越过了否决线（%.3f）—— 否决带又压回灰区了"
                            % hit["max_fraction"])
        else:
            sys.stdout.write("  SKIP 参照静帧不在本机，只验合成两端\n")
        self.assertGreater(ns["decoder_color_noise"](
            blocked(2), fraction_limit=0.0)["max_fraction"], veto)

    def test_05_masks_survive_so_the_dump_can_draw(self):
        """证据图靠掩膜画；判据返回里没有掩膜，留证就会退化成"只报个数"。"""
        ns = load_ns(self.tmp, self.lines)
        hit = ns["decoder_color_noise"](blocked(3), fraction_limit=0.0)
        self.assertEqual(tuple(hit["masks"].shape), (1, 15, 15))
        self.assertEqual(hit["block"], BLOCK)
        self.assertEqual(hit["grid"], (15, 15))

    def test_06_cache_rescan_shares_the_veto_line(self):
        """复检比首渲更严格 = 每轮白烧一次重渲。"""
        with io.open(NODES, encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src)
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and n.name == "_cached_frame_artifact"), None)
        self.assertIsNotNone(fn, "缓存复检函数没找到，规则已成僵尸")
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", "") == "decoder_color_noise"]
        self.assertEqual(len(calls), 1)
        kw = [k.arg for k in calls[0].keywords]
        self.assertIn("fraction_limit", kw,
                      "复检又用回了单级默认线，会把灰区成片每轮强制重渲：%s" % kw)
        self.assertIn("color_noise_limits", ast.dump(calls[0]))


    def test_07_advice_names_the_chain_that_actually_ran(self):
        """20 步链不能收到"把 8 步链改成 res_multistep + simple"。

        现场那轮的报文自相矛盾（"当前一采：res_multistep + 20 步" 后面接 8 步改法），
        而用户照着做只会去改一条根本没在跑的链。两个方向都要钉：非 8 步不许出现 Turbo
        改法，8 步仍然要给——否则等于把有用的那条建议也删了。
        """
        def sample_res_multistep():
            pass

        def sample_euler():
            pass

        ns = load_ns(names={"_sampler_label", "_latent_retry_message"})
        slow = ns["_latent_retry_message"](
            {"resolved_seed": 317020},
            {"sampler": types.SimpleNamespace(sampler_function=sample_res_multistep),
             "sigmas": [1.0] * 21},
            RuntimeError("模拟拒绝\n第二行不该进摘要"))
        self.assertIn("res_multistep + 20 步", slow)
        self.assertIn("留证图", slow)
        self.assertIn("开工检查", slow)          # 参考图方向才是头号嫌疑
        self.assertIn("MARQUEE_COLOR_NOISE_VETO", slow)
        self.assertNotIn("res_multistep + simple", slow)
        self.assertNotIn("第二行不该进摘要", slow)

        turbo = ns["_latent_retry_message"](
            {"resolved_seed": 100},
            {"sampler": types.SimpleNamespace(sampler_function=sample_euler),
             "sigmas": [1.0] * 9},
            RuntimeError("模拟拒绝"))
        self.assertIn("euler + 8 步", turbo)
        self.assertIn("res_multistep + simple", turbo)

        # ★ 第 8 轮：一采配置那行多了 TeaCache 尾巴，判"是不是 8 步链"必须只看
        #   采样器那半截——否则 TeaCache 一开，最有用的一条建议会静默消失。
        for thresh in (0.0, 0.15):
            tchk = ns["_latent_retry_message"](
                {"resolved_seed": 100},
                {"sampler": types.SimpleNamespace(sampler_function=sample_euler),
                 "sigmas": [1.0] * 9, "teacache_thresh": thresh},
                RuntimeError("模拟拒绝"))
            self.assertIn("res_multistep + simple", tchk, "teacache=%s" % thresh)
            self.assertIn("TeaCache", tchk)

    def test_08_evidence_dir_is_bounded(self):
        """★ F-B（2026-12-05，第 7 轮）：留证目录必须有上限，但只能删自己写的文件。

        以前 ``output/marquee_qc/`` 只增不减：每次灰区留证写 3 张、每张约 1MB，
        长期会话能把系统盘吃掉几个 G，而老证据早就没有价值（判据每轮都在校准）。
        清理按 mtime 留新弃旧，且只匹配 ``colornoise_*.png`` 这个本函数自己的前缀 ——
        同目录里出现别的东西时必须原样留着。
        """
        os.environ["MARQUEE_QC_EVIDENCE_KEEP"] = "6"
        self.addCleanup(os.environ.pop, "MARQUEE_QC_EVIDENCE_KEEP", None)
        ns = load_ns(self.tmp, self.lines)
        self.assertEqual(ns["QC_EVIDENCE_KEEP"], 6,
                         "MARQUEE_QC_EVIDENCE_KEEP 没接到留证函数上")
        os.makedirs(EVIDENCE_DIR, exist_ok=True)
        for i in range(10):
            stale = os.path.join(EVIDENCE_DIR, "colornoise_seed1_%03d.png" % i)
            with open(stale, "wb") as fh:
                fh.write(b"x")
            os.utime(stale, (1600000000 + i * 60, 1600000000 + i * 60))
        stranger = os.path.join(EVIDENCE_DIR, "someone_else.png")
        with open(stranger, "wb") as fh:
            fh.write(b"keep me")

        sample = blocked(3)
        hit = ns["decoder_color_noise"](sample, fraction_limit=0.0)
        paths = ns["_dump_color_noise_evidence"](sample, hit, "留证")
        self.assertTrue(paths, "留证本身失败了，清理无从谈起")
        left = os.listdir(EVIDENCE_DIR)
        mine = [f for f in left if f.startswith("colornoise_")]
        self.assertEqual(len(mine), ns["QC_EVIDENCE_KEEP"],
                         "留证没被钳在上限内：%s" % sorted(mine))
        self.assertIn(os.path.basename(stranger), left,
                      "清理越界：删了不是自己写的文件")
        self.assertIn("colornoise_seed1_009.png", mine,
                      "留下的应该是最旧的里面最新的那批")
        self.assertNotIn("colornoise_seed1_000.png", mine,
                         "按 mtime 该删的最旧一张还在 —— 排序反了？")

        # 关掉清理（0）就得一张都不删
        os.environ["MARQUEE_QC_EVIDENCE_KEEP"] = "0"
        ns0 = load_ns(self.tmp, self.lines)
        self.assertEqual(ns0["QC_EVIDENCE_KEEP"], 0)
        before = sorted(f for f in os.listdir(EVIDENCE_DIR)
                        if f.startswith("colornoise_"))
        ns0["_dump_color_noise_evidence"](sample, hit, "留证")
        after = sorted(f for f in os.listdir(EVIDENCE_DIR)
                       if f.startswith("colornoise_"))
        # 张数不一定会涨：文件名是 ``colornoise_<tag>_<秒级时间戳>_帧号_覆盖率``，
        # 同一秒里对同一帧再留一次证就是原地覆盖。这里只要求**一张都没少**。
        self.assertLessEqual(set(before), set(after),
                             "上限=0 却删了东西：%s" % (set(before) - set(after)))
        self.assertIn(os.path.basename(stranger), os.listdir(EVIDENCE_DIR),
                      "关掉清理时也不该动别人的文件")


    def test_09_grey_zone_reads_the_distribution_not_just_the_worst(self):
        """★ F-C（2026-12-05，现场监控）：「294/294 帧超线、最差 34%」有两种意思。

        现场三轮全是 294/294、192/192 帧越线，中位数与最差值贴在一起 —— 那是这台
        VAE 的 16px 网格在彩色通道上的另一种读法（同一段「暗部 16px 网格台阶」那行
        真实段从不落在 1.00），换十颗种子也是同一个数；而"281/294 帧里挑出的几帧"
        才值得换种子。以前这行只报**最差帧**，两种情况读起来一模一样，于是有人对着
        整段均匀的 30% 烧了一晚上重采。判决线没动（还是灰区放行），动的是措辞。
        """
        ns = load_ns(self.tmp, self.lines)
        uniform = blocked(3).repeat(6, 1, 1, 1)
        hit = ns["decoder_color_noise"](uniform, fraction_limit=0.0)
        self.assertAlmostEqual(hit["median_fraction"], hit["max_fraction"], places=6)
        self.lines[:] = []
        self.assertIsNone(ns["_assert_no_decoder_color_noise"](uniform, "解码后"))
        self.assertTrue(any(u"整段都在这个水平" in line for line in self.lines),
                        "整段越线却没说「均匀」，读的人会当成个别帧崩了：%s"
                        % (self.lines[-1:] or self.lines,))

        sparse = torch.cat([blocked(3), torch.full((8, 240, 240, 3), 0.5)], 0)
        hit = ns["decoder_color_noise"](sparse, fraction_limit=0.0)
        self.assertLess(hit["median_fraction"], 0.6 * hit["max_fraction"],
                        "合成稀疏样本的中位数贴上了最差值 —— 这条测试和判据一起失效")
        self.lines[:] = []
        self.assertIsNone(ns["_assert_no_decoder_color_noise"](sparse, "解码后"))
        self.assertTrue(any(u"只有零星几帧" in line for line in self.lines),
                        "零星几帧必须说成「值得换种子」那一类：%s" % (self.lines[-1:],))
        self.assertTrue(any(u"全段中位" in line for line in self.lines),
                        "中位数没进日志 = 上面两条措辞都没有依据")


if __name__ == "__main__":
    unittest.main(verbosity=2)
