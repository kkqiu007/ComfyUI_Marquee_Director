# -*- coding: utf-8 -*-
"""H3Export —— 独立的成片拼接 / 编码 / 稳像 / 时间线导出节点（P1 职责拆分）。

为什么单独拆出这个节点
----------------------
编码参数（``out_codec`` / ``crf`` / ``av1_preset`` / ``h264_gop`` /
``h264_bframes``）、稳像（``stabilize``）、时间线缩略图与逐段 MP4 导出
**全都不参与渲染缓存键**。以前它们挂在 ``H3Director`` 上，调一次编码或做
H.264 vs AV1 的 A/B 对比都要重新穿过导演节点、还容易覆盖主成片。

拆成独立节点后：

* ``H3Director.chain → H3Export``：改编码/稳像/导出参数只重跑拼接，
  完全不触碰上游采样节点；
* 填 ``filename_suffix``（如 ``av1`` / ``stab``）会另存为
  ``<session>.export-<suffix>.mp4``（已加入 ``cleanup.py`` 白名单），
  **绝不覆盖主成片**；留空时写 ``<session>.mp4`` 并沿用 P0 的
  ``.prev-YYYYMMDD_HHMMSS.mp4`` 自动备份保护；
* 底层 100% 复用 ``director`` 中的 ``_join_parts`` / ``_join_tail_probe`` /
  ``_seam_block`` / ``_audio_block`` / ``_seam_probe_block`` /
  ``_joined_length_block`` / ``_timeline_image`` / ``_export_segments`` /
  ``_backup_joined_film`` 与 ``video_io.join``，绝不复制第二份实现。
"""

from __future__ import annotations

import os

from comfy_api.input_impl import VideoFromFile
from comfy_api.latest import io

from .core import join_plan
from .core.log import log
from .core.naming import sanitize

CATEGORY = "ComfyUI_Marquee_Director/3 · 独立工具"

# 从 nodes 复用同一个 io.Custom("H3_CHAIN") 实例？不直接顶层 import，
# 用函数内或同名约定：注意 ComfyUI V3 io.Custom 按字符串类型名匹配连接。
H3Chain = io.Custom("H3_CHAIN")

OUT_CODEC_OPTIONS = ["h264", "av1"]
OUT_CODEC_ENCODERS = {"h264": "libx264", "av1": "libsvtav1"}


def _clean_suffix(text) -> str:
    """把用户输入的导出后缀清洗成安全的文件名片段；空串返回 ''。"""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cleaned = sanitize(raw).strip("._-")
    return cleaned


def _resolve_export_path(sess_dir: str, sess_name: str, suffix: str = "") -> str:
    """计算导出路径。

    * ``suffix`` 为空：``<sess_dir>/<目录名>.mp4``（与 ``Session.joined_path()``
      同口径：目录名即会话文件夹名，避免两层布局下版本名与目录名不一致）。
    * ``suffix`` 非空：``<sess_dir>/<目录名>.export-<safe>.mp4``，不覆盖主成片，
      且匹配 ``cleanup._is_export_film`` 白名单。
    """
    base_name = os.path.basename(os.path.normpath(str(sess_dir or ""))) or str(sess_name or "film")
    safe = _clean_suffix(suffix)
    if safe:
        return os.path.join(sess_dir, "%s.export-%s.mp4" % (base_name, safe))
    return os.path.join(sess_dir, base_name + ".mp4")


class H3ExportNode(io.ComfyNode):
    """独立成片交付节点：接 ``H3Director.chain``，只重跑拼接/编码/稳像/质检。"""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3Export",
            display_name="H3 成片导出（拼接/编码/稳像/质检）",
            category=CATEGORY,
            is_output_node=True,
            description=(
                "接收「H3 导演」的 chain 输出，独立完成拼接、编码（H.264 / "
                "10-bit AV1）、亮度稳定、接缝与音轨质检、时间线缩略图与逐段 MP4 "
                "导出。\n\n"
                "修改 CRF、编码器、稳像等交付参数时不会重跑「H3 导演」，"
                "非常适合快速对比交付画质；填写「输出后缀」可另存副本而不覆盖"
                "主成片。"
            ),
            inputs=[
                H3Chain.Input(
                    "chain", display_name="chain",
                    tooltip="接「H3 导演」的 chain 输出口。"),
                io.Combo.Input(
                    "out_codec", display_name="交付编码器",
                    options=OUT_CODEC_OPTIONS, default="h264",
                    tooltip="h264 = libx264（通用兼容性最好）；"
                            "av1 = SVT-AV1 10-bit（同 CRF 更小更高保真，"
                            "建议搭配 ffv1 段缓存）。"),
                io.Float.Input(
                    "crf", display_name="画质 CRF", default=10.0,
                    min=0.0, max=63.0, step=1.0,
                    tooltip="0=无损，越低画质越好/文件越大。"
                            "h264 范围 0–51，av1 范围 0–63。"),
                io.Int.Input(
                    "av1_preset", display_name="AV1 速度档（0-12）",
                    default=6, min=0, max=12, step=1, advanced=True,
                    tooltip="仅 out_codec=av1 时生效；0 最慢最省，12 最快。"),
                io.Int.Input(
                    "h264_gop", display_name="关键帧间隔（帧，0=默认）",
                    default=24, min=0, max=600, step=1, advanced=True,
                    tooltip="仅 out_codec=h264 时生效；默认 24 抗花屏。"),
                io.Boolean.Input(
                    "h264_bframes", display_name="允许 B 帧（关=抗花屏）",
                    default=False, advanced=True,
                    tooltip="仅 out_codec=h264 时生效；默认关闭避免预测花屏。"),
                io.Float.Input(
                    "stabilize", display_name="亮度稳定", default=0.0,
                    min=0.0, max=1.0, step=0.05, round=False, advanced=True,
                    tooltip="压平长链缓慢亮度漂移（不烧显卡，0.7–1.0 为有效区间）。"),
                io.Boolean.Input(
                    "build_timeline", display_name="生成时间线", default=True,
                    advanced=True,
                    tooltip="导出后生成时间线缩略图。"),
                io.Boolean.Input(
                    "export_segments", display_name="逐段导出 MP4", default=False,
                    advanced=True,
                    tooltip="把每段单独复制到 output/h3_seg_export/<时间戳>/。"),
                io.String.Input(
                    "filename_suffix", display_name="输出后缀（空=主成片）",
                    default="", multiline=False, optional=True, advanced=True,
                    tooltip="留空 = 写 <会话>.mp4（若已存在会先自动备份为 "
                            ".prev-时间戳.mp4）。填写如 av1 或 stab = 另存为 "
                            "<会话>.export-av1.mp4，不覆盖主成片，适合 A/B 对比。"),
                # ★ 新控件只能**追加在末尾**：前端按位置对齐 ``widgets_values``，
                #   插在中间会让所有已存工作流从那一格起整体错位 —— 旧存盘里
                #   build_timeline 的 true 会落进 lab_align（=满强度校正）、
                #   filename_suffix 掉进 export_segments、后缀整个丢失（直接覆盖主
                #   成片）。12-23 第一版插在 stabilize 之后，就是这套连锁。
                io.Float.Input(
                    "lab_align", display_name="LAB 色度对齐", default=0.0,
                    min=0.0, max=1.0, step=0.05, round=False, optional=True,
                    advanced=True,
                    tooltip="逐段把 CIELAB 的 a*/b* 色度向「上一段校正后的尾帧」对齐，"
                            "专治接缝两侧色温/色度跳变（只搬色度、不动亮度，可与"
                            "「亮度稳定」叠加：先稳像定全局，再按校正后的帧估色度）。"
                            "借鉴 ColorTransfer(mkl_lab, target_frame, 0.75)；默认 "
                            "0=关，零成本且逐字节不变，0.75 为社区推荐强度。不烧显卡，"
                            "只多解一遍盘上的段、只重跑拼接。"),
            ],
            outputs=[
                io.Video.Output("video", display_name="成片"),
                io.Image.Output("timeline", display_name="时间线"),
                io.String.Output("report", display_name="导出报告"),
                io.String.Output("output_path", display_name="成片路径"),
            ],
        )

    @classmethod
    def validate_inputs(cls, **kwargs):
        codec_raw = kwargs.get("out_codec")
        codec = str(codec_raw or "h264").strip().lower()
        if codec not in OUT_CODEC_ENCODERS:
            return "交付编码器只认 h264 / av1（当前 %r）。" % codec_raw
        crf = kwargs.get("crf")
        if crf is not None:
            try:
                crf_v = float(crf)
            except (TypeError, ValueError):
                return "画质 CRF 必须是数字。"
            crf_max = 63.0 if codec == "av1" else 51.0
            if not 0.0 <= crf_v <= crf_max:
                return "画质 CRF 必须在 0–%d 之间（当前 %s，编码器 %s）。" % (
                    int(crf_max), crf, codec)
        return True

    @classmethod
    def execute(cls, chain=None, out_codec="h264", crf=10.0, av1_preset=6,
                h264_gop=24, h264_bframes=False, stabilize=0.0,
                build_timeline=True, export_segments=False,
                filename_suffix="", lab_align=0.0) -> io.NodeOutput:
        if not isinstance(chain, dict) or not chain.get("segments") or not chain.get("dir"):
            raise ValueError("H3 成片导出：chain 为空或缺少 segments/dir，"
                             "请先接入「H3 导演」的 chain 输出。")

        # 惰性 import，避免与 nodes / director 循环依赖。
        from . import director as director_mod
        from . import video_io

        codec = director_mod._coerce_out_codec(out_codec)
        codec_name = OUT_CODEC_ENCODERS[codec]
        preset = director_mod._coerce_av1_preset(av1_preset)
        gop = director_mod._coerce_h264_gop(h264_gop)
        bframes = bool(h264_bframes)
        crf_v = float(10.0 if crf is None else crf)
        stab_v = float(0.0 if stabilize is None else stabilize)
        lab_v = float(0.0 if lab_align is None else lab_align)

        chain_dir = chain["dir"]
        sess_name = str(chain.get("session") or "")
        safe_suffix = _clean_suffix(filename_suffix)
        out_path = _resolve_export_path(chain_dir, sess_name, safe_suffix)

        lines = [
            "H3 成片导出报告",
            "会话   %s" % sess_name,
            "目录   %s" % chain_dir,
            "输出   %s" % out_path,
            "编码   %s (%s) · CRF %.0f · 稳像 %.2f · LAB 色度 %.2f" % (
                codec, codec_name, crf_v, stab_v, lab_v),
        ]
        if not safe_suffix:
            bak = director_mod._backup_joined_film(out_path)
            if bak:
                lines.append("保护   原成片已备份至 %s" % os.path.basename(bak))

        join_report = {}
        joined_path, _frames = video_io.join(
            director_mod._join_parts(chain), out_path,
            crf=crf_v, stabilize=stab_v, gop=gop, bframes=bframes,
            report=join_report, codec=codec_name, preset=preset,
            lab_align=lab_v)
        video_out = VideoFromFile(joined_path)
        log("H3Export: joined %d segments -> %s (%s, crf=%.0f)",
            len(chain["segments"]), joined_path, codec, crf_v)

        lines.extend(director_mod._seam_block(join_report.get("seams")))
        lines.extend(director_mod._audio_block(join_report.get("audio")))
        lines.extend(director_mod._seam_probe_block(join_report.get("seams")))
        lines.extend(director_mod._joined_length_block(
            join_plan.film_frame_count(
                chain["segments"], chain_dir,
                director_mod._join_tail_probe(chain)),
            join_report))

        if export_segments:
            export_dir = director_mod._export_segments(chain)
            if export_dir:
                lines.append("导出   %s" % export_dir)

        timeline_img = director_mod._placeholder_timeline()
        if build_timeline:
            try:
                timeline_img = director_mod._timeline_image(
                    chain_dir, chain["segments"],
                    thumb_width=160, gap=10,
                    show_status=True, show_duration=True)
            except Exception as exc:  # pragma: no cover
                log("H3Export: timeline preview failed (%s)", exc)

        return io.NodeOutput(video_out, timeline_img, "\n".join(lines), joined_path)


def register_with_extension(ext):
    """Return node classes for MarqueeDirectorExtension.get_node_list()."""
    return [H3ExportNode]
