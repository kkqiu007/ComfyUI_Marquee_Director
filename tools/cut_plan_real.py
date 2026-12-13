# -*- coding: utf-8 -*-
"""把新写的 engine.cut_plan_match 直接喂真实成片的逐帧 MAD，看它是否与人工
逐帧看片 + cut_match.py 的结论一致（这一步是"从真实输出验证代码设计"）。"""
import ast, csv, io, json, math, os, sys

PROJ = r"D:/ComfyUI_windows_portable/ComfyUI/custom_nodes/ComfyUI_Marquee_Director"
RUN = (r"D:/ComfyUI_windows_portable/ComfyUI/output/h3_continuous/"
       "曹贼的性价比_影视级运镜_连续衔接版/PROJECT_NAME_FIX3")
DEFS = ("_percentile", "_shot_boundaries", "cut_plan_match", "cut_plan_note",
        "cut_plan_clean")
CONSTS = ("FPS", "CUT_MAD_BASE_FLOOR", "CUT_MAD_BODY_MULT", "CUT_MAD_UNSCRIPTED_MULT",
          "CUT_PLAN_TOLERANCE_S", "CUT_PLAN_LATE_S")
path = os.path.join(PROJ, "marquee_director", "engine.py")
tree = ast.parse(io.open(path, encoding="utf-8").read(), filename=path)
ns = {c: None for c in CONSTS}
ns["math"] = math
picked = [n for n in tree.body
          if (isinstance(n, ast.FunctionDef) and n.name in DEFS)
          or (isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id in ns for t in n.targets))]
exec(compile(ast.fix_missing_locations(ast.Module(body=picked, type_ignores=[])),
             path, "exec"), ns)

man = json.load(io.open(os.path.join(RUN, "manifest.json"), encoding="utf-8"))
by_idx = {r["index"]: r for r in man["segments"]}
here = os.path.dirname(os.path.abspath(__file__))
for idx in (0, 1, 2, 3, 4):
    rec = by_idx[idx]
    rows = list(csv.DictReader(io.open(os.path.join(
        here, "real_seg%02d" % (idx + 1), "per_frame.csv"), encoding="utf-8-sig")))
    mad = [float(r["previous_frame_mad"]) for r in rows]
    # ★ manifest 的 `handoff` 是**出向**的（本段交给下一段重演的帧数，seg_05 是 0）。
    #   cut_plan_match 要的 `replay_frames` 是**入向**窗（本段开头被钉住的那几十帧），
    #   等于**上一段**的 handoff；第一段没有入向窗。原先写死 39，seg_01 就被扣了一个
    #   根本不存在的 1.625s 头 —— 那段首真要有一刀会被当成"重演"而不去对剧本。
    head = int(by_idx[idx - 1].get("handoff") or 0) if idx else 0
    m = ns["cut_plan_match"](rec.get("prompt", ""),
                             {"fps": 24.0, "replay_frames": head, "frame_mad": mad})
    print("\n======== seg_%02d  %d 帧  基线 p90 %.2f 门槛 %.2f 尖峰 %d 处" % (
        idx + 1, len(mad), m["base"], m["threshold"], m["peaks"]))
    print("   落地:", ", ".join("S%s@%.3f→f%d(%+.3fs)" % (
        "/".join(str(n) for n in e["shots"]), e["at"], e["frame"], e["offset"])
        for e in m["realized"]) or "无")
    print("   迟到:", ", ".join("S%s@%.3f→f%d(%+.3fs)" % (
        "/".join(str(n) for n in e["shots"]), e["at"], e["frame"], e["offset"])
        for e in m["late"]) or "无")
    print("   没切:", ", ".join("S%s@%.3f(局部最大 MAD %.1f)" % (
        "/".join(str(n) for n in e["shots"]), e["at"], e["local_mad"])
        for e in m["missed"]) or "无")
    print("   剧本外:", ", ".join("f%d@%.3fs MAD %.1f" % (
        e["frame"], e["at"], e["mad"]) for e in m["unscripted"]) or "无")
    print("   回放窗内:", ", ".join("S%s@%.3f" % (
        "/".join(str(n) for n in e["shots"]), e["at"]) for e in m["in_window"]) or "无")
    print("   段外    :", ", ".join("S%s@%.3f" % (
        "/".join(str(n) for n in e["shots"]), e["at"])
        for e in m.get("out_of_range") or []) or "无")
    print("   LOG:", ns["cut_plan_note"](m))
