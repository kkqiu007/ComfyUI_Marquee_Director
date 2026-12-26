/* Zero-side-effect director pack (.h3pack.zip) import/export helpers. */
import { H3_FILE_WIDGET_NAMES } from "./constants.js";

/** LoadImage 类节点上「装图片文件名」的那个 widget —— 只认 H3_FILE_WIDGET_NAMES。 */
export function h3LoadImageWidget(node) {
  const ws = (node && node.widgets) || [];
  for (const name of H3_FILE_WIDGET_NAMES) {
    const w = ws.find((x) => x && x.name === name);
    if (w) return w;
  }
  return null;
}

export function createPackIo(deps) {
  const { getApp, getApi, findNodeByClass, findParser, readStr, getPackText, upstream } = deps;

  function h3PackToast(severity, summary, detail) {
    const app = getApp();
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
    console.warn("[H3 Director][pack] " + summary + (detail ? " — " + detail : ""));
  }

  function h3DirectorNode() {
    return findNodeByClass("H3Director");
  }

  function h3PackRefSlots(director) {
    const app = getApp();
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

  function h3WritePackRefs(slots) {
    const app = getApp();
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

  async function h3ExportPack() {
    const api = getApi();
    const script = getPackText();
    if (!script || !script.trim()) {
      h3PackToast("warn", "导出失败：读不到 PACK 原文",
        "上游 H3PromptPackParser 的 pack_text 口没接文本框，或文本框为空。");
      return;
    }
    const parser = findParser();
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

  function h3ImportPack() {
    const api = getApi();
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

  return { h3PackToast, h3DirectorNode, h3LoadImageWidget, h3PackRefSlots, h3WritePackRefs, h3ExportPack, h3ImportPack };
}
