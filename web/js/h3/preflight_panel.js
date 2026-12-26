/* Zero-side-effect preflight diagnostics helper for ComfyUI_Marquee_Director. */
import { H3D_PF_LABEL } from "./constants.js";

/** 取体检报告。走 ComfyUI 的 api.fetchApi（同源、带正确 base），没有就用 fetch。 */
export function fetchPreflight(api, force) {
  const route = "/h3/preflight" + (force ? "?refresh=1" : "");
  if (api && typeof api.fetchApi === "function") {
    return api.fetchApi(route).then((r) => r.json());
  }
  return fetch("/api" + route).then((r) => r.json());
}

/** 「诊断」版块：调用 /h3/preflight 只读体检接口。 */
export function createPreflightPanel(node, state, deps) {
  const { getApi, h, sectionHead, collapsible } = deps;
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
      const data = await fetchPreflight(getApi(), !!force);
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
  refresh(false);
  return {
    sec, badge: head.badge,
    render: () => paint(report),
    refresh: () => refresh(true),
  };
}
