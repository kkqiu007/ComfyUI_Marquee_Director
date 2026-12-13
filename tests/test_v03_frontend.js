// v0.1 · 前端状态轮询的回归断言（纯静态，不需要浏览器）。
//
// ★ 修掉的 bug：refreshRendered() 的「会话目录不存在」分支会清空
//   state.rendered / doneSet / state.done，但缺少序号守卫。并发请求时，
//   一次更早的请求（旧会话名）晚返回，就会把新会话刚同步好的进度抹成 0。
//
// 跑法：node tests/test_v03_frontend.js

const fs = require("fs");
const path = require("path");

const JS = path.join(__dirname, "..", "web", "js", "h3_director.js");
const src = fs.readFileSync(JS, "utf8");

let fails = [];
function check(cond, msg) {
  if (!cond) { fails.push(msg); console.log("  [FAIL] " + msg); }
}

// ---------------------------------------------------------------- ① 序号守卫
const fnStart = src.indexOf("async function refreshRendered(silent)");
check(fnStart >= 0, "找不到 refreshRendered()");
const fnEnd = src.indexOf("async function refreshStatus()", fnStart);
check(fnEnd > fnStart, "找不到 refreshRendered() 的结束位置");

const body = src.slice(fnStart, fnEnd);
const guards = (body.match(/req !== _sessionReqSeq/g) || []).length;
check(guards >= 3,
  "refreshRendered() 的序号守卫只有 " + guards + " 处（应为 3：无目录分支 / 正常分支 / catch）");

// 无目录分支必须在它修改共享状态之前就做守卫
//
// ★ 2026-12-06（第 22 轮）：这条断言以前找的是 `/会话目录不存在/` 这个**中文
//   正则字面量**。后端后来把判据换成 ASCII 的 error_code（`SESSION_NOT_FOUND`，
//   见 routes.SESSION_NOT_FOUND 与 h3_director.js:35 的注释：拿中文子串匹配，
//   后端改一个字就静默失效），前端也一起换了 —— 于是这条断言永远找不到目标，
//   一直红着。它没被发现，是因为 run_all.py 只收 `test_*.py`，这个 `.js` 不在里面。
//   现在按**当前契约**断言：分支靠 error_code 判，序号守卫仍在清空之前。
const noDirAt = body.indexOf("SESSION_NOT_FOUND");
check(noDirAt >= 0, "找不到「会话不存在」分支（应以 SESSION_NOT_FOUND 判，不靠中文措辞）");
check(body.indexOf("/会话目录不存在/") < 0,
  "又在拿中文提示匹配会话不存在 —— 后端改一个字就静默失效，必须用 error_code");
const clearAt = body.indexOf("state.rendered.clear()", noDirAt);
const guardAt = body.indexOf("req !== _sessionReqSeq", noDirAt);
check(clearAt > 0 && guardAt > 0 && guardAt < clearAt,
  "「会话不存在」分支的序号守卫必须位于 state.rendered.clear() 之前");

// ---------------------------------------------------------------- ② 定时器清理
const statusTimerAt = src.indexOf("_statusTimer = setInterval");
check(statusTimerAt >= 0, "找不到状态轮询定时器");
const cleanupAt = src.indexOf("clearInterval(_statusTimer)", statusTimerAt);
check(cleanupAt > 0, "状态轮询定时器没有清理路径（面板卸载后会一直轮询）");

// ---------------------------------------------------------------- ③ 版本水印
check(src.includes("v0.1.0 h3-director"),
  "前端水印不是 v0.1.0 h3-director（浏览器可能用了缓存）");
check(!src.includes("v23.0.0 seam-report-reseed"),
  "旧水印字符串还留在前端里");

console.log("FAIL:", fails.length ? fails : "无 —— 前端静态断言全部通过");
process.exit(fails.length ? 1 : 0);
