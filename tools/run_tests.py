# -*- coding: utf-8 -*-
"""统一零依赖回归测试入口：支持 ``--fast``（默认）、``--all`` 与 ``--js-check``。"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parent.parent

FAST_TESTS = [
    "tests/test_api_contract.py",
    "tests/test_frontend_contract.py",
    "tests/test_routes_cache.py",
    "tests/test_version_contract.py",
    "tests/test_p0_design.py",
    "tests/test_p0_sigma_and_lab.py",
    "tests/test_v39_doc_paths.py",
    "tests/test_v44_sparse_config.py",
    "tests/test_workflow_wiring.py",
    "tests/test_v70_v49_compat.py",
    "tests/test_v71_seam_release_audio_qc.py",
    "tests/test_v77_live_audit_optimizations.py",
    "tests/test_v78_v50_h3_fusion.py",
    "tests/test_v79_consolidation_and_m3_ui.py",
    "tests/test_v80_streamline_perf_workflow.py",
    "tests/test_v81_quality_fidelity.py",
    "tests/test_v82_seam_handoff_redesign.py",
    "tests/test_v83_audit_optimizations.py",
    "tests/test_v84_selflift_upscaler.py",
    "tests/test_segment_key_golden.py",
]


def _find_node() -> str | None:
    candidate = COMFY_ROOT / ".venv" / "Lib" / "site-packages" / "comfy_agent_node" / "_bin" / "node.exe"
    if candidate.is_file():
        return str(candidate)
    return shutil.which("node")


def _run_js_check() -> int:
    node = _find_node()
    if not node:
        print("[js-check] 未找到 node.exe，跳过前端语法校验")
        return 0
    files = sorted((ROOT / "web" / "js").rglob("*.js"))
    t0 = time.perf_counter()
    failed = []
    for path in files:
        res = subprocess.run([node, "--check", str(path)], cwd=str(ROOT), capture_output=True, text=True)
        if res.returncode != 0:
            failed.append((path.relative_to(ROOT), (res.stderr or res.stdout).strip()))
    dt = time.perf_counter() - t0
    if failed:
        for rel, msg in failed:
            print(f"[FAIL] {rel}: {msg}")
        return 1
    print(f"[OK] js-check: {len(files)} 个 JS 文件语法通过 ({dt:.2f}s)")
    return 0


def _test_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [str(COMFY_ROOT), str(ROOT)]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env.setdefault("PYTHONUTF8", "1")
    return env


def _discover_tests(run_all: bool) -> list[str]:
    if run_all:
        return [
            str(p.relative_to(ROOT)).replace("\\", "/")
            for p in sorted((ROOT / "tests").glob("test_*.py"))
        ]
    return [t for t in FAST_TESTS if (ROOT / t).is_file()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ComfyUI_Marquee_Director 回归测试入口")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fast", action="store_true", help="运行核心契约与近期回归（默认）")
    group.add_argument("--all", action="store_true", help="运行全部 tests/test_*.py")
    parser.add_argument("--js-check", action="store_true", help="同时用 node --check 校验 web/js/**/*.js")
    parser.add_argument("--timeout", type=int, default=120, help="单个测试超时秒数")
    args = parser.parse_args(argv)

    env = _test_env()
    overall_rc = 0
    if args.js_check:
        if _run_js_check() != 0:
            overall_rc = 1

    tests = _discover_tests(run_all=args.all)
    passed: list[tuple[str, float]] = []
    failed: list[tuple[str, float, str]] = []
    t_all = time.perf_counter()

    for rel in tests:
        t0 = time.perf_counter()
        try:
            res = subprocess.run(
                [sys.executable, rel],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout,
            )
            dt = time.perf_counter() - t0
            if res.returncode == 0:
                passed.append((rel, dt))
                print(f"[PASS] {rel} ({dt:.2f}s)")
            else:
                tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-8:]
                failed.append((rel, dt, "\n".join(tail)))
                print(f"[FAIL] {rel} ({dt:.2f}s, exit {res.returncode})")
        except subprocess.TimeoutExpired:
            dt = time.perf_counter() - t0
            failed.append((rel, dt, f"timeout after {args.timeout}s"))
            print(f"[TIMEOUT] {rel} ({dt:.2f}s)")

    total_dt = time.perf_counter() - t_all
    print(f"\n=== 汇总: {len(passed)} 通过 / {len(failed)} 失败 / 共 {len(tests)} 个（{total_dt:.2f}s） ===")
    if failed:
        for rel, dt, tail in failed:
            print(f"\n--- {rel} ({dt:.2f}s) ---\n{tail}")
        overall_rc = 1
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
