#!/usr/bin/env python3
"""verify-stock helper: run Step6 -> Step7(log) -> Step10 in an isolated out dir.

Never writes to the real out/ except under out/step10_verify/<run_id>/.
Never passes --send / --agent-ext / --notify, so no webhook or API call is made.

Subcommands:
  doctor                 read-only health check
  daily  [--run-id ID]   seed + run step6/7/10 twice + checks + evidence
  cleanup --run-id ID    delete <run>/work, keep <run>/evidence
  list                   list runs under out/step10_verify
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # <repo>/.claude/skills/verify-stock/scripts
VERIFY_ROOT = ROOT / "out" / "step10_verify"
PY = ROOT / ".venv" / "bin" / "python"

# Real files the run must never touch (fingerprinted before/after).
GUARDED_GLOBS = [
    "out/step5_dashboard/dashboard.csv",
    "out/step6_decision/decision_latest.json",
    "out/step6_decision/history/*.json",
    "out/step7_trades/*.csv",
    "out/step7_logs/*.json",
    "out/step10_daily/alerts.jsonl",
    "out/step10_daily/summary_latest.json",
    "out/step10_daily/deviation_latest.json",
    "config/*.yaml",
]


def _fingerprint() -> dict:
    fp = {}
    for pattern in GUARDED_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            st = p.stat()
            fp[str(p.relative_to(ROOT))] = f"{st.st_size}:{hashlib.sha1(p.read_bytes()).hexdigest()[:16]}"
    return fp


def _run(cmd: list, log_path: Path) -> int:
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    return proc.returncode


def _lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def cmd_doctor(_args) -> int:
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, ok, detail))

    check("venv python", PY.exists(), str(PY.relative_to(ROOT)))
    if PY.exists():
        r = subprocess.run([str(PY), "-c", "import pandas, yaml, streamlit; print(pandas.__version__)"],
                           cwd=ROOT, capture_output=True, text=True)
        check("imports pandas/yaml/streamlit", r.returncode == 0, (r.stdout or r.stderr).strip()[-200:])
    dash = ROOT / "out/step5_dashboard/dashboard.csv"
    check("step5 dashboard.csv", dash.exists(),
          dt.datetime.fromtimestamp(dash.stat().st_mtime).isoformat(timespec="minutes") if dash.exists() else "missing")
    for name in ("scoring.yaml", "rules.yaml", "step10_alerts.yaml"):
        check(f"config/{name}", (ROOT / "config" / name).exists())
    check("out/step7_trades has csv", any((ROOT / "out/step7_trades").glob("trade_actions_*.csv")))
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "pipeline", "config"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    check("git", True, f"HEAD={rev} pipeline/config dirty={'yes' if dirty else 'no'}")
    ok = all(c[1] for c in checks)
    for name, good, detail in checks:
        print(f"[{'ok' if good else 'NG'}] {name} {detail}")
    print("DOCTOR:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_daily(args) -> int:
    run_id = args.run_id or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = VERIFY_ROOT / run_id
    work = run_dir / "work"
    ev = run_dir / "evidence"
    if run_dir.exists():
        print(f"run dir exists: {run_dir}", file=sys.stderr)
        return 2
    ev.mkdir(parents=True)
    (work / "step5_dashboard").mkdir(parents=True)

    before = _fingerprint()

    # Seed: copies of the real inputs (read-only source).
    shutil.copy2(ROOT / "out/step5_dashboard/dashboard.csv", work / "step5_dashboard/dashboard.csv")
    shutil.copytree(ROOT / "out/step7_trades", work / "step7_trades")
    hist = ROOT / "out/step6_decision/history"
    if hist.exists():
        shutil.copytree(hist, work / "step6_decision/history")
    if args.seed_alerts:
        (work / "step10_daily").mkdir(parents=True)
        shutil.copy2(ROOT / "out/step10_daily/alerts.jsonl", work / "step10_daily/alerts.jsonl")

    py = str(PY)
    w = str(work)
    steps = [
        ("step6", [py, "-m", "pipeline.step6_decision", "--out", w,
                   "--dashboard", str(work / "step5_dashboard/dashboard.csv"), "--config-dir", "config"]),
        ("step7_log", [py, "-m", "pipeline.step7_log", "--out", w]),
        ("step10_run1", [py, "-m", "pipeline.step10_daily_runner", "--out", w]),
    ]
    rc = {}
    for name, cmd in steps:
        rc[name] = _run(cmd, ev / f"{name}.log")
        if rc[name] != 0:
            break
    alerts = work / "step10_daily/alerts.jsonl"
    lines_run1 = _lines(alerts)
    if all(v == 0 for v in rc.values()):
        rc["step10_run2"] = _run(steps[2][1], ev / "step10_run2.log")
    lines_run2 = _lines(alerts)

    after = _fingerprint()
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))

    decision = json.loads((work / "step6_decision/decision_latest.json").read_text()) \
        if (work / "step6_decision/decision_latest.json").exists() else {}
    summary = json.loads((work / "step10_daily/summary_latest.json").read_text()) \
        if (work / "step10_daily/summary_latest.json").exists() else {}
    picks = decision.get("picks", {}) if isinstance(decision.get("picks"), dict) else {}
    dec_enter = sorted({str(p.get("symbol", "")).upper() for p in picks.get("ENTER", []) or [] if isinstance(p, dict)})
    sum_enter = sorted(summary.get("decision_digest", {}).get("enter_symbols", []) or [])
    agent_verdict = summary.get("agent", {}).get("verdict")
    no_trade = summary.get("no_trade", {}).get("is_no_trade")

    checks = {
        "all_steps_exit_0": all(v == 0 for v in rc.values()) and "step10_run2" in rc,
        "real_out_untouched": not changed,
        "alerts_idempotent_on_rerun": lines_run1 > 0 and lines_run1 == lines_run2,
        "step10_enter_equals_step6_enter": dec_enter == sorted(s.upper() for s in sum_enter),
        "no_trade_matches_verdict": (no_trade is True) == (agent_verdict == "NO_TRADE"),
        "two_way_verdict": agent_verdict in ("ENTER_OK", "NO_TRADE"),
        "enter_ok_has_enter": agent_verdict != "ENTER_OK" or len(dec_enter) > 0,
    }
    report = {
        "run_id": run_id,
        "git_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                   capture_output=True, text=True).stdout.strip(),
        "exit_codes": rc,
        "asof_date_utc": summary.get("asof_date_utc"),
        "decision_counts": {k: len(v or []) for k, v in picks.items()},
        "decision_enter": dec_enter,
        "step10_enter": sum_enter,
        "agent_verdict": agent_verdict,
        "no_trade": summary.get("no_trade"),
        "alerts_lines": {"run1": lines_run1, "run2": lines_run2},
        "real_out_changed": changed,
        "checks": checks,
        "result": "PASS" if all(checks.values()) else "FAIL",
    }
    for rel in ("step6_decision/decision_latest.json", "step7_logs", "step10_daily/summary_latest.json",
                "step10_daily/deviation_latest.json", "step10_daily/alerts.jsonl",
                "step10_daily/watchlist_enter_latest.txt"):
        src = work / rel
        if src.is_dir():
            shutil.copytree(src, ev / src.name, dirs_exist_ok=True)
        elif src.exists():
            shutil.copy2(src, ev / src.name)
    (ev / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"EVIDENCE: {ev.relative_to(ROOT)}")
    return 0 if report["result"] == "PASS" else 1


def cmd_cleanup(args) -> int:
    run_dir = VERIFY_ROOT / args.run_id
    work = run_dir / "work"
    if work.exists():
        shutil.rmtree(work)
        print(f"removed {work.relative_to(ROOT)}")
    ev = run_dir / "evidence"
    print(f"evidence kept: {ev.relative_to(ROOT)} exists={ev.exists()}")
    return 0 if ev.exists() else 1


def cmd_list(_args) -> int:
    for d in sorted(VERIFY_ROOT.glob("*")):
        rep = d / "evidence/report.json"
        res = json.loads(rep.read_text()).get("result") if rep.exists() else "-"
        print(f"{d.name}\t{res}\twork={'yes' if (d / 'work').exists() else 'no'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    d = sub.add_parser("daily")
    d.add_argument("--run-id", default="")
    d.add_argument("--seed-alerts", action="store_true",
                   help="start from a copy of the real alerts.jsonl (tests dedup against history)")
    c = sub.add_parser("cleanup")
    c.add_argument("--run-id", required=True)
    sub.add_parser("list")
    args = ap.parse_args()
    return {"doctor": cmd_doctor, "daily": cmd_daily, "cleanup": cmd_cleanup, "list": cmd_list}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
