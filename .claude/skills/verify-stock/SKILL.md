---
name: verify-stock
description: Prove stock's daily pipeline (Step6 decision -> Step7 log -> Step10 summary/alerts) and the Step10 Streamlit dashboard actually work, by running them against an isolated copy of out/ and capturing evidence. Use after any change to pipeline/step6_*, step7_*, step10_*, config/*.yaml, or app/, before claiming a change works.
---

# verify-stock

Surface: a CLI batch pipeline (`python -m pipeline.<step> --out <dir>`), run daily by
`run_pipeline.sh` (launchd). Secondary surface: Streamlit dashboards (`pipeline/step10_dashboard.py`,
`app/main.py`). Step1–Step5 pull prices from the network; verification starts from the existing
`out/step5_dashboard/dashboard.csv` and covers Step6 onward, which is offline.

## Hard rules (from AGENTS.md)

- Never run steps with `--out out` (the real dir). Real `out/` is append-only history; a verification
  run there adds rows to `alerts.jsonl`, `step6_decision/history/`, etc. that can't be taken back.
- Never pass `--send`, `--agent-ext`, `--notify`, or `--debug-webhook` to step10: `.env` has a real
  Discord webhook and OpenAI key, so these post to real channels / spend money.
- Don't run `run_pipeline.sh` or `script/job_*.sh` to verify: they write to real `out/` and send.
- Only one isolated run dir per run id; two runs never share a `work/` dir.

## Launch

No server. "Launch" = seed an isolated out dir from read-only copies of the real inputs:

- `out/step5_dashboard/dashboard.csv` (Step6 input)
- `out/step7_trades/` (Step7/Step10 input)
- `out/step6_decision/history/` (Step6 14-day rollup)
- optionally `out/step10_daily/alerts.jsonl` (`--seed-alerts`, to test dedup against real history)

into `out/step10_verify/<run_id>/work/`. The helper does this as part of `daily`.

## Doctor

Read-only; run first and whenever something looks off:

```bash
.venv/bin/python .claude/skills/verify-stock/scripts/verify_stock.py doctor
```

Checks venv, imports (pandas/yaml/streamlit), Step5 dashboard present (prints its mtime: if it's old,
the decision you verify is for that old as-of date), config yamls, trade CSVs, and git HEAD/dirty state.
Ends `DOCTOR: PASS` or `DOCTOR: FAIL`.

## Drive

```bash
.venv/bin/python .claude/skills/verify-stock/scripts/verify_stock.py daily [--run-id ID] [--seed-alerts]
```

Runs from the repo root, in order, all with `--out out/step10_verify/<ID>/work`:

1. `python -m pipeline.step6_decision --out W --dashboard W/step5_dashboard/dashboard.csv --config-dir config`
2. `python -m pipeline.step7_log --out W`
3. `python -m pipeline.step10_daily_runner --out W` (run 1)
4. same step10 command again (run 2, idempotency)

Exit code 0 only if every check in `report.json` passes. Checks:

| check | proves |
|---|---|
| `all_steps_exit_0` | every step ran |
| `real_out_untouched` | sha1 of guarded real files (decision_latest, history, trades, step7_logs, alerts.jsonl, summary/deviation_latest, config) identical before/after |
| `alerts_idempotent_on_rerun` | alerts.jsonl line count same after 2nd step10 run (event_id dedup) |
| `step10_enter_equals_step6_enter` | Step10 did not add/drop ENTER symbols vs Step6 (no WATCH -> ENTER promotion) |
| `two_way_verdict` | agent verdict is exactly `ENTER_OK` or `NO_TRADE` |
| `no_trade_matches_verdict`, `enter_ok_has_enter` | NO TRADE flag agrees with the verdict; ENTER_OK never with 0 ENTER |

To verify a specific change, also diff the new evidence against a run on the base commit. Use a
`git worktree` of the base commit and run the same helper there; never `git stash` the user's
uncommitted work.

Other features and how to drive them: `features/README.md`.

## Evidence

`out/step10_verify/<run_id>/evidence/` (gitignored with the rest of `out/`):
`report.json` (checks + exit codes + ENTER lists + alert line counts), one log per step
(`step6.log`, `step7_log.log`, `step10_run1.log`, `step10_run2.log`, each starts with the exact command),
and copies of `decision_latest.json`, `summary_latest.json`, `deviation_latest.json`, `alerts.jsonl`,
`watchlist_enter_latest.txt`, `step7_logs/`. Quote `report.json` and the relevant log lines when
claiming a change works; a green exit code alone is not proof. In step10 logs, confirm the line
`step10 alerts send: args.send=False ... reason=--send not specified`.

## Cleanup

```bash
.venv/bin/python .claude/skills/verify-stock/scripts/verify_stock.py cleanup --run-id ID
.venv/bin/python .claude/skills/verify-stock/scripts/verify_stock.py list
```

Deletes only `<run>/work/`; `evidence/` stays. For Streamlit, kill only the PID you started
(see `features/step10-dashboard.md`), never `pkill streamlit` — the user's own instance on 8501 may be running.

## Helpers

- `scripts/verify_stock.py` — `doctor | daily | cleanup | list`, shown above. Run with the repo's
  `.venv/bin/python` from the repo root.
