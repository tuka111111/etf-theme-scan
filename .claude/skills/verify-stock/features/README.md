# stock verification map

The maintained source for verifying stock's user-facing behavior. Read this index, then use the
matching feature file as the recipe. Helper: `.claude/skills/verify-stock/scripts/verify_stock.py`
(run from the repo root with `.venv/bin/python`).

## Baseline preconditions

- `verify_stock.py doctor` prints `DOCTOR: PASS`.
- Every run uses its own `out/step10_verify/<run_id>/work` as `--out`. Never `--out out`.
- Never pass `--send`, `--agent-ext`, `--notify`, `--debug-webhook` (real webhook + API key in `.env`).
- Step1–Step5 need the network; they are out of scope. Inputs come from the existing
  `out/step5_dashboard/dashboard.csv`, so the as-of date is whatever Step5 last produced.

## Driving conventions

- Run pipeline steps as `python -m pipeline.<step>` from the repo root (configs are read relative to cwd).
- Streamlit: start your own instance on a free port (8599+), never reuse 8501 (the user's).
- Drive Streamlit pages with the built-in browser; read text with `get_page_text`, not screenshots alone.

## Proof and skip reporting

- CLI proof: the command line, the log, the exit code, and the output file it wrote (in `evidence/`).
- Every proof includes `report.json` with `real_out_untouched: true`.
- Step10 proof includes the log line `reason=--send not specified`.
- A feature you could not reach: report the command tried and the unmet precondition. Do not report
  it as verified through another feature.

## Features

| file | feature |
|---|---|
| `step6-decision.md` | BUY/WATCH/AVOID decision from Step5 + config |
| `step7-log.md` | trade log rollup and manual trade append |
| `step10-daily.md` | daily summary, deviation, alerts.jsonl, ENTER_OK / NO_TRADE |
| `step10-dashboard.md` | read-only Streamlit dashboard of Step10 output |
