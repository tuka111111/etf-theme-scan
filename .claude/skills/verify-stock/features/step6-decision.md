# Step6 decision

Step6 is the only step that decides ENTER / WATCH / AVOID. From `step5_dashboard/dashboard.csv` and
`config/scoring.yaml` + `config/rules.yaml` it writes `step6_decision/decision_latest.json` (plus dated
json/md/csv and `history/`). Same inputs must give the same picks.

## Sub-features

- `s6-picks` ENTER/WATCH/AVOID lists with thresholds and rules recorded in the payload.
- `s6-deterministic` re-running on the same inputs gives the same picks and `rules_hash`.
- `s6-rollup` `rollup_14d.json` from `history/`.

## How to get to it (user POV)

- Daily: `run_pipeline.sh` (launchd) runs `python -m pipeline.step6_decision --out ./out`.
- Manual: `python -m pipeline.step6_decision --out <dir> --dashboard <csv> --config-dir config`.

## Driving it with verify_stock.py

Preconditions:

- `doctor` passes; `out/step5_dashboard/dashboard.csv` exists.

- **Run.** `.venv/bin/python .claude/skills/verify-stock/scripts/verify_stock.py daily --run-id s6-a`.
  `evidence/step6.log` ends with `decision rows=... risk_mode=... written=...`, exit 0.
- **Picks.** Read `evidence/decision_latest.json`: `picks.ENTER/WATCH/AVOID`, `thresholds`, `rules_hash`.
  `report.json.decision_counts` matches.
- **Determinism.** Run again with `--run-id s6-b` and compare:
  `diff <(jq -S '{picks,thresholds,rules_hash}' out/step10_verify/s6-a/evidence/decision_latest.json) <(jq -S '{picks,thresholds,rules_hash}' out/step10_verify/s6-b/evidence/decision_latest.json)` prints nothing.
- **Config change.** To prove a scoring/rules change, run once on the base commit (git worktree) and
  once on the change with the same dashboard.csv, and diff `picks`.

## Gotchas

- `generated_at_utc` differs every run; compare `picks`/`thresholds`/`rules_hash`, not the whole file.
- `--dashboard` defaults to the real `./out/step5_dashboard/dashboard.csv`; the helper passes the
  copied one explicitly. If you run step6 by hand, pass it too.
- Editing `config/*.yaml` to test is a real config change (Step9 territory). Use a worktree, not the main checkout.
