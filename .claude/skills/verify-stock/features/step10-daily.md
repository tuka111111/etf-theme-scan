# Step10 daily summary and alerts

Step10 reads `decision_latest.json` and trade csvs and writes `step10_daily/summary_<date>.json`,
`deviation_<date>.json`, their `_latest` copies, `watchlist_enter_*.txt`, and appends events to
`alerts.jsonl`. The agent verdict is exactly `ENTER_OK` or `NO_TRADE`; alerts are idempotent by event_id.

## Sub-features

- `s10-summary` summary with ENTER candidates equal to Step6 ENTER.
- `s10-verdict` two-way verdict; `no_trade.is_no_trade` agrees with it.
- `s10-idempotent` rerun on the same day adds no alert lines.
- `s10-deviation` trades that contradict the decision show up in deviation json.
- `s10-send` webhook send (NOT verified here: real Discord; only the gate log line is checked).

## How to get to it (user POV)

- Daily: `run_pipeline.sh` runs `python -m pipeline.step10_daily_runner --out ./out --send --agent-ext`.
- Read-only: the Step10 dashboard (`step10-dashboard.md`).

## Driving it with verify_stock.py

Preconditions:

- `doctor` passes.

- **Fresh run.** `.venv/bin/python .claude/skills/verify-stock/scripts/verify_stock.py daily --run-id s10`.
  Exit 0, `evidence/report.json` `result: PASS`, `alerts_lines.run1 == run2 > 0`.
- **Against real history.** Add `--seed-alerts`: starts from a copy of the real `alerts.jsonl`.
  `run1 == run2`; if Step10 already ran for that as-of date, both equal the real file's line count.
- **Verdict.** `jq '.agent.verdict, .no_trade' evidence/summary_latest.json` gives `ENTER_OK` with
  `is_no_trade:false`, or `NO_TRADE` with `is_no_trade:true`.
- **No send.** `grep "alerts send" evidence/step10_run1.log` shows `send_enabled=False reason=--send not specified`.

## Gotchas

- `.env` has a live webhook and OpenAI key; `--send` / `--agent-ext` would post and bill for real.
- A run whose as-of date already exists in seeded alerts adds 0 lines on run 1 too; that's dedup, not failure.
- `summary_latest.json` is overwritten every run (allowed: `*_latest`); dated files are not compared across runs.
