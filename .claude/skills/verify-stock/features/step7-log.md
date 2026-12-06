# Step7 trade log

Step7 records, never re-decides. `step7_log` rolls `step7_trades/trade_actions_*.csv` up into
`step7_logs/` (daily summary + rollup). `step7_trade_append` appends one manual trade row
(ENTER/WATCH/SKIP/EXIT) to the day's `trade_actions_<date>.csv`.

## Sub-features

- `s7-rollup` `step7_log` writes daily summary and rollup json.
- `s7-append` `step7_trade_append` appends a row, keeping existing columns and order.

## How to get to it (user POV)

- Daily: `run_pipeline.sh` runs `python -m pipeline.step7_log --out ./out`.
- Manual trade: `python -m pipeline.step7_trade_append --out <dir> --theme XME --symbol AAPL --action ENTER`.

## Driving it with verify_stock.py

Preconditions:

- A `daily` run exists with its `work/` not yet cleaned up (e.g. `--run-id s7`).

- **Rollup.** After `daily --run-id s7`, `evidence/step7_log.log` exit 0 and `evidence/step7_logs/` has
  `schema_version: step7_daily_summary_v1` / `step7_rollup_v1` json.
- **Append.** `W=out/step10_verify/s7/work; head -1 $W/step7_trades/$(ls $W/step7_trades | tail -1)` to
  record the header, then
  `.venv/bin/python -m pipeline.step7_trade_append --out $W --theme SMH --symbol TEST --action WATCH --notes verify`.
  The day's csv in `$W/step7_trades/` gains exactly one row; its header is byte-identical to the recorded one.
- **Deviation hook.** Append `--action ENTER` for a symbol not in Step6 ENTER, rerun
  `.venv/bin/python -m pipeline.step10_daily_runner --out $W`: `$W/step10_daily/deviation_latest.json`
  lists `enter_not_in_enter_candidates` for it.

## Gotchas

- Never run `step7_trade_append` with `--out out`: it writes a real trade row.
- Step10 matches trades by the decision's `asof_date_utc`; an appended row dated today (JST) may not
  match a decision dated yesterday (UTC). Check the csv filename date.
