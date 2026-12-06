# Step10 dashboard

Read-only Streamlit page over `step10_daily/`: shows `## ENTER候補: N件` with the ENTER table, or
`## 今日は何もしない日です` on NO TRADE, the agent verdict, `逸脱: OK/...`, and an alerts tail.
The unified app (`app/main.py`, via `run_streamlit.sh` on 8501) has the same daily view.

## Sub-features

- `dash-enter` ENTER day: `ENTER候補: N件` and `## ENTER Candidates` table.
- `dash-notrade` NO TRADE day: `今日は何もしない日です`.
- `dash-alerts` `## Alerts (tail)` lists alerts.jsonl rows.

## How to get to it (user POV)

- `./run_streamlit.sh` then http://localhost:8501 (unified app, "Out directory" input in the page).
- `streamlit run pipeline/step10_dashboard.py -- --out out` (sidebar "Out directory").

## Driving it with the built-in browser

Preconditions:

- A `daily` run with `work/` still present, e.g. `--run-id dash`.
- Port 8599 free: `lsof -iTCP:8599 -sTCP:LISTEN` prints nothing.

- **Start.** `.venv/bin/python -m streamlit run pipeline/step10_dashboard.py --server.port 8599 --server.headless true -- --out out/step10_verify/dash/work > out/step10_verify/dash/evidence/streamlit.log 2>&1 & echo $! > out/step10_verify/dash/streamlit.pid`
- **Ready.** `curl -s localhost:8599/_stcore/health` prints `ok` (retry for ~15s).
- **Read.** Open http://localhost:8599 in the built-in browser; `get_page_text` contains
  `ENTER候補: <report.json decision_counts.ENTER>件` and each symbol in `report.json.decision_enter`
  (or `今日は何もしない日です` when the verdict is NO_TRADE). Save the text to `evidence/dashboard.txt`.
- **Stop.** `kill $(cat out/step10_verify/dash/streamlit.pid)`; then run `verify_stock.py cleanup --run-id dash`.

## Gotchas

- Start Streamlit before `cleanup`: it reads `work/`, which cleanup deletes.
- Never `pkill -f streamlit`: the user's own dashboard on 8501 would die.
- First page load shows a spinner; read after `## ` headings appear.
