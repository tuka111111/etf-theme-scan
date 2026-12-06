## AI SAFETY BOUNDARY (Pipeline)

This directory is **the only area** where Codex is allowed to add or modify code.

Rules:
- Codex MAY create new files under `pipeline/`
- Codex MAY import from `theme_scan_core.py`
- Codex MUST NOT modify `theme_scan_core.py`
- Codex MUST treat all outputs as append-only artifacts

If a change outside this directory seems necessary:
→ STOP and report the reason instead of editing.

## Pipeline Documents

- [シーケンス図](docs/sequence.md)
- [状態遷移図](docs/state-transition.md)
- [設計書](docs/design.md)
- [変数一覧](docs/variables.md)
- [用語集](docs/glossary.md)

These documents describe the Step6-Step10 operating boundary. Step6 is the only decision source; Step7 and later steps only log, validate, summarize, alert, or display.
