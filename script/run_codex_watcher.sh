#!/usr/bin/env bash
set -euo pipefail

# --- 追加 ---
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PROJECT_ROOT}/.." && pwd)"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WATCHER="$HOME/codex-watcher/codex_watcher.py"

if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif [ -x "${PROJECT_ROOT}/.venv/bin/python" ]; then
  PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

echo "[INFO] using python: ${PYTHON_BIN}"


PYTHON_BIN="${PYTHON_BIN:-python3}"

# --- pytest exit code 5 (no tests) を許容 ---
exec "$PYTHON_BIN" "$WATCHER" --config "$ROOT/codex.project.yaml" "$@" || {
  code=$?
  if [ "$code" -eq 5 ]; then
    echo "[WARN] pytest: no tests collected (exit 5) → treat as success"
    exit 0
  else
    exit $code
  fi
}