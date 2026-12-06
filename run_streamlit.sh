#!/usr/bin/env bash

# Launch unified Streamlit app in background with simple logging.
# Usage: ./run_streamlit.sh [port]
# Default port: 8501

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${ROOT_DIR}/out/logs"
APP_MAIN="${ROOT_DIR}/app/main.py"

mkdir -p "${LOG_DIR}"

CMD="${1:-start}"
PORT="${2:-8501}"
PID_FILE="${LOG_DIR}/streamlit_${PORT}.pid"
LOG_FILE="${LOG_DIR}/streamlit_${PORT}.log"

# Use local venv under stock/.venv if present; else system python
if [ -x "${ROOT_DIR}/.venv/bin/python" ]; then
  PY="${ROOT_DIR}/.venv/bin/python"
else
  PY="python"
fi

stop_proc() {
  local pid_file="$1"
  if [ -f "${pid_file}" ]; then
    pid=$(cat "${pid_file}")
    if kill -0 "${pid}" 2>/dev/null; then
      echo "Stopping existing streamlit (PID ${pid})"
      kill "${pid}" || true
    fi
    rm -f "${pid_file}"
  fi
}

if [ "${CMD}" = "--stop" ] || [ "${CMD}" = "stop" ]; then
  stop_proc "${PID_FILE}"
  echo "Stopped streamlit on port ${PORT}"
  exit 0
fi

# stop any existing instance on this port before starting
stop_proc "${PID_FILE}"

echo "Starting unified app on port ${PORT} (log: ${LOG_FILE})"
nohup "${PY}" -m streamlit run "${APP_MAIN}" --server.port "${PORT}" --server.headless true \
  > "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "PID $(cat "${PID_FILE}")"
echo "To stop: ./run_streamlit.sh --stop ${PORT}"
