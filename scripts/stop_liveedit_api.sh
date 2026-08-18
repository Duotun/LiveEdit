#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PID_FILE="${PROJECT_ROOT}/.cache/liveedit-api/server.pid"

if [[ ! -s "${PID_FILE}" ]]; then
  echo "LiveEdit API is not running (PID file absent)"
  exit 0
fi

SERVER_PID="$(cat "${PID_FILE}")"
if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
  rm -f "${PID_FILE}"
  echo "LiveEdit API is not running (stale PID ${SERVER_PID})"
  exit 0
fi

COMMAND="$(ps -p "${SERVER_PID}" -o args= 2>/dev/null || true)"
if [[ "${COMMAND}" != *"uvicorn liveedit_api.app:app"* ]]; then
  echo "Refusing to stop PID ${SERVER_PID}: process is not the LiveEdit API" >&2
  exit 1
fi

kill "${SERVER_PID}"
for _ in $(seq 1 30); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    rm -f "${PID_FILE}"
    echo "LiveEdit API stopped"
    exit 0
  fi
  sleep 1
done

echo "LiveEdit API did not stop within 30 seconds" >&2
exit 1
