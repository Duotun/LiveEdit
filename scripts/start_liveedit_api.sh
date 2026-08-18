#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

source "${PROJECT_ROOT}/scripts/liveedit_env.sh"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export LIVEEDIT_LOCAL_ATTN_SIZE="${LIVEEDIT_LOCAL_ATTN_SIZE:-9}"
export LIVEEDIT_SINK_SIZE="${LIVEEDIT_SINK_SIZE:-3}"
export LIVEEDIT_API_TMPDIR="${LIVEEDIT_API_TMPDIR:-${PROJECT_ROOT}/.cache/liveedit-api/requests}"
export LIVEEDIT_FFMPEG_BIN="${LIVEEDIT_FFMPEG_BIN:-${PROJECT_ROOT}/.cache/tools/ffmpeg/ffmpeg}"
export LIVEEDIT_FFPROBE_BIN="${LIVEEDIT_FFPROBE_BIN:-${PROJECT_ROOT}/.cache/tools/ffmpeg/ffprobe}"

PID_FILE="${PROJECT_ROOT}/.cache/liveedit-api/server.pid"
LOG_FILE="${PROJECT_ROOT}/logs/liveedit-api.log"
mkdir -p "$(dirname "${PID_FILE}")" "$(dirname "${LOG_FILE}")" "${LIVEEDIT_API_TMPDIR}"

if [[ ! -x "${LIVEEDIT_FFMPEG_BIN}" || ! -x "${LIVEEDIT_FFPROBE_BIN}" ]]; then
  echo "ffmpeg/ffprobe not found under ${PROJECT_ROOT}/.cache/tools/ffmpeg" >&2
  exit 1
fi

if [[ -s "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "LiveEdit API is already running with PID ${OLD_PID}"
    exit 0
  fi
fi

nohup python -m uvicorn liveedit_api.app:app \
  --host 0.0.0.0 \
  --port 8005 \
  --workers 1 \
  >"${LOG_FILE}" 2>&1 &

SERVER_PID=$!
printf '%s\n' "${SERVER_PID}" >"${PID_FILE}"
echo "LiveEdit API starting with PID ${SERVER_PID}; log: ${LOG_FILE}"
