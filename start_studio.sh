#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export PYTHONUTF8=1
export MATRIX_STUDIO_PORT="${MATRIX_STUDIO_PORT:-7865}"
PORT="$MATRIX_STUDIO_PORT"
echo "============================================================"
echo "  Matrix Studio - Visual LLM Architecture & Weight Studio"
echo "  URL: http://127.0.0.1:${PORT}"
echo "  Press Ctrl+C to stop."
echo "============================================================"
(
  sleep 2
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true
  elif command -v open >/dev/null 2>&1; then
    open "http://127.0.0.1:${PORT}" >/dev/null 2>&1 || true
  fi
) &
exec python3 -u app.py
