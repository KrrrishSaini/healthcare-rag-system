#!/usr/bin/env bash
# Start the Healthcare RAG System
cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
fi
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: Python executable not found: $PYTHON_BIN"
  exit 1
fi

# Keep startup deterministic for local demos.
export GRADIO_ANALYTICS_ENABLED="${GRADIO_ANALYTICS_ENABLED:-False}"
export RAG_DEMO_MODE="${RAG_DEMO_MODE:-1}"
export RAG_FAST_MODE="${RAG_FAST_MODE:-1}"
export RAG_MAX_NEW_TOKENS="${RAG_MAX_NEW_TOKENS:-96}"

echo "Starting Healthcare RAG System..."
echo "Using Python: $PYTHON_BIN"
echo "Fast mode: ${RAG_FAST_MODE} | Max new tokens: ${RAG_MAX_NEW_TOKENS}"
echo "Open http://localhost:7860 in your browser"
echo ""
"$PYTHON_BIN" app.py
