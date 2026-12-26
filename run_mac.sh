#!/bin/bash
# IEM Flagship Matcher & PEQ Studio — runner for macOS. No Xcode needed.
# Uses a real Python 3.11+ if present; otherwise downloads `uv` (small
# standalone tool) which fetches its own Python 3.12 — never touches the
# /usr/bin/python3 stub that triggers the Xcode Command Line Tools dialog.
set -e
cd "$(dirname "$0")"

PY=""
for cand in /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 \
            /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3 \
            /usr/local/bin/python3.13 /usr/local/bin/python3.12 \
            /usr/local/bin/python3.11 /usr/local/bin/python3 \
            "$HOME/.local/bin/python3.12"; do
  if [ -x "$cand" ] && "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    PY="$cand"; break
  fi
done

# Remove a broken .venv left by an earlier failed attempt.
if [ -d ".venv" ] && ! .venv/bin/python -c 'import sys' 2>/dev/null; then
  echo "Removing broken .venv from earlier attempt..."
  rm -rf .venv
fi

if [ -n "$PY" ]; then
  echo "Using Python: $PY ($("$PY" --version 2>&1))"
  if [ ! -d ".venv" ]; then
    echo "Creating virtual environment (.venv)..."
    "$PY" -m venv .venv
  fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  if ! python -c "import PySide6, pyqtgraph, numpy, scipy, requests" 2>/dev/null; then
    echo "Installing dependencies (first run only)..."
    pip install --upgrade pip
    pip install -r requirements.txt
  fi
  exec python main.py
fi

echo "No standalone Python found — bootstrapping with uv (no Xcode needed)..."
UV=""
for cand in "$(command -v uv 2>/dev/null || true)" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
  if [ -n "$cand" ] && [ -x "$cand" ]; then UV="$cand"; break; fi
done
if [ -z "$UV" ]; then
  echo "Downloading uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi
echo "Using uv: $UV"
if [ ! -d ".venv" ]; then
  "$UV" venv --python 3.12 .venv
fi
if ! .venv/bin/python -c "import PySide6, pyqtgraph, numpy, scipy, requests" 2>/dev/null; then
  echo "Installing dependencies (first run only)..."
  "$UV" pip install --python .venv/bin/python -r requirements.txt
fi
exec .venv/bin/python main.py
