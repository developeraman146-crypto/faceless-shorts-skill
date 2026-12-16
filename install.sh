#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
    case "$v" in 3.10|3.11|3.12|3.13) PY="$c"; break;; esac
  fi
done
[ -n "$PY" ] || { echo "Need Python 3.10-3.13 (3.12 recommended). Install it, then re-run ./install.sh"; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "Need ffmpeg on PATH (macOS: brew install ffmpeg | Linux: sudo apt install ffmpeg)"; exit 1; }
"$PY" -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python scripts/doctor.py || true
.venv/bin/python scripts/demo.py
echo "Done. Demo: out/demo.mp4 — next: .venv/bin/python scripts/setup.py, then point your agent at SKILL.md"
