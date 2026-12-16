$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -q -r requirements.txt
.\.venv\Scripts\python scripts\doctor.py
.\.venv\Scripts\python scripts\demo.py
Write-Host "Done. Demo: out\demo.mp4 — next: .\.venv\Scripts\python scripts\setup.py, then point your agent at SKILL.md"
