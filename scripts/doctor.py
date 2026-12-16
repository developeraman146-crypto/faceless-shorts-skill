"""Doctor: PASS/FAIL environment check, every FAIL names the next
command. Public form (Cycle 46): python scripts/doctor.py
Read-only; takes no lock. Imports stay guarded so doctor still runs
and reports on an out-of-range Python (Cycle 66).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    MODEL_FILES, MODELS_DIR, SETUP_COMMAND, fail, ffmpeg_install_fix,
    ffmpeg_missing_capabilities, ffmpeg_names, python_in_range, setup_io,
    venv_install_command,
)


def _ffmpeg_install_line():
    system = platform.system()
    if system == "Darwin":
        return "brew install ffmpeg"
    if system == "Windows":
        return "winget install Gyan.FFmpeg"
    return "sudo apt install ffmpeg (or your distro's full ffmpeg build)"


def _espeak_install_line():
    system = platform.system()
    if system == "Darwin":
        return "brew install espeak-ng"
    if system == "Windows":
        return "winget install eSpeak-NG.eSpeak-NG"
    return "sudo apt install espeak-ng (or your distro's espeak-ng package)"


def check_python():
    version = f"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}"
    if python_in_range():
        return True, f"Python {version} (3.10-3.13, 3.12 recommended)"
    return False, (
        f"Python {version} is outside 3.10-3.13 — kokoro-onnx has no "
        "3.14 build; recreate .venv with Python 3.12 (README quickstart), "
        f"then run {venv_install_command()}"
    )


def check_package(module, dist):
    try:
        importlib.import_module(module)
        version = importlib.metadata.version(dist)
        return True, f"{dist} {version} importable"
    except Exception:
        return False, (
            f"{dist} is not importable — run {venv_install_command()}, "
            "then re-run python scripts/doctor.py"
        )


def check_ffmpeg(which=shutil.which, names=ffmpeg_names):
    if which("ffmpeg") is None:
        return False, (
            "ffmpeg is not on PATH — install it: "
            f"{_ffmpeg_install_line()}, then re-run python scripts/doctor.py"
        )
    if which("ffprobe") is None:
        return False, (
            "ffprobe is not on PATH — it ships with ffmpeg; reinstall: "
            f"{_ffmpeg_install_line()}, then re-run python scripts/doctor.py"
        )
    try:
        missing = ffmpeg_missing_capabilities(
            names(["-encoders"]), names(["-filters"]), names(["-muxers"]))
    except Exception as exc:
        return False, (
            f"ffmpeg capability probe failed ({exc}) — reinstall a full "
            f"ffmpeg build: {_ffmpeg_install_line()}"
        )
    if missing:
        return False, (
            f"ffmpeg is missing {', '.join(missing)} — "
            f"{ffmpeg_install_fix()}, then re-run python scripts/doctor.py"
        )
    return True, "ffmpeg and ffprobe on PATH with libx264/aac/loudnorm"


def check_espeak(which=shutil.which, runner=subprocess.run):
    binary = which("espeak-ng")
    if binary:
        try:
            proc = runner([binary, "--version"], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True,
                          encoding="utf-8", errors="replace", timeout=15)
            if proc.returncode == 0:
                return True, "espeak-ng present and runnable"
        except (OSError, subprocess.SubprocessError):
            pass
        return False, (
            "espeak-ng is on PATH but not runnable — Kokoro phonemisation "
            f"would fail; reinstall it: {_espeak_install_line()}"
        )
    # kokoro-onnx bundles espeak-ng data/library via espeakng-loader;
    # phonemisation works without a system binary when that imports.
    try:
        import espeakng_loader
        espeakng_loader.get_library_path()
        return True, ("espeak-ng via the bundled espeakng-loader "
                      "(no system binary needed)")
    except Exception:
        return False, (
            "espeak-ng not found and the bundled loader is unavailable — "
            "Kokoro phonemisation would fail with a missing-espeak error; "
            f"install it: {_espeak_install_line()}, or reinstall the "
            f"Python packages with {venv_install_command()}"
        )


def check_models(models_dir=None):
    models_dir = Path(models_dir) if models_dir else MODELS_DIR
    bad = []
    for spec in MODEL_FILES:
        path = models_dir / spec["rel"]
        if not path.exists() or path.stat().st_size != spec["size"]:
            bad.append(spec["rel"])
    if bad:
        return False, (
            f"model files missing or wrong size: {', '.join(bad)} — run "
            f"{SETUP_COMMAND} (it re-verifies SHA256 and re-downloads "
            "only what is broken)"
        )
    return True, "model files present with correct sizes"


def check_out_writable(out_dir=None):
    out_dir = Path(out_dir) if out_dir else Path.cwd() / "out"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        probe = out_dir / ".tmp-doctor-probe"
        probe.write_bytes(b"ok")
        probe.unlink()
        return True, f"{out_dir} is writable"
    except OSError as exc:
        return False, (
            f"{out_dir} is not writable ({exc.strerror or exc}) — fix "
            "permissions or run from a folder you own, then re-run "
            "python scripts/doctor.py"
        )


def run_doctor(models_dir=None, out_dir=None):
    checks = [
        ("python", check_python()),
        ("Pillow", check_package("PIL", "Pillow")),
        ("kokoro-onnx", check_package("kokoro_onnx", "kokoro-onnx")),
        ("faster-whisper", check_package("faster_whisper", "faster-whisper")),
        ("ffmpeg", check_ffmpeg()),
        ("espeak-ng", check_espeak()),
        ("models", check_models(models_dir)),
        ("out", check_out_writable(out_dir)),
    ]
    failed = 0
    for _name, (ok, message) in checks:
        print(f"{'PASS' if ok else 'FAIL'} {message}")
        if not ok:
            failed += 1
    if failed:
        print(f"doctor: {failed} check(s) failed — fix the first FAIL, "
              "then re-run python scripts/doctor.py")
        return 1
    print("doctor: all checks pass")
    return 0


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Check Python, packages, ffmpeg, espeak-ng and models.")
    parser.parse_args(argv)
    try:
        return run_doctor()
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
