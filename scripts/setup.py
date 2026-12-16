"""Setup: one-time verified model download.

Public form (Cycle 46): python scripts/setup.py   (no arguments)
States the download budget before downloading, verifies size+SHA256
on every run, downloads to .part and os.replace()s only verified
files (Cycle 52). The demo never needs this.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    DOCTOR_COMMAND, MODEL_FILES, MODEL_TOTAL_BYTES, MODELS_DIR, PackError,
    acquire_lock, fail, ffmpeg_preflight, release_lock,
    require_python_range, setup_io, sha256_file,
)

DISK_HEADROOM = 50 * 1024 * 1024


def _human(size):
    return f"{size / (1024 * 1024):.1f} MiB"


def file_verified(path, spec) -> bool:
    path = Path(path)
    return (path.exists() and path.stat().st_size == spec["size"]
            and sha256_file(path) == spec["sha256"])


def download_to_part(url, part_path, spec, opener=None):
    """Stream url to part_path; verify size+SHA256. Raises PackError,
    deleting the .part on any failure. No auto-retry loop."""
    part_path = Path(part_path)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    part_path.unlink(missing_ok=True)
    digest = hashlib.sha256()
    received = 0
    try:
        if opener is not None:
            response = opener(url)
        else:
            request = urllib.request.Request(
                url, headers={"User-Agent": "faceless-shorts-skill setup"})
            response = urllib.request.urlopen(request, timeout=120)
        with response, open(part_path, "wb") as fh:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                fh.write(block)
                digest.update(block)
                received += len(block)
    except (urllib.error.URLError, OSError) as exc:
        part_path.unlink(missing_ok=True)
        raise PackError(
            f"download of {spec['rel']} failed ({exc}) — check the "
            "connection, then re-run python scripts/setup.py; verified "
            "files are kept, only this file restarts"
        )
    if received != spec["size"] or digest.hexdigest() != spec["sha256"]:
        part_path.unlink(missing_ok=True)
        raise PackError(
            f"download of {spec['rel']} did not verify "
            f"(got {received} bytes, expected {spec['size']}; checksum "
            "mismatch) — nothing was installed; re-run "
            "python scripts/setup.py"
        )


def run_setup(models_dir=None, opener=None, free_bytes=None,
              preflight=True):
    models_dir = Path(models_dir) if models_dir else MODELS_DIR
    require_python_range("setup")
    if preflight:
        # Cycle 57: incapable ffmpeg fails before 256 MiB downloads.
        ffmpeg_preflight()
    models_dir.mkdir(parents=True, exist_ok=True)
    token = acquire_lock(models_dir / ".setup.lock")
    try:
        needed = []
        for spec in MODEL_FILES:
            dest = models_dir / spec["rel"]
            if file_verified(dest, spec):
                print(f"verified, skipping: {spec['rel']} "
                      f"({_human(spec['size'])})")
            else:
                needed.append(spec)
        total = _human(MODEL_TOTAL_BYTES)
        if not needed:
            print(f"all model files verified ({total} total) — "
                  "nothing to download")
            print(f"next: {DOCTOR_COMMAND}")
            return 0
        needed_bytes = sum(s["size"] for s in needed)
        print(f"one-time model download budget: about 256 MiB total "
              f"({total}); {_human(needed_bytes)} still needed")
        for spec in needed:
            print(f"  {spec['label']}: {spec['rel']} "
                  f"({_human(spec['size'])})")
        free = free_bytes
        if free is None:
            free = shutil.disk_usage(models_dir).free
        if free < needed_bytes + DISK_HEADROOM:
            raise PackError(
                f"not enough free disk for the models: need "
                f"{_human(needed_bytes + DISK_HEADROOM)} including "
                f"headroom, have {_human(free)} free — free up space, "
                "then re-run python scripts/setup.py"
            )
        for spec in needed:
            dest = models_dir / spec["rel"]
            part = dest.with_name(dest.name + ".part")
            print(f"downloading {spec['rel']} ({_human(spec['size'])}) ...")
            download_to_part(spec["url"], part, spec, opener=opener)
            dest.parent.mkdir(parents=True, exist_ok=True)
            part.replace(dest)
            print(f"installed and verified: {spec['rel']}")
        print(f"models ready in {models_dir}")
        print(f"next: {DOCTOR_COMMAND}")
        return 0
    finally:
        release_lock(models_dir / ".setup.lock", token)


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Download and verify the voice/caption models once.")
    parser.parse_args(argv)
    try:
        return run_setup()
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
