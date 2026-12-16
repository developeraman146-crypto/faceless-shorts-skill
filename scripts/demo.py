"""Render the bundled demo episode offline.

Public command: python scripts/demo.py  (no arguments)
Produces out/demo.mp4 and out/demo-metadata.txt under the repo root.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    PackError, REPO_ROOT, build_metadata, fail, ffmpeg_preflight,
    guard_pillow, load_and_validate, probe_duration, setup_io,
    warn_python_range, write_text,
)


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Render the bundled demo Short offline.")
    parser.parse_args(argv)
    started = time.monotonic()
    warn_python_range()
    try:
        guard_pillow()
        ffmpeg_preflight()
        episode_path = REPO_ROOT / "examples" / "demo" / "episode.json"
        timings_path = REPO_ROOT / "examples" / "demo" / "timings.json"
        narration_path = REPO_ROOT / "examples" / "demo" / "narration.wav"
        character_dir = REPO_ROOT / "characters" / "placeholder"
        for path in (episode_path, timings_path, narration_path):
            if not path.exists():
                raise PackError(
                    f"bundled demo file {path} is missing — restore it from "
                    "the repository, then re-run python scripts/demo.py"
                )
        episode, errors, warnings = load_and_validate(episode_path)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            return 1
        print("demo episode validated")
        from render import Renderer, load_timings
        from assemble import assemble

        words = load_timings(timings_path, episode)
        duration = probe_duration(narration_path)
        out_dir = REPO_ROOT / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        silent_path = out_dir / ".tmp-demo-silent.mp4"
        renderer = Renderer(episode, words, character_dir, duration)
        print(f"rendering {duration:.1f}s narration + 2s end card at 1080x1920")
        renderer.render(silent_path, out_dir)
        out_path = out_dir / "demo.mp4"
        assemble(silent_path, narration_path, out_path, out_dir)
        silent_path.unlink(missing_ok=True)
        metadata_path = out_dir / "demo-metadata.txt"
        write_text(metadata_path, build_metadata(episode))
        print(f"metadata: {metadata_path}")
        print(f"render time: {time.monotonic() - started:.1f}s")
        print(f"OK {out_path}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
