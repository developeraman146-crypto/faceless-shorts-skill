"""Metadata stage: episode.json -> publish-metadata.txt.

Internal stage, called by make.py. Sources are always emitted and
there is no flag to omit them; YouTube field limits error instead of
truncating (Cycles 37/38). Logic lives in _common.build_metadata so
the demo and make emit identical text.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    PackError, build_metadata, fail, load_and_validate, setup_io, write_text,
)


def write_metadata(episode, out_path):
    text = build_metadata(episode)
    write_text(out_path, text)
    return Path(out_path)


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(description="Publish metadata stage.")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        episode, errors, warnings = load_and_validate(args.episode)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            return 1
        path = write_metadata(episode, args.out)
        print(f"OK {path}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
