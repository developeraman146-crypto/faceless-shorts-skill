"""Validate one episode.json against the claim-ledger rules.

Public command: python scripts/validate.py path/to/episode.json
Exit 0 only when there are no validator errors. No skip flag exists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (PackError, fail, load_and_validate, setup_io,
                     warn_python_range)  # noqa: E402


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Validate an episode.json claim ledger.")
    parser.add_argument("episode", help="path to episode.json")
    args = parser.parse_args(argv)
    warn_python_range()
    try:
        _data, errors, warnings = load_and_validate(args.episode)
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"OK {args.episode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
