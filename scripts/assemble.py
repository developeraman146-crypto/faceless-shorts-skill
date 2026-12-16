"""Assemble stage: silent video + narration.wav -> final MP4.

Two-pass loudnorm (Cycle 33), AAC 48 kHz stereo, faststart, audio
padded through the 2-second end card. Internal stage (Cycle 46).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PackError, fail, probe_duration, run_ffmpeg, setup_io  # noqa: E402

LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"


def measure_loudness(audio_path, run_dir):
    """Pass 1: measure integrated loudness. Returns dict of measured_*."""
    log_path = run_ffmpeg(
        ["ffmpeg", "-y", "-hide_banner", "-i", str(audio_path),
         "-af", f"{LOUDNORM}:print_format=json",
         "-f", "null", "-"],
        run_dir, what="loudness measurement",
    )
    log = log_path.read_bytes().decode("utf-8", errors="replace")
    match = None
    for candidate in re.finditer(r"\{[^{}]*\"input_i\"[^{}]*\}", log, re.S):
        match = candidate
    if match is None:
        raise PackError(
            f"could not parse loudness measurement for {audio_path} — "
            "check the file plays, then re-run the same command"
        )
    measured = json.loads(match.group(0))
    return measured


def assemble(video_path, audio_path, out_path, run_dir, stage="all"):
    video_path, audio_path, out_path = Path(video_path), Path(audio_path), Path(out_path)
    for path, label in ((video_path, "silent video"), (audio_path, "narration")):
        if not path.exists():
            raise PackError(
                f"{label} file {path} is missing — re-run the demo command "
                "so every stage regenerates in order"
            )
    measured = measure_loudness(audio_path, run_dir)
    input_i = float(measured["input_i"])
    print(f"loudness before: {input_i:.1f} LUFS integrated")
    if input_i <= -50:
        raise PackError(
            f"{audio_path.name} is near-silent ({input_i:.1f} LUFS) — refusing "
            "to amplify silence; record or generate real narration, then re-run"
        )
    if stage == "measure":
        return measured
    total = probe_duration(video_path)
    tmp_path = out_path.parent / f".tmp-{out_path.name}"
    loudnorm = (
        f"{LOUDNORM}:measured_I={measured['input_i']}"
        f":measured_TP={measured['input_tp']}"
        f":measured_LRA={measured['input_lra']}"
        f":measured_thresh={measured['input_thresh']}"
        f":offset={measured['target_offset']}:linear=true"
    )
    run_ffmpeg(
        ["ffmpeg", "-y", "-hide_banner",
         "-i", str(video_path), "-i", str(audio_path),
         "-filter_complex",
         f"[1:a]{loudnorm},apad,aresample=48000[a]",
         "-map", "0:v", "-map", "[a]",
         "-c:v", "copy",
         "-c:a", "aac", "-profile:a", "aac_low", "-b:a", "192k",
         "-ar", "48000", "-ac", "2",
         "-t", f"{total:.3f}",
         "-movflags", "+faststart",
         str(tmp_path)],
        run_dir, what="assemble",
    )
    if not tmp_path.exists() or tmp_path.stat().st_size == 0:
        raise PackError("assemble produced no MP4 — re-run the same command")
    tmp_path.replace(out_path)
    after = measure_loudness(out_path, run_dir)
    print(f"loudness after: {float(after['input_i']):.1f} LUFS integrated, "
          f"true peak {float(after['input_tp']):.1f} dBTP")
    return measured


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(description="Mux silent video + narration.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stage", choices=("all", "measure", "mux"),
                        default="all",
                        help="resume point: measure only, or full assemble")
    args = parser.parse_args(argv)
    try:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        assemble(args.video, args.audio, out, out.parent,
                 stage="measure" if args.stage == "measure" else "all")
        print(f"OK {out}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
