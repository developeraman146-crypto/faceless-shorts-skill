"""Make: one command from episode.json to finished MP4 + metadata.

Public form (Cycle 46):
  python scripts/make.py path/to/episode.json
    [--character characters/<name>] [--voice PRESET] [--speed N]
    [--wav PATH] [--model DIR] [--pronunciations PATH]
    [--out DIR] [--stage validate|voice|captions|render|assemble|metadata]

Validate -> voice (or --wav) -> captions -> render -> assemble ->
metadata. Run-manifest hashes make resume safe: stale stages and
everything after them rerun, fresh stages are reused (Cycle 42).
One writer per run directory (Cycle 54); another episode's folder
is never overwritten (Cycle 53). No skip-factcheck flag exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    REPO_ROOT, LockHeld, PackError, acquire_lock, bracket_stripped_spoken,
    episode_slug, fail, ffmpeg_preflight, hash_payload, line_spoken,
    load_and_validate, load_character_config, prepared_spoken_lines,
    probe_duration, pronunciations_for_episode, release_lock,
    require_python_range, setup_io, sha256_file, strict_load_json,
    write_json, write_text,
)
import captions as captions_stage  # noqa: E402
import voice as voice_stage  # noqa: E402
from metadata import write_metadata  # noqa: E402

STAGES = ("validate", "voice", "captions", "render", "assemble", "metadata")
DURATION_LIMIT = 178.0  # narration + 2s end card must stay under 3 min


def duration_gate(duration):
    if duration + 2 > DURATION_LIMIT:
        raise PackError(
            f"narration is {duration:.1f}s; with the 2-second end card "
            f"that exceeds {DURATION_LIMIT:.0f}s and would not count as a "
            "Short — cut lines, or raise --speed within 0.95-1.12, then "
            "re-run"
        )


class MakeRun:
    def __init__(self, args):
        self.args = args
        self.episode_path = Path(args.episode)
        self.slug = episode_slug(self.episode_path)
        self.run_dir = (Path(args.out) if args.out
                        else Path.cwd() / "out" / self.slug)
        self.final_mp4 = self.run_dir / f"{self.slug}.mp4"
        self.manifest_path = self.run_dir / "run-manifest.json"
        self.lock_path = self.run_dir / ".make.lock"
        self.manifest = {"source_path": None, "slug": self.slug,
                         "stages": {}}
        self.lock_token = None
        self.assemble_fresh = False

    # ---------------------------------------------------------- inputs
    def load_inputs(self):
        require_python_range("make")
        if not self.episode_path.exists():
            raise PackError(
                f"episode file {self.episode_path} does not exist — "
                "write episode.json first (see SKILL.md), then re-run"
            )
        episode, errors, warnings = load_and_validate(self.episode_path)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if errors:
            raise PackError(
                "episode does not validate — fix episode.json first: "
                + "; ".join(errors))
        self.episode = episode
        character = (Path(self.args.character) if self.args.character
                     else REPO_ROOT / "characters" / "placeholder")
        self.character_dir = character
        if not character.is_dir():
            raise PackError(
                f"character folder {character} does not exist — pass "
                "--character characters/<name> or create the folder with "
                "main.png inside"
            )
        # Always validated, even when --voice overrides (Cycle 49).
        self.config = load_character_config(character)
        self.preset = voice_stage.check_preset(
            self.args.voice or self.config["voice_preset"])
        self.speed = voice_stage.check_speed(self.args.speed)
        # Cycle 51: refuse a bad --model before any synthesis.
        captions_stage.resolve_model_dir(self.args.model)
        self.table, self.pron_path = pronunciations_for_episode(
            self.episode_path, self.args.pronunciations)
        # Post-replacement caps error before synthesis (Cycle 50).
        prepared_spoken_lines(episode, self.table)
        if self.args.wav and not Path(self.args.wav).exists():
            raise PackError(
                f"bring-your-own audio {self.args.wav} does not exist — "
                "check the --wav path and re-run"
            )
        # Cycle 57: incapable ffmpeg fails before the voice stage.
        ffmpeg_preflight()

    # ---------------------------------------------------------- run dir
    def prepare_run_dir(self):
        source = str(self.episode_path.resolve())
        if self.lock_path.exists():
            # Lock check fires before ownership (Cycle 54).
            acquire_lock(self.lock_path)  # raises LockHeld naming owner
        if self.manifest_path.exists():
            try:
                existing = strict_load_json(self.manifest_path)
            except PackError:
                raise PackError(
                    f"{self.manifest_path} is unreadable — delete the run "
                    f"directory {self.run_dir} or pass a different --out"
                )
            recorded = existing.get("source_path")
            if recorded and os.path.normcase(recorded) != \
                    os.path.normcase(source):
                raise PackError(
                    f"run directory {self.run_dir} belongs to a different "
                    f"episode ({recorded}), not {source} — rename the "
                    "episode folder or pass a different --out; the other "
                    "episode's files were not touched"
                )
            self.manifest = existing
            self.manifest.setdefault("stages", {})
        elif self.run_dir.exists():
            entries = [p.name for p in self.run_dir.iterdir()]
            foreign = [n for n in entries
                       if n != ".make.lock" and not n.startswith(".tmp-")]
            if foreign:
                raise PackError(
                    f"run directory {self.run_dir} is not empty and has no "
                    "run-manifest.json — refusing to adopt another tool's "
                    "folder; pass a different --out or empty it yourself"
                )
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.lock_token = acquire_lock(self.lock_path)
        for leftover in self.run_dir.glob(".tmp-*"):
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
        self.manifest["source_path"] = source
        self.manifest["slug"] = self.slug

    def save_manifest(self):
        tmp = self.run_dir / ".tmp-run-manifest.json"
        write_json(tmp, self.manifest)
        tmp.replace(self.manifest_path)

    # ---------------------------------------------------------- hashes
    def stage_hash(self, stage):
        episode = self.episode
        lines = episode["lines"]
        pron = dict(sorted(self.table.items()))
        if stage == "validate":
            return sha256_file(self.episode_path)
        if stage == "voice":
            if self.args.wav:
                return hash_payload({
                    "byo_sha256": sha256_file(self.args.wav),
                    "ingest": voice_stage.INGEST_PARAMS,
                })
            return hash_payload({
                "spoken": [bracket_stripped_spoken(ln) for ln in lines],
                "preset": self.preset, "speed": self.speed,
                "pronunciations": pron,
            })
        if stage == "captions":
            return hash_payload({
                "narration_sha256": sha256_file(self.run_dir / "narration.wav"),
                "spoken": [line_spoken(ln) for ln in lines],
                "text": [ln["text"] for ln in lines],
                "pronunciations": pron,
                "model": captions_stage.model_identity(self.args.model),
                "chunks": (sha256_file(self.run_dir / "chunks.json")
                           if (self.run_dir / "chunks.json").exists()
                           else None),
            })
        if stage == "render":
            character_files = {}
            for name in ("main.png", "point.png", "think.png",
                         "celebrate.png", "character.json"):
                path = self.character_dir / name
                character_files[name] = (
                    sha256_file(path) if path.exists() else None)
            font = REPO_ROOT / "assets" / "fonts" / "Inter-ExtraBold.ttf"
            return hash_payload({
                "lines": [{"text": ln["text"], "pill": ln.get("pill"),
                           "pose": ln.get("pose", "main"),
                           "placement": ln.get("placement", "hero")}
                          for ln in lines],
                "end_card_line": episode.get("end_card_line"),
                "timings_sha256": sha256_file(self.run_dir / "timings.json"),
                "lines_sha256": sha256_file(self.run_dir / "lines.json"),
                "character": character_files,
                "font_sha256": sha256_file(font) if font.exists() else None,
                "duration": round(probe_duration(
                    self.run_dir / "narration.wav"), 3),
            })
        if stage == "assemble":
            return hash_payload({
                "silent_sha256": sha256_file(self.run_dir / "silent.mp4"),
                "narration_sha256": sha256_file(
                    self.run_dir / "narration.wav"),
            })
        if stage == "metadata":
            return hash_payload({
                "title": episode.get("title"),
                "hook": lines[0]["text"] if lines else "",
                "tags": episode.get("tags"), "hashtags": episode.get("hashtags"),
                "sources": episode.get("sources"),
            })
        raise AssertionError(stage)

    def stage_outputs(self, stage):
        return {
            "validate": [],
            "voice": ["narration.wav"] + ([] if self.args.wav
                                          else ["chunks.json"]),
            "captions": ["timings.json", "lines.json"],
            "render": ["silent.mp4"],
            "assemble": [f"{self.slug}.mp4"],
            "metadata": ["publish-metadata.txt"],
        }[stage]

    def outputs_present(self, stage):
        return all((self.run_dir / name).exists()
                   and (self.run_dir / name).stat().st_size > 0
                   for name in self.stage_outputs(stage))

    # ---------------------------------------------------------- stages
    def run_stage(self, stage):
        run_dir = self.run_dir
        if stage == "validate":
            return  # already validated in load_inputs, every run
        if stage == "voice":
            tmp_wav = run_dir / ".tmp-narration.wav"
            if self.args.wav:
                voice_stage.ingest_byo(self.args.wav, tmp_wav, run_dir)
                tmp_wav.replace(run_dir / "narration.wav")
                (run_dir / "chunks.json").unlink(missing_ok=True)
            else:
                payload = voice_stage.synthesize(
                    self.episode, self.preset, self.speed, self.table,
                    tmp_wav)
                tmp_wav.replace(run_dir / "narration.wav")
                tmp_chunks = run_dir / ".tmp-chunks.json"
                write_json(tmp_chunks, payload)
                tmp_chunks.replace(run_dir / "chunks.json")
            duration_gate(probe_duration(run_dir / "narration.wav"))
        elif stage == "captions":
            chunks = None
            chunks_path = run_dir / "chunks.json"
            if chunks_path.exists() and not self.args.wav:
                chunks = strict_load_json(chunks_path)
            timings, lines, _duration = captions_stage.run_captions(
                self.episode, self.table, run_dir / "narration.wav",
                chunks, self.args.model)
            tmp_t = run_dir / ".tmp-timings.json"
            tmp_l = run_dir / ".tmp-lines.json"
            write_json(tmp_t, timings)
            write_json(tmp_l, lines)
            tmp_t.replace(run_dir / "timings.json")
            tmp_l.replace(run_dir / "lines.json")
        elif stage == "render":
            from render import Renderer, load_timings
            words = load_timings(run_dir / "timings.json", self.episode)
            duration = probe_duration(run_dir / "narration.wav")
            renderer = Renderer(self.episode, words, self.character_dir,
                                duration)
            tmp_out = run_dir / ".tmp-render-out.mp4"
            renderer.render(tmp_out, run_dir)
            tmp_out.replace(run_dir / "silent.mp4")
        elif stage == "assemble":
            from assemble import assemble
            tmp_out = run_dir / ".tmp-assemble-out.mp4"
            assemble(run_dir / "silent.mp4", run_dir / "narration.wav",
                     tmp_out, run_dir)
            tmp_out.replace(self.final_mp4)
            self.assemble_fresh = True
        elif stage == "metadata":
            tmp_out = run_dir / ".tmp-publish-metadata.txt"
            write_metadata(self.episode, tmp_out)
            tmp_out.replace(run_dir / "publish-metadata.txt")

    # ---------------------------------------------------------- drive
    def execute(self):
        self.load_inputs()
        self.prepare_run_dir()
        try:
            start_stage = self.args.stage or "validate"
            force_from = STAGES.index(start_stage) \
                if self.args.stage else len(STAGES)
            stale = False
            for index, stage in enumerate(STAGES):
                if stage == "validate":
                    print("validate: ran (claim ledger checked)")
                    self.manifest["stages"]["validate"] = {
                        "hash": self.stage_hash("validate")}
                    self.save_manifest()
                    continue
                current_hash = None
                recorded = self.manifest["stages"].get(stage, {})
                fresh = False
                if not stale and index < force_from \
                        and self.outputs_present(stage):
                    # Hash needs earlier outputs; they exist when fresh.
                    try:
                        current_hash = self.stage_hash(stage)
                    except (PackError, OSError):
                        current_hash = None
                    fresh = current_hash is not None \
                        and recorded.get("hash") == current_hash
                if fresh:
                    print(f"{stage}: reused (inputs unchanged)")
                    if stage == "voice":
                        duration_gate(probe_duration(
                            self.run_dir / "narration.wav"))
                    if stage == "assemble":
                        self.assemble_fresh = True
                    continue
                if index >= force_from and not stale:
                    reason = f"--stage {start_stage} requested"
                elif stale:
                    reason = "an earlier stage reran"
                elif not self.outputs_present(stage):
                    reason = "output missing"
                else:
                    reason = "inputs changed"
                print(f"{stage}: reran ({reason})")
                stale = True
                try:
                    self.run_stage(stage)
                except PackError as exc:
                    raise PackError(
                        f"{stage} stage failed: {exc} — fix it, then "
                        f"re-run: python scripts/make.py "
                        f"{self.episode_path} --stage {stage}"
                    )
                self.manifest["stages"][stage] = {
                    "hash": self.stage_hash(stage)}
                self.save_manifest()
            print(f"metadata: {self.run_dir / 'publish-metadata.txt'}")
            print(f"OK {self.final_mp4}")
            return 0
        except BaseException:
            if self.final_mp4.exists() and not self.assemble_fresh:
                print(
                    f"note: existing {self.final_mp4} is from the previous "
                    "run and was NOT updated",
                    file=sys.stderr,
                )
            raise
        finally:
            if self.lock_token:
                release_lock(self.lock_path, self.lock_token)


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Make a finished Short from episode.json.")
    parser.add_argument("episode", help="path to episode.json")
    parser.add_argument("--character", default=None,
                        help="character folder (default "
                             "characters/placeholder)")
    parser.add_argument("--voice", default=None, help="voice preset")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--wav", default=None,
                        help="bring-your-own narration audio file")
    parser.add_argument("--model", default=None,
                        help="existing local CTranslate2 model directory")
    parser.add_argument("--pronunciations", default=None,
                        help="pronunciations.json path")
    parser.add_argument("--out", default=None, help="run directory")
    parser.add_argument("--stage", choices=STAGES, default=None,
                        help="resume from this stage (stale earlier "
                             "stages still rerun first)")
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        result = MakeRun(args).execute()
        print(f"make time: {time.monotonic() - started:.1f}s",
              file=sys.stderr)
        return result
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
