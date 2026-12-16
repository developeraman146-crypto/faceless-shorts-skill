"""Voice stage: local Kokoro ONNX synthesis + bring-your-own ingest.

Public form (Cycle 46): python scripts/voice.py --audition [episode.json]
Everything else is internal, called by make.py. int8 model only —
never the torch Kokoro package.
"""
from __future__ import annotations

import argparse
import array
import math
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    MODELS_DIR, REPO_ROOT, SETUP_COMMAND, VOICE_PRESETS, PackError, fail,
    load_and_validate, prepared_spoken_lines, probe_duration, probe_streams,
    pronunciations_for_episode, require_python_range, run_ffmpeg, setup_io,
    venv_install_command, warn_unused_pronunciations,
)

SAMPLE_RATE = 24000
CHUNK_GAP_SECONDS = 0.2
SPEED_MIN, SPEED_MAX = 0.95, 1.12
# Cycle 56 ingest parameters; hashed into the run manifest by make.py.
INGEST_PARAMS = {"format": "mono-24k-pcm_s16le", "window_ms": 10,
                 "threshold_dbfs_floor": -55, "threshold_below_peak_db": 45,
                 "head_pad": 0.15, "tail_pad": 0.35}


def check_preset(name):
    if name not in VOICE_PRESETS:
        raise PackError(
            f"unknown voice preset {name!r} — choose one of "
            f"{', '.join(VOICE_PRESETS)} (audition them with "
            "python scripts/voice.py --audition)"
        )
    return name


def check_speed(speed):
    if not (SPEED_MIN <= speed <= SPEED_MAX):
        raise PackError(
            f"--speed {speed} is outside {SPEED_MIN}-{SPEED_MAX} — pick a "
            "speed in that range; faster than that breaks caption reading"
        )
    return speed


def group_chunks(counts):
    """Greedy whole-line grouping, chunk at most 30 tokens (Cycle 48)."""
    chunks = []
    current, total = [], 0
    for idx, count in enumerate(counts):
        if current and total + count > 30:
            chunks.append(current)
            current, total = [], 0
        current.append(idx)
        total += count
    if current:
        chunks.append(current)
    return chunks


def model_paths(models_dir=None):
    models_dir = Path(models_dir) if models_dir else MODELS_DIR
    return (models_dir / "kokoro-v1.0.int8.onnx",
            models_dir / "voices-v1.0.bin")


def require_voice_models(models_dir=None):
    model, voices = model_paths(models_dir)
    for path in (model, voices):
        if not path.exists():
            raise PackError(
                f"voice model file {path} is missing — run {SETUP_COMMAND} "
                "once (about 256 MiB one-time download), then re-run"
            )
    return model, voices


def _load_kokoro(models_dir=None):
    model, voices = require_voice_models(models_dir)
    try:
        from kokoro_onnx import Kokoro
    except ImportError:
        raise PackError(
            "kokoro-onnx is not installed — run "
            f"{venv_install_command()}, then re-run"
        )
    try:
        return Kokoro(str(model), str(voices))
    except Exception as exc:  # corrupt model, missing espeak data, ...
        raise PackError(
            f"Kokoro failed to load its model ({exc}) — re-run "
            f"{SETUP_COMMAND} to re-verify the model files, then try again"
        )


def _synth_one(kokoro, text, preset, speed):
    try:
        samples, sample_rate = kokoro.create(
            text, voice=preset, speed=speed, lang="en-us")
    except Exception as exc:
        raise PackError(
            f"voice synthesis failed ({exc}) — check the spoken text for "
            "characters the voice cannot read, then re-run"
        )
    if sample_rate != SAMPLE_RATE:
        raise PackError(
            f"Kokoro returned {sample_rate} Hz audio, expected "
            f"{SAMPLE_RATE} Hz — re-run {SETUP_COMMAND} to verify the model"
        )
    return samples


def _to_pcm16(samples):
    pcm = array.array("h")
    for value in samples:
        clipped = max(-1.0, min(1.0, float(value)))
        pcm.append(int(round(clipped * 32767)))
    if sys.byteorder == "big":
        pcm.byteswap()
    return pcm


def write_wav(path, pcm, sample_rate=SAMPLE_RATE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def synthesize(episode, preset, speed, table, out_wav, models_dir=None,
               synth_fn=None):
    """Synthesise the episode. Returns chunks.json payload.

    synth_fn(text, preset, speed) -> float samples is injectable for
    tests; the real path loads Kokoro ONNX.
    """
    check_preset(preset)
    check_speed(speed)
    texts, counts, unused = prepared_spoken_lines(episode, table)
    warn_unused_pronunciations(unused)
    groups = group_chunks(counts)
    if synth_fn is None:
        kokoro = _load_kokoro(models_dir)
        synth_fn = lambda text: _synth_one(kokoro, text, preset, speed)
    gap = array.array("h", bytes(2 * int(CHUNK_GAP_SECONDS * SAMPLE_RATE)))
    pcm = array.array("h")
    chunks = []
    cursor = 0.0
    for group in groups:
        chunk_text = " ".join(texts[i] for i in group)
        samples = synth_fn(chunk_text)
        chunk_pcm = _to_pcm16(samples)
        if chunks:
            pcm.extend(gap)
            cursor += CHUNK_GAP_SECONDS
        start = cursor
        pcm.extend(chunk_pcm)
        cursor += len(chunk_pcm) / SAMPLE_RATE
        chunks.append({"line_indices": list(group),
                       "start": round(start, 3), "end": round(cursor, 3)})
    write_wav(out_wav, pcm)
    return {"chunks": chunks}


def audition(episode_path, out_dir, models_dir=None, synth_fn=None):
    """Render the first line in all four presets (Cycle 17/46)."""
    episode, errors, warnings = load_and_validate(episode_path)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    if errors:
        raise PackError(
            "episode does not validate — fix it first: " + "; ".join(errors))
    table, _path = pronunciations_for_episode(episode_path)
    texts, _counts, unused = prepared_spoken_lines(episode, table)
    warn_unused_pronunciations(unused)
    first_line = texts[0]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if synth_fn is None:
        kokoro = _load_kokoro(models_dir)
        synth_fn = lambda text, preset: _synth_one(kokoro, text, preset, 1.0)
    for preset in VOICE_PRESETS:
        samples = synth_fn(first_line, preset)
        path = out_dir / f"audition-{preset}.wav"
        tmp = out_dir / f".tmp-audition-{preset}.wav"
        write_wav(tmp, _to_pcm16(samples))
        tmp.replace(path)
        written.append(path)
        print(f"{preset}: {path}")
    return written


# ---------------------------------------------------------- BYO ingest

def trim_silence(pcm, sample_rate=SAMPLE_RATE):
    """Cycle 56 trim on canonical PCM. Returns (pcm, head_s, tail_s)."""
    window = max(1, int(sample_rate * 0.010))  # 10 ms
    if not pcm:
        raise PackError("audio is empty — export audio with actual speech")
    peak = max(abs(v) for v in pcm) or 1
    peak_db = 20 * math.log10(peak / 32768)
    threshold_db = max(-55.0, peak_db - 45.0)
    first = last = None
    for start in range(0, len(pcm), window):
        chunk = pcm[start:start + window]
        rms = math.sqrt(sum(v * v for v in chunk) / len(chunk))
        rms_db = 20 * math.log10(rms / 32768) if rms else -120.0
        if rms_db > threshold_db:
            if first is None:
                first = start
            last = start + len(chunk)
    if first is None:
        raise PackError(
            "audio is all silence at the trim threshold — check the "
            "recording actually contains speech, then re-run"
        )
    keep_from = max(0, first - int(0.15 * sample_rate))
    keep_to = min(len(pcm), last + int(0.35 * sample_rate))
    return (pcm[keep_from:keep_to],
            keep_from / sample_rate,
            (len(pcm) - keep_to) / sample_rate)


def ingest_byo(source, dest_wav, run_dir):
    """Decode any single-audio-stream file to canonical narration.wav,
    silence-trimmed (Cycle 56). Original never modified.
    Returns (duration_seconds, head_trimmed, tail_trimmed)."""
    source, dest_wav, run_dir = Path(source), Path(dest_wav), Path(run_dir)
    if not source.exists():
        raise PackError(
            f"bring-your-own audio {source} does not exist — check the "
            "--wav path and re-run"
        )
    try:
        streams = probe_streams(source)
    except PackError:
        raise PackError(
            f"cannot decode {source} — export audio only (WAV, MP3, M4A, "
            "FLAC or OGG) and pass that file with --wav"
        )
    if any(s.get("codec_type") == "video" for s in streams):
        raise PackError(
            f"{source} contains a video stream — export audio only and "
            "pass that file with --wav"
        )
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise PackError(
            f"{source} has no audio stream — export audio only (WAV, MP3, "
            "M4A, FLAC or OGG) and pass that file with --wav"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    decoded = run_dir / ".tmp-byo-decode.wav"
    try:
        run_ffmpeg(
            ["ffmpeg", "-y", "-hide_banner", "-i", str(source),
             "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
             "-c:a", "pcm_s16le", str(decoded)],
            run_dir, what=f"decoding {source.name}",
        )
    except PackError:
        raise PackError(
            f"cannot decode {source} — export audio only (WAV, MP3, M4A, "
            "FLAC or OGG) and pass that file with --wav"
        )
    try:
        with wave.open(str(decoded), "rb") as wav:
            frames = wav.readframes(wav.getnframes())
            rate = wav.getframerate()
    except (wave.Error, EOFError):
        raise PackError(
            f"cannot decode {source} — export audio only and pass that "
            "file with --wav"
        )
    finally:
        decoded.unlink(missing_ok=True)
    if rate != SAMPLE_RATE or not frames:
        raise PackError(
            f"{source} decoded to no usable audio — export audio only "
            "and pass that file with --wav"
        )
    pcm = array.array("h")
    pcm.frombytes(frames[:len(frames) - (len(frames) % 2)])
    if sys.byteorder == "big":
        pcm.byteswap()
    try:
        trimmed, head, tail = trim_silence(pcm)
    except PackError as exc:
        raise PackError(f"{source}: {exc}")
    write_wav(dest_wav, trimmed)
    duration = len(trimmed) / SAMPLE_RATE
    print(f"bring-your-own audio: trimmed {head:.2f}s from the head and "
          f"{tail:.2f}s from the tail; narration is {duration:.1f}s")
    return duration, head, tail


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Audition the four Kokoro voice presets.")
    parser.add_argument(
        "--audition", nargs="?", const="", default=None,
        metavar="EPISODE",
        help="render the first line in all four presets to out/")
    args = parser.parse_args(argv)
    if args.audition is None:
        parser.error("the public form is: python scripts/voice.py "
                     "--audition [path/to/episode.json]")
    try:
        require_python_range("voice audition")
        episode_path = args.audition or str(
            REPO_ROOT / "examples" / "demo" / "episode.json")
        written = audition(episode_path, Path.cwd() / "out")
        print(f"OK {written[0].parent}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
