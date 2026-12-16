"""Captions stage: faster-whisper word timings + script alignment.

Internal stage, called by make.py. Alignment is deterministic and
sequential; failure is loud, never proportional guessing (Cycle 39).
The --model escape hatch takes an existing local directory only
(Cycle 51) — a size name would silently download gigabytes.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    MODELS_DIR, SETUP_COMMAND, PackError, apply_pronunciations, fail,
    load_and_validate, probe_duration, pronunciations_for_episode,
    setup_io, spoken_units, venv_install_command, write_json,
)

COVERAGE_MIN = 0.85
LINE_COVERAGE_MIN = 0.5
CHUNK_TOLERANCE = 0.05


def resolve_model_dir(override=None, models_dir=None):
    """Cycle 51 model rule. Returns the model directory Path."""
    if override is None:
        path = (Path(models_dir) if models_dir else MODELS_DIR) / "base.en"
        if not (path / "model.bin").exists():
            raise PackError(
                f"caption model {path} is missing — run {SETUP_COMMAND} "
                "once (about 256 MiB one-time download), then re-run"
            )
        return path
    path = Path(override)
    if not path.is_dir() or not (path / "model.bin").exists():
        raise PackError(
            f"--model {override!r} is not an existing local CTranslate2 "
            "model directory containing model.bin — model size names and "
            "Hugging Face repo ids are refused because they would silently "
            "download gigabytes; download a bigger model yourself into a "
            "local folder first, or omit --model to use the bundled "
            "base.en from setup"
        )
    return path


def model_identity(override=None, models_dir=None):
    path = resolve_model_dir(override, models_dir)
    size = (path / "model.bin").stat().st_size
    if override is None:
        return f"base.en:{size}"
    return f"{path.resolve()}:{size}"


def transcribe(wav_path, model_dir):
    """Real faster-whisper transcription. Returns heard word dicts."""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise PackError(
            "faster-whisper is not installed — run "
            f"{venv_install_command()}, then re-run"
        )
    try:
        model = WhisperModel(str(model_dir), device="cpu",
                             compute_type="int8", local_files_only=True)
        segments, _info = model.transcribe(
            str(wav_path), language="en", word_timestamps=True)
        heard = []
        for segment in segments:
            for word in segment.words or []:
                heard.append({"word": word.word.strip(),
                              "start": float(word.start),
                              "end": float(word.end)})
    except PackError:
        raise
    except Exception as exc:
        raise PackError(
            f"caption transcription failed ({exc}) — re-run "
            f"{SETUP_COMMAND} to re-verify the model files, then try again"
        )
    return heard


# ---------------------------------------------------------- alignment

def normalize_token(token: str) -> str:
    lowered = token.lower().replace("’", "'")
    return re.sub(r"[^a-z0-9']", "", lowered).strip("'")


def _levenshtein(a, b):
    if abs(len(a) - len(b)) > 2:
        return 3
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def match_score(expected: str, heard: str) -> float:
    """2 exact, 1 fuzzy (cost/costs, p/pi), 0 no match."""
    if not expected or not heard:
        return 0.0
    if expected == heard:
        return 2.0
    shorter, longer = sorted((expected, heard), key=len)
    if len(shorter) >= 3 and longer.startswith(shorter) \
            and len(longer) - len(shorter) <= 2:
        return 1.0
    distance = _levenshtein(expected, heard)
    if distance <= 1 and len(shorter) >= 4:
        return 1.0
    if distance <= 2 and len(shorter) >= 7:
        return 1.0
    return 0.0


def align_tokens(expected_norms, heard_norms):
    """Sequential DP alignment. Returns {expected_idx: heard_idx}."""
    n, m = len(expected_norms), len(heard_norms)
    # dp[i][j]: best score aligning expected[:i] with heard[:j]
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = -1.0 * i
    for j in range(1, m + 1):
        dp[0][j] = -0.25 * j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(dp[i - 1][j] - 1.0,      # skip expected
                       dp[i][j - 1] - 0.25)     # skip heard
            score = match_score(expected_norms[i - 1], heard_norms[j - 1])
            if score:
                best = max(best, dp[i - 1][j - 1] + score)
            dp[i][j] = best
    pairs = {}
    i, j = n, m
    while i > 0 and j > 0:
        score = match_score(expected_norms[i - 1], heard_norms[j - 1])
        if score and abs(dp[i][j] - (dp[i - 1][j - 1] + score)) < 1e-9:
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif abs(dp[i][j] - (dp[i][j - 1] - 0.25)) < 1e-9:
            j -= 1
        else:
            i -= 1
    return pairs



# ---------------------------------------------------------- number words
# Whisper hears "243" where the script says "two hundred and
# forty-three". Heard digit tokens expand to number words before
# alignment; the script's own words still own the timings output.

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen",
         "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty",
         "seventy", "eighty", "ninety"]
_ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
             6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
             10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
             14: "fourteenth", 15: "fifteenth", 16: "sixteenth",
             17: "seventeenth", 18: "eighteenth", 19: "nineteenth",
             20: "twentieth", 21: "twenty first", 22: "twenty second",
             23: "twenty third", 24: "twenty fourth", 25: "twenty fifth",
             26: "twenty sixth", 27: "twenty seventh",
             28: "twenty eighth", 29: "twenty ninth", 30: "thirtieth",
             31: "thirty first"}


def _under_1000(n):
    words = []
    if n >= 100:
        words += [_ONES[n // 100], "hundred"]
        n %= 100
        if n:
            words.append("and")
    if n >= 20:
        words.append(_TENS[n // 10])
        if n % 10:
            words.append(_ONES[n % 10])
    elif n:
        words.append(_ONES[n])
    return words


def number_words(n):
    if n == 0:
        return ["zero"]
    words = []
    for scale, name in ((10 ** 9, "billion"), (10 ** 6, "million"),
                        (10 ** 3, "thousand")):
        if n >= scale:
            words += _under_1000(n // scale) + [name]
            n %= scale
            if n and n < 100:
                words.append("and")
    if n:
        words += _under_1000(n)
    return words


def expand_heard_token(word):
    """Digit-bearing heard token -> number-word tokens, else [word]."""
    core = word.strip(".,;:!?()\"\u201c\u201d")
    ordinal = re.fullmatch(r"(\d+)(st|nd|rd|th)", core.lower())
    if ordinal and int(ordinal.group(1)) in _ORDINALS:
        return _ORDINALS[int(ordinal.group(1))].split()
    match = re.fullmatch(r"(\$|€|£)?([\d,]+)(\.(\d+))?(%)?", core)
    if not match:
        return [word]
    currency, digits, _dot, fraction, percent = match.groups()
    try:
        value = int(digits.replace(",", ""))
    except ValueError:
        return [word]
    if value > 999_999_999_999:
        return [word]
    words = number_words(value)
    if fraction:
        words += ["point"] + [_ONES[int(d)] for d in fraction]
    if currency:
        words.append({"$": "dollars", "€": "euros", "£": "pounds"}[currency])
    if percent:
        words.append("percent")
    return words


def expand_heard(heard):
    """Expand digit tokens, subdividing their time span evenly."""
    out = []
    for word in heard:
        parts = expand_heard_token(word["word"])
        if len(parts) == 1 and "-" in parts[0]:
            split = [part for part in parts[0].split("-") if part]
            if len(split) > 1 and all(part.isalpha() for part in split):
                parts = split
        if len(parts) == 1:
            out.append(word)
            continue
        step = (word["end"] - word["start"]) / len(parts)
        # (a hundred == one hundred handled after expansion below)
        for i, part in enumerate(parts):
            out.append({"word": part,
                        "start": word["start"] + step * i,
                        "end": word["start"] + step * (i + 1)})
    for i, word in enumerate(out[:-1]):
        if normalize_token(word["word"]) == "a" and \
                normalize_token(out[i + 1]["word"]) in (
                        "hundred", "thousand", "million", "billion"):
            out[i] = {**word, "word": "one"}
    return out


def _expected_norms(expected):
    """Normalised expected tokens: hyphens split, a->one before a
    scale word (a hundred == one hundred when heard as digits)."""
    norms = []
    owners = []  # index into expected for each norm token
    for idx, (_unit, token) in enumerate(expected):
        for part in token.split("-"):
            norms.append(normalize_token(part))
            owners.append(idx)
    for i, norm in enumerate(norms[:-1]):
        if norm == "a" and norms[i + 1] in ("hundred", "thousand",
                                            "million", "billion"):
            norms[i] = "one"
    return norms, owners


def expected_units(episode, table):
    """Display units with their expected spoken tokens.

    Pronunciation expansions widen matching only; the unit still emits
    one timings word, the display token (Cycles 43/50).
    """
    units = []
    for line_index, line in enumerate(episode.get("lines", [])):
        for unit in spoken_units(line):
            tokens = []
            for token in unit["tokens"]:
                replaced, _used = apply_pronunciations(token, table)
                tokens.extend(replaced.split())
            units.append({
                "display": unit["display"],
                "tokens": tokens,
                "bracket": unit["bracket"],
                "line_index": line_index,
            })
    return units


def build_timings(episode, table, heard, duration, chunks=None):
    """Align heard words to the script. Returns (timings, lines).

    Raises PackError naming the first weak line; writes nothing.
    """
    units = expected_units(episode, table)
    expected = []  # (unit_idx, token)
    for unit_idx, unit in enumerate(units):
        for token in unit["tokens"]:
            expected.append((unit_idx, token))
    heard = expand_heard(heard)
    expected_norms, owners = _expected_norms(expected)
    # Compound words Whisper splits or joins (Sunrise / Sun rise):
    # merge adjacent heard tokens whose join is an expected word.
    expected_set = set(expected_norms)
    merged, i = [], 0
    while i < len(heard):
        if i + 1 < len(heard):
            joined = (normalize_token(heard[i]["word"])
                      + normalize_token(heard[i + 1]["word"]))
            if joined in expected_set and \
                    normalize_token(heard[i]["word"]) not in expected_set:
                merged.append({"word": heard[i]["word"] + heard[i + 1]["word"],
                               "start": heard[i]["start"],
                               "end": heard[i + 1]["end"]})
                i += 2
                continue
        merged.append(heard[i])
        i += 1
    heard = merged
    raw_pairs = align_tokens(
        expected_norms,
        [normalize_token(h["word"]) for h in heard],
    )
    # Map norm-token pairs back to expected tokens (hyphen parts share
    # their owner; an owner counts once, at its first matched part).
    pairs = {}
    for norm_idx, heard_idx in raw_pairs.items():
        owner = owners[norm_idx]
        if owner not in pairs:
            pairs[owner] = heard_idx
    matched_owners = {owners[i] for i in raw_pairs}
    # per-unit aligned heard indexes; bracket groups need half (Cycle 43)
    unit_heard = {i: [] for i in range(len(units))}
    for norm_idx, heard_idx in raw_pairs.items():
        unit_heard[expected[owners[norm_idx]][0]].append(heard_idx)
    unit_norm_counts = {i: 0 for i in range(len(units))}
    for norm_idx, owner in enumerate(owners):
        unit_norm_counts[expected[owner][0]] += 1
    unit_aligned = {}
    aligned_tokens = 0
    for unit_idx, unit in enumerate(units):
        matched = len(unit_heard[unit_idx])
        ok = matched > 0 and (not unit["bracket"]
                              or matched * 2 >= unit_norm_counts[unit_idx])
        unit_aligned[unit_idx] = ok
        if ok:
            aligned_tokens += matched
    total = len(expected_norms)
    # per-line coverage
    line_totals, line_aligned = {}, {}
    for norm_idx, owner in enumerate(owners):
        unit_idx = expected[owner][0]
        line_index = units[unit_idx]["line_index"]
        line_totals[line_index] = line_totals.get(line_index, 0) + 1
        if unit_aligned[unit_idx] and norm_idx in raw_pairs:
            line_aligned[line_index] = line_aligned.get(line_index, 0) + 1
    weak = None
    for line_index in sorted(line_totals):
        ratio = line_aligned.get(line_index, 0) / line_totals[line_index]
        if ratio < LINE_COVERAGE_MIN:
            weak = (line_index, ratio)
            break
    coverage = aligned_tokens / total if total else 0.0
    if weak is not None or coverage < COVERAGE_MIN:
        if weak is not None:
            line_index, ratio = weak
            detail = (f"line {line_index + 1} aligned only "
                      f"{ratio:.0%} of its words")
        else:
            # name the weakest line even when only the total fails
            line_index = min(
                line_totals,
                key=lambda li: line_aligned.get(li, 0) / line_totals[li])
            detail = (f"only {coverage:.0%} of script words aligned "
                      f"(weakest: line {line_index + 1})")
        raise PackError(
            f"caption alignment failed: {detail} — check the narration "
            "really reads this episode (bring-your-own path), or fix the "
            "`spoken` field / pronunciations.json so the script matches "
            "the audio; no timings were written"
        )
    # chunk window check (Cycle 39)
    if chunks:
        line_chunk = {}
        for chunk in chunks.get("chunks", []):
            for line_index in chunk["line_indices"]:
                line_chunk[line_index] = chunk
        for unit_idx, unit in enumerate(units):
            if not unit_aligned[unit_idx]:
                continue
            chunk = line_chunk.get(unit["line_index"])
            if chunk is None:
                continue
            for heard_idx in unit_heard[unit_idx]:
                word = heard[heard_idx]
                if word["start"] < chunk["start"] - CHUNK_TOLERANCE \
                        or word["end"] > chunk["end"] + CHUNK_TOLERANCE:
                    raise PackError(
                        f"caption alignment failed: line "
                        f"{unit['line_index'] + 1} word {word['word']!r} at "
                        f"{word['start']:.2f}-{word['end']:.2f}s falls "
                        f"outside its voice chunk "
                        f"{chunk['start']:.2f}-{chunk['end']:.2f}s — the "
                        "audio does not match the script; no timings were "
                        "written"
                    )
    # unit spans; unaligned units interpolate between neighbours
    spans = []
    for unit_idx, unit in enumerate(units):
        if unit_aligned[unit_idx]:
            idxs = sorted(unit_heard[unit_idx])
            spans.append([heard[idxs[0]]["start"], heard[idxs[-1]]["end"]])
        else:
            spans.append(None)
    for i, span in enumerate(spans):
        if span is not None:
            continue
        prev_end = next((spans[k][1] for k in range(i - 1, -1, -1)
                         if spans[k]), 0.0)
        next_start = next((spans[k][0] for k in range(i + 1, len(spans))
                           if spans[k]), duration)
        # share the gap evenly among consecutive unaligned units
        run = [k for k in range(len(spans)) if spans[k] is None
               and all(spans[x] is None
                       for x in range(min(i, k), max(i, k) + 1))]
        position = run.index(i)
        step = max(0.04, (next_start - prev_end) / (len(run) + 1))
        start = prev_end + step * (position + 0.5)
        spans[i] = [start, start + step * 0.8]
    # monotonic, non-overlapping, inside the narration
    words = []
    cursor = 0.0
    for unit_idx, unit in enumerate(units):
        start, end = spans[unit_idx]
        start = max(cursor, min(start, max(0.0, duration - 0.04)))
        end = max(start + 0.04, min(end, duration))
        if end <= start:
            end = start + 0.04
        words.append({"word": unit["display"],
                      "start": round(start, 3), "end": round(end, 3),
                      "line_index": unit["line_index"]})
        cursor = end
    # line windows from first aligned word (Cycle 39)
    line_starts = []
    for line_index in range(len(episode.get("lines", []))):
        starts = [heard[h]["start"]
                  for unit_idx, unit in enumerate(units)
                  if unit["line_index"] == line_index
                  and unit_aligned[unit_idx]
                  for h in unit_heard[unit_idx]]
        line_starts.append(0.0 if line_index == 0
                           else (min(starts) if starts else duration))
    lines = []
    for line_index, start in enumerate(line_starts):
        end = (line_starts[line_index + 1]
               if line_index + 1 < len(line_starts) else duration)
        lines.append({"line_index": line_index,
                      "start": round(start, 3), "end": round(end, 3)})
    return {"words": words}, {"lines": lines}


def run_captions(episode, table, wav_path, chunks, model_override=None,
                 heard=None, models_dir=None):
    """Transcribe (unless heard injected) and align. Returns
    (timings, lines, duration)."""
    duration = probe_duration(wav_path)
    if heard is None:
        model_dir = resolve_model_dir(model_override, models_dir)
        heard = transcribe(wav_path, model_dir)
    timings, lines = build_timings(episode, table, heard, duration, chunks)
    return timings, lines, duration


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(description="Caption timings stage.")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--chunks", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--pronunciations", default=None)
    args = parser.parse_args(argv)
    try:
        resolve_model_dir(args.model)  # Cycle 51: fail before any work
        episode, errors, warnings = load_and_validate(args.episode)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            return 1
        table, _path = pronunciations_for_episode(
            args.episode, args.pronunciations)
        chunks = None
        if args.chunks:
            from _common import strict_load_json
            chunks = strict_load_json(args.chunks)
        timings, lines, _duration = run_captions(
            episode, table, args.wav, chunks, args.model)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json(out_dir / "timings.json", timings)
        write_json(out_dir / "lines.json", lines)
        print(f"OK {out_dir / 'timings.json'}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
