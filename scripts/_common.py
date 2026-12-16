"""Shared core for faceless-shorts-skill.

One strict JSON loader, one validator, one character/pose loader, one
ffmpeg runner/preflight, caption chunking and metadata writing live
here so every public command speaks the same dialect (Cycles 38-64).
Standard library only; Pillow is imported lazily by render code.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_JSON_BYTES = 1024 * 1024


class PackError(Exception):
    """A named, expected failure: message is '<what> — <fix>'."""


def setup_io() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="surrogateescape")
            except (ValueError, OSError):
                pass


def fail(message: str) -> "SystemExit":
    print(f"error: {message}", file=sys.stderr)
    return SystemExit(1)


def guard_pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
    except ImportError:
        raise fail(
            "Pillow is not installed — run the README quickstart "
            "(create .venv, then install requirements.txt with the venv python)"
        )
    return Image, ImageDraw, ImageFont, ImageFilter


# ---------------------------------------------------------------- strict JSON

def _no_constant(value):
    raise ValueError(f"constant {value} is not allowed in JSON here")


def strict_load_json(path):
    """Load one JSON file strictly (Cycle 58). Raises PackError."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise PackError(f"{path} does not exist — check the path and run again")
    except OSError as exc:
        raise PackError(f"cannot read {path} ({exc.strerror or exc}) — check permissions")
    if len(raw) > MAX_JSON_BYTES:
        raise PackError(
            f"{path} is {len(raw)} bytes, over the 1 MiB limit — "
            "split or trim the file; episode files are small by design"
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise PackError(
            f"{path} is not valid UTF-8 (byte {exc.start}) — "
            "re-save it as UTF-8 in your editor"
        )

    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise PackError(
                    f"{path}: duplicate key {key!r} — remove one; "
                    "plain JSON would silently keep only the last value"
                )
            obj[key] = value
        return obj

    try:
        data = json.loads(
            text, object_pairs_hook=no_duplicates, parse_constant=_no_constant
        )
    except PackError:
        raise
    except RecursionError:
        raise PackError(f"{path} is nested absurdly deep — flatten the JSON")
    except ValueError as exc:
        raise PackError(f"{path} is not valid JSON ({exc}) — fix the syntax and re-run")
    return _nfc(data)


def _nfc(value):
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, list):
        return [_nfc(v) for v in value]
    if isinstance(value, dict):
        return {unicodedata.normalize("NFC", k): _nfc(v) for k, v in value.items()}
    return value


def write_text(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def write_json(path, data) -> None:
    write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


# ---------------------------------------------------------------- high-risk

_NUMBER_WORDS = {
    "zero", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
    "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
    "thousand", "million", "billion", "trillion", "dozen",
}
_MULTIPLIERS = {"half", "twice", "double", "doubled", "triple", "tripled", "quarter"}
_SUPERLATIVES = {
    "first", "largest", "fastest", "biggest", "oldest", "newest",
    "smallest", "highest", "lowest", "best", "worst", "deadliest",
    "strongest", "record-breaking", "all-time", "unprecedented",
}
_CAUSAL = [
    "causes", "caused", "causing", "proves", "proved", "leads to",
    "led to", "results in", "resulted in", "due to", "because of",
]
_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec",
}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")


def high_risk_reason(text: str):
    """Return why text is a high-risk claim, or None (Cycle 47)."""
    if re.search(r"\d", text):
        return "contains a digit"
    if "%" in text or "$" in text or "€" in text or "£" in text:
        return "contains a percent or currency sign"
    if re.search(r'"[^"]+"', text) or re.search(r"“[^”]+”", text):
        return "contains a quoted claim"
    lowered = " " + text.lower() + " "
    for phrase in _CAUSAL:
        if f" {phrase} " in lowered or f" {phrase}," in lowered:
            return f"contains the causal phrase {phrase!r}"
    words = [w.lower().strip("'-") for w in _WORD_RE.findall(text)]
    for word in words:
        if word in _NUMBER_WORDS:
            return f"contains the number word {word!r}"
        if word in _MULTIPLIERS:
            return f"contains the multiplier {word!r}"
        if word in _SUPERLATIVES:
            return f"contains the superlative {word!r}"
    # month name next to a number (digit case already caught; spelled too)
    for i, word in enumerate(words):
        if word in _MONTHS:
            neighbours = words[max(0, i - 1):i] + words[i + 1:i + 2]
            if any(n in _NUMBER_WORDS or n == "one" for n in neighbours):
                return "contains a month next to a number"
    return None


def _is_numeric_token(token: str) -> bool:
    if re.search(r"\d", token) or "%" in token or "$" in token or "€" in token or "£" in token:
        return True
    words = [w.lower().strip("'-.,") for w in _WORD_RE.findall(token)]
    return any(w in _NUMBER_WORDS or w == "one" for w in words)


# ---------------------------------------------------------------- charset

_SAFE_SYMBOLS = set("“”‘’–—…•°×÷$€£¥¢≤≥")
_LETTER_RANGES = [
    (0x0041, 0x005A), (0x0061, 0x007A),          # Basic Latin
    (0x00C0, 0x00FF),                            # Latin-1 letters
    (0x0100, 0x024F),                            # Latin Extended-A/B
    (0x1E00, 0x1EFF),                            # Latin Extended Additional
    (0x0370, 0x03FF),                            # Greek
    (0x0400, 0x04FF), (0x0500, 0x052F),          # Cyrillic + Extended
    (0x0980, 0x09FF),                            # Bengali (Hind Siliguri)
]


def _letter_allowed(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _LETTER_RANGES)


def charset_errors(text: str, where: str):
    errors, warnings = [], []
    for ch in text:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if 0x1F000 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF or cp in (0xFE0F, 0x20E3):
            errors.append(
                f"{where}: emoji/pictograph {ch!r} (U+{cp:04X}) cannot render in the "
                "bundled font — remove it; emoji belong in the title or description"
            )
        elif cat in ("Cc", "Cf", "Zl", "Zp", "Cs", "Co"):
            errors.append(
                f"{where}: control/format character U+{cp:04X} — remove it "
                "(no newlines, tabs, zero-width or bidi controls in rendered text)"
            )
        elif cat.startswith("L") and not _letter_allowed(ch):
            errors.append(
                f"{where}: letter {ch!r} (U+{cp:04X}) is outside the bundled font "
                "coverage (Inter + Hind Siliguri) — transliterate into Latin or Bengali"
            )
        elif cp > 127 and ch not in _SAFE_SYMBOLS and not cat.startswith(("L", "M")):
            warnings.append(
                f"{where}: symbol {ch!r} (U+{cp:04X}) may not exist in the bundled "
                "Inter — check a rendered frame for a tofu box"
            )
    return errors, warnings


# ---------------------------------------------------------------- spoken units

def parse_spoken(spoken: str, where: str):
    """Return (units, errors). A bracketed group is ONE unit (Cycle 43)."""
    errors = []
    units = []
    i, n = 0, len(spoken)
    while i < n:
        ch = spoken[i]
        if ch.isspace():
            i += 1
        elif ch == "[":
            j = spoken.find("]", i)
            if j == -1:
                errors.append(f"{where}: unbalanced '[' in spoken — close the bracketed expansion")
                break
            inner = spoken[i + 1:j]
            if "[" in inner:
                errors.append(f"{where}: nested brackets in spoken — one bracket level only")
            words = inner.split()
            if not words:
                errors.append(f"{where}: empty brackets in spoken — put the expansion inside")
            elif len(words) == 1:
                errors.append(
                    f"{where}: bracketed single word {inner!r} — brackets are only for "
                    "expanding one display token into several spoken words"
                )
            units.append(("bracket", inner.strip()))
            i = j + 1
            # trailing sentence punctuation belongs to the bracketed token,
            # e.g. spoken "[twenty twenty-six]." is still ONE unit
            while i < n and spoken[i] in ".,;:!?":
                i += 1
        elif ch == "]":
            errors.append(f"{where}: unbalanced ']' in spoken — remove it or open a bracket")
            i += 1
        else:
            j = i
            while j < n and not spoken[j].isspace() and spoken[j] not in "[]":
                j += 1
            units.append(("word", spoken[i:j]))
            i = j
    return units, errors


def spoken_token_count(line: dict) -> int:
    spoken = line.get("spoken") or line.get("text") or ""
    return len(spoken.replace("[", " ").replace("]", " ").split())


# ---------------------------------------------------------------- validator

EPISODE_FIELDS = {"schema_version", "topic", "date_window", "title", "lines",
                  "sources", "tags", "hashtags", "end_card_line"}
SOURCE_FIELDS = {"id", "title", "publisher", "url", "published_at",
                 "accessed_at", "tier"}
LINE_FIELDS = {"text", "spoken", "kind", "source_ids", "evidence", "pose",
               "placement", "pill"}
PILL_FIELDS = {"text", "source_ids"}


def _unknown(obj, allowed, where, errors):
    for key in sorted(set(obj) - allowed):
        errors.append(
            f"{where}: unknown field {key!r} — allowed fields are "
            f"{', '.join(sorted(allowed))}; a typo must fail loudly, not be ignored"
        )


def _parse_date(value):
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def normalise_url(url: str) -> str:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port
    if (scheme, port) in (("http", 80), ("https", 443)):
        port = None
    netloc = host + (f":{port}" if port else "")
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def _publisher_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _sources_satisfy(ids, sources_by_id):
    """True if ids give one primary or two independent secondaries."""
    chosen = [sources_by_id[i] for i in ids if i in sources_by_id]
    if any(s.get("tier") == "primary" for s in chosen):
        return True
    secondaries = [s for s in chosen if s.get("tier") == "secondary"]
    for a in range(len(secondaries)):
        for b in range(a + 1, len(secondaries)):
            sa, sb = secondaries[a], secondaries[b]
            if (_publisher_key(sa.get("publisher", "")) != _publisher_key(sb.get("publisher", ""))
                    and (urlsplit(sa.get("url", "")).hostname or "")
                    != (urlsplit(sb.get("url", "")).hostname or "")):
                return True
    return False


def validate_episode(data):
    """Return (errors, warnings): lists of strings naming line + fix."""
    errors, warnings = [], []
    if not isinstance(data, dict):
        return ["episode: top level must be a JSON object — see episode.schema.json"], []
    _unknown(data, EPISODE_FIELDS, "episode", errors)
    if data.get("schema_version") != 1:
        errors.append(
            f"episode: schema_version must be 1, got {data.get('schema_version')!r} — "
            "set \"schema_version\": 1"
        )
    for field in ("topic", "date_window", "title"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            errors.append(f"episode: {field} must be a non-empty string")
    title = data.get("title") if isinstance(data.get("title"), str) else ""
    if len(title) > 60:
        warnings.append(f"episode: title is {len(title)} characters — keep it at most 60")
    for field in ("title",):
        if "<" in title or ">" in title:
            errors.append(f"episode: {field} must not contain angle brackets — YouTube rejects them")
    for field in ("tags", "hashtags"):
        value = data.get(field, [])
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            errors.append(f"episode: {field} must be a list of strings")
            value = []
        for v in value:
            if "<" in v or ">" in v:
                errors.append(f"episode: {field} entry {v!r} must not contain angle brackets")
            if field == "hashtags" and v.startswith("#"):
                errors.append(
                    f"episode: hashtag {v!r} must not start with # — metadata adds it"
                )
    end_card = data.get("end_card_line")
    if end_card is not None:
        if not isinstance(end_card, str):
            errors.append("episode: end_card_line must be a string")
        else:
            e, w = charset_errors(end_card, "episode end_card_line")
            errors += e; warnings += w
            if "<" in end_card or ">" in end_card:
                errors.append("episode: end_card_line must not contain angle brackets")

    # ---- sources
    sources = data.get("sources")
    if not isinstance(sources, list):
        errors.append("episode: sources must be a list")
        sources = []
    sources_by_id = {}
    seen_urls = {}
    for idx, src in enumerate(sources):
        where = f"source {idx + 1}"
        if not isinstance(src, dict):
            errors.append(f"{where}: must be an object")
            continue
        _unknown(src, SOURCE_FIELDS, where, errors)
        sid = src.get("id")
        if not isinstance(sid, str) or not sid.strip():
            errors.append(f"{where}: id must be a non-empty string")
            continue
        where = f"source {sid!r}"
        if sid in sources_by_id:
            errors.append(f"{where}: duplicate source id — give each source a unique id")
        sources_by_id[sid] = src
        for field in ("title", "publisher"):
            if not isinstance(src.get(field), str) or not src[field].strip():
                errors.append(f"{where}: {field} must be a non-empty string")
        publisher = src.get("publisher") if isinstance(src.get("publisher"), str) else ""
        if "<" in publisher or ">" in publisher:
            errors.append(f"{where}: publisher must not contain angle brackets")
        url = src.get("url")
        if not isinstance(url, str) or not url.strip():
            errors.append(f"{where}: url must be a non-empty string")
        else:
            parts = urlsplit(url)
            if (parts.scheme not in ("http", "https") or not parts.hostname
                    or parts.username or parts.password
                    or any(c.isspace() for c in url) or "<" in url or ">" in url):
                errors.append(
                    f"{where}: malformed URL {url!r} — use an http(s) URL with a "
                    "hostname, no credentials, no whitespace, no angle brackets"
                )
            else:
                norm = normalise_url(url)
                if norm in seen_urls and seen_urls[norm] != sid:
                    errors.append(
                        f"{where}: same URL as source {seen_urls[norm]!r} under two ids — "
                        "one article counts as ONE source; find genuinely separate "
                        "reporting or a primary source"
                    )
                seen_urls.setdefault(norm, sid)
        if src.get("tier") not in ("primary", "secondary"):
            errors.append(f"{where}: tier must be 'primary' or 'secondary'")
        accessed = _parse_date(src.get("accessed_at"))
        if accessed is None:
            errors.append(f"{where}: accessed_at must be a date like 2026-12-13")
        published_raw = src.get("published_at")
        if published_raw is not None and _parse_date(published_raw) is None:
            errors.append(
                f"{where}: published_at must be a date like 2026-12-13, "
                "or null when the page shows no date (never invent one)"
            )
        # stale breaking-news warning
        breaking = "breaking" in (str(data.get("date_window", "")) + " "
                                  + str(data.get("topic", ""))).lower()
        published = _parse_date(published_raw) if published_raw else None
        if breaking and published and accessed and (accessed - published).days > 7:
            warnings.append(
                f"{where}: published {(accessed - published).days} days before access "
                "on a breaking-news episode — check for a newer source"
            )

    # ---- lines
    lines = data.get("lines")
    if not isinstance(lines, list) or not lines:
        errors.append("episode: lines must be a non-empty list — write the script lines")
        lines = lines if isinstance(lines, list) else []
    cited = set()
    total_tokens = 0
    for idx, line in enumerate(lines):
        where = f"line {idx + 1}"
        if not isinstance(line, dict):
            errors.append(f"{where}: must be an object")
            continue
        _unknown(line, LINE_FIELDS, where, errors)
        text = line.get("text")
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{where}: text must be a non-empty string")
            text = text if isinstance(text, str) else ""
        if "[" in text or "]" in text:
            errors.append(
                f"{where}: square brackets belong in spoken, not text — "
                "captions display text exactly"
            )
        spoken = line.get("spoken", text)
        if not isinstance(spoken, str) or not spoken.strip():
            errors.append(f"{where}: spoken must be a non-empty string")
            spoken = text
        kind = line.get("kind", "fact")
        if kind not in ("fact", "framing", "attributed"):
            errors.append(f"{where}: kind must be fact, framing or attributed")
        placement = line.get("placement", "hero")
        if placement not in ("hero", "side"):
            errors.append(f"{where}: placement must be hero or side")
        if "pose" in line and not isinstance(line["pose"], str):
            errors.append(f"{where}: pose must be a string")
        source_ids = line.get("source_ids", [])
        if not isinstance(source_ids, list) or not all(isinstance(s, str) for s in source_ids):
            errors.append(f"{where}: source_ids must be a list of source id strings")
            source_ids = []
        for sid in source_ids:
            cited.add(sid)
            if sid not in sources_by_id:
                errors.append(f"{where}: unknown source_id {sid!r} — add it to sources or fix the id")
        evidence = line.get("evidence", "")
        if not isinstance(evidence, str):
            errors.append(f"{where}: evidence must be a string")
            evidence = ""
        if kind in ("fact", "attributed"):
            if not source_ids:
                errors.append(
                    f"{where}: {kind} line has no source_ids — map it to a source "
                    "in the ledger, or relabel it framing if it makes no claim"
                )
            if not evidence.strip():
                errors.append(
                    f"{where}: {kind} line has no evidence note — write one line on "
                    "what the source actually says"
                )
        reason = high_risk_reason(text)
        if reason:
            if not evidence.strip():
                errors.append(
                    f"{where}: high-risk claim ({reason}) needs an evidence note "
                    "whatever its kind — write what the source actually says"
                )
            if not _sources_satisfy(source_ids, sources_by_id):
                errors.append(
                    f"{where}: high-risk claim ({reason}) needs one primary source "
                    "or two independent secondary sources (distinct publishers and "
                    f"hostnames); cited: {source_ids or 'none'} — add a primary "
                    "source or genuinely separate reporting"
                )
        # spoken/display mapping
        units, unit_errors = parse_spoken(spoken, where)
        errors += unit_errors
        display_tokens = text.split()
        if not unit_errors and len(units) != len(display_tokens):
            errors.append(
                f"{where}: spoken has {len(units)} units but text has "
                f"{len(display_tokens)} tokens — bracket expansions so each spoken "
                'unit maps to one caption token, e.g. text "It cost $183 in 2026." '
                'spoken "It cost [a hundred and eighty-three dollars] in '
                '[twenty twenty-six]."'
            )
        elif not unit_errors:
            for (unit_kind, unit_text), token in zip(units, display_tokens):
                if unit_kind == "bracket":
                    inner_reason = high_risk_reason(unit_text)
                    if inner_reason and not _is_numeric_token(token):
                        errors.append(
                            f"{where}: bracketed spoken expansion {unit_text!r} "
                            f"({inner_reason}) maps to display token {token!r}, which "
                            "is not numeric — no number claim may exist in the audio "
                            "that the captions do not show"
                        )
        # charset
        for field_name, value in (("text", text),
                                  ("spoken", spoken.replace("[", "").replace("]", ""))):
            e, w = charset_errors(value, f"{where} {field_name}")
            errors += e; warnings += w
        # spoken style warnings
        if re.search(r"\d|\$|%", spoken):
            warnings.append(
                f"{where}: spoken contains digits/$/% — write numbers as spoken "
                "words so the voice reads them naturally"
            )
        if re.search(r"\b[A-Z]{2,}\b", spoken):
            warnings.append(f"{where}: spoken contains an all-caps acronym — check how the voice reads it")
        # size
        tokens = spoken_token_count(line)
        total_tokens += tokens
        if tokens > 30:
            errors.append(
                f"{where}: {tokens} spoken tokens, over the 30-token line limit — "
                "split the line (voice chunks never split a line)"
            )
        elif tokens > 16:
            warnings.append(f"{where}: {tokens} spoken tokens — captions get dense; consider splitting")
        # pill
        pill = line.get("pill")
        if pill is not None:
            if isinstance(pill, str):
                errors.append(
                    f"{where}: pill must be an object, not a string — use "
                    '{"text": "...", "source_ids": [...]} so a numbered pill '
                    "carries its sources"
                )
            elif not isinstance(pill, dict):
                errors.append(f"{where}: pill must be an object with text and source_ids")
            else:
                _unknown(pill, PILL_FIELDS, f"{where} pill", errors)
                pill_text = pill.get("text")
                if not isinstance(pill_text, str) or not pill_text.strip():
                    errors.append(f"{where} pill: text must be a non-empty string")
                    pill_text = ""
                pill_ids = pill.get("source_ids", [])
                if not isinstance(pill_ids, list) or not all(isinstance(s, str) for s in pill_ids):
                    errors.append(f"{where} pill: source_ids must be a list of source id strings")
                    pill_ids = []
                for sid in pill_ids:
                    cited.add(sid)
                    if sid not in sources_by_id:
                        errors.append(f"{where} pill: unknown source_id {sid!r}")
                e, w = charset_errors(pill_text, f"{where} pill")
                errors += e; warnings += w
                if len(pill_text) > 24:
                    warnings.append(
                        f"{where} pill: {len(pill_text)} characters, over 24 — it will "
                        "shrink toward unreadable; reword it shorter"
                    )
                pill_reason = high_risk_reason(pill_text)
                if pill_reason:
                    if not _sources_satisfy(pill_ids, sources_by_id):
                        errors.append(
                            f"{where} pill: high-risk pill ({pill_reason}) needs one "
                            "primary source or two independent secondary sources in "
                            f"its own source_ids; cited: {pill_ids or 'none'}"
                        )
                    missing = [s for s in source_ids if s not in pill_ids]
                    if missing:
                        errors.append(
                            f"{where} pill: numbered pill source_ids must include the "
                            f"line's sources {source_ids}; missing {missing}"
                        )
    if total_tokens > 360:
        errors.append(
            f"episode: {total_tokens} spoken tokens, over the 360-token limit — "
            "cut lines (that approaches the 3-minute Shorts ceiling)"
        )
    if lines:
        if len(lines) < 5 or len(lines) > 12:
            warnings.append(f"episode: {len(lines)} lines — the editorial band is 5-12 lines")
        if total_tokens < 50 or total_tokens > 120:
            warnings.append(
                f"episode: {total_tokens} spoken tokens — the editorial band is 50-120"
            )
    for sid in sources_by_id:
        if sid not in cited:
            errors.append(
                f"source {sid!r}: never cited by any line or pill (orphan source) — "
                "cite it where it supports a claim, or remove it"
            )
    return errors, warnings


def load_and_validate(path):
    data = strict_load_json(path)
    errors, warnings = validate_episode(data)
    return data, errors, warnings


# ---------------------------------------------------------------- character

CHARACTER_FIELDS = {"anchor", "accent_color", "voice_preset", "allow_flip",
                    "channel_name"}
VOICE_PRESETS = ("af_heart", "af_bella", "bf_emma", "am_michael")
DEFAULT_ACCENT = "#FFD23F"


def load_character_config(folder):
    """Shared character.json loader (Cycle 49). Raises PackError."""
    folder = Path(folder)
    config = {
        "anchor": "bottom-centre",
        "accent_color": DEFAULT_ACCENT,
        "voice_preset": "af_heart",
        "allow_flip": False,
        "channel_name": "YOUR CHANNEL",
    }
    path = folder / "character.json"
    if not path.exists():
        return config
    data = strict_load_json(path)
    if not isinstance(data, dict):
        raise PackError(f"{path}: character.json must be a JSON object — see README")
    unknown = sorted(set(data) - CHARACTER_FIELDS)
    if unknown:
        raise PackError(
            f"{path}: unknown field(s) {', '.join(unknown)} — allowed fields are "
            f"{', '.join(sorted(CHARACTER_FIELDS))}; a typo must not silently do nothing"
        )
    if "anchor" in data:
        if data["anchor"] != "bottom-centre":
            raise PackError(
                f"{path}: anchor {data['anchor']!r} is not supported — v1 only "
                "supports \"bottom-centre\""
            )
    if "accent_color" in data:
        value = data["accent_color"]
        if not isinstance(value, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", value):
            raise PackError(
                f"{path}: accent_color must match #RRGGBB exactly (got {value!r}) — "
                "no #RGB, colour names or rgb()"
            )
        config["accent_color"] = value.upper()
    if "voice_preset" in data:
        if data["voice_preset"] not in VOICE_PRESETS:
            raise PackError(
                f"{path}: voice_preset must be one of {', '.join(VOICE_PRESETS)} "
                f"(got {data['voice_preset']!r})"
            )
        config["voice_preset"] = data["voice_preset"]
    if "allow_flip" in data:
        if not isinstance(data["allow_flip"], bool):
            raise PackError(
                f"{path}: allow_flip must be a JSON boolean true/false "
                f"(got {data['allow_flip']!r} — the string \"false\" is truthy)"
            )
        config["allow_flip"] = data["allow_flip"]
    if "channel_name" in data:
        value = data["channel_name"]
        if not isinstance(value, str) or not value.strip() or len(value) > 40:
            raise PackError(
                f"{path}: channel_name must be a non-empty string of at most "
                "40 characters"
            )
        e, _w = charset_errors(value, f"{path} channel_name")
        if e:
            raise PackError(e[0])
        config["channel_name"] = value
    return config


def load_pose(path, required=False):
    """Shared pose loader (Cycle 55).

    Returns (image_or_None, trimmed_size, warnings). Raises PackError
    for corrupt/oversized/invisible-required poses.
    """
    Image, _d, _f, _filter = guard_pillow()
    path = Path(path)
    warnings = []
    try:
        img = Image.open(path)
    except Exception:
        raise PackError(f"{path}: cannot read this image — re-export it as PNG")
    width, height = img.size
    if width * height > 16_777_216 or width > 8192 or height > 8192:
        img.close()
        raise PackError(
            f"{path}: {width}x{height} is over the pose size limit — export at "
            "most ~4096 px tall (hero display max is 1000 px)"
        )
    if getattr(img, "n_frames", 1) > 1:
        warnings.append(f"{path.name}: animated image — using the first frame only")
        try:
            img.seek(0)
        except Exception:
            pass
    try:
        img.load()
    except Exception:
        raise PackError(f"{path}: corrupt or truncated image — re-export it as PNG")
    rgba = img.convert("RGBA")
    img.close()
    alpha = rgba.getchannel("A")
    bbox = alpha.point(lambda a: 255 if a > 8 else 0).getbbox()
    if bbox is None:
        if required:
            raise PackError(
                f"{path}: fully transparent — the character would be invisible; "
                "export the artwork with visible pixels"
            )
        warnings.append(f"{path.name}: fully transparent — treating as missing, using main")
        return None, None, warnings
    trimmed = rgba.crop(bbox)
    trimmed_size = trimmed.size
    # downscale stored copy to at most 1684x2000, keep original size maths
    if trimmed.width > 1684 or trimmed.height > 2000:
        scale = min(1684 / trimmed.width, 2000 / trimmed.height)
        stored = trimmed.resize(
            (max(1, round(trimmed.width * scale)),
             max(1, round(trimmed.height * scale))),
            Image.LANCZOS,
        )
    else:
        stored = trimmed
    return stored, trimmed_size, warnings


# ---------------------------------------------------------------- colour

def hex_to_rgb(value: str):
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def _luminance(rgb):
    def channel(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast_ratio(rgb_a, rgb_b) -> float:
    la, lb = _luminance(rgb_a), _luminance(rgb_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def pill_text_colour(accent_hex: str):
    accent = hex_to_rgb(accent_hex)
    black = contrast_ratio(accent, (0, 0, 0))
    white = contrast_ratio(accent, (255, 255, 255))
    return (0, 0, 0) if black >= white else (255, 255, 255)


def highlight_colour(accent_hex: str):
    accent = hex_to_rgb(accent_hex)
    if contrast_ratio(accent, hex_to_rgb("#1E2A4A")) >= 4.5:
        return accent
    return hex_to_rgb(DEFAULT_ACCENT)


# ---------------------------------------------------------------- captions

_PUNCT_SPLIT = re.compile(r"[^.!?,;:]+[.!?,;:]?")


def _display_word(word: str) -> str:
    return word.strip(".,;:!?").upper()


def chunk_line(words):
    """Chunk one line's display words (Cycle 34). Returns list of
    lists of word indexes into `words`."""
    # split into punctuation segments (indexes)
    segments = []
    current = []
    for i, word in enumerate(words):
        current.append(i)
        if word.rstrip("\"'”’").endswith((".", ",", ";", ":", "!", "?")):
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    chunks = []
    for segment in segments:
        chunks.extend(_chunk_segment(words, segment))
    return chunks


def _chunk_segment(words, segment):
    def text_of(idxs):
        return " ".join(_display_word(words[i]) for i in idxs)

    n = len(segment)
    if n <= 4 and len(text_of(segment)) <= 24:
        return [segment]
    count = max(1, math.ceil(n / 3))
    while True:
        base, extra = divmod(n, count)
        sizes = [base + 1] * extra + [base] * (count - extra)
        sizes = [s for s in sizes if s > 0]
        parts, pos = [], 0
        for size in sizes:
            parts.append(segment[pos:pos + size])
            pos += size
        if all(len(text_of(p)) <= 24 or len(p) == 1 for p in parts):
            return parts
        if count >= n:
            return [[i] for i in segment]
        count += 1


# ---------------------------------------------------------------- metadata

def build_metadata(episode: dict) -> str:
    """Publish-metadata text (Cycle 37/38). Sources always emitted;
    no flag omits them. Limits error, never truncate."""
    title = episode.get("title", "")
    if "<" in title or ">" in title:
        raise PackError(
            "episode title contains angle brackets — remove them; "
            "YouTube rejects angle brackets in metadata"
        )
    if len(title) > 60:
        raise PackError(
            f"episode title is {len(title)} characters, over the 60-character "
            "metadata limit — shorten the title; metadata never truncates silently"
        )
    lines = episode.get("lines", [])
    hook = lines[0].get("text", "") if lines else ""
    hashtags = episode.get("hashtags") or []
    if len(hashtags) > 5:
        raise PackError(
            f"{len(hashtags)} hashtags, over the cap of 5 — keep at most 5 "
            "(YouTube ignores all of them past 60; 5 is this pack's cap)"
        )
    description_lines = [hook, "", "Sources:"]
    for src in episode.get("sources", []):
        description_lines.append(
            f"- {src.get('publisher', '')}: {src.get('title', '')} — {src.get('url', '')}")
    if hashtags:
        description_lines.append("")
        description_lines.append(" ".join("#" + h.lstrip("#") for h in hashtags))
    description = "\n".join(description_lines)
    if len(description.encode("utf-8")) > 5000:
        raise PackError(
            f"description is {len(description.encode('utf-8'))} UTF-8 bytes, over "
            "YouTube's 5,000-byte limit — shorten the hook or source titles; "
            "metadata never truncates silently"
        )
    tags = episode.get("tags") or []
    counted = sum(len(t) + (2 if " " in t else 0) for t in tags)
    counted += max(0, len(tags) - 1)  # commas between tags
    if counted > 500:
        raise PackError(
            f"tags count to {counted} characters (commas and implied quotes "
            "around spaced tags included), over YouTube's 500 limit — trim the "
            "tag list; metadata never truncates silently"
        )
    out = [
        f"Title: {title}",
        "",
        "Description:",
        description,
        "",
        "Tags: " + ", ".join(tags),
        "",
        "UPLOAD CHECKLIST (do not paste)",
        "1. AI-use disclosure: tick Yes in YouTube Studio if the voice "
        "imitates a real person, any scene looks photorealistic, or AI music "
        "is the focus. A generic synthetic narrator reading your own script "
        "over a cartoon character is not in YouTube's must-disclose list, but "
        "when unsure, disclose — disclosure alone does not limit reach or "
        "monetisation.",
        "2. Confirm every source URL above opens.",
        "3. Confirm the title claim matches the source ledger.",
    ]
    text = "\n".join(out) + "\n"
    if "<" in text or ">" in text:
        raise PackError(
            "metadata would contain angle brackets — remove them from the "
            "title, tags or source fields (YouTube rejects them)"
        )
    return text


# ---------------------------------------------------------------- ffmpeg

_REQUIRED_ENCODERS = ("libx264", "aac", "pcm_s16le")
_REQUIRED_FILTERS = ("loudnorm", "apad", "scale", "aresample")
_REQUIRED_MUXERS = ("mp4",)


def ffmpeg_names(args):
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", *args],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        encoding="utf-8", errors="replace",
    )
    names = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if (len(parts) >= 2 and re.fullmatch(r"[A-Z.]+", parts[0])
                and re.fullmatch(r"[A-Za-z0-9_]+", parts[1])):
            names.add(parts[1])
    return names



def ffmpeg_missing_capabilities(encoders, filters, muxers):
    """Exact-name capability check (Cycle 57): a listing containing
    libx264rgb but not libx264 is missing libx264 — substrings never count."""
    missing = []
    for name in _REQUIRED_ENCODERS:
        if name not in encoders:
            missing.append(f"encoder {name}")
    for name in _REQUIRED_FILTERS:
        if name not in filters:
            missing.append(f"filter {name}")
    for name in _REQUIRED_MUXERS:
        if name not in muxers:
            missing.append(f"muxer {name}")
    return missing


def ffmpeg_install_fix():
    """Fix text for an incapable ffmpeg, Fedora-aware (Cycle 57)."""
    try:
        os_release = Path("/etc/os-release").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        os_release = ""
    if "fedora" in os_release.lower():
        return ("on Fedora the stock ffmpeg-free lacks libx264 — install the "
                "RPM Fusion ffmpeg build instead")
    return "install a full ffmpeg build (https://ffmpeg.org/download.html)"


def ffmpeg_preflight() -> None:
    """Cycle 57: exact capability check before any stage writes."""
    if shutil.which("ffmpeg") is None:
        raise PackError(
            "ffmpeg is not on PATH — install a full ffmpeg build "
            "(https://ffmpeg.org/download.html), then re-run"
        )
    if shutil.which("ffprobe") is None:
        raise PackError("ffprobe is not on PATH — it ships with ffmpeg; reinstall ffmpeg")
    missing = ffmpeg_missing_capabilities(
        ffmpeg_names(["-encoders"]), ffmpeg_names(["-filters"]),
        ffmpeg_names(["-muxers"]))
    if missing:
        raise PackError(
            f"ffmpeg is missing {', '.join(missing)} — "
            f"{ffmpeg_install_fix()}, then re-run"
        )


def run_ffmpeg(args, run_dir, stdin_writer=None, what="ffmpeg"):
    """Shared runner (Cycle 60). stderr to .tmp-ffmpeg.log in run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / ".tmp-ffmpeg.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE if stdin_writer else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        try:
            if stdin_writer is not None:
                try:
                    stdin_writer(proc.stdin)
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except (BrokenPipeError, OSError):
                        pass
            returncode = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise
    if returncode != 0:
        tail = ""
        try:
            tail = log_path.read_bytes()[-4000:].decode("utf-8", errors="replace")
            tail = "\n".join(tail.strip().splitlines()[-10:])
        except OSError:
            pass
        raise PackError(
            f"{what} failed with exit code {returncode} — last log lines:\n{tail}\n"
            "fix the cause above, then re-run the same command"
        )
    return log_path


def probe_duration(path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace",
    )
    try:
        return float(proc.stdout.strip())
    except ValueError:
        raise PackError(f"ffprobe could not read a duration from {path} — is it a valid media file?")

# ---------------------------------------------------------------- session B

import hashlib
import secrets
import time as _time

MODELS_DIR = REPO_ROOT / "models"
SETUP_COMMAND = "python scripts/setup.py"
DOCTOR_COMMAND = "python scripts/doctor.py"


def venv_python():
    if sys.platform.startswith("win"):
        return ".venv\\Scripts\\python"
    return ".venv/bin/python"


def venv_install_command():
    return f"{venv_python()} -m pip install -r requirements.txt"


# Pinned model files (Cycle 52): every file setup installs has an exact
# size + SHA256, verified on every setup run. Sources are the official
# kokoro-onnx GitHub release and the Systran faster-whisper-base.en
# Hugging Face repository. Total 268,345,179 bytes (~256 MiB).
MODEL_FILES = [
    {
        "rel": "kokoro-v1.0.int8.onnx",
        "url": "https://github.com/thewh1teagle/kokoro-onnx/releases/"
               "download/model-files-v1.0/kokoro-v1.0.int8.onnx",
        "size": 92361271,
        "sha256": "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
        "label": "Kokoro int8 voice model",
    },
    {
        "rel": "voices-v1.0.bin",
        "url": "https://github.com/thewh1teagle/kokoro-onnx/releases/"
               "download/model-files-v1.0/voices-v1.0.bin",
        "size": 28214398,
        "sha256": "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
        "label": "Kokoro voice presets",
    },
    {
        "rel": "base.en/model.bin",
        "url": "https://huggingface.co/Systran/faster-whisper-base.en/"
               "resolve/main/model.bin",
        "size": 145216508,
        "sha256": "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef",
        "label": "faster-whisper base.en model",
    },
    {
        "rel": "base.en/config.json",
        "url": "https://huggingface.co/Systran/faster-whisper-base.en/"
               "resolve/main/config.json",
        "size": 2227,
        "sha256": "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb",
        "label": "faster-whisper base.en config",
    },
    {
        "rel": "base.en/tokenizer.json",
        "url": "https://huggingface.co/Systran/faster-whisper-base.en/"
               "resolve/main/tokenizer.json",
        "size": 2128466,
        "sha256": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
        "label": "faster-whisper base.en tokenizer",
    },
    {
        "rel": "base.en/vocabulary.txt",
        "url": "https://huggingface.co/Systran/faster-whisper-base.en/"
               "resolve/main/vocabulary.txt",
        "size": 422309,
        "sha256": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
        "label": "faster-whisper base.en vocabulary",
    },
]
MODEL_TOTAL_BYTES = sum(f["size"] for f in MODEL_FILES)


def python_in_range(version=None):
    version = version or sys.version_info
    return (3, 10) <= (version[0], version[1]) <= (3, 13)


def require_python_range(action):
    """Cycle 66: setup/make refuse outside 3.10-3.13 before any
    download or render (kokoro-onnx has no 3.14 build)."""
    if not python_in_range():
        raise PackError(
            f"{action} needs Python 3.10-3.13 (3.12 recommended); this is "
            f"Python {sys.version_info[0]}.{sys.version_info[1]} — recreate "
            ".venv with Python 3.12 (see the README quickstart), then re-run"
        )


def warn_python_range():
    if not python_in_range():
        print(
            f"warning: Python {sys.version_info[0]}.{sys.version_info[1]} is "
            "outside 3.10-3.13 — this command still runs, but the voice "
            "install needs 3.10-3.13 (3.12 recommended)",
            file=sys.stderr,
        )


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_payload(payload) -> str:
    """SHA256 of a canonical JSON payload (manifest input hashes)."""
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- lock

class LockHeld(PackError):
    pass


def _lock_owner_text(path):
    try:
        raw = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "owner unknown"
    parts = raw.split()
    if len(parts) >= 3:
        return f"pid {parts[1]}, started {parts[2]}"
    return "owner unknown"


def acquire_lock(path):
    """One-writer lock via O_CREAT|O_EXCL (Cycle 54). Returns token."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(8)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise LockHeld(
            f"another run holds the lock {path} ({_lock_owner_text(path)}) — "
            "wait for that run to finish, or if no run is active delete the "
            "lock file and re-run"
        )
    try:
        os.write(fd, f"{token} {os.getpid()} "
                     f"{_time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode("utf-8"))
    finally:
        os.close(fd)
    return token


def release_lock(path, token):
    """Unlink only when the lock still holds this run's token."""
    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    if raw.split()[:1] == [token]:
        try:
            path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------- slug

_WINDOWS_RESERVED = (
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)


def episode_slug(episode_path) -> str:
    """Run-directory slug (Cycle 53)."""
    path = Path(episode_path)
    name = path.parent.name if path.name == "episode.json" else path.stem
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    slug = slug[:60].strip("-")
    if not slug:
        slug = "episode"
    if slug in _WINDOWS_RESERVED:
        slug = slug + "-episode"
    return slug


# ---------------------------------------------------------------- spoken

def line_spoken(line) -> str:
    return line.get("spoken") or line.get("text") or ""


def spoken_units(line):
    """Units mapping spoken -> display tokens (Cycle 43).

    Returns [{display, tokens, bracket}] in order; assumes the
    validator already passed.
    """
    units, errors = parse_spoken(line_spoken(line), "line")
    if errors:
        raise PackError(errors[0])
    display = (line.get("text") or "").split()
    result = []
    for (kind, unit_text), token in zip(units, display):
        result.append({
            "display": token,
            "tokens": unit_text.split(),
            "bracket": kind == "bracket",
        })
    return result


def bracket_stripped_spoken(line) -> str:
    return line_spoken(line).replace("[", "").replace("]", "")


# ---------------------------------------------------------------- pronunciations

_PRON_AFFIX = ".,;:!?()\"“”‘’«»"


def _pron_key_norm(key: str) -> str:
    return unicodedata.normalize("NFC", key).casefold()


def load_pronunciations(path):
    """Shared pronunciations.json loader (Cycle 50).

    `path` may be None (no table) or a path that must exist.
    Returns {normalised_key: replacement}. Raises PackError.
    """
    if path is None:
        return {}
    path = Path(path)
    data = strict_load_json(path)
    if not isinstance(data, dict):
        raise PackError(
            f"{path}: pronunciations must be a JSON object mapping one word "
            "to its spoken replacement, e.g. {\"GIF\": \"jiff\"}"
        )
    table = {}
    originals = {}
    for key, value in data.items():
        if not isinstance(key, str) or not key.strip() or len(key.split()) != 1:
            raise PackError(
                f"{path}: pronunciation key {key!r} must be a single "
                "whitespace-free word"
            )
        if not isinstance(value, str) or not value.strip():
            raise PackError(
                f"{path}: pronunciation for {key!r} must be a non-empty "
                "string — write how the word should sound"
            )
        if any(c in value for c in "[]$%€£") or re.search(r"\d", value):
            raise PackError(
                f"{path}: pronunciation for {key!r} ({value!r}) contains "
                "digits, brackets or a currency/percent sign — a replacement "
                "is pronunciation, not content; put claim words in `spoken` "
                "with a display mapping instead"
            )
        reason = high_risk_reason(value)
        if reason:
            raise PackError(
                f"{path}: pronunciation for {key!r} ({value!r}) {reason} — "
                "no claim may be heard that muted viewers never see; put "
                "claim words in `spoken` with a display mapping instead"
            )
        e, _w = charset_errors(value, f"{path} pronunciation {key!r}")
        if e:
            raise PackError(e[0])
        norm = _pron_key_norm(key)
        if norm in table:
            raise PackError(
                f"{path}: pronunciation keys {originals[norm]!r} and {key!r} "
                "are the same after case normalisation — keep one"
            )
        table[norm] = value
        originals[norm] = key
    return table


def apply_pronunciations(text: str, table: dict):
    """Apply each match once, never recursively (Cycle 50).

    Returns (new_text, used_normalised_keys). Surrounding punctuation
    and bracket syntax are preserved.
    """
    if not table:
        return text, set()
    used = set()
    out_tokens = []
    for token in text.split(" "):
        if not token:
            out_tokens.append(token)
            continue
        lead = ""
        trail = ""
        core = token
        while core.startswith("["):
            lead += "["
            core = core[1:]
        while core.endswith("]"):
            trail = "]" + trail
            core = core[:-1]
        stripped = core.strip(_PRON_AFFIX)
        if stripped:
            start = core.index(stripped)
            lead += core[:start]
            trail = core[start + len(stripped):] + trail
            core = stripped
        norm = _pron_key_norm(core) if core else ""
        if norm in table:
            used.add(norm)
            out_tokens.append(lead + table[norm] + trail)
        else:
            out_tokens.append(token)
    return " ".join(out_tokens), used


def pronunciations_for_episode(episode_path, override=None):
    """Fixed location rule (Cycle 46): beside episode.json, unless
    --pronunciations names another file. Never cwd or repo root."""
    if override is not None:
        return load_pronunciations(override), Path(override)
    beside = Path(episode_path).parent / "pronunciations.json"
    if beside.exists():
        return load_pronunciations(beside), beside
    return {}, None


def prepared_spoken_lines(episode, table):
    """Per-line synthesis text + post-replacement token counts.

    Returns (texts, counts, unused_keys). Raises PackError when a
    line expands past 30 tokens or the episode past 360 (Cycle 50).
    """
    texts, counts, used_all = [], [], set()
    for idx, line in enumerate(episode.get("lines", [])):
        replaced, used = apply_pronunciations(line_spoken(line), table)
        used_all |= used
        plain = replaced.replace("[", "").replace("]", "")
        count = len(plain.split())
        if count > 30:
            raise PackError(
                f"line {idx + 1}: {count} spoken tokens after pronunciation "
                "replacement, over the 30-token line limit — split the line "
                "or shorten the replacement"
            )
        texts.append(plain)
        counts.append(count)
    if sum(counts) > 360:
        raise PackError(
            f"episode: {sum(counts)} spoken tokens after pronunciation "
            "replacement, over the 360-token limit — cut lines"
        )
    unused = sorted(set(table) - used_all)
    return texts, counts, unused


def warn_unused_pronunciations(unused):
    if unused:
        print(
            "warning: pronunciations entries matched nothing in this "
            f"episode: {', '.join(unused)} — check for typos",
            file=sys.stderr,
        )


def probe_streams(path):
    """ffprobe stream list as dicts; PackError when unreadable."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name", "-of", "json", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        encoding="utf-8", errors="replace",
    )
    try:
        return json.loads(proc.stdout).get("streams", [])
    except ValueError:
        raise PackError(
            f"ffprobe could not read {path} — is it a valid media file?"
        )
