# Faceless Shorts Skill

**One prompt → a finished vertical Short. Local voice, word-by-word
captions, no API key, no watermark.**

The open-source alternative to CapCut Pro auto-captions and paid
faceless-video tools: a `SKILL.md` for Claude Code, Codex and
Cursor, plus a Python CLI that renders everything on your own
machine. Bengali captions render correctly, conjuncts included.

![Demo: prompt in, finished Short out](assets/demo.gif)

## Why

- CapCut moved auto-captions behind Pro ($19.99/mo). Faceless-video
  SaaS charges per video and watermarks the free tier.
- This pack costs $0 in software and API fees after a one-time
  ~256 MiB model download. Nothing uploads anywhere.
- Your coding agent does the research and scripting; Python does
  the voice (Kokoro, local), word timings (faster-whisper, local),
  captions and render (Pillow + ffmpeg). 1080x1920 MP4 out.

## One-command install

macOS / Linux:

```bash
git clone https://github.com/developeraman146-crypto/faceless-shorts-skill && cd faceless-shorts-skill && ./install.sh
```

Windows (PowerShell):

```powershell
git clone https://github.com/developeraman146-crypto/faceless-shorts-skill; cd faceless-shorts-skill; .\install.ps1
```

Needs Python 3.10-3.13 (3.12 recommended) and ffmpeg/ffprobe on
PATH. The installer creates `.venv`, installs pinned dependencies,
runs `doctor`, and renders the bundled demo offline — no model
download needed to see it work. Expected: `out/demo.mp4`.

Manual equivalent:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/demo.py
```

## Quickstart: make your own

One-time model setup (~256 MiB, checksum-verified, gitignored
`models/` folder; re-running downloads nothing):

```bash
.venv/bin/python scripts/setup.py
.venv/bin/python scripts/doctor.py
```

Then give your agent one topic and point it at `SKILL.md`:

> "Make a faceless Short about why Venus spins backwards."

The agent builds a source ledger first, scripts from it, writes
`episode.json`, then runs:

```bash
.venv/bin/python scripts/validate.py path/to/episode.json
.venv/bin/python scripts/make.py path/to/episode.json
```

Output: `out/<slug>/<slug>.mp4` + `publish-metadata.txt` (title,
description with sources, tags, upload checklist). Re-runs reuse
unchanged stages. Flags: `--character characters/<name>`,
`--voice PRESET`, `--speed 0.95-1.12`, `--wav PATH` (your own
narration), `--stage NAME` to resume.

## Examples

- `examples/demo/` — the $0-fees demo episode, renders offline.
- `examples/evergreen/` — a sourced Venus episode, text only.
- `examples/bengali/` — Bengali captions with conjuncts via the
  bundled Hind Siliguri font.

## Bengali

Caption text in Bengali renders correctly — the renderer switches
to the bundled Hind Siliguri SemiBold (OFL) and shapes conjuncts
with libraqm. Honest limit: the bundled Kokoro voice has no
Bengali. Record your own narration and pass `--wav your-voice.wav`;
word timings still drive the captions.

## How it works

`SKILL.md` researches and scripts; Python renders; `episode.json`
is the contract. The validator enforces the claim ledger
mechanically: a numbered claim needs one primary source or two
genuinely independent secondary sources. There is no
skip-factcheck flag.

Pipeline: validate, Kokoro voice, faster-whisper word timings,
caption chunks, character/pill render (Pillow, frame by frame),
ffmpeg assemble, publish metadata.

## Honest limits

- Hand-tested on Linux, Python 3.12. Windows/macOS paths are
  written and CI-checked; voice path not yet hand-tested there.
- Render is CPU frame-by-frame Python: demo ~1 minute, a full
  episode ~2 minutes on a shared-CPU VM. Not real-time.
- Kokoro voice is good, not human. No Bengali voice (see above).
- Placeholder character included; swap `characters/<name>/` PNGs
  to make the channel yours. One transparent PNG works.
- Nothing here uploads, posts or schedules anything. You publish.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

## License

MIT. Bundled fonts are OFL (Inter, Hind Siliguri). Model files
download from their upstream projects; see `THIRD_PARTY_NOTICES.md`.
