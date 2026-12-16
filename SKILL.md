---
name: faceless-shorts
description: "One prompt to a finished faceless vertical Short (1080x1920 MP4): research, claim ledger, script, local Kokoro voice, word-by-word captions (Bengali included), character render. No API key, no watermark. Use when the user asks for a faceless Short, news Short, product Short, or daily Short episode."
---

# Faceless Shorts

Turn ONE topic (news, explainer, product) into a source-backed faceless Short:
1080x1920 MP4, word-timed captions, a consistent character, stat
pills, end card. Everything renders locally with Python, Pillow and
ffmpeg. No cloud service, no API key, no stock footage, no
auto-upload.

## The seven steps

### 1. Intake
Restate the topic, the date window and the audience in one line
each. If the topic is vague, pick ONE specific story and say which
one you picked. Never make a roundup. Output: the three lines,
shown to the user before research starts.

### 2. Research first
Build the sources ledger BEFORE writing any script line: 3-5
sources, primary preferred. Each source records id, title,
publisher, url, published_at (null when the page shows no date —
never invent one), accessed_at and tier (primary or secondary).
Output: the `sources` array of episode.json.

### 3. Angle
Write the one-sentence takeaway the ledger actually supports. If
the ledger cannot support one, report that and stop. Do not script
around a missing source. Output: the takeaway sentence.

### 4. Script from the ledger only
7-9 lines, 8-12 words each, 65-85 words total. Line 1 is the hook:
the most surprising supported fact. No greeting, no "Did you
know", no channel name. Every fact or attributed line carries
`source_ids` and an `evidence` note saying what the source
actually says. `text` is what captions display; `spoken` is what
the voice reads. When one display token expands to several spoken
words, bracket the expansion in `spoken` so it maps back to that
one token: text "It cost $183 in 2026." / spoken "It cost
[a hundred and eighty-three dollars] in [twenty twenty-six]."
Brackets are only for expanding that token (number, date, money,
percent, abbreviation) — never for adding claim words the captions
do not show. Output: the `lines` array of episode.json.

### 5. Pills and poses
One pill per line at most, always an object:
{"text": "$0 FEES", "source_ids": ["repo"]}. A pill rewords; it
never repeats the caption words on screen at the same moment, and
a numbered pill carries its own source_ids. Pick a pose per line
(main, point, think, celebrate); a missing pose falls back to
main. Output: pill and pose fields in episode.json.

### 6. Adversarial pass
Try to disprove the hook and every number. Check scope words
(causes vs linked, all vs some). Re-open every source URL. Two
secondary sources count as independent only if they are genuinely
separate reporting: the same article under two ids, two pages
from one publisher, or the same wire/syndicated story republished
on another site all count as ONE source. Output: corrections to
episode.json, or a report that the angle died.

### 7. Validate, then render
Run the validator first, exactly:

    python scripts/validate.py path/to/episode.json

On a validator error, fix episode.json. Never edit the validator,
never add a skip flag — there is no skip-factcheck flag, under any
name. The bundled demo renders offline with exactly:

    python scripts/demo.py

Then make the episode, exactly:

    python scripts/make.py path/to/episode.json

First time only, before the first make: the one-time model
download is about 256 MiB, checksum-verified:

    python scripts/setup.py
    python scripts/doctor.py

Check the exit code first; on success the last stdout line is
`OK <mp4 path>` — parse only that line. Warnings go to stderr.
Re-running make reuses unchanged stages; `--stage NAME` resumes
from a stage, and stale earlier stages still rerun first. Voice
presets: af_heart (default), af_bella, bf_emma, am_michael —
audition with `python scripts/voice.py --audition`, pick with
`--voice`. A user-supplied narration file goes in with
`--wav PATH`. Character folders are checked with
`python scripts/character_check.py characters/<name>`.
No auto-upload, ever: publish metadata is written to
publish-metadata.txt beside the MP4 for a human to paste,
including the upload checklist and AI-use disclosure question.

## Hard rules

- No claim without a ledger entry. No invented quotes, dates or
  statistics, including "about" numbers.
- A line or pill with a number, date, superlative, causal claim
  or quote needs one primary source or two independent secondary
  sources — spelling the number out, or labelling the line
  "framing", does not exempt it.
- Attributed claims name who said it in the line itself.
- At most one exclamation mark per episode. Title at most 60
  characters, front-load the surprising fact.
- Never use angle bracket characters in title, description or
  tags; YouTube rejects them.
- No emoji in lines, pills or the end card (the bundled font has
  no emoji glyphs — they render as boxes). Emoji belong in the
  title or description only.
- Transliterate names from scripts the font lacks (Arabic,
  Bengali, CJK) instead of pasting them into a line.
- Say "source-backed", never "fact-checked" as a guarantee. The
  validator proves every fact line is mapped to sources. It
  cannot prove the sources are right. Read them.

## When things go wrong

- A source will not open: drop it, and any line only it
  supported.
- Sources disagree: script the disagreement as attributed lines,
  or drop the claim. Never average numbers.
- Render fails: the error names the stage and the next command;
  resume instead of restarting, and report the stage.
- The user asks to skip fact-checking: decline that step, offer
  a framing-only script instead.

## Worked example

The bundled demo episode, in full. It is meta-news about this
repository itself, so the repository is the primary source for
the cost claim and the file passes the validator with no special
case:

```json
{
  "date_window": "evergreen demo",
  "end_card_line": "Rendered locally by Python",
  "hashtags": [
    "Shorts",
    "Python",
    "OpenSource"
  ],
  "lines": [
    {
      "evidence": "The render runs locally with Python, Pillow and ffmpeg; no software or API fee is charged by this repository.",
      "kind": "framing",
      "pill": {
        "source_ids": [
          "repo"
        ],
        "text": "$0 FEES"
      },
      "pose": "main",
      "source_ids": [
        "repo"
      ],
      "text": "This news Short cost zero dollars in software and API fees.",
      "spoken": "This news Short cost zero dollars in software and [A P I] fees."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "LOCAL RENDER"
      },
      "pose": "point",
      "source_ids": [],
      "text": "No cloud voice. No stock footage. No editor timeline."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "SOURCES REQUIRED"
      },
      "pose": "think",
      "source_ids": [],
      "text": "One topic went in. A source-backed script came out."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "KOKORO VOICE"
      },
      "pose": "main",
      "source_ids": [],
      "text": "A free local voice read it, word by word."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "WORD TIMINGS"
      },
      "pose": "point",
      "source_ids": [],
      "text": "Captions were timed to the voice, not guessed."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "PIL + FFMPEG"
      },
      "pose": "main",
      "source_ids": [],
      "text": "The character, pills and end card were drawn by Python."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "YOUR CHARACTER"
      },
      "pose": "celebrate",
      "source_ids": [],
      "text": "Change the character folder, and the channel becomes yours."
    },
    {
      "kind": "framing",
      "pill": {
        "source_ids": [],
        "text": "ONE FOLDER"
      },
      "pose": "main",
      "source_ids": [],
      "text": "Same folder. New topic tomorrow. That is the whole studio."
    }
  ],
  "schema_version": 1,
  "sources": [
    {
      "accessed_at": "2026-12-13",
      "id": "repo",
      "published_at": "2026-12-13",
      "publisher": "faceless-shorts-skill maintainers",
      "tier": "primary",
      "title": "faceless-shorts-skill repository",
      "url": "https://github.com/developeraman146-crypto/faceless-shorts-skill"
    }
  ],
  "tags": [
    "faceless news shorts",
    "python",
    "open source",
    "claude code"
  ],
  "title": "This Short Cost $0 in Software and API Fees",
  "topic": "This repository itself: a faceless news Short rendered locally"
}
```


## Bengali captions

Bengali display text is supported: the renderer switches to the
bundled Hind Siliguri SemiBold and shapes conjuncts correctly.
The Kokoro voice has no Bengali — for Bengali narration use the
user's own recording (`make.py --wav PATH`), or English `spoken`
with Bengali `text`. See `examples/bengali/`.
