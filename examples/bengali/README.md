# Bengali caption example

Caption rendering only demo: Bengali text (with conjuncts like
যুক্তাক্ষর) is drawn with the bundled Hind Siliguri SemiBold font
(OFL) and shaped by Pillow/libraqm — no boxes, no broken
conjuncts.

Honest limit: the bundled Kokoro voice has no Bengali. For a
Bengali episode, record your own narration and pass it with
`make.py --wav your-voice.wav`; faster-whisper timings still
drive the word-by-word captions. Or keep English voice with
Bengali display text via the `text`/`spoken` split in SKILL.md.
