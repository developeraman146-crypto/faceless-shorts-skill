# Third-party notices

This repository's own code is MIT (see LICENSE). The pieces below
are not bundled in this repository: Python packages are installed
by you from PyPI into your venv, and model files are downloaded by
`scripts/setup.py` from their official sources into the gitignored
`models/` folder. Each keeps its own licence.

| Piece | What it is | Licence |
| --- | --- | --- |
| Kokoro-82M model (int8 ONNX + voices) | local voice model, downloaded by setup | Apache-2.0 |
| kokoro-onnx | Python wrapper for the model | MIT |
| phonemizer | text-to-phoneme step | GPL-3.0 |
| espeak-ng (via espeakng-loader) | phonemisation engine/data | GPL-3.0 |
| Whisper base.en model (Systran faster-whisper conversion) | caption timing model, downloaded by setup | MIT |
| faster-whisper | transcription library | MIT |
| CTranslate2 | inference engine | MIT |
| ONNX Runtime | model runtime | MIT |
| Pillow | image rendering | HPND (Pillow licence) |
| Inter ExtraBold font | bundled in assets/fonts | SIL Open Font License 1.1 (assets/fonts/OFL.txt) |
| Hind Siliguri SemiBold font | bundled in assets/fonts (Bengali captions) | SIL Open Font License 1.1 |

The GPL-3.0 pieces are separate programs/libraries you install
yourself; this pack calls them, it does not contain their code.
If you redistribute a bundle that includes them, their licence
terms apply to that bundle.
