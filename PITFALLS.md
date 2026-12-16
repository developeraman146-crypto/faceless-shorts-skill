# Pitfalls

Rendering traps this pack already knows about. Hit a new one?
Add it here first — that is the contribution ladder.

- **Caption safe zone.** Captions live at y=1250-1550 on the
  1080x1920 frame. Below that, the Shorts title and profile UI
  cover them; above it, they cross the character's face. The
  character's feet sit on y=1320 and the face never goes under
  the captions.
- **Pill duplication.** A pill must never repeat the caption
  chunk on screen at the same moment — the same words twice,
  stacked, reads as a bug. Reword the pill (FAKE BROKE, not LIED
  ABOUT BEING BROKE) or drop it.
- **Hero height.** A 1000px hero with feet at y=1320 puts the
  head at y=320, clear of the pill at y=170-254 even at the final
  1.04 zoom. Taller heroes slide under the pill.
- **Motion is deterministic.** The bob, sway, particles and
  entrances are pure functions of time with a fixed particle
  seed — same episode and timings, same MP4. Frame 0 is the
  settled poster (line 1 has no entrance animation); entrances
  run from line 2 on. A fresh bilinear rotate of the character
  every frame is the render's biggest cost, so tilt is cached
  at 0.1-degree steps.
- **Pose padding.** Differently padded PNGs make the character
  jump between lines unless every pose is alpha-trimmed and one
  shared scale is applied to all poses. Never fit poses
  independently.
- **Angle brackets.** YouTube rejects angle bracket characters in
  titles and descriptions. The validator and metadata writer
  refuse them before upload day.
- **Loudnorm sample rate.** ffmpeg's loudnorm filter writes
  192 kHz audio unless you pin the output sample rate. This pack
  pins 48 kHz.
- **Single-pass loudnorm pumps.** Measure first, then apply one
  fixed gain with the measured values and linear=true.
- **Whisper hears digits.** The script says "two hundred and
  forty-three"; faster-whisper transcribes "243". Alignment
  expands heard digit tokens back to number words (and a hundred
  == one hundred) before matching, or every numbered line fails
  the coverage gate.
- **Model size names download gigabytes.** faster-whisper happily
  auto-downloads a named model. This pack only accepts an existing
  local model directory for `--model`, and loads with
  local_files_only=True, so the stated ~256 MiB budget cannot
  silently grow.
- **Partial model downloads.** A dropped connection must never
  leave a truncated file that later runs trust. Setup downloads
  to `.part`, verifies size + SHA256, and only then replaces;
  every setup run re-verifies what is already there.
