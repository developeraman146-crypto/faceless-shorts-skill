"""Render stage: episode + narration timings + character -> silent MP4.

Internal stage, not a promised user interface (Cycle 46). PIL scenes
with deterministic motion (13 Dec 2026 motion pass, after the demo
read as a still image): character idle bob/sway + pose pop-in,
drifting two-layer particle field with parallax, pulsing glow,
pill/caption entrances, animated end card. Safe-zone word captions,
stat pills, fixed geometry and colours unchanged. Every motion is a
pure function of time t — same episode and timings, same MP4.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    DEFAULT_ACCENT, PackError, REPO_ROOT, chunk_line, fail, guard_pillow,
    hex_to_rgb, highlight_colour, load_character_config, load_pose,
    pill_text_colour, run_ffmpeg, setup_io, strict_load_json,
)

WIDTH, HEIGHT, FPS = 1080, 1920, 30
BASELINE_Y = 1320
POSES = ("main", "point", "think", "celebrate")

# Motion constants (13 Dec 2026 pass). Amplitudes in px at 1080x1920.
BOB_PX, BOB_PERIOD = 8.0, 2.2        # character breathing bob
SWAY_PX, SWAY_PERIOD = 5.0, 3.7      # character sway + tilt
TILT_DEG = 0.55
POP_SECONDS = 0.18                   # pose pop-in at line start
PILL_SECONDS = 0.25                  # pill slide/fade/pop entrance
CAPTION_POP_SECONDS = 0.12           # caption chunk scale pop
CHAR_PAD = 18                        # transparent pad so tilt never clips


def _clamp01(value):
    return min(1.0, max(0.0, value))


def _ease_out_cubic(p):
    return 1.0 - (1.0 - p) ** 3


def _ease_out_bounce(p):
    if p < 1 / 2.75:
        return 7.5625 * p * p
    if p < 2 / 2.75:
        p -= 1.5 / 2.75
        return 7.5625 * p * p + 0.75
    if p < 2.5 / 2.75:
        p -= 2.25 / 2.75
        return 7.5625 * p * p + 0.9375
    p -= 2.625 / 2.75
    return 7.5625 * p * p + 0.984375


def _keyframe_scale(p, keys):
    """Smooth scale through (progress, scale) keys; p outside clamps."""
    if p <= keys[0][0]:
        return keys[0][1]
    for (p0, s0), (p1, s1) in zip(keys, keys[1:]):
        if p <= p1:
            local = (p - p0) / (p1 - p0)
            smooth = local * local * (3 - 2 * local)
            return s0 + (s1 - s0) * smooth
    return keys[-1][1]


def pose_pop_scale(age):
    """0.96 -> 1.02 overshoot -> 1.0 over POP_SECONDS."""
    if age >= POP_SECONDS:
        return 1.0
    return _keyframe_scale(age / POP_SECONDS,
                           ((0.0, 0.96), (0.6, 1.02), (1.0, 1.0)))


def pill_entrance(age):
    """(scale, y_offset, alpha 0..1) for the pill entrance."""
    if age >= PILL_SECONDS:
        return 1.0, 0.0, 1.0
    p = age / PILL_SECONDS
    scale = _keyframe_scale(p, ((0.0, 0.82), (0.65, 1.04), (1.0, 1.0)))
    return scale, -46.0 * (1.0 - _ease_out_cubic(p)), min(1.0, p * 1.7)


def caption_pop_scale(age):
    if age >= CAPTION_POP_SECONDS:
        return 1.0
    return 1.06 - 0.06 * _ease_out_cubic(age / CAPTION_POP_SECONDS)


def load_timings(path, episode):
    data = strict_load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("words"), list):
        raise PackError(f"{path}: timings must be an object with a 'words' list")
    words = data["words"]
    lines = episode.get("lines", [])
    previous_end = 0.0
    for i, word in enumerate(words):
        if not isinstance(word, dict):
            raise PackError(f"{path}: word {i + 1} must be an object")
        label = word.get("word", f"#{i + 1}")
        start, end, line_index = word.get("start"), word.get("end"), word.get("line_index")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            raise PackError(f"{path}: word {label!r} needs numeric start and end")
        if start >= end:
            raise PackError(f"{path}: word {label!r} has start >= end ({start} >= {end})")
        if start < previous_end - 1e-9:
            raise PackError(
                f"{path}: word {label!r} starts at {start} before the previous "
                f"word ends at {previous_end} — timings must be in spoken order, "
                "non-overlapping"
            )
        if not isinstance(line_index, int) or not (0 <= line_index < len(lines)):
            raise PackError(
                f"{path}: word {label!r} has line_index {line_index!r}, outside "
                f"the episode's {len(lines)} lines"
            )
        previous_end = end
    if words and words[0]["start"] > 0.3:
        raise PackError(
            f"{path}: first word starts at {words[0]['start']}s — it must start "
            "within 0.3 seconds so frame 0 already speaks"
        )
    for line_index, line in enumerate(lines):
        line_words = [w for w in words if w["line_index"] == line_index]
        tokens = line.get("text", "").split()
        if len(line_words) != len(tokens):
            raise PackError(
                f"{path}: line {line_index + 1} has {len(line_words)} timed words "
                f"but {len(tokens)} caption tokens — timings must map one word to "
                "one caption token; render never guesses a mapping"
            )
    return words


class Renderer:
    def __init__(self, episode, words, character_dir, duration):
        (self.Image, self.ImageDraw, self.ImageFont,
         self.ImageFilter) = guard_pillow()
        self.episode = episode
        self.words = words
        self.duration = duration
        self.config = load_character_config(character_dir)
        self.accent = self.config["accent_color"]
        self.font_path = REPO_ROOT / "assets" / "fonts" / "Inter-ExtraBold.ttf"
        self.bengali_font_path = (REPO_ROOT / "assets" / "fonts"
                                  / "HindSiliguri-SemiBold.ttf")
        self._font_cache = {}
        self._font_warned = False
        self.poses = {}
        self.pose_sizes = {}
        character_dir = Path(character_dir)
        main_path = character_dir / "main.png"
        if not main_path.exists():
            raise PackError(
                f"{main_path} is missing — a character folder needs at least "
                "main.png (one transparent PNG works)"
            )
        for pose in POSES:
            path = character_dir / f"{pose}.png"
            if pose == "main" or path.exists():
                image, size, warnings = load_pose(path, required=(pose == "main"))
                for warning in warnings:
                    print(f"warning: {warning}", file=sys.stderr)
                if image is not None:
                    self.poses[pose] = image
                    self.pose_sizes[pose] = size
        self._missing_pose_notes = set()
        # line windows
        self.line_starts = []
        for line_index in range(len(episode["lines"])):
            first = min(w["start"] for w in words if w["line_index"] == line_index)
            self.line_starts.append(0.0 if line_index == 0 else max(0.0, first - 0.04))
        self._pill_cache = {}
        self._caption_cache = {}
        self._char_cache = {}
        self._sprite_cache = {}
        self._tilt_cache = {}
        self._unit_masks = {}
        self._endcard_layers = None
        self._build_chunks()
        self._build_background_assets()

    # ---------------------------------------------------------- fonts
    def font(self, size, text=""):
        # Bengali (U+0980-U+09FF) needs a Bengali face; Inter has no
        # Bengali glyphs and would draw boxes. Hind Siliguri is
        # bundled (OFL) and Pillow's libraqm shapes conjuncts.
        bengali = any("\u0980" <= ch <= "\u09ff" for ch in text)
        path = self.bengali_font_path if bengali else self.font_path
        key = (size, bengali)
        if key in self._font_cache:
            return self._font_cache[key]
        if path.exists():
            font = self.ImageFont.truetype(str(path), size)
        else:
            if not self._font_warned:
                print(
                    "warning: assets/fonts/Inter-ExtraBold.ttf is missing — "
                    "falling back to Pillow's default font; caption widths "
                    "will differ from the bundled-font render",
                    file=sys.stderr,
                )
                self._font_warned = True
            font = self.ImageFont.load_default(size=size)
        self._font_cache[key] = font
        return font

    def _fit_font(self, text, start_size, floor, max_width):
        size = start_size
        probe = self.ImageDraw.Draw(self.Image.new("RGB", (8, 8)))
        while size > floor:
            if probe.textlength(text, font=self.font(size, text)) <= max_width:
                break
            size -= 2
        return self.font(size, text), size

    # ---------------------------------------------------------- chunks
    def _build_chunks(self):
        self.chunks = []  # dicts: line, word indexes (global), start, end
        for line_index, line in enumerate(self.episode["lines"]):
            tokens = line["text"].split()
            line_word_positions = [i for i, w in enumerate(self.words)
                                   if w["line_index"] == line_index]
            for chunk in chunk_line(tokens):
                global_indexes = [line_word_positions[i] for i in chunk]
                first = self.words[global_indexes[0]]
                start = max(self.line_starts[line_index], first["start"] - 0.04)
                if line_index == 0 and not self.chunks:
                    start = 0.0
                self.chunks.append({
                    "line": line_index,
                    "words": global_indexes,
                    "tokens": [tokens[i] for i in chunk],
                    "start": start,
                })
        for i, chunk in enumerate(self.chunks):
            if i + 1 < len(self.chunks):
                chunk["end"] = self.chunks[i + 1]["start"]
            else:
                chunk["end"] = self.duration
        durations = [c["end"] - c["start"] for c in self.chunks]
        if durations and statistics.median(durations) < 0.6:
            print(
                "warning: median caption chunk is under 0.6s — the voice is "
                "too fast for captions",
                file=sys.stderr,
            )

    # ---------------------------------------------------------- background
    def _radial_mask(self, size, peak, power=2.0):
        small = 90
        mask = self.Image.new("L", (small, small), 0)
        pixels = []
        for y in range(small):
            for x in range(small):
                dist = math.hypot(x - small / 2, y - small / 2) / (small / 2)
                pixels.append(round(peak * max(0.0, 1.0 - dist) ** power))
        mask.putdata(pixels)
        return mask.resize((size, size), self.Image.BILINEAR)

    def _build_background_assets(self):
        # Oversized gradient; each frame crops a slowly drifting window
        # (subtle shift + parallax) instead of blending full canvases.
        # Bilinear resize from a 1px column keeps the no-banding fix.
        top = hex_to_rgb("#0B1020")
        bottom = hex_to_rgb("#1E2A4A")
        big_h = HEIGHT + 160
        gradient = self.Image.new("RGB", (1, big_h))
        for y in range(big_h):
            t = y / (big_h - 1)
            gradient.putpixel((0, y), tuple(
                round(top[c] + (bottom[c] - top[c]) * t) for c in range(3)))
        self._gradient = gradient.resize((WIDTH + 96, big_h),
                                         self.Image.BILINEAR)
        # Glow variants: pulse baked into size + alpha (9 levels), so a
        # frame never pays for a full-canvas blur or alpha rescale.
        self._glow_variants = []
        for level in range(9):
            pulse = level / 8
            size = round(600 + 100 * pulse)
            sprite = self.Image.new("RGBA", (size, size),
                                    hex_to_rgb(self.accent) + (0,))
            sprite.putalpha(self._radial_mask(size, round(40 + 30 * pulse)))
            self._glow_variants.append(sprite)
        # Deterministic particle field: two parallax layers + soft bokeh.
        # Fixed seed — same episode, same sky, every run.
        rng = random.Random(20261213)
        self._particles = []
        for layer, count, r_lo, r_hi, a_lo, a_hi, vy, vx in (
            (0, 60, 1.0, 2.0, 36, 84, 6.0, 3.0),     # far: slow, dim
            (1, 34, 2.0, 3.6, 76, 148, 14.0, 7.0),   # near: faster, bright
        ):
            for _ in range(count):
                self._particles.append({
                    "layer": layer,
                    "x": rng.uniform(0, WIDTH), "y": rng.uniform(0, HEIGHT),
                    "r": rng.uniform(r_lo, r_hi),
                    "alpha": rng.uniform(a_lo, a_hi),
                    "vy": vy * rng.uniform(0.7, 1.3),
                    "vx": vx * rng.uniform(0.6, 1.4),
                    "phase": rng.uniform(0, 2 * math.pi),
                    "period": rng.uniform(2.4, 5.0),
                    "tint": 1 if rng.random() < 0.3 else 0,
                })
        self._bokeh = [{
            "x": rng.uniform(0, WIDTH), "y": rng.uniform(0, HEIGHT),
            "r": rng.uniform(52, 128), "alpha": rng.uniform(8, 16),
            "vy": rng.uniform(2.0, 4.0), "vx": rng.uniform(1.0, 2.5),
        } for _ in range(6)]
        accent = hex_to_rgb(self.accent)
        self._tints = [(235, 240, 255),
                       tuple(round(0.55 * 255 + 0.45 * c) for c in accent)]

    def _unit_mask(self, size, power=1.4):
        key = (size, power)
        if key not in self._unit_masks:
            self._unit_masks[key] = self._radial_mask(size, 255, power=power)
        return self._unit_masks[key]

    def _dot_sprite(self, radius, alpha, tint):
        alpha = max(8, round(alpha / 16) * 16)
        key = ("dot", round(radius * 2), alpha, tint)
        if key not in self._sprite_cache:
            size = max(3, round(radius * 2) + 2)
            sprite = self.Image.new("RGBA", (size, size),
                                    self._tints[tint] + (0,))
            sprite.putalpha(self._unit_mask(size).point(
                [i * alpha // 255 for i in range(256)]))
            self._sprite_cache[key] = sprite
        return self._sprite_cache[key]

    def _background(self, t, line_index, progress):
        dx = 48 + round(18 * math.sin(2 * math.pi * t / 19.0)
                        - 14 * progress)
        dy = 80 + round(36 * math.sin(2 * math.pi * t / 23.0 + 0.7))
        frame = self._gradient.crop((dx, dy, dx + WIDTH, dy + HEIGHT))
        # Bokeh: farthest layer, barely there, slowest parallax.
        for item in self._bokeh:
            sprite = self._dot_sprite(item["r"], round(item["alpha"]), 1)
            x = (item["x"] + item["vx"] * t - 6 * progress) % (WIDTH + 260) - 130
            y = (item["y"] - item["vy"] * t) % (HEIGHT + 260) - 130
            frame.paste(sprite, (round(x - sprite.width / 2),
                                 round(y - sprite.height / 2)), sprite)
        # Glow behind the character: pulses, drifts, alternates by line.
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * t / 6.5)
        glow = self._glow_variants[round(pulse * 8)]
        glow_x = ((270, 540, 810)[line_index % 3]
                  + 70 * math.sin(2 * math.pi * t / 11.0 + line_index * 2.1)
                  - 10 * progress)
        glow_y = 820 + 46 * math.cos(2 * math.pi * t / 13.0 + line_index)
        frame.paste(glow, (round(glow_x - glow.width / 2),
                           round(glow_y - glow.height / 2)), glow)
        # Particles rise and wrap; the near layer parallaxes harder
        # against the character zoom, so depth reads on a phone.
        # Drawn as ellipses with colour pre-blended against the mid
        # gradient — at 1-4px a soft sprite edge is invisible on a
        # phone, and 94 masked pastes cost real render time.
        draw = self.ImageDraw.Draw(frame)
        base = (22, 34, 61)
        for item in self._particles:
            twinkle = 0.65 + 0.35 * math.sin(
                2 * math.pi * t / item["period"] + item["phase"])
            alpha = item["alpha"] * twinkle / 255
            tint = self._tints[item["tint"]]
            colour = tuple(round(base[c] + (tint[c] - base[c]) * alpha)
                           for c in range(3))
            parallax = -26 * progress if item["layer"] else -9 * progress
            x = (item["x"] + item["vx"] * t + parallax) % WIDTH
            y = (item["y"] - item["vy"] * t) % HEIGHT
            r = item["r"] * 1.15
            draw.ellipse((x - r, y - r, x + r, y + r), fill=colour)
        return frame

    def _with_alpha(self, layer, alpha):
        if alpha >= 255:
            return layer
        out = layer.copy()
        out.putalpha(out.getchannel("A").point(
            [i * alpha // 255 for i in range(256)]))
        return out

    def _shadow(self, frame, centre_x, ground_y, char_width, bob):
        """Ground shadow: shrinks/lightens as the bob lifts the feet."""
        lift = -bob / BOB_PX  # +1 highest, -1 lowest
        width = max(60, round(char_width * 0.72 * (1 - 0.07 * lift) / 20) * 20)
        alpha = round((112 - 38 * lift) / 8) * 8
        key = ("shadow", width, alpha)
        if key not in self._sprite_cache:
            height = max(18, width // 9)
            mask = self._unit_mask(width, power=2.0).resize(
                (width, height), self.Image.BILINEAR).point(
                [i * alpha // 255 for i in range(256)])
            sprite = self.Image.new("RGBA", (width, height), (0, 0, 0, 0))
            sprite.putalpha(mask)
            self._sprite_cache[key] = sprite
        sprite = self._sprite_cache[key]
        frame.paste(sprite, (round(centre_x - width / 2),
                             round(ground_y - sprite.height / 2)), sprite)

    def _shared_scale(self, max_w, max_h):
        scales = []
        for size in self.pose_sizes.values():
            scales.append(min(max_w / size[0], max_h / size[1]))
        return min(scales)

    def _character_image(self, pose, placement, line_index, target):
        flip = (placement == "side" and line_index % 2 == 1
                and self.config["allow_flip"])
        key = (pose, placement, flip, target)
        if key not in self._char_cache:
            image = self.poses[pose].resize(target, self.Image.BILINEAR)
            if flip:
                image = image.transpose(self.Image.FLIP_LEFT_RIGHT)
            padded = self.Image.new(
                "RGBA", (target[0] + 2 * CHAR_PAD, target[1] + 2 * CHAR_PAD),
                (0, 0, 0, 0))
            padded.paste(image, (CHAR_PAD, CHAR_PAD))
            self._char_cache[key] = padded
        return self._char_cache[key], key


    def _tilted(self, image, key, tilt):
        """Rotate about the feet, cached at 0.1-degree steps.

        A fresh bilinear rotate of the full character every frame is
        the render's biggest cost; 0.1-degree steps move the head
        under 2px and the continuous bob/sway hides the steps.
        """
        angle_q = round(tilt * 10) / 10
        if angle_q == 0.0:
            return image
        cache_key = (key, angle_q)
        if cache_key not in self._tilt_cache:
            if len(self._tilt_cache) > 24:
                self._tilt_cache.clear()
            self._tilt_cache[cache_key] = image.rotate(
                angle_q, resample=self.Image.BILINEAR,
                center=(image.width / 2, image.height - CHAR_PAD))
        return self._tilt_cache[cache_key]

    def _resolve_pose(self, pose):
        if pose not in self.poses:
            if pose not in self._missing_pose_notes:
                print(f"note: pose {pose!r} is missing — falling back to main",
                      file=sys.stderr)
                self._missing_pose_notes.add(pose)
            return "main"
        return pose

    def _draw_character(self, frame, pose, placement, line_index, t, zoom,
                        pop_age):
        pose = self._resolve_pose(pose)
        if placement == "side":
            max_w, max_h = 560, 760
            centre_x = 320 if line_index % 2 == 0 else 760
        else:
            max_w, max_h = 842, 1000
            centre_x = 540
        theta = 2 * math.pi * t / BOB_PERIOD
        bob = -BOB_PX * math.sin(theta)          # 0 at t=0, rises first
        breath = 1.0 + 0.005 * math.sin(theta)   # stretch as it lifts
        scale = (self._shared_scale(max_w, max_h) * zoom
                 * pose_pop_scale(pop_age) * breath)
        scale = round(scale * 250) / 250         # quantise for cache hits
        trimmed_w, trimmed_h = self.pose_sizes[pose]
        target = (max(1, round(trimmed_w * scale)),
                  max(1, round(trimmed_h * scale)))
        image, image_key = self._character_image(
            pose, placement, line_index, target)
        phi = 2 * math.pi * t / SWAY_PERIOD
        sway = SWAY_PX * math.sin(phi)
        image = self._tilted(image, image_key, TILT_DEG * math.sin(phi))
        x = round(centre_x + sway - image.width / 2)
        y = round(BASELINE_Y + bob - (image.height - CHAR_PAD))
        # Art is inset by CHAR_PAD; clamp so it is never cropped.
        x = min(max(x, -CHAR_PAD + 4), WIDTH - image.width + CHAR_PAD - 4)
        y = max(y, -CHAR_PAD + 4)
        self._shadow(frame, centre_x + sway, BASELINE_Y + 8, target[0], bob)
        frame.paste(image, (x, y), image)

    def _pill_layer(self, line_index):
        if line_index in self._pill_cache:
            return self._pill_cache[line_index]
        pill = self.episode["lines"][line_index].get("pill")
        if not pill:
            self._pill_cache[line_index] = None
            return None
        text = pill["text"]
        font, _size = self._fit_font(text, 44, 32, 880 - 72)
        probe = self.ImageDraw.Draw(self.Image.new("RGB", (8, 8)))
        text_w = probe.textlength(text, font=font)
        width = min(880, math.ceil(text_w) + 72)
        layer = self.Image.new("RGBA", (width, 84), (0, 0, 0, 0))
        draw = self.ImageDraw.Draw(layer)
        draw.rounded_rectangle((0, 0, width - 1, 83), radius=42,
                               fill=hex_to_rgb(self.accent) + (255,))
        draw.text((width / 2, 42), text, font=font, anchor="mm",
                  fill=pill_text_colour(self.accent) + (255,))
        self._pill_cache[line_index] = layer
        return layer

    def _draw_pill(self, frame, line_index, t, age):
        layer = self._pill_layer(line_index)
        if layer is None:
            return
        scale, y_offset, alpha = pill_entrance(age)
        # Gentle float after landing; geometry stays centred x=540,
        # top edge y=170 at rest (float is +-2px around it).
        centre_y = 212 + y_offset + 2 * math.sin(
            2 * math.pi * t / 2.8 + line_index)
        if scale != 1.0:
            layer = layer.resize(
                (max(1, round(layer.width * scale)),
                 max(1, round(layer.height * scale))), self.Image.BILINEAR)
        if alpha < 1.0:
            layer = self._with_alpha(layer, round(255 * alpha))
        frame.paste(layer, (round(540 - layer.width / 2),
                            round(centre_y - layer.height / 2)), layer)

    def _caption_layer(self, chunk, active_global_index):
        key = (chunk["start"], active_global_index)
        if key in self._caption_cache:
            return self._caption_cache[key]
        display = [t.strip(".,;:!?").upper() for t in chunk["tokens"]]
        highlight = highlight_colour(self.accent)
        probe = self.ImageDraw.Draw(self.Image.new("RGB", (8, 8)))
        size = 76
        while size > 44:
            font = self.font(size, " ".join(display))
            if probe.textlength(" ".join(display), font=font) <= 940:
                break
            size -= 4
        font = self.font(size, " ".join(display))
        # wrap to two lines if still too wide at the floor size
        rows = [list(range(len(display)))]
        if probe.textlength(" ".join(display), font=font) > 940 and len(display) > 1:
            mid = (len(display) + 1) // 2
            rows = [list(range(mid)), list(range(mid, len(display)))]
        space_w = probe.textlength(" ", font=font)
        row_height = round(size * 1.25)
        layer = self.Image.new("RGBA", (WIDTH, row_height * len(rows) + 16),
                               (0, 0, 0, 0))
        draw = self.ImageDraw.Draw(layer)
        for row_i, row in enumerate(rows):
            widths = [probe.textlength(display[i], font=font) for i in row]
            total = sum(widths) + space_w * (len(row) - 1)
            x = (WIDTH - total) / 2
            y = 8 + row_i * row_height
            for i, w in zip(row, widths):
                colour = highlight if chunk["words"][i] == active_global_index \
                    else (255, 255, 255)
                draw.text((x, y), display[i], font=font, fill=colour + (255,),
                          stroke_width=max(3, size // 14), stroke_fill=(5, 8, 18, 255))
                x += w + space_w
        self._caption_cache[key] = layer
        return layer

    def _draw_caption(self, frame, chunk, active, age):
        layer = self._caption_layer(chunk, active)
        scale = caption_pop_scale(age)
        if scale != 1.0:
            layer = layer.resize(
                (round(WIDTH * scale), round(layer.height * scale)),
                self.Image.BILINEAR)
        # Centred on y=1400; even at 1.06 pop the layer stays inside
        # the 1250-1550 safe zone and far below the face.
        frame.paste(layer, (round(540 - layer.width / 2),
                            round(1400 - layer.height / 2)), layer)

    def _build_endcard_layers(self):
        scale = min(842 / self.pose_sizes["main"][0],
                    520 / self.pose_sizes["main"][1])
        scale = min(scale, self._shared_scale(842, 520))
        trimmed_w, trimmed_h = self.pose_sizes["main"]
        base_target = (max(1, round(trimmed_w * scale)),
                       max(1, round(trimmed_h * scale)))
        name = self.config["channel_name"]
        font, size = self._fit_font(name, 84, 44, 880)
        name_layer = self.Image.new("RGBA", (WIDTH, size + 28), (0, 0, 0, 0))
        self.ImageDraw.Draw(name_layer).text(
            (540, 10), name, font=font, anchor="ma", fill=(255, 255, 255, 255))
        name_y = 480 + base_target[1] + 48
        end_layer = end_y = None
        end_line = self.episode.get("end_card_line")
        if end_line:
            font2, size2 = self._fit_font(end_line, 44, 32, 880)
            end_layer = self.Image.new("RGBA", (WIDTH, size2 + 24),
                                       (0, 0, 0, 0))
            self.ImageDraw.Draw(end_layer).text(
                (540, 8), end_line, font=font2, anchor="ma",
                fill=hex_to_rgb(self.accent) + (255,))
            end_y = name_y + size + 36
        self._endcard_layers = (scale, base_target, name_layer, name_y,
                                end_layer, end_y)

    def _end_card_frame(self, t):
        if self._endcard_layers is None:
            self._build_endcard_layers()
        (scale, base_target, name_layer, name_y,
         end_layer, end_y) = self._endcard_layers
        age = t - self.duration
        frame = self._background(t, len(self.episode["lines"]),
                                 _clamp01(age / 2))
        # Character bounce-in, then the same idle bob/sway as the scenes
        # (same t-based phase, so nothing jumps at the cut).
        p = _clamp01(age / 0.65)
        bounce = _ease_out_bounce(p)
        anim = _keyframe_scale(p, ((0.0, 0.9), (0.65, 1.03), (1.0, 1.0)))
        trimmed_w, trimmed_h = self.pose_sizes["main"]
        target = (max(1, round(trimmed_w * scale * anim)),
                  max(1, round(trimmed_h * scale * anim)))
        image, image_key = self._character_image("main", "hero", 0, target)
        phi = 2 * math.pi * t / SWAY_PERIOD
        sway = SWAY_PX * math.sin(phi)
        image = self._tilted(image, image_key, TILT_DEG * math.sin(phi))
        bob = -BOB_PX * math.sin(2 * math.pi * t / BOB_PERIOD)
        ground_y = 480 + base_target[1]
        feet_y = ground_y - 150 * (1.0 - bounce) + (bob if p >= 1.0 else 0.0)
        x = round(540 + sway - image.width / 2)
        y = round(feet_y - (image.height - CHAR_PAD))
        shadow_bob = bob if p >= 1.0 else -BOB_PX * (1.0 - bounce)
        self._shadow(frame, 540 + sway, ground_y + 8, target[0], shadow_bob)
        frame.paste(image, (x, y), image)
        # Channel name, then end line: slide up + fade in, staggered.
        for layer, layer_y, delay in ((name_layer, name_y, 0.18),
                                      (end_layer, end_y, 0.38)):
            if layer is None:
                continue
            q = _clamp01((age - delay) / 0.45)
            if q <= 0:
                continue
            eased = _ease_out_cubic(q)
            faded = self._with_alpha(layer, round(255 * eased))
            frame.paste(faded, (0, round(layer_y + 34 * (1.0 - eased))),
                        faded)
        return frame

    def frame(self, t):
        if t >= self.duration:
            return self._end_card_frame(t)
        line_index = 0
        for i, start in enumerate(self.line_starts):
            if t >= start:
                line_index = i
        line = self.episode["lines"][line_index]
        line_start = self.line_starts[line_index]
        line_end = (self.line_starts[line_index + 1]
                    if line_index + 1 < len(self.line_starts) else self.duration)
        progress = 0.0 if line_end <= line_start else \
            min(1.0, max(0.0, (t - line_start) / (line_end - line_start)))
        zoom = 1.00 + 0.04 * progress
        frame = self._background(t, line_index, progress)
        # Frame 0 is the poster: line 1 starts settled, entrances run
        # from line 2 on. Bob/sway/particles are at rest phase at t=0.
        age = 999.0 if line_index == 0 else t - line_start
        self._draw_character(frame, line.get("pose", "main"),
                             line.get("placement", "hero"),
                             line_index, t, zoom, age)
        self._draw_pill(frame, line_index, t, age)
        chunk = None
        for candidate in self.chunks:
            if candidate["start"] <= t < candidate["end"]:
                chunk = candidate
                break
        if chunk is None and self.chunks:
            chunk = self.chunks[-1] if t >= self.chunks[-1]["start"] else self.chunks[0]
        if chunk is not None:
            active = chunk["words"][0]
            for gi in chunk["words"]:
                if self.words[gi]["start"] <= t:
                    active = gi
            chunk_age = 999.0 if chunk is self.chunks[0] else t - chunk["start"]
            self._draw_caption(frame, chunk, active, chunk_age)
        return frame

    def render(self, out_path, run_dir):
        total_frames = math.ceil((self.duration + 2) * FPS)
        tmp_path = Path(run_dir) / ".tmp-silent.mp4"
        args = [
            "ffmpeg", "-y", "-hide_banner",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
            "-an", "-c:v", "libx264", "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "18",
            "-g", "15", "-keyint_min", "15", "-sc_threshold", "0",
            "-bf", "2",
            "-vf", "scale=in_range=full:out_range=limited:"
                   "out_color_matrix=bt709,"
                   "setparams=range=limited:color_primaries=bt709:"
                   "color_trc=bt709:colorspace=bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709", "-color_range", "tv",
            str(tmp_path),
        ]

        def write_frames(stdin):
            # Motion is continuous (bob, particles, entrances), so every
            # frame is rendered; caches keep this inside the time budget.
            for frame_index in range(total_frames):
                stdin.write(self.frame(frame_index / FPS).tobytes())

        run_ffmpeg(args, run_dir, stdin_writer=write_frames, what="render")
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise PackError("render produced no video — re-run the same command")
        tmp_path.replace(out_path)
        return total_frames


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(description="Render the silent video stage.")
    parser.add_argument("--episode", required=True)
    parser.add_argument("--timings", required=True)
    parser.add_argument("--character", required=True)
    parser.add_argument("--duration", required=True, type=float,
                        help="narration seconds")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        from _common import load_and_validate
        episode, errors, warnings = load_and_validate(args.episode)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if errors:
            for error in errors:
                print(f"error: {error}", file=sys.stderr)
            return 1
        words = load_timings(args.timings, episode)
        renderer = Renderer(episode, words, args.character, args.duration)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        renderer.render(out, out.parent)
        print(f"OK {out}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
