"""Character check: contact sheet with the caption safe zone drawn.

Public form (Cycle 46):
  python scripts/character_check.py characters/<name> [--out PATH]
Default output out/character-check-<name>.png under the cwd.
Poses use render.py's exact normalisation (shared scale, alpha-bbox
trim, feet on the baseline), drawn at half scale in 2x2 panels.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    PackError, fail, guard_pillow, hex_to_rgb, load_character_config,
    load_pose, setup_io,
)
from render import BASELINE_Y, POSES  # noqa: E402

PANEL_W, PANEL_H = 540, 960
SAFE_TOP, SAFE_BOTTOM = 1250, 1550  # caption safe zone, full-frame y


def inspect_pose_file(path):
    """Warnings from the raw file: opaque, edge-touching, small."""
    Image, _d, _f, _filter = guard_pillow()
    warnings = []
    try:
        img = Image.open(path)
        img.load()
    except Exception:
        raise PackError(f"{path}: cannot read this image — re-export it as PNG")
    width, height = img.size
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info)
    if not has_alpha:
        warnings.append(
            f"{path.name}: no alpha channel — an opaque rectangle will "
            "show around the character; export a transparent PNG "
            "(this pack does no background removal; see the README)"
        )
    else:
        alpha = img.convert("RGBA").getchannel("A")
        bbox = alpha.point(lambda a: 255 if a > 8 else 0).getbbox()
        if bbox and (bbox[0] <= 0 or bbox[1] <= 0
                     or bbox[2] >= width or bbox[3] >= height):
            warnings.append(
                f"{path.name}: artwork touches the image edge — it will "
                "look sliced; add transparent padding around the pose"
            )
    if max(width, height) < 800:
        warnings.append(
            f"{path.name}: {width}x{height} is under 800 px on its long "
            "side — it will look soft at 1080 wide; export larger art"
        )
    img.close()
    return warnings


def check_character(folder, out_path):
    """Validate + render the contact sheet. Returns (path, warnings)."""
    Image, ImageDraw, ImageFont, _filter = guard_pillow()
    folder = Path(folder)
    if not folder.is_dir():
        raise PackError(
            f"character folder {folder} does not exist — create it with "
            "at least main.png inside, then re-run"
        )
    config = load_character_config(folder)  # same loader as render
    main_path = folder / "main.png"
    if not main_path.exists():
        raise PackError(
            f"{main_path} is missing — a character folder needs at least "
            "main.png (one transparent PNG works; it is the fallback for "
            "every missing pose)"
        )
    warnings = []
    poses, sizes = {}, {}
    for pose in POSES:
        path = folder / f"{pose}.png"
        if pose != "main" and not path.exists():
            warnings.append(
                f"note: {pose}.png is missing — lines using it fall back "
                "to main")
            continue
        warnings.extend(inspect_pose_file(path))
        image, size, load_warnings = load_pose(path, required=(pose == "main"))
        warnings.extend(load_warnings)
        if image is not None:
            poses[pose] = image
            sizes[pose] = size
        elif pose != "main":
            warnings.append(
                f"note: {pose}.png renders as the main fallback")
    # shared scale at half-size hero box, exactly like render.py
    scale = min(min(842 / w, 1000 / h) for w, h in sizes.values()) / 2
    sheet = Image.new("RGB", (PANEL_W * 2, PANEL_H * 2), (11, 16, 32))
    draw = ImageDraw.Draw(sheet, "RGBA")
    try:
        from _common import REPO_ROOT
        font = ImageFont.truetype(
            str(REPO_ROOT / "assets" / "fonts" / "Inter-ExtraBold.ttf"), 34)
        small = ImageFont.truetype(
            str(REPO_ROOT / "assets" / "fonts" / "Inter-ExtraBold.ttf"), 24)
    except Exception:
        font = ImageFont.load_default(size=34)
        small = ImageFont.load_default(size=24)
    accent = hex_to_rgb(config["accent_color"])
    for index, pose in enumerate(POSES):
        ox, oy = (index % 2) * PANEL_W, (index // 2) * PANEL_H
        # panel background gradient stand-in + safe-zone band
        draw.rectangle((ox, oy, ox + PANEL_W - 1, oy + PANEL_H - 1),
                       fill=(20, 28, 52, 255), outline=(70, 84, 120, 255))
        band_top = oy + SAFE_TOP // 2
        band_bottom = oy + SAFE_BOTTOM // 2
        draw.rectangle((ox, band_top, ox + PANEL_W - 1, band_bottom),
                       fill=(255, 60, 60, 70))
        draw.line((ox, band_top, ox + PANEL_W, band_top),
                  fill=(255, 80, 80, 255), width=2)
        draw.line((ox, band_bottom, ox + PANEL_W, band_bottom),
                  fill=(255, 80, 80, 255), width=2)
        shown = pose if pose in poses else "main"
        trimmed_w, trimmed_h = sizes[shown]
        target = (max(1, round(trimmed_w * scale)),
                  max(1, round(trimmed_h * scale)))
        image = poses[shown].resize(target, Image.BILINEAR)
        x = ox + round(PANEL_W / 2 - target[0] / 2)
        y = oy + BASELINE_Y // 2 - target[1]
        sheet.paste(image, (x, y), image)
        label = pose if pose in poses else f"{pose} (falls back to main)"
        draw.text((ox + 20, oy + 16), label, font=font, fill=(255, 255, 255))
        draw.text((ox + 20, band_top + 8), "caption safe zone",
                  font=small, fill=(255, 160, 160))
        # accent pill mock at render position
        draw.rounded_rectangle(
            (ox + PANEL_W // 2 - 110, oy + 85, ox + PANEL_W // 2 + 110,
             oy + 127), radius=21, fill=accent + (255,))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".tmp-{out_path.name}"
    sheet.save(tmp, format="PNG")
    tmp.replace(out_path)
    return out_path, warnings


def main(argv=None):
    setup_io()
    parser = argparse.ArgumentParser(
        description="Render a character contact sheet with the caption "
                    "safe zone drawn.")
    parser.add_argument("character", help="path to characters/<name>")
    parser.add_argument("--out", default=None,
                        help="output PNG (default out/character-check-"
                             "<name>.png)")
    args = parser.parse_args(argv)
    try:
        folder = Path(args.character)
        out = Path(args.out) if args.out else (
            Path.cwd() / "out" / f"character-check-{folder.name}.png")
        path, warnings = check_character(folder, out)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        print(f"contact sheet: {path}")
        print(f"OK {path}")
        return 0
    except PackError as exc:
        raise fail(str(exc))
    except KeyboardInterrupt:
        print("interrupted — nothing was updated", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
