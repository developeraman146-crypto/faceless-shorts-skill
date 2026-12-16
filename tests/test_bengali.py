"""Bengali caption support: validator coverage + font selection."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _common import validate_episode  # noqa: E402


class TestBengali(unittest.TestCase):
    def test_bengali_example_validates(self):
        ep = json.loads((ROOT / "examples/bengali/episode.json")
                        .read_text(encoding="utf-8"))
        errors, _warnings = validate_episode(ep)
        self.assertEqual(errors, [])

    def test_bengali_font_bundled(self):
        self.assertTrue(
            (ROOT / "assets/fonts/HindSiliguri-SemiBold.ttf").exists())

    def test_render_picks_bengali_font(self):
        src = (ROOT / "scripts/render.py").read_text(encoding="utf-8")
        self.assertIn("HindSiliguri-SemiBold", src)
        self.assertIn("\\u0980", src)


if __name__ == "__main__":
    unittest.main()
