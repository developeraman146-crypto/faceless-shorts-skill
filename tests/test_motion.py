"""Motion pass tests (13 Dec 2026): the demo must not read as a still.

Deterministic motion only — same t, same frame, every run.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _common import load_and_validate  # noqa: E402
from render import (  # noqa: E402
    Renderer, caption_pop_scale, load_timings, pill_entrance,
    pose_pop_scale,
)


def mean_abs_diff(a, b, box):
    a, b = a.crop(box), b.crop(box)
    pa, pb = list(a.getdata()), list(b.getdata())
    return sum(abs(x[0] - y[0]) + abs(x[1] - y[1]) + abs(x[2] - y[2])
               for x, y in zip(pa, pb)) / (len(pa) * 3)


class EasingTest(unittest.TestCase):
    def test_pose_pop_overshoots_then_settles(self):
        self.assertAlmostEqual(pose_pop_scale(0.0), 0.96)
        self.assertGreater(max(pose_pop_scale(a / 100) for a in range(19)),
                           1.015)
        self.assertEqual(pose_pop_scale(0.18), 1.0)
        self.assertEqual(pose_pop_scale(5.0), 1.0)

    def test_pill_entrance_endpoints(self):
        scale, y_offset, alpha = pill_entrance(0.0)
        self.assertLess(scale, 0.9)
        self.assertLess(y_offset, -40)
        self.assertEqual(alpha, 0.0)
        self.assertEqual(pill_entrance(0.25), (1.0, 0.0, 1.0))
        self.assertGreater(
            max(pill_entrance(a / 100)[0] for a in range(26)), 1.02)

    def test_caption_pop_shrinks_to_rest(self):
        self.assertAlmostEqual(caption_pop_scale(0.0), 1.06)
        self.assertEqual(caption_pop_scale(0.12), 1.0)


class FrameMotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        episode, errors, _warnings = load_and_validate(
            ROOT / "examples" / "demo" / "episode.json")
        assert not errors, errors
        words = load_timings(ROOT / "examples" / "demo" / "timings.json",
                             episode)
        cls.duration = max(w["end"] for w in words)
        cls.renderer = Renderer(episode, words,
                                ROOT / "characters" / "placeholder",
                                cls.duration)

    def test_character_and_background_move_between_frames(self):
        a = self.renderer.frame(1.0)
        b = self.renderer.frame(1.5)
        # Character + glow region: bob/sway/tilt must be visible.
        self.assertGreater(
            mean_abs_diff(a, b, (240, 320, 840, 1320)), 1.0)
        # Background corners: particles/gradient drift, no captions here.
        corners = [(0, 0, 200, 300), (880, 0, 1080, 300),
                   (0, 1620, 200, 1920), (880, 1620, 1080, 1920)]
        self.assertGreater(
            sum(mean_abs_diff(a, b, box) for box in corners) / 4, 0.02)

    def test_frame_zero_is_settled_poster(self):
        # Pill fully present at t=0 (no entrance on line 1): the pill
        # region at t=0 matches its settled colour, not a faded one.
        frame = self.renderer.frame(0.0)
        self.assertEqual(frame.size, (1080, 1920))
        pill_centre = frame.getpixel((450, 185))
        self.assertGreater(sum(pill_centre), 300)  # accent pill, not bg

    def test_end_card_animates(self):
        early = self.renderer.frame(self.duration + 0.1)
        late = self.renderer.frame(self.duration + 1.5)
        self.assertGreater(
            mean_abs_diff(early, late, (240, 320, 840, 1200)), 1.0)

    def test_deterministic(self):
        self.assertEqual(self.renderer.frame(2.5).tobytes(),
                         self.renderer.frame(2.5).tobytes())


if __name__ == "__main__":
    unittest.main()
