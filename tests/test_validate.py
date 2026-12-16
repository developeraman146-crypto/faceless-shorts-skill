import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _common import (  # noqa: E402
    PackError, build_metadata, chunk_line, load_character_config,
    load_pose, strict_load_json, validate_episode, write_text,
)
from render import load_timings  # noqa: E402


def source(sid, tier="primary", publisher="NASA Science",
           url="https://science.nasa.gov/venus/facts/",
           published="2026-12-01", accessed="2026-12-13"):
    return {"id": sid, "title": f"Source {sid}", "publisher": publisher,
            "url": url, "published_at": published,
            "accessed_at": accessed, "tier": tier}


def episode(lines, sources=(), **extra):
    data = {"schema_version": 1, "topic": "Venus",
            "date_window": "evergreen", "title": "A Day on Venus",
            "lines": lines, "sources": list(sources)}
    data.update(extra)
    return data


def fact(text, ids, **extra):
    line = {"text": text, "kind": "fact", "source_ids": ids,
            "evidence": "The source states this directly."}
    line.update(extra)
    return line


def framing(text, **extra):
    line = {"text": text, "kind": "framing", "source_ids": []}
    line.update(extra)
    return line


PRIMARY = source("nasa")
SECONDARY_A = source("a", "secondary", "Alpha News", "https://alpha.example/story")
SECONDARY_B = source("b", "secondary", "Beta Times", "https://beta.example/report")


class ValidatorTests(unittest.TestCase):
    def errors(self, data):
        errors, _warnings = validate_episode(data)
        return errors

    def test_fact_line_without_sources_rejected(self):
        data = episode([fact("Venus spins slowly and backwards today.", [])])
        self.assertTrue(any("no source_ids" in e for e in self.errors(data)))

    def test_number_line_one_secondary_rejected(self):
        data = episode(
            [fact("Venus takes 243 Earth days to spin once.", ["a"])],
            [SECONDARY_A])
        self.assertTrue(any("high-risk" in e for e in self.errors(data)))

    def test_number_line_one_primary_passes(self):
        data = episode(
            [fact("Venus takes 243 Earth days to spin once.", ["nasa"])],
            [PRIMARY])
        self.assertEqual([], self.errors(data))

    def test_number_line_two_independent_secondaries_pass(self):
        data = episode(
            [fact("Venus takes 243 Earth days to spin once.", ["a", "b"])],
            [SECONDARY_A, SECONDARY_B])
        self.assertEqual([], self.errors(data))

    def test_two_secondaries_same_publisher_rejected(self):
        other = source("b", "secondary", "Alpha News", "https://other.example/x")
        data = episode(
            [fact("Venus takes 243 Earth days to spin once.", ["a", "b"])],
            [SECONDARY_A, other])
        self.assertTrue(any("high-risk" in e for e in self.errors(data)))

    def test_two_secondaries_same_hostname_rejected(self):
        other = source("b", "secondary", "Beta Times", "https://alpha.example/other")
        data = episode(
            [fact("Venus takes 243 Earth days to spin once.", ["a", "b"])],
            [SECONDARY_A, other])
        self.assertTrue(any("high-risk" in e for e in self.errors(data)))

    def test_same_url_two_ids_rejected(self):
        dupe = source("b", "secondary", "Beta Times", "https://alpha.example/story/")
        data = episode(
            [fact("Venus takes 243 Earth days to spin once.", ["a", "b"])],
            [SECONDARY_A, dupe])
        self.assertTrue(any("same URL" in e for e in self.errors(data)))

    def test_number_pill_not_mapped_rejected(self):
        line = fact("Venus spins slowly and backwards today.", ["nasa"],
                    pill={"text": "243 DAYS", "source_ids": []})
        data = episode([line], [PRIMARY])
        self.assertTrue(any("pill" in e for e in self.errors(data)))

    def test_spelled_number_one_secondary_rejected(self):
        data = episode(
            [fact("Three million people watched the launch today.", ["a"])],
            [SECONDARY_A])
        self.assertTrue(any("high-risk" in e for e in self.errors(data)))

    def test_spelled_number_framing_no_sources_rejected(self):
        data = episode([framing("Three million people watched the launch today.")])
        self.assertTrue(any("high-risk" in e for e in self.errors(data)))

    def test_bracketed_number_on_non_numeric_token_rejected(self):
        line = framing(
            "The studio cost almost nothing to run today.",
            spoken="The studio cost [three million dollars] nothing to run today.")
        # unit counts: text 8, spoken units 7 -> also mismatch; make counts equal
        line = framing(
            "The studio cost peanuts to run today friend.",
            spoken="The studio cost [three million dollars] to run today friend.")
        data = episode([line])
        self.assertTrue(any("not numeric" in e for e in self.errors(data)))

    def test_orphan_source_rejected(self):
        data = episode([framing("One topic went in today.")], [PRIMARY])
        self.assertTrue(any("orphan" in e for e in self.errors(data)))

    def test_empty_lines_rejected(self):
        self.assertTrue(self.errors(episode([])))

    def test_31_token_line_rejected(self):
        data = episode([framing(" ".join(["word"] * 31) + ".")])
        self.assertTrue(any("30-token" in e for e in self.errors(data)))

    def test_361_token_episode_rejected(self):
        lines = [framing(" ".join(["word"] * 28) + ".") for _ in range(13)]
        self.assertTrue(any("360-token" in e for e in self.errors(episode(lines))))

    def test_13_lines_only_warns(self):
        lines = [framing("One topic went in today friend.") for _ in range(13)]
        errors, warnings = validate_episode(episode(lines))
        self.assertEqual([], errors)
        self.assertTrue(any("13 lines" in w for w in warnings))

    def test_unbracketed_expansion_rejected(self):
        line = fact("It cost $183 in 2026.", ["nasa"],
                    spoken="It cost a hundred and eighty-three dollars in twenty twenty-six.")
        data = episode([line], [PRIMARY])
        self.assertTrue(any("bracket" in e for e in self.errors(data)))

    def test_bracketed_expansion_passes(self):
        line = fact(
            "It cost $183 in 2026.", ["nasa"],
            spoken="It cost [a hundred and eighty-three dollars] in [twenty twenty-six].")
        data = episode([line], [PRIMARY])
        self.assertEqual([], self.errors(data))

    def test_unbalanced_brackets_rejected(self):
        line = framing("One topic went in today friend.",
                       spoken="One topic [went in today friend.")
        self.assertTrue(any("unbalanced" in e
                            for e in self.errors(episode([line]))))

    def test_stale_breaking_source_warns(self):
        old = source("nasa", published="2026-11-01", accessed="2026-12-13")
        data = episode(
            [fact("Venus spins slowly and backwards today.", ["nasa"])],
            [old], date_window="breaking news today")
        errors, warnings = validate_episode(data)
        self.assertEqual([], errors)
        self.assertTrue(any("breaking-news" in w for w in warnings))

    def test_emoji_in_pill_and_line_rejected(self):
        line = framing("One topic went in today friend.",
                       pill={"text": "HOT 🔥", "source_ids": []})
        self.assertTrue(any("emoji" in e for e in self.errors(episode([line]))))
        line = framing("One topic went in today 🔥 friend.")
        self.assertTrue(any("emoji" in e for e in self.errors(episode([line]))))

    def test_arabic_and_cjk_lines_rejected(self):
        for text in ("The word سلام means peace in Arabic today.",
                     "The word 平和 means peace in Japanese today."):
            self.assertTrue(
                any("transliterate" in e
                    for e in self.errors(episode([framing(text)]))), text)

    def test_standalone_one_framing_passes(self):
        data = episode([framing("One topic went in. A script came out.")])
        self.assertEqual([], self.errors(data))

    def test_accented_latin_curly_apostrophe_passes(self):
        data = episode([framing("Renée’s café opened near the old harbour today.")])
        self.assertEqual([], self.errors(data))

    def test_emoji_in_title_passes(self):
        data = episode([framing("One topic went in today friend.")],
                       title="Venus 🔥 outlasts its year")
        self.assertEqual([], self.errors(data))

    def test_string_pill_rejected(self):
        line = framing("One topic went in today friend.", pill="$0 FEES")
        self.assertTrue(any("pill must be an object" in e
                            for e in self.errors(episode([line]))))

    def test_unknown_field_rejected(self):
        line = fact("Venus spins slowly and backwards today.", ["nasa"])
        line["source_id"] = "nasa"
        data = episode([line], [PRIMARY])
        self.assertTrue(any("unknown field" in e for e in self.errors(data)))

    def test_schema_version_rejected(self):
        data = episode([framing("One topic went in today friend.")],
                       schema_version=2)
        self.assertTrue(any("schema_version" in e for e in self.errors(data)))

    def test_long_pill_warns(self):
        line = framing("One topic went in today friend.",
                       pill={"text": "A" * 25, "source_ids": []})
        errors, warnings = validate_episode(episode([line]))
        self.assertEqual([], errors)
        self.assertTrue(any("pill" in w and "24" in w for w in warnings))

    def test_bundled_examples_pass_clean(self):
        for name in ("demo", "evergreen"):
            data = strict_load_json(ROOT / "examples" / name / "episode.json")
            errors, warnings = validate_episode(data)
            self.assertEqual([], errors, name)
            self.assertEqual([], warnings, name)


class StrictJsonTests(unittest.TestCase):
    def write(self, folder, name, content_bytes):
        path = Path(folder) / name
        path.write_bytes(content_bytes)
        return path

    def test_duplicate_top_level_key_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, "episode.json",
                              b'{"lines": [], "lines": []}')
            with self.assertRaises(PackError) as ctx:
                strict_load_json(path)
            self.assertIn("lines", str(ctx.exception))

    def test_duplicate_key_inside_line_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(
                tmp, "episode.json",
                b'{"lines": [{"text": "a", "text": "b"}]}')
            with self.assertRaises(PackError) as ctx:
                strict_load_json(path)
            self.assertIn("text", str(ctx.exception))

    def test_bom_loads_and_validates(self):
        data = episode([framing("One topic went in today friend.")])
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, "episode.json",
                              b"\xef\xbb\xbf" + json.dumps(data).encode("utf-8"))
            loaded = strict_load_json(path)
            errors, _ = validate_episode(loaded)
            self.assertEqual([], errors)

    def test_nan_and_invalid_utf8_error_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, "a.json", b'{"x": NaN}')
            with self.assertRaises(PackError):
                strict_load_json(path)
            path = self.write(tmp, "b.json", b'{"x": "\xff"}')
            with self.assertRaises(PackError):
                strict_load_json(path)


class EncodingTests(unittest.TestCase):
    def test_cp1252_console_bengali_folder(self):
        data = episode([framing("One topic went in today friend.")])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "বাংলা"
            folder.mkdir()
            path = folder / "episode.json"
            write_text(path, json.dumps(data, ensure_ascii=False))
            env = dict(os.environ, PYTHONIOENCODING="cp1252")
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "validate.py"), str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
            self.assertEqual(0, proc.returncode, proc.stderr)
            self.assertIn("বাংলা", proc.stdout.decode("utf-8"))

    def test_metadata_emoji_title_utf8_lf(self):
        data = episode([framing("One topic went in today friend.")],
                       title="Venus 🔥 outlasts its year")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "meta.txt"
            write_text(path, build_metadata(data))
            raw = path.read_bytes()
            self.assertIn("🔥".encode("utf-8"), raw)
            self.assertNotIn(b"\r\n", raw)

    def test_metadata_invents_no_tags(self):
        data = episode([framing("One topic went in today friend.")])
        text = build_metadata(data)
        self.assertIn("Tags: \n", text)
        self.assertNotIn("#", text.split("Sources:")[0].split("Description:")[1])


class CharacterTests(unittest.TestCase):
    def config(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            if payload is not None:
                write_text(Path(tmp) / "character.json", json.dumps(payload))
            return load_character_config(tmp)

    def test_missing_and_empty_config_ok(self):
        self.assertEqual("#FFD23F", self.config(None)["accent_color"])
        self.assertEqual("YOUR CHANNEL", self.config({})["channel_name"])

    def test_bad_configs_rejected(self):
        for payload in ({"accent_colour": "#FFD23F"},
                        {"accent_color": "yellow"},
                        {"accent_color": "#FD3"},
                        {"allow_flip": "false"},
                        {"voice_preset": "af_sky"},
                        {"channel_name": "x" * 41},
                        {"anchor": "top-left"}):
            with self.assertRaises(PackError, msg=str(payload)):
                self.config(payload)


class PoseTests(unittest.TestCase):
    def make_png(self, folder, name, size=(100, 100), colour=(255, 0, 0, 255)):
        from PIL import Image
        path = Path(folder) / name
        Image.new("RGBA", size, colour).save(path)
        return path

    def test_transparent_main_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_png(tmp, "main.png", colour=(0, 0, 0, 0))
            with self.assertRaises(PackError):
                load_pose(path, required=True)

    def test_transparent_optional_warns_and_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_png(tmp, "point.png", colour=(0, 0, 0, 0))
            image, _size, warnings = load_pose(path, required=False)
            self.assertIsNone(image)
            self.assertTrue(warnings)

    def test_truncated_png_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_png(tmp, "main.png")
            raw = path.read_bytes()
            path.write_bytes(raw[:len(raw) // 2])
            with self.assertRaises(PackError):
                load_pose(path, required=True)

    def test_oversized_side_errors_before_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.make_png(tmp, "main.png", size=(8193, 10))
            with self.assertRaises(PackError) as ctx:
                load_pose(path, required=True)
            self.assertIn("4096", str(ctx.exception))


class ChunkerTests(unittest.TestCase):
    def chunks_text(self, line):
        words = line.split()
        return [" ".join(words[i].strip(".,;:!?").upper() for i in chunk)
                for chunk in chunk_line(words)]

    def test_demo_line_one_chunks(self):
        self.assertEqual(
            ["THIS NEWS SHORT", "COST ZERO DOLLARS", "IN SOFTWARE AND", "API FEES"],
            self.chunks_text(
                "This news Short cost zero dollars in software and API fees."))

    def test_punctuation_segments_stay_whole(self):
        self.assertEqual(
            ["NO CLOUD VOICE", "NO STOCK FOOTAGE", "NO EDITOR TIMELINE"],
            self.chunks_text(
                "No cloud voice. No stock footage. No editor timeline."))

    def test_eleven_words_split_3_3_3_2(self):
        words = [f"w{i}" for i in range(11)]
        sizes = [len(c) for c in chunk_line(words)]
        self.assertEqual([3, 3, 3, 2], sizes)

    def test_no_chunk_over_24_chars(self):
        line = "Extraordinary claims require extraordinary evidence today friend"
        for chunk in self.chunks_text(line):
            self.assertLessEqual(len(chunk), 24)


class TimingsTests(unittest.TestCase):
    def test_overlapping_timings_rejected(self):
        data = episode([framing("One topic went in.")])
        timings = {"words": [
            {"word": "One", "start": 0.05, "end": 0.4, "line_index": 0},
            {"word": "topic", "start": 0.3, "end": 0.6, "line_index": 0},
            {"word": "went", "start": 0.65, "end": 0.9, "line_index": 0},
            {"word": "in.", "start": 0.95, "end": 1.2, "line_index": 0},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timings.json"
            write_text(path, json.dumps(timings))
            with self.assertRaises(PackError):
                load_timings(path, data)


if __name__ == "__main__":
    unittest.main()
