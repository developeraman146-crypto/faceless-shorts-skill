"""Session B tests: mocked synthesis/transcription, no network,
no real models. Must pass on a machine with only Pillow installed."""
import argparse
import array
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _common import (  # noqa: E402
    PackError, acquire_lock, build_metadata, episode_slug, hash_payload,
    load_character_config, load_pose, load_pronunciations,
    prepared_spoken_lines, release_lock, run_ffmpeg, strict_load_json,
    warn_unused_pronunciations, write_text,
)
import captions as captions_stage  # noqa: E402
import doctor as doctor_stage  # noqa: E402
import make as make_stage  # noqa: E402
import setup as setup_stage  # noqa: E402
import voice as voice_stage  # noqa: E402
from character_check import check_character  # noqa: E402


def framing(text, **extra):
    line = {"text": text, "kind": "framing", "source_ids": []}
    line.update(extra)
    return line


def episode(lines, sources=(), **extra):
    data = {"schema_version": 1, "topic": "Venus",
            "date_window": "evergreen", "title": "A Day on Venus",
            "lines": lines, "sources": list(sources)}
    data.update(extra)
    return data


def heard(words, start=0.0, step=0.4):
    out, t = [], start
    for word in words:
        out.append({"word": word, "start": round(t, 3),
                    "end": round(t + step * 0.8, 3)})
        t += step
    return out


class ChunkGroupingTests(unittest.TestCase):
    def test_two_16_word_lines_two_chunks(self):
        self.assertEqual([[0], [1]], voice_stage.group_chunks([16, 16]))

    def test_greedy_and_short_final(self):
        self.assertEqual([[0, 1], [2]], voice_stage.group_chunks([20, 10, 5]))
        self.assertEqual([[0]], voice_stage.group_chunks([30]))

    def test_synthesize_mock_chunks_and_gaps(self):
        data = episode([framing(" ".join(["word"] * 16) + "."),
                        framing(" ".join(["term"] * 16) + ".")])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "narration.wav"
            payload = voice_stage.synthesize(
                data, "af_heart", 1.0, {}, out,
                synth_fn=lambda text: [0.1] * 24000)  # 1s per chunk
            self.assertEqual(2, len(payload["chunks"]))
            self.assertEqual(0.0, payload["chunks"][0]["start"])
            self.assertEqual(1.2, payload["chunks"][1]["start"])  # 0.2 gap
            with wave.open(str(out), "rb") as wav:
                self.assertEqual(24000, wav.getframerate())
                self.assertEqual(1, wav.getnchannels())

    def test_unknown_preset_and_speed(self):
        with self.assertRaises(PackError):
            voice_stage.check_preset("af_sky")
        with self.assertRaises(PackError):
            voice_stage.check_speed(0.5)
        with self.assertRaises(PackError):
            voice_stage.check_speed(1.2)

    def test_audition_mock_writes_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp) / "episode.json"
            write_text(ep, json.dumps(episode(
                [framing("One topic went in today friend.")])))
            written = voice_stage.audition(
                ep, Path(tmp) / "out",
                synth_fn=lambda text, preset: [0.1] * 2400)
            self.assertEqual(4, len(written))
            self.assertTrue(all(p.exists() for p in written))


class DurationGateTests(unittest.TestCase):
    def test_177_stops_175_proceeds(self):
        with self.assertRaises(PackError) as ctx:
            make_stage.duration_gate(177)
        self.assertIn("177", str(ctx.exception))
        make_stage.duration_gate(175)  # no raise


class AlignmentTests(unittest.TestCase):
    def test_two_lines_one_chunk_separate_windows(self):
        data = episode([framing("One topic went in."),
                        framing("A script came out today.")])
        words = heard("One topic went in A script came out today".split())
        chunks = {"chunks": [{"line_indices": [0, 1], "start": 0.0,
                              "end": 3.6}]}
        timings, lines = captions_stage.build_timings(
            data, {}, words, 3.6, chunks)
        self.assertEqual(0.0, lines["lines"][0]["start"])
        self.assertAlmostEqual(1.6, lines["lines"][1]["start"])
        self.assertEqual(9, len(timings["words"]))

    def test_byo_no_chunks_aligns(self):
        data = episode([framing("One topic went in today.")])
        words = heard("One topic went in today".split())
        timings, _lines = captions_stage.build_timings(
            data, {}, words, 2.0, None)
        self.assertEqual(5, len(timings["words"]))

    def test_mismatch_fails_naming_weak_line(self):
        data = episode([framing("One topic went in today."),
                        framing("Venus spins backwards slowly now.")])
        words = heard("One topic went in today completely different "
                      "words appear here".split())
        with self.assertRaises(PackError) as ctx:
            captions_stage.build_timings(data, {}, words, 4.0, None)
        self.assertIn("line 2", str(ctx.exception))
        self.assertIn("no timings", str(ctx.exception))

    def test_bracket_expansion_one_display_word(self):
        data = episode([framing(
            "It cost $183 in 2026.",
            spoken="It cost [a hundred and eighty-three dollars] in "
                   "[twenty twenty-six].")])
        words = heard("It cost a hundred and eighty-three dollars in "
                      "twenty twenty-six".split())
        timings, _ = captions_stage.build_timings(data, {}, words, 4.4, None)
        display = [w["word"] for w in timings["words"]]
        self.assertEqual(["It", "cost", "$183", "in", "2026."], display)
        money = timings["words"][2]
        self.assertAlmostEqual(words[2]["start"], money["start"])
        self.assertAlmostEqual(words[6]["end"], money["end"])

    def test_heard_digits_align_to_spoken_number_words(self):
        # Whisper hears "243"; the script says the words (evergreen).
        data = episode([framing(
            "One spin takes 243 Earth days.",
            spoken="One spin takes [two hundred and forty-three] "
                   "Earth days.")])
        words = heard("One spin takes 243 Earth days".split())
        timings, _ = captions_stage.build_timings(data, {}, words, 2.4, None)
        self.assertEqual(["One", "spin", "takes", "243", "Earth", "days."],
                         [w["word"] for w in timings["words"]])

    def test_pronunciation_expansion_merges(self):
        data = episode([framing("The GIF file opened today.")])
        table = {"gif": "jiff"}
        words = heard("The jiff file opened today".split())
        timings, _ = captions_stage.build_timings(
            data, table, words, 2.0, None)
        self.assertEqual("GIF", timings["words"][1]["word"])


class PronunciationTests(unittest.TestCase):
    def load(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pronunciations.json"
            write_text(path, payload if isinstance(payload, str)
                       else json.dumps(payload))
            return load_pronunciations(path)

    def test_case_insensitive_punctuation_preserved(self):
        from _common import apply_pronunciations
        text, used = apply_pronunciations("The GIF, gif!", {"gif": "jiff"})
        self.assertEqual("The jiff, jiff!", text)
        self.assertEqual({"gif"}, used)

    def test_no_recursive_reapplication(self):
        from _common import apply_pronunciations
        text, _ = apply_pronunciations("alpha beta",
                                       {"alpha": "beta", "beta": "gamma"})
        self.assertEqual("beta gamma", text)

    def test_number_word_and_digits_rejected(self):
        for payload in ({"x": "three"}, {"x": "3"}, {"x": "best"},
                        {"x": "causes"}):
            with self.assertRaises(PackError, msg=str(payload)):
                self.load(payload)

    def test_duplicate_normalised_keys_rejected(self):
        with self.assertRaises(PackError):
            self.load({"GIF": "jiff", "gif": "giff"})

    def test_line_expanding_past_30_rejected(self):
        data = episode([framing(" ".join(["word"] * 29) + " GIF.")])
        with self.assertRaises(PackError):
            prepared_spoken_lines(data, {"gif": "jiff jiff jiff"})

    def test_unused_entry_warns_by_name(self):
        data = episode([framing("One topic went in today.")])
        _t, _c, unused = prepared_spoken_lines(data, {"gif": "jiff"})
        self.assertEqual(["gif"], unused)
        err = io.StringIO()
        with redirect_stderr(err):
            warn_unused_pronunciations(unused)
        self.assertIn("gif", err.getvalue())

    def test_whitespace_only_edit_same_hash(self):
        a = self.load('{"gif": "jiff"}')
        b = self.load('{  "gif" :  "jiff"  }')
        self.assertEqual(hash_payload(dict(sorted(a.items()))),
                         hash_payload(dict(sorted(b.items()))))


class StrictJsonSessionBTests(unittest.TestCase):
    def test_duplicate_key_character_and_pronunciations(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_text(Path(tmp) / "character.json",
                       '{"accent_color": "#FFD23F", "accent_color": "#000000"}')
            with self.assertRaises(PackError) as ctx:
                load_character_config(tmp)
            self.assertIn("accent_color", str(ctx.exception))
            path = Path(tmp) / "pronunciations.json"
            write_text(path, '{"gif": "jiff", "gif": "giff"}')
            with self.assertRaises(PackError):
                load_pronunciations(path)

    def test_bom_loads_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pronunciations.json"
            path.write_bytes(b"\xef\xbb\xbf" + b'{"gif": "jiff"}')
            self.assertEqual({"gif": "jiff"}, load_pronunciations(path))
            write_text(Path(tmp) / "character.json", "{}")
            raw = (Path(tmp) / "character.json").read_bytes()
            (Path(tmp) / "character.json").write_bytes(b"\xef\xbb\xbf" + raw)
            self.assertEqual("#FFD23F",
                             load_character_config(tmp)["accent_color"])


class ModelRuleTests(unittest.TestCase):
    def test_size_name_repo_id_missing_path_rejected(self):
        for value in ("large-v3", "Systran/faster-whisper-large-v3",
                      "/nonexistent/model-dir"):
            with self.assertRaises(PackError, msg=value):
                captions_stage.resolve_model_dir(value)

    def test_local_dir_with_model_bin_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model.bin").write_bytes(b"x")
            self.assertEqual(Path(tmp),
                             captions_stage.resolve_model_dir(tmp))

    def test_transcribe_uses_local_files_only(self):
        captured = {}

        class FakeModel:
            def __init__(self, path, **kwargs):
                captured.update(kwargs)

            def transcribe(self, wav, **kwargs):
                return [], None

        fake = mock.MagicMock()
        fake.WhisperModel = FakeModel
        with mock.patch.dict(sys.modules, {"faster_whisper": fake}):
            captions_stage.transcribe("x.wav", Path("/models/base.en"))
        self.assertTrue(captured["local_files_only"])


class SetupRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "models"
        self.content = b"model-bytes" * 100
        spec = {"rel": "fake.bin", "url": "https://example.invalid/fake",
                "size": len(self.content),
                "sha256": hashlib.sha256(self.content).hexdigest(),
                "label": "fake"}
        self.spec = spec
        patcher = mock.patch.object(setup_stage, "MODEL_FILES", [spec])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.calls = []

    def opener_ok(self, url):
        self.calls.append(url)
        return io.BytesIO(self.content)

    def run_setup_case(self, opener=None, free=10 ** 9):
        out = io.StringIO()
        with redirect_stdout(out):
            setup_stage.run_setup(self.dir, opener=opener or self.opener_ok,
                                  free_bytes=free, preflight=False)
        return out.getvalue()

    def test_budget_stated_before_download(self):
        text = self.run_setup_case()
        self.assertLess(text.index("budget"), text.index("downloading"))

    def test_verified_file_not_redownloaded(self):
        self.run_setup_case()
        self.calls.clear()
        text = self.run_setup_case()
        self.assertEqual([], self.calls)
        self.assertIn("nothing to download", text)

    def test_truncated_file_redownloaded(self):
        self.run_setup_case()
        (self.dir / "fake.bin").write_bytes(b"short")
        self.calls.clear()
        self.run_setup_case()
        self.assertEqual(1, len(self.calls))
        self.assertEqual(self.content, (self.dir / "fake.bin").read_bytes())

    def test_midstream_failure_leaves_nothing(self):
        class Boom(io.BytesIO):
            def read(self, n=-1):
                raise OSError("connection dropped")
        with self.assertRaises(PackError):
            self.run_setup_case(opener=lambda url: Boom())
        self.assertFalse((self.dir / "fake.bin").exists())
        self.assertFalse((self.dir / "fake.bin.part").exists())

    def test_checksum_mismatch_installs_nothing(self):
        with self.assertRaises(PackError):
            self.run_setup_case(opener=lambda url: io.BytesIO(b"x" * len(self.content)))
        self.assertFalse((self.dir / "fake.bin").exists())
        self.assertFalse((self.dir / "fake.bin.part").exists())

    def test_insufficient_disk_errors_before_download(self):
        with self.assertRaises(PackError):
            self.run_setup_case(free=1000)
        self.assertEqual([], self.calls)

    def test_setup_lock_refuses_second(self):
        self.dir.mkdir(parents=True)
        token = acquire_lock(self.dir / ".setup.lock")
        try:
            with self.assertRaises(PackError):
                self.run_setup_case()
        finally:
            release_lock(self.dir / ".setup.lock", token)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg needed")
class ByoIngestTests(unittest.TestCase):
    def make_audio(self, folder, name="voice.m4a", lead=1.5, trail=3.0,
                   tone_db=0, pause=False):
        # tone burst(s) with lead/trail silence, AAC in M4A
        path = Path(folder) / name
        if pause:
            src = ("sine=frequency=440:duration=0.6,adelay=0,"
                   "apad=pad_dur=0.8")
            filt = f"[0:a]atrim=0:1.4,adelay={int(lead*1000)}:all=1," \
                   f"apad=pad_dur={trail}[out]"
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                   "-i", "sine=frequency=440:duration=0.6",
                   "-f", "lavfi", "-i", "sine=frequency=440:duration=0.6",
                   "-filter_complex",
                   f"[0:a][1:a]concat=n=2:v=0:a=1,adelay={int(lead*1000)}:all=1,apad=pad_dur={trail}[out]",
                   "-map", "[out]", "-c:a", "aac", str(path)]
        else:
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                   "-i", "sine=frequency=440:duration=1.0",
                   "-af", f"volume={tone_db}dB,adelay={int(lead*1000)}:all=1,"
                          f"apad=pad_dur={trail}",
                   "-c:a", "aac", str(path)]
        subprocess.run(cmd, check=True)
        return path

    def test_trim_lead_trail_and_source_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.make_audio(tmp)
            before = src.read_bytes()
            dest = Path(tmp) / "narration.wav"
            duration, head, tail = voice_stage.ingest_byo(src, dest, tmp)
            self.assertAlmostEqual(1.5, duration, delta=0.25)  # 0.15+1+0.35
            self.assertGreater(head, 1.0)
            self.assertGreater(tail, 2.0)
            self.assertEqual(before, src.read_bytes())
            with wave.open(str(dest), "rb") as wav:
                self.assertEqual((1, 2, 24000),
                                 (wav.getnchannels(), wav.getsampwidth(),
                                  wav.getframerate()))

    def test_quiet_recording_still_trims(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.make_audio(tmp, tone_db=-22)
            duration, _h, _t = voice_stage.ingest_byo(
                src, Path(tmp) / "n.wav", tmp)
            self.assertAlmostEqual(1.5, duration, delta=0.3)

    def test_silence_corrupt_and_video_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            silent = Path(tmp) / "silent.wav"
            with wave.open(str(silent), "wb") as wav:
                wav.setnchannels(1); wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(bytes(24000 * 2))
            with self.assertRaises(PackError):
                voice_stage.ingest_byo(silent, Path(tmp) / "n.wav", tmp)
            corrupt = Path(tmp) / "bad.mp3"
            corrupt.write_bytes(b"not audio at all" * 50)
            with self.assertRaises(PackError):
                voice_stage.ingest_byo(corrupt, Path(tmp) / "n.wav", tmp)
            video = Path(tmp) / "clip.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                 "-i", "testsrc=duration=1:size=64x64:rate=5",
                 "-f", "lavfi", "-i", "sine=duration=1",
                 "-c:v", "libx264", "-c:a", "aac", "-shortest", str(video)],
                check=True)
            with self.assertRaises(PackError) as ctx:
                voice_stage.ingest_byo(video, Path(tmp) / "n.wav", tmp)
            self.assertIn("video stream", str(ctx.exception))


class LockTests(unittest.TestCase):
    def test_second_acquire_fails_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / ".make.lock"
            token = acquire_lock(lock)
            with self.assertRaises(PackError):
                acquire_lock(lock)
            release_lock(lock, "wrong-token")
            self.assertTrue(lock.exists())  # mismatched token keeps lock
            release_lock(lock, token)
            self.assertFalse(lock.exists())


class MetadataTests(unittest.TestCase):
    SOURCE = {"id": "nasa", "title": "Venus Facts", "publisher": "NASA",
              "url": "https://science.nasa.gov/venus/facts/",
              "published_at": "2026-12-01", "accessed_at": "2026-12-13",
              "tier": "primary"}

    def test_sources_and_checklist_emitted(self):
        data = episode([framing("One topic went in today.")], [self.SOURCE],
                       tags=["venus"], hashtags=["Space"])
        text = build_metadata(data)
        self.assertIn("Sources:", text)
        self.assertIn("https://science.nasa.gov/venus/facts/", text)
        self.assertIn("#Space", text)
        self.assertIn("UPLOAD CHECKLIST (do not paste)", text)
        self.assertIn("AI-use disclosure", text)

    def test_angle_brackets_rejected(self):
        data = episode([framing("One topic went in today.")],
                       title="Venus <b>facts</b>")
        with self.assertRaises(PackError):
            build_metadata(data)

    def test_limits_error_not_truncate(self):
        long_title = episode([framing("One topic went in today.")],
                             title="x" * 61)
        with self.assertRaises(PackError):
            build_metadata(long_title)
        many_tags = episode([framing("One topic went in today.")],
                            tags=["two words"] * 60)
        with self.assertRaises(PackError):
            build_metadata(many_tags)
        many_hash = episode([framing("One topic went in today.")],
                            hashtags=["a"] * 6)
        with self.assertRaises(PackError):
            build_metadata(many_hash)
        big_source = dict(self.SOURCE, title="y" * 6000)
        with self.assertRaises(PackError):
            build_metadata(episode([framing("One topic went in today.")],
                                   [big_source]))


class CharacterCheckTests(unittest.TestCase):
    def make_png(self, folder, name, size=(900, 900),
                 colour=(255, 0, 0, 255), mode="RGBA"):
        from PIL import Image
        path = Path(folder) / name
        Image.new(mode, size, colour).save(path)
        return path

    def test_opaque_and_edge_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_png(tmp, "main.png", mode="RGB", colour=(255, 0, 0))
            _path, warnings = check_character(tmp, Path(tmp) / "sheet.png")
            self.assertTrue(any("no alpha" in w for w in warnings))
        with tempfile.TemporaryDirectory() as tmp:
            self.make_png(tmp, "main.png")  # fills frame: touches edge
            _path, warnings = check_character(tmp, Path(tmp) / "sheet.png")
            self.assertTrue(any("touches the image edge" in w
                                for w in warnings))

    def test_missing_main_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(PackError):
                check_character(tmp, Path(tmp) / "sheet.png")

    def test_emoji_channel_name_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_png(tmp, "main.png")
            write_text(Path(tmp) / "character.json",
                       json.dumps({"channel_name": "Venus 🔥"}))
            with self.assertRaises(PackError):
                check_character(tmp, Path(tmp) / "sheet.png")


class PoseLoaderSessionBTests(unittest.TestCase):
    def test_apng_warns_first_frame(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "main.png"
            frame1 = Image.new("RGBA", (100, 100), (255, 0, 0, 255))
            frame2 = Image.new("RGBA", (100, 100), (0, 255, 0, 255))
            frame1.save(path, save_all=True, append_images=[frame2],
                        duration=100, loop=0)
            image, _size, warnings = load_pose(path, required=True)
            self.assertIsNotNone(image)
            self.assertTrue(any("animated" in w for w in warnings))

    def test_palette_transparency_survives(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "main.png"
            img = Image.new("P", (100, 100), 0)
            img.putpalette([255, 0, 0] + [0, 0, 0] * 255)
            img.info["transparency"] = 0
            # half the pixels opaque colour index 1
            for x in range(50, 100):
                for y in range(100):
                    img.putpixel((x, y), 1)
            img.save(path)
            image, size, _w = load_pose(path, required=True)
            self.assertEqual((50, 100), size)


class DoctorTests(unittest.TestCase):
    def test_ffmpeg_missing_fail_names_next_command(self):
        ok, message = doctor_stage.check_ffmpeg(which=lambda name: None)
        self.assertFalse(ok)
        self.assertIn("install", message)

    def test_libx264rgb_substring_never_counts(self):
        from _common import ffmpeg_missing_capabilities
        missing = ffmpeg_missing_capabilities(
            {"libx264rgb", "aac", "pcm_s16le"},
            {"loudnorm", "apad", "scale", "aresample"}, {"mp4"})
        self.assertIn("encoder libx264", missing)
        missing = ffmpeg_missing_capabilities(
            {"libx264", "aac", "pcm_s16le"},
            {"apad", "scale", "aresample"}, {"mp4"})
        self.assertIn("filter loudnorm", missing)


class FfmpegRunnerTests(unittest.TestCase):
    def shim(self, folder, body):
        path = Path(folder) / "shim.py"
        write_text(path, body)
        return [sys.executable, str(path)]

    def test_early_exit_shim_named_error_no_hang(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.shim(tmp, "import sys; sys.stderr.write('boom\\n');"
                                  " sys.exit(1)\n")
            def writer(stdin):
                for _ in range(1000):
                    stdin.write(b"x" * 65536)
            with self.assertRaises(PackError):
                run_ffmpeg(args, tmp, stdin_writer=writer, what="render")

    def test_stderr_heavy_shim_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.shim(
                tmp, "import sys; sys.stderr.write('x' * 5000000)\n")
            run_ffmpeg(args, tmp, what="render")  # no deadlock, no raise


def dummy_args(episode_path, **overrides):
    args = argparse.Namespace(
        episode=str(episode_path), character=None, voice=None, speed=1.0,
        wav=None, model=None, pronunciations=None, out=None, stage=None)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class DummyMake(make_stage.MakeRun):
    """MakeRun with mocked stages writing dummy outputs."""
    calls = []

    def run_stage(self, stage):
        DummyMake.calls.append(stage)
        run_dir = self.run_dir
        if stage == "voice":
            with wave.open(str(run_dir / "narration.wav"), "wb") as wav:
                wav.setnchannels(1); wav.setsampwidth(2)
                wav.setframerate(24000)
                wav.writeframes(bytes(24000 * 2))
            if not self.args.wav:
                write_text(run_dir / "chunks.json", '{"chunks": []}')
        elif stage == "captions":
            write_text(run_dir / "timings.json", '{"words": []}')
            write_text(run_dir / "lines.json", '{"lines": []}')
        elif stage == "render":
            (run_dir / "silent.mp4").write_bytes(b"silent")
        elif stage == "assemble":
            if getattr(self, "fail_assemble", False):
                raise PackError("assemble exploded")
            self.final_mp4.write_bytes(b"final-" + os.urandom(4).hex()
                                       .encode())
            self.assemble_fresh = True
        elif stage == "metadata":
            write_text(run_dir / "publish-metadata.txt", "meta\n")


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "ep"
        self.folder.mkdir()
        self.episode_path = self.folder / "episode.json"
        self.data = episode([
            framing("One topic went in today.",
                    pill={"text": "ONE TOPIC", "source_ids": []}),
            framing("A script came out today friend."),
        ])
        self.write_episode()
        DummyMake.calls = []
        patches = [
            mock.patch.object(make_stage, "ffmpeg_preflight",
                              lambda: None),
            mock.patch.object(make_stage.captions_stage,
                              "resolve_model_dir",
                              lambda override=None: Path(".")),
            mock.patch.object(make_stage.captions_stage, "model_identity",
                              lambda override=None: "test:1"),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.out = str(Path(self.tmp.name) / "run")

    def write_episode(self):
        write_text(self.episode_path, json.dumps(self.data))

    def run_make(self, **overrides):
        overrides.setdefault("out", self.out)
        run = DummyMake(dummy_args(self.episode_path, **overrides))
        with redirect_stdout(io.StringIO()):
            run.execute()
        calls, DummyMake.calls = DummyMake.calls, []
        return calls

    def test_pill_only_change_reuses_voice_captions(self):
        self.run_make()
        self.data["lines"][0]["pill"]["text"] = "NEW PILL"
        self.write_episode()
        calls = self.run_make()
        self.assertNotIn("voice", calls)
        self.assertNotIn("captions", calls)
        self.assertIn("render", calls)

    def test_display_only_change_reruns_captions_not_voice(self):
        self.run_make()
        self.data["lines"][0]["text"] = "One story went in today."
        self.data["lines"][0]["spoken"] = "One topic went in today."
        self.write_episode()
        calls = self.run_make()
        self.assertNotIn("voice", calls)
        self.assertIn("captions", calls)

    def test_spoken_change_reruns_voice_onward_despite_stage(self):
        self.run_make()
        self.data["lines"][0]["text"] = "One story went in today."
        self.write_episode()
        calls = self.run_make(stage="render")
        self.assertIn("voice", calls)
        self.assertIn("captions", calls)

    def test_character_png_change_reruns_render_onward(self):
        from PIL import Image
        character = Path(self.tmp.name) / "char"
        shutil.copytree(ROOT / "characters" / "placeholder", character)
        self.run_make(character=str(character))
        img = Image.open(character / "main.png")
        img.putpixel((0, 0), (1, 2, 3, 255))
        img.save(character / "main.png")
        calls = self.run_make(character=str(character))
        self.assertNotIn("voice", calls)
        self.assertNotIn("captions", calls)
        self.assertIn("render", calls)

    def test_failed_stage_leaves_previous_mp4_and_manifest(self):
        self.run_make()
        final = Path(self.out) / "ep.mp4"
        before = final.read_bytes()
        manifest_before = (Path(self.out) / "run-manifest.json").read_bytes()
        self.data["lines"][0]["pill"]["text"] = "OTHER PILL"
        self.write_episode()
        run = DummyMake(dummy_args(self.episode_path, out=self.out))
        run.fail_assemble = True
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            with self.assertRaises(PackError):
                run.execute()
        self.assertEqual(before, final.read_bytes())
        self.assertIn("NOT updated", err.getvalue())
        manifest = json.loads(
            (Path(self.out) / "run-manifest.json").read_text(
                encoding="utf-8"))
        old = json.loads(manifest_before.decode("utf-8"))
        self.assertEqual(old["stages"]["assemble"],
                         manifest["stages"]["assemble"])


class OwnershipSlugTests(unittest.TestCase):
    def test_slug_rules(self):
        self.assertEqual("con-episode", episode_slug("con/episode.json"))
        self.assertEqual("episode", episode_slug("বাংলা/episode.json"))
        self.assertEqual("ai-news", episode_slug("!! AI News !!/episode.json"))
        self.assertLessEqual(
            len(episode_slug("a" * 200 + "/episode.json")), 60)

    def test_same_slug_second_episode_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "run")
            paths = []
            for name in ("AI News!", "ai news"):
                folder = Path(tmp) / name
                folder.mkdir()
                path = folder / "episode.json"
                write_text(path, json.dumps(episode(
                    [framing("One topic went in today.")])))
                paths.append(path)
            with mock.patch.object(make_stage, "ffmpeg_preflight",
                                   lambda: None), \
                 mock.patch.object(make_stage.captions_stage,
                                   "resolve_model_dir",
                                   lambda override=None: Path(".")), \
                 mock.patch.object(make_stage.captions_stage,
                                   "model_identity",
                                   lambda override=None: "test:1"):
                run = DummyMake(dummy_args(paths[0], out=out))
                with redirect_stdout(io.StringIO()):
                    run.execute()
                final = Path(out) / "ai-news.mp4"
                before = final.read_bytes()
                run2 = DummyMake(dummy_args(paths[1], out=out))
                with self.assertRaises(PackError) as ctx:
                    run2.execute()
                self.assertIn("different", str(ctx.exception))
                self.assertEqual(before, final.read_bytes())

    def test_nonempty_out_without_manifest_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ep"
            folder.mkdir()
            path = folder / "episode.json"
            write_text(path, json.dumps(episode(
                [framing("One topic went in today.")])))
            out = Path(tmp) / "occupied"
            out.mkdir()
            (out / "keep.txt").write_text("keep", encoding="utf-8")
            with mock.patch.object(make_stage, "ffmpeg_preflight",
                                   lambda: None), \
                 mock.patch.object(make_stage.captions_stage,
                                   "resolve_model_dir",
                                   lambda override=None: Path(".")):
                run = DummyMake(dummy_args(path, out=str(out)))
                with self.assertRaises(PackError):
                    run.execute()
            self.assertEqual("keep", (out / "keep.txt").read_text(
                encoding="utf-8"))

    def test_stale_lock_and_tmp_dir_adoptable(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "ep"
            folder.mkdir()
            path = folder / "episode.json"
            write_text(path, json.dumps(episode(
                [framing("One topic went in today.")])))
            out = Path(tmp) / "run"
            out.mkdir()
            (out / ".tmp-leftover").write_bytes(b"x")
            with mock.patch.object(make_stage, "ffmpeg_preflight",
                                   lambda: None), \
                 mock.patch.object(make_stage.captions_stage,
                                   "resolve_model_dir",
                                   lambda override=None: Path(".")), \
                 mock.patch.object(make_stage.captions_stage,
                                   "model_identity",
                                   lambda override=None: "test:1"):
                run = DummyMake(dummy_args(path, out=str(out)))
                with redirect_stdout(io.StringIO()):
                    run.execute()  # adoptable, no refusal
            self.assertTrue((out / "ep.mp4").exists())


if __name__ == "__main__":
    unittest.main()
