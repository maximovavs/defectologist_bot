"""Offline regression tests for weekly fallback backgrounds (no network)."""
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageChops
from src.services import image_builder as builder

DAYS = dict(zip("MO TU WE TH FR SA SU".split(),
                "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()))
RUBRICS = dict(zip("MO TU WE TH FR SA SU".split(),
                   "tip_of_day play_and_speak myth_fact bilingual_corner question_week method_piggybank age_norms".split()))
UTC = timezone.utc


def same_pixels(first, second):
    return first.size == second.size and ImageChops.difference(first, second).getbbox() is None


class RotationCalendarTest(unittest.TestCase):
    def test_continuous_three_week_sequence_and_repeat(self):
        start = datetime(2026, 12, 7, 0, tzinfo=UTC)
        for week in range(60):
            with self.subTest(week=week):
                point = start + timedelta(weeks=week)
                expected = ("pack_a", "pack_b", "legacy")[week % 3]
                self.assertEqual(builder._fallback_pack_for_week(point), expected)
                self.assertEqual(builder._fallback_pack_for_week(point), expected)
                self.assertEqual(builder._fallback_pack_for_week(point + timedelta(days=6, hours=12)), expected)

    def test_year_boundary_and_week_53(self):
        for day, expected in (("2026-12-28", "pack_a"), ("2027-01-01", "pack_a"),
                              ("2027-01-03", "pack_a"), ("2027-01-04", "pack_b"),
                              ("2027-01-11", "legacy"), ("2027-01-18", "pack_a")):
            with self.subTest(day=day):
                self.assertEqual(builder._fallback_pack_for_week(datetime.fromisoformat(day + "T12:00:00+02:00")), expected)

    def test_local_week_boundary_winter_and_summer(self):
        self.assertEqual(builder._fallback_pack_for_week(datetime(2026, 12, 13, 21, 59, tzinfo=UTC)), "pack_a")
        self.assertEqual(builder._fallback_pack_for_week(datetime(2026, 12, 13, 22, 0, tzinfo=UTC)), "pack_b")
        sunday = datetime(2027, 6, 20, 20, 59, tzinfo=UTC)
        monday = sunday + timedelta(minutes=1)
        self.assertEqual(builder._fallback_pack_for_week(sunday), builder._fallback_pack_for_week(sunday - timedelta(hours=5)))
        self.assertNotEqual(builder._fallback_pack_for_week(sunday), builder._fallback_pack_for_week(monday))

    def test_pre_anchor_legacy_and_naive_time_rejected(self):
        self.assertEqual(builder._fallback_pack_for_week(datetime(2026, 12, 6, 21, 59, tzinfo=UTC)), "legacy")
        self.assertEqual(builder._fallback_pack_for_week(datetime(2026, 12, 6, 22, 0, tzinfo=UTC)), "pack_a")
        with self.assertRaises(ValueError):
            builder._fallback_pack_for_week(datetime(2026, 12, 7))


class RotationAssetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for pack in ("pack_a", "pack_b"):
            shutil.copytree(builder.BACKGROUNDS_DIR / pack, self.root / pack)
        self.legacy = {}
        for index, (day, name) in enumerate(DAYS.items()):
            path = self.root / (name + ".png")
            Image.new("RGB", builder.TARGET_SIZE, (index + 10, 30, 60)).save(path)
            self.legacy[day] = [path]
        for attr, value in (("BACKGROUNDS_DIR", self.root), ("DAY_BACKGROUND_CANDIDATES", self.legacy)):
            p = patch.object(builder, attr, value)
            p.start()
            self.addCleanup(p.stop)

    def assert_legacy(self, day, rubric=""):
        result = builder._open_background(day, rubric_id=rubric)
        with Image.open(self.legacy[builder.RUBRIC_DAY_KEYS.get(rubric, day)][0]) as expected:
            self.assertTrue(same_pixels(result, expected))

    def test_all_seven_days_and_rubrics_in_each_pack(self):
        for pack in ("pack_a", "pack_b"):
            with patch.object(builder, "_fallback_pack_for_week", return_value=pack):
                for day, name in DAYS.items():
                    with self.subTest(pack=pack, day=day), Image.open(self.root / pack / (name + ".jpg")) as expected:
                        self.assertTrue(same_pixels(builder._open_background(day.lower()), expected))
                        self.assertTrue(same_pixels(builder._open_background("MO", rubric_id=RUBRICS[day]), expected))
        with patch.object(builder, "_fallback_pack_for_week", return_value="legacy"):
            for day in DAYS:
                self.assert_legacy(day)
                self.assert_legacy("MO", RUBRICS[day])

    def test_absent_asset_falls_back_to_corresponding_rubric(self):
        (self.root / "pack_a" / "Friday.jpg").unlink()
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_a"):
            self.assert_legacy("MO", "question_week")

    def test_corrupt_and_wrong_but_decodable_asset_fall_back(self):
        path = self.root / "pack_b" / "Tuesday.jpg"
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_b"):
            path.write_bytes(b"not a jpeg")
            self.assert_legacy("TU")
            path.write_bytes((self.root / "pack_b" / "Friday.jpg").read_bytes())
            self.assert_legacy("TU")

    def test_corrupt_manifest_and_missing_manifest_fall_back(self):
        manifest = self.root / "pack_a" / "manifest.json"
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_a"):
            manifest.write_text("{")
            self.assert_legacy("WE")
            manifest.unlink()
            self.assert_legacy("WE")

    def test_valid_hash_but_wrong_format_or_size_falls_back(self):
        path = self.root / "pack_a" / "Monday.jpg"
        manifest = self.root / "pack_a" / "manifest.json"
        data = json.loads(manifest.read_text())
        entry = next(item for item in data["assets"] if item["day_key"] == "MO")
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_a"):
            for fmt, size in (("PNG", builder.TARGET_SIZE), ("JPEG", (640, 360))):
                with self.subTest(fmt=fmt, size=size):
                    Image.new("RGB", size).save(path, format=fmt)
                    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                    manifest.write_text(json.dumps(data))
                    self.assert_legacy("MO")

    def test_calendar_failure_and_unrecognized_legacy_keys(self):
        with patch.object(builder, "_fallback_pack_for_week", side_effect=RuntimeError("clock unavailable")):
            self.assert_legacy("SA")
        with patch.object(builder, "_fallback_pack_for_week", return_value="legacy"):
            for day in ("", "2026-11-26", "not-a-day"):
                with Image.open(self.legacy["MO"][0]) as expected:
                    self.assertTrue(same_pixels(builder._open_background(day, rubric_id="unknown"), expected))

    def test_pack_a_saturday_uses_clear_title_box_only_on_selected_asset(self):
        from PIL import ImageDraw
        title = "Звуковой диалог: повторяем за малышом"
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_a"):
            background = builder._open_background("SA")
            width, height = builder._fallback_title_box(background)
            self.assertEqual((width, height), (int(1280 * 0.64), int(720 * 0.28)))
            draw = ImageDraw.Draw(background)
            font, text, spacing = builder._fit_title_lines(draw, title, width, height)
            bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=spacing)
            self.assertEqual(" ".join(text.split()), title)
            self.assertLessEqual(bbox[3] - bbox[1], height)
            self.assertLessEqual(bbox[2] - bbox[0], width)
            self.assertEqual(builder._fallback_title_box(builder._open_background("MO")), (int(1280 * 0.72), int(720 * 0.42)))
            (self.root / "pack_a" / "Saturday.jpg").unlink()
            self.assertEqual(builder._fallback_title_box(builder._open_background("SA")), (int(1280 * 0.72), int(720 * 0.42)))
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_b"):
            self.assertEqual(builder._fallback_title_box(builder._open_background("SA")), (int(1280 * 0.72), int(720 * 0.42)))

    def test_legacy_monday_title_clears_owl_on_legacy_week_and_pack_failures(self):
        title = "Попросите ребёнка найти все синие предметы на картинке"
        self.legacy["MO"] = [builder.ROOT / "assets/backgrounds/Monday.jpg"]
        with patch.object(builder, "_fallback_pack_for_week", return_value="legacy"):
            background = builder._open_background("MO")
            expected = builder.build_fallback_cover_buffer(title, "MO").getvalue()
        with Image.open(BytesIO(expected)) as rendered:
            # Cover the owl's ears and head, then its lower body and pencil.
            for region in ((1018, 420, 1280, 480), (940, 480, 1280, 720)):
                self.assertTrue(same_pixels(rendered.crop(region), background.crop(region)))
        self.assertEqual(builder._fallback_title_box(background), (819, 201))

        for pack in ("pack_a", "pack_b"):
            path = self.root / pack / "Monday.jpg"
            with patch.object(builder, "_fallback_pack_for_week", return_value=pack):
                self.assertEqual(builder._fallback_title_box(builder._open_background("MO")), (921, 302))
                path.unlink()
                for failure in ("missing", "corrupt"):
                    with self.subTest(pack=pack, failure=failure):
                        if failure == "corrupt":
                            path.write_bytes(b"not a jpeg")
                        rendered = builder.build_fallback_cover_buffer(title, "FR", rubric_id="tip_of_day")
                        self.assertEqual(rendered.getvalue(), expected)

    def test_positional_api_and_buffer_metadata(self):
        with patch.object(builder, "_fallback_pack_for_week", return_value="pack_a"):
            original = builder.build_fallback_cover_buffer("Книги и новые слова", "MO", 3, builder.TITLE_COLOR, "Речь")
            repeated = builder.build_fallback_cover_buffer("Книги и новые слова", "MO")
            self.assertEqual(original.getvalue(), repeated.getvalue())
            self.assertEqual(original.name, "cover_fallback.png")
            self.assertEqual(original.mime_type, "image/png")
            self.assertEqual(original.tell(), 0)
            with Image.open(original) as image:
                self.assertEqual(image.size, builder.TARGET_SIZE)
                self.assertEqual(image.format, "PNG")


class RotationRepositoryAssetTest(unittest.TestCase):
    def test_all_21_repository_assets_present_and_unique(self):
        hashes, pixels = set(), set()
        for pack in ("pack_a", "pack_b", "legacy"):
            for day, name in DAYS.items():
                with self.subTest(pack=pack, day=day):
                    path = (builder._resolve_background_path(day) if pack == "legacy"
                            else builder.BACKGROUNDS_DIR / pack / (name + ".jpg"))
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    self.assertNotIn(digest, hashes)
                    hashes.add(digest)
                    with patch.object(builder, "_fallback_pack_for_week", return_value=pack):
                        image = builder._open_background(day)
                    self.assertEqual(image.size, builder.TARGET_SIZE)
                    pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
                    self.assertNotIn(pixel_hash, pixels)
                    pixels.add(pixel_hash)
        self.assertEqual(len(hashes), 21)
        self.assertEqual(len(pixels), 21)


class RotationVisualPipelineIntegrationTest(unittest.TestCase):
    def test_terminal_provider_balance_passes_actual_rubric(self):
        from src.services import visual_pipeline as visual
        balance = Mock(status_code=402, headers={"Content-Type": "application/json"},
                       content=b'{"success":false,"error":{"message":"Insufficient balance"}}')
        qa = Mock()
        with patch.object(visual.requests, "get", return_value=balance) as get, \
             patch.object(visual, "build_fallback_cover_buffer", return_value=BytesIO(b"card")) as fallback:
            result, meta = visual.build_post_visual(title="Книги и новые слова", day_key="MO",
                image_prompt="an adult and child looking at a picture book together", rubric_id="question_week", visual_qa_fn=qa)
        self.assertEqual(result.getvalue(), b"card")
        self.assertEqual(meta["mode"], "text_fallback")
        self.assertEqual(get.call_count, 1)
        qa.assert_not_called()
        self.assertEqual(fallback.call_args.kwargs["rubric_id"], "question_week")

    def test_successful_ai_human_does_not_render_fallback(self):
        from src.services import visual_pipeline as visual
        buf = BytesIO()
        Image.new("RGB", (1280, 720), "steelblue").save(buf, format="PNG")
        image = Mock(status_code=200, headers={"Content-Type": "image/png"}, content=buf.getvalue())
        qa = Mock(return_value={"status": "pass", "pass": True, "reason": "ok",
            "people_count": 2, "adult_count": 1, "child_count": 1, "ppe_detected": False,
            "text_detected": False, "illustration_style_match": True, "character_roles_match": True,
            "action_match": True})
        with patch.object(visual.requests, "get", return_value=image) as get, \
             patch.object(visual, "build_fallback_cover_buffer") as fallback:
            _, meta = visual.build_post_visual(title="Книги и новые слова", day_key="MO",
                image_prompt="an adult and child looking at a picture book together", rubric_id="tip_of_day", visual_qa_fn=qa)
        self.assertEqual(meta["mode"], "ai_human")
        self.assertEqual(get.call_count, 1)
        qa.assert_called_once()
        fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
