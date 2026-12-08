from __future__ import annotations

import inspect
import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import yaml

from src.publisher import dedup_policy
from src.publisher import run_publisher as publisher
from src.services import llm_generator


OWNERSHIP_REASONS = (
    "myth_claim_not_grounded",
    "parent_age_not_grounded",
    "parent_modality_not_grounded",
    "parent_diagnostic_role_violation",
    "parent_false_hearing_inference",
    "parent_risky_oral_manipulation",
    "exercise_coherence_violation",
    "parent_professional_role_violation",
)


class PublisherReasonOwnershipTest(unittest.TestCase):
    def test_all_policy_ownership_reasons_are_explicit_soft_validation_reasons(self) -> None:
        self.assertEqual(set(publisher.POLICY_OWNERSHIP_REASONS), set(OWNERSHIP_REASONS))
        for reason in OWNERSHIP_REASONS:
            with self.subTest(reason=reason):
                self.assertIn(reason, publisher.SOFT_SKIP_REASONS)
                self.assertIn(reason, publisher.VALIDATION_SKIP_REASONS)
                self.assertEqual(publisher._skip_kind(reason), "soft")

    def test_existing_hard_transport_reasons_remain_hard(self) -> None:
        for reason in (
            "source_fetch_failed",
            "evidence_fetch_failed",
            "llm_timeout",
            "llm_failed",
            "visual_build_failed",
            "telegram_send_failed",
            "max_run_seconds",
        ):
            with self.subTest(reason=reason):
                self.assertIn(reason, publisher.HARD_SKIP_REASONS)
                self.assertEqual(publisher._skip_kind(reason), "hard")


class PublisherValidationEnvelopeTest(unittest.TestCase):
    def test_all_four_invalid_provider_envelopes_preserve_every_ownership_reason(self) -> None:
        envelopes = (
            "invalid_groq:{reason}",
            "invalid_groq_retry:{reason}",
            "invalid_gemini:{reason}",
            "invalid_gemini_retry:{reason}",
        )
        for reason in OWNERSHIP_REASONS:
            for envelope in envelopes:
                with self.subTest(reason=reason, envelope=envelope):
                    note = envelope.format(reason=reason)
                    self.assertEqual(publisher._extract_validation_skip_reason(note), reason)
                    self.assertEqual(publisher._resolve_llm_skip(note), (reason, "llm_validation"))

    def test_nested_provider_note_preserves_inner_policy_reason(self) -> None:
        note = (
            "gemini_failed:temporary provider error | "
            "groq=invalid_groq_retry:parent_age_not_grounded"
        )
        self.assertEqual(
            publisher._extract_validation_skip_reason(note),
            "parent_age_not_grounded",
        )
        self.assertEqual(
            publisher._resolve_llm_skip(note),
            ("parent_age_not_grounded", "llm_validation"),
        )

    def test_p2d_fail_closed_wrapper_with_nested_invalid_reason_preserves_owner(self) -> None:
        note = (
            "p2d_fail_closed:exercise_coherence_violation:"
            "invalid_groq_retry:exercise_coherence_violation"
        )
        self.assertEqual(
            publisher._extract_validation_skip_reason(note),
            "exercise_coherence_violation",
        )
        self.assertEqual(
            publisher._resolve_llm_skip(note),
            ("exercise_coherence_violation", "llm_validation"),
        )

    def test_p2d_fail_closed_wrapper_without_nested_invalid_reason_preserves_owner(self) -> None:
        note = "p2d_fail_closed:parent_professional_role_violation:provider fallback blocked"
        self.assertEqual(
            publisher._extract_validation_skip_reason(note),
            "parent_professional_role_violation",
        )
        self.assertEqual(
            publisher._resolve_llm_skip(note),
            ("parent_professional_role_violation", "llm_validation"),
        )

    def test_legacy_modality_repair_exception_maps_in_one_canonical_place(self) -> None:
        note = "groq_failed_after_modality_repair:repair failed"
        self.assertEqual(
            publisher._extract_validation_skip_reason(note),
            "parent_modality_not_grounded",
        )
        self.assertEqual(
            publisher._resolve_llm_skip(note),
            ("parent_modality_not_grounded", "llm_validation"),
        )

    def test_legacy_diagnostic_repair_exception_maps_in_one_canonical_place(self) -> None:
        note = "groq_failed_after_diagnostic_repair:repair failed"
        self.assertEqual(
            publisher._extract_validation_skip_reason(note),
            "parent_diagnostic_role_violation",
        )
        self.assertEqual(
            publisher._resolve_llm_skip(note),
            ("parent_diagnostic_role_violation", "llm_validation"),
        )

    def test_parent_title_status_label_reason_is_recovered_exactly(self) -> None:
        """Registered in VALIDATION_SKIP_REASONS, so the exact reason survives.

        Without the registration both notes degraded to `llm_invalid_output`.
        """
        reason = "parent_title_untranslated_status_label"
        self.assertIn(reason, publisher.VALIDATION_SKIP_REASONS)
        for note in (
            f"invalid_groq_retry:{reason}",
            f"invalid_gemini_retry:{reason}",
        ):
            with self.subTest(note=note):
                self.assertEqual(publisher._extract_validation_skip_reason(note), reason)
                self.assertEqual(
                    publisher._resolve_llm_skip(note), (reason, "llm_validation")
                )

    def test_parent_title_status_label_keeps_soft_classification(self) -> None:
        """Hard/soft architecture is untouched: it stays a soft skip."""
        reason = "parent_title_untranslated_status_label"
        self.assertNotIn(reason, publisher.HARD_SKIP_REASONS)
        self.assertEqual(publisher._skip_kind(reason), "soft")

    def test_unknown_unregistered_validation_text_stays_generic(self) -> None:
        note = "invalid_groq_retry:invented_policy_reason"
        self.assertEqual(publisher._extract_validation_skip_reason(note), "")
        self.assertEqual(publisher._resolve_llm_skip(note), ("llm_invalid_output", ""))

    def test_quota_resolution_is_unchanged(self) -> None:
        self.assertEqual(
            publisher._resolve_llm_skip("gemini_quota_exhausted_cached"),
            ("gemini_quota_exhausted_cached", ""),
        )
        self.assertEqual(
            publisher._resolve_llm_skip("gemini_quota_exhausted"),
            ("gemini_quota_exhausted", ""),
        )

    def test_exact_policy_reason_beats_quota_fallback(self) -> None:
        note = (
            "invalid_groq_retry:parent_modality_not_grounded | "
            "gemini_quota_exhausted"
        )
        self.assertEqual(
            publisher._resolve_llm_skip(note),
            ("parent_modality_not_grounded", "llm_validation"),
        )

    def test_existing_prefixed_validation_reason_is_preserved(self) -> None:
        note = "invalid_gemini_retry:unsupported_mechanism_claim:brain activation"
        self.assertEqual(
            publisher._extract_validation_skip_reason(note),
            "unsupported_mechanism_claim:brain activation",
        )


class PublisherStageTelemetryTest(unittest.TestCase):
    def _containers(self):
        return {}, {}, [], {}

    def test_same_canonical_reason_can_have_distinct_stage_provenance(self) -> None:
        soft, hard, samples, stages = self._containers()
        publisher._record_skip(
            "myth_topic_mismatch",
            "https://example.org/pre",
            soft,
            hard,
            samples,
            stage_skip_reasons=stages,
            stage="pre_llm",
        )
        publisher._record_skip(
            "myth_topic_mismatch",
            "https://example.org/post",
            soft,
            hard,
            samples,
            stage_skip_reasons=stages,
            stage="llm_validation",
        )

        self.assertEqual(soft, {"myth_topic_mismatch": 2})
        self.assertEqual(hard, {})
        self.assertEqual(stages["pre_llm"], {"myth_topic_mismatch": 1})
        self.assertEqual(stages["llm_validation"], {"myth_topic_mismatch": 1})

    def test_required_stage_mappings_are_recorded_without_changing_reason(self) -> None:
        soft, hard, samples, stages = self._containers()
        cases = (
            ("dup_url_recent", "url_cooldown"),
            ("no_evidence_short", "evidence"),
            ("source_authority_required", "source_authority"),
            ("myth_evidence_missing_refutation_anchor", "pre_llm"),
            ("parent_professional_role_violation", "llm_validation"),
        )
        for index, (reason, stage) in enumerate(cases):
            publisher._record_skip(
                reason,
                f"https://example.org/{index}",
                soft,
                hard,
                samples,
                stage_skip_reasons=stages,
                stage=stage,
            )

        self.assertEqual(sum(soft.values()), len(cases))
        self.assertEqual(hard, {})
        for reason, stage in cases:
            self.assertEqual(stages[stage][reason], 1)

    def test_stage_tracking_does_not_change_soft_or_hard_totals(self) -> None:
        soft, hard, samples, stages = self._containers()
        publisher._record_skip(
            "dup_url_recent",
            "https://example.org/soft",
            soft,
            hard,
            samples,
            stage_skip_reasons=stages,
            stage="url_cooldown",
        )
        publisher._record_skip(
            "llm_timeout",
            "https://example.org/hard",
            soft,
            hard,
            samples,
            stage_skip_reasons=stages,
        )
        self.assertEqual(sum(soft.values()), 1)
        self.assertEqual(sum(hard.values()), 1)

    def test_unknown_stage_is_not_fabricated(self) -> None:
        soft, hard, samples, stages = self._containers()
        publisher._record_skip(
            "dup_url_recent",
            "https://example.org/soft",
            soft,
            hard,
            samples,
            stage_skip_reasons=stages,
            stage="invented_stage",
        )
        self.assertEqual(soft, {"dup_url_recent": 1})
        self.assertEqual(stages, {})


class PublisherDiagnosticRenderingTest(unittest.TestCase):
    def _render(self, *, stages=None):
        with patch.object(publisher, "gemini_text_provider_status", return_value="unavailable"):
            return publisher._build_posted_zero_alert_plain(
                now=datetime(2026, 8, 19, 12, 0, 0),
                day="WE",
                week_key="2026-W34",
                audience="both",
                provider="auto",
                soft_skip_reasons={"myth_topic_mismatch": 2, "dup_url_recent": 1},
                hard_skip_reasons={"llm_timeout": 1},
                samples=[],
                state_scope="prod",
                db_name="publication_history.sqlite3",
                attempted_rubrics=["myth_fact"],
                topic_preference="auto",
                stage_skip_reasons=stages,
            )

    def test_diagnostic_preserves_existing_reason_counts_and_adds_stage_breakdown(self) -> None:
        text = self._render(
            stages={
                "url_cooldown": {"dup_url_recent": 1},
                "pre_llm": {"myth_topic_mismatch": 1},
                "llm_validation": {"myth_topic_mismatch": 1},
            }
        )
        self.assertIn("Soft skips: 3 | Hard skips: 1", text)
        self.assertIn("• myth_topic_mismatch: 2", text)
        self.assertIn("• dup_url_recent: 1", text)
        self.assertIn("• llm_timeout: 1", text)
        self.assertIn("Skip stage attribution:", text)
        self.assertIn("• url_cooldown | dup_url_recent: 1", text)
        self.assertIn("• pre_llm | myth_topic_mismatch: 1", text)
        self.assertIn("• llm_validation | myth_topic_mismatch: 1", text)

    def test_diagnostic_omits_stage_section_when_no_stage_data_exists(self) -> None:
        text = self._render(stages={})
        self.assertNotIn("Skip stage attribution:", text)

    def test_stage_diagnostic_does_not_render_provider_exception_payloads(self) -> None:
        text = self._render(stages={"llm_validation": {"parent_modality_not_grounded": 1}})
        self.assertNotIn("repair failed", text)
        self.assertNotIn("API_KEY", text)


class PublisherPostedZeroFulfilledSlotTest(unittest.TestCase):
    NOW = datetime(2026, 8, 27, 22, 11, tzinfo=timezone(timedelta(hours=3)))

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.state_dir = Path(self.tempdir.name) / ".state"
        self.state_dir.mkdir()
        self.db_path = self.state_dir / "publication_history.sqlite3"

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _create_history(self, rows=()) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE publications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_url TEXT NOT NULL UNIQUE,
                    posted_at TEXT NOT NULL,
                    audience TEXT NOT NULL,
                    rubric_id TEXT NOT NULL
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO publications (canonical_url, posted_at, audience, rubric_id)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

    def _row(
        self,
        rubric_id: str,
        *,
        posted_at: str | None = None,
        audience: str = "parents",
        suffix: str = "1",
    ):
        return (
            f"https://example.org/{suffix}",
            posted_at or datetime(2026, 8, 27, 17, 55, tzinfo=self.NOW.tzinfo).isoformat(),
            audience,
            rubric_id,
        )

    def _fulfilled(
        self,
        attempted_rubrics=("bilingual_corner",),
        *,
        state_scope="prod",
        target_channel="prod",
        dry_run=False,
    ) -> bool:
        return publisher._production_slots_already_fulfilled(
            db_path=self.db_path,
            attempted_rubrics=attempted_rubrics,
            now=self.NOW,
            state_scope=state_scope,
            target_channel=target_channel,
            dry_run=dry_run,
        )

    def _alert_kwargs(self):
        return {
            "db_path": self.db_path,
            "now": self.NOW,
            "day": "TH",
            "week_key": "2026-W35",
            "audience": "both",
            "provider": "auto",
            "soft_skip_reasons": {"dup_url_recent": 1},
            "hard_skip_reasons": {},
            "samples": [],
            "state_scope": "prod",
            "attempted_rubrics": ["bilingual_corner"],
            "topic_preference": "auto",
            "stage_skip_reasons": {"url_cooldown": {"dup_url_recent": 1}},
        }

    def test_same_local_date_and_same_rubric_suppresses_alert(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        self.assertTrue(self._fulfilled())

    def test_timestamp_is_compared_in_project_local_timezone(self) -> None:
        self._create_history(
            [
                self._row(
                    "bilingual_corner",
                    posted_at="2026-08-26T22:30:00+00:00",
                )
            ]
        )
        self.assertTrue(self._fulfilled())

    def test_different_local_date_preserves_alert(self) -> None:
        self._create_history(
            [
                self._row(
                    "bilingual_corner",
                    posted_at="2026-08-26T17:55:00+03:00",
                )
            ]
        )
        self.assertFalse(self._fulfilled())

    def test_different_rubric_preserves_alert(self) -> None:
        self._create_history([self._row("myth_fact")])
        self.assertFalse(self._fulfilled())

    def test_empty_history_preserves_alert(self) -> None:
        self._create_history()
        self.assertFalse(self._fulfilled())

    def test_missing_history_preserves_alert_without_creating_db(self) -> None:
        self.assertFalse(self._fulfilled())
        self.assertFalse(self.db_path.exists())

    def test_malformed_history_preserves_alert(self) -> None:
        self.db_path.write_bytes(b"not a sqlite database")
        before = self.db_path.read_bytes()
        self.assertFalse(self._fulfilled())
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_read_failure_preserves_alert(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        with patch.object(publisher.sqlite3, "connect", side_effect=sqlite3.OperationalError("denied")):
            self.assertFalse(self._fulfilled())

    def test_naive_or_malformed_posted_at_preserves_alert(self) -> None:
        for posted_at in ("2026-08-27T17:55:00", "not-a-timestamp"):
            with self.subTest(posted_at=posted_at):
                if self.db_path.exists():
                    self.db_path.unlink()
                self._create_history([self._row("bilingual_corner", posted_at=posted_at)])
                self.assertFalse(self._fulfilled())

    def test_dry_run_and_non_production_scopes_do_not_suppress(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        cases = (
            {"dry_run": True},
            {"state_scope": "test"},
            {"target_channel": "test"},
            {"target_channel": ""},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                self.assertFalse(self._fulfilled(**overrides))

    def test_audience_both_accepts_prior_parents_record_for_same_rubric(self) -> None:
        self._create_history([self._row("bilingual_corner", audience="parents")])
        self.assertTrue(self._fulfilled())

    def test_all_attempted_rubrics_must_be_fulfilled(self) -> None:
        rows = [
            self._row("bilingual_corner", suffix="bilingual"),
            self._row("myth_fact", suffix="myth"),
        ]
        self._create_history(rows)
        self.assertTrue(self._fulfilled(("bilingual_corner", "myth_fact")))

    def test_partially_fulfilled_attempted_rubrics_preserve_alert(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        self.assertFalse(self._fulfilled(("bilingual_corner", "myth_fact")))

    def test_empty_attempted_rubrics_preserve_alert(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        self.assertFalse(self._fulfilled(()))

    def test_history_check_is_byte_for_byte_read_only(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        before = self.db_path.read_bytes()
        self.assertTrue(self._fulfilled())
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_handler_suppresses_telegram_and_logs_precise_reason(self) -> None:
        self._create_history([self._row("bilingual_corner")])
        output = io.StringIO()
        with patch.multiple(
            publisher,
            TARGET_CHANNEL="prod",
            DRY_RUN=False,
            TELEGRAM_DRAFTS_CHAT_ID="diagnostic-chat",
        ), patch.object(publisher, "send_plain_message") as send_mock, redirect_stdout(output):
            sent = publisher._send_posted_zero_alert_if_needed(**self._alert_kwargs())

        self.assertFalse(sent)
        send_mock.assert_not_called()
        log = output.getvalue()
        self.assertIn("posted_zero_alert_suppressed", log)
        self.assertIn("reason=production_slot_already_fulfilled", log)
        self.assertIn("date=2026-08-27", log)
        self.assertIn("rubrics=bilingual_corner", log)

    def test_handler_preserves_existing_alert_body_without_matching_record(self) -> None:
        self._create_history([self._row("myth_fact")])
        with patch.multiple(
            publisher,
            TARGET_CHANNEL="prod",
            DRY_RUN=False,
            TELEGRAM_DRAFTS_CHAT_ID="diagnostic-chat",
        ), patch.object(publisher, "gemini_text_provider_status", return_value="unavailable"), patch.object(
            publisher,
            "send_plain_message",
        ) as send_mock:
            sent = publisher._send_posted_zero_alert_if_needed(**self._alert_kwargs())

        self.assertTrue(sent)
        send_mock.assert_called_once()
        chat_id, alert = send_mock.call_args.args
        self.assertEqual(chat_id, "diagnostic-chat")
        self.assertIn("⚠️ Publisher diagnostic: пост не опубликован (Posted: 0)", alert)
        self.assertIn("Rubrics attempted: bilingual_corner", alert)
        self.assertIn("• url_cooldown | dup_url_recent: 1", alert)

    def test_amain_keeps_truthful_posted_zero_summary_wiring(self) -> None:
        source = inspect.getsource(publisher.amain)
        self.assertIn("if posted == 0 and not DRY_RUN:", source)
        self.assertIn("_send_posted_zero_alert_if_needed(", source)
        self.assertIn('f"Publisher done. Posted: {posted}. Week: {week_key}.', source)


class PublisherDuplicateDaySlotGuardTest(unittest.TestCase):
    """The same production rubric may not be published twice in one local day."""

    NOW = datetime(2026, 9, 3, 0, 40, tzinfo=timezone(timedelta(hours=3)))

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.state_dir = Path(self.tempdir.name) / ".state"
        self.state_dir.mkdir()
        self.db_path = self.state_dir / "publication_history.sqlite3"

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _create_history(self, rows=(), db_path: Path | None = None) -> None:
        with sqlite3.connect(db_path or self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE publications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_url TEXT NOT NULL UNIQUE,
                    posted_at TEXT NOT NULL,
                    audience TEXT NOT NULL,
                    rubric_id TEXT NOT NULL
                )
                """
            )
            conn.executemany(
                """
                INSERT INTO publications (canonical_url, posted_at, audience, rubric_id)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )

    def _row(self, rubric_id: str, *, posted_at: str, suffix: str = "1"):
        return (f"https://example.org/{suffix}", posted_at, "parents", rubric_id)

    def _blocked(
        self,
        rubric_id: str,
        *,
        db_path: Path | None = None,
        state_scope: str = "prod",
        target_channel: str = "prod",
        dry_run: bool = False,
    ) -> bool:
        # Exactly the rubric-scoped call the pre-publication guard performs.
        return publisher._production_slots_already_fulfilled(
            db_path=db_path or self.db_path,
            attempted_rubrics=[rubric_id],
            now=self.NOW,
            state_scope=state_scope,
            target_channel=target_channel,
            dry_run=dry_run,
        )

    def _incident_day_history(self) -> None:
        # The real 2026-09-03 Asia/Nicosia sequence: bilingual_corner published,
        # myth_fact recovered a day earlier in local terms.
        self._create_history(
            [
                self._row(
                    "bilingual_corner",
                    posted_at="2026-09-03T00:11:00+03:00",
                    suffix="bilingual",
                ),
                self._row(
                    "myth_fact",
                    posted_at="2026-09-02T18:29:00+03:00",
                    suffix="myth",
                ),
            ]
        )

    def test_real_prod_same_local_date_and_same_rubric_is_blocked(self) -> None:
        self._incident_day_history()
        self.assertTrue(self._blocked("bilingual_corner"))

    def test_unfulfilled_rubric_on_the_same_local_date_stays_allowed(self) -> None:
        self._incident_day_history()
        self.assertFalse(self._blocked("myth_fact"))

    def test_guard_is_rubric_scoped_and_runs_before_the_candidate_path(self) -> None:
        source = inspect.getsource(publisher.amain)
        guard = source.index("if _production_slots_already_fulfilled(")
        self.assertIn("attempted_rubrics=[rubric_id],", source[guard:])
        self.assertIn("[SKIP][slot] production_slot_already_fulfilled", source)

        # A blocked slot never reaches topic routing, source fetch, Telegram
        # delivery or the publication write.
        for downstream in (
            "select_topic_plan(rubric_id, week_key, POST_TOPIC_ID)",
            "for item in fetch_source(src)",
            "post_message_id = send_post_with_visual(",
            "store.record_publication(",
        ):
            with self.subTest(downstream=downstream):
                self.assertLess(guard, source.index(downstream))

    def test_blocked_slot_records_attempted_rubric_and_skips_only_that_rubric(self) -> None:
        source = inspect.getsource(publisher.amain)
        guard = source.index("if _production_slots_already_fulfilled(")
        block = source[guard : source.index("topic_plan = select_topic_plan", guard)]
        self.assertIn("attempted_rubrics.append(rubric_id)", block)
        # `continue` skips this rubric only; it is not a run-wide early return.
        self.assertIn("continue", block)
        self.assertNotIn("return", block)
        self.assertNotIn("break", block)

    def test_dry_run_is_not_blocked(self) -> None:
        self._incident_day_history()
        self.assertFalse(self._blocked("bilingual_corner", dry_run=True))

    def test_test_channel_and_test_state_scope_are_not_blocked(self) -> None:
        self._incident_day_history()
        self.assertFalse(self._blocked("bilingual_corner", target_channel="test"))
        self.assertFalse(self._blocked("bilingual_corner", state_scope="test"))

    def test_non_production_db_path_never_reports_fulfilled(self) -> None:
        test_db = self.state_dir / "publication_history_test.sqlite3"
        self._create_history(
            [
                self._row(
                    "bilingual_corner",
                    posted_at="2026-09-03T00:11:00+03:00",
                    suffix="bilingual",
                )
            ],
            db_path=test_db,
        )
        self.assertFalse(self._blocked("bilingual_corner", db_path=test_db))
        self.assertFalse(self._blocked("bilingual_corner", db_path=self.db_path))

    def test_malformed_or_naive_posted_at_never_reports_fulfilled(self) -> None:
        self._create_history(
            [
                self._row("bilingual_corner", posted_at="2026-09-03T00:11:00", suffix="naive"),
                self._row("question_week", posted_at="not-a-timestamp", suffix="broken"),
            ]
        )
        self.assertFalse(self._blocked("bilingual_corner"))
        self.assertFalse(self._blocked("question_week"))

    def test_utc_timestamp_is_compared_after_local_conversion(self) -> None:
        # 2026-09-02T21:11Z is 2026-09-03 in Asia/Nicosia and must block.
        self._create_history(
            [self._row("bilingual_corner", posted_at="2026-09-02T21:11:00+00:00")]
        )
        self.assertTrue(self._blocked("bilingual_corner"))

    def _strict_slot(self, rubric="bilingual_corner", **overrides):
        kwargs = dict(db_path=self.db_path, attempted_rubrics=[rubric], now=self.NOW,
                      state_scope="prod", target_channel="prod", dry_run=False, strict=True)
        kwargs.update(overrides)
        return publisher._production_slots_already_fulfilled(**kwargs)

    def test_strict_missing_or_corrupt_history_stops_without_creating_db(self):
        with self.assertRaises(publisher.PublicationDeliveryStateBlocked):
            self._strict_slot()
        self.assertFalse(self.db_path.exists())
        self.db_path.write_bytes(b"not a sqlite database")
        before = self.db_path.read_bytes()
        with self.assertRaises(publisher.PublicationDeliveryStateBlocked):
            self._strict_slot()
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_strict_missing_table_preflight_does_not_initialize_history(self):
        sqlite3.connect(self.db_path).close()
        with self.assertRaises(publisher.PublicationDeliveryStateBlocked):
            self._strict_slot(attempted_rubrics=())
        with sqlite3.connect(self.db_path) as conn:
            self.assertEqual(conn.execute("SELECT name FROM sqlite_master").fetchall(), [])

    def _create_strict_history(self, rows=()):
        self._create_history(rows)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""CREATE TABLE delivery_attempts (
                attempt_key TEXT PRIMARY KEY, state TEXT NOT NULL, body_hash TEXT NOT NULL,
                primary_message_ids_json TEXT NOT NULL, started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL, last_error TEXT NOT NULL
            )""")

    def test_strict_missing_delivery_table_is_not_empty_quarantine(self):
        self._create_history()
        with self.assertRaises(publisher.PublicationDeliveryStateBlocked):
            self._strict_slot(attempted_rubrics=())
        with sqlite3.connect(self.db_path) as conn:
            self.assertIsNone(conn.execute(
                "SELECT name FROM sqlite_master WHERE name='delivery_attempts'"
            ).fetchone())

    def test_strict_read_error_blocks(self):
        self._create_strict_history()
        with patch.object(publisher.sqlite3, "connect", side_effect=sqlite3.OperationalError("denied")):
            with self.assertRaises(publisher.PublicationDeliveryStateBlocked):
                self._strict_slot()

    def test_strict_ambiguous_rows_block_even_when_other_rubric_or_blank(self):
        for rubric, timestamp in (("bilingual_corner", "2026-09-03T00:11:00"),
                                  ("question_week", "not-a-timestamp"),
                                  ("", "2026-09-03T00:11:00+03:00"),
                                  ("question_week", "2026-09-04T00:11:00+03:00")):
            with self.subTest(rubric=rubric, timestamp=timestamp):
                self.db_path.unlink(missing_ok=True)
                self._create_strict_history([self._row(rubric, posted_at=timestamp)])
                with self.assertRaises(publisher.PublicationDeliveryStateBlocked):
                    self._strict_slot()

    def test_strict_valid_history_preserves_same_day_rubric_scope(self):
        self._create_strict_history([
            self._row("bilingual_corner", posted_at="2026-09-03T00:11:00+03:00", suffix="bilingual"),
            self._row("myth_fact", posted_at="2026-09-02T18:29:00+03:00", suffix="myth"),
        ])
        before = self.db_path.read_bytes()
        self.assertTrue(self._strict_slot())
        self.assertFalse(self._strict_slot("myth_fact"))
        self.assertFalse(self._strict_slot(attempted_rubrics=()))
        self.assertEqual(self.db_path.read_bytes(), before)

    def test_strict_clock_and_channel_must_be_proven(self):
        self._create_strict_history()
        for overrides in ({"now": self.NOW.replace(tzinfo=None)}, {"target_channel": ""}):
            with self.subTest(overrides=overrides), self.assertRaises(publisher.PublicationDeliveryStateBlocked):
                self._strict_slot(**overrides)
        self.assertFalse(self._strict_slot(state_scope="test"))
        self.assertFalse(self._strict_slot(dry_run=True))

    def test_delivery_clock_midnight_and_ack_day(self):
        from zoneinfo import ZoneInfo
        zone = ZoneInfo("Asia/Nicosia")
        before = datetime(2026, 9, 2, 23, 59, 59, tzinfo=zone)
        after = datetime(2026, 9, 3, 0, 0, 1, tzinfo=zone)
        clock = publisher._production_delivery_time
        with self.assertRaisesRegex(publisher.PublicationDeliveryStateBlocked, "day_changed_before_send"):
            clock(run_now=before, observed_now=after, state_scope="prod", before_send=True)
        self.assertEqual(clock(run_now=before, observed_now=before, state_scope="prod", before_send=True), before)
        ack = clock(run_now=before, observed_now=after, state_scope="prod", before_send=False)
        self.assertEqual(ack.date(), after.date())
        self._create_strict_history([self._row("bilingual_corner", posted_at=ack.isoformat())])
        self.assertTrue(self._strict_slot(now=after))
        with self.assertRaisesRegex(publisher.PublicationDeliveryStateBlocked, "clock_reversed"):
            clock(run_now=after, observed_now=before, state_scope="prod", before_send=False)
        self.assertEqual(clock(run_now=before, observed_now=after, state_scope="test", before_send=False), before)

    def test_strict_slot_and_ack_clock_are_wired_outside_send_fallback(self):
        source = inspect.getsource(publisher.amain)
        self.assertLess(source.index("attempted_rubrics=(), now=now"), source.index("store = PublicationStore(db_path)"))
        self.assertLess(source.index("send_now = _production_delivery_time("), source.index("post_message_id = send_post_with_visual("))
        self.assertLess(source.index("production_slot_filled_before_send"), source.index("post_message_id = send_post_with_visual("))
        self.assertLess(source.index("recorded_at = _production_delivery_time("), source.index("store.record_publication("))
        self.assertIn("posted_at=recorded_at.isoformat()", source)

    def test_blocked_slot_does_not_raise_a_posted_zero_incident_alert(self) -> None:
        self._incident_day_history()
        output = io.StringIO()
        with patch.multiple(
            publisher,
            TARGET_CHANNEL="prod",
            DRY_RUN=False,
            TELEGRAM_DRAFTS_CHAT_ID="diagnostic-chat",
        ), patch.object(publisher, "send_plain_message") as send_mock, redirect_stdout(output):
            sent = publisher._send_posted_zero_alert_if_needed(
                db_path=self.db_path,
                now=self.NOW,
                day="TH",
                week_key="2026-W36",
                audience="both",
                provider="auto",
                soft_skip_reasons={},
                hard_skip_reasons={},
                samples=[],
                state_scope="prod",
                attempted_rubrics=["bilingual_corner"],
                topic_preference="auto",
            )

        self.assertFalse(sent)
        send_mock.assert_not_called()
        self.assertIn("reason=production_slot_already_fulfilled", output.getvalue())

    def test_guard_changes_no_cooldown_dedup_or_inventory_routing_contract(self) -> None:
        self.assertEqual(publisher.SOURCE_COOLDOWN_DAYS, 28)
        self.assertEqual(dedup_policy.EDITORIAL_CORE_COOLDOWN_DAYS, 28)
        self.assertEqual(dedup_policy.SEMANTIC_THRESHOLD_SOURCE, 0.93)
        self.assertEqual(dedup_policy.SEMANTIC_THRESHOLD_POST, 0.86)
        self.assertEqual(dedup_policy.SEMANTIC_THRESHOLD_POST_MYTH_FACT, 0.94)
        self.assertEqual(dedup_policy.RECENT_SOURCE_DOMAIN_WINDOW, 3)
        rubrics_cfg = yaml.safe_load(
            (Path(__file__).resolve().parents[1] / "config" / "rubrics.yml").read_text(encoding="utf-8")
        )
        myth_fact = next(
            item
            for item in rubrics_cfg["audiences"]["parents"]["rubrics"]
            if item.get("id") == "myth_fact"
        )
        self.assertEqual(
            publisher.MYTH_FACT_CANONICAL_SOURCE_IDS,
            frozenset(myth_fact["sources"]),
        )
        self.assertEqual(len(publisher.MYTH_FACT_CANONICAL_SOURCE_IDS), 11)
        self.assertEqual(
            llm_generator.MYTH_FACT_TOPIC_FAMILY,
            {
                "bilingualism": "bilingualism",
                "hearing_and_speech": "hearing",
                "speech_sounds": "speech_sounds",
                "early_communication": "early_communication",
                "everyday_communication": "everyday_communication",
                "preliteracy": "preliteracy",
                "vocabulary_phrase": "vocabulary_phrase",
            },
        )


class PublisherP2EWiringTest(unittest.TestCase):
    def test_candidate_loop_uses_only_required_stage_attribution_points(self) -> None:
        source = inspect.getsource(publisher.amain)
        self.assertIn('note("dup_url_recent", canon, stage="url_cooldown")', source)
        self.assertIn('note("no_evidence_short", canon, stage="evidence")', source)
        self.assertIn('note("source_authority_required", canon, stage="source_authority")', source)
        self.assertIn('note(myth_evidence_reason, canon, stage="pre_llm")', source)
        self.assertIn('note(pro_evidence_reason, canon, stage="pre_llm")', source)
        self.assertIn("skip_reason, skip_stage = _resolve_llm_skip(llm_note)", source)
        self.assertIn("kind = note(skip_reason, canon, stage=skip_stage)", source)

    def test_legacy_envelope_aliases_are_centralized_outside_candidate_loop(self) -> None:
        source = inspect.getsource(publisher.amain)
        self.assertNotIn("groq_failed_after_modality_repair", source)
        self.assertNotIn("groq_failed_after_diagnostic_repair", source)
        self.assertEqual(
            publisher.LEGACY_VALIDATION_NOTE_ALIASES,
            {
                "groq_failed_after_modality_repair:": "parent_modality_not_grounded",
                "groq_failed_after_diagnostic_repair:": "parent_diagnostic_role_violation",
            },
        )


if __name__ == "__main__":
    unittest.main()
