"""Reader question backlog: ingestion, consumption and question_week wiring.

Offline only: Telegram, providers and the publisher run are never contacted;
every network boundary is replaced by a stub.
"""
import inspect
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from src.services import reader_question_inbox as rq
from src.services.reader_question_inbox import (
    InboxQuestion,
    ReaderQuestionAnswers,
    ReaderQuestionInbox,
    ingest_updates,
    output_preserves_question,
    reader_question_applies,
    reader_question_topics,
    record_answered_question,
    select_pending_question,
)

ROOT = Path(__file__).resolve().parents[1]
CHAT = -1001234567890  # Synthetic fixture, NOT the real logo-test chat ID.
FIRST_QUESTION = "Как научить ребёнка проговаривать окончания слов?"
QUESTION_WEEK_TOPICS = (
    "early_communication", "vocabulary_phrase", "speech_sounds", "phonemic_awareness", "grammar",
    "narrative_speech", "preliteracy", "hearing_and_speech", "bilingualism", "everyday_communication",
)
EVIDENCE = (
    "Children learn grammar by hearing adults model short correct sentences. When a child leaves off a "
    "word ending, repeat the sentence back with the ending included instead of correcting the child. "
    "For example, if the child says two dog, say yes, two dogs. Plural endings and verb tense markers "
    "develop gradually; parents can model them during play and daily routines without pressure."
)


def forwarded(update_id, text=FIRST_QUESTION, *, message_id=None, date=None, chat_id=CHAT):
    return {
        "update_id": update_id,
        "channel_post": {
            "chat": {"id": chat_id, "type": "channel"},
            "message_id": message_id or update_id,
            "date": date or 1000 + update_id,
            "text": text,
            "forward_origin": {"type": "hidden_user", "sender_user_name": "Fixture"},
        },
    }


def publisher_post(update_id):
    return {
        "update_id": update_id,
        "channel_post": {
            "chat": {"id": CHAT, "type": "channel"},
            "message_id": update_id,
            "date": 2000 + update_id,
            "text": "#вопрос_недели\nКогда ребенок начинает говорить?",
        },
    }


def bot_post(update_id, text):
    """The bot's own channel posts: no forward origin, no marker, channel sender."""
    return {
        "update_id": update_id,
        "channel_post": {
            "chat": {"id": CHAT, "type": "channel"},
            "sender_chat": {"id": CHAT, "type": "channel"},
            "message_id": update_id,
            "date": 3000 + update_id,
            "text": text,
        },
    }


class Fetcher:
    def __init__(self, batches):
        self.batches = list(batches)
        self.offsets = []

    def __call__(self, offset):
        self.offsets.append(offset)
        return self.batches.pop(0) if self.batches else []


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        self.inbox = ReaderQuestionInbox(self.conn)

    def test_first_run_stores_forwarded_question_and_highest_update_id(self):
        fetch = Fetcher([[forwarded(10), publisher_post(11)]])
        result = ingest_updates(self.inbox, fetch, CHAT)
        self.assertEqual(fetch.offsets, [None])
        self.assertEqual(result, {"updates": 2, "added": 1, "last_update_id": 11})
        self.assertEqual(self.inbox.get_offset(), 11)
        self.assertEqual(self.inbox.oldest().text, FIRST_QUESTION)

    def test_next_run_confirms_only_previously_saved_updates(self):
        ingest_updates(self.inbox, Fetcher([[forwarded(10)]]), CHAT)
        fetch = Fetcher([[forwarded(10), forwarded(12, "Почему ребенок не договаривает слова?")]])
        result = ingest_updates(self.inbox, fetch, CHAT)
        self.assertEqual(fetch.offsets, [11])
        self.assertEqual(result["updates"], 1)
        self.assertEqual(self.inbox.get_offset(), 12)
        self.assertEqual(len(self.inbox.pending(set())), 2)

    def test_exactly_one_fetch_per_run(self):
        fetch = Fetcher([[forwarded(1)], [forwarded(2)]])
        ingest_updates(self.inbox, fetch, CHAT)
        self.assertEqual(len(fetch.offsets), 1)

    def test_fetch_failure_keeps_previous_offset(self):
        ingest_updates(self.inbox, Fetcher([[forwarded(5)]]), CHAT)

        def broken(offset):
            raise RuntimeError("telegram unavailable")

        with self.assertRaises(RuntimeError):
            ingest_updates(self.inbox, broken, CHAT)
        self.assertEqual(self.inbox.get_offset(), 5)

    def test_empty_poll_leaves_offset_unchanged(self):
        ingest_updates(self.inbox, Fetcher([[forwarded(5)]]), CHAT)
        result = ingest_updates(self.inbox, Fetcher([[]]), CHAT)
        self.assertEqual(result["updates"], 0)
        self.assertEqual(self.inbox.get_offset(), 5)

    def test_lost_save_refetch_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "inbox.sqlite3"
            conn = sqlite3.connect(saved)
            ingest_updates(ReaderQuestionInbox(conn), Fetcher([[forwarded(3)]]), CHAT)
            conn.close()
            # Run N fetched update 4, but its save was lost: run N+1 restores the
            # earlier queue, asks again from 4 and must not duplicate anything.
            for _ in range(2):
                conn = sqlite3.connect(saved)
                inbox = ReaderQuestionInbox(conn)
                fetch = Fetcher([[forwarded(4, "Почему ребенок не договаривает слова?")]])
                ingest_updates(inbox, fetch, CHAT)
                self.assertEqual(fetch.offsets, [4] if _ == 0 else [5])
                self.assertEqual(len(inbox.pending(set())), 2)
                conn.close()

    def test_bots_own_alerts_and_test_publications_in_shared_channel_are_ignored(self):
        alert = bot_post(20, "⚠️ Publisher diagnostic: пост не опубликован (Posted: 0)\nПочему? hard=1 soft=3")
        test_publication = bot_post(21, (
            "Окончания слов: как помочь?\n👶 Возраст: 3–4 года\n"
            "❓ Вопрос недели: Как научить ребёнка проговаривать окончания слов?\n"
            "Повторяйте фразу правильно, не исправляя ребёнка."
        ))
        captioned_card = bot_post(22, None)
        captioned_card["channel_post"]["caption"] = "❓ Вопрос недели: Когда ребенок начинает говорить?"
        result = ingest_updates(self.inbox, Fetcher([[alert, test_publication, captioned_card, forwarded(23)]]), CHAT)
        self.assertEqual(result["added"], 1)
        self.assertEqual([q.message_id for q in self.inbox.pending(set())], [23])
        self.assertEqual(self.inbox.get_offset(), 23)

    def test_wrong_chat_and_malformed_updates_only_advance_offset(self):
        fetch = Fetcher([[forwarded(7, chat_id=CHAT - 1), {"update_id": "8"}, "junk", forwarded(9)]])
        result = ingest_updates(self.inbox, fetch, CHAT)
        self.assertEqual(result["added"], 1)
        self.assertEqual(self.inbox.get_offset(), 9)


class TelegramFetchTests(unittest.TestCase):
    def test_requests_channel_posts_only_with_offset(self):
        response = mock.Mock()
        response.json.return_value = {"ok": True, "result": []}
        with mock.patch("requests.get", return_value=response) as get:
            self.assertEqual(rq.telegram_fetch_updates("123:ABC", 42), [])
        params = get.call_args.kwargs["params"]
        self.assertEqual(params["offset"], 42)
        self.assertEqual(params["allowed_updates"], '["channel_post"]')
        self.assertEqual(params["timeout"], 0)

    def test_not_ok_payload_fails_closed_without_token_in_message(self):
        response = mock.Mock()
        response.json.return_value = {"ok": False, "description": "Conflict"}
        with mock.patch("requests.get", return_value=response):
            with self.assertRaises(RuntimeError) as ctx:
                rq.telegram_fetch_updates("123:SECRET", None)
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_missing_token_fails_closed(self):
        with self.assertRaises(ValueError):
            rq.telegram_fetch_updates("", None)


class IngestCommandTests(unittest.TestCase):
    def run_main(self, env, fetch=None):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "q" / "inbox.sqlite3"
            env = {"READER_INBOX_DB": str(db), **env}
            with mock.patch.dict("os.environ", env, clear=False), \
                    mock.patch.object(rq, "telegram_fetch_updates", fetch or (lambda token, offset: [])):
                code = rq.main(["ingest"])
            stored = None
            if db.exists():
                conn = sqlite3.connect(db)
                stored = [q.text for q in ReaderQuestionInbox(conn).pending(set())]
                conn.close()
            return code, stored

    def test_requires_numeric_negative_chat_and_token(self):
        self.assertEqual(self.run_main({"READER_INBOX_CHAT_ID": "@logoped_def_test", "TELEGRAM_BOT_TOKEN": "t"})[0], 2)
        self.assertEqual(self.run_main({"READER_INBOX_CHAT_ID": "12345", "TELEGRAM_BOT_TOKEN": "t"})[0], 2)
        self.assertEqual(self.run_main({"READER_INBOX_CHAT_ID": str(CHAT), "TELEGRAM_BOT_TOKEN": ""})[0], 2)

    def test_stores_first_test_question(self):
        code, stored = self.run_main(
            {"READER_INBOX_CHAT_ID": str(CHAT), "TELEGRAM_BOT_TOKEN": "t"},
            fetch=lambda token, offset: [forwarded(1)],
        )
        self.assertEqual(code, 0)
        self.assertEqual(stored, [FIRST_QUESTION])

    def test_unknown_command_rejected(self):
        self.assertEqual(rq.main([]), 2)


class ConsumptionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.inbox_db = self.dir / "inbox.sqlite3"
        self.prod_db = self.dir / "publication_history.sqlite3"

    def fill(self, *updates):
        conn = sqlite3.connect(self.inbox_db)
        inbox = ReaderQuestionInbox(conn)
        for update in updates:
            inbox.add(rq.parse_channel_question(update, CHAT))
        conn.close()

    def test_missing_queue_returns_none_without_creating_files(self):
        self.assertIsNone(select_pending_question(self.inbox_db, self.prod_db))
        self.assertFalse(self.inbox_db.exists())
        self.assertFalse(self.prod_db.exists())

    def test_oldest_unanswered_first_and_closed_after_record(self):
        self.fill(forwarded(2, "Почему ребенок не договаривает слова?", date=200), forwarded(1, date=100))
        first = select_pending_question(self.inbox_db, self.prod_db)
        self.assertEqual(first.text, FIRST_QUESTION)
        self.assertTrue(record_answered_question(
            self.prod_db, first, answered_at="2026-12-18T10:00:00+02:00", post_message_id=501,
            canonical_url="https://example.org/a", rubric_id="question_week",
        ))
        self.assertFalse(record_answered_question(
            self.prod_db, first, answered_at="2026-12-25T10:00:00+02:00", post_message_id=502,
            canonical_url="https://example.org/b", rubric_id="question_week",
        ))
        self.assertEqual(select_pending_question(self.inbox_db, self.prod_db).text, "Почему ребенок не договаривает слова?")

    def test_answer_record_lives_in_production_db_not_in_queue(self):
        self.fill(forwarded(1))
        question = select_pending_question(self.inbox_db, self.prod_db)
        before = self.inbox_db.read_bytes()
        record_answered_question(self.prod_db, question, answered_at="t", post_message_id=None,
                                 canonical_url="u", rubric_id="question_week")
        self.assertEqual(self.inbox_db.read_bytes(), before)
        conn = sqlite3.connect(self.prod_db)
        self.assertEqual(ReaderQuestionAnswers(conn).answered(), {question.question_hash})
        conn.close()

    def test_production_db_without_answers_table_is_read_only(self):
        sqlite3.connect(self.prod_db).close()
        self.fill(forwarded(1))
        self.assertEqual(select_pending_question(self.inbox_db, self.prod_db).text, FIRST_QUESTION)
        conn = sqlite3.connect(self.prod_db)
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
        conn.close()
        self.assertNotIn("reader_question_answers", tables)


class GroundingGateTests(unittest.TestCase):
    def question(self, text):
        return InboxQuestion(CHAT, 1, 1, text, "h")

    def test_first_question_routes_to_grammar(self):
        self.assertEqual(reader_question_topics(self.question(FIRST_QUESTION), QUESTION_WEEK_TOPICS), {"grammar"})

    def test_applies_only_when_evidence_covers_question_topic(self):
        self.assertTrue(reader_question_applies({"grammar"}, {"grammar", "vocabulary_phrase"}))
        self.assertFalse(reader_question_applies({"grammar"}, {"bilingualism"}))
        self.assertFalse(reader_question_applies(set(), {"grammar"}))
        self.assertFalse(reader_question_applies({"grammar"}, None))

    def test_question_without_detectable_topic_stays_pending(self):
        self.assertEqual(reader_question_topics(self.question("Почему ребенок не договаривает слова?"), QUESTION_WEEK_TOPICS), set())

    def test_output_must_keep_reader_question(self):
        q = self.question(FIRST_QUESTION)
        self.assertTrue(output_preserves_question("Заголовок\n❓ Вопрос недели: Как научить ребенка проговаривать окончания слов?\n", q))
        self.assertTrue(output_preserves_question("❓ Вопрос недели:  как научить ребёнка проговаривать окончания слов\n", q))
        self.assertFalse(output_preserves_question("❓ Вопрос недели: Как научить ребёнка говорить окончания?\n", q))
        self.assertFalse(output_preserves_question("Нет строки вопроса", q))


class PromptTests(unittest.TestCase):
    def build(self, rubric_format="question_week", day="FR"):
        from src.services import llm_generator as llm

        return llm._build_generation_prompt_raw(
            day_key=day, rubric_title="Вопрос недели", rubric_format=rubric_format, audience="parents",
            title_suffix="", source_domain="example.org", source_url="https://example.org/a",
            evidence_text=EVIDENCE, disclaimer="", hashtags=[], max_chars=1000,
        )

    def test_automatic_prompt_unchanged_when_no_reader_question(self):
        prompt = self.build()
        self.assertIn("❓ Вопрос недели: задай живой вопрос родителя по теме статьи.", prompt)
        self.assertIn("Не возвращай НЕТ_ДАННЫХ только потому, что в источнике нет готового упражнения.", prompt)

    def test_reader_question_is_verbatim_and_must_be_grounded(self):
        from src.services import llm_generator as llm

        token = llm.READER_QUESTION.set(FIRST_QUESTION)
        try:
            prompt = self.build()
        finally:
            llm.READER_QUESTION.reset(token)
        self.assertIn(f"❓ Вопрос недели: {FIRST_QUESTION}", prompt)
        self.assertIn("Если EVIDENCE не отвечает на этот вопрос, верни НЕТ_ДАННЫХ.", prompt)
        self.assertNotIn("задай живой вопрос родителя", prompt)
        self.assertNotIn("Не возвращай НЕТ_ДАННЫХ только потому", prompt)
        self.assertIn(EVIDENCE, prompt)

    def test_reader_question_ignored_outside_question_week(self):
        from src.services import llm_generator as llm

        token = llm.READER_QUESTION.set(FIRST_QUESTION)
        try:
            prompt = self.build(rubric_format="tip_of_day", day="FR")
        finally:
            llm.READER_QUESTION.reset(token)
        self.assertNotIn(FIRST_QUESTION, prompt)


class PublisherWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.publisher import run_publisher as publisher

        cls.publisher = publisher
        cls.source = inspect.getsource(publisher.amain)

    def test_disabled_by_default(self):
        self.assertFalse(self.publisher.READER_INBOX_ENABLED)

    def test_question_closed_only_after_send_receipt_and_record(self):
        s = self.source
        send = s.index("post_message_id = send_post_with_visual(")
        receipt = s.index("_log_publication_receipt(", send)
        record = s.index("store.record_publication(", receipt)
        answered = s.index("record_answered_question(")
        self.assertLess(record, answered)
        self.assertLess(s.index("target_chat_id = _resolve_publish_chat_id()"), answered)
        self.assertLess(answered, s.index("seen_urls_this_run.add(canon)"))
        self.assertEqual(s.count("record_answered_question("), 1)

    def test_only_question_week_reads_queue_and_context_is_reset(self):
        s = self.source
        self.assertIn('if READER_INBOX_ENABLED and rubric_id == "question_week":', s)
        self.assertIn("READER_QUESTION.set(reader_question.text if reader_active else \"\")", s)
        self.assertIn("finally:\n                    READER_QUESTION.reset(reader_token)", s)

    def test_output_check_follows_question_week_validator(self):
        s = self.source
        validator = s.index("_validate_question_week_output(plain)")
        self.assertLess(validator, s.index('"reader_question_not_preserved"'))

    def test_grounding_gate_uses_detected_evidence_topics(self):
        self.assertIn("reader_question_applies(\n                    reader_topics, detected_topic_ids or ()", self.source)


class WorkflowContractTests(unittest.TestCase):
    @staticmethod
    def load(name):
        return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))

    def test_ingest_uses_existing_test_channel_secret_with_optional_override(self):
        job = self.load("reader_inbox_ingest.yml")["jobs"]["ingest"]
        step = next(s for s in job["steps"] if s.get("name") == "Ingest channel posts")
        self.assertEqual(
            step["env"]["READER_INBOX_CHAT_ID"],
            "${{ vars.READER_INBOX_CHAT_ID || secrets.TELEGRAM_DRAFTS_CHAT_ID }}",
        )
        self.assertEqual(set(step["env"]), {"TELEGRAM_BOT_TOKEN", "READER_INBOX_CHAT_ID"})

    def test_ingest_workflow_is_gated_serialized_and_isolated_from_production_state(self):
        wf = self.load("reader_inbox_ingest.yml")
        triggers = wf.get(True, wf.get("on"))
        self.assertIn("schedule", triggers)
        self.assertEqual(wf["concurrency"]["group"], "reader-inbox-ingest")
        self.assertFalse(wf["concurrency"]["cancel-in-progress"])
        job = wf["jobs"]["ingest"]
        self.assertEqual(job["if"], "${{ vars.READER_INBOX_INGEST_ENABLED == '1' }}")
        text = (ROOT / ".github" / "workflows" / "reader_inbox_ingest.yml").read_text(encoding="utf-8")
        self.assertNotIn(".state", text)
        self.assertNotIn("GROQ", text)
        self.assertNotIn("TELEGRAM_CHAT_ID", text)
        cache_paths = {step["with"]["path"] for step in job["steps"] if "actions/cache" in str(step.get("uses", ""))}
        self.assertEqual(cache_paths, {".reader_inbox"})

    def test_cron_interval_is_well_below_telegram_24h_retention(self):
        cron = self.load("reader_inbox_ingest.yml").get(True)["schedule"][0]["cron"]
        self.assertEqual(cron.split()[1], "*/3")

    def test_publisher_only_restores_queue_and_is_off_by_default(self):
        wf = self.load("post.yml")
        job = next(iter(wf["jobs"].values()))
        self.assertEqual(job["env"]["READER_INBOX_ENABLED"], "${{ vars.READER_INBOX_ENABLED || '0' }}")
        steps = job["steps"]
        queue_steps = [s for s in steps if (s.get("with") or {}).get("path") == ".reader_inbox"]
        self.assertEqual(len(queue_steps), 1)
        self.assertEqual(queue_steps[0]["uses"], "actions/cache/restore@v5")
        self.assertEqual(queue_steps[0]["if"], "${{ env.READER_INBOX_ENABLED == '1' }}")
        state_paths = [s["with"]["path"] for s in steps if "actions/cache" in str(s.get("uses", ""))]
        self.assertEqual(state_paths.count(".state"), 4)


if __name__ == "__main__":
    unittest.main()
