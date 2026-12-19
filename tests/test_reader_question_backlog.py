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

from src.services import publication_store as store_module
from src.services import reader_question_inbox as rq
from src.services.publication_store import PublicationStore
from src.services.reader_question_inbox import (
    READER_MIN_KEYWORD_HITS,
    InboxQuestion,
    ReaderQuestionInbox,
    choose_reader_question,
    ingest_updates,
    output_preserves_question,
    pending_questions,
    reader_question_support,
    reader_question_topics,
    validate_reader_answer,
)

ROOT = Path(__file__).resolve().parents[1]
CHAT = -1001234567890  # Synthetic fixture, NOT the real logo-test chat ID.
FIRST_QUESTION = "Как научить ребёнка проговаривать окончания слов?"
# Unambiguously grammatical: the selection tests need a question that is routed.
GRAMMAR_QUESTION = "Как научить ребёнка правильным окончаниям множественного числа?"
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
    def run_main(self, env, fetch=None, *, existing_queue=False):
        calls = []

        def fake_fetch(token, offset):
            calls.append(offset)
            return fetch(token, offset) if fetch else []

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "q" / "inbox.sqlite3"
            if existing_queue:
                db.parent.mkdir(parents=True)
                ReaderQuestionInbox(sqlite3.connect(db)).conn.close()
            env = {"READER_INBOX_DB": str(db), "READER_INBOX_BOOTSTRAP": "0", **env}
            with mock.patch.dict("os.environ", env, clear=False), \
                    mock.patch.object(rq, "telegram_fetch_updates", fake_fetch):
                code = rq.main(["ingest"])
            stored = None
            if db.exists():
                conn = sqlite3.connect(db)
                stored = [q.text for q in ReaderQuestionInbox(conn).pending(set())]
                conn.close()
            return code, stored, calls

    def test_requires_numeric_negative_chat_and_token(self):
        self.assertEqual(self.run_main({"READER_INBOX_CHAT_ID": "@logoped_def_test", "TELEGRAM_BOT_TOKEN": "t"})[0], 2)
        self.assertEqual(self.run_main({"READER_INBOX_CHAT_ID": "12345", "TELEGRAM_BOT_TOKEN": "t"})[0], 2)
        self.assertEqual(self.run_main({"READER_INBOX_CHAT_ID": str(CHAT), "TELEGRAM_BOT_TOKEN": ""})[0], 2)

    def test_cache_miss_stops_before_polling_telegram(self):
        code, stored, calls = self.run_main({"READER_INBOX_CHAT_ID": str(CHAT), "TELEGRAM_BOT_TOKEN": "t"},
                                            fetch=lambda token, offset: [forwarded(1)])
        self.assertEqual(code, 3)
        self.assertIsNone(stored)
        self.assertEqual(calls, [])

    def test_explicit_bootstrap_creates_queue_with_first_test_question(self):
        code, stored, calls = self.run_main(
            {"READER_INBOX_CHAT_ID": str(CHAT), "TELEGRAM_BOT_TOKEN": "t", "READER_INBOX_BOOTSTRAP": "1"},
            fetch=lambda token, offset: [forwarded(1)],
        )
        self.assertEqual((code, stored, calls), (0, [FIRST_QUESTION], [None]))

    def test_restored_queue_polls_without_bootstrap(self):
        code, stored, calls = self.run_main({"READER_INBOX_CHAT_ID": str(CHAT), "TELEGRAM_BOT_TOKEN": "t"},
                                            fetch=lambda token, offset: [forwarded(1)], existing_queue=True)
        self.assertEqual((code, stored), (0, [FIRST_QUESTION]))

    def test_unknown_command_rejected(self):
        self.assertEqual(rq.main([]), 2)


class SelectionTests(unittest.TestCase):
    """One unanswerable question must never block the rest of the queue."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.inbox_db = Path(tmp.name) / "inbox.sqlite3"
        self.prod_db = Path(tmp.name) / "publication_history.sqlite3"

    def fill(self, *updates):
        conn = sqlite3.connect(self.inbox_db)
        inbox = ReaderQuestionInbox(conn)
        for update in updates:
            inbox.add(rq.parse_channel_question(update, CHAT))
        conn.close()

    def with_topics(self):
        return [(q, reader_question_topics(q, QUESTION_WEEK_TOPICS)) for q in pending_questions(self.inbox_db, self.prod_db)]

    def test_missing_queue_is_empty_and_creates_nothing(self):
        self.assertEqual(pending_questions(self.inbox_db, self.prod_db), [])
        self.assertFalse(self.inbox_db.exists())
        self.assertFalse(self.prod_db.exists())

    def test_topicless_oldest_question_does_not_block_answerable_one(self):
        self.fill(forwarded(1, "Почему ребенок не договаривает слова?", date=100),
                  forwarded(2, GRAMMAR_QUESTION, date=200))
        chosen = choose_reader_question(self.with_topics(), EVIDENCE)
        self.assertEqual(chosen.text, GRAMMAR_QUESTION)

    def test_question_unsupported_by_this_evidence_does_not_block_next(self):
        self.fill(forwarded(1, "Как помочь двуязычному ребенку не путать языки?", date=100),
                  forwarded(2, GRAMMAR_QUESTION, date=200))
        items = self.with_topics()
        self.assertEqual(items[0][1], {"bilingualism"})
        self.assertEqual(choose_reader_question(items, EVIDENCE).text, GRAMMAR_QUESTION)

    def test_oldest_answerable_question_wins(self):
        self.fill(forwarded(2, "Как учить ребенка окончаниям множественного числа?", date=200),
                  forwarded(1, GRAMMAR_QUESTION, date=100))
        self.assertEqual(choose_reader_question(self.with_topics(), EVIDENCE).text, GRAMMAR_QUESTION)

    def test_ambiguous_first_question_stays_queued_and_does_not_block(self):
        self.fill(forwarded(1, date=100), forwarded(2, GRAMMAR_QUESTION, date=200))
        items = self.with_topics()
        self.assertEqual([(q.text, t) for q, t in items][0], (FIRST_QUESTION, set()))
        self.assertEqual(choose_reader_question(items, EVIDENCE).text, GRAMMAR_QUESTION)
        self.assertEqual([q.text for q in pending_questions(self.inbox_db, self.prod_db)],
                         [FIRST_QUESTION, GRAMMAR_QUESTION])

    def test_answered_question_leaves_the_queue(self):
        self.fill(forwarded(1, date=100))
        question = pending_questions(self.inbox_db, self.prod_db)[0]
        store = PublicationStore(self.prod_db)
        self.addCleanup(store.deactivate_publisher_delivery_hooks)
        record(store, question, message_id=501)
        self.assertEqual(pending_questions(self.inbox_db, self.prod_db), [])


def record(store, question, *, message_id, url="https://example.org/post", fail_inside=None):
    answer = None if question is None else {
        "question_hash": question.question_hash, "answered_at": "2026-12-25T13:00:00+02:00",
        "post_message_id": message_id, "canonical_url": url, "rubric_id": "question_week",
    }
    patches = [mock.patch.object(store_module, "text_batch_to_embeddings", return_value=[[], []])]
    if fail_inside:
        patches.append(mock.patch.object(rq, "insert_reader_answer", side_effect=fail_inside))
    with patches[0], (patches[1] if len(patches) > 1 else mock.MagicMock()):
        store.record_publication(
            canonical_url=url, body_hash="b" * 64, body_text="body", evidence_hash="e" * 64,
            evidence_text="evidence", posted_at="2026-12-25T13:00:00+02:00", audience="parents",
            rubric_id="question_week", rubric_title="Вопрос недели", source_domain="example.org",
            reader_answer=answer,
        )


class AtomicClosureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "publication_history.sqlite3"
        self.store = PublicationStore(self.db)
        self.addCleanup(self.store.deactivate_publisher_delivery_hooks)
        self.question = rq.parse_channel_question(forwarded(1), CHAT)

    def rows(self, table):
        conn = sqlite3.connect(self.db)
        try:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (table,)).fetchone():
                return 0
            return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        finally:
            conn.close()

    def test_publication_and_answer_are_written_together(self):
        record(self.store, self.question, message_id=501)
        self.assertEqual((self.rows("publications"), self.rows("reader_question_answers")), (1, 1))

    def test_failure_inside_transaction_writes_neither(self):
        with self.assertRaises(sqlite3.OperationalError):
            record(self.store, self.question, message_id=501, fail_inside=sqlite3.OperationalError("disk"))
        self.assertEqual((self.rows("publications"), self.rows("reader_question_answers")), (0, 0))

    def test_invalid_message_id_rejected_before_any_write(self):
        for bad in (None, 0, -5, True, "501", 501.0):
            with self.subTest(message_id=bad):
                with self.assertRaises(ValueError):
                    record(self.store, self.question, message_id=bad)
                self.assertEqual(self.rows("publications"), 0)

    def test_repeat_record_does_not_duplicate_answer(self):
        record(self.store, self.question, message_id=501)
        record(self.store, self.question, message_id=502, url="https://example.org/other")
        self.assertEqual(self.rows("reader_question_answers"), 1)

    def test_plain_publication_unchanged_without_reader_answer(self):
        record(self.store, None, message_id=None)
        self.assertEqual((self.rows("publications"), self.rows("reader_question_answers")), (1, 0))

    def test_validator_rejects_malformed_hash(self):
        with self.assertRaises(ValueError):
            validate_reader_answer({"question_hash": "x", "post_message_id": 1, "answered_at": "t",
                                    "canonical_url": "u", "rubric_id": "question_week"})


class SufficiencyTests(unittest.TestCase):
    def question(self, text):
        return InboxQuestion(CHAT, 1, 1, text, "h")

    def test_first_question_is_ambiguous_and_not_routed_to_grammar(self):
        # «проговаривать окончания» may mean unpronounced word ends (speech sounds),
        # not inflections; grammar evidence must not be used to answer it.
        q = self.question(FIRST_QUESTION)
        self.assertEqual(reader_question_topics(q, QUESTION_WEEK_TOPICS), set())
        self.assertIsNone(choose_reader_question([(q, reader_question_topics(q, QUESTION_WEEK_TOPICS))], EVIDENCE))

    def test_endings_without_grammatical_marker_are_not_grammar(self):
        for text in ("Ребёнок глотает окончания слов, что делать?",
                     "Почему ребенок говорит без окончаний?",
                     "Ребенок не договаривает окончания, это норма?"):
            self.assertNotIn("grammar", reader_question_topics(self.question(text), QUESTION_WEEK_TOPICS), text)

    def test_grammatical_endings_still_route_to_grammar(self):
        for text in (GRAMMAR_QUESTION,
                     "Ребенок путает падежные окончания: как помочь?",
                     "Ребёнок неправильно согласует окончания прилагательных",
                     "Как научить ставить окончания глаголов прошедшего времени?"):
            self.assertEqual(reader_question_topics(self.question(text), QUESTION_WEEK_TOPICS), {"grammar"}, text)

    def test_repeated_keyword_in_one_sentence_counts_once(self):
        # Real Hanen evidence: one sentence mentions grammar twice and says nothing about endings.
        hanen = ("use language that is slightly ahead by speaking in short, simple sentences with correct "
                 "grammar. Avoid leaving out words or simplifying grammar because it makes it harder for")
        self.assertEqual(reader_question_support({"grammar"}, hanen), 1)
        q = self.question(GRAMMAR_QUESTION)
        self.assertIsNone(choose_reader_question([(q, {"grammar"})], hanen))

    def test_support_is_measured_on_factual_evidence(self):
        self.assertGreaterEqual(reader_question_support({"grammar"}, EVIDENCE), READER_MIN_KEYWORD_HITS)
        self.assertEqual(reader_question_support({"grammar"}, "Name pictures in a book and wait."), 0)

    def test_single_passing_mention_is_not_enough(self):
        passing = "Babies babble before words. Later, grammar develops. Read books together daily."
        self.assertEqual(reader_question_support({"grammar"}, passing), 1)
        q = self.question(GRAMMAR_QUESTION)
        self.assertIsNone(choose_reader_question([(q, {"grammar"})], passing))
        self.assertIs(choose_reader_question([(q, {"grammar"})], EVIDENCE), q)

    def test_topic_only_in_wider_window_does_not_qualify(self):
        factual = "Name pictures in a book and wait for the child to point."
        window = factual + " Plural endings and verb tense markers develop; model grammar."
        q = self.question(GRAMMAR_QUESTION)
        self.assertIsNotNone(choose_reader_question([(q, {"grammar"})], window))
        self.assertIsNone(choose_reader_question([(q, {"grammar"})], factual))

    def test_question_without_topic_is_never_chosen(self):
        q = self.question("Почему ребенок не договаривает слова?")
        self.assertEqual(reader_question_topics(q, QUESTION_WEEK_TOPICS), set())
        self.assertIsNone(choose_reader_question([(q, set())], EVIDENCE))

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

    def test_answer_is_part_of_the_publication_record_after_send(self):
        s = self.source
        send = s.index("post_message_id = send_post_with_visual(")
        receipt = s.index("_log_publication_receipt(", send)
        record_at = s.index("store.record_publication(", receipt)
        record_end = s.index("seen_urls_this_run.add(canon)", record_at)
        block = s[record_at:record_end]
        self.assertIn("reader_answer=(", block)
        self.assertIn('"post_message_id": post_message_id', block)
        self.assertNotIn("record_answered_question", s)
        self.assertNotIn("except ", block)

    def test_reader_candidates_are_tried_before_any_automatic_post(self):
        s = self.source
        self.assertIn("scan_items = list(all_items[:MAX_CANDIDATES_PER_RUBRIC])", s)
        self.assertIn("for cand in scan_items:", s)
        defer = s.index('scan_items.append({**cand, "_reader_deferred": True})')
        self.assertLess(defer, s.index('READER_QUESTION.set(reader_question.text if reader_active else "")'))
        self.assertLess(defer, s.index("generate_post_plain_from_evidence_async("))
        self.assertIn('reader_deferred_pass = bool(cand.get("_reader_deferred"))', s)

    def test_question_is_chosen_per_candidate_from_factual_evidence(self):
        self.assertIn("choose_reader_question(reader_pending, evidence)", self.source)
        self.assertNotIn("choose_reader_question(reader_pending, topic_detection_text)", self.source)

    def test_only_question_week_reads_queue_and_reports_missing_queue(self):
        s = self.source
        self.assertIn('if READER_INBOX_ENABLED and rubric_id == "question_week":', s)
        self.assertIn("queue_missing", s)
        self.assertIn("finally:\n                    READER_QUESTION.reset(reader_token)", s)

    def test_output_check_follows_question_week_validator(self):
        s = self.source
        self.assertLess(s.index("_validate_question_week_output(plain)"), s.index('"reader_question_not_preserved"'))


class WorkflowContractTests(unittest.TestCase):
    @staticmethod
    def load(name):
        return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"))

    def test_ingest_uses_existing_test_channel_secret_and_explicit_bootstrap(self):
        job = self.load("reader_inbox_ingest.yml")["jobs"]["ingest"]
        step = next(s for s in job["steps"] if s.get("name") == "Ingest channel posts")
        self.assertEqual(step["env"]["READER_INBOX_CHAT_ID"],
                         "${{ vars.READER_INBOX_CHAT_ID || secrets.TELEGRAM_DRAFTS_CHAT_ID }}")
        self.assertEqual(step["env"]["READER_INBOX_BOOTSTRAP"], "${{ inputs.bootstrap && '1' || '0' }}")
        self.assertEqual(set(step["env"]), {"TELEGRAM_BOT_TOKEN", "READER_INBOX_CHAT_ID", "READER_INBOX_BOOTSTRAP"})

    def test_ingest_workflow_is_gated_and_isolated_from_production_state(self):
        wf = self.load("reader_inbox_ingest.yml")
        job = wf["jobs"]["ingest"]
        self.assertEqual(job["if"], "${{ vars.READER_INBOX_INGEST_ENABLED == '1' }}")
        text = (ROOT / ".github" / "workflows" / "reader_inbox_ingest.yml").read_text(encoding="utf-8")
        self.assertNotIn(".state", text)
        self.assertNotIn("GROQ", text)
        cache_paths = {step["with"]["path"] for step in job["steps"] if "actions/cache" in str(step.get("uses", ""))}
        self.assertEqual(cache_paths, {".reader_inbox"})
        self.assertEqual(wf.get(True)["schedule"][0]["cron"].split()[1], "*/3")

    def test_single_get_updates_consumer_with_interactive_bot(self):
        ingest = self.load("reader_inbox_ingest.yml")
        interactive = self.load("interactive.yml")
        self.assertEqual(ingest["concurrency"]["group"], "telegram-get-updates")
        self.assertEqual(interactive["concurrency"]["group"], "telegram-get-updates")
        self.assertFalse(ingest["concurrency"]["cancel-in-progress"])
        job = next(iter(interactive["jobs"].values()))
        self.assertEqual(job["if"], "${{ vars.READER_INBOX_INGEST_ENABLED != '1' }}")

    def test_ingest_resumes_only_from_the_last_successful_runs_snapshot(self):
        wf = self.load("reader_inbox_ingest.yml")
        self.assertEqual(wf["permissions"], {"contents": "read", "actions": "read"})
        steps = wf["jobs"]["ingest"]["steps"]
        names = [s.get("name") for s in steps]
        find = names.index("Find the last successful ingest run")
        restore = names.index("Restore reader question queue")
        self.assertLess(names.index("Set up Python"), find)
        self.assertLess(find, restore)
        self.assertLess(restore, names.index("Ingest channel posts"))
        self.assertIn("python -m src.services.reader_question_inbox predecessor", steps[find]["run"])
        self.assertIn("status=success", steps[find]["run"])
        step = steps[restore]
        self.assertEqual(step["uses"], "actions/cache/restore@v5")
        self.assertEqual(step["if"], "${{ steps.predecessor.outputs.run_id != '' }}")
        self.assertEqual(step["with"]["key"],
                         "reader-inbox-v1-${{ github.ref_name }}-${{ steps.predecessor.outputs.run_id }}")
        self.assertNotIn("restore-keys", step["with"])
        self.assertEqual(step["with"]["fail-on-cache-miss"], "${{ !inputs.bootstrap }}")
        save = next(s for s in steps if s.get("uses") == "actions/cache/save@v5")
        self.assertEqual(save["with"]["key"], "reader-inbox-v1-${{ github.ref_name }}-${{ github.run_id }}")

    def test_publisher_only_restores_queue_and_is_off_by_default(self):
        wf = self.load("post.yml")
        job = next(iter(wf["jobs"].values()))
        self.assertEqual(job["env"]["READER_INBOX_ENABLED"], "${{ vars.READER_INBOX_ENABLED || '0' }}")
        steps = job["steps"]
        queue_steps = [s for s in steps if (s.get("with") or {}).get("path") == ".reader_inbox"]
        self.assertEqual(len(queue_steps), 1)
        self.assertEqual(queue_steps[0]["uses"], "actions/cache/restore@v5")
        state_paths = [s["with"]["path"] for s in steps if "actions/cache" in str(s.get("uses", ""))]
        self.assertEqual(state_paths.count(".state"), 4)



class PredecessorSnapshotTests(unittest.TestCase):
    """The ingest run resumes only from the newest successful run's own snapshot."""

    @staticmethod
    def run_entry(run_id, run_number, conclusion="success"):
        return {"id": run_id, "run_number": run_number, "status": "completed", "conclusion": conclusion}

    def test_newest_successful_earlier_run_is_chosen(self):
        payload = {"workflow_runs": [
            self.run_entry(900, 9),                     # the current run (a re-run attempt)
            self.run_entry(800, 8, "failure"),
            self.run_entry(700, 7),
            self.run_entry(500, 5),
            self.run_entry(True, 99),                   # malformed id
        ]}
        self.assertEqual(rq.latest_successful_run_id(payload, 900), 700)
        self.assertEqual(rq.latest_successful_run_id(payload, 1000), 900)

    def test_no_successful_run_means_no_snapshot(self):
        payload = {"workflow_runs": [self.run_entry(800, 8, "cancelled")]}
        self.assertIsNone(rq.latest_successful_run_id(payload, 900))
        with self.assertRaises(ValueError):
            rq.latest_successful_run_id({"message": "Bad credentials"}, 900)

    def test_cli_prints_run_id_or_empty_line(self):
        import io
        import json
        for payload, expected in (({"workflow_runs": [self.run_entry(700, 7)]}, "700\n"),
                                  ({"workflow_runs": []}, "\n")):
            out = io.StringIO()
            with mock.patch.dict("os.environ", {"GITHUB_RUN_ID": "900"}), \
                    mock.patch("sys.stdin", io.StringIO(json.dumps(payload))), mock.patch("sys.stdout", out):
                self.assertEqual(rq.main(["predecessor"]), 0)
            self.assertEqual(out.getvalue(), expected)

    def test_an_older_snapshot_would_lose_confirmed_questions(self):
        """Why the restore uses no prefix fallback (Telegram getUpdates semantics)."""
        server = {1: forwarded(1, GRAMMAR_QUESTION), 2: forwarded(2, "Ребенок путает падежные окончания?")}

        def fetch(offset):
            if offset is not None:
                for update_id in [u for u in server if u < offset]:
                    del server[update_id]  # confirmed: Telegram drops it for good
            return [server[u] for u in sorted(server)]

        def run(snapshot):
            conn = sqlite3.connect(":memory:")
            if snapshot is not None:
                snapshot.backup(conn)
            ingest_updates(ReaderQuestionInbox(conn), fetch, CHAT)
            return conn

        def texts(conn):
            return [q.text for q in ReaderQuestionInbox(conn).pending(set())]

        s0 = sqlite3.connect(":memory:")    # snapshot saved before the questions arrived
        ReaderQuestionInbox(s0).set_offset(0)
        s1 = run(s0)                        # stores both questions, confirms nothing
        s2 = run(s1)                        # confirms both; its snapshot still holds them
        self.assertEqual(server, {})
        self.assertEqual(len(texts(run(s2))), 2)   # newest successful snapshot: nothing lost
        self.assertEqual(texts(run(s0)), [])       # older snapshot (prefix fallback): both gone


if __name__ == "__main__":
    unittest.main()
