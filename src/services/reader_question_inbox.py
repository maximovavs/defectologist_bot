"""Reader question backlog for the Friday question_week rubric.

Call only for transport-authenticated updates. The caller must configure the
numeric ID of the editorial channel, not a mutable username. Forwarding to
that channel is editorial approval; copied text needs an explicit marker.
The caller is responsible for submitting anonymized, publication-safe text.

The queue (questions + Telegram offset) is written only by the ingest command;
the publisher reads it and records answers in the production publication DB
after a confirmed send. Both sides are off unless explicitly enabled.
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import unicodedata
from dataclasses import dataclass

MARKER = "#в_бэклог"
_BLOCKED_ENTITIES = {"mention", "text_mention", "email", "phone_number", "url", "text_link"}
_CONTACT = re.compile(r"(?:https?://|t\.me/|(?<!\w)@[\w.]+|\b[^\s@]+@[^\s@]+\.[^\s@]+\b|(?:\+?\d[\s().-]*){8,})", re.I)


@dataclass(frozen=True)
class InboxQuestion:
    channel_id: int
    message_id: int
    posted_at: int
    text: str
    question_hash: str


def _positive_id(value: object) -> bool:
    return type(value) is int and value > 0


def parse_channel_question(update: dict, expected_chat_id: int) -> InboxQuestion | None:
    """Accept new forwarded text or explicitly marked copied text only.

    This is filtering, not authentication or a complete PII scrubber.
    Forward origin, sender identity and all other original metadata are
    deliberately discarded. No text is treated as an instruction.
    """
    if type(expected_chat_id) is not int or expected_chat_id >= 0:
        raise ValueError("numeric negative Telegram channel ID required")
    if not isinstance(update, dict):
        return None
    post = update.get("channel_post")
    if not isinstance(post, dict) or post.get("is_automatic_forward") or post.get("edit_date"):
        return None
    chat = post.get("chat")
    if not isinstance(chat, dict) or chat.get("type") != "channel" or chat.get("id") != expected_chat_id:
        return None
    sender = post.get("from")
    if isinstance(sender, dict) and sender.get("is_bot") is True:
        return None
    message_id, posted_at = post.get("message_id"), post.get("date")
    text = post.get("text")
    if not _positive_id(message_id) or not _positive_id(posted_at) or not isinstance(text, str):
        return None
    text = unicodedata.normalize("NFC", text).strip()
    marked = re.match(r"^" + re.escape(MARKER) + r"(?:\s|$)", text, re.I)
    origin = post.get("forward_origin")
    forwarded = isinstance(origin, dict) and origin.get("type") in {"user", "hidden_user", "chat", "channel"}
    if not marked and not forwarded:
        return None
    if marked:
        text = text[marked.end():].strip()
    entities = post.get("entities", [])
    if not isinstance(entities, list) or any(
        not isinstance(entity, dict) or entity.get("type") in _BLOCKED_ENTITIES
        for entity in entities
    ):
        return None
    # Ask for an actual question; do not silently accept test captions,
    # attachments, contact links or long case histories.
    text = " ".join(text.split())
    if not 10 <= len(text) <= 500 or "?" not in text or _CONTACT.search(text):
        return None
    normalized = unicodedata.normalize("NFKC", text).casefold()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return InboxQuestion(expected_chat_id, message_id, posted_at, text, digest)


class ReaderQuestionInbox:
    """Append-only question queue plus the last confirmed Telegram update id.

    The caller owns the database and its persistence. Consumption is recorded
    separately (reader_question_answers, in the publication transaction) so the
    queue is never rewritten by the
    publisher; answers follow the production continuity guard.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        with conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS reader_question_inbox (
                    question_hash TEXT PRIMARY KEY NOT NULL,
                    channel_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    posted_at INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    UNIQUE(channel_id, message_id)
                )"""
            )

    def add(self, question: InboxQuestion) -> bool:
        with self.conn:
            cursor = self.conn.execute(
                """INSERT INTO reader_question_inbox
                   (question_hash, channel_id, message_id, posted_at, text)
                   VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
                (question.question_hash, question.channel_id, question.message_id,
                 question.posted_at, question.text),
            )
        return cursor.rowcount == 1

    def oldest(self) -> InboxQuestion | None:
        row = self.conn.execute(
            """SELECT channel_id, message_id, posted_at, text, question_hash
               FROM reader_question_inbox
               ORDER BY posted_at, channel_id, message_id LIMIT 1"""
        ).fetchone()
        return InboxQuestion(*row) if row is not None else None

    def pending(self, answered: set[str]) -> list[InboxQuestion]:
        rows = self.conn.execute(
            """SELECT channel_id, message_id, posted_at, text, question_hash
               FROM reader_question_inbox
               ORDER BY posted_at, channel_id, message_id"""
        ).fetchall()
        return [InboxQuestion(*row) for row in rows if row[4] not in answered]

    def get_offset(self) -> int | None:
        self._ensure_state_table()
        row = self.conn.execute(
            "SELECT value FROM reader_question_inbox_state WHERE key = 'last_update_id'"
        ).fetchone()
        return int(row[0]) if row is not None else None

    def set_offset(self, update_id: int) -> None:
        self._ensure_state_table()
        with self.conn:
            self.conn.execute(
                """INSERT INTO reader_question_inbox_state (key, value)
                   VALUES ('last_update_id', ?)
                   ON CONFLICT(key) DO UPDATE SET value = excluded.value""",
                (int(update_id),),
            )

    def _ensure_state_table(self) -> None:
        with self.conn:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS reader_question_inbox_state (
                    key TEXT PRIMARY KEY NOT NULL,
                    value INTEGER NOT NULL
                )"""
            )


# ---------------------------------------------------------------------------
# Ingestion: one getUpdates call per run, confirmed only on the next run.
#
# Telegram keeps unconfirmed updates for at most 24 hours and deletes every
# update with id < offset as soon as getUpdates is called with that offset.
# A run therefore asks only for `last_update_id + 1`, where last_update_id is
# the value restored from the previous run's *saved* queue. Updates fetched in
# this run are confirmed by the next run, after this run's queue has been
# persisted; a lost save simply refetches them (adds are idempotent).
# ---------------------------------------------------------------------------

def ingest_updates(inbox: ReaderQuestionInbox, fetch_updates, expected_chat_id: int) -> dict:
    """Store accepted questions and the highest seen update id; one fetch only."""
    last = inbox.get_offset()
    updates = fetch_updates(None if last is None else last + 1)
    seen = added = 0
    highest = last
    for item in sorted(
        (u for u in updates if isinstance(u, dict) and _positive_id(u.get("update_id"))),
        key=lambda u: u["update_id"],
    ):
        update_id = item["update_id"]
        if last is not None and update_id <= last:
            continue
        seen += 1
        question = parse_channel_question(item, expected_chat_id)
        if question is not None and inbox.add(question):
            added += 1
        highest = update_id if highest is None else max(highest, update_id)
    if highest is not None and highest != last:
        inbox.set_offset(highest)
    return {"updates": seen, "added": added, "last_update_id": highest}


def telegram_fetch_updates(token: str, offset: int | None, *, timeout: float = 30.0) -> list:
    """Bot API getUpdates restricted to channel posts. The token is never logged."""
    import json

    import requests

    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN is required")
    params = {"timeout": 0, "limit": 100, "allowed_updates": json.dumps(["channel_post"])}
    if offset is not None:
        params["offset"] = int(offset)
    response = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", params=params, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok") or not isinstance(payload.get("result"), list):
        raise RuntimeError("telegram_get_updates_not_ok")
    return payload["result"]


# ---------------------------------------------------------------------------
# Consumption: answers live in the production publication database, so the
# "answered" state follows the existing production continuity guard. The
# queue itself is only read by the publisher, never rewritten.
# ---------------------------------------------------------------------------

_ANSWERS_DDL = """CREATE TABLE IF NOT EXISTS reader_question_answers (
    question_hash TEXT PRIMARY KEY NOT NULL,
    answered_at TEXT NOT NULL,
    post_message_id INTEGER NOT NULL,
    canonical_url TEXT NOT NULL,
    rubric_id TEXT NOT NULL
)"""

# Minimum number of *distinct* keywords of the question topic in the factual
# evidence (the text the model sees). One passing mention, or one word repeated
# in a single sentence, is not enough. This is only a pre-filter: whether the
# evidence answers the question is decided by the model, which must return
# NO_DATA otherwise, and by the publisher's output checks.
READER_MIN_KEYWORD_HITS = 2


def validate_reader_answer(reader_answer: dict) -> tuple:
    """Return insert parameters or raise before anything is written."""
    question_hash = reader_answer.get("question_hash")
    message_id = reader_answer.get("post_message_id")
    if not isinstance(question_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", question_hash):
        raise ValueError("reader_answer_invalid_question_hash")
    if type(message_id) is not int or message_id <= 0:
        raise ValueError("reader_answer_invalid_post_message_id")
    fields = tuple(reader_answer.get(key) for key in ("answered_at", "canonical_url", "rubric_id"))
    if not all(isinstance(value, str) and value for value in fields):
        raise ValueError("reader_answer_incomplete")
    return (question_hash, fields[0], message_id, fields[1], fields[2])


def insert_reader_answer(conn: sqlite3.Connection, params: tuple) -> None:
    """Write inside the caller's open transaction (publication record)."""
    conn.execute(_ANSWERS_DDL)
    conn.execute(
        """INSERT INTO reader_question_answers
           (question_hash, answered_at, post_message_id, canonical_url, rubric_id)
           VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
        params,
    )


def answered_question_hashes(answers_db_path) -> set[str]:
    from pathlib import Path

    path = Path(answers_db_path)
    if not path.exists():
        return set()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'reader_question_answers'"
        ).fetchone()
        if not exists:
            return set()
        return {row[0] for row in conn.execute("SELECT question_hash FROM reader_question_answers")}
    finally:
        conn.close()


def pending_questions(inbox_db_path, answers_db_path) -> list[InboxQuestion]:
    """All stored questions without a recorded answer, oldest first; read-only."""
    from pathlib import Path

    path = Path(inbox_db_path)
    if not path.exists():
        return []
    answered = answered_question_hashes(answers_db_path)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'reader_question_inbox'"
        ).fetchone()
        if not exists:
            return []
        rows = conn.execute(
            """SELECT channel_id, message_id, posted_at, text, question_hash
               FROM reader_question_inbox ORDER BY posted_at, channel_id, message_id"""
        ).fetchall()
    finally:
        conn.close()
    return [InboxQuestion(*row) for row in rows if row[4] not in answered]


# «Окончания» alone is ambiguous: grammatical inflections («падежные окончания»)
# or the ends of words a child does not pronounce («глотает окончания»), which
# is a speech-sound question. Without an explicit grammatical marker such a
# question is not routed to grammar evidence; it stays in the queue.
_GRAMMATICAL_ENDINGS_MARKER = re.compile(
    r"грамматич|падеж|склон|спряж|спряг|согласов|согласу|множественн|единственн|числ[оаеу]"
    r"|времен|прошедш|будущ|\bрод[аеу]?\b|grammar|morpholog|plural|tense"
)


def reader_question_topics(question: InboxQuestion, allowed_topics) -> set[str]:
    from src.services.topic_policy import detect_evidence_topics

    topics = set(detect_evidence_topics(question.text)) & set(allowed_topics)
    text = _normalize_question(question.text)
    if "окончани" in text and not _GRAMMATICAL_ENDINGS_MARKER.search(text):
        topics.discard("grammar")
    return topics


def reader_question_support(question_topics: set[str], evidence_text: str) -> int:
    """Distinct question-topic keywords present in the factual evidence."""
    from src.services.topic_policy import TOPIC_DEFINITIONS

    text = (evidence_text or "").lower().replace("ё", "е")
    keywords = {
        keyword.lower().replace("ё", "е")
        for topic in question_topics if topic in TOPIC_DEFINITIONS
        for keyword in TOPIC_DEFINITIONS[topic].keywords
    }
    return sum(1 for keyword in keywords if keyword in text)


def choose_reader_question(candidates, evidence_text: str):
    """Oldest pending question this evidence can answer; others never block it.

    `candidates` is a FIFO sequence of (question, topics). A question without
    a detectable topic is skipped, not selected and not blocking.
    """
    for question, topics in candidates:
        if topics and reader_question_support(topics, evidence_text) >= READER_MIN_KEYWORD_HITS:
            return question
    return None


def _normalize_question(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").casefold().replace("ё", "е")
    value = " ".join(value.split())
    return value.strip(" «»\"'.!?…")


def output_preserves_question(plain: str, question: InboxQuestion) -> bool:
    match = re.search(r"^❓\s*Вопрос недели\s*[:：]\s*(.+?)\s*$", plain or "", re.IGNORECASE | re.MULTILINE)
    return bool(match) and _normalize_question(match.group(1)) == _normalize_question(question.text)


def latest_successful_run_id(runs_payload, current_run_id: int) -> int | None:
    """Run id of the newest earlier successful ingest run, or None.

    Its saved queue is the only snapshot that is safe to resume from: every run
    confirms only updates up to the offset of the queue it restored, so that
    snapshot holds every question Telegram has already dropped. An older
    snapshot (what a prefix cache restore returns once newer entries are gone)
    would make this run confirm past questions it does not hold.
    """
    runs = runs_payload.get("workflow_runs") if isinstance(runs_payload, dict) else None
    if not isinstance(runs, list):
        raise ValueError("workflow_runs_missing")
    eligible = [
        run for run in runs
        if isinstance(run, dict)
        and run.get("conclusion") == "success"
        and _positive_id(run.get("id")) and _positive_id(run.get("run_number"))
        and run["id"] != current_run_id
    ]
    return max(eligible, key=lambda run: run["run_number"])["id"] if eligible else None


def main(argv=None) -> int:
    """`python -m src.services.reader_question_inbox ingest|predecessor` for the ingest workflow."""
    import json
    import os
    import sys
    from pathlib import Path

    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["predecessor"]:
        # stdin: GitHub "list workflow runs" JSON; stdout: run id or empty line.
        run_id = latest_successful_run_id(json.load(sys.stdin), int(os.environ["GITHUB_RUN_ID"]))
        print("" if run_id is None else run_id)
        return 0
    if args != ["ingest"]:
        print("usage: python -m src.services.reader_question_inbox ingest|predecessor", file=sys.stderr)
        return 2
    raw_chat = os.getenv("READER_INBOX_CHAT_ID", "").strip()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    try:
        chat_id = int(raw_chat)
    except ValueError:
        print("[READER_INBOX][STOP] READER_INBOX_CHAT_ID must be a numeric channel id", file=sys.stderr)
        return 2
    if chat_id >= 0 or not token:
        print("[READER_INBOX][STOP] numeric negative channel id and bot token required", file=sys.stderr)
        return 2
    db_path = Path(os.getenv("READER_INBOX_DB", ".reader_inbox/inbox.sqlite3"))
    if not db_path.exists() and os.getenv("READER_INBOX_BOOTSTRAP", "").strip() != "1":
        # A missing queue is a cache miss, not an empty backlog: polling now would
        # confirm Telegram updates into a fresh file and lose the stored questions.
        print("::error::reader_inbox_queue_missing (run once with bootstrap to create it)", file=sys.stderr)
        return 3
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        inbox = ReaderQuestionInbox(conn)
        result = ingest_updates(inbox, lambda offset: telegram_fetch_updates(token, offset), chat_id)
        pending = len(inbox.pending(set()))
    finally:
        conn.close()
    print(f"[READER_INBOX] updates={result['updates']} added={result['added']} stored={pending}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
