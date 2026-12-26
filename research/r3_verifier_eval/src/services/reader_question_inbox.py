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
# or the ends of words a child does not pronounce («глотает окончания»). The
# editor never has to rephrase it: without an explicit grammatical marker the
# question keeps both readings, and each candidate source decides which of them
# (one, both or none) may be answered. See supported_interpretations().
_GRAMMATICAL_ENDINGS_MARKER = re.compile(
    r"грамматич|падеж|склон|спряж|спряг|согласов|согласу|множественн|единственн|числ[оаеу]"
    r"|времен|прошедш|будущ|\bрод[аеу]?\b|grammar|morpholog|plural|tense"
)


def reader_question_topics(question: InboxQuestion, allowed_topics) -> set[str]:
    from src.services.topic_policy import detect_evidence_topics

    topics = set(detect_evidence_topics(question.text)) & set(allowed_topics)
    readings = {item.topic_id for item in question_interpretations(question.text)}
    return topics | (readings & set(allowed_topics))


@dataclass(frozen=True)
class Interpretation:
    """One reading of an ambiguous question and the evidence that speaks to it."""

    topic_id: str
    label: str
    evidence: re.Pattern


_ENDINGS_INTERPRETATIONS = (
    Interpretation(
        "speech_sounds",
        "ребёнок не произносит последние звуки слова",
        re.compile(
            r"(?:конечн|последн)\w*\s+(?:согласн|звук|слог)|\bкон(?:ец|ц\w*)\s+слов", re.IGNORECASE
        ),
    ),
    Interpretation(
        "grammar",
        "ребёнок неверно изменяет окончания (число, падеж, время)",
        re.compile(
            r"множественн\w*\s+числ|падежн\w*|окончани\w*\s+(?:существительн|глагол|прилагательн)"
            r"|(?:неточн|неверн|неправильн|ошибочн|нужн|правильн)\w*\s+окончани",
            re.IGNORECASE,
        ),
    ),
)

_HOW_TO_QUESTION = re.compile(
    r"\bкак\s+(?:\S+\s+){0,3}?(?:науч|учить|помо[чг]|исправ|добит|трениров|отработ|быть)"
    r"|\bчто\s+(?:\S+\s+){0,2}?делать|упражнени|чем\s+помочь"
)
# Any instruction to the reader: «повторите», «назовите», «дослушайте».
_INSTRUCTION = re.compile(r"\b[а-яё]{2,}(?:йте|ите)(?:сь)?\b", re.IGNORECASE)


def is_how_to_question(question_text: str) -> bool:
    return bool(_HOW_TO_QUESTION.search(_normalize_question(question_text)))


# Sounds and word forms belong to a particular language.
_LANGUAGE_BOUND_TOPICS = {"speech_sounds", "phonemic_awareness", "grammar"}


def is_foreign_evidence(evidence_text: str) -> bool:
    text = evidence_text or ""
    return len(re.findall(r"[A-Za-z]", text)) > len(re.findall(r"[А-Яа-яЁё]", text))


def reader_source_allowed(question_text: str, evidence_text: str) -> bool:
    """A foreign source may answer only a question known not to depend on the language."""
    from src.services.topic_policy import detect_evidence_topics

    if not is_foreign_evidence(evidence_text):
        return True
    topics = set(detect_evidence_topics(question_text))
    return bool(topics) and not topics & _LANGUAGE_BOUND_TOPICS and not question_interpretations(question_text)


def question_interpretations(question_text: str) -> tuple[Interpretation, ...]:
    """Known readings of an ambiguous question; empty when none are registered."""
    text = _normalize_question(question_text)
    if "окончани" in text and not _GRAMMATICAL_ENDINGS_MARKER.search(text):
        return _ENDINGS_INTERPRETATIONS
    return ()


def evidence_paragraphs(evidence_text: str) -> list[str]:
    return [" ".join(line.split()) for line in (evidence_text or "").splitlines() if line.strip()]


def _is_sentence_text(paragraph: str) -> bool:
    """False for headings, list lead-ins and FAQ questions: context, not an answer."""
    return bool(re.search(r"[.!…][»”\")]*$|\?[»”\")]+$", paragraph))


def paragraph_readings(paragraph: str, question_text: str) -> list[Interpretation]:
    """Readings this paragraph answers; «как научить» needs an instruction next to the subject."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    how_to = is_how_to_question(question_text)
    return [
        item for item in question_interpretations(question_text)
        if _is_sentence_text(paragraph) and any(
            item.evidence.search(sentence)
            and (not how_to or _INSTRUCTION.search(" ".join(sentences[index:index + 2])))
            for index, sentence in enumerate(sentences)
        )
    ]


def supported_interpretations(question_text: str, evidence_text: str) -> tuple[Interpretation, ...]:
    if not reader_source_allowed(question_text, evidence_text):
        return ()
    found = {
        item.topic_id
        for paragraph in evidence_paragraphs(evidence_text)[1:]
        for item in paragraph_readings(paragraph, question_text)
    }
    return tuple(item for item in question_interpretations(question_text) if item.topic_id in found)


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


def _title(evidence_text: str) -> str:
    first = next(iter(evidence_paragraphs(evidence_text)), "")
    return "" if _is_sentence_text(first) else first


def choose_reader_question(candidates, evidence_text: str):
    """Oldest pending question this evidence can answer; others never block it.

    `candidates` is a FIFO sequence of (question, topics). A question without
    a detectable topic is skipped, not selected and not blocking. An ambiguous
    question is selected when the evidence supports at least one reading.
    """
    for question, topics in candidates:
        if not reader_source_allowed(question.text, evidence_text):
            continue
        if topics and question_interpretations(question.text):
            if any(item.topic_id in topics for item in supported_interpretations(question.text, evidence_text)):
                return question
            continue
        # A page whose title names the topic is about it, not mentioning it in passing.
        if topics and (
            reader_question_support(topics, evidence_text) >= READER_MIN_KEYWORD_HITS
            or reader_question_support(topics, _title(evidence_text))
        ):
            return question
    return None


# A question the keyword table cannot classify is still offered to the model,
# which interprets it against a real source or returns НЕТ_ДАННЫХ. Bounded per
# run, because each attempt costs a text-provider call.
READER_OPEN_ATTEMPTS = 2


def choose_open_question(open_questions, attempt: int, rotation: int = 0):
    """Unclassified question for this attempt; rotation keeps one from starving the rest."""
    if not open_questions or not 0 <= attempt < READER_OPEN_ATTEMPTS:
        return None
    return open_questions[(rotation + attempt) % len(open_questions)]


# --- Answer contract: select -> write -> verify, two provider calls, no repair ---
#
# The writer picks source paragraphs and answers in plain Russian. A second call
# (it takes the place of the automatic rubric's repair) checks every sentence
# against those paragraphs only. The program owns everything that does not need
# wording: the question, the age line, the source context and what is not
# covered, the home step of a Russian source (verbatim), numbers and the format
# of the verdict. Anything unexpected keeps the question in the queue.

READER_FOLLOWUP_TEXT = "💬 Что ещё вы хотели бы уточнить по этому вопросу? Напишите в комментариях."
_OBSERVE_STEP = "понаблюдайте за этим дома и запишите примеры, чтобы при необходимости показать их специалисту."
_DRAFT_FIELDS = ("АБЗАЦ", "ЗАГОЛОВОК", "ОТВЕТ", "ШАГ")


@dataclass(frozen=True)
class ReaderDraft:
    title: str
    answer: str
    step: str
    source_title: str
    passage: str          # selected paragraphs with their headings
    quoted: str           # selected paragraphs only
    foreign: bool
    missing: tuple[str, ...]

    @property
    def units(self) -> list[str]:
        """Everything the model worded or chose, sentence by sentence."""
        step = [] if self.step == _OBSERVE_STEP else _sentences(self.step)
        return [self.title, *_sentences(self.answer), *step]


def _sentences(text: str) -> list[str]:
    """Split into sentences without breaking a «quoted. phrase»."""
    result: list[str] = []
    for part in re.split(r"(?:(?<=[.!?…])|(?<=[.!?…][»”\")]))\s+", (text or "").strip()):
        if result and result[-1].count("«") > result[-1].count("»"):
            result[-1] += " " + part
        elif part:
            result.append(part)
    return result


def reader_answer_prompt(question_text: str, evidence_text: str) -> str:
    readings = question_interpretations(question_text)
    foreign = is_foreign_evidence(evidence_text)
    return (
        "Ты отвечаешь родителю в канале логопеда. Пиши по-русски, просто, тепло и коротко.\n\n"
        f"ВОПРОС ЧИТАТЕЛЯ: {question_text}\n"
        "Вопрос может пониматься по-разному. Не проси его уточнить: сам определи возможные трактовки "
        "и ответь на ту часть, которую подтверждает источник.\n"
        + ("Возможные трактовки: " + "; ".join(item.label for item in readings) + ".\n" if readings else "")
        + "Выбери один абзац источника, который прямо отвечает хотя бы на одну трактовку; второй добавь, "
        "только если он дополняет ответ. Пиши только по выбранным абзацам. Не переноси совет на другую трактовку, "
        "не добавляй действия, частоту, сроки, причины, диагнозы и обещания, не меняй смысл и не расширяй круг детей, "
        "для которых дан совет.\n"
        + ("Читатель спрашивает, что делать: в абзаце должен быть совет.\n" if is_how_to_question(question_text) else "")
        + ("Источник зарубежный: не называй возраст, сроки, числа, звуки и формы слов.\n" if foreign else "")
        + "Если подходящего абзаца нет, верни только НЕТ_ДАННЫХ.\n\n"
        "Формат ответа, четыре строки:\n"
        "АБЗАЦ: номер или два номера через запятую\n"
        "ЗАГОЛОВОК: короткий заголовок по сути ответа, без обещаний\n"
        "ОТВЕТ: 2–4 предложения своими словами, одной строкой\n"
        "ШАГ: " + (
            "один шаг для дома из выбранного абзаца по-русски; если шага нет, напиши НЕТ\n" if foreign else
            "предложение с советом из выбранного абзаца дословно и целиком; если совета нет, напиши НЕТ\n"
        )
        + "\nАБЗАЦЫ ИСТОЧНИКА:\n"
        + "\n".join(f"[{number}] {text}" for number, text in enumerate(evidence_paragraphs(evidence_text), 1))
        + "\n"
    )


def parse_reader_draft(model_output: str, question_text: str, evidence_text: str) -> tuple[ReaderDraft | None, str]:
    """Deterministic checks of the selection and of the parts that must not be reworded."""
    from src.services.topic_policy import detect_evidence_topics

    if not reader_source_allowed(question_text, evidence_text):
        return None, "question_week_reader_source_not_allowed"
    lines = [line.strip() for line in (model_output or "").splitlines() if line.strip()]
    pairs = [tuple(part.strip() for part in line.partition(":")[::2]) for line in lines]
    if tuple(name for name, _ in pairs) != _DRAFT_FIELDS or not all(value for _, value in pairs):
        return None, "question_week_reader_bad_format"
    fields = dict(pairs)
    if not re.fullmatch(r"\d+(?:\s*,\s*\d+)?", fields["АБЗАЦ"]):
        return None, "question_week_reader_bad_format"
    paragraphs = evidence_paragraphs(evidence_text)
    numbers = sorted({int(number) for number in re.findall(r"\d+", fields["АБЗАЦ"])})
    if any(not 2 <= number <= len(paragraphs) for number in numbers):
        return None, "question_week_reader_bad_format"

    foreign = is_foreign_evidence(evidence_text)
    how_to = is_how_to_question(question_text)
    readings = question_interpretations(question_text)
    topics = set(detect_evidence_topics(question_text))
    covered: set[str] = set()
    blocks = []
    for number in numbers:
        paragraph = paragraphs[number - 1]
        found = {item.topic_id for item in paragraph_readings(paragraph, question_text)}
        if (
            not _is_sentence_text(paragraph)
            or (readings and not found)
            or (not readings and topics and not reader_question_support(topics, f"{_title(evidence_text)}\n{paragraph}"))
            or (not readings and how_to and not foreign and not _INSTRUCTION.search(paragraph))
        ):
            return None, "question_week_reader_paragraph_not_relevant"
        covered |= found
        heading = next((text for text in reversed(paragraphs[1:number - 1]) if not _is_sentence_text(text)), "")
        blocks.append(f"{heading}\n{paragraph}" if heading else paragraph)
    quoted = "\n".join(paragraphs[number - 1] for number in numbers)

    step = fields["ШАГ"]
    if step.strip(" .").upper() == "НЕТ":
        if how_to:
            return None, "question_week_reader_step_not_grounded"
        step = _OBSERVE_STEP
    elif not foreign:
        # The action a parent performs is copied, whole sentences only: a lost
        # "не", an extra step or a frequency cannot get in.
        known = [_normalize_quote(item) for number in numbers for item in _sentences(paragraphs[number - 1])]
        if any(_normalize_quote(item) not in known for item in _sentences(step)):
            return None, "question_week_reader_step_not_grounded"

    draft = ReaderDraft(
        title=fields["ЗАГОЛОВОК"], answer=fields["ОТВЕТ"], step=step, source_title=paragraphs[0],
        passage="\n".join(blocks), quoted=quoted, foreign=foreign,
        missing=tuple(item.label for item in readings if item.topic_id not in covered),
    )
    numbers_used = set(re.findall(r"\d+", " ".join(draft.units)))
    if numbers_used - (set() if foreign else set(re.findall(r"\d+", quoted))):
        return None, "question_week_reader_number_not_grounded"
    return draft, "ok"


def reader_verification_prompt(draft: ReaderDraft, question_text: str) -> str:
    return (
        "Ты проверяешь чужой ответ родителю по источнику. Ищи ошибки, не исправляй текст и не додумывай за автора. "
        "Знания вне источника не считаются подтверждением. При любом сомнении пиши НЕТ.\n\n"
        f"ВОПРОС: {question_text}\n\n"
        f"ИСТОЧНИК, материал: {draft.source_title}\n{draft.passage}\n\n"
        "ПРЕДЛОЖЕНИЯ ОТВЕТА:\n"
        + "\n".join(f"{number}. {unit}" for number, unit in enumerate(draft.units, 1))
        + "\n\nДля каждого предложения пиши ДА, только если источник подтверждает его целиком. Пиши НЕТ, если в нём есть "
        "действие, частота, срок, причина или обещание, которых нет в источнике; если смысл изменён или стал "
        "противоположным; если совет перенесён на другую трудность или на других детей"
        + ("; если названы возраст, звук или форма слова из другого языка" if draft.foreign else "")
        + ".\nКОНТЕКСТ: ДА, если ответ не скрывает условие или круг детей, для которых источник даёт совет, "
        "и учитывает заголовок над абзацем.\n"
        "ВОПРОС: ДА, если ответ по существу отвечает хотя бы на часть вопроса.\n\n"
        "Верни только строки такого вида, по одной на каждое предложение, затем две итоговые:\n"
        "1 | ДА | дословный фрагмент источника на его языке, не короче 3 слов\n"
        "2 | НЕТ | что не подтверждено\n"
        "КОНТЕКСТ | ДА\n"
        "ВОПРОС | ДА\n"
    )


def _normalize_quote(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").casefold().replace("ё", "е")
    value = re.sub(r"[‐-―−]", "-", re.sub(r"[‘’ʼ`]", "'", value))
    return " ".join(re.sub(r"[«»“”„\"]", " ", value).split()).strip(" .,;:!?…")


def reader_verdict(draft: ReaderDraft, model_output: str) -> str:
    """"ok" only for a complete verdict: every sentence ДА with a real source fragment."""
    rows = [
        [cell.strip() for cell in line.split("|", 2)]
        for line in (model_output or "").splitlines() if line.strip()
    ]
    expected = [str(number) for number in range(1, len(draft.units) + 1)] + ["КОНТЕКСТ", "ВОПРОС"]
    if [row[0] for row in rows] != expected or any(len(row) < 2 or row[1] not in {"ДА", "НЕТ"} for row in rows):
        return "question_week_reader_bad_verdict"
    if any(row[1] == "НЕТ" for row in rows):
        return "question_week_reader_not_supported"
    source = _normalize_quote(f"{draft.source_title}\n{draft.passage}")
    for row in rows[:-2]:
        fragment = _normalize_quote(row[2]) if len(row) == 3 else ""
        if len(fragment.split()) < 3 or fragment not in source:
            return "question_week_reader_bad_verdict"
    return "ok"


def render_reader_post(draft: ReaderDraft, question_text: str, age_label: str) -> str:
    context = (
        "совет из зарубежного материала, возрастные и языковые нормы из него не переносим."
        if draft.foreign else f"совет из материала «{draft.source_title.rstrip(' .:')}»."
    )
    return (
        f"{draft.title}\n"
        f"👶 Возраст: {age_label}\n"
        f"❓ Вопрос недели: {question_text}\n\n"
        f"{draft.answer}\n\n"
        f"ℹ️ Важно учесть: {context}"
        + "".join(f" Случай, когда {label}, здесь не разобран." for label in draft.missing)
        + f"\n🧩 Что попробовать сегодня: {draft.step}\n"
        "💡 Что это дает: вы увидите, как ребёнок реагирует и отвечает."
    )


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
