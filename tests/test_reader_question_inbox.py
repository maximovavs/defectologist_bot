import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.services.reader_question_inbox import ReaderQuestionInbox, parse_channel_question

CHAT = -1001234567890  # Synthetic fixture, NOT the real logo-test chat ID.
QUESTION = "Как научить ребенка проговаривать окончания слов?"


def update(text=QUESTION, *, message_id=1, date=100, chat_id=CHAT, **fields):
    post = {
        "chat": {"id": chat_id, "type": "channel"},
        "message_id": message_id,
        "date": date,
        "text": text,
        "forward_origin": {"type": "user", "sender_user": {"id": 11, "first_name": "Fixture"}},
    }
    post.update(fields)
    return {"update_id": message_id, "channel_post": post}


class ReaderQuestionInboxTests(unittest.TestCase):
    def parse(self, u):
        return parse_channel_question(u, CHAT)

    def test_forwarded_question_keeps_only_anonymous_text_and_destination_key(self):
        item = self.parse(update())
        self.assertEqual(item.text, QUESTION)
        self.assertEqual(item.channel_id, CHAT)
        self.assertEqual(item.message_id, 1)
        self.assertNotIn("Fixture", repr(item))
        self.assertNotIn("sender_user", repr(item))

    def test_copy_with_explicit_marker(self):
        item = self.parse(update("#в_бэклог\n" + QUESTION, forward_origin=None))
        self.assertEqual(item.text, QUESTION)

    def test_normal_publisher_output_ignored(self):
        self.assertIsNone(self.parse(update("#вопрос_недели\n" + QUESTION, forward_origin=None)))

    def test_bot_sender_ignored_even_with_marker(self):
        self.assertIsNone(self.parse(update("#в_бэклог " + QUESTION, **{"from": {"is_bot": True}})))

    def test_wrong_chat_ignored(self):
        self.assertIsNone(self.parse(update(chat_id=CHAT - 1)))

    def test_edited_and_discussion_updates_ignored(self):
        u = update()
        self.assertIsNone(self.parse({"edited_channel_post": u["channel_post"]}))
        self.assertIsNone(self.parse({"message": u["channel_post"]}))
        self.assertIsNone(self.parse(update(is_automatic_forward=True)))

    def test_rejects_non_question_and_attachments(self):
        self.assertIsNone(self.parse(update("Просто текст")))
        self.assertIsNone(self.parse(update(None, caption=QUESTION)))

    def test_obvious_contacts_rejected(self):
        self.assertIsNone(self.parse(update(QUESTION + " @private_user")))
        self.assertIsNone(self.parse(update(QUESTION, entities=[{"type": "text_mention"}])))
        self.assertIsNone(self.parse(update(QUESTION + " mail@example.org")))
        self.assertIsNone(self.parse(update(QUESTION + " +12345678900")))

    def test_duplicate_delivery_and_repeated_forward_are_idempotent(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        inbox = ReaderQuestionInbox(conn)
        item = self.parse(update())
        self.assertTrue(inbox.add(item))
        self.assertFalse(inbox.add(item))
        self.assertFalse(inbox.add(self.parse(update(QUESTION.upper(), message_id=2))))
        self.assertEqual(inbox.oldest(), item)

    def test_message_id_cannot_be_replaced_with_different_question(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        inbox = ReaderQuestionInbox(conn)
        original = self.parse(update())
        inbox.add(original)
        self.assertFalse(inbox.add(self.parse(update("Когда ребенок начинает говорить?"))))
        self.assertEqual(inbox.oldest(), original)

    def test_persistence_and_fifo_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inbox.sqlite"
            conn = sqlite3.connect(path)
            inbox = ReaderQuestionInbox(conn)
            self.assertIsNone(inbox.oldest())
            self.assertTrue(inbox.add(self.parse(update(message_id=2, date=200))))
            earlier = self.parse(update("Почему ребенок не договаривает слова?", message_id=1, date=100))
            self.assertTrue(inbox.add(earlier))
            conn.close()
            reopened = sqlite3.connect(path)
            try:
                self.assertEqual(ReaderQuestionInbox(reopened).oldest(), earlier)
            finally:
                reopened.close()

    def test_invalid_configuration_fails_closed(self):
        with self.assertRaises(ValueError):
            parse_channel_question(update(), "@logoped_def_test")


if __name__ == "__main__":
    unittest.main()
