from io import BytesIO
import inspect
import unittest
from unittest.mock import Mock, patch

from src.publisher import run_publisher as publisher


def _payload(message_id):
    return {"ok": True, "result": {"message_id": message_id}}


class TelegramVisualDeliveryTest(unittest.TestCase):
    def test_utf16_units_count_surrogate_pair_as_two_units(self):
        self.assertEqual(publisher._telegram_utf16_units("A\U0001f431\nB"), 5)

    def test_multiline_caption_uses_utf16_limit(self):
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 20), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 20
        ), patch.object(publisher, "tg_request", return_value=_payload(1)) as request:
            message_id = publisher.send_post_with_visual(
                "chat", BytesIO(b"image"), "line one\n\nline two", "line one\n\nline two"
            )
        self.assertEqual(message_id, 1)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[0], "sendPhoto")

    def test_parse_error_retries_plain_caption_without_parse_mode(self):
        with patch.object(
            publisher,
            "tg_request",
            side_effect=[RuntimeError("Bad Request: can't parse entities"), _payload(2)],
        ) as request:
            message_id = publisher.send_post_with_visual(
                "chat", BytesIO(b"image"), "line one\n\nline two", "<b>line one</b>\n\nline two"
            )
        self.assertEqual(message_id, 2)
        self.assertEqual(request.call_count, 2)
        self.assertNotIn("parse_mode", request.call_args_list[1].kwargs["data"])
        self.assertEqual(request.call_args_list[1].kwargs["data"]["caption"], "line one\n\nline two")

    def test_short_caption_transport_timeout_fails_closed_without_retry_or_split(self):
        with patch.object(publisher, "TELEGRAM_BOT_TOKEN", "test-token"), patch.object(
            publisher.requests,
            "post",
            side_effect=publisher.requests.Timeout("network timeout"),
        ) as post:
            with self.assertRaisesRegex(
                publisher.TelegramDeliveryOutcomeAmbiguous,
                "telegram_delivery_outcome_ambiguous:transport_error_type=Timeout",
            ):
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "short", "<b>short</b>"
                )

        self.assertEqual(post.call_count, 1)

    def test_parse_error_then_plain_timeout_does_not_enter_split(self):
        ambiguous = publisher.TelegramDeliveryOutcomeAmbiguous(
            "telegram_delivery_outcome_ambiguous:transport_error_type=Timeout"
        )
        with patch.object(
            publisher,
            "tg_request",
            side_effect=[RuntimeError("Bad Request: can't parse entities"), ambiguous],
        ) as request:
            with self.assertRaises(publisher.TelegramDeliveryOutcomeAmbiguous) as raised:
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "short", "<b>short</b>"
                )

        self.assertIs(raised.exception, ambiguous)
        self.assertEqual([call.args[0] for call in request.call_args_list], ["sendPhoto", "sendPhoto"])
        self.assertNotIn("deleteMessage", [call.args[0] for call in request.call_args_list])

    def test_long_split_success_keeps_photo_then_text_without_delete(self):
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 5), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 5
        ), patch.object(
            publisher,
            "tg_request",
            side_effect=[_payload(101), _payload(202)],
        ) as request:
            message_id = publisher.send_post_with_visual(
                "chat", BytesIO(b"image"), "long plain text", "<b>long plain text</b>"
            )

        self.assertEqual(message_id, 202)
        self.assertEqual([call.args[0] for call in request.call_args_list], ["sendPhoto", "sendMessage"])
        self.assertEqual(request.call_args_list[0].kwargs["data"]["caption"], "")
        self.assertNotIn("deleteMessage", [call.args[0] for call in request.call_args_list])

    def test_long_split_text_timeout_fails_closed_without_rollback(self):
        ambiguous = publisher.TelegramDeliveryOutcomeAmbiguous(
            "telegram_delivery_outcome_ambiguous:transport_error_type=Timeout"
        )
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 5), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 5
        ), patch.object(
            publisher,
            "tg_request",
            side_effect=[_payload(303), ambiguous],
        ) as request:
            with self.assertRaises(publisher.TelegramDeliveryOutcomeAmbiguous) as raised:
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "long plain text", "<b>long plain text</b>"
                )

        self.assertIs(raised.exception, ambiguous)
        self.assertEqual([call.args[0] for call in request.call_args_list], ["sendPhoto", "sendMessage"])
        self.assertNotIn("deleteMessage", [call.args[0] for call in request.call_args_list])

    def test_long_split_text_failure_rolls_back_exact_photo_message(self):
        send_error = RuntimeError("telegram_api_error:400:text rejected")
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 5), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 5
        ), patch.object(
            publisher,
            "tg_request",
            side_effect=[_payload(404), send_error, {"ok": True, "result": True}],
        ) as request:
            with self.assertRaises(RuntimeError) as raised:
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "long plain text", "<b>long plain text</b>"
                )

        self.assertIs(raised.exception, send_error)
        self.assertEqual(
            [call.args[0] for call in request.call_args_list],
            ["sendPhoto", "sendMessage", "deleteMessage"],
        )
        self.assertEqual(
            request.call_args_list[2].kwargs["data"],
            {"chat_id": "chat", "message_id": 404},
        )

    def test_long_split_html_and_plain_text_failure_rolls_back_photo(self):
        parse_error = RuntimeError("Bad Request: can't parse entities")
        plain_error = RuntimeError("telegram_api_error:400:plain rejected")
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 5), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 5
        ), patch.object(
            publisher,
            "tg_request",
            side_effect=[
                _payload(505),
                parse_error,
                plain_error,
                {"ok": True, "result": True},
            ],
        ) as request:
            with self.assertRaises(RuntimeError) as raised:
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "long plain text", "<b>long plain text</b>"
                )

        self.assertIs(raised.exception, plain_error)
        self.assertEqual(
            [call.args[0] for call in request.call_args_list],
            ["sendPhoto", "sendMessage", "sendMessage", "deleteMessage"],
        )
        self.assertIn("parse_mode", request.call_args_list[1].kwargs["data"])
        self.assertNotIn("parse_mode", request.call_args_list[2].kwargs["data"])
        self.assertEqual(
            request.call_args_list[3].kwargs["data"],
            {"chat_id": "chat", "message_id": 505},
        )

    def test_long_split_rollback_failure_is_ambiguous_and_stops(self):
        send_error = RuntimeError("telegram_api_error:400:text rejected")
        rollback_error = RuntimeError("telegram_api_error:400:delete rejected")
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 5), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 5
        ), patch.object(
            publisher,
            "tg_request",
            side_effect=[_payload(606), send_error, rollback_error],
        ) as request:
            with self.assertRaisesRegex(
                publisher.TelegramDeliveryOutcomeAmbiguous,
                r"telegram_delivery_outcome_ambiguous:telegram_split_delivery_rollback_failed:"
                r"send_error_type=RuntimeError:rollback_error_type=RuntimeError",
            ) as raised:
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "long plain text", "<b>long plain text</b>"
                )

        self.assertIs(raised.exception.__cause__, send_error)
        self.assertEqual(
            [call.args[0] for call in request.call_args_list],
            ["sendPhoto", "sendMessage", "deleteMessage"],
        )
        self.assertEqual(
            request.call_args_list[2].kwargs["data"],
            {"chat_id": "chat", "message_id": 606},
        )

    def test_success_without_valid_message_id_is_ambiguous(self):
        with patch.object(publisher, "tg_request", return_value={"ok": True, "result": {}}) as request:
            with self.assertRaisesRegex(
                publisher.TelegramDeliveryOutcomeAmbiguous,
                "telegram_delivery_outcome_ambiguous:missing_result_message_id",
            ):
                publisher.send_post_with_visual(
                    "chat", BytesIO(b"image"), "short", "<b>short</b>"
                )

        self.assertEqual([call.args[0] for call in request.call_args_list], ["sendPhoto"])

    def test_server_5xx_is_ambiguous_without_response_body_in_error(self):
        response = Mock()
        response.status_code = 503
        response.ok = False
        response.json.return_value = {"ok": False, "description": "sensitive upstream detail"}
        response.text = "sensitive body"
        with patch.object(publisher, "TELEGRAM_BOT_TOKEN", "test-token"), patch.object(
            publisher.requests, "post", return_value=response
        ):
            with self.assertRaises(publisher.TelegramDeliveryOutcomeAmbiguous) as raised:
                publisher.tg_request("sendPhoto", data={"chat_id": "chat"})

        self.assertEqual(
            str(raised.exception),
            "telegram_delivery_outcome_ambiguous:http_status=503",
        )
        self.assertNotIn("sensitive", str(raised.exception))
        self.assertNotIn("test-token", str(raised.exception))
        self.assertNotIn("chat", str(raised.exception))

    def test_deterministic_parse_reject_is_not_ambiguous(self):
        error = RuntimeError("Bad Request: can't parse entities")
        self.assertTrue(publisher._is_probably_parse_mode_error(error))
        self.assertNotIsInstance(error, publisher.TelegramDeliveryOutcomeAmbiguous)

    def test_publisher_level_ambiguous_primary_send_is_fail_closed_before_record_and_posted(self):
        source = inspect.getsource(publisher.amain)
        send_at = source.index("post_message_id = send_post_with_visual(")
        ambiguous_at = source.index("except TelegramDeliveryOutcomeAmbiguous as e:", send_at)
        generic_at = source.index("except Exception as e:", ambiguous_at)
        record_at = source.index("store.record_publication(", generic_at)
        posted_at = source.index("posted += 1", record_at)
        zero_alert_at = source.index("if posted == 0 and not DRY_RUN:", posted_at)
        ambiguous_clause = source[ambiguous_at:generic_at]

        self.assertIn("telegram_delivery_outcome_ambiguous", ambiguous_clause)
        self.assertIn("raise", ambiguous_clause)
        self.assertNotIn("continue", ambiguous_clause)
        self.assertLess(ambiguous_at, record_at)
        self.assertLess(record_at, posted_at)
        self.assertLess(posted_at, zero_alert_at)
        self.assertEqual(source.count("post_message_id = send_post_with_visual("), 1)

    def test_short_caption_success_never_uses_rollback(self):
        with patch.object(publisher, "TG_CAPTION_MAX_UTF16_UNITS", 100), patch.object(
            publisher, "TG_CAPTION_MAX_BYTES", 100
        ), patch.object(publisher, "tg_request", return_value=_payload(707)) as request:
            message_id = publisher.send_post_with_visual(
                "chat", BytesIO(b"image"), "short", "<b>short</b>"
            )

        self.assertEqual(message_id, 707)
        self.assertEqual([call.args[0] for call in request.call_args_list], ["sendPhoto"])
        self.assertNotIn("deleteMessage", [call.args[0] for call in request.call_args_list])


    def _receipt_args(self):
        return dict(
            state_scope="prod", rubric_id="age_norms", audience="parents",
            preferred_topic_id="speech_sounds", effective_topic_id="",
            candidate_source_id="cdc_developmental_milestones",
            canonical_url="https://www.cdc.gov/example",
            post_message_id=707, body_hash="a" * 40, evidence_hash="b" * 40,
            display_plain="Private test body\n\nFooter", visual_mode="text_fallback",
        )

    def test_receipt_distinguishes_topics_hashes_and_run_identity(self):
        args = self._receipt_args()
        with patch.object(publisher, "DRY_RUN", False), patch.dict(
            publisher.os.environ, {"GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2"}
        ), patch("builtins.print") as log:
            publisher._log_publication_receipt(**args)
        log.assert_called_once()
        line = log.call_args.args[0]
        self.assertTrue(line.startswith("[PUBLICATION_RECEIPT] "))
        receipt = publisher.json.loads(line.split(" ", 1)[1])
        self.assertEqual(receipt["status"], "telegram_confirmed")
        self.assertEqual(receipt["scope"], "prod")
        self.assertEqual((receipt["run_id"], receipt["run_attempt"]), ("123", "2"))
        self.assertEqual(receipt["rubric_id"], args["rubric_id"])
        self.assertEqual(receipt["audience"], args["audience"])
        self.assertEqual(receipt["preferred_topic_id"], "speech_sounds")
        self.assertIsNone(receipt["effective_topic_id"])
        self.assertEqual(receipt["source_id"], args["candidate_source_id"])
        self.assertIsNone(receipt["canonical_url"])
        self.assertEqual(receipt["telegram_text_message_id"], 707)
        self.assertEqual(receipt["body_hash_sha1_normalized_plain"], "a" * 40)
        self.assertEqual(receipt["evidence_hash_sha1_normalized_factual"], "b" * 40)
        self.assertEqual(
            receipt["display_plain_sha256"],
            publisher.hashlib.sha256(args["display_plain"].encode("utf-8")).hexdigest(),
        )
        self.assertEqual(receipt["visual_mode"], "text_fallback")
        self.assertNotIn("Private test body", line)
        self.assertNotIn("chat_id", receipt)

    def test_receipt_redacts_url_credentials_and_unknown_run_metadata(self):
        args = self._receipt_args()
        args.update(canonical_url="https://user:secret@example.com/p?token=hidden#private")
        with patch.object(publisher, "DRY_RUN", False), patch.dict(
            publisher.os.environ, {"GITHUB_RUN_ID": "sensitive", "GITHUB_RUN_ATTEMPT": ""}
        ), patch("builtins.print") as log:
            publisher._log_publication_receipt(**args)
        line = log.call_args.args[0]
        receipt = publisher.json.loads(line.split(" ", 1)[1])
        self.assertIsNone(receipt["canonical_url"])
        self.assertEqual(
            receipt["canonical_url_sha256"],
            publisher.hashlib.sha256(args["canonical_url"].encode("utf-8")).hexdigest(),
        )
        self.assertIsNone(receipt["run_id"])
        self.assertIsNone(receipt["run_attempt"])
        for secret in ("user:secret", "token=hidden", "#private", "sensitive"):
            self.assertNotIn(secret, line)

    def test_receipt_does_not_confirm_dry_run_or_invalid_message_id(self):
        with patch("builtins.print") as log:
            for dry_run, message_id in ((True, 707), (False, None), (False, True), (False, 0), (False, -1), (False, "707")):
                args = self._receipt_args()
                args["post_message_id"] = message_id
                with patch.object(publisher, "DRY_RUN", dry_run):
                    publisher._log_publication_receipt(**args)
            log.assert_not_called()

    def test_receipt_does_not_expose_secret_in_url_path(self):
        args = self._receipt_args()
        args["canonical_url"] = "https://example.com/bot123456789:synthetic-secret/article"
        with patch.object(publisher, "DRY_RUN", False), patch("builtins.print") as log:
            publisher._log_publication_receipt(**args)
        line = log.call_args.args[0]
        receipt = publisher.json.loads(line.split(" ", 1)[1])
        self.assertIsNone(receipt["canonical_url"])
        self.assertEqual(
            receipt["canonical_url_sha256"],
            publisher.hashlib.sha256(args["canonical_url"].encode("utf-8")).hexdigest(),
        )
        self.assertNotIn("synthetic-secret", line)

    def test_receipt_logging_failure_is_nonfatal(self):
        with patch.object(publisher, "DRY_RUN", False), patch("builtins.print", side_effect=OSError):
            self.assertIsNone(publisher._log_publication_receipt(**self._receipt_args()))

    def test_receipt_is_after_send_and_before_store_only_in_live_branch(self):
        source = inspect.getsource(publisher.amain)
        send_at = source.index("post_message_id = send_post_with_visual(")
        receipt_at = source.index("_log_publication_receipt(", send_at)
        record_at = source.index("store.record_publication(", send_at)
        self.assertLess(send_at, receipt_at)
        self.assertLess(receipt_at, record_at)
        self.assertEqual(source.count("_log_publication_receipt("), 1)
        self.assertIn("continue", source[send_at:receipt_at])
        self.assertIn("raise", source[send_at:receipt_at])
        self.assertIn("post_message_id=post_message_id", source[receipt_at:record_at])


if __name__ == "__main__":
    unittest.main()
