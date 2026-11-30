"""Gemini key errors fail at once; rate limits and server errors are retried. No network."""
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from google.genai import errors

from ember.evals import gemini


def _client_error(code, status, message="blocked"):
    return errors.ClientError(code, {"error": {"code": code, "message": message, "status": status}})


def _ok_response(text="ok"):
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason="STOP")],
                           usage_metadata=None)


class AuthErrorTest(unittest.TestCase):
    def test_auth_errors(self):
        for e in (_client_error(403, "PERMISSION_DENIED"), _client_error(401, "UNAUTHENTICATED"),
                  _client_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
                  _client_error(400, "INVALID_ARGUMENT", "reason: API_KEY_INVALID")):
            self.assertIsInstance(gemini.auth_error(e), gemini.GeminiAuthError, e)

    def test_retryable_errors(self):
        for e in (_client_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded"),
                  errors.ServerError(503, {"error": {"code": 503, "message": "overloaded",
                                                     "status": "UNAVAILABLE"}}),
                  _client_error(400, "INVALID_ARGUMENT", "Request contains an invalid argument."),
                  TimeoutError("read timed out")):
            self.assertIsNone(gemini.auth_error(e), e)

    def test_message_names_the_setting(self):
        with mock.patch.dict(os.environ, {"EMBER_GEMINI_VERTEXAI": "1"}):
            msg = str(gemini.auth_error(_client_error(403, "PERMISSION_DENIED")))
        self.assertIn("EMBER_GEMINI_VERTEXAI='1'", msg)
        self.assertIn("Vertex AI express mode", msg)
        with mock.patch.dict(os.environ, {}, clear=True):
            msg = str(gemini.auth_error(_client_error(403, "PERMISSION_DENIED")))
        self.assertIn("EMBER_GEMINI_VERTEXAI=unset", msg)
        self.assertIn("Gemini Developer API", msg)


class SendRetryTest(unittest.TestCase):
    def _evaluator(self, side_effect):
        with mock.patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}), \
             mock.patch.object(gemini.genai, "Client") as client_cls:
            ev = gemini.GeminiEvaluator()
        ev.client = client_cls.return_value
        ev.client.models.generate_content.side_effect = side_effect
        return ev

    def test_auth_error_is_not_retried(self):
        ev = self._evaluator([_client_error(403, "PERMISSION_DENIED")])
        with mock.patch.object(gemini.time, "sleep") as sleep, \
             mock.patch.object(gemini, "_append_usage"):
            with self.assertRaises(gemini.GeminiAuthError):
                ev._send("prompt")
        self.assertEqual(ev.client.models.generate_content.call_count, 1)
        sleep.assert_not_called()

    def test_server_error_and_rate_limit_are_retried(self):
        ev = self._evaluator([
            errors.ServerError(503, {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}}),
            _client_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded"),
            _ok_response("fine")])
        with mock.patch.object(gemini.time, "sleep") as sleep, \
             mock.patch.object(gemini, "_append_usage"), \
             mock.patch.object(gemini, "_QUOTA_ERROR_COUNT", 0):
            self.assertEqual(ev._send("prompt"), "fine")
        self.assertEqual(ev.client.models.generate_content.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_open_qa_does_not_score_an_auth_error_as_incorrect(self):
        from ember.evals import open_qa
        ev = mock.Mock()
        ev.judge_open_qa.side_effect = gemini.GeminiAuthError("key rejected")
        model = mock.Mock()
        model.generate_multiple.return_value = ["an answer"]
        item = SimpleNamespace(question="Q?", answer="A")
        with self.assertRaises(gemini.GeminiAuthError):
            open_qa.evaluate_open_qa(model, ev, [item])
        self.assertEqual(ev.judge_open_qa.call_count, 1)


if __name__ == "__main__":
    unittest.main()
