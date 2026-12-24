import os
import unittest
from unittest.mock import Mock, patch

import main


class GeminiTests(unittest.TestCase):
    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"})
    @patch("main.requests.post")
    def test_json_request(self, post):
        post.return_value = Mock(ok=True)
        post.return_value.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": '{"answer":"ok"}'}]}}]
        }
        self.assertEqual(main.call_gemini("question", json_mode=True), '{"answer":"ok"}')
        args, kwargs = post.call_args
        self.assertNotIn("test-secret", args[0])
        self.assertEqual(kwargs["headers"]["x-goog-api-key"], "test-secret")
        self.assertEqual(kwargs["json"]["generationConfig"]["responseMimeType"], "application/json")

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""})
    def test_missing_key(self):
        with self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"):
            main.call_gemini("question")

    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"})
    @patch("main.requests.post")
    def test_error_does_not_expose_key(self, post):
        post.return_value = Mock(ok=False, status_code=403)
        with self.assertRaisesRegex(RuntimeError, "403") as exc:
            main.call_gemini("question")
        self.assertNotIn("test-secret", str(exc.exception))
