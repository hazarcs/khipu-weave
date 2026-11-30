import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from khipu_weave import BackendError, ChatBackend


def envelope(content, finish="stop"):
    return io.BytesIO(
        json.dumps(
            {"choices": [{"finish_reason": finish, "message": {"content": content}}]}
        ).encode()
    )


class BackendTests(unittest.TestCase):
    def test_transport_sends_json_and_returns_parsed_output(self):
        requests = []

        def send(request, timeout):
            requests.append(request)
            return envelope('{"changes": [], "issues": []}')

        backend = ChatBackend("https://example.test/v1", "test-model")
        with (
            patch.dict(os.environ, {"LLM_API_KEY": "test-only-key"}),
            patch("khipu_weave.backend.build_opener") as opener,
        ):
            opener.return_value.open.side_effect = send
            self.assertEqual(
                backend.complete(system="JSON", payload={"records": []}),
                {"changes": [], "issues": []},
            )
        body = json.loads(requests[0].data)
        self.assertEqual(requests[0].full_url, "https://example.test/v1/chat/completions")
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(json.loads(body["messages"][1]["content"]), {"records": []})
        self.assertNotIn("test-only-key", repr(backend))

    def test_missing_key_fails_before_network(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(BackendError):
                ChatBackend("https://example.test/v1", "test").complete(system="", payload={})

    def test_invalid_provider_responses_fail_without_echoing_content(self):
        for content, finish in [
            ("private response", "stop"),
            ("{}", "length"),
            (None, "stop"),
            ("[]", "stop"),
        ]:
            with (
                self.subTest(content=content),
                patch("khipu_weave.backend.build_opener") as opener,
            ):
                opener.return_value.open.return_value = envelope(content, finish)
                with self.assertRaises(BackendError) as caught:
                    ChatBackend("http://localhost:8000/v1", "test").complete(system="", payload={})
                self.assertNotIn("private response", str(caught.exception))

    def test_transient_errors_retry_but_auth_errors_do_not(self):
        backend = ChatBackend("http://localhost:8000/v1", "test", max_retries=1)
        with (
            patch("khipu_weave.backend.build_opener") as opener,
            patch("khipu_weave.backend.time.sleep"),
        ):
            opener.return_value.open.side_effect = [URLError("network"), envelope("{}")]
            self.assertEqual(backend.complete(system="", payload={}), {})
            opener.return_value.open.side_effect = HTTPError(
                "url", 401, "private", {}, io.BytesIO()
            )
            with self.assertRaisesRegex(BackendError, "401"):
                backend.complete(system="", payload={})

    def test_rate_limit_error_exposes_retry_after(self):
        backend = ChatBackend("http://localhost:8000/v1", "test", max_retries=0)
        with patch("khipu_weave.backend.build_opener") as opener:
            opener.return_value.open.side_effect = HTTPError(
                "url", 429, "quota", {"Retry-After": "45"}, io.BytesIO()
            )
            with self.assertRaises(BackendError) as caught:
                backend.complete(system="", payload={})
        self.assertEqual(caught.exception.retry_after, 45)

    def test_dotenv_configuration_without_live_credentials(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            path = Path(directory) / ".env"
            path.write_text("LLM_BASE_URL=http://localhost:8000/v1\nLLM_MODEL=local-test\n")
            backend = ChatBackend.from_env(str(path))
            self.assertEqual(backend.model, "local-test")
            self.assertEqual(backend.base_url, "http://localhost:8000/v1")

    def test_plaintext_remote_credentials_are_not_sent(self):
        with self.assertRaises(ValueError):
            ChatBackend("http://remote.example/v1", "test").complete(system="", payload={})

    def test_malformed_envelope_has_consistent_error(self):
        with patch("khipu_weave.backend.build_opener") as opener:
            opener.return_value.open.return_value = io.BytesIO(b'{"choices": [null]}')
            with self.assertRaises(BackendError):
                ChatBackend("http://localhost:8000/v1", "test").complete(system="", payload={})
