import io
import json
from unittest.mock import patch

import pandas as pd
import pytest

from khipu_weave import BackendError, ChatBackend, LLMFormatNormalizer


class LimitedBackend:
    def __init__(self, limit=2, malformed=False):
        self.limit = limit
        self.calls = []
        self.malformed = malformed

    def complete(self, *, system, payload):
        self.calls.append(len(payload["records"]))
        if len(payload["records"]) > self.limit:
            error = BackendError("Truncated")
            error.reason_code = "output_limit"
            raise error
        changes = [
            {
                "row": i,
                "column": "x",
                "value": int(row["x"]),
                "reason": "Parse",
                "evidence": [{"column": "x", "value": row["x"]}],
            }
            for i, row in enumerate(payload["records"])
        ]
        if self.malformed:
            changes.append(
                {
                    "row": 2,
                    "column": "x",
                    "value": 999,
                    "reason": "Invalid row",
                    "evidence": [{"column": "x", "value": "3"}],
                }
            )
        return {"changes": changes, "issues": []}


def test_truncated_batches_split_and_learn_a_smaller_size():
    backend = LimitedBackend()
    cleaner = LLMFormatNormalizer(backend=backend, schema={"x": {"type": "integer"}}, batch_size=4)
    output = cleaner.fit_transform(pd.DataFrame({"x": ["1", "2", "3", "4", "5", "6", "7", "8"]}))
    assert output.x.tolist() == list(range(1, 9))
    assert backend.calls == [4, 2, 2, 2, 2]
    assert cleaner.effective_batch_sizes_["formats"] == 2


def test_invalid_subbatch_row_cannot_become_a_valid_parent_row():
    cleaner = LLMFormatNormalizer(
        backend=LimitedBackend(malformed=True), schema={"x": {"type": "integer"}}, batch_size=4
    )
    output = cleaner.fit_transform(pd.DataFrame({"x": ["1", "2", "3", "4"]}))
    assert output.x.tolist() == [1, 2, 3, 4]
    rejected = cleaner.report_.query('status == "rejected"')
    assert len(rejected) == 2
    assert rejected.row_position.isna().all()


def test_single_row_truncation_stops_without_looping():
    backend = LimitedBackend(limit=0)
    cleaner = LLMFormatNormalizer(backend=backend, schema={"x": {"type": "integer"}})
    with pytest.raises(BackendError):
        cleaner.fit_transform(pd.DataFrame({"x": ["1"]}))
    assert backend.calls == [1]


def test_transport_reports_output_limit_and_usage_without_content():
    body = {
        "choices": [{"finish_reason": "length", "message": {"content": "private incomplete"}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 4096},
    }
    backend = ChatBackend("http://localhost:8000/v1", "test")
    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.return_value = io.BytesIO(json.dumps(body).encode())
        with pytest.raises(BackendError) as caught:
            backend.complete(system="", payload={})
    assert caught.value.reason_code == "output_limit"
    assert backend.request_log[0]["finish_reason"] == "length"
    assert backend.request_log[0]["output_tokens"] == 4096
    assert "private" not in str(backend.request_log)


def test_non_truncation_errors_are_not_retried_by_splitting():
    class InvalidBackend:
        calls = 0

        def complete(self, *, system, payload):
            self.calls += 1
            raise BackendError("Invalid JSON", reason_code="invalid_output")

    backend = InvalidBackend()
    cleaner = LLMFormatNormalizer(backend=backend, schema={"x": {"type": "integer"}})
    with pytest.raises(BackendError):
        cleaner.fit_transform(pd.DataFrame({"x": ["1", "2"]}))
    assert backend.calls == 1


def test_native_output_limit_is_classified_without_disclosing_thinking():
    body = {
        "candidates": [
            {
                "finishReason": "MAX_TOKENS",
                "content": {"parts": [{"thought": True, "text": "private thinking"}]},
            }
        ],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 100},
    }
    backend = ChatBackend(
        "https://generativelanguage.googleapis.com/v1beta/openai", "gemma-4-31b-it"
    )
    with (
        patch.dict("os.environ", {"LLM_API_KEY": "test-key"}),
        patch("khipu_weave.backend.build_opener") as opener,
    ):
        opener.return_value.open.return_value = io.BytesIO(json.dumps(body).encode())
        with pytest.raises(BackendError) as caught:
            backend.complete(system="", payload={})
    assert caught.value.reason_code == "output_limit"
    assert backend.request_log[0]["output_tokens"] == 100
    assert "private" not in str(backend.request_log)
