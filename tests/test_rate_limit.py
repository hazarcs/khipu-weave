import copy
import io
import json
import pickle
from unittest.mock import patch
from urllib.error import HTTPError

import pytest

from khipu_weave.backend import ChatBackend, FallbackBackend
from khipu_weave.rate_limit import RequestRateLimiter


class Clock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


def test_no_more_than_15_starts_in_any_rolling_minute(monkeypatch):
    clock = Clock()
    monkeypatch.setattr("khipu_weave.rate_limit.monotonic", lambda: clock.now)
    monkeypatch.setattr("khipu_weave.rate_limit.sleep", clock.sleep)
    gate = RequestRateLimiter(15)
    starts = []
    for _ in range(46):
        gate.wait()
        starts.append(clock.now)
    assert starts[0] == 0
    for start in starts:
        assert sum(start <= t < start + 60 for t in starts) <= 15
    assert starts[15] > 60


def test_retries_and_backup_share_one_gate(monkeypatch):
    clock = Clock()
    monkeypatch.setattr("khipu_weave.rate_limit.monotonic", lambda: clock.now)
    monkeypatch.setattr("khipu_weave.rate_limit.sleep", clock.sleep)
    monkeypatch.setattr("khipu_weave.backend.time.sleep", clock.sleep)
    backend = FallbackBackend(
        ChatBackend("http://localhost:8000/v1", "primary", max_retries=1, requests_per_minute=15),
        "backup",
    )
    starts = []

    def send(request, timeout):
        starts.append(clock.now)
        if len(starts) <= 2:
            raise HTTPError("url", 429, "quota", {}, io.BytesIO())
        return io.BytesIO(
            json.dumps(
                {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
            ).encode()
        )

    with patch("khipu_weave.backend.build_opener") as opener:
        opener.return_value.open.side_effect = send
        backend.complete(system="", payload={})
        backend.complete(system="", payload={})
    assert len(starts) == 4
    assert all(b - a >= 4 for a, b in zip(starts, starts[1:]))
    assert backend.active_model == "backup"


@pytest.mark.parametrize("rpm", [0, -1, True, 1.5, float("inf")])
def test_invalid_gate_limits_are_rejected(rpm):
    with pytest.raises(ValueError):
        RequestRateLimiter(rpm)


def test_from_env_defaults_to_15_rpm(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_REQUESTS_PER_MINUTE", raising=False)
    path = tmp_path / ".env"
    path.write_text("LLM_BASE_URL=http://localhost:8000/v1\nLLM_MODEL=test\n")
    assert ChatBackend.from_env(str(path)).requests_per_minute == 15


def test_limiter_can_be_copied_and_saved_with_sklearn_pipelines():
    gate = RequestRateLimiter(15)
    assert copy.deepcopy(gate).interval == gate.interval
    restored = pickle.loads(pickle.dumps(gate))
    assert restored.interval == gate.interval
    assert restored.wait() >= 0
