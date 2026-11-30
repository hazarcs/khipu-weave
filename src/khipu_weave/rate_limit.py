"""Smooth, process-local pacing for actual HTTP attempts."""

from threading import Lock
from time import monotonic, sleep


class RequestRateLimiter:
    """Space starts by 60/RPM plus a small margin, without an initial burst."""

    def __init__(self, requests_per_minute: int):
        if (
            isinstance(requests_per_minute, bool)
            or not isinstance(requests_per_minute, int)
            or requests_per_minute < 1
        ):
            raise ValueError("requests_per_minute must be a positive integer")
        self.interval = 60.0 / requests_per_minute + 0.05
        self._last_start = None
        self._lock = Lock()

    def wait(self) -> float:
        """Reserve the next start; return seconds spent waiting."""
        with self._lock:
            before = monotonic()
            if self._last_start is not None:
                while True:
                    remaining = self._last_start + self.interval - monotonic()
                    if remaining <= 0:
                        break
                    sleep(min(remaining, 60))
            self._last_start = monotonic()
            return self._last_start - before

    def __deepcopy__(self, memo: dict) -> "RequestRateLimiter":
        # Cloned estimators in this process must not reset their shared quota.
        memo[id(self)] = self
        return self

    def __getstate__(self) -> dict:
        # Monotonic timestamps and locks are local to the current process.
        return {"interval": self.interval}

    def __setstate__(self, state: dict) -> None:
        self.interval = state["interval"]
        self._last_start = None
        self._lock = Lock()
