"""Cached simulation status. The event loop never waits on the platform check."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

REFRESH_S = 10.0


class CachedSimStatus:
    def __init__(
        self,
        checker: Callable[[], dict[str, Any]],
        *,
        interval_s: float = REFRESH_S,
    ) -> None:
        self._checker = checker
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = {"running": False, "remaining_s": None}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_check_s = 0.0
        self.checks = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="sim-status", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.2)
            self._thread = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._cache)

    def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                result = self._checker()
            except Exception:
                result = None
            if isinstance(result, dict):
                with self._lock:
                    self._cache = {
                        "running": bool(result.get("running")),
                        "remaining_s": result.get("remaining_s"),
                    }
            self.checks += 1
            self.last_check_s = time.monotonic() - started
            elapsed = time.monotonic() - started
            wait = max(0.0, self._interval_s - elapsed)
            self._stop.wait(wait)
