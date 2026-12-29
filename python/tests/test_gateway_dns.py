"""Gateway DNS lookup stays local and never needs the real gateway name."""

from __future__ import annotations

import socket

import pytest

from finder import gateway_dns


def test_localhost_lookup_still_works() -> None:
    rows = gateway_dns.cached_lookup("localhost", 80, type=socket.SOCK_STREAM)
    assert rows


def test_lookup_retries_then_uses_system(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway_dns.clear_cache()
    calls = {"python": 0, "system": 0}

    def hang(*_args: object, **_kwargs: object) -> list[object]:
        calls["python"] += 1
        raise TimeoutError("gateway name lookup timed out")

    def system(
        host: str,
        port: object,
        family: int,
        type: int,
        proto: int,
        timeout_s: float,
    ) -> list[object]:
        calls["system"] += 1
        if family == socket.AF_INET:
            return [(family, type or socket.SOCK_STREAM, proto, "", ("127.0.0.1", int(port or 0)))]
        raise OSError("no ipv6")

    monkeypatch.setattr(gateway_dns, "_lookup_once", hang)
    monkeypatch.setattr(gateway_dns, "_system_lookup", system)
    rows = gateway_dns.lookup("example.test", 443, family=socket.AF_INET, type=socket.SOCK_STREAM)
    assert calls["python"] == 2
    assert calls["system"] == 1
    assert rows[0][4][0] == "127.0.0.1"
    cached = gateway_dns.lookup("example.test", 443, family=socket.AF_INET, type=socket.SOCK_STREAM)
    assert cached == rows
    assert calls["python"] == 2
    gateway_dns.clear_cache()
