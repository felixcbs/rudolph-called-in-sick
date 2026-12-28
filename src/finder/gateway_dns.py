"""Gateway name lookup with a short timeout, one retry, and a cache.

TLS certificate and host-name checks stay with the original HTTPS URL.
This module never logs or stores the gateway address.
"""

from __future__ import annotations

import socket
import subprocess
import threading
from typing import Any
from urllib.parse import urlparse

LOOKUP_TIMEOUT_S = 2.0
_ORIG_GETADDRINFO = socket.getaddrinfo
_CACHE: dict[tuple[Any, ...], list[Any]] = {}
_INSTALLED = False
_LOCK = threading.Lock()


def _is_ip(host: str) -> bool:
    try:
        socket.inet_pton(socket.AF_INET, host)
        return True
    except OSError:
        pass
    try:
        socket.inet_pton(socket.AF_INET6, host)
        return True
    except OSError:
        return False


def _families(family: int) -> list[int]:
    if family in {0, socket.AF_UNSPEC}:
        return [socket.AF_INET, socket.AF_INET6]
    return [family]


def _socktype(type: int) -> int:
    return type or socket.SOCK_STREAM


def _lookup_once(
    host: str,
    port: Any,
    family: int,
    type: int,
    proto: int,
    flags: int,
    timeout_s: float,
) -> list[Any]:
    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["result"] = _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise TimeoutError("gateway name lookup timed out")
    if "error" in box:
        raise box["error"]
    return list(box["result"])


def _system_addrs(host: str, family: int, timeout_s: float) -> list[str]:
    kind = "A" if family == socket.AF_INET else "AAAA"
    completed = subprocess.run(
        ["dig", "+short", kind, host],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    addrs: list[str] = []
    for raw in completed.stdout.splitlines():
        line = raw.strip()
        if not line or line.endswith("."):
            continue
        try:
            socket.inet_pton(family, line)
        except OSError:
            continue
        addrs.append(line)
    if not addrs:
        raise OSError("system name lookup returned no address")
    return addrs


def _system_lookup(
    host: str,
    port: Any,
    family: int,
    type: int,
    proto: int,
    timeout_s: float,
) -> list[Any]:
    socktype = _socktype(type)
    rows: list[Any] = []
    for addr in _system_addrs(host, family, timeout_s):
        if family == socket.AF_INET:
            sockaddr: tuple[Any, ...] = (addr, int(port or 0))
        else:
            sockaddr = (addr, int(port or 0), 0, 0)
        rows.append((family, socktype, proto, "", sockaddr))
    return rows


def _lookup_family(
    host: str,
    port: Any,
    family: int,
    type: int,
    proto: int,
    flags: int,
    timeout_s: float,
) -> list[Any]:
    last_error: Exception | None = None
    for _attempt in (1, 2):
        try:
            return _lookup_once(host, port, family, type, proto, flags, timeout_s)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    try:
        return _system_lookup(host, port, family, type, proto, timeout_s)
    except Exception as exc:  # noqa: BLE001
        if last_error is not None:
            raise last_error from exc
        raise


def lookup(
    host: str,
    port: Any = 443,
    family: int = 0,
    type: int = 0,
    proto: int = 0,
    flags: int = 0,
    *,
    timeout_s: float = LOOKUP_TIMEOUT_S,
) -> list[Any]:
    key = (host, port, family, type, proto, flags)
    cached = _CACHE.get(key)
    if cached is not None:
        return list(cached)
    rows: list[Any] = []
    last_error: Exception | None = None
    for item_family in _families(family):
        try:
            rows.extend(
                _lookup_family(host, port, item_family, type, proto, flags, timeout_s)
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if rows:
        _CACHE[key] = list(rows)
        return list(rows)
    if last_error is not None:
        raise last_error
    raise OSError("gateway name lookup failed")


def cached_lookup(
    host: str,
    port: Any,
    family: int = 0,
    type: int = 0,
    proto: int = 0,
    flags: int = 0,
) -> list[Any]:
    if not host or host in {"localhost", "127.0.0.1", "::1"} or _is_ip(host):
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    return lookup(host, port, family, type, proto, flags)


def install() -> None:
    global _INSTALLED
    with _LOCK:
        if _INSTALLED:
            return
        socket.getaddrinfo = cached_lookup  # type: ignore[assignment]
        _INSTALLED = True


def warm_from_url(base_url: str) -> None:
    install()
    parsed = urlparse(base_url)
    host = parsed.hostname
    if not host:
        return
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    lookup(host, port, type=socket.SOCK_STREAM)


def clear_cache() -> None:
    _CACHE.clear()
