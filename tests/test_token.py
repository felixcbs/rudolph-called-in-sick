"""Real service token rules. The mock keeps the development token."""

from __future__ import annotations

import os

import pytest

from finder.api import require_real_service_token


def test_real_service_refuses_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FINDER_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="FINDER_API_TOKEN"):
        require_real_service_token()


def test_real_service_refuses_development_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINDER_API_TOKEN", "local-dev-token")
    with pytest.raises(RuntimeError, match="FINDER_API_TOKEN"):
        require_real_service_token()


def test_real_service_accepts_private_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FINDER_API_TOKEN", "private-service-token")
    assert require_real_service_token() == "private-service-token"
    assert os.environ["FINDER_API_TOKEN"] != "local-dev-token"
