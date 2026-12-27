"""Testy ustawień API."""

import pytest
from pydantic import ValidationError

from asi_project.api.settings import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    # test nie może zależeć od zmiennych ustawionych na komputerze
    for name in ("API_KEY", "PERSISTENCE_MODE", "DATABASE_URL", "PORT"):
        monkeypatch.delenv(name, raising=False)


def test_settings_are_read_from_environment(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("PERSISTENCE_MODE", "disabled")
    monkeypatch.setenv("PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.persistence_mode == "disabled"
    assert settings.port == 9000


@pytest.mark.parametrize("value", [None, ""])
def test_missing_or_empty_api_key_is_rejected(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("API_KEY", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_unknown_persistence_mode_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_key="test-key", persistence_mode="inny")


def test_api_key_is_hidden_when_printed():
    settings = Settings(_env_file=None, api_key="test-key")
    assert "test-key" not in repr(settings)


def test_env_example_has_no_secret(repo_root):
    lines = (repo_root / ".env.example").read_text(encoding="utf-8").splitlines()
    assert "API_KEY=" in lines
