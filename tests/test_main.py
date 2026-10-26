import logging

import pytest

from app.core.config import Settings
from app.core.logging_config import configure_logging


def test_settings_use_expected_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "Enterprise RAG Assistant"
    assert settings.app_environment == "development"
    assert settings.log_level == "INFO"


def test_settings_can_be_overridden_by_environment(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENVIRONMENT", "test")
    settings = Settings(_env_file=None)
    assert settings.app_environment == "test"


def test_logging_configuration_sets_requested_level() -> None:
    configure_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG


def test_logging_rejects_invalid_level() -> None:
    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging("NOT_A_LEVEL")