"""Тесты ленивой конфигурации приложения."""

import subprocess
import sys

import pytest
from pydantic import ValidationError

from agentic_design_group.core import config as config_module
from agentic_design_group.core.config import AppConfig, get_config


class TestDefaults:
    def test_defaults(self) -> None:
        cfg = AppConfig(_env_file=None)
        assert cfg.OPENROUTER_API_KEY.get_secret_value() == ""
        assert cfg.OPENROUTER_BASE_URL == "https://openrouter.ai/api/v1"
        assert cfg.LLM_MAX_RETRIES == 3
        assert cfg.LLM_TIMEOUT == 120.0
        assert cfg.LLM_MAX_CONCURRENCY == 4
        assert cfg.LLM_TEMPERATURE == 0.3
        assert cfg.LLM_DEFAULT_MAX_TOKENS == 8192
        assert cfg.LLM_FINAL_MAX_TOKENS == 16384
        assert cfg.LLM_STRUCTURED_MAX_TOKENS == 16384
        assert cfg.LLM_STRUCTURED_METHOD == "json_schema"
        assert cfg.DEBATE_ENABLED is True
        assert cfg.MAX_ROUNDS == 5
        assert cfg.TOKEN_BUDGET == 500_000
        assert cfg.HISTORY_MAX_MESSAGES == 10

    def test_removed_fields_absent(self) -> None:
        assert "LLM_DELAY" not in AppConfig.model_fields
        assert not hasattr(AppConfig(_env_file=None), "LLM_DELAY")

    def test_no_module_level_config(self) -> None:
        assert not hasattr(config_module, "Config")


class TestEnvOverride:
    def test_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MAX_ROUNDS", "7")
        monkeypatch.setenv("LLM_STRUCTURED_METHOD", "function_calling")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
        cfg = AppConfig(_env_file=None)
        assert cfg.MAX_ROUNDS == 7
        assert cfg.LLM_STRUCTURED_METHOD == "function_calling"
        assert cfg.OPENROUTER_API_KEY.get_secret_value() == "sk-test"

    @pytest.mark.parametrize(
        "field",
        ["LLM_DEFAULT_MAX_TOKENS", "LLM_FINAL_MAX_TOKENS", "LLM_STRUCTURED_MAX_TOKENS"],
    )
    @pytest.mark.parametrize("value", ["0", "-1"])
    def test_max_tokens_must_be_positive(
        self, monkeypatch: pytest.MonkeyPatch, field: str, value: str
    ) -> None:
        monkeypatch.setenv(field, value)
        with pytest.raises(ValidationError, match=field):
            AppConfig(_env_file=None)  # type: ignore[call-arg]

    def test_debate_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEBATE_ENABLED", "false")
        assert AppConfig(_env_file=None).DEBATE_ENABLED is False


class TestRequireApiKey:
    @pytest.mark.parametrize("value", ["", "your_api_key_here"])
    def test_raises_for_missing_or_placeholder(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", value)
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY must be set"):
            AppConfig(_env_file=None).require_api_key()

    def test_returns_secret(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-real")
        assert AppConfig(_env_file=None).require_api_key() == "sk-real"


class TestGetConfig:
    def test_cached(self) -> None:
        assert get_config() is get_config()

    def test_cache_clear_gives_fresh_instance(self) -> None:
        first = get_config()
        get_config.cache_clear()
        assert get_config() is not first


def test_import_without_api_key() -> None:
    """Импорт модуля и пакета не требует ключа (в чистом процессе)."""
    env = {"PATH": ""}
    code = (
        "import agentic_design_group.core.config as c;assert not hasattr(c, 'Config')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        cwd="/tmp",
    )
    assert result.returncode == 0, result.stderr
