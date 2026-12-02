from __future__ import annotations

import os

import pytest

from vexor.services import init_service
from vexor.services.init_service import is_provider_config_usable, should_auto_run_init
from vexor.text import Messages


@pytest.fixture(autouse=True)
def isolate_provider_config(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("VEXOR_") or name in {"OPENAI_API_KEY", "VOYAGE_API_KEY"}:
            monkeypatch.delenv(name)


def test_invalid_config_encoding_requires_setup(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_bytes(b"\xff")
    assert is_provider_config_usable(config_path=config_path) is False


def test_should_auto_run_init_skips_when_config_is_usable(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text('{"provider": "openai", "api_key": "sk-test"}', encoding="utf-8")
    assert is_provider_config_usable(config_path=config_path) is True
    assert should_auto_run_init(["search", "query"], config_path=config_path, is_tty=True) is False


def test_should_auto_run_init_runs_when_config_file_is_empty(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VEXOR_API_KEY", raising=False)
    monkeypatch.delenv("VEXOR_PROVIDER", raising=False)
    config_path = tmp_path / "config.json"
    config_path.write_text("{}\n", encoding="utf-8")
    assert is_provider_config_usable(config_path=config_path) is False
    assert should_auto_run_init(["search", "query"], config_path=config_path, is_tty=True) is True
    assert should_auto_run_init(["index"], config_path=config_path, is_tty=True) is True


def test_should_auto_run_init_skips_when_local_provider_configured(tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text('{"provider": "local"}', encoding="utf-8")
    assert is_provider_config_usable(config_path=config_path) is True
    assert should_auto_run_init(["search", "query"], config_path=config_path, is_tty=True) is False


def test_is_provider_config_usable_checks_custom_provider_fields(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VEXOR_API_KEY", raising=False)
    config_path = tmp_path / "config.json"
    config_path.write_text('{"provider": "custom", "api_key": "k"}', encoding="utf-8")
    assert is_provider_config_usable(config_path=config_path) is False
    config_path.write_text(
        '{"provider": "custom", "api_key": "k", '
        '"base_url": "https://example.com/v1", "model": "m"}',
        encoding="utf-8",
    )
    assert is_provider_config_usable(config_path=config_path) is True


def test_should_auto_run_init_requires_tty(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VEXOR_API_KEY", raising=False)
    config_path = tmp_path / "config.json"
    assert should_auto_run_init(["search"], config_path=config_path, is_tty=False) is False


def test_should_auto_run_init_skips_help(tmp_path):
    config_path = tmp_path / "config.json"
    assert should_auto_run_init(["--help"], config_path=config_path, is_tty=True) is False
    assert should_auto_run_init(["search", "--help"], config_path=config_path, is_tty=True) is False


def test_should_auto_run_init_runs_when_missing_config(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VEXOR_API_KEY", raising=False)
    monkeypatch.delenv("VEXOR_PROVIDER", raising=False)
    config_path = tmp_path / "config.json"
    assert should_auto_run_init(["search"], config_path=config_path, is_tty=True) is True


@pytest.mark.parametrize(
    "args",
    (
        [],
        ["init"],
        ["mcp"],
        ["doctor"],
        ["update"],
        ["skill", "list"],
        ["cache", "show"],
        ["config"],
        ["config", "--show"],
        ["config", "--set-api-key", "secret"],
    ),
)
def test_should_auto_run_init_skips_non_provider_commands(tmp_path, args):
    config_path = tmp_path / "config.json"
    assert should_auto_run_init(args, config_path=config_path, is_tty=True) is False


def test_collect_remote_settings_voyageai_prompts_voyage_api_key(monkeypatch):
    monkeypatch.setattr(init_service, "_print_step_header", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(init_service, "_print_option", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(init_service.console, "print", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        init_service,
        "_prompt_choice",
        lambda *_args, **_kwargs: "voyageai",
    )

    captured: dict[str, str] = {}

    def fake_prompt_api_key(prompt: str, provider: str) -> str:
        captured["prompt"] = prompt
        captured["provider"] = provider
        return "voyage-key"

    monkeypatch.setattr(init_service, "_prompt_api_key", fake_prompt_api_key)

    updates = init_service._collect_remote_settings()

    assert updates == {"provider": "voyageai", "api_key": "voyage-key"}
    assert captured == {
        "prompt": Messages.INIT_PROMPT_API_KEY_VOYAGE,
        "provider": "voyageai",
    }


def test_collect_remote_settings_custom_uses_custom_prompts(monkeypatch):
    monkeypatch.setattr(init_service, "_print_step_header", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(init_service, "_print_option", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(init_service.console, "print", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        init_service,
        "_prompt_choice",
        lambda *_args, **_kwargs: "custom",
    )
    monkeypatch.setattr(
        init_service,
        "_prompt_required",
        lambda prompt: (
            "https://api.example.com/v1"
            if prompt == Messages.INIT_PROMPT_CUSTOM_BASE_URL
            else "embed-model"
        ),
    )
    monkeypatch.setattr(init_service, "_prompt_api_key", lambda *_args, **_kwargs: "custom-key")

    updates = init_service._collect_remote_settings()

    assert updates == {
        "provider": "custom",
        "base_url": "https://api.example.com/v1",
        "model": "embed-model",
        "api_key": "custom-key",
    }
