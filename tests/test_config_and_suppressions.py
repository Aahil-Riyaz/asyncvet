"""Tests for TOML configuration loading and tokenizer-safe inline suppressions."""

from __future__ import annotations

from pathlib import Path

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.config import ConfigError, load_config, parse_inline_suppressions


def test_inline_suppressions_ignore_comments_inside_strings() -> None:
    source = """
note = "this string mentions # asyncvet: ignore and # noqa: AV001"
x = 1  # asyncvet: ignore[AV001]
y = 2  # asyncvet: ignore
z = 3  # noqa: AV002, AV005
"""
    sup = parse_inline_suppressions(source)
    assert not sup.is_suppressed(2, "AV001")
    assert sup.is_suppressed(3, "AV001")
    assert not sup.is_suppressed(3, "AV002")
    assert sup.is_suppressed(4, "AV003")
    assert sup.is_suppressed(5, "AV002")
    assert sup.is_suppressed(5, "AV005")


def test_pyproject_config_overrides_and_custom_signatures(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """
[tool.asyncvet]
max-depth = 4
fail-on = "error"
ignore = ["AV005"]
extra-blocking-calls = ["legacy_sdk.sync_call"]
safe-calls = ["time.sleep"]
offload-functions = ["custom_pool.run_sync"]
per-file-ignores = { "tests/*" = ["AV001"] }
""",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        """
import asyncio
import time
import legacy_sdk
import custom_pool

async def fn() -> None:
    time.sleep(0.1)  # marked safe in config
    legacy_sdk.sync_call()  # flagged via extra-blocking-calls
    await custom_pool.run_sync(legacy_sdk.sync_call)  # offloaded
    asyncio.create_task(asyncio.sleep(0))  # AV005 ignored
""",
        encoding="utf-8",
    )

    cfg = load_config(tmp_path)
    report = analyze_paths([tmp_path], config=cfg, root=tmp_path)
    assert [d.rule_id for d in report.diagnostics] == ["AV001"]
    assert report.diagnostics[0].symbol == "legacy_sdk.sync_call"


def test_invalid_config_raises_config_error(tmp_path: Path) -> None:
    cfg_file = tmp_path / "asyncvet.toml"
    cfg_file.write_text('fail-on = "critical"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(tmp_path, cfg_file)


def test_rule_filter_reuses_normalized_sets_without_stale_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncvet import config

    original = config.resolve_rule_id
    calls = 0

    def counted(rule: str) -> str:
        nonlocal calls
        calls += 1
        return original(rule)

    monkeypatch.setattr(config, "resolve_rule_id", counted)
    cfg = config.AsyncVetConfig(
        select=("direct-blocking-call", "AV004", "CORP991"),
        ignore=("nested_event_loop",),
        per_file_ignores={"generated/*": ("CORP991",)},
    )
    for _ in range(50):
        assert cfg.is_rule_enabled("AV001", "generated/app.py")
        assert not cfg.is_rule_enabled("CORP991", "generated/app.py")
    assert calls <= 110
    cfg.per_file_ignores["generated/*"] = ("AV001",)
    assert not cfg.is_rule_enabled("AV001", "generated/app.py")
    assert cfg.is_rule_enabled("CORP991", "generated/app.py")
    assert not cfg.is_rule_enabled("AV004", "app.py")
