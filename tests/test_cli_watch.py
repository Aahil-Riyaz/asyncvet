"""Tests for the check command's stdlib file watcher."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from asyncvet import cli
from asyncvet.config import AsyncVetConfig


def test_watch_checks_only_changed_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    ignored = src / "ignored"
    ignored.mkdir()
    config = tmp_path / "asyncvet.toml"
    config.write_text('include = ["src"]\nexclude = ["ignored"]\n', encoding="utf-8")
    source = src / "task.py"
    source.write_text("pass\n", encoding="utf-8")
    added = src / "added.py"
    snapshots: list[tuple[str, ...]] = []
    options: list[tuple[str, ...]] = []
    calls = 0

    def check_once(args, targets, config, project_root):
        assert args.format == "json"
        assert args.statistics
        assert targets == (Path("src"),)
        assert config.use_cache
        options.append((*config.select, *config.ignore))
        snapshots.append(
            tuple(p.name for p in cli.discover_python_files(targets, project_root, config))
        )
        return 1  # Diagnostic failures do not end the watch.

    def sleep(interval: float) -> None:
        nonlocal calls
        assert interval == 0.25
        calls += 1
        if calls == 1:
            (ignored / "not_watched.py").write_text("pass\n", encoding="utf-8")
        elif calls == 2:
            original = source.stat()
            os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns + 2_000_000_000))
        elif calls == 3:
            original = source.stat()
            source.write_text("pass  # resized\n", encoding="utf-8")
            os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        elif calls == 4:
            added.write_text("pass\n", encoding="utf-8")
        elif calls == 5:
            source.unlink()
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_check_once", check_once, raising=False)
    monkeypatch.setattr("time.sleep", sleep)
    assert (
        cli.main(
            [
                "check",
                "--watch",
                "--watch-interval",
                "0.25",
                "--config",
                str(config),
                "--format",
                "json",
                "--statistics",
                "--select",
                "AV001,AV002",
                "--ignore",
                "AV002",
            ]
        )
        == 0
    )
    assert snapshots == [
        ("task.py",),
        ("task.py",),
        ("task.py",),
        ("added.py", "task.py"),
        ("added.py",),
    ]
    assert options == [("AV001", "AV002", "AV002")] * 5


def test_watch_reports_when_explicit_file_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "task.py"
    source.write_text("import time\n\nasync def task():\n    time.sleep(1)\n", encoding="utf-8")
    reports = []

    def sleep(_interval: float) -> None:
        reports.append(json.loads(capsys.readouterr().out))
        if len(reports) == 1:
            source.unlink()
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr("time.sleep", sleep)
    assert cli.main(["check", str(source), "--watch", "--no-cache", "--format", "json"]) == 0
    assert len(reports[0]["diagnostics"]) == 1
    assert reports[1]["diagnostics"] == []


def test_watch_detects_same_size_mtime_content_change(
    tmp_path: Path,
) -> None:
    source = tmp_path / "task.py"
    original = b"import time\n"
    replacement = b"import xyzx\n"
    assert len(original) == len(replacement)
    source.write_bytes(original)
    original_stat = source.stat()
    config = AsyncVetConfig()
    before = cli._watch_snapshot((source,), config, tmp_path)
    source.write_bytes(replacement)
    os.utime(
        source,
        ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
    )
    after = cli._watch_snapshot((source,), config, tmp_path)
    assert before != after


@pytest.mark.parametrize("interval", ["-1", "0", "inf", "nan"])
def test_watch_rejects_invalid_interval(interval: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", "--watch", "--watch-interval", interval])
    assert exc.value.code == 2
    assert "positive finite number" in capsys.readouterr().err


@pytest.mark.parametrize("incompatible", [["--fix"], ["--generate-baseline", "baseline.json"]])
def test_watch_rejects_write_actions(
    tmp_path: Path,
    incompatible: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["check", str(tmp_path), "--watch", *incompatible]) == 2
    assert "--watch cannot be combined" in capsys.readouterr().err
    assert not (tmp_path / "baseline.json").exists()


def test_watch_detects_source_added_during_initial_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scans: list[list[str]] = []
    polls = 0

    def check_once(args, targets, config, project_root):
        scans.append([p.name for p in cli.discover_python_files(targets, project_root, config)])
        if len(scans) == 1:
            (tmp_path / "new.py").write_text("pass\n", encoding="utf-8")
        return 0

    def sleep(_interval: float) -> None:
        nonlocal polls
        polls += 1
        if polls == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_check_once", check_once)
    monkeypatch.setattr("time.sleep", sleep)
    assert cli.main(["check", str(tmp_path), "--watch"]) == 0
    assert scans == [[], ["new.py"]]
