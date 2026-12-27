"""End-to-end tests for baselines combined with Git-scoped and partial checks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from asyncvet.baseline import BaselineEntry, checked_entry_matcher, load_baseline
from asyncvet.cli import main

HEADER = "import time\n\nasync def worker():\n"
SLEEP = "    time.sleep(0.5)\n"
NOTE = "    print('note')\n"
BASELINE = ".asyncvet-baseline.json"
SCOPES = ("lines", "files", "impact")


def _git(repo: Path, *args: str) -> None:
    git_exe = shutil.which("git")
    assert git_exe is not None
    subprocess.run([git_exe, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _git(tmp_path, "init")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "AsyncVet Test")
    _git(tmp_path, "config", "core.autocrlf", "false")
    monkeypatch.chdir(tmp_path)
    _write(tmp_path, "app.py", HEADER + SLEEP)
    _write(tmp_path, "other.py", HEADER.replace("worker", "other") + SLEEP)
    _git(tmp_path, "add", "app.py", "other.py")
    _git(tmp_path, "commit", "-m", "initial")
    assert main(["baseline", "create", ".", "--output", BASELINE]) == 0
    return tmp_path


def _write(repo: Path, name: str, source: str) -> None:
    (repo / name).write_text(source, encoding="utf-8", newline="\n")


def _check(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, list[int], dict[str, Any]]:
    capsys.readouterr()
    rc = main(["check", *args, "--format", "json"])
    data = json.loads(capsys.readouterr().out)
    return rc, [d["location"]["line"] for d in data["diagnostics"]], data["summary"]


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize(
    ("body", "new_line"),
    [(SLEEP + NOTE + SLEEP, 6), (SLEEP + NOTE + SLEEP, 4)],
    ids=["appended", "prepended"],
)
def test_added_duplicate_is_reported_on_its_changed_line(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    body: str,
    new_line: int,
    scope: str,
    committed: bool,
    cache: bool,
) -> None:
    # Commit the note on the side that makes the diff add only the other call.
    _write(repo, "app.py", HEADER + (SLEEP + NOTE if new_line == 6 else NOTE + SLEEP))
    _git(repo, "commit", "-am", "note")
    _write(repo, "app.py", HEADER + body)
    _git(repo, "add", "app.py")
    if committed:
        _git(repo, "commit", "-m", "duplicate")
    git_args = ["--since", "HEAD~1"] if committed else ["--staged"]
    cache_args = ["--cache-dir", str(repo / ".cache")] if cache else ["--no-cache"]
    args = [".", "--baseline", BASELINE, "--fail-on-stale-baseline", *cache_args]

    for _ in range(2 if cache else 1):
        rc, lines, summary = _check(capsys, *args, *git_args, "--diff-scope", scope)
        assert (rc, lines) == (1, [new_line])
        assert summary["baselined_suppressed"] == (1 if scope == "files" else 0)
        assert summary["baselined_resolved"] == 0

    rc, lines, summary = _check(capsys, *args)
    assert (rc, lines) == (1, [6])
    assert summary["baselined_suppressed"] == 2


@pytest.mark.parametrize("scope", SCOPES)
def test_moved_or_shifted_debt_is_not_reported(
    repo: Path, capsys: pytest.CaptureFixture[str], scope: str
) -> None:
    _write(repo, "app.py", "# shifted\n" + HEADER + NOTE + SLEEP)
    _git(repo, "add", "app.py")
    args = [".", "--baseline", BASELINE, "--staged", "--diff-scope", scope, "--no-cache"]
    rc, lines, summary = _check(capsys, *args, "--fail-on-stale-baseline")
    assert (rc, lines) == (0, [])
    assert summary["baselined_resolved"] == 0


def test_changed_since_does_not_resolve_unselected_debt(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(repo, "app.py", HEADER + SLEEP + SLEEP)
    rc, lines, summary = _check(
        capsys, ".", "--baseline", BASELINE, "--changed-since", "HEAD", "--no-cache"
    )
    assert (rc, lines) == (1, [5])
    assert summary["baselined_resolved"] == 0


def test_removed_finding_is_resolved_in_git_scope(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(repo, "app.py", HEADER + NOTE)
    _git(repo, "add", "app.py")
    args = [".", "--baseline", BASELINE, "--staged", "--diff-scope", "lines", "--no-cache"]
    assert _check(capsys, *args)[2]["baselined_resolved"] == 1
    assert _check(capsys, *args, "--fail-on-stale-baseline")[0] == 1


def test_partial_path_scan_only_resolves_scanned_files(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["app.py", "--baseline", BASELINE, "--fail-on-stale-baseline", "--no-cache"]
    rc, _, summary = _check(capsys, *args)
    assert (rc, summary["baselined_suppressed"], summary["baselined_resolved"]) == (0, 1, 0)

    capsys.readouterr()
    assert main(["baseline", "status", "app.py", "--baseline", BASELINE, "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert (status["remaining_count"], status["resolved_count"]) == (1, 0)

    _write(repo, "app.py", HEADER + NOTE)
    rc, _, summary = _check(capsys, *args)
    assert (rc, summary["baselined_resolved"]) == (1, 1)

    # A file that no longer parses was not checked, so its debt is not resolved.
    _write(repo, "app.py", HEADER + "    (\n")
    rc, _, summary = _check(capsys, *args)
    assert (rc, summary["baselined_resolved"]) == (0, 0)


def test_deleted_file_is_resolved(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (repo / "other.py").unlink()
    _, _, summary = _check(capsys, ".", "--baseline", BASELINE, "--no-cache")
    assert summary["baselined_resolved"] == 1


def test_scoped_baseline_keeps_full_occurrence_identity(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(repo, "app.py", HEADER + SLEEP + SLEEP)
    _git(repo, "add", "app.py")
    scoped = [".", "--staged", "--diff-scope", "lines", "--no-cache"]
    for name in ("scoped.json", "again.json"):
        assert main(["check", *scoped, "--generate-baseline", name]) == 0
    assert (repo / "scoped.json").read_bytes() == (repo / "again.json").read_bytes()
    assert main(["check", ".", "--no-cache", "--generate-baseline", "full.json"]) == 0
    assert len(load_baseline(repo / "scoped.json")) == 1
    assert load_baseline(repo / "scoped.json") < load_baseline(repo / "full.json")

    # Line 5 is baselined, line 4 is not.
    rc, lines, summary = _check(capsys, "app.py", "--baseline", "scoped.json", "--no-cache")
    assert (rc, lines, summary["baselined_suppressed"]) == (1, [4], 1)
    assert _check(capsys, *scoped, "--baseline", "scoped.json")[:2] == (0, [])

    _write(repo, "app.py", HEADER + SLEEP * 3)
    _git(repo, "commit", "-am", "two")
    _write(repo, "app.py", HEADER + SLEEP * 3 + NOTE + SLEEP)
    _git(repo, "add", "app.py")
    assert _check(capsys, *scoped, "--baseline", "scoped.json")[:2] == (1, [8])


def test_legacy_fingerprints_work_in_git_scope(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    main(["check", ".", "--format", "json", "--no-cache"])
    diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
    entries = [{"fingerprint": d["fingerprint"]} for d in diagnostics]
    legacy = {"schema_version": "1.0", "entries": entries}
    (repo / "legacy.json").write_text(json.dumps(legacy), encoding="utf-8")

    _write(repo, "app.py", HEADER + SLEEP + SLEEP)
    _git(repo, "add", "app.py")
    args = [".", "--baseline", "legacy.json", "--staged", "--diff-scope", "lines", "--no-cache"]
    rc, lines, summary = _check(capsys, *args)
    assert (rc, lines, summary["baselined_resolved"]) == (1, [5], 0)


@pytest.mark.parametrize(
    "file",
    ["a\x00b.py", "a" * 40_000, "a/" * 20_000, "//192.0.2.1/share/x.py", "C:/x.py", "\ud800.py"],
    ids=["nul", "long", "deep", "network", "absolute", "surrogate"],
)
def test_entry_paths_never_reach_the_filesystem(
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    file: str,
) -> None:
    entries = [{"fingerprint": "gone", "rule_id": "AV001", "file": file}]
    (repo / "odd.json").write_text(json.dumps({"entries": entries}), encoding="utf-8")
    real_resolve = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        assert file not in path.as_posix()
        return real_resolve(path, strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    # The file is outside app.py, so a scan of app.py does not resolve the entry.
    rc, _, summary = _check(capsys, "app.py", "--baseline", "odd.json", "--no-cache")
    assert (rc, summary["baselined_resolved"]) == (1, 0)
    assert main(["baseline", "status", "app.py", "--baseline", "odd.json", "--json"]) == 0


def test_partial_scan_resolves_each_target_once(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    real_resolve = Path.resolve

    def resolve(path: Path, strict: bool = False) -> Path:
        nonlocal calls
        calls += 1
        return real_resolve(path, strict)

    monkeypatch.setattr(Path, "resolve", resolve)
    targets = [repo / f"m{i}.py" for i in range(20)]
    was_checked = checked_entry_matcher(targets, root=repo, unparsed=[repo / "m1.py"])
    entries = [BaselineEntry("fp", "AV001", f"m{i}.py", "", None, "") for i in range(200)]
    assert [e.file for e in entries if was_checked(e)] == [f"m{i}.py" for i in range(20) if i != 1]
    assert calls <= len(targets) + 2


def test_target_prefixes_match_whole_path_segments(repo: Path) -> None:
    was_checked = checked_entry_matcher([repo / "pkg"], root=repo)

    def checked(file: str) -> bool:
        return was_checked(BaselineEntry("fp", "AV001", file, "", None, ""))

    assert checked("pkg/a.py")
    assert checked("pkg")
    assert checked("other/../pkg/a.py")
    assert checked((repo.resolve() / "pkg" / "a.py").as_posix())
    assert checked("")
    assert not checked("pkg2/a.py")
    assert not checked("pkg/../a.py")
    if os.name == "nt":
        assert checked("PKG/A.py")
