"""Tests for deterministic baseline generation and debt filtering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.baseline import BaselineError, filter_by_baseline, load_baseline, write_baseline


def test_baseline_suppresses_existing_and_catches_new_debt(tmp_path: Path) -> None:
    app = tmp_path / "service.py"
    app.write_text(
        """
import time

async def old_endpoint() -> None:
    time.sleep(0.1)
""",
        encoding="utf-8",
    )

    initial = analyze_paths([tmp_path], root=tmp_path)
    assert len(initial.diagnostics) == 1

    baseline_path = tmp_path / ".asyncvet-baseline.json"
    written = write_baseline(baseline_path, initial.diagnostics, root=tmp_path)
    assert written == 1

    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["entries"][0]["file"] == "service.py"

    # Line number shift does not invalidate fingerprint
    app.write_text(
        """
# added header comment
import time

async def old_endpoint() -> None:
    time.sleep(0.1)

async def new_endpoint() -> None:
    time.sleep(0.2)
""",
        encoding="utf-8",
    )
    updated = analyze_paths([tmp_path], root=tmp_path)
    assert len(updated.diagnostics) == 2

    fingerprints = load_baseline(baseline_path)
    remaining = filter_by_baseline(updated.diagnostics, fingerprints)
    assert len(remaining) == 1
    assert remaining[0].location.line == 9


def test_load_missing_or_corrupt_baseline_raises(tmp_path: Path) -> None:
    with pytest.raises(BaselineError):
        load_baseline(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text("{not-json", encoding="utf-8")
    with pytest.raises(BaselineError):
        load_baseline(bad)


def test_baseline_line_shift_resilience_and_new_violation(tmp_path: Path) -> None:
    import json

    from asyncvet.analyzer import analyze_paths
    from asyncvet.baseline import filter_by_baseline_detailed, load_baseline, write_baseline

    src = tmp_path / "svc.py"
    src.write_text(
        "import time\n\nasync def worker() -> None:\n    time.sleep(0.5)\n",
        encoding="utf-8",
    )
    baseline_path = tmp_path / ".asyncvet-baseline.json"
    initial = analyze_paths([tmp_path], root=tmp_path)
    assert len(initial.diagnostics) == 1

    write_baseline(baseline_path, initial.diagnostics, root=tmp_path)
    payload = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert "tool_version" in payload
    assert len(payload["entries"]) == 1
    assert len(payload["entries"][0]["fingerprint"]) == 64

    # Insert 15 blank/comment lines above worker() -> line number shifts, fingerprint stays intact
    header = "\n".join(f"# comment line {i}" for i in range(15))
    src.write_text(
        f"{header}\nimport time\n\nasync def worker() -> None:\n    time.sleep(0.5)\n",
        encoding="utf-8",
    )
    entries = load_baseline(baseline_path)
    shifted = analyze_paths([tmp_path], root=tmp_path)
    res_shifted = filter_by_baseline_detailed(shifted.diagnostics, entries, root=tmp_path)
    assert res_shifted.remaining == ()
    assert res_shifted.suppressed_count == 1
    assert res_shifted.resolved_count == 0

    # Add a brand new violation in the same file -> must be caught, old stays suppressed
    src.write_text(
        f"{header}\nimport time\n\nasync def worker() -> None:\n    time.sleep(0.5)\n"
        "async def second() -> None:\n    time.sleep(1.0)\n",
        encoding="utf-8",
    )
    with_new = analyze_paths([tmp_path], root=tmp_path)
    res_new = filter_by_baseline_detailed(with_new.diagnostics, entries, root=tmp_path)
    assert len(res_new.remaining) == 1
    assert res_new.remaining[0].enclosing_qualname.endswith("second")
    assert res_new.suppressed_count == 1
    assert res_new.resolved_count == 0


def test_baseline_cli_create_status_stale_gate_and_pyproject(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from asyncvet.cli import main

    src = tmp_path / "app.py"
    src.write_text(
        "import time\n\nasync def handler() -> None:\n    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    baseline_file = tmp_path / ".asyncvet-baseline.json"
    (tmp_path / "pyproject.toml").write_text(
        '[tool.asyncvet]\nbaseline = ".asyncvet-baseline.json"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    capsys.readouterr()
    assert main(["baseline", "create", str(tmp_path), "--output", str(baseline_file)]) == 0
    assert baseline_file.is_file()

    # Check picks up baseline from pyproject.toml automatically
    assert main(["check", str(tmp_path)]) == 0

    # Status --json with zero diff
    capsys.readouterr()
    assert (
        main(["baseline", "status", str(tmp_path), "--baseline", str(baseline_file), "--json"]) == 0
    )
    status_clean = json.loads(capsys.readouterr().out)
    assert status_clean["remaining_count"] == 1
    assert status_clean["new_count"] == 0
    assert status_clean["resolved_count"] == 0

    # Fix the violation -> baseline entry becomes stale/resolved
    src.write_text(
        "import asyncio\n\nasync def handler() -> None:\n    await asyncio.sleep(0.2)\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        main(["baseline", "status", str(tmp_path), "--baseline", str(baseline_file), "--json"]) == 0
    )
    status_stale = json.loads(capsys.readouterr().out)
    assert status_stale["remaining_count"] == 0
    assert status_stale["new_count"] == 0
    assert status_stale["resolved_count"] == 1

    # --fail-on-stale-baseline must fail CI when debt has been resolved
    assert (
        main(["check", str(tmp_path), "--baseline", str(baseline_file), "--fail-on-stale-baseline"])
        == 1
    )


def test_status_new_identical_violation_has_distinct_fingerprint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from asyncvet.cli import main

    app = tmp_path / "app.py"
    original = "import time\n\nasync def worker():\n    time.sleep(0.5)\n"
    app.write_text(original, encoding="utf-8")
    baseline_path = tmp_path / ".asyncvet-baseline.json"
    monkeypatch.chdir(tmp_path)
    assert main(["baseline", "create", ".", "--output", str(baseline_path)]) == 0
    baseline_fps = load_baseline(baseline_path)
    capsys.readouterr()

    app.write_text(original + "    time.sleep(0.5)\n", encoding="utf-8")
    assert main(["baseline", "status", ".", "--baseline", str(baseline_path), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["remaining_count"] == 1
    assert status["new_count"] == 1
    new_fp = status["new"][0]["fingerprint"]
    assert new_fp not in baseline_fps

    # Its reported fingerprint must agree with a baseline generated from all live violations.
    updated = tmp_path / "updated.json"
    assert main(["baseline", "create", ".", "--output", str(updated)]) == 0
    assert load_baseline(updated) == baseline_fps | {new_fp}


@pytest.mark.parametrize(
    "payload", ["[" * 10000 + "0" + "]" * 10000, "1" * 10000], ids=["nested", "integer"]
)
def test_baseline_decoder_failure_is_a_user_facing_error(tmp_path: Path, payload: str) -> None:
    from asyncvet.cli import main

    bad = tmp_path / "bad.json"
    bad.write_text(payload, encoding="utf-8")
    with pytest.raises(BaselineError):
        load_baseline(bad)
    assert main(["check", str(tmp_path), "--baseline", str(bad)]) == 2
