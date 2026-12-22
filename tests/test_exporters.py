"""Tests for enterprise CI exporters (`gitlab`, `junit`, `rdjson`)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from asyncvet.cli import main
from asyncvet.exporters import format_gitlab, format_junit, format_rdjson
from asyncvet.models import AnalysisReport, CallHop, Category, Diagnostic, Location, Severity


def _sample_report(tmp_path: Path) -> AnalysisReport:
    src = tmp_path / "pkg" / "worker.py"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("import time\nasync def run() -> None:\n    time.sleep(1)\n", encoding="utf-8")
    diags = (
        Diagnostic(
            rule_id="AV001",
            rule_name="direct-blocking-call",
            message='Blocking <call> & "quote" \x00control',
            severity=Severity.ERROR,
            category=Category.BLOCKING_IO,
            location=Location(file=src, line=3, col=5),
            symbol="time.sleep",
            suggestion="Use `await asyncio.sleep(1)`",
            call_chain=(
                CallHop(
                    symbol="pkg.worker.run",
                    location=Location(file=src, line=2, col=1),
                    expression="async def run()",
                    kind="async",
                ),
                CallHop(
                    symbol="time.sleep",
                    location=Location(file=src, line=3, col=5),
                    expression="time.sleep(1)",
                    kind="blocking",
                ),
            ),
        ),
        Diagnostic(
            rule_id="AV005",
            rule_name="dangling-background-task",
            message="Unawaited task reference",
            severity=Severity.WARNING,
            category=Category.TASK_LIFECYCLE,
            location=Location(file=src, line=10, col=9),
            symbol="asyncio.create_task",
        ),
    )
    return AnalysisReport(diagnostics=diags, files_scanned=1, functions_indexed=1, root=tmp_path)


def test_exporters_gitlab_junit_and_rdjson_schemas_and_escaping(tmp_path: Path) -> None:
    report = _sample_report(tmp_path)

    # 1. GitLab Code Quality JSON
    gitlab_items = json.loads(format_gitlab(report, report.diagnostics))
    assert len(gitlab_items) == 2
    assert gitlab_items[0]["check_name"] == "AV001 (direct-blocking-call)"
    assert gitlab_items[0]["severity"] == "major"
    assert gitlab_items[1]["severity"] == "minor"
    assert gitlab_items[0]["location"] == {"path": "pkg/worker.py", "lines": {"begin": 3}}
    assert gitlab_items[0]["fingerprint"]

    # 2. JUnit XML (with XML-special chars and control bytes stripped cleanly)
    junit_xml = format_junit(report, report.diagnostics)
    root = ET.fromstring(junit_xml)  # noqa: S314
    assert root.tag == "testsuites"
    assert root.attrib["tests"] == "2"
    assert root.attrib["failures"] == "2"
    suite = root.find("testsuite")
    assert suite is not None
    cases = suite.findall("testcase")
    assert len(cases) == 2
    failure = cases[0].find("failure")
    assert failure is not None
    assert failure.attrib["type"] == "AV001"
    assert 'Blocking <call> & "quote"' in failure.attrib["message"]
    assert "pkg/worker.py:3:5" in (failure.text or "")

    # Empty diagnostics produces 1 passing testcase in JUnit
    clean_junit = format_junit(AnalysisReport(root=tmp_path), ())
    clean_root = ET.fromstring(clean_junit)  # noqa: S314
    assert clean_root.attrib["tests"] == "1"
    assert clean_root.attrib["failures"] == "0"
    assert clean_root.find(".//failure") is None

    # 3. Reviewdog Diagnostic Format (rdjson)
    rd = json.loads(format_rdjson(report, report.diagnostics))
    assert rd["source"]["name"] == "asyncvet"
    assert rd["severity"] == "ERROR"
    assert len(rd["diagnostics"]) == 2
    first = rd["diagnostics"][0]
    assert first["location"] == {
        "path": "pkg/worker.py",
        "range": {"start": {"line": 3, "column": 5}, "end": {"line": 3, "column": 5}},
    }
    assert first["code"]["value"] == "AV001"
    assert first["code"]["url"].endswith("/docs/rules/AV001.md")
    assert first["severity"] == "ERROR"


def test_cli_check_supports_junit_and_rdjson_formats(tmp_path: Path) -> None:
    svc = tmp_path / "svc.py"
    svc.write_text("import time\nasync def f() -> None:\n    time.sleep(0.1)\n", encoding="utf-8")

    junit_out = tmp_path / "out.junit.xml"
    assert main(["check", str(tmp_path), "--format", "junit", "--output", str(junit_out)]) == 1
    parsed_xml = ET.fromstring(junit_out.read_text(encoding="utf-8"))  # noqa: S314
    assert parsed_xml.attrib["failures"] == "1"

    rd_out = tmp_path / "out.rdjson"
    assert main(["check", str(tmp_path), "--format", "rdjson", "--output", str(rd_out)]) == 1
    parsed_rd = json.loads(rd_out.read_text(encoding="utf-8"))
    assert len(parsed_rd["diagnostics"]) == 1
    assert parsed_rd["diagnostics"][0]["code"]["value"] == "AV001"


@pytest.mark.parametrize("invalid", ["\ufffe\uffff", "\ud800\udfff"])
def test_junit_export_handles_xml_invalid_unicode(tmp_path: Path, invalid: str) -> None:
    from dataclasses import replace

    report = _sample_report(tmp_path)
    original = report.diagnostics[0]
    valid = "café / 中文 / \U0001f680"
    diag = replace(
        original,
        rule_name=f"{valid}{invalid}",
        message=f"{valid}{invalid}",
        suggestion=f"{valid}{invalid}",
    )
    output = format_junit(report, (diag,))
    # XML files must be both UTF-8 writable and accepted by CI's XML parser.
    root = ET.fromstring(output.encode("utf-8"))  # noqa: S314
    case = root.find(".//testcase")
    assert case is not None
    assert valid in case.attrib["name"]
    failure = case.find("failure")
    assert failure is not None
    assert failure.attrib["message"] == valid
    assert f"Suggestion: {valid}" in (failure.text or "")
    assert not any(ch in output for ch in invalid)
