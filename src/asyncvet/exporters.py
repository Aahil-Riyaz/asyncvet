"""Enterprise CI platform exporters: GitLab Code Quality, JUnit XML, and Reviewdog rdjson."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from xml.sax.saxutils import escape as _xml_escape

from asyncvet.models import AnalysisReport, Diagnostic, Severity, compute_fingerprint

_INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_DOC_BASE_URL = "https://github.com/Ammmae0x/asyncvet/blob/main/docs/rules"
_PROJECT_URL = "https://github.com/Ammmae0x/asyncvet"


def _strip_xml_invalid(text: str) -> str:
    return _INVALID_XML_CHARS_RE.sub("", text)


def _xml_attr(value: object) -> str:
    cleaned = _strip_xml_invalid(str(value))
    return _xml_escape(cleaned, {'"': "&quot;", "'": "&apos;"})


def _xml_text(value: object) -> str:
    return _xml_escape(_strip_xml_invalid(str(value)))


def _gitlab_severity(severity: Severity) -> str:
    if severity is Severity.ERROR:
        return "major"
    if severity is Severity.WARNING:
        return "minor"
    return "info"


def _rdjson_severity(severity: Severity) -> str:
    if severity is Severity.ERROR:
        return "ERROR"
    if severity is Severity.WARNING:
        return "WARNING"
    return "INFO"


def format_gitlab(report: AnalysisReport, diagnostics: Sequence[Diagnostic]) -> str:
    """Format diagnostics as a GitLab Code Quality JSON array."""
    entries: list[dict[str, object]] = []
    for diag in diagnostics:
        rel = diag.location.as_posix_rel(report.root).replace("\\", "/")
        fingerprint = diag.fingerprint or compute_fingerprint(
            rel,
            diag.rule_id,
            diag.symbol,
            diag.message,
            enclosing_qualname=diag.enclosing_qualname,
            occurrence_index=diag.occurrence_index,
        )
        description = (
            f"{diag.message} {diag.suggestion}".strip() if diag.suggestion else diag.message
        )
        entries.append(
            {
                "description": description,
                "check_name": f"{diag.rule_id} ({diag.rule_name})",
                "fingerprint": fingerprint,
                "severity": _gitlab_severity(diag.severity),
                "location": {
                    "path": rel,
                    "lines": {"begin": diag.location.line},
                },
            }
        )
    return json.dumps(entries, indent=2)


def format_junit(report: AnalysisReport, diagnostics: Sequence[Diagnostic]) -> str:
    """Format diagnostics as standard JUnit XML for CI test reports."""
    diag_list = tuple(diagnostics)
    if not diag_list:
        return "\n".join(
            [
                '<?xml version="1.0" encoding="utf-8"?>',
                '<testsuites name="asyncvet" tests="1" failures="0" errors="0">',
                '  <testsuite name="asyncvet" tests="1" failures="0" errors="0" skipped="0">',
                '    <testcase classname="asyncvet" name="async-safety-check" />',
                "  </testsuite>",
                "</testsuites>",
            ]
        )

    total = len(diag_list)
    lines: list[str] = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<testsuites name="asyncvet" tests="{total}" failures="{total}" errors="0">',
        f'  <testsuite name="asyncvet" tests="{total}" failures="{total}" errors="0" skipped="0">',
    ]
    for diag in diag_list:
        rel = diag.location.as_posix_rel(report.root).replace("\\", "/")
        case_name = f"{diag.rule_id}:{diag.location.line}:{diag.location.col} {diag.rule_name}"
        detail_parts = [
            f"Location: {rel}:{diag.location.line}:{diag.location.col}",
            f"Severity: {diag.severity.value}",
            f"Message: {diag.message}",
        ]
        if diag.symbol:
            detail_parts.append(f"Symbol: {diag.symbol}")
        if diag.call_chain:
            chain = " -> ".join(f"{hop.symbol} ({hop.kind})" for hop in diag.call_chain)
            detail_parts.append(f"Call chain: {chain}")
        if diag.suggestion:
            detail_parts.append(f"Suggestion: {diag.suggestion}")
        body = "\n".join(detail_parts)

        lines.extend(
            [
                f'    <testcase classname="{_xml_attr(rel)}" name="{_xml_attr(case_name)}">',
                f'      <failure type="{_xml_attr(diag.rule_id)}" '
                f'message="{_xml_attr(diag.message)}">{_xml_text(body)}</failure>',
                "    </testcase>",
            ]
        )

    lines.extend(["  </testsuite>", "</testsuites>"])
    return "\n".join(lines)


def format_rdjson(report: AnalysisReport, diagnostics: Sequence[Diagnostic]) -> str:
    """Format diagnostics in Reviewdog Diagnostic Format (`rdjson`)."""
    diag_list = tuple(diagnostics)
    max_sev = "INFO"
    if any(d.severity is Severity.ERROR for d in diag_list):
        max_sev = "ERROR"
    elif any(d.severity is Severity.WARNING for d in diag_list):
        max_sev = "WARNING"

    items: list[dict[str, object]] = []
    for diag in diag_list:
        rel = diag.location.as_posix_rel(report.root).replace("\\", "/")
        msg = f"{diag.message}\nFix: {diag.suggestion}" if diag.suggestion else diag.message
        pos = {"line": diag.location.line, "column": diag.location.col}
        items.append(
            {
                "message": msg,
                "location": {
                    "path": rel,
                    "range": {"start": pos, "end": pos},
                },
                "severity": _rdjson_severity(diag.severity),
                "code": {
                    "value": diag.rule_id,
                    "url": f"{_DOC_BASE_URL}/{diag.rule_id}.md",
                },
            }
        )

    payload = {
        "source": {
            "name": "asyncvet",
            "url": _PROJECT_URL,
        },
        "severity": max_sev,
        "diagnostics": items,
    }
    return json.dumps(payload, indent=2)
