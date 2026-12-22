"""Tests for the CI audit diff & regression comparison engine (`asyncvet.report_diff`)."""

from __future__ import annotations

import json
import re
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig
from asyncvet.formatters import format_json
from asyncvet.models import compute_fingerprint
from asyncvet.report_diff import (
    CompareError,
    ComparisonReport,
    ReportDiagnostic,
    RuleDelta,
    SeverityDelta,
    compare_report_files,
    compare_reports,
    format_compare_html,
    format_compare_json,
    format_compare_markdown,
    format_compare_text,
    load_json_report,
)


def _make_diag(
    *,
    rule_id: str = "AV001",
    rule_name: str = "blocking-call-in-async",
    severity: str = "error",
    category: str = "blocking-io",
    message: str = "Blocking call `time.sleep` inside async function.",
    file: str = "src/app.py",
    line: int = 10,
    col: int = 5,
    end_line: int | None = 10,
    end_col: int | None = 18,
    symbol: str | None = "time.sleep",
    suggestion: str | None = "Use `await asyncio.sleep(...)` instead.",
    fingerprint: str = "fp_default_0001",
) -> ReportDiagnostic:
    return ReportDiagnostic(
        rule_id=rule_id,
        rule_name=rule_name,
        severity=severity,
        category=category,
        message=message,
        file=file,
        line=line,
        col=col,
        end_line=end_line,
        end_col=end_col,
        symbol=symbol,
        suggestion=suggestion,
        fingerprint=fingerprint,
    )


def _write_report(path: Path, diagnostics: list[dict[str, Any]]) -> Path:
    payload = {
        "schema_version": "1.0",
        "tool": {"name": "asyncvet", "version": "0.4.0"},
        "summary": {"total_diagnostics": len(diagnostics)},
        "diagnostics": diagnostics,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _diag_payload(
    *,
    rule_id: str = "AV001",
    rule_name: str = "blocking-call-in-async",
    severity: str = "error",
    category: str = "blocking-io",
    message: str = "Blocking call `time.sleep` inside async function.",
    file: str = "src/app.py",
    line: int = 10,
    col: int = 5,
    end_line: int | None = 10,
    end_col: int | None = 18,
    symbol: str | None = "time.sleep",
    suggestion: str | None = "Use `await asyncio.sleep(...)` instead.",
    fingerprint: str | None = "fp_default_0001",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "rule_id": rule_id,
        "rule_name": rule_name,
        "severity": severity,
        "category": category,
        "message": message,
        "symbol": symbol,
        "suggestion": suggestion,
        "location": {
            "file": file,
            "line": line,
            "col": col,
            "end_line": end_line,
            "end_col": end_col,
        },
    }
    if fingerprint is not None:
        item["fingerprint"] = fingerprint
    return item


class TestLineShiftResilience:
    def test_line_shift_by_20_lines_stays_persisting(self) -> None:
        before = [_make_diag(line=12, end_line=12, fingerprint="fp_shift_1")]
        after = [_make_diag(line=32, end_line=32, fingerprint="fp_shift_1")]

        diff = compare_reports(before, after, before_label="main.json", after_label="pr.json")

        assert diff.has_regressions is False
        assert diff.introduced == ()
        assert diff.resolved == ()
        assert len(diff.persisting) == 1
        # Persisting must carry the `after` line number so locations reflect current code.
        assert diff.persisting[0].line == 32
        assert diff.before_total == 1
        assert diff.after_total == 1
        assert diff.net_delta == 0

    def test_end_to_end_real_asyncvet_json_line_shift(self, tmp_path: Path) -> None:
        before_dir = tmp_path / "before_repo"
        after_dir = tmp_path / "after_repo"
        before_dir.mkdir()
        after_dir.mkdir()

        base_code = "import time\n\nasync def handler() -> None:\n    time.sleep(0.1)\n"
        shifted_code = ("\n" * 20) + base_code

        (before_dir / "worker.py").write_text(base_code, encoding="utf-8")
        (after_dir / "worker.py").write_text(shifted_code, encoding="utf-8")

        cfg = AsyncVetConfig(use_cache=False)
        before_rep = analyze_paths([before_dir], config=cfg, root=before_dir)
        after_rep = analyze_paths([after_dir], config=cfg, root=after_dir)

        before_json = tmp_path / "before.json"
        after_json = tmp_path / "after.json"
        before_json.write_text(format_json(before_rep, before_rep.diagnostics), encoding="utf-8")
        after_json.write_text(format_json(after_rep, after_rep.diagnostics), encoding="utf-8")

        diff = compare_report_files(before_json, after_json)

        assert diff.has_regressions is False
        assert len(diff.introduced) == 0
        assert len(diff.resolved) == 0
        assert len(diff.persisting) == len(before_rep.diagnostics) >= 1
        assert diff.persisting[0].line == before_rep.diagnostics[0].location.line + 20


class TestPartitioningAndDeltas:
    def test_exact_partitioning_and_rule_severity_deltas(self) -> None:
        pers_before = _make_diag(
            rule_id="AV001", severity="error", file="b.py", line=5, fingerprint="fp_pers"
        )
        pers_after = _make_diag(
            rule_id="AV001", severity="error", file="b.py", line=15, fingerprint="fp_pers"
        )
        res_warn = _make_diag(
            rule_id="AV003",
            rule_name="unbounded-gather",
            severity="warning",
            file="a.py",
            line=8,
            fingerprint="fp_res_warn",
        )
        intro_err = _make_diag(
            rule_id="AV001", severity="error", file="a.py", line=20, fingerprint="fp_intro_err"
        )
        intro_info = _make_diag(
            rule_id="AV008",
            rule_name="info-hint",
            severity="info",
            file="c.py",
            line=3,
            fingerprint="fp_intro_info",
        )
        intro_custom = _make_diag(
            rule_id="AV999",
            rule_name="custom-rule",
            severity="critical",
            file="z.py",
            line=1,
            fingerprint="fp_intro_custom",
        )

        diff = compare_reports(
            [pers_before, res_warn],
            [intro_custom, pers_after, intro_info, intro_err],
            before_label="base",
            after_label="head",
        )

        assert diff.has_regressions is True
        assert diff.before_total == 2
        assert diff.after_total == 4
        assert diff.net_delta == 2

        # Deterministic sorting by (file, line, col, rule_id, fingerprint).
        assert [d.fingerprint for d in diff.introduced] == [
            "fp_intro_err",
            "fp_intro_info",
            "fp_intro_custom",
        ]
        assert [d.fingerprint for d in diff.resolved] == ["fp_res_warn"]
        assert [d.fingerprint for d in diff.persisting] == ["fp_pers"]
        assert diff.persisting[0].line == 15

        # Rule deltas sorted by rule_id.
        assert [r.rule_id for r in diff.rule_deltas] == ["AV001", "AV003", "AV008", "AV999"]
        rule_map = {r.rule_id: r for r in diff.rule_deltas}
        assert rule_map["AV001"] == RuleDelta(
            rule_id="AV001",
            before_count=1,
            after_count=2,
            introduced=1,
            resolved=0,
            persisting=1,
            delta=1,
        )
        assert rule_map["AV003"] == RuleDelta(
            rule_id="AV003",
            before_count=1,
            after_count=0,
            introduced=0,
            resolved=1,
            persisting=0,
            delta=-1,
        )
        assert rule_map["AV008"] == RuleDelta(
            rule_id="AV008",
            before_count=0,
            after_count=1,
            introduced=1,
            resolved=0,
            persisting=0,
            delta=1,
        )

        # Severity deltas ordered error, warning, info, plus custom severities sorted.
        assert [s.severity for s in diff.severity_deltas] == [
            "error",
            "warning",
            "info",
            "critical",
        ]
        sev_map = {s.severity: s for s in diff.severity_deltas}
        assert sev_map["error"] == SeverityDelta(
            severity="error",
            before_count=1,
            after_count=2,
            introduced=1,
            resolved=0,
            persisting=1,
            delta=1,
        )
        assert sev_map["warning"] == SeverityDelta(
            severity="warning",
            before_count=1,
            after_count=0,
            introduced=0,
            resolved=1,
            persisting=0,
            delta=-1,
        )
        assert sev_map["info"] == SeverityDelta(
            severity="info",
            before_count=0,
            after_count=1,
            introduced=1,
            resolved=0,
            persisting=0,
            delta=1,
        )
        assert sev_map["critical"] == SeverityDelta(
            severity="critical",
            before_count=0,
            after_count=1,
            introduced=1,
            resolved=0,
            persisting=0,
            delta=1,
        )


class TestDuplicateMultisetMatching:
    def test_one_to_two_yields_one_persisting_one_introduced(self) -> None:
        b1 = _make_diag(line=10, fingerprint="dup_fp")
        a1 = _make_diag(line=10, fingerprint="dup_fp")
        a2 = _make_diag(line=14, fingerprint="dup_fp")

        diff = compare_reports([b1], [a2, a1])

        assert diff.has_regressions is True
        assert len(diff.persisting) == 1
        assert len(diff.introduced) == 1
        assert len(diff.resolved) == 0
        assert diff.persisting[0].line == 10
        assert diff.introduced[0].line == 14
        assert diff.before_total == 1
        assert diff.after_total == 2
        assert diff.net_delta == 1

    def test_two_to_one_yields_one_persisting_one_resolved(self) -> None:
        b1 = _make_diag(line=10, fingerprint="dup_fp")
        b2 = _make_diag(line=14, fingerprint="dup_fp")
        a1 = _make_diag(line=12, fingerprint="dup_fp")

        diff = compare_reports([b2, b1], [a1])

        assert diff.has_regressions is False
        assert len(diff.persisting) == 1
        assert len(diff.introduced) == 0
        assert len(diff.resolved) == 1
        assert diff.persisting[0].line == 12
        assert diff.resolved[0].line == 14
        assert diff.before_total == 2
        assert diff.after_total == 1
        assert diff.net_delta == -1

    def test_two_to_two_yields_two_persisting(self) -> None:
        b1 = _make_diag(line=10, fingerprint="dup_fp")
        b2 = _make_diag(line=14, fingerprint="dup_fp")
        a1 = _make_diag(line=30, fingerprint="dup_fp")
        a2 = _make_diag(line=34, fingerprint="dup_fp")

        diff = compare_reports([b2, b1], [a2, a1])

        assert diff.has_regressions is False
        assert len(diff.persisting) == 2
        assert [d.line for d in diff.persisting] == [30, 34]
        assert diff.introduced == ()
        assert diff.resolved == ()
        assert diff.before_total == 2
        assert diff.after_total == 2
        assert diff.net_delta == 0


class TestFingerprintFallbackAndWindowsPaths:
    def test_missing_fingerprint_and_windows_backslashes_match_posix(self, tmp_path: Path) -> None:
        before_path = _write_report(
            tmp_path / "win_before.json",
            [
                _diag_payload(
                    file=r"src\pkg\worker.py",
                    line=10,
                    symbol="time.sleep",
                    message="Blocking call time.sleep",
                    fingerprint=None,
                )
            ],
        )
        after_path = _write_report(
            tmp_path / "posix_after.json",
            [
                _diag_payload(
                    file="./src/pkg/worker.py",
                    line=35,
                    symbol="time.sleep",
                    message="Blocking call time.sleep",
                    fingerprint="",
                )
            ],
        )

        before_loaded = load_json_report(before_path)
        after_loaded = load_json_report(after_path)
        expected_fp = compute_fingerprint(
            "src/pkg/worker.py",
            "AV001",
            "time.sleep",
            "Blocking call time.sleep",
        )

        assert before_loaded[0].file == "src/pkg/worker.py"
        assert after_loaded[0].file == "src/pkg/worker.py"
        assert before_loaded[0].fingerprint == expected_fp
        assert after_loaded[0].fingerprint == expected_fp

        diff = compare_report_files(before_path, after_path)
        assert diff.has_regressions is False
        assert len(diff.persisting) == 1
        assert diff.persisting[0].line == 35
        assert diff.introduced == ()
        assert diff.resolved == ()

    def test_direct_compare_reports_computes_fallback_when_fingerprint_empty(self) -> None:
        b = _make_diag(file=r"pkg\sub\mod.py", line=5, fingerprint="")
        a = _make_diag(file="pkg/sub/mod.py", line=25, fingerprint="   ")

        diff = compare_reports([b], [a])
        assert diff.has_regressions is False
        assert len(diff.persisting) == 1
        assert diff.introduced == ()
        assert diff.resolved == ()


class TestFormatters:
    def _sample_regression_diff(self) -> ComparisonReport:
        return compare_reports(
            [
                _make_diag(
                    rule_id="AV001",
                    severity="error",
                    file="app/core.py",
                    line=10,
                    fingerprint="fp_pers",
                ),
                _make_diag(
                    rule_id="AV003",
                    rule_name="unbounded-gather",
                    severity="warning",
                    file="app/jobs.py",
                    line=42,
                    message="Unbounded asyncio.gather",
                    symbol="asyncio.gather",
                    fingerprint="fp_res",
                ),
            ],
            [
                _make_diag(
                    rule_id="AV001",
                    severity="error",
                    file="app/core.py",
                    line=25,
                    fingerprint="fp_pers",
                ),
                _make_diag(
                    rule_id="AV002",
                    rule_name="transitive-blocking-call",
                    severity="error",
                    file="app/api.py",
                    line=77,
                    message="Transitive blocking `requests.get` | pipe\nline2",
                    symbol="requests.get",
                    suggestion="Use `httpx.AsyncClient` | non-blocking\nnow",
                    fingerprint="fp_intro",
                ),
            ],
            before_label="main | `base`\nref",
            after_label="pr | `head`",
        )

    def _sample_clean_win_diff(self) -> ComparisonReport:
        return compare_reports(
            [
                _make_diag(
                    rule_id="AV001",
                    severity="error",
                    file="app/core.py",
                    line=10,
                    fingerprint="fp_res_1",
                ),
                _make_diag(
                    rule_id="AV003",
                    severity="warning",
                    file="app/jobs.py",
                    line=20,
                    fingerprint="fp_pers_1",
                ),
            ],
            [
                _make_diag(
                    rule_id="AV003",
                    severity="warning",
                    file="app/jobs.py",
                    line=22,
                    fingerprint="fp_pers_1",
                ),
            ],
            before_label="before.json",
            after_label="after.json",
        )

    def test_format_compare_text_regression_and_clean_ascii_cp1252(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reg = self._sample_regression_diff()
        txt_ascii = format_compare_text(reg, ascii_only=True)
        txt_unicode = format_compare_text(reg, ascii_only=False)

        assert "[FAIL] REGRESSION: 1 new async diagnostic(s) introduced" in txt_ascii
        assert "+1 introduced / -1 resolved / 1 persisting" in txt_ascii
        assert "Severity Deltas:" in txt_ascii
        assert "Rule Deltas:" in txt_ascii
        assert "Introduced (+1):" in txt_ascii
        assert "Resolved (-1):" in txt_ascii
        assert "app/api.py:77:5" in txt_ascii
        assert "app/jobs.py:42:5" in txt_ascii
        # Must encode cleanly to Windows cp1252 when ASCII-only.
        txt_ascii.encode("cp1252")

        assert "\u2716 REGRESSION:" in txt_unicode
        assert "\u2192" in txt_unicode

        clean = self._sample_clean_win_diff()
        clean_ascii = format_compare_text(clean, ascii_only=True)
        clean_unicode = format_compare_text(clean, ascii_only=False)
        assert "[PASS] CLEAN: No new async regressions (-1 resolved)" in clean_ascii
        assert "+0 introduced / -1 resolved / 1 persisting" in clean_ascii
        assert "\u2714 CLEAN:" in clean_unicode
        clean_ascii.encode("cp1252")

        # Auto-detection falls back to ASCII on cp1252 stdout.
        monkeypatch.setattr("asyncvet.report_diff.sys.stdout", SimpleNamespace(encoding="cp1252"))
        auto_out = format_compare_text(clean)
        assert "[PASS] CLEAN:" in auto_out
        auto_out.encode("cp1252")

    def test_format_compare_markdown_regression_clean_and_escaping(self) -> None:
        reg = self._sample_regression_diff()
        md_reg = format_compare_markdown(reg)

        assert md_reg.startswith("## \u274c 1 new async regression(s)")
        assert "### Severity Deltas" in md_reg
        assert "### Rule Deltas" in md_reg
        assert "### Introduced Issues (1)" in md_reg
        assert "### Resolved Issues (1)" in md_reg
        assert "<details><summary>Persisting issues (1)</summary>" in md_reg
        assert "</details>" in md_reg

        # Strict Markdown escaping: pipes, backticks, and newlines must be escaped/flattened.
        assert r"\|" in md_reg
        assert r"\`" in md_reg
        # Every Markdown table row must be a single line with exact column separators.
        table_lines = [line for line in md_reg.splitlines() if line.startswith("|")]
        assert len(table_lines) >= 10
        for line in table_lines:
            assert "\r" not in line
            assert line.endswith("|")

        clean = self._sample_clean_win_diff()
        md_clean = format_compare_markdown(clean)
        assert md_clean.startswith("## \u2705 No new async regressions (-1 resolved)")
        assert "### Introduced Issues" not in md_clean
        assert "### Resolved Issues (1)" in md_clean
        assert "<details><summary>Persisting issues (1)</summary>" in md_clean

    def test_format_compare_json_structure_and_determinism(self) -> None:
        reg = self._sample_regression_diff()
        raw = format_compare_json(reg)
        parsed = json.loads(raw)

        for key in (
            "schema_version",
            "tool",
            "before",
            "after",
            "summary",
            "severity_deltas",
            "rule_deltas",
            "introduced",
            "resolved",
            "persisting",
        ):
            assert key in parsed

        assert parsed["schema_version"] == "1.0"
        assert parsed["summary"] == {
            "before_total": 2,
            "after_total": 2,
            "introduced": 1,
            "resolved": 1,
            "persisting": 1,
            "net_delta": 0,
            "has_regressions": True,
        }
        assert len(parsed["introduced"]) == 1
        assert len(parsed["resolved"]) == 1
        assert len(parsed["persisting"]) == 1
        assert parsed["introduced"][0]["location"]["file"] == "app/api.py"

        # Clean report JSON check.
        clean = self._sample_clean_win_diff()
        clean_parsed = json.loads(format_compare_json(clean))
        assert clean_parsed["summary"]["has_regressions"] is False
        assert clean_parsed["summary"]["net_delta"] == -1

        # Order independence -> identical JSON output.
        d1 = _make_diag(file="b.py", line=2, fingerprint="fp_b")
        d2 = _make_diag(file="a.py", line=1, fingerprint="fp_a")
        out_1 = format_compare_json(compare_reports([d1], [d1, d2]))
        out_2 = format_compare_json(compare_reports([d1], [d2, d1]))
        assert out_1 == out_2

    def test_format_compare_html_regression_clean_and_controls(self) -> None:
        reg = self._sample_regression_diff()
        html_reg = format_compare_html(reg)

        assert html_reg.startswith("<!DOCTYPE html>")
        assert "banner regression" in html_reg
        assert "1 new async regression(s) introduced" in html_reg
        assert 'id="themeToggle"' in html_reg
        assert 'data-theme="dark"' in html_reg
        assert "prefers-color-scheme: dark" in html_reg
        assert 'data-status-filter="introduced"' in html_reg
        assert 'data-status-filter="resolved"' in html_reg
        assert 'data-status-filter="persisting"' in html_reg
        assert "Rule Deltas" in html_reg
        assert "onclick=" not in html_reg.lower()
        assert "http://" not in html_reg
        assert "https://" not in html_reg

        clean = self._sample_clean_win_diff()
        html_clean = format_compare_html(clean)
        assert "banner clean" in html_clean
        assert "No new async regressions (-1 resolved)" in html_clean

        empty = compare_reports([], [])
        html_empty = format_compare_html(empty)
        assert "No diagnostics in either report" in html_empty


class TestXssHardening:
    def test_strict_xss_escaping_in_all_dynamic_html_fields(self) -> None:
        script_payload = "<script>alert(1)</script>"
        img_payload = '"><img src=x onerror=alert(1)>'

        evil_diag = _make_diag(
            rule_id=f"AV{script_payload}",
            rule_name=f"rule{img_payload}",
            severity=f"error{img_payload}",
            category=f"cat{script_payload}",
            message=f"Bad call {script_payload} and {img_payload}",
            file=f"src/{script_payload}/{img_payload}.py",
            line=13,
            col=7,
            symbol=f"sym{img_payload}",
            suggestion=f"Fix with {script_payload} or {img_payload}",
            fingerprint=f"fp{img_payload}",
        )

        diff = compare_reports(
            [],
            [evil_diag],
            before_label=f"before-{script_payload}",
            after_label=f"after-{img_payload}",
        )
        html_out = format_compare_html(diff)

        # Raw payloads must NEVER appear unescaped anywhere in HTML.
        assert script_payload not in html_out
        assert img_payload not in html_out
        assert "<img " not in html_out
        assert "alert(1)</script>" not in html_out

        # Escaped representations MUST appear in HTML.
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out
        assert "&quot;&gt;&lt;img src=x onerror=alert(1)&gt;" in html_out

        # Only the single static footer <script> tag may exist in the entire document.
        script_tags = re.findall(r"<script\b", html_out, flags=re.IGNORECASE)
        assert len(script_tags) == 1

        # Verify the static script contains zero dynamic payload remnants.
        script_body = html_out.split("<script>", maxsplit=1)[1]
        assert "alert(1)" not in script_body
        assert "onerror" not in script_body


class TestErrorHandlingAndValidation:
    def test_missing_file_raises_compare_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.json"
        with pytest.raises(CompareError, match="not found"):
            load_json_report(missing)

    def test_directory_path_raises_compare_error(self, tmp_path: Path) -> None:
        with pytest.raises(CompareError, match="not found"):
            load_json_report(tmp_path)

    def test_invalid_utf8_raises_compare_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad_utf8.json"
        bad.write_bytes(b"\xff\xfe\x80\x81")
        with pytest.raises(CompareError, match="Failed to read"):
            load_json_report(bad)

    def test_malformed_json_raises_compare_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "malformed.json"
        bad.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(CompareError, match="Invalid JSON"):
            load_json_report(bad)

    @pytest.mark.parametrize(
        "payload",
        [
            [],
            "not-an-object",
            {},
            {"diagnostics": "not-a-list"},
            {"diagnostics": ["not-a-dict"]},
            {
                "diagnostics": [
                    {"severity": "error", "message": "m", "location": {"file": "a.py", "line": 1}}
                ]
            },
            {
                "diagnostics": [
                    {"rule_id": "AV001", "message": "m", "location": {"file": "a.py", "line": 1}}
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "location": {"file": "a.py", "line": 1},
                    }
                ]
            },
            {"diagnostics": [{"rule_id": "AV001", "severity": "error", "message": "m"}]},
            {
                "diagnostics": [
                    {"rule_id": "AV001", "severity": "error", "message": "m", "location": "bad"}
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "message": "m",
                        "location": {"line": 1},
                    }
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "message": "m",
                        "location": {"file": "a.py"},
                    }
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "message": "m",
                        "location": {"file": "a.py", "line": True},
                    }
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "message": "m",
                        "location": {"file": "a.py", "line": -1},
                    }
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "message": "m",
                        "location": {"file": "a.py", "line": 1, "col": "x"},
                    }
                ]
            },
            {
                "diagnostics": [
                    {
                        "rule_id": "AV001",
                        "severity": "error",
                        "message": "m",
                        "location": {"file": "a.py", "line": 1},
                        "fingerprint": 123,
                    }
                ]
            },
        ],
    )
    def test_malformed_schema_raises_compare_error(self, tmp_path: Path, payload: object) -> None:
        report_path = tmp_path / "invalid_schema.json"
        report_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(CompareError):
            load_json_report(report_path)

    def test_models_are_frozen_with_slots(self) -> None:
        diag = _make_diag()
        with pytest.raises((FrozenInstanceError, AttributeError)):
            diag.line = 99  # type: ignore[misc]
        assert not hasattr(diag, "__dict__")

        diff = compare_reports([diag], [diag])
        assert not hasattr(diff, "__dict__")
        assert not hasattr(diff.rule_deltas[0], "__dict__")
        assert not hasattr(diff.severity_deltas[0], "__dict__")


@pytest.mark.parametrize(
    "payload", ["[" * 10000 + "0" + "]" * 10000, "1" * 10000], ids=["nested", "integer"]
)
def test_compare_decoder_failure_is_a_user_facing_error(tmp_path: Path, payload: str) -> None:
    from asyncvet.cli import main

    bad = tmp_path / "bad.json"
    bad.write_text(payload, encoding="utf-8")
    clean = _write_report(tmp_path / "clean.json", [])
    with pytest.raises(CompareError):
        load_json_report(bad)
    assert main(["compare", str(clean), str(bad)]) == 2
