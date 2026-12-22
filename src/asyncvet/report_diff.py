"""Deterministic CI audit diff and regression comparison engine for asyncvet JSON reports."""

from __future__ import annotations

import html
import json
import posixpath
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asyncvet import __version__
from asyncvet.models import compute_fingerprint

__all__ = [
    "CompareError",
    "ComparisonReport",
    "ReportDiagnostic",
    "RuleDelta",
    "SeverityDelta",
    "compare_report_files",
    "compare_reports",
    "format_compare_html",
    "format_compare_json",
    "format_compare_markdown",
    "format_compare_text",
    "load_json_report",
]

_CANONICAL_SEVERITY_ORDER: tuple[str, ...] = ("error", "warning", "info")
_KNOWN_CSS_SEVERITIES: frozenset[str] = frozenset(_CANONICAL_SEVERITY_ORDER)


class CompareError(ValueError):
    """Raised when an audit report file cannot be read, parsed, or validated."""


def _normalize_posix_path(raw: str) -> str:
    """Normalize a report file path to POSIX forward-slash form."""
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned:
        return ""
    return posixpath.normpath(cleaned)


def _supports_utf8() -> bool:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return "utf" in encoding.lower()


def _is_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _structural_key(diag: ReportDiagnostic) -> str:
    """Return the stable structural key for *diag*, computing a fallback fingerprint if absent."""
    fp = diag.fingerprint.strip()
    if fp:
        return fp
    return compute_fingerprint(
        _normalize_posix_path(diag.file),
        diag.rule_id,
        diag.symbol,
        diag.message,
    )


def _diag_sort_key(diag: ReportDiagnostic) -> tuple[str, int, int, str, str]:
    return (
        _normalize_posix_path(diag.file),
        diag.line,
        diag.col,
        diag.rule_id,
        _structural_key(diag),
    )


@dataclass(frozen=True, slots=True)
class ReportDiagnostic:
    """A normalized diagnostic loaded from an ``asyncvet check --format json`` report."""

    rule_id: str
    rule_name: str
    severity: str
    category: str
    message: str
    file: str
    line: int
    col: int = 1
    end_line: int | None = None
    end_col: int | None = None
    symbol: str | None = None
    suggestion: str | None = None
    fingerprint: str = ""

    def sort_key(self) -> tuple[str, int, int, str, str]:
        """Return a deterministic ordering key for this diagnostic."""
        return _diag_sort_key(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this diagnostic in asyncvet's canonical JSON diagnostic schema."""
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "symbol": self.symbol,
            "suggestion": self.suggestion,
            "fingerprint": _structural_key(self),
            "location": {
                "file": _normalize_posix_path(self.file),
                "line": self.line,
                "col": self.col,
                "end_line": self.end_line,
                "end_col": self.end_col,
            },
        }


@dataclass(frozen=True, slots=True)
class RuleDelta:
    """Per-rule count changes between two audit reports."""

    rule_id: str
    before_count: int
    after_count: int
    introduced: int
    resolved: int
    persisting: int
    delta: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this rule delta as a JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "before_count": self.before_count,
            "after_count": self.after_count,
            "introduced": self.introduced,
            "resolved": self.resolved,
            "persisting": self.persisting,
            "delta": self.delta,
        }


@dataclass(frozen=True, slots=True)
class SeverityDelta:
    """Per-severity count changes between two audit reports."""

    severity: str
    before_count: int
    after_count: int
    introduced: int
    resolved: int
    persisting: int
    delta: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this severity delta as a JSON-compatible dictionary."""
        return {
            "severity": self.severity,
            "before_count": self.before_count,
            "after_count": self.after_count,
            "introduced": self.introduced,
            "resolved": self.resolved,
            "persisting": self.persisting,
            "delta": self.delta,
        }


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Structured diff between a ``before`` report and an ``after`` report."""

    before_label: str
    after_label: str
    introduced: tuple[ReportDiagnostic, ...]
    resolved: tuple[ReportDiagnostic, ...]
    persisting: tuple[ReportDiagnostic, ...]
    rule_deltas: tuple[RuleDelta, ...]
    severity_deltas: tuple[SeverityDelta, ...]

    @property
    def has_regressions(self) -> bool:
        """Return ``True`` when at least one new diagnostic was introduced."""
        return len(self.introduced) > 0

    @property
    def before_total(self) -> int:
        """Total diagnostics present in the ``before`` report."""
        return len(self.persisting) + len(self.resolved)

    @property
    def after_total(self) -> int:
        """Total diagnostics present in the ``after`` report."""
        return len(self.persisting) + len(self.introduced)

    @property
    def net_delta(self) -> int:
        """Net diagnostic change (``after_total - before_total``)."""
        return self.after_total - self.before_total

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full comparison report to a machine-readable dictionary."""
        return {
            "schema_version": "1.0",
            "tool": {"name": "asyncvet", "version": __version__},
            "before": {
                "label": self.before_label,
                "total": self.before_total,
            },
            "after": {
                "label": self.after_label,
                "total": self.after_total,
            },
            "summary": {
                "before_total": self.before_total,
                "after_total": self.after_total,
                "introduced": len(self.introduced),
                "resolved": len(self.resolved),
                "persisting": len(self.persisting),
                "net_delta": self.net_delta,
                "has_regressions": self.has_regressions,
            },
            "severity_deltas": [item.to_dict() for item in self.severity_deltas],
            "rule_deltas": [item.to_dict() for item in self.rule_deltas],
            "introduced": [item.to_dict() for item in self.introduced],
            "resolved": [item.to_dict() for item in self.resolved],
            "persisting": [item.to_dict() for item in self.persisting],
        }


def _parse_optional_str(
    item: dict[str, Any],
    key: str,
    *,
    path: Path,
    index: int,
) -> str | None:
    value = item.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CompareError(f"Invalid diagnostic[{index}].{key} in {path}: expected string or null.")
    return value


def _parse_optional_int(
    location: dict[str, Any],
    key: str,
    *,
    path: Path,
    index: int,
) -> int | None:
    value = location.get(key)
    if value is None:
        return None
    if not _is_nonneg_int(value):
        raise CompareError(
            f"Invalid diagnostic[{index}].location.{key} in {path}: "
            "expected non-negative integer or null."
        )
    assert isinstance(value, int)
    return value


def load_json_report(path: Path) -> tuple[ReportDiagnostic, ...]:
    """Load and validate diagnostics from an ``asyncvet check --format json`` report file."""
    if not path.is_file():
        raise CompareError(f"Report file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CompareError(f"Failed to read report {path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except (ValueError, RecursionError) as exc:
        raise CompareError(f"Invalid JSON in report {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise CompareError(f"Invalid report schema in {path}: top-level JSON must be an object.")

    raw_diags = data.get("diagnostics")
    if not isinstance(raw_diags, list):
        raise CompareError(
            f"Invalid report schema in {path}: missing or non-list 'diagnostics' field."
        )

    diagnostics: list[ReportDiagnostic] = []
    for idx, entry in enumerate(raw_diags):
        if not isinstance(entry, dict):
            raise CompareError(f"Invalid diagnostic[{idx}] in {path}: expected JSON object.")

        rule_id = entry.get("rule_id")
        if not isinstance(rule_id, str) or not rule_id.strip():
            raise CompareError(f"Invalid diagnostic[{idx}] in {path}: missing or empty 'rule_id'.")

        raw_severity = entry.get("severity")
        if not isinstance(raw_severity, str) or not raw_severity.strip():
            raise CompareError(f"Invalid diagnostic[{idx}] in {path}: missing or empty 'severity'.")
        severity = raw_severity.strip().lower()

        message = entry.get("message")
        if not isinstance(message, str):
            raise CompareError(
                f"Invalid diagnostic[{idx}] in {path}: missing or non-string 'message'."
            )

        location = entry.get("location")
        if not isinstance(location, dict):
            raise CompareError(
                f"Invalid diagnostic[{idx}] in {path}: missing or non-object 'location'."
            )

        raw_file = location.get("file")
        if not isinstance(raw_file, str) or not raw_file.strip():
            raise CompareError(
                f"Invalid diagnostic[{idx}].location in {path}: missing or empty 'file'."
            )
        norm_file = _normalize_posix_path(raw_file)

        raw_line = location.get("line")
        if not _is_nonneg_int(raw_line):
            raise CompareError(
                f"Invalid diagnostic[{idx}].location in {path}: missing or invalid 'line' integer."
            )
        assert isinstance(raw_line, int)

        raw_col = location.get("col")
        if raw_col is None:
            col = 1
        elif _is_nonneg_int(raw_col):
            assert isinstance(raw_col, int)
            col = raw_col
        else:
            raise CompareError(
                f"Invalid diagnostic[{idx}].location in {path}: invalid 'col' integer."
            )

        end_line = _parse_optional_int(location, "end_line", path=path, index=idx)
        end_col = _parse_optional_int(location, "end_col", path=path, index=idx)

        rule_name = _parse_optional_str(entry, "rule_name", path=path, index=idx) or ""
        category = _parse_optional_str(entry, "category", path=path, index=idx) or ""
        symbol = _parse_optional_str(entry, "symbol", path=path, index=idx)
        suggestion = _parse_optional_str(entry, "suggestion", path=path, index=idx)

        raw_fp = _parse_optional_str(entry, "fingerprint", path=path, index=idx)
        if raw_fp is not None and raw_fp.strip():
            fingerprint = raw_fp.strip()
        else:
            fingerprint = compute_fingerprint(norm_file, rule_id.strip(), symbol, message)

        diagnostics.append(
            ReportDiagnostic(
                rule_id=rule_id.strip(),
                rule_name=rule_name,
                severity=severity,
                category=category,
                message=message,
                file=norm_file,
                line=raw_line,
                col=col,
                end_line=end_line,
                end_col=end_col,
                symbol=symbol,
                suggestion=suggestion,
                fingerprint=fingerprint,
            )
        )

    return tuple(diagnostics)


def compare_reports(
    before: Sequence[ReportDiagnostic],
    after: Sequence[ReportDiagnostic],
    *,
    before_label: str = "before",
    after_label: str = "after",
) -> ComparisonReport:
    """Compare *before* and *after* diagnostics using structural multiset fingerprint matching."""
    before_groups: dict[str, list[ReportDiagnostic]] = defaultdict(list)
    after_groups: dict[str, list[ReportDiagnostic]] = defaultdict(list)

    for diag in before:
        before_groups[_structural_key(diag)].append(diag)
    for diag in after:
        after_groups[_structural_key(diag)].append(diag)

    introduced: list[ReportDiagnostic] = []
    resolved: list[ReportDiagnostic] = []
    persisting: list[ReportDiagnostic] = []

    all_keys = sorted(before_groups.keys() | after_groups.keys())
    for key in all_keys:
        b_items = sorted(before_groups.get(key, ()), key=_diag_sort_key)
        a_items = sorted(after_groups.get(key, ()), key=_diag_sort_key)
        matched = min(len(b_items), len(a_items))

        # Keep the `after` items for persisting entries so line numbers reflect current code.
        persisting.extend(a_items[:matched])
        if len(a_items) > matched:
            introduced.extend(a_items[matched:])
        if len(b_items) > matched:
            resolved.extend(b_items[matched:])

    introduced.sort(key=_diag_sort_key)
    resolved.sort(key=_diag_sort_key)
    persisting.sort(key=_diag_sort_key)

    rule_deltas = _compute_rule_deltas(
        before=before,
        after=after,
        introduced=introduced,
        resolved=resolved,
        persisting=persisting,
    )
    severity_deltas = _compute_severity_deltas(
        before=before,
        after=after,
        introduced=introduced,
        resolved=resolved,
        persisting=persisting,
    )

    return ComparisonReport(
        before_label=before_label,
        after_label=after_label,
        introduced=tuple(introduced),
        resolved=tuple(resolved),
        persisting=tuple(persisting),
        rule_deltas=rule_deltas,
        severity_deltas=severity_deltas,
    )


def _compute_rule_deltas(
    *,
    before: Sequence[ReportDiagnostic],
    after: Sequence[ReportDiagnostic],
    introduced: Sequence[ReportDiagnostic],
    resolved: Sequence[ReportDiagnostic],
    persisting: Sequence[ReportDiagnostic],
) -> tuple[RuleDelta, ...]:
    before_counts: dict[str, int] = defaultdict(int)
    after_counts: dict[str, int] = defaultdict(int)
    intro_counts: dict[str, int] = defaultdict(int)
    res_counts: dict[str, int] = defaultdict(int)
    pers_counts: dict[str, int] = defaultdict(int)

    for diag in before:
        before_counts[diag.rule_id] += 1
    for diag in after:
        after_counts[diag.rule_id] += 1
    for diag in introduced:
        intro_counts[diag.rule_id] += 1
    for diag in resolved:
        res_counts[diag.rule_id] += 1
    for diag in persisting:
        pers_counts[diag.rule_id] += 1

    all_rules = sorted(
        before_counts.keys()
        | after_counts.keys()
        | intro_counts.keys()
        | res_counts.keys()
        | pers_counts.keys()
    )
    return tuple(
        RuleDelta(
            rule_id=rule_id,
            before_count=before_counts[rule_id],
            after_count=after_counts[rule_id],
            introduced=intro_counts[rule_id],
            resolved=res_counts[rule_id],
            persisting=pers_counts[rule_id],
            delta=after_counts[rule_id] - before_counts[rule_id],
        )
        for rule_id in all_rules
    )


def _compute_severity_deltas(
    *,
    before: Sequence[ReportDiagnostic],
    after: Sequence[ReportDiagnostic],
    introduced: Sequence[ReportDiagnostic],
    resolved: Sequence[ReportDiagnostic],
    persisting: Sequence[ReportDiagnostic],
) -> tuple[SeverityDelta, ...]:
    before_counts: dict[str, int] = defaultdict(int)
    after_counts: dict[str, int] = defaultdict(int)
    intro_counts: dict[str, int] = defaultdict(int)
    res_counts: dict[str, int] = defaultdict(int)
    pers_counts: dict[str, int] = defaultdict(int)

    for diag in before:
        before_counts[diag.severity] += 1
    for diag in after:
        after_counts[diag.severity] += 1
    for diag in introduced:
        intro_counts[diag.severity] += 1
    for diag in resolved:
        res_counts[diag.severity] += 1
    for diag in persisting:
        pers_counts[diag.severity] += 1

    observed = (
        before_counts.keys()
        | after_counts.keys()
        | intro_counts.keys()
        | res_counts.keys()
        | pers_counts.keys()
    )
    extra = sorted(sev for sev in observed if sev not in _CANONICAL_SEVERITY_ORDER)
    ordered = (*_CANONICAL_SEVERITY_ORDER, *extra)

    return tuple(
        SeverityDelta(
            severity=sev,
            before_count=before_counts[sev],
            after_count=after_counts[sev],
            introduced=intro_counts[sev],
            resolved=res_counts[sev],
            persisting=pers_counts[sev],
            delta=after_counts[sev] - before_counts[sev],
        )
        for sev in ordered
    )


def compare_report_files(
    before_path: Path,
    after_path: Path,
    *,
    before_label: str | None = None,
    after_label: str | None = None,
) -> ComparisonReport:
    """Load two JSON audit reports from disk and return their structural comparison."""
    before_diags = load_json_report(before_path)
    after_diags = load_json_report(after_path)
    return compare_reports(
        before_diags,
        after_diags,
        before_label=before_label if before_label is not None else before_path.as_posix(),
        after_label=after_label if after_label is not None else after_path.as_posix(),
    )


def _fmt_signed(value: int) -> str:
    if value > 0:
        return f"+{value}"
    return str(value)


def _fmt_intro(value: int) -> str:
    return f"+{value}" if value > 0 else "0"


def _fmt_res(value: int) -> str:
    return f"-{value}" if value > 0 else "0"


def format_compare_text(
    diff: ComparisonReport,
    *,
    ascii_only: bool | None = None,
) -> str:
    """Format a comparison report as a crisp, cp1252-safe terminal summary."""
    use_unicode = (not ascii_only) if ascii_only is not None else _supports_utf8()
    arrow = "\u2192" if use_unicode else "->"
    fail_mark = "\u2716" if use_unicode else "[FAIL]"
    pass_mark = "\u2714" if use_unicode else "[PASS]"

    lines: list[str] = []
    if diff.has_regressions:
        lines.append(
            f"{fail_mark} REGRESSION: {len(diff.introduced)} new async diagnostic(s) introduced"
        )
    else:
        lines.append(
            f"{pass_mark} CLEAN: No new async regressions (-{len(diff.resolved)} resolved)"
        )

    lines.append(f"Compare: {diff.before_label} {arrow} {diff.after_label}")
    lines.append(
        f"Summary: +{len(diff.introduced)} introduced / "
        f"-{len(diff.resolved)} resolved / "
        f"{len(diff.persisting)} persisting "
        f"(total: {diff.before_total} {arrow} {diff.after_total}, "
        f"net {_fmt_signed(diff.net_delta)})"
    )

    lines.append("")
    lines.append("Severity Deltas:")
    sev_w = max(8, max((len(s.severity) for s in diff.severity_deltas), default=8))
    lines.append(
        f"  {'Severity':<{sev_w}}  {'Before':>6}  {'After':>5}  "
        f"{'+Intro':>6}  {'-Res':>5}  {'Pers':>5}  {'Delta':>6}"
    )
    lines.append(
        f"  {'-' * sev_w}  {'-' * 6}  {'-' * 5}  {'-' * 6}  {'-' * 5}  {'-' * 5}  {'-' * 6}"
    )
    for sev in diff.severity_deltas:
        lines.append(
            f"  {sev.severity:<{sev_w}}  {sev.before_count:>6}  {sev.after_count:>5}  "
            f"{_fmt_intro(sev.introduced):>6}  {_fmt_res(sev.resolved):>5}  "
            f"{sev.persisting:>5}  {_fmt_signed(sev.delta):>6}"
        )

    if diff.rule_deltas:
        lines.append("")
        lines.append("Rule Deltas:")
        rule_w = max(7, max(len(r.rule_id) for r in diff.rule_deltas))
        lines.append(
            f"  {'Rule':<{rule_w}}  {'Before':>6}  {'After':>5}  "
            f"{'+Intro':>6}  {'-Res':>5}  {'Pers':>5}  {'Delta':>6}"
        )
        lines.append(
            f"  {'-' * rule_w}  {'-' * 6}  {'-' * 5}  {'-' * 6}  {'-' * 5}  {'-' * 5}  {'-' * 6}"
        )
        for rule in diff.rule_deltas:
            lines.append(
                f"  {rule.rule_id:<{rule_w}}  {rule.before_count:>6}  {rule.after_count:>5}  "
                f"{_fmt_intro(rule.introduced):>6}  {_fmt_res(rule.resolved):>5}  "
                f"{rule.persisting:>5}  {_fmt_signed(rule.delta):>6}"
            )

    if diff.introduced:
        lines.append("")
        lines.append(f"Introduced (+{len(diff.introduced)}):")
        for diag in diff.introduced:
            rel = _normalize_posix_path(diag.file)
            lines.append(
                f"  + {rel}:{diag.line}:{diag.col}: {diag.rule_id} [{diag.severity}] {diag.message}"
            )
            if diag.suggestion:
                lines.append(f"    help: {diag.suggestion}")

    if diff.resolved:
        lines.append("")
        lines.append(f"Resolved (-{len(diff.resolved)}):")
        for diag in diff.resolved:
            rel = _normalize_posix_path(diag.file)
            lines.append(
                f"  - {rel}:{diag.line}:{diag.col}: {diag.rule_id} [{diag.severity}] {diag.message}"
            )

    return "\n".join(lines)


def _md_escape(text: str) -> str:
    """Escape text for safe inclusion in a single-line GFM Markdown table cell."""
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    return cleaned.replace("|", "\\|").replace("`", "\\`")


def _md_diag_rows(diagnostics: Sequence[ReportDiagnostic]) -> list[str]:
    rows = [
        "| Severity | Rule | Location | Message |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for diag in diagnostics:
        rel = _md_escape(_normalize_posix_path(diag.file))
        loc = f"`{rel}:{diag.line}:{diag.col}`"
        msg = _md_escape(diag.message)
        if diag.suggestion:
            msg = f"{msg}<br>Suggestion: {_md_escape(diag.suggestion)}"
        rows.append(
            f"| `{_md_escape(diag.severity)}` | `{_md_escape(diag.rule_id)}` | {loc} | {msg} |"
        )
    return rows


def format_compare_markdown(diff: ComparisonReport) -> str:
    """Format a comparison report as PR-comment-ready GitHub-Flavored Markdown."""
    if diff.has_regressions:
        header = f"## \u274c {len(diff.introduced)} new async regression(s)"
    else:
        header = f"## \u2705 No new async regressions (-{len(diff.resolved)} resolved)"

    lines: list[str] = [
        header,
        "",
        (
            f"Comparing `{_md_escape(diff.before_label)}` \u2192 "
            f"`{_md_escape(diff.after_label)}` (`asyncvet v{__version__}`)"
        ),
        "",
        "| Before | After | Introduced | Resolved | Persisting | Net Delta |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {diff.before_total} | {diff.after_total} | "
            f"+{len(diff.introduced)} | -{len(diff.resolved)} | "
            f"{len(diff.persisting)} | {_fmt_signed(diff.net_delta)} |"
        ),
        "",
        "### Severity Deltas",
        "",
        "| Severity | Before | After | Introduced | Resolved | Persisting | Delta |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for sev in diff.severity_deltas:
        lines.append(
            f"| `{_md_escape(sev.severity)}` | {sev.before_count} | {sev.after_count} | "
            f"+{sev.introduced} | -{sev.resolved} | {sev.persisting} | {_fmt_signed(sev.delta)} |"
        )

    if diff.rule_deltas:
        lines.extend(
            [
                "",
                "### Rule Deltas",
                "",
                "| Rule | Before | After | Introduced | Resolved | Persisting | Delta |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rule in diff.rule_deltas:
            lines.append(
                f"| `{_md_escape(rule.rule_id)}` | {rule.before_count} | {rule.after_count} | "
                f"+{rule.introduced} | -{rule.resolved} | {rule.persisting} | "
                f"{_fmt_signed(rule.delta)} |"
            )

    if diff.introduced:
        lines.extend(["", f"### Introduced Issues ({len(diff.introduced)})", ""])
        lines.extend(_md_diag_rows(diff.introduced))

    if diff.resolved:
        lines.extend(["", f"### Resolved Issues ({len(diff.resolved)})", ""])
        lines.extend(_md_diag_rows(diff.resolved))

    lines.append("")
    lines.append(f"<details><summary>Persisting issues ({len(diff.persisting)})</summary>")
    lines.append("")
    if diff.persisting:
        lines.extend(_md_diag_rows(diff.persisting))
    else:
        lines.append("No persisting issues.")
    lines.append("")
    lines.append("</details>")

    return "\n".join(lines)


def format_compare_json(diff: ComparisonReport) -> str:
    """Format a comparison report as structured, deterministic JSON."""
    return json.dumps(diff.to_dict(), indent=2)


def _html_escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _css_sev_class(severity: str) -> str:
    return severity if severity in _KNOWN_CSS_SEVERITIES else "other"


_DIFF_HTML_STYLE = """\
:root {
  --bg: #f8fafc; --fg: #0f172a; --muted: #475569; --card: #ffffff;
  --border: #e2e8f0; --code-bg: #f1f5f9; --accent: #0f766e;
  --err: #dc2626; --warn: #d97706; --info: #2563eb; --other: #64748b;
  --intro: #dc2626; --intro-bg: #fef2f2; --intro-border: #fecaca;
  --res: #16a34a; --res-bg: #f0fdf4; --res-border: #bbf7d0;
  --pers: #64748b; --pers-bg: #f1f5f9; --pers-border: #cbd5e1;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0b1120; --fg: #e2e8f0; --muted: #94a3b8; --card: #111827;
    --border: #1e293b; --code-bg: #0f172a; --accent: #2dd4bf;
    --err: #f87171; --warn: #fbbf24; --info: #60a5fa; --other: #94a3b8;
    --intro: #f87171; --intro-bg: #3f1d24; --intro-border: #7f1d1d;
    --res: #4ade80; --res-bg: #143322; --res-border: #166534;
    --pers: #94a3b8; --pers-bg: #1e293b; --pers-border: #334155;
  }
}
:root[data-theme="dark"] {
  --bg: #0b1120; --fg: #e2e8f0; --muted: #94a3b8; --card: #111827;
  --border: #1e293b; --code-bg: #0f172a; --accent: #2dd4bf;
  --err: #f87171; --warn: #fbbf24; --info: #60a5fa; --other: #94a3b8;
  --intro: #f87171; --intro-bg: #3f1d24; --intro-border: #7f1d1d;
  --res: #4ade80; --res-bg: #143322; --res-border: #166534;
  --pers: #94a3b8; --pers-bg: #1e293b; --pers-border: #334155;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg);
  color: var(--fg);
  line-height: 1.5;
}
.wrap { max-width: 1120px; margin: 0 auto; padding: 24px 16px 48px; }
.topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  margin-bottom: 18px;
}
h1 { margin: 0 0 4px; font-size: 1.55rem; }
.sub { color: var(--muted); font-size: 0.9rem; }
.theme-btn {
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--fg);
  padding: 7px 12px;
  border-radius: 8px;
  cursor: pointer;
  font-size: 0.84rem;
  font-weight: 600;
}
.banner {
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 18px;
  font-weight: 600;
  border: 1px solid var(--border);
}
.banner.regression {
  background: var(--intro-bg);
  border-color: var(--intro-border);
  color: var(--intro);
}
.banner.clean {
  background: var(--res-bg);
  border-color: var(--res-border);
  color: var(--res);
}
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px;
  margin-bottom: 20px;
}
.kpi {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 14px;
}
.kpi .val { font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.kpi .lbl {
  color: var(--muted);
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kpi.kpi-intro .val { color: var(--intro); }
.kpi.kpi-res .val { color: var(--res); }
.kpi.kpi-pers .val { color: var(--pers); }
.panel {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
  margin-bottom: 18px;
  overflow-x: auto;
}
.panel h2 { margin: 0 0 10px; font-size: 1.05rem; }
table.delta-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
}
table.delta-table th, table.delta-table td {
  padding: 7px 10px;
  border-bottom: 1px solid var(--border);
  text-align: right;
  font-variant-numeric: tabular-nums;
}
table.delta-table th:first-child, table.delta-table td:first-child { text-align: left; }
table.delta-table tr:last-child td { border-bottom: none; }
.bar-cell { min-width: 120px; }
.bar-track {
  background: var(--code-bg);
  border-radius: 6px;
  height: 10px;
  overflow: hidden;
  display: flex;
}
.bar-intro { background: var(--intro); height: 100%; }
.bar-res { background: var(--res); height: 100%; }
.bar-pers { background: var(--pers); height: 100%; }
.num-intro { color: var(--intro); font-weight: 600; }
.num-res { color: var(--res); font-weight: 600; }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
.tab {
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--fg);
  padding: 7px 12px;
  border-radius: 999px;
  cursor: pointer;
  font-size: 0.84rem;
  font-weight: 600;
}
.tab.active { background: var(--accent); color: #042f2e; border-color: var(--accent); }
.tab.tab-introduced.active { background: var(--intro); color: #fff; border-color: var(--intro); }
.tab.tab-resolved.active { background: var(--res); color: #fff; border-color: var(--res); }
.tab.tab-persisting.active { background: var(--pers); color: #fff; border-color: var(--pers); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }
.search {
  flex: 1 1 240px;
  padding: 8px 12px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--fg);
}
.pill {
  border: 1px solid var(--border);
  background: var(--card);
  color: var(--fg);
  padding: 6px 10px;
  border-radius: 999px;
  cursor: pointer;
  font-size: 0.82rem;
}
.pill.active {
  background: var(--accent);
  color: #042f2e;
  border-color: var(--accent);
  font-weight: 600;
}
.diag-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 4px solid var(--pers);
  border-radius: 10px;
  padding: 14px 16px;
  margin-bottom: 12px;
}
.diag-card.status-introduced { border-left-color: var(--intro); }
.diag-card.status-resolved { border-left-color: var(--res); }
.diag-card.status-persisting { border-left-color: var(--pers); }
.diag-card.hidden, .empty.hidden { display: none; }
.diag-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 6px; }
.badge { padding: 2px 8px; border-radius: 6px; font-size: 0.74rem; font-weight: 700; }
.badge.status-introduced { background: var(--intro-bg); color: var(--intro); }
.badge.status-resolved { background: var(--res-bg); color: var(--res); }
.badge.status-persisting { background: var(--pers-bg); color: var(--pers); }
.badge.sev-error { background: var(--err); color: #fff; }
.badge.sev-warning { background: var(--warn); color: #111; }
.badge.sev-info { background: var(--info); color: #fff; }
.badge.sev-other { background: var(--other); color: #fff; }
.rule-tag { font-weight: 600; font-size: 0.9rem; }
.loc {
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.84rem;
  margin-left: auto;
}
.msg { margin: 4px 0 8px; }
.meta {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  font-size: 0.82rem;
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.help { font-size: 0.88rem; color: var(--muted); margin-top: 6px; }
.empty {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px;
  color: var(--muted);
}
"""

_DIFF_HTML_SCRIPT = """\
(function () {
  var statusFilter = "all";
  var sevFilter = "all";
  var query = "";
  var cards = Array.prototype.slice.call(document.querySelectorAll(".diag-card"));
  var emptyFiltered = document.getElementById("emptyFiltered");

  function applyFilters() {
    var visible = 0;
    cards.forEach(function (card) {
      var okStatus = statusFilter === "all" || card.dataset.status === statusFilter;
      var okSev = sevFilter === "all" || card.dataset.severity === sevFilter;
      var hay = card.dataset.search || "";
      var okSearch = !query || hay.indexOf(query) !== -1;
      var show = okStatus && okSev && okSearch;
      card.classList.toggle("hidden", !show);
      if (show) {
        visible += 1;
      }
    });
    if (emptyFiltered && cards.length > 0) {
      emptyFiltered.classList.toggle("hidden", visible > 0);
    }
  }

  var searchBox = document.getElementById("searchBox");
  if (searchBox) {
    searchBox.addEventListener("input", function (e) {
      query = (e.target.value || "").trim().toLowerCase();
      applyFilters();
    });
  }

  document.querySelectorAll("[data-status-filter]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll("[data-status-filter]").forEach(function (b) {
        b.classList.remove("active");
      });
      btn.classList.add("active");
      statusFilter = btn.dataset.statusFilter || "all";
      applyFilters();
    });
  });

  document.querySelectorAll("[data-sev-filter]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      document.querySelectorAll("[data-sev-filter]").forEach(function (b) {
        b.classList.remove("active");
      });
      btn.classList.add("active");
      sevFilter = btn.dataset.sevFilter || "all";
      applyFilters();
    });
  });

  var themeBtn = document.getElementById("themeToggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var root = document.documentElement;
      var current = root.getAttribute("data-theme");
      var prefersDark =
        window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      var next = current === "dark" || (!current && prefersDark) ? "light" : "dark";
      root.setAttribute("data-theme", next);
    });
  }
})();
"""


def _render_html_card(diag: ReportDiagnostic, *, status: str) -> str:
    esc = _html_escape
    rel = _normalize_posix_path(diag.file)
    loc_text = f"{rel}:{diag.line}:{diag.col}"
    sev_cls = _css_sev_class(diag.severity)
    status_label = {
        "introduced": "+ INTRODUCED",
        "resolved": "- RESOLVED",
        "persisting": "= PERSISTING",
    }[status]
    search_blob = (
        f"{status} {diag.rule_id} {diag.rule_name} {diag.severity} "
        f"{rel} {diag.message} {diag.symbol or ''} {diag.suggestion or ''}"
    ).lower()

    rule_label = (
        f"{esc(diag.rule_id)} &middot; {esc(diag.rule_name)}"
        if diag.rule_name
        else esc(diag.rule_id)
    )
    meta_bits: list[str] = []
    if diag.symbol:
        meta_bits.append(f"<span>symbol: {esc(diag.symbol)}</span>")
    if diag.category:
        meta_bits.append(f"<span>category: {esc(diag.category)}</span>")
    meta_bits.append(f"<span>fp: {esc(_structural_key(diag))}</span>")
    meta_html = f'<div class="meta">{"".join(meta_bits)}</div>'

    sugg_html = (
        f'<div class="help"><strong>Fix hint:</strong> {esc(diag.suggestion)}</div>'
        if diag.suggestion
        else ""
    )

    return (
        f'<article class="diag-card status-{esc(status)}" '
        f'data-status="{esc(status)}" '
        f'data-severity="{esc(diag.severity)}" '
        f'data-rule="{esc(diag.rule_id)}" '
        f'data-search="{esc(search_blob)}">'
        f'<header class="diag-head">'
        f'<span class="badge status-{esc(status)}">{esc(status_label)}</span>'
        f'<span class="badge sev-{sev_cls}">{esc(diag.severity.upper())}</span>'
        f'<span class="rule-tag">{rule_label}</span>'
        f'<span class="loc">{esc(loc_text)}</span>'
        f"</header>"
        f'<p class="msg">{esc(diag.message)}</p>'
        f"{meta_html}{sugg_html}"
        f"</article>"
    )


def format_compare_html(diff: ComparisonReport) -> str:
    """Format a comparison report as a self-contained, XSS-hardened offline HTML5 dashboard."""
    esc = _html_escape

    if diff.has_regressions:
        banner_cls = "regression"
        banner_text = f"{len(diff.introduced)} new async regression(s) introduced"
    else:
        banner_cls = "clean"
        banner_text = f"No new async regressions (-{len(diff.resolved)} resolved)"

    sev_rows: list[str] = []
    for sev in diff.severity_deltas:
        sev_cls = _css_sev_class(sev.severity)
        sev_rows.append(
            f"<tr>"
            f'<td><span class="badge sev-{sev_cls}">{esc(sev.severity.upper())}</span></td>'
            f"<td>{sev.before_count}</td>"
            f"<td>{sev.after_count}</td>"
            f'<td class="num-intro">+{sev.introduced}</td>'
            f'<td class="num-res">-{sev.resolved}</td>'
            f"<td>{sev.persisting}</td>"
            f"<td>{esc(_fmt_signed(sev.delta))}</td>"
            f"</tr>"
        )

    max_rule_activity = max(
        (r.introduced + r.resolved + r.persisting for r in diff.rule_deltas),
        default=1,
    )
    rule_rows: list[str] = []
    for rule in diff.rule_deltas:
        denom = max(max_rule_activity, 1)
        intro_pct = min(100, round((rule.introduced / denom) * 100))
        res_pct = min(100 - intro_pct, round((rule.resolved / denom) * 100))
        pers_pct = min(100 - intro_pct - res_pct, round((rule.persisting / denom) * 100))
        rule_rows.append(
            f"<tr>"
            f"<td><code>{esc(rule.rule_id)}</code></td>"
            f"<td>{rule.before_count}</td>"
            f"<td>{rule.after_count}</td>"
            f'<td class="num-intro">+{rule.introduced}</td>'
            f'<td class="num-res">-{rule.resolved}</td>'
            f"<td>{rule.persisting}</td>"
            f"<td>{esc(_fmt_signed(rule.delta))}</td>"
            f'<td class="bar-cell"><div class="bar-track">'
            f'<div class="bar-intro" style="width:{intro_pct}%"></div>'
            f'<div class="bar-res" style="width:{res_pct}%"></div>'
            f'<div class="bar-pers" style="width:{pers_pct}%"></div>'
            f"</div></td>"
            f"</tr>"
        )

    rule_panel_html = (
        f'<section class="panel">'
        f"<h2>Rule Deltas</h2>"
        f'<table class="delta-table">'
        f"<thead><tr>"
        f"<th>Rule</th><th>Before</th><th>After</th><th>Introduced</th>"
        f"<th>Resolved</th><th>Persisting</th><th>Delta</th><th>Distribution</th>"
        f"</tr></thead>"
        f"<tbody>{''.join(rule_rows)}</tbody>"
        f"</table></section>"
        if rule_rows
        else ""
    )

    cards: list[str] = []
    for diag in diff.introduced:
        cards.append(_render_html_card(diag, status="introduced"))
    for diag in diff.resolved:
        cards.append(_render_html_card(diag, status="resolved"))
    for diag in diff.persisting:
        cards.append(_render_html_card(diag, status="persisting"))

    total_cards = len(cards)
    empty_initial = '<div class="empty">No diagnostics in either report. Everything is clean!</div>'
    empty_filtered = (
        '<div class="empty hidden" id="emptyFiltered">'
        "No diagnostics match the active filters.</div>"
    )

    sev_filter_pills: list[str] = [
        '<button type="button" class="pill active" data-sev-filter="all">All Severities</button>'
    ]
    for sev in diff.severity_deltas:
        sev_filter_pills.append(
            f'<button type="button" class="pill" '
            f'data-sev-filter="{esc(sev.severity)}">{esc(sev.severity.title())}</button>'
        )

    return (
        f"<!DOCTYPE html>\n"
        f'<html lang="en">\n'
        f"<head>\n"
        f'<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>asyncvet Diff Report: {esc(diff.before_label)} -&gt; "
        f"{esc(diff.after_label)}</title>\n"
        f"<style>\n{_DIFF_HTML_STYLE}</style>\n"
        f"</head>\n"
        f"<body>\n"
        f'<main class="wrap">\n'
        f'  <header class="topbar">\n'
        f"    <div>\n"
        f"      <h1>asyncvet Diff Report</h1>\n"
        f'      <div class="sub">v{esc(__version__)} &middot; '
        f"{esc(diff.before_label)} &rarr; {esc(diff.after_label)}</div>\n"
        f"    </div>\n"
        f'    <button type="button" class="theme-btn" id="themeToggle" '
        f'aria-label="Toggle dark or light theme">Toggle Theme</button>\n'
        f"  </header>\n"
        f'  <div class="banner {banner_cls}">{esc(banner_text)}</div>\n'
        f'  <section class="kpis">\n'
        f'    <div class="kpi"><div class="val">{diff.before_total}</div>'
        f'<div class="lbl">Before</div></div>\n'
        f'    <div class="kpi"><div class="val">{diff.after_total}</div>'
        f'<div class="lbl">After</div></div>\n'
        f'    <div class="kpi kpi-intro"><div class="val">+{len(diff.introduced)}</div>'
        f'<div class="lbl">Introduced</div></div>\n'
        f'    <div class="kpi kpi-res"><div class="val">-{len(diff.resolved)}</div>'
        f'<div class="lbl">Resolved</div></div>\n'
        f'    <div class="kpi kpi-pers"><div class="val">{len(diff.persisting)}</div>'
        f'<div class="lbl">Persisting</div></div>\n'
        f'    <div class="kpi"><div class="val">{esc(_fmt_signed(diff.net_delta))}</div>'
        f'<div class="lbl">Net Delta</div></div>\n'
        f"  </section>\n"
        f'  <section class="panel">\n'
        f"    <h2>Severity Deltas</h2>\n"
        f'    <table class="delta-table">\n'
        f"      <thead><tr><th>Severity</th><th>Before</th><th>After</th>"
        f"<th>Introduced</th><th>Resolved</th><th>Persisting</th><th>Delta</th></tr></thead>\n"
        f"      <tbody>{''.join(sev_rows)}</tbody>\n"
        f"    </table>\n"
        f"  </section>\n"
        f"  {rule_panel_html}\n"
        f'  <section class="tabs" role="tablist" aria-label="Diff status filter">\n'
        f'    <button type="button" class="tab active" data-status-filter="all">'
        f"All ({total_cards})</button>\n"
        f'    <button type="button" class="tab tab-introduced" data-status-filter="introduced">'
        f"Introduced (+{len(diff.introduced)})</button>\n"
        f'    <button type="button" class="tab tab-resolved" data-status-filter="resolved">'
        f"Resolved (-{len(diff.resolved)})</button>\n"
        f'    <button type="button" class="tab tab-persisting" data-status-filter="persisting">'
        f"Persisting ({len(diff.persisting)})</button>\n"
        f"  </section>\n"
        f'  <section class="controls">\n'
        f'    <input class="search" id="searchBox" type="search" '
        f'placeholder="Filter by rule, file, symbol, or message...">\n'
        f"    {''.join(sev_filter_pills)}\n"
        f"  </section>\n"
        f'  <section id="diagList">\n'
        f"    {''.join(cards) if cards else empty_initial}\n"
        f"    {empty_filtered}\n"
        f"  </section>\n"
        f"</main>\n"
        f"<script>\n{_DIFF_HTML_SCRIPT}</script>\n"
        f"</body>\n"
        f"</html>"
    )
