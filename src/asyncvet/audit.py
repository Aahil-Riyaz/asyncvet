"""Async architecture scorecard, refactor-ROI simulation, and module risk ranking."""

from __future__ import annotations

import html
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig
from asyncvet.models import AnalysisReport, Diagnostic, Severity
from asyncvet.rules import RULE_MAP
from asyncvet.stats import count_inline_suppressions

_DEADLOCK_RULES = frozenset({"AV013", "AV022", "AV024"})
_BLOCKING_RULES = frozenset({"AV001", "AV002"})
_ERROR_WEIGHT = 6.0
_WARNING_WEIGHT = 1.5
_DEADLOCK_WEIGHT = 4.0
_BLOCKING_CHAIN_WEIGHT = 2.0
_SCORE_POINTS_PER_UNIT = 20.0


@dataclass(frozen=True, slots=True)
class RefactorRecommendation:
    """Highest-leverage sync helper/sink migration computed from the real call graph."""

    symbol: str
    location: str
    resolved_violations: int
    affected_entrypoints: int
    rules: tuple[str, ...]
    estimated_score_gain: float
    example_entrypoint: str


@dataclass(frozen=True, slots=True)
class ModuleRisk:
    """Per-module blocking and deadlock risk ranking."""

    module: str
    diagnostics: int
    errors: int
    blocking_fan_in: int
    deadlock_risk: int
    risk_score: float


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Executive and engineering async-readiness audit for a project."""

    score: int
    grade: str
    files_scanned: int
    functions_indexed: int
    async_functions: int
    total_diagnostics: int
    errors: int
    warnings: int
    suppressions: int
    recommendations: tuple[RefactorRecommendation, ...]
    module_risks: tuple[ModuleRisk, ...]
    rule_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "schema_version": "1.0",
            "score": self.score,
            "grade": self.grade,
            "files_scanned": self.files_scanned,
            "functions_indexed": self.functions_indexed,
            "async_functions": self.async_functions,
            "total_diagnostics": self.total_diagnostics,
            "errors": self.errors,
            "warnings": self.warnings,
            "suppressions": self.suppressions,
            "rule_counts": dict(sorted(self.rule_counts.items())),
            "recommendations": [
                {
                    "symbol": rec.symbol,
                    "location": rec.location,
                    "resolved_violations": rec.resolved_violations,
                    "affected_entrypoints": rec.affected_entrypoints,
                    "rules": list(rec.rules),
                    "estimated_score_gain": rec.estimated_score_gain,
                    "example_entrypoint": rec.example_entrypoint,
                }
                for rec in self.recommendations
            ],
            "module_risks": [
                {
                    "module": risk.module,
                    "diagnostics": risk.diagnostics,
                    "errors": risk.errors,
                    "blocking_fan_in": risk.blocking_fan_in,
                    "deadlock_risk": risk.deadlock_risk,
                    "risk_score": risk.risk_score,
                }
                for risk in self.module_risks
            ],
        }


def _grade_for(score: int) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _weight(diag: Diagnostic) -> float:
    weight = _ERROR_WEIGHT if diag.severity is Severity.ERROR else _WARNING_WEIGHT
    if diag.rule_id in _DEADLOCK_RULES:
        weight += _DEADLOCK_WEIGHT
    elif diag.rule_id in _BLOCKING_RULES:
        weight += _BLOCKING_CHAIN_WEIGHT
    return weight


def _rel_location(file: Path, line: int, root: Path) -> str:
    try:
        rel = file.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = file.as_posix()
    return f"{rel}:{line}"


def _sync_helper_label(diag: Diagnostic, root: Path) -> tuple[str, str]:
    """Return `(symbol, location)` for the nearest sync helper or the blocking sink."""
    for hop in diag.call_chain:
        if hop.kind == "sync":
            return hop.symbol, _rel_location(hop.location.file, hop.location.line, root)
    if diag.call_chain:
        hop = diag.call_chain[-1]
        return hop.symbol, _rel_location(hop.location.file, hop.location.line, root)
    label = diag.symbol or diag.rule_name
    return label, _rel_location(diag.location.file, diag.location.line, root)


def _build_recommendations(
    diagnostics: Sequence[Diagnostic],
    *,
    root: Path,
    async_functions: int,
    top_n: int,
) -> tuple[RefactorRecommendation, ...]:
    groups: dict[tuple[str, str], list[Diagnostic]] = defaultdict(list)
    for diag in diagnostics:
        if diag.rule_id not in _BLOCKING_RULES:
            continue
        symbol, location = _sync_helper_label(diag, root)
        groups[(symbol, location)].append(diag)

    denominator = max(1, async_functions)
    recs: list[RefactorRecommendation] = []
    for (symbol, location), items in groups.items():
        entrypoints = {d.enclosing_qualname or d.symbol or "?" for d in items}
        rules = tuple(sorted({d.rule_id for d in items}))
        resolved_weight = sum(_weight(d) for d in items)
        gain = round(
            min(100.0, resolved_weight * _SCORE_POINTS_PER_UNIT / denominator),
            1,
        )
        example = sorted(entrypoints)[0]
        recs.append(
            RefactorRecommendation(
                symbol=symbol,
                location=location,
                resolved_violations=len(items),
                affected_entrypoints=len(entrypoints),
                rules=rules,
                estimated_score_gain=gain,
                example_entrypoint=example,
            )
        )
    recs.sort(key=lambda r: (-r.estimated_score_gain, -r.resolved_violations, r.symbol))
    return tuple(recs[:top_n])


def _build_module_risks(
    diagnostics: Sequence[Diagnostic],
    *,
    root: Path,
    top_n: int,
) -> tuple[ModuleRisk, ...]:
    per_module: dict[str, list[Diagnostic]] = defaultdict(list)
    for diag in diagnostics:
        try:
            rel = diag.location.file.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = diag.location.file.as_posix()
        per_module[rel].append(diag)

    risks: list[ModuleRisk] = []
    for module, items in per_module.items():
        blocking = sum(1 for d in items if d.rule_id in _BLOCKING_RULES)
        deadlock = sum(1 for d in items if d.rule_id in _DEADLOCK_RULES)
        errors = sum(1 for d in items if d.severity is Severity.ERROR)
        risk = blocking * 3.0 + deadlock * 5.0 + errors * 1.0 + (len(items) - errors) * 0.25
        risks.append(
            ModuleRisk(
                module=module,
                diagnostics=len(items),
                errors=errors,
                blocking_fan_in=blocking,
                deadlock_risk=deadlock,
                risk_score=round(risk, 2),
            )
        )
    risks.sort(key=lambda r: (-r.risk_score, -r.diagnostics, r.module))
    return tuple(risks[:top_n])


def build_audit_report(
    targets: Sequence[Path],
    *,
    config: AsyncVetConfig | None = None,
    root: Path | None = None,
    jobs: int | str | None = None,
    top_n: int = 5,
    report: AnalysisReport | None = None,
) -> AuditReport:
    """Analyze *targets* and build a deterministic architecture audit scorecard."""
    if report is None:
        report = analyze_paths(targets, config=config, root=root, jobs=jobs)
    index = report._index
    project_root = root if root is not None else report.root

    async_functions = 0
    suppressions = 0
    if index is not None:
        async_functions = sum(1 for fn in index.functions.values() if fn.is_async)
        # Suppression debt uses the same accounting contract as `stats`, so the
        # scorecard and the statistics report cannot disagree on the count.
        suppressions = count_inline_suppressions(index)
    else:
        # Without an index, diagnostic owners are only a fallback estimate.
        # With an index, sync and module-level diagnostics must not inflate
        # the actual count of async functions or the score denominator.
        async_functions = len({d.enclosing_qualname for d in report.diagnostics})

    weighted = sum(_weight(d) for d in report.diagnostics)
    denominator = max(1, async_functions)
    suppression_density = suppressions / denominator
    penalty = weighted * _SCORE_POINTS_PER_UNIT / denominator + suppression_density * 10.0
    score = max(0, min(100, round(100.0 - penalty)))

    rule_counts: dict[str, int] = defaultdict(int)
    for diag in report.diagnostics:
        rule_counts[diag.rule_id] += 1

    errors = sum(1 for d in report.diagnostics if d.severity is Severity.ERROR)
    return AuditReport(
        score=score,
        grade=_grade_for(score),
        files_scanned=report.files_scanned,
        functions_indexed=report.functions_indexed,
        async_functions=async_functions,
        total_diagnostics=len(report.diagnostics),
        errors=errors,
        warnings=sum(1 for d in report.diagnostics if d.severity is Severity.WARNING),
        suppressions=suppressions,
        recommendations=_build_recommendations(
            report.diagnostics, root=project_root, async_functions=async_functions, top_n=top_n
        ),
        module_risks=_build_module_risks(
            report.diagnostics, root=project_root, top_n=max(top_n, 10)
        ),
        rule_counts=dict(rule_counts),
    )


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------


def format_audit_json(audit: AuditReport) -> str:
    """Render the audit as machine-readable JSON."""
    return json.dumps(audit.to_dict(), indent=2, sort_keys=False)


def format_audit_text(audit: AuditReport) -> str:
    """Render the audit as a compact terminal scorecard."""
    lines = [
        f"Async readiness: {audit.score}/100 (grade {audit.grade})",
        (
            f"Scanned {audit.files_scanned} files, {audit.async_functions} async functions; "
            f"{audit.errors} errors, {audit.warnings} warnings, "
            f"{audit.suppressions} inline suppressions"
        ),
    ]
    if audit.recommendations:
        lines.append("")
        lines.append("Top refactor ROI:")
        for idx, rec in enumerate(audit.recommendations, start=1):
            lines.append(
                f"  {idx}. {rec.location} {rec.symbol}: resolves {rec.resolved_violations} "
                f"violations across {rec.affected_entrypoints} async entrypoints "
                f"(estimated score gain: +{rec.estimated_score_gain:g} pts)"
            )
    if audit.module_risks:
        lines.append("")
        lines.append("Module risk ranking:")
        for risk in audit.module_risks:
            lines.append(
                f"  {risk.risk_score:5.1f}  {risk.module}  "
                f"(blocking {risk.blocking_fan_in}, deadlock {risk.deadlock_risk}, "
                f"{risk.diagnostics} diagnostics)"
            )
    return "\n".join(lines)


def format_audit_markdown(audit: AuditReport) -> str:
    """Render the audit as a Markdown scorecard."""
    lines = [
        "# Async Architecture Scorecard",
        "",
        f"**Readiness score:** {audit.score}/100 — **Grade {audit.grade}**",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Files scanned | {audit.files_scanned} |",
        f"| Async functions | {audit.async_functions} |",
        f"| Errors | {audit.errors} |",
        f"| Warnings | {audit.warnings} |",
        f"| Inline suppressions | {audit.suppressions} |",
        "",
        "## Top Refactor ROI",
        "",
    ]
    if audit.recommendations:
        lines.extend(
            [
                "| Sync helper / sink | Location | Violations | Entrypoints | Gain |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for rec in audit.recommendations:
            lines.append(
                f"| `{rec.symbol}` | `{rec.location}` | {rec.resolved_violations} | "
                f"{rec.affected_entrypoints} | +{rec.estimated_score_gain:g} |"
            )
    else:
        lines.append("No blocking refactor candidates found.")

    lines.extend(["", "## Module Risk Ranking", ""])
    if audit.module_risks:
        lines.extend(
            [
                "| Module | Risk | Blocking | Deadlock | Diagnostics |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for risk in audit.module_risks:
            lines.append(
                f"| `{risk.module}` | {risk.risk_score:g} | {risk.blocking_fan_in} | "
                f"{risk.deadlock_risk} | {risk.diagnostics} |"
            )
    else:
        lines.append("No modules at risk.")
    return "\n".join(lines)


_HTML_STYLE = """
:root { color-scheme: light dark; --bg:#f7f8fa; --fg:#1d2330; --muted:#5b6577;
  --card:#ffffff; --border:#dce1e8; --accent:#2b6cb0; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#10141c; --fg:#e6ebf2; --muted:#98a3b3; --card:#171d28;
    --border:#2a3442; --accent:#7fb3ff; }
}
* { box-sizing: border-box; }
body { margin:0; padding:2rem; background:var(--bg); color:var(--fg);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
h1 { font-size:1.5rem; margin:0 0 .25rem; }
h2 { font-size:1.1rem; margin:2rem 0 .75rem; }
.sub { color:var(--muted); margin:0 0 1.5rem; }
.badge { display:inline-block; margin-left:.5rem; padding:.15rem .7rem;
  border-radius:999px; background:var(--accent); color:#fff; font-weight:700; }
table { width:100%; border-collapse:collapse; background:var(--card); }
th, td { text-align:left; padding:.55rem .7rem; border-bottom:1px solid var(--border); }
th { color:var(--muted); font-weight:600; }
.cards { display:grid; gap:.8rem; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); }
.card { background:var(--card); border:1px solid var(--border); border-radius:10px;
  padding:.9rem 1rem; }
.card .sym { font-weight:700; word-break:break-all; }
.card .loc { color:var(--muted); font-size:.85rem; }
.card .gain { color:var(--accent); font-weight:700; margin-top:.4rem; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.9em; }
"""


def format_audit_html(audit: AuditReport) -> str:
    """Render a single-file offline HTML executive scorecard."""
    esc = html.escape
    cards: list[str] = []
    for rec in audit.recommendations:
        cards.append(
            '<div class="card">'
            f'<div class="sym"><code>{esc(rec.symbol, quote=True)}</code></div>'
            f'<div class="loc">{esc(rec.location, quote=True)}</div>'
            f"<div>Resolves {rec.resolved_violations} violations across "
            f"{rec.affected_entrypoints} async entrypoints</div>"
            f'<div class="gain">+{rec.estimated_score_gain:g} pts</div>'
            "</div>"
        )
    if not cards:
        cards.append('<div class="card">No blocking refactor candidates found.</div>')

    rows: list[str] = []
    for risk in audit.module_risks:
        rows.append(
            "<tr>"
            f"<td><code>{esc(risk.module, quote=True)}</code></td>"
            f"<td>{risk.risk_score:g}</td>"
            f"<td>{risk.blocking_fan_in}</td>"
            f"<td>{risk.deadlock_risk}</td>"
            f"<td>{risk.diagnostics}</td>"
            "</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="5">No modules at risk.</td></tr>')

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>asyncvet audit — {audit.score}/100</title>"
        f"<style>{_HTML_STYLE}</style></head><body>"
        "<h1>Async Architecture Scorecard"
        f'<span class="badge">Grade {esc(audit.grade, quote=True)}</span></h1>'
        f'<p class="sub">Readiness score {audit.score}/100 — {audit.files_scanned} files, '
        f"{audit.async_functions} async functions, {audit.errors} errors, "
        f"{audit.warnings} warnings, {audit.suppressions} suppressions</p>"
        "<h2>Top Refactor ROI</h2>"
        f'<div class="cards">{"".join(cards)}</div>'
        "<h2>Module Risk Ranking</h2>"
        "<table><thead><tr><th>Module</th><th>Risk</th><th>Blocking fan-in</th>"
        "<th>Deadlock risk</th><th>Diagnostics</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        "</body></html>"
    )


def format_audit(audit: AuditReport, fmt: str) -> str:
    """Render *audit* in `text`, `json`, `markdown`, or `html` format."""
    if fmt == "json":
        return format_audit_json(audit)
    if fmt == "markdown":
        return format_audit_markdown(audit)
    if fmt == "html":
        return format_audit_html(audit)
    return format_audit_text(audit)


def rule_weight(rule_id: str) -> float:
    """Return the scoring weight for *rule_id* (exposed for tests and tooling)."""
    spec = RULE_MAP.get(rule_id)
    if spec is None:
        return 0.0
    base = _ERROR_WEIGHT if spec.severity is Severity.ERROR else _WARNING_WEIGHT
    if rule_id in _DEADLOCK_RULES:
        base += _DEADLOCK_WEIGHT
    elif rule_id in _BLOCKING_RULES:
        base += _BLOCKING_CHAIN_WEIGHT
    return base
