"""Project-wide async adoption metrics, hotspot ranking, and suppression density stats."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from asyncvet.indexer import FunctionInfo, ProjectIndex
from asyncvet.models import AnalysisReport, Diagnostic, Location, Severity
from asyncvet.plugins import parse_custom_inline_suppressions

_CALL_NAME_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*\(")


@dataclass(frozen=True, slots=True)
class BlockingHotspot:
    """Aggregated blocking sink or shared synchronous helper hotspot."""

    name: str
    kind: str  # "sync_helper" | "blocking_sink"
    count: int
    rule_ids: tuple[str, ...]
    sample_location: str = ""


@dataclass(frozen=True, slots=True)
class ProjectStats:
    """Aggregated codebase metrics derived from an `AnalysisReport` and `ProjectIndex`."""

    files_scanned: int
    total_functions: int
    async_functions: int
    sync_functions: int
    async_ratio_pct: float
    max_blocking_depth: int
    total_diagnostics: int
    by_severity: dict[str, int]
    by_rule: dict[str, int]
    top_sync_helper_hotspots: tuple[BlockingHotspot, ...]
    top_blocking_sink_hotspots: tuple[BlockingHotspot, ...]
    suppression_count: int
    suppression_density: float


@dataclass(slots=True)
class _HotspotAccumulator:
    count: int = 0
    rule_ids: set[str] = field(default_factory=set)
    sample_location: str = ""


def _format_loc(loc: Location, root: Path) -> str:
    return f"{loc.as_posix_rel(root)}:{loc.line}"


class _SyncFunctionLookup:
    """Lazily bucket sync functions by file and memoize repeated sink locations."""

    def __init__(self, index: ProjectIndex, root: Path) -> None:
        self._index = index
        self._root = root
        self._by_file: dict[str | Path, dict[int, FunctionInfo]] | None = None
        self._memo: dict[tuple[Path, int], FunctionInfo | None] = {}

    def _build(self) -> dict[str | Path, dict[int, FunctionInfo]]:
        groups: dict[str | Path, dict[int, FunctionInfo]] = {}
        for order, fn in enumerate(self._index.functions.values()):
            if not fn.is_async:
                groups.setdefault(fn.rel_posix, {})[order] = fn
                groups.setdefault(fn.file, {})[order] = fn
        return groups

    def find(self, loc: Location) -> FunctionInfo | None:
        key = (loc.file, loc.line)
        if key in self._memo:
            return self._memo[key]
        if self._by_file is None:
            self._by_file = self._build()
        # Preserve insertion-order tie breaking and both historical file matches.
        rel_target = loc.as_posix_rel(self._root)
        candidates = self._by_file.get(rel_target, {}) | self._by_file.get(loc.file, {})
        best: FunctionInfo | None = None
        best_span = 10**9
        for _, fn in sorted(candidates.items()):
            end_line = getattr(fn.node, "end_lineno", None) if fn.node is not None else None
            if end_line is not None:
                if fn.line <= loc.line <= end_line:
                    span = end_line - fn.line
                    if span < best_span:
                        best = fn
                        best_span = span
            elif fn.line <= loc.line:
                distance = loc.line - fn.line
                if distance < best_span:
                    best = fn
                    best_span = distance
        self._memo[key] = best
        return best


def _extract_callee_from_expression(expression: str) -> str:
    stripped = expression.strip()
    match = _CALL_NAME_RE.match(stripped)
    if match:
        return match.group(1)
    return stripped


def _extract_sync_helpers(
    diag: Diagnostic,
    lookup: _SyncFunctionLookup | None,
    root: Path,
) -> list[tuple[str, str]]:
    if not diag.call_chain:
        return []

    helpers: list[tuple[str, str]] = []
    seen: set[str] = set()

    for hop in diag.call_chain:
        if hop.kind == "sync" and hop.symbol and hop.symbol not in seen:
            seen.add(hop.symbol)
            helpers.append((hop.symbol, _format_loc(hop.location, root)))

    terminal = diag.call_chain[-1]
    if diag.rule_id == "AV002" and terminal.kind == "blocking":
        if lookup is not None:
            enclosing_fn = lookup.find(terminal.location)
            if enclosing_fn is not None and enclosing_fn.qualname not in seen:
                seen.add(enclosing_fn.qualname)
                helpers.append(
                    (
                        enclosing_fn.qualname,
                        f"{enclosing_fn.rel_posix}:{enclosing_fn.line}",
                    )
                )
        elif not helpers and diag.call_chain[0].kind == "async":
            callee = _extract_callee_from_expression(diag.call_chain[0].expression)
            if callee and callee not in seen:
                seen.add(callee)
                helpers.append((callee, _format_loc(terminal.location, root)))

    return helpers


def count_inline_suppressions(index: ProjectIndex) -> int:
    """Return the number of active inline suppression directives in *index*.

    This is the single accounting contract shared by `stats` and `audit`:

    * one directive counts once per distinct rule id it names, so a repeated id
      such as `# asyncvet: ignore[AV001, av001]` counts once and
      `# asyncvet: ignore[AV001, AV002]` counts twice;
    * a bare `# asyncvet: ignore` (ignore-all) counts once for its line, and
      rule-specific directives on that same line are not counted again;
    * both `# asyncvet: ignore[...]` and `# noqa: AVxxx` directives are debt, and
      they are merged per line when both appear; a `noqa` code that is not an
      asyncvet rule id (for example `E501`) is not counted;
    * custom rule ids (for example `CORP001`) count exactly like built-in ids.

    Counting therefore never depends on whether a directive actually hid a
    diagnostic; that is the separate used/unused view of the suppression audit.
    """
    total = 0
    for mod in index.modules.values():
        ignore_all = set(mod.suppressions.ignore_all_lines)
        by_line: dict[int, set[str]] = {
            line: set(rules) for line, rules in mod.suppressions.ignore_rules_by_line.items()
        }
        if mod.source:
            custom = parse_custom_inline_suppressions(mod.source)
            ignore_all.update(custom.ignore_all_lines)
            for line, rules in custom.ignore_rules_by_line.items():
                by_line.setdefault(line, set()).update(rules)

        total += len(ignore_all)
        for line, rule_set in by_line.items():
            if line not in ignore_all:
                total += len(rule_set)
    return total


def _finalize_hotspots(
    accumulators: dict[str, _HotspotAccumulator],
    kind: str,
    top_n: int,
) -> tuple[BlockingHotspot, ...]:
    if top_n <= 0 or not accumulators:
        return ()
    ordered = sorted(
        accumulators.items(),
        key=lambda item: (-item[1].count, item[0]),
    )[:top_n]
    return tuple(
        BlockingHotspot(
            name=name,
            kind=kind,
            count=acc.count,
            rule_ids=tuple(sorted(acc.rule_ids)),
            sample_location=acc.sample_location,
        )
        for name, acc in ordered
    )


def compute_project_stats(
    report: AnalysisReport,
    project_index: ProjectIndex | None = None,
    call_graph: Any = None,
    *,
    suppression_count: int | None = None,
    top_n: int = 10,
) -> ProjectStats:
    """Compute codebase adoption metrics, blocking hotspots, and suppression density."""
    _ = call_graph  # Reserved for future call-graph edge metrics.
    resolved_index = (
        project_index
        if project_index is not None
        else (report._index if isinstance(report._index, ProjectIndex) else None)
    )

    lookup = (
        _SyncFunctionLookup(resolved_index, report.root) if resolved_index is not None else None
    )

    files_scanned = report.files_scanned
    if files_scanned == 0 and resolved_index is not None:
        files_scanned = resolved_index.files_scanned or len(resolved_index.modules)

    if resolved_index is not None:
        total_functions = len(resolved_index.functions)
        async_functions = sum(1 for fn in resolved_index.functions.values() if fn.is_async)
        sync_functions = total_functions - async_functions
    else:
        total_functions = report.functions_indexed
        async_functions = 0
        sync_functions = total_functions

    async_ratio_pct = (async_functions / total_functions) * 100.0 if total_functions > 0 else 0.0

    by_severity: dict[str, int] = {s.value: 0 for s in Severity}
    rule_counts: dict[str, int] = {}
    max_blocking_depth = 0
    sink_accs: dict[str, _HotspotAccumulator] = {}
    helper_accs: dict[str, _HotspotAccumulator] = {}

    for diag in report.diagnostics:
        sev_key = diag.severity.value
        by_severity[sev_key] = by_severity.get(sev_key, 0) + 1
        rule_counts[diag.rule_id] = rule_counts.get(diag.rule_id, 0) + 1

        chain_len = len(diag.call_chain)
        if chain_len > max_blocking_depth:
            max_blocking_depth = chain_len

        if diag.rule_id in {"AV001", "AV002"}:
            sink_name = diag.symbol or (diag.call_chain[-1].symbol if diag.call_chain else "")
            if sink_name:
                sink_loc = (
                    _format_loc(diag.call_chain[-1].location, report.root)
                    if diag.call_chain
                    else _format_loc(diag.location, report.root)
                )
                sink_acc = sink_accs.setdefault(sink_name, _HotspotAccumulator())
                sink_acc.count += 1
                sink_acc.rule_ids.add(diag.rule_id)
                if not sink_acc.sample_location:
                    sink_acc.sample_location = sink_loc

        if diag.call_chain and (
            diag.rule_id == "AV002" or any(h.kind == "sync" for h in diag.call_chain)
        ):
            for helper_name, helper_loc in _extract_sync_helpers(diag, lookup, report.root):
                helper_acc = helper_accs.setdefault(helper_name, _HotspotAccumulator())
                helper_acc.count += 1
                helper_acc.rule_ids.add(diag.rule_id)
                if not helper_acc.sample_location:
                    helper_acc.sample_location = helper_loc

    by_rule = dict(sorted(rule_counts.items(), key=lambda item: (-item[1], item[0])))

    if suppression_count is not None:
        effective_suppressions = max(0, suppression_count)
    elif resolved_index is not None:
        effective_suppressions = count_inline_suppressions(resolved_index)
    else:
        effective_suppressions = 0

    total_diagnostics = len(report.diagnostics)
    suppression_density = effective_suppressions / max(
        1, total_diagnostics + effective_suppressions
    )

    return ProjectStats(
        files_scanned=files_scanned,
        total_functions=total_functions,
        async_functions=async_functions,
        sync_functions=sync_functions,
        async_ratio_pct=async_ratio_pct,
        max_blocking_depth=max_blocking_depth,
        total_diagnostics=total_diagnostics,
        by_severity=by_severity,
        by_rule=by_rule,
        top_sync_helper_hotspots=_finalize_hotspots(helper_accs, "sync_helper", top_n),
        top_blocking_sink_hotspots=_finalize_hotspots(sink_accs, "blocking_sink", top_n),
        suppression_count=effective_suppressions,
        suppression_density=suppression_density,
    )


def format_stats_text(stats: ProjectStats) -> str:
    """Format `ProjectStats` as a concise human-readable report."""
    lines: list[str] = [
        "asyncvet Project Statistics",
        "=" * 27,
        f"Files scanned:        {stats.files_scanned}",
        (
            f"Functions indexed:    {stats.total_functions} "
            f"(async: {stats.async_functions}, sync: {stats.sync_functions}, "
            f"async ratio: {stats.async_ratio_pct:.1f}%)"
        ),
        (
            f"Diagnostics:          {stats.total_diagnostics} "
            f"(error: {stats.by_severity.get('error', 0)}, "
            f"warning: {stats.by_severity.get('warning', 0)}, "
            f"info: {stats.by_severity.get('info', 0)})"
        ),
        f"Max blocking depth:   {stats.max_blocking_depth}",
        (
            f"Suppressions:         {stats.suppression_count} "
            f"(density: {stats.suppression_density:.2%})"
        ),
    ]

    if stats.by_rule:
        lines.append("")
        lines.append("Diagnostics by Rule:")
        for rule_id, count in stats.by_rule.items():
            lines.append(f"  {rule_id:<12} {count}")

    if stats.top_sync_helper_hotspots:
        lines.append("")
        lines.append("Top Shared Sync Helper Hotspots:")
        for hotspot in stats.top_sync_helper_hotspots:
            loc_suffix = f" ({hotspot.sample_location})" if hotspot.sample_location else ""
            rules = ", ".join(hotspot.rule_ids)
            lines.append(f"  {hotspot.name} [{rules}]: {hotspot.count}{loc_suffix}")

    if stats.top_blocking_sink_hotspots:
        lines.append("")
        lines.append("Top Blocking Sink Hotspots:")
        for hotspot in stats.top_blocking_sink_hotspots:
            loc_suffix = f" ({hotspot.sample_location})" if hotspot.sample_location else ""
            rules = ", ".join(hotspot.rule_ids)
            lines.append(f"  {hotspot.name} [{rules}]: {hotspot.count}{loc_suffix}")

    return "\n".join(lines)


def _hotspot_to_dict(hotspot: BlockingHotspot) -> dict[str, object]:
    return {
        "name": hotspot.name,
        "kind": hotspot.kind,
        "count": hotspot.count,
        "rule_ids": list(hotspot.rule_ids),
        "sample_location": hotspot.sample_location,
    }


def format_stats_json(stats: ProjectStats) -> str:
    """Serialize `ProjectStats` as deterministic indented JSON."""
    payload: dict[str, object] = {
        "files_scanned": stats.files_scanned,
        "total_functions": stats.total_functions,
        "async_functions": stats.async_functions,
        "sync_functions": stats.sync_functions,
        "async_ratio_pct": round(stats.async_ratio_pct, 4),
        "max_blocking_depth": stats.max_blocking_depth,
        "total_diagnostics": stats.total_diagnostics,
        "by_severity": dict(stats.by_severity),
        "by_rule": dict(stats.by_rule),
        "top_sync_helper_hotspots": [_hotspot_to_dict(h) for h in stats.top_sync_helper_hotspots],
        "top_blocking_sink_hotspots": [
            _hotspot_to_dict(h) for h in stats.top_blocking_sink_hotspots
        ],
        "suppression_count": stats.suppression_count,
        "suppression_density": round(stats.suppression_density, 6),
    }
    return json.dumps(payload, indent=2)
