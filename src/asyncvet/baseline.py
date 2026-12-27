"""Line-number-resilient baseline ratchet engine for incremental CI adoption."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asyncvet import __version__
from asyncvet.models import Diagnostic


class BaselineError(Exception):
    """Raised when a baseline file cannot be loaded or validated."""


@dataclass(frozen=True, slots=True)
class BaselineEntry:
    """Single suppressed violation recorded in a baseline file."""

    fingerprint: str
    rule_id: str = ""
    file: str = ""
    enclosing_qualname: str = ""
    symbol: str | None = None
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this baseline entry."""
        return {
            "fingerprint": self.fingerprint,
            "rule_id": self.rule_id,
            "file": self.file,
            "enclosing_qualname": self.enclosing_qualname,
            "symbol": self.symbol,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class BaselineFile:
    """Typed representation of a persisted `.asyncvet-baseline.json` file."""

    schema_version: str
    tool_version: str
    entries: tuple[BaselineEntry, ...]


@dataclass(frozen=True, slots=True)
class BaselineFilterResult:
    """Outcome of filtering live diagnostics against a baseline."""

    remaining: tuple[Diagnostic, ...]
    suppressed_count: int
    resolved_count: int
    resolved_fingerprints: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class BaselineStatusReport:
    """Detailed status diff between a baseline file and live diagnostics."""

    baseline_path: str
    remaining_entries: tuple[BaselineEntry, ...]
    new_diagnostics: tuple[Diagnostic, ...]
    resolved_entries: tuple[BaselineEntry, ...]
    new_fingerprints: tuple[str, ...] = ()

    @property
    def remaining_count(self) -> int:
        """Count of baseline entries still present in the codebase."""
        return len(self.remaining_entries)

    @property
    def new_count(self) -> int:
        """Count of active diagnostics not covered by the baseline."""
        return len(self.new_diagnostics)

    @property
    def resolved_count(self) -> int:
        """Count of stale baseline entries whose violations were fixed."""
        return len(self.resolved_entries)

    def to_dict(self, *, root: Path | None = None) -> dict[str, Any]:
        """Serialize baseline status to a JSON-compatible dictionary."""
        # Use occurrence numbers assigned against the complete live diagnostic set.
        # Renumbering only unmatched diagnostics can collide with existing baseline entries.
        new_fps = self.new_fingerprints or tuple(
            assign_resilient_fingerprints(self.new_diagnostics, root=root)
        )
        return {
            "schema_version": "1.0",
            "tool_version": __version__,
            "baseline_path": self.baseline_path,
            "remaining_count": self.remaining_count,
            "new_count": self.new_count,
            "resolved_count": self.resolved_count,
            "remaining": [entry.to_dict() for entry in self.remaining_entries],
            "new": [
                {
                    "fingerprint": new_fps[idx],
                    "rule_id": diag.rule_id,
                    "rule_name": diag.rule_name,
                    "file": _norm_rel_path(diag.location.file, root),
                    "line": diag.location.line,
                    "enclosing_qualname": diag.enclosing_qualname,
                    "symbol": _terminal_sink(diag) or None,
                    "message": diag.message,
                }
                for idx, diag in enumerate(self.new_diagnostics)
            ],
            "resolved": [entry.to_dict() for entry in self.resolved_entries],
        }


def _norm_rel_path(file_path: Path, root: Path | None) -> str:
    if root is not None:
        try:
            return file_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    try:
        return file_path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return file_path.as_posix()


def _candidate_rel_paths(file_path: Path, root: Path | None) -> tuple[str, ...]:
    if root is not None:
        return (_norm_rel_path(file_path, root),)
    seen: list[str] = []
    for candidate in (_norm_rel_path(file_path, None), file_path.as_posix()):
        if candidate not in seen:
            seen.append(candidate)
    parts = [part for part in file_path.parts if part not in ("", "/", "\\") and ":" not in part]
    for idx in range(len(parts)):
        suffix = "/".join(parts[idx:])
        if suffix not in seen:
            seen.append(suffix)
    return tuple(seen)


def _read_normalized_source_line(
    file_path: Path,
    line_no: int,
    source_cache: dict[Path, list[str]],
    fallback_expr: str = "",
) -> str:
    if file_path not in source_cache:
        try:
            source_cache[file_path] = file_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            source_cache[file_path] = []
    lines = source_cache[file_path]
    if 1 <= line_no <= len(lines):
        normalized = " ".join(lines[line_no - 1].strip().split())
        if normalized:
            return normalized
    return " ".join(fallback_expr.strip().split())


def _terminal_sink(diag: Diagnostic) -> str:
    if diag.call_chain:
        return diag.call_chain[-1].symbol
    return diag.symbol or ""


def _hash_fingerprint(
    *,
    rule_id: str,
    rel_path: str,
    enclosing_qualname: str,
    terminal_sink: str,
    norm_line: str,
    occurrence_index: int = 0,
) -> str:
    payload = f"{rule_id}|{rel_path}|{enclosing_qualname}|{terminal_sink}|{norm_line}"
    if occurrence_index > 0:
        payload = f"{payload}|#{occurrence_index}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assign_resilient_fingerprints(
    diagnostics: Sequence[Diagnostic],
    *,
    root: Path | None = None,
) -> list[str]:
    """Compute deterministic, line-shift-resilient SHA-256 fingerprints."""
    source_cache: dict[Path, list[str]] = {}
    records: list[tuple[int, Diagnostic, str, str, str, str]] = []
    for idx, diag in enumerate(diagnostics):
        rel_path = _norm_rel_path(diag.location.file, root)
        enclosing = diag.enclosing_qualname or ""
        sink = _terminal_sink(diag)
        fallback = diag.call_chain[-1].expression if diag.call_chain else diag.message
        norm_line = _read_normalized_source_line(
            diag.location.file, diag.location.line, source_cache, fallback
        )
        records.append((idx, diag, rel_path, enclosing, sink, norm_line))

    # Sort deterministically so baseline generation does not depend on input order.
    records.sort(
        key=lambda item: (
            item[2],
            item[1].location.line,
            item[1].location.col,
            item[1].rule_id,
            item[4],
            item[3],
            item[5],
        )
    )
    counts: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    assigned = [""] * len(diagnostics)
    for orig_idx, diag, rel_path, enclosing, sink, norm_line in records:
        base_key = (diag.rule_id, rel_path, enclosing, sink, norm_line)
        occ = counts[base_key]
        counts[base_key] = occ + 1
        assigned[orig_idx] = _hash_fingerprint(
            rule_id=diag.rule_id,
            rel_path=rel_path,
            enclosing_qualname=enclosing,
            terminal_sink=sink,
            norm_line=norm_line,
            occurrence_index=occ,
        )
    return assigned


def _candidate_fingerprints_for(
    diagnostics: Sequence[Diagnostic],
    *,
    root: Path | None = None,
) -> list[tuple[str, ...]]:
    """Return candidate resilient (+ legacy) fingerprints for each diagnostic."""
    if root is not None:
        primary = assign_resilient_fingerprints(diagnostics, root=root)
        out: list[tuple[str, ...]] = []
        for idx, diag in enumerate(diagnostics):
            cands = [primary[idx]]
            if diag.fingerprint and diag.fingerprint not in cands:
                cands.append(diag.fingerprint)
            out.append(tuple(cands))
        return out

    source_cache: dict[Path, list[str]] = {}
    records: list[tuple[int, Diagnostic, tuple[str, ...], str, str, str]] = []
    for idx, diag in enumerate(diagnostics):
        rel_candidates = _candidate_rel_paths(diag.location.file, None)
        enclosing = diag.enclosing_qualname or ""
        sink = _terminal_sink(diag)
        fallback = diag.call_chain[-1].expression if diag.call_chain else diag.message
        norm_line = _read_normalized_source_line(
            diag.location.file, diag.location.line, source_cache, fallback
        )
        records.append((idx, diag, rel_candidates, enclosing, sink, norm_line))

    records.sort(
        key=lambda item: (
            item[2][0],
            item[1].location.line,
            item[1].location.col,
            item[1].rule_id,
            item[4],
            item[3],
            item[5],
        )
    )
    counts: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    out_candidates: list[tuple[str, ...]] = [() for _ in diagnostics]
    for orig_idx, diag, rel_candidates, enclosing, sink, norm_line in records:
        base_key = (diag.rule_id, rel_candidates[0], enclosing, sink, norm_line)
        occ = counts[base_key]
        counts[base_key] = occ + 1
        fps = [
            _hash_fingerprint(
                rule_id=diag.rule_id,
                rel_path=rel_candidate,
                enclosing_qualname=enclosing,
                terminal_sink=sink,
                norm_line=norm_line,
                occurrence_index=occ,
            )
            for rel_candidate in rel_candidates
        ]
        if diag.fingerprint and diag.fingerprint not in fps:
            fps.append(diag.fingerprint)
        out_candidates[orig_idx] = tuple(fps)
    return out_candidates


def write_baseline(
    path: Path,
    diagnostics: Sequence[Diagnostic],
    *,
    root: Path | None = None,
    all_diagnostics: Sequence[Diagnostic] | None = None,
) -> int:
    """Write a deterministic, line-resilient JSON baseline file.

    When *diagnostics* is a subset of a larger check, pass the complete set as
    *all_diagnostics* so that repeated findings keep their occurrence numbers.
    """
    if all_diagnostics is None:
        all_diagnostics = diagnostics
    by_id = {
        id(diag): fp
        for diag, fp in zip(
            all_diagnostics, assign_resilient_fingerprints(all_diagnostics, root=root), strict=True
        )
    }
    entries: list[dict[str, Any]] = []
    seen_fps: set[str] = set()
    for diag in diagnostics:
        fp = by_id[id(diag)]
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        entries.append(
            BaselineEntry(
                fingerprint=fp,
                rule_id=diag.rule_id,
                file=_norm_rel_path(diag.location.file, root),
                enclosing_qualname=diag.enclosing_qualname,
                symbol=_terminal_sink(diag) or diag.symbol,
                message=diag.message,
            ).to_dict()
        )
    entries.sort(
        key=lambda item: (
            str(item["file"]),
            str(item["rule_id"]),
            str(item["enclosing_qualname"]),
            str(item["fingerprint"]),
        )
    )
    payload = {
        "schema_version": "1.0",
        "tool_version": __version__,
        "entries": entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return len(entries)


def load_baseline_entries(path: Path) -> tuple[BaselineEntry, ...]:
    """Load and validate full baseline entries from *path*."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BaselineError(f"Cannot read baseline file {path}: {exc}") from exc

    try:
        data = json.loads(raw_text)
    except (ValueError, RecursionError) as exc:
        raise BaselineError(f"Invalid JSON in baseline file {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise BaselineError(f"Baseline file {path} must contain a JSON object.")

    schema_version = data.get("schema_version", "1.0")
    if schema_version not in ("1.0", 1, "1"):
        raise BaselineError(f"Unsupported baseline schema_version: {schema_version!r}")

    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list):
        raise BaselineError(f"Baseline file {path} is missing an 'entries' list.")

    parsed: list[BaselineEntry] = []
    for index, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, dict):
            raise BaselineError(f"Baseline entry #{index} in {path} must be an object.")
        fp = raw_entry.get("fingerprint")
        if not isinstance(fp, str) or not fp.strip():
            raise BaselineError(f"Baseline entry #{index} in {path} is missing 'fingerprint'.")
        symbol = raw_entry.get("symbol")
        parsed.append(
            BaselineEntry(
                fingerprint=fp.strip(),
                rule_id=str(raw_entry.get("rule_id") or ""),
                file=str(raw_entry.get("file") or ""),
                enclosing_qualname=str(raw_entry.get("enclosing_qualname") or ""),
                symbol=symbol if isinstance(symbol, str) else None,
                message=str(raw_entry.get("message") or ""),
            )
        )
    return tuple(parsed)


def load_baseline(path: Path) -> frozenset[str]:
    """Load baseline fingerprints from *path*."""
    return frozenset(entry.fingerprint for entry in load_baseline_entries(path))


def _lexical_prefix(path: str) -> str:
    """Normalize *path* without filesystem access, ending in one separator."""
    return os.path.normcase(os.path.normpath(path)).rstrip(os.sep) + os.sep


def checked_entry_matcher(
    targets: Iterable[Path],
    *,
    root: Path,
    unparsed: Iterable[Path] = (),
) -> Callable[[BaselineEntry], bool]:
    """Return a predicate telling whether a scan of *targets* covers the file of an entry.

    Files that could not be parsed are not covered. Deleted files are covered when
    they were under a target. Entries without a file are always covered.

    Entry paths come from the baseline file, so they are only compared as text.
    """
    root_text = str(root.resolve())
    covered = {_lexical_prefix(str(target.resolve())) for target in targets}
    lengths = {len(prefix) for prefix in covered}
    skipped = {_lexical_prefix(str(path.resolve())) for path in unparsed}

    def was_checked(entry: BaselineEntry) -> bool:
        if not entry.file:
            return True
        path = _lexical_prefix(os.path.join(root_text, entry.file))
        return path not in skipped and any(path[:length] in covered for length in lengths)

    return was_checked


def _suppress_unchanged_first(
    diagnostics: Sequence[Diagnostic],
    suppressed: set[int],
    selected_ids: set[int],
    changed_ids: set[int],
    root: Path | None,
) -> set[int]:
    """Move suppressions between identical findings so that added ones stay visible.

    Fingerprints number identical findings by position, so inserting one before a
    baselined finding takes over its number. The number of suppressed findings per
    group stays the same.
    """
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    source_cache: dict[Path, list[str]] = {}
    for idx, diag in enumerate(diagnostics):
        fallback = diag.call_chain[-1].expression if diag.call_chain else diag.message
        line = _read_normalized_source_line(
            diag.location.file, diag.location.line, source_cache, fallback
        )
        key = (
            diag.rule_id,
            _norm_rel_path(diag.location.file, root),
            diag.enclosing_qualname or "",
            _terminal_sink(diag),
            line,
        )
        groups[key].append(idx)

    result: set[int] = set()
    for members in groups.values():
        members.sort(key=lambda i: (diagnostics[i].location.line, diagnostics[i].location.col))
        matched = [pos for pos, i in enumerate(members) if i in suppressed]
        if not matched:
            continue
        # A baseline entry for the nth occurrence shows that n occurrences existed.
        members.sort(
            key=lambda i: (
                id(diagnostics[i]) in changed_ids,
                id(diagnostics[i]) in selected_ids,
                i not in suppressed,
            )
        )
        existing = members[: matched[-1] + 1]
        existing.sort(key=lambda i: i not in suppressed)
        result.update(existing[: len(matched)])
    return result


def filter_by_baseline_detailed(
    diagnostics: Sequence[Diagnostic],
    baseline_fingerprints: Iterable[str],
    *,
    root: Path | None = None,
    selected: Sequence[Diagnostic] | None = None,
    changed: Sequence[Diagnostic] = (),
) -> BaselineFilterResult:
    """Filter *diagnostics* against *baseline_fingerprints* and count resolved debt.

    *selected* restricts the reported and suppressed findings to a subset of
    *diagnostics*, such as a Git scope, while matching and resolved debt still use
    the complete set. *changed* lists the findings on changed lines. Among identical
    findings, those are the last ones to be suppressed.
    """
    baseline_set = frozenset(baseline_fingerprints)
    if not baseline_set:
        return BaselineFilterResult(
            remaining=tuple(diagnostics if selected is None else selected),
            suppressed_count=0,
            resolved_count=0,
        )

    candidates = _candidate_fingerprints_for(diagnostics, root=root)
    matched_fps: set[str] = set()
    suppressed: set[int] = set()
    for idx in range(len(diagnostics)):
        matched_fp = next((fp for fp in candidates[idx] if fp in baseline_set), None)
        if matched_fp is not None:
            suppressed.add(idx)
            matched_fps.add(matched_fp)

    if selected is None:
        selected = diagnostics
    else:
        suppressed = _suppress_unchanged_first(
            diagnostics,
            suppressed,
            {id(diag) for diag in selected},
            {id(diag) for diag in changed},
            root,
        )
    suppressed_ids = {id(diagnostics[idx]) for idx in suppressed}
    remaining = tuple(diag for diag in selected if id(diag) not in suppressed_ids)
    resolved = baseline_set - matched_fps
    return BaselineFilterResult(
        remaining=remaining,
        suppressed_count=len(selected) - len(remaining),
        resolved_count=len(resolved),
        resolved_fingerprints=resolved,
    )


def filter_by_baseline(
    diagnostics: Sequence[Diagnostic],
    baseline_fingerprints: Iterable[str],
    *,
    root: Path | None = None,
) -> tuple[Diagnostic, ...]:
    """Return diagnostics not covered by *baseline_fingerprints*."""
    return filter_by_baseline_detailed(diagnostics, baseline_fingerprints, root=root).remaining


def compute_baseline_status(
    diagnostics: Sequence[Diagnostic],
    entries: Sequence[BaselineEntry],
    *,
    baseline_path: Path,
    root: Path | None = None,
    was_checked: Callable[[BaselineEntry], bool] | None = None,
) -> BaselineStatusReport:
    """Compare live *diagnostics* against recorded baseline *entries*.

    Unmatched entries for which *was_checked* returns false are not resolved.
    """
    entry_fps = {entry.fingerprint for entry in entries}
    candidates = _candidate_fingerprints_for(diagnostics, root=root)
    new_diags: list[Diagnostic] = []
    new_fps: list[str] = []
    matched_fps: set[str] = set()
    for idx, diag in enumerate(diagnostics):
        matched_fp = next((fp for fp in candidates[idx] if fp in entry_fps), None)
        if matched_fp is not None:
            matched_fps.add(matched_fp)
        else:
            new_diags.append(diag)
            new_fps.append(candidates[idx][0])

    remaining_entries = tuple(e for e in entries if e.fingerprint in matched_fps)
    resolved_entries = tuple(
        e
        for e in entries
        if e.fingerprint not in matched_fps and (was_checked is None or was_checked(e))
    )
    return BaselineStatusReport(
        baseline_path=baseline_path.as_posix(),
        remaining_entries=remaining_entries,
        new_diagnostics=tuple(new_diags),
        resolved_entries=resolved_entries,
        new_fingerprints=tuple(new_fps),
    )


def format_baseline_status(status: BaselineStatusReport, *, root: Path | None = None) -> str:
    """Render a concise human-readable baseline status summary."""
    lines = [
        f"Baseline: {status.baseline_path}",
        f"  Remaining baselined debt : {status.remaining_count}",
        f"  New violations           : {status.new_count}",
        f"  Resolved / stale entries : {status.resolved_count}",
    ]
    if status.new_diagnostics:
        lines.append("New violations:")
        for diag in status.new_diagnostics[:20]:
            rel = _norm_rel_path(diag.location.file, root)
            lines.append(f"  - {rel}:{diag.location.line} [{diag.rule_id}] {diag.message}")
    if status.resolved_entries:
        lines.append("Resolved (stale) baseline entries ready to prune:")
        for entry in status.resolved_entries[:20]:
            loc = entry.file or "?"
            rule = entry.rule_id or "?"
            sym = f" ({entry.symbol})" if entry.symbol else ""
            lines.append(f"  - {loc} [{rule}]{sym} [{entry.fingerprint[:12]}]")
    return "\n".join(lines)
