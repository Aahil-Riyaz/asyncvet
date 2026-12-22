"""Git diff parsing, ref validation, and impact-aware diagnostic filtering."""

from __future__ import annotations

import codecs
import contextlib
import re
import shutil
import subprocess
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import replace
from pathlib import Path
from typing import Literal

from asyncvet.indexer import ProjectIndex
from asyncvet.models import AnalysisReport, Diagnostic, Location

DiffScope = Literal["impact", "files", "lines"]

_VALID_SCOPES: frozenset[str] = frozenset({"impact", "files", "lines"})
_REF_ALLOWED_RE = re.compile(r"^[A-Za-z0-9._/\-~^@{}+]+$")
_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


class GitDiffError(RuntimeError):
    """Raised when git diff discovery or ref validation fails."""


def validate_git_ref(ref: str) -> str:
    """Validate and return a safe git revision or range string.

    Rejects empty/whitespace-only refs, NUL bytes, control characters, embedded
    whitespace, leading ``-`` (flag injection), path traversal sequences, and
    disallowed characters while permitting valid revisions and diff ranges such
    as ``HEAD~1``, ``origin/main``, ``v0.5.0``, ``main...feature/foo``,
    ``HEAD^``, and ``abc1234``.
    """
    if not isinstance(ref, str):
        raise GitDiffError(f"Invalid git reference type: {type(ref).__name__}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in ref):
        raise GitDiffError(f"Invalid git reference contains control characters: {ref!r}")

    cleaned = ref.strip()
    if not cleaned:
        raise GitDiffError("Git reference must not be empty or whitespace-only.")
    if any(ch.isspace() for ch in cleaned):
        raise GitDiffError(f"Invalid git reference contains whitespace: {ref!r}")
    if cleaned.startswith("-"):
        raise GitDiffError(f"Invalid git reference must not start with '-': {ref!r}")
    if "\\" in cleaned or cleaned.startswith("/") or cleaned.endswith("/") or "//" in cleaned:
        raise GitDiffError(f"Invalid git reference path syntax: {ref!r}")
    if (
        cleaned == ".."
        or "../" in cleaned
        or "/.." in cleaned
        or cleaned.startswith(".")
        or "/." in cleaned
        or cleaned.endswith("..")
        or "...." in cleaned
    ):
        raise GitDiffError(f"Invalid git reference contains unsafe dot sequence: {ref!r}")

    if "..." in cleaned:
        if ".." in cleaned.replace("...", "", 1):
            raise GitDiffError(f"Invalid git reference range syntax: {ref!r}")
    elif ".." in cleaned and ".." in cleaned.replace("..", "", 1):
        raise GitDiffError(f"Invalid git reference range syntax: {ref!r}")

    if cleaned.endswith(".lock") or ".lock/" in cleaned:
        raise GitDiffError(f"Invalid git reference ends with '.lock': {ref!r}")
    if not _REF_ALLOWED_RE.fullmatch(cleaned):
        raise GitDiffError(f"Invalid git reference contains unsupported characters: {ref!r}")

    return cleaned


def _normalize_rel_posix(raw_path: str, *, strip_prefix: str | None = None) -> str:
    """Normalize a diff or diagnostic relative path to clean POSIX form."""
    path = raw_path.strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        path = path[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    path = path.replace("\\", "/")
    if strip_prefix and path.startswith(strip_prefix):
        path = path[len(strip_prefix) :]
    while path.startswith("./"):
        path = path[2:]
    return path


def _parse_git_path(raw_path: str, *, strip_prefix: str | None = None) -> str:
    """Decode Git's C-quoted header paths, including octal UTF-8 bytes."""
    path = raw_path.strip()
    if len(path) >= 2 and path[0] == '"' and path[-1] == '"':
        encoded = path[1:-1].encode("utf-8", errors="surrogateescape")
        # Git uses C escapes and three-digit octal byte escapes, rather than
        # Python's unicode_escape (which would corrupt literal UTF-8 bytes).
        # Decode only recognized Git escape sequences; malformed input remains
        # literal instead of raising while parsing a diff.
        escaped = re.sub(
            rb'\\(?:[0-3][0-7]{2}|[abfnrtv"\\])',
            lambda match: codecs.escape_decode(match.group())[0],
            encoded,
        )
        decoded = escaped.decode("utf-8", errors="surrogateescape")
        if strip_prefix and decoded.startswith(strip_prefix):
            decoded = decoded[len(strip_prefix) :]
        return decoded
    return _normalize_rel_posix(path, strip_prefix=strip_prefix)


def parse_unified_diff(diff_text: str) -> dict[str, set[int]]:
    """Parse ``git diff -U0`` output into repo-relative POSIX paths and changed lines.

    Maps each modified/added/renamed file path to its 1-based added or modified
    line numbers. Pure renames and files with only deleted lines map to an empty
    ``set[int]``; deleted files (``+++ /dev/null``) are omitted.
    """
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    remaining_old = 0
    remaining_new = 0

    for raw_line in diff_text.split("\n"):
        line = raw_line.removesuffix("\r")
        if remaining_old > 0 or remaining_new > 0:
            if line.startswith("-"):
                remaining_old = max(0, remaining_old - 1)
                continue
            if line.startswith("+"):
                remaining_new = max(0, remaining_new - 1)
                continue
            if line.startswith(" "):
                remaining_old = max(0, remaining_old - 1)
                remaining_new = max(0, remaining_new - 1)
                continue
            if line.startswith("\\"):
                continue
            # Unexpected non-hunk line (e.g. truncated hunk): reset and re-parse below.
            remaining_old = 0
            remaining_new = 0

        if line.startswith("diff --git "):
            current_file = None
            continue

        if line.startswith("rename to "):
            renamed = _parse_git_path(line[len("rename to ") :])
            if renamed:
                current_file = renamed
                changed.setdefault(current_file, set())
            continue

        if line.startswith("+++ "):
            raw_target = line[4:].split("\t", 1)[0]
            if raw_target.strip() == "/dev/null":
                current_file = None
            else:
                normalized = _parse_git_path(raw_target, strip_prefix="b/")
                if normalized:
                    current_file = normalized
                    changed.setdefault(current_file, set())
                else:
                    current_file = None
            continue

        if line.startswith("--- "):
            continue

        hunk_match = _HUNK_HEADER_RE.match(line)
        if hunk_match is not None:
            old_count_str = hunk_match.group("old_count")
            new_count_str = hunk_match.group("new_count")
            remaining_old = int(old_count_str) if old_count_str is not None else 1
            remaining_new = int(new_count_str) if new_count_str is not None else 1

            if current_file is not None and remaining_new > 0:
                new_start = int(hunk_match.group("new_start"))
                changed.setdefault(current_file, set()).update(
                    range(new_start, new_start + remaining_new)
                )

    return changed


def _require_git_exe() -> str:
    """Return the path to the ``git`` executable or raise :class:`GitDiffError`."""
    git_exe = shutil.which("git")
    if git_exe is None:
        raise GitDiffError("git executable was not found on PATH.")
    return git_exe


def resolve_git_root(start: Path) -> Path:
    """Resolve the enclosing git repository root for *start* via ``git rev-parse``."""
    if not start.exists():
        raise GitDiffError(f"Path does not exist: {start}")
    work_dir = start.parent if start.is_file() else start
    git_exe = _require_git_exe()

    result = subprocess.run(  # noqa: S603 - fixed git executable, shell=False
        [git_exe, "rev-parse", "--show-toplevel"],
        cwd=work_dir,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise GitDiffError(f"Not inside a git repository ({start}): {detail}")
    return Path(result.stdout.strip()).resolve()


def _format_git_diff_failure(ref: str | None, stderr: str, returncode: int) -> str:
    """Build an actionable error message for a failed ``git diff`` invocation."""
    detail = stderr.strip() or f"exit code {returncode}"
    lowered = detail.lower()
    hint = ""
    if any(
        token in lowered for token in ("unknown revision", "bad revision", "ambiguous argument")
    ):
        hint = (
            " (Hint: ensure the ref exists locally; in shallow CI clones with "
            "`fetch-depth: 1`, fetch history or checkout with `fetch-depth: 0`.)"
        )
    target_desc = f" for ref {ref!r}" if ref is not None else ""
    return f"git diff failed{target_desc}: {detail}{hint}"


def get_git_changed_lines(
    repo_root: Path,
    *,
    since: str | None = None,
    staged: bool = False,
) -> dict[str, set[int]]:
    """Return changed 1-based line numbers per POSIX relative path under *repo_root*.

    Semantics:
    - ``staged=True, since=None``: compares the index (staged changes) against ``HEAD``
      via ``git diff --cached -U0 --diff-filter=ACMR --``.
    - ``staged=True, since=<ref>``: compares the index against ``<ref>`` via
      ``git diff --cached -U0 --diff-filter=ACMR <ref> --``.
    - ``staged=False, since=<ref>``: compares the working tree against ``<ref>`` via
      ``git diff -U0 --diff-filter=ACMR <ref> --``, capturing both committed changes
      since ``<ref>`` and uncommitted working-tree edits.
    - ``staged=False, since=None``: compares the working tree against the index via
      ``git diff -U0 --diff-filter=ACMR --``.
    """
    git_root = resolve_git_root(repo_root)
    git_exe = _require_git_exe()
    safe_ref = validate_git_ref(since) if since is not None else None

    cmd: list[str] = [
        git_exe,
        "-c",
        "core.quotepath=false",
        "diff",
    ]
    if staged:
        cmd.append("--cached")
    cmd.extend(["-U0", "--diff-filter=ACMR"])
    if safe_ref is not None:
        cmd.append(safe_ref)
    cmd.append("--")

    result = subprocess.run(  # noqa: S603 - fixed git executable & validated ref
        cmd,
        cwd=git_root,
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    if result.returncode != 0:
        raise GitDiffError(_format_git_diff_failure(safe_ref, result.stderr, result.returncode))

    parsed = parse_unified_diff(result.stdout)
    resolved_root = repo_root.resolve()
    if git_root == resolved_root:
        return parsed

    # If repo_root is a subdirectory of git_root, re-base paths to repo_root.
    rebased: dict[str, set[int]] = {}
    for git_rel, lines in parsed.items():
        abs_path = (git_root / git_rel).resolve()
        with contextlib.suppress(ValueError):
            sub_rel = abs_path.relative_to(resolved_root).as_posix()
            rebased.setdefault(sub_rel, set()).update(lines)
    return rebased


def _normalize_changed_lines(
    changed_lines: Mapping[str, AbstractSet[int]],
) -> dict[str, set[int]]:
    """Normalize caller-provided path keys to clean POSIX relative paths."""
    normalized: dict[str, set[int]] = {}
    for raw_path, lines in changed_lines.items():
        key = _normalize_rel_posix(raw_path)
        if key:
            normalized.setdefault(key, set()).update(lines)
    return normalized


def _normalize_location_path(loc: Location, resolved_root: Path) -> str:
    """Normalize a :class:`Location` path relative to *resolved_root* as POSIX."""
    target = loc.file
    if target.is_absolute():
        with contextlib.suppress(ValueError):
            return target.resolve().relative_to(resolved_root).as_posix()
        return _normalize_rel_posix(target.as_posix())

    with contextlib.suppress(ValueError):
        return (Path.cwd() / target).resolve().relative_to(resolved_root).as_posix()
    return _normalize_rel_posix(target.as_posix())


def _line_span(loc: Location) -> tuple[int, int]:
    """Return inclusive ``(start_line, end_line)`` for a :class:`Location`."""
    start = loc.line
    end = loc.end_line if loc.end_line is not None and loc.end_line >= start else start
    return start, end


def _span_overlaps_lines(start: int, end: int, lines: AbstractSet[int]) -> bool:
    """Return whether ``[start, end]`` intersects any line number in *lines*."""
    if not lines:
        return False
    if start == end:
        return start in lines
    return any(start <= ln <= end for ln in lines)


def _collect_impacted_functions(
    index: ProjectIndex,
    normalized_changed: Mapping[str, AbstractSet[int]],
) -> tuple[set[str], dict[str, list[tuple[int, int]]]]:
    """Map modified files/hunks to impacted function qualnames and line spans."""
    impacted_qualnames: set[str] = set()
    impacted_spans_by_file: dict[str, list[tuple[int, int]]] = {}

    for fn in index.functions.values():
        fn_rel = _normalize_rel_posix(fn.rel_posix)
        if fn_rel not in normalized_changed:
            continue

        fn_start = fn.line
        fn_end = (
            fn.node.end_lineno
            if fn.node is not None and fn.node.end_lineno is not None
            else fn.line
        )
        if fn_end < fn_start:
            fn_end = fn_start

        file_lines = normalized_changed[fn_rel]
        if not file_lines or _span_overlaps_lines(fn_start, fn_end, file_lines):
            impacted_qualnames.add(fn.qualname)
            impacted_spans_by_file.setdefault(fn_rel, []).append((fn_start, fn_end))

    return impacted_qualnames, impacted_spans_by_file


def _call_chain_impacts_diff(
    diag: Diagnostic,
    *,
    resolved_root: Path,
    normalized_changed: Mapping[str, AbstractSet[int]],
    impacted_qualnames: AbstractSet[str],
    impacted_spans_by_file: Mapping[str, list[tuple[int, int]]],
) -> bool:
    """Return True if any hop in ``diag.call_chain`` touches a modified hunk or function."""
    for hop in diag.call_chain:
        if hop.symbol in impacted_qualnames:
            return True

        hop_rel = _normalize_location_path(hop.location, resolved_root)
        hop_start, hop_end = _line_span(hop.location)

        if hop_rel in normalized_changed:
            changed_set = normalized_changed[hop_rel]
            if not changed_set or _span_overlaps_lines(hop_start, hop_end, changed_set):
                return True

        for fn_start, fn_end in impacted_spans_by_file.get(hop_rel, ()):
            if hop_start <= fn_end and hop_end >= fn_start:
                return True

    return False


def filter_diagnostics_by_git_diff(
    report: AnalysisReport,
    changed_lines: Mapping[str, AbstractSet[int]],
    *,
    scope: DiffScope = "impact",
    repo_root: Path | None = None,
    index: ProjectIndex | None = None,
) -> tuple[Diagnostic, ...]:
    """Filter *report* diagnostics against *changed_lines* according to *scope*.

    Scopes:
    - ``"files"``: Keep diagnostics in any modified file (``rel_path in changed_lines``).
    - ``"lines"``: Keep diagnostics whose ``[line, end_line]`` overlaps
      ``changed_lines[rel_path]``.
    - ``"impact"``: Keep diagnostics matching modified files/hunks (or the whole file
      when ``changed_lines[rel_path]`` is empty) plus any inter-procedural diagnostic
      (non-empty ``call_chain``) whose call chain traverses a modified hunk or
      impacted function.
    """
    if scope not in _VALID_SCOPES:
        raise ValueError(f"Unsupported diff scope: {scope!r}")

    normalized_changed = _normalize_changed_lines(changed_lines)
    if not normalized_changed or not report.diagnostics:
        return ()

    resolved_root = (repo_root if repo_root is not None else report.root).resolve()

    if scope == "files":
        return tuple(
            diag
            for diag in report.diagnostics
            if _normalize_location_path(diag.location, resolved_root) in normalized_changed
        )

    if scope == "lines":
        matched_lines: list[Diagnostic] = []
        for diag in report.diagnostics:
            rel_path = _normalize_location_path(diag.location, resolved_root)
            file_lines = normalized_changed.get(rel_path)
            if not file_lines:
                continue
            start, end = _line_span(diag.location)
            if _span_overlaps_lines(start, end, file_lines):
                matched_lines.append(diag)
        return tuple(matched_lines)

    # scope == "impact"
    effective_index = index if index is not None else report._index
    impacted_qualnames: set[str] = set()
    impacted_spans_by_file: dict[str, list[tuple[int, int]]] = {}
    if isinstance(effective_index, ProjectIndex):
        impacted_qualnames, impacted_spans_by_file = _collect_impacted_functions(
            effective_index,
            normalized_changed,
        )

    matched_impact: list[Diagnostic] = []
    for diag in report.diagnostics:
        rel_path = _normalize_location_path(diag.location, resolved_root)
        in_modified_file = rel_path in normalized_changed
        if in_modified_file:
            file_lines = normalized_changed[rel_path]
            start, end = _line_span(diag.location)
            if not file_lines or _span_overlaps_lines(start, end, file_lines):
                matched_impact.append(diag)
                continue

        if diag.call_chain and _call_chain_impacts_diff(
            diag,
            resolved_root=resolved_root,
            normalized_changed=normalized_changed,
            impacted_qualnames=impacted_qualnames,
            impacted_spans_by_file=impacted_spans_by_file,
        ):
            matched_impact.append(diag)

    return tuple(matched_impact)


def filter_report_by_git_diff(
    report: AnalysisReport,
    changed_lines: Mapping[str, AbstractSet[int]],
    *,
    scope: DiffScope = "impact",
    repo_root: Path | None = None,
    index: ProjectIndex | None = None,
) -> AnalysisReport:
    """Return a copy of *report* containing only diagnostics matching *changed_lines*."""
    filtered = filter_diagnostics_by_git_diff(
        report,
        changed_lines,
        scope=scope,
        repo_root=repo_root,
        index=index,
    )
    return replace(report, diagnostics=filtered)
