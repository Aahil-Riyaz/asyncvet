"""Command-line interface for `asyncvet`."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from asyncvet import __version__
from asyncvet.analyzer import analyze_paths
from asyncvet.audit import build_audit_report, format_audit
from asyncvet.baseline import (
    BaselineError,
    compute_baseline_status,
    entry_was_checked,
    filter_by_baseline_detailed,
    format_baseline_status,
    load_baseline_entries,
    write_baseline,
)
from asyncvet.callgraph import compute_impacted_scope
from asyncvet.config import (
    DEFAULT_CONFIG_TEMPLATE,
    AsyncVetConfig,
    ConfigError,
    detect_config_template,
    find_config_file,
    load_config,
)
from asyncvet.fixer import fix_paths
from asyncvet.formatters import (
    format_github,
    format_gitlab,
    format_html,
    format_json,
    format_junit,
    format_markdown,
    format_rdjson,
    format_sarif,
    format_statistics,
    format_statistics_json,
    format_text,
)
from asyncvet.git_diff import (
    GitDiffError,
    filter_diagnostics_by_git_diff,
    get_git_changed_lines,
)
from asyncvet.graph import (
    build_blocking_graph,
    build_full_graph,
    render_graph_ascii,
    render_graph_dot,
    render_graph_mermaid,
)
from asyncvet.indexer import discover_python_files, index_project
from asyncvet.lsp import run_lsp_server
from asyncvet.models import Diagnostic, Severity
from asyncvet.parallel import resolve_job_count
from asyncvet.profiler import HotspotStat, StallEvent, TraceReport, write_trace_json
from asyncvet.report_diff import (
    CompareError,
    compare_report_files,
    format_compare_html,
    format_compare_json,
    format_compare_markdown,
    format_compare_text,
)
from asyncvet.rules import RULES, get_rule
from asyncvet.stability import (
    STABILITY_CATEGORIES,
    filter_rule_catalog,
    format_rules_json,
    format_rules_markdown,
    format_rules_text,
    get_rule_stability,
)
from asyncvet.stats import compute_project_stats, format_stats_json, format_stats_text
from asyncvet.suppressions import collect_suppressions, format_suppressions


def _positive_interval(raw: str) -> float:
    try:
        interval = float(raw)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive finite number") from None
    if not math.isfinite(interval) or interval <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return interval


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asyncvet",
        description=(
            "Inter-procedural static call-graph analyzer and runtime event-loop guard "
            "for async Python."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"asyncvet {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # check
    check_p = subparsers.add_parser(
        "check",
        help="Analyze Python files or directories for async concurrency & blocking hazards.",
    )
    check_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to scan (default: config `include` or current directory).",
    )
    check_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to asyncvet.toml or pyproject.toml.",
    )
    check_p.add_argument(
        "--format",
        choices=(
            "text",
            "json",
            "sarif",
            "github",
            "gitlab",
            "junit",
            "rdjson",
            "markdown",
            "html",
        ),
        default="text",
        help="Output format (default: text).",
    )
    check_p.add_argument(
        "--statistics",
        action="store_true",
        help="Output a sorted summary breakdown of diagnostics per rule ID.",
    )
    check_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write formatted report to a file instead of stdout.",
    )
    check_p.add_argument(
        "--fail-on",
        choices=("error", "warning", "info"),
        default=None,
        help="Minimum severity that causes exit code 1 (default: from config or warning).",
    )
    check_p.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Maximum call-graph depth for transitive blocking checks.",
    )
    check_p.add_argument(
        "--select",
        default=None,
        help="Comma-separated rule IDs to enable (e.g. AV001,AV002).",
    )
    check_p.add_argument(
        "--ignore",
        default=None,
        help="Comma-separated rule IDs to ignore.",
    )
    check_p.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to JSON baseline file to suppress known pre-existing diagnostics.",
    )
    check_p.add_argument(
        "--generate-baseline",
        type=Path,
        default=None,
        help="Write a deterministic JSON baseline file for current diagnostics and exit 0.",
    )
    check_p.add_argument(
        "--fail-on-stale-baseline",
        action="store_true",
        help="Exit 1 when resolved/stale baseline entries exist.",
    )
    check_p.add_argument(
        "--changed-since",
        default=None,
        help="Analyze changed files since <git-ref> plus all transitive async callers.",
    )
    check_p.add_argument(
        "--since",
        default=None,
        help="Filter diagnostics to lines/callers impacted since <git-ref>.",
    )
    check_p.add_argument(
        "--staged",
        action="store_true",
        help="Filter diagnostics to staged git changes and impacted async callers.",
    )
    check_p.add_argument(
        "--diff-scope",
        choices=("impact", "files", "lines"),
        default="impact",
        help="Git diff filtering mode for --since/--staged (default: impact).",
    )
    check_p.add_argument(
        "--warn-unused-ignores",
        action="store_true",
        help="Warn on stale `# asyncvet: ignore[...]` comments that suppressed nothing.",
    )
    check_p.add_argument(
        "--plugins",
        action="store_true",
        help="Enable installed `asyncvet.plugins` entry-point plugins.",
    )
    check_p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for incremental JSON index cache (default: .asyncvet_cache).",
    )
    check_p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental JSON cache and force fresh AST parsing.",
    )
    check_p.add_argument(
        "--watch",
        action="store_true",
        help="Recheck when Python files change (stop with Ctrl+C).",
    )
    check_p.add_argument(
        "--watch-interval",
        type=_positive_interval,
        default=1.0,
        metavar="SECONDS",
        help="Seconds between file polls in watch mode (default: 1).",
    )
    check_p.add_argument(
        "--strict-parse",
        action="store_true",
        help="Exit with code 2 if any Python file fails UTF-8 decoding or AST parsing.",
    )
    check_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )
    check_p.add_argument(
        "--fix",
        action="store_true",
        help="Apply safe, format-preserving auto-fixes before reporting remaining issues.",
    )
    check_p.add_argument(
        "--unsafe-fixes",
        action="store_true",
        help=(
            "Also apply unsafe auto-fix recipes (e.g. AV001 asyncio.to_thread, AV017 async with) "
            "when --fix or --diff is active."
        ),
    )
    check_p.add_argument(
        "--diff",
        action="store_true",
        help="Print unified diffs for auto-fixes (implies dry-run when used without --fix).",
    )

    # baseline
    base_p = subparsers.add_parser(
        "baseline",
        help="Generate a deterministic JSON baseline file from current diagnostics.",
    )
    base_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to scan.",
    )
    base_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to configuration file.",
    )
    base_p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(".asyncvet-baseline.json"),
        help="Baseline output path (default: .asyncvet-baseline.json).",
    )
    base_p.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Existing baseline file for `baseline status`.",
    )
    base_p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output for `baseline status`.",
    )
    base_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )

    # rules
    rules_p = subparsers.add_parser("rules", help="List all built-in static rules.")
    rules_p.add_argument(
        "--category",
        default=None,
        help=(
            f"Filter by rule category ({', '.join(STABILITY_CATEGORIES)}, "
            "or blocking-io/task-lifecycle/event-loop)."
        ),
    )
    rules_p.add_argument(
        "--severity",
        choices=("error", "warning", "info"),
        type=str.lower,
        default=None,
        help="Filter by default severity.",
    )
    rules_p.add_argument("--json", action="store_true", help="Output JSON.")
    rules_p.add_argument("--markdown", action="store_true", help="Output Markdown table.")

    # explain
    explain_p = subparsers.add_parser(
        "explain",
        help="Show detailed documentation and examples for a rule ID (e.g. AV002).",
    )
    explain_p.add_argument("rule_id", help="Rule identifier such as AV001 or AV002.")
    explain_p.add_argument(
        "--json",
        action="store_true",
        help="Output rule documentation as machine-readable JSON.",
    )

    # init
    init_p = subparsers.add_parser(
        "init",
        help="Create a starter asyncvet.toml (or print configuration snippet).",
    )
    init_p.add_argument(
        "--output",
        type=Path,
        default=Path("asyncvet.toml"),
        help="Target config file path (default: asyncvet.toml).",
    )
    init_p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing file if it already exists.",
    )

    init_p.add_argument(
        "--detect",
        action="store_true",
        help="Suggest settings from declared dependencies in the current pyproject.toml.",
    )

    # doctor
    doc_p = subparsers.add_parser(
        "doctor",
        help="Inspect Python, asyncvet config, active rules, cache, and pytest11 plugin status.",
    )
    doc_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to asyncvet.toml or pyproject.toml.",
    )
    doc_p.add_argument(
        "--json",
        action="store_true",
        help="Output diagnostic report as machine-readable JSON.",
    )

    # graph
    graph_p = subparsers.add_parser(
        "graph",
        help="Visualize inter-procedural blocking chains or project call graphs.",
    )
    graph_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to scan (default: config `include` or current directory).",
    )
    graph_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to asyncvet.toml or pyproject.toml.",
    )
    graph_p.add_argument(
        "--format",
        choices=("ascii", "mermaid", "dot"),
        default="ascii",
        help="Graph output format (default: ascii).",
    )
    graph_p.add_argument(
        "--all",
        action="store_true",
        dest="all_edges",
        help="Render the full indexed project call graph (bounded) instead of blocking chains.",
    )
    graph_p.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Maximum call-graph depth when tracing blocking chains.",
    )
    graph_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write rendered graph to a file instead of stdout.",
    )
    graph_p.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for incremental JSON index cache (default: .asyncvet_cache).",
    )
    graph_p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental JSON cache and force fresh AST parsing.",
    )
    graph_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )

    # lsp
    lsp_p = subparsers.add_parser(
        "lsp",
        help="Start the zero-dependency Language Server Protocol server over stdio.",
    )
    lsp_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to asyncvet.toml or pyproject.toml.",
    )
    lsp_p.add_argument(
        "--debug",
        action="store_true",
        help="Log LSP debug diagnostics to stderr (keeps stdout pure JSON-RPC).",
    )

    # trace
    trace_p = subparsers.add_parser(
        "trace",
        help="Run a Python script or module while recording event-loop stalls.",
    )
    trace_p.add_argument(
        "--threshold-ms",
        type=float,
        default=50.0,
        help="Minimum stall duration in milliseconds to record (default: 50.0).",
    )
    trace_p.add_argument(
        "--sample-interval-ms",
        type=float,
        default=10.0,
        help="Sampler polling interval in milliseconds (default: 10.0).",
    )
    trace_p.add_argument(
        "--trace-out",
        type=Path,
        default=None,
        help="Write Chrome DevTools / Perfetto trace JSON to this file.",
    )
    trace_p.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON stall report instead of terminal summary.",
    )
    trace_p.add_argument(
        "target_args",
        nargs=argparse.REMAINDER,
        help="Target script path or `-m module [args...]` (optionally after `--`).",
    )

    # fix
    fix_p = subparsers.add_parser(
        "fix",
        help="Apply semantics-safe, format-preserving auto-fixes.",
    )
    fix_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to fix (default: config `include` or current directory).",
    )
    fix_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to asyncvet.toml or pyproject.toml.",
    )
    fix_p.add_argument(
        "--select",
        default=None,
        help="Comma-separated rule IDs to enable.",
    )
    fix_p.add_argument(
        "--ignore",
        default=None,
        help="Comma-separated rule IDs to ignore.",
    )
    fix_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute auto-fixes without modifying any files on disk.",
    )
    fix_p.add_argument(
        "--unsafe-fixes",
        action="store_true",
        help="Also apply unsafe auto-fix recipes (e.g. AV001 asyncio.to_thread, AV017 async with).",
    )
    fix_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )
    fix_p.add_argument(
        "--diff",
        action="store_true",
        help="Print unified diffs for computed fixes.",
    )
    fix_p.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON fix report.",
    )

    # compare
    cmp_p = subparsers.add_parser(
        "compare",
        help="Compare two `asyncvet check --format json` reports for regressions and fixes.",
    )
    cmp_p.add_argument(
        "before",
        type=Path,
        help="Path to the baseline/before JSON report.",
    )
    cmp_p.add_argument(
        "after",
        type=Path,
        help="Path to the current/after JSON report.",
    )
    cmp_p.add_argument(
        "--format",
        choices=("text", "markdown", "json", "html"),
        default="text",
        help="Output format for comparison report (default: text).",
    )
    cmp_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write formatted comparison report to a file instead of stdout.",
    )
    cmp_p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 if any new diagnostics were introduced in `after`.",
    )

    # stats
    stats_p = subparsers.add_parser(
        "stats",
        help="Compute async adoption ratio, blocking hotspots, and suppression density.",
    )
    stats_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to scan (default: config `include` or current directory).",
    )
    stats_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to asyncvet.toml or pyproject.toml.",
    )
    stats_p.add_argument(
        "--json",
        action="store_true",
        help="Output project health stats as machine-readable JSON.",
    )
    stats_p.add_argument(
        "--top",
        type=int,
        default=10,
        help="Maximum number of top blocking hotspots to display (default: 10).",
    )
    stats_p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental JSON cache and force fresh AST parsing.",
    )
    stats_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )

    # audit
    audit_p = subparsers.add_parser(
        "audit",
        help="Async architecture scorecard, refactor ROI, and module risk ranking.",
    )
    audit_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to scan (default: config `include` or current directory).",
    )
    audit_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to asyncvet.toml or pyproject.toml.",
    )
    audit_p.add_argument(
        "--format",
        choices=("text", "json", "markdown", "html"),
        default="text",
        help="Output format (default: text).",
    )
    audit_p.add_argument("--json", action="store_true", help="Output JSON.")
    audit_p.add_argument("--markdown", action="store_true", help="Output Markdown.")
    audit_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the scorecard to a file instead of stdout.",
    )
    audit_p.add_argument(
        "--min-score",
        type=int,
        default=None,
        help="Exit non-zero when the readiness score is below this value.",
    )
    audit_p.add_argument(
        "--top",
        type=int,
        default=5,
        help="Maximum number of refactor recommendations (default: 5).",
    )
    audit_p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental JSON cache and force fresh AST parsing.",
    )
    audit_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )

    # suppressions
    sup_p = subparsers.add_parser(
        "suppressions",
        help="Audit inline suppression debt and enforce CI ratchet gates.",
    )
    sup_p.add_argument(
        "paths",
        nargs="*",
        default=None,
        help="Files or directories to scan (default: config `include` or current directory).",
    )
    sup_p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to asyncvet.toml or pyproject.toml.",
    )
    sup_p.add_argument("--json", action="store_true", help="Output JSON.")
    sup_p.add_argument("--markdown", action="store_true", help="Output Markdown.")
    sup_p.add_argument(
        "--fail-on-unused",
        action="store_true",
        help="Exit non-zero when a stale suppression exists.",
    )
    sup_p.add_argument(
        "--fail-on-unexplained",
        action="store_true",
        help="Exit non-zero when a suppression has no inline rationale.",
    )
    sup_p.add_argument(
        "--max-suppressions",
        type=int,
        default=None,
        help="Exit non-zero when the total suppression count exceeds this value.",
    )
    sup_p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable incremental JSON cache and force fresh AST parsing.",
    )
    sup_p.add_argument(
        "-j",
        "--jobs",
        type=str,
        default=None,
        help="Worker count for parallel cold indexing: positive int or 'auto' (default: 1).",
    )

    return parser


def _merge_cli_overrides(
    config: AsyncVetConfig,
    args: argparse.Namespace,
    *,
    default_use_cache: bool = False,
) -> AsyncVetConfig:
    select = config.select
    if getattr(args, "select", None):
        select = tuple(r.strip().upper() for r in args.select.split(",") if r.strip())

    ignore = config.ignore
    if getattr(args, "ignore", None):
        extra = tuple(r.strip().upper() for r in args.ignore.split(",") if r.strip())
        ignore = tuple(dict.fromkeys([*ignore, *extra]))

    max_depth = config.max_depth
    if getattr(args, "max_depth", None) is not None:
        if args.max_depth < 0 or args.max_depth > 64:
            raise ConfigError("--max-depth must be between 0 and 64.")
        max_depth = args.max_depth

    fail_on = config.fail_on
    if getattr(args, "fail_on", None) is not None:
        fail_on = Severity(args.fail_on)

    cache_dir = config.cache_dir
    if getattr(args, "cache_dir", None):
        cache_dir = str(args.cache_dir).strip()
        if not cache_dir:
            raise ConfigError("--cache-dir must not be empty.")

    use_cache = default_use_cache
    if getattr(args, "no_cache", False):
        use_cache = False

    jobs: int | str = config.jobs
    raw_jobs = getattr(args, "jobs", None)
    if raw_jobs is not None:
        try:
            parsed_jobs = resolve_job_count(raw_jobs)
        except ValueError as exc:
            raise ConfigError(f"Invalid --jobs value {raw_jobs!r}: {exc}") from exc
        jobs = (
            "auto"
            if isinstance(raw_jobs, str) and raw_jobs.strip().lower() == "auto"
            else parsed_jobs
        )

    warn_unused_ignores = config.warn_unused_ignores or bool(
        getattr(args, "warn_unused_ignores", False)
    )
    enable_plugins = config.enable_plugins or bool(getattr(args, "plugins", False))

    return AsyncVetConfig(
        include=config.include,
        exclude=config.exclude,
        select=select,
        ignore=ignore,
        per_file_ignores=config.per_file_ignores,
        max_depth=max_depth,
        fail_on=fail_on,
        extra_blocking_calls=config.extra_blocking_calls,
        safe_calls=config.safe_calls,
        offload_functions=config.offload_functions,
        offload_wrappers=config.offload_wrappers,
        max_file_size_bytes=config.max_file_size_bytes,
        cache_dir=cache_dir,
        use_cache=use_cache,
        jobs=jobs,
        custom_rules=config.custom_rules,
        enable_plugins=enable_plugins,
        warn_unused_ignores=warn_unused_ignores,
        baseline=config.baseline,
        cancellation_boundaries=config.cancellation_boundaries,
    )


def _validate_git_ref(ref: str) -> str:
    cleaned = ref.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or any(ch.isspace() or ch == "\x00" for ch in cleaned)
    ):
        raise ConfigError(f"Invalid git reference: {ref!r}")
    return cleaned


def _git_changed_rel_paths(ref: str, project_root: Path) -> set[str]:
    safe_ref = _validate_git_ref(ref)
    git_exe = shutil.which("git")
    if git_exe is None:
        raise ConfigError("git executable was not found on PATH.")
    top_res = subprocess.run(  # noqa: S603 - fixed git executable & validated ref
        [git_exe, "rev-parse", "--show-toplevel"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if top_res.returncode != 0:
        raise ConfigError("--changed-since requires running inside a git repository.")
    git_root = Path(top_res.stdout.strip()).resolve()

    diff_res = subprocess.run(  # noqa: S603 - fixed git executable & validated ref
        [
            git_exe,
            "-c",
            "core.quotepath=false",
            "diff",
            "--name-only",
            "--no-renames",
            "-z",
            safe_ref,
            "--",
        ],
        cwd=git_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    if diff_res.returncode != 0:
        err = diff_res.stderr.strip() or f"exit code {diff_res.returncode}"
        lowered = err.lower()
        hint = ""
        if any(
            token in lowered for token in ("unknown revision", "bad revision", "ambiguous argument")
        ):
            hint = (
                " (Hint: in shallow CI clones with `fetch-depth: 1`, "
                "fetch full history or checkout with `fetch-depth: 0`.)"
            )
        raise ConfigError(f"git diff failed for {safe_ref!r}: {err}{hint}")

    untracked_res = subprocess.run(  # noqa: S603 - fixed git executable
        [git_exe, "-c", "core.quotepath=false", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd=git_root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="surrogateescape",
        check=False,
    )
    raw_paths = [*diff_res.stdout.split("\x00"), *untracked_res.stdout.split("\x00")]
    rel_paths: set[str] = set()
    resolved_root = project_root.resolve()
    for raw_entry in raw_paths:
        if not raw_entry or not raw_entry.endswith(".py"):
            continue
        candidate = (git_root / raw_entry).resolve()
        with contextlib.suppress(ValueError):
            rel_paths.add(candidate.relative_to(resolved_root).as_posix())
    return rel_paths


def _resolve_targets_and_config(
    raw_paths: Sequence[str] | None,
    config_path: Path | None,
) -> tuple[tuple[Path, ...], AsyncVetConfig] | None:
    if raw_paths:
        targets = tuple(Path(p) for p in raw_paths)
        missing = [p for p in targets if not p.exists()]
        if missing:
            for m in missing:
                print(f"error: path does not exist: {m}", file=sys.stderr)
            return None
        config = load_config(targets[0].resolve(), config_path)
        return targets, config

    config = load_config(Path.cwd().resolve(), config_path)
    targets = tuple(Path(p) for p in config.include) if config.include else (Path("."),)
    missing = [p for p in targets if not p.exists()]
    if missing:
        for m in missing:
            print(f"error: configured include path does not exist: {m}", file=sys.stderr)
        return None
    return targets, config


def _cmd_check(args: argparse.Namespace) -> int:
    resolved = _resolve_targets_and_config(args.paths, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=True)

    if len(targets) == 1:
        first = targets[0].resolve()
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    if getattr(args, "watch", False):
        if args.fix or args.generate_baseline is not None:
            raise ConfigError("--watch cannot be combined with --fix or --generate-baseline.")
        return _watch_check(args, targets, config, project_root)
    return _check_once(args, targets, config, project_root)


def _watch_snapshot(
    targets: tuple[Path, ...], config: AsyncVetConfig, project_root: Path
) -> dict[Path, tuple[int, int, int, int, int, str]]:
    snapshot: dict[Path, tuple[int, int, int, int, int, str]] = {}
    paths = discover_python_files(tuple(p.resolve() for p in targets), project_root, config)
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            # A file can disappear between discovery and the metadata read.
            continue
        ctime_ns = getattr(stat, "st_ctime_ns", 0)
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
        snapshot[path] = (
            stat.st_mtime_ns,
            stat.st_size,
            ctime_ns,
            stat.st_dev,
            stat.st_ino,
            digest,
        )
    return snapshot


def _watch_check(
    args: argparse.Namespace,
    targets: tuple[Path, ...],
    config: AsyncVetConfig,
    project_root: Path,
) -> int:
    try:
        previous = _watch_snapshot(targets, config, project_root)
        _check_once(args, targets, config, project_root)
        sys.stdout.flush()
        while True:
            time.sleep(args.watch_interval)
            current = _watch_snapshot(targets, config, project_root)
            if current != previous:
                previous = current
                _check_once(args, targets, config, project_root)
                sys.stdout.flush()
    except KeyboardInterrupt:
        return 0


def _check_once(
    args: argparse.Namespace,
    targets: tuple[Path, ...],
    config: AsyncVetConfig,
    project_root: Path,
) -> int:
    changed_rel_paths: set[str] | None = None
    if getattr(args, "changed_since", None) is not None:
        changed_rel_paths = _git_changed_rel_paths(args.changed_since, project_root)

    diff_changed_lines: dict[str, set[int]] | None = None
    since_ref = getattr(args, "since", None)
    staged_flag = bool(getattr(args, "staged", False))
    if since_ref is not None or staged_flag:
        diff_changed_lines = get_git_changed_lines(
            project_root,
            since=since_ref,
            staged=staged_flag,
        )

    apply_fix = bool(getattr(args, "fix", False))
    show_diff = bool(getattr(args, "diff", False))
    include_unsafe = bool(getattr(args, "unsafe_fixes", False))
    fix_report = None
    if apply_fix or show_diff:
        fix_report = fix_paths(
            targets,
            config=config,
            root=project_root,
            dry_run=(not apply_fix),
            include_unsafe=include_unsafe,
        )
        if show_diff:
            for res in fix_report.file_results:
                if res.diff:
                    print(res.diff, end="" if res.diff.endswith("\n") else "\n")

    report = analyze_paths(targets, config=config, root=project_root)
    diagnostics = report.diagnostics
    if apply_fix and fix_report is not None:
        summary_msg = (
            f"Fixed {fix_report.total_applied} issue(s) across "
            f"{fix_report.files_modified} file(s); {len(diagnostics)} remaining."
        )
        print(summary_msg, file=sys.stdout if args.format == "text" else sys.stderr)

    if changed_rel_paths is not None and report._index is not None:
        impacted_fns = compute_impacted_scope(
            report._index, changed_rel_paths, max_depth=config.max_depth
        )
        diagnostics = tuple(
            d
            for d in diagnostics
            if d.location.as_posix_rel(report.root) in changed_rel_paths
            or d.enclosing_qualname in impacted_fns
            or any(
                hop.symbol in impacted_fns
                or hop.location.as_posix_rel(report.root) in changed_rel_paths
                for hop in d.call_chain
            )
        )

    changed_line_diagnostics: tuple[Diagnostic, ...] = ()
    if diff_changed_lines is not None:
        diagnostics = filter_diagnostics_by_git_diff(
            report,
            diff_changed_lines,
            scope=args.diff_scope,
            repo_root=project_root,
            index=report._index,
        )
        changed_line_diagnostics = filter_diagnostics_by_git_diff(
            report, diff_changed_lines, scope="lines", repo_root=project_root
        )

    if getattr(args, "generate_baseline", None) is not None:
        count = write_baseline(
            args.generate_baseline,
            diagnostics,
            root=report.root,
            all_diagnostics=report.diagnostics,
        )
        print(f"Wrote {count} baseline entry(s) to {args.generate_baseline}")
        return 0

    baseline_suppressed: int | None = None
    baseline_resolved: int | None = None
    effective_baseline: Path | None = args.baseline
    if effective_baseline is None and config.baseline:
        cfg_bl = Path(config.baseline)
        effective_baseline = cfg_bl if cfg_bl.is_absolute() else (report.root / cfg_bl)
    if effective_baseline is not None:
        entries = load_baseline_entries(effective_baseline)
        git_scoped = changed_rel_paths is not None or diff_changed_lines is not None
        filtered = filter_by_baseline_detailed(
            report.diagnostics,
            (entry.fingerprint for entry in entries),
            root=report.root,
            selected=diagnostics if git_scoped else None,
            changed=changed_line_diagnostics,
        )
        diagnostics = filtered.remaining
        baseline_suppressed = filtered.suppressed_count
        unparsed = tuple(path for path, _ in report.parse_errors)
        baseline_resolved = len(
            {
                entry.fingerprint
                for entry in entries
                if entry.fingerprint in filtered.resolved_fingerprints
                and entry_was_checked(entry, targets, root=report.root, unparsed=unparsed)
            }
        )

    if getattr(args, "statistics", False):
        if args.format == "json":
            rendered = format_statistics_json(
                report,
                diagnostics,
                baseline_suppressed=baseline_suppressed,
                baseline_resolved=baseline_resolved,
            )
        else:
            rendered = format_statistics(
                report,
                diagnostics,
                baseline_suppressed=baseline_suppressed,
                baseline_resolved=baseline_resolved,
            )
    elif args.format == "text":
        rendered = format_text(
            report,
            diagnostics,
            baseline_suppressed=baseline_suppressed,
            baseline_resolved=baseline_resolved,
        )
    elif args.format == "json":
        rendered = format_json(
            report,
            diagnostics,
            baseline_suppressed=baseline_suppressed,
            baseline_resolved=baseline_resolved,
        )
    elif args.format == "sarif":
        rendered = format_sarif(report, diagnostics)
    elif args.format == "gitlab":
        rendered = format_gitlab(report, diagnostics)
    elif args.format == "junit":
        rendered = format_junit(report, diagnostics)
    elif args.format == "rdjson":
        rendered = format_rdjson(report, diagnostics)
    elif args.format == "markdown":
        rendered = format_markdown(
            report,
            diagnostics,
            baseline_suppressed=baseline_suppressed,
            baseline_resolved=baseline_resolved,
        )
    elif args.format == "html":
        rendered = format_html(
            report,
            diagnostics,
            baseline_suppressed=baseline_suppressed,
            baseline_resolved=baseline_resolved,
        )
    else:
        rendered = format_github(report, diagnostics)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    elif rendered:
        print(rendered)

    if args.strict_parse and report.parse_errors:
        return 2

    failing = [d for d in diagnostics if d.severity.rank >= config.fail_on.rank]
    stale_failed = bool(
        getattr(args, "fail_on_stale_baseline", False) and (baseline_resolved or 0) > 0
    )
    if stale_failed:
        print(
            f"Error: {baseline_resolved} stale baseline entry(s) resolved and ready to prune.",
            file=sys.stderr,
        )
    return 1 if (failing or stale_failed) else 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    raw_paths = list(args.paths) if args.paths else []
    action = "create"
    if raw_paths and raw_paths[0] in ("create", "status"):
        action = raw_paths[0]
        raw_paths = raw_paths[1:]

    resolved = _resolve_targets_and_config(raw_paths or None, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=False)
    report = analyze_paths(targets, config=config)

    if action == "status":
        baseline_path = getattr(args, "baseline", None)
        if baseline_path is None:
            if config.baseline:
                cfg_bl = Path(config.baseline)
                baseline_path = cfg_bl if cfg_bl.is_absolute() else (report.root / cfg_bl)
            else:
                baseline_path = Path(".asyncvet-baseline.json")
        entries = load_baseline_entries(baseline_path)
        status = compute_baseline_status(
            report.diagnostics,
            entries,
            baseline_path=baseline_path,
            root=report.root,
            was_checked=lambda entry: entry_was_checked(
                entry,
                targets,
                root=report.root,
                unparsed=[path for path, _ in report.parse_errors],
            ),
        )
        if getattr(args, "json", False):
            print(json.dumps(status.to_dict(root=report.root), indent=2))
        else:
            print(format_baseline_status(status, root=report.root))
        return 0

    count = write_baseline(args.output, report.diagnostics, root=report.root)
    print(f"Wrote {count} baseline entry(s) to {args.output}")
    return 0


def _cmd_rules(args: argparse.Namespace) -> int:
    valid_categories = {
        *STABILITY_CATEGORIES,
        "blocking-io",
        "task-lifecycle",
        "event-loop",
    }
    raw_cat = getattr(args, "category", None)
    if raw_cat is not None:
        norm_cat = raw_cat.strip().lower().replace("_", "-")
        if norm_cat not in valid_categories:
            raise ConfigError(
                f"Invalid --category {raw_cat!r}; expected one of: "
                f"{', '.join(sorted(STABILITY_CATEGORIES))}."
            )
    entries = filter_rule_catalog(
        RULES,
        category=raw_cat,
        severity=getattr(args, "severity", None),
    )
    if getattr(args, "json", False):
        print(format_rules_json(entries))
    elif getattr(args, "markdown", False):
        print(format_rules_markdown(entries))
    elif entries:
        print(format_rules_text(entries))
    return 0


def _cmd_explain(rule_id: str, *, as_json: bool = False) -> int:
    spec = get_rule(rule_id)
    if spec is None:
        valid_ids = ", ".join(r.id for r in RULES)
        print(
            f"error: unknown rule '{rule_id}'. Valid rules: {valid_ids}. "
            "Run `asyncvet rules` for summaries.",
            file=sys.stderr,
        )
        return 2
    suppression = f"# asyncvet: ignore[{spec.id}]"
    stab = get_rule_stability(spec.id)
    if as_json:
        payload = {
            "id": spec.id,
            "name": spec.name,
            "severity": spec.severity.value,
            "category": spec.category.value,
            "stability": stab.stability if stab is not None else "stable",
            "since_version": stab.since_version if stab is not None else "1.0.0",
            "stability_category": stab.category if stab is not None else spec.category.value,
            "aliases": list(stab.aliases) if stab is not None else [],
            "summary": spec.summary,
            "explanation": spec.explanation,
            "bad_example": spec.bad_example,
            "good_example": spec.good_example,
            "suppression": suppression,
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(f"{spec.id}: {spec.name} [{spec.severity.value}] ({spec.category.value})")
    print(f"\nSummary:\n  {spec.summary}")
    print(f"\nWhy it matters:\n  {spec.explanation}")
    print("\nBad:")
    for line in spec.bad_example.splitlines():
        print(f"  {line}")
    print("\nGood:")
    for line in spec.good_example.splitlines():
        print(f"  {line}")
    print(f"\nSuppression:\n  {suppression}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    if args.output.exists() and not args.force:
        print(
            f"error: {args.output} already exists (pass --force to overwrite).",
            file=sys.stderr,
        )
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    template, frameworks = (
        detect_config_template(Path("pyproject.toml"))
        if args.detect
        else (DEFAULT_CONFIG_TEMPLATE, ())
    )
    args.output.write_text(template, encoding="utf-8")
    if frameworks:
        print(f"Detected frameworks: {', '.join(frameworks)}")
    print(f"Created {args.output}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cwd = Path.cwd().resolve()
    config_file: Path | None = None
    config_valid = True
    config_error: str | None = None
    config = AsyncVetConfig()
    hints: list[str] = []

    try:
        config_file = args.config.resolve() if args.config is not None else find_config_file(cwd)
        if config_file is not None or args.config is not None:
            config = load_config(cwd, args.config)
    except ConfigError as exc:
        config_valid = False
        config_error = str(exc)
        hints.append(f"Fix configuration error: {exc}")

    enabled_rules = [r.id for r in RULES if config.is_rule_enabled(r.id, "")]
    disabled_rules = [r.id for r in RULES if r.id not in set(enabled_rules)]

    pytest11_value: str | None = None
    for ep in importlib.metadata.entry_points(group="pytest11"):
        if ep.name == "asyncvet":
            pytest11_value = ep.value
            break
    pytest11_registered = pytest11_value is not None
    if not pytest11_registered:
        hints.append(
            "pytest11 plugin entry point missing; reinstall asyncvet "
            "(`uv sync` / `pip install -e .`)."
        )

    cache_path = Path(config.cache_dir)
    if not cache_path.is_absolute():
        cache_path = cwd / cache_path
    cache_entries = len(list(cache_path.glob("*.json"))) if cache_path.is_dir() else 0

    payload: dict[str, object] = {
        "asyncvet_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "config_file": str(config_file) if config_file is not None else None,
        "config_valid": config_valid,
        "config_error": config_error,
        "rules": {
            "total": len(RULES),
            "enabled": len(enabled_rules),
            "disabled": disabled_rules,
        },
        "pytest11_plugin": {
            "registered": pytest11_registered,
            "value": pytest11_value,
        },
        "cache_dir": {
            "path": str(cache_path),
            "exists": cache_path.is_dir(),
            "entries": cache_entries,
        },
        "hints": hints,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        cfg_label = (
            str(config_file) if config_file is not None else "none (using built-in defaults)"
        )
        cfg_status = "valid" if config_valid else f"INVALID ({config_error})"
        plugin_label = f"active ({pytest11_value})" if pytest11_registered else "not registered"
        print(f"asyncvet version : {__version__}")
        print(f"python version   : {platform.python_version()} ({platform.platform()})")
        print(f"config file      : {cfg_label} [{cfg_status}]")
        print(f"built-in rules   : {len(enabled_rules)}/{len(RULES)} enabled")
        print(f"pytest11 plugin  : {plugin_label}")
        print(f"cache dir        : {cache_path} ({cache_entries} cached file(s))")
        if hints:
            print("hints:")
            for hint in hints:
                print(f"  - {hint}")

    return 0 if config_valid else 1


def _cmd_graph(args: argparse.Namespace) -> int:
    resolved = _resolve_targets_and_config(args.paths, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=True)

    if len(targets) == 1:
        first = targets[0].resolve()
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    resolved_targets = tuple(t.resolve() for t in targets)
    files = discover_python_files(resolved_targets, project_root, config)
    index = index_project(files, project_root, config)

    graph = (
        build_full_graph(index, config)
        if getattr(args, "all_edges", False)
        else build_blocking_graph(index, config)
    )
    if args.format == "mermaid":
        rendered = render_graph_mermaid(graph)
    elif args.format == "dot":
        rendered = render_graph_dot(graph)
    else:
        rendered = render_graph_ascii(graph)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    elif rendered:
        print(rendered)
    return 0


def _cmd_trace(args: argparse.Namespace) -> int:
    import tempfile

    if (
        not math.isfinite(args.threshold_ms)
        or not math.isfinite(args.sample_interval_ms)
        or args.threshold_ms <= 0
        or args.sample_interval_ms <= 0
    ):
        print(
            "error: --threshold-ms and --sample-interval-ms must be finite positive numbers.",
            file=sys.stderr,
        )
        return 2

    target_tokens = list(args.target_args)
    if target_tokens and target_tokens[0] == "--":
        target_tokens = target_tokens[1:]
    if not target_tokens:
        print(
            "error: missing target script or `-m <module>` after `asyncvet trace`.",
            file=sys.stderr,
        )
        return 2

    mode = "script"
    if target_tokens[0] == "-m":
        target_tokens = target_tokens[1:]
        mode = "module"
        if not target_tokens:
            print("error: missing module name after `-m`.", file=sys.stderr)
            return 2

    fd, ipc_path_str = tempfile.mkstemp(prefix="asyncvet-trace-ipc-", suffix=".json")
    import os

    os.close(fd)
    ipc_path = Path(ipc_path_str)
    try:
        cmd = [
            sys.executable,
            "-m",
            "asyncvet._trace_runner",
            str(ipc_path),
            str(args.threshold_ms),
            str(args.sample_interval_ms),
            mode,
            *target_tokens,
        ]
        # Stream script output cleanly to stderr when --json is active so stdout stays pure JSON.
        completed = subprocess.run(  # noqa: S603
            cmd,
            stdout=sys.stderr if args.json else None,
            stderr=None,
            check=False,
        )
        payload: dict[str, Any] = {}
        if ipc_path.is_file():
            raw = ipc_path.read_text(encoding="utf-8").strip()
            if raw:
                payload = json.loads(raw)

        stalls = tuple(
            StallEvent(
                start_offset_ms=float(s["start_offset_ms"]),
                duration_ms=float(s["duration_ms"]),
                top_frame=str(s["top_frame"]),
                frames=tuple(str(f) for f in s["frames"]),
                task_count=int(s["task_count"]),
            )
            for s in payload.get("stalls", ())
        )
        hotspots = tuple(
            HotspotStat(
                function=str(h["function"]),
                location=str(h["location"]),
                count=int(h["count"]),
                total_ms=float(h["total_ms"]),
                max_ms=float(h["max_ms"]),
                p95_ms=float(h["p95_ms"]),
            )
            for h in payload.get("hotspots", ())
        )
        report = TraceReport(
            threshold_ms=float(payload.get("threshold_ms", args.threshold_ms)),
            sample_interval_ms=float(payload.get("sample_interval_ms", args.sample_interval_ms)),
            elapsed_ms=float(payload.get("elapsed_ms", 0.0)),
            stalls=stalls,
            hotspots=hotspots,
            task_count_start=int(payload.get("task_count_start", 0)),
            task_count_end=int(payload.get("task_count_end", 0)),
            task_count_delta=int(payload.get("task_count_delta", 0)),
        )
        if args.trace_out is not None:
            write_trace_json(args.trace_out, report)

        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.format_text())
        return completed.returncode
    finally:
        ipc_path.unlink(missing_ok=True)


def _cmd_fix(args: argparse.Namespace) -> int:
    resolved = _resolve_targets_and_config(args.paths, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=False)

    if len(targets) == 1:
        first = targets[0].resolve()
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    fix_report = fix_paths(
        targets,
        config=config,
        root=project_root,
        dry_run=bool(args.dry_run),
        include_unsafe=bool(getattr(args, "unsafe_fixes", False)),
    )
    remaining_report = analyze_paths(targets, config=config, root=project_root)

    if args.diff and not args.json:
        for res in fix_report.file_results:
            if res.diff:
                print(res.diff, end="" if res.diff.endswith("\n") else "\n")

    if args.json:
        payload = fix_report.to_dict()
        payload["remaining_diagnostics"] = len(remaining_report.diagnostics)
        print(json.dumps(payload, indent=2))
    else:
        verb = "Would fix" if fix_report.dry_run else "Fixed"
        print(
            f"{verb} {fix_report.total_applied} issue(s) across "
            f"{fix_report.files_modified} file(s); "
            f"{len(remaining_report.diagnostics)} remaining."
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    diff = compare_report_files(args.before, args.after)
    if args.format == "markdown":
        rendered = format_compare_markdown(diff)
    elif args.format == "json":
        rendered = format_compare_json(diff)
    elif args.format == "html":
        rendered = format_compare_html(diff)
    else:
        rendered = format_compare_text(diff)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    elif rendered:
        print(rendered)

    if args.fail_on_regression and diff.has_regressions:
        return 1
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    if args.top < 1:
        raise ConfigError("--top must be a positive integer.")
    resolved = _resolve_targets_and_config(args.paths, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=True)

    if len(targets) == 1:
        first = targets[0].resolve()
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    report = analyze_paths(targets, config=config, root=project_root)
    project_stats = compute_project_stats(report, report._index, top_n=args.top)
    if args.json:
        print(format_stats_json(project_stats))
    else:
        print(format_stats_text(project_stats))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    if args.top < 1:
        raise ConfigError("--top must be a positive integer.")
    if args.min_score is not None and not 0 <= args.min_score <= 100:
        raise ConfigError("--min-score must be between 0 and 100.")
    resolved = _resolve_targets_and_config(args.paths, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=True)

    if len(targets) == 1:
        first = targets[0].resolve()
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    report = analyze_paths(targets, config=config, root=project_root, jobs=config.jobs)
    audit = build_audit_report(
        targets,
        config=config,
        root=project_root,
        top_n=args.top,
        report=report,
    )
    fmt = "json" if args.json else "markdown" if args.markdown else args.format
    rendered = format_audit(audit, fmt)
    if args.output is not None:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)

    if args.min_score is not None and audit.score < args.min_score:
        print(
            f"error: readiness score {audit.score} is below --min-score {args.min_score}",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_suppressions(args: argparse.Namespace) -> int:
    if args.max_suppressions is not None and args.max_suppressions < 0:
        raise ConfigError("--max-suppressions must be zero or positive.")
    resolved = _resolve_targets_and_config(args.paths, args.config)
    if resolved is None:
        return 2
    targets, config = resolved
    config = _merge_cli_overrides(config, args, default_use_cache=True)

    if len(targets) == 1:
        first = targets[0].resolve()
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    report = analyze_paths(targets, config=config, root=project_root, jobs=config.jobs)
    audit = collect_suppressions(targets, config=config, root=project_root, report=report)
    fmt = "json" if args.json else "markdown" if args.markdown else "text"
    print(format_suppressions(audit, fmt))

    failed = False
    if args.fail_on_unused and audit.unused:
        print(f"error: {audit.unused} unused suppression(s) found", file=sys.stderr)
        failed = True
    if args.fail_on_unexplained and audit.unexplained:
        print(f"error: {audit.unexplained} unexplained suppression(s) found", file=sys.stderr)
        failed = True
    if args.max_suppressions is not None and audit.total > args.max_suppressions:
        print(
            f"error: {audit.total} suppressions exceed --max-suppressions {args.max_suppressions}",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "baseline":
            return _cmd_baseline(args)
        if args.command == "rules":
            return _cmd_rules(args)
        if args.command == "explain":
            return _cmd_explain(args.rule_id, as_json=bool(args.json))
        if args.command == "init":
            return _cmd_init(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "graph":
            return _cmd_graph(args)
        if args.command == "lsp":
            return run_lsp_server(config_path=args.config, debug=bool(args.debug))
        if args.command == "trace":
            return _cmd_trace(args)
        if args.command == "fix":
            return _cmd_fix(args)
        if args.command == "compare":
            return _cmd_compare(args)
        if args.command == "stats":
            return _cmd_stats(args)
        if args.command == "audit":
            return _cmd_audit(args)
        if args.command == "suppressions":
            return _cmd_suppressions(args)
    except (ConfigError, BaselineError, CompareError, GitDiffError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2
