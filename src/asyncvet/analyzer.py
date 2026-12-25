"""Main static analysis pipeline running rules `AV001`-`AV013` and `AV015`-`AV022`."""

from __future__ import annotations

import ast
import fnmatch
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

from asyncvet.callgraph import (
    find_transitive_blocking_calls,
    is_nested_loop_call,
    resolve_blocking_signature,
    resolve_project_callees,
)
from asyncvet.cfg import (
    ControlFlowGraph,
    build_cfg,
    detect_back_edges,
    reachable_blocks,
    solve_forward_dataflow,
)
from asyncvet.concurrency_rules import (
    collect_v060_raw_diagnostics,
    evaluate_v060_interprocedural,
    has_v060_rule_hints,
)
from asyncvet.config import AsyncVetConfig, load_config
from asyncvet.dataflow import collect_v050_raw_diagnostics, has_v050_cfg_hints
from asyncvet.indexer import (
    CallSite,
    FunctionInfo,
    ModuleInfo,
    ProjectIndex,
    _is_coroutine_producer,
    discover_python_files,
    expr_to_dotted,
    extract_snippet,
    index_project,
    save_uncached_modules_to_cache,
)
from asyncvet.lock_and_fanout_rules import evaluate_v070
from asyncvet.loop_fanout import LoopFanoutProver, is_fixed_size_iter
from asyncvet.models import (
    AnalysisReport,
    CallHop,
    Category,
    Diagnostic,
    Location,
    RawIntraDiagnostic,
    Severity,
    compute_fingerprint,
)
from asyncvet.plugins import (
    AsyncVetPlugin,
    PluginContext,
    discover_plugins,
    evaluate_custom_rules,
    run_plugins_on_module,
)
from asyncvet.rules import RULE_MAP
from asyncvet.signatures import (
    ASYNC_RESOURCE_CONSTRUCTORS,
    BLOCKING_ITERATOR_CALLS,
    SYNC_LOCK_TYPES,
)
from asyncvet.taint_flow import resolve_higher_order_blocking_calls
from asyncvet.v1_rules import collect_v1_raw_diagnostics, has_v1_rule_hints


def analyze_paths(
    targets: Sequence[Path],
    *,
    config: AsyncVetConfig | None = None,
    root: Path | None = None,
    source_overrides: dict[Path, str] | None = None,
    jobs: int | str | None = None,
) -> AnalysisReport:
    """Analyze Python files and directories under *targets* and return `AnalysisReport`."""
    started = time.perf_counter()
    resolved_targets = tuple(t.resolve() for t in targets) if targets else (Path.cwd().resolve(),)

    if root is not None:
        project_root = root.resolve()
    elif len(resolved_targets) == 1:
        first = resolved_targets[0]
        project_root = first.parent if first.is_file() else first
    else:
        project_root = Path.cwd().resolve()

    active_config = config if config is not None else load_config(project_root)
    files = discover_python_files(resolved_targets, project_root, active_config)
    if source_overrides:
        known = {f.resolve() for f in files}
        for override_path in sorted(source_overrides, key=lambda p: p.as_posix()):
            resolved_override = override_path.resolve()
            if resolved_override.suffix != ".py" or resolved_override in known:
                continue
            if not resolved_override.is_relative_to(project_root):
                continue
            rel = resolved_override.relative_to(project_root).as_posix()
            if active_config.is_excluded(rel, resolved_override.name):
                continue
            known.add(resolved_override)
            files.append(override_path)
        files.sort(key=lambda p: p.as_posix())

    index = index_project(
        files,
        project_root,
        active_config,
        source_overrides=source_overrides,
        jobs=jobs,
    )

    diagnostics = _run_all_rules(index, active_config)
    diagnostics.sort(key=lambda d: d.sort_key())
    save_uncached_modules_to_cache(index, active_config)

    duration_ms = (time.perf_counter() - started) * 1000.0
    return AnalysisReport(
        diagnostics=tuple(diagnostics),
        files_scanned=index.files_scanned,
        functions_indexed=len(index.functions),
        parse_errors=tuple(index.parse_errors),
        duration_ms=duration_ms,
        root=project_root,
        _index=index,
    )


def _ensure_module_ast_loaded(mod: ModuleInfo) -> bool:
    """Lazily parse *mod.file* and re-attach `FunctionInfo.node` when loaded from cache."""
    if mod.tree is not None and all(fn.node is not None for fn in mod.functions):
        return True
    if not mod.file.is_file():
        return False
    try:
        source = mod.file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(mod.file))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return False

    mod.source = source
    mod.lines = tuple(source.splitlines())
    mod.tree = tree

    fn_nodes_by_qual: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    def _collect_nodes(body: Sequence[ast.stmt], parent_qual: str) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                cls_qual = f"{parent_qual}.{stmt.name}" if parent_qual else stmt.name
                _collect_nodes(stmt.body, cls_qual)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{parent_qual}.{stmt.name}" if parent_qual else stmt.name
                if qual not in fn_nodes_by_qual:
                    fn_nodes_by_qual[qual] = stmt
                _collect_nodes(stmt.body, f"{qual}.<locals>")

    _collect_nodes(tree.body, mod.module_name)
    for fn in mod.functions:
        if fn.node is None:
            matched = fn_nodes_by_qual.get(fn.qualname)
            if matched is not None:
                fn.node = matched
    return True


def _emit(
    diagnostics: list[Diagnostic],
    *,
    rule_id: str,
    mod: ModuleInfo,
    line: int,
    col: int,
    end_line: int | None,
    end_col: int | None,
    message: str,
    symbol: str | None,
    suggestion: str | None,
    expression: str,
    config: AsyncVetConfig,
    call_chain: tuple[CallHop, ...] = (),
    enclosing_qualname: str = "",
    noreturn_call_groups: tuple[tuple[str, ...], ...] = (),
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    if raw_sink is not None:
        raw_sink.append(
            RawIntraDiagnostic(
                rule_id=rule_id,
                line=line,
                col=col,
                end_line=end_line,
                end_col=end_col,
                message=message,
                symbol=symbol,
                suggestion=suggestion,
                expression=expression,
                enclosing_qualname=enclosing_qualname,
                noreturn_call_groups=noreturn_call_groups,
            )
        )
        return

    if not config.is_rule_enabled(rule_id, mod.rel_posix):
        return
    if mod.suppressions.is_suppressed(line, rule_id):
        if on_suppressed is not None:
            on_suppressed(mod, line, rule_id)
        return

    norm_expr = " ".join(expression.split())
    occ_index = 0
    if occ_tracker is not None:
        occ_key = (mod.rel_posix, enclosing_qualname, rule_id, symbol or "", norm_expr)
        occ_index = occ_tracker.get(occ_key, 0)
        occ_tracker[occ_key] = occ_index + 1

    spec = RULE_MAP[rule_id]
    loc = Location(
        file=mod.file,
        line=line,
        col=col,
        end_line=end_line,
        end_col=end_col,
    )
    fingerprint = compute_fingerprint(
        mod.rel_posix,
        rule_id,
        symbol,
        expression,
        enclosing_qualname=enclosing_qualname,
        occurrence_index=occ_index,
    )
    diagnostics.append(
        Diagnostic(
            rule_id=spec.id,
            rule_name=spec.name,
            message=message,
            severity=spec.severity,
            category=spec.category,
            location=loc,
            symbol=symbol,
            suggestion=suggestion,
            call_chain=call_chain,
            fingerprint=fingerprint,
            enclosing_qualname=enclosing_qualname,
            occurrence_index=occ_index,
        )
    )


def analyze_index(
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    target_rel_paths: set[str] | None = None,
) -> tuple[Diagnostic, ...]:
    """Run static rules on *index* (optionally scoped to *target_rel_paths*) and return sorted."""
    diagnostics: list[Diagnostic] = []
    extra_blocking = frozenset(config.extra_blocking_calls)
    safe_calls = frozenset(config.safe_calls)
    occ_tracker: dict[tuple[str, str, str, str, str], int] = {}

    used_ignore_all: dict[str, set[int]] = {}
    used_rule_ids: dict[str, dict[int, set[str]]] = {}

    def _record_suppression_hit(target_mod: ModuleInfo, hit_line: int, hit_rule: str) -> None:
        if hit_line in target_mod.suppressions.ignore_all_lines:
            used_ignore_all.setdefault(target_mod.rel_posix, set()).add(hit_line)
        rule_upper = hit_rule.upper()
        if rule_upper in target_mod.suppressions.ignore_rules_by_line.get(hit_line, ()):
            used_rule_ids.setdefault(target_mod.rel_posix, {}).setdefault(hit_line, set()).add(
                rule_upper
            )

    loaded_plugins: tuple[AsyncVetPlugin, ...] = ()
    if config.enable_plugins:
        loaded_plugins, plugin_warnings = discover_plugins()
        for warn in plugin_warnings:
            print(f"warning: {warn}", file=sys.stderr)

    in_scope_mods: list[ModuleInfo] = []

    for mod in index.modules.values():
        in_scope = target_rel_paths is None or mod.rel_posix in target_rel_paths
        if not in_scope:
            continue
        in_scope_mods.append(mod)
        if mod.cached_intra_diagnostics is None:
            raw_intra: list[RawIntraDiagnostic] = []
            mod_sync_lock_vars = frozenset(
                name for name, typ in mod.module_var_types.items() if typ in SYNC_LOCK_TYPES
            )
            has_import_create_task = any(v == "asyncio.create_task" for v in mod.imports.values())
            has_import_gather = any(v == "asyncio.gather" for v in mod.imports.values())
            mod_resource_aliases = frozenset(
                k for k, v in mod.imports.items() if v in ASYNC_RESOURCE_CONSTRUCTORS
            )
            has_resource_import = bool(mod_resource_aliases) or any(
                v.split(".", maxsplit=1)[0]
                in {"aiohttp", "httpx", "aiosqlite", "websockets", "asyncpg"}
                for v in mod.imports.values()
            )
            for fn in mod.functions:
                if not fn.is_async or not isinstance(fn.node, ast.AsyncFunctionDef):
                    if isinstance(fn.node, ast.FunctionDef):
                        may_av020, _, _ = has_v060_rule_hints(fn.node, mod=mod)
                        if may_av020:
                            raw_intra.extend(
                                collect_v060_raw_diagnostics(
                                    fn.node,
                                    fn,
                                    build_cfg(fn.node),
                                    mod,
                                    index,
                                    mod.rel_posix,
                                    hints=(True, False, False),
                                )
                            )
                    continue
                fn_node = fn.node
                fn_cfg: ControlFlowGraph | None = None

                def _get_cfg(
                    target_node: ast.FunctionDef | ast.AsyncFunctionDef = fn_node,
                ) -> ControlFlowGraph:
                    nonlocal fn_cfg
                    if fn_cfg is None:
                        fn_cfg = build_cfg(target_node)
                    return fn_cfg

                (
                    scope_nodes,
                    has_gather_hint,
                    has_create_task_hint,
                    has_with,
                    has_async_with,
                    has_try,
                    has_for_or_comp,
                    has_while,
                    has_acquire_call,
                    has_sync_lock_ctor,
                    has_async_suspension,
                    has_async_resource_hint,
                ) = _scan_own_scope_summary(
                    fn.node,
                    has_import_create_task=has_import_create_task,
                    has_import_gather=has_import_gather,
                    has_resource_import=has_resource_import,
                    mod_resource_aliases=mod_resource_aliases,
                )
                has_limiter = _has_async_limiter_for_fn(mod, fn)
                if not has_limiter and has_gather_hint:
                    _check_unbounded_gather(
                        diagnostics,
                        mod,
                        fn,
                        has_limiter,
                        config,
                        scope_nodes=scope_nodes,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_intra,
                    )
                _check_sync_locks_and_iterators_and_tasks(
                    diagnostics,
                    mod,
                    fn,
                    config,
                    scope_nodes=scope_nodes,
                    mod_sync_lock_vars=mod_sync_lock_vars,
                    has_with=has_with,
                    has_for_or_comp=has_for_or_comp,
                    has_acquire_call=has_acquire_call,
                    has_sync_lock_ctor=has_sync_lock_ctor,
                    has_create_task_hint=has_create_task_hint,
                    has_async_suspension=has_async_suspension,
                    get_cfg=_get_cfg,
                    occ_tracker=occ_tracker,
                    raw_sink=raw_intra,
                )
                if has_try or has_with or has_async_with:
                    _check_cancellation_and_retries(
                        diagnostics,
                        mod,
                        fn,
                        config,
                        scope_nodes=scope_nodes,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_intra,
                    )
                if has_while:
                    _check_async_loop_without_yield(
                        diagnostics,
                        mod,
                        fn,
                        config,
                        get_cfg=_get_cfg,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_intra,
                    )
                if has_async_resource_hint:
                    _check_unclosed_async_resources(
                        diagnostics,
                        mod,
                        fn,
                        config,
                        get_cfg=_get_cfg,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_intra,
                    )
                has_av018_hint, has_av019_hint = has_v050_cfg_hints(
                    fn_node,
                    scope_nodes=scope_nodes,
                    has_async_suspension=has_async_suspension,
                )
                if has_av018_hint or has_av019_hint:
                    raw_intra.extend(
                        collect_v050_raw_diagnostics(
                            fn_node,
                            fn,
                            _get_cfg(),
                            mod,
                            index,
                            mod.rel_posix,
                            hints=(has_av018_hint, has_av019_hint),
                        )
                    )
                may_av020, may_av021, may_av022 = has_v060_rule_hints(
                    fn_node,
                    mod=mod,
                    scope_nodes=scope_nodes,
                )
                if may_av020 or may_av021 or may_av022:
                    raw_intra.extend(
                        collect_v060_raw_diagnostics(
                            fn_node,
                            fn,
                            _get_cfg() if (may_av020 or may_av022) else None,
                            mod,
                            index,
                            mod.rel_posix,
                            hints=(may_av020, may_av021, may_av022),
                        )
                    )
                v1_hints = has_v1_rule_hints(
                    fn_node,
                    mod=mod,
                    scope_nodes=scope_nodes,
                )
                if any(v1_hints):
                    raw_intra.extend(
                        collect_v1_raw_diagnostics(
                            fn_node,
                            fn,
                            _get_cfg,
                            mod,
                            index,
                            mod.rel_posix,
                            hints=v1_hints,
                        )
                    )
            mod.cached_intra_diagnostics = raw_intra

        av001_matched_lines: set[int] = set()
        av004_matched_lines: set[int] = set()
        for fn in mod.functions:
            _check_unawaited_coroutines_cfg(
                diagnostics,
                mod,
                fn,
                index,
                config,
                occ_tracker=occ_tracker,
                on_suppressed=_record_suppression_hit,
            )
            if not fn.is_async:
                continue
            _check_direct_calls(
                diagnostics,
                mod,
                fn,
                index,
                config,
                extra_blocking=extra_blocking,
                safe_calls=safe_calls,
                occ_tracker=occ_tracker,
                av001_lines_sink=av001_matched_lines,
                av004_lines_sink=av004_matched_lines,
                on_suppressed=_record_suppression_hit,
            )
            _check_returned_task_helpers(
                diagnostics,
                mod,
                fn,
                index,
                config,
                occ_tracker=occ_tracker,
                on_suppressed=_record_suppression_hit,
            )
            _check_sync_lock_helpers_in_fn(
                diagnostics,
                mod,
                fn,
                index,
                config,
                occ_tracker=occ_tracker,
                on_suppressed=_record_suppression_hit,
            )

        selected_upper = {r.upper() for r in config.select}
        av020_explicitly_selected = "AV020" in selected_upper
        av026_explicitly_selected = "AV026" in selected_upper
        av029_explicitly_selected = "AV029" in selected_upper
        av005_raw_lines = (
            {r.line for r in mod.cached_intra_diagnostics if r.rule_id == "AV005"}
            if not av020_explicitly_selected
            else set()
        )
        av007_raw_lines = (
            {
                r.line
                for r in mod.cached_intra_diagnostics
                if r.rule_id == "AV007"
                and not (
                    r.noreturn_call_groups and _all_groups_noreturn(r.noreturn_call_groups, index)
                )
            }
            if (config.is_rule_enabled("AV007", mod.rel_posix) and not av029_explicitly_selected)
            else set()
        )
        av001_enabled = config.is_rule_enabled("AV001", mod.rel_posix)
        av004_enabled = config.is_rule_enabled("AV004", mod.rel_posix)
        cancellation_boundaries = config.cancellation_boundaries

        for raw in mod.cached_intra_diagnostics:
            if (
                raw.rule_id in {"AV007", "AV029"}
                and cancellation_boundaries
                and _matches_cancellation_boundary(raw.enclosing_qualname, cancellation_boundaries)
            ):
                continue
            if (
                raw.rule_id in {"AV007", "AV029"}
                and raw.noreturn_call_groups
                and _all_groups_noreturn(raw.noreturn_call_groups, index)
            ):
                continue
            if raw.rule_id == "AV020" and raw.line in av005_raw_lines:
                continue
            if raw.rule_id == "AV021" and av001_enabled and raw.line in av001_matched_lines:
                continue
            if (
                raw.rule_id == "AV026"
                and av004_enabled
                and not av026_explicitly_selected
                and raw.line in av004_matched_lines
            ):
                continue
            if raw.rule_id == "AV029" and raw.line in av007_raw_lines:
                continue
            _emit(
                diagnostics,
                rule_id=raw.rule_id,
                mod=mod,
                line=raw.line,
                col=raw.col,
                end_line=raw.end_line,
                end_col=raw.end_col,
                message=raw.message,
                symbol=raw.symbol,
                suggestion=raw.suggestion,
                expression=raw.expression,
                config=config,
                enclosing_qualname=raw.enclosing_qualname,
                occ_tracker=occ_tracker,
                on_suppressed=_record_suppression_hit,
            )

        if (config.custom_rules or loaded_plugins) and _ensure_module_ast_loaded(mod):
            if config.custom_rules:
                custom_hits: list[tuple[str, int, str]] = []
                diagnostics.extend(
                    evaluate_custom_rules(
                        mod.tree,
                        mod.rel_posix,
                        mod,
                        config.custom_rules,
                        config=config,
                        suppression_hits=custom_hits,
                    )
                )
                for _rel, hline, hrule in custom_hits:
                    _record_suppression_hit(mod, hline, hrule)
            if loaded_plugins:
                plugin_ctx = PluginContext(module=mod, project_index=index, config=config)
                plugin_diags, plugin_run_warnings = run_plugins_on_module(
                    loaded_plugins, plugin_ctx
                )
                for warn in plugin_run_warnings:
                    print(f"warning: {warn}", file=sys.stderr)
                for pdiag in plugin_diags:
                    if not config.is_rule_enabled(pdiag.rule_id, mod.rel_posix):
                        continue
                    if mod.suppressions.is_suppressed(pdiag.location.line, pdiag.rule_id):
                        _record_suppression_hit(mod, pdiag.location.line, pdiag.rule_id)
                        continue
                    diagnostics.append(pdiag)

    # Inter-procedural AV022 (cycle-safe async lock re-entrant deadlock detection).
    if any(config.is_rule_enabled("AV022", m.rel_posix) for m in in_scope_mods):
        for m in index.modules.values():
            if m.from_cache and m.has_async_lock_usage:
                _ensure_module_ast_loaded(m)
        av022_sup_hits: list[tuple[str, int, str]] = []
        av022_inter = evaluate_v060_interprocedural(
            index,
            config,
            target_rel_paths=target_rel_paths,
            suppression_hits=av022_sup_hits,
        )
        diagnostics.extend(av022_inter)
        for rel_p, hline, hrule in av022_sup_hits:
            target_mod = next((m for m in in_scope_mods if m.rel_posix == rel_p), None)
            if target_mod is not None:
                _record_suppression_hit(target_mod, hline, hrule)

    # Compiler-grade concurrency & deadlock rules AV023-AV025 (lazy, pre-gated).
    if any(
        config.is_rule_enabled(rule_id, m.rel_posix)
        for rule_id in ("AV023", "AV024", "AV025")
        for m in in_scope_mods
    ):
        v070_sup_hits: list[tuple[str, int, str]] = []
        av006_sites = {
            (d.location.file, d.location.line) for d in diagnostics if d.rule_id == "AV006"
        }
        diagnostics.extend(
            diag
            for diag in evaluate_v070(
                index,
                config,
                target_rel_paths=target_rel_paths,
                suppression_hits=v070_sup_hits,
            )
            # AV006 already reports the classic gather fan-out; AV023 adds the fan-out
            # patterns AV006 cannot see (task accumulation, limiter-aware resolution).
            if not (
                diag.rule_id == "AV023" and (diag.location.file, diag.location.line) in av006_sites
            )
        )
        for rel_p, hline, hrule in v070_sup_hits:
            target_mod = next((m for m in in_scope_mods if m.rel_posix == rel_p), None)
            if target_mod is not None:
                _record_suppression_hit(target_mod, hline, hrule)

    # Loop-based unbounded TaskGroup / create_task fan-out (AV014, lazy pre-gated).
    av006_av023_fns = {d.enclosing_qualname for d in diagnostics if d.rule_id in {"AV006", "AV023"}}
    for mod in in_scope_mods:
        if not config.is_rule_enabled("AV014", mod.rel_posix):
            continue
        for fn in mod.functions:
            _check_loop_task_fanout_av014(
                diagnostics,
                mod,
                fn,
                index,
                config,
                av006_av023_fns=av006_av023_fns,
                occ_tracker=occ_tracker,
                on_suppressed=_record_suppression_hit,
            )

    # Inter-procedural rules AV002 & transitive AV004.
    extra_offloads = frozenset(config.serialized_offloads())
    blk_hits, loop_hits = find_transitive_blocking_calls(
        index,
        max_depth=config.max_depth,
        extra_blocking=extra_blocking,
        safe_calls=safe_calls,
        extra_offloads=extra_offloads,
        async_rel_filter=target_rel_paths,
    )
    seen_av002: set[tuple[str, int, int, str]] = set()
    for hit in blk_hits:
        seen_av002.add(
            (hit.async_fn.rel_posix, hit.entry_call.line, hit.entry_call.col, hit.blocking_name)
        )
        mod = index.modules[hit.async_fn.module_name]
        suggestion = (
            hit.signature.suggestion
            if hit.signature is not None
            else "Offload synchronous work using `await asyncio.to_thread(...)`."
        )
        _emit(
            diagnostics,
            rule_id="AV002",
            mod=mod,
            line=hit.entry_call.line,
            col=hit.entry_call.col,
            end_line=hit.entry_call.end_line,
            end_col=hit.entry_call.end_col,
            message=(
                f"Transitive blocking call `{hit.blocking_name}` reachable from "
                f"`{hit.async_fn.name}` via `{hit.entry_call.callee_raw}`"
            ),
            symbol=hit.blocking_name,
            suggestion=suggestion,
            expression=f"{hit.entry_call.expression}->{hit.blocking_name}",
            config=config,
            call_chain=hit.chain,
            enclosing_qualname=hit.async_fn.qualname,
            occ_tracker=occ_tracker,
            on_suppressed=_record_suppression_hit,
        )

    ho_hits = resolve_higher_order_blocking_calls(
        index,
        max_depth=config.max_depth,
        extra_blocking=extra_blocking,
        safe_calls=safe_calls,
        extra_offloads=extra_offloads,
        async_rel_filter=target_rel_paths,
    )
    for ho_hit in ho_hits:
        ho_key = (
            ho_hit.async_fn.rel_posix,
            ho_hit.entry_call.line,
            ho_hit.entry_call.col,
            ho_hit.blocking_name,
        )
        if ho_key in seen_av002:
            continue
        seen_av002.add(ho_key)
        mod = index.modules[ho_hit.async_fn.module_name]
        suggestion = (
            ho_hit.signature.suggestion
            if ho_hit.signature is not None
            else "Offload synchronous work using `await asyncio.to_thread(...)`."
        )
        _emit(
            diagnostics,
            rule_id="AV002",
            mod=mod,
            line=ho_hit.entry_call.line,
            col=ho_hit.entry_call.col,
            end_line=ho_hit.entry_call.end_line,
            end_col=ho_hit.entry_call.end_col,
            message=(
                f"Transitive higher-order blocking call `{ho_hit.blocking_name}` reachable from "
                f"`{ho_hit.async_fn.name}` via `{ho_hit.entry_call.callee_raw}`"
            ),
            symbol=ho_hit.blocking_name,
            suggestion=suggestion,
            expression=f"{ho_hit.entry_call.expression}->{ho_hit.blocking_name}",
            config=config,
            call_chain=ho_hit.chain,
            enclosing_qualname=ho_hit.async_fn.qualname,
            occ_tracker=occ_tracker,
            on_suppressed=_record_suppression_hit,
        )

    for loop_hit in loop_hits:
        mod = index.modules[loop_hit.async_fn.module_name]
        _emit(
            diagnostics,
            rule_id="AV004",
            mod=mod,
            line=loop_hit.entry_call.line,
            col=loop_hit.entry_call.col,
            end_line=loop_hit.entry_call.end_line,
            end_col=loop_hit.entry_call.end_col,
            message=(
                f"Nested event-loop call `{loop_hit.loop_call_name}` reachable from "
                f"`{loop_hit.async_fn.name}` via `{loop_hit.entry_call.callee_raw}`"
            ),
            symbol=loop_hit.loop_call_name,
            suggestion="Await the underlying coroutine directly instead of starting a new loop.",
            expression=f"{loop_hit.entry_call.expression}->{loop_hit.loop_call_name}",
            config=config,
            call_chain=loop_hit.chain,
            enclosing_qualname=loop_hit.async_fn.qualname,
            occ_tracker=occ_tracker,
            on_suppressed=_record_suppression_hit,
        )

    if config.warn_unused_ignores:
        ignored_upper = {r.upper() for r in config.ignore}
        if "UNUSED-IGNORE" not in ignored_upper:
            for mod in in_scope_mods:
                used_all = used_ignore_all.get(mod.rel_posix, set())
                used_by_line = used_rule_ids.get(mod.rel_posix, {})
                for line in sorted(mod.suppressions.ignore_all_lines):
                    if line not in used_all:
                        expr = f"line:{line} # asyncvet: ignore"
                        diagnostics.append(
                            Diagnostic(
                                rule_id="unused-ignore",
                                rule_name="unused-ignore",
                                message=(
                                    "Unused `# asyncvet: ignore` suppression "
                                    "(no diagnostic occurred on this line)"
                                ),
                                severity=Severity.WARNING,
                                category=Category.CONCURRENCY,
                                location=Location(file=mod.file, line=line, col=1),
                                symbol=None,
                                suggestion="Remove the unused `# asyncvet: ignore` comment.",
                                fingerprint=compute_fingerprint(
                                    mod.rel_posix, "unused-ignore", None, expr
                                ),
                            )
                        )
                for line, rids in sorted(mod.suppressions.asyncvet_rules_by_line.items()):
                    used_here = used_by_line.get(line, set())
                    for rid in sorted(r for r in rids if r not in used_here):
                        expr = f"line:{line} # asyncvet: ignore[{rid}]"
                        diagnostics.append(
                            Diagnostic(
                                rule_id="unused-ignore",
                                rule_name="unused-ignore",
                                message=(
                                    f"Unused `# asyncvet: ignore[{rid}]` suppression "
                                    f"(rule `{rid}` did not trigger on this line)"
                                ),
                                severity=Severity.WARNING,
                                category=Category.CONCURRENCY,
                                location=Location(file=mod.file, line=line, col=1),
                                symbol=rid,
                                suggestion=f"Remove unused `{rid}` suppression.",
                                fingerprint=compute_fingerprint(
                                    mod.rel_posix, "unused-ignore", rid, expr
                                ),
                            )
                        )

    diagnostics.sort(key=lambda d: d.sort_key())
    return tuple(diagnostics)


def _run_all_rules(index: ProjectIndex, config: AsyncVetConfig) -> list[Diagnostic]:
    return list(analyze_index(index, config))


def _has_async_limiter_for_fn(mod: ModuleInfo, fn: FunctionInfo) -> bool:
    cls_info = mod.classes.get(fn.class_qualname) if fn.class_qualname else None
    nested_prefix = f"{fn.qualname}.<locals>."
    has_nested_limiter = any(
        other.has_async_limiter and other.qualname.startswith(nested_prefix)
        for other in mod.functions
    )
    return (
        fn.has_async_limiter
        or has_nested_limiter
        or (cls_info.has_async_limiter if cls_info else False)
    )


def _check_direct_calls(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    extra_blocking: frozenset[str],
    safe_calls: frozenset[str],
    occ_tracker: dict[tuple[str, str, str, str, str], int],
    av001_lines_sink: set[int] | None = None,
    av004_lines_sink: set[int] | None = None,
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    av001_enabled = config.is_rule_enabled("AV001", mod.rel_posix)
    av004_enabled = config.is_rule_enabled("AV004", mod.rel_posix)
    for call in fn.calls:
        if call.is_offloaded:
            continue

        # AV004 direct nested event loop call
        loop_name = is_nested_loop_call(call, index)
        if loop_name is not None:
            if av004_enabled and av004_lines_sink is not None:
                av004_lines_sink.add(call.line)
            _emit(
                diagnostics,
                rule_id="AV004",
                mod=mod,
                line=call.line,
                col=call.col,
                end_line=call.end_line,
                end_col=call.end_col,
                message=f"Nested event-loop call `{loop_name}` inside async function `{fn.name}`",
                symbol=loop_name,
                suggestion="Use `await ...` directly instead of starting an event loop.",
                expression=call.expression,
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                on_suppressed=on_suppressed,
            )
            continue

        # AV001 direct blocking call (avoid double-firing with AV012 when it's a for-iter call)
        if not (call.in_for_iter and _matches_blocking_iterator(call)):
            blk = resolve_blocking_signature(call, extra_blocking, safe_calls)
            if blk is not None:
                if av001_enabled and av001_lines_sink is not None:
                    av001_lines_sink.add(call.line)
                matched_name, sig = blk
                detail = sig.summary if sig else "performs blocking work on the event loop"
                suggestion = (
                    sig.suggestion
                    if sig
                    else "Wrap blocking work with `await asyncio.to_thread(...)`."
                )
                _emit(
                    diagnostics,
                    rule_id="AV001",
                    mod=mod,
                    line=call.line,
                    col=call.col,
                    end_line=call.end_line,
                    end_col=call.end_col,
                    message=f"Direct blocking call `{matched_name}` ({detail}) in `{fn.name}`",
                    symbol=matched_name,
                    suggestion=suggestion,
                    expression=call.expression,
                    config=config,
                    enclosing_qualname=fn.qualname,
                    occ_tracker=occ_tracker,
                    on_suppressed=on_suppressed,
                )

        # AV011 unawaited coroutine call (bare statement calling project async def)
        if call.is_bare_stmt and not call.is_awaited and not call.is_returned:
            for target_fn in resolve_project_callees(call, index):
                if (
                    target_fn.is_async
                    and not target_fn.is_async_generator
                    and not target_fn.is_async_context_manager
                ):
                    _emit(
                        diagnostics,
                        rule_id="AV011",
                        mod=mod,
                        line=call.line,
                        col=call.col,
                        end_line=call.end_line,
                        end_col=call.end_col,
                        message=(
                            f"Coroutine `{target_fn.qualname}` called without `await` "
                            "or task scheduling"
                        ),
                        symbol=target_fn.qualname,
                        suggestion=(
                            f"Await `{call.callee_raw}(...)` or schedule it via "
                            "`asyncio.create_task(...)`."
                        ),
                        expression=call.expression,
                        config=config,
                        enclosing_qualname=fn.qualname,
                        occ_tracker=occ_tracker,
                        on_suppressed=on_suppressed,
                    )
                    break


def _emit_av015(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    *,
    line: int,
    col: int,
    end_line: int | None,
    end_col: int | None,
    callee_raw: str,
    symbol: str,
    expression: str,
    var_name: str | None,
    config: AsyncVetConfig,
    occ_tracker: dict[tuple[str, str, str, str, str], int],
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    msg = (
        f"Coroutine variable `{var_name}` from `{symbol}` may go unawaited along a "
        f"control-flow path in `{fn.name}`"
        if var_name
        else f"Coroutine from `{symbol}` called without `await` or task scheduling in `{fn.name}`"
    )
    _emit(
        diagnostics,
        rule_id="AV015",
        mod=mod,
        line=line,
        col=col,
        end_line=end_line,
        end_col=end_col,
        message=msg,
        symbol=symbol,
        suggestion=(
            f"Await `{callee_raw}(...)` directly, return/yield it, or schedule it via "
            "`asyncio.create_task(...)`."
        ),
        expression=expression,
        config=config,
        enclosing_qualname=fn.qualname,
        occ_tracker=occ_tracker,
        on_suppressed=on_suppressed,
    )


def _resolves_to_coro_producer(
    candidates: tuple[str, ...],
    index: ProjectIndex,
) -> FunctionInfo | None:
    for cand in candidates:
        target_fn = index.functions.get(cand)
        if target_fn is not None and _is_coroutine_producer(target_fn):
            return target_fn
    return None


def _check_sync_lock_helpers_in_fn(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    occ_tracker: dict[tuple[str, str, str, str, str], int],
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    """Detect `AV013` when async code holds a `@contextmanager` sync-lock helper across `await`."""
    has_helper = any(
        (tfn := index.functions.get(c)) is not None and tfn.sync_lock_cm is not None
        for cs in fn.calls
        for c in cs.resolved_candidates
    )
    if not has_helper or not _ensure_module_ast_loaded(mod) or fn.node is None:
        return

    cm_calls_by_pos: dict[tuple[int, int], str] = {}
    for cs in fn.calls:
        for tfn in resolve_project_callees(cs, index):
            if tfn.sync_lock_cm is not None:
                cm_calls_by_pos[(cs.line, cs.col)] = tfn.sync_lock_cm
                break
    if not cm_calls_by_pos:
        return

    def _resolve_helper_lock(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Call):
            return cm_calls_by_pos.get((expr.lineno, expr.col_offset + 1))
        return None

    _check_sync_lock_held_across_await(
        diagnostics,
        mod,
        fn,
        config,
        is_sync_lock_expr=_resolve_helper_lock,
        scope_nodes=list(_walk_own_scope(fn.node)),
        occ_tracker=occ_tracker,
        on_suppressed=on_suppressed,
        allow_helper_calls=True,
    )


def _check_returned_task_helpers(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    occ_tracker: dict[tuple[str, str, str, str, str], int],
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    """Detect `AV005` when a helper returns an `asyncio.Task` whose reference is lost."""
    has_helper = any(
        (tfn := index.functions.get(c)) is not None and tfn.returns_task
        for cs in fn.calls
        for c in cs.resolved_candidates
    )
    if not has_helper or not _ensure_module_ast_loaded(mod) or fn.node is None:
        return

    task_calls_by_pos: dict[tuple[int, int], FunctionInfo] = {}
    for cs in fn.calls:
        for tfn in resolve_project_callees(cs, index):
            if tfn.returns_task:
                task_calls_by_pos[(cs.line, cs.col)] = tfn
                break
    if not task_calls_by_pos:
        return

    events = _collect_scope_events_ordered(fn.node)
    global_nonlocal: set[str] = set()
    for node, _, _ in events:
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            global_nonlocal.update(node.names)

    def _extract_producer(val: ast.AST | None) -> tuple[ast.Call, FunctionInfo] | None:
        if isinstance(val, ast.Call):
            tfn = task_calls_by_pos.get((val.lineno, val.col_offset + 1))
            if tfn is not None and not tfn.is_async:
                return val, tfn
        elif isinstance(val, ast.Await) and isinstance(val.value, ast.Call):
            tfn = task_calls_by_pos.get((val.value.lineno, val.value.col_offset + 1))
            if tfn is not None and tfn.is_async:
                return val.value, tfn
        return None

    for node, _, _ in events:
        if isinstance(node, ast.Expr):
            prod = _extract_producer(node.value)
            if prod is not None:
                call_node, tfn = prod
                _emit(
                    diagnostics,
                    rule_id="AV005",
                    mod=mod,
                    line=call_node.lineno,
                    col=call_node.col_offset + 1,
                    end_line=getattr(call_node, "end_lineno", None),
                    end_col=getattr(call_node, "end_col_offset", None),
                    message=(
                        f"Task returned by `{tfn.name}` in `{fn.name}` is discarded "
                        "and may be garbage-collected"
                    ),
                    symbol=tfn.qualname,
                    suggestion=("Store the returned `Task` in a set/container, or `await` it."),
                    expression=extract_snippet(mod.lines, node.value, f"{tfn.name}(...)"),
                    config=config,
                    enclosing_qualname=fn.qualname,
                    occ_tracker=occ_tracker,
                    on_suppressed=on_suppressed,
                )

    var_bindings: list[tuple[str, ast.Call, int, _LoopNode | None, _BranchPath]] = []
    subscript_bindings: list[tuple[str, bool, ast.Call, int, _LoopNode | None, _BranchPath]] = []

    def _bind(
        target: ast.AST,
        value: ast.AST | None,
        idx: int,
        loop: _LoopNode | None,
        branch: _BranchPath,
    ) -> None:
        prod = _extract_producer(value)
        if prod is None:
            return
        call_node, _ = prod
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            subscript_bindings.append(
                (
                    target.value.id,
                    _is_static_subscript_slice(target.slice),
                    call_node,
                    idx,
                    loop,
                    branch,
                )
            )
        else:
            for name in _extract_assigned_names(target):
                var_bindings.append((name, call_node, idx, loop, branch))

    for idx, (node, loop, branch) in enumerate(events):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _bind(tgt, node.value, idx, loop, branch)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            _bind(node.target, node.value, idx, loop, branch)

    loop_node_indices: dict[int, set[int]] = {}
    for idx, (_node, loop, _branch) in enumerate(events):
        if loop is not None:
            loop_node_indices.setdefault(id(loop), set()).add(idx)

    for var_name, call_node, bind_idx, enclosing_loop, origin_branch in var_bindings:
        if var_name in global_nonlocal or var_name in mod.module_var_types:
            continue
        if enclosing_loop is not None:
            allowed_indices = loop_node_indices.get(id(enclosing_loop), set())
            end_idx: int | None = max(allowed_indices) + 1 if allowed_indices else bind_idx + 1
            retained = _is_task_var_retained(
                var_name,
                events,
                start_idx=bind_idx + 1,
                end_idx=end_idx,
                mod=mod,
                global_nonlocal=global_nonlocal,
                in_loop=True,
                origin_branch=origin_branch,
            )
        else:
            next_rebind = _find_next_rebind_idx(var_name, var_bindings, bind_idx, origin_branch)
            retained = _is_task_var_retained(
                var_name,
                events,
                start_idx=bind_idx + 1,
                end_idx=next_rebind,
                mod=mod,
                global_nonlocal=global_nonlocal,
                in_loop=False,
                origin_branch=origin_branch,
            )
        if not retained:
            _emit(
                diagnostics,
                rule_id="AV005",
                mod=mod,
                line=call_node.lineno,
                col=call_node.col_offset + 1,
                end_line=getattr(call_node, "end_lineno", None),
                end_col=getattr(call_node, "end_col_offset", None),
                message=(
                    f"Task `{var_name}` returned by helper is never awaited or "
                    f"retained in `{fn.name}`"
                ),
                symbol="asyncio.create_task",
                suggestion="Keep a strong reference (`tasks.add(task)`) or await the task.",
                expression=f"{var_name} = ...",
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                on_suppressed=on_suppressed,
            )

    for (
        dict_name,
        is_static_key,
        call_node,
        bind_idx,
        enclosing_loop,
        origin_branch,
    ) in subscript_bindings:
        if enclosing_loop is not None and is_static_key:
            allowed_indices = loop_node_indices.get(id(enclosing_loop), set())
            end_idx = max(allowed_indices) + 1 if allowed_indices else bind_idx + 1
            live = _is_local_container_live(
                dict_name,
                events,
                start_idx=bind_idx + 1,
                end_idx=end_idx,
                mod=mod,
                global_nonlocal=set(),
                origin_branch=origin_branch,
            )
        else:
            live = _is_local_container_live(
                dict_name,
                events,
                start_idx=bind_idx + 1,
                mod=mod,
                global_nonlocal=global_nonlocal,
                origin_branch=origin_branch,
            )
        if not live:
            _emit(
                diagnostics,
                rule_id="AV005",
                mod=mod,
                line=call_node.lineno,
                col=call_node.col_offset + 1,
                end_line=getattr(call_node, "end_lineno", None),
                end_col=getattr(call_node, "end_col_offset", None),
                message=(
                    f"Task inside dictionary `{dict_name}` is never awaited or "
                    f"retained in `{fn.name}`"
                ),
                symbol="asyncio.create_task",
                suggestion="Use unique keys and await (`await asyncio.wait(tasks.values())`).",
                expression=f"{dict_name}[...] = ...",
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                on_suppressed=on_suppressed,
            )


def _check_unawaited_coroutines_cfg(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    occ_tracker: dict[tuple[str, str, str, str, str], int],
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    """Emit `AV015` for stored/dropped coroutine variables and bare `-> Coroutine` sync calls."""
    seen_locs: set[tuple[int, int]] = set()
    for drop in fn.coro_var_drops:
        target_fn = _resolves_to_coro_producer(drop.resolved_candidates, index)
        if target_fn is None:
            continue
        loc_key = (drop.line, drop.col)
        if loc_key in seen_locs:
            continue
        seen_locs.add(loc_key)
        _emit_av015(
            diagnostics,
            mod,
            fn,
            line=drop.line,
            col=drop.col,
            end_line=drop.end_line,
            end_col=drop.end_col,
            callee_raw=drop.callee_raw,
            symbol=target_fn.qualname,
            expression=drop.expression,
            var_name=drop.var_name,
            config=config,
            occ_tracker=occ_tracker,
            on_suppressed=on_suppressed,
        )

    for call in fn.calls:
        if call.is_bare_stmt and not call.is_awaited and not call.is_returned:
            for target_fn in resolve_project_callees(call, index):
                # Async def bare statements inside `async def` are covered by AV011.
                if fn.is_async and target_fn.is_async:
                    break
                if _is_coroutine_producer(target_fn):
                    loc_key = (call.line, call.col)
                    if loc_key not in seen_locs:
                        seen_locs.add(loc_key)
                        _emit_av015(
                            diagnostics,
                            mod,
                            fn,
                            line=call.line,
                            col=call.col,
                            end_line=call.end_line,
                            end_col=call.end_col,
                            callee_raw=call.callee_raw,
                            symbol=target_fn.qualname,
                            expression=call.expression,
                            var_name=None,
                            config=config,
                            occ_tracker=occ_tracker,
                            on_suppressed=on_suppressed,
                        )
                    break


def _matches_blocking_iterator(call: CallSite) -> str | None:
    for cand in call.resolved_candidates:
        if cand in BLOCKING_ITERATOR_CALLS:
            return cand
    return None


def _is_small_constant_range_starred(arg: ast.Starred) -> bool:
    """Return True for bounded `range(N)` comprehensions with N <= 20."""
    val = arg.value
    generators: list[ast.comprehension] | None = None
    if isinstance(val, (ast.ListComp, ast.GeneratorExp)):
        generators = val.generators
    if not generators or len(generators) != 1:
        return False
    it = generators[0].iter
    return bool(
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Name)
        and it.func.id == "range"
        and len(it.args) == 1
        and isinstance(it.args[0], ast.Constant)
        and isinstance(it.args[0].value, int)
        and 0 <= it.args[0].value <= 20
    )


def _check_unbounded_gather(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    has_limiter: bool,
    config: AsyncVetConfig,
    *,
    scope_nodes: list[ast.AST],
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    if has_limiter:
        return

    for node in scope_nodes:
        if not isinstance(node, ast.Call):
            continue
        raw = expr_to_dotted(node.func)
        if not raw:
            continue
        resolved = _resolve_dotted_in_mod(raw, mod)
        if resolved != "asyncio.gather":
            continue

        # Only flag dynamic `*starred` fan-outs that aren't small constant `range(N)`.
        starred_args = [
            arg
            for arg in node.args
            if isinstance(arg, ast.Starred) and not _is_small_constant_range_starred(arg)
        ]
        if not starred_args:
            continue

        expr = extract_snippet(mod.lines, node, raw)
        _emit(
            diagnostics,
            rule_id="AV006",
            mod=mod,
            line=node.lineno,
            col=node.col_offset + 1,
            end_line=getattr(node, "end_lineno", None),
            end_col=getattr(node, "end_col_offset", None),
            message=(
                f"Unbounded `asyncio.gather` fan-out in `{fn.name}` without a "
                "`Semaphore` or `CapacityLimiter`"
            ),
            symbol="asyncio.gather",
            suggestion="Guard dynamic fan-out with `asyncio.Semaphore(limit)` or a worker pool.",
            expression=expr,
            config=config,
            enclosing_qualname=fn.qualname,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )


def _is_small_constant_loop_iter(it: ast.AST) -> bool:
    """Return True for bounded `range(<= 20)` or small literal sequences (`<= 20` items)."""
    if (
        isinstance(it, ast.Call)
        and isinstance(it.func, ast.Name)
        and it.func.id == "range"
        and len(it.args) == 1
        and not it.keywords
        and isinstance(it.args[0], ast.Constant)
        and isinstance(it.args[0].value, int)
        and not isinstance(it.args[0].value, bool)
        and 0 <= it.args[0].value <= 20
    ):
        return True
    if isinstance(it, (ast.Tuple, ast.List, ast.Set)) and len(it.elts) <= 20:
        return not any(isinstance(elt, ast.Starred) for elt in it.elts)
    return False


def _check_loop_task_fanout_av014(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    av006_av023_fns: set[str],
    occ_tracker: dict[tuple[str, str, str, str, str], int],
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
) -> None:
    """Detect `AV014` unbounded `TaskGroup.create_task` / `create_task` loop fan-out."""
    if not fn.is_async:
        return
    has_spawn_call = any(
        cs.callee_raw.endswith(("create_task", "ensure_future", "start_soon")) for cs in fn.calls
    )
    if not has_spawn_call or not _ensure_module_ast_loaded(mod) or fn.node is None:
        return

    tg_vars: set[str] = {name for name, typ in fn.local_types.items() if _is_task_group_type(typ)}
    nursery_vars: set[str] = {
        name
        for name, typ in fn.local_types.items()
        if any(tok in typ for tok in ("TaskGroup", "Nursery", "create_task_group", "open_nursery"))
    }
    for sub in _walk_own_scope(fn.node):
        if isinstance(sub, ast.AsyncWith):
            for item in sub.items:
                if isinstance(item.context_expr, ast.Call) and isinstance(
                    item.optional_vars, ast.Name
                ):
                    raw_ctx = expr_to_dotted(item.context_expr.func) or ""
                    resolved_ctx = _resolve_dotted_in_mod(raw_ctx, mod)
                    if raw_ctx.endswith("TaskGroup"):
                        tg_vars.add(item.optional_vars.id)
                    if any(
                        tok in raw_ctx or tok in resolved_ctx
                        for tok in ("TaskGroup", "create_task_group", "open_nursery")
                    ):
                        nursery_vars.add(item.optional_vars.id)

    av014_explicitly_selected = "AV014" in {r.upper() for r in config.select}
    prover = LoopFanoutProver(fn, mod, index, _ensure_module_ast_loaded)
    fn_node = fn.node

    def _loop_calls(
        node: ast.AST, loops: tuple[ast.For | ast.AsyncFor, ...]
    ) -> Iterator[tuple[ast.Call, tuple[ast.For | ast.AsyncFor, ...]]]:
        """Yield each call with the enclosing loops whose iteration count is not fixed."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, ast.Call) and loops:
            yield node, loops
        body_loops = loops
        if isinstance(node, (ast.For, ast.AsyncFor)) and not (
            _is_small_constant_loop_iter(node.iter) or is_fixed_size_iter(node.iter, fn_node, mod)
        ):
            body_loops = (*loops, node)
        for field_name, value in ast.iter_fields(node):
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    yield from _loop_calls(child, body_loops if field_name == "body" else loops)

    for stmt in fn_node.body:
        for inner, loops in _loop_calls(stmt, ()):
            is_nursery_start = (
                isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "start_soon"
                and isinstance(inner.func.value, ast.Name)
                and inner.func.value.id in nursery_vars
            )
            is_tg_create = (
                isinstance(inner.func, ast.Attribute)
                and inner.func.attr == "create_task"
                and isinstance(inner.func.value, ast.Name)
                and inner.func.value.id in tg_vars
            )
            is_create_task = is_tg_create or _is_create_task_call(inner, mod, fn, tg_vars)
            if not (is_create_task or is_nursery_start):
                continue
            if (
                not is_tg_create
                and not is_nursery_start
                and not av014_explicitly_selected
                and fn.qualname in av006_av023_fns
            ):
                continue
            if all(prover.is_bounded(inner, loop) for loop in loops):
                continue
            raw = expr_to_dotted(inner.func) or "create_task"
            expr = extract_snippet(mod.lines, inner, f"{raw}(...)")
            _emit(
                diagnostics,
                rule_id="AV014",
                mod=mod,
                line=inner.lineno,
                col=inner.col_offset + 1,
                end_line=getattr(inner, "end_lineno", None),
                end_col=getattr(inner, "end_col_offset", None),
                message=(
                    f"Unbounded loop task fan-out via `{raw}` in `{fn.name}` without "
                    "a `Semaphore` or `CapacityLimiter`"
                ),
                symbol=raw,
                suggestion=(
                    "Guard loop-spawned tasks with `asyncio.Semaphore` / "
                    "`anyio.CapacityLimiter`, or drain tasks in fixed batches."
                ),
                expression=expr,
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                on_suppressed=on_suppressed,
            )


_ASYNC_RESOURCE_SUFFIXES: frozenset[str] = frozenset(
    {"ClientSession", "AsyncClient", "connect", "create_pool"}
)
_RESOURCE_CLOSE_METHODS: frozenset[str] = frozenset(
    {"close", "aclose", "terminate", "shutdown", "release", "__aexit__", "__exit__"}
)
_READONLY_INSPECT_CALLS: frozenset[str] = frozenset(
    {"print", "repr", "str", "type", "id", "len", "isinstance", "issubclass", "bool"}
)


def _match_async_resource_ctor(
    call: ast.Call,
    mod: ModuleInfo,
    param_names: set[str],
) -> str | None:
    raw = expr_to_dotted(call.func)
    if not raw:
        return None
    head = raw.split(".", maxsplit=1)[0]
    if head in param_names or head not in mod.imports:
        return None
    resolved = _resolve_dotted_in_mod(raw, mod)
    if resolved in ASYNC_RESOURCE_CONSTRUCTORS:
        return resolved
    return None


def _collect_external_and_closure_names(fn_node: ast.AST) -> tuple[set[str], set[str]]:
    """Return `(closure_load_names, nonlocal_or_global_names)` for *fn_node*'s own scope."""
    load_names: set[str] = set()
    ext_names: set[str] = set()
    nested: list[ast.AST] = []
    stack: list[ast.AST] = list(getattr(fn_node, "body", ()))
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            nested.append(cur)
            continue
        if isinstance(cur, ast.ClassDef):
            continue
        if isinstance(cur, (ast.Global, ast.Nonlocal)):
            ext_names.update(cur.names)
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    for closure in nested:
        for node in ast.walk(closure):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                load_names.add(node.id)
    return load_names, ext_names


def _consume_resource_names_in_expr(
    expr: ast.AST,
    active: dict[str, set[int]],
) -> None:
    if not active:
        return
    stack: list[ast.AST] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.attr in _RESOURCE_CLOSE_METHODS:
                active.pop(node.value.id, None)
            elif not isinstance(node.value, ast.Name):
                stack.append(node.value)
            continue
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.attr in _RESOURCE_CLOSE_METHODS or (
                    node.func.attr in {"append", "add", "extend", "insert", "update", "setdefault"}
                ):
                    pass
                else:
                    # Method invocation (`await session.get(...)`) does NOT close it;
                    # attribute close checks handle `session.close()`.
                    pass
                if node.func.attr in _RESOURCE_CLOSE_METHODS:
                    active.pop(node.func.value.id, None)
            else:
                stack.append(node.func)

            raw_callee = expr_to_dotted(node.func) or ""
            is_readonly = raw_callee in _READONLY_INSPECT_CALLS
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    if not is_readonly:
                        active.pop(arg.id, None)
                elif isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
                    if not is_readonly:
                        active.pop(arg.value.id, None)
                else:
                    stack.append(arg)
            for kw in node.keywords:
                if isinstance(kw.value, ast.Name):
                    if not is_readonly:
                        active.pop(kw.value.id, None)
                else:
                    stack.append(kw.value)
            continue
        for child in ast.iter_child_nodes(node):
            stack.append(child)


def _check_unclosed_async_resources(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    get_cfg: Callable[[], ControlFlowGraph] | None = None,
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    """Emit `AV017` when an async client/connection/pool opens outside `async with` and leaks."""
    if fn.node is None:
        return
    # Fast check: module must import a head used by any constructor in ASYNC_RESOURCE_CONSTRUCTORS.
    param_names = {
        a.arg for a in (*fn.node.args.posonlyargs, *fn.node.args.args, *fn.node.args.kwonlyargs)
    }
    closure_vars, ext_vars = _collect_external_and_closure_names(fn.node)
    skip_vars = closure_vars | ext_vars
    bare_leaks: list[tuple[ast.Call, str]] = []
    candidates: dict[int, tuple[str, ast.Call, str]] = {}

    def _scan_stmts_shallow(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.Expr):
                val = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
                if isinstance(val, ast.Call):
                    ctor = _match_async_resource_ctor(val, mod, param_names)
                    if ctor is not None:
                        bare_leaks.append((val, ctor))
                for sub in ast.walk(stmt.value):
                    if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        sub_val = sub.value.value if isinstance(sub.value, ast.Await) else sub.value
                        if isinstance(sub_val, ast.Call):
                            ctor = _match_async_resource_ctor(sub_val, mod, param_names)
                            if ctor is not None and sub.target.id not in skip_vars:
                                candidates[id(sub.value)] = (sub.target.id, sub_val, ctor)
                continue
            if isinstance(stmt, ast.Assign):
                val = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
                if (
                    isinstance(val, ast.Call)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    tname = stmt.targets[0].id
                    ctor = _match_async_resource_ctor(val, mod, param_names)
                    if ctor is not None and tname not in skip_vars:
                        candidates[id(stmt.value)] = (tname, val, ctor)
                continue
            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                val = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
                if isinstance(val, ast.Call) and isinstance(stmt.target, ast.Name):
                    tname = stmt.target.id
                    ctor = _match_async_resource_ctor(val, mod, param_names)
                    if ctor is not None and tname not in skip_vars:
                        candidates[id(stmt.value)] = (tname, val, ctor)
                continue
            if isinstance(stmt, ast.If):
                for sub in ast.walk(stmt.test):
                    if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        sub_val = sub.value.value if isinstance(sub.value, ast.Await) else sub.value
                        if isinstance(sub_val, ast.Call):
                            ctor = _match_async_resource_ctor(sub_val, mod, param_names)
                            if ctor is not None and sub.target.id not in skip_vars:
                                candidates[id(sub.value)] = (sub.target.id, sub_val, ctor)
                _scan_stmts_shallow(stmt.body)
                _scan_stmts_shallow(stmt.orelse)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _scan_stmts_shallow(stmt.body)
                _scan_stmts_shallow(stmt.orelse)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _scan_stmts_shallow(stmt.body)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                _scan_stmts_shallow(stmt.body)
                for h in stmt.handlers:
                    _scan_stmts_shallow(h.body)
                _scan_stmts_shallow(stmt.orelse)
                _scan_stmts_shallow(stmt.finalbody)
            elif isinstance(stmt, ast.Match):
                for c in stmt.cases:
                    _scan_stmts_shallow(c.body)

    _scan_stmts_shallow(fn.node.body)

    emitted_locs: set[tuple[int, int]] = set()
    for call_node, ctor in bare_leaks:
        loc_key = (call_node.lineno, call_node.col_offset + 1)
        if loc_key in emitted_locs:
            continue
        emitted_locs.add(loc_key)
        expr = extract_snippet(mod.lines, call_node, ctor).splitlines()[0]
        _emit(
            diagnostics,
            rule_id="AV017",
            mod=mod,
            line=call_node.lineno,
            col=call_node.col_offset + 1,
            end_line=getattr(call_node, "end_lineno", None),
            end_col=getattr(call_node, "end_col_offset", None),
            message=(
                f"Async resource `{ctor}` created outside `async with` "
                f"is never closed in `{fn.name}`"
            ),
            symbol=ctor,
            suggestion=ASYNC_RESOURCE_CONSTRUCTORS[ctor],
            expression=expr,
            config=config,
            enclosing_qualname=fn.qualname,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )

    if not candidates:
        return

    cfg = get_cfg() if get_cfg is not None else build_cfg(fn.node)
    leaked_ids: set[int] = set()

    def _freeze(d: dict[str, set[int]]) -> tuple[tuple[str, tuple[int, ...]], ...]:
        return tuple((k, tuple(sorted(v))) for k, v in sorted(d.items()) if v)

    def _thaw(st: tuple[tuple[str, tuple[int, ...]], ...]) -> dict[str, set[int]]:
        return {k: set(v) for k, v in st}

    def _meet(
        states: list[tuple[tuple[str, tuple[int, ...]], ...]],
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        merged: dict[str, set[int]] = {}
        for st in states:
            for k, vs in st:
                merged.setdefault(k, set()).update(vs)
        return _freeze(merged)

    def _pop_names_in_expr(expr: ast.AST | None, active: dict[str, set[int]]) -> None:
        if expr is None or not active:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name):
                active.pop(sub.id, None)

    def _apply_stmt(stmt: ast.stmt, active: dict[str, set[int]]) -> None:
        if isinstance(stmt, ast.Return):
            # Keep non-returned active vars propagating through CFG exit / enclosing finally blocks!
            _pop_names_in_expr(stmt.value, active)
            return
        if isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                _consume_resource_names_in_expr(stmt.exc, active)
            active.clear()
            return
        if isinstance(stmt, (ast.Yield, ast.YieldFrom)):
            _pop_names_in_expr(getattr(stmt, "value", None), active)
            return
        if isinstance(stmt, ast.Assign):
            _consume_resource_names_in_expr(stmt.value, active)
            val_id = id(stmt.value)
            alias_ids: set[int] | None = None
            if isinstance(stmt.value, ast.Name) and stmt.value.id in active:
                alias_ids = active.pop(stmt.value.id)
            if not all(isinstance(t, ast.Name) for t in stmt.targets):
                _pop_names_in_expr(stmt.value, active)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    old_ids = active.get(target.id)
                    if old_ids:
                        for old_id in old_ids:
                            if old_id != val_id and (not alias_ids or old_id not in alias_ids):
                                leaked_ids.add(old_id)
                        active.pop(target.id, None)
                    if alias_ids and target.id not in skip_vars:
                        active.setdefault(target.id, set()).update(alias_ids)
                    elif val_id in candidates and candidates[val_id][0] == target.id:
                        active.setdefault(target.id, set()).add(val_id)
            return
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                _consume_resource_names_in_expr(stmt.value, active)
                if not isinstance(stmt.target, ast.Name):
                    _pop_names_in_expr(stmt.value, active)
            if isinstance(stmt.target, ast.Name):
                val_id = id(stmt.value) if stmt.value is not None else -1
                old_ids = active.get(stmt.target.id)
                if old_ids:
                    for old_id in old_ids:
                        if old_id != val_id:
                            leaked_ids.add(old_id)
                    active.pop(stmt.target.id, None)
                if val_id in candidates and candidates[val_id][0] == stmt.target.id:
                    active.setdefault(stmt.target.id, set()).add(val_id)
            return
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        for sub in ast.walk(stmt):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(sub, (ast.Yield, ast.YieldFrom)) and sub.value is not None:
                _pop_names_in_expr(sub.value, active)
            elif isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                _consume_resource_names_in_expr(sub.value, active)
                val_id = id(sub.value)
                old_ids = active.get(sub.target.id)
                if old_ids:
                    for old_id in old_ids:
                        if old_id != val_id:
                            leaked_ids.add(old_id)
                    active.pop(sub.target.id, None)
                if val_id in candidates and candidates[val_id][0] == sub.target.id:
                    active.setdefault(sub.target.id, set()).add(val_id)
        if not isinstance(
            stmt,
            (
                ast.If,
                ast.While,
                ast.For,
                ast.AsyncFor,
                ast.With,
                ast.AsyncWith,
                ast.Try,
                ast.TryStar,
                ast.Match,
            ),
        ):
            _consume_resource_names_in_expr(stmt, active)

    reach = reachable_blocks(cfg)
    in_states: dict[int, tuple[tuple[str, tuple[int, ...]], ...]] = {}
    out_states: dict[int, tuple[tuple[str, tuple[int, ...]], ...]] = {}
    wl: deque[int] = deque(sorted(reach))
    inq: set[int] = set(reach)
    budget = max(256, len(reach) * 8)
    iters = 0
    while wl and iters < budget:
        iters += 1
        bid = wl.popleft()
        inq.discard(bid)
        if bid == cfg.entry_id:
            in_val: tuple[tuple[str, tuple[int, ...]], ...] = ()
        else:
            pvals = [
                out_states[p]
                for p in cfg.blocks[bid].preds
                if p in out_states and (p, bid) not in cfg.exc_edges
            ]
            in_val = _meet(pvals) if pvals else ()
        active = _thaw(in_val)
        for ev_kind, ev_node in cfg.blocks[bid].events:
            if ev_kind in {"if_test", "match_subject", "match_guard"}:
                for sub in ast.walk(ev_node):
                    if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                        _consume_resource_names_in_expr(sub.value, active)
                        val_id = id(sub.value)
                        old_ids = active.get(sub.target.id)
                        if old_ids:
                            for old_id in old_ids:
                                if old_id != val_id:
                                    leaked_ids.add(old_id)
                            active.pop(sub.target.id, None)
                        if val_id in candidates and candidates[val_id][0] == sub.target.id:
                            active.setdefault(sub.target.id, set()).add(val_id)
                _consume_resource_names_in_expr(ev_node, active)
            elif ev_kind == "loop_head" and isinstance(ev_node, (ast.For, ast.AsyncFor, ast.While)):
                test_or_iter = (
                    ev_node.iter if isinstance(ev_node, (ast.For, ast.AsyncFor)) else ev_node.test
                )
                _consume_resource_names_in_expr(test_or_iter, active)
            elif ev_kind == "with_enter" and isinstance(ev_node, (ast.With, ast.AsyncWith)):
                for item in ev_node.items:
                    if isinstance(ev_node, ast.AsyncWith):
                        _pop_names_in_expr(item.context_expr, active)
                    else:
                        _consume_resource_names_in_expr(item.context_expr, active)
            elif ev_kind == "stmt" and isinstance(ev_node, ast.stmt):
                _apply_stmt(ev_node, active)
        out_val = _freeze(active)
        if bid not in out_states or out_states[bid] != out_val or in_states.get(bid) != in_val:
            in_states[bid] = in_val
            out_states[bid] = out_val
            for succ in cfg.blocks[bid].succs:
                if succ in reach and succ not in inq:
                    wl.append(succ)
                    inq.add(succ)

    for _var, ids in in_states.get(cfg.exit_id, ()):
        leaked_ids.update(ids)

    for cid in sorted(
        leaked_ids,
        key=lambda i: (candidates[i][1].lineno, candidates[i][1].col_offset),
    ):
        var_name, call_node, ctor = candidates[cid]
        loc_key = (call_node.lineno, call_node.col_offset + 1)
        if loc_key in emitted_locs:
            continue
        emitted_locs.add(loc_key)
        expr = extract_snippet(mod.lines, call_node, ctor).splitlines()[0]
        _emit(
            diagnostics,
            rule_id="AV017",
            mod=mod,
            line=call_node.lineno,
            col=call_node.col_offset + 1,
            end_line=getattr(call_node, "end_lineno", None),
            end_col=getattr(call_node, "end_col_offset", None),
            message=(
                f"Async resource `{var_name}` from `{ctor}` may remain unclosed along a "
                f"control-flow path in `{fn.name}`"
            ),
            symbol=ctor,
            suggestion=ASYNC_RESOURCE_CONSTRUCTORS[ctor],
            expression=expr,
            config=config,
            enclosing_qualname=fn.qualname,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )


def _check_sync_locks_and_iterators_and_tasks(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    scope_nodes: list[ast.AST],
    mod_sync_lock_vars: frozenset[str] | None = None,
    has_with: bool = True,
    has_for_or_comp: bool = True,
    has_acquire_call: bool = True,
    has_sync_lock_ctor: bool = True,
    has_create_task_hint: bool = True,
    has_async_suspension: bool = True,
    get_cfg: Callable[[], ControlFlowGraph] | None = None,
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    cls_info = mod.classes.get(fn.class_qualname) if fn.class_qualname else None
    sync_lock_vars: set[str] = (
        set(mod_sync_lock_vars)
        if mod_sync_lock_vars is not None
        else {name for name, typ in mod.module_var_types.items() if typ in SYNC_LOCK_TYPES}
    )
    sync_lock_attrs: set[str] = set()
    blocking_iter_vars: set[str] = set()

    for name, typ in fn.local_types.items():
        if typ in SYNC_LOCK_TYPES:
            sync_lock_vars.add(name)
        else:
            sync_lock_vars.discard(name)
            if typ in {"builtins.open", "io.open"}:
                blocking_iter_vars.add(name)
    if cls_info is not None:
        visited_cls: set[str] = set()
        cls_queue: deque[str] = deque([cls_info.qualname])
        while cls_queue:
            cqual = cls_queue.popleft()
            if cqual in visited_cls:
                continue
            visited_cls.add(cqual)
            cobj = mod.classes.get(cqual)
            if cobj is None:
                continue
            for attr, typ in cobj.attr_types.items():
                if typ in SYNC_LOCK_TYPES:
                    sync_lock_attrs.add(attr)
            cls_queue.extend(cobj.bases)

    def _is_sync_lock_expr(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name) and expr.id in sync_lock_vars:
            return expr.id
        if (
            isinstance(expr, ast.Attribute)
            and isinstance(expr.value, ast.Name)
            and expr.value.id == "self"
            and expr.attr in sync_lock_attrs
        ):
            return f"self.{expr.attr}"
        if isinstance(expr, ast.Call):
            dotted = expr_to_dotted(expr.func)
            if dotted:
                head = dotted.split(".")[0]
                resolved = (
                    ".".join([mod.imports[head], *dotted.split(".")[1:]])
                    if head in mod.imports
                    else dotted
                )
                if resolved in SYNC_LOCK_TYPES:
                    return resolved
        return None

    if has_for_or_comp:
        for node in scope_nodes:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                raw = expr_to_dotted(node.value.func)
                if raw in {"open", "io.open", "builtins.open"}:
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            blocking_iter_vars.add(target.id)
            elif isinstance(node, ast.With):
                for item in node.items:
                    if (
                        isinstance(item.context_expr, ast.Call)
                        and expr_to_dotted(item.context_expr.func)
                        in {"open", "io.open", "builtins.open"}
                        and isinstance(item.optional_vars, ast.Name)
                    ):
                        blocking_iter_vars.add(item.optional_vars.id)

    has_lock_candidates = bool(sync_lock_vars or sync_lock_attrs or has_sync_lock_ctor)
    if (
        (has_with and has_lock_candidates)
        or (has_acquire_call and has_lock_candidates)
        or has_for_or_comp
    ):
        for node in scope_nodes:
            if isinstance(node, ast.With) and has_lock_candidates:
                for item in node.items:
                    lock_name = _is_sync_lock_expr(item.context_expr)
                    if lock_name is not None:
                        _emit(
                            diagnostics,
                            rule_id="AV003",
                            mod=mod,
                            line=item.context_expr.lineno,
                            col=item.context_expr.col_offset + 1,
                            end_line=getattr(item.context_expr, "end_lineno", None),
                            end_col=getattr(item.context_expr, "end_col_offset", None),
                            message=(
                                f"Synchronous lock `{lock_name}` acquired via `with` in "
                                f"async function `{fn.name}`"
                            ),
                            symbol=lock_name,
                            suggestion=(
                                "Replace `threading.Lock` with `asyncio.Lock` + `async with`."
                            ),
                            expression=f"with {lock_name}",
                            config=config,
                            enclosing_qualname=fn.qualname,
                            occ_tracker=occ_tracker,
                            raw_sink=raw_sink,
                        )
            elif isinstance(node, ast.Call) and has_acquire_call and has_lock_candidates:
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "acquire"
                    and (lock_name := _is_sync_lock_expr(node.func.value)) is not None
                ):
                    _emit(
                        diagnostics,
                        rule_id="AV003",
                        mod=mod,
                        line=node.lineno,
                        col=node.col_offset + 1,
                        end_line=getattr(node, "end_lineno", None),
                        end_col=getattr(node, "end_col_offset", None),
                        message=(
                            f"Synchronous lock `{lock_name}.acquire()` called inside "
                            f"async function `{fn.name}`"
                        ),
                        symbol=lock_name,
                        suggestion="Use `async with asyncio.Lock():` instead.",
                        expression=f"{lock_name}.acquire()",
                        config=config,
                        enclosing_qualname=fn.qualname,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_sink,
                    )
            elif isinstance(node, (ast.For, ast.comprehension)):
                _check_blocking_for_iter(
                    diagnostics,
                    mod,
                    fn,
                    node.iter,
                    blocking_iter_vars,
                    config,
                    occ_tracker=occ_tracker,
                    raw_sink=raw_sink,
                )

    has_exitstack = has_with and any(
        name in {"contextlib", "contextlib.ExitStack"} for name in mod.imports.values()
    )
    if has_async_suspension and (
        (has_lock_candidates and (has_with or has_acquire_call)) or has_exitstack
    ):
        _check_sync_lock_held_across_await(
            diagnostics,
            mod,
            fn,
            config,
            is_sync_lock_expr=_is_sync_lock_expr,
            scope_nodes=scope_nodes if has_exitstack else (),
            get_cfg=get_cfg,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )
    if has_create_task_hint:
        _check_dangling_tasks(
            diagnostics,
            mod,
            fn,
            config,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )


def _rebinds_stack_name(node: ast.AST, name: str) -> bool:
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
        dotted = expr_to_dotted(node)
        if dotted is not None and dotted.startswith(name + "."):
            return True
    return _binds_guard_name(node, name) or (
        isinstance(node, (ast.Import, ast.ImportFrom))
        and any((a.asname or a.name.partition(".")[0]) == name for a in node.names)
    )


def _direct_exitstack_scopes(
    scope_nodes: Sequence[ast.AST], mod: ModuleInfo, fn: FunctionInfo
) -> dict[str, tuple[str, set[ast.AST]]]:
    """Map uniquely bound imported ExitStack variables and aliases to `(owner_id, scope_nodes)`."""
    rebound_names: dict[str, bool] = {}

    def _is_rebound(name: str) -> bool:
        cached = rebound_names.get(name)
        if cached is not None:
            return cached
        res = sum(1 for node in scope_nodes if _rebinds_stack_name(node, name)) > 1
        rebound_names[name] = res
        return res

    # 1. Pre-constructed `stack = contextlib.ExitStack()` assignments.
    ctor_vars: dict[str, ast.AST] = {}
    for stmt in scope_nodes:
        target: ast.AST | None = None
        value: ast.AST | None = None
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target, value = stmt.targets[0], stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            target, value = stmt.target, stmt.value
        if not isinstance(target, ast.Name) or not isinstance(value, ast.expr):
            continue
        constructor = _zero_arg_call(value)
        if constructor is None:
            continue
        if _guard_refers_to_import(
            constructor.func, frozenset({"contextlib.ExitStack"}), mod, fn
        ) and not _is_rebound(target.id):
            ctor_vars[target.id] = target

    # 2. Direct `with ExitStack() as stack:` and `with preconstructed_stack [as s]:`.
    scopes: dict[str, tuple[str, set[ast.AST]]] = {}
    for stmt in scope_nodes:
        if not isinstance(stmt, ast.With):
            continue
        stmt_scope = set(_walk_own_scope(stmt))
        for item in stmt.items:
            target = item.optional_vars
            constructor = _zero_arg_call(item.context_expr)
            if isinstance(target, ast.Name) and constructor is not None:
                name = target.id
                if not _guard_refers_to_import(
                    constructor.func, frozenset({"contextlib.ExitStack"}), mod, fn
                ):
                    continue
                if any(
                    other is not target and _rebinds_stack_name(other, name)
                    for other in scope_nodes
                ):
                    continue
                scopes[name] = (f"{stmt.lineno}:{name}", stmt_scope)
            elif isinstance(item.context_expr, ast.Name) and item.context_expr.id in ctor_vars:
                primary = item.context_expr.id
                owner = f"{stmt.lineno}:{primary}"
                scopes[primary] = (owner, stmt_scope)
                if (
                    isinstance(target, ast.Name)
                    and target.id != primary
                    and not _is_rebound(target.id)
                ):
                    scopes[target.id] = (owner, stmt_scope)

    if not scopes:
        return scopes

    # 3. Single-assignment aliases (`alias = stack`) resolved up to fixed point.
    changed = True
    while changed:
        changed = False
        for stmt in scope_nodes:
            alias_target: ast.AST | None = None
            alias_src: ast.AST | None = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                alias_target, alias_src = stmt.targets[0], stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                alias_target, alias_src = stmt.target, stmt.value
            if (
                isinstance(alias_target, ast.Name)
                and isinstance(alias_src, ast.Name)
                and alias_src.id in scopes
                and alias_target.id not in scopes
                and not _is_rebound(alias_target.id)
            ):
                scopes[alias_target.id] = scopes[alias_src.id]
                changed = True
    return scopes


def _check_sync_lock_held_across_await(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    is_sync_lock_expr: Callable[[ast.AST], str | None],
    scope_nodes: Sequence[ast.AST],
    get_cfg: Callable[[], ControlFlowGraph] | None = None,
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
    on_suppressed: Callable[[ModuleInfo, int, str], None] | None = None,
    allow_helper_calls: bool = False,
) -> None:
    """Detect `await`, `async with`, or `async for` executed while holding a threading lock."""
    if fn.node is None:
        return
    resolve_lock = is_sync_lock_expr
    emitted: set[tuple[str, int, int]] = set()
    stack_scopes = _direct_exitstack_scopes(scope_nodes, mod, fn)
    owner_scopes: dict[str, set[ast.AST]] = {
        owner_id: scope_set for owner_id, scope_set in stack_scopes.values()
    }
    direct_calls = (
        {
            stmt.value
            for stmt in scope_nodes
            if isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign))
            and isinstance(stmt.value, ast.Call)
        }
        if stack_scopes
        else set()
    )
    # None means pop_all() transferred the callbacks to an untracked stack.
    StackLocks = set[tuple[str | None, str]]

    def _owned_stack_locks(node: ast.AST, held: StackLocks) -> set[str]:
        # Exception edges may bypass the synthetic with_exit block.
        return {
            lock for owner_id, lock in held if owner_id is None or node in owner_scopes[owner_id]
        }

    def _clear_stack(held: StackLocks, owner_id: str) -> None:
        held.difference_update({pair for pair in held if pair[0] == owner_id})

    def _apply_stack_call(node: ast.Call, held: StackLocks) -> None:
        if not isinstance(node.func, ast.Attribute) or not isinstance(node.func.value, ast.Name):
            return
        entry = stack_scopes.get(node.func.value.id)
        if entry is None:
            return
        owner_id, scope_set = entry
        if node not in scope_set:
            return
        method = node.func.attr
        if method == "enter_context" and len(node.args) == 1 and not node.keywords:
            expr = node.args[0]
            if (
                isinstance(expr, ast.Call)
                and not allow_helper_calls
                and not _guard_refers_to_import(expr.func, SYNC_LOCK_TYPES, mod, fn)
            ):
                return
            lock = resolve_lock(expr)
            if lock is None:
                return
            if (
                isinstance(expr, ast.Name)
                and expr.id not in fn.local_types
                and any(_rebinds_stack_name(other, expr.id) for other in scope_nodes)
            ):
                return
            held.add((owner_id, lock))
        elif method == "close" and node in direct_calls and not node.args and not node.keywords:
            _clear_stack(held, owner_id)
        elif method == "pop_all" and not node.args and not node.keywords:
            held.update({(None, lock) for owner, lock in held if owner == owner_id})

    def _emit_suspension(node: ast.AST, lock_name: str, action: str) -> None:
        line = getattr(node, "lineno", fn.line)
        col = getattr(node, "col_offset", 0) + 1
        key = (lock_name, line, col)
        if key in emitted:
            return
        emitted.add(key)
        expr = extract_snippet(mod.lines, node, action)
        _emit(
            diagnostics,
            rule_id="AV013",
            mod=mod,
            line=line,
            col=col,
            end_line=getattr(node, "end_lineno", None),
            end_col=getattr(node, "end_col_offset", None),
            message=(
                f"Synchronous lock `{lock_name}` held across `{action}` in "
                f"async function `{fn.name}` (deadlock risk)"
            ),
            symbol=lock_name,
            suggestion=(
                "Release the threading lock strictly before awaiting, or switch to `asyncio.Lock`."
            ),
            expression=expr,
            config=config,
            enclosing_qualname=fn.qualname,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
            on_suppressed=on_suppressed,
        )

    def _match_lock_method(expr: ast.AST, method: str) -> str | None:
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and expr.func.attr == method
        ):
            res = resolve_lock(expr.func.value)
            return str(res) if isinstance(res, str) else None
        return None

    def _scan_expr(
        node: ast.AST,
        with_locks: set[str],
        acquired: set[str],
        stack_locks: StackLocks,
    ) -> set[str]:
        """Inspect *node* for suspension points & explicit acquire/release, returning new state."""
        cur_acquired = set(acquired)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return cur_acquired

        if isinstance(node, ast.Await):
            cur_acquired = _scan_expr(node.value, with_locks, cur_acquired, stack_locks)
            for lock_name in sorted(
                with_locks | cur_acquired | _owned_stack_locks(node, stack_locks)
            ):
                _emit_suspension(node, lock_name, "await")
            return cur_acquired

        if isinstance(node, ast.comprehension):
            cur_acquired = _scan_expr(node.iter, with_locks, cur_acquired, stack_locks)
            if node.is_async:
                for lock_name in sorted(
                    with_locks | cur_acquired | _owned_stack_locks(node, stack_locks)
                ):
                    _emit_suspension(node.target, lock_name, "async for")
            for elt in (node.target, *node.ifs):
                cur_acquired = _scan_expr(elt, with_locks, cur_acquired, stack_locks)
            return cur_acquired

        if isinstance(node, ast.Call):
            for child in node.args:
                cur_acquired = _scan_expr(child, with_locks, cur_acquired, stack_locks)
            for kw in node.keywords:
                cur_acquired = _scan_expr(kw.value, with_locks, cur_acquired, stack_locks)
            if isinstance(node.func, ast.Attribute) and not isinstance(node.func.value, ast.Name):
                cur_acquired = _scan_expr(node.func.value, with_locks, cur_acquired, stack_locks)
            if stack_scopes:
                _apply_stack_call(node, stack_locks)
            acq = _match_lock_method(node, "acquire")
            if acq is not None:
                cur_acquired.add(acq)
            rel = _match_lock_method(node, "release")
            if rel is not None:
                cur_acquired.discard(rel)
            return cur_acquired

        for sub_node in ast.iter_child_nodes(node):
            cur_acquired = _scan_expr(sub_node, with_locks, cur_acquired, stack_locks)
        return cur_acquired

    cfg = get_cfg() if get_cfg is not None else build_cfg(fn.node)
    State = tuple[frozenset[str], frozenset[str], frozenset[tuple[str | None, str]]]
    empty_state: State = (frozenset(), frozenset(), frozenset())

    def _meet(states: list[State]) -> State:
        if not states:
            return empty_state
        wl: set[str] = set()
        acq: set[str] = set()
        held: StackLocks = set()
        for w_s, a_s, stack_s in states:
            wl.update(w_s)
            acq.update(a_s)
            held.update(stack_s)
        return frozenset(wl), frozenset(acq), frozenset(held)

    # Pre-index `if lock.acquire():` entry blocks.
    acquire_guard_by_then: dict[int, str] = {}
    for blk in cfg.blocks.values():
        if blk.label == "if_then" and len(blk.preds) == 1:
            pred = cfg.blocks[blk.preds[0]]
            for ev_kind, ev_node in reversed(pred.events):
                if ev_kind == "if_test":
                    guard_lock = _match_lock_method(ev_node, "acquire")
                    if guard_lock is not None:
                        acquire_guard_by_then[blk.block_id] = guard_lock
                    break

    def _transfer(bid: int, in_state: State) -> State:
        with_locks = set(in_state[0])
        acquired = set(in_state[1])
        stack_locks = set(in_state[2])
        if bid in acquire_guard_by_then:
            acquired.add(acquire_guard_by_then[bid])

        blk = cfg.blocks[bid]
        for ev_kind, ev_node in blk.events:
            if ev_kind == "with_enter":
                if isinstance(ev_node, ast.With):
                    for item in ev_node.items:
                        acquired = _scan_expr(item.context_expr, with_locks, acquired, stack_locks)
                        if (
                            isinstance(item.optional_vars, ast.Name)
                            and (opt_entry := stack_scopes.get(item.optional_vars.id)) is not None
                        ):
                            # A loop can reenter this lexical scope with a new stack.
                            _clear_stack(stack_locks, opt_entry[0])
                        if (
                            isinstance(item.context_expr, ast.Name)
                            and (ctx_entry := stack_scopes.get(item.context_expr.id)) is not None
                        ):
                            _clear_stack(stack_locks, ctx_entry[0])
                        lname = resolve_lock(item.context_expr)
                        if isinstance(lname, str):
                            with_locks.add(lname)
                elif isinstance(ev_node, ast.AsyncWith):
                    for lname in sorted(
                        with_locks | acquired | _owned_stack_locks(ev_node, stack_locks)
                    ):
                        _emit_suspension(ev_node, lname, "async with")
                    for item in ev_node.items:
                        acquired = _scan_expr(item.context_expr, with_locks, acquired, stack_locks)
            elif ev_kind == "with_exit" and isinstance(ev_node, ast.With):
                for item in ev_node.items:
                    lname = resolve_lock(item.context_expr)
                    if isinstance(lname, str):
                        with_locks.discard(lname)
                    if (
                        isinstance(item.optional_vars, ast.Name)
                        and (opt_entry := stack_scopes.get(item.optional_vars.id)) is not None
                    ):
                        _clear_stack(stack_locks, opt_entry[0])
                    if (
                        isinstance(item.context_expr, ast.Name)
                        and (ctx_entry := stack_scopes.get(item.context_expr.id)) is not None
                    ):
                        _clear_stack(stack_locks, ctx_entry[0])
            elif ev_kind in {"if_test", "match_subject", "match_guard"}:
                if _match_lock_method(ev_node, "acquire") is None:
                    acquired = _scan_expr(ev_node, with_locks, acquired, stack_locks)
            elif ev_kind == "loop_head":
                if isinstance(ev_node, ast.AsyncFor):
                    acquired = _scan_expr(ev_node.iter, with_locks, acquired, stack_locks)
                    for lname in sorted(
                        with_locks | acquired | _owned_stack_locks(ev_node, stack_locks)
                    ):
                        _emit_suspension(ev_node, lname, "async for")
                elif isinstance(ev_node, ast.For):
                    acquired = _scan_expr(ev_node.iter, with_locks, acquired, stack_locks)
                elif isinstance(ev_node, ast.While):
                    acquired = _scan_expr(ev_node.test, with_locks, acquired, stack_locks)
            elif ev_kind == "stmt" and isinstance(ev_node, ast.stmt):
                if isinstance(ev_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                for child in ast.iter_child_nodes(ev_node):
                    acquired = _scan_expr(child, with_locks, acquired, stack_locks)

        return frozenset(with_locks), frozenset(acquired), frozenset(stack_locks)

    solve_forward_dataflow(
        cfg,
        initial=empty_state,
        meet=_meet,
        transfer=_transfer,
    )


_POLLING_ATTR_NAMES: frozenset[str] = frozenset({"empty", "is_set", "poll", "qsize", "full"})
_CURSOR_MUTATE_METHODS: frozenset[str] = frozenset(
    {"pop", "popleft", "popitem", "remove", "clear", "discard"}
)


def _node_has_async_suspension(root: ast.AST) -> bool:
    """Return True if *root* has `await`, `async with`, `async for`, or `yield` in scope."""
    stack: list[ast.AST] = [root]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.Await, ast.AsyncWith, ast.AsyncFor, ast.Yield, ast.YieldFrom)):
            return True
        if isinstance(cur, ast.comprehension) and cur.is_async:
            return True
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _expr_local_cursor_vars(expr: ast.AST) -> tuple[set[str], bool]:
    """Return `(cursor_targets_in_cond, has_polling_call)` for a `while` condition."""
    targets: set[str] = set()
    is_polling_call = False
    for node in ast.walk(expr):
        if isinstance(node, ast.Name):
            targets.add(node.id)
        elif isinstance(node, ast.Attribute):
            dotted = expr_to_dotted(node)
            if dotted:
                targets.add(dotted)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _POLLING_ATTR_NAMES
        ):
            is_polling_call = True
    return targets, is_polling_call


def _loop_mutates_local_cursor(loop_stmt: ast.While, cond_targets: set[str]) -> bool:
    """Return True if body reassigns/augments/pops any cursor target in *cond_targets*."""
    if not cond_targets:
        return False
    stack: list[ast.AST] = list(loop_stmt.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.AugAssign):
            dotted = expr_to_dotted(cur.target)
            if dotted and dotted in cond_targets:
                return True
        elif isinstance(cur, ast.Assign):
            for tgt in cur.targets:
                dotted = expr_to_dotted(tgt)
                if dotted and dotted in cond_targets:
                    return True
        elif isinstance(cur, ast.NamedExpr) and cur.target.id in cond_targets:
            return True
        elif (
            isinstance(cur, ast.Call)
            and isinstance(cur.func, ast.Attribute)
            and cur.func.attr in _CURSOR_MUTATE_METHODS
        ):
            recv = expr_to_dotted(cur.func.value)
            if recv and recv in cond_targets:
                return True
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _while_loop_cycle_blocks(
    cfg: ControlFlowGraph,
    header_id: int,
    after_loop_id: int,
    back_sources: set[int],
) -> set[int]:
    """Return blocks lying on any path inside the natural cycle of *header_id*."""
    reach_from_header: set[int] = set()
    q_fwd: deque[int] = deque()
    for succ in cfg.blocks[header_id].succs:
        if succ != after_loop_id:
            q_fwd.append(succ)
    while q_fwd:
        bid = q_fwd.popleft()
        if bid in reach_from_header or bid == after_loop_id or bid == cfg.exit_id:
            continue
        reach_from_header.add(bid)
        for succ in cfg.blocks[bid].succs:
            if succ != header_id and succ != after_loop_id and succ not in reach_from_header:
                q_fwd.append(succ)

    can_reach_back: set[int] = set()
    q_rev: deque[int] = deque(s for s in back_sources if s in reach_from_header)
    while q_rev:
        bid = q_rev.popleft()
        if bid in can_reach_back:
            continue
        can_reach_back.add(bid)
        for pred in cfg.blocks[bid].preds:
            if pred in reach_from_header and pred not in can_reach_back:
                q_rev.append(pred)
    can_reach_back.add(header_id)
    return can_reach_back


def _check_async_loop_without_yield(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    get_cfg: Callable[[], ControlFlowGraph] | None = None,
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    """Emit `AV016` for non-terminating `while` loops in `async def` lacking any yield point."""
    if fn.node is None:
        return
    cfg = get_cfg() if get_cfg is not None else build_cfg(fn.node)
    reach = reachable_blocks(cfg)
    back_edges = detect_back_edges(cfg)
    back_sources_by_header: dict[int, set[int]] = {}
    for src, dst in back_edges:
        if src in reach and dst in reach:
            back_sources_by_header.setdefault(dst, set()).add(src)

    emitted_lines: set[tuple[int, int]] = set()
    for header_id, (loop_stmt, after_loop_id) in cfg.loop_headers.items():
        if not isinstance(loop_stmt, ast.While) or header_id not in reach:
            continue
        back_sources = back_sources_by_header.get(header_id)
        if not back_sources:
            continue

        cycle_blocks = _while_loop_cycle_blocks(cfg, header_id, after_loop_id, back_sources)
        has_yield = _node_has_async_suspension(loop_stmt.test)
        if not has_yield:
            for bid in cycle_blocks:
                blk = cfg.blocks[bid]
                for stmt in blk.stmts:
                    if _node_has_async_suspension(stmt):
                        has_yield = True
                        break
                if has_yield:
                    break
                for ev_kind, ev_node in blk.events:
                    if ev_kind == "with_enter" and isinstance(ev_node, ast.AsyncWith):
                        has_yield = True
                        break
                    if ev_kind == "loop_head" and isinstance(ev_node, ast.AsyncFor):
                        has_yield = True
                        break
                    if ev_kind in {
                        "if_test",
                        "match_subject",
                        "match_guard",
                    } and _node_has_async_suspension(ev_node):
                        has_yield = True
                        break
                if has_yield:
                    break
        if has_yield:
            continue

        cond_vars, is_polling = _expr_local_cursor_vars(loop_stmt.test)
        is_const_true = isinstance(loop_stmt.test, ast.Constant) and bool(loop_stmt.test.value)
        if (
            not is_const_true
            and not is_polling
            and _loop_mutates_local_cursor(loop_stmt, cond_vars)
        ):
            continue

        key = (loop_stmt.lineno, loop_stmt.col_offset + 1)
        if key in emitted_lines:
            continue
        emitted_lines.add(key)
        expr = extract_snippet(mod.lines, loop_stmt, "while ...")
        _emit(
            diagnostics,
            rule_id="AV016",
            mod=mod,
            line=loop_stmt.lineno,
            col=loop_stmt.col_offset + 1,
            end_line=getattr(loop_stmt, "end_lineno", None),
            end_col=getattr(loop_stmt, "end_col_offset", None),
            message=(
                f"`while` loop in async function `{fn.name}` has no `await`, "
                "`async for`, `async with`, or `yield`"
            ),
            symbol="while",
            suggestion="Yield to the event loop with `await asyncio.sleep(0)` or async iteration.",
            expression=expr,
            config=config,
            enclosing_qualname=fn.qualname,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )


def _check_blocking_for_iter(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    iter_expr: ast.AST,
    blocking_iter_vars: set[str],
    config: AsyncVetConfig,
    *,
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    if isinstance(iter_expr, ast.Call):
        for call in fn.calls:
            if call.line == iter_expr.lineno and call.col == iter_expr.col_offset + 1:
                if call.is_offloaded:
                    return
                matched = _matches_blocking_iterator(call)
                if matched is not None:
                    _emit(
                        diagnostics,
                        rule_id="AV012",
                        mod=mod,
                        line=call.line,
                        col=call.col,
                        end_line=call.end_line,
                        end_col=call.end_col,
                        message=f"Blocking iterator `{matched}` traversed in `{fn.name}`",
                        symbol=matched,
                        suggestion=BLOCKING_ITERATOR_CALLS[matched],
                        expression=call.expression,
                        config=config,
                        enclosing_qualname=fn.qualname,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_sink,
                    )
                return
    elif isinstance(iter_expr, ast.Name) and iter_expr.id in blocking_iter_vars:
        _emit(
            diagnostics,
            rule_id="AV012",
            mod=mod,
            line=iter_expr.lineno,
            col=iter_expr.col_offset + 1,
            end_line=getattr(iter_expr, "end_lineno", None),
            end_col=getattr(iter_expr, "end_col_offset", None),
            message=f"Blocking file/stream iterator `{iter_expr.id}` traversed in `{fn.name}`",
            symbol=iter_expr.id,
            suggestion=BLOCKING_ITERATOR_CALLS["builtins.open"],
            expression=iter_expr.id,
            config=config,
            enclosing_qualname=fn.qualname,
            occ_tracker=occ_tracker,
            raw_sink=raw_sink,
        )


_EVENT_LOOP_CONSTRUCTORS: frozenset[str] = frozenset(
    {
        "asyncio.get_running_loop",
        "asyncio.get_event_loop",
        "asyncio.new_event_loop",
        "asyncio.AbstractEventLoop",
        "asyncio.BaseEventLoop",
        "AbstractEventLoop",
    }
)

_ASYNC_TASK_CONSUMERS: frozenset[str] = frozenset(
    {
        "asyncio.gather",
        "asyncio.wait",
        "asyncio.wait_for",
        "asyncio.shield",
        "asyncio.as_completed",
    }
)

_COLLECTION_MUTATORS: frozenset[str] = frozenset(
    {"add", "append", "extend", "insert", "put", "put_nowait", "setdefault", "update"}
)


def _resolve_dotted_in_mod(dotted: str, mod: ModuleInfo) -> str:
    parts = dotted.split(".")
    head = parts[0]
    if head in mod.imports:
        base = mod.imports[head]
        return ".".join([base, *parts[1:]]) if len(parts) > 1 else base
    return dotted


def _is_task_group_type(type_name: str | None) -> bool:
    if not type_name:
        return False
    tail = type_name.rsplit(".", maxsplit=1)[-1]
    return tail == "TaskGroup"


def _is_event_loop_type(type_name: str | None) -> bool:
    if not type_name:
        return False
    return type_name in _EVENT_LOOP_CONSTRUCTORS or type_name.endswith("AbstractEventLoop")


def _is_create_task_call(
    node: ast.AST,
    mod: ModuleInfo,
    fn: FunctionInfo,
    tg_vars: set[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Name):
        resolved = mod.imports.get(node.func.id)
        return resolved == "asyncio.create_task"
    if not (isinstance(node.func, ast.Attribute) and node.func.attr == "create_task"):
        return False

    recv = node.func.value
    if isinstance(recv, ast.Name):
        name = recv.id
        if name in tg_vars:
            return False
        imported = mod.imports.get(name)
        if imported in {"asyncio", "asyncio.tasks"}:
            return True
        var_type = fn.local_types.get(name) or mod.module_var_types.get(name)
        if var_type is not None:
            if _is_task_group_type(var_type):
                return False
            return _is_event_loop_type(var_type)
        return name in {"loop", "event_loop", "_loop"}

    if isinstance(recv, ast.Call):
        dotted = expr_to_dotted(recv.func)
        if not dotted:
            return False
        resolved = _resolve_dotted_in_mod(dotted, mod)
        return resolved.endswith(("get_running_loop", "get_event_loop", "new_event_loop"))

    if (
        isinstance(recv, ast.Attribute)
        and isinstance(recv.value, ast.Name)
        and recv.value.id == "self"
    ):
        cls_info = mod.classes.get(fn.class_qualname) if fn.class_qualname else None
        attr_type = cls_info.attr_types.get(recv.attr) if cls_info else None
        if attr_type is not None:
            if _is_task_group_type(attr_type):
                return False
            return _is_event_loop_type(attr_type)
        return recv.attr in {"loop", "event_loop", "_loop"}

    return False


_LoopNode = ast.For | ast.AsyncFor | ast.While
_BranchPath = tuple[tuple[int, int], ...]


def _paths_mutually_exclusive(p1: _BranchPath, p2: _BranchPath) -> bool:
    """Return True if *p1* and *p2* diverge into mutually exclusive `If`/`Match` arms."""
    for (nid1, br1), (nid2, br2) in zip(p1, p2, strict=False):
        if nid1 == nid2 and br1 != br2:
            return True
    return False


def _collect_scope_events_ordered(
    root: ast.AST,
) -> list[tuple[ast.AST, _LoopNode | None, _BranchPath]]:
    """Preorder walk of *root* statements/expressions with enclosing loop and branch path."""
    events: list[tuple[ast.AST, _LoopNode | None, _BranchPath]] = []

    def _visit(node: ast.AST, loop: _LoopNode | None, branch: _BranchPath) -> None:
        if node is not root and isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            return
        events.append((node, loop, branch))
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            for child in ast.iter_child_nodes(node):
                _visit(child, node if child in node.body else loop, branch)
        elif isinstance(node, ast.If):
            _visit(node.test, loop, branch)
            for child in node.body:
                _visit(child, loop, (*branch, (id(node), 0)))
            for child in node.orelse:
                _visit(child, loop, (*branch, (id(node), 1)))
        elif isinstance(node, ast.Match):
            _visit(node.subject, loop, branch)
            for case_idx, case in enumerate(node.cases):
                if case.guard is not None:
                    _visit(case.guard, loop, (*branch, (id(node), case_idx)))
                for child in case.body:
                    _visit(child, loop, (*branch, (id(node), case_idx)))
        else:
            for child in ast.iter_child_nodes(node):
                _visit(child, loop, branch)

    for stmt in getattr(root, "body", ()):
        _visit(stmt, None, ())
    return events


def _extract_assigned_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_extract_assigned_names(elt))
        return names
    return []


def _is_static_subscript_slice(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Tuple):
        return all(_is_static_subscript_slice(elt) for elt in node.elts)
    return bool(
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
    )


def _collect_task_bindings(
    events: list[tuple[ast.AST, _LoopNode | None, _BranchPath]],
    mod: ModuleInfo,
    fn: FunctionInfo,
    tg_vars: set[str],
) -> tuple[
    list[tuple[str, ast.Call, int, _LoopNode | None, _BranchPath]],
    list[tuple[str, ast.Call, int, _LoopNode | None, _BranchPath]],
    list[tuple[str, bool, ast.Call, int, _LoopNode | None, _BranchPath]],
]:
    """Return `(var_bindings, container_literal_bindings, subscript_bindings)` in source order."""
    var_bindings: list[tuple[str, ast.Call, int, _LoopNode | None, _BranchPath]] = []
    container_bindings: list[tuple[str, ast.Call, int, _LoopNode | None, _BranchPath]] = []
    subscript_bindings: list[tuple[str, bool, ast.Call, int, _LoopNode | None, _BranchPath]] = []

    def _inspect_rhs(
        target: ast.AST,
        value: ast.AST | None,
        idx: int,
        loop: _LoopNode | None,
        branch: _BranchPath,
    ) -> None:
        if value is None:
            return
        if isinstance(value, ast.Call) and _is_create_task_call(value, mod, fn, tg_vars):
            if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                subscript_bindings.append(
                    (
                        target.value.id,
                        _is_static_subscript_slice(target.slice),
                        value,
                        idx,
                        loop,
                        branch,
                    )
                )
            else:
                for name in _extract_assigned_names(target):
                    var_bindings.append((name, value, idx, loop, branch))
            return
        if isinstance(target, ast.Name) and isinstance(
            value, (ast.List, ast.Set, ast.Tuple, ast.Dict)
        ):
            sub_values = value.values if isinstance(value, ast.Dict) else value.elts
            for item in sub_values:
                if isinstance(item, ast.Call) and _is_create_task_call(item, mod, fn, tg_vars):
                    container_bindings.append((target.id, item, idx, loop, branch))
            return
        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
        ):
            for sub_t, sub_v in zip(target.elts, value.elts, strict=True):
                _inspect_rhs(sub_t, sub_v, idx, loop, branch)

    for idx, (node, loop, branch) in enumerate(events):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                _inspect_rhs(tgt, node.value, idx, loop, branch)
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            _inspect_rhs(node.target, node.value, idx, loop, branch)

    return var_bindings, container_bindings, subscript_bindings


def _check_dangling_tasks(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    if fn.node is None:
        return
    events = _collect_scope_events_ordered(fn.node)

    # Identify TaskGroup contexts and typed TaskGroup variables/parameters.
    tg_vars: set[str] = {name for name, typ in fn.local_types.items() if _is_task_group_type(typ)}
    global_nonlocal: set[str] = set()
    for node, _, _ in events:
        if isinstance(node, ast.AsyncWith):
            for item in node.items:
                if (
                    isinstance(item.context_expr, ast.Call)
                    and (expr_to_dotted(item.context_expr.func) or "").endswith("TaskGroup")
                    and isinstance(item.optional_vars, ast.Name)
                ):
                    tg_vars.add(item.optional_vars.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            global_nonlocal.update(node.names)

    # 1. Bare `asyncio.create_task(...)` statements.
    for node, _, _ in events:
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and _is_create_task_call(node.value, mod, fn, tg_vars)
        ):
            _emit(
                diagnostics,
                rule_id="AV005",
                mod=mod,
                line=node.value.lineno,
                col=node.value.col_offset + 1,
                end_line=getattr(node.value, "end_lineno", None),
                end_col=getattr(node.value, "end_col_offset", None),
                message=(
                    f"Dangling `create_task` in `{fn.name}`: Task reference is discarded "
                    "and may be garbage-collected"
                ),
                symbol="asyncio.create_task",
                suggestion=(
                    "Store tasks in a set (`tasks.add(t); t.add_done_callback(tasks.discard)`), "
                    "await them, or use `asyncio.TaskGroup`."
                ),
                expression=extract_snippet(mod.lines, node.value, "create_task(...)"),
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
            )

    var_bindings, container_bindings, subscript_bindings = _collect_task_bindings(
        events, mod, fn, tg_vars
    )

    # Map every loop AST node id -> index range of nodes inside that loop.
    loop_node_indices: dict[int, set[int]] = {}
    for idx, (_node, loop, _branch) in enumerate(events):
        if loop is not None:
            loop_node_indices.setdefault(id(loop), set()).add(idx)

    # 2. Variable-bound create_task calls (Assign, AnnAssign, NamedExpr, Tuple unpack).
    for var_name, call_node, bind_idx, enclosing_loop, origin_branch in var_bindings:
        if var_name in global_nonlocal or var_name in mod.module_var_types:
            continue
        if enclosing_loop is not None:
            allowed_indices = loop_node_indices.get(id(enclosing_loop), set())
            end_idx = max(allowed_indices) + 1 if allowed_indices else bind_idx + 1
            retained = _is_task_var_retained(
                var_name,
                events,
                start_idx=bind_idx + 1,
                end_idx=end_idx,
                mod=mod,
                global_nonlocal=global_nonlocal,
                in_loop=True,
                origin_branch=origin_branch,
            )
        else:
            next_rebind = _find_next_rebind_idx(var_name, var_bindings, bind_idx, origin_branch)
            retained = _is_task_var_retained(
                var_name,
                events,
                start_idx=bind_idx + 1,
                end_idx=next_rebind,
                mod=mod,
                global_nonlocal=global_nonlocal,
                in_loop=False,
                origin_branch=origin_branch,
            )

        if not retained:
            detail = (
                f"Task `{var_name}` overwritten in loop without saving/awaiting"
                if enclosing_loop is not None
                else f"Task `{var_name}` is never awaited or retained in a strong reference"
            )
            _emit(
                diagnostics,
                rule_id="AV005",
                mod=mod,
                line=call_node.lineno,
                col=call_node.col_offset + 1,
                end_line=getattr(call_node, "end_lineno", None),
                end_col=getattr(call_node, "end_col_offset", None),
                message=f"{detail} in `{fn.name}`",
                symbol="asyncio.create_task",
                suggestion=(
                    "Keep a strong reference (`tasks.add(task)`) or await the task before "
                    "reassignment."
                ),
                expression=f"{var_name} = create_task(...)",
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
            )

    # 3. Direct container literals holding tasks assigned to a local variable.
    for container_name, call_node, bind_idx, _enclosing_loop, origin_branch in container_bindings:
        if not _is_local_container_live(
            container_name,
            events,
            start_idx=bind_idx + 1,
            mod=mod,
            global_nonlocal=global_nonlocal,
            origin_branch=origin_branch,
        ):
            _emit(
                diagnostics,
                rule_id="AV005",
                mod=mod,
                line=call_node.lineno,
                col=call_node.col_offset + 1,
                end_line=getattr(call_node, "end_lineno", None),
                end_col=getattr(call_node, "end_col_offset", None),
                message=(
                    f"Task inside local container `{container_name}` is never awaited or "
                    f"retained beyond `{fn.name}`"
                ),
                symbol="asyncio.create_task",
                suggestion="Await the tasks (`await asyncio.gather(*tasks)`) or store on `self`.",
                expression=f"{container_name} = [create_task(...)]",
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
            )

    # 4. Dict subscript storage (`tasks[k] = asyncio.create_task(...)`).
    for (
        dict_name,
        is_static_key,
        call_node,
        bind_idx,
        enclosing_loop,
        origin_branch,
    ) in subscript_bindings:
        if enclosing_loop is not None and is_static_key:
            allowed_indices = loop_node_indices.get(id(enclosing_loop), set())
            end_idx = max(allowed_indices) + 1 if allowed_indices else bind_idx + 1
            live = _is_local_container_live(
                dict_name,
                events,
                start_idx=bind_idx + 1,
                end_idx=end_idx,
                mod=mod,
                global_nonlocal=set(),
                origin_branch=origin_branch,
            )
            detail = f"Task stored at static key `{dict_name}[...]` overwritten in loop"
        else:
            live = _is_local_container_live(
                dict_name,
                events,
                start_idx=bind_idx + 1,
                mod=mod,
                global_nonlocal=global_nonlocal,
                origin_branch=origin_branch,
            )
            detail = (
                f"Task inside local dictionary `{dict_name}` is never awaited or "
                f"retained beyond `{fn.name}`"
            )
        if not live:
            _emit(
                diagnostics,
                rule_id="AV005",
                mod=mod,
                line=call_node.lineno,
                col=call_node.col_offset + 1,
                end_line=getattr(call_node, "end_lineno", None),
                end_col=getattr(call_node, "end_col_offset", None),
                message=f"{detail} in `{fn.name}`",
                symbol="asyncio.create_task",
                suggestion=(
                    "Use unique keys per iteration and await "
                    "(`await asyncio.wait(tasks.values())`)."
                ),
                expression=f"{dict_name}[...] = create_task(...)",
                config=config,
                enclosing_qualname=fn.qualname,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
            )


def _find_next_rebind_idx(
    var_name: str,
    var_bindings: list[tuple[str, ast.Call, int, _LoopNode | None, _BranchPath]],
    current_bind_idx: int,
    origin_branch: _BranchPath,
) -> int | None:
    for name, _call, idx, _loop, target_branch in var_bindings:
        if (
            name == var_name
            and idx > current_bind_idx
            and not _paths_mutually_exclusive(origin_branch, target_branch)
        ):
            return idx
    return None


def _is_asyncio_consumer_call(call: ast.Call, mod: ModuleInfo) -> bool:
    dotted = expr_to_dotted(call.func)
    if not dotted:
        return False
    resolved = _resolve_dotted_in_mod(dotted, mod)
    return resolved in _ASYNC_TASK_CONSUMERS


def _has_discard_done_callback(
    container_name: str,
    events: list[tuple[ast.AST, _LoopNode | None, _BranchPath]],
    start_idx: int,
    origin_branch: _BranchPath,
    end_idx: int | None = None,
) -> bool:
    for node, _, node_branch in events[start_idx:end_idx]:
        if _paths_mutually_exclusive(origin_branch, node_branch):
            continue
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_done_callback"
            and node.args
        ):
            cb = node.args[0]
            if (
                isinstance(cb, ast.Attribute)
                and isinstance(cb.value, ast.Name)
                and cb.value.id == container_name
                and cb.attr in {"discard", "remove"}
            ):
                return True
    return False


def _is_local_container_live(
    container_name: str,
    events: list[tuple[ast.AST, _LoopNode | None, _BranchPath]],
    *,
    start_idx: int,
    mod: ModuleInfo,
    global_nonlocal: set[str],
    origin_branch: _BranchPath = (),
    end_idx: int | None = None,
) -> bool:
    if container_name in global_nonlocal or container_name in mod.module_var_types:
        return True
    if _has_discard_done_callback(
        container_name, events, start_idx, origin_branch, end_idx=end_idx
    ):
        return True

    for node, _, node_branch in events[start_idx:end_idx]:
        if _paths_mutually_exclusive(origin_branch, node_branch):
            continue
        if isinstance(node, (ast.Await, ast.Return, ast.Yield, ast.YieldFrom)):
            val = node.value
            if val is not None and _contains_name(val, container_name):
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, (ast.Attribute, ast.Subscript)) and _contains_name(
                    node.value, container_name
                ):
                    return True
        elif isinstance(node, ast.Call) and _is_asyncio_consumer_call(node, mod):
            if any(_contains_name(a, container_name) for a in node.args):
                return True
            if any(_contains_name(kw.value, container_name) for kw in node.keywords):
                return True
        elif isinstance(node, ast.For) and _contains_name(node.iter, container_name):
            # Iterating over the container (e.g. `for t in tasks: await t`)
            return True
    return False


def _is_task_var_retained(
    var_name: str,
    events: list[tuple[ast.AST, _LoopNode | None, _BranchPath]],
    *,
    start_idx: int,
    end_idx: int | None,
    mod: ModuleInfo,
    global_nonlocal: set[str],
    in_loop: bool,
    origin_branch: _BranchPath = (),
) -> bool:
    window = events[start_idx:end_idx]
    for node, _, node_branch in window:
        if _paths_mutually_exclusive(origin_branch, node_branch):
            continue
        if isinstance(node, ast.Await):
            if _contains_name(node.value, var_name):
                return True
        elif isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) and not in_loop:
            if node.value is not None and _contains_name(node.value, var_name):
                return True
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, (ast.Attribute, ast.Subscript)) and _contains_name(
                    node.value, var_name
                ):
                    return True
                if (
                    isinstance(target, ast.Name)
                    and (target.id in global_nonlocal or target.id in mod.module_var_types)
                    and _contains_name(node.value, var_name)
                ):
                    return True
        elif isinstance(node, ast.Call):
            if _is_asyncio_consumer_call(node, mod):
                if any(_contains_name(a, var_name) for a in node.args) or any(
                    _contains_name(kw.value, var_name) for kw in node.keywords
                ):
                    return True
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr in _COLLECTION_MUTATORS:
                passed_var = any(_contains_name(a, var_name) for a in node.args) or any(
                    _contains_name(kw.value, var_name) for kw in node.keywords
                )
                if not passed_var:
                    continue
                recv = node.func.value
                if isinstance(recv, (ast.Attribute, ast.Subscript)):
                    return True
                if isinstance(recv, ast.Name) and _is_local_container_live(
                    recv.id,
                    events,
                    start_idx=start_idx,
                    mod=mod,
                    global_nonlocal=global_nonlocal,
                    origin_branch=origin_branch,
                ):
                    return True
    return False


def _contains_name(node: ast.AST, target: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(node))


def _match_holder_test(test: ast.expr, holders: set[str]) -> str | None:
    if isinstance(test, ast.Name) and test.id in holders:
        return test.id
    if (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id in holders
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
    ):
        return test.left.id
    if (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Constant)
        and test.left.value is None
        and len(test.ops) == 1
        and len(test.comparators) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and isinstance(test.comparators[0], ast.Name)
        and test.comparators[0].id in holders
    ):
        return test.comparators[0].id
    return None


def _block_always_raises_holder(stmts: list[ast.stmt], holders: set[str]) -> bool:
    """Return True if every execution path through *stmts* raises one of *holders*."""
    if not stmts:
        return False
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            return stmt.exc is None or (isinstance(stmt.exc, ast.Name) and stmt.exc.id in holders)
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.If):
            if (
                stmt.orelse
                and _block_always_raises_holder(stmt.body, holders)
                and _block_always_raises_holder(stmt.orelse, holders)
            ):
                return True
            if _contains_early_exit(stmt):
                return False
            continue
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            body_ok = _block_always_raises_holder(stmt.body, holders)
            handlers_ok = all(_block_always_raises_holder(h.body, holders) for h in stmt.handlers)
            if body_ok and handlers_ok:
                return True
            if _contains_early_exit(stmt):
                return False
            continue
        if _contains_early_exit(stmt):
            return False
    return False


def _stmt_can_exit_outer_flow(stmt: ast.stmt) -> bool:
    """Return True if *stmt* may execute Return, or Break/Continue targeting an enclosing block."""
    stack: list[tuple[ast.AST, bool]] = [(stmt, False)]
    while stack:
        cur, in_inner_loop = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Return):
            return True
        if not in_inner_loop and isinstance(cur, (ast.Break, ast.Continue)):
            return True
        next_in_loop = in_inner_loop or isinstance(cur, (ast.For, ast.AsyncFor, ast.While))
        for child in ast.iter_child_nodes(cur):
            stack.append((child, next_in_loop))
    return False


def _collect_store_or_del_names(stmts: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for stmt in stmts:
        for node in _walk_own_scope(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                names.add(node.id)
    return names


def _is_candidate_noreturn(cand: str, index: ProjectIndex) -> bool:
    fn = index.functions.get(cand)
    if fn is not None:
        return fn.is_noreturn
    if "." not in cand:
        return False
    cls_qual, method_name = cand.rsplit(".", maxsplit=1)
    cls_info = index.classes.get(cls_qual)
    if cls_info is None:
        return False
    visited: set[str] = {cls_qual}
    queue: deque[str] = deque(cls_info.bases)
    while queue:
        base_qual = queue.popleft()
        if base_qual in visited:
            continue
        visited.add(base_qual)
        base_cls = index.classes.get(base_qual)
        if base_cls is None:
            continue
        if method_name in base_cls.methods:
            base_fn = index.functions.get(base_cls.methods[method_name])
            if base_fn is not None:
                return base_fn.is_noreturn
        queue.extend(base_cls.bases)
    return False


def _all_groups_noreturn(
    groups: tuple[tuple[str, ...], ...],
    index: ProjectIndex,
) -> bool:
    return bool(groups) and all(
        any(_is_candidate_noreturn(cand, index) for cand in group) for group in groups
    )


def _call_target_candidates_in_fn(
    call: ast.Call,
    mod: ModuleInfo,
    fn: FunctionInfo,
) -> tuple[str, ...]:
    cands: list[str] = []
    if isinstance(call.func, ast.Name):
        name = call.func.id
        resolved = _resolve_dotted_in_mod(name, mod)
        for cand in (
            resolved,
            f"{mod.module_name}.{name}",
            f"{fn.qualname}.<locals>.{name}",
        ):
            if cand not in cands:
                cands.append(cand)
        return tuple(cands)
    if isinstance(call.func, ast.Attribute):
        attr = call.func.attr
        if isinstance(call.func.value, ast.Name):
            recv_name = call.func.value.id
            if recv_name in {"self", "cls"} and fn.class_qualname is not None:
                return (f"{fn.class_qualname}.{attr}",)
            if recv_name in fn.local_type_union:
                return tuple(f"{t}.{attr}" for t in fn.local_type_union[recv_name])
        raw = expr_to_dotted(call.func)
        if raw:
            res = _resolve_dotted_in_mod(raw, mod)
            if res != raw:
                return (res,)
            return (res, f"{mod.module_name}.{raw}")
    return ()


def _stmt_direct_call(stmt: ast.stmt) -> ast.Call | None:
    if isinstance(stmt, ast.Expr):
        if isinstance(stmt.value, ast.Call):
            return stmt.value
        if isinstance(stmt.value, ast.Await) and isinstance(stmt.value.value, ast.Call):
            return stmt.value.value
    return None


def _collect_block_noreturn_groups(
    stmts: list[ast.stmt],
    mod: ModuleInfo,
    fn: FunctionInfo,
    *,
    allow_any_raise: bool = True,
) -> tuple[bool, tuple[tuple[str, ...], ...]]:
    """Return `(possible_termination, required_noreturn_call_groups)` for *stmts*."""
    if not stmts:
        return False, ()

    seq_cands: list[str] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            if allow_any_raise:
                return True, ()
            return (bool(seq_cands), (tuple(dict.fromkeys(seq_cands)),) if seq_cands else ())
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            if seq_cands:
                return True, (tuple(dict.fromkeys(seq_cands)),)
            return False, ()

        direct_call = _stmt_direct_call(stmt)
        if direct_call is not None:
            seq_cands.extend(_call_target_candidates_in_fn(direct_call, mod, fn))
            continue

        if isinstance(stmt, ast.If):
            if stmt.orelse:
                body_ok, body_groups = _collect_block_noreturn_groups(
                    stmt.body, mod, fn, allow_any_raise=allow_any_raise
                )
                else_ok, else_groups = _collect_block_noreturn_groups(
                    stmt.orelse, mod, fn, allow_any_raise=allow_any_raise
                )
                if body_ok and else_ok:
                    return True, (*body_groups, *else_groups)
            if _contains_early_exit(stmt):
                if seq_cands:
                    return True, (tuple(dict.fromkeys(seq_cands)),)
                return False, ()
            continue

        if isinstance(stmt, (ast.Try, ast.TryStar)):
            body_ok, body_groups = _collect_block_noreturn_groups(
                stmt.body, mod, fn, allow_any_raise=allow_any_raise
            )
            handler_res = [
                _collect_block_noreturn_groups(h.body, mod, fn, allow_any_raise=allow_any_raise)
                for h in stmt.handlers
            ]
            if body_ok and all(ok for ok, _ in handler_res):
                merged = [*body_groups]
                for _, hg in handler_res:
                    merged.extend(hg)
                return True, tuple(merged)
            if _contains_early_exit(stmt):
                if seq_cands:
                    return True, (tuple(dict.fromkeys(seq_cands)),)
                return False, ()
            continue

        if isinstance(stmt, (ast.With, ast.AsyncWith)) and not any(
            _suppress_cancels_arg(item.context_expr, mod) is not None for item in stmt.items
        ):
            with_ok, with_groups = _collect_block_noreturn_groups(
                stmt.body, mod, fn, allow_any_raise=allow_any_raise
            )
            if with_ok:
                return True, with_groups
            if _contains_early_exit(stmt):
                if seq_cands:
                    return True, (tuple(dict.fromkeys(seq_cands)),)
                return False, ()
            continue

        if _contains_early_exit(stmt):
            if seq_cands:
                return True, (tuple(dict.fromkeys(seq_cands)),)
            return False, ()

    if seq_cands:
        return True, (tuple(dict.fromkeys(seq_cands)),)
    return False, ()


def _deferred_reraise_termination(
    handler: ast.ExceptHandler,
    trailing_slices: tuple[list[ast.stmt], ...],
    mod: ModuleInfo,
    fn: FunctionInfo,
    *,
    finalbody: list[ast.stmt] = (),  # type: ignore[assignment]
    external_names: frozenset[str] = frozenset(),
) -> tuple[bool, tuple[tuple[str, ...], ...]]:
    """Return `(deferred_ok, required_noreturn_groups)` for a catch-and-save handler."""
    if any(_stmt_can_exit_outer_flow(s) for s in handler.body):
        return False, ()

    aliases: set[str] = {handler.name} if handler.name else set()
    if not aliases:
        return False, ()

    for h_stmt in handler.body:
        if isinstance(h_stmt, ast.Assign) and len(h_stmt.targets) == 1:
            tgt = h_stmt.targets[0]
            if isinstance(tgt, ast.Name):
                if isinstance(h_stmt.value, ast.Name) and h_stmt.value.id in aliases:
                    aliases.add(tgt.id)
                elif tgt.id in aliases:
                    aliases.discard(tgt.id)
        elif isinstance(h_stmt, ast.AnnAssign) and isinstance(h_stmt.target, ast.Name):
            if (
                h_stmt.value is not None
                and isinstance(h_stmt.value, ast.Name)
                and h_stmt.value.id in aliases
            ):
                aliases.add(h_stmt.target.id)
            elif h_stmt.target.id in aliases:
                aliases.discard(h_stmt.target.id)

    outer_holders = aliases - ({handler.name} if handler.name else set()) - external_names
    if not outer_holders:
        return False, ()

    if finalbody:
        if any(_stmt_can_exit_outer_flow(s) for s in finalbody):
            return False, ()
        outer_holders -= _collect_store_or_del_names(finalbody)
        if not outer_holders:
            return False, ()

    for block in trailing_slices:
        for stmt in block:
            if (
                isinstance(stmt, ast.Raise)
                and isinstance(stmt.exc, ast.Name)
                and stmt.exc.id in outer_holders
            ):
                return True, ()
            if (
                isinstance(stmt, ast.If)
                and _match_holder_test(stmt.test, outer_holders) is not None
            ):
                if _block_always_raises_holder(stmt.body, outer_holders):
                    return True, ()
                nr_ok, nr_groups = _collect_block_noreturn_groups(
                    stmt.body, mod, fn, allow_any_raise=False
                )
                if nr_ok and nr_groups:
                    return True, nr_groups
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in outer_holders:
                        outer_holders.discard(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                outer_holders.discard(stmt.target.id)
            elif isinstance(stmt, ast.Delete):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        outer_holders.discard(tgt.id)
            if not outer_holders or _stmt_can_exit_outer_flow(stmt):
                return False, ()
    return False, ()


def _suppress_cancels_arg(expr: ast.expr, mod: ModuleInfo) -> str | None:
    if not isinstance(expr, ast.Call):
        return None
    raw = expr_to_dotted(expr.func)
    if not raw:
        return None
    resolved = _resolve_dotted_in_mod(raw, mod)
    if resolved != "contextlib.suppress":
        return None
    for arg in expr.args:
        arg_dotted = expr_to_dotted(arg)
        if not arg_dotted:
            continue
        arg_res = _resolve_dotted_in_mod(arg_dotted, mod)
        if arg_dotted in {
            "BaseException",
            "CancelledError",
            "asyncio.CancelledError",
        } or arg_res in {
            "BaseException",
            "asyncio.CancelledError",
            "asyncio.exceptions.CancelledError",
        }:
            return arg_dotted
    return None


def _check_cancellation_and_retries(
    diagnostics: list[Diagnostic],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    scope_nodes: list[ast.AST],
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
) -> None:
    external_names = frozenset(
        name
        for node in scope_nodes
        if isinstance(node, (ast.Global, ast.Nonlocal))
        for name in node.names
    )
    if fn.node is None:
        return
    _check_cancellation_block(
        diagnostics,
        list(fn.node.body),
        mod,
        fn,
        config,
        trailing_slices=(),
        external_names=external_names,
        occ_tracker=occ_tracker,
        raw_sink=raw_sink,
    )


def _evaluate_cancellation_handler(
    node: ast.Try | ast.TryStar,
    handler: ast.ExceptHandler,
    next_trailing: tuple[list[ast.stmt], ...],
    mod: ModuleInfo,
    fn: FunctionInfo,
    *,
    finalbody: list[ast.stmt],
    external_names: frozenset[str],
    entered_cm_vars: Mapping[str, tuple[str, bool]] | None = None,
) -> tuple[str, tuple[tuple[str, ...], ...]] | None:
    """Return `(exc_label, noreturn_groups)` if *handler* unsafely swallows cancellation."""
    if not _handler_catches_cancellation(handler, mod):
        return None
    if _block_always_terminates_by_raise(handler.body):
        return None
    if isinstance(node, ast.Try) and (
        _is_task_cancelling_cleanup(handler, mod, fn)
        or _is_contextmanager_exit_bridge(node, handler, entered_cm_vars=entered_cm_vars)
    ):
        return None
    def_ok, def_groups = _deferred_reraise_termination(
        handler,
        next_trailing,
        mod,
        fn,
        finalbody=finalbody,
        external_names=external_names,
    )
    if def_ok and not def_groups:
        return None
    nr_ok, nr_groups = _collect_block_noreturn_groups(handler.body, mod, fn)
    req_groups = def_groups if def_ok else (nr_groups if nr_ok else ())
    exc_label = (
        extract_snippet(mod.lines, handler.type, "CancelledError")
        if handler.type
        else "BaseException"
    )
    return exc_label, req_groups


def _check_cancellation_block(
    diagnostics: list[Diagnostic],
    stmts: list[ast.stmt],
    mod: ModuleInfo,
    fn: FunctionInfo,
    config: AsyncVetConfig,
    *,
    trailing_slices: tuple[list[ast.stmt], ...],
    external_names: frozenset[str] = frozenset(),
    occ_tracker: dict[tuple[str, str, str, str, str], int] | None = None,
    raw_sink: list[RawIntraDiagnostic] | None = None,
    entered_cm_vars: dict[str, tuple[str, bool]] | None = None,
) -> None:
    try_types = (ast.Try, ast.TryStar)
    local_entered_cms: dict[str, tuple[str, bool]] = dict(entered_cm_vars or {})
    for idx, node in enumerate(stmts):
        after = stmts[idx + 1 :]
        next_trailing = (after, *trailing_slices) if after else trailing_slices
        _update_entered_cm_vars(node, local_entered_cms)

        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                bad_exc = _suppress_cancels_arg(item.context_expr, mod)
                if bad_exc is not None:
                    _emit(
                        diagnostics,
                        rule_id="AV007",
                        mod=mod,
                        line=item.context_expr.lineno,
                        col=item.context_expr.col_offset + 1,
                        end_line=getattr(item.context_expr, "end_lineno", None),
                        end_col=getattr(item.context_expr, "end_col_offset", None),
                        message=(
                            f"Async handler `{fn.name}` suppresses `{bad_exc}` via "
                            "`contextlib.suppress`, breaking task cancellation"
                        ),
                        symbol=bad_exc,
                        suggestion="Do not suppress `CancelledError` or `BaseException`.",
                        expression=extract_snippet(mod.lines, item.context_expr, "suppress(...)"),
                        config=config,
                        enclosing_qualname=fn.qualname,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_sink,
                    )
            _check_cancellation_block(
                diagnostics,
                node.body,
                mod,
                fn,
                config,
                trailing_slices=next_trailing,
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            continue

        if isinstance(node, ast.If):
            _check_cancellation_block(
                diagnostics,
                node.body,
                mod,
                fn,
                config,
                trailing_slices=next_trailing,
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            _check_cancellation_block(
                diagnostics,
                node.orelse,
                mod,
                fn,
                config,
                trailing_slices=next_trailing,
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            continue

        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            _check_cancellation_block(
                diagnostics,
                node.body,
                mod,
                fn,
                config,
                trailing_slices=(),
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            _check_cancellation_block(
                diagnostics,
                node.orelse,
                mod,
                fn,
                config,
                trailing_slices=next_trailing,
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            continue

        if isinstance(node, ast.Match):
            for case in node.cases:
                _check_cancellation_block(
                    diagnostics,
                    case.body,
                    mod,
                    fn,
                    config,
                    trailing_slices=next_trailing,
                    external_names=external_names,
                    occ_tracker=occ_tracker,
                    raw_sink=raw_sink,
                )
            continue

        if isinstance(node, try_types):
            # AV009: return/break/continue inside finally (ignore break/continue for local loops).
            for fin_stmt in node.finalbody:
                for inner in _walk_finally_control_flow(fin_stmt):
                    if isinstance(inner, (ast.Return, ast.Break, ast.Continue)):
                        kw = type(inner).__name__.lower()
                        _emit(
                            diagnostics,
                            rule_id="AV009",
                            mod=mod,
                            line=inner.lineno,
                            col=inner.col_offset + 1,
                            end_line=getattr(inner, "end_lineno", None),
                            end_col=getattr(inner, "end_col_offset", None),
                            message=(
                                f"`{kw}` inside `finally` block of async function `{fn.name}` "
                                "silently suppresses `CancelledError`"
                            ),
                            symbol=kw,
                            suggestion=f"Move `{kw}` outside `finally` so exceptions propagate.",
                            expression=kw,
                            config=config,
                            enclosing_qualname=fn.qualname,
                            occ_tracker=occ_tracker,
                            raw_sink=raw_sink,
                        )
                    elif fn.is_async_generator and isinstance(inner, (ast.Yield, ast.YieldFrom)):
                        _emit(
                            diagnostics,
                            rule_id="AV010",
                            mod=mod,
                            line=inner.lineno,
                            col=inner.col_offset + 1,
                            end_line=getattr(inner, "end_lineno", None),
                            end_col=getattr(inner, "end_col_offset", None),
                            message=(
                                f"`yield` inside `finally` of async generator `{fn.name}` "
                                "breaks `aclose()` cleanup"
                            ),
                            symbol="yield",
                            suggestion="Perform non-yielding cleanup in `finally`.",
                            expression="yield",
                            config=config,
                            enclosing_qualname=fn.qualname,
                            occ_tracker=occ_tracker,
                            raw_sink=raw_sink,
                        )

            for handler in node.handlers:
                catches_cancel = _handler_catches_cancellation(handler, mod)
                unsafe = _evaluate_cancellation_handler(
                    node,
                    handler,
                    next_trailing,
                    mod,
                    fn,
                    finalbody=list(node.finalbody),
                    external_names=external_names,
                    entered_cm_vars=local_entered_cms,
                )
                if unsafe is not None:
                    exc_label, req_groups = unsafe
                    _emit(
                        diagnostics,
                        rule_id="AV007",
                        mod=mod,
                        line=handler.lineno,
                        col=handler.col_offset + 1,
                        end_line=getattr(handler, "end_lineno", None),
                        end_col=getattr(handler, "end_col_offset", None),
                        message=(
                            f"Async handler `{fn.name}` catches `{exc_label}` without "
                            "unconditionally re-raising"
                        ),
                        symbol=exc_label,
                        suggestion="Always end cancellation handlers with `raise`.",
                        expression=f"except {exc_label}",
                        config=config,
                        enclosing_qualname=fn.qualname,
                        noreturn_call_groups=req_groups,
                        occ_tracker=occ_tracker,
                        raw_sink=raw_sink,
                    )

                if catches_cancel and fn.is_async_generator:
                    for h_stmt in handler.body:
                        for inner in [h_stmt, *_walk_own_scope(h_stmt)]:
                            if isinstance(inner, (ast.Yield, ast.YieldFrom)):
                                _emit(
                                    diagnostics,
                                    rule_id="AV010",
                                    mod=mod,
                                    line=inner.lineno,
                                    col=inner.col_offset + 1,
                                    end_line=getattr(inner, "end_lineno", None),
                                    end_col=getattr(inner, "end_col_offset", None),
                                    message=(
                                        f"`yield` inside cancellation handler of async generator "
                                        f"`{fn.name}`"
                                    ),
                                    symbol="yield",
                                    suggestion="Clean up and `raise` instead of yielding.",
                                    expression="yield",
                                    config=config,
                                    enclosing_qualname=fn.qualname,
                                    occ_tracker=occ_tracker,
                                    raw_sink=raw_sink,
                                )

                # AV008: recursive self-await inside except block
                for h_stmt in handler.body:
                    for inner in [h_stmt, *_walk_own_scope(h_stmt)]:
                        if (
                            isinstance(inner, ast.Await)
                            and isinstance(inner.value, ast.Call)
                            and _is_self_recursive_call(inner.value, fn)
                        ):
                            _emit(
                                diagnostics,
                                rule_id="AV008",
                                mod=mod,
                                line=inner.lineno,
                                col=inner.col_offset + 1,
                                end_line=getattr(inner, "end_lineno", None),
                                end_col=getattr(inner, "end_col_offset", None),
                                message=(
                                    f"Recursive `await {fn.name}(...)` retry inside `except` "
                                    "can exhaust the coroutine stack"
                                ),
                                symbol=fn.qualname,
                                suggestion=(
                                    "Replace recursive retries with an iterative `while` / "
                                    "`for attempt in range(max_retries):` loop."
                                ),
                                expression=extract_snippet(
                                    mod.lines, inner, f"await {fn.name}(...)"
                                ),
                                config=config,
                                enclosing_qualname=fn.qualname,
                                occ_tracker=occ_tracker,
                                raw_sink=raw_sink,
                            )

                _check_cancellation_block(
                    diagnostics,
                    handler.body,
                    mod,
                    fn,
                    config,
                    trailing_slices=next_trailing,
                    external_names=external_names,
                    occ_tracker=occ_tracker,
                    raw_sink=raw_sink,
                )

            _check_cancellation_block(
                diagnostics,
                node.body,
                mod,
                fn,
                config,
                trailing_slices=next_trailing,
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            _check_cancellation_block(
                diagnostics,
                node.orelse,
                mod,
                fn,
                config,
                trailing_slices=next_trailing,
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )
            _check_cancellation_block(
                diagnostics,
                node.finalbody,
                mod,
                fn,
                config,
                trailing_slices=(),
                external_names=external_names,
                occ_tracker=occ_tracker,
                raw_sink=raw_sink,
                entered_cm_vars=local_entered_cms,
            )


def _binds_guard_name(node: ast.AST, dotted: str) -> bool:
    """Check bindings that can change the meaning of an imported guard alias."""
    name = dotted.partition(".")[0]
    if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, (ast.Store, ast.Del)):
        target = expr_to_dotted(node)
        if target is not None and (dotted == target or dotted.startswith(target + ".")):
            return True
    if isinstance(node, ast.arg):
        return node.arg == name
    if isinstance(
        node,
        (
            ast.FunctionDef,
            ast.AsyncFunctionDef,
            ast.ClassDef,
            ast.ExceptHandler,
            ast.MatchAs,
            ast.MatchStar,
        ),
    ):
        return node.name == name
    if isinstance(node, ast.MatchMapping):
        return node.rest == name
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return name in node.names
    return False


def _guard_refers_to_import(
    expr: ast.expr,
    names: frozenset[str],
    mod: ModuleInfo,
    fn: FunctionInfo,
) -> bool:
    if not isinstance(expr, (ast.Name, ast.Attribute)):
        return False
    dotted = expr_to_dotted(expr)
    if dotted is None or _resolve_dotted_in_mod(dotted, mod) not in names:
        return False
    head = dotted.partition(".")[0]
    if (
        head not in mod.imports
        or mod.tree is None
        or fn.node is None
        or ".<locals>." in fn.qualname
    ):
        return False
    for node in _walk_own_scope(fn.node):
        if _binds_guard_name(node, dotted):
            return False
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
            (alias.asname or alias.name.partition(".")[0]) == head for alias in node.names
        ):
            return False
    return not any(_binds_guard_name(node, dotted) for node in _walk_own_scope(mod.tree))


def _zero_arg_call(expr: ast.expr) -> ast.Call | None:
    if isinstance(expr, ast.Call) and not expr.args and not expr.keywords:
        return expr
    return None


def _is_task_cancelling_cleanup(
    handler: ast.ExceptHandler, mod: ModuleInfo, fn: FunctionInfo
) -> bool:
    """Recognize the two narrow current-task reraise forms used during async cleanup."""
    if len(handler.body) != 1 or not isinstance(guard := handler.body[0], ast.If):
        return False
    if guard.orelse or len(guard.body) != 1 or not isinstance(reraise := guard.body[0], ast.Raise):
        return False
    if reraise.cause is not None or (
        reraise.exc is not None
        and not (isinstance(reraise.exc, ast.Name) and reraise.exc.id == handler.name)
    ):
        return False

    test = guard.test
    assignment: ast.NamedExpr | None = None
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And) and len(test.values) == 2:
        first, test = test.values
        if not isinstance(first, ast.NamedExpr):
            return False
        assignment = first
    probe = _zero_arg_call(test)
    if (
        probe is None
        or not isinstance(probe.func, ast.Attribute)
        or probe.func.attr != "cancelling"
    ):
        return False
    receiver = probe.func.value
    if assignment is not None:
        if not (
            isinstance(assignment.target, ast.Name)
            and isinstance(receiver, ast.Name)
            and receiver.id == assignment.target.id
            and receiver.id != handler.name
        ):
            return False
        receiver = assignment.value
    current = _zero_arg_call(receiver)
    return (
        current is not None
        and handler.type is not None
        and _guard_refers_to_import(
            handler.type,
            frozenset({"asyncio.CancelledError", "asyncio.exceptions.CancelledError"}),
            mod,
            fn,
        )
        and _guard_refers_to_import(current.func, frozenset({"asyncio.current_task"}), mod, fn)
    )


def _matches_cancellation_boundary(qualname: str, boundaries: tuple[str, ...]) -> bool:
    """Return True when *qualname* matches a configured cancellation boundary pattern."""
    for raw_pattern in boundaries:
        pattern = raw_pattern.strip()
        if not pattern:
            continue
        if (
            pattern == qualname
            or qualname.endswith(f".{pattern}")
            or fnmatch.fnmatch(qualname, pattern)
        ):
            return True
    return False


def _match_exc_triple_args(args: Sequence[ast.expr], handler_name: str) -> bool:
    match list(args):
        case [
            ast.Call(func=ast.Name(id="type"), args=[ast.Name(id=type_arg)], keywords=[]),
            ast.Name(id=value_arg),
            ast.Attribute(value=ast.Name(id=traceback_arg), attr="__traceback__"),
        ]:
            return type_arg == value_arg == traceback_arg == handler_name
        case _:
            return False


def _extract_cm_enter_call(expr: ast.expr) -> tuple[str, bool] | None:
    """Return `(cm_var, is_async)` if *expr* enters a context manager."""
    if isinstance(expr, ast.Await):
        enter = _zero_arg_call(expr.value)
        if (
            enter is not None
            and isinstance(enter.func, ast.Attribute)
            and enter.func.attr == "__aenter__"
            and isinstance(enter.func.value, ast.Name)
        ):
            return enter.func.value.id, True
        if isinstance(expr.value, ast.Call) and not expr.value.keywords:
            args = expr.value.args
            if (
                (
                    len(args) == 1
                    or (
                        len(args) == 2
                        and isinstance(args[0], ast.Constant)
                        and args[0].value is None
                    )
                )
                and isinstance(args[-1], ast.Attribute)
                and args[-1].attr == "__enter__"
                and isinstance(args[-1].value, ast.Name)
            ):
                return args[-1].value.id, False
        return None
    enter = _zero_arg_call(expr)
    if (
        enter is not None
        and isinstance(enter.func, ast.Attribute)
        and enter.func.attr == "__enter__"
        and isinstance(enter.func.value, ast.Name)
    ):
        return enter.func.value.id, False
    return None


def _extract_cm_exit_call(expr: ast.expr, handler_name: str, *, expected_async: bool) -> str | None:
    """Return the context manager variable name if *expr* delegates `(type, exc, tb)`."""
    if expected_async:
        if not isinstance(expr, ast.Await):
            return None
        inner = expr.value
        if (
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "__aexit__"
            and isinstance(inner.func.value, ast.Name)
            and not inner.keywords
            and _match_exc_triple_args(inner.args, handler_name)
        ):
            return inner.func.value.id
        return None

    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "__exit__"
        and isinstance(expr.func.value, ast.Name)
        and not expr.keywords
        and _match_exc_triple_args(expr.args, handler_name)
    ):
        return expr.func.value.id

    if isinstance(expr, ast.Await) and isinstance(expr.value, ast.Call) and not expr.value.keywords:
        args = expr.value.args
        exit_attr_idx = -1
        if len(args) == 4:
            exit_attr_idx = 0
        elif len(args) == 5 and isinstance(args[0], ast.Constant) and args[0].value is None:
            exit_attr_idx = 1
        if exit_attr_idx >= 0:
            fn_arg = args[exit_attr_idx]
            if (
                isinstance(fn_arg, ast.Attribute)
                and fn_arg.attr == "__exit__"
                and isinstance(fn_arg.value, ast.Name)
                and _match_exc_triple_args(args[exit_attr_idx + 1 :], handler_name)
            ):
                return fn_arg.value.id
    return None


def _update_entered_cm_vars(stmt: ast.stmt, env: dict[str, tuple[str, bool]]) -> None:
    """Track simple `res = cm.__enter__()` bindings prior to a try/yield bridge."""
    target: ast.expr | None = None
    value: ast.expr | None = None
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        target = stmt.targets[0]
        value = stmt.value
    elif isinstance(stmt, ast.AnnAssign):
        target = stmt.target
        value = stmt.value
    if not isinstance(target, ast.Name):
        return
    if value is not None:
        entered = _extract_cm_enter_call(value)
        if entered is not None:
            env[target.id] = entered
            return
    env.pop(target.id, None)


def _is_contextmanager_exit_bridge(
    node: ast.Try,
    handler: ast.ExceptHandler,
    *,
    entered_cm_vars: Mapping[str, tuple[str, bool]] | None = None,
) -> bool:
    """Recognize direct delegation of exception suppression to the entered manager."""
    if handler.name is None:
        return False

    match handler.body:
        case [
            ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=exit_expr),
                body=[ast.Raise(exc=None, cause=None)],
                orelse=[],
            )
        ]:
            pass
        case _:
            return False

    match node.body:
        case [ast.Expr(value=ast.Yield(value=enter_expr))] if enter_expr is not None:
            pass
        case _:
            return False

    enter_info = _extract_cm_enter_call(enter_expr)
    if enter_info is None and entered_cm_vars is not None and isinstance(enter_expr, ast.Name):
        enter_info = entered_cm_vars.get(enter_expr.id)
    if enter_info is None:
        return False
    enter_cm, is_async = enter_info
    exit_cm = _extract_cm_exit_call(exit_expr, handler.name, expected_async=is_async)
    return exit_cm is not None and exit_cm == enter_cm and exit_cm != handler.name


def _handler_catches_cancellation(handler: ast.ExceptHandler, mod: ModuleInfo) -> bool:
    if handler.type is None:
        return True  # bare `except:` catches BaseException including CancelledError
    nodes = list(handler.type.elts) if isinstance(handler.type, ast.Tuple) else [handler.type]
    for exc_node in nodes:
        dotted = expr_to_dotted(exc_node)
        if not dotted:
            continue
        if dotted in {"BaseException", "CancelledError", "asyncio.CancelledError"}:
            return True
        head = dotted.split(".")[0]
        if head in mod.imports:
            resolved = ".".join([mod.imports[head], *dotted.split(".")[1:]])
            if resolved in {"asyncio.CancelledError", "asyncio.exceptions.CancelledError"}:
                return True
    return False


def _contains_early_exit(node: ast.AST) -> bool:
    for inner in [node, *_walk_own_scope(node)]:
        if isinstance(inner, (ast.Return, ast.Break, ast.Continue)):
            return True
    return False


def _block_always_terminates_by_raise(stmts: list[ast.stmt]) -> bool:
    """Return True if every execution path through *stmts* ends with `raise`."""
    if not stmts:
        return False
    for stmt in stmts:
        if isinstance(stmt, ast.Raise):
            return True
        if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.If):
            if (
                stmt.orelse
                and _block_always_terminates_by_raise(stmt.body)
                and _block_always_terminates_by_raise(stmt.orelse)
            ):
                return True
            if _contains_early_exit(stmt):
                return False
            continue
        if isinstance(stmt, (ast.Try, ast.TryStar)):
            body_ok = _block_always_terminates_by_raise(stmt.body)
            handlers_ok = all(_block_always_terminates_by_raise(h.body) for h in stmt.handlers)
            if body_ok and handlers_ok:
                return True
            if _contains_early_exit(stmt):
                return False
            continue
        if _contains_early_exit(stmt):
            return False
    return False


def _is_self_recursive_call(call: ast.Call, fn: FunctionInfo) -> bool:
    if fn.class_qualname is None:
        return isinstance(call.func, ast.Name) and call.func.id == fn.name
    return (
        isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in {"self", "cls"}
        and call.func.attr == fn.name
    )


_LEAF_AST_TYPES: tuple[type[ast.AST], ...] = (
    ast.Constant,
    ast.expr_context,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)
_SYNC_LOCK_BASENAMES: frozenset[str] = frozenset(
    {"Lock", "RLock", "Semaphore", "BoundedSemaphore", "Condition"}
)


def _scan_own_scope_summary(
    root: ast.AST,
    *,
    has_import_create_task: bool,
    has_import_gather: bool,
    has_resource_import: bool = False,
    mod_resource_aliases: frozenset[str] = frozenset(),
) -> tuple[list[ast.AST], bool, bool, bool, bool, bool, bool, bool, bool, bool, bool, bool]:
    """Walk *root* once, returning scope nodes and lightweight rule-dispatch hints."""
    visited: list[ast.AST] = []
    has_gather = False
    has_create_task = False
    has_with = False
    has_async_with = False
    has_try = False
    has_for = False
    has_while = False
    has_acquire = False
    has_lock_ctor = False
    has_async_suspension = False
    has_async_resource_hint = False

    stack: list[ast.AST] = list(ast.iter_child_nodes(root))
    while stack:
        current = stack.pop()
        if isinstance(current, _LEAF_AST_TYPES):
            continue
        visited.append(current)
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(current, (ast.Await, ast.AsyncFor)):
            has_async_suspension = True
        elif isinstance(current, ast.With):
            has_with = True
        elif isinstance(current, ast.AsyncWith):
            has_async_with = True
            has_async_suspension = True
        elif isinstance(current, (ast.Try, ast.TryStar)):
            has_try = True
        elif isinstance(current, ast.For):
            has_for = True
        elif isinstance(current, ast.comprehension):
            has_for = True
            if current.is_async:
                has_async_suspension = True
        elif isinstance(current, ast.While):
            has_while = True
        elif isinstance(current, ast.Call):
            fn_expr = current.func
            if isinstance(fn_expr, ast.Attribute):
                attr = fn_expr.attr
                if attr == "gather":
                    has_gather = True
                elif attr == "create_task":
                    has_create_task = True
                elif attr == "acquire":
                    has_acquire = True
                elif attr in _SYNC_LOCK_BASENAMES:
                    has_lock_ctor = True
                elif has_resource_import and attr in _ASYNC_RESOURCE_SUFFIXES:
                    has_async_resource_hint = True
            elif isinstance(fn_expr, ast.Name):
                nid = fn_expr.id
                if nid == "gather" or has_import_gather:
                    has_gather = True
                if nid == "create_task" or has_import_create_task:
                    has_create_task = True
                if nid in _SYNC_LOCK_BASENAMES:
                    has_lock_ctor = True
                if has_resource_import and (
                    nid in _ASYNC_RESOURCE_SUFFIXES or nid in mod_resource_aliases
                ):
                    has_async_resource_hint = True
        for field_name in current._fields:
            val = getattr(current, field_name)
            if isinstance(val, ast.AST):
                if not isinstance(val, _LEAF_AST_TYPES):
                    stack.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast.AST) and not isinstance(item, _LEAF_AST_TYPES):
                        stack.append(item)
    return (
        visited,
        has_gather,
        has_create_task,
        has_with,
        has_async_with,
        has_try,
        has_for,
        has_while,
        has_acquire,
        has_lock_ctor,
        has_async_suspension,
        has_async_resource_hint,
    )


def _walk_own_scope(root: ast.AST) -> list[ast.AST]:
    """Yield AST nodes within the current function scope without entering nested defs/classes."""
    visited: list[ast.AST] = []
    stack: list[ast.AST] = list(ast.iter_child_nodes(root))
    while stack:
        current = stack.pop()
        if isinstance(current, _LEAF_AST_TYPES):
            continue
        visited.append(current)
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field_name in current._fields:
            val = getattr(current, field_name)
            if isinstance(val, ast.AST):
                if not isinstance(val, _LEAF_AST_TYPES):
                    stack.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast.AST) and not isinstance(item, _LEAF_AST_TYPES):
                        stack.append(item)
    return visited


def _walk_finally_control_flow(stmt: ast.stmt) -> Iterator[ast.AST]:
    """Yield Return/Yield and unenclosed Break/Continue nodes inside a `finally:` statement."""

    def _walk(node: ast.AST, in_local_loop: bool) -> Iterator[ast.AST]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) or (
            isinstance(node, (ast.Break, ast.Continue)) and not in_local_loop
        ):
            yield node
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            for child in ast.iter_child_nodes(node):
                yield from _walk(child, in_local_loop or child in node.body)
            return
        for child in ast.iter_child_nodes(node):
            yield from _walk(child, in_local_loop)

    yield from _walk(stmt, False)
