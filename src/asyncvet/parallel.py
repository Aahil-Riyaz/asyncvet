"""Windows spawn-safe, pure-stdlib parallel AST indexing engine."""

from __future__ import annotations

import ast
import os
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from asyncvet.cache import (
    SourceIdentity,
    compute_source_sha256,
    load_cached_payload_with_stat,
    make_cache_config_key,
    read_source_for_cache,
    refresh_cached_source_identity,
    source_identity,
)
from asyncvet.cfg import ControlFlowGraph, build_cfg
from asyncvet.concurrency_rules import collect_v060_raw_diagnostics, has_v060_rule_hints
from asyncvet.config import AsyncVetConfig, LineSuppressions, parse_inline_suppressions
from asyncvet.dataflow import collect_v050_raw_diagnostics, has_v050_cfg_hints
from asyncvet.indexer import (
    _CONTAINER_TYPE_BASES,
    _COROUTINE_RETURN_ANNOTATIONS,
    _KNOWN_FACTORY_RETURN_TYPES,
    _MAPPING_TYPE_BASES,
    _NORETURN_ANNOTATIONS,
    ClassInfo,
    FunctionInfo,
    ModuleInfo,
    ProjectIndex,
    _build_class_hierarchy,
    _build_mod_limiter_name_set,
    _collect_module_symbols,
    _deserialize_cached_module,
    _finalize_class_metadata,
    _FunctionBodyCollector,
    _is_coroutine_producer,
    _module_name_for_path,
    _refresh_cached_module_bindings,
    _resolve_dotted,
    _resolve_package_reexports,
    _resolve_sibling_imports,
    _resolve_star_imports,
    _serialize_cached_module,
    _unwrap_type_ast,
    expr_to_dotted,
    index_project,
)
from asyncvet.models import Diagnostic, RawIntraDiagnostic
from asyncvet.signatures import ASYNC_RESOURCE_CONSTRUCTORS, SYNC_LOCK_TYPES
from asyncvet.v1_rules import collect_v1_raw_diagnostics, has_v1_rule_hints

PARALLEL_MIN_FILES: int = 48
DEFAULT_MAX_WORKERS: int = 8

_MAX_WORKER_AST_CACHE_ENTRIES: int = 512

IntraRuleHook = Callable[
    [
        ast.AsyncFunctionDef,
        FunctionInfo,
        Callable[[], ControlFlowGraph],
        ModuleInfo,
        ProjectIndex,
    ],
    list[RawIntraDiagnostic],
]

_ContainerSpec = tuple[str, list[str], list[str] | None, list[str]]
_T = TypeVar("_T")

# Process-local bounded AST cache reused between Stage 1 and Stage 2 within the same run_id.
_WORKER_AST_CACHE: dict[tuple[str, str, str], tuple[str, ast.Module, LineSuppressions]] = {}
_WORKER_CURRENT_RUN_ID: str = ""

__all__ = [
    "DEFAULT_MAX_WORKERS",
    "PARALLEL_MIN_FILES",
    "IntraRuleHook",
    "index_project_parallel",
    "resolve_job_count",
]


def resolve_job_count(jobs: int | str) -> int:
    """Validate and resolve a worker count (`'auto'` or positive integer >= 1)."""
    raw: object = jobs
    if isinstance(raw, bool):
        raise ValueError(f"Invalid jobs value {jobs!r}: expected 'auto' or a positive integer.")
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError(f"Invalid jobs value {jobs!r}: expected an integer >= 1.")
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            raise ValueError("Invalid jobs value '': expected 'auto' or a positive integer.")
        if cleaned.lower() == "auto":
            return max(1, min(os.cpu_count() or 1, DEFAULT_MAX_WORKERS))
        try:
            parsed = int(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"Invalid jobs value {jobs!r}: expected 'auto' or a positive integer."
            ) from exc
        if parsed < 1:
            raise ValueError(f"Invalid jobs value {jobs!r}: expected an integer >= 1.")
        return parsed
    raise ValueError(f"Invalid jobs value {jobs!r}: expected 'auto' or a positive integer.")


def _is_auto_jobs(jobs: int | str) -> bool:
    """Return True when *jobs* requests automatic worker scaling (`'auto'`)."""
    return isinstance(jobs, str) and jobs.strip().lower() == "auto"


def _effective_worker_count(
    jobs: int | str,
    file_count: int,
    *,
    min_files: int = PARALLEL_MIN_FILES,
) -> int:
    """Resolve worker count, scaling `'auto'` proportionally with *file_count*."""
    resolved = resolve_job_count(jobs)
    if file_count <= 0 or file_count < min_files or resolved <= 1:
        return 1
    if _is_auto_jobs(jobs):
        return min(resolved, max(1, file_count // PARALLEL_MIN_FILES))
    return min(resolved, file_count)


def _split_balanced_chunks(items: Sequence[_T], chunk_count: int) -> list[list[_T]]:
    """Partition *items* into at most *chunk_count* contiguous, balanced non-empty chunks."""
    total = len(items)
    if total == 0:
        return []
    n_chunks = max(1, min(chunk_count, total))
    base_size, remainder = divmod(total, n_chunks)
    chunks: list[list[_T]] = []
    start = 0
    for idx in range(n_chunks):
        end = start + base_size + (1 if idx < remainder else 0)
        chunks.append(list(items[start:end]))
        start = end
    return chunks


def _worker_prepare_cache(run_id: str) -> None:
    """Evict prior-run AST cache entries whenever a worker observes a new *run_id*."""
    global _WORKER_CURRENT_RUN_ID
    if run_id != _WORKER_CURRENT_RUN_ID:
        _WORKER_AST_CACHE.clear()
        _WORKER_CURRENT_RUN_ID = run_id


def _worker_cache_put(
    run_id: str,
    rel_posix: str,
    source_sha: str,
    source: str,
    tree: ast.Module,
    suppressions: LineSuppressions,
) -> None:
    """Store parsed AST metadata in the bounded worker-local cache."""
    _worker_prepare_cache(run_id)
    key = (run_id, rel_posix, source_sha)
    if key not in _WORKER_AST_CACHE and len(_WORKER_AST_CACHE) >= _MAX_WORKER_AST_CACHE_ENTRIES:
        oldest_key = next(iter(_WORKER_AST_CACHE))
        del _WORKER_AST_CACHE[oldest_key]
    _WORKER_AST_CACHE[key] = (source, tree, suppressions)


def _extract_raw_container_specs(node: ast.AST | None, depth: int = 0) -> list[_ContainerSpec]:
    """Extract unresolved container subscript descriptors for parent-side resolution."""
    if node is None or depth > 8:
        return []
    if depth == 0 and not isinstance(node, (ast.Subscript, ast.BinOp, ast.Constant)):
        return []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value.strip()
        if not text:
            return []
        try:
            parsed = ast.parse(text, mode="eval").body
        except SyntaxError:
            return []
        return _extract_raw_container_specs(parsed, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return [
            *_extract_raw_container_specs(node.left, depth + 1),
            *_extract_raw_container_specs(node.right, depth + 1),
        ]
    if not isinstance(node, ast.Subscript):
        return []
    base = expr_to_dotted(node.value)
    if not base:
        return []
    if base in {
        "Optional",
        "typing.Optional",
        "ClassVar",
        "typing.ClassVar",
        "Final",
        "typing.Final",
    }:
        return _extract_raw_container_specs(node.slice, depth + 1)
    if base in {"Union", "typing.Union"} and isinstance(node.slice, ast.Tuple):
        out: list[_ContainerSpec] = []
        for elt in node.slice.elts:
            out.extend(_extract_raw_container_specs(elt, depth + 1))
        return out
    if (
        base in {"Annotated", "typing.Annotated"}
        and isinstance(node.slice, ast.Tuple)
        and node.slice.elts
    ):
        return _extract_raw_container_specs(node.slice.elts[0], depth + 1)

    container_elems = _unwrap_type_ast(node.slice, depth + 1)
    tuple_elems: list[str] | None = None
    mapping_elems: list[str] = []
    if isinstance(node.slice, ast.Tuple):
        tuple_elems = []
        for elt in node.slice.elts:
            if isinstance(elt, ast.Constant) and elt.value is Ellipsis:
                continue
            tuple_elems.extend(_unwrap_type_ast(elt, depth + 1))
        if len(node.slice.elts) >= 2:
            mapping_elems = _unwrap_type_ast(node.slice.elts[1], depth + 1)
    return [(base, container_elems, tuple_elems, mapping_elems)]


def _extract_class_descriptor(cls_node: ast.ClassDef | None) -> dict[str, Any]:
    """Extract plain serializable class metadata needed for parent-side finalization."""
    if cls_node is None:
        return {
            "raw_bases": [],
            "has_abc_metaclass": False,
            "ann_assigns": [],
            "method_decorators": [],
        }

    raw_bases: list[str] = []
    for base in cls_node.bases:
        raw = expr_to_dotted(base)
        if raw:
            raw_bases.append(raw)

    has_abc_metaclass = False
    for kw in cls_node.keywords:
        if kw.arg == "metaclass":
            mraw = expr_to_dotted(kw.value)
            if mraw and mraw.endswith("ABCMeta"):
                has_abc_metaclass = True

    ann_assigns: list[tuple[str, list[str], list[_ContainerSpec]]] = []
    method_decorators: list[tuple[str, list[str]]] = []
    for item in cls_node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            ann_assigns.append(
                (
                    item.target.id,
                    _unwrap_type_ast(item.annotation),
                    _extract_raw_container_specs(item.annotation),
                )
            )
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            decs = [raw for dec in item.decorator_list if (raw := expr_to_dotted(dec))]
            method_decorators.append((item.name, decs))

    return {
        "raw_bases": raw_bases,
        "has_abc_metaclass": has_abc_metaclass,
        "ann_assigns": ann_assigns,
        "method_decorators": method_decorators,
    }


def _extract_function_return_descriptor(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef | None,
) -> dict[str, Any]:
    """Extract plain return-type annotation or return-call info for parent-side resolution."""
    if fn_node is None:
        return {
            "has_returns": False,
            "raw_returns": [],
            "ambiguous_returns": True,
            "return_calls": [],
        }

    has_returns = fn_node.returns is not None
    raw_returns = _unwrap_type_ast(fn_node.returns) if has_returns else []

    ambiguous = False
    return_calls: list[str] = []
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Return) and cur.value is not None:
            val = cur.value.value if isinstance(cur.value, ast.Await) else cur.value
            if isinstance(val, ast.Constant) and val.value is None:
                continue
            if isinstance(val, ast.Call):
                raw = expr_to_dotted(val.func)
                if not raw:
                    ambiguous = True
                    break
                return_calls.append(raw)
            else:
                ambiguous = True
                break
            continue
        stack.extend(ast.iter_child_nodes(cur))

    return {
        "has_returns": has_returns,
        "raw_returns": raw_returns,
        "ambiguous_returns": ambiguous,
        "return_calls": [] if ambiguous else return_calls,
    }


def _is_valid_cached_payload(
    payload: dict[str, Any],
    file_path: Path,
    rel_posix: str,
    module_name: str,
) -> bool:
    """Validate that a cached JSON payload deserializes cleanly without corrupt fields."""
    probe_index = ProjectIndex(root=file_path.parent)
    return (
        _deserialize_cached_module(payload, file_path, rel_posix, module_name, probe_index)
        is not None
    )


def _index_file_chunk(
    items: list[tuple[int, str, str, str, str | None]],
    *,
    run_id: str,
    max_file_size_bytes: int,
    use_cache: bool,
    cache_root_str: str,
    config_key: str,
    now_ns: int,
) -> list[dict[str, Any]]:
    """Stage 1 worker: check disk cache, parse ASTs, and extract plain symbol summaries."""
    _worker_prepare_cache(run_id)
    cache_root = Path(cache_root_str) if cache_root_str else Path()
    results: list[dict[str, Any]] = []

    for file_idx, file_path_str, rel_posix, module_name, override_text in items:
        file_path = Path(file_path_str)
        file_size = 0
        file_mtime_ns = 0
        identity: SourceIdentity | None = None
        persisted_sha = ""
        use_file_cache = use_cache and override_text is None

        if override_text is not None:
            raw_bytes = override_text.encode("utf-8")
            if len(raw_bytes) > max_file_size_bytes:
                results.append(
                    {
                        "kind": "error",
                        "file_idx": file_idx,
                        "error": f"Skipped file exceeding {max_file_size_bytes} bytes",
                    }
                )
                continue
            source_sha = compute_source_sha256(raw_bytes)
        else:
            try:
                st = file_path.stat()
            except OSError as exc:
                results.append({"kind": "error", "file_idx": file_idx, "error": str(exc)})
                continue

            file_size = st.st_size
            file_mtime_ns = st.st_mtime_ns
            if file_size > max_file_size_bytes:
                results.append(
                    {
                        "kind": "error",
                        "file_idx": file_idx,
                        "error": f"Skipped file exceeding {max_file_size_bytes} bytes",
                    }
                )
                continue

            if use_file_cache:
                identity = source_identity(file_path, st, now_ns)
                cached_payload, expected_sha, is_stat_hit = load_cached_payload_with_stat(
                    cache_root,
                    rel_posix,
                    config_key,
                    file_path=file_path,
                    identity=identity,
                    now_ns=now_ns,
                )
                if (
                    cached_payload is not None
                    and is_stat_hit
                    and expected_sha is not None
                    and _is_valid_cached_payload(cached_payload, file_path, rel_posix, module_name)
                ):
                    results.append(
                        {
                            "kind": "cache_hit",
                            "file_idx": file_idx,
                            "module_name": module_name,
                            "rel_posix": rel_posix,
                            "file_sha256": expected_sha,
                            "file_size": file_size,
                            "file_mtime_ns": file_mtime_ns,
                            "payload": cached_payload,
                        }
                    )
                    continue

                try:
                    raw_bytes, identity = read_source_for_cache(file_path, identity, now_ns)
                except OSError as exc:
                    results.append(
                        {
                            "kind": "error",
                            "file_idx": file_idx,
                            "error": f"Unable to read source: {exc}",
                        }
                    )
                    continue

                source_sha = compute_source_sha256(raw_bytes)
                persisted_sha = source_sha
                if (
                    cached_payload is not None
                    and expected_sha == source_sha
                    and _is_valid_cached_payload(cached_payload, file_path, rel_posix, module_name)
                ):
                    refresh_cached_source_identity(cache_root, rel_posix, cached_payload, identity)
                    results.append(
                        {
                            "kind": "cache_hit",
                            "file_idx": file_idx,
                            "module_name": module_name,
                            "rel_posix": rel_posix,
                            "file_sha256": source_sha,
                            "file_size": file_size,
                            "file_mtime_ns": file_mtime_ns,
                            "payload": cached_payload,
                        }
                    )
                    continue
            else:
                try:
                    raw_bytes = file_path.read_bytes()
                except OSError as exc:
                    results.append(
                        {
                            "kind": "error",
                            "file_idx": file_idx,
                            "error": f"Unable to read source: {exc}",
                        }
                    )
                    continue
                source_sha = compute_source_sha256(raw_bytes)

        try:
            source = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            results.append(
                {
                    "kind": "error",
                    "file_idx": file_idx,
                    "error": f"Unable to read UTF-8 source: {exc}",
                }
            )
            continue

        try:
            tree = ast.parse(source, filename=file_path_str)
        except SyntaxError as exc:
            results.append(
                {
                    "kind": "error",
                    "file_idx": file_idx,
                    "error": f"SyntaxError at line {exc.lineno}: {exc.msg}",
                }
            )
            continue

        suppressions = parse_inline_suppressions(source)
        _worker_cache_put(run_id, rel_posix, source_sha, source, tree, suppressions)

        local_index = ProjectIndex(root=file_path.parent)
        mod = ModuleInfo(
            module_name=module_name,
            file=file_path,
            rel_posix=rel_posix,
            source=source,
            lines=tuple(source.splitlines()),
            tree=tree,
            suppressions=suppressions,
            file_sha256=persisted_sha,
            file_size=file_size,
            file_mtime_ns=file_mtime_ns,
        )
        _collect_module_symbols(mod, local_index)
        mod.raw_imports = dict(mod.imports)

        classes_summary = [
            {
                "qualname": cls_info.qualname,
                "name": cls_info.name,
                "module_name": cls_info.module_name,
                "bases": list(cls_info.bases),
                "methods": dict(cls_info.methods),
                "attr_types": dict(cls_info.attr_types),
                "has_async_limiter": cls_info.has_async_limiter,
                "descriptor": _extract_class_descriptor(cls_info._raw_node),
            }
            for cls_info in mod.classes.values()
        ]
        functions_summary = [
            {
                "qualname": fn.qualname,
                "name": fn.name,
                "module_name": fn.module_name,
                "line": fn.line,
                "col": fn.col,
                "is_async": fn.is_async,
                "is_async_generator": fn.is_async_generator,
                "is_async_context_manager": fn.is_async_context_manager,
                "class_qualname": fn.class_qualname,
                "has_opaque_decorator": fn.has_opaque_decorator,
                "has_overload_stub": fn.has_overload_stub,
                "return_desc": _extract_function_return_descriptor(fn.node),
            }
            for fn in mod.functions
        ]

        results.append(
            {
                "kind": "parsed",
                "file_idx": file_idx,
                "module_name": module_name,
                "rel_posix": rel_posix,
                "source_sha": source_sha,
                "file_sha256": persisted_sha,
                "file_size": file_size,
                "file_mtime_ns": file_mtime_ns,
                "source_identity": identity,
                "imports": dict(mod.imports),
                "raw_imports": dict(mod.raw_imports),
                "reexports": dict(mod.reexports),
                "star_imports": list(mod.star_imports),
                "dunder_all": list(mod.dunder_all) if mod.dunder_all is not None else None,
                "public_names": sorted(mod.public_names),
                "module_var_types": dict(mod.module_var_types),
                "suppressions": {
                    "ignore_all": sorted(suppressions.ignore_all_lines),
                    "by_line": {
                        str(k): sorted(v) for k, v in suppressions.ignore_rules_by_line.items()
                    },
                },
                "higher_order_fn_names": sorted(local_index._higher_order_fn_names),
                "classes": classes_summary,
                "functions": functions_summary,
            }
        )

    return results


def _collect_module_intra_diagnostics(
    mod: ModuleInfo,
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    extra_intra_hooks: Sequence[IntraRuleHook] = (),
) -> list[RawIntraDiagnostic]:
    """Compute unfiltered intra-procedural diagnostics for *mod* using analyzer helpers."""
    from asyncvet import analyzer as _analyzer

    diagnostics: list[Diagnostic] = []
    raw_intra: list[RawIntraDiagnostic] = []
    occ_tracker: dict[tuple[str, str, str, str, str], int] = {}

    mod_sync_lock_vars = frozenset(
        name for name, typ in mod.module_var_types.items() if typ in SYNC_LOCK_TYPES
    )
    has_import_create_task = any(v == "asyncio.create_task" for v in mod.imports.values())
    has_import_gather = any(v == "asyncio.gather" for v in mod.imports.values())
    mod_resource_aliases = frozenset(
        k for k, v in mod.imports.items() if v in ASYNC_RESOURCE_CONSTRUCTORS
    )
    has_resource_import = bool(mod_resource_aliases) or any(
        v.split(".", maxsplit=1)[0] in {"aiohttp", "httpx", "aiosqlite", "websockets", "asyncpg"}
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
        ) = _analyzer._scan_own_scope_summary(
            fn_node,
            has_import_create_task=has_import_create_task,
            has_import_gather=has_import_gather,
            has_resource_import=has_resource_import,
            mod_resource_aliases=mod_resource_aliases,
        )
        has_limiter = _analyzer._has_async_limiter_for_fn(mod, fn)
        if not has_limiter and has_gather_hint:
            _analyzer._check_unbounded_gather(
                diagnostics,
                mod,
                fn,
                has_limiter,
                config,
                scope_nodes=scope_nodes,
                occ_tracker=occ_tracker,
                raw_sink=raw_intra,
            )
        _analyzer._check_sync_locks_and_iterators_and_tasks(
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
            _analyzer._check_cancellation_and_retries(
                diagnostics,
                mod,
                fn,
                config,
                scope_nodes=scope_nodes,
                occ_tracker=occ_tracker,
                raw_sink=raw_intra,
            )
        if has_while:
            _analyzer._check_async_loop_without_yield(
                diagnostics,
                mod,
                fn,
                config,
                get_cfg=_get_cfg,
                occ_tracker=occ_tracker,
                raw_sink=raw_intra,
            )
        if has_async_resource_hint:
            _analyzer._check_unclosed_async_resources(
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
        for hook in extra_intra_hooks:
            raw_intra.extend(hook(fn_node, fn, _get_cfg, mod, index))

    return raw_intra


def _make_snapshot_class(cls_qual: str, cdata: tuple[Any, ...]) -> ClassInfo:
    """Reconstruct a lightweight `ClassInfo` from a Stage 2 snapshot tuple."""
    return ClassInfo(
        qualname=cls_qual,
        name=str(cdata[0]),
        module_name=str(cdata[1]),
        bases=tuple(str(x) for x in cdata[2]),
        raw_bases=tuple(str(x) for x in cdata[3]),
        methods={str(k): str(v) for k, v in cdata[4].items()},
        attr_types={str(k): str(v) for k, v in cdata[5].items()},
        attr_type_union={str(k): tuple(str(x) for x in v) for k, v in cdata[6].items()},
        attr_element_types={str(k): tuple(str(x) for x in v) for k, v in cdata[7].items()},
        properties={str(k): str(v) for k, v in cdata[8].items()},
        abstract_methods=frozenset(str(x) for x in cdata[9]),
        is_protocol=bool(cdata[10]),
        is_abc=bool(cdata[11]),
        has_async_limiter=bool(cdata[12]),
    )


def _make_snapshot_fn_stub(
    qualname: str,
    return_types: tuple[str, ...],
    is_coro_producer: bool,
    *,
    is_async_generator: bool = False,
) -> FunctionInfo:
    """Construct a minimal `FunctionInfo` stub for cross-module lookups in Stage 2."""
    parts = qualname.rsplit(".", maxsplit=1)
    name = parts[-1]
    module_name = parts[0] if len(parts) > 1 else qualname
    return FunctionInfo(
        qualname=qualname,
        name=name,
        module_name=module_name,
        file=Path(),
        rel_posix="",
        line=0,
        col=0,
        is_async=False,
        is_async_generator=is_async_generator,
        is_async_context_manager=False,
        class_qualname=None,
        return_types=return_types,
        returns_coroutine=is_coro_producer,
    )


def _collect_bodies_chunk(
    mod_specs: list[dict[str, Any]],
    snapshot: dict[str, Any],
    *,
    run_id: str,
    root_str: str,
    extra_offloads: tuple[str, ...],
    config_key: str,
) -> list[dict[str, Any]]:
    """Stage 2 worker: collect function bodies, call sites, and raw intra diagnostics."""
    _worker_prepare_cache(run_id)
    local_index = ProjectIndex(root=Path(root_str))
    local_index.property_names = {str(p) for p in snapshot["property_names"]}
    local_index._higher_order_fn_names = {str(n) for n in snapshot["higher_order_fn_names"]}

    snapshot_classes: dict[str, tuple[Any, ...]] = snapshot["classes"]
    for cls_qual, cdata in snapshot_classes.items():
        local_index.classes[cls_qual] = _make_snapshot_class(cls_qual, cdata)

    fn_return_types: dict[str, list[str]] = snapshot["fn_return_types"]
    coro_producers: set[str] = {str(qn) for qn in snapshot["coro_producer_fns"]}
    fn_async_gen_flags: dict[str, bool] = snapshot.get("fn_async_gen_flags", {})
    stub_qualnames = set(fn_return_types) | coro_producers | set(fn_async_gen_flags)
    snapshot_fn_stubs: dict[str, FunctionInfo] = {}
    for qn in stub_qualnames:
        stub = _make_snapshot_fn_stub(
            qn,
            tuple(str(x) for x in fn_return_types.get(qn, ())),
            qn in coro_producers,
            is_async_generator=bool(fn_async_gen_flags.get(qn, False)),
        )
        snapshot_fn_stubs[qn] = stub
        local_index.functions[qn] = stub

    extra_offloads_set = frozenset(extra_offloads)
    worker_config = AsyncVetConfig(offload_functions=extra_offloads)
    results: list[dict[str, Any]] = []

    for spec in mod_specs:
        module_name = str(spec["module_name"])
        file_path_str = str(spec["file_path"])
        file_path = Path(file_path_str)
        rel_posix = str(spec["rel_posix"])
        source_sha = str(spec["source_sha"])
        override_text: str | None = spec["override_text"]

        cached_entry = _WORKER_AST_CACHE.pop((run_id, rel_posix, source_sha), None)
        if cached_entry is not None:
            source, tree, suppressions = cached_entry
        else:
            if override_text is not None:
                source = override_text
            else:
                raw_bytes = file_path.read_bytes()
                if compute_source_sha256(raw_bytes) != source_sha:
                    # Stage 1 summaries and Stage 2 diagnostics must describe the same bytes.
                    raise RuntimeError(f"Source changed during indexing: {rel_posix}")
                source = raw_bytes.decode("utf-8")
            tree = ast.parse(source, filename=file_path_str)
            suppressions = parse_inline_suppressions(source)

        mod = ModuleInfo(
            module_name=module_name,
            file=file_path,
            rel_posix=rel_posix,
            source=source,
            lines=tuple(source.splitlines()),
            tree=tree,
            suppressions=suppressions,
            file_sha256=str(spec["file_sha256"]),
            file_size=int(spec["file_size"]),
            file_mtime_ns=int(spec["file_mtime_ns"]),
            source_identity=spec.get("source_identity"),
        )
        sym_probe = ProjectIndex(root=local_index.root)
        _collect_module_symbols(mod, sym_probe)
        mod.raw_imports = dict(mod.imports)
        mod.imports = {str(k): str(v) for k, v in spec["resolved_imports"].items()}
        mod.reexports = {str(k): str(v) for k, v in spec["reexports"].items()}

        swapped_classes: list[tuple[str, ClassInfo | None]] = []
        for cls_qual, cls_info in mod.classes.items():
            cdata_opt = snapshot_classes.get(cls_qual)
            if cdata_opt is not None:
                finalized = _make_snapshot_class(cls_qual, cdata_opt)
                cls_info.bases = finalized.bases
                cls_info.raw_bases = finalized.raw_bases
                cls_info.attr_types = finalized.attr_types
                cls_info.attr_type_union = finalized.attr_type_union
                cls_info.attr_element_types = finalized.attr_element_types
                cls_info.properties = finalized.properties
                cls_info.abstract_methods = finalized.abstract_methods
                cls_info.is_protocol = finalized.is_protocol
                cls_info.is_abc = finalized.is_abc
                cls_info.has_async_limiter = finalized.has_async_limiter
            cls_info._raw_node = None
            swapped_classes.append((cls_qual, local_index.classes.get(cls_qual)))
            local_index.classes[cls_qual] = cls_info

        fn_meta_map: dict[str, tuple[list[str], bool, bool]] = spec["fn_meta"]
        swapped_fns: list[tuple[str, FunctionInfo | None]] = []
        for fn in mod.functions:
            meta = fn_meta_map.get(fn.qualname)
            if meta is not None:
                fn.return_types = tuple(str(x) for x in meta[0])
                fn.is_noreturn = bool(meta[1])
                fn.returns_coroutine = bool(meta[2])
            swapped_fns.append((fn.qualname, local_index.functions.get(fn.qualname)))
            local_index.functions[fn.qualname] = fn

        try:
            mod_limiters = _build_mod_limiter_name_set(mod)
            ordered_fns = sorted(mod.functions, key=lambda f: (f.name != "__init__", f.is_async))
            for fn in ordered_fns:
                owner_cls = mod.classes.get(fn.class_qualname) if fn.class_qualname else None
                _FunctionBodyCollector(
                    mod,
                    fn,
                    owner_cls,
                    extra_offloads_set,
                    local_index,
                    mod_limiter_names=mod_limiters,
                ).collect()

            mod.cached_intra_diagnostics = _collect_module_intra_diagnostics(
                mod,
                local_index,
                worker_config,
            )
            payload = _serialize_cached_module(mod, config_key)
            overload_stubs = [fn.qualname for fn in mod.functions if fn.has_overload_stub]
            results.append(
                {
                    "module_name": module_name,
                    "payload": payload,
                    "overload_stubs": overload_stubs,
                }
            )
        finally:
            for cls_qual, prev_cls in swapped_classes:
                if prev_cls is None:
                    local_index.classes.pop(cls_qual, None)
                else:
                    local_index.classes[cls_qual] = prev_cls
            for fn_qual, prev_fn in swapped_fns:
                if prev_fn is None:
                    local_index.functions.pop(fn_qual, None)
                else:
                    local_index.functions[fn_qual] = prev_fn

    return results


def _resolve_raw_type_names(
    raw_names: Sequence[str],
    imports: dict[str, str],
    module_name: str,
) -> tuple[str, ...]:
    resolved: list[str] = []
    for raw in raw_names:
        if raw in {"None", "NoneType"}:
            continue
        res = _resolve_dotted(raw, imports, module_name)
        if res not in resolved:
            resolved.append(res)
    return tuple(resolved)


def _resolve_raw_container_specs(
    specs: Sequence[_ContainerSpec],
    imports: dict[str, str],
    module_name: str,
) -> tuple[str, ...]:
    raw_names: list[str] = []
    for base, container_elems, tuple_elems, mapping_elems in specs:
        res_base = _resolve_dotted(base, imports, module_name)
        if base in _CONTAINER_TYPE_BASES or res_base in _CONTAINER_TYPE_BASES:
            if (
                base.endswith(("tuple", "Tuple")) or res_base.endswith(("tuple", "Tuple"))
            ) and tuple_elems is not None:
                raw_names.extend(tuple_elems)
            else:
                raw_names.extend(container_elems)
        elif (base in _MAPPING_TYPE_BASES or res_base in _MAPPING_TYPE_BASES) and mapping_elems:
            raw_names.extend(mapping_elems)
    return _resolve_raw_type_names(raw_names, imports, module_name)


def _apply_class_descriptors(
    index: ProjectIndex,
    cls_descriptors: dict[str, dict[str, Any]],
) -> None:
    """Finalize fresh class metadata in the parent using finalized cross-module imports."""
    for mod in index.modules.values():
        for cls_info in mod.classes.values():
            desc = cls_descriptors.get(cls_info.qualname)
            if desc is None:
                continue

            bases: list[str] = []
            raw_bases: list[str] = [str(b) for b in desc["raw_bases"]]
            is_proto = False
            is_abc = bool(desc["has_abc_metaclass"])
            for raw in raw_bases:
                resolved = _resolve_dotted(raw, mod.imports, mod.module_name)
                bases.append(resolved)
                if raw in {
                    "Protocol",
                    "typing.Protocol",
                    "typing_extensions.Protocol",
                } or resolved.endswith(".Protocol"):
                    is_proto = True
                if raw in {"ABC", "abc.ABC"} or resolved in {"abc.ABC", "abc.ABCMeta"}:
                    is_abc = True

            for attr_name, raw_ann_types, container_specs in desc["ann_assigns"]:
                types = _resolve_raw_type_names(raw_ann_types, mod.imports, mod.module_name)
                if types:
                    cls_info.attr_types[attr_name] = types[0]
                    cls_info.attr_type_union[attr_name] = types
                elems = _resolve_raw_container_specs(container_specs, mod.imports, mod.module_name)
                if elems:
                    cls_info.attr_element_types[attr_name] = elems

            abstract_set: set[str] = set()
            for method_name, dec_raws in desc["method_decorators"]:
                dec_names: list[str] = []
                for raw in dec_raws:
                    dec_names.append(_resolve_dotted(raw, mod.imports, mod.module_name))
                    dec_names.append(raw)
                is_abstract = any(
                    n in {"abstractmethod", "abc.abstractmethod"} or n.endswith(".abstractmethod")
                    for n in dec_names
                )
                is_prop = any(
                    n
                    in {
                        "property",
                        "builtins.property",
                        "cached_property",
                        "functools.cached_property",
                    }
                    or n.endswith(".cached_property")
                    for n in dec_names
                )
                if is_abstract:
                    is_abc = True
                    abstract_set.add(method_name)
                elif is_proto and not method_name.startswith("__"):
                    abstract_set.add(method_name)
                if is_prop:
                    cls_info.properties[method_name] = f"{cls_info.qualname}.{method_name}"

            cls_info.bases = tuple(bases)
            cls_info.raw_bases = tuple(raw_bases)
            cls_info.is_protocol = is_proto
            cls_info.is_abc = is_abc
            cls_info.abstract_methods = frozenset(abstract_set)
            cls_info._raw_node = None
            index.property_names.update(cls_info.properties.keys())


def _apply_function_return_descriptors(
    index: ProjectIndex,
    fn_descriptors: dict[str, dict[str, Any]],
) -> None:
    """Resolve function return types, `is_noreturn`, and `returns_coroutine` in the parent."""
    # Pass 1: explicit return annotations.
    for mod in index.modules.values():
        for fn in mod.functions:
            desc = fn_descriptors.get(fn.qualname)
            if desc is None or not desc["has_returns"]:
                continue
            raw_returns: list[str] = desc["raw_returns"]
            if len(raw_returns) == 1:
                raw_ret = raw_returns[0]
                res_ret = _resolve_dotted(raw_ret, mod.imports, mod.module_name)
                if raw_ret in _NORETURN_ANNOTATIONS or res_ret in _NORETURN_ANNOTATIONS:
                    fn.is_noreturn = True
            for raw_ret in raw_returns:
                res_ret = _resolve_dotted(raw_ret, mod.imports, mod.module_name)
                if (
                    (
                        raw_ret in _COROUTINE_RETURN_ANNOTATIONS
                        or res_ret in _COROUTINE_RETURN_ANNOTATIONS
                    )
                    and not fn.is_async_generator
                    and not fn.is_async_context_manager
                    and not fn.has_opaque_decorator
                ):
                    fn.returns_coroutine = True
            fn.return_types = _resolve_raw_type_names(raw_returns, mod.imports, mod.module_name)

    # Pass 2: simple single-type constructor returns for unannotated functions.
    for mod in index.modules.values():
        for fn in mod.functions:
            if fn.return_types:
                continue
            desc = fn_descriptors.get(fn.qualname)
            if desc is None or desc["ambiguous_returns"]:
                continue
            return_calls: list[str] = desc["return_calls"]
            if not return_calls:
                continue

            returned_sets: list[tuple[str, ...]] = []
            has_ambiguous = False
            for raw in return_calls:
                resolved = _resolve_dotted(raw, mod.imports, mod.module_name)
                if resolved in _KNOWN_FACTORY_RETURN_TYPES:
                    returned_sets.append((_KNOWN_FACTORY_RETURN_TYPES[resolved],))
                elif resolved in index.functions and index.functions[resolved].return_types:
                    returned_sets.append(index.functions[resolved].return_types)
                elif resolved in index.classes or "." in resolved:
                    returned_sets.append((resolved,))
                else:
                    has_ambiguous = True
                    break

            if not has_ambiguous and returned_sets:
                first_set = set(returned_sets[0])
                if all(set(s) == first_set for s in returned_sets):
                    fn.return_types = returned_sets[0]


def _build_stage2_snapshot(index: ProjectIndex) -> dict[str, Any]:
    """Build a compact, plain-serializable cross-module snapshot for Stage 2 workers."""
    return {
        "classes": {
            cls_qual: (
                c.name,
                c.module_name,
                list(c.bases),
                list(c.raw_bases),
                dict(c.methods),
                dict(c.attr_types),
                {k: list(v) for k, v in c.attr_type_union.items()},
                {k: list(v) for k, v in c.attr_element_types.items()},
                dict(c.properties),
                sorted(c.abstract_methods),
                c.is_protocol,
                c.is_abc,
                c.has_async_limiter,
            )
            for cls_qual, c in index.classes.items()
        },
        "fn_return_types": {
            qn: list(fn.return_types) for qn, fn in index.functions.items() if fn.return_types
        },
        "fn_async_gen_flags": {qn: fn.is_async_generator for qn, fn in index.functions.items()},
        "coro_producer_fns": sorted(
            qn for qn, fn in index.functions.items() if _is_coroutine_producer(fn)
        ),
        "property_names": sorted(index.property_names),
        "higher_order_fn_names": sorted(index._higher_order_fn_names),
    }


def index_project_parallel(
    files: Sequence[Path],
    root: Path,
    config: AsyncVetConfig,
    *,
    jobs: int | str = 1,
    source_overrides: dict[Path, str] | None = None,
    min_files: int = PARALLEL_MIN_FILES,
) -> ProjectIndex:
    """Index *files* across multiple processes with 100% parity to `index_project()`."""
    effective_jobs = _effective_worker_count(jobs, len(files), min_files=min_files)
    if effective_jobs <= 1:
        return index_project(
            list(files),
            root,
            config,
            source_overrides=source_overrides,
            _allow_parallel=False,
        )

    import asyncvet

    resolved_root = root.resolve()
    extra_offloads = config.serialized_offloads()
    resolved_overrides = (
        {p.resolve(): text for p, text in source_overrides.items()} if source_overrides else {}
    )
    cache_root = Path(config.cache_dir)
    if not cache_root.is_absolute():
        cache_root = resolved_root / cache_root
    config_key = (
        make_cache_config_key(
            tool_version=asyncvet.__version__,
            extra_offloads=extra_offloads,
            custom_rules=config.serialized_custom_rules(),
        )
        if config.use_cache
        else ""
    )

    prepared: list[tuple[str, Path, str, str | None]] = []
    for file_path in files:
        resolved_file = file_path.resolve()
        try:
            rel_posix = resolved_file.relative_to(resolved_root).as_posix()
        except ValueError:
            rel_posix = file_path.name
        module_name = _module_name_for_path(file_path, resolved_root, rel_posix=rel_posix)
        override_text = resolved_overrides.get(resolved_file)
        prepared.append((rel_posix, file_path, module_name, override_text))

    prepared.sort(key=lambda entry: (entry[0], entry[1].as_posix()))

    stage1_items: list[tuple[int, str, str, str, str | None]] = [
        (idx, str(file_path), rel_posix, module_name, override_text)
        for idx, (rel_posix, file_path, module_name, override_text) in enumerate(prepared)
    ]
    stage1_chunks = _split_balanced_chunks(stage1_items, effective_jobs)
    run_id = uuid.uuid4().hex
    now_ns = time.time_ns()

    try:
        with ProcessPoolExecutor(max_workers=effective_jobs) as executor:
            stage1_futures = [
                executor.submit(
                    _index_file_chunk,
                    chunk,
                    run_id=run_id,
                    max_file_size_bytes=config.max_file_size_bytes,
                    use_cache=config.use_cache,
                    cache_root_str=str(cache_root),
                    config_key=config_key,
                    now_ns=now_ns,
                )
                for chunk in stage1_chunks
            ]
            stage1_results: list[dict[str, Any]] = []
            for fut in stage1_futures:
                stage1_results.extend(fut.result())

            index = ProjectIndex(root=resolved_root)
            cls_descriptors: dict[str, dict[str, Any]] = {}
            fn_descriptors: dict[str, dict[str, Any]] = {}
            source_sha_by_mod: dict[str, str] = {}
            override_by_mod: dict[str, str | None] = {}

            for item in stage1_results:
                file_idx = int(item["file_idx"])
                rel_posix, file_path, module_name, override_text = prepared[file_idx]
                kind = item["kind"]

                if kind == "error":
                    index.parse_errors.append((file_path, str(item["error"])))
                    continue

                if kind == "cache_hit":
                    cached_mod = _deserialize_cached_module(
                        item["payload"],
                        file_path,
                        rel_posix,
                        module_name,
                        index,
                    )
                    if cached_mod is None:
                        raise RuntimeError(
                            f"Failed to deserialize cached module payload for {rel_posix}"
                        )
                    cached_mod.file_sha256 = str(item["file_sha256"])
                    cached_mod.file_size = int(item["file_size"])
                    cached_mod.file_mtime_ns = int(item["file_mtime_ns"])
                    index.modules[module_name] = cached_mod
                    index.files_scanned += 1
                    index.cache_hits += 1
                    continue

                sup_raw = item["suppressions"]
                suppressions = LineSuppressions(
                    ignore_all_lines=frozenset(int(x) for x in sup_raw["ignore_all"]),
                    ignore_rules_by_line={
                        int(k): frozenset(str(r) for r in v) for k, v in sup_raw["by_line"].items()
                    },
                )
                dunder_all_raw = item["dunder_all"]
                dunder_all = (
                    tuple(str(x) for x in dunder_all_raw) if dunder_all_raw is not None else None
                )
                mod = ModuleInfo(
                    module_name=module_name,
                    file=file_path,
                    rel_posix=rel_posix,
                    source="",
                    lines=(),
                    tree=None,
                    suppressions=suppressions,
                    imports={str(k): str(v) for k, v in item["imports"].items()},
                    raw_imports={str(k): str(v) for k, v in item["raw_imports"].items()},
                    reexports={str(k): str(v) for k, v in item["reexports"].items()},
                    star_imports=[str(x) for x in item["star_imports"]],
                    dunder_all=dunder_all,
                    public_names={str(x) for x in item["public_names"]},
                    module_var_types={str(k): str(v) for k, v in item["module_var_types"].items()},
                    from_cache=False,
                    file_sha256=str(item["file_sha256"]),
                    file_size=int(item["file_size"]),
                    file_mtime_ns=int(item["file_mtime_ns"]),
                    source_identity=item["source_identity"],
                )

                for cdata in item["classes"]:
                    cls_qual = str(cdata["qualname"])
                    cls_info = ClassInfo(
                        qualname=cls_qual,
                        name=str(cdata["name"]),
                        module_name=module_name,
                        bases=tuple(str(x) for x in cdata["bases"]),
                        methods={str(k): str(v) for k, v in cdata["methods"].items()},
                        attr_types={str(k): str(v) for k, v in cdata["attr_types"].items()},
                        has_async_limiter=bool(cdata["has_async_limiter"]),
                    )
                    mod.classes[cls_qual] = cls_info
                    index.classes[cls_qual] = cls_info
                    cls_descriptors[cls_qual] = cdata["descriptor"]

                for fdata in item["functions"]:
                    fn_qual = str(fdata["qualname"])
                    fn_info = FunctionInfo(
                        qualname=fn_qual,
                        name=str(fdata["name"]),
                        module_name=module_name,
                        file=file_path,
                        rel_posix=rel_posix,
                        line=int(fdata["line"]),
                        col=int(fdata["col"]),
                        is_async=bool(fdata["is_async"]),
                        is_async_generator=bool(fdata["is_async_generator"]),
                        is_async_context_manager=bool(fdata["is_async_context_manager"]),
                        class_qualname=(
                            str(fdata["class_qualname"])
                            if fdata["class_qualname"] is not None
                            else None
                        ),
                        node=None,
                        has_opaque_decorator=bool(fdata["has_opaque_decorator"]),
                        has_overload_stub=bool(fdata["has_overload_stub"]),
                    )
                    mod.functions.append(fn_info)
                    index.functions[fn_qual] = fn_info
                    fn_descriptors[fn_qual] = fdata["return_desc"]

                index._higher_order_fn_names.update(str(n) for n in item["higher_order_fn_names"])
                index.modules[module_name] = mod
                index.files_scanned += 1
                index.cache_misses += 1
                source_sha_by_mod[module_name] = str(item["source_sha"])
                override_by_mod[module_name] = override_text

            # Parent cross-module resolution matching sequential index_project() order.
            _resolve_star_imports(index)
            _resolve_sibling_imports(index)
            _resolve_package_reexports(index)

            _apply_class_descriptors(index, cls_descriptors)
            _finalize_class_metadata(index)
            _apply_function_return_descriptors(index, fn_descriptors)
            _build_class_hierarchy(index)

            uncached_mods = [mod for mod in index.modules.values() if not mod.from_cache]
            if uncached_mods:
                snapshot = _build_stage2_snapshot(index)
                stage2_specs: list[dict[str, Any]] = [
                    {
                        "module_name": mod.module_name,
                        "file_path": str(mod.file),
                        "rel_posix": mod.rel_posix,
                        "source_sha": source_sha_by_mod[mod.module_name],
                        "file_sha256": mod.file_sha256,
                        "file_size": mod.file_size,
                        "file_mtime_ns": mod.file_mtime_ns,
                        "source_identity": mod.source_identity,
                        "override_text": override_by_mod.get(mod.module_name),
                        "resolved_imports": dict(mod.imports),
                        "reexports": dict(mod.reexports),
                        "fn_meta": {
                            fn.qualname: (
                                list(fn.return_types),
                                fn.is_noreturn,
                                fn.returns_coroutine,
                            )
                            for fn in mod.functions
                        },
                    }
                    for mod in uncached_mods
                ]
                stage2_chunks = _split_balanced_chunks(stage2_specs, effective_jobs)
                stage2_futures = [
                    executor.submit(
                        _collect_bodies_chunk,
                        chunk,
                        snapshot,
                        run_id=run_id,
                        root_str=str(resolved_root),
                        extra_offloads=extra_offloads,
                        config_key=config_key,
                    )
                    for chunk in stage2_chunks
                ]

                for fut in stage2_futures:
                    for mod_result in fut.result():
                        mod_name = str(mod_result["module_name"])
                        prev_mod = index.modules[mod_name]
                        deserialized = _deserialize_cached_module(
                            mod_result["payload"],
                            prev_mod.file,
                            prev_mod.rel_posix,
                            mod_name,
                            index,
                        )
                        if deserialized is None:
                            raise RuntimeError(
                                f"Failed to deserialize Stage 2 payload for {prev_mod.rel_posix}"
                            )
                        deserialized.imports = prev_mod.imports
                        deserialized.from_cache = False
                        deserialized.file_sha256 = prev_mod.file_sha256
                        deserialized.file_size = prev_mod.file_size
                        deserialized.file_mtime_ns = prev_mod.file_mtime_ns
                        deserialized.source_identity = prev_mod.source_identity

                        overload_stubs = {str(q) for q in mod_result.get("overload_stubs", ())}
                        if overload_stubs:
                            for fn in deserialized.functions:
                                if fn.qualname in overload_stubs:
                                    fn.has_overload_stub = True

                        index.modules[mod_name] = deserialized

            for mod in index.modules.values():
                if mod.from_cache:
                    _refresh_cached_module_bindings(mod, index)

            return index
    except (OSError, RuntimeError):
        return index_project(
            list(files),
            root,
            config,
            source_overrides=source_overrides,
            _allow_parallel=False,
        )
