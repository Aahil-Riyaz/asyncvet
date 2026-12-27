"""Surgical, format-preserving AST span auto-fixer for semantics-safe asyncvet fixes."""

from __future__ import annotations

import ast
import contextlib
import difflib
import os
import re
import stat
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig, LineSuppressions, load_config, parse_inline_suppressions
from asyncvet.indexer import ModuleInfo, discover_python_files
from asyncvet.models import AnalysisReport, Diagnostic

_NEWLINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n|$)")


@dataclass(frozen=True, slots=True)
class TextEdit:
    """Exact character-span replacement inside one Python source file."""

    start: int
    end: int
    replacement: str
    rule_id: str
    description: str


@dataclass(frozen=True, slots=True)
class FileFixResult:
    """Result of fixing a single file."""

    file: Path
    applied_count: int
    skipped_conflicts: int
    skipped_syntax_error: bool
    diff: str
    edits: tuple[TextEdit, ...]


@dataclass(frozen=True, slots=True)
class FixReport:
    """Aggregate report returned by `fix_paths()`."""

    root: Path
    dry_run: bool
    files_scanned: int
    files_modified: int
    total_applied: int
    total_skipped_conflicts: int
    file_results: tuple[FileFixResult, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return {
            "root": str(self.root),
            "dry_run": self.dry_run,
            "files_scanned": self.files_scanned,
            "files_modified": self.files_modified,
            "total_applied": self.total_applied,
            "total_skipped_conflicts": self.total_skipped_conflicts,
            "files": [
                {
                    "file": res.file.relative_to(self.root).as_posix()
                    if res.file.is_relative_to(self.root)
                    else str(res.file),
                    "applied_count": res.applied_count,
                    "skipped_conflicts": res.skipped_conflicts,
                    "skipped_syntax_error": res.skipped_syntax_error,
                    "edits": [
                        {
                            "rule_id": e.rule_id,
                            "description": e.description,
                            "start": e.start,
                            "end": e.end,
                        }
                        for e in res.edits
                    ],
                }
                for res in self.file_results
            ],
        }


def _split_source_lines(source: str) -> tuple[list[int], list[str]]:
    """Split *source* matching Python's AST line numbering (`\\r\\n`, `\\r`, `\\n`)."""
    line_starts: list[int] = []
    line_strs: list[str] = []
    pos = 0
    for match in _NEWLINE_RE.finditer(source):
        seg = match.group(0)
        if not seg and pos == len(source):
            break
        line_starts.append(pos)
        line_strs.append(seg)
        pos += len(seg)
        if pos == len(source):
            break
    if not line_starts:
        line_starts.append(0)
        line_strs.append("")
    return line_starts, line_strs


def _ast_pos_to_offset(
    line_starts: list[int],
    line_strs: list[str],
    lineno: int,
    utf8_byte_col: int,
) -> int:
    idx = max(lineno - 1, 0)
    if idx >= len(line_starts):
        return (line_starts[-1] + len(line_strs[-1])) if line_starts else 0
    line_text = line_strs[idx]
    if line_text.isascii():
        char_in_line = min(max(utf8_byte_col, 0), len(line_text))
    else:
        raw = line_text.encode("utf-8")
        char_in_line = len(raw[: max(utf8_byte_col, 0)].decode("utf-8", errors="ignore"))
    return line_starts[idx] + char_in_line


def _node_span(
    line_starts: list[int],
    line_strs: list[str],
    node: ast.AST,
) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col_offset = getattr(node, "end_col_offset", None)
    if lineno is None or col_offset is None or end_lineno is None or end_col_offset is None:
        return None
    start = _ast_pos_to_offset(line_starts, line_strs, lineno, col_offset)
    end = _ast_pos_to_offset(line_starts, line_strs, end_lineno, end_col_offset)
    if end < start:
        return None
    return start, end


def apply_text_edits(source: str, edits: Sequence[TextEdit]) -> tuple[str, int, int, bool]:
    """Apply non-overlapping *edits*, returning `(new_source, applied, conflicts, syntax_err)`.

    Never uses `ast.unparse`. Validates the resulting source with `ast.parse` and reverts on error.
    """
    if not edits:
        return source, 0, 0, False

    sorted_edits = sorted(edits, key=lambda e: (e.start, e.end))
    accepted: list[TextEdit] = []
    conflicts = 0
    last_end = -1
    seen_zero_len: set[tuple[int, str]] = set()

    for edit in sorted_edits:
        if edit.start < 0 or edit.end > len(source) or edit.end < edit.start:
            conflicts += 1
            continue
        if edit.start == edit.end:
            z_key = (edit.start, edit.replacement)
            if z_key in seen_zero_len:
                continue
            if edit.start < last_end:
                conflicts += 1
                continue
            seen_zero_len.add(z_key)
            accepted.append(edit)
            last_end = max(last_end, edit.end)
            continue
        if edit.start < last_end:
            conflicts += 1
            continue
        accepted.append(edit)
        last_end = edit.end

    if not accepted:
        return source, 0, conflicts, False

    chunks: list[str] = []
    cursor = 0
    for edit in accepted:
        chunks.append(source[cursor : edit.start])
        chunks.append(edit.replacement)
        cursor = edit.end
    chunks.append(source[cursor:])
    candidate = "".join(chunks)

    try:
        ast.parse(candidate)
    except SyntaxError:
        return source, 0, conflicts, True

    return candidate, len(accepted), conflicts, False


def _detect_newline(source: str) -> str:
    idx = source.find("\n")
    if idx > 0 and source[idx - 1] == "\r":
        return "\r\n"
    return "\n"


def _local_bound_names_in_fn(fn_node: ast.AsyncFunctionDef) -> set[str]:
    names: set[str] = {
        a.arg for a in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs)
    }
    if fn_node.args.vararg:
        names.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg:
        names.add(fn_node.args.kwarg.arg)

    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(cur.name)
            continue
        if isinstance(cur, ast.Name) and isinstance(cur.ctx, (ast.Store, ast.Del)):
            names.add(cur.id)
        elif isinstance(cur, (ast.Import, ast.ImportFrom)):
            for alias in cur.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(cur, ast.ExceptHandler) and cur.name:
            names.add(cur.name)
        elif isinstance(cur, (ast.Global, ast.Nonlocal)):
            names.update(cur.names)
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    return names


def _module_shadows_name(tree: ast.Module, name: str) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    return True
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id == name:
                return True
        elif (
            isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and stmt.name == name
        ):
            return True
    return False


def _has_plain_asyncio_import(tree: ast.Module) -> bool:
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "asyncio" and alias.asname is None:
                    return True
    return False


def _find_asyncio_import_offset(
    source: str,
    tree: ast.Module,
    line_starts: list[int],
    line_strs: list[str],
) -> tuple[int, str]:
    nl = _detect_newline(source)
    insert_after_stmt: ast.stmt | None = None
    for idx, stmt in enumerate(tree.body):
        if (
            idx == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ) or (isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__"):
            insert_after_stmt = stmt
        else:
            break

    if insert_after_stmt is not None:
        end_line = getattr(insert_after_stmt, "end_lineno", insert_after_stmt.lineno)
        if end_line < len(line_starts):
            return line_starts[end_line], f"import asyncio{nl}"
        return len(source), f"{nl}import asyncio{nl}"

    # Skip leading shebang / encoding comment lines if placing at top of file.
    offset = 0
    for i, lstr in enumerate(line_strs[:2]):
        if lstr.startswith("#") and (i == 0 or "coding" in lstr):
            offset += len(lstr)
        else:
            break
    return offset, f"import asyncio{nl}"


def _is_async_genexp(genexp: ast.GeneratorExp) -> bool:
    """Return True if *genexp* already awaits in its own scope, making it an async generator."""
    if any(gen.is_async for gen in genexp.generators):
        return True
    first, *rest = genexp.generators
    stack: list[ast.AST] = [genexp.elt, *first.ifs, *rest]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Await) or (isinstance(cur, ast.comprehension) and cur.is_async):
            return True
        if isinstance(cur, ast.Lambda):
            continue
        if isinstance(cur, ast.GeneratorExp):
            stack.append(cur.generators[0].iter)
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _walk_own_async_fn(
    fn_node: ast.AsyncFunctionDef,
) -> tuple[list[tuple[ast.Call, ast.AST | None, bool]], list[ast.ExceptHandler]]:
    """Collect `(call, parent, can_await)` and `ExceptHandler` nodes in *fn_node*'s own scope.

    `can_await` is False where an `await` would turn a sync generator expression into an async
    generator. Its first iterator is evaluated in the enclosing scope, so it is unaffected.
    """
    calls: list[tuple[ast.Call, ast.AST | None, bool]] = []
    handlers: list[ast.ExceptHandler] = []
    stack: list[tuple[ast.AST, ast.AST | None, bool]] = [(st, fn_node, True) for st in fn_node.body]
    while stack:
        cur, parent, can_await = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Call):
            calls.append((cur, parent, can_await))
        elif isinstance(cur, ast.ExceptHandler):
            handlers.append(cur)
        elif isinstance(cur, ast.GeneratorExp):
            is_async = _is_async_genexp(cur)
            first = cur.generators[0]
            stack.append((first.iter, first, can_await))
            stack.extend((node, first, is_async) for node in (first.target, *first.ifs))
            stack.extend((node, cur, is_async) for node in (cur.elt, *cur.generators[1:]))
            continue
        for child in ast.iter_child_nodes(cur):
            stack.append((child, cur, can_await))
    return calls, handlers


def _collect_file_edits(
    file_path: Path,
    source: str,
    mod: ModuleInfo | None,
    diags: Sequence[Diagnostic],
    config: AsyncVetConfig,
    suppressions: LineSuppressions,
    *,
    include_unsafe: bool = False,
) -> list[TextEdit]:
    try:
        tree = ast.parse(source, filename=str(file_path))
    except SyntaxError:
        return []

    line_starts, line_strs = _split_source_lines(source)
    imports = mod.imports if mod is not None else _quick_imports(tree)
    rel_posix = mod.rel_posix if mod is not None else file_path.name

    async_fns: list[ast.AsyncFunctionDef] = []
    fn_stack: list[ast.AST] = list(tree.body)
    while fn_stack:
        cur = fn_stack.pop()
        if isinstance(cur, ast.AsyncFunctionDef):
            async_fns.append(cur)
        for child in ast.iter_child_nodes(cur):
            fn_stack.append(child)

    edits: list[TextEdit] = []
    needs_asyncio_import = False
    asyncio_shadowed_at_mod = _module_shadows_name(tree, "asyncio")

    av001_sleep_locs = {
        (d.location.line, d.location.col)
        for d in diags
        if d.rule_id == "AV001" and d.symbol == "time.sleep"
    }
    unawaited_bare_locs = {
        (d.location.line, d.location.col) for d in diags if d.rule_id in {"AV011", "AV015"}
    }
    av007_locs = {d.location.line for d in diags if d.rule_id == "AV007"}

    av011_enabled = config.is_rule_enabled("AV011", rel_posix)

    for afn in async_fns:
        local_bounds = _local_bound_names_in_fn(afn)
        fn_calls, fn_handlers = _walk_own_async_fn(afn)
        asyncio_local_shadow = asyncio_shadowed_at_mod or ("asyncio" in local_bounds)

        for call, parent, can_await in fn_calls:
            c_loc = (call.lineno, call.col_offset + 1)

            # 1. AV001: time.sleep(...) -> await asyncio.sleep(...)
            if c_loc in av001_sleep_locs and not suppressions.is_suppressed(call.lineno, "AV001"):
                if can_await and not asyncio_local_shadow:
                    can_fix_sleep = False
                    if (
                        isinstance(call.func, ast.Name)
                        and imports.get(call.func.id) == "time.sleep"
                    ):
                        if call.func.id not in local_bounds:
                            can_fix_sleep = True
                    elif (
                        isinstance(call.func, ast.Attribute)
                        and isinstance(call.func.value, ast.Name)
                        and call.func.attr == "sleep"
                        and imports.get(call.func.value.id) == "time"
                        and call.func.value.id not in local_bounds
                    ):
                        can_fix_sleep = True

                    if can_fix_sleep and not isinstance(parent, ast.Await):
                        c_span = _node_span(line_starts, line_strs, call)
                        f_span = _node_span(line_starts, line_strs, call.func)
                        if c_span is not None and f_span is not None:
                            args_src = source[f_span[1] : c_span[1]]
                            if args_src.lstrip().startswith("("):
                                edits.append(
                                    TextEdit(
                                        start=c_span[0],
                                        end=c_span[1],
                                        replacement=f"await asyncio.sleep{args_src}",
                                        rule_id="AV001",
                                        description=(
                                            "Replace blocking `time.sleep` with "
                                            "`await asyncio.sleep`"
                                        ),
                                    )
                                )
                                needs_asyncio_import = True
                continue

            # 2. AV011: asyncio.get_event_loop() -> asyncio.get_running_loop()
            if (
                av011_enabled
                and not call.args
                and not call.keywords
                and not suppressions.is_suppressed(call.lineno, "AV011")
            ):
                if (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "get_event_loop"
                    and isinstance(call.func.value, ast.Name)
                    and imports.get(call.func.value.id) == "asyncio"
                    and call.func.value.id not in local_bounds
                ):
                    f_span = _node_span(line_starts, line_strs, call.func)
                    v_span = _node_span(line_starts, line_strs, call.func.value)
                    if f_span is not None and v_span is not None:
                        edits.append(
                            TextEdit(
                                start=v_span[1],
                                end=f_span[1],
                                replacement=".get_running_loop",
                                rule_id="AV011",
                                description=(
                                    "Replace deprecated `get_event_loop()` with "
                                    "`get_running_loop()` inside async def"
                                ),
                            )
                        )
                        continue
                if (
                    isinstance(call.func, ast.Name)
                    and imports.get(call.func.id) == "asyncio.get_event_loop"
                    and call.func.id not in local_bounds
                    and not asyncio_local_shadow
                ):
                    f_span = _node_span(line_starts, line_strs, call.func)
                    if f_span is not None:
                        edits.append(
                            TextEdit(
                                start=f_span[0],
                                end=f_span[1],
                                replacement="asyncio.get_running_loop",
                                rule_id="AV011",
                                description=(
                                    "Replace deprecated `get_event_loop()` with "
                                    "`asyncio.get_running_loop()` inside async def"
                                ),
                            )
                        )
                        needs_asyncio_import = True
                        continue

            # 3. AV011 / AV015: standalone unawaited coroutine Expr statement -> await <call>
            if (
                c_loc in unawaited_bare_locs
                and isinstance(parent, ast.Expr)
                and parent.value is call
                and not suppressions.is_suppressed(call.lineno, "AV011")
                and not suppressions.is_suppressed(call.lineno, "AV015")
            ):
                c_span = _node_span(line_starts, line_strs, call)
                if c_span is not None:
                    rule_tag = (
                        "AV011"
                        if any(
                            d.rule_id == "AV011" and (d.location.line, d.location.col) == c_loc
                            for d in diags
                        )
                        else "AV015"
                    )
                    edits.append(
                        TextEdit(
                            start=c_span[0],
                            end=c_span[0],
                            replacement="await ",
                            rule_id=rule_tag,
                            description="Await standalone coroutine call",
                        )
                    )

        # 4. AV007: trivial single-statement `pass` / `...` inside CancelledError/BaseException
        for handler in fn_handlers:
            if handler.lineno not in av007_locs:
                continue
            if len(handler.body) != 1:
                continue
            body_stmt = handler.body[0]
            if suppressions.is_suppressed(body_stmt.lineno, "AV007") or suppressions.is_suppressed(
                handler.lineno, "AV007"
            ):
                continue
            is_trivial_noop = isinstance(body_stmt, ast.Pass) or (
                isinstance(body_stmt, ast.Expr)
                and isinstance(body_stmt.value, ast.Constant)
                and body_stmt.value.value is Ellipsis
            )
            if not is_trivial_noop:
                continue
            stmt_span = _node_span(line_starts, line_strs, body_stmt)
            if stmt_span is not None:
                edits.append(
                    TextEdit(
                        start=stmt_span[0],
                        end=stmt_span[1],
                        replacement="raise",
                        rule_id="AV007",
                        description="Re-raise instead of silently ignoring cancellation",
                    )
                )

    from asyncvet.fix_recipes import build_import_edits, collect_recipe_edits

    required_imports: list[str] = []
    if needs_asyncio_import and not asyncio_shadowed_at_mod:
        required_imports.append("import asyncio")

    recipe_edits = collect_recipe_edits(
        file_path,
        source,
        diags,
        include_unsafe=include_unsafe,
        suppressions=suppressions,
        imports=imports,
    )
    for recipe_edit in recipe_edits:
        cand = recipe_edit.edit
        overlaps = any(not (cand.end <= e.start or cand.start >= e.end) for e in edits)
        if overlaps:
            continue
        edits.append(cand)
        required_imports.extend(recipe_edit.required_imports)

    if required_imports:
        edits.extend(
            build_import_edits(
                source,
                tree,
                required_imports,
                line_starts=line_starts,
                line_strs=line_strs,
            )
        )

    return edits


def _quick_imports(tree: ast.Module) -> dict[str, str]:
    imports: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                imports[bound] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
            for alias in stmt.names:
                if alias.name != "*":
                    bound = alias.asname or alias.name
                    imports[bound] = f"{stmt.module}.{alias.name}"
    return imports


def _atomic_write_preserving_mode(path: Path, data: bytes) -> None:
    try:
        orig_mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        orig_mode = None
    fd, tmp_name = tempfile.mkstemp(prefix=".asyncvet-fix-", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        if orig_mode is not None:
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, orig_mode)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def fix_paths(
    targets: Sequence[Path],
    *,
    config: AsyncVetConfig | None = None,
    root: Path | None = None,
    dry_run: bool = False,
    include_unsafe: bool = False,
) -> FixReport:
    """Analyze *targets* and apply format-preserving fixes (`SAFE`-only by default)."""
    resolved_targets = tuple(t.resolve() for t in targets) if targets else (Path.cwd().resolve(),)
    if root is not None:
        project_root = root.resolve()
    elif len(resolved_targets) == 1:
        project_root = (
            resolved_targets[0].parent if resolved_targets[0].is_file() else resolved_targets[0]
        )
    else:
        project_root = Path.cwd().resolve()

    active_config = config if config is not None else load_config(project_root)
    fix_cfg = AsyncVetConfig(
        include=active_config.include,
        exclude=active_config.exclude,
        select=active_config.select,
        ignore=active_config.ignore,
        per_file_ignores=active_config.per_file_ignores,
        max_depth=active_config.max_depth,
        fail_on=active_config.fail_on,
        extra_blocking_calls=active_config.extra_blocking_calls,
        safe_calls=active_config.safe_calls,
        offload_functions=active_config.offload_functions,
        offload_wrappers=active_config.offload_wrappers,
        max_file_size_bytes=active_config.max_file_size_bytes,
        cache_dir=active_config.cache_dir,
        use_cache=False,
        jobs=active_config.jobs,
        cancellation_boundaries=active_config.cancellation_boundaries,
    )
    report: AnalysisReport = analyze_paths(resolved_targets, config=fix_cfg, root=project_root)
    target_files = discover_python_files(resolved_targets, project_root, fix_cfg)

    diags_by_file: dict[Path, list[Diagnostic]] = {}
    for diag in report.diagnostics:
        diags_by_file.setdefault(diag.location.file.resolve(), []).append(diag)

    mod_by_file: dict[Path, ModuleInfo] = {}
    if report._index is not None:
        for mod in report._index.modules.values():
            mod_by_file[mod.file.resolve()] = mod

    results: list[FileFixResult] = []
    files_modified = 0
    total_applied = 0
    total_conflicts = 0

    for file_path in target_files:
        resolved_file = file_path.resolve()
        try:
            raw_bytes = resolved_file.read_bytes()
            source = raw_bytes.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        mod = mod_by_file.get(resolved_file)
        suppressions = mod.suppressions if mod is not None else parse_inline_suppressions(source)
        file_diags = diags_by_file.get(resolved_file, [])
        edits = _collect_file_edits(
            resolved_file,
            source,
            mod,
            file_diags,
            fix_cfg,
            suppressions,
            include_unsafe=include_unsafe,
        )
        if not edits:
            continue

        new_source, applied, conflicts, syntax_err = apply_text_edits(source, edits)
        if applied == 0 and conflicts == 0 and not syntax_err:
            continue

        rel_str = (
            resolved_file.relative_to(project_root).as_posix()
            if resolved_file.is_relative_to(project_root)
            else str(resolved_file)
        )
        diff_text = ""
        if new_source != source:
            diff_text = "".join(
                difflib.unified_diff(
                    source.splitlines(keepends=True),
                    new_source.splitlines(keepends=True),
                    fromfile=f"a/{rel_str}",
                    tofile=f"b/{rel_str}",
                )
            )
            if not dry_run and not syntax_err and applied > 0:
                _atomic_write_preserving_mode(resolved_file, new_source.encode("utf-8"))
                files_modified += 1
            elif dry_run and applied > 0:
                files_modified += 1

        total_applied += applied
        total_conflicts += conflicts
        results.append(
            FileFixResult(
                file=resolved_file,
                applied_count=applied,
                skipped_conflicts=conflicts,
                skipped_syntax_error=syntax_err,
                diff=diff_text,
                edits=tuple(edits),
            )
        )

    return FixReport(
        root=project_root,
        dry_run=dry_run,
        files_scanned=len(target_files),
        files_modified=files_modified,
        total_applied=total_applied,
        total_skipped_conflicts=total_conflicts,
        file_results=tuple(results),
    )
