"""Compiler-grade concurrency and deadlock rules (`AV023`-`AV025`).

* ``AV023`` unbounded concurrency fan-out (``asyncio.gather`` spreading dynamic work).
* ``AV024`` inter-procedural AB-BA async lock-order inversion (global lock-order graph).
* ``AV025`` cancelled task not awaited on any exit path.

All rules are lazy: a cheap source/AST pre-check gates every function before the
expensive CFG and call-graph work runs.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from asyncvet.cancel_settlement import CancelSettlement, is_container_annotation
from asyncvet.cfg import ControlFlowGraph
from asyncvet.config import AsyncVetConfig
from asyncvet.indexer import (
    ClassInfo,
    FunctionInfo,
    ModuleInfo,
    ProjectIndex,
    expr_to_dotted,
    extract_snippet,
)
from asyncvet.models import (
    Category,
    Diagnostic,
    Location,
    RawIntraDiagnostic,
    RuleSpec,
    Severity,
    compute_fingerprint,
)

DEFAULT_AV024_MAX_DEPTH = 4
_AV023_SMALL_ITERABLE_LIMIT = 16

V070_RULE_SPECS: tuple[RuleSpec, ...] = (
    RuleSpec(
        id="AV023",
        name="unbounded-concurrency-gather",
        severity=Severity.WARNING,
        category=Category.CONCURRENCY,
        summary="Dynamic concurrency fan-out without a visible bound or limiter.",
        explanation=(
            "Spreading a dynamic iterable into `asyncio.gather(*[coro(x) for x in items])`, "
            "a generator expression, or an accumulated task list starts one coroutine per "
            "element at once. Large inputs exhaust database pools, sockets, and upstream "
            "rate limits. Use `asyncio.Semaphore`, `anyio.CapacityLimiter`, or fixed-size "
            "chunking to bound in-flight work."
        ),
        bad_example=(
            "async def fetch_all(urls: list[str]) -> list[bytes]:\n"
            "    return await asyncio.gather(*[fetch(u) for u in urls])"
        ),
        good_example=(
            "async def fetch_all(urls: list[str]) -> list[bytes]:\n"
            "    sem = asyncio.Semaphore(10)\n\n"
            "    async def bounded(u: str) -> bytes:\n"
            "        async with sem:\n"
            "            return await fetch(u)\n\n"
            "    return await asyncio.gather(*[bounded(u) for u in urls])"
        ),
    ),
    RuleSpec(
        id="AV024",
        name="async-lock-order-inversion",
        severity=Severity.ERROR,
        category=Category.CONCURRENCY,
        summary="Two async methods acquire the same two locks in opposite order (AB-BA deadlock).",
        explanation=(
            "If one coroutine holds lock A and waits for lock B while another holds B and "
            "waits for A, both coroutines block forever. The rule builds a per-class async "
            "lock-order graph across nested `async with` / `acquire()` sites and transitive "
            "`await self.helper()` calls, then reports every cycle."
        ),
        bad_example=(
            "class Account:\n"
            "    async def transfer_a_to_b(self) -> None:\n"
            "        async with self._a_lock:\n"
            "            async with self._b_lock:\n"
            "                pass\n\n"
            "    async def transfer_b_to_a(self) -> None:\n"
            "        async with self._b_lock:\n"
            "            async with self._a_lock:\n"
            "                pass"
        ),
        good_example=(
            "class Account:\n"
            "    async def transfer(self, forward: bool) -> None:\n"
            "        first, second = (\n"
            "            (self._a_lock, self._b_lock)\n"
            "            if forward\n"
            "            else (self._b_lock, self._a_lock)\n"
            "        )\n"
            "        async with first:\n"
            "            async with second:\n"
            "                pass"
        ),
    ),
    RuleSpec(
        id="AV025",
        name="cancelled-task-not-awaited",
        severity=Severity.WARNING,
        category=Category.CANCELLATION,
        summary="`Task.cancel()` called without awaiting or returning the cancelled task.",
        explanation=(
            "`Task.cancel()` only requests cancellation; the event loop settles it when the "
            "task is awaited. Calling `cancel()` and returning drops the exception, leaks the "
            "task, and can surface as `Task exception was never retrieved`."
        ),
        bad_example=("async def stop(task: asyncio.Task[None]) -> None:\n    task.cancel()"),
        good_example=(
            "async def stop(task: asyncio.Task[None]) -> None:\n"
            "    task.cancel()\n"
            "    try:\n"
            "        await task\n"
            "    except asyncio.CancelledError:\n"
            "        pass"
        ),
    ),
)

_V070_RULE_MAP: dict[str, RuleSpec] = {spec.id: spec for spec in V070_RULE_SPECS}

_LOCK_TYPES = ("Lock", "RLock")
_EXCLUDED_LOCK_TYPES = (
    "Semaphore",
    "BoundedSemaphore",
    "Condition",
    "Event",
    "AsyncExitStack",
    "CancelScope",
    "CapacityLimiter",
)
_TASK_FACTORIES = frozenset(
    {
        "asyncio.create_task",
        "asyncio.ensure_future",
        "asyncio.tasks.ensure_future",
        "asyncio.tasks.create_task",
        "loop.create_task",
        "get_running_loop.create_task",
    }
)
_CONSUMER_CALLS = frozenset(
    {
        "asyncio.gather",
        "asyncio.wait",
        "asyncio.wait_for",
        "asyncio.shield",
        "asyncio.as_completed",
        "asyncio.tasks.gather",
        "asyncio.tasks.wait",
        "asyncio.tasks.wait_for",
        "asyncio.tasks.shield",
        "asyncio.tasks.as_completed",
    }
)
_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)


# ---------------------------------------------------------------------------
# Lazy pre-checks
# ---------------------------------------------------------------------------


def _load_source(mod: ModuleInfo) -> str:
    """Return module source, reading it once when the module came from the disk cache."""
    if not mod.source:
        try:
            mod.source = mod.file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return ""
    return mod.source


def module_may_have_v070_hits(mod: ModuleInfo) -> tuple[bool, bool, bool]:
    """Return `(may_av023, may_av024, may_av025)` using a cheap source byte scan."""
    source = _load_source(mod)
    may023 = "gather" in source
    may024 = "async with" in source or ".acquire(" in source
    may025 = ".cancel(" in source
    return may023, may024, may025


def has_v070_rule_hints(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    mod: ModuleInfo | None = None,
) -> tuple[bool, bool, bool]:
    """Return fast own-scope hints for `(AV023, AV024, AV025)`."""
    is_async = isinstance(func_node, ast.AsyncFunctionDef)
    may023 = False
    may024 = False
    may025 = False
    stack: list[ast.AST] = list(func_node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, _NESTED_SCOPES):
            continue
        if isinstance(cur, ast.Call):
            func = cur.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if "gather" in name:
                may023 = True
            elif name == "cancel":
                may025 = True
            elif name == "acquire":
                may024 = True
        elif isinstance(cur, ast.AsyncWith):
            may024 = True
        if not is_async and (may023 or may024 or may025):
            continue
        for child in ast.iter_child_nodes(cur):
            stack.append(child)
    _ = mod
    return may023, may024, may025


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _ensure_tree(mod: ModuleInfo) -> bool:
    """Parse and attach *mod*'s AST when it was restored from the disk cache."""
    if mod.tree is not None and all(fn.node is not None for fn in mod.functions):
        return True
    source = mod.source
    if not source:
        if not mod.file.is_file():
            return False
        try:
            source = mod.file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
    try:
        tree = ast.parse(source, filename=str(mod.file))
    except SyntaxError:
        return False
    mod.source = source
    mod.tree = tree
    by_line = {
        (getattr(node, "lineno", -1), getattr(node, "name", "")): node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    for fn in mod.functions:
        if fn.node is None:
            fn.node = by_line.get((fn.line, fn.name))
    return True


def _scope_nodes(func_node: ast.AST) -> Iterable[ast.AST]:
    stack: list[ast.AST] = list(getattr(func_node, "body", []))
    while stack:
        cur = stack.pop()
        if isinstance(cur, _NESTED_SCOPES):
            continue
        yield cur
        stack.extend(ast.iter_child_nodes(cur))


def _import_aliases(mod: ModuleInfo, targets: frozenset[str]) -> set[str]:
    aliases: set[str] = {target.rsplit(".", maxsplit=1)[-1] for target in targets}
    for alias, target in mod.imports.items():
        if target in targets or target.rsplit(".", maxsplit=1)[-1] in aliases:
            aliases.add(alias)
            aliases.add(target.rsplit(".", maxsplit=1)[-1])
    return aliases


def _is_constant_iterable(node: ast.AST) -> bool:
    """Return True for literal constant collections and small constant ``range`` calls."""
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        if len(node.elts) > _AV023_SMALL_ITERABLE_LIMIT:
            return False
        return all(isinstance(elt, ast.Constant) for elt in node.elts)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
        and node.args
        and all(isinstance(arg, ast.Constant) for arg in node.args)
    ):
        int_values = [
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, int)
        ]
        if len(int_values) == len(node.args):
            return max(int_values) <= _AV023_SMALL_ITERABLE_LIMIT
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
        upper = node.slice.upper
        if isinstance(upper, ast.Constant) and isinstance(upper.value, int):
            return upper.value <= _AV023_SMALL_ITERABLE_LIMIT
    return False


def _comp_iter(node: ast.AST) -> ast.AST:
    """Return the outer iterable of a comprehension or generator expression."""
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return node.generators[0].iter
    return node


def _has_limiter_in_scope(func_node: ast.AST, extra_nodes: Sequence[ast.AST] = ()) -> bool:
    nodes: list[ast.AST] = list(_scope_nodes(func_node)) + list(extra_nodes)
    for node in nodes:
        if isinstance(node, ast.Call):
            name = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else getattr(node.func, "id", "")
            )
            if name in {"Semaphore", "BoundedSemaphore", "CapacityLimiter"}:
                return True
        elif isinstance(node, ast.AsyncWith):
            continue
        elif isinstance(node, ast.AnnAssign):
            for sub in ast.walk(node.annotation):
                sub_name = sub.attr if isinstance(sub, ast.Attribute) else getattr(sub, "id", "")
                if sub_name in {"Semaphore", "BoundedSemaphore", "CapacityLimiter"}:
                    return True
    return False


_ASYNCIO_GATHER_TARGETS = frozenset({"asyncio.gather", "asyncio.tasks.gather"})


def _is_asyncio_gather(call: ast.Call, mod: ModuleInfo) -> bool:
    """Return True only when *call* provably resolves to `asyncio.gather`."""
    func = call.func
    if isinstance(func, ast.Name):
        return mod.imports.get(func.id) in _ASYNCIO_GATHER_TARGETS
    if isinstance(func, ast.Attribute):
        raw = expr_to_dotted(func)
        if not raw:
            return False
        parts = raw.split(".")
        head = parts[0]
        if head in mod.imports:
            raw = ".".join([mod.imports[head], *parts[1:]])
        return raw in _ASYNCIO_GATHER_TARGETS
    return False


def _resolve_coro_info(
    elt: ast.AST,
    mod: ModuleInfo,
    index: ProjectIndex | None,
) -> FunctionInfo | None:
    call: ast.Call | None = None
    if isinstance(elt, ast.Call):
        call = elt
    elif isinstance(elt, ast.Await) and isinstance(elt.value, ast.Call):
        call = elt.value
    if call is None or index is None:
        return None
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    if not isinstance(name, str):
        return None
    candidates = [name]
    if isinstance(func, ast.Name) and func.id in mod.imports:
        candidates.insert(0, mod.imports[func.id])
    for cand in candidates:
        for fn in index.functions.values():
            name_matches = fn.name == name or fn.qualname.endswith("." + name)
            cand_matches = cand == name or fn.qualname.endswith(cand.split(".")[-1])
            if name_matches and cand_matches:
                return fn
    return None


# ---------------------------------------------------------------------------
# AV023: unbounded concurrency fan-out
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _GatherCandidate:
    call: ast.Call
    expr: str
    dynamic: bool


def _collect_created_task_vars(func_node: ast.AST, mod: ModuleInfo) -> dict[str, ast.Call]:
    factory_names = _import_aliases(mod, frozenset(_TASK_FACTORIES))
    created: dict[str, ast.Call] = {}
    for node in _scope_nodes(func_node):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) and node.targets else None
            if isinstance(node, ast.AnnAssign):
                target = node.target
            value = node.value
            if isinstance(target, ast.Name) and isinstance(value, ast.Call):
                name = (
                    value.func.attr
                    if isinstance(value.func, ast.Attribute)
                    else getattr(value.func, "id", "")
                )
                if name in factory_names:
                    created[target.id] = value
    return created


def _appended_in_dynamic_loop(func_node: ast.AST, var_name: str) -> bool:
    for node in _scope_nodes(func_node):
        if not isinstance(node, (ast.For, ast.AsyncFor)):
            continue
        if _is_constant_iterable(node.iter):
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in {"append", "add", "extend", "insert"}
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == var_name
            ):
                return True
    return False


def _is_cleanup_gather(func_node: ast.AST, call: ast.Call, var_name: str) -> bool:
    if not any(kw.arg == "return_exceptions" for kw in call.keywords):
        return False
    for node in _scope_nodes(func_node):
        if isinstance(node, (ast.For, ast.AsyncFor)) and isinstance(node.iter, ast.Name):
            if node.iter.id != var_name:
                continue
            if any(
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "cancel"
                for sub in ast.walk(node)
            ):
                return True
    return False


def _collect_av023_raw(
    func_node: ast.AsyncFunctionDef,
    fn: FunctionInfo,
    mod: ModuleInfo,
    index: ProjectIndex | None,
) -> list[RawIntraDiagnostic]:
    if not any(
        isinstance(n, ast.Call) and _is_asyncio_gather(n, mod) for n in _scope_nodes(func_node)
    ):
        return []

    has_local_limiter = _has_limiter_in_scope(func_node)
    created_tasks = _collect_created_task_vars(func_node, mod)
    out: list[RawIntraDiagnostic] = []

    for node in _scope_nodes(func_node):
        if not isinstance(node, ast.Call):
            continue
        if not _is_asyncio_gather(node, mod) or not node.args:
            continue
        if len(node.args) > 1 and not any(isinstance(a, ast.Starred) for a in node.args):
            # ``gather(a(), b(), c())`` positional calls are bounded by the call site.
            continue

        dynamic = False
        target_coro: FunctionInfo | None = None
        spread_var: str | None = None
        first = node.args[0]
        comp: ast.AST | None = None
        if isinstance(first, ast.Starred):
            inner = first.value
            if isinstance(inner, ast.Name):
                spread_var = inner.id
                dynamic = spread_var in created_tasks or _appended_in_dynamic_loop(
                    func_node, spread_var
                )
                if dynamic and _is_cleanup_gather(func_node, node, spread_var):
                    continue
            elif isinstance(inner, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                comp = inner
        elif isinstance(first, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
            comp = first
        elif isinstance(first, ast.List) and not _is_constant_iterable(first):
            dynamic = True

        if comp is not None:
            dynamic = not _is_constant_iterable(_comp_iter(comp))
            if isinstance(comp, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                target_coro = _resolve_coro_info(comp.elt, mod, index)

        if not dynamic:
            continue
        if has_local_limiter or fn.has_async_limiter:
            continue
        if target_coro is not None and target_coro.has_async_limiter:
            continue

        expr = extract_snippet(mod.lines, node, "asyncio.gather(...)").splitlines()[0]
        out.append(
            RawIntraDiagnostic(
                rule_id="AV023",
                line=node.lineno,
                col=node.col_offset + 1,
                end_line=getattr(node, "end_lineno", None),
                end_col=getattr(node, "end_col_offset", None),
                message=(
                    "Unbounded concurrency fan-out: `asyncio.gather` starts one coroutine "
                    "per dynamic element with no semaphore or capacity limiter"
                ),
                symbol=spread_var or "gather",
                suggestion=(
                    "Wrap the coroutine in an `asyncio.Semaphore` (or "
                    "`anyio.CapacityLimiter`) guard, or process the input in fixed-size chunks."
                ),
                expression=expr,
                enclosing_qualname=fn.qualname,
            )
        )
    return out


# ---------------------------------------------------------------------------
# AV025: cancelled task not awaited
# ---------------------------------------------------------------------------


def _is_task_annotation(annotation: ast.AST) -> bool:
    for sub in ast.walk(annotation):
        name = sub.attr if isinstance(sub, ast.Attribute) else getattr(sub, "id", "")
        if name == "Task":
            return True
    return False


def _declared_task_names(
    func_node: ast.AsyncFunctionDef,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(tasks, containers)` for names whose annotation mentions `Task`."""
    args = func_node.args
    declared = [
        (arg.arg, arg.annotation) for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
    ]
    for node in _scope_nodes(func_node):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            declared.append((node.target.id, node.annotation))
    tasks: set[str] = set()
    containers: set[str] = set()
    for name, annotation in declared:
        if annotation is None or not _is_task_annotation(annotation):
            continue
        (containers if is_container_annotation(annotation) else tasks).add(name)
    return frozenset(tasks - containers), frozenset(containers)


def _collect_av025_raw(
    func_node: ast.AsyncFunctionDef,
    fn: FunctionInfo,
    mod: ModuleInfo,
    index: ProjectIndex | None,
) -> list[RawIntraDiagnostic]:
    if not any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "cancel"
        for n in _scope_nodes(func_node)
    ):
        return []
    factory_names = _import_aliases(mod, frozenset(_TASK_FACTORIES))
    has_task_group = "TaskGroup" in (mod.source or "")

    def _is_task_factory(call: ast.Call) -> bool:
        func = call.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return name in factory_names or (name == "create_task" and has_task_group)

    declared_tasks, declared_containers = _declared_task_names(func_node)
    settlement = CancelSettlement(
        fn,
        func_node,
        mod,
        index,
        declared_tasks=declared_tasks,
        declared_containers=declared_containers,
        is_task_factory=_is_task_factory,
        load_ast=_ensure_tree,
    )
    out: list[RawIntraDiagnostic] = []
    for cancelled in settlement.unsettled():
        node, name = cancelled.call, cancelled.name
        reason = (
            "a path to the function exit never awaits or returns the task"
            if cancelled.settled_elsewhere
            else "the task is never awaited or returned before the function exits"
        )
        expr = extract_snippet(mod.lines, node, f"{name}.cancel()").splitlines()[0]
        out.append(
            RawIntraDiagnostic(
                rule_id="AV025",
                line=node.lineno,
                col=node.col_offset + 1,
                end_line=getattr(node, "end_lineno", None),
                end_col=getattr(node, "end_col_offset", None),
                message=(f"`{name}.cancel()` requests cancellation but {reason}"),
                symbol=name,
                suggestion=(
                    f"Avoid `Task exception was never retrieved` by awaiting `{name}` "
                    "(optionally inside `try/except asyncio.CancelledError`) or returning it."
                ),
                expression=expr,
                enclosing_qualname=fn.qualname,
            )
        )
    return out


# ---------------------------------------------------------------------------
# AV024: AB-BA async lock-order inversion
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _LockEdge:
    outer: str
    inner: str
    holder: str
    holder_qualname: str
    line: int
    col: int
    end_line: int | None
    end_col: int | None
    expression: str


@dataclass(slots=True)
class _LockScanContext:
    index: ProjectIndex | None
    mod: ModuleInfo
    depth_limit: int
    edges: list[_LockEdge] = field(default_factory=list)
    local_locks: dict[str, str] = field(default_factory=dict)


def _lock_like_name(name: str) -> bool:
    lowered = name.lower()
    if any(x in lowered for x in ("semaphore", "condition", "event", "limiter")):
        return False
    return "lock" in lowered or "mutex" in lowered


def _types_are_locks(types: Sequence[str]) -> bool:
    for typ in types:
        if any(x in typ for x in _EXCLUDED_LOCK_TYPES):
            return False
        if not any(typ.endswith(t) or f".{t}" in typ for t in _LOCK_TYPES):
            continue
        return True
    return False


def _class_attr_types(
    class_qualname: str | None, attr: str, mod: ModuleInfo, index: ProjectIndex | None
) -> tuple[str, ...]:
    if not class_qualname:
        return ()
    seen: set[str] = set()
    queue = [class_qualname]
    while queue:
        cq = queue.pop(0)
        if cq in seen:
            continue
        seen.add(cq)
        cls: ClassInfo | None = mod.classes.get(cq)
        if cls is None and index is not None:
            cls = index.classes.get(cq)
        if cls is None:
            continue
        if attr in cls.attr_type_union:
            return cls.attr_type_union[attr]
        if attr in cls.attr_types:
            return (cls.attr_types[attr],)
        queue.extend(cls.bases)
    return ()


def _lock_key_for_expr(expr: ast.AST, ctx: _LockScanContext, fn: FunctionInfo) -> str | None:
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name) and expr.value.id == "self":
            attr = expr.attr
            if _lock_like_name(attr):
                return f"self.{attr}"
            types = _class_attr_types(fn.class_qualname, attr, ctx.mod, ctx.index)
            if _types_are_locks(types):
                return f"self.{attr}"
        return None
    if isinstance(expr, ast.Name):
        if expr.id in ctx.local_locks:
            return ctx.local_locks[expr.id]
        if _lock_like_name(expr.id):
            return expr.id
    return None


def _record_local_lock(node: ast.stmt, ctx: _LockScanContext, fn: FunctionInfo) -> None:
    target: ast.AST
    value: ast.expr | None
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target, value = node.targets[0], node.value
    elif isinstance(node, ast.AnnAssign):
        target, value = node.target, node.value
    else:
        return
    if not isinstance(target, ast.Name) or not isinstance(value, ast.Call):
        return
    func = value.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    if any(x in name for x in _EXCLUDED_LOCK_TYPES):
        return
    if name in _LOCK_TYPES:
        key = _lock_key_for_expr(target, ctx, fn) or target.id
        ctx.local_locks[target.id] = key


def _resolve_self_method(
    fn: FunctionInfo, method: str, index: ProjectIndex | None, mod: ModuleInfo
) -> FunctionInfo | None:
    if fn.class_qualname is None or index is None:
        return None
    cls = index.classes.get(fn.class_qualname) or mod.classes.get(fn.class_qualname)
    seen: set[str] = set()
    queue: list[ClassInfo] = []
    if cls is not None:
        queue.append(cls)
    while queue:
        cur = queue.pop(0)
        if cur.qualname in seen:
            continue
        seen.add(cur.qualname)
        qual = cur.methods.get(method)
        target = index.functions.get(qual) if qual else None
        if target is not None:
            return target
        for base in cur.bases:
            base_cls = index.classes.get(base)
            if base_cls is not None:
                queue.append(base_cls)
    return None


def _scan_stmts(
    stmts: Sequence[ast.stmt],
    held: tuple[str, ...],
    ctx: _LockScanContext,
    fn: FunctionInfo,
    depth: int,
    visited: frozenset[str],
) -> None:
    for stmt in stmts:
        _scan_stmt(stmt, held, ctx, fn, depth, visited)


def _scan_stmt(
    node: ast.stmt,
    held: tuple[str, ...],
    ctx: _LockScanContext,
    fn: FunctionInfo,
    depth: int,
    visited: frozenset[str],
) -> None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, ast.AsyncWith):
        cur = held
        for item in node.items:
            _scan_expr_calls(item.context_expr, cur, ctx, fn, depth, visited)
            key = _lock_key_for_expr(item.context_expr, ctx, fn)
            if key is not None and key not in cur:
                _add_edges(cur, key, item.context_expr, ctx, fn)
                cur = (*cur, key)
        _scan_stmts(node.body, cur, ctx, fn, depth, visited)
        return
    if isinstance(node, ast.With):
        context = node.items[0].context_expr if node.items else node
        _scan_expr_calls(context, held, ctx, fn, depth, visited)
        _scan_stmts(node.body, held, ctx, fn, depth, visited)
        return
    if isinstance(node, (ast.Await, ast.Expr)):
        _scan_expr_calls(node, held, ctx, fn, depth, visited)
        return
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        iter_node = node.iter if isinstance(node, (ast.For, ast.AsyncFor)) else node.test
        _scan_expr_calls(iter_node, held, ctx, fn, depth, visited)
        _scan_stmts(node.body, held, ctx, fn, depth, visited)
        _scan_stmts(node.orelse, held, ctx, fn, depth, visited)
        return
    if isinstance(node, ast.If):
        _scan_expr_calls(node.test, held, ctx, fn, depth, visited)
        _scan_stmts(node.body, held, ctx, fn, depth, visited)
        _scan_stmts(node.orelse, held, ctx, fn, depth, visited)
        return
    if isinstance(node, (ast.Try, ast.TryStar)):
        _scan_stmts(node.body, held, ctx, fn, depth, visited)
        for handler in node.handlers:
            _scan_stmts(handler.body, held, ctx, fn, depth, visited)
        _scan_stmts(node.orelse, held, ctx, fn, depth, visited)
        _scan_stmts(node.finalbody, held, ctx, fn, depth, visited)
        return
    _record_local_lock(node, ctx, fn)
    _scan_expr_calls(node, held, ctx, fn, depth, visited)


def _add_edges(
    held: tuple[str, ...],
    key: str,
    node: ast.AST,
    ctx: _LockScanContext,
    fn: FunctionInfo,
) -> None:
    if not held:
        return
    lineno = getattr(node, "lineno", fn.line)
    col = getattr(node, "col_offset", 0) + 1
    expr = extract_snippet(ctx.mod.lines, node, f"acquire {key}").splitlines()[0]
    for outer in held:
        if outer == key:
            continue
        ctx.edges.append(
            _LockEdge(
                outer=outer,
                inner=key,
                holder=fn.name,
                holder_qualname=fn.qualname,
                line=lineno,
                col=col,
                end_line=getattr(node, "end_lineno", None),
                end_col=getattr(node, "end_col_offset", None),
                expression=expr,
            )
        )


def _scan_expr_calls(
    node: ast.AST,
    held: tuple[str, ...],
    ctx: _LockScanContext,
    fn: FunctionInfo,
    depth: int,
    visited: frozenset[str],
) -> None:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr == "acquire":
                key = _lock_key_for_expr(sub.func.value, ctx, fn)
                if key is not None and key not in held:
                    _add_edges(held, key, sub, ctx, fn)
            elif sub.func.attr in {"__aenter__", "__enter__"}:
                continue
        if not isinstance(sub, ast.Await) or not isinstance(sub.value, ast.Call):
            continue
        call = sub.value
        if not (isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name)):
            continue
        if call.func.value.id != "self" or call.func.attr == "acquire":
            continue
        if depth >= ctx.depth_limit or not held:
            continue
        target = _resolve_self_method(fn, call.func.attr, ctx.index, ctx.mod)
        if target is None or target.node is None or not target.is_async:
            continue
        if target.qualname in visited:
            continue
        target_mod = ctx.index.modules[target.module_name] if ctx.index else ctx.mod
        sub_ctx = _LockScanContext(
            index=ctx.index,
            mod=target_mod,
            depth_limit=ctx.depth_limit,
            local_locks={},
        )
        _scan_stmts(
            target.node.body,
            held,
            sub_ctx,
            target,
            depth + 1,
            visited | {target.qualname},
        )
        ctx.edges.extend(sub_ctx.edges)


def _canonical_cycle(nodes: Sequence[str]) -> tuple[str, ...]:
    seq = list(nodes)
    rotations = [tuple(seq[i:] + seq[:i]) for i in range(len(seq))]
    reversed_seq = list(reversed(seq))
    rotations.extend(tuple(reversed_seq[i:] + reversed_seq[:i]) for i in range(len(seq)))
    return min(rotations)


def _find_cycle_edges(edges: list[_LockEdge]) -> list[tuple[tuple[str, ...], list[_LockEdge]]]:
    adjacency: dict[str, dict[str, _LockEdge]] = defaultdict(dict)
    for edge in edges:
        adjacency[edge.outer].setdefault(edge.inner, edge)

    found: dict[tuple[str, ...], list[_LockEdge]] = {}
    nodes = sorted({e.outer for e in edges} | {e.inner for e in edges})
    for start in nodes:
        stack: list[tuple[str, list[str], list[_LockEdge]]] = [(start, [start], [])]
        while stack:
            cur, path, path_edges = stack.pop()
            for nxt, edge in adjacency.get(cur, {}).items():
                if nxt == start and path_edges:
                    key = _canonical_cycle(path)
                    found.setdefault(key, [*path_edges, edge])
                    continue
                if nxt in path or nxt < start:
                    continue
                stack.append((nxt, [*path, nxt], [*path_edges, edge]))
    return [(key, edge_list) for key, edge_list in sorted(found.items())]


def evaluate_av024(
    index: ProjectIndex,
    config: AsyncVetConfig | None = None,
    *,
    target_rel_paths: set[str] | None = None,
    max_depth: int = DEFAULT_AV024_MAX_DEPTH,
    suppression_hits: list[tuple[str, int, str]] | None = None,
) -> list[Diagnostic]:
    """Build per-scope async lock-order graphs and report every AB-BA cycle."""
    spec = _V070_RULE_MAP["AV024"]
    by_scope: dict[str, list[_LockEdge]] = defaultdict(list)
    fn_cache: dict[str, FunctionInfo] = {}
    lock_modules: set[str] = set()

    for fn in index.functions.values():
        if not fn.is_async or not isinstance(fn.node, ast.AsyncFunctionDef):
            continue
        if target_rel_paths is not None and fn.rel_posix not in target_rel_paths:
            continue
        mod = index.modules.get(fn.module_name)
        if mod is None:
            continue
        if mod.module_name not in lock_modules:
            source = _load_source(mod)
            if "async with" not in source and ".acquire(" not in source:
                continue
            if not _ensure_tree(mod):
                continue
            lock_modules.add(mod.module_name)
        if config is not None and not config.is_rule_enabled("AV024", mod.rel_posix):
            continue
        ctx = _LockScanContext(index=index, mod=mod, depth_limit=max_depth)
        _scan_stmts(fn.node.body, (), ctx, fn, 0, frozenset({fn.qualname}))
        if ctx.edges:
            scope = fn.class_qualname or mod.module_name
            by_scope[scope].extend(ctx.edges)
        fn_cache[fn.qualname] = fn

    diagnostics: list[Diagnostic] = []
    seen_pairs: set[tuple[str, str]] = set()
    for scope in sorted(by_scope):
        edges = by_scope[scope]
        for cycle, cycle_edges in _find_cycle_edges(edges):
            if len(set(cycle)) < 2:
                continue
            pair_key = (scope, "|".join(cycle))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            first = cycle_edges[0]
            holder = fn_cache.get(first.holder_qualname)
            mod = index.modules.get(holder.module_name) if holder else None
            if mod is None:
                continue
            suppressed_line = next(
                (
                    edge.line
                    for edge in cycle_edges
                    if mod.suppressions.is_suppressed(edge.line, "AV024")
                ),
                None,
            )
            if suppressed_line is not None:
                if suppression_hits is not None:
                    suppression_hits.append((mod.rel_posix, suppressed_line, "AV024"))
                continue
            chain_desc = "; ".join(
                f"`{e.holder}` holds `{e.outer}` -> acquires `{e.inner}`" for e in cycle_edges
            )
            lock_text = " <-> ".join(f"`{name}`" for name in cycle)
            suggestion = (
                "Acquire the locks in one canonical global order (for example by sorting "
                "lock identities) or use a single coarse-grained lock."
            )
            symbol = f"{cycle[0]}|{cycle[0] if len(cycle) == 1 else cycle[-1]}"
            expression = chain_desc
            fingerprint = compute_fingerprint(
                mod.rel_posix, "AV024", symbol, expression, enclosing_qualname=first.holder_qualname
            )
            diagnostics.append(
                Diagnostic(
                    rule_id=spec.id,
                    rule_name=spec.name,
                    message=(
                        f"Async lock-order inversion (AB-BA deadlock) between {lock_text}: "
                        f"{chain_desc}"
                    ),
                    severity=spec.severity,
                    category=spec.category,
                    location=Location(
                        file=mod.file,
                        line=first.line,
                        col=first.col,
                        end_line=first.end_line,
                        end_col=first.end_col,
                    ),
                    symbol=symbol,
                    suggestion=suggestion,
                    fingerprint=fingerprint,
                    enclosing_qualname=first.holder_qualname,
                )
            )
    diagnostics.sort(key=lambda d: d.sort_key())
    return diagnostics


# ---------------------------------------------------------------------------
# Public evaluation APIs
# ---------------------------------------------------------------------------


def _raw_to_diagnostics(
    raw_items: Sequence[RawIntraDiagnostic],
    mod: ModuleInfo,
    rel_path: str,
    config: AsyncVetConfig | None = None,
) -> list[Diagnostic]:
    rel_posix = rel_path.replace("\\", "/") if rel_path else mod.rel_posix
    out: list[Diagnostic] = []
    for raw in raw_items:
        if config is not None and not config.is_rule_enabled(raw.rule_id, rel_posix):
            continue
        if mod.suppressions.is_suppressed(raw.line, raw.rule_id):
            continue
        spec = _V070_RULE_MAP[raw.rule_id]
        out.append(
            Diagnostic(
                rule_id=spec.id,
                rule_name=spec.name,
                message=raw.message,
                severity=spec.severity,
                category=spec.category,
                location=Location(
                    file=mod.file,
                    line=raw.line,
                    col=raw.col,
                    end_line=raw.end_line,
                    end_col=raw.end_col,
                ),
                symbol=raw.symbol,
                suggestion=raw.suggestion,
                fingerprint=compute_fingerprint(
                    rel_posix,
                    raw.rule_id,
                    raw.symbol,
                    raw.expression,
                    enclosing_qualname=raw.enclosing_qualname,
                ),
                enclosing_qualname=raw.enclosing_qualname,
            )
        )
    out.sort(key=lambda d: d.sort_key())
    return out


def collect_v070_raw_diagnostics(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    func_info: FunctionInfo,
    cfg: ControlFlowGraph | None,
    module_index: ModuleInfo,
    project_index: ProjectIndex | None,
    rel_path: str,
    *,
    hints: tuple[bool, bool, bool] | None = None,
    config: AsyncVetConfig | None = None,
) -> list[Diagnostic]:
    """Collect `AV023` and `AV025` diagnostics for one function."""
    _ = cfg
    if not isinstance(func_node, ast.AsyncFunctionDef):
        return []
    may023, _may024, may025 = (
        hints if hints is not None else has_v070_rule_hints(func_node, mod=module_index)
    )
    raw: list[RawIntraDiagnostic] = []
    if may023:
        raw.extend(_collect_av023_raw(func_node, func_info, module_index, project_index))
    if may025:
        raw.extend(_collect_av025_raw(func_node, func_info, module_index, project_index))
    raw.sort(key=lambda r: (r.line, r.col, r.rule_id))
    return _raw_to_diagnostics(raw, module_index, rel_path, config=config)


def evaluate_v070(
    index: ProjectIndex,
    config: AsyncVetConfig | None = None,
    *,
    target_rel_paths: set[str] | None = None,
    av024_max_depth: int = DEFAULT_AV024_MAX_DEPTH,
    suppression_hits: list[tuple[str, int, str]] | None = None,
) -> list[Diagnostic]:
    """Evaluate `AV023`, `AV024` and `AV025` across *index* with lazy pre-checks."""
    diagnostics: list[Diagnostic] = []
    for mod in index.modules.values():
        if target_rel_paths is not None and mod.rel_posix not in target_rel_paths:
            continue
        may023, _may024, may025 = module_may_have_v070_hits(mod)
        if not (may023 or may025):
            continue
        if config is not None and not (
            config.is_rule_enabled("AV023", mod.rel_posix)
            or config.is_rule_enabled("AV025", mod.rel_posix)
        ):
            continue
        if not _ensure_tree(mod):
            continue
        for fn in mod.functions:
            node = fn.node
            if not fn.is_async or not isinstance(node, ast.AsyncFunctionDef):
                continue
            diagnostics.extend(
                collect_v070_raw_diagnostics(
                    node,
                    fn,
                    None,
                    mod,
                    index,
                    mod.rel_posix,
                    config=config,
                )
            )

    if config is None or config.is_rule_enabled("AV024", ""):
        diagnostics.extend(
            evaluate_av024(
                index,
                config,
                target_rel_paths=target_rel_paths,
                max_depth=av024_max_depth,
                suppression_hits=suppression_hits,
            )
        )
    diagnostics.sort(key=lambda d: d.sort_key())
    return diagnostics


def _module_path(mod: ModuleInfo) -> Path:
    return mod.file
