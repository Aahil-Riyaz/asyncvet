"""Proof that tasks spawned in a loop are bounded, for `AV014`.

A spawn is bounded when either holds:

* the spawned coroutine, or the loop before the spawn, acquires a shared limiter;
* every control-flow path from the spawn back to itself settles the task, or checks the size of
  the collection that holds it.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from asyncvet.callgraph import resolve_project_callees
from asyncvet.cfg import ControlFlowGraph, build_cfg
from asyncvet.indexer import (
    CallSite,
    FunctionInfo,
    ModuleInfo,
    ProjectIndex,
    _is_async_limiter_name,
    expr_to_dotted,
)

_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_ADD_METHODS = frozenset({"add", "append", "appendleft", "extend", "insert", "update"})
_POP_METHODS = frozenset({"pop", "popleft"})
_COPY_CALLS = frozenset({"dict", "frozenset", "list", "reversed", "set", "sorted", "tuple"})
_MAX_CALL_DEPTH = 4
# Separate aliases in independent branches multiply. The search gives up, and treats the spawn as
# bounded, when one event is reached with more sets of names than this.
_MAX_ALTERNATIVES = 64

_Loop = ast.For | ast.AsyncFor
_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Position = tuple[int, int]
_Edges = tuple[bool, bool]
# Marks a loop counter among the held names: incremented, or checked against a limit. A path that
# does both between two spawns is bounded, in either order.
_COUNTED = "+"
_CHECKED = "?"
# Marks a local name whose true or false value proves the held tasks bounded.
_IF_TRUE = "true:"
_IF_FALSE = "false:"


def _own_nodes(*roots: ast.AST | None) -> Iterator[ast.AST]:
    """Yield *roots* and their descendants without entering nested scopes."""
    stack = [root for root in roots if root is not None]
    while stack:
        node = stack.pop()
        if isinstance(node, _NESTED_SCOPES):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _event_roots(kind: str, node: ast.AST) -> tuple[ast.AST, ...]:
    """Return the expressions that a CFG event evaluates."""
    if kind == "loop_head":
        if isinstance(node, (ast.For, ast.AsyncFor)):
            return (node.iter,)
        return (node.test,) if isinstance(node, ast.While) else ()
    if kind == "with_enter" and isinstance(node, (ast.With, ast.AsyncWith)):
        return tuple(item.context_expr for item in node.items)
    if kind in {"stmt", "if_test", "match_subject", "match_guard"}:
        return (node,)
    return ()


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _is_none(node: ast.AST | None) -> bool:
    return node is None or (isinstance(node, ast.Constant) and node.value is None)


def _targets(node: ast.AST) -> list[ast.expr]:
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor)):
        return [node.target]
    return []


def _target_keys(target: ast.expr) -> set[str]:
    if isinstance(target, (ast.Tuple, ast.List)):
        return {key for elt in target.elts for key in _target_keys(elt)}
    if isinstance(target, (ast.Starred, ast.Subscript)):
        return _target_keys(target.value)
    key = expr_to_dotted(target)
    return {key} if key else set()


def _held_in(expr: ast.AST, held: frozenset[str]) -> bool:
    """Return whether *expr* evaluates to, or contains, a task or collection in *held*."""
    if isinstance(expr, (ast.Name, ast.Attribute)):
        return expr_to_dotted(expr) in held
    if isinstance(expr, (ast.List, ast.Set, ast.Tuple)):
        return any(_held_in(elt, held) for elt in expr.elts)
    if isinstance(expr, (ast.Starred, ast.NamedExpr)):
        return _held_in(expr.value, held)
    if isinstance(expr, ast.BinOp):
        return _held_in(expr.left, held) or _held_in(expr.right, held)
    if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        return _held_in(expr.generators[0].iter, held)
    if isinstance(expr, ast.Await):
        # `done, pending = await asyncio.wait(tasks, timeout=...)`
        call = expr.value
        return (
            isinstance(call, ast.Call)
            and (expr_to_dotted(call.func) or "").rpartition(".")[2] == "wait"
            and any(_held_in(arg, held) for arg in call.args)
        )
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            return expr.func.attr in {"values", "copy", *_POP_METHODS} and _held_in(
                expr.func.value, held
            )
        if isinstance(expr.func, ast.Name) and expr.func.id in _COPY_CALLS:
            return any(_held_in(arg, held) for arg in expr.args)
    return False


def is_fixed_size_iter(iterable: ast.expr, fn_node: ast.AST, mod: ModuleInfo) -> bool:
    """Return whether *iterable* is a fixed-size slice, or a name bound only to such batches."""
    if isinstance(iterable, ast.Subscript) and isinstance(iterable.slice, ast.Slice):
        lower, upper = iterable.slice.lower, iterable.slice.upper
        if isinstance(upper, ast.Constant):
            return isinstance(upper.value, int) and upper.value >= 0
        if lower is None or not isinstance(upper, ast.BinOp) or not isinstance(upper.op, ast.Add):
            return False
        sides = {ast.dump(upper.left): upper.right, ast.dump(upper.right): upper.left}
        size = sides.get(ast.dump(lower))
        return isinstance(size, (ast.Constant, ast.Name, ast.Attribute))
    if not isinstance(iterable, ast.Name):
        return False
    name = iterable.id
    nodes = list(_own_nodes(*getattr(fn_node, "body", ())))
    binders = [node for node in nodes if any(name in _target_keys(t) for t in _targets(node))]
    params = {arg.arg for arg in ast.walk(fn_node) if isinstance(arg, ast.arg)}
    stores = [
        node
        for node in nodes
        if isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load)
    ]
    if (
        not binders
        or len(stores) != len(binders)
        or name in params
        or any(_adds_to(node, name) for node in nodes)
    ):
        return False
    return all(_binds_batch(node, fn_node, mod) for node in binders)


def _adds_to(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _ADD_METHODS
        and expr_to_dotted(node.func.value) == name
    )


def _binds_batch(node: ast.AST, fn_node: ast.AST, mod: ModuleInfo) -> bool:
    """Return whether the statement *node* binds its target to a batch of fixed size."""
    if not all(isinstance(target, ast.Name) for target in _targets(node)):
        return False
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return (
            isinstance(node.iter, ast.Call)
            and _resolve(expr_to_dotted(node.iter.func), mod) == "itertools.batched"
        )
    return (
        isinstance(node, (ast.Assign, ast.AnnAssign))
        and isinstance(node.value, ast.Subscript)
        and is_fixed_size_iter(node.value, fn_node, mod)
    )


def _resolve(dotted: str | None, mod: ModuleInfo) -> str:
    if not dotted:
        return ""
    head, _, tail = dotted.partition(".")
    base = mod.imports.get(head, head)
    return f"{base}.{tail}" if tail else base


def _asyncio_name(call: ast.Call, mod: ModuleInfo) -> str:
    return _resolve(expr_to_dotted(call.func), mod).replace("asyncio.tasks.", "asyncio.")


def _creates_limiter(value: ast.expr, mod: ModuleInfo) -> bool:
    if isinstance(value, ast.IfExp):
        return _creates_limiter(value.body, mod) or _creates_limiter(value.orelse, mod)
    if isinstance(value, ast.BoolOp):
        return any(_creates_limiter(item, mod) for item in value.values)
    return isinstance(value, ast.Call) and _is_async_limiter_name(
        expr_to_dotted(value.func) or "", mod.imports
    )


class _Scope:
    """One function together with the limiters passed to its parameters."""

    def __init__(
        self,
        fn: FunctionInfo,
        mod: ModuleInfo,
        limited_params: Mapping[str, bool] | None = None,
    ) -> None:
        self.fn = fn
        self.mod = mod
        self.limited_params = limited_params or {}
        node = fn.node
        self.nodes: list[ast.AST] = list(_own_nodes(*node.body)) if node is not None else []


@dataclass(slots=True)
class _Event:
    """One CFG event with the names that it mentions."""

    kind: str
    node: ast.AST
    names: frozenset[str]
    has_call: bool


@dataclass(slots=True)
class _LoopInfo:
    """Facts about one loop that every spawn inside it shares."""

    nodes: list[ast.AST]
    inside: set[int]
    fresh: set[str]
    acquires: set[str]
    counters: frozenset[str]
    # Names that make an event relevant even when it mentions no held name.
    relevant: frozenset[str]
    shrinks: dict[str, bool] = field(default_factory=dict)
    # The outcome of an event for one set of held names, when the event has no spawn in question.
    effects: dict[tuple[ast.AST, frozenset[str]], tuple[bool, frozenset[str], _Edges]] = field(
        default_factory=dict
    )


class LoopFanoutProver:
    """Decide whether spawns inside the loops of one function are bounded."""

    def __init__(
        self,
        fn: FunctionInfo,
        mod: ModuleInfo,
        index: ProjectIndex,
        load_ast: Callable[[ModuleInfo], bool],
    ) -> None:
        self.index = index
        self.load_ast = load_ast
        self.scope = _Scope(fn, mod)
        self._cfg: ControlFlowGraph | None = None
        self._events: dict[int, list[_Event]] = {}
        self._call_positions: dict[ast.AST, list[_Position]] = {}
        self._loops: dict[ast.AST, _LoopInfo] = {}
        self._limiters_in: dict[ast.AST, set[str]] = {}
        self._assigned: dict[str, list[ast.expr | None]] | None = None
        self._call_sites: dict[str, dict[tuple[int, int], list[CallSite]]] = {}

    # -- Limiters -------------------------------------------------------------------------

    def _enclosing(self, fn: FunctionInfo) -> FunctionInfo | None:
        parent, separator, _ = fn.qualname.rpartition(".<locals>.")
        return self.index.functions.get(parent) if separator else None

    def _types(self, expr: ast.AST, scope: _Scope) -> tuple[str, ...]:
        """Return the types that the index knows for *expr*."""
        if isinstance(expr, ast.Name):
            fn: FunctionInfo | None = scope.fn
            while fn is not None:
                if expr.id in fn.local_type_union:
                    return fn.local_type_union[expr.id]
                if expr.id in fn.local_types:
                    return (fn.local_types[expr.id],)
                if expr.id in {"self", "cls"} and fn.class_qualname:
                    return (fn.class_qualname,)
                if expr.id in (*fn.param_names, *fn.kwonly_param_names):
                    return ()
                fn = self._enclosing(fn)
            if expr.id in scope.mod.module_var_types:
                return (scope.mod.module_var_types[expr.id],)
        elif isinstance(expr, ast.Attribute):
            for owner in self._types(expr.value, scope):
                found = self._attribute_types(owner, expr.attr)
                if found:
                    return found
        elif isinstance(expr, ast.Subscript):
            return self._element_types(expr.value, scope)
        owner_name, _, name = _resolve(expr_to_dotted(expr), scope.mod).rpartition(".")
        module = self.index.modules.get(owner_name)
        if module is not None and name in module.module_var_types:
            return (module.module_var_types[name],)
        return ()

    def _attribute_types(self, class_name: str, attr: str) -> tuple[str, ...]:
        queue, seen = [class_name], set[str]()
        while queue:
            name = queue.pop(0)
            info = self.index.classes.get(name)
            if info is None or name in seen:
                continue
            seen.add(name)
            if attr in info.attr_type_union:
                return info.attr_type_union[attr]
            if attr in info.attr_types:
                return (info.attr_types[attr],)
            queue.extend(info.bases)
        return ()

    def _element_types(self, expr: ast.AST, scope: _Scope) -> tuple[str, ...]:
        if isinstance(expr, ast.Name):
            return scope.fn.local_element_types.get(expr.id, ())
        if isinstance(expr, ast.Attribute):
            for owner in self._types(expr.value, scope):
                info = self.index.classes.get(owner)
                if info is not None and expr.attr in info.attr_element_types:
                    return info.attr_element_types[expr.attr]
        return ()

    def _assigned_limiter(self, expr: ast.AST, scope: _Scope) -> bool:
        """Find limiters that the index has no type for, such as `Semaphore(n) if n else None`."""
        if isinstance(expr, ast.Name):
            fn: FunctionInfo | None = scope.fn
            while fn is not None and fn.node is not None:
                args = fn.node.args
                for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
                    if arg.arg == expr.id:
                        return arg.annotation is not None and any(
                            _is_async_limiter_name(expr_to_dotted(node) or "", scope.mod.imports)
                            for node in ast.walk(arg.annotation)
                        )
                if expr.id in self._limiters_created_in(fn.node, scope.mod):
                    return True
                fn = self._enclosing(fn)
            tree = scope.mod.tree
            return tree is not None and expr.id in self._limiters_created_in(tree, scope.mod)
        if not isinstance(expr, ast.Attribute):
            return False
        for owner in self._types(expr.value, scope):
            info = self.index.classes.get(owner)
            for qualname in info.methods.values() if info is not None else ():
                method = self.index.functions.get(qualname)
                loaded = self._function_node(method) if method is not None else None
                if loaded is not None and f"self.{expr.attr}" in self._limiters_created_in(*loaded):
                    return True
        return False

    def _limiters_created_in(self, owner: _Function | ast.Module, mod: ModuleInfo) -> set[str]:
        if owner not in self._limiters_in:
            nodes = list(_own_nodes(*owner.body))
            self._limiters_in[owner] = self._created_limiters(nodes, mod)
        return self._limiters_in[owner]

    def _created_limiters(self, nodes: Sequence[ast.AST], mod: ModuleInfo) -> set[str]:
        return {
            key
            for node in nodes
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr))
            and node.value is not None
            and _creates_limiter(node.value, mod)
            for target in _targets(node)
            for key in _target_keys(target)
        }

    def _is_limiter(self, expr: ast.AST, scope: _Scope) -> bool:
        """Return whether *expr* is a limiter that outlives one call of *scope*."""
        key = expr_to_dotted(expr)
        if isinstance(expr, ast.Name) and expr.id in scope.limited_params:
            return scope.limited_params[expr.id]
        if scope is not self.scope and key in self._created_limiters(scope.nodes, scope.mod):
            return False
        types = self._types(expr, scope)
        if types:
            return any(_is_async_limiter_name(typ, {}) for typ in types)
        return self._assigned_limiter(expr, scope)

    def _resolve_function(self, expr: ast.AST, scope: _Scope) -> list[FunctionInfo]:
        dotted = expr_to_dotted(expr)
        if not dotted:
            return []
        if isinstance(expr, ast.Name):
            outer: FunctionInfo | None = scope.fn
            while outer is not None:
                nested = self.index.functions.get(f"{outer.qualname}.<locals>.{dotted}")
                if nested is not None:
                    return [nested]
                outer = self._enclosing(outer)
        elif isinstance(expr, ast.Attribute):
            queue, seen = list(self._types(expr.value, scope)), set[str]()
            while queue:
                name = queue.pop(0)
                info = self.index.classes.get(name)
                if info is None or name in seen:
                    continue
                seen.add(name)
                method = self.index.functions.get(info.methods.get(expr.attr, ""))
                if method is not None:
                    return [method]
                queue.extend(info.bases)
        for name in (_resolve(dotted, scope.mod), f"{scope.mod.module_name}.{dotted}"):
            found = self.index.functions.get(name)
            if found is not None:
                return [found]
        return []

    def _callees(self, call: ast.Call, scope: _Scope) -> list[FunctionInfo]:
        found = self._resolve_function(call.func, scope)
        if found:
            return found
        by_position = self._call_sites.get(scope.fn.qualname)
        if by_position is None:
            by_position = self._call_sites[scope.fn.qualname] = {}
            for cs in scope.fn.calls:
                by_position.setdefault((cs.line, cs.col), []).append(cs)
        sites = by_position.get((call.lineno, call.col_offset + 1), [])
        return [target for cs in sites for target in resolve_project_callees(cs, self.index)]

    def _function_node(self, fn: FunctionInfo) -> tuple[_Function, ModuleInfo] | None:
        mod = self.index.modules.get(fn.module_name)
        if mod is None or not self.load_ast(mod) or fn.node is None:
            return None
        return fn.node, mod

    def _bind(
        self, fn: FunctionInfo, node: _Function, args: Sequence[ast.expr], call: ast.Call
    ) -> dict[str, ast.expr]:
        names = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args)]
        if fn.class_qualname and names and names[0] in {"self", "cls"}:
            names = names[1:]
        bound = dict(zip(names, args, strict=False))
        bound.update({kw.arg: kw.value for kw in call.keywords if kw.arg})
        return bound

    def _call_is_limited(
        self,
        func: ast.expr,
        args: Sequence[ast.expr],
        call: ast.Call,
        scope: _Scope,
        fresh: set[str],
        seen: frozenset[str],
    ) -> bool:
        """Return whether calling *func* runs its work under a shared limiter."""

        def _shared(expr: ast.expr) -> bool:
            return expr_to_dotted(expr) not in fresh and self._is_limiter(expr, scope)

        callees = self._resolve_function(func, scope)
        if not callees and call.func is func:
            callees = self._callees(call, scope)
        if not callees:
            # Code outside the project that receives a limiter is assumed to use it.
            return any(_shared(arg) for arg in (*args, *(kw.value for kw in call.keywords)))
        for callee in callees:
            loaded = self._function_node(callee)
            if loaded is None or callee.qualname in seen or len(seen) >= _MAX_CALL_DEPTH:
                continue
            node, mod = loaded
            bound = self._bind(callee, node, args, call)
            limited_params = {name: _shared(value) for name, value in bound.items()}
            # Without a visible argument, fall back to the parameter annotation.
            limited_params = {
                name: limited
                for name, limited in limited_params.items()
                if limited or expr_to_dotted(bound[name]) in fresh
            }
            target = _Scope(callee, mod, limited_params)
            created_here = fresh & {
                key
                for item in target.nodes
                if isinstance(item, (ast.Name, ast.Attribute))
                and (key := expr_to_dotted(item))
                and callee.qualname.startswith(f"{scope.fn.qualname}.<locals>.")
            }
            if self._holds_limiter(node, target, created_here, seen | {callee.qualname}):
                return True
        return False

    def _holds_limiter(
        self, node: _Function, scope: _Scope, fresh: set[str], seen: frozenset[str]
    ) -> bool:
        def _shared(expr: ast.AST) -> bool:
            return expr_to_dotted(expr) not in fresh and self._is_limiter(expr, scope)

        if any(_shared(sub) for item in node.decorator_list for sub in ast.walk(item)):
            return True
        awaits: list[ast.Await] = []
        for sub in scope.nodes:
            if isinstance(sub, ast.AsyncWith):
                for pos, item in enumerate(sub.items):
                    if _shared(item.context_expr) and (
                        pos + 1 < len(sub.items)
                        or any(
                            isinstance(inner, (ast.Await, ast.AsyncFor, ast.AsyncWith))
                            for inner in _own_nodes(*sub.body)
                        )
                    ):
                        return True
            elif isinstance(sub, ast.Await):
                call = sub.value
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "acquire"
                    and _shared(call.func.value)
                ):
                    return True
                awaits.append(sub)
        return bool(awaits) and all(
            isinstance(sub.value, ast.Call)
            and self._call_is_limited(sub.value.func, sub.value.args, sub.value, scope, fresh, seen)
            for sub in awaits
        )

    def _target_is_limited(self, spawn: ast.Call, loop: _Loop) -> bool:
        if not spawn.args:
            return False
        fresh = self._loop_info(loop).fresh
        target: ast.expr = spawn.args[0]
        if isinstance(target, ast.Name):
            values = self._assigned_values(target.id)
            if len(values) == 1 and values[0] is not None:
                target = values[0]
        seen = frozenset({self.scope.fn.qualname})
        if isinstance(target, ast.Call):
            func, args = target.func, target.args
            if _resolve(expr_to_dotted(func), self.scope.mod) == "functools.partial" and args:
                func, args = args[0], args[1:]
            return self._call_is_limited(func, args, target, self.scope, fresh, seen)
        return self._call_is_limited(target, spawn.args[1:], spawn, self.scope, fresh, seen)

    def _assigned_values(self, name: str) -> list[ast.expr | None]:
        """Return the value of every assignment to *name* in the function."""
        if self._assigned is None:
            self._assigned = {}
            for node in self.scope.nodes:
                if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                    for key in {key for item in _targets(node) for key in _target_keys(item)}:
                        self._assigned.setdefault(key, []).append(node.value)
        return self._assigned.get(name, [])

    def _loop_info(self, loop: _Loop) -> _LoopInfo:
        if loop not in self._loops:
            nodes = list(_own_nodes(*loop.body))
            fresh = self._created_limiters(nodes, self.scope.mod)
            tested = {
                sub.id
                for node in nodes
                if isinstance(node, (ast.If, ast.While))
                for sub in _own_nodes(node.test)
                if isinstance(sub, ast.Name)
            }
            flags = {
                key: node.value
                for node in nodes
                if isinstance(node, (ast.Assign, ast.AnnAssign))
                for target in _targets(node)
                for key in _target_keys(target) & tested
            }
            tested |= {
                sub.id
                for value in flags.values()
                for sub in _own_nodes(value)
                if isinstance(sub, ast.Name)
            }
            counters = frozenset(tested & {key for node in nodes for key in _incremented(node)})
            acquires = self._loop_acquires(nodes, fresh)
            self._loops[loop] = _LoopInfo(
                nodes=nodes,
                inside={id(node) for stmt in loop.body for node in ast.walk(stmt)},
                fresh=fresh,
                acquires=acquires,
                counters=counters,
                relevant=counters
                | flags.keys()
                | _enumerate_index(loop)
                | {f"{key}.acquire".lstrip(".") for key in acquires},
            )
        return self._loops[loop]

    def _loop_acquires(self, nodes: Sequence[ast.AST], fresh: set[str]) -> set[str]:
        """Return limiters that a loop acquires and leaves for the task to release."""
        handlers = [node for node in nodes if isinstance(node, ast.ExceptHandler)]
        in_handler = {id(sub) for node in handlers for sub in _own_nodes(*node.body)}
        acquired: set[str] = set()
        released: set[str] = set()
        for node in nodes:
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            key = expr_to_dotted(node.func.value) or ""
            if node.func.attr == "acquire" and self._is_limiter(node.func.value, self.scope):
                acquired.add(key)
            elif node.func.attr == "release" and id(node) not in in_handler:
                released.add(key)
        return acquired - released - fresh

    # -- Draining -------------------------------------------------------------------------

    def _can_shrink(self, key: str, loop: _Loop) -> bool:
        """Return whether *loop* removes finished tasks from the collection *key*."""
        info = self._loop_info(loop)
        if key not in info.shrinks:
            info.shrinks[key] = self._shrinks(key, info.nodes)
        return info.shrinks[key]

    @staticmethod
    def _shrinks(key: str, nodes: Sequence[ast.AST]) -> bool:
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) or (
                isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Sub, ast.BitAnd))
            ):
                if any(key in _target_keys(target) for target in _targets(node)):
                    return True
            elif (
                isinstance(node, ast.Attribute)
                and node.attr in {"clear", "difference_update", "discard", "remove", *_POP_METHODS}
                and expr_to_dotted(node.value) == key
            ):
                return True
        return False

    def _await_settles(
        self,
        value: ast.expr,
        held: frozenset[str],
        spawn: ast.Call | None,
        loop: _Loop | None,
        scope: _Scope,
        seen: frozenset[str] = frozenset(),
    ) -> bool:
        """Return whether awaiting *value* waits for the held tasks."""
        if value is spawn or _held_in(value, held):
            return True
        if not isinstance(value, ast.Call):
            return False

        def _has_task(arg: ast.expr) -> bool:
            return _held_in(arg, held) or (
                spawn is not None and any(node is spawn for node in _own_nodes(arg))
            )

        name = _asyncio_name(value, scope.mod)
        if name == "asyncio.gather":
            return any(_has_task(arg) for arg in value.args)
        if name in {"asyncio.wait_for", "asyncio.shield"}:
            timeout = value.args[1] if len(value.args) > 1 else _keyword(value, "timeout")
            if (
                name == "asyncio.wait_for"
                and value.args
                and isinstance(value.args[0], ast.Call)
                and _asyncio_name(value.args[0], scope.mod) in {"asyncio.shield", "asyncio.wait"}
                and not _is_none(timeout)
            ):
                # The timeout ends the wait, but the tasks behind it keep running.
                return False
            return bool(value.args) and self._await_settles(
                value.args[0], held, spawn, loop, scope, seen
            )
        if name == "asyncio.wait":
            if not value.args or not _has_task(value.args[0]):
                return False
            if not _is_none(_keyword(value, "timeout")):
                return False
            when = expr_to_dotted(_keyword(value, "return_when") or ast.Name("ALL_COMPLETED"))
            if (when or "").endswith("ALL_COMPLETED"):
                return True
            return loop is not None and any(
                self._can_shrink(key, loop)
                for node in _own_nodes(value.args[0])
                if (key := expr_to_dotted(node)) in held and key is not None
            )
        for callee in self._callees(value, scope):
            loaded = self._function_node(callee)
            if loaded is None or callee.qualname in seen or len(seen) >= _MAX_CALL_DEPTH:
                continue
            node, mod = loaded
            bound = self._bind(callee, node, value.args, value)
            params = frozenset(name for name, arg in bound.items() if _has_task(arg))
            inner = _Scope(callee, mod)
            if params and any(
                self._await_settles(sub.value, params, None, None, inner, seen | {callee.qualname})
                for stmt in _unconditional(node.body)
                for sub in _own_nodes(stmt)
                if isinstance(sub, ast.Await)
            ):
                return True
        return False

    def _event_settles(
        self,
        kind: str,
        node: ast.AST,
        held: frozenset[str],
        spawn: ast.Call,
        loop: _Loop,
        acquires: set[str],
    ) -> bool:
        if kind == "with_exit" and isinstance(node, ast.AsyncWith):
            group = spawn.func.value if isinstance(spawn.func, ast.Attribute) else None
            return isinstance(group, ast.Name) and any(
                isinstance(item.optional_vars, ast.Name) and item.optional_vars.id == group.id
                for item in node.items
            )
        if kind == "loop_head" and isinstance(node, (ast.For, ast.AsyncFor)):
            iterable: ast.expr = node.iter
            if (
                isinstance(iterable, ast.Call)
                and _resolve(expr_to_dotted(iterable.func), self.scope.mod)
                == "asyncio.as_completed"
                and iterable.args
                and _is_none(_keyword(iterable, "timeout"))
            ):
                iterable = iterable.args[0]
                if isinstance(node, ast.AsyncFor) and _held_in(iterable, held):
                    return True
            return _held_in(iterable, held) and any(
                self._await_settles(
                    sub.value, frozenset(_target_keys(node.target)), None, None, self.scope
                )
                for stmt in _unconditional(node.body)
                for sub in _own_nodes(stmt)
                if isinstance(sub, ast.Await)
            )
        for sub in _own_nodes(*_event_roots(kind, node)):
            if not isinstance(sub, ast.Await):
                continue
            if self._await_settles(sub.value, held, spawn, loop, self.scope):
                return True
            func = sub.value.func if isinstance(sub.value, ast.Call) else None
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "acquire"
                and expr_to_dotted(func.value) in acquires
            ):
                return True
        return False

    def _is_size(self, expr: ast.AST, held: frozenset[str], loop: _Loop) -> bool:
        """Return whether *expr* is the size of a held collection or a counted loop counter."""
        if isinstance(expr, ast.NamedExpr):
            return self._is_size(expr.value, held, loop)
        if isinstance(expr, ast.BinOp):
            inner = _without_offset(expr)
            return inner is not expr and self._is_size(inner, held, loop)
        if isinstance(expr, ast.Call):
            return (
                isinstance(expr.func, ast.Name)
                and expr.func.id == "len"
                and len(expr.args) == 1
                and _held_in(expr.args[0], held)
            )
        if not isinstance(expr, ast.Name):
            return False
        return expr.id in _enumerate_index(loop) or _COUNTED + expr.id in held

    def _size_is_reset(self, expr: ast.AST, loop: _Loop) -> bool:
        expr = _without_offset(expr)
        keys = {expr_to_dotted(arg) for arg in expr.args} if isinstance(expr, ast.Call) else set()
        if isinstance(expr, ast.Name):
            keys = {expr.id}
        return any(key is not None and self._can_shrink(key, loop) for key in keys)

    def _settled_edges(
        self, test: ast.expr, held: frozenset[str], loop: _Loop
    ) -> tuple[bool, bool]:
        """Return whether the true and false outcomes of *test* prove the tasks bounded."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            when_true, when_false = self._settled_edges(test.operand, held, loop)
            return when_false, when_true
        if isinstance(test, ast.BoolOp):
            edges = [self._settled_edges(value, held, loop) for value in test.values]
            if isinstance(test.op, ast.And):
                return any(t for t, _ in edges), all(f for _, f in edges)
            return all(t for t, _ in edges), any(f for _, f in edges)
        if isinstance(test, ast.NamedExpr):
            return self._settled_edges(test.value, held, loop)
        if isinstance(test, (ast.Name, ast.Attribute)):
            flag = expr_to_dotted(test) or ""
            return _IF_TRUE + flag in held, _IF_FALSE + flag in held or _held_in(test, held)
        if isinstance(test, ast.Call):
            return (
                isinstance(test.func, ast.Attribute)
                and test.func.attr == "done"
                and _held_in(test.func.value, held)
            ), False
        if isinstance(test, ast.BinOp) and isinstance(test.op, ast.Mod):
            return self._is_size(test.left, held, loop) and _is_bound(test.right), False
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return False, False
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if _is_none(right) and _held_in(left, held):
            return isinstance(op, ast.Is), isinstance(op, ast.IsNot)
        if isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod):
            periodic = self._is_size(left.left, held, loop) and _is_bound(left.right)
            return periodic and isinstance(op, ast.NotEq), periodic and isinstance(op, ast.Eq)
        below: tuple[type[ast.cmpop], ...] = (ast.Lt, ast.LtE)
        above: tuple[type[ast.cmpop], ...] = (ast.Gt, ast.GtE)
        if self._is_size(right, held, loop):
            left, right, below, above = right, left, above, below
        if not self._is_size(left, held, loop) or not _is_bound(right):
            return False, False
        if isinstance(op, (ast.Eq, ast.NotEq)):
            reset = self._size_is_reset(left, loop)
            return reset and isinstance(op, ast.NotEq), reset and isinstance(op, ast.Eq)
        return isinstance(op, below), isinstance(op, above)

    def _rebind(self, node: ast.AST, held: frozenset[str], spawn: ast.Call) -> frozenset[str]:
        """Return the names that hold the spawned task after the statement *node*."""

        def _has_task(expr: ast.AST | None) -> bool:
            return expr is not None and (
                _held_in(expr, held) or any(sub is spawn for sub in _own_nodes(expr))
            )

        names = set(held)
        for sub in _own_nodes(node):
            for bound in {key for target in _targets(sub) for key in _target_keys(target)}:
                names -= {_IF_TRUE + bound, _IF_FALSE + bound}
            if isinstance(sub, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.AugAssign)):
                holds = _has_task(sub.value)
                for target in _targets(sub):
                    if holds:
                        names |= _target_keys(target)
                    elif not isinstance(sub, ast.AugAssign) and not isinstance(
                        target, ast.Subscript
                    ):
                        names -= _target_keys(target)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                key = expr_to_dotted(sub.func.value)
                if key and sub.func.attr in _ADD_METHODS and any(map(_has_task, sub.args)):
                    names.add(key)
                elif key and sub.func.attr == "clear":
                    names.discard(key)
        return frozenset(names)

    def _index_events(self, node: _Function) -> ControlFlowGraph:
        cfg = self._cfg = build_cfg(node)
        for bid, block in cfg.blocks.items():
            self._events[bid] = []
            for pos, (kind, item) in enumerate(block.events):
                names: set[str] = set()
                has_call = False
                for sub in _own_nodes(*_event_roots(kind, item)):
                    if isinstance(sub, (ast.Name, ast.Attribute)):
                        names.add(expr_to_dotted(sub) or "")
                    elif isinstance(sub, ast.Call):
                        has_call = True
                        self._call_positions.setdefault(sub, []).append((bid, pos))
                self._events[bid].append(_Event(kind, item, frozenset(names), has_call))
        return cfg

    def _effect(
        self, event: _Event, held: frozenset[str], spawn: ast.Call, loop: _Loop, has_spawn: bool
    ) -> tuple[bool, frozenset[str], _Edges]:
        """Return whether *event* settles the task, the names held after it, and the edges."""
        info = self._loop_info(loop)
        kind, node = event.kind, event.node
        # The end of a TaskGroup block depends on the spawn, so its result is not shared.
        shared = not has_spawn and kind != "with_exit"
        key = (node, held)
        if shared and key in info.effects:
            return info.effects[key]
        settled = self._event_settles(kind, node, held, spawn, loop, info.acquires)
        edges = (False, False)
        if not settled:
            if kind == "if_test" and isinstance(node, ast.expr):
                edges = self._settled_edges(node, held, loop)
            elif isinstance(node, ast.While):
                edges = self._settled_edges(node.test, held, loop)
            elif kind == "stmt":
                flags = self._flags(node, held, loop)
                held = self._rebind(node, held, spawn) | flags
                for name in _incremented(node) & info.counters:
                    settled |= _CHECKED + name in held
                    held |= {_COUNTED + name}
        result = (settled, held, edges)
        if shared:
            info.effects[key] = result
        return result

    def _flags(self, node: ast.AST, held: frozenset[str], loop: _Loop) -> frozenset[str]:
        """Return the marks for the names that *node* sets to the result of a size check."""
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            return frozenset()
        edges = self._settled_edges(node.value, held, loop)
        return frozenset(
            mark + target.id
            for target in _targets(node)
            if isinstance(target, ast.Name)
            for mark, settled in zip((_IF_TRUE, _IF_FALSE), edges, strict=True)
            if settled
        )

    def _checked_counters(
        self, event: _Event, held: frozenset[str], loop: _Loop
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Return the counters that each outcome of a test limits, once they are incremented."""
        test = event.node.test if isinstance(event.node, ast.While) else event.node
        limited: tuple[set[str], set[str]] = (set(), set())
        if (event.kind == "if_test" or isinstance(event.node, ast.While)) and isinstance(
            test, ast.expr
        ):
            for name in event.names & self._loop_info(loop).counters:
                edges = self._settled_edges(test, held | {_COUNTED + name}, loop)
                for outcome, names in zip(edges, limited, strict=True):
                    if outcome:
                        names.add(_CHECKED + name)
        return frozenset(limited[0]), frozenset(limited[1])

    def is_bounded(self, spawn: ast.Call, loop: _Loop) -> bool:
        """Return whether repeating *loop* keeps the number of running *spawn* tasks bounded."""
        if self._target_is_limited(spawn, loop):
            return True
        if self.scope.fn.node is None:
            return False
        cfg = self._cfg or self._index_events(self.scope.fn.node)
        info = self._loop_info(loop)
        positions = self._call_positions.get(spawn, [])

        work: list[tuple[int, int, bool, frozenset[str]]] = []
        visited: dict[tuple[int, bool], list[frozenset[str]]] = {}

        def _push(bid: int, held: frozenset[str], repeated: bool) -> None:
            # Every name in a smaller set is also in the larger one, so the smaller set covers it.
            seen = visited.setdefault((bid, repeated), [])
            if not any(names <= held for names in seen):
                seen.append(held)
                work.append((bid, 0, repeated, held))

        for bid, pos in positions:
            kind, node = cfg.blocks[bid].events[pos]
            if not self._event_settles(kind, node, frozenset(), spawn, loop, set()):
                work.append((bid, pos + 1, False, self._rebind(node, frozenset(), spawn)))

        while work:
            bid, start, repeated, held = work.pop()
            if len(visited.get((bid, repeated), ())) > _MAX_ALTERNATIVES:
                return True
            block = cfg.blocks[bid]
            handlers = [succ for succ in block.succs if (bid, succ) in cfg.exc_edges]
            settled: _Edges = (False, False)
            checked: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())
            may_raise = done = False
            for pos in range(start, len(block.events)):
                event = self._events[bid][pos]
                node = event.node
                settled = (False, False)
                checked = (frozenset(), frozenset())
                if node is loop:
                    held -= _target_keys(loop.target)
                    repeated = True
                    settled = (False, True)
                    continue
                if id(node) not in info.inside:
                    done = True
                    break
                has_spawn = (bid, pos) in positions
                if (
                    not has_spawn
                    and event.kind != "with_exit"
                    and held.isdisjoint(event.names)
                    and info.relevant.isdisjoint(event.names)
                ):
                    may_raise |= event.has_call
                    continue
                before = held
                done, held, settled = self._effect(event, held, spawn, loop, has_spawn)
                if repeated and may_raise and _incremented(node) & info.counters:
                    # An earlier statement of the `try` body can skip the increment.
                    for succ in handlers:
                        _push(succ, before, repeated)
                if done:
                    break
                if repeated and has_spawn:
                    return False
                checked = self._checked_counters(event, held, loop)
                may_raise |= event.has_call
            if done:
                continue
            normal = [succ for succ in block.succs if succ not in handlers]
            for idx, succ in enumerate(normal):
                if idx > 1:
                    _push(succ, held, repeated)
                elif not settled[idx]:
                    _push(succ, held | checked[idx], repeated)
            if repeated:
                # A task that is still running after an exception between spawn and drain is
                # ignored, so exception edges only matter for finding the next spawn.
                for succ in handlers:
                    _push(succ, held, repeated)
        return bool(positions)


def _enumerate_index(loop: _Loop) -> set[str]:
    """Return the name that counts the iterations of `for index, item in enumerate(...)`."""
    if (
        isinstance(loop.iter, ast.Call)
        and expr_to_dotted(loop.iter.func) == "enumerate"
        and isinstance(loop.target, ast.Tuple)
    ):
        return _target_keys(loop.target.elts[0])
    return set()


def _incremented(node: ast.AST) -> set[str]:
    """Return the names that the statement *node* adds to."""
    if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Add):
        return _target_keys(node.target)
    return set()


def _without_offset(expr: ast.AST) -> ast.AST:
    """Return `n` for `n + 1`, `1 + n` and `n - 1`, and any other expression unchanged."""
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub)):
        if isinstance(expr.right, ast.Constant):
            return expr.left
        if isinstance(expr.left, ast.Constant) and isinstance(expr.op, ast.Add):
            return expr.right
    return expr


def _is_bound(expr: ast.expr) -> bool:
    """Return whether *expr* can be a fixed limit instead of the size of the input."""
    return not any(
        isinstance(node, ast.Call) and expr_to_dotted(node.func) == "len"
        for node in _own_nodes(expr)
    )


def _unconditional(stmts: Sequence[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the simple statements that always run, looking into `with` and `try` blocks."""
    for stmt in stmts:
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _unconditional(stmt.body)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _unconditional((*stmt.body, *stmt.finalbody))
        elif not isinstance(
            stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Match, *_NESTED_SCOPES)
        ):
            yield stmt
