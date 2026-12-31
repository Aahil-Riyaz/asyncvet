"""Path-sensitive settlement of cancelled tasks, for `AV025`.

`Task.cancel()` creates an obligation: every path from the call to a function exit has to await the
task, or hand it to another owner. An obligation is a set of alternatives. Each alternative is a
set of names that hold all the cancelled tasks, so settling every name of one alternative is enough.
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import lru_cache

from asyncvet.callgraph import resolve_project_callees
from asyncvet.cfg import ControlFlowGraph, build_cfg
from asyncvet.indexer import FunctionInfo, ModuleInfo, ProjectIndex, expr_to_dotted

Names = frozenset[str]
Held = frozenset[Names]
Fact = tuple[str, bool]

_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp)
_ADD_METHODS = frozenset({"add", "append", "appendleft", "extend", "insert", "update"})
_REMOVE_METHODS = frozenset({"clear", "discard", "pop", "popleft", "remove"})
_COPY_CALLS = frozenset({"frozenset", "list", "reversed", "set", "sorted", "tuple"})
_CONTAINER_TYPES = frozenset(
    {
        "Collection",
        "Dict",
        "FrozenSet",
        "Iterable",
        "List",
        "Mapping",
        "Sequence",
        "Set",
        "Tuple",
        "deque",
        "dict",
        "frozenset",
        "list",
        "set",
        "tuple",
    }
)
_LIBRARIES = ("asyncio", "anyio", "trio")
_NO_NAMES: Names = frozenset()
_RAISED = frozenset({"CancelledError", "Exception"})
# Separate aliases in independent branches multiply. The search gives up when it needs more
# alternatives, or more states before one event, than this.
_MAX_ALTERNATIVES = 64
# A task passed through more project coroutines than this is assumed to be settled.
_MAX_CALL_DEPTH = 32


class _TooManyAlternatives(Exception):
    """The alias combinations in a function exceed `_MAX_ALTERNATIVES`."""


def _capped(held: Held) -> Held:
    if len(held) > _MAX_ALTERNATIVES:
        raise _TooManyAlternatives
    return held


@dataclass(frozen=True, slots=True)
class CancelledTask:
    """A `cancel()` call whose task is left unsettled on at least one path."""

    call: ast.Call
    name: str
    settled_elsewhere: bool


@dataclass(frozen=True, slots=True)
class _State:
    """What is known about local names before an event."""

    holders: frozenset[tuple[str, Names]] = frozenset()
    tasks: Names = _NO_NAMES
    containers: Names = _NO_NAMES
    done: Names = _NO_NAMES
    facts: frozenset[Fact] = frozenset()

    def held(self, names: Names) -> Held:
        """Return every known alternative for the tasks in *names*."""
        out: set[Names] = {names}
        for name in names:
            rest = names - {name}
            out.update(rest | alt for holder, alt in self.holders if holder == name)
        return _capped(frozenset(out))


@dataclass(frozen=True, slots=True)
class _Frame:
    """A construct that an exception passes on its way out of a statement."""

    kind: str
    catches: tuple[ast.expr | None, ...] = ()
    exit_block: int | None = None


@dataclass(slots=True)
class _Graph:
    fn: FunctionInfo
    node: ast.AsyncFunctionDef | ast.FunctionDef
    mod: ModuleInfo
    cfg: ControlFlowGraph
    finals: dict[int, list[ast.stmt]]
    frames: dict[int, tuple[_Frame, ...]]
    captured_names: Names
    outer_names: Names
    group_vars: Names
    known_bindings: _Bindings | None = None
    settled_seen: bool = False

    @property
    def bindings(self) -> _Bindings:
        if self.known_bindings is None:
            self.known_bindings = _Bindings(self.node, self.mod)
        return self.known_bindings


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
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return (node.iter,) if kind == "loop_head" else ()
    if isinstance(node, ast.While):
        return (node.test,) if kind == "loop_head" else ()
    if isinstance(node, (ast.With, ast.AsyncWith)):
        return tuple(item.context_expr for item in node.items) if kind == "with_enter" else ()
    if kind in {"stmt", "if_test", "match_subject", "match_guard"}:
        return (node,)
    return ()


def _target_names(target: ast.AST) -> Names:
    if isinstance(target, (ast.Tuple, ast.List)):
        return frozenset(name for elt in target.elts for name in _target_names(elt))
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    dotted = expr_to_dotted(target) if isinstance(target, (ast.Name, ast.Attribute)) else None
    return frozenset({dotted}) if dotted else _NO_NAMES


def _assignments(node: ast.AST) -> Iterator[tuple[list[ast.expr], ast.expr]]:
    for sub in _own_nodes(node):
        if isinstance(sub, ast.Assign):
            yield sub.targets, sub.value
        elif isinstance(sub, (ast.AnnAssign, ast.NamedExpr)) and sub.value is not None:
            yield [sub.target], sub.value


def _resolve(expr: ast.AST, mod: ModuleInfo) -> str:
    head, _, tail = (expr_to_dotted(expr) or "").partition(".")
    base = mod.imports.get(head, head)
    return f"{base}.{tail}" if tail else base


def _names_in(expr: ast.AST) -> Names:
    """Return the names that together hold the tasks *expr* evaluates to."""
    if isinstance(expr, (ast.Name, ast.Attribute)):
        return _target_names(expr)
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Name):
        return frozenset(f"{owner}[{expr.slice.id}]" for owner in _target_names(expr.value))
    if isinstance(expr, (ast.List, ast.Set, ast.Tuple)):
        return _NO_NAMES.union(*(_names_in(elt) for elt in expr.elts))
    if isinstance(expr, ast.Dict):
        return _NO_NAMES.union(*(_names_in(value) for value in expr.values))
    if isinstance(expr, ast.Starred):
        return _names_in(expr.value)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.BitOr)):
        return _names_in(expr.left) | _names_in(expr.right)
    if isinstance(expr, _COMPREHENSIONS) and len(expr.generators) == 1:
        gen = expr.generators[0]
        same = isinstance(expr.elt, ast.Name) and _target_names(expr.elt) == _target_names(
            gen.target
        )
        keeps_running = all(_keeps_running(test, _target_names(gen.target)) for test in gen.ifs)
        return _names_in(gen.iter) if same and keeps_running else _NO_NAMES
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute) and expr.func.attr in {"copy", "items", "values"}:
            return _names_in(expr.func.value)
        if isinstance(expr.func, ast.Name) and expr.func.id in _COPY_CALLS and expr.args:
            return _names_in(expr.args[0])
        if (
            isinstance(expr.func, ast.Name)
            and expr.func.id == "filter"
            and len(expr.args) == 2
            and isinstance(expr.args[0], ast.Constant)
            and expr.args[0].value is None
        ):
            return _names_in(expr.args[1])
    return _NO_NAMES


def _whole_names_in(expr: ast.AST) -> Names:
    """Return `_names_in` without elements such as `tasks[i]`, whose index can change."""
    return frozenset(name for name in _names_in(expr) if "[" not in name)


def _keeps_running(test: ast.expr, element: Names) -> bool:
    """Return whether a comprehension filter drops only finished tasks and `None`."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return all(_keeps_running(value, element) for value in test.values)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _method(test.operand) == "done"
    if isinstance(test, ast.Compare):
        return (
            _target_names(test.left) == element
            and isinstance(test.ops[0], ast.IsNot)
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
        )
    return isinstance(test, ast.Name) and _target_names(test) == element


def _method(expr: ast.AST) -> str:
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        return expr.func.attr
    return ""


def _argument(call: ast.Call, name: str, position: int | None = None) -> ast.expr | None:
    """Return an argument of *call*, or None when it is missing or the constant `None`."""
    value = next((kw.value for kw in call.keywords if kw.arg == name), None)
    if value is None and position is not None and len(call.args) > position:
        value = call.args[position]
    return None if isinstance(value, ast.Constant) and value.value is None else value


def _waited(expr: ast.AST, mod: ModuleInfo) -> ast.expr | None:
    """Return the first argument when *expr* is a call to `asyncio.wait`."""
    if (
        isinstance(expr, ast.Call)
        and expr.args
        and _resolve(expr.func, mod) in {"asyncio.wait", "asyncio.tasks.wait"}
    ):
        return expr.args[0]
    return None


def _builtin_call(expr: ast.AST, mod: ModuleInfo) -> str:
    """Return the name when *expr* calls a plain name that the module does not import."""
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        return "" if expr.func.id in mod.imports else expr.func.id
    return ""


def _indexed_collection(expr: ast.AST, mod: ModuleInfo) -> ast.expr | None:
    """Return `x` when *expr* is `range(len(x))`."""
    if isinstance(expr, ast.Call) and _builtin_call(expr, mod) == "range" and len(expr.args) == 1:
        size = expr.args[0]
        if isinstance(size, ast.Call) and _builtin_call(size, mod) == "len" and size.args:
            return size.args[0]
    return None


def _keeps_elements(body: list[ast.stmt], collection: str, index: str, aliases: Names) -> bool:
    """Return whether `collection[index]` is the same element throughout *body*."""
    fixed = {collection, collection.partition(".")[0], index}
    for node in _own_nodes(*body):
        if isinstance(node, (ast.Name, ast.Attribute)) and not isinstance(node.ctx, ast.Load):
            if expr_to_dotted(node) in fixed:
                return False
        elif isinstance(node, ast.Subscript) and not isinstance(node.ctx, ast.Load):
            if expr_to_dotted(node.value) in aliases:
                return False
        elif (
            isinstance(node, ast.Call)
            and _method(node) in _ADD_METHODS | _REMOVE_METHODS | {"reverse", "sort"}
            and isinstance(node.func, ast.Attribute)
            and expr_to_dotted(node.func.value) in aliases
        ):
            return False
    return True


@dataclass(frozen=True, slots=True)
class _Extent:
    """What the source shows about the number of elements of an iterable."""

    origin: str
    exact: int | None = None
    at_most: int | None = None
    shortened: bool = False


class _Bindings:
    """Assignments and mutations in one function, collected once."""

    def __init__(self, node: ast.AsyncFunctionDef | ast.FunctionDef, mod: ModuleInfo) -> None:
        self.mod = mod
        self.stores: dict[str, int] = {}
        self.values: dict[str, list[ast.expr]] = {}
        self.grows: set[str] = set()
        self.shrinks: set[str] = set()
        self._links: dict[str, set[str]] = {}
        self._extents: dict[ast.expr, _Extent] = {}
        self._aliases: dict[str, Names] = {}
        for sub in _own_nodes(*node.body):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                self.stores[sub.id] = self.stores.get(sub.id, 0) + 1
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                owner = expr_to_dotted(sub.func.value) or ""
                if sub.func.attr in _REMOVE_METHODS:
                    self.shrinks.add(owner)
                elif sub.func.attr in _ADD_METHODS:
                    self.grows.add(owner)
            elif isinstance(sub, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and sub.value:
                for target in sub.targets if isinstance(sub, ast.Assign) else [sub.target]:
                    self._bind(target, sub.value)

    def _bind(self, target: ast.expr, value: ast.expr) -> None:
        if isinstance(target, ast.Name):
            self.values.setdefault(target.id, []).append(value)
        if isinstance(value, (ast.Name, ast.Attribute)):
            for name in _target_names(target):
                for source in _target_names(value):
                    self._links.setdefault(name, set()).add(source)
                    self._links.setdefault(source, set()).add(name)

    def aliases(self, name: str) -> Names:
        """Return the names that may refer to the same object as *name*, with *name* itself."""
        if name not in self._aliases:
            found, queue = {name}, [name]
            while queue:
                new = self._links.get(queue.pop(), set()) - found
                found |= new
                queue.extend(new)
            self._aliases.update(dict.fromkeys(found, frozenset(found)))
        return self._aliases[name]

    def can_end_first(self, other: ast.expr, tasks: ast.expr) -> bool:
        """Return whether the source shows that *other* can have fewer elements than *tasks*."""
        short, full = self.extent(other), self.extent(tasks)
        if short.origin == full.origin:
            return False
        if short.exact is not None:
            return full.at_most is None or full.at_most > short.exact
        return short.shortened

    def extent(self, expr: ast.expr) -> _Extent:
        """Describe the length of *expr*, following names that the function binds once."""
        if expr not in self._extents:
            self._extents[expr] = self._describe(expr)
        return self._extents[expr]

    def _describe(self, expr: ast.expr, depth: int = 0) -> _Extent:
        mod = self.mod
        unknown = _Extent(ast.dump(expr))
        shortened = replace(unknown, shortened=True)
        if depth > 8:
            return unknown

        def _of(inner: ast.expr) -> _Extent:
            return self._describe(inner, depth + 1)

        def _exactly(count: int) -> _Extent:
            return replace(unknown, exact=count, at_most=count)

        if isinstance(expr, ast.Name):
            if expr.id in self.shrinks:
                return shortened
            values = self.values.get(expr.id, [])
            once = self.stores.get(expr.id) == len(values) == 1 and expr.id not in self.grows
            return _of(values[0]) if once else unknown
        if isinstance(expr, (ast.List, ast.Tuple)):
            starred = any(isinstance(elt, ast.Starred) for elt in expr.elts)
            return unknown if starred else _exactly(len(expr.elts))
        if isinstance(expr, ast.Set):
            return replace(shortened, at_most=len(expr.elts))
        if isinstance(expr, ast.Dict):
            return unknown if None in expr.keys else _exactly(len(expr.keys))
        if isinstance(expr, (*_COMPREHENSIONS, ast.DictComp)):
            if len(expr.generators) != 1:
                return unknown
            source = _of(expr.generators[0].iter)
            if expr.generators[0].ifs or isinstance(expr, ast.SetComp):
                return replace(shortened, at_most=source.at_most)
            return source
        if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
            lower, upper, step = expr.slice.lower, expr.slice.upper, expr.slice.step
            if lower is None and upper is None and (step is None or ast.unparse(step) == "-1"):
                return _of(expr.value)
            if lower is None and isinstance(upper, ast.Constant) and isinstance(upper.value, int):
                return replace(shortened, at_most=upper.value)
            return shortened
        if isinstance(expr, ast.Call):
            if _method(expr) in {"copy", "items", "keys", "values"} and not expr.args:
                assert isinstance(expr.func, ast.Attribute)
                return _of(expr.func.value)
            if _resolve(expr.func, mod) == "itertools.islice":
                return shortened
            called = _builtin_call(expr, mod)
            if called in {"filter", "frozenset", "set"}:
                return shortened
            if called == "range":
                collection = _indexed_collection(expr, mod)
                if collection is not None:
                    return _of(collection)
                size = expr.args[0] if len(expr.args) == 1 else None
                if isinstance(size, ast.Constant) and isinstance(size.value, int):
                    return _exactly(max(size.value, 0))
                return unknown if isinstance(size, (ast.Name, ast.Attribute)) else shortened
            if called in _COPY_CALLS | {"enumerate"} and expr.args:
                return _of(expr.args[0])
        return unknown


def _reduce(held: Held, settled: Names) -> Held | None:
    """Remove *settled* names, returning None when one alternative is complete."""
    if not settled:
        return held
    reduced = frozenset(alt - settled for alt in held)
    return None if _NO_NAMES in reduced else reduced


def _facts(test: ast.expr, outcome: bool) -> frozenset[Fact]:
    """Return simple conditions that hold when *test* evaluates to *outcome*."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _facts(test.operand, not outcome)
    if isinstance(test, ast.BoolOp):
        if isinstance(test.op, ast.And) is outcome:
            return frozenset().union(*(_facts(value, outcome) for value in test.values))
        return frozenset()
    if isinstance(test, (ast.Name, ast.Attribute)):
        key = expr_to_dotted(test)
        if not key:
            return frozenset()
        known: set[Fact] = {(key, outcome)}
        if outcome:
            known.add((f"{key} is None", False))
        return frozenset(known)
    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        if any(isinstance(node, (ast.Call, ast.Await)) for node in ast.walk(test)):
            return frozenset()
        op = test.ops[0]
        positive = {ast.IsNot: ast.Is, ast.NotEq: ast.Eq, ast.NotIn: ast.In}.get(type(op))
        if positive is not None:
            same = ast.Compare(test.left, [positive()], test.comparators)
            return frozenset({(ast.unparse(same), not outcome)})
        return frozenset({(ast.unparse(test), outcome)})
    return frozenset()


@lru_cache(maxsize=1024)
def _fact_names(condition: str) -> Names:
    return frozenset(
        expr_to_dotted(node) or ""
        for node in ast.walk(ast.parse(condition, mode="eval"))
        if isinstance(node, (ast.Name, ast.Attribute))
    )


def _kill_facts(facts: frozenset[Fact], names: Names) -> frozenset[Fact]:
    if not facts or not names:
        return facts
    return frozenset(fact for fact in facts if not _fact_names(fact[0]) & names)


def _caught(kind: ast.expr | None) -> tuple[Names, Names]:
    """Return which of `_RAISED` an exception type may catch, and which it always catches."""
    if kind is None:
        return _RAISED, _RAISED
    if isinstance(kind, ast.Tuple):
        parts = [_caught(elt) for elt in kind.elts]
        return _NO_NAMES.union(*(m for m, _ in parts)), _NO_NAMES.union(*(a for _, a in parts))
    name = (expr_to_dotted(kind) or "").rpartition(".")[2]
    if name == "BaseException":
        return _RAISED, _RAISED
    if name in _RAISED:
        return frozenset({name}), frozenset({name})
    return frozenset({"Exception"}), _NO_NAMES


def _exception_frames(
    body: list[ast.stmt], cfg: ControlFlowGraph, mod: ModuleInfo
) -> dict[int, tuple[_Frame, ...]]:
    """Map each node to the constructs around it that an exception meets, outermost first."""
    exits = {
        id(block.events[0][1]): bid
        for bid, block in cfg.blocks.items()
        if block.label == "with_exit" and block.events
    }
    frames: dict[int, tuple[_Frame, ...]] = {}
    stack: list[tuple[ast.AST, tuple[_Frame, ...]]] = [(stmt, ()) for stmt in body]
    while stack:
        node, around = stack.pop()
        if isinstance(node, _NESTED_SCOPES):
            continue
        frames[id(node)] = around
        if isinstance(node, (ast.Try, ast.TryStar)):
            stack.extend((stmt, around) for stmt in node.finalbody)
            if node.finalbody:
                around = (*around, _Frame("finally"))
            stack.extend((sub, around) for sub in (*node.handlers, *node.orelse))
            if node.handlers:
                around = (*around, _Frame("except", tuple(h.type for h in node.handlers)))
            stack.extend((stmt, around) for stmt in node.body)
        elif isinstance(node, ast.With):
            stack.extend((item, around) for item in node.items)
            for item in node.items:
                call = item.context_expr
                if isinstance(call, ast.Call) and _resolve(call.func, mod) == "contextlib.suppress":
                    around = (*around, _Frame("suppress", tuple(call.args), exits.get(id(node))))
            stack.extend((stmt, around) for stmt in node.body)
        else:
            stack.extend((child, around) for child in ast.iter_child_nodes(node))
    return frames


def _raise_targets(graph: _Graph, bid: int, node: ast.AST) -> list[int]:
    """Return the blocks that continue after *node* raises and the exception is caught."""
    remaining = _RAISED
    types: set[int] = set()
    bare = through_finally = False
    targets: list[int] = []
    for frame in reversed(graph.frames.get(id(node), ())):
        through_finally |= frame.kind == "finally"
        for kind in frame.catches:
            may, always = _caught(kind)
            if may & remaining:
                if frame.kind == "except":
                    types.add(id(kind))
                    bare |= kind is None
                elif frame.exit_block is not None and not through_finally:
                    targets.append(frame.exit_block)
            remaining -= always
    for succ in graph.cfg.blocks[bid].succs:
        if (bid, succ) in graph.cfg.exc_edges:
            events = graph.cfg.blocks[succ].events
            typed = bool(events) and events[0][0] == "except_type"
            if id(events[0][1]) in types if typed else bare:
                targets.append(succ)
    return targets


def is_container_annotation(annotation: ast.AST) -> bool:
    """Return whether *annotation* is a collection that contains `Task`."""
    if isinstance(annotation, ast.BinOp):
        return any(map(is_container_annotation, (annotation.left, annotation.right)))
    if not isinstance(annotation, ast.Subscript):
        return False
    name = (expr_to_dotted(annotation.value) or "").rpartition(".")[2]
    if name == "Optional":
        return is_container_annotation(annotation.slice)
    return name in _CONTAINER_TYPES and any(
        (expr_to_dotted(node) or "").rpartition(".")[2] == "Task"
        for node in ast.walk(annotation.slice)
        if isinstance(node, (ast.Name, ast.Attribute))
    )


class CancelSettlement:
    """Find `cancel()` calls in one function whose task is not settled on every path."""

    def __init__(
        self,
        fn: FunctionInfo,
        node: ast.AsyncFunctionDef,
        mod: ModuleInfo,
        index: ProjectIndex | None,
        *,
        declared_tasks: Names,
        declared_containers: Names,
        is_task_factory: Callable[[ast.Call], bool],
        load_ast: Callable[[ModuleInfo], bool],
    ) -> None:
        self.index = index
        self.is_task_factory = is_task_factory
        self.load_ast = load_ast
        self.declared_tasks = declared_tasks
        self.declared_containers = declared_containers
        self._active_loops: set[int] = set()
        self._drained: dict[tuple[int, frozenset[int]], Names] = {}
        self._joins: dict[tuple[str, str], bool] = {}
        self._call_depth = 0
        self.graph = self._graph(fn, node, mod)

    def _graph(
        self, fn: FunctionInfo, node: ast.AsyncFunctionDef | ast.FunctionDef, mod: ModuleInfo
    ) -> _Graph:
        args = node.args
        params = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
        captured: set[str] = set()
        finals: dict[int, list[ast.stmt]] = {}
        groups: set[str] = set()
        read: set[str] = set()
        bound: set[str] = set()
        for sub in _own_nodes(*node.body):
            if isinstance(sub, ast.Name):
                (read if isinstance(sub.ctx, ast.Load) else bound).add(sub.id)
            elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                captured.update(sub.names)
            elif isinstance(sub, ast.AsyncWith):
                for item in sub.items:
                    if (
                        isinstance(item.context_expr, ast.Call)
                        and _resolve(item.context_expr.func, mod).endswith("TaskGroup")
                        and item.optional_vars is not None
                    ):
                        groups |= _target_names(item.optional_vars)
            elif isinstance(sub, (ast.Try, ast.TryStar)) and sub.finalbody:
                for raised in _own_nodes(*sub.body, *sub.handlers, *sub.orelse):
                    if isinstance(raised, ast.Raise):
                        finals.setdefault(id(raised), []).extend(sub.finalbody)
        captured |= read - bound - params
        cfg = build_cfg(node)
        frames = _exception_frames(node.body, cfg, mod)
        return _Graph(
            fn=fn,
            node=node,
            mod=mod,
            cfg=cfg,
            finals=finals,
            frames=frames,
            captured_names=frozenset(captured),
            outer_names=frozenset(params | captured),
            group_vars=frozenset(groups),
        )

    # -- Awaited expressions --------------------------------------------------------------

    def _settled_by(self, value: ast.expr, graph: _Graph) -> Names:
        """Return the names whose tasks are finished, or owned elsewhere, after `await value`."""
        if not isinstance(value, ast.Call):
            single = isinstance(value, (ast.Name, ast.Attribute, ast.Subscript))
            return _names_in(value) if single else _NO_NAMES
        name = _resolve(value.func, graph.mod).replace("asyncio.tasks.", "asyncio.")
        if name == "asyncio.gather":
            return _NO_NAMES.union(*(_names_in(arg) for arg in value.args))
        if name == "asyncio.shield" and value.args:
            return self._settled_by(value.args[0], graph)
        if name == "asyncio.wait_for" and value.args:
            inner = value.args[0]
            detached = _waited(inner, graph.mod) is not None or (
                isinstance(inner, ast.Call)
                and _resolve(inner.func, graph.mod) in {"asyncio.shield", "asyncio.tasks.shield"}
            )
            if detached and _argument(value, "timeout", 1) is not None:
                return _NO_NAMES
            return self._settled_by(inner, graph)
        if name == "asyncio.wait" and value.args:
            if _argument(value, "timeout") is not None:
                return _NO_NAMES
            names = _names_in(value.args[0])
            when = _argument(value, "return_when")
            if when is None or (expr_to_dotted(when) or "").endswith("ALL_COMPLETED"):
                return names
            waited = value.args[0]
            literal = isinstance(waited, (ast.List, ast.Set, ast.Tuple)) and len(waited.elts) == 1
            return names if literal else _NO_NAMES
        if name.partition(".")[0] in _LIBRARIES:
            return _NO_NAMES
        return self._joined_arguments(value, graph)

    def _callees(self, call: ast.Call, graph: _Graph) -> list[FunctionInfo]:
        if self.index is None:
            return []
        if isinstance(call.func, ast.Name):
            nested = self.index.functions.get(f"{graph.fn.qualname}.<locals>.{call.func.id}")
            if nested is not None:
                return [nested]
        position = (call.lineno, call.col_offset + 1)
        sites = [cs for cs in graph.fn.calls if (cs.line, cs.col) == position]
        return [fn for cs in sites for fn in resolve_project_callees(cs, self.index)]

    def _joined_arguments(self, call: ast.Call, graph: _Graph) -> Names:
        arguments = [*call.args, *(kw.value for kw in call.keywords)]
        callees = [fn for fn in self._callees(call, graph) if fn.is_async]
        if not callees:
            # Code outside the project that receives the task is assumed to take care of it.
            return _NO_NAMES.union(*(_names_in(arg) for arg in arguments))
        joined: list[Names] = []
        for callee in callees:
            mod = self.index.modules.get(callee.module_name) if self.index is not None else None
            if mod is None or not self.load_ast(mod) or callee.node is None:
                return _NO_NAMES
            args = callee.node.args
            params = [arg.arg for arg in (*args.posonlyargs, *args.args)]
            if callee.class_qualname and params and params[0] in {"self", "cls"}:
                params = params[1:]
            bound: list[tuple[str, ast.expr]] = list(zip(params, call.args, strict=False))
            if args.vararg is not None:
                bound.extend((args.vararg.arg, arg) for arg in call.args[len(params) :])
            bound.extend((kw.arg, kw.value) for kw in call.keywords if kw.arg)
            joined.append(
                _NO_NAMES.union(
                    *(
                        _names_in(arg)
                        for param, arg in bound
                        if _names_in(arg) and self._settles_param(callee, mod, param)
                    )
                )
            )
        return frozenset.intersection(*joined)

    def _settles_param(self, fn: FunctionInfo, mod: ModuleInfo, param: str) -> bool:
        key = (fn.qualname, param)
        if key not in self._joins:
            if self._call_depth >= _MAX_CALL_DEPTH:
                return True
            self._joins[key] = False
            if fn.node is not None:
                graph = self._graph(fn, fn.node, mod)
                start = (graph.cfg.entry_id, 0)
                self._call_depth += 1
                try:
                    self._joins[key] = not self._escapes(
                        graph, start, frozenset({frozenset({param})}), frozenset()
                    )
                except _TooManyAlternatives:
                    self._joins[key] = True
                finally:
                    self._call_depth -= 1
        return self._joins[key]

    # -- Statement effects ----------------------------------------------------------------

    def _handed_off(self, node: ast.AST, graph: _Graph) -> Names:
        """Return the names that a statement passes to an owner outside the function."""
        names: set[str] = set()

        def _is_outer(target: ast.expr) -> bool:
            if isinstance(target, ast.Subscript):
                target = target.value
                return isinstance(target, ast.Attribute) or (
                    isinstance(target, ast.Name) and target.id in graph.outer_names
                )
            return isinstance(target, ast.Attribute)

        for sub in _own_nodes(node):
            if isinstance(sub, (ast.Return, ast.Yield)) and sub.value is not None:
                names |= _names_in(sub.value)
                if isinstance(sub.value, ast.Call):
                    names |= self._wrapped(sub.value, graph)
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in _ADD_METHODS
            ):
                owner = sub.func.value
                if isinstance(owner, ast.Attribute) or (
                    isinstance(owner, ast.Name) and owner.id in graph.outer_names
                ):
                    names = names.union(*(_names_in(arg) for arg in sub.args))
        for targets, value in _assignments(node):
            if any(map(_is_outer, targets)):
                names |= _names_in(value)
        return frozenset(names)

    def _wrapped(self, call: ast.Call, graph: _Graph) -> Names:
        """Return the names covered by a future such as `asyncio.gather(*tasks)`."""
        name = _resolve(call.func, graph.mod)
        if name in {"asyncio.gather", "asyncio.shield", "asyncio.wait_for", "asyncio.wait"}:
            return self._settled_by(call, graph)
        if (
            name in {"asyncio.create_task", "asyncio.ensure_future"}
            and call.args
            and isinstance(call.args[0], ast.Call)
        ):
            return self._settled_by(call.args[0], graph)
        return _NO_NAMES

    def _value_names(self, value: ast.expr, graph: _Graph) -> Names:
        return _names_in(value) or (
            self._wrapped(value, graph) if isinstance(value, ast.Call) else _NO_NAMES
        )

    def _rebind(self, held: Held, node: ast.AST, graph: _Graph) -> Held:
        """Update the alternatives in *held* for the assignments and mutations in *node*."""
        for targets, value in _assignments(node):
            for target in targets:
                bound = _target_names(target)
                source = self._value_names(value, graph)
                holder = target
                waited = _waited(value.value, graph.mod) if isinstance(value, ast.Await) else None
                if waited is not None:
                    # Tasks missing from the returned pending set are finished.
                    if isinstance(target, ast.Tuple) and len(target.elts) == 2:
                        source, holder = _names_in(waited), target.elts[1]
                    else:
                        source = _NO_NAMES
                held = self._alias(held, source, _target_names(holder), bound)
        for sub in _own_nodes(node):
            if isinstance(sub, ast.Delete):
                gone = _NO_NAMES.union(*(_target_names(item) for item in sub.targets))
                held = frozenset(alt for alt in held if not alt & gone)
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.op, (ast.Add, ast.BitOr)):
                held = self._insert(held, _target_names(sub.target), _names_in(sub.value))
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                owner = _target_names(sub.func.value)
                if not owner:
                    continue
                if sub.func.attr in _ADD_METHODS:
                    added = _NO_NAMES.union(*(_names_in(arg) for arg in sub.args))
                    held = self._insert(held, owner, added)
                elif sub.func.attr == "clear" or (
                    sub.func.attr in {"discard", "remove"}
                    and any(alt <= _names_in(arg) for arg in sub.args for alt in held if alt)
                ):
                    held = frozenset(alt for alt in held if not alt & owner)
        return held

    @staticmethod
    def _insert(held: Held, owner: Names, added: Names) -> Held:
        extra = {(alt - added) | owner for alt in held if alt & added}
        return _capped(held | extra)

    @staticmethod
    def _alias(held: Held, source: Names, holder: Names, bound: Names) -> Held:
        extra: set[tuple[Names, Names]] = set()
        if len(holder) == 1:
            extra = {(alt - source, holder) for alt in held if alt & source}
        kept = {alt for alt in held if not alt & bound}
        return _capped(frozenset(kept | {rest | name for rest, name in extra if not rest & bound}))

    def _bound_names(self, kind: str, node: ast.AST) -> Names:
        names: Names = _NO_NAMES
        if kind == "loop_head" and isinstance(node, (ast.For, ast.AsyncFor)):
            names |= _target_names(node.target)
        elif kind == "with_enter" and isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    names |= _target_names(item.optional_vars)
        for root in _event_roots(kind, node):
            for targets, _ in _assignments(root):
                names = names.union(*map(_target_names, targets))
            for sub in _own_nodes(root):
                if isinstance(sub, ast.AugAssign):
                    names |= _target_names(sub.target)
        return names

    # -- Path search ----------------------------------------------------------------------

    def _edges(self, test: ast.expr, held: Held, facts: frozenset[Fact]) -> tuple[bool, bool]:
        """Return whether the true and false outcomes settle the task or cannot happen."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            when_true, when_false = self._edges(test.operand, held, facts)
            return when_false, when_true
        if isinstance(test, ast.NamedExpr):
            return self._edges(test.value, held, facts)
        if isinstance(test, ast.BoolOp):
            edges = [self._edges(value, held, facts) for value in test.values]
            if isinstance(test.op, ast.And):
                return any(t for t, _ in edges), all(f for _, f in edges)
            return all(t for t, _ in edges), any(f for _, f in edges)
        single = {name for alt in held if len(alt) == 1 for name in alt}
        if isinstance(test, ast.Call) and isinstance(test.func, ast.Attribute):
            if _names_in(test.func.value) & single:
                finished = test.func.attr in {"cancelled", "done"}
                return finished, test.func.attr == "cancel"
            return False, False
        known = {fact for name in single for fact in ((name, True), (f"{name} is None", False))}
        known |= facts
        impossible = [any((f, not v) in known for f, v in _facts(test, o)) for o in (True, False)]
        return impossible[0], impossible[1]

    def _elements(
        self, iterable: ast.expr, target: ast.expr, loop: ast.For | ast.AsyncFor, graph: _Graph
    ) -> list[tuple[Names, Names]]:
        """Return pairs of collection names and the names that hold their current element.

        A collection is left out when the loop can end before it reaches every element.
        """
        call = _builtin_call(iterable, graph.mod)
        if isinstance(iterable, ast.Call) and isinstance(target, ast.Tuple):
            args, targets = iterable.args, target.elts
            starred = any(isinstance(item, ast.Starred) for item in (*args, *targets))
            if call == "enumerate" and args and len(targets) == 2 and not starred:
                return self._elements(args[0], targets[1], loop, graph)
            if call == "zip" and len(args) == len(targets) and not starred:
                strict = _argument(iterable, "strict")
                same_size = isinstance(strict, ast.Constant) and strict.value is True
                return [
                    pair
                    for arg, item in zip(args, targets, strict=True)
                    if same_size
                    or not any(
                        graph.bindings.can_end_first(other, arg)
                        for other in args
                        if other is not arg
                    )
                    for pair in self._elements(arg, item, loop, graph)
                ]
        indexed = _indexed_collection(iterable, graph.mod)
        if indexed is not None and isinstance(target, ast.Name):
            return [
                (frozenset({name}), frozenset({f"{name}[{target.id}]"}))
                for name in _target_names(indexed)
                if _keeps_elements(loop.body, name, target.id, graph.bindings.aliases(name))
            ]
        if (
            isinstance(iterable, ast.Call)
            and _resolve(iterable.func, graph.mod) == "asyncio.as_completed"
            and iterable.args
            and _argument(iterable, "timeout") is None
        ):
            iterable = iterable.args[0]
        if _method(iterable) == "items" and isinstance(target, ast.Tuple):
            target = target.elts[-1]
        names, element = _names_in(iterable), _target_names(target)
        return [(names, element)] if names and element else []

    def _loop_settles(self, graph: _Graph, bid: int, loop: ast.For | ast.AsyncFor) -> Names:
        """Return the container names whose tasks are settled once *loop* is exhausted."""
        iterable = loop.iter
        if (
            isinstance(loop, ast.AsyncFor)
            and isinstance(iterable, ast.Call)
            and _resolve(iterable.func, graph.mod) == "asyncio.as_completed"
            and iterable.args
            and _argument(iterable, "timeout") is None
        ):
            return _names_in(iterable.args[0])
        if id(loop) in self._active_loops:
            return _NO_NAMES
        key = (id(loop), frozenset(self._active_loops))
        if key not in self._drained:
            settled = _NO_NAMES
            body = graph.cfg.blocks[bid].succs[0]
            self._active_loops.add(id(loop))
            try:
                for names, element in self._elements(iterable, loop.target, loop, graph):
                    held = frozenset({element})
                    if not self._escapes(graph, (body, 0), held, frozenset(), stop=loop):
                        settled |= names
            finally:
                self._active_loops.discard(id(loop))
            self._drained[key] = settled
        return self._drained[key]

    def _escapes(
        self,
        graph: _Graph,
        start: tuple[int, int],
        held: Held,
        facts: frozenset[Fact],
        *,
        stop: ast.AST | None = None,
    ) -> bool:
        """Return whether a path from *start* leaves the function, or reaches *stop*, unsettled."""
        cfg = graph.cfg
        work = [(*start, held, facts)]
        visited = {start: [(held, facts)]}
        escaped = False

        def _push(bid: int, pos: int, new: Held, known: frozenset[Fact]) -> None:
            seen = visited.setdefault((bid, pos), [])
            # Fewer alternatives and fewer facts only make it easier to escape.
            if any(old <= new and fewer <= known for old, fewer in seen):
                return
            seen.append((new, known))
            work.append((bid, pos, new, known))

        while work and not (escaped and graph.settled_seen):
            bid, pos, held, facts = work.pop()
            if len(visited[bid, pos]) > _MAX_ALTERNATIVES:
                if escaped:
                    break
                raise _TooManyAlternatives
            block = cfg.blocks[bid]
            if bid == cfg.exit_id:
                escaped = True
                continue
            normal = [succ for succ in block.succs if (bid, succ) not in cfg.exc_edges]
            closed = (False, False)
            drained = _NO_NAMES
            if pos < len(block.events):
                kind, node = block.events[pos]
                if node is stop:
                    escaped = True
                    continue
                after = self._step(graph, kind, node, held)
                if after is None:
                    graph.settled_seen = True
                    continue
                roots = _event_roots(kind, node)
                if any(isinstance(sub, ast.Await) for sub in _own_nodes(*roots)):
                    for succ in _raise_targets(graph, bid, node):
                        _push(succ, 0, held, facts)
                if not after:
                    escaped = True
                    continue
                if isinstance(node, ast.Raise):
                    finals = graph.finals.get(id(node), [])
                    settled = _NO_NAMES.union(
                        *(
                            self._settled_by(sub.value, graph)
                            for sub in _own_nodes(*finals)
                            if isinstance(sub, ast.Await)
                        )
                    )
                    for succ in _raise_targets(graph, bid, node) or block.succs:
                        _push(succ, 0, after, facts)
                    if not block.succs and _reduce(after, settled) is not None:
                        escaped = True
                    continue
                known = facts
                facts = _kill_facts(facts, self._bound_names(kind, node))
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                    # `cancelled = task.cancel()` is only false when the task had finished.
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    results = self._edges(node.value, after, known)
                    for target in targets:
                        for outcome, impossible in zip((True, False), results, strict=True):
                            if impossible and isinstance(target, ast.Name):
                                facts |= _facts(target, not outcome)
                test = node.test if isinstance(node, ast.While) else node
                if kind in {"if_test", "loop_head"} and isinstance(test, ast.expr):
                    closed = self._edges(test, after, facts)
                if kind == "loop_head" and isinstance(node, (ast.For, ast.AsyncFor)):
                    drained = self._loop_settles(graph, bid, node)
                held = after
                if pos + 1 < len(block.events):
                    _push(bid, pos + 1, held, facts)
                    continue
            for idx, succ in enumerate(normal):
                # Leaving the loop early, or by an exception, does not settle the other tasks.
                rest = _reduce(held, drained) if idx == 1 else held
                if rest is not None and (idx > 1 or not closed[idx]):
                    _push(succ, 0, rest, facts)
                else:
                    graph.settled_seen = True
        return escaped

    def _step(self, graph: _Graph, kind: str, node: ast.AST, held: Held) -> Held | None:
        """Apply one event to *held*. Return None when it settles the obligation."""
        if kind == "with_exit" and isinstance(node, ast.AsyncWith):
            owners = _NO_NAMES.union(
                *(_target_names(item.optional_vars) for item in node.items if item.optional_vars)
            )
            return _reduce(held, owners)
        if kind == "loop_head" and isinstance(node, (ast.For, ast.AsyncFor)):
            bound = _target_names(node.target)
            return frozenset(alt for alt in held if not alt & bound)
        for root in _event_roots(kind, node):
            settled = self._handed_off(root, graph).union(
                *(
                    self._settled_by(sub.value, graph)
                    for sub in _own_nodes(root)
                    if isinstance(sub, ast.Await)
                )
            )
            reduced = _reduce(held, settled)
            if reduced is None:
                return None
            held = self._rebind(reduced, root, graph)
        return held

    # -- Local names before the cancel ----------------------------------------------------

    def _transfer(self, state: _State, kind: str, node: ast.AST) -> _State:
        graph = self.graph
        bound = self._bound_names(kind, node)
        tasks, containers, done = set(state.tasks), set(state.containers), set(state.done)
        holders: set[tuple[str, Names]] = set(state.holders)

        def _define(name: str, held: Held) -> None:
            holders.difference_update({item for item in holders if item[0] == name})
            holders.update((name, alt) for alt in held if name not in alt)

        def _is_task(value: ast.AST) -> bool:
            return (isinstance(value, ast.Call) and self.is_task_factory(value)) or bool(
                _whole_names_in(value) & state.tasks
                and isinstance(value, (ast.Name, ast.Attribute))
            )

        def _holds_tasks(value: ast.AST) -> bool:
            if isinstance(value, (ast.List, ast.Set, ast.Tuple)):
                return any(
                    _holds_tasks(elt.value) if isinstance(elt, ast.Starred) else _is_task(elt)
                    for elt in value.elts
                )
            if isinstance(value, _COMPREHENSIONS) and _is_task(value.elt):
                return True
            if isinstance(value, ast.Dict):
                return any(map(_is_task, value.values))
            if isinstance(value, ast.DictComp):
                return _is_task(value.value)
            return bool(_whole_names_in(value) & state.containers)

        for root in _event_roots(kind, node):
            for sub in _own_nodes(root):
                if isinstance(sub, ast.Await):
                    done |= self._settled_by(sub.value, graph)
            before = {name: state.held(frozenset({name})) for name in tasks | containers}
            for name, held in before.items():
                if name not in bound:
                    _define(name, self._rebind(held, root, graph))
            for sub in _own_nodes(root):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    owner = _target_names(sub.func.value)
                    if sub.func.attr in _ADD_METHODS and any(
                        _is_task(arg) or _holds_tasks(arg) for arg in sub.args
                    ):
                        containers |= owner
                        done -= owner
                        added = [_whole_names_in(arg) for arg in sub.args]
                        for name in owner:
                            # Names that made up the collection now need the added tasks too.
                            held = frozenset(alt for holder, alt in holders if holder == name)
                            if all(added):
                                _define(name, frozenset(alt.union(*added) for alt in held))
                            else:
                                _define(name, frozenset())
            tasks -= bound
            containers -= bound
            done -= bound
            for targets, value in _assignments(root):
                for target in targets:
                    names = _target_names(target)
                    source: Names = _whole_names_in(value)
                    waited = (
                        _waited(value.value, graph.mod) if isinstance(value, ast.Await) else None
                    )
                    if waited is not None:
                        source = _whole_names_in(waited)
                        if isinstance(target, ast.Tuple) and len(target.elts) == 2 and source:
                            finished, names = map(_target_names, target.elts)
                            containers |= names | finished
                            done |= finished
                    elif isinstance(target, ast.Tuple):
                        continue
                    elif _is_task(value):
                        tasks |= names
                        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                            source |= _whole_names_in(value.func.value) & graph.group_vars
                    elif _holds_tasks(value):
                        containers |= names
                    if source and source <= state.done:
                        done |= names
                    for name in names:
                        held = state.held(source) if source else frozenset()
                        _define(name, frozenset(alt for alt in held if not alt & bound))
        if kind == "loop_head" and isinstance(node, (ast.For, ast.AsyncFor)):
            source = _whole_names_in(node.iter)
            target = node.target
            if _method(node.iter) == "items" and isinstance(target, ast.Tuple):
                target = target.elts[-1]
            tasks -= bound
            done -= bound
            if _holds_tasks(node.iter):
                tasks |= _target_names(target)
                if source <= state.done and source:
                    done |= _target_names(target)
            for name in _target_names(target):
                _define(name, state.held(source) if source else frozenset())
        return _State(
            holders=frozenset(
                item for item in holders if item[0] in tasks or item[0] in containers
            ),
            tasks=frozenset(tasks) | self.declared_tasks,
            containers=frozenset(containers) | self.declared_containers,
            done=frozenset(done),
            facts=_kill_facts(state.facts, bound),
        )

    def _states(self) -> dict[tuple[int, int], _State]:
        """Return the state before each reachable event, joined over all incoming paths."""
        cfg = self.graph.cfg
        entries: dict[int, _State] = {
            cfg.entry_id: _State(
                tasks=self.declared_tasks,
                containers=self.declared_containers,
            )
        }
        before: dict[tuple[int, int], _State] = {}
        queue = deque([cfg.entry_id])

        def _flow(succ: int, state: _State) -> None:
            old = entries.get(succ)
            new = state
            if old is not None:
                new = _State(
                    holders=old.holders | state.holders,
                    tasks=old.tasks | state.tasks,
                    containers=old.containers | state.containers,
                    done=old.done & state.done,
                    facts=old.facts & state.facts,
                )
            if new != old:
                entries[succ] = new
                queue.append(succ)

        while queue:
            bid = queue.popleft()
            state = entries[bid]
            block = cfg.blocks[bid]
            handlers = [succ for succ in block.succs if (bid, succ) in cfg.exc_edges]
            normal = [succ for succ in block.succs if (bid, succ) not in cfg.exc_edges]
            test: ast.AST | None = None
            for pos, (kind, node) in enumerate(block.events):
                before[bid, pos] = state
                roots = _event_roots(kind, node)
                awaits = [sub for sub in _own_nodes(*roots) if isinstance(sub, ast.Await)]
                if awaits or isinstance(node, ast.Raise):
                    # A task that is awaited directly is finished even if the await raises.
                    direct = _NO_NAMES.union(
                        *(_target_names(sub.value) for sub in awaits),
                        *(
                            _target_names(sub.value.args[0])
                            for sub in awaits
                            if isinstance(sub.value, ast.Call)
                            and sub.value.args
                            and _resolve(sub.value.func, self.graph.mod) == "asyncio.wait_for"
                        ),
                    )
                    for succ in _raise_targets(self.graph, bid, node):
                        _flow(succ, replace(state, done=state.done | direct))
                state = self._transfer(state, kind, node)
                test = node.test if isinstance(node, ast.While) else node
                if kind not in {"if_test", "loop_head"} or not isinstance(test, ast.expr):
                    test = None
            for succ in handlers:
                _flow(succ, state)
            for idx, succ in enumerate(normal):
                facts, done = state.facts, state.done
                if isinstance(test, ast.expr) and idx < 2:
                    facts |= _facts(test, idx == 0)
                    positive = test
                    outcome = idx == 0
                    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                        positive, outcome = test.operand, not outcome
                    if (
                        outcome
                        and isinstance(positive, ast.Call)
                        and isinstance(positive.func, ast.Attribute)
                        and positive.func.attr == "done"
                    ):
                        done |= _target_names(positive.func.value)
                _flow(succ, replace(state, done=done, facts=facts))
        return before

    def _cancels(self, kind: str, node: ast.AST) -> Iterator[tuple[ast.Call, str, ast.expr | None]]:
        """Yield `(call, task name, iterable)` for each `name.cancel()` evaluated by an event."""
        roots = _event_roots(kind, node)
        iterables: dict[int, ast.expr] = {}
        for sub in _own_nodes(*roots):
            if isinstance(sub, _COMPREHENSIONS):
                element = _target_names(sub.generators[0].target)
                for call in _own_nodes(sub.elt):
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and _target_names(call.func.value) == element
                    ):
                        iterables[id(call)] = sub.generators[0].iter
        for sub in _own_nodes(*roots):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "cancel"
                and isinstance(sub.func.value, ast.Name)
            ):
                yield sub, sub.func.value.id, iterables.get(id(sub))

    def unsettled(self) -> list[CancelledTask]:
        """Return the `cancel()` calls that leave a task unsettled on some path."""
        found: dict[int, CancelledTask] = {}
        try:
            states = self._states()
        except _TooManyAlternatives:
            return []
        for (bid, pos), state in states.items():
            kind, node = self.graph.cfg.blocks[bid].events[pos]
            for call, name, iterable in self._cancels(kind, node):
                names = _names_in(iterable) if iterable is not None else frozenset({name})
                known = state.containers if iterable is not None else state.tasks
                if not names or not names <= known or names <= state.done:
                    continue
                self.graph.settled_seen = False
                # The enclosing scope owns the tasks of a collection that it shares.
                shared = self.graph.captured_names & state.containers
                try:
                    held = state.held(names)
                    if any(alt <= shared for alt in held):
                        continue
                    escapes = self._escapes(self.graph, (bid, pos), held, state.facts)
                except _TooManyAlternatives:
                    continue
                if escapes:
                    found[id(call)] = CancelledTask(call, name, self.graph.settled_seen)
        return list(found.values())
