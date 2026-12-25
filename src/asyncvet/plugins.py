"""Custom AST rule schema validation, AST evaluation, and entry-point plugin discovery."""

from __future__ import annotations

import ast
import importlib.metadata
import io
import re
import tokenize
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from asyncvet.config import AsyncVetConfig, LineSuppressions
from asyncvet.indexer import ModuleInfo, ProjectIndex, expr_to_dotted, extract_snippet
from asyncvet.models import (
    Category,
    Diagnostic,
    Location,
    RuleSpec,
    Severity,
    compute_fingerprint,
)

RuleMeta = RuleSpec

_CUSTOM_RULE_ID_PATTERN = re.compile(r"^[A-Z]{2,10}\d{3,4}$")
_RESERVED_BUILTIN_PREFIX_PATTERN = re.compile(r"^AV\d+$")
_ANY_RULE_ID_RE = re.compile(r"\b[A-Z]{2,10}\d{3,4}\b", re.IGNORECASE)
_ASYNCVET_IGNORE_RE = re.compile(
    r"#\s*asyncvet\s*:\s*ignore(?:\s*\[([^\]]+)\])?",
    re.IGNORECASE,
)
_NOQA_RE = re.compile(
    r"#\s*noqa(?:\s*:\s*([^\r\n#]+))?",
    re.IGNORECASE,
)

_ALLOWED_CUSTOM_RULE_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "name",
        "severity",
        "message",
        "calls",
        "async_only",
        "async-only",
        "suggestion",
        "category",
    }
)


class PluginConfigError(ValueError):
    """Raised when custom rule or plugin configuration is invalid."""


@dataclass(frozen=True, slots=True)
class CustomRuleSpec:
    """Validated user-defined AST call-matching rule."""

    id: str
    name: str
    severity: Severity
    message: str
    calls: tuple[str, ...]
    async_only: bool = True
    suggestion: str = ""
    category: Category = Category.BLOCKING_IO

    def to_rule_spec(self) -> RuleSpec:
        """Convert this custom rule into a `RuleSpec` for unified reporting."""
        calls_preview = ", ".join(self.calls)
        return RuleSpec(
            id=self.id,
            name=self.name,
            severity=self.severity,
            category=self.category,
            summary=self.message,
            explanation=f"Custom rule `{self.id}` matching calls to: {calls_preview}.",
            bad_example=f"{self.calls[0]}(...)",
            good_example=self.suggestion or f"# Avoid calling {self.calls[0]} directly.",
        )


@dataclass(frozen=True, slots=True)
class PluginContext:
    """Read-only context passed to `AsyncVetPlugin.analyze_module`."""

    module: ModuleInfo
    project_index: ProjectIndex
    config: AsyncVetConfig


@runtime_checkable
class AsyncVetPlugin(Protocol):
    """Protocol for third-party static analysis plugins loaded via entry points."""

    @property
    def name(self) -> str:
        """Human-readable unique plugin identifier."""
        ...

    def rules(self) -> Sequence[RuleSpec]:
        """Return rule metadata provided by this plugin."""
        ...

    def analyze_module(self, context: PluginContext) -> Sequence[Diagnostic]:
        """Inspect *context.module* and return any plugin diagnostics."""
        ...


def _parse_severity(raw: Any, rule_id: str) -> Severity:
    if isinstance(raw, Severity):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise PluginConfigError(
            f"Custom rule {rule_id!r} field 'severity' must be 'info', 'warning', or 'error'."
        )
    try:
        return Severity(raw.strip().lower())
    except ValueError as exc:
        raise PluginConfigError(
            f"Custom rule {rule_id!r} has invalid severity {raw!r}; "
            "expected 'info', 'warning', or 'error'."
        ) from exc


def _parse_category(raw: Any, rule_id: str) -> Category:
    if raw is None:
        return Category.BLOCKING_IO
    if isinstance(raw, Category):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        raise PluginConfigError(
            f"Custom rule {rule_id!r} field 'category' must be a valid Category string."
        )
    normalized = raw.strip().lower().replace("_", "-")
    try:
        return Category(normalized)
    except ValueError as exc:
        valid = ", ".join(c.value for c in Category)
        raise PluginConfigError(
            f"Custom rule {rule_id!r} has invalid category {raw!r}; expected one of: {valid}."
        ) from exc


def _parse_non_empty_str(raw: Any, field_name: str, rule_id: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise PluginConfigError(
            f"Custom rule {rule_id!r} field '{field_name}' must be a non-empty string."
        )
    return raw.strip()


def _parse_calls(raw: Any, rule_id: str) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise PluginConfigError(
            f"Custom rule {rule_id!r} field 'calls' must be a non-empty list of strings."
        )
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise PluginConfigError(
                f"Custom rule {rule_id!r} field 'calls' must contain only non-empty strings."
            )
        cleaned.append(item.strip())
    return tuple(dict.fromkeys(cleaned))


def parse_custom_rules(raw_rules: Any) -> tuple[CustomRuleSpec, ...]:
    """Validate and parse `[[tool.asyncvet.custom_rules]]` entries into `CustomRuleSpec`."""
    if raw_rules is None:
        return ()
    if not isinstance(raw_rules, (list, tuple)):
        raise PluginConfigError(
            "Configuration 'custom_rules' must be a list of custom rule tables."
        )

    parsed: list[CustomRuleSpec] = []
    seen_ids: set[str] = set()

    for idx, entry in enumerate(raw_rules):
        if not isinstance(entry, Mapping):
            raise PluginConfigError(f"Custom rule entry at index {idx} must be a mapping/table.")

        unknown_keys = set(entry.keys()) - _ALLOWED_CUSTOM_RULE_KEYS
        if unknown_keys:
            unknown_list = ", ".join(sorted(str(k) for k in unknown_keys))
            raise PluginConfigError(
                f"Custom rule entry at index {idx} contains unknown key(s): {unknown_list}."
            )

        raw_id = entry.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise PluginConfigError(
                f"Custom rule entry at index {idx} field 'id' must be a non-empty string."
            )
        rule_id = raw_id.strip()
        if not _CUSTOM_RULE_ID_PATTERN.fullmatch(rule_id):
            raise PluginConfigError(
                f"Custom rule id {rule_id!r} must match '^[A-Z]{{2,10}}\\d{{3,4}}$' "
                "(for example, 'CORP001')."
            )
        if _RESERVED_BUILTIN_PREFIX_PATTERN.fullmatch(rule_id):
            raise PluginConfigError(
                f"Custom rule id {rule_id!r} collides with the reserved built-in 'AV' namespace."
            )
        if rule_id in seen_ids:
            raise PluginConfigError(f"Duplicate custom rule id {rule_id!r}.")
        seen_ids.add(rule_id)

        name = _parse_non_empty_str(entry.get("name"), "name", rule_id)
        severity = _parse_severity(entry.get("severity"), rule_id)
        message = _parse_non_empty_str(entry.get("message"), "message", rule_id)
        calls = _parse_calls(entry.get("calls"), rule_id)

        if "async_only" in entry and "async-only" in entry:
            raise PluginConfigError(
                f"Custom rule {rule_id!r} cannot specify both 'async_only' and 'async-only'."
            )
        async_only_raw = (
            entry["async_only"] if "async_only" in entry else entry.get("async-only", True)
        )
        if not isinstance(async_only_raw, bool):
            raise PluginConfigError(
                f"Custom rule {rule_id!r} field 'async_only' must be a strict boolean."
            )

        suggestion_raw = entry.get("suggestion", "")
        if not isinstance(suggestion_raw, str):
            raise PluginConfigError(f"Custom rule {rule_id!r} field 'suggestion' must be a string.")

        category = _parse_category(entry.get("category"), rule_id)

        parsed.append(
            CustomRuleSpec(
                id=rule_id,
                name=name,
                severity=severity,
                message=message,
                calls=calls,
                async_only=async_only_raw,
                suggestion=suggestion_raw.strip(),
                category=category,
            )
        )

    return tuple(parsed)


def parse_custom_inline_suppressions(source: str) -> LineSuppressions:
    """Parse `# asyncvet: ignore[...]` and `# noqa: ...` comments for built-in and custom IDs."""
    lowered = source.lower()
    if "asyncvet" not in lowered and "noqa" not in lowered:
        return LineSuppressions(frozenset(), {})

    ignore_all: set[int] = set()
    by_line: dict[int, set[str]] = {}

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            comment = tok.string
            line = tok.start[0]

            av_match = _ASYNCVET_IGNORE_RE.search(comment)
            if av_match:
                bracket = av_match.group(1)
                if bracket is None:
                    ignore_all.add(line)
                else:
                    ids = {m.upper() for m in _ANY_RULE_ID_RE.findall(bracket)}
                    if ids:
                        by_line.setdefault(line, set()).update(ids)
                continue

            noqa_match = _NOQA_RE.search(comment)
            if noqa_match:
                codes = noqa_match.group(1)
                if codes is not None:
                    ids = {m.upper() for m in _ANY_RULE_ID_RE.findall(codes)}
                    if ids:
                        by_line.setdefault(line, set()).update(ids)
    except (tokenize.TokenError, IndentationError):
        pass

    return LineSuppressions(
        ignore_all_lines=frozenset(ignore_all),
        ignore_rules_by_line={k: frozenset(v) for k, v in by_line.items()},
    )


def is_custom_rule_suppressed(
    source: str,
    line: int,
    rule_id: str,
    suppressions: LineSuppressions | None = None,
) -> bool:
    """Return True if *rule_id* is suppressed on 1-based *line* via comments or *suppressions*."""
    if suppressions is not None and suppressions.is_suppressed(line, rule_id):
        return True
    if not source:
        return False
    return parse_custom_inline_suppressions(source).is_suppressed(line, rule_id)


def _resolve_relative_module(
    current_module: str,
    target: str | None,
    level: int,
    *,
    is_package_init: bool,
) -> str:
    if level == 0:
        return target or ""
    parts = current_module.split(".") if current_module else []
    drop = max(level - 1, 0) if is_package_init else level
    prefix = parts[: len(parts) - drop] if len(parts) >= drop else []
    if target:
        return ".".join([*prefix, target]) if prefix else target
    return ".".join(prefix)


# A name bound to an unknown value must hide any imported name it replaced.
_Bindings = dict[str, str | None]


def _function_bindings(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> tuple[set[str], set[str]]:
    """Find locals before visiting calls. A later store also hides an outer name."""
    args = node.args
    local = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    for arg in (args.vararg, args.kwarg):
        if arg:
            local.add(arg.arg)
    declared_global: set[str] = set()
    nonlocal_names: set[str] = set()
    todo: list[ast.AST] = [node.body] if isinstance(node, ast.Lambda) else list(node.body)
    while todo:
        child = todo.pop()
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(child.name)
            todo.extend(child.decorator_list)
            if isinstance(child, ast.ClassDef):
                todo.extend((*child.bases, *child.keywords))
                continue
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo.extend(child.args.defaults)
            todo.extend(d for d in child.args.kw_defaults if d is not None)
            continue
        if isinstance(child, ast.comprehension):
            # The target belongs to the comprehension, walrus stores do not.
            todo.extend((child.iter, *child.ifs))
            continue
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            local.add(child.id)
        elif isinstance(child, ast.alias):
            local.add(child.asname or child.name.split(".")[0])
        elif isinstance(child, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and child.name:
            local.add(child.name)
        elif isinstance(child, ast.MatchMapping) and child.rest:
            local.add(child.rest)
        elif isinstance(child, ast.Global):
            declared_global.update(child.names)
        elif isinstance(child, ast.Nonlocal):
            nonlocal_names.update(child.names)
        todo.extend(ast.iter_child_nodes(child))
    return local - declared_global - nonlocal_names, declared_global


def _resolve_target(raw: str, bindings: _Bindings) -> str | None:
    head, dot, tail = raw.partition(".")
    target = bindings.get(head)
    return target + dot + tail if target else None


def _call_candidates(raw: str, bindings: _Bindings, module: str) -> tuple[str, ...]:
    resolved = _resolve_target(raw, bindings)
    if resolved:
        return (resolved,)
    if raw.partition(".")[0] in bindings:
        # An unknown receiver can match a bare rule, never a qualified one.
        return (raw.rsplit(".", 1)[-1],)
    return (raw, f"{module}.{raw}") if module else (raw,)


def _match_rule_pattern(candidates: tuple[str, ...], patterns: tuple[str, ...]) -> str | None:
    for cand in candidates:
        for pattern in patterns:
            if cand == pattern or cand.endswith(f".{pattern}"):
                return cand
    return None


class _CustomRuleVisitor(ast.NodeVisitor):
    """Scope-aware AST evaluator for custom call rules (zero target execution)."""

    def __init__(
        self,
        module_info: ModuleInfo,
        rel_path: str,
        rules: Sequence[CustomRuleSpec],
        suppressions: LineSuppressions | None,
        custom_suppressions: LineSuppressions,
        suppression_hits: list[tuple[str, int, str]] | None = None,
    ) -> None:
        self.module_info = module_info
        self.rel_path = rel_path
        self.rules = rules
        self.suppressions = suppressions
        self.custom_suppressions = custom_suppressions
        self.suppression_hits = suppression_hits
        self.diagnostics: list[Diagnostic] = []
        self._occ_tracker: dict[tuple[str, str, str, str, str], int] = {}

        self._in_async = False
        self._scope_stack: list[str] = [module_info.module_name] if module_info.module_name else []
        self._globals: _Bindings = {**module_info.imports, **module_info.module_var_types}
        self._bindings = self._globals
        self._class_parent: _Bindings | None = None
        self._walrus_parent: _Bindings | None = None

    @contextmanager
    def _scope(self, *, is_class: bool = False, comprehension: bool = False) -> Iterator[None]:
        parent, class_parent = self._bindings, self._class_parent
        walrus_parent = self._walrus_parent
        # A method does not close over names in the class dictionary.
        enclosing = parent if class_parent is None else class_parent
        self._bindings = enclosing.copy()
        self._class_parent = enclosing if is_class else None
        self._walrus_parent = None
        if comprehension:
            self._walrus_parent = parent if walrus_parent is None else walrus_parent
        try:
            yield
        finally:
            self._bindings, self._class_parent = parent, class_parent
            self._walrus_parent = walrus_parent

    def _enclosing_qualname(self) -> str:
        return ".".join(self._scope_stack)

    def _is_suppressed(self, line: int, rule_id: str) -> bool:
        if self.suppressions is not None and self.suppressions.is_suppressed(line, rule_id):
            return True
        return self.custom_suppressions.is_suppressed(line, rule_id)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self._bindings[bound] = alias.name if alias.asname else alias.name.split(".")[0]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base_mod = _resolve_relative_module(
            self.module_info.module_name,
            node.module,
            node.level,
            is_package_init=(self.module_info.file.name == "__init__.py"),
        )
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            self._bindings[bound] = f"{base_mod}.{alias.name}" if base_mod else alias.name

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bindings[node.id] = None

    def _value_target(self, value: ast.expr) -> str | None:
        # Track explicit aliases and the existing simple constructor inference.
        expr = value.func if isinstance(value, ast.Call) else value
        if isinstance(expr, (ast.Name, ast.Attribute)):
            raw = expr_to_dotted(expr)
            if raw:
                resolved = _resolve_target(raw, self._bindings)
                if resolved:
                    return resolved
                # A function may construct a module-level class declared below it.
                qualified = f"{self.module_info.module_name}.{raw}"
                if (
                    isinstance(value, ast.Call)
                    and raw.partition(".")[0] not in self._bindings
                    and qualified in self.module_info.classes
                ):
                    return qualified
        return None

    def _bind(self, target: ast.expr, value: str | None) -> None:
        if isinstance(target, ast.Name):
            self._bindings[target.id] = value
        else:
            self.visit(target)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        value = self._value_target(node.value)
        for target in node.targets:
            self._bind(target, value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            self._bind(node.target, self._value_target(node.value))

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        # The right-hand side still sees the binding that the target replaces.
        if not isinstance(node.target, ast.Name):
            self.visit(node.target)
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self._bindings[node.target.id] = None

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        value = self._value_target(node.value)
        self._bind(node.target, value)
        # Comprehensions bind walrus targets in the enclosing scope but may run zero times.
        if (
            self._walrus_parent is not None
            and isinstance(node.target, ast.Name)
            and self._walrus_parent.get(node.target.id) != value
        ):
            self._walrus_parent[node.target.id] = None

    def visit_withitem(self, node: ast.withitem) -> None:
        self.visit(node.context_expr)
        if node.optional_vars is not None:
            value = node.context_expr
            self._bind(
                node.optional_vars,
                self._value_target(value) if isinstance(value, ast.Call) else None,
            )

    def _merge(self, other: _Bindings) -> None:
        """Keep a target only when both paths agree on it."""
        for name in self._bindings.keys() | other.keys():
            if self._bindings.get(name) != other.get(name):
                self._bindings[name] = None

    def _visit_all(self, nodes: Sequence[ast.AST]) -> None:
        for node in nodes:
            self.visit(node)

    def visit_If(self, node: ast.If | ast.IfExp) -> None:
        self.visit(node.test)
        before = self._bindings
        self._bindings = before.copy()
        self._visit_all(node.body if isinstance(node, ast.If) else [node.body])
        taken, self._bindings = self._bindings, before
        self._visit_all(node.orelse if isinstance(node, ast.If) else [node.orelse])
        self._merge(taken)

    visit_IfExp = visit_If

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.visit(node.values[0])
        exits: list[_Bindings] = []
        for value in node.values[1:]:
            exits.append(self._bindings.copy())
            self.visit(value)
        for bindings in exits:
            self._merge(bindings)

    def visit_Match(self, node: ast.Match) -> None:
        self.visit(node.subject)
        before = self._bindings
        last = node.cases[-1]
        exhaustive = (
            last.guard is None
            and isinstance(last.pattern, ast.MatchAs)
            and last.pattern.pattern is None
        )
        exits: list[_Bindings] = [] if exhaustive else [before.copy()]
        for case in node.cases:
            self._bindings = before.copy()
            for pattern in ast.walk(case.pattern):
                if isinstance(pattern, (ast.MatchAs, ast.MatchStar)) and pattern.name:
                    self._bindings[pattern.name] = None
                elif isinstance(pattern, ast.MatchMapping) and pattern.rest:
                    self._bindings[pattern.rest] = None
            if case.guard:
                self.visit(case.guard)
            self._visit_all(case.body)
            exits.append(self._bindings)
        self._bindings = before
        before.update(exits[0])
        for bindings in exits[1:]:
            self._merge(bindings)

    def visit_For(self, node: ast.For | ast.AsyncFor | ast.While) -> None:
        self.visit(node.test if isinstance(node, ast.While) else node.iter)
        before = self._bindings.copy()
        if not isinstance(node, ast.While):
            self.visit(node.target)
        self._visit_all(node.body)
        self._merge(before)
        self._visit_all(node.orelse)

    visit_AsyncFor = visit_For
    visit_While = visit_For

    def visit_Try(self, node: ast.Try | ast.TryStar) -> None:
        before = self._bindings.copy()
        self._visit_all(node.body)
        after = self._bindings.copy()
        self._visit_all(node.orelse)
        for handler in node.handlers:
            success = self._bindings
            self._bindings = before.copy()
            self._merge(after)
            if handler.type:
                self.visit(handler.type)
            if handler.name:
                self._bindings[handler.name] = None
            self._visit_all(handler.body)
            if handler.name:
                self._bindings[handler.name] = None
            failed, self._bindings = self._bindings, success
            self._merge(failed)
        self._visit_all(node.finalbody)

    visit_TryStar = visit_Try

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        if not isinstance(node, ast.Lambda):
            self._visit_all(node.decorator_list)
        self._visit_all(node.args.defaults)
        for default in node.args.kw_defaults:
            if default is not None:
                self.visit(default)
        if not isinstance(node, ast.Lambda):
            self._bindings[node.name] = self._enclosing_qualname() + "." + node.name
            self._scope_stack.append(node.name)

        was_async = self._in_async
        self._in_async = isinstance(node, ast.AsyncFunctionDef)
        with self._scope():
            local, declared_global = _function_bindings(node)
            self._bindings.update(dict.fromkeys(local))
            for name in declared_global:
                self._bindings[name] = self._globals.get(name)
            if isinstance(node, ast.Lambda):
                self.visit(node.body)
            else:
                self._visit_all(node.body)
                self._scope_stack.pop()
        self._in_async = was_async

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_all(node.decorator_list)
        self._visit_all(node.bases)
        self._visit_all(node.keywords)
        was_async = self._in_async
        self._scope_stack.append(node.name)
        self._in_async = False
        with self._scope(is_class=True):
            self._visit_all(node.body)
        self._scope_stack.pop()
        self._in_async = was_async
        self._bindings[node.name] = self._enclosing_qualname() + "." + node.name

    def visit_ListComp(
        self, node: ast.ListComp | ast.GeneratorExp | ast.SetComp | ast.DictComp
    ) -> None:
        # Only the outermost iterable runs in the surrounding scope.
        self.visit(node.generators[0].iter)
        with self._scope(comprehension=True):
            for i, gen in enumerate(node.generators):
                if i:
                    self.visit(gen.iter)
                self.visit(gen.target)
                self._visit_all(gen.ifs)
            if isinstance(node, ast.DictComp):
                self.visit(node.key)
                self.visit(node.value)
            else:
                self.visit(node.elt)

    visit_DictComp = visit_ListComp
    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_Call(self, node: ast.Call) -> None:
        raw_dotted = expr_to_dotted(node.func)
        if raw_dotted:
            candidates = _call_candidates(raw_dotted, self._bindings, self.module_info.module_name)
            enclosing = self._enclosing_qualname()
            for rule in self.rules:
                if rule.async_only and not self._in_async:
                    continue
                matched = _match_rule_pattern(candidates, rule.calls)
                if matched is None:
                    continue
                if self._is_suppressed(node.lineno, rule.id):
                    if self.suppression_hits is not None:
                        self.suppression_hits.append((self.rel_path, node.lineno, rule.id))
                    continue
                expression = extract_snippet(self.module_info.lines, node, raw_dotted)
                norm_expr = " ".join(expression.split())
                occ_key = (self.rel_path, enclosing, rule.id, matched, norm_expr)
                occ_index = self._occ_tracker.get(occ_key, 0)
                self._occ_tracker[occ_key] = occ_index + 1

                loc = Location(
                    file=self.module_info.file,
                    line=node.lineno,
                    col=node.col_offset + 1,
                    end_line=node.end_lineno,
                    end_col=getattr(node, "end_col_offset", None),
                )
                fingerprint = compute_fingerprint(
                    self.rel_path,
                    rule.id,
                    matched,
                    expression,
                    enclosing_qualname=enclosing,
                    occurrence_index=occ_index,
                )
                self.diagnostics.append(
                    Diagnostic(
                        rule_id=rule.id,
                        rule_name=rule.name,
                        message=rule.message,
                        severity=rule.severity,
                        category=rule.category,
                        location=loc,
                        symbol=matched,
                        suggestion=rule.suggestion or None,
                        fingerprint=fingerprint,
                        enclosing_qualname=enclosing,
                        occurrence_index=occ_index,
                    )
                )

        self.generic_visit(node)


def evaluate_custom_rules(
    tree: ast.Module | None,
    rel_path: str,
    module_info: ModuleInfo,
    custom_rules: Sequence[CustomRuleSpec],
    *,
    suppressions: LineSuppressions | None = None,
    config: AsyncVetConfig | None = None,
    suppression_hits: list[tuple[str, int, str]] | None = None,
) -> list[Diagnostic]:
    """Evaluate *custom_rules* against *tree* without executing target Python code."""
    if tree is None or not custom_rules:
        return []

    active_rules = [
        rule for rule in custom_rules if config is None or config.is_rule_enabled(rule.id, rel_path)
    ]
    if not active_rules:
        return []

    active_suppressions = suppressions if suppressions is not None else module_info.suppressions
    custom_suppressions = parse_custom_inline_suppressions(module_info.source)

    visitor = _CustomRuleVisitor(
        module_info=module_info,
        rel_path=rel_path,
        rules=active_rules,
        suppressions=active_suppressions,
        custom_suppressions=custom_suppressions,
        suppression_hits=suppression_hits,
    )
    visitor.visit(tree)
    visitor.diagnostics.sort(key=lambda d: d.sort_key())
    return visitor.diagnostics


def _extract_entry_points(group: str) -> Sequence[Any]:
    raw: Any = importlib.metadata.entry_points(group=group)
    if isinstance(raw, Mapping):
        return tuple(raw.get(group, ()))
    if hasattr(raw, "__iter__"):
        return tuple(raw)
    return ()


def discover_plugins(
    group: str = "asyncvet.plugins",
) -> tuple[tuple[AsyncVetPlugin, ...], tuple[str, ...]]:
    """Discover `AsyncVetPlugin` implementations via entry points with per-plugin isolation."""
    plugins: list[AsyncVetPlugin] = []
    warnings: list[str] = []

    try:
        entries = _extract_entry_points(group)
    except Exception as exc:
        return (), (f"Failed to query entry_points group {group!r}: {exc}",)

    for entry in entries:
        ep_name = str(getattr(entry, "name", repr(entry)))
        try:
            loaded = entry.load()
        except Exception as exc:
            warnings.append(f"Failed to load plugin {ep_name!r}: {exc}")
            continue

        instance: Any = loaded
        if isinstance(loaded, type) or (
            callable(loaded) and not isinstance(loaded, AsyncVetPlugin)
        ):
            try:
                instance = loaded()
            except Exception as exc:
                warnings.append(f"Failed to instantiate plugin {ep_name!r}: {exc}")
                continue

        if not isinstance(instance, AsyncVetPlugin):
            warnings.append(f"Plugin {ep_name!r} does not satisfy the AsyncVetPlugin protocol.")
            continue

        plugin_name = getattr(instance, "name", None)
        if not isinstance(plugin_name, str) or not plugin_name.strip():
            warnings.append(
                f"Plugin {ep_name!r} has invalid 'name' attribute (expected non-empty str)."
            )
            continue

        plugins.append(instance)

    return tuple(plugins), tuple(warnings)


def run_plugins_on_module(
    plugins: Sequence[AsyncVetPlugin],
    context: PluginContext,
) -> tuple[list[Diagnostic], list[str]]:
    """Execute *plugins* on *context* with per-plugin exception isolation."""
    diagnostics: list[Diagnostic] = []
    warnings: list[str] = []

    if not plugins:
        return diagnostics, warnings

    custom_suppressions = parse_custom_inline_suppressions(context.module.source)

    for plugin in plugins:
        plugin_name = getattr(plugin, "name", repr(plugin))
        try:
            produced: Any = plugin.analyze_module(context)
            if produced is None:
                continue
            for diag in produced:
                if not isinstance(diag, Diagnostic):
                    raise TypeError(f"Expected Diagnostic instance, got {type(diag).__name__}.")
                if not context.config.is_rule_enabled(diag.rule_id, context.module.rel_posix):
                    continue
                if context.module.suppressions.is_suppressed(
                    diag.location.line, diag.rule_id
                ) or custom_suppressions.is_suppressed(diag.location.line, diag.rule_id):
                    continue
                diagnostics.append(diag)
        except Exception as exc:
            warnings.append(f"Plugin {plugin_name!r} failed on {context.module.rel_posix}: {exc}")

    diagnostics.sort(key=lambda d: d.sort_key())
    return diagnostics, warnings
