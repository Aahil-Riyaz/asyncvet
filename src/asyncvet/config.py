"""Configuration loading and tokenizer-safe inline suppression parsing."""

from __future__ import annotations

import fnmatch
import io
import json
import re
import tokenize
import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from asyncvet.models import Severity
from asyncvet.stability import resolve_rule_id

if TYPE_CHECKING:
    from asyncvet.plugins import CustomRuleSpec

DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".asyncvet_cache",
    "build",
    "dist",
    "node_modules",
)

DEFAULT_MAX_DEPTH = 8
DEFAULT_MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024  # 2 MiB

_RULE_ID_RE = re.compile(r"\bAV\d{3}\b", re.IGNORECASE)
_ANY_ASYNCVET_RULE_ID_RE = re.compile(r"\b[A-Z]{2,10}\d{3,4}\b", re.IGNORECASE)
_ASYNCVET_IGNORE_RE = re.compile(
    r"#\s*asyncvet\s*:\s*ignore(?:\s*\[([^\]]+)\])?",
    re.IGNORECASE,
)
_NOQA_RE = re.compile(
    r"#\s*noqa(?:\s*:\s*([^\r\n#]+))?",
    re.IGNORECASE,
)


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


@lru_cache(maxsize=256)
def _normalized_rules(rules: tuple[str, ...]) -> frozenset[str]:
    """Keep repeated rule normalization bounded and keyed by current values."""
    return frozenset(resolve_rule_id(rule) for rule in rules)


@dataclass(frozen=True, slots=True)
class AsyncVetConfig:
    """Runtime configuration for static analysis."""

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = DEFAULT_EXCLUDES
    select: tuple[str, ...] = ()
    ignore: tuple[str, ...] = ()
    per_file_ignores: dict[str, tuple[str, ...]] = field(default_factory=dict)
    max_depth: int = DEFAULT_MAX_DEPTH
    fail_on: Severity = Severity.WARNING
    extra_blocking_calls: tuple[str, ...] = ()
    safe_calls: tuple[str, ...] = ()
    offload_functions: tuple[str, ...] = ()
    offload_wrappers: dict[str, int | str] = field(default_factory=dict)
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES
    cache_dir: str = ".asyncvet_cache"
    use_cache: bool = False
    jobs: int | str = 1
    custom_rules: tuple[CustomRuleSpec, ...] = ()
    enable_plugins: bool = False
    warn_unused_ignores: bool = False
    baseline: str | None = None
    cancellation_boundaries: tuple[str, ...] = ()

    def is_rule_enabled(self, rule_id: str, rel_posix_path: str) -> bool:
        """Return True if *rule_id* is active for *rel_posix_path*."""
        rule_upper = resolve_rule_id(rule_id)
        if self.select and rule_upper not in _normalized_rules(tuple(self.select)):
            return False
        if self.ignore and rule_upper in _normalized_rules(tuple(self.ignore)):
            return False
        for pattern, rules in self.per_file_ignores.items():
            if fnmatch.fnmatch(rel_posix_path, pattern) and (
                "*" in rules or rule_upper in _normalized_rules(tuple(rules))
            ):
                return False
        return True

    def is_excluded(self, rel_posix_path: str, name: str) -> bool:
        """Return True if *rel_posix_path* or path component *name* matches excludes."""
        for pattern in self.exclude:
            if name == pattern or fnmatch.fnmatch(rel_posix_path, pattern):
                return True
            if any(fnmatch.fnmatch(part, pattern) for part in rel_posix_path.split("/")):
                return True
        return False

    def effective_offload_map(self) -> dict[str, int | str]:
        """Return merged map of custom offload callables -> positional arg index or kwarg name."""
        merged: dict[str, int | str] = {}
        for entry in self.offload_functions:
            name, target = parse_offload_spec(entry)
            merged[name] = target
        merged.update(self.offload_wrappers)
        return merged

    def serialized_offloads(self) -> tuple[str, ...]:
        """Return deterministic string specs for caching and worker IPC."""
        merged = self.effective_offload_map()
        out: list[str] = []
        for name in sorted(merged):
            target = merged[name]
            out.append(name if target == 0 else f"{name}:{target}")
        return tuple(out)

    def serialized_custom_rules(self) -> tuple[str, ...]:
        """Return deterministic string specs for custom rules (for cache invalidation)."""
        if not self.custom_rules:
            return ()
        return tuple(
            json.dumps(
                {
                    "id": rule.id,
                    "name": rule.name,
                    "severity": rule.severity.value,
                    "message": rule.message,
                    "calls": list(rule.calls),
                    "async_only": rule.async_only,
                    "suggestion": rule.suggestion,
                    "category": rule.category.value,
                },
                sort_keys=True,
            )
            for rule in sorted(self.custom_rules, key=lambda r: r.id)
        )


def parse_offload_spec(entry: str) -> tuple[str, int | str]:
    """Parse an offload entry (`name`, `name:1`, or `name:func`) into `(name, index_or_kw)`."""
    text = entry.strip()
    if ":" not in text:
        return text, 0
    name, raw_target = text.rsplit(":", 1)
    name = name.strip()
    raw_target = raw_target.strip()
    if not name or not raw_target:
        return text, 0
    if raw_target.isdigit():
        return name, int(raw_target)
    return name, raw_target


@dataclass(frozen=True, slots=True)
class LineSuppressions:
    """Inline rule suppressions indexed by 1-based source line number."""

    ignore_all_lines: frozenset[int]
    ignore_rules_by_line: dict[int, frozenset[str]]
    asyncvet_rules_by_line: dict[int, frozenset[str]] = field(default_factory=dict)

    def is_suppressed(self, line: int, rule_id: str) -> bool:
        """Return True if *rule_id* is suppressed on *line*."""
        if line in self.ignore_all_lines:
            return True
        rules = self.ignore_rules_by_line.get(line)
        return bool(rules and rule_id.upper() in rules)


_EMPTY_SUPPRESSIONS = LineSuppressions(frozenset(), {}, {})


def parse_inline_suppressions(source: str) -> LineSuppressions:
    """Parse `# asyncvet: ignore[...]` and `# noqa: AVxxx` comments using tokenize.

    Using Python's tokenizer prevents `# asyncvet: ignore` inside string literals
    or multi-line docstrings from accidentally suppressing diagnostics.
    """
    lowered = source.lower()
    if "asyncvet" not in lowered and "noqa" not in lowered:
        return _EMPTY_SUPPRESSIONS

    ignore_all: set[int] = set()
    by_line: dict[int, set[str]] = {}
    asyncvet_by_line: dict[int, set[str]] = {}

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
                    ids = {m.upper() for m in _ANY_ASYNCVET_RULE_ID_RE.findall(bracket)}
                    if ids:
                        by_line.setdefault(line, set()).update(ids)
                        asyncvet_by_line.setdefault(line, set()).update(ids)
                continue

            noqa_match = _NOQA_RE.search(comment)
            if noqa_match:
                codes = noqa_match.group(1)
                if codes is not None:
                    ids = {m.upper() for m in _RULE_ID_RE.findall(codes)}
                    if ids:
                        by_line.setdefault(line, set()).update(ids)
    except (tokenize.TokenError, IndentationError):
        # Malformed Python source will be reported as a syntax error by ast.parse.
        pass

    return LineSuppressions(
        ignore_all_lines=frozenset(ignore_all),
        ignore_rules_by_line={k: frozenset(v) for k, v in by_line.items()},
        asyncvet_rules_by_line={k: frozenset(v) for k, v in asyncvet_by_line.items()},
    )


def _as_str_tuple(value: Any, key: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"Configuration key '{key}' must be a list of strings.")
    return tuple(item.strip() for item in value if item.strip())


def _parse_per_file_ignores(value: Any) -> dict[str, tuple[str, ...]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError("Configuration key 'per-file-ignores' must be a table.")
    parsed: dict[str, tuple[str, ...]] = {}
    for pattern, rules in value.items():
        if not isinstance(pattern, str):
            raise ConfigError("All keys in 'per-file-ignores' must be strings.")
        parsed[pattern] = _as_str_tuple(rules, f"per-file-ignores.{pattern}")
    return parsed


def _parse_offload_wrappers(value: Any) -> dict[str, int | str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError("Configuration key 'offload-wrappers' must be a table.")
    parsed: dict[str, int | str] = {}
    for name, target in value.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("All keys in 'offload-wrappers' must be non-empty strings.")
        if isinstance(target, bool):
            raise ConfigError(
                f"Invalid offload target for {name!r}: expected non-negative int or kwarg name."
            )
        if isinstance(target, int):
            if target < 0:
                raise ConfigError(f"Invalid offload arg index for {name!r}: must be >= 0.")
            parsed[name.strip()] = target
        elif isinstance(target, str) and target.strip():
            parsed[name.strip()] = target.strip()
        else:
            raise ConfigError(
                f"Invalid offload target for {name!r}: expected non-negative int or kwarg name."
            )
    return parsed


_ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "include",
        "exclude",
        "extend-exclude",
        "select",
        "ignore",
        "per-file-ignores",
        "max-depth",
        "fail-on",
        "extra-blocking-calls",
        "safe-calls",
        "offload-functions",
        "offload-wrappers",
        "max-file-size-bytes",
        "cache-dir",
        "jobs",
        "custom_rules",
        "custom-rules",
        "enable-plugins",
        "enable_plugins",
        "warn-unused-ignores",
        "warn_unused_ignores",
        "baseline",
        "cancellation-boundaries",
        "cancellation_boundaries",
    }
)


def _as_strict_bool(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"Configuration key '{key}' must be a boolean.")
    return value


def _parse_config_dict(raw: dict[str, Any]) -> AsyncVetConfig:
    unknown = set(raw.keys()) - _ALLOWED_CONFIG_KEYS
    if unknown:
        raise ConfigError(f"Unknown configuration key(s): {', '.join(sorted(unknown))}")

    exclude_raw = raw.get("exclude")
    exclude = DEFAULT_EXCLUDES if exclude_raw is None else _as_str_tuple(exclude_raw, "exclude")

    extend_exclude = _as_str_tuple(raw.get("extend-exclude"), "extend-exclude")
    if extend_exclude:
        exclude = tuple(dict.fromkeys([*exclude, *extend_exclude]))

    max_depth_raw = raw.get("max-depth", DEFAULT_MAX_DEPTH)
    if (
        isinstance(max_depth_raw, bool)
        or not isinstance(max_depth_raw, int)
        or max_depth_raw < 0
        or max_depth_raw > 64
    ):
        raise ConfigError("Configuration key 'max-depth' must be an integer between 0 and 64.")

    fail_on_raw = raw.get("fail-on", Severity.WARNING.value)
    if not isinstance(fail_on_raw, str):
        raise ConfigError(
            "Configuration key 'fail-on' must be a string ('error', 'warning', 'info')."
        )
    try:
        fail_on = Severity(fail_on_raw.lower())
    except ValueError as exc:
        raise ConfigError(
            f"Invalid 'fail-on' severity {fail_on_raw!r}; expected error, warning, or info."
        ) from exc

    max_size_raw = raw.get("max-file-size-bytes", DEFAULT_MAX_FILE_SIZE_BYTES)
    if isinstance(max_size_raw, bool) or not isinstance(max_size_raw, int) or max_size_raw <= 0:
        raise ConfigError("Configuration key 'max-file-size-bytes' must be a positive integer.")

    cache_dir_raw = raw.get("cache-dir", ".asyncvet_cache")
    if not isinstance(cache_dir_raw, str) or not cache_dir_raw.strip():
        raise ConfigError("Configuration key 'cache-dir' must be a non-empty string.")

    jobs_raw = raw.get("jobs", 1)
    jobs: int | str
    if isinstance(jobs_raw, bool):
        raise ConfigError(
            "Configuration key 'jobs' must be a positive integer or 'auto' (booleans are invalid)."
        )
    if isinstance(jobs_raw, int):
        if jobs_raw < 1:
            raise ConfigError("Configuration key 'jobs' must be a positive integer or 'auto'.")
        jobs = jobs_raw
    elif isinstance(jobs_raw, str):
        cleaned_jobs = jobs_raw.strip()
        if cleaned_jobs.lower() == "auto":
            jobs = "auto"
        else:
            try:
                parsed_jobs = int(cleaned_jobs)
            except ValueError as exc:
                raise ConfigError(
                    "Configuration key 'jobs' must be a positive integer or 'auto'."
                ) from exc
            if parsed_jobs < 1:
                raise ConfigError("Configuration key 'jobs' must be a positive integer or 'auto'.")
            jobs = parsed_jobs
    else:
        raise ConfigError("Configuration key 'jobs' must be a positive integer or 'auto'.")

    if "custom_rules" in raw and "custom-rules" in raw:
        raise ConfigError("Specify only one of 'custom_rules' or 'custom-rules'.")
    raw_custom_rules = raw.get("custom_rules", raw.get("custom-rules"))
    parsed_custom_rules: tuple[CustomRuleSpec, ...] = ()
    if raw_custom_rules is not None:
        from asyncvet.plugins import PluginConfigError, parse_custom_rules

        try:
            parsed_custom_rules = parse_custom_rules(raw_custom_rules)
        except PluginConfigError as exc:
            raise ConfigError(str(exc)) from exc

    if "enable-plugins" in raw and "enable_plugins" in raw:
        raise ConfigError("Specify only one of 'enable-plugins' or 'enable_plugins'.")
    enable_plugins_raw = raw.get("enable-plugins", raw.get("enable_plugins", False))
    enable_plugins = _as_strict_bool(enable_plugins_raw, "enable-plugins")

    if "warn-unused-ignores" in raw and "warn_unused_ignores" in raw:
        raise ConfigError("Specify only one of 'warn-unused-ignores' or 'warn_unused_ignores'.")
    warn_unused_raw = raw.get("warn-unused-ignores", raw.get("warn_unused_ignores", False))
    warn_unused_ignores = _as_strict_bool(warn_unused_raw, "warn-unused-ignores")
    baseline_raw = raw.get("baseline")
    if baseline_raw is not None and (not isinstance(baseline_raw, str) or not baseline_raw.strip()):
        raise ConfigError("'baseline' must be a non-empty string path.")
    baseline = baseline_raw.strip() if isinstance(baseline_raw, str) else None
    if "cancellation-boundaries" in raw and "cancellation_boundaries" in raw:
        raise ConfigError(
            "Specify only one of 'cancellation-boundaries' or 'cancellation_boundaries'."
        )
    cancellation_boundaries = _as_str_tuple(
        raw.get("cancellation-boundaries", raw.get("cancellation_boundaries")),
        "cancellation-boundaries",
    )

    return AsyncVetConfig(
        include=_as_str_tuple(raw.get("include"), "include"),
        exclude=exclude,
        select=_as_str_tuple(raw.get("select"), "select"),
        ignore=_as_str_tuple(raw.get("ignore"), "ignore"),
        per_file_ignores=_parse_per_file_ignores(raw.get("per-file-ignores")),
        max_depth=max_depth_raw,
        fail_on=fail_on,
        extra_blocking_calls=_as_str_tuple(raw.get("extra-blocking-calls"), "extra-blocking-calls"),
        safe_calls=_as_str_tuple(raw.get("safe-calls"), "safe-calls"),
        offload_functions=_as_str_tuple(raw.get("offload-functions"), "offload-functions"),
        offload_wrappers=_parse_offload_wrappers(raw.get("offload-wrappers")),
        max_file_size_bytes=max_size_raw,
        cache_dir=cache_dir_raw.strip(),
        jobs=jobs,
        custom_rules=parsed_custom_rules,
        enable_plugins=enable_plugins,
        warn_unused_ignores=warn_unused_ignores,
        baseline=baseline,
        cancellation_boundaries=cancellation_boundaries,
    )


def find_config_file(start: Path) -> Path | None:
    """Locate the nearest `asyncvet.toml`, `.asyncvet.toml`, or `pyproject.toml`."""
    current = start.resolve()
    if current.is_file():
        current = current.parent

    for directory in (current, *current.parents):
        for candidate in ("asyncvet.toml", ".asyncvet.toml"):
            path = directory / candidate
            if path.is_file():
                return path
        pyproject = directory / "pyproject.toml"
        if pyproject.is_file():
            try:
                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
                raise ConfigError(f"Failed to parse {pyproject}: {exc}") from exc
            tool = data.get("tool")
            if isinstance(tool, dict) and "asyncvet" in tool:
                return pyproject
    return None


def load_config(start: Path, config_path: Path | None = None) -> AsyncVetConfig:
    """Load `AsyncVetConfig` from *config_path* or auto-discovered config file."""
    target = config_path or find_config_file(start)
    if target is None:
        return AsyncVetConfig()

    if not target.is_file():
        raise ConfigError(f"Configuration file not found: {target}")

    try:
        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read configuration {target}: {exc}") from exc

    if target.name == "pyproject.toml":
        tool = data.get("tool", {})
        if not isinstance(tool, dict):
            return AsyncVetConfig()
        raw = tool.get("asyncvet", {})
    elif (
        "tool" in data
        and len(data) == 1
        and isinstance(data.get("tool"), dict)
        and isinstance(data["tool"].get("asyncvet"), dict)
    ):
        raw = data["tool"]["asyncvet"]
    else:
        raw = data

    if not isinstance(raw, dict):
        raise ConfigError(f"Expected a TOML table in {target}.")
    return _parse_config_dict(raw)


DEFAULT_CONFIG_TEMPLATE = """\
# asyncvet configuration (see https://github.com/Ammmae0x/asyncvet)
max-depth = 8
fail-on = "warning"
extend-exclude = []
ignore = []
extra-blocking-calls = []
safe-calls = []
offload-functions = []
"""


_WEB_FRAMEWORKS = frozenset({"aiohttp", "fastapi", "litestar", "starlette"})
_DETECTABLE_FRAMEWORKS = _WEB_FRAMEWORKS | {"pytest-asyncio"}
_REQUIREMENT_NAME_RE = re.compile(r"^\s*([a-zA-Z0-9][a-zA-Z0-9_.-]*)")
_PYTEST_EXCLUDES = (".nox", ".tox", "htmlcov")


def _framework_names(requirements: object) -> set[str]:
    names: set[str] = set()
    if isinstance(requirements, list):
        for entry in requirements:
            if isinstance(entry, str) and (match := _REQUIREMENT_NAME_RE.match(entry)):
                name = re.sub(r"[-_.]+", "-", match[1]).lower()
                if name in _DETECTABLE_FRAMEWORKS:
                    names.add(name)
    return names


def detect_config_template(pyproject: Path) -> tuple[str, tuple[str, ...]]:
    """Return a starter config and detected tools from one pyproject manifest."""
    try:
        if pyproject.is_symlink() or not pyproject.is_file():
            return DEFAULT_CONFIG_TEMPLATE, ()
        with pyproject.open("rb") as manifest:
            data = tomllib.load(manifest)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError):
        return DEFAULT_CONFIG_TEMPLATE, ()

    names: set[str] = set()
    project = data.get("project")
    if isinstance(project, dict):
        names.update(_framework_names(project.get("dependencies")))
        optional = project.get("optional-dependencies")
        if isinstance(optional, dict):
            for requirements in optional.values():
                names.update(_framework_names(requirements))
    groups = data.get("dependency-groups")
    if isinstance(groups, dict):
        for requirements in groups.values():
            names.update(_framework_names(requirements))

    template = DEFAULT_CONFIG_TEMPLATE
    if names & _WEB_FRAMEWORKS:
        template = template.replace(f"max-depth = {DEFAULT_MAX_DEPTH}\n", "max-depth = 10\n")
    if "pytest-asyncio" in names:
        template = template.replace(
            "extend-exclude = []", f"extend-exclude = {json.dumps(_PYTEST_EXCLUDES)}"
        )
    return template, tuple(sorted(names))
