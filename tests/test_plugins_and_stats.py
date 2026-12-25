"""Tests for custom rules, entry-point plugins, and project statistics."""

from __future__ import annotations

import ast
import importlib.metadata
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.config import AsyncVetConfig, LineSuppressions, parse_inline_suppressions
from asyncvet.indexer import ProjectIndex, index_project
from asyncvet.models import (
    AnalysisReport,
    CallHop,
    Category,
    Diagnostic,
    Location,
    RuleSpec,
    Severity,
)
from asyncvet.parallel import PARALLEL_MIN_FILES
from asyncvet.plugins import (
    AsyncVetPlugin,
    CustomRuleSpec,
    PluginConfigError,
    PluginContext,
    RuleMeta,
    discover_plugins,
    evaluate_custom_rules,
    is_custom_rule_suppressed,
    parse_custom_rules,
    run_plugins_on_module,
)
from asyncvet.stats import (
    BlockingHotspot,
    ProjectStats,
    compute_project_stats,
    format_stats_json,
    format_stats_text,
)


def _index_single_source(
    tmp_path: Path, code: str, filename: str = "app/service.py"
) -> ProjectIndex:
    target = tmp_path / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")
    return index_project([target], tmp_path, AsyncVetConfig())


def test_parse_custom_rules_valid_and_defaults() -> None:
    rules = parse_custom_rules(
        [
            {
                "id": "CORP001",
                "name": "internal-sync-fetch",
                "severity": "error",
                "message": "Do not call internal_sdk.sync_fetch in async code.",
                "calls": ["internal_sdk.sync_fetch", "internal_sdk.BlockingClient.query"],
            },
            {
                "id": "PAY1002",
                "name": "sync-billing",
                "severity": "WARNING",
                "message": "Legacy billing call is synchronous.",
                "calls": ["billing.charge"],
                "async-only": False,
                "suggestion": "Use async_charge() instead.",
                "category": "concurrency",
            },
        ]
    )

    assert len(rules) == 2
    first, second = rules
    assert first == CustomRuleSpec(
        id="CORP001",
        name="internal-sync-fetch",
        severity=Severity.ERROR,
        message="Do not call internal_sdk.sync_fetch in async code.",
        calls=("internal_sdk.sync_fetch", "internal_sdk.BlockingClient.query"),
        async_only=True,
        suggestion="",
        category=Category.BLOCKING_IO,
    )
    assert second.async_only is False
    assert second.severity is Severity.WARNING
    assert second.category is Category.CONCURRENCY
    assert second.suggestion == "Use async_charge() instead."
    assert first.to_rule_spec().id == "CORP001"
    assert parse_custom_rules(None) == ()
    assert parse_custom_rules([]) == ()


@pytest.mark.parametrize(
    ("bad_entry", "match"),
    [
        (
            {"id": "AV001", "name": "x", "severity": "error", "message": "m", "calls": ["a"]},
            "reserved",
        ),
        (
            {"id": "AV999", "name": "x", "severity": "error", "message": "m", "calls": ["a"]},
            "reserved",
        ),
        (
            {"id": "corp001", "name": "x", "severity": "error", "message": "m", "calls": ["a"]},
            "match",
        ),
        ({"id": "A001", "name": "x", "severity": "error", "message": "m", "calls": ["a"]}, "match"),
        (
            {"id": "CORP12", "name": "x", "severity": "error", "message": "m", "calls": ["a"]},
            "match",
        ),
        (
            {"id": "CORP001", "name": "", "severity": "error", "message": "m", "calls": ["a"]},
            "name",
        ),
        (
            {"id": "CORP001", "name": "x", "severity": "fatal", "message": "m", "calls": ["a"]},
            "severity",
        ),
        (
            {"id": "CORP001", "name": "x", "severity": "error", "message": "", "calls": ["a"]},
            "message",
        ),
        ({"id": "CORP001", "name": "x", "severity": "error", "message": "m", "calls": []}, "calls"),
        (
            {"id": "CORP001", "name": "x", "severity": "error", "message": "m", "calls": "a.b"},
            "calls",
        ),
        (
            {"id": "CORP001", "name": "x", "severity": "error", "message": "m", "calls": [" "]},
            "calls",
        ),
        (
            {
                "id": "CORP001",
                "name": "x",
                "severity": "error",
                "message": "m",
                "calls": ["a"],
                "async_only": 1,
            },
            "strict boolean",
        ),
        (
            {
                "id": "CORP001",
                "name": "x",
                "severity": "error",
                "message": "m",
                "calls": ["a"],
                "async_only": "true",
            },
            "strict boolean",
        ),
        (
            {
                "id": "CORP001",
                "name": "x",
                "severity": "error",
                "message": "m",
                "calls": ["a"],
                "category": "invalid-cat",
            },
            "category",
        ),
        (
            {
                "id": "CORP001",
                "name": "x",
                "severity": "error",
                "message": "m",
                "calls": ["a"],
                "unknown_field": 123,
            },
            "unknown key",
        ),
    ],
)
def test_parse_custom_rules_rejects_invalid_schemas(bad_entry: dict[str, Any], match: str) -> None:
    with pytest.raises(PluginConfigError, match=match):
        parse_custom_rules([bad_entry])


def test_parse_custom_rules_rejects_duplicates_and_non_list() -> None:
    with pytest.raises(PluginConfigError, match="Duplicate"):
        parse_custom_rules(
            [
                {
                    "id": "CORP001",
                    "name": "one",
                    "severity": "error",
                    "message": "m1",
                    "calls": ["a.b"],
                },
                {
                    "id": "CORP001",
                    "name": "two",
                    "severity": "warning",
                    "message": "m2",
                    "calls": ["c.d"],
                },
            ]
        )

    with pytest.raises(PluginConfigError, match="list"):
        parse_custom_rules({"id": "CORP001"})


def test_evaluate_custom_rules_import_aliases_and_bindings(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk
from internal_sdk import sync_fetch as sf
from other_lib import sync_fetch as other_sf

async def handler() -> None:
    sf()
    sdk.sync_fetch()
    client = sdk.BlockingClient()
    client.query("SELECT 1")
    other_sf()
    my_sync_fetch()
"""
    index = _index_single_source(tmp_path, code)
    mod = next(iter(index.modules.values()))
    rules = parse_custom_rules(
        [
            {
                "id": "CORP001",
                "name": "internal-sync-sdk",
                "severity": "error",
                "message": "Blocking internal SDK call.",
                "calls": ["internal_sdk.sync_fetch", "internal_sdk.BlockingClient.query"],
                "suggestion": "Use async_fetch().",
            }
        ]
    )

    diags = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, rules)
    assert len(diags) == 3
    assert [d.location.line for d in diags] == [6, 7, 9]
    assert [d.symbol for d in diags] == [
        "internal_sdk.sync_fetch",
        "internal_sdk.sync_fetch",
        "internal_sdk.BlockingClient.query",
    ]
    assert all(d.rule_id == "CORP001" for d in diags)
    assert all(d.suggestion == "Use async_fetch()." for d in diags)
    assert all(d.fingerprint for d in diags)
    assert evaluate_custom_rules(None, mod.rel_posix, mod, rules) == []


_SDK_RULE = CustomRuleSpec(
    id="CORP001",
    name="blocking-sdk",
    severity=Severity.ERROR,
    message="Blocking SDK call",
    calls=("internal_sdk.sync_fetch", "internal_sdk.Client.query"),
)


def _sdk_lines(tmp_path: Path, code: str) -> list[int]:
    mod = next(iter(_index_single_source(tmp_path, code).modules.values()))
    diags = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, [_SDK_RULE])
    return [d.location.line for d in diags]


@pytest.mark.parametrize("args", ["sdk", "sdk, /", "*sdk", "*, sdk", "**sdk"])
def test_custom_rules_parameter_shadows_import(tmp_path: Path, args: str) -> None:
    code = f"""\
import internal_sdk as sdk
async def shadow({args}):
    sdk.sync_fetch()
async def real():
    sdk.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [5]


def test_custom_rules_local_binding_and_reimport(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk
from internal_sdk import sync_fetch as fetch
async def handler(other):
    sdk.sync_fetch()  # local throughout, even before the first store
    sdk = other
    sdk.sync_fetch()
    def fetch():
        pass
    fetch()
    import internal_sdk as sdk
    sdk.sync_fetch()
    fetch = sdk.sync_fetch
    fetch()
    client = sdk.Client()
    client.query()
    client = other
    client.query()
    sdk = other
    sdk.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [11, 13, 15]


def test_custom_rules_method_skips_class_scope_and_respects_closures(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk
def outer(sdk):
    async def closure():
        nonlocal sdk
        sdk.sync_fetch()
    async def use_global():
        global sdk
        sdk.sync_fetch()
class C:
    sdk = None
    async def method(self):
        sdk.sync_fetch()
def factory():
    import internal_sdk as lib
    async def inner():
        nonlocal lib
        lib.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [8, 12, 17]


def test_custom_rules_targets_and_comprehension_scope(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk
async def handler(items, manager):
    [sdk.sync_fetch() for sdk in sdk.sync_fetch() if sdk.sync_fetch()]
    sdk.sync_fetch()
    import internal_sdk as lib
    async with manager as lib:
        lib.sync_fetch()
    import internal_sdk as exc
    try:
        pass
    except Exception as exc:
        exc.sync_fetch()
    import internal_sdk as alias
    for _, alias in items:
        alias.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [3, 4]


def test_custom_rules_only_keep_bindings_that_agree_after_a_branch(tmp_path: Path) -> None:
    code = """\
import internal_sdk
async def run(flag, other):
    import internal_sdk as sdk
    if flag:
        sdk = other
    else:
        sdk.sync_fetch()
    sdk.sync_fetch()
    if flag:
        sdk = internal_sdk
    else:
        import internal_sdk as sdk
    sdk.sync_fetch()
async def shadow(internal_sdk):
    internal_sdk.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [7, 13]


def test_custom_rules_alternative_bindings_do_not_leak(tmp_path: Path) -> None:
    code = """\
async def run(flag, value):
    import internal_sdk as sdk
    match value:
        case {"client": sdk}:
            sdk.sync_fetch()
        case _:
            sdk.sync_fetch()
    sdk.sync_fetch()
    flag and (sdk := other)
    import internal_sdk as sdk
    [(sdk := value) for value in items]
    sdk.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [7]


def test_custom_rules_bare_names_still_match_unknown_receivers(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk
callback = lambda sdk: sdk.sync_fetch()
async def run(sdk):
    sdk.sync_fetch()
    sdk.my_sync_fetch()
"""
    mod = next(iter(_index_single_source(tmp_path, code).modules.values()))
    bare = CustomRuleSpec("ORG001", "bare", Severity.WARNING, "Use async", ("sync_fetch",), False)
    diags = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, [bare, _SDK_RULE])
    assert [(d.rule_id, d.location.line) for d in diags] == [("ORG001", 2), ("ORG001", 4)]


@pytest.mark.parametrize("jobs", [1, 2])
def test_custom_rule_shadowing_cache_and_suppressions(tmp_path: Path, jobs: int) -> None:
    code = """\
import internal_sdk as sdk
async def real():
    sdk.sync_fetch()
    sdk.sync_fetch()  # asyncvet: ignore[CORP001]
async def shadow(sdk):
    sdk.sync_fetch()  # asyncvet: ignore[CORP001]
"""
    (tmp_path / "app.py").write_text(code, encoding="utf-8")
    if jobs > 1:
        for i in range(PARALLEL_MIN_FILES - 1):
            (tmp_path / f"empty_{i}.py").touch()
    cfg = AsyncVetConfig(
        custom_rules=(_SDK_RULE,), jobs=jobs, use_cache=True, warn_unused_ignores=True
    )
    for _ in range(2):
        report = analyze_paths([tmp_path], root=tmp_path, config=cfg)
        assert [(d.rule_id, d.location.line) for d in report.diagnostics] == [
            ("CORP001", 3),
            ("unused-ignore", 6),
        ]


def test_custom_rules_augmented_assignment_reads_receiver_first(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk
async def handler():
    client = sdk.Client()
    client += client.query()
    client.query()
"""
    assert _sdk_lines(tmp_path, code) == [4]


def test_custom_rules_constructor_of_class_declared_below(tmp_path: Path) -> None:
    code = """\
async def real():
    client = Client()
    client.query()
async def shadow(Client):
    client = Client()
    client.query()
class Client:
    def query(self):
        pass
"""
    mod = next(iter(_index_single_source(tmp_path, code).modules.values()))
    rule = CustomRuleSpec(
        id="CORP002",
        name="local-client-query",
        severity=Severity.ERROR,
        message="Blocking query",
        calls=("Client.query",),
    )
    diags = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, [rule])
    assert [d.location.line for d in diags] == [3]


def test_custom_rules_match_joins_only_reachable_paths(tmp_path: Path) -> None:
    code = """\
import internal_sdk as known
async def exhaustive(sdk, flag):
    match flag:
        case True: sdk = known
        case _: sdk = known
    sdk.sync_fetch()
async def disagreeing(sdk, flag):
    match flag:
        case True: sdk = known
        case _: pass
    sdk.sync_fetch()
async def guarded(sdk, flag):
    match flag:
        case _ if flag: sdk = known
    sdk.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [6]


@pytest.mark.parametrize("op", ["and", "or"])
def test_custom_rules_short_circuit_keeps_continuing_path(tmp_path: Path, op: str) -> None:
    code = f"""\
import internal_sdk as known
async def handler(sdk, flag):
    flag {op} (sdk := known) {op} sdk.sync_fetch()
    sdk.sync_fetch()
"""
    assert _sdk_lines(tmp_path, code) == [3]


def test_evaluate_custom_rules_scope_boundaries_and_async_only(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk

sdk.sync_fetch()

def sync_top() -> None:
    sdk.sync_fetch()

@sync_dec(sdk.sync_fetch())
async def async_outer() -> None:
    def nested_sync() -> None:
        sdk.sync_fetch()

    class NestedCls:
        val = sdk.sync_fetch()

    cb = lambda: sdk.sync_fetch()
    sdk.sync_fetch()
"""
    index = _index_single_source(tmp_path, code)
    mod = next(iter(index.modules.values()))

    async_rule = parse_custom_rules(
        [
            {
                "id": "CORP001",
                "name": "async-only-sync-fetch",
                "severity": "error",
                "message": "No sync_fetch in async.",
                "calls": ["internal_sdk.sync_fetch"],
                "async_only": True,
            }
        ]
    )
    diags_async = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, async_rule)
    assert [d.location.line for d in diags_async] == [17]

    all_scope_rule = parse_custom_rules(
        [
            {
                "id": "CORP002",
                "name": "ban-sync-fetch-everywhere",
                "severity": "warning",
                "message": "Ban sync_fetch everywhere.",
                "calls": ["internal_sdk.sync_fetch"],
                "async_only": False,
            }
        ]
    )
    diags_all = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, all_scope_rule)
    assert [d.location.line for d in diags_all] == [3, 6, 8, 11, 14, 16, 17]


def test_evaluate_custom_rules_suppressions_and_config_filters(tmp_path: Path) -> None:
    code = """\
import internal_sdk as sdk

async def endpoint() -> None:
    sdk.sync_fetch()  # asyncvet: ignore[CORP001]
    sdk.sync_fetch()  # asyncvet: ignore
    msg = "# asyncvet: ignore[CORP001]"
    sdk.sync_fetch()  # noqa: CORP001
    sdk.sync_fetch()
    _ = msg
"""
    index = _index_single_source(tmp_path, code, filename="api/routes.py")
    mod = next(iter(index.modules.values()))
    rules = parse_custom_rules(
        [
            {
                "id": "CORP001",
                "name": "internal-sync-fetch",
                "severity": "error",
                "message": "No sync_fetch.",
                "calls": ["internal_sdk.sync_fetch"],
            }
        ]
    )

    sup = parse_inline_suppressions(code)
    assert is_custom_rule_suppressed(code, 4, "CORP001", sup) is True
    assert is_custom_rule_suppressed(code, 5, "CORP001", sup) is True
    assert is_custom_rule_suppressed(code, 6, "CORP001", sup) is False
    assert is_custom_rule_suppressed(code, 7, "CORP001", sup) is True
    assert is_custom_rule_suppressed(code, 8, "CORP001", sup) is False

    diags = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, rules, suppressions=sup)
    assert [d.location.line for d in diags] == [8]

    ignored_cfg = AsyncVetConfig(ignore=("CORP001",))
    assert evaluate_custom_rules(mod.tree, mod.rel_posix, mod, rules, config=ignored_cfg) == []

    per_file_cfg = AsyncVetConfig(per_file_ignores={"api/*.py": ("CORP001",)})
    assert evaluate_custom_rules(mod.tree, mod.rel_posix, mod, rules, config=per_file_cfg) == []


def test_evaluate_custom_rules_does_not_execute_target_code(tmp_path: Path) -> None:
    marker = tmp_path / "pwned.txt"
    code = f"""\
from pathlib import Path
Path({str(marker)!r}).write_text("executed")
import internal_sdk as sdk

async def f() -> None:
    sdk.sync_fetch()
"""
    index = _index_single_source(tmp_path, code)
    mod = next(iter(index.modules.values()))
    rules = parse_custom_rules(
        [
            {
                "id": "CORP001",
                "name": "internal-sync-fetch",
                "severity": "error",
                "message": "No sync_fetch.",
                "calls": ["internal_sdk.sync_fetch"],
            }
        ]
    )
    diags = evaluate_custom_rules(mod.tree, mod.rel_posix, mod, rules)
    assert len(diags) == 1
    assert not marker.exists()


@dataclass
class _MockEntryPoint:
    name: str
    target: Any = None
    exc: Exception | None = None

    def load(self) -> Any:
        if self.exc is not None:
            raise self.exc
        return self.target


class _GoodPlugin:
    name = "good-plugin"

    def rules(self) -> Sequence[RuleMeta]:
        return (
            RuleSpec(
                id="DEMO001",
                name="demo-rule",
                severity=Severity.WARNING,
                category=Category.BLOCKING_IO,
                summary="Demo warning",
                explanation="Demo explanation",
                bad_example="bad()",
                good_example="good()",
            ),
        )

    def analyze_module(self, context: PluginContext) -> Sequence[Diagnostic]:
        tree = context.module.tree
        if tree is None:
            return ()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "bad_call"
            ):
                return (
                    Diagnostic(
                        rule_id="DEMO001",
                        rule_name="demo-rule",
                        message="Found bad_call().",
                        severity=Severity.WARNING,
                        category=Category.BLOCKING_IO,
                        location=Location(
                            file=context.module.file,
                            line=node.lineno,
                            col=node.col_offset + 1,
                        ),
                        symbol="bad_call",
                    ),
                )
        return ()


class _ExplodingPlugin:
    name = "exploding-plugin"

    def rules(self) -> Sequence[RuleSpec]:
        return ()

    def analyze_module(self, context: PluginContext) -> Sequence[Diagnostic]:
        raise RuntimeError(f"boom on {context.module.rel_posix}")


class _NotAPlugin:
    name = "not-a-plugin"


def test_discover_plugins_and_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _broken_init() -> None:
        raise ValueError("init failed")

    fake_eps = [
        _MockEntryPoint(name="good_cls", target=_GoodPlugin),
        _MockEntryPoint(name="good_inst", target=_GoodPlugin()),
        _MockEntryPoint(name="broken_load", exc=ImportError("missing dependency")),
        _MockEntryPoint(name="broken_init", target=_broken_init),
        _MockEntryPoint(name="bad_proto", target=_NotAPlugin()),
    ]
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda group="asyncvet.plugins": fake_eps
    )

    plugins, warnings = discover_plugins()
    assert len(plugins) == 2
    assert all(isinstance(p, AsyncVetPlugin) for p in plugins)
    assert len(warnings) == 3
    assert "broken_load" in warnings[0]
    assert "broken_init" in warnings[1]
    assert "bad_proto" in warnings[2]

    code = """\
async def fn() -> None:
    bad_call()
"""
    index = _index_single_source(tmp_path, code)
    mod = next(iter(index.modules.values()))
    ctx = PluginContext(module=mod, project_index=index, config=AsyncVetConfig())

    diags, run_warnings = run_plugins_on_module([plugins[0], _ExplodingPlugin()], ctx)
    assert len(diags) == 1
    assert diags[0].rule_id == "DEMO001"
    assert len(run_warnings) == 1
    assert "exploding-plugin" in run_warnings[0]


def test_compute_project_stats_real_analysis_hotspots_and_suppressions(tmp_path: Path) -> None:
    code = """\
import time

def shared_sleep_helper() -> None:
    time.sleep(0.1)

def pure_sync_util(x: int) -> int:
    return x + 1

async def route_one() -> None:
    shared_sleep_helper()

async def route_two() -> None:
    shared_sleep_helper()

async def route_three() -> None:
    time.sleep(0.2)

async def clean_suppressed() -> None:
    time.sleep(0.3)  # asyncvet: ignore[AV001]
    # custom rule suppression example:
    pass  # asyncvet: ignore[CORP001]
"""
    target = tmp_path / "svc.py"
    target.write_text(code, encoding="utf-8")

    report = analyze_paths([target], root=tmp_path)
    stats = compute_project_stats(report)

    assert isinstance(stats, ProjectStats)
    assert stats.files_scanned == 1
    assert stats.total_functions == 6
    assert stats.async_functions == 4
    assert stats.sync_functions == 2
    assert stats.async_ratio_pct == pytest.approx((4 / 6) * 100.0)
    assert stats.max_blocking_depth == 2
    assert stats.total_diagnostics == 3
    assert stats.by_severity["error"] == 3
    assert stats.by_severity["warning"] == 0
    assert stats.by_rule == {"AV002": 2, "AV001": 1}

    assert stats.top_sync_helper_hotspots[0] == BlockingHotspot(
        name="svc.shared_sleep_helper",
        kind="sync_helper",
        count=2,
        rule_ids=("AV002",),
        sample_location="svc.py:3",
    )
    assert stats.top_blocking_sink_hotspots[0] == BlockingHotspot(
        name="time.sleep",
        kind="blocking_sink",
        count=3,
        rule_ids=("AV001", "AV002"),
        sample_location="svc.py:4",
    )

    assert stats.suppression_count == 2
    assert stats.suppression_density == pytest.approx(2 / 5)

    text_out = format_stats_text(stats)
    assert "asyncvet Project Statistics" in text_out
    assert "svc.shared_sleep_helper" in text_out
    assert "time.sleep" in text_out
    assert "Suppressions:" in text_out

    json_payload = json.loads(format_stats_json(stats))
    assert json_payload["files_scanned"] == 1
    assert json_payload["total_diagnostics"] == 3
    assert json_payload["suppression_count"] == 2
    assert json_payload["top_sync_helper_hotspots"][0]["name"] == "svc.shared_sleep_helper"
    assert json_payload["top_blocking_sink_hotspots"][0]["name"] == "time.sleep"


def test_compute_project_stats_explicit_suppression_and_synthetic_chains(tmp_path: Path) -> None:
    loc_a = Location(file=tmp_path / "api.py", line=10, col=5)
    loc_h = Location(file=tmp_path / "db.py", line=20, col=5)
    loc_s = Location(file=tmp_path / "db.py", line=25, col=9)

    d1 = Diagnostic(
        rule_id="AV002",
        rule_name="transitive-blocking-call",
        message="Transitive blocking call",
        severity=Severity.ERROR,
        category=Category.BLOCKING_IO,
        location=loc_a,
        symbol="sqlite3.connect",
        call_chain=(
            CallHop(symbol="api.get_user", kind="async", location=loc_a, expression="db.fetch()"),
            CallHop(symbol="db.fetch", kind="sync", location=loc_h, expression="sqlite3.connect()"),
            CallHop(
                symbol="sqlite3.connect",
                kind="blocking",
                location=loc_s,
                expression="sqlite3.connect('a.db')",
            ),
        ),
    )
    d2 = Diagnostic(
        rule_id="AV005",
        rule_name="dangling-background-task",
        message="Dangling task",
        severity=Severity.WARNING,
        category=Category.TASK_LIFECYCLE,
        location=loc_a,
        symbol="asyncio.create_task",
    )

    report = AnalysisReport(
        diagnostics=(d1, d2),
        files_scanned=2,
        functions_indexed=5,
        root=tmp_path,
    )
    stats = compute_project_stats(report, suppression_count=3, top_n=5)

    assert stats.files_scanned == 2
    assert stats.total_functions == 5
    assert stats.async_functions == 0
    assert stats.sync_functions == 5
    assert stats.max_blocking_depth == 3
    assert stats.by_severity == {"info": 0, "warning": 1, "error": 1}
    assert stats.top_sync_helper_hotspots[0].name == "db.fetch"
    assert stats.top_blocking_sink_hotspots[0].name == "sqlite3.connect"
    assert stats.suppression_count == 3
    assert stats.suppression_density == pytest.approx(3 / 5)


def test_suppressions_empty_report_zero_division_guard(tmp_path: Path) -> None:
    report = AnalysisReport(diagnostics=(), files_scanned=0, functions_indexed=0, root=tmp_path)
    stats = compute_project_stats(report)
    assert stats.async_ratio_pct == 0.0
    assert stats.max_blocking_depth == 0
    assert stats.suppression_count == 0
    assert stats.suppression_density == 0.0
    assert LineSuppressions(frozenset(), {}).is_suppressed(1, "AV001") is False
