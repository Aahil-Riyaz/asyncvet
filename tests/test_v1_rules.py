"""TDD tests for v1.0.0 flagship rules (`AV026`-`AV031`)."""

from __future__ import annotations

import ast
from pathlib import Path

from asyncvet.analyzer import analyze_paths
from asyncvet.cache import CACHE_SCHEMA_VERSION
from asyncvet.config import AsyncVetConfig
from asyncvet.indexer import ProjectIndex, index_project
from asyncvet.models import Category, Diagnostic, Severity
from asyncvet.rules import RULES, get_rule
from asyncvet.v1_rules import (
    V1_RULE_SPECS,
    evaluate_v1,
    has_v1_rule_hints,
    module_may_have_v1_hits,
)


def _index_files(tmp_path: Path, files: dict[str, str]) -> ProjectIndex:
    paths: list[Path] = []
    for rel, code in files.items():
        fpath = tmp_path / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(code, encoding="utf-8")
        paths.append(fpath)
    return index_project(paths, tmp_path, AsyncVetConfig())


def _eval(
    tmp_path: Path,
    code: str,
    *,
    rule_id: str | None = None,
    config: AsyncVetConfig | None = None,
) -> list[Diagnostic]:
    index = _index_files(tmp_path, {"sample.py": code})
    diags = evaluate_v1(index, config)
    if rule_id is None:
        return diags
    return [d for d in diags if d.rule_id == rule_id]


def _parse_async_fn(src: str) -> ast.AsyncFunctionDef:
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AsyncFunctionDef):
            return node
    raise AssertionError("no async def found")


# ---------------------------------------------------------------------------
# Registry, metadata, cache schema, lazy pre-gating
# ---------------------------------------------------------------------------


def test_v1_rule_metadata_and_registry() -> None:
    assert [spec.id for spec in V1_RULE_SPECS] == [
        "AV026",
        "AV027",
        "AV028",
        "AV029",
        "AV030",
        "AV031",
    ]
    assert len(RULES) == 31
    assert "AV014" in {spec.id for spec in RULES}

    av026 = get_rule("AV026")
    av027 = get_rule("AV027")
    av028 = get_rule("AV028")
    av029 = get_rule("AV029")
    av030 = get_rule("AV030")
    av031 = get_rule("AV031")
    assert av026 is not None and av026.severity is Severity.ERROR
    assert av026.category is Category.EVENT_LOOP
    assert av027 is not None and av027.severity is Severity.WARNING
    assert av028 is not None and av028.severity is Severity.WARNING
    assert av029 is not None and av029.severity is Severity.WARNING
    assert av029.category is Category.CANCELLATION
    assert av030 is not None and av030.severity is Severity.WARNING
    assert av031 is not None and av031.severity is Severity.INFO


def test_cache_schema_bumped_for_v1() -> None:
    assert CACHE_SCHEMA_VERSION == "2.11"


def test_v1_lazy_hints_and_module_scan(tmp_path: Path) -> None:
    clean_fn = _parse_async_fn("async def ok() -> int:\n    return 1\n")
    assert has_v1_rule_hints(clean_fn) == (False, False, False, False, False, False)

    index = _index_files(tmp_path, {"clean.py": "async def ok() -> int:\n    return 1\n"})
    mod = next(iter(index.modules.values()))
    assert module_may_have_v1_hits(mod) == (False, False, False, False, False, False)


# ---------------------------------------------------------------------------
# AV026: asyncio.run / anyio.run / trio.run inside async def
# ---------------------------------------------------------------------------


def test_av026_flags_nested_run_and_allows_inner_thread_def(tmp_path: Path) -> None:
    code = """
import asyncio
import anyio
import trio
import threading
from asyncio import run as aio_run

async def work() -> int:
    return 1

async def bad() -> None:
    asyncio.run(work())
    anyio.run(work)
    trio.run(work)
    aio_run(work())

async def safe_inner_def() -> None:
    def _thread_entry() -> None:
        asyncio.run(work())
    t = threading.Thread(target=_thread_entry)
    t.start()
    await asyncio.to_thread(lambda: asyncio.run(work()))

class CustomRunner:
    def run(self) -> int:
        return 1

async def safe_custom_runner() -> int:
    runner = CustomRunner()
    return runner.run()

def sync_entry() -> int:
    return asyncio.run(work())
"""
    diags = _eval(tmp_path, code, rule_id="AV026")
    assert len(diags) == 4
    assert all(d.enclosing_qualname == "sample.bad" for d in diags)


# ---------------------------------------------------------------------------
# AV027: busy-wait sleep(0) loop
# ---------------------------------------------------------------------------


def test_av027_flags_zero_delay_spin_loops_and_excludes_real_io(tmp_path: Path) -> None:
    code = """
import asyncio
import anyio
import trio

async def bad_asyncio_zero(state) -> None:
    while not state.ready:
        await asyncio.sleep(0)

async def bad_anyio_zero(state) -> None:
    while True:
        if state.ready:
            break
        await anyio.sleep(0.0)

async def bad_trio_kw(state) -> None:
    while not state.ready:
        await trio.sleep(0)

async def good_nonzero_sleep(state) -> None:
    while not state.ready:
        await asyncio.sleep(0.01)

async def good_real_io(queue, state) -> None:
    while not state.ready:
        await queue.get()
        await asyncio.sleep(0)

async def good_variable_delay(delay: float, state) -> None:
    while not state.ready:
        await asyncio.sleep(delay)

async def good_single_shot() -> None:
    while True:
        await asyncio.sleep(0)
        break
"""
    diags = _eval(tmp_path, code, rule_id="AV027")
    assert len(diags) == 3
    assert {d.enclosing_qualname for d in diags} == {
        "sample.bad_asyncio_zero",
        "sample.bad_anyio_zero",
        "sample.bad_trio_kw",
    }


# ---------------------------------------------------------------------------
# AV028: asyncio.shield() wrapping raw coroutine
# ---------------------------------------------------------------------------


def test_av028_flags_shield_raw_coro_and_allows_existing_task(tmp_path: Path) -> None:
    code = """
import asyncio
from asyncio import shield

async def save_audit() -> None:
    await asyncio.sleep(0)

def sync_task_factory() -> asyncio.Task[None]:
    return asyncio.create_task(save_audit())

class Service:
    def __init__(self) -> None:
        self._task = asyncio.create_task(save_audit())

    async def bad(self) -> None:
        await asyncio.shield(save_audit())
        await shield(self.flush())

    async def flush(self) -> None:
        await asyncio.sleep(0)

    async def good(self) -> None:
        task = asyncio.create_task(save_audit())
        await asyncio.shield(task)
        await asyncio.shield(self._task)
        await asyncio.shield(sync_task_factory())
"""
    diags = _eval(tmp_path, code, rule_id="AV028")
    assert len(diags) == 2
    assert all(d.enclosing_qualname == "sample.Service.bad" for d in diags)


# ---------------------------------------------------------------------------
# AV029: swallowing CancelledError / BaseException without re-raising
# ---------------------------------------------------------------------------


def test_av029_flags_swallowed_cancel_and_respects_zero_fp_controls(tmp_path: Path) -> None:
    code = """
import asyncio

async def step() -> None:
    await asyncio.sleep(0)

async def bad_pass() -> None:
    try:
        await step()
    except asyncio.CancelledError:
        pass

async def bad_return() -> int:
    try:
        await step()
        return 1
    except BaseException:
        return 0

async def bad_loop_break() -> None:
    for _ in range(3):
        try:
            await step()
        except asyncio.CancelledError:
            break

async def good_exception() -> None:
    try:
        await step()
    except Exception:
        pass

async def good_reraise() -> None:
    try:
        await step()
    except asyncio.CancelledError:
        await step()
        raise

class Ctx:
    async def __aexit__(self, exc_type, exc, tb) -> bool:
        try:
            await step()
        except asyncio.CancelledError:
            return False
        return False

    async def __aexit_none(self, exc_type, exc, tb) -> None:
        pass
"""
    diags = _eval(tmp_path, code, rule_id="AV029")
    assert len(diags) == 3
    assert {d.enclosing_qualname for d in diags} == {
        "sample.bad_pass",
        "sample.bad_return",
        "sample.bad_loop_break",
    }


# ---------------------------------------------------------------------------
# AV030: module-level mutable state mutated across await
# ---------------------------------------------------------------------------


def test_av030_flags_global_mutation_across_await_and_respects_locks(tmp_path: Path) -> None:
    code = """
import asyncio

CACHE: dict[str, int] = {}
ITEMS: list[str] = []
DEFAULT_OPTS = {"timeout": 5}
_lock = asyncio.Lock()
COUNTER = 0

async def fetch(key: str) -> int:
    return len(key)

async def bad_cache_race(key: str) -> int:
    if key not in CACHE:
        val = await fetch(key)
        CACHE[key] = val
    return CACHE[key]

async def bad_list_race(item: str) -> None:
    cur = len(ITEMS)
    await asyncio.sleep(0)
    if cur < 10:
        ITEMS.append(item)

async def bad_global_counter() -> None:
    global COUNTER
    cur = COUNTER
    await asyncio.sleep(0)
    COUNTER = cur + 1

async def good_locked(key: str) -> int:
    async with _lock:
        if key not in CACHE:
            CACHE[key] = await fetch(key)
        return CACHE[key]

async def good_uppercase_readonly() -> int:
    val = DEFAULT_OPTS["timeout"]
    await asyncio.sleep(0)
    return val

async def good_local_shadow(key: str) -> None:
    CACHE = {}
    if key not in CACHE:
        CACHE[key] = await fetch(key)

async def good_dcl_recheck(key: str) -> None:
    _ = CACHE.get(key)
    val = await fetch(key)
    if key not in CACHE:
        CACHE[key] = val
"""
    diags = _eval(tmp_path, code, rule_id="AV030")
    assert len(diags) == 3
    assert {d.enclosing_qualname for d in diags} == {
        "sample.bad_cache_race",
        "sample.bad_list_race",
        "sample.bad_global_counter",
    }


# ---------------------------------------------------------------------------
# AV031: unbounded asyncio.Queue in producer/worker loop
# ---------------------------------------------------------------------------


def test_av031_flags_unbounded_queue_in_loop_and_allows_bounded(tmp_path: Path) -> None:
    code = """
import asyncio

GLOBAL_QUEUE: asyncio.Queue[int] = asyncio.Queue()

async def bad_loop(items: list[int]) -> None:
    q = asyncio.Queue()
    for item in items:
        await q.put(item)

async def bad_zero_maxsize(items: list[int]) -> None:
    q = asyncio.LifoQueue(maxsize=0)
    for item in items:
        q.put_nowait(item)

async def bad_none_maxsize() -> None:
    q = asyncio.PriorityQueue(None)
    async def producer() -> None:
        while True:
            await q.put(1)
    t = asyncio.create_task(producer())
    await t

async def produce_worker(q: asyncio.Queue[int]) -> None:
    for i in range(10):
        await q.put(i)

async def consume_worker(q: asyncio.Queue[int]) -> None:
    await q.get()

async def bad_pipeline() -> None:
    q = asyncio.Queue()
    await asyncio.gather(produce_worker(q), consume_worker(q))

async def good_bounded(items: list[int]) -> None:
    q = asyncio.Queue(maxsize=100)
    for item in items:
        await q.put(item)

async def good_expr_bound(items: list[int], limit: int) -> None:
    q = asyncio.Queue(limit)
    for item in items:
        await q.put(item)

async def good_single_shot() -> int:
    q = asyncio.Queue()
    await q.put(1)
    return await q.get()
"""
    diags = _eval(tmp_path, code, rule_id="AV031")
    assert len(diags) == 4
    assert {d.enclosing_qualname for d in diags} == {
        "sample.bad_loop",
        "sample.bad_zero_maxsize",
        "sample.bad_none_maxsize",
        "sample.bad_pipeline",
    }


# ---------------------------------------------------------------------------
# End-to-end analyze_paths & cache parity
# ---------------------------------------------------------------------------


def test_v1_rules_end_to_end_and_warm_cache_parity(tmp_path: Path) -> None:
    src = tmp_path / "service.py"
    src.write_text(
        """
import asyncio
import anyio

CACHE = {}

async def run_anyio() -> None:
    anyio.run(asyncio.sleep, 0)

async def spin(state) -> None:
    while not state.ready:
        await asyncio.sleep(0)

async def shielded() -> None:
    await asyncio.shield(run_anyio())

async def race(k: str) -> None:
    if k not in CACHE:
        await asyncio.sleep(0)
        CACHE[k] = 1

async def queued(items: list[int]) -> None:
    q = asyncio.Queue()
    for item in items:
        await q.put(item)
""",
        encoding="utf-8",
    )
    cfg = AsyncVetConfig(use_cache=True, cache_dir=".test_cache")
    cold = analyze_paths([src], config=cfg, root=tmp_path)
    warm = analyze_paths([src], config=cfg, root=tmp_path)

    cold_ids = sorted(d.rule_id for d in cold.diagnostics)
    warm_ids = sorted(d.rule_id for d in warm.diagnostics)
    assert cold_ids == warm_ids
    assert {"AV026", "AV027", "AV028", "AV030", "AV031"} <= set(cold_ids)

    only_av029_src = tmp_path / "swallow.py"
    only_av029_src.write_text(
        """
import asyncio

async def f() -> None:
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        pass
""",
        encoding="utf-8",
    )
    sel_av029 = analyze_paths(
        [only_av029_src],
        config=AsyncVetConfig(select=("AV029",)),
        root=tmp_path,
    )
    assert [d.rule_id for d in sel_av029.diagnostics] == ["AV029"]
