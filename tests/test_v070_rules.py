"""TDD tests for the v0.7.0 compiler-grade rules (`AV023`, `AV024`, `AV025`)."""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any

import pytest

from asyncvet import cancel_settlement
from asyncvet.analyzer import analyze_paths
from asyncvet.cache import CACHE_SCHEMA_VERSION
from asyncvet.config import AsyncVetConfig
from asyncvet.indexer import ProjectIndex, index_project
from asyncvet.lock_and_fanout_rules import (
    V070_RULE_SPECS,
    collect_v070_raw_diagnostics,
    evaluate_av024,
    evaluate_v070,
    has_v070_rule_hints,
    module_may_have_v070_hits,
)
from asyncvet.models import Diagnostic, Severity
from asyncvet.rules import RULES, get_rule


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
    diags = evaluate_v070(index, config)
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
# Registry, metadata, lazy gating
# ---------------------------------------------------------------------------


def test_v070_rule_metadata_and_registry() -> None:
    assert [spec.id for spec in V070_RULE_SPECS] == ["AV023", "AV024", "AV025"]
    assert get_rule("AV023") is not None
    assert get_rule("AV024") is not None
    assert get_rule("AV025") is not None
    assert len(RULES) == 31
    assert "AV014" in {spec.id for spec in RULES}
    assert get_rule("AV024").severity is Severity.ERROR
    assert get_rule("AV023").severity is Severity.WARNING
    assert get_rule("AV025").severity is Severity.WARNING


def test_cache_schema_bumped_for_v070() -> None:
    assert CACHE_SCHEMA_VERSION == "2.11"


def test_lazy_hints_and_module_scan(tmp_path: Path) -> None:
    fn_node = _parse_async_fn(
        "import asyncio\n"
        "async def f(urls):\n"
        "    task = asyncio.create_task(go())\n"
        "    task.cancel()\n"
        "    return await asyncio.gather(*[go(u) for u in urls])\n"
    )
    assert has_v070_rule_hints(fn_node) == (True, False, True)
    index = _index_files(tmp_path, {"a.py": "import asyncio\nasync def f():\n    pass\n"})
    mod = next(iter(index.modules.values()))
    assert module_may_have_v070_hits(mod) == (False, False, False)


# ---------------------------------------------------------------------------
# AV023
# ---------------------------------------------------------------------------


def test_av023_flags_list_comprehension_fanout(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def fetch_all(urls: list[str]) -> list[str]:\n"
        "    return await asyncio.gather(*[fetch(u) for u in urls])\n"
    )
    diags = _eval(tmp_path, code, rule_id="AV023")
    assert len(diags) == 1
    assert diags[0].severity is Severity.WARNING
    assert "asyncio.gather" in diags[0].message
    assert diags[0].suggestion is not None


def test_av023_flags_generator_expression(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def fetch_all(urls: list[str]) -> list[str]:\n"
        "    return await asyncio.gather(*(fetch(u) for u in urls))\n"
    )
    assert len(_eval(tmp_path, code, rule_id="AV023")) == 1


def test_av023_flags_task_list_appended_in_dynamic_loop(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def fetch_all(urls: list[str]) -> list[str]:\n"
        "    tasks = []\n"
        "    for u in urls:\n"
        "        tasks.append(asyncio.create_task(fetch(u)))\n"
        "    return await asyncio.gather(*tasks)\n"
    )
    diags = _eval(tmp_path, code, rule_id="AV023")
    assert len(diags) == 1
    assert diags[0].symbol == "tasks"


def test_av023_respects_function_and_target_limiters(tmp_path: Path) -> None:
    bounded_fn = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def fetch_all(urls: list[str]) -> list[str]:\n"
        "    sem = asyncio.Semaphore(8)\n"
        "    async def bounded(u: str) -> str:\n"
        "        async with sem:\n"
        "            return await fetch(u)\n"
        "    return await asyncio.gather(*[bounded(u) for u in urls])\n"
    )
    assert _eval(tmp_path, bounded_fn, rule_id="AV023") == []

    bounded_target = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    async with asyncio.Semaphore(4):\n"
        "        return u\n\n"
        "async def fetch_all(urls: list[str]) -> list[str]:\n"
        "    return await asyncio.gather(*[fetch(u) for u in urls])\n"
    )
    assert _eval(tmp_path, bounded_target, rule_id="AV023") == []


def test_av023_never_flags_small_or_positional_fanout(tmp_path: Path) -> None:
    small = (
        "import asyncio\n"
        "async def fetch(u: int) -> int:\n"
        "    return u\n\n"
        "async def f() -> list[int]:\n"
        "    a = await asyncio.gather(*[fetch(i) for i in range(4)])\n"
        "    b = await asyncio.gather(*[fetch(1), fetch(2), fetch(3)])\n"
        "    c = await asyncio.gather(fetch(1), fetch(2), fetch(3))\n"
        "    return a + b + c\n"
    )
    assert _eval(tmp_path, small, rule_id="AV023") == []


def test_av023_never_flags_cancel_cleanup_gather(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def shutdown(tasks: list[asyncio.Task[str]]) -> None:\n"
        "    for t in tasks:\n"
        "        t.cancel()\n"
        "    await asyncio.gather(*tasks, return_exceptions=True)\n"
    )
    assert _eval(tmp_path, code, rule_id="AV023") == []


def test_av023_suppression_comment(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def f(urls: list[str]) -> list[str]:\n"
        "    return await asyncio.gather(*[fetch(u) for u in urls])  # asyncvet: ignore[AV023]\n"
    )
    assert _eval(tmp_path, code, rule_id="AV023") == []


# ---------------------------------------------------------------------------
# AV024
# ---------------------------------------------------------------------------


def test_av024_flags_ab_ba_lock_inversion_once(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Account:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_lock = asyncio.Lock()\n"
        "        self._b_lock = asyncio.Lock()\n\n"
        "    async def forward(self) -> None:\n"
        "        async with self._a_lock:\n"
        "            async with self._b_lock:\n"
        "                pass\n\n"
        "    async def backward(self) -> None:\n"
        "        async with self._b_lock:\n"
        "            async with self._a_lock:\n"
        "                pass\n"
    )
    diags = _eval(tmp_path, code, rule_id="AV024")
    assert len(diags) == 1
    assert diags[0].severity is Severity.ERROR
    assert "forward" in diags[0].message
    assert "backward" in diags[0].message
    assert "self._a_lock" in diags[0].message


def test_av024_detects_multi_hop_ab_ba_via_self_helper(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Store:\n"
        "    def __init__(self) -> None:\n"
        "        self._write_lock = asyncio.Lock()\n"
        "        self._index_lock = asyncio.Lock()\n\n"
        "    async def write(self) -> None:\n"
        "        async with self._write_lock:\n"
        "            await self._touch_index()\n\n"
        "    async def _touch_index(self) -> None:\n"
        "        async with self._index_lock:\n"
        "            pass\n\n"
        "    async def read(self) -> None:\n"
        "        async with self._index_lock:\n"
        "            await self._flush()\n\n"
        "    async def _flush(self) -> None:\n"
        "        async with self._write_lock:\n"
        "            pass\n"
    )
    diags = _eval(tmp_path, code, rule_id="AV024")
    assert len(diags) == 1
    assert "_touch_index" in diags[0].message
    assert "_flush" in diags[0].message


def test_av024_acquire_style_and_three_lock_cycle(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Ring:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_lock = asyncio.Lock()\n"
        "        self._b_lock = asyncio.Lock()\n"
        "        self._c_lock = asyncio.Lock()\n\n"
        "    async def one(self) -> None:\n"
        "        async with self._a_lock:\n"
        "            await self._b_lock.acquire()\n"
        "            self._b_lock.release()\n\n"
        "    async def two(self) -> None:\n"
        "        async with self._b_lock:\n"
        "            async with self._c_lock:\n"
        "                pass\n\n"
        "    async def three(self) -> None:\n"
        "        async with self._c_lock:\n"
        "            async with self._a_lock:\n"
        "                pass\n"
    )
    diags = _eval(tmp_path, code, rule_id="AV024")
    assert len(diags) == 1
    assert "self._a_lock" in diags[0].message
    assert "self._c_lock" in diags[0].message


def test_av024_ignores_consistent_order_semaphores_and_events(tmp_path: Path) -> None:
    consistent = (
        "import asyncio\n\n"
        "class Store:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_lock = asyncio.Lock()\n"
        "        self._b_lock = asyncio.Lock()\n\n"
        "    async def one(self) -> None:\n"
        "        async with self._a_lock:\n"
        "            async with self._b_lock:\n"
        "                pass\n\n"
        "    async def two(self) -> None:\n"
        "        async with self._a_lock:\n"
        "            async with self._b_lock:\n"
        "                pass\n"
    )
    assert _eval(tmp_path, consistent, rule_id="AV024") == []

    nonlocks = (
        "import asyncio\n\n"
        "class Store:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_sem = asyncio.Semaphore(1)\n"
        "        self._b_event = asyncio.Event()\n\n"
        "    async def one(self) -> None:\n"
        "        async with self._a_sem:\n"
        "            async with self._b_event:\n"
        "                pass\n\n"
        "    async def two(self) -> None:\n"
        "        async with self._b_event:\n"
        "            async with self._a_sem:\n"
        "                pass\n"
    )
    assert _eval(tmp_path, nonlocks, rule_id="AV024") == []


def test_av024_suppression_and_target_filter(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Account:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_lock = asyncio.Lock()\n"
        "        self._b_lock = asyncio.Lock()\n\n"
        "    async def forward(self) -> None:\n"
        "        async with self._a_lock:\n"
        "            async with self._b_lock:  # asyncvet: ignore[AV024]\n"
        "                pass\n\n"
        "    async def backward(self) -> None:\n"
        "        async with self._b_lock:\n"
        "            async with self._a_lock:\n"
        "                pass\n"
    )
    assert _eval(tmp_path, code, rule_id="AV024") == []


def test_evaluate_av024_direct(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Store:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_lock = asyncio.Lock()\n"
        "        self._b_lock = asyncio.Lock()\n\n"
        "    async def one(self) -> None:\n"
        "        async with self._b_lock:\n"
        "            async with self._a_lock:\n"
        "                pass\n\n"
        "    async def two(self) -> None:\n"
        "        async with self._a_lock:\n"
        "            async with self._b_lock:\n"
        "                pass\n"
    )
    index = _index_files(tmp_path, {"sample.py": code})
    assert len(evaluate_av024(index)) == 1


# ---------------------------------------------------------------------------
# AV025
# ---------------------------------------------------------------------------


def test_av025_flags_cancel_without_await(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\nasync def stop(task: asyncio.Task[None]) -> None:\n    task.cancel()\n"
    )
    diags = _eval(tmp_path, code, rule_id="AV025")
    assert len(diags) == 1
    assert diags[0].symbol == "task"
    assert "never awaited" in diags[0].message


def test_av025_flags_created_task_cancel_without_await(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def work() -> None:\n"
        "    pass\n\n"
        "async def run() -> None:\n"
        "    task = asyncio.create_task(work())\n"
        "    task.cancel()\n"
    )
    assert len(_eval(tmp_path, code, rule_id="AV025")) == 1


def test_av025_allows_awaited_and_gathered_tasks(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def work() -> None:\n"
        "    pass\n\n"
        "async def stop_one(task: asyncio.Task[None]) -> None:\n"
        "    task.cancel()\n"
        "    try:\n"
        "        await task\n"
        "    except asyncio.CancelledError:\n"
        "        pass\n\n"
        "async def stop_many(tasks: list[asyncio.Task[None]]) -> None:\n"
        "    for t in tasks:\n"
        "        t.cancel()\n"
        "    await asyncio.gather(*tasks, return_exceptions=True)\n\n"
        "async def hand_off(task: asyncio.Task[None]) -> asyncio.Task[None]:\n"
        "    task.cancel()\n"
        "    return task\n"
    )
    assert _eval(tmp_path, code, rule_id="AV025") == []


def test_av025_ignores_non_task_cancel(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Worker:\n"
        "    def __init__(self) -> None:\n"
        "        self._handle = None\n\n"
        "    async def stop(self) -> None:\n"
        "        self._handle.cancel()\n\n"
        "    async def other(self) -> None:\n"
        "        scope = None\n"
        "        scope.cancel()\n"
    )
    assert _eval(tmp_path, code, rule_id="AV025") == []


def test_av025_rule_selection_off(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\nasync def stop(task: asyncio.Task[None]) -> None:\n    task.cancel()\n"
    )
    cfg = AsyncVetConfig(ignore=("AV025",))
    assert _eval(tmp_path, code, rule_id="AV025", config=cfg) == []


_AV025_PRELUDE = """
import asyncio
import contextlib

async def work() -> None:
    await asyncio.sleep(0)

async def log_task(task) -> None:
    await asyncio.sleep(0)

async def join(task) -> None:
    with contextlib.suppress(asyncio.CancelledError):
        await task

async def maybe_join(task, flag) -> None:
    if flag:
        await task

"""

_AV025_UNSETTLED = {
    "range_alias_shrinks": """
async def f(ts: list[asyncio.Task]):
    alias = ts
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(ts)):
        alias.pop(0)
        await ts[i]
""",
    "enumerate_break": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i, t in enumerate(ts):
        if flag:
            break
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "enumerate_awaits_other": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i, t in enumerate(ts):
        await work()
""",
    "enumerate_slice": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i, t in enumerate(ts[1:]):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_slice": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for t, name in zip(ts, names[:1]):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_named_slice": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    short = names[1:]
    for t, name in zip(ts, short):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_literal": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for t, name in zip(ts, ('a', 'b')):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_filtered": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for t, name in zip(ts, [n for n in names if n]):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_short_range": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for t, i in zip(ts, range(len(ts) - 1)):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "range_other_length": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(names)):
        with contextlib.suppress(asyncio.CancelledError):
            await ts[i]
""",
    "range_shorter": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(ts) - 1):
        with contextlib.suppress(asyncio.CancelledError):
            await ts[i]
""",
    "range_other_index": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(ts)):
        j = 0
        with contextlib.suppress(asyncio.CancelledError):
            await ts[j]
""",
    "range_index_changed": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(ts)):
        i = 0
        with contextlib.suppress(asyncio.CancelledError):
            await ts[i]
""",
    "range_collection_shrinks": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(ts)):
        ts.pop()
        with contextlib.suppress(asyncio.CancelledError):
            await ts[i]
""",
    "range_conditional": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()  # BAD
    for i in range(len(ts)):
        if flag:
            await ts[i]
""",
    "stale_index": """
async def f(ts: list[asyncio.Task], i: int):
    await ts[i]
    i += 1
    t = asyncio.create_task(work())
    ts = [t]
    t.cancel()  # BAD
    i = 1
    await ts[i]
""",
    "conditional_await": """
async def f(t: asyncio.Task, should_join: bool):
    t.cancel()  # BAD
    if should_join:
        await t
""",
    "unrelated_await": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    await log_task(t)
""",
    "discard_into_local": """
async def f(t: asyncio.Task):
    tasks = []
    t.cancel()  # BAD
    tasks.append(t)
""",
    "timed_wait": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    await asyncio.wait({t}, timeout=0.01)
""",
    "timed_wait_ignores_pending": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    done, pending = await asyncio.wait({t}, timeout=0.01)
    if pending:
        print("still running")
""",
    "timed_shield": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    try:
        await asyncio.wait_for(asyncio.shield(t), 1)
    except asyncio.TimeoutError:
        pass
""",
    "early_return": """
async def f(t: asyncio.Task, flag: bool):
    t.cancel()  # BAD
    if flag:
        return
    await t
""",
    "raise_before_await": """
async def f(t: asyncio.Task, flag: bool):
    try:
        await work()
    except ValueError:
        t.cancel()  # BAD
        raise
    await t
""",
    "other_await_raises_first": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    try:
        await work()
        await t
    except ValueError:
        print("failed")
""",
    "await_before_cancel_is_timed": """
async def f(t: asyncio.Task):
    await asyncio.wait({t}, timeout=1)
    t.cancel()  # BAD
""",
    "await_before_cancel_can_be_skipped": """
async def f(t: asyncio.Task, flag: bool):
    if flag:
        await t
    t.cancel()  # BAD
""",
    "rebound_before_await": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    t = asyncio.create_task(work())
    await t
""",
    "alias_holds_older_task": """
async def f():
    t = asyncio.create_task(work())
    old = t
    t = asyncio.create_task(work())
    t.cancel()  # BAD
    await old
""",
    "alias_cancelled": """
async def f():
    t = asyncio.create_task(work())
    alias = t
    alias.cancel()  # BAD
""",
    "container_without_gather": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()  # BAD
""",
    "container_only_last_awaited": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()  # BAD
    await t
""",
    "created_container_without_gather": """
async def f(n: int):
    tasks = [asyncio.create_task(work()) for _ in range(n)]
    for t in tasks:
        t.cancel()  # BAD
""",
    "pending_without_gather": """
async def f(tasks: set[asyncio.Task[None]]):
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for t in pending:
        t.cancel()  # BAD
    return [t.result() for t in done]
""",
    "one_of_two_awaited": """
async def f():
    a = asyncio.create_task(work())
    b = asyncio.create_task(work())
    for t in (a, b):
        t.cancel()  # BAD
    await a
""",
    "helper_joins_conditionally": """
async def f(t: asyncio.Task, flag: bool):
    t.cancel()  # BAD
    await maybe_join(t, flag)
""",
    "container_cleared": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()  # BAD
    tasks.clear()
    await asyncio.gather(*tasks)
""",
    "drain_loop_returns_early": """
async def f():
    tasks = [asyncio.create_task(work()) for _ in range(3)]
    for t in tasks:
        t.cancel()  # BAD
    for t in tasks:
        r = await t
        if r:
            return r
""",
    "drain_loop_breaks": """
async def f():
    tasks = [asyncio.create_task(work()) for _ in range(3)]
    for t in tasks:
        t.cancel()  # BAD
    for t in tasks:
        await t
        break
""",
    "suppress_around_drain_loop": """
async def f():
    tasks = [asyncio.create_task(work()) for _ in range(3)]
    for t in tasks:
        t.cancel()  # BAD
    with contextlib.suppress(asyncio.CancelledError):
        for t in tasks:
            await t
""",
    "try_around_drain_loop": """
async def f():
    tasks = [asyncio.create_task(work()) for _ in range(3)]
    for t in tasks:
        t.cancel()  # BAD
    try:
        for t in tasks:
            await t
    except asyncio.CancelledError:
        pass
""",
    "suppressed_await_raises_first": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    with contextlib.suppress(Exception):
        await work()
        await t
""",
    "suppressed_await_before_cancel": """
async def f(t: asyncio.Task):
    with contextlib.suppress(Exception):
        await work()
        await t
    t.cancel()  # BAD
""",
    "removed_from_enclosing_collection": """
async def f():
    running = []

    async def restart():
        task = asyncio.create_task(work())
        running.append(task)
        running.remove(task)
        task.cancel()  # BAD

    await restart()
    await asyncio.gather(*running)
""",
    "inner_handler_lets_errors_out": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()  # BAD
    try:
        for t in tasks:
            try:
                await t
            except asyncio.CancelledError:
                pass
    except Exception:
        return None
""",
    "filter_with_unknown_predicate": """
async def f(t: asyncio.Task, wanted):
    t.cancel()  # BAD
    await asyncio.gather(*filter(wanted, [t]))
""",
    "return_other_value": """
async def f(t: asyncio.Task):
    t.cancel()  # BAD
    return t.cancelled()
""",
    "cancel_result_checked_backwards": """
async def f(t: asyncio.Task):
    cancelled = t.cancel()  # BAD
    if not cancelled:
        await asyncio.gather(t, return_exceptions=True)
""",
    "cancel_result_overwritten": """
async def f(c, t: asyncio.Task):
    cancelled = t.cancel()  # BAD
    cancelled = c.flag
    if cancelled:
        await asyncio.gather(t, return_exceptions=True)
""",
    "cancel_result_of_other_task": """
async def f(t: asyncio.Task, u: asyncio.Task):
    cancelled = u.cancel()
    t.cancel()  # BAD
    if cancelled:
        await asyncio.gather(t, u, return_exceptions=True)
""",
}

_AV025_SETTLED = {
    "enumerate_loop": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for i, t in enumerate(ts):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "enumerate_as_completed": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for i, t in enumerate(asyncio.as_completed(ts)):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_loop": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for t, name in zip(ts, names):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "enumerate_zip_loop": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for i, (name, t) in enumerate(zip(names, ts), 1):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_strict_slice": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for t, name in zip(ts, names[:2], strict=True):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_appended_names": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    labels = []
    for item in items:
        labels.append(str(item))
    for t, label in zip(ts, labels):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_same_range": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for t, i in zip(ts, range(len(ts))):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "range_index_loop": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for i in range(len(ts)):
        with contextlib.suppress(asyncio.CancelledError):
            await ts[i]
""",
    "range_index_alias": """
async def f(items, flag: bool, names):
    ts = [asyncio.create_task(work()) for _ in items]
    for t in ts:
        t.cancel()
    for i in range(len(ts)):
        if ts[i].done():
            continue
        current = ts[i]
        with contextlib.suppress(asyncio.CancelledError):
            await current
""",
    "zip_equal_literals": """
async def f():
    ts = [asyncio.create_task(work()), asyncio.create_task(work())]
    for t in ts:
        t.cancel()
    for t, name in zip(ts, ("a", "b")):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "zip_same_slice": """
async def f(items):
    first = items[:3]
    ts = [asyncio.create_task(work()) for _ in first]
    for t in ts:
        t.cancel()
    for t, item in zip(ts, first):
        with contextlib.suppress(asyncio.CancelledError):
            await t
""",
    "suppressed_await": """
async def f(t: asyncio.Task):
    t.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await t
""",
    "try_except_await": """
async def f(t: asyncio.Task):
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        pass
""",
    "await_in_finally": """
async def f(flag: bool):
    t = asyncio.create_task(work())
    try:
        if flag:
            return
        await work()
    finally:
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)
""",
    "raise_through_finally": """
async def f(t: asyncio.Task):
    try:
        await work()
    except ValueError:
        t.cancel()
        raise
    finally:
        await asyncio.wait([t])
""",
    "both_branches_await": """
async def f(t: asyncio.Task, flag: bool):
    t.cancel()
    if flag:
        await t
    else:
        await asyncio.wait_for(t, 5)
""",
    "same_condition": """
async def f(flag: bool):
    t = None
    if flag:
        t = asyncio.create_task(work())
    if t is not None:
        t.cancel()
    await work()
    if t is not None:
        await t
""",
    "same_flag": """
async def f(t: asyncio.Task, flag: bool):
    if flag:
        t.cancel()
    await work()
    if flag:
        await t
""",
    "done_check": """
async def f(t: asyncio.Task):
    t.cancel()
    if not t.done():
        await t
""",
    "cancel_result": """
async def f(t: asyncio.Task):
    if t.cancel():
        await t
""",
    "already_awaited": """
async def f(t: asyncio.Task):
    await t
    t.cancel()
""",
    "alias_awaited": """
async def f():
    t = asyncio.create_task(work())
    alias = t
    t.cancel()
    t = None
    await alias
""",
    "container_gathered": """
async def f(n: int):
    tasks = []
    for _ in range(n):
        tasks.append(asyncio.create_task(work()))
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
""",
    "container_awaited_in_loop": """
async def f(tasks: dict[str, asyncio.Task[None]]):
    for t in tasks.values():
        t.cancel()
    for name, t in tasks.items():
        try:
            await t
        except asyncio.CancelledError:
            pass
""",
    "comprehension_cancel": """
async def f(tasks: list[asyncio.Task[None]]):
    [t.cancel() for t in tasks]
    waiter = asyncio.gather(*tasks, return_exceptions=True)
    await waiter
""",
    "appended_before_cancel": """
async def f(others: list[asyncio.Task[None]]):
    t = asyncio.create_task(work())
    others.append(t)
    t.cancel()
    await asyncio.wait(others)
""",
    "pending_covered_by_all_tasks": """
async def f():
    a = asyncio.create_task(work())
    b = asyncio.create_task(work())
    done, pending = await asyncio.wait({a, b}, return_when=asyncio.FIRST_COMPLETED)
    for t in pending:
        t.cancel()
    await asyncio.gather(a, b, return_exceptions=True)
""",
    "awaited_one_by_one": """
async def f():
    a = asyncio.create_task(work())
    b = asyncio.create_task(work())
    for t in (a, b):
        t.cancel()
    await join(a)
    await join(b)
""",
    "timed_wait_then_join": """
async def f(t: asyncio.Task):
    t.cancel()
    done, pending = await asyncio.wait({t}, timeout=0.01)
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
""",
    "timed_wait_returns_pending": """
async def f(t: asyncio.Task):
    t.cancel()
    _, pending = await asyncio.wait({t}, timeout=0.01)
    return pending
""",
    "timed_wait_retry_loop": """
async def f(tasks: set[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()
    while tasks:
        _, tasks = await asyncio.wait(tasks, timeout=1)
""",
    "return_in_collection": """
async def f(t: asyncio.Task, other: asyncio.Task):
    t.cancel()
    return [t, other]
""",
    "handed_to_owner": """
class Pool:
    def __init__(self):
        self._stopping = set()

    async def f(self, t: asyncio.Task):
        t.cancel()
        self._stopping.add(t)
""",
    "handed_to_caller_list": """
async def f(t: asyncio.Task, stopping: list):
    t.cancel()
    stopping.append(t)
""",
    "project_consumer": """
async def f(t: asyncio.Task):
    t.cancel()
    await join(task=t)
""",
    "task_group_owner": """
async def f():
    async with asyncio.TaskGroup() as tg:
        t = tg.create_task(work())
        await work()
        t.cancel()
""",
    "drain_loop_with_inner_suppress": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()
    for t in tasks:
        with contextlib.suppress(asyncio.CancelledError):
            await t
    return len(tasks)
""",
    "collection_of_enclosing_function": """
async def f(n):
    running = []

    async def spawn():
        task = asyncio.create_task(work())
        running.append(task)
        for t in running:
            if t is not task:
                t.cancel()

    for _ in range(n):
        await spawn()
    await asyncio.gather(*running, return_exceptions=True)
""",
    "inner_handler_catches_everything": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()
    try:
        for t in tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
    except Exception:
        return None
""",
    "finally_inside_suppress": """
async def f(t: asyncio.Task):
    t.cancel()
    with contextlib.suppress(Exception):
        try:
            await work()
        finally:
            await t
""",
    "broken_drain_then_gather": """
async def f(tasks: list[asyncio.Task[None]]):
    for t in tasks:
        t.cancel()
    for t in tasks:
        if await t:
            break
    await asyncio.gather(*tasks, return_exceptions=True)
""",
    "optional_tasks_filtered": """
async def f(x, y):
    a = b = None
    if x:
        a = asyncio.create_task(work())
    if y:
        b = asyncio.create_task(work())
    if a:
        a.cancel()
    if b:
        b.cancel()
    await asyncio.gather(*filter(None, [a, b]), return_exceptions=True)
""",
    "optional_tasks_in_generator": """
async def f(x, y):
    a = b = None
    if x:
        a = asyncio.create_task(work())
    if y:
        b = asyncio.create_task(work())
    for t in (a, b):
        if t:
            t.cancel()
    await asyncio.gather(*(t for t in (a, b) if t), return_exceptions=True)
""",
    "optional_tasks_not_none": """
async def f(a: asyncio.Task | None, b: asyncio.Task | None):
    for t in (a, b):
        if t is not None:
            t.cancel()
    await asyncio.gather(*[t for t in (a, b) if t is not None])
""",
    "not_a_task_any_more": """
async def f(loop):
    t = asyncio.create_task(work())
    await t
    t = loop.call_later(1, print)
    t.cancel()
""",
    "cancel_result_in_name": """
async def f(t: asyncio.Task):
    cancelled = t.cancel()
    if cancelled:
        await asyncio.gather(t, return_exceptions=True)

async def g(t: asyncio.Task):
    cancelled: bool = t.cancel()
    if not cancelled:
        return
    await asyncio.gather(t, return_exceptions=True)

async def h(t: asyncio.Task):
    if cancelled := t.cancel():
        await asyncio.gather(t, return_exceptions=True)

async def i(t: asyncio.Task | None):
    cancelled = t is not None and t.cancel()
    if cancelled:
        await asyncio.gather(t, return_exceptions=True)

async def j(tasks: list[asyncio.Task]):
    for t in tasks:
        cancelled = t.cancel()
        if cancelled:
            await asyncio.gather(t, return_exceptions=True)

async def k(t: asyncio.Task):
    t.cancel()
    finished = t.done()
    if not finished:
        await asyncio.gather(t, return_exceptions=True)
""",
}


@pytest.mark.parametrize("name", _AV025_UNSETTLED)
def test_av025_flags_paths_that_leave_the_task_unsettled(tmp_path: Path, name: str) -> None:
    code = _AV025_PRELUDE + _AV025_UNSETTLED[name]
    expected = [i for i, line in enumerate(code.splitlines(), 1) if line.endswith("# BAD")]
    diags = _eval(tmp_path, code, rule_id="AV025")
    assert [d.location.line for d in diags] == expected


@pytest.mark.parametrize("name", _AV025_SETTLED)
def test_av025_accepts_settlement_on_every_path(tmp_path: Path, name: str) -> None:
    code = _AV025_PRELUDE + _AV025_SETTLED[name]
    assert _eval(tmp_path, code, rule_id="AV025") == []


@pytest.mark.parametrize("last", ["await t", "pass"])
def test_av025_path_search_is_bounded(tmp_path: Path, last: str) -> None:
    branches = "".join(
        f"    if c.x{i}:\n        a{i} = t\n    else:\n        b{i} = t\n" for i in range(24)
    )
    names = ", ".join(f"n{i}" for i in range(24))
    aliases = "".join(f"    m{i} = n{i}\n" for i in range(24))
    code = (
        f"{_AV025_PRELUDE}\nasync def f(c, t: asyncio.Task):\n    t.cancel()\n{branches}"
        f"    {last}\n\nasync def g({names}):\n"
        + "".join(f"    n{i} = asyncio.create_task(work())\n" for i in range(24))
        + f"    tasks = [{names}]\n{aliases}    for t in tasks:\n        t.cancel()\n"
        "    await asyncio.gather(*tasks)\n"
    )
    started = time.perf_counter()
    diags = _eval(tmp_path, code, rule_id="AV025")
    assert time.perf_counter() - started < 10
    functions = [d.enclosing_qualname.rpartition(".")[2] for d in diags]
    assert functions == ([] if last == "await t" else ["f"])


def test_av025_optional_aliases_do_not_multiply_paths(tmp_path: Path) -> None:
    branches = "".join(f"    if c.x{i}:\n        a{i} = t\n" for i in range(40))
    code = f"{_AV025_PRELUDE}\nasync def f(c, t: asyncio.Task):\n    t.cancel()\n{branches}"
    assert len(_eval(tmp_path, code, rule_id="AV025")) == 1
    assert _eval(tmp_path, code + "    await t\n", rule_id="AV025") == []


@pytest.mark.parametrize("depth", [20, 150, 600])
def test_av025_follows_long_coroutine_chains(tmp_path: Path, depth: int) -> None:
    chain = "".join(f"async def f{i}(t):\n    await f{i + 1}(t)\n\n" for i in range(depth))
    code = (
        f"{_AV025_PRELUDE}\n{chain}async def f{depth}(t):\n    {{}}\n\n"
        "async def main():\n    t = asyncio.create_task(work())\n    t.cancel()\n    await f0(t)\n"
    )
    assert _eval(tmp_path, code.format("await t"), rule_id="AV025") == []
    unsettled = _eval(tmp_path, code.format("await work()"), rule_id="AV025")
    assert len(unsettled) == (1 if depth == 20 else 0)


def test_av025_zip_lengths_are_collected_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    walks = 0
    collect = cancel_settlement._Bindings.__init__

    def counted(self: Any, *args: Any) -> None:
        nonlocal walks
        walks += 1
        collect(self, *args)

    monkeypatch.setattr(cancel_settlement._Bindings, "__init__", counted)
    names = ", ".join(f"n{i}" for i in range(200))
    code = (
        f"{_AV025_PRELUDE}\nasync def f(ts: list[asyncio.Task], {names}):\n"
        + "".join(f"    x{i} = n0\n" for i in range(2000))
        + "    for t in ts:\n        t.cancel()\n"
        + f"    for t, {names.replace('n', 'm')} in zip(ts, {names}):\n        await t\n"
        + "    for t, y in zip(ts, n0):\n        await t\n" * 100
    )
    started = time.perf_counter()
    assert _eval(tmp_path, code, rule_id="AV025") == []
    assert time.perf_counter() - started < 15
    assert walks == 1


def test_av025_cold_and_warm_cache_agree(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    for prefix, cases in (("bad", _AV025_UNSETTLED), ("good", _AV025_SETTLED)):
        for name, body in cases.items():
            (src / f"{prefix}_{name}.py").write_text(_AV025_PRELUDE + body, encoding="utf-8")
    (src / "good_cross_module.py").write_text(
        "import asyncio\nfrom good_done_check import join\n\n"
        "async def f(t: asyncio.Task):\n    t.cancel()\n    await join(t)\n",
        encoding="utf-8",
    )
    config = AsyncVetConfig(select=("AV025",), use_cache=True, cache_dir=str(tmp_path / "cache"))
    cold, warm = (analyze_paths([src], config=config, root=src).diagnostics for _ in range(2))
    assert cold == warm
    assert {d.location.file.stem for d in cold} == {f"bad_{name}" for name in _AV025_UNSETTLED}


# ---------------------------------------------------------------------------
# Full pipeline integration
# ---------------------------------------------------------------------------


def test_v070_rules_run_through_analyze_paths(tmp_path: Path) -> None:
    code = (
        "import asyncio\n\n"
        "class Account:\n"
        "    def __init__(self) -> None:\n"
        "        self._a_lock = asyncio.Lock()\n"
        "        self._b_lock = asyncio.Lock()\n\n"
        "    async def forward(self, urls: list[str]) -> None:\n"
        "        async with self._a_lock:\n"
        "            async with self._b_lock:\n"
        "                tasks = []\n"
        "                for u in urls:\n"
        "                    tasks.append(asyncio.create_task(work(u)))\n"
        "                await asyncio.gather(*tasks)\n\n"
        "    async def backward(self) -> None:\n"
        "        async with self._b_lock:\n"
        "            async with self._a_lock:\n"
        "                task = asyncio.create_task(work('x'))\n"
        "                task.cancel()\n\n"
        "async def work(u: str) -> str:\n"
        "    return u\n"
    )
    src = tmp_path / "app.py"
    src.write_text(code, encoding="utf-8")
    report = analyze_paths([src], root=tmp_path, config=AsyncVetConfig())
    ids = {d.rule_id for d in report.diagnostics}
    assert {"AV024", "AV025"} <= ids

    # AV006 owns the classic comprehension fan-out; AV023 takes over when selected alone.
    only_av023 = analyze_paths([src], root=tmp_path, config=AsyncVetConfig(select=("AV023",)))
    assert "AV023" in {d.rule_id for d in only_av023.diagnostics}


def test_collect_v070_raw_diagnostics_filters_nested_scopes(tmp_path: Path) -> None:
    code = (
        "import asyncio\n"
        "async def fetch(u: str) -> str:\n"
        "    return u\n\n"
        "async def f(urls: list[str]) -> None:\n"
        "    def inner() -> None:\n"
        "        asyncio.gather(*[fetch(u) for u in urls])\n"
        "    inner()\n"
    )
    index = _index_files(tmp_path, {"sample.py": code})
    mod = next(iter(index.modules.values()))
    fn = next(fn for fn in mod.functions if fn.name == "f")
    assert fn.node is not None
    assert collect_v070_raw_diagnostics(fn.node, fn, None, mod, index, mod.rel_posix) == []


def test_av023_never_flags_local_gather_wrapper(tmp_path: Path) -> None:
    wrapper = (
        "from __future__ import annotations\n"
        "from typing import Awaitable, TypeVar\n\n"
        "T = TypeVar('T')\n\n"
        "async def gather(*coros: Awaitable[T]) -> list[T]:\n"
        "    results: list[T] = []\n"
        "    for coro in coros:\n"
        "        results.append(await coro)\n"
        "    return results\n\n"
        "async def work(u: str) -> str:\n"
        "    return u\n\n"
        "async def fan_out(urls: list[str]) -> list[str]:\n"
        "    return await gather(*(work(u) for u in urls))\n"
    )
    assert _eval(tmp_path, wrapper, rule_id="AV023") == []

    imported_wrapper = (
        "from pydantic_ai._utils import gather\n\n"
        "async def work(u: str) -> str:\n"
        "    return u\n\n"
        "async def fan_out(urls: list[str]) -> list[str]:\n"
        "    return await gather(*(work(u) for u in urls))\n"
    )
    assert _eval(tmp_path, imported_wrapper, rule_id="AV023") == []


def test_av023_still_flags_explicit_asyncio_and_alias_imports(tmp_path: Path) -> None:
    explicit = (
        "import asyncio\n\n"
        "async def work(u: str) -> str:\n"
        "    return u\n\n"
        "async def fan_out(urls: list[str]) -> list[str]:\n"
        "    return await asyncio.gather(*(work(u) for u in urls))\n"
    )
    assert len(_eval(tmp_path, explicit, rule_id="AV023")) == 1

    alias = (
        "from asyncio import gather as agather\n\n"
        "async def work(u: str) -> str:\n"
        "    return u\n\n"
        "async def fan_out(urls: list[str]) -> list[str]:\n"
        "    return await agather(*(work(u) for u in urls))\n"
    )
    assert len(_eval(tmp_path, alias, rule_id="AV023")) == 1
