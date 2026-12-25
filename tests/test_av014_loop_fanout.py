from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from asyncvet import analyze_paths
from asyncvet.config import AsyncVetConfig
from asyncvet.models import AnalysisReport


def test_av014_flags_unbounded_taskgroup_and_create_task_loops(
    analyze_source: Callable[..., AnalysisReport],
) -> None:
    report = analyze_source(
        """
import asyncio
import anyio

async def work(item: str) -> None:
    await asyncio.sleep(0)

async def bad_taskgroup(items: list[str]) -> None:
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(work(item))

async def bad_async_for(stream) -> None:
    async with asyncio.TaskGroup() as tg:
        async for item in stream:
            tg.create_task(work(item))

async def bad_anyio_nursery(items: list[str]) -> None:
    async with anyio.create_task_group() as tg:
        for item in items:
            tg.start_soon(work, item)

async def bad_create_task_wait(items: list[str]) -> None:
    tasks = []
    for item in items:
        tasks.append(asyncio.create_task(work(item)))
    await asyncio.wait(tasks)
"""
    )
    av014_funcs = {
        d.enclosing_qualname.split(".")[-1] for d in report.diagnostics if d.rule_id == "AV014"
    }
    assert av014_funcs == {
        "bad_taskgroup",
        "bad_async_for",
        "bad_anyio_nursery",
        "bad_create_task_wait",
    }


def test_av014_exempts_limiters_small_ranges_and_inloop_drains(
    tmp_path: Path,
) -> None:
    (tmp_path / "workers.py").write_text(
        """
import asyncio

_SEM = asyncio.Semaphore(8)

async def bounded_worker(item: str) -> None:
    async with _SEM:
        await asyncio.sleep(0)
""",
        encoding="utf-8",
    )
    target = tmp_path / "pipelines.py"
    target.write_text(
        """
import asyncio
from workers import bounded_worker

async def work(item: int) -> None:
    await asyncio.sleep(0)

async def good_local_semaphore(items: list[int]) -> None:
    sem = asyncio.Semaphore(10)
    async def run(x: int) -> None:
        async with sem:
            await work(x)
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(run(item))

async def good_cross_file_bounded_callee(items: list[str]) -> None:
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(bounded_worker(item))

async def good_small_constant_range() -> None:
    async with asyncio.TaskGroup() as tg:
        for idx in range(5):
            tg.create_task(work(idx))

async def good_small_tuple() -> None:
    async with asyncio.TaskGroup() as tg:
        for idx in (1, 2, 3):
            tg.create_task(work(idx))

async def good_per_iteration_await(items: list[int]) -> None:
    for idx in items:
        t = asyncio.create_task(work(idx))
        await t

async def good_batched_wait(items: list[int]) -> None:
    pending = set()
    for idx in items:
        pending.add(asyncio.create_task(work(idx)))
        if len(pending) >= 10:
            _done, pending = await asyncio.wait(pending)
    if pending:
        await asyncio.wait(pending)
""",
        encoding="utf-8",
    )
    report = analyze_paths([tmp_path], config=AsyncVetConfig(), root=tmp_path)
    av014 = [d for d in report.diagnostics if d.rule_id == "AV014"]
    assert av014 == []


_PRELUDE = """
import asyncio
import functools
import itertools
import anyio

async def work(item) -> None:
    await asyncio.sleep(0)

async def log(item) -> None:
    await asyncio.sleep(0)

"""


def _flagged_lines(report: AnalysisReport) -> list[int]:
    return [d.location.line for d in report.diagnostics if d.rule_id == "AV014"]


def _spawn_lines(source: str) -> list[int]:
    return [i for i, line in enumerate(source.splitlines(), 1) if line.endswith("# BAD")]


_UNBOUNDED = {
    "unrelated_len": """
async def f(items):
    async with asyncio.TaskGroup() as tg:
        for item in items:
            print(len(item))
            tg.create_task(work(item))  # BAD
""",
    "unused_limiter": """
async def f(items):
    sem = asyncio.Semaphore(4)
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(work(item))  # BAD
""",
    "unrelated_await": """
async def f(items, ready):
    async with asyncio.TaskGroup() as tg:
        for item in items:
            await ready
            tg.create_task(work(item))  # BAD
""",
    "unrelated_gather": """
async def f(items, others):
    async with asyncio.TaskGroup() as tg:
        for item in items:
            await asyncio.gather(*others)
            tg.create_task(work(item))  # BAD
""",
    "limiter_released_before_task_runs": """
async def f(items):
    sem = asyncio.Semaphore(4)
    async with asyncio.TaskGroup() as tg:
        for item in items:
            async with sem:
                tg.create_task(work(item))  # BAD
""",
    "limiter_created_per_task": """
async def bounded(item):
    sem = asyncio.Semaphore(4)
    async with sem:
        await work(item)

async def f(items):
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(bounded(item))  # BAD
""",
    "limiter_created_per_iteration": """
async def bounded(sem, item):
    async with sem:
        await work(item)

async def f(items):
    async with asyncio.TaskGroup() as tg:
        for item in items:
            sem = asyncio.Semaphore(4)
            tg.create_task(bounded(sem, item))  # BAD
""",
    "limiter_guards_nothing": """
_SEM = asyncio.Semaphore(4)

async def bounded(item):
    async with _SEM:
        pass
    await work(item)

async def f(items):
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(bounded(item))  # BAD
""",
    "other_nested_function_is_limited": """
async def f(items):
    sem = asyncio.Semaphore(4)
    async def bounded(item):
        async with sem:
            await work(item)
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(work(item))  # BAD
""",
    "class_limiter_not_used_by_target": """
class Service:
    def __init__(self):
        self._sem = asyncio.Semaphore(4)

    async def bounded(self, item):
        async with self._sem:
            await work(item)

    async def plain(self, item):
        await work(item)

    async def f(self, items):
        async with asyncio.TaskGroup() as tg:
            for item in items:
                tg.create_task(self.plain(item))  # BAD
""",
    "conditional_await": """
async def f(items, flag):
    for item in items:
        t = asyncio.create_task(work(item))  # BAD
        if flag:
            await t
""",
    "await_skipped_by_continue": """
async def f(items):
    for item in items:
        t = asyncio.create_task(work(item))  # BAD
        if item:
            continue
        await t
""",
    "rebound_handle": """
async def f(items, other):
    for item in items:
        t = asyncio.create_task(work(item))  # BAD
        t = other
        await t
""",
    "timed_wait": """
async def f(items):
    for item in items:
        t = asyncio.create_task(work(item))  # BAD
        await asyncio.wait({t}, timeout=1)
""",
    "conditional_batch_check": """
async def f(items, flag):
    pending = set()
    for item in items:
        pending.add(asyncio.create_task(work(item)))  # BAD
        if flag and len(pending) >= 10:
            _, pending = await asyncio.wait(pending)
""",
    "batch_check_on_other_collection": """
async def f(items):
    pending, done = set(), []
    for item in items:
        pending.add(asyncio.create_task(work(item)))  # BAD
        if len(done) >= 10:
            await asyncio.gather(*done)
""",
    "batch_is_cleared_but_not_awaited": """
async def f(items):
    pending = []
    for item in items:
        pending.append(asyncio.create_task(work(item)))  # BAD
        if len(pending) >= 10:
            pending.clear()
""",
    "batch_size_depends_on_input": """
async def f(items):
    pending = []
    for item in items:
        pending.append(asyncio.create_task(work(item)))  # BAD
        if len(pending) >= len(items):
            await asyncio.gather(*pending)
            pending = []
""",
    "first_completed_without_update": """
async def f(items):
    pending = set()
    for item in items:
        pending.add(asyncio.create_task(work(item)))  # BAD
        if len(pending) >= 10:
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
""",
    "inner_loop_of_group_is_dynamic": """
async def f(groups):
    for group in groups:
        async with asyncio.TaskGroup() as tg:
            for item in group:
                tg.create_task(work(item))  # BAD
""",
}

_BOUNDED = {
    "direct_await": """
async def f(items):
    for item in items:
        await asyncio.create_task(work(item))
""",
    "await_in_try": """
async def f(items, flag):
    for item in items:
        try:
            t = asyncio.create_task(work(item))
            if flag:
                print(item)
            await t
        except ValueError:
            continue
""",
    "alias_await": """
async def f(items):
    for item in items:
        t = asyncio.create_task(work(item))
        alias = t
        t = None
        await asyncio.wait_for(alias, 5)
""",
    "await_on_both_branches": """
async def f(items, flag):
    for item in items:
        t = asyncio.create_task(work(item))
        if flag:
            await t
        else:
            await asyncio.gather(t)
""",
    "gather_and_clear": """
async def f(items, limit):
    tasks = []
    for item in items:
        t = asyncio.create_task(work(item))
        tasks.append(t)
        if len(tasks) == limit:
            await asyncio.gather(*tasks)
            tasks.clear()
    await asyncio.gather(*tasks)
""",
    "check_before_spawn": """
async def f(items):
    pending = set()
    for item in items:
        while len(pending) >= 10:
            _, pending = await asyncio.wait(
                pending, timeout=1, return_when=asyncio.FIRST_COMPLETED
            )
        pending.add(asyncio.create_task(work(item)))
""",
    "discard_callback": """
async def f(items):
    pending = set()
    for item in items:
        if len(pending) >= 10:
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        t = asyncio.create_task(work(item))
        pending.add(t)
        t.add_done_callback(pending.discard)
""",
    "pop_oldest": """
async def f(items):
    queue = []
    for item in items:
        queue.append(asyncio.create_task(work(item)))
        if len(queue) > 10:
            await queue.pop(0)
""",
    "counter_batches": """
async def f(items):
    tasks = []
    for i, item in enumerate(items, 1):
        tasks.append(asyncio.create_task(work(item)))
        if i % 10 == 0:
            await asyncio.gather(*tasks)
            tasks = []
""",
    "drain_helper": """
async def drain(tasks):
    await asyncio.gather(*tasks)
    tasks.clear()

async def f(items):
    tasks = []
    for item in items:
        tasks.append(asyncio.create_task(work(item)))
        if len(tasks) >= 10:
            await drain(tasks)
""",
    "sliced_task_group": """
async def f(items):
    for i in range(0, len(items), 10):
        async with asyncio.TaskGroup() as tg:
            for item in items[i : i + 10]:
                tg.create_task(work(item))
""",
    "itertools_batched": """
async def f(items):
    for batch in itertools.batched(items, 10):
        async with asyncio.TaskGroup() as tg:
            for item in batch:
                tg.create_task(work(item))
""",
    "acquire_before_spawn": """
async def f(items):
    sem = asyncio.Semaphore(4)
    async with asyncio.TaskGroup() as tg:
        for item in items:
            await sem.acquire()
            t = tg.create_task(work(item))
            t.add_done_callback(lambda _: sem.release())
""",
    "limiter_alias_and_argument": """
async def bounded(limit, coro):
    async with limit:
        await coro

async def f(items):
    sem = asyncio.Semaphore(4)
    limiter = sem
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(bounded(limiter, work(item)))
""",
    "limiter_parameter": """
async def f(items, sem: asyncio.Semaphore):
    async def bounded(item):
        await sem.acquire()
        try:
            await work(item)
        finally:
            sem.release()
    async with anyio.create_task_group() as tg:
        for item in items:
            tg.start_soon(functools.partial(bounded, item))
""",
    "limited_method": """
class Service:
    def __init__(self):
        self._sem = asyncio.Semaphore(4)

    async def _bounded(self, item):
        async with self._sem:
            await work(item)

    async def _delegate(self, item):
        await self._bounded(item)

    async def f(self, items):
        async with asyncio.TaskGroup() as tg:
            for item in items:
                coro = self._delegate(item)
                tg.create_task(coro)
""",
    "optional_limiter": """
class Service:
    def __init__(self, size):
        self._sem = asyncio.Semaphore(size) if size else None

    async def _bounded(self, item):
        if self._sem is None:
            return await work(item)
        async with self._sem:
            return await work(item)

    async def f(self, items):
        async with asyncio.TaskGroup() as tg:
            for item in items:
                tg.create_task(self._bounded(item))

async def f(items, size, extra: asyncio.Semaphore | None = None):
    sem = asyncio.Semaphore(size) if size else None
    async def local(item):
        if sem is None:
            return await work(item)
        async with sem:
            return await work(item)
    async def passed(item):
        async with extra:
            await work(item)
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(local(item))
            tg.create_task(passed(item))
""",
    "limiter_given_to_library": """
async def f(items):
    limiter = anyio.CapacityLimiter(4)
    async def threaded(item):
        await anyio.to_thread.run_sync(print, item, limiter=limiter)
    async with anyio.create_task_group() as tg:
        for item in items:
            tg.start_soon(threaded, item)
""",
}


@pytest.mark.parametrize("name", _UNBOUNDED)
def test_av014_reports_fanout_without_proven_bound(
    name: str, analyze_source: Callable[..., AnalysisReport]
) -> None:
    source = _PRELUDE + _UNBOUNDED[name]
    report = analyze_source(source, config=AsyncVetConfig(select=("AV014",)))
    assert _flagged_lines(report) == _spawn_lines(source)


@pytest.mark.parametrize("name", _BOUNDED)
def test_av014_accepts_proven_bounds(
    name: str, analyze_source: Callable[..., AnalysisReport]
) -> None:
    config = AsyncVetConfig(select=("AV014",))
    assert _flagged_lines(analyze_source(_PRELUDE + _BOUNDED[name], config=config)) == []


def test_av014_cold_and_warm_cache_agree(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    for group, cases in (("bad", _UNBOUNDED), ("good", _BOUNDED)):
        for name, body in cases.items():
            (src / f"{group}_{name}.py").write_text(_PRELUDE + body, encoding="utf-8")
    (src / "limits.py").write_text(
        "import asyncio\nSEM = asyncio.Semaphore(4)\n\n"
        "async def bounded(item):\n    async with SEM:\n        await asyncio.sleep(0)\n",
        encoding="utf-8",
    )
    (src / "cross_module.py").write_text(
        "import asyncio\nfrom limits import SEM, bounded\n\n"
        "async def local(item):\n    async with SEM:\n        await asyncio.sleep(0)\n\n"
        "async def f(items):\n    async with asyncio.TaskGroup() as tg:\n"
        "        for item in items:\n            tg.create_task(bounded(item))\n"
        "            tg.create_task(local(item))\n",
        encoding="utf-8",
    )
    config = AsyncVetConfig(select=("AV014",), use_cache=True, cache_dir=str(tmp_path / "cache"))
    runs = [analyze_paths([src], config=config, root=src).diagnostics for _ in range(2)]
    assert runs[0] == runs[1]
    assert {d.location.file.stem for d in runs[0]} == {f"bad_{name}" for name in _UNBOUNDED}
