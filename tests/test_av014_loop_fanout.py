from __future__ import annotations

import time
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
    "conditional_error_counter": """
async def f(items):
    errors = 0
    async with asyncio.TaskGroup() as tg:
        for item in items:
            if not item:
                errors += 1
            if errors > 3:
                break
            tg.create_task(work(item))  # BAD
""",
    "error_counter_in_handler": """
async def f(items):
    errors = 0
    for item in items:
        asyncio.create_task(work(item))  # BAD
        try:
            await work(item)
        except ValueError:
            errors += 1
            if errors > 3:
                break
""",
    "counter_skipped_by_continue": """
async def f(items):
    count = 0
    for item in items:
        if count > 3:
            break
        asyncio.create_task(work(item))  # BAD
        if not item:
            continue
        count += 1
""",
    "counter_skipped_by_exception": """
async def f(items):
    count = 0
    for item in items:
        try:
            await work(item)
            count += 1
        except ValueError:
            pass
        if count > 3:
            break
        asyncio.create_task(work(item))  # BAD
""",
    "shield_with_timeout": """
async def f(items):
    for item in items:
        t = asyncio.create_task(work(item))  # BAD
        try:
            await asyncio.wait_for(asyncio.shield(t), 0.01)
        except TimeoutError:
            pass
""",
    "wait_with_outer_timeout": """
async def f(items):
    tasks = []
    for item in items:
        tasks.append(asyncio.create_task(work(item)))  # BAD
        try:
            await asyncio.wait_for(asyncio.wait(tasks), timeout=0.01)
        except TimeoutError:
            pass
""",
    "slice_grows": """
async def f(items):
    batch = items[:10]
    batch.extend(items)
    for item in batch:
        asyncio.create_task(work(item))  # BAD
""",
    "slice_only_on_some_paths": """
async def f(items, short):
    if short:
        items = items[:10]
    for item in items:
        asyncio.create_task(work(item))  # BAD
""",
    "slice_without_drain_in_outer_loop": """
async def f(items):
    for i in range(0, len(items), 10):
        batch = items[i : i + 10]
        for item in batch:
            asyncio.create_task(work(item))  # BAD
""",
    "limiter_parameter_without_type": """
async def f(items, sem):
    async def one(item):
        async with sem:
            await work(item)

    for item in items:
        asyncio.create_task(one(item))  # BAD
""",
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
    "stale_size_flag": """
async def f(items, size):
    tasks = []
    full = len(tasks) >= size
    for i in items:
        tasks.append(asyncio.create_task(work(i)))  # BAD
        if full:
            await asyncio.gather(*tasks)
            tasks = []
""",
    "size_flag_overwritten": """
async def f(items, size, other):
    tasks = []
    for i in items:
        tasks.append(asyncio.create_task(work(i)))  # BAD
        full = len(tasks) >= size
        full = other
        if full:
            await asyncio.gather(*tasks)
            tasks = []
""",
    "size_flag_on_wrong_branch": """
async def f(items, size):
    tasks = []
    for i in items:
        tasks.append(asyncio.create_task(work(i)))  # BAD
        full = len(tasks) >= size
        if not full:
            await asyncio.gather(*tasks)
            tasks = []
""",
    "size_is_subtracted": """
async def f(items):
    tasks = []
    for i in items:
        tasks.append(asyncio.create_task(work(i)))  # BAD
        if 100 - len(tasks) >= 10:
            await asyncio.gather(*tasks)
            tasks = []
""",
}

_BOUNDED = {
    "counter_after_the_check": """
async def f(items):
    count = 0
    for item in items:
        if count >= 10:
            break
        count += 1
        asyncio.create_task(work(item))
""",
    "counter_after_the_spawn": """
async def f(items):
    count = 0
    for item in items:
        if count >= 10:
            break
        asyncio.create_task(work(item))
        count += 1
""",
    "counter_next_to_a_conditional_spawn": """
async def f(items):
    count = 0
    tasks = []
    for item in items:
        if not item:
            continue
        if item != 1:
            tasks.append(asyncio.create_task(work(item)))
            count += 1
        if count >= 10:
            await asyncio.gather(*tasks)
            tasks.clear()
            count = 0
""",
    "counter_in_try": """
async def f(items):
    count = 0
    for item in items:
        try:
            await work(item)
            count += 1
            if count > 3:
                break
        except ValueError:
            continue
        asyncio.create_task(work(item))
""",
    "shield_without_timeout": """
async def f(items):
    for item in items:
        t = asyncio.create_task(work(item))
        await asyncio.wait_for(asyncio.shield(t), None)
""",
    "timeout_cancels_task": """
async def f(items):
    for item in items:
        t = asyncio.create_task(work(item))
        try:
            await asyncio.wait_for(t, 0.01)
        except TimeoutError:
            pass
""",
    "named_slice": """
async def f(items):
    for i in range(0, len(items), 10):
        batch = items[i : i + 10]
        async with asyncio.TaskGroup() as tg:
            for item in batch:
                tg.create_task(work(item))
""",
    "named_slice_gathered": """
async def f(items):
    for i in range(0, len(items), 10):
        batch = items[i : i + 10]
        tasks = []
        for item in batch:
            tasks.append(asyncio.create_task(work(item)))
        await asyncio.gather(*tasks)
""",
    "limiter_parameter_with_type": """
async def f(items, sem: asyncio.Semaphore):
    async def one(item):
        async with sem:
            await work(item)

    for item in items:
        asyncio.create_task(one(item))
""",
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
    "size_with_constant_offset": """
async def f(items, limit):
    ts = []
    for n, i in enumerate(items):
        ts.append(asyncio.create_task(work(i)))
        if (n + 1) % limit == 0:
            await asyncio.gather(*ts)
            ts = []
    n = 0
    for i in items:
        ts.append(asyncio.create_task(work(i)))
        if not (1 + n) % limit:
            await asyncio.gather(*ts)
            ts = []
        n += 1
    for i in items:
        if len(ts) + 1 > limit:
            await asyncio.gather(*ts)
            ts = []
        ts.append(asyncio.create_task(work(i)))
    for i in items:
        ts.append(asyncio.create_task(work(i)))
        if len(ts) - 1 == 9:
            await asyncio.gather(*ts)
            ts = []
""",
    "size_flag": """
async def f(items, size):
    ts = []
    for i in items:
        ts.append(asyncio.create_task(work(i)))
        full = len(ts) >= size
        if full:
            await asyncio.gather(*ts)
            ts = []
    for i in items:
        ts.append(asyncio.create_task(work(i)))
        has_room: bool = len(ts) < size
        if has_room:
            continue
        await asyncio.gather(*ts)
        ts.clear()
    for i in items:
        ts.append(asyncio.create_task(work(i)))
        if full := len(ts) >= size:
            await asyncio.gather(*ts)
            ts = []
    for n, i in enumerate(items):
        ts.append(asyncio.create_task(work(i)))
        last = (n + 1) % size == 0
        if last:
            await asyncio.gather(*ts)
            ts = []
    n = 0
    for i in items:
        ts.append(asyncio.create_task(work(i)))
        n += 1
        last = n % size == 0
        if last:
            await asyncio.gather(*ts)
            ts = []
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


@pytest.mark.parametrize("both", [False, True])
def test_av014_path_search_is_bounded(
    both: bool, analyze_source: Callable[..., AnalysisReport]
) -> None:
    branches = "".join(
        f"        if c.x{i}:\n            a{i} = t\n"
        + (f"        else:\n            b{i} = t\n" if both else "")
        for i in range(24)
    )
    head = "async def {}(c, items):\n    for i in items:\n        t = asyncio.create_task(work(i))"
    source = (
        f"{_PRELUDE}\n{head.format('good')}\n{branches}        await t\n"
        f"\n{head.format('bad')}  # BAD\n{branches}"
    )
    started = time.perf_counter()
    report = analyze_source(source, config=AsyncVetConfig(select=("AV014",)))
    assert time.perf_counter() - started < 10
    assert _flagged_lines(report) == _spawn_lines(source)


@pytest.mark.parametrize(
    "spawn",
    [
        "asyncio.create_task(work(i))",
        "tasks.append(asyncio.create_task(work(i)))",
        "asyncio.create_task(limited(i, sem))",
    ],
)
def test_av014_many_spawns_in_one_loop(
    spawn: str, analyze_source: Callable[..., AnalysisReport]
) -> None:
    count = 600
    source = (
        f"{_PRELUDE}\nasync def limited(i, sem):\n    async with sem:\n        await work(i)\n\n"
        "async def f(items, sem: asyncio.Semaphore):\n    tasks = []\n    for i in items:\n"
        + f"        {spawn}\n"
        * count
    )
    started = time.perf_counter()
    report = analyze_source(source, config=AsyncVetConfig(select=("AV014",)))
    assert time.perf_counter() - started < 15
    assert len(_flagged_lines(report)) == (0 if "limited" in spawn else count)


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
