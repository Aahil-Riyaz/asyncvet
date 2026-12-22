"""TDD tests for the v0.7.0 compiler-grade rules (`AV023`, `AV024`, `AV025`)."""

from __future__ import annotations

import ast
from pathlib import Path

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
