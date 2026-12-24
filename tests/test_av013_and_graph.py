"""Positive and negative TDD tests for AV013 and `asyncvet graph`."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import pytest

from asyncvet.analyzer import analyze_paths
from asyncvet.cli import main
from asyncvet.config import AsyncVetConfig
from asyncvet.graph import (
    build_blocking_graph,
    build_full_graph,
    render_graph_ascii,
    render_graph_dot,
    render_graph_mermaid,
)
from asyncvet.indexer import index_project
from asyncvet.models import AnalysisReport


def _av013(report: AnalysisReport) -> list[str]:
    return [d.symbol or "" for d in report.diagnostics if d.rule_id == "AV013"]


def test_av013_positive_cases_with_stmt_and_acquire_release(
    analyze_source: Callable[..., AnalysisReport],
) -> None:
    report = analyze_source(
        """
import asyncio
import threading
from contextlib import asynccontextmanager

MOD_RLOCK = threading.RLock()
MOD_SEM = threading.BoundedSemaphore(2)
MOD_COND = threading.Condition()

@asynccontextmanager
async def fake_cm():
    yield 1

async def fake_stream():
    yield 1

class Worker:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    async def hold_attr_with(self) -> None:
        with self._lock:
            await asyncio.sleep(0)

async def hold_local_and_inline_with() -> list[int]:
    local_lock = threading.Lock()
    with local_lock:
        async with fake_cm():
            pass
    with threading.Semaphore(1):
        async for _x in fake_stream():
            pass
    with MOD_RLOCK:
        return [x async for x in fake_stream()]

async def hold_explicit_acquire() -> None:
    MOD_SEM.acquire()
    try:
        await asyncio.sleep(0)
    finally:
        MOD_SEM.release()

async def hold_module_cond() -> None:
    MOD_COND.acquire()
    await asyncio.sleep(0)
    MOD_COND.release()
"""
    )
    av13 = _av013(report)
    assert len(av13) == 6
    assert "self._lock" in av13
    assert "local_lock" in av13
    assert "threading.Semaphore" in av13
    assert "MOD_RLOCK" in av13
    assert "MOD_SEM" in av13
    assert "MOD_COND" in av13


def test_av013_fires_even_when_av003_ignored_and_cache_parity(tmp_path: Path) -> None:
    src = tmp_path / "deadlock.py"
    src.write_text(
        """
import asyncio
import threading

LOCK = threading.Lock()

async def f() -> None:
    with LOCK:
        await asyncio.sleep(0)
""",
        encoding="utf-8",
    )
    cache_dir = tmp_path / ".cache"
    cfg_cold = AsyncVetConfig(ignore=("AV003",), use_cache=False)
    cfg_warm = AsyncVetConfig(ignore=("AV003",), use_cache=True, cache_dir=str(cache_dir))

    r_cold = analyze_paths([src], config=cfg_cold, root=tmp_path)
    r_prime = analyze_paths([src], config=cfg_warm, root=tmp_path)
    r_warm = analyze_paths([src], config=cfg_warm, root=tmp_path)

    assert [d.rule_id for d in r_cold.diagnostics] == ["AV013"]
    assert [d.rule_id for d in r_prime.diagnostics] == ["AV013"]
    assert [d.rule_id for d in r_warm.diagnostics] == ["AV013"]


def test_av013_zero_false_positive_disambiguation(
    analyze_source: Callable[..., AnalysisReport],
) -> None:
    report = analyze_source(
        """
import asyncio
import threading
import anyio
import trio

MOD_LOCK = threading.Lock()

class SafeWorker:
    def __init__(self) -> None:
        self._alock = asyncio.Lock()
        self._tlock = threading.Lock()

    async def use_asyncio_primitives(self) -> None:
        async with self._alock:
            await asyncio.sleep(0)
        sem = asyncio.Semaphore(3)
        async with sem:
            await asyncio.sleep(0)
        cond = asyncio.Condition()
        async with cond:
            await asyncio.sleep(0)

    async def use_anyio_trio_locks(self) -> None:
        alock = anyio.Lock()
        async with alock:
            await asyncio.sleep(0)
        asem = anyio.Semaphore(2)
        async with asem:
            await asyncio.sleep(0)
        tlock = trio.Lock()
        async with tlock:
            await asyncio.sleep(0)

    async def release_strictly_before_await(self) -> int:
        shared = 0
        with self._tlock:
            shared += 1
        await asyncio.sleep(0)

        MOD_LOCK.acquire()
        try:
            shared += 1
        finally:
            MOD_LOCK.release()
        await asyncio.sleep(0)

        MOD_LOCK.acquire()
        shared += 1
        MOD_LOCK.release()
        await asyncio.sleep(0)
        return shared

    async def local_asyncio_lock_shadows_module_lock(self) -> None:
        MOD_LOCK = asyncio.Lock()
        async with MOD_LOCK:
            await asyncio.sleep(0)

    async def nested_async_def_not_awaited_while_holding(self) -> None:
        with self._tlock:
            async def deferred() -> None:
                await asyncio.sleep(0)
            _fn = deferred

    async def inline_suppression(self) -> None:
        with self._tlock:  # asyncvet: ignore[AV003]
            await asyncio.sleep(0)  # asyncvet: ignore[AV013]

def sync_function_with_lock() -> int:
    with MOD_LOCK:
        return 1
"""
    )
    av13_diags = [d for d in report.diagnostics if d.rule_id == "AV013"]
    assert av13_diags == []
    # Also ensure local shadowing didn't trigger AV003 on `local_asyncio_lock_shadows_module_lock`.
    av03_lines = {
        d.location.line
        for d in report.diagnostics
        if d.rule_id == "AV003" and "shadows_module_lock" in d.enclosing_qualname
    }
    assert av03_lines == set()


def test_cli_graph_ascii_mermaid_dot_all_and_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "gateway.py").write_text(
        """
import requests

def post_charge() -> int:
    return requests.post("https://example.invalid/charge", timeout=5).status_code
""",
        encoding="utf-8",
    )
    (tmp_path / "service.py").write_text(
        """
from gateway import post_charge

def charge() -> int:
    return post_charge()
""",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        """
import time
from service import charge

async def handle_order() -> int:
    return charge()

async def sleepy_endpoint() -> None:
    time.sleep(0.1)
""",
        encoding="utf-8",
    )

    # ascii
    capsys.readouterr()
    assert main(["graph", str(tmp_path), "--format", "ascii"]) == 0
    ascii_out = capsys.readouterr().out
    assert "api.handle_order" in ascii_out
    assert "service.charge" in ascii_out
    assert "gateway.post_charge" in ascii_out
    assert "requests.post" in ascii_out
    assert "time.sleep" in ascii_out

    # mermaid
    capsys.readouterr()
    assert main(["graph", str(tmp_path), "--format", "mermaid"]) == 0
    mermaid_out = capsys.readouterr().out
    assert mermaid_out.startswith("flowchart LR")
    assert "api.handle_order" in mermaid_out
    assert "requests.post" in mermaid_out
    assert "-->" in mermaid_out

    # dot + --output
    dot_file = tmp_path / "out.dot"
    assert main(["graph", str(tmp_path), "--format", "dot", "--output", str(dot_file)]) == 0
    dot_out = dot_file.read_text(encoding="utf-8")
    assert dot_out.startswith("digraph asyncvet_callgraph")
    assert "->" in dot_out
    assert "requests.post" in dot_out

    # empty blocking graph
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "ok.py").write_text(
        "def end() -> None:\n    pass\n\nasync def run() -> None:\n    end()\n",
        encoding="utf-8",
    )
    capsys.readouterr()
    assert main(["graph", str(clean_dir), "--format", "ascii"]) == 0
    assert "No blocking call chains found" in capsys.readouterr().out

    capsys.readouterr()
    assert main(["graph", str(clean_dir), "--format", "mermaid", "--all"]) == 0
    all_mermaid = capsys.readouterr().out
    assert all_mermaid.startswith("flowchart LR")
    assert "ok.run" in all_mermaid
    # Reserved Mermaid keyword `end` must never be emitted as a bare node ID `end[...]` or `--> end`
    for line in all_mermaid.splitlines()[1:]:
        assert not line.strip().startswith("end[")
        assert not line.strip().endswith(" end")

    assert main(["graph", str(tmp_path / "missing_dir")]) == 2


def test_graph_edge_budget_keeps_nodes_edges_and_chains_consistent(tmp_path: Path) -> None:
    source = tmp_path / "chain.py"
    source.write_text(
        "import time\n"
        "def helper() -> None:\n"
        "    time.sleep(0)\n"
        "async def endpoint() -> None:\n"
        "    helper()\n",
        encoding="utf-8",
    )
    index = index_project([source], tmp_path, AsyncVetConfig())

    blocking = build_blocking_graph(index, AsyncVetConfig(), max_edges=1)
    assert len(blocking.edges) == 1
    assert blocking.truncated
    incident_ids = {edge.source for edge in blocking.edges} | {
        edge.target for edge in blocking.edges
    }
    assert all(node.id in incident_ids for node in blocking.nodes)
    assert blocking.chains == (("chain.endpoint", "chain.helper"),)

    exactly_source = tmp_path / "exact.py"
    exactly_source.write_text(
        "def helper() -> None:\n    return None\nasync def endpoint() -> None:\n    helper()\n",
        encoding="utf-8",
    )
    exactly_index = index_project([exactly_source], tmp_path, AsyncVetConfig())
    exactly_full = build_full_graph(exactly_index, AsyncVetConfig(), max_edges=1)
    assert len(exactly_full.edges) == 1
    assert exactly_full.nodes
    assert not exactly_full.truncated


def test_blocking_graph_shared_prefix_preserves_complete_admitted_chains(tmp_path: Path) -> None:
    source = tmp_path / "shared.py"
    source.write_text(
        "import time\n"
        "def helper() -> None:\n"
        "    time.sleep(0)\n"
        "    open('fixture.txt')\n"
        "async def endpoint() -> None:\n"
        "    helper()\n",
        encoding="utf-8",
    )
    index = index_project([source], tmp_path, AsyncVetConfig())
    graph = build_blocking_graph(index, AsyncVetConfig(), max_edges=3)
    assert len(graph.edges) == 3
    assert not graph.truncated
    by_id = {node.id: node.label for node in graph.nodes}
    admitted = {(by_id[edge.source], by_id[edge.target]) for edge in graph.edges}
    assert len(graph.chains) == 2
    assert all(
        len(chain) == 3 and chain[:2] == ("shared.endpoint", "shared.helper")
        for chain in graph.chains
    )
    assert all((src, dst) in admitted for chain in graph.chains for src, dst in pairwise(chain))


def test_blocking_graph_budget_never_adds_orphan_nodes_or_truncates_duplicates(
    tmp_path: Path,
) -> None:
    source = tmp_path / "budget.py"
    source.write_text(
        "import time\n"
        "async def first() -> None:\n"
        "    time.sleep(0)\n"
        "    time.sleep(0)\n"
        "async def second() -> None:\n"
        "    time.sleep(0)\n",
        encoding="utf-8",
    )
    index = index_project([source], tmp_path, AsyncVetConfig())
    graph = build_blocking_graph(index, AsyncVetConfig(), max_edges=1)
    assert graph.truncated
    assert len(graph.edges) == 1
    ids = {edge.source for edge in graph.edges} | {edge.target for edge in graph.edges}
    assert {node.id for node in graph.nodes} == ids

    source.write_text(
        "import time\nasync def first() -> None:\n    time.sleep(0)\n    time.sleep(0)\n",
        encoding="utf-8",
    )
    index = index_project([source], tmp_path, AsyncVetConfig())
    graph = build_blocking_graph(index, AsyncVetConfig(), max_edges=1)
    assert len(graph.edges) == 1
    assert not graph.truncated
    assert len(graph.chains) == 1
    zero = build_blocking_graph(index, AsyncVetConfig(), max_edges=0)
    assert zero.truncated and not zero.nodes
    assert "truncated" in render_graph_ascii(zero).lower()


def test_graph_renderers_mark_truncation_consistently() -> None:
    from asyncvet.graph import CallGraphData, GraphEdge, GraphNode

    graph = CallGraphData(
        nodes=(GraphNode("n0", "a.run", "async"), GraphNode("n1", "helper", "sync")),
        edges=(GraphEdge("n0", "n1"),),
        chains=(("a.run", "helper"),),
        truncated=True,
    )

    ascii_out = render_graph_ascii(graph)
    mermaid_out = render_graph_mermaid(graph)
    dot_out = render_graph_dot(graph)
    assert "truncated" in ascii_out.lower()
    assert "truncated" in mermaid_out.lower()
    assert "truncated" in dot_out.lower()


@pytest.mark.parametrize(
    "source",
    [
        """
from contextlib import ExitStack as Stack
from threading import Lock as ThreadLock

async def example() -> None:
    with Stack() as stack:
        stack.enter_context(ThreadLock())
        await pause()  # flagged: threading.Lock
        stack.close()
        await pause()
        stack.enter_context(ThreadLock())
        await pause()  # flagged: threading.Lock
    await pause()
""",
        """
import contextlib as ctx
import threading

OUTER = threading.Lock()
INNER = threading.RLock()

async def example() -> None:
    with ctx.ExitStack() as stack:
        stack.enter_context(OUTER)
        with ctx.ExitStack() as other:
            other.enter_context(INNER)
            other.close()
            await pause()  # flagged: OUTER
        await pause()  # flagged: OUTER
    await pause()
""",
        """
from contextlib import ExitStack
import threading

LOCK = threading.Lock()

async def example() -> None:
    with ExitStack() as stack:
        stack.enter_context(LOCK)
        transferred = stack.pop_all()
        stack.close()
        await pause()  # flagged: LOCK
    await pause()  # flagged: LOCK
""",
        """
import asyncio
import contextlib
import threading
from contextlib import ExitStack

LOCK = threading.Lock()

async def fake_constructor(ExitStack) -> None:
    with ExitStack() as stack:
        stack.enter_context(LOCK)
        await pause()

async def shadowed_lock(LOCK) -> None:
    with ExitStack() as stack:
        stack.enter_context(LOCK)
        await pause()

async def rebound_stack(other) -> None:
    with ExitStack() as stack:
        stack = other
        stack.enter_context(LOCK)
        await pause()

async def safe_lock() -> None:
    with ExitStack() as stack:
        stack.enter_context(asyncio.Lock())
        await pause()

async def async_stack() -> None:
    async with contextlib.AsyncExitStack() as stack:
        stack.enter_context(LOCK)
        await pause()

async def exception_exit() -> None:
    try:
        with ExitStack() as stack:
            stack.enter_context(LOCK)
            raise ValueError()
    except ValueError:
        await pause()

async def loop_reenters_stack() -> None:
    for _ in range(2):
        try:
            with ExitStack() as stack:
                await pause()
                stack.enter_context(LOCK)
                raise ValueError()
        except ValueError:
            await pause()
""",
    ],
)
def test_av013_direct_exitstack_scopes(
    analyze_source: Callable[..., AnalysisReport],
    source: str,
) -> None:
    expected = [
        (line_no, line.split("# flagged: ", 1)[1])
        for line_no, line in enumerate(source.splitlines(), start=1)
        if "# flagged: " in line
    ]
    report = analyze_source(source)
    assert [(d.location.line, d.symbol) for d in report.diagnostics if d.rule_id == "AV013"] == (
        expected
    )


def test_av013_exitstack_cache_parity_and_branching_close(tmp_path: Path) -> None:
    source = tmp_path / "branching.py"
    source.write_text(
        """
from contextlib import ExitStack
import threading

LOCK = threading.Lock()

async def maybe_close(should_close: bool) -> None:
    with ExitStack() as stack:
        stack.enter_context(LOCK)
        if should_close:
            stack.close()
        await pause()
    await pause()
""",
        encoding="utf-8",
    )
    options = [
        AsyncVetConfig(use_cache=False),
        AsyncVetConfig(use_cache=True, cache_dir=str(tmp_path / ".cache")),
    ]
    for config in [options[0], options[1], options[1]]:
        report = analyze_paths([source], config=config, root=tmp_path)
        assert [
            (d.location.line, d.symbol) for d in report.diagnostics if d.rule_id == "AV013"
        ] == [(12, "LOCK")]


def test_av013_helper_contextmanager_and_aliased_exitstack(
    analyze_source: Callable[..., AnalysisReport],
) -> None:
    report = analyze_source(
        """
import asyncio
import contextlib
import threading

_lock = threading.Lock()
_alock = asyncio.Lock()

@contextlib.contextmanager
def hold_sync_lock():
    with _lock:
        yield

@contextlib.asynccontextmanager
async def hold_async_lock():
    async with _alock:
        yield

async def bad_helper_cm() -> None:
    with hold_sync_lock():
        await asyncio.sleep(0)

async def bad_aliased_exitstack() -> None:
    stack = contextlib.ExitStack()
    with stack:
        alias = stack
        alias.enter_context(_lock)
        await asyncio.sleep(0)

async def good_helper_before_await() -> None:
    with hold_sync_lock():
        x = 1
    await asyncio.sleep(0)
    async with hold_async_lock():
        await asyncio.sleep(0)
"""
    )
    bad = [
        d
        for d in report.diagnostics
        if d.rule_id == "AV013"
        and d.enclosing_qualname.endswith(("bad_helper_cm", "bad_aliased_exitstack"))
    ]
    good = [
        d
        for d in report.diagnostics
        if d.rule_id == "AV013" and d.enclosing_qualname.endswith("good_helper_before_await")
    ]
    assert len(bad) == 2, [d.message for d in bad]
    assert good == []
