"""Tests for the Windows spawn-safe parallel indexing engine (`asyncvet.parallel`)."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor as RealProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from asyncvet import parallel
from asyncvet.analyzer import analyze_index
from asyncvet.cache import compute_source_sha256
from asyncvet.config import AsyncVetConfig
from asyncvet.indexer import (
    ProjectIndex,
    discover_python_files,
    index_project,
    save_uncached_modules_to_cache,
)
from asyncvet.models import RawIntraDiagnostic
from asyncvet.parallel import (
    DEFAULT_MAX_WORKERS,
    PARALLEL_MIN_FILES,
    index_project_parallel,
    resolve_job_count,
)


def _snapshot_index(index: ProjectIndex) -> dict[str, Any]:
    """Extract all non-AST semantic metadata from *index* for strict parity assertions."""
    modules_snap: dict[str, Any] = {}
    for mod_name, mod in index.modules.items():
        modules_snap[mod_name] = {
            "module_name": mod.module_name,
            "file": mod.file,
            "rel_posix": mod.rel_posix,
            "suppressions": mod.suppressions,
            "imports": dict(mod.imports),
            "raw_imports": dict(mod.raw_imports),
            "reexports": dict(mod.reexports),
            "star_imports": list(mod.star_imports),
            "dunder_all": mod.dunder_all,
            "public_names": sorted(mod.public_names),
            "module_var_types": dict(mod.module_var_types),
            "from_cache": mod.from_cache,
            "file_sha256": mod.file_sha256,
            "file_size": mod.file_size,
            "file_mtime_ns": mod.file_mtime_ns,
            "class_keys": list(mod.classes.keys()),
            "function_qualnames": [fn.qualname for fn in mod.functions],
        }

    classes_snap: dict[str, Any] = {}
    for cls_qual, cls_info in index.classes.items():
        classes_snap[cls_qual] = {
            "qualname": cls_info.qualname,
            "name": cls_info.name,
            "module_name": cls_info.module_name,
            "bases": cls_info.bases,
            "raw_bases": cls_info.raw_bases,
            "methods": dict(cls_info.methods),
            "attr_types": dict(cls_info.attr_types),
            "attr_type_union": dict(cls_info.attr_type_union),
            "attr_element_types": dict(cls_info.attr_element_types),
            "properties": dict(cls_info.properties),
            "abstract_methods": cls_info.abstract_methods,
            "is_protocol": cls_info.is_protocol,
            "is_abc": cls_info.is_abc,
            "has_async_limiter": cls_info.has_async_limiter,
        }

    functions_snap: dict[str, Any] = {}
    for fn_qual, fn in index.functions.items():
        functions_snap[fn_qual] = {
            "qualname": fn.qualname,
            "name": fn.name,
            "module_name": fn.module_name,
            "file": fn.file,
            "rel_posix": fn.rel_posix,
            "line": fn.line,
            "col": fn.col,
            "is_async": fn.is_async,
            "is_async_generator": fn.is_async_generator,
            "is_async_context_manager": fn.is_async_context_manager,
            "class_qualname": fn.class_qualname,
            "calls": list(fn.calls),
            "local_types": dict(fn.local_types),
            "local_type_union": dict(fn.local_type_union),
            "local_element_types": dict(fn.local_element_types),
            "return_types": fn.return_types,
            "param_depends": dict(fn.param_depends),
            "local_partials": dict(fn.local_partials),
            "var_call_bindings": dict(fn.var_call_bindings),
            "has_async_limiter": fn.has_async_limiter,
            "is_noreturn": fn.is_noreturn,
            "returns_coroutine": fn.returns_coroutine,
            "has_opaque_decorator": fn.has_opaque_decorator,
            "coro_var_drops": fn.coro_var_drops,
            "param_names": fn.param_names,
            "invoked_param_names": fn.invoked_param_names,
            "has_overload_stub": fn.has_overload_stub,
        }

    return {
        "root": index.root,
        "module_keys": list(index.modules.keys()),
        "modules": modules_snap,
        "class_keys": list(index.classes.keys()),
        "classes": classes_snap,
        "function_keys": list(index.functions.keys()),
        "functions": functions_snap,
        "subclasses": dict(index.subclasses),
        "protocol_implementors": dict(index.protocol_implementors),
        "property_names": set(index.property_names),
        "parse_errors": list(index.parse_errors),
        "files_scanned": index.files_scanned,
        "cache_hits": index.cache_hits,
        "cache_misses": index.cache_misses,
        "higher_order_fn_names": set(index._higher_order_fn_names),
    }


def _build_large_fixture_project(root: Path, *, extra_workers: int = 54) -> list[Path]:
    """Create a 64+ file realistic async Python package exercising all rule families."""
    pkg = root / "app"
    core = pkg / "core"
    services = pkg / "services"
    workers = pkg / "workers"
    for directory in (pkg, core, services, workers):
        directory.mkdir(parents=True, exist_ok=True)

    (pkg / "__init__.py").write_text(
        """
from .core import BlockingStore, RepoPort, SafeStore, build_blocking_store, run_with_retry
from .core import abort_forever

__all__ = [
    "BlockingStore",
    "RepoPort",
    "SafeStore",
    "abort_forever",
    "build_blocking_store",
    "run_with_retry",
]
""",
        encoding="utf-8",
    )

    (core / "__init__.py").write_text(
        """
from .di import build_blocking_store, build_inferred_http, build_safe_store, run_with_retry
from .ports import BaseGateway, BlockingStore, RepoPort, SafeStore, abort_forever

__all__ = [
    "BaseGateway",
    "BlockingStore",
    "RepoPort",
    "SafeStore",
    "abort_forever",
    "build_blocking_store",
    "build_inferred_http",
    "build_safe_store",
    "run_with_retry",
]
""",
        encoding="utf-8",
    )

    (core / "ports.py").write_text(
        """
from __future__ import annotations

import asyncio
import dataclasses
import time
from abc import ABC, abstractmethod
from collections.abc import Coroutine
from typing import Any, NoReturn, Protocol


class RepoPort(Protocol):
    def load(self, key: str) -> str: ...


class BaseGateway(ABC):
    @abstractmethod
    def send(self, payload: str) -> None: ...


class BlockingStore:
    def load(self, key: str) -> str:
        time.sleep(0.05)
        return key

    @property
    def cached_payload(self) -> str:
        time.sleep(0.02)
        return "payload"


class SafeStore:
    def load(self, key: str) -> str:
        return key.upper()


@dataclasses.dataclass
class BaseService:
    store: BlockingStore


@dataclasses.dataclass
class DerivedService(BaseService):
    stores: list[BlockingStore]


class SyncGateway(BaseGateway):
    def send(self, payload: str) -> None:
        time.sleep(0.03)


def abort_forever(reason: str) -> NoReturn:
    raise SystemExit(reason)


async def remote_coro(item_id: int) -> int:
    await asyncio.sleep(0)
    return item_id


def make_coro_factory(item_id: int) -> Coroutine[Any, Any, int]:
    return remote_coro(item_id)
""",
        encoding="utf-8",
    )

    (core / "di.py").write_text(
        """
from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import httpx

from .ports import BlockingStore, SafeStore

T = TypeVar("T")


def build_blocking_store() -> BlockingStore:
    return BlockingStore()


def build_safe_store() -> SafeStore:
    return SafeStore()


def build_inferred_http():
    return httpx.Client()


def run_with_retry(fn: Callable[[], T], attempts: int = 2) -> T:
    for _ in range(attempts):
        return fn()
    return fn()


class CallbackRunner:
    def execute(self, work: Callable[[], T]) -> T:
        return work()
""",
        encoding="utf-8",
    )

    (services / "__init__.py").write_text("", encoding="utf-8")

    (services / "routes.py").write_text(
        """
from __future__ import annotations

import asyncio
import threading
import time
from typing import Annotated

import aiohttp
from fastapi import Depends

from app import (
    BlockingStore,
    RepoPort,
    SafeStore,
    abort_forever,
    build_blocking_store,
    run_with_retry,
)
from app.core.di import CallbackRunner, build_inferred_http, build_safe_store
from app.core.ports import (
    BaseGateway,
    DerivedService,
    make_coro_factory,
    remote_coro,
)


def _sync_callback_work() -> int:
    time.sleep(0.05)
    return 1


async def route_direct_and_suppressed() -> None:
    time.sleep(0.1)
    time.sleep(0.2)  # asyncvet: ignore[AV001]


async def route_transitive_di_and_inheritance(
    derived: DerivedService,
    gw: BaseGateway,
    bad_repo: RepoPort = Depends(build_blocking_store),
    safe_repo: Annotated[RepoPort, Depends(build_safe_store)] = ...,  # type: ignore[assignment]
) -> str:
    _ = derived.store.load("a")
    _ = derived.store.cached_payload
    for st in derived.stores:
        st.load("b")
    gw.send("ping")
    bad_repo.load("c")
    client = build_inferred_http()
    client.get("https://example.invalid")
    run_with_retry(_sync_callback_work)
    runner = CallbackRunner()
    runner.execute(_sync_callback_work)
    return safe_repo.load("ok")


async def route_dangling_tasks() -> None:
    asyncio.create_task(remote_coro(1))
    asyncio.create_task(remote_coro(2))  # noqa: AV005


async def route_cancel_swallow_and_noreturn() -> None:
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        pass

    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        abort_forever("terminated")


_GLOBAL_LOCK = threading.Lock()


async def route_sync_lock_across_await() -> None:
    with _GLOBAL_LOCK:
        await asyncio.sleep(0)


async def route_unawaited_coro(flag: bool) -> None:
    coro = remote_coro(42)
    if flag:
        await coro
    make_coro_factory(7)


async def route_tight_loop() -> None:
    counter = 0
    while True:
        counter += 1


async def route_unclosed_resource() -> None:
    session = aiohttp.ClientSession()
    _ = session
""",
        encoding="utf-8",
    )

    (services / "star_consumer.py").write_text(
        """
from __future__ import annotations

from app import *


async def consume_star_reexports() -> None:
    store = build_blocking_store()
    store.load("star")
""",
        encoding="utf-8",
    )

    (services / "bounded_gather.py").write_text(
        """
from __future__ import annotations

import asyncio

from app.core.ports import remote_coro


async def unbounded_fanout(items: list[int]) -> list[int]:
    return await asyncio.gather(*(remote_coro(i) for i in items))


async def bounded_fanout(items: list[int]) -> list[int]:
    sem = asyncio.Semaphore(4)

    async def _one(val: int) -> int:
        async with sem:
            return await remote_coro(val)

    return await asyncio.gather(*(_one(i) for i in items))
""",
        encoding="utf-8",
    )

    (workers / "__init__.py").write_text("", encoding="utf-8")
    for idx in range(extra_workers):
        worker_file = workers / f"worker_{idx:03d}.py"
        if idx % 7 == 0:
            content = f"""
from __future__ import annotations

import asyncio
import time

from app.core.ports import BlockingStore, remote_coro


def sync_helper_{idx}(store: BlockingStore) -> str:
    return store.load("k{idx}")


async def run_worker_{idx}(store: BlockingStore) -> str:
    time.sleep(0.01)
    if {idx} % 2 == 0:
        asyncio.create_task(remote_coro({idx}))
    return sync_helper_{idx}(store)
"""
        elif idx % 5 == 0:
            content = f"""
from __future__ import annotations

import asyncio
import threading


class WorkerUnit_{idx}:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    async def step(self) -> None:
        with self._lock:
            await asyncio.sleep(0)
"""
        elif idx % 9 == 0:
            content = f"""
from __future__ import annotations

import aiohttp


async def open_leaked_{idx}() -> None:
    sess = aiohttp.ClientSession()
    _ = sess
"""
        else:
            content = f"""
from __future__ import annotations

import asyncio


async def clean_worker_{idx}(x: int) -> int:
    await asyncio.sleep(0)
    return x + {idx}
"""
        worker_file.write_text(content, encoding="utf-8")

    files = discover_python_files((root,), root, AsyncVetConfig())
    assert len(files) >= PARALLEL_MIN_FILES
    return files


def test_resolve_job_count_valid_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert resolve_job_count("auto") == DEFAULT_MAX_WORKERS
    assert resolve_job_count("AUTO") == DEFAULT_MAX_WORKERS
    assert resolve_job_count("  Auto  ") == DEFAULT_MAX_WORKERS

    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    assert resolve_job_count("auto") == 3

    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert resolve_job_count("auto") == 1

    assert resolve_job_count(1) == 1
    assert resolve_job_count(4) == 4
    assert resolve_job_count("2") == 2
    assert resolve_job_count("  12 ") == 12

    invalid_values: list[Any] = [
        0,
        -1,
        -99,
        "0",
        "-4",
        True,
        False,
        1.5,
        2.0,
        "1.5",
        "abc",
        "",
        " ",
    ]
    for bad in invalid_values:
        with pytest.raises(ValueError, match="Invalid jobs value"):
            resolve_job_count(bad)


def test_small_repo_and_jobs_one_never_instantiate_process_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for idx in range(5):
        (tmp_path / f"mod_{idx}.py").write_text(
            f"import time\nasync def f_{idx}() -> None:\n    time.sleep(0.01)\n",
            encoding="utf-8",
        )
    files = discover_python_files((tmp_path,), tmp_path, AsyncVetConfig())
    assert len(files) < PARALLEL_MIN_FILES

    def _forbid_pool(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ProcessPoolExecutor must not be instantiated on fast path")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _forbid_pool)

    cfg = AsyncVetConfig()
    seq = index_project(files, tmp_path, cfg)

    # Small repo (< PARALLEL_MIN_FILES) skips pool even with jobs=4.
    par_small = index_project_parallel(files, tmp_path, cfg, jobs=4)
    assert _snapshot_index(par_small) == _snapshot_index(seq)
    assert analyze_index(par_small, cfg) == analyze_index(seq, cfg)

    # jobs=1 skips pool even when min_files is lowered below len(files).
    par_one = index_project_parallel(files, tmp_path, cfg, jobs=1, min_files=1)
    assert _snapshot_index(par_one) == _snapshot_index(seq)

    # Empty file list skips pool even when min_files=0.
    par_empty = index_project_parallel([], tmp_path, cfg, jobs=4, min_files=0)
    assert par_empty.files_scanned == 0

    # Invalid jobs still raises ValueError before small-repo fast path.
    with pytest.raises(ValueError, match="Invalid jobs value"):
        index_project_parallel(files, tmp_path, cfg, jobs=0)


@pytest.mark.parametrize("jobs", [2, 4])
def test_parallel_60_plus_files_full_parity_with_sequential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    jobs: int,
) -> None:
    files = _build_large_fixture_project(tmp_path)
    assert len(files) >= 60
    cfg = AsyncVetConfig()

    pool_creations = 0
    seen_max_workers: list[int | None] = []

    class _CountingPool(RealProcessPoolExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal pool_creations
            pool_creations += 1
            seen_max_workers.append(kwargs.get("max_workers"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _CountingPool)

    seq_index = index_project(files, tmp_path, cfg)
    par_index = index_project_parallel(files, tmp_path, cfg, jobs=jobs)

    # Single ProcessPoolExecutor per run (no double spawn!).
    assert pool_creations == 1
    assert seen_max_workers == [jobs]

    # 100% identical ProjectIndex metadata.
    assert _snapshot_index(par_index) == _snapshot_index(seq_index)

    # No AST objects leaked across worker boundary.
    assert all(mod.tree is None for mod in par_index.modules.values())
    assert all(fn.node is None for fn in par_index.functions.values())
    assert all(mod.cached_intra_diagnostics is not None for mod in par_index.modules.values())

    # 100% identical analyze_index() diagnostics.
    seq_diags = analyze_index(seq_index, cfg)
    par_diags = analyze_index(par_index, cfg)
    assert par_diags == seq_diags

    # Verify all target rule families actually exercised in the fixture.
    rule_ids = {d.rule_id for d in par_diags}
    expected_rules = {
        "AV001",
        "AV002",
        "AV005",
        "AV006",
        "AV007",
        "AV013",
        "AV015",
        "AV016",
        "AV017",
    }
    assert expected_rules.issubset(rule_ids)

    # Verify inline suppressions and cross-module NoReturn handler worked identically.
    route_diags = [d for d in par_diags if d.location.file.name == "routes.py"]
    assert sum(1 for d in route_diags if d.rule_id == "AV007") == 1
    assert sum(1 for d in route_diags if d.rule_id == "AV005") == 1


def test_parallel_source_overrides_parity(tmp_path: Path) -> None:
    files = _build_large_fixture_project(tmp_path)
    target_clean = tmp_path / "app" / "workers" / "worker_001.py"
    target_noisy = tmp_path / "app" / "workers" / "worker_007.py"
    target_huge = tmp_path / "app" / "workers" / "worker_002.py"

    overrides = {
        target_clean: (
            "from __future__ import annotations\n"
            "import asyncio\n"
            "import time\n"
            "async def overridden_bad() -> None:\n"
            "    time.sleep(0.5)\n"
            "    asyncio.create_task(asyncio.sleep(0))\n"
        ),
        target_noisy: (
            "from __future__ import annotations\n"
            "import asyncio\n"
            "async def overridden_clean() -> None:\n"
            "    await asyncio.sleep(0)\n"
        ),
        target_huge: "# " + ("x" * 5000) + "\n",
    }

    cfg = AsyncVetConfig(max_file_size_bytes=4096)
    seq_index = index_project(files, tmp_path, cfg, source_overrides=overrides)
    par_index = index_project_parallel(files, tmp_path, cfg, jobs=4, source_overrides=overrides)

    assert _snapshot_index(par_index) == _snapshot_index(seq_index)
    assert analyze_index(par_index, cfg) == analyze_index(seq_index, cfg)

    par_diags = analyze_index(par_index, cfg)
    assert any(d.location.file == target_clean and d.rule_id == "AV001" for d in par_diags)
    assert not any(d.location.file == target_noisy for d in par_diags)
    assert any(path == target_huge for path, _ in par_index.parse_errors)


def test_parallel_disk_cache_cold_warm_and_partial_parity(tmp_path: Path) -> None:
    files = _build_large_fixture_project(tmp_path)
    cache_dir = tmp_path / ".parallel_cache"
    cfg_no_cache = AsyncVetConfig(use_cache=False)
    cfg_cache = AsyncVetConfig(use_cache=True, cache_dir=str(cache_dir))

    seq_cold = index_project(files, tmp_path, cfg_no_cache)
    seq_diags = analyze_index(seq_cold, cfg_no_cache)

    # Cold parallel run with caching enabled populates file_sha256 and from_cache=False.
    par_cold = index_project_parallel(files, tmp_path, cfg_cache, jobs=2)
    assert par_cold.cache_hits == 0
    assert par_cold.cache_misses == len(files)
    assert all(not mod.from_cache for mod in par_cold.modules.values())
    assert all(bool(mod.file_sha256) for mod in par_cold.modules.values())
    assert analyze_index(par_cold, cfg_cache) == seq_diags

    save_uncached_modules_to_cache(par_cold, cfg_cache)
    assert cache_dir.is_dir()

    # Warm parallel run hits disk cache for all files and preserves 100% diagnostic parity.
    par_warm = index_project_parallel(files, tmp_path, cfg_cache, jobs=4)
    assert par_warm.cache_hits == len(files)
    assert par_warm.cache_misses == 0
    assert all(mod.from_cache for mod in par_warm.modules.values())
    assert analyze_index(par_warm, cfg_cache) == seq_diags

    # Mutate two files and verify partial cache hit + parity with fresh sequential run.
    edited_a = tmp_path / "app" / "workers" / "worker_003.py"
    edited_b = tmp_path / "app" / "workers" / "worker_004.py"
    edited_a.write_text(
        "import time\nasync def added_blocking() -> None:\n    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    edited_b.write_text(
        (
            "import asyncio\n"
            "async def added_task() -> None:\n"
            "    asyncio.create_task(asyncio.sleep(0))\n"
        ),
        encoding="utf-8",
    )

    seq_after = index_project(files, tmp_path, cfg_no_cache)
    par_partial = index_project_parallel(files, tmp_path, cfg_cache, jobs=2)
    assert par_partial.cache_hits == len(files) - 2
    assert par_partial.cache_misses == 2
    assert analyze_index(par_partial, cfg_cache) == analyze_index(seq_after, cfg_no_cache)


def test_parallel_corrupted_files_resilience_matches_sequential(tmp_path: Path) -> None:
    files = _build_large_fixture_project(tmp_path, extra_workers=46)
    bad_syntax = tmp_path / "app" / "workers" / "zz_bad_syntax.py"
    bad_utf8 = tmp_path / "app" / "workers" / "zz_bad_utf8.py"
    bad_oversize = tmp_path / "app" / "workers" / "zz_oversize.py"
    missing_file = tmp_path / "app" / "workers" / "zz_missing.py"

    bad_syntax.write_text("async def broken(:\n    pass\n", encoding="utf-8")
    bad_utf8.write_bytes(b"\xff\xfe\x00\x80def invalid_utf8():\n    pass\n")
    bad_oversize.write_text("# " + ("a" * 8192) + "\n", encoding="utf-8")

    all_files = sorted(
        [*files, bad_syntax, bad_utf8, bad_oversize, missing_file], key=lambda p: p.as_posix()
    )
    cfg = AsyncVetConfig(max_file_size_bytes=4096)

    seq_index = index_project(all_files, tmp_path, cfg)
    par_index = index_project_parallel(all_files, tmp_path, cfg, jobs=4)

    assert len(seq_index.parse_errors) == 4
    assert par_index.parse_errors == seq_index.parse_errors
    assert _snapshot_index(par_index) == _snapshot_index(seq_index)
    assert analyze_index(par_index, cfg) == analyze_index(seq_index, cfg)


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: PermissionError("sem_open blocked in sandbox"),
        lambda: OSError("cannot allocate shared memory"),
        lambda: RuntimeError("process pool broken"),
    ],
)
def test_sandbox_pool_failure_falls_back_to_sequential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_factory: Callable[[], Exception],
) -> None:
    files = _build_large_fixture_project(tmp_path, extra_workers=48)
    cfg = AsyncVetConfig()

    class _FailingPool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise exc_factory()

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _FailingPool)

    seq_index = index_project(files, tmp_path, cfg)
    par_index = index_project_parallel(files, tmp_path, cfg, jobs=2)

    assert _snapshot_index(par_index) == _snapshot_index(seq_index)
    assert analyze_index(par_index, cfg) == analyze_index(seq_index, cfg)


def test_sandbox_pool_execution_failure_falls_back_to_sequential(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _build_large_fixture_project(tmp_path, extra_workers=48)
    cfg = AsyncVetConfig()

    class _BrokenExecutionPool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._args = args
            self._kwargs = kwargs

        def __enter__(self) -> _BrokenExecutionPool:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def submit(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("worker process terminated unexpectedly")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _BrokenExecutionPool)

    seq_index = index_project(files, tmp_path, cfg)
    par_index = index_project_parallel(files, tmp_path, cfg, jobs=2)

    assert _snapshot_index(par_index) == _snapshot_index(seq_index)
    assert analyze_index(par_index, cfg) == analyze_index(seq_index, cfg)


def test_worker_cache_eviction_and_stage2_miss_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify run_id change evicts prior cache entries and size bound is enforced.
    monkeypatch.setattr(parallel, "_MAX_WORKER_AST_CACHE_ENTRIES", 3)
    parallel._WORKER_AST_CACHE.clear()
    parallel._WORKER_CURRENT_RUN_ID = ""

    sample = tmp_path / "sample.py"
    sample.write_text(
        "import time\nasync def slow() -> None:\n    time.sleep(0.1)\n",
        encoding="utf-8",
    )
    items = [(i, str(sample), f"sample_{i}.py", f"sample_{i}", None) for i in range(5)]
    res_run1 = parallel._index_file_chunk(
        items,
        run_id="run-1",
        max_file_size_bytes=1024 * 1024,
        use_cache=False,
        cache_root_str="",
        config_key="",
        now_ns=0,
    )
    assert len(res_run1) == 5
    assert len(parallel._WORKER_AST_CACHE) == 3
    assert all(key[0] == "run-1" for key in parallel._WORKER_AST_CACHE)

    # Switching run_id evicts all run-1 entries.
    parallel._index_file_chunk(
        items[:1],
        run_id="run-2",
        max_file_size_bytes=1024 * 1024,
        use_cache=False,
        cache_root_str="",
        config_key="",
        now_ns=0,
    )
    assert len(parallel._WORKER_AST_CACHE) == 1
    assert all(key[0] == "run-2" for key in parallel._WORKER_AST_CACHE)

    # Clear cache completely to force Stage 2 disk & override re-parse fallback.
    parallel._WORKER_AST_CACHE.clear()
    empty_snapshot = {
        "classes": {},
        "fn_return_types": {},
        "coro_producer_fns": [],
        "property_names": [],
        "higher_order_fn_names": [],
    }
    stage2_out = parallel._collect_bodies_chunk(
        [
            {
                "module_name": "sample",
                "file_path": str(sample),
                "rel_posix": "sample.py",
                "source_sha": compute_source_sha256(sample.read_bytes()),
                "file_sha256": "",
                "file_size": 0,
                "file_mtime_ns": 0,
                "override_text": None,
                "resolved_imports": {"time": "time"},
                "reexports": {},
                "fn_meta": {},
            },
            {
                "module_name": "override_mod",
                "file_path": str(tmp_path / "does_not_exist.py"),
                "rel_posix": "does_not_exist.py",
                "source_sha": "override-sha",
                "file_sha256": "",
                "file_size": 0,
                "file_mtime_ns": 0,
                "override_text": (
                    "import asyncio\n"
                    "async def leak() -> None:\n"
                    "    asyncio.create_task(asyncio.sleep(0))\n"
                ),
                "resolved_imports": {"asyncio": "asyncio"},
                "reexports": {},
                "fn_meta": {},
            },
        ],
        empty_snapshot,
        run_id="run-2",
        root_str=str(tmp_path),
        extra_offloads=(),
        config_key="",
    )
    assert len(stage2_out) == 2
    assert (
        stage2_out[0]["payload"]["module"]["functions"][0]["calls"][0]["callee_raw"] == "time.sleep"
    )
    assert any(
        d["rule_id"] == "AV005" for d in stage2_out[1]["payload"]["module"]["intra_diagnostics"]
    )
    parallel._WORKER_AST_CACHE.clear()


def test_collect_module_intra_diagnostics_supports_extra_hooks(tmp_path: Path) -> None:
    target = tmp_path / "hooked.py"
    target.write_text("async def sample() -> None:\n    return None\n", encoding="utf-8")
    cfg = AsyncVetConfig()
    idx = index_project([target], tmp_path, cfg)
    mod = next(iter(idx.modules.values()))

    def _custom_hook(
        fn_node: Any,
        fn_info: Any,
        get_cfg: Any,
        module: Any,
        project: Any,
    ) -> list[RawIntraDiagnostic]:
        _ = (get_cfg(), module, project)
        return [
            RawIntraDiagnostic(
                rule_id="AV018",
                line=fn_node.lineno,
                col=1,
                end_line=fn_node.lineno,
                end_col=10,
                message="synthetic hook diagnostic",
                symbol=fn_info.qualname,
                suggestion=None,
                expression="sample",
                enclosing_qualname=fn_info.qualname,
            )
        ]

    raw = parallel._collect_module_intra_diagnostics(
        mod,
        idx,
        cfg,
        extra_intra_hooks=(_custom_hook,),
    )
    assert any(item.rule_id == "AV018" and item.symbol == "hooked.sample" for item in raw)


def test_auto_jobs_worker_scaling_buckets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 16)

    expected_auto_buckets = [
        (0, 1),
        (47, 1),
        (48, 1),
        (55, 1),
        (95, 1),
        (96, 2),
        (143, 2),
        (144, 3),
        (191, 3),
        (200, 4),
        (247, 5),
        (308, 6),
        (531, DEFAULT_MAX_WORKERS),
    ]
    for file_count, expected_workers in expected_auto_buckets:
        assert parallel._effective_worker_count("auto", file_count) == expected_workers
        assert parallel._effective_worker_count("AUTO", file_count) == expected_workers
        assert parallel._effective_worker_count("  Auto  ", file_count) == expected_workers

    # CPU count still bounds auto scaling on lower-core machines.
    monkeypatch.setattr(os, "cpu_count", lambda: 3)
    assert parallel._effective_worker_count("auto", 55) == 1
    assert parallel._effective_worker_count("auto", 308) == 3

    # Explicit integer jobs honor the exact requested worker count (capped only by file_count).
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert parallel._effective_worker_count(2, 60) == 2
    assert parallel._effective_worker_count("2", 60) == 2
    assert parallel._effective_worker_count(4, 60) == 4
    assert parallel._effective_worker_count(8, 10, min_files=1) == 8
    assert parallel._effective_worker_count(16, 10, min_files=1) == 10


def test_auto_jobs_adaptive_pool_spawning_and_explicit_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    cfg = AsyncVetConfig()

    medium_root = tmp_path / "medium_55"
    medium_root.mkdir()
    for idx in range(55):
        body = (
            f"import time\nasync def f_{idx}() -> None:\n    time.sleep(0.01)\n"
            if idx % 10 == 0
            else f"import asyncio\nasync def f_{idx}() -> None:\n    await asyncio.sleep(0)\n"
        )
        (medium_root / f"m_{idx:03d}.py").write_text(body, encoding="utf-8")
    medium_files = discover_python_files((medium_root,), medium_root, cfg)
    assert len(medium_files) == 55

    # 55 files with jobs="auto" scales to 1 worker -> zero ProcessPoolExecutor creation.
    def _forbid_pool(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("jobs='auto' should not spawn a pool for 55 files")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _forbid_pool)
    seq_medium = index_project(medium_files, medium_root, cfg, _allow_parallel=False)
    auto_medium = index_project_parallel(medium_files, medium_root, cfg, jobs="auto")
    auto_medium_upper = index_project_parallel(medium_files, medium_root, cfg, jobs="AUTO")
    assert _snapshot_index(auto_medium) == _snapshot_index(seq_medium)
    assert _snapshot_index(auto_medium_upper) == _snapshot_index(seq_medium)
    assert analyze_index(auto_medium, cfg) == analyze_index(seq_medium, cfg)

    # Track real pool max_workers for explicit jobs=2 (60 files) and auto scaling (204 files).
    seen_max_workers: list[int | None] = []

    class _RecordingPool(RealProcessPoolExecutor):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_max_workers.append(kwargs.get("max_workers"))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", _RecordingPool)

    # Explicit jobs=2 on 60 files still uses 2 workers.
    for idx in range(55, 60):
        (medium_root / f"m_{idx:03d}.py").write_text(
            f"import asyncio\nasync def f_{idx}() -> None:\n    await asyncio.sleep(0)\n",
            encoding="utf-8",
        )
    sixty_files = discover_python_files((medium_root,), medium_root, cfg)
    assert len(sixty_files) == 60
    explicit_idx = index_project_parallel(sixty_files, medium_root, cfg, jobs=2)
    assert seen_max_workers == [2]
    assert analyze_index(explicit_idx, cfg) == analyze_index(
        index_project(sixty_files, medium_root, cfg, _allow_parallel=False),
        cfg,
    )

    # 204 files with jobs="auto" scales up cleanly to 4 workers (204 // 48 == 4), not 8.
    seen_max_workers.clear()
    large_root = tmp_path / "large_204"
    large_root.mkdir()
    for idx in range(204):
        body = (
            f"import time\nasync def g_{idx}() -> None:\n    time.sleep(0.01)\n"
            if idx % 25 == 0
            else f"import asyncio\nasync def g_{idx}() -> None:\n    await asyncio.sleep(0)\n"
        )
        (large_root / f"l_{idx:03d}.py").write_text(body, encoding="utf-8")
    large_files = discover_python_files((large_root,), large_root, cfg)
    assert len(large_files) == 204

    seq_large = index_project(large_files, large_root, cfg, _allow_parallel=False)
    auto_large = index_project_parallel(large_files, large_root, cfg, jobs="auto")
    assert seen_max_workers == [4]
    assert _snapshot_index(auto_large) == _snapshot_index(seq_large)
    assert analyze_index(auto_large, cfg) == analyze_index(seq_large, cfg)
