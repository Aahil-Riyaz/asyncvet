"""Hardening tests for runtime guard concurrency, cancellation, patching, and pytest plugin."""

from __future__ import annotations

import asyncio
import builtins
import concurrent.futures
import contextlib
import contextvars
import socket
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from asyncvet import guard as guard_mod
from asyncvet.guard import BlockingCallError, TaskLeakError, loop_guard


async def test_concurrent_tasks_isolate_guard_violations_and_settings() -> None:
    g_a = loop_guard(block_io=True, mode="record")
    g_b = loop_guard(block_io=False, mode="record")

    async def task_a() -> None:
        async with g_a:
            await asyncio.sleep(0.01)
            time.sleep(0.002)
            await asyncio.sleep(0.01)

    async def task_b() -> None:
        async with g_b:
            time.sleep(0.002)
            await asyncio.sleep(0.02)

    await asyncio.gather(task_a(), task_b())
    assert len(g_a.violations) == 1
    assert g_b.violations == []
    assert guard_mod._PATCH_REFCOUNT == 0


async def test_nested_guards_restore_outer_policy_on_exit(tmp_path: Path) -> None:
    target = tmp_path / "nested.txt"
    async with loop_guard(block_io=True, allow_open=False):
        async with loop_guard(block_io=True, allow_open=True):
            with open(target, "w", encoding="utf-8") as fh:
                fh.write("inner-ok")
        # Exiting inner allow_open=True must restore outer allow_open=False!
        with pytest.raises(BlockingCallError, match=r"open"), open(target, encoding="utf-8") as fh:
            fh.read()


def test_multiple_threads_and_independent_event_loops(tmp_path: Path) -> None:
    errors: list[BaseException] = []
    f1 = tmp_path / "t1.txt"
    f2 = tmp_path / "t2.txt"

    def run_guarded_loop() -> None:
        async def _main() -> None:
            async with loop_guard(block_io=True):
                await asyncio.sleep(0.01)
                with pytest.raises(BlockingCallError), open(f1, "w", encoding="utf-8") as fh:
                    fh.write("blocked")

        try:
            asyncio.run(_main())
        except BaseException as exc:
            errors.append(exc)

    def run_unguarded_loop() -> None:
        async def _main() -> None:
            await asyncio.sleep(0.005)
            with open(f2, "w", encoding="utf-8") as fh:
                fh.write("allowed")

        try:
            asyncio.run(_main())
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_guarded_loop)
    t2 = threading.Thread(target=run_unguarded_loop)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert not errors
    assert f2.read_text(encoding="utf-8") == "allowed"
    assert guard_mod._PATCH_REFCOUNT == 0


async def test_worker_thread_executor_allowed_while_loop_guarded(tmp_path: Path) -> None:
    out_file = tmp_path / "executor.txt"

    def _worker() -> str:
        time.sleep(0.002)
        conn = sqlite3.connect(":memory:")
        conn.close()
        with open(out_file, "w", encoding="utf-8") as fh:
            fh.write("worker-ok")
        return out_file.read_text(encoding="utf-8")

    loop = asyncio.get_running_loop()
    async with loop_guard():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            res = await loop.run_in_executor(pool, _worker)
    assert res == "worker-ok"


async def test_cancellation_during_aenter_and_body_restores_patches() -> None:
    orig_sleep = time.sleep
    orig_open = open

    # 1. Cancel inside guarded body with lag watchdog active
    async def body_cancel() -> None:
        async with loop_guard(max_lag_ms=50.0, check_task_leaks=True):
            await asyncio.sleep(0.5)

    t = asyncio.create_task(body_cancel())
    await asyncio.sleep(0.01)
    t.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t

    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is orig_sleep
    assert open is orig_open

    # 2. Cancel directly during __aenter__ when watchdog/lag yield occurs
    g = loop_guard(max_lag_ms=50.0)
    enter_task = asyncio.create_task(g.__aenter__())
    enter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await enter_task

    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is orig_sleep


async def test_monkeypatch_before_guard_is_preserved_and_restored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []

    def fake_sleep(secs: float) -> None:
        calls.append(secs)

    monkeypatch.setattr(time, "sleep", fake_sleep)

    async with loop_guard(mode="record") as g:
        time.sleep(0.003)

    assert len(g.violations) == 1
    assert calls == [0.003]
    assert time.sleep is fake_sleep


async def test_dns_monkeypatch_composition_recursion_guard_and_unguarded_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_getaddrinfo(host: str, port: int, *args: object, **kwargs: object) -> list[object]:
        calls.append(("getaddrinfo", host))
        # Simulate nested DNS call inside a recorded wrapper: _IN_HOOK prevents recursion/duplicates
        return [("ok", host, port)]

    def fake_gethostbyname(host: str) -> str:
        calls.append(("gethostbyname", host))
        socket.getaddrinfo(host, 80)
        return "127.0.0.1"

    def fake_gethostbyaddr(ip: str) -> tuple[str, list[str], list[str]]:
        calls.append(("gethostbyaddr", ip))
        return ("localhost", [], [ip])

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", fake_gethostbyname)
    monkeypatch.setattr(socket, "gethostbyaddr", fake_gethostbyaddr)

    g_record = loop_guard(block_io=True, mode="record")
    g_off = loop_guard(block_io=False, mode="record")

    async def guarded_task() -> None:
        async with g_record:
            assert socket.gethostbyname("example.invalid") == "127.0.0.1"
            assert socket.gethostbyaddr("127.0.0.1")[0] == "localhost"

    async def unguarded_task() -> None:
        async with g_off:
            assert socket.getaddrinfo("other.invalid", 443) == [("ok", "other.invalid", 443)]

    await asyncio.gather(guarded_task(), unguarded_task())

    # Nested getaddrinfo inside fake_gethostbyname must not record a duplicate violation
    assert len(g_record.violations) == 2
    assert "socket.gethostbyname" in g_record.violations[0].message
    assert "socket.gethostbyaddr" in g_record.violations[1].message
    assert g_off.violations == []
    assert ("gethostbyname", "example.invalid") in calls
    assert ("getaddrinfo", "example.invalid") in calls
    assert ("getaddrinfo", "other.invalid") in calls
    assert socket.getaddrinfo is fake_getaddrinfo
    assert socket.gethostbyname is fake_gethostbyname
    assert socket.gethostbyaddr is fake_gethostbyaddr
    assert guard_mod._PATCH_REFCOUNT == 0


async def test_allow_paths_enforces_resolved_directory_boundaries(tmp_path: Path) -> None:
    allowed_dir = tmp_path / "app"
    sibling_dir = tmp_path / "app_secret"
    allowed_dir.mkdir()
    sibling_dir.mkdir()

    ok_file = allowed_dir / "ok.txt"
    sibling_file = sibling_dir / "secret.txt"
    traversal_file = allowed_dir / ".." / "app_secret" / "secret2.txt"

    async with loop_guard(allow_paths=(str(allowed_dir),)):
        with open(ok_file, "w", encoding="utf-8") as fh:
            fh.write("ok")

        with pytest.raises(BlockingCallError), open(sibling_file, "w", encoding="utf-8") as fh:
            fh.write("nope")

        with pytest.raises(BlockingCallError), open(traversal_file, "w", encoding="utf-8") as fh:
            fh.write("nope")


async def test_pre_captured_reference_limitation_documented() -> None:
    """Documents stdlib monkeypatching boundary: pre-bound aliases bypass hooks."""
    captured_sleep = time.sleep
    async with loop_guard():
        # Calling a reference captured *before* loop_guard activation bypasses module patching.
        captured_sleep(0.0)


def test_pytest_plugin_class_methods_parametrize_and_negative_lag(
    pytester: pytest.Pytester,
) -> None:
    pytester.makeini(
        """
        [pytest]
        asyncio_mode = auto
        asyncio_default_fixture_loop_scope = function
        """
    )
    pytester.makepyfile(
        test_advanced="""
        import asyncio
        import time
        import pytest

        class TestAsyncSuite:
            @pytest.mark.parametrize("delay", [0.001])
            @pytest.mark.asyncio
            async def test_method_blocked(self, delay: float) -> None:
                time.sleep(delay)

            @pytest.mark.asyncio
            async def test_method_clean(self) -> None:
                await asyncio.sleep(0.001)
        """
    )
    res = pytester.runpytest("--asyncvet")
    res.assert_outcomes(passed=1, failed=1)

    bad_flag = pytester.runpytest("--asyncvet", "--asyncvet-max-lag-ms=-5")
    assert bad_flag.ret == pytest.ExitCode.USAGE_ERROR
    assert "--asyncvet-max-lag-ms must be non-negative" in bad_flag.stderr.str()


async def test_out_of_order_concurrent_and_same_context_guard_exit(tmp_path: Path) -> None:
    orig_sleep = time.sleep
    orig_open = builtins.open
    f = tmp_path / "probe.txt"

    a_entered = asyncio.Event()
    b_entered = asyncio.Event()
    a_exited = asyncio.Event()

    async def task_a() -> None:
        async with loop_guard(block_io=True):
            a_entered.set()
            await b_entered.wait()
        a_exited.set()

    async def task_b() -> None:
        await a_entered.wait()
        async with loop_guard(block_io=True):
            b_entered.set()
            await a_exited.wait()
            assert guard_mod._PATCH_REFCOUNT == 1
            with pytest.raises(BlockingCallError):
                time.sleep(0.001)
            with pytest.raises(BlockingCallError), open(f, "w", encoding="utf-8") as fh:
                fh.write("blocked")

    await asyncio.gather(task_a(), task_b())
    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is orig_sleep
    assert builtins.open is orig_open

    # Same-context out-of-order manual exit must keep the remaining active guard in _CURRENT_GUARDS!
    g1 = loop_guard(block_io=True)
    g2 = loop_guard(block_io=True)
    g1.__enter__()
    g2.__enter__()
    try:
        g1.__exit__(None, None, None)
        with pytest.raises(BlockingCallError):
            time.sleep(0.001)
    finally:
        g2.__exit__(None, None, None)

    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is orig_sleep


async def test_overlapping_guards_distinct_configs_and_watchdog_isolation(tmp_path: Path) -> None:
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    b_entered = asyncio.Event()
    a_exited = asyncio.Event()

    async def task_a() -> None:
        async with loop_guard(check_task_leaks=True, allow_paths=(str(dir_a),)):
            await b_entered.wait()
            with open(dir_a / "a.txt", "w", encoding="utf-8") as fh:
                fh.write("a")
            with (
                pytest.raises(BlockingCallError),
                open(dir_b / "x.txt", "w", encoding="utf-8") as fh,
            ):
                fh.write("nope")
        # Exiting task_a must NOT treat task_b's asyncvet-lag-watchdog as a leaked task!
        a_exited.set()

    async def task_b() -> None:
        async with loop_guard(check_task_leaks=True, max_lag_ms=200.0, allow_paths=(str(dir_b),)):
            b_entered.set()
            await a_exited.wait()
            with open(dir_b / "b.txt", "w", encoding="utf-8") as fh:
                fh.write("b")
            with (
                pytest.raises(BlockingCallError),
                open(dir_a / "y.txt", "w", encoding="utf-8") as fh,
            ):
                fh.write("nope")

    await asyncio.gather(task_a(), task_b())
    assert guard_mod._PATCH_REFCOUNT == 0


async def test_cancellation_under_overlapping_guards() -> None:
    orig_sleep = time.sleep
    b_entered = asyncio.Event()
    a_entered = asyncio.Event()

    async def task_a() -> None:
        async with loop_guard(max_lag_ms=50.0, check_task_leaks=True):
            a_entered.set()
            await asyncio.sleep(1.0)

    async def task_b() -> None:
        async with loop_guard(block_io=True):
            b_entered.set()
            await asyncio.sleep(0.03)
            with pytest.raises(BlockingCallError):
                time.sleep(0.001)

    t_a = asyncio.create_task(task_a())
    t_b = asyncio.create_task(task_b())
    await asyncio.gather(a_entered.wait(), b_entered.wait())
    t_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_a
    await t_b
    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is orig_sleep


async def test_monkeypatch_installed_during_active_guard_restores_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orig_sleep = time.sleep
    orig_open = builtins.open
    called: list[str] = []

    def fake_sleep(_secs: float) -> None:
        called.append("sleep")

    def fake_open(*_args: object, **_kwargs: object) -> object:
        called.append("open")
        return contextlib.nullcontext()

    # Simulates fixture setup inside --asyncvet test wrapper where teardown runs AFTER guard exit.
    async with loop_guard(block_io=True):
        monkeypatch.setattr(time, "sleep", fake_sleep)
        monkeypatch.setattr(builtins, "open", fake_open)
        time.sleep(0.0)
        with open(tmp_path / "ignored.txt", encoding="utf-8"):
            pass

    assert called == ["sleep", "open"]
    # Fixture teardown runs monkeypatch.undo() AFTER __aexit__.
    monkeypatch.undo()

    # Unguarded calls and a subsequent guarded block must NOT RecursionError or KeyError!
    time.sleep(0.0)
    probe = tmp_path / "after.txt"
    with open(probe, "w", encoding="utf-8") as fh:
        fh.write("ok")
    assert probe.read_text(encoding="utf-8") == "ok"

    async with loop_guard(block_io=True):
        with pytest.raises(BlockingCallError):
            time.sleep(0.001)

    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is orig_sleep
    assert builtins.open is orig_open


def test_multithreaded_concurrent_guard_teardown_vs_worker_open_and_sleep(tmp_path: Path) -> None:
    errors: list[BaseException] = []
    stop = threading.Event()
    worker_file = tmp_path / "worker_stress.txt"

    def guard_churner() -> None:
        async def _main() -> None:
            for _ in range(50):
                async with loop_guard(block_io=True, check_task_leaks=False):
                    await asyncio.sleep(0)

        try:
            asyncio.run(_main())
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    def offload_runner() -> None:
        def _blocking() -> None:
            time.sleep(0.0005)
            with open(worker_file, "w", encoding="utf-8") as fh:
                fh.write("ok")

        async def _main() -> None:
            while not stop.is_set():
                await asyncio.to_thread(_blocking)

        try:
            asyncio.run(_main())
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=guard_churner)
    t2 = threading.Thread(target=offload_runner)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not errors
    assert guard_mod._PATCH_REFCOUNT == 0


async def test_guard_task_factory_taskgroup_context_kwarg_and_restore() -> None:
    orig_create_task = asyncio.BaseEventLoop.create_task
    loop = asyncio.get_running_loop()
    factory_called = 0

    def custom_factory(
        target_loop: asyncio.AbstractEventLoop,
        coro: object,
        **kwargs: object,
    ) -> asyncio.Task[object]:
        nonlocal factory_called
        factory_called += 1
        return asyncio.Task(coro, loop=target_loop, **kwargs)  # type: ignore[arg-type]

    loop.set_task_factory(custom_factory)
    try:
        async with loop_guard(check_task_leaks=True), asyncio.TaskGroup() as tg:
            t1 = tg.create_task(asyncio.sleep(0))
            t2 = asyncio.create_task(
                asyncio.sleep(0), name="empty-ctx", context=contextvars.Context()
            )
            t3 = asyncio.create_task(
                asyncio.sleep(0), name="copy-ctx", context=contextvars.copy_context()
            )
            await asyncio.gather(t1, t2, t3)

        assert factory_called >= 3

        # Leaked task created with an empty Context() must still be caught & cancelled!
        leaked_holder: list[asyncio.Task[None]] = []

        async def forever() -> None:
            await asyncio.sleep(10)

        with pytest.raises(TaskLeakError):
            async with loop_guard(check_task_leaks=True):
                leaked_holder.append(
                    asyncio.create_task(forever(), name="leaked-ctx", context=contextvars.Context())
                )

        assert leaked_holder[0].cancelled() or leaked_holder[0].done()
    finally:
        loop.set_task_factory(None)

    assert asyncio.BaseEventLoop.create_task is orig_create_task
    assert guard_mod._PATCH_REFCOUNT == 0


async def test_guard_intercepts_non_base_event_loop_create_task_without_double_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    from asyncvet.guard import AsyncLoopGuard, LoopGuardConfig

    class _CustomAbstractLoop(asyncio.AbstractEventLoop):
        def __init__(self, delegate: asyncio.AbstractEventLoop) -> None:
            self._delegate = delegate
            self.tasks: list[asyncio.Task[Any]] = []

        def create_task(self, coro: Any, **kwargs: Any) -> asyncio.Task[Any]:  # type: ignore[override]
            task: asyncio.Task[Any] = self._delegate.create_task(coro, **kwargs)
            self.tasks.append(task)
            return task

        def __getattr__(self, name: str) -> Any:
            return getattr(self._delegate, name)

    real_loop = asyncio.get_running_loop()
    custom_loop = _CustomAbstractLoop(real_loop)
    orig_bound = custom_loop.create_task
    monkeypatch.setattr(asyncio, "get_running_loop", lambda: custom_loop)

    async def forever() -> None:
        await asyncio.sleep(10)

    leaked: list[asyncio.Task[Any]] = []
    with pytest.raises(TaskLeakError):
        async with AsyncLoopGuard(LoopGuardConfig(check_task_leaks=True)) as g1:
            wrapped_once = custom_loop.create_task
            assert wrapped_once != orig_bound
            async with AsyncLoopGuard(LoopGuardConfig(check_task_leaks=True)) as g2:
                assert custom_loop.create_task is wrapped_once
                t = custom_loop.create_task(forever())
                leaked.append(t)
                assert t in g1._spawned_tasks and t in g2._spawned_tasks
                assert guard_mod._LOOP_PATCHES[id(custom_loop)][3] == 2

    assert leaked[0].cancelled() or leaked[0].done()
    assert custom_loop.create_task == orig_bound
    assert guard_mod._LOOP_PATCHES == {}


async def test_cancellation_during_exit_reaps_lag_watchdog() -> None:
    """Cancellation in the final sampling sleep must not leave a live watchdog."""
    original_sleep = time.sleep
    guard = loop_guard(max_lag_ms=50.0)
    exiting = asyncio.Event()

    async def worker() -> None:
        async with guard:
            exiting.set()

    task = asyncio.create_task(worker())
    await exiting.wait()
    watchdog = guard._watchdog_task
    assert watchdog is not None
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert guard_mod._PATCH_REFCOUNT == 0
        assert time.sleep is original_sleep
        assert watchdog.done()
        assert watchdog not in guard_mod._WATCHDOG_TASKS
    finally:
        # Ensure the failing pre-fix regression cannot leak into other tests.
        if not watchdog.done():
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)


async def test_guard_body_exception_reaps_watchdog_before_exit() -> None:
    guard = loop_guard(max_lag_ms=50.0)
    with pytest.raises(ValueError, match="original"):
        async with guard:
            raise ValueError("original")
    watchdog = guard._watchdog_task
    assert watchdog is not None and watchdog.done()
    assert watchdog not in guard_mod._WATCHDOG_TASKS
    assert guard_mod._PATCH_REFCOUNT == 0


@pytest.mark.parametrize("async_context", [False, True])
async def test_read_only_custom_loop_activation_rolls_back_patches(
    monkeypatch: pytest.MonkeyPatch, async_context: bool
) -> None:
    class ReadOnlyLoop(asyncio.AbstractEventLoop):
        @property
        def create_task(self):  # type: ignore[override]
            return real_loop.create_task

    real_loop = asyncio.get_running_loop()
    original_sleep = time.sleep
    original_open = open
    guard = loop_guard(check_task_leaks=False)
    monkeypatch.setattr(asyncio, "get_running_loop", ReadOnlyLoop)
    try:
        with pytest.raises(AttributeError):
            if async_context:
                async with guard:
                    pytest.fail("read-only loop unexpectedly accepted fallback")
            else:
                with guard:
                    pytest.fail("read-only loop unexpectedly accepted fallback")
        assert not guard._active
        assert guard_mod._PATCH_REFCOUNT == 0
        assert not guard_mod._SAVED_ORIGINALS
        assert time.sleep is original_sleep
        assert open is original_open
    finally:
        # Avoid leaving globally patched functions installed on pre-fix failure.
        guard._deactivate_sync()


async def test_failed_custom_loop_activation_preserves_existing_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_loop = asyncio.get_running_loop()
    original_sleep = time.sleep

    class ReadOnlyLoop(asyncio.AbstractEventLoop):
        @property
        def create_task(self):  # type: ignore[override]
            return real_loop.create_task

    async with loop_guard(check_task_leaks=False):
        outer_sleep = time.sleep
        assert outer_sleep is not original_sleep
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "get_running_loop", ReadOnlyLoop)
            inner = loop_guard(check_task_leaks=False)
            try:
                with pytest.raises(AttributeError), inner:
                    pytest.fail("read-only loop unexpectedly accepted fallback")
                assert not inner._active
                assert guard_mod._PATCH_REFCOUNT == 1
                assert time.sleep is outer_sleep
            finally:
                inner._deactivate_sync()
        with pytest.raises(BlockingCallError):
            time.sleep(0.001)
    assert guard_mod._PATCH_REFCOUNT == 0
    assert time.sleep is original_sleep
