"""Runtime event-loop guard that detects blocking I/O, lag, and leaked tasks in tests."""

from __future__ import annotations

import asyncio
import builtins
import io
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


class AsyncVetRuntimeError(AssertionError):
    """Base error raised when the runtime event-loop guard catches a violation."""


class BlockingCallError(AsyncVetRuntimeError):
    """Raised when a synchronous blocking operation runs on the event-loop thread."""


class EventLoopLagError(AsyncVetRuntimeError):
    """Raised when event-loop scheduling lag exceeds `max_lag_ms`."""


class TaskLeakError(AsyncVetRuntimeError):
    """Raised when background tasks spawned inside a guarded scope remain pending on exit."""


@dataclass(frozen=True, slots=True)
class LoopGuardConfig:
    """Configuration for `AsyncLoopGuard` / `loop_guard(...)`."""

    block_io: bool = True
    allow_open: bool = False
    check_task_leaks: bool = True
    max_lag_ms: float | None = None
    allow_paths: tuple[str, ...] = ()
    mode: Literal["raise", "record"] = "raise"


@dataclass(frozen=True, slots=True)
class GuardViolation:
    """Recorded runtime violation when `mode="record"` is used."""

    kind: str
    message: str


_GUARD_LOCK = threading.RLock()
_PATCH_REFCOUNT = 0
_SAVED_ORIGINALS: dict[str, Any] = {}
_LOOP_PATCHES: dict[int, tuple[asyncio.AbstractEventLoop, Any, Any, int]] = {}
_FALLBACK_ORIGINALS: dict[str, Any] = {
    "time.sleep": time.sleep,
    "builtins.open": builtins.open,
    "io.open": io.open,
    "socket.socket.connect": socket.socket.connect,
    "socket.getaddrinfo": socket.getaddrinfo,
    "socket.gethostbyname": socket.gethostbyname,
    "socket.gethostbyaddr": socket.gethostbyaddr,
    "subprocess.run": subprocess.run,
    "subprocess.call": subprocess.call,
    "subprocess.check_call": subprocess.check_call,
    "subprocess.check_output": subprocess.check_output,
    "subprocess.Popen.communicate": subprocess.Popen.communicate,
    "subprocess.Popen.wait": subprocess.Popen.wait,
    "sqlite3.connect": sqlite3.connect,
    "asyncio.BaseEventLoop.create_task": asyncio.BaseEventLoop.create_task,
}
_WATCHDOG_TASKS: set[asyncio.Task[Any]] = set()
_CURRENT_GUARDS: ContextVar[tuple[AsyncLoopGuard, ...]] = ContextVar(
    "asyncvet_current_guards", default=()
)
_IN_HOOK = threading.local()


def _discard_watchdog(task: asyncio.Task[Any]) -> None:
    with _GUARD_LOCK:
        _WATCHDOG_TASKS.discard(task)


def _register_watchdog(task: asyncio.Task[Any]) -> None:
    with _GUARD_LOCK:
        _WATCHDOG_TASKS.add(task)
    task.add_done_callback(_discard_watchdog)


def _snapshot_watchdogs() -> set[asyncio.Task[Any]]:
    with _GUARD_LOCK:
        return set(_WATCHDOG_TASKS)


def _current_guard() -> AsyncLoopGuard | None:
    if getattr(_IN_HOOK, "active", False):
        return None
    stack = _CURRENT_GUARDS.get()
    if not stack:
        return None
    tid = threading.get_ident()
    for guard in reversed(stack):
        if guard._active and guard._thread_id == tid:
            return guard
    return None


def _is_allowed_open_target(file_arg: Any, allow_paths: tuple[str, ...]) -> bool:
    if isinstance(file_arg, int):
        return True
    try:
        raw = str(Path(file_arg)) if isinstance(file_arg, (str, Path)) else str(file_arg)
    except Exception:
        return True

    if raw.startswith("<") or raw.endswith((".pyc", ".pyo")):
        return True

    try:
        resolved_target = Path(raw).resolve(strict=False)
    except OSError:
        return False

    for prefix in (sys.prefix, sys.base_prefix, sys.exec_prefix, *allow_paths):
        if not prefix:
            continue
        try:
            resolved_prefix = Path(prefix).resolve(strict=False)
        except OSError:
            continue
        if resolved_target.is_relative_to(resolved_prefix):
            return True
    return False


def _is_internal_python_caller() -> bool:
    frame = sys._getframe(2)
    for _ in range(4):
        filename = frame.f_code.co_filename
        if filename.startswith("<frozen") or filename.endswith(
            ("linecache.py", "traceback.py", "gettext.py")
        ):
            return True
        if frame.f_back is None:
            break
        frame = frame.f_back
    return False


def _guarded_sleep(secs: float) -> None:
    guard = _current_guard()
    if guard is not None and guard.config.block_io and secs > 0:
        guard._handle_violation(
            "blocking-io",
            f"Blocking `time.sleep({secs})` called on the asyncio event-loop thread; "
            "use `await asyncio.sleep(...)` or `await asyncio.to_thread(...)`.",
            exc_type=BlockingCallError,
        )
    orig = _get_original("time.sleep")
    orig(secs)


def _guarded_open_factory(key: str) -> Any:
    def _guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        guard = _current_guard()
        if guard is not None and guard.config.block_io and not guard.config.allow_open:
            _IN_HOOK.active = True
            try:
                allowed = _is_internal_python_caller() or _is_allowed_open_target(
                    file, guard.config.allow_paths
                )
            finally:
                _IN_HOOK.active = False
            if not allowed:
                guard._handle_violation(
                    "blocking-io",
                    f"Synchronous `open({file!r})` called on the asyncio event-loop thread; "
                    "offload with `await asyncio.to_thread(...)`.",
                    exc_type=BlockingCallError,
                )
        orig = _get_original(key)
        return orig(file, *args, **kwargs)

    return _guarded_open


def _guarded_socket_connect(self: socket.socket, address: Any) -> Any:
    guard = _current_guard()
    if guard is not None and guard.config.block_io:
        timeout = self.gettimeout()
        # asyncio non-blocking sockets have timeout == 0.0; blocking/timed sockets do not.
        if timeout is None or timeout > 0.0:
            guard._handle_violation(
                "blocking-io",
                f"Blocking `socket.connect({address!r})` (timeout={timeout}) called on the "
                "asyncio event-loop thread.",
                exc_type=BlockingCallError,
            )
    orig = _get_original("socket.socket.connect")
    return orig(self, address)


def _guarded_dns_factory(key: str) -> Any:
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        guard = _current_guard()
        if guard is not None and guard.config.block_io:
            target = repr(args[0]) if args else ""
            guard._handle_violation(
                "blocking-io",
                f"Synchronous `{key}({target})` called on the asyncio event-loop thread; "
                "use `await asyncio.get_running_loop().getaddrinfo(...)` or "
                "`await asyncio.to_thread(...)`.",
                exc_type=BlockingCallError,
            )
        orig = _get_original(key)
        prev_hook = getattr(_IN_HOOK, "active", False)
        _IN_HOOK.active = True
        try:
            return orig(*args, **kwargs)
        finally:
            _IN_HOOK.active = prev_hook

    return _wrapper


def _guarded_subprocess_factory(key: str) -> Any:
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        guard = _current_guard()
        if guard is not None and guard.config.block_io:
            guard._handle_violation(
                "blocking-io",
                f"Blocking `{key}(...)` called on the asyncio event-loop thread; "
                "use `await asyncio.create_subprocess_exec(...)`.",
                exc_type=BlockingCallError,
            )
        orig = _get_original(key)
        return orig(*args, **kwargs)

    return _wrapper


def _guarded_sqlite_connect(*args: Any, **kwargs: Any) -> Any:
    guard = _current_guard()
    if guard is not None and guard.config.block_io:
        guard._handle_violation(
            "blocking-io",
            "Synchronous `sqlite3.connect(...)` called on the asyncio event-loop thread; "
            "use `aiosqlite` or `await asyncio.to_thread(...)`.",
            exc_type=BlockingCallError,
        )
    orig = _get_original("sqlite3.connect")
    return orig(*args, **kwargs)


def _guarded_create_task(
    self_loop: asyncio.BaseEventLoop,
    coro: Any,
    *args: Any,
    **kwargs: Any,
) -> asyncio.Task[Any]:
    orig = _get_original("asyncio.BaseEventLoop.create_task")
    task: asyncio.Task[Any] = orig(self_loop, coro, *args, **kwargs)
    if not getattr(_IN_HOOK, "active", False):
        for guard in _CURRENT_GUARDS.get():
            if guard._active and guard._loop is self_loop:
                guard._register_spawned_task(task)
    return task


_PATCHED_OPEN = _guarded_open_factory("builtins.open")
_PATCHED_IO_OPEN = _guarded_open_factory("io.open")
_PATCHED_GETADDRINFO = _guarded_dns_factory("socket.getaddrinfo")
_PATCHED_GETHOSTBYNAME = _guarded_dns_factory("socket.gethostbyname")
_PATCHED_GETHOSTBYADDR = _guarded_dns_factory("socket.gethostbyaddr")
_PATCHED_RUN = _guarded_subprocess_factory("subprocess.run")
_PATCHED_CALL = _guarded_subprocess_factory("subprocess.call")
_PATCHED_CHECK_CALL = _guarded_subprocess_factory("subprocess.check_call")
_PATCHED_CHECK_OUTPUT = _guarded_subprocess_factory("subprocess.check_output")
_PATCHED_POPEN_COMM = _guarded_subprocess_factory("subprocess.Popen.communicate")
_PATCHED_POPEN_WAIT = _guarded_subprocess_factory("subprocess.Popen.wait")

_PATCH_TARGETS: dict[str, tuple[Any, str, Any]] = {
    "time.sleep": (time, "sleep", _guarded_sleep),
    "builtins.open": (builtins, "open", _PATCHED_OPEN),
    "io.open": (io, "open", _PATCHED_IO_OPEN),
    "socket.socket.connect": (socket.socket, "connect", _guarded_socket_connect),
    "socket.getaddrinfo": (socket, "getaddrinfo", _PATCHED_GETADDRINFO),
    "socket.gethostbyname": (socket, "gethostbyname", _PATCHED_GETHOSTBYNAME),
    "socket.gethostbyaddr": (socket, "gethostbyaddr", _PATCHED_GETHOSTBYADDR),
    "subprocess.run": (subprocess, "run", _PATCHED_RUN),
    "subprocess.call": (subprocess, "call", _PATCHED_CALL),
    "subprocess.check_call": (subprocess, "check_call", _PATCHED_CHECK_CALL),
    "subprocess.check_output": (subprocess, "check_output", _PATCHED_CHECK_OUTPUT),
    "subprocess.Popen.communicate": (subprocess.Popen, "communicate", _PATCHED_POPEN_COMM),
    "subprocess.Popen.wait": (subprocess.Popen, "wait", _PATCHED_POPEN_WAIT),
    "sqlite3.connect": (sqlite3, "connect", _guarded_sqlite_connect),
    "asyncio.BaseEventLoop.create_task": (
        asyncio.BaseEventLoop,
        "create_task",
        _guarded_create_task,
    ),
}


def _get_original(key: str) -> Any:
    with _GUARD_LOCK:
        if _PATCH_REFCOUNT > 0 and key in _SAVED_ORIGINALS:
            return _SAVED_ORIGINALS[key]
        fallback = _FALLBACK_ORIGINALS[key]
        obj, attr, wrapper = _PATCH_TARGETS[key]
        if getattr(obj, attr) is wrapper:
            setattr(obj, attr, fallback)
        return fallback


def _install_patches() -> None:
    global _PATCH_REFCOUNT
    with _GUARD_LOCK:
        if _PATCH_REFCOUNT == 0:
            _SAVED_ORIGINALS.clear()
            for key, (obj, attr, wrapper) in _PATCH_TARGETS.items():
                current = getattr(obj, attr)
                _SAVED_ORIGINALS[key] = _FALLBACK_ORIGINALS[key] if current is wrapper else current
                setattr(obj, attr, wrapper)
        _PATCH_REFCOUNT += 1


def _uninstall_patches() -> None:
    global _PATCH_REFCOUNT
    with _GUARD_LOCK:
        if _PATCH_REFCOUNT > 0:
            _PATCH_REFCOUNT -= 1
        if _PATCH_REFCOUNT == 0 and _SAVED_ORIGINALS:
            for key, (obj, attr, wrapper) in _PATCH_TARGETS.items():
                saved = _SAVED_ORIGINALS.get(key)
                if saved is not None and getattr(obj, attr) is wrapper:
                    setattr(obj, attr, saved)
            _SAVED_ORIGINALS.clear()


class AsyncLoopGuard:
    """Context manager / async context manager verifying event-loop health at runtime."""

    def __init__(self, config: LoopGuardConfig | None = None) -> None:
        if config is not None and config.max_lag_ms is not None and config.max_lag_ms < 0:
            raise ValueError("max_lag_ms must be non-negative.")
        self.config = config or LoopGuardConfig()
        self.violations: list[GuardViolation] = []
        self.peak_lag_ms: float = 0.0
        self._active = False
        self._thread_id: int | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._initial_tasks: set[asyncio.Task[Any]] = set()
        self._spawned_tasks: set[asyncio.Task[Any]] = set()
        self._watchdog_task: asyncio.Task[None] | None = None
        self._watchdog_stop = False

    def _register_spawned_task(self, task: asyncio.Task[Any]) -> None:
        self._spawned_tasks.add(task)
        if hasattr(task, "add_done_callback"):
            task.add_done_callback(self._spawned_tasks.discard)

    def _handle_violation(
        self,
        kind: str,
        message: str,
        *,
        exc_type: type[AsyncVetRuntimeError],
    ) -> None:
        self.violations.append(GuardViolation(kind=kind, message=message))
        if self.config.mode == "raise":
            raise exc_type(message)

    def _activate_sync(self) -> None:
        if self._active:
            return
        self._loop = asyncio.get_running_loop()
        self._thread_id = threading.get_ident()
        self._active = True
        with _GUARD_LOCK:
            _install_patches()
        try:
            self._install_loop_create_task_fallback()
            _CURRENT_GUARDS.set((*_CURRENT_GUARDS.get(), self))
        except BaseException:
            # A custom event loop may disallow replacing create_task. The
            # guard has already installed process-wide hooks, so unwind its
            # reference even when activation fails before __enter__ returns.
            self._deactivate_sync()
            raise

    def _install_loop_create_task_fallback(self) -> None:
        loop = self._loop
        if loop is None or isinstance(loop, asyncio.BaseEventLoop):
            return
        with _GUARD_LOCK:
            key = id(loop)
            existing = _LOOP_PATCHES.get(key)
            if existing is not None:
                saved_loop, orig, wrapper, count = existing
                _LOOP_PATCHES[key] = (saved_loop, orig, wrapper, count + 1)
                return
            orig_create_task = loop.create_task

            def _loop_guarded_create_task(
                coro: Any, *args: Any, **kwargs: Any
            ) -> asyncio.Task[Any]:
                task: asyncio.Task[Any] = orig_create_task(coro, *args, **kwargs)
                if not getattr(_IN_HOOK, "active", False):
                    for guard in _CURRENT_GUARDS.get():
                        if guard._active and guard._loop is loop:
                            guard._register_spawned_task(task)
                return task

            loop.create_task = _loop_guarded_create_task  # type: ignore[method-assign]
            _LOOP_PATCHES[key] = (loop, orig_create_task, _loop_guarded_create_task, 1)

    def _uninstall_loop_create_task_fallback(self) -> None:
        loop = self._loop
        if loop is None or isinstance(loop, asyncio.BaseEventLoop):
            return
        with _GUARD_LOCK:
            key = id(loop)
            existing = _LOOP_PATCHES.get(key)
            if existing is None:
                return
            saved_loop, orig, wrapper, count = existing
            if count > 1:
                _LOOP_PATCHES[key] = (saved_loop, orig, wrapper, count - 1)
                return
            if getattr(saved_loop, "create_task", None) is wrapper:
                saved_loop.create_task = orig  # type: ignore[method-assign]
            _LOOP_PATCHES.pop(key, None)

    def _deactivate_sync(self) -> None:
        if not self._active:
            return
        self._active = False
        self._spawned_tasks.clear()
        remaining = tuple(g for g in _CURRENT_GUARDS.get() if g is not self and g._active)
        _CURRENT_GUARDS.set(remaining)
        self._uninstall_loop_create_task_fallback()
        with _GUARD_LOCK:
            _uninstall_patches()

    def __enter__(self) -> AsyncLoopGuard:
        self._activate_sync()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._deactivate_sync()

    async def __aenter__(self) -> AsyncLoopGuard:
        self._activate_sync()
        try:
            assert self._loop is not None
            if self.config.check_task_leaks:
                self._initial_tasks = set(asyncio.all_tasks(self._loop))

            if self.config.max_lag_ms is not None:
                self._watchdog_stop = False
                prev_hook = getattr(_IN_HOOK, "active", False)
                _IN_HOOK.active = True
                try:
                    self._watchdog_task = self._loop.create_task(
                        self._run_lag_watchdog(self.config.max_lag_ms),
                        name="asyncvet-lag-watchdog",
                    )
                finally:
                    _IN_HOOK.active = prev_hook
                _register_watchdog(self._watchdog_task)
                # Let the watchdog schedule its first sleep before user code runs.
                await asyncio.sleep(0)
        except BaseException:
            if self._watchdog_task is not None and not self._watchdog_task.done():
                self._watchdog_stop = True
                self._watchdog_task.cancel()
            self._deactivate_sync()
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        lag_error: EventLoopLagError | None = None
        leak_error: TaskLeakError | None = None

        try:
            if self._watchdog_task is not None:
                self._watchdog_stop = True
                if exc_type is None:
                    # Sleep one watchdog interval so any expired watchdog tick executes first.
                    interval = max(min((self.config.max_lag_ms or 10.0) / 4000.0, 0.01), 0.002)
                    self._watchdog_stop = False
                    await asyncio.sleep(interval * 1.5)
                    self._watchdog_stop = True
                    self._watchdog_task.cancel()
                    await asyncio.gather(self._watchdog_task, return_exceptions=True)

                    if (
                        self.config.max_lag_ms is not None
                        and self.peak_lag_ms > self.config.max_lag_ms
                    ):
                        msg = (
                            f"Event loop lag reached {self.peak_lag_ms:.1f}ms "
                            f"(limit: {self.config.max_lag_ms:.1f}ms)."
                        )
                        self.violations.append(GuardViolation(kind="event-loop-lag", message=msg))
                        if self.config.mode == "raise":
                            lag_error = EventLoopLagError(msg)
                else:
                    self._watchdog_task.cancel()

            if exc_type is None and self.config.check_task_leaks and self._loop is not None:
                await asyncio.sleep(0)
                current = set(asyncio.all_tasks(self._loop))
                watchdogs = _snapshot_watchdogs()
                candidates: set[asyncio.Task[Any]] = set(self._spawned_tasks)
                use_fallback = not isinstance(self._loop, asyncio.BaseEventLoop)
                for task in current - self._initial_tasks:
                    get_ctx = getattr(task, "get_context", None)
                    if callable(get_ctx):
                        if self in get_ctx().get(_CURRENT_GUARDS, ()):
                            candidates.add(task)
                    elif use_fallback:
                        candidates.add(task)
                leaked = [
                    task
                    for task in candidates
                    if task is not self._watchdog_task and task not in watchdogs and not task.done()
                ]
                if leaked:
                    names = ", ".join(task.get_name() for task in leaked)
                    for task in leaked:
                        task.cancel()
                    await asyncio.gather(*leaked, return_exceptions=True)  # asyncvet: ignore[AV006]
                    msg = f"Detected {len(leaked)} leaked pending task(s) on scope exit: {names}"
                    self.violations.append(GuardViolation(kind="task-leak", message=msg))
                    if self.config.mode == "raise":
                        leak_error = TaskLeakError(msg)
        finally:
            # Cancellation can interrupt the final sampling sleep before the
            # normal watchdog shutdown runs. Stop it on every exit path.
            self._watchdog_stop = True
            watchdog = self._watchdog_task
            if watchdog is not None and not watchdog.done():
                watchdog.cancel()
            # Restore stdlib hooks before any further await, even if the scope
            # receives a second cancellation while the watchdog is reaped.
            self._deactivate_sync()
            if watchdog is not None and not watchdog.done():
                await asyncio.gather(watchdog, return_exceptions=True)

        if lag_error is not None:
            raise lag_error
        if leak_error is not None:
            raise leak_error

    async def _run_lag_watchdog(self, max_lag_ms: float) -> None:
        interval = max(min(max_lag_ms / 4000.0, 0.01), 0.002)
        while not self._watchdog_stop:
            expected = time.perf_counter() + interval
            await asyncio.sleep(interval)
            overshoot_ms = max(0.0, (time.perf_counter() - expected) * 1000.0)
            if overshoot_ms > self.peak_lag_ms:
                self.peak_lag_ms = overshoot_ms


def loop_guard(
    *,
    block_io: bool = True,
    allow_open: bool = False,
    check_task_leaks: bool = True,
    max_lag_ms: float | None = None,
    allow_paths: tuple[str, ...] = (),
    mode: Literal["raise", "record"] = "raise",
) -> AsyncLoopGuard:
    """Create a configured `AsyncLoopGuard` context manager."""
    return AsyncLoopGuard(
        LoopGuardConfig(
            block_io=block_io,
            allow_open=allow_open,
            check_task_leaks=check_task_leaks,
            max_lag_ms=max_lag_ms,
            allow_paths=allow_paths,
            mode=mode,
        )
    )
