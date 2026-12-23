"""Zero-dependency ASGI 3.0 event-loop lag & stall guard middleware."""

from __future__ import annotations

import asyncio
import inspect
import itertools
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, MutableMapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any

from asyncvet import profiler as _profiler_mod
from asyncvet.profiler import _capture_loop_frames

ASGIScope = MutableMapping[str, Any]
ASGIMessage = MutableMapping[str, Any]
ASGIReceive = Callable[[], Awaitable[ASGIMessage]]
ASGISend = Callable[[ASGIMessage], Awaitable[None]]
ASGIApp = Callable[[ASGIScope, ASGIReceive, ASGISend], Awaitable[None]]

__all__ = [
    "ASGIApp",
    "ASGIMessage",
    "ASGIReceive",
    "ASGIScope",
    "ASGISend",
    "ASGIStats",
    "AsyncVetASGIMiddleware",
    "RequestStallReport",
]

_INSTANCE_COUNTER = itertools.count(1)
_THIS_FILE_PREFIX = f"{__file__}:"
_PROFILER_FILE_PREFIX = f"{_profiler_mod.__file__}:"
_MAX_EPISODES = 512


@dataclass(frozen=True, slots=True)
class RequestStallReport:
    """Telemetry record emitted when an HTTP request experiences event-loop lag >= threshold."""

    method: str
    path: str
    status_code: int | None
    lag_ms: float
    threshold_ms: float
    duration_ms: float
    top_frame: str
    frames: tuple[str, ...]
    timestamp_ns: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this stall report into a JSON-compatible dictionary."""
        return {
            "method": self.method,
            "path": self.path,
            "status_code": self.status_code,
            "lag_ms": round(self.lag_ms, 2),
            "threshold_ms": round(self.threshold_ms, 2),
            "duration_ms": round(self.duration_ms, 2),
            "top_frame": self.top_frame,
            "frames": list(self.frames),
            "timestamp_ns": self.timestamp_ns,
        }


@dataclass(frozen=True, slots=True)
class ASGIStats:
    """Thread-safe snapshot of accumulated ASGI event-loop lag metrics."""

    total_requests: int
    stalled_requests: int
    max_lag_ms: float
    recent_stalls: tuple[RequestStallReport, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize accumulated middleware statistics into a JSON-compatible dictionary."""
        return {
            "total_requests": self.total_requests,
            "stalled_requests": self.stalled_requests,
            "max_lag_ms": round(self.max_lag_ms, 2),
            "recent_stalls": [stall.to_dict() for stall in self.recent_stalls],
        }


@dataclass(frozen=True, slots=True)
class _LagEpisode:
    """Internal record of a completed event-loop scheduling lag interval."""

    start_ns: int
    end_ns: int
    lag_ms: float
    top_frame: str
    frames: tuple[str, ...]


@dataclass(slots=True)
class _ActiveRequestState:
    """Per-request high-water lag tracking immune to heartbeat-ring eviction."""

    start_ns: int
    peak_lag_ms: float = 0.0
    peak_top: str = ""
    peak_frames: tuple[str, ...] = ()


def _normalize_header_name(header_name: str) -> bytes | None:
    stripped = header_name.strip().lower()
    if not stripped:
        return None
    if any(ch in stripped for ch in ("\r", "\n", ":", " ", "\t")):
        raise ValueError(f"Invalid HTTP header name: {header_name!r}")
    try:
        return stripped.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Header name must be ASCII: {header_name!r}") from exc


def _inject_lag_headers(
    message: ASGIMessage,
    lag_ms: float,
    *,
    server_timing: bool,
    lag_header_bytes: bytes | None,
) -> ASGIMessage:
    """Return a shallow-copied `http.response.start` message with loop-lag headers injected."""
    if not server_timing and lag_header_bytes is None:
        return message

    lag_str = f"{lag_ms:.2f}"
    lag_val_bytes = lag_str.encode("ascii")
    timing_metric = f"asyncvet-lag;dur={lag_str}".encode("ascii")

    raw_headers = message.get("headers") or ()
    new_headers: list[tuple[bytes, bytes]] = []
    server_timing_idx: int | None = None
    lag_header_written = False

    for raw_name, raw_value in raw_headers:
        name_bytes = bytes(raw_name)
        value_bytes = bytes(raw_value)
        lower_name = name_bytes.lower()

        if lag_header_bytes is not None and lower_name == lag_header_bytes:
            if not lag_header_written:
                new_headers.append((lag_header_bytes, lag_val_bytes))
                lag_header_written = True
            continue

        if server_timing and lower_name == b"server-timing":
            server_timing_idx = len(new_headers)
            new_headers.append((b"server-timing", value_bytes))
            continue

        new_headers.append((name_bytes, value_bytes))

    if server_timing:
        if server_timing_idx is not None:
            existing_name, existing_val = new_headers[server_timing_idx]
            stripped = existing_val.strip()
            combined = stripped + b", " + timing_metric if stripped else timing_metric
            new_headers[server_timing_idx] = (existing_name, combined)
        else:
            new_headers.append((b"server-timing", timing_metric))

    if lag_header_bytes is not None and not lag_header_written:
        new_headers.append((lag_header_bytes, lag_val_bytes))

    updated: dict[str, Any] = dict(message)
    updated["headers"] = new_headers
    return updated


def _capture_fallback_frames() -> tuple[str, tuple[str, ...]]:
    """Capture current loop-thread frames, preferring the innermost non-middleware frame."""
    top, frames = _capture_loop_frames(threading.get_ident())
    if not frames:
        return top, frames
    filtered = tuple(
        frame
        for frame in frames
        if not frame.startswith(_THIS_FILE_PREFIX)
        and not (
            frame.startswith(_PROFILER_FILE_PREFIX) and frame.endswith("in _capture_loop_frames")
        )
    )
    if not filtered:
        return top, frames
    return filtered[0], filtered


class AsyncVetASGIMiddleware:
    """Zero-dependency ASGI 3.0 middleware that monitors real event-loop scheduling lag.

    Measures true event-loop scheduling delay via a lightweight heartbeat timer paired with
    a background stack-capturing watcher thread — never conflating healthy ``await`` I/O
    wait time with synchronous event-loop blocking.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        threshold_ms: float = 50.0,
        sample_interval_ms: float = 10.0,
        inject_headers: bool = True,
        server_timing: bool = True,
        lag_header_name: str = "x-asyncvet-loop-lag-ms",
        on_stall: Callable[[RequestStallReport], Any] | None = None,
        enabled: bool = True,
        exclude_paths: Sequence[str] = (),
        max_recent_stalls: int = 100,
        logger_name: str = "asyncvet.middleware",
    ) -> None:
        if isinstance(threshold_ms, bool) or not math.isfinite(threshold_ms) or threshold_ms <= 0:
            raise ValueError("threshold_ms must be a finite positive number.")
        if (
            isinstance(sample_interval_ms, bool)
            or not math.isfinite(sample_interval_ms)
            or sample_interval_ms <= 0
        ):
            raise ValueError("sample_interval_ms must be a finite positive number.")
        if isinstance(max_recent_stalls, bool) or max_recent_stalls < 0:
            raise ValueError("max_recent_stalls must be a non-negative integer.")

        self.app = app
        self.threshold_ms = float(threshold_ms)
        self.sample_interval_ms = float(sample_interval_ms)
        self.inject_headers = bool(inject_headers)
        self.server_timing = bool(server_timing)
        self.lag_header_name = lag_header_name
        self.on_stall = on_stall
        self.enabled = bool(enabled)
        self.exclude_paths = tuple(exclude_paths)
        self.max_recent_stalls = int(max_recent_stalls)
        self.logger_name = logger_name

        self._lag_header_bytes = _normalize_header_name(lag_header_name)
        self._effective_interval_ms = min(self.sample_interval_ms, self.threshold_ms / 2.0)
        self._sample_interval_ns = int(self._effective_interval_ms * 1_000_000.0)
        self._logger = logging.getLogger(logger_name)
        self._instance_id = next(_INSTANCE_COUNTER)

        exact: set[str] = set()
        prefixes: list[str] = []
        for pattern in self.exclude_paths:
            if pattern.endswith("*"):
                prefixes.append(pattern[:-1])
            else:
                exact.add(pattern)
        self._exact_excludes = frozenset(exact)
        self._prefix_excludes = tuple(prefixes)

        self._lock = threading.Lock()
        self._running = False
        self._lifespan_active = False
        self._active_requests = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_id = 0
        self._beat_handle: asyncio.Handle | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

        self._last_beat_ns = 0
        self._expected_beat_ns = 0
        self._active_stall_expected_ns: int | None = None
        self._active_stall_peak_ms = 0.0
        self._active_stall_top = ""
        self._active_stall_frames: tuple[str, ...] = ()
        self._episodes: deque[_LagEpisode] = deque(maxlen=_MAX_EPISODES)
        self._req_counter = itertools.count(1)
        self._in_flight: dict[int, _ActiveRequestState] = {}

        self._total_requests = 0
        self._stalled_requests = 0
        self._max_lag_ms = 0.0
        self._recent_stalls: deque[RequestStallReport] = deque(maxlen=self.max_recent_stalls)

    def _is_excluded(self, path: str) -> bool:
        if path in self._exact_excludes:
            return True
        return any(path.startswith(prefix) for prefix in self._prefix_excludes)

    def _schedule_soon_locked(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._beat_handle is not None:
            self._beat_handle.cancel()
            self._beat_handle = None
        if not self._running or loop.is_closed():
            return
        try:
            self._beat_handle = loop.call_soon(self._beat)
        except RuntimeError:
            self._beat_handle = None

    def _schedule_later_locked(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._beat_handle is not None:
            self._beat_handle.cancel()
            self._beat_handle = None
        if not self._running or loop.is_closed():
            return
        try:
            self._beat_handle = loop.call_later(self._effective_interval_ms / 1000.0, self._beat)
        except RuntimeError:
            self._beat_handle = None

    def _detach_monitor_locked(
        self,
    ) -> tuple[
        threading.Thread | None,
        asyncio.Handle | None,
        asyncio.AbstractEventLoop | None,
        int,
    ]:
        self._running = False
        self._stop_event.set()
        thread = self._thread
        handle = self._beat_handle
        loop = self._loop
        loop_tid = self._loop_thread_id
        self._thread = None
        self._beat_handle = None
        self._loop = None
        self._loop_thread_id = 0
        self._active_stall_expected_ns = None
        self._active_stall_peak_ms = 0.0
        self._active_stall_top = ""
        self._active_stall_frames = ()
        return thread, handle, loop, loop_tid

    @staticmethod
    def _join_detached(
        thread: threading.Thread | None,
        handle: asyncio.Handle | None,
        loop: asyncio.AbstractEventLoop | None,
        loop_tid: int,
    ) -> None:
        if handle is not None:
            if threading.get_ident() == loop_tid or loop is None or loop.is_closed():
                handle.cancel()
            else:
                try:
                    loop.call_soon_threadsafe(handle.cancel)
                except RuntimeError:
                    handle.cancel()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _ensure_monitor_started(self, loop: asyncio.AbstractEventLoop) -> None:
        old_resources: (
            tuple[
                threading.Thread | None,
                asyncio.Handle | None,
                asyncio.AbstractEventLoop | None,
                int,
            ]
            | None
        ) = None
        now = time.perf_counter_ns()
        loop_tid = threading.get_ident()
        with self._lock:
            if self._running and self._loop is loop and self._loop_thread_id == loop_tid:
                return
            if self._running:
                old_resources = self._detach_monitor_locked()
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._loop = loop
            self._loop_thread_id = loop_tid
            self._last_beat_ns = now
            self._expected_beat_ns = now
            self._active_stall_expected_ns = None
            self._active_stall_peak_ms = 0.0
            self._active_stall_top = ""
            self._active_stall_frames = ()
            self._running = True
            self._schedule_soon_locked(loop)
            thread = threading.Thread(
                target=self._watcher_loop,
                args=(stop_event, loop_tid),
                name=f"asyncvet-asgi-{self._instance_id}",
                daemon=True,
            )
            self._thread = thread
            thread.start()

        if old_resources is not None:
            self._join_detached(*old_resources)

    def _beat(self) -> None:
        now = time.perf_counter_ns()
        with self._lock:
            if not self._running or self._loop is None:
                return
            prev_expected = self._expected_beat_ns
            overdue_ms = max(0.0, (now - prev_expected) / 1_000_000.0)
            ep_lag_ms = overdue_ms
            ep_top = ""
            ep_frames: tuple[str, ...] = ()
            if self._active_stall_expected_ns == prev_expected:
                ep_lag_ms = max(ep_lag_ms, self._active_stall_peak_ms)
                ep_top = self._active_stall_top
                ep_frames = self._active_stall_frames

            if ep_lag_ms > 0.0:
                self._record_episode_locked(
                    _LagEpisode(
                        start_ns=min(prev_expected, self._last_beat_ns),
                        end_ns=now,
                        lag_ms=ep_lag_ms,
                        top_frame=ep_top,
                        frames=ep_frames,
                    )
                )

            self._last_beat_ns = now
            self._expected_beat_ns = now + self._sample_interval_ns
            self._active_stall_expected_ns = None
            self._active_stall_peak_ms = 0.0
            self._active_stall_top = ""
            self._active_stall_frames = ()
            self._schedule_later_locked(self._loop)

    def _watcher_loop(self, stop_event: threading.Event, loop_thread_id: int) -> None:
        poll_s = min(
            self._effective_interval_ms / 1000.0,
            max(0.002, (self.threshold_ms / 4.0) / 1000.0),
        )
        while not stop_event.wait(poll_s):
            now = time.perf_counter_ns()
            with self._lock:
                if not self._running or self._stop_event is not stop_event:
                    return
                expected_ns = self._expected_beat_ns
            overdue_ms = (now - expected_ns) / 1_000_000.0
            if overdue_ms >= self.threshold_ms:
                top, frames = _capture_loop_frames(loop_thread_id)
                with self._lock:
                    if not self._running or self._stop_event is not stop_event:
                        return
                    if self._expected_beat_ns != expected_ns:
                        continue
                    if self._active_stall_expected_ns != expected_ns:
                        self._active_stall_expected_ns = expected_ns
                        self._active_stall_peak_ms = overdue_ms
                        self._active_stall_top = top
                        self._active_stall_frames = frames
                    else:
                        if overdue_ms > self._active_stall_peak_ms:
                            self._active_stall_peak_ms = overdue_ms
                        if (
                            not self._active_stall_frames or self._active_stall_top == "<unknown>"
                        ) and frames:
                            self._active_stall_top = top
                            self._active_stall_frames = frames

    def _record_episode_locked(self, episode: _LagEpisode) -> None:
        self._episodes.append(episode)
        for req in self._in_flight.values():
            if episode.end_ns > req.start_ns and (
                episode.lag_ms > req.peak_lag_ms
                or (episode.lag_ms == req.peak_lag_ms and not req.peak_frames and episode.frames)
            ):
                req.peak_lag_ms = episode.lag_ms
                req.peak_top = episode.top_frame
                req.peak_frames = episode.frames

    def _begin_request(self, loop: asyncio.AbstractEventLoop) -> int:
        with self._lock:
            self._active_requests += 1
        self._ensure_monitor_started(loop)
        return time.perf_counter_ns()

    def _register_request(self, loop: asyncio.AbstractEventLoop) -> tuple[int, _ActiveRequestState]:
        with self._lock:
            self._active_requests += 1
            req_id = next(self._req_counter)
        self._ensure_monitor_started(loop)
        start_ns = time.perf_counter_ns()
        state = _ActiveRequestState(start_ns=start_ns)
        with self._lock:
            self._in_flight[req_id] = state
        return req_id, state

    def _release_request(self, req_id: int | None = None) -> None:
        detached: (
            tuple[
                threading.Thread | None,
                asyncio.Handle | None,
                asyncio.AbstractEventLoop | None,
                int,
            ]
            | None
        ) = None
        with self._lock:
            if req_id is not None:
                self._in_flight.pop(req_id, None)
            if self._active_requests > 0:
                self._active_requests -= 1
            if self._active_requests == 0 and not self._lifespan_active and self._running:
                detached = self._detach_monitor_locked()
        if detached is not None:
            self._join_detached(*detached)

    def _on_lifespan_startup(self, loop: asyncio.AbstractEventLoop) -> None:
        with self._lock:
            self._lifespan_active = True
        self._ensure_monitor_started(loop)

    def _on_lifespan_exit(self) -> None:
        detached: (
            tuple[
                threading.Thread | None,
                asyncio.Handle | None,
                asyncio.AbstractEventLoop | None,
                int,
            ]
            | None
        ) = None
        with self._lock:
            if not self._lifespan_active:
                return
            self._lifespan_active = False
            if self._active_requests == 0 and self._running:
                detached = self._detach_monitor_locked()
        if detached is not None:
            self._join_detached(*detached)

    def _sample_request_lag(
        self,
        req_start_ns: int,
        now_ns: int,
        *,
        flush_stall: bool,
        req_state: _ActiveRequestState | None = None,
    ) -> tuple[float, str, tuple[str, ...], bool]:
        best_lag_ms = 0.0
        best_top = ""
        best_frames: tuple[str, ...] = ()

        with self._lock:
            if req_state is not None:
                best_lag_ms = req_state.peak_lag_ms
                best_top = req_state.peak_top
                best_frames = req_state.peak_frames

            for ep in self._episodes:
                if (
                    ep.end_ns > req_start_ns
                    and ep.start_ns <= now_ns
                    and (
                        ep.lag_ms > best_lag_ms
                        or (ep.lag_ms == best_lag_ms and not best_frames and ep.frames)
                    )
                ):
                    best_lag_ms = ep.lag_ms
                    best_top = ep.top_frame
                    best_frames = ep.frames

            if self._running:
                expected_ns = self._expected_beat_ns
                live_overdue_ms = max(0.0, (now_ns - expected_ns) / 1_000_000.0)
                live_top = ""
                live_frames: tuple[str, ...] = ()
                if self._active_stall_expected_ns == expected_ns:
                    live_overdue_ms = max(live_overdue_ms, self._active_stall_peak_ms)
                    live_top = self._active_stall_top
                    live_frames = self._active_stall_frames

                if live_overdue_ms > best_lag_ms or (
                    live_overdue_ms == best_lag_ms and not best_frames and live_frames
                ):
                    best_lag_ms = live_overdue_ms
                    best_top = live_top
                    best_frames = live_frames

                if flush_stall and (
                    live_overdue_ms >= self.threshold_ms
                    or self._active_stall_expected_ns == expected_ns
                ):
                    self._record_episode_locked(
                        _LagEpisode(
                            start_ns=min(expected_ns, self._last_beat_ns),
                            end_ns=now_ns,
                            lag_ms=live_overdue_ms,
                            top_frame=live_top,
                            frames=live_frames,
                        )
                    )
                    self._last_beat_ns = now_ns
                    self._expected_beat_ns = now_ns
                    self._active_stall_expected_ns = None
                    self._active_stall_peak_ms = 0.0
                    self._active_stall_top = ""
                    self._active_stall_frames = ()
                    if self._loop is not None:
                        self._schedule_soon_locked(self._loop)

            if req_state is not None and (
                best_lag_ms > req_state.peak_lag_ms
                or (
                    best_lag_ms == req_state.peak_lag_ms
                    and not req_state.peak_frames
                    and best_frames
                )
            ):
                req_state.peak_lag_ms = best_lag_ms
                req_state.peak_top = best_top
                req_state.peak_frames = best_frames

        from_watcher = bool(best_frames)
        if best_lag_ms >= self.threshold_ms and not best_frames:
            best_top, best_frames = _capture_fallback_frames()

        return best_lag_ms, best_top, best_frames, from_watcher

    def _finalize_request(
        self,
        *,
        method: str,
        path: str,
        status_code: int | None,
        req_start_ns: int,
        header_lag_ms: float,
        header_top: str,
        header_frames: tuple[str, ...],
        req_state: _ActiveRequestState | None = None,
    ) -> RequestStallReport | None:
        now_ns = time.perf_counter_ns()
        duration_ms = max(0.0, (now_ns - req_start_ns) / 1_000_000.0)
        lag_ms, top_frame, frames, from_watcher = self._sample_request_lag(
            req_start_ns,
            now_ns,
            flush_stall=True,
            req_state=req_state,
        )
        if header_lag_ms > lag_ms or (header_lag_ms == lag_ms and not frames and header_frames):
            lag_ms = header_lag_ms
            top_frame = header_top
            frames = header_frames
        elif not from_watcher and header_frames:
            # Prefer frames captured inside `self.app` at `http.response.start` over
            # post-app `_finalize_request` fallback frames when the watcher didn't sample.
            top_frame = header_top
            frames = header_frames

        report: RequestStallReport | None = None
        if lag_ms >= self.threshold_ms:
            report = RequestStallReport(
                method=method,
                path=path,
                status_code=status_code,
                lag_ms=lag_ms,
                threshold_ms=self.threshold_ms,
                duration_ms=duration_ms,
                top_frame=top_frame or "<unknown>",
                frames=frames,
                timestamp_ns=time.time_ns(),
            )

        with self._lock:
            self._total_requests += 1
            if lag_ms > self._max_lag_ms:
                self._max_lag_ms = lag_ms
            if report is not None:
                self._stalled_requests += 1
                self._recent_stalls.append(report)

        if report is not None:
            self._logger.warning(
                "Event-loop stall on %s %s (status=%s): lag=%.2fms >= threshold=%.2fms "
                "(duration=%.2fms, top_frame=%s)",
                report.method,
                report.path,
                report.status_code,
                report.lag_ms,
                report.threshold_ms,
                report.duration_ms,
                report.top_frame,
            )

        return report

    async def _dispatch_stall(self, report: RequestStallReport) -> None:
        callback = self.on_stall
        if callback is None:
            return
        try:
            result = callback(report)
            if inspect.isawaitable(result):
                await result
        except Exception:
            self._logger.warning(
                "AsyncVetASGIMiddleware on_stall callback failed for %s %s",
                report.method,
                report.path,
                exc_info=True,
            )

    async def _handle_lifespan(
        self,
        scope: ASGIScope,
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        loop = asyncio.get_running_loop()

        async def lifespan_send(message: ASGIMessage) -> None:
            msg_type = message.get("type")
            if msg_type == "lifespan.startup.complete":
                self._on_lifespan_startup(loop)
            elif msg_type in {"lifespan.shutdown.complete", "lifespan.shutdown.failed"}:
                self.close()
            await send(message)

        try:
            await self.app(scope, receive, lifespan_send)
        finally:
            self._on_lifespan_exit()

    async def __call__(
        self,
        scope: ASGIScope,
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if not self.enabled:
            await self.app(scope, receive, send)
            return

        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await self._handle_lifespan(scope, receive, send)
            return
        if scope_type != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        if self._is_excluded(path):
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "UNKNOWN"))
        loop = asyncio.get_running_loop()
        req_id, req_state = self._register_request(loop)
        req_start_ns = req_state.start_ns
        status_code: int | None = None
        header_lag_ms = 0.0
        header_top = ""
        header_frames: tuple[str, ...] = ()
        report: RequestStallReport | None = None

        async def wrapped_send(message: ASGIMessage) -> None:
            nonlocal status_code, header_lag_ms, header_top, header_frames
            if message.get("type") == "http.response.start":
                raw_status = message.get("status")
                if isinstance(raw_status, int) and not isinstance(raw_status, bool):
                    status_code = raw_status
                now_ns = time.perf_counter_ns()
                lag_ms, top_frame, frames, _ = self._sample_request_lag(
                    req_start_ns,
                    now_ns,
                    flush_stall=False,
                    req_state=req_state,
                )
                header_lag_ms = lag_ms
                header_top = top_frame
                header_frames = frames
                if self.inject_headers:
                    message = _inject_lag_headers(
                        message,
                        lag_ms,
                        server_timing=self.server_timing,
                        lag_header_bytes=self._lag_header_bytes,
                    )
            await send(message)

        try:
            try:
                await self.app(scope, receive, wrapped_send)
            finally:
                report = self._finalize_request(
                    method=method,
                    path=path,
                    status_code=status_code,
                    req_start_ns=req_start_ns,
                    header_lag_ms=header_lag_ms,
                    header_top=header_top,
                    header_frames=header_frames,
                    req_state=req_state,
                )
        finally:
            self._release_request(req_id)
            if report is not None:
                await self._dispatch_stall(report)

    def stats(self) -> ASGIStats:
        """Return a thread-safe snapshot of accumulated ASGI event-loop lag metrics."""
        with self._lock:
            return ASGIStats(
                total_requests=self._total_requests,
                stalled_requests=self._stalled_requests,
                max_lag_ms=self._max_lag_ms,
                recent_stalls=tuple(self._recent_stalls),
            )

    def close(self) -> None:
        """Stop the background heartbeat watcher thread cleanly (idempotent)."""
        with self._lock:
            self._lifespan_active = False
            detached = self._detach_monitor_locked() if self._running else None
        if detached is not None:
            self._join_detached(*detached)

    async def aclose(self) -> None:
        """Asynchronously close the middleware watcher thread cleanly (idempotent)."""
        self.close()

    def __enter__(self) -> AsyncVetASGIMiddleware:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> AsyncVetASGIMiddleware:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()
