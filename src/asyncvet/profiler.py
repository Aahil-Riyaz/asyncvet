"""Zero-dependency live event-loop stall flight recorder and Chrome/Perfetto trace exporter."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class StallEvent:
    """Single event-loop stall episode exceeding `threshold_ms`."""

    start_offset_ms: float
    duration_ms: float
    top_frame: str
    frames: tuple[str, ...]
    task_count: int


@dataclass(frozen=True, slots=True)
class HotspotStat:
    """Aggregated stall statistics grouped by top culprit frame."""

    function: str
    location: str
    count: int
    total_ms: float
    max_ms: float
    p95_ms: float


@dataclass(frozen=True, slots=True)
class TraceReport:
    """Summary of an `EventLoopTracer` profiling session."""

    threshold_ms: float
    sample_interval_ms: float
    elapsed_ms: float
    stalls: tuple[StallEvent, ...]
    hotspots: tuple[HotspotStat, ...]
    task_count_start: int
    task_count_end: int
    task_count_delta: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        max_ms = max((s.duration_ms for s in self.stalls), default=0.0)
        return {
            "threshold_ms": round(self.threshold_ms, 2),
            "sample_interval_ms": round(self.sample_interval_ms, 2),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "stall_count": len(self.stalls),
            "max_stall_ms": round(max_ms, 2),
            "task_count_start": self.task_count_start,
            "task_count_end": self.task_count_end,
            "task_count_delta": self.task_count_delta,
            "hotspots": [
                {
                    "function": h.function,
                    "location": h.location,
                    "count": h.count,
                    "total_ms": round(h.total_ms, 2),
                    "max_ms": round(h.max_ms, 2),
                    "p95_ms": round(h.p95_ms, 2),
                }
                for h in self.hotspots
            ],
            "stalls": [
                {
                    "start_offset_ms": round(s.start_offset_ms, 2),
                    "duration_ms": round(s.duration_ms, 2),
                    "top_frame": s.top_frame,
                    "frames": list(s.frames),
                    "task_count": s.task_count,
                }
                for s in self.stalls
            ],
        }

    def to_chrome_trace(self) -> dict[str, Any]:
        """Export recorded stalls as Chrome DevTools / Perfetto Trace Event Format JSON."""
        pid = os.getpid()
        tid = threading.get_ident()
        events: list[dict[str, Any]] = []
        for idx, stall in enumerate(self.stalls):
            events.append(
                {
                    "name": f"EventLoopStall: {stall.top_frame}",
                    "cat": "asyncvet.stall",
                    "ph": "X",
                    "pid": pid,
                    "tid": tid,
                    "ts": max(0, int(stall.start_offset_ms * 1000.0)),
                    "dur": max(1, int(stall.duration_ms * 1000.0)),
                    "args": {
                        "stall_index": idx,
                        "duration_ms": round(stall.duration_ms, 2),
                        "task_count": stall.task_count,
                        "stack": list(stall.frames),
                    },
                }
            )
        return {
            "displayTimeUnit": "ms",
            "traceEvents": events,
        }

    def format_text(self) -> str:
        """Render a crisp terminal hotspot report."""
        lines = [
            (
                f"asyncvet trace summary: {len(self.stalls)} stall(s) >= "
                f"{self.threshold_ms:.1f} ms across {self.elapsed_ms:.1f} ms "
                f"(tasks: {self.task_count_start} -> {self.task_count_end}, "
                f"delta={self.task_count_delta:+d})"
            )
        ]
        if not self.hotspots:
            lines.append("No event-loop stalls detected.")
            return "\n".join(lines)
        lines.append("")
        lines.append(
            f"{'Function':<36} {'Count':>6} {'Total ms':>10} "
            f"{'Max ms':>10} {'p95 ms':>10}  Location"
        )
        lines.append("-" * 96)
        for h in self.hotspots:
            fn_col = h.function[:35] if len(h.function) > 35 else h.function
            lines.append(
                f"{fn_col:<36} {h.count:>6} {h.total_ms:>10.2f} "
                f"{h.max_ms:>10.2f} {h.p95_ms:>10.2f}  {h.location}"
            )
        return "\n".join(lines)


def _capture_loop_frames(loop_thread_id: int) -> tuple[str, tuple[str, ...]]:
    frame = sys._current_frames().get(loop_thread_id)
    if frame is None:
        return "<unknown>", ()
    extracted = traceback.extract_stack(frame)
    if not extracted:
        return "<unknown>", ()

    # Present innermost-first so culprits appear at index 0 cleanly.
    formatted: list[str] = []
    chosen_top: str | None = None
    for summary in reversed(extracted):
        entry = f"{summary.filename}:{summary.lineno} in {summary.name}"
        formatted.append(entry)
        filename = summary.filename.replace("\\", "/").lower()
        in_asyncio_runtime = (
            "/asyncio/" in filename
            or "/selectors.py" in filename
            or summary.name in {"select", "_run_once", "run_forever", "run_until_complete"}
        )
        if (
            chosen_top is None
            and not in_asyncio_runtime
            and summary.name
            not in {
                "<module>",
                "_run_once",
                "run_until_complete",
            }
        ):
            chosen_top = entry
    top = chosen_top or formatted[0]
    return top, tuple(formatted)


def _split_frame_label(top_frame: str) -> tuple[str, str]:
    if " in " in top_frame:
        loc, fn_name = top_frame.rsplit(" in ", maxsplit=1)
        return fn_name.strip(), loc.strip()
    return top_frame, ""


def _percentile_95(sorted_vals: list[float]) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = min(len(sorted_vals) - 1, round(0.95 * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def _aggregate_hotspots(stalls: list[StallEvent]) -> tuple[HotspotStat, ...]:
    grouped: dict[str, list[float]] = {}
    for s in stalls:
        grouped.setdefault(s.top_frame, []).append(s.duration_ms)
    stats: list[HotspotStat] = []
    for top_frame, durations in grouped.items():
        s_durs = sorted(durations)
        fn_name, loc = _split_frame_label(top_frame)
        stats.append(
            HotspotStat(
                function=fn_name,
                location=loc,
                count=len(s_durs),
                total_ms=sum(s_durs),
                max_ms=s_durs[-1],
                p95_ms=_percentile_95(s_durs),
            )
        )
    stats.sort(key=lambda h: (-h.total_ms, -h.max_ms, h.function))
    return tuple(stats)


def write_trace_json(trace_out: Path, report: TraceReport) -> None:
    """Atomically write *report* Chrome/Perfetto trace JSON to *trace_out*."""
    trace_out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report.to_chrome_trace(), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".asyncvet-trace-", suffix=".tmp", dir=trace_out.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, trace_out)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class EventLoopTracer:
    """Background heartbeat sampler detecting event-loop thread stalls cleanly."""

    def __init__(
        self,
        *,
        threshold_ms: float = 50.0,
        sample_interval_ms: float = 10.0,
        trace_out: Path | None = None,
    ) -> None:
        if isinstance(threshold_ms, bool) or not math.isfinite(threshold_ms) or threshold_ms <= 0:
            raise ValueError("threshold_ms must be a finite positive number.")
        if (
            isinstance(sample_interval_ms, bool)
            or not math.isfinite(sample_interval_ms)
            or sample_interval_ms <= 0
        ):
            raise ValueError("sample_interval_ms must be a finite positive number.")
        self.threshold_ms = float(threshold_ms)
        self.sample_interval_ms = float(sample_interval_ms)
        self.trace_out = trace_out
        self._report = TraceReport(
            threshold_ms=self.threshold_ms,
            sample_interval_ms=self.sample_interval_ms,
            elapsed_ms=0.0,
            stalls=(),
            hotspots=(),
            task_count_start=0,
            task_count_end=0,
            task_count_delta=0,
        )
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread_id = 0
        self._beat_handle: asyncio.TimerHandle | None = None
        self._running = False
        self._has_started = False
        self._origin_start_ns = 0
        self._session_start_ns = 0
        self._accumulated_elapsed_ms = 0.0
        self._last_hb_ns = 0
        self._next_hb_deadline_ns = 0
        self.effective_sample_interval_ms = min(
            self.sample_interval_ms,
            max(1.0, self.threshold_ms / 2.0),
        )
        self._last_task_count = 0
        self._task_count_start = 0
        self._stalls: list[StallEvent] = []
        self._episode_hb_ns: int | None = None
        self._episode_peak_ms: float = 0.0
        self._episode_top: str = ""
        self._episode_frames: tuple[str, ...] = ()
        self._episode_tasks: int = 0

    @property
    def report(self) -> TraceReport:
        return self._report

    def _safe_task_count(self) -> int:
        if self._loop is None:
            return 0
        try:
            return len(asyncio.all_tasks(self._loop))
        except Exception:
            return 0

    def _beat(self) -> None:
        if not self._running or self._loop is None:
            return
        now = time.monotonic_ns()
        task_count = self._safe_task_count()
        with self._lock:
            deadline = self._next_hb_deadline_ns
            # A short stall can start and end between background samples,
            # especially on platforms with coarse thread wake-up granularity.
            # Its completed heartbeat still measures deadline lateness.
            # Do not attribute the heartbeat's own stack to that missed sample.
            if self._episode_hb_ns is not None:
                self._flush_episode_locked(now)
            elif (now - deadline) / 1_000_000.0 >= self.threshold_ms:
                self._episode_hb_ns = deadline
                self._episode_tasks = self._last_task_count
                self._flush_episode_locked(now)
            self._last_hb_ns = now
            self._last_task_count = task_count
            self._next_hb_deadline_ns = now + int(self.effective_sample_interval_ms * 1_000_000)
        self._schedule_next_beat()

    def _schedule_next_beat(self) -> None:
        if not self._running or self._loop is None or self._loop.is_closed():
            return
        try:
            self._beat_handle = self._loop.call_later(
                self.effective_sample_interval_ms / 1000.0,
                self._beat,
            )
        except RuntimeError:
            self._beat_handle = None

    def _flush_episode_locked(self, end_ns: int) -> None:
        if self._episode_hb_ns is None:
            return
        actual_ms = max(self._episode_peak_ms, (end_ns - self._episode_hb_ns) / 1_000_000.0)
        if actual_ms >= self.threshold_ms:
            origin_ns = self._origin_start_ns or self._session_start_ns
            self._stalls.append(
                StallEvent(
                    start_offset_ms=max(0.0, (self._episode_hb_ns - origin_ns) / 1e6),
                    duration_ms=actual_ms,
                    top_frame=self._episode_top or "<unknown>",
                    frames=self._episode_frames,
                    task_count=self._episode_tasks,
                )
            )
        self._episode_hb_ns = None
        self._episode_peak_ms = 0.0
        self._episode_top = ""
        self._episode_frames = ()
        self._episode_tasks = 0

    def _sampler_loop(self) -> None:
        interval_s = self.effective_sample_interval_ms / 1000.0
        while not self._stop_event.wait(interval_s):
            now = time.monotonic_ns()
            with self._lock:
                hb = self._last_hb_ns
                deadline = self._next_hb_deadline_ns
                task_count = self._last_task_count
                if (
                    self._episode_hb_ns is not None
                    and deadline != self._episode_hb_ns
                    and hb != self._episode_hb_ns
                ):
                    self._flush_episode_locked(hb)

            overdue_ms = max(0.0, (now - deadline) / 1_000_000.0)
            if overdue_ms >= self.threshold_ms:
                top, frames = _capture_loop_frames(self._loop_thread_id)
                with self._lock:
                    if (
                        not self._running
                        or self._last_hb_ns != hb
                        or self._next_hb_deadline_ns != deadline
                    ):
                        continue
                    if self._episode_hb_ns is None:
                        self._episode_hb_ns = deadline
                        self._episode_top = top
                        self._episode_frames = frames
                        self._episode_peak_ms = overdue_ms
                        self._episode_tasks = task_count
                    else:
                        if overdue_ms > self._episode_peak_ms:
                            self._episode_peak_ms = overdue_ms
                        if self._episode_top == "<unknown>" and frames:
                            self._episode_top = top
                            self._episode_frames = frames

    def start(self, loop: asyncio.AbstractEventLoop, *, reset: bool = True) -> None:
        """Attach to an open *loop*; stop an existing session before restarting."""
        if self._running:
            raise RuntimeError("EventLoopTracer is already running; stop it before restarting.")
        if loop.is_closed():
            raise RuntimeError("Cannot start EventLoopTracer on a closed event loop.")
        self._loop = loop
        self._loop_thread_id = threading.get_ident()
        now = time.monotonic_ns()
        self._session_start_ns = now
        self._last_hb_ns = now
        self._next_hb_deadline_ns = now + int(self.effective_sample_interval_ms * 1_000_000)
        task_now = self._safe_task_count()
        self._last_task_count = task_now
        if reset or not self._has_started:
            self._origin_start_ns = now
            self._task_count_start = task_now
            self._stalls = []
            self._accumulated_elapsed_ms = 0.0
            self._has_started = True
        self._episode_hb_ns = None
        self._stop_event.clear()
        self._running = True
        self._schedule_next_beat()
        self._thread = threading.Thread(
            target=self._sampler_loop,
            name="asyncvet-loop-tracer",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> TraceReport:
        """Stop sampling, tear down sampler thread cleanly, and build `TraceReport`."""
        if not self._running:
            return self._report
        self._running = False
        if self._beat_handle is not None:
            self._beat_handle.cancel()
            self._beat_handle = None
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        end_ns = time.monotonic_ns()
        self._accumulated_elapsed_ms += max(0.0, (end_ns - self._session_start_ns) / 1_000_000.0)
        task_end = self._safe_task_count()
        with self._lock:
            self._flush_episode_locked(end_ns)
            stalls = tuple(self._stalls)

        hotspots = _aggregate_hotspots(list(stalls))
        self._report = TraceReport(
            threshold_ms=self.threshold_ms,
            sample_interval_ms=self.sample_interval_ms,
            elapsed_ms=self._accumulated_elapsed_ms,
            stalls=stalls,
            hotspots=hotspots,
            task_count_start=self._task_count_start,
            task_count_end=task_end,
            task_count_delta=task_end - self._task_count_start,
        )
        if self.trace_out is not None:
            write_trace_json(self.trace_out, self._report)
        return self._report


@asynccontextmanager
async def trace_loop(
    *,
    threshold_ms: float = 50.0,
    sample_interval_ms: float = 10.0,
    trace_out: Path | None = None,
) -> Any:
    """Async context manager attaching `EventLoopTracer` to the current event loop."""
    tracer = EventLoopTracer(
        threshold_ms=threshold_ms,
        sample_interval_ms=sample_interval_ms,
        trace_out=trace_out,
    )
    loop = asyncio.get_running_loop()
    tracer.start(loop)
    try:
        yield tracer
    finally:
        tracer.stop()
