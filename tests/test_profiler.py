"""TDD tests for Pillar 3: live stall flight recorder (`profiler.py` & `asyncvet trace`)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from asyncvet import EventLoopTracer, TraceReport, trace_loop


@pytest.mark.asyncio
async def test_trace_loop_captures_sync_stall_stack_and_chrome_trace(tmp_path: Path) -> None:
    trace_file = tmp_path / "loop_trace.json"

    def intentional_sync_sleep() -> None:
        time.sleep(0.12)

    async def handle_request() -> None:
        intentional_sync_sleep()

    before_threads = {t.name for t in threading.enumerate()}
    async with trace_loop(
        threshold_ms=35.0,
        sample_interval_ms=5.0,
        trace_out=trace_file,
    ) as tracer:
        assert isinstance(tracer, EventLoopTracer)
        await handle_request()

    after_threads = {t.name for t in threading.enumerate()}
    assert "asyncvet-loop-tracer" not in after_threads - before_threads

    report = tracer.report
    assert isinstance(report, TraceReport)
    assert len(report.stalls) >= 1
    culprit_found = any(
        "intentional_sync_sleep" in frame or "handle_request" in frame
        for stall in report.stalls
        for frame in stall.frames
    )
    assert culprit_found, f"Expected culprit frame in stalls: {report.stalls}"
    assert max(s.duration_ms for s in report.stalls) >= 35.0
    assert report.hotspots
    top_hotspot = report.hotspots[0]
    assert top_hotspot.count >= 1
    assert top_hotspot.max_ms >= 35.0
    assert top_hotspot.p95_ms >= 35.0

    assert trace_file.is_file()
    trace_payload = json.loads(await asyncio.to_thread(trace_file.read_text, encoding="utf-8"))
    assert "traceEvents" in trace_payload
    x_events = [ev for ev in trace_payload["traceEvents"] if ev.get("ph") == "X"]
    assert len(x_events) >= 1
    ev0 = x_events[0]
    assert isinstance(ev0["pid"], int)
    assert isinstance(ev0["tid"], int)
    assert ev0["ts"] >= 0
    assert ev0["dur"] >= 35_000
    assert isinstance(ev0["args"]["stack"], list) and ev0["args"]["stack"]


@pytest.mark.asyncio
async def test_trace_loop_offloaded_blocking_work_records_zero_stalls() -> None:
    def worker_sleep() -> int:
        time.sleep(0.12)
        return 42

    async with trace_loop(threshold_ms=35.0, sample_interval_ms=5.0) as tracer:
        res = await asyncio.to_thread(worker_sleep)
        assert res == 42

    assert tracer.report.stalls == ()
    assert tracer.report.hotspots == ()


def test_cli_trace_script_json_and_chrome_trace_export(tmp_path: Path) -> None:
    script = tmp_path / "slow_app.py"
    script.write_text(
        """
import asyncio
import sys
import time

def stall_here() -> None:
    time.sleep(0.12)

async def main() -> None:
    await asyncio.sleep(0.01)
    if "--offload" in sys.argv:
        await asyncio.to_thread(stall_here)
    else:
        stall_here()

asyncio.run(main())
""",
        encoding="utf-8",
    )
    chrome_out = tmp_path / "perfetto.json"

    proc_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "asyncvet",
            "trace",
            "--threshold-ms",
            "35",
            "--sample-interval-ms",
            "5",
            "--trace-out",
            str(chrome_out),
            "--json",
            "--",
            str(script),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 0, proc_bad.stderr
    payload = json.loads(proc_bad.stdout)
    assert payload["stall_count"] >= 1
    assert payload["max_stall_ms"] >= 35.0
    assert any(
        "stall_here" in hs["function"] or "main" in hs["function"] for hs in payload["hotspots"]
    )
    assert chrome_out.is_file()

    proc_good = subprocess.run(
        [
            sys.executable,
            "-m",
            "asyncvet",
            "trace",
            "--threshold-ms",
            "35",
            "--sample-interval-ms",
            "5",
            "--json",
            "--",
            str(script),
            "--offload",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_good.returncode == 0, proc_good.stderr
    good_payload = json.loads(proc_good.stdout)
    assert good_payload["stall_count"] == 0


def test_cli_trace_module_mode_and_text_output(tmp_path: Path) -> None:
    pkg = tmp_path / "demo_trace_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "runner.py").write_text(
        """
import asyncio, time

def slow_work() -> None:
    time.sleep(0.11)

async def main() -> None:
    slow_work()

if __name__ == "__main__":
    asyncio.run(main())
""",
        encoding="utf-8",
    )
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = (
        f"{tmp_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(tmp_path)
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "asyncvet",
            "trace",
            "--threshold-ms",
            "35",
            "--sample-interval-ms",
            "5",
            "--",
            "-m",
            "demo_trace_pkg.runner",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "asyncvet trace summary:" in proc.stdout
    assert "slow_work" in proc.stdout or "main" in proc.stdout


@pytest.mark.parametrize("field", ["threshold_ms", "sample_interval_ms"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), True, 0.0])
def test_tracer_rejects_invalid_timing(field: str, value: float) -> None:
    kwargs = {"threshold_ms": 50.0, "sample_interval_ms": 10.0}
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        EventLoopTracer(**kwargs)


@pytest.mark.parametrize("flag", ["--threshold-ms", "--sample-interval-ms"])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0"])
def test_trace_cli_rejects_invalid_timing_before_spawning_target(
    flag: str, value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from asyncvet.cli import main

    def unexpected_spawn(*args: object, **kwargs: object) -> None:
        pytest.fail("Invalid timing must not start a target subprocess")

    monkeypatch.setattr(subprocess, "run", unexpected_spawn)
    assert main(["trace", f"{flag}={value}", "--", "unused.py"]) == 2
    assert "positive" in capsys.readouterr().err


def test_tracer_rejects_overlapping_start_and_preserves_active_session() -> None:
    tracer = EventLoopTracer()
    loop = asyncio.new_event_loop()
    original_thread: threading.Thread | None = None
    try:
        tracer.start(loop)
        original_thread = tracer._thread
        assert original_thread is not None
        with pytest.raises(RuntimeError, match="already running"):
            tracer.start(loop, reset=False)
        assert tracer._thread is original_thread
        assert original_thread.is_alive()
    finally:
        tracer.stop()
        if original_thread is not None:
            original_thread.join(timeout=1.0)
        loop.close()
    assert original_thread is not None and not original_thread.is_alive()


def test_tracer_rejects_closed_loop_before_starting_sampler() -> None:
    tracer = EventLoopTracer()
    loop = asyncio.new_event_loop()
    loop.close()
    try:
        with pytest.raises(RuntimeError, match="closed"):
            tracer.start(loop)
        assert tracer._thread is None
    finally:
        tracer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("interval", [5.0, 80.0, 160.0])
async def test_trace_loop_healthy_wait_does_not_get_false_stall_at_long_interval(
    interval: float,
) -> None:
    # A real event loop may legitimately wake late due to platform timer
    # granularity or scheduling. Test all interval/threshold relationships
    # at a portable threshold; the exact 10ms boundary is tested below.
    async with trace_loop(threshold_ms=80.0, sample_interval_ms=interval) as tracer:
        await asyncio.sleep(0.35)
    assert tracer.report.stalls == ()


def _controlled_tracer() -> EventLoopTracer:
    tracer = EventLoopTracer(threshold_ms=10.0, sample_interval_ms=100.0)
    tracer._running = True
    tracer._origin_start_ns = tracer._session_start_ns = tracer._last_hb_ns = 1_000_000_000
    tracer._next_hb_deadline_ns = 1_005_000_000
    tracer._last_task_count = 1
    return tracer


def _sample_once(tracer: EventLoopTracer, monkeypatch: pytest.MonkeyPatch, now_ns: int) -> None:
    ticks = iter((False, True))
    monkeypatch.setattr(tracer._stop_event, "wait", lambda _timeout: next(ticks))
    monkeypatch.setattr(time, "monotonic_ns", lambda: now_ns)
    tracer._sampler_loop()


def test_healthy_heartbeat_age_is_not_an_overdue_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    from asyncvet import profiler

    tracer = _controlled_tracer()
    captures: list[int] = []

    def capture(thread_id: int) -> tuple[str, tuple[str, ...]]:
        captures.append(thread_id)
        return "fixture.py:1 in task", ("fixture.py:1 in task",)

    monkeypatch.setattr(profiler, "_capture_loop_frames", capture)
    # 14ms heartbeat age exceeds the threshold, but only 9ms late.
    _sample_once(tracer, monkeypatch, 1_014_000_000)
    assert captures == []
    assert tracer._episode_hb_ns is None
    assert tracer.stop().stalls == ()


def test_stale_stack_sample_is_not_recorded_after_heartbeat_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncvet import profiler

    tracer = _controlled_tracer()

    def capture(_thread_id: int) -> tuple[str, tuple[str, ...]]:
        # Model a heartbeat arriving while the sampler is acquiring frames.
        tracer._last_hb_ns = 1_017_000_000
        tracer._next_hb_deadline_ns = 1_022_000_000
        return "fixture.py:1 in stale", ("fixture.py:1 in stale",)

    monkeypatch.setattr(profiler, "_capture_loop_frames", capture)
    _sample_once(tracer, monkeypatch, 1_017_000_000)
    assert tracer._episode_hb_ns is None
    assert tracer.stop().stalls == ()


def test_stop_flushes_sampled_deadline_lateness(monkeypatch: pytest.MonkeyPatch) -> None:
    from asyncvet import profiler

    tracer = _controlled_tracer()
    frame = "fixture.py:1 in task"
    monkeypatch.setattr(profiler, "_capture_loop_frames", lambda _thread_id: (frame, (frame,)))
    _sample_once(tracer, monkeypatch, 1_015_000_000)
    # Stop at 25ms overdue, not 30ms from the previous heartbeat.
    monkeypatch.setattr(time, "monotonic_ns", lambda: 1_030_000_000)
    report = tracer.stop()
    assert len(report.stalls) == 1
    stall = report.stalls[0]
    assert stall.start_offset_ms == 5.0
    assert stall.duration_ms == 25.0
    assert stall.top_frame == frame
    assert stall.task_count == 1


def test_completed_heartbeat_flushes_exact_deadline_lateness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncvet import profiler

    tracer = _controlled_tracer()
    frame = "fixture.py:1 in task"
    monkeypatch.setattr(profiler, "_capture_loop_frames", lambda _thread_id: (frame, (frame,)))
    _sample_once(tracer, monkeypatch, 1_020_000_000)
    tracer._last_hb_ns = 1_023_000_000
    tracer._next_hb_deadline_ns = 1_028_000_000
    _sample_once(tracer, monkeypatch, 1_024_000_000)
    report = tracer.stop()
    assert len(report.stalls) == 1
    assert report.stalls[0].start_offset_ms == 5.0
    assert report.stalls[0].duration_ms == 18.0


def test_resumed_trace_duration_excludes_stopped_gap_and_offsets_stay_monotonic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from asyncvet import profiler

    class ManualSamplerThread:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            pass

    monkeypatch.setattr(profiler.threading, "Thread", ManualSamplerThread)
    clock = [1_000_000_000]
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock[0])
    tracer = EventLoopTracer(threshold_ms=10.0, sample_interval_ms=100.0)
    loop = asyncio.new_event_loop()
    try:
        tracer.start(loop)
        clock[0] += 40_000_000
        assert tracer.stop().elapsed_ms == 40.0

        clock[0] += 1_000_000_000  # tracer is stopped during this gap
        tracer.start(loop, reset=False)
        resumed_start = clock[0]
        frame = "fixture.py:1 in task"
        monkeypatch.setattr(profiler, "_capture_loop_frames", lambda _thread_id: (frame, (frame,)))
        _sample_once(tracer, monkeypatch, resumed_start + 20_000_000)
        monkeypatch.setattr(time, "monotonic_ns", lambda: resumed_start + 30_000_000)
        report = tracer.stop()
        assert report.elapsed_ms == 70.0
        assert len(report.stalls) == 1
        # Preserve the established wall-clock/Chrome trace offset contract:
        # 40ms active first run + 1000ms stopped + 5ms deadline.
        assert report.stalls[0].start_offset_ms == 1045.0
        assert report.stalls[0].duration_ms == 25.0
        # Stopped time is excluded from measured duration and active elapsed_ms.
    finally:
        tracer.stop()
        loop.close()


def test_late_heartbeat_records_measured_stall_without_background_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = _controlled_tracer()
    loop = asyncio.new_event_loop()
    tracer._loop = loop
    try:
        monkeypatch.setattr(time, "monotonic_ns", lambda: 1_023_000_000)
        tracer._beat()
        assert len(tracer._stalls) == 1
        stall = tracer._stalls[0]
        assert stall.start_offset_ms == 5.0
        assert stall.duration_ms == 18.0
        assert stall.top_frame == "<unknown>"
        assert stall.frames == ()
        # A later on-time heartbeat cannot duplicate the missed-sample event.
        monkeypatch.setattr(time, "monotonic_ns", lambda: 1_028_000_000)
        tracer._beat()
        assert tracer.stop().stalls == (stall,)
    finally:
        tracer.stop()
        loop.close()


def test_heartbeat_age_above_threshold_is_not_deadline_lateness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracer = _controlled_tracer()
    loop = asyncio.new_event_loop()
    tracer._loop = loop
    try:
        monkeypatch.setattr(time, "monotonic_ns", lambda: 1_014_000_000)
        tracer._beat()  # Age is 14ms, but deadline lateness is only 9ms.
        assert tracer.stop().stalls == ()
    finally:
        tracer.stop()
        loop.close()


def test_heartbeat_closes_sampled_episode_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from asyncvet import profiler

    tracer = _controlled_tracer()
    loop = asyncio.new_event_loop()
    tracer._loop = loop
    try:
        frame = "fixture.py:1 in task"
        monkeypatch.setattr(profiler, "_capture_loop_frames", lambda _thread_id: (frame, (frame,)))
        _sample_once(tracer, monkeypatch, 1_020_000_000)
        monkeypatch.setattr(time, "monotonic_ns", lambda: 1_023_000_000)
        tracer._beat()
        report = tracer.stop()
        assert len(report.stalls) == 1
        assert report.stalls[0].duration_ms == 18.0
        assert report.stalls[0].top_frame == frame
    finally:
        tracer.stop()
        loop.close()


def test_tracer_uses_deadline_cadence_without_changing_reported_interval() -> None:
    tracer = EventLoopTracer(threshold_ms=10.0, sample_interval_ms=100.0)
    assert tracer.effective_sample_interval_ms == 5.0
    assert tracer.report.sample_interval_ms == 100.0
