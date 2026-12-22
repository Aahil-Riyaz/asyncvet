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
