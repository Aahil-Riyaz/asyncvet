"""Comprehensive pure-ASGI 3.0 tests for `asyncvet.middleware` (zero framework deps)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any

import pytest

from asyncvet.middleware import (
    ASGIMessage,
    ASGIReceive,
    ASGIScope,
    ASGISend,
    ASGIStats,
    AsyncVetASGIMiddleware,
    RequestStallReport,
)


def _http_scope(path: str = "/items", method: str = "GET") -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
    }


async def _empty_receive() -> ASGIMessage:
    return {"type": "http.request", "body": b"", "more_body": False}


async def _run_http(
    app: Any,
    *,
    path: str = "/items",
    method: str = "GET",
) -> list[ASGIMessage]:
    sent: list[ASGIMessage] = []

    async def send(message: ASGIMessage) -> None:
        sent.append(message)

    await app(_http_scope(path=path, method=method), _empty_receive, send)
    return sent


def _headers_list(messages: list[ASGIMessage]) -> list[tuple[bytes, bytes]]:
    start = next(m for m in messages if m["type"] == "http.response.start")
    return [(bytes(k), bytes(v)) for k, v in start.get("headers", [])]


def _headers_map(messages: list[ASGIMessage]) -> dict[bytes, list[bytes]]:
    grouped: dict[bytes, list[bytes]] = {}
    for k, v in _headers_list(messages):
        grouped.setdefault(k.lower(), []).append(v)
    return grouped


def _parse_server_timing_lag(header_value: bytes) -> float:
    text = header_value.decode("ascii")
    for part in text.split(","):
        segment = part.strip()
        if segment.startswith("asyncvet-lag;dur="):
            return float(segment.split("=", maxsplit=1)[1])
    raise AssertionError(f"asyncvet-lag metric missing from Server-Timing: {text!r}")


def _lingering_middleware_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("asyncvet-asgi-")]


def _sync_blocking_sleep(seconds: float) -> None:
    time.sleep(seconds)


@pytest.mark.asyncio
async def test_clean_async_endpoint_records_zero_stalls_and_preserves_headers() -> None:
    original_headers = [
        (b"content-type", b"text/plain"),
        (b"Server-Timing", b"db;dur=3.1"),
        (b"X-AsyncVet-Loop-Lag-Ms", b"999.99"),
        (b"x-asyncvet-loop-lag-ms", b"888.88"),
    ]
    original_start_message: dict[str, Any] = {
        "type": "http.response.start",
        "status": 200,
        "headers": original_headers,
    }

    async def clean_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await asyncio.sleep(0.05)
        await send(original_start_message)
        await send({"type": "http.response.body", "body": b"ok"})

    stalls: list[RequestStallReport] = []
    middleware = AsyncVetASGIMiddleware(
        clean_app,
        threshold_ms=35.0,
        sample_interval_ms=5.0,
        on_stall=stalls.append,
    )

    messages = await _run_http(middleware, path="/healthy", method="GET")

    # Caller's original message dict & headers list must NOT be mutated in place.
    assert original_start_message["headers"] is original_headers
    assert len(original_headers) == 4
    assert original_headers[1] == (b"Server-Timing", b"db;dur=3.1")

    headers = _headers_map(messages)
    assert headers[b"content-type"] == [b"text/plain"]

    # Existing Server-Timing metric preserved & asyncvet-lag appended cleanly.
    assert len(headers[b"server-timing"]) == 1
    st_val = headers[b"server-timing"][0]
    assert st_val.startswith(b"db;dur=3.1, asyncvet-lag;dur=")
    st_lag = _parse_server_timing_lag(st_val)
    assert st_lag < 35.0

    # Custom lag header replaced cleanly with zero duplicates.
    assert len(headers[b"x-asyncvet-loop-lag-ms"]) == 1
    header_lag = float(headers[b"x-asyncvet-loop-lag-ms"][0].decode("ascii"))
    assert header_lag == pytest.approx(st_lag, abs=0.01)
    assert header_lag < 35.0

    # Zero stalls recorded.
    assert stalls == []
    stats = middleware.stats()
    assert isinstance(stats, ASGIStats)
    assert stats.total_requests == 1
    assert stats.stalled_requests == 0
    assert stats.recent_stalls == ()
    assert stats.max_lag_ms < 35.0
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_clean_async_endpoint_adds_server_timing_when_absent_and_respects_flags() -> None:
    async def simple_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await asyncio.sleep(0.02)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"hi"})

    mw_default = AsyncVetASGIMiddleware(simple_app, threshold_ms=40.0)
    msgs = await _run_http(mw_default)
    headers = _headers_map(msgs)
    assert len(headers[b"server-timing"]) == 1
    assert headers[b"server-timing"][0].startswith(b"asyncvet-lag;dur=")
    assert len(headers[b"x-asyncvet-loop-lag-ms"]) == 1

    mw_no_headers = AsyncVetASGIMiddleware(simple_app, inject_headers=False)
    msgs_no_hdr = await _run_http(mw_no_headers)
    assert _headers_map(msgs_no_hdr) == {}

    mw_timing_only = AsyncVetASGIMiddleware(simple_app, lag_header_name="")
    msgs_timing = await _run_http(mw_timing_only)
    hdr_timing = _headers_map(msgs_timing)
    assert b"server-timing" in hdr_timing
    assert b"x-asyncvet-loop-lag-ms" not in hdr_timing

    mw_lag_only = AsyncVetASGIMiddleware(
        simple_app,
        server_timing=False,
        lag_header_name="X-Custom-Lag",
    )
    msgs_lag = await _run_http(mw_lag_only)
    hdr_lag = _headers_map(msgs_lag)
    assert b"server-timing" not in hdr_lag
    assert b"x-custom-lag" in hdr_lag
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_blocking_endpoint_triggers_sync_and_async_callbacks_logs_and_headers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def culprit_blocking_work() -> None:
        _sync_blocking_sleep(0.08)

    async def blocking_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        culprit_blocking_work()
        await send({"type": "http.response.start", "status": 201, "headers": []})
        await send({"type": "http.response.body", "body": b"slow"})

    # 1. Sync on_stall callback
    sync_reports: list[RequestStallReport] = []
    mw_sync = AsyncVetASGIMiddleware(
        blocking_app,
        threshold_ms=25.0,
        sample_interval_ms=5.0,
        on_stall=sync_reports.append,
    )

    with caplog.at_level(logging.WARNING, logger="asyncvet.middleware"):
        msgs_sync = await _run_http(mw_sync, path="/compute", method="POST")

    assert len(sync_reports) == 1
    rep = sync_reports[0]
    assert isinstance(rep, RequestStallReport)
    assert rep.method == "POST"
    assert rep.path == "/compute"
    assert rep.status_code == 201
    assert rep.threshold_ms == 25.0
    assert rep.lag_ms >= 25.0
    assert rep.duration_ms >= 25.0
    assert rep.timestamp_ns > 0
    assert rep.frames
    assert any(
        "culprit_blocking_work" in frame
        or "_sync_blocking_sleep" in frame
        or "blocking_app" in frame
        for frame in (rep.top_frame, *rep.frames)
    ), f"Expected culprit frame in {rep.top_frame!r} / {rep.frames!r}"

    # Verify JSON serialization of both models
    rep_dict = json.loads(json.dumps(rep.to_dict()))
    assert rep_dict["method"] == "POST"
    assert rep_dict["path"] == "/compute"
    assert rep_dict["status_code"] == 201
    assert rep_dict["lag_ms"] >= 25.0
    assert isinstance(rep_dict["frames"], list)

    # Verify response headers report >= 25 ms
    headers_sync = _headers_map(msgs_sync)
    assert _parse_server_timing_lag(headers_sync[b"server-timing"][0]) >= 25.0
    assert float(headers_sync[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) >= 25.0

    # Verify warning logged to asyncvet.middleware
    assert any(
        record.name == "asyncvet.middleware"
        and record.levelno == logging.WARNING
        and "POST /compute" in record.getMessage()
        for record in caplog.records
    )

    # Verify stats()
    stats = mw_sync.stats()
    assert stats.total_requests == 1
    assert stats.stalled_requests == 1
    assert stats.max_lag_ms >= 25.0
    assert stats.recent_stalls == (rep,)
    stats_dict = json.loads(json.dumps(stats.to_dict()))
    assert stats_dict["stalled_requests"] == 1
    assert len(stats_dict["recent_stalls"]) == 1

    # 2. Async on_stall callback
    async_reports: list[RequestStallReport] = []

    async def on_stall_async(report: RequestStallReport) -> None:
        await asyncio.sleep(0)
        async_reports.append(report)

    mw_async = AsyncVetASGIMiddleware(
        blocking_app,
        threshold_ms=25.0,
        sample_interval_ms=5.0,
        on_stall=on_stall_async,
    )
    msgs_async = await _run_http(mw_async, path="/compute-async", method="PUT")
    assert len(async_reports) == 1
    assert async_reports[0].path == "/compute-async"
    assert async_reports[0].lag_ms >= 25.0
    assert float(_headers_map(msgs_async)[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) >= 25.0
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_blocking_during_streaming_body_is_detected() -> None:
    async def streaming_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"chunk-1", "more_body": True})
        _sync_blocking_sleep(0.08)  # asyncvet: ignore[AV002]
        await send({"type": "http.response.body", "body": b"chunk-2", "more_body": False})

    reports: list[RequestStallReport] = []
    mw = AsyncVetASGIMiddleware(
        streaming_app,
        threshold_ms=25.0,
        sample_interval_ms=5.0,
        on_stall=reports.append,
    )
    await _run_http(mw, path="/stream")
    assert len(reports) == 1
    assert reports[0].status_code == 200
    assert reports[0].lag_ms >= 25.0
    assert mw.stats().stalled_requests == 1
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_offloaded_blocking_work_records_zero_stalls() -> None:
    async def offloaded_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await asyncio.to_thread(_sync_blocking_sleep, 0.08)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"offloaded"})

    reports: list[RequestStallReport] = []
    mw = AsyncVetASGIMiddleware(
        offloaded_app,
        threshold_ms=30.0,
        sample_interval_ms=5.0,
        on_stall=reports.append,
    )
    msgs = await _run_http(mw, path="/offloaded")
    assert reports == []
    stats = mw.stats()
    assert stats.total_requests == 1
    assert stats.stalled_requests == 0
    assert stats.recent_stalls == ()
    assert float(_headers_map(msgs)[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) < 30.0
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_lifespan_and_websocket_passthrough_and_clean_shutdown() -> None:
    events: list[str] = []

    async def app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        if scope["type"] == "websocket":
            events.append("ws")
            msg = await receive()
            assert msg["type"] == "websocket.connect"
            await send({"type": "websocket.accept"})
            await send({"type": "websocket.close", "code": 1000})
            return

        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    events.append("startup")
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    events.append("shutdown")
                    await send({"type": "lifespan.shutdown.complete"})
                    return
            return

        if scope["path"] == "/block":
            _sync_blocking_sleep(0.08)  # asyncvet: ignore[AV002]
        else:
            await asyncio.sleep(0.03)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = AsyncVetASGIMiddleware(app, threshold_ms=25.0, sample_interval_ms=5.0)

    # 1. WebSocket scope passes straight through untouched.
    ws_sent: list[ASGIMessage] = []

    async def ws_receive() -> ASGIMessage:
        return {"type": "websocket.connect"}

    async def ws_send(msg: ASGIMessage) -> None:
        ws_sent.append(msg)

    await mw({"type": "websocket", "path": "/ws"}, ws_receive, ws_send)
    assert events == ["ws"]
    assert ws_sent == [{"type": "websocket.accept"}, {"type": "websocket.close", "code": 1000}]
    assert mw.stats().total_requests == 0
    assert _lingering_middleware_threads() == []

    # 2. Lifespan startup -> warm HTTP requests -> clean shutdown.
    incoming: asyncio.Queue[ASGIMessage] = asyncio.Queue()
    lifespan_sent: list[ASGIMessage] = []
    startup_done = asyncio.Event()

    async def ls_receive() -> ASGIMessage:
        return await incoming.get()

    async def ls_send(msg: ASGIMessage) -> None:
        lifespan_sent.append(msg)
        if msg["type"] == "lifespan.startup.complete":
            startup_done.set()

    lifespan_task = asyncio.create_task(mw({"type": "lifespan"}, ls_receive, ls_send))
    await incoming.put({"type": "lifespan.startup"})
    await asyncio.wait_for(startup_done.wait(), timeout=2.0)

    # Monitor stays warm during active lifespan.
    assert len(_lingering_middleware_threads()) == 1

    # Blocking request followed immediately by a clean request must NOT taint the clean request.
    await _run_http(mw, path="/block")
    clean_msgs = await _run_http(mw, path="/clean")
    assert mw.stats().total_requests == 2
    assert mw.stats().stalled_requests == 1
    assert float(_headers_map(clean_msgs)[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) < 25.0

    # Trigger lifespan shutdown -> middleware closes watcher cleanly without altering messages.
    await incoming.put({"type": "lifespan.shutdown"})
    await asyncio.wait_for(lifespan_task, timeout=2.0)

    assert lifespan_sent == [
        {"type": "lifespan.startup.complete"},
        {"type": "lifespan.shutdown.complete"},
    ]
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_exclude_paths_and_enabled_false_bypass_middleware() -> None:
    async def blocking_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        _sync_blocking_sleep(0.06)  # asyncvet: ignore[AV002]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    reports: list[RequestStallReport] = []
    mw = AsyncVetASGIMiddleware(
        blocking_app,
        threshold_ms=20.0,
        sample_interval_ms=5.0,
        exclude_paths=("/healthz", "/internal/*"),
        on_stall=reports.append,
    )

    # Excluded exact & wildcard paths bypass completely.
    for excluded_path in ("/healthz", "/internal/", "/internal/metrics", "/internal/v1/debug"):
        msgs = await _run_http(mw, path=excluded_path)
        assert _headers_map(msgs) == {}

    assert reports == []
    assert mw.stats().total_requests == 0
    assert _lingering_middleware_threads() == []

    # Non-matching sibling path `/internalized` IS monitored.
    msgs_monitored = await _run_http(mw, path="/internalized")
    assert b"server-timing" in _headers_map(msgs_monitored)
    assert mw.stats().total_requests == 1
    assert mw.stats().stalled_requests == 1
    assert len(reports) == 1

    # enabled=False bypasses everything.
    disabled_reports: list[RequestStallReport] = []
    mw_disabled = AsyncVetASGIMiddleware(
        blocking_app,
        threshold_ms=20.0,
        enabled=False,
        on_stall=disabled_reports.append,
    )
    msgs_disabled = await _run_http(mw_disabled, path="/any")
    assert _headers_map(msgs_disabled) == {}
    assert disabled_reports == []
    assert mw_disabled.stats().total_requests == 0
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_bounded_ring_buffer_eviction_and_zero_capacity() -> None:
    async def blocking_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        _sync_blocking_sleep(0.06)  # asyncvet: ignore[AV002]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = AsyncVetASGIMiddleware(
        blocking_app,
        threshold_ms=20.0,
        sample_interval_ms=5.0,
        max_recent_stalls=3,
    )
    for idx in range(1, 6):
        await _run_http(mw, path=f"/stall/{idx}")

    stats = mw.stats()
    assert stats.total_requests == 5
    assert stats.stalled_requests == 5
    assert len(stats.recent_stalls) == 3
    assert [s.path for s in stats.recent_stalls] == ["/stall/3", "/stall/4", "/stall/5"]

    # max_recent_stalls=0 keeps counting stalls without retaining reports.
    mw_zero = AsyncVetASGIMiddleware(
        blocking_app,
        threshold_ms=20.0,
        sample_interval_ms=5.0,
        max_recent_stalls=0,
    )
    await _run_http(mw_zero, path="/stall/zero")
    zero_stats = mw_zero.stats()
    assert zero_stats.stalled_requests == 1
    assert zero_stats.recent_stalls == ()
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_exception_resilience_in_callbacks_and_app(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def blocking_ok_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        _sync_blocking_sleep(0.06)  # asyncvet: ignore[AV002]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"still-ok"})

    def failing_sync_cb(report: RequestStallReport) -> None:
        raise RuntimeError(f"sync sink down for {report.path}")

    async def failing_async_cb(report: RequestStallReport) -> None:
        await asyncio.sleep(0)
        raise RuntimeError(f"async sink down for {report.path}")

    with caplog.at_level(logging.WARNING, logger="asyncvet.middleware"):
        mw_sync_fail = AsyncVetASGIMiddleware(
            blocking_ok_app,
            threshold_ms=20.0,
            sample_interval_ms=5.0,
            on_stall=failing_sync_cb,
        )
        msgs1 = await _run_http(mw_sync_fail, path="/cb-sync-fail")
        assert msgs1[-1]["body"] == b"still-ok"
        assert mw_sync_fail.stats().stalled_requests == 1

        mw_async_fail = AsyncVetASGIMiddleware(
            blocking_ok_app,
            threshold_ms=20.0,
            sample_interval_ms=5.0,
            on_stall=failing_async_cb,
        )
        msgs2 = await _run_http(mw_async_fail, path="/cb-async-fail")
        assert msgs2[-1]["body"] == b"still-ok"
        assert mw_async_fail.stats().stalled_requests == 1

    assert any("on_stall callback failed" in rec.getMessage() for rec in caplog.records)

    # App raising before http.response.start still decrements active requests & cleans up.
    crash_reports: list[RequestStallReport] = []

    async def crashing_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        _sync_blocking_sleep(0.06)  # asyncvet: ignore[AV002]
        raise ValueError("boom before response")

    mw_crash = AsyncVetASGIMiddleware(
        crashing_app,
        threshold_ms=20.0,
        sample_interval_ms=5.0,
        on_stall=crash_reports.append,
    )
    with pytest.raises(ValueError, match="boom before response"):
        await _run_http(mw_crash, path="/crash")

    assert len(crash_reports) == 1
    assert crash_reports[0].status_code is None
    assert mw_crash.stats().total_requests == 1
    assert mw_crash.stats().stalled_requests == 1
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_concurrent_requests_context_managers_and_zero_thread_leaks() -> None:
    async def concurrent_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await asyncio.sleep(0.03)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async with AsyncVetASGIMiddleware(
        concurrent_app,
        threshold_ms=35.0,
        sample_interval_ms=5.0,
    ) as mw:
        await asyncio.gather(
            _run_http(mw, path="/c/1"),
            _run_http(mw, path="/c/2"),
            _run_http(mw, path="/c/3"),
            _run_http(mw, path="/c/4"),
        )
        assert mw.stats().total_requests == 4
        assert mw.stats().stalled_requests == 0

    # Idempotent close / aclose & sync context manager support.
    mw.close()
    await mw.aclose()
    with AsyncVetASGIMiddleware(concurrent_app) as sync_mw:
        await _run_http(sync_mw, path="/sync-cm")
    assert _lingering_middleware_threads() == []


def test_init_validation_rejects_invalid_configuration() -> None:
    async def noop_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        return None

    with pytest.raises(ValueError, match="threshold_ms"):
        AsyncVetASGIMiddleware(noop_app, threshold_ms=0.0)
    with pytest.raises(ValueError, match="threshold_ms"):
        AsyncVetASGIMiddleware(noop_app, threshold_ms=-5.0)
    with pytest.raises(ValueError, match="threshold_ms"):
        AsyncVetASGIMiddleware(noop_app, threshold_ms=float("nan"))
    with pytest.raises(ValueError, match="sample_interval_ms"):
        AsyncVetASGIMiddleware(noop_app, sample_interval_ms=0.0)
    with pytest.raises(ValueError, match="sample_interval_ms"):
        AsyncVetASGIMiddleware(noop_app, sample_interval_ms=float("inf"))
    with pytest.raises(ValueError, match="max_recent_stalls"):
        AsyncVetASGIMiddleware(noop_app, max_recent_stalls=-1)
    with pytest.raises(ValueError, match="header"):
        AsyncVetASGIMiddleware(noop_app, lag_header_name="x-bad\r\nheader")
    with pytest.raises(ValueError, match="ASCII"):
        AsyncVetASGIMiddleware(noop_app, lag_header_name="x-lag-é")


@pytest.mark.asyncio
async def test_post_await_blocking_and_finalized_episode_attribution() -> None:
    """Blocking after an await and yielding before response.start still attributes stall."""

    async def mid_block_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await asyncio.sleep(0.015)
        _sync_blocking_sleep(0.08)  # asyncvet: ignore[AV002]
        await asyncio.sleep(0)
        # Tuple headers and empty existing server-timing value exercise edge cases.
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": ((b"server-timing", b""),),
            }
        )
        await send({"type": "http.response.body", "body": b"done"})

    reports: list[RequestStallReport] = []
    mw = AsyncVetASGIMiddleware(
        mid_block_app,
        threshold_ms=25.0,
        sample_interval_ms=5.0,
        on_stall=reports.append,
    )
    msgs = await _run_http(mw, path="/mid-block")
    assert len(reports) == 1
    assert reports[0].lag_ms >= 25.0
    assert reports[0].frames

    headers = _headers_map(msgs)
    st_val = headers[b"server-timing"][0]
    assert st_val.startswith(b"asyncvet-lag;dur=")
    assert _parse_server_timing_lag(st_val) >= 25.0
    assert float(headers[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) >= 25.0
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_lifespan_abnormal_exit_and_dataclass_immutability() -> None:
    async def crashing_lifespan_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        if scope["type"] == "lifespan":
            msg = await receive()
            assert msg["type"] == "lifespan.startup"
            await send({"type": "lifespan.startup.complete"})
            raise RuntimeError("lifespan crashed mid-run")
        await send({"type": "http.response.start", "status": 204})
        await send({"type": "http.response.body", "body": b""})

    mw = AsyncVetASGIMiddleware(crashing_lifespan_app, threshold_ms=30.0)

    async def ls_receive() -> ASGIMessage:
        return {"type": "lifespan.startup"}

    async def ls_send(msg: ASGIMessage) -> None:
        return None

    with pytest.raises(RuntimeError, match="lifespan crashed mid-run"):
        await mw({"type": "lifespan"}, ls_receive, ls_send)

    # Watcher thread must be stopped & joined even when lifespan exits abnormally.
    assert _lingering_middleware_threads() == []

    # Response without `headers` key works cleanly.
    msgs = await _run_http(mw, path="/no-headers")
    assert b"server-timing" in _headers_map(msgs)
    stats = mw.stats()
    assert not hasattr(stats, "__dict__")
    with pytest.raises(AttributeError):
        stats.total_requests = 999  # type: ignore[misc]
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_fallback_frames_preserve_in_app_header_frames_over_finalize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When watcher sampling misses a fast stall, preserve in-app header frames over finalize."""

    async def slow_without_watcher(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        _sync_blocking_sleep(0.05)  # asyncvet: ignore[AV002]
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    reports: list[RequestStallReport] = []
    mw = AsyncVetASGIMiddleware(
        slow_without_watcher,
        threshold_ms=20.0,
        sample_interval_ms=5.0,
        on_stall=reports.append,
    )
    # Simulate delayed watcher thread that does not populate _active_stall_frames in time.
    monkeypatch.setattr(mw, "_watcher_loop", lambda stop_event, tid: stop_event.wait(1.0))

    await _run_http(mw, path="/delayed-watcher")
    assert len(reports) == 1
    rep = reports[0]
    assert "_capture_loop_frames" not in rep.top_frame
    assert any("slow_without_watcher" in f for f in (rep.top_frame, *rep.frames))
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_early_stall_survives_episode_ring_eviction_and_isolates_concurrent_requests() -> (
    None
):
    from asyncvet.middleware import _MAX_EPISODES, _LagEpisode

    started_early = asyncio.Event()
    proceed_after_eviction = asyncio.Event()
    late_done = asyncio.Event()
    reports: list[RequestStallReport] = []

    async def app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        path = scope["path"]
        if path == "/early":
            started_early.set()
            await proceed_after_eviction.wait()
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"early"})
            return
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"late"})
        late_done.set()

    mw = AsyncVetASGIMiddleware(
        app,
        threshold_ms=25.0,
        sample_interval_ms=5.0,
        on_stall=reports.append,
        max_recent_stalls=10,
    )

    early_task = asyncio.create_task(_run_http(mw, path="/early"))
    await started_early.wait()

    # Inject a significant stall overlapping /early, then start /late and evict the ring.
    stall_end = time.perf_counter_ns() + 1_000
    with mw._lock:
        mw._record_episode_locked(
            _LagEpisode(
                start_ns=stall_end - 80_000_000,
                end_ns=stall_end,
                lag_ms=82.5,
                top_frame="early_culprit:42 in hot_fn",
                frames=("early_culprit:42 in hot_fn",),
            )
        )

    # Start /late strictly after the stall ended.
    late_msgs = await _run_http(mw, path="/late")
    await late_done.wait()
    assert float(_headers_map(late_msgs)[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) < 25.0

    # Flood more than _MAX_EPISODES small heartbeats to evict the 82.5 ms episode from the ring.
    base_ns = time.perf_counter_ns()
    with mw._lock:
        for i in range(_MAX_EPISODES + 50):
            ts = base_ns + i * 1_000
            mw._record_episode_locked(
                _LagEpisode(start_ns=ts, end_ns=ts + 500, lag_ms=1.2, top_frame="", frames=())
            )
        assert len(mw._episodes) == _MAX_EPISODES
        assert all(ep.lag_ms < 25.0 for ep in mw._episodes)

    proceed_after_eviction.set()
    early_msgs = await early_task

    assert float(
        _headers_map(early_msgs)[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")
    ) == pytest.approx(82.5, abs=0.01)
    assert len(reports) == 1
    assert reports[0].path == "/early"
    assert reports[0].lag_ms == pytest.approx(82.5, abs=0.01)
    assert reports[0].top_frame == "early_culprit:42 in hot_fn"
    assert reports[0].frames == ("early_culprit:42 in hot_fn",)
    stats = mw.stats()
    assert stats.total_requests == 2
    assert stats.stalled_requests == 1
    assert stats.max_lag_ms == pytest.approx(82.5, abs=0.01)
    assert mw._in_flight == {}
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_streaming_retains_early_header_and_records_higher_late_stall_after_eviction() -> (
    None
):
    from asyncvet.middleware import _MAX_EPISODES, _LagEpisode

    allow_headers = asyncio.Event()
    headers_sent = asyncio.Event()
    finish_body = asyncio.Event()
    reports: list[RequestStallReport] = []

    async def app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        await allow_headers.wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        headers_sent.set()
        await finish_body.wait()
        await send({"type": "http.response.body", "body": b"done", "more_body": False})

    mw = AsyncVetASGIMiddleware(
        app,
        threshold_ms=25.0,
        sample_interval_ms=5.0,
        on_stall=reports.append,
        max_recent_stalls=0,
    )

    task = asyncio.create_task(_run_http(mw, path="/stream-two-stalls"))
    # Wait until request is registered, then inject early 55 ms stall + ring flood before headers.
    for _ in range(50):
        with mw._lock:
            if mw._in_flight:
                break
        await asyncio.sleep(0.001)

    with mw._lock:
        ts = time.perf_counter_ns()
        mw._record_episode_locked(
            _LagEpisode(
                start_ns=ts - 55_000_000,
                end_ns=ts + 1_000,
                lag_ms=55.0,
                top_frame="early_fn",
                frames=("early_fn",),
            )
        )
        for i in range(_MAX_EPISODES + 20):
            t = ts + 2_000 + i * 1_000
            mw._record_episode_locked(
                _LagEpisode(start_ns=t, end_ns=t + 500, lag_ms=1.0, top_frame="", frames=())
            )

    allow_headers.set()
    await headers_sent.wait()

    with mw._lock:
        ts2 = time.perf_counter_ns()
        mw._record_episode_locked(
            _LagEpisode(
                start_ns=ts2 - 95_000_000,
                end_ns=ts2 + 1_000,
                lag_ms=95.0,
                top_frame="late_fn",
                frames=("late_fn",),
            )
        )
        for i in range(_MAX_EPISODES + 20):
            t = ts2 + 2_000 + i * 1_000
            mw._record_episode_locked(
                _LagEpisode(start_ns=t, end_ns=t + 500, lag_ms=1.0, top_frame="", frames=())
            )

    finish_body.set()
    msgs = await task

    assert float(_headers_map(msgs)[b"x-asyncvet-loop-lag-ms"][0].decode("ascii")) == pytest.approx(
        55.0, abs=0.01
    )
    assert len(reports) == 1
    assert reports[0].lag_ms == pytest.approx(95.0, abs=0.01)
    assert reports[0].top_frame == "late_fn"
    assert mw.stats().stalled_requests == 1
    assert mw.stats().recent_stalls == ()
    assert mw._in_flight == {}
    assert _lingering_middleware_threads() == []


@pytest.mark.asyncio
async def test_cancelled_request_cleans_up_in_flight_tracking() -> None:
    entered = asyncio.Event()

    async def slow_app(scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        entered.set()
        await asyncio.sleep(5.0)

    mw = AsyncVetASGIMiddleware(slow_app, threshold_ms=25.0, sample_interval_ms=5.0)
    task = asyncio.create_task(_run_http(mw, path="/cancel"))
    await entered.wait()
    assert len(mw._in_flight) == 1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert mw._in_flight == {}
    assert mw.stats().total_requests == 1
    assert _lingering_middleware_threads() == []
