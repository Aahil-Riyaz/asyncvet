"""Adversarial regression tests for Wave 1 subsystems (cfg, profiler, lsp, trace runner)."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from asyncvet.cfg import all_paths_terminate, build_cfg, reachable_blocks, solve_forward_dataflow
from asyncvet.lsp import (
    AsyncVetLspServer,
    _utf8_col_to_utf16,
    read_lsp_message,
    write_lsp_message,
)
from asyncvet.profiler import EventLoopTracer


def _frame(msg: dict[str, Any]) -> bytes:
    buf = BytesIO()
    write_lsp_message(buf, msg)
    return buf.getvalue()


def _decode_frames(raw: bytes) -> list[dict[str, Any]]:
    stream = BytesIO(raw)
    out: list[dict[str, Any]] = []
    while True:
        msg = read_lsp_message(stream)
        if msg is None:
            break
        out.append(msg)
    return out


def test_cfg_1200_elif_branches_no_recursion_error() -> None:
    lines = ["async def huge_dispatch(x: int) -> int:", "    if x == 0:", "        return 0"]
    for i in range(1, 1200):
        lines.append(f"    elif x == {i}:")
        lines.append(f"        return {i}")
    lines.extend(["    else:", "        return -1"])
    mod = ast.parse("\n".join(lines))
    fn_node = mod.body[0]
    assert isinstance(fn_node, ast.AsyncFunctionDef)

    cfg = build_cfg(fn_node)
    reach = reachable_blocks(cfg)
    assert cfg.exit_id in reach
    assert all_paths_terminate(cfg)
    in_s, _ = solve_forward_dataflow(
        cfg,
        initial=0,
        meet=lambda vals: max(vals, default=0),
        transfer=lambda _bid, st: st + 1,
    )
    assert in_s[cfg.exit_id] >= 1


def test_cfg_try_finally_unwinds_on_return_break_and_match_guards() -> None:
    src = """
async def f(items, flag: bool) -> int:
    for item in items:
        try:
            if flag:
                return 1
            if item == 0:
                break
        finally:
            cleanup()
    match items:
        case [x] if x > 0:
            pass
    return 0
"""
    mod = ast.parse(src)
    fn_node = mod.body[0]
    assert isinstance(fn_node, ast.AsyncFunctionDef)
    cfg = build_cfg(fn_node)
    reach = reachable_blocks(cfg)

    finally_bids = [
        bid for bid, blk in cfg.blocks.items() if any(k == "finally_enter" for k, _ in blk.events)
    ]
    assert len(finally_bids) == 1
    fin_bid = finally_bids[0]

    # Blocks containing Return or Break inside `try` must flow through `finally_enter` before exit.
    ret_bids = [
        bid
        for bid, blk in cfg.blocks.items()
        if any(isinstance(st, ast.Return) and st.lineno == 6 for st in blk.stmts)
    ]
    assert ret_bids
    assert cfg.exit_id not in cfg.blocks[ret_bids[0]].succs
    assert fin_bid in reachable_blocks(cfg, ret_bids[0])

    # Guarded wildcard/sequence match case is not exhaustive: must still reach match_join.
    join_bids = [bid for bid, blk in cfg.blocks.items() if blk.label == "match_join"]
    assert join_bids and join_bids[0] in reach
    assert cfg.exit_id in reach


def test_cfg_empty_and_docstring_only_functions() -> None:
    mod = ast.parse("async def empty():\n    '''doc'''\n    pass\n")
    fn_node = mod.body[0]
    assert isinstance(fn_node, ast.AsyncFunctionDef)
    cfg = build_cfg(fn_node)
    assert cfg.exit_id in reachable_blocks(cfg)
    assert all_paths_terminate(cfg)


def test_profiler_sequential_runs_monotonic_offsets_and_idempotent_stop() -> None:
    tracer = EventLoopTracer(threshold_ms=20.0, sample_interval_ms=5.0)
    # Stopping before starting must be safe and idempotent.
    early = tracer.stop()
    assert early.stalls == ()

    async def stall_step(dur: float) -> None:
        time.sleep(dur)  # asyncvet: ignore[AV001]
        await asyncio.sleep(0)

    loop1 = asyncio.new_event_loop()
    try:
        tracer.start(loop1, reset=True)
        loop1.run_until_complete(stall_step(0.05))
        r1 = tracer.stop()
    finally:
        loop1.close()

    time.sleep(0.04)

    loop2 = asyncio.new_event_loop()
    try:
        tracer.start(loop2, reset=False)
        loop2.run_until_complete(stall_step(0.05))
        r2 = tracer.stop()
        # Calling stop() twice without re-starting must not corrupt report or block.
        r2_again = tracer.stop()
    finally:
        loop2.close()

    assert len(r1.stalls) >= 1
    assert len(r2.stalls) >= 2
    assert r2_again == r2
    offsets = [s.start_offset_ms for s in r2.stalls]
    assert offsets == sorted(offsets)
    assert r2.stalls[-1].start_offset_ms >= r1.stalls[0].duration_ms + 30.0


def test_trace_runner_preserves_exit_code_argv_syspath_unicode_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate a non-UTF-8 host code page. The captured child streams must
    # explicitly use the same encoding as subprocess' strict decoder.
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    child_env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    space_dir = tmp_path / "my dir café"
    space_dir.mkdir(parents=True)
    helper = space_dir / "local_mod_xyz.py"
    helper.write_text("VALUE = 42\n", encoding="utf-8")
    script = space_dir / "app script.py"
    script.write_text(
        "import asyncio, sys, time, local_mod_xyz\n"
        "assert __name__ == '__main__', __name__\n"
        "assert local_mod_xyz.VALUE == 42\n"
        "assert sys.argv[1:] == ['--token', 'ok'], sys.argv\n"
        "async def run():\n"
        "    time.sleep(0.04)\n"
        "    await asyncio.sleep(0)\n"
        "asyncio.run(run())\n"
        "sys.exit(7)\n",
        encoding="utf-8",
    )
    trace_json = tmp_path / "out trace.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "asyncvet",
            "trace",
            "--threshold-ms",
            "15",
            "--sample-interval-ms",
            "5",
            "--trace-out",
            str(trace_json),
            "--json",
            "--",
            str(script),
            "--token",
            "ok",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=child_env,
        check=False,
    )
    assert proc.returncode == 7, proc.stderr
    report = json.loads(proc.stdout)
    assert len(report["stalls"]) >= 1
    assert trace_json.is_file()

    # Uncaught exception must still flush report JSON and exit non-zero.
    boom = space_dir / "boom.py"
    boom.write_text(
        "import asyncio, time\n"
        "async def run():\n"
        "    time.sleep(0.04)\n"
        "    await asyncio.sleep(0)\n"
        "asyncio.run(run())\n"
        "raise RuntimeError('kaboom')\n",
        encoding="utf-8",
    )
    boom_trace = tmp_path / "boom.json"
    proc_boom = subprocess.run(
        [
            sys.executable,
            "-m",
            "asyncvet",
            "trace",
            "--threshold-ms",
            "15",
            "--sample-interval-ms",
            "5",
            "--trace-out",
            str(boom_trace),
            "--json",
            "--",
            str(boom),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=child_env,
        check=False,
    )
    assert proc_boom.returncode != 0
    assert "my dir café" in proc_boom.stderr
    assert "RuntimeError: kaboom" in proc_boom.stderr
    assert "stalls" in json.loads(proc_boom.stdout)
    assert boom_trace.is_file()
    boom_data = json.loads(boom_trace.read_text(encoding="utf-8"))
    assert "traceEvents" in boom_data


def test_lsp_utf16_positions_hover_inlay_cancel_and_shrink_safety(tmp_path: Path) -> None:
    app = tmp_path / "uni.py"
    # `'🚀'` is 4 UTF-8 bytes and 2 UTF-16 code units; `'é'` is 2 UTF-8 bytes and 1 UTF-16 unit.
    src = (
        "import asyncio, time\n"
        "def sync_helper() -> None:\n"
        "    pass\n"
        "async def run() -> None:\n"
        "    msg = '🚀 café'; time.sleep(0.1)\n"
        "    pre = '🚀'; await asyncio.to_thread(sync_helper)\n"
    )
    app.write_text(src, encoding="utf-8")

    # Direct conversion check on line 4: "    msg = '🚀 café'; time.sleep(0.1)"
    line4 = src.splitlines()[4]
    sleep_char_idx = line4.index("time.sleep")
    sleep_utf8_col = len(line4[:sleep_char_idx].encode("utf-8")) + 1
    expected_utf16 = len(line4[:sleep_char_idx].encode("utf-16-le")) // 2
    assert _utf8_col_to_utf16(line4, sleep_utf8_col) == expected_utf16

    uri = app.resolve().as_uri()
    out_buf = BytesIO()
    in_msgs = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"rootUri": tmp_path.resolve().as_uri(), "capabilities": {}},
        },
        {"jsonrpc": "2.0", "method": "initialized", "params": {}},
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "languageId": "python",
                    "version": 1,
                    "text": src,
                }
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/hover",
            "params": {
                "textDocument": {"uri": uri},
                "position": {"line": 4, "character": expected_utf16 + 2},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": {"uri": uri},
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 6, "character": 0},
                },
            },
        },
    ]
    # Flood 300 $/cancelRequest notifications and cancel id 4.
    for cid in range(1000, 1299):
        in_msgs.append({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": cid}})
    in_msgs.extend(
        [
            {"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": 4}},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "textDocument/hover",
                "params": {"textDocument": {"uri": uri}, "position": {"line": 4, "character": 0}},
            },
            # Rapid shrink to invalid syntax + out-of-range hover must not crash.
            {
                "jsonrpc": "2.0",
                "method": "textDocument/didChange",
                "params": {
                    "textDocument": {"uri": uri, "version": 2},
                    "contentChanges": [{"text": "def broken(:\n"}],
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "textDocument/hover",
                "params": {
                    "textDocument": {"uri": uri},
                    "position": {"line": 500, "character": 99},
                },
            },
            {"jsonrpc": "2.0", "id": 6, "method": "shutdown", "params": {}},
            {"jsonrpc": "2.0", "method": "exit", "params": {}},
        ]
    )
    server = AsyncVetLspServer(
        in_stream=BytesIO(b"".join(_frame(m) for m in in_msgs)), out_stream=out_buf
    )
    assert server.serve() == 0
    assert len(server._cancelled_ids) <= 256

    msgs = _decode_frames(out_buf.getvalue())
    pub = next(m for m in msgs if m.get("method") == "textDocument/publishDiagnostics")
    av001 = next(d for d in pub["params"]["diagnostics"] if d["code"] == "AV001")
    assert av001["range"]["start"]["character"] == expected_utf16

    by_id = {m["id"]: m for m in msgs if "id" in m}
    hover_res = by_id[2]["result"]
    assert hover_res is not None and "time.sleep" in hover_res["contents"]["value"]

    inlay_res = by_id[3]["result"]
    line5_utf16_len = len(src.splitlines()[5].encode("utf-16-le")) // 2
    assert len(inlay_res) == 1
    assert inlay_res[0]["position"]["character"] <= line5_utf16_len
    assert by_id[4]["error"]["code"] == -32800
    assert by_id[5]["result"] is None
