"""Unit and end-to-end subprocess tests for the zero-dependency LSP server (`asyncvet lsp`)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


def _encode_lsp(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


def _read_lsp_from_pipe(stdout: Any) -> dict[str, Any]:
    headers: dict[str, str] = {}
    while True:
        line = stdout.readline()
        if not line:
            raise AssertionError("Unexpected EOF reading LSP header from server")
        if line in (b"\r\n", b"\n"):
            break
        key, _, val = line.decode("ascii").partition(":")
        headers[key.strip().lower()] = val.strip()
    length = int(headers["content-length"])
    raw = stdout.read(length)
    assert len(raw) == length
    return json.loads(raw.decode("utf-8"))


def _read_until_method(stdout: Any, method: str) -> dict[str, Any]:
    for _ in range(16):
        msg = _read_lsp_from_pipe(stdout)
        if msg.get("method") == method:
            return msg
    raise AssertionError(f"Did not receive notification {method!r}")


def _read_until_id(stdout: Any, req_id: int) -> dict[str, Any]:
    for _ in range(16):
        msg = _read_lsp_from_pipe(stdout)
        if msg.get("id") == req_id:
            return msg
    raise AssertionError(f"Did not receive response for id={req_id}")


def test_lsp_uri_conversions_and_framing_security() -> None:
    from asyncvet.lsp import (
        MAX_MESSAGE_BYTES,
        LspFramingError,
        path_to_uri,
        read_lsp_message,
        uri_to_path,
        write_lsp_message,
    )

    assert uri_to_path("https://example.com/a.py") is None
    assert uri_to_path("untitled:Untitled-1") is None

    posix_path = uri_to_path("file:///home/dev/project/app.py")
    assert posix_path is not None
    assert posix_path.as_posix().endswith("/home/dev/project/app.py")

    if sys.platform == "win32":
        win_path = uri_to_path("file:///c%3A/Users/dev%20user/app.py")
        assert win_path == Path("C:/Users/dev user/app.py")
        roundtrip = path_to_uri(win_path)
        assert uri_to_path(roundtrip) == win_path

    # Valid roundtrip framing (case-insensitive Content-Length)
    buf = io.BytesIO(b'content-length: 19\r\n\r\n{"jsonrpc":"2.0"}\n\n')
    msg = read_lsp_message(buf)
    assert msg == {"jsonrpc": "2.0"}

    out = io.BytesIO()
    write_lsp_message(out, {"jsonrpc": "2.0", "id": 1, "result": None})
    out.seek(0)
    assert read_lsp_message(out) == {"jsonrpc": "2.0", "id": 1, "result": None}

    # EOF cleanly returns None
    assert read_lsp_message(io.BytesIO(b"")) is None

    # Oversized Content-Length rejected without reading body
    huge = io.BytesIO(f"Content-Length: {MAX_MESSAGE_BYTES + 1}\r\n\r\n{{}}".encode("ascii"))
    with pytest.raises(LspFramingError, match="exceeds maximum"):
        read_lsp_message(huge)

    # Negative / malformed Content-Length rejected
    neg = io.BytesIO(b"Content-Length: -5\r\n\r\n")
    with pytest.raises(LspFramingError):
        read_lsp_message(neg)


def test_lsp_subprocess_lifecycle_didopen_didchange_didsave_and_error_recovery(
    tmp_path: Path,
) -> None:
    from asyncvet.lsp import path_to_uri

    helper = tmp_path / "helper.py"
    helper.write_text(
        "import time\n\ndef slow_work() -> None:\n    time.sleep(0.2)\n",
        encoding="utf-8",
    )
    api = tmp_path / "api.py"
    api_bad_text = (
        "import time\n"
        "from helper import slow_work\n\n"
        "async def handler() -> None:\n"
        "    slow_work()\n"
        "    time.sleep(0.1)\n"
    )
    api.write_text(api_bad_text, encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-m", "asyncvet", "lsp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    try:
        root_uri = path_to_uri(tmp_path)
        api_uri = path_to_uri(api)
        helper_uri = path_to_uri(helper)

        # 1. initialize
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"processId": None, "rootUri": root_uri, "capabilities": {}},
                }
            )
        )
        proc.stdin.flush()
        init_resp = _read_until_id(proc.stdout, 1)
        assert init_resp["result"]["serverInfo"]["name"] == "asyncvet"
        assert init_resp["result"]["capabilities"]["textDocumentSync"]["openClose"] is True

        # 2. initialized + didOpen -> AV001 + AV002 with relatedInformation
        proc.stdin.write(_encode_lsp({"jsonrpc": "2.0", "method": "initialized", "params": {}}))
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didOpen",
                    "params": {
                        "textDocument": {
                            "uri": api_uri,
                            "languageId": "python",
                            "version": 1,
                            "text": api_bad_text,
                        }
                    },
                }
            )
        )
        proc.stdin.flush()

        pub_open = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")
        assert pub_open["params"]["uri"] == api_uri
        diags_open = pub_open["params"]["diagnostics"]
        codes = {d["code"] for d in diags_open}
        assert codes == {"AV001", "AV002"}
        av002_diag = next(d for d in diags_open if d["code"] == "AV002")
        assert av002_diag["source"] == "asyncvet"
        assert av002_diag["range"]["start"]["line"] == 4  # 0-based line 5 -> 4
        assert av002_diag.get("relatedInformation")

        # 3. Malformed JSON mid-session returns -32700 and keeps server alive
        bad_json = b"{not-valid-json"
        proc.stdin.write(f"Content-Length: {len(bad_json)}\r\n\r\n".encode("ascii") + bad_json)
        proc.stdin.flush()
        parse_err = _read_lsp_from_pipe(proc.stdout)
        assert parse_err["error"]["code"] == -32700

        # 4. didChange fixes blocking calls in memory without modifying file on disk -> 0 diags
        clean_text = "async def handler() -> None:\n    return None\n"
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didChange",
                    "params": {
                        "textDocument": {"uri": api_uri, "version": 2},
                        "contentChanges": [{"text": clean_text}],
                    },
                }
            )
        )
        proc.stdin.flush()
        pub_change = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")
        assert pub_change["params"]["uri"] == api_uri
        assert pub_change["params"]["diagnostics"] == []
        assert api.read_text(encoding="utf-8") == api_bad_text  # Disk untouched by didChange

        # 5. Restore api (calls slow_work()), fix helper on disk, didSave -> api clears
        api_calls_helper = (
            "from helper import slow_work\n\nasync def handler() -> None:\n    slow_work()\n"
        )
        api.write_text(api_calls_helper, encoding="utf-8")
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didChange",
                    "params": {
                        "textDocument": {"uri": api_uri, "version": 3},
                        "contentChanges": [{"text": api_calls_helper}],
                    },
                }
            )
        )
        proc.stdin.flush()
        pub_restore = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")
        assert {d["code"] for d in pub_restore["params"]["diagnostics"]} == {"AV002"}

        helper.write_text("def slow_work() -> None:\n    return None\n", encoding="utf-8")
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didSave",
                    "params": {"textDocument": {"uri": helper_uri}},
                }
            )
        )
        proc.stdin.flush()

        seen_after_save: dict[str, list[Any]] = {}
        for _ in range(4):
            note = _read_lsp_from_pipe(proc.stdout)
            if note.get("method") == "textDocument/publishDiagnostics":
                seen_after_save[note["params"]["uri"]] = note["params"]["diagnostics"]
                if api_uri in seen_after_save:
                    break
        assert seen_after_save[api_uri] == []

        # 6. didClose + shutdown + exit -> clean exit 0
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didClose",
                    "params": {"textDocument": {"uri": api_uri}},
                }
            )
        )
        proc.stdin.write(
            _encode_lsp({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": None})
        )
        proc.stdin.flush()
        shut_resp = _read_until_id(proc.stdout, 2)
        assert shut_resp["result"] is None

        proc.stdin.write(_encode_lsp({"jsonrpc": "2.0", "method": "exit", "params": None}))
        proc.stdin.flush()
        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_lsp_exit_without_shutdown_returns_one() -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "asyncvet", "lsp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        proc.stdin.write(_encode_lsp({"jsonrpc": "2.0", "method": "exit", "params": None}))
        proc.stdin.flush()
        rc = proc.wait(timeout=10)
        assert rc == 1
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_lsp_incremental_large_workspace_didsave_reverse_graph_and_edge_cases(
    tmp_path: Path,
) -> None:
    import time

    from asyncvet.lsp import path_to_uri

    ws = tmp_path / "workspace"
    ws.mkdir()
    outside_py = tmp_path / "outside.py"
    outside_py.write_text("import time\nasync def f(): time.sleep(1)\n", encoding="utf-8")

    # Build 180-file workspace: api.py -> service.py -> db.py + 177 sibling modules
    db_py = ws / "db.py"
    svc_py = ws / "service.py"
    api_py = ws / "api.py"
    db_py.write_text(
        "import requests\n\ndef fetch_user() -> int:\n    return requests.get('https://x.invalid').status_code\n",
        encoding="utf-8",
    )
    svc_py.write_text(
        "from db import fetch_user\n\ndef load_profile() -> int:\n    return fetch_user()\n",
        encoding="utf-8",
    )
    api_bad = (
        "from service import load_profile\n\n"
        "async def endpoint() -> int:\n"
        "    return load_profile()\n"
    )
    api_py.write_text(api_bad, encoding="utf-8")
    for idx in range(177):
        (ws / f"mod_{idx:03d}.py").write_text(
            f"async def sibling_{idx}(x: int) -> int:\n    return x + {idx}\n",
            encoding="utf-8",
        )

    proc = subprocess.Popen(
        [sys.executable, "-m", "asyncvet", "lsp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    try:
        root_uri = path_to_uri(ws)
        api_uri = path_to_uri(api_py)
        db_uri = path_to_uri(db_py)

        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"processId": None, "rootUri": root_uri, "capabilities": {}},
                }
            )
        )
        proc.stdin.write(_encode_lsp({"jsonrpc": "2.0", "method": "initialized", "params": {}}))
        proc.stdin.flush()
        assert _read_until_id(proc.stdout, 1)["result"]["serverInfo"]["name"] == "asyncvet"

        # Verify persistent single-module incremental engine does not re-scan disk on didChange
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didOpen",
                    "params": {
                        "textDocument": {
                            "uri": api_uri,
                            "languageId": "python",
                            "version": 1,
                            "text": api_bad,
                        }
                    },
                }
            )
        )
        proc.stdin.flush()
        pub_open = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")
        assert [d["code"] for d in pub_open["params"]["diagnostics"]] == ["AV002"]

        # Ignore non-Python, non-file URIs, and out-of-workspace files cleanly without errors
        for ignored_uri, ignored_text in [
            ("untitled:Untitled-1", "import time"),
            ("git:/repo/mod.py", "import time"),
            (path_to_uri(ws / "README.md"), "# docs\n"),
            (path_to_uri(outside_py), "import time\nasync def f(): time.sleep(1)\n"),
        ]:
            proc.stdin.write(
                _encode_lsp(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didOpen",
                        "params": {
                            "textDocument": {
                                "uri": ignored_uri,
                                "languageId": "plaintext",
                                "version": 1,
                                "text": ignored_text,
                            }
                        },
                    }
                )
            )
            proc.stdin.write(
                _encode_lsp(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didClose",
                        "params": {"textDocument": {"uri": ignored_uri}},
                    }
                )
            )

        # Mid-keystroke SyntaxError followed immediately by rapid valid didChange (timed)
        t_change_start = time.perf_counter()
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didChange",
                    "params": {
                        "textDocument": {"uri": api_uri, "version": 2},
                        "contentChanges": [{"text": "async def endpoint(:\n    pass\n"}],
                    },
                }
            )
        )
        api_with_sleep = api_bad + "\nimport time\nasync def slow() -> None:\n    time.sleep(0.1)\n"
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didChange",
                    "params": {
                        "textDocument": {"uri": api_uri, "version": 3},
                        "contentChanges": [{"text": api_with_sleep}],
                    },
                }
            )
        )
        proc.stdin.flush()
        pub_valid = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")
        change_elapsed_s = time.perf_counter() - t_change_start
        assert change_elapsed_s < 5.0
        assert sorted(d["code"] for d in pub_valid["params"]["diagnostics"]) == ["AV001", "AV002"]

        # Restore api.py content, fix db.py and didSave -> api.py clears via reverse call graph!
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didChange",
                    "params": {
                        "textDocument": {"uri": api_uri, "version": 4},
                        "contentChanges": [{"text": api_bad}],
                    },
                }
            )
        )
        proc.stdin.flush()
        _ = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")

        db_clean = "def fetch_user() -> int:\n    return 42\n"
        db_py.write_text(db_clean, encoding="utf-8")
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didSave",
                    "params": {"textDocument": {"uri": db_uri}, "text": db_clean},
                }
            )
        )
        proc.stdin.flush()

        seen_uris: dict[str, list[Any]] = {}
        for _ in range(8):
            note = _read_lsp_from_pipe(proc.stdout)
            if note.get("method") == "textDocument/publishDiagnostics":
                seen_uris[note["params"]["uri"]] = note["params"]["diagnostics"]
                if api_uri in seen_uris:
                    break
        assert seen_uris[api_uri] == []

        # Re-introduce blocking call in db.py and didSave -> AV002 returns on api.py
        db_bad = (
            "import requests\n\ndef fetch_user() -> int:\n"
            "    return requests.get('https://x.invalid').status_code\n"
        )
        db_py.write_text(db_bad, encoding="utf-8")
        proc.stdin.write(
            _encode_lsp(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didSave",
                    "params": {"textDocument": {"uri": db_uri}, "text": db_bad},
                }
            )
        )
        proc.stdin.flush()

        seen_after_readd: dict[str, list[Any]] = {}
        for _ in range(8):
            note = _read_lsp_from_pipe(proc.stdout)
            if note.get("method") == "textDocument/publishDiagnostics":
                seen_after_readd[note["params"]["uri"]] = note["params"]["diagnostics"]
                if api_uri in seen_after_readd:
                    break
        assert [d["code"] for d in seen_after_readd[api_uri]] == ["AV002"]

        proc.stdin.write(
            _encode_lsp({"jsonrpc": "2.0", "id": 2, "method": "shutdown", "params": None})
        )
        proc.stdin.flush()
        assert _read_until_id(proc.stdout, 2)["result"] is None
        proc.stdin.write(_encode_lsp({"jsonrpc": "2.0", "method": "exit", "params": None}))
        proc.stdin.flush()
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_lsp_didchange_never_reparses_unrelated_modules_and_survives_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast
    import io

    from asyncvet.lsp import AsyncVetLspServer, path_to_uri

    ws = tmp_path / "ws"
    ws.mkdir()
    a_py = ws / "a.py"
    b_py = ws / "b.py"
    a_py.write_text("import time\nasync def fa() -> None:\n    time.sleep(0)\n", encoding="utf-8")
    b_py.write_text("def fb() -> int:\n    return 1\n", encoding="utf-8")
    for idx in range(25):
        (ws / f"m_{idx}.py").write_text(
            f"def fn_{idx}() -> int:\n    return {idx}\n", encoding="utf-8"
        )

    orig_parse = ast.parse
    parsed: list[str] = []

    def spy_parse(
        source: str, filename: str = "<unknown>", *args: object, **kwargs: object
    ) -> ast.AST:
        parsed.append(filename)
        return orig_parse(source, filename, *args, **kwargs)  # type: ignore[call-overload]

    in_buf = io.BytesIO()
    out_buf = io.BytesIO()
    srv = AsyncVetLspServer(in_stream=in_buf, out_stream=out_buf)

    srv._handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"rootUri": path_to_uri(ws)}}
    )
    srv._handle_message(
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": path_to_uri(a_py),
                    "languageId": "python",
                    "version": 1,
                    "text": a_py.read_text(encoding="utf-8"),
                }
            },
        }
    )

    monkeypatch.setattr(ast, "parse", spy_parse)
    srv._handle_message(
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": {"uri": path_to_uri(a_py), "version": 2},
                "contentChanges": [{"text": "async def fa() -> None:\n    return None\n"}],
            },
        }
    )
    assert len(parsed) == 1
    assert parsed[0].endswith("a.py")

    # SyntaxError mid-edit leaves existing workspace index intact
    parsed.clear()
    srv._handle_message(
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didChange",
            "params": {
                "textDocument": {"uri": path_to_uri(a_py), "version": 3},
                "contentChanges": [{"text": "async def fa(:\n"}],
            },
        }
    )
    assert srv._index is not None and len(srv._index.modules) == 27

    # Abrupt EOF in serve() exits cleanly without exception
    srv2 = AsyncVetLspServer(in_stream=io.BytesIO(b""), out_stream=io.BytesIO())
    assert srv2.serve() == 0


def test_lsp_hover_inlay_hint_execute_command_and_cancel_request(tmp_path: Path) -> None:
    from asyncvet.lsp import path_to_uri, read_lsp_message

    ws = tmp_path / "ide_ws"
    ws.mkdir()
    helpers = ws / "helpers.py"
    helpers.write_text(
        """
import time

def sync_step() -> None:
    time.sleep(0.1)

async def safe_async() -> int:
    return 1
""",
        encoding="utf-8",
    )
    app = ws / "app.py"
    app.write_text(
        """
import asyncio
from helpers import safe_async, sync_step

async def endpoint() -> None:
    sync_step()
    await asyncio.to_thread(sync_step)
    await safe_async()
""",
        encoding="utf-8",
    )
    outside = tmp_path / "outside.py"
    outside.write_text("async def x() -> None:\n    pass\n", encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, "-m", "asyncvet", "lsp"],
        cwd=str(ws),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(msg: dict[str, Any]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(_encode_lsp(msg))
        proc.stdin.flush()

    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"rootUri": path_to_uri(ws)},
            }
        )
        init_resp = read_lsp_message(proc.stdout)
        assert init_resp is not None
        caps = init_resp["result"]["capabilities"]
        assert caps["hoverProvider"] is True
        assert caps["inlayHintProvider"] is True
        assert caps["executeCommandProvider"]["commands"] == ["asyncvet.blockingGraph"]
        assert caps["codeActionProvider"] == {"codeActionKinds": ["quickfix"]}

        send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        send(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/didOpen",
                "params": {
                    "textDocument": {
                        "uri": path_to_uri(app),
                        "languageId": "python",
                        "version": 1,
                        "text": app.read_text(encoding="utf-8"),
                    }
                },
            }
        )
        diag_notif = _read_until_method(proc.stdout, "textDocument/publishDiagnostics")
        assert diag_notif["params"]["diagnostics"]

        # 1. Hover on transitive blocking line (`sync_step()` on 0-based line 5)
        send(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "textDocument/hover",
                "params": {
                    "textDocument": {"uri": path_to_uri(app)},
                    "position": {"line": 5, "character": 6},
                },
            }
        )
        hover_blk = _read_until_id(proc.stdout, 2)
        hover_md = hover_blk["result"]["contents"]["value"]
        assert "Transitively blocking" in hover_md or "Blocking" in hover_md
        assert "time.sleep" in hover_md

        # 2. Hover on safe async call (`await safe_async()` on 0-based line 7)
        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "textDocument/hover",
                "params": {
                    "textDocument": {"uri": path_to_uri(app)},
                    "position": {"line": 7, "character": 12},
                },
            }
        )
        hover_safe = _read_until_id(proc.stdout, 3)
        assert "Safe (non-blocking)" in hover_safe["result"]["contents"]["value"]

        # 3. Hover outside workspace returns null cleanly
        send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "textDocument/hover",
                "params": {
                    "textDocument": {"uri": path_to_uri(outside)},
                    "position": {"line": 0, "character": 5},
                },
            }
        )
        hover_out = _read_until_id(proc.stdout, 4)
        assert hover_out["result"] is None

        # 4. Inlay hints on app.py show AV002 chain + safe offload
        send(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "textDocument/inlayHint",
                "params": {
                    "textDocument": {"uri": path_to_uri(app)},
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 10, "character": 0},
                    },
                },
            }
        )
        hints_resp = _read_until_id(proc.stdout, 5)
        labels = [h["label"] for h in hints_resp["result"]]
        assert any("time.sleep" in lbl for lbl in labels), labels
        assert any("offloaded" in lbl for lbl in labels), labels

        # 5. workspace/executeCommand asyncvet.blockingGraph returns Mermaid graph
        send(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "workspace/executeCommand",
                "params": {
                    "command": "asyncvet.blockingGraph",
                    "arguments": [path_to_uri(app)],
                },
            }
        )
        cmd_resp = _read_until_id(proc.stdout, 6)
        assert "flowchart LR" in cmd_resp["result"]
        assert "time.sleep" in cmd_resp["result"]

        # 6. $/cancelRequest returns -32800 RequestCancelled cleanly
        send({"jsonrpc": "2.0", "method": "$/cancelRequest", "params": {"id": 99}})
        send(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "textDocument/hover",
                "params": {
                    "textDocument": {"uri": path_to_uri(app)},
                    "position": {"line": 5, "character": 6},
                },
            }
        )
        cancel_resp = _read_until_id(proc.stdout, 99)
        assert cancel_resp["error"]["code"] == -32800

        send({"jsonrpc": "2.0", "id": 7, "method": "shutdown", "params": {}})
        _read_until_id(proc.stdout, 7)
        send({"jsonrpc": "2.0", "method": "exit", "params": {}})
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def _lsp_session(
    root: Path,
    *,
    init_options: dict[str, Any] | None = None,
    prime_cache: bool = False,
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Run a full JSON-RPC session in-process and return responses by id plus notifications."""
    from asyncvet.analyzer import analyze_paths
    from asyncvet.config import AsyncVetConfig
    from asyncvet.lsp import AsyncVetLspServer, path_to_uri

    app = root / "app.py"
    app.write_text(
        "import requests\n\n"
        "def fetch_sync(url: str) -> str:\n"
        "    return requests.get(url, timeout=5).text\n\n"
        "async def endpoint(url: str) -> str:\n"
        "    return fetch_sync(url)\n",
        encoding="utf-8",
    )
    if prime_cache:
        analyze_paths([app], config=AsyncVetConfig(use_cache=True), root=root)
    uri = path_to_uri(app)
    messages: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "rootUri": path_to_uri(root),
                "initializationOptions": init_options or {},
            },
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
                    "text": app.read_text(),
                }
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/prepareCallHierarchy",
            "params": {
                "textDocument": {"uri": uri},
                "position": {"line": 2, "character": 0},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "callHierarchy/incomingCalls",
            "params": {"item": {"data": {"symbol": "app.fetch_sync"}}},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "callHierarchy/outgoingCalls",
            "params": {"item": {"data": {"symbol": "app.endpoint"}}},
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "textDocument/codeLens",
            "params": {"textDocument": {"uri": uri}},
        },
        {"jsonrpc": "2.0", "id": 6, "method": "shutdown"},
        {"jsonrpc": "2.0", "method": "exit"},
    ]
    inbound = io.BytesIO()
    for msg in messages:
        inbound.write(_encode_lsp(msg))
    inbound.seek(0)
    outbound = io.BytesIO()
    server = AsyncVetLspServer(in_stream=inbound, out_stream=outbound, err_stream=io.StringIO())
    assert server.serve() == 0

    outbound.seek(0)
    responses: dict[int, dict[str, Any]] = {}
    notifications: list[dict[str, Any]] = []
    while True:
        try:
            msg = _read_lsp_from_pipe(outbound)
        except Exception:
            break
        if msg.get("id") is not None:
            responses[int(msg["id"])] = msg
        else:
            notifications.append(msg)
    return responses, notifications


def test_lsp_call_hierarchy_code_description_and_code_lens(tmp_path: Path) -> None:
    responses, notifications = _lsp_session(tmp_path)

    caps = responses[1]["result"]["capabilities"]
    assert caps["callHierarchyProvider"] is True
    assert caps["codeActionProvider"] == {"codeActionKinds": ["quickfix"]}

    published = [n for n in notifications if n.get("method") == "textDocument/publishDiagnostics"]
    assert published
    diags = published[-1]["params"]["diagnostics"]
    av_codes = {d["code"] for d in diags}
    assert "AV002" in av_codes
    for diag in diags:
        assert diag["codeDescription"]["href"].endswith(f"/docs/rules/{diag['code']}.md")
        assert diag["codeDescription"]["href"].startswith("https://github.com/Ammmae0x/asyncvet")

    prepared = responses[2]["result"]
    assert prepared
    item = prepared[0]
    assert item["name"] == "fetch_sync"
    assert item["data"]["symbol"] == "app.fetch_sync"

    incoming = responses[3]["result"]
    assert [entry["name"] for entry in incoming] == ["endpoint"]
    assert incoming[0]["fromRanges"]
    assert incoming[0]["fromRanges"][0]["start"]["line"] == 6

    outgoing = responses[4]["result"]
    assert [entry["name"] for entry in outgoing] == ["fetch_sync"]

    assert responses[5]["result"] == []


def test_lsp_code_lens_opt_in_via_initialization_options(tmp_path: Path) -> None:
    responses, _ = _lsp_session(tmp_path, init_options={"codeLens": {"enabled": True}})
    lenses = responses[5]["result"]
    assert lenses
    assert lenses[0]["command"]["command"] == "asyncvet.showBlockingGraph"
    assert "blocking" in lenses[0]["command"]["title"]
    assert lenses[0]["range"]["start"]["line"] == 5


def test_lsp_call_hierarchy_works_with_warm_disk_cache(tmp_path: Path) -> None:
    responses, _ = _lsp_session(tmp_path, prime_cache=True)
    prepared = responses[2]["result"]
    assert prepared
    assert prepared[0]["name"] == "fetch_sync"
    incoming = responses[3]["result"]
    assert [entry["name"] for entry in incoming] == ["endpoint"]


def test_lsp_document_symbol_workspace_symbol_and_unnecessary_tag(tmp_path: Path) -> None:
    from asyncvet.lsp import AsyncVetLspServer, path_to_uri

    svc = tmp_path / "service.py"
    svc.write_text(
        "import time\n\n"
        "class Worker:\n"
        "    async def run(self) -> None:\n"
        "        fetch_sync()\n\n"
        "def fetch_sync() -> None:\n"
        "    time.sleep(0.1)\n\n"
        "async def clean_entry() -> None:\n"
        "    x = 1  # asyncvet: ignore[AV999] -- stale ignore\n",
        encoding="utf-8",
    )
    uri = path_to_uri(svc)
    text = svc.read_text(encoding="utf-8")
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "rootUri": path_to_uri(tmp_path),
                "initializationOptions": {"warnUnusedIgnores": True},
            },
        },
        {"jsonrpc": "2.0", "method": "initialized", "params": {}},
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {"uri": uri, "languageId": "python", "version": 1, "text": text}
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/documentSymbol",
            "params": {"textDocument": {"uri": uri}},
        },
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "workspace/symbol",
            "params": {"query": "Worker"},
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "workspace/symbol",
            "params": {"query": "fetch"},
        },
        {"jsonrpc": "2.0", "id": 5, "method": "shutdown"},
        {"jsonrpc": "2.0", "method": "exit"},
    ]
    inbound = io.BytesIO()
    for msg in messages:
        inbound.write(_encode_lsp(msg))
    inbound.seek(0)
    outbound = io.BytesIO()
    server = AsyncVetLspServer(in_stream=inbound, out_stream=outbound, err_stream=io.StringIO())
    assert server.serve() == 0

    outbound.seek(0)
    responses: dict[int, dict[str, Any]] = {}
    notifications: list[dict[str, Any]] = []
    while True:
        try:
            msg = _read_lsp_from_pipe(outbound)
        except Exception:
            break
        if msg.get("id") is not None:
            responses[int(msg["id"])] = msg
        else:
            notifications.append(msg)

    caps = responses[1]["result"]["capabilities"]
    assert caps["documentSymbolProvider"] is True
    assert caps["workspaceSymbolProvider"] is True
    assert caps["codeActionProvider"] == {"codeActionKinds": ["quickfix"]}

    # Unnecessary tag [1] on unused-ignore diagnostic when warnUnusedIgnores=True
    published = [n for n in notifications if n.get("method") == "textDocument/publishDiagnostics"]
    assert published
    diags = published[-1]["params"]["diagnostics"]
    unused_diags = [d for d in diags if d.get("code") == "unused-ignore"]
    assert len(unused_diags) == 1
    assert unused_diags[0].get("tags") == [1]

    # Hierarchical documentSymbol outline
    doc_syms = responses[2]["result"]
    assert [s["name"] for s in doc_syms] == ["Worker", "fetch_sync", "clean_entry"]
    worker_sym = doc_syms[0]
    assert worker_sym["kind"] == 5  # Class
    assert len(worker_sym["children"]) == 1
    run_sym = worker_sym["children"][0]
    assert run_sym["name"] == "run"
    assert run_sym["kind"] == 6  # Method
    assert "[async" in run_sym["detail"]
    assert "blocking" in run_sym["detail"]

    fetch_sym = doc_syms[1]
    assert fetch_sym["kind"] == 12  # Function
    assert "[sync" in fetch_sym["detail"]

    clean_sym = doc_syms[2]
    assert clean_sym["detail"] == "[async]"

    # workspace/symbol finds classes and functions across ProjectIndex
    worker_hits = responses[3]["result"]
    assert any(hit["name"] == "Worker" and hit["kind"] == 5 for hit in worker_hits)
    fetch_hits = responses[4]["result"]
    assert any(hit["name"] == "fetch_sync" and hit["kind"] == 12 for hit in fetch_hits)


def test_lsp_code_action_quickfixes_insert_merge_and_bounds(tmp_path: Path) -> None:
    from asyncvet.config import parse_inline_suppressions
    from asyncvet.lsp import AsyncVetLspServer, path_to_uri

    app = tmp_path / "handlers.py"
    source = (
        "import asyncio\n"
        "import time\n\n"
        "async def bad() -> None:\n"
        "    time.sleep(0.1)\n"
        "    asyncio.create_task(bad())  # asyncvet: ignore[AV001] -- keep reason\n"
    )
    app.write_text(source, encoding="utf-8")
    outside = tmp_path.parent / "outside.py"
    uri = path_to_uri(app)
    outside_uri = path_to_uri(outside)

    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"rootUri": path_to_uri(tmp_path)},
        },
        {"jsonrpc": "2.0", "method": "initialized", "params": {}},
        {
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {"uri": uri, "languageId": "python", "version": 1, "text": source}
            },
        },
        # Fresh suppression quickfix (via server-tracked diagnostics when context.diagnostics=[])
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": {"uri": uri},
                "range": {
                    "start": {"line": 4, "character": 0},
                    "end": {"line": 4, "character": 20},
                },
                "context": {"diagnostics": []},
            },
        },
        # Merging AV005 into existing bracketed ignore directive preserving reason
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": {"uri": uri},
                "range": {
                    "start": {"line": 5, "character": 0},
                    "end": {"line": 5, "character": 60},
                },
                "context": {
                    "diagnostics": [
                        {
                            "code": "AV005",
                            "range": {
                                "start": {"line": 5, "character": 4},
                                "end": {"line": 5, "character": 30},
                            },
                            "message": "dangling",
                        }
                    ]
                },
            },
        },
        # Outside workspace returns []
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": {"uri": outside_uri},
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 0, "character": 0},
                },
                "context": {
                    "diagnostics": [
                        {
                            "code": "AV001",
                            "range": {
                                "start": {"line": 0, "character": 0},
                                "end": {"line": 0, "character": 1},
                            },
                        }
                    ]
                },
            },
        },
        {"jsonrpc": "2.0", "id": 5, "method": "shutdown"},
        {"jsonrpc": "2.0", "method": "exit"},
    ]

    inbound = io.BytesIO()
    for msg in messages:
        inbound.write(_encode_lsp(msg))
    inbound.seek(0)
    outbound = io.BytesIO()
    server = AsyncVetLspServer(in_stream=inbound, out_stream=outbound, err_stream=io.StringIO())
    assert server.serve() == 0

    outbound.seek(0)
    responses: dict[int, dict[str, Any]] = {}
    while True:
        try:
            msg = _read_lsp_from_pipe(outbound)
        except Exception:
            break
        if msg.get("id") is not None:
            responses[int(msg["id"])] = msg

    # 1. Insert new suppression on line 4 (`time.sleep(0.1)`)
    fresh_actions = responses[2]["result"]
    assert len(fresh_actions) == 1
    assert fresh_actions[0]["kind"] == "quickfix"
    assert "AV001" in fresh_actions[0]["title"]
    edit1 = fresh_actions[0]["edit"]["changes"][uri][0]
    line4 = source.splitlines()[4]
    c1 = edit1["range"]["start"]["character"]
    updated_line4 = line4[:c1] + edit1["newText"] + line4[c1:]
    assert updated_line4 == "    time.sleep(0.1)  # asyncvet: ignore[AV001]"

    # 2. Merge AV005 into existing bracketed ignore directive while preserving reason
    merge_actions = responses[3]["result"]
    assert len(merge_actions) == 1
    edit2 = merge_actions[0]["edit"]["changes"][uri][0]
    line5 = source.splitlines()[5]
    c2 = edit2["range"]["start"]["character"]
    updated_line5 = line5[:c2] + edit2["newText"] + line5[c2:]
    assert "# asyncvet: ignore[AV001, AV005] -- keep reason" in updated_line5
    sup = parse_inline_suppressions(updated_line5)
    assert sup.is_suppressed(1, "AV001")
    assert sup.is_suppressed(1, "AV005")

    # 3. Outside workspace returns empty list
    assert responses[4]["result"] == []


@pytest.mark.parametrize(
    "body", [b"[" * 10000 + b"0" + b"]" * 10000, b"1" * 10000], ids=["nested", "integer"]
)
def test_lsp_decoder_failure_does_not_consume_next_message(body: bytes) -> None:
    from asyncvet.lsp import AsyncVetLspServer, LspParseError, read_lsp_message

    next_message = {"jsonrpc": "2.0", "id": 42, "method": "shutdown"}
    framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    stream = io.BytesIO(framed + _encode_lsp(next_message))
    with pytest.raises(LspParseError):
        read_lsp_message(stream)
    assert read_lsp_message(stream) == next_message

    shutdown = _encode_lsp(next_message)
    exit_msg = _encode_lsp({"jsonrpc": "2.0", "method": "exit"})
    output = io.BytesIO()
    server = AsyncVetLspServer(
        in_stream=io.BytesIO(framed + shutdown + exit_msg), out_stream=output
    )
    assert server.serve() == 0
    output.seek(0)
    error = read_lsp_message(output)
    assert error is not None and error["error"]["code"] == -32700
    response = read_lsp_message(output)
    assert response is not None and response["id"] == 42 and response["result"] is None
