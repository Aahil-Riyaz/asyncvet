"""Zero-dependency Language Server Protocol (LSP) server over JSON-RPC 2.0 stdio."""

from __future__ import annotations

import ast
import io
import json
import os
import re
import sys
import tokenize
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO

from asyncvet import __version__
from asyncvet.analyzer import analyze_index
from asyncvet.callgraph import (
    compute_impacted_scope,
    is_nested_loop_call,
    resolve_blocking_signature,
    resolve_project_callees,
)
from asyncvet.config import _ASYNCVET_IGNORE_RE, AsyncVetConfig, ConfigError, load_config
from asyncvet.graph import CallGraphData, build_blocking_graph, render_graph_mermaid
from asyncvet.indexer import (
    CallSite,
    FunctionInfo,
    ProjectIndex,
    discover_python_files,
    index_project,
    save_module_to_cache,
    update_module_in_index,
)
from asyncvet.models import Category, Diagnostic, Severity
from asyncvet.rules import RULE_MAP
from asyncvet.signatures import OFFLOAD_CALLABLES, OFFLOAD_METHOD_NAMES

MAX_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MiB hard cap per JSON-RPC frame
MAX_HEADER_LINES = 64
MAX_HEADER_LINE_BYTES = 8192
_MAX_CANCELLED_IDS = 256
_QUICKFIX_RULE_RE = re.compile(r"^[A-Z]{2,10}\d{3,4}$", re.IGNORECASE)


def _utf8_byte_offset_to_utf16(line_text: str, utf8_byte_offset: int) -> int:
    if utf8_byte_offset <= 0:
        return 0
    if line_text.isascii():
        return min(utf8_byte_offset, len(line_text))
    raw = line_text.encode("utf-8")
    prefix = raw[:utf8_byte_offset].decode("utf-8", errors="ignore")
    return len(prefix.encode("utf-16-le")) // 2


def _utf8_col_to_utf16(line_text: str, utf8_col_1based: int) -> int:
    """Convert a 1-based UTF-8 byte column (AST `col_offset + 1`) to a 0-based UTF-16 char."""
    return _utf8_byte_offset_to_utf16(line_text, max(utf8_col_1based - 1, 0))


def _utf16_col_to_utf8_col(line_text: str, utf16_col: int) -> int:
    """Convert a 0-based UTF-16 LSP character offset to a 1-based UTF-8 byte column."""
    if utf16_col <= 0:
        return 1
    if line_text.isascii():
        return utf16_col + 1
    u16 = line_text.encode("utf-16-le")
    prefix = u16[: utf16_col * 2].decode("utf-16-le", errors="ignore")
    return len(prefix.encode("utf-8")) + 1


def _line_for_path(
    file_path: Path,
    line_no: int,
    lines_by_path: dict[Path, tuple[str, ...]] | None,
) -> str | None:
    if lines_by_path is None or line_no <= 0:
        return None
    lines = lines_by_path.get(file_path.resolve())
    if lines is not None and line_no <= len(lines):
        return lines[line_no - 1]
    return None


class LspFramingError(ValueError):
    """Raised when incoming LSP Content-Length framing is malformed or oversized."""


class LspParseError(ValueError):
    """Raised when an LSP frame payload is invalid UTF-8 or invalid JSON."""


def path_to_uri(path: Path) -> str:
    """Convert a filesystem path into a canonical `file://` URI."""
    resolved = path.resolve()
    return resolved.as_uri()


def uri_to_path(uri: str) -> Path | None:
    """Convert a `file://` URI into a resolved `Path`, or return `None` for other schemes."""
    try:
        parsed = urllib.parse.urlsplit(uri)
    except ValueError:
        return None
    if parsed.scheme.lower() != "file":
        return None

    unquoted_path = urllib.parse.unquote(parsed.path)
    if os.name == "nt":
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            unc_tail = unquoted_path.replace("/", "\\")
            unc = f"\\\\{parsed.netloc}{unc_tail}"
            return Path(unc)
        # Strip leading slash before Windows drive letter (e.g. `/C:/repo/a.py` -> `C:/repo/a.py`).
        if len(unquoted_path) >= 3 and unquoted_path[0] == "/" and unquoted_path[2] == ":":
            drive = unquoted_path[1].upper()
            unquoted_path = f"{drive}{unquoted_path[2:]}"
            return Path(unquoted_path)
    local_path = urllib.request.url2pathname(unquoted_path)
    return Path(local_path)


def read_lsp_message(stream: BinaryIO) -> dict[str, Any] | None:
    """Read one JSON-RPC message framed with `Content-Length` headers, or `None` on EOF."""
    headers: dict[str, str] = {}
    line_count = 0

    while True:
        raw_line = stream.readline(MAX_HEADER_LINE_BYTES + 1)
        if not raw_line:
            if not headers:
                return None
            raise LspFramingError("Unexpected EOF while reading LSP headers")
        if len(raw_line) > MAX_HEADER_LINE_BYTES:
            raise LspFramingError("LSP header line exceeds maximum allowed length")

        line_count += 1
        if line_count > MAX_HEADER_LINES:
            raise LspFramingError("Too many LSP header lines")

        if raw_line in (b"\r\n", b"\n"):
            break

        try:
            decoded_line = raw_line.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise LspFramingError(f"Non-ASCII LSP header line: {exc}") from exc

        if ":" not in decoded_line:
            raise LspFramingError(f"Malformed LSP header line: {decoded_line!r}")
        key, _, value = decoded_line.partition(":")
        headers[key.strip().lower()] = value.strip()

    if "content-length" not in headers:
        raise LspFramingError("Missing Content-Length header")

    try:
        content_length = int(headers["content-length"])
    except ValueError as exc:
        raise LspFramingError(f"Invalid Content-Length: {headers['content-length']!r}") from exc

    if content_length < 0:
        raise LspFramingError(f"Negative Content-Length: {content_length}")
    if content_length > MAX_MESSAGE_BYTES:
        raise LspFramingError(
            f"Content-Length {content_length} exceeds maximum {MAX_MESSAGE_BYTES} bytes"
        )

    body = bytearray()
    remaining = content_length
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise LspFramingError("Unexpected EOF while reading LSP message body")
        body.extend(chunk)
        remaining -= len(chunk)

    try:
        text = bytes(body).decode("utf-8")
        payload = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise LspParseError(f"Invalid JSON-RPC payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise LspParseError("JSON-RPC payload must be a JSON object")
    return payload


def write_lsp_message(stream: BinaryIO, payload: dict[str, Any]) -> None:
    """Write one JSON-RPC message using UTF-8 encoding and `Content-Length` framing."""
    encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
    stream.write(header)
    stream.write(encoded)
    stream.flush()


def _lsp_severity(severity: Severity) -> int:
    if severity is Severity.ERROR:
        return 1
    if severity is Severity.WARNING:
        return 2
    return 3


def diagnostic_to_lsp(
    diag: Diagnostic,
    *,
    lines_by_path: dict[Path, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Convert an `asyncvet` `Diagnostic` to an LSP `Diagnostic` object (UTF-16 positions)."""
    start_line_no = max(diag.location.line, 1)
    start_line = start_line_no - 1
    start_line_text = _line_for_path(diag.location.file, start_line_no, lines_by_path)
    start_byte = max(diag.location.col - 1, 0)
    start_char = (
        _utf8_byte_offset_to_utf16(start_line_text, start_byte)
        if start_line_text is not None
        else start_byte
    )

    end_line_no = max(diag.location.end_line or start_line_no, start_line_no)
    end_line = end_line_no - 1
    end_line_text = _line_for_path(diag.location.file, end_line_no, lines_by_path)
    if diag.location.end_col is not None:
        end_byte = max(diag.location.end_col, 0)
        end_char = (
            _utf8_byte_offset_to_utf16(end_line_text, end_byte)
            if end_line_text is not None
            else end_byte
        )
        if end_line == start_line:
            end_char = max(end_char, start_char + 1)
    else:
        end_char = start_char + 1 if end_line == start_line else 0

    message = f"{diag.message}\nhelp: {diag.suggestion}" if diag.suggestion else diag.message
    payload: dict[str, Any] = {
        "range": {
            "start": {"line": start_line, "character": start_char},
            "end": {"line": end_line, "character": end_char},
        },
        "severity": _lsp_severity(diag.severity),
        "code": diag.rule_id,
        "source": "asyncvet",
        "message": message,
    }
    if diag.rule_id in RULE_MAP:
        payload["codeDescription"] = {
            "href": (f"https://github.com/Ammmae0x/asyncvet/blob/main/docs/rules/{diag.rule_id}.md")
        }
    if diag.call_chain:
        related: list[dict[str, Any]] = []
        for hop in diag.call_chain:
            h_line_no = max(hop.location.line, 1)
            h_line = h_line_no - 1
            h_text = _line_for_path(hop.location.file, h_line_no, lines_by_path)
            h_start_byte = max(hop.location.col - 1, 0)
            h_col = (
                _utf8_byte_offset_to_utf16(h_text, h_start_byte)
                if h_text is not None
                else h_start_byte
            )
            if hop.location.end_col is not None:
                h_end_byte = max(hop.location.end_col, 0)
                h_end_raw = (
                    _utf8_byte_offset_to_utf16(h_text, h_end_byte)
                    if h_text is not None
                    else h_end_byte
                )
                h_end_col = max(h_end_raw, h_col + 1)
            else:
                h_end_col = h_col + 1
            related.append(
                {
                    "location": {
                        "uri": path_to_uri(hop.location.file),
                        "range": {
                            "start": {"line": h_line, "character": h_col},
                            "end": {"line": h_line, "character": h_end_col},
                        },
                    },
                    "message": f"[{hop.kind}] {hop.symbol}: {hop.expression}",
                }
            )
        payload["relatedInformation"] = related
    if diag.rule_id == "unused-ignore":
        payload["tags"] = [1]  # LSP DiagnosticTag.Unnecessary
    return payload


class AsyncVetLspServer:
    """Minimal read-only LSP server publishing asyncvet static diagnostics over stdio."""

    def __init__(
        self,
        *,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
        err_stream: Any = None,
        config_path: Path | None = None,
        debug: bool = False,
    ) -> None:
        self._in = in_stream if in_stream is not None else sys.stdin.buffer
        self._out = out_stream if out_stream is not None else sys.stdout.buffer
        self._err = err_stream if err_stream is not None else sys.stderr
        self._config_path = config_path
        self._debug = debug

        self._root: Path = Path.cwd().resolve()
        self._config: AsyncVetConfig = AsyncVetConfig()
        self._index: ProjectIndex | None = None
        self._open_buffers: dict[Path, str] = {}
        self._published_uris: set[str] = set()
        self._raw_diags_by_uri: dict[str, list[Diagnostic]] = {}
        self._cancelled_ids: deque[Any] = deque(maxlen=_MAX_CANCELLED_IDS)
        self._inlay_offloaded = True
        self._code_lens_enabled = False
        self._warn_unused_ignores = False
        self._shutdown_requested = False
        self._should_exit = False
        self._exit_code = 0

    def _log(self, msg: str) -> None:
        if self._debug:
            self._err.write(f"[asyncvet-lsp] {msg}\n")
            self._err.flush()

    def _send(self, payload: dict[str, Any]) -> None:
        try:
            write_lsp_message(self._out, payload)
        except (BrokenPipeError, OSError):
            self._should_exit = True

    def _send_response(self, req_id: Any, result: Any) -> None:
        self._send({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _send_error(self, req_id: Any, code: int, message: str) -> None:
        self._send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})

    def _publish(self, uri: str, diagnostics: list[dict[str, Any]]) -> None:
        self._send(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "diagnostics": diagnostics},
            }
        )
        if diagnostics:
            self._published_uris.add(uri)
        else:
            self._published_uris.discard(uri)

    def _load_workspace_config(self) -> None:
        try:
            self._config = load_config(self._root, self._config_path)
        except ConfigError as exc:
            self._log(f"config fallback to defaults: {exc}")
            self._config = AsyncVetConfig()

    def _ensure_index(self) -> ProjectIndex:
        if self._index is None:
            lsp_cfg = self._effective_config(use_cache=True)
            files = discover_python_files((self._root,), self._root, lsp_cfg)
            self._index = index_project(files, self._root, lsp_cfg)
        return self._index

    def _effective_config(self, *, use_cache: bool) -> AsyncVetConfig:
        warn_unused = self._config.warn_unused_ignores or self._warn_unused_ignores
        if self._config.use_cache == use_cache and self._config.warn_unused_ignores == warn_unused:
            return self._config
        return replace(
            self._config,
            use_cache=use_cache,
            warn_unused_ignores=warn_unused,
        )

    def _is_within_root(self, file_path: Path) -> bool:
        try:
            return file_path.resolve().is_relative_to(self._root)
        except OSError:
            return False

    def _rel_posix_for(self, resolved: Path) -> str:
        try:
            return resolved.relative_to(self._root).as_posix()
        except ValueError:
            return resolved.name

    def _publish_rel_paths(
        self,
        index: ProjectIndex,
        target_rels: set[str],
        *,
        clear_missing: bool = False,
    ) -> None:
        effective_cfg = self._effective_config(use_cache=self._config.use_cache)
        diags = analyze_index(index, effective_cfg, target_rel_paths=target_rels)
        lines_by_path: dict[Path, tuple[str, ...]] = {
            mod.file.resolve(): mod.lines for mod in index.modules.values() if mod.lines
        }
        by_uri: dict[str, list[dict[str, Any]]] = {}
        raw_by_uri: dict[str, list[Diagnostic]] = {}
        for diag in diags:
            uri = path_to_uri(diag.location.file)
            by_uri.setdefault(uri, []).append(diagnostic_to_lsp(diag, lines_by_path=lines_by_path))
            raw_by_uri.setdefault(uri, []).append(diag)

        uris_to_emit: set[str] = {path_to_uri(self._root / rel) for rel in target_rels}
        if clear_missing:
            uris_to_emit.update(self._published_uris - set(by_uri.keys()))
        for uri in sorted(uris_to_emit):
            raw_list = raw_by_uri.get(uri, [])
            if raw_list:
                self._raw_diags_by_uri[uri] = raw_list
            else:
                self._raw_diags_by_uri.pop(uri, None)
            self._publish(uri, by_uri.get(uri, []))

    def _find_module_for_resolved(self, index: ProjectIndex, resolved: Path) -> Any:
        for mod in index.modules.values():
            if mod.file.resolve() == resolved:
                return mod
        return None

    def _format_fn_kind(self, fn: FunctionInfo) -> str:
        if fn.is_async_generator:
            return "async generator"
        if fn.is_async_context_manager:
            return "async context manager"
        if fn.is_async:
            return "async def"
        return "sync def"

    def _is_offload_site(self, call: CallSite) -> bool:
        if call.is_offloaded:
            return True
        extra = frozenset(self._config.effective_offload_map())
        for cand in call.resolved_candidates:
            if cand in OFFLOAD_CALLABLES or cand in extra:
                return True
            if cand.rsplit(".", maxsplit=1)[-1] in OFFLOAD_METHOD_NAMES:
                return True
        return False

    def _handle_hover(self, params: dict[str, Any]) -> dict[str, Any] | None:
        doc = params.get("textDocument")
        pos = params.get("position")
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("uri"), str)
            or not isinstance(pos, dict)
        ):
            return None
        path = uri_to_path(doc["uri"])
        if path is None or path.suffix != ".py":
            return None
        resolved = path.resolve()
        if not self._is_within_root(resolved):
            return None
        index = self._ensure_index()
        mod = self._find_module_for_resolved(index, resolved)
        if mod is None:
            return None

        line_no = int(pos.get("line", 0)) + 1
        if line_no < 1 or (mod.lines and line_no > len(mod.lines)):
            return None
        raw_char = max(int(pos.get("character", 0)), 0)
        line_text = mod.lines[line_no - 1] if mod.lines and 1 <= line_no <= len(mod.lines) else None
        col_no = (
            _utf16_col_to_utf8_col(line_text, raw_char) if line_text is not None else raw_char + 1
        )
        canonical_uri = path_to_uri(resolved)
        diags = [
            d for d in self._raw_diags_by_uri.get(canonical_uri, ()) if d.location.line == line_no
        ]

        # Locate matching call site or function definition on line_no.
        enclosing_fn: FunctionInfo | None = None
        matched_call: CallSite | None = None
        best_span = 10**9
        for fn in mod.functions:
            if fn.line == line_no:
                enclosing_fn = fn
            for call in fn.calls:
                if call.line == line_no:
                    end_c = (
                        call.end_col
                        if call.end_col is not None
                        else call.col + len(call.callee_raw)
                    )
                    span = abs(end_c - call.col)
                    if call.col <= col_no <= end_c + 1:
                        matched_call = call
                        enclosing_fn = fn
                        break
                    if span < best_span:
                        best_span = span
                        matched_call = call
                        enclosing_fn = fn

        if not diags and matched_call is None and enclosing_fn is None:
            return None

        sections: list[str] = []
        extra_blk = frozenset(self._config.extra_blocking_calls)
        safe_calls = frozenset(self._config.safe_calls)

        if matched_call is not None:
            callees = resolve_project_callees(matched_call, index)
            blk_sig = resolve_blocking_signature(matched_call, extra_blk, safe_calls)
            nested_sig = is_nested_loop_call(matched_call, index)
            diag_chain = next((d for d in diags if d.call_chain), None)

            if callees:
                sig_lines = ", ".join(
                    f"`{c.qualname}` (`{self._format_fn_kind(c)}`)" for c in callees[:3]
                )
                sections.append(f"**Target**: {sig_lines}")
            else:
                sections.append(f"**Call**: `{matched_call.callee_raw}`")

            if diag_chain is not None:
                chain_str = " -> ".join(h.symbol for h in diag_chain.call_chain)
                sections.append(
                    f"**Safety**: Transitively blocking ({len(diag_chain.call_chain)} hops): "
                    f"`{chain_str}`"
                )
            elif blk_sig is not None:
                matched_name, _ = blk_sig
                sections.append(f"**Safety**: Blocking sink (`{matched_name}`)")
            elif nested_sig is not None:
                sections.append(f"**Safety**: Nested event-loop sink (`{nested_sig}`)")
            elif self._is_offload_site(matched_call):
                sections.append("**Safety**: Safe (offloaded)")
            else:
                sections.append("**Safety**: Safe (non-blocking)")
        elif enclosing_fn is not None:
            sections.append(
                f"**Symbol**: `{enclosing_fn.qualname}` (`{self._format_fn_kind(enclosing_fn)}`)"
            )
            if diags:
                sections.append("**Safety**: Diagnostic reported on definition")
            else:
                sections.append("**Safety**: Safe (non-blocking)")

        for d in diags[:3]:
            spec = RULE_MAP.get(d.rule_id)
            rationale = spec.summary if spec is not None else d.message
            sections.append(f"**{d.rule_id} (`{d.rule_name}`)**: {d.message}\n\n{rationale}")
            if d.suggestion:
                sections.append(f"**Suggestion**: {d.suggestion}")

        return {"contents": {"kind": "markdown", "value": "\n\n".join(sections)}}

    def _handle_inlay_hint(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        doc = params.get("textDocument")
        if not isinstance(doc, dict) or not isinstance(doc.get("uri"), str):
            return []
        path = uri_to_path(doc["uri"])
        if path is None or path.suffix != ".py":
            return []
        resolved = path.resolve()
        if not self._is_within_root(resolved):
            return []
        index = self._ensure_index()
        mod = self._find_module_for_resolved(index, resolved)
        if mod is None:
            return []

        rng = params.get("range")
        start_line = 1
        end_line = 10**9
        if isinstance(rng, dict):
            s = rng.get("start")
            e = rng.get("end")
            if isinstance(s, dict):
                start_line = int(s.get("line", 0)) + 1
            if isinstance(e, dict):
                end_line = int(e.get("line", 10**9)) + 1

        hints: list[dict[str, Any]] = []
        canonical_uri = path_to_uri(resolved)
        seen_pos: set[tuple[int, int]] = set()
        for diag in self._raw_diags_by_uri.get(canonical_uri, ()):
            if diag.rule_id not in {"AV002", "AV004"} or not diag.call_chain:
                continue
            d_line = diag.location.line
            if not (start_line <= d_line <= end_line):
                continue
            h_line_no = diag.location.end_line or d_line
            h_line = h_line_no - 1
            h_text = mod.lines[h_line] if mod.lines and 0 <= h_line < len(mod.lines) else None
            if diag.location.end_col is not None:
                h_byte = max(diag.location.end_col - 1, 0)
                h_char = (
                    _utf8_byte_offset_to_utf16(h_text, h_byte) if h_text is not None else h_byte
                )
            else:
                h_char = max(0, diag.location.col + len(diag.call_chain[0].expression))
            if (h_line, h_char) in seen_pos:
                continue
            seen_pos.add((h_line, h_char))
            hops = len(diag.call_chain)
            sink = diag.symbol or "blocking"
            hints.append(
                {
                    "position": {"line": h_line, "character": h_char},
                    "label": f" /* ⚠ blocks via {sink} ({hops} hops) */",
                    "paddingLeft": True,
                }
            )

        if self._inlay_offloaded:
            for fn in mod.functions:
                if not fn.is_async:
                    continue
                for call in fn.calls:
                    if not self._is_offload_site(call) or not (start_line <= call.line <= end_line):
                        continue
                    h_line_no = call.end_line or call.line
                    h_line = h_line_no - 1
                    h_text = (
                        mod.lines[h_line] if mod.lines and 0 <= h_line < len(mod.lines) else None
                    )
                    if call.end_col is not None:
                        h_byte = max(call.end_col - 1, 0)
                        h_char = (
                            _utf8_byte_offset_to_utf16(h_text, h_byte)
                            if h_text is not None
                            else h_byte
                        )
                    else:
                        h_char = max(0, call.col + len(call.expression))
                    if (h_line, h_char) in seen_pos:
                        continue
                    seen_pos.add((h_line, h_char))
                    hints.append(
                        {
                            "position": {"line": h_line, "character": h_char},
                            "label": " /* ✓ offloaded */",
                            "paddingLeft": True,
                        }
                    )
        return hints

    def _handle_execute_command(self, params: dict[str, Any]) -> tuple[bool, Any]:
        cmd = params.get("command")
        if cmd != "asyncvet.blockingGraph":
            return False, f"Unknown command: {cmd!r}"
        index = self._ensure_index()
        graph = build_blocking_graph(index, self._config)
        args = params.get("arguments")
        if isinstance(args, list) and args and isinstance(args[0], str):
            doc_path = uri_to_path(args[0])
            if doc_path is not None and self._is_within_root(doc_path.resolve()):
                mod = self._find_module_for_resolved(index, doc_path.resolve())
                if mod is not None:
                    mod_prefix = f"{mod.module_name}."
                    filtered_edges = tuple(
                        e
                        for e in graph.edges
                        if e.source.startswith(mod_prefix) or e.target.startswith(mod_prefix)
                    )
                    if filtered_edges:
                        keep_syms = {sym for e in filtered_edges for sym in (e.source, e.target)}
                        sub_nodes = tuple(n for n in graph.nodes if n.id in keep_syms)
                        return True, render_graph_mermaid(
                            CallGraphData(
                                nodes=sub_nodes,
                                edges=filtered_edges,
                                truncated=graph.truncated,
                            )
                        )
        return True, render_graph_mermaid(graph)

    def _function_item(self, fn: FunctionInfo) -> dict[str, Any]:
        node = fn.node
        end_line = getattr(node, "end_lineno", None) or fn.line
        start_char = max(fn.col - 1, 0)
        item: dict[str, Any] = {
            "name": fn.name,
            "kind": 12,  # SymbolKind.Function
            "detail": self._format_fn_kind(fn),
            "uri": path_to_uri(fn.file),
            "range": {
                "start": {"line": max(fn.line - 1, 0), "character": start_char},
                "end": {"line": max(end_line - 1, 0), "character": 0},
            },
            "selectionRange": {
                "start": {"line": max(fn.line - 1, 0), "character": start_char},
                "end": {"line": max(fn.line - 1, 0), "character": start_char + len(fn.name)},
            },
            "data": {"symbol": fn.qualname},
        }
        if fn.class_qualname:
            item["kind"] = 6  # SymbolKind.Method
            item["detail"] = f"{fn.class_qualname}.{self._format_fn_kind(fn)}"
        return item

    @staticmethod
    def _call_range(call: CallSite) -> dict[str, Any]:
        end_line = call.end_line or call.line
        end_col = call.end_col if call.end_col is not None else call.col
        return {
            "start": {"line": max(call.line - 1, 0), "character": max(call.col - 1, 0)},
            "end": {"line": max(end_line - 1, 0), "character": max(end_col, 0)},
        }

    def _resolve_symbol_at(
        self, index: ProjectIndex, resolved: Path, line0: int
    ) -> FunctionInfo | None:
        mod = self._find_module_for_resolved(index, resolved)
        if mod is None:
            return None
        best: FunctionInfo | None = None
        for fn in mod.functions:
            end_line = getattr(fn.node, "end_lineno", None) or fn.line
            if fn.line - 1 <= line0 <= end_line - 1 and (best is None or fn.line > best.line):
                best = fn
        if best is not None:
            return best
        for fn in mod.functions:
            for call in fn.calls:
                end_line = call.end_line or call.line
                if call.line - 1 <= line0 <= end_line - 1:
                    callees = resolve_project_callees(call, index)
                    if callees:
                        return callees[0]
        return None

    def _handle_prepare_call_hierarchy(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        doc = params.get("textDocument")
        pos = params.get("position")
        if (
            not isinstance(doc, dict)
            or not isinstance(doc.get("uri"), str)
            or not isinstance(pos, dict)
        ):
            return []
        path = uri_to_path(doc["uri"])
        if path is None or path.suffix != ".py":
            return []
        resolved = path.resolve()
        if not self._is_within_root(resolved):
            return []
        line_raw = pos.get("line")
        if not isinstance(line_raw, int):
            return []
        index = self._ensure_index()
        fn = self._resolve_symbol_at(index, resolved, line_raw)
        if fn is None:
            return []
        return [self._function_item(fn)]

    def _handle_incoming_calls(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        item = params.get("item")
        data = item.get("data") if isinstance(item, dict) else None
        symbol = data.get("symbol") if isinstance(data, dict) else None
        if not isinstance(symbol, str):
            return []
        index = self._ensure_index()
        calls_by_fn: dict[str, list[dict[str, Any]]] = {}
        for fn in index.functions.values():
            for call in fn.calls:
                if any(c.qualname == symbol for c in resolve_project_callees(call, index)):
                    calls_by_fn.setdefault(fn.qualname, []).append(self._call_range(call))
        result: list[dict[str, Any]] = []
        for qualname in sorted(calls_by_fn):
            caller = index.functions.get(qualname)
            if caller is None:
                continue
            entry = self._function_item(caller)
            entry["fromRanges"] = calls_by_fn[qualname]
            result.append(entry)
        return result

    def _handle_outgoing_calls(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        item = params.get("item")
        data = item.get("data") if isinstance(item, dict) else None
        symbol = data.get("symbol") if isinstance(data, dict) else None
        if not isinstance(symbol, str):
            return []
        index = self._ensure_index()
        target = index.functions.get(symbol)
        if target is None:
            return []
        ranges_by_callee: dict[str, list[dict[str, Any]]] = {}
        for call in target.calls:
            for resolved_callee in resolve_project_callees(call, index):
                ranges_by_callee.setdefault(resolved_callee.qualname, []).append(
                    self._call_range(call)
                )
        result: list[dict[str, Any]] = []
        for qualname in sorted(ranges_by_callee):
            callee = index.functions.get(qualname)
            if callee is None:
                continue
            entry = self._function_item(callee)
            entry["fromRanges"] = ranges_by_callee[qualname]
            result.append(entry)
        return result

    def _handle_code_lens(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        if not self._code_lens_enabled:
            return []
        doc = params.get("textDocument")
        if not isinstance(doc, dict) or not isinstance(doc.get("uri"), str):
            return []
        path = uri_to_path(doc["uri"])
        if path is None or path.suffix != ".py":
            return []
        resolved = path.resolve()
        if not self._is_within_root(resolved):
            return []
        index = self._ensure_index()
        mod = self._find_module_for_resolved(index, resolved)
        if mod is None:
            return []
        blocking_ids = {"AV001", "AV002", "AV022", "AV024"}
        diags = analyze_index(index, self._config, target_rel_paths={mod.rel_posix})
        counts: dict[str, int] = {}
        for diag in diags:
            if diag.rule_id not in blocking_ids or diag.enclosing_qualname not in {
                fn.qualname for fn in mod.functions
            }:
                continue
            counts[diag.enclosing_qualname] = counts.get(diag.enclosing_qualname, 0) + 1
        lenses: list[dict[str, Any]] = []
        for fn in mod.functions:
            count = counts.get(fn.qualname)
            if not count or not fn.is_async:
                continue
            lenses.append(
                {
                    "range": {
                        "start": {"line": max(fn.line - 1, 0), "character": 0},
                        "end": {"line": max(fn.line - 1, 0), "character": 0},
                    },
                    "command": {
                        "title": f"asyncvet: {count} blocking finding(s) — show graph",
                        "command": "asyncvet.showBlockingGraph",
                        "arguments": [doc["uri"]],
                    },
                }
            )
        return lenses

    def _source_for_uri(self, uri: str) -> str | None:
        path = uri_to_path(uri)
        if path is None or path.suffix != ".py":
            return None
        resolved = path.resolve()
        if resolved in self._open_buffers:
            return self._open_buffers[resolved]
        if self._index is not None:
            mod = self._find_module_for_resolved(self._index, resolved)
            if mod is not None and mod.source:
                return str(mod.source)
        try:
            return resolved.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    @staticmethod
    def _ast_node_ranges(
        node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        lines: list[str],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        s_line = max(node.lineno - 1, 0)
        e_line = max(s_line, (node.end_lineno or node.lineno) - 1)
        s_text = lines[s_line] if s_line < len(lines) else ""
        e_text = lines[e_line] if e_line < len(lines) else ""
        s_char = _utf8_byte_offset_to_utf16(s_text, max(node.col_offset, 0))
        if node.end_col_offset is not None:
            e_char = _utf8_byte_offset_to_utf16(e_text, max(node.end_col_offset, 0))
        else:
            e_char = _utf8_byte_offset_to_utf16(e_text, len(e_text.encode("utf-8")))
        if e_line == s_line and e_char < s_char:
            e_char = s_char

        full_range = {
            "start": {"line": s_line, "character": s_char},
            "end": {"line": e_line, "character": e_char},
        }
        name_idx = s_text.find(node.name, min(s_char, len(s_text)))
        if name_idx >= 0:
            sel_start = len(s_text[:name_idx].encode("utf-16-le")) // 2
            sel_end = sel_start + len(node.name.encode("utf-16-le")) // 2
            if e_line == s_line and sel_end > e_char:
                sel_end = e_char
            if sel_start < s_char:
                sel_start = s_char
            if sel_end < sel_start:
                sel_end = sel_start
            sel_range = {
                "start": {"line": s_line, "character": sel_start},
                "end": {"line": s_line, "character": sel_end},
            }
        else:
            sel_range = full_range
        return full_range, sel_range

    def _handle_document_symbol(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        doc = params.get("textDocument")
        if not isinstance(doc, dict) or not isinstance(doc.get("uri"), str):
            return []
        uri = doc["uri"]
        source = self._source_for_uri(uri)
        if source is None:
            return []
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []

        lines = source.splitlines()
        path = uri_to_path(uri)
        resolved = path.resolve() if path is not None else None
        index = self._index
        mod = (
            self._find_module_for_resolved(index, resolved)
            if index is not None and resolved is not None
            else None
        )
        fn_by_line: dict[int, FunctionInfo] = {}
        if mod is not None:
            for fn in mod.functions:
                fn_by_line[fn.line] = fn

        blocking_diags = [
            d for d in self._raw_diags_by_uri.get(uri, []) if d.category is Category.BLOCKING_IO
        ]
        risk_qualnames = {d.enclosing_qualname for d in blocking_diags if d.enclosing_qualname}
        risk_lines = {d.location.line for d in blocking_diags}
        extra_blk = frozenset(self._config.extra_blocking_calls)
        safe_calls = frozenset(self._config.safe_calls)

        def build_symbols(
            stmts: list[ast.stmt],
            *,
            in_class: bool,
            prefix: str,
        ) -> list[dict[str, Any]]:
            symbols: list[dict[str, Any]] = []
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef):
                    full_r, sel_r = self._ast_node_ranges(stmt, lines)
                    qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                    children = build_symbols(stmt.body, in_class=True, prefix=qual)
                    symbols.append(
                        {
                            "name": stmt.name,
                            "detail": "class",
                            "kind": 5,
                            "range": full_r,
                            "selectionRange": sel_r,
                            "children": children,
                        }
                    )
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    full_r, sel_r = self._ast_node_ranges(stmt, lines)
                    fn_info = fn_by_line.get(stmt.lineno)
                    fn_qual = (
                        fn_info.qualname
                        if fn_info is not None
                        else (f"{prefix}.{stmt.name}" if prefix else stmt.name)
                    )
                    end_ln = stmt.end_lineno or stmt.lineno
                    has_diag_risk = fn_qual in risk_qualnames or any(
                        stmt.lineno <= ln <= end_ln for ln in risk_lines
                    )
                    if isinstance(stmt, ast.AsyncFunctionDef):
                        detail = "[async · blocking risk]" if has_diag_risk else "[async]"
                    else:
                        has_sync_blocking = False
                        if fn_info is not None:
                            has_sync_blocking = any(
                                resolve_blocking_signature(call, extra_blk, safe_calls) is not None
                                for call in fn_info.calls
                            )
                        detail = "[sync · blocking]" if has_sync_blocking else "[sync]"

                    children = build_symbols(stmt.body, in_class=False, prefix=fn_qual)
                    entry: dict[str, Any] = {
                        "name": stmt.name,
                        "detail": detail,
                        "kind": 6 if in_class else 12,
                        "range": full_r,
                        "selectionRange": sel_r,
                    }
                    if children:
                        entry["children"] = children
                    symbols.append(entry)
            return symbols

        mod_prefix = str(mod.module_name) if mod is not None else ""
        return build_symbols(tree.body, in_class=False, prefix=mod_prefix)

    def _handle_workspace_symbol(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        raw_query = params.get("query")
        query = raw_query.strip().lower() if isinstance(raw_query, str) else ""
        index = self._ensure_index()
        hits: list[tuple[tuple[str, int, str], dict[str, Any]]] = []
        for mod in index.modules.values():
            uri = path_to_uri(mod.file)
            for cls in mod.classes.values():
                if query and query not in cls.name.lower() and query not in cls.qualname.lower():
                    continue
                if cls._raw_node is not None:
                    line_no = max(cls._raw_node.lineno - 1, 0)
                    byte_col = max(cls._raw_node.col_offset, 0)
                else:
                    line_no = 0
                    prefix = f"class {cls.name}"
                    for idx, text in enumerate(mod.lines):
                        if text.lstrip().startswith(prefix):
                            line_no = idx
                            break
                    byte_col = 0
                line_text = mod.lines[line_no] if line_no < len(mod.lines) else ""
                start_char = _utf8_byte_offset_to_utf16(line_text, byte_col)
                end_char = start_char + len(cls.name.encode("utf-16-le")) // 2
                hits.append(
                    (
                        (mod.rel_posix, line_no, cls.qualname),
                        {
                            "name": cls.name,
                            "kind": 5,
                            "containerName": cls.module_name,
                            "location": {
                                "uri": uri,
                                "range": {
                                    "start": {"line": line_no, "character": start_char},
                                    "end": {"line": line_no, "character": end_char},
                                },
                            },
                        },
                    )
                )
            for fn in mod.functions:
                if query and query not in fn.name.lower() and query not in fn.qualname.lower():
                    continue
                line_no = max(fn.line - 1, 0)
                line_text = mod.lines[line_no] if line_no < len(mod.lines) else ""
                start_char = _utf8_byte_offset_to_utf16(line_text, max(fn.col - 1, 0))
                end_char = start_char + len(fn.name.encode("utf-16-le")) // 2
                hits.append(
                    (
                        (fn.rel_posix, line_no, fn.qualname),
                        {
                            "name": fn.name,
                            "kind": 6 if fn.class_qualname else 12,
                            "containerName": fn.class_qualname or fn.module_name,
                            "location": {
                                "uri": uri,
                                "range": {
                                    "start": {"line": line_no, "character": start_char},
                                    "end": {"line": line_no, "character": end_char},
                                },
                            },
                        },
                    )
                )
        hits.sort(key=lambda item: item[0])
        return [item[1] for item in hits[:250]]

    def _handle_code_action(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        doc = params.get("textDocument")
        if not isinstance(doc, dict) or not isinstance(doc.get("uri"), str):
            return []
        uri = doc["uri"]
        path = uri_to_path(uri)
        if path is None or path.suffix != ".py":
            return []
        try:
            resolved = path.resolve()
        except OSError:
            return []
        if not self._is_within_root(resolved):
            return []
        source = self._source_for_uri(uri)
        if source is None:
            return []

        req_range = params.get("range")
        if not isinstance(req_range, dict):
            return []
        start_pos = req_range.get("start")
        end_pos = req_range.get("end")
        if not isinstance(start_pos, dict) or not isinstance(end_pos, dict):
            return []
        req_start_line = start_pos.get("line")
        req_end_line = end_pos.get("line")
        if not isinstance(req_start_line, int) or not isinstance(req_end_line, int):
            return []
        if req_start_line < 0 or req_end_line < req_start_line:
            return []

        lines = source.splitlines()
        if not lines:
            return []

        comment_by_line: dict[int, tuple[int, str]] = {}
        try:
            for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                if tok.type == tokenize.COMMENT:
                    comment_by_line[tok.start[0] - 1] = (tok.start[1], tok.string)
        except (tokenize.TokenError, IndentationError):
            pass

        candidates: list[tuple[int, str, dict[str, Any]]] = []
        ctx = params.get("context")
        ctx_diags = ctx.get("diagnostics") if isinstance(ctx, dict) else None
        if isinstance(ctx_diags, list) and ctx_diags:
            for raw_diag in ctx_diags:
                if not isinstance(raw_diag, dict):
                    continue
                code = raw_diag.get("code")
                drange = raw_diag.get("range")
                dstart = drange.get("start") if isinstance(drange, dict) else None
                dline = dstart.get("line") if isinstance(dstart, dict) else None
                if (
                    isinstance(code, str)
                    and _QUICKFIX_RULE_RE.fullmatch(code.strip())
                    and isinstance(dline, int)
                ):
                    candidates.append((dline, code.strip().upper(), raw_diag))
        else:
            raw_list = self._raw_diags_by_uri.get(uri, [])
            lines_tuple = tuple(lines)
            for raw_diag in raw_list:
                dline = raw_diag.location.line - 1
                if req_start_line <= dline <= req_end_line and _QUICKFIX_RULE_RE.fullmatch(
                    raw_diag.rule_id
                ):
                    candidates.append(
                        (
                            dline,
                            raw_diag.rule_id.upper(),
                            diagnostic_to_lsp(
                                raw_diag,
                                lines_by_path={resolved: lines_tuple},
                            ),
                        )
                    )

        actions: list[dict[str, Any]] = []
        seen: set[tuple[int, str]] = set()
        for line_idx, rule_upper, diag_payload in candidates:
            if (line_idx, rule_upper) in seen or not (0 <= line_idx < len(lines)):
                continue
            seen.add((line_idx, rule_upper))
            line_text = lines[line_idx]

            comment_entry = comment_by_line.get(line_idx)
            insert_pos: dict[str, int]
            new_text: str
            merged = False
            if comment_entry is not None:
                c_col, c_str = comment_entry
                av_match = _ASYNCVET_IGNORE_RE.search(c_str)
                if av_match is not None:
                    bracket = av_match.group(1)
                    if bracket is None:
                        continue
                    existing = {m.upper() for m in re.findall(r"\b[A-Z]{2,10}\d{3,4}\b", bracket)}
                    if rule_upper in existing:
                        continue
                    char_idx = c_col + av_match.end(1)
                    utf16_col = len(line_text[:char_idx].encode("utf-16-le")) // 2
                    insert_pos = {"line": line_idx, "character": utf16_col}
                    new_text = f", {rule_upper}" if bracket.strip() else rule_upper
                    merged = True

            if not merged:
                eol_utf16 = len(line_text.encode("utf-16-le")) // 2
                insert_pos = {"line": line_idx, "character": eol_utf16}
                new_text = f"  # asyncvet: ignore[{rule_upper}]"

            actions.append(
                {
                    "title": f"Suppress {rule_upper} with # asyncvet: ignore[{rule_upper}]",
                    "kind": "quickfix",
                    "diagnostics": [diag_payload],
                    "edit": {
                        "changes": {
                            uri: [
                                {
                                    "range": {"start": insert_pos, "end": insert_pos},
                                    "newText": new_text,
                                }
                            ]
                        }
                    },
                }
            )
        return actions

    def _handle_message(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        req_id = msg.get("id")
        has_id = "id" in msg and req_id is not None
        params = msg.get("params")
        if not isinstance(params, dict):
            params = {}

        if not isinstance(method, str):
            if has_id:
                self._send_error(req_id, -32600, "Invalid JSON-RPC request")
            return

        if has_id and req_id in self._cancelled_ids:
            self._cancelled_ids = deque(
                (cid for cid in self._cancelled_ids if cid != req_id),
                maxlen=_MAX_CANCELLED_IDS,
            )
            self._send_error(req_id, -32800, "RequestCancelled")
            return

        if method == "$/cancelRequest":
            cancel_id = params.get("id")
            if cancel_id is not None and cancel_id not in self._cancelled_ids:
                self._cancelled_ids.append(cancel_id)
            return

        if method == "initialize":
            root_path: Path | None = None
            folders = params.get("workspaceFolders")
            if isinstance(folders, list) and folders:
                first_uri = folders[0].get("uri") if isinstance(folders[0], dict) else None
                if isinstance(first_uri, str):
                    root_path = uri_to_path(first_uri)
            if root_path is None and isinstance(params.get("rootUri"), str):
                root_path = uri_to_path(params["rootUri"])
            if root_path is None and isinstance(params.get("rootPath"), str):
                root_path = Path(params["rootPath"])
            if root_path is not None and root_path.exists():
                self._root = root_path.resolve()
            init_opts = params.get("initializationOptions")
            self._code_lens_enabled = False
            self._warn_unused_ignores = False
            if isinstance(init_opts, dict):
                ih_opts = init_opts.get("inlayHints")
                if isinstance(ih_opts, dict) and ih_opts.get("offloaded") is False:
                    self._inlay_offloaded = False
                cl_opts = init_opts.get("codeLens")
                if isinstance(cl_opts, dict) and cl_opts.get("enabled") is True:
                    self._code_lens_enabled = True
                if isinstance(init_opts.get("warnUnusedIgnores"), bool):
                    self._warn_unused_ignores = init_opts["warnUnusedIgnores"]
            self._load_workspace_config()
            self._index = None
            self._raw_diags_by_uri.clear()
            self._send_response(
                req_id,
                {
                    "capabilities": {
                        "textDocumentSync": {
                            "openClose": True,
                            "change": 1,  # Full document sync
                            "save": {"includeText": True},
                        },
                        "hoverProvider": True,
                        "inlayHintProvider": True,
                        "documentSymbolProvider": True,
                        "workspaceSymbolProvider": True,
                        "callHierarchyProvider": True,
                        "codeActionProvider": {"codeActionKinds": ["quickfix"]},
                        "codeLensProvider": {"resolveProvider": False},
                        "executeCommandProvider": {
                            "commands": ["asyncvet.blockingGraph"],
                        },
                    },
                    "serverInfo": {"name": "asyncvet", "version": __version__},
                },
            )
            return

        if method == "textDocument/hover":
            if has_id:
                self._send_response(req_id, self._handle_hover(params))
            return

        if method == "textDocument/inlayHint":
            if has_id:
                self._send_response(req_id, self._handle_inlay_hint(params))
            return

        if method == "textDocument/prepareCallHierarchy":
            if has_id:
                self._send_response(req_id, self._handle_prepare_call_hierarchy(params))
            return

        if method == "callHierarchy/incomingCalls":
            if has_id:
                self._send_response(req_id, self._handle_incoming_calls(params))
            return

        if method == "callHierarchy/outgoingCalls":
            if has_id:
                self._send_response(req_id, self._handle_outgoing_calls(params))
            return

        if method == "textDocument/codeLens":
            if has_id:
                self._send_response(req_id, self._handle_code_lens(params))
            return

        if method == "textDocument/documentSymbol":
            if has_id:
                self._send_response(req_id, self._handle_document_symbol(params))
            return

        if method == "workspace/symbol":
            if has_id:
                self._send_response(req_id, self._handle_workspace_symbol(params))
            return

        if method == "textDocument/codeAction":
            if has_id:
                self._send_response(req_id, self._handle_code_action(params))
            return

        if method == "workspace/executeCommand":
            ok, payload = self._handle_execute_command(params)
            if has_id:
                if ok:
                    self._send_response(req_id, payload)
                else:
                    self._send_error(req_id, -32602, str(payload))
            return

        if method == "shutdown":
            self._shutdown_requested = True
            self._send_response(req_id, None)
            return

        if method == "exit":
            self._exit_code = 0 if self._shutdown_requested else 1
            self._should_exit = True
            return

        if method == "initialized":
            return

        if method == "textDocument/didOpen":
            doc = params.get("textDocument")
            if isinstance(doc, dict) and isinstance(doc.get("uri"), str):
                path = uri_to_path(doc["uri"])
                text = doc.get("text")
                if path is not None and path.suffix == ".py" and isinstance(text, str):
                    resolved = path.resolve()
                    if self._is_within_root(resolved):
                        index = self._ensure_index()
                        self._open_buffers[resolved] = text
                        mod, err = update_module_in_index(
                            index, resolved, text, self._config, is_unsaved=True
                        )
                        if err is not None:
                            self._log(f"didOpen parse skipped for {resolved}: {err}")
                            return
                        rel_posix = (
                            mod.rel_posix if mod is not None else self._rel_posix_for(resolved)
                        )
                        self._publish_rel_paths(index, {rel_posix})
            return

        if method == "textDocument/didChange":
            doc = params.get("textDocument")
            changes = params.get("contentChanges")
            if (
                isinstance(doc, dict)
                and isinstance(doc.get("uri"), str)
                and isinstance(changes, list)
                and changes
            ):
                path = uri_to_path(doc["uri"])
                last = changes[-1]
                text = last.get("text") if isinstance(last, dict) else None
                if path is not None and path.suffix == ".py" and isinstance(text, str):
                    resolved = path.resolve()
                    if self._is_within_root(resolved):
                        index = self._ensure_index()
                        self._open_buffers[resolved] = text
                        mod, err = update_module_in_index(
                            index, resolved, text, self._config, is_unsaved=True
                        )
                        if err is not None:
                            # Keep last valid workspace index state on mid-keystroke SyntaxError.
                            self._log(f"didChange parse skipped for {resolved}: {err}")
                            return
                        rel_posix = (
                            mod.rel_posix if mod is not None else self._rel_posix_for(resolved)
                        )
                        self._publish_rel_paths(index, {rel_posix})
            return

        if method == "textDocument/didSave":
            doc = params.get("textDocument")
            if isinstance(doc, dict) and isinstance(doc.get("uri"), str):
                path = uri_to_path(doc["uri"])
                if path is not None and path.suffix == ".py":
                    resolved = path.resolve()
                    if self._is_within_root(resolved):
                        index = self._ensure_index()
                        save_text_raw = params.get("text")
                        save_text = save_text_raw if isinstance(save_text_raw, str) else None
                        if save_text is not None:
                            self._open_buffers[resolved] = save_text
                        save_cfg = self._effective_config(use_cache=True)
                        mod, err = update_module_in_index(
                            index,
                            resolved,
                            save_text,
                            save_cfg,
                            is_unsaved=False,
                        )
                        if err is not None:
                            self._log(f"didSave parse skipped for {resolved}: {err}")
                            return
                        rel_posix = (
                            mod.rel_posix if mod is not None else self._rel_posix_for(resolved)
                        )
                        impacted_rels: set[str] = {rel_posix}
                        impacted_fns = compute_impacted_scope(
                            index, {rel_posix}, max_depth=self._config.max_depth
                        )
                        for fn_qual in impacted_fns:
                            fn_info = index.functions.get(fn_qual)
                            if fn_info is not None:
                                impacted_rels.add(fn_info.rel_posix)
                        self._publish_rel_paths(index, impacted_rels)
                        if mod is not None:
                            save_module_to_cache(mod, index.root, save_cfg)
            return

        if method == "textDocument/didClose":
            doc = params.get("textDocument")
            if isinstance(doc, dict) and isinstance(doc.get("uri"), str):
                path = uri_to_path(doc["uri"])
                if path is not None and path.suffix == ".py":
                    resolved = path.resolve()
                    self._open_buffers.pop(resolved, None)
                    if self._is_within_root(resolved):
                        index = self._ensure_index()
                        mod, err = update_module_in_index(
                            index, resolved, None, self._config, is_unsaved=False
                        )
                        rel_posix = (
                            mod.rel_posix if mod is not None else self._rel_posix_for(resolved)
                        )
                        if err is not None or mod is None:
                            self._publish(doc["uri"], [])
                        else:
                            self._publish_rel_paths(index, {rel_posix})
            return

        if has_id:
            self._send_error(req_id, -32601, f"Method not found: {method}")

    def serve(self) -> int:
        """Run the blocking stdio LSP loop until EOF or `exit`."""
        while not self._should_exit:
            try:
                msg = read_lsp_message(self._in)
            except LspParseError as exc:
                self._log(f"parse error: {exc}")
                self._send_error(None, -32700, str(exc))
                continue
            except (LspFramingError, BrokenPipeError, OSError) as exc:
                self._log(f"framing/io error: {exc}")
                return 1
            if msg is None:
                break
            try:
                self._handle_message(msg)
            except Exception as exc:  # pragma: no cover - defensive server boundary
                self._log(f"internal error handling {msg.get('method')!r}: {exc}")
                req_id = msg.get("id")
                if req_id is not None:
                    self._send_error(req_id, -32603, f"Internal error: {exc}")
        return self._exit_code


def run_lsp_server(*, config_path: Path | None = None, debug: bool = False) -> int:
    """Start the blocking stdio LSP server."""
    return AsyncVetLspServer(config_path=config_path, debug=debug).serve()
