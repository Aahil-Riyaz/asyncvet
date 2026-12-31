# API & CLI Reference

## CLI Reference

### `asyncvet check [PATHS...] [OPTIONS]`

Scans Python files or directories and prints diagnostics.

- `--config PATH`: Explicit path to `asyncvet.toml` or `pyproject.toml`.
- `--format {text,json,sarif,github,gitlab,junit,rdjson,markdown,html}`: Output format (default `text`; includes GitLab Code Quality, JUnit XML, Reviewdog `rdjson`, and interactive offline HTML).
- `--statistics`: Emit a sorted diagnostic frequency breakdown by rule ID (text or JSON when paired with `--format json`).
- `--output PATH`: Write formatted output to a file instead of stdout.
- `--fail-on {error,warning,info}`: Minimum severity triggering exit code `1`.
- `--max-depth INT`: Maximum transitive call-graph depth (default `8`, range `0..64`).
- `--select AV001,AV002`: Comma-separated allowlist of rule IDs.
- `--ignore AV005`: Comma-separated rule IDs to ignore.
- `--baseline PATH`: Suppress diagnostics whose line-resilient SHA-256 fingerprints match a baseline JSON file (also configurable via `baseline = ".asyncvet-baseline.json"` in `[tool.asyncvet]`).
- `--generate-baseline PATH`: Write or update a sorted JSON baseline file directly from `check` without triggering an error exit code. With a Git scope, only the scoped findings are written, with the same fingerprints as in a full check.
- `--fail-on-stale-baseline`: Exit `1` when resolved/stale baseline entries exist so teams can prune fixed debt. See [Baselines with partial checks](#baselines-with-partial-checks).
- `--changed-since GIT_REF`: Scope checking to files changed since `GIT_REF` plus any transitive callers discovered via the reverse call graph.
- `--since GIT_REF`: Filter diagnostics to lines/callers impacted since `GIT_REF` via unified `git diff -U0`.
- `--staged`: Filter diagnostics to staged git changes (`git diff --cached`) and impacted async callers.
- `--diff-scope {impact,files,lines}`: Reverse-impact diff filtering mode for `--since`/`--staged` (default `impact`).
- `--warn-unused-ignores`: Emit warnings for stale `# asyncvet: ignore[...]` comments that suppressed no diagnostics.
- `--plugins`: Enable installed `asyncvet.plugins` entry-point plugins.
- `--cache-dir PATH`: Override the incremental JSON cache directory (default `.asyncvet_cache`) and enable caching.
- `--no-cache`: Bypass and do not read/write the incremental JSON cache for this run.
- `--strict-parse`: Exit with code `2` if any target file fails UTF-8 decoding or AST parsing.
- `-j, --jobs {auto|INT}`: Worker count for multi-core cold indexing (`default: 1`; uses `ProcessPoolExecutor` automatically when `jobs > 1` and target file count `>= 48`, falling back to single-process on smaller repos or restricted sandboxes).
- `--fix`: Apply semantics-safe, format-preserving auto-fixes before reporting remaining diagnostics.
- `--unsafe-fixes`: Also apply unsafe auto-fix recipes (`AV001` `asyncio.to_thread`, `AV017` `async with`) when `--fix` or `--diff` is active.
- `--diff`: Print unified diffs for computed auto-fixes (implies dry-run when used without `--fix`).

**Exit Codes**:
- `0`: Clean (no diagnostics at or above `--fail-on`).
- `1`: One or more diagnostics at or above `--fail-on`.
- `2`: Invalid CLI arguments, missing path, invalid config/baseline, or parse error with `--strict-parse`.

### `asyncvet fix [PATHS...] [OPTIONS]`

Applies format-preserving auto-fixes (`SAFE`-only by default; pass `--unsafe-fixes` to include `UNSAFE` recipes). Preserves CRLF/LF line endings, comments, and suppression comments, skips shadowed bindings, and validates every edit with `ast.parse` prior to atomic `os.replace`.

- `--config PATH`: Explicit path to `asyncvet.toml` or `pyproject.toml`.
- `--select AV001,AV011`: Comma-separated allowlist of rule IDs.
- `--ignore AV007`: Comma-separated rule IDs to ignore.
- `--dry-run`: Compute auto-fixes without modifying any files on disk.
- `--unsafe-fixes`: Also apply unsafe recipes (`AV001` `asyncio.to_thread`, `AV017` `async with`).
- `-j, --jobs {auto|INT}`: Worker count for multi-core cold indexing.
- `--diff`: Print unified diffs for computed fixes.
- `--json`: Output structured JSON fix report.

### `asyncvet compare <BEFORE_JSON> <AFTER_JSON> [OPTIONS]`

Compares two `asyncvet check --format json` reports using structural fingerprint multiset matching (resilient to unrelated line shifts) to partition diagnostics into `introduced` (regressions), `resolved` (fixes), and `persisting`.

- `--format {text,markdown,json,html}`: Diff report output format (default `text`).
- `--output PATH`: Write rendered diff report to a file instead of stdout.
- `--fail-on-regression`: Exit with code `1` if one or more new diagnostics were introduced in `AFTER_JSON`.

### `asyncvet baseline [create|status] [PATHS...] [-o .asyncvet-baseline.json] [--baseline PATH] [--json] [-j JOBS]`

Manages line-number-resilient SHA-256 baselines (`schema_version: "1.0"`, `tool_version`):

- `asyncvet baseline create [PATHS...] [--output .asyncvet-baseline.json]` (or `asyncvet baseline [PATHS...] -o ...`): Generates a deterministic, sorted JSON baseline of current findings.
- `asyncvet baseline status [PATHS...] [--baseline .asyncvet-baseline.json] [--json]`: Reports remaining baselined debt, new violations, and resolved/stale entries ready to prune.

#### Baselines with partial checks

- **Git scopes** (`--changed-since`, `--since`, `--staged`): Findings are matched against the baseline before the Git scope is applied. The scope limits which findings are reported and counted as suppressed. It does not limit resolved entries, so untouched debt outside the diff is not stale.
- **Partial path scans** (`asyncvet check src/api src/core`): Only entries whose file is under a checked path can be resolved. A deleted file under a checked path counts as resolved. A file that fails to parse does not. Entries without a `file` field can always be resolved. Fingerprints contain paths relative to the project root, so use the same root as when the baseline was created. A single directory target is its own root, a single file uses its parent directory, and several targets use the current directory. A baseline created from the repository root therefore does not match `asyncvet check src/api`: its findings are reported as new, and all entries can be counted as resolved.
- **Identical findings**: Repeated findings with the same rule, file, function, sink, and source line differ only by their order. With `--since` or `--staged`, findings on unchanged lines are suppressed first, so an added duplicate is reported on its own line. Without line information, including with `--changed-since`, the number of new findings is correct but the last duplicates are the ones reported. If one duplicate is removed and an identical one is added in the same function, the debt is unchanged and nothing is reported.

### `asyncvet rules [--category CATEGORY] [--severity {error,warning,info}] [--json] [--markdown]`

Lists all built-in rules (`AV001`–`AV031`) with severity, stability tier, category, `since_version`, and one-line summary. See [docs/STABILITY.md](STABILITY.md) for stability guarantees and config alias resolution.

- `--category`: Filter by `blocking`, `concurrency`, `cancellation`, `resource`, `correctness` (or rule spec categories `blocking-io`, `task-lifecycle`, `event-loop`).
- `--severity {error,warning,info}`: Filter by default severity.
- `--json`: Output structured JSON rule catalog.
- `--markdown`: Output a Markdown table.

### `asyncvet explain <RULE_ID> [--json]`

Displays full explanation, bad/good code examples, stability metadata, and `# asyncvet: ignore[AVxxx]` suppression syntax for any built-in rule ID or alias (`AV001`–`AV031`). Exits `2` listing all valid rule IDs on unknown input.

### `asyncvet graph [PATHS...] [OPTIONS]`

Visualizes inter-procedural blocking chains (or bounded project call graphs) in ASCII, Mermaid (`flowchart LR`), or Graphviz DOT (`digraph`).

- `--config PATH`: Explicit path to `asyncvet.toml` or `pyproject.toml`.
- `--format {ascii,mermaid,dot}`: Output graph format (default `ascii`).
- `--all`: Render the full indexed project call graph (bounded) instead of blocking chains only.
- `--max-depth INT`: Maximum call-graph depth (default `8`, range `0..64`).
- `--output PATH`: Write rendered graph to a file instead of stdout.
- `--cache-dir PATH` / `--no-cache`: Control incremental JSON cache usage.
- `-j, --jobs {auto|INT}`: Worker count for multi-core cold indexing.

### `asyncvet lsp [--config PATH] [--debug]`

Starts the zero-dependency JSON-RPC 2.0 `stdio` Language Server supporting `initialize`, `initialized`, `textDocument/didOpen`, `textDocument/didChange`, `textDocument/didSave`, `textDocument/didClose`, `textDocument/documentSymbol`, `workspace/symbol`, `textDocument/prepareCallHierarchy`, `callHierarchy/incomingCalls`, `callHierarchy/outgoingCalls`, `textDocument/hover`, `textDocument/inlayHint`, `textDocument/codeLens`, `workspace/executeCommand` (`asyncvet.blockingGraph`), `DiagnosticTag.Unnecessary` (via `initializationOptions.warnUnusedIgnores`), `$/cancelRequest`, `shutdown`, and `exit`. See [docs/EDITOR_INTEGRATION.md](EDITOR_INTEGRATION.md).

### `asyncvet trace [OPTIONS] [--] <SCRIPT | -m MODULE> [ARGS...]`

Runs a target Python script or module under the zero-dependency `EventLoopTracer` flight recorder and reports event-loop stalls exceeding `--threshold-ms`. Stall duration is lateness relative to the expected heartbeat deadline, not the elapsed time since a previous heartbeat. The effective sampling interval may be shorter than the requested value to better resolve short stalls; the report retains the requested interval. When a delayed heartbeat completes between sampler wake-ups, its measured lateness is still reported; if no stack was sampled during the delay, the culprit is marked `<unknown>` rather than attributed to the heartbeat callback. Very small thresholds can include operating-system scheduling or timer jitter, including while the event loop is otherwise idle. Resuming a tracer with `start(reset=False)` keeps event and Chrome trace offsets monotonic relative to the first start, including any gap between sessions; measured stall durations and report elapsed time exclude time spent stopped.

- `--threshold-ms FLOAT`: Minimum stall duration in milliseconds to record (default `50.0`).
- `--sample-interval-ms FLOAT`: Sampler polling interval in milliseconds (default `10.0`).
- `--trace-out PATH`: Write Chrome DevTools (`chrome://tracing`) / Perfetto (`ui.perfetto.dev`) trace JSON to `PATH`.
- `--json`: Output a structured JSON stall & hotspot report instead of the terminal summary.

### `asyncvet init [--output asyncvet.toml] [--force] [--detect]`

Writes a starter configuration file without replacing an existing file unless
`--force` is passed. With `--detect`, asyncvet reads declared dependencies in the
current directory's `pyproject.toml`; it doesn't import dependencies or inspect
source files. FastAPI, Starlette, Litestar and aiohttp increase the starter
call-graph depth from 8 to 10. pytest-asyncio also excludes standard test
environment and coverage output directories (`.nox`, `.tox`, `htmlcov`), without
excluding test source files. When the manifest is missing, invalid or lists none
of those dependencies, the starter configuration is unchanged.

### `asyncvet doctor [--config PATH] [--json]`

Verifies the active environment, configuration discovery/validity, enabled rule counts, `pytest11` plugin entry-point registration, incremental cache directory state, and remediation hints. Exits `0` when valid or `1` when configuration loading fails.

### `asyncvet stats [PATHS...] [--config PATH] [--json] [--top N] [--no-cache] [-j JOBS]`

Computes codebase async health metrics: file count, total/async/sync function counts, async ratio %, maximum blocking call-chain depth, diagnostic counts by severity and rule ID, top synchronous helper and blocking sink hotspots, and suppression density.

---

### `asyncvet audit [PATHS...] [--format text|json|markdown|html] [--output PATH] [--min-score N] [--top N] [--no-cache] [-j JOBS]`

Computes the async readiness score (`0`–`100`) and grade (`A`–`F`), exact call-graph refactor ROI recommendations (`RefactorRecommendation`), and a module risk ranking (`ModuleRisk`). `--min-score N` exits `1` when the score is below `N`. `--format html` writes a single-file offline scorecard with `html.escape(..., quote=True)` hardening. Its `suppressions` field uses the same inline-suppression count as `stats` (see below), so the scorecard and the statistics report always agree.

Both `stats` and `audit` count inline suppressions with one shared contract: a directive counts once per distinct rule ID it names (`ignore[AV001, AV002]` counts two, a repeated `ignore[AV001, av001]` counts one), a bare `# asyncvet: ignore` counts once for its line and absorbs rule-specific directives on that same line, and `# noqa: AVxxx` entries count as suppression debt too while unrelated codes such as `noqa: E501` do not. Custom rule IDs count like built-in ones, and counting is independent of whether a directive actually hid a diagnostic — that used/unused view lives in `asyncvet suppressions`.

### `asyncvet suppressions [PATHS...] [--json] [--markdown] [--fail-on-unused] [--fail-on-unexplained] [--max-suppressions N]`

Audits every `# asyncvet: ignore[...]` directive with `used` and `has_reason` flags. The three CI gates exit non-zero on stale suppressions, missing rationales, or a total above the ratchet.

## Rule Reference (`AV001`–`AV031`)

- **`AV001` (`direct-blocking-call`, error)**: Blocking I/O, DNS, subprocess, sleep, or CPU call invoked directly in `async def`.
- **`AV002` (`transitive-blocking-call`, error)**: `async def` calls synchronous helper(s) reaching a blocking call across 1..`max_depth` hops.
- **`AV003` (`sync-lock-in-async`, error)**: `threading.Lock`, `RLock`, `Semaphore`, `BoundedSemaphore`, or `Condition` acquired inside `async def`.
- **`AV004` (`nested-event-loop-run`, error)**: `asyncio.run`, `loop.run_until_complete`, or `loop.run_forever` called directly or transitively from `async def`.
- **`AV005` (`dangling-background-task`, warning)**: `create_task()` discarded, overwritten in a loop, or bound to a local variable never awaited or strongly retained.
- **`AV006` (`unbounded-concurrency-gather`, warning)**: Dynamic `asyncio.gather(*...)` fan-out in a function/class without a `Semaphore` or `CapacityLimiter`.
- **`AV007` (`cancelled-error-swallowed`, error)**: `CancelledError` or `BaseException` caught in `async def` without unconditionally re-raising. The rule recognizes simple `asyncio.current_task().cancelling()` re-raise guards for cleanup of a cancelled child. It also recognizes direct exit-protocol delegation in an async context-manager wrapper.
- **`AV008` (`recursive-async-retry`, warning)**: Self-recursive `await fn(...)` or `await self.fn(...)` inside an `except` block.
- **`AV009` (`return-in-async-finally`, error)**: `return`, `break`, or `continue` in `finally` of an `async def`.
- **`AV010` (`yield-in-async-cancel-or-finally`, error)**: `yield` inside `finally` or `CancelledError` handler of an async generator.
- **`AV011` (`unawaited-coroutine-call`, error)**: Project-indexed `async def` coroutine called as a bare statement without `await` or task scheduling.
- **`AV012` (`blocking-iterator-in-async`, warning)**: Synchronous `for` traversal over `os.walk`, `os.scandir`, `glob`, `Path.glob`/`rglob`/`iterdir`, or open file handles inside `async def`.
- **`AV013` (`sync-lock-held-across-await`, error)**: Synchronous threading lock (`Lock`, `RLock`, `Semaphore`, `BoundedSemaphore`, `Condition`) held via `with lock:` or `lock.acquire()` across `await`, `async with`, or `async for` inside `async def` ([docs/rules/AV013.md](rules/AV013.md)).
- **`AV014` (`unbounded-task-loop-fanout`, warning)**: Dynamic `for` / `async for` loop spawning concurrent tasks (`TaskGroup.create_task`, `create_task`, `start_soon`) without a `Semaphore`, `CapacityLimiter`, small constant bound, or in-loop drain ([docs/rules/AV014.md](rules/AV014.md)).
- **`AV015` (`unawaited-coroutine`, error)**: Coroutine object bound to a variable, stored on `self` or in a local container, or discarded without being awaited, passed to `create_task`/`ensure_future`/`gather`/`wait`/`TaskGroup`, or returned ([docs/rules/AV015.md](rules/AV015.md)).
- **`AV016` (`async-loop-without-yield`, warning)**: Unbounded `while` loop in an `async def` whose body contains no `await`, `async for`, `async with`, or `yield` across any path, starving the event loop ([docs/rules/AV016.md](rules/AV016.md)).
- **`AV017` (`unclosed-async-resource`, warning)**: Known async client/session/connection constructor (`aiohttp.ClientSession`, `httpx.AsyncClient`, `aiosqlite.connect`, `websockets.connect`, `asyncpg.connect`/`create_pool`) created inside `async def` without `async with`, guaranteed `.close()`/`.aclose()` cleanup, or ownership transfer ([docs/rules/AV017.md](rules/AV017.md)).
- **`AV018` (`shared-state-race-across-await`, warning)**: `self.<attr>` read or membership-checked before an `await` without an enclosing async lock and subsequently mutated using that stale state or via `self.<attr> <op>= await ...` ([docs/rules/AV018.md](rules/AV018.md)).
- **`AV019` (`unclosed-async-generator`, warning)**: Locally created async generator manually stepped via `anext()` / `__anext__()` / `asend()` without `contextlib.aclosing()`, guaranteed `await gen.aclose()`, or ownership transfer ([docs/rules/AV019.md](rules/AV019.md)).
- **`AV020` (`fire-and-forget-task`, warning)**: `create_task()` call whose `Task` reference has no strong reference saved across all control-flow paths ([docs/rules/AV020.md](rules/AV020.md)).
- **`AV021` (`sync-context-manager-in-async`, warning)**: Blocking synchronous `with` context manager (`open`, `requests.Session`, `httpx.Client`, `sqlite3.connect`, `urllib.request.urlopen`, `subprocess.Popen`, `socket.socket`) entered inside `async def` ([docs/rules/AV021.md](rules/AV021.md)).
- **`AV022` (`async-lock-reentrant-deadlock`, error)**: Non-reentrant `asyncio.Lock`/`anyio.Lock`/`trio.Lock` re-acquired while already held on the same CFG path or across `await self.<method>()` calls ([docs/rules/AV022.md](rules/AV022.md)).
- **`AV023` (`unbounded-concurrency-gather`, warning)**: Dynamic `asyncio.gather` fan-out over task lists or comprehensions without a semaphore, capacity limiter, or fixed-size chunking ([docs/rules/AV023.md](rules/AV023.md)).
- **`AV024` (`async-lock-order-inversion`, error)**: Inter-procedural AB-BA lock-order cycle per class or module, including transitive `await self.helper()` acquisitions ([docs/rules/AV024.md](rules/AV024.md)).
- **`AV025` (`cancelled-task-not-awaited`, warning)**: `Task.cancel()` on a local task without a later `await`, gather, or return on the exit path ([docs/rules/AV025.md](rules/AV025.md)).
- **`AV026` (`asyncio-run-in-async`, error)**: `asyncio.run()`, `anyio.run()`, or `trio.run()` called inside `async def` (ignoring nested sync inner thread target `def`s) ([docs/rules/AV026.md](rules/AV026.md)).
- **`AV027` (`busy-wait-sleep-zero-loop`, warning)**: `while` loop inside `async def` whose only `await` is `sleep(0)` without real I/O or positive backoff ([docs/rules/AV027.md](rules/AV027.md)).
- **`AV028` (`shield-raw-coroutine`, warning)**: `await asyncio.shield(coro())` wrapping a raw coroutine call instead of a retained `Task` handle ([docs/rules/AV028.md](rules/AV028.md)).
- **`AV029` (`swallowed-cancelled-error`, warning)**: `CancelledError` or `BaseException` handler exiting normally without `raise` (excluding `except Exception:` and falsy `__aexit__`) ([docs/rules/AV029.md](rules/AV029.md)).
- **`AV030` (`shared-global-mutation-across-await`, warning)**: Module-level mutable container or `global` variable read/checked before `await` and mutated afterward without an async lock ([docs/rules/AV030.md](rules/AV030.md)).
- **`AV031` (`unbounded-async-queue`, info)**: `asyncio.Queue()`, `LifoQueue()`, or `PriorityQueue()` instantiated without `maxsize` (or with `0`/`None`) in a producer/worker loop ([docs/rules/AV031.md](rules/AV031.md)).

---

## Python Programmatic API

```python
from pathlib import Path
from asyncvet import (
    AsyncVetASGIMiddleware,
    AsyncVetConfig,
    AsyncVetPlugin,
    AuditReport,
    BaselineFile,
    CustomRuleSpec,
    ProjectStats,
    SuppressionAuditReport,
    analyze_paths,
    loop_guard,
)

report = analyze_paths([Path("src")], config=AsyncVetConfig(max_depth=8))
for diag in report.diagnostics:
    print(diag.rule_id, diag.location.as_posix_rel(report.root), diag.message)
```

### Runtime Guard API (`asyncvet.guard`)

- `loop_guard(block_io=True, allow_open=False, check_task_leaks=True, max_lag_ms=None, allow_paths=(), mode="raise") -> AsyncLoopGuard`
- Exceptions:
  - `AsyncVetRuntimeError` (subclass of `AssertionError`)
  - `BlockingCallError`
  - `EventLoopLagError`
  - `TaskLeakError`

### Flight Recorder API (`asyncvet.profiler`)

Exported directly from `asyncvet`:

- `EventLoopTracer(threshold_ms=50.0, sample_interval_ms=10.0)`: Context / lifecycle recorder capturing event-loop stalls and stack frames. Both timings must be finite positive numbers; call `stop()` before starting another session and use an open event loop.
- `trace_loop(threshold_ms=50.0, sample_interval_ms=10.0)`: Async context manager yielding an active `EventLoopTracer`.
- `TraceReport`, `StallEvent`, `HotspotStat`: Immutable report dataclasses (`TraceReport.to_dict()`, `write_trace_json(report, path)`).

### ASGI 3.0 Event-Loop Guard Middleware (`asyncvet.middleware`)

Exported directly from `asyncvet` (zero third-party runtime dependencies; see [docs/ASGI_MIDDLEWARE.md](ASGI_MIDDLEWARE.md)):

- `AsyncVetASGIMiddleware(app, *, threshold_ms=50.0, sample_interval_ms=10.0, inject_headers=True, server_timing=True, lag_header_name="x-asyncvet-loop-lag-ms", on_stall=None, enabled=True, exclude_paths=(), max_recent_stalls=100)`: Pure ASGI 3.0 wrapper compatible with FastAPI, Starlette, Litestar, Quart, Hypercorn, and Uvicorn.
- `RequestStallReport`, `ASGIStats`: Immutable stall and bounded ring-buffer telemetry snapshots (`stats()`, `close()`, `aclose()`).

### Pytest Plugin Options & Markers

- `--asyncvet`: Enable guard for all async tests.
- `--asyncvet-summary`: Summarize tests actually run under the plugin guard, peak observed lag, and counts per violation kind. The option does not enable the guard or lag sampling. Without a configured lag threshold, lag is reported as not measured. Manually scoped guards (including the fixture) and tests skipped before entering the guard are not counted. The summary is local to the pytest process.
- `--asyncvet-max-lag-ms <float>`: Fail async tests when loop scheduling lag exceeds threshold (must be `>= 0`; negative values raise `pytest.UsageError`).
- `--asyncvet-allow-open`: Allow synchronous `open()` calls.
- `--asyncvet-no-task-leaks`: Skip task-leak detection on test exit.
- `@pytest.mark.asyncvet(...)`: Enable or customize guard per test.
- `@pytest.mark.no_asyncvet`: Opt a test out of global `--asyncvet`.
- `asyncvet_guard` fixture: Yields `loop_guard` for scoped blocks inside tests.

---

## Configuration & Known Limitations

- Both `asyncvet.toml` / `.asyncvet.toml` and `[tool.asyncvet]` validate keys strictly (including `cache-dir` and `jobs`); unknown keys raise `ConfigError` (exit code `2`).
- Static AST analysis does not trace third-party `site-packages`, unannotated metaclass / computed `getattr()` calls, or dynamic `asyncio.Task.cancelling()` state checks. Annotated `Protocol`, `ABC`, FastAPI `Depends`, Litestar `Provide` dispatch (up to `MAX_DISPATCH_FANOUT = 8`), and inter-procedural `-> NoReturn` / `typing.Never` exception helpers are resolved across project modules. See [docs/REAL_WORLD_VALIDATION.md](REAL_WORLD_VALIDATION.md) and [docs/ARCHITECTURE.md](ARCHITECTURE.md) for measured precision and explicit boundaries.
