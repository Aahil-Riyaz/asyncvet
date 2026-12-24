# asyncvet

[![PyPI version](https://img.shields.io/pypi/v/asyncvet.svg)](https://pypi.org/project/asyncvet/)
[![VS Code Marketplace](https://img.shields.io/visual-studio-marketplace/v/ammmae0x.asyncvet?label=VS%20Code%20Marketplace)](https://marketplace.visualstudio.com/items?itemName=ammmae0x.asyncvet)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](pyproject.toml)

**Inter-procedural static call-graph analyzer and zero-config `pytest` runtime event-loop guard for async Python.**

`asyncvet` catches the async production bugs that intra-procedural linters (`ruff`, `flake8-async`) and type checkers (`mypy`, `pyright`) miss:

- **Transitive blocking I/O (`AV002`)** across multi-file synchronous helper call chains, `Protocol` / `ABC` interfaces, FastAPI/Litestar dependency injections, and higher-order callable/`functools.partial`/`lambda` taint wrappers (`taint_flow.py`), with exact hop-by-hop call paths.
- **31 active production-grade rules (`AV001`–`AV031`)** with formal `v1.0.0` stability guarantees ([docs/STABILITY.md](docs/STABILITY.md)) and upgrade guide ([docs/MIGRATION_V1.md](docs/MIGRATION_V1.md)): architecture audit (`asyncvet audit`), suppression governance (`asyncvet suppressions`), AB-BA lock-order deadlocks (`AV024`), unbounded fan-out (`AV014`, `AV023`), cancelled tasks never awaited (`AV025`), `asyncio.run` inside async (`AV026`), `sleep(0)` spin loops (`AV027`), unretained `asyncio.shield` coroutines (`AV028`), `CancelledError`/`BaseException` swallowing (`AV007`, `AV029`), module-global races across `await` (`AV030`), unbounded `asyncio.Queue` loops (`AV031`), sync locks across `await` (`AV003`, `AV013`), nested loops (`AV004`), task lifecycle (`AV005`, `AV020`), recursive retries (`AV008`), async `finally`/`yield` traps (`AV009`, `AV010`), unawaited coroutines (`AV011`, `AV015`), blocking iterators/CMs (`AV012`, `AV021`), busy loops (`AV016`), unclosed async resources/generators (`AV017`, `AV019`), and shared state races (`AV018`).
- **Enterprise CI Exporters, Line-Resilient Baselines & Offline HTML Dashboard (`baseline.py`, `html_report.py`, `exporters.py`)**: 64-char SHA-256 baselines resilient to upstream line shifts (`asyncvet baseline create|status`, `--fail-on-stale-baseline`, `pyproject.toml` `baseline`), `--format sarif|gitlab|junit|rdjson|markdown|html`, and an offline zero-CDN interactive engineering HTML dashboard.
- **Multi-Core CFG + Type-Flow Engine, CI Diff & Surgical Auto-Fixer (`parallel.py`, `cfg.py`, `dataflow.py`, `fixer.py`, `fix_recipes.py`, `report_diff.py`)**: Windows `spawn`-safe multi-core cold indexing (`--jobs auto`, `100%` diagnostic parity), intra-procedural Basic-Block CFG dataflow, line-shift-resilient CI report diffing (`asyncvet compare`), and format-preserving auto-fixes (`SAFE`-only by default via `asyncvet fix`, plus opt-in `--unsafe-fixes`).
- **Zero-dependency Language Server (`asyncvet lsp`), VS Code Extension `1.0.0`, visual call graphs (`asyncvet graph`), live stall flight recorder (`asyncvet trace`), & Production ASGI 3.0 Middleware (`AsyncVetASGIMiddleware`)**: Hierarchical `DocumentSymbol` / `WorkspaceSymbol` / `CallHierarchy` / `DiagnosticTag.Unnecessary`, hover, inlay hints, Mermaid graph commands, Chrome/Perfetto JSON stall profiling, and zero-dependency `Server-Timing` event-loop lag middleware built strictly on Python 3.11+ stdlib.
- **Runtime `pytest` event-loop guard (`pytest --asyncvet`)** that fails tests immediately when `time.sleep`, synchronous `open()`, blocking `socket.connect()`, `subprocess.run`, `sqlite3.connect()`, leaked background `Task`s, or excessive event-loop lag occur on the event-loop thread—while allowing `asyncio.to_thread()` and non-blocking `asyncio` I/O.

---

## Why `asyncvet`?

| Capability | `ruff` (`ASYNC`) / `flake8-async` | `mypy` / `pyright` | `blockbuster` / `pyleak` | **`asyncvet`** |
| :--- | :---: | :---: | :---: | :---: |
| Direct blocking call (`AV001`) | Yes | No | Runtime only | **Yes (Static + Runtime)** |
| **Multi-file transitive call graph (`AV002`)** | **No** | **No** | Runtime only | **Yes (with full call chain)** |
| Thread locks & `await` deadlocks (`AV003`, `AV013`) | No | No | No | **Yes** |
| Dangling / overwritten `create_task` (`AV005`) | Partial (`RUF006`) | No | `pyleak` (runtime) | **Yes (Static + Runtime)** |
| Unbounded `asyncio.gather(*...)` (`AV006`) | No | No | No | **Yes** |
| `CancelledError` / `finally` hazards (`AV007`, `AV009`, `AV010`) | Partial | No | No | **Yes** |
| Recursive async retry stack growth (`AV008`) | No | No | No | **Yes** |
| SARIF 2.1.0 `codeFlows` + GitLab + deterministic baselines | No | No | No | **Yes** |
| Zero-dependency LSP (`asyncvet lsp`) & `asyncvet graph` | No | Partial | No | **Yes** |
| Runtime `pytest` plugin (0 dependencies) | No | No | Separate libs | **Yes (`pytest --asyncvet`)** |

---

## Installation

`asyncvet` supports **Python 3.11+** with **zero runtime dependencies**.

```bash
# Run directly without installing
uvx asyncvet check src/

# With uv
uv add --dev asyncvet

# Or with pip
pip install asyncvet

# VS Code Extension (Marketplace: ammmae0x.asyncvet)
code --install-extension ammmae0x.asyncvet
```

---

## Quick Start

### 1. Static Analysis CLI (< 30 Seconds)

**Before (`AV002` — hidden synchronous HTTP call reached across modules):**

```python
# legacy_billing.py
def submit_payment(order_id: str) -> int:
    return requests.post(
        "https://billing.example.invalid/charge", json={"id": order_id}, timeout=5
    ).status_code


# routes.py
async def checkout(order_id: str) -> int:
    return submit_payment(order_id)  # AV002: stalls the entire event loop thread
```

**After (use a native async client or offload explicitly):**

```python
async def checkout(order_id: str, http: httpx.AsyncClient) -> int:
    resp = await http.post("https://billing.example.invalid/charge", json={"id": order_id})
    return resp.status_code
```

```bash
# Scan your project (with incremental JSON caching and optional multi-core cold indexing)
asyncvet check src/ --cache-dir .asyncvet_cache --jobs auto

# Recheck after Python files change, are added, or are removed (Ctrl+C to stop)
asyncvet check src/ --watch --watch-interval 0.5

# Scan only files impacted by changes since main (via reverse call graph)
asyncvet check src/ --changed-since origin/main

# Scan only lines & callers impacted by git changes (--since / --staged, default --diff-scope impact)
asyncvet check src/ --since origin/main --diff-scope impact
asyncvet check src/ --staged --warn-unused-ignores

# Compute async adoption ratio, blocking helper hotspots, and suppression density
asyncvet stats src/ --json --top 10

# Summarize findings per rule before generating a baseline
asyncvet check src/ --statistics

# Generate SARIF 2.1.0, GitHub, GitLab, JUnit XML, Reviewdog rdjson, Markdown, or HTML dashboard
asyncvet check src/ --format sarif --output asyncvet.sarif
asyncvet check src/ --format gitlab --output gl-code-quality-report.json
asyncvet check src/ --format junit --output asyncvet-junit.xml
asyncvet check src/ --format rdjson --output asyncvet.rdjson
asyncvet check src/ --format markdown --output asyncvet-summary.md
asyncvet check src/ --format html --output asyncvet-report.html

# Compare two JSON reports in CI (line-shift resilient, PR Markdown / HTML / regression gate)
asyncvet compare before.json after.json --format markdown --fail-on-regression
asyncvet compare before.json after.json --format html --output diff.html

# Preview or apply format-preserving auto-fixes (SAFE-only by default; opt-in --unsafe-fixes)
asyncvet fix src/ --dry-run --diff
asyncvet fix src/ --unsafe-fixes --dry-run --diff
asyncvet check src/ --fix

# Visualize blocking call chains (ASCII, Mermaid for PRs/docs, or Graphviz DOT)
asyncvet graph src/ --format mermaid

# Start the zero-dependency LSP server (or use the official VS Code extension in editors/vscode/)
asyncvet lsp

# Record runtime event-loop stalls (>25 ms) and export Chrome/Perfetto JSON
asyncvet trace --threshold-ms 25 --trace-out stall.json -- app.py

# Adopt incrementally on legacy codebases via line-resilient SHA-256 baselines
asyncvet baseline create src/ --output .asyncvet-baseline.json
asyncvet baseline status src/ --baseline .asyncvet-baseline.json
asyncvet check src/ --baseline .asyncvet-baseline.json --fail-on-stale-baseline

# Verify discovered config, active rules, cache state, and pytest11 plugin registration
asyncvet doctor

# Inspect built-in rules (supports --category, --severity, --json, --markdown)
asyncvet rules --category concurrency --markdown
asyncvet explain AV002 --json
```

Watch mode reads its configuration at startup and reuses the normal incremental cache.
On Windows, cache lookup reads and hashes source files to verify their contents before
reusing cached analysis. On POSIX, stable file identity can skip that read.
It emits a separate report in the selected format for each scan (or replaces the file
specified by `--output`). Restart to apply configuration changes. Diagnostics do not stop
the loop; Ctrl+C exits with code 0. Watch mode cannot be combined with `--fix` or
`--generate-baseline`.

Example output on a multi-file FastAPI service (`examples/fastapi_service/`):

```text
examples/fastapi_service/buggy_app.py:9:14: AV002 [error] Transitive blocking call `requests.post` reachable from `create_order` via `submit_payment`
  9 |     status = submit_payment(order_id, amount_cents)
    |              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  call chain:
    ├─▶ [async] examples.fastapi_service.buggy_app.create_order (examples/fastapi_service/buggy_app.py:9) ──▶ submit_payment(order_id, amount_cents)
    ├─▶ [sync] examples.fastapi_service.legacy_billing.submit_payment (examples/fastapi_service/legacy_billing.py:15) ──▶ _send_gateway_request(payload)
    └─▶ [blocking] requests.post (examples/fastapi_service/legacy_billing.py:9) ──▶ requests.post("https://billing.example.invalid/charge", json=payload, timeout=5)
  help: Use `httpx.AsyncClient` or `aiohttp.ClientSession` instead.
```

### 2. Zero-Config Runtime Guard in `pytest`

`asyncvet` registers as a `pytest11` plugin automatically:

```bash
# Guard all async tests against blocking I/O and leaked background tasks
pytest --asyncvet

# Also enforce an event-loop scheduling lag budget of 25ms
pytest --asyncvet --asyncvet-max-lag-ms=25

# Include a terminal summary of guarded tests, measured peak lag, and violations
pytest --asyncvet --asyncvet-max-lag-ms=25 --asyncvet-summary
```

Or guard specific tests / scopes explicitly:

```python
import pytest
from asyncvet import loop_guard


@pytest.mark.asyncvet(max_lag_ms=20.0)
async def test_webhook_handler() -> None: ...


async def test_targeted_scope() -> None:
    async with loop_guard(check_task_leaks=True, max_lag_ms=15.0):
        ...
```

### 3. Production ASGI 3.0 Event-Loop Lag Middleware (Zero Dependencies)

Attach `AsyncVetASGIMiddleware` to FastAPI, Starlette, Litestar, Quart, or any ASGI 3.0 app to measure real event-loop scheduling lag (never async `await` wall time), inject `Server-Timing` / `X-AsyncVet-Loop-Lag-Ms` headers, and capture culprit stack traces on stalls (see [docs/ASGI_MIDDLEWARE.md](docs/ASGI_MIDDLEWARE.md)):

```python
from asyncvet import AsyncVetASGIMiddleware, RequestStallReport


def alert_on_stall(report: RequestStallReport) -> None:
    print(f"Loop stall {report.lag_ms:.1f}ms on {report.method} {report.path}: {report.top_frame}")


app = AsyncVetASGIMiddleware(
    asgi_app,
    threshold_ms=50.0,
    exclude_paths=("/healthz", "/metrics"),
    on_stall=alert_on_stall,
)
```

---

## Built-in Rules (31 Active Rules: `AV001`–`AV031`)

See [docs/STABILITY.md](docs/STABILITY.md) for the formal `v1.0.0` rule stability contract and alias guarantees.

| Rule ID | Name | Severity | Summary |
| :--- | :--- | :--- | :--- |
| `AV001` | `direct-blocking-call` | `error` | Blocking I/O, DNS, subprocess, sleep, or CPU call directly in `async def`. |
| `AV002` | `transitive-blocking-call` | `error` | `async def` calls sync project helper(s) or higher-order wrappers reaching a blocking operation. |
| `AV003` | `sync-lock-in-async` | `error` | `threading.Lock`/`RLock`/`Semaphore`/`Condition` used in `async def`. |
| `AV004` | `nested-event-loop-run` | `error` | `asyncio.run` / `run_until_complete` called directly or transitively from `async def`. |
| `AV005` | `dangling-background-task` | `warning` | `create_task()` discarded, overwritten in loop, or unretained local reference. |
| `AV006` | `unbounded-concurrency-gather` | `warning` | Dynamic `asyncio.gather(*...)` fan-out without a `Semaphore` or `CapacityLimiter`. |
| `AV007` | `cancelled-error-swallowed` | `error` | `CancelledError` or `BaseException` caught in `async def` without re-raising. |
| `AV008` | `recursive-async-retry` | `warning` | Self-recursive `await fn(...)` inside an `except` block (stack exhaustion risk). |
| `AV009` | `return-in-async-finally` | `error` | `return`, `break`, or `continue` in async `finally` suppresses `CancelledError`. |
| `AV010` | `yield-in-async-cancel-or-finally` | `error` | `yield` inside `finally` or `CancelledError` handler of an async generator. |
| `AV011` | `unawaited-coroutine-call` | `error` | Project `async def` coroutine called without `await` or scheduling. |
| `AV012` | `blocking-iterator-in-async` | `warning` | Synchronous `for` traversal over `os.walk`, `Path.rglob`, `glob`, or open files. |
| `AV013` | `sync-lock-held-across-await` | `error` | Synchronous threading lock held across `await`, `async with`, or `async for`. |
| `AV014` | `unbounded-task-loop-fanout` | `warning` | Dynamic loop spawns unbounded concurrent tasks without a `Semaphore` or `CapacityLimiter`. |
| `AV015` | `unawaited-coroutine` | `error` | Coroutine bound to variable, `self` attribute, or local container dropped unawaited. |
| `AV016` | `async-loop-without-yield` | `warning` | Unbounded `while` loop in `async def` with no `await`/`async for`/`async with`/`yield`. |
| `AV017` | `unclosed-async-resource` | `warning` | Async client/session/connection created in `async def` without `async with` or cleanup. |
| `AV018` | `shared-state-race-across-await` | `warning` | `self.<attr>` read or checked before `await` and mutated afterward without an async lock. |
| `AV019` | `unclosed-async-generator` | `warning` | Local async generator manually stepped (`anext`/`asend`) without `aclosing()` or `aclose()`. |
| `AV020` | `fire-and-forget-task` | `warning` | Fire-and-forget `create_task()` call without a strong reference across all CFG paths. |
| `AV021` | `sync-context-manager-in-async` | `warning` | Blocking synchronous `with` context manager (`open`, `requests.Session`, `httpx.Client`, `sqlite3.connect`, `socket.socket`) in `async def`. |
| `AV022` | `async-lock-reentrant-deadlock` | `error` | Non-reentrant `asyncio.Lock`/`anyio.Lock`/`trio.Lock` re-acquired intra-procedurally or across `self.<method>()` calls. |
| `AV023` | `unbounded-concurrency-gather` | `warning` | Dynamic `asyncio.gather` fan-out over task lists or comprehensions with no `Semaphore`/`CapacityLimiter` bound. |
| `AV024` | `async-lock-order-inversion` | `error` | Inter-procedural AB-BA async lock-order cycle across methods (including `await self.helper()` hops). |
| `AV025` | `cancelled-task-not-awaited` | `warning` | `Task.cancel()` called without awaiting, gathering, or returning the task before the function exits. |
| `AV026` | `asyncio-run-in-async` | `error` | `asyncio.run()`, `anyio.run()`, or `trio.run()` called inside `async def`. |
| `AV027` | `busy-wait-sleep-zero-loop` | `warning` | `while` loop in `async def` yields only via `await sleep(0)` without real I/O. |
| `AV028` | `shield-raw-coroutine` | `warning` | `asyncio.shield()` wraps a raw coroutine call instead of a retained `Task`. |
| `AV029` | `swallowed-cancelled-error` | `warning` | `CancelledError` or `BaseException` handler exits normally without `raise`. |
| `AV030` | `shared-global-mutation-across-await` | `warning` | Module-level mutable global read/checked before `await` and mutated afterward without a lock. |
| `AV031` | `unbounded-async-queue` | `info` | `asyncio.Queue()` instantiated without `maxsize` in a producer/worker loop. |

---

## Configuration (`pyproject.toml` / `asyncvet.toml`)

```toml
[tool.asyncvet]
max-depth = 8
fail-on = "warning"
extend-exclude = ["migrations", "scripts/one_off.py"]
ignore = []
cache-dir = ".asyncvet_cache"
jobs = "auto"
extra-blocking-calls = ["legacy_sdk.sync_request"]
safe-calls = ["custom_fast_helper"]
offload-functions = ["my_app.concurrency.run_blocking"]
per-file-ignores = { "tests/*" = ["AV001", "AV005"] }
```

Inline suppressions use tokenizer-aware comments (comments inside strings never suppress):

```python
legacy_call()  # asyncvet: ignore[AV001]
```

---

## CI & `pre-commit` Integration

### `pre-commit`

Add to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/Ammmae0x/asyncvet
    rev: v1.0.1
    hooks:
      - id: asyncvet
```

### GitHub Actions

```yaml
- uses: Ammmae0x/asyncvet@v1.0.1
  with:
    paths: src
    format: sarif
    output: asyncvet.sarif
```

---

## Real-World Validation

Validated across **20 production Python async repositories** (`2,207` files, `30,378` indexed functions, `0` parse errors, `100%` diagnostic parity across `--jobs 1`, `--jobs auto`, and warm cache, and `0` false positives across `AV026`, `AV028`, `AV029`, `AV030`, `AV031`, and higher-order `taint_flow`; full breakdown and forensic audit in [docs/REAL_WORLD_VALIDATION.md](docs/REAL_WORLD_VALIDATION.md)):

- **18 core async frameworks & libraries (`v0.7.0`–`v1.0.0`)**: Zero `AV026` & `AV029` false positives across all 20 targets; **9/9 verified True Positives** for `AV028` (`textual`, `asyncpg`, `redis-py`, `python-telegram-bot`); **1 verified True Positive** each for `AV030` (`pydantic-ai`), `AV031` (`textual`), and backend cancellation `AV027` (`anyio`).
- **`python-telegram-bot/python-telegram-bot` (`src/telegram/`, 234 files, 1,459 functions)**: `6` `AV001`, `50` `AV002`, `4` `AV006`, `3` `AV007`, `1` `AV016`, `1` true `AV028` (`_jobqueue.py:993`), `0` parse errors.
- **`encode/databases` (`databases/`, 16 files, 204 functions)**: `0` diagnostics, `0` parse errors.

- **`encode/starlette` (`starlette/`, 36 files)** & **`encode/httpx` (`httpx/`, 23 files)**: `0` diagnostics each (`187.0 ms` / `142.1 ms` cold).
- **`omnilib/aiosqlite` (`aiosqlite/`, 10 files)**: `0` library diagnostics; `1` `AV001` + `4` intentional unclosed test fixtures (`AV017`) in `tests/smoke.py`.
- **`modelcontextprotocol/python-sdk` (`src/`, 136 files)**: `2` true `AV008` + `1` true `AV018` reconnect race in `streamable_http.py:980`.
- **`fastapi/fastapi` (`fastapi/`, 54 files)** & **`encode/uvicorn` (`uvicorn/`, 45 files)**: `0` `AV018`–`AV022` false positives (`1` `AV007` in `fastapi`; `1` `AV005` + `8` `AV007` in `uvicorn`).
- **`aio-libs/aiohttp` (`aiohttp/`, 52 files)** & **`agronholm/anyio` (`src/anyio/`, 46 files)**: `1` true sync `AV020` in each (`streams.py:552` `# TODO: Save and await`; `_asyncio.py:2796`), `0` `AV018`/`AV019`/`AV021`/`AV022`.
- **`litestar-org/litestar` (`litestar/`, 308 files)**: `1` true `AV002` (`subprocess_client.py:81`), `0` `AV018`–`AV022`.
- **`pydantic/pydantic-ai` (`pydantic_ai_slim/pydantic_ai/`, 533 files, 10,076 functions)**: `2` true `AV018` (`agent/__init__.py:5341`, `_agent_graph.py:4737`), `1` true sync `AV020` (`_sync_stream.py:161`), `0` `AV013`/`AV015`/`AV017`/`AV019`/`AV021`/`AV022` (`7.51 s` cold -> `4.70 s` `--jobs auto` [`1.60x`]).
- **`Textualize/textual` (`src/textual/`, 247 files)**: `1` true `AV019` unclosed async generator (`src/textual/command.py:1100`), `1` `AV001` + `1` `AV016` busy-wait (`_sleep.py:44`), `7` `AV002`, `0` `AV020`–`AV022`.
- **`strawberry-graphql/strawberry` (`strawberry/`, 258 files)**: `0` `AV001`/`AV002`/`AV015`/`AV017`–`AV022`.
- **`MagicStack/asyncpg` (`asyncpg/`, 22 files)**: `1` textbook `AV018` (`connection.py:164`), `4` true sync `AV020` (`connection.py:1724,1735,1748,1969`), `1` `AV008`, `7` `AV002`, `2` `AV004`, `5` `AV006`, `4` `AV007`.
- **`python-websockets/websockets` (`src/websockets/`, 52 files)**: `0` findings across `AV001`–`AV006` and `AV008`–`AV022`; `6` intentional protocol/nursery `AV007` handlers.
- **`tornadoweb/tornado` (`tornado/`, 77 files, 3,669 functions)** & **`django/channels` (`channels/`, 25 files, 149 functions)**: `1` `AV001`, `1` `AV002`, and `4` `AV007` in `tornado`; `1` `AV007` in `channels`; `0` `AV023`-`AV025`.
- **`redis/redis-py` (`redis/asyncio/`, 24 files, 897 functions)**: `20` `AV006` (`*gather` fan-outs), `4` `AV007`, `0` `AV001`–`AV005` and `0` `AV008`–`AV022`.
- **`sqlalchemy/sqlalchemy` (`lib/sqlalchemy/ext/asyncio/`, 7 files, 282 functions)**: `2` intentional `AV007` greenlet/`__aexit__` guards (`base.py:60,235`), `0` findings across all other 20 rules.

See the official [VS Code extension](editors/vscode/README.md) ([Marketplace](https://marketplace.visualstudio.com/items?itemName=ammmae0x.asyncvet)), [docs/MIGRATION_V1.md](docs/MIGRATION_V1.md), [docs/STABILITY.md](docs/STABILITY.md), [docs/PLUGINS.md](docs/PLUGINS.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/API_REFERENCE.md](docs/API_REFERENCE.md), [docs/ASGI_MIDDLEWARE.md](docs/ASGI_MIDDLEWARE.md), [docs/EDITOR_INTEGRATION.md](docs/EDITOR_INTEGRATION.md), [docs/REAL_WORLD_VALIDATION.md](docs/REAL_WORLD_VALIDATION.md), [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

---

## Known Limitations

- [Custom call rules](docs/PLUGINS.md) distinguish import aliases from shadowing locals. Use a bare call name if the rule should also match receivers whose type is unknown.
- **Static AST Boundaries**: `asyncvet` cannot prove arbitrary runtime object lifetimes across cross-function heap aliases (`AV005`), resolve unannotated `metaclass`/computed `getattr()` targets (`AV002`, though annotated `Protocol`/ABC/FastAPI `Depends`/Litestar `Provide` interfaces are resolved up to `MAX_DISPATCH_FANOUT = 8`), or parse third-party `site-packages` internals (use `extra-blocking-calls` in config).
- **Structured Cancellation Guards (`AV007`)**: A direct `asyncio.current_task().cancelling()` guard, or the single-assignment `(task := asyncio.current_task()) and task.cancelling()` form, can re-raise current-task cancellation while allowing a cancelled child to finish cleanup. AV007 recognizes these forms in a plain `except asyncio.CancelledError` handler. AV007 also recognizes a direct context-manager wrapper that yields from a manager's entry method and re-raises unless the same manager's exit method accepts the caught exception. Broader framework boundaries and indirect exit calls are still checked conservatively; suppress explicitly with `# asyncvet: ignore[AV007]` when intentional.
- **By-Value Imports Under `loop_guard`**: Functions imported by value before guard entry (for example `from time import sleep`) hold their own reference rather than going through `time.sleep`.

---

## Contributing

Contributions are welcome! Browse our categorized [Contributor Roadmap & Good First Issues](docs/GOOD_FIRST_ISSUES.md) and read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup (`uv sync --group dev`), test commands, and architecture guidelines before opening a pull request.

---

## License

Released under the [MIT License](LICENSE).
