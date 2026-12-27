# Troubleshooting

## False Positives on Custom Async Wrappers or Non-Blocking Helpers

If your project wraps a synchronous function in a custom executor helper (e.g., `my_app.pool.run_blocking(fn)`), declare it in `pyproject.toml`:

```toml
[tool.asyncvet]
offload-functions = ["my_app.pool.run_blocking"]
```

If a helper matches a name in `signatures.py` but is verified non-blocking in your codebase, mark it safe globally or suppress a single line:

```toml
[tool.asyncvet]
safe-calls = ["custom_fast_helper"]
```

```python
safe_legacy_call()  # asyncvet: ignore[AV001]
```

## False Positives on `open()` Inside `pytest --asyncvet`

Third-party test helpers or fixture loaders occasionally open local files on the event-loop thread (for example loading fixture JSON files). You can:

1. Pass `--asyncvet-allow-open` while keeping `time.sleep`, `socket`, `subprocess`, `sqlite3`, and task-leak checks active.
2. Or pass `allow_paths=(str(FIXTURES_DIR),)` to `loop_guard(...)`.

## `AV002` Does Not Trace Into Third-Party Installed Packages

By design, `asyncvet` builds its call graph across your project's source files and matches terminal calls against `BLOCKING_SIGNATURES` + `extra-blocking-calls`. It does not parse arbitrary `site-packages` trees for performance and determinism. Add third-party blocking endpoints to `extra-blocking-calls` in `pyproject.toml` or submit a PR adding them to [src/asyncvet/signatures.py](../src/asyncvet/signatures.py).

## Event-Loop Lag Watchdog Sensitivity on Loaded CI Runners

Shared CI VMs can experience brief OS scheduling jitter (5–15ms). When using `--asyncvet-max-lag-ms` in CI, set a realistic threshold (for example `25.0`–`50.0` ms) to catch true synchronous stalls without flaky jitter failures.

## Functions Imported by Value Before `loop_guard()` Activates

Because `AsyncLoopGuard` patches module attributes (`time.sleep`, `builtins.open`, `socket.socket.connect`, `subprocess`, `sqlite3.connect`), code that captured `from time import sleep` prior to entering `loop_guard()` continues holding the original function object. Prefer importing the module (`import time; time.sleep(...)`) in code under test.

## Runtime Cancellation Guards & Intentional ASGI Boundaries (`AV007`)

While `AV007` recognizes deferred post-`try` re-raises (`body_exc = e; ... if body_exc is not None: raise body_exc`) and inter-procedural `-> NoReturn` / `typing.Never` helpers (`self._convert_socket_error(exc)`), it conservatively flags conditional `if (t := asyncio.current_task()) and t.cancelling(): raise` guards and top-level server `except BaseException:` isolation loops. If a handler intentionally isolates cancellation or server errors, add `# asyncvet: ignore[AV007]` with a brief rationale comment. See [docs/REAL_WORLD_VALIDATION.md](REAL_WORLD_VALIDATION.md) for real-world examples.

## Verifying Config, Cache, or `pytest11` Setup

Run `asyncvet doctor` (or `asyncvet doctor --json`) to inspect which config file was discovered, whether keys parsed cleanly, how many rules are enabled, and whether the `pytest11` entry point is registered. To bypass stale cached summaries when debugging rules or plugins, pass `--no-cache`.

## Debugging Editor Integration (`asyncvet lsp`)

If editor diagnostics do not appear when running `asyncvet lsp`, launch the server with `asyncvet lsp --debug` (or point your editor configuration's command arguments to `["lsp", "--debug"]`). All LSP debug messages are written strictly to `stderr` so `stdout` remains pure JSON-RPC 2.0, and unsaved editor buffers never pollute `.asyncvet_cache`. See [docs/EDITOR_INTEGRATION.md](EDITOR_INTEGRATION.md) for Neovim, Helix, Zed, and VS Code configurations.

## Understanding `AV015` (Unawaited Coroutines Stored or Passed Along)

`AV015` tracks coroutine objects created from `async def` functions and bound to locals, attributes, or containers when control flow can leave the function or overwrite the binding without `await`, task scheduling (`create_task`, `ensure_future`, `gather`, `wait`, `TaskGroup.create_task`), returning the coroutine to a caller, or `.close()`. If a custom helper consumes coroutine objects safely, prefer returning the coroutine directly or awaiting it explicitly, or suppress the intentional handoff line with `# asyncvet: ignore[AV015]`.

## Busy-Wait `while` Loops Inside `async def` (`AV016`)

`AV016` flags unbounded `while` loops inside `async def` whose body has no `await`, `async for`, `async with`, or `yield` across any execution path. Bounded progress loops that directly advance a loop-condition cursor (such as `idx += 1`, `.pop()`, or `.popitem()`) or exit cleanly on every iteration are excluded. If an `async def` intentionally delegates condition-variable mutation to a helper method inside a short bounded loop (such as an eviction helper `self._pop(...)`), either yield briefly with `await asyncio.sleep(0)` if the loop can grow large, or annotate with `# asyncvet: ignore[AV016]` and a short rationale.

## Live Event-Loop Stall Tracing (`asyncvet trace`)

Use `asyncvet trace` to catch runtime stalls that only appear under production-like payloads or third-party C/native extensions:

```bash
asyncvet trace --threshold-ms 25 --trace-out stall-trace.json -- your_app.py
```

Open `stall-trace.json` in Chrome (`chrome://tracing`) or Perfetto (`https://ui.perfetto.dev`) to inspect exact stall windows, stack frames, and task-count deltas without installing any extra Python dependencies.

## Handling `AV017` (`unclosed-async-resource`)

`AV017` flags known async network/database resources (`aiohttp.ClientSession`, `httpx.AsyncClient`, `aiosqlite.connect`, `websockets.connect`, `asyncpg.connect`/`create_pool`) created in an `async def` when control flow can exit or overwrite the binding without `async with`, explicit `await resource.close()` / `aclose()`, or ownership escape (`return`, `self.*`, `nonlocal`/`global` assignment). Prefer `async with ... as client:` or `try: ... finally: await client.aclose()`. For intentional unclosed-resource fixtures in test suites, annotate `# asyncvet: ignore[AV017]`.

## Surgical Auto-Fixes (`asyncvet fix` & `--unsafe-fixes`)

Preview proposed edits without modifying files first using:

```bash
asyncvet fix src/ --dry-run --diff
# Opt into UNSAFE recipes (AV001 asyncio.to_thread, AV017 async with):
asyncvet fix src/ --unsafe-fixes --dry-run --diff
```

By default `asyncvet fix` and `asyncvet check --fix` apply strictly `SAFE` transforms (`AV001` `time.sleep` -> `await asyncio.sleep`, `AV011`, `AV015`, trivial `AV007`, and `AV019` `contextlib.aclosing` wrapping). Pass `--unsafe-fixes` explicitly to enable behavior-changing transforms such as `AV001` `asyncio.to_thread(...)` offloading and `AV017` `async with` wrapping. If an expected transform is skipped automatically, check whether `# asyncvet: ignore[...]` / `# noqa: AV...` suppresses that line or whether a local variable/parameter shadows `asyncio` or `aclosing`. A `time.sleep` inside a synchronous generator expression is also left for manual repair, because an `await` there would turn it into an async generator; its first iterable, and generator expressions that are already async, can still be rewritten. All rewrites preserve existing CRLF/LF newlines and inline comments and are validated with `ast.parse()` before atomic replacement.

## Parallel Cold Indexing (`--jobs`) & Restricted Sandboxes

Pass `--jobs auto` (`-j auto`) or configure `jobs = "auto"` in `pyproject.toml` / `asyncvet.toml` to parallelize cold multi-file indexing across CPU cores. Projects with fewer than `48` files automatically stay single-process to avoid spawn overhead. In restricted container sandboxes where `ProcessPoolExecutor` cannot create shared pipes/semaphores (`OSError` / `PermissionError`), `asyncvet` falls back transparently to sequential indexing with identical diagnostic output.

## Handling `AV018` (`shared-state-race-across-await`) & `AV019` (`unclosed-async-generator`)

- **`AV018`**: Flags reading `self.<attr>` (or checking `k in self._cache`) before an `await` without an enclosing async lock (`asyncio.Lock`, `anyio.Lock`, `trio.Lock`, `Semaphore`) and writing back using that stale value afterward, or `self.<attr> += await ...`. Simple state transitions (`self.state = "ready"` after `await`) and single-assignment lazy initialization (`if self._client is None: self._client = await create()`) are intentionally excluded. Guard shared read-modify-write sequences with `async with self._lock:`.
- **`AV019`**: Flags locally created async generators manually stepped with `await anext(gen)` / `await gen.__anext__()` / `await gen.asend(...)` without `async with contextlib.aclosing(gen):`, guaranteed `await gen.aclose()` cleanup, or ownership escape (`return`/`yield`/attribute storage). Normal `async for` loops and function parameters are never flagged.

## Handling `AV020`–`AV022`, Custom Rules & `--warn-unused-ignores`

- **`AV020` (`fire-and-forget-task`)**: Store `create_task()` handles in a strong reference (`tasks.add(task); task.add_done_callback(tasks.discard)`), `await` them on all control-flow paths, or switch to `async with asyncio.TaskGroup() as tg:`.
- **`AV021` (`sync-context-manager-in-async`)**: Replace synchronous `with` blocks (`open()`, `requests.Session()`, `httpx.Client()`, `sqlite3.connect()`, `socket.socket()`) inside `async def` with `aiofiles`, `httpx.AsyncClient`, `aiosqlite`, `asyncio.open_connection()`, or `await asyncio.to_thread(...)`.
- **`AV022` (`async-lock-reentrant-deadlock`)**: Standard `asyncio.Lock`, `anyio.Lock`, and `trio.Lock` are non-reentrant. Release the lock before awaiting `self.<method>()` or extract an unlocked internal `_helper()` method.
- **Custom Rules & Plugins**: Declarative `[[tool.asyncvet.custom_rules]]` rules run strictly via read-only AST inspection. Installed `asyncvet.plugins` entry points require opt-in `--plugins` or `enable-plugins = true`; see [docs/PLUGINS.md](PLUGINS.md).
- **`--warn-unused-ignores`**: Flags stale `# asyncvet: ignore[...]` comments without touching `# noqa` directives from Ruff or Flake8.

## Comparing CI Reports (`asyncvet compare`)

Compare two `asyncvet check --format json` snapshots in pull requests without noise from unrelated line shifts:

```bash
asyncvet compare before.json after.json --format markdown --fail-on-regression
```

If `compare` exits with code `2`, verify both inputs are valid UTF-8 JSON files produced by `asyncvet check --format json`.

## Production Event-Loop Lag Monitoring (`AsyncVetASGIMiddleware`)

`AsyncVetASGIMiddleware` measures actual event-loop scheduling lag (never penalizing pure async `await` wall time or `asyncio.to_thread` work). To avoid telemetry overhead on health probes, pass `exclude_paths=("/healthz", "/metrics")`. See [docs/ASGI_MIDDLEWARE.md](ASGI_MIDDLEWARE.md) for FastAPI, Starlette, Litestar, and raw ASGI integration details.

## Architecture Audit and Suppression Gates

`asyncvet audit --min-score 85` exits `1` when the readiness score is below the threshold. The score is normalized by async function count, so a small project with one deadlock can drop several grades. Use `--format json` in CI to store the score as an artifact, and `--format html` to publish an offline executive scorecard.

`asyncvet suppressions --fail-on-unused` fails on stale `# asyncvet: ignore[...]` comments. `--fail-on-unexplained` fails when a suppression has no `-- reason` or `: reason` suffix. `--max-suppressions N` is a ratchet: lower it after each cleanup so the count can only go down.

If `AV023` or `AV024` reports a site you believe is safe, confirm that the semaphore or limiter is visible in the same function, the awaited coroutine, or the enclosing class, and that every lock acquisition follows one global order. Suppress with a rationale, for example `# asyncvet: ignore[AV024] -- lock order enforced by LockManager`.

## Legacy Adoption with Line-Resilient Baselines & `AV026`–`AV031`

- **Incremental baseline workflow**: Capture pre-existing violations via `asyncvet baseline create src/ --output .asyncvet-baseline.json`, inspect progress with `asyncvet baseline status src/`, and optionally fail CI on fixed debt ready to prune via `--fail-on-stale-baseline`.
- **Higher-order offload wrappers**: Custom wrappers that run synchronous callbacks on worker threads can be registered in `[tool.asyncvet.offload-wrappers]` (or `offload-functions`) in `pyproject.toml` so `taint_flow` (`AV002`) excludes them automatically.
- **`AV026`–`AV031` tips**: `AV026` ignores nested sync inner thread-target functions (`def work(): asyncio.run(...)`); `AV028` resolves immediately when creating a named `Task` first (`task = asyncio.create_task(coro()); await asyncio.shield(task)`); `AV031` allows bounded queues via `asyncio.Queue(maxsize=...)`. See [docs/MIGRATION_V1.md](MIGRATION_V1.md) and [docs/STABILITY.md](STABILITY.md).
