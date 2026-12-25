# Architecture of `asyncvet`

`asyncvet` combines two complementary verification layers in a single zero-dependency Python package:

1. **Inter-Procedural Static Analyzer** (`asyncvet check`, `asyncvet baseline`)
2. **Runtime Event-Loop & Task-Leak Guard** (`asyncvet.loop_guard`, `pytest --asyncvet`)

---

## High-Level Data Flow

```mermaid
flowchart LR
    Targets["Python Files / Dirs"] --> Discover["discover_python_files (symlink & size guarded)"]
    Discover --> Indexer["AST & Tokenizer Indexer (sequential or --jobs parallel)"]
    Indexer --> CallGraph["BFS Call-Graph Engine (max_depth, cycle-safe)"]
    Indexer --> DirectRules["Intra-Procedural & CFG Rules (AV001, AV003, AV005-AV021, AV023, AV025, intra AV022)"]
    CallGraph --> TransitiveRules["Inter-Procedural Rules (AV002, AV004, AV022, AV024)"]
    DirectRules --> Filter["Config & Baseline Filter"]
    TransitiveRules --> Filter
    Filter --> Formatters["Text | JSON | SARIF 2.1.0 | GitHub | GitLab | JUnit | rdjson | Markdown | HTML | LSP"]
    Filter --> Compare["CI Diff Engine (asyncvet compare)"]
    Filter --> Fixer["Surgical Auto-Fixer (asyncvet fix [--unsafe-fixes])"]
    Runtime["Runtime Guard, ASGI Middleware & Flight Recorder"] --> TraceOut["Pytest Failures | Server-Timing | Perfetto JSON"]
```

---

## Package Modules (`src/asyncvet/`)

| Module | Responsibility |
| :--- | :--- |
| `models.py` | Immutable `Severity`, `Category`, `Location`, `CallHop`, `Diagnostic`, `RuleSpec`, `AnalysisReport`, and SHA-256 `compute_fingerprint`. |
| `signatures.py` | Built-in database of blocking I/O/DNS/subprocess/DB/CPU calls, offload wrappers (`asyncio.to_thread`, `run_in_executor`, `run_in_threadpool`, `sync_to_async`), blocking iterators, sync locks, and nested loop runners. |
| `config.py` | TOML config discovery (`asyncvet.toml`, `.asyncvet.toml`, `pyproject.toml`), `jobs` worker configuration, and `tokenize`-based inline suppression parser (`# asyncvet: ignore[...]`, `# noqa: AVxxx`). |
| `cfg.py` | Lightweight intra-procedural Basic-Block CFG (`BasicBlock`, `ControlFlowGraph`, `build_cfg`) with iterative `elif` flattening, reachability, back-edge detection, `all_paths_terminate`, forward/backward dataflow solvers, exception-edge handling, and `with` / `try ... finally` unwind routing used by `indexer.py`, `analyzer.py`, and `dataflow.py`. |
| `dataflow.py` | CFG-backed concurrency dataflow rules `AV018` (`shared-state-race-across-await`) and `AV019` (`unclosed-async-generator`) with fast single-pass AST pre-gating (`has_v050_rule_hints`), lock/double-checked-lock recognition, lazy-init protection, and `aclosing()`/`aclose()`/escape tracking. |
| `lock_and_fanout_rules.py` | Lazy-gated `AV023` unbounded fan-out, `AV024` inter-procedural AB-BA async lock-order inversion (per-class lock-order graph with transitive `await self.helper()` edges up to 4 hops), and `AV025` cancelled-task-not-awaited tracking. |
| `audit.py` | Async architecture scorecard (`AuditReport`), exact call-graph refactor ROI (`RefactorRecommendation`), module risk ranking (`ModuleRisk`), and `text`/`json`/`markdown`/`html` formatters. |
| `suppressions.py` | Suppression debt governance (`SuppressionAuditReport`): used/unused and explained/unexplained tracking plus CI ratchet gates. |
| `cancel_settlement.py` | CFG path search for `AV025` that follows cancelled tasks through aliases, collections, timed waits, and project coroutines until they are settled. |
| `concurrency_rules.py` | Lazy-gated CFG and inter-procedural concurrency rules `AV020` (`fire-and-forget-task`), `AV021` (`sync-context-manager-in-async`), and `AV022` (`async-lock-reentrant-deadlock`) with cycle-safe `self.<method>()` deadlock chains. |
| `indexer.py` | Read-only `ast.parse` indexer (`index_project`, `index_paths`) supporting `src/` and flat layouts, `__init__.py` re-exports, relative imports, memoized class/Protocol/ABC hierarchy indexes, pre-gated higher-order callbacks (`arg_callables`/`invoked_param_names`), generic container element-type inference (`list`/`dict`/`set`/`tuple`/`Sequence`/`Mapping`), decorator transparency (`wraps`, `@classmethod`, `@staticmethod`, `@dataclass`, `@overload`), FastAPI `Depends` / Litestar `Provide` narrowing, cross-file return types, `@property` resolution, `functools.partial`, offload boundaries, adaptive `--jobs` parallel delegation, and single-module incremental re-indexing (`update_module_in_index`) for LSP edits. |
| `parallel.py` | Windows `spawn`-safe, pure-stdlib `ProcessPoolExecutor` two-stage parallel indexing engine (`index_project_parallel`, `resolve_job_count`, `PARALLEL_MIN_FILES = 48`) transmitting zero AST objects across processes, falling back gracefully on sandbox `OSError`/`PermissionError`, and preserving 100% diagnostic parity with sequential indexing. |
| `cache.py` | Incremental SHA-256-keyed JSON AST/summary cache (`CACHE_SCHEMA_VERSION = "2.11"`) with atomic writes and config- and custom-rule-hash invalidation. POSIX file identity can skip source reads during cache lookup. |
| `callgraph.py` | Reverse-reachability pre-filtered BFS over direct, inherited, bounded `Protocol`/`ABC` `[impl]`, higher-order callback (`taint_flow.py`), and `async def` call chains, plus reverse-call-graph transitive impact discovery (`compute_impacted_scope`) for `--changed-since` and LSP `didSave`. |
| `taint_flow.py` | Inter-procedural higher-order callable and `functools.partial`/`lambda` taint engine resolving callable-invoking sync parameters while excluding async offload primitives (`asyncio.to_thread`, `run_in_executor`, `anyio`/`trio` `run_sync`). |
| `v1_rules.py` | Lazy-gated `v1.0.0` flagship rules `AV026`–`AV031` covering nested loop runners, `sleep(0)` spin loops, unretained `asyncio.shield` coroutines, `CancelledError` swallowing, module-global races across `await`, and unbounded `asyncio.Queue` loops. |
| `stability.py` | Formal `v1.0.0` rule stability contract (`stable`, `preview`, `deprecated`), `since_version`, categories, and canonical alias resolution (`resolve_rule_id`) across all 31 active rules. |
| `exporters.py` | Enterprise CI platform formatters: GitLab Code Quality JSON, XML 1.0 hardened JUnit XML (`--format junit`), and Reviewdog `rdjson` (`--format rdjson`). |
| `html_report.py` | Self-contained, zero-CDN interactive engineering HTML dashboard combining `audit.py`, `suppressions.py`, client-side search/severity/rule/grouping filters, code snippets, and expandable call chains with `html.escape(..., quote=True)` XSS hardening. |
| `graph.py` | Inter-procedural blocking-chain and bounded full-project call-graph extraction with ASCII, Mermaid, and Graphviz DOT renderers. |
| `lsp.py` | Zero-dependency JSON-RPC 2.0 `stdio` Language Server (`16 MiB` bounded framing, `file://` URI normalization, UTF-16 byte/column conversion, persistent `ProjectIndex`, sub-second incremental `didOpen`/`didChange`, `codeActionProvider` quick fixes, `documentSymbolProvider`, `workspaceSymbolProvider`, `callHierarchyProvider`, `DiagnosticTag.Unnecessary` for stale ignores, `hover`, `inlayHint`, `codeLens`, and `executeCommand`). |
| `rules.py` | Canonical registry of all 31 built-in rules `AV001`–`AV031` metadata, explanations, suppression snippets, and before/after examples. |
| `analyzer.py` | Runs all 31 static rules plus custom rules, opt-in plugins, higher-order taint, and `--warn-unused-ignores` tracking against the `ProjectIndex`, then applies suppressions/baselines and returns sorted diagnostics. |
| `git_diff.py` | Pure-stdlib unified diff parser (`git diff -U0`) with strict ref validation (flag-injection safe) and reverse call-graph impact filtering (`impact`, `files`, `lines`) for `--since` and `--staged`. |
| `plugins.py` | Safe AST-only declarative custom call rules (`[[tool.asyncvet.custom_rules]]`) and isolated `importlib.metadata` entry-point plugin SDK (`AsyncVetPlugin`). |
| `stats.py` | Codebase health analytics (`compute_project_stats`, `ProjectStats`, `BlockingHotspot`) aggregating async ratio, call depth, top sync-helper & sink hotspots, and suppression density. |
| `fixer.py` | Surgical format-preserving AST auto-fixer (`TextEdit`, `FileFixResult`, `FixReport`, `apply_text_edits`, `fix_paths`) with UTF-8 byte-to-char span mapping, CRLF/comment/suppression preservation, shadowed-name guards, `SAFE`-only defaults with opt-in `--unsafe-fixes`, `ast.parse` pre-write validation, `difflib.unified_diff` previews, and atomic `os.replace` writes. |
| `fix_recipes.py` | Extensible `FixSafety.SAFE` / `FixSafety.UNSAFE` surgical recipe pack implementing `AV019` `contextlib.aclosing` wrapping (`SAFE`), `AV001` `await asyncio.to_thread(...)` offloading (`UNSAFE`), and `AV017` `async with` resource wrapping (`UNSAFE`) with precedence-safe spans and deduplicated import insertion. |
| `baseline.py` | Line-number-resilient 64-char SHA-256 baseline writer/reader and status engine (`BaselineFile`, `BaselineEntry`, `BaselineStatusReport`, `asyncvet baseline create|status`). |
| `report_diff.py` | CI audit diff & regression comparison engine (`compare_report_files`, `compare_reports`, `ComparisonReport`) using structural multiset fingerprint matching resilient to line shifts, with terminal text, PR Markdown, JSON, and XSS-hardened offline HTML diff formatters. |
| `formatters.py` | Text (with `cp1252`-safe ASCII fallback), JSON, SARIF 2.1.0 (with `codeFlows` / `threadFlows`), escaped GitHub Actions annotations, GitLab Code Quality JSON, PR-ready Markdown tables, standalone XSS-hardened HTML reports, and `--statistics` summaries. |
| `guard.py` | Thread- and `ContextVar`-scoped runtime stdlib patching (`time.sleep`, `open`, blocking `socket.connect`, synchronous `socket.getaddrinfo`/`gethostbyname`/`gethostbyaddr`, `subprocess`, `sqlite3.connect`, `BaseEventLoop.create_task`) using dynamic `_SAVED_ORIGINALS`, context-scoped task-leak tracker, and periodic lag watchdog. |
| `middleware.py` | Zero-dependency ASGI 3.0 event-loop guard & lag middleware (`AsyncVetASGIMiddleware`, `RequestStallReport`, `ASGIStats`) measuring actual loop scheduling lag (never async wait time), injecting `Server-Timing` / `X-AsyncVet-Loop-Lag-Ms` headers, capturing culprit stacks, and maintaining a bounded stall ring buffer (`deque(maxlen=100)`). |
| `profiler.py` | Zero-dependency runtime event-loop stall flight recorder (`EventLoopTracer`, `trace_loop`, `StallEvent`, `HotspotStat`, `TraceReport`) and Chrome DevTools / Perfetto JSON trace exporter. |
| `_trace_runner.py` | Target script/`-m` subprocess bootstrap executed by `asyncvet trace` with saved/restored `sys.path`, target-dir path insertion, and exception flush handling to attach `EventLoopTracer` to newly created event loops. |
| `pytest_plugin.py` | `pytest11` entry point registering `--asyncvet` CLI options, `asyncvet` / `no_asyncvet` markers, `asyncvet_guard` fixture, and coroutine test wrappers. |
| `cli.py` | Argument parser and subcommand dispatch (`check` including `--since`/`--staged`/`--diff-scope`/`--warn-unused-ignores`/`--plugins`/`--jobs`/`--fix`/`--unsafe-fixes`/`--diff`, `stats`, `compare`, `fix`, `baseline`, `rules`, `explain`, `graph`, `lsp`, `trace`, `init`, `doctor`). |

---

## Design Principles & Invariants

1. **Read-Only Static Analysis**: Target files are parsed via `ast.parse()` and `tokenize.generate_tokens()`, never imported or executed.
2. **Thread-Scoped Runtime Guards**: `AsyncLoopGuard` records `threading.get_ident()` on activation so work legitimately offloaded via `asyncio.to_thread()` or worker threads (`aiosqlite`) runs unblocked while accidental calls on the event-loop thread fail fast.
3. **Guaranteed Unpatching**: `__aexit__` and `__exit__` always restore original stdlib callables in a `finally` block before raising `TaskLeakError` or `EventLoopLagError`.
4. **Zero Runtime Dependencies**: Pure Python 3.11+ standard library eliminates dependency conflicts in downstream projects.

---

## License Evaluation (MIT vs. Apache-2.0)

`asyncvet` uses the **MIT License** rather than Apache-2.0:
- `asyncvet` is a pure-Python developer verification CLI, `pytest` plugin, and library. Downstream teams expect to add dev/test dependencies without patent-clause review friction or license-compatibility audits against GPLv2/MIT/BSD ecosystems.
- MIT is universally recognized as an OSI-approved permissive license accepted by foundations, enterprises, and Anthropic's Claude for Open Source eligibility rules.

---

## Security Architecture & Threat Model

1. **Untrusted Repository Scanning**: `asyncvet` never imports, compiles to bytecode execution, or runs `eval()`/`exec()` on analyzed files. Only `ast.parse()` and `tokenize.generate_tokens()` operate on UTF-8 source text.
2. **Denial-of-Service & Filesystem Safety**:
   - `discover_python_files` enforces `is_relative_to(resolved_root)` so symlinks escaping the scanned project root are skipped, and tracks resolved directory realpaths (`visited_dirs`) to prevent infinite symlink loops.
   - Files larger than `max_file_size_bytes` (default `2 MiB`) are skipped with a recorded parse warning rather than exhausting memory on generated code.
   - `find_transitive_blocking_calls` tracks a per-query `visited` set and enforces `max_depth` (default `8`) to bound cyclic call graphs in `O(V + E)` time.
3. **CI & HTML Output Safety**: `format_github` escapes `%`, `\r`, `\n`, `:`, and `,` so source expressions cannot inject unintended GitHub Actions workflow commands; `format_html` escapes every dynamic path, rule ID, message, snippet, and call-hop field via `html.escape(..., quote=True)` and uses static `dataset.*` DOM event handlers to defend against stored/reflected XSS.
4. **Atomic Auto-Fix Validation (`fixer.py`)**: Every modified buffer is validated with `ast.parse()` before being written via temporary file + `os.replace()`, skipping shadowed names, inline-suppressed lines, and unsupported dynamic targets.
5. **Zero Third-Party Runtime Dependencies**: Reduces supply-chain attack surface to zero external packages at runtime.

---

## Explicit Limitations

- **Custom calls**: The AST visitor collects function locals before resolving calls and tracks imports, assignments and simple constructor bindings in source order. It keeps a qualified target only when alternative bindings agree. It does not simulate arbitrary call order or loop iterations. Custom diagnostics are recomputed from the AST on cache hits.
- **Task Lifetime (`AV005`)**: Static analysis inspects local bindings, mutually exclusive `If`/`Match` branches, loop overwrites, collections, `TaskGroup` managers, and `add_done_callback(discard)` patterns within the enclosing scope; arbitrary cross-module heap aliasing cannot be proven statically.
- **Dynamic Dispatch & Fan-out**: Unannotated structural interfaces exceeding `MAX_DISPATCH_FANOUT = 8`, metaclasses, and computed `getattr` targets are outside static call-graph guarantees.
- **Source cache validation**: The POSIX fast path matches the absolute source path, device, inode, size, modification time, and status-change time. Both timestamps must be at least two seconds old when captured and checked. The cache verifies the open file identity before and after reading, and rechecks the path before accepting a metadata hit. When the identity is unavailable, recent, or differs, asyncvet reads and hashes the source. This includes Windows, where Python's historical `st_ctime_ns` reports creation time. Matching hashes still reuse cached analysis. A parallel worker that needs to reopen a source file between stages verifies the hash before using the first stage's summaries. If the bytes changed, indexing retries in serial.
- **No `pickle`/`marshal` or Shell Execution**: Incremental caching uses pure JSON (`cache.py`), and `--changed-since` validates git refs strictly against leading-dash flag injection before invoking `git` without a shell.
- **Runtime Guard Pre-Bound References**: `AsyncLoopGuard` dynamically saves and restores active stdlib module attributes; callables imported by value (`from time import sleep`) before guard activation bypass module-attribute patches.

---

## Versioning, Backward Compatibility & Extensibility

- **Semantic Versioning**: Follows SemVer (`MAJOR.MINOR.PATCH`). Permanent rule IDs (`AV001`–`AV031`) will never be silently reassigned; behavior tightening or deprecations happen across `MINOR` releases with migration notes in `CHANGELOG.md`.
- **Schema Stability**: JSON (`schema_version = "1.0"`), deterministic `.asyncvet-baseline.json` fingerprints, and SARIF 2.1.0 outputs remain backward compatible across `0.1.x` and `1.x`.
- **Extensibility**: Users can extend blocking signatures (`extra-blocking-calls`), allowlist vetted functions (`safe-calls`), and register custom thread-offload helpers (`offload-functions`) directly in `pyproject.toml` without modifying source code.
