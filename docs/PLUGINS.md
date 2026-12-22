# Custom Rules & Plugins

`asyncvet` supports two extension mechanisms:

1. **Declarative Custom AST Rules** (`[[tool.asyncvet.custom_rules]]`) for flagging internal SDKs, legacy helpers, or forbidden synchronous calls with zero Python code.
2. **Entry-Point Plugins** (`asyncvet.plugins`) for custom Python AST rules implementing the `AsyncVetPlugin` protocol.

Both mechanisms operate strictly on parsed ASTs and `ModuleInfo` / `ProjectIndex` metadata—target `.py` files are never imported or executed.

---

## 1. Declarative Custom Rules (`[[tool.asyncvet.custom_rules]]`)

Define custom rules in `pyproject.toml` under `[[tool.asyncvet.custom_rules]]` (or in `asyncvet.toml` under `[[custom_rules]]`):

```toml
[[tool.asyncvet.custom_rules]]
id = "CORP001"
name = "internal-sync-sdk-call"
severity = "error"
category = "blocking-io"
async_only = true
calls = [
  "internal_sdk.sync_fetch",
  "internal_sdk.BlockingClient.query",
]
message = "Avoid calling blocking internal SDK methods inside async functions."
suggestion = "Use `internal_sdk.async_fetch` or offload via `await asyncio.to_thread(...)`."
```

### Schema Reference

| Field | Required | Type / Values | Default | Notes |
| :--- | :---: | :--- | :--- | :--- |
| `id` | Yes | String matching `^[A-Z]{2,10}\d{3,4}$` | — | Must not collide with reserved built-in `AV\d{3}` / `AV\d{4}` IDs or duplicate another custom rule ID. |
| `name` | Yes | Non-empty string | — | Kebab-case rule slug (e.g. `internal-sync-sdk-call`). |
| `severity` | Yes | `"info"`, `"warning"`, or `"error"` | — | Case-insensitive. |
| `message` | Yes | Non-empty string | — | Diagnostic message emitted when a call matches. |
| `calls` | Yes | Non-empty list of strings | — | Dotted call targets (e.g. `internal_sdk.sync_fetch`) or bare call names. |
| `async_only` | No | Strict boolean (`true` / `false`) | `true` | `async-only` is also accepted. When `true`, only inspects `async def` bodies (excluding nested sync `def`, `class`, and `lambda` scopes). When `false`, checks all functions and module-level code. |
| `suggestion` | No | String | `""` | Optional remediation hint shown alongside diagnostics. |
| `category` | No | `"blocking-io"`, `"concurrency"`, `"cancellation"`, `"task-lifecycle"`, `"event-loop"` | `"blocking-io"` | Maps to `asyncvet.models.Category`. |

### Import Alias & Scope Resolution

`evaluate_custom_rules` resolves direct calls, aliased module imports, aliased symbol imports, relative imports, and simple local constructor bindings without executing target files:

```python
import internal_sdk as sdk
from internal_sdk import sync_fetch as sf


async def handle_request() -> None:
    sf()  # matches internal_sdk.sync_fetch
    sdk.sync_fetch()  # matches internal_sdk.sync_fetch
    client = sdk.BlockingClient()
    client.query("SELECT 1")  # matches internal_sdk.BlockingClient.query
```

Matching is boundary-aligned (`cand == pattern` or `cand.endswith(f".{pattern}")`), so unrelated names like `my_sync_fetch()` will not match `sync_fetch`.

An import alias stops identifying the SDK when a parameter or a local assignment
shadows it. A local name belongs to the whole function, even before its first
assignment. Importing it again or assigning a known alias restores the binding.

```python
async def fetch(sdk):
    sdk.sync_fetch()  # unknown receiver
    from internal_sdk import sync_fetch as call
    call()  # matches internal_sdk.sync_fetch
```

A bare rule such as `sync_fetch` matches the first call by name. The qualified
rule `internal_sdk.sync_fetch` matches only the second. If branches disagree
about an alias, the receiver is unknown after the branch. Resolution uses the
bindings visible at the definition of a nested function. It cannot predict
later changes to a closure or the runtime return type of a factory.

Nested scope boundaries are respected when `async_only = true`:

```python
async def outer() -> None:
    def nested_sync() -> None:
        sdk.sync_fetch()  # Not flagged when async_only = true

    fn = lambda: sdk.sync_fetch()  # Not flagged when async_only = true
```

### Filtering & Inline Suppressions

Custom rules respect `select`, `ignore`, and `per-file-ignores` in `AsyncVetConfig`, as well as tokenizer-safe inline comments:

```python
async def legacy_endpoint() -> None:
    sdk.sync_fetch()  # asyncvet: ignore[CORP001]
    sdk.sync_fetch()  # asyncvet: ignore
```

---

## 2. Entry-Point Plugins (`asyncvet.plugins`)

For structural AST checks that go beyond call-target matching, packages can register plugins under the `"asyncvet.plugins"` entry-point group.

### Plugin Protocol (`asyncvet.plugins.AsyncVetPlugin`)

```python
from collections.abc import Sequence
from asyncvet.models import Category, Diagnostic, Location, RuleSpec, Severity, compute_fingerprint
from asyncvet.plugins import PluginContext, RuleMeta


class NoBarePrintInAsyncPlugin:
    name = "no-bare-print"

    def rules(self) -> Sequence[RuleMeta]:
        return (
            RuleSpec(
                id="DEMO001",
                name="bare-print-in-async",
                severity=Severity.WARNING,
                category=Category.BLOCKING_IO,
                summary="Avoid synchronous print() in async handlers.",
                explanation="Use structured async logging instead of stdout print().",
                bad_example="async def handler(): print('hi')",
                good_example="async def handler(): logger.info('hi')",
            ),
        )

    def analyze_module(self, context: PluginContext) -> Sequence[Diagnostic]:
        tree = context.module.tree
        if tree is None:
            return ()
        diagnostics: list[Diagnostic] = []
        # Inspect `tree` / `context.module` / `context.project_index` (read-only)
        # and append `Diagnostic(...)` instances.
        return diagnostics
```

### Registering via `pyproject.toml`

Entry points may reference either a plugin instance or a zero-argument class/factory:

```toml
[project.entry-points."asyncvet.plugins"]
no_bare_print = "my_asyncvet_plugin:NoBarePrintInAsyncPlugin"
```

### Discovery & Fault Isolation

- `discover_plugins(group="asyncvet.plugins")` returns `(plugins, warnings)`.
- If an entry point fails to import, fails to instantiate, or does not satisfy the `@runtime_checkable` `AsyncVetPlugin` protocol, `asyncvet` records a descriptive warning and continues loading remaining plugins.
- `run_plugins_on_module(plugins, context)` isolates exceptions per plugin per module into `(diagnostics, warnings)` and automatically applies `config.is_rule_enabled(...)` and inline suppressions.
