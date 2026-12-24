"""Inter-procedural call-graph extraction and ASCII, Mermaid, and DOT renderers."""

from __future__ import annotations

import sys
from collections import deque
from dataclasses import dataclass

from asyncvet.callgraph import (
    is_nested_loop_call,
    resolve_blocking_signature,
    resolve_project_callees,
)
from asyncvet.config import AsyncVetConfig
from asyncvet.indexer import FunctionInfo, ProjectIndex


@dataclass(frozen=True, slots=True)
class GraphNode:
    """Single node in a rendered asyncvet call graph."""

    id: str
    label: str
    kind: str  # "async" | "sync" | "blocking"
    location: str | None = None


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """Directed caller -> callee edge in a call graph."""

    source: str
    target: str
    label: str = ""


@dataclass(frozen=True, slots=True)
class CallGraphData:
    """Complete node/edge model and linear chains ready for visualization."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    chains: tuple[tuple[str, ...], ...] = ()
    truncated: bool = False


def _supports_utf8() -> bool:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    return "utf" in encoding.lower()


def _fn_kind(fn: FunctionInfo) -> str:
    return "async" if fn.is_async else "sync"


def _fn_location(fn: FunctionInfo, index: ProjectIndex) -> str:
    return f"{fn.rel_posix}:{fn.line}"


def build_blocking_graph(
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    max_edges: int = 500,
) -> CallGraphData:
    """Build inter-procedural call chains from `async def` entrypoints to blocking sinks."""
    extra_blocking = frozenset(config.extra_blocking_calls)
    safe_calls = frozenset(config.safe_calls)
    max_depth = config.max_depth

    nodes_by_key: dict[str, GraphNode] = {}
    edge_set: dict[tuple[str, str, str], GraphEdge] = {}
    chains: list[tuple[str, ...]] = []
    seen_chains: set[tuple[str, ...]] = set()
    truncated = False

    def _ensure_fn_node(fn: FunctionInfo) -> str:
        key = f"fn:{fn.qualname}"
        if key not in nodes_by_key:
            nodes_by_key[key] = GraphNode(
                id=f"n{len(nodes_by_key)}",
                label=fn.qualname,
                kind=_fn_kind(fn),
                location=_fn_location(fn, index),
            )
        return key

    def _ensure_sink_node(sink_name: str) -> str:
        key = f"sink:{sink_name}"
        if key not in nodes_by_key:
            nodes_by_key[key] = GraphNode(
                id=f"n{len(nodes_by_key)}",
                label=sink_name,
                kind="blocking",
                location=None,
            )
        return key

    def _record_chain(fn_path: tuple[FunctionInfo, ...], sink_name: str) -> None:
        nonlocal truncated
        if max_edges <= 0:
            truncated = True
            return

        # Only create nodes after admitting their connecting edge. Keep
        # shared edges in the chain even when they do not consume budget.
        src_fn = fn_path[0]
        src_key = f"fn:{src_fn.qualname}"
        partial_labels = [src_fn.qualname]
        for dst_fn in fn_path[1:]:
            dst_key = f"fn:{dst_fn.qualname}"
            ek = (src_key, dst_key, "")
            if ek not in edge_set:
                if len(edge_set) >= max_edges:
                    truncated = True
                    break
                _ensure_fn_node(src_fn)
                _ensure_fn_node(dst_fn)
                edge_set[ek] = GraphEdge(
                    source=nodes_by_key[src_key].id,
                    target=nodes_by_key[dst_key].id,
                )
            src_fn, src_key = dst_fn, dst_key
            partial_labels.append(dst_fn.qualname)
        else:
            dst_key = f"sink:{sink_name}"
            ek = (src_key, dst_key, "")
            if ek in edge_set:
                partial_labels.append(sink_name)
            elif len(edge_set) >= max_edges:
                truncated = True
            else:
                _ensure_fn_node(src_fn)
                _ensure_sink_node(sink_name)
                edge_set[ek] = GraphEdge(
                    source=nodes_by_key[src_key].id,
                    target=nodes_by_key[dst_key].id,
                )
                partial_labels.append(sink_name)

        # Emit a full admitted chain, or its connected prefix if truncated.
        # Do not emit one redundant prefix per edge of an untruncated chain.
        if len(partial_labels) > 1:
            label_chain = tuple(partial_labels)
            if label_chain not in seen_chains:
                seen_chains.add(label_chain)
                chains.append(label_chain)

    for async_fn in sorted(
        index.functions.values(), key=lambda f: (f.rel_posix, f.line, f.qualname)
    ):
        if truncated:
            break
        if not async_fn.is_async:
            continue
        mod = index.modules.get(async_fn.module_name)

        # Direct blocking / nested-loop calls inside async_fn
        for call in async_fn.calls:
            if call.is_offloaded:
                continue
            loop_name = is_nested_loop_call(call, index)
            if loop_name is not None:
                if mod is None or not mod.suppressions.is_suppressed(call.line, "AV004"):
                    _record_chain((async_fn,), loop_name)
                continue
            blk = resolve_blocking_signature(call, extra_blocking, safe_calls)
            if blk is not None:
                matched_name, _ = blk
                if mod is None or not mod.suppressions.is_suppressed(call.line, "AV001"):
                    _record_chain((async_fn,), matched_name)
                continue

            if max_depth <= 0:
                continue
            # Transitive BFS through synchronous helpers
            direct_sync = [fn for fn in resolve_project_callees(call, index) if not fn.is_async]
            if not direct_sync:
                continue
            visited: set[str] = {async_fn.qualname}
            queue: deque[tuple[FunctionInfo, tuple[FunctionInfo, ...], int]] = deque()
            for target in direct_sync:
                visited.add(target.qualname)
                queue.append((target, (async_fn, target), 1))

            while queue and not truncated:
                current_fn, path_fns, depth = queue.popleft()
                for sub_call in current_fn.calls:
                    if sub_call.is_offloaded:
                        continue
                    sub_loop = is_nested_loop_call(sub_call, index)
                    if sub_loop is not None:
                        if mod is None or not mod.suppressions.is_suppressed(call.line, "AV004"):
                            _record_chain(path_fns, sub_loop)
                        continue
                    sub_blk = resolve_blocking_signature(sub_call, extra_blocking, safe_calls)
                    if sub_blk is not None:
                        matched_name, _ = sub_blk
                        if mod is None or not mod.suppressions.is_suppressed(call.line, "AV002"):
                            _record_chain(path_fns, matched_name)
                        continue
                    if depth < max_depth:
                        for next_fn in resolve_project_callees(sub_call, index):
                            if next_fn.is_async or next_fn.qualname in visited:
                                continue
                            visited.add(next_fn.qualname)
                            queue.append((next_fn, (*path_fns, next_fn), depth + 1))

    return CallGraphData(
        nodes=tuple(nodes_by_key.values()),
        edges=tuple(edge_set.values()),
        chains=tuple(chains),
        truncated=truncated,
    )


def build_full_graph(
    index: ProjectIndex,
    config: AsyncVetConfig,
    *,
    max_edges: int = 250,
) -> CallGraphData:
    """Build a bounded full project call graph covering project callees and blocking sinks."""
    extra_blocking = frozenset(config.extra_blocking_calls)
    safe_calls = frozenset(config.safe_calls)
    nodes_by_key: dict[str, GraphNode] = {}
    edge_set: dict[tuple[str, str, str], GraphEdge] = {}
    chains: list[tuple[str, ...]] = []
    truncated = False

    def _ensure_fn(fn: FunctionInfo) -> GraphNode:
        key = f"fn:{fn.qualname}"
        if key not in nodes_by_key:
            nodes_by_key[key] = GraphNode(
                id=f"n{len(nodes_by_key)}",
                label=fn.qualname,
                kind=_fn_kind(fn),
                location=_fn_location(fn, index),
            )
        return nodes_by_key[key]

    def _ensure_sink(name: str) -> GraphNode:
        key = f"sink:{name}"
        if key not in nodes_by_key:
            nodes_by_key[key] = GraphNode(
                id=f"n{len(nodes_by_key)}",
                label=name,
                kind="blocking",
                location=None,
            )
        return nodes_by_key[key]

    admitted_keys: set[tuple[str, str, str]] = set()

    for caller in sorted(index.functions.values(), key=lambda f: (f.rel_posix, f.line, f.qualname)):
        if truncated:
            break
        for call in caller.calls:
            targets: list[tuple[str, FunctionInfo | str]] = []
            for callee in resolve_project_callees(call, index):
                targets.append((f"fn:{callee.qualname}", callee))
            loop_name = is_nested_loop_call(call, index)
            if loop_name is not None:
                targets.append((f"sink:{loop_name}", loop_name))
            else:
                blk = resolve_blocking_signature(call, extra_blocking, safe_calls)
                if blk is not None:
                    targets.append((f"sink:{blk[0]}", blk[0]))

            if not targets:
                continue
            edge_lbl = "to_thread" if call.is_offloaded else ""
            src_key = f"fn:{caller.qualname}"
            for dst_key, dst in targets:
                key = (src_key, dst_key, edge_lbl)
                if key in admitted_keys:
                    continue
                if max_edges <= 0 or len(edge_set) >= max_edges:
                    truncated = True
                    break
                src_node = _ensure_fn(caller)
                dst_node = _ensure_sink(dst) if isinstance(dst, str) else _ensure_fn(dst)
                edge_set[(src_node.id, dst_node.id, edge_lbl)] = GraphEdge(
                    source=src_node.id,
                    target=dst_node.id,
                    label=edge_lbl,
                )
                admitted_keys.add(key)
                chains.append((src_node.label, dst_node.label))

    return CallGraphData(
        nodes=tuple(nodes_by_key.values()),
        edges=tuple(edge_set.values()),
        chains=tuple(chains),
        truncated=truncated,
    )


def render_graph_ascii(graph: CallGraphData, *, ascii_only: bool | None = None) -> str:
    """Render *graph* as a concise terminal tree of call chains."""
    if not graph.edges and not graph.chains:
        if graph.truncated:
            return "... (graph output truncated to edge limit)"
        return "No blocking call chains found."
    use_unicode = (not ascii_only) if ascii_only is not None else _supports_utf8()
    arrow = " -> " if not use_unicode else " ──▶ "

    node_kind_by_label = {n.label: n.kind for n in graph.nodes}
    lines: list[str] = []
    if graph.chains:
        for chain in graph.chains:
            formatted_hops = [f"[{node_kind_by_label.get(lbl, 'node')}] {lbl}" for lbl in chain]
            lines.append(arrow.join(formatted_hops))
    else:
        node_by_id = {n.id: n for n in graph.nodes}
        for edge in graph.edges:
            src = node_by_id[edge.source]
            dst = node_by_id[edge.target]
            suffix = f" ({edge.label})" if edge.label else ""
            lines.append(f"[{src.kind}] {src.label}{arrow}[{dst.kind}] {dst.label}{suffix}")
    if graph.truncated:
        lines.append("... (graph output truncated to edge limit)")
    return "\n".join(lines)


def _sanitize_mermaid_label(text: str) -> str:
    return (
        text.replace('"', "'")
        .replace("[", "(")
        .replace("]", ")")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def render_graph_mermaid(graph: CallGraphData) -> str:
    """Render *graph* as a GitHub-ready Mermaid `flowchart LR` diagram."""
    lines = ["flowchart LR"]
    for node in graph.nodes:
        safe = _sanitize_mermaid_label(node.label)
        if node.kind == "blocking":
            lines.append(f'  {node.id}[["[blocking] {safe}"]]')
        elif node.kind == "async":
            lines.append(f'  {node.id}(("[async] {safe}"))')
        else:
            lines.append(f'  {node.id}["[sync] {safe}"]')
    for edge in graph.edges:
        if edge.label:
            lbl = _sanitize_mermaid_label(edge.label)
            lines.append(f'  {edge.source} -->|"{lbl}"| {edge.target}')
        else:
            lines.append(f"  {edge.source} --> {edge.target}")
    if graph.truncated:
        lines.append("  %% Output truncated to maximum edge limit")
    return "\n".join(lines)


def _sanitize_dot_label(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")


def render_graph_dot(graph: CallGraphData) -> str:
    """Render *graph* in Graphviz DOT format."""
    lines = ["digraph asyncvet_callgraph {", "  rankdir=LR;"]
    for node in graph.nodes:
        safe = _sanitize_dot_label(node.label)
        if node.kind == "blocking":
            shape_attrs = 'shape=box, style=filled, color="#d73a49", fillcolor="#ffeef0"'
        elif node.kind == "async":
            shape_attrs = 'shape=ellipse, style=filled, color="#0366d6", fillcolor="#f1f8ff"'
        else:
            shape_attrs = "shape=box, style=rounded"
        lines.append(f'  {node.id} [label="[{node.kind}] {safe}", {shape_attrs}];')
    for edge in graph.edges:
        if edge.label:
            lbl = _sanitize_dot_label(edge.label)
            lines.append(f'  {edge.source} -> {edge.target} [label="{lbl}"];')
        else:
            lines.append(f"  {edge.source} -> {edge.target};")
    if graph.truncated:
        lines.append("  // Output truncated to maximum edge limit")
    lines.append("}")
    return "\n".join(lines)
