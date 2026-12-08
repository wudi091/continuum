from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, Field


class NodeRef(BaseModel):
    """Reference to another node's output in the DAG."""

    from_node: str
    output_key: str | None = None


class NodeSpec(BaseModel):
    node_id: str
    node_type: str
    inputs: dict[str, Any] = Field(default_factory=dict)


class DAGWorkflow(BaseModel):
    workflow_id: str
    archive_version: int
    nodes: list[NodeSpec]


@dataclass
class ExecutionTrace:
    workflow_id: str
    archive_version: int
    executed_nodes: list[str] = field(default_factory=list)
    cache_hits: list[str] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)


def _canonical_json(obj: Any) -> str:
    def _default(val: Any) -> Any:
        if isinstance(val, BaseModel):
            return val.model_dump(mode="json")
        if hasattr(val, "isoformat"):
            return val.isoformat()
        raise TypeError(f"Unserializable type in DAG cache key: {type(val)!r}")

    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=_default)


class NodeRegistry:
    """ComfyUI-style plugin registry for Continuum DAG nodes."""

    def __init__(self) -> None:
        self._handlers: dict[str, Callable[..., Any]] = {}

    def register(self, node_type: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self._handlers[node_type] = fn
            return fn

        return _decorator

    def get(self, node_type: str) -> Callable[..., Any]:
        if node_type not in self._handlers:
            raise KeyError(f"Unregistered DAG node type: {node_type}")
        return self._handlers[node_type]

    def list_types(self) -> list[str]:
        return sorted(self._handlers.keys())


class NodeCache:
    """Content-addressed node cache keyed by (node_type, archive_version, inputs_hash)."""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}

    @staticmethod
    def make_key(node_type: str, archive_version: int, resolved_inputs: dict[str, Any]) -> str:
        payload = _canonical_json(
            {
                "node_type": node_type,
                "archive_version": archive_version,
                "inputs": resolved_inputs,
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> tuple[bool, Any]:
        if key in self._store:
            return True, self._store[key]
        return False, None

    def put(self, key: str, value: Any) -> None:
        self._store[key] = value

    def clear(self) -> None:
        self._store.clear()


class DAGExecutor:
    """Topological DAG executor with lazy content-addressed node caching."""

    def __init__(self, registry: NodeRegistry, cache: NodeCache | None = None) -> None:
        self.registry = registry
        self.cache = cache if cache is not None else NodeCache()

    def run(self, workflow: DAGWorkflow, context: dict[str, Any] | None = None) -> ExecutionTrace:
        ctx = context or {}
        node_map = {n.node_id: n for n in workflow.nodes}
        order = self._topo_sort(workflow.nodes)

        trace = ExecutionTrace(
            workflow_id=workflow.workflow_id,
            archive_version=workflow.archive_version,
        )

        for nid in order:
            spec = node_map[nid]
            resolved_inputs = self._resolve_inputs(spec.inputs, trace.outputs)
            cache_key = self.cache.make_key(
                spec.node_type, workflow.archive_version, resolved_inputs
            )
            hit, cached_val = self.cache.get(cache_key)
            if hit:
                trace.cache_hits.append(nid)
                trace.outputs[nid] = cached_val
                continue

            handler = self.registry.get(spec.node_type)
            result = handler(
                inputs=resolved_inputs,
                archive_version=workflow.archive_version,
                context=ctx,
            )
            self.cache.put(cache_key, result)
            trace.executed_nodes.append(nid)
            trace.outputs[nid] = result

        return trace

    @staticmethod
    def _resolve_inputs(raw_inputs: dict[str, Any], outputs: dict[str, Any]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for k, v in raw_inputs.items():
            if isinstance(v, dict) and "from_node" in v:
                ref = NodeRef.model_validate(v)
                upstream = outputs[ref.from_node]
                resolved[k] = upstream[ref.output_key] if ref.output_key else upstream
            elif isinstance(v, NodeRef):
                upstream = outputs[v.from_node]
                resolved[k] = upstream[v.output_key] if v.output_key else upstream
            else:
                resolved[k] = v
        return resolved

    @staticmethod
    def _topo_sort(nodes: list[NodeSpec]) -> list[str]:
        deps: dict[str, set[str]] = {}
        for n in nodes:
            n_deps: set[str] = set()
            for v in n.inputs.values():
                if isinstance(v, dict) and "from_node" in v:
                    n_deps.add(str(v["from_node"]))
                elif isinstance(v, NodeRef):
                    n_deps.add(v.from_node)
            deps[n.node_id] = n_deps

        order: list[str] = []
        remaining = {n.node_id for n in nodes}
        while remaining:
            ready = sorted(nid for nid in remaining if deps[nid].issubset(order))
            if not ready:
                raise ValueError(f"Cycle or missing dependency detected in DAG: {remaining}")
            for nid in ready:
                order.append(nid)
                remaining.remove(nid)
        return order
