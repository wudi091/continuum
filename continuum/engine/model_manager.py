from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    backend: str  # "rule_only" | "ollama" | "onnx"
    estimated_ram_mb: int
    loader: Callable[[], Any]
    unloader: Callable[[Any], None] | None = None


@dataclass
class ModelLifecycleStats:
    loads: int = 0
    unloads: int = 0
    loaded_ids: list[str] = field(default_factory=list)


class ModelManager:
    """ComfyUI-inspired on-demand model lifecycle manager for 16 GB pure-CPU hosts."""

    def __init__(self, max_ram_mb: int = 3072) -> None:
        self.max_ram_mb = max_ram_mb
        self._specs: dict[str, ModelSpec] = {}
        self._loaded: dict[str, Any] = {}
        self._load_order: list[str] = []
        self.stats = ModelLifecycleStats()

    def register(self, spec: ModelSpec) -> None:
        self._specs[spec.model_id] = spec

    def list_models(self) -> list[str]:
        return sorted(self._specs.keys())

    def current_ram_mb(self) -> int:
        return sum(self._specs[mid].estimated_ram_mb for mid in self._loaded)

    def acquire(self, model_id: str) -> Any:
        if model_id not in self._specs:
            raise KeyError(f"Unknown model_id: {model_id}")
        if model_id in self._loaded:
            # Refresh LRU order
            self._load_order.remove(model_id)
            self._load_order.append(model_id)
            return self._loaded[model_id]

        spec = self._specs[model_id]
        if spec.estimated_ram_mb > self.max_ram_mb:
            raise MemoryError(
                f"Model '{model_id}' requires ~{spec.estimated_ram_mb} MB, "
                f"exceeding ModelManager RAM budget ({self.max_ram_mb} MB)."
            )
        # Evict oldest loaded models until RAM budget fits
        while self._load_order and (self.current_ram_mb() + spec.estimated_ram_mb > self.max_ram_mb):
            victim = self._load_order[0]
            self.unload(victim)

        instance = spec.loader()
        self._loaded[model_id] = instance
        self._load_order.append(model_id)
        self.stats.loads += 1
        self.stats.loaded_ids = list(self._load_order)
        return instance

    def unload(self, model_id: str) -> None:
        if model_id not in self._loaded:
            return
        instance = self._loaded.pop(model_id)
        self._load_order.remove(model_id)
        spec = self._specs[model_id]
        if spec.unloader is not None:
            spec.unloader(instance)
        self.stats.unloads += 1
        self.stats.loaded_ids = list(self._load_order)

    def unload_all(self) -> None:
        for mid in list(self._load_order):
            self.unload(mid)
