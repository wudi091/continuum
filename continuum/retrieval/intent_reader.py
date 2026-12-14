"""Local/external JSON-structured model runtime wrapper for Continuum search."""

from __future__ import annotations

import logging
import os
from http.client import HTTPException
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from continuum.inference import devices
from continuum.inference.devices import Device
from continuum.inference.providers import LlamaCppGGUFProvider, LlamaServerJSONProvider, ManagedLlamaServer


class SearchModel(Protocol):
    def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int,
    ) -> str | dict[str, Any]: ...

    def close(self) -> None: ...


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


class SearchIntentReader:
    """Manage a structured-JSON model (local GGUF, llama-server, or external endpoint)."""

    def __init__(self, model: SearchModel | Path, *, server: Path | None = None, device: Device = "auto") -> None:
        self._path = model if isinstance(model, Path) else None
        self._model: SearchModel | None = None if isinstance(model, Path) else model
        self._server = server
        self.preference = device
        self.fallback: str | None = None
        self._lock = Lock()

    @property
    def runtime(self) -> str:
        if self._path is None:
            return "external"
        return "llama-server" if self._server else "llama-cpp-python"

    @property
    def device(self) -> str | None:
        return getattr(self._model, "device", None)

    @property
    def offloaded_layers(self) -> int | None:
        return getattr(self._model, "offloaded_layers", None)

    @property
    def file_name(self) -> str | None:
        if self._path is not None:
            return self._path.name
        return getattr(self._model, "file_name", None)

    @classmethod
    def discover(cls, models_dir: Path) -> SearchIntentReader | None:
        configured = os.environ.get("CONTINUUM_SEARCH_MODEL", "").strip()
        endpoint = os.environ.get("CONTINUUM_SEARCH_ENDPOINT", "").strip()
        if endpoint:
            return cls(LlamaServerJSONProvider(
                endpoint, model=configured, api_key=os.environ.get("CONTINUUM_SEARCH_API_KEY", ""),
            ))
        directory = models_dir / "llm"
        if configured:
            model = directory / Path(configured).expanduser()
            if not model.is_file():
                logging.getLogger(__name__).warning("Configured search GGUF file is unavailable")
                return None
        else:
            dedicated = sorted(directory.glob("*planner*.gguf"))
            preferred = directory / "qwen2.5-3b-instruct-q4_k_m.gguf"
            model = (
                dedicated[0]
                if dedicated
                else (preferred if preferred.is_file() else min(directory.glob("*.gguf"), default=None))
            )
            if model is None:
                return None
        runtime, server, _ = devices.llama_runtime(models_dir)
        return cls(model, server=server) if runtime else None

    def _open(self, device: Device) -> SearchModel:
        if self._server:
            return ManagedLlamaServer(self._server, self._path, device=device)
        return LlamaCppGGUFProvider(self._path, n_ctx=4096, n_batch=256, device=device)

    def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int,
    ) -> str | dict[str, Any] | None:
        with self._lock:
            if self._path is None and self._model is None:
                return None
            device = self.preference
            if self._path and device == "auto":
                gpu = devices.server_devices(self._server) if self._server else devices.python_gpu()
                device = "gpu" if gpu and not self.fallback else "cpu"
            while True:
                try:
                    if self._model is None:
                        self._model = self._open(device)
                    return self._model.complete_json(messages, schema, max_tokens=max_tokens)
                except (ImportError, OSError, HTTPException, RuntimeError, ValueError, MemoryError) as exc:
                    logging.getLogger(__name__).warning("Structured search inference failed (%s)", type(exc).__name__)
                    keep_alive = (
                        isinstance(exc, TimeoutError)
                        and self._model is not None
                        and getattr(self._model, "is_alive", lambda: False)()
                        and (self.preference != "auto" or device != "gpu")
                    )
                    if self._path is not None and self._model is not None and not keep_alive:
                        self._model.close()
                        self._model = None
                    if self.preference != "auto" or device != "gpu":
                        return None
                    self.fallback = "GPU 加载或推理失败，已改用 CPU。"
                    device = "cpu"

    def close(self) -> None:
        with self._lock:
            if self._model is not None:
                self._model.close()
                self._model = None
