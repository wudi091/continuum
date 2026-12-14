from __future__ import annotations

import gc
import json
import os
import re
import secrets
import socket
import subprocess
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from continuum.config import default_cpu_threads
from continuum.inference.devices import Device, python_gpu, server_devices


class _NoInferenceRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _should_use_grammar(model_name: str = "", override: bool | None = None) -> bool:
    if override is not None:
        return override
    env = os.environ.get("CONTINUUM_JSON_GRAMMAR", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    # Dedicated fine-tuned planner GGUFs emit exact schema JSON natively; skipping llama.cpp's
    # per-token GBNF grammar mask yields a 5x-10x speedup on low-power ARM64 SBCs while Pydantic
    # still validates every field strictly in Python.
    return "planner" not in model_name.lower()


class LlamaServerJSONProvider:
    """Use a configured llama.cpp server through the same structured-model interface as GGUF."""

    def __init__(self, endpoint: str, *, model: str = "", api_key: str = "", use_grammar: bool | None = None) -> None:
        url = urlsplit(endpoint)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.fragment:
            raise ValueError("CONTINUUM_SEARCH_ENDPOINT must be an HTTP(S) chat completions URL")
        self._endpoint = endpoint
        self._model = model
        self._use_grammar = _should_use_grammar(model, use_grammar)
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._opener = build_opener(ProxyHandler({}), _NoInferenceRedirect())

    def complete_json(self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int) -> str:
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0, "max_tokens": max_tokens, "stream": False, "cache_prompt": True,
        }
        if self._use_grammar:
            payload["response_format"] = {"type": "json_object", "schema": schema}
        if self._model:
            payload["model"] = self._model
        request = Request(self._endpoint, data=json.dumps(payload, ensure_ascii=False).encode(), headers=self._headers)
        with self._opener.open(request, timeout=300) as response:
            data = json.load(response)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("The inference server did not return a structured completion") from exc
        if not isinstance(content, str):
            raise RuntimeError("The inference server returned invalid content")
        return content

    def close(self) -> None:
        self._opener.close()


class ManagedLlamaServer(LlamaServerJSONProvider):
    """Own a loopback-only llama.cpp process for one installed model."""

    def __init__(self, executable: Path, model_path: Path, *, device: Device = "cpu") -> None:
        self.device = "gpu" if device != "cpu" and server_devices(executable) else "cpu"
        if device == "gpu" and self.device != "gpu":
            raise RuntimeError("llama-server 没有可用的 GPU。")
        self.offloaded_layers = None
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        root = f"http://127.0.0.1:{port}"
        key = secrets.token_urlsafe(24)
        super().__init__(root + "/v1/chat/completions", api_key=key, use_grammar=_should_use_grammar(model_path.name))
        self._process = subprocess.Popen(
            [str(executable), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(port),
             "--api-key", key, "--offline", "--no-webui", "--reasoning", "off", "--parallel", "1",
             "--ctx-size", "4096", "--batch-size", "256", "--threads", str(default_cpu_threads()),
             "--verbosity", "4", "--gpu-layers", "999" if self.device == "gpu" else "0"],
            cwd=executable.parent,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        # Drain logs continuously so that a full pipe cannot stall inference. Retain only the layer count.
        self._logs = Thread(target=self._read_layers, name="llama-device", daemon=True)
        self._logs.start()
        try:
            health = Request(root + "/health", headers={"Authorization": f"Bearer {key}"})
            deadline = monotonic() + 180
            while monotonic() < deadline:
                code = self._process.poll()
                if code is not None:
                    raise RuntimeError(f"llama-server 启动失败（退出码 {code}）。")
                try:
                    with self._opener.open(health, timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            if self.device == "gpu" and self.offloaded_layers == 0:
                                raise RuntimeError("模型未能将计算层加载至 GPU。")
                            return
                except (OSError, ValueError, AttributeError):
                    pass
                sleep(0.2)
            raise RuntimeError("模型加载超时。")
        except BaseException:
            self.close()
            raise

    def _read_layers(self) -> None:
        with self._process.stdout as stream:
            for line in stream:
                if match := re.search(rb"offloaded (\d+)(?:/\d+)? layers", line):
                    self.offloaded_layers = int(match[1])

    def is_alive(self) -> bool:
        return self._process.poll() is None

    def close(self) -> None:
        super().close()
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._logs.join(timeout=1)


class LlamaCppGGUFProvider:
    """In-process GGUF loader with optional llama.cpp GPU offload."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        n_ctx: int = 2048,
        n_threads: int | None = None,
        n_batch: int | None = None,
        llama_cls: Any | None = None,
        device: Device = "auto",
    ) -> None:
        self.model_path = Path(model_path)
        self.model_id = f"gguf:{self.model_path.stem}"
        self._use_grammar = _should_use_grammar(self.model_path.name)
        self.n_ctx = n_ctx
        self.n_threads = n_threads if n_threads is not None else default_cpu_threads()
        self._llama: Any = None
        self.device = "gpu" if device != "cpu" and python_gpu() else "cpu"
        if device == "gpu" and self.device != "gpu":
            raise RuntimeError("当前 llama-cpp-python 不支持 GPU 卸载。")

        if llama_cls is None:
            try:
                from llama_cpp import Llama  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "llama-cpp-python is not installed. Install with `pip install llama-cpp-python` "
                    "to run local .gguf models in-process without Ollama."
                ) from exc
            llama_cls = Llama

        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        options = dict(model_path=str(self.model_path), n_ctx=self.n_ctx, n_threads=self.n_threads, verbose=False)
        if n_batch is not None:
            options["n_batch"] = n_batch
        try:
            self._llama = llama_cls(n_gpu_layers=-1 if self.device == "gpu" else 0, **options)
        except (OSError, RuntimeError, ValueError, MemoryError):
            if device != "auto" or self.device != "gpu":
                raise
            self.device = "cpu"
            self._llama = llama_cls(n_gpu_layers=0, **options)

    def complete_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int,
    ) -> str:
        if self._llama is None:
            raise RuntimeError(f"Model {self.model_id} has been unloaded.")
        kwargs: dict[str, Any] = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if self._use_grammar:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        response = self._llama.create_chat_completion(**kwargs)
        return str(response["choices"][0]["message"]["content"])

    def close(self) -> None:
        if self._llama is not None:
            if hasattr(self._llama, "close"):
                self._llama.close()
            self._llama = None
            gc.collect()
