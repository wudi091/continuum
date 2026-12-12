from __future__ import annotations

import gc
import json
import re
import secrets
import socket
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from continuum.config import default_cpu_threads
from continuum.domain.models import EventRecord, ReviewClaim
from continuum.inference.devices import Device, python_gpu, server_devices
if TYPE_CHECKING:
    from continuum.engine.model_manager import ModelManager


class InferenceProvider(ABC):
    """Pluggable in-process local inference backend (zero external daemon required)."""

    model_id: str

    @abstractmethod
    def synthesize_narrative(
        self,
        *,
        question: str,
        claims: list[ReviewClaim],
        coverage_gaps: list[str],
        events: list[EventRecord],
    ) -> str:
        ...

    def close(self) -> None:
        """Release in-process model memory when evicted by ModelManager."""
        return None


class RuleOnlyProvider(InferenceProvider):
    """Zero-LLM deterministic provider (<50 ms, zero RAM overhead)."""

    def __init__(self, model_id: str = "rule_only") -> None:
        self.model_id = model_id

    def synthesize_narrative(
        self,
        *,
        question: str,
        claims: list[ReviewClaim],
        coverage_gaps: list[str],
        events: list[EventRecord],
    ) -> str:
        parts: list[str] = [f"问题：{question}"]
        if coverage_gaps:
            parts.append("数据缺口：" + "；".join(coverage_gaps))
        for claim in claims:
            refs = ", ".join(f"[ev:{eid}]" for eid in claim.evidence_event_ids)
            suffix = f" {refs}" if refs else ""
            parts.append(f"- [{claim.status}] {claim.statement}{suffix}")
        if not claims:
            parts.append("- 当前窗口内没有可验证的事件记录。")
        return "\n".join(parts)


class _NoInferenceRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LlamaServerJSONProvider:
    """Use a configured llama.cpp server through the same structured-model interface as GGUF."""

    def __init__(self, endpoint: str, *, model: str = "", api_key: str = "") -> None:
        url = urlsplit(endpoint)
        if url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.fragment:
            raise ValueError("CONTINUUM_SEARCH_ENDPOINT must be an HTTP(S) chat completions URL")
        self._endpoint = endpoint
        self._model = model
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._opener = build_opener(ProxyHandler({}), _NoInferenceRedirect())

    def complete_json(self, messages: list[dict[str, str]], schema: dict[str, Any], *, max_tokens: int) -> str:
        payload = {"messages": messages, "response_format": {"type": "json_object", "schema": schema},
                   "temperature": 0.0, "max_tokens": max_tokens, "stream": False, "cache_prompt": True}
        if self._model:
            payload["model"] = self._model
        request = Request(self._endpoint, data=json.dumps(payload, ensure_ascii=False).encode(), headers=self._headers)
        with self._opener.open(request, timeout=120) as response:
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
        super().__init__(root + "/v1/chat/completions", api_key=key)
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


class LlamaCppGGUFProvider(InferenceProvider):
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
        response = self._llama.create_chat_completion(
            messages=messages,
            response_format={"type": "json_object", "schema": schema},
            temperature=0.0,
            max_tokens=max_tokens,
        )
        return str(response["choices"][0]["message"]["content"])

    def synthesize_narrative(
        self,
        *,
        question: str,
        claims: list[ReviewClaim],
        coverage_gaps: list[str],
        events: list[EventRecord],
    ) -> str:
        if self._llama is None:
            raise RuntimeError(f"Model {self.model_id} has been unloaded.")

        fact_lines: list[str] = []
        for idx, c in enumerate(claims, 1):
            refs = " ".join(f"[ev:{eid}]" for eid in c.evidence_event_ids)
            tag = "已核实结论" if c.status == "supported" else "资料不足(必须拒答)"
            fact_lines.append(f"{idx}. [{tag}] {c.statement} {refs}".strip())
        gap_block = "\n".join(f"- {g}" for g in coverage_gaps) if coverage_gaps else "无"
        facts_block = "\n".join(fact_lines) if fact_lines else "当前窗口内没有可验证记录。"

        system_msg = (
            "你是 Continuum 本机离线复盘助手。请严格按照提供的「已核实事实」回答用户问题，禁止迎合用户问题中的错误前提。\n"
            "要求：\n"
            "1. 每一条已核实事实都必须准确涵盖，数值和升降方向必须与事实完全一致；\n"
            "2. 标注为「资料不足」的项目必须明确回答无法判断趋势；\n"
            "3. 必须原样保留每条事实末尾的 [ev:事件ID] 引用标签，不得编造新的 ID；\n"
            "4. 用简洁自然的中文分点或短段落回复，控制在 150 字以内。"
        )
        user_msg = (
            f"用户问题：{question}\n\n"
            f"已核实事实：\n{facts_block}\n\n"
            f"数据缺口与异步提示：\n{gap_block}\n\n"
            "请直接输出复盘回答："
        )
        resp = self._llama.create_chat_completion(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.05,
            max_tokens=260,
        )
        return str(resp["choices"][0]["message"]["content"]).strip()

    def close(self) -> None:
        if self._llama is not None:
            if hasattr(self._llama, "close"):
                self._llama.close()
            self._llama = None
            gc.collect()


def register_local_gguf_models(
    model_manager: ModelManager,
    models_dir: Path | str,
    *,
    n_ctx: int = 2048,
    n_threads: int | None = None,
    llama_cls: Any | None = None,
) -> list[str]:
    """ComfyUI-style models/llm/*.gguf auto-discovery into ModelManager."""
    from continuum.engine.model_manager import ModelSpec

    llm_dir = Path(models_dir) / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    discovered: list[str] = []

    for gguf_path in sorted(llm_dir.glob("*.gguf")):
        model_id = f"gguf:{gguf_path.stem}"
        file_mb = max(128, int(gguf_path.stat().st_size / (1024 * 1024)))
        # Approximate runtime RAM = file size + KV cache overhead (~300 MB)
        est_ram_mb = file_mb + 300

        def _make_loader(p: Path = gguf_path) -> LlamaCppGGUFProvider:
            return LlamaCppGGUFProvider(
                p, n_ctx=n_ctx, n_threads=n_threads, llama_cls=llama_cls
            )

        model_manager.register(
            ModelSpec(
                model_id=model_id,
                backend="llama_cpp_gguf",
                estimated_ram_mb=est_ram_mb,
                loader=_make_loader,
                unloader=lambda inst: inst.close(),
            )
        )
        discovered.append(model_id)
    return discovered
