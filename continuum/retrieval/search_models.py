from __future__ import annotations

import json
import logging
import os
import re
import shutil
from collections.abc import Callable
from contextlib import closing
from hashlib import file_digest, sha256
from http.client import HTTPException
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from typing import Any
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from continuum.inference.devices import Device, llama_runtime
from continuum.retrieval.intent_reader import SearchIntentReader, SearchModel, _object
from continuum.retrieval.structured_runtime import StructuredPlanner


_LOG = logging.getLogger(__name__)
_SHARD = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", re.IGNORECASE)
_HF_COMPONENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,179}")
_HF_DOWNLOAD_HOSTS = {
    "huggingface.co", "cdn-lfs.huggingface.co", "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co",
    "cdn-lfs-eu-1.hf.co", "cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co",
}
_CONFIGURED = "configured"
_CATALOG = {
    f"https://modelscope.cn/models/Qwen/Qwen2.5-{size}B-Instruct-GGUF/resolve/master/qwen2.5-{size}b-instruct-q4_k_m.gguf":
        {"name": f"Qwen2.5 {size}B Instruct · Q4_K_M", "bytes": length, "sha256": digest}
    for size, length, digest in (
        ("0.5", 491400032, "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
        ("1.5", 1117320736, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
        ("3", 2104932768, "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"),
    )
}


class SearchModelError(ValueError):
    pass


def _shards(name: str) -> list[str]:
    split = _SHARD.fullmatch(name)
    if split is None:
        return [name]
    stem, index, count = split.groups()
    total = int(count)
    if not 1 <= int(index) <= total <= 128:
        raise SearchModelError("GGUF 分片编号无效。")
    return [f"{stem}-{i:05d}-of-{count}{name[-5:]}" for i in range(1, total + 1)]


def _download_sources(link: str) -> dict[str, str]:
    url = urlsplit(link.strip())
    parts = [unquote(part) for part in url.path.removeprefix("/").split("/")]
    host = url.netloc.lower().removesuffix(":443")
    if host == "modelscope.cn" and parts[0] == "models":
        parts.pop(0)
    if (url.scheme != "https" or host not in {"huggingface.co", "modelscope.cn"}
            or len(parts) < 5 or parts[2] not in {"resolve", "blob"}
            or not all(_HF_COMPONENT.fullmatch(part) and not part.endswith(".") for part in parts)
            or not parts[-1].lower().endswith(".gguf") or PureWindowsPath(parts[-1]).is_reserved()):
        raise SearchModelError("请输入公开的魔搭或 Hugging Face 仓库的 .gguf 文件链接。")
    parts[2] = "resolve"
    if host == "modelscope.cn":
        base = "https://modelscope.cn/models/" + "/".join(parts[:-1])
        return {name: f"{base}/{name}" for name in _shards(parts[-1])}
    base = "https://huggingface.co/" + "/".join(parts[:-1])
    return {name: f"{base}/{name}?download=true" for name in _shards(parts[-1])}


class _WeightRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.netloc.lower()
        if url.scheme != "https" or not (host in _HF_DOWNLOAD_HOSTS or host == "modelscope.cn"
                                         or re.fullmatch(r"cdn-lfs-[a-z]+-\d+\.modelscope\.cn", host)):
            raise SearchModelError("下载链接跳转到了未知的权重分发地址。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _gguf_header(header: bytes) -> bool:
    return len(header) == 24 and header[:4] == b"GGUF" and header[4:8] in (
        b"\x02\x00\x00\x00", b"\x03\x00\x00\x00", b"\x00\x00\x00\x03",
    )


class SearchModels:
    """The search model library and the active inference reader for this backend."""

    def __init__(self, directory: Path, selection_file: Path,
                 configured: Callable[[], SearchIntentReader | None], injected: SearchModel | None) -> None:
        self.directory = directory
        self._selection_file = selection_file
        self._configured = configured
        self._injected = SearchIntentReader(injected) if injected is not None else None
        self.reader = self._injected or configured()
        self._configured_local = bool(self.reader and self.reader.file_name)
        self._device: Device = "auto"
        self._configured_name = None
        if self.reader is not None:
            model_name = self.reader.file_name or os.environ.get("CONTINUUM_SEARCH_MODEL", "").strip()
            self._configured_name = "启动配置" + (f" · {Path(model_name).name}" if model_name else "")
        self._active = _CONFIGURED if self._configured_name else None
        self._lock = Lock()
        self._activation: dict[str, Any] | None = None
        self._download: dict[str, Any] | None = None
        self._download_thread: Thread | None = None
        self._stop = Event()

    def installed(self) -> list[dict[str, Any]]:
        models = []
        for path in sorted(self.directory.rglob("*")):
            relative = path.relative_to(self.directory)
            if path.suffix.lower() != ".gguf" or any(part.startswith(".") for part in relative.parts):
                continue
            try:
                names = _shards(path.name)
                if path.name != names[0]:
                    continue
                size = 0
                for name in names:
                    part = path.with_name(name)
                    if not part.is_file() or part.resolve() != part:
                        break
                    with part.open("rb") as stream:
                        if not _gguf_header(stream.read(24)):
                            break
                    size += part.stat().st_size
                else:
                    label = _SHARD.fullmatch(path.name)
                    models.append({"id": relative.as_posix(), "name": label[1] + ".gguf" if label else path.name,
                                   "bytes": size})
            except (OSError, ValueError):
                continue
        return models

    def status(self) -> dict[str, Any]:
        models = self.installed()
        if self._configured_name is not None:
            models.insert(0, {"id": _CONFIGURED, "name": self._configured_name, "bytes": None,
                              "external": not self._configured_local})
        runtime, _, devices = llama_runtime(self.directory)
        with self._lock:
            reader = self.reader
            return {"models": models, "active": self._active, "runtime": runtime,
                    "catalog": [{"url": url, **entry} for url, entry in _CATALOG.items()],
                    "gpu_devices": devices, "device": self._device,
                    "active_device": reader.device if reader else None,
                    "active_runtime": reader.runtime if reader else None,
                    "offloaded_layers": reader.offloaded_layers if reader else None,
                    "fallback": reader.fallback if reader else None,
                    "activation": self._activation, "download": self._download}

    def _load(self, model_id: str, device: Device) -> SearchIntentReader:
        if model_id == _CONFIGURED:
            reader = self._injected or self._configured()
            if reader is None:
                raise SearchModelError("启动配置中的推理服务不可用。")
            reader.preference = device
        else:
            _, server, _ = llama_runtime(self.directory)
            reader = SearchIntentReader(self.directory / model_id, server=server, device=device)
        try:
            result = reader.complete_json(
                [{"role": "user", "content": '只返回 JSON {"ready":true}。'}],
                _object({"ready": {"type": "boolean"}}), max_tokens=32,
            )
            result = json.loads(result) if isinstance(result, str) else result
            if not isinstance(result, dict) or result.get("ready") is not True:
                raise ValueError("Invalid model probe")
        except Exception as exc:
            failed_gpu = device == "gpu" and reader.device is None
            self._release(reader)
            if failed_gpu:
                raise SearchModelError("GPU 推理失败，请检查显存和驱动或改用 CPU。") from exc
            raise SearchModelError("模型未通过结构化 JSON 自检。") from exc
        return reader

    def _release(self, reader: SearchIntentReader | None) -> None:
        if reader is not None and reader is not self._injected:
            reader.close()

    def _switch(
        self,
        model_id: str,
        device: Device,
        persist: bool,
        prewarm_messages: Callable[[], list[dict[str, str]]] | None = None,
    ) -> bool:
        with self._lock:
            previous, current, previous_device = self._active, self.reader, self._device
            self.reader = None
        candidate = None
        try:
            self._release(current)
            candidate = self._load(model_id, device)
            if persist:
                with TemporaryDirectory(prefix=".search-model-", dir=self._selection_file.parent) as staging:
                    pending = Path(staging) / "selection"
                    pending.write_text(json.dumps({"model_id": model_id, "device": device}), encoding="utf-8")
                    pending.replace(self._selection_file)
            if prewarm_messages is not None and candidate.runtime == "llama-server":
                try:
                    candidate.complete_json(prewarm_messages(), _object({}), max_tokens=1)
                except Exception:
                    pass
        except Exception as exc:
            error = str(exc) if isinstance(exc, SearchModelError) else "无法加载模型或保存模型设置。"
            _LOG.warning("Search model switch failed (%s)", type(exc).__name__)
            restored = None
            try:
                self._release(candidate)
                if previous is not None:
                    restored = self._load(previous, previous_device)
                    error += " 已恢复之前的模型设置。"
            except Exception as rollback:
                error += " 模型恢复或清理失败。"
                _LOG.warning("Search model rollback failed (%s)", type(rollback).__name__)
            with self._lock:
                self.reader, self._active = restored, previous if restored else None
                self._activation = {"id": model_id, "status": "failed", "error": error}
            return restored is not None
        with self._lock:
            self.reader, self._active, self._device = candidate, model_id, device
            self._activation = {"id": model_id, "device": device, "status": "ready"}
        return True

    def activate(
        self,
        model_id: str,
        planner: StructuredPlanner,
        *,
        device: Device = "auto",
        persist: bool = True,
        prewarm_messages: Callable[[], list[dict[str, str]]] | None = None,
    ) -> None:
        if device not in ("auto", "cpu", "gpu"):
            raise SearchModelError("请选择自动、CPU 或 GPU。")
        configured = model_id == _CONFIGURED and self._configured_name is not None
        if configured and not self._configured_local:
            if device != "auto":
                raise SearchModelError("外部推理服务自行管理设备。")
        else:
            if not configured and not any(model["id"] == model_id for model in self.installed()):
                raise SearchModelError("模型未安装，或 GGUF 分片不完整。")
            runtime, _, devices = llama_runtime(self.directory)
            if runtime is None:
                raise SearchModelError("未找到本地推理运行器。请安装 llama-server 或 llama-cpp-python。")
            if device == "gpu" and not devices:
                raise SearchModelError("当前运行器未检测到可用 GPU，请检查驱动及运行器的 GPU 支持。")
        with self._lock:
            loading = self._activation is not None and self._activation["status"] == "loading"
            if not loading and model_id == self._active and device == self._device and self.reader and not self.reader.fallback:
                return
            planner.reload(lambda: self._switch(model_id, device, persist, prewarm_messages=prewarm_messages))
            self._activation = {"id": model_id, "device": device, "status": "loading"}

    def restore(
        self,
        planner: StructuredPlanner,
        *,
        prewarm_messages: Callable[[], list[dict[str, str]]] | None = None,
    ) -> bool:
        model_id = ""
        try:
            raw = self._selection_file.read_text(encoding="utf-8").strip()
            selection = json.loads(raw) if raw.startswith("{") else {"model_id": raw}
            model_id = selection.get("model_id")
            device = selection.get("device", "auto")
            if not isinstance(model_id, str):
                raise SearchModelError("模型设置无效。")
            if model_id and (model_id != self._active or device != self._device):
                self.activate(model_id, planner, device=device, persist=False, prewarm_messages=prewarm_messages)
                return True
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            error = str(exc) if isinstance(exc, SearchModelError) else "无法读取模型设置。"
            self._activation = {"id": model_id, "status": "failed", "error": error}
        return False

    def _download_status(self, **changes: Any) -> None:
        with self._lock:
            self._download = {**(self._download or {}), **changes}

    def _stream_weight(self, response, path: Path, expected: dict | None) -> None:
        total = int(response.headers.get("Content-Length") or (expected or {}).get("bytes", 0))
        if total < 24 or (expected and total != expected["bytes"]):
            raise SearchModelError("来源未提供有效的 GGUF 文件大小。")
        if total > shutil.disk_usage(path.parent).free:
            raise SearchModelError("磁盘空间不足。")
        header = response.read(24)
        if not _gguf_header(header):
            raise SearchModelError("来源返回的文件没有有效的 GGUF 文件头。")
        digest = sha256(header) if expected else None
        received = len(header)
        self._download_status(received=received, total=total)
        with path.open("xb") as output:
            output.write(header)
            while not self._stop.is_set() and (chunk := response.read1(1024 * 1024)):
                received += len(chunk)
                if received > total:
                    raise SearchModelError("来源返回的 GGUF 大小与声明不符。")
                output.write(chunk)
                if digest:
                    digest.update(chunk)
                self._download_status(received=received)
        if received != total:
            raise SearchModelError("下载中断，文件未完整写入。")
        if expected and digest.hexdigest() != expected["sha256"]:
            raise SearchModelError("权重 SHA-256 与官方发布不符，请重新下载。")

    def _fetch(self, sources: dict[str, str], target: Path) -> None:
        expected = _CATALOG.get(next(iter(sources.values())))
        path = target / next(iter(sources))
        model_id = path.relative_to(self.directory).as_posix()

        def publish(staging: Path | None = None) -> None:
            # Cancellation and publication must agree on which side of the rename won.
            with self._lock:
                if self._stop.is_set():
                    raise SearchModelError("下载已取消。")
                if staging:
                    staging.rename(target)
                self._download = {**self._download, "status": "ready", "id": model_id, "verified": bool(expected)}

        try:
            if target.exists():
                if not any(model["id"] == model_id for model in self.installed()):
                    raise SearchModelError("下载位置已有不完整文件，请检查模型库。")
                if expected:
                    with path.open("rb") as stream:
                        if file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                            raise SearchModelError("已有权重未通过 SHA-256 校验。")
                publish()
                return
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.parent.resolve() != target.parent:
                raise SearchModelError("模型下载目录需要位于模型库内。")
            with (TemporaryDirectory(prefix=".download-", dir=target.parent) as directory,
                  closing(build_opener(_WeightRedirect())) as opener):
                staging = Path(directory)
                for part, (name, url) in enumerate(sources.items(), start=1):
                    if self._stop.is_set():
                        raise SearchModelError("下载已取消。")
                    self._download_status(part=part, file=name, received=0, total=None)
                    with opener.open(url, timeout=20) as response:
                        self._stream_weight(response, staging / name, expected)
                publish(staging)
        except Exception as exc:
            if self._stop.is_set():
                self._download_status(status="cancelled")
                return
            error = str(exc) if isinstance(exc, SearchModelError) else "下载失败，请检查网络和模型目录。"
            if isinstance(exc, HTTPError):
                error = f"模型来源返回 HTTP {exc.code}。"
            if not isinstance(exc, (OSError, ValueError, HTTPException)):
                _LOG.warning("Unexpected model download failure (%s)", type(exc).__name__)
            self._download_status(status="failed", error=error)

    def download(self, link: str) -> bool:
        sources = _download_sources(link)
        url = next(iter(sources.values()))
        digest = sha256(url.encode()).hexdigest()[:20]
        source = "ms" if urlsplit(url).hostname == "modelscope.cn" else "hf"
        target = self.directory / "llm" / f"{source}-{digest}"
        with self._lock:
            if self._download and self._download["status"] == "downloading":
                return False
            self._stop.clear()
            self._download = {"status": "downloading", "parts": len(sources)}
            self._download_thread = Thread(target=self._fetch, args=(sources, target), name="model-download")
            self._download_thread.start()
        return True

    def cancel_download(self) -> None:
        with self._lock:
            if self._download and self._download["status"] == "downloading":
                self._stop.set()

    def close(self) -> None:
        self.cancel_download()
        if self._download_thread is not None:
            self._download_thread.join()
        self._release(self.reader)
        if self._injected is not None:
            self._injected.close()
        self.reader = None
