import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from urllib.request import Request

import pytest
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.inference import devices
from continuum.retrieval import intent_reader, search_models


MODELS = "/v1/search/models"
ADMIN = {"Authorization": "Bearer model-admin"}
GGUF = b"GGUF\x03" + b"\x00" * 19 + b"fixture"


def _settled(client, operation, headers=ADMIN):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        state = client.get(MODELS, headers=headers).json()
        if state[operation] and state[operation]["status"] in {"ready", "failed", "cancelled"}:
            return state
        sleep(0.02)
    pytest.fail(f"{operation} did not finish")


def test_probe_skips_unlaunchable_server_and_prefers_acceleration(tmp_path, monkeypatch):
    monkeypatch.delenv("CONTINUUM_LLAMA_SERVER", raising=False)
    monkeypatch.setattr(devices, "python_gpu", lambda: None)
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    runners = {}
    for variant in ("cpu", "vulkan", "unavailable"):
        path = tmp_path / "tools" / variant / name
        path.parent.mkdir(parents=True)
        path.touch(mode=0o755)
        runners[variant] = path
    monkeypatch.setenv("PATH", str(runners["unavailable"].parent))
    monkeypatch.setattr(devices, "server_devices", lambda path: {
        "unavailable": None, "cpu": (), "vulkan": ("Vulkan0: Test",),
    }[path.parent.name])
    assert devices.llama_runtime(tmp_path) == ("llama-server", runners["vulkan"], ("Vulkan0: Test",))
    runners["vulkan"].unlink()
    assert devices.llama_runtime(tmp_path) == ("llama-server", runners["cpu"], ())
    runners["cpu"].unlink()
    assert devices.llama_runtime(tmp_path) == (None, None, ())


def test_model_management_requires_owner_and_csrf(tmp_path):
    app = create_backend_app(tmp_path, models_dir=tmp_path / "models", enable_semantic_search=False)
    with TestClient(app) as client:
        assert client.get(MODELS).status_code == 401
        setup = client.post("/v1/auth/setup", json={"username": "owner", "password": "StrongModelPassword2026!"})
        setup.raise_for_status()
        csrf = {"X-Continuum-CSRF": setup.json()["csrf_token"]}
        assert client.get(MODELS).status_code == 200
        link = {"url": "https://example.invalid/model.gguf"}
        assert client.post(MODELS + "/download", json=link).status_code == 403
        assert client.delete(MODELS + "/download").status_code == 403
        assert client.put(MODELS + "/active", json={"model_id": "missing.gguf"}).status_code == 403
        assert client.post(MODELS + "/download", json=link, headers=csrf).status_code == 422
        assert client.put(MODELS + "/active", json={"model_id": "../model.gguf"}, headers=csrf).status_code == 422
        service = client.post("/v1/apps", headers=csrf, json={"app_id": "reader", "name": "Reader"})
        service.raise_for_status()
        token = {"Authorization": f"Bearer {service.json()['api_token']}"}
        assert client.get(MODELS, headers=token).status_code == 403
        assert client.post(MODELS + "/download", headers=token, json=link).status_code == 403
        assert client.delete(MODELS + "/download", headers=token).status_code == 403
        assert client.put(MODELS + "/active", headers=token, json={"model_id": "missing.gguf"}).status_code == 403


def test_sharded_download_publishes_only_complete_models(tmp_path, monkeypatch):
    second_part = Event()
    allow_failure = Event()
    truncated = True
    files = []

    class Opener:
        def open(self, url, *, timeout):
            files.append(url)
            response = BytesIO(GGUF)
            response.headers = {"Content-Length": str(len(GGUF))}
            if truncated and "-00002-of-" in url:
                second_part.set()
                assert allow_failure.wait(5)
                response.headers["Content-Length"] = str(len(GGUF) + 10)
            return response

        def close(self):
            pass

    monkeypatch.setattr(search_models, "build_opener", lambda handler: Opener())
    models_dir = tmp_path / "models"
    app = create_backend_app(tmp_path, models_dir=models_dir, admin_token="model-admin", enable_semantic_search=False)
    url = {"url": "https://huggingface.co/org/repo/blob/main/model-00002-of-00002.gguf"}
    with TestClient(app) as client:
        try:
            assert client.post(MODELS + "/download", headers=ADMIN, json=url).status_code == 202
            assert second_part.wait(5)
            state = client.get(MODELS, headers=ADMIN).json()
            assert state["download"]["part"] == 2
            assert state["models"] == []
            assert client.post(MODELS + "/download", headers=ADMIN, json=url).status_code == 409
        finally:
            allow_failure.set()
        failure = _settled(client, "download")
        assert failure["download"]["status"] == "failed"
        assert failure["models"] == []
        assert list(models_dir.rglob("*.gguf")) == []
        assert list(models_dir.glob("llm/.download-*")) == []

        truncated = False
        assert client.post(MODELS + "/download", headers=ADMIN, json=url).status_code == 202
        state = _settled(client, "download")
        model = state["models"][0]
        assert state["download"]["id"] == model["id"]
        assert state["active"] is None
        assert model["bytes"] == 2 * len(GGUF)
        assert (models_dir / model["id"]).read_bytes() == GGUF
        assert files == [
            f"https://huggingface.co/org/repo/resolve/main/model-{i:05d}-of-00002.gguf?download=true"
            for i in (1, 2, 1, 2)
        ]


def test_catalog_download_cancel_retry_and_checksum(tmp_path, monkeypatch):
    url = "https://modelscope.cn/models/org/repo/resolve/master/entry.gguf"
    entry = {"name": "Fixture", "bytes": len(GGUF), "sha256": sha256(GGUF).hexdigest()}
    monkeypatch.setattr(search_models, "_CATALOG", {url: entry})
    started, resume = Event(), Event()
    damaged = GGUF[:-1] + b"!"
    weights = iter([GGUF, damaged, GGUF])

    class Opener:
        def open(self, source, *, timeout):
            assert source == url
            response = BytesIO(next(weights))
            response.headers = {}
            started.set()
            assert resume.wait(5)
            return response

        def close(self):
            pass

    monkeypatch.setattr(search_models, "build_opener", lambda handler: Opener())
    library = tmp_path / "models"
    app = create_backend_app(tmp_path, models_dir=library, admin_token="model-admin", enable_semantic_search=False)
    with TestClient(app, headers=ADMIN) as client:
        def download():
            response = client.post(MODELS + "/download", json={"url": url.replace("/resolve/", "/blob/")})
            assert response.status_code == 202

        download()
        try:
            assert started.wait(5)
            assert client.delete(MODELS + "/download").status_code == 202
        finally:
            resume.set()
        assert _settled(client, "download")["download"]["status"] == "cancelled"
        assert list(library.rglob("*.gguf")) == []
        download()
        failed = _settled(client, "download")
        assert "SHA-256" in failed["download"]["error"] and not failed["models"]
        download()
        state = _settled(client, "download")
        assert state["download"]["verified"] and state["active"] is None
        path = library / state["download"]["id"]
        assert path.read_bytes() == GGUF
        path.write_bytes(damaged)
        download()
        assert "SHA-256" in _settled(client, "download")["download"]["error"]


def test_download_follows_only_https_hugging_face_weight_hosts():
    source = "https://huggingface.co/org/repo/resolve/main/model.gguf"
    redirect = search_models._WeightRedirect()
    cdn = "https://us.aws.cdn.hf.co/weight"
    assert redirect.redirect_request(Request(source), None, 302, "", {}, cdn).full_url == cdn
    with pytest.raises(search_models.SearchModelError):
        redirect.redirect_request(Request(source), None, 302, "", {}, "https://example.invalid/weight")


def test_device_switch_fallback_rollback_and_restart(tmp_path, monkeypatch):
    library = tmp_path / "models"
    library.mkdir()
    model_id = "local.gguf"
    (library / model_id).write_bytes(GGUF)
    selection = tmp_path / "search-model.txt"
    selection.write_text(model_id, encoding="utf-8")
    opened = []
    gpu_available = False

    class Runner:
        def __init__(self, executable, model_path, *, device):
            opened.append(device)
            self.device = device
            self.offloaded_layers = 12 if device == "gpu" else 0

        def complete_json(self, messages, schema, *, max_tokens):
            if self.device == "gpu" and not gpu_available:
                raise RuntimeError("out of GPU memory")
            return {"ready": True}

        def close(self):
            pass

    monkeypatch.delenv("CONTINUUM_SEARCH_ENDPOINT", raising=False)
    monkeypatch.setattr(devices, "llama_server", lambda _: Path("llama-server"))
    monkeypatch.setattr(devices, "server_devices", lambda _: ("Vulkan0: Test",))
    monkeypatch.setattr(devices, "python_gpu", lambda: False)
    monkeypatch.setattr(intent_reader, "ManagedLlamaServer", Runner)

    def start():
        app = create_backend_app(tmp_path, models_dir=library, admin_token="model-admin", enable_semantic_search=False)
        return TestClient(app, headers=ADMIN)

    with start() as client:
        def switch(device):
            return client.put(MODELS + "/active", json={"model_id": model_id, "device": device})

        state = _settled(client, "activation")
        assert opened == ["gpu", "cpu"]
        assert state["device"] == "auto" and state["active_device"] == "cpu" and state["fallback"]
        assert switch("cpu").status_code == 202
        assert _settled(client, "activation")["device"] == "cpu"
        assert switch("gpu").status_code == 202
        failed = _settled(client, "activation")
        assert failed["activation"]["status"] == "failed"
        assert failed["active_device"] == failed["device"] == "cpu"
        assert json.loads(selection.read_text()) == {"model_id": model_id, "device": "cpu"}
        gpu_available = True
        assert switch("gpu").status_code == 202
        assert _settled(client, "activation")["offloaded_layers"] == 12
    with start() as client:
        state = _settled(client, "activation")
        assert state["device"] == state["active_device"] == "gpu"
        assert state["active"] == model_id and not state["fallback"]
        monkeypatch.setattr(devices, "server_devices", lambda _: ())
        request = {"model_id": model_id, "device": "gpu"}
        assert client.put(MODELS + "/active", json=request).status_code == 422


def test_live_switch_waits_for_inference_and_replaces_cached_plans(tmp_path, monkeypatch):
    infer_started = Event()
    allow_inference = Event()
    running = set()
    completions = []

    class Runner:
        def __init__(self, executable, model_path, *, device):
            assert not running
            self.device = device
            self.name = model_path.name
            running.add(self.name)

        def close(self):
            running.remove(self.name)

        def complete_json(self, messages, schema, *, max_tokens):
            if "ready" in schema["properties"]:
                return {"ready": self.name != "broken.gguf"}
            payload = json.loads(messages[-1]["content"])
            if payload.get("task") == "answer":
                return {"answer": f"模型 {self.name} 生成的回答"}
            question = payload["question"]
            completions.append((self.name, question))
            if question == "查询完整训练记录":
                infer_started.set()
                assert allow_inference.wait(5)
            return {
                "mode": "list", "table": "workout/session", "dates": [],
                "order": "latest" if self.name == "first.gguf" else "earliest",
                "take": 1, "offset": 0, "evidence": "", "summary_contains": "",
                "filters": [], "measure": "", "operands": [], "report": None,
                "topic": "", "clarification": "",
            }

    monkeypatch.setattr(devices, "llama_server", lambda _: Path("llama-server"))
    monkeypatch.setattr(devices, "server_devices", lambda _: ())
    monkeypatch.setattr(devices, "python_gpu", lambda: False)
    monkeypatch.setattr(intent_reader, "ManagedLlamaServer", Runner)
    monkeypatch.delenv("CONTINUUM_SEARCH_ENDPOINT", raising=False)
    library = tmp_path / "weights"
    library.mkdir()
    for name in ("first.gguf", "second.gguf", "broken.gguf"):
        (library / name).write_bytes(GGUF)
    data = tmp_path / "data"
    def make_app():
        return create_backend_app(data, models_dir=library, admin_token="model-admin",
                                  enable_semantic_search=False, enable_background_worker=False)

    def activate(client, model_id):
        return client.put(MODELS + "/active", headers=ADMIN, json={"model_id": model_id})

    def ask(client, query="训练明细", **extra):
        response = client.post("/v1/search", headers=ADMIN, json={"query": query, "domains": ["workout"], **extra})
        response.raise_for_status()
        return response.json()

    with TestClient(make_app()) as client:
        assert client.get(MODELS, headers=ADMIN).json()["active"] is None
        client.put("/v1/apps/workout/installation", headers=ADMIN, json={
            "name": "Workout", "domain": "workout", "tables": {
                "session": {"data_schema": {"type": "object", "properties": {"key": {"type": "string"}}}},
            },
        }).raise_for_status()
        for day, title in ((1, "早期训练"), (8, "近期训练")):
            client.post("/v1/records", headers=ADMIN, json={
                "entity_id": f"session-{day}", "domain": "workout", "kind": "session", "summary": title,
                "occurred_at": f"2026-12-{day:02d}T12:00:00+08:00", "source_id": "test",
                "data": {"key": f"session-{day}"},
            }).raise_for_status()
        assert activate(client, "first.gguf").status_code == 202
        assert _settled(client, "activation")["active"] == "first.gguf"
        assert ask(client)["results"][0]["entity_id"] == "session-8"
        assert ask(client)["results"][0]["entity_id"] == "session-8"
        assert completions == [("first.gguf", "训练明细")]

        with ThreadPoolExecutor() as pool:
            pending = pool.submit(ask, client, "查询完整训练记录")
            try:
                assert infer_started.wait(5)
                assert activate(client, "second.gguf").status_code == 202
                assert activate(client, "broken.gguf").status_code == 409
                assert ask(client)["structured"]["reason"] == "warming"
                assert ask(client, "近期训练", lexical_only=True)["count"] == 1
                assert running == {"first.gguf"}
            finally:
                allow_inference.set()
            assert pending.result()["results"][0]["entity_id"] == "session-8"

        assert _settled(client, "activation")["active"] == "second.gguf"
        assert ask(client)["results"][0]["entity_id"] == "session-1"
        assert completions[-1] == ("second.gguf", "训练明细")
        assert activate(client, "broken.gguf").status_code == 202
        failed = _settled(client, "activation")
        assert failed["activation"]["status"] == "failed"
        assert failed["active"] == "second.gguf"
        assert ask(client)["results"][0]["entity_id"] == "session-1"
    assert not running

    with TestClient(make_app()) as client:
        assert _settled(client, "activation")["active"] == "second.gguf"
        assert ask(client)["results"][0]["entity_id"] == "session-1"
    assert not running


def test_structured_prewarm_warms_planner_prefix(tmp_path, monkeypatch):
    calls = []

    class Runner:
        def __init__(self, executable, model_path, *, device):
            self.device = device
            self.offloaded_layers = 0

        def complete_json(self, messages, schema, *, max_tokens):
            calls.append((messages, max_tokens))
            if "ready" in schema.get("properties", {}):
                return {"ready": True}
            return "{}"

        def close(self):
            pass

    monkeypatch.setattr(devices, "llama_server", lambda _: Path("llama-server"))
    monkeypatch.setattr(devices, "server_devices", lambda _: ())
    monkeypatch.setattr(devices, "python_gpu", lambda: False)
    monkeypatch.setattr(intent_reader, "ManagedLlamaServer", Runner)
    monkeypatch.delenv("CONTINUUM_SEARCH_ENDPOINT", raising=False)
    library = tmp_path / "models"
    library.mkdir()
    (library / "planner.gguf").write_bytes(GGUF)
    (tmp_path / "search-model.txt").write_text(json.dumps({"model_id": "planner.gguf", "device": "cpu"}), encoding="utf-8")

    app = create_backend_app(
        tmp_path, models_dir=library, admin_token="model-admin",
        enable_semantic_search=False, enable_background_worker=False, structured_prewarm=True,
    )
    with TestClient(app, headers=ADMIN) as client:
        assert _settled(client, "activation")["active"] == "planner.gguf"
    assert len(calls) == 2
    assert calls[1][1] == 1
    assert calls[1][0][0]["role"] == "system"
    assert json.loads(calls[1][0][1]["content"])["question"] == ""


def test_timeout_keeps_live_llama_server_alive(tmp_path, monkeypatch):
    opened = 0
    closed = 0
    alive = True
    attempt = 0

    class Runner:
        def __init__(self, executable, model_path, *, device):
            nonlocal opened
            opened += 1
            self.device = device

        def is_alive(self):
            return alive

        def complete_json(self, messages, schema, *, max_tokens):
            nonlocal attempt
            attempt += 1
            if attempt in (1, 3):
                raise TimeoutError("timed out")
            return {"ready": True}

        def close(self):
            nonlocal closed
            closed += 1

    monkeypatch.setattr(intent_reader, "ManagedLlamaServer", Runner)
    reader = intent_reader.SearchIntentReader(tmp_path / "planner.gguf", server=Path("llama-server"), device="cpu")
    try:
        # First timeout with live process preserves llama-server and its KV cache
        assert reader.complete_json([{"role": "user", "content": "hi"}], {}, max_tokens=16) is None
        assert opened == 1 and closed == 0
        # Next request reuses the exact same process
        assert reader.complete_json([{"role": "user", "content": "hi"}], {}, max_tokens=16) == {"ready": True}
        assert opened == 1 and closed == 0
        # Timeout after process died closes and reopens cleanly
        alive = False
        assert reader.complete_json([{"role": "user", "content": "hi"}], {}, max_tokens=16) is None
        assert closed == 1
        alive = True
        assert reader.complete_json([{"role": "user", "content": "hi"}], {}, max_tokens=16) == {"ready": True}
        assert opened == 2
    finally:
        reader.close()

