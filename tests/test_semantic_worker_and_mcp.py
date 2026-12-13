from __future__ import annotations

import json
import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pytest
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.config import default_models_dir
from continuum.worker.runner import AsyncJobWorker


def _bootstrap_admin(client: TestClient) -> dict[str, str]:
    res = client.post(
        "/v1/auth/setup",
        json={
            "username": "owner@local",
            "display_name": "Owner",
            "password": "StrongPassword!2026",
        },
    )
    assert res.status_code == 201, res.text
    return {"X-Continuum-CSRF": res.json()["csrf_token"]}


def _mcp_call(client: TestClient, token: str, payload: dict[str, Any]):
    return client.post(
        "/mcp",
        json=payload,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )


def _wait_until(predicate, *, timeout: float = 10.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class _TopicMockEmbedder:
    """Deterministic orthogonal topic embedder to test zero-overlap semantic recall fast."""

    def __init__(self) -> None:
        self.doc_calls = 0

    @staticmethod
    def _vec(text: str) -> np.ndarray:
        t = text.lower()
        v = np.zeros(8, dtype=np.float32)
        if any(k in t for k in ("耶加雪菲", "手冲", "咖啡", "coffee", "morning beverage", "饮品")):
            v[0] = 1.0
        if any(k in t for k in ("东京", "出差", "航班", "japan", "flight", "travel")):
            v[1] = 1.0
        if any(k in t for k in ("深蹲", "哑铃", "健身", "workout", "gym")):
            v[2] = 1.0
        if float(np.linalg.norm(v)) == 0.0:
            v[7] = 1.0
        return v / np.linalg.norm(v)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.doc_calls += len(texts)
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, 8), dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec(query)


def test_slow_intent_keeps_lexical_fallback_and_reuses_completed_draft(tmp_path):
    release = Event()
    plan_calls = []

    def complete(messages, schema, *, max_tokens):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "answer":
            return {"answer": f"已查到 {payload['facts']['record_count']} 条关于周末手冲的记录。"}
        plan_calls.append(payload["question"])
        assert release.wait(5)
        return {
            "mode": "search", "table": "", "dates": [], "order": "all", "take": 1, "offset": 0,
            "evidence": "", "summary_contains": "", "filters": [], "measure": "", "operands": [],
            "report": None, "topic": "手冲", "clarification": "",
        }

    model = SimpleNamespace(complete_json=complete, close=lambda: None)
    app = create_backend_app(tmp_path, admin_token="test", enable_semantic_search=False,
                             search_model=model, structured_timeout=0.1, enable_background_worker=False)
    with TestClient(app, headers={"Authorization": "Bearer test"}) as client:
        for domain in ("notes", "private"):
            client.post("/v1/records", json={"entity_id": domain, "domain": domain, "kind": "note",
                                              "summary": "周末手冲"}).raise_for_status()
        question = "周末喝了什么咖啡？"

        def ask(query, **options):
            response = client.post("/v1/search", json={"query": query, "domains": ["notes"], **options})
            response.raise_for_status()
            return response.json()

        try:
            lit = ask("手冲")
            assert lit["search_plan"]["intent_source"] == "literal"
            assert lit["answer_source"] == "model" and not plan_calls
            for query, reason in ((question, "timeout"), ("昨天喝了什么？", "busy")):
                result = ask(query)
                assert result["search_fallback"] == reason and result["mode"] == "lexical"
                assert "暂时无法核实" in result["answer"]
            assert ask(question, lexical_only=True)["results"] == []
        finally:
            release.set()
        assert _wait_until(lambda: client.get("/v1/status").json()["intent_search"] == "ready", timeout=3)
        answer = ask(question)
        assert "search_fallback" not in answer and answer["search_plan"]["intent_source"] == "model"
        assert answer["answer_source"] == "model" and "周末手冲" in answer["answer"]
        assert answer["search_plan"]["topic"] == "手冲" and plan_calls == [question]


def test_embedding_jobs_only_encode_the_claimed_revision(tmp_path, monkeypatch):
    app = create_backend_app(tmp_path, admin_token="test", enable_background_worker=False)
    state = app.state.backend
    embedder = _TopicMockEmbedder()
    worker = AsyncJobWorker(vault=state.vault, index=state.index, cache_dir=tmp_path, embedder=embedder)
    with TestClient(app, headers={"Authorization": "Bearer test"}) as client:
        for domain in ("first", "second"):
            client.post("/v1/records", json={"domain": domain, "kind": "note", "summary": "coffee"}).raise_for_status()
        monkeypatch.setattr(state.index, "list_jobs", lambda: pytest.fail("drain scanned the entire queue"))
        assert worker.drain(max_jobs=1).succeeded == 1
        assert worker.last_indexed_count == 1
        assert state.index.get_embedding_stats()["missing_count"] == 1
        assert state.index.has_embedding_work()
        assert worker.drain(max_jobs=1).succeeded == 1
        assert not state.index.has_embedding_work()
        assert state.index.clear_embeddings() == 2
        assert state.index.has_embedding_work()
        assert state.index.index_embeddings(embedder, batch_size=1) == 2
        assert not state.index.has_embedding_work()


def test_background_embedding_worker_drains_mcp_add_and_reindex(tmp_path: Path) -> None:
    mock_emb = _TopicMockEmbedder()
    app = create_backend_app(
        tmp_path / "data",
        enable_semantic_search=True,
        enable_background_worker=True,
        worker_poll_interval=0.05,
        embedder=mock_emb,
    )
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        # 1. Background worker is running immediately on startup
        st0 = admin_cli.get("/v1/status", headers=csrf_hdr).json()
        assert st0["semantic_search_ready"] is True
        assert st0["embedding"]["worker_running"] is True
        assert st0["embedding"]["embedder_ready"] is True

        # 2. Seed a catalog record (must NEVER be embedded) and a writable MCP client
        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={
                    "domain": "fitness",
                    "kind": "exercise_dict",
                    "role": "catalog",
                    "summary": "咖啡因补剂字典",
                    "data": {"name": "caffeine"},
                },
            ).status_code
            == 201
        )
        r_ai = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "claude-mem",
                "name": "Claude 语义助手",
                "client_kind": "mcp",
                "allowed_domains": ["fitness"],
                "max_privacy_level": 1,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_ai.status_code == 201
        token = r_ai.json()["api_token"]
        mcp_cli = TestClient(app)

        # 3. MCP `add` writes into dedicated `claude-mem` space and wakes background worker automatically
        r_add = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "add",
                    "arguments": {
                        "content": "用户偏好中浅烘耶加雪菲手冲，不加糖奶",
                        "kind": "preference",
                    },
                },
            },
        ).json()["result"]["structuredContent"]
        assert r_add["status"] == "committed"
        assert r_add["domain"] == "claude-mem"

        # Wait for background worker to drain `embed` queue WITHOUT calling search or reindex!
        assert _wait_until(
            lambda: (
                (e := admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"])["indexed_count"] == 1
                and e["missing_count"] == 0
                and e["pending_jobs"] == 0
            ),
            timeout=5.0,
        )
        st_after = admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"]
        assert st_after["total_indexable"] == 1  # catalog excluded!
        assert st_after["coverage_pct"] == 100.0
        assert st_after["done_jobs"] >= 1
        assert mock_emb.doc_calls == 1

        # 4. Lexical recall via MCP `search` works without RAG overhead
        r_search = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "耶加雪菲"}},
            },
        ).json()["result"]["structuredContent"]
        assert r_search["mode"] == "lexical"
        assert r_search["count"] == 1
        assert r_search["results"][0]["domain"] == "claude-mem"
        assert "耶加雪菲" in r_search["results"][0]["text_summary"]
        assert mock_emb.doc_calls == 1

        # 5. Audit event captures `mode: lexical`
        evs = admin_cli.get("/v1/auth/events?limit=20", headers=csrf_hdr).json()["events"]
        assert any(
            e["event_type"] == "mcp_tool_call"
            and e.get("app_id") == "claude-mem"
            and e.get("detail", {}).get("mode") == "lexical"
            for e in evs
        )

        # 6. Non-admin token cannot call /v1/embeddings/reindex -> 403
        r_forbid = mcp_cli.post(
            "/v1/embeddings/reindex?force=true",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert r_forbid.status_code == 403

        # 7. Admin force reindex clears & rebuilds vectors and records audit event
        r_reidx = admin_cli.post("/v1/embeddings/reindex?force=true", headers=csrf_hdr)
        assert r_reidx.status_code == 200, r_reidx.text
        reidx_body = r_reidx.json()
        assert reidx_body["cleared_count"] == 1
        assert reidx_body["indexed_count"] == 1
        assert reidx_body["embedding"]["coverage_pct"] == 100.0
        assert mock_emb.doc_calls == 2

        evs2 = admin_cli.get("/v1/auth/events?limit=20", headers=csrf_hdr).json()["events"]
        assert any(e["event_type"] == "embeddings_reindexed" for e in evs2)

    # After TestClient shutdown, background worker thread stopped cleanly
    assert app.state.backend._worker_thread is None


def test_real_onnx_mcp_add_and_cross_wording_semantic_recall(tmp_path: Path) -> None:
    models_root = default_models_dir()
    emb_onnx = models_root / "embeddings" / "bge-small-zh-v1.5" / "model.onnx"
    if not emb_onnx.is_file():
        pytest.skip(f"Local ONNX embedder not found at {emb_onnx}")

    app = create_backend_app(
        tmp_path / "data",
        models_dir=models_root,
        enable_semantic_search=True,
        enable_background_worker=True,
        worker_poll_interval=0.1,
    )
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        # Seed business records (including an L0 secret that must NEVER leak semantically)
        for rec in [
            {
                "domain": "ledger",
                "kind": "expense",
                "entity_id": "exp_metro_real",
                "privacy_level": 1,
                "summary": "地铁通勤周卡消费 36 元",
                "tags": ["transport"],
                "data": {"amount_fen": 3600, "category": "交通"},
            },
            {
                "domain": "ledger",
                "kind": "expense",
                "entity_id": "exp_secret_coffee_l0",
                "privacy_level": 0,
                "summary": "绝密咖啡馆金库密码 998877",
                "data": {"secret": "998877"},
            },
            {
                "domain": "fitness",
                "kind": "workout",
                "entity_id": "wk_push_real",
                "privacy_level": 1,
                "summary": "哑铃推举与上肢力量训练 45 分钟",
                "tags": ["strength"],
                "data": {"duration_min": 45},
            },
        ]:
            assert admin_cli.post("/v1/records", headers=csrf_hdr, json=rec).status_code == 201

        r_ai = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "claude-real",
                "name": "Claude 真语义验证",
                "client_kind": "mcp",
                "allowed_domains": ["ledger", "fitness"],
                "max_privacy_level": 1,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_ai.status_code == 201
        token = r_ai.json()["api_token"]
        mcp_cli = TestClient(app)

        # MCP client writes 2 memories into its own `claude-real` space
        for mem in [
            {
                "content": "偏好中浅烘耶加雪菲手冲，不加糖奶",
                "kind": "preference",
                "tags": ["coffee", "habit"],
            },
            {
                "content": "下周三坐航班去东京参加技术交流会",
                "kind": "memory",
                "tags": ["travel"],
            },
        ]:
            res = _mcp_call(
                mcp_cli,
                token,
                {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "add", "arguments": mem}},
            ).json()["result"]["structuredContent"]
            assert res["status"] == "committed" and res["domain"] == "claude-real"

        # Wait for real local bge-small-zh-v1.5 background worker to index all 5 active records
        assert _wait_until(
            lambda: (
                (e := admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"])["indexed_count"] == 5
                and e["missing_count"] == 0
                and e["pending_jobs"] == 0
            ),
            timeout=20.0,
            interval=0.2,
        )

        # 1. Cross-wording recall (zero literal character overlap on key entity):
        #    "早上喝什么饮品" -> recalls "偏好中浅烘耶加雪菲手冲，不加糖奶", NEVER leaks L0 secret!
        r_coffee = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "早上喝什么咖啡饮品"}},
            },
        ).json()["result"]["structuredContent"]
        assert r_coffee["mode"] == "hybrid"
        assert r_coffee["count"] >= 1
        assert "耶加雪菲" in r_coffee["results"][0]["text_summary"]
        assert all(r["entity_id"] != "exp_secret_coffee_l0" for r in r_coffee["results"])

        # 2. Cross-wording travel recall: "近期出差去日本坐飞机" -> recalls "下周三坐航班去东京参加技术交流会"
        r_travel = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "近期出差去日本坐飞机"}},
            },
        ).json()["result"]["structuredContent"]
        assert r_travel["mode"] == "hybrid"
        assert r_travel["count"] >= 1
        assert "东京" in r_travel["results"][0]["text_summary"]

        # 3. Cross-space business data recall: "乘轨道交通上下班花费" -> recalls ledger `exp_metro_real`
        r_metro = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "乘轨道交通上下班花费"}},
            },
        ).json()["result"]["structuredContent"]
        assert r_metro["mode"] == "hybrid"
        assert any(r["entity_id"] == "exp_metro_real" for r in r_metro["results"])
