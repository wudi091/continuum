"""Tests for lightweight lexical fallback search (no vector RAG) and Stage-3 model answer synthesis."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.retrieval import record_search


ADMIN = {"Authorization": "Bearer search-test"}
NOW = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)


def test_literal_fast_path_cached_plan_and_stage3_answer(tmp_path):
    plan_calls = []
    answer_calls = []

    def complete(messages, schema, *, max_tokens):
        payload = json.loads(messages[-1]["content"])
        if payload.get("task") == "answer":
            answer_calls.append(payload)
            return {"answer": f"找到 {payload['facts']['record_count']} 条匹配记录。"}
        plan_calls.append(payload["question"])
        return {
            "mode": "search", "table": "", "dates": [], "order": "all", "take": 1, "offset": 0,
            "evidence": "completed", "summary_contains": "", "filters": [], "measure": "",
            "operands": [], "report": None, "topic": "猫三联", "clarification": "",
        }

    model = SimpleNamespace(complete_json=complete, close=lambda: None)
    app = create_backend_app(tmp_path, models_dir=tmp_path, search_model=model,
                             enable_semantic_search=False, enable_background_worker=False, admin_token="search-test")
    with TestClient(app, headers=ADMIN) as client:
        for key, domain in (("a", "pets"), ("b", "clinic")):
            client.post("/v1/records", json={
                "domain": domain, "entity_id": key, "kind": "shot",
                "summary": "打了猫三联疫苗", "data": {"status": "completed"},
            }).raise_for_status()

        # Short literal query skips Stage-2 planning, still feeds Stage-3 model answer
        direct = client.post("/v1/search", json={"query": "猫三联"}).json()
        assert direct["count"] == 2 and direct["search_plan"]["intent_source"] == "literal"
        assert direct["answer_source"] == "model" and "2 条匹配记录" in direct["answer"]
        assert not plan_calls and len(answer_calls) == 1

        # Question invokes Stage-2 planner -> delegates to lexical lookup -> Stage-3 model answer
        question = "完成了哪些疫苗注射？"
        for domain, expected in (("pets", "a"), ("clinic", "b")):
            result = client.post("/v1/search", json={"query": question, "domains": [domain]}).json()
            assert [r["entity_id"] for r in result["results"]] == [expected]
            assert result["answer_source"] == "model"
        client.delete("/v1/records/b").raise_for_status()
        assert client.post("/v1/search", json={"query": question, "domains": ["clinic"]}).json()["count"] == 0
        # Stage-2 plan cached once; Stage-3 answers are NEVER cached across private callers/revisions
        assert plan_calls == [question]
        assert len(answer_calls) == 4


def test_lexical_fallback_date_bounds_and_evidence_filters_without_rag(tmp_path):
    app = create_backend_app(
        tmp_path, models_dir=tmp_path, admin_token="search-test",
        enable_semantic_search=False, enable_background_worker=False,
    )
    with TestClient(app, headers=ADMIN) as client:
        client.post("/v1/records", json={
            "entity_id": "coffee-1", "domain": "life", "kind": "note",
            "occurred_at": "2026-12-08T09:00:00+08:00", "summary": "清晨手冲咖啡",
            "data": {"status": "completed"},
        }).raise_for_status()
        client.post("/v1/records", json={
            "entity_id": "flight-1", "domain": "travel", "kind": "booking",
            "occurred_at": "2026-12-10T10:00:00+08:00", "summary": "东京航班预约",
            "data": {"status": "scheduled"},
        }).raise_for_status()
        client.post("/v1/records", json={
            "entity_id": "flight-cancel", "domain": "travel", "kind": "booking",
            "occurred_at": "2026-12-11T10:00:00+08:00", "summary": "东京航班",
            "data": {"status": "cancelled"},
        }).raise_for_status()

        # Pure lexical search with no model -> deterministic fallback answer
        lex = client.post("/v1/search", json={"query": "手冲咖啡"}).json()
        assert lex["mode"] == "lexical" and lex["answer_source"] == "fallback"
        assert [r["entity_id"] for r in lex["results"]] == ["coffee-1"]

        # Explicit evidence & date bounds respected
        planned = client.post("/v1/search", json={"query": "东京", "evidence": "planned"}).json()
        assert [r["entity_id"] for r in planned["results"]] == ["flight-1"]

        cancelled = client.post("/v1/search", json={"query": "东京", "evidence": "cancelled"}).json()
        assert [r["entity_id"] for r in cancelled["results"]] == ["flight-cancel"]

        ranged = client.post("/v1/search", json={
            "query": "东京", "start": "2026-12-10", "end": "2026-12-10", "timezone": "Asia/Shanghai",
        }).json()
        assert [r["entity_id"] for r in ranged["results"]] == ["flight-1"]

        # Deterministic calendar extraction without LLM
        state = app.state.backend
        plan, (mode, hits, _) = record_search.fallback_search(
            state.index, "12月8日 咖啡", timezone_name="Asia/Shanghai", now=NOW,
        )
        assert mode == "lexical"
        assert plan.start is not None and plan.start.date().isoformat() == "2026-12-08"
        assert [ev.entity_id for ev, _ in hits] == ["coffee-1"]

        # MCP fallback search respects privacy & evidence
        gw = ContinuumMCPGateway(vault=state.vault, index=state.index)
        mcp = gw.search(caller="cloud_agent", query="东京", evidence="planned")
        assert mcp["mode"] == "lexical" and [r["entity_id"] for r in mcp["results"]] == ["flight-1"]
