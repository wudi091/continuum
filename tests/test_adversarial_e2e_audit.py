from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app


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


def _wait_until(predicate, *, timeout: float = 8.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


class _TopicEmbedder:
    @staticmethod
    def _vec(text: str) -> np.ndarray:
        t = text.lower()
        v = np.zeros(8, dtype=np.float32)
        if any(k in t for k in ("耶加雪菲", "手冲", "咖啡", "morning beverage")):
            v[0] = 1.0
        if any(k in t for k in ("东京", "出差", "航班", "japan flight")):
            v[1] = 1.0
        if any(k in t for k in ("血压", "体检", "blood pressure")):
            v[2] = 1.0
        if any(k in t for k in ("压力测试", "并发", "stress")):
            v[3] = 1.0
        if float(np.linalg.norm(v)) == 0.0:
            v[7] = 1.0
        return v / np.linalg.norm(v)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]) if texts else np.zeros((0, 8), dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._vec(query)


def test_backup_restore_preserves_mcp_client_kind_tool_allowlist_and_restarts_worker(tmp_path: Path) -> None:
    app = create_backend_app(
        tmp_path / "data",
        enable_semantic_search=True,
        enable_background_worker=True,
        worker_poll_interval=0.05,
        embedder=_TopicEmbedder(),
    )
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        assert (
            admin_cli.post(
                "/v1/apps",
                headers=csrf_hdr,
                json={"app_id": "biz-app", "name": "业务应用", "client_kind": "app", "allowed_domains": ["ledger"]},
            ).status_code
            == 201
        )
        r_mcp = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "claude-scoped",
                "name": "Claude 受限助手",
                "client_kind": "mcp",
                "allowed_domains": ["ledger"],
                "allowed_mcp_tools": ["search", "add"],
                "max_privacy_level": 1,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_mcp.status_code == 201
        token = r_mcp.json()["api_token"]
        mcp_cli = TestClient(app)

        # Write 1 pre-backup MCP memory, then lock down allowed_mcp_tools to ["search"] only
        r_add = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add", "arguments": {"content": "备份前偏好耶加雪菲手冲"}}},
        ).json()["result"]["structuredContent"]
        assert r_add["status"] == "committed" and r_add["domain"] == "claude-scoped"

        assert (
            admin_cli.patch(
                "/v1/apps/claude-scoped",
                headers=csrf_hdr,
                json={"allowed_mcp_tools": ["search"]},
            ).status_code
            == 200
        )
        assert _wait_until(
            lambda: admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"]["indexed_count"] == 1
        )

        # Create & verify atomic backup while background worker is running
        bkp = admin_cli.post("/v1/backups", headers=csrf_hdr)
        assert bkp.status_code == 201, bkp.text
        bkp_name = bkp.json()["backup"]["name"]
        assert admin_cli.post(f"/v1/backups/{bkp_name}/verify", headers=csrf_hdr).json()["valid"] is True

        # Mutate state after backup: add extra record & unlock `add` tool
        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={"domain": "ledger", "kind": "expense", "summary": "备份后多余记录", "data": {"amount": 100}},
            ).status_code
            == 201
        )
        assert (
            admin_cli.patch(
                "/v1/apps/claude-scoped",
                headers=csrf_hdr,
                json={"allowed_mcp_tools": ["search", "add"]},
            ).status_code
            == 200
        )

        # Restore backup while background worker is live
        rest = admin_cli.post(f"/v1/backups/restore?name={bkp_name}", headers=csrf_hdr)
        assert rest.status_code == 200, rest.text
        assert rest.json()["restored"] is True

        # 1. MCP client kind preserved (stays in client_kind=mcp, NOT leaked into client_kind=app!)
        mcp_apps = admin_cli.get("/v1/apps?client_kind=mcp", headers=csrf_hdr).json()["apps"]
        biz_apps = admin_cli.get("/v1/apps?client_kind=app", headers=csrf_hdr).json()["apps"]
        assert [a["app_id"] for a in mcp_apps] == ["claude-scoped"]
        assert "claude-scoped" not in {a["app_id"] for a in biz_apps}

        # 2. allowed_mcp_tools=["search"] security restriction preserved after restore!
        assert mcp_apps[0]["allowed_mcp_tools"] == ["search"]
        listed = [
            t["name"]
            for t in _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).json()["result"]["tools"]
        ]
        assert listed == ["search"]
        denied = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "add", "arguments": {"content": "恢复后不应允许写入"}}},
        ).json()["result"]
        assert denied["isError"] is True and "not exposed" in denied["content"][0]["text"]

        # 3. Post-backup record rolled back, pre-backup memory preserved, and worker restarted & re-indexed!
        assert admin_cli.get("/v1/records?domain=ledger", headers=csrf_hdr).json()["records"] == []
        assert _wait_until(
            lambda: (
                (e := admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"])["worker_running"] is True
                and e["indexed_count"] == 1
                and e["missing_count"] == 0
            ),
            timeout=6.0,
        )
        recall = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "morning beverage"}}},
        ).json()["result"]["structuredContent"]
        assert recall["mode"] == "hybrid" and recall["count"] == 1


def test_pure_sandbox_mcp_client_and_l2_hybrid_redaction(tmp_path: Path) -> None:
    app = create_backend_app(
        tmp_path / "data",
        enable_semantic_search=True,
        enable_background_worker=True,
        worker_poll_interval=0.05,
        embedder=_TopicEmbedder(),
    )
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)
        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={"domain": "ledger", "kind": "expense", "summary": "耶加雪菲账单", "data": {"amount": 50}},
            ).status_code
            == 201
        )

        # 1. Pure sandbox MCP client: allowed_domains=[] + can_write=True
        r_sb = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "sandbox-ai",
                "name": "纯沙箱 AI",
                "client_kind": "mcp",
                "allowed_domains": [],
                "max_privacy_level": 1,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_sb.status_code == 201
        sb_tok = r_sb.json()["api_token"]
        mcp_cli = TestClient(app)

        add_sb = _mcp_call(
            mcp_cli,
            sb_tok,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "add", "arguments": {"content": "沙箱内的手冲咖啡笔记"}}},
        ).json()["result"]["structuredContent"]
        assert add_sb["domain"] == "sandbox-ai"

        # Can semantically search its own sandbox space, NEVER sees ledger!
        sr_sb = _mcp_call(
            mcp_cli,
            sb_tok,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "morning beverage"}}},
        ).json()["result"]["structuredContent"]
        assert sr_sb["mode"] == "hybrid"
        assert [r["domain"] for r in sr_sb["results"]] == ["sandbox-ai"]

        # Explicit ledger read denied
        deny_led = _mcp_call(
            mcp_cli,
            sb_tok,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search", "arguments": {"domains": ["ledger"]}}},
        ).json()["result"]
        assert deny_led["isError"] is True and "not permitted" in deny_led["content"][0]["text"]

        # 2. L2 aggregate MCP client: hybrid search STILL strips text_summary and non-numeric fields!
        r_l2 = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "health-l2",
                "name": "L2 健康统计",
                "client_kind": "mcp",
                "allowed_domains": [],
                "max_privacy_level": 2,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_l2.status_code == 201
        l2_tok = r_l2.json()["api_token"]

        add_l2 = _mcp_call(
            mcp_cli,
            l2_tok,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "add",
                    "arguments": {
                        "content": "体检血压测量记录",
                        "data": {"systolic": 118, "diastolic": 76, "phone": "13800138000", "memo": "早晨空腹"},
                    },
                },
            },
        ).json()["result"]["structuredContent"]
        assert add_l2["status"] == "committed" and add_l2["domain"] == "health-l2"

        sr_l2 = _mcp_call(
            mcp_cli,
            l2_tok,
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "blood pressure"}}},
        ).json()["result"]["structuredContent"]
        assert sr_l2["mode"] == "hybrid" and sr_l2["count"] == 1
        hit = sr_l2["results"][0]
        assert "text_summary" not in hit
        assert hit["payload"] == {"systolic": 118, "diastolic": 76}
        assert sr_l2["redacted_count"] >= 2


def test_record_update_and_delete_updates_semantic_vectors_and_prunes_stale(tmp_path: Path) -> None:
    app = create_backend_app(
        tmp_path / "data",
        enable_semantic_search=True,
        enable_background_worker=True,
        worker_poll_interval=0.05,
        embedder=_TopicEmbedder(),
    )
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        r_create = admin_cli.post(
            "/v1/records",
            headers=csrf_hdr,
            json={"domain": "notes", "kind": "note", "entity_id": "pref_01", "summary": "喜欢耶加雪菲手冲", "data": {}},
        )
        assert r_create.status_code == 201
        assert _wait_until(lambda: admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"]["indexed_count"] == 1)

        s1 = admin_cli.post("/v1/search", headers=csrf_hdr, json={"query": "morning beverage"}).json()
        assert [r["entity_id"] for r in s1["results"]] == ["pref_01"]

        # Update summary to a completely different topic -> old vector superseded & pruned, new vector indexed!
        assert (
            admin_cli.patch(
                "/v1/records/pref_01",
                headers=csrf_hdr,
                json={"summary": "下周三去东京出差航班", "expected_revision": 1},
            ).status_code
            == 200
        )
        assert _wait_until(
            lambda: (
                (e := admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"])["indexed_count"] == 1
                and e["missing_count"] == 0
                and e["pending_jobs"] == 0
            )
        )
        s_old = admin_cli.post("/v1/search", headers=csrf_hdr, json={"query": "morning beverage"}).json()
        assert s_old["results"] == []
        s_new = admin_cli.post("/v1/search", headers=csrf_hdr, json={"query": "japan flight"}).json()
        assert [r["entity_id"] for r in s_new["results"]] == ["pref_01"]

        # Delete record -> semantic search immediately stops returning it and indexable count drops to 0!
        assert admin_cli.delete("/v1/records/pref_01?expected_revision=2", headers=csrf_hdr).status_code == 200
        s_del = admin_cli.post("/v1/search", headers=csrf_hdr, json={"query": "japan flight"}).json()
        assert s_del["results"] == []
        emb_after_del = admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"]
        assert emb_after_del["total_indexable"] == 0 and emb_after_del["indexed_count"] == 0


def test_concurrent_writes_and_semantic_searches_under_active_worker(tmp_path: Path) -> None:
    app = create_backend_app(
        tmp_path / "data",
        enable_semantic_search=True,
        enable_background_worker=True,
        worker_poll_interval=0.03,
        embedder=_TopicEmbedder(),
    )
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)
        r_ai = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "stress-mcp",
                "name": "并发压力 MCP",
                "client_kind": "mcp",
                "allowed_domains": [],
                "max_privacy_level": 1,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_ai.status_code == 201
        token = r_ai.json()["api_token"]

        def _worker_add(i: int) -> int:
            cli = TestClient(app)
            resp = _mcp_call(
                cli,
                token,
                {
                    "jsonrpc": "2.0",
                    "id": i,
                    "method": "tools/call",
                    "params": {"name": "add", "arguments": {"content": f"并发压力测试记忆 #{i}"}},
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()["result"]
            assert body["isError"] is False, body
            return 1

        def _worker_search(i: int) -> int:
            cli = TestClient(app)
            resp = _mcp_call(
                cli,
                token,
                {
                    "jsonrpc": "2.0",
                    "id": 100 + i,
                    "method": "tools/call",
                    "params": {"name": "search", "arguments": {"query": "stress"}},
                },
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["result"]["isError"] is False
            return 1

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_worker_add, i) for i in range(12)] + [pool.submit(_worker_search, i) for i in range(12)]
            for fut in concurrent.futures.as_completed(futs):
                assert fut.result() == 1

        assert _wait_until(
            lambda: (
                (e := admin_cli.get("/v1/status", headers=csrf_hdr).json()["embedding"])["total_indexable"] == 12
                and e["indexed_count"] == 12
                and e["missing_count"] == 0
                and e["pending_jobs"] == 0
            ),
            timeout=8.0,
        )


def test_validation_hardening_blank_names_bad_domains_and_bad_tags(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        # 1. Blank whitespace name on POST /v1/apps rejected with 422
        assert (
            admin_cli.post(
                "/v1/apps",
                headers=csrf_hdr,
                json={"app_id": "blank-name", "name": "   ", "client_kind": "mcp"},
            ).status_code
            == 422
        )

        # 2. Invalid domain identifier on POST /v1/apps rejected with 422
        assert (
            admin_cli.post(
                "/v1/apps",
                headers=csrf_hdr,
                json={"app_id": "bad-dom", "name": "Bad Dom", "client_kind": "mcp", "allowed_domains": ["../evil"]},
            ).status_code
            == 422
        )

        # 3. Create valid MCP client, then test blank name on PATCH /v1/apps/{id} -> 422
        r_ok = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "tag-tester",
                "name": "Tag Tester",
                "client_kind": "mcp",
                "allowed_domains": [],
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_ok.status_code == 201
        token = r_ok.json()["api_token"]

        assert (
            admin_cli.patch(
                "/v1/apps/tag-tester",
                headers=csrf_hdr,
                json={"name": "   "},
            ).status_code
            == 422
        )

        # 4. Non-list `tags` string on MCP `add` rejected cleanly instead of exploding string into characters!
        mcp_cli = TestClient(app)
        r_bad_tags = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "add", "arguments": {"content": "测试标签校验", "tags": "coffee"}},
            },
        ).json()["result"]
        assert r_bad_tags["isError"] is True
        assert "tags" in r_bad_tags["content"][0]["text"]
