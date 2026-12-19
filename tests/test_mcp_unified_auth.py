from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.mcp_server.server import StdioMCPBridge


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
    csrf = res.json()["csrf_token"]
    return {"X-Continuum-CSRF": csrf}


def _mcp_call(
    client: TestClient,
    token: str | None,
    payload: dict[str, Any] | list[Any],
):
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return client.post("/mcp", json=payload, headers=headers)


def test_mcp_requires_unified_auth_and_logs_failed_probe(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        anon = TestClient(app)
        # 1. Missing Authorization header -> 401
        r1 = _mcp_call(anon, None, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert r1.status_code == 401
        assert "WWW-Authenticate" in r1.headers

        # 2. Bogus Bearer token -> 401
        r2 = _mcp_call(anon, "ctm_svc_invalid_token_xyz", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert r2.status_code == 401

        # 3. GET /mcp unauthenticated -> 401
        assert anon.get("/mcp").status_code == 401

        # 4. Both failed probes logged in auth_events
        ev_res = admin_cli.get("/v1/auth/events?limit=20", headers=csrf_hdr)
        assert ev_res.status_code == 200
        failed = [e for e in ev_res.json()["events"] if e["event_type"] == "mcp_auth_failed"]
        assert len(failed) >= 2


def test_mcp_scoped_readonly_app_enforces_domain_privacy_and_write_denial(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        # Seed L0 secret ledger record, L1 ledger record with sensitive keys, and L1 diary record
        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={
                    "domain": "ledger",
                    "kind": "expense",
                    "entity_id": "exp_secret_l0",
                    "privacy_level": 0,
                    "summary": "绝密银行密码费用",
                    "data": {"title": "L0 绝密", "amount_fen": 9999},
                },
            ).status_code
            == 201
        )
        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={
                    "domain": "ledger",
                    "kind": "expense",
                    "entity_id": "exp_coffee_l1",
                    "privacy_level": 1,
                    "summary": "买咖啡消费 52 元",
                    "data": {
                        "title": "手冲咖啡",
                        "amount_fen": 5200,
                        "phone": "13800138000",
                        "private_note": "不要给 AI 看",
                    },
                },
            ).status_code
            == 201
        )
        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={
                    "domain": "diary",
                    "kind": "entry",
                    "entity_id": "diary_01",
                    "privacy_level": 1,
                    "summary": "私人日记咖啡想法",
                    "data": {"text": "今天写日记"},
                },
            ).status_code
            == 201
        )

        # Register read-only, ledger-only, L1-floor AI MCP client with scoped service token
        r_ai = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "claude-ledger",
                "name": "Claude 账本助手",
                "client_kind": "mcp",
                "allowed_domains": ["ledger"],
                "max_privacy_level": 1,
                "can_write": False,
                "issue_service_token": True,
                "service_token_ttl_days": 7,
            },
        )
        assert r_ai.status_code == 201, r_ai.text
        token = r_ai.json()["api_token"]
        assert token

        mcp_cli = TestClient(app)

        # 1. initialize + notification + ping + GET 405 + DELETE 204
        init_res = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "pytest-mcp", "version": "1.0"}},
            },
        )
        assert init_res.status_code == 200
        init_body = init_res.json()["result"]
        assert init_body["protocolVersion"] == "2025-03-26"
        assert "claude-ledger" in init_body["instructions"]

        notif_res = _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert notif_res.status_code == 202

        ping_res = _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping_res.status_code == 200 and ping_res.json()["result"] == {}

        assert mcp_cli.get("/mcp", headers={"Authorization": f"Bearer {token}"}).status_code == 405
        assert mcp_cli.delete("/mcp", headers={"Authorization": f"Bearer {token}"}).status_code == 204

        # 2. tools/list ONLY exposes read tools (`search`, `list_schemas`) for read-only client (`add`/`update`/`delete` hidden)
        tools_res = _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_res.json()["result"]["tools"]]
        assert tool_names == ["search", "list_schemas"]

        # 3. Removed legacy tools return JSON-RPC -32602 (Unknown MCP tool)
        for removed in (
            "query_records",
            "timeline_query",
            "search_memory",
            "get_coverage",
            "run_review_diff",
            "append_event",
            "manage_proposals",
        ):
            r_old = _mcp_call(
                mcp_cli,
                token,
                {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": removed, "arguments": {}}},
            ).json()
            assert r_old["error"]["code"] == -32602, (removed, r_old)

        # 4. search (no query) hides L0 secret, scrubs sensitive keys, never leaks diary
        qr_res = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "search", "arguments": {}}},
        )
        qr_data = qr_res.json()["result"]["structuredContent"]
        assert [r["entity_id"] for r in qr_data["results"]] == ["exp_coffee_l1"]
        payload = qr_data["results"][0]["payload"]
        assert payload["amount_fen"] == 5200
        assert "phone" not in payload and "private_note" not in payload
        assert qr_data["redacted_count"] == 3  # 1 blocked L0 + 2 scrubbed sensitive keys

        # 5. search (with query) cannot see diary or L0 secret
        sr_res = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"query": "咖啡"}},
            },
        )
        sr_data = sr_res.json()["result"]["structuredContent"]
        assert [r["entity_id"] for r in sr_data["results"]] == ["exp_coffee_l1"]

        # 6. Cross-domain escape denied & audited
        esc_res = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "search", "arguments": {"domains": ["diary"]}},
            },
        )
        esc_body = esc_res.json()["result"]
        assert esc_body["isError"] is True
        assert "not permitted" in esc_body["content"][0]["text"]

        # 7. Write escalation (`add`) on read-only app denied & audited
        wr_res = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "add",
                    "arguments": {
                        "content": "越权写入测试",
                        "kind": "note",
                    },
                },
            },
        )
        assert wr_res.json()["result"]["isError"] is True
        assert "read-only" in wr_res.json()["result"]["content"][0]["text"]

        # 8. Dual audit verification (auth_events + mcp_audit_log)
        auth_events = admin_cli.get("/v1/auth/events?limit=50", headers=csrf_hdr).json()["events"]
        ev_types = [e["event_type"] for e in auth_events if e.get("app_id") == "claude-ledger"]
        assert "mcp_initialized" in ev_types
        assert "mcp_tool_call" in ev_types
        assert ev_types.count("mcp_access_denied") >= 2

        audit_logs = admin_cli.get("/v1/audit?limit=50", headers=csrf_hdr).json()["logs"]
        mcp_logs = [l for l in audit_logs if l["caller"] == "mcp:claude-ledger"]
        assert any(l["tool_name"] == "search" and l["redacted_count"] == 3 for l in mcp_logs)
        assert any(l["tool_name"] == "denied:add" for l in mcp_logs)


def test_mcp_writable_agent_commit_idempotency_and_instant_revocation(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        r_app = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "fitness-coach",
                "name": "AI 健身教练",
                "client_kind": "mcp",
                "allowed_domains": ["fitness"],
                "max_privacy_level": 1,
                "can_write": True,
                "issue_service_token": True,
            },
        )
        assert r_app.status_code == 201
        token = r_app.json()["api_token"]
        mcp_cli = TestClient(app)

        # 1. tools/list exposes read + write tools (and `add` has no `domain` param when writable_domains is unset)
        tool_defs = _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()["result"]["tools"]
        assert [t["name"] for t in tool_defs] == ["search", "list_schemas", "add", "update", "delete"]
        add_def = next(t for t in tool_defs if t["name"] == "add")
        assert "domain" not in add_def["inputSchema"]["properties"]

        # 2. Idempotent add writes strictly into its own `fitness-coach` client-ID space (NOT `fitness`!)
        write_payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "add",
                "arguments": {
                    "content": "早间引体向上 4 组",
                    "kind": "workout",
                    "data": {"reps": 32},
                    "idempotency_key": "coach_001",
                    "event_time": "2026-12-08T07:30:00Z",
                    "privacy_level": 1,
                },
            },
        }
        r_w1 = _mcp_call(mcp_cli, token, write_payload).json()["result"]["structuredContent"]
        assert r_w1["status"] == "committed"
        assert r_w1["domain"] == "fitness-coach"
        r_w2 = _mcp_call(mcp_cli, token, write_payload).json()["result"]["structuredContent"]
        assert r_w2["status"] == "duplicate_ignored"
        assert r_w2["event_id"] == r_w1["event_id"]

        # Verify record sits in `fitness-coach` space (visible via record-schemas domains & /v1/records), NOT `fitness`
        schemas_body = admin_cli.get("/v1/record-schemas", headers=csrf_hdr).json()
        assert "fitness-coach" in schemas_body["domains"]
        own_recs = admin_cli.get("/v1/records?domain=fitness-coach", headers=csrf_hdr).json()["records"]
        assert len(own_recs) == 1 and own_recs[0]["source_id"] == "mcp:fitness-coach"
        assert admin_cli.get("/v1/records?domain=fitness", headers=csrf_hdr).json()["records"] == []

        # Client can immediately search and recall from its own `fitness-coach` space!
        recall = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "引体向上"}}},
        ).json()["result"]["structuredContent"]
        assert len(recall["results"]) == 1
        assert recall["results"][0]["domain"] == "fitness-coach"

        # 3. Writing L0 event rejected (below app's L1 floor)
        r_l0 = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "add",
                    "arguments": {
                        "content": "越级 L0 写入",
                        "privacy_level": 0,
                    },
                },
            },
        ).json()["result"]
        assert r_l0["isError"] is True and "privacy floor L1" in r_l0["content"][0]["text"]

        # 4. Attempting to write into another space (even an authorized read space like 'fitness' or 'ledger') is rejected!
        for forbidden_target in ("fitness", "ledger"):
            r_cross = _mcp_call(
                mcp_cli,
                token,
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "add",
                        "arguments": {
                            "content": "越域写入",
                            "domain": forbidden_target,
                        },
                    },
                },
            ).json()["result"]
            assert r_cross["isError"] is True and "not permitted to write to domain" in r_cross["content"][0]["text"]

        # 5. Instant revocation via DELETE /v1/apps/fitness-coach kills MCP access immediately
        assert admin_cli.delete("/v1/apps/fitness-coach", headers=csrf_hdr).status_code == 200
        r_after = _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 5, "method": "tools/list"})
        assert r_after.status_code == 401


def test_mcp_l2_aggregate_redaction_and_jsonrpc_batch(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)
        admin_cli.post(
            "/v1/records",
            headers=csrf_hdr,
            json={
                "domain": "fitness",
                "kind": "weight",
                "entity_id": "wt_01",
                "privacy_level": 2,
                "summary": "晨起体重记录",
                "data": {"weight_kg": 68.5, "memo": "早餐前"},
            },
        )
        admin_cli.post(
            "/v1/records",
            headers=csrf_hdr,
            json={
                "domain": "fitness",
                "kind": "note",
                "entity_id": "note_l1",
                "privacy_level": 1,
                "summary": "L1 训练感受",
                "data": {"note": "有点累"},
            },
        )
        r_bot = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "analytics-l2",
                "name": "L2 统计分析",
                "client_kind": "mcp",
                "allowed_domains": None,
                "max_privacy_level": 2,
                "can_write": False,
                "issue_service_token": True,
            },
        )
        token = r_bot.json()["api_token"]
        mcp_cli = TestClient(app)

        # JSON-RPC 2.0 batch request
        batch_res = _mcp_call(
            mcp_cli,
            token,
            [
                {"jsonrpc": "2.0", "id": 10, "method": "ping"},
                {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "search", "arguments": {}}},
            ],
        )
        assert batch_res.status_code == 200
        items = batch_res.json()
        assert len(items) == 2
        assert items[0]["id"] == 10 and items[0]["result"] == {}
        qr = items[1]["result"]["structuredContent"]
        assert [r["entity_id"] for r in qr["results"]] == ["wt_01"]
        assert "text_summary" not in qr["results"][0]
        assert qr["results"][0]["payload"] == {"weight_kg": 68.5}


def test_stdio_mcp_bridge_end_to_end_and_revocation(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)
        admin_cli.post(
            "/v1/records",
            headers=csrf_hdr,
            json={
                "domain": "ledger",
                "kind": "expense",
                "entity_id": "exp_bridge_01",
                "privacy_level": 1,
                "summary": "午饭拉面",
                "data": {"amount_fen": 3800},
            },
        )
        r_app = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "desktop-claude",
                "name": "Claude Desktop",
                "client_kind": "mcp",
                "allowed_domains": ["ledger"],
                "max_privacy_level": 1,
                "can_write": False,
                "issue_service_token": True,
            },
        )
        token = r_app.json()["api_token"]
        http_cli = TestClient(app)

        def _testclient_transport(payload: Any) -> tuple[int, Any]:
            resp = http_cli.post(
                "/mcp",
                json=payload,
                headers={"Authorization": f"Bearer {token}", "User-Agent": "continuum-mcp-stdio/0.2"},
            )
            return resp.status_code, (resp.json() if resp.text.strip() else None)

        bridge = StdioMCPBridge("http://127.0.0.1:8765", token, transport=_testclient_transport)

        stdin_lines = "\n".join(
            [
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                "{broken json",
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {}}}),
            ]
        ) + "\n"
        out_buf = io.StringIO()
        bridge.serve(io.StringIO(stdin_lines), out_buf)

        responses = [json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()]
        assert len(responses) == 3
        assert responses[0]["id"] == 1 and responses[0]["result"]["serverInfo"]["name"] == "continuum"
        assert responses[1]["error"]["code"] == -32700
        assert responses[2]["id"] == 2
        assert responses[2]["result"]["structuredContent"]["results"][0]["entity_id"] == "exp_bridge_01"

        # Now revoke token -> bridge returns clean JSON-RPC -32001 error without crashing
        tokens = admin_cli.get("/v1/apps/desktop-claude/tokens", headers=csrf_hdr).json()["tokens"]
        tok_id = tokens[0]["token_id"]
        assert admin_cli.delete(f"/v1/apps/desktop-claude/tokens/{tok_id}", headers=csrf_hdr).status_code == 200

        out_after = io.StringIO()
        bridge.serve(
            io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/list"}) + "\n"),
            out_after,
        )
        err_resp = json.loads(out_after.getvalue().strip())
        assert err_resp["id"] == 9
        assert err_resp["error"]["code"] == -32001
        assert "401" in err_resp["error"]["message"]


def test_mcp_client_kind_filtering_and_live_permission_patch(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        for rec in [
            {"domain": "ledger", "kind": "expense", "entity_id": "exp_p1", "privacy_level": 1, "summary": "咖啡", "data": {"amount": 40}},
            {"domain": "ledger", "kind": "expense", "entity_id": "exp_p0", "privacy_level": 0, "summary": "绝密", "data": {"amount": 999}},
            {"domain": "fitness", "kind": "workout", "entity_id": "wk_p1", "privacy_level": 1, "summary": "深蹲", "data": {"reps": 25}},
        ]:
            assert admin_cli.post("/v1/records", headers=csrf_hdr, json=rec).status_code == 201

        assert (
            admin_cli.post(
                "/v1/apps",
                headers=csrf_hdr,
                json={"app_id": "biz-wallet", "name": "钱包 App", "client_kind": "app", "allowed_domains": ["ledger"]},
            ).status_code
            == 201
        )
        r_mcp = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "cursor-ai",
                "name": "Cursor 助手",
                "client_kind": "mcp",
                "allowed_domains": ["ledger"],
                "max_privacy_level": 1,
                "can_write": False,
                "issue_service_token": True,
            },
        )
        assert r_mcp.status_code == 201
        assert r_mcp.json()["app"]["client_kind"] == "mcp"
        token = r_mcp.json()["api_token"]

        mcp_list = admin_cli.get("/v1/apps?client_kind=mcp", headers=csrf_hdr).json()["apps"]
        app_list = admin_cli.get("/v1/apps?client_kind=app", headers=csrf_hdr).json()["apps"]
        assert [a["app_id"] for a in mcp_list] == ["cursor-ai"]
        assert "biz-wallet" in {a["app_id"] for a in app_list}
        assert "cursor-ai" not in {a["app_id"] for a in app_list}

        mcp_cli = TestClient(app)

        # Before PATCH: fitness domain denied, `add` hidden
        r_fit_before = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search", "arguments": {"domains": ["fitness"]}}},
        ).json()["result"]
        assert r_fit_before["isError"] is True

        # Live PATCH: grant fitness domain + enable write -> SAME token immediately picks up new permissions!
        r_patch = admin_cli.patch(
            "/v1/apps/cursor-ai",
            headers=csrf_hdr,
            json={
                "name": "Cursor 全能助手",
                "allowed_domains": ["ledger", "fitness"],
                "max_privacy_level": 1,
                "can_write": True,
            },
        )
        assert r_patch.status_code == 200, r_patch.text
        assert r_patch.json()["app"]["allowed_domains"] == ["fitness", "ledger"]
        assert r_patch.json()["app"]["can_write"] is True

        r_fit_after = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"domains": ["fitness"]}}},
        ).json()["result"]["structuredContent"]
        assert [r["entity_id"] for r in r_fit_after["results"]] == ["wk_p1"]

        tools_after = [
            t["name"]
            for t in _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}).json()["result"]["tools"]
        ]
        assert tools_after == ["search", "list_schemas", "add", "update", "delete"]

        # PATCH allowed_domains=null grants all domains + L0 floor
        r_all = admin_cli.patch(
            "/v1/apps/cursor-ai",
            headers=csrf_hdr,
            json={"allowed_domains": None, "max_privacy_level": 0},
        )
        assert r_all.status_code == 200 and r_all.json()["app"]["allowed_domains"] is None
        qr_all = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search", "arguments": {}}},
        ).json()["result"]["structuredContent"]
        assert {"exp_p1", "exp_p0", "wk_p1"} <= {r["entity_id"] for r in qr_all["results"]}

        evs = admin_cli.get("/v1/auth/events?limit=20", headers=csrf_hdr).json()["events"]
        assert any(e["event_type"] == "client_permissions_updated" and e["app_id"] == "cursor-ai" for e in evs)


def test_mcp_tool_exposure_allowlist_and_live_toggle(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        assert (
            admin_cli.post(
                "/v1/records",
                headers=csrf_hdr,
                json={
                    "domain": "ledger",
                    "kind": "expense",
                    "entity_id": "exp_tool_01",
                    "privacy_level": 1,
                    "summary": "手冲豆采购 88 元",
                    "data": {"amount_fen": 8800},
                },
            ).status_code
            == 201
        )

        # 1. Removed or unknown tool names in allowed_mcp_tools are rejected with 422
        for bad_tool in ("query_records", "append_event", "drop_database"):
            r_bad = admin_cli.post(
                "/v1/apps",
                headers=csrf_hdr,
                json={
                    "app_id": f"bad-{bad_tool}",
                    "name": "Bad Tool AI",
                    "client_kind": "mcp",
                    "allowed_mcp_tools": ["search", bad_tool],
                },
            )
            assert r_bad.status_code == 422, bad_tool

        # 2. Create writable client exposing ONLY `search` (hiding `add` despite can_write=True)
        r_ai = admin_cli.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "minimal-reader",
                "name": "极简检索 AI",
                "client_kind": "mcp",
                "allowed_domains": ["ledger"],
                "max_privacy_level": 1,
                "can_write": True,
                "allowed_mcp_tools": ["search"],
                "issue_service_token": True,
            },
        )
        assert r_ai.status_code == 201, r_ai.text
        assert r_ai.json()["app"]["allowed_mcp_tools"] == ["search"]
        token = r_ai.json()["api_token"]
        mcp_cli = TestClient(app)

        # 3. tools/list only exposes `search`
        listed_1 = [
            t["name"]
            for t in _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()["result"]["tools"]
        ]
        assert listed_1 == ["search"]

        # 4. Exposed tool `search` succeeds
        sr = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"query": "手冲豆"}}},
        ).json()["result"]["structuredContent"]
        assert [r["entity_id"] for r in sr["results"]] == ["exp_tool_01"]

        # 5. Hidden valid tool `add` is rejected with PermissionError + dual audit logs
        denied_add = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "add", "arguments": {"content": "不允许暴露时写入"}},
            },
        ).json()["result"]
        assert denied_add["isError"] is True
        assert "not exposed" in denied_add["content"][0]["text"]

        auth_events = admin_cli.get("/v1/auth/events?limit=30", headers=csrf_hdr).json()["events"]
        assert any(
            e["event_type"] == "mcp_access_denied"
            and e.get("app_id") == "minimal-reader"
            and e.get("detail", {}).get("tool") == "add"
            for e in auth_events
        )
        audit_logs = admin_cli.get("/v1/audit?limit=30", headers=csrf_hdr).json()["logs"]
        assert any(
            l["caller"] == "mcp:minimal-reader" and l["tool_name"] == "denied:add"
            for l in audit_logs
        )

        # 6. PATCH with invalid/removed tool name -> 422
        assert (
            admin_cli.patch(
                "/v1/apps/minimal-reader",
                headers=csrf_hdr,
                json={"allowed_mcp_tools": ["timeline_query"]},
            ).status_code
            == 422
        )

        # 7. Live PATCH exposes `add` -> immediately visible & callable on the SAME token
        r_both = admin_cli.patch(
            "/v1/apps/minimal-reader",
            headers=csrf_hdr,
            json={"allowed_mcp_tools": ["add", "search"]},
        )
        assert r_both.status_code == 200, r_both.text
        assert r_both.json()["app"]["allowed_mcp_tools"] == ["search", "add"]
        listed_2 = [
            t["name"]
            for t in _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 5, "method": "tools/list"}).json()["result"]["tools"]
        ]
        assert listed_2 == ["search", "add"]

        ok_add = _mcp_call(
            mcp_cli,
            token,
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "add", "arguments": {"content": "热更新后成功写入"}},
            },
        ).json()["result"]["structuredContent"]
        assert ok_add["status"] == "committed"
        assert ok_add["domain"] == "minimal-reader"

        # 8. Live PATCH allowed_mcp_tools=[] hides ALL tools and blocks `search`
        r_empty = admin_cli.patch(
            "/v1/apps/minimal-reader",
            headers=csrf_hdr,
            json={"allowed_mcp_tools": []},
        )
        assert r_empty.status_code == 200
        assert r_empty.json()["app"]["allowed_mcp_tools"] == []
        assert (
            _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 7, "method": "tools/list"}).json()["result"]["tools"]
            == []
        )
        denied_search = _mcp_call(
            mcp_cli,
            token,
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "search", "arguments": {}}},
        ).json()["result"]
        assert denied_search["isError"] is True and "not exposed" in denied_search["content"][0]["text"]

        # 9. Live PATCH allowed_mcp_tools=None + can_write=False restores auto-eligible set (ONLY `search`)
        r_auto = admin_cli.patch(
            "/v1/apps/minimal-reader",
            headers=csrf_hdr,
            json={"allowed_mcp_tools": None, "can_write": False},
        )
        assert r_auto.status_code == 200
        assert r_auto.json()["app"]["allowed_mcp_tools"] is None
        listed_auto = [
            t["name"]
            for t in _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 9, "method": "tools/list"}).json()["result"]["tools"]
        ]
        assert listed_auto == ["search", "list_schemas"]

        evs_final = admin_cli.get("/v1/auth/events?limit=30", headers=csrf_hdr).json()["events"]
        assert any(
            e["event_type"] == "client_permissions_updated"
            and e.get("app_id") == "minimal-reader"
            and "allowed_mcp_tools" in e.get("detail", {})
            for e in evs_final
        )


def test_mcp_per_app_writable_domains_crud_schema_validation_and_isolation(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    with TestClient(app) as admin_cli:
        csrf_hdr = _bootstrap_admin(admin_cli)

        # Install 3 apps: workout (will be read+write), ledger (read-only), diary (no access)
        admin_cli.put("/v1/apps/opengym/installation", headers=csrf_hdr, json={
            "name": "OpenGym",
            "domain": "workout",
            "tables": {
                "session": {
                    "description": "每次健身训练记录",
                    "search_aliases": ["训练"],
                    "data_schema": {
                        "type": "object",
                        "required": ["title", "minutes"],
                        "properties": {
                            "title": {"type": "string"},
                            "minutes": {"type": "integer", "minimum": 1},
                        },
                    },
                },
            },
        }).raise_for_status()
        admin_cli.put("/v1/apps/wallet/installation", headers=csrf_hdr, json={
            "name": "Wallet",
            "domain": "ledger",
            "tables": {
                "expense": {
                    "description": "日常支出记录",
                    "data_schema": {
                        "type": "object",
                        "required": ["amount"],
                        "properties": {"amount": {"type": "integer"}},
                    },
                },
            },
        }).raise_for_status()
        admin_cli.put("/v1/apps/journal/installation", headers=csrf_hdr, json={
            "name": "Journal",
            "domain": "diary",
            "tables": {
                "entry": {
                    "data_schema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                    },
                },
            },
        }).raise_for_status()

        # Seed existing L1 ledger record, L0 workout record, and L1 diary record
        admin_cli.post("/v1/records", headers=csrf_hdr, json={
            "entity_id": "exp_01", "domain": "ledger", "kind": "expense", "privacy_level": 1,
            "summary": "午餐 40 元", "data": {"amount": 40},
        }).raise_for_status()
        admin_cli.post("/v1/records", headers=csrf_hdr, json={
            "entity_id": "wk_l0", "domain": "workout", "kind": "session", "privacy_level": 0,
            "summary": "绝密体能测试", "data": {"title": "绝密", "minutes": 30},
        }).raise_for_status()

        # Create MCP client: readable=[workout, ledger], writable=[workout] (plus own space)
        r_mcp = admin_cli.post("/v1/apps", headers=csrf_hdr, json={
            "app_id": "coach-mcp",
            "name": "健身教练 MCP",
            "client_kind": "mcp",
            "allowed_domains": ["ledger"],  # workout auto-unioned into readable because it's writable!
            "writable_domains": ["workout"],
            "max_privacy_level": 1,
            "can_write": True,
            "issue_service_token": True,
        })
        assert r_mcp.status_code == 201, r_mcp.text
        assert r_mcp.json()["app"]["allowed_domains"] == ["ledger", "workout"]
        assert r_mcp.json()["app"]["writable_domains"] == ["workout"]
        token = r_mcp.json()["api_token"]
        mcp_cli = TestClient(app)

        # 1. tools/list exposes `domain` enum on `add` with [coach-mcp, workout]
        tool_defs = _mcp_call(mcp_cli, token, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).json()["result"]["tools"]
        add_def = next(t for t in tool_defs if t["name"] == "add")
        assert add_def["inputSchema"]["properties"]["domain"]["enum"] == ["coach-mcp", "workout"]

        # 2. list_schemas returns workout (writable=True) and ledger (writable=False), never diary
        sch = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "list_schemas", "arguments": {}},
        }).json()["result"]["structuredContent"]
        by_tid = {f"{t['domain']}/{t['kind']}": t for t in sch["tables"]}
        assert set(by_tid) == {"workout/session", "ledger/expense"}
        assert by_tid["workout/session"]["writable"] is True
        assert by_tid["workout/session"]["description"] == "每次健身训练记录"
        assert by_tid["ledger/expense"]["writable"] is False
        assert sch["writable_domains"] == ["coach-mcp", "workout"]

        # Requesting unauthorized diary schema is denied
        sch_denied = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "list_schemas", "arguments": {"domains": ["diary"]}},
        }).json()["result"]
        assert sch_denied["isError"] is True and "Permission denied" in sch_denied["content"][0]["text"]

        # 3. add into workout/session enforces JSON Schema (missing required field -> clear error)
        bad_add = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "add", "arguments": {
                "domain": "workout", "kind": "session", "content": "缺字段训练", "data": {"title": "推日"},
            }},
        }).json()["result"]
        assert bad_add["isError"] is True and "Schema validation failed" in bad_add["content"][0]["text"]

        # 4. Valid add into workout/session succeeds and persists to Vault/index
        ok_add = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "add", "arguments": {
                "domain": "workout", "kind": "session", "entity_id": "wk_ai_01",
                "content": "推日 · 胸肩三头", "data": {"title": "推日", "minutes": 50},
            }},
        }).json()["result"]["structuredContent"]
        assert ok_add["status"] == "committed" and ok_add["domain"] == "workout" and ok_add["entity_id"] == "wk_ai_01"

        # 5. add / update / delete on read-only ledger or L0 workout record are strictly denied
        for call_id, tool, args in (
            (6, "add", {"domain": "ledger", "kind": "expense", "content": "乱写账本", "data": {"amount": 10}}),
            (7, "update", {"entity_id": "exp_01", "content": "篡改账本"}),
            (8, "delete", {"entity_id": "exp_01"}),
            (9, "update", {"entity_id": "wk_l0", "content": "篡改 L0"}),
        ):
            res = _mcp_call(mcp_cli, token, {
                "jsonrpc": "2.0", "id": call_id, "method": "tools/call",
                "params": {"name": tool, "arguments": args},
            }).json()["result"]
            assert res["isError"] is True

        # 6. update workout/session record creates revision 2, enforces optimistic lock, and merges payload
        upd = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "update", "arguments": {
                "entity_id": "wk_ai_01", "content": "推日 · 加练三头", "data": {"minutes": 65}, "expected_revision": 1,
            }},
        }).json()["result"]["structuredContent"]
        assert upd["status"] == "updated" and upd["revision"] == 2
        stale = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "update", "arguments": {"entity_id": "wk_ai_01", "expected_revision": 1}},
        }).json()["result"]
        assert stale["isError"] is True and "Revision conflict" in stale["content"][0]["text"]

        # 7. delete workout/session record creates tombstone revision 3
        dlt = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 12, "method": "tools/call",
            "params": {"name": "delete", "arguments": {"entity_id": "wk_ai_01", "expected_revision": 2}},
        }).json()["result"]["structuredContent"]
        assert dlt["status"] == "deleted" and dlt["revision"] == 3
        active_wk = admin_cli.get("/v1/records?domain=workout", headers=csrf_hdr).json()["records"]
        assert "wk_ai_01" not in {r["entity_id"] for r in active_wk}

        # 8. Live PATCH revoking workout write permission immediately blocks subsequent writes
        admin_cli.patch("/v1/apps/coach-mcp", headers=csrf_hdr, json={
            "writable_domains": [],
        }).raise_for_status()
        denied_after = _mcp_call(mcp_cli, token, {
            "jsonrpc": "2.0", "id": 13, "method": "tools/call",
            "params": {"name": "add", "arguments": {
                "domain": "workout", "kind": "session", "content": "撤权后写入", "data": {"title": "拉日", "minutes": 40},
            }},
        }).json()["result"]
        assert denied_after["isError"] is True and "Permission denied" in denied_after["content"][0]["text"]


def test_mcp_table_write_guards_and_burst_limiter(tmp_path, monkeypatch):
    """Verify reference_only table default lock, per-table writable_tables allowlist, and runaway burst guard."""
    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)
    with TestClient(app) as client:
        hdr = {"Authorization": "Bearer adm"}
        client.put("/v1/apps/opengym/installation", headers=hdr, json={
            "name": "OpenGym",
            "domain": "workout",
            "tables": {
                "routine": {
                    "description": "训练计划",
                    "data_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                },
                "exercise": {
                    "description": "用户自定义动作",
                    "data_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                },
                "exercise_catalog": {
                    "description": "标准动作目录",
                    "reference_only": True,
                    "data_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                },
            },
        }).raise_for_status()

        # Seed one reference_only catalog item and one routine as admin
        client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "exercise_catalog", "entity_id": "cat_0025",
            "summary": "0025 杠铃卧推", "data": {"id": "0025"},
        }).raise_for_status()
        client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "routine", "entity_id": "rt_pull",
            "summary": "拉日", "data": {"name": "拉日"},
        }).raise_for_status()

        # Create MCP client with writable_domains=["workout"] (no explicit writable_tables yet)
        created = client.post("/v1/apps", headers=hdr, json={
            "app_id": "coach_guard", "name": "Coach Guard", "client_kind": "mcp",
            "allowed_domains": ["workout"], "writable_domains": ["workout"],
            "max_privacy_level": 1, "can_write": True, "issue_service_token": True,
        })
        created.raise_for_status()
        token = created.json()["api_token"]

        # 1. list_schemas marks reference_only table as writable=False by default
        sch_res = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "list_schemas", "arguments": {"domains": ["workout"]}},
        }).json()["result"]
        sch_data = json.loads(sch_res["content"][0]["text"])
        by_kind = {t["kind"]: t for t in sch_data["tables"]}
        assert by_kind["routine"]["writable"] is True
        assert by_kind["exercise"]["writable"] is True
        assert by_kind["exercise_catalog"]["writable"] is False
        assert "reference_only" in by_kind["exercise_catalog"]["write_protected_reason"]

        # 2. Mutating reference_only table (add / update / delete) is blocked by default!
        for call_id, tool_name, arguments in [
            (2, "add", {"domain": "workout", "kind": "exercise_catalog", "content": "hack", "data": {"id": "9999"}}),
            (3, "update", {"entity_id": "cat_0025", "content": "tamper"}),
            (4, "delete", {"entity_id": "cat_0025"}),
        ]:
            res = _mcp_call(client, token, {
                "jsonrpc": "2.0", "id": call_id, "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }).json()["result"]
            assert res["isError"] is True and "reference_only" in res["content"][0]["text"]

        # 3. Restrict writable_tables to ONLY workout/routine -> exercise is now blocked, routine & own space allowed
        upd = client.patch("/v1/apps/coach_guard", headers=hdr, json={
            "writable_tables": ["workout/routine"],
        })
        upd.raise_for_status()
        assert upd.json()["app"]["writable_tables"] == ["workout/routine"]

        sch_after = json.loads(_mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "list_schemas", "arguments": {"domains": ["workout"]}},
        }).json()["result"]["content"][0]["text"])
        by_kind2 = {t["kind"]: t for t in sch_after["tables"]}
        assert by_kind2["routine"]["writable"] is True
        assert by_kind2["exercise"]["writable"] is False
        assert by_kind2["exercise_catalog"]["writable"] is False

        denied_ex = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "add", "arguments": {
                "domain": "workout", "kind": "exercise", "content": "spam", "data": {"name": "spam"},
            }},
        }).json()["result"]
        assert denied_ex["isError"] is True and "writable_tables" in denied_ex["content"][0]["text"]

        # Routine update succeeds
        ok_rt = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "update", "arguments": {
                "entity_id": "rt_pull", "content": "拉日 · 更新", "data": {"name": "拉日 · 更新"},
            }},
        }).json()["result"]
        assert not ok_rt.get("isError")

        # Own caller space write still succeeds
        ok_own = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {"name": "add", "arguments": {"content": "教练备忘录", "idempotency_key": "memo-1"}},
        }).json()["result"]
        assert not ok_own.get("isError")

        # 4. Runaway burst write guard stops bulk spam across separate HTTP requests!
        monkeypatch.setenv("CONTINUUM_MCP_WRITE_BURST_LIMIT", "3")
        # Already did 2 mutations (id=7, id=8); idempotent retry of memo-1 must NOT consume burst quota
        dedup = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 9, "method": "tools/call",
            "params": {"name": "add", "arguments": {"content": "教练备忘录", "idempotency_key": "memo-1"}},
        }).json()["result"]
        assert not dedup.get("isError") and json.loads(dedup["content"][0]["text"])["status"] == "duplicate_ignored"

        # 3rd mutation succeeds
        third = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "add", "arguments": {"content": "第3次写入"}},
        }).json()["result"]
        assert not third.get("isError")

        # 4th mutation hits burst limiter and gets blocked + audited
        fourth = _mcp_call(client, token, {
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "add", "arguments": {"content": "第4次失控批量写入"}},
        }).json()["result"]
        assert fourth["isError"] is True and "burst limit" in fourth["content"][0]["text"]


