"""Comprehensive tests for Continuum's generic cross-table relations engine."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app


def _mcp_call(client: TestClient, token: str, payload: dict):
    return client.post(
        "/mcp",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        json=payload,
    )


def test_nested_array_expansion_fallback_reverse_filter_and_bitemporal(tmp_path):
    """End-to-end verification of nested array relations, fallback tables, reverse filtering, and snapshot replay."""
    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)
    with TestClient(app) as client:
        hdr = {"Authorization": "Bearer adm"}

        # 1. Install tables with nested array relation + fallback table
        inst = client.put("/v1/apps/opengym/installation", headers=hdr, json={
            "name": "OpenGym",
            "domain": "workout",
            "tables": {
                "exercise_catalog": {
                    "description": "标准动作目录",
                    "reference_only": True,
                    "data_schema": {
                        "type": "object",
                        "required": ["id", "name"],
                        "properties": {
                            "id": {"type": "string"},
                            "name": {"type": "string"},
                            "name_zh": {"type": "string"},
                            "body_part_zh": {"type": "string"},
                            "equipment_zh": {"type": "string"},
                        },
                    },
                },
                "exercise": {
                    "description": "用户自定义动作",
                    "data_schema": {
                        "type": "object",
                        "required": ["key", "value"],
                        "properties": {"key": {"type": "string"}, "value": {"type": "object"}},
                    },
                },
                "session": {
                    "description": "实际完成的训练记录",
                    "search_aliases": ["训练记录"],
                    "relations": {
                        "exercises": {
                            "source_path": "value.entries[].id",
                            "target_table": "exercise_catalog",
                            "target_field": "id",
                            "display_fields": ["id", "name_zh", "name", "body_part_zh", "equipment_zh"],
                            "fallback_tables": ["exercise"],
                            "fallback_field": "key",
                        }
                    },
                    "data_schema": {
                        "type": "object",
                        "required": ["key", "value"],
                        "properties": {"key": {"type": "string"}, "value": {"type": "object"}},
                    },
                },
            },
        })
        inst.raise_for_status()

        # Older frontend re-installing without `relations` is accepted as a non-breaking no-op
        noop = client.put("/v1/apps/opengym/installation", headers=hdr, json={
            "name": "OpenGym",
            "domain": "workout",
            "tables": {
                "session": {
                    "data_schema": {
                        "type": "object",
                        "required": ["key", "value"],
                        "properties": {"key": {"type": "string"}, "value": {"type": "object"}},
                    },
                },
            },
        })
        noop.raise_for_status()

        # 2. Seed catalog exercises, one custom exercise, and two sessions (referencing ONLY IDs!)
        client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "exercise_catalog", "entity_id": "cat_0025",
            "summary": "0025 杠铃卧推 (barbell bench press)",
            "data": {"id": "0025", "name": "barbell bench press", "name_zh": "杠铃卧推", "body_part_zh": "胸部", "equipment_zh": "杠铃"},
        }).raise_for_status()
        client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "exercise_catalog", "entity_id": "cat_0198",
            "summary": "0198 高位下拉 (cable pulldown)",
            "data": {"id": "0198", "name": "cable pulldown", "name_zh": "高位下拉", "body_part_zh": "背部", "equipment_zh": "绳索"},
        }).raise_for_status()
        client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "exercise", "entity_id": "cx_calf",
            "occurred_at": "2026-12-01T10:00:00+08:00",
            "summary": "站姿提踵",
            "data": {"key": "cmux_calf", "value": {"id": "cmux_calf", "n": "站姿提踵"}},
        }).raise_for_status()

        client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "session", "entity_id": "sess_push",
            "occurred_at": "2026-12-10T10:00:00+08:00",
            "summary": "推日",
            "data": {"key": "s1", "value": {"entries": [{"id": "0025", "sets": [{"w": 40, "r": 10}]}]}},
        }).raise_for_status()
        r_pull = client.post("/v1/records", headers=hdr, json={
            "domain": "workout", "kind": "session", "entity_id": "sess_pull",
            "occurred_at": "2026-12-12T10:00:00+08:00",
            "summary": "拉日",
            "data": {"key": "s2", "value": {"entries": [{"id": "0198"}, {"id": "cmux_calf"}]}},
        })
        r_pull.raise_for_status()
        v_before_rename = r_pull.json()["archive_version"]

        # 3. GET /v1/records defaults to raw (no overhead), opt-in expand_relations=true expands primary + fallback!
        raw_list = client.get("/v1/records?domain=workout&kind=session", headers=hdr).json()
        assert all("resolved_relations" not in r for r in raw_list["records"])

        exp_list = client.get("/v1/records?domain=workout&kind=session&expand_relations=true", headers=hdr).json()
        by_eid = {r["entity_id"]: r for r in exp_list["records"]}
        pull_ex = by_eid["sess_pull"]["resolved_relations"]["exercises"]
        assert [x["key"] for x in pull_ex] == ["0198", "cmux_calf"]
        assert pull_ex[0]["data"]["name_zh"] == "高位下拉"
        assert pull_ex[1]["summary"] == "站姿提踵"  # resolved via fallback table `exercise`!

        # 4. Stage 1 template search automatically expands relations & mentions them in deterministic answer!
        latest = client.post("/v1/search", headers=hdr, json={"query": "最新一条workout记录"}).json()
        assert latest["results"][0]["entity_id"] == "sess_pull"
        assert len(latest["results"][0]["resolved_relations"]["exercises"]) == 2
        assert "高位下拉" in latest["answer"]

        # 5. Explicit cross-table reverse filtering: multi-term related_query AND structured related_where
        rev_q = client.post("/v1/search", headers=hdr, json={
            "domains": ["workout"], "kind": "session", "related_query": "胸部 杠铃",
        }).json()
        assert rev_q["mode"] == "relation"
        assert [r["entity_id"] for r in rev_q["results"]] == ["sess_push"]
        assert rev_q["results"][0]["resolved_relations"]["exercises"][0]["matched"] is True
        assert "杠铃卧推" in rev_q["answer"]

        rev_w = client.post("/v1/search", headers=hdr, json={
            "domains": ["workout"], "kind": "session", "related_where": {"body_part_zh": "背部"},
        }).json()
        assert [r["entity_id"] for r in rev_w["results"]] == ["sess_pull"]

        # 6. Plain lexical search ("杠铃卧推") automatically reverse-finds sess_push even though sess_push only has "0025"!
        auto_rev = client.post("/v1/search", headers=hdr, json={
            "query": "杠铃卧推", "domains": ["workout"], "lexical_only": True,
        }).json()
        assert [r["entity_id"] for r in auto_rev["results"]] == ["sess_push"]
        assert auto_rev["results"][0]["resolved_relations"]["exercises"][0]["data"]["name_zh"] == "杠铃卧推"

        # 7. Bi-temporal snapshot isolation: rename cat_0025 at v_after -> historical version still sees old name!
        upd = client.patch("/v1/records/cat_0025", headers=hdr, json={
            "data": {"name_zh": "平板杠铃卧推"}, "merge": True,
        })
        upd.raise_for_status()
        v_after_rename = upd.json()["archive_version"]

        old_snap = client.post("/v1/search", headers=hdr, json={
            "domains": ["workout"], "kind": "session", "related_where": {"id": "0025"}, "version": v_before_rename,
        }).json()
        new_snap = client.post("/v1/search", headers=hdr, json={
            "domains": ["workout"], "kind": "session", "related_where": {"id": "0025"}, "version": v_after_rename,
        }).json()
        assert old_snap["results"][0]["resolved_relations"]["exercises"][0]["data"]["name_zh"] == "杠铃卧推"
        assert new_snap["results"][0]["resolved_relations"]["exercises"][0]["data"]["name_zh"] == "平板杠铃卧推"


def test_cross_domain_relations_enforce_domain_rbac_and_privacy_floor(tmp_path):
    """Cross-domain relations MUST enforce caller domain allowlist and L0/L1/L2 privacy floors."""
    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)
    with TestClient(app) as client:
        hdr = {"Authorization": "Bearer adm"}
        client.put("/v1/apps/crm/installation", headers=hdr, json={
            "name": "CRM",
            "domain": "crm",
            "tables": {
                "contact": {
                    "description": "联系人",
                    "reference_only": True,
                    "data_schema": {
                        "type": "object",
                        "required": ["id", "name"],
                        "properties": {
                            "id": {"type": "string"},
                            "name": {"type": "string"},
                            "phone": {"type": "string"},
                        },
                    },
                }
            },
        }).raise_for_status()
        client.put("/v1/apps/work/installation", headers=hdr, json={
            "name": "Work",
            "domain": "work",
            "tables": {
                "task": {
                    "description": "工作任务",
                    "relations": {
                        "assignee": {
                            "source_path": "contact_id",
                            "target_table": "crm/contact",
                            "target_field": "id",
                            "display_fields": ["name", "phone"],
                        }
                    },
                    "data_schema": {
                        "type": "object",
                        "required": ["contact_id"],
                        "properties": {"contact_id": {"type": "string"}},
                    },
                }
            },
        }).raise_for_status()

        # One L1 contact (with sensitive phone!) and one L0 secret contact
        client.post("/v1/records", headers=hdr, json={
            "domain": "crm", "kind": "contact", "entity_id": "c_alice", "privacy_level": 1,
            "summary": "Alice", "data": {"id": "c1", "name": "Alice", "phone": "13800138000"},
        }).raise_for_status()
        client.post("/v1/records", headers=hdr, json={
            "domain": "crm", "kind": "contact", "entity_id": "c_secret", "privacy_level": 0,
            "summary": "VIP Secret", "data": {"id": "c0", "name": "SecretBoss", "phone": "999"},
        }).raise_for_status()

        client.post("/v1/records", headers=hdr, json={
            "domain": "work", "kind": "task", "entity_id": "t_alice", "privacy_level": 1,
            "summary": "跟进方案", "data": {"contact_id": "c1"},
        }).raise_for_status()
        client.post("/v1/records", headers=hdr, json={
            "domain": "work", "kind": "task", "entity_id": "t_secret", "privacy_level": 1,
            "summary": "机密会谈", "data": {"contact_id": "c0"},
        }).raise_for_status()

        # MCP client 1: L1 with BOTH work + crm read access
        mcp_both = client.post("/v1/apps", headers=hdr, json={
            "app_id": "agent_both", "name": "Both", "client_kind": "mcp",
            "allowed_domains": ["work", "crm"], "max_privacy_level": 1, "can_write": False,
        }).json()["api_token"]

        # MCP client 2: L1 with ONLY work read access (NO crm!)
        mcp_work_only = client.post("/v1/apps", headers=hdr, json={
            "app_id": "agent_work", "name": "Work Only", "client_kind": "mcp",
            "allowed_domains": ["work"], "max_privacy_level": 1, "can_write": False,
        }).json()["api_token"]

        # MCP client 3: L2 aggregate-only with work + crm access
        mcp_l2 = client.post("/v1/apps", headers=hdr, json={
            "app_id": "agent_l2", "name": "L2", "client_kind": "mcp",
            "allowed_domains": ["work", "crm"], "max_privacy_level": 2, "can_write": False,
        }).json()["api_token"]

        # 1. list_schemas exposes declared relations
        sch = json.loads(_mcp_call(client, mcp_both, {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "list_schemas", "arguments": {"domains": ["work"]}},
        }).json()["result"]["content"][0]["text"])
        assert "assignee" in sch["tables"][0]["relations"]

        # 2. agent_both (L1) sees Alice (WITHOUT sensitive `phone`!) and CANNOT reverse-find or expand L0 SecretBoss
        ok_alice = json.loads(_mcp_call(client, mcp_both, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "search", "arguments": {"domains": ["work"], "kind": "task", "related_query": "Alice"}},
        }).json()["result"]["content"][0]["text"])
        assert [r["entity_id"] for r in ok_alice["results"]] == ["t_alice"]
        rel_data = ok_alice["results"][0]["resolved_relations"]["assignee"][0]["data"]
        assert rel_data["name"] == "Alice"
        assert "phone" not in rel_data  # L1 scrubs sensitive key even inside expanded relation!

        no_l0 = json.loads(_mcp_call(client, mcp_both, {
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "search", "arguments": {"domains": ["work"], "kind": "task", "related_query": "SecretBoss"}},
        }).json()["result"]["content"][0]["text"])
        assert no_l0["results"] == []  # Zero L0 leak via reverse relation!

        # 3. agent_work (NO crm permission) CANNOT expand or reverse-filter crm/contact!
        no_crm = json.loads(_mcp_call(client, mcp_work_only, {
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "search", "arguments": {"domains": ["work"], "kind": "task", "related_query": "Alice"}},
        }).json()["result"]["content"][0]["text"])
        assert no_crm["results"] == []

        browse_work = json.loads(_mcp_call(client, mcp_work_only, {
            "jsonrpc": "2.0", "id": 5, "method": "tools/call",
            "params": {"name": "search", "arguments": {"domains": ["work"], "kind": "task"}},
        }).json()["result"]["content"][0]["text"])
        assert all("resolved_relations" not in r for r in browse_work["results"])

        # 4. L2 caller gets zero text fields leaked in expanded relations
        client.post("/v1/records", headers=hdr, json={
            "domain": "crm", "kind": "contact", "entity_id": "c_pub", "privacy_level": 2,
            "summary": "PublicOrg", "data": {"id": "c2", "name": "PublicOrg"},
        }).raise_for_status()
        client.post("/v1/records", headers=hdr, json={
            "domain": "work", "kind": "task", "entity_id": "t_pub", "privacy_level": 2,
            "summary": "公开任务", "data": {"contact_id": "c2"},
        }).raise_for_status()
        l2_res = json.loads(_mcp_call(client, mcp_l2, {
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "search", "arguments": {"domains": ["work"], "kind": "task"}},
        }).json()["result"]["content"][0]["text"])
        assert len(l2_res["results"]) == 1
        assert "resolved_relations" not in l2_res["results"][0]
