from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.mcp_server.gateway import ContinuumMCPGateway


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_cross_app_aggregate_respects_snapshot_grants_and_redactions(tmp_path):
    app = create_backend_app(tmp_path, admin_token="test", enable_semantic_search=False)
    with TestClient(app, headers=_auth("test")) as client:
        def grant(name, domains):
            response = client.post("/v1/apps", json={"app_id": name, "name": name, "allowed_domains": domains})
            response.raise_for_status()
            return _auth(response.json()["api_token"])

        dashboard = grant("dashboard", ["ledger", "work"])
        ledger = grant("bookkeeper", ["ledger"])
        for i, (domain, data) in enumerate([
            ("ledger", {"project": "A", "amount": 400, "private_note": 42}),
            ("ledger", {"project": "A", "amount": 100}),
            ("ledger", {"project": "B", "amount": 75}),
            ("work", {"project_id": "A", "minutes": 50}),
            ("work", {"project_id": "A", "minutes": 90}),
            ("work", {"project_id": "A", "minutes": 999}),
        ]):
            response = client.post("/v1/records", json={"domain": domain, "kind": "entry", "entity_id": f"r{i}",
                                   "occurred_at": "2026-11-30T18:00:00Z", "privacy_level": 0 if i == 5 else 1,
                                   "data": data})
            response.raise_for_status()
        req = {"timezone": "Asia/Shanghai", "start": "2026-12-01", "metrics": {
            "cost": {"domain": "ledger", "kind": "entry", "op": "sum", "field": "amount", "group_by": "project"},
            "duration": {"domain": "work", "kind": "entry", "op": "avg", "field": "minutes", "group_by": "project_id"},
        }}
        url = "/v1/records/aggregate"
        assert client.post(url, headers=ledger, json=req).status_code == 403
        result = client.post(url, headers=dashboard, json=req).json()
        groups = {row["key"]: row["metrics"] for row in result["groups"]}
        assert groups["A"]["cost"]["value"] == 500 and groups["A"]["duration"]["value"] == 70
        assert groups["B"]["duration"]["value"] is None
        assert len(groups["A"]["duration"]["sample_event_ids"]) == 2
        client.delete("/v1/records/r0").raise_for_status()
        historical = client.post(url, headers=dashboard, json={**req, "version": result["archive_version"]})
        assert historical.json() == result
        details = {**req, "version": result["archive_version"], "details": {"key": "A", "limit": 2}}
        details["metrics"] = {**req["metrics"], "largest": {**req["metrics"]["cost"], "op": "max"}}
        page = client.post(url, headers=dashboard, json=details).json()
        assert len(page["records"]) == 2 and page["next_cursor"]
        details["details"]["before"] = page["next_cursor"]
        tail = client.post(url, headers=dashboard, json=details).json()
        assert tail["next_cursor"] is None
        records = page["records"] + tail["records"]
        assert sorted(r["entity_id"] for r in records) == ["r0", "r1", "r3", "r4"]
        assert all("private_note" not in r["data"] for r in records)
        assert all(r["metrics"] == ["cost", "largest"] for r in records if r["domain"] == "ledger")
        assert client.post(url, headers=ledger, json=details).status_code == 403
        fresh = client.post(url, headers=dashboard, json=req).json()
        assert [item["key"] for item in fresh["groups"]] == ["A", "B"]
        assert fresh["groups"][0]["metrics"]["cost"]["value"] == 100
        hidden = {**req["metrics"]["cost"], "field": "private_note", "where": {"project": "A"}}
        filtered = client.post(url, headers=dashboard, json={"metrics": {"secret": hidden}, "version": 6}).json()
        assert filtered["groups"][0]["metrics"]["secret"]["value"] is None
        assert filtered["groups"][0]["metrics"]["secret"]["missing"] == 2


def test_admin_console_serves_assets_and_uses_the_bootstrap_app(tmp_path: Path) -> None:
    token = "test-console-admin-token"
    app = create_backend_app(tmp_path, admin_token=token, enable_semantic_search=False)

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200

        for legacy_path in ("/admin", "/admin/"):
            redirect = client.get(f"{legacy_path}?oauth_consent=a%2Bb", follow_redirects=False)
            assert redirect.status_code == 307
            assert redirect.headers["Location"] == "/?oauth_consent=a%2Bb"

        assert token not in page.text
        assert page.headers["Cache-Control"] == "no-store"
        assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
        for asset, media_type in (("console.css", "text/css"), ("console.js", "javascript")):
            path = f"assets/{asset}"
            assert path in page.text
            response = client.get(page.url.join(path))
            assert response.status_code == 200 and media_type in response.headers["Content-Type"]
            if asset == "console.js":
                sdk_import = "/sdk/continuum.js"
                assert f'from "{sdk_import}"' in response.text
                sdk = client.get(response.url.join(sdk_import))
                assert sdk.status_code == 200 and "javascript" in sdk.headers["Content-Type"]

        assert 'href="/search"' in page.text
        search = client.get("/search")
        assert search.status_code == 200 and token not in search.text
        assert search.headers["Content-Security-Policy"] == page.headers["Content-Security-Policy"]
        assert search.headers["Cache-Control"] == "no-store"
        for asset in ("/assets/search.js", "/assets/search.css"):
            assert asset in search.text and client.get(asset).status_code == 200
        assert client.post("/v1/search", json={"query": "未授权"}).status_code == 401

        assert client.get("/v1/apps").status_code == 401
        admin = client.get("/v1/apps", headers=_auth(token)).json()["apps"][0]
        assert admin["app_id"] == "admin" and admin["name"] == "Continuum 管理台"
        assert admin["is_admin"] and admin["allowed_domains"] is None


def test_unified_backend_auth_scopes_and_revocation(tmp_path: Path) -> None:
    data_root = tmp_path / "backend_data"
    app = create_backend_app(data_root, enable_semantic_search=False)

    with TestClient(app) as client:
        # 1. Health is public; protected routes fail closed with 401
        r_health = client.get("/v1/health")
        assert r_health.status_code == 200 and r_health.json()["status"] == "ok"

        assert client.get("/v1/status").status_code == 401
        assert client.get("/v1/records", headers=_auth("invalid_token")).status_code == 401

        # No plaintext admin.token file is ever written to disk by default
        token_file = data_root / "admin.token"
        assert not token_file.exists()

        # Bootstrap owner via Unified Auth (Argon2id + HttpOnly Session Cookie + CSRF)
        setup_res = client.post(
            "/v1/auth/setup",
            json={
                "username": "owner@local",
                "display_name": "Owner",
                "password": "SuperStrongOwnerPassword!2026",
            },
        )
        assert setup_res.status_code == 201, setup_res.text
        csrf_hdr = {"X-Continuum-CSRF": setup_res.json()["csrf_token"]}

        assert client.get("/v1/status").json()["caller"]["is_admin"] is True

        # 2. Mint scoped expiring app tokens
        r_gym = client.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "gym-app",
                "name": "Gym Tracker",
                "allowed_domains": ["workout"],
                "max_privacy_level": 1,
                "can_write": True,
            },
        )
        assert r_gym.status_code == 201
        gym_token = r_gym.json()["api_token"]

        assert (
            client.post(
                "/v1/apps",
                headers=csrf_hdr,
                json={"app_id": "gym-app", "name": "Dup"},
            ).status_code
            == 409
        )

        diary_token = client.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "diary-app",
                "name": "Private Diary",
                "allowed_domains": ["diary"],
                "max_privacy_level": 0,
                "can_write": True,
            },
        ).json()["api_token"]

        ro_token = client.post(
            "/v1/apps",
            headers=csrf_hdr,
            json={
                "app_id": "dashboard-l2",
                "name": "Aggregate Dashboard",
                "allowed_domains": None,
                "max_privacy_level": 2,
                "can_write": False,
            },
        ).json()["api_token"]

        # Listing apps never exposes tokens or hashes
        r_apps = client.get("/v1/apps").json()
        assert r_apps["count"] == 4
        for item in r_apps["apps"]:
            assert "token_hash" not in item and "api_token" not in item

        # Non-admin rejected on admin endpoints
        assert client.get("/v1/apps", headers=_auth(gym_token)).status_code == 403
        assert client.get("/v1/audit", headers=_auth(gym_token)).status_code == 403
        assert client.post("/v1/rebuild", headers=_auth(gym_token)).status_code == 403

        # 3. Domain & privacy isolation
        r_w1 = client.post(
            "/v1/records",
            headers=_auth(gym_token),
            json={
                "domain": "workout",
                "kind": "pull_day",
                "role": "fact",
                "occurred_at": "2026-12-05T18:00:00Z",
                "privacy_level": 1,
                "data": {"volume_kg": 4650, "phone": "13800138000"},
                "summary": "拉日训练总容量 4650kg",
            },
        )
        assert r_w1.status_code == 201
        assert "phone" not in r_w1.json()["record"]["data"]

        assert (
            client.post(
                "/v1/records",
                headers=_auth(gym_token),
                json={
                    "domain": "workout",
                    "kind": "body_weight",
                    "role": "fact",
                    "occurred_at": "2026-12-06T08:00:00Z",
                    "privacy_level": 2,
                    "data": {"weight_kg": 66.2, "note": "morning"},
                    "summary": "晨起体重 66.2kg",
                },
            ).status_code
            == 201
        )

        # Forbidden domain & below privacy floor
        assert (
            client.post(
                "/v1/records",
                headers=_auth(gym_token),
                json={"domain": "diary", "kind": "note"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/v1/records",
                headers=_auth(gym_token),
                json={"domain": "workout", "kind": "secret", "privacy_level": 0},
            ).status_code
            == 403
        )

        # diary-app writes L0 private record
        r_d1 = client.post(
            "/v1/records",
            headers=_auth(diary_token),
            json={
                "domain": "diary",
                "kind": "journal",
                "role": "fact",
                "occurred_at": "2026-12-06T22:00:00Z",
                "privacy_level": 0,
                "data": {"raw_text": "L0绝密个人日记原文"},
                "summary": "绝密个人思考",
            },
        )
        assert r_d1.status_code == 201
        assert r_d1.json()["record"]["data"]["raw_text"] == "L0绝密个人日记原文"

        # Scoped queries
        assert client.get("/v1/records?domain=diary", headers=_auth(gym_token)).status_code == 403
        r_gym_list = client.get("/v1/records", headers=_auth(gym_token)).json()
        assert {r["domain"] for r in r_gym_list["records"]} == {"workout"}

        # L2 read-only dashboard cannot write & only sees L2 numeric fields
        assert (
            client.post(
                "/v1/records",
                headers=_auth(ro_token),
                json={"domain": "workout", "kind": "x", "privacy_level": 2},
            ).status_code
            == 403
        )
        r_ro = client.get("/v1/records", headers=_auth(ro_token)).json()
        assert r_ro["total"] == 1
        assert r_ro["records"][0]["data"] == {"weight_kg": 66.2}
        assert "summary" not in r_ro["records"][0]

        # Admin sees unified cross-app timeline via HttpOnly Cookie session
        r_all = client.get("/v1/records").json()
        assert r_all["total"] == 3 and {r["domain"] for r in r_all["records"]} == {"workout", "diary"}

        # 4. Revocation
        assert client.delete("/v1/apps/admin", headers=csrf_hdr).status_code == 400
        revoked = client.delete("/v1/apps/gym-app", headers=csrf_hdr)
        assert revoked.status_code == 200 and revoked.json()["revoked_at"]
        assert client.get("/v1/records", headers=_auth(gym_token)).status_code == 401


def test_unified_records_fixed_entity_id_locking_history_query_and_sync(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)

    with TestClient(app) as client:
        hdr = _auth("adm")

        # 1. Idempotent creation with fixed custom entity_id
        body = {
            "domain": "tasks",
            "kind": "task",
            "role": "entity",
            "entity_id": "task_ddia",
            "occurred_at": "2026-12-01T10:00:00Z",
            "data": {"title": "读完 DDIA 第7章", "status": "todo", "priority": 3, "due": "2026-12-10"},
            "tags": ["study", "backend"],
            "summary": "读完 DDIA 第7章",
        }
        r1 = client.post("/v1/records", headers={**hdr, "Idempotency-Key": "k-1"}, json=body)
        r2 = client.post("/v1/records", headers={**hdr, "Idempotency-Key": "k-1"}, json=body)
        assert r1.status_code == 201 and r1.json()["status"] == "committed"
        assert r2.status_code == 200 and r2.json()["status"] == "duplicate_ignored"
        assert r1.json()["record"]["entity_id"] == "task_ddia"
        assert r1.json()["record"]["revision"] == 1
        assert r1.json()["archive_version"] == 1

        # Duplicate active entity_id rejected with 409
        assert (
            client.post(
                "/v1/records",
                headers=hdr,
                json={"domain": "tasks", "kind": "task", "role": "entity", "entity_id": "task_ddia"},
            ).status_code
            == 409
        )

        # 2. Optimistic locking + in-place update preserving entity_id
        r_stale = client.patch(
            "/v1/records/task_ddia",
            headers=hdr,
            json={"data": {"status": "done"}, "expected_revision": 99},
        )
        assert r_stale.status_code == 409
        assert r_stale.json()["detail"]["current_revision"] == 1

        r_upd = client.patch(
            "/v1/records/task_ddia",
            headers=hdr,
            json={
                "data": {"status": "done", "rating": 5},
                "unset_keys": ["due"],
                "summary": "已完成 DDIA 第7章精读",
                "expected_revision": 1,
            },
        )
        assert r_upd.status_code == 200
        rec2 = r_upd.json()["record"]
        assert rec2["entity_id"] == "task_ddia"  # Stable primary key!
        assert rec2["revision"] == 2
        assert rec2["data"]["status"] == "done"
        assert rec2["data"]["title"] == "读完 DDIA 第7章"
        assert "due" not in rec2["data"]
        assert r_upd.json()["archive_version"] == 2

        # Time-travel ?version=1 still recovers revision 1; active view shows revision 2
        assert client.get("/v1/records/task_ddia?version=1", headers=hdr).json()["record"]["data"]["status"] == "todo"
        assert client.get("/v1/records/task_ddia", headers=hdr).json()["record"]["data"]["status"] == "done"

        # 3. Soft-delete with optimistic lock + complete Vault revision history
        assert client.delete("/v1/records/task_ddia?expected_revision=1", headers=hdr).status_code == 409
        r_del = client.delete("/v1/records/task_ddia?expected_revision=2", headers=hdr)
        assert r_del.status_code == 200 and r_del.json()["revision"] == 3
        assert client.get("/v1/records/task_ddia", headers=hdr).status_code == 404
        assert client.get("/v1/records/task_ddia?version=2", headers=hdr).status_code == 200

        # Full /history returns all 3 immutable Vault revisions (v1 -> v2 -> v3 tombstone)
        hist = client.get("/v1/records/task_ddia/history", headers=hdr).json()
        assert hist["count"] == 3
        assert [r["revision"] for r in hist["revisions"]] == [1, 2, 3]
        assert hist["revisions"][2]["is_tombstone"] is True

        # Incremental sync since_version=1 reports deleted_entity_ids=['task_ddia']
        sync = client.get("/v1/records?since_version=1", headers=hdr).json()
        assert sync["deleted_entity_ids"] == ["task_ddia"]

        # 4. Structured nested JSON filter, mixed-type safe sorting & pagination
        client.post(
            "/v1/records",
            headers=hdr,
            json={
                "domain": "tasks",
                "kind": "task",
                "role": "entity",
                "entity_id": "t_high",
                "data": {"status": "todo", "priority": 3, "meta": {"area": "backend"}},
                "tags": ["work"],
            },
        )
        client.post(
            "/v1/records",
            headers=hdr,
            json={
                "domain": "tasks",
                "kind": "task",
                "role": "entity",
                "entity_id": "t_low",
                "data": {"status": "todo", "priority": 1, "meta": {"area": "life"}},
                "tags": ["life"],
            },
        )
        client.post(
            "/v1/records",
            headers=hdr,
            json={
                "domain": "tasks",
                "kind": "task",
                "role": "entity",
                "entity_id": "t_noprio",
                "data": {"status": "todo"},
            },
        )

        q_res = client.post(
            "/v1/records/query",
            headers=hdr,
            json={
                "domains": ["tasks"],
                "where": {"status": "todo", "priority": {"gte": 1}},
                "sort": "-data.priority",
            },
        ).json()
        assert [r["entity_id"] for r in q_res["records"]] == ["t_high", "t_low"]

        # Missing sort field stays safely at the tail
        q_all = client.get("/v1/records?domain=tasks&sort=-data.priority", headers=hdr).json()
        assert [r["entity_id"] for r in q_all["records"]] == ["t_high", "t_low", "t_noprio"]


def test_role_signal_vs_noise_isolation_and_full_vault_rebuild(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)

    with TestClient(app) as client:
        hdr = _auth("adm")

        # 1. App stores catalog (exercise definitions), entity (training plan), and fact (actual workout)
        client.post(
            "/v1/records",
            headers=hdr,
            json={
                "domain": "workout",
                "kind": "exercise_def",
                "role": "catalog",
                "entity_id": "ex_pullup",
                "occurred_at": "2026-12-01T00:00:00Z",
                "data": {"muscle": "back", "equipment": "bar"},
                "summary": "引体向上动作说明：锻炼背阔肌与肱二头肌",
            },
        )
        client.post(
            "/v1/records",
            headers=hdr,
            json={
                "domain": "workout",
                "kind": "training_plan",
                "role": "entity",
                "entity_id": "plan_winter",
                "occurred_at": "2026-12-02T00:00:00Z",
                "data": {"split": "PPL", "active": True},
                "summary": "冬季推拉腿计划：包含引体向上与划船",
            },
        )
        client.post(
            "/v1/records",
            headers=hdr,
            json={
                "domain": "workout",
                "kind": "workout_session",
                "role": "fact",
                "entity_id": "sess_1206",
                "occurred_at": "2026-12-06T18:00:00Z",
                "data": {"volume_kg": 4650, "exercise": "引体向上"},
                "summary": "12月6日拉日打卡：引体向上与划船总容量4650kg",
            },
        )

        # Catalog record must NEVER enqueue an embedding job (only entity + fact = 2 jobs)
        backend_state = app.state.backend
        embed_jobs = [j for j in backend_state.index.list_jobs() if j.job_type == "embed"]
        assert len(embed_jobs) == 2

        # App frontend can still query its own catalog explicitly via /v1/records?role=catalog
        r_cat = client.get("/v1/records?domain=workout&role=catalog", headers=hdr).json()
        assert r_cat["total"] == 1 and r_cat["records"][0]["entity_id"] == "ex_pullup"

        # Default /v1/search excludes `catalog` noise -> finds fact + entity only!
        r_s1 = client.post("/v1/search", headers=hdr, json={"query": "引体向上", "lexical_only": True}).json()
        assert {r["entity_id"] for r in r_s1["results"]} == {"sess_1206", "plan_winter"}
        assert all(r["role"] != "catalog" for r in r_s1["results"])

        # Pure fact search (`roles=["fact"]`) returns ONLY the real workout session
        r_s2 = client.post(
            "/v1/search",
            headers=hdr,
            json={"query": "引体向上", "roles": ["fact"], "lexical_only": True},
        ).json()
        assert [r["entity_id"] for r in r_s2["results"]] == ["sess_1206"]

        # MCP Gateway search automatically filters out catalog noise too!
        gw = ContinuumMCPGateway(vault=backend_state.vault, index=backend_state.index)
        mcp_res = gw.search(caller="local_trusted", start="2026-12-01", end="2026-12-07")
        assert {e["entity_id"] for e in mcp_res["results"]} == {"sess_1206", "plan_winter"}

        # Edit entity once, then wipe & rebuild index from Vault -> ALL 3 roles + revision history restored 100%!
        client.patch(
            "/v1/records/plan_winter",
            headers=hdr,
            json={"data": {"active": False}, "expected_revision": 1},
        )
        r_reb = client.post("/v1/rebuild", headers=hdr)
        assert r_reb.status_code == 200 and r_reb.json()["active_version"] == 4

        assert client.get("/v1/records/ex_pullup", headers=hdr).status_code == 200
        assert client.get("/v1/records/plan_winter", headers=hdr).json()["record"]["revision"] == 2
        assert client.get("/v1/records/plan_winter/history", headers=hdr).json()["count"] == 2
        assert client.get("/v1/records/sess_1206", headers=hdr).status_code == 200


def test_unified_backend_kv_blobs_restart_and_openapi(tmp_path: Path) -> None:
    app = create_backend_app(
        tmp_path / "data",
        admin_token="admin_secret",
        enable_semantic_search=False,
        max_blob_bytes=1024,
    )

    with TestClient(app) as client:
        admin_h = _auth("admin_secret")
        app_tok = client.post(
            "/v1/apps",
            headers=admin_h,
            json={
                "app_id": "reader-app",
                "name": "Reading Notes",
                "allowed_domains": ["reading"],
                "max_privacy_level": 1,
                "can_write": True,
            },
        ).json()["api_token"]
        app_h = _auth(app_tok)

        # 1. Per-app KV isolation
        assert (
            client.put(
                "/v1/kv/reader-app/draft",
                headers=app_h,
                json={"value": {"title": "草稿", "cursor": 42}},
            ).status_code
            == 200
        )
        assert client.get("/v1/kv/other-app/draft", headers=app_h).status_code == 403
        assert client.get("/v1/kv/reader-app?prefix=dr", headers=app_h).json()["count"] == 1

        # 2. Blobs: multipart + raw dedup + 413 + ETag 304 + Range 206
        payload_bytes = b"0123456789abcdefghijklmnopqrstuvwxyz"
        r_up1 = client.post(
            "/v1/blobs",
            headers=app_h,
            files={"file": ("excerpt.txt", payload_bytes, "text/plain")},
        )
        assert r_up1.status_code == 201 and r_up1.json()["deduplicated"] is False
        blob_id = r_up1.json()["blob_id"]

        r_up2 = client.post(
            "/v1/blobs",
            headers={**app_h, "X-Filename": "dup.txt"},
            content=payload_bytes,
        )
        assert r_up2.status_code == 201 and r_up2.json()["deduplicated"] is True
        assert client.post("/v1/blobs", headers=app_h, content=b"x" * 2048).status_code == 413

        r_dl = client.get(f"/v1/blobs/{blob_id}", headers=app_h)
        assert r_dl.status_code == 200 and r_dl.content == payload_bytes
        assert (
            client.get(f"/v1/blobs/{blob_id}", headers={**app_h, "If-None-Match": r_dl.headers["etag"]}).status_code
            == 304
        )
        r_206 = client.get(f"/v1/blobs/{blob_id}", headers={**app_h, "Range": "bytes=10-19"})
        assert r_206.status_code == 206 and r_206.content == b"abcdefghij"
        assert client.get("/v1/blobs/../../etc/passwd", headers=app_h).status_code in (400, 404)

        # Attach blob to a record
        client.post(
            "/v1/records",
            headers=app_h,
            json={
                "domain": "reading",
                "kind": "highlight",
                "role": "fact",
                "evidence_refs": [{"blob_id": blob_id}],
                "summary": "分布式系统摘录",
            },
        )

        # 3. Clean unified OpenAPI surface (old /v1/collections and /v1/events unified into /v1/records)
        paths = client.get("/openapi.json").json()["paths"]
        for expected in (
            "/v1/apps",
            "/v1/records",
            "/v1/records/query",
            "/v1/records/{entity_id}",
            "/v1/records/{entity_id}/history",
            "/v1/kv/{namespace}/{key}",
            "/v1/blobs",
            "/v1/search",
        ):
            assert expected in paths
        assert "/v1/collections" not in paths

    # 4. Restart persistence
    app2 = create_backend_app(tmp_path / "data", admin_token="admin_secret", enable_semantic_search=False)
    with TestClient(app2) as client2:
        assert client2.get("/v1/kv/reader-app/draft", headers=app_h).json()["value"]["cursor"] == 42
        assert client2.get("/v1/records", headers=app_h).json()["total"] == 1
        assert client2.get(f"/v1/blobs/{blob_id}", headers=app_h).content == payload_bytes


def test_blobs_follow_current_record_permissions(tmp_path: Path) -> None:
    admin = _auth("test-admin")
    app = create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False)
    with TestClient(app) as client:
        def grant(app_id: str, domain: str, privacy: int = 1) -> dict[str, str]:
            response = client.post("/v1/apps", headers=admin, json={
                "app_id": app_id, "name": app_id, "allowed_domains": [domain], "max_privacy_level": privacy,
            })
            assert response.status_code == 201
            return _auth(response.json()["api_token"])

        uploader = grant("ledger-app", "ledger")
        peer = grant("ledger-view", "ledger")
        notes = grant("notes-app", "notes")
        aggregate = grant("aggregate-app", "ledger", privacy=2)
        upload = client.post("/v1/blobs", headers=uploader, content=b"receipt")
        assert upload.status_code == 201
        blob_id = upload.json()["blob_id"]
        url = upload.json()["url"]
        assert client.get(url, headers=uploader).content == b"receipt"
        assert client.get(url, headers=peer).status_code == 404

        refs = [{"blob_id": blob_id}]
        record = client.post("/v1/records", headers=uploader, json={
            "domain": "ledger", "kind": "expense", "entity_id": "expense", "privacy_level": 2,
            "evidence_refs": refs,
        })
        assert record.status_code == 201, record.text
        assert "evidence_refs" not in client.get("/v1/records/expense", headers=aggregate).json()["record"]
        assert client.get(url, headers=aggregate).status_code == 404

        partial = client.get(url, headers={**peer, "Range": "bytes=1-3"})
        assert partial.status_code == 206 and partial.content == b"ece"
        etag = partial.headers["ETag"]
        assert "no-store" in partial.headers["Cache-Control"]
        cached = client.get(url, headers={**peer, "If-None-Match": etag})
        assert cached.status_code == 304 and "no-store" in cached.headers["Cache-Control"]
        assert client.get(url, headers={**notes, "If-None-Match": etag}).status_code == 404

        note = {"domain": "notes", "kind": "note", "entity_id": "note"}
        padded_ref = {"evidence_refs": [{"blob_id": f" {blob_id} "}]}
        assert client.post("/v1/records", headers=notes, json={**note, **padded_ref}).status_code == 404
        assert client.post("/v1/records", headers=notes, json=note).status_code == 201
        assert client.patch("/v1/records/note", headers=notes, json=padded_ref).status_code == 404

        assert client.patch("/v1/records/expense", headers=admin, json={"privacy_level": 0}).status_code == 200
        assert client.get(url, headers={**uploader, "If-None-Match": etag}).status_code == 404
        assert client.get(url, headers=admin).content == b"receipt"
        assert client.patch("/v1/records/expense", headers=admin, json={"privacy_level": 1}).status_code == 200
        assert client.get(url, headers=peer).content == b"receipt"
        assert client.delete("/v1/records/expense", headers=admin).status_code == 200
        assert client.get(url, headers=uploader).status_code == 404


def test_blob_drafts_keep_per_app_upload_metadata_across_restore(tmp_path: Path) -> None:
    admin = _auth("test-admin")
    app = create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False)
    with TestClient(app) as client:
        response = client.post("/v1/apps", headers=admin, json={
            "app_id": "notes-app", "name": "Notes", "allowed_domains": ["notes"],
        })
        notes = _auth(response.json()["api_token"])
        first = client.post("/v1/blobs", headers={**admin, "X-Filename": "receipt.pdf"}, content=b"shared bytes")
        url = first.json()["url"]
        refs = [{"blob_id": first.json()["blob_id"]}]
        assert client.post("/v1/records", headers=admin, json={
            "domain": "ledger", "kind": "expense", "evidence_refs": refs,
        }).status_code == 201
        assert client.get(url, headers=notes).status_code == 404

        same = client.post("/v1/blobs", headers={**notes, "X-Filename": "notes.txt"}, content=b"shared bytes")
        assert same.status_code == 201 and same.json()["deduplicated"]
        assert same.json()["filename"] == "notes.txt" and same.json()["url"] == url

        saved = client.post("/v1/backups", headers=admin).json()["backup"]["name"]
        note = {"domain": "notes", "kind": "note", "entity_id": "note", "evidence_refs": refs}
        assert client.post("/v1/records", headers=notes, json=note).status_code == 201
        assert client.delete("/v1/records/note", headers=notes).status_code == 200
        assert client.get(url, headers=notes).status_code == 404

        assert client.post("/v1/backups/restore", headers=admin, params={"name": saved}).status_code == 200
        draft = client.get(url, headers=notes)
        assert draft.content == b"shared bytes" and draft.headers["Content-Type"].startswith("text/plain")
        assert client.post("/v1/records", headers=notes, json=note).status_code == 201
