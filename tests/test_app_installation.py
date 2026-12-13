import asyncio
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock

from continuum.api.backend import create_backend_app
from continuum.domain.table_schema import InvalidRecord
from continuum.index import sqlite_index
from continuum.mcp_server.gateway import ContinuumMCPGateway


ADMIN = {"Authorization": "Bearer test-admin"}


def make_backend(root: Path):
    return create_backend_app(root, admin_token="test-admin", enable_semantic_search=False)


def ledger_manifest():
    return {
        "name": "Ledger",
        "domain": "ledger",
        "tables": {
            "account": {
                "data_schema": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
            "expense": {
                "data_schema": {
                    "type": "object",
                    "properties": {"amount_fen": {"type": "integer"}, "account_id": {"type": "string"}},
                    "required": ["amount_fen", "account_id"],
                },
                "references": {"account_id": "account"},
            },
        },
    }


def install_ledger(client: TestClient):
    response = client.put("/v1/apps/reading-ledger/installation", headers=ADMIN, json=ledger_manifest())
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["created"]
    return {"Authorization": f"Bearer {result['api_token']}"}


def test_table_order_uses_authorized_contracts_without_a_model(tmp_path):
    with TestClient(make_backend(tmp_path)) as client:
        def install(domain, aliases, topics=()):
            response = client.put(f"/v1/apps/{domain}/installation", headers=ADMIN, json={
                "domain": domain, "name": domain, "tables": {"entry": {
                    "data_schema": {"title": "读书笔记", "type": "object", "properties": {"title": {"type": "string"}}},
                    "search_aliases": aliases, "search_summary_terms": list(topics),
                }},
            })
            response.raise_for_status()
            return response.json()

        account = install("reading", [])
        reader = {"Authorization": "Bearer " + account["api_token"]}
        for date in ("2026-12-05", "2026-12-01"):
            client.post("/v1/records", headers=reader, json={
                "domain": "reading", "kind": "entry", "occurred_at": date, "data": {"title": date},
                "summary": "科幻小说" if date == "2026-12-01" else "旅行日记",
            }).raise_for_status()

        def ask(query, headers=reader, **extra):
            response = client.post("/v1/search", headers=headers, json={"query": query, **extra})
            response.raise_for_status()
            return response.json()

        assert ask("查看最早一条读书笔记")["results"][0]["data"]["title"] == "2026-12-01"
        install("reading", ["摘录", "阅读"])
        install("library", ["摘录"])
        question = "上次摘录了什么？"
        assert ask(question)["results"][0]["data"]["title"] == "2026-12-05"
        assert ask("最新一条记录", kind="entry")["search_plan"]["domain"] == "reading"
        novel = ask("上次摘录了什么科幻小说")
        assert novel["structured"]["reason"] == "uncertain_conditions" and not novel["results"]
        install("reading", ["摘录", "阅读"], ["科幻小说"])
        novel = ask("上次摘录了什么科幻小说")
        assert novel["search_plan"]["summary_contains"] == "科幻小说"
        assert novel["results"][0]["data"]["title"] == "2026-12-01"
        comparison = ask("上次摘录和上上次相比")
        assert comparison["structured"]["reason"] == "uncertain_conditions" and not comparison["results"]
        ambiguous = ask(question, headers=ADMIN)
        assert ambiguous["structured"]["reason"] == "ambiguous_table" and not ambiguous["results"]
        assert {item["domain"] for item in ambiguous["search_plan"]["table_choices"]} == {"reading", "library"}
        assert ask(question, headers=ADMIN, domains=["library"])["count"] == 0
        assert client.post("/v1/search", headers=reader, json={"query": question, "domains": ["library"]}).status_code == 403


def test_offline_metrics_bind_units_and_aggregate_before_pagination(tmp_path):
    app = create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False,
                             enable_background_worker=False, structured_record_limit=3)
    with TestClient(app, headers=ADMIN) as client:
        fields = {
            "books": {"description": "书籍页数", "sum_unit": "页"},
            "notes": {"description": "笔记页数", "sum_unit": "页"},
            "minutes": {"description": "阅读时长", "sum_unit": "分钟"},
        }
        table = {"data_schema": {"type": "object", "properties": dict.fromkeys(fields, {"type": "integer"})},
                 "search_aliases": ["阅读", "读书", "看书"], "search_fields": fields}
        client.put("/v1/apps/reader/installation", json={
            "name": "Reader", "domain": "library", "tables": {"visit": table},
        }).raise_for_status()

        def write(day, data):
            response = client.post("/v1/records", json={
                "domain": "library", "kind": "visit", "entity_id": f"book-{day}", "occurred_at": f"2026-12-{day:02d}",
                "data": data,
            })
            response.raise_for_status()
            return response.json()["archive_version"]

        def ask(query, **kwargs):
            result = client.post("/v1/search", json={"query": query, "top_k": 1, **kwargs})
            result.raise_for_status()
            return result.json()["structured"]

        write(1, {"books": 80, "notes": 2, "minutes": 56})
        write(5, {"books": 15, "notes": 1, "minutes": 0})
        snapshot = write(3, {"books": 5, "notes": 3, "minutes": 8})
        query = "最近两次阅读一共多少分钟"
        result = ask(query)
        assert result["value"] == 8 and result["matched_records"] == 2
        assert app.state.backend.index.list_audit_logs(limit=1)[0].returned_ids == ["book-5", "book-3"]
        assert ask("上次看书多少分钟")["value"] == 0
        assert ask("上次阅读的时候一共多少分钟")["value"] == 0
        assert ask("上上次看书的阅读时长是多少")["value"] == 8
        assert ask("2026年12月阅读了多少分钟")["value"] == 64
        assert ask("最近两次读了几分钟书")["value"] == 8
        assert ask("上次看了多少分钟")["value"] == 0
        assert ask("上两次阅读总时长是多少")["value"] == 8
        assert ask("上次阅读之前的看书是哪天")["matched_records"] == 1
        assert ask("最近那次在北京阅读是哪天")["reason"] == "uncertain_conditions"
        assert ask("阅读书籍页数合计多少页")["value"] == 100
        assert ask("阅读笔记页数合计是多少", end="2026-12-03")["value"] == 5
        assert ask("阅读总计多少页")["reason"] == "uncertain_conditions"
        assert ask("最近两次阅读平均多少分钟")["reason"] == "uncertain_conditions"
        assert ask("本月阅读了几次科幻小说")["reason"] == "uncertain_conditions"
        assert ask("上次看书是在哪里")["reason"] == "uncertain_conditions"
        assert ask("最近阅读这本书的日期")["reason"] == "uncertain_conditions"
        assert ask(query, start="2026-12-05")["reason"] == "insufficient_records"
        state = app.state.backend
        gateway = ContinuumMCPGateway(vault=state.vault, index=state.index)
        mcp = gateway.search(caller="local_trusted", query=query, limit=1)
        citations = mcp["structured"]["contributors"]
        assert mcp["count"] == 1 and mcp["structured"]["value"] == 8
        assert citations[0]["pointers"] == ("/payload/minutes", "/event_type", "/event_time_start")
        assert state.index.list_audit_logs(limit=1)[0].returned_ids == [row["event_id"] for row in citations]
        write(6, {"books": 1})
        assert ask(query)["reason"] == "missing_evidence"
        assert ask(query, version=snapshot)["value"] == 8
        assert ask("阅读时长总计多少分钟")["reason"] == "range_too_large"


def test_installed_fields_and_local_ids_are_scoped_per_domain(tmp_path):
    seen = []

    class Model:
        def close(self):
            pass

        def complete_json(self, messages, schema, *, max_tokens):
            prompt = json.loads(messages[-1]["content"])
            if "aggregation" in prompt:
                return {"operation": "sum", "quote": "合计"}
            seen.append(prompt["views"])
            field, = prompt["fields"]
            return {"mode": "sum", "view": prompt["views"][0], "dates": [], "order": "all", "filters": [],
                    "measure": {"field": field, "member": "", "quote": "金额", "grouping": ""}}

    def backend():
        return create_backend_app(tmp_path, admin_token="test-admin", search_model=Model(), enable_semantic_search=False)

    table = {"data_schema": {"type": "object", "properties": {"amount": {"type": "integer"}}},
             "search_fields": {"amount": {"description": "金额", "sum_unit": "分"}}}
    grants = {}
    ids = set()
    with TestClient(backend()) as client:
        for domain, amount in (("travel", 51), ("office", 83)):
            manifest = {"name": domain, "domain": domain, "tables": {"expense": table, "refund": table}}
            install = client.put(f"/v1/apps/{domain}/installation", json=manifest, headers=ADMIN)
            assert install.status_code == 200, install.text
            headers = grants[domain] = {"Authorization": "Bearer " + install.json()["api_token"]}
            for kind in manifest["tables"]:
                body = {"domain": domain, "kind": kind, "local_id": "1", "data": {"amount": amount}}
                response = client.post("/v1/records", headers=headers, json=body)
                assert response.status_code == 201, response.text
                ids.add(response.json()["record"]["entity_id"])
                assert client.post("/v1/records", headers=headers, json=body).status_code == 409
            search = {"query": "金额合计多少", "kind": "expense"}
            result = client.post("/v1/search", headers=headers, json=search).json()
            assert result["structured"]["value"] == amount
            assert result["structured"]["contributors"][0]["pointers"][0] == "/data/amount"
        assert len(ids) == 4 and seen == [["travel/expense"], ["office/expense"]]
        denied = client.post("/v1/search", headers=headers, json={**search, "domains": ["travel"]})
        assert denied.status_code == 403
        assert client.post("/v1/records", headers=headers, json={**body, "entity_id": "x"}).status_code == 422
    with TestClient(backend()) as client:
        result = client.post("/v1/search", headers=grants["travel"], json=search).json()
        assert result["structured"]["value"] == 51


def create_account(client: TestClient, auth: dict[str, str]) -> None:
    response = client.post("/v1/records", headers=auth, json={
        "domain": "ledger",
        "kind": "account",
        "entity_id": "account_bank",
        "data": {"name": "Bank card"},
    })
    assert response.status_code == 201, response.text


def expense_record():
    return {
        "domain": "ledger",
        "kind": "expense",
        "entity_id": "expense_metro",
        "data": {"amount_fen": 400, "account_id": "account_bank"},
    }


@pytest.mark.parametrize("field", ["domain", "kind"])
def test_record_writes_reject_blank_identifiers(tmp_path, field):
    app = make_backend(tmp_path / "data")
    with TestClient(app) as client:
        blank = {field: " \t "}
        assert client.post("/v1/records", headers=ADMIN, json={**expense_record(), **blank}).status_code == 422
        assert client.get("/v1/health").json()["active_version"] == 0

        assert client.post("/v1/records", headers=ADMIN, json=expense_record()).status_code == 201
        invalid_patch = client.patch("/v1/records/expense_metro", headers=ADMIN, json=blank)
        assert invalid_patch.status_code == 422
        assert client.get("/v1/health").json()["active_version"] == 1


def test_nullable_reference_and_schema_error_details(tmp_path):
    manifest = ledger_manifest()
    rules = manifest["tables"]["expense"]["data_schema"]
    rules["required"].remove("account_id")
    rules["properties"]["account_id"]["type"] = ["string", "null"]
    rules["properties"]["amount_fen"]["minimum"] = 0
    rules["properties"]["entered_at"] = {"type": "string", "format": "date-time"}
    rules["properties"]["receipt_url"] = {"type": "string", "format": "uri"}

    with TestClient(make_backend(tmp_path / "data")) as client:
        installed = client.put("/v1/apps/ledger-ui/installation", headers=ADMIN, json=manifest)
        assert installed.status_code == 200, installed.text
        auth = {"Authorization": f"Bearer {installed.json()['api_token']}"}
        create_account(client, auth)
        assert client.post("/v1/records", headers=auth, json=expense_record()).status_code == 201

        for data, detail in (
            ({"amount_fen": "400"}, "data.amount_fen: expected type integer"),
            ({"amount_fen": -1}, "data.amount_fen: failed minimum constraint 0"),
            ({"entered_at": "not-a-date"}, "data.entered_at: expected format date-time"),
            ({"receipt_url": "relative/path"}, "data.receipt_url: expected format uri"),
        ):
            response = client.patch("/v1/records/expense_metro", headers=auth, json={"data": data})
            assert response.status_code == 422
            assert response.json()["detail"] == detail

        assert client.delete("/v1/records/account_bank", headers=auth).status_code == 409
        cleared = client.patch("/v1/records/expense_metro", headers=auth, json={"data": {"account_id": None}})
        assert cleared.status_code == 200
        assert cleared.json()["record"]["data"]["account_id"] is None
        assert client.delete("/v1/records/account_bank", headers=auth).status_code == 200


def test_admin_and_upload_routes_return_503_while_vault_is_locked(tmp_path, monkeypatch):
    app = make_backend(tmp_path / "data")
    other = make_backend(tmp_path / "data")
    with TestClient(app) as client, TestClient(other):
        install_ledger(client)
        state = app.state.backend
        monkeypatch.setattr(state.vault, "write_lock", FileLock(state.vault.write_lock.lock_file, timeout=0))
        with other.state.backend.vault.write_lock:
            for method, path, kwargs in (
                ("POST", "/v1/apps", {"json": {"app_id": "other", "name": "Other"}}),
                ("DELETE", "/v1/apps/reading-ledger", {}),
                ("PUT", "/v1/apps/new-ledger/installation", {"json": ledger_manifest()}),
                ("POST", "/v1/rebuild", {}),
                ("POST", "/v1/blobs", {"content": b"receipt"}),
            ):
                result = client.request(method, path, headers=ADMIN, **kwargs)
                assert result.status_code == 503
                assert result.headers["Retry-After"] == "1"

        def fail_projection(*args, **kwargs):
            raise AssertionError("App authorization should be independent of index recovery")

        monkeypatch.setattr(state.index, "sync_from_vault", fail_projection)
        assert client.post("/v1/apps", headers=ADMIN, json={"app_id": "other", "name": "Other"}).status_code == 201
        assert client.delete("/v1/apps/reading-ledger", headers=ADMIN).status_code == 200


def test_concurrent_blob_uploads_deduplicate_off_the_event_loop(tmp_path, monkeypatch):
    root = tmp_path / "data"
    apps = (make_backend(root), make_backend(root))

    def check_lookup(state):
        get_asset = state.index.get_asset

        def checked(asset_id):
            assert state.vault.write_lock.is_locked
            with pytest.raises(RuntimeError, match="no running event loop"):
                asyncio.get_running_loop()
            return get_asset(asset_id)

        monkeypatch.setattr(state.index, "get_asset", checked)

    with TestClient(apps[0]) as first, TestClient(apps[1]) as second:
        for app in apps:
            check_lookup(app.state.backend)
        start = Barrier(2, timeout=5)

        def upload(client):
            start.wait()
            response = client.post("/v1/blobs", headers=ADMIN, content=b"The same receipt")
            assert response.status_code == 201, response.text
            return response.json()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(upload, client) for client in (first, second)]
            results = [future.result(timeout=10) for future in futures]
        assert results[0]["blob_id"] == results[1]["blob_id"]
        assert sorted(result["deduplicated"] for result in results) == [False, True]
        assert first.get("/v1/health").json()["active_version"] == 1


def test_install_reuse_and_validate_one_ledger(tmp_path):
    with TestClient(make_backend(tmp_path / "data")) as client:
        operation = client.get("/openapi.json").json()["paths"]["/v1/apps/{app_id}/installation"]["put"]
        assert operation["security"] == [{"HTTPBearer": []}]
        legacy = client.post("/v1/records", headers=ADMIN, json={
            "domain": "ledger", "kind": "legacy_note", "data": {"text": "Already stored"},
        })
        assert legacy.status_code == 201
        auth = install_ledger(client)
        repeated = client.put("/v1/apps/reading-ledger/installation", headers=ADMIN, json=ledger_manifest())
        assert repeated.status_code == 200
        assert not repeated.json()["created"] and repeated.json()["api_token"] is None
        assert len(repeated.json()["tables"]) == 2
        assert client.put("/v1/apps/other/installation", headers=auth, json=ledger_manifest()).status_code == 403
        assert client.get("/v1/record-schemas?domain=workout", headers=auth).status_code == 403

        invalid = client.post("/v1/records", headers=auth, json=expense_record())
        assert invalid.status_code == 422
        assert "data.account_id" in invalid.json()["detail"]
        create_account(client, auth)

        body = expense_record()
        body["data"]["amount_fen"] = "400"
        assert client.post("/v1/records", headers=auth, json=body).status_code == 422
        body = expense_record()
        body["data"]["amount_yuan"] = 4
        assert client.post("/v1/records", headers=auth, json=body).status_code == 422
        body = expense_record()
        body["kind"] = "expnese"
        assert client.post("/v1/records", headers=auth, json=body).status_code == 422
        assert client.get("/v1/health").json()["active_version"] == 2

        created = client.post("/v1/records", headers=auth, json={
            **expense_record(), "domain": " ledger ", "kind": " expense ",
        })
        assert created.status_code == 201, created.text
        assert created.json()["record"]["schema_version"] == 1
        replaced = client.put("/v1/apps/new-ledger-ui/installation", headers=ADMIN, json={
            "name": "New ledger UI", "domain": "ledger",
        })
        assert replaced.status_code == 200
        new_auth = {"Authorization": f"Bearer {replaced.json()['api_token']}"}
        edited = client.patch("/v1/records/expense_metro", headers=new_auth, json={
            "expected_revision": 1, "data": {"amount_fen": 500},
        })
        assert edited.status_code == 200
        assert edited.json()["record"]["data"] == {"amount_fen": 500, "account_id": "account_bank"}
        assert client.delete("/v1/records/account_bank", headers=new_auth).status_code == 409
        legacy_edit = client.patch(f"/v1/records/{legacy.json()['record']['entity_id']}", headers=new_auth, json={
            "data": {"text": "Still editable"},
        })
        assert legacy_edit.status_code == 200


def test_current_table_iterator_releases_index_lock_before_iteration(tmp_path):
    app = make_backend(tmp_path / "data")
    with TestClient(app) as client:
        auth = install_ledger(client)
        create_account(client, auth)
        index = app.state.backend.index
        records = index.iter_current_table_records("ledger", "account")
        assert next(records).entity_id == "account_bank"
        with ThreadPoolExecutor(max_workers=1) as pool:
            check = pool.submit(index.get_active_version)
            try:
                assert check.result(timeout=2) == 1
            finally:
                records.close()


def test_adopting_schema_checks_existing_table_before_granting_access(tmp_path):
    app = make_backend(tmp_path / "data")
    with TestClient(app) as client:
        old = client.post("/v1/records", headers=ADMIN, json=expense_record())
        assert old.status_code == 201
        blocked = client.put("/v1/apps/reading-ledger/installation", headers=ADMIN, json=ledger_manifest())
        assert blocked.status_code == 409
        assert "expense_metro" in blocked.json()["detail"]
        assert app.state.backend.index.get_app_client("reading-ledger") is None
        assert client.get("/v1/record-schemas?domain=ledger", headers=ADMIN).json()["tables"] == []

        create_account(client, ADMIN)
        auth = install_ledger(client)
        saved = client.get("/v1/records/expense_metro", headers=auth).json()["record"]
        assert saved["data"] == expense_record()["data"]
        assert saved["revision"] == 1


def test_schema_versions_and_failed_installation_are_atomic(tmp_path):
    app = make_backend(tmp_path / "data")
    with TestClient(app, raise_server_exceptions=False) as client:
        with sqlite3.connect(app.state.backend.index.db_path) as db:
            db.execute("""
                CREATE TRIGGER fail_expense_schema BEFORE INSERT ON record_schemas
                WHEN NEW.kind = 'expense'
                BEGIN
                    SELECT RAISE(ABORT, 'Injected installation failure');
                END
            """)
        failed = client.put("/v1/apps/reading-ledger/installation", headers=ADMIN, json=ledger_manifest())
        assert failed.status_code == 500
        assert client.get("/v1/record-schemas?domain=ledger", headers=ADMIN).json()["tables"] == []
        assert app.state.backend.index.get_app_client("reading-ledger") is None
        with sqlite3.connect(app.state.backend.index.db_path) as db:
            db.execute("DROP TRIGGER fail_expense_schema")

        auth = install_ledger(client)
        create_account(client, auth)
        assert client.post("/v1/records", headers=auth, json=expense_record()).status_code == 201
        original = ledger_manifest()
        changed = deepcopy(original)
        properties = changed["tables"]["expense"]["data_schema"]["properties"]
        properties["amount_fen"]["type"] = "string"
        rejected = client.put("/v1/apps/conflicting/installation", headers=ADMIN, json=changed)
        assert rejected.status_code == 409
        assert app.state.backend.index.get_app_client("conflicting") is None

        properties["amount_fen"]["type"] = "integer"
        properties["note"] = {"type": "string"}
        upgraded = client.put("/v1/apps/reading-ledger/installation", headers=ADMIN, json=changed).json()
        assert upgraded["tables"][1]["schema_version"] == 2 and upgraded["api_token"] is None
        repeated = client.put("/v1/apps/reading-ledger/installation", headers=ADMIN, json=original).json()
        assert repeated["tables"][1]["schema_version"] == 2
        historical = client.get("/v1/record-schemas?kind=expense&schema_version=1", headers=auth).json()
        assert "note" not in historical["tables"][0]["definition"]["data_schema"]["properties"]

        invalid = client.patch("/v1/records/expense_metro", headers=auth, json={"unset_keys": ["account_id"]})
        assert invalid.status_code == 422
        edit = client.patch("/v1/records/expense_metro", headers=auth, json={"data": {"note": "Metro"}})
        assert edit.status_code == 200 and edit.json()["record"]["schema_version"] == 2
        assert client.post("/v1/rebuild", headers=ADMIN).status_code == 200
        history = client.get("/v1/records/expense_metro/history", headers=auth).json()
        assert {entry["schema_version"] for entry in history["revisions"]} == {1, 2}


def test_recovery_after_vault_commit_and_full_directory_restore(tmp_path, monkeypatch):
    root = tmp_path / "data"
    app = make_backend(root)
    with TestClient(app, raise_server_exceptions=False) as client:
        auth = install_ledger(client)
        create_account(client, auth)
        state = app.state.backend
        sync = state.index.sync_from_vault

        def fail_after_append(vault, **kwargs):
            if vault.read_manifest().latest_version > state.index.get_active_version():
                raise RuntimeError("Injected failure before record projection")
            return sync(vault, **kwargs)

        header = {**auth, "Idempotency-Key": "metro-operation"}
        with monkeypatch.context() as inject:
            inject.setattr(state.index, "sync_from_vault", fail_after_append)
            failed = client.post("/v1/records", headers=header, json=expense_record())
            assert failed.status_code == 500
            assert state.index.get_active_version() == 1
            assert state.vault.read_manifest().latest_version == 2

    restored = tmp_path / "restored"
    shutil.copytree(root, restored)
    with TestClient(make_backend(restored)) as client:
        recovered = client.post("/v1/records", headers=header, json=expense_record())
        assert recovered.status_code == 200
        assert recovered.json()["status"] == "duplicate_ignored"
        assert recovered.json()["record"]["schema_version"] == 1
        assert client.get("/v1/health").json()["active_version"] == 2
        assert len(client.get("/v1/record-schemas", headers=auth).json()["tables"]) == 2


def test_legacy_index_migration_keeps_app_state_after_cache_removal(tmp_path, monkeypatch):
    legacy_path = tmp_path / "cache" / "index.db"
    legacy_path.parent.mkdir()
    with closing(sqlite3.connect(legacy_path)) as legacy_db:
        legacy_db.execute("PRAGMA journal_mode=WAL")
        with monkeypatch.context() as old_version:
            old_version.setattr(sqlite_index, "STATE_INDEX_PATH", Path("cache/index.db"))
            with TestClient(make_backend(tmp_path)) as old:
                auth = install_ledger(old)
                create_account(old, auth)
                assert old.put("/v1/kv/reading-ledger/settings", headers=auth, json={"value": "CNY"}).status_code == 200
                blob = old.post("/v1/blobs", headers=auth, content=b"metro receipt").json()
                response = old.post("/v1/records", headers=auth, json={
                    **expense_record(), "evidence_refs": [{"blob_id": blob["blob_id"]}],
                })
                assert response.status_code == 201, response.text
        with legacy_db:
            legacy_db.execute("DROP TABLE event_blob_refs")
            legacy_db.execute("DROP TABLE blob_uploads")
        assert legacy_path.with_name("index.db-wal").stat().st_size > 0

        migrated_app = make_backend(tmp_path)
        assert migrated_app.state.backend.index.db_path == tmp_path / "state" / "index.db"
        with TestClient(migrated_app) as migrated:
            assert migrated.get(blob["url"], headers=auth).content == b"metro receipt"

    shutil.rmtree(legacy_path.parent)
    with TestClient(make_backend(tmp_path)) as restarted:
        assert restarted.get("/v1/kv/reading-ledger/settings", headers=auth).json()["value"] == "CNY"
        assert restarted.get("/v1/records/expense_metro", headers=auth).json()["record"]["data"]["amount_fen"] == 400
        assert restarted.get("/v1/record-schemas?kind=expense", headers=auth).json()["tables"][0]["kind"] == "expense"
        assert restarted.get(blob["url"], headers=auth).content == b"metro receipt"


@pytest.mark.parametrize("install_tables", [False, True])
def test_registration_retries_after_service_token_failure(tmp_path, monkeypatch, install_tables):
    app = make_backend(tmp_path / "data")
    if install_tables:
        method, path, body = "PUT", "/v1/apps/reading-ledger/installation", ledger_manifest()
    else:
        method, path, body = "POST", "/v1/apps", {
            "app_id": "reading-ledger", "name": "Ledger", "allowed_domains": ["ledger"], "require_dpop": False,
        }
    with TestClient(app, raise_server_exceptions=False) as client:
        state = app.state.backend
        issue = state.auth.issue_service_token

        def fail_after_token_write(**kwargs):
            issue(**kwargs)
            raise OSError("injected failure before returning initial token")

        with monkeypatch.context() as fault:
            fault.setattr(state.auth, "issue_service_token", fail_after_token_write)
            failure = client.request(method, path, headers=ADMIN, json=body)
        assert failure.status_code == 500
        assert state.index.get_app_client("reading-ledger") is None
        assert state.auth.store.get_oauth_client("reading-ledger") is None
        assert state.auth.store.list_service_tokens("reading-ledger") == []
        assert state.index.list_table_schemas(["ledger"]) == []

        retry = client.request(method, path, headers=ADMIN, json=body)
        assert retry.status_code == (200 if install_tables else 201), retry.text
        auth = {"Authorization": f"Bearer {retry.json()['api_token']}"}
        assert client.get("/v1/record-schemas", headers=auth).status_code == 200
        repeated = client.request(method, path, headers=ADMIN, json=body)
        if install_tables:
            assert repeated.json()["created"] is False and repeated.json()["api_token"] is None
        else:
            assert repeated.status_code == 409
        assert len(state.auth.store.list_service_tokens("reading-ledger")) == 1


def test_two_backend_instances_serialize_revision_check(tmp_path):
    root = tmp_path / "data"
    with TestClient(make_backend(root)) as first:
        auth = install_ledger(first)
        create_account(first, auth)
        assert first.post("/v1/records", headers=auth, json=expense_record()).status_code == 201
        with TestClient(make_backend(root)) as second:
            start = Barrier(2, timeout=5)

            def edit(client, amount):
                start.wait()
                return client.patch("/v1/records/expense_metro", headers=auth, json={
                    "expected_revision": 1, "data": {"amount_fen": amount},
                }).status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = [pool.submit(edit, client, amount) for client, amount in ((first, 500), (second, 600))]
                assert sorted(outcome.result(timeout=10) for outcome in outcomes) == [200, 409]
        assert first.get("/v1/health").json()["active_version"] == 3


def test_mcp_uses_installed_schema_on_add(tmp_path):
    app = make_backend(tmp_path / "data")
    with TestClient(app) as client:
        auth = install_ledger(client)
        create_account(client, auth)
        state = app.state.backend
        gateway = ContinuumMCPGateway(vault=state.vault, index=state.index)
        args = {
            "caller": "local_trusted",
            "domain": "ledger",
            "kind": "expense",
            "event_time": "2026-12-07T09:00:00+08:00",
            "content": "Metro",
        }
        with pytest.raises(InvalidRecord, match="data.amount_fen"):
            gateway.add(**args, idempotency_key="invalid", data={
                "amount_fen": "400", "account_id": "account_bank",
            })
        assert state.index.get_active_version() == 1

        for expected in ("committed", "duplicate_ignored"):
            result = gateway.add(
                **args, idempotency_key="metro", data={"amount_fen": 400, "account_id": "account_bank"},
            )
            assert result["status"] == expected
        saved = client.get(f"/v1/records/{result['event_id']}", headers=auth).json()["record"]
        assert saved["schema_version"] == 1
        assert state.index.get_active_version() == 2
