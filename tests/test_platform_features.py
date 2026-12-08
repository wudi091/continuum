"""Tests for Passkey-Only mode, reverse-proxy HTTPS trust, Realtime SSE isolation, and atomic Backup/Restore."""

from __future__ import annotations

import asyncio
import io
import json
import os
import secrets
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from continuum.api import backup
from continuum.api.backend import _serialize_record, create_backend_app
from continuum.domain.models import AppClientRecord, EventRecord, PrivacyLevel, RecordRole
from tests.test_unified_auth import _build_attestation_payload, _make_es256_webauthn_pair, _setup_owner


def test_passkey_only_mode_anti_lockout_and_direct_recovery_login(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    pw = "SuperStrongPassword!2026"

    with TestClient(app, base_url="http://localhost:8799") as client:
        csrf_hdr, recovery_codes = _setup_owner(client, password=pw)

        # Cannot enable Passkey-only mode before binding at least 1 Passkey
        r_fail = client.put("/v1/auth/policy", headers=csrf_hdr, json={"password_login_disabled": True})
        assert r_fail.status_code == 422

        # Register 1 ES256 Passkey
        priv, cose, _ = _make_es256_webauthn_pair()
        cred_id = secrets.token_bytes(32)
        opts = client.post("/v1/auth/passkeys/register/options", headers=csrf_hdr, json={"label": "Primary Key"}).json()
        att = _build_attestation_payload(
            challenge_b64=opts["publicKey"]["challenge"],
            rp_id="localhost",
            origin="http://localhost:8799",
            cred_id=cred_id,
            cose_bytes=cose,
        )
        reg = client.post(
            "/v1/auth/passkeys/register/verify",
            headers=csrf_hdr,
            json={"challenge_id": opts["challenge_id"], "label": "Primary Key", **att},
        )
        assert reg.status_code == 201
        cred_id_b64 = reg.json()["passkey"]["credential_id"]

        # Enable Passkey-only mode -> succeeds
        assert client.put("/v1/auth/policy", headers=csrf_hdr, json={"password_login_disabled": True}).status_code == 200
        assert client.get("/v1/auth/state").json()["password_login_disabled"] is True

        # Deleting the last Passkey while Passkey-only is active MUST be blocked (anti-lockout!)
        assert client.delete(f"/v1/auth/passkeys/{cred_id_b64}", headers=csrf_hdr).status_code == 400

        # Logout -> password login MUST be blocked with 403 even with the right password!
        client.post("/v1/auth/logout", headers=csrf_hdr)
        r_pw = client.post("/v1/auth/login/password", json={"username": "owner@continuum.local", "password": pw})
        assert r_pw.status_code == 403

        # Direct emergency recovery login succeeds once, then rejects replay!
        rc0 = recovery_codes[0]
        r_rec = client.post(
            "/v1/auth/login/recovery",
            json={"username": "owner@continuum.local", "recovery_code": rc0},
        )
        assert r_rec.status_code == 200 and r_rec.json()["authenticated"] is True
        csrf2 = {"X-Continuum-CSRF": r_rec.json()["csrf_token"]}
        assert client.get("/v1/auth/me").status_code == 200

        # Replaying same recovery code fails
        other = TestClient(app, base_url="http://localhost:8799")
        assert (
            other.post(
                "/v1/auth/login/recovery",
                json={"username": "owner@continuum.local", "recovery_code": rc0},
            ).status_code
            == 401
        )

        # Audit log recorded blocked password login + recovery login
        ev_types = {e["event_type"] for e in client.get("/v1/auth/events").json()["events"]}
        assert "password_login_blocked" in ev_types
        assert "recovery_login_used" in ev_types

        # Disabling Passkey-only allows deleting the Passkey cleanly
        assert client.put("/v1/auth/policy", headers=csrf2, json={"password_login_disabled": False}).status_code == 200
        assert client.delete(f"/v1/auth/passkeys/{cred_id_b64}", headers=csrf2).status_code == 200


def test_trusted_reverse_proxy_https_headers_and_spoof_protection(tmp_path: Path, monkeypatch) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)

    # 1. Default (CONTINUUM_TRUST_PROXY_HEADERS=0): spoofed X-Forwarded-* MUST be ignored
    monkeypatch.delenv("CONTINUUM_TRUST_PROXY_HEADERS", raising=False)
    monkeypatch.delenv("CONTINUUM_ORIGIN", raising=False)
    monkeypatch.delenv("CONTINUUM_RP_ID", raising=False)
    with TestClient(app, base_url="http://localhost:8799") as client:
        st = client.get(
            "/v1/auth/state",
            headers={"X-Forwarded-Proto": "https", "X-Forwarded-Host": "evil.example"},
        ).json()
        assert st["origin"] == "http://localhost:8799"
        assert st["rp_id"] == "localhost"
        assert st["https"] is False

    # 2. Trusted proxy enabled (Caddy / Tailscale Serve): honors HTTPS origin, RP ID, and Secure cookie
    monkeypatch.setenv("CONTINUUM_TRUST_PROXY_HEADERS", "1")
    app2 = create_backend_app(tmp_path / "data2", enable_semantic_search=False)
    with TestClient(app2, base_url="http://127.0.0.1:8765") as client:
        proxy_hdrs = {"X-Forwarded-Proto": "https", "X-Forwarded-Host": "mybox.tailnet.ts.net"}
        st = client.get("/v1/auth/state", headers=proxy_hdrs).json()
        assert st["origin"] == "https://mybox.tailnet.ts.net"
        assert st["rp_id"] == "mybox.tailnet.ts.net"
        assert st["https"] is True

        disc = client.get("/.well-known/oauth-authorization-server", headers=proxy_hdrs).json()
        assert disc["issuer"] == "https://mybox.tailnet.ts.net"
        assert disc["authorization_endpoint"] == "https://mybox.tailnet.ts.net/oauth/authorize"

        setup = client.post(
            "/v1/auth/setup",
            headers=proxy_hdrs,
            json={"username": "owner@local", "password": "VeryStrongPassword!2026"},
        )
        assert setup.status_code == 201
        assert "secure" in setup.headers.get("set-cookie", "").lower()


def test_realtime_sse_auth_domain_and_privacy_isolation(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", admin_token="adm", enable_semantic_search=False)
    adm_hdr = {"Authorization": "Bearer adm"}

    with TestClient(app) as client:
        # Unauthenticated SSE rejected
        assert client.get("/v1/realtime").status_code == 401

        # Create L1 ledger app and L2 aggregate-only app
        ledger_tok = client.post(
            "/v1/apps",
            headers=adm_hdr,
            json={"app_id": "ledger-sub", "name": "Ledger", "allowed_domains": ["ledger"], "max_privacy_level": 1},
        ).json()["api_token"]
        l2_tok = client.post(
            "/v1/apps",
            headers=adm_hdr,
            json={"app_id": "agg-sub", "name": "Agg", "allowed_domains": None, "max_privacy_level": 2, "can_write": False},
        ).json()["api_token"]

        # Scoped app requesting unauthorized domain -> 403
        assert (
            client.get("/v1/realtime?domains=diary", headers={"Authorization": f"Bearer {ledger_tok}"}).status_code
            == 403
        )

        # Verify RealtimeHub domain + privacy fan-out enforcement directly across async subscriber queues
        hub = app.state.backend.realtime
        ledger_app = app.state.backend.index.get_app_client("ledger-sub")
        l2_app = app.state.backend.index.get_app_client("agg-sub")
        assert ledger_app is not None and l2_app is not None

        async def _verify_fanout():
            sub_ledger = hub.subscribe(app=ledger_app, domains=["ledger"], kind="expense")
            sub_l2 = hub.subscribe(app=l2_app, domains=None, kind=None)
            try:
                from datetime import datetime, timezone

                # 1. Diary L0 event -> NEITHER ledger-sub NOR l2-sub should receive it!
                ev_diary = EventRecord(
                    event_id="ev_d1",
                    entity_id="rec_d1",
                    revision=1,
                    record_role=RecordRole.FACT,
                    archive_version=1,
                    domain="diary",
                    event_type="journal",
                    event_time_start=datetime.now(timezone.utc),
                    event_time_end=datetime.now(timezone.utc),
                    source_id="app:admin",
                    privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
                    payload={"secret": "private"},
                    text_summary="secret",
                )
                assert hub.publish_record(action="create", event=ev_diary, archive_version=1, serialize_for_app=_serialize_record) == 0
                assert sub_ledger.queue.empty() and sub_l2.queue.empty()

                # 2. Ledger L2 expense with sensitive phone + numeric amount -> BOTH receive, redacted to their floor!
                ev_exp = EventRecord(
                    event_id="ev_e1",
                    entity_id="rec_e1",
                    revision=1,
                    record_role=RecordRole.FACT,
                    archive_version=2,
                    domain="ledger",
                    event_type="expense",
                    event_time_start=datetime.now(timezone.utc),
                    event_time_end=datetime.now(timezone.utc),
                    source_id="app:ledger-sub",
                    privacy_level=PrivacyLevel.L2_AGGREGATE,
                    payload={"amount_fen": 4200, "note": "coffee", "phone": "13800138000"},
                    text_summary="买咖啡",
                )
                delivered = hub.publish_record(action="create", event=ev_exp, archive_version=2, serialize_for_app=_serialize_record)
                assert delivered == 2

                msg_ledger = await asyncio.wait_for(sub_ledger.queue.get(), timeout=1.0)
                msg_l2 = await asyncio.wait_for(sub_l2.queue.get(), timeout=1.0)

                assert msg_ledger["action"] == "create" and msg_ledger["entity_id"] == "rec_e1"
                assert "phone" not in msg_ledger["record"]["data"]
                assert msg_ledger["record"]["data"]["note"] == "coffee"

                # L2 subscriber gets numeric-only payload and NO summary text
                assert msg_l2["record"]["data"] == {"amount_fen": 4200}
                assert "summary" not in msg_l2["record"]
            finally:
                hub.unsubscribe(sub_ledger.sub_id)
                hub.unsubscribe(sub_l2.sub_id)

        asyncio.run(_verify_fanout())


@pytest.mark.parametrize("change", ["domain", "privacy", "app", "service_token", "browser_session"])
def test_realtime_rechecks_grant_before_sending_a_queued_event(tmp_path, monkeypatch, change):
    admin = {"Authorization": "Bearer test-admin"}
    app = create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False)
    hub = app.state.backend.realtime
    subscribe = hub.subscribe
    waiting = Event()

    def signal_when_waiting(**kwargs):
        sub = subscribe(**kwargs)
        take = sub.queue.get

        async def get():
            waiting.set()
            return await take()

        sub.queue.get = get
        return sub

    monkeypatch.setattr(hub, "subscribe", signal_when_waiting)
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        if change == "browser_session":
            _setup_owner(client)
            session_id = client.get("/v1/auth/me").json()["session_id"]
            headers = {}
            method, path, body = "DELETE", f"/v1/auth/sessions/{session_id}", None
        else:
            grant = client.post("/v1/apps", headers=admin, json={
                "app_id": "listener", "name": "Listener", "allowed_domains": ["ledger"], "max_privacy_level": 0,
            }).json()
            headers = {"Authorization": f"Bearer {grant['api_token']}"}
            path = "/v1/apps/listener"
            if change == "service_token":
                token_id = client.get(f"{path}/tokens", headers=admin).json()["tokens"][0]["token_id"]
                method, path, body = "DELETE", f"{path}/tokens/{token_id}", None
            elif change == "app":
                method, body = "DELETE", None
            else:
                method = "PATCH"
                body = {"allowed_domains": ["workout"]} if change == "domain" else {"max_privacy_level": 2}

        stream = pool.submit(client.get, "/v1/realtime?max_events=1&heartbeat_sec=0.5", headers=headers)
        assert waiting.wait(timeout=2)
        assert client.request(method, path, headers=admin, json=body).status_code == 200
        assert client.post("/v1/records", headers=admin, json={
            "domain": "ledger", "kind": "expense", "entity_id": "post-change", "privacy_level": 1,
        }).status_code == 201
        response = stream.result(timeout=3)
        assert response.status_code == 200 and "event: connected" in response.text
        assert "event: record" not in response.text
        assert hub.active_count() == 0


@pytest.mark.parametrize("recover_on_startup", [False, True])
def test_restore_io_failure_preserves_live_data(tmp_path, monkeypatch, recover_on_startup):
    admin = {"Authorization": "Bearer test-admin"}
    app = create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False)
    replace = os.replace
    replacement = tmp_path / ".restore" / "incoming" / "state" / "index.db"
    attempts = []

    def fail_late(source, target):
        if Path(source) == replacement:
            attempts.append(source)
            raise OSError("injected failure switching the prepared index")
        return replace(source, target)

    def skip_rollback(*args):
        raise OSError("injected shutdown before rollback")

    with TestClient(app, raise_server_exceptions=False) as client:
        name = client.post("/v1/backups", headers=admin).json()["backup"]["name"]
        _setup_owner(client)
        assert client.post("/v1/records", headers=admin, json={
            "domain": "ledger", "kind": "expense", "entity_id": "after-backup", "data": {"amount": 100},
        }).status_code == 201

        with monkeypatch.context() as fault:
            fault.setattr(backup.os, "replace", fail_late)
            if recover_on_startup:
                fault.setattr(backup, "_rollback_restore", skip_rollback)
            assert client.post("/v1/backups/restore", headers=admin, params={"name": name}).status_code == 500
        assert len(attempts) == 1
        assert (tmp_path / ".restore" / "plan.json").exists() is recover_on_startup
        if not recover_on_startup:
            assert client.get("/v1/auth/me").status_code == 200
            assert client.get("/v1/records/after-backup", headers=admin).status_code == 200

    with TestClient(create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False)) as restarted:
        assert restarted.get("/v1/auth/state").json()["setup_required"] is False
        assert restarted.post("/v1/rebuild", headers=admin).json()["active_version"] == 1
        assert restarted.get("/v1/records/after-backup", headers=admin).json()["record"]["data"] == {"amount": 100}
        assert not (tmp_path / ".restore").exists()


def test_backup_restore_reconciles_record_idempotency(tmp_path: Path) -> None:
    admin = {"Authorization": "Bearer test-admin"}
    app = create_backend_app(tmp_path, admin_token="test-admin", enable_semantic_search=False)
    with TestClient(app) as client:
        def write(entity_id: str, key: str):
            return client.post("/v1/records", headers={**admin, "Idempotency-Key": key}, json={
                "domain": "ledger", "kind": "expense", "entity_id": entity_id,
            })

        before = write("before-backup", "before")
        assert before.status_code == 201
        before_id = before.json()["record"]["event_id"]
        state = app.state.backend
        state.index.record_write_idempotency("admin:legacy-before", before_id, before.json()["archive_version"])
        backup_name = client.post("/v1/backups", headers=admin).json()["backup"]["name"]

        later = write("after-backup", "after")
        assert later.status_code == 201
        later_id = later.json()["record"]["event_id"]
        assert write("after-backup", "after").status_code == 200
        assert client.post("/v1/backups/restore", headers=admin, params={"name": backup_name}).status_code == 200
        assert client.get("/v1/records/after-backup", headers=admin).status_code == 404
        assert state.index.lookup_write_idempotency(state.writer.request_id("app:admin", "after")) is None

        for key in ("before", "legacy-before"):
            restored = write("before-backup", key)
            assert restored.status_code == 200 and restored.json()["record"]["event_id"] == before_id
        replay = write("after-backup", "after")
        assert replay.status_code == 201 and replay.json()["record"]["event_id"] != later_id
        again = write("after-backup", "after")
        assert again.status_code == 200 and again.json()["status"] == "duplicate_ignored"
        assert again.json()["record"]["event_id"] == replay.json()["record"]["event_id"]
        assert client.get("/v1/records/after-backup", headers=admin).status_code == 200


def test_atomic_backup_verify_restore_and_tamper_zip_slip_rejection(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)

    with TestClient(app, base_url="http://localhost:8799") as client:
        csrf_hdr, _ = _setup_owner(client)

        # Seed app + schema + KV + blob + record
        inst = client.put(
            "/v1/apps/ledger-app/installation",
            headers=csrf_hdr,
            json={
                "name": "Ledger",
                "domain": "ledger",
                "redirect_uris": ["http://localhost:3000/callback"],
                "tables": {
                    "expense": {
                        "data_schema": {
                            "type": "object",
                            "properties": {"title": {"type": "string"}, "amount_fen": {"type": "integer"}},
                            "required": ["title", "amount_fen"],
                        }
                    }
                },
            },
        )
        assert inst.status_code == 200
        blob = client.post("/v1/blobs", headers=csrf_hdr, files={"file": ("note.txt", b"hello-blob", "text/plain")})
        assert blob.status_code == 201
        blob_id = blob.json()["blob_id"]

        rec = client.post(
            "/v1/records",
            headers=csrf_hdr,
            json={
                "domain": "ledger",
                "kind": "expense",
                "entity_id": "exp_1",
                "data": {"title": "原始咖啡", "amount_fen": 3500},
                "evidence_refs": [{"blob_id": blob_id, "note": "note.txt"}],
            },
        )
        assert rec.status_code == 201
        assert client.put("/v1/kv/ledger-app/prefs", headers=csrf_hdr, json={"value": {"currency": "CNY"}}).status_code == 200

        # 1. Create atomic backup & verify SHA-256 manifest
        bkp = client.post("/v1/backups", headers=csrf_hdr)
        assert bkp.status_code == 201, bkp.text
        bkp_name = bkp.json()["backup"]["name"]
        assert client.get("/v1/backups").json()["count"] == 1

        ver = client.post(f"/v1/backups/{bkp_name}/verify", headers=csrf_hdr)
        assert ver.status_code == 200 and ver.json()["valid"] is True

        raw_zip_bytes = client.get(f"/v1/backups/{bkp_name}").content
        assert len(raw_zip_bytes) > 100

        # 2. Mutate live data AFTER backup
        assert (
            client.patch(
                "/v1/records/exp_1",
                headers=csrf_hdr,
                json={"data": {"title": "被改坏的咖啡", "amount_fen": 99999}},
            ).status_code
            == 200
        )
        assert client.put("/v1/kv/ledger-app/prefs", headers=csrf_hdr, json={"value": {"currency": "USD"}}).status_code == 200

        # 3. Tampered archive MUST be rejected BEFORE touching live data!
        tampered_buf = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw_zip_bytes), "r") as zin, zipfile.ZipFile(tampered_buf, "w") as zout:
            for item in zin.infolist():
                payload = zin.read(item.filename)
                if item.filename == "state/app_state.json":
                    payload = payload + b" "
                zout.writestr(item, payload)
        r_tamper = client.post(
            "/v1/backups/upload-restore",
            headers=csrf_hdr,
            files={"file": ("tampered.zip", tampered_buf.getvalue(), "application/zip")},
        )
        assert r_tamper.status_code == 422

        # Zip-Slip archive MUST be rejected!
        slip_buf = io.BytesIO()
        with zipfile.ZipFile(slip_buf, "w") as zslip:
            zslip.writestr("../escape.txt", b"pwned")
        r_slip = client.post(
            "/v1/backups/upload-restore",
            headers=csrf_hdr,
            files={"file": ("slip.zip", slip_buf.getvalue(), "application/zip")},
        )
        assert r_slip.status_code == 422

        # Live data is untouched after rejected restores
        assert client.get("/v1/records/exp_1").json()["record"]["data"]["amount_fen"] == 99999

        # 4. Restore valid backup -> exact snapshot recovered (Vault + KV + Blob + Auth DB)!
        restored = client.post(f"/v1/backups/restore?name={bkp_name}", headers=csrf_hdr)
        assert restored.status_code == 200 and restored.json()["restored"] is True

        rec_after = client.get("/v1/records/exp_1").json()["record"]
        assert rec_after["data"]["title"] == "原始咖啡"
        assert rec_after["data"]["amount_fen"] == 3500
        assert client.get("/v1/kv/ledger-app/prefs").json()["value"] == {"currency": "CNY"}
        assert client.get(f"/v1/blobs/{blob_id}").content == b"hello-blob"
        assert client.get("/v1/auth/me").status_code == 200

        # Delete backup cleanly
        assert client.delete(f"/v1/backups/{bkp_name}", headers=csrf_hdr).status_code == 200
        assert client.get("/v1/backups").json()["count"] == 0
