from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from continuum.domain.models import (
    CompiledRollup,
    EventRecord,
    PrivacyLevel,
    SourceKind,
)
from continuum.index.sqlite_index import SQLiteReadIndex, _to_iso_utc
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.vault.store import VaultStore
from continuum.worker.runner import AsyncJobWorker


def _utc(y: int, m: int, d: int, h: int = 0) -> datetime:
    return datetime(y, m, d, h, 0, tzinfo=timezone.utc)


def test_vault_asset_checksum_tamper_detection(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        asset = vault.make_managed_asset(b"hello continuum", "a.txt")
        vault.commit_batch([], assets=[asset])
        index.sync_from_vault(vault)

        entry = vault.read_manifest().batches[0]
        assert entry.assets_relpath is not None
        asset_file = vault.root / entry.assets_relpath
        asset_file.write_bytes(asset_file.read_bytes() + b" ")

        with pytest.raises(ValueError, match="Asset checksum mismatch"):
            index.rebuild_from_vault(vault)
    finally:
        index.close()


def test_async_job_queue_retry_dead_letter_and_stale_reclaim(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    index = SQLiteReadIndex(tmp_path / "index.db")
    worker = AsyncJobWorker(vault=vault, index=index, cache_dir=tmp_path / "cache")

    try:
        # 1. Idempotent enqueue
        j1 = index.enqueue_job(idempotency_key="asr:sha256:abc", job_type="asr", max_attempts=2)
        j2 = index.enqueue_job(idempotency_key="asr:sha256:abc", job_type="asr", max_attempts=2)
        assert j1.job_id == j2.job_id

        # 2. Failing handler retries then dead-letters after max_attempts=2
        def _always_fail(_job):
            raise RuntimeError("simulated_asr_oom")

        worker.register_handler("asr", _always_fail)
        worker.run_once(job_types=["asr"])
        after_1 = index.list_jobs()[0]
        assert after_1.status == "pending" and after_1.attempts == 1

        worker.run_once(job_types=["asr"])
        after_2 = index.list_jobs()[0]
        assert after_2.status == "dead" and after_2.attempts == 2
        assert "simulated_asr_oom" in (after_2.error_msg or "")

        # 3. Stale running lock reclaim (simulating a worker process killed mid-job)
        j_stale = index.enqueue_job(idempotency_key="ocr:sha256:xyz", job_type="ocr", max_attempts=3)
        claimed = index.claim_next_job(job_types=["ocr"])
        assert claimed is not None and claimed.status == "running" and claimed.attempts == 1

        # Backdate locked_at to 10 minutes ago
        old_ts = _to_iso_utc(datetime.now(timezone.utc) - timedelta(minutes=10))
        with index._lock, index._conn:
            index._conn.execute("UPDATE async_jobs SET locked_at = ? WHERE job_id = ?", (old_ts, j_stale.job_id))

        ran: list[int] = []
        worker.register_handler("ocr", lambda job: ran.append(job.job_id))
        worker.run_once(job_types=["ocr"], stale_timeout_sec=60)
        assert ran == [j_stale.job_id]
        done_job = next(j for j in index.list_jobs() if j.job_id == j_stale.job_id)
        assert done_job.status == "done" and done_job.attempts == 2
    finally:
        index.close()


def test_compiled_rollups_persistence(tmp_path: Path) -> None:
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        r1 = CompiledRollup(
            rollup_id="week_2026_w48",
            rollup_kind="weekly",
            archive_version=2,
            window_start=_utc(2026, 11, 23),
            window_end=_utc(2026, 11, 29, 23),
            title="2026 第 48 周回顾",
            summary="完成 2 次拉日训练，第四期播客准备完成。",
            metrics={"pull_volume_delta_kg": 450.0},
            evidence_event_ids=["ev_pull_1125", "ev_pull_1201"],
            created_at=_utc(2026, 11, 30),
        )
        index.save_rollup(r1)
        loaded = index.list_rollups(rollup_kind="weekly")
        assert len(loaded) == 1
        assert loaded[0].rollup_id == "week_2026_w48"
        assert loaded[0].metrics["pull_volume_delta_kg"] == 450.0
    finally:
        index.close()


def test_concurrent_readers_and_writers_wal_safety(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    index = SQLiteReadIndex(tmp_path / "index.db")
    errors: list[Exception] = []

    def _writer(wid: int) -> None:
        try:
            for i in range(15):
                ev = EventRecord(
                    event_id=f"ev_w{wid}_{i}",
                    archive_version=1,
                    domain="workout",
                    event_type="note",
                    event_time_start=_utc(2026, 11, 1) + timedelta(hours=wid * 24 + i),
                    event_time_end=_utc(2026, 11, 1) + timedelta(hours=wid * 24 + i),
                    source_id=f"writer_{wid}",
                    payload={"seq": i},
                    text_summary=f"writer {wid} event {i}",
                )
                vault.commit_batch([ev])
                index.sync_from_vault(vault)
                index.enqueue_job(idempotency_key=f"embed:{ev.event_id}", job_type="embed", target_event_id=ev.event_id)
        except Exception as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for _ in range(40):
                _ = index.query_events(_utc(2026, 10, 1), _utc(2026, 12, 31))
                _ = index.get_active_version()
        except Exception as exc:
            errors.append(exc)

    try:
        threads = [
            threading.Thread(target=_writer, args=(1,)),
            threading.Thread(target=_writer, args=(2,)),
            threading.Thread(target=_reader),
            threading.Thread(target=_reader),
            threading.Thread(target=_reader),
            threading.Thread(target=_reader),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Concurrency errors occurred: {errors}"
        assert index.get_active_version() == 30
        all_evs = index.query_events(_utc(2026, 10, 1), _utc(2026, 12, 31))
        assert len(all_evs) == 30
        assert len(index.list_jobs()) == 30
    finally:
        index.close()


def test_mcp_privacy_gateway_zero_leak_redaction_and_audit(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_l0_raw",
                archive_version=1,
                domain="diary",
                event_type="chat_raw",
                event_time_start=_utc(2026, 12, 1, 20),
                event_time_end=_utc(2026, 12, 1, 20),
                source_id="muse",
                privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
                payload={"raw_text": "绝密个人隐私内容"},
                text_summary="L0 绝密聊天原文",
            ),
            EventRecord(
                event_id="ev_l1_mixed",
                archive_version=1,
                domain="life",
                event_type="note",
                event_time_start=_utc(2026, 12, 2, 10),
                event_time_end=_utc(2026, 12, 2, 10),
                source_id="manual",
                privacy_level=PrivacyLevel.L1_CONTROLLED,
                payload={"cost_cny": 185.0, "phone": "13800138000", "raw_text": "不应外发的长原文"},
                text_summary="医院挂号消费 185 元",
            ),
            EventRecord(
                event_id="ev_l2_agg",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=_utc(2026, 12, 3, 8),
                event_time_end=_utc(2026, 12, 3, 8),
                source_id="opengym",
                privacy_level=PrivacyLevel.L2_AGGREGATE,
                payload={"weight_kg": 66.0, "note": "晨起称重"},
                text_summary="称重 66.0 kg",
            ),
        ]
    )
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        index.sync_from_vault(vault)
        gw = ContinuumMCPGateway(vault=vault, index=index)

        # 1. Cloud / unknown caller -> L1 floor: 0 L0 events, sensitive payload keys scrubbed!
        res_cloud = gw.search(caller="claude_code", start="2026-12-01", end="2026-12-03")
        cloud_ids = {e["event_id"] for e in res_cloud["results"]}
        assert "ev_l0_raw" not in cloud_ids
        assert cloud_ids == {"ev_l1_mixed", "ev_l2_agg"}
        l1_ev = next(e for e in res_cloud["results"] if e["event_id"] == "ev_l1_mixed")
        assert "phone" not in l1_ev["payload"] and "raw_text" not in l1_ev["payload"]
        assert l1_ev["payload"]["cost_cny"] == 185.0
        # 1 blocked L0 event + 2 redacted sensitive keys = 3 total redactions
        assert res_cloud["redacted_count"] == 3

        # Unknown caller fails closed to L1 too
        res_unknown = gw.search(caller="untrusted_bot", query="绝密")
        assert res_unknown["count"] == 0

        # 2. Aggregate-only caller -> L2 floor: only numeric payload, no text_summary
        res_l2 = gw.search(caller="aggregate_only", start="2026-12-01", end="2026-12-03")
        assert [e["event_id"] for e in res_l2["results"]] == ["ev_l2_agg"]
        assert "text_summary" not in res_l2["results"][0]
        assert res_l2["results"][0]["payload"] == {"weight_kg": 66.0}

        # 3. Local trusted caller -> L0 floor: sees everything unredacted
        res_local = gw.search(caller="local_trusted", start="2026-12-01", end="2026-12-03")
        assert len(res_local["results"]) == 3
        assert res_local["redacted_count"] == 0

        # 4. Every call recorded in mcp_audit_log
        logs = index.list_audit_logs()
        assert len(logs) == 4
        assert {l.caller for l in logs} == {"claude_code", "untrusted_bot", "aggregate_only", "local_trusted"}
    finally:
        index.close()


def test_mcp_idempotent_add(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        gw = ContinuumMCPGateway(vault=vault, index=index)

        # Retry add with identical idempotency_key -> commits ONCE
        r1 = gw.add(
            caller="codex",
            idempotency_key="req_20261206_001",
            domain="commitment",
            kind="commitment_confirmed",
            event_time="2026-12-06T10:00:00+00:00",
            content="本周完成 Continuum 存储与 MCP 网关",
            data={"commitment_id": "c_v2", "status": "pending"},
        )
        r2 = gw.add(
            caller="codex",
            idempotency_key="req_20261206_001",
            domain="commitment",
            kind="commitment_confirmed",
            event_time="2026-12-06T10:00:00+00:00",
            content="本周完成 Continuum 存储与 MCP 网关",
            data={"commitment_id": "c_v2", "status": "pending"},
        )
        assert r1["status"] == "committed"
        assert r2["status"] == "duplicate_ignored"
        assert r1["event_id"] == r2["event_id"]
        assert index.get_active_version() == 1

        ev = index.query_events(_utc(2026, 12, 1), _utc(2026, 12, 10))[0]
        assert ev.source_kind == SourceKind.AGENT_REPORTED
    finally:
        index.close()
