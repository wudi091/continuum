from __future__ import annotations

import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from continuum.domain.models import (
    CoverageWindow,
    EventRecord,
    PrivacyLevel,
    ReviewClaim,
)
from continuum.engine.dag import (
    DAGExecutor,
    DAGWorkflow,
    NodeCache,
    NodeRef,
    NodeRegistry,
    NodeSpec,
)
from continuum.engine.model_manager import ModelManager, ModelSpec
from continuum.engine.review_pipeline import (
    build_default_registry,
    build_review_workflow,
)
from continuum.index.base import SimulatedCrashError
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import InferenceProvider, RuleOnlyProvider
from continuum.vault.store import VaultStore


def _utc(year: int, month: int, day: int, hour: int = 0, microsecond: int = 0) -> datetime:
    return datetime(year, month, day, hour, 0, 0, microsecond, tzinfo=timezone.utc)


def test_vault_tamper_detection_protects_active_pointer(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    entry1 = vault.commit_batch(
        [
            EventRecord(
                event_id="ev_1",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=_utc(2026, 11, 25, 8),
                event_time_end=_utc(2026, 11, 25, 8),
                source_id="opengym",
                payload={"weight_kg": 66.0},
            )
        ]
    )
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        assert index.sync_from_vault(vault) == 1

        # Commit v2 then tamper 1 byte in v2.jsonl on disk
        entry2 = vault.commit_batch(
            [
                EventRecord(
                    event_id="ev_2",
                    archive_version=2,
                    domain="workout",
                    event_type="body_weight",
                    event_time_start=_utc(2026, 12, 1, 8),
                    event_time_end=_utc(2026, 12, 1, 8),
                    source_id="opengym",
                    payload={"weight_kg": 65.5},
                )
            ]
        )
        batch2_path = vault.root / entry2.batch_relpath
        batch2_path.write_bytes(batch2_path.read_bytes() + b" ")

        with pytest.raises(ValueError, match="Checksum mismatch"):
            index.sync_from_vault(vault)

        # Active pointer must stay safely on v1
        assert index.get_active_version() == 1
        assert entry1.version_id == 1
    finally:
        index.close()


def test_duplicate_event_id_across_versions_rejected(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    ev = EventRecord(
        event_id="ev_dup",
        archive_version=1,
        domain="workout",
        event_type="body_weight",
        event_time_start=_utc(2026, 11, 25, 8),
        event_time_end=_utc(2026, 11, 25, 8),
        source_id="opengym",
        payload={"weight_kg": 66.0},
    )
    vault.commit_batch([ev])
    vault.commit_batch([ev.model_copy(update={"payload": {"weight_kg": 99.0}})])

    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        with pytest.raises(ValueError, match="Duplicate event_id"):
            index.sync_from_vault(vault)
        assert index.get_active_version() == 1
        v1 = index.query_events(_utc(2026, 11, 1), _utc(2026, 12, 1), archive_version=1)
        assert len(v1) == 1 and v1[0].payload["weight_kg"] == 66.0
    finally:
        index.close()


def test_chained_revisions_and_tombstone_retraction(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    t = _utc(2026, 11, 25, 8)
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_v1",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=t,
                event_time_end=t,
                source_id="opengym",
                payload={"weight_kg": 66.0},
            )
        ]
    )
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_v2",
                archive_version=2,
                domain="workout",
                event_type="body_weight",
                event_time_start=t,
                event_time_end=t,
                source_id="opengym",
                supersedes_event_id="ev_v1",
                payload={"weight_kg": 66.2},
            )
        ]
    )
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_v3",
                archive_version=3,
                domain="workout",
                event_type="body_weight",
                event_time_start=t,
                event_time_end=t,
                source_id="opengym",
                supersedes_event_id="ev_v2",
                payload={"weight_kg": 65.9},
            )
        ]
    )
    # v4 retracts ev_v3 with a tombstone
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_v4_del",
                archive_version=4,
                domain="workout",
                event_type="body_weight",
                event_time_start=t,
                event_time_end=t,
                source_id="opengym",
                supersedes_event_id="ev_v3",
                is_tombstone=True,
                payload={"reason": "erroneous_scale_reading"},
            )
        ]
    )

    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        assert index.sync_from_vault(vault) == 4
        q = lambda ver: index.query_events(_utc(2026, 11, 24), _utc(2026, 11, 26), archive_version=ver)

        assert [e.payload["weight_kg"] for e in q(1)] == [66.0]
        assert [e.payload["weight_kg"] for e in q(2)] == [66.2]
        assert [e.payload["weight_kg"] for e in q(3)] == [65.9]
        assert q(4) == []
    finally:
        index.close()


def test_crash_after_supersede_keeps_v1_readable_and_recovers(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    t = _utc(2026, 11, 25, 8)
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_orig",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=t,
                event_time_end=t,
                source_id="opengym",
                payload={"weight_kg": 66.0},
            )
        ]
    )
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        assert index.sync_from_vault(vault) == 1

        # v2 has 2 events: first supersedes ev_orig, second crashes before write
        vault.commit_batch(
            [
                EventRecord(
                    event_id="ev_revised",
                    archive_version=2,
                    domain="workout",
                    event_type="body_weight",
                    event_time_start=t,
                    event_time_end=t,
                    source_id="opengym",
                    supersedes_event_id="ev_orig",
                    payload={"weight_kg": 65.5},
                ),
                EventRecord(
                    event_id="ev_second",
                    archive_version=2,
                    domain="workout",
                    event_type="body_weight",
                    event_time_start=_utc(2026, 11, 26, 8),
                    event_time_end=_utc(2026, 11, 26, 8),
                    source_id="opengym",
                    payload={"weight_kg": 65.4},
                ),
            ]
        )

        with pytest.raises(SimulatedCrashError):
            index.sync_from_vault(vault, fail_after_events=1)

        # Even though ev_orig got superseded_at_version=2 before crash,
        # active_pointer is still 1, so queries MUST still see ev_orig (66.0)!
        assert index.get_active_version() == 1
        visible_v1 = index.query_events(_utc(2026, 11, 24), _utc(2026, 11, 27))
        assert [(e.event_id, e.payload["weight_kg"]) for e in visible_v1] == [("ev_orig", 66.0)]

        # Recovery completes v2 cleanly
        assert index.sync_from_vault(vault) == 2
        visible_v2 = index.query_events(_utc(2026, 11, 24), _utc(2026, 11, 27))
        assert [(e.event_id, e.payload["weight_kg"]) for e in visible_v2] == [
            ("ev_revised", 65.5),
            ("ev_second", 65.4),
        ]
    finally:
        index.close()


def test_timezone_and_microsecond_boundary_accuracy(tmp_path: Path) -> None:
    tz_bj = timezone(timedelta(hours=8))
    vault = VaultStore(tmp_path / "vault")
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_exact_zero",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=datetime(2026, 11, 25, 8, 0, 0, 0, tzinfo=tz_bj),  # 00:00:00.000000Z
                event_time_end=datetime(2026, 11, 25, 8, 0, 0, 0, tzinfo=tz_bj),
                source_id="opengym",
                payload={"weight_kg": 66.0},
            ),
            EventRecord(
                event_id="ev_half_sec",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=_utc(2026, 11, 25, 0, microsecond=500000),  # 00:00:00.500000Z
                event_time_end=_utc(2026, 11, 25, 0, microsecond=500000),
                source_id="opengym",
                payload={"weight_kg": 66.1},
            ),
        ]
    )
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        index.sync_from_vault(vault)
        # Query strictly before 00:00:00.250000Z should return ONLY ev_exact_zero
        res = index.query_events(_utc(2026, 11, 25, 0, 0), _utc(2026, 11, 25, 0, 250000))
        assert [e.event_id for e in res] == ["ev_exact_zero"]

        # Query from 00:00:00.250000Z to 00:00:00.750000Z should return ONLY ev_half_sec
        res2 = index.query_events(_utc(2026, 11, 25, 0, 250000), _utc(2026, 11, 25, 0, 750000))
        assert [e.event_id for e in res2] == ["ev_half_sec"]
    finally:
        index.close()


def test_partial_coverage_gap_subtraction_and_merging(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    vault.commit_batch(
        [],
        coverage_windows=[
            CoverageWindow(
                source_id="opengym",
                domain="workout",
                start=_utc(2026, 11, 25),
                end=_utc(2026, 12, 1),
            ),
            # Podcast has two overlapping windows that together cover Nov 20..Dec 3 completely
            CoverageWindow(
                source_id="pod_a",
                domain="podcast",
                start=_utc(2026, 11, 20),
                end=_utc(2026, 11, 27),
            ),
            CoverageWindow(
                source_id="pod_b",
                domain="podcast",
                start=_utc(2026, 11, 26),
                end=_utc(2026, 12, 3),
            ),
        ],
    )
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        index.sync_from_vault(vault)
        mm = ModelManager()
        mm.register(ModelSpec("rule_only", "rule_only", 0, lambda: RuleOnlyProvider()))
        executor = DAGExecutor(build_default_registry(), NodeCache())

        wf = build_review_workflow(
            question="检查覆盖度",
            start=_utc(2026, 11, 20),
            end=_utc(2026, 12, 3),
            domains=["workout", "podcast"],
            archive_version=1,
            model_id="rule_only",
        )
        res = executor.run(wf, {"index": index, "model_manager": mm}).outputs["guard"]

        # Podcast is fully covered (0 gaps); workout has TWO partial gaps: [11-20..11-25] & [12-01..12-03]
        assert not any("podcast" in g for g in res.coverage_gaps)
        workout_gaps = [g for g in res.coverage_gaps if "workout" in g]
        assert len(workout_gaps) == 2
        assert any("2026-11-20" in g and "2026-11-25" in g for g in workout_gaps)
        assert any("2026-12-01" in g and "2026-12-03" in g for g in workout_gaps)
    finally:
        index.close()


def test_citation_guard_catches_hallucinated_event_ids(tmp_path: Path) -> None:
    class _HallucinatingProvider(InferenceProvider):
        model_id = "hallucinator"

        def synthesize_narrative(self, *, question, claims, coverage_gaps, events) -> str:
            return "你的训练量暴涨了 5000 kg [ev:ev_fabricated_999]！"

    vault = VaultStore(tmp_path / "vault")
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_real_1",
                archive_version=1,
                domain="workout",
                event_type="body_weight",
                event_time_start=_utc(2026, 11, 25, 8),
                event_time_end=_utc(2026, 11, 25, 8),
                source_id="opengym",
                payload={"weight_kg": 66.0},
            )
        ]
    )
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        index.sync_from_vault(vault)
        mm = ModelManager()
        mm.register(ModelSpec("hallucinator", "mock", 0, lambda: _HallucinatingProvider()))
        executor = DAGExecutor(build_default_registry(), NodeCache())

        wf = build_review_workflow(
            question="训练怎么样",
            start=_utc(2026, 11, 20),
            end=_utc(2026, 12, 3),
            domains=["workout"],
            archive_version=1,
            model_id="hallucinator",
        )
        res = executor.run(wf, {"index": index, "model_manager": mm}).outputs["guard"]
        assert res.citation_guard_passed is False
        assert res.rejected_ungrounded_claims == 1
        assert "ev_fabricated_999" in res.narrative
        assert "CitationGuard 拦截" in res.narrative
    finally:
        index.close()


def test_dag_cycle_detection_and_json_roundtrip() -> None:
    reg = NodeRegistry()

    @reg.register("Pass")
    def _pass(inputs, archive_version, context):
        return inputs

    executor = DAGExecutor(reg, NodeCache())
    cyclic_wf = DAGWorkflow(
        workflow_id="bad_cycle",
        archive_version=1,
        nodes=[
            NodeSpec(node_id="a", node_type="Pass", inputs={"x": NodeRef(from_node="b")}),
            NodeSpec(node_id="b", node_type="Pass", inputs={"x": NodeRef(from_node="a")}),
        ],
    )
    with pytest.raises(ValueError, match="Cycle"):
        executor.run(cyclic_wf)

    # JSON round-trip preserves exact execution & cache hit
    valid_wf = DAGWorkflow(
        workflow_id="rt_test",
        archive_version=1,
        nodes=[
            NodeSpec(node_id="n1", node_type="Pass", inputs={"v": 42}),
            NodeSpec(node_id="n2", node_type="Pass", inputs={"prev": NodeRef(from_node="n1")}),
        ],
    )
    t1 = executor.run(valid_wf)
    assert t1.executed_nodes == ["n1", "n2"]

    reloaded = DAGWorkflow.model_validate_json(valid_wf.model_dump_json())
    t2 = executor.run(reloaded)
    assert t2.cache_hits == ["n1", "n2"]
    assert t2.executed_nodes == []

    # Bumping archive_version invalidates cache cleanly
    bumped = reloaded.model_copy(update={"archive_version": 2})
    t3 = executor.run(bumped)
    assert t3.executed_nodes == ["n1", "n2"]
    assert t3.cache_hits == []


def test_model_manager_strict_ram_budget_and_lru() -> None:
    unloaded: list[str] = []
    mm = ModelManager(max_ram_mb=3000)
    mm.register(ModelSpec("m1", "mock", 1200, lambda: "m1", lambda _: unloaded.append("m1")))
    mm.register(ModelSpec("m2", "mock", 1200, lambda: "m2", lambda _: unloaded.append("m2")))
    mm.register(ModelSpec("m3", "mock", 1200, lambda: "m3", lambda _: unloaded.append("m3")))
    mm.register(ModelSpec("huge_7b", "mock", 4800, lambda: "huge"))

    mm.acquire("m1")
    mm.acquire("m2")
    # Touch m1 so m2 becomes LRU victim
    mm.acquire("m1")
    # Reject oversized model WITHOUT evicting loaded models
    with pytest.raises(MemoryError, match="exceeding ModelManager RAM budget"):
        mm.acquire("huge_7b")
    assert set(mm.stats.loaded_ids) == {"m1", "m2"}

    # Acquiring m3 evicts LRU victim m2 (NOT m1)
    mm.acquire("m3")
    assert unloaded == ["m2"]
    assert mm.stats.loaded_ids == ["m1", "m3"]


def test_keyword_projection_survives_upgrade_and_paginates_before_decoding(tmp_path, monkeypatch):
    vault = VaultStore(tmp_path / "vault")
    vault.commit_batch([
        EventRecord(event_id=str(i), domain="notes", event_type="entry", source_id="bench",
                    event_time_start=_utc(2026, 1, 1), event_time_end=_utc(2026, 1, 1),
                    text_summary="进度 30%_A", tags=["Été", "项目"], payload={"name": "北京"})
        for i in range(4)
    ])
    path = tmp_path / "index.db"
    index = SQLiteReadIndex(path)
    try:
        index.sync_from_vault(vault)
        index._conn.execute("DROP TRIGGER IF EXISTS events_fts_insert")
        index._conn.execute("DROP TRIGGER IF EXISTS events_fts_delete")
        index._conn.execute("ALTER TABLE events_idx DROP COLUMN search_text")
    finally:
        index.close()
    index = SQLiteReadIndex(path)
    try:
        decoded = []
        decode = index._row_to_event

        def track(row):
            decoded.append(row["event_id"])
            return decode(row)

        monkeypatch.setattr(index, "_row_to_event", track)
        rows, total, _ = index.query_records(q="30%_a", sort="entity_id", offset=2, limit=1)
        assert total == 4 and decoded == [rows[0].event_id] == ["2"]
        assert index.query_records(q="30%_b")[1] == 0
        assert index.query_records(q="été 项目", tags=["项目"])[1] == 4
        assert index.query_records(q="北京", limit=0)[:2] == ([], 4)
        index.rebuild_from_vault(vault)
        assert index.query_records(q="进度")[1] == 4
    finally:
        index.close()


def test_scale_10k_events_rebuild_and_query_latency(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    base = _utc(2025, 1, 1, 0)
    total_events = 10_000
    batch_size = 1_000

    t0 = time.perf_counter()
    for b_idx in range(total_events // batch_size):
        batch = []
        for i in range(batch_size):
            seq = b_idx * batch_size + i
            ts = base + timedelta(hours=seq)
            domain = ("workout", "podcast", "diary")[seq % 3]
            batch.append(
                EventRecord(
                    event_id=f"ev_{seq:06d}",
                    archive_version=b_idx + 1,
                    domain=domain,
                    event_type="synthetic_event",
                    event_time_start=ts,
                    event_time_end=ts + timedelta(minutes=30),
                    source_id="bench",
                    privacy_level=PrivacyLevel(seq % 3),
                    payload={"seq": seq, "volume_kg": float(3000 + (seq % 1000))},
                    text_summary=f"event {seq} domain {domain}",
                )
            )
        vault.commit_batch(batch)
    commit_ms = (time.perf_counter() - t0) * 1000

    index = SQLiteReadIndex(tmp_path / "bench_index.db")
    try:
        t1 = time.perf_counter()
        ver = index.sync_from_vault(vault)
        sync_ms = (time.perf_counter() - t1) * 1000
        assert ver == 10

        t2 = time.perf_counter()
        rebuilt_ver = index.rebuild_from_vault(vault)
        rebuild_ms = (time.perf_counter() - t2) * 1000
        assert rebuilt_ver == 10

        # Run 100 sliding 7-day window queries and measure P50/P95 latency
        latencies_ms: list[float] = []
        for q_idx in range(100):
            q_start = base + timedelta(days=q_idx * 3)
            q_end = q_start + timedelta(days=7)
            qs = time.perf_counter()
            rows = index.query_events(q_start, q_end, domains=["workout"])
            latencies_ms.append((time.perf_counter() - qs) * 1000)
            assert len(rows) > 0

        latencies_ms.sort()
        p50 = statistics.median(latencies_ms)
        p95 = latencies_ms[94]
        p99 = latencies_ms[98]
        print(
            f"\n[10k Scale Bench] commit={commit_ms:.1f}ms | sync={sync_ms:.1f}ms | "
            f"rebuild={rebuild_ms:.1f}ms | window_query P50={p50:.2f}ms P95={p95:.2f}ms P99={p99:.2f}ms"
        )
        assert p95 < 50.0  # Sliding timeline window must stay well under 50 ms
    finally:
        index.close()
