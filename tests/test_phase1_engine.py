from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from continuum.domain.models import (
    CoverageWindow,
    EventRecord,
    EvidenceRef,
    PrivacyLevel,
    TimePrecision,
)
from continuum.engine.dag import DAGExecutor, NodeCache
from continuum.engine.model_manager import ModelManager, ModelSpec
from continuum.engine.review_pipeline import (
    build_default_registry,
    build_review_workflow,
    diff_reviews,
)
from continuum.index.base import SimulatedCrashError
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import (
    RuleOnlyProvider,
    register_local_gguf_models,
)
from continuum.vault.store import VaultStore


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def _seed_v1_and_v2(vault: VaultStore) -> tuple[str, str]:
    blob_workout = vault.put_blob(b'{"source": "opengym", "pull": 4200}', suffix=".json")
    blob_audio = vault.put_blob(b"fake-podcast-ep4-audio-bytes", suffix=".mp3")

    # v1: Nov 25 pull workout + 66kg weight + Dec 3 podcast ep4 + an L0 raw chat note
    v1_events = [
        EventRecord(
            event_id="ev_pull_1125",
            archive_version=1,
            domain="workout",
            event_type="workout_session",
            event_time_start=_utc(2026, 11, 25, 19),
            event_time_end=_utc(2026, 11, 25, 20),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"split": "pull", "volume_kg": 4200.0},
            evidence_refs=[EvidenceRef(blob_id=blob_workout, locator={"type": "json_path", "path": "$.pull"})],
            text_summary="11月25日拉日训练 4200 kg",
        ),
        EventRecord(
            event_id="ev_weight_1125",
            archive_version=1,
            domain="workout",
            event_type="body_weight",
            event_time_start=_utc(2026, 11, 25, 8),
            event_time_end=_utc(2026, 11, 25, 8),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L2_AGGREGATE,
            payload={"weight_kg": 66.0},
            evidence_refs=[EvidenceRef(blob_id=blob_workout)],
            text_summary="11月25日称重 66.0 kg",
        ),
        EventRecord(
            event_id="ev_podcast_ep4",
            archive_version=1,
            domain="podcast",
            event_type="podcast_published",
            event_time_start=_utc(2026, 12, 3, 18),
            event_time_end=_utc(2026, 12, 3, 18),
            time_precision=TimePrecision.DAY,
            source_id="podcast_dir",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"episode": 4, "title": "第四期播客"},
            evidence_refs=[EvidenceRef(blob_id=blob_audio, locator={"type": "timecode", "start_sec": 760})],
            text_summary="第四期播客发布",
        ),
        EventRecord(
            event_id="ev_chat_private",
            archive_version=1,
            domain="diary",
            event_type="chat_raw",
            event_time_start=_utc(2026, 12, 1, 22),
            event_time_end=_utc(2026, 12, 1, 22),
            time_precision=TimePrecision.MINUTE,
            source_id="muse_export",
            privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
            payload={"raw_text": "私人聊天原文，绝不离机"},
            text_summary="L0 私人聊天原文",
        ),
    ]
    vault.commit_batch(
        v1_events,
        coverage_windows=[
            CoverageWindow(
                source_id="opengym",
                domain="workout",
                start=_utc(2026, 11, 25),
                end=_utc(2026, 12, 3, 23),
            ),
            CoverageWindow(
                source_id="podcast_dir",
                domain="podcast",
                start=_utc(2026, 11, 25),
                end=_utc(2026, 12, 3, 23),
            ),
        ],
    )

    # v2: Late-arriving backfill of Dec 1 pull workout (4650 kg)
    blob_backfill = vault.put_blob(b'{"source": "opengym", "pull": 4650}', suffix=".json")
    v2_events = [
        EventRecord(
            event_id="ev_pull_1201",
            archive_version=2,
            domain="workout",
            event_type="workout_session",
            event_time_start=_utc(2026, 12, 1, 19),
            event_time_end=_utc(2026, 12, 1, 20),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"split": "pull", "volume_kg": 4650.0},
            evidence_refs=[EvidenceRef(blob_id=blob_backfill)],
            text_summary="12月1日补录拉日训练 4650 kg",
        ),
    ]
    vault.commit_batch(v2_events)
    return blob_workout, blob_audio


def test_vault_content_addressed_dedup(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    b1 = vault.put_blob(b"same-content", suffix=".txt")
    b2 = vault.put_blob(b"same-content", suffix=".txt")
    assert b1 == b2
    assert b1.startswith("sha256:")


def test_mid_import_crash_recovery_and_zero_dirty_reads(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    _seed_v1_and_v2(vault)

    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        # Commit v1 first by simulating a crash before v2's first event
        # Wait: let's sync v1 cleanly on a fresh vault with only v1, then add v2 and crash mid-v2
        vault2 = VaultStore(tmp_path / "vault2")
        b = vault2.put_blob(b"v1-data", suffix=".json")
        vault2.commit_batch(
            [
                EventRecord(
                    event_id="ev_1",
                    archive_version=1,
                    domain="workout",
                    event_type="workout_session",
                    event_time_start=_utc(2026, 11, 25, 10),
                    event_time_end=_utc(2026, 11, 25, 11),
                    source_id="opengym",
                    payload={"split": "pull", "volume_kg": 4000.0},
                    evidence_refs=[EvidenceRef(blob_id=b)],
                )
            ]
        )
        assert index.sync_from_vault(vault2) == 1

        # Add v2 with 2 events and inject crash after 1st event
        vault2.commit_batch(
            [
                EventRecord(
                    event_id="ev_2",
                    archive_version=2,
                    domain="workout",
                    event_type="workout_session",
                    event_time_start=_utc(2026, 12, 1, 10),
                    event_time_end=_utc(2026, 12, 1, 11),
                    source_id="opengym",
                    payload={"split": "pull", "volume_kg": 4500.0},
                ),
                EventRecord(
                    event_id="ev_3",
                    archive_version=2,
                    domain="workout",
                    event_type="body_weight",
                    event_time_start=_utc(2026, 12, 2, 8),
                    event_time_end=_utc(2026, 12, 2, 8),
                    source_id="opengym",
                    payload={"weight_kg": 65.8},
                ),
            ]
        )

        with pytest.raises(SimulatedCrashError):
            index.sync_from_vault(vault2, fail_after_events=1)

        # Active pointer MUST remain on v1; partial v2 rows MUST NOT leak into queries
        assert index.get_active_version() == 1
        visible_after_crash = index.query_events(_utc(2026, 11, 1), _utc(2026, 12, 31))
        assert [e.event_id for e in visible_after_crash] == ["ev_1"]

        # Restart sync cleanly recovers v2 with zero duplicates
        assert index.sync_from_vault(vault2) == 2
        assert index.get_active_version() == 2
        visible_after_recovery = index.query_events(_utc(2026, 11, 1), _utc(2026, 12, 31))
        assert [e.event_id for e in visible_after_recovery] == ["ev_1", "ev_2", "ev_3"]
    finally:
        index.close()


def test_versioned_review_diff_rebuild_and_privacy(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    _seed_v1_and_v2(vault)

    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        assert index.sync_from_vault(vault) == 2

        # Privacy boundary: L1 cloud caller MUST NOT see L0 private chat
        l0_events = index.query_events(
            _utc(2026, 11, 25), _utc(2026, 12, 3, 23), max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY
        )
        l1_events = index.query_events(
            _utc(2026, 11, 25), _utc(2026, 12, 3, 23), max_privacy_level=PrivacyLevel.L1_CONTROLLED
        )
        assert "ev_chat_private" in {e.event_id for e in l0_events}
        assert "ev_chat_private" not in {e.event_id for e in l1_events}

        mm = ModelManager(max_ram_mb=3072)
        mm.register(
            ModelSpec(
                model_id="rule_only",
                backend="rule_only",
                estimated_ram_mb=0,
                loader=lambda: RuleOnlyProvider("rule_only"),
            )
        )
        executor = DAGExecutor(build_default_registry(), NodeCache())
        ctx = {"index": index, "model_manager": mm}

        wf_v1 = build_review_workflow(
            question="11月25到12月3日拉日训练量和体重怎么变？",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast", "diary"],
            archive_version=1,
            model_id="rule_only",
        )
        wf_v2 = build_review_workflow(
            question="11月25到12月3日拉日训练量和体重怎么变？",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast", "diary"],
            archive_version=2,
            model_id="rule_only",
        )

        res_v1 = executor.run(wf_v1, ctx).outputs["guard"]
        res_v2 = executor.run(wf_v2, ctx).outputs["guard"]

        # In v1: only 1 pull workout & 1 weight -> both insufficient_data; diary has coverage gap
        v1_claims = {c.claim_id: c for c in res_v1.claims}
        assert v1_claims["workout_pull_volume"].status == "insufficient_data"
        assert v1_claims["body_weight_trend"].status == "insufficient_data"
        assert any("diary" in g for g in res_v1.coverage_gaps)
        assert res_v1.citation_guard_passed is True

        # In v2: backfilled Dec 1 pull workout flips workout_pull_volume -> supported (+450 kg)
        v2_claims = {c.claim_id: c for c in res_v2.claims}
        assert v2_claims["workout_pull_volume"].status == "supported"
        assert v2_claims["workout_pull_volume"].numeric_value == pytest.approx(450.0)
        assert v2_claims["body_weight_trend"].status == "insufficient_data"

        # Evidence-level Diff between v1 and v2 pinpoints ev_pull_1201
        diff = diff_reviews(res_v1, res_v2)
        assert diff.added_evidence_event_ids == ["ev_pull_1201"]
        assert len(diff.changed_claims) == 1
        assert diff.changed_claims[0]["claim_id"] == "workout_pull_volume"
        assert diff.changed_claims[0]["before_status"] == "insufficient_data"
        assert diff.changed_claims[0]["after_status"] == "supported"

        # Full empty-index rebuild determinism check
        assert index.rebuild_from_vault(vault) == 2
        fresh_executor = DAGExecutor(build_default_registry(), NodeCache())
        rebuilt_v1 = fresh_executor.run(wf_v1, ctx).outputs["guard"]
        rebuilt_v2 = fresh_executor.run(wf_v2, ctx).outputs["guard"]
        assert rebuilt_v1.model_dump() == res_v1.model_dump()
        assert rebuilt_v2.model_dump() == res_v2.model_dump()
    finally:
        index.close()


def test_comfyui_dag_node_cache_and_model_manager_eviction(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    _seed_v1_and_v2(vault)
    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        index.sync_from_vault(vault)

        unloaded: list[str] = []
        mm = ModelManager(max_ram_mb=2500)
        mm.register(
            ModelSpec(
                model_id="local_fast_a",
                backend="rule_only",
                estimated_ram_mb=1800,
                loader=lambda: RuleOnlyProvider("local_fast_a"),
                unloader=lambda _: unloaded.append("local_fast_a"),
            )
        )
        mm.register(
            ModelSpec(
                model_id="local_fast_b",
                backend="rule_only",
                estimated_ram_mb=1800,
                loader=lambda: RuleOnlyProvider("local_fast_b"),
                unloader=lambda _: unloaded.append("local_fast_b"),
            )
        )

        cache = NodeCache()
        executor = DAGExecutor(build_default_registry(), cache)
        ctx = {"index": index, "model_manager": mm}

        wf_a = build_review_workflow(
            question="复盘训练",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast"],
            archive_version=2,
            model_id="local_fast_a",
        )
        trace_a = executor.run(wf_a, ctx)
        assert trace_a.cache_hits == []
        assert len(trace_a.executed_nodes) == 5

        # Switch ONLY downstream model_id -> upstream coverage/retrieval/metrics MUST hit cache!
        wf_b = build_review_workflow(
            question="复盘训练",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast"],
            archive_version=2,
            model_id="local_fast_b",
        )
        trace_b = executor.run(wf_b, ctx)
        assert set(trace_b.cache_hits) == {"coverage", "retrieval", "metrics"}
        assert set(trace_b.executed_nodes) == {"synthesis", "guard"}

        # ModelManager MUST have evicted local_fast_a to stay within 2500 MB RAM budget
        assert unloaded == ["local_fast_a"]
        assert mm.stats.loaded_ids == ["local_fast_b"]
        assert mm.current_ram_mb() == 1800
    finally:
        index.close()


def test_supersedes_revision_preserves_old_version(tmp_path: Path) -> None:
    vault = VaultStore(tmp_path / "vault")
    _seed_v1_and_v2(vault)

    # v3 corrects Nov 25 pull workout volume from 4200 -> 4300 via supersedes_event_id
    vault.commit_batch(
        [
            EventRecord(
                event_id="ev_pull_1125_rev1",
                archive_version=3,
                domain="workout",
                event_type="workout_session",
                event_time_start=_utc(2026, 11, 25, 19),
                event_time_end=_utc(2026, 11, 25, 20),
                source_id="opengym",
                supersedes_event_id="ev_pull_1125",
                payload={"split": "pull", "volume_kg": 4300.0},
            )
        ]
    )

    index = SQLiteReadIndex(tmp_path / "index.db")
    try:
        assert index.sync_from_vault(vault) == 3
        v2_pull = [
            e
            for e in index.query_events(_utc(2026, 11, 25), _utc(2026, 11, 26), archive_version=2)
            if e.event_type == "workout_session"
        ]
        v3_pull = [
            e
            for e in index.query_events(_utc(2026, 11, 25), _utc(2026, 11, 26), archive_version=3)
            if e.event_type == "workout_session"
        ]
        assert len(v2_pull) == 1 and v2_pull[0].payload["volume_kg"] == 4200.0
        assert len(v3_pull) == 1 and v3_pull[0].payload["volume_kg"] == 4300.0
    finally:
        index.close()


@pytest.mark.parametrize("gpu", [False, True])
def test_comfyui_style_local_gguf_discovery_and_unload(tmp_path: Path, monkeypatch, gpu) -> None:
    monkeypatch.setattr("continuum.inference.providers.python_gpu", lambda: gpu)
    models_dir = tmp_path / "models"
    llm_dir = models_dir / "llm"
    llm_dir.mkdir(parents=True)
    fake_gguf = llm_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"
    fake_gguf.write_bytes(b"GGUF-FAKE-WEIGHTS")

    closed_flag: list[bool] = []

    class _FakeLlama:
        def __init__(self, model_path: str, n_ctx: int, n_threads: int, n_gpu_layers: int, verbose: bool) -> None:
            assert model_path.endswith("qwen2.5-3b-instruct-q4_k_m.gguf")
            assert n_gpu_layers == (-1 if gpu else 0)

        def create_chat_completion(self, messages, temperature: float, max_tokens: int):
            return {"choices": [{"message": {"content": "拉日训练量提升 +450 kg [ev:ev_pull_1201]"}}]}

        def close(self) -> None:
            closed_flag.append(True)

    mm = ModelManager(max_ram_mb=3072)
    discovered = register_local_gguf_models(mm, models_dir, llama_cls=_FakeLlama)
    assert discovered == ["gguf:qwen2.5-3b-instruct-q4_k_m"]

    provider = mm.acquire("gguf:qwen2.5-3b-instruct-q4_k_m")
    out = provider.synthesize_narrative(
        question="复盘", claims=[], coverage_gaps=[], events=[]
    )
    assert "[ev:ev_pull_1201]" in out

    mm.unload("gguf:qwen2.5-3b-instruct-q4_k_m")
    assert closed_flag == [True]
    assert mm.stats.loaded_ids == []

