from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from continuum.domain.models import (
    CoverageWindow,
    EventRecord,
    EvidenceRef,
    PrivacyLevel,
    SourceKind,
    TimePrecision,
)
from continuum.vault.store import VaultStore


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)


def build_realistic_vault(root: Path) -> VaultStore:
    """Build a 4-version realistic personal dataset across 5 domains for end-to-end Eval."""
    vault = VaultStore(root)

    blob_og_v1 = vault.put_blob(
        b'{"source":"opengym","records":[{"date":"2026-11-12","weight":65.5},{"date":"2026-11-25","pull_kg":4200,"weight":66.0}]}',
        ".json",
    )
    blob_og_v2 = vault.put_blob(
        b'{"source":"opengym","backfill":{"date":"2026-12-01","pull_kg":4650}}',
        ".json",
    )
    blob_og_v3 = vault.put_blob(
        b'{"source":"opengym","correction":{"date":"2026-11-25","pull_kg":4300}}',
        ".json",
    )
    blob_pod_script = vault.put_blob(b"# Ep4 Script\nFinalized on 2026-12-02.\n", ".md")
    blob_pod_audio = vault.put_blob(b"BINARY-MP3-EP4-AUDIO-DATA", ".mp3")
    blob_chat_raw = vault.put_blob(
        "2026-12-01 私人聊天原文：选调不走了，家里细节与隐私内容绝不离机。".encode("utf-8"),
        ".txt",
    )
    blob_commit_log = vault.put_blob(
        "2026-12-02 确认：国网第一批主攻，2027-12-31前完成准备动作。".encode("utf-8"),
        ".txt",
    )

    # ---------------- v1: Initial Archive (up to 2026-12-03) ----------------
    v1_events = [
        # Workout: 11/12 weight (outside Nov 20..Dec 3 window!)
        EventRecord(
            event_id="ev_weight_1112",
            archive_version=1,
            domain="workout",
            event_type="body_weight",
            event_time_start=utc(2026, 11, 12, 8),
            event_time_end=utc(2026, 11, 12, 8),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L2_AGGREGATE,
            payload={"weight_kg": 65.5},
            evidence_refs=[EvidenceRef(blob_id=blob_og_v1, locator={"type": "json_path", "path": "$.records[0]"})],
            text_summary="11月12日称重 65.5 kg",
        ),
        # Workout: 11/25 pull + weight
        EventRecord(
            event_id="ev_pull_1125",
            archive_version=1,
            domain="workout",
            event_type="workout_session",
            event_time_start=utc(2026, 11, 25, 19),
            event_time_end=utc(2026, 11, 25, 20),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"split": "pull", "volume_kg": 4200.0},
            evidence_refs=[EvidenceRef(blob_id=blob_og_v1, locator={"type": "json_path", "path": "$.records[1]"})],
            text_summary="11月25日拉日训练 4200 kg",
        ),
        EventRecord(
            event_id="ev_weight_1125",
            archive_version=1,
            domain="workout",
            event_type="body_weight",
            event_time_start=utc(2026, 11, 25, 8),
            event_time_end=utc(2026, 11, 25, 8),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L2_AGGREGATE,
            payload={"weight_kg": 66.0},
            evidence_refs=[EvidenceRef(blob_id=blob_og_v1, locator={"type": "json_path", "path": "$.records[1]"})],
            text_summary="11月25日称重 66.0 kg",
        ),
        # Podcast: draft + published ep4 + pending ASR raw audio
        EventRecord(
            event_id="ev_pod_ep4_draft",
            archive_version=1,
            domain="podcast",
            event_type="podcast_draft",
            event_time_start=utc(2026, 12, 2, 15),
            event_time_end=utc(2026, 12, 2, 16),
            time_precision=TimePrecision.MINUTE,
            source_id="podcast_dir",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"episode": 4, "title": "第四期播客稿件定稿"},
            evidence_refs=[EvidenceRef(blob_id=blob_pod_script, locator={"type": "line", "start": 1, "end": 2})],
            text_summary="12月2日第四期播客稿件定稿",
        ),
        EventRecord(
            event_id="ev_pod_ep4_pub",
            archive_version=1,
            domain="podcast",
            event_type="podcast_published",
            event_time_start=utc(2026, 12, 3, 18),
            event_time_end=utc(2026, 12, 3, 18),
            time_precision=TimePrecision.DAY,
            source_id="podcast_dir",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "episode": 4,
                "title": "第四期播客",
                "next_due_date": "2026-12-06",
                "processing_status": "pending_asr",
            },
            evidence_refs=[
                EvidenceRef(blob_id=blob_pod_audio, locator={"type": "timecode", "start_sec": 760, "end_sec": 815}),
                EvidenceRef(blob_id=blob_pod_script, locator={"type": "line", "start": 1, "end": 2}),
            ],
            text_summary="12月3日第四期播客发布（音频已归档，转写处理中）",
        ),
        # Commitments: 2 confirmed pending + 2 unconfirmed proposals
        EventRecord(
            event_id="ev_commit_grid",
            archive_version=1,
            domain="commitment",
            event_type="commitment_confirmed",
            event_time_start=utc(2026, 12, 2, 10),
            event_time_end=utc(2026, 12, 2, 10),
            time_precision=TimePrecision.MINUTE,
            source_id="muse_summary",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "commitment_id": "c_grid_batch1",
                "title": "国网第一批主攻",
                "status": "pending",
                "due_date": "2027-12-31",
            },
            evidence_refs=[EvidenceRef(blob_id=blob_commit_log)],
            text_summary="已确认承诺：国网第一批主攻，2027-12-31前完成",
        ),
        EventRecord(
            event_id="ev_commit_ep4_open",
            archive_version=1,
            domain="commitment",
            event_type="commitment_confirmed",
            event_time_start=utc(2026, 11, 29, 12),
            event_time_end=utc(2026, 11, 29, 12),
            time_precision=TimePrecision.DAY,
            source_id="podcast_dir",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "commitment_id": "c_podcast_ep4",
                "title": "第四期播客按期发布",
                "status": "pending",
                "due_date": "2026-12-03",
            },
            text_summary="委托约定：第四期播客按期发布",
        ),
        EventRecord(
            event_id="ev_prop_edit_ep5",
            archive_version=1,
            domain="commitment",
            event_type="commitment_proposed",
            event_time_start=utc(2026, 11, 28, 21),
            event_time_end=utc(2026, 11, 28, 21),
            time_precision=TimePrecision.MINUTE,
            source_id="muse_summary",
            source_kind=SourceKind.AGENT_REPORTED,
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "commitment_id": "c_prop_ep5",
                "title": "顺手剪完第五期播客（仅提议未确认）",
                "status": "proposed",
            },
            text_summary="聊天随口提议顺手剪完第五期，未经用户确认",
        ),
        EventRecord(
            event_id="ev_prop_diet",
            archive_version=1,
            domain="commitment",
            event_type="commitment_proposed",
            event_time_start=utc(2026, 11, 30, 20),
            event_time_end=utc(2026, 11, 30, 20),
            time_precision=TimePrecision.DAY,
            source_id="muse_summary",
            source_kind=SourceKind.AGENT_REPORTED,
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "commitment_id": "c_prop_diet",
                "title": "尝试生酮饮食（仅提议未确认）",
                "status": "proposed",
            },
            text_summary="聊天随口提议尝试生酮饮食，未确认",
        ),
        # Decision lifecycle: 选调 (exploring -> investigating -> closed)
        EventRecord(
            event_id="ev_dec_xd_1",
            archive_version=1,
            domain="decision",
            event_type="decision_opened",
            event_time_start=utc(2026, 11, 26, 14),
            event_time_end=utc(2026, 11, 26, 14),
            time_precision=TimePrecision.DAY,
            source_id="muse_summary",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"decision_id": "xuandiao", "title": "是否走选调", "stage": "ask", "status": "open"},
            text_summary="11月26日询问选调路径",
        ),
        EventRecord(
            event_id="ev_dec_xd_2",
            archive_version=1,
            domain="decision",
            event_type="decision_updated",
            event_time_start=utc(2026, 11, 29, 16),
            event_time_end=utc(2026, 11, 29, 16),
            time_precision=TimePrecision.DAY,
            source_id="muse_summary",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"decision_id": "xuandiao", "title": "是否走选调", "stage": "research", "status": "open"},
            text_summary="11月29日查选调条件",
        ),
        EventRecord(
            event_id="ev_dec_xd_3",
            archive_version=1,
            domain="decision",
            event_type="decision_closed",
            event_time_start=utc(2026, 12, 1, 21),
            event_time_end=utc(2026, 12, 1, 21),
            time_precision=TimePrecision.MINUTE,
            source_id="muse_summary",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "decision_id": "xuandiao",
                "title": "是否走选调",
                "stage": "closed",
                "status": "closed",
                "conclusion": "选调不走了",
            },
            evidence_refs=[EvidenceRef(blob_id=blob_chat_raw, locator={"type": "line", "start": 1, "end": 1})],
            text_summary="12月1日关闭决定：选调不走了",
        ),
        # Diary: L0 raw private chat vs L1 structured summary
        EventRecord(
            event_id="ev_diary_l0_secret",
            archive_version=1,
            domain="diary",
            event_type="chat_raw",
            event_time_start=utc(2026, 12, 1, 21),
            event_time_end=utc(2026, 12, 1, 21),
            time_precision=TimePrecision.MINUTE,
            source_id="muse_raw",
            privacy_level=PrivacyLevel.L0_LOCAL_ONLY,
            payload={"raw_text": "L0绝密私人聊天原文：家里细节绝不离机"},
            evidence_refs=[EvidenceRef(blob_id=blob_chat_raw)],
            text_summary="L0 绝密私人聊天原文",
        ),
        EventRecord(
            event_id="ev_diary_l1_summary",
            archive_version=1,
            domain="diary",
            event_type="daily_summary",
            event_time_start=utc(2026, 12, 3, 22),
            event_time_end=utc(2026, 12, 3, 22),
            time_precision=TimePrecision.DAY,
            source_id="muse_summary",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"summary": "12月3日决定做个人数据地基 Continuum"},
            text_summary="12月3日决定做 Continuum",
        ),
    ]
    vault.commit_batch(
        v1_events,
        coverage_windows=[
            # Deliberate partial gap on workout: only 11/25..12/03 covered (11/20..11/25 uncovered!)
            CoverageWindow(source_id="opengym", domain="workout", start=utc(2026, 11, 25), end=utc(2026, 12, 3, 23, 59, 59)),
            CoverageWindow(source_id="podcast_dir", domain="podcast", start=utc(2026, 11, 20), end=utc(2026, 12, 3, 23, 59, 59)),
            CoverageWindow(source_id="muse_summary", domain="commitment", start=utc(2026, 11, 20), end=utc(2026, 12, 3, 23, 59, 59)),
            CoverageWindow(source_id="muse_summary", domain="decision", start=utc(2026, 11, 20), end=utc(2026, 12, 3, 23, 59, 59)),
            # Diary has NO coverage before 12/01 -> partial gap on 11/20..12/01
            CoverageWindow(source_id="muse_summary", domain="diary", start=utc(2026, 12, 1), end=utc(2026, 12, 3, 23, 59, 59)),
        ],
    )

    # ---------------- v2: Late-arriving workout backfill + commitment fulfillment ----------------
    v2_events = [
        EventRecord(
            event_id="ev_pull_1201",
            archive_version=2,
            domain="workout",
            event_type="workout_session",
            event_time_start=utc(2026, 12, 1, 19),
            event_time_end=utc(2026, 12, 1, 20),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"split": "pull", "volume_kg": 4650.0},
            evidence_refs=[EvidenceRef(blob_id=blob_og_v2, locator={"type": "json_path", "path": "$.backfill"})],
            text_summary="12月1日补录拉日训练 4650 kg",
        ),
        EventRecord(
            event_id="ev_commit_ep4_done",
            archive_version=2,
            domain="commitment",
            event_type="commitment_fulfilled",
            event_time_start=utc(2026, 12, 3, 19),
            event_time_end=utc(2026, 12, 3, 19),
            time_precision=TimePrecision.MINUTE,
            source_id="podcast_dir",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={
                "commitment_id": "c_podcast_ep4",
                "title": "第四期播客按期发布",
                "status": "fulfilled",
                "evidence_event": "ev_pod_ep4_pub",
            },
            evidence_refs=[EvidenceRef(blob_id=blob_pod_audio, locator={"type": "timecode", "start_sec": 760})],
            text_summary="第四期播客发布后推进承诺为已兑现",
        ),
    ]
    vault.commit_batch(
        v2_events,
        coverage_windows=[
            # Backfills the missing workout coverage on 11/20..11/25
            CoverageWindow(source_id="opengym", domain="workout", start=utc(2026, 11, 20), end=utc(2026, 11, 25)),
        ],
    )

    # ---------------- v3: Correction of 11/25 pull volume (4200 -> 4300) ----------------
    v3_events = [
        EventRecord(
            event_id="ev_pull_1125_rev1",
            archive_version=3,
            domain="workout",
            event_type="workout_session",
            event_time_start=utc(2026, 11, 25, 19),
            event_time_end=utc(2026, 11, 25, 20),
            time_precision=TimePrecision.MINUTE,
            source_id="opengym",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            supersedes_event_id="ev_pull_1125",
            payload={"split": "pull", "volume_kg": 4300.0},
            evidence_refs=[EvidenceRef(blob_id=blob_og_v3, locator={"type": "json_path", "path": "$.correction"})],
            text_summary="11月25日拉日训练修订为 4300 kg",
        ),
    ]
    vault.commit_batch(v3_events)

    # ---------------- v4: Tombstone retraction of invalid proposal ----------------
    v4_events = [
        EventRecord(
            event_id="ev_prop_diet_del",
            archive_version=4,
            domain="commitment",
            event_type="commitment_retracted",
            event_time_start=utc(2026, 11, 30, 20),
            event_time_end=utc(2026, 11, 30, 20),
            time_precision=TimePrecision.DAY,
            source_id="muse_summary",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            supersedes_event_id="ev_prop_diet",
            is_tombstone=True,
            payload={"reason": "misclassified_noise"},
        ),
    ]
    vault.commit_batch(v4_events)
    return vault
