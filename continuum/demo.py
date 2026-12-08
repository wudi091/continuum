from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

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
from continuum.inference.providers import RuleOnlyProvider
from continuum.vault.store import VaultStore


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def run_demo(workspace: Path | None = None) -> None:
    root = workspace or (Path(__file__).resolve().parents[1] / ".demo_run")
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    vault = VaultStore(root / "vault")
    index = SQLiteReadIndex(root / "index.db")

    mm = ModelManager(max_ram_mb=2500)
    mm.register(
        ModelSpec(
            model_id="rule_only",
            backend="rule_only",
            estimated_ram_mb=0,
            loader=lambda: RuleOnlyProvider("rule_only"),
        )
    )
    mm.register(
        ModelSpec(
            model_id="local_fast_mock",
            backend="rule_only",
            estimated_ram_mb=1800,
            loader=lambda: RuleOnlyProvider("local_fast_mock"),
            unloader=lambda _: print("  [ModelManager] 已自动卸载模型: local_fast_mock (释放 1800 MB)"),
        )
    )
    mm.register(
        ModelSpec(
            model_id="local_alt_mock",
            backend="rule_only",
            estimated_ram_mb=1800,
            loader=lambda: RuleOnlyProvider("local_alt_mock"),
            unloader=lambda _: print("  [ModelManager] 已自动卸载模型: local_alt_mock (释放 1800 MB)"),
        )
    )

    executor = DAGExecutor(build_default_registry(), NodeCache())
    ctx = {"index": index, "model_manager": mm}

    try:
        print("=== 1. 提交 v1 档案（11/25 训练+称重, 12/03 播客）并建立索引 ===")
        b_workout = vault.put_blob(b'{"source": "opengym", "date": "2026-11-25", "pull_kg": 4200}', ".json")
        b_audio = vault.put_blob(b"podcast-ep4-audio-bytes", ".mp3")
        vault.commit_batch(
            [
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
                    evidence_refs=[EvidenceRef(blob_id=b_workout)],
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
                    evidence_refs=[EvidenceRef(blob_id=b_workout)],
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
                    evidence_refs=[EvidenceRef(blob_id=b_audio, locator={"type": "timecode", "start_sec": 760})],
                    text_summary="第四期播客发布",
                ),
            ],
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
        print(f"当前活跃版本: v{index.sync_from_vault(vault)}")

        wf_v1 = build_review_workflow(
            question="11月25到12月3日拉日训练量、体重和播客情况？",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast", "diary"],
            archive_version=1,
            model_id="rule_only",
        )
        trace_v1 = executor.run(wf_v1, ctx)
        res_v1 = trace_v1.outputs["guard"]
        print(f"[v1 DAG] 执行节点={trace_v1.executed_nodes}, 缓存命中={trace_v1.cache_hits}")
        print(res_v1.narrative)

        print("\n=== 2. 补录 v2（12/01 拉日 4650 kg）并注入导入崩溃测试 ===")
        b_backfill = vault.put_blob(b'{"source": "opengym", "date": "2026-12-01", "pull_kg": 4650}', ".json")
        vault.commit_batch(
            [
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
                    evidence_refs=[EvidenceRef(blob_id=b_backfill)],
                    text_summary="12月1日补录拉日训练 4650 kg",
                )
            ]
        )
        try:
            index.sync_from_vault(vault, fail_after_events=0)
        except SimulatedCrashError as exc:
            print(f"模拟崩溃触发: {exc}")
            print(f"崩溃后线上活跃版本仍为: v{index.get_active_version()} (零脏读)")

        print(f"重启恢复后活跃版本: v{index.sync_from_vault(vault)}")

        print("\n=== 3. 运行 v2 复盘并输出 v1 -> v2 证据级 Diff ===")
        wf_v2_a = build_review_workflow(
            question="11月25到12月3日拉日训练量、体重和播客情况？",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast", "diary"],
            archive_version=2,
            model_id="local_fast_mock",
        )
        trace_v2_a = executor.run(wf_v2_a, ctx)
        res_v2 = trace_v2_a.outputs["guard"]
        print(f"[v2 DAG 首次] 执行节点={trace_v2_a.executed_nodes}, 缓存命中={trace_v2_a.cache_hits}")
        print(res_v2.narrative)

        diff = diff_reviews(res_v1, res_v2)
        print("\n[v1 -> v2 证据级 Diff]")
        print(json.dumps(diff.model_dump(mode="json"), ensure_ascii=False, indent=2))

        print("\n=== 4. 切换下游模型（测试类 ComfyUI 节点缓存 + ModelManager 自动卸载）===")
        wf_v2_b = build_review_workflow(
            question="11月25到12月3日拉日训练量、体重和播客情况？",
            start=_utc(2026, 11, 25),
            end=_utc(2026, 12, 3, 23),
            domains=["workout", "podcast", "diary"],
            archive_version=2,
            model_id="local_alt_mock",
        )
        trace_v2_b = executor.run(wf_v2_b, ctx)
        print(f"[v2 DAG 换模型后] 执行节点={trace_v2_b.executed_nodes}, 缓存命中={trace_v2_b.cache_hits}")
        print(f"[ModelManager] 当前已加载模型={mm.stats.loaded_ids}, 估算内存={mm.current_ram_mb()} MB")

        print("\n=== 5. 清空索引全量重建一致性校验 ===")
        index.rebuild_from_vault(vault)
        rebuilt_v1 = DAGExecutor(build_default_registry(), NodeCache()).run(wf_v1, ctx).outputs["guard"]
        assert rebuilt_v1.model_dump() == res_v1.model_dump()
        print("全量重建后 v1 复盘结果与重建前 100% 一致！")
    finally:
        index.close()


if __name__ == "__main__":
    run_demo()
