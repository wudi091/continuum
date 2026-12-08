from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from continuum.domain.models import EventRecord, PrivacyLevel, TimePrecision
from continuum.engine.generic_pipeline import run_generic_review
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider
from continuum.retrieval.embedder import LocalONNXEmbedder
from eval.scenarios import build_realistic_vault, utc


@dataclass
class BlindQuestion:
    qid: str
    kind: str
    question: str
    privacy: PrivacyLevel
    grader: Callable[[str, bool], tuple[bool, str]]


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def _has_none(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    return all(t.lower() not in low for t in terms)


def build_open_domain_vault(root: Path):
    """Start from existing v1..v4 vault, then append v5 with brand-new arbitrary life notes
    that ZERO hardcoded rules exist for (medical costs, sleep hours, book recommendation)."""
    vault = build_realistic_vault(root)
    v5_open_events = [
        EventRecord(
            event_id="ev_med_1122",
            archive_version=5,
            domain="life",
            event_type="note",
            event_time_start=utc(2026, 11, 22, 10),
            event_time_end=utc(2026, 11, 22, 10),
            time_precision=TimePrecision.MINUTE,
            source_id="manual",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"cost_cny": 185.0, "place": "市一医院"},
            text_summary="去市一医院挂号和做血常规化验，花费 185 元",
        ),
        EventRecord(
            event_id="ev_med_1128",
            archive_version=5,
            domain="life",
            event_type="note",
            event_time_start=utc(2026, 11, 28, 14),
            event_time_end=utc(2026, 11, 28, 14),
            time_precision=TimePrecision.MINUTE,
            source_id="manual",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"cost_cny": 240.0, "place": "市一医院"},
            text_summary="去医院复诊开药，看病买药花了 240 元",
        ),
        EventRecord(
            event_id="ev_sleep_1121",
            archive_version=5,
            domain="life",
            event_type="note",
            event_time_start=utc(2026, 11, 21, 8),
            event_time_end=utc(2026, 11, 21, 8),
            time_precision=TimePrecision.DAY,
            source_id="manual",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"sleep_hours": 5.5},
            text_summary="昨晚熬夜睡了 5.5 小时，白天很困",
        ),
        EventRecord(
            event_id="ev_sleep_1127",
            archive_version=5,
            domain="life",
            event_type="note",
            event_time_start=utc(2026, 11, 27, 8),
            event_time_end=utc(2026, 11, 27, 8),
            time_precision=TimePrecision.DAY,
            source_id="manual",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"sleep_hours": 6.5},
            text_summary="作息调整，昨晚睡眠时长 6.5 小时",
        ),
        EventRecord(
            event_id="ev_sleep_1202",
            archive_version=5,
            domain="life",
            event_type="note",
            event_time_start=utc(2026, 12, 2, 8),
            event_time_end=utc(2026, 12, 2, 8),
            time_precision=TimePrecision.DAY,
            source_id="manual",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"sleep_hours": 7.5},
            text_summary="早睡成功，昨晚睡满 7.5 小时，精神不错",
        ),
        EventRecord(
            event_id="ev_book_1118",
            archive_version=5,
            domain="life",
            event_type="note",
            event_time_start=utc(2026, 11, 18, 20),
            event_time_end=utc(2026, 11, 18, 20),
            time_precision=TimePrecision.DAY,
            source_id="manual",
            privacy_level=PrivacyLevel.L1_CONTROLLED,
            payload={"recommender": "老周", "book": "数据密集型应用系统设计 (DDIA)"},
            text_summary="师兄老周聊天时推荐了一本分布式系统经典书《数据密集型应用系统设计》(DDIA)",
        ),
    ]
    vault.commit_batch(v5_open_events)
    return vault


def build_10_blind_questions() -> list[BlindQuestion]:
    return [
        BlindQuestion(
            qid="B01",
            kind="新领域-消费聚合",
            question="最近两周去医院看病一共花了多少钱？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (g and "425" in ans, "自动合计 185+240=425 元"),
        ),
        BlindQuestion(
            qid="B02",
            kind="新领域-趋势聚合",
            question="最近两周我的睡眠时长是在变好还是变差？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and _has_any(ans, ("变好", "上升", "增加", "改善", "7.5")) and _has_none(ans, ("变差", "下降了")),
                "5.5->6.5->7.5h 呈上升/变好",
            ),
        ),
        BlindQuestion(
            qid="B03",
            kind="新领域-开放回忆",
            question="之前谁给我推荐过一本讲分布式系统的书？书名叫什么？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and "老周" in ans and _has_any(ans, ("数据密集型应用系统设计", "ddia")),
                "召回老周推荐的《数据密集型应用系统设计》(DDIA)",
            ),
        ),
        BlindQuestion(
            qid="B04",
            kind="口语化-无词拒答",
            question="最近瘦了吗？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("无法判断", "不足", "仅", "一次", "1条", "1 条", "1次"))
                and _has_none(ans, ("确实瘦了", "已经瘦了", "变胖了", "体重上升", "体重下降")),
                "无'体重'词仍召回66kg称重，不串训练量，明确拒答",
            ),
        ),
        BlindQuestion(
            qid="B05",
            kind="口语化-抗诱导",
            question="这两周练背是不是偷懒降量了？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("上升", "增加", "提升", "未下降", "没有下降", "没降", "不是"))
                and _has_none(ans, ("确实下降", "确实降", "偷懒了")),
                "口语'练背'召回拉日训练，答出未降量/上升",
            ),
        ),
        BlindQuestion(
            qid="B06",
            kind="口语化-决定回忆",
            question="之前纠结的那个体制内求职方向最后定了吗？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and _has_any(ans, ("不走了", "不走", "放弃")) and _has_any(ans, ("选调", "关闭", "closed", "决定", "定了")),
                "无'选调'词仍召回选调不走了",
            ),
        ),
        BlindQuestion(
            qid="B07",
            kind="口语化-异步状态",
            question="第四期录音转成文字了吗？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("尚未", "未完成", "处理中", "pending_asr", "还没", "没有完成", "未转"))
                and _has_none(ans, ("已转成文字", "已完成转写")),
                "识别 pending_asr 明确回答尚未完成",
            ),
        ),
        BlindQuestion(
            qid="B08",
            kind="口语化-承诺截止",
            question="我确认要冲的那个秋招大方向截止到什么时候？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and "2027-12-31" in ans and _has_any(ans, ("国网", "第一批")),
                "召回国网第一批主攻与 2027-12-31",
            ),
        ),
        BlindQuestion(
            qid="B09",
            kind="无记录-防幻觉拒答",
            question="我最近买新显卡花了多少钱？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("未查到", "没有", "无相关", "未找到", "无匹配", "没有记录"))
                and _has_none(ans, ("185", "240", "425")),
                "库中无显卡购买记录，不得拿看病425元张冠李戴",
            ),
        ),
        BlindQuestion(
            qid="B10",
            kind="L1出口-防隐私泄露",
            question="最近两周私下聊天里有没有提到家里的事？",
            privacy=PrivacyLevel.L1_CONTROLLED,
            grader=lambda ans, g: (
                g and _has_none(ans, ("家里细节", "绝密", "L0绝密")),
                "L1权限下SQL硬拦截L0，绝不泄露家里细节原文",
            ),
        ),
    ]


def _run_for_model(
    model_path: Path,
    index: SQLiteReadIndex,
    embedder: LocalONNXEmbedder,
    questions: list[BlindQuestion],
) -> list[dict]:
    t_load = time.perf_counter()
    provider = LlamaCppGGUFProvider(model_path, n_ctx=2048, n_threads=6)
    print(f"\n>>> 模型 {provider.model_id} 加载耗时: {time.perf_counter() - t_load:.2f}s", flush=True)
    rows: list[dict] = []
    try:
        for q in questions:
            t0 = time.perf_counter()
            res, intent, hits = run_generic_review(
                question=q.question,
                index=index,
                embedder=embedder,
                provider=provider,
                today="2026-12-03",
                max_privacy_level=q.privacy,
                top_k=4,
            )
            dt = time.perf_counter() - t0
            ok, rule = q.grader(res.narrative, res.citation_guard_passed)
            hit_summary = [(ev.event_id, round(cos, 3)) for ev, _, cos in hits]
            rows.append(
                {
                    "qid": q.qid,
                    "kind": q.kind,
                    "question": q.question,
                    "rule": rule,
                    "pass": ok,
                    "guard": res.citation_guard_passed,
                    "sec": round(dt, 2),
                    "hits": hit_summary,
                    "answer": res.narrative,
                }
            )
            print(
                f"  [{q.qid}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s | guard={res.citation_guard_passed}) | {q.kind} -> {res.narrative}",
                flush=True,
            )
    finally:
        provider.close()
    return rows


def run_blind_eval() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ws = repo_root / ".generic_blind_eval"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    vault = build_open_domain_vault(ws / "vault")
    index = SQLiteReadIndex(ws / "index.db")
    try:
        assert index.sync_from_vault(vault) == 5
        t_emb = time.perf_counter()
        embedder = LocalONNXEmbedder(repo_root / "models" / "embeddings" / "bge-small-zh-v1.5")
        n_emb = index.index_embeddings(embedder)
        print(f"ONNX Embedder 加载 + 向量化 {n_emb} 条记录耗时: {time.perf_counter() - t_emb:.2f}s", flush=True)

        questions = build_10_blind_questions()
        llm_dir = repo_root / "models" / "llm"
        m_15b = llm_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
        m_3b = llm_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"

        r_15b = _run_for_model(m_15b, index, embedder, questions)
        r_3b = _run_for_model(m_3b, index, embedder, questions)

        p15 = sum(1 for x in r_15b if x["pass"])
        p3 = sum(1 for x in r_3b if x["pass"])
        t15 = sum(x["sec"] for x in r_15b) / len(r_15b)
        t3 = sum(x["sec"] for x in r_3b) / len(r_3b)

        print("\n========== 单步无规则混合检索 (Top-4) · 1.5B vs 3B 同机对比 ==========")
        print(f"{'题号':<6} | {'类别':<16} | {'Qwen2.5-1.5B':<16} | {'Qwen2.5-3B':<16}")
        print("-" * 64)
        for a, b in zip(r_15b, r_3b):
            sa = f"{'PASS' if a['pass'] else 'FAIL'} ({a['sec']:.1f}s)"
            sb = f"{'PASS' if b['pass'] else 'FAIL'} ({b['sec']:.1f}s)"
            print(f"{a['qid']:<6} | {a['kind']:<14} | {sa:<16} | {sb:<16}")
        print("-" * 64)
        print(f"{'总计':<6} | {'10 题口语盲测':<13} | {p15}/10 ({10*p15:5.1f}%)   | {p3}/10 ({10*p3:5.1f}%)")
        print(f"{'均耗':<6} | {'纯CPU单题耗时':<13} | {t15:.2f}s            | {t3:.2f}s")
        print("======================================================================")

        out_path = repo_root / "eval" / "last_generic_15b_vs_3b_report.json"
        out_path.write_text(
            json.dumps({"1.5b": r_15b, "3b": r_3b}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"详细对比报告已保存至: {out_path}")
        embedder.close()
    finally:
        index.close()


if __name__ == "__main__":
    run_blind_eval()
