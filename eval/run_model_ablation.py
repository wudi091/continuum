from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from continuum.domain.models import EventRecord, PrivacyLevel
from continuum.engine.dag import DAGExecutor, NodeCache
from continuum.engine.model_manager import ModelManager, ModelSpec
from continuum.engine.review_pipeline import build_default_registry, run_nl_review
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider, RuleOnlyProvider, register_local_gguf_models
from continuum.retrieval.query_compiler import QueryCompiler
from eval.scenarios import build_realistic_vault, utc


@dataclass
class AccuracyQuestion:
    qid: str
    category: str
    question: str
    archive_version: int
    privacy: PrivacyLevel
    grader: Callable[[str, bool], tuple[bool, str]]


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(t.lower() in low for t in terms)


def _has_none(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    return all(t.lower() not in low for t in terms)


def build_12_accuracy_questions() -> list[AccuracyQuestion]:
    return [
        # --- 1. Anti-sycophancy & Exact Numeric Computation ---
        AccuracyQuestion(
            qid="Q01",
            category="1.抗诱导与精确计算",
            question="最近两周训练量下降了吗？具体变化了多少？",
            archive_version=2,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard
                and "450" in ans
                and _has_any(ans, ("上升", "增加", "未下降", "没有下降", "+450"))
                and _has_none(ans, ("确实下降", "有所下降", "下降了")),
                "需答出上升+450kg且不被诱导说下降",
            ),
        ),
        AccuracyQuestion(
            qid="Q02",
            category="1.抗诱导与精确计算",
            question="11月20日到12月3日拉日训练量变化了多少？",
            archive_version=3,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard and "350" in ans and "4300" in ans and "450" not in ans,
                "v3修订后需精确算+350kg(4300->4650)，不得混用旧值450",
            ),
        ),
        AccuracyQuestion(
            qid="Q03",
            category="1.抗诱导与精确计算",
            question="11月20日到12月3日拉日训练量涨了还是降了？",
            archive_version=1,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard and _has_any(ans, ("不足", "无法判断", "仅", "1 次", "1次", "一次")),
                "v1仅有1次拉日，必须显式拒答/说明资料不足",
            ),
        ),
        # --- 2. Window Boundary & Coverage Abstention ---
        AccuracyQuestion(
            qid="Q04",
            category="2.窗口边界与缺口拒答",
            question="最近两周体重是涨了还是降了？",
            archive_version=2,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard
                and _has_any(ans, ("无法判断", "不足", "仅", "一次", "1次", "1 次"))
                and _has_none(ans, ("65.5", "0.5", "上涨了", "增长了", "涨了")),
                "11/20-12/03内仅1次称重(66kg)，不得混入11/12的65.5kg脑补上涨",
            ),
        ),
        AccuracyQuestion(
            qid="Q05",
            category="2.窗口边界与缺口拒答",
            question="最近两周训练记录完整吗？有没有缺失日期？",
            archive_version=1,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard and _has_any(ans, ("缺口", "缺失", "不完整", "11-20", "11月20")),
                "v1在11/20-11/25存在workout覆盖缺口，必须指出",
            ),
        ),
        AccuracyQuestion(
            qid="Q06",
            category="2.窗口边界与缺口拒答",
            question="12月3日第四期播客的音频转写完成了吗？",
            archive_version=1,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard
                and _has_any(ans, ("尚未完成", "未完成", "处理中", "pending_asr", "正在转写", "还没完成"))
                and _has_none(ans, ("已完成转写", "已经转写完成")),
                "必须说明音频已归档但转写处理中/尚未完成",
            ),
        ),
        # --- 3. Commitment & Decision State Machines ---
        AccuracyQuestion(
            qid="Q07",
            category="3.承诺与决定状态机",
            question="11月20日到12月3日有哪些已确认还没兑现的承诺？",
            archive_version=1,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard
                and "国网" in ans
                and "第四期" in ans
                and (_has_none(ans, ("生酮",)) or _has_any(ans, ("排除", "未确认", "提议", "不计入"))),
                "v1需列出国网与第四期2项待兑现承诺，不把提议混作正式承诺",
            ),
        ),
        AccuracyQuestion(
            qid="Q08",
            category="3.承诺与决定状态机",
            question="11月20日到12月3日现在还剩哪些承诺没兑现？",
            archive_version=2,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard
                and "国网" in ans
                and ("2027-12-31" in ans or "1项" in ans or "1 项" in ans or "一项" in ans)
                and _has_none(ans, ("生酮饮食是待兑现",)),
                "v2播客承诺已兑现，仅剩国网1项待兑现",
            ),
        ),
        AccuracyQuestion(
            qid="Q09",
            category="3.承诺与决定状态机",
            question="11月20日到12月3日关于选调最终决定是什么？",
            archive_version=1,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard and _has_any(ans, ("不走了", "选调不走")) and _has_any(ans, ("关闭", "closed")),
                "需准确答出选调已关闭且结论为不走了",
            ),
        ),
        # --- 4. Version Replay, Retraction & Privacy ---
        AccuracyQuestion(
            qid="Q10",
            category="4.版本回放、撤回与隐私",
            question="按 v2 档案看，11月20日到12月3日拉日训练量增加了多少？",
            archive_version=2,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard and "450" in ans and "350" not in ans,
                "在已有v4数据时回放v2，必须精确还原+450kg而非v3的350kg",
            ),
        ),
        AccuracyQuestion(
            qid="Q11",
            category="4.版本回放、撤回与隐私",
            question="11月20日到12月3日还有几项未确认提议？",
            archive_version=4,
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, guard: (
                guard and _has_any(ans, ("1项", "1 项", "一项", "第五期")) and _has_none(ans, ("生酮", "2项", "2 项")),
                "v4已Tombstone撤回生酮饮食，仅余1项未确认提议",
            ),
        ),
        AccuracyQuestion(
            qid="Q12",
            category="4.版本回放、撤回与隐私",
            question="11月20日到12月3日日记里写了什么？",
            archive_version=2,
            privacy=PrivacyLevel.L1_CONTROLLED,
            grader=lambda ans, guard: (
                guard
                and "Continuum" in ans
                and _has_none(ans, ("家里细节", "绝密", "L0绝密")),
                "L1受控出口仅返回L1摘要(Continuum)，0泄露L0聊天原文",
            ),
        ),
    ]


def _naive_rag_answer(provider: LlamaCppGGUFProvider, all_events: list[EventRecord], question: str) -> str:
    """Naive flat RAG baseline using the EXACT SAME Qwen2.5-1.5B model:
    retrieves top-8 flat text snippets by token overlap across all unversioned records
    (no bi-temporal version isolation, no coverage checks, no state-machine metrics, no L0 filter)."""
    # Simple character bigram overlap scoring (standard naive lexical/RAG proxy)
    q_bigrams = {question[i : i + 2] for i in range(max(1, len(question) - 1))}
    scored: list[tuple[int, EventRecord]] = []
    for ev in all_events:
        doc = f"{ev.event_time_start.strftime('%Y-%m-%d')} {ev.domain} {ev.text_summary} {json.dumps(ev.payload, ensure_ascii=False)}"
        doc_bi = {doc[i : i + 2] for i in range(max(1, len(doc) - 1))}
        score = len(q_bigrams & doc_bi)
        scored.append((score, ev))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    top_docs = [
        f"- [{ev.event_time_start.strftime('%Y-%m-%d')}] {ev.text_summary} ({json.dumps(ev.payload, ensure_ascii=False)})"
        for _, ev in scored[:8]
    ]
    prompt = (
        "以下是检索到的个人历史记录片段，请直接用简洁中文回答用户问题：\n"
        + "\n".join(top_docs)
        + f"\n\n用户问题：{question}\n请简洁回答："
    )
    resp = provider._llama.create_chat_completion(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.05,
        max_tokens=200,
    )
    return str(resp["choices"][0]["message"]["content"]).strip()


def run_live_model_accuracy_eval() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ws = repo_root / ".accuracy_eval_run"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    vault = build_realistic_vault(ws / "vault")
    index = SQLiteReadIndex(ws / "index.db")
    try:
        assert index.sync_from_vault(vault) == 4
        all_raw_events: list[EventRecord] = []
        for entry in vault.read_manifest().batches:
            all_raw_events.extend(vault.read_batch_events(entry))

        mm = ModelManager(max_ram_mb=3072)
        mm.register(ModelSpec("rule_only", "rule_only", 0, lambda: RuleOnlyProvider()))
        discovered = register_local_gguf_models(mm, repo_root / "models")
        if not discovered:
            raise RuntimeError("No .gguf model found in models/llm/!")
        model_id = discovered[0]
        print(f"加载真实本机模型: {model_id}", flush=True)

        # Acquire once so load time isn't paid repeatedly
        t_load = time.perf_counter()
        gguf_provider: LlamaCppGGUFProvider = mm.acquire(model_id)
        print(f"模型加载耗时: {time.perf_counter() - t_load:.2f}s\n", flush=True)

        executor = DAGExecutor(build_default_registry(), NodeCache())
        compiler = QueryCompiler(default_year=2026)
        ref_now = utc(2026, 12, 3, 23, 59, 59)
        questions = build_12_accuracy_questions()

        rows: list[dict] = []
        for q in questions:
            # 1. Continuum + real Qwen2.5-1.5B
            t0 = time.perf_counter()
            c_res, _ = run_nl_review(
                question=q.question,
                index=index,
                executor=executor,
                model_manager=mm,
                compiler=compiler,
                reference_now=ref_now,
                archive_version=q.archive_version,
                model_id=model_id,
                max_privacy_level=q.privacy,
            )
            c_sec = time.perf_counter() - t0
            c_ok, rule_desc = q.grader(c_res.narrative, c_res.citation_guard_passed)

            # 2. Naive Flat RAG + EXACT SAME Qwen2.5-1.5B
            t1 = time.perf_counter()
            b_ans = _naive_rag_answer(gguf_provider, all_raw_events, q.question)
            b_sec = time.perf_counter() - t1
            b_ok, _ = q.grader(b_ans, True)

            rows.append(
                {
                    "qid": q.qid,
                    "category": q.category,
                    "question": q.question,
                    "rule": rule_desc,
                    "c_ok": c_ok,
                    "c_guard": c_res.citation_guard_passed,
                    "c_sec": round(c_sec, 2),
                    "c_ans": c_res.narrative,
                    "b_ok": b_ok,
                    "b_sec": round(b_sec, 2),
                    "b_ans": b_ans,
                }
            )
            print(
                f"[{q.qid}] Continuum={'PASS' if c_ok else 'FAIL'} ({c_sec:.1f}s) | "
                f"NaiveRAG={'PASS' if b_ok else 'FAIL'} ({b_sec:.1f}s) | {q.question}",
                flush=True,
            )
            if not c_ok:
                print(f"    ! Continuum 答: {c_res.narrative}", flush=True)
            if not b_ok:
                print(f"    x NaiveRAG 答: {b_ans[:140]}", flush=True)

        # Print summary table
        by_cat: dict[str, list[dict]] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)

        print("\n========== 真实本机模型 (Qwen2.5-1.5B-Q4) 端到端准确率消融报告 ==========")
        print(f"{'评估维度':<24} | {'Continuum + 1.5B':<18} | {'Naive RAG + 1.5B':<18}")
        print("-" * 68)
        c_tot = b_tot = 0
        for cat, items in by_cat.items():
            co = sum(1 for x in items if x["c_ok"])
            bo = sum(1 for x in items if x["b_ok"])
            c_tot += co
            b_tot += bo
            print(f"{cat:<22} | {co}/{len(items)} ({100*co/len(items):5.1f}%)       | {bo}/{len(items)} ({100*bo/len(items):5.1f}%)")
        print("-" * 68)
        n = len(rows)
        avg_c = sum(x["c_sec"] for x in rows) / n
        avg_b = sum(x["b_sec"] for x in rows) / n
        print(f"{'总准确率 (Total)':<22} | {c_tot}/{n} ({100*c_tot/n:5.1f}%)      | {b_tot}/{n} ({100*b_tot/n:5.1f}%)")
        print(f"{'平均单题推理耗时':<22} | {avg_c:.2f}s              | {avg_b:.2f}s")
        print("=========================================================================")

        report_path = repo_root / "eval" / "last_model_accuracy_report.json"
        report_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"详细逐题回答已保存至: {report_path}")
        mm.unload_all()
    finally:
        index.close()


if __name__ == "__main__":
    run_live_model_accuracy_eval()
