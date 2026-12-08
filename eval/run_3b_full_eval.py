from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from continuum.engine.generic_pipeline import run_generic_review
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider
from continuum.retrieval.embedder import LocalONNXEmbedder
from continuum.retrieval.reranker import LocalONNXReranker
from eval.run_generic_blind_eval import build_10_blind_questions, build_open_domain_vault


def run_3b_full_eval() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ws = repo_root / ".eval_3b_full"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    vault = build_open_domain_vault(ws / "vault")
    index = SQLiteReadIndex(ws / "index.db")
    try:
        assert index.sync_from_vault(vault) == 5

        t0 = time.perf_counter()
        provider = LlamaCppGGUFProvider(
            repo_root / "models" / "llm" / "qwen2.5-3b-instruct-q4_k_m.gguf",
            n_ctx=2048,
            n_threads=6,
        )
        print(f"加载 Qwen2.5-3B 耗时: {time.perf_counter() - t0:.2f}s", flush=True)

        # Stage A: Write-time semantic enrichment (done ONCE at ingest time, cached in SQLite)
        t_enr = time.perf_counter()
        n_enr = index.enrich_missing_events(provider)
        print(f"入库语义标签扩展 {n_enr} 条耗时: {time.perf_counter() - t_enr:.2f}s (仅入库一次)", flush=True)
        enr_map = index.get_enrichment_map()
        for sample_id in ("ev_weight_1125", "ev_dec_xd_3", "ev_commit_grid", "ev_med_1128", "ev_pull_1201"):
            if sample_id in enr_map:
                print(f"  [示例标签] {sample_id}: {enr_map[sample_id]}", flush=True)

        t_emb = time.perf_counter()
        embedder = LocalONNXEmbedder(repo_root / "models" / "embeddings" / "bge-small-zh-v1.5")
        reranker = LocalONNXReranker(repo_root / "models" / "reranker" / "bge-reranker-base")
        n_emb = index.index_embeddings(embedder)
        print(f"ONNX Embedder + Reranker 加载并向量化 {n_emb} 条耗时: {time.perf_counter() - t_emb:.2f}s\n", flush=True)

        questions = build_10_blind_questions()
        rows: list[dict] = []
        passed = 0

        for q in questions:
            qs = time.perf_counter()
            res, intent, hits = run_generic_review(
                question=q.question,
                index=index,
                embedder=embedder,
                provider=provider,
                reranker=reranker,
                today="2026-12-03",
                max_privacy_level=q.privacy,
                top_k=4,
            )
            dt = time.perf_counter() - qs
            ok, rule = q.grader(res.narrative, res.citation_guard_passed)
            if ok:
                passed += 1
            hit_info = [(ev.event_id, round(prob, 3)) for ev, prob, _ in hits]
            rows.append(
                {
                    "qid": q.qid,
                    "kind": q.kind,
                    "question": q.question,
                    "rule": rule,
                    "pass": ok,
                    "guard": res.citation_guard_passed,
                    "sec": round(dt, 2),
                    "reranked_hits": hit_info,
                    "answer": res.narrative,
                }
            )
            print(
                f"[{q.qid}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s | guard={res.citation_guard_passed}) | {q.kind} | rerank={hit_info}",
                flush=True,
            )
            print(f"    答: {res.narrative}", flush=True)

        avg_sec = sum(r["sec"] for r in rows) / len(rows)
        print("\n========== Continuum (入库语义扩展 + Cross-Encoder 精排 + Qwen2.5-3B) 10 题盲测 ==========")
        print(f"总通过率: {passed}/{len(rows)} ({100.0 * passed / len(rows):.1f}%) | 平均单题查询耗时: {avg_sec:.2f}s")
        print("=======================================================================================")

        out_path = repo_root / "eval" / "last_3b_rerank_report.json"
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已保存至: {out_path}")

        embedder.close()
        reranker.close()
        provider.close()
    finally:
        index.close()


if __name__ == "__main__":
    run_3b_full_eval()
