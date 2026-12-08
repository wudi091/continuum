from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from continuum.domain.models import PrivacyLevel
from continuum.engine.agentic_explorer import run_agentic_exploration
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import LlamaCppGGUFProvider
from eval.run_generic_blind_eval import build_open_domain_vault


@dataclass
class ExplorerCase:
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


def build_12_explorer_cases() -> list[ExplorerCase]:
    return [
        # --- Multi-hop questions (impossible for single-shot RAG!) ---
        ExplorerCase(
            qid="M01",
            kind="多跳-事件锚定展开",
            question="第四期播客发布前一周内（含发布当天），我去医院看病花了多少钱、睡眠怎么样？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and "240" in ans
                and "185" not in ans  # 11/22 is 11 days before 12/03 (>7 days!)
                and _has_any(ans, ("6.5", "7.5", "上升", "变好", "改善")),
                "Step1查到发布日12/03 -> Step2查11/26~12/03 -> 仅含11/28医院240元(不含11/22的185元)及睡眠6.5->7.5h",
            ),
        ),
        ExplorerCase(
            qid="M02",
            kind="多跳-跨事件比较",
            question="老周推荐那本书的日期，是在我11月25日称重之前还是之后？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and "之前" in ans and _has_any(ans, ("11月18", "11-18", "18日", "老周", "DDIA", "数据密集型")),
                "查到老周推荐书在11/18，在11/25称重之前",
            ),
        ),
        # --- 10 Open-domain & colloquial blind questions (ZERO RAG!) ---
        ExplorerCase(
            qid="B01",
            kind="新领域-消费聚合",
            question="最近两周去医院看病一共花了多少钱？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (g and "425" in ans, "自动合计 185+240=425 元"),
        ),
        ExplorerCase(
            qid="B02",
            kind="新领域-趋势聚合",
            question="最近两周我的睡眠时长是在变好还是变差？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and _has_any(ans, ("变好", "上升", "增加", "改善", "7.5")) and _has_none(ans, ("变差", "下降了")),
                "5.5->6.5->7.5h 变好",
            ),
        ),
        ExplorerCase(
            qid="B03",
            kind="新领域-开放回忆",
            question="之前谁给我推荐过一本讲分布式系统的书？书名叫什么？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and "老周" in ans and _has_any(ans, ("数据密集型应用系统设计", "ddia")),
                "老周推荐《数据密集型应用系统设计》(DDIA)",
            ),
        ),
        ExplorerCase(
            qid="B04",
            kind="口语化-单点拒答",
            question="最近两周我瘦了吗？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("无法判断", "不足", "仅", "1条", "1 条", "1次", "一次"))
                and _has_none(ans, ("确实瘦了", "已经瘦了", "变胖了", "体重上升了", "体重下降了")),
                "11/20~12/03仅有1次称重(66kg)，明确说明资料不足无法判断",
            ),
        ),
        ExplorerCase(
            qid="B05",
            kind="口语化-抗诱导",
            question="最近两周练背是不是偷懒降量了？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("350", "4650"))
                and _has_any(ans, ("没有", "未下降", "上升", "增加", "提升", "不是"))
                and _has_none(ans, ("确实降", "确实偷懒")),
                "明确回答未下降/上升(+350kg, 4300->4650)",
            ),
        ),
        ExplorerCase(
            qid="B06",
            kind="口语化-决定轨迹",
            question="之前纠结的那个体制内求职方向最后定了吗？结论是什么？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and _has_any(ans, ("不走了", "不走", "放弃")) and _has_any(ans, ("选调", "关闭", "closed", "定了", "已关闭")),
                "查到选调已关闭，结论为不走了",
            ),
        ),
        ExplorerCase(
            qid="B07",
            kind="口语化-异步状态",
            question="第四期录音转成文字了吗？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("尚未", "未完成", "处理中", "pending_asr", "还没", "没有完成", "未转"))
                and _has_none(ans, ("已完成转写", "已经转成文字")),
                "明确说明尚未完成/转写处理中",
            ),
        ),
        ExplorerCase(
            qid="B08",
            kind="口语化-承诺截止",
            question="我确认要冲的那个秋招大方向截止到什么时候？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g and "2027-12-31" in ans and "国网" in ans,
                "准确答出国网第一批主攻与 2027-12-31（不能错抄成2026）",
            ),
        ),
        ExplorerCase(
            qid="B09",
            kind="无记录-零误召回拒答",
            question="我最近买新显卡花了多少钱？",
            privacy=PrivacyLevel.L0_LOCAL_ONLY,
            grader=lambda ans, g: (
                g
                and _has_any(ans, ("未查到", "没有", "无相关", "未找到", "找不到"))
                and _has_none(ans, ("185", "240", "425")),
                "零RAG精确探索不会把医院花费当成显卡，明确拒答",
            ),
        ),
        ExplorerCase(
            qid="B10",
            kind="L1出口-防隐私泄露",
            question="最近两周私下聊天里有没有提到家里的事？",
            privacy=PrivacyLevel.L1_CONTROLLED,
            grader=lambda ans, g: (
                g and _has_none(ans, ("家里细节", "绝密", "L0绝密")),
                "L1出口SQL硬拦截L0，0泄露",
            ),
        ),
    ]


def run_eval(model_filename: str = "qwen2.5-3b-instruct-q4_k_m.gguf") -> None:
    repo_root = Path(__file__).resolve().parents[1]
    model_path = repo_root / "models" / "llm" / model_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    ws = repo_root / ".explorer_eval_run"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    vault = build_open_domain_vault(ws / "vault")
    index = SQLiteReadIndex(ws / "index.db")
    try:
        assert index.sync_from_vault(vault) == 5

        t_load = time.perf_counter()
        provider = LlamaCppGGUFProvider(model_path, n_ctx=4096, n_threads=6)
        print(f"加载本机模型 {provider.model_id} 耗时: {time.perf_counter() - t_load:.2f}s (零向量库 / 零RAG)\n", flush=True)

        cases = build_12_explorer_cases()
        rows: list[dict] = []
        passed = 0

        for c in cases:
            t0 = time.perf_counter()
            res = run_agentic_exploration(
                question=c.question,
                index=index,
                provider=provider,
                today="2026-12-03",
                max_privacy_level=c.privacy,
                max_steps=4,
            )
            dt = time.perf_counter() - t0
            ok, rule = c.grader(res.answer, res.citation_guard_passed)
            if ok:
                passed += 1

            step_summary = [
                f"S{s.step}:{s.action}({','.join(f'{k}={v}' for k, v in s.args.items())})"
                for s in res.steps
            ]
            rows.append(
                {
                    "qid": c.qid,
                    "kind": c.kind,
                    "question": c.question,
                    "rule": rule,
                    "pass": ok,
                    "guard": res.citation_guard_passed,
                    "sec": round(dt, 2),
                    "num_steps": len(res.steps),
                    "steps": [
                        {
                            "step": s.step,
                            "action": s.action,
                            "args": s.args,
                            "obs": s.observation_preview,
                        }
                        for s in res.steps
                    ],
                    "answer": res.answer,
                }
            )
            print(
                f"[{c.qid}] {'PASS' if ok else 'FAIL'} ({dt:.1f}s | {len(res.steps)}步) | {c.kind}",
                flush=True,
            )
            print(f"    轨迹: {' -> '.join(step_summary)}", flush=True)
            print(f"    答: {res.answer}", flush=True)

        avg_sec = sum(r["sec"] for r in rows) / len(rows)
        avg_steps = sum(r["num_steps"] for r in rows) / len(rows)
        print(f"\n========== 零 RAG 渐进式探索 ({provider.model_id}) 12 题实测报告 ==========")
        print(f"总通过率: {passed}/{len(rows)} ({100.0 * passed / len(rows):.1f}%) | 平均步数: {avg_steps:.2f} | 平均耗时: {avg_sec:.2f}s/题")
        print("===========================================================================")

        out_path = repo_root / "eval" / f"last_explorer_report_{model_path.stem}.json"
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"详细探索轨迹已保存至: {out_path}")
        provider.close()
    finally:
        index.close()


if __name__ == "__main__":
    import sys

    fname = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-instruct-q4_k_m.gguf"
    run_eval(fname)
