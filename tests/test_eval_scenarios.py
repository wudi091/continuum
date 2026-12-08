from __future__ import annotations

from pathlib import Path

from eval.run_eval import print_eval_report, run_eval_suite


def test_end_to_end_15_golden_scenarios_all_pass(tmp_path: Path) -> None:
    results = run_eval_suite(tmp_path / "eval_ws")
    print_eval_report(results)
    assert len(results) == 15
    failed = [r for r in results if not r.continuum_pass]
    assert failed == [], f"Failed scenarios: {failed}"
    # Continuum must decisively outperform Naive RAG Baseline on bi-temporal/governance scenarios
    baseline_passed = sum(1 for r in results if r.baseline_pass)
    assert baseline_passed <= 3
