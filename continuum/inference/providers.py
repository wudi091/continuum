from __future__ import annotations

import gc
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from continuum.config import default_cpu_threads
from continuum.domain.models import EventRecord, ReviewClaim
from continuum.engine.model_manager import ModelManager, ModelSpec


class InferenceProvider(ABC):
    """Pluggable in-process local inference backend (zero external daemon required)."""

    model_id: str

    @abstractmethod
    def synthesize_narrative(
        self,
        *,
        question: str,
        claims: list[ReviewClaim],
        coverage_gaps: list[str],
        events: list[EventRecord],
    ) -> str:
        ...

    def close(self) -> None:
        """Release in-process model memory when evicted by ModelManager."""
        return None


class RuleOnlyProvider(InferenceProvider):
    """Zero-LLM deterministic provider (<50 ms, zero RAM overhead)."""

    def __init__(self, model_id: str = "rule_only") -> None:
        self.model_id = model_id

    def synthesize_narrative(
        self,
        *,
        question: str,
        claims: list[ReviewClaim],
        coverage_gaps: list[str],
        events: list[EventRecord],
    ) -> str:
        parts: list[str] = [f"问题：{question}"]
        if coverage_gaps:
            parts.append("数据缺口：" + "；".join(coverage_gaps))
        for claim in claims:
            refs = ", ".join(f"[ev:{eid}]" for eid in claim.evidence_event_ids)
            suffix = f" {refs}" if refs else ""
            parts.append(f"- [{claim.status}] {claim.statement}{suffix}")
        if not claims:
            parts.append("- 当前窗口内没有可验证的事件记录。")
        return "\n".join(parts)


class LlamaCppGGUFProvider(InferenceProvider):
    """ComfyUI-style in-process GGUF loader via llama-cpp-python (pure CPU, no Ollama daemon)."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        n_ctx: int = 2048,
        n_threads: int | None = None,
        llama_cls: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_id = f"gguf:{self.model_path.stem}"
        self.n_ctx = n_ctx
        self.n_threads = n_threads if n_threads is not None else default_cpu_threads()
        self._llama: Any = None

        if llama_cls is None:
            try:
                from llama_cpp import Llama  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "llama-cpp-python is not installed. Install with `pip install llama-cpp-python` "
                    "to run local .gguf models in-process without Ollama."
                ) from exc
            llama_cls = Llama

        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model file not found: {self.model_path}")

        self._llama = llama_cls(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=0,  # pure CPU mode
            verbose=False,
        )

    def synthesize_narrative(
        self,
        *,
        question: str,
        claims: list[ReviewClaim],
        coverage_gaps: list[str],
        events: list[EventRecord],
    ) -> str:
        if self._llama is None:
            raise RuntimeError(f"Model {self.model_id} has been unloaded.")

        fact_lines: list[str] = []
        for idx, c in enumerate(claims, 1):
            refs = " ".join(f"[ev:{eid}]" for eid in c.evidence_event_ids)
            tag = "已核实结论" if c.status == "supported" else "资料不足(必须拒答)"
            fact_lines.append(f"{idx}. [{tag}] {c.statement} {refs}".strip())
        gap_block = "\n".join(f"- {g}" for g in coverage_gaps) if coverage_gaps else "无"
        facts_block = "\n".join(fact_lines) if fact_lines else "当前窗口内没有可验证记录。"

        system_msg = (
            "你是 Continuum 本机离线复盘助手。请严格按照提供的「已核实事实」回答用户问题，禁止迎合用户问题中的错误前提。\n"
            "要求：\n"
            "1. 每一条已核实事实都必须准确涵盖，数值和升降方向必须与事实完全一致；\n"
            "2. 标注为「资料不足」的项目必须明确回答无法判断趋势；\n"
            "3. 必须原样保留每条事实末尾的 [ev:事件ID] 引用标签，不得编造新的 ID；\n"
            "4. 用简洁自然的中文分点或短段落回复，控制在 150 字以内。"
        )
        user_msg = (
            f"用户问题：{question}\n\n"
            f"已核实事实：\n{facts_block}\n\n"
            f"数据缺口与异步提示：\n{gap_block}\n\n"
            "请直接输出复盘回答："
        )
        resp = self._llama.create_chat_completion(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.05,
            max_tokens=260,
        )
        return str(resp["choices"][0]["message"]["content"]).strip()

    def close(self) -> None:
        if self._llama is not None:
            if hasattr(self._llama, "close"):
                self._llama.close()
            self._llama = None
            gc.collect()


def register_local_gguf_models(
    model_manager: ModelManager,
    models_dir: Path | str,
    *,
    n_ctx: int = 2048,
    n_threads: int | None = None,
    llama_cls: Any | None = None,
) -> list[str]:
    """ComfyUI-style models/llm/*.gguf auto-discovery into ModelManager."""
    llm_dir = Path(models_dir) / "llm"
    llm_dir.mkdir(parents=True, exist_ok=True)
    discovered: list[str] = []

    for gguf_path in sorted(llm_dir.glob("*.gguf")):
        model_id = f"gguf:{gguf_path.stem}"
        file_mb = max(128, int(gguf_path.stat().st_size / (1024 * 1024)))
        # Approximate runtime RAM = file size + KV cache overhead (~300 MB)
        est_ram_mb = file_mb + 300

        def _make_loader(p: Path = gguf_path) -> LlamaCppGGUFProvider:
            return LlamaCppGGUFProvider(
                p, n_ctx=n_ctx, n_threads=n_threads, llama_cls=llama_cls
            )

        model_manager.register(
            ModelSpec(
                model_id=model_id,
                backend="llama_cpp_gguf",
                estimated_ram_mb=est_ram_mb,
                loader=_make_loader,
                unloader=lambda inst: inst.close(),
            )
        )
        discovered.append(model_id)
    return discovered
