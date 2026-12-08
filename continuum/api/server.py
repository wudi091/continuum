from __future__ import annotations

import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from continuum.domain.models import PrivacyLevel
from continuum.engine.dag import DAGExecutor, NodeCache
from continuum.engine.model_manager import ModelManager, ModelSpec
from continuum.engine.review_pipeline import (
    build_default_registry,
    diff_reviews,
    run_nl_review,
)
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.inference.providers import RuleOnlyProvider, register_local_gguf_models
from continuum.retrieval.query_compiler import QueryCompiler
from eval.scenarios import build_realistic_vault, utc


class ReviewRequest(BaseModel):
    question: str
    archive_version: int | None = None
    max_privacy_level: int = Field(default=0, ge=0, le=2)
    model_id: str = "rule_only"


class DiffRequest(BaseModel):
    question: str
    from_version: int = Field(ge=1)
    to_version: int = Field(ge=1)
    max_privacy_level: int = Field(default=0, ge=0, le=2)
    model_id: str = "rule_only"


class ContinuumAppState:
    def __init__(self, workspace: Path, models_dir: Path, *, seed_demo: bool = True) -> None:
        self.workspace = workspace
        if seed_demo and self.workspace.exists():
            shutil.rmtree(self.workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)

        if seed_demo:
            self.vault = build_realistic_vault(self.workspace / "vault")
        else:
            from continuum.vault.store import VaultStore

            self.vault = VaultStore(self.workspace / "vault")

        self.index = SQLiteReadIndex(self.workspace / "index.db")
        self.index.sync_from_vault(self.vault)

        self.model_manager = ModelManager(max_ram_mb=3072)
        self.model_manager.register(
            ModelSpec("rule_only", "rule_only", 0, lambda: RuleOnlyProvider("rule_only"))
        )
        register_local_gguf_models(self.model_manager, models_dir)

        self.cache = NodeCache()
        self.executor = DAGExecutor(build_default_registry(), self.cache)
        self.compiler = QueryCompiler(default_year=2026)
        self.reference_now = utc(2026, 12, 3, 23, 59, 59)

    def read_blob_text(self, blob_id: str) -> dict[str, Any]:
        if not blob_id.startswith("sha256:"):
            raise HTTPException(status_code=400, detail="Invalid blob_id format")
        digest = blob_id.split(":", 1)[1]
        subdir = self.vault.blobs_dir / digest[:2]
        matches = list(subdir.glob(f"{digest}*")) if subdir.exists() else []
        if not matches:
            raise HTTPException(status_code=404, detail=f"Blob not found: {blob_id}")
        target = matches[0]
        raw = target.read_bytes()
        try:
            preview = raw.decode("utf-8")
            is_text = True
        except UnicodeDecodeError:
            preview = f"<binary file: {target.name}, {len(raw)} bytes>"
            is_text = False
        return {
            "blob_id": blob_id,
            "filename": target.name,
            "size_bytes": len(raw),
            "is_text": is_text,
            "preview": preview[:4000],
        }


def create_app(
    workspace: Path | None = None,
    models_dir: Path | None = None,
    *,
    seed_demo: bool = True,
) -> FastAPI:
    repo_root = Path(__file__).resolve().parents[2]
    ws = workspace or (repo_root / ".gui_playground")
    mdir = models_dir or (repo_root / "models")

    state = ContinuumAppState(ws, mdir, seed_demo=seed_demo)
    app = FastAPI(title="Continuum Local GUI", version="0.1.0")
    app.state.continuum = state

    static_html = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        return HTMLResponse(static_html.read_text(encoding="utf-8"))

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        manifest = state.vault.read_manifest()
        return {
            "active_version": state.index.get_active_version(),
            "versions": [
                {
                    "version_id": b.version_id,
                    "event_count": b.event_count,
                    "batch_relpath": b.batch_relpath,
                    "batch_sha256": b.batch_sha256[:12],
                    "coverage_count": len(b.coverage_windows),
                }
                for b in manifest.batches
            ],
            "models": state.model_manager.list_models(),
            "loaded_models": state.model_manager.stats.loaded_ids,
            "estimated_ram_mb": state.model_manager.current_ram_mb(),
            "max_ram_mb": state.model_manager.max_ram_mb,
            "cache_entries": len(state.cache._store),
        }

    @app.get("/api/timeline")
    def get_timeline(
        start: str = Query(default="2026-11-10T00:00:00+00:00"),
        end: str = Query(default="2026-12-05T23:59:59+00:00"),
        version: int | None = Query(default=None),
        privacy: int = Query(default=0, ge=0, le=2),
        domains: str | None = Query(default=None),
    ) -> dict[str, Any]:
        dt_start = datetime.fromisoformat(start)
        dt_end = datetime.fromisoformat(end)
        if dt_start.tzinfo is None:
            dt_start = dt_start.replace(tzinfo=timezone.utc)
        if dt_end.tzinfo is None:
            dt_end = dt_end.replace(tzinfo=timezone.utc)

        dom_list = [d.strip() for d in domains.split(",") if d.strip()] if domains else None
        target_ver = version if version is not None else state.index.get_active_version()
        events = state.index.query_events(
            dt_start,
            dt_end,
            domains=dom_list,
            archive_version=target_ver,
            max_privacy_level=PrivacyLevel(privacy),
        )
        coverage = state.index.get_coverage(
            dt_start,
            dt_end,
            domains=dom_list,
            archive_version=target_ver,
        )
        return {
            "archive_version": target_ver,
            "privacy_level": privacy,
            "event_count": len(events),
            "events": [e.model_dump(mode="json") for e in events],
            "coverage": [c.model_dump(mode="json") for c in coverage],
        }

    @app.get("/api/blobs/{blob_id:path}")
    def get_blob(blob_id: str) -> dict[str, Any]:
        return state.read_blob_text(blob_id)

    @app.post("/api/review")
    def post_review(req: ReviewRequest) -> dict[str, Any]:
        if req.model_id not in state.model_manager.list_models():
            raise HTTPException(status_code=400, detail=f"Unknown model_id: {req.model_id}")
        t0 = time.perf_counter()
        plan = state.compiler.compile(
            req.question,
            reference_now=state.reference_now,
            archive_version=req.archive_version,
            max_privacy_level=PrivacyLevel(req.max_privacy_level),
        )
        res, trace = run_nl_review(
            question=req.question,
            index=state.index,
            executor=state.executor,
            model_manager=state.model_manager,
            compiler=state.compiler,
            reference_now=state.reference_now,
            archive_version=req.archive_version,
            model_id=req.model_id,
            max_privacy_level=PrivacyLevel(req.max_privacy_level),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "elapsed_ms": round(elapsed_ms, 2),
            "query_plan": plan.model_dump(mode="json"),
            "trace": {
                "executed_nodes": trace.executed_nodes,
                "cache_hits": trace.cache_hits,
                "archive_version": trace.archive_version,
            },
            "review": res.model_dump(mode="json"),
        }

    @app.post("/api/diff")
    def post_diff(req: DiffRequest) -> dict[str, Any]:
        if req.model_id not in state.model_manager.list_models():
            raise HTTPException(status_code=400, detail=f"Unknown model_id: {req.model_id}")
        t0 = time.perf_counter()
        r1, t1 = run_nl_review(
            question=req.question,
            index=state.index,
            executor=state.executor,
            model_manager=state.model_manager,
            compiler=state.compiler,
            reference_now=state.reference_now,
            archive_version=req.from_version,
            model_id=req.model_id,
            max_privacy_level=PrivacyLevel(req.max_privacy_level),
        )
        r2, t2 = run_nl_review(
            question=req.question,
            index=state.index,
            executor=state.executor,
            model_manager=state.model_manager,
            compiler=state.compiler,
            reference_now=state.reference_now,
            archive_version=req.to_version,
            model_id=req.model_id,
            max_privacy_level=PrivacyLevel(req.max_privacy_level),
        )
        d = diff_reviews(r1, r2)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "elapsed_ms": round(elapsed_ms, 2),
            "diff": d.model_dump(mode="json"),
            "from_review": r1.model_dump(mode="json"),
            "to_review": r2.model_dump(mode="json"),
            "from_trace": {"executed_nodes": t1.executed_nodes, "cache_hits": t1.cache_hits},
            "to_trace": {"executed_nodes": t2.executed_nodes, "cache_hits": t2.cache_hits},
        }

    @app.post("/api/rebuild")
    def post_rebuild() -> dict[str, Any]:
        t0 = time.perf_counter()
        ver = state.index.rebuild_from_vault(state.vault)
        state.cache.clear()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "active_version": ver,
            "rebuild_ms": round(elapsed_ms, 2),
            "cache_cleared": True,
        }

    @app.post("/api/cache/clear")
    def post_clear_cache() -> dict[str, Any]:
        state.cache.clear()
        return {"cache_entries": 0}

    return app
