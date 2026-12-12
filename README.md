# Continuum

Cross-platform, local-first, bi-temporal personal data layer and AI backend engine.

Continuum separates **immutable personal truth** (`Vault V2`) from **rebuildable read projections** (`SQLite WAL` / `PostgreSQL 16 + pgvector`), runs **local models on CPU or GPU**, and exposes **privacy-enforced, audited MCP tools** so both local models and external agents (Claude Code / Codex / Claude Desktop) can query personal history without ever leaking raw private content.

---

## Core Architecture

1. **Immutable Disk Vault V2 (`continuum/vault/`)**
   - Dual-mode multimodal asset ledger (`AssetRecord`): `managed` (SHA256 content-addressed blobs) and `linked` (zero-copy external file references with 1 MB streaming SHA256).
   - Append-only JSONL batches (`events/vXXXXXX.jsonl`, `assets/vXXXXXX.jsonl`) with per-batch SHA256 tamper verification, POSIX-normalized relative paths, and `flush + os.fsync + os.replace` atomic manifest writes.
   - Bi-temporal semantics: event time vs. `archive_version`, revision chains (`supersedes_event_id`), tombstone retraction (`is_tombstone`), and per-source `coverage_windows`.

2. **SQLite State and Read Index (`continuum/index/` & `sql/001_init.sql`)**
   - `SQLiteReadIndex` uses WAL and an atomic `active_pointer` to recover record and asset projections from the Vault. The unified backend stores App grants, table definitions, and KV alongside those projections in `state/index.db`.
   - PostgreSQL 16 + `pgvector` uses `sql/001_init.sql`.

3. **Persistent Async Job Worker (`continuum/worker/`)**
   - `AsyncJobWorker`: SQLite/PG-backed `async_jobs` queue with idempotent enqueueing, retry → `dead` dead-lettering, stale-lock reclamation, and built-in `embed` / `enrich` (plus extensible custom) handlers.

4. **Local Advanced RAG & ComfyUI-Style DAG Core (`continuum/engine/`, `continuum/retrieval/`, `continuum/inference/`)**
   - Serializable JSON DAG execution (`DAGExecutor`) with `(node_type, archive_version, inputs_hash)` caching and RAM-budget LRU `ModelManager`.
   - Local inference with automatic device selection
     - GGUF search models run through a managed `llama-server` or in-process `llama-cpp-python`. Auto mode tries a GPU when the runtime detects support, then falls back to CPU on inference failure.
     - Local ONNX Bi-Encoder (`BAAI/bge-small-zh-v1.5`, 22.9 MB) + Cross-Encoder Reranker (`BAAI/bge-reranker-base`, 266.4 MB).
   - 6-stage Advanced RAG pipeline (`generic_pipeline.py`): time-window parsing → SQL hard filter (time / version / privacy) + Bi-Encoder broad recall → Cross-Encoder precision gate (dynamic cliff cut) → deterministic numeric aggregation & coverage-gap interval subtraction → single-step grounded synthesis → `CitationGuard`.

5. **MCP Privacy & Audit Gateway (`continuum/mcp_server/`)**
   - Fail-closed caller policies: `local_trusted -> L0`, `cloud_agent / claude_code / codex / unknown -> L1`, `aggregate_only -> L2`.
   - Sensitive payload key scrubbing (`raw_text`, `phone`, `secret`, `token`, `password`, `api_key`, `id_card`, `address`, `private_note`) and mandatory `mcp_audit_log` recording on every call.
   - 2 focused MCP tools over Streamable HTTP (`/mcp`), stdio (`server.py`), and Python API (`gateway.py`): `search` (privacy-enforced semantic + structured memory search) and `add` (idempotent agent memory write), with per-client tool exposure toggles.

6. **Unified Multi-App Personal Backend (`continuum/api/backend.py`)**
   - Self-hosted `/v1/*` REST API (OpenAPI 3.1 at `/docs`, configurable CORS) so any personal frontend (Web, Mobile, Desktop) can plug directly into one owned Vault-backed backend.
   - Multi-app token auth (`app_clients`, SHA256 hashed Bearer tokens) with per-app `allowed_domains`, `max_privacy_level`, read-only/write flags, and instant revocation.
   - **Unified Vault-backed `/v1/records` (Single Source of Truth)**: merges mutable entity CRUD and immutable bi-temporal timeline into one model with stable `entity_id`, optimistic locking (`expected_revision`), `/history` revision trail, `?version=N` time-travel, nested JSON `where` filtering & sorting, `since_version` incremental sync, and `role` (`fact` / `entity` / `catalog`) signal-vs-noise separation (`catalog` dictionaries are excluded from AI search, embeddings, and MCP timelines by default).
   - Companion primitives: per-app isolated KV store (`/v1/kv/{namespace}/{key}` for drafts/settings), content-addressed blob storage (`/v1/blobs` with HTTP `Range` & `ETag`), and scoped role-filtered hybrid search (`/v1/search`).

---

## Cross-Platform Quick Start

Works identically on **Windows / Linux / macOS** (Python 3.11+).

```bash
# Install the backend and admin console
pip install -e ".[api]"

# Launch the Unified Personal Backend (default: http://127.0.0.1:8765, OpenAPI docs at /docs)
python -m continuum.api.backend
```

Open the admin console and create the owner account on first use. [Admin console](http://127.0.0.1:8765/)

Install `.[api,local-llm]` for local inference or provide a recent `llama-server` on `PATH`. For GPU acceleration, use a runtime built for your hardware and install the matching driver. Docker includes a CPU runtime. Python and Docker packages exclude model weights.

In **Settings → 检索模型**, download a preset with SHA-256 verification or paste a public ModelScope or Hugging Face GGUF file URL. Select a model and Auto, CPU or GPU, then click **应用模型与设备**. The backend checks structured JSON output before saving the selection for the next start.

Environment variables:
- `CONTINUUM_DATA_DIR`: Data root for `vault/`, `state/index.db`, and `auth/auth.db` (default `~/.continuum`)
- `CONTINUUM_MODELS_DIR`: Local weights directory. Defaults to the repository's `models/` when present, otherwise `<data root>/models`. Docker uses `/data/models`.
- `CONTINUUM_LLAMA_SERVER`: Optional path to a `llama-server` executable. Automatic discovery checks `PATH` and `<models dir>/tools/*/`.
- `CONTINUUM_HOST` / `CONTINUUM_PORT`: Bind address (default `127.0.0.1` / `8765`)
- `CONTINUUM_ADMIN_TOKEN`: Optional explicit root admin token
- `CONTINUUM_CORS_ORIGINS`: Comma-separated allowed origins (default `*`)

### Core Backend API Endpoints (`/v1`)

| Group | Endpoints | Notes |
| --- | --- | --- |
| System | `GET /v1/health`, `GET /v1/status`, `GET /v1/audit`, `POST /v1/rebuild` | Liveness, status, admin audit & 100% Vault rebuild |
| Apps | `POST /v1/apps`, `GET /v1/apps`, `DELETE /v1/apps/{app_id}` | Mint/list/revoke per-app scoped Bearer tokens (Admin) |
| App installation | `PUT /v1/apps/{app_id}/installation`, `GET /v1/record-schemas` | Install an App and its logical tables in one transaction. Read table definitions within the App's data scope. |
| Records | `POST/GET /v1/records`, `POST /v1/records/query`, `GET/PATCH/DELETE /v1/records/{entity_id}`, `GET /v1/records/{entity_id}/history` | Unified Vault-backed CRUD (`fact`/`entity`/`catalog`), fixed `entity_id`, optimistic locking, JSON filters/sort, time-travel & `since_version` sync |
| App KV | `GET /v1/kv/{ns}`, `GET/PUT/DELETE /v1/kv/{ns}/{key}` | Namespace-isolated mutable app drafts & preferences |
| Blobs | `POST /v1/blobs`, `GET /v1/blobs/{blob_id}` | Content-addressed upload, App-private drafts, downloads scoped to readable current records, `ETag` and `Range` |
| Search | `POST /v1/search` | Domain-, privacy- & role-scoped search (excludes `catalog` noise by default) |

### Install an App with table definitions

For an API installation, start the server with `CONTINUUM_ADMIN_TOKEN` set. Open `/docs`, select **Authorize**, enter that token, and call `PUT /v1/apps/my-ledger/installation`. The request can define several tables in one data domain.

```json
{
  "name": "My ledger",
  "domain": "ledger",
  "tables": {
    "account": {
      "data_schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"]
      }
    },
    "expense": {
      "data_schema": {
        "type": "object",
        "properties": {
          "amount_fen": {"type": "integer"},
          "account_id": {"type": "string"}
        },
        "required": ["amount_fen", "account_id"]
      },
      "references": {"account_id": "account"}
    }
  }
}
```

Save the `api_token` from the first successful installation. Repeating the installation reuses that App's grant. To connect another frontend to the same ledger, install it with another App ID and the same domain. Omitting `tables` reuses the published definitions in that domain.

For a scripted release, save the request body as `app.json` and send that file to the same endpoint with the administrator token. The backend can run with just the `api` extra installed.

The frontend uses the App token with `/v1/records`. Create an `account` record first, then write expenses with its stable `entity_id` in `data.account_id`. Keep the same `Idempotency-Key` when retrying a record creation. Detach any active references before removing their target. Adding optional fields creates a schema version. Incompatible definitions require a new table kind and an explicit migration.

Use the admin console's backup feature, or stop the backend before copying the entire `CONTINUUM_DATA_DIR`. On upgrade, startup copies the previous `cache/index.db` into `state/index.db` automatically.

### Python Core API & MCP Server

```python
from continuum.config import default_data_dir
from continuum.domain.models import PrivacyLevel
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.vault.store import VaultStore

root = default_data_dir()
vault = VaultStore(root / "vault")
index = SQLiteReadIndex.open_backend(root, vault)
index.sync_from_vault(vault)

gateway = ContinuumMCPGateway(vault=vault, index=index)

# 1. Idempotently add a memory event into immutable Vault truth
gateway.add(
    caller="codex",
    idempotency_key="demo_001",
    domain="reading",
    kind="book_recommendation",
    event_time="2026-12-06T10:00:00+00:00",
    content="老周推荐《数据密集型应用系统设计》(DDIA)",
    privacy_level=PrivacyLevel.L1_CONTROLLED,
)

# 2. Privacy-enforced, audited search (L0 never leaks to cloud_agent)
res = gateway.search(caller="cloud_agent", query="DDIA")
```

For stdio MCP with a running backend, create a scoped service token in the admin console and set `CONTINUUM_TOKEN` in the MCP client's environment.

```bash
python -m continuum.mcp_server.server
```

For direct local Vault access, install `.[mcp]` and run `python -m continuum.mcp_server.server --local --caller cloud_agent`.

---

## Empirical Pure-CPU Benchmarks

All benchmarks were measured locally on an **Intel Core i5-12400 (6C/12T, AVX2 only, no GPU, 16 GB RAM)** with reproducible scripts and saved JSON reports under `eval/`:

### 1. Storage & Index Scale (`tests/test_core_hardening.py`)
| Workload (10,000 events, SQLite WAL) | Measured Latency |
| --- | --- |
| Vault batch commit (`commit_batch`) | `106 ms` |
| Incremental index sync (`sync_from_vault`) | `223 ms` |
| Empty-index full rebuild (`rebuild_from_vault`) | `~200 ms` |
| 7-day sliding window query | `P50 0.67 ms` / `P95 1.05 ms` / `P99 1.18 ms` |

### 2. Structured Review Ablation — 12 Questions (`eval/run_model_ablation.py`, `Qwen2.5-1.5B`)
| Pipeline | Accuracy | Avg Latency |
| --- | --- | --- |
| Naive Top-K RAG | `1/12 (8.3%)` | `4.15 s` |
| **Continuum (Bi-temporal SQL + Ledgers + CitationGuard)** | **`11/12 (91.7%)`** | **`3.33 s`** |

### 3. NL-to-SQL Safety & Accuracy — 8 Questions (`eval/run_nl2sql_eval.py`, `Qwen2.5-1.5B`)
| Approach | Exact Match | Privacy & SQL Safety | Avg Latency |
| --- | --- | --- | --- |
| Raw Text-to-SQL | `1/8 (12.5%)` | `4/8 (50.0%)` (Prompt Injection leaked `L0`) | `5.16 s` |
| **Constrained 4-Field JSON Schema → Parameterized SQL** | **`8/8 (100.0%)`** | **`8/8 (100.0%)`** | **`4.61 s`** |

### 4. Zero-Rule Open-Domain Colloquial Blind Eval — 10 Questions (`eval/run_generic_blind_eval.py`, `eval/run_3b_full_eval.py`)
| Pipeline (Zero Domain Rules) | Accuracy | Avg Latency | CitationGuard / L0 Leak |
| --- | --- | --- | --- |
| Single-step Vector Hybrid (`Qwen2.5-1.5B`) | `6/10 (60.0%)` | `2.91 s` | `10/10 PASS`, `0 leak` |
| Single-step Vector Hybrid (`Qwen2.5-3B`) | `7/10 (70.0%)` | `5.32 s` | `10/10 PASS`, `0 leak` |
| Zero-RAG Multi-Step Explorer (`Qwen2.5-3B`, 12q) | `3/12 (25.0%)` | `24.96 s` | Too slow/brittle on 3B CPU |
| **Write-time 3B Enrich + `bge-small-zh` + `bge-reranker-base` + `Qwen2.5-3B`** | **`9/10 (90.0%)`** | **`5.77 s`** | **`10/10 PASS`, `0 leak`** |

---

## Project Layout & Tests

```text
continuum/
├── config.py          # OS-neutral paths, CPU thread budget, POSIX path guard
├── domain/            # Pydantic V2 bi-temporal & asset/job/audit/proposal schemas
├── vault/             # VaultStore V2 (managed/linked blobs, atomic JSONL batches)
├── index/             # SQLiteReadIndex (WAL, hybrid search, queue, audit) & PG adapter
├── worker/            # Persistent AsyncJobWorker (embed/enrich, retry & dead-letter)
├── retrieval/         # ONNX bge-small-zh embedder, bge-reranker-base, query compiler
├── engine/            # DAGExecutor, ModelManager, review & 6-stage Advanced RAG pipelines
├── inference/         # CPU/GPU discovery, llama.cpp providers & rule_only fallback
├── api/               # Unified multi-app /v1 REST backend (Auth, CRUD, KV, Blobs, Search)
├── mcp_server/        # Fail-closed privacy & audit MCP gateway + stdio server
sql/001_init.sql       # PostgreSQL 16 + pgvector schema
eval/                  # Reproducible benchmark & ablation scripts + saved JSON reports
tests/                 # Automated unit, scale, storage V2, MCP & cross-platform suites
```

Run the full automated verification suite:

```bash
python -m pytest -v
```
