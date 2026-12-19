"""Continuum MCP Server — Authenticated Stdio Bridge & Offline Local Mode.

Default (recommended) mode bridges newline-delimited MCP JSON-RPC 2.0 over stdio directly
to a running Continuum server's `/mcp` endpoint using a scoped, expiring Service Token from
`CONTINUUM_TOKEN` (minted in Continuum Admin Console -> Apps -> 限时服务令牌).

Security properties of bridged mode:
- Token is passed via environment variable (`CONTINUUM_TOKEN`) or `--token-file`, never CLI argv.
- All tool discovery (`tools/list`) and invocations (`tools/call`) enforce the App's live
  `allowed_domains`, `max_privacy_level`, `can_write`, token expiry, and instant revocation.
- Every call is audited in both `auth_events` (Admin Console) and `mcp_audit_log`.
- No direct SQLite file lock contention with the running Continuum backend.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from continuum.config import default_data_dir, default_models_dir
from continuum.domain.models import PrivacyLevel
from continuum.index.sqlite_index import SQLiteReadIndex
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.retrieval.intent_reader import SearchIntentReader
from continuum.vault.store import VaultStore


TransportFn = Callable[[dict[str, Any] | list[Any]], tuple[int, Any]]


def _normalize_mcp_endpoint(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/mcp"):
        return cleaned
    return f"{cleaned}/mcp"


class StdioMCPBridge:
    """Transparent stdio JSON-RPC 2.0 bridge forwarding to Continuum's authenticated `/mcp`."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 30.0,
        transport: TransportFn | None = None,
    ) -> None:
        if not token.strip():
            raise ValueError("CONTINUUM_TOKEN is required for authenticated MCP bridge mode")
        self.endpoint = _normalize_mcp_endpoint(base_url)
        self.token = token.strip()
        self.timeout = timeout
        self._transport = transport or self._http_post

    def _http_post(self, payload: dict[str, Any] | list[Any]) -> tuple[int, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "continuum-mcp-stdio/0.2",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status_code = int(resp.status)
                raw = resp.read().decode("utf-8").strip()
                return status_code, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace").strip()
            try:
                parsed = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                parsed = {"detail": raw or exc.reason}
            return int(exc.code), parsed

    def process_message(self, payload: Any) -> Any | None:
        req_id = payload.get("id") if isinstance(payload, dict) else None
        is_notification = isinstance(payload, dict) and (
            "id" not in payload or str(payload.get("method", "")).startswith("notifications/")
        )
        try:
            status_code, body = self._transport(payload)
        except Exception as exc:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32000,
                    "message": f"Cannot reach Continuum MCP server at {self.endpoint}: {exc}",
                },
            }

        if status_code == 202 or body is None:
            return None
        if status_code in (401, 403):
            if is_notification:
                return None
            detail = body.get("detail") if isinstance(body, dict) else str(body)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32001,
                    "message": f"Authentication failed ({status_code}): {detail or 'token invalid, expired, or revoked'}",
                },
            }
        if status_code >= 400:
            if is_notification:
                return None
            if isinstance(body, dict) and "jsonrpc" in body and "error" in body:
                return body
            detail = body.get("detail") if isinstance(body, dict) else str(body)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32000,
                    "message": f"Continuum server error ({status_code}): {detail}",
                },
            }
        return body

    def serve(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            resp = self.process_message(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()


def build_gateway(data_root: Path) -> ContinuumMCPGateway:
    vault = VaultStore(data_root / "vault")
    index = SQLiteReadIndex.open_backend(data_root, vault)
    index.sync_from_vault(vault)

    models_root = default_models_dir()
    embedder = None
    reranker = None
    emb_dir = models_root / "embeddings" / "bge-small-zh-v1.5"
    rr_dir = models_root / "reranker" / "bge-reranker-base"
    if (emb_dir / "model.onnx").exists():
        from continuum.retrieval.embedder import LocalONNXEmbedder

        embedder = LocalONNXEmbedder(emb_dir)
    if (rr_dir / "model.onnx").exists():
        from continuum.retrieval.reranker import LocalONNXReranker

        reranker = LocalONNXReranker(rr_dir)

    return ContinuumMCPGateway(vault=vault, index=index, embedder=embedder, reranker=reranker,
                               intent_reader=SearchIntentReader.discover(models_root))


def run_stdio_mcp_server(data_root: Path, caller: str = "cloud_agent") -> None:
    """Offline direct-Vault stdio MCP mode (explicit `--local` opt-in)."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Official `mcp` SDK is not installed. Run `pip install mcp` to launch offline local MCP mode."
        ) from exc

    gw = build_gateway(data_root)
    mcp = FastMCP("continuum")

    @mcp.tool()
    def search(
        query: str | None = None,
        domains: list[str] | None = None,
        kind: str | None = None,
        include_reference: bool = False,
        lexical_only: bool = False,
        start: str | None = None,
        end: str | None = None,
        limit: int = 10,
        archive_version: int | None = None,
        timezone: str = "UTC",
        evidence: str | None = None,
    ) -> str:
        """Search personal memory across permitted domains under privacy enforcement."""
        return json.dumps(
            gw.search(
                caller=caller,
                query=query,
                domains=domains,
                kind=kind,
                include_reference=include_reference,
                lexical_only=lexical_only,
                start=start,
                end=end,
                timezone_name=timezone,
                evidence=evidence,
                limit=limit,
                archive_version=archive_version,
            ),
            ensure_ascii=False,
        )

    @mcp.tool()
    def add(
        content: str,
        kind: str = "memory",
        data_json: str = "{}",
        event_time: str | None = None,
        idempotency_key: str | None = None,
        privacy_level: int = 1,
    ) -> str:
        """Add a new memory/event record into this caller's dedicated space in the local Vault."""
        return json.dumps(
            gw.add(
                caller=caller,
                content=content,
                kind=kind,
                data=json.loads(data_json),
                event_time=event_time,
                idempotency_key=idempotency_key,
                privacy_level=PrivacyLevel(privacy_level),
            ),
            ensure_ascii=False,
        )

    mcp.run(transport="stdio")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuum Unified-Auth MCP Gateway Server")
    parser.add_argument(
        "--url",
        default=os.environ.get("CONTINUUM_URL", "http://127.0.0.1:8765"),
        help="Continuum backend URL (default: $CONTINUUM_URL or http://127.0.0.1:8765)",
    )
    parser.add_argument(
        "--token-file",
        default=None,
        help="Optional file containing a scoped Continuum service token (alternative to $CONTINUUM_TOKEN)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP request timeout in seconds for bridged mode",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run offline direct-Vault stdio mode instead of bridging to Continuum Unified Auth",
    )
    parser.add_argument("--data-root", default=str(default_data_dir()))
    parser.add_argument("--caller", default="cloud_agent", help="Caller profile (offline --local mode only)")
    args = parser.parse_args()

    if args.local:
        run_stdio_mcp_server(Path(args.data_root), caller=args.caller)
        return

    token = (os.environ.get("CONTINUUM_TOKEN") or "").strip()
    if not token and args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()

    if not token:
        sys.stderr.write(
            "Error: CONTINUUM_TOKEN is not set.\n"
            "Mint a scoped, expiring Service Token in Continuum Admin Console "
            "(Settings -> MCP 接入与权限 -> 限时令牌), then set CONTINUUM_TOKEN "
            "or pass --token-file <path>. (For offline single-process mode, pass --local.)\n"
        )
        raise SystemExit(2)

    bridge = StdioMCPBridge(args.url, token, timeout=args.timeout)
    bridge.serve()


if __name__ == "__main__":
    main()
