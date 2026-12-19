"""Authenticated Streamable HTTP MCP endpoint (`/mcp`) with Unified Auth & Dual Audit.

Implements MCP JSON-RPC 2.0 over Streamable HTTP (`2025-03-26` / `2025-06-18` / `2024-11-05`):
- Every request authenticates via Continuum Unified Auth (`Bearer` expiring service token,
  `DPoP` OAuth 2.1 access token, or same-origin Admin Cookie + CSRF).
- Enforces the authenticated App's `allowed_domains`, `max_privacy_level`, `can_write`, and
  instant revocation status on every single JSON-RPC call.
- Dual-audits all tool invocations and permission denials into both `mcp_audit_log` (Vault-level
  returned IDs & redaction counts) and `auth_events` (Admin Console Security Audit Log).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from filelock import Timeout
from starlette.concurrency import run_in_threadpool

from continuum.domain.models import AppClientRecord, EventRecord, PrivacyLevel
from continuum.domain.table_schema import InvalidRecord, RecordConflict
from continuum.mcp_server.gateway import ContinuumMCPGateway
from continuum.retrieval.structured_runtime import StructuredPlanner


SUPPORTED_MCP_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_MCP_VERSION = "2025-03-26"
_TOOL_SCOPES = {
    "search": "search",
    "list_schemas": "search",
    "add": "records:write",
    "update": "records:write",
    "delete": "records:write",
}


def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _summarize_tool_result(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
    detail: dict[str, Any] = {"tool": tool_name}
    if "mode" in result:
        detail["mode"] = result["mode"]
    if "count" in result:
        detail["count"] = result["count"]
    if "total" in result:
        detail["total"] = result["total"]
    if "redacted_count" in result:
        detail["redacted_count"] = result["redacted_count"]
    if "archive_version" in result:
        detail["archive_version"] = result["archive_version"]
    if "status" in result:
        detail["status"] = result["status"]
    if "event_id" in result:
        detail["event_id"] = result["event_id"]
    if "committed_event_id" in result and result["committed_event_id"]:
        detail["committed_event_id"] = result["committed_event_id"]
    return detail


def _exposed_tools(client: AppClientRecord, oauth_scopes: frozenset[str] | None) -> list[dict[str, Any]]:
    return [
        tool for tool in ContinuumMCPGateway.tools_for_app(client)
        if oauth_scopes is None or _TOOL_SCOPES.get(tool["name"]) in oauth_scopes
    ]


def register_mcp_routes(
    app: FastAPI,
    state: Any,
    *,
    get_current_app: Callable[..., AppClientRecord],
    serialize_record: Callable[[EventRecord, AppClientRecord], tuple[dict[str, Any], int]],
    planner: StructuredPlanner,
    has_search_model: Callable[[], bool],
    structured_record_limit: int,
) -> None:
    def _build_gateway() -> ContinuumMCPGateway:
        embedder, reranker = state.get_retrieval_models()
        return ContinuumMCPGateway(
            vault=state.vault,
            index=state.index,
            embedder=embedder,
            reranker=reranker,
            planner=planner if has_search_model() else None,
            structured_record_limit=structured_record_limit,
        )

    def get_mcp_app(request: Request) -> AppClientRecord:
        ip_addr = request.client.host if request.client else "unknown"
        ua = request.headers.get("user-agent", "")
        try:
            return get_current_app(request, None)
        except HTTPException as exc:
            if exc.status_code in (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN):
                state.auth.store.record_auth_event(
                    event_type="mcp_auth_failed",
                    actor="mcp:anonymous",
                    ip_address=ip_addr,
                    user_agent=ua,
                    detail={"status": exc.status_code, "reason": str(exc.detail)},
                )
            raise

    def _handle_one_message(
        msg: Any,
        *,
        client: AppClientRecord,
        oauth_scopes: frozenset[str] | None,
        ip_addr: str,
        ua: str,
    ) -> dict[str, Any] | None:
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            req_id = msg.get("id") if isinstance(msg, dict) else None
            return _jsonrpc_error(req_id, -32600, "Invalid JSON-RPC 2.0 request")

        req_id = msg.get("id")
        method = msg["method"]
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
        is_notification = "id" not in msg or method.startswith("notifications/")

        if method == "initialize":
            requested_ver = str(params.get("protocolVersion") or "").strip()
            chosen_ver = requested_ver if requested_ver in SUPPORTED_MCP_VERSIONS else DEFAULT_MCP_VERSION
            dom_desc = (
                "all domains"
                if client.allowed_domains is None
                else ", ".join(ContinuumMCPGateway.readable_domains_for_app(client) or []) or "(none)"
            )
            write_domains = ContinuumMCPGateway.writable_domains_for_app(client)
            write_desc = ", ".join(write_domains) if write_domains else "(read-only)"
            tables_desc = (
                f", writable tables: {', '.join(client.writable_tables)}"
                if client.writable_tables is not None
                else " (reference_only tables are write-protected by default)"
            )
            mode_desc = "read/write" if client.can_write else "read-only"
            exposed_names = [t["name"] for t in _exposed_tools(client, oauth_scopes)]
            tools_desc = ", ".join(exposed_names) if exposed_names else "(none)"
            instructions = (
                f"Connected to Continuum Unified Personal Backend as MCP client '{client.app_id}' "
                f"({mode_desc}, readable domains: {dom_desc}, writable domains: {write_desc}{tables_desc}, "
                f"privacy floor: L{int(client.max_privacy_level)}, exposed tools: {tools_desc})."
            )
            state.auth.store.record_auth_event(
                event_type="mcp_initialized",
                actor=f"mcp:{client.app_id}",
                app_id=client.app_id,
                ip_address=ip_addr,
                user_agent=ua,
                detail={
                    "protocol_version": chosen_ver,
                    "client_info": params.get("clientInfo") or {},
                    "can_write": client.can_write,
                    "writable_domains": write_domains,
                    "privacy_floor": int(client.max_privacy_level),
                },
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": chosen_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "continuum", "version": "0.2.0"},
                    "instructions": instructions,
                },
            )

        if is_notification:
            return None

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": _exposed_tools(client, oauth_scopes)})

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(req_id, -32602, "Missing tool name")
            raw_args = params.get("arguments")
            if raw_args is None:
                arguments: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                arguments = raw_args
            else:
                return _jsonrpc_error(req_id, -32602, "Tool arguments must be a JSON object")

            try:
                required_scope = _TOOL_SCOPES.get(tool_name)
                if oauth_scopes is not None and required_scope not in oauth_scopes:
                    raise PermissionError(f"OAuth permissions do not include the MCP tool '{tool_name}'")
                result = _build_gateway().call_tool_for_app(client, tool_name, arguments)
            except PermissionError as exc:
                state.auth.store.record_auth_event(
                    event_type="mcp_access_denied",
                    actor=f"mcp:{client.app_id}",
                    app_id=client.app_id,
                    ip_address=ip_addr,
                    user_agent=ua,
                    detail={"tool": tool_name, "reason": str(exc)},
                )
                state.index.record_audit(
                    caller=f"mcp:{client.app_id}",
                    tool_name=f"denied:{tool_name}",
                    archive_version=state.index.get_active_version(),
                    max_privacy_level=client.max_privacy_level,
                    returned_ids=[],
                    redacted_count=1,
                )
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Permission denied: {exc}"}],
                        "isError": True,
                    },
                )
            except KeyError as exc:
                msg_text = str(exc).strip("'\"")
                if msg_text.startswith("Unknown MCP tool:"):
                    return _jsonrpc_error(req_id, -32602, msg_text)
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Missing or unknown field: {msg_text}"}],
                        "isError": True,
                    },
                )
            except InvalidRecord as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Schema validation failed: {exc}"}],
                        "isError": True,
                    },
                )
            except RecordConflict as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Record conflict: {exc}"}],
                        "isError": True,
                    },
                )
            except (ValueError, TypeError) as exc:
                return _jsonrpc_result(
                    req_id,
                    {
                        "content": [{"type": "text", "text": f"Invalid arguments: {exc}"}],
                        "isError": True,
                    },
                )
            except Timeout:
                return _jsonrpc_error(req_id, -32000, "Vault is busy; retry shortly")

            state.auth.store.record_auth_event(
                event_type="mcp_tool_call",
                actor=f"mcp:{client.app_id}",
                app_id=client.app_id,
                ip_address=ip_addr,
                user_agent=ua,
                detail=_summarize_tool_result(tool_name, result),
            )

            # Broadcast live SSE record updates & wake background embedding worker on MCP writes
            committed_id: str | None = None
            sse_action: str | None = None
            if tool_name == "add" and result.get("status") == "committed":
                committed_id = str(result.get("event_id") or "")
                sse_action = "created"
                state.notify_embedding_worker()
            elif tool_name == "update" and result.get("status") == "updated":
                committed_id = str(result.get("event_id") or "")
                sse_action = "updated"
                state.notify_embedding_worker()
            elif tool_name == "delete" and result.get("status") == "deleted":
                committed_id = str(result.get("tombstone_event_id") or "")
                sse_action = "deleted"

            if committed_id and sse_action:
                ver = int(result.get("archive_version") or state.index.get_active_version())
                ev = state.index.get_event(committed_id, archive_version=ver, max_privacy_level=PrivacyLevel.L0_LOCAL_ONLY)
                if ev is not None:
                    state.realtime.publish_record(
                        action=sse_action,
                        event=ev,
                        archive_version=ver,
                        serialize_for_app=serialize_record,
                    )

            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "structuredContent": result,
                    "isError": False,
                },
            )

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    @app.post("/mcp")
    async def mcp_http_post(
        request: Request,
        client: AppClientRecord = Depends(get_mcp_app),
    ) -> Response:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=_jsonrpc_error(None, -32700, "Parse error: invalid JSON"),
            )

        ip_addr = request.client.host if request.client else "unknown"
        ua = request.headers.get("user-agent", "")
        oauth_scopes = request.state.oauth_scopes

        if isinstance(body, list):
            if not body:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content=_jsonrpc_error(None, -32600, "Invalid Request: empty batch"),
                )

            def _run_batch() -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for item in body:
                    resp = _handle_one_message(item, client=client, oauth_scopes=oauth_scopes, ip_addr=ip_addr, ua=ua)
                    if resp is not None:
                        out.append(resp)
                return out

            responses = await run_in_threadpool(_run_batch)
            if not responses:
                return Response(status_code=status.HTTP_202_ACCEPTED)
            return JSONResponse(content=responses, headers={"Cache-Control": "no-store"})

        resp = await run_in_threadpool(
            _handle_one_message, body, client=client, oauth_scopes=oauth_scopes, ip_addr=ip_addr, ua=ua
        )
        if resp is None:
            return Response(status_code=status.HTTP_202_ACCEPTED)
        return JSONResponse(content=resp, headers={"Cache-Control": "no-store"})

    @app.get("/mcp")
    def mcp_http_get(_client: AppClientRecord = Depends(get_mcp_app)) -> Response:
        # Stateless Streamable HTTP MCP servers return 405 Method Not Allowed on GET
        return Response(
            status_code=status.HTTP_405_METHOD_NOT_ALLOWED,
            headers={"Allow": "POST, DELETE"},
        )

    @app.delete("/mcp")
    def mcp_http_delete(_client: AppClientRecord = Depends(get_mcp_app)) -> Response:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
