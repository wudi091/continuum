"""FastAPI route registration for Continuum Unified Auth & OAuth 2.1 + PKCE + DPoP."""

from __future__ import annotations

import os
from typing import Any, Callable
from urllib.parse import urlencode, urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from continuum.auth.service import (
    DEFAULT_ACCESS_TTL_SEC,
    DEFAULT_REFRESH_TTL_SEC,
    MAX_SERVICE_TOKEN_TTL_DAYS,
    OAUTH_SCOPES,
    AuthError,
)
from continuum.auth.store import to_iso, utcnow
from continuum.domain.models import AppClientRecord


# ---------------- Request Models ----------------


class SetupOwnerRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    display_name: str = Field(default="", max_length=120)
    password: str = Field(min_length=12, max_length=256)


class PasswordLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


class MfaLoginRequest(BaseModel):
    mfa_token: str = Field(min_length=1, max_length=256)
    totp_code: str | None = None
    recovery_code: str | None = None


class RecoveryLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    recovery_code: str = Field(min_length=8, max_length=64)


class AuthPolicyRequest(BaseModel):
    password_login_disabled: bool


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=12, max_length=256)


class TotpVerifyRequest(BaseModel):
    setup_id: str = Field(min_length=1, max_length=128)
    code: str = Field(min_length=6, max_length=12)


class PasswordConfirmRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)


class PasskeyRegisterOptionsRequest(BaseModel):
    label: str = Field(default="", max_length=80)


class PasskeyRegisterVerifyRequest(BaseModel):
    challenge_id: str = Field(min_length=1, max_length=128)
    label: str = Field(default="", max_length=80)
    raw_id: str = Field(min_length=1, max_length=2048)
    client_data_json: str = Field(min_length=1, max_length=16384)
    attestation_object: str = Field(min_length=1, max_length=32768)
    transports: list[str] = Field(default_factory=list)


class PasskeyLoginVerifyRequest(BaseModel):
    challenge_id: str = Field(min_length=1, max_length=128)
    credential_id: str = Field(min_length=1, max_length=2048)
    client_data_json: str = Field(min_length=1, max_length=16384)
    authenticator_data: str = Field(min_length=1, max_length=16384)
    signature: str = Field(min_length=1, max_length=4096)


class OAuthConsentDecisionRequest(BaseModel):
    approve: bool


class UpdateOAuthConfigRequest(BaseModel):
    redirect_uris: list[str] = Field(default_factory=list)
    require_dpop: bool = True
    access_token_ttl_sec: int = Field(default=DEFAULT_ACCESS_TTL_SEC, ge=60, le=3600)
    refresh_token_ttl_sec: int = Field(default=DEFAULT_REFRESH_TTL_SEC, ge=300, le=90 * 86400)


class CreateServiceTokenRequest(BaseModel):
    label: str = Field(min_length=1, max_length=80)
    expires_in_days: int = Field(default=30, ge=1, le=MAX_SERVICE_TOKEN_TTL_DAYS)


# ---------------- Helpers ----------------


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _client_ua(request: Request) -> str:
    return request.headers.get("user-agent", "")


def _trust_proxy_headers() -> bool:
    return os.environ.get("CONTINUUM_TRUST_PROXY_HEADERS", "0").strip().lower() in {"1", "true", "yes"}


def _request_origin_and_rp(request: Request) -> tuple[str, str]:
    parsed = urlsplit(str(request.base_url))
    scheme = parsed.scheme or "http"
    netloc = parsed.netloc
    host = parsed.hostname or "localhost"

    if _trust_proxy_headers():
        xf_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        xf_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
        if xf_proto in {"http", "https"}:
            scheme = xf_proto
        if xf_host:
            netloc = xf_host
            host = urlsplit(f"{scheme}://{xf_host}").hostname or host

    default_origin = f"{scheme}://{netloc}"
    origin = (os.environ.get("CONTINUUM_ORIGIN") or "").strip().rstrip("/") or default_origin
    rp_id = (os.environ.get("CONTINUUM_RP_ID") or "").strip() or (urlsplit(origin).hostname or host)
    return origin, rp_id


def _request_public_url(request: Request) -> str:
    origin, _ = _request_origin_and_rp(request)
    # DPoP signs the request target before ASGI decodes path escapes.
    raw_path = request.scope.get("raw_path")
    path = raw_path.decode("latin-1") if raw_path else request.url.path or "/"
    query = f"?{request.url.query}" if request.url.query else ""
    return f"{origin}{path}{query}"


def _raise_http_from_auth_error(exc: AuthError) -> None:
    headers = {"Cache-Control": "no-store"}
    if exc.www_authenticate:
        headers["WWW-Authenticate"] = exc.www_authenticate
    raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers) from exc


def _oauth_error_response(exc: AuthError) -> JSONResponse:
    headers = {"Cache-Control": "no-store", "Pragma": "no-cache"}
    if exc.www_authenticate:
        headers["WWW-Authenticate"] = exc.www_authenticate
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.oauth_error or "invalid_request",
            "error_description": exc.message,
        },
        headers=headers,
    )


def register_auth_routes(
    app: FastAPI,
    state: Any,
    *,
    require_admin: Callable[..., AppClientRecord],
    set_session_cookie: Callable[[Response, Request, str], None],
    clear_session_cookie: Callable[[Response, Request], None],
    validate_app_id: Callable[[str, str], str],
) -> None:
    """Register all Unified Auth, Passkey/WebAuthn, TOTP, Session, and OAuth 2.1 + DPoP routes."""

    # -------- 1. Public Auth Discovery & Setup / Login --------

    @app.get("/.well-known/oauth-authorization-server")
    def oauth_metadata(request: Request) -> dict[str, Any]:
        origin, _ = _request_origin_and_rp(request)
        return {
            "issuer": origin,
            "authorization_endpoint": f"{origin}/oauth/authorize",
            "token_endpoint": f"{origin}/oauth/token",
            "revocation_endpoint": f"{origin}/oauth/revoke",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_methods_supported": ["none"],
            "code_challenge_methods_supported": ["S256"],
            "dpop_signing_alg_values_supported": ["ES256", "EdDSA", "RS256"],
            "scopes_supported": list(OAUTH_SCOPES),
        }

    @app.get("/v1/auth/state")
    def auth_public_state(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        origin, rp_id = _request_origin_and_rp(request)
        info = state.auth.get_public_auth_state()
        cookie_val = request.cookies.get("continuum_session")
        info["authenticated"] = bool(cookie_val and state.auth.authenticate_browser_session(cookie_val))
        info["rp_id"] = rp_id
        info["origin"] = origin
        info["https"] = origin.startswith("https://")
        info["trust_proxy_headers"] = _trust_proxy_headers()
        return info

    @app.post("/v1/auth/setup", status_code=status.HTTP_201_CREATED)
    def setup_owner(req: SetupOwnerRequest, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            res = state.auth.setup_owner(
                username=req.username,
                display_name=req.display_name,
                password=req.password,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

        set_session_cookie(response, request, res["session_cookie"])
        return {
            "owner": res["owner"],
            "recovery_codes": res["recovery_codes"],
            "csrf_token": res["session"]["csrf_token"],
            "session_id": res["session"]["session_id"],
        }

    @app.post("/v1/auth/login/password")
    def login_password(req: PasswordLoginRequest, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            res = state.auth.login_with_password(
                username=req.username,
                password=req.password,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

        if res["mfa_required"]:
            return {"mfa_required": True, "mfa_token": res["mfa_token"]}

        set_session_cookie(response, request, res["session_cookie"])
        return {
            "mfa_required": False,
            "authenticated": True,
            "csrf_token": res["session"]["csrf_token"],
            "session_id": res["session"]["session_id"],
            "owner": state.auth.get_owner_profile(),
        }

    @app.post("/v1/auth/login/mfa")
    def login_mfa(req: MfaLoginRequest, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            res = state.auth.verify_mfa_login(
                mfa_token=req.mfa_token,
                totp_code=req.totp_code,
                recovery_code=req.recovery_code,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

        set_session_cookie(response, request, res["session_cookie"])
        return {
            "authenticated": True,
            "csrf_token": res["session"]["csrf_token"],
            "session_id": res["session"]["session_id"],
            "owner": state.auth.get_owner_profile(),
        }

    @app.post("/v1/auth/login/recovery")
    def login_recovery(req: RecoveryLoginRequest, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            res = state.auth.login_with_recovery_code(
                username=req.username,
                recovery_code=req.recovery_code,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

        set_session_cookie(response, request, res["session_cookie"])
        return {
            "authenticated": True,
            "csrf_token": res["session"]["csrf_token"],
            "session_id": res["session"]["session_id"],
            "owner": state.auth.get_owner_profile(),
        }

    @app.post("/v1/auth/passkeys/login/options")
    def passkey_login_options(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        origin, rp_id = _request_origin_and_rp(request)
        try:
            return state.auth.begin_passkey_login(rp_id=rp_id, origin=origin)
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.post("/v1/auth/passkeys/login/verify")
    def passkey_login_verify(req: PasskeyLoginVerifyRequest, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            res = state.auth.finish_passkey_login(
                challenge_id=req.challenge_id,
                credential_id=req.credential_id,
                client_data_b64=req.client_data_json,
                authenticator_data_b64=req.authenticator_data,
                signature_b64=req.signature,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

        set_session_cookie(response, request, res["session_cookie"])
        return {
            "authenticated": True,
            "csrf_token": res["session"]["csrf_token"],
            "session_id": res["session"]["session_id"],
            "owner": state.auth.get_owner_profile(),
        }

    # -------- 2. Authenticated Owner Security Management --------

    @app.get("/v1/auth/me")
    def auth_me(
        request: Request,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        sess = getattr(request.state, "browser_session", None)
        return {
            "authenticated": True,
            "auth_mode": "cookie" if sess else "bootstrap_token",
            "session_id": sess["session_id"] if sess else None,
            "csrf_token": sess["csrf_token"] if sess else None,
            "auth_method": sess["auth_method"] if sess else "bootstrap_token",
            "owner": state.auth.get_owner_profile(),
        }

    @app.post("/v1/auth/logout")
    def auth_logout(
        request: Request,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        sess = getattr(request.state, "browser_session", None)
        if sess:
            state.auth.logout_browser_session(
                str(sess["session_id"]),
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        clear_session_cookie(response, request)
        return {"logged_out": True}

    @app.post("/v1/auth/password")
    def auth_change_password(
        req: ChangePasswordRequest,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        sess = getattr(request.state, "browser_session", None)
        try:
            state.auth.change_password(
                current_password=req.current_password,
                new_password=req.new_password,
                keep_session_id=str(sess["session_id"]) if sess else None,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)
        return {"changed": True}

    @app.put("/v1/auth/policy")
    def auth_update_policy(
        req: AuthPolicyRequest,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            return state.auth.set_passkey_only_mode(
                enabled=req.password_login_disabled,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.post("/v1/auth/totp/setup")
    def auth_totp_setup(
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            return state.auth.begin_totp_setup()
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.post("/v1/auth/totp/verify")
    def auth_totp_verify(
        req: TotpVerifyRequest,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            return state.auth.confirm_totp_setup(
                setup_id=req.setup_id,
                code=req.code,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.post("/v1/auth/totp/disable")
    def auth_totp_disable(
        req: PasswordConfirmRequest,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            return state.auth.disable_totp(
                current_password=req.current_password,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.post("/v1/auth/recovery-codes/regenerate")
    def auth_regenerate_recovery_codes(
        req: PasswordConfirmRequest,
        request: Request,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            codes = state.auth.regenerate_recovery_codes(
                current_password=req.current_password,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)
        return {"recovery_codes": codes}

    # -------- 3. Passkeys Management --------

    @app.get("/v1/auth/passkeys")
    def list_passkeys(_admin: AppClientRecord = Depends(require_admin)) -> dict[str, Any]:
        items = state.auth.list_passkeys_public()
        return {"count": len(items), "passkeys": items}

    @app.post("/v1/auth/passkeys/register/options")
    def passkey_register_options(
        req: PasskeyRegisterOptionsRequest,
        request: Request,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        origin, rp_id = _request_origin_and_rp(request)
        try:
            return state.auth.begin_passkey_registration(rp_id=rp_id, origin=origin, label=req.label)
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.post("/v1/auth/passkeys/register/verify", status_code=status.HTTP_201_CREATED)
    def passkey_register_verify(
        req: PasskeyRegisterVerifyRequest,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            pk = state.auth.finish_passkey_registration(
                challenge_id=req.challenge_id,
                label=req.label,
                raw_id_b64=req.raw_id,
                client_data_b64=req.client_data_json,
                attestation_object_b64=req.attestation_object,
                transports=req.transports,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)
        return {"passkey": pk}

    @app.delete("/v1/auth/passkeys/{credential_id}")
    def delete_passkey(
        credential_id: str,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        try:
            deleted = state.auth.delete_passkey(
                credential_id,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)
        if not deleted:
            raise HTTPException(status_code=404, detail="Passkey not found")
        return {"deleted": True, "credential_id": credential_id}

    # -------- 4. Active Sessions, OAuth Grants & Security Audit --------

    @app.get("/v1/auth/sessions")
    def list_sessions(
        request: Request,
        include_revoked: bool = Query(default=False),
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        now_iso = to_iso(utcnow())
        cur_sess = getattr(request.state, "browser_session", None)
        cur_id = str(cur_sess["session_id"]) if cur_sess else None
        browser_sessions = state.auth.store.list_browser_sessions(now_iso=now_iso)
        for s in browser_sessions:
            s["is_current"] = s["session_id"] == cur_id
        oauth_sessions = state.auth.store.list_oauth_families(include_revoked=include_revoked)
        return {
            "browser_sessions": browser_sessions,
            "oauth_sessions": oauth_sessions,
        }

    @app.delete("/v1/auth/sessions/{session_id}")
    def revoke_browser_session(
        session_id: str,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        now_iso = to_iso(utcnow())
        if not state.auth.store.revoke_browser_session(session_id, now_iso=now_iso):
            raise HTTPException(status_code=404, detail="Session not found")
        state.auth.store.record_auth_event(
            event_type="session_revoked",
            actor="owner",
            ip_address=_client_ip(request),
            user_agent=_client_ua(request),
            detail={"session_id": session_id},
            now_iso=now_iso,
        )
        return {"revoked": True, "session_id": session_id}

    @app.delete("/v1/auth/oauth-sessions/{family_id}")
    def revoke_oauth_session(
        family_id: str,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        now_iso = to_iso(utcnow())
        if not state.auth.store.revoke_oauth_family(family_id, reason="user_revoked", now_iso=now_iso):
            raise HTTPException(status_code=404, detail="OAuth session not found")
        state.auth.store.record_auth_event(
            event_type="oauth_session_revoked",
            actor="owner",
            ip_address=_client_ip(request),
            user_agent=_client_ua(request),
            detail={"family_id": family_id},
            now_iso=now_iso,
        )
        return {"revoked": True, "family_id": family_id}

    @app.post("/v1/auth/sessions/revoke-all")
    def revoke_all_sessions(
        request: Request,
        include_current: bool = Query(default=False),
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        now_iso = to_iso(utcnow())
        cur_sess = getattr(request.state, "browser_session", None)
        keep_id = None if include_current or cur_sess is None else str(cur_sess["session_id"])
        counts = state.auth.store.revoke_all_sessions_and_tokens(keep_session_id=keep_id, now_iso=now_iso)
        state.auth.store.record_auth_event(
            event_type="all_sessions_revoked",
            actor="owner",
            ip_address=_client_ip(request),
            user_agent=_client_ua(request),
            detail=counts,
            now_iso=now_iso,
        )
        return counts

    @app.get("/v1/auth/events")
    def list_auth_events(
        limit: int = Query(default=100, ge=1, le=500),
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        events = state.auth.store.list_auth_events(limit=limit)
        return {"count": len(events), "events": events}

    # -------- 5. Per-App OAuth Config & Expiring Service Tokens --------

    @app.put("/v1/apps/{app_id}/oauth")
    def configure_app_oauth(
        app_id: str,
        req: UpdateOAuthConfigRequest,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        clean_id = validate_app_id(app_id, "app_id")
        target = state.index.get_app_client(clean_id)
        if target is None or target.revoked_at is not None:
            raise HTTPException(status_code=404, detail=f"Active app not found: {clean_id}")
        try:
            cfg = state.auth.configure_oauth_client(
                app_id=clean_id,
                redirect_uris=req.redirect_uris,
                require_dpop=req.require_dpop,
                access_token_ttl_sec=req.access_token_ttl_sec,
                refresh_token_ttl_sec=req.refresh_token_ttl_sec,
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)
        return {"oauth": cfg}

    @app.get("/v1/apps/{app_id}/tokens")
    def list_app_service_tokens(
        app_id: str,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        clean_id = validate_app_id(app_id, "app_id")
        if state.index.get_app_client(clean_id) is None:
            raise HTTPException(status_code=404, detail=f"App not found: {clean_id}")
        tokens = state.auth.store.list_service_tokens(app_id=clean_id, include_revoked=True)
        return {"count": len(tokens), "tokens": tokens}

    @app.post("/v1/apps/{app_id}/tokens", status_code=status.HTTP_201_CREATED)
    def create_app_service_token(
        app_id: str,
        req: CreateServiceTokenRequest,
        request: Request,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        clean_id = validate_app_id(app_id, "app_id")
        target = state.index.get_app_client(clean_id)
        if target is None or target.revoked_at is not None:
            raise HTTPException(status_code=404, detail=f"Active app not found: {clean_id}")
        if clean_id == "admin":
            raise HTTPException(status_code=400, detail="Cannot mint static service tokens for admin")
        try:
            return state.auth.issue_service_token(
                app_id=clean_id,
                label=req.label,
                expires_in_days=req.expires_in_days,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    @app.delete("/v1/apps/{app_id}/tokens/{token_id}")
    def revoke_app_service_token(
        app_id: str,
        token_id: str,
        request: Request,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        clean_id = validate_app_id(app_id, "app_id")
        now_iso = to_iso(utcnow())
        if not state.auth.store.revoke_service_token(token_id, app_id=clean_id, now_iso=now_iso):
            raise HTTPException(status_code=404, detail="Service token not found")
        state.auth.store.record_auth_event(
            event_type="service_token_revoked",
            actor="owner",
            app_id=clean_id,
            ip_address=_client_ip(request),
            user_agent=_client_ua(request),
            detail={"token_id": token_id},
            now_iso=now_iso,
        )
        return {"revoked": True, "token_id": token_id}

    # -------- 6. OAuth 2.1 Authorization, Consent, Token & Revoke Endpoints --------

    @app.get("/oauth/authorize")
    def oauth_authorize(
        response_type: str = Query(...),
        client_id: str = Query(...),
        redirect_uri: str = Query(...),
        code_challenge: str = Query(...),
        code_challenge_method: str = Query(default="S256"),
        state_param: str = Query(default="", alias="state"),
        scope: str = Query(default=""),
        dpop_jkt: str | None = Query(default=None),
    ) -> Response:
        if response_type != "code":
            return JSONResponse(
                status_code=400,
                content={"error": "unsupported_response_type", "error_description": "Only response_type=code is supported"},
                headers={"Cache-Control": "no-store"},
            )
        clean_id = client_id.strip()
        target = state.index.get_app_client(clean_id)
        if target is None or target.revoked_at is not None:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_client", "error_description": f"Active app not found: {clean_id}"},
                headers={"Cache-Control": "no-store"},
            )
        try:
            consent_id = state.auth.create_oauth_consent(
                app_id=clean_id,
                redirect_uri=redirect_uri,
                code_challenge=code_challenge,
                code_challenge_method=code_challenge_method,
                state=state_param,
                scope=scope,
                dpop_jkt=dpop_jkt,
            )
        except AuthError as exc:
            return _oauth_error_response(exc)

        return RedirectResponse(
            url=f"/admin/?{urlencode({'oauth_consent': consent_id})}",
            status_code=status.HTTP_302_FOUND,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/v1/auth/oauth/consent/{consent_id}")
    def get_oauth_consent(
        consent_id: str,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            consent = state.auth.get_oauth_consent(consent_id)
        except AuthError as exc:
            _raise_http_from_auth_error(exc)
        target = state.index.get_app_client(str(consent["app_id"]))
        if target is None or target.revoked_at is not None:
            raise HTTPException(status_code=404, detail="App is no longer active")
        consent["app"] = target.model_dump(mode="json")
        return consent

    @app.post("/v1/auth/oauth/consent/{consent_id}")
    def resolve_oauth_consent(
        consent_id: str,
        req: OAuthConsentDecisionRequest,
        request: Request,
        response: Response,
        _admin: AppClientRecord = Depends(require_admin),
    ) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        sess = getattr(request.state, "browser_session", None)
        session_id = str(sess["session_id"]) if sess else "bootstrap"
        try:
            return state.auth.resolve_oauth_consent(
                consent_id=consent_id,
                approve=req.approve,
                session_id=session_id,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        except AuthError as exc:
            _raise_http_from_auth_error(exc)

    async def _parse_oauth_body(request: Request) -> dict[str, str]:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            raw = await request.json()
            if not isinstance(raw, dict):
                return {}
            return {str(k): str(v) for k, v in raw.items() if v is not None}
        form = await request.form()
        return {str(k): str(v) for k, v in form.items()}

    @app.post("/oauth/token")
    async def oauth_token(request: Request) -> JSONResponse:
        params = await _parse_oauth_body(request)
        grant_type = params.get("grant_type", "").strip()
        client_id = params.get("client_id", "").strip()
        dpop_header = request.headers.get("dpop")
        req_url = _request_public_url(request)

        target = state.index.get_app_client(client_id) if client_id else None
        if target is None or target.revoked_at is not None:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid_client", "error_description": "Unknown or revoked client_id"},
                headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
            )

        try:
            if grant_type == "authorization_code":
                result = state.auth.exchange_authorization_code(
                    client_id=client_id,
                    code=params.get("code", ""),
                    redirect_uri=params.get("redirect_uri", ""),
                    code_verifier=params.get("code_verifier", ""),
                    dpop_header=dpop_header,
                    request_url=req_url,
                    ip_address=_client_ip(request),
                    user_agent=_client_ua(request),
                )
            elif grant_type == "refresh_token":
                result = state.auth.exchange_refresh_token(
                    client_id=client_id,
                    refresh_token=params.get("refresh_token", ""),
                    dpop_header=dpop_header,
                    request_url=req_url,
                    ip_address=_client_ip(request),
                    user_agent=_client_ua(request),
                )
            else:
                return JSONResponse(
                    status_code=400,
                    content={"error": "unsupported_grant_type", "error_description": f"Unsupported grant_type: {grant_type}"},
                    headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
                )
        except AuthError as exc:
            return _oauth_error_response(exc)

        return JSONResponse(
            status_code=200,
            content=result,
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        )

    @app.post("/oauth/revoke")
    async def oauth_revoke(request: Request) -> JSONResponse:
        params = await _parse_oauth_body(request)
        token = params.get("token", "").strip()
        if token:
            state.auth.revoke_oauth_token(
                token=token,
                ip_address=_client_ip(request),
                user_agent=_client_ua(request),
            )
        # RFC 7009 §2.2: always return 200 OK without revealing token validity
        return JSONResponse(status_code=200, content={"revoked": True}, headers={"Cache-Control": "no-store"})
