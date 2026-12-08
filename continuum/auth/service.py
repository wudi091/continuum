"""Unified Auth orchestration service for Continuum.

Combines:
- Owner identity (Argon2id + Passkeys/WebAuthn + RFC 6238 TOTP + Recovery Codes)
- Admin/SSO browser sessions (HttpOnly opaque Cookie + CSRF token)
- OAuth 2.1 Authorization Server (PKCE S256 mandatory, Refresh Token Rotation with
  Reuse Family Revocation, Auth Code Replay Family Revocation, RFC 9449 DPoP binding)
- Scoped expiring Service Tokens for headless MCP / CLI / automation
"""

from __future__ import annotations

import secrets
import sqlite3
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit, urlunsplit

from continuum.auth.crypto import (
    COSE_ALG_EDDSA,
    COSE_ALG_ES256,
    COSE_ALG_RS256,
    AuthCryptoError,
    WebAuthnCloneError,
    b64url_encode,
    generate_recovery_codes,
    generate_totp_secret,
    hash_password,
    hash_secret,
    normalize_recovery_code,
    totp_provisioning_uri,
    validate_pkce_challenge,
    verify_dpop_proof,
    verify_password,
    verify_pkce_s256,
    verify_totp_code,
    verify_webauthn_assertion,
    verify_webauthn_registration,
)
from continuum.auth.store import AuthStore, to_iso, utcnow

SESSION_TTL_HOURS = 24 * 7  # 7 days absolute max
CHALLENGE_TTL_SECONDS = 120
MFA_STEP_TTL_SECONDS = 300
OAUTH_CONSENT_TTL_SECONDS = 600
OAUTH_AUTH_CODE_TTL_SECONDS = 60
DPOP_JTI_CACHE_TTL_SECONDS = 180
DEFAULT_ACCESS_TTL_SEC = 900  # 15 minutes
DEFAULT_REFRESH_TTL_SEC = 2592000  # 30 days
MAX_SERVICE_TOKEN_TTL_DAYS = 365
OAUTH_SCOPES = ("records:read", "records:write", "kv", "blobs", "search")


@dataclass(frozen=True)
class TokenGrant:
    app_id: str
    scopes: frozenset[str] | None = None

    @classmethod
    def from_oauth(cls, token: dict[str, Any]) -> TokenGrant:
        return cls(str(token["app_id"]), frozenset(str(token["scope"] or "").split() or OAUTH_SCOPES))


class AuthError(Exception):
    """Structured authentication / authorization error mapped cleanly to HTTP responses."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 401,
        oauth_error: str | None = None,
        www_authenticate: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.oauth_error = oauth_error
        self.www_authenticate = www_authenticate


def validate_redirect_uri(uri: str) -> str:
    """Strictly validate an OAuth 2.1 redirect URI (no wildcards, no fragments, safe schemes)."""
    cleaned = (uri or "").strip()
    if not cleaned or len(cleaned) > 2048:
        raise AuthError("redirect_uri 不能为空且长度不能超过 2048。", status_code=422, oauth_error="invalid_request")
    if "*" in cleaned:
        raise AuthError("redirect_uri 禁止使用通配符。", status_code=422, oauth_error="invalid_request")
    parsed = urlsplit(cleaned)
    if parsed.fragment:
        raise AuthError("redirect_uri 禁止包含 URL fragment (#)。", status_code=422, oauth_error="invalid_request")
    scheme = parsed.scheme.lower()
    if not scheme or scheme in {"javascript", "data", "vbscript", "file", "blob", "about"}:
        raise AuthError(f"不安全的 redirect_uri 协议: {scheme or '(empty)'}", status_code=422, oauth_error="invalid_request")
    if scheme == "http":
        host = (parsed.hostname or "").lower()
        if host not in {"localhost", "127.0.0.1", "::1"}:
            raise AuthError(
                "明文 http redirect_uri 仅允许用于本机回路 (localhost / 127.0.0.1 / ::1)，远程回调必须使用 https。",
                status_code=422,
                oauth_error="invalid_request",
            )
    elif scheme == "https":
        if not parsed.hostname:
            raise AuthError("https redirect_uri 必须包含有效主机名。", status_code=422, oauth_error="invalid_request")
    return cleaned


class UnifiedAuthService:
    """High-level Unified Auth service backed by isolated `auth/auth.db`."""

    def __init__(self, data_root: Path) -> None:
        self.store = AuthStore(data_root / "auth" / "auth.db")

    def close(self) -> None:
        self.store.close()

    # ---------------- Status & First-Run Owner Setup ----------------

    def get_public_auth_state(self) -> dict[str, Any]:
        owner = self.store.get_owner()
        passkeys = self.store.list_passkeys() if owner else []
        return {
            "setup_required": owner is None,
            "has_passkeys": len(passkeys) > 0,
            "passkey_count": len(passkeys),
            "totp_enabled": bool(owner["totp_enabled"]) if owner else False,
            "password_login_disabled": bool(owner["password_login_disabled"]) if owner else False,
            "username": str(owner["username"]) if owner else None,
            "display_name": str(owner["display_name"]) if owner else None,
        }

    def setup_owner(
        self,
        *,
        username: str,
        display_name: str,
        password: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        clean_user = (username or "").strip()
        clean_name = (display_name or "").strip() or clean_user
        if not clean_user or len(clean_user) > 120:
            raise AuthError("用户名不能为空且不能超过 120 个字符。", status_code=422)
        try:
            pw_hash = hash_password(password)
        except AuthCryptoError as exc:
            raise AuthError(str(exc), status_code=422) from exc

        now = utcnow()
        now_iso = to_iso(now)
        raw_codes = generate_recovery_codes(8)
        hashed_codes = [
            (f"rc_{secrets.token_hex(6)}", hash_secret(normalize_recovery_code(c), domain="continuum.recovery.v1"))
            for c in raw_codes
        ]
        created = self.store.create_owner_atomic(
            username=clean_user,
            display_name=clean_name,
            password_hash=pw_hash,
            recovery_code_hashes=hashed_codes,
            now_iso=now_iso,
        )
        if not created:
            raise AuthError("管理员账号已初始化，禁止重复初始化。", status_code=403)

        self.store.record_auth_event(
            event_type="owner_setup",
            actor=f"owner:{clean_user}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"recovery_codes_issued": len(raw_codes)},
            now_iso=now_iso,
        )
        session, raw_cookie = self._mint_browser_session(
            token_version=1,
            auth_method="password",
            ip_address=ip_address,
            user_agent=user_agent,
            now=now,
        )
        return {
            "owner": self.get_owner_profile(),
            "recovery_codes": raw_codes,
            "session": session,
            "session_cookie": raw_cookie,
        }

    def get_owner_profile(self) -> dict[str, Any]:
        owner = self.store.get_owner()
        if owner is None:
            return {"setup_required": True}
        passkeys = self.store.list_passkeys()
        return {
            "setup_required": False,
            "username": str(owner["username"]),
            "display_name": str(owner["display_name"]),
            "totp_enabled": bool(owner["totp_enabled"]),
            "password_login_disabled": bool(owner["password_login_disabled"]),
            "passkey_count": len(passkeys),
            "unused_recovery_codes": self.store.count_unused_recovery_codes(),
            "created_at": str(owner["created_at"]),
            "updated_at": str(owner["updated_at"]),
        }

    # ---------------- Browser Session Helpers ----------------

    def _mint_browser_session(
        self,
        *,
        token_version: int,
        auth_method: str,
        ip_address: str,
        user_agent: str,
        now=None,
    ) -> tuple[dict[str, Any], str]:
        ts = now or utcnow()
        raw_secret = f"cnt_sess_{secrets.token_urlsafe(32)}"
        session_id = f"ses_{secrets.token_hex(12)}"
        csrf_token = secrets.token_urlsafe(32)
        record = self.store.create_browser_session(
            session_id=session_id,
            token_hash=hash_secret(raw_secret, domain="continuum.session.v1"),
            csrf_token=csrf_token,
            token_version=token_version,
            auth_method=auth_method,
            user_agent=user_agent,
            ip_address=ip_address,
            now_iso=to_iso(ts),
            expires_at_iso=to_iso(ts + timedelta(hours=SESSION_TTL_HOURS)),
        )
        return record, raw_secret

    def authenticate_browser_session(self, raw_cookie: str) -> dict[str, Any] | None:
        if not raw_cookie or not raw_cookie.strip():
            return None
        now_iso = to_iso(utcnow())
        session = self.store.get_active_browser_session(
            hash_secret(raw_cookie.strip(), domain="continuum.session.v1"),
            now_iso=now_iso,
        )
        if session is not None:
            self.store.touch_browser_session(str(session["session_id"]), now_iso=now_iso)
        return session

    def logout_browser_session(self, session_id: str, *, ip_address: str = "", user_agent: str = "") -> None:
        now_iso = to_iso(utcnow())
        self.store.revoke_browser_session(session_id, now_iso=now_iso)
        self.store.record_auth_event(
            event_type="logout",
            actor="owner",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"session_id": session_id},
            now_iso=now_iso,
        )

    # ---------------- Password + TOTP + Recovery Code Login ----------------

    def login_with_password(
        self,
        *,
        username: str,
        password: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        bucket = f"pw:{ip_address or 'local'}"
        locked_until = self.store.check_rate_limit(bucket, now_iso=now_iso)
        if locked_until:
            raise AuthError(f"登录尝试过于频繁，请于 {locked_until} 后再试。", status_code=429)

        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("尚未初始化管理员账号，请先完成首次配置。", status_code=403)
        if owner["password_login_disabled"]:
            self.store.record_auth_event(
                event_type="password_login_blocked",
                actor=f"username:{(username or '').strip()[:64]}",
                ip_address=ip_address,
                user_agent=user_agent,
                now_iso=now_iso,
            )
            raise AuthError("当前已开启「仅 Passkey 登录」模式，请使用 Passkey 或一次性应急恢复码登录。", status_code=403)

        user_ok = (username or "").strip().lower() == str(owner["username"]).strip().lower()
        pw_ok, needs_rehash = verify_password(str(owner["password_hash"]), password or "")
        if not (user_ok and pw_ok):
            count, new_lock = self.store.record_auth_failure(bucket, now_dt=now)
            self.store.record_auth_event(
                event_type="login_locked" if new_lock else "login_failed",
                actor=f"username:{(username or '').strip()[:64]}",
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"failed_count": count, "locked_until": new_lock},
                now_iso=now_iso,
            )
            if new_lock:
                raise AuthError("连续多次密码错误，账号登录已临时锁定。", status_code=429)
            raise AuthError("用户名或密码错误。", status_code=401)

        if needs_rehash:
            self.store.update_owner_password(
                password_hash=hash_password(password),
                bump_token_version=False,
                keep_session_id=None,
                now_iso=now_iso,
            )

        self.store.clear_rate_limit(bucket)

        if owner["totp_enabled"]:
            mfa_token = f"mfa_{secrets.token_urlsafe(24)}"
            self.store.create_challenge(
                challenge_id=mfa_token,
                purpose="mfa_step",
                challenge_b64="",
                payload={"token_version": int(owner["token_version"])},
                expires_at_iso=to_iso(now + timedelta(seconds=MFA_STEP_TTL_SECONDS)),
                now_iso=now_iso,
            )
            return {"mfa_required": True, "mfa_token": mfa_token}

        session, raw_cookie = self._mint_browser_session(
            token_version=int(owner["token_version"]),
            auth_method="password",
            ip_address=ip_address,
            user_agent=user_agent,
            now=now,
        )
        self.store.record_auth_event(
            event_type="login_password",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"session_id": session["session_id"]},
            now_iso=now_iso,
        )
        return {"mfa_required": False, "session": session, "session_cookie": raw_cookie}

    def verify_mfa_login(
        self,
        *,
        mfa_token: str,
        totp_code: str | None = None,
        recovery_code: str | None = None,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        bucket = f"mfa:{ip_address or 'local'}"
        locked_until = self.store.check_rate_limit(bucket, now_iso=now_iso)
        if locked_until:
            raise AuthError(f"二步验证尝试过于频繁，请于 {locked_until} 后再试。", status_code=429)

        pending = self.store.peek_challenge(mfa_token, purpose="mfa_step", now_iso=now_iso)
        if pending is None:
            raise AuthError("二步验证会话已过期，请重新输入密码。", status_code=401)

        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)

        auth_method = "password+totp"
        used_recovery = False

        if recovery_code and recovery_code.strip():
            norm = normalize_recovery_code(recovery_code)
            code_hash = hash_secret(norm, domain="continuum.recovery.v1")
            if not self.store.consume_recovery_code(code_hash, now_iso):
                self.store.record_auth_failure(bucket, now_dt=now)
                self.store.record_auth_event(
                    event_type="login_failed",
                    actor=f"owner:{owner['username']}",
                    ip_address=ip_address,
                    user_agent=user_agent,
                    detail={"stage": "recovery_code"},
                    now_iso=now_iso,
                )
                raise AuthError("恢复码无效或已被使用。", status_code=401)
            auth_method = "recovery_code"
            used_recovery = True
        else:
            if not owner["totp_enabled"] or not owner["totp_secret"]:
                raise AuthError("TOTP 未启用。", status_code=400)
            matched_step = verify_totp_code(
                str(owner["totp_secret"]),
                totp_code or "",
                last_used_step=owner["totp_last_step"],
            )
            if matched_step is None or not self.store.claim_totp_step(matched_step):
                self.store.record_auth_failure(bucket, now_dt=now)
                self.store.record_auth_event(
                    event_type="login_failed",
                    actor=f"owner:{owner['username']}",
                    ip_address=ip_address,
                    user_agent=user_agent,
                    detail={"stage": "totp"},
                    now_iso=now_iso,
                )
                raise AuthError("动态验证码无效、已过期或已被使用。", status_code=401)

        if self.store.consume_challenge(mfa_token, purpose="mfa_step", now_iso=now_iso) is None:
            raise AuthError("二步验证会话已被使用或已过期。", status_code=401)

        self.store.clear_rate_limit(bucket)
        session, raw_cookie = self._mint_browser_session(
            token_version=int(owner["token_version"]),
            auth_method=auth_method,
            ip_address=ip_address,
            user_agent=user_agent,
            now=now,
        )
        self.store.record_auth_event(
            event_type="recovery_code_used" if used_recovery else "login_password_totp",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"session_id": session["session_id"]},
            now_iso=now_iso,
        )
        return {"session": session, "session_cookie": raw_cookie}

    def login_with_recovery_code(
        self,
        *,
        username: str,
        recovery_code: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        """Direct emergency recovery login (used when Passkey-only mode is enabled and devices are unavailable)."""
        now = utcnow()
        now_iso = to_iso(now)
        bucket = f"rc:{ip_address or 'local'}"
        locked_until = self.store.check_rate_limit(bucket, now_iso=now_iso)
        if locked_until:
            raise AuthError(f"恢复码尝试过于频繁，请于 {locked_until} 后再试。", status_code=429)

        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("尚未初始化管理员账号。", status_code=403)

        user_ok = (username or "").strip().lower() == str(owner["username"]).strip().lower()
        norm = normalize_recovery_code(recovery_code)
        code_hash = hash_secret(norm, domain="continuum.recovery.v1")
        if not (user_ok and norm and self.store.consume_recovery_code(code_hash, now_iso)):
            count, new_lock = self.store.record_auth_failure(bucket, now_dt=now)
            self.store.record_auth_event(
                event_type="login_locked" if new_lock else "login_failed",
                actor=f"username:{(username or '').strip()[:64]}",
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"stage": "direct_recovery_code", "failed_count": count},
                now_iso=now_iso,
            )
            if new_lock:
                raise AuthError("连续多次恢复码错误，已临时锁定。", status_code=429)
            raise AuthError("账号或恢复码无效（或该恢复码已被使用）。", status_code=401)

        self.store.clear_rate_limit(bucket)
        session, raw_cookie = self._mint_browser_session(
            token_version=int(owner["token_version"]),
            auth_method="recovery_code",
            ip_address=ip_address,
            user_agent=user_agent,
            now=now,
        )
        self.store.record_auth_event(
            event_type="recovery_login_used",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"session_id": session["session_id"]},
            now_iso=now_iso,
        )
        return {"session": session, "session_cookie": raw_cookie}

    def set_passkey_only_mode(
        self,
        *,
        enabled: bool,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)
        if enabled and len(self.store.list_passkeys()) == 0:
            raise AuthError("请先至少绑定 1 个 Passkey 后再开启「仅 Passkey 登录」模式。", status_code=422)
        now_iso = to_iso(utcnow())
        self.store.set_password_login_disabled(enabled, now_iso=now_iso)
        self.store.record_auth_event(
            event_type="passkey_only_enabled" if enabled else "passkey_only_disabled",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            now_iso=now_iso,
        )
        return {"password_login_disabled": enabled}

    def change_password(
        self,
        *,
        current_password: str,
        new_password: str,
        keep_session_id: str | None,
        ip_address: str = "",
        user_agent: str = "",
    ) -> None:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)
        ok, _ = verify_password(str(owner["password_hash"]), current_password or "")
        if not ok:
            raise AuthError("当前密码不正确。", status_code=401)
        try:
            new_hash = hash_password(new_password)
        except AuthCryptoError as exc:
            raise AuthError(str(exc), status_code=422) from exc

        now_iso = to_iso(utcnow())
        self.store.update_owner_password(
            password_hash=new_hash,
            bump_token_version=True,
            keep_session_id=keep_session_id,
            now_iso=now_iso,
        )
        self.store.record_auth_event(
            event_type="password_changed",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"other_sessions_revoked": True},
            now_iso=now_iso,
        )

    # ---------------- TOTP Setup / Verify / Disable & Recovery Codes ----------------

    def begin_totp_setup(self) -> dict[str, Any]:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)
        now = utcnow()
        secret = generate_totp_secret()
        setup_id = f"totp_{secrets.token_urlsafe(18)}"
        self.store.create_challenge(
            challenge_id=setup_id,
            purpose="totp_setup",
            challenge_b64="",
            payload={"secret": secret},
            expires_at_iso=to_iso(now + timedelta(minutes=10)),
            now_iso=to_iso(now),
        )
        return {
            "setup_id": setup_id,
            "secret": secret,
            "provisioning_uri": totp_provisioning_uri(secret, account_name=str(owner["username"])),
        }

    def confirm_totp_setup(
        self,
        *,
        setup_id: str,
        code: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        pending = self.store.peek_challenge(setup_id, purpose="totp_setup", now_iso=now_iso)
        if pending is None:
            raise AuthError("TOTP 配置会话已过期，请重新生成密钥。", status_code=400)
        secret = str(pending["payload"]["secret"])
        matched_step = verify_totp_code(secret, code)
        if matched_step is None:
            raise AuthError("6 位动态验证码不正确，请核对身份验证器时间与密钥。", status_code=422)
        if self.store.consume_challenge(setup_id, purpose="totp_setup", now_iso=now_iso) is None:
            raise AuthError("TOTP 配置会话已失效。", status_code=400)
        self.store.enable_totp(secret=secret, first_step=matched_step, now_iso=now_iso)
        owner = self.store.get_owner()
        self.store.record_auth_event(
            event_type="totp_enabled",
            actor=f"owner:{owner['username']}" if owner else "owner",
            ip_address=ip_address,
            user_agent=user_agent,
            now_iso=now_iso,
        )
        return {"totp_enabled": True}

    def disable_totp(
        self,
        *,
        current_password: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)
        ok, _ = verify_password(str(owner["password_hash"]), current_password or "")
        if not ok:
            raise AuthError("当前密码不正确。", status_code=401)
        now_iso = to_iso(utcnow())
        self.store.disable_totp(now_iso=now_iso)
        self.store.record_auth_event(
            event_type="totp_disabled",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            now_iso=now_iso,
        )
        return {"totp_enabled": False}

    def regenerate_recovery_codes(
        self,
        *,
        current_password: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> list[str]:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)
        ok, _ = verify_password(str(owner["password_hash"]), current_password or "")
        if not ok:
            raise AuthError("当前密码不正确。", status_code=401)
        now_iso = to_iso(utcnow())
        raw_codes = generate_recovery_codes(8)
        hashed = [
            (f"rc_{secrets.token_hex(6)}", hash_secret(normalize_recovery_code(c), domain="continuum.recovery.v1"))
            for c in raw_codes
        ]
        self.store.replace_recovery_codes(hashed, now_iso)
        self.store.record_auth_event(
            event_type="recovery_codes_regenerated",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"count": len(raw_codes)},
            now_iso=now_iso,
        )
        return raw_codes

    # ---------------- WebAuthn / Passkeys ----------------

    def begin_passkey_registration(self, *, rp_id: str, origin: str, label: str = "") -> dict[str, Any]:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)

        now = utcnow()
        challenge_id = f"wreg_{secrets.token_urlsafe(18)}"
        challenge_b64 = b64url_encode(secrets.token_bytes(32))
        existing = self.store.list_passkeys()

        self.store.create_challenge(
            challenge_id=challenge_id,
            purpose="webauthn_register",
            challenge_b64=challenge_b64,
            payload={"rp_id": rp_id, "origin": origin, "label": (label or "").strip()[:80]},
            expires_at_iso=to_iso(now + timedelta(seconds=CHALLENGE_TTL_SECONDS)),
            now_iso=to_iso(now),
        )
        user_handle = b64url_encode(f"continuum-owner:{owner['username']}".encode("utf-8"))
        return {
            "challenge_id": challenge_id,
            "publicKey": {
                "challenge": challenge_b64,
                "rp": {"id": rp_id, "name": "Continuum Personal Backend"},
                "user": {
                    "id": user_handle,
                    "name": str(owner["username"]),
                    "displayName": str(owner["display_name"]),
                },
                "pubKeyCredParams": [
                    {"type": "public-key", "alg": COSE_ALG_ES256},
                    {"type": "public-key", "alg": COSE_ALG_EDDSA},
                    {"type": "public-key", "alg": COSE_ALG_RS256},
                ],
                "timeout": CHALLENGE_TTL_SECONDS * 1000,
                "attestation": "none",
                "authenticatorSelection": {
                    "residentKey": "required",
                    "requireResidentKey": True,
                    "userVerification": "required",
                },
                "excludeCredentials": [
                    {
                        "type": "public-key",
                        "id": pk["credential_id"],
                        "transports": pk["transports"],
                    }
                    for pk in existing
                ],
            },
        }

    def finish_passkey_registration(
        self,
        *,
        challenge_id: str,
        label: str,
        raw_id_b64: str,
        client_data_b64: str,
        attestation_object_b64: str,
        transports: list[str] | None = None,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now_iso = to_iso(utcnow())
        ch = self.store.consume_challenge(challenge_id, purpose="webauthn_register", now_iso=now_iso)
        if ch is None:
            raise AuthError("Passkey 注册挑战已过期或已被使用，请重试。", status_code=400)

        rp_id = str(ch["payload"]["rp_id"])
        origin = str(ch["payload"]["origin"])
        try:
            reg = verify_webauthn_registration(
                client_data_b64=client_data_b64,
                attestation_object_b64=attestation_object_b64,
                expected_challenge_b64=str(ch["challenge_b64"]),
                expected_rp_id=rp_id,
                expected_origins={origin},
                raw_id_b64=raw_id_b64,
                require_uv=True,
            )
        except AuthCryptoError as exc:
            raise AuthError(f"Passkey 验签失败：{exc}", status_code=400) from exc

        if self.store.get_passkey(reg.credential_id) is not None:
            raise AuthError("该 Passkey 凭证已绑定。", status_code=409)

        clean_label = (label or ch["payload"].get("label") or "").strip()[:80] or "安全密钥 / Passkey"
        clean_transports = [str(t)[:32] for t in (transports or []) if isinstance(t, str)][:8]
        self.store.insert_passkey(
            credential_id=reg.credential_id,
            label=clean_label,
            public_key_cose=reg.public_key_cose,
            cose_alg=reg.cose_alg,
            sign_count=reg.sign_count,
            transports=clean_transports,
            backup_eligible=reg.backup_eligible,
            backup_state=reg.backup_state,
            aaguid=reg.aaguid,
            now_iso=now_iso,
        )
        owner = self.store.get_owner()
        self.store.record_auth_event(
            event_type="passkey_added",
            actor=f"owner:{owner['username']}" if owner else "owner",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"credential_id": reg.credential_id[:16], "label": clean_label, "alg": reg.cose_alg},
            now_iso=now_iso,
        )
        return self._public_passkey(self.store.get_passkey(reg.credential_id))

    def begin_passkey_login(self, *, rp_id: str, origin: str) -> dict[str, Any]:
        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("尚未初始化管理员账号。", status_code=403)
        passkeys = self.store.list_passkeys()
        if not passkeys:
            raise AuthError("当前尚未绑定任何 Passkey，请先使用密码登录并绑定。", status_code=400)

        now = utcnow()
        challenge_id = f"wlog_{secrets.token_urlsafe(18)}"
        challenge_b64 = b64url_encode(secrets.token_bytes(32))
        self.store.create_challenge(
            challenge_id=challenge_id,
            purpose="webauthn_login",
            challenge_b64=challenge_b64,
            payload={"rp_id": rp_id, "origin": origin},
            expires_at_iso=to_iso(now + timedelta(seconds=CHALLENGE_TTL_SECONDS)),
            now_iso=to_iso(now),
        )
        return {
            "challenge_id": challenge_id,
            "publicKey": {
                "challenge": challenge_b64,
                "rpId": rp_id,
                "timeout": CHALLENGE_TTL_SECONDS * 1000,
                "userVerification": "required",
                "allowCredentials": [
                    {
                        "type": "public-key",
                        "id": pk["credential_id"],
                        "transports": pk["transports"],
                    }
                    for pk in passkeys
                ],
            },
        }

    def finish_passkey_login(
        self,
        *,
        challenge_id: str,
        credential_id: str,
        client_data_b64: str,
        authenticator_data_b64: str,
        signature_b64: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        ch = self.store.consume_challenge(challenge_id, purpose="webauthn_login", now_iso=now_iso)
        if ch is None:
            raise AuthError("Passkey 登录挑战已过期或已被使用，请重试。", status_code=401)

        pk = self.store.get_passkey(credential_id)
        if pk is None:
            raise AuthError("未识别的 Passkey 凭证。", status_code=401)

        owner = self.store.get_owner()
        if owner is None:
            raise AuthError("管理员账号未初始化。", status_code=403)

        try:
            res = verify_webauthn_assertion(
                client_data_b64=client_data_b64,
                authenticator_data_b64=authenticator_data_b64,
                signature_b64=signature_b64,
                stored_public_key_cose=bytes(pk["public_key_cose"]),
                stored_sign_count=int(pk["sign_count"]),
                expected_challenge_b64=str(ch["challenge_b64"]),
                expected_rp_id=str(ch["payload"]["rp_id"]),
                expected_origins={str(ch["payload"]["origin"])},
                require_uv=True,
            )
        except WebAuthnCloneError as exc:
            self.store.record_auth_event(
                event_type="passkey_clone_alert",
                actor=f"owner:{owner['username']}",
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"credential_id": credential_id[:16], "error": str(exc)},
                now_iso=now_iso,
            )
            raise AuthError("检测到认证器签名计数回退（疑似密钥克隆），已拒绝登录。", status_code=401) from exc
        except AuthCryptoError as exc:
            self.store.record_auth_event(
                event_type="login_failed",
                actor=f"owner:{owner['username']}",
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"stage": "passkey", "error": str(exc)},
                now_iso=now_iso,
            )
            raise AuthError(f"Passkey 验证失败：{exc}", status_code=401) from exc

        self.store.update_passkey_usage(
            credential_id=credential_id,
            sign_count=res.sign_count,
            backup_eligible=res.backup_eligible,
            backup_state=res.backup_state,
            now_iso=now_iso,
        )
        session, raw_cookie = self._mint_browser_session(
            token_version=int(owner["token_version"]),
            auth_method="passkey",
            ip_address=ip_address,
            user_agent=user_agent,
            now=now,
        )
        self.store.record_auth_event(
            event_type="login_passkey",
            actor=f"owner:{owner['username']}",
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"credential_id": credential_id[:16], "label": pk["label"], "session_id": session["session_id"]},
            now_iso=now_iso,
        )
        return {"session": session, "session_cookie": raw_cookie}

    @staticmethod
    def _public_passkey(pk: dict[str, Any] | None) -> dict[str, Any]:
        if pk is None:
            return {}
        alg_names = {COSE_ALG_ES256: "ES256 (P-256)", COSE_ALG_EDDSA: "EdDSA (Ed25519)", COSE_ALG_RS256: "RS256"}
        return {
            "credential_id": pk["credential_id"],
            "label": pk["label"],
            "algorithm": alg_names.get(int(pk["cose_alg"]), str(pk["cose_alg"])),
            "sign_count": int(pk["sign_count"]),
            "transports": pk["transports"],
            "backup_eligible": bool(pk["backup_eligible"]),
            "backup_state": bool(pk["backup_state"]),
            "aaguid": pk["aaguid"],
            "created_at": pk["created_at"],
            "last_used_at": pk["last_used_at"],
        }

    def list_passkeys_public(self) -> list[dict[str, Any]]:
        return [self._public_passkey(pk) for pk in self.store.list_passkeys()]

    def delete_passkey(self, credential_id: str, *, ip_address: str = "", user_agent: str = "") -> bool:
        owner = self.store.get_owner()
        passkeys = self.store.list_passkeys()
        if owner and owner["password_login_disabled"] and len(passkeys) <= 1:
            if any(pk["credential_id"] == credential_id for pk in passkeys):
                raise AuthError(
                    "已开启「仅 Passkey 登录」模式，禁止删除最后一个 Passkey（请先绑定备用 Passkey 或临时恢复密码登录）。",
                    status_code=400,
                )
        deleted = self.store.delete_passkey(credential_id)
        if deleted:
            self.store.record_auth_event(
                event_type="passkey_deleted",
                actor="owner",
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"credential_id": credential_id[:16]},
            )
        return deleted

    # ---------------- OAuth 2.1 Configuration & Consent ----------------

    def configure_oauth_client(
        self,
        *,
        app_id: str,
        redirect_uris: list[str],
        require_dpop: bool = True,
        access_token_ttl_sec: int = DEFAULT_ACCESS_TTL_SEC,
        refresh_token_ttl_sec: int = DEFAULT_REFRESH_TTL_SEC,
    ) -> dict[str, Any]:
        cleaned_uris = list(dict.fromkeys(validate_redirect_uri(u) for u in redirect_uris))
        if access_token_ttl_sec < 60 or access_token_ttl_sec > 3600:
            raise AuthError("Access Token 有效期必须在 60 秒至 3600 秒（1 小时）之间。", status_code=422)
        if refresh_token_ttl_sec < 300 or refresh_token_ttl_sec > 90 * 86400:
            raise AuthError("Refresh Token 有效期必须在 5 分钟至 90 天之间。", status_code=422)
        return self.store.upsert_oauth_client(
            app_id=app_id,
            redirect_uris=cleaned_uris,
            require_dpop=require_dpop,
            access_token_ttl_sec=access_token_ttl_sec,
            refresh_token_ttl_sec=refresh_token_ttl_sec,
            now_iso=to_iso(utcnow()),
        )

    def create_oauth_consent(
        self,
        *,
        app_id: str,
        redirect_uri: str,
        code_challenge: str,
        code_challenge_method: str,
        state: str = "",
        scope: str = "",
        dpop_jkt: str | None = None,
    ) -> str:
        oauth_cfg = self.store.get_oauth_client(app_id)
        if oauth_cfg is None or not oauth_cfg["redirect_uris"]:
            raise AuthError(
                f"App '{app_id}' 未配置 OAuth 2.1 回调地址 (redirect_uris)。",
                status_code=400,
                oauth_error="unauthorized_client",
            )
        if redirect_uri not in oauth_cfg["redirect_uris"]:
            raise AuthError(
                "redirect_uri 与该 App 注册的回调白名单不匹配。",
                status_code=400,
                oauth_error="invalid_request",
            )
        try:
            validate_pkce_challenge(code_challenge, code_challenge_method)
        except AuthCryptoError as exc:
            raise AuthError(str(exc), status_code=400, oauth_error="invalid_request") from exc

        requested_scopes = dict.fromkeys(scope.split() or OAUTH_SCOPES)
        if not requested_scopes.keys() <= set(OAUTH_SCOPES):
            raise AuthError("OAuth scope contains unsupported permissions.", status_code=400, oauth_error="invalid_scope")

        now = utcnow()
        consent_id = f"cons_{secrets.token_urlsafe(20)}"
        self.store.create_challenge(
            challenge_id=consent_id,
            purpose="oauth_consent",
            challenge_b64="",
            payload={
                "app_id": app_id,
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge,
                "state": state[:512],
                "scope": " ".join(requested_scopes),
                "dpop_jkt": dpop_jkt,
                "require_dpop": oauth_cfg["require_dpop"],
            },
            expires_at_iso=to_iso(now + timedelta(seconds=OAUTH_CONSENT_TTL_SECONDS)),
            now_iso=to_iso(now),
        )
        return consent_id

    def get_oauth_consent(self, consent_id: str) -> dict[str, Any]:
        ch = self.store.peek_challenge(consent_id, purpose="oauth_consent", now_iso=to_iso(utcnow()))
        if ch is None:
            raise AuthError("授权请求不存在或已过期，请从对应 App 重新发起登录。", status_code=404)
        return {
            "consent_id": consent_id,
            "expires_at": ch["expires_at"],
            **ch["payload"],
        }

    def resolve_oauth_consent(
        self,
        *,
        consent_id: str,
        approve: bool,
        session_id: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        ch = self.store.consume_challenge(consent_id, purpose="oauth_consent", now_iso=now_iso)
        if ch is None:
            raise AuthError("授权请求已处理或已过期。", status_code=404)

        payload = ch["payload"]
        redirect_uri = str(payload["redirect_uri"])
        state = str(payload.get("state") or "")
        app_id = str(payload["app_id"])

        def _append_params(uri: str, params: dict[str, str]) -> str:
            parts = urlsplit(uri)
            existing = f"{parts.query}&" if parts.query else ""
            new_query = existing + urlencode(params)
            return urlunsplit((parts.scheme, parts.netloc, parts.path, new_query, ""))

        if not approve:
            params = {"error": "access_denied", "error_description": "Owner denied authorization"}
            if state:
                params["state"] = state
            self.store.record_auth_event(
                event_type="oauth_denied",
                actor="owner",
                app_id=app_id,
                ip_address=ip_address,
                user_agent=user_agent,
                now_iso=now_iso,
            )
            return {"approved": False, "redirect_to": _append_params(redirect_uri, params)}

        raw_code = f"cnt_code_{secrets.token_urlsafe(32)}"
        self.store.store_auth_code(
            code_hash=hash_secret(raw_code, domain="continuum.oauth_code.v1"),
            app_id=app_id,
            redirect_uri=redirect_uri,
            code_challenge=str(payload["code_challenge"]),
            scope=str(payload.get("scope") or ""),
            dpop_jkt=payload.get("dpop_jkt"),
            session_id=session_id,
            expires_at_iso=to_iso(now + timedelta(seconds=OAUTH_AUTH_CODE_TTL_SECONDS)),
        )
        self.store.record_auth_event(
            event_type="oauth_authorized",
            actor="owner",
            app_id=app_id,
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"scope": payload.get("scope") or "", "session_id": session_id},
            now_iso=now_iso,
        )
        params = {"code": raw_code}
        if state:
            params["state"] = state
        return {"approved": True, "redirect_to": _append_params(redirect_uri, params)}

    # ---------------- OAuth 2.1 Token Endpoint (PKCE + DPoP + Refresh Rotation) ----------------

    def _verify_and_record_dpop(
        self,
        *,
        dpop_header: str,
        method: str,
        url: str,
        expected_access_token: str | None = None,
        now=None,
    ):
        ts = now or utcnow()
        try:
            proof = verify_dpop_proof(
                dpop_header,
                expected_method=method,
                expected_url=url,
                expected_access_token=expected_access_token,
                now_ts=ts.timestamp(),
            )
        except AuthCryptoError as exc:
            raise AuthError(
                str(exc),
                status_code=401 if expected_access_token else 400,
                oauth_error="invalid_dpop_proof",
                www_authenticate='DPoP error="invalid_dpop_proof"',
            ) from exc

        jti_hash = hash_secret(f"{proof.jkt}:{proof.jti}", domain="continuum.dpop_jti.v1")
        fresh = self.store.record_dpop_jti_if_fresh(
            jti_hash,
            now_iso=to_iso(ts),
            expires_at_iso=to_iso(ts + timedelta(seconds=DPOP_JTI_CACHE_TTL_SECONDS)),
        )
        if not fresh:
            raise AuthError(
                "检测到重放的 DPoP proof (jti 已使用)。",
                status_code=401 if expected_access_token else 400,
                oauth_error="invalid_dpop_proof",
                www_authenticate='DPoP error="invalid_dpop_proof"',
            )
        return proof

    def exchange_authorization_code(
        self,
        *,
        client_id: str,
        code: str,
        redirect_uri: str,
        code_verifier: str,
        dpop_header: str | None,
        request_url: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        oauth_cfg = self.store.get_oauth_client(client_id)
        if oauth_cfg is None:
            raise AuthError("无效的 OAuth client_id。", status_code=400, oauth_error="invalid_client")

        dpop_jkt: str | None = None
        if oauth_cfg["require_dpop"] or dpop_header:
            if not dpop_header:
                raise AuthError(
                    "该应用强制要求 RFC 9449 DPoP 设备绑定证明 (缺少 DPoP 请求头)。",
                    status_code=400,
                    oauth_error="invalid_dpop_proof",
                )
            proof = self._verify_and_record_dpop(
                dpop_header=dpop_header,
                method="POST",
                url=request_url,
                now=now,
            )
            dpop_jkt = proof.jkt

        code_hash = hash_secret(code.strip(), domain="continuum.oauth_code.v1")
        access_ttl = int(oauth_cfg["access_token_ttl_sec"])
        refresh_ttl = int(oauth_cfg["refresh_token_ttl_sec"])

        raw_access = f"cnt_at_{secrets.token_urlsafe(32)}"
        raw_refresh = f"cnt_rt_{secrets.token_urlsafe(36)}"
        family_id = f"fam_{secrets.token_hex(12)}"

        def _tx(conn: sqlite3.Connection) -> tuple[str, dict[str, Any]]:
            row = conn.execute("SELECT * FROM oauth_auth_codes WHERE code_hash = ?", (code_hash,)).fetchone()
            if row is None:
                return "not_found", {}
            if row["consumed_at"] is not None:
                # RFC 6749 §10.5 / OAuth 2.1: replay of an authorization code MUST revoke issued tokens!
                revoked_fam = str(row["family_id"] or "")
                if revoked_fam:
                    self.store.revoke_family_in_conn(conn, revoked_fam, reason="auth_code_replay", now_iso=now_iso)
                return "replayed", {"family_id": revoked_fam, "app_id": str(row["app_id"])}
            if str(row["expires_at"]) <= now_iso:
                return "expired", {}
            if str(row["app_id"]) != client_id or str(row["redirect_uri"]) != redirect_uri:
                return "mismatch", {}
            if row["dpop_jkt"] and row["dpop_jkt"] != dpop_jkt:
                return "dpop_jkt_mismatch", {}
            if not verify_pkce_s256(code_verifier, str(row["code_challenge"])):
                return "pkce_failed", {}

            scope = str(row["scope"] or "")
            conn.execute(
                "UPDATE oauth_auth_codes SET consumed_at = ?, family_id = ? WHERE code_hash = ?",
                (now_iso, family_id, code_hash),
            )
            conn.execute(
                """
                INSERT INTO oauth_token_families (
                    family_id, app_id, dpop_jkt, scope, user_agent, ip_address,
                    created_at, last_used_at, revoked_at, revoke_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (family_id, client_id, dpop_jkt, scope, user_agent[:300], ip_address[:100], now_iso, now_iso),
            )
            conn.execute(
                """
                INSERT INTO oauth_access_tokens (
                    token_hash, family_id, app_id, dpop_jkt, scope, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    hash_secret(raw_access, domain="continuum.oauth_at.v1"),
                    family_id,
                    client_id,
                    dpop_jkt,
                    scope,
                    to_iso(now + timedelta(seconds=access_ttl)),
                ),
            )
            conn.execute(
                """
                INSERT INTO oauth_refresh_tokens (
                    token_hash, family_id, app_id, dpop_jkt, generation, expires_at, used_at, revoked_at
                ) VALUES (?, ?, ?, ?, 1, ?, NULL, NULL)
                """,
                (
                    hash_secret(raw_refresh, domain="continuum.oauth_rt.v1"),
                    family_id,
                    client_id,
                    dpop_jkt,
                    to_iso(now + timedelta(seconds=refresh_ttl)),
                ),
            )
            return "ok", {"scope": scope}

        status_code_str, info = self.store.execute_in_tx(_tx)
        if status_code_str == "replayed":
            self.store.record_auth_event(
                event_type="oauth_code_replay_alert",
                actor=f"app:{info.get('app_id', client_id)}",
                app_id=info.get("app_id", client_id),
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"revoked_family_id": info.get("family_id")},
                now_iso=now_iso,
            )
            raise AuthError("授权码已被使用（检测到重放攻击，已自动吊销关联会话）。", status_code=400, oauth_error="invalid_grant")
        if status_code_str != "ok":
            raise AuthError(f"授权码无效、已过期或 PKCE 校验失败 ({status_code_str})。", status_code=400, oauth_error="invalid_grant")

        self.store.record_auth_event(
            event_type="oauth_token_issued",
            actor=f"app:{client_id}",
            app_id=client_id,
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"family_id": family_id, "dpop_bound": bool(dpop_jkt)},
            now_iso=now_iso,
        )
        return {
            "token_type": "DPoP" if dpop_jkt else "Bearer",
            "access_token": raw_access,
            "expires_in": access_ttl,
            "refresh_token": raw_refresh,
            "scope": info["scope"],
            "dpop_jkt": dpop_jkt,
        }

    def exchange_refresh_token(
        self,
        *,
        client_id: str,
        refresh_token: str,
        dpop_header: str | None,
        request_url: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        now = utcnow()
        now_iso = to_iso(now)
        oauth_cfg = self.store.get_oauth_client(client_id)
        if oauth_cfg is None:
            raise AuthError("无效的 OAuth client_id。", status_code=400, oauth_error="invalid_client")

        proof_jkt: str | None = None
        if dpop_header:
            proof = self._verify_and_record_dpop(
                dpop_header=dpop_header,
                method="POST",
                url=request_url,
                now=now,
            )
            proof_jkt = proof.jkt

        rt_hash = hash_secret(refresh_token.strip(), domain="continuum.oauth_rt.v1")
        access_ttl = int(oauth_cfg["access_token_ttl_sec"])
        refresh_ttl = int(oauth_cfg["refresh_token_ttl_sec"])
        raw_access = f"cnt_at_{secrets.token_urlsafe(32)}"
        raw_refresh = f"cnt_rt_{secrets.token_urlsafe(36)}"

        def _tx(conn: sqlite3.Connection) -> tuple[str, dict[str, Any]]:
            row = conn.execute(
                """
                SELECT r.*, f.scope AS family_scope, f.revoked_at AS family_revoked_at
                FROM oauth_refresh_tokens r
                JOIN oauth_token_families f ON f.family_id = r.family_id
                WHERE r.token_hash = ?
                """,
                (rt_hash,),
            ).fetchone()
            if row is None:
                return "not_found", {}

            family_id = str(row["family_id"])
            app_id = str(row["app_id"])
            if row["used_at"] is not None:
                # Mandatory OAuth 2.1 Refresh Token Reuse Detection -> burn entire family!
                self.store.revoke_family_in_conn(conn, family_id, reason="refresh_reuse_detected", now_iso=now_iso)
                return "reuse_detected", {"family_id": family_id, "app_id": app_id}

            if row["revoked_at"] is not None or row["family_revoked_at"] is not None:
                return "revoked", {}
            if str(row["expires_at"]) <= now_iso:
                return "expired", {}
            if app_id != client_id:
                return "client_mismatch", {}

            expected_jkt = row["dpop_jkt"]
            if expected_jkt or oauth_cfg["require_dpop"]:
                if not proof_jkt or (expected_jkt and proof_jkt != expected_jkt):
                    return "dpop_mismatch", {"family_id": family_id, "app_id": app_id}
                bound_jkt = expected_jkt or proof_jkt
            else:
                bound_jkt = None

            next_gen = int(row["generation"]) + 1
            scope = str(row["family_scope"] or "")
            conn.execute(
                "UPDATE oauth_refresh_tokens SET used_at = ? WHERE token_hash = ?",
                (now_iso, rt_hash),
            )
            conn.execute(
                "UPDATE oauth_access_tokens SET revoked_at = ? WHERE family_id = ? AND revoked_at IS NULL",
                (now_iso, family_id),
            )
            conn.execute(
                "UPDATE oauth_token_families SET last_used_at = ?, ip_address = ?, user_agent = ? WHERE family_id = ?",
                (now_iso, ip_address[:100], user_agent[:300], family_id),
            )
            conn.execute(
                """
                INSERT INTO oauth_access_tokens (
                    token_hash, family_id, app_id, dpop_jkt, scope, expires_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    hash_secret(raw_access, domain="continuum.oauth_at.v1"),
                    family_id,
                    app_id,
                    bound_jkt,
                    scope,
                    to_iso(now + timedelta(seconds=access_ttl)),
                ),
            )
            conn.execute(
                """
                INSERT INTO oauth_refresh_tokens (
                    token_hash, family_id, app_id, dpop_jkt, generation, expires_at, used_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
                """,
                (
                    hash_secret(raw_refresh, domain="continuum.oauth_rt.v1"),
                    family_id,
                    app_id,
                    bound_jkt,
                    next_gen,
                    to_iso(now + timedelta(seconds=refresh_ttl)),
                ),
            )
            return "ok", {"family_id": family_id, "scope": scope, "dpop_jkt": bound_jkt, "generation": next_gen}

        outcome, info = self.store.execute_in_tx(_tx)
        if outcome == "reuse_detected":
            self.store.record_auth_event(
                event_type="oauth_refresh_reuse_alert",
                actor=f"app:{info['app_id']}",
                app_id=info["app_id"],
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"revoked_family_id": info["family_id"]},
                now_iso=now_iso,
            )
            raise AuthError(
                "检测到已轮换 Refresh Token 被重复使用，疑似令牌泄露，已自动熔断并吊销整条设备会话。",
                status_code=400,
                oauth_error="invalid_grant",
            )
        if outcome == "dpop_mismatch":
            self.store.record_auth_event(
                event_type="dpop_mismatch_alert",
                actor=f"app:{info['app_id']}",
                app_id=info["app_id"],
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"family_id": info["family_id"], "stage": "refresh"},
                now_iso=now_iso,
            )
            raise AuthError(
                "DPoP 设备密钥指纹不匹配，拒绝刷新令牌。",
                status_code=400,
                oauth_error="invalid_dpop_proof",
            )
        if outcome != "ok":
            raise AuthError("Refresh Token 无效、已过期或已撤销。", status_code=400, oauth_error="invalid_grant")

        self.store.record_auth_event(
            event_type="oauth_token_refreshed",
            actor=f"app:{client_id}",
            app_id=client_id,
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"family_id": info["family_id"], "generation": info["generation"]},
            now_iso=now_iso,
        )
        return {
            "token_type": "DPoP" if info["dpop_jkt"] else "Bearer",
            "access_token": raw_access,
            "expires_in": access_ttl,
            "refresh_token": raw_refresh,
            "scope": info["scope"],
            "dpop_jkt": info["dpop_jkt"],
        }

    def revoke_oauth_token(self, *, token: str, ip_address: str = "", user_agent: str = "") -> bool:
        """RFC 7009 revocation: revokes the entire token family for an access or refresh token."""
        now_iso = to_iso(utcnow())
        at_hash = hash_secret(token.strip(), domain="continuum.oauth_at.v1")
        rt_hash = hash_secret(token.strip(), domain="continuum.oauth_rt.v1")

        def _tx(conn: sqlite3.Connection) -> tuple[bool, str | None, str | None]:
            row = conn.execute(
                "SELECT family_id, app_id FROM oauth_refresh_tokens WHERE token_hash = ?", (rt_hash,)
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT family_id, app_id FROM oauth_access_tokens WHERE token_hash = ?", (at_hash,)
                ).fetchone()
            if row is None:
                return False, None, None
            fam_id, app_id = str(row["family_id"]), str(row["app_id"])
            self.store.revoke_family_in_conn(conn, fam_id, reason="client_revoked", now_iso=now_iso)
            return True, fam_id, app_id

        revoked, fam_id, app_id = self.store.execute_in_tx(_tx)
        if revoked:
            self.store.record_auth_event(
                event_type="oauth_revoked",
                actor=f"app:{app_id}",
                app_id=app_id,
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"family_id": fam_id},
                now_iso=now_iso,
            )
        return revoked

    # ---------------- Protected API Token Verification ----------------

    def _active_dpop_token(self, access_token: str, now_iso: str) -> dict[str, Any]:
        tok = self.store.get_oauth_access_token(
            hash_secret(access_token.strip(), domain="continuum.oauth_at.v1"),
            now_iso=now_iso,
        )
        if tok is None or not tok["dpop_jkt"]:
            raise AuthError(
                "DPoP 访问令牌无效、已过期或已撤销。",
                status_code=401,
                www_authenticate='DPoP error="invalid_token"',
            )
        return tok

    def recheck_dpop_grant(self, access_token: str) -> TokenGrant:
        """Check expiry and revocation on a stream whose proof was already verified."""
        return TokenGrant.from_oauth(self._active_dpop_token(access_token, to_iso(utcnow())))

    def authenticate_dpop_request(
        self,
        *,
        access_token: str,
        dpop_header: str | None,
        method: str,
        request_url: str,
        ip_address: str = "",
        user_agent: str = "",
    ) -> TokenGrant:
        """Verify both the access token and its request proof."""
        now = utcnow()
        now_iso = to_iso(now)
        tok = self._active_dpop_token(access_token, now_iso)
        if not dpop_header:
            raise AuthError(
                "缺少必需的 DPoP 请求头证明。",
                status_code=401,
                www_authenticate='DPoP error="invalid_dpop_proof"',
            )
        proof = self._verify_and_record_dpop(
            dpop_header=dpop_header,
            method=method,
            url=request_url,
            expected_access_token=access_token.strip(),
            now=now,
        )
        if proof.jkt != tok["dpop_jkt"]:
            self.store.record_auth_event(
                event_type="dpop_mismatch_alert",
                actor=f"app:{tok['app_id']}",
                app_id=str(tok["app_id"]),
                ip_address=ip_address,
                user_agent=user_agent,
                detail={"family_id": tok["family_id"], "stage": "api_access"},
                now_iso=now_iso,
            )
            raise AuthError(
                "DPoP 设备密钥指纹与令牌绑定不符（疑似跨设备盗用）。",
                status_code=401,
                www_authenticate='DPoP error="invalid_dpop_proof"',
            )
        return TokenGrant.from_oauth(tok)

    def authenticate_bearer_request(self, raw_token: str, *, touch: bool = True) -> TokenGrant | None:
        """Verify `Authorization: Bearer <token>` against non-DPoP OAuth tokens & expiring Service Tokens."""
        cleaned = (raw_token or "").strip()
        if not cleaned:
            return None
        now_iso = to_iso(utcnow())

        # 1. Check OAuth 2.1 access tokens (strictly forbid downgrading DPoP-bound token to Bearer!)
        oauth_tok = self.store.get_oauth_access_token(
            hash_secret(cleaned, domain="continuum.oauth_at.v1"),
            now_iso=now_iso,
        )
        if oauth_tok is not None:
            if oauth_tok["dpop_jkt"]:
                raise AuthError(
                    "该令牌已绑定 DPoP 设备密钥，禁止降级为普通 Bearer 使用。",
                    status_code=401,
                    www_authenticate='DPoP error="invalid_token"',
                )
            return TokenGrant.from_oauth(oauth_tok)

        # 2. Check expiring scoped service tokens
        svc_tok = self.store.lookup_service_token(
            hash_secret(cleaned, domain="continuum.service_token.v1"),
            now_iso=now_iso,
        )
        if svc_tok is not None:
            if touch:
                self.store.touch_service_token(str(svc_tok["token_id"]), now_iso=now_iso)
            return TokenGrant(str(svc_tok["app_id"]))

        return None

    # ---------------- Expiring Scoped Service Tokens ----------------

    def issue_service_token(
        self,
        *,
        app_id: str,
        label: str,
        expires_in_days: int = 30,
        ip_address: str = "",
        user_agent: str = "",
    ) -> dict[str, Any]:
        if expires_in_days < 1 or expires_in_days > MAX_SERVICE_TOKEN_TTL_DAYS:
            raise AuthError(f"服务令牌有效期必须在 1 到 {MAX_SERVICE_TOKEN_TTL_DAYS} 天之间。", status_code=422)
        clean_label = (label or "").strip()[:80] or "Service Token"
        now = utcnow()
        now_iso = to_iso(now)
        expires_iso = to_iso(now + timedelta(days=expires_in_days))
        raw_token = f"cnt_svc_{app_id}_{secrets.token_urlsafe(28)}"
        token_id = f"st_{secrets.token_hex(10)}"
        rec = self.store.create_service_token(
            token_id=token_id,
            app_id=app_id,
            label=clean_label,
            token_hash=hash_secret(raw_token, domain="continuum.service_token.v1"),
            now_iso=now_iso,
            expires_at_iso=expires_iso,
        )
        self.store.record_auth_event(
            event_type="service_token_created",
            actor="owner",
            app_id=app_id,
            ip_address=ip_address,
            user_agent=user_agent,
            detail={"token_id": token_id, "label": clean_label, "expires_at": expires_iso},
            now_iso=now_iso,
        )
        return {"token": rec, "api_token": raw_token}
