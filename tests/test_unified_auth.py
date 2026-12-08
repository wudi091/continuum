"""Comprehensive adversarial security tests for Continuum Unified Auth.

Covers:
1. Zero plaintext admin.token on disk, one-time owner setup, Argon2id storage
2. HttpOnly Session Cookie + triple CSRF protection (Sec-Fetch-Site, Origin, X-Continuum-CSRF)
3. Brute-force rate-limit lockout, RFC 6238 TOTP anti-replay, single-use recovery codes, password-change session invalidation
4. Real cryptographic WebAuthn / Passkey registration & login (ES256 P-256 + EdDSA Ed25519) + origin/rpId/signature/UV/replay/clone-counter rejections
5. Full OAuth 2.1 + PKCE (S256) + RFC 9449 DPoP proof-of-possession + auth code replay family revocation + refresh token rotation & reuse family circuit-breaker + Bearer downgrade block
6. Expiring scoped service tokens, app revocation cascade, and Vault rebuild isolation
"""

from __future__ import annotations

import hashlib
import json
import secrets
import struct
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, utils as asym_utils
from fastapi.testclient import TestClient

from continuum.api.backend import create_backend_app
from continuum.auth.crypto import (
    COSE_ALG_EDDSA,
    COSE_ALG_ES256,
    b64url_encode,
    compute_pkce_s256,
    generate_totp_code,
)


# ---------------- Minimal CBOR Encoder & Real Crypto Test Fixtures ----------------


def _cbor_head(major: int, n: int) -> bytes:
    prefix = major << 5
    if n < 24:
        return bytes([prefix | n])
    if n < 0x100:
        return bytes([prefix | 24, n])
    if n < 0x10000:
        return bytes([prefix | 25]) + struct.pack(">H", n)
    return bytes([prefix | 26]) + struct.pack(">I", n)


def _cbor_encode(obj) -> bytes:
    if isinstance(obj, bool):
        return b"\xf5" if obj else b"\xf4"
    if obj is None:
        return b"\xf6"
    if isinstance(obj, int):
        if obj >= 0:
            return _cbor_head(0, obj)
        return _cbor_head(1, -1 - obj)
    if isinstance(obj, bytes):
        return _cbor_head(2, len(obj)) + obj
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        return _cbor_head(3, len(raw)) + raw
    if isinstance(obj, list):
        return _cbor_head(4, len(obj)) + b"".join(_cbor_encode(x) for x in obj)
    if isinstance(obj, dict):
        return _cbor_head(5, len(obj)) + b"".join(_cbor_encode(k) + _cbor_encode(v) for k, v in obj.items())
    raise TypeError(type(obj))


def _make_es256_webauthn_pair():
    priv = ec.generate_private_key(ec.SECP256R1())
    nums = priv.public_key().public_numbers()
    x = nums.x.to_bytes(32, "big")
    y = nums.y.to_bytes(32, "big")
    cose = _cbor_encode({1: 2, 3: COSE_ALG_ES256, -1: 1, -2: x, -3: y})
    return priv, cose, "ES256"


def _make_ed25519_webauthn_pair():
    priv = ed25519.Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    cose = _cbor_encode({1: 1, 3: COSE_ALG_EDDSA, -1: 6, -2: pub_raw})
    return priv, cose, "EdDSA"


def _build_attestation_payload(
    *,
    challenge_b64: str,
    rp_id: str,
    origin: str,
    cred_id: bytes,
    cose_bytes: bytes,
    flags: int = 0x45,  # UP (0x01) | UV (0x04) | AT (0x40)
    sign_count: int = 1,
) -> dict[str, str]:
    client_data = json.dumps(
        {"type": "webauthn.create", "challenge": challenge_b64, "origin": origin, "crossOrigin": False}
    ).encode("utf-8")
    rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    aaguid = b"\x00" * 16
    auth_data = rp_hash + bytes([flags]) + struct.pack(">I", sign_count) + aaguid + struct.pack(">H", len(cred_id)) + cred_id + cose_bytes
    att_obj = _cbor_encode({"fmt": "none", "attStmt": {}, "authData": auth_data})
    return {
        "raw_id": b64url_encode(cred_id),
        "client_data_json": b64url_encode(client_data),
        "attestation_object": b64url_encode(att_obj),
    }


def _build_assertion_payload(
    *,
    priv_key,
    alg: str,
    challenge_b64: str,
    rp_id: str,
    origin: str,
    cred_id: bytes,
    flags: int = 0x05,  # UP | UV
    sign_count: int = 2,
    tamper_sig: bool = False,
) -> dict[str, str]:
    client_data = json.dumps(
        {"type": "webauthn.get", "challenge": challenge_b64, "origin": origin, "crossOrigin": False}
    ).encode("utf-8")
    rp_hash = hashlib.sha256(rp_id.encode("utf-8")).digest()
    auth_data = rp_hash + bytes([flags]) + struct.pack(">I", sign_count)
    signed = auth_data + hashlib.sha256(client_data).digest()
    if alg == "ES256":
        sig = priv_key.sign(signed, ec.ECDSA(hashes.SHA256()))
    else:
        sig = priv_key.sign(signed)
    if tamper_sig:
        sig = bytes([sig[0] ^ 0xFF]) + sig[1:]
    return {
        "credential_id": b64url_encode(cred_id),
        "client_data_json": b64url_encode(client_data),
        "authenticator_data": b64url_encode(auth_data),
        "signature": b64url_encode(sig),
    }


def _make_dpop_key_es256():
    priv = ec.generate_private_key(ec.SECP256R1())
    nums = priv.public_key().public_numbers()
    jwk = {
        "kty": "EC",
        "crv": "P-256",
        "x": b64url_encode(nums.x.to_bytes(32, "big")),
        "y": b64url_encode(nums.y.to_bytes(32, "big")),
    }
    return priv, jwk


def _sign_dpop_proof(
    priv,
    jwk: dict[str, str],
    *,
    htm: str,
    htu: str,
    access_token: str | None = None,
    jti: str | None = None,
    iat: int | None = None,
    extra_jwk: dict[str, str] | None = None,
) -> str:
    hdr_jwk = {**jwk, **(extra_jwk or {})}
    header = {"typ": "dpop+jwt", "alg": "ES256", "jwk": hdr_jwk}
    payload: dict[str, object] = {
        "jti": jti or secrets.token_urlsafe(16),
        "htm": htm.upper(),
        "htu": htu,
        "iat": int(time.time()) if iat is None else iat,
    }
    if access_token is not None:
        payload["ath"] = b64url_encode(hashlib.sha256(access_token.encode("ascii")).digest())

    h_b64 = b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    der_sig = priv.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = asym_utils.decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return f"{h_b64}.{p_b64}.{b64url_encode(raw_sig)}"


def _setup_owner(client: TestClient, password: str = "CorrectHorseBatteryStaple!2026") -> tuple[dict[str, str], list[str]]:
    res = client.post(
        "/v1/auth/setup",
        json={"username": "owner@continuum.local", "display_name": "Continuum Owner", "password": password},
    )
    assert res.status_code == 201, res.text
    data = res.json()
    return {"X-Continuum-CSRF": data["csrf_token"]}, data["recovery_codes"]


# ---------------- Tests ----------------


def test_setup_no_plaintext_key_argon2id_and_triple_csrf(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    app = create_backend_app(data_root, enable_semantic_search=False)

    with TestClient(app) as client:
        # 1. Zero plaintext admin.token on disk; initial state requires setup
        assert not (data_root / "admin.token").exists()
        st = client.get("/v1/auth/state").json()
        assert st["setup_required"] is True
        assert client.get("/v1/auth/me").status_code == 401

        # Weak password rejected
        assert (
            client.post("/v1/auth/setup", json={"username": "owner", "password": "short"}).status_code == 422
        )

        # First-run setup succeeds once and sets HttpOnly cookie
        res = client.post(
            "/v1/auth/setup",
            json={"username": "owner@local", "display_name": "Owner", "password": "VeryStrongPassword!2026"},
        )
        assert res.status_code == 201
        set_cookie = res.headers.get("set-cookie", "")
        assert "continuum_session=" in set_cookie and "httponly" in set_cookie.lower()
        csrf = res.json()["csrf_token"]
        assert len(res.json()["recovery_codes"]) == 8

        # Second setup permanently blocked
        assert (
            client.post(
                "/v1/auth/setup",
                json={"username": "attacker", "password": "AnotherLongPassword!2026"},
            ).status_code
            == 403
        )

        # Verify Argon2id hash stored in isolated auth/auth.db (never plaintext!)
        owner_row = app.state.backend.auth.store.get_owner()
        assert owner_row is not None
        assert owner_row["password_hash"].startswith("$argon2id$")
        assert "VeryStrongPassword" not in owner_row["password_hash"]

        # 2. Triple CSRF defenses on cookie-authenticated mutations
        assert client.get("/v1/apps").status_code == 200
        # Missing CSRF header -> 403
        assert client.post("/v1/apps", json={"app_id": "a1", "name": "A1"}).status_code == 403
        # Wrong CSRF header -> 403
        assert (
            client.post("/v1/apps", headers={"X-Continuum-CSRF": "wrong"}, json={"app_id": "a1", "name": "A1"}).status_code
            == 403
        )
        # Cross-site Sec-Fetch-Site -> 403 even with CSRF token
        assert (
            client.post(
                "/v1/apps",
                headers={"X-Continuum-CSRF": csrf, "Sec-Fetch-Site": "cross-site"},
                json={"app_id": "a1", "name": "A1"},
            ).status_code
            == 403
        )
        # Mismatched Origin -> 403 even with CSRF token
        assert (
            client.post(
                "/v1/apps",
                headers={"X-Continuum-CSRF": csrf, "Origin": "https://evil.example"},
                json={"app_id": "a1", "name": "A1"},
            ).status_code
            == 403
        )
        # Valid same-origin CSRF -> 201
        assert (
            client.post(
                "/v1/apps",
                headers={"X-Continuum-CSRF": csrf},
                json={"app_id": "a1", "name": "A1"},
            ).status_code
            == 201
        )

        # Logout revokes session server-side (replaying saved cookie still fails)
        saved_cookie = client.cookies.get("continuum_session")
        assert client.post("/v1/auth/logout", headers={"X-Continuum-CSRF": csrf}).status_code == 200
        client.cookies.set("continuum_session", saved_cookie)
        assert client.get("/v1/auth/me").status_code == 401


def test_totp_anti_replay_recovery_codes_rate_limit_and_password_change(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    pw1 = "InitialStrongPassword!2026"
    pw2 = "RotatedStrongPassword!2027"

    with TestClient(app) as client:
        csrf_hdr, recovery_codes = _setup_owner(client, password=pw1)

        # Enable TOTP with real RFC 6238 verification
        setup_totp = client.post("/v1/auth/totp/setup", headers=csrf_hdr).json()
        secret = setup_totp["secret"]
        assert "otpauth://totp/" in setup_totp["provisioning_uri"]
        assert (
            client.post(
                "/v1/auth/totp/verify",
                headers=csrf_hdr,
                json={"setup_id": setup_totp["setup_id"], "code": "000000"},
            ).status_code
            == 422
        )
        code_now = generate_totp_code(secret)
        assert (
            client.post(
                "/v1/auth/totp/verify",
                headers=csrf_hdr,
                json={"setup_id": setup_totp["setup_id"], "code": code_now},
            ).status_code
            == 200
        )

        # Logout and test MFA login + anti-replay
        client.post("/v1/auth/logout", headers=csrf_hdr)
        r_pw = client.post("/v1/auth/login/password", json={"username": "owner@continuum.local", "password": pw1})
        assert r_pw.status_code == 200 and r_pw.json()["mfa_required"] is True
        mfa_tok = r_pw.json()["mfa_token"]
        # Still unauthenticated until MFA succeeds
        assert client.get("/v1/auth/me").status_code == 401

        # Replaying the exact same TOTP code used during activation is rejected (anti-replay!)
        assert (
            client.post("/v1/auth/login/mfa", json={"mfa_token": mfa_tok, "totp_code": code_now}).status_code == 401
        )

        # Single-use recovery code succeeds once, then rejected on replay
        rc0 = recovery_codes[0]
        r_mfa = client.post("/v1/auth/login/mfa", json={"mfa_token": mfa_tok, "recovery_code": rc0})
        assert r_mfa.status_code == 200 and r_mfa.json()["authenticated"] is True
        csrf2 = {"X-Continuum-CSRF": r_mfa.json()["csrf_token"]}

        # Create a second independent browser session (separate cookie jar, same running app)
        client2 = TestClient(app)
        r_p2 = client2.post("/v1/auth/login/password", json={"username": "owner@continuum.local", "password": pw1}).json()
        # Reusing rc0 fails
        assert (
            client2.post("/v1/auth/login/mfa", json={"mfa_token": r_p2["mfa_token"], "recovery_code": rc0}).status_code
            == 401
        )
        r_m2 = client2.post(
            "/v1/auth/login/mfa", json={"mfa_token": r_p2["mfa_token"], "recovery_code": recovery_codes[1]}
        )
        assert r_m2.status_code == 200
        assert client2.get("/v1/auth/me").status_code == 200

        # Changing password on client1 keeps client1 alive and revokes client2!
        assert (
            client.post(
                "/v1/auth/password",
                headers=csrf2,
                json={"current_password": pw1, "new_password": pw2},
            ).status_code
            == 200
        )
        assert client.get("/v1/auth/me").status_code == 200
        assert client2.get("/v1/auth/me").status_code == 401

        # Rate-limit lockout after 5 wrong passwords
        attacker = TestClient(app)
        for _ in range(4):
            r = attacker.post("/v1/auth/login/password", json={"username": "owner@continuum.local", "password": "wrong-password-123"})
            assert r.status_code == 401
        r5 = attacker.post("/v1/auth/login/password", json={"username": "owner@continuum.local", "password": "wrong-password-123"})
        assert r5.status_code == 429
        # Even right password is locked until window expires
        r6 = attacker.post("/v1/auth/login/password", json={"username": "owner@continuum.local", "password": pw2})
        assert r6.status_code == 429


def test_passkey_webauthn_es256_ed25519_and_attack_rejections(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)

    with TestClient(app, base_url="http://localhost:8799") as client:
        csrf_hdr, _ = _setup_owner(client)

        for label, maker in (("Windows Hello ES256", _make_es256_webauthn_pair), ("YubiKey Ed25519", _make_ed25519_webauthn_pair)):
            priv, cose, alg = maker()
            cred_id = secrets.token_bytes(32)

            opts = client.post("/v1/auth/passkeys/register/options", headers=csrf_hdr, json={"label": label}).json()
            att = _build_attestation_payload(
                challenge_b64=opts["publicKey"]["challenge"],
                rp_id="localhost",
                origin="http://localhost:8799",
                cred_id=cred_id,
                cose_bytes=cose,
                sign_count=10,
            )
            reg = client.post(
                "/v1/auth/passkeys/register/verify",
                headers=csrf_hdr,
                json={"challenge_id": opts["challenge_id"], "label": label, "transports": ["internal"], **att},
            )
            assert reg.status_code == 201, reg.text

            # Logout and authenticate passwordlessly via Passkey
            client.post("/v1/auth/logout", headers=csrf_hdr)
            l_opts = client.post("/v1/auth/passkeys/login/options").json()
            good_assert = _build_assertion_payload(
                priv_key=priv,
                alg=alg,
                challenge_b64=l_opts["publicKey"]["challenge"],
                rp_id="localhost",
                origin="http://localhost:8799",
                cred_id=cred_id,
                sign_count=11,
            )
            r_login = client.post(
                "/v1/auth/passkeys/login/verify",
                json={"challenge_id": l_opts["challenge_id"], **good_assert},
            )
            assert r_login.status_code == 200 and r_login.json()["authenticated"] is True
            csrf_hdr = {"X-Continuum-CSRF": r_login.json()["csrf_token"]}

            # Replay exact same challenge -> rejected!
            assert (
                client.post(
                    "/v1/auth/passkeys/login/verify",
                    json={"challenge_id": l_opts["challenge_id"], **good_assert},
                ).status_code
                == 401
            )

            # Negative tests on fresh challenges
            for bad_kwargs in (
                {"origin": "https://evil-phish.example", "sign_count": 12},
                {"rp_id": "evil.example", "sign_count": 12},
                {"tamper_sig": True, "sign_count": 12},
                {"flags": 0x01, "sign_count": 12},  # UV=0 rejected!
                {"sign_count": 11},  # Clone counter regression (11 <= 11) rejected!
            ):
                bad_opts = client.post("/v1/auth/passkeys/login/options").json()
                bad_assert = _build_assertion_payload(
                    priv_key=priv,
                    alg=alg,
                    challenge_b64=bad_opts["publicKey"]["challenge"],
                    rp_id=bad_kwargs.get("rp_id", "localhost"),
                    origin=bad_kwargs.get("origin", "http://localhost:8799"),
                    cred_id=cred_id,
                    flags=bad_kwargs.get("flags", 0x05),
                    sign_count=bad_kwargs["sign_count"],
                    tamper_sig=bad_kwargs.get("tamper_sig", False),
                )
                resp = client.post(
                    "/v1/auth/passkeys/login/verify",
                    json={"challenge_id": bad_opts["challenge_id"], **bad_assert},
                )
                assert resp.status_code == 401

        # Clone alert recorded in security audit log
        events = client.get("/v1/auth/events").json()["events"]
        assert any(e["event_type"] == "passkey_clone_alert" for e in events)


def test_oauth21_pkce_dpop_rotation_reuse_detection_and_rebuild_isolation(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)
    base = "http://localhost:8799"
    redirect_uri = "http://localhost:3000/callback"

    with TestClient(app, base_url=base) as client:
        csrf_hdr, _ = _setup_owner(client)

        # 1. Discovery metadata
        meta = client.get("/.well-known/oauth-authorization-server").json()
        assert meta["code_challenge_methods_supported"] == ["S256"]
        assert "ES256" in meta["dpop_signing_alg_values_supported"]

        # Unsafe redirect URIs rejected
        for bad_uri in ("javascript:alert(1)", "http://evil.com/cb", "https://app.example/cb*", "https://app.example/cb#frag"):
            r_bad = client.put(
                "/v1/apps/bad-app/installation",
                headers=csrf_hdr,
                json={"name": "Bad", "domain": "ledger", "redirect_uris": [bad_uri]},
            )
            assert r_bad.status_code == 422

        # Install OAuth 2.1 + DPoP app -> NO static key minted!
        inst = client.put(
            "/v1/apps/my-ledger/installation",
            headers=csrf_hdr,
            json={
                "name": "个人记账",
                "domain": "ledger",
                "redirect_uris": [redirect_uri],
                "require_dpop": True,
            },
        )
        assert inst.status_code == 200
        assert inst.json()["api_token"] is None
        assert inst.json()["oauth"]["require_dpop"] is True

        def _authorize(verifier: str, scope: str = "records:read records:write") -> str:
            challenge = compute_pkce_s256(verifier)
            r_auth = client.get(
                "/oauth/authorize",
                params={
                    "response_type": "code",
                    "client_id": "my-ledger",
                    "redirect_uri": redirect_uri,
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "state": "st-123",
                    "scope": scope,
                },
                follow_redirects=False,
            )
            assert r_auth.status_code == 302
            consent_url = urlsplit(r_auth.headers["location"])
            assert consent_url.path == "/"
            consent_id = parse_qs(consent_url.query)["oauth_consent"][0]
            decision = client.post(
                f"/v1/auth/oauth/consent/{consent_id}",
                headers=csrf_hdr,
                json={"approve": True},
            )
            assert decision.status_code == 200
            qs = parse_qs(urlsplit(decision.json()["redirect_to"]).query)
            assert qs["state"] == ["st-123"]
            return qs["code"][0]

        # 2. Authorization code exchange + Auth Code Replay revocation
        device_priv, device_jwk = _make_dpop_key_es256()
        verifier1 = "v" * 64
        code1 = _authorize(verifier1)

        # Missing DPoP header rejected!
        assert (
            client.post(
                "/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "client_id": "my-ledger",
                    "code": code1,
                    "redirect_uri": redirect_uri,
                    "code_verifier": verifier1,
                },
            ).status_code
            == 400
        )

        # Private key field in DPoP JWK rejected!
        bad_priv_proof = _sign_dpop_proof(
            device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token", extra_jwk={"d": "leaked"}
        )
        assert (
            client.post(
                "/oauth/token",
                headers={"DPoP": bad_priv_proof},
                data={
                    "grant_type": "authorization_code",
                    "client_id": "my-ledger",
                    "code": code1,
                    "redirect_uri": redirect_uri,
                    "code_verifier": verifier1,
                },
            ).status_code
            == 400
        )

        # Wrong PKCE verifier rejected!
        p_wrong_v = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        assert (
            client.post(
                "/oauth/token",
                headers={"DPoP": p_wrong_v},
                data={
                    "grant_type": "authorization_code",
                    "client_id": "my-ledger",
                    "code": code1,
                    "redirect_uri": redirect_uri,
                    "code_verifier": "x" * 64,
                },
            ).status_code
            == 400
        )

        # Valid exchange succeeds
        p_tok1 = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        t1 = client.post(
            "/oauth/token",
            headers={"DPoP": p_tok1},
            data={
                "grant_type": "authorization_code",
                "client_id": "my-ledger",
                "code": code1,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier1,
            },
        )
        assert t1.status_code == 200, t1.text
        at1 = t1.json()["access_token"]
        assert t1.json()["token_type"] == "DPoP"

        # Replaying code1 MUST fail AND immediately revoke at1!
        p_replay = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        assert (
            client.post(
                "/oauth/token",
                headers={"DPoP": p_replay},
                data={
                    "grant_type": "authorization_code",
                    "client_id": "my-ledger",
                    "code": code1,
                    "redirect_uri": redirect_uri,
                    "code_verifier": verifier1,
                },
            ).status_code
            == 400
        )
        p_api_dead = _sign_dpop_proof(device_priv, device_jwk, htm="GET", htu=f"{base}/v1/records", access_token=at1)
        assert (
            client.get("/v1/records", headers={"Authorization": f"DPoP {at1}", "DPoP": p_api_dead}).status_code == 401
        )

        # 3. Fresh authorization -> full DPoP API access & adversarial checks
        verifier2 = "w" * 64
        code2 = _authorize(verifier2, scope="records:read records:write blobs")
        p_tok2 = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        t2 = client.post(
            "/oauth/token",
            headers={"DPoP": p_tok2},
            data={
                "grant_type": "authorization_code",
                "client_id": "my-ledger",
                "code": code2,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier2,
            },
        ).json()
        at2, rt1 = t2["access_token"], t2["refresh_token"]

        # Use clean separate TestClient (no admin cookies!) for app API calls
        app_client = TestClient(app, base_url=base)
        # Downgrading DPoP token to Bearer MUST be rejected!
        assert app_client.get("/v1/records", headers={"Authorization": f"Bearer {at2}"}).status_code == 401

        # Valid DPoP POST /v1/records succeeds!
        p_write = _sign_dpop_proof(
            device_priv, device_jwk, htm="POST", htu=f"{base}/v1/records", access_token=at2, jti="jti-write-1"
        )
        r_rec = app_client.post(
            "/v1/records",
            headers={"Authorization": f"DPoP {at2}", "DPoP": p_write},
            json={"domain": "ledger", "kind": "expense", "data": {"amount": 42}},
        )
        assert r_rec.status_code == 201, r_rec.text

        upload_proof = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/v1/blobs", access_token=at2)
        upload = app_client.post(
            "/v1/blobs", headers={"Authorization": f"DPoP {at2}", "DPoP": upload_proof}, content=b"receipt"
        )
        assert upload.status_code == 201, upload.text
        encoded_path = upload.json()["url"].replace(":", "%3A")
        download_proof = _sign_dpop_proof(device_priv, device_jwk, htm="GET", htu=f"{base}{encoded_path}", access_token=at2)
        downloaded = app_client.get(encoded_path, headers={"Authorization": f"DPoP {at2}", "DPoP": download_proof})
        assert downloaded.status_code == 200 and downloaded.content == b"receipt"

        # Replaying the exact same DPoP proof (same jti) is REJECTED!
        assert (
            app_client.post(
                "/v1/records",
                headers={"Authorization": f"DPoP {at2}", "DPoP": p_write},
                json={"domain": "ledger", "kind": "expense", "data": {"amount": 99}},
            ).status_code
            == 401
        )

        # Attacker device key (different jkt) with stolen at2 is REJECTED!
        evil_priv, evil_jwk = _make_dpop_key_es256()
        p_evil = _sign_dpop_proof(evil_priv, evil_jwk, htm="GET", htu=f"{base}/v1/records", access_token=at2)
        assert (
            app_client.get("/v1/records", headers={"Authorization": f"DPoP {at2}", "DPoP": p_evil}).status_code
            == 401
        )

        # Wrong htm / htu / missing ath all REJECTED!
        p_wrong_htm = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/v1/records", access_token=at2)
        assert (
            app_client.get("/v1/records", headers={"Authorization": f"DPoP {at2}", "DPoP": p_wrong_htm}).status_code
            == 401
        )
        p_no_ath = _sign_dpop_proof(device_priv, device_jwk, htm="GET", htu=f"{base}/v1/records", access_token=None)
        assert (
            app_client.get("/v1/records", headers={"Authorization": f"DPoP {at2}", "DPoP": p_no_ath}).status_code
            == 401
        )

        # 4. Refresh Token Rotation + Reuse Detection Circuit-Breaker!
        # Wrong device key cannot refresh
        p_ref_evil = _sign_dpop_proof(evil_priv, evil_jwk, htm="POST", htu=f"{base}/oauth/token")
        assert (
            app_client.post(
                "/oauth/token",
                headers={"DPoP": p_ref_evil},
                data={"grant_type": "refresh_token", "client_id": "my-ledger", "refresh_token": rt1},
            ).status_code
            == 400
        )

        # Legitimate refresh rotates rt1 -> (at3, rt2) and immediately invalidates at2
        p_ref1 = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        r_ref = app_client.post(
            "/oauth/token",
            headers={"DPoP": p_ref1},
            data={"grant_type": "refresh_token", "client_id": "my-ledger", "refresh_token": rt1},
        )
        assert r_ref.status_code == 200, r_ref.text
        at3, rt2 = r_ref.json()["access_token"], r_ref.json()["refresh_token"]

        # Old at2 is revoked; new at3 works
        p_old_at = _sign_dpop_proof(device_priv, device_jwk, htm="GET", htu=f"{base}/v1/records", access_token=at2)
        assert app_client.get("/v1/records", headers={"Authorization": f"DPoP {at2}", "DPoP": p_old_at}).status_code == 401

        p_new_at = _sign_dpop_proof(device_priv, device_jwk, htm="GET", htu=f"{base}/v1/records", access_token=at3)
        assert app_client.get("/v1/records", headers={"Authorization": f"DPoP {at3}", "DPoP": p_new_at}).status_code == 200

        # BREACH SIMULATION: Reusing already-rotated rt1 triggers FULL FAMILY REVOCATION (kills at3 & rt2!)
        p_reuse = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        assert (
            app_client.post(
                "/oauth/token",
                headers={"DPoP": p_reuse},
                data={"grant_type": "refresh_token", "client_id": "my-ledger", "refresh_token": rt1},
            ).status_code
            == 400
        )

        # Both at3 and rt2 are now DEAD!
        p_at3_dead = _sign_dpop_proof(device_priv, device_jwk, htm="GET", htu=f"{base}/v1/records", access_token=at3)
        assert app_client.get("/v1/records", headers={"Authorization": f"DPoP {at3}", "DPoP": p_at3_dead}).status_code == 401
        p_rt2_dead = _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")
        assert (
            app_client.post(
                "/oauth/token",
                headers={"DPoP": p_rt2_dead},
                data={"grant_type": "refresh_token", "client_id": "my-ledger", "refresh_token": rt2},
            ).status_code
            == 400
        )

        # 5. Expiring Service Token lifecycle + Vault Rebuild preserves Auth DB 100%
        svc = client.post(
            "/v1/apps/my-ledger/tokens",
            headers=csrf_hdr,
            json={"label": "MCP Sync", "expires_in_days": 7},
        )
        assert svc.status_code == 201
        svc_token = svc.json()["api_token"]
        svc_id = svc.json()["token"]["token_id"]

        svc_client = TestClient(app, base_url=base)
        assert svc_client.get("/v1/records", headers={"Authorization": f"Bearer {svc_token}"}).status_code == 200

        # Vault rebuild leaves the separate auth database intact.
        assert client.post("/v1/rebuild", headers=csrf_hdr).status_code == 200
        assert client.get("/v1/auth/me").status_code == 200
        events = client.get("/v1/auth/events").json()["events"]
        assert any(e["event_type"] == "oauth_refresh_reuse_alert" for e in events)
        assert any(e["event_type"] == "oauth_code_replay_alert" for e in events)
        assert any(e["event_type"] == "dpop_mismatch_alert" for e in events)

        # Revoke service token -> immediately 401
        assert client.delete(f"/v1/apps/my-ledger/tokens/{svc_id}", headers=csrf_hdr).status_code == 200
        assert svc_client.get("/v1/records", headers={"Authorization": f"Bearer {svc_token}"}).status_code == 401

        verifier = "r" * 64
        read_code = _authorize(verifier, scope="records:read")
        read_grant = client.post(
            "/oauth/token",
            headers={"DPoP": _sign_dpop_proof(device_priv, device_jwk, htm="POST", htu=f"{base}/oauth/token")},
            data={
                "grant_type": "authorization_code", "client_id": "my-ledger", "code": read_code,
                "redirect_uri": redirect_uri, "code_verifier": verifier,
            },
        )
        assert read_grant.status_code == 200 and read_grant.json()["scope"] == "records:read"
        read_token = read_grant.json()["access_token"]
        for method, path, body, expected in (
            ("GET", "/v1/records", None, 200),
            ("POST", "/v1/records/query", {"domains": ["ledger"]}, 200),
            ("POST", "/v1/records", {"domain": "ledger", "kind": "expense", "data": {"amount": 5}}, 403),
            ("POST", "/v1/search", {"query": "ledger"}, 403),
            ("PUT", "/v1/kv/my-ledger/note", {"value": "blocked"}, 403),
        ):
            proof = _sign_dpop_proof(device_priv, device_jwk, htm=method, htu=f"{base}{path}", access_token=read_token)
            res = app_client.request(method, path, headers={"Authorization": f"DPoP {read_token}", "DPoP": proof}, json=body)
            assert res.status_code == expected, res.text
            if expected == 403:
                assert 'error="insufficient_scope"' in res.headers["www-authenticate"]


def test_frontend_sdk_route_and_cross_origin_dpop_cors(tmp_path: Path) -> None:
    app = create_backend_app(tmp_path / "data", enable_semantic_search=False)

    with TestClient(app, base_url="http://localhost:8799") as client:
        sdk = client.get("/sdk/continuum.js", headers={"Origin": "http://localhost:3000"})
        assert sdk.status_code == 200
        assert "javascript" in sdk.headers["content-type"]
        assert sdk.headers.get("x-content-type-options") == "nosniff"
        assert sdk.headers.get("access-control-allow-origin") == "*"
        assert "export class ContinuumClient" in sdk.text
        assert 'typ: "dpop+jwt"' in sdk.text

        # Cross-origin preflight for DPoP + Authorization headers succeeds
        preflight = client.options(
            "/v1/records/query",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,dpop,content-type",
            },
        )
        assert preflight.status_code == 200
        allowed = preflight.headers.get("access-control-allow-headers", "").lower()
        assert "dpop" in allowed and "authorization" in allowed

