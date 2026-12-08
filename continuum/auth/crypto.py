"""State-of-the-art cryptographic primitives for Continuum Unified Auth.

Implements:
- Argon2id password hashing (OWASP recommended parameters via argon2-cffi)
- RFC 6238 TOTP (6-digit, 30s period, single-use step anti-replay)
- High-entropy one-time recovery codes
- Strict RFC 8949 CBOR decoder + COSE public key parsing (ES256, EdDSA, RS256)
- W3C WebAuthn Level 2/3 registration & assertion cryptographic verification
- RFC 7636 PKCE S256 verification
- RFC 9449 DPoP Proof-of-Possession JWT verification + RFC 7638 JWK Thumbprints
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import struct
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

from argon2 import PasswordHasher, Type as Argon2Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa, utils as asym_utils

# OWASP minimum recommended Argon2id parameters (64 MiB memory, 3 iterations, 4 lanes)
_ARGON2 = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
    hash_len=32,
    salt_len=16,
    type=Argon2Type.ID,
)

# RFC 7636 PKCE verifier charset: [A-Z] / [a-z] / [0-9] / "-" / "." / "_" / "~" (43..128 chars)
_PKCE_VERIFIER_RE = re.compile(r"^[A-Za-z0-9\-._~]{43,128}$")
_PKCE_CHALLENGE_RE = re.compile(r"^[A-Za-z0-9\-_]{43,128}$")

# Private key JWK members that MUST NEVER appear in a DPoP public JWK
_PRIVATE_JWK_FIELDS = frozenset({"d", "p", "q", "dp", "dq", "qi", "oth", "k"})

# Supported COSE algorithms for WebAuthn / Passkeys
COSE_ALG_ES256 = -7
COSE_ALG_EDDSA = -8
COSE_ALG_RS256 = -257
SUPPORTED_COSE_ALGS = frozenset({COSE_ALG_ES256, COSE_ALG_EDDSA, COSE_ALG_RS256})

SUPPORTED_DPOP_ALGS = frozenset({"ES256", "EdDSA", "RS256"})


class AuthCryptoError(ValueError):
    """Raised when cryptographic or protocol validation fails."""


class WebAuthnCloneError(AuthCryptoError):
    """Raised when an authenticator signCount fails to increase (possible cloned authenticator)."""


@dataclass(frozen=True)
class WebAuthnRegistrationResult:
    credential_id: str  # base64url without padding
    public_key_cose: bytes
    cose_alg: int
    sign_count: int
    aaguid: str
    backup_eligible: bool
    backup_state: bool
    user_verified: bool


@dataclass(frozen=True)
class WebAuthnAssertionResult:
    sign_count: int
    user_verified: bool
    backup_eligible: bool
    backup_state: bool


@dataclass(frozen=True)
class DPoPProof:
    jkt: str
    jti: str
    htm: str
    htu: str
    iat: int
    alg: str
    ath: str | None = None


# ---------------- Base64URL & Hashing Helpers ----------------


def b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64url_decode(encoded: str) -> bytes:
    if not isinstance(encoded, str) or not encoded:
        raise AuthCryptoError("Invalid base64url value")
    cleaned = encoded.strip()
    pad_len = (-len(cleaned)) % 4
    try:
        return base64.urlsafe_b64decode((cleaned + ("=" * pad_len)).encode("ascii"))
    except Exception as exc:
        raise AuthCryptoError("Malformed base64url encoding") from exc


def hash_secret(raw: str, *, domain: str = "continuum.auth.v1") -> str:
    """Domain-separated SHA-256 hex digest for high-entropy opaque tokens & recovery codes."""
    return hashlib.sha256(f"{domain}:{raw}".encode("utf-8")).hexdigest()


def constant_time_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


# ---------------- Argon2id Password Hashing ----------------


def validate_password_strength(password: str) -> None:
    if not isinstance(password, str) or len(password) < 12:
        raise AuthCryptoError("密码长度至少需要 12 个字符。")
    if len(password) > 256:
        raise AuthCryptoError("密码长度不能超过 256 个字符。")
    if password.strip() != password:
        raise AuthCryptoError("密码首尾不能包含空白字符。")


def hash_password(password: str) -> str:
    validate_password_strength(password)
    return _ARGON2.hash(password)


def verify_password(password_hash: str, password: str) -> tuple[bool, bool]:
    """Verify an Argon2id hash. Returns (is_valid, needs_rehash)."""
    if not password_hash or not password:
        return False, False
    try:
        ok = _ARGON2.verify(password_hash, password)
        if not ok:
            return False, False
        return True, _ARGON2.check_needs_rehash(password_hash)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False, False


# ---------------- RFC 6238 TOTP (Pure Python) ----------------


def generate_totp_secret(num_bytes: int = 20) -> str:
    """Generate a 160-bit RFC 4226/6238 Base32 secret (no padding)."""
    return base64.b32encode(secrets.token_bytes(num_bytes)).decode("ascii").rstrip("=")


def totp_provisioning_uri(secret: str, *, account_name: str, issuer: str = "Continuum") -> str:
    label = f"{quote(issuer)}:{quote(account_name)}"
    return (
        f"otpauth://totp/{label}"
        f"?secret={quote(secret)}&issuer={quote(issuer)}&algorithm=SHA1&digits=6&period=30"
    )


def _hotp_value(secret_bytes: bytes, counter: int, digits: int = 6) -> str:
    msg = struct.pack(">Q", counter)
    digest = hmac.new(secret_bytes, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code_int = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(code_int % (10**digits)).zfill(digits)


def _decode_base32_secret(secret: str) -> bytes:
    normalized = secret.strip().replace(" ", "").replace("-", "").upper()
    pad = (-len(normalized)) % 8
    try:
        return base64.b32decode(normalized + ("=" * pad), casefold=True)
    except Exception as exc:
        raise AuthCryptoError("Invalid TOTP base32 secret") from exc


def generate_totp_code(secret: str, *, at_time: float | None = None, period: int = 30) -> str:
    step = int((time.time() if at_time is None else at_time) // period)
    return _hotp_value(_decode_base32_secret(secret), step)


def verify_totp_code(
    secret: str,
    code: str,
    *,
    last_used_step: int | None = None,
    at_time: float | None = None,
    period: int = 30,
    skew_steps: int = 1,
) -> int | None:
    """Verify a 6-digit TOTP code with anti-replay step checking.

    Returns the matched integer time-step if valid (and strictly greater than
    ``last_used_step``), or ``None`` if invalid / replayed.
    """
    cleaned = re.sub(r"[\s\-]", "", (code or "").strip())
    if not re.fullmatch(r"\d{6}", cleaned):
        return None
    secret_bytes = _decode_base32_secret(secret)
    current_step = int((time.time() if at_time is None else at_time) // period)
    for delta in range(-skew_steps, skew_steps + 1):
        candidate_step = current_step + delta
        if candidate_step < 0:
            continue
        if last_used_step is not None and candidate_step <= last_used_step:
            continue
        expected = _hotp_value(secret_bytes, candidate_step)
        if hmac.compare_digest(cleaned, expected):
            return candidate_step
    return None


# ---------------- One-Time Recovery Codes ----------------


_RECOVERY_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # Crockford-like unambiguous 32-char alphabet (5 bits/char)


def generate_recovery_codes(count: int = 8) -> list[str]:
    """Generate ``count`` one-time recovery codes (16 chars = 80 bits entropy each)."""
    codes: list[str] = []
    for _ in range(count):
        chars = "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(16))
        codes.append(f"{chars[0:4]}-{chars[4:8]}-{chars[8:12]}-{chars[12:16]}")
    return codes


def normalize_recovery_code(raw: str) -> str:
    return re.sub(r"[\s\-]", "", (raw or "").strip()).upper()


# ---------------- RFC 7636 PKCE (S256 Mandatory) ----------------


def compute_pkce_s256(code_verifier: str) -> str:
    if not isinstance(code_verifier, str) or not _PKCE_VERIFIER_RE.fullmatch(code_verifier):
        raise AuthCryptoError("Invalid PKCE code_verifier format (must be 43-128 unreserved chars)")
    return b64url_encode(hashlib.sha256(code_verifier.encode("ascii")).digest())


def validate_pkce_challenge(code_challenge: str, method: str) -> None:
    if method != "S256":
        raise AuthCryptoError("PKCE code_challenge_method must be 'S256'")
    if not isinstance(code_challenge, str) or not _PKCE_CHALLENGE_RE.fullmatch(code_challenge):
        raise AuthCryptoError("Invalid PKCE code_challenge format")


def verify_pkce_s256(code_verifier: str, expected_challenge: str) -> bool:
    try:
        computed = compute_pkce_s256(code_verifier)
    except AuthCryptoError:
        return False
    return constant_time_equal(computed, expected_challenge)


# ---------------- Minimal Strict RFC 8949 CBOR Decoder ----------------


def _read_cbor_uint(data: bytes, offset: int, ai: int) -> tuple[int, int]:
    if ai < 24:
        return ai, offset
    if ai == 24:
        if offset + 1 > len(data):
            raise AuthCryptoError("Truncated CBOR uint8")
        return data[offset], offset + 1
    if ai == 25:
        if offset + 2 > len(data):
            raise AuthCryptoError("Truncated CBOR uint16")
        return struct.unpack_from(">H", data, offset)[0], offset + 2
    if ai == 26:
        if offset + 4 > len(data):
            raise AuthCryptoError("Truncated CBOR uint32")
        return struct.unpack_from(">I", data, offset)[0], offset + 4
    if ai == 27:
        if offset + 8 > len(data):
            raise AuthCryptoError("Truncated CBOR uint64")
        return struct.unpack_from(">Q", data, offset)[0], offset + 8
    raise AuthCryptoError(f"Unsupported CBOR additional info: {ai}")


def decode_cbor_at(data: bytes, offset: int = 0, *, max_depth: int = 16) -> tuple[Any, int]:
    """Decode one CBOR item starting at ``offset``; returns (value, next_offset)."""
    if max_depth <= 0:
        raise AuthCryptoError("CBOR nesting depth exceeded")
    if offset >= len(data):
        raise AuthCryptoError("Unexpected end of CBOR data")

    initial = data[offset]
    offset += 1
    major = initial >> 5
    ai = initial & 0x1F

    if major == 0:  # unsigned integer
        return _read_cbor_uint(data, offset, ai)

    if major == 1:  # negative integer
        val, offset = _read_cbor_uint(data, offset, ai)
        return -1 - val, offset

    if major == 2:  # byte string
        length, offset = _read_cbor_uint(data, offset, ai)
        if offset + length > len(data):
            raise AuthCryptoError("Truncated CBOR byte string")
        return data[offset : offset + length], offset + length

    if major == 3:  # UTF-8 text string
        length, offset = _read_cbor_uint(data, offset, ai)
        if offset + length > len(data):
            raise AuthCryptoError("Truncated CBOR text string")
        try:
            text = data[offset : offset + length].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AuthCryptoError("Invalid UTF-8 in CBOR text string") from exc
        return text, offset + length

    if major == 4:  # array
        count, offset = _read_cbor_uint(data, offset, ai)
        if count > 4096:
            raise AuthCryptoError("CBOR array too large")
        items = []
        for _ in range(count):
            item, offset = decode_cbor_at(data, offset, max_depth=max_depth - 1)
            items.append(item)
        return items, offset

    if major == 5:  # map
        count, offset = _read_cbor_uint(data, offset, ai)
        if count > 4096:
            raise AuthCryptoError("CBOR map too large")
        mapping: dict[Any, Any] = {}
        for _ in range(count):
            k, offset = decode_cbor_at(data, offset, max_depth=max_depth - 1)
            v, offset = decode_cbor_at(data, offset, max_depth=max_depth - 1)
            mapping[k] = v
        return mapping, offset

    if major == 6:  # semantic tag
        _, offset = _read_cbor_uint(data, offset, ai)
        return decode_cbor_at(data, offset, max_depth=max_depth - 1)

    if major == 7:  # simple / float
        if ai == 20:
            return False, offset
        if ai == 21:
            return True, offset
        if ai in (22, 23):
            return None, offset
        if ai == 25:
            if offset + 2 > len(data):
                raise AuthCryptoError("Truncated CBOR float16")
            return struct.unpack_from(">e", data, offset)[0], offset + 2
        if ai == 26:
            if offset + 4 > len(data):
                raise AuthCryptoError("Truncated CBOR float32")
            return struct.unpack_from(">f", data, offset)[0], offset + 4
        if ai == 27:
            if offset + 8 > len(data):
                raise AuthCryptoError("Truncated CBOR float64")
            return struct.unpack_from(">d", data, offset)[0], offset + 8
        raise AuthCryptoError(f"Unsupported CBOR simple value: {ai}")

    raise AuthCryptoError(f"Unknown CBOR major type: {major}")


def decode_cbor(data: bytes) -> Any:
    val, end = decode_cbor_at(data, 0)
    if end != len(data):
        raise AuthCryptoError("Trailing bytes after CBOR object")
    return val


# ---------------- COSE Public Key Parsing & WebAuthn Verification ----------------


def cose_to_public_key(cose_bytes: bytes) -> tuple[int, Any]:
    """Decode a CBOR COSE_Key and return (cose_alg, cryptography_public_key)."""
    cose_map = decode_cbor(cose_bytes)
    if not isinstance(cose_map, dict):
        raise AuthCryptoError("COSE key must be a CBOR map")

    kty = cose_map.get(1)
    alg = cose_map.get(3)
    if alg not in SUPPORTED_COSE_ALGS:
        raise AuthCryptoError(f"Unsupported COSE algorithm: {alg}")

    if alg == COSE_ALG_ES256:
        if kty != 2 or cose_map.get(-1) != 1:
            raise AuthCryptoError("ES256 COSE key must be EC2 P-256 (kty=2, crv=1)")
        x_bytes = cose_map.get(-2)
        y_bytes = cose_map.get(-3)
        if not isinstance(x_bytes, bytes) or not isinstance(y_bytes, bytes) or len(x_bytes) != 32 or len(y_bytes) != 32:
            raise AuthCryptoError("Invalid P-256 coordinate lengths in COSE key")
        pub_nums = ec.EllipticCurvePublicNumbers(
            int.from_bytes(x_bytes, "big"),
            int.from_bytes(y_bytes, "big"),
            ec.SECP256R1(),
        )
        return COSE_ALG_ES256, pub_nums.public_key()

    if alg == COSE_ALG_EDDSA:
        if kty != 1 or cose_map.get(-1) != 6:
            raise AuthCryptoError("EdDSA COSE key must be OKP Ed25519 (kty=1, crv=6)")
        x_bytes = cose_map.get(-2)
        if not isinstance(x_bytes, bytes) or len(x_bytes) != 32:
            raise AuthCryptoError("Invalid Ed25519 public key length in COSE key")
        return COSE_ALG_EDDSA, ed25519.Ed25519PublicKey.from_public_bytes(x_bytes)

    if alg == COSE_ALG_RS256:
        if kty != 3:
            raise AuthCryptoError("RS256 COSE key must be RSA (kty=3)")
        n_bytes = cose_map.get(-1)
        e_bytes = cose_map.get(-2)
        if not isinstance(n_bytes, bytes) or not isinstance(e_bytes, bytes):
            raise AuthCryptoError("Invalid RSA parameters in COSE key")
        pub_key = rsa.RSAPublicNumbers(
            int.from_bytes(e_bytes, "big"),
            int.from_bytes(n_bytes, "big"),
        ).public_key()
        if pub_key.key_size < 2048:
            raise AuthCryptoError("RSA public key must be at least 2048 bits")
        return COSE_ALG_RS256, pub_key

    raise AuthCryptoError(f"Unsupported COSE algorithm: {alg}")


def _verify_client_data(
    client_data_raw: bytes,
    *,
    expected_type: str,
    expected_challenge_b64: str,
    expected_origins: set[str],
) -> dict[str, Any]:
    try:
        client_data = json.loads(client_data_raw.decode("utf-8"))
    except Exception as exc:
        raise AuthCryptoError("Malformed WebAuthn clientDataJSON") from exc

    if not isinstance(client_data, dict):
        raise AuthCryptoError("WebAuthn clientDataJSON must be a JSON object")
    if client_data.get("type") != expected_type:
        raise AuthCryptoError(f"Unexpected WebAuthn ceremony type: {client_data.get('type')}")

    got_challenge = str(client_data.get("challenge") or "")
    if not constant_time_equal(got_challenge, expected_challenge_b64):
        raise AuthCryptoError("WebAuthn challenge mismatch")

    got_origin = str(client_data.get("origin") or "")
    if got_origin not in expected_origins:
        raise AuthCryptoError(f"WebAuthn origin mismatch: {got_origin}")

    if client_data.get("crossOrigin") is True:
        raise AuthCryptoError("Cross-origin WebAuthn ceremonies are forbidden")

    return client_data


def _parse_auth_data_header(auth_data: bytes, *, expected_rp_id: str) -> tuple[int, int]:
    if len(auth_data) < 37:
        raise AuthCryptoError("WebAuthn authenticatorData too short")
    rp_id_hash = auth_data[:32]
    expected_hash = hashlib.sha256(expected_rp_id.encode("utf-8")).digest()
    if not hmac.compare_digest(rp_id_hash, expected_hash):
        raise AuthCryptoError("WebAuthn rpIdHash mismatch")
    flags = auth_data[32]
    sign_count = struct.unpack_from(">I", auth_data, 33)[0]
    if not (flags & 0x01):  # UP (User Present)
        raise AuthCryptoError("WebAuthn User Present (UP) flag not set")
    return flags, sign_count


def verify_webauthn_registration(
    *,
    client_data_b64: str,
    attestation_object_b64: str,
    expected_challenge_b64: str,
    expected_rp_id: str,
    expected_origins: set[str],
    raw_id_b64: str | None = None,
    require_uv: bool = True,
) -> WebAuthnRegistrationResult:
    """Verify a W3C WebAuthn navigator.credentials.create() response and extract the COSE public key."""
    client_data_raw = b64url_decode(client_data_b64)
    _verify_client_data(
        client_data_raw,
        expected_type="webauthn.create",
        expected_challenge_b64=expected_challenge_b64,
        expected_origins=expected_origins,
    )

    att_raw = b64url_decode(attestation_object_b64)
    att_obj = decode_cbor(att_raw)
    if not isinstance(att_obj, dict) or not isinstance(att_obj.get("authData"), bytes):
        raise AuthCryptoError("Malformed WebAuthn attestationObject")

    auth_data: bytes = att_obj["authData"]
    flags, sign_count = _parse_auth_data_header(auth_data, expected_rp_id=expected_rp_id)

    user_verified = bool(flags & 0x04)
    backup_eligible = bool(flags & 0x08)
    backup_state = bool(flags & 0x10)
    attested_cred_data = bool(flags & 0x40)

    if require_uv and not user_verified:
        raise AuthCryptoError("WebAuthn User Verification (UV) is required")
    if not attested_cred_data:
        raise AuthCryptoError("WebAuthn registration missing attestedCredentialData (AT flag)")
    if len(auth_data) < 37 + 16 + 2:
        raise AuthCryptoError("Truncated WebAuthn attestedCredentialData")

    aaguid_bytes = auth_data[37:53]
    aaguid = (
        f"{aaguid_bytes[0:4].hex()}-{aaguid_bytes[4:6].hex()}-{aaguid_bytes[6:8].hex()}-"
        f"{aaguid_bytes[8:10].hex()}-{aaguid_bytes[10:16].hex()}"
    )
    cred_id_len = struct.unpack_from(">H", auth_data, 53)[0]
    if cred_id_len == 0 or cred_id_len > 1023 or 55 + cred_id_len >= len(auth_data):
        raise AuthCryptoError("Invalid WebAuthn credentialId length")

    cred_id_bytes = auth_data[55 : 55 + cred_id_len]
    cred_id_b64 = b64url_encode(cred_id_bytes)
    if raw_id_b64 is not None and not constant_time_equal(b64url_encode(b64url_decode(raw_id_b64)), cred_id_b64):
        raise AuthCryptoError("WebAuthn rawId does not match attested credentialId")

    cose_start = 55 + cred_id_len
    _, cose_end = decode_cbor_at(auth_data, cose_start)
    cose_bytes = auth_data[cose_start:cose_end]

    cose_alg, _ = cose_to_public_key(cose_bytes)
    return WebAuthnRegistrationResult(
        credential_id=cred_id_b64,
        public_key_cose=cose_bytes,
        cose_alg=cose_alg,
        sign_count=sign_count,
        aaguid=aaguid,
        backup_eligible=backup_eligible,
        backup_state=backup_state,
        user_verified=user_verified,
    )


def verify_webauthn_assertion(
    *,
    client_data_b64: str,
    authenticator_data_b64: str,
    signature_b64: str,
    stored_public_key_cose: bytes,
    stored_sign_count: int,
    expected_challenge_b64: str,
    expected_rp_id: str,
    expected_origins: set[str],
    require_uv: bool = True,
) -> WebAuthnAssertionResult:
    """Verify a W3C WebAuthn navigator.credentials.get() cryptographic assertion."""
    client_data_raw = b64url_decode(client_data_b64)
    _verify_client_data(
        client_data_raw,
        expected_type="webauthn.get",
        expected_challenge_b64=expected_challenge_b64,
        expected_origins=expected_origins,
    )

    auth_data = b64url_decode(authenticator_data_b64)
    flags, new_sign_count = _parse_auth_data_header(auth_data, expected_rp_id=expected_rp_id)

    user_verified = bool(flags & 0x04)
    backup_eligible = bool(flags & 0x08)
    backup_state = bool(flags & 0x10)

    if require_uv and not user_verified:
        raise AuthCryptoError("WebAuthn User Verification (UV) is required for passwordless login")

    signature = b64url_decode(signature_b64)
    cose_alg, pub_key = cose_to_public_key(stored_public_key_cose)
    signed_payload = auth_data + hashlib.sha256(client_data_raw).digest()

    try:
        if cose_alg == COSE_ALG_ES256:
            pub_key.verify(signature, signed_payload, ec.ECDSA(hashes.SHA256()))
        elif cose_alg == COSE_ALG_EDDSA:
            pub_key.verify(signature, signed_payload)
        elif cose_alg == COSE_ALG_RS256:
            pub_key.verify(signature, signed_payload, padding.PKCS1v15(), hashes.SHA256())
        else:
            raise AuthCryptoError(f"Unsupported stored COSE algorithm: {cose_alg}")
    except InvalidSignature as exc:
        raise AuthCryptoError("Invalid WebAuthn assertion signature") from exc

    # W3C WebAuthn §7.2 step 21: signCount monotonicity check against cloned authenticators
    if (new_sign_count > 0 or stored_sign_count > 0) and new_sign_count <= stored_sign_count:
        raise WebAuthnCloneError(
            f"WebAuthn authenticator signCount regression ({new_sign_count} <= {stored_sign_count}); possible clone"
        )

    return WebAuthnAssertionResult(
        sign_count=new_sign_count,
        user_verified=user_verified,
        backup_eligible=backup_eligible,
        backup_state=backup_state,
    )


# ---------------- RFC 7638 JWK Thumbprint & RFC 9449 DPoP Proof Verification ----------------


def _public_key_from_jwk(jwk: dict[str, Any], alg: str) -> Any:
    if not isinstance(jwk, dict):
        raise AuthCryptoError("DPoP header 'jwk' must be a JSON object")
    if _PRIVATE_JWK_FIELDS.intersection(jwk.keys()):
        raise AuthCryptoError("DPoP 'jwk' must NOT contain private key material")

    kty = jwk.get("kty")
    if alg == "ES256":
        if kty != "EC" or jwk.get("crv") != "P-256":
            raise AuthCryptoError("DPoP ES256 requires EC P-256 JWK")
        x_bytes = b64url_decode(str(jwk.get("x") or ""))
        y_bytes = b64url_decode(str(jwk.get("y") or ""))
        if len(x_bytes) != 32 or len(y_bytes) != 32:
            raise AuthCryptoError("Invalid EC P-256 JWK coordinates")
        return ec.EllipticCurvePublicNumbers(
            int.from_bytes(x_bytes, "big"),
            int.from_bytes(y_bytes, "big"),
            ec.SECP256R1(),
        ).public_key()

    if alg == "EdDSA":
        if kty != "OKP" or jwk.get("crv") != "Ed25519":
            raise AuthCryptoError("DPoP EdDSA requires OKP Ed25519 JWK")
        x_bytes = b64url_decode(str(jwk.get("x") or ""))
        if len(x_bytes) != 32:
            raise AuthCryptoError("Invalid Ed25519 JWK public key")
        return ed25519.Ed25519PublicKey.from_public_bytes(x_bytes)

    if alg == "RS256":
        if kty != "RSA":
            raise AuthCryptoError("DPoP RS256 requires RSA JWK")
        n_bytes = b64url_decode(str(jwk.get("n") or ""))
        e_bytes = b64url_decode(str(jwk.get("e") or ""))
        pub = rsa.RSAPublicNumbers(
            int.from_bytes(e_bytes, "big"),
            int.from_bytes(n_bytes, "big"),
        ).public_key()
        if pub.key_size < 2048:
            raise AuthCryptoError("DPoP RSA JWK must be at least 2048 bits")
        return pub

    raise AuthCryptoError(f"Unsupported DPoP signing algorithm: {alg}")


def compute_jwk_thumbprint(jwk: dict[str, Any]) -> str:
    """Compute RFC 7638 SHA-256 JWK Thumbprint (base64url without padding)."""
    if not isinstance(jwk, dict):
        raise AuthCryptoError("JWK must be a JSON object")
    if _PRIVATE_JWK_FIELDS.intersection(jwk.keys()):
        raise AuthCryptoError("JWK thumbprint input must not contain private fields")

    kty = jwk.get("kty")
    if kty == "EC":
        required = {"crv": jwk["crv"], "kty": "EC", "x": jwk["x"], "y": jwk["y"]}
    elif kty == "OKP":
        required = {"crv": jwk["crv"], "kty": "OKP", "x": jwk["x"]}
    elif kty == "RSA":
        required = {"e": jwk["e"], "kty": "RSA", "n": jwk["n"]}
    else:
        raise AuthCryptoError(f"Unsupported JWK kty for thumbprint: {kty}")

    canonical = json.dumps(required, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return b64url_encode(hashlib.sha256(canonical).digest())


def normalize_htu(url: str) -> str:
    """Normalize HTTP URI for RFC 9449 'htu' comparison (scheme + netloc + path, no query/fragment)."""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    default_port = (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
    if port and not default_port:
        netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    else:
        netloc = f"[{host}]" if ":" in host else host
    path = parsed.path or "/"
    return f"{scheme}://{netloc}{path}"


def verify_dpop_proof(
    proof_jwt: str,
    *,
    expected_method: str,
    expected_url: str,
    expected_access_token: str | None = None,
    max_skew_seconds: int = 60,
    now_ts: float | None = None,
) -> DPoPProof:
    """Cryptographically verify an RFC 9449 DPoP Proof JWT."""
    if not isinstance(proof_jwt, str) or proof_jwt.count(".") != 2:
        raise AuthCryptoError("Malformed DPoP proof JWT")

    header_b64, payload_b64, sig_b64 = proof_jwt.split(".")
    try:
        header = json.loads(b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise AuthCryptoError("Invalid JSON in DPoP proof JWT") from exc

    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise AuthCryptoError("DPoP header and payload must be JSON objects")

    typ = str(header.get("typ") or "").lower()
    if typ != "dpop+jwt":
        raise AuthCryptoError("DPoP header 'typ' must be 'dpop+jwt'")

    alg = str(header.get("alg") or "")
    if alg not in SUPPORTED_DPOP_ALGS:
        raise AuthCryptoError(f"Unsupported DPoP algorithm: {alg}")

    jwk = header.get("jwk")
    pub_key = _public_key_from_jwk(jwk, alg)
    jkt = compute_jwk_thumbprint(jwk)

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig_raw = b64url_decode(sig_b64)

    try:
        if alg == "ES256":
            if len(sig_raw) != 64:
                raise AuthCryptoError("Invalid ES256 JWS signature length (expected 64 bytes r||s)")
            r = int.from_bytes(sig_raw[:32], "big")
            s = int.from_bytes(sig_raw[32:], "big")
            der_sig = asym_utils.encode_dss_signature(r, s)
            pub_key.verify(der_sig, signing_input, ec.ECDSA(hashes.SHA256()))
        elif alg == "EdDSA":
            pub_key.verify(sig_raw, signing_input)
        elif alg == "RS256":
            pub_key.verify(sig_raw, signing_input, padding.PKCS1v15(), hashes.SHA256())
    except InvalidSignature as exc:
        raise AuthCryptoError("Invalid DPoP proof signature") from exc

    jti = str(payload.get("jti") or "").strip()
    if not jti or len(jti) > 128:
        raise AuthCryptoError("DPoP proof requires a valid 'jti'")

    htm = str(payload.get("htm") or "").upper()
    if htm != expected_method.upper():
        raise AuthCryptoError(f"DPoP 'htm' mismatch (expected {expected_method.upper()}, got {htm})")

    raw_htu = str(payload.get("htu") or "")
    if not raw_htu:
        raise AuthCryptoError("DPoP proof missing 'htu'")
    if "?" in raw_htu or "#" in raw_htu:
        raise AuthCryptoError("DPoP 'htu' must not include query or fragment")
    norm_got = normalize_htu(raw_htu)
    norm_exp = normalize_htu(expected_url)
    if norm_got != norm_exp:
        raise AuthCryptoError(f"DPoP 'htu' mismatch (expected {norm_exp}, got {norm_got})")

    iat_val = payload.get("iat")
    if not isinstance(iat_val, (int, float)) or isinstance(iat_val, bool):
        raise AuthCryptoError("DPoP proof missing numeric 'iat'")
    now = time.time() if now_ts is None else now_ts
    if abs(now - float(iat_val)) > max_skew_seconds:
        raise AuthCryptoError("DPoP proof 'iat' outside allowed clock skew window")

    ath = payload.get("ath")
    if expected_access_token is not None:
        if not isinstance(ath, str) or not ath:
            raise AuthCryptoError("DPoP proof missing required 'ath' claim for access token")
        expected_ath = b64url_encode(hashlib.sha256(expected_access_token.encode("ascii")).digest())
        if not constant_time_equal(ath, expected_ath):
            raise AuthCryptoError("DPoP 'ath' access token hash mismatch")

    return DPoPProof(
        jkt=jkt,
        jti=jti,
        htm=htm,
        htu=norm_got,
        iat=int(iat_val),
        alg=alg,
        ath=str(ath) if ath is not None else None,
    )
