/**
 * Continuum Unified Auth & Data SDK (Zero-Dependency ES Module)
 *
 * Implements:
 * - OAuth 2.1 Authorization Code + mandatory PKCE (S256)
 * - RFC 9449 DPoP (Demonstrating Proof-of-Possession) using non-extractable
 *   WebCrypto ES256 (P-256) device keys persisted in IndexedDB
 * - Single-flight Refresh Token Rotation (prevents concurrent reuse triggers)
 * - Same-origin administrator Cookie sessions with in-memory CSRF protection
 * - Typed helpers for `/v1/records`, `/v1/kv`, `/v1/blobs`, `/v1/search`, `/v1/status`
 */

const IDB_NAME = "continuum_sdk_keys_v1";
const IDB_STORE = "dpop_keys";
const REFRESH_SKEW_MS = 30_000;

// Opt in when record fields or grouping keys can exceed the JS safe integer range.
function parseJson(text) {
  return JSON.parse(text, (_, value, context) => {
    if (typeof value === "number" && !Number.isSafeInteger(value) && /^-?\d+$/.test(context?.source ?? "")) {
      return BigInt(context.source);
    }
    return value;
  });
}

function jsonText(value, indent) {
  return JSON.stringify(value, (_, item) => {
    if (typeof item !== "bigint") return item;
    if (!JSON.rawJSON) throw new Error("当前浏览器不支持精确写入大整数。");
    return JSON.rawJSON(String(item));
  }, indent);
}

export const recordJson = { parse: parseJson, stringify: jsonText };

export class ContinuumError extends Error {
  constructor(message, { status = 0, code = "", detail = null } = {}) {
    super(message);
    this.name = "ContinuumError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

export class ContinuumAuthError extends ContinuumError {
  constructor(message, opts = {}) {
    super(message, opts);
    this.name = "ContinuumAuthError";
  }
}

/* ---------------- Base64URL & Crypto Utilities ---------------- */

function bytesToB64url(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/g, "");
}

function utf8ToB64url(text) {
  return bytesToB64url(new TextEncoder().encode(text));
}

function randomBase64Url(numBytes = 32) {
  const buf = new Uint8Array(numBytes);
  crypto.getRandomValues(buf);
  return bytesToB64url(buf);
}

async function sha256B64url(text) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return bytesToB64url(digest);
}

function normalizeHtu(rawUrl) {
  const u = new URL(rawUrl);
  const scheme = u.protocol.toLowerCase();
  const host = u.hostname.toLowerCase();
  const port = u.port;
  const isDefaultPort = (scheme === "http:" && port === "80") || (scheme === "https:" && port === "443");
  const netloc = port && !isDefaultPort ? `${host}:${port}` : host;
  return `${scheme}//${netloc}${u.pathname || "/"}`;
}

/* ---------------- IndexedDB Non-Extractable Device Keypair ---------------- */

function openKeyDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error || new Error("Failed to open IndexedDB for DPoP keys"));
  });
}

async function idbGet(key) {
  const db = await openKeyDb();
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readonly");
      const req = tx.objectStore(IDB_STORE).get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

async function idbPut(key, value) {
  const db = await openKeyDb();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      const req = tx.objectStore(IDB_STORE).put(value, key);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

async function idbDelete(key) {
  const db = await openKeyDb();
  try {
    await new Promise((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, "readwrite");
      const req = tx.objectStore(IDB_STORE).delete(key);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } finally {
    db.close();
  }
}

async function getOrCreateDPoPKeyPair(storageKey) {
  if (!crypto?.subtle) {
    throw new ContinuumAuthError("WebCrypto SubtleCrypto is required (use localhost or HTTPS).");
  }
  const existing = typeof indexedDB !== "undefined" ? await idbGet(storageKey).catch(() => null) : null;
  if (existing?.privateKey && existing?.publicJwk) {
    return existing;
  }

  // Non-extractable private key: JS code can sign with it, NEVER export or read raw bytes!
  const pair = await crypto.subtle.generateKey(
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign", "verify"],
  );
  const rawPubJwk = await crypto.subtle.exportKey("jwk", pair.publicKey);
  const publicJwk = {
    kty: rawPubJwk.kty,
    crv: rawPubJwk.crv,
    x: rawPubJwk.x,
    y: rawPubJwk.y,
  };
  const record = { privateKey: pair.privateKey, publicJwk };
  if (typeof indexedDB !== "undefined") {
    await idbPut(storageKey, record).catch(() => {});
  }
  return record;
}

/* ---------------- ContinuumClient ---------------- */

export class ContinuumClient {
  /**
   * @param {object} config
   * @param {string} config.baseUrl Continuum backend URL, e.g. "http://localhost:8765"
   * @param {string} [config.clientId] Registered App ID, defaults to "admin" in administrator mode
   * @param {"oauth"|"admin"} [config.authMode] OAuth for business Apps or same-origin administrator Cookie
   * @param {{parse: Function, stringify: Function}} [config.jsonCodec] Optional data JSON parser and serializer
   * @param {string} [config.redirectUri] Exact OAuth 2.1 callback URI (defaults to current origin + pathname)
   * @param {string} [config.scope] Space-separated scopes (default: "records:read records:write kv blobs search")
   * @param {"session"|"local"|"memory"} [config.persist] Token storage mode (default: "session")
   * @param {(err: Error) => void} [config.onSessionExpired] Optional callback when refresh token is revoked/expired
   */
  constructor({
    baseUrl,
    clientId,
    authMode = "oauth",
    jsonCodec = JSON,
    redirectUri = typeof window !== "undefined" ? window.location.origin + window.location.pathname : "",
    scope = "records:read records:write kv blobs search",
    persist = "session",
    onSessionExpired = null,
  }) {
    if (!baseUrl) throw new Error("ContinuumClient requires 'baseUrl'");
    if (authMode !== "oauth" && authMode !== "admin") throw new Error("Invalid Continuum authentication mode");
    if (!clientId && authMode === "oauth") throw new Error("ContinuumClient requires 'clientId'");

    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.clientId = clientId || "admin";
    this.authMode = authMode;
    this.jsonCodec = jsonCodec;
    this.redirectUri = redirectUri;
    this.scope = scope;
    this.persist = persist;
    this.onSessionExpired = onSessionExpired;

    this._storagePrefix = `continuum_sdk::${this.baseUrl}::${this.clientId}`;
    this._keyId = `${this._storagePrefix}::dpop_es256`;
    this._memoryToken = null;
    this._dpopCache = null;
    this._refreshPromise = null;
    this._csrfToken = "";

    this.records = {
      list: (params = {}, options) => this._recordsList(params, options),
      query: (body = {}, options) => this.json("/v1/records/query", { ...options, method: "POST", body }),
      aggregate: (body, options) => this.json("/v1/records/aggregate", { ...options, method: "POST", body }),
      get: (entityId, { version, signal } = {}) =>
        this.json(`/v1/records/${encodeURIComponent(entityId)}${version ? `?version=${encodeURIComponent(version)}` : ""}`, { signal }),
      history: (entityId, options) => this.json(`/v1/records/${encodeURIComponent(entityId)}/history`, options),
      create: (payload, { idempotencyKey, signal } = {}) =>
        this.json("/v1/records", {
          method: "POST",
          body: payload,
          signal,
          headers: idempotencyKey ? { "Idempotency-Key": idempotencyKey } : undefined,
        }),
      update: (entityId, payload, options) =>
        this.json(`/v1/records/${encodeURIComponent(entityId)}`, { ...options, method: "PATCH", body: payload }),
      delete: (entityId, { expectedRevision, signal } = {}) =>
        this.json(
          `/v1/records/${encodeURIComponent(entityId)}${expectedRevision ? `?expected_revision=${encodeURIComponent(expectedRevision)}` : ""}`,
          { method: "DELETE", signal },
        ),
    };

    this.kv = {
      list: (prefix = "") =>
        this.json(`/v1/kv/${encodeURIComponent(this.clientId)}${prefix ? `?prefix=${encodeURIComponent(prefix)}` : ""}`),
      get: (key) => this.json(`/v1/kv/${encodeURIComponent(this.clientId)}/${encodeURIComponent(key)}`),
      set: (key, value) =>
        this.json(`/v1/kv/${encodeURIComponent(this.clientId)}/${encodeURIComponent(key)}`, {
          method: "PUT",
          body: { value },
        }),
      delete: (key) =>
        this.json(`/v1/kv/${encodeURIComponent(this.clientId)}/${encodeURIComponent(key)}`, { method: "DELETE" }),
    };

    this.blobs = {
      upload: (fileOrBlob, filename = "", options) => this._uploadBlob(fileOrBlob, filename, options),
      fetch: (blobId, init = {}) => this.fetch(`/v1/blobs/${encodeURIComponent(blobId)}`, init),
    };

    this.realtime = {
      subscribe: (filter, onEvent, onError) => this._subscribeRealtime(filter, onEvent, onError),
    };
  }

  /* ---------------- Storage Helpers ---------------- */

  _store() {
    if (this.authMode === "admin") return null;
    if (this.persist === "local" && typeof localStorage !== "undefined") return localStorage;
    if (this.persist === "session" && typeof sessionStorage !== "undefined") return sessionStorage;
    return null;
  }

  _loadTokens() {
    const store = this._store();
    if (!store) return this._memoryToken;
    try {
      const raw = store.getItem(`${this._storagePrefix}::tokens`);
      if (!raw) return null;
      return JSON.parse(raw);
    } catch {
      return null;
    }
  }

  _saveTokens(tok) {
    this._memoryToken = tok;
    const store = this._store();
    if (!store) return;
    if (tok) store.setItem(`${this._storagePrefix}::tokens`, JSON.stringify(tok));
    else store.removeItem(`${this._storagePrefix}::tokens`);
  }

  _savePendingPkce(obj) {
    if (typeof sessionStorage === "undefined") return;
    if (obj) sessionStorage.setItem(`${this._storagePrefix}::pkce`, JSON.stringify(obj));
    else sessionStorage.removeItem(`${this._storagePrefix}::pkce`);
  }

  _loadPendingPkce() {
    if (typeof sessionStorage === "undefined") return null;
    try {
      const raw = sessionStorage.getItem(`${this._storagePrefix}::pkce`);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  }

  /* ---------------- Auth State & DPoP Proof Generation ---------------- */

  /** Use the CSRF token returned by the administrator sign-in or /v1/auth/me. */
  setAdminSession(session) {
    if (this.authMode !== "admin") throw new ContinuumAuthError("Administrator mode is required.");
    this._csrfToken = session?.csrf_token || "";
  }

  isAuthenticated() {
    if (this.authMode === "admin") return Boolean(this._csrfToken);
    const tok = this._loadTokens();
    return Boolean(tok?.accessToken || tok?.refreshToken);
  }

  getTokenInfo() {
    if (this.authMode === "admin") return null;
    const tok = this._loadTokens();
    if (!tok) return null;
    return {
      tokenType: tok.tokenType,
      expiresAt: tok.expiresAt,
      scope: tok.scope,
      dpopJkt: tok.dpopJkt || null,
      hasRefreshToken: Boolean(tok.refreshToken),
    };
  }

  async _getDPoPKey() {
    if (!this._dpopCache) {
      const load = () => getOrCreateDPoPKeyPair(this._keyId);
      const locks = globalThis.navigator?.locks;
      this._dpopCache = (locks ? locks.request(this._keyId, load) : load()).catch((error) => {
        this._dpopCache = null;
        throw error;
      });
    }
    return this._dpopCache;
  }

  async _createDPoPProof({ method, url, accessToken = null }) {
    const { privateKey, publicJwk } = await this._getDPoPKey();
    const header = { typ: "dpop+jwt", alg: "ES256", jwk: publicJwk };
    const payload = {
      jti: randomBase64Url(16),
      htm: method.toUpperCase(),
      htu: normalizeHtu(url),
      iat: Math.floor(Date.now() / 1000),
    };
    if (accessToken) {
      payload.ath = await sha256B64url(accessToken);
    }
    const signingInput = `${utf8ToB64url(JSON.stringify(header))}.${utf8ToB64url(JSON.stringify(payload))}`;
    // WebCrypto ECDSA returns IEEE P1363 raw 64-byte r||s, matching JWS ES256 directly!
    const sigBuf = await crypto.subtle.sign(
      { name: "ECDSA", hash: "SHA-256" },
      privateKey,
      new TextEncoder().encode(signingInput),
    );
    return `${signingInput}.${bytesToB64url(sigBuf)}`;
  }

  /* ---------------- OAuth 2.1 + PKCE + DPoP Login & Callback ---------------- */

  async login({ scope = this.scope, redirectUri = this.redirectUri, returnTo = "" } = {}) {
    if (this.authMode === "admin") throw new ContinuumAuthError("Use administrator sign-in to start a Cookie session.");
    const codeVerifier = randomBase64Url(48);
    const codeChallenge = await sha256B64url(codeVerifier);
    const state = randomBase64Url(24);

    // Pre-generate non-extractable device keypair before leaving the app
    await this._getDPoPKey();
    this._savePendingPkce({
      codeVerifier,
      state,
      redirectUri,
      returnTo: returnTo || (typeof window !== "undefined" ? window.location.href : ""),
      createdAt: Date.now(),
    });

    const params = new URLSearchParams({
      response_type: "code",
      client_id: this.clientId,
      redirect_uri: redirectUri,
      code_challenge: codeChallenge,
      code_challenge_method: "S256",
      state,
      scope,
    });
    const targetUrl = `${this.baseUrl}/oauth/authorize?${params.toString()}`;
    if (typeof window !== "undefined") {
      window.location.assign(targetUrl);
    }
    return targetUrl;
  }

  isCallback(search = typeof window !== "undefined" ? window.location.search : "") {
    const qs = new URLSearchParams(search);
    return qs.has("code") || qs.has("error");
  }

  async handleCallback({
    search = typeof window !== "undefined" ? window.location.search : "",
    cleanUrl = true,
  } = {}) {
    if (this.authMode === "admin") throw new ContinuumAuthError("OAuth callbacks require an OAuth client.");
    const qs = new URLSearchParams(search);
    const oauthErr = qs.get("error");
    if (oauthErr) {
      this._savePendingPkce(null);
      throw new ContinuumAuthError(qs.get("error_description") || `OAuth error: ${oauthErr}`, {
        status: 400,
        code: oauthErr,
      });
    }

    const code = qs.get("code");
    const returnedState = qs.get("state");
    const pending = this._loadPendingPkce();
    if (!code || !pending) {
      throw new ContinuumAuthError("Missing authorization code or PKCE session state.");
    }
    if (pending.state !== returnedState) {
      this._savePendingPkce(null);
      throw new ContinuumAuthError("OAuth state mismatch (possible CSRF attack).");
    }

    const tokenUrl = `${this.baseUrl}/oauth/token`;
    const dpopProof = await this._createDPoPProof({ method: "POST", url: tokenUrl });
    const body = new URLSearchParams({
      grant_type: "authorization_code",
      client_id: this.clientId,
      code,
      redirect_uri: pending.redirectUri,
      code_verifier: pending.codeVerifier,
    });

    const resp = await fetch(tokenUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
        DPoP: dpopProof,
      },
      body: body.toString(),
      cache: "no-store",
    });
    const data = await resp.json().catch(() => ({}));
    this._savePendingPkce(null);

    if (!resp.ok) {
      throw new ContinuumAuthError(data.error_description || data.detail || "Token exchange failed.", {
        status: resp.status,
        code: data.error || "token_exchange_failed",
      });
    }

    const tokens = {
      tokenType: data.token_type || "DPoP",
      accessToken: data.access_token,
      refreshToken: data.refresh_token || null,
      expiresAt: Date.now() + Number(data.expires_in || 900) * 1000,
      scope: data.scope || "",
      dpopJkt: data.dpop_jkt || null,
    };
    this._saveTokens(tokens);

    if (cleanUrl && typeof window !== "undefined" && window.history?.replaceState) {
      const cleaned = new URL(window.location.href);
      cleaned.searchParams.delete("code");
      cleaned.searchParams.delete("state");
      cleaned.searchParams.delete("error");
      cleaned.searchParams.delete("error_description");
      window.history.replaceState({}, document.title, cleaned.toString());
    }
    return this.getTokenInfo();
  }

  /* ---------------- Single-Flight Refresh Token Rotation ---------------- */

  async refreshTokens(observed = this._loadTokens()) {
    if (this.authMode === "admin") throw new ContinuumAuthError("OAuth refresh requires an OAuth client.");
    if (this._refreshPromise) return this._refreshPromise;
    const refresh = () => {
      const current = this._loadTokens();
      if (current?.refreshToken && current.refreshToken !== observed?.refreshToken) return current;
      return this._doRefresh(current);
    };
    const locks = globalThis.navigator?.locks;
    if (this.persist === "local" && !locks) {
      throw new ContinuumAuthError("Shared token refresh requires Web Locks. Use session storage on this browser.");
    }
    const pending = this.persist !== "memory" && locks
      ? locks.request(this._storagePrefix + "::refresh", refresh)
      : Promise.resolve().then(refresh);
    this._refreshPromise = pending.finally(() => {
      this._refreshPromise = null;
    });
    return this._refreshPromise;
  }

  async _doRefresh(current) {
    if (!current?.refreshToken) {
      throw new ContinuumAuthError("No refresh token available; login required.", { status: 401 });
    }
    const tokenUrl = `${this.baseUrl}/oauth/token`;
    const dpopProof = await this._createDPoPProof({ method: "POST", url: tokenUrl });
    const body = new URLSearchParams({
      grant_type: "refresh_token",
      client_id: this.clientId,
      refresh_token: current.refreshToken,
    });

    const resp = await fetch(tokenUrl, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
        DPoP: dpopProof,
      },
      body: body.toString(),
      cache: "no-store",
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      if (this._loadTokens()?.refreshToken === current.refreshToken) this._saveTokens(null);
      const err = new ContinuumAuthError(data.error_description || "Session expired; please sign in again.", {
        status: resp.status,
        code: data.error || "refresh_failed",
      });
      if (typeof this.onSessionExpired === "function") this.onSessionExpired(err);
      throw err;
    }

    const updated = {
      tokenType: data.token_type || current.tokenType || "DPoP",
      accessToken: data.access_token,
      refreshToken: data.refresh_token || null,
      expiresAt: Date.now() + Number(data.expires_in || 900) * 1000,
      scope: data.scope ?? current.scope,
      dpopJkt: data.dpop_jkt ?? current.dpopJkt,
    };
    const saved = this._loadTokens();
    if (saved?.refreshToken !== current.refreshToken) {
      if (saved) return saved;
      throw new ContinuumAuthError("Session ended while refreshing.", { status: 401 });
    }
    this._saveTokens(updated);
    return updated;
  }

  async logout({ resetDeviceKey = false, signal } = {}) {
    if (this.authMode === "admin") {
      const csrfToken = this._csrfToken;
      try {
        return await this.json("/v1/auth/logout", { method: "POST", signal });
      } finally {
        if (this._csrfToken === csrfToken) this.setAdminSession(null);
      }
    }
    const current = this._loadTokens();
    const tokenToRevoke = current?.refreshToken || current?.accessToken;
    this._saveTokens(null);
    this._savePendingPkce(null);
    if (tokenToRevoke) {
      try {
        await fetch(`${this.baseUrl}/oauth/revoke`, {
          method: "POST",
          headers: { "Content-Type": "application/x-www-form-urlencoded" },
          body: new URLSearchParams({ token: tokenToRevoke }).toString(),
          cache: "no-store",
        });
      } catch {
        // Best-effort remote revocation
      }
    }
    if (resetDeviceKey) {
      this._dpopCache = null;
      if (typeof indexedDB !== "undefined") {
        await idbDelete(this._keyId).catch(() => {});
      }
    }
  }

  /* ---------------- Authenticated Fetch with Automatic DPoP & Silent Refresh ---------------- */

  async _ensureFreshTokens() {
    let tok = this._loadTokens();
    if (!tok) {
      throw new ContinuumAuthError("Not authenticated. Call client.login() first.", { status: 401 });
    }
    if ((!tok.accessToken || Date.now() + REFRESH_SKEW_MS >= tok.expiresAt) && tok.refreshToken) {
      tok = await this.refreshTokens(tok);
    }
    return tok;
  }

  url(path) {
    const url = path.startsWith("http://") || path.startsWith("https://")
      ? path
      : `${this.baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
    if (this.authMode === "admin" && new URL(url).origin !== globalThis.location?.origin) {
      throw new ContinuumAuthError("Administrator requests require the Continuum page's origin.");
    }
    return url;
  }

  async fetch(path, init = {}) {
    const url = this.url(path);
    const method = (init.method || "GET").toUpperCase();

    if (this.authMode === "admin") {
      const headers = new Headers(init.headers);
      headers.delete("Authorization");
      headers.delete("DPoP");
      headers.delete("X-Continuum-CSRF");
      if (this._csrfToken && !["GET", "HEAD", "OPTIONS"].includes(method)) {
        headers.set("X-Continuum-CSRF", this._csrfToken);
      }
      return fetch(url, {
        ...init,
        method,
        headers,
        cache: "no-store",
        credentials: "same-origin",
        mode: "same-origin",
        redirect: "error",
        // A document's no-referrer policy can make the Origin header null.
        referrerPolicy: "strict-origin",
      });
    }

    const runOnce = async (tok) => {
      const headers = new Headers(init.headers || {});
      const scheme = (tok.tokenType || "DPoP").toLowerCase() === "bearer" ? "Bearer" : "DPoP";
      headers.set("Authorization", `${scheme} ${tok.accessToken}`);
      if (scheme === "DPoP") {
        const proof = await this._createDPoPProof({ method, url, accessToken: tok.accessToken });
        headers.set("DPoP", proof);
      }
      return fetch(url, { ...init, method, headers, cache: "no-store" });
    };

    let tok = await this._ensureFreshTokens();
    let resp = await runOnce(tok);

    if (resp.status === 401 && tok.refreshToken) {
      tok = await this.refreshTokens(tok);
      resp = await runOnce(tok);
    }
    return resp;
  }

  async json(path, { body, headers, ...init } = {}) {
    const hdrs = new Headers(headers || {});
    let encodedBody;
    if (body !== undefined) {
      hdrs.set("Content-Type", "application/json");
      encodedBody = this.jsonCodec.stringify(body);
    }
    return this.requestJson(path, { ...init, headers: hdrs, body: encodedBody });
  }

  /** Decode the response to a request whose body is already encoded. */
  async requestJson(path, init = {}) {
    const resp = await this.fetch(path, init);
    const data = await resp.text().then((text) => this.jsonCodec.parse(text)).catch(() => null);
    init.signal?.throwIfAborted();
    if (!resp.ok) {
      const msg = data?.detail || data?.error_description || `HTTP ${resp.status}`;
      const ErrCls = resp.status === 401 ? ContinuumAuthError : ContinuumError;
      throw new ErrCls(typeof msg === "string" ? msg : this.jsonCodec.stringify(msg), {
        status: resp.status,
        detail: data,
      });
    }
    return data;
  }

  /* ---------------- High-Level Convenience APIs ---------------- */

  status(options) {
    return this.json("/v1/status", options);
  }

  schemas(params = {}, options) {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v !== undefined && v !== null && v !== "") qs.set(k, String(v));
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return this.json(`/v1/record-schemas${suffix}`, options);
  }

  search(payload, options) {
    return this.json("/v1/search", { ...options, method: "POST", body: payload });
  }

  _recordsList(params, options) {
    const qs = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) {
      if (v === undefined || v === null || v === "") continue;
      if (k === "where" && typeof v === "object") qs.set(k, this.jsonCodec.stringify(v));
      else if (Array.isArray(v)) qs.set(k, v.join(","));
      else qs.set(k, String(v));
    }
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return this.json(`/v1/records${suffix}`, options);
  }

  async _uploadBlob(fileOrBlob, filename = "", options) {
    const form = new FormData();
    const name = filename || fileOrBlob?.name || "upload.bin";
    form.append("file", fileOrBlob, name);
    return this.requestJson("/v1/blobs", { ...options, method: "POST", body: form });
  }

  /**
   * Subscribe to realtime record mutations via authenticated fetch-stream SSE (supports DPoP headers!).
   * Returns an unsubscribe function `() => void`.
   */
  _subscribeRealtime(filter = {}, onEvent = () => {}, onError = null) {
    const controller = new AbortController();
    const qs = new URLSearchParams();
    if (Array.isArray(filter.domains) && filter.domains.length) qs.set("domains", filter.domains.join(","));
    else if (typeof filter.domain === "string" && filter.domain) qs.set("domains", filter.domain);
    if (filter.kind) qs.set("kind", filter.kind);
    const path = `/v1/realtime${qs.toString() ? `?${qs.toString()}` : ""}`;

    const run = async () => {
      let backoffMs = 1000;
      while (!controller.signal.aborted) {
        try {
          const resp = await this.fetch(path, {
            method: "GET",
            headers: { Accept: "text/event-stream" },
            signal: controller.signal,
          });
          if (!resp.ok || !resp.body) {
            throw new ContinuumError(`Realtime subscribe failed (HTTP ${resp.status})`, { status: resp.status });
          }
          backoffMs = 1000;
          const reader = resp.body.getReader();
          const decoder = new TextDecoder();
          let buffer = "";

          while (!controller.signal.aborted) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const blocks = buffer.split(/\r?\n\r?\n/);
            buffer = blocks.pop() || "";
            for (const block of blocks) {
              let evName = "message";
              const dataLines = [];
              for (const line of block.split(/\r?\n/)) {
                if (!line || line.startsWith(":")) continue;
                if (line.startsWith("event:")) evName = line.slice(6).trim();
                else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
              }
              if (dataLines.length) {
                try {
                  const parsed = this.jsonCodec.parse(dataLines.join("\n"));
                  onEvent({ event: evName, ...parsed });
                } catch {
                  // ignore malformed frame
                }
              }
            }
          }
          if (!controller.signal.aborted) throw new ContinuumError("Realtime connection closed");
        } catch (err) {
          if (controller.signal.aborted) break;
          if (typeof onError === "function") onError(err);
          if (controller.signal.aborted) break;
          await new Promise((r) => setTimeout(r, backoffMs));
          backoffMs = Math.min(backoffMs * 2, 15_000);
        }
      }
    };
    run();
    return () => controller.abort();
  }
}

export default ContinuumClient;
