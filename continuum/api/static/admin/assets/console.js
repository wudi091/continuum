import { ContinuumClient, ContinuumError, recordJson } from "/sdk/continuum.js";

const $ = (id) => document.getElementById(id);
const sdk = new ContinuumClient({
  baseUrl: window.location.origin,
  authMode: "admin",
  jsonCodec: recordJson,
});
const dateOnlyFmt = new Intl.DateTimeFormat("zh-CN", { year: "numeric", month: "2-digit", day: "2-digit" });
const timeOnlyFmt = new Intl.DateTimeFormat("zh-CN", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
const fullDateFmt = new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "medium" });
const privacyLabels = ["L0 · 仅限本地", "L1 · 受控共享", "L2 · 仅聚合"];
const pageSize = 25;

let session; // { owner, controller }
let publicAuthState = null;
let pendingOAuthConsentId = new URLSearchParams(window.location.search).get("oauth_consent") || "";
let pendingMfaToken = "";
let mfaRecoveryMode = false;

let apps = [];
let appsRevision = 0;
let appFilterMode = "all";
let tables = [];
let knownDomains = [];
let activeDomain = "";
let activeKind = "";
let recordRequest;
let recordPage;
let recordQuery = "";
let recordRoleFilter = "";
let recordSort = "-occurred_at";
const selectedRecordIds = new Map();
let activeInspectedId = "";
let activeAuthTab = "overview";
let authCache = { passkeys: [], browserSessions: [], oauthSessions: [], events: [], mcpAudit: [], backups: [], status: null };
let semanticTestState = { query: "", domain: "", response: null, elapsedMs: null, error: "", requestId: 0 };
let dialogBusy = false;
let dialogObjectUrls = [];
let unsubscribeRealtime;
let realtimeRefreshTimer;
let toastTimer;

/* ---------------- DOM & Encoding Helpers ---------------- */

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function btn(label, className, onClick) {
  const node = el("button", label, className);
  node.type = "button";
  node.addEventListener("click", onClick);
  return node;
}

function b64urlToBytes(b64url) {
  const norm = b64url.replaceAll("-", "+").replaceAll("_", "/");
  const pad = "=".repeat((4 - (norm.length % 4)) % 4);
  const bin = atob(norm + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function bytesToB64url(buffer) {
  const bytes = new Uint8Array(buffer);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/g, "");
}

function svgIcon(name, size = 16) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", String(size));
  svg.setAttribute("height", String(size));
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.9");
  svg.setAttribute("stroke-linecap", "round");
  svg.setAttribute("stroke-linejoin", "round");
  svg.setAttribute("aria-hidden", "true");

  const paths = {
    folder: [["path", { d: "M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" }]],
    table: [
      ["rect", { x: "3", y: "3", width: "18", height: "18", rx: "2" }],
      ["line", { x1: "3", y1: "9", x2: "21", y2: "9" }],
      ["line", { x1: "9", y1: "21", x2: "9", y2: "9" }],
    ],
    layers: [
      ["polygon", { points: "12 2 2 7 12 12 22 7 12 2" }],
      ["polyline", { points: "2 17 12 22 22 17" }],
      ["polyline", { points: "2 12 12 17 22 12" }],
    ],
    arrowRight: [["path", { d: "M5 12h14" }], ["path", { d: "m13 5 7 7-7 7" }]],
    copy: [
      ["rect", { x: "9", y: "9", width: "13", height: "13", rx: "2" }],
      ["path", { d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" }],
    ],
    check: [["polyline", { points: "20 6 9 17 4 12" }]],
    key: [["path", { d: "M21 2l-2 2m-7.61 7.61a5.5 5.5 0 1 1-7.778 7.778 5.5 5.5 0 0 1 7.777-7.777zm0 0L15.5 7.5m0 0l3 3L22 7l-3-3m-3.5 3.5L19 4" }]],
    hash: [
      ["line", { x1: "4", y1: "9", x2: "20", y2: "9" }],
      ["line", { x1: "4", y1: "15", x2: "20", y2: "15" }],
      ["line", { x1: "10", y1: "3", x2: "8", y2: "21" }],
      ["line", { x1: "16", y1: "3", x2: "14", y2: "21" }],
    ],
    text: [
      ["polyline", { points: "4 7 4 4 20 4 20 7" }],
      ["line", { x1: "9", y1: "20", x2: "15", y2: "20" }],
      ["line", { x1: "12", y1: "4", x2: "12", y2: "20" }],
    ],
    calendar: [
      ["rect", { x: "3", y: "4", width: "18", height: "18", rx: "2" }],
      ["line", { x1: "16", y1: "2", x2: "16", y2: "6" }],
      ["line", { x1: "8", y1: "2", x2: "8", y2: "6" }],
      ["line", { x1: "3", y1: "10", x2: "21", y2: "10" }],
    ],
    link: [
      ["path", { d: "M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71" }],
      ["path", { d: "M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71" }],
    ],
    toggle: [
      ["rect", { x: "2", y: "6", width: "20", height: "12", rx: "6" }],
      ["circle", { cx: "16", cy: "12", r: "3" }],
    ],
    code: [
      ["polyline", { points: "16 18 22 12 16 6" }],
      ["polyline", { points: "8 6 2 12 8 18" }],
    ],
    shield: [
      ["path", { d: "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" }],
      ["path", { d: "M9 12l2 2 4-4" }],
    ],
    lock: [
      ["rect", { x: "3", y: "11", width: "18", height: "11", rx: "2" }],
      ["path", { d: "M7 11V7a5 5 0 0 1 10 0v4" }],
    ],
    globe: [
      ["circle", { cx: "12", cy: "12", r: "10" }],
      ["line", { x1: "2", y1: "12", x2: "22", y2: "12" }],
      ["path", { d: "M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z" }],
    ],
    chevronDown: [["polyline", { points: "6 9 12 15 18 9" }]],
  };

  for (const [tag, attrs] of paths[name] || paths.text) {
    const child = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) child.setAttribute(k, v);
    svg.append(child);
  }
  return svg;
}

function formatFullDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : fullDateFmt.format(date);
}

function createDateCell(value) {
  const td = el("td", "", "min-width");
  if (!value) {
    td.append(el("span", "—", "cell-muted"));
    return td;
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    td.textContent = String(value);
    return td;
  }
  const wrap = el("div", "", "cell-date");
  wrap.append(
    el("span", dateOnlyFmt.format(date).replaceAll("/", "-")),
    el("span", timeOnlyFmt.format(date), "date-time"),
  );
  td.append(wrap);
  return td;
}

function createCopyButton(value, label = "复制") {
  const node = el("button", "", "copy-inline-btn");
  node.type = "button";
  node.title = label;
  node.setAttribute("aria-label", label);
  node.append(svgIcon("copy", 13));
  node.addEventListener("click", async (event) => {
    event.stopPropagation();
    try {
      await navigator.clipboard.writeText(value);
      node.classList.add("copied");
      node.replaceChildren(svgIcon("check", 13));
      showToast("已复制到剪贴板");
      setTimeout(() => {
        node.classList.remove("copied");
        node.replaceChildren(svgIcon("copy", 13));
      }, 1400);
    } catch {
      showToast("复制失败，请手动复制");
    }
  });
  return node;
}

function createIdPill(value, copyLabel = "复制 ID") {
  const pill = el("span", "", "id-pill");
  pill.append(createCopyButton(value, copyLabel), el("span", value, "id-pill-text"));
  return pill;
}

function showToast(message) {
  clearTimeout(toastTimer);
  if (!message) {
    $("notice").hidden = true;
    $("notice-text").textContent = "";
    return;
  }
  $("notice-text").textContent = message;
  $("notice").hidden = false;
  toastTimer = setTimeout(() => {
    $("notice").hidden = true;
  }, 3600);
}

/* ---------------- HTTP Client (HttpOnly Cookie + CSRF) ---------------- */

const { parse: parseJson, stringify: jsonText } = recordJson;

function sendJson(path, { body, ...init } = {}) {
  const headers = typeof body === "string" ? { "Content-Type": "application/json" } : undefined;
  return sdk.requestJson("/v1/" + path, { ...init, body, headers });
}

async function callSdk(operation, { authenticated = false, signal } = {}) {
  const current = authenticated ? session : undefined;
  if (authenticated && !current) throw new DOMException("No session", "AbortError");
  if (current) {
    signal = signal ? AbortSignal.any([current.controller.signal, signal]) : current.controller.signal;
  }
  try {
    const result = await operation({ signal });
    signal?.throwIfAborted();
    if (result == null) throw new Error("服务返回了无法读取的响应。");
    return result;
  } catch (error) {
    if (error.status === 401 && current && current === session) {
      await resetToLoggedOut("会话已过期或被吊销，请重新登录。");
      throw new DOMException("Session ended", "AbortError");
    }
    if (error instanceof TypeError) throw new Error("无法连接到 Continuum 后端，请确认服务正在运行。");
    if (error instanceof ContinuumError) {
      const detail = error.detail?.detail || error.detail?.error_description;
      if (Array.isArray(detail)) {
        error.message = detail.map(({ loc, msg }) => loc.slice(1).join(".") + " " + msg).join("\n");
      } else if (detail?.message) {
        error.message = detail.message;
      } else if (!detail && error.status) {
        error.message = "请求失败（HTTP " + error.status + "）。";
      }
    }
    throw error;
  }
}

function request(path, options) {
  return callSdk(() => sendJson(path, options));
}

function withSession(operation, signal) {
  return callSdk(operation, { authenticated: true, signal });
}

function api(path, options = {}) {
  return withSession((init) => sendJson(path, { ...options, ...init }), options.signal);
}

function readSchemas() {
  return withSession((init) => sdk.schemas({}, init));
}

function showError(node, error) {
  if (error.name !== "AbortError") node.textContent = error.message;
}

/* ---------------- Top-Level Screen Switching ---------------- */

function setRootView(view) {
  $("setup-page").hidden = view !== "setup";
  $("login").hidden = view !== "login";
  $("consent-page").hidden = view !== "consent";
  $("workspace").hidden = view !== "workspace";
}

function showPage(page) {
  $("apps-page").hidden = page !== "apps";
  $("records-page").hidden = page !== "records";
  $("auth-page").hidden = page !== "auth";
  for (const link of document.querySelectorAll(".app-main-nav [data-page]")) {
    if (link.dataset.page === page) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  closeAllDropdowns();
}

function closeAllDropdowns() {
  for (const [btnId, menuId] of [["user-menu-btn", "user-dropdown"]]) {
    const menu = $(menuId);
    const trigger = $(btnId);
    if (menu) menu.hidden = true;
    if (trigger) trigger.setAttribute("aria-expanded", "false");
  }
}

function applyColorScheme(scheme) {
  const isDark = scheme === "dark";
  if (isDark) document.documentElement.dataset.colorScheme = "dark";
  else delete document.documentElement.dataset.colorScheme;
  if ($("theme-icon-sun")) $("theme-icon-sun").hidden = isDark;
  if ($("theme-icon-moon")) $("theme-icon-moon").hidden = !isDark;
  try {
    localStorage.setItem("continuum_color_scheme", isDark ? "dark" : "light");
  } catch {
    // ignore storage errors
  }
}

async function resetToLoggedOut(message = "") {
  stopRealtimeStream();
  session?.controller.abort();
  session = undefined;
  sdk.setAdminSession(null);
  pendingMfaToken = "";
  mfaRecoveryMode = false;
  apps = [];
  tables = [];
  activeDomain = "";
  activeKind = "";
  appFilterMode = "all";
  recordPage = undefined;
  recordQuery = "";
  recordRoleFilter = "";
  recordSort = "-occurred_at";
  selectedRecordIds.clear();
  activeInspectedId = "";
  syncRoleChipsUI();
  syncBulkbar();
  closeDialog();
  showToast("");
  $("app-rows").replaceChildren();
  $("record-rows").replaceChildren();
  $("record-columns").replaceChildren();
  $("collections-nav").replaceChildren();
  $("record-count").textContent = "";
  $("record-scroll").classList.remove("is-loading");
  $("record-scroll").hidden = true;
  for (const id of ["app-search", "collection-search", "record-search"]) $(id).value = "";
  $("record-search-clear").hidden = true;
  if ($("record-search-submit")) $("record-search-submit").hidden = true;
  for (const id of ["apps-error", "schema-error", "auth-error"]) $(id).textContent = "";
  $("records-message").replaceChildren();
  closeAllDropdowns();
  await refreshPublicAuthScreen(message);
}

async function refreshPublicAuthScreen(errorMsg = "") {
  try {
    publicAuthState = await request("auth/state");
  } catch (error) {
    setRootView("login");
    $("login-error").textContent = error.message;
    return;
  }

  if (publicAuthState.setup_required) {
    setRootView("setup");
    $("setup-error").textContent = errorMsg;
    $("setup-username").focus();
    return;
  }

  setRootView("login");
  const passkeyOnly = Boolean(publicAuthState.password_login_disabled);
  const canPasskey = Boolean(publicAuthState.has_passkeys && window.PublicKeyCredential);
  $("login-form").hidden = passkeyOnly;
  $("mfa-form").hidden = true;
  $("recovery-login-form").hidden = true;
  $("login-oauth-banner").hidden = !pendingOAuthConsentId;
  $("passkey-login-block").hidden = !(canPasskey || passkeyOnly);
  $("passkey-divider").hidden = passkeyOnly;
  $("passkey-only-footer").hidden = !passkeyOnly;
  if (publicAuthState.username) {
    if (!$("login-username").value) $("login-username").value = publicAuthState.username;
    if (!$("recovery-login-username").value) $("recovery-login-username").value = publicAuthState.username;
  }
  $("login-error").textContent = errorMsg;
  if (passkeyOnly) $("passkey-login-btn").focus();
  else ($("login-username").value ? $("login-password") : $("login-username")).focus();
}

function stopRealtimeStream() {
  clearTimeout(realtimeRefreshTimer);
  unsubscribeRealtime?.();
  unsubscribeRealtime = undefined;
  if ($("realtime-badge")) $("realtime-badge").hidden = true;
}

function startRealtimeStream() {
  stopRealtimeStream();
  if (!session) return;
  const currentSession = session;
  unsubscribeRealtime = sdk.realtime.subscribe({}, ({ event }) => {
    if (session !== currentSession) return;
    if (event === "connected") $("realtime-badge").hidden = false;
    if (event === "record" && !$("records-page").hidden) {
      clearTimeout(realtimeRefreshTimer);
      realtimeRefreshTimer = setTimeout(() => {
        if (session === currentSession && !$("records-page").hidden) {
          loadRecords(recordPage?.offset || 0);
        }
      }, 260);
    }
  }, (error) => {
    if (session !== currentSession) return;
    $("realtime-badge").hidden = true;
    if (error.status === 401) void resetToLoggedOut("会话已过期或被吊销，请重新登录。");
  });
}

async function enterAuthenticatedSession(meRes, { showRecoveryCodes = null } = {}) {
  session?.controller.abort();
  sdk.setAdminSession(meRes);
  const current = session = {
    owner: meRes.owner || {},
    controller: new AbortController(),
  };

  if (pendingOAuthConsentId) {
    await openOAuthConsentScreen(pendingOAuthConsentId);
    return;
  }

  setRootView("workspace");
  if ($("logged-user-name")) {
    $("logged-user-name").textContent = session.owner?.username || "owner@local";
  }
  const [appsRes, schemasRes] = await Promise.all([
    api("apps?include_revoked=true"),
    readSchemas().catch(() => ({ tables: [] })),
  ]);
  if (session !== current) return;
  apps = appsRes.apps;
  tables = schemasRes.tables || [];
  knownDomains = Array.isArray(schemasRes.domains) ? schemasRes.domains : [];
  renderApps();

  if (tables.length) {
    const preferred = tables.find((t) => t.kind === "expense") || tables[0];
    activeDomain = preferred.domain;
    activeKind = preferred.kind;
    openRecords();
  } else {
    showPage("apps");
  }
  startRealtimeStream();

  if (showRecoveryCodes?.length) {
    showRecoveryCodesDialog(showRecoveryCodes, "管理员初始化成功 — 请立即保存一次性恢复码", { offerPasskeyNext: true });
  }
}

async function boot() {
  try {
    publicAuthState = await request("auth/state");
  } catch (error) {
    setRootView("login");
    $("login-error").textContent = error.message;
    return;
  }

  if (publicAuthState.setup_required) {
    setRootView("setup");
    $("setup-username").focus();
    return;
  }

  if (publicAuthState.authenticated) {
    try {
      const me = await request("auth/me");
      await enterAuthenticatedSession(me);
      return;
    } catch {
      // Fall back to login screen if cookie expired in between
    }
  }
  await refreshPublicAuthScreen();
}

/* ---------------- First-Run Setup ---------------- */

$("toggle-setup-pw").addEventListener("click", () => {
  const input = $("setup-password");
  input.type = input.type === "password" ? "text" : "password";
  input.focus();
});

$("setup-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("setup-error").textContent = "";
  const pw = $("setup-password").value;
  const confirm = $("setup-password-confirm").value;
  if (pw !== confirm) {
    $("setup-error").textContent = "两次输入的密码不一致。";
    return;
  }
  $("setup-submit").disabled = true;
  try {
    const res = await request("auth/setup", {
      method: "POST",
      body: JSON.stringify({
        username: $("setup-username").value.trim(),
        display_name: $("setup-display-name").value.trim(),
        password: pw,
      }),
    });
    event.target.reset();
    await enterAuthenticatedSession(res, { showRecoveryCodes: res.recovery_codes });
  } catch (error) {
    showError($("setup-error"), error);
  } finally {
    $("setup-submit").disabled = false;
  }
});

/* ---------------- Unified Login (Passkey + Password + TOTP / Recovery) ---------------- */

$("toggle-password-visibility").addEventListener("click", () => {
  const input = $("login-password");
  input.type = input.type === "password" ? "text" : "password";
  input.focus();
});

$("passkey-login-btn").addEventListener("click", async () => {
  $("login-error").textContent = "";
  $("passkey-login-btn").disabled = true;
  try {
    if (!window.PublicKeyCredential) {
      throw new Error("当前浏览器不支持 WebAuthn / Passkey。");
    }
    const opts = await request("auth/passkeys/login/options", { method: "POST" });
    const pk = {
      ...opts.publicKey,
      challenge: b64urlToBytes(opts.publicKey.challenge),
      allowCredentials: (opts.publicKey.allowCredentials || []).map((c) => ({
        ...c,
        id: b64urlToBytes(c.id),
      })),
    };
    const cred = await navigator.credentials.get({ publicKey: pk });
    if (!cred) throw new Error("已取消 Passkey 验证。");
    const verified = await request("auth/passkeys/login/verify", {
      method: "POST",
      body: JSON.stringify({
        challenge_id: opts.challenge_id,
        credential_id: bytesToB64url(cred.rawId),
        client_data_json: bytesToB64url(cred.response.clientDataJSON),
        authenticator_data: bytesToB64url(cred.response.authenticatorData),
        signature: bytesToB64url(cred.response.signature),
      }),
    });
    await enterAuthenticatedSession(verified);
  } catch (error) {
    if (error.name === "NotAllowedError") {
      $("login-error").textContent = "Passkey 验证已取消或超时，请重试。";
    } else {
      showError($("login-error"), error);
    }
  } finally {
    $("passkey-login-btn").disabled = false;
  }
});

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-error").textContent = "";
  $("login-submit").disabled = true;
  try {
    const res = await request("auth/login/password", {
      method: "POST",
      body: JSON.stringify({
        username: $("login-username").value.trim(),
        password: $("login-password").value,
      }),
    });
    $("login-password").value = "";
    $("login-password").type = "password";
    if (res.mfa_required) {
      pendingMfaToken = res.mfa_token;
      mfaRecoveryMode = false;
      updateMfaModeUI();
      $("login-form").hidden = true;
      $("passkey-login-block").hidden = true;
      $("mfa-form").hidden = false;
      $("mfa-error").textContent = "";
      $("mfa-totp-code").focus();
      return;
    }
    await enterAuthenticatedSession(res);
  } catch (error) {
    showError($("login-error"), error);
  } finally {
    $("login-submit").disabled = false;
  }
});

function updateMfaModeUI() {
  $("mfa-totp-field").hidden = mfaRecoveryMode;
  $("mfa-recovery-field").hidden = !mfaRecoveryMode;
  $("mfa-toggle-mode").textContent = mfaRecoveryMode ? "改用 6 位动态验证码 (TOTP)" : "改用一次性恢复码";
}

$("mfa-toggle-mode").addEventListener("click", () => {
  mfaRecoveryMode = !mfaRecoveryMode;
  updateMfaModeUI();
  (mfaRecoveryMode ? $("mfa-recovery-code") : $("mfa-totp-code")).focus();
});

$("mfa-back-btn").addEventListener("click", () => {
  pendingMfaToken = "";
  $("mfa-form").hidden = true;
  $("login-form").hidden = false;
  $("passkey-login-block").hidden = !(publicAuthState?.has_passkeys && window.PublicKeyCredential);
  $("login-password").focus();
});

$("mfa-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("mfa-error").textContent = "";
  $("mfa-submit").disabled = true;
  try {
    const payload = { mfa_token: pendingMfaToken };
    if (mfaRecoveryMode) payload.recovery_code = $("mfa-recovery-code").value.trim();
    else payload.totp_code = $("mfa-totp-code").value.trim();

    const res = await request("auth/login/mfa", { method: "POST", body: JSON.stringify(payload) });
    pendingMfaToken = "";
    $("mfa-totp-code").value = "";
    $("mfa-recovery-code").value = "";
    await enterAuthenticatedSession(res);
  } catch (error) {
    showError($("mfa-error"), error);
  } finally {
    $("mfa-submit").disabled = false;
  }
});

$("open-recovery-login-btn").addEventListener("click", () => {
  $("passkey-login-block").hidden = true;
  $("login-form").hidden = true;
  $("recovery-login-form").hidden = false;
  $("recovery-login-error").textContent = "";
  $("recovery-login-code").focus();
});

$("recovery-back-btn").addEventListener("click", () => {
  $("recovery-login-form").hidden = true;
  $("passkey-login-block").hidden = false;
  $("login-form").hidden = Boolean(publicAuthState?.password_login_disabled);
  $("passkey-login-btn").focus();
});

$("recovery-login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("recovery-login-error").textContent = "";
  $("recovery-login-submit").disabled = true;
  try {
    const res = await request("auth/login/recovery", {
      method: "POST",
      body: JSON.stringify({
        username: $("recovery-login-username").value.trim(),
        recovery_code: $("recovery-login-code").value.trim(),
      }),
    });
    $("recovery-login-code").value = "";
    await enterAuthenticatedSession(res);
  } catch (error) {
    showError($("recovery-login-error"), error);
  } finally {
    $("recovery-login-submit").disabled = false;
  }
});

/* ---------------- OAuth 2.1 Consent Screen ---------------- */

async function openOAuthConsentScreen(consentId) {
  setRootView("consent");
  $("consent-error").textContent = "";
  $("consent-approve").disabled = $("consent-deny").disabled = true;
  try {
    const info = await api("auth/oauth/consent/" + encodeURIComponent(consentId));
    const app = info.app;
    $("consent-lead").textContent =
      "应用「" + (app.name || app.app_id) + "」请求通过 OAuth 2.1 + PKCE 获取您的 Continuum 数据访问授权：";

    const domWrap = el("div", "", "detail-value");
    if (app.allowed_domains === null) domWrap.append(el("span", "全部空间", "label label-warning"));
    else if (!app.allowed_domains.length) domWrap.append(el("span", "无", "cell-muted"));
    else for (const d of app.allowed_domains) domWrap.append(el("span", d, "label label-id"));

    const rows = [
      ["应用名称", el("strong", app.name || app.app_id)],
      ["App ID", el("span", app.app_id, "label label-id")],
      ["授权空间", domWrap],
      ["数据权限", el("span", app.can_write ? "读写 (Read/Write)" : "只读 (Read-Only)", app.can_write ? "label label-info" : "label label-muted")],
      ["隐私下限", privacyLabels[app.max_privacy_level] || ("L" + app.max_privacy_level)],
      ["安全保障", el("span", info.require_dpop ? "PKCE S256 + DPoP 设备绑定" : "PKCE S256 + 短命令牌", "label label-success")],
      ["回调地址", el("code", info.redirect_uri)],
    ];
    if (info.scope) rows.push(["请求 Scope", el("code", info.scope)]);

    $("consent-details").replaceChildren(buildDetailsGrid(rows));
    $("consent-approve").disabled = $("consent-deny").disabled = false;
  } catch (error) {
    showError($("consent-error"), error);
  }
}

async function submitOAuthConsent(approve) {
  $("consent-approve").disabled = $("consent-deny").disabled = true;
  $("consent-error").textContent = "";
  try {
    const res = await api("auth/oauth/consent/" + encodeURIComponent(pendingOAuthConsentId), {
      method: "POST",
      body: JSON.stringify({ approve }),
    });
    pendingOAuthConsentId = "";
    window.location.assign(res.redirect_to);
  } catch (error) {
    showError($("consent-error"), error);
    $("consent-approve").disabled = $("consent-deny").disabled = false;
  }
}

$("consent-approve").addEventListener("click", () => submitOAuthConsent(true));
$("consent-deny").addEventListener("click", () => submitOAuthConsent(false));

/* ---------------- Slide-Over Drawer (Overlay Panel) ---------------- */

function showDialog(title, contentNodes, footerNodes = []) {
  $("dialog-title").textContent = title;
  $("dialog-content").replaceChildren(...contentNodes);
  if (footerNodes.length) {
    $("dialog-footer").replaceChildren(...footerNodes);
    $("dialog-footer").hidden = false;
  } else {
    $("dialog-footer").replaceChildren();
    $("dialog-footer").hidden = true;
  }
  if (!$("inspector").open) $("inspector").showModal();
}

function syncActiveRowHighlight() {
  for (const tr of $("record-rows").querySelectorAll("tr[data-entity-id]")) {
    tr.classList.toggle("is-active", Boolean(activeInspectedId) && tr.dataset.entityId === activeInspectedId);
  }
}

function closeDialog() {
  for (const url of dialogObjectUrls) URL.revokeObjectURL(url);
  dialogObjectUrls = [];
  if ($("inspector").open) $("inspector").close();
  $("dialog-title").textContent = "";
  $("dialog-content").replaceChildren();
  $("dialog-footer").replaceChildren();
  $("dialog-footer").hidden = true;
  if (activeInspectedId) {
    activeInspectedId = "";
    syncActiveRowHighlight();
  }
}

function buildDetailsGrid(rows) {
  const grid = el("div", "", "details-grid");
  for (const [label, value] of rows) {
    const row = el("div", "", "detail-row");
    const val = el("div", "", "detail-value");
    if (typeof value === "string") val.textContent = value;
    else val.append(value);
    row.append(el("div", label, "detail-label"), val);
    grid.append(row);
  }
  return grid;
}

async function dialogAction(control, status, action) {
  dialogBusy = control.disabled = $("dialog-close").disabled = true;
  status.textContent = "";
  try {
    await action();
  } catch (error) {
    showError(status, error);
  } finally {
    dialogBusy = control.disabled = $("dialog-close").disabled = false;
  }
}

function showRecoveryCodesDialog(codes, title = "一次性恢复码（仅展示一次）", { offerPasskeyNext = false } = {}) {
  const alert = el("div", "每个恢复码仅可使用一次。请立即复制并保存到离线的密码管理器，关闭窗口后将无法再次查看明文。", "alert");
  const grid = el("div", "", "recovery-grid");
  for (const code of codes) grid.append(el("div", code, "recovery-chip"));
  const copyBtn = btn("复制全部恢复码", "btn btn-outline", async () => {
    try {
      await navigator.clipboard.writeText(codes.join("\n"));
      showToast("已复制全部 8 个恢复码");
    } catch {
      showToast("复制失败，请手动记录");
    }
  });
  const footer = [copyBtn];
  if (offerPasskeyNext && window.PublicKeyCredential) {
    footer.push(btn("下一步：绑定本机 Passkey →", "btn btn-expanded", () => {
      closeDialog();
      openAuthPage("passkeys").then(() => openAddPasskeyDialog());
    }));
  } else {
    footer.push(btn("我已保存", "btn btn-expanded", closeDialog));
  }
  showDialog(title, [alert, grid], footer);
}

/* ---------------- Apps View ---------------- */

function appStatusBadge(app) {
  if (app.revoked_at) return el("span", "已撤销", "label label-danger");
  if (app.app_id === "admin") return el("span", "内置", "label label-info");
  return el("span", "已接入", "label label-success");
}

function appAuthBadge(app) {
  if (app.app_id === "admin") return el("span", "Passkey / Cookie", "label label-info");
  const hasOAuth = Boolean(app.oauth?.redirect_uris?.length);
  if (hasOAuth) {
    return el(
      "span",
      app.oauth.require_dpop ? "OAuth 2.1 + DPoP" : "OAuth 2.1 PKCE",
      app.oauth.require_dpop ? "label label-success" : "label label-info",
    );
  }
  if (app.active_service_tokens > 0) {
    return el("span", "限时令牌 (" + app.active_service_tokens + ")", "label label-muted");
  }
  return el("span", "未配置回调", "label label-warning");
}

function businessApps() {
  return apps.filter((a) => (a.client_kind || "app") !== "mcp");
}

function mcpClients() {
  return apps.filter((a) => a.client_kind === "mcp");
}

function renderApps() {
  const query = $("app-search").value.trim().toLowerCase();
  const biz = businessApps();
  const activeCount = biz.filter((a) => !a.revoked_at).length;
  const revokedCount = biz.filter((a) => Boolean(a.revoked_at)).length;
  $("count-all").textContent = String(biz.length);
  $("count-active").textContent = String(activeCount);
  $("count-revoked").textContent = String(revokedCount);

  const visible = biz.filter((app) => {
    if (appFilterMode === "active" && app.revoked_at) return false;
    if (appFilterMode === "revoked" && !app.revoked_at) return false;
    return (app.name + " " + app.app_id).toLowerCase().includes(query);
  });

  const rows = visible.map((app) => {
    const tr = el("tr");
    tr.addEventListener("click", () => inspectApp(app));

    const idTd = el("td", "", "col-id");
    idTd.append(createIdPill(app.app_id, "复制 App ID"));

    const nameTd = el("td", app.name || app.app_id, "cell-primary");

    const authTd = el("td", "", "min-width");
    authTd.append(appAuthBadge(app));

    const domTd = el("td");
    if (app.allowed_domains === null) {
      domTd.append(el("span", "全部空间", "label label-muted"));
    } else if (!app.allowed_domains.length) {
      domTd.append(el("span", "无", "cell-muted"));
    } else {
      for (const dom of app.allowed_domains) domTd.append(el("span", dom, "label label-id"));
    }

    const permTd = el("td", "", "min-width");
    permTd.append(el("span", app.can_write ? "读写" : "只读", app.can_write ? "label label-muted" : "label label-warning"));

    const privTd = el("td", "", "min-width");
    privTd.append(el("span", "L" + app.max_privacy_level, "label label-id"));

    const statusTd = el("td", "", "min-width");
    statusTd.append(appStatusBadge(app));

    const metaTd = el("td", "", "col-meta");
    const arrow = el("span", "", "row-arrow");
    arrow.append(svgIcon("arrowRight", 16));
    metaTd.append(arrow);

    tr.append(idTd, nameTd, authTd, domTd, permTd, privTd, statusTd, metaTd);
    return tr;
  });

  $("app-rows").replaceChildren(...rows);
  $("app-empty").hidden = rows.length > 0;
  $("app-count").textContent = visible.length === biz.length
    ? "共 " + biz.length + " 个应用"
    : "显示 " + visible.length + " / " + biz.length + " 个应用";
}

function saveApp(app) {
  const index = apps.findIndex(({ app_id }) => app_id === app.app_id);
  if (index < 0) apps.push(app);
  else apps[index] = { ...apps[index], ...app };
  appsRevision++;
  renderApps();
}

async function refreshApps() {
  const revision = appsRevision;
  const current = session;
  $("apps-refresh").disabled = true;
  $("apps-refresh").classList.add("is-spinning");
  $("apps-error").textContent = "";
  try {
    const result = await api("apps?include_revoked=true");
    if (revision === appsRevision) {
      apps = result.apps;
      renderApps();
    }
  } catch (error) {
    showError($("apps-error"), error);
  } finally {
    $("apps-refresh").classList.remove("is-spinning");
    if (session === current) $("apps-refresh").disabled = false;
  }
}

function inspectApp(app) {
  let activeTab = "details";
  const isBuiltinAdmin = app.app_id === "admin";
  const tabsBar = el("div", "", "pb-tabs");
  const bodyHost = el("div", "", "drawer-tab-body");
  const tabSpecs = isBuiltinAdmin
    ? [["details", "应用详情"]]
    : [
        ["details", "应用详情"],
        ["oauth", "OAuth 2.1 / DPoP"],
        ["tokens", "限时服务令牌"],
      ];

  function renderTab() {
    for (const node of tabsBar.querySelectorAll(".pb-tab")) {
      node.classList.toggle("active", node.dataset.tab === activeTab);
    }

    if (activeTab === "details") {
      const domainChips = el("div", "", "detail-value");
      for (const domain of app.allowed_domains ?? [""]) {
        const chip = el("button", domain || "全部空间", "domain-chip-btn");
        chip.type = "button";
        chip.addEventListener("click", () => {
          closeDialog();
          openRecords(domain);
        });
        domainChips.append(chip);
      }
      if (!domainChips.childElementCount) domainChips.textContent = "无";

      const rows = [
        ["App ID", createIdPill(app.app_id, "复制 App ID")],
        ["认证协议", appAuthBadge(app)],
        ["状态", appStatusBadge(app)],
        ["数据空间", domainChips],
        ["数据权限", app.can_write ? "读写 (Read/Write)" : "只读 (Read-Only)"],
        ["角色", app.is_admin ? "超级管理员" : "接入应用"],
        ["隐私下限", privacyLabels[app.max_privacy_level] || ("L" + app.max_privacy_level)],
        ["活跃 OAuth 会话", String(app.active_oauth_sessions || 0)],
        ["接入时间", formatFullDate(app.created_at)],
      ];
      if (app.revoked_at) rows.push(["撤销时间", formatFullDate(app.revoked_at)]);
      bodyHost.replaceChildren(buildDetailsGrid(rows));
    } else if (activeTab === "oauth") {
      const oauth = app.oauth || { redirect_uris: [], require_dpop: true, access_token_ttl_sec: 900, refresh_token_ttl_sec: 2592000 };
      const form = el("form", "", "pb-form");

      const urisField = el("div", "", "form-field");
      urisField.append(el("label", "OAuth 2.1 回调地址白名单（每行一个，严格全匹配）"));
      const urisArea = el("textarea", "", "mono");
      urisArea.rows = 3;
      urisArea.value = (oauth.redirect_uris || []).join("\n");
      urisArea.placeholder = "http://localhost:3000/callback";
      urisArea.spellcheck = false;
      urisField.append(urisArea);

      const dpopWrap = el("div", "", "form-switch");
      const dpopCb = el("input");
      dpopCb.type = "checkbox";
      dpopCb.id = "edit-app-dpop";
      dpopCb.checked = oauth.require_dpop !== false;
      const dpopLbl = el("label", "强制 RFC 9449 DPoP 设备密钥绑定（推荐）");
      dpopLbl.htmlFor = "edit-app-dpop";
      dpopWrap.append(dpopCb, dpopLbl);

      const err = el("p", "", "form-error");
      err.setAttribute("role", "alert");

      const saveBtn = el("button", "保存 OAuth 2.1 配置", "btn");
      saveBtn.type = "submit";
      if (app.revoked_at) saveBtn.disabled = true;

      form.addEventListener("submit", (event) => {
        event.preventDefault();
        dialogAction(saveBtn, err, async () => {
          const uris = urisArea.value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
          const res = await api("apps/" + encodeURIComponent(app.app_id) + "/oauth", {
            method: "PUT",
            body: JSON.stringify({
              redirect_uris: uris,
              require_dpop: dpopCb.checked,
              access_token_ttl_sec: oauth.access_token_ttl_sec || 900,
              refresh_token_ttl_sec: oauth.refresh_token_ttl_sec || 2592000,
            }),
          });
          app.oauth = res.oauth;
          saveApp(app);
          showToast("已更新 OAuth 2.1 安全配置");
        });
      });

      const base = window.location.origin;
      const firstRedirect = (oauth.redirect_uris && oauth.redirect_uris[0]) || "http://localhost:3000/callback";
      const firstDomain = (app.allowed_domains && app.allowed_domains[0]) || "ledger";
      const sdkSnippet = [
        `import { ContinuumClient } from "${base}/sdk/continuum.js";`,
        "",
        "const client = new ContinuumClient({",
        `  baseUrl: "${base}",`,
        `  clientId: "${app.app_id}",`,
        `  redirectUri: "${firstRedirect}",`,
        "});",
        "",
        "// 1) 回调页自动完成 PKCE + DPoP 换令牌",
        "if (client.isCallback()) await client.handleCallback();",
        "// 2) 未登录时跳转到 Continuum 授权页",
        "if (!client.isAuthenticated()) await client.login();",
        "// 3) 自动带 DPoP 签名与无感刷新调业务 API",
        `const { records } = await client.records.query({ domains: ["${firstDomain}"] });`,
      ].join("\n");

      const guide = [
        "SDK Module: " + base + "/sdk/continuum.js",
        "Discovery:  " + base + "/.well-known/oauth-authorization-server",
        "Authorize:  " + base + "/oauth/authorize?response_type=code&client_id=" + app.app_id + "&redirect_uri=<URI>&code_challenge=<S256>&code_challenge_method=S256",
        "Token:      POST " + base + "/oauth/token  (Header: DPoP: <dpop+jwt>)",
        "API Call:   Authorization: DPoP <access_token>  +  DPoP: <dpop+jwt with ath>",
      ].join("\n");

      const sdkHead = el("div", "", "history-card-head");
      sdkHead.append(
        el("div", "前端 JS SDK 快速接入（自动 PKCE + 不可导出 DPoP 密钥）", "drawer-section-title"),
        btn("复制代码", "btn btn-sm btn-outline", async () => {
          await navigator.clipboard.writeText(sdkSnippet);
          showToast("已复制 SDK 接入代码");
        }),
      );
      const sdkSec = el("div", "", "drawer-section");
      sdkSec.append(sdkHead, el("pre", sdkSnippet, "code-block"));

      const guideSec = el("div", "", "drawer-section");
      guideSec.append(el("div", "原生 OAuth 2.1 端点", "drawer-section-title"), el("pre", guide, "code-block"));

      form.append(urisField, dpopWrap, err, saveBtn);
      bodyHost.replaceChildren(form, sdkSec, guideSec);
    } else if (activeTab === "tokens") {
      bodyHost.replaceChildren(el("p", "正在加载限时服务令牌...", "help-block"));
      api("apps/" + encodeURIComponent(app.app_id) + "/tokens")
        .then((res) => {
          if (activeTab !== "tokens") return;
          const nodes = [];
          if (!app.revoked_at) {
            const mintForm = el("form", "", "pb-form");
            const row = el("div", "", "form-row");
            const lblF = el("div", "", "form-field required");
            lblF.append(el("label", "令牌用途标签"));
            const lblIn = el("input");
            lblIn.required = true;
            lblIn.placeholder = "MCP Agent / 本地脚本";
            lblF.append(lblIn);

            const ttlF = el("div", "", "form-field");
            ttlF.append(el("label", "有效天数（强制过期）"));
            const ttlWrap = el("div", "", "select-wrap");
            const ttlSel = el("select");
            for (const [d, text] of [[7, "7 天"], [30, "30 天（默认）"], [90, "90 天"], [180, "180 天"]]) {
              const opt = new Option(text, String(d));
              if (d === 30) opt.selected = true;
              ttlSel.append(opt);
            }
            const chev = document.createElementNS("http://www.w3.org/2000/svg", "svg");
            chev.setAttribute("class", "select-chevron");
            chev.setAttribute("viewBox", "0 0 24 24");
            chev.setAttribute("width", "16");
            chev.setAttribute("height", "16");
            chev.setAttribute("fill", "none");
            chev.setAttribute("stroke", "currentColor");
            chev.setAttribute("stroke-width", "2");
            const pl = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
            pl.setAttribute("points", "6 9 12 15 18 9");
            chev.append(pl);
            ttlWrap.append(ttlSel, chev);
            ttlF.append(ttlWrap);

            row.append(lblF, ttlF);
            const mintErr = el("p", "", "form-error");
            const mintBtn = el("button", "+ 签发限时服务令牌", "btn btn-sm");
            mintBtn.type = "submit";
            mintForm.append(row, mintErr, mintBtn);
            mintForm.addEventListener("submit", (e) => {
              e.preventDefault();
              dialogAction(mintBtn, mintErr, async () => {
                const created = await api("apps/" + encodeURIComponent(app.app_id) + "/tokens", {
                  method: "POST",
                  body: JSON.stringify({
                    label: lblIn.value.trim(),
                    expires_in_days: Number(ttlSel.value),
                  }),
                });
                await refreshApps();
                showToken(app, created.api_token, created.token.expires_at);
              });
            });
            nodes.push(mintForm);
          }

          if (!res.tokens.length) {
            nodes.push(el("p", "当前没有已签发的服务令牌（推荐优先使用 OAuth 2.1 + DPoP）。", "help-block"));
          } else {
            const list = el("div", "", "history-list");
            for (const tok of res.tokens) {
              const card = el("div", "", "history-card");
              const head = el("div", "", "history-card-head");
              const statusPill = tok.revoked_at
                ? el("span", "已撤销", "label label-danger")
                : new Date(tok.expires_at) <= new Date()
                  ? el("span", "已过期", "label label-warning")
                  : el("span", "有效", "label label-success");
              head.append(el("strong", tok.label), statusPill);
              const meta = el(
                "p",
                "过期时间: " + formatFullDate(tok.expires_at) + " · 最近使用: " + formatFullDate(tok.last_used_at),
                "help-block",
              );
              card.append(head, meta);
              if (!tok.revoked_at) {
                const revBtn = btn("吊销该令牌", "btn btn-sm btn-danger-outline", async () => {
                  await api("apps/" + encodeURIComponent(app.app_id) + "/tokens/" + encodeURIComponent(tok.token_id), {
                    method: "DELETE",
                  });
                  showToast("已吊销服务令牌 " + tok.label);
                  await refreshApps();
                  renderTab();
                });
                card.append(revBtn);
              }
              list.append(card);
            }
            nodes.push(list);
          }
          bodyHost.replaceChildren(...nodes);
        })
        .catch((err) => {
          if (activeTab === "tokens") bodyHost.replaceChildren(el("p", err.message, "form-error"));
        });
    }
  }

  for (const [key, label] of tabSpecs) {
    const tabBtn = el("button", label, "pb-tab");
    tabBtn.type = "button";
    tabBtn.dataset.tab = key;
    tabBtn.addEventListener("click", () => {
      activeTab = key;
      renderTab();
    });
    tabsBar.append(tabBtn);
  }
  renderTab();

  const footer = [btn("关闭", "btn btn-transparent", closeDialog)];
  if (!app.revoked_at && !isBuiltinAdmin) {
    footer.unshift(btn("撤销应用访问", "btn btn-danger-outline", () => confirmRevoke(app)));
  }
  showDialog(app.name || app.app_id, [tabsBar, bodyHost], footer);
}

function confirmRevoke(app) {
  const error = el("p", "", "form-error");
  error.setAttribute("role", "alert");
  const warning = el(
    "div",
    "撤销「" + (app.name || app.app_id) + "」后，该应用的所有 OAuth 2.1 设备会话、刷新令牌及限时服务令牌将立即全部失效，历史数据仍保留在 Vault 中。",
    "alert danger",
  );
  const cancel = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) inspectApp(app); });
  const confirmBtn = btn("确认撤销", "btn btn-danger", () => dialogAction(confirmBtn, error, async () => {
    const result = await api("apps/" + encodeURIComponent(app.app_id), { method: "DELETE" });
    saveApp({ ...app, revoked_at: result.revoked_at, active_oauth_sessions: 0, active_service_tokens: 0 });
    closeDialog();
    showToast("已撤销「" + (app.name || app.app_id) + "」及全部活跃会话");
  }));
  showDialog("撤销应用访问", [warning, error], [cancel, confirmBtn]);
  cancel.focus();
}

function domainNames(schemas = tables) {
  return [...new Set([
    ...schemas.map(({ domain }) => domain),
    ...knownDomains,
    ...apps.flatMap(({ allowed_domains }) => allowed_domains ?? []),
    ...mcpClients().filter((c) => !c.revoked_at && c.can_write).map((c) => c.app_id),
  ])].sort();
}

async function openInstall() {
  const current = session;
  $("install").disabled = true;
  $("apps-error").textContent = "";
  try {
    const result = await readSchemas();
    tables = result.tables;
    if (Array.isArray(result.domains)) knownDomains = result.domains;
    renderInstallForm(domainNames(result.tables));
  } catch (error) {
    showError($("apps-error"), error);
  } finally {
    if (session === current) $("install").disabled = false;
  }
}

function renderInstallForm(domains) {
  const form = $("install-template").content.firstElementChild.cloneNode(true);
  const fields = form.elements;
  fields.domain.replaceChildren(
    new Option("选择数据空间...", ""),
    ...domains.map((domain) => new Option(domain, domain)),
  );
  if (!domains.length) {
    fields.mode.options[0].disabled = true;
    fields.mode.value = "manifest";
  }

  function updateMode() {
    for (const group of form.querySelectorAll("[data-mode]")) {
      group.hidden = group.disabled = group.dataset.mode !== fields.mode.value;
    }
  }
  fields.mode.addEventListener("change", updateMode);
  updateMode();

  const cancelBtn = btn("取消", "btn btn-transparent", () => {
    if (!dialogBusy) closeDialog();
  });
  const submit = el("button", "接入 App", "btn btn-expanded");
  submit.type = "submit";
  submit.setAttribute("form", "install-form");

  const error = form.querySelector(".form-error");
  fields.file.addEventListener("change", async () => {
    const [file] = fields.file.files;
    if (!file) return;
    try {
      const manifest = await file.text();
      if (fields.file.files[0] === file) fields.manifest.value = manifest;
      error.textContent = "";
    } catch {
      error.textContent = "无法读取清单文件，请重新选择或直接粘贴 JSON。";
    }
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    dialogAction(submit, error, async () => {
      let body;
      if (fields.mode.value === "manifest") {
        body = fields.manifest.value.trim();
        let manifest;
        try { manifest = JSON.parse(body); } catch { throw new Error("接入清单必须是有效的 JSON。"); }
        if (!manifest || typeof manifest !== "object" || Array.isArray(manifest)) {
          throw new Error("接入清单必须是 JSON 对象。");
        }
      } else {
        const redirectUris = fields.redirectUris.value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
        body = JSON.stringify({
          name: fields.appName.value.trim(),
          domain: fields.domain.value,
          can_write: fields.canWrite.checked,
          max_privacy_level: Number(fields.privacy.value),
          redirect_uris: redirectUris,
          require_dpop: fields.requireDpop.checked,
          issue_service_token: fields.issueServiceToken.checked,
        });
      }
      const appId = encodeURIComponent(fields.appId.value.trim());
      const result = await api("apps/" + appId + "/installation", { method: "PUT", body });
      if (result.created) $("app-search").value = "";
      await refreshApps();
      if (result.tables) {
        const res = await readSchemas().catch(() => null);
        if (res) {
          tables = res.tables;
          if (Array.isArray(res.domains)) knownDomains = res.domains;
          renderCollectionsSidebar();
        }
      }
      if (result.api_token) {
        showToken(result.app, result.api_token, result.token_expires_at);
      } else {
        closeDialog();
        showToast("「" + result.app.name + "」已接入（OAuth 2.1 + PKCE + DPoP，无静态密钥）");
      }
    });
  });

  showDialog("接入 App / 安装表结构", [form], [cancelBtn, submit]);
  fields.appId.focus();
}

function showToken(app, token, expiresAt = null) {
  const msg = "请立即保存「" + app.name + "」的限时服务令牌（仅展示一次）"
    + (expiresAt ? "，将于 " + formatFullDate(expiresAt) + " 自动过期。" : "。");
  const info = el("div", msg, "alert");
  const field = el("div", "", "form-field");
  field.append(el("label", "Scoped Service Token (Bearer)"));
  const input = el("input", "", "mono");
  input.value = token;
  input.readOnly = true;
  input.spellcheck = false;
  field.append(input);

  const status = el("p", "", "help-block");
  const copyBtn = btn("复制令牌", "btn btn-outline", async () => {
    try {
      await navigator.clipboard.writeText(input.value);
      status.textContent = "令牌已复制到剪贴板。";
      showToast("令牌已复制");
    } catch {
      input.select();
      status.textContent = "已选中令牌，请按 Ctrl+C 复制。";
    }
  });
  const bodyNodes = [info, field];
  if (app.client_kind === "mcp") {
    const mcpActions = el("div", "", "semantic-chips-row");
    const copyHttpBtn = btn("复制 Streamable HTTP 配置", "btn btn-sm btn-secondary", async () => {
      const cfg = buildMcpHttpConfig(app.app_id, token);
      try {
        await navigator.clipboard.writeText(cfg);
        status.textContent = "已复制含该令牌的 MCP Streamable HTTP 配置，直接粘贴到 Cursor / Claude Code / Antigravity 即可。";
        showToast("已复制 MCP HTTP 配置");
      } catch {
        status.textContent = "自动复制失败，请手动复制上方令牌。";
      }
    });
    const copyStdioBtn = btn("复制 Stdio 桥接配置", "btn btn-sm btn-secondary", async () => {
      const cfg = buildMcpStdioConfig(app.app_id, token);
      try {
        await navigator.clipboard.writeText(cfg);
        status.textContent = "已复制含该令牌的 MCP Stdio 桥接配置，直接粘贴到 Claude Desktop 即可。";
        showToast("已复制 MCP Stdio 配置");
      } catch {
        status.textContent = "自动复制失败，请手动复制上方令牌。";
      }
    });
    mcpActions.append(copyHttpBtn, copyStdioBtn);
    bodyNodes.push(mcpActions);
  }
  bodyNodes.push(status);
  const doneBtn = btn("完成", "btn btn-expanded", closeDialog);
  showDialog("限时服务令牌已签发", bodyNodes, [copyBtn, doneBtn]);
  copyBtn.focus();
}

/* ---------------- Unified Auth & Settings View ---------------- */

function buildMcpHttpConfig(clientId, tokenValue = "<在此粘贴限时服务令牌>") {
  return JSON.stringify(
    {
      mcpServers: {
        ["continuum-" + clientId]: {
          url: window.location.origin + "/mcp",
          headers: { Authorization: "Bearer " + tokenValue },
        },
      },
    },
    null,
    2,
  );
}

function buildMcpStdioConfig(clientId, tokenValue = "<在此粘贴限时服务令牌>") {
  return JSON.stringify(
    {
      mcpServers: {
        ["continuum-" + clientId]: {
          command: "python",
          args: ["-m", "continuum.mcp_server.server"],
          env: {
            CONTINUUM_URL: window.location.origin,
            CONTINUUM_TOKEN: tokenValue,
          },
        },
      },
    },
    null,
    2,
  );
}

const MCP_TOOL_CATALOG = [
  { name: "search", desc: "检索记录", requiresWrite: false },
  { name: "list_schemas", desc: "查看表结构", requiresWrite: false },
  { name: "add", desc: "新增记录", requiresWrite: true },
  { name: "update", desc: "修改记录", requiresWrite: true },
  { name: "delete", desc: "删除记录", requiresWrite: true },
];

function mcpEligibleTools(_allowedDomains, canWrite) {
  return MCP_TOOL_CATALOG.filter((t) => !(t.requiresWrite && !canWrite)).map((t) => t.name);
}

function mcpEffectiveExposedTools(client) {
  const eligible = mcpEligibleTools(client.allowed_domains, Boolean(client.can_write));
  if (!Array.isArray(client.allowed_mcp_tools)) return eligible;
  const allowSet = new Set(client.allowed_mcp_tools);
  return eligible.filter((name) => allowSet.has(name));
}

function buildToolExposureSelector(initialAllowedTools, { getDomains, getCanWrite, getClientId, disabled = false }) {
  const details = el("details", "", "mcp-advanced-tools");
  const summary = el("summary", "高级：工具权限");
  const body = el("div", "", "mcp-advanced-tools-body");
  const head = el("div", "", "field-group-head");
  const warnEl = el("p", "", "perm-hint-warn");
  warnEl.hidden = true;
  const presetBtns = el("div", "", "inline-action-btns");

  const grid = el("div", "", "tool-toggle-grid");
  const selectedSet = new Set(
    Array.isArray(initialAllowedTools)
      ? initialAllowedTools
      : MCP_TOOL_CATALOG.map((t) => t.name),
  );
  const rows = [];
  let prevCanWrite = Boolean(getCanWrite());

  for (const spec of MCP_TOOL_CATALOG) {
    const item = el("label", "", "tool-toggle-item");
    const cb = el("input");
    cb.type = "checkbox";
    cb.value = spec.name;
    cb.checked = selectedSet.has(spec.name);
    const meta = el("span", "", "tool-toggle-meta");
    const nameEl = el("span", spec.name, "tool-toggle-name");
    const descEl = el("span", spec.desc, "tool-toggle-desc");
    meta.append(nameEl, descEl);
    item.append(cb, meta);
    grid.append(item);
    rows.push({ spec, item, cb, descEl });

    cb.addEventListener("change", () => {
      if (cb.checked) selectedSet.add(spec.name);
      else selectedSet.delete(spec.name);
      sync();
    });
  }

  function sync() {
    const canWrite = Boolean(getCanWrite());
    // When write transitions from false -> true and no write tool was previously selected, enable write tools automatically
    if (canWrite && !prevCanWrite) {
      const hasAnyWrite = MCP_TOOL_CATALOG.some((t) => t.requiresWrite && selectedSet.has(t.name));
      if (!hasAnyWrite) {
        for (const t of MCP_TOOL_CATALOG) {
          if (t.requiresWrite) selectedSet.add(t.name);
        }
      }
    }
    prevCanWrite = canWrite;

    let eligibleCount = 0;
    let exposedCount = 0;
    let writeExposed = 0;

    for (const { spec, item, cb, descEl } of rows) {
      const blockedWrite = spec.requiresWrite && !canWrite;
      const unavailable = blockedWrite;

      if (!unavailable) eligibleCount++;
      cb.disabled = disabled || unavailable;
      cb.checked = !unavailable && selectedSet.has(spec.name);
      if (cb.checked) {
        exposedCount++;
        if (spec.requiresWrite) writeExposed++;
      }

      item.classList.toggle("is-unavailable", unavailable);
      item.classList.toggle("is-selected", cb.checked);
      descEl.textContent = blockedWrite ? "需开启读写" : spec.desc;
    }
    summary.textContent = "高级：工具权限（" + exposedCount + "/" + eligibleCount + "）";
    if (canWrite && writeExposed === 0) {
      warnEl.textContent = "已关闭全部写入工具，AI 当前无法执行写入";
      warnEl.hidden = false;
    } else {
      warnEl.hidden = true;
    }
  }

  if (!disabled) {
    presetBtns.append(
      btn("全选可用", "btn xs secondary", () => {
        for (const name of mcpEligibleTools(getDomains(), getCanWrite())) selectedSet.add(name);
        sync();
      }),
      btn("全不选", "btn xs secondary", () => {
        selectedSet.clear();
        sync();
      }),
    );
  }

  head.append(el("span", "按需微调暴露给 AI 的 MCP 工具", "help-block"), presetBtns);
  body.append(head, grid, warnEl);
  details.append(summary, body);
  sync();

  return {
    node: details,
    sync,
    readTools() {
      const eligible = mcpEligibleTools(getDomains(), getCanWrite());
      return eligible.filter((name) => selectedSet.has(name));
    },
  };
}

function buildSelectChevron() {
  const ns = "http://www.w3.org/2000/svg";
  const chev = document.createElementNS(ns, "svg");
  chev.setAttribute("class", "select-chevron");
  chev.setAttribute("viewBox", "0 0 24 24");
  chev.setAttribute("width", "16");
  chev.setAttribute("height", "16");
  chev.setAttribute("fill", "none");
  chev.setAttribute("stroke", "currentColor");
  chev.setAttribute("stroke-width", "2");
  const pl = document.createElementNS(ns, "polyline");
  pl.setAttribute("points", "6 9 12 15 18 9");
  chev.append(pl);
  return chev;
}

function buildMcpPermissionMatrix({
  initialAllowed,
  initialWritable,
  initialWritableTables = null,
  initialCanWrite,
  getPrivacyLevel,
  getClientId,
  onChange,
  disabled = false,
}) {
  const wrap = el("div", "", "field-group-block");
  const head = el("div", "", "field-group-head");
  head.append(el("div", "App 空间权限", "field-group-label"));

  const addSpaceBtn = btn("+ 添加空间", "btn xs secondary", () => {
    addRow.hidden = !addRow.hidden;
    if (!addRow.hidden) addInput.focus();
  });
  if (!disabled) head.append(addSpaceBtn);

  const allSwitch = el("div", "", "form-switch");
  const allCb = el("input");
  allCb.type = "checkbox";
  allCb.id = "mcp-all-ro-" + Math.random().toString(36).slice(2, 7);
  allCb.checked = initialAllowed === null;
  allCb.disabled = disabled;
  const allLbl = el("label", "全部空间默认只读（含未来新建空间）");
  allLbl.htmlFor = allCb.id;
  allSwitch.append(allCb, allLbl);

  const mcpIds = new Set(mcpClients().map((c) => c.app_id));
  const selfIdInit = typeof getClientId === "function" ? String(getClientId() || "").trim() : "";
  const allowedInit = Array.isArray(initialAllowed) ? initialAllowed : [];
  const writableInit = Array.isArray(initialWritable) ? initialWritable : [];
  const baseDomains = domainNames().filter((d) => !mcpIds.has(d));
  const knownList = [...new Set([...baseDomains, ...allowedInit, ...writableInit])]
    .filter((d) => d && d !== selfIdInit)
    .sort();

  const modes = new Map();
  for (const dom of knownList) {
    if (initialCanWrite && writableInit.includes(dom)) modes.set(dom, "write");
    else if (initialAllowed === null || allowedInit.includes(dom)) modes.set(dom, "read");
    else modes.set(dom, "none");
  }

  // Only treat standalone own-space write as explicitly enabled when no App has writable_domains
  let ownSpaceChecked = Boolean(initialCanWrite) && writableInit.length === 0;

  const listEl = el("div", "", "app-perm-list");
  const rowRefs = new Map();
  const initialTablesSet = Array.isArray(initialWritableTables) ? new Set(initialWritableTables) : null;
  const tableChecks = new Map(); // dom -> Map(tid -> { cb, refOnly })

  function tablesForDomain(dom) {
    return (tables || [])
      .filter((t) => t.domain === dom)
      .sort((a, b) => {
        const ra = a.definition?.reference_only ? 1 : 0;
        const rb = b.definition?.reference_only ? 1 : 0;
        return ra - rb || a.kind.localeCompare(b.kind);
      });
  }

  function renderRow(dom) {
    const group = el("div", "", "app-perm-group");
    const row = el("div", "", "app-perm-row");
    const nameEl = el("span", dom, "app-perm-name");
    const seg = el("div", "", "perm-seg");
    const btns = {};
    for (const [mode, label] of [["none", "不访问"], ["read", "只读"], ["write", "读写"]]) {
      const b = el("button", label, "perm-seg-btn");
      b.type = "button";
      b.dataset.mode = mode;
      b.addEventListener("click", () => {
        if (b.disabled) return;
        modes.set(dom, mode);
        sync();
        if (onChange) onChange();
      });
      seg.append(b);
      btns[mode] = b;
    }
    row.append(nameEl, seg);
    group.append(row);

    const domTables = tablesForDomain(dom);
    let tablesBox = null;
    if (domTables.length) {
      tablesBox = el("div", "", "app-perm-tables");
      tablesBox.append(el("span", "允许写入的表：", "app-perm-tables-label"));
      const pills = el("div", "", "app-perm-tables-pills");
      const domMap = tableChecks.get(dom) || new Map();
      tableChecks.set(dom, domMap);
      for (const tbl of domTables) {
        const tid = dom + "/" + tbl.kind;
        const refOnly = Boolean(tbl.definition?.reference_only);
        const pill = el("label", "", "table-perm-pill" + (refOnly ? " is-ref" : ""));
        const cb = el("input");
        cb.type = "checkbox";
        cb.disabled = disabled;
        if (domMap.has(tid)) {
          cb.checked = domMap.get(tid).cb.checked;
        } else if (initialTablesSet !== null) {
          cb.checked = initialTablesSet.has(tid);
        } else {
          cb.checked = !refOnly;
        }
        cb.addEventListener("change", () => {
          if (onChange) onChange();
        });
        pill.append(cb, el("span", tbl.kind, "mono"));
        if (refOnly) pill.append(el("span", "参考表", "table-perm-ref-tag"));
        if (tbl.definition?.description) pill.title = tbl.definition.description;
        pills.append(pill);
        domMap.set(tid, { cb, refOnly });
      }
      tablesBox.append(pills);
      group.append(tablesBox);
    }

    listEl.append(group);
    rowRefs.set(dom, { row: group, btns, tablesBox });
  }

  const emptyEl = el("div", "暂无已安装 App，可点右上角「+ 添加空间」", "help-block");
  emptyEl.style.padding = "10px 12px";

  function rebuildList() {
    listEl.replaceChildren();
    rowRefs.clear();
    const selfId = typeof getClientId === "function" ? String(getClientId() || "").trim() : "";
    const doms = [...modes.keys()].filter((d) => d !== selfId).sort();
    if (!doms.length) {
      listEl.append(emptyEl);
    } else {
      for (const dom of doms) renderRow(dom);
    }
  }

  const addRow = el("div", "", "add-custom-space-row");
  addRow.hidden = true;
  const addInput = el("input", "", "mono");
  addInput.placeholder = "输入空间名，例如：notes";
  addInput.spellcheck = false;
  addInput.disabled = disabled;
  const confirmAdd = btn("添加", "btn xs secondary", () => {
    const val = addInput.value.trim();
    const selfId = typeof getClientId === "function" ? String(getClientId() || "").trim() : "";
    if (!val || val === selfId) return;
    if (!modes.has(val)) {
      modes.set(val, "read");
      rebuildList();
      sync();
      if (onChange) onChange();
    }
    addInput.value = "";
    addRow.hidden = true;
  });
  addInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      confirmAdd.click();
    }
  });
  addRow.append(addInput, confirmAdd);

  const ownSwitch = el("div", "", "form-switch");
  const ownCb = el("input");
  ownCb.type = "checkbox";
  ownCb.id = "mcp-own-write-" + Math.random().toString(36).slice(2, 7);
  ownCb.checked = ownSpaceChecked;
  ownCb.disabled = disabled;
  const ownLbl = el("label", "允许写入自身独立记忆空间");
  ownLbl.htmlFor = ownCb.id;
  ownSwitch.append(ownCb, ownLbl);

  const l2Hint = el("p", "L2 仅聚合模式下不可开启写入", "perm-hint-warn");
  l2Hint.hidden = true;

  ownCb.addEventListener("change", () => {
    ownSpaceChecked = ownCb.checked;
    sync();
    if (onChange) onChange();
  });

  allCb.addEventListener("change", () => {
    if (allCb.checked) {
      for (const [dom, m] of modes.entries()) {
        if (m === "none") modes.set(dom, "read");
      }
    }
    sync();
    if (onChange) onChange();
  });

  function isL2() {
    return typeof getPrivacyLevel === "function" && Number(getPrivacyLevel()) >= 2;
  }

  function hasAppWrite() {
    if (isL2()) return false;
    const selfId = typeof getClientId === "function" ? String(getClientId() || "").trim() : "";
    for (const [dom, m] of modes.entries()) {
      if (dom !== selfId && m === "write") return true;
    }
    return false;
  }

  function sync() {
    const l2 = isL2();
    const selfId = typeof getClientId === "function" ? String(getClientId() || "").trim() : "";
    // Remove selfId row if user typed an existing domain name into client ID
    if (selfId && rowRefs.has(selfId)) rebuildList();

    for (const [dom, { btns, tablesBox }] of rowRefs.entries()) {
      let cur = modes.get(dom) || "none";
      if (l2 && cur === "write") {
        cur = "read";
        modes.set(dom, cur);
      }
      if (allCb.checked && cur === "none") {
        cur = "read";
        modes.set(dom, cur);
      }
      btns.none.disabled = disabled || allCb.checked;
      btns.read.disabled = disabled;
      btns.write.disabled = disabled || l2;
      for (const m of ["none", "read", "write"]) {
        btns[m].classList.toggle("is-active", cur === m);
      }
      if (tablesBox) {
        tablesBox.hidden = l2 || cur !== "write";
      }
    }

    const appWriting = hasAppWrite();
    l2Hint.hidden = !l2;
    if (l2) {
      ownCb.checked = false;
      ownCb.disabled = true;
      ownLbl.textContent = "允许写入自身独立记忆空间";
    } else if (appWriting) {
      ownCb.checked = true;
      ownCb.disabled = true;
      ownLbl.textContent = selfId
        ? "自身独立记忆空间（" + selfId + "）已随读写权限自动开启"
        : "自身独立记忆空间已随读写权限自动开启";
    } else {
      ownCb.checked = ownSpaceChecked;
      ownCb.disabled = disabled;
      ownLbl.textContent = selfId
        ? "允许写入自身独立记忆空间（" + selfId + "）"
        : "允许写入自身独立记忆空间";
    }
  }

  rebuildList();
  sync();
  wrap.append(head, allSwitch, listEl, addRow, ownSwitch, l2Hint);

  return {
    node: wrap,
    sync,
    readState() {
      const l2 = isL2();
      const selfId = typeof getClientId === "function" ? String(getClientId() || "").trim() : "";
      const readable = [];
      const writable = [];
      for (const [dom, m] of modes.entries()) {
        if (dom === selfId) continue;
        if (m === "read") readable.push(dom);
        else if (m === "write") {
          readable.push(dom);
          if (!l2) writable.push(dom);
        }
      }
      const allowed_domains = allCb.checked ? null : readable.sort();
      const can_write = !l2 && (writable.length > 0 || ownSpaceChecked);
      let writable_tables = null;
      if (can_write && writable.length > 0) {
        const picked = [];
        let hasAnyTableConfig = false;
        for (const dom of writable) {
          const domMap = tableChecks.get(dom);
          if (!domMap || !domMap.size) continue;
          hasAnyTableConfig = true;
          for (const [tid, { cb }] of domMap.entries()) {
            if (cb.checked) picked.push(tid);
          }
        }
        if (hasAnyTableConfig) writable_tables = picked.sort();
      }
      return {
        allowed_domains,
        writable_domains: can_write ? writable.sort() : [],
        writable_tables,
        can_write,
      };
    },
  };
}

async function openAuthPage(tab = activeAuthTab) {
  activeAuthTab = tab;
  showPage("auth");
  for (const b of document.querySelectorAll("[data-auth-tab]")) {
    b.classList.toggle("active", b.dataset.authTab === activeAuthTab);
  }
  const labels = {
    overview: "账号与双因素",
    passkeys: "Passkeys (WebAuthn)",
    mcp: "MCP 接入与权限",
    semantic: "语义检索与索引",
    "search-models": "检索模型",
    sessions: "活跃会话与设备",
    events: "安全审计日志",
    backups: "备份与恢复",
  };
  $("auth-breadcrumb-sub").textContent = labels[activeAuthTab] || "账号与双因素";
  await refreshAuthData();
}

async function refreshAuthData() {
  const current = session;
  $("auth-error").textContent = "";
  $("auth-refresh").disabled = true;
  $("auth-refresh").classList.add("is-spinning");
  try {
    const [stateRes, meRes, pkRes, appsRes, sessRes, evRes, auditRes, bkpRes, statusRes] = await Promise.all([
      request("auth/state"),
      api("auth/me"),
      api("auth/passkeys"),
      api("apps?include_revoked=true"),
      api("auth/sessions?include_revoked=true"),
      api("auth/events?limit=100"),
      api("audit?limit=100"),
      api("backups"),
      withSession((init) => sdk.status(init)).catch(() => null),
    ]);
    if (session !== current) return;
    publicAuthState = stateRes;
    sdk.setAdminSession(meRes);
    session.owner = meRes.owner || {};
    apps = appsRes.apps || [];
    renderApps();
    authCache = {
      passkeys: pkRes.passkeys || [],
      browserSessions: sessRes.browser_sessions || [],
      oauthSessions: sessRes.oauth_sessions || [],
      events: evRes.events || [],
      mcpAudit: auditRes.logs || [],
      backups: bkpRes.backups || [],
      status: statusRes,
    };
    const activeOAuth = authCache.oauthSessions.filter((s) => !s.revoked_at).length;
    const activeMcp = mcpClients().filter((c) => !c.revoked_at).length;
    $("auth-passkey-badge").textContent = String(authCache.passkeys.length);
    if ($("auth-mcp-badge")) $("auth-mcp-badge").textContent = String(activeMcp);
    if ($("auth-semantic-badge")) {
      const emb = authCache.status?.embedding;
      if (!emb || !emb.enabled || !emb.embedder_ready) {
        $("auth-semantic-badge").textContent = "词法";
      } else {
        $("auth-semantic-badge").textContent = Math.round(emb.coverage_pct ?? 0) + "%";
      }
    }
    $("auth-session-badge").textContent = String(authCache.browserSessions.length + activeOAuth);
    $("auth-backup-badge").textContent = String(authCache.backups.length);
    renderAuthTab();
  } catch (error) {
    showError($("auth-error"), error);
  } finally {
    $("auth-refresh").classList.remove("is-spinning");
    if (session) $("auth-refresh").disabled = false;
  }
}

function renderAuthTab() {
  const host = $("auth-panel-host");
  const actions = $("auth-header-actions");
  actions.replaceChildren();

  if (activeAuthTab === "overview") {
    actions.append(btn("+ 绑定 Passkey", "btn", openAddPasskeyDialog));
    renderAuthOverview(host);
  } else if (activeAuthTab === "passkeys") {
    actions.append(btn("+ 绑定新 Passkey", "btn", openAddPasskeyDialog));
    renderPasskeysTab(host);
  } else if (activeAuthTab === "mcp") {
    actions.append(btn("+ 新增 MCP 客户端", "btn", openNewMcpClientDialog));
    renderMcpTab(host);
  } else if (activeAuthTab === "semantic") {
    const ready = Boolean(authCache.status?.embedding?.embedder_ready);
    const fillBtn = btn("补齐缺失索引", "btn btn-outline", () => runEmbeddingReindex(false, fillBtn));
    const rebuildBtn = btn("全量重建向量", "btn", () => runEmbeddingReindex(true, rebuildBtn));
    fillBtn.disabled = !ready;
    rebuildBtn.disabled = !ready;
    actions.append(fillBtn, rebuildBtn);
    renderSemanticTab(host);
  } else if (activeAuthTab === "search-models") {
    renderSearchModelsTab(host);
  } else if (activeAuthTab === "sessions") {
    actions.append(btn("吊销其他全部会话", "btn btn-danger-outline", confirmRevokeAllSessions));
    renderSessionsTab(host);
  } else if (activeAuthTab === "events") {
    renderAuthEventsTab(host);
  } else if (activeAuthTab === "backups") {
    actions.append(
      btn("上传备份并恢复", "btn btn-outline", openUploadRestoreDialog),
      btn("+ 立即创建备份", "btn", createBackupNow),
    );
    renderBackupsTab(host);
  }
}

async function runEmbeddingReindex(force, triggerBtn) {
  $("auth-error").textContent = "";
  const prevText = triggerBtn ? triggerBtn.textContent : "";
  if (triggerBtn) {
    triggerBtn.disabled = true;
    triggerBtn.textContent = force ? "重建中..." : "索引中...";
  }
  try {
    const res = await api("embeddings/reindex?force=" + (force ? "true" : "false"), { method: "POST" });
    showToast(
      (force ? "全量向量重建完成" : "缺失向量补齐完成")
      + "：已索引 " + res.indexed_count + " 条记录（" + res.elapsed_ms + " ms）",
    );
    await refreshAuthData();
  } catch (err) {
    showError($("auth-error"), err);
  } finally {
    if (triggerBtn) {
      triggerBtn.textContent = prevText;
      triggerBtn.disabled = !authCache.status?.embedding?.embedder_ready;
    }
  }
}

function renderSearchModelsTab(host) {
  const current = session;
  const card = el("section", "", "table-card-block");
  const header = el("div", "", "table-card-head");
  const active = el("span", "正在获取模型…", "help-block");
  header.append(el("h2", "检索模型", "table-card-title"), active);
  const body = el("div", "", "semantic-card-body");
  function selector(id, label) {
    const field = el("div", "", "form-field");
    const title = el("label", label);
    const wrap = el("div", "", "select-wrap");
    const input = el("select");
    input.id = id;
    title.htmlFor = id;
    wrap.append(input, buildSelectChevron());
    field.append(title, wrap);
    return { field, input };
  }
  const { field: modelField, input: select } = selector("search-model-choice", "已安装模型");
  const device = selector("search-model-device", "推理设备");
  device.input.append(new Option("自动检测 · GPU 优先", "auto"), new Option("CPU", "cpu"), new Option("GPU", "gpu"));
  const hardware = el("p", "", "help-block");
  const activate = btn("应用模型与设备", "btn", () => submit(
    "search/models/active", "PUT", { model_id: select.value, device: device.input.value },
  ));
  activate.disabled = true;
  const modelStatus = el("p", "", "help-block");
  modelStatus.setAttribute("role", "status");

  const download = el("form", "", "pb-form");
  const catalog = selector("search-model-catalog", "下载模型");
  const sourceField = el("div", "", "form-field");
  const source = el("input");
  source.id = "search-model-url";
  source.type = "url";
  source.required = true;
  source.placeholder = "https://huggingface.co/…/resolve/main/…gguf";
  const sourceLabel = el("label", "魔搭或 Hugging Face 公开 GGUF 链接");
  sourceLabel.htmlFor = source.id;
  sourceField.append(sourceLabel, source);
  const fetchButton = el("button", "下载权重", "btn btn-outline");
  fetchButton.type = "submit";
  fetchButton.disabled = true;
  const downloadStatus = el("p", "粘贴任一分片的链接即可自动下载整套权重。", "help-block");
  downloadStatus.setAttribute("role", "status");
  const cancel = btn("取消下载", "btn btn-outline", () => submit("search/models/download", "DELETE", {}));
  cancel.type = "button";
  cancel.hidden = true;
  download.append(catalog.field, sourceField, fetchButton, cancel, downloadStatus);
  const error = el("p", "", "form-error");
  error.setAttribute("role", "alert");
  body.append(modelField, device.field, hardware, activate, modelStatus, download, error);
  card.append(header, body);
  const wrapper = el("div", "", "settings-wrapper");
  wrapper.append(card);
  host.replaceChildren(wrapper);

  let state;
  let timer;
  let submitting = false;
  const visible = () => current === session && card.isConnected && !$("auth-page").hidden;
  const size = (bytes) => bytes >= 1024 ** 3
    ? (bytes / 1024 ** 3).toFixed(2) + " GiB"
    : (bytes / 1024 ** 2).toFixed(1) + " MiB";
  function syncButtons() {
    const loading = submitting || state?.activation?.status === "loading";
    const external = state?.models.find(model => model.id === select.value)?.external;
    const fetching = state?.download?.status === "downloading";
    if (external) device.input.value = "auto";
    select.disabled = !state || loading;
    device.input.disabled = !state || loading || !!external;
    device.input.options[2].disabled = !state?.gpu_devices.length;
    activate.disabled = !state || loading || !select.value || (!state.runtime && !external)
      || (select.value === state.active && device.input.value === state.device && !state.fallback);
    source.disabled = submitting || fetching || !!catalog.input.value;
    sourceField.hidden = !!catalog.input.value;
    catalog.input.disabled = !state || submitting || fetching;
    fetchButton.disabled = !state || submitting || fetching;
    cancel.hidden = !fetching;
    cancel.disabled = submitting || !fetching;
  }
  function render(result) {
    if (!visible()) return;
    clearTimeout(timer);
    const modelsChanged = JSON.stringify(state?.models) !== JSON.stringify(result.models);
    if (!state) {
      device.input.value = result.activation?.status === "loading" ? result.activation.device : result.device;
      catalog.input.replaceChildren(...result.catalog.map(item =>
        new Option(item.name + " · " + size(item.bytes) + " · 魔搭", item.url)), new Option("自定义链接", ""));
    }
    const downloaded = result.download?.status === "ready" &&
      (state?.download?.status === "downloading" || (state && state.download?.id !== result.download.id));
    state = result;
    const { activation, download: job, models } = state;
    const selected = downloaded ? job.id : select.value || (activation?.status === "loading" ? activation.id : state.active);
    if (modelsChanged) {
      select.replaceChildren(new Option("选择模型", ""), ...models.map((model) =>
        new Option(model.name + (model.bytes ? " · " + size(model.bytes) : ""), model.id),
      ));
    }
    if (modelsChanged || downloaded) {
      select.value = models.some((model) => model.id === selected) ? selected : "";
    }
    const activeName = models.find((model) => model.id === state.active)?.name;
    const currentDevice = state.active_device?.toUpperCase() || (state.active_runtime === "external" ? "外部服务" : "按需加载");
    active.textContent = activeName ? "当前启用 · " + activeName + " · " + currentDevice : "尚未启用问句解析模型";
    hardware.textContent = state.gpu_devices.length ? "可用 GPU · " + state.gpu_devices.join("、") :
      "本地运行器未检测到可用 GPU，自动模式会使用 CPU。";
    const layers = state.offloaded_layers ? " · " + state.offloaded_layers + " 层已加载到 GPU" : "";
    modelStatus.textContent = activation?.status === "loading" ? "正在加载并验证模型。关键词查询仍可使用。"
      : activation?.status === "failed" ? activation.error
      : state.fallback ? state.fallback
      : state.active_runtime === "external" && select.value === "configured" ? "设备由外部推理服务管理。"
      : !state.runtime ? "激活本地 GGUF 需要安装 llama-server 或 llama-cpp-python。"
      : "本地运行器 · " + (state.active_runtime === "external" ? state.runtime : state.active_runtime || state.runtime) + layers;
    downloadStatus.textContent = job?.status === "ready" ? (job.verified ? "SHA-256 校验通过。" : "") + "权重已下载，可以在已安装模型中启用。"
      : job?.status === "failed" ? job.error
      : job?.status === "cancelled" ? "下载已取消。"
      : job?.status === "downloading" ? (job.file || "正在连接模型来源…") + (job.total
        ? " · " + job.part + "/" + job.parts + " · " + Math.floor(100 * job.received / job.total) + "% · " + size(job.received) + " / " + size(job.total) : "")
      : "权重按需下载到本机模型库。自定义分片模型可粘贴任一分片链接。";
    syncButtons();
    if (activation?.status === "loading" || job?.status === "downloading") timer = setTimeout(refresh, 1200);
  }
  async function refresh() {
    if (!visible()) return;
    try {
      const previous = state;
      const result = await api("search/models");
      if (!submitting && previous === state) render(result);
    } catch (err) {
      showError(error, err);
    }
  }
  async function submit(path, method, data) {
    if (submitting) return;
    clearTimeout(timer);
    submitting = true;
    syncButtons();
    error.textContent = "";
    try {
      render(await api(path, { method, body: JSON.stringify(data) }));
    } catch (err) {
      showError(error, err);
      refresh();
    } finally {
      submitting = false;
      syncButtons();
    }
  }
  select.addEventListener("change", syncButtons);
  device.input.addEventListener("change", syncButtons);
  catalog.input.addEventListener("change", syncButtons);
  download.addEventListener("submit", (event) => {
    event.preventDefault();
    submit("search/models/download", "POST", { url: catalog.input.value || source.value.trim() });
  });
  refresh();
}

function renderSemanticTab(host) {
  const emb = authCache.status?.embedding || {
    total_indexable: 0,
    indexed_count: 0,
    missing_count: 0,
    pending_jobs: 0,
    failed_jobs: 0,
    done_jobs: 0,
    coverage_pct: 0,
    enabled: false,
    embedder_ready: false,
    reranker_ready: false,
    embedder_model: null,
    reranker_model: null,
    worker_running: false,
    last_run_at: null,
    last_indexed_count: 0,
    total_indexed: 0,
    last_error: null,
  };

  const wrapper = el("div", "", "settings-wrapper wide");

  // Top Row: 3 PocketBase v0.43 Summary Tiles
  const topRow = el("div", "", "form-row-3");
  const covTile = el("div", "", "form-field readonly-tile");
  const covVal = el("div", "", "readonly-tile-value");
  covVal.append(
    el("span", emb.indexed_count + " / " + emb.total_indexable + " 条"),
    emb.missing_count === 0 && emb.embedder_ready
      ? el("span", Math.round(emb.coverage_pct) + "%", "label label-success")
      : emb.embedder_ready
        ? el("span", "待索引 " + emb.missing_count, "label label-warning")
        : el("span", "未启用", "label label-muted"),
  );
  covTile.append(el("div", "向量索引覆盖率", "readonly-tile-label"), covVal);

  const engTile = el("div", "", "form-field readonly-tile");
  const engVal = el("div", "", "readonly-tile-value");
  engVal.append(
    el("span", emb.embedder_model || "仅词法检索", "mono"),
    emb.embedder_ready
      ? el("span", emb.reranker_ready ? "ONNX + Reranker" : "ONNX", "label label-success")
      : el("span", "词法模式", "label label-muted"),
  );
  engTile.append(el("div", "本地语义引擎", "readonly-tile-label"), engVal);

  const wkTile = el("div", "", "form-field readonly-tile");
  const wkVal = el("div", "", "readonly-tile-value");
  wkVal.append(
    el("span", emb.worker_running ? "自动运行中" : "未启动"),
    emb.pending_jobs > 0
      ? el("span", "队列 " + emb.pending_jobs, "label label-info")
      : emb.worker_running
        ? el("span", "空闲待命", "label label-success")
        : el("span", "已关闭", "label label-muted"),
  );
  wkTile.append(el("div", "后台向量化 Worker", "readonly-tile-label"), wkVal);
  topRow.append(covTile, engTile, wkTile);

  // Card 1: Interactive Semantic Recall Playground
  const searchBlock = el("section", "", "table-card-block");
  const sHead = el("div", "", "table-card-head");
  const sTitle = el("div");
  sTitle.append(
    el("div", "语义召回实测", "table-card-title"),
    el("div", "按事件日期和来源记录的状态查找，再按主题相关性排序。", "table-card-desc"),
  );
  const sModeBadge = el(
    "span",
    semanticTestState.response
      ? semanticTestState.response.mode + " · " + semanticTestState.elapsedMs + " ms"
      : (emb.embedder_ready ? "混合语义就绪" : "词法回退模式"),
    "label " + (semanticTestState.response?.mode === "hybrid" || (!semanticTestState.response && emb.embedder_ready) ? "label-success" : "label-muted"),
  );
  sHead.append(sTitle, sModeBadge);
  searchBlock.append(sHead);

  const sBody = el("div", "", "semantic-card-body");
  const form = el("form", "", "pb-form");
  const qRow = el("div", "", "semantic-query-row");

  const qField = el("div", "", "form-field");
  qField.append(el("label", "自然语言查询"));
  const qIn = el("input");
  qIn.placeholder = "例如：早上喝什么咖啡 / 最近运动计划 / 技术学习购书报销";
  qIn.value = semanticTestState.query;
  qField.append(qIn);

  const dField = el("div", "", "form-field");
  dField.append(el("label", "限定空间"));
  const dWrap = el("div", "", "select-wrap");
  const dSel = el("select");
  dSel.append(new Option("全部数据空间", ""));
  for (const dom of domainNames()) {
    const opt = new Option(dom, dom);
    if (dom === semanticTestState.domain) opt.selected = true;
    dSel.append(opt);
  }
  dWrap.append(dSel, buildSelectChevron());
  dField.append(dWrap);

  const runBtn = el("button", "测试语义召回", "btn");
  runBtn.type = "submit";
  qRow.append(qField, dField, runBtn);

  const chipsRow = el("div", "", "semantic-chips-row");
  chipsRow.append(el("span", "快速示例：", "help-block"));
  for (const sample of ["早上喝什么咖啡", "这周健身锻炼安排", "学习技术买书开销"]) {
    chipsRow.append(
      btn(sample, "btn xs secondary", () => {
        qIn.value = sample;
        executeSemanticTest();
      }),
    );
  }

  const errEl = el("p", semanticTestState.error || "", "form-error");
  const resultsHost = el("div");

  function renderResults() {
    resultsHost.replaceChildren();
    const resp = semanticTestState.response;
    if (!resp) {
      resultsHost.append(el("p", "输入一句话或点击上方示例，实时验证本地 ONNX 语义召回与打分。", "help-block"));
      return;
    }
    sModeBadge.textContent = resp.mode + " · " + semanticTestState.elapsedMs + " ms · 命中 " + resp.count + " 条";
    sModeBadge.className = "label " + (resp.mode === "hybrid" ? "label-success" : "label-muted");

    const plan = resp.search_plan;
    const reason = { timeout: "问句解析超时", busy: "模型正在处理其他查询", warming: "模型正在加载",
      unavailable: "问句解析模型暂不可用" }[resp.search_fallback];
    if (reason) resultsHost.append(el("p", reason + (resp.mode === "hybrid" ? "，已使用关键词和向量检索。" : "，已使用关键词检索。"), "help-block"));
    if (plan?.intent_source === "literal") resultsHost.append(el("p", "原文直接命中，跳过模型解析。", "help-block"));
    const stateLabel = { planned: "已安排", completed: "已完成", cancelled: "已取消" }[plan?.evidence];
    const scope = [];
    if (plan?.start || plan?.end) {
      const localDate = (iso) => dateOnlyFmt.format(new Date(iso)).replaceAll("/", "-");
      const range = plan.start && plan.end ? localDate(plan.start) + " 至 " + localDate(plan.end)
        : plan.start ? localDate(plan.start) + " 起" : "截至 " + localDate(plan.end);
      scope.push(range + "（" + plan.timezone + "）");
    }
    if (plan?.unresolved_time) scope.push("这句中的日期未能用于限定事件发生时间");
    if (stateLabel) scope.push("记录状态 · " + stateLabel);
    if (scope.length) resultsHost.append(el("p", scope.join("　"), "help-block"));
    if (!resp.results || !resp.results.length) {
      const message = stateLabel
        ? "在当前范围内，没有找到来源标明「" + stateLabel + "」的相关记录。"
        : "在当前范围内没有找到相关记录。";
      resultsHost.append(el("div", message, "placeholder-section"));
      return;
    }
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["相关性", "空间", "类型", "摘要", "标签", "时间", ""]) htr.append(el("th", col));
    thead.append(htr);
    const tbody = el("tbody");
    for (const rec of resp.results) {
      const tr = el("tr");
      tr.addEventListener("click", () => {
        openRecords(rec.domain);
      });
      const scoreTd = el("td", "", "min-width");
      const scoreNum = rec.score;
      scoreTd.append(
        el(
          "span",
          typeof scoreNum === "number" ? scoreNum.toFixed(3) : "—",
          "label " + (scoreNum >= 0.5 ? "label-success" : scoreNum >= 0.1 ? "label-info" : "label-muted"),
        ),
      );
      const domTd = el("td", "", "min-width");
      domTd.append(el("span", rec.domain, "label label-id"));
      const kindTd = el("td", "", "min-width");
      kindTd.append(el("span", rec.kind, "label label-muted"));
      const sumTd = el("td", rec.summary || "—", "cell-primary");
      const tagTd = el("td", "", "min-width");
      if (Array.isArray(rec.tags) && rec.tags.length) {
        const tw = el("div", "", "inline-action-btns");
        for (const t of rec.tags.slice(0, 3)) tw.append(el("span", t, "label label-muted"));
        tagTd.append(tw);
      } else {
        tagTd.append(el("span", "—", "cell-muted"));
      }
      const metaTd = el("td", "", "col-meta");
      const arrow = el("span", "", "row-arrow");
      arrow.append(svgIcon("arrowRight", 16));
      metaTd.append(arrow);

      tr.append(scoreTd, domTd, kindTd, sumTd, tagTd, createDateCell(rec.occurred_at), metaTd);
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    resultsHost.append(scroll);
  }

  async function executeSemanticTest() {
    const q = qIn.value.trim();
    if (!q) return;
    const requestId = ++semanticTestState.requestId;
    semanticTestState.query = q;
    semanticTestState.domain = dSel.value;
    semanticTestState.response = null;
    resultsHost.replaceChildren();
    sModeBadge.textContent = "检索中";
    semanticTestState.error = "";
    errEl.textContent = "";
    runBtn.disabled = true;
    runBtn.textContent = "检索中...";
    const t0 = performance.now();
    try {
      const body = { query: q, top_k: 6, timezone: dateOnlyFmt.resolvedOptions().timeZone };
      if (dSel.value) body.domains = [dSel.value];
      const res = await withSession((init) => sdk.search(body, init));
      if (requestId !== semanticTestState.requestId) return;
      semanticTestState.response = res;
      semanticTestState.elapsedMs = Math.round(performance.now() - t0);
      renderResults();
    } catch (err) {
      if (requestId !== semanticTestState.requestId) return;
      sModeBadge.textContent = "检索失败";
      semanticTestState.error = err.message || String(err);
      errEl.textContent = semanticTestState.error;
    } finally {
      if (requestId === semanticTestState.requestId) {
        runBtn.disabled = false;
        runBtn.textContent = "测试语义召回";
      }
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    executeSemanticTest();
  });

  form.append(qRow, chipsRow, errEl);
  sBody.append(form, resultsHost);
  searchBlock.append(sBody);
  renderResults();

  // Card 2: Worker & Queue Details
  const detBlock = el("section", "", "table-card-block");
  const dHead = el("div", "", "table-card-head");
  const dTitle = el("div");
  dTitle.append(
    el("div", "后台队列与模型状态", "table-card-title"),
    el("div", "每次通过业务 App 或 MCP add 写入记录后，后台异步 Worker 会自动被唤醒并增量更新本地 ONNX 向量索引。", "table-card-desc"),
  );
  dHead.append(dTitle, el("span", "Vault v" + (authCache.status?.active_version ?? 0), "label label-id"));
  detBlock.append(dHead);

  const detBody = el("div", "", "semantic-card-body");
  const rows = [
    ["Bi-Encoder 模型", emb.embedder_model ? el("span", emb.embedder_model + " · " + (emb.embedder_provider || "按需加载"), "label label-id") : "未检测到或已关闭"],
    ["Cross-Encoder 重排", emb.reranker_model ? el("span", emb.reranker_model + " · " + (emb.reranker_provider || "按需加载"), "label label-id") : "未启用"],
    ["异步队列统计", "待处理 " + emb.pending_jobs + " · 已完成 " + emb.done_jobs + " · 失败 " + emb.failed_jobs],
    ["最近后台运行", emb.last_run_at ? formatFullDate(emb.last_run_at) + "（本轮索引 " + emb.last_indexed_count + " 条，累计 " + emb.total_indexed + " 条）" : "等待首次写入唤醒"],
  ];
  if (emb.last_error) {
    rows.push(["最近错误", el("span", emb.last_error, "label label-danger")]);
  }
  detBody.append(buildDetailsGrid(rows));
  detBlock.append(detBody);

  wrapper.append(topRow, searchBlock, detBlock);
  host.replaceChildren(wrapper);
}

function renderMcpTab(host) {
  const wrapper = el("div", "", "settings-wrapper wide");
  const clients = mcpClients();
  const activeClients = clients.filter((c) => !c.revoked_at);
  const endpointUrl = window.location.origin + "/mcp";

  const topRow = el("div", "", "form-row");

  const epTile = el("div", "", "form-field readonly-tile");
  const epVal = el("div", "", "readonly-tile-value");
  epVal.append(createIdPill(endpointUrl, "复制 MCP 端点"));
  epTile.append(el("div", "MCP 端点", "readonly-tile-label"), epVal);

  const cntTile = el("div", "", "form-field readonly-tile");
  const cntVal = el("div", "", "readonly-tile-value");
  cntVal.append(el("span", activeClients.length + " 个启用 / 共 " + clients.length + " 个"));
  cntTile.append(el("div", "客户端", "readonly-tile-label"), cntVal);

  topRow.append(epTile, cntTile);

  const block = el("section", "", "table-card-block");
  const head = el("div", "", "table-card-head");
  head.append(el("div", "MCP 客户端", "table-card-title"), el("span", clients.length + " 个", "label label-id"));
  block.append(head);

  if (!clients.length) {
    const empty = el("div", "", "placeholder-section");
    empty.append(
      svgIcon("shield", 36),
      el("p", "暂无 MCP 客户端"),
      btn("+ 新增 MCP 客户端", "btn btn-sm", openNewMcpClientDialog),
    );
    block.append(empty);
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["客户端", "空间权限", "隐私", "工具", "状态", ""]) {
      htr.append(el("th", col));
    }
    thead.append(htr);
    const tbody = el("tbody");
    for (const cli of clients) {
      const tr = el("tr");
      tr.addEventListener("click", () => inspectMcpClient(cli));

      const clientTd = el("td");
      const clientWrap = el("div", "", "inline-action-btns");
      clientWrap.append(el("span", cli.name || cli.app_id, "cell-primary"), createIdPill(cli.app_id, "复制 ID"));
      clientTd.append(clientWrap);

      const domTd = el("td");
      const domWrap = el("div", "", "inline-action-btns");
      const writableSet = new Set(cli.can_write && Array.isArray(cli.writable_domains) ? cli.writable_domains : []);
      if (cli.allowed_domains === null) {
        domWrap.append(el("span", "全部可读", "label label-warning"));
        for (const wd of writableSet) {
          domWrap.append(el("span", wd + " 读写", "label label-info"));
        }
      } else {
        const allListed = [...new Set([...(cli.allowed_domains || []), ...writableSet])].sort();
        if (!allListed.length) {
          domWrap.append(el("span", cli.can_write ? "仅自身读写" : "无", "label label-muted"));
        } else {
          for (const d of allListed) {
            const isW = writableSet.has(d);
            domWrap.append(el("span", d + (isW ? " 读写" : " 只读"), "label " + (isW ? "label-info" : "label-id")));
          }
        }
      }
      domTd.append(domWrap);

      const privTd = el("td", "", "min-width");
      privTd.append(el("span", "L" + cli.max_privacy_level, "label label-id"));

      const exposed = mcpEffectiveExposedTools(cli);
      const eligible = mcpEligibleTools(cli.allowed_domains, Boolean(cli.can_write));
      const toolTd = el("td", "", "min-width");
      const toolBadge = el(
        "span",
        exposed.length ? exposed.length + "/" + eligible.length : "0",
        "label " + (exposed.length ? "label-id" : "label-warning"),
      );
      toolBadge.title = exposed.length ? exposed.join(", ") : "已隐藏全部工具";
      toolTd.append(toolBadge);

      const stTd = el("td", "", "min-width");
      stTd.append(cli.revoked_at ? el("span", "已撤销", "label label-danger") : el("span", "启用", "label label-success"));

      const metaTd = el("td", "", "col-meta");
      const arrow = el("span", "", "row-arrow");
      arrow.append(svgIcon("arrowRight", 16));
      metaTd.append(arrow);

      tr.append(clientTd, domTd, privTd, toolTd, stTd, metaTd);
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    block.append(scroll);
  }

  wrapper.append(topRow, block);
  host.replaceChildren(wrapper);
}

function openNewMcpClientDialog() {
  const form = el("form", "", "pb-form");
  form.id = "new-mcp-client-form";

  const idRow = el("div", "", "form-row");
  const idField = el("div", "", "form-field required");
  idField.append(el("label", "MCP 客户端 ID"));
  const idIn = el("input", "", "mono");
  idIn.required = true;
  idIn.maxLength = 64;
  idIn.pattern = "[A-Za-z0-9][A-Za-z0-9._\\-]{0,63}";
  idIn.placeholder = "claude-desktop";
  idIn.spellcheck = false;
  idField.append(idIn);

  const nameField = el("div", "", "form-field required");
  nameField.append(el("label", "显示名称"));
  const nameIn = el("input");
  nameIn.required = true;
  nameIn.maxLength = 120;
  nameIn.placeholder = "Claude 个人记忆助手";
  nameField.append(nameIn);
  idRow.append(idField, nameField);

  const privRow = el("div", "", "form-row");
  const privField = el("div", "", "form-field");
  privField.append(el("label", "隐私脱敏下限"));
  const privWrap = el("div", "", "select-wrap");
  const privSel = el("select");
  for (const [val, txt] of [
    ["1", "L1 · 受控共享（推荐，屏蔽 L0 并脱敏敏感键）"],
    ["2", "L2 · 仅聚合数值（最严格）"],
    ["0", "L0 · 全部级别（含本地原文，仅限本机信任 AI）"],
  ]) {
    const opt = new Option(txt, val);
    if (val === "1") opt.selected = true;
    privSel.append(opt);
  }
  privWrap.append(privSel, buildSelectChevron());
  privField.append(privWrap);

  const ttlField = el("div", "", "form-field");
  ttlField.append(el("label", "初始限时令牌有效期"));
  const ttlWrap = el("div", "", "select-wrap");
  const ttlSel = el("select");
  for (const [d, txt] of [[7, "7 天"], [30, "30 天（默认）"], [90, "90 天"], [180, "180 天"]]) {
    const opt = new Option(txt, String(d));
    if (d === 30) opt.selected = true;
    ttlSel.append(opt);
  }
  ttlWrap.append(ttlSel, buildSelectChevron());
  ttlField.append(ttlWrap);
  privRow.append(privField, ttlField);

  let permMatrix;
  let toolSelector;
  function syncAll() {
    if (permMatrix) permMatrix.sync();
    if (toolSelector) toolSelector.sync();
  }

  permMatrix = buildMcpPermissionMatrix({
    initialAllowed: [],
    initialWritable: [],
    initialCanWrite: false,
    getPrivacyLevel: () => Number(privSel.value),
    getClientId: () => idIn.value.trim(),
    onChange: syncAll,
  });
  toolSelector = buildToolExposureSelector(null, {
    getDomains: () => permMatrix.readState().allowed_domains,
    getCanWrite: () => permMatrix.readState().can_write,
    getClientId: () => idIn.value.trim(),
  });
  privSel.addEventListener("change", syncAll);
  idIn.addEventListener("input", syncAll);

  const err = el("p", "", "form-error");
  err.setAttribute("role", "alert");

  form.append(idRow, privRow, permMatrix.node, toolSelector.node, err);

  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const submitBtn = el("button", "创建并签发令牌", "btn btn-expanded");
  submitBtn.type = "submit";
  submitBtn.setAttribute("form", "new-mcp-client-form");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    dialogAction(submitBtn, err, async () => {
      const perm = permMatrix.readState();
      if (Array.isArray(perm.allowed_domains) && !perm.allowed_domains.length && !perm.can_write) {
        throw new Error("请至少为一个 App 分配权限，或开启「全部空间默认只读」/「允许写入自身独立记忆空间」。");
      }
      const res = await api("apps", {
        method: "POST",
        body: JSON.stringify({
          app_id: idIn.value.trim(),
          name: nameIn.value.trim(),
          client_kind: "mcp",
          allowed_domains: perm.allowed_domains,
          writable_domains: perm.writable_domains,
          writable_tables: perm.writable_tables,
          allowed_mcp_tools: toolSelector.readTools(),
          max_privacy_level: Number(privSel.value),
          can_write: perm.can_write,
          redirect_uris: [],
          issue_service_token: true,
          service_token_ttl_days: Number(ttlSel.value),
        }),
      });
      await refreshAuthData();
      const schRes = await readSchemas().catch(() => null);
      if (schRes && Array.isArray(schRes.domains)) {
        knownDomains = schRes.domains;
        renderCollectionsSidebar();
      }
      if (res.api_token) {
        showToken(res.app, res.api_token, res.token_expires_at);
      } else {
        closeDialog();
        showToast("已创建 MCP 客户端「" + res.app.name + "」");
      }
    });
  });

  showDialog("新增 AI / MCP 客户端", [form], [cancelBtn, submitBtn]);
  idIn.focus();
}

function inspectMcpClient(initialClient) {
  let cli = initialClient;
  let activeTab = "permissions";
  const tabsBar = el("div", "", "pb-tabs");
  const bodyHost = el("div", "", "drawer-tab-body");
  const tabSpecs = [
    ["permissions", "权限与空间"],
    ["connect", "接入配置"],
    ["tokens", "限时令牌"],
  ];

  function updateFooter() {
    const footer = [];
    if (activeTab === "permissions" && !cli.revoked_at) {
      footer.push(btn("撤销客户端", "btn btn-danger-outline m-r-auto", () => confirmRevokeMcpClient(cli)));
      footer.push(btn("关闭", "btn btn-transparent", closeDialog));
      const saveBtn = el("button", "保存权限", "btn btn-expanded");
      saveBtn.type = "submit";
      saveBtn.setAttribute("form", "edit-mcp-perm-form");
      footer.push(saveBtn);
    } else {
      if (!cli.revoked_at) {
        footer.push(btn("撤销客户端", "btn btn-danger-outline m-r-auto", () => confirmRevokeMcpClient(cli)));
      }
      footer.push(btn("关闭", "btn btn-transparent", closeDialog));
    }
    $("dialog-footer").replaceChildren(...footer);
    $("dialog-footer").hidden = false;
  }

  function renderTab() {
    for (const node of tabsBar.querySelectorAll(".pb-tab")) {
      node.classList.toggle("active", node.dataset.tab === activeTab);
    }
    updateFooter();

    if (activeTab === "permissions") {
      const form = el("form", "", "pb-form");
      form.id = "edit-mcp-perm-form";

      const writeSpaceWrap = el("div", "", "inline-action-btns");
      const openSpaceBtn = el("button", cli.app_id, "domain-chip-btn");
      openSpaceBtn.type = "button";
      openSpaceBtn.addEventListener("click", () => {
        closeDialog();
        openRecords(cli.app_id);
      });
      writeSpaceWrap.append(
        openSpaceBtn,
        el("span", cli.can_write ? "独立写入空间（点击查看）" : "开启写入后独立落入此空间", "help-block"),
      );

      const metaRows = [
        ["客户端 ID", createIdPill(cli.app_id, "复制客户端 ID")],
        ["独立写入空间", writeSpaceWrap],
        ["状态", cli.revoked_at ? el("span", "已撤销", "label label-danger") : el("span", "已启用", "label label-success")],
        ["创建时间", formatFullDate(cli.created_at)],
      ];
      if (cli.revoked_at) metaRows.push(["撤销时间", formatFullDate(cli.revoked_at)]);

      const nameField = el("div", "", "form-field required");
      nameField.append(el("label", "显示名称"));
      const nameIn = el("input");
      nameIn.required = true;
      nameIn.maxLength = 120;
      nameIn.value = cli.name || cli.app_id;
      nameIn.disabled = Boolean(cli.revoked_at);
      nameField.append(nameIn);

      const privField = el("div", "", "form-field");
      privField.append(el("label", "隐私脱敏下限"));
      const privWrap = el("div", "", "select-wrap");
      const privSel = el("select");
      privSel.disabled = Boolean(cli.revoked_at);
      for (const [val, txt] of [
        ["1", "L1 · 受控共享（屏蔽 L0 并脱敏敏感键）"],
        ["2", "L2 · 仅聚合数值（最严格）"],
        ["0", "L0 · 全部级别（含本地原文）"],
      ]) {
        const opt = new Option(txt, val);
        if (Number(val) === Number(cli.max_privacy_level)) opt.selected = true;
        privSel.append(opt);
      }
      privWrap.append(privSel, buildSelectChevron());
      privField.append(privWrap);

      let permMatrix;
      let toolSelector;
      function syncAll() {
        if (permMatrix) permMatrix.sync();
        if (toolSelector) toolSelector.sync();
      }

      permMatrix = buildMcpPermissionMatrix({
        initialAllowed: cli.allowed_domains,
        initialWritable: cli.writable_domains ?? [],
        initialWritableTables: cli.writable_tables ?? null,
        initialCanWrite: Boolean(cli.can_write),
        getPrivacyLevel: () => Number(privSel.value),
        getClientId: () => cli.app_id,
        onChange: syncAll,
        disabled: Boolean(cli.revoked_at),
      });
      toolSelector = buildToolExposureSelector(cli.allowed_mcp_tools ?? null, {
        getDomains: () => permMatrix.readState().allowed_domains,
        getCanWrite: () => permMatrix.readState().can_write,
        getClientId: () => cli.app_id,
        disabled: Boolean(cli.revoked_at),
      });
      privSel.addEventListener("change", syncAll);

      const err = el("p", "", "form-error");
      err.setAttribute("role", "alert");

      form.append(buildDetailsGrid(metaRows), nameField, privField, permMatrix.node, toolSelector.node, err);
      form.addEventListener("submit", (e) => {
        e.preventDefault();
        if (cli.revoked_at) return;
        const saveBtn = $("dialog-footer").querySelector("[type=submit]");
        dialogAction(saveBtn, err, async () => {
          const perm = permMatrix.readState();
          if (Array.isArray(perm.allowed_domains) && !perm.allowed_domains.length && !perm.can_write) {
            throw new Error("请至少为一个 App 分配权限，或开启「全部空间默认只读」/「允许写入自身独立记忆空间」。");
          }
          const res = await api("apps/" + encodeURIComponent(cli.app_id), {
            method: "PATCH",
            body: JSON.stringify({
              name: nameIn.value.trim(),
              allowed_domains: perm.allowed_domains,
              writable_domains: perm.writable_domains,
              writable_tables: perm.writable_tables,
              allowed_mcp_tools: toolSelector.readTools(),
              max_privacy_level: Number(privSel.value),
              can_write: perm.can_write,
            }),
          });
          cli = { ...cli, ...res.app };
          $("dialog-title").textContent = "MCP · " + (cli.name || cli.app_id);
          showToast("已更新「" + cli.name + "」的 MCP 访问权限，下一次调用立即生效");
          await refreshAuthData();
          const schRes = await readSchemas().catch(() => null);
          if (schRes && Array.isArray(schRes.domains)) {
            knownDomains = schRes.domains;
            renderCollectionsSidebar();
          }
        });
      });

      bodyHost.replaceChildren(form);
    } else if (activeTab === "connect") {
      const httpCfg = buildMcpHttpConfig(cli.app_id);
      const stdioCfg = buildMcpStdioConfig(cli.app_id);

      const httpSec = el("div", "", "drawer-section");
      const httpHead = el("div", "", "history-card-head");
      httpHead.append(
        el("div", "Streamable HTTP 接入（Cursor / Claude Code / Antigravity）", "drawer-section-title"),
        btn("复制 HTTP 配置", "btn btn-sm btn-outline", async () => {
          await navigator.clipboard.writeText(httpCfg);
          showToast("已复制 MCP Streamable HTTP 配置");
        }),
      );
      httpSec.append(httpHead, el("pre", httpCfg, "code-block"));

      const stdioSec = el("div", "", "drawer-section");
      const stdioHead = el("div", "", "history-card-head");
      stdioHead.append(
        el("div", "Stdio 透明桥接接入（Claude Desktop 等纯 Stdio 客户端）", "drawer-section-title"),
        btn("复制 Stdio 配置", "btn btn-sm btn-outline", async () => {
          await navigator.clipboard.writeText(stdioCfg);
          showToast("已复制 MCP Stdio 桥接配置");
        }),
      );
      stdioSec.append(stdioHead, el("pre", stdioCfg, "code-block"));

      const nodes = [
        el("div", "修改空间或读写权限后无需更换配置，权限在下一次 MCP 工具调用时自动生效；吊销令牌后立即失效。", "alert"),
        httpSec,
        stdioSec,
      ];
      if (!cli.revoked_at) {
        const goTok = el("div", "", "accordion-actions");
        goTok.append(
          btn("前往签发或吊销限时令牌 →", "btn btn-sm", () => {
            activeTab = "tokens";
            renderTab();
          }),
        );
        nodes.push(goTok);
      }
      bodyHost.replaceChildren(...nodes);
    } else if (activeTab === "tokens") {
      bodyHost.replaceChildren(el("p", "正在加载限时服务令牌...", "help-block"));
      api("apps/" + encodeURIComponent(cli.app_id) + "/tokens")
        .then((res) => {
          if (activeTab !== "tokens") return;
          const nodes = [];
          if (!cli.revoked_at) {
            const mintForm = el("form", "", "pb-form");
            const row = el("div", "", "form-row");
            const lblF = el("div", "", "form-field required");
            lblF.append(el("label", "设备 / 客户端备注"));
            const lblIn = el("input");
            lblIn.required = true;
            lblIn.placeholder = "例如：主力 MacBook Cursor / 公司电脑";
            lblF.append(lblIn);

            const ttlF = el("div", "", "form-field");
            ttlF.append(el("label", "有效天数（强制过期）"));
            const ttlWrap = el("div", "", "select-wrap");
            const ttlSel = el("select");
            for (const [d, text] of [[7, "7 天"], [30, "30 天（默认）"], [90, "90 天"], [180, "180 天"]]) {
              const opt = new Option(text, String(d));
              if (d === 30) opt.selected = true;
              ttlSel.append(opt);
            }
            ttlWrap.append(ttlSel, buildSelectChevron());
            ttlF.append(ttlWrap);

            row.append(lblF, ttlF);
            const mintErr = el("p", "", "form-error");
            const mintBtn = el("button", "+ 签发新 MCP 限时令牌", "btn btn-sm");
            mintBtn.type = "submit";
            mintForm.append(row, mintErr, mintBtn);
            mintForm.addEventListener("submit", (e) => {
              e.preventDefault();
              dialogAction(mintBtn, mintErr, async () => {
                const created = await api("apps/" + encodeURIComponent(cli.app_id) + "/tokens", {
                  method: "POST",
                  body: JSON.stringify({
                    label: lblIn.value.trim(),
                    expires_in_days: Number(ttlSel.value),
                  }),
                });
                await refreshAuthData();
                showToken(cli, created.api_token, created.token.expires_at);
              });
            });
            nodes.push(mintForm);
          }

          if (!res.tokens.length) {
            nodes.push(el("p", "当前没有已签发的 MCP 限时令牌。", "help-block"));
          } else {
            const list = el("div", "", "history-list");
            for (const tok of res.tokens) {
              const card = el("div", "", "history-card");
              const head = el("div", "", "history-card-head");
              const statusPill = tok.revoked_at
                ? el("span", "已撤销", "label label-danger")
                : new Date(tok.expires_at) <= new Date()
                  ? el("span", "已过期", "label label-warning")
                  : el("span", "有效", "label label-success");
              head.append(el("strong", tok.label), statusPill);
              const meta = el(
                "p",
                "过期时间: " + formatFullDate(tok.expires_at) + " · 最近使用: " + formatFullDate(tok.last_used_at),
                "help-block",
              );
              card.append(head, meta);
              if (!tok.revoked_at) {
                card.append(
                  btn("吊销该令牌", "btn btn-sm btn-danger-outline", async () => {
                    await api("apps/" + encodeURIComponent(cli.app_id) + "/tokens/" + encodeURIComponent(tok.token_id), {
                      method: "DELETE",
                    });
                    showToast("已吊销 MCP 令牌 " + tok.label);
                    await refreshAuthData();
                    renderTab();
                  }),
                );
              }
              list.append(card);
            }
            nodes.push(list);
          }
          bodyHost.replaceChildren(...nodes);
        })
        .catch((err) => {
          if (activeTab === "tokens") bodyHost.replaceChildren(el("p", err.message, "form-error"));
        });
    }
  }

  for (const [key, label] of tabSpecs) {
    const tabBtn = el("button", label, "pb-tab");
    tabBtn.type = "button";
    tabBtn.dataset.tab = key;
    tabBtn.addEventListener("click", () => {
      activeTab = key;
      renderTab();
    });
    tabsBar.append(tabBtn);
  }
  showDialog("MCP · " + (cli.name || cli.app_id), [tabsBar, bodyHost], []);
  renderTab();
}

function confirmRevokeMcpClient(cli) {
  const err = el("p", "", "form-error");
  err.setAttribute("role", "alert");
  const warn = el(
    "div",
    "确定要撤销 MCP 客户端「" + (cli.name || cli.app_id) + "」吗？它的全部限时令牌与会话将立即失效，但 Vault 内的个人数据完全保留不受影响。",
    "alert danger",
  );
  const cancel = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) inspectMcpClient(cli); });
  const okBtn = btn("确认撤销", "btn btn-danger", () => dialogAction(okBtn, err, async () => {
    await api("apps/" + encodeURIComponent(cli.app_id), { method: "DELETE" });
    closeDialog();
    showToast("已撤销 MCP 客户端「" + (cli.name || cli.app_id) + "」");
    await refreshAuthData();
  }));
  showDialog("撤销 MCP 客户端", [warn, err], [cancel, okBtn]);
  cancel.focus();
}

function buildAccordionItem(iconName, title, badgeText, badgeClass, bodyNodes, openByDefault = false) {
  const details = el("details", "", "accordion");
  if (openByDefault) details.open = true;
  const summary = el("summary");
  const icon = svgIcon(iconName, 17);
  icon.classList.add("accordion-icon");
  const chev = svgIcon("chevronDown", 16);
  chev.classList.add("accordion-chevron");
  summary.append(
    icon,
    el("span", title, "accordion-title"),
    el("span", badgeText, "label " + badgeClass),
    chev,
  );
  const body = el("div", "", "accordion-body");
  body.append(...bodyNodes);
  details.append(summary, body);
  return details;
}

function renderAuthOverview(host) {
  const owner = session.owner || {};
  const activeOAuth = authCache.oauthSessions.filter((s) => !s.revoked_at).length;
  const isHttps = Boolean(publicAuthState?.https);

  const wrapper = el("div", "", "settings-wrapper");

  // Top Row: 3 PocketBase v0.43 Filled Grey Summary Tiles (matches Application name / URL / Accent row)
  const topRow = el("div", "", "form-row-3");
  const tiles = [
    ["管理员账号", owner.username || "—", null],
    ["Passkeys (FIDO2)", String(authCache.passkeys.length) + " 个", authCache.passkeys.length > 0 ? ["已绑定", "label-success"] : ["未绑定", "label-muted"]],
    ["活跃会话 / 恢复码", (authCache.browserSessions.length + activeOAuth) + " 会话 · " + (owner.unused_recovery_codes ?? 0) + " 恢复码", null],
  ];
  for (const [label, value, badge] of tiles) {
    const tile = el("div", "", "form-field readonly-tile");
    const valRow = el("div", "", "readonly-tile-value");
    valRow.append(el("span", value));
    if (badge) valRow.append(el("span", badge[0], "label " + badge[1]));
    tile.append(el("div", label, "readonly-tile-label"), valRow);
    topRow.append(tile);
  }

  // Official PocketBase v0.43 Stacked Accordions
  const accordions = el("div", "", "accordions");

  // 1. Passkey-Only Policy
  const polSwitch = el("div", "", "form-switch");
  const polCb = el("input");
  polCb.type = "checkbox";
  polCb.id = "passkey-only-switch";
  polCb.checked = Boolean(owner.password_login_disabled);
  polCb.disabled = !owner.password_login_disabled && authCache.passkeys.length === 0;
  const polLbl = el("label", authCache.passkeys.length === 0
    ? "请先绑定至少 1 个 Passkey 后即可开启「仅 Passkey 登录」模式"
    : "禁用主密码登录（保留 80-bit 一次性恢复码作设备丢失兜底）");
  polLbl.htmlFor = "passkey-only-switch";
  polSwitch.append(polCb, polLbl);
  const polErr = el("p", "", "form-error");
  polCb.addEventListener("change", async () => {
    polErr.textContent = "";
    polCb.disabled = true;
    try {
      await api("auth/policy", {
        method: "PUT",
        body: JSON.stringify({ password_login_disabled: polCb.checked }),
      });
      showToast(polCb.checked ? "已开启「仅 Passkey 登录」模式" : "已恢复主密码登录");
      await refreshAuthData();
    } catch (err) {
      polCb.checked = !polCb.checked;
      showError(polErr, err);
    } finally {
      polCb.disabled = false;
    }
  });
  accordions.append(
    buildAccordionItem(
      "key",
      "仅允许 Passkey 登录（关闭主密码登录）",
      owner.password_login_disabled ? "Enabled" : "Disabled",
      owner.password_login_disabled ? "label-success" : "label-muted",
      [
        el("p", "开启后隐藏并禁用主密码登录接口，仅允许已绑定的 Passkey（FIDO2）及 80-bit 应急恢复码登录。", "help-block"),
        polSwitch,
        polErr,
      ],
    ),
  );

  // 2. TOTP 2FA
  const totpActions = el("div", "", "accordion-actions");
  if (owner.totp_enabled) {
    totpActions.append(btn("关闭 TOTP", "btn btn-sm btn-danger-outline", openDisableTotpDialog));
  } else {
    totpActions.append(btn("配置并开启 TOTP", "btn btn-sm", openSetupTotpDialog));
  }
  accordions.append(
    buildAccordionItem(
      "shield",
      "TOTP 动态验证码（RFC 6238）",
      owner.totp_enabled ? "Enabled" : "Disabled",
      owner.totp_enabled ? "label-success" : "label-muted",
      [
        el(
          "p",
          owner.totp_enabled
            ? "当前每次使用主密码登录均需要 6 位 TOTP 动态码或一次性恢复码（支持 1Password / Apple 密码 / Google Authenticator，内置防重放）。"
            : "开启后即使主密码泄露，攻击者也无法登录管理台或批准 OAuth 2.1 授权。",
          "help-block",
        ),
        totpActions,
      ],
    ),
  );

  // 3. Recovery Codes
  const recActions = el("div", "", "accordion-actions");
  recActions.append(btn("重新生成 8 个恢复码", "btn btn-sm btn-outline", openRegenerateRecoveryDialog));
  accordions.append(
    buildAccordionItem(
      "layers",
      "一次性应急恢复码（80-bit）",
      "剩余 " + (owner.unused_recovery_codes ?? 0) + " 个",
      (owner.unused_recovery_codes ?? 0) > 2 ? "label-success" : "label-warning",
      [
        el("p", "80-bit 高熵单次有效恢复码，丢失验证器或硬件设备时用于应急恢复。重新生成会立即作废旧恢复码。", "help-block"),
        recActions,
      ],
    ),
  );

  // 4. Change Argon2id Password
  const pwForm = el("form", "", "pb-form");
  const curF = el("div", "", "form-field required");
  curF.append(el("label", "当前主密码"));
  const curIn = el("input");
  curIn.type = "password";
  curIn.required = true;
  curIn.autocomplete = "current-password";
  curF.append(curIn);

  const row = el("div", "", "form-row");
  const newF = el("div", "", "form-field required");
  newF.append(el("label", "新密码（至少 12 位）"));
  const newIn = el("input");
  newIn.type = "password";
  newIn.required = true;
  newIn.minLength = 12;
  newIn.autocomplete = "new-password";
  newF.append(newIn);

  const cfF = el("div", "", "form-field required");
  cfF.append(el("label", "确认新密码"));
  const cfIn = el("input");
  cfIn.type = "password";
  cfIn.required = true;
  cfIn.minLength = 12;
  cfIn.autocomplete = "new-password";
  cfF.append(cfIn);
  row.append(newF, cfF);

  const pwErr = el("p", "", "form-error");
  const pwActions = el("div", "", "accordion-actions");
  const pwSubmit = el("button", "更新主密码", "btn btn-sm");
  pwSubmit.type = "submit";
  pwActions.append(pwSubmit);

  pwForm.append(curF, row, pwErr, pwActions);
  pwForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    pwErr.textContent = "";
    if (newIn.value !== cfIn.value) {
      pwErr.textContent = "两次输入的新密码不一致。";
      return;
    }
    pwSubmit.disabled = true;
    try {
      await api("auth/password", {
        method: "POST",
        body: JSON.stringify({ current_password: curIn.value, new_password: newIn.value }),
      });
      pwForm.reset();
      showToast("主密码已更新，其余设备会话已自动失效");
      await refreshAuthData();
    } catch (err) {
      showError(pwErr, err);
    } finally {
      pwSubmit.disabled = false;
    }
  });
  accordions.append(
    buildAccordionItem(
      "lock",
      "修改主密码（Argon2id）",
      "Argon2id",
      "label-info",
      [
        el("p", "采用 OWASP 推荐参数（64 MiB / 3 轮 / 4 通道）哈希存储，改密后自动吊销其余设备会话。", "help-block"),
        pwForm,
      ],
    ),
  );

  // 5. HTTPS & Remote Access
  const netRows = [
    ["当前 Origin", el("code", publicAuthState?.origin || window.location.origin)],
    ["WebAuthn RP ID", el("code", publicAuthState?.rp_id || window.location.hostname)],
    ["反代头信任", el("span", publicAuthState?.trust_proxy_headers ? "已开启 (CONTINUUM_TRUST_PROXY_HEADERS=1)" : "关闭（直连本机）", "label label-muted")],
  ];
  const tsCmd = "tailscale serve --bg " + (window.location.port || "8765");
  const tsBox = el("div", "", "totp-secret-box");
  tsBox.append(
    el("code", tsCmd),
    btn("复制 Tailscale 命令", "btn btn-sm btn-outline", async () => {
      await navigator.clipboard.writeText(tsCmd);
      showToast("已复制 Tailscale Serve 命令");
    }),
  );
  accordions.append(
    buildAccordionItem(
      "globe",
      "多端远程访问与 HTTPS 反代",
      isHttps ? "HTTPS" : "Local HTTP",
      isHttps ? "label-success" : "label-muted",
      [
        el("p", "跨设备使用 Passkey 与 DPoP 需要 HTTPS 域名，推荐使用 Tailscale Serve（零公网端口暴露）或 Caddy 自动证书。", "help-block"),
        buildDetailsGrid(netRows),
        tsBox,
      ],
    ),
  );

  wrapper.append(topRow, accordions);
  host.replaceChildren(wrapper);
}

function renderPasskeysTab(host) {
  const wrapper = el("div", "", "settings-wrapper wide");
  if (window.location.hostname === "127.0.0.1") {
    const localConsole = new URL("/", window.location.href);
    localConsole.protocol = "http:";
    localConsole.hostname = "localhost";
    wrapper.append(
      el(
        "div",
        "提示：浏览器 WebAuthn 规范要求使用域名或 localhost（禁止 IP 地址作为 rpId）。如需在本地注册 Windows Hello / Touch ID，请访问 " + localConsole.href + "。",
        "alert",
      ),
    );
  }

  const block = el("section", "", "table-card-block");
  const head = el("div", "", "table-card-head");
  const headTitle = el("div");
  headTitle.append(
    el("div", "已绑定的 Passkeys / FIDO2 安全密钥", "table-card-title"),
    el("div", "私钥永不离开硬件安全芯片（TPM / Secure Enclave / YubiKey），支持 ES256 / Ed25519 / RS256 与克隆计数检测。", "table-card-desc"),
  );
  head.append(headTitle, el("span", authCache.passkeys.length + " 个凭证", "label label-id"));
  block.append(head);

  if (!authCache.passkeys.length) {
    const empty = el("div", "", "placeholder-section");
    empty.append(svgIcon("key", 34), el("p", "尚未绑定 Passkey。点击右上角「+ 绑定新 Passkey」启用最高安全等级的抗钓鱼无密码登录。"));
    block.append(empty);
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["凭证名称", "算法", "签名计数", "绑定时间", "最近使用", "操作"]) {
      htr.append(el("th", col));
    }
    thead.append(htr);
    const tbody = el("tbody");
    for (const pk of authCache.passkeys) {
      const tr = el("tr", "", "no-click");
      const nameTd = el("td", pk.label, "cell-primary");
      const algTd = el("td", "", "min-width");
      algTd.append(el("span", pk.algorithm, "label label-id"));
      const cntTd = el("td", String(pk.sign_count), "mono min-width");
      const actTd = el("td", "", "min-width");
      actTd.append(btn("删除", "btn btn-sm btn-danger-outline", async () => {
        await api("auth/passkeys/" + encodeURIComponent(pk.credential_id), { method: "DELETE" });
        showToast("已删除 Passkey「" + pk.label + "」");
        await refreshAuthData();
      }));
      tr.append(nameTd, algTd, cntTd, createDateCell(pk.created_at), createDateCell(pk.last_used_at), actTd);
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    block.append(scroll);
  }
  wrapper.append(block);
  host.replaceChildren(wrapper);
}

function renderSessionsTab(host) {
  const wrapper = el("div", "", "settings-wrapper wide");
  // 1. Browser Cookie sessions
  const bBlock = el("section", "", "table-card-block");
  const bHead = el("div", "", "table-card-head");
  const bTitle = el("div");
  bTitle.append(
    el("div", "管理台浏览器会话（HttpOnly Cookie）", "table-card-title"),
    el("div", "同源 Cookie 仅由服务端校验，配合 X-Continuum-CSRF 与 Origin/Sec-Fetch-Site 三重防护。", "table-card-desc"),
  );
  bHead.append(bTitle, el("span", authCache.browserSessions.length + " 个活跃", "label label-info"));
  bBlock.append(bHead);

  if (!authCache.browserSessions.length) {
    bBlock.append(el("div", "当前没有活跃浏览器会话。", "placeholder-section"));
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["会话 ID", "认证方式", "来源 IP", "设备信息", "最近活跃", "操作"]) htr.append(el("th", col));
    thead.append(htr);
    const tbody = el("tbody");
    for (const s of authCache.browserSessions) {
      const tr = el("tr", "", "no-click");
      const idTd = el("td", "", "col-id");
      const wrap = el("span", "", "inline-action-btns");
      wrap.append(el("span", s.session_id.slice(0, 14), "label label-id"));
      if (s.is_current) wrap.append(el("span", "当前设备", "label label-success"));
      idTd.append(wrap);

      const mTd = el("td", "", "min-width");
      const mCls = s.auth_method === "passkey" ? "label-success" : s.auth_method.includes("totp") ? "label-info" : "label-muted";
      mTd.append(el("span", s.auth_method, "label " + mCls));

      const ipTd = el("td", s.ip_address || "—", "mono min-width");
      const uaTd = el("td", s.user_agent || "—");
      const actTd = el("td", "", "min-width");
      actTd.append(btn(s.is_current ? "退出当前" : "踢下线", "btn btn-sm btn-danger-outline", async () => {
        if (s.is_current) {
          await performLogout();
        } else {
          await api("auth/sessions/" + encodeURIComponent(s.session_id), { method: "DELETE" });
          showToast("已吊销设备会话");
          await refreshAuthData();
        }
      }));
      tr.append(idTd, mTd, ipTd, uaTd, createDateCell(s.last_seen_at), actTd);
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    bBlock.append(scroll);
  }

  // 2. OAuth 2.1 / DPoP App Device Sessions (Families)
  const oBlock = el("section", "", "table-card-block");
  const oHead = el("div", "", "table-card-head");
  const oTitle = el("div");
  oTitle.append(
    el("div", "OAuth 2.1 / DPoP 应用设备会话家族", "table-card-title"),
    el("div", "短命 Access Token（15 分钟）+ Refresh Token 强制轮换；检测到旧令牌重放会自动整链熔断吊销。", "table-card-desc"),
  );
  const activeCount = authCache.oauthSessions.filter((f) => !f.revoked_at).length;
  oHead.append(oTitle, el("span", activeCount + " 个活跃", "label label-success"));
  oBlock.append(oHead);

  if (!authCache.oauthSessions.length) {
    oBlock.append(el("div", "暂无通过 OAuth 2.1 授权的应用会话。", "placeholder-section"));
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["应用", "设备密钥绑定 (DPoP)", "状态", "最近刷新", "操作"]) htr.append(el("th", col));
    thead.append(htr);
    const tbody = el("tbody");
    for (const fam of authCache.oauthSessions) {
      const tr = el("tr", "", "no-click");
      const appTd = el("td", "", "min-width");
      appTd.append(el("span", fam.app_id, "label label-id"));

      const dpopTd = el("td");
      if (fam.dpop_jkt) {
        dpopTd.append(el("span", "DPoP · " + fam.dpop_jkt.slice(0, 12) + "…", "label label-success"));
      } else {
        dpopTd.append(el("span", "Bearer (无 DPoP)", "label label-warning"));
      }

      const stTd = el("td", "", "min-width");
      if (fam.revoked_at) {
        const reason = fam.revoke_reason === "refresh_reuse_detected"
          ? "重放熔断"
          : fam.revoke_reason === "auth_code_replay"
            ? "授权码重放熔断"
            : "已吊销";
        stTd.append(el("span", reason, "label label-danger"));
      } else {
        stTd.append(el("span", "活跃", "label label-success"));
      }

      const actTd = el("td", "", "min-width");
      if (!fam.revoked_at) {
        actTd.append(btn("吊销", "btn btn-sm btn-danger-outline", async () => {
          await api("auth/oauth-sessions/" + encodeURIComponent(fam.family_id), { method: "DELETE" });
          showToast("已吊销应用会话家族");
          await refreshAuthData();
        }));
      } else {
        actTd.append(el("span", "—", "cell-muted"));
      }

      tr.append(appTd, dpopTd, stTd, createDateCell(fam.last_used_at), actTd);
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    oBlock.append(scroll);
  }

  wrapper.append(bBlock, oBlock);
  host.replaceChildren(wrapper);
}

function renderAuthEventsTab(host) {
  const wrapper = el("div", "", "settings-wrapper wide");
  const block = el("section", "", "table-card-block");
  const head = el("div", "", "table-card-head");
  const title = el("div");
  title.append(
    el("div", "安全认证审计日志", "table-card-title"),
    el("div", "完整记录登录、Passkey 绑定、OAuth 授权、令牌轮换以及重放/克隆/爆破告警。", "table-card-desc"),
  );
  head.append(title, el("span", "最近 " + authCache.events.length + " 条", "label label-id"));
  block.append(head);

  if (!authCache.events.length) {
    block.append(el("div", "暂无安全审计事件。", "placeholder-section"));
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["事件类型", "主体", "关联应用", "来源 IP", "详情", "时间"]) htr.append(el("th", col));
    thead.append(htr);
    const tbody = el("tbody");
    for (const ev of authCache.events) {
      const tr = el("tr", "", "no-click");
      const typeTd = el("td", "", "min-width");
      const isDanger = ev.event_type.includes("alert")
        || ev.event_type.includes("failed")
        || ev.event_type.includes("locked")
        || ev.event_type.includes("denied");
      const isInfo = ev.event_type.startsWith("mcp_") || ev.event_type === "client_permissions_updated";
      const isSuccess = ev.event_type.includes("passkey") || ev.event_type.includes("authorized") || ev.event_type === "owner_setup";
      const badgeCls = isDanger ? "label-danger" : isInfo ? "label-info" : isSuccess ? "label-success" : "label-muted";
      typeTd.append(el("span", ev.event_type, "label " + badgeCls));

      const actorTd = el("td", ev.actor, "mono min-width");
      const appTd = el("td", "", "min-width");
      if (ev.app_id) appTd.append(el("span", ev.app_id, "label label-id"));
      else appTd.append(el("span", "—", "cell-muted"));

      const ipTd = el("td", ev.ip_address || "—", "mono min-width");
      const detStr = ev.detail && Object.keys(ev.detail).length ? jsonText(ev.detail) : "—";
      const detTd = el("td", detStr, "mono");

      tr.append(typeTd, actorTd, appTd, ipTd, detTd, createDateCell(ev.created_at));
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    block.append(scroll);
  }

  // Card 2: MCP & Data Access Audit Trail (with privacy floor & redaction counts)
  const auditBlock = el("section", "", "table-card-block");
  const auditHead = el("div", "", "table-card-head");
  const auditTitle = el("div");
  auditTitle.append(
    el("div", "MCP / 数据访问与脱敏审计", "table-card-title"),
    el("div", "追踪每次 AI Agent（MCP）及应用读取的记录数、隐私下限以及被拦截/脱敏字段计数。", "table-card-desc"),
  );
  auditHead.append(auditTitle, el("span", "最近 " + authCache.mcpAudit.length + " 条", "label label-id"));
  auditBlock.append(auditHead);

  if (!authCache.mcpAudit.length) {
    auditBlock.append(el("div", "暂无数据访问或 MCP 调用审计记录。", "placeholder-section"));
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["调用方", "工具 / 操作", "Vault 版本", "隐私下限", "返回条数", "脱敏 / 拦截", "时间"]) {
      htr.append(el("th", col));
    }
    thead.append(htr);
    const tbody = el("tbody");
    for (const log of authCache.mcpAudit) {
      const tr = el("tr", "", "no-click");
      const callerTd = el("td", "", "min-width");
      const isMcp = String(log.caller || "").startsWith("mcp:");
      callerTd.append(el("span", log.caller, "label " + (isMcp ? "label-info" : "label-id")));

      const toolTd = el("td", "", "min-width");
      const isDenied = String(log.tool_name || "").startsWith("denied:");
      toolTd.append(el("span", log.tool_name, "label " + (isDenied ? "label-danger" : "label-muted")));

      const verTd = el("td", "v" + log.archive_version, "mono min-width");
      const privTd = el("td", "", "min-width");
      privTd.append(el("span", "L" + log.max_privacy_level, "label label-id"));

      const retCount = Array.isArray(log.returned_ids) ? log.returned_ids.length : 0;
      const retTd = el("td", String(retCount), "mono min-width");

      const redTd = el("td", "", "min-width");
      const redCount = Number(log.redacted_count || 0);
      if (redCount > 0) {
        redTd.append(el("span", String(redCount) + " 项已脱敏/拦截", "label " + (isDenied ? "label-danger" : "label-warning")));
      } else {
        redTd.append(el("span", "0", "cell-muted mono"));
      }

      tr.append(callerTd, toolTd, verTd, privTd, retTd, redTd, createDateCell(log.created_at || log.timestamp));
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    auditBlock.append(scroll);
  }

  wrapper.append(block, auditBlock);
  host.replaceChildren(wrapper);
}

function formatBytes(bytes) {
  if (bytes == null) return "—";
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function renderBackupsTab(host) {
  const wrapper = el("div", "", "settings-wrapper wide");
  const block = el("section", "", "table-card-block");
  const head = el("div", "", "table-card-head");
  const title = el("div");
  title.append(
    el("div", "原子快照备份（Vault + Auth DB + 应用与表结构）", "table-card-title"),
    el("div", "使用 SQLite 在线备份 API 生成事务一致 ZIP 快照，内含全文件 SHA-256 校验清单，恢复前严格防篡改与防目录穿越。", "table-card-desc"),
  );
  head.append(title, el("span", authCache.backups.length + " 份快照", "label label-id"));
  block.append(head);

  if (!authCache.backups.length) {
    const empty = el("div", "", "placeholder-section");
    empty.append(svgIcon("layers", 34), el("p", "暂无备份快照。点击右上角「+ 立即创建备份」生成首个带 SHA-256 清单的完整快照。"));
    block.append(empty);
  } else {
    const scroll = el("div", "", "table-card-scroll");
    const tbl = el("table", "", "pb-table");
    const thead = el("thead");
    const htr = el("tr");
    for (const col of ["备份文件名", "Vault 版本", "文件数", "体积", "创建时间", "操作"]) htr.append(el("th", col));
    thead.append(htr);
    const tbody = el("tbody");
    for (const b of authCache.backups) {
      const tr = el("tr", "", "no-click");
      const nameTd = el("td", "", "col-id col-backup-name");
      const namePill = el("span", b.name, "label label-id");
      namePill.title = b.name;
      nameTd.append(namePill);
      const verTd = el("td", b.active_version != null ? "v" + b.active_version : "—", "mono min-width");
      const cntTd = el("td", b.file_count != null ? String(b.file_count) : "—", "mono min-width");
      const sizeTd = el("td", formatBytes(b.size_bytes), "mono min-width");

      const actTd = el("td", "", "min-width");
      const acts = el("div", "", "inline-action-btns");
      acts.append(
        btn("校验", "btn btn-sm btn-secondary", async () => {
          try {
            const res = await api("backups/" + encodeURIComponent(b.name) + "/verify", { method: "POST" });
            showToast("SHA-256 校验通过：" + res.file_count + " 个文件完整无损 (v" + res.active_version + ")");
          } catch (err) {
            showError($("auth-error"), err);
          }
        }),
        (() => {
          const a = el("a", "下载", "btn btn-sm btn-secondary");
          a.href = sdk.url("/v1/backups/" + encodeURIComponent(b.name));
          a.download = b.name;
          return a;
        })(),
        btn("恢复", "btn btn-sm btn-outline", () => confirmRestoreBackup(b.name)),
        btn("删除", "btn btn-sm btn-danger-outline", async () => {
          await api("backups/" + encodeURIComponent(b.name), { method: "DELETE" });
          showToast("已删除备份 " + b.name);
          await refreshAuthData();
        }),
      );
      actTd.append(acts);
      tr.append(nameTd, verTd, cntTd, sizeTd, createDateCell(b.created_at || b.modified_at), actTd);
      tbody.append(tr);
    }
    tbl.append(thead, tbody);
    scroll.append(tbl);
    block.append(scroll);
  }
  wrapper.append(block);
  host.replaceChildren(wrapper);
}

async function createBackupNow() {
  $("auth-error").textContent = "";
  try {
    const res = await api("backups", { method: "POST" });
    showToast("备份已创建：" + res.backup.name + "（" + formatBytes(res.backup.size_bytes) + "）");
    await refreshAuthData();
  } catch (err) {
    showError($("auth-error"), err);
  }
}

function confirmRestoreBackup(name) {
  const err = el("p", "", "form-error");
  const warn = el(
    "div",
    "确定要从备份「" + name + "」恢复整个 Vault、认证数据库与表结构吗？恢复前会自动执行全量 SHA-256 完整性校验，恢复后将覆盖当前数据。",
    "alert danger",
  );
  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const goBtn = btn("校验并恢复", "btn btn-danger", () => dialogAction(goBtn, err, async () => {
    const res = await api("backups/restore?name=" + encodeURIComponent(name), { method: "POST" });
    closeDialog();
    showToast("恢复成功！当前 Vault 版本 v" + res.active_version);
    await Promise.all([refreshApps(), refreshAuthData()]);
  }));
  showDialog("从快照恢复数据", [warn, err], [cancelBtn, goBtn]);
}

function openUploadRestoreDialog() {
  const form = el("form", "", "pb-form");
  form.id = "upload-restore-form";
  const warn = el("div", "上传此前导出的 Continuum 备份 ZIP 包，系统将先完成 SHA-256 完整性与防篡改校验，再原子替换并重建索引。", "alert");
  const field = el("div", "", "form-field required");
  field.append(el("label", "选择备份归档 (.zip)"));
  const fileIn = el("input");
  fileIn.type = "file";
  fileIn.accept = ".zip,application/zip";
  fileIn.required = true;
  field.append(fileIn);
  const err = el("p", "", "form-error");
  form.append(warn, field, err);

  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const submitBtn = el("button", "上传并恢复", "btn btn-danger");
  submitBtn.type = "submit";
  submitBtn.setAttribute("form", "upload-restore-form");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const [file] = fileIn.files;
    if (!file) return;
    dialogAction(submitBtn, err, async () => {
      const fd = new FormData();
      fd.append("file", file, file.name);
      const res = await api("backups/upload-restore", { method: "POST", body: fd });
      closeDialog();
      showToast("已从上传归档恢复（Vault v" + res.active_version + "）");
      await Promise.all([refreshApps(), refreshAuthData()]);
    });
  });
  showDialog("上传备份并恢复", [form], [cancelBtn, submitBtn]);
}

/* ---------------- Auth Management Drawers ---------------- */

function openAddPasskeyDialog() {
  const form = el("form", "", "pb-form");
  form.id = "add-passkey-form";
  const tip = el("div", "浏览器将唤起系统生物识别（Windows Hello / Touch ID / Face ID）或外置安全密钥（YubiKey）。", "alert");
  const field = el("div", "", "form-field required");
  field.append(el("label", "设备 / 密钥名称"));
  const input = el("input");
  input.required = true;
  input.maxLength = 80;
  input.placeholder = "例如：MacBook Touch ID / Windows Hello / YubiKey 5C";
  field.append(input);
  const err = el("p", "", "form-error");
  err.setAttribute("role", "alert");
  form.append(tip, field, err);

  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const submitBtn = el("button", "开始绑定 Passkey", "btn btn-expanded");
  submitBtn.type = "submit";
  submitBtn.setAttribute("form", "add-passkey-form");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    dialogAction(submitBtn, err, async () => {
      if (!window.PublicKeyCredential) {
        throw new Error("当前浏览器不支持 WebAuthn / Passkey。");
      }
      const label = input.value.trim();
      const opts = await api("auth/passkeys/register/options", {
        method: "POST",
        body: JSON.stringify({ label }),
      });
      const pk = {
        ...opts.publicKey,
        challenge: b64urlToBytes(opts.publicKey.challenge),
        user: { ...opts.publicKey.user, id: b64urlToBytes(opts.publicKey.user.id) },
        excludeCredentials: (opts.publicKey.excludeCredentials || []).map((c) => ({
          ...c,
          id: b64urlToBytes(c.id),
        })),
      };
      const cred = await navigator.credentials.create({ publicKey: pk });
      if (!cred) throw new Error("已取消 Passkey 注册。");
      await api("auth/passkeys/register/verify", {
        method: "POST",
        body: JSON.stringify({
          challenge_id: opts.challenge_id,
          label,
          raw_id: bytesToB64url(cred.rawId),
          client_data_json: bytesToB64url(cred.response.clientDataJSON),
          attestation_object: bytesToB64url(cred.response.attestationObject),
          transports: cred.response.getTransports ? cred.response.getTransports() : [],
        }),
      });
      closeDialog();
      showToast("Passkey「" + label + "」绑定成功");
      await refreshAuthData();
    });
  });

  showDialog("绑定新 Passkey (WebAuthn)", [form], [cancelBtn, submitBtn]);
  input.focus();
}

async function openSetupTotpDialog() {
  try {
    const res = await api("auth/totp/setup", { method: "POST" });
    const form = el("form", "", "pb-form");
    form.id = "totp-setup-form";

    const info = el("div", "请将下方 Base32 密钥或 otpauth URI 添加至身份验证器（1Password / Google Authenticator / Apple 密码），然后输入 6 位动态验证码完成激活。", "alert");

    const secretBox = el("div", "", "totp-secret-box");
    const formatted = res.secret.replace(/(.{4})/g, "$1 ").trim();
    secretBox.append(
      el("span", formatted, "totp-secret-code"),
      btn("复制密钥", "btn btn-sm btn-outline", async () => {
        await navigator.clipboard.writeText(res.secret);
        showToast("TOTP 密钥已复制");
      }),
    );

    const uriField = el("div", "", "form-field");
    uriField.append(el("label", "otpauth:// 配置链接"));
    const uriIn = el("input", "", "mono");
    uriIn.value = res.provisioning_uri;
    uriIn.readOnly = true;
    uriField.append(uriIn);

    const codeField = el("div", "", "form-field required");
    codeField.append(el("label", "输入 6 位动态验证码以激活"));
    const codeIn = el("input", "", "mono");
    codeIn.required = true;
    codeIn.inputMode = "numeric";
    codeIn.maxLength = 8;
    codeIn.placeholder = "000000";
    codeField.append(codeIn);

    const err = el("p", "", "form-error");
    err.setAttribute("role", "alert");
    form.append(info, secretBox, uriField, codeField, err);

    const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
    const submitBtn = el("button", "验证并开启 TOTP", "btn btn-expanded");
    submitBtn.type = "submit";
    submitBtn.setAttribute("form", "totp-setup-form");

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      dialogAction(submitBtn, err, async () => {
        await api("auth/totp/verify", {
          method: "POST",
          body: JSON.stringify({ setup_id: res.setup_id, code: codeIn.value.trim() }),
        });
        closeDialog();
        showToast("TOTP 双因素认证已启用");
        await refreshAuthData();
      });
    });

    showDialog("启用 TOTP 双因素认证", [form], [cancelBtn, submitBtn]);
    codeIn.focus();
  } catch (error) {
    showError($("auth-error"), error);
  }
}

function openDisableTotpDialog() {
  const form = el("form", "", "pb-form");
  form.id = "totp-disable-form";
  const warn = el("div", "关闭 TOTP 后，仅凭主密码即可登录（强烈建议保持 TOTP 或 Passkey 开启）。请输入当前主密码确认。", "alert danger");
  const f = el("div", "", "form-field required");
  f.append(el("label", "当前主密码"));
  const pw = el("input");
  pw.type = "password";
  pw.required = true;
  f.append(pw);
  const err = el("p", "", "form-error");
  form.append(warn, f, err);

  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const submitBtn = el("button", "确认关闭 TOTP", "btn btn-danger");
  submitBtn.type = "submit";
  submitBtn.setAttribute("form", "totp-disable-form");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    dialogAction(submitBtn, err, async () => {
      await api("auth/totp/disable", {
        method: "POST",
        body: JSON.stringify({ current_password: pw.value }),
      });
      closeDialog();
      showToast("已关闭 TOTP 双因素认证");
      await refreshAuthData();
    });
  });

  showDialog("关闭 TOTP 双因素认证", [form], [cancelBtn, submitBtn]);
  pw.focus();
}

function openRegenerateRecoveryDialog() {
  const form = el("form", "", "pb-form");
  form.id = "regen-rc-form";
  const warn = el("div", "重新生成会立即作废所有旧恢复码。请输入当前主密码确认。", "alert");
  const f = el("div", "", "form-field required");
  f.append(el("label", "当前主密码"));
  const pw = el("input");
  pw.type = "password";
  pw.required = true;
  f.append(pw);
  const err = el("p", "", "form-error");
  form.append(warn, f, err);

  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const submitBtn = el("button", "生成新恢复码", "btn btn-expanded");
  submitBtn.type = "submit";
  submitBtn.setAttribute("form", "regen-rc-form");

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    dialogAction(submitBtn, err, async () => {
      const res = await api("auth/recovery-codes/regenerate", {
        method: "POST",
        body: JSON.stringify({ current_password: pw.value }),
      });
      await refreshAuthData();
      showRecoveryCodesDialog(res.recovery_codes, "新的 8 个一次性恢复码已生成");
    });
  });

  showDialog("重新生成恢复码", [form], [cancelBtn, submitBtn]);
  pw.focus();
}

function confirmRevokeAllSessions() {
  const err = el("p", "", "form-error");
  const warn = el("div", "此操作将立即吊销除当前浏览器外的所有管理台会话以及全部 OAuth 2.1 应用设备会话。所有 App 需要重新登录授权。", "alert danger");
  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const confirmBtn = btn("确认全部吊销", "btn btn-danger", () => dialogAction(confirmBtn, err, async () => {
    const res = await api("auth/sessions/revoke-all", { method: "POST" });
    closeDialog();
    showToast("已吊销 " + res.browser_sessions_revoked + " 个浏览器会话与 " + res.oauth_families_revoked + " 个应用会话");
    await refreshAuthData();
  }));
  showDialog("一键吊销其他全部会话", [warn, err], [cancelBtn, confirmBtn]);
}

async function performLogout() {
  const current = session;
  try {
    if (current) await withSession((init) => sdk.logout(init));
  } catch {
    // ignore network/401 during logout
  }
  if (session === current) await resetToLoggedOut();
}

/* ---------------- Collections Sidebar & Records View ---------------- */

function selectedTable() {
  return tables.find((t) => t.domain === activeDomain && t.kind === activeKind);
}

function breadcrumbButton(label, onClick) {
  const wrap = el("span", "", "breadcrumb-item");
  const link = el("button", label, "breadcrumb-link");
  link.type = "button";
  link.addEventListener("click", onClick);
  wrap.append(link);
  return wrap;
}

function updateRecordsHeader() {
  const crumbs = $("records-breadcrumbs");
  const items = [];
  if (!activeDomain) {
    items.push(el("span", "Collections", "breadcrumb-item"));
    items.push(el("span", "全部记录", "breadcrumb-item"));
  } else if (!activeKind) {
    items.push(breadcrumbButton("Collections", () => selectCollection("", "")));
    items.push(el("span", activeDomain, "breadcrumb-item"));
  } else {
    items.push(breadcrumbButton("Collections", () => selectCollection("", "")));
    items.push(breadcrumbButton(activeDomain, () => selectCollection(activeDomain, "")));
    items.push(el("span", activeKind, "breadcrumb-item"));
  }
  crumbs.replaceChildren(...items);
  $("schema").disabled = !selectedTable();
}

function syncRoleChipsUI() {}

function syncBulkbar() {
  const count = selectedRecordIds.size;
  const bar = $("records-bulkbar");
  if (bar) {
    bar.hidden = count === 0;
    const countNode = $("bulkbar-count");
    countNode.replaceChildren(
      document.createTextNode("已选 "),
      el("strong", String(count)),
      document.createTextNode(" 条记录"),
    );
  }
  const selectAll = $("select-all-records");
  if (selectAll) {
    const pageRecs = recordPage?.records || [];
    const pageSelected = pageRecs.filter((r) => selectedRecordIds.has(r.entity_id)).length;
    selectAll.checked = pageRecs.length > 0 && pageSelected === pageRecs.length;
    selectAll.indeterminate = pageSelected > 0 && pageSelected < pageRecs.length;
  }
}

function clearRecordSelection() {
  if (!selectedRecordIds.size) return;
  selectedRecordIds.clear();
  for (const tr of $("record-rows").querySelectorAll("tr.is-checked")) {
    tr.classList.remove("is-checked");
  }
  for (const cb of $("record-rows").querySelectorAll("input.pb-checkbox")) {
    cb.checked = false;
  }
  syncBulkbar();
}

function toggleSort(sortKey) {
  if (recordSort === sortKey) {
    recordSort = "-" + sortKey;
  } else if (recordSort === "-" + sortKey) {
    recordSort = sortKey;
  } else {
    recordSort = sortKey === "occurred_at" ? "-occurred_at" : sortKey;
  }
  loadRecords(0);
}

function syncMobileFilters() {
  const domains = domainNames();
  if (activeDomain && !domains.includes(activeDomain)) domains.push(activeDomain);
  $("domain-filter").replaceChildren(
    new Option("全部空间", ""),
    ...domains.map((name) => new Option(name, name)),
  );
  $("domain-filter").value = activeDomain;

  const available = activeDomain ? tables.filter((t) => t.domain === activeDomain) : [];
  $("table-filter").replaceChildren(
    new Option("全部记录", ""),
    ...available.map((t) => new Option(t.kind, t.kind)),
  );
  $("table-filter").disabled = !available.length;
  $("table-filter").value = available.some((t) => t.kind === activeKind) ? activeKind : "";
}

function renderCollectionsSidebar() {
  const filterText = $("collection-search").value.trim().toLowerCase();
  const container = $("collections-nav");
  const frag = document.createDocumentFragment();

  const matchingTables = tables.filter(
    (t) => !filterText || t.kind.toLowerCase().includes(filterText) || t.domain.toLowerCase().includes(filterText),
  );
  const domains = domainNames();
  const matchingDomains = domains.filter((d) => !filterText || d.toLowerCase().includes(filterText));

  // Primary "Collections" group (1:1 PocketBase v0.43 clean flat table list)
  if (matchingTables.length) {
    const colDetails = el("details", "", "nav-group");
    colDetails.open = true;
    colDetails.append(el("summary", "Collections", "nav-group-title"));
    const items = el("div", "", "nav-group-items");
    const multiDomain = new Set(tables.map((t) => t.domain)).size > 1;
    for (const tbl of matchingTables) {
      const active = activeDomain === tbl.domain && activeKind === tbl.kind;
      const tblBtn = el("button", "", "nav-item" + (active ? " active" : ""));
      tblBtn.type = "button";
      tblBtn.title = tbl.domain + " / " + tbl.kind + " (v" + tbl.schema_version + ")";
      tblBtn.append(svgIcon("folder", 17), el("span", tbl.kind, "txt"));
      if (multiDomain) tblBtn.append(el("span", tbl.domain, "nav-badge"));
      tblBtn.addEventListener("click", () => selectCollection(tbl.domain, tbl.kind));
      items.append(tblBtn);
    }
    colDetails.append(items);
    frag.append(colDetails);
  }

  // Secondary "按空间查看" collapsible group (always open so MCP client-ID spaces are immediately visible)
  if (!filterText || matchingDomains.length || "全部记录all".includes(filterText)) {
    const mcpSpaceSet = new Set(mcpClients().map((c) => c.app_id));
    const sysDetails = el("details", "", "nav-group");
    sysDetails.open = true;
    sysDetails.append(el("summary", "按空间查看", "nav-group-title"));
    const items = el("div", "", "nav-group-items");

    if (!filterText || "全部记录all".includes(filterText)) {
      const allBtn = el("button", "", "nav-item" + (!activeDomain && !activeKind ? " active" : ""));
      allBtn.type = "button";
      allBtn.append(svgIcon("layers", 16), el("span", "全部记录", "txt"));
      allBtn.addEventListener("click", () => selectCollection("", ""));
      items.append(allBtn);
    }

    for (const domain of matchingDomains) {
      const active = activeDomain === domain && !activeKind;
      const domBtn = el("button", "", "nav-item" + (active ? " active" : ""));
      domBtn.type = "button";
      domBtn.append(svgIcon("table", 16), el("span", domain, "txt"));
      if (mcpSpaceSet.has(domain)) {
        domBtn.append(el("span", "MCP", "nav-badge"));
      }
      domBtn.addEventListener("click", () => selectCollection(domain, ""));
      items.append(domBtn);
    }
    sysDetails.append(items);
    frag.append(sysDetails);
  }

  if (!matchingTables.length && !matchingDomains.length && filterText) {
    frag.append(el("p", "未找到匹配的数据表", "sidebar-empty"));
  }

  container.replaceChildren(frag);
  syncMobileFilters();
  updateRecordsHeader();
}

function selectCollection(domain, kind) {
  const changedTable = domain !== activeDomain || kind !== activeKind;
  activeDomain = domain;
  activeKind = kind;
  if (changedTable) {
    clearRecordSelection();
    if (recordSort.startsWith("data.") || recordSort.startsWith("-data.")) {
      recordSort = "-occurred_at";
    }
  }
  renderCollectionsSidebar();
  loadRecords(0);
}

function openRecords(domain) {
  showPage("records");
  if (domain !== undefined) {
    activeDomain = domain;
    activeKind = "";
    recordQuery = $("record-search").value = "";
    $("record-search-clear").hidden = true;
    recordRoleFilter = "";
    recordSort = "-occurred_at";
    clearRecordSelection();
    syncRoleChipsUI();
  }
  refreshRecords();
}

async function refreshRecords() {
  if ($("records-refresh").disabled) return;
  const current = session;
  $("records-refresh").disabled = true;
  $("records-refresh").classList.add("is-spinning");
  $("schema-error").textContent = "";
  try {
    const result = await readSchemas();
    tables = result.tables;
    if (Array.isArray(result.domains)) knownDomains = result.domains;
    if (activeKind && !selectedTable()) activeKind = "";
    renderCollectionsSidebar();
    if (current === session && !$("records-page").hidden) {
      await loadRecords(recordPage?.offset || 0);
    }
  } catch (error) {
    showError($("schema-error"), error);
  } finally {
    $("records-refresh").classList.remove("is-spinning");
    if (current === session) $("records-refresh").disabled = false;
  }
}

async function loadRecords(offset = 0, version) {
  recordRequest?.abort();
  const controller = new AbortController();
  recordRequest = controller;
  const table = selectedTable();
  const query = { limit: pageSize, offset, sort: recordSort };
  if (activeDomain) query.domains = [activeDomain];
  if (table) query.kind = table.kind;
  if (recordRoleFilter) query.roles = [recordRoleFilter];
  if (recordQuery) query.q = recordQuery;
  if (version) query.version = version;

  const message = $("records-message");
  message.classList.remove("error");
  const hasExistingRows = $("record-rows").childElementCount > 0 && !$("record-scroll").hidden;
  if (hasExistingRows) {
    $("record-scroll").classList.add("is-loading");
  } else {
    message.replaceChildren(el("p", "正在加载记录..."));
    $("record-scroll").hidden = true;
    $("record-count").textContent = "";
  }
  $("prev").disabled = $("next").disabled = true;

  try {
    const result = await withSession((init) => sdk.records.query(query, init), controller.signal);
    recordPage = result;
    $("record-scroll").classList.remove("is-loading");
    renderRecords(result, table);
  } catch (error) {
    if (error.name !== "AbortError") {
      $("record-scroll").classList.remove("is-loading");
      message.classList.add("error");
      message.replaceChildren(el("p", error.message));
      $("prev").disabled = !recordPage?.offset;
      $("next").disabled = !recordPage?.has_more;
    }
  }
}

function fieldIconName(field, table) {
  if (!table) return "text";
  if (table.definition.references && field in table.definition.references) return "link";
  const prop = table.definition.data_schema.properties?.[field];
  const t = Array.isArray(prop?.type) ? prop.type.find((x) => x !== "null") : prop?.type;
  if (t === "integer" || t === "number") return "hash";
  if (t === "boolean") return "toggle";
  if (t === "object" || t === "array") return "code";
  if (prop?.format === "date" || prop?.format === "date-time") return "calendar";
  return "text";
}

function recordPreviewText(record) {
  if (record.summary && record.summary.trim()) return record.summary.trim();
  const data = record.data;
  if (!data || typeof data !== "object") return undefined;
  for (const key of ["title", "name", "label", "exercise", "subject"]) {
    if (typeof data[key] === "string" && data[key].trim()) return data[key].trim();
  }
  const parts = [];
  for (const [k, v] of Object.entries(data)) {
    if (v === null || v === undefined || v === "") continue;
    parts.push(k + ": " + (typeof v === "object" ? jsonText(v) : String(v)));
    if (parts.length >= 3) break;
  }
  return parts.length ? parts.join(" · ") : undefined;
}

function formatCellValue(value, isRef = false) {
  const td = el("td");
  if (value === undefined || value === null || value === "") {
    td.append(el("span", "N/A", "cell-muted"));
    return td;
  }
  if (isRef && typeof value === "string") {
    td.append(el("span", value, "label label-id"));
    return td;
  }
  if (typeof value === "boolean") {
    td.append(el("span", value ? "True" : "False", value ? "label label-success" : "label label-muted"));
    return td;
  }
  if (typeof value === "number" || typeof value === "bigint") {
    td.append(el("span", String(value), "mono"));
    return td;
  }
  if (typeof value === "string") {
    td.textContent = value;
    return td;
  }
  td.append(el("span", jsonText(value), "mono"));
  return td;
}

function renderRecords(result, table) {
  const fields = table ? Object.keys(table.definition.data_schema.properties).slice(0, 5) : [];
  const refs = table?.definition.references || {};

  // Refresh stored record revisions for currently selected rows
  for (const rec of result.records) {
    if (selectedRecordIds.has(rec.entity_id)) {
      selectedRecordIds.set(rec.entity_id, rec);
    }
  }

  const headerDefs = [
    { label: "id", icon: "key", cls: "col-id", sortKey: "entity_id" },
    ...(table
      ? fields.map((f) => ({ label: f, icon: fieldIconName(f, table), cls: "", sortKey: "data." + f }))
      : [
          { label: "domain", icon: "folder", cls: "min-width", sortKey: null },
          { label: "kind", icon: "table", cls: "min-width", sortKey: null },
          { label: "summary", icon: "text", cls: "", sortKey: null },
        ]),
    { label: "occurred_at", icon: "calendar", cls: "min-width", sortKey: "occurred_at" },
    { label: "", icon: null, cls: "col-meta", sortKey: null },
  ];

  // Column 0: Select-All Checkbox
  const checkTh = el("th", "", "col-check");
  checkTh.scope = "col";
  const selectAllCb = el("input", "", "pb-checkbox");
  selectAllCb.id = "select-all-records";
  selectAllCb.type = "checkbox";
  selectAllCb.setAttribute("aria-label", "全选当前页记录");
  selectAllCb.addEventListener("change", () => {
    const wantChecked = selectAllCb.checked;
    for (const rec of result.records) {
      if (wantChecked) selectedRecordIds.set(rec.entity_id, rec);
      else selectedRecordIds.delete(rec.entity_id);
    }
    for (const tr of $("record-rows").querySelectorAll("tr[data-entity-id]")) {
      const checked = selectedRecordIds.has(tr.dataset.entityId);
      tr.classList.toggle("is-checked", checked);
      const cb = tr.querySelector("input.pb-checkbox");
      if (cb) cb.checked = checked;
    }
    syncBulkbar();
  });
  checkTh.append(selectAllCb);

  const activeSortField = recordSort.startsWith("-") ? recordSort.slice(1) : recordSort;
  const activeSortDesc = recordSort.startsWith("-");

  $("record-columns").replaceChildren(
    checkTh,
    ...headerDefs.map(({ label, icon, cls, sortKey }) => {
      const th = el("th", "", cls);
      th.scope = "col";
      if (label && sortKey) {
        const isSorted = activeSortField === sortKey;
        const sortBtn = el("button", "", "col-sort-btn" + (isSorted ? " is-sorted" : ""));
        sortBtn.type = "button";
        sortBtn.title = "点击按 " + label + " 排序";
        if (icon) sortBtn.append(svgIcon(icon, 14));
        sortBtn.append(el("span", label));
        if (isSorted) {
          sortBtn.append(el("span", activeSortDesc ? "↓" : "↑", "sort-indicator"));
          th.setAttribute("aria-sort", activeSortDesc ? "descending" : "ascending");
        }
        sortBtn.addEventListener("click", () => toggleSort(sortKey));
        th.append(sortBtn);
      } else if (label) {
        const inner = el("span", "", "col-header-inner");
        if (icon) inner.append(svgIcon(icon, 14));
        inner.append(el("span", label));
        th.append(inner);
      }
      return th;
    }),
  );

  const rows = result.records.map((record) => {
    const tr = el("tr");
    tr.dataset.entityId = record.entity_id;
    if (selectedRecordIds.has(record.entity_id)) tr.classList.add("is-checked");
    if (activeInspectedId && record.entity_id === activeInspectedId) tr.classList.add("is-active");
    tr.addEventListener("click", () => inspectRecord(record));

    const checkTd = el("td", "", "col-check");
    const cb = el("input", "", "pb-checkbox");
    cb.type = "checkbox";
    cb.checked = selectedRecordIds.has(record.entity_id);
    cb.setAttribute("aria-label", "选择记录 " + record.entity_id);
    checkTd.addEventListener("click", (event) => {
      event.stopPropagation();
      if (event.target !== cb) {
        cb.checked = !cb.checked;
        cb.dispatchEvent(new Event("change"));
      }
    });
    cb.addEventListener("change", () => {
      if (cb.checked) selectedRecordIds.set(record.entity_id, record);
      else selectedRecordIds.delete(record.entity_id);
      tr.classList.toggle("is-checked", cb.checked);
      syncBulkbar();
    });
    checkTd.append(cb);

    const idTd = el("td", "", "col-id");
    idTd.append(createIdPill(record.entity_id, "复制记录 ID"));

    const dataTds = table
      ? fields.map((field) => {
          const val = Object.hasOwn(record.data, field) ? record.data[field] : undefined;
          return formatCellValue(val, field in refs);
        })
      : [
          (() => { const td = el("td", "", "min-width"); td.append(el("span", record.domain, "label label-id")); return td; })(),
          (() => { const td = el("td", "", "min-width"); td.append(el("span", record.kind, "label label-muted")); return td; })(),
          formatCellValue(recordPreviewText(record)),
        ];

    const dateTd = createDateCell(record.occurred_at);
    const metaTd = el("td", "", "col-meta");
    const arrow = el("span", "", "row-arrow");
    arrow.append(svgIcon("arrowRight", 16));
    metaTd.append(arrow);

    tr.append(checkTd, idTd, ...dataTds, dateTd, metaTd);
    return tr;
  });

  $("record-rows").replaceChildren(...rows);
  $("record-scroll").hidden = !rows.length;
  $("record-scroll").scrollTop = 0;
  $("records-table").hidden = !rows.length;

  const msgHost = $("records-message");
  msgHost.classList.remove("error");
  if (rows.length) {
    msgHost.replaceChildren();
  } else {
    const hasFilter = Boolean(recordQuery || recordRoleFilter);
    const actionBtn = hasFilter
      ? btn("清除搜索与筛选", "btn btn-sm btn-outline", () => {
          recordQuery = $("record-search").value = "";
          $("record-search-clear").hidden = true;
          recordRoleFilter = "";
          syncRoleChipsUI();
          loadRecords(0);
        })
      : btn("+ 新建第一条记录", "btn btn-sm", openNewRecord);
    msgHost.replaceChildren(
      svgIcon(hasFilter ? "layers" : "table", 38),
      el("p", hasFilter ? "当前筛选条件下没有找到匹配的记录。" : "当前数据表还没有任何记录。"),
      actionBtn,
    );
  }

  const showPager = result.total > pageSize || result.offset > 0;
  $("record-count").textContent = showPager && rows.length
    ? "Total: " + result.total + " (" + (result.offset + 1) + "–" + (result.offset + rows.length) + ")"
    : "Total: " + result.total;
  if ($("pagination-controls")) $("pagination-controls").hidden = !showPager;
  $("prev").disabled = result.offset === 0;
  $("next").disabled = !result.has_more;
  syncBulkbar();
}

/* ---------------- Schema-Aware Form Builder & Record Inspector Drawer ---------------- */

function buildSchemaDataFields(table, initialData = {}) {
  const props = table?.definition?.data_schema?.properties || null;
  const requiredSet = new Set(table?.definition?.data_schema?.required || []);
  const refs = table?.definition?.references || {};
  const wrapper = el("div", "", "pb-fieldset");

  if (!props || !Object.keys(props).length) {
    const field = el("div", "", "form-field required");
    field.append(el("label", "字段数据 (JSON)"));
    const ta = el("textarea", "", "mono");
    ta.rows = 10;
    ta.required = true;
    ta.spellcheck = false;
    const initial = jsonText(initialData, 2);
    ta.value = initial;
    field.append(ta);
    wrapper.append(field);
    const readData = () => {
      let data;
      try { data = parseJson(ta.value); } catch { throw new Error("字段数据必须是有效的 JSON 对象。"); }
      if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("字段数据必须是 JSON 对象。");
      return data;
    };
    return {
      node: wrapper,
      readData,
      readPatch() {
        return ta.value === initial ? {} : { data: readData(), merge: false };
      },
    };
  }

  const fields = [];
  function readField(key, control, decode) {
    const value = () => control.type === "checkbox" ? control.checked : control.value;
    const initial = value();
    fields.push({ key, edited: () => value() !== initial, read: () => decode(value()) });
  }

  for (const [key, spec] of Object.entries(props)) {
    const types = Array.isArray(spec?.type) ? spec.type : [spec?.type];
    const nonNullTypes = types.filter((type) => type !== "null");
    const isNullable = types.includes("null");
    const primaryType = nonNullTypes.length === 1 ? nonNullTypes[0] : undefined;
    const isReq = requiredSet.has(key);
    const val = Object.hasOwn(initialData, key) ? initialData[key] : undefined;

    if (primaryType === "boolean" && isReq && !isNullable) {
      const sw = el("div", "", "form-switch");
      const cb = el("input");
      cb.type = "checkbox";
      cb.id = "schema-f-" + key;
      cb.checked = Boolean(val);
      const lbl = el("label", key + (isReq ? " *" : ""));
      lbl.htmlFor = cb.id;
      sw.append(cb, lbl);
      wrapper.append(sw);
      readField(key, cb, (checked) => checked);
      continue;
    }

    const field = el("div", "", "form-field" + (isReq ? " required" : ""));
    const isRef = Object.hasOwn(refs, key);
    const labelSuffix = isRef ? " (→ " + refs[key] + ")" : primaryType ? " (" + primaryType + ")" : "";
    field.append(el("label", key + labelSuffix));

    if (primaryType === "boolean") {
      const select = el("select");
      if (!isReq) select.add(new Option("未填写", ""));
      if (isNullable) select.add(new Option("null", "null"));
      select.add(new Option("True", "true"));
      select.add(new Option("False", "false"));
      select.value = val === undefined ? (isReq ? "null" : "") : String(val);
      field.append(select);
      readField(key, select, (value) => value === "" ? undefined : JSON.parse(value));
    } else if (!["integer", "number", "string"].includes(primaryType)) {
      const ta = el("textarea", "", "mono");
      ta.rows = 3;
      ta.spellcheck = false;
      ta.required = isReq;
      ta.value = val !== undefined ? jsonText(val, 2) : "";
      ta.placeholder = primaryType === "array" ? "[]" : primaryType === "object" ? "{}" : "JSON";
      field.append(ta);
      readField(key, ta, (value) => {
        if (!value.trim() && !isReq) return undefined;
        try { return parseJson(value); } catch { throw new Error("字段 " + key + " 必须是合法 JSON。"); }
      });
    } else {
      const input = el("input", "", (primaryType !== "string" || isRef) ? "mono" : "");
      if (primaryType === "integer" || primaryType === "number") {
        input.type = "number";
        if (primaryType === "number") input.step = "any";
      }
      input.required = isReq && !isNullable;
      input.value = val === null || val === undefined ? "" : String(val);
      if (isRef) input.placeholder = "关联 " + refs[key] + " 记录 ID";
      field.append(input);
      readField(key, input, (raw) => {
        if (raw === "") {
          if (isNullable && (isReq || val !== undefined)) return null;
          if (!isReq) return undefined;
        }
        if (primaryType === "string") return raw;
        const n = Number(raw);
        if (/^-?\d+$/.test(raw) && !Number.isSafeInteger(n)) return BigInt(raw);
        if (!Number.isFinite(n) || (primaryType === "integer" && !Number.isSafeInteger(n))) {
          throw new Error("字段 " + key + " 的数值无效，大整数请用十进制数字完整输入。");
        }
        return n;
      });
    }
    wrapper.append(field);
  }

  const readEntries = (inputs) => inputs.map(({ key, read }) => [key, read()]);
  const dataFrom = (entries) => Object.fromEntries(entries.filter(([, value]) => value !== undefined));
  return {
    node: wrapper,
    readData: () => dataFrom(readEntries(fields)),
    readPatch() {
      const entries = readEntries(fields.filter(({ edited }) => edited()));
      return {
        data: dataFrom(entries),
        unset_keys: entries.filter(([, value]) => value === undefined).map(([key]) => key),
      };
    },
  };
}

function buildAttachmentsSection(record, onRecordUpdated) {
  const sec = el("div", "", "drawer-section");
  const head = el("div", "", "attachment-head");
  const refs = Array.isArray(record.evidence_refs) ? record.evidence_refs : [];
  const blobRefs = refs.filter((r) => r && r.blob_id);

  const fileInput = el("input");
  fileInput.type = "file";
  fileInput.hidden = true;
  const uploadBtn = btn("+ 上传附件", "btn btn-sm btn-outline", () => fileInput.click());
  const uploadStatus = el("p", "", "form-error");

  fileInput.addEventListener("change", async () => {
    const [file] = fileInput.files;
    if (!file) return;
    uploadBtn.disabled = true;
    uploadStatus.textContent = "";
    try {
      const uploaded = await withSession((init) => sdk.blobs.upload(file, file.name, init));
      const nextRefs = [
        ...refs,
        { blob_id: uploaded.blob_id, locator: { filename: file.name } },
      ];
      const patched = await withSession((init) => sdk.records.update(record.entity_id, {
        evidence_refs: nextRefs,
        expected_revision: record.revision,
      }, init));
      showToast("已上传并关联附件 " + file.name);
      onRecordUpdated(patched.record);
      loadRecords(recordPage?.offset || 0);
    } catch (err) {
      showError(uploadStatus, err);
    } finally {
      uploadBtn.disabled = false;
      fileInput.value = "";
    }
  });

  head.append(el("div", "关联附件 / Blobs (" + blobRefs.length + ")", "drawer-section-title"), uploadBtn, fileInput);
  sec.append(head, uploadStatus);

  if (!blobRefs.length) {
    sec.append(el("p", "暂无关联附件，可点击右上角「+ 上传附件」上传图片或文本文件（自动 SHA-256 去重）。", "help-block"));
    return sec;
  }

  const list = el("div", "", "attachment-list");
  for (const ref of blobRefs) {
    const card = el("div", "", "attachment-card");
    const cHead = el("div", "", "attachment-head");
    const fname = ref.locator?.filename || ref.note || "";
    const titleSpan = el("span", fname || (ref.blob_id.slice(0, 22) + "…"), "label label-id");
    const previewHost = el("div");

    const previewBtn = btn("预览", "btn btn-sm btn-secondary", async () => {
      previewBtn.disabled = true;
      try {
        const { blob, ctype } = await withSession(async (init) => {
          const resp = await sdk.blobs.fetch(ref.blob_id, init);
          if (!resp.ok) throw new ContinuumError("HTTP " + resp.status, { status: resp.status });
          return { blob: await resp.blob(), ctype: (resp.headers.get("content-type") || "").toLowerCase() };
        });
        if (ctype.startsWith("image/")) {
          const objUrl = URL.createObjectURL(blob);
          dialogObjectUrls.push(objUrl);
          const img = el("img", "", "attachment-preview-img");
          img.src = objUrl;
          img.alt = fname || ref.blob_id;
          previewHost.replaceChildren(img);
        } else if (ctype.startsWith("text/") || ctype.includes("json")) {
          const txt = await blob.text();
          previewHost.replaceChildren(el("pre", txt.slice(0, 4000), "code-block"));
        } else {
          previewHost.replaceChildren(el("p", "二进制文件（" + formatBytes(blob.size) + "，" + (ctype || "application/octet-stream") + "），请点击下载查看。", "help-block"));
        }
      } catch (err) {
        previewHost.replaceChildren(el("p", "预览失败：" + err.message, "form-error"));
      } finally {
        previewBtn.disabled = false;
      }
    });

    const dlLink = el("a", "下载", "btn btn-sm btn-secondary");
    dlLink.href = sdk.url("/v1/blobs/" + encodeURIComponent(ref.blob_id));
    dlLink.download = fname || ref.blob_id.replace(":", "_");

    const actWrap = el("div", "", "inline-action-btns");
    actWrap.append(previewBtn, dlLink);
    cHead.append(titleSpan, actWrap);
    card.append(cHead, previewHost);
    list.append(card);
  }
  sec.append(list);
  return sec;
}

function inspectRecord(initialRecord) {
  let record = initialRecord;
  let activeTab = "details";
  activeInspectedId = initialRecord.entity_id;
  syncActiveRowHighlight();
  const tabsBar = el("div", "", "pb-tabs");
  const bodyHost = el("div", "", "drawer-tab-body");
  const tbl = tables.find((t) => t.domain === record.domain && t.kind === record.kind);
  const refs = tbl?.definition.references || {};

  function getTabSpecs() {
    return [
      ["details", "记录详情"],
      ["edit", "编辑记录"],
      ["history", "修订历史 (r" + record.revision + ")"],
      ["json", "原始 JSON"],
    ];
  }

  function rebuildTabs() {
    tabsBar.replaceChildren();
    for (const [key, label] of getTabSpecs()) {
      const tabBtn = el("button", label, "pb-tab");
      tabBtn.type = "button";
      tabBtn.dataset.tab = key;
      tabBtn.classList.toggle("active", key === activeTab);
      tabBtn.addEventListener("click", () => {
        activeTab = key;
        renderTab();
      });
      tabsBar.append(tabBtn);
    }
  }

  function updateFooter() {
    if (activeTab === "edit") {
      const cancelBtn = btn("取消", "btn btn-transparent", () => {
        activeTab = "details";
        renderTab();
      });
      const saveBtn = el("button", "保存修改 (r" + (record.revision + 1) + ")", "btn btn-expanded");
      saveBtn.type = "submit";
      saveBtn.title = "保存修改 (Ctrl+S)";
      saveBtn.setAttribute("form", "edit-record-form");
      $("dialog-footer").replaceChildren(cancelBtn, saveBtn);
      $("dialog-footer").hidden = false;
    } else {
      $("dialog-footer").replaceChildren(
        btn("删除记录", "btn btn-danger-outline", () => confirmDeleteRecord(record)),
        btn("编辑", "btn btn-outline", () => {
          activeTab = "edit";
          renderTab();
        }),
        btn("关闭", "btn btn-transparent", closeDialog),
      );
      $("dialog-footer").hidden = false;
    }
  }

  function renderTab() {
    rebuildTabs();
    updateFooter();

    if (activeTab === "details") {
      const metaRows = [
        ["记录 ID", createIdPill(record.entity_id, "复制记录 ID")],
        ["数据表", el("span", record.domain + " / " + record.kind, "label label-id")],
        ["修订版本", "r" + record.revision + "  (Vault v" + record.archive_version + ")"],
        ["发生时间", formatFullDate(record.occurred_at)],
      ];
      if (record.schema_version) metaRows.push(["表结构版本", "v" + record.schema_version]);
      if (record.summary) metaRows.push(["摘要", record.summary]);
      if (record.tags?.length) {
        const tagWrap = el("div", "", "detail-value");
        for (const t of record.tags) tagWrap.append(el("span", t, "label label-muted"));
        metaRows.push(["标签", tagWrap]);
      }

      const dataRows = Object.entries(record.data || {}).map(([k, v]) => {
        if (v === null || v === undefined) return [k, el("span", "null", "cell-muted")];
        if (typeof v === "boolean") {
          return [k, el("span", v ? "True" : "False", v ? "label label-success" : "label label-muted")];
        }
        if (k in refs && typeof v === "string") return [k, el("span", v, "label label-id")];
        if (typeof v === "number" || typeof v === "bigint") return [k, el("span", String(v), "mono")];
        if (typeof v === "object") return [k, el("code", jsonText(v))];
        return [k, String(v)];
      });

      const metaSec = el("div", "", "drawer-section");
      metaSec.append(el("div", "元数据", "drawer-section-title"), buildDetailsGrid(metaRows));
      const sections = [metaSec];
      if (dataRows.length) {
        const dataSec = el("div", "", "drawer-section");
        dataSec.append(el("div", "字段数据 (Data)", "drawer-section-title"), buildDetailsGrid(dataRows));
        sections.push(dataSec);
      }
      sections.push(buildAttachmentsSection(record, (updatedRec) => {
        record = updatedRec;
        renderTab();
      }));
      bodyHost.replaceChildren(...sections);
    } else if (activeTab === "edit") {
      const form = el("form", "", "pb-form");
      form.id = "edit-record-form";

      const sumField = el("div", "", "form-field");
      sumField.append(el("label", "摘要 (Summary)"));
      const sumIn = el("input");
      sumIn.value = record.summary || "";
      sumIn.placeholder = "可选，用于跨应用检索与展示";
      sumField.append(sumIn);

      const tagsField = el("div", "", "form-field");
      tagsField.append(el("label", "标签（英文逗号分隔）"));
      const tagsIn = el("input");
      const initialTags = (record.tags || []).join(", ");
      tagsIn.value = initialTags;
      tagsIn.placeholder = "food, daily";
      tagsField.append(tagsIn);

      const schemaForm = buildSchemaDataFields(tbl, record.data || {});
      const err = el("p", "", "form-error");
      err.setAttribute("role", "alert");

      form.append(sumField, tagsField, schemaForm.node, err);
      form.addEventListener("submit", (e) => {
        e.preventDefault();
        const saveBtn = $("dialog-footer").querySelector("[type=submit]");
        dialogAction(saveBtn, err, async () => {
          const patch = { ...schemaForm.readPatch(), expected_revision: record.revision };
          if (sumIn.value !== (record.summary || "")) patch.summary = sumIn.value.trim();
          if (tagsIn.value !== initialTags) patch.tags = tagsIn.value.split(",").map((t) => t.trim()).filter(Boolean);
          const res = await withSession((init) => sdk.records.update(record.entity_id, patch, init));
          record = res.record;
          activeTab = "details";
          showToast("已保存新修订 r" + record.revision + "（Vault v" + res.archive_version + "）");
          renderTab();
          loadRecords(recordPage?.offset || 0);
        });
      });

      bodyHost.replaceChildren(form);
    } else if (activeTab === "json") {
      bodyHost.replaceChildren(el("pre", jsonText(record, 2), "code-block"));
    } else if (activeTab === "history") {
      bodyHost.replaceChildren(el("p", "正在加载 Vault 修订历史...", "help-block"));
      withSession((init) => sdk.records.history(record.entity_id, init))
        .then((res) => {
          if (activeTab !== "history") return;
          const list = el("div", "", "history-list");
          for (const rev of [...res.revisions].reverse()) {
            const card = el("div", "", "history-card");
            const head = el("div", "", "history-card-head");
            const left = el("span", "Revision " + rev.revision + " · Vault v" + rev.archive_version, "label " + (rev.is_tombstone ? "label-danger" : "label-id"));
            head.append(left, el("span", formatFullDate(rev.occurred_at), "help-block"));
            card.append(head, el("pre", jsonText(rev.data, 2), "code-block"));
            list.append(card);
          }
          bodyHost.replaceChildren(list);
        })
        .catch((err) => {
          if (activeTab === "history") bodyHost.replaceChildren(el("p", err.message, "form-error"));
        });
    }
  }

  showDialog(record.domain + " / " + record.kind, [tabsBar, bodyHost], []);
  renderTab();
}

function confirmDeleteRecord(record) {
  const error = el("p", "", "form-error");
  error.setAttribute("role", "alert");
  const warning = el(
    "div",
    "确定要删除记录「" + record.entity_id + "」吗？底层会以不可变 Tombstone 方式软删，仍可通过历史版本回溯。",
    "alert danger",
  );
  const cancel = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) inspectRecord(record); });
  const delBtn = btn("确认删除", "btn btn-danger", () => dialogAction(delBtn, error, async () => {
    await withSession((init) => sdk.records.delete(record.entity_id, { ...init, expectedRevision: record.revision }));
    selectedRecordIds.delete(record.entity_id);
    syncBulkbar();
    closeDialog();
    showToast("已删除记录 " + record.entity_id);
    loadRecords(recordPage?.offset || 0);
  }));
  showDialog("删除记录", [warning, error], [cancel, delBtn]);
  cancel.focus();
}

function confirmBulkDelete() {
  const targets = [...selectedRecordIds.values()];
  if (!targets.length) return;
  const error = el("p", "", "form-error");
  error.setAttribute("role", "alert");
  const previewIds = targets.slice(0, 6).map((r) => r.entity_id);
  const more = targets.length > previewIds.length ? " 等共 " + targets.length + " 条记录" : "";
  const warning = el(
    "div",
    "确定要批量删除已选的 " + targets.length + " 条记录（" + previewIds.join("、") + more + "）吗？底层以不可变 Tombstone 软删，支持按历史版本回溯。",
    "alert danger",
  );
  const cancel = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const delBtn = btn("确认删除 " + targets.length + " 条", "btn btn-danger", () => dialogAction(delBtn, error, async () => {
    let deleted = 0;
    const failed = [];
    for (const rec of targets) {
      try {
        await withSession((init) => sdk.records.delete(rec.entity_id, { ...init, expectedRevision: rec.revision }));
        selectedRecordIds.delete(rec.entity_id);
        deleted++;
      } catch (err) {
        failed.push(rec.entity_id + ": " + err.message);
      }
    }
    syncBulkbar();
    if (failed.length) {
      error.textContent = "已删除 " + deleted + " 条，失败 " + failed.length + " 条：\n" + failed.join("\n");
      if (deleted > 0) loadRecords(0);
      return;
    }
    closeDialog();
    showToast("已批量删除 " + deleted + " 条记录");
    loadRecords(0);
  }));
  showDialog("批量删除记录", [warning, error], [cancel, delBtn]);
  cancel.focus();
}

/* ---------------- New Record Drawer ---------------- */

function openNewRecord() {
  const form = $("new-record-template").content.firstElementChild.cloneNode(true);
  const fields = form.elements;
  const table = selectedTable();

  if (activeDomain) fields.domain.value = activeDomain;
  let schemaForm = null;
  if (table) {
    fields.kind.value = table.kind;
    const rawDataField = fields.data.closest(".form-field");
    schemaForm = buildSchemaDataFields(table, {});
    rawDataField.replaceWith(schemaForm.node);
  }

  const cancelBtn = btn("取消", "btn btn-transparent", () => { if (!dialogBusy) closeDialog(); });
  const submit = el("button", "创建记录", "btn btn-expanded");
  submit.type = "submit";
  submit.setAttribute("form", "new-record-form");

  const error = form.querySelector(".form-error");
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    dialogAction(submit, error, async () => {
      let dataObj;
      if (schemaForm) {
        dataObj = schemaForm.readData();
      } else {
        try { dataObj = parseJson(fields.data.value.trim()); } catch { throw new Error("字段数据必须是有效的 JSON 对象。"); }
        if (!dataObj || typeof dataObj !== "object" || Array.isArray(dataObj)) {
          throw new Error("字段数据必须是 JSON 对象。");
        }
      }
      const payload = {
        domain: fields.domain.value.trim(),
        kind: fields.kind.value.trim(),
        summary: fields.summary.value.trim(),
        data: dataObj,
      };
      if (fields.entityId.value.trim()) payload.entity_id = fields.entityId.value.trim();

      const res = await withSession((init) => sdk.records.create(payload, init));
      closeDialog();
      showToast("已创建记录 " + res.record.entity_id);
      loadRecords(0);
    });
  });

  showDialog(table ? "新建 " + table.kind + " 记录" : "新建记录", [form], [cancelBtn, submit]);
  (activeDomain && table ? fields.summary : fields.domain).focus();
}

/* ---------------- Event Wiring & Boot ---------------- */

$("logout").addEventListener("click", performLogout);
$("notice-close").addEventListener("click", () => showToast(""));
$("dialog-close").addEventListener("click", () => { if (!dialogBusy) closeDialog(); });
$("inspector").addEventListener("cancel", (event) => {
  event.preventDefault();
  if (!dialogBusy) closeDialog();
});
$("inspector").addEventListener("click", (event) => {
  if (event.target === $("inspector") && !dialogBusy) closeDialog();
});

for (const navBtn of document.querySelectorAll("[data-page]")) {
  navBtn.addEventListener("click", () => {
    if (navBtn.dataset.page === "records") openRecords();
    else if (navBtn.dataset.page === "auth") openAuthPage();
    else showPage("apps");
  });
}

for (const authTabBtn of document.querySelectorAll("[data-auth-tab]")) {
  authTabBtn.addEventListener("click", () => openAuthPage(authTabBtn.dataset.authTab));
}

$("auth-refresh").addEventListener("click", refreshAuthData);
$("sidebar-add-passkey").addEventListener("click", openAddPasskeyDialog);

for (const filterBtn of document.querySelectorAll("[data-app-filter]")) {
  filterBtn.addEventListener("click", () => {
    appFilterMode = filterBtn.dataset.appFilter;
    for (const b of document.querySelectorAll("[data-app-filter]")) {
      b.classList.toggle("active", b === filterBtn);
    }
    const labels = { all: "全部应用", active: "已接入", revoked: "已撤销" };
    $("apps-breadcrumb-sub").textContent = labels[appFilterMode] || "全部应用";
    renderApps();
  });
}

$("app-search").addEventListener("input", renderApps);
$("apps-refresh").addEventListener("click", refreshApps);
$("install").addEventListener("click", openInstall);
$("sidebar-install-apps").addEventListener("click", openInstall);
$("sidebar-install-records").addEventListener("click", openInstall);

$("collection-search").addEventListener("input", renderCollectionsSidebar);
$("records-refresh").addEventListener("click", refreshRecords);
$("new-record-btn").addEventListener("click", openNewRecord);

$("domain-filter").addEventListener("change", () => selectCollection($("domain-filter").value, ""));
$("table-filter").addEventListener("change", () => selectCollection(activeDomain, $("table-filter").value));

$("schema").addEventListener("click", () => {
  const table = selectedTable();
  if (!table) return;
  const rows = [
    ["数据空间", el("span", table.domain, "label label-id")],
    ["数据表", el("span", table.kind, "label label-id")],
    ["结构版本", el("span", "v" + table.schema_version, "label label-info")],
  ];
  const refs = Object.entries(table.definition.references || {});
  if (refs.length) {
    const refWrap = el("div", "", "detail-value");
    for (const [col, target] of refs) refWrap.append(el("span", col + " → " + target, "label label-id"));
    rows.push(["外键关联", refWrap]);
  }
  showDialog(
    table.domain + " / " + table.kind + " 表结构",
    [buildDetailsGrid(rows), el("pre", jsonText(table.definition, 2), "code-block")],
    [btn("关闭", "btn btn-transparent", closeDialog)],
  );
});

function syncSearchbarButtons() {
  const hasVal = Boolean($("record-search").value.trim() || recordQuery);
  $("record-search-clear").hidden = !hasVal;
  if ($("record-search-submit")) $("record-search-submit").hidden = !Boolean($("record-search").value.trim());
}

$("record-search").addEventListener("input", syncSearchbarButtons);
$("record-search-clear").addEventListener("click", () => {
  $("record-search").value = "";
  recordQuery = "";
  syncSearchbarButtons();
  loadRecords(0);
});
$("record-search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  recordQuery = $("record-search").value.trim();
  syncSearchbarButtons();
  clearRecordSelection();
  loadRecords(0);
});

$("collections-overview-btn")?.addEventListener("click", () => selectCollection("", ""));

$("theme-toggle")?.addEventListener("click", () => {
  const isDark = document.documentElement.dataset.colorScheme === "dark";
  applyColorScheme(isDark ? "light" : "dark");
});

$("user-menu-btn")?.addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = $("user-dropdown");
  const open = menu.hidden;
  closeAllDropdowns();
  menu.hidden = !open;
  $("user-menu-btn").setAttribute("aria-expanded", String(open));
});

$("menu-open-auth")?.addEventListener("click", () => {
  closeAllDropdowns();
  openAuthPage("overview");
});

$("menu-open-mcp")?.addEventListener("click", () => {
  closeAllDropdowns();
  openAuthPage("mcp");
});

$("menu-open-backups")?.addEventListener("click", () => {
  closeAllDropdowns();
  openAuthPage("backups");
});

$("role-filter-trigger")?.addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = $("role-filter-menu");
  const open = menu.hidden;
  closeAllDropdowns();
  menu.hidden = !open;
  $("role-filter-trigger").setAttribute("aria-expanded", String(open));
});

$("active-role-badge")?.addEventListener("click", () => {
  recordRoleFilter = "";
  syncRoleChipsUI();
  clearRecordSelection();
  loadRecords(0);
});

for (const item of document.querySelectorAll("#role-filter-menu [data-role-filter]")) {
  item.addEventListener("click", () => {
    const nextRole = item.dataset.roleFilter || "";
    closeAllDropdowns();
    if (nextRole === recordRoleFilter) return;
    recordRoleFilter = nextRole;
    syncRoleChipsUI();
    clearRecordSelection();
    loadRecords(0);
  });
}

document.addEventListener("click", (event) => {
  if (!event.target.closest(".user-menu-wrap") && !event.target.closest(".searchbar-dropdown-wrap")) {
    closeAllDropdowns();
  }
});

$("bulkbar-clear").addEventListener("click", clearRecordSelection);
$("bulkbar-delete").addEventListener("click", confirmBulkDelete);
$("bulkbar-export")?.addEventListener("click", () => {
  const items = [...selectedRecordIds.values()];
  if (!items.length) return;
  const blob = new Blob([jsonText(items, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = (activeKind || activeDomain || "continuum") + "_records.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showToast("已导出 " + items.length + " 条记录为 JSON");
});

$("prev").addEventListener("click", () => loadRecords(Math.max(0, recordPage.offset - pageSize), recordPage.archive_version));
$("next").addEventListener("click", () => loadRecords(recordPage.offset + pageSize, recordPage.archive_version));

/* ---------------- Global Keyboard Shortcuts ---------------- */

document.addEventListener("keydown", (event) => {
  if (!session || $("workspace").hidden) return;
  const isMod = event.ctrlKey || event.metaKey;
  const inspectorOpen = $("inspector").open;

  // Ctrl+S / Cmd+S submits active drawer form
  if (isMod && event.key.toLowerCase() === "s" && inspectorOpen) {
    const form = $("dialog-content").querySelector("form");
    if (form && !dialogBusy) {
      event.preventDefault();
      form.requestSubmit();
    }
    return;
  }

  const activeEl = document.activeElement;
  const tag = activeEl?.tagName;
  const inEditable = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || activeEl?.isContentEditable;

  if (event.key === "Escape" && !inspectorOpen) {
    if (!$("user-dropdown")?.hidden || !$("role-filter-menu")?.hidden) {
      closeAllDropdowns();
      return;
    }
    if (inEditable) {
      activeEl.blur();
      return;
    }
  }

  if (inEditable || isMod || event.altKey || inspectorOpen) return;

  if (event.key === "/") {
    const target = !$("records-page").hidden
      ? $("record-search")
      : !$("apps-page").hidden
        ? $("app-search")
        : null;
    if (target) {
      event.preventDefault();
      event.stopPropagation();
      const activatedAt = performance.now();
      const swallowStraySlash = (inputEvent) => {
        if (inputEvent.data === "/" && performance.now() - activatedAt < 80) {
          inputEvent.preventDefault();
        }
      };
      target.addEventListener("beforeinput", swallowStraySlash, { once: true });
      setTimeout(() => target.removeEventListener("beforeinput", swallowStraySlash), 100);
      target.focus();
      target.select();
    }
  } else if (event.key === "n" || event.key === "N") {
    if (!$("records-page").hidden) {
      event.preventDefault();
      openNewRecord();
    } else if (!$("apps-page").hidden) {
      event.preventDefault();
      openInstall();
    } else if (!$("auth-page").hidden) {
      event.preventDefault();
      if (activeAuthTab === "mcp") openNewMcpClientDialog();
      else openAddPasskeyDialog();
    }
  } else if (event.key === "r" || event.key === "R") {
    if (!$("records-page").hidden) {
      event.preventDefault();
      refreshRecords();
    } else if (!$("apps-page").hidden) {
      event.preventDefault();
      refreshApps();
    } else if (!$("auth-page").hidden) {
      event.preventDefault();
      refreshAuthData();
    }
  }
});

try {
  const savedScheme = localStorage.getItem("continuum_color_scheme");
  if (savedScheme === "dark") applyColorScheme("dark");
} catch {
  // ignore storage errors
}

boot();
