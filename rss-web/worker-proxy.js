/**
 * Minimal Cloudflare Worker CORS pass-through for Continuum RSS (pure HTML frontend).
 *
 * You can either:
 *   1. Deploy this file directly as a standalone Cloudflare Worker (set secret PROXY_AUTH), OR
 *   2. Copy the `handleProxy` block into your existing `rssworker.oou91.dpdns.org` Worker under `/proxy`.
 *
 * Usage from index.html Settings -> CORS 代理模板:
 *   https://your-worker.example.com/proxy?auth=YOUR_SECRET&url={url}
 */

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, If-None-Match, If-Modified-Since",
  "Access-Control-Expose-Headers": "Content-Type, ETag, Last-Modified",
  "Access-Control-Max-Age": "86400",
};

function isBlockedHost(hostname) {
  const h = hostname.toLowerCase();
  if (h === "localhost" || h.endsWith(".local") || h.endsWith(".internal")) return true;
  if (/^(127\.|10\.|192\.168\.|169\.254\.|0\.)/.test(h)) return true;
  if (/^172\.(1[6-9]|2\d|3[01])\./.test(h)) return true;
  if (h === "::1" || h.startsWith("fc") || h.startsWith("fd") || h.startsWith("fe80")) return true;
  return false;
}

export async function handleProxy(request, env) {
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", { status: 405, headers: CORS_HEADERS });
  }

  const reqUrl = new URL(request.url);
  const expectedAuth = env?.PROXY_AUTH || "";
  if (expectedAuth && reqUrl.searchParams.get("auth") !== expectedAuth) {
    return new Response("Unauthorized", { status: 401, headers: CORS_HEADERS });
  }

  const rawTarget = reqUrl.searchParams.get("url") || "";
  let target;
  try {
    target = new URL(rawTarget);
  } catch {
    return new Response("Invalid url parameter", { status: 400, headers: CORS_HEADERS });
  }
  if ((target.protocol !== "http:" && target.protocol !== "https:") || isBlockedHost(target.hostname)) {
    return new Response("Blocked target URL", { status: 403, headers: CORS_HEADERS });
  }

  const upstreamHeaders = new Headers({
    "User-Agent": "Mozilla/5.0 (compatible; ContinuumRSS/1.0; +https://github.com/wudi091/continuum)",
    "Accept": "application/rss+xml, application/atom+xml, application/feed+json, application/xml, text/xml, */*;q=0.8",
  });
  for (const h of ["If-None-Match", "If-Modified-Since"]) {
    const v = request.headers.get(h);
    if (v) upstreamHeaders.set(h, v);
  }

  const upstream = await fetch(target.toString(), {
    method: request.method,
    headers: upstreamHeaders,
    redirect: "follow",
  });

  const outHeaders = new Headers(CORS_HEADERS);
  for (const h of ["Content-Type", "ETag", "Last-Modified"]) {
    const v = upstream.headers.get(h);
    if (v) outHeaders.set(h, v);
  }
  outHeaders.set("Cache-Control", "public, max-age=120");
  return new Response(upstream.body, { status: upstream.status, headers: outHeaders });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/proxy") {
      return handleProxy(request, env);
    }
    return new Response("Not Found", { status: 404, headers: CORS_HEADERS });
  },
};
