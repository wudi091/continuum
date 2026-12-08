# Continuum 多端安全远程部署指南

手机与异地电脑跨设备使用 **Passkey (WebAuthn)** 和 **DPoP (RFC 9449)** 时，浏览器要求使用 **HTTPS 域名**（本机开发可用 `http://localhost:8765`）。推荐以下三种安全部署方案：

---

## 方案 1：Tailscale Serve（最推荐，零公网端口暴露 + 自动 HTTPS）

适合个人电脑 / NAS / 树莓派自托管，外网扫描器完全不可见，你的手机和笔记本安装 Tailscale 即可通过 `https://<主机名>.<tailnet>.ts.net` 自动获得受信任 TLS 证书，原生支持 Passkey 与 DPoP：

1. 启动 Continuum（仅监听本机回环 `127.0.0.1:8765`，并开启反代头信任）：
   ```bash
   export CONTINUUM_TRUST_PROXY_HEADERS=1
   # 建议显式锁定你的 Tailscale MagicDNS 域名：
   export CONTINUUM_ORIGIN="https://<你的机器名>.<你的tailnet>.ts.net"
   export CONTINUUM_RP_ID="<你的机器名>.<你的tailnet>.ts.net"
   python -m continuum.api.backend
   ```
2. 用 Tailscale Serve 挂上自动 HTTPS（支持 SSE 实时流）：
   ```bash
   tailscale serve --bg 8765
   ```
3. 在手机和电脑浏览器打开 `https://<你的机器名>.<你的tailnet>.ts.net/admin/`，分别绑定各自设备的 Passkey（Face ID / Touch ID / Windows Hello），之后即可在「认证与安全 → 账号与双因素」中开启 **「仅允许 Passkey 登录」**。

---

## 方案 2：Docker Compose + Caddy（自有域名自动申请 Let's Encrypt 证书）

适合有公网 VPS 与自有域名的场景：

```bash
cd deploy
export CONTINUUM_DOMAIN="continuum.yourdomain.com"
export CONTINUUM_ORIGIN="https://continuum.yourdomain.com"
export CONTINUUM_RP_ID="continuum.yourdomain.com"
export CONTINUUM_TRUST_PROXY_HEADERS=1
export CONTINUUM_CORS_ORIGINS="https://ledger.yourdomain.com,https://notes.yourdomain.com"

docker compose --profile caddy up -d --build
```

[Caddyfile](./Caddyfile) 已配置 `flush_interval -1` 以保证 `/v1/realtime` SSE 实时推送零缓冲，并自动开启 HSTS 与 TLS 续期。

---

## 方案 3：纯本机 / NAS Docker 运行（搭配本机或 Tailscale）

```bash
cd deploy
docker compose up -d --build
```

容器默认仅绑定 `127.0.0.1:8765` 并以非 root 用户运行，数据持久化在 `continuum_data` 卷的 `/data` 目录（内含 `vault/`、`auth/auth.db`、`backups/`）。

---

## 安全检查清单

- **不要把未加密的 HTTP 暴露到公网**：非 `localhost` 环境下浏览器会拒绝 WebAuthn Passkey 与 WebCrypto DPoP，且 Cookie 无法启用 `Secure`。
- **开启仅 Passkey 模式前**：至少绑定 1 个 Passkey，并将初始化时生成的 8 个一次性应急恢复码保存到离线密码管理器。
- **定期备份**：在管理台「认证与安全 → 备份与恢复」一键生成含全量 SHA-256 清单的 ZIP 快照并异地保存。
- **收敛 CORS**：公网部署时将 `CONTINUUM_CORS_ORIGINS` 设为你的前端 App 确切域名列表，而不是 `*`。
