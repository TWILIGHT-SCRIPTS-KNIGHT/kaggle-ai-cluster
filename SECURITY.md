# Security

## Secrets this project uses

| Secret | Where it lives | Notes |
| --- | --- | --- |
| `KAGGLE_API_TOKEN`, `KAGGLE_API_TOKEN_2` | `.env` (gitignored) | Bearer tokens; grant notebook push/status on your account |
| `NODE_SECRET` | `.env` + inside each generated notebook | Shared secret for `/agent`; rotate by editing `.env` and repushing |

`.env` is excluded from git, never logged, and never sent anywhere except `www.kaggle.com` (tokens) and your own tunnel (node secret).

## Exposure model

- The hub listens on two loopback ports. The tunnel is created by `cloudflared` **from your PC to Cloudflare**, exposing only the agent port (`:8788`) at a random `*.trycloudflare.com` hostname.
- Anyone with the hostname can attempt a connection, so `/agent` requires `NODE_SECRET` before any frame is accepted, and rejects mismatches with a close code.
- The dashboard and the OpenAI-compatible API (`:8789`) are bound to `127.0.0.1` and are not tunnelled.
- Notebooks hold the node secret in their source. Keep those notebooks **private** on Kaggle.

## Recommended practices

1. Put the tokens in `.env` only — never in chat, issues, screenshots, or a commit. If a token has been pasted somewhere public, rotate it at `kaggle.com/settings/api`.
2. Generate `NODE_SECRET` with at least 32 random hex characters (`openssl rand -hex 16`).
3. Prefer a **named Cloudflare Tunnel** or a static ngrok domain (`HUB_PUBLIC_URL`) over quick tunnels for anything long-lived; you then control the hostname and can put Access in front of it.
4. Stop the hub with `bun run down` when you are done — that closes the tunnel with it.
5. Audit `bun run status` occasionally: it shows which token lane each notebook used.

## Reporting

This is a personal tool with no hosted service. For a vulnerability in the code
itself, open a private security advisory on the GitHub repository rather than a
public issue, and include reproduction steps.
