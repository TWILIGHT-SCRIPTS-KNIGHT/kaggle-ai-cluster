# Kaggle AI Cluster

**Run several free Kaggle notebooks as one small AI cluster, controlled from your own PC.**

A local hub (Bun, zero npm dependencies) links your Kaggle notebooks through a single outbound tunnel, keeps a live hardware/progress dashboard in the browser, spreads work across token lanes, and treats a spare CPU notebook as a real worker — context store, tokenizer, verdict cache and aggregation — instead of a dumb bucket.

![status](https://img.shields.io/badge/status-experimental-orange)
![runtime](https://img.shields.io/badge/runtime-Bun%201.1%2B-black)
![deps](https://img.shields.io/badge/npm%20deps-0-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)

---

## Why

Kaggle hands out free GPU sessions (12 h per session, ~30 GPU-hours a week, 2 concurrent GPU commits) but no way to *use* them like a service: no inbound ports, random hosts, sessions that vanish. This project turns them into:

- a **chat box** where every notebook you own is a selectable model,
- an **OpenAI-compatible API** (`/v1/models`, `/v1/chat/completions`, `/v1/moderations`) on `127.0.0.1`,
- a **live dashboard** with per-GPU utilisation, VRAM, temperature, power, token throughput, request progress and session countdowns,
- a **CPU worker node** that does the cheap work (tokenising, chunking, caching, aggregating) so GPU tokens are spent only where they matter.

## How it works

```
Your PC — 127.0.0.1
┌──────────────────────────────────────────────────────────────┐
│  hub                                                            │
│   :8789  dashboard + OpenAI-compatible API   (loopback only)    │
│   :8788  /agent WebSocket endpoint           (only exposed)     │
│  cloudflared quick tunnel → https://<name>.trycloudflare.com    │
└──────────────────────────────────────────────────────────────┘
        ▲  outbound WebSocket          ▲  outbound WebSocket
        │  (telemetry + jobs)          │  (telemetry + store ops)
┌───────────────┐              ┌──────────────────────────────┐
│ node 1 · GPU  │              │ node 2 · CPU (storage/worker)│
│ your model    │              │ chunk store + tokenizer +    │
│ (vLLM, etc.)  │              │ verdict cache + aggregation  │
│ burns quota   │              │ no GPU quota                 │
└───────────────┘              └──────────────────────────────┘
```

Notebooks **dial out**, so there is exactly one tunnel, created on your machine, and no port forwarding. The hub knows the public URL *before* it pushes a notebook, so the URL is baked into the generated source — no copy-pasting endpoints every session.

## Features

- **Multi-model chat** — every connected `role: gpu` notebook appears in one dropdown and in `/v1/models`; explicit `model` routing with least-busy fallback. The chat path is raw passthrough (no filter inserted).
- **Real-time monitoring** — 1 Hz telemetry: GPU util / VRAM / temp / power / clocks, CPU / RAM / disk, vLLM engine counters when present, per-request progress, token ledger, session countdown, tunnel health.
- **CPU worker, not a bucket** — exact token counts (tiktoken), sentence-boundary chunking, exact + semantic verdict cache, S1–S14 taxonomy aggregation, context packing with a token budget, durable mirroring to SQLite.
- **Two token lanes** — a primary and a backup Kaggle token; automatic failover on `401/403`, and per-node token selection via `nodes.json`.
- **Ordered startup** — `bun run start` queues storage first, waits until it actually dials in, then the model node.
- **Zero npm dependencies** — Bun's built-in HTTP server, WebSocket, SQLite and test runner; the GUI is one static page, no build step.
- **Never overwrites your work** — GPU notebooks are *attached*: the launcher writes a paste-in cell instead of replacing your notebook, unless you pass `--overwrite`.

## Requirements

- [Bun](https://bun.sh) 1.1+ on the machine that will run the hub (Windows, macOS or Linux).
- A Kaggle account with an API token (`kaggle.com/settings/api`) and, for GPU sessions, a verified phone number.
- Internet access on both sides. `cloudflared` is downloaded automatically on first run.

## Quick start

```bash
git clone https://github.com/TWILIGHT-SCRIPTS-KNIGHT/kaggle-ai-cluster
cd kaggle-ai-cluster
cp .env.example .env      # add KAGGLE_API_TOKEN (+ KAGGLE_API_TOKEN_2), set NODE_SECRET
bun install               # no dependencies, just validates the setup

# Windows: double-click start.cmd, or:
bun run up                # hub + tunnel, prints dashboard + agent URLs
bun run start             # node 2 (storage) first, then node 1 (model)
```

Open `http://127.0.0.1:8789`, pick a model, chat. `bun run status` prints models, nodes, jobs, ledger and Kaggle session states.

### GPU plan (T4 ×2 first, single GPU later)

Kaggle's `NvidiaTeslaT4` accelerator is delivered as a **T4 ×2 machine** (2 × 16 GB). Quota is billed per clock hour, not per card, so using both T4s costs the same as using one — the second card buys VRAM and throughput, not extra hours.

```bash
bun run start                 # nodes.json says gpus: 2  → --tensor-parallel-size 2
bun run push node1 --gpus=1   # plan a single-card run   → --tensor-parallel-size 1
```

On a single card, an 8B model fits in bf16 (~16 GB) but leaves little room for KV cache; use `--max-model-len 8192` and `--gpu-memory-utilization 0.92`, or 4-bit quantisation.

### HuggingFace token (gated models)

`meta-llama/*` weights are gated. Instead of downloading for minutes and then failing, node 1 **refuses to start** and prints a banner when no token is present:

1. `huggingface.co/settings/tokens` → **New token** (read scope).
2. Accept the license on the model page (e.g. `huggingface.co/meta-llama/Meta-Llama-Guard-2-8B`).
3. Kaggle → open the notebook → **Add-ons → Secrets** → **New secret**, label `HF_TOKEN`, value `hf_…`, and attach it to that notebook.
4. Re-run the cell (`Save & Run All`).

`HUGGING_FACE_HUB_TOKEN` works too. For an ungated model set `"requires_hf_token": false` on that node in `nodes.json`.

### Comparing 2 cards vs 1 card

Every request is recorded in the `usage` table with the card count, so the two runs are directly comparable:

```bash
bun run compare    # gpus | requests | out tokens | avg tok/s | best tok/s | VRAM free at request
```

Run the T4 ×2 configuration, send traffic, then `bun run push node1 --gpus=1 --overwrite`, send the same traffic, and compare. Quota is identical either way — the difference is tokens/s and VRAM headroom.

### Adding another notebook

Any notebook you own can become a backend. Append it to `nodes.json`:

```json
{
  "id": "node3",
  "slug": "yourname/your-model",
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "role": "gpu",
  "order": 3,
  "token": "KAGGLE_API_TOKEN_2",
  "serve_cmd": "python -m vllm.entrypoints.openai.api_server --model meta-llama/Llama-3.1-8B-Instruct --port 8000"
}
```

`bun run push node3` writes `notebooks/node3_agent_cell.py`; paste it as one cell, Save & Run All, and it appears in the chat dropdown.

## Configuration

`.env` (gitignored, never committed):

| Key | Meaning |
| --- | --- |
| `KAGGLE_API_TOKEN` | Primary Kaggle API token (`KGAT_…`, sent as a Bearer token) |
| `KAGGLE_API_TOKEN_2` | Backup lane; used on 401/403 and by any node naming it |
| `KAGGLE_USERNAME` | Your Kaggle handle (owner part of every slug) |
| `NODE_SECRET` | Shared secret every node presents to `/agent` |
| `MODEL` / `SERVE_CMD` / `SERVE_PORT` | Default model and server command for GPU nodes |
| `CTX_WINDOW` / `CTX_BUDGET` / `CHUNK_TOKENS` | Context window, packing budget, moderation chunk size |
| `HUB_PUBLIC_URL` | Optional fixed public URL (named tunnel / static domain); empty = quick tunnel |
| `START_WAIT` | Seconds `bun run start` waits for a node to dial in (default 900) |

## Commands

| Command | What it does |
| --- | --- |
| `bun run up` | Start hub + tunnel; prints dashboard and agent URLs |
| `bun run start [id…]` | Start nodes in `order`, waiting for each to connect |
| `bun run push node2` | Generate + push a notebook |
| `bun run push node1` | Write the paste-in agent cell (never overwrites) |
| `bun run push node1 --overwrite` | Replace that notebook entirely (**destructive**) |
| `bun run status` | Models, nodes, jobs, ledger, Kaggle session states |
| `bun run down` | Stop the hub and close the tunnel |
| `bun run demo` | Local demo: hub + two mock nodes, no Kaggle quota |

## Wire protocol

One WebSocket per node to `/agent`, JSON frames:

```
node → hub   hello{nodeId, role, secret, host, meta}
node → hub   telemetry{data}                      every 1 s
hub  → node  op{id, kind, args}                   infer | store.* | search | pack | compact
                                                  guard.plan | guard.finish
node → hub   chunk{id, text} · result{id, result} · error{id, message}
```

Slow-tunnel friendly by design: WebSocket instead of SSE (Cloudflare Quick Tunnels do not support SSE), 15 s keepalives, idle-timeout per job, automatic reconnect with exponential backoff on the notebook side.

## Repository layout

```
src/hub/        hub: index (servers), router, guard worker, registry, store, tunnel, kaggle
src/gui/        dashboard (static HTML/CSS/JS, no build step)
src/node/       agent.py — the code that runs inside each notebook
src/launch.ts   CLI: up · start · push · status · down
src/dev/        mock nodes + demo cluster
nodes.json      the notebooks you own, their models, order and token lanes
```

## Security notes

- `.env` holds both Kaggle tokens and the node secret; it is gitignored. Nothing is logged or sent to a third party.
- The quick tunnel is public. Only the agent port is tunnelled, and every node must present `NODE_SECRET`; the dashboard and API stay bound to loopback.
- Rotate `NODE_SECRET` (and repush notebooks) if it leaks. Rotate tokens at `kaggle.com/settings/api` if they were ever pasted into a chat or commit.

See [SECURITY.md](SECURITY.md).

## Limitations

- Kaggle caps a session at **12 h** and a GPU account at roughly **30 GPU-hours/week**, with **2 concurrent GPU commits**. A CPU-only notebook draws no GPU quota — that is why the worker node is CPU.
- A hub restart changes the quick-tunnel hostname, so notebooks must be repushed (or set `HUB_PUBLIC_URL` to a fixed hostname).
- Quick Tunnels have no uptime guarantee and a 200 in-flight request cap.
- This is a personal-scale tool: no multi-user auth, no billing, no horizontal scheduling beyond least-busy node selection.
- Use it within Kaggle's terms; it is not affiliated with or endorsed by Kaggle or Google.

## License

MIT — see [LICENSE](LICENSE).

Built for people who would rather use their free GPU hours than admire them.
