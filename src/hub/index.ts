import { join } from "node:path";
import { GuardWorker } from "./guard";
import { Registry, type Conn } from "./registry";
import { Router } from "./router";
import { Store } from "./store";
import { startQuickTunnel, type TunnelHandle } from "./tunnel";
import type { TunnelState } from "./types";

const ROOT = join(import.meta.dir, "..", "..");
const GUI_PORT = Number(process.env.GUI_PORT ?? 8789);
const AGENT_PORT = Number(process.env.AGENT_PORT ?? 8788);
const SECRET = (process.env.NODE_SECRET ?? "").trim();
const STARTED = Date.now();

if (SECRET.length < 8) {
  console.error("[hub] NODE_SECRET missing or too short — set it in .env");
  process.exit(1);
}

const store = new Store(process.env.HUB_DB ?? "state/hub.db");
const reg = new Registry();
const router = new Router(store, reg);
const guard = new GuardWorker(store, reg);

let tunnel: TunnelState = { mode: "off", url: null, status: "disabled" };
let tunnelHandle: TunnelHandle | null = null;

/* ----------------------------------------------------------------- agent link */

const agentServer = Bun.serve({
  port: AGENT_PORT,
  hostname: "127.0.0.1",
  fetch(req, server) {
    const { pathname } = new URL(req.url);
    if (pathname === "/agent") {
      if (server.upgrade(req, { data: { nodeId: null as string | null } })) return;
      return new Response("websocket upgrade failed", { status: 400 });
    }
    if (pathname === "/healthz") return Response.json({ ok: true, service: "agent", uptimeMs: Date.now() - STARTED });
    return new Response("not found", { status: 404 });
  },
  websocket: {
    open() {},
    message(ws, raw) {
      const data = ws.data as { nodeId: string | null };
      let frame: any;
      try {
        frame = JSON.parse(typeof raw === "string" ? raw : new TextDecoder().decode(raw));
      } catch {
        return;
      }
      const conn = data.nodeId ? reg.get(data.nodeId) : undefined;

      if (!conn) {
        if (frame?.type !== "hello") {
          ws.close(4000, "hello required");
          return;
        }
        if (String(frame.secret ?? "") !== SECRET) {
          store.log("warn", `rejected ${frame.nodeId ?? "?"} (bad secret) from ${frame.host ?? "unknown"}`);
          ws.close(4003, "bad secret");
          return;
        }
        const id = String(frame.nodeId ?? "").trim() || `node-${Math.random().toString(16).slice(2, 8)}`;
        const conn2: Conn = {
          id,
          role: frame.role === "storage" ? "storage" : "gpu",
          socket: ws,
          host: String(frame.host ?? "unknown"),
          meta: (frame.meta ?? {}) as Record<string, unknown>,
          telemetry: { ts: Date.now() },
          connectedAt: Date.now(),
          lastFrame: Date.now(),
          pending: new Map(),
        };
        data.nodeId = id;
        reg.add(conn2);
        store.log("info", `node ${id} (${conn2.role}) connected · ${conn2.host}`);
        try {
          ws.send(JSON.stringify({ type: "welcome", nodeId: id, hubTime: Date.now() }));
        } catch {
          /* ignore */
        }
        return;
      }

      conn.lastFrame = Date.now();
      switch (frame.type) {
        case "telemetry":
          conn.telemetry = { ...(frame.data ?? {}), ts: Date.now() };
          break;
        case "chunk":
          reg.touchChunk(conn, String(frame.id), String(frame.text ?? ""));
          break;
        case "result":
          reg.settleResult(conn, String(frame.id), frame.result);
          break;
        case "error":
          reg.settleError(conn, String(frame.id), String(frame.message ?? "node error"));
          break;
        case "pong":
          break;
        default:
          break;
      }
    },
    close(ws) {
      const data = ws.data as { nodeId: string | null };
      if (!data.nodeId) return;
      reg.remove(data.nodeId, ws);
      store.log("warn", `node ${data.nodeId} disconnected`);
    },
  },
});

/* ------------------------------------------------------------------- snapshot */

function snapshot() {
  const totals = store.totals();
  return {
    ts: Date.now(),
    uptimeMs: Date.now() - STARTED,
    pid: process.pid,
    tunnel,
    nodes: reg.snapshot(),
    models: reg.models(),
    ledger: store.ledgerToday(),
    ledgerHistory: store.ledgerAll(12),
    totals,
    usage: store.usageSummary(),
    jobs: router.snapshot(),
    guardJobs: guard.snapshot(),
    guardRecent: guard.recent.slice(0, 6),
    recentJobs: router.recent.slice(0, 8),
    events: store.recentEvents(50),
    config: {
      model: process.env.MODEL ?? "",
      node1: process.env.NODE1_SLUG ?? "",
      node2: process.env.NODE2_SLUG ?? "",
      budget: Number(process.env.CTX_BUDGET ?? 6000),
      guiPort: GUI_PORT,
      agentPort: AGENT_PORT,
      db: process.env.HUB_DB ?? "state/hub.db",
    },
  };
}

function sse(req: Request): Response {
  const enc = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      const send = () => {
        try {
          controller.enqueue(enc.encode(`event: state\ndata: ${JSON.stringify(snapshot())}\n\n`));
        } catch {
          /* client gone */
        }
      };
      send();
      const timer = setInterval(send, 1000);
      req.signal.addEventListener("abort", () => {
        clearInterval(timer);
        try {
          controller.close();
        } catch {
          /* already closed */
        }
      });
    },
  });
  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    },
  });
}

function ndjson(gen: (push: (obj: unknown) => void) => Promise<void>): Response {
  const enc = new TextEncoder();
  return new Response(
    new ReadableStream({
      async start(controller) {
        const push = (obj: unknown) => {
          try {
            controller.enqueue(enc.encode(`${JSON.stringify(obj)}\n`));
          } catch {
            /* client gone */
          }
        };
        try {
          await gen(push);
        } catch (err) {
          push({ type: "error", message: (err as Error).message });
        } finally {
          try {
            controller.close();
          } catch {
            /* already closed */
          }
        }
      },
    }),
    { headers: { "Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-cache" } },
  );
}

function sseChat(gen: (push: (obj: unknown) => void) => Promise<void>): Response {
  const enc = new TextEncoder();
  return new Response(
    new ReadableStream({
      async start(controller) {
        const push = (obj: unknown) => {
          try {
            controller.enqueue(enc.encode(`data: ${JSON.stringify(obj)}\n\n`));
          } catch {
            /* client gone */
          }
        };
        try {
          await gen(push);
        } catch (err) {
          push({ error: { message: (err as Error).message, type: "hub_error" } });
        } finally {
          try {
            controller.enqueue(enc.encode("data: [DONE]\n\n"));
            controller.close();
          } catch {
            /* already closed */
          }
        }
      },
    }),
    {
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
      },
    },
  );
}

/* ------------------------------------------------------------------- handlers */

async function handleChat(req: Request): Promise<Response> {
  const body: any = await req.json().catch(() => ({}));
  const prompt = String(body.prompt ?? "").trim();
  if (!prompt) return Response.json({ error: "prompt required" }, { status: 400 });
  const conversationId = String(body.conversationId ?? "gui");
  const model = String(body.model ?? "");
  return ndjson(async (push) => {
    let text = "";
    const result = await router.complete({
      messages: [{ role: "user", content: prompt }],
      conversationId,
      model,
      onChunk: (t) => {
        text += t;
        push({ type: "delta", text: t });
      },
    });
    push({
      type: "done",
      text: result.text || text,
      usage: result.usage,
      node: result.nodeId,
      packed: result.packed,
      elapsedMs: result.elapsedMs,
    });
  });
}

async function handleGuard(req: Request): Promise<Response> {
  const body: any = await req.json().catch(() => ({}));
  const text = String(body.text ?? "").trim();
  if (!text) return Response.json({ error: "text required" }, { status: 400 });
  return ndjson(async (push) => {
    const result = await guard.run({
      text,
      conversationId: String(body.conversationId ?? "moderation"),
      onPhase: (phase) => push({ type: "phase", ...phase }),
    });
    push({ type: "done", result });
  });
}

/** OpenAI-compatible moderations endpoint backed by the two-node guard pipeline. */
async function handleModerations(req: Request): Promise<Response> {
  const body: any = await req.json().catch(() => ({}));
  const input = body.input;
  const items: string[] = Array.isArray(input) ? input.map(String) : [String(input ?? "")];
  if (!items.length || !items[0].trim()) {
    return Response.json({ error: { message: "input required" } }, { status: 400 });
  }
  const model = String(body.model ?? process.env.MODEL ?? "llama-guard-2-8b");
  try {
    const results = [];
    for (const text of items) {
      const r = await guard.run({ text, conversationId: String(body.user ?? "moderation") });
      const categories: Record<string, boolean> = {};
      for (const c of r.categories) categories[c.code] = true;
      results.push({
        flagged: !r.safe,
        categories,
        category_scores: Object.fromEntries(Object.keys(categories).map((k) => [k, 1])),
        details: r.categories,
        cached: r.cached,
        chunks: r.chunks,
        usage: r.gpuTokens,
      });
    }
    return Response.json({ id: `modr-${crypto.randomUUID().slice(0, 12)}`, model, results });
  } catch (err) {
    return Response.json({ error: { message: (err as Error).message } }, { status: 503 });
  }
}

async function handleOpenAI(req: Request): Promise<Response> {
  const body: any = await req.json().catch(() => ({}));
  const messages = Array.isArray(body.messages) ? body.messages : [];
  if (!messages.length) return Response.json({ error: { message: "messages required" } }, { status: 400 });
  const conversationId = String(
    req.headers.get("x-conversation-id") ?? body.conversation_id ?? body.user ?? "api",
  );
  const id = `chatcmpl-${crypto.randomUUID().slice(0, 12)}`;
  const created = Math.floor(Date.now() / 1000);
  const model = String(body.model ?? process.env.MODEL ?? "guard");

  if (!body.stream) {
    try {
      const result = await router.complete({
        messages,
        model,
        maxTokens: Number(body.max_tokens ?? 512),
        temperature: Number(body.temperature ?? 0),
        conversationId,
      });
      return Response.json({
        id,
        object: "chat.completion",
        created,
        model,
        choices: [
          { index: 0, message: { role: "assistant", content: result.text }, finish_reason: "stop" },
        ],
        usage: result.usage,
        hub: { node: result.nodeId, packed: result.packed, elapsed_ms: result.elapsedMs },
      });
    } catch (err) {
      return Response.json({ error: { message: (err as Error).message } }, { status: 503 });
    }
  }

  return sseChat(async (push) => {
    push({
      id,
      object: "chat.completion.chunk",
      created,
      model,
      choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }],
    });
    await router.complete({
      messages,
      model,
      maxTokens: Number(body.max_tokens ?? 512),
      temperature: Number(body.temperature ?? 0),
      conversationId,
      onChunk: (t) =>
        push({
          id,
          object: "chat.completion.chunk",
          created,
          model,
          choices: [{ index: 0, delta: { content: t }, finish_reason: null }],
        }),
    });
    push({ id, object: "chat.completion.chunk", created, model, choices: [{ index: 0, delta: {}, finish_reason: "stop" }] });
  });
}

/* ----------------------------------------------------------------- auto start */

let starting = false;

/** Dashboard button: push every enabled node through the launcher. */
async function handleStart(req: Request): Promise<Response> {
  const origin = req.headers.get("origin");
  if (origin && !/^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(origin)) {
    return Response.json({ ok: false, error: "cross-origin start refused" }, { status: 403 });
  }
  if (starting) {
    return Response.json({ ok: false, running: true, error: "a start is already in progress" }, { status: 409 });
  }
  starting = true;
  store.log("info", "dashboard requested a cluster start");
  try {
    const proc = Bun.spawn(["bun", join(ROOT, "src", "launch.ts"), "push"], {
      cwd: ROOT,
      stdout: "pipe",
      stderr: "pipe",
      env: { ...process.env },
    });
    const timer = setTimeout(() => proc.kill(), 180_000);
    const [out, err] = await Promise.all([
      new Response(proc.stdout as ReadableStream).text(),
      new Response(proc.stderr as ReadableStream).text(),
    ]);
    const code = await proc.exited;
    clearTimeout(timer);
    const output = `${out}${err}`.trim();
    store.log(code === 0 ? "info" : "warn", `start finished · exit ${code}`);
    return Response.json({ ok: code === 0, code, output: output.slice(-4000) });
  } catch (error) {
    store.log("error", `start failed: ${(error as Error).message}`);
    return Response.json({ ok: false, error: (error as Error).message }, { status: 500 });
  } finally {
    starting = false;
  }
}

async function handleGui(req: Request): Promise<Response> {
  const { pathname } = new URL(req.url);

  if (pathname === "/" || pathname === "/index.html") {
    return new Response(Bun.file(join(ROOT, "src", "gui", "index.html")), {
      headers: { "Content-Type": "text/html; charset=utf-8" },
    });
  }
  if (pathname === "/app.js") {
    return new Response(Bun.file(join(ROOT, "src", "gui", "app.js")), {
      headers: { "Content-Type": "text/javascript; charset=utf-8" },
    });
  }
  if (pathname === "/app.css") {
    return new Response(Bun.file(join(ROOT, "src", "gui", "app.css")), {
      headers: { "Content-Type": "text/css; charset=utf-8" },
    });
  }
  if (pathname === "/api/health") {
    return Response.json({
      ok: true,
      pid: process.pid,
      uptimeMs: Date.now() - STARTED,
      tunnel,
      agentUrl: `ws://127.0.0.1:${AGENT_PORT}/agent`,
    });
  }
  if (pathname === "/api/state") return Response.json(snapshot());
  if (pathname === "/api/stream") return sse(req);
  if (pathname === "/api/chat" && req.method === "POST") return handleChat(req);
  if (pathname === "/api/guard" && req.method === "POST") return handleGuard(req);
  if (pathname === "/v1/moderations" && req.method === "POST") return handleModerations(req);
  if (pathname === "/v1/models") {
    const models = reg.models().filter((m) => m.role === "gpu");
    return Response.json({
      object: "list",
      data: models.map((m) => ({
        id: m.model || "unknown",
        object: "model",
        owned_by: m.nodeId,
        created: 0,
      })),
    });
  }
  if (pathname === "/v1/chat/completions" && req.method === "POST") return handleOpenAI(req);
  if (pathname === "/api/start" && req.method === "POST") return handleStart(req);
  if (pathname === "/api/shutdown" && req.method === "POST") {
    store.log("warn", "shutdown requested");
    tunnelHandle?.stop();
    setTimeout(() => process.exit(0), 200);
    return Response.json({ ok: true });
  }
  return new Response("not found", { status: 404 });
}

const guiServer = Bun.serve({ port: GUI_PORT, hostname: "127.0.0.1", fetch: handleGui });

/* --------------------------------------------------------------------- tunnel */

const fixedUrl = (process.env.HUB_PUBLIC_URL ?? "").trim();
if (fixedUrl) {
  tunnel = { mode: "fixed", url: fixedUrl, status: "up", since: STARTED };
  store.log("info", `using fixed public URL ${fixedUrl} (cloudflared skipped)`);
} else {
  tunnelHandle = await startQuickTunnel(
    `http://127.0.0.1:${AGENT_PORT}`,
    (level, msg) => store.log(level, msg),
    (url) => {
      tunnel = { mode: "quick", url, status: "up", since: Date.now() };
      console.log(`[hub] tunnel ${url}`);
    },
  );
  if (!tunnelHandle) {
    tunnel = { mode: "off", url: null, status: "error", detail: "cloudflared unavailable" };
  } else {
    tunnel = { ...tunnelHandle.state, status: tunnelHandle.state.status };
  }
}

setInterval(() => {
  for (const id of reg.sweepStale(30_000)) store.log("warn", `node ${id} timed out (no frames for 30s)`);
}, 5_000);

console.log(`[hub] dashboard  http://127.0.0.1:${GUI_PORT}`);
console.log(`[hub] agent ws   ws://127.0.0.1:${AGENT_PORT}/agent`);
console.log(`[hub] model      ${process.env.MODEL ?? "(unset)"}`);
console.log(`[hub] node1      ${process.env.NODE1_SLUG ?? "(unset)"}`);
console.log(`[hub] node2      ${process.env.NODE2_SLUG ?? "(unset)"}`);
store.log("info", `hub started on ${GUI_PORT}/${AGENT_PORT}`);

void guiServer;
