/**
 * Local mock node: speaks the same protocol as src/node/agent.py.
 *   bun src/dev/mock-node.ts gpu|storage
 */
const role = (Bun.argv[2] === "storage" ? "storage" : "gpu") as "gpu" | "storage";
const url = process.env.MOCK_URL ?? "ws://127.0.0.1:8788/agent";
const secret = process.env.NODE_SECRET ?? "";
const id = process.env.MOCK_ID ?? (role === "gpu" ? "node1" : "node2");
const model = process.env.MOCK_MODEL ?? (role === "gpu" ? "meta-llama/Llama-Guard-2-8B" : "");

let util = 35;
let mem = 6200;
let temp = 52;
let requests = 0;
let promptTokens = 0;
let completionTokens = 0;
const counters = { promptTokens: 0, completionTokens: 0, requests: 0 };
const store = new Map<string, string>();
let hits = 0;
let lookups = 0;

const now = () => Date.now();
const ws = new WebSocket(url);

function send(obj: unknown) {
  try {
    ws.send(JSON.stringify(obj));
  } catch {
    /* link down */
  }
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

ws.addEventListener("open", () => {
  send({
    type: "hello",
    nodeId: id,
    role,
    secret,
    host: `mock-${role}`,
    meta: { mock: true, model },
  });
  console.log(`[mock:${id}] connected to ${url}`);
  setInterval(sendTelemetry, 1000);
});

ws.addEventListener("close", () => {
  console.log(`[mock:${id}] closed`);
  setTimeout(() => process.exit(0), 200);
});

ws.addEventListener("error", () => {
  console.error(`[mock:${id}] connection error`);
});

function sendTelemetry() {
  util = Math.max(3, Math.min(99, util + (Math.random() - 0.45) * 14));
  mem = Math.max(4200, Math.min(14800, mem + (Math.random() - 0.5) * 900));
  temp = Math.max(38, Math.min(84, temp + (Math.random() - 0.5) * 4));
  const data: Record<string, unknown> = {
    cpu: { percent: 18 + Math.random() * 55, cores: 4, load: [1.2, 1.4, 1.1] },
    mem: { usedMb: 9000 + Math.random() * 8000, totalMb: 29696 },
    disk: { usedGb: 12.4, freeGb: 7.6, totalGb: 20 },
    gpus:
      role === "gpu"
        ? [0, 1].map((i) => ({
            index: i,
            name: "Tesla T4",
            util: Math.max(2, util + (i ? -8 : 4)),
            memUsedMb: mem - i * 700,
            memTotalMb: 15360,
            tempC: temp + i,
            powerW: 45 + Math.random() * 20,
            clockMhz: 1590,
          }))
        : [],
    model: { name: model, ready: true },
    active: null,
    counters,
    session: { startedAt: Date.now() - 1000 * 60 * 42, limitSec: 43200 },
    vllm: role === "gpu" ? { running: 1, waiting: 0, kvCachePerc: 34 + Math.random() * 20 } : null,
  };
  if (role === "storage") {
    data.store = {
      entries: store.size,
      tokens: [...store.values()].reduce((a, v) => a + Math.ceil(v.length / 4), 0),
      hitRate: lookups ? hits / lookups : 0,
      opsPerSec: 1.5 + Math.random(),
    };
  }
  send({ type: "telemetry", data });
}

async function handleInfer(jid: string, args: any) {
  const maxTokens = Number(args.max_tokens ?? 32);
  const prompt = (args.messages ?? []).map((m: any) => m.content).join(" ");
  const words = (String(prompt).toLowerCase().includes("bread") ? "safe" : "unsafe\nS1,S2").split(" ");
  const startedAt = Date.now();
  for (let i = 0; i < Math.min(maxTokens, words.length * 2); i += 1) {
    send({ type: "chunk", id: jid, text: (i ? " " : "") + (words[i % words.length] ?? "safe") });
    send({
      type: "telemetry",
      data: {
        active: { jobId: jid, generated: i + 1, maxTokens, promptTokens: 42, startedAt },
        model: { name: model, ready: true },
      },
    });
    await sleep(70);
  }
  counters.requests += 1;
  counters.promptTokens += 42;
  counters.completionTokens += words.length;
  send({
    type: "result",
    id: jid,
    result: {
      text: words.join(" "),
      usage: { prompt_tokens: 42, completion_tokens: words.length, total_tokens: 42 + words.length },
    },
  });
}

ws.addEventListener("message", (ev) => {
  let frame: any;
  try {
    frame = JSON.parse(String(ev.data));
  } catch {
    return;
  }
  if (frame.type === "welcome") {
    console.log(`[mock:${id}] welcomed by hub`);
    return;
  }
  if (frame.type !== "op") return;
  const { id: jid, kind, args } = frame;

  if (kind === "infer") {
    void handleInfer(jid, args ?? {});
    return;
  }
  if (kind === "pack") {
    lookups += 1;
    const conv = String(args?.conversationId ?? "default");
    const rows = [...store.entries()].filter(([, v]) => true).slice(-6);
    const context = rows.length
      ? `Stored context (${rows.length} chunks, conv ${conv}):\n` + rows.map(([k, v]) => `- ${v.slice(0, 160)}`).join("\n")
      : "";
    if (context) hits += 1;
    send({ type: "result", id: jid, result: { context, tokens: Math.ceil(context.length / 4), budget: args?.budget ?? 0 } });
    return;
  }
  if (kind === "store.put") {
    const key = `c${store.size + 1}`;
    store.set(key, String(args?.content ?? ""));
    send({ type: "result", id: jid, result: { id: key, tokens: Math.ceil(String(args?.content ?? "").length / 4) } });
    return;
  }
  if (kind === "guard.plan") {
    const text = String(args?.text ?? "");
    const tokens = Math.ceil(text.length / 4);
    const cached = text.toLowerCase().includes("cached-sentinel") ? { safe: true, codes: [], hit: "exact" } : null;
    const chunks = cached
      ? []
      : [{ id: "chunk-0", offset: 0, text, tokens }];
    send({ type: "result", id: jid, result: { cached, chunks, hash: "mock-hash", total_tokens: tokens } });
    return;
  }
  if (kind === "guard.finish") {
    const chunks = (args?.chunks ?? []) as any[];
    const unsafe = chunks.some((c) => String(c.raw ?? "").toLowerCase().startsWith("unsafe"));
    const codes = unsafe ? ["S1", "S2"] : [];
    send({ type: "result", id: jid, result: { safe: !unsafe, codes, categories: codes, chunks: chunks.length, verdicts: 1 } });
    return;
  }
  if (kind === "search") {
    lookups += 1;
    const q = String(args?.query ?? "").toLowerCase();
    const found = [...store.entries()].filter(([, v]) => v.toLowerCase().includes(q.slice(0, 12))).slice(0, 3);
    if (found.length) hits += 1;
    send({ type: "result", id: jid, result: { hits: found.map(([k, v]) => ({ id: k, score: 0.8, content: v })) } });
    return;
  }
  send({ type: "result", id: jid, result: { ok: true, kind } });
});

void requests;
void promptTokens;
void completionTokens;
void now;
