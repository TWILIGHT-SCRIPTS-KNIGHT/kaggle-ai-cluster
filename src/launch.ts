import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { hasCredentials, kernelStatus, pushKernel } from "./hub/kaggle";

const ROOT = join(import.meta.dir, "..");
const HUB = process.env.HUB_LOCAL ?? "http://127.0.0.1:8789";

export interface NodeSpec {
  id: string;
  slug: string;
  model?: string;
  /** Env var holding the Kaggle token for this node, e.g. KAGGLE_API_TOKEN_2. Falls back to the primary. */
  token?: string;
  /** Startup order: lower starts first (storage before the model). */
  order?: number;
  /** Kaggle accelerator, e.g. NvidiaTeslaT4 (delivered as a T4 x2 machine). */
  machine_shape?: string;
  /** How many of the machine's GPUs this node should actually use (1 or 2). */
  gpus?: number;
  /** Gated HF models need HF_TOKEN in the Kaggle session; the agent aborts fast without it. */
  requires_hf_token?: boolean;
  /** Kaggle-hosted weights (owner/model/framework/variation) — downloaded with kagglehub, no HF token. */
  kaggle_model?: string;
  /** When true and no serve_cmd is set, the agent starts vLLM itself with the right tensor-parallel size. */
  autoserve?: boolean;
  role?: "gpu" | "storage";
  enable_gpu?: boolean;
  attach_only?: boolean;
  /** Skipped by plan/push/status — use it to park a node without deleting it from the file. */
  disabled?: boolean;
  title?: string;
  serve_cmd?: string;
  serve_port?: number;
}

const argv = process.argv.slice(2);
const flags = new Set(argv.filter((a) => a.startsWith("--")));
const positional = argv.filter((a) => !a.startsWith("--"));
const cmd = positional[0] ?? "up";

const dim = (s: string) => `\x1b[2m${s}\x1b[0m`;
const bold = (s: string) => `\x1b[1m${s}\x1b[0m`;
const green = (s: string) => `\x1b[32m${s}\x1b[0m`;
const red = (s: string) => `\x1b[31m${s}\x1b[0m`;
const yellow = (s: string) => `\x1b[33m${s}\x1b[0m`;

function loadNodes(): NodeSpec[] {
  const path = join(ROOT, "nodes.json");
  if (existsSync(path)) {
    try {
      const parsed = JSON.parse(readFileSync(path, "utf8"));
      if (Array.isArray(parsed?.nodes) && parsed.nodes.length) return parsed.nodes as NodeSpec[];
    } catch (err) {
      console.log(red(`nodes.json is invalid: ${(err as Error).message}`));
    }
  }
  return [
    {
      id: "node1",
      slug: process.env.NODE1_SLUG ?? "twilightznightz/meta-llama-guard-2-8b",
      model: process.env.MODEL ?? "meta-llama/Llama-Guard-2-8B",
      role: "gpu",
      attach_only: true,
    },
    {
      id: "node2",
      slug: process.env.NODE2_SLUG ?? "twilightznightz/kaggle-ai-context-store",
      role: "storage",
      enable_gpu: false,
    },
  ];
}

/** `--gpus=1` overrides nodes.json without editing it. */
const gpusFlag = argv.find((a) => a.startsWith("--gpus="))?.split("=")[1];

interface GpuPlan {
  shape: string;
  gpus: number;
  tp: number;
}

function gpuPlan(spec: NodeSpec): GpuPlan {
  const requested = Number(gpusFlag ?? spec.gpus ?? 2);
  const gpus = Math.max(1, Math.min(2, Number.isFinite(requested) ? requested : 2));
  return { shape: spec.machine_shape ?? "NvidiaTeslaT4", gpus, tp: gpus };
}

/** vLLM command derived from the card count: tp=2 with two T4s, tp=1 (tighter memory) with one. */
function defaultServeCmd(spec: NodeSpec): string {
  const plan = gpuPlan(spec);
  const ctx = Number(process.env.CTX_WINDOW ?? (spec.kaggle_model ? 4096 : 8192));
  const port = Number(process.env.SERVE_PORT ?? 8000);
  const util = plan.gpus > 1 ? 0.9 : 0.92;
  const flags =
    `--tensor-parallel-size ${plan.tp} --max-model-len ${ctx} ` +
    `--gpu-memory-utilization ${util} --port ${port}`;
  // Only install when something is actually missing: -U vllm pulls gigabytes and
  // costs minutes of GPU session time on every boot.
  const deps = spec.kaggle_model ? "vllm,kagglehub" : "vllm";
  const install = deps.split(",").join(" ");
  const ensure = `(python -c "import ${deps}" 2>/dev/null || pip install -q ${install})`;
  if (spec.kaggle_model) {
    // Kaggle-hosted weights: kagglehub downloads them with the session's own API token.
    return (
      `${ensure} && ` +
      `M=$(python -c "import kagglehub;print(kagglehub.model_download('${spec.kaggle_model}'))") && ` +
      `python -m vllm.entrypoints.openai.api_server --model "$M" ` +
      `--served-model-name ${spec.model || "guard"} ${flags}`
    );
  }
  const model = spec.model || "meta-llama/Llama-Guard-2-8B";
  return (
    `bash -lc "${ensure} && python -m vllm.entrypoints.openai.api_server ` +
    `--model ${model} ${flags}"`
  );
}

function resolveServeCmd(spec: NodeSpec): string {
  // Per-node command wins, then the node's own derived command, and only then the
  // global SERVE_CMD env default — a stale global must not override autoserve.
  const perNode = (spec.serve_cmd ?? "").trim();
  if (perNode) return perNode;
  if (spec.autoserve) return defaultServeCmd(spec);
  return (process.env.SERVE_CMD ?? "").trim();
}

function gpuSummary(spec: NodeSpec): string {
  const plan = gpuPlan(spec);
  const serve = resolveServeCmd(spec);
  const staleGlobal = !spec.serve_cmd && !spec.autoserve && process.env.SERVE_CMD;
  void staleGlobal;
  return (
    `\n${dim("accelerator")}  ${plan.shape} · ${plan.gpus} GPU(s) · tensor-parallel ${plan.tp}\n` +
    (serve
      ? dim(`  serve: ${serve.replace(/^bash -lc "?/, "").replace(/"$/, "")}\n`)
      : dim("  serve: (none — the notebook must already expose an OpenAI-compatible server)\n")) +
    dim(`  quota: Kaggle bills 1 GPU-hour per clock hour whether you use 1 or 2 T4s — same price, more VRAM\n`)
  );
}

/** Kaggle allows two batch GPU sessions, so a second GPU node only ever fights the first. */
function gpuOwner(specs: NodeSpec[]): NodeSpec | undefined {
  return specs.find((s) => (s.role ?? "gpu") === "gpu" && s.enable_gpu !== false);
}

/** nodes.json sorted by `order` minus parked nodes — the CPU worker must be up before the model node. */
function orderedNodes(): NodeSpec[] {
  return loadNodes()
    .filter((n) => !n.disabled)
    .sort((a, b) => (a.order ?? 99) - (b.order ?? 99));
}

async function health(): Promise<any | null> {
  try {
    const res = await fetch(`${HUB}/api/health`, { signal: AbortSignal.timeout(2000) });
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

async function snapshot(): Promise<any | null> {
  try {
    const res = await fetch(`${HUB}/api/state`, { signal: AbortSignal.timeout(2500) });
    return res.ok ? await res.json() : null;
  } catch {
    return null;
  }
}

async function waitForHub(seconds = 150): Promise<any | null> {
  const until = Date.now() + seconds * 1000;
  let last: any = null;
  while (Date.now() < until) {
    last = await health();
    if (last?.tunnel?.url) return last;
    if (last && last.tunnel?.status === "error") return last;
    await Bun.sleep(1200);
  }
  return last;
}

function toAgentUrl(publicUrl: string): string {
  const base = publicUrl.replace(/\/+$/, "").replace(/\/agent$/, "");
  if (/^wss?:/i.test(base)) return `${base}/agent`;
  if (/^https:/i.test(base)) return `${base.replace(/^https:/, "wss:")}/agent`;
  return `${base.replace(/^http:/, "ws:")}/agent`;
}

function agentConfig(spec: NodeSpec, agentUrl: string, secret: string): Record<string, unknown> {
  const role = spec.role ?? "gpu";
  const base = {
    hub_url: agentUrl,
    node_id: spec.id,
    role,
    secret,
    model: spec.model ?? "",
    session_hours: 12,
  };
  if (role === "storage") {
    return {
      ...base,
      serve_port: 0,
      serve_cmd: "",
      store_path: "/kaggle/working/context_store.db",
      embeddings: true,
    };
  }
  const plan = gpuPlan(spec);
  return {
    ...base,
    gpus: plan.gpus,
    requires_hf_token: spec.requires_hf_token ?? true,
    serve_port: spec.serve_port ?? Number(process.env.SERVE_PORT ?? 8000),
    serve_cmd: resolveServeCmd(spec),
    ctx_window: Number(process.env.CTX_WINDOW ?? 8192),
  };
}

/** Emits a Python literal (True/False/None), not JSON — the cell is Python. */
function pyLiteral(value: unknown, indent = 0): string {
  const pad = "  ".repeat(indent + 1);
  const close = "  ".repeat(indent);
  if (value === null || value === undefined) return "None";
  if (typeof value === "boolean") return value ? "True" : "False";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "None";
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) {
    if (!value.length) return "[]";
    return `[\n${value.map((v) => pad + pyLiteral(v, indent + 1)).join(",\n")}\n${close}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>);
  if (!entries.length) return "{}";
  return `{\n${entries.map(([k, v]) => `${pad}${JSON.stringify(k)}: ${pyLiteral(v, indent + 1)}`).join(",\n")}\n${close}}`;
}

function buildNotebook(config: Record<string, unknown>, agentSource: string): string {
  const source = `# generated by launch.ts — edit src/node/agent.py, not this file\nCONFIG = ${pyLiteral(
    config,
  )}\n\n${agentSource}`;
  const lines = source.split("\n").map((line, i, all) => (i === all.length - 1 ? line : `${line}\n`));
  return JSON.stringify({
    cells: [
      {
        cell_type: "code",
        execution_count: null,
        metadata: { tags: ["cluster-agent"] },
        outputs: [],
        source: lines,
      },
    ],
    metadata: {
      kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      language_info: { name: "python", version: "3.11" },
    },
    nbformat: 4,
    nbformat_minor: 5,
  });
}

function writeArtifacts(spec: NodeSpec, config: Record<string, unknown>) {
  const dir = join(ROOT, "notebooks");
  mkdirSync(dir, { recursive: true });
  const agentSource = readFileSync(join(ROOT, "src", "node", "agent.py"), "utf8");
  const nb = buildNotebook(config, agentSource);
  writeFileSync(join(dir, `${spec.id}.ipynb`), nb);
  const cell = `# Paste as ONE cell in https://www.kaggle.com/code/${spec.slug}\nCONFIG = ${pyLiteral(
    config,
  )}\n\n${agentSource}`;
  writeFileSync(join(dir, `${spec.id}_agent_cell.py`), cell);
  return nb;
}

async function doPush(targets: string[]) {
  const allSpecs = orderedNodes();
  const owner = gpuOwner(allSpecs);
  for (const spec of allSpecs) {
    if ((spec.role ?? "gpu") === "gpu") console.log(gpuSummary(spec));
  }
  if (!hasCredentials()) {
    console.log(red("KAGGLE_API_TOKEN / KAGGLE_USERNAME missing in .env"));
    process.exit(1);
  }
  const h = await health();
  if (!h) {
    console.log(red("hub is not running — start it first with: bun run up"));
    process.exit(1);
  }
  const publicUrl = h.tunnel?.url;
  if (!publicUrl) {
    console.log(red("hub has no public URL yet (tunnel still starting) — check the hub window"));
    process.exit(1);
  }
  const secret = process.env.NODE_SECRET ?? "";
  if (secret.length < 8) {
    console.log(red("NODE_SECRET missing in .env"));
    process.exit(1);
  }

  const agentUrl = toAgentUrl(publicUrl);
  const specs = allSpecs;
  const storageIds = specs.filter((s) => (s.role ?? "gpu") === "storage").map((s) => s.id);
  const wanted = targets.length ? targets : storageIds;
  console.log(dim(`agent url baked into notebooks: ${agentUrl}`));
  console.log(dim(`nodes.json: ${specs.map((s) => `${s.id}(${s.role ?? "gpu"})`).join(", ")}`));

  for (const spec of specs) {
    if (!wanted.includes(spec.id) && !wanted.includes("all")) continue;
    const isGpu = (spec.role ?? "gpu") === "gpu";
    // Hard rule: one GPU node only. Anything else is pushed without an accelerator.
    const gpuForThis = isGpu && (!owner || owner.id === spec.id);
    if (isGpu && !gpuForThis) {
      console.log(yellow(`  ${spec.id} stays on CPU — ${owner?.id} owns the GPU`));
    }
    const config = agentConfig(spec, agentUrl, secret);
    const nb = writeArtifacts(spec, config);
    console.log(`\n${bold(`notebooks/${spec.id}.ipynb`)} written`);

    if (isGpu && !flags.has("--overwrite")) {
      console.log(gpuSummary(spec));
      console.log(
        `${yellow("not pushed")} · your model code stays untouched\n` +
          dim(`  paste notebooks/${spec.id}_agent_cell.py into https://www.kaggle.com/code/${spec.slug}\n`) +
          dim(`  run it with Save & Run All so the agent outlives the browser tab\n`) +
          dim(`  (add --overwrite only if you want the whole notebook replaced)`),
      );
      continue;
    }

    console.log(`${bold("pushing")} ${spec.id} → ${spec.slug}${spec.token ? dim(` · token ${spec.token}`) : ""}`);
    const res = await pushKernel(
      {
        slug: spec.slug,
        title: spec.title ?? spec.id,
        text: nb,
        enableGpu: gpuForThis && !flags.has("--no-gpu") && (spec.enable_gpu ?? isGpu),
        machineShape:
          !gpuForThis || flags.has("--no-gpu") || !(spec.enable_gpu ?? isGpu)
            ? undefined
            : gpuPlan(spec).shape,
      },
      spec.token,
    );
    if (res.ok) {
      console.log(green(`  queued · ${JSON.stringify(res.body).slice(0, 160)}`));
      const st = await kernelStatus(spec.slug, spec.token).catch(() => null);
      console.log(dim(`  lane ${res.lane} · status: ${JSON.stringify(st?.body ?? {}).slice(0, 140)}`));
    } else {
      console.log(red(`  push failed (${res.status}, lane ${res.lane || "none"}): ${JSON.stringify(res.body).slice(0, 260)}`));
    }
  }
}

async function waitForNode(id: string, timeoutSec: number): Promise<boolean> {
  const until = Date.now() + Math.max(30, timeoutSec) * 1000;
  let lastDot = Date.now();
  while (Date.now() < until) {
    const s = await snapshot();
    const node = (s?.nodes ?? []).find((n: any) => n.id === id && n.ageMs < 5000);
    if (node) return true;
    if (Date.now() - lastDot > 5000) {
      lastDot = Date.now();
      process.stdout.write(dim("."));
    }
    await Bun.sleep(2000);
  }
  return false;
}

/** Starts nodes in `order`: queue storage, wait for it to dial in, then the model. */
async function doStart(targets: string[]) {
  const h = await health();
  if (!h) {
    console.log(red("hub is not running — run `bun run up` first"));
    process.exit(1);
  }
  if (!h.tunnel?.url) {
    console.log(red("hub has no public URL yet — wait for the tunnel, then retry"));
    process.exit(1);
  }
  const secret = process.env.NODE_SECRET ?? "";
  const specs = orderedNodes();
  const owner = gpuOwner(specs);
  const wanted = targets.length ? targets : specs.map((s) => s.id);
  const plan = specs.filter((s) => wanted.includes(s.id) || wanted.includes("all"));
  console.log(bold("\nstart order  ") + plan.map((s) => `${s.order ?? "-"}·${s.id}`).join("  →  "));
  const timeout = Number(process.env.START_WAIT ?? 900);

  for (const spec of plan) {
    const s = await snapshot();
    const already = (s?.nodes ?? []).some((n: any) => n.id === spec.id && n.ageMs < 5000);
    if (already) {
      console.log(green(`✓ ${spec.id} already online`) + dim(` (${spec.role ?? "gpu"})`));
      continue;
    }

    const isGpu = (spec.role ?? "gpu") === "gpu";
    // Hard rule: one GPU node only. Anything else is pushed without an accelerator.
    const gpuForThis = isGpu && (!owner || owner.id === spec.id);
    if (isGpu && !gpuForThis) {
      console.log(yellow(`  ${spec.id} stays on CPU — ${owner?.id} owns the GPU`));
    }
    const config = agentConfig(spec, toAgentUrl(h.tunnel.url), secret);
    const nb = writeArtifacts(spec, config);

    if (isGpu && !flags.has("--overwrite")) {
      console.log(gpuSummary(spec));
      console.log(`\n${yellow("waiting for")} ${bold(spec.id)} ${dim(`(${spec.model ?? ""})`)}`);
      console.log(dim(`  start it yourself: https://www.kaggle.com/code/${spec.slug}`));
      console.log(dim(`  paste notebooks/${spec.id}_agent_cell.py as one cell, then Save & Run All`));
      const ok = await waitForNode(spec.id, timeout);
      console.log(ok ? green(`\n✓ ${spec.id} online`) : yellow(`\n! ${spec.id} did not connect in ${timeout}s — continuing`));
      continue;
    }

    // A live session for this node means a push would stack a duplicate and burn a
    // GPU slot, which is exactly how the account hits the two-session cap.
    if (!flags.has("--force")) {
      const st = await kernelStatus(spec.slug, spec.token);
      const live = String((st.body as any)?.status ?? "").toLowerCase();
      if (st.ok && (live === "running" || live === "queued")) {
        console.log(
          yellow(`  ${spec.id}: a ${live} session already exists`) +
            dim("\n  cancel it in the Kaggle Sessions panel, or pass --force to stack another version"),
        );
        continue;
      }
    }

    console.log(`\n${bold("queuing")} ${spec.id} ${dim(`→ ${spec.slug}`)}${spec.token ? dim(` · ${spec.token}`) : ""}`);
    const res = await pushKernel(
      {
        slug: spec.slug,
        title: spec.title ?? spec.id,
        text: nb,
        enableGpu: gpuForThis && !flags.has("--no-gpu") && (spec.enable_gpu ?? isGpu),
        machineShape:
          !gpuForThis || flags.has("--no-gpu") || !(spec.enable_gpu ?? isGpu)
            ? undefined
            : gpuPlan(spec).shape,
        executionType: flags.has("--no-run") ? "SAVE" : undefined,
      },
      spec.token,
    );
    if (!res.ok) {
      console.log(red(`  push failed (${res.status}, lane ${res.lane || "none"}): ${JSON.stringify(res.body).slice(0, 220)}`));
      continue;
    }
    if (flags.has("--no-run")) {
      console.log(green(`  version ${res.body?.versionNumber ?? "?"} saved without running`));
      console.log(dim(`  open https://www.kaggle.com/code/${spec.slug} and press Run all — an interactive session does not use a batch GPU slot`));
      continue;
    }
    console.log(dim(`  queued on ${res.lane}; waiting for it to dial in`));
    const ok = await waitForNode(spec.id, timeout);
    console.log(ok ? green(`✓ ${spec.id} online`) : yellow(`! ${spec.id} queued but not connected yet (Kaggle may still be starting it)`));
  }

  const models = ((await snapshot())?.models ?? []).filter((m: any) => m.role === "gpu");
  console.log(bold("\nchat backends  ") + (models.length ? models.map((m: any) => `${m.nodeId}:${m.model}`).join(", ") : dim("none")));
  console.log(dim("dashboard → http://127.0.0.1:8789\n"));
}

async function doUp() {
  const existing = await health();
  if (existing) {
    console.log(yellow("hub already running"), dim(`pid ${existing.pid} · ${existing.tunnel?.url ?? "no tunnel"}`));
    if (flags.has("--push")) await doPush(positional.slice(1));
    return;
  }
  const child = Bun.spawn([process.execPath, "src/hub/index.ts"], {
    cwd: ROOT,
    env: process.env,
    stdout: "inherit",
    stderr: "inherit",
    stdin: "ignore",
  });
  const h = await waitForHub(Number(process.env.HUB_WAIT ?? 150));
  if (!h) {
    console.log(red("hub did not answer on :8789"));
    child.kill();
    process.exit(1);
  }
  console.log(`\n  dashboard ${bold("http://127.0.0.1:8789")}`);
  console.log(`  public    ${h.tunnel?.url ?? red("no tunnel")}`);
  if (h.tunnel?.url) {
    console.log(`  agent url ${toAgentUrl(h.tunnel.url)}`);
    console.log(dim("  notebooks pushed now dial this URL; a hub restart changes it.\n"));
  }
  if (flags.has("--push")) await doPush(positional.slice(1));
  await child.exited;
}

/** Prints the accelerator plan for every node — works without a running hub. */
function doPlan() {
  const specs = orderedNodes();
  const owner = gpuOwner(specs);
  console.log(bold("\nlaunch plan\n"));
  for (const spec of specs) {
    const isGpu = (spec.role ?? "gpu") === "gpu";
    // Hard rule: one GPU node only. Anything else is pushed without an accelerator.
    const gpuForThis = isGpu && (!owner || owner.id === spec.id);
    if (isGpu && !gpuForThis) {
      console.log(yellow(`  ${spec.id} stays on CPU — ${owner?.id} owns the GPU`));
    }
    console.log(
      `${spec.id.padEnd(10)} ${(spec.role ?? "gpu").padEnd(8)} order ${String(spec.order ?? "-").padEnd(3)} ${dim(spec.slug)}` +
        (spec.token ? dim(`  ·  ${spec.token}`) : ""),
    );
    if (isGpu) console.log(gpuSummary(spec));
  }
  console.log(dim(`override the card count: bun run plan --gpus=1\n`));
}

/** Compares recorded runs by card count (2x T4 vs 1x T4) using the usage table. */
async function doCompare() {
  const s = await snapshot();
  if (!s) {
    console.log(red("hub not running"));
    process.exit(1);
  }
  const rows: any[] = s.usage ?? [];
  if (!rows.length) {
    console.log(
      bold("\nno per-run usage recorded yet\n") +
        dim("  the usage table is filled by the hub, one row per request, tagged with the card count\n") +
        dim("  restart the hub (`bun run down` then `bun run up`) so the new schema is active, then send traffic\n"),
    );
    return;
  }
  const gb = (mb: number) => `${(mb / 1024).toFixed(1)} GB`;
  console.log(bold("\ngpus  requests   out tokens   avg tok/s   best tok/s   VRAM free at request   last seen"));
  for (const r of rows) {
    console.log(
      `${String(r.gpus).padEnd(6)}${String(r.requests).padEnd(11)}${String(r.completion).padEnd(13)}` +
        `${r.avgTps.toFixed(1).padEnd(12)}${r.bestTps.toFixed(1).padEnd(13)}${gb(r.headroomMb).padEnd(23)}${new Date(r.lastTs).toLocaleTimeString("en-GB", { hour12: false })}`,
    );
  }
  const two = rows.find((r) => r.gpus === 2);
  const one = rows.find((r) => r.gpus === 1);
  if (two && one) {
    const speed = one.avgTps > 0 ? (two.avgTps / one.avgTps).toFixed(2) : "n/a";
    const extra = ((two.headroomMb - one.headroomMb) / 1024).toFixed(1);
    console.log(
      bold("\nverdict  ") +
        `2 cards = ${speed}x the tokens/s of 1 card, with ${extra} GB more VRAM headroom at request time\n` +
        dim("  same GPU-hours either way (Kaggle bills per clock hour, not per card)"),
    );
  } else if (two || one) {
    console.log(dim(`\nonly ${two ? "2-card" : "1-card"} traffic so far — run the other configuration to compare.`));
  }
  console.log();
}

async function doStatus() {
  const s = await snapshot();
  if (!s) {
    console.log(red("hub not running"));
    process.exit(1);
  }
  console.log(bold("\nhub"), `uptime ${Math.round((s.uptimeMs ?? 0) / 1000)}s · pid ${s.pid}`);
  console.log(bold("tunnel"), s.tunnel?.url ?? dim(`none (${s.tunnel?.status})`));

  console.log(bold("\nmodels (chat backends)"));
  const models = (s.models ?? []).filter((m: any) => m.role === "gpu");
  if (!models.length) console.log(dim("  none connected"));
  for (const m of models) {
    console.log(`  ${String(m.nodeId).padEnd(10)} ${m.model.padEnd(38)} ${m.ready ? green("ready") : yellow("loading")}`);
  }

  console.log(bold("\nall nodes"));
  if (!s.nodes?.length) console.log(dim("  none connected"));
  for (const n of s.nodes ?? []) {
    const t = n.telemetry ?? {};
    const gpu = (t.gpus ?? []).map((g: any) => `${Math.round(g.util)}% ${Math.round(g.tempC)}°C`).join(" · ");
    const store = t.store ? `${t.store.verdicts ?? 0} verdicts · ${Math.round((t.store.cacheHitRate ?? 0) * 100)}% cache` : "";
    console.log(
      `  ${String(n.id).padEnd(10)} ${String(n.role).padEnd(8)} ${n.ageMs < 4000 ? green("online") : red("stale")}  ` +
        dim(`inflight ${n.inflight ?? 0}  ${gpu || `cpu ${Math.round(t.cpu?.percent ?? 0)}%`} ${store}`),
    );
  }

  console.log(bold("\njobs"), (s.jobs ?? []).length + (s.guardJobs ?? []).length ? "" : dim("idle"));
  for (const j of s.guardJobs ?? []) console.log(`  guard ${j.node} ${j.phase} ${j.progress}/${j.total}`);
  for (const j of s.jobs ?? []) console.log(`  chat  ${j.nodeId} ${j.generated}/${j.maxTokens} tk`);

  console.log(bold("\nledger today"));
  if (!s.ledger?.length) console.log(dim("  no traffic"));
  for (const r of s.ledger ?? []) console.log(`  ${String(r.node).padEnd(10)} ${r.requests} req · ${r.prompt} in · ${r.completion} out`);
  const t = s.totals ?? {};
  console.log(dim(`\n  all time: ${t.requests ?? 0} req · ${t.prompt ?? 0}/${t.completion ?? 0} tk · ${t.chunks ?? 0} chunks`));

  if (hasCredentials()) {
    console.log(bold("\nkaggle sessions"));
    for (const spec of loadNodes()) {
      const st = await kernelStatus(spec.slug, spec.token).catch(() => null);
      const failure = String(st?.body?.failureMessage ?? "").trim();
      console.log(
        `  ${spec.id.padEnd(10)} ${spec.slug.padEnd(50)} ${String(st?.body?.status ?? "unknown").padEnd(10)} ${dim(st?.lane ?? "")}`,
      );
      if (failure) console.log(red(`             failed: ${failure.slice(0, 200)}`));
    }
  }
  console.log();
}

async function doDown() {
  const h = await health();
  if (!h) {
    console.log(dim("hub not running"));
    return;
  }
  await fetch(`${HUB}/api/shutdown`, { method: "POST" }).catch(() => null);
  console.log(green("hub stopped (tunnel closed)"));
}

function help() {
  console.log(`
${bold("kaggle ai cluster")} — one hub, every notebook you own

  bun run up                    hub + tunnel, prints dashboard and agent URLs
  bun run start                 start notebooks in order: storage first, then the model
  bun run plan                  show the accelerator plan (T4 x2 / single GPU) without a hub
  bun run up -- --push          also push the CPU storage notebook
  bun run push node2            push a storage node
  bun run push all              write every notebook (gpu ones only with --overwrite)
  bun run push node1            write notebooks/node1_agent_cell.py to paste in
  bun run push node1 --overwrite   replace that notebook entirely (destructive)
  bun run push node1 --gpus=1      plan a single-GPU run (tensor-parallel 1)
  bun run push node1 --gpus=1 --no-run
                                save the version only (no batch GPU slot needed)
  bun run status                models, nodes, jobs, ledger, kaggle session states
  bun run compare               tokens/s + VRAM headroom for 2-card vs 1-card runs
  bun run down                  stop the hub and tunnel
  bun run demo                  local demo with mock nodes (no Kaggle)

  add a notebook: append it to nodes.json as role=gpu with its slug + model.
  the chat box lists every connected gpu node; /v1/models exposes them too.
`);
}

if (cmd === "up") await doUp();
else if (cmd === "start") await doStart(positional.slice(1));
else if (cmd === "plan") doPlan();
else if (cmd === "compare") await doCompare();
else if (cmd === "push") await doPush(positional.slice(1));
else if (cmd === "status") await doStatus();
else if (cmd === "down") await doDown();
else help();
