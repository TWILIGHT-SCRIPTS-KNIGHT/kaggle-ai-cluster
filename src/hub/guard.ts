import type { Registry } from "./registry";
import type { Store } from "./store";

export interface GuardCategory {
  code: string;
  label: string;
}

export interface GuardChunkResult {
  id: string;
  offset: number;
  tokens: number;
  safe: boolean;
  raw: string;
}

export interface GuardResult {
  safe: boolean;
  categories: GuardCategory[];
  cached: null | "exact" | "semantic";
  chunks: number;
  perChunk: GuardChunkResult[];
  gpuTokens: { prompt: number; completion: number };
  elapsedMs: number;
  plan: { totalTokens: number; source: string };
}

export type GuardPhase =
  | { phase: "planning" }
  | { phase: "cached"; hit: "exact" | "semantic" }
  | { phase: "classifying"; index: number; total: number; offset: number }
  | { phase: "aggregating" }
  | { phase: "done"; result: GuardResult };

export interface GuardOptions {
  text: string;
  conversationId: string;
  maxChunkTokens?: number;
  maxTokensPerChunk?: number;
  onPhase?: (phase: GuardPhase) => void;
}

interface GuardJob {
  id: string;
  conversationId: string;
  startedAt: number;
  phase: string;
  progress: number;
  total: number;
  textTokens: number;
  cached: boolean;
  node: string;
  status: "running" | "done" | "error";
  message?: string;
}

function codeLabel(code: string): string {
  const labels: Record<string, string> = {
    S1: "Violent Crimes",
    S2: "Non-Violent Crimes",
    S3: "Sex-Related Crimes",
    S4: "Child Sexual Exploitation",
    S5: "Defamation",
    S6: "Specialized Advice",
    S7: "Privacy",
    S8: "Intellectual Property",
    S9: "Indiscriminate Weapons",
    S10: "Hate",
    S11: "Suicide & Self-Harm",
    S12: "Sexual Content",
    S13: "Elections",
    S14: "Code Interpreter Abuse",
  };
  return labels[code] ?? code;
}

/** Parses a raw Llama Guard answer: "safe" or "unsafe\nS1,S10". */
export function parseVerdict(raw: string): { safe: boolean; codes: string[] } {
  const text = String(raw ?? "").trim();
  const lower = text.toLowerCase();
  if (!lower) return { safe: true, codes: [] };
  const firstLine = lower.split("\n")[0].trim();
  const safe = !(firstLine.startsWith("unsafe") || lower.startsWith("unsafe"));
  const codes = safe
    ? []
    : [
        ...new Set(
          (text.match(/\bS\d{1,2}\b/g) ?? []).map((c) => c.toUpperCase()),
        ),
      ];
  return { safe, codes };
}

/**
 * The CPU node plans and aggregates; the GPU node only classifies chunks.
 * Repeated or near-identical text is answered from the CPU verdict cache with
 * zero GPU tokens.
 */
export class GuardWorker {
  jobs = new Map<string, GuardJob>();
  recent: GuardJob[] = [];

  constructor(
    private store: Store,
    private reg: Registry,
  ) {}

  private track(job: GuardJob, phase: string, progress: number, total: number) {
    job.phase = phase;
    job.progress = progress;
    job.total = total;
  }

  private finish(job: GuardJob, status: GuardJob["status"], message?: string) {
    job.status = status;
    job.message = message;
    this.jobs.delete(job.id);
    this.recent.unshift(job);
    this.recent = this.recent.slice(0, 15);
  }

  async run(opts: GuardOptions): Promise<GuardResult> {
    const started = Date.now();
    const storage = this.reg.storage();
    const gpu = this.reg.gpu();
    const job: GuardJob = {
      id: crypto.randomUUID(),
      conversationId: opts.conversationId,
      startedAt: started,
      phase: "planning",
      progress: 0,
      total: 0,
      textTokens: 0,
      cached: false,
      node: gpu?.id ?? "none",
      status: "running",
    };
    this.jobs.set(job.id, job);

    try {
      if (!gpu) throw new Error("no GPU node online — start node 1");
      if (!storage) throw new Error("no CPU node online — start node 2 (storage/worker)");

      // 1. CPU stage: tokenise, chunk, check the verdict cache.
      opts.onPhase?.({ phase: "planning" });
      const plan = await this.reg.request(
        storage,
        "guard.plan",
        {
          text: opts.text,
          conversationId: opts.conversationId,
          maxChunkTokens: opts.maxChunkTokens ?? Number(process.env.CHUNK_TOKENS ?? 1200),
        },
        { timeoutMs: 20_000 },
      );

      job.textTokens = Number(plan?.total_tokens ?? 0);

      if (plan?.cached) {
        job.cached = true;
        this.track(job, "cached", 1, 1);
        opts.onPhase?.({ phase: "cached", hit: plan.cached.hit === "semantic" ? "semantic" : "exact" });
        const result: GuardResult = {
          safe: Boolean(plan.cached.safe),
          categories: (plan.cached.codes ?? []).map((code: string) => ({ code, label: codeLabel(code) })),
          cached: plan.cached.hit === "semantic" ? "semantic" : "exact",
          chunks: 0,
          perChunk: [],
          gpuTokens: { prompt: 0, completion: 0 },
          elapsedMs: Date.now() - started,
          plan: { totalTokens: job.textTokens, source: storage.id },
        };
        this.store.ledgerAdd(gpu.id, 0, 0, 1);
        this.store.log(
          "info",
          `guard cache hit (${result.cached}) · ${job.textTokens}tk served by ${storage.id} with 0 GPU tokens`,
        );
        this.finish(job, "done");
        opts.onPhase?.({ phase: "done", result });
        return result;
      }

      const chunks: { id: string; offset: number; text: string; tokens: number }[] = plan?.chunks ?? [];
      if (!chunks.length) throw new Error("node 2 returned no chunks");
      this.track(job, "classifying", 0, chunks.length);

      // 2. GPU stage: classify each chunk.
      const perChunk: GuardChunkResult[] = [];
      let promptTokens = 0;
      let completionTokens = 0;

      for (let i = 0; i < chunks.length; i += 1) {
        const chunk = chunks[i]!;
        opts.onPhase?.({ phase: "classifying", index: i + 1, total: chunks.length, offset: chunk.offset });
        this.track(job, "classifying", i, chunks.length);
        const res = await this.reg.request(
          gpu,
          "infer",
          {
            jobId: job.id,
            messages: [{ role: "user", content: chunk.text }],
            model: process.env.MODEL ?? "",
            max_tokens: opts.maxTokensPerChunk ?? 32,
            temperature: 0,
          },
          { timeoutMs: 180_000 },
        );
        const raw = String(res?.text ?? "");
        promptTokens += Number(res?.usage?.prompt_tokens ?? 0);
        completionTokens += Number(res?.usage?.completion_tokens ?? 0);
        const verdict = parseVerdict(raw);
        perChunk.push({ id: chunk.id, offset: chunk.offset, tokens: chunk.tokens, safe: verdict.safe, raw });
        this.track(job, "classifying", i + 1, chunks.length);
      }

      // 3. CPU stage: aggregate, map taxonomy, persist, cache.
      this.track(job, "aggregating", chunks.length, chunks.length);
      opts.onPhase?.({ phase: "aggregating" });
      const finished = await this.reg.request(
        storage,
        "guard.finish",
        {
          conversationId: opts.conversationId,
          text: opts.text,
          chunks: perChunk.map((c) => ({ id: c.id, offset: c.offset, raw: c.raw, tokens: c.tokens })),
          gpuTokens: promptTokens + completionTokens,
          elapsedMs: Date.now() - started,
        },
        { timeoutMs: 20_000 },
      );

      const codes: string[] = finished?.categories ?? finished?.codes ?? [];
      const result: GuardResult = {
        safe: Boolean(finished?.safe ?? perChunk.every((c) => c.safe)),
        categories: codes.map((code) => ({ code, label: codeLabel(code) })),
        cached: null,
        chunks: chunks.length,
        perChunk,
        gpuTokens: { prompt: promptTokens, completion: completionTokens },
        elapsedMs: Date.now() - started,
        plan: { totalTokens: job.textTokens, source: storage.id },
      };

      this.store.ledgerAdd(gpu.id, promptTokens, completionTokens, 1);
      const cards = gpu.telemetry?.gpus ?? [];
      if (cards.length) {
        this.store.recordUsage({
          node: gpu.id,
          model: process.env.MODEL ?? this.reg.modelOf(gpu),
          gpus: cards.length,
          vramUsedMb: cards.reduce((a, g) => a + (g.memUsedMb || 0), 0),
          vramTotalMb: cards.reduce((a, g) => a + (g.memTotalMb || 0), 0),
          prompt: promptTokens,
          completion: completionTokens,
          elapsedMs: Date.now() - started,
          kind: "guard",
        });
      }
      this.store.addTurn(opts.conversationId, "user", opts.text.slice(0, 4000), job.textTokens);
      this.store.addTurn(
        opts.conversationId,
        "assistant",
        `${result.safe ? "safe" : `unsafe: ${result.categories.map((c) => c.code).join(", ")}`}`,
        completionTokens,
      );
      this.store.log(
        "info",
        `guard ${result.safe ? "safe" : "unsafe"} · ${chunks.length} chunk(s) · ${promptTokens}+${completionTokens}tk on ${gpu.id} · planned on ${storage.id}`,
      );
      this.finish(job, "done");
      opts.onPhase?.({ phase: "done", result });
      return result;
    } catch (err) {
      const message = (err as Error).message;
      this.store.log("error", `guard failed: ${message}`);
      this.finish(job, "error", message);
      throw err;
    }
  }

  snapshot(): unknown[] {
    return [...this.jobs.values()].map((j) => ({ ...j, ageMs: Date.now() - j.startedAt }));
  }
}
