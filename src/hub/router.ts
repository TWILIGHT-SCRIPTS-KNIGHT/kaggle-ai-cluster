import type { Registry } from "./registry";
import type { Store } from "./store";

export interface Message {
  role: string;
  content: string;
}

export interface CompleteOptions {
  messages: Message[];
  model?: string;
  maxTokens?: number;
  temperature?: number;
  conversationId: string;
  onChunk?: (text: string) => void;
}

export interface Usage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface Job {
  id: string;
  nodeId: string;
  conversationId: string;
  startedAt: number;
  maxTokens: number;
  generated: number;
  promptTokens: number;
  status: "running" | "done" | "error";
  packedTokens: number;
  message?: string;
}

export interface CompleteResult {
  text: string;
  usage: Usage;
  nodeId: string;
  packed: { tokens: number; source: string };
  elapsedMs: number;
}

/** Rough token estimate used only when a node cannot report exact counts. */
export function estimateTokens(text: string): number {
  if (!text) return 0;
  const words = text.trim().split(/\s+/).length;
  return Math.max(1, Math.round((text.length / 4 + words) / 2));
}

export class Router {
  jobs = new Map<string, Job>();
  recent: Job[] = [];

  constructor(
    private store: Store,
    private reg: Registry,
  ) {}

  private finish(job: Job, status: Job["status"], message?: string): void {
    job.status = status;
    job.message = message;
    this.jobs.delete(job.id);
    this.recent.unshift(job);
    this.recent = this.recent.slice(0, 25);
  }

  async complete(opts: CompleteOptions): Promise<CompleteResult> {
    const started = Date.now();
    const lastUser = [...opts.messages].reverse().find((m) => m.role === "user")?.content ?? "";
    let messages = opts.messages;
    let packed = { tokens: 0, source: "passthrough" };

    // 1. Ask the CPU storage node for a budgeted context block.
    const storage = this.reg.storage();
    if (storage && lastUser) {
      try {
        const res = await this.reg.request(
          storage,
          "pack",
          {
            conversationId: opts.conversationId,
            query: lastUser,
            budget: Number(process.env.CTX_BUDGET ?? 6000),
            messages,
          },
          { timeoutMs: 15_000 },
        );
        if (res?.context && String(res.context).trim()) {
          messages = [{ role: "system", content: String(res.context) }, ...messages];
          packed = { tokens: Number(res.tokens ?? estimateTokens(String(res.context))), source: storage.id };
        }
      } catch (err) {
        this.store.log("warn", `context pack failed (${storage.id}): ${(err as Error).message}`);
      }
    }

    // 2. Route generation to the GPU node hosting the requested model.
    const gpu = this.reg.gpuFor(opts.model);
    if (!gpu) {
      const msg = `no GPU node online${opts.model ? ` for model ${opts.model}` : ""} — start a Kaggle model notebook`;
      this.store.log("error", msg);
      throw new Error(msg);
    }

    const maxTokens = opts.maxTokens ?? 512;
    const job: Job = {
      id: crypto.randomUUID(),
      nodeId: gpu.id,
      conversationId: opts.conversationId,
      startedAt: started,
      maxTokens,
      generated: 0,
      promptTokens: 0,
      status: "running",
      packedTokens: packed.tokens,
    };
    this.jobs.set(job.id, job);

    let text = "";
    try {
      const res = await this.reg.request(
        gpu,
        "infer",
        {
          jobId: job.id,
          messages,
          model: opts.model ?? process.env.MODEL ?? "",
          max_tokens: maxTokens,
          temperature: opts.temperature ?? 0,
        },
        {
          timeoutMs: 180_000,
          onChunk: (chunk) => {
            text += chunk;
            job.generated += 1;
            opts.onChunk?.(chunk);
          },
        },
      );

      if (typeof res?.text === "string" && res.text.length > text.length) text = res.text;
      const usage: Usage = {
        prompt_tokens: Number(res?.usage?.prompt_tokens ?? estimateTokens(messages.map((m) => m.content).join("\n"))),
        completion_tokens: Number(res?.usage?.completion_tokens ?? estimateTokens(text)),
        total_tokens: 0,
      };
      usage.total_tokens = usage.prompt_tokens + usage.completion_tokens;
      job.promptTokens = usage.prompt_tokens;

      // 3. Account + persist.
      this.store.ledgerAdd(gpu.id, usage.prompt_tokens, usage.completion_tokens, 1);
      const cards = gpu.telemetry?.gpus ?? [];
      if (cards.length) {
        this.store.recordUsage({
          node: gpu.id,
          model: opts.model ?? this.reg.modelOf(gpu),
          gpus: cards.length,
          vramUsedMb: cards.reduce((a, g) => a + (g.memUsedMb || 0), 0),
          vramTotalMb: cards.reduce((a, g) => a + (g.memTotalMb || 0), 0),
          prompt: usage.prompt_tokens,
          completion: usage.completion_tokens,
          elapsedMs: Date.now() - started,
          kind: "chat",
        });
      }
      this.store.addTurn(opts.conversationId, "user", lastUser, estimateTokens(lastUser));
      this.store.addTurn(opts.conversationId, "assistant", text, usage.completion_tokens);
      // Mirror the turn into the storage node so its recall index keeps growing.
      if (storage) {
        void this.reg
          .request(storage, "store.put", {
            conversationId: opts.conversationId,
            source: "turn",
            content: `user: ${lastUser}\nassistant: ${text}`,
          })
          .catch(() => undefined);
      }
      if (packed.source !== "passthrough") {
        this.store.putChunk({
          id: crypto.randomUUID(),
          conv: opts.conversationId,
          source: "hub:turn",
          content: `user: ${lastUser}\nassistant: ${text}`,
          tokens: usage.completion_tokens + estimateTokens(lastUser),
          ts: Date.now(),
        });
      }
      this.store.log(
        "info",
        `${gpu.id} answered ${usage.completion_tokens}tk (prompt ${usage.prompt_tokens}tk, ctx ${packed.tokens}tk from ${packed.source}) in ${Date.now() - started}ms`,
      );
      this.finish(job, "done");
      return { text, usage, nodeId: gpu.id, packed, elapsedMs: Date.now() - started };
    } catch (err) {
      const message = (err as Error).message;
      this.store.log("error", `${gpu.id} infer failed: ${message}`);
      this.finish(job, "error", message);
      throw err;
    }
  }

  snapshot(): unknown[] {
    return [...this.jobs.values()].map((j) => ({
      ...j,
      ageMs: Date.now() - j.startedAt,
    }));
  }
}
