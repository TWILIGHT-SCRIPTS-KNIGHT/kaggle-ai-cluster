import type { Role, Telemetry } from "./types";

export interface Pending {
  id: string;
  kind: string;
  onChunk?: (text: string) => void;
  resolve: (value: any) => void;
  reject: (err: Error) => void;
  timer: ReturnType<typeof setTimeout> | null;
  timeoutMs: number;
  touchedAt: number;
}

export interface Conn {
  id: string;
  role: Role;
  socket: ServerWebSocket<unknown>;
  host: string;
  meta: Record<string, unknown>;
  telemetry: Telemetry;
  connectedAt: number;
  lastFrame: number;
  pending: Map<string, Pending>;
}

export function modelMatches(hosted: string, wanted: string): boolean {
  const a = String(hosted ?? "")
    .trim()
    .toLowerCase();
  const b = String(wanted ?? "")
    .trim()
    .toLowerCase();
  if (!a || !b) return false;
  if (a === b) return true;
  const short = (s: string) => s.split("/").pop() ?? s;
  return short(a) === short(b) || a.includes(b) || b.includes(a);
}

export class Registry {
  byId = new Map<string, Conn>();

  add(conn: Conn): void {
    const existing = this.byId.get(conn.id);
    if (existing && existing.socket !== conn.socket) {
      try {
        existing.socket.close(4001, "replaced by newer connection");
      } catch {
        /* already gone */
      }
    }
    this.byId.set(conn.id, conn);
  }

  remove(id: string, socket?: ServerWebSocket<unknown>): void {
    const conn = this.byId.get(id);
    if (!conn) return;
    if (socket && conn.socket !== socket) return;
    for (const pending of conn.pending.values()) {
      if (pending.timer) clearTimeout(pending.timer);
      pending.reject(new Error(`node ${id} disconnected`));
    }
    conn.pending.clear();
    this.byId.delete(id);
  }

  get(id: string): Conn | undefined {
    return this.byId.get(id);
  }

  ofRole(role: Role): Conn[] {
    return [...this.byId.values()].filter((c) => c.role === role);
  }

  /** GPU node with the fewest in-flight jobs. */
  gpu(): Conn | undefined {
    return this.ofRole("gpu").sort((a, b) => a.pending.size - b.pending.size)[0];
  }

  /**
   * GPU node hosting `model`, falling back to the least busy one.
   * Lets several Kaggle notebooks share one chat box.
   */
  gpuFor(model?: string): Conn | undefined {
    const gpus = this.ofRole("gpu").sort((a, b) => a.pending.size - b.pending.size);
    if (!model) return gpus[0];
    const wanted = model.trim().toLowerCase();
    if (!wanted || wanted === "auto" || wanted === "default") return gpus[0];
    const exact = gpus.find((c) => modelMatches(this.modelOf(c), model));
    return exact ?? gpus[0];
  }

  modelOf(conn: Conn): string {
    return String(conn.telemetry?.model?.name || conn.meta?.model || "");
  }

  models(): { nodeId: string; model: string; ready: boolean; inflight: number; role: Role; connectedAt: number }[] {
    return [...this.byId.values()].map((c) => ({
      nodeId: c.id,
      model: this.modelOf(c) || (c.role === "gpu" ? "unknown" : ""),
      ready: Boolean(c.telemetry?.model?.ready),
      inflight: c.pending.size,
      role: c.role,
      connectedAt: c.connectedAt,
    }));
  }

  storage(): Conn | undefined {
    return this.ofRole("storage").sort((a, b) => a.pending.size - b.pending.size)[0];
  }

  request(
    conn: Conn,
    kind: string,
    args: Record<string, unknown>,
    opts: { onChunk?: (t: string) => void; timeoutMs?: number } = {},
  ): Promise<any> {
    const id = crypto.randomUUID();
    const timeoutMs = opts.timeoutMs ?? 60_000;
    return new Promise((resolve, reject) => {
      const settle = (fn: () => void) => {
        const p = conn.pending.get(id);
        if (!p) return;
        if (p.timer) clearTimeout(p.timer);
        conn.pending.delete(id);
        fn();
      };
      const arm = () => {
        const p = conn.pending.get(id);
        if (!p) return;
        if (p.timer) clearTimeout(p.timer);
        p.timer = setTimeout(() => {
          settle(() => reject(new Error(`op ${kind} timed out after ${timeoutMs}ms idle`)));
        }, timeoutMs);
      };
      const pending: Pending = {
        id,
        kind,
        onChunk: opts.onChunk,
        timeoutMs,
        touchedAt: Date.now(),
        timer: null,
        resolve: (value) => settle(() => resolve(value)),
        reject: (err) => settle(() => reject(err)),
      };
      conn.pending.set(id, pending);
      arm();
      try {
        conn.socket.send(JSON.stringify({ type: "op", id, kind, args }));
      } catch (err) {
        settle(() => reject(err instanceof Error ? err : new Error(String(err))));
      }
    });
  }

  touchChunk(conn: Conn, id: string, text: string): void {
    const p = conn.pending.get(id);
    if (!p) return;
    p.touchedAt = Date.now();
    if (p.timer) clearTimeout(p.timer);
    p.timer = setTimeout(() => {
      const cur = conn.pending.get(id);
      if (!cur) return;
      if (cur.timer) clearTimeout(cur.timer);
      conn.pending.delete(id);
      cur.reject(new Error(`op ${cur.kind} timed out after ${cur.timeoutMs}ms idle`));
    }, p.timeoutMs);
    p.onChunk?.(text);
  }

  settleResult(conn: Conn, id: string, result: any): void {
    conn.pending.get(id)?.resolve(result);
  }

  settleError(conn: Conn, id: string, message: string): void {
    conn.pending.get(id)?.reject(new Error(message));
  }

  snapshot(): unknown[] {
    return [...this.byId.values()].map((c) => ({
      id: c.id,
      role: c.role,
      host: c.host,
      connectedAt: c.connectedAt,
      lastFrame: c.lastFrame,
      ageMs: Date.now() - c.lastFrame,
      inflight: c.pending.size,
      telemetry: c.telemetry,
      meta: c.meta,
    }));
  }

  sweepStale(maxAgeMs = 30_000): string[] {
    const dropped: string[] = [];
    for (const conn of [...this.byId.values()]) {
      if (Date.now() - conn.lastFrame > maxAgeMs) {
        this.byId.delete(conn.id);
        dropped.push(conn.id);
      }
    }
    return dropped;
  }
}
