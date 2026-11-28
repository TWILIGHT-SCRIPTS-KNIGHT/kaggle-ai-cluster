export type Role = "gpu" | "storage";

export interface GpuStat {
  index: number;
  name: string;
  util: number;
  memUsedMb: number;
  memTotalMb: number;
  tempC: number;
  powerW: number;
  clockMhz: number;
}

export interface Telemetry {
  ts: number;
  cpu?: { percent: number; cores: number; load: number[] };
  mem?: { usedMb: number; totalMb: number };
  disk?: { usedGb: number; freeGb: number; totalGb: number };
  gpus?: GpuStat[];
  model?: { name: string; ready: boolean };
  active?: {
    jobId: string;
    generated: number;
    maxTokens: number;
    promptTokens: number;
    startedAt: number;
  } | null;
  store?: { entries: number; tokens: number; hitRate: number; opsPerSec: number };
  counters?: {
    requests: number;
    promptTokens: number;
    completionTokens: number;
    tokPerSec: number;
  };
  session?: { startedAt: number; limitSec: number };
  vllm?: { running: number; waiting: number; kvCachePerc: number } | null;
}

export interface HelloFrame {
  type: "hello";
  nodeId: string;
  role: Role;
  secret: string;
  host?: string;
  meta?: Record<string, unknown>;
}

export interface Snapshot {
  ts: number;
  tunnel: TunnelState;
  nodes: unknown[];
  ledger: unknown[];
  totals: unknown;
  store: unknown;
  events: unknown[];
  jobs: unknown[];
  config: unknown;
}

export interface TunnelState {
  mode: "quick" | "fixed" | "off";
  url: string | null;
  status: "starting" | "up" | "error" | "disabled";
  detail?: string;
  since?: number;
}
