const API = "https://www.kaggle.com/api/v1";

/** Primary token first, backup second. Any of them can be named per node in nodes.json. */
export const TOKEN_ENVS = ["KAGGLE_API_TOKEN", "KAGGLE_API_TOKEN_2"] as const;

interface Lane {
  name: string;
  value: string;
}

function lanes(preferred?: string): Lane[] {
  const names = [preferred, ...TOKEN_ENVS].filter(Boolean) as string[];
  const seen = new Set<string>();
  const out: Lane[] = [];
  for (const name of names) {
    if (seen.has(name)) continue;
    seen.add(name);
    const value = (process.env[name] ?? "").trim();
    if (value) out.push({ name, value });
  }
  return out;
}

export function hasCredentials(preferred?: string): boolean {
  return lanes(preferred).length > 0;
}

export function username(): string {
  const u = (process.env.KAGGLE_USERNAME ?? "").trim();
  if (!u) throw new Error("KAGGLE_USERNAME missing (put it in .env)");
  return u;
}

export interface ApiResult {
  ok: boolean;
  status: number;
  body: any;
  lane: string;
}

async function call(path: string, init: RequestInit = {}, preferred?: string): Promise<ApiResult> {
  const available = lanes(preferred);
  if (!available.length) throw new Error("no Kaggle API token configured (KAGGLE_API_TOKEN / KAGGLE_API_TOKEN_2)");
  let last: ApiResult = { ok: false, status: 0, body: null, lane: "" };

  for (const lane of available) {
    const headers: Record<string, string> = { Authorization: `Bearer ${lane.value}` };
    if (init.body) headers["Content-Type"] = "application/json";
    const res = await fetch(`${API}${path}`, { ...init, headers: { ...headers, ...(init.headers as Record<string, string> | undefined) } });
    const text = await res.text();
    let body: any = text;
    try {
      body = JSON.parse(text);
    } catch {
      /* HTML error page */
    }
    last = { ok: res.ok, status: res.status, body, lane: lane.name };
    if (res.ok) return last;
    // A dead or revoked token falls through to the next lane.
    if (res.status === 401 || res.status === 403) continue;
    return last;
  }
  return last;
}

export interface PushRequest {
  slug: string;
  title: string;
  /** full .ipynb JSON serialized as a string */
  text: string;
  enableGpu: boolean;
  machineShape?: string;
  isPrivate?: boolean;
  /** SAVE stores a version without starting a commit session (bypasses the batch GPU cap). */
  executionType?: "SAVE" | "RUN";
}

export async function pushKernel(req: PushRequest, preferredToken?: string): Promise<ApiResult> {
  const payload: Record<string, unknown> = {
    slug: req.slug,
    newTitle: req.title,
    text: req.text,
    language: "python",
    kernelType: "notebook",
    isPrivate: req.isPrivate ?? true,
    enableGpu: req.enableGpu,
    enableTpu: false,
    enableInternet: true,
    datasetDataSources: [],
    datasetSources: [],
    competitionDataSources: [],
    competitionSources: [],
    kernelDataSources: [],
    kernelSources: [],
    modelDataSources: [],
    modelSources: [],
    categoryIds: [],
  };
  if (req.enableGpu && req.machineShape) payload.machineShape = req.machineShape;
  if (req.executionType) payload.kernelExecutionType = req.executionType;
  return call("/kernels/push", { method: "POST", body: JSON.stringify(payload) }, preferredToken);
}

/** Session state: QUEUED | RUNNING | COMPLETE | ERROR | CANCEL_*. */
export async function kernelStatus(slug: string, preferredToken?: string): Promise<ApiResult> {
  const [owner, kernel] = slug.split("/");
  const attempts = [
    `/kernels/status?userName=${encodeURIComponent(owner)}&kernelSlug=${encodeURIComponent(kernel)}`,
    `/kernels/status/${owner}/${kernel}`,
  ];
  let last: ApiResult = { ok: false, status: 404, body: { status: "unknown" }, lane: "" };
  for (const path of attempts) {
    const res = await call(path, {}, preferredToken);
    last = res;
    if (res.ok && res.body && typeof res.body === "object") return res;
  }
  return last;
}

export async function kernelStatuses(slugs: string[], preferredToken?: string) {
  const out: Record<string, string> = {};
  for (const slug of slugs) {
    try {
      const res = await kernelStatus(slug, preferredToken);
      out[slug] = String(res.body?.status ?? "unknown").toUpperCase();
    } catch {
      out[slug] = "UNKNOWN";
    }
  }
  return out;
}

/** Best effort — Kaggle does not document a stop endpoint for every account. */
export async function stopKernel(slug: string, preferredToken?: string) {
  const [owner, kernel] = slug.split("/");
  return call(
    `/kernels/stop?userName=${encodeURIComponent(owner)}&kernelSlug=${encodeURIComponent(kernel)}`,
    { method: "POST" },
    preferredToken,
  );
}

export async function kernelOutput(slug: string, preferredToken?: string) {
  const [owner, kernel] = slug.split("/");
  return call(
    `/kernels/output?userName=${encodeURIComponent(owner)}&kernelSlug=${encodeURIComponent(kernel)}`,
    {},
    preferredToken,
  );
}
