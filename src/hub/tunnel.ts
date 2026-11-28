import { existsSync, mkdirSync, statSync } from "node:fs";
import type { TunnelState } from "./types";

const WIN_URL =
  "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe";
const LINUX_URL =
  "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64";
const BIN_PATH =
  process.platform === "win32" ? "state/bin/cloudflared.exe" : "state/bin/cloudflared";

export type Logger = (level: string, msg: string) => void;

/** Returns the cloudflared path, downloading it on first use. */
export async function ensureCloudflared(log: Logger): Promise<string | null> {
  if (existsSync(BIN_PATH) && statSync(BIN_PATH).size > 1_000_000) return BIN_PATH;
  mkdirSync("state/bin", { recursive: true });
  const url = process.platform === "win32" ? WIN_URL : LINUX_URL;
  log("info", `downloading cloudflared (~40 MB) from ${url}`);
  try {
    const res = await fetch(url, { redirect: "follow" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    await Bun.write(BIN_PATH, res);
    if (process.platform !== "win32") {
      Bun.spawnSync(["chmod", "+x", BIN_PATH]);
    }
    log("info", "cloudflared ready");
    return BIN_PATH;
  } catch (err) {
    log("error", `cloudflared download failed: ${(err as Error).message}`);
    return null;
  }
}

export interface TunnelHandle {
  state: TunnelState;
  stop: () => void;
}

/**
 * Opens a TryCloudflare quick tunnel to `localUrl` (no account, outbound only).
 * The public hostname is random per start, which is why the launcher bakes it
 * into the notebook source at push time.
 */
export async function startQuickTunnel(
  localUrl: string,
  log: Logger,
  onReady: (url: string) => void,
): Promise<TunnelHandle | null> {
  const bin = await ensureCloudflared(log);
  if (!bin) return null;

  const state: TunnelState = { mode: "quick", url: null, status: "starting", since: Date.now() };
  const proc = Bun.spawn([bin, "tunnel", "--no-autoupdate", "--url", localUrl], {
    stdout: "pipe",
    stderr: "pipe",
    env: { ...process.env, TUNNEL_LOGLEVEL: "info" },
  });

  let stopped = false;
  const pattern = /https:\/\/[a-z0-9-]+\.trycloudflare\.com/;

  const pump = async (stream: ReadableStream<Uint8Array> | null) => {
    if (!stream) return;
    const decoder = new TextDecoder();
    let buffer = "";
    for await (const chunk of stream) {
      buffer += decoder.decode(chunk, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        if (!state.url) {
          const match = trimmed.match(pattern);
          if (match) {
            state.url = match[0];
            state.status = "up";
            log("info", `tunnel up: ${state.url}`);
            onReady(state.url);
            continue;
          }
        }
        if (/ERR|error|failed/i.test(trimmed) && !/no error/i.test(trimmed)) {
          log("warn", `cloudflared: ${trimmed.slice(0, 240)}`);
        }
      }
    }
  };

  void pump(proc.stdout as ReadableStream<Uint8Array>);
  void pump(proc.stderr as ReadableStream<Uint8Array>);

  void proc.exited.then((code) => {
    if (stopped) return;
    state.status = "error";
    state.detail = `cloudflared exited with code ${code}`;
    log("error", state.detail);
  });

  // Fail fast if the binary cannot start at all.
  await Bun.sleep(1500);
  if (state.status === "starting") {
    log("warn", "tunnel not up yet; still trying in the background");
  }

  return {
    state,
    stop: () => {
      stopped = true;
      try {
        proc.kill();
      } catch {
        /* already dead */
      }
    },
  };
}
