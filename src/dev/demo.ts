/**
 * Demo cluster: hub (no cloudflared) + mock GPU node + mock storage node.
 *   bun run demo
 * Proves routing, packing, ledger, SSE and the dashboard without spending Kaggle quota.
 */
const env = {
  ...process.env,
  HUB_PUBLIC_URL: process.env.HUB_PUBLIC_URL || "http://127.0.0.1:8788",
  NODE_SECRET: process.env.NODE_SECRET || "demo-secret-please-change",
};
process.env.NODE_SECRET = env.NODE_SECRET;

const hub = Bun.spawn([process.execPath, "src/hub/index.ts"], {
  cwd: process.cwd(),
  env,
  stdout: "inherit",
  stderr: "inherit",
});

await Bun.sleep(1800);

const nodes = ["node2", "node1"].map((id) =>
  Bun.spawn([process.execPath, "src/dev/mock-node.ts", id === "node1" ? "gpu" : "storage"], {
    cwd: process.cwd(),
    env: { ...env, MOCK_ID: id },
    stdout: "inherit",
    stderr: "inherit",
  }),
);

console.log("\n  dashboard → http://127.0.0.1:8789\n  ctrl-c to stop\n");

const stop = () => {
  for (const p of nodes) p.kill();
  hub.kill();
  process.exit(0);
};
process.on("SIGINT", stop);
process.on("SIGTERM", stop);

await hub.exited;
stop();
