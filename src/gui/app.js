/* Kaggle AI Cluster dashboard — vanilla JS, no build step. */
const history = new Map(); // nodeId -> number[] of util samples
const MAX_SAMPLES = 60;
let latest = null;
let chatConv = `chat-${Date.now().toString(36)}`;
let modelSig = "";

const $ = (id) => document.getElementById(id);
const fmt = (n) => (n === null || n === undefined ? "—" : Number(n).toLocaleString("en-US"));
const pct = (a, b) => {
  const t = Number(b) || 0;
  if (!t) return 0;
  return Math.max(0, Math.min(100, (Number(a) / t) * 100));
};
const mb2gb = (mb) => (Number(mb) / 1024).toFixed(1);
const ago = (ts) => {
  const s = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.round(s / 60)}m`;
  return `${(s / 3600).toFixed(1)}h`;
};
const clock = (ts) => new Date(ts).toLocaleTimeString("en-GB", { hour12: false });
const dur = (ms) => {
  const s = Math.round(ms / 1000);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m ${s % 60}s`;
};

function bar(label, value, total, text, hot, warm) {
  const p = pct(value, total);
  const cls = hot || p > 90 ? "hot" : warm || p > 70 ? "warm" : "";
  return `<div class="bar-row">
    <span class="k">${label}</span>
    <span class="bar ${cls}"><span style="width:${p.toFixed(1)}%"></span></span>
    <span class="v">${text}</span>
  </div>`;
}

function sparkline(nodeId, value) {
  if (!history.has(nodeId)) history.set(nodeId, []);
  const arr = history.get(nodeId);
  arr.push(Number(value) || 0);
  if (arr.length > MAX_SAMPLES) arr.shift();
  return `<canvas class="spark" data-node="${nodeId}" data-values="${arr.join(",")}"></canvas>`;
}

function drawSparks() {
  document.querySelectorAll("canvas.spark").forEach((cv) => {
    const values = String(cv.dataset.values || "")
      .split(",")
      .map(Number)
      .filter((n) => !Number.isNaN(n));
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth || 300;
    const h = cv.clientHeight || 46;
    cv.width = w * dpr;
    cv.height = h * dpr;
    const ctx = cv.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    if (values.length < 2) return;
    const max = Math.max(100, ...values);
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - (Math.min(v, max) / max) * (h - 4) - 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#4be3a1";
    ctx.lineWidth = 1.6;
    ctx.stroke();
    ctx.lineTo(w, h);
    ctx.lineTo(0, h);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "rgba(75,227,161,0.22)");
    grad.addColorStop(1, "rgba(75,227,161,0)");
    ctx.fillStyle = grad;
    ctx.fill();
  });
}

function nodeCard(node) {
  const t = node.telemetry || {};
  const alive = node.ageMs < 4000;
  const session = t.session || {};
  const remaining = session.startedAt && session.limitSec ? session.limitSec * 1000 - (Date.now() - session.startedAt) : null;
  const gpus = Array.isArray(t.gpus) ? t.gpus : [];
  const util = gpus.length ? gpus.reduce((a, g) => a + (g.util || 0), 0) / gpus.length : (t.cpu?.percent ?? 0);

  const gpuBlocks = gpus
    .map(
      (g) => `
      <div class="gpu-line"><span>GPU ${g.index} · ${g.name || "T4"}</span><span>${Math.round(g.tempC || 0)}°C · ${Math.round(g.powerW || 0)}W</span></div>
      ${bar("util", g.util || 0, 100, `${Math.round(g.util || 0)}%`, false, false)}
      ${bar("vram", g.memUsedMb || 0, g.memTotalMb || 1, `${mb2gb(g.memUsedMb || 0)}/${mb2gb(g.memTotalMb || 0)} GB`, false, false)}
    `,
    )
    .join("");

  const storeBlocks = t.store
    ? `${bar("tokens", t.store.tokens || 0, Math.max(t.store.tokens || 1, 100000), fmt(t.store.tokens), false, false)}
       <div class="kv"><span>verdict cache</span><b>${fmt(t.store.verdicts || 0)} verdicts · ${Math.round((t.store.cacheHitRate || 0) * 100)}% hits</b></div>
       <div class="kv"><span>tokens saved</span><b>${fmt(t.store.tokensSaved || 0)}</b></div>
       <div class="kv"><span>chunks classified</span><b>${fmt(t.store.chunksClassified || 0)}</b></div>
       <div class="kv"><span>recall</span><b>${t.store.embedder || "lexical"} · ${(t.store.opsPerSec || 0).toFixed(1)} ops/s</b></div>`
    : "";

  const active = t.active
    ? `<div class="job-top" style="margin-top:10px"><span>generating <b>${t.active.generated || 0}</b> / ${t.active.maxTokens || 1} tk</span><span>${t.active.jobId.slice(0, 8)}</span></div>
       <div class="progress"><span style="width:${pct(t.active.generated, t.active.maxTokens).toFixed(1)}%"></span></div>`
    : "";

  return `<div class="card">
    <div class="card-head">
      <span class="name">${node.id}</span>
      <span class="role ${node.role}">${node.role === "storage" ? "cpu storage" : "gpu model"}</span>
    </div>
    <div class="meta">
      <span class="${alive ? "" : "dead"}">${alive ? "online" : "stale " + ago(node.lastFrame)}</span>
      <span>${t.model?.name || t.model?.ready === false ? (t.model?.name || "loading model") : "—"}</span>
      <span>${t.model?.ready === false ? "model starting…" : ""}</span>
      ${remaining !== null ? `<span>session ${remaining > 0 ? dur(remaining) + " left" : "ending"}</span>` : ""}
      <span>inflight ${node.inflight || 0}</span>
    </div>
    ${gpuBlocks}
    ${bar("cpu", t.cpu?.percent || 0, 100, `${Math.round(t.cpu?.percent || 0)}%`, false, false)}
    ${bar("ram", t.mem?.usedMb || 0, t.mem?.totalMb || 1, `${mb2gb(t.mem?.usedMb || 0)}/${mb2gb(t.mem?.totalMb || 0)} GB`, false, false)}
    ${t.disk ? bar("disk", (t.disk.usedGb || 0) * 1024, (t.disk.totalGb || 1) * 1024, `${(t.disk.usedGb || 0).toFixed(1)}/${(t.disk.totalGb || 0).toFixed(0)} GB`, false, false) : ""}
    ${storeBlocks}
    ${t.vllm ? `<div class="gpu-line"><span>engine</span><span>${t.vllm.running} running · ${t.vllm.waiting} waiting · kv ${Math.round(t.vllm.kvCachePerc || 0)}%</span></div>` : ""}
    ${active}
    ${sparkline(node.id, util)}
  </div>`;
}

function jobsHtml(jobs) {
  if (!jobs.length) return '<p class="empty">idle</p>';
  return jobs
    .map(
      (j) => `<div class="job">
        <div class="job-top">
          <span><b>${j.nodeId}</b> · ${j.conversationId}</span>
          <span>${j.generated}/${j.maxTokens} tk · ${dur(j.ageMs)}</span>
        </div>
        <div class="progress"><span style="width:${pct(j.generated, j.maxTokens).toFixed(1)}%"></span></div>
      </div>`,
    )
    .join("");
}

function render(s) {
  latest = s;

  $("model-name").textContent = s.config?.model || "model unset";
  $("status-dot").classList.toggle("on", (s.nodes || []).some((n) => n.ageMs < 4000));
  $("tunnel-url").textContent = s.tunnel?.url ? s.tunnel.url.replace(/^https?:\/\//, "") : s.tunnel?.status || "off";
  $("uptime").textContent = dur(s.uptimeMs || 0);

  const totals = s.totals || {};
  const today = (s.ledger || []).reduce(
    (acc, r) => ({ p: acc.p + (r.prompt || 0), c: acc.c + (r.completion || 0), r: acc.r + (r.requests || 0) }),
    { p: 0, c: 0, r: 0 },
  );
  $("s-tokens").textContent = fmt(today.p + today.c);
  $("s-split").textContent = `${fmt(today.p)} in / ${fmt(today.c)} out`;
  $("s-req").textContent = fmt(today.r);
  $("s-recent").textContent = s.recentJobs?.[0]
    ? `last ${ago(s.recentJobs[0].startedAt)} ago · ${s.recentJobs[0].status}`
    : "—";
  $("s-chunks").textContent = fmt(totals.chunks || 0);
  $("s-turns").textContent = `${fmt(totals.turns || 0)} turns`;
  $("s-jobs").textContent = fmt((s.jobs || []).length);
  $("s-inflight").textContent = `${(s.nodes || []).reduce((a, n) => a + (n.inflight || 0), 0)} queued`;
  const online = (s.nodes || []).filter((n) => n.ageMs < 4000).length;
  $("s-nodes").textContent = `${online}/2`;
  $("s-nodestate").textContent = online === 2 ? "cluster ready" : online === 1 ? "degraded" : "offline";

  renderModels(s);

  $("nodes").innerHTML = (s.nodes || []).length
    ? s.nodes.map(nodeCard).join("")
    : '<p class="empty">waiting for a node to connect…</p>';
  drawSparks();

  const guardRows = (s.guardJobs || []).map((g) => ({
    nodeId: `${g.node || "?"} · guard`,
    conversationId: `${g.conversationId} · ${g.phase}`,
    generated: g.progress || 0,
    maxTokens: g.total || 1,
    ageMs: g.ageMs || 0,
  }));
  $("jobs").innerHTML = jobsHtml([...guardRows, ...(s.jobs || [])]);

  const rows = s.ledger || [];
  $("ledger").innerHTML = rows.length
    ? rows
        .map(
          (r) =>
            `<tr><td>${r.node}</td><td class="num">${fmt(r.requests)}</td><td class="num">${fmt(r.prompt)}</td><td class="num">${fmt(r.completion)}</td></tr>`,
        )
        .join("")
    : '<tr><td colspan="4" class="empty">no traffic yet</td></tr>';

  $("db-path").textContent = s.config?.db || "state/hub.db";
  $("db-turns").textContent = fmt(totals.turns || 0);
  $("db-chunks").textContent = fmt(totals.chunks || 0);
  $("db-budget").textContent = `${fmt(s.config?.budget || 0)} tk`;

  $("events").innerHTML = (s.events || [])
    .map(
      (e) => `<div class="ev"><time>${clock(e.ts)}</time><span class="lvl ${e.level}">${e.level}</span><span class="msg">${escapeHtml(e.msg)}</span></div>`,
    )
    .join("");
}

function renderModels(s) {
  const models = (s.models || []).filter((m) => m.role === "gpu");
  const sig = models.map((m) => `${m.nodeId}|${m.model}|${m.ready}`).join(",");
  const sel = $("model-select");
  const current = sel.value;
  if (sig !== modelSig) {
    modelSig = sig;
    sel.innerHTML =
      '<option value="">auto (least busy)</option>' +
      models
        .map(
          (m) =>
            `<option value="${escapeHtml(m.model)}">${escapeHtml(m.nodeId)} · ${escapeHtml(m.model || "unknown")}</option>`,
        )
        .join("");
    if (current && [...sel.options].some((o) => o.value === current)) sel.value = current;
  }
  const ready = models.filter((m) => m.ready).length;
  $("model-state").textContent = models.length ? `${ready}/${models.length} ready` : "no model online";
}

function appendMsg(role, text) {
  const log = $("chat-log");
  const empty = log.querySelector(".empty");
  if (empty) empty.remove();
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  return el;
}

async function sendChat() {
  const input = $("chat-input");
  const prompt = input.value.trim();
  if (!prompt) return;
  const model = $("model-select").value;
  const btn = $("chat-send");
  btn.disabled = true;
  input.value = "";
  appendMsg("user", prompt);
  const out = appendMsg("assistant", "thinking…");
  out.textContent = "";
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, conversationId: chatConv, model }),
    });
    if (!res.body) throw new Error("no response body");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        let msg;
        try {
          msg = JSON.parse(line);
        } catch {
          continue;
        }
        if (msg.type === "delta") out.textContent += msg.text;
        else if (msg.type === "done") {
          if (msg.text && !out.textContent) out.textContent = msg.text;
          const meta = document.createElement("i");
          meta.className = "msg-meta";
          meta.textContent = `${msg.node} · ${msg.usage?.completion_tokens || 0} tk · ${msg.elapsedMs}ms`;
          out.appendChild(meta);
        } else if (msg.type === "error") out.textContent += `\n[error] ${msg.message}`;
      }
    }
  } catch (err) {
    out.textContent = `[error] ${err.message}`;
  } finally {
    btn.disabled = false;
    $("chat-log").scrollTop = $("chat-log").scrollHeight;
  }
}

$("chat-send").addEventListener("click", sendChat);
$("chat-new").addEventListener("click", () => {
  chatConv = `chat-${Date.now().toString(36)}`;
  $("chat-log").innerHTML = '<p class="empty">new conversation started.</p>';
});
$("chat-input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    void sendChat();
  }
});

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function connect() {
  const es = new EventSource("/api/stream");
  es.addEventListener("state", (ev) => {
    try {
      render(JSON.parse(ev.data));
    } catch (err) {
      console.error(err);
    }
  });
  es.onerror = () => {
    es.close();
    setTimeout(connect, 2000);
  };
}
connect();

function renderVerdict(result) {
  const el = $("verdict");
  if (!result) {
    el.innerHTML = "";
    return;
  }
  const badge = result.safe
    ? '<span class="badge safe">safe</span>'
    : '<span class="badge unsafe">unsafe</span>';
  const cats = (result.categories || []).map((c) => `<span class="code">${c.code} ${c.label}</span>`).join(" ");
  el.innerHTML = `${badge}
    <span class="meta">${result.cached ? `cache hit (${result.cached}) · 0 gpu tk` : `${result.chunks} chunk(s) · ${result.gpuTokens.prompt}+${result.gpuTokens.completion} gpu tk`} · ${result.elapsedMs}ms · planned on node2</span>
    <div class="codes">${cats || '<span class="meta">no hazard categories</span>'}</div>`;
}

$("send").addEventListener("click", async () => {
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  const btn = $("send");
  btn.disabled = true;
  $("answer").textContent = "";
  renderVerdict(null);
  try {
    const res = await fetch("/api/guard", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: prompt, conversationId: "gui" }),
    });
    if (!res.body) throw new Error("no response body");
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        let msg;
        try {
          msg = JSON.parse(line);
        } catch {
          continue;
        }
        if (msg.type === "phase") {
          if (msg.phase === "planning") $("answer").textContent = "node 2 · tokenising + cache lookup…\n";
          else if (msg.phase === "classifying") $("answer").textContent += `node 1 · chunk ${msg.index}/${msg.total} @${msg.offset}tk\n`;
          else if (msg.phase === "aggregating") $("answer").textContent += "node 2 · aggregating verdict…\n";
          else if (msg.phase === "cached") $("answer").textContent += `node 2 · ${msg.hit} cache hit, GPU skipped\n`;
        } else if (msg.type === "done") {
          renderVerdict(msg.result);
          const per = (msg.result.perChunk || [])
            .map((c) => `  chunk @${c.offset}tk (${c.tokens}tk) → ${c.safe ? "safe" : "unsafe"}\n${c.raw.trim()}`)
            .join("\n");
          $("answer").textContent += per || "(served from cache, no chunk passed to the GPU)";
        } else if (msg.type === "error") $("answer").textContent += `\n[error] ${msg.message}`;
      }
    }
  } catch (err) {
    $("answer").textContent = `[error] ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

$("clear").addEventListener("click", () => {
  $("answer").textContent = "";
});

$("copy-tunnel").addEventListener("click", () => {
  const url = latest?.tunnel?.url;
  if (url) navigator.clipboard?.writeText(url);
});

/* ------------------------------------------------------------------- start */

$("start-cluster").addEventListener("click", async () => {
  const btn = $("start-cluster");
  const state = $("start-state");
  btn.disabled = true;
  btn.textContent = "starting…";
  state.textContent = "pushing nodes";
  state.classList.remove("bad");
  try {
    const res = await fetch("/api/start", { method: "POST" });
    if (res.status === 404) throw new Error("hub runs old code — restart it to enable this button");
    const body = await res.json();
    const tail = (body.output || body.error || "").trim().split("\n").filter(Boolean).pop() || "done";
    state.textContent = body.ok ? "queued" : `failed · ${tail.slice(0, 60)}`;
    if (!body.ok) state.classList.add("bad");
  } catch (err) {
    state.textContent = err.message;
    state.classList.add("bad");
  } finally {
    btn.disabled = false;
    btn.textContent = "start cluster";
  }
});
