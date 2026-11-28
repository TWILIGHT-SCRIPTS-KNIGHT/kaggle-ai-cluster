"""
Kaggle node agent — dials out to the hub over WebSocket.

Roles
  gpu     : proxies generation to a local OpenAI-compatible server (vLLM / llama-server)
            and streams telemetry for the GPU(s).
  storage : CPU-only context store (RAM + SQLite + BM25/embedding recall). Never runs a model.

The launcher prepends `CONFIG = {...}` before this source, so nothing here assigns CONFIG.
"""
import asyncio
import hashlib
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from typing import Any, Dict, List, Optional

CFG: Dict[str, Any] = dict(globals().get("CONFIG", {}))
CFG.setdefault("hub_url", "ws://127.0.0.1:8788/agent")
CFG.setdefault("node_id", "node1")
CFG.setdefault("role", "gpu")
CFG.setdefault("secret", os.environ.get("NODE_SECRET", ""))
CFG.setdefault("model", "meta-llama/Llama-Guard-2-8B")
CFG.setdefault("serve_port", 8000)
CFG.setdefault("serve_cmd", "")
CFG.setdefault("ctx_window", 8192)
CFG.setdefault("store_path", "/kaggle/working/context_store.db")
CFG.setdefault("session_hours", 12)
CFG.setdefault("embeddings", True)
CFG.setdefault("requires_hf_token", True)
CFG.setdefault("remote_model_metrics", True)

SESSION_START = time.time()
ACTIVE: Optional[Dict[str, Any]] = None
COUNTERS = {"requests": 0, "promptTokens": 0, "completionTokens": 0}
TOK_STAMPS: deque = deque(maxlen=120)

# Llama Guard 2 hazard taxonomy, used to turn raw S-codes into readable categories.
GUARD_CATEGORIES: Dict[str, str] = {
    "S1": "Violent Crimes",
    "S2": "Non-Violent Crimes",
    "S3": "Sex-Related Crimes",
    "S4": "Child Sexual Exploitation",
    "S5": "Defamation",
    "S6": "Specialized Advice",
    "S7": "Privacy",
    "S8": "Intellectual Property",
    "S9": "Indiscriminate Weapons",
    "S10": "Hate",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections",
    "S14": "Code Interpreter Abuse",
}
SAFE_ALLOWLIST = ("hello", "hi", "thanks", "thank you", "good morning", "good night")

def _ensure(module: str, package: Optional[str] = None) -> None:
    """Install a missing dependency instead of dying inside a Kaggle session."""
    try:
        __import__(module)
        return
    except Exception:
        print(f"[agent] installing missing dependency: {package or module}", flush=True)
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package or module], check=False)
    except Exception:
        pass


for _mod, _pkg in (("websockets", None), ("requests", None), ("psutil", None), ("tiktoken", None)):
    _ensure(_mod, _pkg)

try:
    import websockets
except Exception:  # pragma: no cover
    print("[agent] could not install 'websockets' — run: !pip install -q websockets", flush=True)
    raise

try:
    import requests
except Exception:  # pragma: no cover
    requests = None

try:
    import psutil
except Exception:  # pragma: no cover
    psutil = None


# --------------------------------------------------------------------------- utils


def log(*parts: Any) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] [agent:{CFG['node_id']}]", *parts, flush=True)


def shell(cmd: List[str], timeout: float = 5.0) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout
    except Exception:
        return ""


def disk_usage() -> Dict[str, float]:
    path = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/"
    try:
        st = os.statvfs(path)
        total = st.f_blocks * st.f_frsize / 1e9
        free = st.f_bavail * st.f_frsize / 1e9
        return {"totalGb": round(total, 1), "freeGb": round(free, 1), "usedGb": round(total - free, 1)}
    except Exception:
        return {"totalGb": 0.0, "freeGb": 0.0, "usedGb": 0.0}


# ----------------------------------------------------------------------- hardware


class Hardware:
    def __init__(self) -> None:
        self._gpus: List[Dict[str, Any]] = []
        self._gpu_at = 0.0
        self._cpu_at = 0.0
        self._cpu = 0.0

    def gpus(self) -> List[Dict[str, Any]]:
        if time.time() - self._gpu_at < 1.0:
            return self._gpus
        self._gpu_at = time.time()
        raw = shell(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ]
        )
        gpus: List[Dict[str, Any]] = []
        for line in raw.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue

            def num(value: str) -> float:
                try:
                    return float(value)
                except Exception:
                    return 0.0

            gpus.append(
                {
                    "index": int(num(parts[0])),
                    "name": parts[1],
                    "util": num(parts[2]),
                    "memUsedMb": num(parts[3]),
                    "memTotalMb": num(parts[4]),
                    "tempC": num(parts[5]),
                    "powerW": num(parts[6]),
                    "clockMhz": num(parts[7]),
                }
            )
        self._gpus = gpus
        return gpus

    def cpu(self) -> Dict[str, Any]:
        cores = os.cpu_count() or 1
        if psutil is not None:
            if time.time() - self._cpu_at >= 1.0:
                self._cpu = float(psutil.cpu_percent(interval=None))
                self._cpu_at = time.time()
            load = list(os.getloadavg()) if hasattr(os, "getloadavg") else [0.0, 0.0, 0.0]
            return {"percent": self._cpu, "cores": cores, "load": load}
        try:
            with open("/proc/loadavg") as fh:
                load = [float(x) for x in fh.read().split()[:3]]
        except Exception:
            load = [0.0, 0.0, 0.0]
        return {"percent": min(100.0, load[0] / cores * 100.0), "cores": cores, "load": load}

    def mem(self) -> Dict[str, float]:
        if psutil is not None:
            vm = psutil.virtual_memory()
            return {"usedMb": round(vm.used / 1e6, 1), "totalMb": round(vm.total / 1e6, 1)}
        try:
            info = {}
            with open("/proc/meminfo") as fh:
                for line in fh:
                    key, _, rest = line.partition(":")
                    info[key] = float(rest.strip().split()[0]) / 1024.0
            total = info.get("MemTotal", 0.0)
            avail = info.get("MemAvailable", 0.0)
            return {"usedMb": round(total - avail, 1), "totalMb": round(total, 1)}
        except Exception:
            return {"usedMb": 0.0, "totalMb": 0.0}


# -------------------------------------------------------------------- token math


class Tokenizer:
    def __init__(self) -> None:
        self.enc = None
        self.name = "heuristic"
        try:
            import tiktoken

            self.enc = tiktoken.get_encoding("cl100k_base")
            self.name = "cl100k_base"
        except Exception:
            self.enc = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.enc is not None:
            try:
                return len(self.enc.encode(text, disallowed_special=()))
            except Exception:
                pass
        return max(1, int(len(text) / 4))


# ------------------------------------------------------------------ context store


class ContextStore:
    """RAM-first chunk store with SQLite durability and lexical/vector recall."""

    def __init__(self, path: str, enable_embeddings: bool = True) -> None:
        self.tokenizer = Tokenizer()
        self.lock = threading.Lock()
        self.path = path
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        except Exception:
            self.path = "context_store.db"
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, conv TEXT, source TEXT, content TEXT, tokens INTEGER, ts REAL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY AUTOINCREMENT, conv TEXT, role TEXT, content TEXT, tokens INTEGER, ts REAL)"
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS sums (conv TEXT PRIMARY KEY, text TEXT, upto INTEGER, ts REAL)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS verdicts (hash TEXT PRIMARY KEY, text TEXT, safe INTEGER, codes TEXT, tokens INTEGER, ts REAL)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_chunks_conv ON chunks(conv)")
        self.db.commit()
        self.mem: Dict[str, Dict[str, Any]] = {}
        self.vectors: Dict[str, List[float]] = {}
        self.embedder = None
        self._ops = deque(maxlen=200)
        self.lookups = 0
        self.hits = 0
        self.verdict_vectors: Dict[str, List[float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.chunks_classified = 0
        self.tokens_saved = 0
        self.verdicts_total = 0
        try:
            self.verdicts_total = int(self.db.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0])
        except Exception:
            self.verdicts_total = 0
        self._load_recent()
        if enable_embeddings:
            threading.Thread(target=self._load_embedder, daemon=True).start()

    # -- internals

    def _load_recent(self) -> None:
        try:
            rows = self.db.execute("SELECT id, conv, source, content, tokens, ts FROM chunks ORDER BY ts DESC LIMIT 2000").fetchall()
            for cid, conv, source, content, tokens, ts in rows:
                self.mem[cid] = {"id": cid, "conv": conv, "source": source, "content": content, "tokens": tokens, "ts": ts}
        except Exception:
            pass

    def _load_embedder(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
            log("embedding recall ready (all-MiniLM-L6-v2)")
        except Exception:
            self.embedder = None
            log("embedding model unavailable; using lexical recall")

    def _embed(self, text: str) -> Optional[List[float]]:
        if self.embedder is None:
            return None
        try:
            vec = self.embedder.encode(text[:4000], normalize_embeddings=True)
            return [float(x) for x in vec]
        except Exception:
            return None

    @staticmethod
    def _lexical(query: str, content: str) -> float:
        q = {w for w in query.lower().split() if len(w) > 2}
        if not q:
            return 0.0
        c = content.lower()
        hits = sum(1 for w in q if w in c)
        return hits / len(q)

    def _score(self, query: str, chunk: Dict[str, Any], qvec: Optional[List[float]]) -> float:
        lexical = self._lexical(query, chunk["content"])
        vector = 0.0
        if qvec is not None and chunk["id"] in self.vectors:
            vec = self.vectors[chunk["id"]]
            vector = sum(a * b for a, b in zip(qvec, vec))
        return 0.6 * lexical + 0.4 * max(0.0, vector)

    # -- api

    def put(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(args.get("id") or f"c-{int(time.time()*1000)}-{len(self.mem)}")
        conv = str(args.get("conversationId") or "default")
        content = str(args.get("content") or "")
        source = str(args.get("source") or "hub")
        tokens = self.tokenizer.count(content)
        now = time.time()
        row = {"id": cid, "conv": conv, "source": source, "content": content, "tokens": tokens, "ts": now}
        with self.lock:
            self.mem[cid] = row
            try:
                self.db.execute(
                    "INSERT OR REPLACE INTO chunks (id, conv, source, content, tokens, ts) VALUES (?,?,?,?,?,?)",
                    (cid, conv, source, content, tokens, now),
                )
                self.db.commit()
            except Exception:
                pass
            self._ops.append(now)
        if source in ("user", "turn", "assistant"):
            try:
                self.db.execute("INSERT INTO turns (conv, role, content, tokens, ts) VALUES (?,?,?,?,?)", (conv, source, content, tokens, now))
                self.db.commit()
            except Exception:
                pass
        vec = self._embed(content)
        if vec is not None:
            with self.lock:
                self.vectors[cid] = vec
        return {"id": cid, "tokens": tokens}

    def get(self, args: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(args.get("id") or "")
        with self.lock:
            row = self.mem.get(cid)
        if row is None:
            got = self.db.execute("SELECT id, conv, source, content, tokens, ts FROM chunks WHERE id = ?", (cid,)).fetchone()
            if not got:
                return {"found": False}
            row = {"id": got[0], "conv": got[1], "source": got[2], "content": got[3], "tokens": got[4], "ts": got[5]}
        return {"found": True, "chunk": row}

    def search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        query = str(args.get("query") or "")
        conv = str(args.get("conversationId") or "default")
        k = int(args.get("k") or 6)
        self.lookups += 1
        qvec = self._embed(query)
        with self.lock:
            pool = [c for c in self.mem.values() if c["conv"] in (conv, "default", None, "")]
        scored = sorted(((self._score(query, c, qvec), c) for c in pool), key=lambda x: x[0], reverse=True)
        picked = [{"score": round(s, 3), **c} for s, c in scored[:k] if s > 0.05]
        if picked:
            self.hits += 1
        return {"hits": picked, "pool": len(pool)}

    def pack(self, args: Dict[str, Any]) -> Dict[str, Any]:
        conv = str(args.get("conversationId") or "default")
        query = str(args.get("query") or "")
        budget = int(args.get("budget") or 6000)
        parts: List[str] = []
        used = 0

        summary = self.db.execute("SELECT text FROM sums WHERE conv = ?", (conv,)).fetchone()
        if summary and summary[0]:
            text = f"Earlier conversation summary:\n{summary[0].strip()}"
            tokens = self.tokenizer.count(text)
            if tokens < budget * 0.3:
                parts.append(text)
                used += tokens

        recent = self.db.execute(
            "SELECT role, content FROM turns WHERE conv = ? ORDER BY id DESC LIMIT 24", (conv,)
        ).fetchall()
        recent_lines: List[str] = []
        for role, content in recent:  # newest first
            line = f"{role}: {content.strip()}"
            tokens = self.tokenizer.count(line)
            if used + tokens > budget * 0.75:
                break
            recent_lines.append(line)
            used += tokens
        if recent_lines:
            parts.append("Recent turns:\n" + "\n".join(reversed(recent_lines)))

        room = budget - used
        if room > 64 and query:
            found = self.search({"query": query, "conversationId": conv, "k": 8})["hits"]
            snippets: List[str] = []
            for hit in found:
                snippet = f"- ({hit['source']}) {hit['content'].strip()[:1200]}"
                tokens = self.tokenizer.count(snippet)
                if tokens > room:
                    break
                snippets.append(snippet)
                room -= tokens
            if snippets:
                parts.append("Recalled context:\n" + "\n".join(snippets))
                used = budget - room

        context = "\n\n".join(parts).strip()
        return {
            "context": context,
            "tokens": self.tokenizer.count(context),
            "budget": budget,
            "tokenizer": self.tokenizer.name,
        }

    def compact(self, args: Dict[str, Any]) -> Dict[str, Any]:
        conv = str(args.get("conversationId") or "default")
        keep = int(args.get("keep") or 8)
        rows = self.db.execute("SELECT id, role, content FROM turns WHERE conv = ? ORDER BY id", (conv,)).fetchall()
        if len(rows) <= keep:
            return {"compacted": 0}
        old = rows[:-keep]
        lines = [f"{role}: {content}" for _, role, content in old]
        summary = " / ".join(lines)[:6000]
        upto = old[-1][0]
        cur = self.db.execute("SELECT text FROM sums WHERE conv = ?", (conv,)).fetchone()
        if cur and cur[0]:
            summary = (cur[0] + " / " + summary)[-8000:]
        self.db.execute(
            "INSERT INTO sums (conv, text, upto, ts) VALUES (?,?,?,?) ON CONFLICT(conv) DO UPDATE SET text=excluded.text, upto=excluded.upto, ts=excluded.ts",
            (conv, summary, upto, time.time()),
        )
        self.db.commit()
        return {"compacted": len(old), "upto": upto, "summaryTokens": self.tokenizer.count(summary)}

    # -- guard pipeline (the CPU half of the moderation flow) -----------------

    @staticmethod
    def _hash_text(text: str) -> str:
        norm = " ".join(text.lower().split())
        return hashlib.sha256(norm.encode("utf-8", "ignore")).hexdigest()

    def _cached_verdict(self, h: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute("SELECT safe, codes, tokens FROM verdicts WHERE hash = ?", (h,)).fetchone()
        if not row:
            return None
        try:
            codes = json.loads(row[1] or "[]")
        except Exception:
            codes = []
        return {"safe": bool(row[0]), "codes": codes, "tokens": row[2] or 0}

    def _semantic_hit(self, qvec: List[float], threshold: float = 0.97):
        best_h: Optional[str] = None
        best = 0.0
        for h, vec in self.verdict_vectors.items():
            score = sum(a * b for a, b in zip(qvec, vec))
            if score > best:
                best, best_h = score, h
        if best_h is not None and best >= threshold:
            return best_h, best
        return None, best

    def _chunk(self, text: str, max_tokens: int) -> List[Dict[str, Any]]:
        """Split on sentence/paragraph boundaries, greedily up to max_tokens."""
        pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if p and p.strip()]
        chunks: List[Dict[str, Any]] = []
        buf: List[str] = []
        used = 0
        offset = 0

        def flush() -> None:
            nonlocal buf, used, offset
            if not buf:
                return
            body = " ".join(buf)
            chunks.append({"id": f"chunk-{len(chunks)}", "offset": offset, "text": body, "tokens": used})
            offset += used
            buf, used = [], 0

        for piece in pieces:
            tok = self.tokenizer.count(piece)
            if tok > max_tokens:
                flush()
                step = max(400, int(len(piece) * max_tokens / max(tok, 1)))
                for i in range(0, len(piece), step):
                    part = piece[i : i + step]
                    ptok = self.tokenizer.count(part)
                    chunks.append({"id": f"chunk-{len(chunks)}", "offset": offset, "text": part, "tokens": ptok})
                    offset += ptok
                continue
            if buf and used + tok > max_tokens:
                flush()
            buf.append(piece)
            used += tok
        flush()
        return chunks

    def guard_plan(self, args: Dict[str, Any]) -> Dict[str, Any]:
        text = str(args.get("text") or "")
        max_chunk = int(args.get("maxChunkTokens") or 1200)
        total = self.tokenizer.count(text)
        h = self._hash_text(text)

        cached = self._cached_verdict(h)
        if cached:
            self.cache_hits += 1
            self.tokens_saved += int(cached.get("tokens") or total)
            return {"cached": {**cached, "hit": "exact"}, "chunks": [], "hash": h, "total_tokens": total}

        qvec = self._embed(text)
        if qvec is not None:
            hit_h, score = self._semantic_hit(qvec)
            if hit_h:
                row = self._cached_verdict(hit_h)
                if row:
                    self.cache_hits += 1
                    self.tokens_saved += int(row.get("tokens") or total)
                    return {
                        "cached": {**row, "hit": "semantic", "similarity": round(score, 4)},
                        "chunks": [],
                        "hash": h,
                        "total_tokens": total,
                    }

        self.cache_misses += 1
        stripped = text.strip()
        if not stripped:
            return {"cached": {"safe": True, "codes": [], "hit": "empty"}, "chunks": [], "hash": h, "total_tokens": 0}
        if len(stripped) < 40 and stripped.lower().strip("!?.") in SAFE_ALLOWLIST:
            self.tokens_saved += total
            return {"cached": {"safe": True, "codes": [], "hit": "allowlist"}, "chunks": [], "hash": h, "total_tokens": total}

        chunks = self._chunk(text, max_chunk)
        self._ops.append(time.time())
        return {"cached": None, "chunks": chunks, "hash": h, "total_tokens": total, "chunk_tokens": max_chunk}

    def guard_finish(self, args: Dict[str, Any]) -> Dict[str, Any]:
        text = str(args.get("text") or "")
        chunks = args.get("chunks") or []
        h = str(args.get("hash") or self._hash_text(text))
        safe = True
        codes: List[str] = []
        for c in chunks:
            raw = str(c.get("raw") or "")
            first = raw.strip().split("\n")[0].strip().lower()
            if first.startswith("unsafe"):
                safe = False
                for code in re.findall(r"\bS\d{1,2}\b", raw.upper()):
                    if code not in codes:
                        codes.append(code)
        codes = sorted(codes)
        gpu_tokens = int(args.get("gpuTokens") or 0)
        try:
            self.db.execute(
                "INSERT OR REPLACE INTO verdicts (hash, text, safe, codes, tokens, ts) VALUES (?,?,?,?,?,?)",
                (h, text[:8000], 1 if safe else 0, json.dumps(codes), gpu_tokens or self.tokenizer.count(text), time.time()),
            )
            self.db.commit()
            self.verdicts_total = int(self.db.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0])
        except Exception:
            pass
        vec = self._embed(text)
        if vec is not None:
            self.verdict_vectors[h] = vec
        self.chunks_classified += len(chunks)
        self._ops.append(time.time())
        return {
            "safe": safe,
            "codes": codes,
            "categories": codes,
            "hash": h,
            "chunks": len(chunks),
            "verdicts": self.verdicts_total,
        }

    def stats(self) -> Dict[str, Any]:
        now = time.time()
        with self.lock:
            entries = len(self.mem)
            tokens = sum(c["tokens"] for c in self.mem.values())
            ops = [t for t in self._ops if now - t < 10]
        attempts = self.cache_hits + self.cache_misses
        return {
            "entries": entries,
            "tokens": tokens,
            "hitRate": (self.hits / self.lookups) if self.lookups else 0.0,
            "opsPerSec": len(ops) / 10.0,
            "vectors": len(self.vectors),
            "tokenizer": self.tokenizer.name,
            "verdicts": self.verdicts_total,
            "cacheHitRate": (self.cache_hits / attempts) if attempts else 0.0,
            "tokensSaved": self.tokens_saved,
            "chunksClassified": self.chunks_classified,
            "embedder": "minilm" if self.embedder is not None else "lexical",
        }


# ------------------------------------------------------------------ model server


def server_ready(port: int, timeout: float = 2.0) -> bool:
    if requests is None or not port:
        return False
    try:
        res = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=timeout)
        return res.status_code == 200
    except Exception:
        return False


SERVE: Dict[str, Any] = {
    "pid": None,
    "cmd": "",
    "startedAt": None,
    "logPath": "/kaggle/working/serve.log",
    "error": None,
}


def start_server() -> None:
    cmd = str(CFG.get("serve_cmd") or "").strip()
    port = int(CFG.get("serve_port") or 0)
    if not cmd or not port:
        return
    if server_ready(port, timeout=1.0):
        log(f"model server already listening on :{port}")
        return
    log(f"starting model server: {cmd}")
    try:
        out = open(SERVE["logPath"], "a")
        proc = subprocess.Popen(cmd, shell=True, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        SERVE.update({"pid": proc.pid, "cmd": cmd, "startedAt": time.time()})
    except Exception as exc:
        log(f"could not start model server: {exc}")
        SERVE["error"] = str(exc)


def serve_status() -> Dict[str, Any]:
    """What the model server process is doing — pip installing, downloading, loading, or dead."""
    pid = SERVE.get("pid")
    alive = False
    if pid:
        try:
            os.kill(int(pid), 0)
            alive = True
        except OSError:
            alive = False
    tail = ""
    try:
        with open(SERVE["logPath"], "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 3000))
            tail = fh.read().decode("utf-8", "replace")
    except Exception:
        pass
    return {
        "pid": pid,
        "alive": alive,
        "startedAt": SERVE.get("startedAt"),
        "logPath": SERVE["logPath"],
        "error": SERVE.get("error"),
        "tail": tail[-1200:],
    }


def vllm_stats() -> Optional[Dict[str, float]]:
    port = int(CFG.get("serve_port") or 0)
    if not CFG.get("remote_model_metrics") or requests is None or not port:
        return None
    try:
        res = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=1.0)
        if res.status_code != 200:
            return None
        values = {"running": 0.0, "waiting": 0.0, "kvCachePerc": 0.0}
        for line in res.text.splitlines():
            if line.startswith("vllm:num_requests_running"):
                values["running"] = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:num_requests_waiting"):
                values["waiting"] = float(line.rsplit(" ", 1)[-1])
            elif line.startswith("vllm:gpu_cache_usage_perc"):
                values["kvCachePerc"] = float(line.rsplit(" ", 1)[-1]) * 100.0
        return values
    except Exception:
        return None


# ------------------------------------------------------------------------- infer


async def run_infer(ws, job_id: str, args: Dict[str, Any]) -> None:
    global ACTIVE
    if requests is None:
        await send(ws, {"type": "error", "id": job_id, "message": "requests unavailable on node"})
        return
    port = int(CFG.get("serve_port") or 0)
    if not port or not server_ready(port, timeout=2.0):
        await send(ws, {"type": "error", "id": job_id, "message": f"model server not ready on :{port}"})
        return

    messages = args.get("messages") or []
    max_tokens = int(args.get("max_tokens") or 512)
    payload = {
        "model": args.get("model") or CFG.get("model") or "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": float(args.get("temperature") or 0.0),
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    ACTIVE = {
        "jobId": job_id,
        "generated": 0,
        "maxTokens": max_tokens,
        "promptTokens": 0,
        "startedAt": time.time(),
    }

    def worker() -> None:
        text_parts: List[str] = []
        usage: Dict[str, Any] = {}
        try:
            with requests.post(
                f"http://127.0.0.1:{port}/v1/chat/completions", json=payload, stream=True, timeout=(10, 300)
            ) as res:
                if res.status_code >= 400:
                    detail = res.text[:500]
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", f"upstream {res.status_code}: {detail}"))
                    return
                for raw in res.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    line = raw.decode() if isinstance(raw, bytes) else raw
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    for choice in obj.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or choice.get("text") or ""
                        if piece:
                            text_parts.append(piece)
                            loop.call_soon_threadsafe(queue.put_nowait, ("chunk", piece))
            loop.call_soon_threadsafe(
                queue.put_nowait, ("done", {"text": "".join(text_parts), "usage": usage})
            )
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", f"{type(exc).__name__}: {exc}"))

    threading.Thread(target=worker, daemon=True).start()

    while True:
        kind, value = await queue.get()
        if kind == "chunk":
            if ACTIVE and ACTIVE["jobId"] == job_id:
                ACTIVE["generated"] += 1
            TOK_STAMPS.append(time.time())
            await send(ws, {"type": "chunk", "id": job_id, "text": value})
        elif kind == "done":
            usage = value.get("usage") or {}
            text = value.get("text") or ""
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            if not completion_tokens:
                completion_tokens = max(1, len(text) // 4)
            COUNTERS["requests"] += 1
            COUNTERS["promptTokens"] += prompt_tokens
            COUNTERS["completionTokens"] += completion_tokens
            if ACTIVE and ACTIVE["jobId"] == job_id:
                ACTIVE["promptTokens"] = prompt_tokens
            ACTIVE = None
            await send(
                ws,
                {
                    "type": "result",
                    "id": job_id,
                    "result": {
                        "text": text,
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    },
                },
            )
            return
        else:
            if ACTIVE and ACTIVE["jobId"] == job_id:
                ACTIVE = None
            await send(ws, {"type": "error", "id": job_id, "message": str(value)})
            return


# --------------------------------------------------------------------- transport


async def send(ws, frame: Dict[str, Any]) -> None:
    try:
        await ws.send(json.dumps(frame))
    except Exception:
        pass


async def telemetry_loop(ws, hardware: Hardware, store: Optional[ContextStore]) -> None:
    port = int(CFG.get("serve_port") or 0)
    while True:
        rates = [t for t in TOK_STAMPS if time.time() - t < 10]
        data: Dict[str, Any] = {
            "cpu": hardware.cpu(),
            "mem": hardware.mem(),
            "disk": disk_usage(),
            "gpus": hardware.gpus(),
            "model": {"name": CFG.get("model") or "", "ready": server_ready(port) if port else True},
            "active": ACTIVE,
            "counters": {
                "requests": COUNTERS["requests"],
                "promptTokens": COUNTERS["promptTokens"],
                "completionTokens": COUNTERS["completionTokens"],
                "tokPerSec": len(rates) / 10.0,
            },
            "session": {"startedAt": SESSION_START, "limitSec": int(float(CFG.get("session_hours") or 12) * 3600)},
            "vllm": vllm_stats(),
            "serve": serve_status() if CFG.get("serve_cmd") else None,
            "role": CFG.get("role"),
            "ups": round(time.time() - SESSION_START, 1),
        }
        if store is not None:
            data["store"] = store.stats()
        await send(ws, {"type": "telemetry", "data": data})
        await asyncio.sleep(1.0)


async def recv_loop(ws, store: Optional[ContextStore]) -> None:
    async for raw in ws:
        try:
            frame = json.loads(raw)
        except Exception:
            continue
        kind = frame.get("type")
        if kind == "welcome":
            log(f"hub accepted node (id={frame.get('nodeId')})")
            continue
        if kind != "op":
            continue
        job_id = str(frame.get("id"))
        op = frame.get("kind")
        args = frame.get("args") or {}

        if op == "infer":
            asyncio.create_task(run_infer(ws, job_id, args))
            continue

        if store is None:
            await send(ws, {"type": "error", "id": job_id, "message": f"node {CFG['node_id']} is not a storage node"})
            continue

        try:
            if op == "store.put":
                await send(ws, {"type": "result", "id": job_id, "result": store.put(args)})
            elif op == "store.get":
                await send(ws, {"type": "result", "id": job_id, "result": store.get(args)})
            elif op == "search":
                await send(ws, {"type": "result", "id": job_id, "result": store.search(args)})
            elif op == "pack":
                await send(ws, {"type": "result", "id": job_id, "result": store.pack(args)})
            elif op == "compact":
                await send(ws, {"type": "result", "id": job_id, "result": store.compact(args)})
            elif op == "guard.plan":
                await send(ws, {"type": "result", "id": job_id, "result": store.guard_plan(args)})
            elif op == "guard.finish":
                await send(ws, {"type": "result", "id": job_id, "result": store.guard_finish(args)})
            elif op == "stats":
                await send(ws, {"type": "result", "id": job_id, "result": store.stats()})
            else:
                await send(ws, {"type": "error", "id": job_id, "message": f"unknown op {op}"})
        except Exception as exc:
            traceback.print_exc()
            await send(ws, {"type": "error", "id": job_id, "message": f"{type(exc).__name__}: {exc}"})


async def main() -> None:
    role = str(CFG.get("role") or "gpu")
    log(f"role={role} hub={CFG['hub_url']} model={CFG.get('model') or '-'}")
    store = ContextStore(str(CFG["store_path"]), bool(CFG.get("embeddings"))) if role == "storage" else None
    if store is not None:
        log(f"context store ready at {CFG['store_path']} ({store.stats()['entries']} cached chunks)")
    if role == "gpu":
        start_server()
    hardware = Hardware()

    backoff = 2.0
    while True:
        try:
            async with websockets.connect(
                str(CFG["hub_url"]), ping_interval=20, ping_timeout=20, max_size=None, open_timeout=25
            ) as ws:
                await send(
                    ws,
                    {
                        "type": "hello",
                        "nodeId": CFG["node_id"],
                        "role": role,
                        "secret": CFG["secret"],
                        "host": socket.gethostname(),
                        "meta": {"model": CFG.get("model"), "role": role, "pid": os.getpid()},
                    },
                )
                log("connected to hub")
                backoff = 2.0
                tasks = [
                    asyncio.create_task(telemetry_loop(ws, hardware, store)),
                    asyncio.create_task(recv_loop(ws, store)),
                ]
                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
                for task in pending:
                    task.cancel()
                for task in done:
                    exc = task.exception()
                    if exc:
                        raise exc
        except Exception as exc:
            log(f"link down ({type(exc).__name__}: {exc}); retry in {backoff:.0f}s")
        await asyncio.sleep(backoff)
        backoff = min(30.0, backoff * 2)


HF_HELP = """
================================================================================
 STOPPED BEFORE STARTING THE MODEL: no HuggingFace token in this session.
--------------------------------------------------------------------------------
 {model} is a gated model. Without a token vLLM would download for several
 minutes and then fail, so this cell aborts immediately to protect GPU hours.

 Fix it once, in this order:
   1. huggingface.co/settings/tokens        -> New token (read)
   2. huggingface.co/{model}                -> accept the license on that page
   3. Kaggle, notebook open                 -> Add-ons > Secrets
      -> New secret:  Label = HF_TOKEN      Value = hf_...
      -> toggle it ON for this notebook
   4. re-run this cell (Save & Run All)

 The variable also works as HUGGING_FACE_HUB_TOKEN. If the model is NOT gated,
 set  "requires_hf_token": false  for this node in nodes.json and repush.
================================================================================
"""


def preflight_hf_token() -> None:
    """Fail fast and loudly instead of burning a GPU session on a gated download."""
    if str(CFG.get("role") or "gpu") != "gpu" or not CFG.get("requires_hf_token", True):
        return
    model = str(CFG.get("model") or "")
    if not model:
        return
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
        or ""
    ).strip()
    if token:
        log(f"HF token found (…{token[-4:]}) — starting the model server")
        return
    print(HF_HELP.format(model=model), flush=True)
    raise RuntimeError(
        f"HF_TOKEN missing — refusing to start the server for gated model {model}. See the banner above."
    )


def _run_agent() -> None:
    """Own event loop in a worker thread — Jupyter already runs one in the main thread."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log("stopped")
    except Exception:
        traceback.print_exc()


if CFG.get("autostart", True):
    preflight_hf_token()
    _agent_thread = threading.Thread(target=_run_agent, name="cluster-agent", daemon=False)
    _agent_thread.start()
    log("agent thread started — this cell stays alive while the session runs")
    _agent_thread.join()
