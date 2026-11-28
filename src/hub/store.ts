import { Database } from "bun:sqlite";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";

export interface Turn {
  id: number;
  conv: string;
  role: string;
  content: string;
  tokens: number;
  ts: number;
}

export interface Chunk {
  id: string;
  conv: string;
  source: string;
  content: string;
  tokens: number;
  ts: number;
}

export interface LedgerRow {
  day: string;
  node: string;
  prompt: number;
  completion: number;
  requests: number;
}

const SCHEMA = `
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conv TEXT NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL,
  tokens INTEGER NOT NULL,
  ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_conv ON turns(conv, id DESC);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,
  conv TEXT NOT NULL,
  source TEXT NOT NULL,
  content TEXT NOT NULL,
  tokens INTEGER NOT NULL,
  ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_conv ON chunks(conv);

CREATE TABLE IF NOT EXISTS summaries (
  conv TEXT PRIMARY KEY,
  text TEXT NOT NULL,
  upto INTEGER NOT NULL,
  ts INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger (
  day TEXT NOT NULL,
  node TEXT NOT NULL,
  prompt INTEGER NOT NULL DEFAULT 0,
  completion INTEGER NOT NULL DEFAULT 0,
  requests INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (day, node)
);

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts INTEGER NOT NULL,
  level TEXT NOT NULL,
  msg TEXT NOT NULL
);
`;

export function today(): string {
  return new Date().toISOString().slice(0, 10);
}

export class Store {
  db: Database;

  constructor(path = "state/hub.db") {
    mkdirSync(dirname(path), { recursive: true });
    this.db = new Database(path, { create: true });
    this.db.exec(SCHEMA);
  }

  addTurn(conv: string, role: string, content: string, tokens: number): void {
    this.db
      .query("INSERT INTO turns (conv, role, content, tokens, ts) VALUES (?, ?, ?, ?, ?)")
      .run(conv, role, content, tokens, Date.now());
  }

  turns(conv: string, limit = 40): Turn[] {
    return this.db
      .query("SELECT * FROM turns WHERE conv = ? ORDER BY id DESC LIMIT ?")
      .all(conv, limit) as Turn[];
  }

  setSummary(conv: string, text: string, upto: number): void {
    this.db
      .query(
        "INSERT INTO summaries (conv, text, upto, ts) VALUES (?, ?, ?, ?) ON CONFLICT(conv) DO UPDATE SET text = excluded.text, upto = excluded.upto, ts = excluded.ts",
      )
      .run(conv, text, upto, Date.now());
  }

  getSummary(conv: string): { text: string; upto: number } | null {
    const row = this.db.query("SELECT text, upto FROM summaries WHERE conv = ?").get(conv) as
      | { text: string; upto: number }
      | null;
    return row ?? null;
  }

  putChunk(chunk: Chunk): void {
    this.db
      .query(
        "INSERT INTO chunks (id, conv, source, content, tokens, ts) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET content = excluded.content, tokens = excluded.tokens",
      )
      .run(chunk.id, chunk.conv, chunk.source, chunk.content, chunk.tokens, chunk.ts);
  }

  getChunk(id: string): Chunk | null {
    return (this.db.query("SELECT * FROM chunks WHERE id = ?").get(id) as Chunk | null) ?? null;
  }

  chunksFor(conv: string, limit = 200): Chunk[] {
    return this.db
      .query("SELECT * FROM chunks WHERE conv = ? ORDER BY ts DESC LIMIT ?")
      .all(conv, limit) as Chunk[];
  }

  ledgerAdd(node: string, prompt: number, completion: number, requests = 1): void {
    this.db
      .query(
        `INSERT INTO ledger (day, node, prompt, completion, requests) VALUES (?, ?, ?, ?, ?)
         ON CONFLICT(day, node) DO UPDATE SET
           prompt = prompt + excluded.prompt,
           completion = completion + excluded.completion,
           requests = requests + excluded.requests`,
      )
      .run(today(), node, prompt, completion, requests);
  }

  ledgerToday(): LedgerRow[] {
    return this.db.query("SELECT * FROM ledger WHERE day = ?").all(today()) as LedgerRow[];
  }

  ledgerAll(limit = 14): LedgerRow[] {
    return this.db
      .query("SELECT * FROM ledger ORDER BY day DESC, node ASC LIMIT ?")
      .all(limit) as LedgerRow[];
  }

  totals(): { prompt: number; completion: number; requests: number; chunks: number; turns: number } {
    const t = this.db
      .query("SELECT COALESCE(SUM(prompt), 0) AS p, COALESCE(SUM(completion), 0) AS c, COALESCE(SUM(requests), 0) AS r FROM ledger")
      .get() as { p: number; c: number; r: number };
    const counts = this.db
      .query("SELECT (SELECT COUNT(*) FROM chunks) AS chunks, (SELECT COUNT(*) FROM turns) AS turns")
      .get() as { chunks: number; turns: number };
    return { prompt: t.p, completion: t.c, requests: t.r, chunks: counts.chunks, turns: counts.turns };
  }

  log(level: string, msg: string): void {
    this.db.query("INSERT INTO events (ts, level, msg) VALUES (?, ?, ?)").run(Date.now(), level, msg);
    this.db.query("DELETE FROM events WHERE id <= (SELECT MAX(id) - 500 FROM events)").run();
  }

  recentEvents(limit = 40): { id: number; ts: number; level: string; msg: string }[] {
    return this.db
      .query("SELECT * FROM events ORDER BY id DESC LIMIT ?")
      .all(limit) as { id: number; ts: number; level: string; msg: string }[];
  }
}
