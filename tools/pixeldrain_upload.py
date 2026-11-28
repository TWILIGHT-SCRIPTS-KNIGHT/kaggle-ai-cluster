#!/usr/bin/env python3
"""Upload local files to pixeldrain.com, resumably, with a dry-run plan first.

Auth: pixeldrain requires an API key (anonymous upload is not supported).
The key is read from PIXELDRAIN_API_KEY (environment, or the project .env file)
and is never printed.

Usage:
    python tools/pixeldrain_upload.py --dry-run
    python tools/pixeldrain_upload.py --limit 3
    python tools/pixeldrain_upload.py --create-list "Downloads backup"

Endpoints used (see https://pixeldrain.com/api):
    PUT  /api/file/{name}   raw body, Content-Length required
    POST /api/list          {"title": ..., "files": [{"id": ...}]}
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import hashlib
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path

API_HOST = "pixeldrain.com"
CHUNK = 1024 * 1024
DEFAULT_ROOT = Path.home() / "Downloads"
STATE_PATH = Path(__file__).resolve().parent.parent / "state" / "pixeldrain_upload_state.json"
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Loose patterns for things you probably do not want on a public file host.
SENSITIVE_HINTS = (
    "backup_codes", "password", "passwd", "secret", ".env", "api_key",
    "order is confirmed", "order confirmation", "invoice", "recovery",
)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024
    return f"{n:.1f}TB"


def load_key() -> str | None:
    key = os.environ.get("PIXELDRAIN_API_KEY", "").strip()
    if key:
        return key
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name.strip().lstrip("export ").strip() == "PIXELDRAIN_API_KEY":
                return value.strip().strip('"').strip("'")
    return None


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"uploads": {}, "lists": []}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def collect(
    root: Path, recursive: bool, minsize: int, maxsize: int,
    include: list[str], exclude: list[str],
) -> tuple[list[Path], list[str]]:
    found: list[Path] = []
    skipped: list[str] = []
    walker = root.rglob("*") if recursive else root.iterdir()
    for path in walker:
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if include and not any(fnmatch.fnmatch(rel.lower(), p.lower()) for p in include):
            continue
        if any(fnmatch.fnmatch(rel.lower(), p.lower()) for p in exclude):
            skipped.append(f"{rel} (excluded)")
            continue
        size = path.stat().st_size
        if size == 0:
            skipped.append(f"{rel} (empty)")
            continue
        if size < minsize:
            skipped.append(f"{rel} ({human(size)}, under min size)")
            continue
        if size > maxsize:
            skipped.append(f"{rel} ({human(size)}, over max size)")
            continue
        found.append(path)
    found.sort(key=lambda p: p.name.lower())
    return found, skipped


def is_sensitive(name: str) -> bool:
    low = name.lower()
    return any(hint in low for hint in SENSITIVE_HINTS)


def plan(files: list[Path], state: dict, do_hash: bool) -> dict:
    already = state.get("uploads", {})
    todo, done, sensitive = [], [], []
    by_name: dict[str, list[Path]] = defaultdict(list)
    by_size: dict[int, list[Path]] = defaultdict(list)

    for path in files:
        record = already.get(path.name)
        size = path.stat().st_size
        by_name[path.name].append(path)
        by_size[size].append(path)
        if is_sensitive(path.name):
            sensitive.append(path)
        if record and record.get("status") == "ok" and record.get("size") == size:
            done.append(path)
        else:
            todo.append(path)

    # Name variants: "foo.zip", "foo (1).zip" -> same group
    variant_groups = []
    normalize = lambda n: re.sub(r"\s*\((\d+)\)", "", Path(n).stem).lower()
    buckets: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        buckets[normalize(path.name)].append(path)
    for key, group in sorted(buckets.items()):
        if len(group) > 1:
            variant_groups.append(group)

    identical_groups = []
    if do_hash:
        seen: dict[str, list[Path]] = defaultdict(list)
        for path in files:
            seen[sha256_of(path)].append(path)
        identical_groups = [g for g in seen.values() if len(g) > 1]

    return {
        "todo": todo, "done": done, "sensitive": sensitive,
        "variant_groups": variant_groups, "identical_groups": identical_groups,
        "by_size": {s: g for s, g in by_size.items() if len(g) > 1},
    }


def put_file(path: Path, key: str, remote_name: str) -> dict:
    token = base64.b64encode(f":{key}".encode()).decode()
    quoted = urllib.parse.quote(remote_name, safe="")
    size = path.stat().st_size
    ctx = ssl.create_default_context()
    conn = http.client.HTTPSConnection(API_HOST, timeout=600, context=ctx)
    try:
        conn.putrequest("PUT", f"/api/file/{quoted}", skip_host=False, skip_accept_encoding=True)
        conn.putheader("Authorization", f"Basic {token}")
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(size))
        conn.putheader("User-Agent", "pixeldrain-uploader/1.0")
        conn.endheaders()
        sent = 0
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(CHUNK), b""):
                conn.send(block)
                sent += len(block)
                if sys.stdout.isatty() and size:
                    pct = sent * 100 / size
                    print(f"\r    {pct:5.1f}%  {human(sent)} / {human(size)}", end="", flush=True)
        if sys.stdout.isatty():
            print("\r" + " " * 48 + "\r", end="")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = {"success": False, "value": "bad_response", "message": body[:300]}
        data["_http"] = resp.status
        return data
    finally:
        conn.close()


def create_list(key: str, title: str, file_ids: list[str]) -> dict:
    token = base64.b64encode(f":{key}".encode()).decode()
    payload = json.dumps({
        "title": title,
        "anonymous": False,
        "files": [{"id": fid} for fid in file_ids],
    }).encode()
    ctx = ssl.create_default_context()
    conn = http.client.HTTPSConnection(API_HOST, timeout=120, context=ctx)
    try:
        conn.request(
            "POST", "/api/list", body=payload,
            headers={
                "Authorization": f"Basic {token}",
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = {"success": False, "message": body[:300]}
        data["_http"] = resp.status
        return data
    finally:
        conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload files to pixeldrain (resumable, dry-run first).")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="folder to upload (default: ~/Downloads)")
    ap.add_argument("--recursive", action="store_true", help="descend into subfolders")
    ap.add_argument("--dry-run", action="store_true", help="plan only, no uploads")
    ap.add_argument("--hash", action="store_true", help="hash files to find exact duplicates (slow)")
    ap.add_argument("--minsize", type=int, default=0, help="skip files smaller than N bytes")
    ap.add_argument("--maxsize", type=int, default=20 * 1024**3, help="skip files larger than N bytes")
    ap.add_argument("--include", nargs="*", default=[], help="glob allow-list (e.g. '*.zip')")
    ap.add_argument("--exclude", nargs="*", default=[], help="glob deny-list (e.g. '*.iso')")
    ap.add_argument("--skip-sensitive", action="store_true", help="never upload files matching the sensitive hints")
    ap.add_argument("--limit", type=int, default=0, help="stop after N uploads")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--create-list", metavar="TITLE", help="after uploading, group all ids into a new list")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2

    files, skipped = collect(
        root, args.recursive, args.minsize, args.maxsize, args.include, args.exclude
    )
    state = load_state()
    result = plan(files, state, args.hash)

    total = sum(p.stat().st_size for p in result["todo"])
    print(f"root      : {root}")
    print(f"files     : {len(files)} selected, {len(skipped)} skipped, {human(sum(p.stat().st_size for p in files))} total")
    print(f"to upload : {len(result['todo'])} files, {human(total)}")
    print(f"already up: {len(result['done'])} files")
    if result["sensitive"]:
        print(f"sensitive : {len(result['sensitive'])} file(s) match sensitive name hints")
        for p in result["sensitive"][:20]:
            print(f"    ! {p.name}")
    if result["variant_groups"]:
        print(f"name dups : {len(result['variant_groups'])} group(s) look like the same file")
        for group in result["variant_groups"][:15]:
            print("    ~ " + "  |  ".join(f"{p.name} ({human(p.stat().st_size)})" for p in group))
    if result["identical_groups"]:
        print(f"exact dups: {len(result['identical_groups'])} group(s) share a SHA-256")
        for group in result["identical_groups"][:15]:
            print("    = " + "  |  ".join(p.name for p in group))
    if skipped:
        print("skipped   :")
        for line in skipped[:10]:
            print(f"    - {line}")

    if args.dry_run:
        print("\ndry run: nothing uploaded. Showing the first 15 planned uploads:")
        for p in result["todo"][:15]:
            flag = "  [sensitive]" if is_sensitive(p.name) else ""
            print(f"    {human(p.stat().st_size):>9}  {p.name}{flag}")
        if len(result["todo"]) > 15:
            print(f"    ... and {len(result['todo']) - 15} more")
        return 0

    key = load_key()
    if not key:
        print("\nerror: no API key. Set PIXELDRAIN_API_KEY in .env or the environment,", file=sys.stderr)
        print("       or create one at https://pixeldrain.com/user/api_keys", file=sys.stderr)
        return 2

    todo = result["todo"]
    if args.skip_sensitive:
        todo = [p for p in todo if not is_sensitive(p.name)]
    if args.limit:
        todo = todo[: args.limit]

    ok_ids: list[str] = []
    failures: list[tuple[str, str]] = []
    for index, path in enumerate(todo, 1):
        print(f"[{index}/{len(todo)}] {human(path.stat().st_size):>9}  {path.name}")
        attempt = 0
        while True:
            attempt += 1
            try:
                data = put_file(path, key, path.name)
            except Exception as exc:  # network-level
                data = {"success": False, "value": "network", "message": str(exc), "_http": 0}
            if data.get("success"):
                fid = data.get("id", "")
                state.setdefault("uploads", {})[path.name] = {
                    "id": fid, "size": path.stat().st_size, "status": "ok",
                    "url": f"https://pixeldrain.com/u/{fid}", "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                save_state(state)
                ok_ids.append(fid)
                print(f"      ok  https://pixeldrain.com/u/{fid}")
                break
            value = data.get("value", "?")
            print(f"      FAIL ({value}) {data.get('message', '')}")
            retryable = value in {"internal", "writing", "network", "error_reading_input"} or data.get("_http", 0) >= 500
            if retryable and attempt <= args.retries:
                time.sleep(3 * attempt)
                continue
            failures.append((path.name, value))
            break

    if args.create_list and ok_ids:
        listing = create_list(key, args.create_list, ok_ids)
        if listing.get("success"):
            lid = listing.get("id", "")
            state.setdefault("lists", []).append({"id": lid, "title": args.create_list, "count": len(ok_ids)})
            save_state(state)
            print(f"\nlist created: https://pixeldrain.com/l/{lid}  ({len(ok_ids)} files)")
        else:
            print(f"\nlist creation failed: {listing.get('value')} {listing.get('message', '')}")
            failures.append(("<list>", str(listing.get("value"))))

    print(f"\nuploaded {len(ok_ids)} file(s), {len(failures)} failure(s)")
    for name, value in failures[:20]:
        print(f"    - {name}: {value}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
