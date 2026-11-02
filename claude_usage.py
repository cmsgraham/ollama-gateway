"""Claude usage history (2026-11-01): what the operator's Claude plan was spent on, per day,
plan week and month -- the twin of the local-model savings card.

Source of truth: Claude Code's own transcripts (~/.claude/projects/**/*.jsonl, and the Windows
home's when mounted). Every assistant message carries `message.usage`; the interactive
sessions (entrypoint claude-vscode / cli) are "you", headless `claude -p` jobs (sdk-cli:
escalations, spec writer, triage) are "pipeline". A streamed message is written several
times under one message id, so rows are keyed by that id and keep the largest counts.

Cost is the API-equivalent at list prices (what the same tokens would cost on the API), not
what the subscription charges. The plan's own measure is the utilization of its 5-hour and
weekly windows: agent-ci records those readings, and each week here carries the peak weekly
utilization seen in it (`peak_weekly`) when a reading exists.

Incremental: each file is read from the offset where the last scan stopped. Runs in a daemon
thread (scan every SCAN_EVERY_S); `summary()` is cached for CACHE_S.
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime, timedelta

HOME_ROOTS = [os.path.expanduser("~/.claude/projects"), "/mnt/c/Users/crist/.claude/projects"]
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "claude-usage.db")
SCAN_EVERY_S = 600
CACHE_S = 60

# $/Mtok at list price: (input, output, cache read). Cache writes: 1.25x input (5 min), 2x (1 h).
PRICES = {
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.0),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-opus-4-7": (5.0, 25.0, 0.50),
    "claude-opus-4-6": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.20),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-sonnet-4-6": (3.0, 15.0, 0.30),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-haiku-4-5": (1.0, 5.0, 0.10),
}
DEFAULT_PRICE = PRICES["claude-opus-5-5"]
# the plan's weekly window resets Tue 03:00 local (agent-ci readings, 2026-11); weeks align to it
WEEK_RESET_WEEKDAY, WEEK_RESET_HOUR = 1, 3

_lock = threading.Lock()
_cache = {"at": 0.0, "data": None}
_state = {"scanning": False, "last_scan": None, "last_error": None, "files": 0}


def price(model: str):
    for k in sorted(PRICES, key=len, reverse=True):     # longest prefix first: opus-5-5 before opus-5
        if model and model.startswith(k):
            return PRICES[k]
    return DEFAULT_PRICE


def cost(model, inp, out, cr, cw5, cw1h) -> float:
    pi, po, pr = price(model)
    return (inp * pi + out * po + cr * pr + cw5 * pi * 1.25 + cw1h * pi * 2.0) / 1e6


def _db(path=None):
    db = sqlite3.connect(path or DB_PATH, timeout=30)
    db.row_factory = sqlite3.Row
    db.executescript("""
      CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INTEGER, offset INTEGER);
      CREATE TABLE IF NOT EXISTS msgs(id TEXT PRIMARY KEY, ts REAL, model TEXT, source TEXT,
        project TEXT, inp INTEGER, out INTEGER, cr INTEGER, cw5 INTEGER, cw1h INTEGER);
      CREATE INDEX IF NOT EXISTS msgs_ts ON msgs(ts);
      CREATE TABLE IF NOT EXISTS readings(ts REAL PRIMARY KEY, five REAL, week REAL, week_reset REAL);
    """)
    return db


def _project(path: str) -> str:
    name = os.path.basename(os.path.dirname(path))
    name = name.split("--agent-worktrees-")[0].split("-agent-worktrees-")[0]
    for pre in ("-home-cmadrigal-", "c--Users-crist-"):
        if name.startswith(pre):
            name = name[len(pre):]
    return name or "home"


def parse_line(line: str, project: str = ""):
    """One transcript line -> a usage row, or None."""
    if '"usage"' not in line or '"assistant"' not in line:
        return None
    try:
        d = json.loads(line)
    except ValueError:
        return None
    if d.get("type") != "assistant":
        return None
    m = d.get("message") or {}
    u = m.get("usage") or {}
    mid = m.get("id") or d.get("requestId") or d.get("uuid")
    model = m.get("model") or ""
    if not mid or not u or model.startswith("<"):        # "<synthetic>" placeholder messages
        return None
    try:
        ts = datetime.fromisoformat(d["timestamp"].replace("Z", "+00:00")).timestamp()
    except (KeyError, ValueError, AttributeError):
        return None
    cc = u.get("cache_creation") or {}
    cw1h = int(cc.get("ephemeral_1h_input_tokens") or 0)
    cw_total = int(u.get("cache_creation_input_tokens") or 0)
    cw5 = int(cc.get("ephemeral_5m_input_tokens") or max(0, cw_total - cw1h))
    src = "pipeline" if d.get("entrypoint") == "sdk-cli" else "you"
    return {"id": mid, "ts": ts, "model": model, "source": src, "project": project,
            "inp": int(u.get("input_tokens") or 0), "out": int(u.get("output_tokens") or 0),
            "cr": int(u.get("cache_read_input_tokens") or 0), "cw5": cw5, "cw1h": cw1h}


_UPSERT = """INSERT INTO msgs(id, ts, model, source, project, inp, out, cr, cw5, cw1h)
  VALUES(:id, :ts, :model, :source, :project, :inp, :out, :cr, :cw5, :cw1h)
  ON CONFLICT(id) DO UPDATE SET inp=max(inp, excluded.inp), out=max(out, excluded.out),
    cr=max(cr, excluded.cr), cw5=max(cw5, excluded.cw5), cw1h=max(cw1h, excluded.cw1h)"""


def scan(roots=None, db_path=None) -> int:
    """Read what was appended to every transcript since the last scan. Returns rows seen."""
    db = _db(db_path)
    seen = 0
    try:
        known = {r["path"]: (r["size"], r["offset"]) for r in db.execute("SELECT * FROM files")}
        paths = []
        for root in roots or HOME_ROOTS:
            if os.path.isdir(root):
                paths += glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True)
        for p in paths:
            try:
                size = os.path.getsize(p)
            except OSError:
                continue
            old_size, off = known.get(p, (0, 0))
            if size == old_size and p in known:
                continue
            if size < off:                                  # rewritten: start over
                off = 0
            rows = []
            with open(p, "rb") as fh:
                fh.seek(off)
                chunk = fh.read()
            end = chunk.rfind(b"\n") + 1                    # only complete lines
            proj = _project(p)
            for line in chunk[:end].decode("utf-8", "replace").splitlines():
                r = parse_line(line, proj)
                if r:
                    rows.append(r)
            if rows:
                db.executemany(_UPSERT, rows)
                seen += len(rows)
            db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?)", (p, size, off + end))
            db.commit()
        _state["files"] = len(paths)
    finally:
        db.close()
    return seen


def record_reading(r: dict, db_path=None) -> None:
    """Keep one agent-ci usage reading (the gateway polls each project's /api/usage)."""
    if not r or r.get("age_min") is None or r.get("seven_day") is None and r.get("five_hour") is None:
        return
    ts = round(time.time() - float(r["age_min"]) * 60)
    db = _db(db_path)
    try:
        db.execute("INSERT OR IGNORE INTO readings VALUES(?,?,?,?)",
                   (ts, r.get("five_hour"), r.get("seven_day"), (r.get("resets") or {}).get("seven_day")))
        db.commit()
    finally:
        db.close()


AGENT_CI_LOGS = ("refill-*.log", "triage-*.log", "*escalation*.log", "usage-probe-*.log")


def backfill_readings(roots, since: float = 0.0, db_path=None) -> int:
    """The plan readings agent-ci's Claude jobs logged (last rate_limit_event of each log,
    timed by the file's mtime), so weeks before this collector still get a peak."""
    n = 0
    for root in roots:
        for pat in AGENT_CI_LOGS:
            for f in glob.glob(os.path.join(root, "logs", "**", pat), recursive=True):
                try:
                    mt = os.path.getmtime(f)
                    if mt <= since:
                        continue
                    with open(f, "rb") as fh:
                        fh.seek(max(0, os.path.getsize(f) - 2_000_000))
                        tail = fh.read().decode("utf-8", "replace")
                except OSError:
                    continue
                info = None
                for line in tail.splitlines():
                    if '"rate_limit_event"' in line:
                        try:
                            info = json.loads(line).get("rate_limit_info") or info
                        except ValueError:
                            pass
                win = (info or {}).get("unifiedWindows") or {}
                if not win:
                    continue
                five, week = win.get("five_hour") or {}, win.get("seven_day") or {}
                db = _db(db_path)
                try:
                    db.execute("INSERT OR IGNORE INTO readings VALUES(?,?,?,?)",
                               (round(mt), five.get("utilization"), week.get("utilization"), week.get("resetsAt")))
                    db.commit()
                finally:
                    db.close()
                n += 1
    return n


def week_start(ts: float) -> datetime:
    """The local instant the plan week containing ts began (Tue 03:00)."""
    t = datetime.fromtimestamp(ts)
    s = (t - timedelta(days=(t.weekday() - WEEK_RESET_WEEKDAY) % 7)).replace(
        hour=WEEK_RESET_HOUR, minute=0, second=0, microsecond=0)
    if s > t:
        s -= timedelta(days=7)
    return s


def _bucket():
    return {"req": 0, "in": 0, "out": 0, "cr": 0, "cw": 0, "cost": 0.0,
            "you": 0.0, "pipeline": 0.0, "models": {}}


def _add(b, r, c):
    b["req"] += 1
    b["in"] += r["inp"]; b["out"] += r["out"]; b["cr"] += r["cr"]; b["cw"] += r["cw5"] + r["cw1h"]
    b["cost"] += c
    b[r["source"]] += c
    b["models"][r["model"]] = b["models"].get(r["model"], 0.0) + c


def _fin(b):
    b["cost"] = round(b["cost"], 2); b["you"] = round(b["you"], 2); b["pipeline"] = round(b["pipeline"], 2)
    b["models"] = [{"model": k, "cost": round(v, 2)}
                   for k, v in sorted(b["models"].items(), key=lambda kv: -kv[1])]
    return b


def summarize(db_path=None, now=None) -> dict:
    now = time.time() if now is None else now
    db = _db(db_path)
    try:
        rows = db.execute("SELECT * FROM msgs ORDER BY ts").fetchall()
        reads = db.execute("SELECT * FROM readings ORDER BY ts").fetchall()
    finally:
        db.close()
    days, weeks, months, total = {}, {}, {}, _bucket()
    for r in rows:
        c = cost(r["model"], r["inp"], r["out"], r["cr"], r["cw5"], r["cw1h"])
        t = datetime.fromtimestamp(r["ts"])
        d, ym = t.strftime("%Y-%m-%d"), t.strftime("%Y-%m")
        ws = week_start(r["ts"]).strftime("%Y-%m-%d")
        for key, store in ((d, days), (ws, weeks), (ym, months)):
            _add(store.setdefault(key, _bucket()), r, c)
        _add(total, r, c)
    peaks = {}
    for x in reads:
        ws = week_start(x["ts"]).strftime("%Y-%m-%d")
        if x["week"] is not None:
            peaks[ws] = max(peaks.get(ws, 0.0), float(x["week"]))
    today = datetime.fromtimestamp(now).strftime("%Y-%m-%d")
    cur_ws = week_start(now)
    out_weeks = []
    for k in sorted(weeks, reverse=True):
        s = datetime.strptime(k, "%Y-%m-%d").replace(hour=WEEK_RESET_HOUR)
        e = s + timedelta(days=7)
        out_weeks.append({**_fin(weeks[k]), "start": k, "end": (e - timedelta(seconds=1)).strftime("%Y-%m-%d"),
                          "current": s == cur_ws, "peak_weekly": peaks.get(k),
                          "days": max(1, min(7, (min(now, e.timestamp()) - s.timestamp()) / 86400))})
    out_months = []
    for k in sorted(months, reverse=True):
        y, m = map(int, k.split("-"))
        first = datetime(y, m, 1)
        nxt = datetime(y + (m == 12), m % 12 + 1, 1)
        dim = (nxt - first).days
        cur = k == today[:7]
        out_months.append({**_fin(months[k]), "ym": k, "start": first.strftime("%Y-%m-%d"),
                           "end": (nxt - timedelta(days=1)).strftime("%Y-%m-%d"), "current": cur,
                           "days_in_month": dim,
                           "days": int(today[8:10]) if cur else dim})
    return {"generated_at": now, "today": today, "since": min(days) if days else None,
            "days": [{"d": k, **_fin(v)} for k, v in sorted(days.items())],
            "weeks": out_weeks, "months": out_months, "all": _fin(total),
            "latest_reading": dict(reads[-1]) if reads else None,
            "pricing": {"label": "API list price", "models": {k: {"in": v[0], "out": v[1], "cache_read": v[2]}
                                                              for k, v in PRICES.items()}},
            "scan": dict(_state)}


def summary() -> dict:
    with _lock:
        if _cache["data"] is None or time.time() - _cache["at"] > CACHE_S:
            _cache["data"] = summarize()
            _cache["at"] = time.time()
        return _cache["data"]


def _poll_readings(project_urls) -> None:
    for url in project_urls():
        try:
            with urllib.request.urlopen(f"{url}/api/usage", timeout=4) as r:
                record_reading(json.loads(r.read()))
        except Exception:
            continue


def start(project_urls=lambda: [], project_roots=lambda: [], log=lambda *a: None) -> threading.Thread:
    """The background scanner: transcripts every SCAN_EVERY_S, readings with each pass."""
    def loop():
        last = 0.0
        while True:
            _state["scanning"] = True
            t0 = time.time()
            try:
                n = scan()
                backfill_readings(project_roots(), since=last)
                last = t0
                _poll_readings(project_urls)
                _state["last_error"] = None
                with _lock:
                    _cache["at"] = 0.0
                if n:
                    log(f"claude usage: {n} new rows in {time.time() - t0:.0f}s")
            except Exception as e:                      # never let the thread die
                _state["last_error"] = repr(e)
            _state["scanning"] = False
            _state["last_scan"] = time.time()
            time.sleep(SCAN_EVERY_S)
    th = threading.Thread(target=loop, name="claude-usage", daemon=True)
    th.start()
    return th
