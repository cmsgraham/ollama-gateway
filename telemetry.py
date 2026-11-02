"""Persisted telemetry for the gateway: request records, GPU samples, events and
model placements, in one SQLite file beside gateway.py.

Everything the dashboard shows over a time range is computed from here, so a
restart no longer empties the picture. Rows are measured, never estimated: a
field the gateway could not observe is stored as NULL and rendered as unknown.

    python3 -m pytest tests/test_telemetry.py -q
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests(
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL, ts_end REAL, kind TEXT NOT NULL, rid INTEGER, path TEXT,
  source TEXT, client TEXT, requested TEXT, model TEXT, route TEXT,
  fallback INTEGER, status TEXT,
  queue_ms INTEGER, ttft_ms INTEGER, gen_ms INTEGER, ms INTEGER,
  tin INTEGER, tout INTEGER, ctx INTEGER, cap INTEGER,
  done_reason TEXT, cap_kind TEXT, flags TEXT,
  run_id TEXT, task_id TEXT, stage TEXT, project TEXT,
  doc TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS requests_ts ON requests(ts);
CREATE INDEX IF NOT EXISTS requests_model ON requests(model, ts);
CREATE INDEX IF NOT EXISTS requests_run ON requests(run_id, task_id);

CREATE TABLE IF NOT EXISTS gpu_samples(
  t INTEGER NOT NULL, gpu INTEGER NOT NULL,
  used INTEGER, total INTEGER, util INTEGER, temp INTEGER, power REAL, plimit REAL,
  sm INTEGER, mem INTEGER, fan INTEGER, throttle INTEGER, pcie_gen INTEGER, pcie_w INTEGER,
  rx INTEGER, tx INTEGER,
  PRIMARY KEY(t, gpu));

CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL, type TEXT NOT NULL, severity TEXT NOT NULL, source TEXT,
  entity_type TEXT, entity_id TEXT, message TEXT NOT NULL, meta TEXT,
  correlation_id TEXT);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS events_type ON events(type, ts);

CREATE TABLE IF NOT EXISTS placements(
  id INTEGER PRIMARY KEY,
  ts REAL NOT NULL, model TEXT, digest TEXT NOT NULL, gpu INTEGER NOT NULL,
  model_mib REAL, kv_mib REAL, compute_mib REAL);
CREATE INDEX IF NOT EXISTS placements_model ON placements(model, ts);

CREATE TABLE IF NOT EXISTS pv_samples(
  t INTEGER PRIMARY KEY, dxg INTEGER, warn INTEGER, smi_age REAL, smi_latency REAL, state TEXT);

CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);

CREATE TABLE IF NOT EXISTS gpu_leases(
  id TEXT PRIMARY KEY, client TEXT, gpu INTEGER, mb INTEGER, purpose TEXT, state TEXT,
  requested_at REAL, granted_at REAL, loaded_at REAL, ended_at REAL, end_reason TEXT,
  used_mb INTEGER, resident INTEGER, evicted TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS gpu_leases_req ON gpu_leases(requested_at);
"""

RANGES = {"15m": 900, "1h": 3600, "6h": 21600, "24h": 86400, "7d": 604800}
#: bucket width (seconds) per range for series
STEPS = {"15m": 30, "1h": 60, "6h": 300, "24h": 900, "7d": 3600}
GPU_KEEP_SECONDS = 8 * 86400
REQUEST_KEEP_SECONDS = 90 * 86400
EVENT_KEEP_SECONDS = 90 * 86400

#: nvidia-smi clocks_event_reasons bitmask
THROTTLE_BITS = {
    0x1: "idle", 0x2: "app_clocks", 0x4: "power_cap", 0x8: "hw_slowdown",
    0x10: "sync_boost", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "power_brake",
    0x100: "display_clocks",
}


def throttle_reasons(mask):
    if mask is None:
        return None
    return [name for bit, name in THROTTLE_BITS.items() if mask & bit]


def percentile(values, p):
    """Linear-interpolated percentile of a list; None for an empty list."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def range_seconds(name, default=3600):
    return RANGES.get(name or "", default)


def range_step(name):
    return STEPS.get(name or "", 60)


class Store:
    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(SCHEMA)
            cols = {r[1] for r in self._db.execute("PRAGMA table_info(requests)")}
            if "decode_ms" not in cols:                  # added after the first deploy
                self._db.execute("ALTER TABLE requests ADD COLUMN decode_ms INTEGER")
                self._db.commit()
            pcols = {r[1] for r in self._db.execute("PRAGMA table_info(placements)")}
            if "load_s" not in pcols:                    # 2026-10-19: Ollama's own load time per load
                self._db.execute("ALTER TABLE placements ADD COLUMN load_s REAL")
                self._db.commit()
        self._last_prune = 0.0

    # ------------------------------------------------------------- requests
    def estimate_pairs(self, limit=400):
        """(source, estimated prompt tokens, prompt tokens Ollama counted) of the most
        recent completed generations, newest first — what the gateway calibrates its
        character estimate against. Truncated prompts are left out: their count is the
        window, not the prompt."""
        with self._lock:
            rows = self._db.execute(
                "SELECT source, tin, ctx, doc FROM requests WHERE kind = 'smart' AND status = 'ok' "
                "AND tin > 0 ORDER BY ts DESC LIMIT ?", (int(limit),)).fetchall()
        out = []
        for r in rows:
            try:
                est = int((json.loads(r["doc"]) or {}).get("tokens") or 0)
            except Exception:
                continue
            if est <= 0 or (r["ctx"] and r["tin"] >= r["ctx"] - 64):
                continue
            if r["ctx"] and abs(r["tin"] - r["ctx"] // 2) <= 64 and r["tin"] < est * 0.9:
                continue                      # Ollama cut this prompt to half the window
            out.append((r["source"] or "?", est, int(r["tin"])))
        return out

    def add_request(self, doc, kind="smart"):
        """doc is the dashboard row (kept verbatim in `doc`); indexed columns are
        pulled out of it. Returns the row id."""
        cols = {
            "ts": doc.get("ts") or time.time(), "ts_end": doc.get("ts_end"),
            "kind": kind, "rid": doc.get("id"), "path": doc.get("path"),
            "source": doc.get("source"), "client": doc.get("client"),
            "requested": doc.get("requested"), "model": doc.get("model"),
            "route": doc.get("route"), "fallback": 1 if doc.get("fallback") else 0,
            "status": doc.get("status"),
            "queue_ms": doc.get("queue_ms"), "ttft_ms": doc.get("ttft_ms"),
            "gen_ms": doc.get("gen_ms"), "decode_ms": doc.get("decode_ms"), "ms": doc.get("ms"),
            "tin": doc.get("in"), "tout": doc.get("out"), "ctx": doc.get("ctx"),
            "cap": doc.get("cap"), "done_reason": doc.get("done_reason"),
            "cap_kind": doc.get("cap_kind"),
            "flags": ",".join(doc.get("flags") or []) or None,
            "run_id": doc.get("run_id"), "task_id": doc.get("task_id"),
            "stage": doc.get("stage"), "project": doc.get("project"),
            "doc": json.dumps(doc, default=str),
        }
        keys = list(cols)
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO requests(%s) VALUES(%s)" % (",".join(keys), ",".join("?" * len(keys))),
                [cols[k] for k in keys])
            self._db.commit()
            rowid = cur.lastrowid
        self._maybe_prune()
        return rowid

    def recent(self, n=60, kind="smart"):
        with self._lock:
            rows = self._db.execute(
                "SELECT doc FROM requests WHERE kind=? ORDER BY ts DESC LIMIT ?", (kind, n)).fetchall()
        return [json.loads(r["doc"]) for r in rows]

    def requests(self, since=None, until=None, kind=None, model=None, source=None,
                 status=None, route=None, run_id=None, task_id=None, q=None,
                 min_ms=0, limit=200, offset=0):
        """Filtered request rows (newest first) for the Activity history."""
        where, args = [], []
        if since is not None:
            where.append("ts >= ?"); args.append(since)
        if until is not None:
            where.append("ts < ?"); args.append(until)
        for col, val in (("kind", kind), ("model", model), ("source", source),
                         ("status", status), ("route", route),
                         ("run_id", run_id), ("task_id", task_id)):
            if val:
                where.append(f"{col} = ?"); args.append(val)
        if min_ms:
            where.append("ms >= ?"); args.append(int(min_ms))
        if q:
            like = f"%{q}%"
            where.append("(requested LIKE ? OR model LIKE ? OR source LIKE ? OR client LIKE ? "
                         "OR CAST(rid AS TEXT) = ? OR task_id LIKE ? OR run_id LIKE ?)")
            args += [like, like, like, like, q, like, like]
        sql = "SELECT id, doc FROM requests"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts DESC LIMIT ? OFFSET ?"
        args += [int(limit), int(offset)]
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = json.loads(r["doc"])
            d["_id"] = r["id"]
            out.append(d)
        return out

    def request(self, row_id):
        with self._lock:
            r = self._db.execute("SELECT id, doc FROM requests WHERE id=?", (row_id,)).fetchone()
        if not r:
            return None
        d = json.loads(r["doc"])
        d["_id"] = r["id"]
        return d

    def stats(self, since, until=None, step=60):
        """Everything a time-ranged Overview/Activity header needs, computed from
        the rows in [since, until)."""
        until = until or time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT ts, kind, model, source, route, fallback, status, queue_ms, ttft_ms, "
                "gen_ms, decode_ms, ms, tin, tout, cap_kind, flags, stage FROM requests WHERE ts >= ? AND ts < ?",
                (since, until)).fetchall()
        smart = [r for r in rows if r["kind"] == "smart"]
        passthrough = [r for r in rows if r["kind"] == "passthrough"]
        ok = [r for r in smart if r["status"] == "ok"]

        def dist(vals):
            vals = [v for v in vals if v is not None]
            if not vals:
                return {"p50": None, "p95": None, "p99": None, "avg": None, "max": None, "n": 0}
            return {"p50": round(percentile(vals, 50)), "p95": round(percentile(vals, 95)),
                    "p99": round(percentile(vals, 99)), "avg": round(sum(vals) / len(vals)),
                    "max": max(vals), "n": len(vals)}

        counts = {"total": len(smart), "ok": len(ok),
                  "failed": sum(1 for r in smart if r["status"] == "FAILED"),
                  "aborted": sum(1 for r in smart if r["status"] == "aborted"),
                  "cancelled": sum(1 for r in smart if r["status"] == "cancelled"),
                  "drop": sum(1 for r in smart if r["status"] == "drop"),
                  "refused": sum(1 for r in smart if r["status"] == "refused"),
                  "fallback": sum(1 for r in smart if r["fallback"]),
                  "capped": sum(1 for r in smart if r["cap_kind"]),
                  "empty": sum(1 for r in smart if r["flags"] and "empty" in r["flags"].split(",")),
                  "prefill_timeout": sum(1 for r in smart
                                         if r["flags"] and "prefill_timeout" in r["flags"].split(",")),
                  "client_gone": sum(1 for r in smart
                                     if r["flags"] and "client_gone" in r["flags"].split(",")),
                  "truncated": sum(1 for r in smart
                                   if r["flags"] and "prompt_truncated" in r["flags"].split(",")),
                  "passthrough": len(passthrough)}
        routing = {}
        for r in smart:
            routing[r["route"] or "unknown"] = routing.get(r["route"] or "unknown", 0) + 1
        tin = sum(r["tin"] or 0 for r in smart)
        tout = sum(r["tout"] or 0 for r in smart)
        span_min = max((until - since) / 60.0, 1e-9)

        # series: one bucket per `step` seconds, oldest first
        n_buckets = max(1, int((until - since) // step) + 1)
        buckets = [{"t": int(since + i * step), "req": 0, "in": 0, "out": 0, "failed": 0,
                    "fallback": 0, "passthrough": 0, "_ms": []} for i in range(n_buckets)]
        for r in rows:
            i = int((r["ts"] - since) // step)
            if 0 <= i < n_buckets:
                b = buckets[i]
                if r["kind"] == "passthrough":
                    b["passthrough"] += 1
                    continue
                b["req"] += 1
                b["in"] += r["tin"] or 0
                b["out"] += r["tout"] or 0
                if r["status"] in ("FAILED", "aborted", "drop", "cancelled"):
                    b["failed"] += 1
                if r["fallback"]:
                    b["fallback"] += 1
                if r["ms"] is not None and r["status"] == "ok":
                    b["_ms"].append(r["ms"])
        for b in buckets:
            ms = b.pop("_ms")
            b["p95_ms"] = round(percentile(ms, 95)) if ms else None

        by_model = {}
        for r in smart:
            m = by_model.setdefault(r["model"] or "?", {"model": r["model"] or "?", "req": 0, "ok": 0,
                                                       "in": 0, "out": 0, "fallback": 0, "capped": 0,
                                                       "failed": 0, "_ms": [], "_ttft": [], "_gen": [],
                                                       "_queue": [], "_out_timed": []})
            m["req"] += 1
            m["in"] += r["tin"] or 0
            m["out"] += r["tout"] or 0
            m["fallback"] += 1 if r["fallback"] else 0
            m["capped"] += 1 if r["cap_kind"] else 0
            m["queue_s"] = round(m.get("queue_s", 0) + (r["queue_ms"] or 0) / 1000.0, 1)
            if r["status"] == "ok":
                m["ok"] += 1
                m["_ms"].append(r["ms"])
                m["_ttft"].append(r["ttft_ms"])
                m["_gen"].append(r["gen_ms"])
                m["_out_timed"].append(r["tout"] or 0)
            else:
                m["failed"] += 1
            m["_queue"].append(r["queue_ms"])
        models = []
        for m in by_model.values():
            ms, tt, gen, qu = m.pop("_ms"), m.pop("_ttft"), m.pop("_gen"), m.pop("_queue")
            m["p50_ms"] = round(percentile(ms, 50)) if any(v is not None for v in ms) else None
            m["p95_ms"] = round(percentile(ms, 95)) if any(v is not None for v in ms) else None
            m["ttft_p50_ms"] = round(percentile(tt, 50)) if any(v is not None for v in tt) else None
            m["queue_p95_ms"] = round(percentile(qu, 95)) if any(v is not None for v in qu) else None
            # output speed only over rows whose generation time was measured
            timed = [(o, g) for o, g in zip(m.pop("_out_timed"), gen) if g]
            gen_s = sum(g for _o, g in timed) / 1000.0
            m["tok_s"] = round(sum(o for o, _g in timed) / gen_s, 1) if gen_s > 0 else None
            m["gen_s"] = round(gen_s, 1)
            m["gen_s_per_req"] = round(gen_s / m["ok"], 2) if m["ok"] else None
            m["share"] = round(100.0 * m["req"] / len(smart), 1) if smart else 0
            models.append(m)
        models.sort(key=lambda m: m["req"], reverse=True)

        by_source = {}
        for r in smart:
            s = by_source.setdefault(r["source"] or "?", {"source": r["source"] or "?", "req": 0,
                                                         "in": 0, "out": 0, "queue_s": 0.0, "gen_s": 0.0})
            s["req"] += 1
            s["in"] += r["tin"] or 0
            s["out"] += r["tout"] or 0
            s["queue_s"] = round(s["queue_s"] + (r["queue_ms"] or 0) / 1000.0, 1)
            s["gen_s"] = round(s["gen_s"] + (r["gen_ms"] or 0) / 1000.0, 1)

        def _group(key):
            groups = {}
            for r in smart:
                g = groups.setdefault(r[key] or "?", {key: r[key] or "?", "req": 0, "ok": 0, "capped": 0,
                                                     "fallback": 0, "in": 0, "out": 0, "queue_s": 0.0,
                                                     "gen_s": 0.0, "_ms": []})
                g["req"] += 1
                g["ok"] += 1 if r["status"] == "ok" else 0
                g["capped"] += 1 if r["cap_kind"] else 0
                g["fallback"] += 1 if r["fallback"] else 0
                g["in"] += r["tin"] or 0
                g["out"] += r["tout"] or 0
                g["queue_s"] += (r["queue_ms"] or 0) / 1000.0
                g["gen_s"] += (r["gen_ms"] or 0) / 1000.0
                if r["status"] == "ok" and r["ms"] is not None:
                    g["_ms"].append(r["ms"])
            out = []
            for g in groups.values():
                ms = g.pop("_ms")
                g["p50_ms"] = round(percentile(ms, 50)) if ms else None
                g["p95_ms"] = round(percentile(ms, 95)) if ms else None
                g["ok_rate"] = round(g["ok"] / g["req"], 3) if g["req"] else None
                g["queue_s"] = round(g["queue_s"], 1)
                g["gen_s"] = round(g["gen_s"], 1)
                out.append(g)
            out.sort(key=lambda g: -g["req"])
            return out
        queued = sum(1 for r in smart if (r["queue_ms"] or 0) > 0)

        timed_ok = [r for r in ok if r["gen_ms"]]
        gen_total_s = sum(r["gen_ms"] for r in timed_ok) / 1000.0
        tout_timed = sum((r["tout"] or 0) for r in timed_ok)
        # prefill rate only where TTFT is a prefill (streamed replies: decode followed)
        streamed = [r for r in ok if r["decode_ms"] and r["ttft_ms"]]
        prefill_s = sum(r["ttft_ms"] for r in streamed) / 1000.0
        tin_streamed = sum((r["tin"] or 0) for r in streamed)
        return {
            "since": since, "until": until, "step": step,
            "requests": counts,
            "latency_ms": dist([r["ms"] for r in ok]),
            "ttft_ms": dist([r["ttft_ms"] for r in ok]),
            "queue_ms": dist([r["queue_ms"] for r in smart]),
            "gen_ms": dist([r["gen_ms"] for r in ok]),
            "tokens": {"in": tin, "out": tout,
                       "out_per_s": round(tout_timed / gen_total_s, 1) if gen_total_s > 0 else None,
                       "in_per_s": round(tin_streamed / prefill_s) if prefill_s > 0 else None,
                       "streamed": len(streamed)},
            "rate": {"req_per_min": round(len(smart) / span_min, 2),
                     "in_per_min": round(tin / span_min), "out_per_min": round(tout / span_min)},
            "routing": routing,
            "series": buckets,
            "by_model": models,
            "by_source": sorted(by_source.values(), key=lambda s: s["req"], reverse=True),
            "by_route": _group("route"),
            "by_stage": [g for g in _group("stage") if g["stage"] != "?"],
            "queued_share": round(queued / len(smart), 3) if smart else None,
        }

    # ----------------------------------------------------------- agent-ci
    def runs(self, project=None, limit=50):
        """Pipelines the gateway has seen: one row per run id with its window,
        request count and tokens (GW-ACI-001 from the gateway's side)."""
        where, args = ["kind='smart'", "run_id IS NOT NULL"], []
        if project:
            where.append("project = ?"); args.append(project)
        with self._lock:
            rows = self._db.execute(
                "SELECT run_id, MAX(task_id) task_id, MAX(project) project, MIN(ts) first, "
                "MAX(COALESCE(ts_end, ts)) last, COUNT(*) n, SUM(tin) tin, SUM(tout) tout, "
                "SUM(gen_ms) gen_ms, SUM(queue_ms) queue_ms, "
                "SUM(CASE WHEN status <> 'ok' THEN 1 ELSE 0 END) failed "
                "FROM requests WHERE " + " AND ".join(where) +
                " GROUP BY run_id ORDER BY first DESC LIMIT ?", args + [int(limit)]).fetchall()
        return [dict(r) for r in rows]

    def trace(self, run_id=None, task_id=None, project=None, limit=400, placements=None):
        """Everything the gateway measured for one pipeline run (or one task across
        its runs): per-stage requests, tokens, queue, generation and GPU time,
        models and routes; the run window; and the GPUs' activity during it
        (GW-ACI-002..010)."""
        where, args = ["kind='smart'"], []
        if run_id:
            where.append("run_id = ?"); args.append(run_id)
        if task_id:
            where.append("task_id = ?"); args.append(task_id)
        if project:
            where.append("project = ?"); args.append(project)
        if not (run_id or task_id):
            return {"error": "run or task required"}
        with self._lock:
            rows = self._db.execute(
                "SELECT id, ts, ts_end, rid, stage, model, requested, route, fallback, status, queue_ms, "
                "ttft_ms, gen_ms, ms, tin, tout, cap_kind, flags, run_id, task_id, doc FROM requests "
                "WHERE " + " AND ".join(where) + " ORDER BY ts", args).fetchall()
        if not rows:
            return {"run_id": run_id, "task_id": task_id, "requests": 0, "stages": [], "window": None}
        placements = placements or {}
        gpus_of = {}
        for p in placements.values():
            if p.get("model"):
                gpus_of[p["model"]] = [g for g, v in p["gpus"].items() if (v.get("model_mib") or 0) > 0]
        stages = {}
        for r in rows:
            st = stages.setdefault(r["stage"] or "unknown", {
                "stage": r["stage"] or "unknown", "requests": 0, "ok": 0, "failed": 0, "fallback": 0,
                "capped": 0, "tin": 0, "tout": 0, "queue_ms": 0, "gen_ms": 0, "gpu_ms": {},
                "models": {}, "routes": {}, "_q": [], "_ttft": [], "first": r["ts"], "last": r["ts"]})
            st["requests"] += 1
            st["ok"] += 1 if r["status"] == "ok" else 0
            st["failed"] += 0 if r["status"] == "ok" else 1
            st["fallback"] += 1 if r["fallback"] else 0
            st["capped"] += 1 if r["cap_kind"] else 0
            st["tin"] += r["tin"] or 0
            st["tout"] += r["tout"] or 0
            st["queue_ms"] += r["queue_ms"] or 0
            st["gen_ms"] += r["gen_ms"] or 0
            st["_q"].append(r["queue_ms"])
            st["_ttft"].append(r["ttft_ms"])
            st["models"][r["model"] or "?"] = st["models"].get(r["model"] or "?", 0) + 1
            st["routes"][r["route"] or "?"] = st["routes"].get(r["route"] or "?", 0) + 1
            for g in gpus_of.get(r["model"], []):
                st["gpu_ms"][g] = st["gpu_ms"].get(g, 0) + (r["gen_ms"] or 0)
            st["first"] = min(st["first"], r["ts"])
            st["last"] = max(st["last"], r["ts_end"] or r["ts"])
        out_stages = []
        for st in stages.values():
            q, tt = st.pop("_q"), st.pop("_ttft")
            st["queue_p95_ms"] = round(percentile(q, 95)) if any(v is not None for v in q) else None
            st["queue_max_ms"] = max((v for v in q if v is not None), default=None)
            st["ttft_p50_ms"] = round(percentile(tt, 50)) if any(v is not None for v in tt) else None
            st["wall_s"] = round(st["last"] - st["first"], 1)
            out_stages.append(st)
        out_stages.sort(key=lambda s: s["first"])
        first = rows[0]["ts"]
        last = max((r["ts_end"] or r["ts"]) for r in rows)
        wall = max(last - first, 0.001)
        gen_total = sum((r["gen_ms"] or 0) for r in rows) / 1000.0
        queue_total = sum((r["queue_ms"] or 0) for r in rows) / 1000.0
        gpu = self.gpu_summary(first, last) if last - first >= 5 else []
        reqs = []
        for r in rows[-limit:]:
            d = json.loads(r["doc"])
            d["_id"] = r["id"]
            d["gpus"] = gpus_of.get(r["model"], [])
            reqs.append(d)
        return {
            "run_id": run_id, "task_id": task_id, "project": project,
            "requests": len(rows), "failed": sum(1 for r in rows if r["status"] != "ok"),
            "tokens": {"in": sum((r["tin"] or 0) for r in rows), "out": sum((r["tout"] or 0) for r in rows)},
            "window": {"first": first, "last": last, "wall_s": round(wall, 1)},
            "gateway_busy_s": round(gen_total, 1), "queue_s": round(queue_total, 1),
            "busy_ratio": round(min(gen_total / wall, 1.0), 3),
            "gpu": gpu,
            "stages": out_stages,
            "rows": reqs,
        }

    # ------------------------------------------------------------------ gpu
    def add_gpu_sample(self, t, gpus):
        """gpus: list of dicts from gateway.get_gpu (index, used, total, util, temp,
        power, plimit, sm, mem, fan, throttle, pcie_gen, pcie_w, rx, tx)."""
        rows = [(int(t), g["index"], g.get("used"), g.get("total"), g.get("util"), g.get("temp"),
                 g.get("power"), g.get("plimit"), g.get("sm"), g.get("mem"), g.get("fan"),
                 g.get("throttle"), g.get("pcie_gen"), g.get("pcie_w"), g.get("rx"), g.get("tx"))
                for g in gpus]
        with self._lock:
            self._db.executemany(
                "INSERT OR REPLACE INTO gpu_samples(t,gpu,used,total,util,temp,power,plimit,sm,mem,"
                "fan,throttle,pcie_gen,pcie_w,rx,tx) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            self._db.commit()
        self._maybe_prune()

    # ------------------------------------------------------------ GPU-PV link
    def add_pv_sample(self, t, dxg, warn, smi_age, smi_latency, state):
        """One minute of the host GPU link (GW-GPU-033): dxg kernel lines, dxgkrnl
        WARNING traces, nvidia-smi sample age and median lateness, the verdict."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO pv_samples(t,dxg,warn,smi_age,smi_latency,state) VALUES(?,?,?,?,?,?)",
                (int(t), int(dxg or 0), int(warn or 0), smi_age, smi_latency, state))
            self._db.commit()
        self._maybe_prune()

    def pv_series(self, since, until=None, step=60):
        """Buckets of `step` seconds: dxg lines and warnings summed, the worst
        sample age and lateness, oldest first."""
        until = until or time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT (t / ?) * ? AS t, SUM(dxg) dxg, SUM(warn) warn, MAX(smi_age) smi_age, "
                "MAX(smi_latency) smi_latency, COUNT(*) n FROM pv_samples WHERE t >= ? AND t < ? "
                "GROUP BY 1 ORDER BY 1", (int(step), int(step), int(since), int(until))).fetchall()
        return [dict(r) for r in rows]

    def pv_summary(self, since, until=None):
        until = until or time.time()
        with self._lock:
            r = self._db.execute(
                "SELECT COALESCE(SUM(dxg),0) dxg, COALESCE(SUM(warn),0) warn, MAX(smi_age) smi_age, "
                "MAX(smi_latency) smi_latency, COUNT(*) minutes, "
                "COALESCE(SUM(state='degraded'),0) degraded_min, COALESCE(SUM(state='critical'),0) critical_min "
                "FROM pv_samples WHERE t >= ? AND t < ?", (int(since), int(until))).fetchone()
        return dict(r) if r else {}

    def gpu_series(self, since, until=None, step=60):
        """Per GPU: averaged buckets of `step` seconds (max for memory, so a
        short spike is not smoothed away), oldest first."""
        until = until or time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT (t / ?) * ? AS b, gpu, MAX(used) used, MAX(total) total, AVG(util) util, "
                "MAX(temp) temp, AVG(power) power, MAX(plimit) plimit, AVG(sm) sm, AVG(fan) fan, "
                "MAX(throttle) throttle, AVG(rx) rx, AVG(tx) tx, COUNT(*) n "
                "FROM gpu_samples WHERE t >= ? AND t < ? GROUP BY b, gpu ORDER BY b",
                (step, step, int(since), int(until))).fetchall()
        out = {}
        for r in rows:
            out.setdefault(r["gpu"], []).append({
                "t": r["b"], "used": r["used"], "total": r["total"],
                "util": round(r["util"]) if r["util"] is not None else None,
                "temp": r["temp"], "power": round(r["power"], 1) if r["power"] is not None else None,
                "plimit": r["plimit"], "sm": round(r["sm"]) if r["sm"] is not None else None,
                "fan": round(r["fan"]) if r["fan"] is not None else None,
                "throttle": r["throttle"],
                "rx": round(r["rx"]) if r["rx"] is not None else None,
                "tx": round(r["tx"]) if r["tx"] is not None else None, "n": r["n"]})
        return [{"gpu": g, "points": pts} for g, pts in sorted(out.items())]

    def gpu_summary(self, since, until=None):
        """Active-time ratio and VRAM-hours per GPU over the range (GW-GPU-023/024)."""
        until = until or time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT gpu, COUNT(*) n, SUM(CASE WHEN util >= 5 THEN 1 ELSE 0 END) active, "
                "AVG(used) used, MAX(used) used_max, MAX(total) total, AVG(util) util, AVG(power) power, "
                "MAX(power) power_max, MAX(plimit) plimit, MAX(temp) temp_max, AVG(temp) temp_avg, "
                "SUM(CASE WHEN util < 5 AND used > total * 0.3 THEN 1 ELSE 0 END) idle_alloc, "
                "SUM(CASE WHEN util >= 95 THEN 1 ELSE 0 END) saturated, "
                "SUM(CASE WHEN temp >= 80 THEN 1 ELSE 0 END) hot, "
                "SUM(CASE WHEN (throttle & 232) <> 0 THEN 1 ELSE 0 END) throttled, "
                "SUM(CASE WHEN util < 5 AND plimit > 0 AND power >= plimit * 0.6 THEN 1 ELSE 0 END) power_idle, "
                "AVG(rx) rx, AVG(tx) tx "
                "FROM gpu_samples WHERE t >= ? AND t < ? GROUP BY gpu", (int(since), int(until))).fetchall()
        out = []
        for r in rows:
            n = r["n"] or 0
            hours = n * 5 / 3600.0            # samples are 5 s apart
            out.append({"gpu": r["gpu"], "samples": n, "hours": round(hours, 3),
                        "active_ratio": round(r["active"] / n, 3) if n else None,
                        "idle_alloc_ratio": round(r["idle_alloc"] / n, 3) if n else None,
                        "saturated_ratio": round(r["saturated"] / n, 3) if n else None,
                        "hot_ratio": round(r["hot"] / n, 3) if n else None,
                        "throttled_ratio": round(r["throttled"] / n, 3) if n else None,
                        "power_idle_ratio": round(r["power_idle"] / n, 3) if n else None,
                        "vram_hours_gib": round((r["used"] or 0) / 1024.0 * hours, 2),
                        "used_avg": round(r["used"]) if r["used"] is not None else None,
                        "used_max": r["used_max"], "total": r["total"],
                        "avg_util": round(r["util"]) if r["util"] is not None else None,
                        "avg_power": round(r["power"], 1) if r["power"] is not None else None,
                        "power_max": r["power_max"], "plimit": r["plimit"],
                        "temp_max": r["temp_max"],
                        "temp_avg": round(r["temp_avg"], 1) if r["temp_avg"] is not None else None,
                        "rx_avg": round(r["rx"]) if r["rx"] is not None else None,
                        "tx_avg": round(r["tx"]) if r["tx"] is not None else None,
                        "energy_wh": round((r["power"] or 0) * hours, 1)})
        return out

    # ----------------------------------------------------------- GPU leases
    def upsert_lease(self, lease, end_reason=None, detail=None):
        """One row per lease (gpulease.py), rewritten on every state change: who
        reserved how much of which card, when it was granted, confirmed loaded and
        ended, and why it ended (released / expired / refused / gateway restart)."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO gpu_leases(id,client,gpu,mb,purpose,state,requested_at,granted_at,"
                "loaded_at,ended_at,end_reason,used_mb,resident,evicted,detail) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (lease["id"], lease.get("client"), lease.get("gpu"), lease.get("mb"), lease.get("purpose"),
                 lease.get("state"), lease.get("requested_at"), lease.get("granted_at"), lease.get("loaded_at"),
                 lease.get("ended_at"), end_reason or lease.get("end_reason"), lease.get("used_mb"),
                 1 if lease.get("resident") else 0, json.dumps(lease.get("evicted") or []),
                 json.dumps(detail, default=str) if detail is not None else None))
            self._db.commit()

    def leases(self, since=None, limit=50):
        """Lease history, newest first."""
        sql, args = "SELECT * FROM gpu_leases", []
        if since is not None:
            sql += " WHERE requested_at >= ?"
            args.append(since)
        sql += " ORDER BY requested_at DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["evicted"] = json.loads(d["evicted"]) if d["evicted"] else []
            d["detail"] = json.loads(d["detail"]) if d["detail"] else None
            d["resident"] = bool(d["resident"])
            out.append(d)
        return out

    def lease_savings(self, since=None, cap_hours=4.0, now=None):
        """GPU-hours per lease client, for the "cost avoided vs renting a cloud GPU"
        meter. Every client that leases a card (VoiceStudio/TTS and any future engine)
        is counted here, the dollar-free twin of the LLM token meter. Each lease adds
        min(ended_at or now, granted_at + cap) - granted_at, so an abandoned lease that
        sat open until a restart (end_reason 'gateway restart') cannot inflate the sum.
        Prices are applied by the gateway, not here."""
        now = time.time() if now is None else now
        cap = max(0.0, float(cap_hours)) * 3600.0
        sql = "SELECT client, granted_at, ended_at, end_reason FROM gpu_leases WHERE granted_at IS NOT NULL"
        args = []
        if since is not None:
            sql += " AND granted_at >= ?"; args.append(since)
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        from datetime import datetime
        by, by_month, by_day, total_h = {}, {}, {}, 0.0
        for r in rows:
            client = r["client"] or "unknown"
            g, end, reason = r["granted_at"], r["ended_at"], (r["end_reason"] or "")
            if end is None:
                dur = now - g
            elif reason == "gateway restart":
                dur = min(end - g, cap)          # true end unknown -> bound it
            else:
                dur = end - g
            h = max(0.0, min(dur, cap)) / 3600.0
            b = by.setdefault(client, {"client": client, "gpu_hours": 0.0, "leases": 0})
            b["gpu_hours"] += h; b["leases"] += 1
            total_h += h
            dt = datetime.fromtimestamp(g)                 # local, to match the usage buckets
            ym, ymd = dt.strftime("%Y-%m"), dt.strftime("%Y-%m-%d")
            by_month[ym] = by_month.get(ym, 0.0) + h
            by_day[ymd] = by_day.get(ymd, 0.0) + h
        out = sorted(by.values(), key=lambda x: x["gpu_hours"], reverse=True)
        for b in out:
            b["gpu_hours"] = round(b["gpu_hours"], 4)
        return {"total_gpu_hours": round(total_h, 4), "by_client": out,
                "by_month": {k: round(v, 6) for k, v in by_month.items()},
                "by_day": {k: round(v, 6) for k, v in by_day.items()}}

    def close_open_leases(self, reason="gateway restart", ts=None):
        """Leases live in memory: at start every row still open ended with the old process."""
        with self._lock:
            cur = self._db.execute("UPDATE gpu_leases SET ended_at=?, end_reason=?, state='ended' "
                                   "WHERE ended_at IS NULL", (ts or time.time(), reason))
            self._db.commit()
            return cur.rowcount

    # --------------------------------------------------------------- events
    def add_event(self, type, message, severity="info", source="gateway", entity_type=None,
                  entity_id=None, meta=None, correlation_id=None, ts=None):
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events(ts,type,severity,source,entity_type,entity_id,message,meta,"
                "correlation_id) VALUES(?,?,?,?,?,?,?,?,?)",
                (ts or time.time(), type, severity, source, entity_type,
                 str(entity_id) if entity_id is not None else None, message,
                 json.dumps(meta, default=str) if meta is not None else None,
                 str(correlation_id) if correlation_id is not None else None))
            self._db.commit()
            return cur.lastrowid

    def has_event(self, type, correlation_id, ts, tolerance=1.0):
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM events WHERE type=? AND correlation_id IS ? AND ts BETWEEN ? AND ? LIMIT 1",
                (type, str(correlation_id) if correlation_id is not None else None,
                 ts - tolerance, ts + tolerance)).fetchone()
        return row is not None

    def events(self, since=None, until=None, type=None, severity=None, entity_type=None,
               entity_id=None, correlation_id=None, limit=200):
        where, args = [], []
        if since is not None:
            where.append("ts >= ?"); args.append(since)
        if until is not None:
            where.append("ts < ?"); args.append(until)
        for col, val in (("type", type), ("severity", severity), ("entity_type", entity_type),
                         ("entity_id", entity_id), ("correlation_id", correlation_id)):
            if val:
                if col == "type" and val.endswith("*"):
                    where.append("type LIKE ?"); args.append(val[:-1] + "%")
                else:
                    where.append(f"{col} = ?"); args.append(str(val))
        sql = "SELECT * FROM events"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY ts DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"]) if d["meta"] else None
            out.append(d)
        return out

    # ------------------------------------------------------------ anomalies
    #: onset type -> clearing type; an episode runs from the onset to the clear
    EPISODE_PAIRS = {"gpu.thermal": "gpu.thermal_cleared", "gpu.throttle": "gpu.throttle_cleared",
                     "gpu.unavailable": "gpu.recovered", "backend.unavailable": "backend.recovered",
                     "health.degraded": "health.healthy", "health.critical": "health.healthy"}

    def anomaly_episodes(self, since, until=None):
        """Start, end, duration and frequency of anomalies over the range
        (GW-INT-009), paired from onset and clearing events per entity."""
        until = until or time.time()
        types = list(self.EPISODE_PAIRS) + list(self.EPISODE_PAIRS.values())
        with self._lock:
            rows = self._db.execute(
                "SELECT ts, type, severity, entity_type, entity_id, message, meta FROM events "
                "WHERE ts >= ? AND ts < ? AND type IN (%s) ORDER BY ts" % ",".join("?" * len(types)),
                [since - 7 * 86400, until, *types]).fetchall()
        open_ep, episodes = {}, []
        for r in rows:
            key = (r["entity_type"], r["entity_id"])
            if r["type"] in self.EPISODE_PAIRS:
                kind = r["type"]
                cur = open_ep.get((key, kind))
                if cur:
                    if cur["severity"] != r["severity"]:      # escalated within the episode
                        cur["severity"] = r["severity"]
                        cur["message"] = r["message"]
                    continue
                open_ep[(key, kind)] = {"kind": kind, "entity_type": r["entity_type"],
                                        "entity_id": r["entity_id"], "start": r["ts"], "end": None,
                                        "severity": r["severity"], "message": r["message"]}
            else:
                for (k, kind), ep in list(open_ep.items()):
                    if k == key and self.EPISODE_PAIRS.get(kind) == r["type"]:
                        ep["end"] = r["ts"]
                        episodes.append(ep)
                        del open_ep[(k, kind)]
        episodes.extend(open_ep.values())
        out = []
        for ep in episodes:
            end = ep["end"] or until
            if end < since:
                continue
            ep["duration_s"] = round(end - ep["start"], 1)
            ep["open"] = ep["end"] is None
            out.append(ep)
        out.sort(key=lambda e: -e["start"])
        freq = {}
        for ep in out:
            k = f"{ep['kind']}:{ep['entity_type']}:{ep['entity_id']}"
            f = freq.setdefault(k, {"kind": ep["kind"], "entity_type": ep["entity_type"],
                                    "entity_id": ep["entity_id"], "count": 0, "total_s": 0.0, "open": False})
            f["count"] += 1
            f["total_s"] = round(f["total_s"] + ep["duration_s"], 1)
            f["open"] = f["open"] or ep["open"]
        return {"episodes": out[:200], "frequency": sorted(freq.values(), key=lambda f: -f["count"])}

    # ----------------------------------------------------------- placements
    def add_placement(self, digest, gpu, model=None, model_mib=None, kv_mib=None,
                      compute_mib=None, ts=None):
        with self._lock:
            self._db.execute(
                "INSERT INTO placements(ts,model,digest,gpu,model_mib,kv_mib,compute_mib) "
                "VALUES(?,?,?,?,?,?,?)",
                (ts or time.time(), model, digest, gpu, model_mib, kv_mib, compute_mib))
            self._db.commit()

    def has_placement(self, digest, ts, tolerance=2.0):
        """Is this load (digest at this journal time) already stored?"""
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM placements WHERE digest=? AND ts BETWEEN ? AND ? LIMIT 1",
                (digest, ts - tolerance, ts + tolerance)).fetchone()
        return row is not None

    def set_load_seconds(self, digest, ts, seconds, tolerance=2.0):
        """Ollama's measured load time ("llama-server started in N seconds") on the rows
        of one load; a load that already carries one keeps it."""
        with self._lock:
            cur = self._db.execute(
                "UPDATE placements SET load_s=? WHERE digest=? AND ts BETWEEN ? AND ? AND load_s IS NULL",
                (float(seconds), digest, ts - tolerance, ts + tolerance))
            self._db.commit()
            return cur.rowcount

    def loads(self, since, until=None):
        """Every model load in the range, oldest first: one row per (digest, load time)
        with the model name and the measured load seconds (None when not recorded)."""
        until = until or time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT ts, digest, MAX(model) model, MAX(load_s) load_s FROM placements "
                "WHERE ts >= ? AND ts < ? GROUP BY digest, ts ORDER BY ts",
                (since, until)).fetchall()
        return [dict(r) for r in rows]

    def pv_days(self, since, until=None):
        """Raw per-minute GPU-PV samples (t, dxg, warn, state) for day bucketing by the caller."""
        until = until or time.time()
        with self._lock:
            rows = self._db.execute(
                "SELECT t, dxg, warn, state FROM pv_samples WHERE t >= ? AND t < ? ORDER BY t",
                (int(since), int(until))).fetchall()
        return [dict(r) for r in rows]

    def meta_get(self, key, default=None):
        with self._lock:
            row = self._db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return row[0] if row else default

    def meta_set(self, key, value):
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES(?, ?)", (key, str(value)))
            self._db.commit()

    def placements(self):
        """The latest load of every digest: {digest: {model, ts, gpus: {gpu: {...}}}}."""
        # a load is the run of rows from one "using llama-server" line; the parser
        # stamps every row of a load with the SAME ts, so the latest load is the
        # rows at MAX(ts) per digest.
        with self._lock:
            rows = self._db.execute(
                "SELECT p.* FROM placements p JOIN (SELECT digest, MAX(ts) mts FROM placements "
                "GROUP BY digest) m ON p.digest = m.digest AND p.ts = m.mts "
                "ORDER BY p.id").fetchall()
        out = {}
        for r in rows:
            d = out.setdefault(r["digest"], {"digest": r["digest"], "model": r["model"],
                                             "ts": r["ts"], "gpus": {}})
            if r["model"]:
                d["model"] = r["model"]
            g = d["gpus"].setdefault(r["gpu"], {"model_mib": 0.0, "kv_mib": 0.0, "compute_mib": 0.0})
            for k in ("model_mib", "kv_mib", "compute_mib"):
                if r[k] is not None:
                    g[k] = max(g[k], r[k])
        return out

    # ------------------------------------------------------------- upkeep
    def _maybe_prune(self):
        now = time.time()
        if now - self._last_prune < 3600:
            return
        self._last_prune = now
        with self._lock:
            self._db.execute("DELETE FROM gpu_samples WHERE t < ?", (int(now - GPU_KEEP_SECONDS),))
            self._db.execute("DELETE FROM pv_samples WHERE t < ?", (int(now - GPU_KEEP_SECONDS),))
            self._db.execute("DELETE FROM requests WHERE ts < ?", (now - REQUEST_KEEP_SECONDS,))
            self._db.execute("DELETE FROM events WHERE ts < ?", (now - EVENT_KEEP_SECONDS,))
            self._db.execute("DELETE FROM gpu_leases WHERE requested_at < ?", (now - EVENT_KEEP_SECONDS,))
            self._db.commit()

    def counts(self):
        with self._lock:
            return {t: self._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in ("requests", "gpu_samples", "events", "placements")}

    def close(self):
        with self._lock:
            self._db.close()


# ------------------------------------------------------------ journal parser
_RE_LOAD = re.compile(r'msg="using llama-server for model" model=(\S*sha256-([0-9a-f]{64}))')
_RE_BUF = re.compile(r'CUDA(\d+) (model|KV|compute) buffer size\s*=\s*([0-9.]+) MiB')
#: Ollama's own measured load time, logged (twice) once the runner answers
_RE_STARTED = re.compile(r'msg="(?:llama-server|llama runner) started in ([0-9.]+) seconds"')
_RE_OOM = re.compile(r'out of memory|cudaMalloc failed|CUDA error|failed to allocate', re.I)


class JournalParser:
    """Turns the Ollama service journal into placement rows: the load line names
    the GGUF blob, and the llama.cpp buffer lines that follow say how many MiB of
    it (and of its KV cache) landed on each CUDA device."""

    def __init__(self, store, name_for_digest, on_event=None, on_oom=None, gpu_map=None):
        self.store = store
        self.name_for_digest = name_for_digest
        self.on_event = on_event
        self.on_oom = on_oom
        # an Ollama instance pinned with CUDA_VISIBLE_DEVICES logs its card as CUDA0 whatever the physical
        # index; gpu_map turns the process-local index into the physical one (None: identity)
        self.gpu_map = gpu_map
        self.digest = None
        self.model = None
        self.seen = {}
        self.load_ts = None
        self.pending = None     # (digest, load ts) waiting for its "started in N seconds" line

    def feed(self, line, ts=None):
        if self.on_oom and _RE_OOM.search(line):
            self.on_oom(line.strip()[:300], self.model or self.digest, ts)
            return "oom"
        m = _RE_STARTED.search(line)
        if m:
            if not self.pending:
                return None         # the duplicate line, or a load this parser never saw
            digest, load_ts = self.pending
            self.pending = None
            self.store.set_load_seconds(digest, load_ts, float(m.group(1)))
            return "started"
        m = _RE_LOAD.search(line)
        if m:
            load_ts = ts or time.time()
            self.pending = (m.group(2), load_ts)
            if ts is not None and self.store.has_placement(m.group(2), ts):
                self.digest = None          # already stored: skip this load's buffer lines
                return "known"
            self.digest = m.group(2)
            self.model = self.name_for_digest(self.digest)
            self.seen = {}
            self.load_ts = load_ts
            return "load"
        if not self.digest:
            return None
        m = _RE_BUF.search(line)
        if not m:
            return None
        gpu, kind, mib = int(m.group(1)), m.group(2), float(m.group(3))
        if self.gpu_map:
            gpu = int(self.gpu_map(gpu))
        col = {"model": "model_mib", "KV": "kv_mib", "compute": "compute_mib"}[kind]
        self.store.add_placement(self.digest, gpu, model=self.model, ts=self.load_ts, **{col: mib})
        first = gpu not in self.seen
        self.seen[gpu] = True
        if first and kind == "model" and self.on_event:
            self.on_event(self.model or self.digest[:12], gpu, mib, self.load_ts)
        return kind


def manifest_digests(models_dir):
    """{gguf blob digest: ['name:tag', ...]} from the manifests Ollama keeps on disk.
    Several tags share one blob (qwen3:8b and qwen3:8b-32k differ only in params),
    so a digest names every tag it backs; the caller picks the one in use."""
    out = {}
    root = os.path.join(models_dir, "manifests")
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            path = os.path.join(dirpath, fn)
            try:
                with open(path, encoding="utf-8") as fh:
                    man = json.load(fh)
            except Exception:
                continue
            rel = os.path.relpath(dirpath, root).split(os.sep)
            # registry.ollama.ai/library/<name>/<tag>  ->  name:tag
            name = "/".join(rel[2:]) if len(rel) >= 3 and rel[1] == "library" else "/".join(rel)
            for layer in man.get("layers") or []:
                if layer.get("mediaType", "").endswith(".model"):
                    dg = (layer.get("digest") or "").split(":")[-1]
                    if dg:
                        out.setdefault(dg, []).append(f"{name}:{fn}")
    for names in out.values():
        names.sort()
    return out
