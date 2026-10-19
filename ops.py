"""Operator panels (2026-10-19): are the backups current, how much time do model swaps
cost, and how often does the local builder land a task without the escalation.

Three read-only views, each computed from data that already exists on this host:

  backups   the hourly git-backup.service (its own unit file says which repo goes to
            which remote) and the weekly msi31-backup.service (its log). Freshness is
            measured, not assumed: local branch heads are compared with what each
            destination holds, and the age of the oldest commit not yet there is the
            number that turns red.
  swaps     model loads per day from the placements table (one load = the rows of one
            "using llama-server" journal line) and the load seconds Ollama measured
            itself ("llama-server started in N seconds"); dxg lines per day from
            pv_samples.
  builder   per ISO week, tasks that passed with no escalation vs tasks that needed one
            after a local stall, from the project's state/history.json and
            logs/escalations.jsonl (the same definitions as agent-ci's scorecard).

A hung NAS must never hang the gateway: everything that touches a network mount runs in
a background probe thread and the request only reads the last result. A probe that is
still running when the next one is due is reported as stuck instead of being doubled.

    python3 -m pytest tests/test_ops.py -q
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
import time
from datetime import date, datetime, timedelta

HOME = os.path.expanduser("~")
GIT_BACKUP_UNIT = os.environ.get(
    "GATEWAY_GIT_BACKUP_UNIT", os.path.join(HOME, ".config/systemd/user/git-backup.service"))
FULL_BACKUP_LOG = os.environ.get("GATEWAY_FULL_BACKUP_LOG", "/var/log/msi31-backup.log")
FULL_BACKUP_META = os.environ.get("GATEWAY_FULL_BACKUP_META", "/mnt/nas-usb/msi31-backup/current/_meta")

#: a destination is stale when its oldest missing commit is older than this
GIT_STALE_S = 2 * 3600
#: the hourly unit itself is stale when it has not finished a run in this long
UNIT_STALE_S = 2 * 3600
#: the weekly full copy is stale after a week plus a day
FULL_STALE_S = 8 * 86400
PROBE_EVERY_S = 300
CMD_TIMEOUT_S = 20

_GIT_PUSH = re.compile(r"git\s+-C\s+(\S+)\s+push\s+(\S+)\s+(.+?)\s*$")


def _run(args, timeout=CMD_TIMEOUT_S, env=None):
    """(returncode, stdout) — never raises; a timeout or a missing binary is rc 124/127."""
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        return 124, ""
    except OSError:
        return 127, ""


# ------------------------------------------------------------------ git backup
def parse_backup_unit(text):
    """[(repo, remote, [refspec...])] from git-backup.service's ExecStart lines. Only
    branch pushes are tracked (`--all` = every local branch, a bare name = that branch);
    other refspecs (refs/agent-ci/*) have no local branch head to compare with."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("ExecStart="):
            continue
        m = _GIT_PUSH.search(line)
        if not m:
            continue
        repo, remote, rest = m.group(1), m.group(2), m.group(3)
        specs = [s for s in shlex.split(rest) if s]
        branches = []
        for s in specs:
            if s == "--all":
                branches.append("--all")
            elif not s.startswith("-") and "/" not in s.split(":")[0] and "*" not in s:
                branches.append(s.split(":")[0])
        if branches:
            out.append((repo, remote, branches))
    return out


def destinations(text):
    """{(repo, remote): set(branches or '--all')} merged across lines."""
    acc = {}
    for repo, remote, branches in parse_backup_unit(text):
        acc.setdefault((repo, remote), set()).update(branches)
    return acc


def _heads(repo, prefix):
    rc, out = _run(["git", "-C", repo, "for-each-ref", "--format=%(objectname) %(refname)", prefix])
    if rc != 0:
        return None
    res = {}
    for line in out.splitlines():
        h, _, ref = line.partition(" ")
        if ref.startswith(prefix):
            res[ref[len(prefix):]] = h
    return res


def _last_push(repo, remote):
    """mtime of the newest reflog entry under logs/refs/remotes/<remote>: when a push to
    it last changed anything (git updates the remote-tracking ref on every push)."""
    rc, out = _run(["git", "-C", repo, "rev-parse", "--git-common-dir"])
    if rc != 0:
        return None
    gd = out.strip()
    if not os.path.isabs(gd):
        gd = os.path.join(repo, gd)
    root = os.path.join(gd, "logs", "refs", "remotes", remote)
    best = None
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            try:
                mt = os.path.getmtime(os.path.join(dirpath, fn))
            except OSError:
                continue
            best = mt if best is None or mt > best else best
    return best


def _remote_heads(repo, remote, url):
    """(heads, verified). A local-path remote (the NAS bare repo) is read for real with
    ls-remote under a timeout; a network remote (GitHub) is taken from the
    remote-tracking refs the last successful push left, so no request leaves the host."""
    if url and (url.startswith("/") or url.startswith("file://")):
        rc, out = _run(["git", "ls-remote", "--heads", url])
        if rc == 0:
            heads = {}
            for line in out.splitlines():
                h, _, ref = line.partition("\t")
                if ref.startswith("refs/heads/"):
                    heads[ref[len("refs/heads/"):]] = h
            return heads, True
        return _heads(repo, f"refs/remotes/{remote}/") or {}, False
    return _heads(repo, f"refs/remotes/{remote}/") or {}, None


def _unbacked(repo, local_heads, remote_heads):
    """(commit count, oldest committer time) of commits on the local heads that the
    remote does not have. Remote hashes unknown here are left out of the exclusion."""
    want = [h for b, h in local_heads.items() if remote_heads.get(b) != h]
    if not want:
        return 0, None
    have = sorted(set(remote_heads.values()))
    known = []
    if have:
        try:
            p = subprocess.run(["git", "-C", repo, "cat-file", "--batch-check"], input="\n".join(have) + "\n",
                               capture_output=True, text=True, timeout=CMD_TIMEOUT_S)
            for h, line in zip(have, p.stdout.splitlines()):
                if not line.endswith("missing"):
                    known.append(h)
        except (subprocess.TimeoutExpired, OSError):
            known = []
    rc, out = _run(["git", "-C", repo, "log", "--format=%ct", *sorted(set(want)), "--not", *known, "--"])
    if rc != 0:
        return len(want), None
    ts = [int(x) for x in out.split() if x.isdigit()]
    return len(ts), (min(ts) if ts else None)


def probe_destination(repo, remote, branches, now=None):
    now = now or time.time()
    rc, url = _run(["git", "-C", repo, "remote", "get-url", remote])
    url = url.strip() if rc == 0 else None
    row = {"repo": os.path.basename(repo.rstrip("/")), "path": repo, "remote": remote, "url": url,
           "kind": "nas" if url and url.startswith("/") else "github" if url and "github.com" in url else "remote",
           "branches": "all" if "--all" in branches else sorted(branches)}
    local = _heads(repo, "refs/heads/")
    if local is None:
        row.update(state="error", reason="not a git repository")
        return row
    if "--all" not in branches:
        local = {b: h for b, h in local.items() if b in branches}
    remote_heads, verified = _remote_heads(repo, remote, url)
    row["verified"] = verified
    row["last_push"] = _last_push(repo, remote)
    row["branches_total"] = len(local)
    row["branches_behind"] = sum(1 for b, h in local.items() if remote_heads.get(b) != h)
    if not remote_heads and verified is not True:
        # nothing was ever pushed there (a GitHub repo not created yet) — not a stale copy
        row.update(state="missing", unbacked=None, oldest_unbacked=None, lag_s=None,
                   reason="no push has reached this remote yet")
        return row
    n, oldest = _unbacked(repo, local, remote_heads)
    row["unbacked"] = n
    row["oldest_unbacked"] = oldest
    row["lag_s"] = round(now - oldest) if oldest else (0 if n == 0 else None)
    if verified is False:
        row.update(state="unreachable", reason="the NAS repository could not be read; showing the last pushed refs")
    elif n == 0:
        row.update(state="ok")
    elif oldest and now - oldest > GIT_STALE_S:
        row.update(state="stale", reason=f"{n} commit(s) not backed up, the oldest from {round((now - oldest) / 3600, 1)} h ago")
    else:
        row.update(state="pending", reason=f"{n} commit(s) waiting for the next hourly run")
    return row


def _user_env():
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return env


def unit_show(unit, props, user=False):
    """{prop: value} from `systemctl show`, timestamps as unix seconds (None when unset)."""
    args = ["systemctl", *(["--user"] if user else []), "show", unit, "--timestamp=unix",
            "-p", ",".join(props)]
    rc, out = _run(args, timeout=5, env=_user_env() if user else None)
    res = {}
    if rc != 0:
        return res
    for line in out.splitlines():
        k, _, v = line.partition("=")
        if v.startswith("@"):
            try:
                v = float(v[1:])
            except ValueError:
                pass
        elif v == "":
            v = None
        res[k] = v
    return res


def git_backup_status(unit_text=None, now=None):
    now = now or time.time()
    if unit_text is None:
        try:
            with open(GIT_BACKUP_UNIT, encoding="utf-8") as f:
                unit_text = f.read()
        except OSError as e:
            return {"error": f"cannot read {GIT_BACKUP_UNIT}: {e}", "rows": []}
    rows = [probe_destination(repo, remote, sorted(br), now=now)
            for (repo, remote), br in sorted(destinations(unit_text).items())]
    u = unit_show("git-backup.service", ["Result", "ExecMainStatus", "ExecMainExitTimestamp",
                                         "ExecMainStartTimestamp", "ActiveState"], user=True)
    t = unit_show("git-backup.timer", ["LastTriggerUSec", "NextElapseUSecRealtime", "ActiveState"], user=True)
    last_exit = u.get("ExecMainExitTimestamp") if isinstance(u.get("ExecMainExitTimestamp"), float) else None
    unit = {"result": u.get("Result"), "exit_status": u.get("ExecMainStatus"), "active": u.get("ActiveState"),
            "last_exit": last_exit, "timer_active": t.get("ActiveState"),
            "last_trigger": t.get("LastTriggerUSec") if isinstance(t.get("LastTriggerUSec"), float) else None}
    if not u:
        unit["state"] = "unknown"
    elif u.get("ActiveState") == "activating":
        unit["state"] = "running"
    elif u.get("Result") not in (None, "success"):
        unit["state"] = "failed"
    elif last_exit is None or now - last_exit > UNIT_STALE_S:
        unit["state"] = "stale"
    else:
        unit["state"] = "ok"
    if t and t.get("ActiveState") not in ("active", None):
        unit["state"] = "stale"
        unit["reason"] = "git-backup.timer is " + str(t.get("ActiveState"))
    return {"rows": rows, "unit": unit}


# ------------------------------------------------------------- weekly full copy
_LOG_LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}) (.*)$")


def parse_full_log(text):
    """Last start / done / failure from msi31-backup.log (lines '<iso> start|done (...)|FAILED: ...')."""
    last = {"start": None, "done": None, "failed": None, "done_note": None, "failed_note": None}
    for line in text.splitlines():
        m = _LOG_LINE.match(line.strip())
        if not m:
            continue
        try:
            t = datetime.fromisoformat(m.group(1)).timestamp()
        except ValueError:
            continue
        msg = m.group(2)
        if msg == "start":
            last["start"] = t
        elif msg.startswith("done"):
            last["done"], last["done_note"] = t, msg[4:].strip(" ()") or None
        elif msg.startswith("FAILED") or msg.startswith("rsync "):
            last["failed"], last["failed_note"] = t, msg[:200]
    return last


def _tail(path, nbytes=65536):
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - nbytes))
        return f.read().decode("utf-8", "replace")


def full_backup_status(now=None, log_text=None, unit=None, timer=None):
    now = now or time.time()
    if log_text is None:
        try:
            log_text = _tail(FULL_BACKUP_LOG)
        except OSError as e:
            log_text, err = "", str(e)
        else:
            err = None
    else:
        err = None
    last = parse_full_log(log_text)
    if unit is None:
        unit = unit_show("msi31-backup.service", ["ActiveState", "Result", "ExecMainStartTimestamp"])
    if timer is None:
        timer = unit_show("msi31-backup.timer", ["NextElapseUSecRealtime"])
    running = unit.get("ActiveState") in ("activating", "active")
    res = {"last_success": last["done"], "last_start": last["start"], "last_failure": last["failed"],
           "failure_note": last["failed_note"], "size": last["done_note"], "running": running,
           "result": unit.get("Result"), "next_run": timer.get("NextElapseUSecRealtime")
           if isinstance(timer.get("NextElapseUSecRealtime"), float) else None, "log_error": err}
    if last["failed"] and (not last["done"] or last["failed"] > last["done"]) and \
            (not running or (last["start"] and last["failed"] > last["start"])):
        res["state"] = "failed"
    elif last["done"] and now - last["done"] <= FULL_STALE_S:
        res["state"] = "running" if running else "ok"
    elif running:
        res["state"] = "running"      # the first copy, or a late one, is on its way
    else:
        res["state"] = "stale"
    return res


def full_backup_markers():
    """started / finished marker contents on the NFS copy (probe thread only: a hard NFS
    mount blocks the caller for as long as the NAS is away)."""
    out = {}
    for name in ("started", "finished"):
        try:
            with open(os.path.join(FULL_BACKUP_META, name), encoding="utf-8") as f:
                txt = f.read().strip()
            out[name] = datetime.fromisoformat(txt).timestamp()
        except (OSError, ValueError):
            out[name] = None
    return out


# ------------------------------------------------------------------ the probes
class Probe:
    """Runs `fn` in its own daemon thread every `every` seconds, on demand. get() never
    blocks: it returns the last result, and says when a run has been going too long."""

    def __init__(self, name, fn, every=PROBE_EVERY_S, stuck_after=120):
        self.name, self.fn, self.every, self.stuck_after = name, fn, every, stuck_after
        self._lock = threading.Lock()
        self.result = None
        self.at = None
        self.running_since = None
        self.error = None

    def _work(self):
        try:
            val, err = self.fn(), None
        except Exception as e:          # a probe never takes the gateway down
            val, err = None, repr(e)
        with self._lock:
            if val is not None:
                self.result, self.at = val, time.time()
            self.error = err
            self.running_since = None

    def kick(self, force=False):
        with self._lock:
            if self.running_since is not None:
                return False
            if not force and self.at and time.time() - self.at < self.every:
                return False
            self.running_since = time.time()
        threading.Thread(target=self._work, name=f"probe-{self.name}", daemon=True).start()
        return True

    def get(self):
        self.kick()
        with self._lock:
            rs = self.running_since
            return {"result": self.result, "at": self.at, "error": self.error,
                    "running_since": rs,
                    "stuck": bool(rs and time.time() - rs > self.stuck_after)}


_git_probe = Probe("git-backup", git_backup_status)
_full_probe = Probe("full-backup-markers", full_backup_markers)


def backups_report(now=None):
    """Everything the Backups panel shows. Local reads only on this thread."""
    now = now or time.time()
    g = _git_probe.get()
    m = _full_probe.get()
    full = full_backup_status(now=now)
    full["markers"] = m["result"]
    full["markers_stuck"] = m["stuck"]
    rows = (g["result"] or {}).get("rows") or []
    dests = {}
    for r in rows:
        d = dests.setdefault(r["kind"], {"kind": r["kind"], "repos": 0, "states": {}, "last_push": None,
                                         "oldest_unbacked": None, "unbacked": 0})
        d["repos"] += 1
        d["states"][r["state"]] = d["states"].get(r["state"], 0) + 1
        if r.get("last_push") and (d["last_push"] is None or r["last_push"] > d["last_push"]):
            d["last_push"] = r["last_push"]
        if r.get("oldest_unbacked") and (d["oldest_unbacked"] is None or r["oldest_unbacked"] < d["oldest_unbacked"]):
            d["oldest_unbacked"] = r["oldest_unbacked"]
        d["unbacked"] += r.get("unbacked") or 0
    rank = ["error", "stale", "unreachable", "pending", "missing", "ok"]
    for d in dests.values():
        d["state"] = next((s for s in rank if d["states"].get(s)), "ok")
    unit = (g["result"] or {}).get("unit") or {}
    if g["stuck"]:
        for d in dests.values():
            d["state"] = "stale"
            d["reason"] = "the backup probe has been waiting on the NAS for %d s" % (now - g["running_since"])
    return {"now": now, "probed_at": g["at"], "probe_running": bool(g["running_since"]), "probe_running_since": g["running_since"],
            "probe_stuck": g["stuck"],
            "probe_error": g["error"], "unit": unit, "destinations": sorted(dests.values(), key=lambda d: d["kind"]),
            "rows": rows, "full": full,
            "thresholds": {"git_stale_s": GIT_STALE_S, "unit_stale_s": UNIT_STALE_S, "full_stale_s": FULL_STALE_S}}


# ------------------------------------------------------------- swaps and dxg
def _day(ts):
    return datetime.fromtimestamp(ts).date().isoformat()     # the host's local day (CST)


def day_keys(days, today=None):
    today = today or date.today()
    return [(today - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]


def swaps_by_day(loads, pv_rows, days=14, today=None, embed=re.compile(r"embed", re.I)):
    """Per local day: loads, of which embedding-model loads, measured load seconds and how
    many loads carried a measurement; dxg lines, dxgkrnl warnings and minutes sampled."""
    keys = day_keys(days, today)
    out = {k: {"d": k, "loads": 0, "embed_loads": 0, "load_s": 0.0, "measured": 0, "models": {},
               "dxg": 0, "warn": 0, "pv_minutes": 0, "degraded_min": 0} for k in keys}
    for ld in loads:
        b = out.get(_day(ld["ts"]))
        if not b:
            continue
        b["loads"] += 1
        name = ld.get("model") or (ld.get("digest") or "")[:12]
        if embed.search(name or ""):
            b["embed_loads"] += 1
        if ld.get("load_s") is not None:
            b["load_s"] += float(ld["load_s"])
            b["measured"] += 1
        m = b["models"].setdefault(name, {"loads": 0, "load_s": 0.0})
        m["loads"] += 1
        m["load_s"] += float(ld.get("load_s") or 0)
    for r in pv_rows:
        b = out.get(_day(r["t"]))
        if not b:
            continue
        b["dxg"] += int(r.get("dxg") or 0)
        b["warn"] += int(r.get("warn") or 0)
        b["pv_minutes"] += 1
        b["degraded_min"] += 1 if r.get("state") in ("degraded", "critical") else 0
    rows = []
    for k in keys:
        b = out[k]
        b["load_s"] = round(b["load_s"], 1)
        b["models"] = sorted(({"model": n, "loads": v["loads"], "load_s": round(v["load_s"], 1)}
                              for n, v in b["models"].items()), key=lambda x: -x["load_s"])[:6]
        rows.append(b)
    return rows


def swaps_report(store, days=14, now=None):
    now = now or time.time()
    days = max(1, min(int(days), 60))
    since = datetime.combine(date.fromtimestamp(now) - timedelta(days=days - 1), datetime.min.time()).timestamp()
    loads = store.loads(since, now + 1)
    pv = store.pv_days(since, now + 1)
    rows = swaps_by_day(loads, pv, days=days, today=date.fromtimestamp(now))
    pv_first = pv[0]["t"] if pv else None
    measured_since = next((ld["ts"] for ld in loads if ld.get("load_s") is not None), None)
    return {"days": rows, "pv_since": pv_first, "load_measured_since": measured_since,
            "totals": {"loads": sum(r["loads"] for r in rows), "load_s": round(sum(r["load_s"] for r in rows), 1),
                       "measured": sum(r["measured"] for r in rows), "dxg": sum(r["dxg"] for r in rows)}}


# -------------------------------------------------------- local builder success
def _iso_week(ts):
    d = datetime.fromtimestamp(ts).date()
    return (d - timedelta(days=d.weekday())).isoformat()     # the Monday of that week


def _ts(s):
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def classify_tasks(history, ledger):
    """{task_id: {"class": local|escalated|strong_direct, "passed_at": ts}} for every task
    that PASSED. Same definitions as agent-ci's scorecard: escalated = the task stalled
    (HUMAN_REQUIRED) or an escalation cell ran for it; strong_direct = it was routed to the
    strong tier before any local attempt (by design, so it is not a local failure)."""
    ran = [r for r in ledger if isinstance(r, dict) and r.get("cell")
           and r.get("termination") not in ("not_run", None)]
    escalated = {r.get("task_id") for r in ran}
    strong = {r.get("task_id") for r in ran if (r.get("route") or {}).get("rule") == "strong_direct"}
    stalled = set()
    for h in history:
        if not isinstance(h, dict):
            continue
        tid = h.get("task_id")
        if h.get("stall_kind") == "strong_direct" or any(
                ((a or {}).get("failure_class") or {}).get("category") == "strong_direct"
                for a in (h.get("attempts") or [])):
            strong.add(tid)
        if h.get("status") == "HUMAN_REQUIRED":
            stalled.add(tid)
    out = {}
    for h in history:
        if not isinstance(h, dict) or h.get("status") != "PASSED":
            continue
        tid = h.get("task_id")
        t = _ts(h.get("updated_at")) or _ts(h.get("started_at"))
        if not tid or t is None or tid in out:
            continue
        cls = "strong_direct" if tid in strong else "escalated" if (tid in stalled or tid in escalated) else "local"
        out[tid] = {"class": cls, "passed_at": t}
    return out


def builder_weekly(history, ledger, weeks=12, now=None):
    now = now or time.time()
    tasks = classify_tasks(history, ledger)
    this_monday = date.fromisoformat(_iso_week(now))
    keys = [(this_monday - timedelta(weeks=i)).isoformat() for i in range(weeks - 1, -1, -1)]
    rows = {k: {"week": k, "local": 0, "escalated": 0, "strong_direct": 0} for k in keys}
    for t in tasks.values():
        r = rows.get(_iso_week(t["passed_at"]))
        if r:
            r[t["class"]] += 1
    for r in rows.values():
        tried = r["local"] + r["escalated"]
        r["rate"] = round(100.0 * r["local"] / tried, 1) if tried else None

    def window(a, b):
        sel = [t for t in tasks.values() if a <= t["passed_at"] < b]
        loc = sum(1 for t in sel if t["class"] == "local")
        esc = sum(1 for t in sel if t["class"] == "escalated")
        sd = sum(1 for t in sel if t["class"] == "strong_direct")
        return {"local": loc, "escalated": esc, "strong_direct": sd,
                "rate": round(100.0 * loc / (loc + esc), 1) if loc + esc else None}

    cur = window(now - 28 * 86400, now + 1)
    prev = window(now - 56 * 86400, now - 28 * 86400)
    allt = window(0, now + 1)
    return {"weeks": [rows[k] for k in keys], "current": cur, "previous": prev, "all_time": allt,
            "tasks": len(tasks)}


_builder_cache = {}


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _read_jsonl(path):
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def builder_report(root, weeks=12, state_dir="state", logs_dir="logs", now=None):
    """builder_weekly() for a project root, re-read only when its files change."""
    hp = os.path.join(root, state_dir, "history.json")
    lp = os.path.join(root, logs_dir, "escalations.jsonl")
    try:
        sig = (os.path.getmtime(hp), os.path.getmtime(lp) if os.path.exists(lp) else 0, int(weeks),
               int((now or time.time()) // 3600))
    except OSError:
        return {"error": f"no history at {hp}"}
    hit = _builder_cache.get(hp)
    if hit and hit[0] == sig:
        return hit[1]
    res = builder_weekly(_read_json(hp, []), _read_jsonl(lp), weeks=weeks, now=now)
    res["root"] = root
    _builder_cache[hp] = (sig, res)
    return res
