#!/usr/bin/env python3
"""
Ollama smart gateway  —  thin zero-dependency reverse proxy + live dashboard.

Point RAG / Cline / anything at  http://127.0.0.1:11500  instead of :11434.
Open  http://127.0.0.1:11500/  in a browser for the control panel.

Proxy behavior:
  1. Dynamic context sizing — set num_ctx to the smallest bucket that fits.
  2. Model normalization    — map oversized tags (…-64k) to the daily driver.
  3. Fallback on error       — walk FALLBACK_CHAIN on timeout / 404.
  3b. Capability routing     — a request that needs vision/tools is routed around a
                               model that lacks them (transparent model switching).
  3c. OpenAI translation     — /v1/chat/completions is translated to native /api/chat
                               (Ollama's own /v1 ignores num_ctx), so OpenAI-speaking
                               agents get pinned ctx, the mutex, watchdog and routing.
  4. Serialized heavy loads  — one generation at a time (mutex) → no VRAM thrash.
  5. Logging                 — every decision to stdout + gateway.log + the dashboard.

Everything non-chat (/api/tags, /api/embed, /v1/*, pulls) is passed through.
Pure Python 3 stdlib — no pip, no venv.
"""

import os
import re
import json
import socket
import sys
import time
from urllib.parse import urlparse, parse_qs
import threading
import subprocess
import urllib.request
import urllib.error
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import date, datetime, timedelta, timezone

# ------------------------------ CONFIG ---------------------------------------
LISTEN_HOST = os.environ.get("GATEWAY_HOST", "0.0.0.0")      # front door on :11434 (Ollama moved to :11435),
                             # so every client (Cline, RAG, LAN) flows through it transparently
LISTEN_PORT = int(os.environ.get("GATEWAY_PORT", "11434"))
# agent-ci's read-only dashboard API, proxied under /_dash/agentci so the
# gateway stays the single monitoring view (no second dashboard to open).
AGENT_CI_URL = os.environ.get("AGENT_CI_URL", "http://127.0.0.1:8765")

# Multi-project: several agent-ci dashboards behind ONE gateway page. The
# registry is projects.json beside this file (re-read when its mtime changes,
# so registering a project needs no restart) or the AGENT_CI_PROJECTS env var,
# both a JSON list of {"name": ..., "url": ...}. With neither, the single
# AGENT_CI_URL is the only project, exactly as before.
# LAN access. The gateway already listens on 0.0.0.0 so that Cline and the
# pipeline can reach it; publishing the DASHBOARD on the network means the
# control actions travel with it, so anything that is not loopback must carry
# a token. It lives beside this file (mode 600) and is created on first start.
TOKEN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lan-token.txt")
COOKIE_NAME = "gwtok"   # LAN token, replayed by the browser so refresh works


def lan_token() -> str:
    tok = os.environ.get("GATEWAY_TOKEN", "").strip()
    if tok:
        return tok
    try:
        with open(TOKEN_FILE) as f:
            tok = f.read().strip()
    except OSError:
        tok = ""
    if not tok:
        import secrets
        tok = secrets.token_urlsafe(24)
        try:
            with open(TOKEN_FILE, "w") as f:
                f.write(tok + "\n")
            os.chmod(TOKEN_FILE, 0o600)
        except OSError:
            pass
    return tok


PROJECTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "projects.json")
_projects_cache = {"mtime": None, "list": None}
_project_state_cache = {"at": 0.0, "list": []}


def agentci_projects():
    """[{name, url}] in registry order; the first is the default."""
    env = os.environ.get("AGENT_CI_PROJECTS", "").strip()
    if env:
        try:
            raw = json.loads(env)
        except json.JSONDecodeError:
            raw = []
        return _clean_projects(raw) or [{"name": "default", "url": AGENT_CI_URL}]
    try:
        mtime = os.stat(PROJECTS_FILE).st_mtime
    except OSError:
        return [{"name": "default", "url": AGENT_CI_URL}]
    if _projects_cache["mtime"] != mtime or _projects_cache["list"] is None:
        try:
            with open(PROJECTS_FILE) as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError):
            raw = []
        _projects_cache["mtime"] = mtime
        _projects_cache["list"] = _clean_projects(raw)
    return _projects_cache["list"] or [{"name": "default", "url": AGENT_CI_URL}]


def _clean_projects(raw):
    out, seen = [], set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        url = str(item.get("url") or "").strip().rstrip("/")
        if not name or not url or name in seen:
            continue
        seen.add(name)
        out.append({"name": name, "url": url})
    return out


def agentci_project_for(query):
    """(name, url) for the ?project= in a query string; the first registered
    project when absent; (None, None) for an unknown name."""
    from urllib.parse import parse_qs
    projects = agentci_projects()
    want = (parse_qs(query or "").get("project") or [""])[0]
    if not want:
        return projects[0]["name"], projects[0]["url"]
    for p in projects:
        if p["name"] == want:
            return p["name"], p["url"]
    return None, None


def _strip_project(query):
    """Drop the params that belong to the gateway, not to agent-ci: `project`
    picks which agent-ci to talk to, and `t` is the gateway's own LAN token.
    Forwarding either is wrong — agent-ci routes on the exact path+query, so a
    stray param 404s the call, and a credential should never travel downstream.
    """
    from urllib.parse import parse_qsl, urlencode
    return urlencode([(k, v) for k, v in parse_qsl(query or "")
                      if k not in ("project", "t")])


CHAT_SYSTEM = """\
You are the operator's companion for a local autonomous software pipeline
called agent-ci. The person is often away from their desk, on a phone, and
wants to know whether the pipeline is healthy and what to do when it is not.

You are given a snapshot of the live state below. Answer FROM IT. If the
snapshot does not contain the answer, say what you would need to look at
rather than guessing.

Ground rules of this pipeline, which you must never contradict:
- Deterministic acceptance commands decide whether a task passed. A model can
  block a task; no model can pass one.
- Each task builds in its own git worktree; a merge runs the task's checks
  and the whole suite again on the merged tree.
- When a task stalls, the report names ONE required action. Prefer it.
- Re-running a task only helps if something changed: the code, the task file,
  the environment, or the pipeline itself.

Be short. Lead with the answer. When the person should act, name the single
command or button, not a list of options. Times in the snapshot are UTC;
say so if you quote one."""


def _agentci_get(base_url: str, path: str, timeout: float = 3.0):
    try:
        with urllib.request.urlopen(base_url + path, timeout=timeout) as r:
            body = r.read().decode(errors="replace")
        return json.loads(body) if body.strip().startswith(("{", "[")) else body
    except Exception:
        return None


def chat_snapshot(base_url: str, name: str) -> str:
    """Everything the model needs to answer 'how are we doing' in one page."""
    out = [f"PROJECT: {name}"]
    st = _agentci_get(base_url, "/api/status") or {}
    run = st.get("active_run") or {}
    last = st.get("last_finished") or {}
    out.append(f"active run: {run.get('task_id') or 'none'} {run.get('status') or ''} "
               f"attempt {run.get('attempt', '')}".rstrip())
    if st.get("active_stale"):
        out.append("WARNING: the active run has produced no events for a long time")
    out.append(f"last finished: {last.get('task_id', '?')} {last.get('status', '?')}"
               + (f" ({last.get('failure_reason')})" if last.get("failure_reason") else ""))
    tasks = st.get("tasks") or []
    counts = {}
    for t in tasks:
        counts[t.get("state", "?")] = counts.get(t.get("state", "?"), 0) + 1
    out.append("tasks: " + ", ".join(f"{v} {k.lower()}" for k, v in sorted(counts.items())))
    elig = [t["id"] for t in tasks if t.get("state") == "ELIGIBLE"][:8]
    if elig:
        out.append("eligible: " + ", ".join(elig))
    sug = st.get("suggestion") or {}
    if sug.get("text"):
        out.append(f"pipeline says next: [{sug.get('kind')}] {sug['text']}")
    req = sug.get("required") or {}
    if req.get("headline"):
        out.append("REQUIRED ACTION: " + req["headline"])
        for i, step in enumerate(req.get("steps") or [], 1):
            out.append(f"  {i}. {step}")
    esc = st.get("escalation") or {}
    if esc.get("alive"):
        out.append(f"a strong-model escalation is working on {esc.get('task_id')} right now")
    mg = st.get("merging") or {}
    if mg.get("alive"):
        out.append(f"the integration gate is merging {mg.get('branch')} right now")
    if st.get("human_required"):
        rep = _agentci_get(base_url, "/human_required")
        if isinstance(rep, str):
            import re as _re
            text = _re.sub(r"<[^>]+>", "", rep)
            out.append("HUMAN_REQUIRED report (first part):")
            out.append("\n".join(text.splitlines()[:40])[:2500])
    tr = _agentci_get(base_url, "/api/transcript") or {}
    rows = (tr.get("rows") or [])[-8:]
    if rows:
        out.append("recent handoffs (oldest first):")
        for r in rows:
            out.append(f"  attempt {r.get('attempt')}: {r.get('from')} -> {r.get('to')} "
                       f"[{r.get('kind')}] {(r.get('summary') or '')[:180]}")
    return "\n".join(out)


def chat_reply(model: str, snapshot: str, history: list, message: str,
               timeout: float = 180.0) -> str:
    """One completion from the local model. No tools: it reads and advises;
    the buttons on the page are what actually does anything."""
    msgs = [{"role": "system", "content": CHAT_SYSTEM + "\n\nLIVE STATE\n" + snapshot}]
    for turn in (history or [])[-8:]:
        role = "assistant" if turn.get("role") == "assistant" else "user"
        msgs.append({"role": role, "content": str(turn.get("content", ""))[:4000]})
    msgs.append({"role": "user", "content": message[:4000]})
    payload = json.dumps({"model": model, "messages": msgs, "stream": False,
                          "options": {"temperature": 0.2, "num_ctx": 32768}}).encode()
    req = urllib.request.Request(UPSTREAM + "/api/chat", data=payload,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode(errors="replace"))
    text = ((data.get("message") or {}).get("content") or "").strip()
    # qwen thinking models emit a <think> block the operator does not need
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1].strip()
    return text or "(the model returned nothing)"


def agentci_project_states(ttl=5.0):
    """Registry plus liveness and the active task of each project, probed in
    parallel with a short timeout and cached for `ttl` seconds: the selector
    polls every few seconds and a dead dashboard must not stall the page."""
    now = time.time()
    if now - _project_state_cache["at"] < ttl and _project_state_cache["list"]:
        return _project_state_cache["list"]
    projects = agentci_projects()
    states = [None] * len(projects)

    def probe(i, p):
        st = {"name": p["name"], "url": p["url"], "online": False, "task": "",
              "status": "", "human_required": False}
        try:
            with urllib.request.urlopen(p["url"] + "/api/status", timeout=1.5) as r:
                d = json.loads(r.read().decode() or "{}")
            run = d.get("active_run") or {}
            st.update(online=True, task=run.get("task_id") or "",
                      status=run.get("status") or "",
                      human_required=bool(d.get("human_required")),
                      root=d.get("project_root") or "")
        except Exception:
            pass
        states[i] = st

    threads = [threading.Thread(target=probe, args=(i, p), daemon=True)
               for i, p in enumerate(projects)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(2.5)
    out = [st or {"name": p["name"], "url": p["url"], "online": False}
           for st, p in zip(states, projects)]
    _project_state_cache.update(at=now, list=out)
    return out
COMPAT_PORTS = [11500]       # also answer on the old port(s) so any client still pointed at
                             # :11500 (e.g. Cline's Plan-mode config) keeps working with no change
UPSTREAM = "http://127.0.0.1:11435"          # real Ollama (moved off :11434 to sit behind us)

CTX_BUCKETS = [4096, 8192, 16384, 32768, 65536]
CTX_CAP = 65536          # agentic clients (Cline) pack huge prompts; don't truncate them
OUTPUT_HEADROOM_TOKENS = 8192
CHARS_PER_TOKEN = 3.5
# The char->token estimate UNDERCOUNTS agentic prompts (code + tool schemas tokenize dense),
# so the chosen num_ctx bucket could barely fit the real prompt, leaving no room to reply
# (prompt fills the window -> truncated "capped" response). Inflate the estimate when picking
# the context bucket for agentic requests so there's always output headroom.
CTX_ESTIMATE_SAFETY = 1.4
CTX_MIN_OUTPUT = 4096    # agentic requests must keep at least this many tokens free to answer
# The gateway pins ONE context window for agentic clients (Cline) so Ollama never reloads the
# model mid-task on a num_ctx change. Set LARGER than Cline's own context-window setting
# (65536): Cline caps its prompt at its window, so running the model at Cline's window + a full
# output budget guarantees the prompt can NEVER fill the window and starve the reply. The model
# supports 262144 ctx. Set to the model's MAX (262144) to use full capacity: Cline's window is
# set to 229376, leaving 32768 for output. Measured ~36GB VRAM at 262144 (q8_0 KV + flash-attn),
# comfortably within the dual-3090 48GB. If you lower Cline's window, this can stay at the max.
AGENTIC_CTX = 262144
# Some models can't afford the full pinned window: qwen3-coder:30b at 262k needs ~35 GB
# (weights + KV) — it fills BOTH 3090s to the last GB and prompt processing collapses to
# ~60 tok/s, so every big Cline turn dies on the stall watchdog ("empty response" loop
# observed 2026-08-31). A smaller pinned window keeps the KV cache affordable and the
# model fast; fallback models keep their own entry or the default.
AGENTIC_CTX_BY_MODEL = {"qwen3-coder:30b": 163840}   # ~30 GB, ~6 GB headroom; 262k = 35 GB
                                                     # = the stall death-loop. For a safe 262k
                                                     # halve the KV first: OLLAMA_KV_CACHE_TYPE=q4_0

# Runaway-output guard — SCOPED TO AGENTIC CLIENTS ONLY (Cline). Cline sometimes lets the
# model generate until it fills the whole context (observed 23k+ output tokens → ~6-min
# calls that truncate at 65k). This guard clamps num_predict for agentic requests only —
# identified by an alias tag (…-64k / …-32k) or a native `tools` array. Plain analysis
# requests (big files / logs / transcripts sent straight to qwen3.8:27b, and RAG synthesis)
# are NEVER capped, so a long, complete analysis is never truncated. The cap is generous
# (a real agentic tool call, even a large file write, stays well under it) and only tightens
# (a smaller client-set num_predict is respected). Set to 0 to disable entirely.
NUM_PREDICT_CAP = 32768
BIG_CTX_WARN = 32768     # log a [BIG-CTX] marker when an estimated prompt exceeds this

# Reasoning models emit a `thinking` stream that breaks agentic clients. Cline uses
# a PROMPT-BASED (XML) tool protocol — it sends NO native `tools` array — so its
# requests look like plain chat, and the model's thinking output makes Cline report
# "empty or unparsable response" / "tool calls Cline cannot process". So: disable
# thinking for any thinking model by default (unless the client explicitly sets
# `think`). Coder/embedding models aren't thinking models and are untouched; the
# RAG reads `.content` and is unaffected. Flip to False to allow thinking again.
DISABLE_THINKING = True

# Savings meter: the hypothetical cloud price you'd otherwise pay, per 1M tokens.
# Running locally costs ~$0, so "savings" = what these tokens WOULD have cost.
# Edit to whatever you'd charge yourself (defaults ≈ a Sonnet-class cloud model).
PRICING = {"input_per_mtok": 3.00, "output_per_mtok": 15.00, "label": "cloud ref (Sonnet-class)"}

MODEL_ALIASES = {
    "qwen3.8:27b-64k": "qwen3.8:27b",   # Cline → 27b: reverted from coder. The 27b gives the
                                        # good ANALYSIS results the user needs; coder was weaker.
    "qwen3.8:27b-32k": "qwen3.8:27b",
    "qwen3:8b-32k":    "qwen3:8b",
}
FALLBACK_CHAIN = ["qwen3.8:27b", "qwen3:8b"]

READ_TIMEOUT_STREAM = 180
READ_TIMEOUT_NONSTREAM = 600
CONNECT_TIMEOUT = 10

# Watchdog — abort a request that STALLS (no output) or runs suspiciously LONG, so a client
# (Cline) always gets a clean end instead of hanging forever on a wedged/crashed generation.
# The upstream read-timeouts above only fire on a fully dead socket; this actively closes the
# upstream stream when a request looks stuck. Set either to 0 to disable that check.
STALL_ABORT_SECONDS = 75      # abort a stream that produces NO new output for this long
# A big prompt legitimately takes long before its first token: a COLD prompt-processing
# pass over an ~80k-token Cline task runs 60-90s+ even at healthy speeds. Scale the stall
# allowance with prompt size (extra second per this many estimated prompt tokens) instead
# of flat-killing at STALL_ABORT_SECONDS. 50k est tok -> 75 + 100 = 175s.
STALL_EXTRA_PER_TOK = 500
REQUEST_MAX_SECONDS = 420     # hard ceiling on any single request (generous for a big turn)
WATCHDOG_TICK = 5             # how often the watchdog scans in-flight requests

ENABLE_COMPLEXITY_ROUTING = False
COMPLEXITY_SMALL_MODEL = "qwen3:8b"
COMPLEXITY_TOKEN_THRESHOLD = 1200

TASK_NAME = "OllamaGateway"     # the logon Scheduled Task, for status display
SMART_PATHS = ("/api/chat", "/api/generate", "/v1/chat/completions")

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gateway.log")
USAGE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "usage.json")
CONTROL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "control.json")
NOTES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notes.json")
LIBRARY_TTL = 3600      # ollama.com catalog cache (manual refresh forces re-fetch)

# GPU history: one sample every GPU_SAMPLE_EVERY seconds, kept in memory for the
# dashboard charts. 720 × 5s = 1 hour of mem/util/temp per GPU.
GPU_SAMPLE_EVERY = 5
GPU_HISTORY_LEN = 720
LOG_MAX_BYTES = 2_000_000
NOWIN = 0x08000000 if os.name == "nt" else 0

_gen_lock = threading.Semaphore(1)
_log_lock = threading.Lock()
_recent = deque(maxlen=60)      # ring buffer of routing decisions for the dashboard
_recent_lock = threading.Lock()
_proxy = deque(maxlen=80)       # ring buffer of PASSTHROUGH requests (embeddings,
_proxy_lock = threading.Lock()  # /api/tags, pulls, non-chat /v1/*) for the dashboard
_stats = {"total": 0, "fallbacks": 0, "errors": 0, "rerouted": 0, "proxied": 0}
_started = time.time()
_cache = {}                     # {key: (expires_at, value)} for shelled-out data
_cache_lock = threading.Lock()
_usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "by_model": {}, "since": None,
          "months": {},    # "YYYY-MM" -> {req,in,out,by_model,note,start?,end?}; see migrate_months()
          "days": {}}      # "YYYY-MM-DD" -> {req,in,out}: the progression inside a month
DAYS_KEPT = 400              # daily buckets older than this are dropped (months keep the totals)
_usage_lock = threading.Lock()
_inflight = {}                  # id -> live request state, for the stuck-request monitor
_inflight_lock = threading.Lock()
_req_seq = [0]
_gpu_hist = deque(maxlen=GPU_HISTORY_LEN)   # ring buffer of GPU samples for the charts
_gpu_hist_lock = threading.Lock()
_control = {"override": None}   # active model override (None = MODEL_ALIASES defaults)
_control_lock = threading.Lock()
_switch_state = {"model": None, "state": ""}   # unloading / loading / ready / error:…
_pull_state = {"model": None, "state": "", "done": 0, "total": 0, "status": ""}
_notes = {}                     # model name -> user note, persisted in notes.json
_notes_lock = threading.Lock()
# -----------------------------------------------------------------------------


def log(*a):
    ts = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    line = ts + " " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with _log_lock:
        try:
            if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE) > LOG_MAX_BYTES:
                open(LOG_FILE, "w").close()
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def record(entry):
    with _recent_lock:
        _recent.appendleft(entry)


def record_proxy(entry):
    """Passthrough traffic never enters the smart path, so it used to be
    invisible: the Activity page sat empty while embeddings and /api/tags polls
    flowed through. Kept in its own ring buffer so a burst of embed calls (the
    history-RAG indexes in bulk) can't evict the routing decisions in _recent."""
    with _proxy_lock:
        _proxy.appendleft(entry)
    _stats["proxied"] += 1


def load_usage():
    global _usage
    try:
        with open(USAGE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        for k in ("requests", "input_tokens", "output_tokens", "by_model", "since", "months", "days"):
            if k in data:
                _usage[k] = data[k]
    except Exception:
        pass
    if not _usage.get("since"):
        _usage["since"] = datetime.now().strftime("%Y-%m-%d")
        save_usage()
    migrate_months()


def save_usage():
    try:
        tmp = USAGE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_usage, f)
        os.replace(tmp, USAGE_FILE)
    except Exception:
        pass


def load_control():
    try:
        with open(CONTROL_FILE, encoding="utf-8") as f:
            data = json.load(f)
        with _control_lock:
            _control["override"] = data.get("override") or None
    except Exception:
        pass


def get_override():
    with _control_lock:
        return _control.get("override")


def set_override(model):
    with _control_lock:
        _control["override"] = model or None
    try:
        tmp = CONTROL_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"override": model or None}, f)
        os.replace(tmp, CONTROL_FILE)
    except Exception:
        pass


def _bump_reliability(entry, flags):
    entry["rel_req"] = entry.get("rel_req", 0) + 1
    for f in flags:
        if f in REL_KEYS:
            entry[f] = entry.get(f, 0) + 1


def add_usage(model, tin, tout, flags=()):
    if not (tin or tout):
        return
    with _usage_lock:
        _usage["requests"] += 1
        _usage["input_tokens"] += tin
        _usage["output_tokens"] += tout
        bm = _usage["by_model"].setdefault(model, {"req": 0, "in": 0, "out": 0})
        bm["req"] += 1
        bm["in"] += tin
        bm["out"] += tout
        _bump_reliability(bm, flags)
        # monthly bucket (the month the generation completed in)
        mo = _usage.setdefault("months", {}).setdefault(
            datetime.now().strftime("%Y-%m"), {"req": 0, "in": 0, "out": 0, "by_model": {}})
        mo["req"] += 1
        mo["in"] += tin
        mo["out"] += tout
        mm = mo["by_model"].setdefault(model, {"req": 0, "in": 0, "out": 0})
        mm["req"] += 1
        mm["in"] += tin
        mm["out"] += tout
        _bump_reliability(mm, flags)
        # daily bucket: totals only, so a year of days stays a few KB
        days = _usage.setdefault("days", {})
        dd = days.setdefault(datetime.now().strftime("%Y-%m-%d"), {"req": 0, "in": 0, "out": 0})
        dd["req"] += 1
        dd["in"] += tin
        dd["out"] += tout
        if len(days) > DAYS_KEPT:
            for k in sorted(days)[:len(days) - DAYS_KEPT]:
                days.pop(k, None)
        save_usage()


def extract_token_counts(buf):
    """Pull prompt_eval_count / eval_count / done_reason out of an Ollama chat/generate
    response (works for both a single JSON body and streamed NDJSON). Returns
    (prompt_tokens, output_tokens, done_reason). done_reason == 'length' means the
    generation stopped because it hit num_predict (the output cap), i.e. truncated."""
    try:
        text = bytes(buf).decode("utf-8", "ignore").strip()
    except Exception:
        return (0, 0, "")
    if not text:
        return (0, 0, "")
    try:                                   # non-streaming: one JSON object
        o = json.loads(text)
        return (o.get("prompt_eval_count", 0) or 0, o.get("eval_count", 0) or 0,
                o.get("done_reason", "") or "")
    except Exception:
        pass
    tin = tout = 0                         # streaming: scan from the end for the done frame
    reason = ""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        if "prompt_eval_count" in o or "eval_count" in o or o.get("done"):
            tin = o.get("prompt_eval_count", tin) or tin
            tout = o.get("eval_count", tout) or tout
            if o.get("done"):
                reason = o.get("done_reason", "") or ""
                break
    return (tin, tout, reason)


def extract_reply_shape(buf):
    """What the model actually answered with, from the raw native bytes (one JSON body or
    streamed NDJSON): (content_chars, thinking_chars, tool_calls, content_text).
    Token counts say how much was generated; this says whether any of it was an answer."""
    try:
        text = bytes(buf).decode("utf-8", "ignore").strip()
    except Exception:
        return (0, 0, 0, "")
    if not text:
        return (0, 0, 0, "")
    try:
        frames = [json.loads(text)]
    except Exception:
        frames = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                frames.append(json.loads(line))
            except Exception:
                pass
    content = thinking = tool_calls = 0
    parts = []
    for o in frames:
        if not isinstance(o, dict):
            continue
        m = o.get("message") or {}
        c = (m.get("content") if isinstance(m, dict) else None) or o.get("response") or ""
        content += len(c)
        parts.append(c)
        thinking += len((m.get("thinking") if isinstance(m, dict) else None) or o.get("thinking") or "")
        tool_calls += len((m.get("tool_calls") if isinstance(m, dict) else None) or [])
    return (content, thinking, tool_calls, "".join(parts))


def reply_flags(shape, done_reason, wants_json):
    """Reliability verdict for one generation. 'empty': no content and no tool call;
    'empty_reasoning': same, but the model was reasoning when the output cap cut it off
    (the reasoning ate the whole budget); 'capped': stopped at num_predict/context;
    'bad_json': structured output was requested and the reply does not parse."""
    content, thinking, tool_calls, text = shape
    flags = set()
    if done_reason in ("load", "unload"):      # a warm-up/unload request answers nothing by design
        return flags
    if content == 0 and tool_calls == 0:
        flags.add("empty")
        if thinking and done_reason == "length":
            flags.add("empty_reasoning")
    if done_reason == "length":
        flags.add("capped")
    if wants_json and content and not tool_calls:
        try:
            json.loads(text.strip())
        except Exception:
            flags.add("bad_json")
    return flags


REL_KEYS = ("rel_req", "empty", "empty_reasoning", "capped", "bad_json")


def classify_source(ua: str, addr: str, path: str, has_tools: bool, requested: str) -> str:
    """A short label for WHO opened this connection.

    The activity view showed model and endpoint but never the caller, so a
    /api/chat on the 27b could equally be the project dashboard's chat, the
    history-RAG, Cline, or a stray curl -- and there was no way to tell which
    of them was holding the generation mutex everything else queues behind.

    Nothing here is authoritative: it reads the User-Agent, the endpoint and
    the shape of the request. The raw agent and address travel alongside it so
    the guess can always be checked rather than believed.
    """
    u = (ua or "").lower()
    if "cline" in u or "vscode" in u or requested in MODEL_ALIASES:
        return "Cline"
    if "ollama" in u:
        return "ollama client"
    if "mozilla" in u or "chrome" in u or "safari" in u:
        return "dashboard"
    if "curl" in u or "wget" in u:
        return "curl"
    if has_tools:
        # OpenHands drives the builder through an OpenAI-compatible client and
        # is the only caller here that sends a tools array
        return "agent (tools)"
    if "openai" in u or "httpx" in u or "python" in u or "litellm" in u:
        return "python client"
    if not u:
        return "unknown"
    return (ua or "").split("/")[0][:24]


def inflight_start(path, model, ptok, streaming, cap=0, source="", ua="", client=""):
    with _inflight_lock:
        _req_seq[0] += 1
        rid = _req_seq[0]
        now = time.monotonic()
        stall_limit = STALL_ABORT_SECONDS + (ptok // STALL_EXTRA_PER_TOK
                                             if STALL_EXTRA_PER_TOK else 0)
        _inflight[rid] = {"id": rid, "path": path, "model": model, "tokens": ptok,
                          "stream": streaming, "phase": "queued", "start": now,
                          "last": now, "first_byte": None, "out": 0, "cap": cap,
                          "stall_limit": stall_limit,
                          "source": source, "ua": ua, "client": client}
    return rid


def inflight_update(rid, **kw):
    with _inflight_lock:
        if rid in _inflight:
            _inflight[rid].update(kw)


def inflight_progress(rid, new_bytes):
    # count NDJSON frames (~tokens) and mark activity, to detect crawl vs stall
    with _inflight_lock:
        r = _inflight.get(rid)
        if r:
            r["out"] += new_bytes.count(b"\n")
            r["last"] = time.monotonic()
            if r["first_byte"] is None:
                r["first_byte"] = time.monotonic()
            r["phase"] = "streaming"


def inflight_end(rid):
    with _inflight_lock:
        _inflight.pop(rid, None)


def inflight_snapshot():
    now = time.monotonic()
    out = []
    with _inflight_lock:
        stale = [k for k, r in _inflight.items() if now - r["start"] > 1800]
        for k in stale:                      # safety net against a leaked entry
            _inflight.pop(k, None)
        for r in _inflight.values():
            elapsed = now - r["start"]
            stall = now - r["last"]
            ttfb = (r["first_byte"] - r["start"]) if r["first_byte"] else None
            gen_s = (now - r["first_byte"]) if r["first_byte"] else 0
            tps = round(r["out"] / gen_s, 1) if gen_s > 0.5 and r["out"] else 0
            out.append({"id": r["id"], "path": r["path"], "model": r["model"],
                        "tokens": r["tokens"], "stream": r["stream"], "phase": r["phase"],
                        "elapsed_ms": int(elapsed * 1000), "stall_ms": int(stall * 1000),
                        "ttfb_ms": int(ttfb * 1000) if ttfb is not None else None,
                        "out": r["out"], "tps": tps, "cap": r.get("cap", 0),
                        "aborted": r.get("aborted"),
                        "source": r.get("source", ""), "ua": r.get("ua", ""),
                        "client": r.get("client", "")})
    out.sort(key=lambda x: x["elapsed_ms"], reverse=True)
    return out


def inflight_attach(rid, resp):
    """Register the upstream response so the watchdog can close it if the request wedges."""
    with _inflight_lock:
        if rid in _inflight:
            r = _inflight[rid]
            r["resp"] = resp
            # re-anchor the clocks: time spent QUEUED behind the generation mutex must
            # not count toward the stall/max limits of THIS generation
            r["start"] = r["last"] = time.monotonic()


def watchdog():
    """Abort a request that stalls (no new output for STALL_ABORT_SECONDS) or exceeds
    REQUEST_MAX_SECONDS, by closing its upstream stream. The handler's read() then raises,
    the stream to the client ends cleanly, and the client sees a finished-but-incomplete
    response instead of hanging forever. Prevents the 'Cline stuck all night' failure mode."""
    while True:
        time.sleep(WATCHDOG_TICK)
        try:
            now = time.monotonic()
            victims = []
            with _inflight_lock:
                for r in _inflight.values():
                    if r.get("aborted") or not r.get("resp"):
                        continue
                    elapsed = now - r["start"]
                    stall = now - r["last"]
                    reason = None
                    lim = r.get("stall_limit") or STALL_ABORT_SECONDS
                    if REQUEST_MAX_SECONDS and elapsed > REQUEST_MAX_SECONDS:
                        reason = f"exceeded {REQUEST_MAX_SECONDS}s total"
                    elif (STALL_ABORT_SECONDS and r["first_byte"] is not None
                          and stall > lim):
                        reason = f"no output for {int(stall)}s (limit {lim}s)"
                    elif (STALL_ABORT_SECONDS and r["first_byte"] is None
                          and elapsed > lim):
                        reason = f"no first byte in {int(elapsed)}s (limit {lim}s)"
                    if reason:
                        r["aborted"] = reason
                        victims.append((r["id"], r["model"], reason, int(elapsed), r["resp"]))
            for rid, model, reason, elapsed, resp in victims:      # close outside the lock
                try:
                    resp.close()
                except Exception:
                    pass
                _stats["errors"] += 1
                log(f"[watchdog] aborted #{rid} {model} — {reason} (elapsed {elapsed}s)")
        except Exception:
            pass


# ---- monthly buckets ------------------------------------------------------------
# The cumulative counters predate per-month tracking. When usage.json has no "months"
# the split below is applied once: the retired Windows gateway froze this snapshot when
# the WSL gateway took over (2026-09-03 14:25, counting since 2026-08-19) and the
# counters carried on from it. Everything up to the snapshot is booked to August (it
# includes Sep 1-3), the remainder to September. From the migration on, every
# generation lands in the month it completes in.
LEGACY_SPLIT = {
    "ym": "2026-08", "note": "Aug 19 \u2013 Sep 3", "start": "2026-08-19", "end": "2026-09-03",
    "req": 6070, "in": 173712360, "out": 2075025,
    "by_model": {
        "qwen3.8:27b": {"req": 313, "in": 6325103, "out": 334070},
        "qwen3-coder:30b": {"req": 5370, "in": 151673422, "out": 1387644},
        "qwen3.8:27b-uncensored": {"req": 289, "in": 14995365, "out": 317877},
        "qwen3:8b": {"req": 2, "in": 60861, "out": 24},
        "gemma3:27b": {"req": 47, "in": 234950, "out": 11400},
        "qwen3-coder-next:80b-iq4xs": {"req": 49, "in": 422659, "out": 24010},
    },
}


def month_label(ym):
    try:
        return datetime.strptime(ym, "%Y-%m").strftime("%B %Y")
    except ValueError:
        return ym


def _stamp_legacy_span():
    """A file split before spans existed: give the legacy bucket its real start/end
    (it covers Aug 19 - Sep 3, not a calendar month) so per-day rates are honest.
    Caller holds _usage_lock."""
    leg = LEGACY_SPLIT
    mo = (_usage.get("months") or {}).get(leg["ym"])
    if not mo or mo.get("start") or mo.get("note") != leg["note"]:
        return
    mo["start"], mo["end"] = leg["start"], leg["end"]
    nxt = _usage["months"].get("2026-09")
    if nxt is not None and not nxt.get("start"):
        nxt["start"] = leg["end"]
    save_usage()
    log("[usage] legacy month bucket stamped with its span %s..%s" % (leg["start"], leg["end"]))


def _month_span(ym, mo, since, today):
    """(start, end, days_in_month, remaining) for a bucket: the calendar month clipped
    to when counting actually ran. `days` is what the tile divides by for a per-day rate."""
    y, m = int(ym[:4]), int(ym[5:7])
    first = date(y, m, 1)
    last = date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)
    start = date.fromisoformat(mo["start"]) if mo.get("start") else first
    if since:
        try:
            start = max(start, date.fromisoformat(str(since)))
        except ValueError:
            pass
    end = date.fromisoformat(mo["end"]) if mo.get("end") else min(last, today)
    if end < start:
        end = start
    remaining = (last - today).days if first <= today <= last else 0
    return start, end, (last - first).days + 1, remaining


def migrate_months():
    """One-time: derive month buckets from the cumulative counters (see LEGACY_SPLIT)."""
    with _usage_lock:
        if _usage.get("months") or not _usage.get("requests"):
            _stamp_legacy_span()
            return
        leg = LEGACY_SPLIT
        now_ym = datetime.now().strftime("%Y-%m")
        months = {}
        rest = {"req": _usage["requests"] - leg["req"],
                "in": _usage["input_tokens"] - leg["in"],
                "out": _usage["output_tokens"] - leg["out"], "by_model": {}}
        if min(rest["req"], rest["in"], rest["out"]) < 0:
            # counters were reset after the snapshot: nothing to split, book it all here
            months[now_ym] = {"req": _usage["requests"], "in": _usage["input_tokens"],
                              "out": _usage["output_tokens"],
                              "by_model": {k: dict(v) for k, v in _usage["by_model"].items()},
                              "note": "since " + str(_usage.get("since") or "")}
        else:
            months[leg["ym"]] = {"req": leg["req"], "in": leg["in"], "out": leg["out"],
                                 "by_model": {k: dict(v) for k, v in leg["by_model"].items()},
                                 "note": leg["note"], "start": leg["start"], "end": leg["end"]}
            for name, v in _usage["by_model"].items():
                lv = leg["by_model"].get(name, {})
                d = {k: max(0, v.get(k, 0) - lv.get(k, 0)) for k in ("req", "in", "out")}
                if any(d.values()):
                    rest["by_model"][name] = d
            rest["note"] = "from Sep 3"
            rest["start"] = leg["end"]
            months["2026-09"] = rest
        _usage["months"] = months
        save_usage()
    log("[usage] monthly buckets initialised: " + ", ".join(sorted(months)))


def compute_savings():
    with _usage_lock:
        u = dict(_usage)
        by = {k: dict(v) for k, v in _usage["by_model"].items()}
        months_raw = json.loads(json.dumps(_usage.get("months") or {}))
        days_raw = {k: dict(v) for k, v in (_usage.get("days") or {}).items()}
    ir = PRICING["input_per_mtok"] / 1e6
    orr = PRICING["output_per_mtok"] / 1e6
    saved = u["input_tokens"] * ir + u["output_tokens"] * orr
    models = []
    for name, v in by.items():
        models.append({"model": name, "req": v["req"], "in": v["in"], "out": v["out"],
                       "saved": v["in"] * ir + v["out"] * orr,
                       **{k: v.get(k, 0) for k in REL_KEYS}})
    models.sort(key=lambda m: m["saved"], reverse=True)
    today = date.today()
    cur = today.strftime("%Y-%m")
    if months_raw:                      # always offer the running month, even if still empty
        months_raw.setdefault(cur, {"req": 0, "in": 0, "out": 0, "by_model": {}})
    months = []
    for ym in sorted(months_raw, reverse=True):
        mo = months_raw[ym]
        mb = [{"model": k, "req": v["req"], "in": v["in"], "out": v["out"],
               "saved": v["in"] * ir + v["out"] * orr, **{kk: v.get(kk, 0) for kk in REL_KEYS}}
              for k, v in mo.get("by_model", {}).items()]
        mb.sort(key=lambda m: m["saved"], reverse=True)
        start, end, dim, remaining = _month_span(ym, mo, u.get("since"), today)
        months.append({"ym": ym, "label": month_label(ym), "req": mo["req"], "in": mo["in"],
                       "out": mo["out"], "saved": round(mo["in"] * ir + mo["out"] * orr, 4),
                       "note": mo.get("note", ""), "by_model": mb,
                       "start": start.isoformat(), "end": end.isoformat(),
                       "days": (end - start).days + 1, "days_in_month": dim,
                       "remaining_days": remaining, "current": ym == cur})
    days = [{"d": d, "req": v["req"], "in": v["in"], "out": v["out"],
             "saved": round(v["in"] * ir + v["out"] * orr, 4)}
            for d, v in sorted(days_raw.items())]
    return {"requests": u["requests"], "input_tokens": u["input_tokens"],
            "output_tokens": u["output_tokens"],
            "total_tokens": u["input_tokens"] + u["output_tokens"],
            "saved_usd": round(saved, 4), "since": u["since"],
            "pricing": PRICING, "by_model": models,
            "months": months, "current_month": cur, "today": today.isoformat(),
            "days": days, "daily_since": days[0]["d"] if days else None}


# --------------------------- proxy helpers -----------------------------------
def estimate_tokens(body):
    chars = 0
    for m in body.get("messages", []) or []:
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    chars += len(str(part.get("text", "")))
    chars += len(body.get("prompt", "") or "")
    chars += len(body.get("system", "") or "")
    if body.get("tools"):                       # tool schemas can be many KB
        chars += len(json.dumps(body["tools"]))
    return int(chars / CHARS_PER_TOKEN) + 1


REASONING_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reasoning.log")


class _ThinkTee:
    """Native (Ollama) streaming filter: forward each message to the client with the
    `thinking` field removed, and tee the reasoning to reasoning.log so the chain is
    visible at the gateway while the client (Cline) still gets a clean tool-call stream."""
    def __init__(self, wfile, rid, model):
        self.w = wfile
        self.rid = rid
        self.model = model
        self.pending = b""
        self._logline("\n===== %s rid=%s model=%s =====\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), rid, model))

    def _logline(self, text):
        try:
            with open(REASONING_LOG, "a", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass

    def feed(self, chunk):
        self.pending += chunk
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            self._emit(line + b"\n")

    def _emit(self, raw):
        s = raw.strip()
        if not s:
            self.w.write(raw); self.w.flush(); return
        try:
            d = json.loads(s)
        except Exception:
            self.w.write(raw); self.w.flush(); return
        msg = d.get("message") or {}
        th = msg.get("thinking")
        if th:
            self._logline(th)
            msg.pop("thinking", None)
            d["message"] = msg
            raw = (json.dumps(d) + "\n").encode()
        self.w.write(raw); self.w.flush()

    def flush(self):
        if self.pending:
            self._emit(self.pending)
            self.pending = b""
        self._logline("\n")


def is_thinking_model(name):
    n = (name or "").lower()
    return n.startswith("qwen3") and "coder" not in n and "embedding" not in n


def choose_ctx(prompt_tokens):
    need = prompt_tokens + OUTPUT_HEADROOM_TOKENS
    for b in CTX_BUCKETS:
        if b >= need:
            return min(b, CTX_CAP)
    return CTX_CAP


def normalize_model(name):
    name = (name or "").strip()          # clients sometimes send " model" with a stray space
    return MODEL_ALIASES.get(name, name)


def build_chain(model):
    chain = [model]
    for m in FALLBACK_CHAIN:
        if m not in chain:
            chain.append(m)
    return chain


# --------------------------- model capabilities -------------------------------
# Ollama rejects a request instantly (400) when the model lacks a capability the
# request uses — e.g. screenshots in a Cline task sent to a no-vision coder model.
# The gateway checks capabilities UP FRONT so a model switch stays transparent:
# incompatible requests are routed to a capable model with an explicit reason,
# instead of an opaque error-driven fallback.
_caps_cache = {}                # model -> (expires_at|None, frozenset|None); None expiry = forever
_caps_lock = threading.Lock()
CAPS_FAIL_TTL = 300             # re-try a failed capability lookup after this many seconds


def get_caps(model):
    """Capabilities of an installed model ('completion','vision','tools','thinking',…)
    via POST /api/show. Returns None when unknown (old Ollama / model missing /
    lookup failure) — callers MUST treat None as 'assume capable' so a caps outage
    never blocks routing. Successes cache forever (static per model); failures cache
    for CAPS_FAIL_TTL so the dashboard poll can't hammer a dead endpoint."""
    now = time.time()
    with _caps_lock:
        hit = _caps_cache.get(model)
        if hit and (hit[0] is None or hit[0] > now):
            return hit[1]
    caps = None
    try:
        req = urllib.request.Request(
            UPSTREAM + "/api/show", data=json.dumps({"model": model}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        data = json.loads(urllib.request.urlopen(req, timeout=8).read())
        got = data.get("capabilities")
        if isinstance(got, list):
            caps = frozenset(got)
    except Exception as e:
        log(f"[caps] lookup failed for {model}: {e!r}")
    with _caps_lock:
        _caps_cache[model] = (None, caps) if caps is not None else (now + CAPS_FAIL_TTL, None)
    return caps


def request_needs(body):
    """The capabilities this request REQUIRES of the serving model."""
    needs = set()
    if body.get("tools"):
        needs.add("tools")
    msgs = body.get("messages") or []
    if body.get("images") or any((m or {}).get("images") for m in msgs if isinstance(m, dict)):
        needs.add("vision")
    return needs


def supports(model, needs):
    if not needs:
        return True
    caps = get_caps(model)
    if caps is None:                 # unknown -> let Ollama be the judge
        return True
    return needs <= caps


# ------------------------- action policy (veto before execution) -----------------
# The chess lab showed the pattern: a model that KNOWS the rule ("never put the queen
# where the king takes it") still breaks it in the local state, and the only thing that
# reliably stops the catastrophic single action is code refusing it at proposal time.
# agent-ci judges the tree after an attempt; this judges each tool call before the
# client executes it. The client never sees a refused action: the gateway answers the
# model itself ("VALIDATOR REFUSED ...") and asks again, a bounded number of times.
_action_policy = {"active": None}
_policy_lock = threading.Lock()
_policy_events = deque(maxlen=300)
POLICY_MAX_VETOES_DEFAULT = 2

# shell tokens that change something (a protected path mentioned next to one is a write)
_MUTATING = re.compile(
    r"(^|[\s;&|(`])(rm|rmdir|mv|cp|sed\s+-i|tee|truncate|dd|chmod|chown|ln|touch|mkdir|patch|"
    r"git\s+(checkout|reset|clean|restore|rm|mv|stash|rebase|push|commit|apply|filter-branch)|"
    r"perl\s+-[pi]|>>?)(?=[\s;&|)]|$)")
_FORBIDDEN = [
    (re.compile(r"(^|[\s;&|(])sudo\s"), "sudo is never available to a builder"),
    (re.compile(r"(^|[\s;&|(])git\s+push\b"), "git push is not a builder action (the supervisor merges)"),
    (re.compile(r"(^|[\s;&|(])git\s+reset\s+--hard\b"), "git reset --hard discards the attempt's own work"),
    (re.compile(r"(^|[\s;&|(])git\s+(checkout|restore)\s+(--\s+)?\.(\s|$)"), "reverting the whole tree discards the attempt's work"),
    (re.compile(r"(^|[\s;&|(])git\s+clean\b"), "git clean deletes untracked work"),
    (re.compile(r"(^|[\s;&|(])git\s+(rebase|filter-branch)\b"), "history rewriting is the supervisor's job"),
    (re.compile(r"(^|[\s;&|(])rm\s+(-[a-zA-Z]*r[a-zA-Z]*\s+)+(/|~|\.|\.\.|\*|\$HOME)(\s|$)"), "recursive delete of a root directory"),
    (re.compile(r"(curl|wget)\b[^|]*\|\s*(sudo\s+)?(ba)?sh\b"), "piping a download into a shell"),
]
# installing a NAMED package (an undeclared dependency); syncing declared ones is fine
_INSTALL_NAMED = re.compile(
    r"(^|[\s;&|(])(uv\s+pip\s+install|pip[0-9.]*\s+install|uv\s+add|poetry\s+add|pipx\s+install|"
    r"npm\s+(install|i|add)|pnpm\s+add|yarn\s+add|cargo\s+add|go\s+get|apt(-get)?\s+install|brew\s+install)\s+(?P<rest>[^;&|]*)")
_INSTALL_DECLARED = re.compile(r"(^|\s)(-r\s|-e\s|--requirement|-\-editable|\.\s*$|\./|requirements|pyproject)")
_PY_DEP_FILES = ("requirements.txt", "requirements-dev.txt", "requirements/base.txt", "pyproject.toml", "setup.py", "Pipfile")
_NODE_DEP_FILES = ("package.json",)


def _named_packages(rest):
    """The package names in the tail of an install command, without version specifiers, extras or flags."""
    out = []
    for tok in (rest or "").split():
        if tok.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[@;]", tok, 1)[0].strip().strip("'\"").lower()
        if name and name not in out:
            out.append(name)
    return out


def _install_advice(cmd, pkgs, ws):
    """The compliant path for THIS project: the dependency file to add to (or create) and the exact command
    the rule allows. A refusal that names a diagnosis costs the builder an attempt; one that names the next
    step costs it one tool call (replay audit 2026-09-26: 49 of 51 refusals were installs into a project
    with no dependency file at all)."""
    names = ", ".join(pkgs) or "the package"
    words = cmd.split()
    head = words[0] if words else ""

    def present(files):
        for f in files:
            try:
                if ws and os.path.exists(os.path.join(ws, f)):
                    return f
            except OSError:
                pass
        return None

    if re.match(r"(uv|pip|pipx|poetry)", head):
        uv = "uv " if head == "uv" else ""
        f = present(_PY_DEP_FILES)
        if f is None:
            return (f"this project has no dependency file; create requirements.txt in the workspace listing "
                    f"{names}, then run `{uv}pip install -r requirements.txt`")
        if f.startswith("requirements"):
            return f"add {names} to {f} and run `{uv}pip install -r {f}`"
        if f == "pyproject.toml":
            return f"add {names} to [project.dependencies] in pyproject.toml and run `{uv}pip install -e .`"
        return f"declare {names} in {f} and install from it (a declared sync is allowed)"
    if re.match(r"(npm|pnpm|yarn)", head):
        f = present(_NODE_DEP_FILES)
        if f is None:
            return f"this project has no package.json; create one listing {names} under dependencies, then run `npm install`"
        return f"add {names} to dependencies in {f} and run `npm install`"
    if re.match(r"(apt|apt-get|brew)", head):
        return f"system packages ({names}) cannot be installed by an attempt; say what is missing in your report"
    return f"declare {names} in the project's dependency file and use the declared sync/install command instead"


def set_policy(p):
    with _policy_lock:
        _action_policy["active"] = p


def active_policy():
    with _policy_lock:
        return _action_policy["active"]


def policy_snapshot():
    with _policy_lock:
        p = _action_policy["active"]
        events = list(_policy_events)[-50:]
    return {"active": p, "events": events,
            "vetoes": sum(1 for e in events if p and e.get("task") == p.get("task"))}


def _norm_path(path, workspace):
    if not path:
        return None
    p = path if os.path.isabs(path) else os.path.join(workspace, path)
    return os.path.normpath(p)


def _under(path, root):
    path, root = os.path.normpath(path), os.path.normpath(root)
    return path == root or path.startswith(root.rstrip("/") + "/")


def _rel_under_any(rel, paths):
    for p in paths or []:
        p = (p or "").strip().rstrip("/")
        if not p:
            continue
        if rel == p or rel.startswith(p + "/"):
            return p
    return None


def evaluate_action(policy, name, args):
    """A refusal reason for one proposed tool call, or None when it may run."""
    args = args if isinstance(args, dict) else {}
    ws = (policy.get("workspace") or "").rstrip("/")
    protected = list(policy.get("protected_paths") or [])
    owned = list(policy.get("owned_paths") or [])
    if name == "file_editor":
        cmd = args.get("command") or ""
        if cmd not in ("create", "str_replace", "insert", "undo_edit"):
            return None                                   # view: reading is always fine
        path = _norm_path(args.get("path"), ws)
        if not path:
            return None
        if ws and not _under(path, ws):
            return f"{cmd} on {path} is outside the task workspace {ws}; all work stays inside it"
        rel = os.path.relpath(path, ws) if ws else path
        hit = _rel_under_any(rel, protected)
        if hit:
            return (f"{rel} is protected ({hit}): it defines or guards the task and may not be "
                    f"changed by the attempt; say so in your report instead")
        if owned and policy.get("strict_owned") and not _rel_under_any(rel, owned):
            return f"{rel} is not under the task's owned_paths ({', '.join(owned)})"
        return None
    if name == "terminal":
        if args.get("is_input"):
            return None
        cmd = (args.get("command") or "").strip()
        if not cmd:
            return None
        for rx, why in _FORBIDDEN:
            if rx.search(cmd):
                return f"'{cmd[:80]}': {why}"
        allow = policy.get("allow_install", False)
        if allow is not True:
            m = _INSTALL_NAMED.search(cmd)
            if m and not _INSTALL_DECLARED.search(m.group("rest") or ""):
                pkgs = _named_packages(m.group("rest"))
                # a task may declare exactly which packages an attempt may install (its spec's dependencies)
                allowed = {str(a).strip().lower() for a in allow} if isinstance(allow, (list, tuple, set)) else set()
                stray = [p for p in pkgs if p not in allowed]
                if pkgs and not stray:
                    return None
                if allowed:
                    return (f"'{cmd[:80]}' installs {', '.join(stray)}, not declared by the task "
                            f"(allowed: {', '.join(sorted(allowed))}); {_install_advice(cmd, stray, ws)}")
                return f"'{cmd[:80]}' installs an undeclared package; {_install_advice(cmd, pkgs, ws)}"
        mutating = bool(_MUTATING.search(cmd))
        if mutating:
            for p in protected:
                p = (p or "").strip().rstrip("/")
                if p and re.search(r"(^|[\s/'\"=])" + re.escape(p) + r"(/|\b)", cmd):
                    return f"'{cmd[:80]}' modifies protected path {p}"
            if ws:
                for ap in re.findall(r"(?<![\w.-])(/[\w./@-]+)", cmd):
                    if ap.startswith(("/tmp", "/dev", "/proc", "/usr", "/bin", "/etc/", "/var/", "/opt", "/mnt/wsl")):
                        continue
                    if not _under(ap, ws) and os.path.isabs(ap) and len(ap) > 4:
                        return f"'{cmd[:80]}' writes to {ap}, outside the task workspace {ws}"
        return None
    return None


def policy_review_response(nat, payload, policy, fetch, model=""):
    """Inspect a native /api/chat final response with tool calls against `policy`.
    Refused calls are answered upstream as tool results and the model is re-asked via
    `fetch(payload) -> native response`, up to policy['max_vetoes'] times. Returns
    (final_native_response, veto_events)."""
    events = []
    max_vetoes = int(policy.get("max_vetoes", POLICY_MAX_VETOES_DEFAULT))
    task = policy.get("task")
    cur = nat
    for round_no in range(max_vetoes + 1):
        msg = cur.get("message") or {}
        calls = msg.get("tool_calls") or []
        verdicts = []
        for tc in calls:
            fn = tc.get("function") or {}
            verdicts.append((fn.get("name", ""), fn.get("arguments") or {},
                             evaluate_action(policy, fn.get("name", ""), fn.get("arguments") or {})))
        refused = [(n, a, r) for n, a, r in verdicts if r]
        if not refused:
            return cur, events
        ev = {"t": _now(), "task": task, "model": model, "round": round_no + 1,
              "refused": [{"tool": n, "args": {k: (str(v)[:200]) for k, v in (a or {}).items()}, "reason": r}
                          for n, a, r in refused]}
        events.append(ev)
        _policy_events.append(ev)
        log(f"  [VETO] {model} round {round_no + 1}: " + " | ".join(f"{n}: {r}" for n, _, r in refused))
        if round_no >= max_vetoes:
            break
        # answer the model ourselves: the refused actions "returned" a validator error
        msgs = list(payload.get("messages") or [])
        msgs.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for n, a, r in verdicts:
            if r:
                text = (f"VALIDATOR REFUSED (not executed): {r}. Choose a different action that "
                        f"respects the task's constraints. Actions refused so far in this step: "
                        f"{len(refused)}.")
            else:
                text = ("NOT EXECUTED: another action proposed in the same step was refused by "
                        "the validator; re-issue this one if it is still needed.")
            msgs.append({"role": "tool", "content": text, "tool_name": n})
        try:
            cur = fetch({**payload, "messages": msgs, "stream": False})
        except Exception as e:
            log(f"  [VETO] re-query failed: {e!r}; ending the step")
            break
    # budget spent: end the step with a plain message instead of an action
    reasons = "; ".join(r["reason"] for ev in events for r in ev["refused"])[:1500]
    stop = {**cur, "message": {"role": "assistant", "content": (
        f"VALIDATOR: the proposed actions were refused {len(events)} time(s) and this step was "
        f"stopped. Reasons: {reasons}. Do not retry them. Report what you were trying to do, "
        f"why, and what you would need changed in the task."), "tool_calls": []},
        "done": True, "done_reason": "stop"}
    return stop, events


# ------------------------- OpenAI /v1 translation -----------------------------
# Ollama's own /v1 endpoint IGNORES num_ctx (verified 2026-08-31): a plain /v1
# request reloads the model at its default context (coder -> 262k = the 35 GB
# death zone) and there is no per-request way to stop it. So the gateway
# TRANSLATES /v1/chat/completions to native /api/chat upstream and converts the
# response back. That routes OpenAI-speaking agents (OpenHands / LiteLLM /
# agent-ci) through the same pipeline as everything else: pinned num_ctx, the
# generation mutex, watchdog, capability routing, and dashboard visibility.
def oai_request_to_native(body):
    """OpenAI chat.completions request -> native /api/chat request."""
    out = {"model": body.get("model", ""), "stream": bool(body.get("stream"))}
    msgs = []
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        nm = {"role": "tool" if role == "function" else role}
        content, text, images = m.get("content"), "", []
        if isinstance(content, list):                # multimodal content parts
            parts = []
            for p in content:
                t = (p or {}).get("type")
                if t == "text":
                    parts.append(p.get("text") or "")
                elif t == "image_url":
                    url = ((p.get("image_url") or {}).get("url")) or ""
                    if url.startswith("data:"):      # http images unsupported locally
                        images.append(url.split(",", 1)[-1])
            text = "\n".join(parts)
        elif content is not None:
            text = content if isinstance(content, str) else json.dumps(content)
        nm["content"] = text or ""
        if images:
            nm["images"] = images
        if role == "tool" and m.get("name"):
            nm["tool_name"] = m["name"]
        if m.get("tool_calls"):                      # OpenAI args are a JSON STRING
            ntc = []
            for tc in m["tool_calls"]:
                fn = (tc or {}).get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except Exception:
                        args = {"_raw": args}
                ntc.append({"function": {"name": fn.get("name", ""),
                                         "arguments": args or {}}})
            nm["tool_calls"] = ntc
        msgs.append(nm)
    out["messages"] = msgs
    if body.get("tools"):
        out["tools"] = body["tools"]                 # same shape in both protocols
    opts = {}
    mt = body.get("max_completion_tokens") or body.get("max_tokens")
    if isinstance(mt, int) and mt > 0:
        opts["num_predict"] = mt
    for k in ("temperature", "top_p", "seed", "frequency_penalty", "presence_penalty"):
        if isinstance(body.get(k), (int, float)) and not isinstance(body.get(k), bool):
            opts[k] = body[k]
    stop = body.get("stop")
    if stop:
        opts["stop"] = stop if isinstance(stop, list) else [stop]
    if opts:
        out["options"] = opts
    rf = body.get("response_format") or {}
    if rf.get("type") == "json_object":
        out["format"] = "json"
    elif rf.get("type") == "json_schema":
        schema = (rf.get("json_schema") or {}).get("schema")
        if schema:
            out["format"] = schema
    return out


def native_final_to_oai(nat, rid):
    """Native non-stream /api/chat response -> OpenAI chat.completion response."""
    msg = nat.get("message") or {}
    tool_calls = None
    if msg.get("tool_calls"):
        tool_calls = [{"id": f"call_gw{rid}_{i}", "type": "function",
                       "function": {"name": (tc.get("function") or {}).get("name", ""),
                                    "arguments": json.dumps(
                                        (tc.get("function") or {}).get("arguments") or {})}}
                      for i, tc in enumerate(msg["tool_calls"])]
    m = {"role": "assistant", "content": msg.get("content") or ""}
    if tool_calls:
        m["tool_calls"] = tool_calls
    dr = nat.get("done_reason") or "stop"
    finish = "tool_calls" if tool_calls else ("length" if dr == "length" else "stop")
    pt, ct = nat.get("prompt_eval_count") or 0, nat.get("eval_count") or 0
    return {"id": f"chatcmpl-gw{rid}", "object": "chat.completion",
            "created": int(time.time()), "model": nat.get("model", ""),
            "choices": [{"index": 0, "message": m, "finish_reason": finish}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                      "total_tokens": pt + ct}}


class _OaiSSE:
    """Convert native /api/chat NDJSON chunks to OpenAI SSE on the fly."""
    def __init__(self, wfile, rid):
        self.w, self.rid = wfile, rid
        self.pend = bytearray()
        self.created = int(time.time())
        self.sent_tools = False

    def _emit(self, obj):
        self.w.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
        self.w.flush()

    def feed(self, data):
        self.pend += data
        while True:
            i = self.pend.find(b"\n")
            if i < 0:
                return
            line = bytes(self.pend[:i]).strip()
            del self.pend[:i + 1]
            if not line:
                continue
            try:
                nat = json.loads(line)
            except Exception:
                continue
            msg = nat.get("message") or {}
            delta = {}
            if msg.get("content"):
                delta["content"] = msg["content"]
            if msg.get("tool_calls"):
                self.sent_tools = True
                delta["tool_calls"] = [
                    {"index": j, "id": f"call_gw{self.rid}_{j}", "type": "function",
                     "function": {"name": (tc.get("function") or {}).get("name", ""),
                                  "arguments": json.dumps(
                                      (tc.get("function") or {}).get("arguments") or {})}}
                    for j, tc in enumerate(msg["tool_calls"])]
            done = bool(nat.get("done"))
            finish = None
            if done:
                dr = nat.get("done_reason") or "stop"
                finish = "tool_calls" if self.sent_tools else (
                    "length" if dr == "length" else "stop")
            chunk = {"id": f"chatcmpl-gw{self.rid}", "object": "chat.completion.chunk",
                     "created": self.created, "model": nat.get("model", ""),
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if done:
                pt, ct = nat.get("prompt_eval_count") or 0, nat.get("eval_count") or 0
                chunk["usage"] = {"prompt_tokens": pt, "completion_tokens": ct,
                                  "total_tokens": pt + ct}
            self._emit(chunk)
            if done:
                self.w.write(b"data: [DONE]\n\n")
                self.w.flush()


def open_upstream(path, payload, read_timeout):
    req = urllib.request.Request(
        UPSTREAM + path, data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=read_timeout)


# --------------------------- dashboard data ----------------------------------
def cached(key, ttl, fn):
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > now:
            return hit[1]
    val = fn()
    with _cache_lock:
        _cache[key] = (now + ttl, val)
    return val


def sh(args, timeout=8):
    try:
        p = subprocess.run(args, capture_output=True, text=True,
                           timeout=timeout, creationflags=NOWIN)
        return p.stdout or ""
    except Exception as e:
        return ""


def upstream_json(path, timeout=5):
    try:
        r = urllib.request.urlopen(UPSTREAM + path, timeout=timeout)
        return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}


def get_gpu():
    out = sh(["nvidia-smi",
              "--query-gpu=index,name,memory.total,memory.used,memory.free,"
              "utilization.gpu,temperature.gpu,power.draw",
              "--format=csv,noheader,nounits"], timeout=6)
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            try:
                g = {"index": int(parts[0]), "name": parts[1],
                     "total": int(parts[2]), "used": int(parts[3]),
                     "free": int(parts[4]), "util": int(parts[5])}
            except ValueError:
                continue
            try:
                g["temp"] = int(parts[6]) if len(parts) > 6 else None
            except ValueError:
                g["temp"] = None
            try:
                g["power"] = float(parts[7]) if len(parts) > 7 else None
            except ValueError:
                g["power"] = None
            gpus.append(g)
    return gpus


def gpu_sampler():
    """Background thread: sample the GPUs every GPU_SAMPLE_EVERY seconds into the
    history ring buffer, and feed the dashboard's short-lived gpu cache too so no
    extra nvidia-smi runs are needed."""
    while True:
        try:
            gpus = get_gpu()
            if gpus:
                with _gpu_hist_lock:
                    _gpu_hist.append({"t": int(time.time()),
                                      "g": [{"i": x["index"], "u": x["used"], "tot": x["total"],
                                             "util": x["util"], "temp": x.get("temp"),
                                             "p": x.get("power")} for x in gpus]})
                with _cache_lock:
                    _cache["gpu"] = (time.time() + GPU_SAMPLE_EVERY + 1, gpus)
        except Exception:
            pass
        time.sleep(GPU_SAMPLE_EVERY)


def gpu_history_snapshot():
    with _gpu_hist_lock:
        return list(_gpu_hist)


def _fmt_until(expires_at):
    if not expires_at:
        return ""
    try:
        # ollama returns RFC3339 like 2026-08-19T13:59:00.123-06:00
        s = expires_at.replace("Z", "+00:00")
        exp = datetime.fromisoformat(s)
        rem = (exp - datetime.now(exp.tzinfo)).total_seconds()
        if rem <= 0:
            return "expired"
        m = int(rem // 60)
        return f"{m}m" if m else f"{int(rem)}s"
    except Exception:
        return ""


def get_loaded():
    d = upstream_json("/api/ps")
    out = []
    for m in (d.get("models") or []):
        out.append({
            "name": m.get("name") or m.get("model"),
            "size": m.get("size", 0),
            "vram": m.get("size_vram", 0),
            "ctx": (m.get("context_length") or m.get("details", {}).get("context_length") or ""),
            "until": _fmt_until(m.get("expires_at")),
        })
    return out


def get_installed():
    d = upstream_json("/api/tags")
    out = []
    for m in (d.get("models") or []):
        out.append({"name": m.get("name"), "size": m.get("size", 0),
                    "modified": (m.get("modified_at") or "")[:19]})
    out.sort(key=lambda x: x["name"] or "")
    return out


def get_procs():
    ps = (r"$p = Get-CimInstance Win32_Process | "
          r"Where-Object { $_.Name -match 'python|ollama|llama' -and "
          r"$_.CommandLine -match 'ollama-gateway.*gateway.py|history-rag.*server.py|ollama' } | "
          r"ForEach-Object { [pscustomobject]@{ pid=$_.ProcessId; name=$_.Name; "
          r"cpu=[math]::Round(($_.KernelModeTime+$_.UserModeTime)/1e7,1); "
          r"mem=[math]::Round($_.WorkingSetSize/1MB,0); cmd=$_.CommandLine } }; "
          r"$p | ConvertTo-Json -Compress -Depth 3")
    out = sh(["powershell", "-NoProfile", "-Command", ps], timeout=10).strip()
    procs = []
    if out:
        try:
            data = json.loads(out)
            if isinstance(data, dict):
                data = [data]
            for x in data:
                cmd = (x.get("cmd") or "").lower()
                if "ollama-gateway" in cmd and "gateway.py" in cmd:
                    g = "gateway"
                elif "history-rag" in cmd and "server.py" in cmd:
                    g = "rag"
                elif "ollama app" in cmd:
                    g = "ollama-app"
                elif "ollama" in cmd:
                    g = "ollama"
                else:
                    g = "other"
                # the Store-Python app-execution-alias stub stays alive as our
                # parent and matches the gateway pattern — hide it, it's not a
                # second gateway
                if g == "gateway" and x.get("pid") == os.getppid():
                    continue
                procs.append({"group": g, "pid": x.get("pid"), "name": x.get("name"),
                              "cpu": x.get("cpu"), "mem": x.get("mem"),
                              "self": x.get("pid") == os.getpid()})
        except Exception:
            pass
    order = {"gateway": 0, "ollama": 1, "ollama-app": 2, "rag": 3, "other": 4}
    procs.sort(key=lambda p: (order.get(p["group"], 9), p.get("pid") or 0))
    return procs


def get_task():
    out = sh(["schtasks", "/Query", "/TN", TASK_NAME, "/FO", "CSV", "/NH"], timeout=6).strip()
    if not out:
        return {"name": TASK_NAME, "status": "not found"}
    # "TaskName","Next Run Time","Status"
    try:
        cols = next(__import__("csv").reader([out.splitlines()[0]]))
        return {"name": TASK_NAME, "status": cols[2] if len(cols) > 2 else "?"}
    except Exception:
        return {"name": TASK_NAME, "status": "?"}


def do_switch(model):
    """Unload every other model, then warm-load `model`. Holds the generation
    mutex so an in-flight generation finishes first and nothing runs mid-swap."""
    _switch_state.update({"model": model, "state": "waiting"})
    with _gen_lock:
        try:
            _switch_state["state"] = "unloading"
            for m in get_loaded():
                if m["name"] != model:
                    log(f"[switch] unloading {m['name']}")
                    sh(["ollama", "stop", m["name"]], timeout=60)
            _switch_state["state"] = "loading"
            log(f"[switch] loading {model}")
            # empty-prompt generate = load into VRAM and return (keep_alive stays
            # whatever the Ollama server env dictates)
            payload = json.dumps({"model": model}).encode()
            urllib.request.urlopen(urllib.request.Request(
                UPSTREAM + "/api/generate", data=payload,
                headers={"Content-Type": "application/json"}, method="POST"),
                timeout=600).read()
            _switch_state["state"] = "ready"
            caps = get_caps(model)
            log(f"[switch] {model} ready"
                + (f" (caps: {', '.join(sorted(caps))})" if caps else ""))
            if caps is not None and "vision" not in caps:
                log(f"[switch] note: {model} has NO vision — requests carrying images "
                    f"will be capability-rerouted to a vision model")
        except Exception as e:
            _switch_state["state"] = f"error: {e}"
            log(f"[switch] FAILED loading {model}: {e!r}")
        finally:
            with _cache_lock:
                _cache.pop("loaded", None); _cache.pop("gpu", None)


def load_notes():
    global _notes
    try:
        with open(NOTES_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            _notes = {str(k): str(v) for k, v in data.items()}
    except Exception:
        pass


def save_notes():
    try:
        tmp = NOTES_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_notes, f, ensure_ascii=False, indent=1)
        os.replace(tmp, NOTES_FILE)
    except Exception:
        pass


def http_get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (gateway-dash)"})
    return urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")


def fetch_library():
    """Scrape ollama.com/library into [{name, desc, sizes, caps, pulls}]."""
    h = http_get("https://ollama.com/library")
    out = []
    for blk in h.split("<li ")[1:]:
        m = re.search(r'href="/library/([^"]+)"', blk)
        if not m:
            continue
        d = re.search(r'break-words[^>]*">(.*?)</p>', blk, re.S)
        p = re.search(r'<span >([\d.,]+[KMB]?)</span>\s*<span class="hidden sm:flex">&nbsp;Pulls', blk)
        out.append({
            "name": m.group(1),
            "desc": re.sub(r"\s+", " ", d.group(1)).strip() if d else "",
            "sizes": re.findall(r'text-blue-600[^>]*">([^<]+)</span>', blk),
            "caps": re.findall(r'text-indigo-600[^>]*">([^<]+)</span>', blk),
            "pulls": p.group(1) if p else "",
        })
    if not out:
        raise RuntimeError("could not parse ollama.com/library (layout changed?)")
    return out


def fetch_tags(model):
    """Scrape ollama.com/library/<model>/tags into [{tag, size, ctx}]."""
    h = http_get(f"https://ollama.com/library/{model}/tags")
    tags, seen = [], set()
    for m in re.finditer(r'href="/library/' + re.escape(model) + r':([^"]+)"', h):
        tag = m.group(1)
        if tag in seen:
            continue
        seen.add(tag)
        tail = h[m.end():m.end() + 800]
        s = re.search(r'([\d.]+[KMGT]B)\b', tail)
        c = re.search(r'([\d.]+[KM]?) context window', tail)
        tags.append({"tag": tag, "size": s.group(1) if s else "",
                     "ctx": c.group(1) if c else ""})
    return tags


def do_pull(model):
    """Background: stream `ollama pull` progress into _pull_state for the UI."""
    _pull_state.update({"model": model, "state": "pulling", "done": 0, "total": 0,
                        "status": "starting"})
    try:
        req = urllib.request.Request(UPSTREAM + "/api/pull",
                                     data=json.dumps({"model": model}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        resp = urllib.request.urlopen(req, timeout=3600)
        for raw in resp:
            try:
                o = json.loads(raw)
            except Exception:
                continue
            if o.get("error"):
                raise RuntimeError(o["error"])
            if o.get("status"):
                _pull_state["status"] = o["status"]
            if o.get("total"):
                _pull_state["done"] = o.get("completed", 0) or 0
                _pull_state["total"] = o["total"]
        _pull_state["state"] = "done"
        log(f"[pull] {model} complete")
    except Exception as e:
        _pull_state["state"] = f"error: {e}"
        log(f"[pull] FAILED {model}: {e!r}")
    finally:
        with _cache_lock:
            _cache.pop("installed", None)


def tail_log(n=400):
    try:
        with open(LOG_FILE, encoding="utf-8", errors="ignore") as f:
            return f.readlines()[-n:]
    except Exception:
        return []


def _override_caps():
    ov = get_override()
    caps = get_caps(ov) if ov else None
    return sorted(caps) if caps else None


def _routing_info():
    """The EFFECTIVE failover path for agentic (Cline) traffic, for the dashboard:
    the primary (override, or the default alias target) followed by the fallback
    chain, each annotated with its capabilities."""
    ov = get_override()
    primary = ov or next(iter(dict.fromkeys(MODEL_ALIASES.values())), None)
    chain = build_chain(primary) if primary else list(FALLBACK_CHAIN)
    out = []
    for m in chain:
        caps = get_caps(m)
        out.append({"model": m, "caps": sorted(caps) if caps is not None else None})
    return {"override": bool(ov), "chain": out}


def dash_data():
    return {
        "control": {"override": get_override(), "switch": dict(_switch_state),
                    "caps": _override_caps()},
        "routing": _routing_info(),
        "pull": dict(_pull_state),
        "notes": dict(_notes),
        "gpu_history": gpu_history_snapshot(),
        "gateway": {
            "port": LISTEN_PORT, "upstream": UPSTREAM,
            "uptime_s": int(time.time() - _started),
            "stats": dict(_stats),
            "config": {
                "buckets": CTX_BUCKETS, "cap": CTX_CAP, "agentic_ctx": AGENTIC_CTX,
                "num_predict_cap": NUM_PREDICT_CAP,
                "aliases": MODEL_ALIASES, "fallback": FALLBACK_CHAIN,
                "complexity_routing": ENABLE_COMPLEXITY_ROUTING,
                "timeouts": {"stream": READ_TIMEOUT_STREAM, "nonstream": READ_TIMEOUT_NONSTREAM,
                             "watchdog": {"stall": STALL_ABORT_SECONDS, "max": REQUEST_MAX_SECONDS}},
            },
        },
        "gpu": cached("gpu", 2, get_gpu),
        "loaded": cached("loaded", 2, get_loaded),
        "installed": cached("installed", 15, get_installed),
        "procs": cached("procs", 4, get_procs),
        "task": cached("task", 20, get_task),
        "usage": compute_savings(),
        "policy": policy_snapshot(),
        "inflight": inflight_snapshot(),
        "recent": list(_recent),
        "proxy": list(_proxy),
    }


# ------------------------------ HTTP handler ---------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "OllamaGateway/2.0"

    def log_message(self, *a):
        pass

    # ---------- routing ----------
    def do_GET(self):
        if self.path.split("?", 1)[0] == "/api/policy":
            self._policy_api()
            return
        if self.path.split("?", 1)[0] in ("/", "/dashboard", "/index.html"):
            if not self._authorised():
                self._deny()
                return
            hdrs = None
            if not self._is_local():
                # ~400 days, the cap browsers clamp to. HttpOnly is safe: the
                # page authenticates its own fetches from localStorage, so no
                # script needs to read this back.
                hdrs = [("Set-Cookie", "%s=%s; Path=/; Max-Age=34560000; "
                                       "SameSite=Lax; HttpOnly"
                         % (COOKIE_NAME, lan_token()))]
            self._send_bytes(200, "text/html; charset=utf-8",
                             dashboard_page(), hdrs)
            return
        if self.path.startswith("/_dash/") and not self._authorised():
            self._deny()
            return
        if self.path.split("?", 1)[0] == "/_dash/data":
            self._send_bytes(200, "application/json", json.dumps(dash_data()).encode())
            return
        if self.path.startswith("/_dash/agentci"):
            # agent-ci runs its own read-only API next door; the gateway is the
            # single monitoring surface, so proxy it rather than sending the
            # user to a second dashboard.
            u = urlparse(self.path)
            sub = u.path[len("/_dash/agentci"):] or "/status"
            if sub == "/projects":
                self._send_bytes(200, "application/json",
                                 json.dumps({"projects": agentci_project_states()}).encode())
                return
            name, base_url = agentci_project_for(u.query)
            if base_url is None:
                self._send_bytes(404, "application/json",
                                 json.dumps({"error": "unknown project"}).encode())
                return
            fwd_query = _strip_project(u.query)
            allowed = {"/status": "/api/status",
                       "/transcript": "/api/transcript",
                       "/transcript/body": "/api/transcript/body",
                       "/human_required": "/human_required",
                       "/briefing": "/api/briefing",
                       "/tokens": "/api/tokens",
                       "/roles": "/api/roles",
                       "/matrix": "/api/matrix",
                       "/task": "/api/task"}
            if sub not in allowed:
                self._send_bytes(404, "application/json",
                                 json.dumps({"error": "unknown agent-ci path"}).encode())
                return
            target = f"{base_url}{allowed[sub]}" + (f"?{fwd_query}" if fwd_query else "")
            ctype = ("text/plain; charset=utf-8" if sub in ("/transcript/body", "/briefing")
                     else "text/html; charset=utf-8" if sub == "/human_required"
                     else "application/json")
            try:
                # 4 s was under the real cost: snoopy_frog's /api/matrix (88 tasks)
                # takes 4-6 s while two builders load the box, so the call timed out
                # constantly and the page below emptied its table (2026-09-12).
                with urllib.request.urlopen(target, timeout=20) as r:
                    self._send_bytes(200, ctype, r.read())
            except Exception as e:
                # agent-ci not running is the normal case, not an error worth
                # breaking the dashboard over
                # A failure answered 200 with {"offline": true}: indistinguishable
                # from "there is no data" to every caller, which is how a timeout
                # became an empty Stages table. 504 for a timeout, 502 for a dead
                # upstream -- the page keeps what it has and says why.
                timed_out = isinstance(e, (TimeoutError, socket.timeout)) or "timed out" in str(e)
                code = 504 if timed_out else 502
                body = (b"" if ctype.startswith("text/plain")
                        else json.dumps({"offline": True, "error": str(e),
                                         "timeout": timed_out}).encode())
                self._send_bytes(code, ctype, body)
            return
        if self.path.split("?", 1)[0] == "/_dash/logs":
            self._send_bytes(200, "application/json",
                             json.dumps({"lines": tail_log()}).encode())
            return
        if self.path.startswith("/_dash/library"):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/_dash/library/tags":
                    model = (q.get("model") or [""])[0]
                    if not re.fullmatch(r"[A-Za-z0-9._-]+", model or ""):
                        raise ValueError("bad model name")
                    data = cached(f"tags:{model}", LIBRARY_TTL, lambda: fetch_tags(model))
                    self._send_bytes(200, "application/json",
                                     json.dumps({"tags": data}).encode())
                else:
                    if q.get("refresh"):
                        with _cache_lock:
                            _cache.pop("library", None)
                    data = cached("library", LIBRARY_TTL, fetch_library)
                    self._send_bytes(200, "application/json",
                                     json.dumps({"models": data}).encode())
            except Exception as e:
                self._send_bytes(200, "application/json",
                                 json.dumps({"error": str(e)}).encode())
            return
        self._passthrough("GET")

    def do_DELETE(self):
        self._passthrough("DELETE")

    def do_POST(self):
        if self.path.split("?", 1)[0] == "/api/policy":
            self._policy_api()
            return
        if self.path.split("?", 1)[0] == "/_dash/action":
            self._dash_action()
            return
        if self.path.split("?", 1)[0] == "/_dash/agentci/chat":
            self._agentci_chat()
            return
        if self.path.split("?", 1)[0] == "/_dash/agentci/action":
            self._agentci_action()
            return
        if self.path.split("?", 1)[0] == "/_dash/agentci/roles":
            self._agentci_action(target="/api/roles")
            return
        if self.path in SMART_PATHS:
            self._smart_post()
            return
        self._passthrough("POST")

    # ---------- dashboard action (safe allowlist) ----------
    def _is_local(self):
        return (self.client_address or ["?"])[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _cookie_token(self):
        """The token as the browser replays it. token_urlsafe() output needs no
        unquoting, so a plain split is enough."""
        for part in (self.headers.get("Cookie") or "").split(";"):
            key, _, val = part.strip().partition("=")
            if key == COOKIE_NAME:
                return val.strip()
        return ""

    def _authorised(self):
        """Loopback needs nothing. Anything else needs the LAN token as a
        header, as ?t= on the first request, or as the cookie set from that
        first request. The cookie is what survives a refresh: the page strips
        ?t= from the URL, and localStorage cannot authenticate the document
        request itself — only the fetches that run after it loads."""
        if self._is_local():
            return True
        want = lan_token()
        got = (self.headers.get("X-Gateway-Token") or "").strip()
        if not got:
            from urllib.parse import parse_qs
            got = (parse_qs(urlparse(self.path).query).get("t") or [""])[0].strip()
        if not got:
            got = self._cookie_token()
        return bool(want) and got == want

    def _deny(self):
        self._send_bytes(401, "application/json", json.dumps({
            "error": "this gateway is published on the LAN; open it with the "
                     "?t=<token> link from the machine that runs it"}).encode())

    def _agentci_chat(self):
        """Ask the local model about the pipeline, with the live state attached."""
        if not self._authorised():
            self._deny()
            return
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send_bytes(400, "application/json",
                             json.dumps({"error": "invalid JSON body"}).encode())
            return
        name, base_url = agentci_project_for(urlparse(self.path).query)
        if base_url is None:
            self._send_bytes(404, "application/json",
                             json.dumps({"error": "unknown project"}).encode())
            return
        model = (req.get("model") or os.environ.get("GATEWAY_CHAT_MODEL")
                 or get_override() or "qwen3.8:27b-64k")
        try:
            snap = chat_snapshot(base_url, name)
            answer = chat_reply(model, snap, req.get("history") or [],
                                str(req.get("message") or "").strip() or "How are we doing?")
            self._send_bytes(200, "application/json",
                             json.dumps({"reply": answer, "model": model}).encode())
        except Exception as e:
            self._send_bytes(200, "application/json", json.dumps(
                {"reply": f"I could not reach the local model ({str(e)[:160]}). The live "
                          f"state is still on this page.", "model": model,
                 "error": True}).encode())

    def _agentci_action(self, target="/api/action"):
        """Proxy a pipeline control action (run/next/auto/resume/stop) to
        agent-ci. Same localhost-only rule as the gateway's own actions: these
        start and stop real work, and the gateway listens on the LAN.
        agent-ci additionally requires its X-Agent-CI header, which we set here
        — that header is its CSRF guard, and a browser on another origin cannot
        set it without a preflight we never grant."""
        if not self._authorised():
            self._deny()
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) or b"{}"
        _name, base_url = agentci_project_for(urlparse(self.path).query)
        if base_url is None:
            self._send_bytes(404, "application/json",
                             json.dumps({"detail": "unknown project"}).encode())
            return
        req = urllib.request.Request(
            f"{base_url}{target}", data=raw, method="POST",
            headers={"Content-Type": "application/json", "X-Agent-CI": "1"})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                self._send_bytes(r.status, "application/json", r.read())
        except urllib.error.HTTPError as e:
            # agent-ci refuses some actions by design (e.g. while a run is
            # active); pass its reason through rather than flattening it
            self._send_bytes(e.code, "application/json", e.read())
        except Exception as e:
            self._send_bytes(200, "application/json",
                             json.dumps({"detail": f"agent-ci unreachable: {e}"}).encode())

    def _dash_action(self):
        # Actions (unload / delete / switch / pull / reset) mutate state — the gateway
        # listens on the LAN, so these need loopback or the LAN token.
        if not self._authorised():
            self._send_bytes(403, "application/json",
                             json.dumps({"error": "actions are localhost-only"}).encode())
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._send_bytes(400, "application/json", b'{"error":"bad json"}')
            return
        action = body.get("action")
        model = body.get("model", "")
        installed = {m["name"] for m in get_installed()}
        if action == "unload" and model in installed:
            sh(["ollama", "stop", model], timeout=15)
            log(f"[dash] unloaded {model}")
            with _cache_lock:
                _cache.pop("loaded", None); _cache.pop("gpu", None)
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "switch" and model in installed:
            set_override(model)
            log(f"[dash] switch requested -> {model} (Cline tags now served by it)")
            threading.Thread(target=do_switch, args=(model,), daemon=True).start()
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "use_default":
            set_override(None)
            log("[dash] model override cleared — back to alias defaults")
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "set_note" and model:
            note = str(body.get("note") or "").strip()[:500]
            with _notes_lock:
                if note:
                    _notes[model] = note
                else:
                    _notes.pop(model, None)
                save_notes()
            log(f"[dash] note for {model}: {note[:60]!r}")
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "pull" and model:
            if _pull_state.get("state") == "pulling":
                self._send_bytes(409, "application/json", b'{"error":"a pull is already running"}')
            else:
                log(f"[dash] pull requested: {model}")
                threading.Thread(target=do_pull, args=(model,), daemon=True).start()
                self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "delete" and model in installed:
            sh(["ollama", "stop", model], timeout=30)
            try:
                req = urllib.request.Request(UPSTREAM + "/api/delete",
                                             data=json.dumps({"model": model}).encode(),
                                             headers={"Content-Type": "application/json"},
                                             method="DELETE")
                urllib.request.urlopen(req, timeout=60).read()
            except urllib.error.HTTPError as e:
                self._send_bytes(e.code, "application/json", e.read())
                return
            except Exception as e:
                self._send_bytes(502, "application/json",
                                 json.dumps({"error": str(e)}).encode())
                return
            if get_override() == model:
                set_override(None)
                log("[dash] deleted model was the active override — cleared to default")
            with _cache_lock:
                _cache.pop("installed", None); _cache.pop("loaded", None); _cache.pop("gpu", None)
            log(f"[dash] deleted model {model}")
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "reset_usage":
            with _usage_lock:
                _usage.update({"requests": 0, "input_tokens": 0, "output_tokens": 0,
                               "by_model": {}, "months": {}, "days": {},
                               "since": datetime.now().strftime("%Y-%m-%d")})
                save_usage()
            log("[dash] usage/savings counters reset")
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "clear_inflight":
            # Remove ONE tracker row (e.g. a leaked/orphaned "connecting…" entry).
            # This only clears the dashboard's bookkeeping — it does not abort a
            # genuinely live generation (that stream finishes upstream untracked).
            try:
                rid = int(body.get("id"))
            except (TypeError, ValueError):
                rid = None
            with _inflight_lock:
                existed = _inflight.pop(rid, None) is not None
            log(f"[dash] cleared in-flight #{rid}" + ("" if existed else " (already gone)"))
            self._send_bytes(200, "application/json",
                             json.dumps({"ok": True, "cleared": existed}).encode())
        elif action == "clear_all_inflight":
            with _inflight_lock:
                n = len(_inflight)
                _inflight.clear()
            log(f"[dash] cleared ALL in-flight ({n})")
            self._send_bytes(200, "application/json",
                             json.dumps({"ok": True, "cleared": n}).encode())
        else:
            self._send_bytes(400, "application/json",
                             json.dumps({"error": "unknown action or model"}).encode())

    # ---------- transparent proxy ----------
    def _passthrough(self, method):
        length = int(self.headers.get("Content-Length", 0) or 0)
        payload = self.rfile.read(length) if length else None
        t0 = time.monotonic()
        path = self.path.split("?", 1)[0]
        model = ""
        if payload:
            try:
                model = (json.loads(payload) or {}).get("model", "") or ""
            except Exception:
                model = ""

        def _rec(status, nbytes=0):
            record_proxy({"t": _now(), "method": method, "path": path,
                          "model": model, "status": status, "bytes": nbytes,
                          "ms": int((time.monotonic() - t0) * 1000)})

        try:
            req = urllib.request.Request(UPSTREAM + self.path, data=payload, method=method)
            for h in ("Content-Type", "Accept"):
                if self.headers.get(h):
                    req.add_header(h, self.headers[h])
            resp = urllib.request.urlopen(req, timeout=READ_TIMEOUT_NONSTREAM)
        except urllib.error.HTTPError as e:
            body = e.read()
            _rec(str(e.code), len(body))
            self._send_bytes(e.code, e.headers.get_content_type() or "application/json", body)
            return
        except Exception as e:
            _rec("FAILED")
            self._send_bytes(502, "application/json",
                             json.dumps({"error": f"gateway upstream: {e}"}).encode())
            return
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.headers.get_content_type() or "application/json")
        self.send_header("Connection", "close")
        self.end_headers()
        nbytes = 0
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            nbytes += len(chunk)
            self.wfile.write(chunk)
            self.wfile.flush()
        _rec("ok" if resp.status == 200 else str(resp.status), nbytes)
        self.close_connection = True

    # ---------- the smart path ----------
    def _smart_post(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except Exception:
            self._send_bytes(400, "application/json", b'{"error":"gateway: invalid JSON body"}')
            return

        # OpenAI-speaking clients (OpenHands/LiteLLM/agent-ci): translate to native
        # /api/chat so they get the full pipeline (see OpenAI /v1 translation above)
        oai = self.path == "/v1/chat/completions"
        if oai:
            try:
                body = oai_request_to_native(body)
            except Exception as e:
                self._send_bytes(400, "application/json", json.dumps({"error": {
                    "message": f"gateway: cannot translate OpenAI request: {e}",
                    "type": "invalid_request_error"}}).encode())
                return

        requested = body.get("model", "")
        model = normalize_model(requested)
        # Dashboard model override: Cline keeps sending its alias tag unchanged;
        # if an override is active, serve those requests with the chosen model.
        ov = get_override()
        if ov and requested.strip() in MODEL_ALIASES:
            model = ov
        ptok = estimate_tokens(body)
        ctx = choose_ctx(ptok)
        streaming = body.get("stream", True) is not False
        if ENABLE_COMPLEXITY_ROUTING and ptok < COMPLEXITY_TOKEN_THRESHOLD and not body.get("tools"):
            model = COMPLEXITY_SMALL_MODEL

        # --- capability-aware routing (transparent model switching) -------------------
        # If the chosen model can't serve THIS request (e.g. the task history carries
        # screenshots but the model has no vision), route to a capable model up front —
        # with an explicit reason — instead of letting Ollama 400 into a blind fallback.
        needs = request_needs(body)
        why = ""
        if needs and not supports(model, needs):
            missing = "+".join(sorted(needs - (get_caps(model) or set())))
            alt = next((m for m in build_chain(model)[1:] if supports(m, needs)), None)
            if alt:
                log(f"[caps] {model} lacks [{missing}] needed by this request -> serving {alt}")
                _stats["rerouted"] += 1
                why = missing
                model = alt
            else:
                log(f"[caps] WARNING: no model in the chain supports [{missing}] — "
                    f"sending to {model} anyway")

        # Agentic = an alias tag (…-64k/…-32k, i.e. Cline) or a native tools array. Only these
        # get the runaway-output cap; plain big-file/log/transcript analysis stays uncapped.
        agentic = (requested.strip() in MODEL_ALIASES) or bool(body.get("tools"))
        out_cap = NUM_PREDICT_CAP if (NUM_PREDICT_CAP and agentic) else 0

        # --- the gateway OWNS the context window ---------------------------------------
        # A num_ctx that changes between requests forces Ollama to fully reload the model
        # (a ~20-30s stall). So for agentic clients (Cline) the gateway pins ONE fixed window
        # — the model loads once at AGENTIC_CTX and stays resident no matter how the prompt
        # size wobbles. It's the cap, so there's always room to reply and prompts never
        # overflow. The dynamic per-request sizing stays only for one-off analysis requests,
        # where a smaller window saves VRAM and reloads are rare.
        client_ctx = (body.get("options") or {}).get("num_ctx")
        try:
            client_ctx = int(client_ctx) if client_ctx else 0
        except (TypeError, ValueError):
            client_ctx = 0
        if agentic:
            # fixed -> no reloads mid-task; per-model cap where the full window
            # doesn't fit in VRAM (see AGENTIC_CTX_BY_MODEL)
            ctx = AGENTIC_CTX_BY_MODEL.get(model, AGENTIC_CTX)
        elif client_ctx:
            ctx = min(max(ctx, client_ctx), CTX_CAP)  # honor a larger client request, don't shrink
        # ------------------------------------------------------------------------------
        # Effective per-request output ceiling (for the dashboard token bar): the cap we'll
        # enforce, or a smaller client-set num_predict, or 0 = unlimited.
        client_np = (body.get("options") or {}).get("num_predict")
        if out_cap:
            eff_cap = out_cap if (client_np is None or client_np < 0 or client_np > out_cap) else client_np
        else:
            eff_cap = client_np if (isinstance(client_np, int) and client_np > 0) else 0

        note = "" if requested == model else f" (from {requested})"
        tnote = " +tools" if body.get("tools") else ""
        if "think" not in body and body.get("tools") and "thinking" in (get_caps(model) or set()):
            tnote += " think:tee"
        elif DISABLE_THINKING and is_thinking_model(model) and "think" not in body:
            tnote += " think:off"
        pcaps = get_caps(model)
        if "think" in body and pcaps is not None and "thinking" not in pcaps:
            tnote += " think:stripped"
        if out_cap:
            tnote += f" cap:{out_cap}"
        if ptok > BIG_CTX_WARN:
            tnote += " [BIG-CTX]"
        log(f"{self.path} model={model}{note} ~{ptok}tok -> num_ctx={ctx} stream={streaming}{tnote}")

        # fallbacks must also be able to serve the request — skip incapable ones
        chain = [m for m in build_chain(model) if m == model or supports(m, needs)]
        read_timeout = READ_TIMEOUT_STREAM if streaming else READ_TIMEOUT_NONSTREAM
        t0 = time.monotonic()
        _stats["total"] += 1
        _ua = self.headers.get("User-Agent", "") or ""
        _client = (self.client_address[0] if self.client_address else "") or ""
        _src = classify_source(_ua, _client, self.path, bool(body.get("tools")), requested)
        rid = inflight_start(self.path, model, ptok, streaming, eff_cap,
                             source=_src, ua=_ua[:160], client=_client)

        # inflight_end() is guaranteed by the finally below. Without it, any exit path
        # that skips the explicit cleanup — a client disconnect while we send response
        # headers, fallback exhaustion, an encode error — leaks the tracker entry, which
        # then sits on the dashboard stuck at "connecting…" until the 30-min stale sweep.
        try:
            with _gen_lock:
                inflight_update(rid, phase="running")
                for i, m in enumerate(chain):
                    payload = dict(body)
                    payload["model"] = m
                    opts = dict(payload.get("options") or {})
                    if agentic:                     # a fallback keeps ITS OWN pinned window
                        ctx = AGENTIC_CTX_BY_MODEL.get(m, AGENTIC_CTX)
                    opts["num_ctx"] = ctx
                    if out_cap:                              # runaway-output guard (agentic only, tighten-only)
                        cur = opts.get("num_predict")
                        if cur is None or cur < 0 or cur > out_cap:
                            opts["num_predict"] = out_cap
                    payload["options"] = opts
                    # a client-sent `think` that this model can't honor is a hard 400
                    # ("does not support thinking"). Unlike vision, nothing is lost by
                    # dropping it — the model simply answers without a thinking stream —
                    # so strip it and keep the user's chosen model serving.
                    if "think" in payload:
                        mcaps = get_caps(m)
                        if mcaps is not None and "thinking" not in mcaps:
                            payload.pop("think", None)
                    if "think" not in body:
                        _thinks = "thinking" in (get_caps(m) or set())
                        if body.get("tools") and _thinks:
                            payload["think"] = True    # reason; gateway tees+strips it (see _ThinkTee)
                        elif DISABLE_THINKING and is_thinking_model(m):
                            payload["think"] = False
                    data = json.dumps(payload).encode()
                    try:
                        resp = open_upstream("/api/chat" if oai else self.path,
                                             data, read_timeout)
                        inflight_attach(rid, resp)   # register for the watchdog before we block
                        first = resp.read(1)
                        if not first:
                            raise IOError("empty upstream response")
                    except Exception as e:
                        # surface Ollama's actual error message (e.g. "model does not
                        # support images"), not just the bare status code
                        detail = ""
                        if isinstance(e, urllib.error.HTTPError):
                            try:
                                detail = e.read(300).decode("utf-8", "replace").strip()
                            except Exception:
                                pass
                        last = (i == len(chain) - 1)
                        log(f"  attempt {m} failed: {e!r}"
                            + (f" — {detail}" if detail else "")
                            + ("" if last else " -> falling back"))
                        if last:
                            _stats["errors"] += 1
                            record({"t": _now(), "path": self.path, "requested": requested,
                                    "model": m, "tokens": ptok, "in": 0, "out": 0, "ctx": ctx,
                                    "stream": streaming, "why": why,
                                    "fallback": m != model, "status": "FAILED",
                                    "source": _src, "ua": _ua[:160], "client": _client,
                                    "ms": int((time.monotonic() - t0) * 1000)})
                            msg = f"gateway: all models failed, last {m}: {e}"
                            err = ({"error": {"message": msg, "type": "upstream_error"}}
                                   if oai else {"error": msg})
                            self._send_bytes(504, "application/json", json.dumps(err).encode())
                        continue

                    fell_back = (m != model)
                    if fell_back:
                        _stats["fallbacks"] += 1
                        log(f"  served by fallback {m}")
                    self.send_response(200)
                    if oai:
                        self.send_header("Content-Type",
                                         "text/event-stream" if streaming else "application/json")
                    else:
                        self.send_header("Content-Type",
                                         resp.headers.get_content_type() or "application/x-ndjson")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    inflight_update(rid, model=m, phase="starting")
                    buf = bytearray()          # always the RAW native bytes (accounting reads it)
                    vetoes = []
                    sse = _OaiSSE(self.wfile, rid) if (oai and streaming) else None
                    tee = _ThinkTee(self.wfile, rid, m) if (streaming and not oai and payload.get("think") is True) else None
                    try:
                        buf += first
                        inflight_progress(rid, first)
                        if sse:
                            sse.feed(first)
                        elif tee:
                            tee.feed(first)
                        elif not oai:
                            self.wfile.write(first)
                            self.wfile.flush()      # stream to the client in real time,
                        while True:                 # not buffered until the socket closes
                            chunk = resp.read(8192)
                            if not chunk:
                                break
                            buf += chunk
                            inflight_progress(rid, chunk)
                            if sse:
                                sse.feed(chunk)
                            elif tee:
                                tee.feed(chunk)
                            elif not oai:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                        if tee:
                            tee.flush()
                        if oai and not streaming:
                            # whole native JSON is buffered — translate once and send
                            nat_final = json.loads(bytes(buf))
                            pol = active_policy() if payload.get("tools") else None
                            if pol and pol.get("enabled", True):
                                nat_final, vetoes = policy_review_response(
                                    nat_final, payload, pol,
                                    lambda p: self._refetch_nonstream(p, rid, read_timeout), m)
                                if vetoes:
                                    buf = bytearray(json.dumps(nat_final).encode())
                            self.wfile.write(json.dumps(
                                native_final_to_oai(nat_final, rid)).encode())
                            self.wfile.flush()
                        status = "ok"
                    except Exception as e:
                        # distinguish a watchdog abort from an ordinary client/upstream drop
                        with _inflight_lock:
                            ab = (_inflight.get(rid) or {}).get("aborted")
                        if ab:
                            status = "aborted"
                            log(f"  aborted mid-stream ({m}): {ab}")
                        else:
                            status = "drop"
                            log(f"  mid-stream drop ({m}): {e!r}")
                    tin, tout, done_reason = extract_token_counts(buf)
                    shape = extract_reply_shape(buf)
                    flags = reply_flags(shape, done_reason, bool(payload.get("format")))
                    add_usage(m, tin, tout, flags)
                    if "empty" in flags:
                        log(f"  [EMPTY{':reasoning' if 'empty_reasoning' in flags else ''}] {m} produced no answer: "
                            f"content=0 thinking={shape[1]} chars out={tout} done={done_reason or '?'}")
                    if "bad_json" in flags:
                        log(f"  [BAD-JSON] {m} structured output requested but the reply does not parse ({shape[0]} chars)")
                    capped = (done_reason == "length")
                    # Distinguish WHY it stopped at 'length': the output cap (num_predict) vs
                    # the context window filling up (prompt left no room to reply). These are
                    # different problems — conflating them hid the real cause before.
                    cap_kind = ""
                    if capped:
                        if eff_cap and tout >= eff_cap - 16:
                            cap_kind = "output"          # genuinely hit num_predict
                        elif tin and ctx and (tin + tout) >= ctx - 64:
                            cap_kind = "context"         # prompt filled the window
                        else:
                            cap_kind = "length"
                        log(f"  [CAPPED:{cap_kind}] {m} stopped at out={tout} in={tin} "
                            f"ctx={ctx} cap={eff_cap}")
                    self.close_connection = True
                    record({"t": _now(), "path": self.path, "requested": requested,
                            "model": m, "tokens": ptok, "in": tin, "out": tout, "ctx": ctx,
                            "cap_kind": cap_kind, "why": why,
                            "stream": streaming, "fallback": fell_back, "status": status,
                            "cap": eff_cap, "done_reason": done_reason, "capped": capped,
                            "shape": {"content": shape[0], "thinking": shape[1], "tool_calls": shape[2]},
                            "flags": sorted(flags),
                            "vetoes": len(vetoes),
                            "veto_reasons": [r["reason"] for ev in vetoes for r in ev["refused"]][:6],
                            "source": _src, "ua": _ua[:160], "client": _client,
                            "ms": int((time.monotonic() - t0) * 1000)})
                    return
        finally:
            inflight_end(rid)

    def _refetch_nonstream(self, payload, rid, read_timeout):
        """Ask upstream again (used by the action policy), keeping the watchdog fed."""
        data = json.dumps({**payload, "stream": False}).encode()
        resp = open_upstream("/api/chat", data, read_timeout)
        inflight_attach(rid, resp)
        raw = bytearray()
        while True:
            chunk = resp.read(8192)
            if not chunk:
                break
            raw += chunk
            inflight_progress(rid, chunk)
        nat = json.loads(bytes(raw))
        tin, tout, _dr = extract_token_counts(raw)
        add_usage(payload.get("model", ""), tin, tout, {"vetoed_round"})
        return nat

    def _policy_api(self):
        """GET: the active policy and recent veto events. POST (localhost only): set,
        update or clear it. agent-ci calls this at attempt start and end."""
        if self.command == "GET":
            self._send_bytes(200, "application/json", json.dumps(policy_snapshot()).encode())
            return
        if not self._is_local():
            self._send_bytes(403, "application/json", b'{"error": "localhost only"}')
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            self._send_bytes(400, "application/json", b'{"error": "bad json"}')
            return
        if not body or body.get("enabled") is False or body.get("clear"):
            old = active_policy()
            set_policy(None)
            log(f"[policy] cleared" + (f" (was {old.get('task')})" if old else ""))
        else:
            pol = {"task": str(body.get("task") or "?"), "workspace": str(body.get("workspace") or ""),
                   "owned_paths": list(body.get("owned_paths") or []),
                   "protected_paths": list(body.get("protected_paths") or []),
                   "allow_install": ([str(x) for x in body["allow_install"]] if isinstance(body.get("allow_install"), list)
                                     else bool(body.get("allow_install", False))),
                   "strict_owned": bool(body.get("strict_owned", False)),
                   "max_vetoes": int(body.get("max_vetoes", POLICY_MAX_VETOES_DEFAULT)),
                   "enabled": True, "set_at": _now()}
            set_policy(pol)
            log(f"[policy] active for {pol['task']} in {pol['workspace']} "
                f"(protected={len(pol['protected_paths'])}, install="
                f"{'allowed' if pol['allow_install'] is True else (', '.join(pol['allow_install']) if pol['allow_install'] else 'declared only')})")
        self._send_bytes(200, "application/json", json.dumps(policy_snapshot()).encode())

    def _send_bytes(self, code, ctype, data, extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        for _k, _v in (extra_headers or ()):
            self.send_header(_k, _v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except Exception:
            pass
        self.close_connection = True


def _now():
    return datetime.now().strftime("%H:%M:%S")


# ------------------------------ dashboard page -------------------------------
#: Optional on-disk copy of the page, for editing the dashboard without
#: restarting the service. The UI is a 1800-line string constant compiled into
#: this module, so every CSS tweak used to cost a systemctl restart -- which
#: also kills any generation in flight, because this process is the model proxy
#: as well as the dashboard. That made small UI work disproportionately
#: expensive and, worse, unsafe to do while the pipeline was building.
#:
#: If dashboard.html exists beside this file it is read PER REQUEST and served
#: instead. Edit it, refresh the browser, done. Delete it to fall back to the
#: constant. It is deliberately not created automatically: the constant stays
#: the source of truth, and `--dump-ui` writes the file when you want to start.
UI_OVERRIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")


def dashboard_page() -> bytes:
    """The page, from disk when an override exists, else the compiled-in copy.

    Never raises: a half-written override during an edit must not take the
    dashboard down, so a read failure falls back to the constant.
    """
    try:
        if os.path.isfile(UI_OVERRIDE):
            with open(UI_OVERRIDE, "rb") as fh:
                body = fh.read()
            if body.strip():
                return body
    except OSError as e:
        log(f"[ui] override unreadable, serving the built-in page: {e}")
    return DASHBOARD_HTML.encode()


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gateway</title>
<style>
  :root{
    --bg:#0b0c0f; --side:#08090c; --panel:#12141a; --panel2:#181b22;
    --line:#20242c; --line2:#2c313b;
    --fg:#e8eaee; --dim:#939ca8; --faint:#5f6771;
    --acc:#ffa94d; --acc-dim:#c77f33;
    --ok:#51cf66; --warn:#fcc419; --bad:#ff6b6b; --blue:#4dabf7; --purple:#b197fc;
  }
  *{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#2c313b transparent}
  ::-webkit-scrollbar{width:9px;height:9px}
  ::-webkit-scrollbar-thumb{background:#2c313b;border-radius:8px}
  html,body{height:100%}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:13.5px/1.5 "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif}
  .mono{font-family:"Cascadia Mono",Consolas,ui-monospace,monospace}
  .dim{color:var(--dim)} .faint{color:var(--faint)}
  .num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
  .wrap{overflow-wrap:anywhere}
  .s-ok{color:var(--ok)} .s-warn{color:var(--warn)} .s-bad{color:var(--bad)} .s-acc{color:var(--acc)}

  .app{display:flex;min-height:100vh}
  aside{width:198px;flex:none;background:var(--side);border-right:1px solid var(--line);
        display:flex;flex-direction:column;position:sticky;top:0;height:100vh}
  .brand{display:flex;align-items:center;gap:10px;padding:18px 18px 16px;
         font-weight:700;letter-spacing:.4px;font-size:14.5px}
  .brand .mark{width:26px;height:26px;border-radius:8px;flex:none;
         background:linear-gradient(135deg,var(--acc),#ff7849);
         display:flex;align-items:center;justify-content:center;color:#1a1206;font-size:13px;font-weight:800}
  .brand small{display:block;font-weight:400;font-size:10px;color:var(--faint);letter-spacing:1px}
  nav{padding:6px 10px;display:flex;flex-direction:column;gap:2px}
  nav a{display:flex;align-items:center;gap:11px;padding:8px 12px;border-radius:8px;
        color:var(--dim);text-decoration:none;font-size:13px;font-weight:500;cursor:pointer;
        border-left:2px solid transparent}
  nav a svg{width:16px;height:16px;flex:none;opacity:.75}
  nav a:hover{color:var(--fg);background:rgba(255,255,255,.03)}
  nav a.on{color:var(--fg);background:rgba(255,169,77,.09);border-left-color:var(--acc)}
  nav a.on svg{opacity:1;color:var(--acc)}
  .navsec{margin:14px 22px 4px;font-size:10px;letter-spacing:1.2px;color:var(--faint);text-transform:uppercase}
  .sfoot{margin-top:auto;padding:14px 18px;border-top:1px solid var(--line);font-size:11.5px;color:var(--dim)}
  .sfoot .dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--bad);
              margin-right:7px;vertical-align:middle}
  .sfoot .dot.up{background:var(--ok);box-shadow:0 0 8px rgba(81,207,102,.5)}

  main{flex:1;min-width:0;display:flex;flex-direction:column}
  .topbar{display:flex;align-items:center;gap:14px;padding:0 26px;height:54px;flex:none;
          border-bottom:1px solid var(--line);position:sticky;top:0;background:rgba(11,12,15,.9);
          backdrop-filter:blur(8px);z-index:5}
  .topbar h1{font-size:15.5px;margin:0;font-weight:650}
  .tright{margin-left:auto;display:flex;align-items:center;gap:10px;font-size:12px;color:var(--dim)}
  .content{padding:22px 26px 40px;max-width:1240px;width:100%}

  .chip{display:inline-flex;align-items:center;gap:6px;padding:2px 10px;border-radius:999px;
        font-size:11.5px;background:var(--panel2);border:1px solid var(--line);color:var(--dim);
        max-width:100%}
  .chip.acc{color:var(--acc);border-color:rgba(255,169,77,.35);background:rgba(255,169,77,.08)}
  .chip.ok{color:var(--ok);border-color:rgba(81,207,102,.3);background:rgba(81,207,102,.07)}
  .chip.bad{color:var(--bad);border-color:rgba(255,107,107,.35);background:rgba(255,107,107,.08)}
  .chip.warn{color:var(--warn);border-color:rgba(252,196,25,.3);background:rgba(252,196,25,.07)}

  .sec{margin:0 0 30px}
  /* ---- agent-ci pipeline control ---- */
  .acbtns{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 10px}
  .actok{font-size:12px;margin:0 0 10px;font-variant-numeric:tabular-nums}
  .acactbox{border:1px solid var(--line);border-left:3px solid var(--blue);
            border-radius:8px;background:var(--panel);padding:8px 12px;
            margin:0 0 12px;font-size:12px}
  .acactlog{color:var(--dim);margin-top:6px;max-height:110px;overflow:auto;
            font-size:11px;line-height:1.55}
  .btn.warn{border-color:#7a4a2a;color:var(--acc)}
  .btn.warn:hover{background:#2a1c10}
  .acmsg{min-height:18px;font-size:12px;margin:0 0 18px;color:var(--dim)}
  .acrolesbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:12px;
              border:1px solid var(--line);border-radius:8px;padding:7px 12px;
              background:var(--panel);margin:0 0 10px}
  .acrole{display:flex;align-items:center;gap:6px;color:var(--dim)}
  .acpbar{display:flex;height:7px;border-radius:4px;overflow:hidden;gap:1px;
          margin:0 0 4px;background:var(--line)}
  .acpseg.p{background:var(--ok)} .acpseg.r{background:var(--acc);animation:p 1.2s infinite}
  .acpseg.e{background:var(--blue);opacity:.45} .acpseg.b{background:var(--line2)}
  @keyframes p{50%{opacity:.4}}
  .acplbl{font-size:12px;color:var(--dim);margin:0 0 10px}
  .acplbl b{color:var(--fg)}
  .acchain{display:flex;align-items:center;gap:4px;flex-wrap:wrap;
           font-size:11.5px;margin:0 0 12px;font-variant-numeric:tabular-nums}
  .acch{padding:1px 7px;border-radius:999px;border:1px solid var(--line);white-space:nowrap}
  /* who opened the connection: a guess from the User-Agent, so it is styled as
     a quiet label rather than a fact. The tooltip carries the raw agent. */
  .srcchip,.ifsrc{font-size:10.5px;padding:1px 6px;border-radius:999px;
                  border:1px solid var(--line2);color:var(--dim);white-space:nowrap}
  .ifsrc{margin-left:6px}
  .acch.p{color:var(--ok);border-color:#264}
  .acch.r{color:var(--bg);background:var(--acc);border-color:var(--acc);
          font-weight:700;animation:p 1.2s infinite}
  .acch.e{color:var(--blue);border-color:#2b4a6b}
  .acch.b{color:var(--faint)}
  /* ---- the stage matrix ------------------------------------------------ */
  .mxsec{margin:0 0 14px}
  .mxtitle{display:flex;align-items:center;gap:8px;font-weight:600;margin:0 0 9px}
  .mxtitle .dim{font-weight:400;font-size:12px}
  .mxref{margin-left:auto;font-size:11px;padding:3px 9px}
  .mx{width:100%;border-collapse:collapse;font-size:11.5px;
      font-variant-numeric:tabular-nums}
  /* The header sticks to the TABLE'S OWN scroll box, not the page. Sticking to
     the viewport only works while the page is the scroller, and this table is
     long enough that it needs to scroll inside a fixed height -- otherwise the
     header is gone by the third screen of tasks, which is exactly when the
     column you are reading stops being identifiable. */
  .mxwrap{max-height:62vh;overflow:auto;border:1px solid var(--line);border-radius:8px}
  .mx th{position:sticky;top:0;background:var(--panel);text-align:left;
         padding:5px 7px;border-bottom:1px solid var(--line);font-weight:600;
         white-space:nowrap;z-index:3;
         /* a sticky cell has no border of its own once it detaches */
         box-shadow:inset 0 -1px 0 var(--line)}
  /* the totals stay in view at the bottom for the same reason */
  .mx tfoot td{position:sticky;bottom:0;background:var(--panel);z-index:3;
               border-top:1px solid var(--line);font-weight:600;padding:5px 7px;
               box-shadow:inset 0 1px 0 var(--line)}
  .mxsum td{color:var(--fg)}
  /* filters */
  .mxf{display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin:0 0 8px}
  .mxfi{flex:1;min-width:150px;max-width:280px}
  .mxfi,.mxfs{background:var(--bg);color:var(--fg);border:1px solid var(--line);
              border-radius:6px;padding:4px 8px;font-size:11.5px}
  .mxcount{font-size:11px;margin-left:auto}
  .mxfx{font-size:11px;padding:3px 9px}
  /* multi-select filters: a <details> whose panel lists checkboxes */
  .mxms{position:relative}
  .mxms>summary{list-style:none;cursor:pointer;user-select:none;white-space:nowrap}
  .mxms>summary::-webkit-details-marker{display:none}
  .mxms>summary.on{border-color:var(--acc,#58a6ff);color:var(--fg)}
  .mxmsp{position:absolute;z-index:20;top:calc(100% + 4px);left:0;min-width:190px;max-height:320px;
         overflow:auto;background:var(--panel);border:1px solid var(--line);border-radius:8px;
         padding:6px;box-shadow:0 8px 24px rgba(0,0,0,.35)}
  .mxmsp label{display:flex;align-items:center;gap:7px;padding:4px 6px;border-radius:5px;
               font-size:11.5px;cursor:pointer;white-space:nowrap}
  .mxmsp label:hover{background:rgba(255,255,255,.05)}
  .mx th.num{text-align:right}
  .mxh{cursor:pointer} .mxh:hover{color:var(--fg)}
  .mxavg{font-weight:400;font-size:10px;color:var(--faint)}
  .mxu{font-weight:400;color:var(--faint)}
  .mx td{padding:4px 7px;border-bottom:1px solid var(--line2)}
  .mxrow{cursor:pointer}
  .mxid{color:var(--fg)} .mxrow:hover .mxid{text-decoration:underline}
  .acrow{cursor:pointer} .acrow:hover td{background:rgba(255,255,255,.04)}
  .acrow:hover .acid{text-decoration:underline}
  .mxtot{font-weight:600}
  .mxcost{color:var(--purple,#a371f7)}
  /* Heat is per COLUMN. A gate is ~14 min and a review ~1 min, so a single
     scale across the table would paint every gate red and say nothing. */
  .mxc.mx-mild{background:rgba(88,166,255,.07)}
  .mxc.mx-warm{background:rgba(210,153,34,.14)}
  .mxc.mx-hot{background:rgba(248,81,73,.16)}
  /* the running stage: moving stripes, so "it is working" reads at a glance
     and a stalled cell is obvious because the number stops climbing */
  .mxc.mxlive{color:var(--bg);font-weight:700;position:relative;
    background:repeating-linear-gradient(45deg,var(--acc),var(--acc) 6px,
      color-mix(in srgb,var(--acc) 78%,#000) 6px,
      color-mix(in srgb,var(--acc) 78%,#000) 12px);
    background-size:200% 100%;animation:mxflow 1.1s linear infinite}
  @keyframes mxflow{from{background-position:0 0}to{background-position:34px 0}}
  .mxspin{display:inline-block;width:6px;height:6px;border-radius:50%;
          background:var(--bg);margin-right:6px;vertical-align:middle;
          animation:p 1s infinite}
  .mxs{font-size:10px;padding:1px 6px;border-radius:999px;border:1px solid var(--line2);
       color:var(--dim);white-space:nowrap}
  .mxs.passed{color:var(--ok);border-color:#264}
  .mxs.running{color:var(--bg);background:var(--acc);border-color:var(--acc);font-weight:700}
  .mxs.stalled,.mxs.unmerged{color:var(--bad);border-color:#622}
  .mxs.pending{color:var(--blue);border-color:#2b4a6b}
  .mxr{font-size:10px;padding:1px 6px;border-radius:999px;border:1px solid var(--line2);
       white-space:nowrap}
  .mxr.ok{color:var(--ok);border-color:#264}
  .mxr.esc{color:var(--purple,#a371f7);border-color:#4a3a6b}
  .mxr.warn{color:var(--warn,#d29922);border-color:#5a4a1a}
  .mxrow:hover td{background:rgba(255,255,255,.03)}
  .acbrief{border:1px solid var(--line);border-radius:8px;background:var(--panel);
           margin:0 0 14px;overflow:hidden}
  .acbriefbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:9px 12px}
  .acbriefbar b{color:var(--fg)} .acbriefbar .dim{flex:1;min-width:220px;font-size:12px}
  #acbriefbody{margin:0;padding:12px 14px;border-top:1px solid var(--line);
               background:var(--side);max-height:460px;overflow:auto;white-space:pre-wrap;
               font-family:"Cascadia Mono",Consolas,ui-monospace,monospace;font-size:11.5px}
  .acnext{border:1px dashed var(--line2);border-left:3px solid var(--ok);border-radius:8px;
          padding:10px 13px;margin:0 0 12px;background:var(--panel)}
  .acnext.run{border-left-color:var(--blue)} .acnext.warn{border-left-color:var(--warn)}
  .acnext.bad{border-left-color:var(--bad)}
  .acnext b{color:var(--fg);margin-right:8px}
  .acblk{margin:9px 0 0;padding:7px 10px;background:var(--side);
         border:1px solid var(--line);border-radius:7px;font-size:12px}
  .acerr{color:var(--bad);margin:3px 0 2px}
  .acstep{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 12px}
  .acs{font-size:10.5px;letter-spacing:.6px;padding:3px 10px;border-radius:999px;
       border:1px solid var(--line);color:var(--faint)}
  .acs.done{color:var(--ok);border-color:#265} .acs.now{color:var(--bg);background:var(--acc);
       border-color:var(--acc);font-weight:700}
  /* ---- agent-ci transcript ---- */
  .acask{border:1px solid var(--line);border-radius:8px;margin:0 0 10px;background:var(--panel)}
.acaskhead{display:flex;gap:8px;align-items:center;padding:8px 12px}
.acaskhead b{font-size:13px}.acaskhead .faint{flex:1;font-size:12px}
.acasklog{max-height:320px;overflow-y:auto;padding:4px 12px 8px;display:flex;flex-direction:column;gap:8px}
.acaskmsg{font-size:13.5px;line-height:1.5}
.acaskmsg.user{opacity:.85}
.acaskwho{display:block;font-size:11px;letter-spacing:.06em;text-transform:uppercase;opacity:.55;margin-bottom:2px}
.acaskrow{display:flex;gap:8px;padding:0 12px 8px}
.acaskrow input{flex:1;padding:9px 10px;border-radius:6px;border:1px solid var(--line);
  background:var(--bg);color:var(--fg);font:inherit;font-size:14px}
.acaskchips{display:flex;gap:6px;flex-wrap:wrap;padding:0 12px 10px}
.acaskchips .btn{font-size:12px;padding:5px 9px}
.acproj{margin:0 0 8px;display:flex;gap:8px;align-items:center}
.acsteps{margin:6px 0 4px 18px;padding:0}
.acch{cursor:pointer}
.actaskp{border:1px solid var(--line,#333);border-radius:8px;padding:10px 12px;margin:8px 0}
.actaskh{font-size:15px;margin-bottom:6px}
.acreq{margin:4px 0 0 18px;padding:0}
.acreq li{margin:2px 0}
.acsteps li{margin:2px 0}
.acproj select{padding:4px 8px}
.acbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:14px}
  .acnote{border:1px dashed var(--line2);border-radius:8px;padding:9px 12px;
          color:var(--dim);font-size:12px;margin-bottom:18px;background:var(--panel)}
  .acdiv{display:flex;align-items:center;gap:10px;margin:22px 0 14px;
         color:var(--acc);font-size:11px;letter-spacing:.8px;text-transform:uppercase}
  .acdiv:before,.acdiv:after{content:'';flex:1;height:1px;background:var(--acc-dim);opacity:.5}
  .acrow{display:flex;margin:0 0 12px;gap:10px}
  .acrow.right{flex-direction:row-reverse}
  .acrow.mid{justify-content:center}
  .acav{width:26px;height:26px;flex:none;border-radius:50%;display:grid;place-items:center;
        font-size:11px;font-weight:700;background:var(--panel2);border:1px solid var(--line2)}
  .acav.b{color:var(--blue);border-color:#2b4a6b} .acav.r{color:var(--purple);border-color:#4a3f6b}
  .acav.s{color:var(--faint)}
  .acbub{max-width:min(660px,78%);background:var(--panel);border:1px solid var(--line);
         border-radius:12px;padding:9px 13px}
  .acrow.right .acbub{background:var(--panel2)}
  .acwho{font-size:10.5px;letter-spacing:.7px;text-transform:uppercase;color:var(--faint);
         margin-bottom:3px;display:flex;gap:8px;align-items:center}
  .acsum{white-space:pre-wrap;overflow-wrap:anywhere}
  /* the validator is deterministic, not a model: no avatar, no bubble */
  .acval{display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap;justify-content:center;
         border:1px solid var(--line2);border-radius:999px;padding:5px 14px;background:var(--side)}
  .acout{border:1px solid var(--line2);border-radius:999px;padding:5px 16px;background:var(--panel2);
         font-weight:600}
  .acchk{font-family:"Cascadia Mono",Consolas,ui-monospace,monospace;font-size:11.5px}
  .acmore{cursor:pointer;color:var(--blue);font-size:11.5px;background:none;border:none;padding:0}
  .acmore:hover{text-decoration:underline}
  .acbody{margin:8px 0 0;padding:9px 11px;background:var(--side);border:1px solid var(--line);
          border-radius:8px;max-height:340px;overflow:auto;white-space:pre;font-size:11.5px;
          font-family:"Cascadia Mono",Consolas,ui-monospace,monospace}
  .acissue{margin:6px 0 0;padding-left:11px;border-left:2px solid var(--bad)}
  .acissue.minor{border-left-color:var(--warn)}
  .sec>h3{display:flex;align-items:center;gap:10px;margin:0 0 12px;font-size:11px;
          letter-spacing:1.1px;text-transform:uppercase;color:var(--dim);font-weight:600}
  .sec>h3:after{content:'';flex:1;height:1px;background:var(--line)}
  .sec>h3 .cnt{color:var(--faint);font-weight:500;letter-spacing:0}

  .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin-bottom:30px}
  .tile{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:13px 15px;min-width:0}
  .tile .l{font-size:10px;letter-spacing:1px;text-transform:uppercase;color:var(--faint);margin-bottom:5px}
  .tile .v{font-size:21px;font-weight:650;font-variant-numeric:tabular-nums;line-height:1.15;
           overflow-wrap:anywhere}
  .tile .s{font-size:11.5px;color:var(--dim);margin-top:3px}
  .tile.hl{border-color:rgba(255,169,77,.4);background:linear-gradient(180deg,rgba(255,169,77,.07),var(--panel))}
  .tile.hl .v{color:var(--acc)}
  /* --- usage card: cost and tokens of ONE period, always together ------------- */
  .ucard{grid-column:span 2;user-select:none}
  @media(min-width:1000px){.ucard{grid-column:span 3}}
  .ucard .l{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .ucard .l .chip{padding:1px 7px;font-size:10px;letter-spacing:0;text-transform:none}
  .savenav{margin-left:auto;letter-spacing:0;text-transform:none;color:var(--dim);white-space:nowrap}
  .savenav a{cursor:pointer;color:var(--acc);padding:0 6px;font-size:16px;line-height:1}
  .savenav a:hover{color:var(--fg)}
  .uhero{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:2px}
  .uhero .v{font-variant-numeric:normal;font-size:24px}
  .uhero .s b{color:var(--fg);font-weight:600}
  .udelta{font-size:11.5px;color:var(--dim);margin-top:7px;line-height:1.5}
  .udelta .up{color:var(--ok)} .udelta .dn{color:var(--dim)}
  .udelta b{color:var(--fg);font-weight:600;font-variant-numeric:tabular-nums}
  .uchart{position:relative;margin-top:10px;height:64px;display:flex;align-items:flex-end;gap:2px;
          border-bottom:1px solid var(--line2);padding-bottom:1px}
  .uchart .ub{flex:1 1 0;min-width:2px;height:0;background:var(--blue);border-radius:3px 3px 0 0;
              position:relative;cursor:crosshair;transition:opacity .12s}
  .uchart .ub.cur{background:var(--acc)}
  .uchart .ub.none{background:transparent;cursor:default}
  .uchart .ub:hover,.uchart .ub.hov{opacity:.72}
  .uchart .ub:after{content:'';position:absolute;left:-1px;right:-1px;top:-12px;bottom:-4px}
  .uaxis{display:flex;justify-content:space-between;font-size:10.5px;color:var(--faint);margin-top:4px;
         font-variant-numeric:tabular-nums}
  .uchart.months{gap:0}.uchart.months .ub{flex:0 0 24px;margin:0 22px}
  .uaxis.months{justify-content:flex-start}.uaxis.months span{flex:0 0 68px;text-align:center}
  .umetrics{display:flex;flex-wrap:wrap;gap:5px 16px;margin-top:9px;font-size:11.5px;color:var(--dim)}
  .umetrics b{color:var(--fg);font-weight:600;font-variant-numeric:tabular-nums}
  .ubar{display:inline-block;height:7px;border-radius:0 3px 3px 0;background:var(--blue);vertical-align:middle;
        margin-right:7px;opacity:.75}
  tr.ucur td{background:rgba(255,169,77,.05)}
  @media(max-width:430px){.ucard{grid-column:1/-1}.uhero .v{font-size:21px}}
  .savesub{text-transform:none;letter-spacing:0;color:var(--dim);font-weight:400}

  table{width:100%;border-collapse:collapse;font-size:12.5px}
  th{font-size:10.5px;letter-spacing:.7px;text-transform:uppercase;color:var(--faint);
     font-weight:600;text-align:left;padding:6px 10px;border-bottom:1px solid var(--line2)}
  td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
  tr:hover td{background:rgba(255,255,255,.022)}
  tr:last-child td{border-bottom:0}
  th.num{text-align:right}
  td .sub{font-size:11px;color:var(--faint);margin-top:1px}

  .btn{cursor:pointer;background:var(--panel2);border:1px solid var(--line2);color:var(--fg);
       border-radius:8px;padding:6px 15px;font-size:12.5px;font-weight:500;font-family:inherit}
  .btn:hover{border-color:var(--acc);color:var(--acc)}
  .btn.pri{background:rgba(255,169,77,.14);border-color:rgba(255,169,77,.5);color:var(--acc)}
  .btn.pri:hover{background:rgba(255,169,77,.22)}
  .btn.danger:hover{border-color:var(--bad);color:var(--bad)}
  .btn.sm{padding:3px 11px;font-size:11.5px;border-radius:7px}
  .inp,select.inp{background:var(--panel);border:1px solid var(--line2);color:var(--fg);
       border-radius:8px;padding:7px 11px;font-size:12.5px;font-family:"Cascadia Mono",Consolas,monospace;
       outline:none;min-width:0}
  .inp:focus{border-color:var(--acc-dim)}
  .row{display:flex;gap:9px;align-items:center;flex-wrap:wrap}

  .bar{height:6px;border-radius:5px;background:var(--panel2);overflow:hidden;margin-top:7px}
  .bar>span{display:block;height:100%;border-radius:5px;background:var(--blue);transition:width .4s}
  .bar.warn>span{background:var(--warn)} .bar.hot>span{background:var(--bad)}
  .bar.acc>span{background:var(--acc)}

  .ifwrap{display:flex;flex-direction:column;gap:8px}
  .ifrow{display:flex;flex-direction:column;gap:8px;padding:10px 14px;border-radius:10px;
         background:var(--panel);border:1px solid var(--line)}
  .ifmain{display:flex;align-items:center;gap:13px}
  .tokbar-l{display:flex;justify-content:space-between;font-size:11px;color:var(--dim);margin-bottom:4px}
  .tokbar .bar{margin-top:0}
  .ifrow.warn{border-color:rgba(252,196,25,.4)} .ifrow.bad{border-color:rgba(255,107,107,.45)}
  .iftime{font-size:18px;font-weight:700;font-variant-numeric:tabular-nums;min-width:56px;flex:none}
  .ifrow.warn .iftime{color:var(--warn)} .ifrow.bad .iftime{color:var(--bad)}
  .ifmodel{flex:1;min-width:0;overflow-wrap:anywhere}
  .ifmeta{color:var(--dim);font-size:12px;white-space:nowrap;flex:none}
  .stall{font-size:11px;padding:1px 9px;border-radius:999px;flex:none;
         background:rgba(255,107,107,.15);color:var(--bad);font-weight:600}
  .ifx{cursor:pointer;flex:none;background:transparent;border:1px solid var(--line2);
       color:var(--dim);border-radius:7px;padding:1px 8px;font-size:12px}
  .ifx:hover{border-color:var(--bad);color:var(--bad)}
  .idle{color:var(--faint);font-size:12.5px;padding:12px 2px}

  .gblk{margin-bottom:22px}
  .gblk canvas{width:100%;height:150px;display:block;background:var(--panel);
               border:1px solid var(--line);border-radius:11px}
  .ghead{display:flex;justify-content:space-between;align-items:baseline;gap:12px;
         flex-wrap:wrap;margin-bottom:8px;font-size:12.5px}
  .legend{font-size:11.5px;color:var(--dim)}
  .legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin:0 5px 0 12px;vertical-align:baseline}
  .gputip{position:fixed;z-index:60;pointer-events:none;display:none;background:var(--side);
          border:1px solid var(--line2);border-radius:9px;padding:9px 12px;font-size:11.5px;
          line-height:1.65;box-shadow:0 8px 26px rgba(0,0,0,.55);min-width:158px}
  .gputip .tt-t{font-weight:650;margin-bottom:5px;font-size:11px}
  .gputip i{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px;vertical-align:baseline}
  .gputip b{font-variant-numeric:tabular-nums}

  .cfglist{display:flex;flex-direction:column;gap:0;max-width:760px}
  .cfglist>div{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;padding:9px 2px;
               border-bottom:1px solid var(--line)}
  .cfglist>div:last-child{border-bottom:0}
  .cfglist b{color:var(--dim);font-weight:600;white-space:nowrap;min-width:120px;
             font-size:10.5px;text-transform:uppercase;letter-spacing:.7px}
  .cfglist>div>span{min-width:0;overflow-wrap:anywhere;flex:1;font-size:12.5px}

  #logbox{background:var(--panel);border:1px solid var(--line);border-radius:11px;
          padding:13px 15px;font-family:"Cascadia Mono",Consolas,monospace;font-size:11.8px;
          line-height:1.65;max-height:calc(100vh - 240px);overflow:auto;white-space:pre-wrap;
          overflow-wrap:anywhere;margin:0}
  .lg-err{color:var(--bad)} .lg-act{color:var(--acc)} .lg-fb{color:var(--warn)}
  .cols2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:0 34px}
  .notecell{cursor:pointer;color:var(--dim);max-width:260px}
  .notecell:hover{color:var(--acc)}
  th[onclick]:hover{color:var(--fg)}
  .note{font-size:11.5px;color:var(--faint);margin-top:9px;max-width:620px}
  /* --- phone: one hand, one column, everything reachable --------------- */
  @media(max-width:760px){
    aside{width:56px}.brand span,.navsec,nav a em{display:none}
    .content{padding:14px 12px 88px}
    h1,.ptitle{font-size:19px}
    .tiles{grid-template-columns:repeat(auto-fit,minmax(132px,1fr));gap:8px;margin-bottom:18px}
    .cols2{grid-template-columns:1fr}
    .acbub{max-width:100%}
    .acbtns{position:fixed;left:56px;right:0;bottom:0;z-index:40;display:flex;gap:6px;
      padding:8px 10px;background:var(--side);border-top:1px solid var(--line);overflow-x:auto}
    .acbtns .btn{flex:none;padding:9px 12px;font-size:13px}
    table{font-size:12.5px}
    .sec{padding:10px 12px}
    /* ~50 tasks in one nowrap row meant turning the handset sideways to see
       the journey at all. Wrap it into a grid: dependency order still reads
       left-to-right then down, and the whole run fits in portrait. The arrows
       go -- they only carry meaning on a single line, and between wrapped rows
       they point at the wrong neighbour. */
    /* a stage matrix is wide by nature. Let IT scroll, so the page body
       never does -- a horizontally scrolling page loses the row you were
       reading. The task column stays pinned so a scrolled row is still named. */
    .mxsec{overflow:visible}
    .mxwrap{max-height:70vh}
    .mx{min-width:720px}
    /* The filters are the only way to find a task on a phone, where the table
       itself has to scroll. They were laid out for a wide row: the search box
       took the space and the two selects fell off the edge with the count
       pushed away by margin-left:auto. Two rows, full width, nothing hidden. */
    .mxf{display:grid;grid-template-columns:1fr 1fr;gap:6px;align-items:center}
    .mxfi{grid-column:1 / -1;max-width:none;min-width:0;width:100%}
    .mxfs{width:100%;min-width:0}
    .mxcount{grid-column:1;margin-left:0;font-size:11px}
    .mxfx{grid-column:2;justify-self:end}
    /* a touch target is 44px, not 22 */
    .mxfi,.mxfs,.mxfx{min-height:36px}
    .mx td.mxid,.mx th:first-child{position:sticky;left:0;background:var(--panel);z-index:1}
    .acchain{display:grid;grid-template-columns:repeat(auto-fill,minmax(54px,1fr));
             gap:5px;overflow:visible;padding-bottom:0}
    .acchain>.faint{display:none}
    /* the chip is the tap target now, so give it something to tap */
    .acch{padding:7px 3px;text-align:center;font-size:11px}
    .actaskp{padding:10px}
    .acproj{flex-wrap:wrap}
    .acproj select{max-width:100%}
    .acactlog{max-height:180px}
    /* a touch target is 44px, not 22 */
    .btn,button,select,nav a{min-height:38px}
  }
  @media(max-width:430px){
    /* The sidebar becomes a horizontal bar across the top. It used to be
       width:0 with its children neither hidden nor clipped, so the icon rail
       overflowed onto the content and nothing was left to navigate with. */
    .app{flex-direction:column}
    aside{width:100%;height:auto;position:sticky;top:0;z-index:30;
      flex-direction:row;align-items:center;gap:6px;padding:5px 8px;
      border-right:0;border-bottom:1px solid var(--line)}
    .brand,.navsec{display:none}
    nav{flex-direction:row;flex:1;min-width:0;gap:4px;padding:0;
      overflow-x:auto;scrollbar-width:none}
    nav::-webkit-scrollbar{display:none}
    nav a{flex:none;padding:7px 11px;min-height:40px;border-left:0;
      border-bottom:2px solid transparent;border-radius:7px}
    /* the 760px rule hides these; a bar has room for words */
    nav a em{display:inline;font-style:normal;font-size:12.5px}
    nav a.on{border-left-color:transparent;border-bottom-color:var(--acc)}
    .sfoot{flex:none;margin:0;padding:0 4px;border-top:0;font-size:11px;
      white-space:nowrap}
    .content{padding:12px 10px 88px}
    .acbtns{left:0}
    .tiles{grid-template-columns:1fr 1fr}
    .acnext{font-size:13.5px}
    /* wide tables scroll inside their own box instead of stretching the page */
    .sec>table{display:block;width:100%;overflow-x:auto}
  }
</style></head><body>
<div class="app">
<aside>
  <div class="brand"><div class="mark">G</div><span>Gateway<small>OLLAMA CONTROL</small></span></div>
  <nav id="nav">
    <a data-page="overview"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1.5" y="1.5" width="5.4" height="5.4" rx="1.2"/><rect x="9.1" y="1.5" width="5.4" height="5.4" rx="1.2"/><rect x="1.5" y="9.1" width="5.4" height="5.4" rx="1.2"/><rect x="9.1" y="9.1" width="5.4" height="5.4" rx="1.2"/></svg><em>Overview</em></a>
    <a data-page="activity"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"><polyline points="1 8.5 4.5 8.5 6.5 3 9.5 13 11.5 8.5 15 8.5"/></svg><em>Activity</em></a>
    <a data-page="gpus"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="2.5" y="4" width="11" height="7.5" rx="1.5"/><path d="M5 11.5v2M8 11.5v2M11 11.5v2M2.5 6.5h-1.5M2.5 9h-1.5"/><circle cx="8" cy="7.75" r="1.9"/></svg><em>GPUs</em></a>
    <a data-page="agentci"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"><path d="M2 3.5h12v7H8.5L5.5 13v-2.5H2z"/><path d="M5 6h6M5 8h4"/></svg><em>agent-ci</em></a>
    <a id="chatlink" href="#" target="_blank" rel="noopener" title="Chat with the local models (Open WebUI, through this gateway)"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"><path d="M2.5 3h11v7.5H7l-3 2.5v-2.5H2.5z"/><path d="M5.5 6h5M5.5 8h3"/></svg><em>Chat</em></a>
    <div class="navsec">Admin</div>
    <a data-page="models"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"><path d="M8 1.5 14.5 4.5 8 7.5 1.5 4.5z"/><path d="M1.5 8 8 11l6.5-3M1.5 11.5 8 14.5l6.5-3"/></svg><em>Models</em></a>
    <a data-page="logs"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M3 2.5h10M3 5.5h10M3 8.5h7M3 11.5h9"/></svg><em>Logs</em></a>
    <a data-page="settings"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M2 4.5h8M13 4.5h1M2 11.5h1M6 11.5h8"/><circle cx="11" cy="4.5" r="1.8"/><circle cx="4" cy="11.5" r="1.8"/></svg><em>Settings</em></a>
  </nav>
  <div class="sfoot"><span class="dot" id="sdot"></span><span id="sfoot">connecting…</span></div>
</aside>
<main>
  <div class="topbar"><h1 id="ptitle"></h1>
    <div class="tright"><span class="chip" id="tmodel" title="model serving Cline">—</span>
      <span class="mono" id="tstats"></span></div></div>
  <div class="content" id="page"></div>
</main>
</div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const gb=n=>n?(n/1073741824).toFixed(1)+' GB':'—';
const fmt=n=>Number(n||0).toLocaleString();
const usd=n=>'$'+Number(n||0).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2});
// --- Usage card: the cost and the tokens of ONE period, side by side; arrows walk the
// months and end on all time. The period chosen here also scopes the by-model tables below.
let savePg=0,_saveU=null;
function savePages(u){
  const ms=(u&&u.months)||[];const pages=ms.map(m=>Object.assign({kind:'month'},m));
  pages.push({kind:'all',label:'All time',saved:(u&&u.saved_usd)||0,req:(u&&u.requests)||0,in:(u&&u.input_tokens)||0,
    out:(u&&u.output_tokens)||0,note:'since '+((u&&u.since)||''),by_model:(u&&u.by_model)||[]});
  return pages;}
function saveSel(u){const p=savePages(u);if(savePg>=p.length)savePg=0;return p[savePg];}
function saveFlip(dir,ev){if(ev)ev.stopPropagation();const n=savePages(_saveU).length;savePg=(savePg+dir+n)%n;renderSave();}
const usd0=n=>Math.abs(Number(n||0))<10?usd(n):'$'+Math.round(Number(n||0)).toLocaleString();
const pct=(a,b)=>(b>0&&a!=null)?((a-b)/b*100):null;
const signed=(v,f)=>v==null?'—':(v>=0?'+':'−')+f(Math.abs(v));
const pctTxt=v=>v==null?'':(v>=0?'+':'−')+Math.abs(v).toFixed(0)+'%';
const dcls=v=>v==null?'':v>=0?'up':'dn';
const dayN=(a,b)=>Math.round((Date.parse(b)-Date.parse(a))/864e5);
const mday=d=>String(Number(d.slice(8,10)));
const MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const mon=ym=>MON[Number(ym.slice(5,7))-1]||ym;
const ymShort=ym=>mon(ym)+' '+ym.slice(0,4);
// derived tokenomics for any {saved,in,out,req,days?}
function ueco(p){const tok=(p.in||0)+(p.out||0);return{
  tok, rate:tok?p.saved/(tok/1e6):null, outsh:tok?100*(p.out||0)/tok:null,
  perReq:p.req?p.saved/p.req:null, tokReq:p.req?tok/p.req:null,
  perDay:p.days?p.saved/p.days:null, tokDay:p.days?tok/p.days:null};}
// previous period of a month page: the next older month in the list
function uprev(u,p){if(p.kind!=='month')return null;const ms=u.months||[];const i=ms.findIndex(m=>m.ym===p.ym);return i>=0?ms[i+1]||null:null;}
function ucardChart(u,p){
  // one column per day of the month (or per month on the all-time page); hover carries cost AND tokens
  let cols=[],axisL='',axisR='',note='';
  if(p.kind==='month'){
    if(!p.start||!p.end)return '';
    const byd={};(u.days||[]).forEach(d=>byd[d.d]=d);
    const n=dayN(p.start,p.end)+1;const t0=Date.parse(p.start);
    let seen=0,pre=0;
    for(let i=0;i<n;i++){const d=new Date(t0+i*864e5).toISOString().slice(0,10);const v=byd[d];
      const known=u.daily_since&&d>=u.daily_since;
      if(v)seen+=v.saved;
      cols.push({k:d,lab:mday(d),saved:v?v.saved:0,in:v?v.in:0,out:v?v.out:0,req:v?v.req:0,none:!known&&!v,cur:d===u.today});}
    pre=Math.max(0,p.saved-seen);
    axisL=mon(p.ym)+' '+mday(p.start);axisR=(p.current?'today · ':'')+mon(p.end.slice(0,7))+' '+mday(p.end);
    if(!u.daily_since)note='daily detail starts after the next gateway restart';
    else if(u.daily_since>p.start&&pre>0.005)note=`daily detail since ${mon(u.daily_since.slice(0,7))} ${mday(u.daily_since)} · ${usd(pre)} of this month came before it`;
  }else{
    const ms=(u.months||[]).slice().reverse();if(ms.length<2)return '';
    ms.forEach(m=>cols.push({k:m.ym,lab:ymShort(m.ym),saved:m.saved,in:m.in,out:m.out,req:m.req,days:m.days,cur:m.current}));
  }
  if(!cols.some(c=>c.saved>0)&&!note)return '';
  const max=Math.max(...cols.map(c=>c.saved),1e-9);
  const imax=cols.reduce((b,c,i)=>c.saved>cols[b].saved?i:b,0);
  _ucols=cols;
  const bars=cols.map((c,i)=>`<div class="ub${c.cur?' cur':''}${c.none?' none':''}" style="height:${c.saved>0?Math.max(2,Math.round(62*c.saved/max)):0}px" data-i="${i}" onpointerenter="utipShow(event)" onpointermove="utipMove(event)" onpointerleave="utipHide()"></div>`).join('');
  const peak=(p.kind==='month'&&cols[imax].saved>0)?`<span>peak ${usd0(cols[imax].saved)} · day ${esc(cols[imax].lab)}</span>`:'';
  const axis=p.kind==='month'?`<div class="uaxis"><span>${esc(axisL)}</span>${peak}<span>${esc(axisR)}</span></div>`
    :`<div class="uaxis months">${cols.map(c=>`<span>${esc(c.lab)}</span>`).join('')}</div>`;
  return `<div class="uchart${p.kind==='all'?' months':''}" title="">${bars}</div>${axis}${note?`<div class="s dim" style="margin-top:4px">${esc(note)}</div>`:''}`;}
let _ucols=[];
function utipShow(ev){const c=_ucols[+ev.currentTarget.dataset.i];if(!c||c.none)return;
  let t=$('_utip');if(!t){t=document.createElement('div');t.id='_utip';t.className='gputip';document.body.appendChild(t);}
  t.textContent='';const e=ueco(c);
  const add=(v,l,cls)=>{const r=document.createElement('div');const b=document.createElement('b');b.textContent=v;r.appendChild(b);r.appendChild(document.createTextNode(' '+l));if(cls)r.className=cls;t.appendChild(r);};
  const h=document.createElement('div');h.className='tt-t';h.textContent=c.days?c.lab+' · '+c.days+' days':c.k;t.appendChild(h);
  add(usd(c.saved),'saved vs cloud');add(ktok(e.tok),'tokens · '+ktok(c.in)+' in · '+ktok(c.out)+' out');
  add(fmt(c.req),'requests');if(e.rate!=null)add('$'+e.rate.toFixed(2),'per 1M tokens');
  if(c.days&&e.perDay!=null)add(usd(e.perDay),'per day');
  t.style.display='block';utipMove(ev);}
function utipMove(ev){const t=$('_utip');if(!t||t.style.display==='none')return;
  const w=t.offsetWidth,h=t.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;
  if(x+w>innerWidth-8)x=ev.clientX-w-14;if(y+h>innerHeight-8)y=ev.clientY-h-14;t.style.left=x+'px';t.style.top=y+'px';}
function utipHide(){const t=$('_utip');if(t)t.style.display='none';}
function saveTile(u){
  _saveU=u;const pages=savePages(u),p=saveSel(u),e=ueco(p),prev=uprev(u,p),pe=prev?ueco(prev):null;
  const nav=pages.length>1?`<span class="savenav"><a onclick="saveFlip(-1,event)" title="earlier">&#8249;</a>${savePg+1}/${pages.length}<a onclick="saveFlip(1,event)" title="later / all time">&#8250;</a></span>`:'';
  const tag=p.kind==='all'?`<span class="chip">${esc(p.note)}</span>`
           :p.current?`<span class="chip acc">month to date · ${p.days||'?'} of ${p.days_in_month||'?'} days</span>`
           :p.days?`<span class="chip">${p.days} days${p.note?' · '+esc(p.note):''}</span>`:'';
  // comparison with the previous month: per-day rate first (spans differ), then the totals
  let delta='';
  if(prev&&pe){
    const rd=pct(e.perDay,pe.perDay),td=pct(p.saved,prev.saved),kd=pct(e.tok,pe.tok);
    delta=`<div class="udelta">vs ${esc(prev.label.split(' ')[0])}${prev.days?' ('+prev.days+' days)':''}: `+
      (rd!=null?`<span class="${dcls(rd)}">${pctTxt(rd)}</span> per day · `:'')+
      `<span class="${dcls(td)}">${signed(p.saved-prev.saved,usd0)} (${pctTxt(td)})</span> total · `+
      `tokens <span class="${dcls(kd)}">${signed(e.tok-pe.tok,ktok)} (${pctTxt(kd)})</span></div>`;
  }else if(p.kind==='all'&&(u.months||[]).length>1){
    const best=(u.months||[]).reduce((b,m)=>m.saved>b.saved?m:b);
    delta=`<div class="udelta">${(u.months||[]).length} months · best <b>${esc(best.label)}</b> ${usd0(best.saved)} · ${ktok(best.in+best.out)} tokens</div>`;
  }
  const proj=(p.current&&e.perDay!=null&&p.remaining_days!=null)?`<span title="month to date plus the current per-day rate for the ${p.remaining_days} days left"><b>${usd0(p.saved+e.perDay*p.remaining_days)}</b> projected by ${mon(p.ym)} ${p.days_in_month}</span>`:'';
  const met=[e.rate!=null?`<span title="blended cloud rate: saved ÷ million tokens; rises with heavier output"><b>$${e.rate.toFixed(2)}</b>/Mtok</span>`:'',
    e.outsh!=null?`<span title="share of tokens that were output (priced ${(u.pricing||{}).output_per_mtok||'?'}× vs ${(u.pricing||{}).input_per_mtok||'?'} in)"><b>${e.outsh.toFixed(1)}%</b> output</span>`:'',
    e.perReq!=null?`<span><b>$${e.perReq.toFixed(3)}</b>/req</span>`:'',
    e.tokReq!=null?`<span><b>${ktok(e.tokReq)}</b> tok/req</span>`:'',
    `<span><b>${fmt(p.req)}</b> req</span>`,proj].filter(Boolean).join('');
  return `<div class="tile ucard" id="savetile">
    <div class="l"><span onclick="saveFlip(1)" style="cursor:pointer" title="click to flip period">Saved vs cloud · ${esc(p.label)}</span>${tag}${nav}</div>
    <div class="uhero">
      <div><div class="v s-ok">${usd(p.saved)}</div><div class="s">${e.perDay!=null?'<b>'+usd(e.perDay)+'</b> per day · ':''}${esc((u.pricing||{}).label||'cloud rate')}</div></div>
      <div><div class="v">${ktok(e.tok)}</div><div class="s">tokens · <b>${ktok(p.in)}</b> in · <b>${ktok(p.out)}</b> out</div></div>
    </div>${delta}${ucardChart(u,p)}<div class="umetrics">${met}</div></div>`;}
function saveTable(u){
  const p=saveSel(u);
  return `<tr><th>Model <span class="savesub">· ${esc(p.label)}</span></th><th class="num">Req</th><th class="num">Tokens</th><th class="num">Saved</th></tr>`+
    ((p.by_model||[]).map(m=>`<tr><td class="mono wrap">${esc(m.model)}</td><td class="num">${fmt(m.req)}</td>
       <td class="num dim">${ktok(m.in+m.out)}</td><td class="num s-ok">${usd(m.saved)}</td></tr>`).join('')
      ||`<tr><td colspan="4" class="idle">no usage yet</td></tr>`);}
function saveMonthsTable(u){
  // one row per month: the cost, the tokens behind it and the rates that make months comparable
  const ms=u.months||[];if(!ms.length)return `<div class="dim" style="margin-bottom:10px">Per-month totals appear after the gateway is restarted with monthly tracking.</div>`;
  const max=Math.max(...ms.map(m=>m.saved),1e-9);const sel=saveSel(u);
  const row=(m,i)=>{const e=ueco(m),prev=ms[i+1],pe=prev?ueco(prev):null;const rd=pe?pct(e.perDay,pe.perDay):null;
    return `<tr class="${sel.kind==='month'&&sel.ym===m.ym?'ucur':''}" style="cursor:pointer" onclick="savePg=${i};renderSave()" title="show this month in the card">
      <td>${esc(m.label)}${m.current?' <span class="chip acc" style="padding:0 6px;font-size:10px">to date</span>':''}${m.note?' <span class="dim">('+esc(m.note)+')</span>':''}</td>
      <td class="num dim">${m.days||'—'}</td>
      <td class="num"><span class="ubar" style="width:${Math.max(2,Math.round(70*m.saved/max))}px"></span><span class="s-ok"><b>${usd(m.saved)}</b></span></td>
      <td class="num ${rd==null?'dim':rd>=0?'s-ok':'dim'}">${rd==null?'—':pctTxt(rd)}</td>
      <td class="num">${e.perDay==null?'—':usd(e.perDay)}</td>
      <td class="num"><b>${ktok(e.tok)}</b></td><td class="num dim">${ktok(m.in)}</td><td class="num dim">${ktok(m.out)}</td>
      <td class="num dim">${e.outsh==null?'—':e.outsh.toFixed(1)+'%'}</td>
      <td class="num">${fmt(m.req)}</td><td class="num dim">${e.rate==null?'—':'$'+e.rate.toFixed(2)}</td></tr>`;};
  const a={saved:u.saved_usd,in:u.input_tokens,out:u.output_tokens,req:u.requests},ea=ueco(a);
  return `<table style="margin-bottom:12px"><tr><th>Month</th><th class="num" title="days the gateway was counting in that month">Days</th><th class="num">Saved</th><th class="num" title="per-day rate vs the previous month">Δ /day</th><th class="num">$ / day</th><th class="num">Tokens</th><th class="num">In</th><th class="num">Out</th><th class="num">Out %</th><th class="num">Req</th><th class="num" title="saved ÷ million tokens">$ / Mtok</th></tr>`+
    ms.map(row).join('')+
    `<tr><td><b>All time</b> <span class="dim">since ${esc(u.since||'')}</span></td><td class="num dim">${u.since&&u.today?dayN(u.since,u.today)+1:'—'}</td>
       <td class="num s-ok"><b>${usd(u.saved_usd)}</b></td><td class="num dim">—</td><td class="num">${u.since&&u.today?usd(u.saved_usd/(dayN(u.since,u.today)+1)):'—'}</td>
       <td class="num"><b>${ktok(ea.tok)}</b></td><td class="num dim">${ktok(u.input_tokens)}</td><td class="num dim">${ktok(u.output_tokens)}</td>
       <td class="num dim">${ea.outsh==null?'—':ea.outsh.toFixed(1)+'%'}</td><td class="num"><b>${fmt(u.requests)}</b></td><td class="num dim">${ea.rate==null?'—':'$'+ea.rate.toFixed(2)}</td></tr></table>`;}
function policyTile(p){
  p=p||{};const a=p.active;
  if(!a)return `<div class="tile"><div class="l">Action policy</div><div class="v dim" style="font-size:15px">off</div><div class="s">no task has pushed one</div></div>`;
  const last=(p.events||[]).filter(e=>e.task===a.task).slice(-1)[0];
  return `<div class="tile ${p.vetoes?'hl':''}" title="tool calls are vetoed before the client executes them"><div class="l">Action policy</div><div class="v" style="font-size:15px">${esc(a.task)}</div><div class="s">${p.vetoes?'<span class="s-warn">'+fmt(p.vetoes)+' vetoed</span>':'<span class="s-ok">0 vetoed</span>'} · ${(a.protected_paths||[]).length} protected · install ${a.allow_install?'allowed':'declared only'}${last?'<br><span class="dim" title="'+esc(last.refused.map(r=>r.reason).join(' | '))+'">last: '+esc(last.refused[0].tool)+' — '+esc(last.refused[0].reason.slice(0,60))+'</span>':''}</div></div>`;}
function relTable(u){
  const p=saveSel(u);const rows=(p.by_model||[]).filter(m=>(m.rel_req||0)>0);
  if(!rows.length)return `<tr><td colspan="7" class="idle">no generations counted yet (tracking starts with this gateway version)</td></tr>`;
  const pc=(n,d)=>d?`${fmt(n)} <span class="dim">(${(100*n/d).toFixed(1)}%)</span>`:'—';
  return `<tr><th>Model <span class="savesub">· ${esc(p.label)}</span></th><th class="num">Counted</th><th class="num" title="reply carried no content and no tool call">Empty</th><th class="num" title="empty because the reasoning stream hit the output cap first">Reasoning ate budget</th><th class="num" title="stopped at num_predict or the context window">Capped</th><th class="num" title="client asked for JSON/schema output and the reply did not parse">Bad JSON</th><th class="num">Usable</th></tr>`+
    rows.map(m=>{const bad=(m.empty||0)+(m.bad_json||0);const ok=m.rel_req-bad;const cls=ok/m.rel_req>=0.97?'s-ok':ok/m.rel_req>=0.9?'s-warn':'s-bad';
      return `<tr><td class="mono wrap">${esc(m.model)}</td><td class="num">${fmt(m.rel_req)}</td><td class="num">${pc(m.empty||0,m.rel_req)}</td><td class="num">${pc(m.empty_reasoning||0,m.rel_req)}</td><td class="num">${pc(m.capped||0,m.rel_req)}</td><td class="num">${pc(m.bad_json||0,m.rel_req)}</td><td class="num ${cls}"><b>${(100*ok/m.rel_req).toFixed(1)}%</b></td></tr>`;}).join('');}
function renderSave(){if(!_saveU)return;utipHide();const t=$('savetile');if(t)t.outerHTML=saveTile(_saveU);
  const s=$('ovsave');if(s)s.innerHTML=saveTable(_saveU);const m=$('ovmonths');if(m)m.innerHTML=saveMonthsTable(_saveU);const r=$('ovrel');if(r)r.innerHTML=relTable(_saveU);}
const ktok=n=>{n=Number(n||0);return n>=1e6?(n/1e6).toFixed(2)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':String(n);};
const secs=ms=>{ms=Math.max(0,ms);const s=Math.floor(ms/1000);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');};
const upt=s=>{const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+'h ':'')+m+'m';};
const post=(action,extra)=>fetch(withTok('/_dash/action'),{method:'POST',
  headers:{'Content-Type':'application/json'},body:JSON.stringify(Object.assign({action},extra||{}))});

let D=null, page='overview', _if=[], _ifAt=0, _mctlSig='', _loglines=[];
let _msort={k:'name',d:1}, _lib=null, _libLoading=false;

/* ---------- shared renderers ---------- */
function renderInflight(){
  const el=$('inflight'); if(!el)return;
  const dt=Date.now()-_ifAt;
  el.innerHTML=_if.map(r=>{
    const e=r.elapsed_ms+dt, stall=(r.phase==='streaming')?(r.stall_ms+dt):0;
    const sev=e>180000?'bad':(e>60000?'warn':'');
    const badge=stall>15000?`<span class="stall">no output ${Math.floor(stall/1000)}s</span>`:'';
    const prog=r.phase==='streaming'?`${fmt(r.out)} tok · ${r.tps} tok/s`
              :(r.phase==='queued'?'waiting for slot':'connecting…');
    // output token bar vs the effective cap (if any)
    let tbar='';
    if(r.cap>0){
      const pct=Math.min(100,Math.round(r.out/r.cap*100));
      const bc=pct>=95?'hot':(pct>=80?'warn':'acc');
      tbar=`<div class="tokbar"><div class="tokbar-l">
          <span>output tokens</span>
          <span class="mono ${pct>=95?'s-bad':pct>=80?'s-warn':'dim'}">${fmt(r.out)} / ${fmt(r.cap)} · ${pct}%</span></div>
        <div class="bar ${bc}"><span style="width:${pct}%"></span></div></div>`;
    } else if(r.phase==='streaming'){
      tbar=`<div class="tokbar"><div class="tokbar-l"><span class="dim">output tokens</span>
        <span class="mono dim">${fmt(r.out)} · uncapped</span></div></div>`;
    }
    return `<div class="ifrow ${sev}"><div class="ifmain"><span class="iftime mono">${secs(e)}</span>
      <span class="ifmodel mono">${esc(r.model)}<span class="dim"> · ${esc(r.path)}</span></span>
      ${r.source?`<span class="ifsrc" title="${esc(r.ua||'no user-agent')}${r.client?' — from '+esc(r.client):''}">${esc(r.source)}</span>`:''}
      <span class="ifmeta">${prog}</span>${badge}
      <button class="ifx" title="clear tracker row (does not kill a live generation)"
        onclick="post('clear_inflight',{id:${r.id}}).then(tick)">✕</button></div>${tbar}</div>`;
  }).join('')||'<div class="idle">idle — no requests in flight</div>';
  const n=$('ifn'); if(n)n.textContent=_if.length||'';
}
function gpuBars(gpus){
  return (gpus||[]).map(x=>{
    const pct=x.total?Math.round(x.used/x.total*100):0;
    // bar LENGTH = VRAM fullness (informational); COLOR = temperature (the real health
    // signal). Full VRAM on an idle, cool card is normal — it should read calm, not alarming.
    const t=x.temp;
    const cls=(t!=null&&t>=84)?'hot':(t!=null&&t>=75)?'warn':'';
    return `<div style="margin-bottom:13px">
      <div style="display:flex;justify-content:space-between;gap:8px;font-size:12.5px">
        <span>GPU ${x.index} <span class="dim">${esc((x.name||'').replace('NVIDIA GeForce ',''))}</span></span>
        <span class="mono dim">${fmt(x.used)}/${fmt(x.total)} MiB · ${x.util}% · ${x.temp==null?'—':x.temp+'°C'}${x.power==null?'':' · '+Math.round(x.power)+' W'}</span></div>
      <div class="bar ${cls}"><span style="width:${pct}%"></span></div></div>`;
  }).join('')||'<div class="idle">no nvidia-smi</div>';
}
function statusCell(s){
  const cls=s==='ok'?'s-ok':(s==='FAILED'?'s-bad':'s-warn');
  return `<span class="${cls}">●</span> ${esc(s)}`;
}
function recentRows(list,limit){
  return (list||[]).slice(0,limit||1e9).map(r=>{
    const served=(r.fallback||r.why)?`${esc(r.requested||r.model)} <span class="faint">→</span> <b>${esc(r.model)}</b>`:esc(r.model);
    const capbadge=r.capped?` <span class="chip bad" title="${r.cap_kind==='context'?'prompt filled the context window — no room left to reply':r.cap_kind==='output'?'hit the output cap ('+fmt(r.cap)+' tokens)':'stopped at length'}">capped: ${esc(r.cap_kind||'length')}</span>`:'';
    const vetobadge=r.vetoes?` <span class="chip warn" title="${esc((r.veto_reasons||[]).join(' | '))}">vetoed ×${r.vetoes}</span>`:'';
    const fl=r.flags||[];const relbadge=(fl.includes('empty_reasoning')?` <span class="chip bad" title="the model reasoned for ${fmt((r.shape||{}).thinking||0)} characters and hit the output cap before writing an answer">reasoning ate budget</span>`:fl.includes('empty')?` <span class="chip bad" title="the reply carried no content and no tool call">empty reply</span>`:'')+(fl.includes('bad_json')?` <span class="chip warn" title="structured output was requested and the reply does not parse as JSON">bad JSON</span>`:'');
    const whybadge=r.why?` <span class="chip warn" title="the selected model lacks a capability this request needs (${esc(r.why)}) — the gateway rerouted it to a capable model">needs ${esc(r.why)}</span>`:'';
    const tok=(r.in!=null&&r.out!=null&&(r.in||r.out))?`${ktok(r.in)} <span class="faint">→</span> ${ktok(r.out)}`:`~${ktok(r.tokens)}`;
    const src=r.source?`<span class="srcchip" title="${esc(r.ua||'no user-agent')}${r.client?' — from '+esc(r.client):''}">${esc(r.source)}</span>`:'<span class="faint">—</span>';
    return `<tr><td class="mono dim">${esc(r.t)}</td><td>${src}</td><td class="mono wrap">${served}${whybadge}${capbadge}${relbadge}${vetobadge}</td>
      <td class="num mono">${tok}</td><td class="num mono dim">${ktok(r.ctx)}</td>
      <td>${statusCell(r.status)}</td><td class="num dim">${fmt(r.ms)}</td></tr>`;
  }).join('')||`<tr><td colspan="7" class="idle">no requests yet</td></tr>`;
}
const RECENT_HEAD=`<tr><th>Time</th><th>Source</th><th>Model (requested → served)</th><th class="num">Tokens in → out</th><th class="num">ctx</th><th>Status</th><th class="num">ms</th></tr>`;

/* passthrough traffic: embeddings, /api/tags, pulls, non-chat /v1/*. It skips
   context sizing and failover, so there is no ctx or requested->served story. */
const PROXY_HEAD=`<tr><th>Time</th><th>Request</th><th>Model</th><th class="num">Bytes</th><th>Status</th><th class="num">ms</th></tr>`;
function proxyRows(list,limit){
  return (list||[]).slice(0,limit||1e9).map(r=>
    `<tr><td class="mono dim">${esc(r.t)}</td>
      <td class="mono wrap"><span class="faint">${esc(r.method)}</span> ${esc(r.path)}</td>
      <td class="mono wrap dim">${r.model?esc(r.model):'—'}</td>
      <td class="num mono dim">${fmt(r.bytes)}</td>
      <td>${statusCell(r.status)}</td><td class="num dim">${fmt(r.ms)}</td></tr>`
  ).join('')||`<tr><td colspan="6" class="idle">no passthrough traffic yet</td></tr>`;
}

/* the effective failover path: primary -> fallbacks, with each model's capabilities */
function routeStrip(rt){
  rt=rt||{}; const chain=rt.chain||[];
  if(!chain.length)return '<div class="idle">no routing info</div>';
  const strip=chain.map((x,i)=>{
    const caps=x.caps?`<span class="faint"> · ${esc(x.caps.filter(c=>c!=='completion').join(', ')||'text-only')}</span>`:'';
    const lbl=i?'':(rt.override?'override · ':'default · ');
    return `${i?'<span class="faint" style="margin:0 8px">→</span>':''}<span class="chip ${i?'':'acc'} mono" title="${i?'fallback #'+i:'primary (serves Cline)'}">${lbl}${esc(x.model)}${caps}</span>`;
  }).join('');
  return `<div style="line-height:2.2">${strip}</div>
    <div class="note" style="margin-top:6px">Attempt order for Cline traffic. <b>Capability failover:</b> a request is routed
    past any model missing something it needs — e.g. screenshots in the task need <b>vision</b> — straight to the next capable
    model (shown as a <span class="chip warn">needs vision</span> row + the caps-rerouted counter). A client-sent <b>think</b>
    flag is simply stripped for non-thinking models (think:stripped in the log) — the chosen model keeps serving. <b>Error
    failover:</b> a failed attempt (timeout / upstream error) falls through to the next model in the chain (counted as fb).</div>`;
}

const GPU_TEMP_WARN=80;      // temp line turns red at/above this °C (thermal watch)
const HSERIES=[{k:'mem',c:'#4dabf7',f:g=>g.tot?g.u/g.tot*100:0},
               {k:'util',c:'#51cf66',f:g=>g.util},
               {k:'temp',c:'#ffa94d',f:g=>g.temp,warn:GPU_TEMP_WARN}];
let _hist={data:[],H:150};   // latest samples, shared with the hover handlers

function drawChart(cv,i,hoverJ){
  const hist=_hist.data, H=_hist.H; if(!hist.length)return;
  const W=cv.clientWidth||700, dpr=window.devicePixelRatio||1;
  cv.width=W*dpr; cv.height=H*dpr;
  const ctx=cv.getContext('2d'); ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,W,H);
  ctx.strokeStyle='rgba(255,255,255,.05)'; ctx.lineWidth=1;
  [0.25,0.5,0.75].forEach(f=>{ctx.beginPath();ctx.moveTo(0,H*f+.5);ctx.lineTo(W,H*f+.5);ctx.stroke();});
  HSERIES.forEach(sr=>{
    if(sr.warn){
      // segment-by-segment so the line goes RED wherever it crosses the threshold
      let prev=null;
      hist.forEach((smp,j)=>{
        const g=smp.g.find(x=>x.i===i); if(!g)return;
        const raw=Number(sr.f(g))||0, v=Math.max(0,Math.min(100,raw));
        const x=hist.length>1?j/(hist.length-1)*W:0, y=H-3-(v/100)*(H-6);
        if(prev){
          ctx.beginPath();
          ctx.strokeStyle=(raw>=sr.warn||prev.raw>=sr.warn)?'#ff6b6b':sr.c;
          ctx.lineWidth=1.6; ctx.moveTo(prev.x,prev.y); ctx.lineTo(x,y); ctx.stroke();
        }
        prev={x,y,raw};
      });
    } else {
      ctx.beginPath(); ctx.strokeStyle=sr.c; ctx.lineWidth=1.6; let st=false;
      hist.forEach((smp,j)=>{
        const g=smp.g.find(x=>x.i===i); if(!g)return;
        const v=Math.max(0,Math.min(100,Number(sr.f(g))||0));
        const x=hist.length>1?j/(hist.length-1)*W:0, y=H-3-(v/100)*(H-6);
        st?ctx.lineTo(x,y):(ctx.moveTo(x,y),st=true);
      });
      ctx.stroke();
    }
  });
  if(hoverJ!=null && hist[hoverJ]){         // crosshair + dots at hovered sample
    const x=hist.length>1?hoverJ/(hist.length-1)*W:0;
    ctx.strokeStyle='rgba(255,255,255,.35)'; ctx.lineWidth=1;
    ctx.beginPath(); ctx.moveTo(x+.5,0); ctx.lineTo(x+.5,H); ctx.stroke();
    const g=hist[hoverJ].g.find(z=>z.i===i);
    if(g)HSERIES.forEach(sr=>{
      const v=Math.max(0,Math.min(100,Number(sr.f(g))||0)), y=H-3-(v/100)*(H-6);
      ctx.beginPath(); ctx.fillStyle=sr.c; ctx.arc(x,y,2.7,0,7); ctx.fill();
    });
  }
}
function hookHover(cv,i){
  if(cv.dataset.hooked)return; cv.dataset.hooked='1';
  cv.style.cursor='crosshair';
  cv.addEventListener('mousemove',ev=>{
    const hist=_hist.data; if(!hist.length)return;
    const rect=cv.getBoundingClientRect();
    const j=Math.max(0,Math.min(hist.length-1,Math.round((ev.clientX-rect.left)/rect.width*(hist.length-1))));
    drawChart(cv,i,j); showTip(ev,hist[j],i);
  });
  cv.addEventListener('mouseleave',()=>{ drawChart(cv,i,null); hideTip(); });
}
function showTip(ev,smp,i){
  let t=$('_gputip');
  if(!t){t=document.createElement('div');t.id='_gputip';t.className='gputip';document.body.appendChild(t);}
  const g=(smp.g||[]).find(z=>z.i===i)||{};
  const mem=g.tot?Math.round(g.u/g.tot*100):0;
  const tm=new Date(smp.t*1000).toLocaleTimeString();
  t.innerHTML=`<div class="tt-t">GPU ${i} <span class="dim">· ${tm}</span></div>
    <div><i style="background:#4dabf7"></i>mem <b>${mem}%</b> <span class="dim">${fmt(g.u)} MiB</span></div>
    <div><i style="background:#51cf66"></i>util <b>${g.util==null?'—':g.util+'%'}</b></div>
    <div><i style="background:#ffa94d"></i>temp <b>${g.temp==null?'—':g.temp+'°C'}</b></div>
    ${g.p==null?'':`<div><i style="background:transparent"></i><span class="dim">${Math.round(g.p)} W</span></div>`}`;
  t.style.display='block';
  const pad=14,w=t.offsetWidth,h=t.offsetHeight;
  let x=ev.clientX+pad,y=ev.clientY+pad;
  if(x+w>innerWidth)x=ev.clientX-w-pad;
  if(y+h>innerHeight)y=ev.clientY-h-pad;
  t.style.left=x+'px'; t.style.top=y+'px';
}
function hideTip(){const t=$('_gputip'); if(t)t.style.display='none';}

function drawHist(hist,prefix,H){
  _hist={data:hist,H:H};
  const last=hist[hist.length-1]; if(!last)return;
  const span=hist.length>1?last.t-hist[0].t:0;
  last.g.forEach(gg=>{
    const i=gg.i, cv=$(prefix+i); if(!cv)return;
    drawChart(cv,i,null);
    hookHover(cv,i);
    const hd=$(prefix+'h'+i);
    if(hd){const mem=gg.tot?Math.round(gg.u/gg.tot*100):0;
      hd.innerHTML=`<span><b>GPU ${i}</b> <span class="dim">· last ${span>=3600?(span/3600).toFixed(1)+' h':Math.max(1,Math.round(span/60))+' min'} · hover for values</span></span>
      <span class="legend mono"><i style="background:#4dabf7"></i>mem ${mem}%
      <i style="background:#51cf66"></i>util ${gg.util==null?'—':gg.util+'%'}
      <i style="background:${gg.temp>=GPU_TEMP_WARN?'#ff6b6b':'#ffa94d'}"></i><span style="${gg.temp>=GPU_TEMP_WARN?'color:#ff6b6b;font-weight:600':''}">${gg.temp==null?'—':gg.temp+'°C'}</span>
      ${gg.p==null?'':'<span class="faint" style="margin-left:12px">'+Math.round(gg.p)+' W</span>'}</span>`;}
  });
}

/* ---------- pages ---------- */
/* ---------- agent-ci: pipeline control + transcript ---------- */
const AC_STAGES=['PREPARING','BUILDING','VALIDATING','REVIEWING','REPAIRING'];
const AC_STAGE_LABEL={PREPARING:'prepare worktree',BUILDING:'builder (LLM) working',
 VALIDATING:'running acceptance checks',REVIEWING:'reviewer (LLM) judging',
 REPAIRING:'writing repair prompt'};

function acDur(sec){sec=Math.max(0,Math.round(sec));
 if(sec<90)return sec+'s';
 const m=Math.floor(sec/60);return m<90?m+'m '+(sec%60)+'s':Math.floor(m/60)+'h '+(m%60)+'m'}

// ---- multi-project: which agent-ci dashboard this page is looking at
let _acProject=(()=>{try{return localStorage.getItem('acProject')||''}catch(e){return ''}})();
let _acProjects=[];
// the LAN token: taken from the ?t= the link carried, then remembered
const TOK=(()=>{const u=new URL(location.href);const t=u.searchParams.get('t');
  if(t){try{localStorage.setItem('gwToken',t)}catch(e){}
    u.searchParams.delete('t');history.replaceState({},'',u.toString());return t}
  try{return localStorage.getItem('gwToken')||''}catch(e){return ''}})();
function withTok(path){
  if(!TOK)return path;
  return path+(path.includes('?')?'&':'?')+'t='+encodeURIComponent(TOK);
}
function acUrl(path){
  const p=_acProject?path+(path.includes('?')?'&':'?')+'project='+encodeURIComponent(_acProject):path;
  return withTok(p);
}
function acSetProject(name){
  _acProject=name||'';
  try{localStorage.setItem('acProject',_acProject)}catch(e){}
  _acBriefing=null; _acRoles=null;
  if(page==='agentci')PAGES.agentci.update();
}
async function acLoadProjects(){
  try{ _acProjects=(await(await fetch(withTok('/_dash/agentci/projects'),{cache:'no-store'})).json()).projects||[]; }
  catch(e){ _acProjects=[]; }
  if(_acProject && !_acProjects.some(p=>p.name===_acProject)) _acProject='';
  // With two projects the page opened on the first one by name, which was the
  // finished one: every filter offered "passed" and nothing else, and the
  // reader's own project was one click away and easy to miss (2026-09-11).
  if(!_acProject && _acProjects.length>1){
    const busy=_acProjects.find(p=>p.online&&p.task)
            || _acProjects.find(p=>p.online&&p.human_required);
    if(busy) _acProject=busy.name;
  }
  acRenderProjects();
}
function acRenderProjects(){
  const el=$('acproj'); if(!el)return;
  if(_acProjects.length<2){ el.innerHTML=_acProjects.length?`<span class="dim">project <b>${esc(_acProjects[0].name)}</b></span>`:''; return; }
  const cur=_acProject||_acProjects[0].name;
  el.innerHTML=`<label class="dim">project</label> <select id="acprojsel" class="btn" onchange="acSetProject(this.value)">`+
    _acProjects.map(p=>{
      const tag=!p.online?' · offline':p.task?` · ${esc(p.task)} ${esc((p.status||'').toLowerCase())}`:p.human_required?' · human required':' · idle';
      return `<option value="${esc(p.name)}"${p.name===cur?' selected':''}>${esc(p.name)}${tag}</option>`;
    }).join('')+`</select>`;
}

// ---- task page: one task's spec, runs, attempts and findings, in place
let _acTaskOpen='';
function acCloseTask(){ _acTaskOpen=''; const el=$('actask'); if(el)el.innerHTML=''; }
async function acOpenTask(id){
  const el=$('actask'); if(!el)return;
  if(_acTaskOpen===id){acCloseTask();return}
  _acTaskOpen=id;
  el.innerHTML='<div class="actaskp"><div class="dim">loading '+acEsc(id)+'…</div></div>';
  let d;
  try{ d=await(await fetch(acUrl('/_dash/agentci/task?id='+encodeURIComponent(id)),{cache:'no-store'})).json(); }
  catch(e){ el.innerHTML='<div class="actaskp s-bad">could not load '+acEsc(id)+'</div>'; return; }
  if(!d||d.detail){ el.innerHTML='<div class="actaskp s-bad">'+acEsc((d&&d.detail)||'unknown task')+'</div>'; return; }
  el.innerHTML=acTaskPanel(d);
  // the panel lives above the stage matrix, so opening a row from further down
  // the table used to render it off-screen and read as "nothing happened"
  try{ el.scrollIntoView({behavior:'smooth',block:'nearest'}); }catch(e){}
}
function acTaskPanel(d){
  const sp=d.spec||{};
  const stcls={PASSED:'ok',RUNNING:'acc',ELIGIBLE:'',BLOCKED:'warn',UNKNOWN:'warn'}[d.state]||'';
  const esc=d.escalation_cap?` · escalation ${d.escalations_used}/${d.escalation_cap}`:'';
  let h=`<div class="actaskp"><div class="actaskh"><b>${acEsc(d.id)}</b> `+
    `<span class="chip ${stcls}">${acEsc(d.state)}</span> ${acEsc(sp.title||'')}`+
    `<span class="faint">${esc}</span>`+
    `<button class="btn" style="float:right" onclick="acCloseTask()">close</button></div>`;
  const ra=d.required_action;
  if(ra&&ra.headline){
    h+=`<div class="acnext warn"><b>Required action</b> ${acEsc(ra.headline)}`+
       (ra.why?`<div class="faint">${acEsc(ra.why)}</div>`:'')+
       ((ra.steps||[]).length?`<ol class="acsteps">${ra.steps.map(x=>`<li>${acEsc(x)}</li>`).join('')}</ol>`:'')+
       `</div>`;
  }
  if(sp.objective) h+=`<div class="sec"><h3>Objective</h3><div class="wrap">${acEsc(sp.objective)}</div></div>`;
  if((sp.requirements||[]).length) h+=`<div class="sec"><h3>Requirements</h3><ul class="acreq">`+
    sp.requirements.map(r=>`<li>${acEsc(r)}</li>`).join('')+`</ul></div>`;
  if((sp.acceptance||[]).length) h+=`<div class="sec"><h3>Acceptance (run by the supervisor)</h3>`+
    sp.acceptance.map(c=>`<div class="acblk"><b>${acEsc(c.id)}</b>${c.required===false?' <span class="faint">optional</span>':''}`+
      `<div class="faint mono wrap">${acEsc(c.command)}</div></div>`).join('')+`</div>`;
  if((sp.depends_on||[]).length||(sp.owned_paths||[]).length)
    h+=`<div class="faint">depends on ${(sp.depends_on||[]).map(acEsc).join(', ')||'nothing'}`+
       ((sp.owned_paths||[]).length?` · owns ${sp.owned_paths.map(acEsc).join(', ')}`:'')+`</div>`;
  const lr=d.latest_run;
  if(lr&&(lr.attempts||[]).length){
    h+=`<div class="sec"><h3>Latest run <span class="faint mono">${acEsc(lr.run_id||'')}</span> · ${acEsc(lr.status||'')}</h3>`+
      `<table><tr><th>attempt</th><th>failing checks</th><th>verdict</th><th>class</th><th>findings</th><th>files</th></tr>`+
      lr.attempts.map(a=>`<tr><td>${a.attempt}</td><td class="mono">${(a.failing||[]).map(acEsc).join(', ')||'<span class="s-ok">none</span>'}</td>`+
        `<td>${acEsc(a.verdict||'')}</td><td class="mono" title="${acEsc(a.reason||'')}">${acEsc(a.class||'')}</td>`+
        `<td class="mono">${(a.open_findings||[]).length?'open '+a.open_findings.map(acEsc).join(','):''}`+
        `${(a.resolved_findings||[]).length?' resolved '+a.resolved_findings.map(acEsc).join(','):''}</td>`+
        `<td class="faint mono">${(a.changed_files||[]).slice(0,6).map(acEsc).join(', ')}${(a.changed_files||[]).length>6?' …':''}</td></tr>`).join('')+
      `</table></div>`;
    if((lr.findings||[]).length) h+=`<div class="sec"><h3>Findings</h3>`+
      lr.findings.map(f=>`<div class="acblk"><span class="mono ${f.status==='resolved'?'s-ok':'s-warn'}">${acEsc(f.id)} [${acEsc(f.priority||'')}] ${acEsc(f.status||'')}</span> `+
        `${f.file?`<span class="faint mono">${acEsc(f.file)}${f.start?':'+f.start:''}</span> `:''}${acEsc(f.title||'')}</div>`).join('')+`</div>`;
  }
  if((d.runs||[]).length) h+=`<div class="sec"><h3>Runs</h3><table><tr><th>run</th><th>status</th><th>attempts</th><th>started</th><th>why it stopped</th><th></th></tr>`+
    d.runs.map(r=>`<tr><td class="mono">${acEsc((r.run_id||'').slice(4,19))}</td><td>${acEsc(r.status||'')}</td><td>${r.attempt||''}</td>`+
      `<td class="faint">${acEsc((r.started_at||'').slice(0,16).replace('T',' '))}</td>`+
      `<td class="faint wrap">${acEsc(r.stall_kind||'')}${r.failure_reason?' — '+acEsc(r.failure_reason.slice(0,120)):''}${r.commit?' · '+acEsc(r.commit):''}</td>`+
      `<td><a href="#" onclick="acShowRun('${acEsc(r.run_id||'')}');return false">transcript</a></td></tr>`).join('')+`</table></div>`;
  return h+'</div>';
}

// ---- ask the local model about this project
let _acAskHist=[], _acAskBusy=false;
function acAskToggle(){
  const b=$('acaskbody'); if(!b)return;
  b.hidden=!b.hidden;
  $('acasktoggle').textContent=b.hidden?'open':'hide';
  if(!b.hidden && !_acAskHist.length) acAsk('How are we doing right now?');
}
function acAskAdd(role,text){
  _acAskHist.push({role,content:text});
  const log=$('acasklog'); if(!log)return;
  const who=role==='user'?'you':'local model';
  log.insertAdjacentHTML('beforeend',
    `<div class="acaskmsg ${role}"><span class="acaskwho">${who}</span>`+
    `<div>${acEsc(text).replace(/\n/g,'<br>')}</div></div>`);
  log.scrollTop=log.scrollHeight;
}
async function acAsk(preset){
  if(_acAskBusy)return;
  const input=$('acaskin');
  const text=(preset||(input?input.value:'')||'').trim();
  if(!text)return;
  if(input && !preset)input.value='';
  acAskAdd('user',text);
  _acAskBusy=true; $('acasksend').textContent='…';
  const log=$('acasklog');
  log.insertAdjacentHTML('beforeend','<div class="acaskmsg pending" id="acaskpending">'+
    '<span class="acaskwho">local model</span><div class="faint">reading the live state…</div></div>');
  log.scrollTop=log.scrollHeight;
  try{
    const r=await fetch(acUrl('/_dash/agentci/chat'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},
      body:JSON.stringify({message:text,history:_acAskHist.slice(0,-1)})});
    const b=await r.json();
    document.getElementById('acaskpending')?.remove();
    acAskAdd('assistant',b.reply||'(no answer)');
  }catch(e){
    document.getElementById('acaskpending')?.remove();
    acAskAdd('assistant','I could not reach the gateway: '+e.message);
  }
  _acAskBusy=false; $('acasksend').textContent='ask';
}

async function acAct(action,task_id){
  const msg=$('acmsg'); msg.textContent='working…';
  try{
    const res=await fetch(acUrl('/_dash/agentci/action'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},
      body:JSON.stringify(task_id?{action,task_id}:{action})});
    const b=await res.json();
    msg.textContent=(res.ok?'started: ':'refused: ')+(b.detail||JSON.stringify(b));
    msg.className='acmsg '+(res.ok?'s-ok':'s-warn');
  }catch(e){ msg.textContent='request failed: '+e; msg.className='acmsg s-bad' }
  _acSig='';                       // force a redraw on the next poll
  setTimeout(()=>PAGES.agentci.update(),700);
}
function acBtn(label,action,task_id,warn){
  return `<button class="btn${warn?' warn':''}" onclick="acAct('${action}'`+
         (task_id?`,'${acEsc(task_id)}'`:'')+`)">${label}</button>`;
}

function acStepper(st){
  const a=st.active_run;
  if(!a||!AC_STAGES.includes(a.status))return '';
  const i=AC_STAGES.indexOf(a.status);
  return AC_STAGES.map((s,j)=>
    `<span class="acs ${j<i?'done':(j===i?'now':'')}">${s}</span>`).join('');
}

function acNext(st){
  const g=st.suggestion; if(!g)return '';
  const cls={running:'run',human_required:'warn',error:'bad',stale:'warn'}[g.kind]||'ok';
  const link=g.link?` <a href="${acUrl('/_dash/agentci/human_required')}" target="_blank">full report →</a>`:'';
  // name each blocker with its command, so the fix can start here rather than
  // in a report the reader has to go find
  const det=(g.detail||[]).map(d=>
    `<div class="acblk"><span class="mono ${d.result==='TIMEOUT'?'s-warn':'s-bad'}">`+
    `${acEsc(d.result)}</span> <b>${acEsc(d.check_id)}</b>`+
    (d.error?`<div class="acerr mono">${acEsc(d.error)}</div>`:'')+
    `<div class="faint mono wrap">${acEsc(d.command)}</div></div>`).join('');
  // the required action, when the pipeline has worked out what a person must
  // change before a re-run can help
  const r=g.required||null;
  const steps=r&&r.steps&&r.steps.length?`<ol class="acsteps">${r.steps.map(x=>`<li>${acEsc(x)}</li>`).join('')}</ol>`:'';
  const why=r&&r.why?`<div class="faint">${acEsc(r.why)}</div>`:'';
  const rr=r?`<div class="faint">Does a plain re-run help? <b>${acEsc(r.rerun_helps||'')}</b></div>`:'';
  return `<div class="acnext ${cls}"><b>${r?'Required action':'Next'}</b> ${acEsc(g.text)}${link}${why}${steps}${rr}${det}</div>`;
}

function acButtons(st){
  const a=st.active_run,busy=a&&!st.active_stale,g=st.suggestion||{};
  const b=[];
  if(busy){ b.push(acBtn('■ stop','stop',null,1)) }
  else{
    if(g.action==='run'&&g.task_id) b.push(acBtn('▶ run '+acEsc(g.task_id),'run',g.task_id));
    if(a&&st.active_stale) b.push(acBtn('⟲ resume','resume'));
    b.push(acBtn('▶ next eligible','next'));
    b.push(acBtn('▶▶ auto (all)','auto'));
  }
  if(st.stop_requested) b.push('<span class="chip warn">STOP requested</span>');
  return b.join('');
}

function acProgress(st){
  const t=st.tasks||[]; if(!t.length)return '';
  const a=st.active_run;
  const n={PASSED:0,ELIGIBLE:0,BLOCKED:0};
  t.forEach(x=>{n[x.state]=(n[x.state]||0)+1});
  const running=a?1:0, passed=n.PASSED||0, total=t.length;
  const pct=Math.round(100*passed/total);
  const seg=(cnt,cls)=>cnt?`<span class="acpseg ${cls}" style="flex:${cnt}"></span>`:'';
  return `<div class="acpbar">${seg(passed,'p')}${seg(running,'r')}`+
    `${seg((n.ELIGIBLE||0)-running,'e')}${seg(n.BLOCKED||0,'b')}</div>`+
    `<div class="acplbl"><b>${passed}/${total} passed (${pct}%)</b>`+
    (a?` · <span class="s-acc">1 running (${acEsc(a.task_id)})</span>`:'')+
    ` · ${(n.ELIGIBLE||0)-running} eligible · ${n.BLOCKED||0} blocked</div>`;
}

function acChain(st){
  // the journey in DEPENDENCY order — the table below sorts by state, which
  // scrambles the actual path through the work
  const t=st.tasks||[]; if(!t.length)return '';
  const by={}; t.forEach(x=>by[x.id]=x);
  const seen=new Set(), order=[];
  const visit=id=>{ if(seen.has(id)||!by[id])return; seen.add(id);
    (by[id].depends_on||[]).forEach(visit); order.push(by[id]); };
  t.map(x=>x.id).sort().forEach(visit);
  const a=st.active_run, esc=st.escalation;
  return '<div class="acchain">'+order.map(x=>{
    let cls='b', ico='○';
    if(x.state==='PASSED'){cls='p';ico='✓'}
    else if(a&&x.id===a.task_id){cls='r';ico='▶'}
    else if(esc&&esc.alive&&x.id===esc.task_id){cls='r';ico='☁'}
    else if(x.state==='ELIGIBLE'){cls='e';ico='◌'}
    return `<span class="acch ${cls}" title="${acEsc(x.title)} [${acEsc(x.state)}] — click for the task page" `+
           `onclick="acOpenTask('${acEsc(x.id)}')">`+
           `${ico} ${acEsc(x.id.replace('TASK-',''))}</span>`;
  }).join('<span class="faint">→</span>')+'</div>';
}

function acActivity(st){
  const esc=st.escalation;
  if(esc&&esc.alive){
    const lines=(esc.log_tail&&esc.log_tail.length)?esc.log_tail
      :['(waiting for Claude\'s first streamed event…)'];
    return `<div class="acactbox" style="border-left-color:var(--purple)">`+
      `<div><span class="dim">Claude is working ${acEsc(esc.task_id)} — live:</span></div>`+
      `<div class="acactlog mono">`+lines.map(l=>acEsc(l)).join('<br>')+`</div></div>`;
  }
  const a=st.active_run, act=st.activity;
  if(!a||!act)return '';
  let h='<div class="acactbox">';
  if(act.files_changed){
    const more=act.files_changed>act.files.length?` … +${act.files_changed-act.files.length} more`:'';
    h+=`<div><span class="dim">✎ ${act.files_changed} file${act.files_changed!==1?'s':''} changing:</span> `+
       `<span class="mono wrap">${act.files.map(acEsc).join(', ')}${more}</span></div>`;
  }
  if(act.log&&act.log.length){
    h+=`<div class="acactlog mono">`+
       act.log.slice(-6).map(l=>acEsc(l)).join('<br>')+`</div>`;
  }
  return h+'</div>';
}

function acGates(st){
  const r=st.active_run||st.last_finished;
  const v=(r&&r.validation_results)||[];
  if(!v.length)return '<span class="dim">no validation yet</span>';
  return '<table>'+v.map(c=>{
    const cls=c.result==='PASS'?'s-ok':(c.result==='TIMEOUT'?'s-warn':'s-bad');
    return `<tr><td class="mono ${cls}">${c.result==='PASS'?'✓':'✗'} ${acEsc(c.check_id)}</td>`+
      `<td class="dim mono wrap">${acEsc(c.command||'')}</td>`+
      `<td class="num dim">${c.duration_seconds!=null?c.duration_seconds+'s':''}</td>`+
      `<td class="dim">${c.required?'required':'optional'}</td></tr>`;
  }).join('')+'</table>';
}

function acFinalizer(x){
  // who actually got this task over the line: the local builder/reviewer, or
  // the Claude Code escalation that runs after max_attempts. Validation stays
  // the only completion authority either way.
  const att = x.attempts?`<span class="dim"> ${x.attempts} att</span>`:'';
  if(x.finalized_by==='claude') return `<span class="s-warn">Claude</span>${att}`;
  if(x.finalized_by==='local')  return `<span class="s-ok">local</span>${att}`;
  if(x.escalations)             return `<span class="s-warn">Claude ran</span>${att}`;
  return att;
}

/* The Tasks table's own state filter. The Stages table's filter lists only the
   states of tasks that have RUN, so ELIGIBLE and BLOCKED -- the ones a reader
   asks for ("what is waiting?") -- could never appear in it (2026-09-11). */
function acTaskFLoad(){
  try{ const f=JSON.parse(localStorage.getItem('acTaskF')||'null');
       if(Array.isArray(f)) return f; }catch(e){}
  return [];
}
let _acTaskF=acTaskFLoad();
function acTaskRedraw(){
  // from the status we already hold: waiting for the next 3 s poll left the
  // table showing every row while the reader had just ticked a state
  if(_acStatus) acSet('actasks',acTasks(_acStatus));
  else if(page==='agentci'&&D) PAGES.agentci.update();
}
function acTaskToggle(v,on){
  const s=new Set(_acTaskF); if(on)s.add(v); else s.delete(v);
  _acTaskF=[...s];
  try{localStorage.setItem('acTaskF',JSON.stringify(_acTaskF))}catch(e){}
  acTaskRedraw();
}
function acTaskClear(){
  _acTaskF=[];
  try{localStorage.setItem('acTaskF','[]')}catch(e){}
  acTaskRedraw();
}
// the same <details> + checkboxes control as the Stages filter, its own state
function acTaskMenu(states){
  const el=$('acts-state'); if(!el) return;
  const sel=new Set(_acTaskF);
  const all=Array.from(new Set(states.concat([...sel])));
  const ord={RUNNING:0,ELIGIBLE:1,BLOCKED:2,PASSED:3};
  all.sort((a,b)=>(ord[a]??9)-(ord[b]??9)||String(a).localeCompare(b));
  const sum=!sel.size?'state: all':sel.size<=2?`state: ${[...sel].join(', ')}`:`state: ${sel.size} selected`;
  const html=`<summary class="mxfs${sel.size?' on':''}">${acEsc(sum)} ▾</summary><div class="mxmsp">`+
    all.map(v=>`<label><input type="checkbox" value="${acEsc(v)}"${sel.has(v)?' checked':''}`+
      ` onchange="acTaskToggle(this.value,this.checked)"> `+
      `<span class="mxs ${acEsc(v)}">${acEsc(v)}</span></label>`).join('')+'</div>';
  if(el._html===html) return;
  if(el.open){ const s=el.querySelector('summary');
    if(s){ s.textContent=sum+' ▾'; s.className='mxfs'+(sel.size?' on':''); } return; }
  el.innerHTML=html; el._html=html;
}
function acTasks(st){
  if(st.tasks_error)return `<div class="s-bad wrap">${acEsc(st.tasks_error)}</div>`;
  const t=st.tasks||[];
  if(!t.length)return '<span class="dim">no tasks defined</span>';
  const runId=st.active_run&&st.active_run.task_id;
  const order={RUNNING:0,ELIGIBLE:1,BLOCKED:2,PASSED:3};
  const all=t.map(x=>({...x,state:x.id===runId?'RUNNING':x.state}))
    .sort((a,b)=>(order[a.state]??4)-(order[b.state]??4)||a.id.localeCompare(b.id));
  acTaskMenu(all.map(x=>x.state));
  const fs=new Set(_acTaskF);
  const rows=fs.size?all.filter(x=>fs.has(x.state)):all;
  $('actn').textContent=fs.size?`${rows.length} of ${all.length}`:all.length;
  const cl=$('actsx'); if(cl)cl.hidden=!fs.size;
  if(!rows.length)return '<span class="dim">no task in this state</span>';
  return '<table>'+rows.map(x=>{
    const cls={PASSED:'s-ok',ELIGIBLE:'s-acc',BLOCKED:'faint',RUNNING:'s-warn'}[x.state]||'';
    const mark=x.state==='RUNNING'?'▶ ':'';
    return `<tr class="acrow" title="click for the task page" `+
      `onclick="acOpenTask('${acEsc(x.id)}')"><td class="mono ${cls}">${mark}${acEsc(x.state)}</td>`+
      `<td class="mono acid">${acEsc(x.id)}</td><td class="wrap">${acEsc(x.title)}</td>`+
      `<td class="dim mono">${(x.depends_on||[]).map(acEsc).join(', ')}</td>`+
      `<td class="mono">${acFinalizer(x)}</td></tr>`;
  }).join('')+'</table>';
}

let _acBriefing = null;

async function acFetchBriefing(){
  if(_acBriefing !== null) return _acBriefing;
  const r = await fetch(acUrl('/_dash/agentci/briefing'), {cache:'no-store'});
  _acBriefing = await r.text();
  return _acBriefing;
}

async function acToggleBriefing(){
  const body = $('acbriefbody'), btn = $('acbrieftoggle');
  if(!body.hidden){ body.hidden = true; btn.textContent = 'show'; return }
  body.textContent = 'loading…'; body.hidden = false; btn.textContent = 'hide';
  body.textContent = (await acFetchBriefing()) || '(agent-ci is not running)';
}

async function acCopyBriefing(){
  const msg = $('acbriefmsg');
  const text = await acFetchBriefing();
  if(!text){ msg.textContent = 'agent-ci is not running'; return }
  try{
    await navigator.clipboard.writeText(text);
    msg.textContent = `copied ${text.length.toLocaleString()} chars`;
  }catch(e){
    // clipboard needs a secure context; fall back to selecting the text
    const body = $('acbriefbody');
    body.hidden = false; body.textContent = text; $('acbrieftoggle').textContent = 'hide';
    const r = document.createRange(); r.selectNodeContents(body);
    const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
    msg.textContent = 'selected — press Ctrl+C';
  }
  setTimeout(()=>{ msg.textContent = '' }, 4000);
}

let _acRoles=null, _acModels=null;
async function acLoadRoles(){
  try{
    if(!_acModels){
      const m=await(await fetch('/v1/models',{cache:'no-store'})).json();
      _acModels=(m.data||[]).map(x=>x.id).filter(x=>!x.includes('embedding'));
    }
    _acRoles=await(await fetch(acUrl('/_dash/agentci/roles'),{cache:'no-store'})).json();
  }catch(e){}
  acRenderRoles();
}
function acRenderRoles(){
  const el=$('acroles'); if(!el||!_acRoles||!_acModels)return;
  if(el.dataset.open!=='1'){ // collapsed summary line
    el.innerHTML=`<div class="acrolesbar"><span class="dim">model roles</span> `+
      ['builder','reviewer','test_audit'].map(r=>
        `<span class="mono">${r.replace('test_audit','auditor')}: <b>${acEsc(_acRoles[r]||'off')}</b></span>`).join(' · ')+
      ` <button class="btn" onclick="$('acroles').dataset.open='1';acRenderRoles()">change</button></div>`;
    return;
  }
  const sel=r=>{
    const opts=(r==='test_audit'?['',..._acModels]:_acModels).map(m=>
      `<option value="${acEsc(m)}"${m===(_acRoles[r]||'')?' selected':''}>${acEsc(m||'(off)')}</option>`).join('');
    return `<label class="acrole">${r.replace('test_audit','auditor')}
      <select id="acrole_${r}" class="inp">${opts}</select></label>`;
  };
  el.innerHTML=`<div class="acrolesbar open">`+
    ['builder','reviewer','test_audit'].map(sel).join('')+
    `<button class="btn" onclick="acApplyRoles()">apply</button>`+
    `<button class="btn" onclick="$('acroles').dataset.open='0';acRenderRoles()">cancel</button>`+
    `<span id="acrolemsg" class="dim"></span></div>`+
    `<div class="faint" style="font-size:11px;margin:4px 0 0">applies when the NEXT run starts — a running attempt keeps its models</div>`;
}
async function acApplyRoles(){
  const body={};
  for(const r of ['builder','reviewer','test_audit']){
    const v=document.getElementById('acrole_'+r).value;
    if(v!==(_acRoles[r]||'')) body[r]=v||'';
  }
  const msg=$('acrolemsg');
  if(!Object.keys(body).length){msg.textContent='no changes';return}
  try{
    const res=await fetch(acUrl('/_dash/agentci/roles'),{method:'POST',
      headers:{'Content-Type':'application/json','X-Gateway-Token':TOK},body:JSON.stringify(body)});
    const b=await res.json();
    msg.textContent=b.detail||JSON.stringify(b);
    _acRoles=null; $('acroles').dataset.open='0';
    setTimeout(acLoadRoles,600);
  }catch(e){msg.textContent='failed: '+e}
}

/* ---------- agent-ci transcript ---------- */
const AC_WHO={builder:{cls:'b',ini:'B',name:'Builder'},
              reviewer:{cls:'r',ini:'R',name:'Reviewer'},
              supervisor:{cls:'s',ini:'S',name:'Supervisor'},
              validator:{cls:'s',ini:'V',name:'Validator'},
              human:{cls:'s',ini:'H',name:'You'}};
let _acOpen={};

function acOffline(){
  // Every panel below remembers the markup it last showed -- acSet by string,
  // the transcript by _acSig -- so writing this notice straight into them
  // would outlive the outage: agent-ci coming back with the state it went
  // down in would render markup equal to what the cache still claims is on
  // screen, and the panel would sit on "not running" forever. Go through the
  // same door the renderer uses, and drop the transcript's signature.
  acSet('acbar','<span class="chip">agent-ci not running</span>');
  ['acnext','acstep','acact','acbtns'].forEach(i=>acSet(i,''));
  const m=$('acmsg'); if(m)m.innerHTML='';
  ['acgates','actasks'].forEach(i=>acSet(i,'<span class="dim">—</span>'));
  $('accnt').textContent='';
  _acSig='';
  $('acchat').innerHTML='<div class="dim">Start it with '+
    '<code class="mono">agent-ci dashboard</code> to see the Builder/Reviewer exchange here.</div>';
}

function acEsc(t){return String(t==null?'':t).replace(/[&<>"]/g,c=>(
  {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}

let _acTok=null, _acTokAt=0;
async function acTokens(){
  if(Date.now()-_acTokAt<30000 && _acTok) return _acTok;   // 30s cache
  try{ _acTok=await(await fetch(acUrl('/_dash/agentci/tokens'),{cache:'no-store'})).json();
       _acTokAt=Date.now(); }catch(e){}
  return _acTok;
}
function fmtTok(n){return n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e3?(n/1e3).toFixed(0)+'K':''+n}
async function acRenderTokens(st){
  const t=await acTokens(); const el=$('actok'); if(!el)return;
  if(!t||!t.rows){el.innerHTML='';return}
  const l=t.by_source.local, x=t.by_source.external;
  let h='<span class="dim">tokens</span> ';
  if(l) h+=`local ${fmtTok(l.total_tokens)} <span class="faint">(${l.calls} calls)</span>`;
  if(x) h+=` · <span class="s-acc">Claude ${fmtTok(x.total_tokens)} `+
        `<b>$${x.cost_usd.toFixed(2)}</b></span> <span class="faint">(${x.calls} escalations)</span>`;
  // the task on screen, not just the lifetime totals
  const r=(st&&(st.active_run||st.last_finished));
  const bt=r&&t.by_task&&t.by_task[r.task_id];
  if(bt){
    h+=` <span class="faint">|</span> <span class="dim">${acEsc(r.task_id)}:</span> `+
       `${fmtTok(bt.local.total_tokens)} local`;
    if(bt.external.calls) h+=` · <span class="s-acc">${fmtTok(bt.external.total_tokens)} Claude `+
       `$${bt.external.cost_usd.toFixed(2)}</span>`;
  }
  el.innerHTML=h;
}

function acBar(st){
  const a=st.active_run,l=st.last_finished,r=a||l;
  const models=`<span class="dim mono">builder ${acEsc(st.builder_model)} · reviewer ${acEsc(st.reviewer_model)}</span>`;
  const esc=st.escalation;
  if(esc&&esc.alive){
    const since=(esc.started_at||'').slice(11,19);
    return `<span class="chip" style="color:var(--purple);border-color:#4a3f6b">ESCALATED</span>`+
      `<span><b>${acEsc(esc.task_id)}</b> <span class="dim">· Claude working headless</span></span>`+
      `<span class="dim">shot ${esc.attempt_no} of ${esc.cap} · since ${since} UTC</span>`+models;
  }
  if(!r){return '<span class="chip">IDLE — no runs yet</span>'+models}
  const now=new Date(st.now);
  let time='';
  if(a){
    time=`· ${acDur((now-new Date(a.started_at))/1000)} elapsed`;
  }else{
    time=`· took ${acDur((new Date(l.updated_at)-new Date(l.started_at))/1000)}`;
  }
  const cls=a?(st.active_stale?'warn':'acc')
             :({PASSED:'ok',HUMAN_REQUIRED:'warn',FAILED:'bad'}[r.status]||'');
  const label=a?(st.active_stale?'STALE':'RUNNING'):r.status;
  const stage=(a&&AC_STAGE_LABEL[a.status])?` <span class="dim">(${AC_STAGE_LABEL[a.status]})</span>`:'';
  return `<span class="chip ${cls}">${acEsc(label)}</span>`+
         `<span><b>${acEsc(r.task_id)}</b>${stage}</span>`+
         `<span class="dim">attempt ${r.attempt}${a?'':' of '+r.attempt}</span>`+
         `<span class="dim">${time}</span>`+models;
}

function acIssues(d){
  if(!d)return '';
  const out=[];
  (d.blocking_issues||[]).forEach(i=>out.push(
    `<div class="acissue"><b>${acEsc(i.severity||'blocking')}</b> ${acEsc(i.problem||i.description||'')}</div>`));
  (d.non_blocking_issues||[]).forEach(i=>out.push(
    `<div class="acissue minor"><b>${acEsc(i.severity||'minor')}</b> ${acEsc(i.problem||i.description||'')}</div>`));
  (d.repair_instructions||[]).forEach(i=>out.push(
    `<div class="acissue minor">→ ${acEsc(i)}</div>`));
  return out.join('');
}

function acChecks(d){
  if(!d||!d.results)return '';
  return d.results.map(r=>{
    const c=r.result==='PASS'?'s-ok':(r.result==='TIMEOUT'?'s-warn':'s-bad');
    return `<span class="acchk ${c}">${r.result==='PASS'?'✓':'✗'} ${acEsc(r.check_id)}</span>`;
  }).join('');
}

async function acToggle(runId,file,id){
  const el=$(id); if(!el)return;
  if(_acOpen[id]){el.innerHTML='';_acOpen[id]=false;return}
  el.innerHTML='<div class="dim">loading…</div>';
  const t=await(await fetch(acUrl(`/_dash/agentci/transcript/body?run_id=${encodeURIComponent(runId)}`+
                            `&file=${encodeURIComponent(file)}`),{cache:'no-store'})).text();
  el.innerHTML=`<pre class="acbody">${acEsc(t||'(empty)')}</pre>`;
  _acOpen[id]=true;
}

function acRow(r,runId){
  const who=AC_WHO[r.from]||AC_WHO.supervisor;
  // validator and final outcome are centred: neither is one model talking to another
  if(r.kind==='validation'){
    return `<div class="acrow mid"><div class="acval">`+
           `<span class="dim">validator</span>${acChecks(r.detail)}</div></div>`;
  }
  if(r.kind==='outcome'){
    const cls=r.summary.indexOf('PASSED')===0?'s-ok':'s-warn';
    return `<div class="acrow mid"><div class="acout ${cls}">${acEsc(r.summary)}</div></div>`;
  }
  const right=(r.from==='reviewer');
  const bodyId=`acb${r.seq}`;
  const more=r.body_file
    ? `<button class="acmore" onclick="acToggle('${acEsc(runId)}','${acEsc(r.body_file)}','${bodyId}')">show ${acEsc(r.kind)}</button>`
    : '';
  return `<div class="acrow ${right?'right':''}">`+
    `<div class="acav ${who.cls}">${who.ini}</div>`+
    `<div class="acbub"><div class="acwho"><span>${who.name} → ${acEsc(r.to)}</span>`+
    `<span class="faint">${acEsc((r.timestamp||'').slice(11,19))}</span>${more}</div>`+
    `<div class="acsum">${acEsc(r.summary)}</div>${acIssues(r.detail)}`+
    `<div id="${bodyId}"></div></div></div>`;
}

let _acSig='';
// Rewriting a panel's innerHTML throws away whatever the reader was doing
// inside it, and the poll below rewrote all of them every 3 s whether or not
// anything had changed. On a phone the task chain and the wide tables are
// horizontal scrollers: swiping one to the last task lasted until the next
// tick dragged it back to the first. Write only when the markup actually
// differs -- which on a quiet run is almost never -- and carry the scroll
// offsets across the writes that do happen.
function acSet(id,html){
  const el=$(id); if(!el||el._achtml===html)return;
  const sel='.acchain,table';
  const own=[el.scrollLeft,el.scrollTop];
  const inner=[...el.querySelectorAll(sel)].map(n=>[n.scrollLeft,n.scrollTop]);
  el.innerHTML=html; el._achtml=html;
  el.scrollLeft=own[0]; el.scrollTop=own[1];
  el.querySelectorAll(sel).forEach((n,i)=>{const p=inner[i];
    if(p){n.scrollLeft=p[0];n.scrollTop=p[1]}});
}
/* ---------- the stage matrix: one row per task, one column per stage ------- */
/* Jenkins' stage view answers "which step is slow and which step broke" at a
   glance, and nothing here did: the chain shows state but no time, the task
   table shows time but no stages. This is that view, plus the two columns a
   Jenkins job never needs -- how the task was RESOLVED (local, escalated, or
   the builder wrote nothing at all) and what is still ahead of the queue. */
let _acMatrix=null, _acMatrixAt=0, _acMxSort={k:'id',d:1};
/* The filters survive a reload: they are the reader's own view of the table,
   and a page that forgets them on every visit gets them re-typed on every visit. */
function acMxLoad(){
  try{ const f=JSON.parse(localStorage.getItem('acMxF')||'null');
       if(f) return {q:String(f.q||''),state:[].concat(f.state||[]),res:[].concat(f.res||[])}; }catch(e){}
  return {q:'',state:[],res:[]};
}
function acMxSave(){ try{ localStorage.setItem('acMxF',JSON.stringify(_acMxF)); }catch(e){} }
let _acMxF=acMxLoad();

function acFmtDur(sec){
  if(!sec) return '';
  if(sec < 60) return Math.round(sec)+'s';
  if(sec < 3600) return (sec/60).toFixed(1)+'m';
  return (sec/3600).toFixed(1)+'h';
}
/* A column is read DOWN, so its unit has to be the same all the way down.
   Switching per value (2.1m next to 1.3h) is what a log line does, and it
   forces arithmetic on every comparison -- which is the one thing this table
   exists to remove. One unit per column, chosen from that column's largest
   value, named once in the header. */
/* Spelled `min` and `hr`, never `m` and `h`. This table carries durations AND
   token counts, where M means millions -- so a single-letter `m` next to a
   `2.6M` is read as millions by anyone scanning, and was. Case is not a safe
   way to tell two units apart. */
function acUnitFor(max){
  if(!max) return {div:1, sfx:'', dp:0};
  if(max < 90) return {div:1, sfx:'sec', dp:0};
  if(max < 5400) return {div:60, sfx:'min', dp:1};
  return {div:3600, sfx:'hr', dp:1};
}
function acTok(n){
  if(!n) return '';
  if(n >= 1e6) return (n/1e6).toFixed(1)+'M tok';
  if(n >= 1e3) return Math.round(n/1e3)+'k tok';
  return n+' tok';
}
function acInUnit(sec,u){
  if(!sec) return '';
  return (sec/u.div).toFixed(u.dp);
}
/* Cell shading is RELATIVE TO THE COLUMN, not to the row: stages have wildly
   different natural costs (a review is ~1 min, a gate ~14), so one global
   scale would paint every gate red and every review white and say nothing. */
function acHeat(v,max){
  if(!v||!max) return '';
  const r=v/max;
  return r>=.75?' mx-hot':r>=.45?' mx-warm':r>=.15?' mx-mild':'';
}
async function acLoadMatrix(force){
  if(!force && _acMatrix && Date.now()-_acMatrixAt<15000) return;
  // Keep the last good answer. The endpoint intermittently answers 200 with an
  // EMPTY matrix (one poll in five while runs rewrite their state), and a
  // failed fetch used to null it outright -- either way the whole table and its
  // filter bar vanished and came back a poll later, which reads as the page
  // breaking (2026-09-12).
  try{
    const res=await fetch(acUrl('/_dash/agentci/matrix'),{cache:'no-store'});
    const fresh=res.ok?await res.json():null;   // 504/502 carry no table
    if(fresh && !fresh.offline && (fresh.tasks||[]).length){ _acMatrix=fresh; _acMatrixAt=Date.now(); }
    else if(!_acMatrix && fresh && !fresh.offline){ _acMatrix=fresh; }  // nothing better yet
  }catch(e){ if(!_acMatrix) _acMatrix=null; }   // a live table survives a blip
  acRenderMatrix();
}
function acMxFilter(field,v){ _acMxF[field]=v; acMxSave(); acRenderMatrix(); }
// status and resolution are SETS: "show me FAILED and HUMAN_REQUIRED" is one
// question, and a single-choice select made it two
function acMxToggle(field,v,on){
  const s=new Set(_acMxF[field]); if(on)s.add(v); else s.delete(v);
  _acMxF[field]=[...s]; acMxSave(); acRenderMatrix(); }
function acMxClear(){ _acMxF={q:'',state:[],res:[]}; acMxSave();
  const e=$('mxq'); if(e)e.value='';
  document.querySelectorAll('.mxms input[type=checkbox]').forEach(c=>{c.checked=false;});
  acRenderMatrix(); }
/* The filter bar is built ONCE and then only patched. It used to be part of the
   table's html, so the 1 s live clock rebuilt it with the table: the search box
   lost focus mid-word and an open select snapped shut. */
function acMxControls(states,reses,n,total){
  const host=$('acmatrix'); if(!host) return;
  if(!$('mxbody')){
    host.innerHTML=`<div class="mxf" id="mxctl">
      <input id="mxq" class="mxfi" type="search" placeholder="filter task or title…"
             oninput="acMxFilter('q',this.value)">
      <details class="mxms" id="mxms-state"></details>
      <details class="mxms" id="mxms-res"></details>
      <span class="dim mxcount" id="mxcount"></span>
      <button class="btn ghost mxfx" id="mxfx" onclick="acMxClear()" hidden>clear</button>
    </div><div id="mxbody"></div>`;
    host._achtml=null;
    $('mxq').value=_acMxF.q||'';
  }
  acMxMenu('mxms-state','state','status',states);
  acMxMenu('mxms-res','res','resolution',reses);
  $('mxcount').textContent=`${n} of ${total}`;
  $('mxfx').hidden=!(_acMxF.q||_acMxF.state.length||_acMxF.res.length);
}
// One multi-select: a <details> whose panel lists checkboxes. Rebuilt only when
// its options or selection change, and never while it is open.
function acMxMenu(id,field,label,opts){
  const el=$(id); if(!el) return;
  const sel=new Set(_acMxF[field]);
  // a selection that is no longer among the options still filters, so it stays listed
  const all=Array.from(new Set(opts.concat([...sel]))).sort();
  const sum=!sel.size?`${label}: all`:sel.size<=2?`${label}: ${[...sel].join(', ')}`:`${label}: ${sel.size} selected`;
  const html=`<summary class="mxfs${sel.size?' on':''}">${acEsc(sum)} ▾</summary><div class="mxmsp">`+
    all.map(v=>`<label><input type="checkbox" value="${acEsc(v)}"${sel.has(v)?' checked':''}`+
      ` onchange="acMxToggle('${field}',this.value,this.checked)"> `+
      `<span${field==='state'?` class="mxs ${acEsc(v)}"`:''}>${acEsc(v)}</span></label>`).join('')+
    (all.length?'':'<div class="dim">nothing to filter</div>')+'</div>';
  if(el._html===html) return;
  if(el.open){ // keep the open panel; only the summary may change under the reader
    const s=el.querySelector('summary');
    if(s){ s.textContent=sum+' ▾'; s.className='mxfs'+(sel.size?' on':''); }
    return;
  }
  el.innerHTML=html; el._html=html;
}
document.addEventListener('click',e=>{
  document.querySelectorAll('.mxms[open]').forEach(dt=>{ if(!dt.contains(e.target)) dt.open=false; });
});
// the one moving number on the page, written in place
function acMxTick(){
  const now=Date.now()/1000;
  document.querySelectorAll('#mxbody .mxlive').forEach(td=>{
    const secs=Math.max(0,Math.floor(now-Number(td.dataset.since||now)));
    const s=td.querySelector('.mxlt'), txt=acFmtDur(secs)||'0s';
    if(s&&s.textContent!==txt){ s.textContent=txt; td.title='running for '+txt; }
  });
}
/* Rewrite only what changed. Replacing the whole table, even through acSet,
   throws away the row the browser anchors the scroll position to, so when
   anything above the table grew, the page jumped under the reader. Unchanged
   rows now stay the same DOM nodes and a changed row is swapped alone; the full
   rebuild is kept for when the columns or the set of rows change. */
function acMxWrite(h,rowsH){
  const body=$('mxbody'); if(!body) return;
  const tb=body.querySelector('table.mx tbody');
  const foot=h.slice(h.indexOf('<tfoot>'));
  const shape=rowsH.map(x=>x[0]).join('|')+'#'+h.split('<tbody>')[0];
  if(!tb||body._shape!==shape||tb.children.length!==rowsH.length){
    acSet('mxbody',h); body._shape=shape; body._rows=rowsH.map(x=>x[1]); body._foot=foot;
    acMxTick(); return;
  }
  rowsH.forEach(([id,html],i)=>{
    if(body._rows[i]===html) return;
    const t=document.createElement('tbody'); t.innerHTML=html;
    tb.children[i].replaceWith(t.firstElementChild); body._rows[i]=html;
  });
  const tf=body.querySelector('table.mx tfoot');
  if(tf&&body._foot!==foot){
    const t=document.createElement('table'); t.innerHTML=foot.replace('</table></div>','');
    tf.replaceWith(t.querySelector('tfoot')); body._foot=foot;
  }
  body._achtml=h;
  acMxTick();
}
function acMxSort(k){
  _acMxSort = (_acMxSort.k===k) ? {k:k,d:-_acMxSort.d} : {k:k,d:(k==='id'?1:-1)};
  acRenderMatrix();
}
function acRenderMatrix(){
  const el=$('acmatrix'); if(!el) return;
  const m=_acMatrix;
  if(!m||!m.tasks||!m.tasks.length){
    // only when nothing has EVER loaded: a table already on screen is never
    // replaced by this message
    if(!$('mxbody')) acSet('acmatrix','<div class="idle">no task history yet</div>');
    return;
  }
  const stages=m.stages||[];
  const all=m.tasks.slice();
  // the filters run BEFORE the column maxima, so heat and averages describe
  // what is actually on screen rather than a table the reader cannot see
  const q=(_acMxF.q||'').toLowerCase();
  const fs=new Set(_acMxF.state), fr=new Set(_acMxF.res);
  const rows=all.filter(r=>
    (!q || r.id.toLowerCase().includes(q) || (r.title||'').toLowerCase().includes(q)) &&
    (!fs.size || fs.has(r.state)) &&
    (!fr.size || fr.has(r.resolution||'')));
  const states=Array.from(new Set(all.map(r=>r.state))).sort();
  const reses=Array.from(new Set(all.map(r=>r.resolution).filter(Boolean))).sort();
  acMxControls(states,reses,rows.length,all.length);
  if(!rows.length){
    acSet('mxbody','<div class="idle">no task matches this filter</div>'); return;
  }
  // column maxima drive the heat, and the averages under the header
  const val=(r,k)=> k==='gate'?r.gate : k==='escalation'?r.escalation : (r.stages&&r.stages[k])||0;
  const mx={}, avg={}, unit={};
  stages.forEach(k=>{
    const vals=rows.map(r=>val(r,k)).filter(v=>v>0);
    mx[k]=vals.length?Math.max.apply(null,vals):0;
    avg[k]=vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:0;
    unit[k]=acUnitFor(mx[k]);
  });
  const totMax=Math.max.apply(null,rows.map(r=>r.total||0).concat([0]));
  const totUnit=acUnitFor(totMax);
  const S=_acMxSort;
  rows.sort((a,b)=>{
    let x,y;
    if(S.k==='id'){ // numeric, so 7.2 sorts before 7.11
      const n=v=>(v.id.match(/\d+/g)||[]).map(Number);
      const A=n(a),B=n(b);
      for(let i=0;i<Math.max(A.length,B.length);i++){
        if((A[i]||0)!==(B[i]||0)) return ((A[i]||0)-(B[i]||0))*S.d;
      }
      return 0;
    }
    if(S.k==='total'){x=a.total;y=b.total}
    else if(S.k==='tokens'){x=(a.tokens||{}).total||0;y=(b.tokens||{}).total||0}
    else if(S.k==='cost'){x=(a.tokens||{}).cost_usd||0;y=(b.tokens||{}).cost_usd||0}
    else if(S.k==='state'){x=a.state;y=b.state}
    else {x=val(a,S.k);y=val(b,S.k)}
    return (x<y?-1:x>y?1:0)*S.d;
  });
  const th=k=>`<th class="num mxh" onclick="acMxSort('${k}')" title="sort by ${k} — every value in this column is in ${unit[k].sfx||'seconds'}">`+
             `${k}${unit[k].sfx?' <span class="mxu">('+unit[k].sfx+')</span>':''}`+
             `<div class="mxavg">${avg[k]?'avg '+acInUnit(avg[k],unit[k]):''}</div></th>`;
  let h='<div class="mxwrap"><table class="mx"><thead><tr>'+
        `<th class="mxh" onclick="acMxSort('id')">Task</th>`+
        `<th class="mxh" onclick="acMxSort('state')">State</th>`+
        `<th>Resolution</th>`+
        stages.map(th).join('')+
        `<th class="num mxh" onclick="acMxSort('total')">Total`+
        `${totUnit.sfx?' <span class="mxu">('+totUnit.sfx+')</span>':''}`+
        `<div class="mxavg">per task</div></th>`+
        `<th class="num mxh" onclick="acMxSort('tokens')">Tokens<div class="mxavg">local + strong</div></th>`+
        `<th class="num mxh" onclick="acMxSort('cost')">Cost<div class="mxavg">strong tier only</div></th>`+
        '</tr></thead><tbody>';
  const rowsH=[];
  rows.forEach(r=>{
    const t=r.tokens||{local:0,external:0,total:0,cost_usd:0,calls:0,external_calls:0};
    const liveStage=(r.live&&r.live.stage)||'';
    const cells=stages.map(k=>{
      const v=val(r,k);
      // The stage a task is IN gets a clock that started when the stage did,
      // not a dash. A finished row reports what each stage cost; a running row
      // used to report nothing, which made the one moving row the only
      // unreadable one.
      if(k===liveStage){
        // The clock is NOT in the html: acMxTick writes it once a second.
        // Written here it changed the html every second, and the whole table
        // was rebuilt every second -- which is what made the page jump.
        return `<td class="num mono mxc mxlive" data-since="${Number(r.live.since)||0}">`+
               `<span class="mxspin"></span><span class="mxlt"></span></td>`;
      }
      // the exact value stays in the tooltip: one unit per column is for
      // scanning, and a reader who wants the precise number should not lose it
      return `<td class="num mono mxc${acHeat(v,mx[k])}"${v?` title="${acFmtDur(v)}"`:''}>`+
             `${v?acInUnit(v,unit[k]):'<span class="faint">·</span>'}</td>`;
    }).join('');
    // the resolution is the whole point of the view, so it is spelled out
    const res=r.resolution==='unaided'
        ? '<span class="mxr ok" title="the builder wrote code and no escalation was ever spent on this task">local, unaided</span>'
      : r.resolution==='escalated'
        ? `<span class="mxr esc" title="the strong tier was used ${r.escalations_used||1}x">escalated${r.escalations_used>1?' ×'+r.escalations_used:''}`+
          `${t.cost_usd?' · $'+t.cost_usd.toFixed(2):''}</span>`
      : r.resolution==='no builder edits'
        ? '<span class="mxr warn" title="the run passed, but the builder made ZERO file edits — the code came from an earlier escalation, not from this build">no builder edits</span>'
      : r.resolution==='local'
        ? '<span class="mxr ok">local</span>' : '<span class="faint">—</span>';
    rowsH.push([r.id,`<tr class="mxrow s-${acEsc(r.state)}" data-id="${acEsc(r.id)}" title="${acEsc(r.title||'')} — click for the task page"`+
       ` onclick="acOpenTask('${acEsc(r.id)}')">`+
       `<td class="mono mxid">${acEsc(r.id.replace('TASK-',''))}</td>`+
       `<td><span class="mxs ${acEsc(r.state)}">${acEsc(r.state)}</span></td>`+
       `<td>${res}</td>${cells}`+
       `<td class="num mono mxtot"${r.total?` title="${acFmtDur(r.total)}"`:''}>`+
       `${r.total?acInUnit(r.total,totUnit):'<span class="faint">·</span>'}</td>`+
       `<td class="num mono dim" title="${fmt(t.local)} local + ${fmt(t.external)} strong tier, over ${t.calls} call(s)">`+
       `${t.total?acTok(t.total):'<span class="faint">·</span>'}</td>`+
       `<td class="num mono ${t.cost_usd?'mxcost':''}" title="${t.cost_usd?('the strong tier, over '+t.external_calls+' call(s). Local inference is billed in electricity, not dollars, so it is not added in here.'):'no strong-tier spend'}">`+
       `${t.cost_usd?'$'+t.cost_usd.toFixed(2):'<span class="faint">·</span>'}</td></tr>`]);
  });
  h+=rowsH.map(x=>x[1]).join('');
  // a column of durations wants its sum: "where did the time go" is the
  // question this table exists for, and per-row numbers do not answer it
  const sum=k=>rows.reduce((a,r)=>a+val(r,k),0);
  const totTime=rows.reduce((a,r)=>a+(r.total||0),0);
  const totTok=rows.reduce((a,r)=>a+((r.tokens||{}).total||0),0);
  const totCost=rows.reduce((a,r)=>a+((r.tokens||{}).cost_usd||0),0);
  h+='</tbody><tfoot><tr class="mxsum">'+
     `<td colspan="3">total${rows.length!==all.length?' (filtered)':''}</td>`+
     stages.map(k=>{const v=sum(k);
       return `<td class="num mono"${v?` title="${acFmtDur(v)}"`:''}>${v?acInUnit(v,unit[k]):''}</td>`;}).join('')+
     `<td class="num mono" title="${acFmtDur(totTime)}">${totTime?acInUnit(totTime,totUnit):''}</td>`+
     `<td class="num mono">${totTok?acTok(totTok):''}</td>`+
     `<td class="num mono mxcost">${totCost?'$'+totCost.toFixed(2):''}</td>`+
     '</tr></tfoot></table></div>';
  // Never innerHTML on the whole table: acMxWrite keeps unchanged rows as the
  // same nodes. Writing directly rebuilt the table on every 3 s poll, so it
  // visibly vanished and came back, and any scroll position went with it.
  acMxWrite(h,rowsH);
}

let _acStatus=null;
function acRender(st,tr){
  _acStatus=st;
  acSet('acbar',acBar(st));
  acSet('acnext',acNext(st));
  acRenderTokens(st);
  acSet('acstep',acStepper(st));
  acSet('acprog',acProgress(st)+acChain(st));
  acSet('acact',acActivity(st));
  // pin the action log to its newest lines: the whole point is what is
  // happening NOW, and a scrollbar that rests at the top hides exactly that
  const _lg=document.querySelector('.acactlog');
  if(_lg)_lg.scrollTop=_lg.scrollHeight;
  acSet('acbtns',acButtons(st));
  // redraw every render (idempotent) so SPA navigation never leaves the bar
  // blank; only FETCH when we don't yet have the data
  if(!_acRoles||!_acModels)acLoadRoles(); else acRenderRoles();
  acSet('acgates',acGates(st));
  acSet('actasks',acTasks(st));
  acLoadMatrix();
  acRenderTranscript(tr);
}

// the transcript of one run: the live one by default, or a run pinned from a
// task page until the reader lets go of it
let _acPinnedRun='';
function acUnpinRun(){ _acPinnedRun=''; _acSig=''; if(page==='agentci')PAGES.agentci.update(); }
async function acShowRun(runId){
  _acPinnedRun=runId; _acSig='';
  if(page==='agentci')await PAGES.agentci.update();
  const t=document.querySelector('#acchat'); if(t)t.scrollIntoView({behavior:'smooth'});
}
function acRenderTranscript(tr){
  const rows=(tr&&tr.rows)||[];
  $('accnt').textContent=(rows.length?`${rows.length} messages`:'')+
    (_acPinnedRun?` · pinned to ${_acPinnedRun.slice(4,19)} `:'');
  const pin=_acPinnedRun?`<div class="acdiv">showing run ${acEsc(_acPinnedRun)} `+
    `<a href="#" onclick="acUnpinRun();return false">back to the live run</a></div>`:'';
  // the poll runs every few seconds; re-rendering unchanged rows would slam
  // shut any diff or prompt the user just expanded
  const sig=`${tr&&tr.run_id}|${rows.length}`;
  if(sig===_acSig)return;
  _acSig=sig; _acOpen={}; _acBriefing=null;
  if(!rows.length){
    $('acchat').innerHTML=pin+'<div class="dim">No transcript for this run yet. '+
      'Runs started before this feature have none.</div>';
    return;
  }
  // newest first: the live end of the conversation belongs at the top,
  // where it is visible without scrolling past every earlier attempt
  let html='',seen=-1;
  [...rows].reverse().forEach(r=>{
    if(r.attempt!==seen){
      seen=r.attempt;
      html+=`<div class="acdiv">attempt ${r.attempt}`+
            (r.attempt>1?' · fresh builder, no memory of earlier attempts':'')+
            (seen!==rows[rows.length-1].attempt?' (earlier)':' · latest')+`</div>`;
    }
    html+=acRow(r,tr.run_id);
  });
  $('acchat').innerHTML=pin+html;
}

const PAGES={
agentci:{title:'agent-ci',
 skel:()=>`<div class="acproj" id="acproj"></div>
   <div class="acask" id="acask">
     <div class="acaskhead"><b>Ask about this project</b>
       <span class="faint">the local model, reading the live state</span>
       <button class="btn" onclick="acAskToggle()" id="acasktoggle">open</button></div>
     <div id="acaskbody" hidden>
       <div id="acasklog" class="acasklog"></div>
       <div class="acaskrow">
         <input id="acaskin" placeholder="how are we doing?" autocomplete="off"
                onkeydown="if(event.key==='Enter')acAsk()">
         <button class="btn" onclick="acAsk()" id="acasksend">ask</button>
       </div>
       <div class="acaskchips">
         <button class="btn" onclick="acAsk('How are we doing right now?')">status</button>
         <button class="btn" onclick="acAsk('What is blocking us and what should I do about it?')">what is blocking us</button>
         <button class="btn" onclick="acAsk('Is anything drifting or repeating that I should worry about?')">anything drifting</button>
       </div>
     </div>
   </div>
   <div class="acbar" id="acbar"></div>
   <div id="acprog"></div>
   <div class="sec mxsec"><div class="mxtitle">Stages
     <span class="dim">— every task, every stage, and how it was resolved</span>
     <button class="btn ghost mxref" onclick="acLoadMatrix(true)">refresh</button></div>
     <div id="acmatrix"><div class="idle">loading…</div></div></div>
   <div id="actask"></div>
   <div id="actok" class="actok"></div>
   <div id="acnext"></div>
   <div class="acbrief">
     <div class="acbriefbar">
       <b>Project briefing</b>
       <span class="dim">a self-contained progress summary — paste it into another
         model to have the state reviewed</span>
       <button class="btn" onclick="acCopyBriefing()">⧉ Copy</button>
       <button class="btn" onclick="acToggleBriefing()" id="acbrieftoggle">show</button>
       <span id="acbriefmsg" class="dim"></span>
     </div>
     <pre id="acbriefbody" hidden></pre>
   </div>
   <div id="acstep" class="acstep"></div>
   <div id="acact"></div>
   <div class="acbtns" id="acbtns"></div>
   <div class="acroles" id="acroles"></div>
   <div id="acmsg" class="acmsg"></div>
   <div class="cols2">
     <div class="sec"><h3>Validation gates</h3><div id="acgates" class="dim">—</div></div>
     <div class="sec"><h3>Tasks <span class="cnt" id="actn"></span></h3>
       <div class="mxf"><details class="mxms" id="acts-state"></details>
         <button class="btn ghost mxfx" id="actsx" onclick="acTaskClear()" hidden>clear</button></div>
       <div id="actasks" class="dim">—</div></div>
   </div>
   <div class="acnote">The Builder and the Reviewer never talk to each other directly.
   Every exchange is mediated by the supervisor, and <b>each attempt starts a brand-new
   Builder with no memory of the last one</b> &mdash; the repository is the memory.
   The validator is deterministic, not a model: it is the only actor with authority.</div>
   <div class="sec"><h3>Transcript <span class="cnt" id="accnt"></span></h3>
     <div id="acchat" class="dim">loading…</div></div>`,
 update:async()=>{
   let st,tr;
   await acLoadProjects();
   try{
     st=await(await fetch(acUrl('/_dash/agentci/status'),{cache:'no-store'})).json();
     if(st.offline){acOffline();return}
     tr=await(await fetch(acUrl('/_dash/agentci/transcript'+(_acPinnedRun?'?run_id='+encodeURIComponent(_acPinnedRun):'')),{cache:'no-store'})).json();
   }catch(e){acOffline();return}
   acRender(st,tr);
 }},
overview:{title:'Overview',
 skel:()=>`<div class="tiles" id="ovtiles"></div>
   <div class="sec"><h3>Failover chain</h3><div id="ovroute"></div></div>
   <div class="sec"><h3>Active now <span class="cnt" id="ifn"></span></h3><div class="ifwrap" id="inflight"></div></div>
   <div class="cols2">
     <div class="sec"><h3>GPUs</h3><div id="ovgpu"></div></div>
     <div class="sec"><h3>Savings by model</h3><table id="ovsave"></table></div>
   </div>
   <div class="sec"><h3>By month <span class="cnt" title="Every row carries the cost and the tokens of the same month. Days = days the gateway was counting, so $/day is the fair way to compare a partial month with a full one. Click a row to show it in the card.">?</span></h3><div id="ovmonths"></div></div>
   <div class="sec"><h3>Reliability by model <span class="cnt" title="Of the generations that completed: how many carried no answer at all (empty), how many of those were reasoning that ran into the output cap before answering, how many stopped at a length cap, and how many replies failed the JSON schema the client asked for. Usable = replies that carried an answer and parsed.">?</span></h3><table id="ovrel"></table></div>
   <div class="sec"><h3>Latest requests</h3><table id="ovrecent"></table></div>`,
 update(d){
   const g=d.gateway,u=d.usage||{},ct=d.control||{};
   const active=ct.override||[...new Set(Object.values(g.config.aliases||{}))].join(', ');
   $('ovtiles').innerHTML=`
     <div class="tile"><div class="l">Gateway</div><div class="v s-ok">up</div><div class="s">${upt(g.uptime_s)} · :${g.port}</div></div>
     <div class="tile hl"><div class="l">Serving Cline</div><div class="v" style="font-size:15px" >${esc(active)}</div>
        <div class="s">${ct.override?'manual override':'default aliases'}${ct.caps?' · '+esc(ct.caps.join(', ')):''}</div></div>
     <div class="tile"><div class="l">Requests</div><div class="v">${fmt(g.stats.total)}</div>
        <div class="s"><span class="s-warn">${g.stats.fallbacks} fb</span> · <span class="s-bad">${g.stats.errors} err</span>${g.stats.rerouted?' · <span class="s-warn">'+g.stats.rerouted+' caps-rerouted</span>':''}</div></div>
     ${policyTile(d.policy)}
     <div class="tile"><div class="l">Loaded models</div><div class="v">${(d.loaded||[]).length}</div>
        <div class="s">${(d.installed||[]).length} installed</div></div>
     ${saveTile(u)}`;
   $('ovroute').innerHTML=routeStrip(d.routing);
   renderInflight();
   $('ovgpu').innerHTML=gpuBars(d.gpu);
   $('ovsave').innerHTML=saveTable(u);
   $('ovmonths').innerHTML=saveMonthsTable(u);
   $('ovrel').innerHTML=relTable(u);
   $('ovrecent').innerHTML=RECENT_HEAD+recentRows(d.recent,7);
 }},
activity:{title:'Activity',
 skel:()=>`<div class="tiles" id="attiles"></div>
   <div class="sec"><h3>In-flight <span class="cnt" id="ifn"></span></h3><div class="ifwrap" id="inflight"></div></div>
   <div class="sec"><h3>Routing history <span class="cnt" id="rcn"></span></h3><table id="atrecent"></table></div>
   <div class="sec"><h3>Passthrough <span class="cnt" id="pxn"></span></h3><table id="atproxy"></table>
     <div class="note">Requests proxied straight to Ollama — embeddings (the history-RAG),
     <span class="mono">/api/tags</span>, pulls and non-chat <span class="mono">/v1/*</span>. These skip context
     sizing and failover, so they carry no ctx or fallback story, and they are kept in a separate buffer so a
     burst of embed calls can't evict the routing history above. Both buffers are in memory and reset when the
     gateway restarts.</div></div>`,
 update(d){
   const g=d.gateway, rec=d.recent||[];
   const ok=rec.filter(r=>r.status==='ok');
   const avg=ok.length?Math.round(ok.reduce((a,r)=>a+r.ms,0)/ok.length):0;
   const capped=rec.filter(r=>r.capped).length;
   const cap=d.gateway.config.num_predict_cap;
   $('attiles').innerHTML=`
     <div class="tile"><div class="l">Smart requests</div><div class="v">${fmt(g.stats.total)}</div><div class="s">chat · generate · /v1 chat</div></div>
     <div class="tile"><div class="l">Passthrough</div><div class="v">${fmt(g.stats.proxied||0)}</div><div class="s">embeddings · tags · pulls</div></div>
     <div class="tile ${capped?'':''}"><div class="l">Capped turns</div><div class="v ${capped?'s-bad':''}">${fmt(capped)}</div><div class="s">hit ${cap?fmt(cap)+'-tok':'no'} output limit</div></div>
     <div class="tile"><div class="l">Fallbacks</div><div class="v ${g.stats.fallbacks?'s-warn':''}">${fmt(g.stats.fallbacks)}</div></div>
     <div class="tile"><div class="l">Avg duration</div><div class="v">${fmt(avg)}<span style="font-size:13px" class="dim"> ms</span></div><div class="s">last ${ok.length} ok</div></div>`;
   renderInflight();
   $('rcn').textContent=rec.length?rec.length+' kept':'';
   $('atrecent').innerHTML=RECENT_HEAD+recentRows(rec);
   const px=d.proxy||[];
   $('pxn').textContent=px.length?px.length+' kept':'';
   $('atproxy').innerHTML=PROXY_HEAD+proxyRows(px);
 }},
gpus:{title:'GPUs',
 skel:()=>`<div id="gtiles" class="tiles"></div><div id="gcharts"></div>
   <div class="note">Memory %, utilization % and temperature °C on a 0–100 scale, sampled every 5 s, 1 h retained (in memory — resets on gateway restart).</div>`,
 update(d){
   const gpus=d.gpu||[];
   $('gtiles').innerHTML=gpus.map(x=>{
     const pct=x.total?Math.round(x.used/x.total*100):0;
     return `<div class="tile"><div class="l">GPU ${x.index} · ${esc((x.name||'').replace('NVIDIA GeForce ',''))}</div>
       <div class="v">${pct}<span class="dim" style="font-size:13px">% mem</span></div>
       <div class="s mono">${fmt(x.used)} MiB · ${x.util}% util · ${x.temp==null?'—':x.temp+'°C'} · ${x.power==null?'—':Math.round(x.power)+' W'}</div></div>`;
   }).join('')||'<div class="idle">no nvidia-smi</div>';
   const hist=d.gpu_history||[];
   if(hist.length){
     const idxs=hist[hist.length-1].g.map(x=>x.i);
     if($('gcharts').childElementCount!==idxs.length)
       $('gcharts').innerHTML=idxs.map(i=>`<div class="gblk"><div class="ghead" id="gch${i}"></div><canvas id="gc${i}"></canvas></div>`).join('');
     drawHist(hist,'gc',150);
   } else $('gcharts').innerHTML='<div class="idle">collecting samples…</div>';
 }},
models:{title:'Models',
 skel:()=>`<div class="sec"><h3>Serving Cline</h3><div id="mctl"></div></div>
   <div class="sec"><h3>Loaded in VRAM <span class="cnt" id="mln"></span></h3><table id="mloaded"></table></div>
   <div class="sec"><h3>Installed <span class="cnt" id="min"></span></h3><table id="minst"></table></div>
   <div class="sec"><h3>Install model</h3>
     <div class="row" style="margin-bottom:8px">
       <input class="inp" id="libsearch" placeholder="🔎 filter catalog by name…" oninput="filterLib()" style="flex:1;max-width:340px" autocomplete="off"></div>
     <div class="row">
       <button class="btn" onclick="refreshLib(1)" id="libbtn">↻ Refresh catalog</button>
       <select id="libmodel" class="inp" style="flex:1;min-width:210px;max-width:340px" onchange="onLibModel()">
         <option value="">— catalog not loaded —</option></select>
       <select id="libtag" class="inp" style="min-width:170px;max-width:280px"><option value="">tag…</option></select>
       <button class="btn pri" onclick="pullSelected()">Pull</button></div>
     <div id="libinfo" class="note" style="margin-top:8px"></div>
     <div class="row" style="margin-top:12px">
       <input class="inp" id="pullname" placeholder="or type any model:tag manually" style="flex:1;max-width:340px">
       <button class="btn" onclick="pullModel()">Pull tag</button></div>
     <div id="mpull" style="margin-top:10px"></div>
     <div class="note">Catalog comes from ollama.com/library (cached 1 h — Refresh forces a re-fetch).
     Pulls stream through the local Ollama server; progress shows here and you can leave the page.</div></div>`,
 update(d){
   const ct=d.control||{}, sw=ct.switch||{}, c=d.gateway.config;
   const defT=[...new Set(Object.values(c.aliases||{}))].join(', ');
   const loaded=(d.loaded||[]).map(m=>m.name);
   const sig=JSON.stringify([(d.installed||[]).map(m=>m.name),ct.override,sw.state,sw.model,loaded]);
   if(sig!==_mctlSig){
     _mctlSig=sig;
     let st='';
     if(sw.state==='waiting')st=`<span class="chip">waiting for current generation…</span>`;
     else if(sw.state==='unloading')st=`<span class="chip warn">unloading other models…</span>`;
     else if(sw.state==='loading')st=`<span class="chip warn">loading ${esc(sw.model)} into VRAM…</span>`;
     else if(sw.state==='ready')st=`<span class="chip ok">${esc(sw.model)} loaded &amp; ready</span>`;
     else if((sw.state||'').startsWith('error'))st=`<span class="chip bad">${esc(sw.state)}</span>`;
     const opts=(d.installed||[]).filter(m=>!/embedding/.test(m.name||''))
       .map(m=>`<option value="${esc(m.name)}"${m.name===(ct.override||'')?' selected':''}>${esc(m.name)} — ${gb(m.size)}${loaded.includes(m.name)?' · loaded':''}</option>`).join('');
     $('mctl').innerHTML=`
       <div class="row" style="margin-bottom:12px">
         <span class="chip acc mono">${esc(ct.override||defT)}</span>
         ${ct.override?'<span class="chip warn">override</span>':'<span class="chip ok">default</span>'}${st}
       </div>
       <div class="row">
         <select id="mselect" class="inp" style="flex:1;max-width:420px">${opts}</select>
         <button class="btn pri" onclick="switchModel()">Switch</button>
         ${ct.override?'<button class="btn" onclick="useDefault()">Back to default</button>':''}
       </div>
       <div class="note">Transparent to Cline — it keeps its configured tag (${esc(Object.keys(c.aliases||{}).join(', '))});
       the gateway serves those requests with the model selected here. Switching unloads the other models, then pre-loads the new one.</div>
       <div style="margin-top:10px" id="mroute"></div>`;
   }
   if($('mroute'))$('mroute').innerHTML=routeStrip(d.routing);
   $('mln').textContent=loaded.length||'';
   $('mloaded').innerHTML=`<tr><th>Model</th><th class="num">VRAM</th><th class="num">Ctx</th><th class="num">TTL</th><th></th></tr>`+
     ((d.loaded||[]).map(m=>`<tr><td class="mono wrap">${esc(m.name)}</td><td class="num">${gb(m.vram||m.size)}</td>
        <td class="num dim">${ktok(m.ctx)}</td><td class="num dim">${esc(m.until)}</td>
        <td class="num"><button class="btn sm danger" onclick="unload('${esc(m.name)}')">Unload</button></td></tr>`).join('')
      ||`<tr><td colspan="5" class="idle">nothing loaded</td></tr>`);
   $('min').textContent=(d.installed||[]).length||'';
   const rows=(d.installed||[]).map(m=>Object.assign({},m,{note:(d.notes||{})[m.name]||''}));
   rows.sort((a,b)=>{
     let va=a[_msort.k],vb=b[_msort.k];
     if(_msort.k==='size'){va=+va||0;vb=+vb||0;}
     else{va=String(va||'').toLowerCase();vb=String(vb||'').toLowerCase();}
     return (va<vb?-1:va>vb?1:0)*_msort.d;
   });
   const sth=(k,l,num)=>`<th${num?' class="num"':''} style="cursor:pointer" onclick="msort('${k}')">${l}${_msort.k===k?(_msort.d>0?' ▲':' ▼'):''}</th>`;
   $('minst').innerHTML=sth('name','Model')+sth('size','Size',1)+sth('modified','Installed')+sth('note','Notes')+`<th></th><th class="num">Actions</th>`+
     rows.map(m=>{
       const isActive=m.name===(ct.override||''), isLoaded=loaded.includes(m.name);
       return `<tr><td class="mono wrap">${esc(m.name)}</td><td class="num">${gb(m.size)}</td>
         <td class="dim mono" style="white-space:nowrap">${esc((m.modified||'').replace('T',' '))}</td>
         <td class="notecell wrap" onclick="editNote('${esc(m.name)}')" title="click to edit note">${m.note?esc(m.note):'<span class="faint">add note…</span>'}</td>
         <td>${isActive?'<span class="chip acc">active</span>':''}${isLoaded?' <span class="chip ok">loaded</span>':''}</td>
         <td class="num" style="white-space:nowrap">
           <button class="btn sm" onclick="serveModel('${esc(m.name)}')">Serve</button>
           ${isLoaded?`<button class="btn sm" onclick="unload('${esc(m.name)}')" title="free the VRAM — stays installed">Unload</button>`:''}
           <button class="btn sm danger" onclick="delModel('${esc(m.name)}')">Delete</button></td></tr>`;
     }).join('');
   initLib();
   const p=d.pull||{};
   if(p.state==='pulling'){
     const pct=p.total?Math.round(p.done/p.total*100):0;
     $('mpull').innerHTML=`<div class="mono" style="font-size:12px">${esc(p.model)} — ${esc(p.status||'')}
       ${p.total?` · ${(p.done/1073741824).toFixed(1)} / ${(p.total/1073741824).toFixed(1)} GB (${pct}%)`:''}</div>
       <div class="bar acc" style="max-width:420px"><span style="width:${pct}%"></span></div>`;
   } else if(p.state==='done') $('mpull').innerHTML=`<span class="chip ok">${esc(p.model)} installed</span>`;
   else if((p.state||'').startsWith('error')) $('mpull').innerHTML=`<span class="chip bad">${esc(p.state)}</span>`;
   else $('mpull').innerHTML='';
 }},
logs:{title:'Logs',
 skel:()=>`<div class="row" style="margin-bottom:12px">
     <input class="inp" id="lfilter" placeholder="filter… e.g. FAILED, [switch], model=" style="flex:1;max-width:340px" oninput="renderLogs()">
     <label class="dim" style="font-size:12px;display:flex;gap:6px;align-items:center">
       <input type="checkbox" id="lfollow" checked> follow</label>
     <span class="dim" style="font-size:11.5px" id="lcount"></span></div>
   <pre id="logbox"></pre>`,
 update(){ fetchLogs(); }},
settings:{title:'Settings',
 skel:()=>`<div class="sec"><h3>Gateway configuration</h3><div class="cfglist" id="cfg"></div>
     <div class="note">Config is defined at the top of <span class="mono">gateway.py</span> — editing from the UI is a planned addition.</div></div>
   <div class="sec"><h3>Backend processes</h3><table id="sprocs"></table></div>
   <div class="sec"><h3>Savings meter</h3><div id="susage"></div></div>`,
 update(d){
   const c=d.gateway.config, u=d.usage||{}, pr=u.pricing||{};
   const pg=[];
   (d.procs||[]).forEach(p=>{let g=pg.find(x=>x.role===p.group);
     if(!g){g={role:p.group,ps:[]};pg.push(g);} g.ps.push(p);});
   $('sprocs').innerHTML=`<tr><th>Role</th><th>Processes</th><th class="num">CPU s</th><th class="num">Mem</th></tr>`+
     (pg.map(g=>{
       const names=[...new Set(g.ps.map(p=>String(p.name||'').replace(/\.exe$/i,'')))].join(', ');
       const pids=g.ps.map(p=>p.pid+(p.self?' ★':'')).join(' · ');
       const cpu=g.ps.reduce((a,p)=>a+(+p.cpu||0),0), mem=g.ps.reduce((a,p)=>a+(+p.mem||0),0);
       return `<tr><td>${esc(g.role)}${g.ps.length>1?` <span class="faint">×${g.ps.length}</span>`:''}</td>
         <td class="wrap">${esc(names)}<div class="sub mono" title="★ = this gateway">pid ${pids}</div></td>
         <td class="num">${cpu.toFixed(1)}</td><td class="num">${fmt(Math.round(mem))} MB</td></tr>`;
     }).join('')||`<tr><td colspan="4" class="idle">none</td></tr>`);
   $('cfg').innerHTML=`
     <div><b>listen → upstream</b><span class="mono">:${d.gateway.port} → ${esc(d.gateway.upstream)}</span></div>
     <div><b>ctx buckets</b><span class="mono">${c.buckets.map(ktok).join(' · ')} <span class="dim">· cap ${ktok(c.cap)}</span></span></div>
     <div><b>agentic ctx</b><span class="mono">${c.agentic_ctx?ktok(c.agentic_ctx)+' <span class="dim">· pinned (Cline) — no mid-task reloads</span>':'dynamic'}</span></div>
     <div><b>output cap</b><span class="mono">${c.num_predict_cap?`num_predict ≤ ${fmt(c.num_predict_cap)} <span class="dim">· agentic requests only</span>`:'off'}</span></div>
     <div><b>fallback chain</b><span class="mono">${c.fallback.map(esc).join(' → ')}</span></div>
     <div><b>aliases</b><span class="mono">${Object.entries(c.aliases).map(([k,v])=>`${esc(k)} <span class="faint">→</span> ${esc(v)}`).join('<br>')}</span></div>
     <div><b>complexity routing</b><span>${c.complexity_routing?'on':'off'}</span></div>
     <div><b>timeouts</b><span class="mono">stream ${c.timeouts.stream}s · non-stream ${c.timeouts.nonstream}s</span></div>
     <div><b>watchdog</b><span class="mono">${c.timeouts.watchdog?`abort on stall ${c.timeouts.watchdog.stall}s · max ${c.timeouts.watchdog.max}s <span class="dim">· prevents stuck clients</span>`:'off'}</span></div>
     <div><b>autostart task</b><span>${esc(d.task.name)} — <span class="${d.task.status==='Running'?'s-ok':'s-warn'}">${esc(d.task.status)}</span></span></div>`;
   $('susage').innerHTML=`<div class="row" style="gap:20px;margin-bottom:10px">
       <span>saved <b class="s-ok">${usd(u.saved_usd)}</b> since ${esc(u.since||'')}</span>
       <span class="dim mono">rate /1M: $${pr.input_per_mtok} in · $${pr.output_per_mtok} out (${esc(pr.label||'')})</span></div>
     ${saveMonthsTable(u)}
     <button class="btn danger" onclick="resetUsage()">Reset counters</button>`;
 }},
};

/* ---------- actions ---------- */
function switchModel(){
  const m=($('mselect')||{}).value; if(!m)return;
  if(!confirm('Switch the serving model to '+m+'?\n\nOther loaded models will be unloaded and '+m+' pre-loaded. Cline needs no config change.'))return;
  post('switch',{model:m}).then(()=>{_mctlSig='';tick();});
}
function serveModel(m){
  if(!confirm('Serve Cline with '+m+'?\n\nOther loaded models will be unloaded and '+m+' pre-loaded.'))return;
  post('switch',{model:m}).then(()=>{_mctlSig='';tick();});
}
function useDefault(){
  if(!confirm('Back to the default alias targets?'))return;
  post('use_default').then(()=>{_mctlSig='';tick();});
}
function unload(m){
  if(!confirm('Unload '+m+' from VRAM?'))return;
  post('unload',{model:m}).then(tick);
}
function delModel(m){
  const t=prompt('DELETE '+m+' from disk permanently.\n\nType the model name to confirm:');
  if(t!==m){ if(t!=null)alert('Name did not match — not deleted.'); return; }
  post('delete',{model:m}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert('Delete failed: '+(e.error||r.status));} _mctlSig=''; tick(); });
}
function pullModel(){
  const m=($('pullname')||{}).value.trim(); if(!m)return;
  post('pull',{model:m}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert(e.error||'pull failed');} tick(); });
}
function msort(k){ _msort=(_msort.k===k)?{k,d:-_msort.d}:{k,d:1}; if(D)PAGES.models.update(D); }
function editNote(m){
  const cur=((D&&D.notes)||{})[m]||'';
  const t=prompt('Note for '+m+' (empty to remove):',cur);
  if(t==null)return;
  post('set_note',{model:m,note:t}).then(tick);
}
async function refreshLib(force){
  if(_libLoading)return; _libLoading=true;
  const b=$('libbtn'); if(b)b.textContent='loading…';
  try{
    const r=await(await fetch(withTok('/_dash/library')+(force?'?refresh=1':''),{cache:'no-store'})).json();
    if(r.error)throw r.error;
    _lib=r.models||[];
    fillLib();
  }catch(e){ const i=$('libinfo'); if(i)i.textContent='catalog fetch failed: '+e; }
  finally{ _libLoading=false; if(b)b.textContent='↻ Refresh catalog'; }
}
function fillLib(){
  const s=$('libmodel'); if(!s||!_lib)return;
  const cur=s.value;
  const q=((($('libsearch')||{}).value)||'').trim().toLowerCase();
  const list=q?_lib.filter(m=>((m.name||'')+' '+(m.desc||'')).toLowerCase().includes(q)):_lib;
  const head=q?`${list.length} of ${_lib.length} match "${esc(q)}"`:`select from catalog (${_lib.length} models)`;
  s.innerHTML=`<option value="">— ${head} —</option>`+
    list.map(m=>`<option value="${esc(m.name)}">${esc(m.name)}${m.pulls?' · '+esc(m.pulls)+' pulls':''}</option>`).join('');
  if(cur&&list.some(m=>m.name===cur))s.value=cur;
  s.dataset.ready='1';
}
function filterLib(){ fillLib(); }
function initLib(){
  const s=$('libmodel'); if(!s)return;
  if(s.dataset.ready==='1')return;
  if(_lib)fillLib(); else refreshLib(0);
}
async function onLibModel(){
  const m=($('libmodel')||{}).value, info=$('libinfo'), t=$('libtag');
  if(!m){ if(t)t.innerHTML='<option value="">tag…</option>'; if(info)info.textContent=''; return; }
  const meta=(_lib||[]).find(x=>x.name===m);
  if(info&&meta)info.innerHTML=`${esc(meta.desc)} <span class="faint">· ${esc((meta.caps||[]).concat(meta.sizes||[]).join(' · '))}</span>`;
  if(t)t.innerHTML='<option value="">loading tags…</option>';
  try{
    const r=await(await fetch('/_dash/library/tags?model='+encodeURIComponent(m),{cache:'no-store'})).json();
    if(r.error)throw r.error;
    t.innerHTML=(r.tags||[]).map(x=>`<option value="${esc(x.tag)}">${esc(x.tag)} — ${esc(x.size)}${x.ctx?' · '+esc(x.ctx)+' ctx':''}</option>`).join('')
      ||'<option value="">no tags found</option>';
  }catch(e){ if(t)t.innerHTML='<option value="">tags fetch failed</option>'; }
}
function pullSelected(){
  const m=($('libmodel')||{}).value, tg=($('libtag')||{}).value;
  if(!m){ alert('Select a model from the catalog first, or use the manual box below.'); return; }
  const full=(tg&&tg!=='latest')?m+':'+tg:m;
  if(!confirm('Pull '+full+' ?'))return;
  post('pull',{model:full}).then(async r=>{ if(!r.ok){const e=await r.json().catch(()=>({}));alert(e.error||'pull failed');} tick(); });
}
function resetUsage(){
  if(!confirm('Reset the savings / token counters to zero?'))return;
  post('reset_usage').then(tick);
}
async function fetchLogs(){
  try{ const r=await(await fetch(withTok('/_dash/logs'),{cache:'no-store'})).json(); _loglines=r.lines||[]; }
  catch(e){ _loglines=['(log fetch failed)']; }
  renderLogs();
}
function renderLogs(){
  const box=$('logbox'); if(!box)return;
  const q=(($('lfilter')||{}).value||'').toLowerCase();
  const lines=_loglines.filter(l=>!q||l.toLowerCase().includes(q));
  box.innerHTML=lines.map(l=>{
    const e=esc(l);
    if(/failed|error/i.test(l))return `<span class="lg-err">${e}</span>`;
    if(/\[(dash|switch|pull)\]/.test(l))return `<span class="lg-act">${e}</span>`;
    if(/fallback|BIG-CTX|\[caps\]/.test(l))return `<span class="lg-fb">${e}</span>`;
    return e;
  }).join('');
  const c=$('lcount'); if(c)c.textContent=lines.length+' / '+_loglines.length+' lines';
  if(($('lfollow')||{}).checked)box.scrollTop=box.scrollHeight;
}

/* ---------- routing + data loop ---------- */
function setPage(){
  const p=(location.hash||'').replace(/^#\/?/,'')||'overview';
  page=PAGES[p]?p:'overview';
  document.querySelectorAll('#nav a').forEach(a=>a.classList.toggle('on',a.dataset.page===page));
  $('ptitle').textContent=PAGES[page].title;
  $('page').innerHTML=PAGES[page].skel();
  if(D)PAGES[page].update(D);
}
document.querySelectorAll('#nav a').forEach(a=>a.onclick=()=>{location.hash='#/'+a.dataset.page;});
window.addEventListener('hashchange',setPage);

async function tick(){
  let d;
  try{ d=await(await fetch(withTok('/_dash/data'),{cache:'no-store'})).json(); }
  catch(e){ $('sdot').className='dot'; $('sfoot').textContent='gateway unreachable'; return; }
  D=d;
  const g=d.gateway, ct=d.control||{};
  _if=d.inflight||[]; _ifAt=Date.now();
  $('sdot').className='dot up';
  $('sfoot').textContent=`up ${upt(g.uptime_s)} · :${g.port}`;
  const active=ct.override||[...new Set(Object.values(g.config.aliases||{}))].join(', ');
  $('tmodel').textContent=active; $('tmodel').className='chip '+(ct.override?'warn':'acc');
  $('tstats').textContent=`${g.stats.total} req · ${new Date().toLocaleTimeString()}`;
  PAGES[page].update(d);
}
setPage(); tick();
setInterval(tick,3000); setInterval(renderInflight,250);
// a live stage counter has to move: acMxTick rewrites just its text, so the
// table itself is never rebuilt for it
setInterval(()=>{ if(page==='agentci') acMxTick(); }, 1000);
</script><script>(function(){var a=document.getElementById("chatlink");if(a){a.href=location.protocol+"//"+location.hostname+":8080/";}})();</script>
</body></html>"""


def main():
    # `gateway.py --dump-ui` writes the compiled-in page to dashboard.html so it
    # can be edited live. Extracting 1800 lines by hand is exactly the kind of
    # chore that stops a small UI fix from happening.
    if "--dump-ui" in sys.argv:
        try:
            with open(UI_OVERRIDE, "wb") as fh:
                fh.write(DASHBOARD_HTML.encode())
        except OSError as e:
            print(f"could not write {UI_OVERRIDE}: {e}", file=sys.stderr)
            return 1
        print(f"wrote {UI_OVERRIDE}\n"
              f"It is now served per request -- edit it and refresh the browser; "
              f"no restart.\nDelete it to go back to the page compiled into this file.")
        return 0
    load_usage()
    load_control()
    load_notes()
    threading.Thread(target=gpu_sampler, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    log(f"Ollama smart gateway + dashboard on http://{LISTEN_HOST}:{LISTEN_PORT}  ->  {UPSTREAM}")
    # Also answer on legacy/compat ports so clients still pointed at an old port keep working.
    for p in COMPAT_PORTS:
        if p == LISTEN_PORT:
            continue
        try:
            s2 = ThreadingHTTPServer((LISTEN_HOST, p), Handler)
            threading.Thread(target=s2.serve_forever, daemon=True).start()
            log(f"also listening on :{p} (compat)")
        except Exception as e:
            log(f"could not bind compat port :{p}: {e}")
    log(f"ctx buckets={CTX_BUCKETS} cap={CTX_CAP} fallback={FALLBACK_CHAIN} aliases={MODEL_ALIASES}")
    if get_override():
        log(f"model override active: {get_override()}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    sys.exit(main())
