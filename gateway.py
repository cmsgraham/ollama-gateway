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
import signal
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry  # noqa: E402  (sibling module: the persisted request/GPU/event store)
import health     # noqa: E402  (derived states: health, attention rules, GPU state)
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


_ac_seen = set()


def ingest_agentci_events(states):
    """agent-ci's own event log (per run: prepared, built, validated, reviewed,
    classified, escalated, passed, ...) becomes gateway events with source
    'agent-ci' (GW-EVT-006), keyed so a poll never stores one twice."""
    for st in states or []:
        for ev in (st.get("events") or []):
            key = (st.get("name"), ev.get("timestamp"), ev.get("run_id"), ev.get("event"))
            if key in _ac_seen:
                continue
            try:
                ts = datetime.fromisoformat(str(ev.get("timestamp")).replace("Z", "+00:00")).timestamp()
            except Exception:
                continue
            etype = "agentci." + str(ev.get("event") or "event")
            if tel().has_event(etype, ev.get("run_id"), ts):
                _ac_seen.add(key)
                continue
            sev = ("error" if ev.get("event") in ("failed", "human_required", "strong_direct")
                   else "warning" if ev.get("event") in ("escalated", "classified", "stalled")
                   else "info")
            meta = {k: v for k, v in ev.items() if k not in ("timestamp", "event")}
            meta["project"] = st.get("name")
            msg = f"{ev.get('task_id') or ''} {ev.get('event')}"
            if ev.get("reason"):
                msg += f": {str(ev['reason'])[:160]}"
            tel().add_event(etype, msg.strip(), severity=sev, source="agent-ci", entity_type="task",
                            entity_id=ev.get("task_id"), meta=meta, correlation_id=ev.get("run_id"), ts=ts)
            _ac_seen.add(key)
    if len(_ac_seen) > 5000:
        _ac_seen.clear()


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
                      root=d.get("project_root") or "",
                      events=(d.get("events") or [])[-50:])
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
    try:
        ingest_agentci_events(out)
    except Exception as e:
        print(f"[agentci-events] {e!r}", file=sys.stderr)
    return out
COMPAT_PORTS = [11500]       # also answer on the old port(s) so any client still pointed at
                             # :11500 (e.g. Cline's Plan-mode config) keeps working with no change
UPSTREAM = os.environ.get("GATEWAY_UPSTREAM", "http://127.0.0.1:11435")   # real Ollama (moved off :11434 to sit behind us)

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
TELEMETRY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telemetry.db")
OLLAMA_MODELS_DIR = os.environ.get("OLLAMA_MODELS", os.path.expanduser("~/.ollama/models"))
OLLAMA_UNIT = os.environ.get("OLLAMA_UNIT", "ollama.service")   # journal to follow for loads
#: correlation headers agent-ci stamps on every call (GW-TEL-004)
CORRELATION_HEADERS = {"X-AgentCI-Run": "run_id", "X-AgentCI-Task": "task_id",
                       "X-AgentCI-Stage": "stage", "X-AgentCI-Project": "project"}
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


_tel = {"store": None}
_tel_lock = threading.Lock()


def tel():
    """The persisted telemetry store (GW-TEL-001..003), opened on first use so a
    test can point TELEMETRY_FILE elsewhere before touching it."""
    with _tel_lock:
        if _tel["store"] is None:
            _tel["store"] = telemetry.Store(TELEMETRY_FILE)
        return _tel["store"]


def emit_event(type, message, severity="info", entity_type=None, entity_id=None,
               meta=None, correlation_id=None, source="gateway"):
    """One persisted event (GW-EVT-001) plus the usual log line. Never raises."""
    try:
        tel().add_event(type, message, severity=severity, source=source,
                        entity_type=entity_type, entity_id=entity_id, meta=meta,
                        correlation_id=correlation_id)
    except Exception as e:
        print(f"[telemetry] event not stored: {e!r}", file=sys.stderr)


def record(entry):
    with _recent_lock:
        _recent.appendleft(entry)
    try:
        tel().add_request(entry, kind="smart")
    except Exception as e:
        print(f"[telemetry] request not stored: {e!r}", file=sys.stderr)


def record_proxy(entry):
    """Passthrough traffic never enters the smart path, so it used to be
    invisible: the Activity page sat empty while embeddings and /api/tags polls
    flowed through. Kept in its own ring buffer so a burst of embed calls (the
    history-RAG indexes in bulk) can't evict the routing decisions in _recent."""
    with _proxy_lock:
        _proxy.appendleft(entry)
    _stats["proxied"] += 1
    try:
        tel().add_request(entry, kind="passthrough")
    except Exception as e:
        print(f"[telemetry] passthrough not stored: {e!r}", file=sys.stderr)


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


def inflight_start(path, model, ptok, streaming, cap=0, source="", ua="", client="", ctx=0):
    with _inflight_lock:
        _req_seq[0] += 1
        rid = _req_seq[0]
        now = time.monotonic()
        stall_limit = STALL_ABORT_SECONDS + (ptok // STALL_EXTRA_PER_TOK
                                             if STALL_EXTRA_PER_TOK else 0)
        _inflight[rid] = {"id": rid, "path": path, "model": model, "tokens": ptok,
                          "stream": streaming, "phase": "queued", "start": now,
                          "queued_at": now, "run_at": None, "wall": time.time(),
                          "last": now, "first_byte": None, "out": 0, "cap": cap,
                          "stall_limit": stall_limit, "ctx": ctx,
                          "source": source, "ua": ua, "client": client}
    return rid


def close_upstream(resp):
    """End an upstream stream from another thread. close() alone leaves a reader
    blocked in recv() until the next byte arrives; shutting the socket down makes
    that recv return at once, so the handler ends the client's response now."""
    try:
        sock = resp.fp.raw._sock            # http.client -> socket.SocketIO -> socket
        sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    try:
        resp.close()
    except Exception:
        pass


def inflight_cancel(rid, who="operator"):
    """Abort a live generation the way the watchdog does: close its upstream
    stream so the handler ends the client's response. Returns the row, or None."""
    with _inflight_lock:
        r = _inflight.get(rid)
        if not r:
            return None
        r["aborted"] = f"cancelled by {who}"
        r["cancelled"] = True
        resp = r.get("resp")
    if resp is not None:
        close_upstream(resp)
    return r


def final_status(rid):
    """ok, unless the tracker says the stream was aborted or cancelled: a closed
    upstream reads as a clean end-of-stream, so the record must ask the tracker."""
    with _inflight_lock:
        r = _inflight.get(rid) or {}
        if r.get("aborted"):
            return "cancelled" if r.get("cancelled") else "aborted"
    return "ok"


def _phase_ui(r):
    """queued → prefill → decoding, with cancelled/aborted on top (GW-ACT-006).
    A non-streaming reply arrives whole, so it stays in 'prefill' until done."""
    if r.get("aborted"):
        return "cancelled" if r.get("cancelled") else "aborted"
    if r["phase"] == "queued":
        return "queued"
    if r.get("first_byte") is None:
        return "prefill" if r.get("gen_start") else "connecting"
    return "decoding"


def inflight_timings(rid):
    """queue / TTFT / generation milliseconds for a request, from the tracker
    (None where the phase never happened)."""
    now = time.monotonic()
    with _inflight_lock:
        r = _inflight.get(rid)
        if not r:
            return {"queue_ms": None, "ttft_ms": None, "gen_ms": None}
        queue = (r["run_at"] - r["queued_at"]) if r.get("run_at") else None
        g0 = r.get("gen_start")
        ttft = (r["first_byte"] - g0) if (r.get("first_byte") and g0) else None
        gen = (now - g0) if g0 else None                       # upstream wall: prefill + decode
        decode = (now - r["first_byte"]) if r.get("first_byte") else None
    return {"queue_ms": int(queue * 1000) if queue is not None else None,
            "ttft_ms": int(ttft * 1000) if ttft is not None else None,
            "gen_ms": int(gen * 1000) if gen is not None else None,
            "decode_ms": int(decode * 1000) if decode is not None else None}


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
            queued = ((r["run_at"] if r.get("run_at") else now) - r["queued_at"])
            out.append({"id": r["id"], "path": r["path"], "model": r["model"],
                        "tokens": r["tokens"], "stream": r["stream"], "phase": r["phase"],
                        "phase_ui": _phase_ui(r), "ctx": r.get("ctx") or 0,
                        "elapsed_ms": int(elapsed * 1000), "stall_ms": int(stall * 1000),
                        "queue_ms": int(queued * 1000), "started": r.get("wall"),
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
                close_upstream(resp)
                _stats["errors"] += 1
                log(f"[watchdog] aborted #{rid} {model} — {reason} (elapsed {elapsed}s)")
                emit_event("request.aborted", f"watchdog aborted #{rid} {model}: {reason}",
                           severity="warning", entity_type="request", entity_id=rid,
                           meta={"model": model, "reason": reason, "elapsed_s": elapsed},
                           correlation_id=rid)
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
        emit_event("policy.veto", f"{task}: {model} round {round_no + 1} refused "
                   + ", ".join(n for n, _, _ in refused),
                   severity="warning", entity_type="task", entity_id=task,
                   meta={"model": model, "refused": ev["refused"]}, source="policy")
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


GPU_QUERY = ("index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,"
             "power.draw,power.limit,clocks.sm,clocks.mem,fan.speed,clocks_event_reasons.active,"
             "pcie.link.gen.current,pcie.link.width.current")


def _num(v, cast=int):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return None


def parse_gpu_csv(out):
    """Rows of `nvidia-smi --query-gpu=GPU_QUERY --format=csv,noheader,nounits`.
    Every field nvidia-smi could not report (N/A) is None, never a guess."""
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx = _num(parts[0])
        if idx is None:
            continue
        g = {"index": idx, "name": parts[1], "total": _num(parts[2]), "used": _num(parts[3]),
             "free": _num(parts[4]), "util": _num(parts[5])}
        g["temp"] = _num(parts[6]) if len(parts) > 6 else None
        g["power"] = _num(parts[7], float) if len(parts) > 7 else None
        g["plimit"] = _num(parts[8], float) if len(parts) > 8 else None
        g["sm"] = _num(parts[9]) if len(parts) > 9 else None
        g["mem"] = _num(parts[10]) if len(parts) > 10 else None
        g["fan"] = _num(parts[11]) if len(parts) > 11 else None
        try:
            g["throttle"] = int(parts[12], 16) if len(parts) > 12 and parts[12].startswith("0x") else None
        except ValueError:
            g["throttle"] = None
        g["throttle_reasons"] = telemetry.throttle_reasons(g["throttle"])
        g["pcie_gen"] = _num(parts[13]) if len(parts) > 13 else None
        g["pcie_w"] = _num(parts[14]) if len(parts) > 14 else None
        gpus.append(g)
    return gpus


def parse_dmon(out):
    """{gpu index: (rx MB/s, tx MB/s)} from one `nvidia-smi dmon -s t -c 1` sample."""
    res = {}
    for line in out.splitlines():
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 3:
            idx = _num(parts[0])
            if idx is not None:
                res[idx] = (_num(parts[1]), _num(parts[2]))
    return res


def get_gpu():
    gpus = parse_gpu_csv(sh(["nvidia-smi", "--query-gpu=" + GPU_QUERY,
                             "--format=csv,noheader,nounits"], timeout=6))
    if gpus:
        pcie = parse_dmon(sh(["nvidia-smi", "dmon", "-s", "t", "-c", "1"], timeout=6))
        for g in gpus:
            g["rx"], g["tx"] = pcie.get(g["index"], (None, None))
    return gpus


_watch = {"loaded": None, "gpu": {}, "gpus_seen": None, "backend": None}


def watch_models(loaded_names):
    """Emit model.loaded / model.unloaded when Ollama's resident set changes
    (GW-EVT-002): TTL expiries and loads by other clients included. The first
    observation only seeds the set."""
    cur = set(loaded_names)
    prev = _watch["loaded"]
    _watch["loaded"] = cur
    if prev is None:
        return
    for m in sorted(cur - prev):
        emit_event("model.loaded", f"{m} is resident in VRAM", entity_type="model", entity_id=m,
                   source="ollama")
    for m in sorted(prev - cur):
        emit_event("model.unloaded", f"{m} left VRAM", entity_type="model", entity_id=m,
                   source="ollama")


def watch_gpus(gpus):
    """GPU events from sample transitions (GW-EVT-003): offline/recovered, a throttle
    fault starting, temperature crossing the warn and critical lines (cleared at 75 °C)."""
    seen = _watch["gpus_seen"]
    have = bool(gpus)
    if seen is not None and seen and not have:
        emit_event("gpu.unavailable", "nvidia-smi returned no GPU", severity="critical",
                   entity_type="gpu", source="nvidia-smi")
    elif seen is not None and not seen and have:
        emit_event("gpu.recovered", f"nvidia-smi reports {len(gpus)} GPU(s) again", entity_type="gpu",
                   source="nvidia-smi")
    _watch["gpus_seen"] = have
    for g in gpus or []:
        i = g["index"]
        st = _watch["gpu"].setdefault(i, {"thermal": "ok", "throttle": False})
        faults = [r for r in (g.get("throttle_reasons") or []) if r in health.THROTTLE_FAULTS]
        if faults and not st["throttle"]:
            emit_event("gpu.throttle", f"GPU {i} started throttling: {', '.join(faults)}", severity="warning",
                       entity_type="gpu", entity_id=i, meta={"reasons": faults, "temp": g.get("temp"),
                                                             "power": g.get("power")}, source="nvidia-smi")
        elif not faults and st["throttle"]:
            emit_event("gpu.throttle_cleared", f"GPU {i} stopped throttling", entity_type="gpu", entity_id=i,
                       source="nvidia-smi")
        st["throttle"] = bool(faults)
        t = g.get("temp")
        if t is None:
            continue
        level = "critical" if t >= health.GPU_TEMP_CRIT else "warning" if t >= health.GPU_TEMP_WARN else "ok"
        if level != st["thermal"]:
            if level == "ok" and t > health.GPU_TEMP_WARN - 5:
                continue                         # hysteresis: clear only below warn-5
            if level != "ok":
                emit_event("gpu.thermal", f"GPU {i} at {t}°C", severity=level, entity_type="gpu", entity_id=i,
                           meta={"temp": t}, source="nvidia-smi")
            elif st["thermal"] != "ok":
                emit_event("gpu.thermal_cleared", f"GPU {i} back to {t}°C", entity_type="gpu", entity_id=i,
                           meta={"temp": t}, source="nvidia-smi")
            st["thermal"] = level


def gpu_sampler():
    """Background thread: sample the GPUs every GPU_SAMPLE_EVERY seconds into the
    history ring buffer, and feed the dashboard's short-lived gpu cache too so no
    extra nvidia-smi runs are needed. Also the place where model residency and
    backend reachability are watched for transitions."""
    while True:
        try:
            try:
                loaded = cached("loaded", 2, get_loaded)
                watch_models(m["name"] for m in loaded)
                ok = True
            except Exception:
                ok = False
            try:
                hs = cached("health", 3, health_report)["state"]
                if _watch.get("health") is not None and hs != _watch["health"]:
                    reasons = [r["message"] for r in cached("health", 3, health_report)["reasons"]][:4]
                    emit_event(f"health.{hs}", f"gateway is {hs}" + (": " + "; ".join(reasons) if reasons else ""),
                               severity="critical" if hs == "critical" else "warning" if hs == "degraded" else "info",
                               entity_type="gateway", entity_id="gateway", meta={"reasons": reasons})
                _watch["health"] = hs
            except Exception as e:
                print(f"[watch] health: {e!r}", file=sys.stderr)
            ok = backend_ok()
            if _watch["backend"] is not None and _watch["backend"] != ok:
                if ok:
                    emit_event("backend.recovered", "Ollama is answering again", entity_type="backend",
                               source="gateway")
                else:
                    emit_event("backend.unavailable", "Ollama stopped answering on the upstream port",
                               severity="critical", entity_type="backend", source="gateway")
            _watch["backend"] = ok
        except Exception as e:
            print(f"[watch] {e!r}", file=sys.stderr)
        try:
            gpus = get_gpu()
            watch_gpus(gpus)
            if gpus:
                now = int(time.time())
                with _gpu_hist_lock:
                    _gpu_hist.append({"t": now,
                                      "g": [{"i": x["index"], "u": x["used"], "tot": x["total"],
                                             "util": x["util"], "temp": x.get("temp"),
                                             "p": x.get("power")} for x in gpus]})
                with _cache_lock:
                    _cache["gpu"] = (time.time() + GPU_SAMPLE_EVERY + 1, gpus)
                try:
                    tel().add_gpu_sample(now, gpus)
                except Exception as e:
                    print(f"[telemetry] gpu sample not stored: {e!r}", file=sys.stderr)
        except Exception:
            pass
        time.sleep(GPU_SAMPLE_EVERY)


_digest_names = {"at": 0.0, "map": {}}


def model_name_for_digest(digest):
    """name:tag for a GGUF blob digest, from the manifests on disk (re-read on a
    miss). When several tags share the blob, the one Ollama has loaded wins."""
    now = time.time()
    if digest not in _digest_names["map"] and now - _digest_names["at"] > 5:
        try:
            _digest_names["map"] = telemetry.manifest_digests(OLLAMA_MODELS_DIR)
        except Exception:
            pass
        _digest_names["at"] = now
    names = _digest_names["map"].get(digest) or []
    if not names:
        return None
    try:
        loaded = {m["name"] for m in cached("loaded", 2, get_loaded)}
    except Exception:
        loaded = set()
    return next((n for n in names if n in loaded), names[0])


def _placement_event(model, gpu, mib, ts=None):
    # stamped with the LOAD time, so a backfill files history where it happened
    try:
        tel().add_event("model.placed", f"{model}: {mib:.0f} MiB of weights on GPU {gpu}",
                        entity_type="model", entity_id=model, meta={"gpu": gpu, "model_mib": mib},
                        source="ollama", ts=ts)
    except Exception as e:
        print(f"[telemetry] placement event not stored: {e!r}", file=sys.stderr)


JOURNAL_CMD = os.environ.get("OLLAMA_JOURNAL_CMD", "journalctl")   # a stub in tests
JOURNAL_BACKFILL_DAYS = 7          # first run; later runs start at the last stored load
JOURNAL_GREP = "buffer size =|using llama-server for model|out of memory|cudaMalloc failed|CUDA error|failed to allocate"


def _oom_event(line, model, ts):
    # only new lines: a backfill must not re-raise old alarms
    if ts is not None and time.time() - ts > 120:
        return
    emit_event("gpu.oom", f"Ollama reported a CUDA allocation failure" + (f" loading {model}" if model else "")
               + f": {line[:160]}", severity="critical", entity_type="model", entity_id=model,
               meta={"line": line}, source="ollama")


def journal_follower():
    """Follow the Ollama service journal (GW-TEL-003): the only source on this host
    of which GPU holds which model. Backfills from the last stored load (a week on
    the first run — the journal is slow to scan, so the filter runs server-side),
    then tails."""
    parser = telemetry.JournalParser(tel(), model_name_for_digest, on_event=_placement_event,
                                     on_oom=_oom_event)
    try:
        latest = max((p["ts"] for p in tel().placements().values()), default=0.0)
    except Exception:
        latest = 0.0
    since = f"@{int(latest) - 60}" if latest else f"-{JOURNAL_BACKFILL_DAYS}d"
    for args, follow in ((["--since", since, "-g", JOURNAL_GREP], False), (["-f", "-n", "0"], True)):
        try:
            proc = subprocess.Popen([JOURNAL_CMD, "-u", OLLAMA_UNIT, "-o", "short-unix", *args],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception as e:
            log(f"[journal] cannot follow {OLLAMA_UNIT}: {e!r}")
            return
        for line in proc.stdout:
            try:
                ts_s, _, msg = line.partition(" ")
                ts = float(ts_s)
            except ValueError:
                ts, msg = None, line
            try:
                parser.feed(msg, ts=ts)
            except Exception as e:
                print(f"[journal] {e!r}", file=sys.stderr)
        if not follow:
            proc.wait()
            n = len(tel().placements())
            log(f"[journal] backfill from {since}: {n} placed model(s) known")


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


_meta_cache = {}


def model_meta(name):
    """Static facts of an installed model from POST /api/show: capabilities,
    context length, family, parameter size, quantization. Cached until the
    model is deleted or re-pulled. Nothing is inferred: a missing field is None."""
    hit = _meta_cache.get(name)
    if hit and hit[0] > time.time():
        return hit[1]
    meta = {"caps": None, "ctx": None, "family": None, "params": None, "quant": None, "format": None}
    ttl = CAPS_FAIL_TTL
    try:
        req = urllib.request.Request(
            UPSTREAM + "/api/show", data=json.dumps({"model": name}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        data = json.loads(urllib.request.urlopen(req, timeout=8).read())
        caps = data.get("capabilities")
        meta["caps"] = sorted(caps) if isinstance(caps, list) else None
        det = data.get("details") or {}
        meta["family"] = det.get("family")
        meta["params"] = det.get("parameter_size")
        meta["quant"] = det.get("quantization_level")
        meta["format"] = det.get("format")
        info = data.get("model_info") or {}
        ctx = next((v for k, v in info.items() if k.endswith(".context_length")), None)
        meta["ctx"] = int(ctx) if isinstance(ctx, (int, float)) else None
        ttl = 6 * 3600
    except Exception as e:
        log(f"[meta] lookup failed for {name}: {e!r}")
    _meta_cache[name] = (time.time() + ttl, meta)
    return meta


def models_console(range_name):
    """The Models page: every installed model as an operational object — state,
    GPU placement, capabilities, live workload, performance and usage over the
    range, efficiency — from measured records only."""
    installed = cached("installed", 15, get_installed)
    loaded = {m["name"]: m for m in cached("loaded", 2, get_loaded)}
    placements = cached("placements", 5, lambda: tel().placements())
    by_place = {p["model"]: p for p in placements.values() if p.get("model")}
    st = range_stats(range_name) if range_name in telemetry.RANGES else range_stats("1h")
    by_model = {m["model"]: m for m in st.get("by_model", [])}
    inflight = inflight_snapshot()
    sw = dict(_switch_state)
    usage = compute_savings()
    all_time = {m["model"]: m for m in usage.get("by_model", [])}
    total_req = max(1, sum(m["req"] for m in by_model.values()))
    total_gen = sum((m.get("gen_s") or 0) for m in by_model.values()) or 0.0
    total_tok = sum((m.get("in", 0) + m.get("out", 0)) for m in by_model.values()) or 0
    total_vram = sum((g.get("total") or 0) for g in (cached("gpu", 2, get_gpu) or [])) or 0
    loaded_since = {}
    try:
        for e in tel().events(type="model.loaded", limit=200):
            loaded_since.setdefault(e["entity_id"], e["ts"])
    except Exception:
        pass
    out = []
    for m in installed:
        name = m["name"]
        if sw.get("model") == name and sw.get("state") in ("loading", "unloading", "waiting"):
            state = "loading"
        elif sw.get("model") == name and str(sw.get("state", "")).startswith("error"):
            state = "error"
        elif name in loaded:
            state = "loaded"
        else:
            state = "unloaded"
        pl = by_place.get(name)
        gpus = ({int(g): {"model_mib": v.get("model_mib"), "kv_mib": v.get("kv_mib")}
                 for g, v in pl["gpus"].items() if (v.get("model_mib") or 0) > 0} if pl else None)
        act = sum(1 for r in inflight if r["model"] == name and r["phase"] != "queued")
        q = sum(1 for r in inflight if r["model"] == name and r["phase"] == "queued")
        bm = by_model.get(name) or {}
        at = all_time.get(name) or {}
        res = None
        if name in loaded:
            since_ts = loaded_since.get(name) or (pl["ts"] if pl else None)
            res = round(time.time() - since_ts) if since_ts else None
        vram_mib = sum((v.get("model_mib") or 0) + (v.get("kv_mib") or 0) for v in (gpus or {}).values())
        out.append({
            "name": name, "state": state, "size": m.get("size", 0), "modified": m.get("modified"),
            "loaded": loaded.get(name), "gpus": gpus, "placed_at": pl["ts"] if pl else None,
            "residency_s": res,
            "distribution": {"traffic": round(100.0 * bm.get("req", 0) / total_req, 1) if by_model else None,
                             "compute": round(100.0 * (bm.get("gen_s") or 0) / total_gen, 1) if total_gen else None,
                             "tokens": round(100.0 * (bm.get("in", 0) + bm.get("out", 0)) / total_tok, 1) if total_tok else None,
                             "vram": round(100.0 * vram_mib / total_vram, 1) if (total_vram and name in loaded and gpus) else None},
            "meta": model_meta(name), "override": get_override() == name,
            "alias_default": name in set(MODEL_ALIASES.values()),
            "live": {"active": act, "queued": q},
            "range": {"req": bm.get("req", 0), "ok": bm.get("ok", 0), "failed": bm.get("failed", 0),
                      "in": bm.get("in", 0), "out": bm.get("out", 0), "share": bm.get("share"),
                      "tok_s": bm.get("tok_s"), "ttft_p50_ms": bm.get("ttft_p50_ms"),
                      "p50_ms": bm.get("p50_ms"), "p95_ms": bm.get("p95_ms"),
                      "queue_p95_ms": bm.get("queue_p95_ms"), "gen_s": bm.get("gen_s"),
                      "gen_s_per_req": bm.get("gen_s_per_req"), "fallback": bm.get("fallback", 0),
                      "capped": bm.get("capped", 0)},
            "all_time": {"req": at.get("req", 0), "in": at.get("in", 0), "out": at.get("out", 0),
                         "saved": at.get("saved", 0), "rel_req": at.get("rel_req", 0),
                         "empty": at.get("empty", 0), "capped": at.get("capped", 0),
                         "bad_json": at.get("bad_json", 0)},
        })
    # models the store saw that are no longer installed (deleted): still objects
    known = {m["name"] for m in out}
    for name, bm in by_model.items():
        if name not in known and name != "?":
            out.append({"name": name, "state": "unavailable", "size": 0, "meta": {}, "gpus": None,
                        "live": {"active": 0, "queued": 0}, "range": bm, "all_time": all_time.get(name) or {}})
    out.sort(key=lambda x: (-x["range"].get("req", 0), x["name"]))
    label = RANGE_LABELS.get(range_name, "the range")
    return {"range": range_name, "models": out, "switch": sw, "override": get_override(),
            "aliases": MODEL_ALIASES, "insights": health.model_insights(out, label)}


RANGE_LABELS = {"15m": "the last 15 min", "1h": "the last hour", "6h": "the last 6 h",
                "24h": "the last 24 h", "7d": "the last 7 days"}


def previous_stats(name):
    """The same-length period before the range, for period-over-period deltas (GW-INT-008)."""
    secs = telemetry.range_seconds(name)
    until = time.time() - secs
    return cached(f"stats_prev:{name}", 30, lambda: tel().stats(until - secs, until, telemetry.range_step(name)))


def intelligence(name):
    """Deterministic findings and recommendations over the range (GW-INT-003..005,
    GW-INT-009, GW-INT-010) plus the previous-period stats for comparison."""
    name = name if name in telemetry.RANGES else "1h"
    label = RANGE_LABELS.get(name, "the range")
    st = range_stats(name)
    since = time.time() - telemetry.range_seconds(name)
    summ = cached(f"gpu_summary:{name}", 30, lambda: tel().gpu_summary(since, time.time()))
    findings = []
    findings += health.gpu_insights(summ, label)
    findings += health.capacity_insights(st, summ, label)
    try:
        findings += (cached(f"models:{name}", 10, lambda: models_console(name)) or {}).get("insights") or []
    except Exception:
        pass
    live = cached("health", 3, health_report)
    recs = health.recommendations(findings + (live.get("reasons") or []))
    # queue bottlenecks (GW-INT-003): who waited and who held the slot
    holders = sorted(((m["model"], m.get("gen_s") or 0) for m in st.get("by_model", [])), key=lambda x: -x[1])[:5]
    waiters = sorted(((m["model"], m.get("queue_s") or 0) for m in st.get("by_model", [])), key=lambda x: -x[1])[:5]
    stages = sorted(((g["stage"], g["queue_s"]) for g in st.get("by_stage", [])), key=lambda x: -x[1])[:5]
    sources = sorted(((g["source"], g.get("queue_s") or 0) for g in st.get("by_source", [])), key=lambda x: -x[1])[:5]
    return {"range": name, "findings": findings, "recommendations": recs,
            "queue": {"queued_share": st.get("queued_share"), "wait": st.get("queue_ms"),
                      "held_by": holders, "waited": waiters, "stages": stages, "sources": sources},
            "previous": previous_stats(name), "current": st,
            "episodes": cached(f"episodes:{name}", 15, lambda: tel().anomaly_episodes(since))}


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
            emit_event("model.switched", f"{model} loaded and serving the alias tags",
                       entity_type="model", entity_id=model)
            log(f"[switch] {model} ready"
                + (f" (caps: {', '.join(sorted(caps))})" if caps else ""))
            if caps is not None and "vision" not in caps:
                log(f"[switch] note: {model} has NO vision — requests carrying images "
                    f"will be capability-rerouted to a vision model")
        except Exception as e:
            _switch_state["state"] = f"error: {e}"
            log(f"[switch] FAILED loading {model}: {e!r}")
            emit_event("model.load_failed", f"{model}: {e!r}", severity="error",
                       entity_type="model", entity_id=model)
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
        "gpu": [dict(g, state=g.get("state") or health.gpu_state(g)) for g in (cached("gpu", 2, get_gpu) or [])],
        "loaded": cached("loaded", 2, get_loaded),
        "installed": cached("installed", 15, get_installed),
        "procs": cached("procs", 4, get_procs),
        "task": cached("task", 20, get_task),
        "usage": compute_savings(),
        "policy": policy_snapshot(),
        "inflight": inflight_snapshot(),
        "recent": list(_recent),
        "proxy": list(_proxy),
        "placements": cached("placements", 5, lambda: tel().placements()),
        "events": cached("events", 3, lambda: tel().events(limit=25)),
        "health": cached("health", 3, health_report),
        "stats15": range_stats("15m"),
    }


def range_stats(name):
    """Store.stats() over a named range, cached a few seconds: the header polls it."""
    since, until, step = time.time() - telemetry.range_seconds(name), time.time(), telemetry.range_step(name)
    return cached(f"stats:{name}", 5, lambda: tel().stats(since, until, step))


def backend_ok():
    """Is Ollama answering? Probed at most every 5 s."""
    def probe():
        return "error" not in (upstream_json("/api/ps", timeout=3) or {"error": 1})
    return cached("backend_ok", 5, probe)


def health_report():
    """The deterministic health + attention list (GW-OV-002 / GW-OV-007)."""
    now = time.time()
    gpus = cached("gpu", 2, get_gpu) or []
    summ = cached("gpu_summary15", 30, lambda: tel().gpu_summary(now - 900, now))
    by_gpu = {x["gpu"]: x for x in summ}
    for g in gpus:
        g["state"] = health.gpu_state(g, (by_gpu.get(g["index"]) or {}).get("idle_alloc_ratio"))
    rep = health.health(range_stats("15m"), gpus, inflight_snapshot(), summ,
                        backend_ok=backend_ok(), stats1h=range_stats("1h"))
    rep["gpu_summary15"] = summ
    return rep


def gpu_console(name, since, until, step):
    """The GPU page over a range (GW-GPU-008..026): series, per-GPU summary and
    insights, the models placed on each card with their weight/KV allocation,
    what is running or queued on it now, its context occupancy and its output
    throughput over the range — all from measured records."""
    series = tel().gpu_series(since, until, step)
    summary = tel().gpu_summary(since, until)
    label = {"15m": "the last 15 min", "1h": "the last hour", "6h": "the last 6 h",
             "24h": "the last 24 h", "7d": "the last 7 days"}.get(name, "the range")
    insights = health.gpu_insights(summary, label)
    placements = cached("placements", 5, lambda: tel().placements())
    loaded = {m["name"] for m in cached("loaded", 2, get_loaded)}
    st = range_stats(name) if name in telemetry.RANGES else tel().stats(since, until, step)
    by_model = {m["model"]: m for m in st.get("by_model", [])}
    inflight = inflight_snapshot()
    gpus = {}
    for p in placements.values():
        for g, v in p["gpus"].items():
            if (v.get("model_mib") or 0) <= 0:
                continue
            gi = gpus.setdefault(int(g), {"models": [], "active": 0, "queued": 0, "ctx_used": 0,
                                          "ctx_max": 0, "tout": 0, "gen_ms": 0, "req": 0})
            name_ = p.get("model") or p["digest"][:12]
            m = by_model.get(name_) or {}
            gi["models"].append({"model": name_, "loaded": name_ in loaded,
                                 "model_mib": v.get("model_mib"), "kv_mib": v.get("kv_mib"),
                                 "compute_mib": v.get("compute_mib"),
                                 "req": m.get("req", 0), "tok_s": m.get("tok_s"), "share": m.get("share")})
            gi["req"] += m.get("req", 0)
            gi["tout"] += m.get("out", 0)
            for r in inflight:
                if r["model"] == name_:
                    if r["phase"] == "queued":
                        gi["queued"] += 1
                    else:
                        gi["active"] += 1
                        gi["ctx_used"] += (r.get("tokens") or 0) + (r.get("out") or 0)
                        gi["ctx_max"] += r.get("ctx") or 0
    # generation seconds per GPU over the range, for tokens/s and GPU-s per request
    for m in st.get("by_model", []):
        for p in placements.values():
            if p.get("model") == m["model"]:
                for g, v in p["gpus"].items():
                    if (v.get("model_mib") or 0) > 0 and int(g) in gpus:
                        gpus[int(g)]["gen_ms"] += int((m.get("gen_s") or 0) * 1000)
    for gi in gpus.values():
        gi["models"].sort(key=lambda x: -(x["model_mib"] or 0))
    for sm in summary:
        gi = gpus.get(sm["gpu"])
        sm["tokens_out"] = gi["tout"] if gi else 0
        sm["tokens_per_wh"] = round(gi["tout"] / sm["energy_wh"], 1) if (gi and sm.get("energy_wh")) else None
    return {"range": name, "since": since, "until": until, "step": step,
            "series": series, "summary": summary, "insights": insights,
            "per_gpu": {str(k): v for k, v in gpus.items()},
            "unavailable": {"process_mapping": "WSL2 hides process names and per-process memory from nvidia-smi",
                            "kv_cache_usage": "Ollama exposes the KV cache allocation at load, not its use"}}


def _range_bounds(q):
    """(since, until, step) for a ?range= query (15m/1h/6h/24h/7d, default 1h)."""
    name = (q.get("range") or ["1h"])[0]
    until = time.time()
    return until - telemetry.range_seconds(name), until, telemetry.range_step(name)


def telemetry_api(path, query):
    """GET /_dash/{stats,requests,request,events,gpu,placements,gpu_summary}."""
    q = parse_qs(query)
    one = lambda k, d=None: (q.get(k) or [d])[0]   # noqa: E731
    since, until, step = _range_bounds(q)
    if path == "/_dash/stats":
        name = (q.get("range") or ["1h"])[0]
        return range_stats(name) if name in telemetry.RANGES else tel().stats(since, until, step)
    if path == "/_dash/health":
        return health_report()
    if path == "/_dash/requests":
        return {"rows": tel().requests(
            since=since, until=until, kind=one("kind"), model=one("model"), source=one("source"),
            status=one("status"), route=one("route"), run_id=one("run"), task_id=one("task"),
            q=one("q"), min_ms=int(one("min_ms", 0) or 0),
            limit=min(int(one("limit", 200)), 2000), offset=int(one("offset", 0)))}
    if path == "/_dash/request":
        return tel().request(int(one("id", 0))) or {"error": "no such request"}
    if path == "/_dash/events":
        return {"rows": tel().events(
            since=since, until=until, type=one("type"), severity=one("severity"),
            entity_type=one("entity_type"), entity_id=one("entity_id"),
            correlation_id=one("correlation"), limit=min(int(one("limit", 200)), 2000))}
    if path == "/_dash/gpu":
        return gpu_console((q.get("range") or ["1h"])[0], since, until, step)
    if path == "/_dash/placements":
        return tel().placements()
    if path == "/_dash/models":
        return models_console((q.get("range") or ["1h"])[0])
    if path == "/_dash/intel":
        return intelligence((q.get("range") or ["1h"])[0])
    if path == "/_dash/runs":
        return {"rows": tel().runs(project=one("project"), limit=min(int(one("limit", 50)), 500))}
    if path == "/_dash/trace":
        return tel().trace(run_id=one("run"), task_id=one("task"), project=one("project"),
                           limit=min(int(one("limit", 400)), 2000),
                           placements=cached("placements", 5, lambda: tel().placements()))
    if path == "/_dash/telemetry":
        return {"file": TELEMETRY_FILE, "counts": tel().counts()}
    return None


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
        if self.path.startswith("/ui/"):
            got = ui_file(self.path.split("?", 1)[0][4:])
            if got:
                self._send_bytes(200, got[1], got[0], [("Cache-Control", "no-cache")])
            else:
                self._send_bytes(404, "text/plain", b"not found")
            return
        if self.path.startswith("/_dash/") and not self._authorised():
            self._deny()
            return
        if self.path.split("?", 1)[0] == "/_dash/data":
            self._send_bytes(200, "application/json", json.dumps(dash_data()).encode())
            return
        if self.path.split("?", 1)[0] in ("/_dash/stats", "/_dash/requests", "/_dash/request",
                                          "/_dash/events", "/_dash/gpu", "/_dash/placements",
                                          "/_dash/telemetry", "/_dash/health", "/_dash/runs",
                                          "/_dash/trace", "/_dash/models", "/_dash/intel"):
            u = urlparse(self.path)
            try:
                body = telemetry_api(u.path, u.query)
            except Exception as e:
                body = {"error": str(e)}
            self._send_bytes(200, "application/json", json.dumps(body, default=str).encode())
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
            emit_event("model.unloaded", f"{model} unloaded from the dashboard",
                       entity_type="model", entity_id=model)
            with _cache_lock:
                _cache.pop("loaded", None); _cache.pop("gpu", None)
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "switch" and model in installed:
            set_override(model)
            log(f"[dash] switch requested -> {model} (Cline tags now served by it)")
            emit_event("routing.override", f"alias tags now served by {model}",
                       entity_type="model", entity_id=model)
            threading.Thread(target=do_switch, args=(model,), daemon=True).start()
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "use_default":
            set_override(None)
            log("[dash] model override cleared — back to alias defaults")
            emit_event("routing.override_cleared", "alias tags back to their defaults")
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
                emit_event("model.pull", f"pull requested: {model}", entity_type="model",
                           entity_id=model)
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
            emit_event("model.deleted", f"{model} deleted from disk", severity="warning",
                       entity_type="model", entity_id=model)
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "reset_usage":
            with _usage_lock:
                _usage.update({"requests": 0, "input_tokens": 0, "output_tokens": 0,
                               "by_model": {}, "months": {}, "days": {},
                               "since": datetime.now().strftime("%Y-%m-%d")})
                save_usage()
            log("[dash] usage/savings counters reset")
            emit_event("usage.reset", "usage counters reset from the dashboard", severity="warning")
            self._send_bytes(200, "application/json", b'{"ok":true}')
        elif action == "cancel":
            # Abort a live generation (GW-ACT-011): the client gets a clean end.
            try:
                rid = int(body.get("id"))
            except (TypeError, ValueError):
                rid = None
            r = inflight_cancel(rid)
            if r:
                log(f"[dash] cancelled #{rid} {r.get('model')} ({r.get('phase')})")
                emit_event("request.cancelled", f"#{rid} {r.get('model')} cancelled from the dashboard",
                           severity="warning", entity_type="request", entity_id=rid,
                           meta={"model": r.get("model"), "phase": r.get("phase")}, correlation_id=rid)
            self._send_bytes(200, "application/json",
                             json.dumps({"ok": True, "cancelled": bool(r)}).encode())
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
        # why THIS model: explicit tag, alias default, dashboard override, complexity
        # rule, capability reroute or fallback (GW-ACT-013). One word, on every row.
        route = "alias" if requested.strip() in MODEL_ALIASES else "explicit"
        # Dashboard model override: Cline keeps sending its alias tag unchanged;
        # if an override is active, serve those requests with the chosen model.
        ov = get_override()
        if ov and requested.strip() in MODEL_ALIASES:
            model = ov
            route = "override"
        ptok = estimate_tokens(body)
        ctx = choose_ctx(ptok)
        streaming = body.get("stream", True) is not False
        if ENABLE_COMPLEXITY_ROUTING and ptok < COMPLEXITY_TOKEN_THRESHOLD and not body.get("tools"):
            model = COMPLEXITY_SMALL_MODEL
            route = "complexity"
        corr = {field: (self.headers.get(h) or "").strip()[:120] or None
                for h, field in CORRELATION_HEADERS.items()}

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
                route = "capability"
                emit_event("route.capability", f"{model} lacks [{missing}] -> serving {alt}",
                           severity="info", entity_type="model", entity_id=model,
                           meta={"missing": missing, "alt": alt})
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

        # fallbacks must also be able to serve the request — skip incapable ones
        chain = [m for m in build_chain(model) if m == model or supports(m, needs)]
        read_timeout = READ_TIMEOUT_STREAM if streaming else READ_TIMEOUT_NONSTREAM
        t0 = time.monotonic()
        _stats["total"] += 1
        _ua = self.headers.get("User-Agent", "") or ""
        _client = (self.client_address[0] if self.client_address else "") or ""
        _src = classify_source(_ua, _client, self.path, bool(body.get("tools")), requested)
        rid = inflight_start(self.path, model, ptok, streaming, eff_cap,
                             source=_src, ua=_ua[:160], client=_client, ctx=ctx)
        log(f"#{rid} {self.path} model={model}{note} ~{ptok}tok -> num_ctx={ctx} stream={streaming}{tnote}"
            + (f" task={corr['task_id']}/{corr['stage']}" if corr.get("task_id") else ""))
        _wall0 = time.time()
        base_row = {"id": rid, "ts": _wall0, "path": self.path, "requested": requested,
                    "tokens": ptok, "stream": streaming, "why": why,
                    "source": _src, "ua": _ua[:160], "client": _client, **corr}

        # inflight_end() is guaranteed by the finally below. Without it, any exit path
        # that skips the explicit cleanup — a client disconnect while we send response
        # headers, fallback exhaustion, an encode error — leaks the tracker entry, which
        # then sits on the dashboard stuck at "connecting…" until the 30-min stale sweep.
        try:
            with _gen_lock:
                inflight_update(rid, phase="running", run_at=time.monotonic())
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
                    inflight_update(rid, gen_start=time.monotonic(), first_byte=None)
                    try:
                        resp = open_upstream("/api/chat" if oai else self.path,
                                             data, read_timeout)
                        inflight_attach(rid, resp)   # register for the watchdog before we block
                        first = resp.read(1)
                        if not first:
                            raise IOError("empty upstream response")
                    except Exception as e:
                        with _inflight_lock:
                            _row = _inflight.get(rid) or {}
                            _ab, _cancelled = _row.get("aborted"), _row.get("cancelled")
                        if _ab:
                            # an operator cancel or a watchdog abort during prefill is
                            # not an upstream failure: no fallback, one honest record
                            status = "cancelled" if _cancelled else "aborted"
                            log(f"  #{rid} {status} before first byte ({m}): {_ab}")
                            record({**base_row, "t": _now(), "ts_end": time.time(),
                                    "model": m, "in": 0, "out": 0, "ctx": ctx,
                                    "fallback": m != model,
                                    "route": "fallback" if m != model else route,
                                    "status": status, "error": _ab, **inflight_timings(rid),
                                    "ms": int((time.monotonic() - t0) * 1000)})
                            err = {"error": {"message": f"gateway: request {status}: {_ab}",
                                             "type": "cancelled"}} if oai else {"error": f"gateway: {status}: {_ab}"}
                            self._send_bytes(499 if _cancelled else 504, "application/json",
                                             json.dumps(err).encode())
                            return
                        # surface Ollama's actual error message (e.g. "model does not
                        # support images"), not just the bare status code
                        detail = ""
                        if isinstance(e, urllib.error.HTTPError):
                            try:
                                detail = e.read(300).decode("utf-8", "replace").strip()
                            except Exception:
                                pass
                        last = (i == len(chain) - 1)
                        log(f"  #{rid} attempt {m} failed: {e!r}"
                            + (f" — {detail}" if detail else "")
                            + ("" if last else " -> falling back"))
                        emit_event("route.attempt_failed" if not last else "request.failed",
                                   f"#{rid} {m}: {e!r}" + (f" — {detail}" if detail else ""),
                                   severity="warning" if not last else "error",
                                   entity_type="model", entity_id=m,
                                   meta={"detail": detail, "last": last, "requested": requested},
                                   correlation_id=rid)
                        if last:
                            _stats["errors"] += 1
                            record({**base_row, "t": _now(), "ts_end": time.time(),
                                    "model": m, "in": 0, "out": 0, "ctx": ctx,
                                    "fallback": m != model,
                                    "route": "fallback" if m != model else route,
                                    "status": "FAILED", "error": (detail or repr(e))[:300],
                                    **inflight_timings(rid),
                                    "ms": int((time.monotonic() - t0) * 1000)})
                            msg = f"gateway: all models failed, last {m}: {e}"
                            err = ({"error": {"message": msg, "type": "upstream_error"}}
                                   if oai else {"error": msg})
                            self._send_bytes(504, "application/json", json.dumps(err).encode())
                        continue

                    fell_back = (m != model)
                    if fell_back:
                        _stats["fallbacks"] += 1
                        log(f"  #{rid} served by fallback {m}")
                        emit_event("route.fallback", f"#{rid} served by fallback {m} (wanted {model})",
                                   severity="warning", entity_type="model", entity_id=m,
                                   meta={"wanted": model, "requested": requested},
                                   correlation_id=rid)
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
                        status = final_status(rid)
                        if status != "ok":
                            log(f"  #{rid} {status} mid-stream ({m}): stream closed")
                    except Exception as e:
                        # distinguish a watchdog abort from an ordinary client/upstream drop
                        with _inflight_lock:
                            _row = _inflight.get(rid) or {}
                            ab, cancelled = _row.get("aborted"), _row.get("cancelled")
                        if ab:
                            status = "cancelled" if cancelled else "aborted"
                            log(f"  #{rid} {status} mid-stream ({m}): {ab}")
                        else:
                            status = "drop"
                            log(f"  mid-stream drop ({m}): {e!r}")
                    tin, tout, done_reason = extract_token_counts(buf)
                    shape = extract_reply_shape(buf)
                    flags = reply_flags(shape, done_reason, bool(payload.get("format")))
                    add_usage(m, tin, tout, flags)
                    if "empty" in flags:
                        log(f"  #{rid} [EMPTY{':reasoning' if 'empty_reasoning' in flags else ''}] {m} produced no answer: "
                            f"content=0 thinking={shape[1]} chars out={tout} done={done_reason or '?'}")
                    if "bad_json" in flags:
                        log(f"  #{rid} [BAD-JSON] {m} structured output requested but the reply does not parse ({shape[0]} chars)")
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
                        log(f"  #{rid} [CAPPED:{cap_kind}] {m} stopped at out={tout} in={tin} "
                            f"ctx={ctx} cap={eff_cap}")
                    self.close_connection = True
                    if cap_kind == "context":
                        emit_event("request.capped_context",
                                   f"#{rid} {m}: prompt filled the {ctx} window (in={tin} out={tout})",
                                   severity="warning", entity_type="model", entity_id=m,
                                   meta={"ctx": ctx, "in": tin, "out": tout}, correlation_id=rid)
                    record({**base_row, "t": _now(), "ts_end": time.time(),
                            "model": m, "in": tin, "out": tout, "ctx": ctx,
                            "cap_kind": cap_kind,
                            "route": "fallback" if fell_back else route,
                            **inflight_timings(rid),
                            "fallback": fell_back, "status": status,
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
#: The UI is static files in ui/ beside this module (GW-TEL-005 / GR-008): read per
#: request, so an edit shows on refresh and never costs a restart of the model
#: proxy. Nothing is compiled into this file any more.
UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")
UI_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8", ".svg": "image/svg+xml",
            ".png": "image/png", ".json": "application/json", ".map": "application/json",
            ".woff2": "font/woff2", ".ico": "image/x-icon"}


def ui_file(name):
    """(bytes, content-type) for a file under ui/, or None. Rejects any path that
    leaves the directory."""
    safe = os.path.normpath("/" + name).lstrip("/")
    path = os.path.join(UI_DIR, safe)
    if not path.startswith(UI_DIR + os.sep) or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        with open(path, "rb") as fh:
            return fh.read(), UI_TYPES.get(ext, "application/octet-stream")
    except OSError as e:
        log(f"[ui] cannot read {safe}: {e}")
        return None


def dashboard_page() -> bytes:
    got = ui_file("index.html")
    if got:
        return got[0]
    return (b"<!doctype html><meta charset=utf-8><title>Gateway</title>"
            b"<p style='font:14px sans-serif;padding:24px'>The dashboard files are missing: "
            b"expected <code>ui/index.html</code> beside gateway.py.</p>")




def main():
    load_usage()
    load_control()
    load_notes()
    tel()
    emit_event("gateway.started", f"gateway started on :{LISTEN_PORT} (pid {os.getpid()})",
               meta={"port": LISTEN_PORT, "upstream": UPSTREAM})
    threading.Thread(target=gpu_sampler, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    threading.Thread(target=journal_follower, daemon=True).start()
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
    def _stop(signum, _frame):
        emit_event("gateway.stopping", f"gateway stopping (signal {signum})", severity="warning",
                   meta={"inflight": len(inflight_snapshot())})
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    sys.exit(main())
