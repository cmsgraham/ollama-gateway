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
import fnmatch
import shlex
import select
import signal
import socket
import http.client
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
import gpupv      # noqa: E402  (the host GPU link: streamed nvidia-smi, kernel dxg lines, the verdict)
import ops        # noqa: E402  (operator panels: backups, model swaps, local-builder success)
import gpulease   # noqa: E402  (GPU leases: the gateway arbitrates the cards between Ollama and other programs)
import orchestrator  # noqa: E402  (GPU orchestrator: named workloads, the auto/manual switch, the view)
import claude_usage  # noqa: E402  (Claude plan history from the Claude Code transcripts)
import imagechat     # noqa: E402  (Image chat: prompt writer -> ComfyUI FLUX.2 -> picture, fixes by chat)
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
        entry = {"name": name, "url": url}
        if item.get("root"):          # optional: the project's checkout, for panels that read its files
            entry["root"] = str(item["root"])
        out.append(entry)
    return out


_project_roots = {}


def agentci_project_root(name, base_url, ttl=3600):
    """The project's checkout: the registry's "root" when given, else the project_root
    its agent-ci API reports (cached an hour; None while the API is down)."""
    for p in agentci_projects():
        if p["name"] == name and p.get("root"):
            return p["root"]
    hit = _project_roots.get(base_url)
    if hit and hit[0] > time.time():
        return hit[1]
    try:
        with urllib.request.urlopen(base_url + "/api/status", timeout=20) as r:
            root = (json.loads(r.read()) or {}).get("project_root")
    except Exception:
        root = None
    if root:
        _project_roots[base_url] = (time.time() + ttl, root)
    return root


def agentci_weekly(name, base_url, query):
    """Local-builder success per week for one project (see ops.builder_weekly)."""
    from urllib.parse import parse_qs
    root = agentci_project_root(name, base_url)
    if not root:
        return {"project": name, "error": "project root unknown (agent-ci API offline?)"}
    try:
        weeks = max(4, min(int((parse_qs(query or "").get("weeks") or ["12"])[0]), 52))
    except ValueError:
        weeks = 12
    res = dict(ops.builder_report(root, weeks=weeks))
    res["project"] = name
    return res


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
    req = urllib.request.Request(backend_for(model) + "/api/chat", data=payload,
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
# Several Ollama instances, one per GPU (2026-09-28): GATEWAY_UPSTREAMS="http://127.0.0.1:11435,http://127.0.0.1:11436".
# The first is the primary for everything that touches the SHARED model store (tags, pulls, deletes, show).
# Generation is routed per model: a pin in backends.json, else the backend where the model is loaded right now,
# else where it was placed before, else the least-loaded backend; a new model is placed the first time it is
# asked for and the placement is remembered, so pulling a model needs no configuration.
BACKENDS = [u.strip().rstrip("/") for u in os.environ.get("GATEWAY_UPSTREAMS", UPSTREAM).split(",") if u.strip()] or [UPSTREAM]
UPSTREAM = BACKENDS[0]
BACKENDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backends.json")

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
AGENTIC_CTX_BY_MODEL = {    # Per-model CEILING for the growing optimizer below (the max window the model may use).
                            # The optimizer keeps the ACTUAL window proportional to the prompt, so a model only
                            # reaches its ceiling on a genuinely huge conversation. A model NOT listed here uses
                            # AGENTIC_CTX as its ceiling.
    "qwen3.8:27b-uncensored": 262144,
    "qwen3.8:27b-uncensored-64k": 65536,
}   # pooled 48GB (both 3090s). Was {qwen3-coder:30b:163840} only because single-GPU could not fit 35GB; reverted 2026-09-29.
                            # qwen3.8:27b was pinned at 163840 for one hour on 2026-10-05 on a wrong estimate (65 attention
                            # layers); the architecture is hybrid and measured 23.0 GB resident at 163840, ~26 GB at 262144.

# --- growing context optimizer for agentic clients (Cline) (2026-10-26) --------------------
# A FIXED agentic window is wrong in one direction: too small refuses a grown conversation
# (66k prompt > 64k window), too large is slow on every short turn (big KV setup) and may not
# fit beside other GPU users. Instead, size num_ctx to the prompt from a ladder and GROW with
# the conversation: short threads run at a small fast window; the window steps up (one model
# reload) only when the prompt climbs past it, with slack so it doesn't re-cross next turn; and
# it steps back DOWN only when a clearly smaller conversation starts (a new Cline task), so a
# normal turn-to-turn wobble never triggers a reload. Capped per model by AGENTIC_CTX_BY_MODEL.
AGENTIC_CTX_LADDER = [32768, 65536, 98304, 131072, 163840, 196608, 262144]
AGENTIC_GROW_HEADROOM = 1.25   # when growing, pick a bucket ~25% above the need so it has room to grow into
AGENTIC_SHRINK_BELOW = 0.45    # only shrink when the need drops below this fraction of the current window
_agentic_ctx_last = {}         # model -> last chosen num_ctx (hysteresis; avoids reload churn)
_agentic_ctx_lock = threading.Lock()


def agentic_ctx_ceiling(model):
    return AGENTIC_CTX_BY_MODEL.get(model, AGENTIC_CTX)


def choose_agentic_ctx(model, prompt_tokens):
    """The num_ctx to run `model` at for an agentic request of `prompt_tokens`: the smallest
    ladder bucket that holds the prompt + an output budget, grown with slack and never shrunk
    except for a clearly smaller conversation. Returns a value <= the model's ceiling."""
    ceil = agentic_ctx_ceiling(model)
    need = int(prompt_tokens * CTX_ESTIMATE_SAFETY) + max(OUTPUT_HEADROOM_TOKENS, CTX_MIN_OUTPUT)
    ladder = [b for b in AGENTIC_CTX_LADDER if b <= ceil] or [min(AGENTIC_CTX_LADDER[0], ceil)]
    target = next((b for b in ladder if b >= need), ladder[-1])
    with _agentic_ctx_lock:
        last = _agentic_ctx_last.get(model)
        if last is None or target > last:                      # first use, or the prompt outgrew the window
            grow = next((b for b in ladder if b >= int(need * AGENTIC_GROW_HEADROOM)), ladder[-1])
            chosen = max(grow, target)
        elif target < last and need <= last * AGENTIC_SHRINK_BELOW:  # a new, clearly smaller conversation
            chosen = target
        else:                                                   # absorb the wobble, keep the window (no reload)
            chosen = last
        _agentic_ctx_last[model] = chosen
    return chosen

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

# --- cost module (single-tenant today; built to escalate) -----------------------------
# Everything the gateway serves is metered and valued here: LLM tokens (PRICING, above)
# and GPU-lease hours (below), for any client that leases a card -- VoiceStudio/TTS today,
# any future engine, no per-service code. The number is "value / cost avoided vs cloud"
# for now; the SAME per-client figures become per-customer billing the day friends or
# customers use the gateway. To escalate: map client -> tenant, make these rates a
# {tenant: rates} table with a default, and export per-tenant/period from compute_savings.
# cap_hours bounds one lease so an abandoned one (closed only at a gateway restart) cannot
# inflate the total. Rates are symbolic-but-realistic; edit freely.
GPU_PRICING = {"per_gpu_hr": 1.00, "cap_hours": 4.0, "label": "cloud GPU rental ($/GPU-hr)"}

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

# Prefill allowance — how long a request may wait for its FIRST token (2026-09-29).
# A cold model reads a 172k-token agentic prompt in ~4.5 min (650-900 tok/s measured on the
# two 3090s at the pinned window), and Ollama sends nothing, not even headers, until the
# first token exists. The flat 180 s socket timeout cut every such request at 50-74% of
# its prompt, fell back to a second cold model (which evicted the first and its prompt
# cache), then to qwen3:8b whose 40k window truncated the prompt for a client that had
# already left — and the next retry started cold again. So the wait for the first token
# is now sized from the prompt: load time + calibrated prompt tokens / a floor reading
# speed, never below the old timeouts. The watchdog enforces it (and can now close a
# request that is still in prefill); the socket timeout is only a backstop behind it.
PREFILL_LOAD_SECONDS = 90     # a cold load of the pinned window, before reading starts
PREFILL_FLOOR_TOK_S = 400     # slowest reading speed the allowance is sized for
PREFILL_BACKSTOP_SECONDS = 15   # the socket timeout sits this far behind the watchdog
# estimate_tokens() counts characters; agentic prompts (code, tool schemas, tool calls)
# tokenize denser. The ratio actual/estimated is LEARNED per source from completed
# requests (the highest of the last ESTIMATE_RATIO_KEEP); until one is seen the default
# applies. It scales time allowances only — never the context window.
ESTIMATE_RATIO_DEFAULT = 2.0
ESTIMATE_RATIO_MAX = 3.0
ESTIMATE_RATIO_KEEP = 20
# A prompt above this that runs out of prefill time is SLOW READING, not a wedged model:
# no fallback (a second cold model only evicts the first and its cache) — the request
# ends with an honest 504 and the retry resumes from what the model has already read.
# At or below it a timeout means the model is wedged, and the chain is walked as before.
PREFILL_NO_FALLBACK_TOKENS = 32768
# Prompts at or below this fit every model that can chat: their fallbacks are not looked up.
FIT_CHECK_MIN_TOKENS = 8192
# End a request whose client hung up while it was queued or in prefill, instead of
# generating for nobody while everything else waits for the slot.
ABORT_ON_CLIENT_GONE = True
# A client may pin its model and declare its own wait (2026-11-03). agent-ci's checkers
# (reviewer, test auditor, architect) must never be answered by another model: the chain
# is all Qwen, and a Qwen answer to a gemma4 review is the builder's family judging its own
# work (TASK-5.4, #706). A thinking reviewer also writes nothing visible for minutes, so a
# non-streaming review outlived the prompt-sized allowance (749 s) that its client, waiting
# 1200 s, never asked for. FALLBACK "none" keeps the request on its model (a timeout is an
# honest 504); WAIT raises the first-token allowance to what the client will wait, capped.
CLIENT_FALLBACK_HEADER = "X-Gateway-Fallback"
CLIENT_WAIT_HEADER = "X-Gateway-Wait-Seconds"
CLIENT_WAIT_MAX_SECONDS = 3600

# ---- the standard answers to the same problem (2026-09-29, after research) ----------
# 1. An oversized prompt is REFUSED, not cut. Ollama truncates by default (it first drops
#    whole old messages, then keeps about half the window) and answers 200 as if nothing
#    happened. With `truncate: false` it answers 400 with the exact counts in well under a
#    second; the gateway passes that on in the contract every agent client understands
#    (HTTP 400, code context_length_exceeded), so the client compacts the conversation.
#    `shift` is never sent: it is a launch flag of the runner and a change reloads the model.
REFUSE_OVERSIZED_PROMPTS = True
# 2. Clients stop waiting for a response after a fixed time (Cline and Node's undici: 300 s
#    to the response headers, 300 s between chunks) and Ollama sends nothing until the first
#    token. So for a STREAMING request the gateway sends the response headers itself once
#    the request has been silent for HEADERS_HOLD_SECONDS, then a keep-alive every
#    HEARTBEAT_SECONDS until output flows: a blank line on the NDJSON stream (clients skip
#    it), a comment line on the SSE stream (the SSE standard's own keep-alive). The hold
#    exists because once headers are sent the status is committed to 200: an error that
#    arrives inside the hold (unknown model, a refused prompt, a failed load) still gets
#    its real HTTP status; one that arrives later is reported in-band, as Ollama and
#    OpenRouter do. A prompt that may not fit is held longer, so its refusal stays a 400.
EARLY_HEADERS = True
HEADERS_HOLD_SECONDS = 60
HEADERS_HOLD_OVERSIZE_SECONDS = 240
HEARTBEAT_SECONDS = 15
# 3. An agentic task keeps its model (and the prompt it has read) loaded this long after
#    its last request, instead of OLLAMA_KEEP_ALIVE. Every slow first token in the week
#    before this followed an idle gap longer than the 30 min keep-alive. Ollama still
#    unloads it when another model needs the memory. None = leave it to Ollama.
AGENTIC_KEEP_ALIVE = "2h"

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
# One follower per Ollama unit (one unit per GPU): OLLAMA_UNITS="ollama.service,ollama-b.service". A unit pinned
# with CUDA_VISIBLE_DEVICES logs its card as CUDA0, so OLLAMA_UNIT_GPUS="ollama.service=0,ollama-b.service=1"
# says which physical GPU each unit's CUDA0 is; without it the journal index is taken as physical.
OLLAMA_UNITS = [u.strip() for u in os.environ.get("OLLAMA_UNITS", OLLAMA_UNIT).split(",") if u.strip()] or [OLLAMA_UNIT]
OLLAMA_UNIT_GPUS = {}
for _kv in os.environ.get("OLLAMA_UNIT_GPUS", "").split(","):
    if "=" in _kv:
        _u, _g = _kv.split("=", 1)
        try:
            OLLAMA_UNIT_GPUS[_u.strip()] = int(_g)
        except ValueError:
            pass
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

_gen_locks = {u: threading.Semaphore(1) for u in BACKENDS}   # one generation at a time PER BACKEND (per GPU)
_gen_lock = _gen_locks[BACKENDS[0]]                          # the primary's lock, for single-backend callers
_place_lock = threading.Lock()
_placement = {"pins": {}, "assigned": {}}                    # model -> backend url; pins are the operator's, assigned ours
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
    if "history-rag" in u:
        return "history RAG"          # names itself; it uses the serving alias, so it must come first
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


def inflight_start(path, model, ptok, streaming, cap=0, source="", ua="", client="", ctx=0,
                   tokens_cal=None, prefill_limit=None, sock=None):
    with _inflight_lock:
        _req_seq[0] += 1
        rid = _req_seq[0]
        now = time.monotonic()
        stall_limit = STALL_ABORT_SECONDS + (ptok // STALL_EXTRA_PER_TOK
                                             if STALL_EXTRA_PER_TOK else 0)
        if tokens_cal is None:
            tokens_cal = calibrated_tokens(ptok, source)
        if prefill_limit is None:
            prefill_limit = prefill_allowance(tokens_cal, streaming)
        _inflight[rid] = {"id": rid, "path": path, "model": model, "tokens": ptok,
                          "stream": streaming, "phase": "queued", "start": now,
                          "queued_at": now, "run_at": None, "wall": time.time(),
                          "last": now, "first_byte": None, "out": 0, "cap": cap,
                          "stall_limit": stall_limit, "ctx": ctx,
                          "tokens_cal": tokens_cal, "prefill_limit": prefill_limit,
                          "sock": sock,
                          "source": source, "ua": ua, "client": client}
    return rid


def close_upstream(resp):
    """End an upstream stream from another thread. close() alone leaves a reader
    blocked in recv() until the next byte arrives; shutting the socket down makes
    that recv return at once, so the handler ends the client's response now."""
    try:
        sock = getattr(resp, "sock", None)  # an HTTPConnection still waiting for its response
        if sock is None:
            sock = resp.fp.raw._sock        # http.client -> socket.SocketIO -> socket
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
        r["abort_kind"] = "operator"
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
            return abort_status(r)
    return "ok"


def abort_status(r):
    """The status of a request the gateway ended: the operator cancelled it, its
    client hung up (drop), or the watchdog aborted it."""
    if r.get("cancelled"):
        return "cancelled"
    return "drop" if r.get("abort_kind") == "client" else "aborted"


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
                        "tokens_cal": r.get("tokens_cal") or 0,
                        "prefill_limit_s": r.get("prefill_limit") or 0,
                        "early_headers": bool(r.get("early_headers")),
                        "source": r.get("source", ""), "ua": r.get("ua", ""),
                        "client": r.get("client", "")})
    out.sort(key=lambda x: x["elapsed_ms"], reverse=True)
    return out


def inflight_attach(rid, resp, anchor=True):
    """Register the upstream connection (while the model reads the prompt) or response
    (once it answers) so the watchdog and the cancel button can close it."""
    with _inflight_lock:
        if rid in _inflight:
            r = _inflight[rid]
            r["resp"] = resp
            if anchor:
                # re-anchor the clocks: time spent QUEUED behind the generation mutex must
                # not count toward the limits of THIS generation
                r["start"] = r["last"] = time.monotonic()


def watchdog_verdict(r, now):
    """(kind, reason) when this in-flight row must be ended, else None. Pure: the
    rules are tested without a server. Three clocks: the wait for the first token
    (sized from the prompt), the silence after it (stall), and the writing time (max)."""
    if r.get("aborted"):
        return None
    if r.get("first_byte") is None:
        if ABORT_ON_CLIENT_GONE and client_gone(r.get("sock")):
            where = "in prefill" if r.get("resp") is not None else "in the queue"
            return ("client", f"client disconnected {where}, before the first token")
        if r.get("resp") is None:
            return None                      # queued: no generation to time yet
        waited = now - r["start"]
        lim = r.get("prefill_limit") or READ_TIMEOUT_STREAM
        if waited > lim:
            return ("prefill", f"no first token in {int(waited)}s (allowance {lim}s for "
                               f"~{r.get('tokens_cal') or r.get('tokens') or 0} prompt tokens)")
        return None
    if r.get("resp") is None:
        return None
    writing = now - r["first_byte"]
    if REQUEST_MAX_SECONDS and writing > REQUEST_MAX_SECONDS:
        return ("max", f"exceeded {REQUEST_MAX_SECONDS}s of output")
    stall = now - r["last"]
    lim = r.get("stall_limit") or STALL_ABORT_SECONDS
    if STALL_ABORT_SECONDS and stall > lim:
        return ("stall", f"no output for {int(stall)}s (limit {lim}s)")
    return None


def watchdog():
    """End a request that waits too long for its first token, stalls, writes for longer
    than REQUEST_MAX_SECONDS, or whose client hung up before the first token — by
    closing its upstream connection. The handler's read then raises, the client gets a
    clean end, and the generation slot is free again. Prevents the 'Cline stuck all
    night' failure mode and, since 2026-09-29, generating for a client that has left."""
    while True:
        time.sleep(WATCHDOG_TICK)
        try:
            now = time.monotonic()
            victims = []
            with _inflight_lock:
                for r in _inflight.values():
                    verdict = watchdog_verdict(r, now)
                    if not verdict:
                        continue
                    kind, reason = verdict
                    r["aborted"] = reason
                    r["abort_kind"] = kind
                    victims.append((r["id"], r["model"], kind, reason,
                                    int(now - r["start"]), r.get("resp"),
                                    r.get("tokens_cal") or 0, r.get("prefill_limit") or 0))
            for rid, model, kind, reason, elapsed, resp, tcal, plim in victims:   # close outside the lock
                if resp is not None:
                    close_upstream(resp)
                if kind != "client":
                    _stats["errors"] += 1
                log(f"[watchdog] {'dropped' if kind == 'client' else 'aborted'} #{rid} {model} — {reason} (elapsed {elapsed}s)")
                etype = {"client": "request.client_gone", "prefill": "request.prefill_timeout"}.get(kind, "request.aborted")
                emit_event(etype, f"watchdog ended #{rid} {model}: {reason}",
                           severity="warning", entity_type="request", entity_id=rid,
                           meta={"model": model, "reason": reason, "kind": kind, "elapsed_s": elapsed,
                                 "prompt_tokens_calibrated": tcal, "prefill_allowance_s": plim},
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
    _gpu_rate = GPU_PRICING["per_gpu_hr"]
    _ls_month, _ls_day = {}, {}
    try:
        _ls = tel().lease_savings(cap_hours=GPU_PRICING["cap_hours"])
        _ls_month, _ls_day = _ls.get("by_month", {}), _ls.get("by_day", {})
        _gpu_clients = [{**_c, "saved": round(_c["gpu_hours"] * _gpu_rate, 4)} for _c in _ls["by_client"]]
        _gpu_saved = round(_ls["total_gpu_hours"] * _gpu_rate, 4)
    except Exception:
        _gpu_clients, _gpu_saved = [], 0.0
    for _m in months:                       # all-in per period: tokens + GPU/voice
        _m["gpu_saved"] = round(_ls_month.get(_m["ym"], 0.0) * _gpu_rate, 4)
        _m["avoided"] = round(_m["saved"] + _m["gpu_saved"], 4)
    for _d in days:
        _d["gpu_saved"] = round(_ls_day.get(_d["d"], 0.0) * _gpu_rate, 4)
        _d["avoided"] = round(_d["saved"] + _d["gpu_saved"], 4)
    return {"requests": u["requests"], "input_tokens": u["input_tokens"],
            "output_tokens": u["output_tokens"],
            "total_tokens": u["input_tokens"] + u["output_tokens"],
            "saved_usd": round(saved, 4), "since": u["since"],
            "gpu_saved_usd": _gpu_saved, "gpu_pricing": GPU_PRICING, "gpu_by_client": _gpu_clients,
            "total_avoided_usd": round(saved + _gpu_saved, 4),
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


# ---- prefill allowance: calibrated prompt size -> seconds to the first token ----
_est_ratios = {}                 # source -> deque of actual/estimated prompt tokens
_est_lock = threading.Lock()


def learn_estimate(source, estimated, actual):
    """Remember how far the character estimate was from Ollama's own prompt count."""
    if not estimated or not actual or estimated < 256:
        return                   # tiny prompts are all template overhead: not a ratio
    ratio = actual / float(estimated)
    if ratio <= 0:
        return
    with _est_lock:
        _est_ratios.setdefault(source or "?", deque(maxlen=ESTIMATE_RATIO_KEEP)).append(ratio)


def estimate_ratio(source, pick="high"):
    """actual/estimated prompt tokens for this source, within [1, MAX].
    "high": the HIGHEST recent ratio (the default until a request of that source has
    completed) — it sizes a time allowance, where too long costs nothing and too short
    kills the request. "typical": the median (CTX_ESTIMATE_SAFETY until one is seen) —
    it decides whether a prompt fits a context, where both errors cost something."""
    with _est_lock:
        seen = sorted(_est_ratios.get(source or "?") or ())
    if pick == "typical":
        ratio = seen[len(seen) // 2] if seen else CTX_ESTIMATE_SAFETY
    else:
        ratio = seen[-1] if seen else ESTIMATE_RATIO_DEFAULT
    return min(max(ratio, 1.0), ESTIMATE_RATIO_MAX)


def calibrated_tokens(ptok, source, pick="high"):
    return int((ptok or 0) * estimate_ratio(source, pick)) + 1


def prompt_truncated(estimated, counted, ctx):
    """True when Ollama cut the prompt. It does so silently when the prompt exceeds the
    window, keeping about half of it (measured 2026-09-29: prompt=271371 limit=131074 at
    num_ctx=262144). The sign: it counted about half a window, and fewer tokens than
    even the character estimate, which undercounts."""
    if not estimated or not counted or not ctx:
        return False
    return abs(counted - ctx // 2) <= 64 and counted < estimated * 0.9


def prefill_allowance(tokens_cal, streaming=True):
    """Seconds a request may wait for its first token. Streaming: the old read timeout
    or what the prompt needs, whichever is longer. Non-streaming replies arrive whole,
    so their wait also contains the writing: the old timeout PLUS what the prompt needs."""
    need = PREFILL_LOAD_SECONDS + (tokens_cal or 0) / float(PREFILL_FLOOR_TOK_S)
    if streaming:
        return int(max(READ_TIMEOUT_STREAM, need))
    return int(READ_TIMEOUT_NONSTREAM + need)


def client_overrides(headers):
    """(no_fallback, wait_seconds|None) declared by the client (CLIENT_*_HEADER). Pure:
    anything unreadable is ignored, so a bad header never changes routing."""
    no_fallback = (headers.get(CLIENT_FALLBACK_HEADER) or "").strip().lower() == "none"
    wait = None
    try:
        w = int(float((headers.get(CLIENT_WAIT_HEADER) or "").strip()))
        if w > 0:
            wait = min(w, CLIENT_WAIT_MAX_SECONDS)
    except ValueError:
        pass
    return no_fallback, wait


def fits_context(model, tokens_cal, window=None):
    """False only when the model's declared context length is KNOWN and the prompt
    plus a minimum reply cannot fit in it (or in the window we would set)."""
    if (tokens_cal or 0) <= FIT_CHECK_MIN_TOKENS:
        return True              # fits anything: no lookup on the request path
    limit = (model_meta(model) or {}).get("ctx")
    if window:
        limit = min(limit, window) if limit else window
    if not limit:
        return True
    return (tokens_cal or 0) + CTX_MIN_OUTPUT <= limit


def seed_calibration():
    """Learn the estimate ratios from the requests already on record, so the first
    big prompt after a restart is sized from evidence instead of the default."""
    try:
        rows = tel().estimate_pairs(limit=400)
    except Exception as e:
        log(f"[prefill] no calibration from telemetry: {e!r}")
        return
    for source, est, actual in reversed(rows):          # oldest first
        learn_estimate(source, est, actual)
    with _est_lock:
        seen = {k: round(max(v), 2) for k, v in _est_ratios.items() if v}
    log(f"[prefill] estimate ratios from {len(rows)} requests: {seen or 'none yet'} "
        f"(default {ESTIMATE_RATIO_DEFAULT})")


def client_gone(sock):
    """True when the client's side of the connection is closed. The request has been
    read in full, so a readable socket that yields nothing is a hang-up."""
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        if not readable:
            return False
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except (OSError, ValueError):
        return True


_CTX_ERROR = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")


def context_error(detail):
    """(prompt tokens, window) when the upstream refused a prompt that exceeds the context
    window; (None, None) when it says so without the numbers; None for any other error."""
    m = _CTX_ERROR.search(detail or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    if "exceed_context_size_error" in (detail or ""):
        return None, None
    return None


def context_error_message(tokens, window):
    """The refusal in the words agent clients match on (OpenAI's own sentence; Cline and
    Roo Code look for `context length`, `maximum context`, `prompt is too long`)."""
    if tokens and window:
        return (f"This model's maximum context length is {window} tokens. However, your messages resulted "
                f"in {tokens} tokens. The prompt is too long: please reduce the length of the messages.")
    return ("This model's maximum context length was exceeded. The prompt is too long: "
            "please reduce the length of the messages.")


def duration_seconds(value):
    """'2h', '30m', '45s', '1h30m' or a number of seconds -> seconds (None if unreadable)."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = re.findall(r"(\d+(?:\.\d+)?)([smh])", str(value or "").strip().lower())
    if not parts or "".join(a + b for a, b in parts) != str(value).strip().lower():
        return None
    return sum(float(a) * {"s": 1, "m": 60, "h": 3600}[b] for a, b in parts)


_kept_warm = {}                  # model -> wall time until which the gateway asked for it to stay
_warm_lock = threading.Lock()


def keep_warm(model):
    secs = duration_seconds(AGENTIC_KEEP_ALIVE)
    if secs and secs > 0:
        with _warm_lock:
            _kept_warm[model] = time.time() + secs


def kept_warm_models():
    now = time.time()
    with _warm_lock:
        for k in [k for k, until in _kept_warm.items() if until <= now]:
            _kept_warm.pop(k, None)
        return set(_kept_warm)


class _EarlyHeaders:
    """Sends the response headers, then keep-alives, for a streaming request that has been
    silent for `hold` seconds (see EARLY_HEADERS). One lock orders its writes against the
    handler's: after stop() returns, nothing more is written from here."""

    def __init__(self, handler, rid, oai, hold, interval):
        self.h, self.rid, self.oai = handler, rid, oai
        self.hold, self.interval = hold, interval
        self.committed = False
        self.failed = False
        self.beats = 0
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self.beat = b": keep-alive\n\n" if oai else b"\n"

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        if self._stop.wait(self.hold):
            return
        with self.lock:
            if self._stop.is_set():
                return
            try:
                self.h.send_response(200)
                self.h.send_header("Content-Type", "text/event-stream" if self.oai else "application/x-ndjson")
                self.h.send_header("Cache-Control", "no-cache")
                self.h.send_header("X-Gateway-Early-Headers", "1")
                self.h.send_header("Connection", "close")
                self.h.end_headers()
                self.h.wfile.write(self.beat)
                self.h.wfile.flush()
                self.committed = True
                self.beats = 1
            except Exception:
                self.failed = True
                return
        inflight_update(self.rid, early_headers=True)
        log(f"  #{self.rid} no output after {self.hold}s: response headers sent, keep-alive every {self.interval}s")
        while not self._stop.wait(self.interval):
            with self.lock:
                if self._stop.is_set():
                    return
                try:
                    self.h.wfile.write(self.beat)
                    self.h.wfile.flush()
                    self.beats += 1
                except Exception:
                    self.failed = True
                    return

    def stop(self):
        """Ends the keep-alives. True when the headers have already been sent."""
        self._stop.set()
        with self.lock:
            return self.committed


def set_read_timeout(resp, seconds):
    """After the first token the long prefill wait is over: a silent socket is a dead
    one again (the watchdog's stall rule acts first; this is the backstop)."""
    try:
        resp.fp.raw._sock.settimeout(seconds)
    except Exception:
        pass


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

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")


def _strip_heredoc_bodies(cmd: str) -> str:
    """`cmd` with every heredoc body removed (the opening line and the terminator kept)."""
    lines = cmd.split("\n")
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        tags = [m.group(2) for m in _HEREDOC.finditer(line)]
        i += 1
        for tag in tags:
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            if i < len(lines):
                out.append(lines[i])
                i += 1
    return "\n".join(out)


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
# a worktree with its own interpreter is exercised through it. fxplat TASK-2.4 (2026-10-05): the builder
# ran the system `python`, which imported the package from ANOTHER task's worktree, then tried to pip
# install into the system, gave up on testing and declared the task done. A bare python/pytest/pip/ruff/
# mypy/coverage as the COMMAND WORD of a shell segment is refused when <workspace>/.venv/bin/python
# exists; `.venv/bin/python -m x`, `uv run x`, `python -m venv`, `python --version` and a command that
# activates the venv first are all fine.
#
# Every terminal rule judges a SKELETON of the command (2026-10-18 gap analysis: 97 of 126 recorded
# refusals were still refused by the old rules, ~45 of them false): heredoc bodies are dropped and the
# contents of quoted strings blanked (a quoted single bare path survives), so `grep -n ruff x`,
# `echo "=== ruff ==="`, `.venv/bin/python -c "import pytest"` or a sed script `s/frame\[...` are no
# longer read as a system ruff, a system pytest or a write to /frame.
_BARE_EXE = re.compile(r"^(python[0-9.]*|pytest|pip[0-9.]*|ruff|mypy|coverage)$")
# words that run the NEXT word as the command (their options skipped; `nice -n N`, `timeout N` ...)
_CMD_PREFIX = {"time", "nice", "env", "xargs", "timeout", "nohup", "stdbuf", "command", "builtin",
               "!", "{", "}", "if", "then", "elif", "else", "while", "until", "do"}
_CMD_PREFIX_OPT_ARG = {"nice": {"-n"}, "xargs": {"-n", "-I", "-P", "-d", "-L", "-s", "-a"},
                       "timeout": {"-s", "-k"}, "env": {"-u"}}
# shell segment separators: && || |& ; | newline, a lone & (not 2>&1 / &>), $( ` ( )
_SEGMENT_SEP = re.compile(r"&&|\|\||\|&|[;|\n]|(?<![<>])&(?!>)|\$\(|`|(?<![\w$])\(|\)")
_BARE_TOKEN = re.compile(r"^[\w./@:+%-]*$")
_REDIRECT = re.compile(r"(?:(?<=[\s\w])|^)(?:\d*|&)>>?\|?\s*(?!&)([^\s;&|<>()]+)")
_SHELL_C = re.compile(r"(?:^|[\s;&|(])(?:ba|z|da)?sh\s+-[a-z]*c\s+(['\"])(.*?)(?<!\\)\1", re.S)
_SAFE_WRITE = ("/tmp", "/dev", "/proc", "/usr", "/bin", "/etc/", "/var/", "/opt", "/mnt/wsl")
# commands whose write targets can be read from their arguments
_WRITERS = {"cp", "mv", "install", "rsync", "ln", "rm", "rmdir", "touch", "truncate", "mkdir", "tee",
            "shred", "unlink", "chmod", "chown", "dd", "sed", "perl", "git"}
# writers for which a target that CONTAINS a protected path is a hit (rm -rf tests when tests/x is protected)
_RECURSIVE_WRITERS = {"rm", "rmdir", "shred", "chmod", "chown", "git"}


def _blank_quotes(cmd: str) -> str:
    """Quoted strings keep their quotes; their CONTENT is blanked unless it is a single bare word
    or path (`"tests/x.py"` stays, `'s/a/b/'` and `"import pytest"` become spaces)."""
    out, i, n = [], 0, len(cmd)
    while i < n:
        c = cmd[i]
        if c == "\\" and i + 1 < n:
            out.append(cmd[i:i + 2])
            i += 2
            continue
        if c in "'\"":
            j = i + 1
            while j < n and cmd[j] != c:
                j += 2 if (c == '"' and cmd[j] == "\\") else 1
            body = cmd[i + 1:j]
            keep = bool(_BARE_TOKEN.match(body)) and not re.search(r"(^|[^\w.])s/|/g?$", body)
            out.append(c + (body if keep else " " * len(body)) + (c if j < n else ""))
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _command_skeleton(cmd: str) -> str:
    """What the shell runs, without the data it carries: heredoc bodies dropped, quoted text blanked."""
    return _blank_quotes(_strip_heredoc_bodies(cmd))


def _shell_segments(skel: str):
    """[(tokens, redirect_targets)] for each simple command in a skeleton."""
    out = []
    for part in _SEGMENT_SEP.split(skel):
        targets = [t for t in _REDIRECT.findall(part) if t not in ("/dev/null", "/dev/stderr", "/dev/stdout")]
        rest = _REDIRECT.sub(" ", part)
        try:
            toks = shlex.split(rest, posix=True)
        except ValueError:
            toks = rest.split()
        if toks or targets:
            out.append((toks, targets))
    return out


def _verb_index(toks):
    """Index of the command word in a segment's tokens (len(toks) when there is none)."""
    i = 0
    while i < len(toks):
        t = toks[i]
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", t):
            i += 1
            continue
        if t in _CMD_PREFIX:
            opts = _CMD_PREFIX_OPT_ARG.get(t, set())
            i += 1
            while i < len(toks) and toks[i].startswith("-"):
                i += 2 if toks[i] in opts else 1
            if t == "timeout" and i < len(toks) and re.match(r"^\d", toks[i]):
                i += 1
            if t == "command" and i < len(toks) and toks[i - 1] == "-v":
                return len(toks)                          # `command -v python` looks a name up
            continue
        return i
    return i


def _system_interpreter_use(cmd, ws):
    """The bare interpreter/tool a command would run from PATH while the workspace has a venv, or None."""
    if not ws:
        return None
    try:
        if not os.path.exists(os.path.join(ws, ".venv", "bin", "python")):
            return None
    except OSError:
        return None
    if ".venv/bin/activate" in cmd:
        return None
    for toks, _ in _shell_segments(_command_skeleton(cmd)):
        i = _verb_index(toks)
        if i >= len(toks) or not _BARE_EXE.match(toks[i]):
            continue
        exe, rest = toks[i], toks[i + 1:]
        if exe.startswith("python") and rest[:2] == ["-m", "venv"]:
            continue
        if rest and all(r in ("--version", "-V", "-VV") for r in rest):
            continue                                      # prints a version, runs no code
        return exe
    return None


def _write_targets(toks, redirects):
    """[(path, recursive)] a segment writes, or None when it cannot tell (an unknown writer: the
    caller falls back to the old whole-segment rule)."""
    out = [(t, False) for t in redirects]
    i = _verb_index(toks)
    if i >= len(toks):
        return out
    v, args = toks[i].rsplit("/", 1)[-1], toks[i + 1:]
    plain = [a for a in args if not a.startswith("-")]
    rec = v in _RECURSIVE_WRITERS
    if v in ("cp", "mv", "install", "rsync", "ln"):
        if "-t" in args:
            k = args.index("-t")
            return out + [(a, False) for a in args[k + 1:k + 2]]
        tgt = next((a.split("=", 1)[1] for a in args if a.startswith("--target-directory=")), None)
        if tgt:
            return out + [(tgt, False)]
        return out + ([(plain[-1], False)] if len(plain) >= 2 else [])
    if v in ("rm", "rmdir", "touch", "truncate", "mkdir", "tee", "shred", "unlink"):
        return out + [(a, rec) for a in plain]
    if v in ("chmod", "chown"):
        return out + [(a, True) for a in plain[1:]]
    if v == "dd":
        return out + [(a[3:], False) for a in args if a.startswith("of=")]
    if v in ("sed", "perl"):
        if not any(a == "-i" or a.startswith("--in-place") or re.match(r"^-[a-zA-Z]*i", a) for a in args):
            return out                                    # prints, writes nothing
        has_e = any(a in ("-e", "-f") for a in args)
        files, skip = [], False
        for a in args:
            if skip:
                skip = False
                continue
            if a in ("-e", "-f"):
                skip = True
                continue
            if not a.startswith("-"):
                files.append(a)
        return out + [(a, False) for a in (files if has_e else files[1:])]
    if v == "git":
        if plain and plain[0] in ("checkout", "restore", "rm", "mv", "reset", "clean", "stash", "apply"):
            return out + [(a, True) for a in plain[1:] if a != "--"]
        return out
    if v == "find":
        if any(a in ("-delete", "-exec", "-execdir", "-ok", "-okdir") for a in args):
            return None
        return out
    if v == "patch":
        return None
    return out


def _protected_hit(target, recursive, ws, protected, owned_files):
    """The protected entry a write target falls under (or, for a recursive writer, contains), or None."""
    t = target.strip().strip("'\"").strip()
    if not t:
        return None
    if os.path.isabs(t):
        if not (ws and _under(t, ws)):
            return None
        t = os.path.relpath(t, ws)
    t = os.path.normpath(t)
    if t == "." or t.startswith(".."):
        return None
    for p in protected:
        p = (p or "").strip().rstrip("/")
        if not p:
            continue
        if "*" in p or "?" in p:
            if fnmatch.fnmatch(t, p) or fnmatch.fnmatch(os.path.basename(t), p):
                return p
            continue
        if t == p or t.startswith(p + "/"):
            if t != p and t in owned_files:
                continue                                  # the task's declared exception
            return p
        if recursive and p.startswith(t + "/"):
            return p                                      # deleting/resetting a dir that holds it
    return None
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


def _owned_files(owned):
    """Exact files a task owns. One named inside a protected directory is the task's declared
    exception (agent-ci protected_violations, fxplat TASK-3.112 2026-10-16); an owned
    directory never opens a protected one."""
    return {(o or "").strip() for o in owned or [] if o and not str(o).endswith("/")}


def _only_owned_under(cmd, protected_dir, owned_files):
    """True when every mention of protected_dir in cmd is one of the task's owned files."""
    hits = re.findall(r"(?:^|[\s/'\"=])(?:\./)?(" + re.escape(protected_dir) + r"(?:/[\w.@-]+)*)", cmd)
    return bool(hits) and all(h in owned_files and h != protected_dir for h in hits)


# Sibling worktrees (operator 2026-11-03). fxplat builds two tasks at once in
# <root>/.agent-worktrees/TASK-<id>; 3 of 20 local stalls were a builder reading, cd'ing into or writing
# in the OTHER task's worktree (TASK-3.153 wrote its module in TASK-3.154's tree and timed out; TASK-11.60
# edited TASK-11.61's tests; TASK-3.149 read TASK-3.150's half-built tree as its own). Reads were never
# refused, so the confusion started unchecked. When the workspace sits in a worktrees directory, ANY
# path resolving to <parent>/<other name>/... is refused, reads included; the parent itself (listing it)
# and the project root outside it are not affected.
_SIBLING_RULE_ROOT_NAME = re.compile(r"worktree", re.I)


def _worktrees_parent(ws):
    """The directory holding this workspace and other tasks' worktrees, or None when the rule is off:
    its name says so (`.agent-worktrees`, `worktrees`) or another entry in it is a git worktree."""
    if not ws:
        return None
    ws = os.path.normpath(ws)
    parent = os.path.dirname(ws)
    if not parent or parent == ws or parent == "/":
        return None
    if _SIBLING_RULE_ROOT_NAME.search(os.path.basename(parent)):
        return parent
    try:
        for e in os.listdir(parent):
            if e != os.path.basename(ws) and os.path.isfile(os.path.join(parent, e, ".git")):
                return parent                             # a git worktree's .git is a FILE
    except OSError:
        pass
    return None


def _home_of(ws):
    m = re.match(r"^(/home/[^/]+|/root)(/|$)", ws or "")
    return m.group(1) if m else os.path.expanduser("~")


def _resolve_in(tok, cwd, home):
    """An absolute normalized path for a path-like token, or None (relative with no known cwd)."""
    t = tok.strip().strip("'\"")
    if not t:
        return None
    if t == "~" or t.startswith("~/"):
        t = home + t[1:]
    if os.path.isabs(t):
        return os.path.normpath(t)
    if cwd is None:
        return None
    return os.path.normpath(os.path.join(cwd, t))


def _sibling_of(path, ws, parent):
    """The sibling worktree's name when `path` lies in <parent>/<name>/... with name != ws's own, else None."""
    if not path or not _under(path, parent) or _under(path, ws):
        return None
    rel = os.path.relpath(path, parent)
    if rel == ".":
        return None
    return rel.split("/", 1)[0]


def _sibling_names(parent, ws_name):
    """Names in `parent` that a BARE word (no slash) refers to: the entries on disk, plus anything that
    shares the workspace's naming (TASK-...) so a replay judges a tree that is gone."""
    try:
        names = {e for e in os.listdir(parent) if e != ws_name}
    except OSError:
        names = set()
    m = re.match(r"^([A-Za-z]+[-_])", ws_name)
    return names, (m.group(1) if m else None)


def _sibling_reason(what, path, sib, ws):
    return (f"{what} touches {path}, which is in {sib}: another task's worktree, not yours (a "
            f"parallel task is building there; reading or writing it is not part of this task). Your own "
            f"workspace is {ws}: work, read and run tests only inside it")


def _terminal_sibling_hit(cmd, ws, parent, depth=0):
    """(path, sibling) for the first path a command mentions inside a sibling worktree, or None.
    The shell's working directory is followed through `cd`/`pushd` (starting in the workspace)."""
    home = _home_of(ws)
    ws_name = os.path.basename(ws)
    names, prefix = _sibling_names(parent, ws_name)
    cwd = ws
    for toks, redirects in _shell_segments(_command_skeleton(cmd)):
        i = _verb_index(toks)
        verb = toks[i] if i < len(toks) else ""
        cands = list(redirects)
        for t in ([] if verb in ("echo", "printf") else toks):   # they print words, open no files
            if t.startswith("-") and "=" not in t:
                continue
            for piece in re.split(r"[=:,]", t):
                if piece:
                    cands.append(piece)
        for c in cands:
            if "/" in c or c.startswith("~") or c in ("..", "."):
                p = _resolve_in(c, cwd, home)
            elif cwd is not None and os.path.normpath(cwd) == parent and c != ws_name and \
                    (c in names or (prefix and c.startswith(prefix)) or "*" in c):
                p = os.path.join(parent, c)               # a bare name next to us, from the parent dir
            else:
                continue
            sib = _sibling_of(p, ws, parent) if p else None
            if sib:
                return p, sib
        if verb in ("cd", "pushd"):
            args = [a for a in toks[i + 1:] if not a.startswith("-")]
            if not args:
                cwd = home if verb == "cd" else None
            else:
                cwd = _resolve_in(args[0], cwd, home)     # `cd -` and the like: cwd unknown
                if args[0] == "-":
                    cwd = None
        elif verb == "popd":
            cwd = None
    if depth < 2:
        for m in _SHELL_C.finditer(_strip_heredoc_bodies(cmd)):
            r = _terminal_sibling_hit(m.group(2), ws, parent, depth + 1)
            if r:
                return r
    return None


def sibling_worktree_refusal(policy, name, args):
    """The refusal for a tool call that touches another task's worktree, or None."""
    ws = os.path.normpath((policy.get("workspace") or "").rstrip("/") or "/")
    if policy.get("sibling_worktrees") is False:
        return None
    parent = _worktrees_parent(ws) if ws != "/" else None
    if not parent:
        return None
    if name == "file_editor":
        p = _norm_path(args.get("path"), ws)
        if not p or any(d and _under(p, str(d)) for d in policy.get("tmp_dirs") or []):
            return None
        sib = _sibling_of(p, ws, parent)
        return _sibling_reason(f"{args.get('command') or 'file_editor'} on {p}", p, sib, ws) if sib else None
    if name == "terminal":
        cmd = (args.get("command") or "").strip()
        if not cmd or args.get("is_input"):
            return None
        hit = _terminal_sibling_hit(cmd, ws, parent)
        if hit:
            return _sibling_reason(f"'{cmd[:80]}'", hit[0], hit[1], ws)
    return None


def evaluate_action(policy, name, args):
    """A refusal reason for one proposed tool call, or None when it may run."""
    args = args if isinstance(args, dict) else {}
    ws = (policy.get("workspace") or "").rstrip("/")
    protected = list(policy.get("protected_paths") or [])
    owned = list(policy.get("owned_paths") or [])
    sib = sibling_worktree_refusal(policy, name, args)
    if sib:
        return sib
    if name == "file_editor":
        cmd = args.get("command") or ""
        if cmd not in ("create", "str_replace", "insert", "undo_edit"):
            return None                                   # view: reading is always fine
        path = _norm_path(args.get("path"), ws)
        if not path:
            return None
        if any(d and _under(path, str(d)) for d in policy.get("tmp_dirs") or []):
            return None                                   # the task's own TMPDIR is part of its jail
        if ws and not _under(path, ws):
            return f"{cmd} on {path} is outside the task workspace {ws}; all work stays inside it"
        rel = os.path.relpath(path, ws) if ws else path
        hit = _rel_under_any(rel, protected)
        if hit and hit != rel and rel in _owned_files(owned):
            hit = None                                    # the task's declared exception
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
        return _evaluate_terminal(policy, cmd, ws, protected, owned)
    return None


def _evaluate_terminal(policy, cmd, ws, protected, owned, depth=0):
    skel = _command_skeleton(cmd)
    for rx, why in _FORBIDDEN:
        if rx.search(skel):
            return f"'{cmd[:80]}': {why}"
    allow = policy.get("allow_install", False)
    if allow is not True:
        m = _INSTALL_NAMED.search(skel)
        if m and not _INSTALL_DECLARED.search(m.group("rest") or ""):
            pkgs = _named_packages(m.group("rest"))
            # a task may declare exactly which packages an attempt may install (its spec's dependencies)
            allowed = {str(a).strip().lower() for a in allow} if isinstance(allow, (list, tuple, set)) else set()
            stray = [p for p in pkgs if p not in allowed]
            if not (pkgs and not stray):
                if allowed:
                    return (f"'{cmd[:80]}' installs {', '.join(stray)}, not declared by the task "
                            f"(allowed: {', '.join(sorted(allowed))}); {_install_advice(cmd, stray, ws)}")
                return f"'{cmd[:80]}' installs an undeclared package; {_install_advice(cmd, pkgs, ws)}"
    exe = _system_interpreter_use(cmd, ws)
    if exe:
        return (f"'{cmd[:80]}' runs the system {exe}, but this worktree has its own interpreter: use "
                f".venv/bin/python (`.venv/bin/python -m pytest ...`, `.venv/bin/python -m pip ...`, "
                f"`.venv/bin/ruff ...`) so the code under test is THIS worktree's")
    # Only what a segment WRITES can touch a protected path or leave the workspace: redirect targets,
    # cp/mv destinations, rm/touch/tee arguments, sed -i files, git checkout paths. A path that is only
    # READ (`cp config/x.yaml /tmp/`, `pytest tests/pipeline/...`) or that appears inside a heredoc body
    # or a quoted script (fxplat TASK-2.14, TASK-3.65) is not a write.
    owned_files = _owned_files(owned)
    for toks, redirects in _shell_segments(skel):
        targets = _write_targets(toks, redirects)
        i = _verb_index(toks)
        via_xargs = targets is not None and i < len(toks) and "xargs" in toks[:i] \
            and toks[i].rsplit("/", 1)[-1] in _WRITERS
        if targets is None or via_xargs:
            # an unknown writer (patch, find -exec) or a writer fed its paths by xargs: the old rule,
            # any protected path named in the segment (the whole pipeline for xargs) is a hit
            scope = skel if via_xargs else " ".join(toks)
            for p in protected:
                p = (p or "").strip().rstrip("/")
                if p and re.search(r"(^|[\s/'\"=])" + re.escape(p) + r"(/|\b)", scope) \
                        and not _only_owned_under(scope, p, owned_files):
                    return f"'{cmd[:80]}' modifies protected path {p}"
            if targets is None:
                continue
        for t, recursive in targets:
            hit = _protected_hit(t, recursive, ws, protected, owned_files)
            if hit:
                return f"'{cmd[:80]}' modifies protected path {hit}"
            tt = t.strip().strip("'\"")
            if ws and tt.startswith(("/", "~")):
                ap = os.path.normpath(os.path.expanduser(tt))
                if not ap.startswith(_SAFE_WRITE) and not _under(ap, ws) and len(ap) > 4:
                    return f"'{cmd[:80]}' writes to {ap}, outside the task workspace {ws}"
    # `bash -c '...'` / `sh -c "..."`: the quoted script IS shell; judge it as a command of its own
    if depth < 2:
        for m in _SHELL_C.finditer(_strip_heredoc_bodies(cmd)):
            r = _evaluate_terminal(policy, m.group(2), ws, protected, owned, depth + 1)
            if r:
                return r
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


def open_upstream(path, payload, read_timeout, base=None, on_connect=None):
    """POST to the backend and return its response. Ollama answers nothing, headers
    included, until the first token exists — so the CONNECTION is handed to
    `on_connect` before the wait begins: that is what lets the watchdog and the cancel
    button end a request that is still reading its prompt."""
    url = (base or UPSTREAM) + path
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=CONNECT_TIMEOUT)
    try:
        conn.connect()
        conn.sock.settimeout(read_timeout)
        conn.request("POST", (u.path or "/") + (f"?{u.query}" if u.query else ""), body=payload,
                     headers={"Content-Type": "application/json", "Connection": "close"})
        if on_connect:
            on_connect(conn)
        resp = conn.getresponse()
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        raise
    if conn.sock:                 # the response owns the socket from here on: it closes
        conn.sock.close()         # for real when the response is closed (as urllib does)
        conn.sock = None
    if resp.status >= 400:
        raise urllib.error.HTTPError(url, resp.status, resp.reason, resp.headers, resp)
    return resp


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


def backend_json(base, path, timeout=5):
    try:
        r = urllib.request.urlopen(base + path, timeout=timeout)
        return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}


def _load_placement():
    try:
        with open(BACKENDS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        with _place_lock:
            _placement["pins"] = {k: v.rstrip("/") for k, v in (d.get("pins") or {}).items() if v}
            _placement["assigned"] = {k: v.rstrip("/") for k, v in (d.get("assigned") or {}).items() if v in BACKENDS}
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[backends] {BACKENDS_FILE}: {e!r}", file=sys.stderr)


def _save_placement():
    try:
        with _place_lock:
            data = json.dumps({"backends": BACKENDS, "pins": _placement["pins"], "assigned": _placement["assigned"]}, indent=1)
        tmp = BACKENDS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, BACKENDS_FILE)
    except Exception as e:
        print(f"[backends] save: {e!r}", file=sys.stderr)


def _backends():
    """The live backend list. With one backend it is whatever UPSTREAM is right now (it may be reassigned)."""
    return list(BACKENDS) if len(BACKENDS) > 1 else [UPSTREAM]


def loaded_by_backend():
    """{backend url: [ps rows]} for every backend, probed at most every 3 s. A dead backend maps to None."""
    def probe():
        out = {}
        for u in _backends():
            d = backend_json(u, "/api/ps", timeout=3)
            out[u] = None if "error" in d else list(d.get("models") or [])
        return out
    return cached("loaded_by_backend", 3, probe)


def backend_for(model):
    """The backend that serves `model`. Single backend: the primary. Otherwise pin > loaded now > placed before >
    least loaded (by resident VRAM, then by number of models, then order). First placement is logged and saved."""
    if len(BACKENDS) == 1 or not model:
        return UPSTREAM
    with _place_lock:
        pin = _placement["pins"].get(model)
    if pin in BACKENDS:
        return pin
    loaded = loaded_by_backend()
    for u in BACKENDS:
        if any((m.get("name") or m.get("model")) == model for m in (loaded.get(u) or [])):
            return u
    with _place_lock:
        prev = _placement["assigned"].get(model)
    alive = [u for u in BACKENDS if loaded.get(u) is not None] or list(BACKENDS)
    if prev in alive:
        return prev
    def load(u):
        rows = loaded.get(u) or []
        return (sum(int(m.get("size_vram") or 0) for m in rows), len(rows), BACKENDS.index(u))
    chosen = min(alive, key=load)
    with _place_lock:
        _placement["assigned"][model] = chosen
    _save_placement()
    log(f"[route] {model} -> {chosen} (least loaded of {len(alive)} backends)")
    try:
        emit_event("model.placed", f"{model} placed on {chosen}", entity_type="model", entity_id=model,
                   meta={"backend": chosen})
    except Exception:
        pass
    return chosen


def gen_lock_for(base):
    return _gen_locks.get(base) or _gen_lock


class _GenSlot:
    """Holds ONE backend's generation lock at a time. `use(base)` moves to another backend's lock, so a
    fallback model that lives on another GPU queues behind that GPU's generation, not the requested model's."""

    def __init__(self, base):
        self.base, self.lock = base, None

    def __enter__(self):
        self.use(self.base)
        return self

    def use(self, base):
        lk = gen_lock_for(base)
        if lk is self.lock:
            return
        if self.lock is not None:
            self.lock.release()
        lk.acquire()
        self.lock, self.base = lk, base

    def __exit__(self, *exc):
        if self.lock is not None:
            self.lock.release()
            self.lock = None
        return False


def backends_status():
    loaded = loaded_by_backend()
    with _place_lock:
        pins, assigned = dict(_placement["pins"]), dict(_placement["assigned"])
    return [{"url": u, "primary": u == BACKENDS[0], "up": loaded.get(u) is not None,
             "loaded": [(m.get("name") or m.get("model")) for m in (loaded.get(u) or [])],
             "vram": sum(int(m.get("size_vram") or 0) for m in (loaded.get(u) or [])),
             "busy": gen_lock_for(u)._value == 0,
             "pinned": sorted(k for k, v in pins.items() if v == u),
             "placed": sorted(k for k, v in assigned.items() if v == u)} for u in _backends()]


_load_placement()


GPU_QUERY = ("index,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,"
             "power.draw,power.limit,clocks.sm,clocks.mem,fan.speed,clocks_event_reasons.active,"
             "pcie.link.gen.current,pcie.link.width.current")


def _num(v, cast=int):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return None


GPU_TEMP_IMPOSSIBLE = 110  # an RTX 3090 slows down at ~93 C and shuts off before this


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
        if g["temp"] is not None and g["temp"] > GPU_TEMP_IMPOSSIBLE:
            # a single garbage sensor sample (2026-10-16/17: 128 C and 127 C on an idle 3090 at 24 W,
            # 44-54 C one second later; 450 C earlier) - unknown, not a thermal emergency
            g["temp"] = None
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


# The host GPU link (GW-GPU-030..036). Under WSL2 every nvidia-smi query crosses the
# GPU paravirtualization bridge to the host driver. Until 2026-10-05 this gateway ran
# two nvidia-smi processes every tick with a 6 s timeout and killed the late ones --
# 941 aborted calls in the worst hour of the morning the host froze. Each kill left an
# orphan packet on the host side (the kernel's "did not find packet to complete"), on a
# bridge whose state is known to degrade with host uptime (microsoft/WSL#41701). Now one
# nvidia-smi runs in streaming mode and is simply read; a late sample is latency, and
# latency is the signal.
_smi = None
_dmon = None
_dxg = gpupv.DxgWatch()
KERNEL_JOURNAL_CMD = os.environ.get("KERNEL_JOURNAL_CMD", JOURNAL_CMD if "JOURNAL_CMD" in globals() else "journalctl")


def _smi_key(line):
    return _num(line.split(",")[0].strip())


def _dmon_key(line):
    parts = line.split()
    return _num(parts[0]) if parts else None


def _on_smi_restart(name, silent_s):
    emit_event("gpu.sampler_restarted", f"{name} printed nothing for {silent_s:.0f} s and was restarted",
               severity="warning", entity_type="gpu", source="nvidia-smi")


def start_gpu_streams():
    global _smi, _dmon
    _smi = gpupv.SmiStream(["nvidia-smi", "--query-gpu=" + GPU_QUERY, "--format=csv,noheader,nounits",
                            "-l", str(GPU_SAMPLE_EVERY)], parse_gpu_csv, _smi_key, interval=GPU_SAMPLE_EVERY,
                           on_restart=_on_smi_restart, name="nvidia-smi query").start()
    _dmon = gpupv.SmiStream(["nvidia-smi", "dmon", "-s", "t", "-d", str(GPU_SAMPLE_EVERY)], parse_dmon,
                            _dmon_key, interval=GPU_SAMPLE_EVERY, on_restart=_on_smi_restart,
                            name="nvidia-smi dmon").start()


def get_gpu():
    """The latest streamed nvidia-smi sample: never a fresh process, never a kill.
    Rows carry sample_age_s; the list is empty only before the first sample and once
    the stream has been silent for gpupv.SMI_STALE_CRIT_S (the host is not answering)."""
    if _smi is None:
        return []
    gpus, age = _smi.latest()
    if not gpus or age is None or age >= gpupv.SMI_STALE_CRIT_S:
        return []
    pcie, page = _dmon.latest() if _dmon is not None else (None, None)
    pcie = pcie if (pcie and page is not None and page < gpupv.SMI_STALE_CRIT_S) else {}
    out = []
    for g in gpus:
        g = dict(g)
        g["rx"], g["tx"] = pcie.get(g["index"], (None, None))
        g["sample_age_s"] = round(age, 1)
        out.append(g)
    return out


def gpu_pv_snapshot():
    """The host GPU link verdict with its numbers (GW-GPU-031)."""
    d = _dxg.snapshot()
    age = lat = worst = None
    if _smi is not None:
        _, age = _smi.latest()
        lat, worst = _smi.latency(), _smi.worst_latency()
    state, reasons = gpupv.pv_state(d["per_min_15m"], d["warnings_15m"], age, lat, since_boot=d["since_boot"])
    return {"state": state, "reasons": reasons, "dxg": d,
            "smi_age_s": None if age is None else round(age, 1),
            "smi_latency_s": None if lat is None else round(lat, 2),
            "smi_worst_latency_s": None if worst is None else round(worst, 2),
            "smi_restarts": _smi.restarts if _smi is not None else 0,
            "boot_at": _dxg.boot_at,
            "thresholds": {"warn_per_min": gpupv.DXG_WARN_PER_MIN, "crit_per_min": gpupv.DXG_CRIT_PER_MIN,
                           "latency_warn_s": gpupv.SMI_LATENCY_WARN_S, "stale_s": gpupv.SMI_STALE_CRIT_S}}


def pv_tick():
    """Once per sampler tick: the verdict's transitions become events, and once a
    minute the numbers are persisted (GW-GPU-033) so the chart survives restarts
    and a driver update can be judged over 48 h of uptime."""
    pv = gpu_pv_snapshot()
    prev = _watch.get("pv")
    if prev is not None and prev != pv["state"]:
        if pv["state"] == "ok":
            emit_event("gpu.pv_recovered", "GPU-PV link back to normal: no dxg errors over 15 min and nvidia-smi "
                       "on time", entity_type="gpu", source="kernel")
        else:
            msgs = "; ".join(r["message"] for r in pv["reasons"][:3])
            emit_event("gpu.pv_degraded", f"GPU-PV link {pv['state']}: {msgs}",
                       severity="critical" if pv["state"] == "critical" else "warning",
                       entity_type="gpu", source="kernel", meta={"reasons": pv["reasons"]})
    _watch["pv"] = pv["state"]
    minute = int(time.time() // 60)
    if _watch.get("pv_min") != minute:
        _watch["pv_min"] = minute
        try:
            tel().add_pv_sample(minute * 60, _dxg.count(1), _dxg.count(1, ("warning",)),
                                pv["smi_age_s"], pv["smi_latency_s"], pv["state"])
        except Exception as e:
            print(f"[telemetry] pv sample not stored: {e!r}", file=sys.stderr)
    return pv


def distro_boot_at():
    """When this distro booted: the later of the VM boot and PID 1's start.

    WSL distros share one VM, so /proc/uptime can be the VM's (Docker Desktop
    started it 16 min before Ubuntu on 2026-10-05 19:24); the driver probes
    when this distro's init starts. None when neither can be read."""
    try:
        with open("/proc/uptime") as f:
            vm_boot = time.time() - float(f.read().split()[0])
    except Exception:
        return None
    try:
        with open("/proc/1/stat") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])   # field 22: starttime
        return max(vm_boot, vm_boot + ticks / os.sysconf("SC_CLK_TCK"))
    except Exception:
        return vm_boot


def dxg_follower():
    """Follow the kernel journal for the host GPU link's own account (GW-GPU-032):
    `misc dxg` lines and dxgkrnl WARNING traces. A backfill since boot gives the
    since-boot count; then a tail. Read-only, never retried in a tight loop."""
    _dxg.boot_at = distro_boot_at()
    base = [KERNEL_JOURNAL_CMD, "-k", "-o", "short-unix"]
    for args, follow in ((["-b", "-g", "misc dxg|dxgkrnl"], False), (["-f", "-n", "0"], True)):
        while True:
            try:
                proc = subprocess.Popen(base + args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            except Exception as e:
                log(f"[dxg] cannot read the kernel journal: {e!r}")
                return
            for line in proc.stdout:
                ts_s, _, msg = line.partition(" ")
                try:
                    ts = float(ts_s)
                except ValueError:
                    continue
                _dxg.feed(msg, ts)
            proc.wait()
            if not follow:
                snap = _dxg.snapshot()
                log(f"[dxg] {snap['since_boot']} GPU-PV kernel line(s) since boot, {snap['count_15m']} in the last 15 min")
                break
            time.sleep(30)      # the tail ended (journal rotated, or journalctl died): resume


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
        age = _smi.latest()[1] if _smi is not None else None
        emit_event("gpu.unavailable",
                   (f"no nvidia-smi sample for {age:.0f} s: the host GPU driver is not answering the guest"
                    if age is not None else "nvidia-smi has produced no sample"),
                   severity="critical", entity_type="gpu", source="nvidia-smi")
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
                ARB.tick()                       # unrenewed GPU leases expire even when nobody calls
            except Exception as e:
                print(f"[gpu-lease] tick: {e!r}", file=sys.stderr)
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
            pv_tick()
        except Exception as e:
            print(f"[watch] gpu-pv: {e!r}", file=sys.stderr)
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
JOURNAL_GREP = ("buffer size =|using llama-server for model|out of memory|cudaMalloc failed|CUDA error|failed to allocate"
                "|started in [0-9.]+ seconds")
LOAD_TIME_BACKFILL_DAYS = 30       # how far back the one-time load-seconds backfill reads the journal


def load_time_backfill(unit=None):
    """Fill placements.load_s for loads stored before the parser read Ollama's
    "llama-server started in N seconds" line (2026-10-19). Runs once per unit: the journal
    scan costs minutes of CPU, so its end is remembered in the meta table; later loads
    get their seconds from the live follower."""
    unit = unit or OLLAMA_UNITS[0]
    key = f"load_s_backfill:{unit}"
    if tel().meta_get(key):
        return
    started = time.time()
    parser = telemetry.JournalParser(tel(), lambda _d: None)
    try:
        proc = subprocess.Popen(["nice", "-n", "19", JOURNAL_CMD, "-u", unit, "-o", "short-unix",
                                 "--since", f"-{LOAD_TIME_BACKFILL_DAYS}d", "--until", f"@{int(started)}",
                                 "-g", "using llama-server for model|started in [0-9.]+ seconds"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except Exception as e:
        log(f"[journal] load-time backfill for {unit} not started: {e!r}")
        return
    n = 0
    for line in proc.stdout:
        ts_s, _, msg = line.partition(" ")
        try:
            ts = float(ts_s)
        except ValueError:
            continue
        try:
            n += parser.feed(msg, ts=ts) == "started"
        except Exception as e:
            print(f"[journal] load-time backfill: {e!r}", file=sys.stderr)
    if proc.wait() == 0:
        tel().meta_set(key, int(started))
    log(f"[journal] {unit}: load-time backfill read {n} measured load(s)")


def _oom_event(line, model, ts):
    # only new lines: a backfill must not re-raise old alarms
    if ts is not None and time.time() - ts > 120:
        return
    emit_event("gpu.oom", f"Ollama reported a CUDA allocation failure" + (f" loading {model}" if model else "")
               + f": {line[:160]}", severity="critical", entity_type="model", entity_id=model,
               meta={"line": line}, source="ollama")


def journal_follower(unit=None):
    """Follow one Ollama unit's journal (GW-TEL-003): the only source on this host of which GPU holds
    which model. Backfills from the last stored load (a week on the first run — the journal is slow to
    scan, so the filter runs server-side), then tails. One thread per unit in OLLAMA_UNITS; a pinned
    unit's CUDA0 is mapped to its physical GPU through OLLAMA_UNIT_GPUS."""
    unit = unit or OLLAMA_UNITS[0]
    base = OLLAMA_UNIT_GPUS.get(unit)
    gpu_map = (lambda g, _b=base: g + _b) if base is not None else None
    parser = telemetry.JournalParser(tel(), model_name_for_digest, on_event=_placement_event,
                                     on_oom=_oom_event, gpu_map=gpu_map)
    try:
        latest = max((p["ts"] for p in tel().placements().values()), default=0.0)
    except Exception:
        latest = 0.0
    since = f"@{int(latest) - 60}" if latest else f"-{JOURNAL_BACKFILL_DAYS}d"
    for args, follow in ((["--since", since, "-g", JOURNAL_GREP], False), (["-f", "-n", "0"], True)):
        try:
            proc = subprocess.Popen([JOURNAL_CMD, "-u", unit, "-o", "short-unix", *args],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except Exception as e:
            log(f"[journal] cannot follow {unit}: {e!r}")
            return
        for line in proc.stdout:
            try:
                ts_s, _, msg = line.partition(" ")
                ts = float(ts_s)
            except ValueError:
                ts, msg = None, line
            try:
                got = parser.feed(msg, ts=ts)
                if follow and got == "started":
                    ARB.ollama_started()          # the runner is up: the load gate can go to the next load
            except Exception as e:
                print(f"[journal] {e!r}", file=sys.stderr)
        if not follow:
            proc.wait()
            n = len(tel().placements())
            log(f"[journal] {unit}: backfill from {since}: {n} placed model(s) known"
                + (f" (CUDA0 = GPU {base})" if base is not None else ""))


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
    out = []
    for u, rows in loaded_by_backend().items():
        for m in (rows or []):
            out.append({
                "name": m.get("name") or m.get("model"),
                "size": m.get("size", 0),
                "vram": m.get("size_vram", 0),
                "ctx": (m.get("context_length") or m.get("details", {}).get("context_length") or ""),
                "until": _fmt_until(m.get("expires_at")),
                "backend": u,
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


def unload_model(model, timeout=60, confirm=15):
    """Unload `model` now through the backend's own API (keep_alive 0) and CONFIRM it is
    gone. The `ollama` command this used to call is not on the service's PATH: it failed
    silently and the log still said "unloaded" (found 2026-09-29). True when the backend
    no longer lists the model as loaded."""
    base = backend_for(model)
    try:
        req = urllib.request.Request(
            base + "/api/generate", data=json.dumps({"model": model, "keep_alive": 0}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=timeout).read()
    except Exception as e:
        log(f"[unload] {model}: the backend did not accept the request: {e!r}")
    with _warm_lock:
        _kept_warm.pop(model, None)
    deadline = time.monotonic() + confirm
    while True:
        rows = backend_json(base, "/api/ps", timeout=3)
        names = {(m.get("name") or m.get("model")) for m in (rows.get("models") or [])}
        if "error" not in rows and model not in names:
            with _cache_lock:
                for k in ("loaded", "loaded_by_backend", "gpu"):
                    _cache.pop(k, None)
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def do_switch(model):
    """Unload every other model, then warm-load `model`. Holds the generation
    mutex so an in-flight generation finishes first and nothing runs mid-swap."""
    _switch_state.update({"model": model, "state": "waiting"})
    with gen_lock_for(backend_for(model)):
        try:
            _switch_state["state"] = "unloading"
            for m in get_loaded():
                if m["name"] != model:
                    log(f"[switch] unloading {m['name']}")
                    if not unload_model(m["name"]):
                        log(f"[switch] WARNING: {m['name']} is still loaded")
            _switch_state["state"] = "loading"
            log(f"[switch] loading {model}")
            # empty-prompt generate = load into VRAM and return (keep_alive stays
            # whatever the Ollama server env dictates)
            payload = json.dumps({"model": model}).encode()
            ticket = gpu_load_ticket(model)       # GpuBusy lands in the except below as the switch error
            try:
                urllib.request.urlopen(urllib.request.Request(
                    backend_for(model) + "/api/generate", data=payload,
                    headers={"Content-Type": "application/json"}, method="POST"),
                    timeout=600).read()
            finally:
                if ticket:
                    ticket.release()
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


# ---------- GPU leases (gpulease.py, 2026-10-19) ----------
# The gateway is the single arbiter of the GPUs: a program that is not Ollama (the voice lab's
# PyTorch workers first) leases VRAM here before it loads, Ollama loads and external loads
# never overlap, and while leases exist an Ollama load must fit beside them. See gpulease.py.
GPU_LEASE_CAP_FRAC = float(os.environ.get("GPU_LEASE_CAP_FRAC", str(gpulease.CAP_FRAC)))
GPU_LEASE_OLLAMA_WAIT_S = int(os.environ.get("GPU_LEASE_OLLAMA_WAIT_S", "240"))
GPU_LEASE_ALLOW_LAN = os.environ.get("GPU_LEASE_ALLOW_LAN", "0") == "1"   # writes: loopback only by default
GPU_LOAD_PASSTHROUGH = ("/api/embed", "/api/embeddings", "/v1/embeddings", "/v1/completions")


def _lease_gpus():
    """The latest streamed sample with its wall time; empty when the stream is stale. Never a new nvidia-smi."""
    if _smi is None:
        return []
    gpus, age = _smi.latest()
    if not gpus or age is None or age >= gpupv.SMI_STALE_CRIT_S:
        return []
    t = time.time() - age
    return [dict(g, sample_t=t) for g in gpus]


def _same_model(a, b):
    def n(x):
        x = (x or "").strip()
        return x[:-7] if x.endswith(":latest") else x
    return n(a) == n(b)


def _lease_loaded():
    """What Ollama holds right now (uncached: the arbiter decides on it)."""
    out = []
    for u in _backends():
        d = backend_json(u, "/api/ps", timeout=3)
        for m in d.get("models") or []:
            out.append({"name": m.get("name") or m.get("model"), "vram": int(m.get("size_vram") or 0),
                        "backend": u})
    return out


def model_loaded_now(model, base=None):
    rows = loaded_by_backend().get(base or backend_for(model)) or []
    return any(_same_model(m.get("name") or m.get("model"), model) for m in rows)


def model_vram_need(model):
    """MiB `model` takes when Ollama loads it: its last placement from the journal (weights +
    KV + compute per card, at the window it was last loaded with), else the file size + 25%
    + 1 GiB on one card. None when the model is unknown."""
    best = None
    try:
        for pl in (tel().placements() or {}).values():
            if _same_model(pl.get("model"), model) and (best is None or pl["ts"] > best["ts"]):
                best = pl
    except Exception:
        best = None
    if best:
        per = [sum(float(v.get(k) or 0) for k in ("model_mib", "kv_mib", "compute_mib"))
               for v in (best.get("gpus") or {}).values()]
        per = [x for x in per if x > 0]
        if per:
            return {"total_mib": round(sum(per)), "cards": len(per), "source": "placement"}
    try:
        size = next((m.get("size") for m in get_installed() if _same_model(m.get("name"), model)), None)
    except Exception:
        size = None
    if size:
        return {"total_mib": round(size / 2 ** 20 * 1.25 + 1024), "cards": 1, "source": "file size estimate"}
    return None


def _lease_busy():
    with _inflight_lock:
        return {r.get("model") for r in _inflight.values() if r.get("model")}


def _lease_unload(model):
    ok = unload_model(model)
    log(f"[gpu-lease] unload {model}: {'done' if ok else 'FAILED (still loaded)'}")
    return ok


def _lease_emit(type, message, severity, meta):
    log(f"[gpu-lease] {message}")
    emit_event(type, message, severity=severity, entity_type="gpu",
               entity_id=meta.get("gpu") if meta.get("gpu") is not None else meta.get("model"),
               meta=meta, source="gpulease")


def _lease_store(lease, end_reason, detail):
    tel().upsert_lease(lease, end_reason, detail)


ARB = gpulease.GpuArbiter(
    gpus=lambda: _lease_gpus(), loaded=lambda: _lease_loaded(), need_for=lambda m: model_vram_need(m),
    busy_models=lambda: _lease_busy(), unload=lambda m: _lease_unload(m),
    kept_warm=lambda: kept_warm_models(), emit=lambda *a: _lease_emit(*a),
    store=lambda *a: _lease_store(*a), cap_frac=GPU_LEASE_CAP_FRAC)


# --- GPU orchestrator: the named face on the arbiter (orchestrator.py) ------------------
# A manual switch pauses/resumes ONE agent-ci project's auto loop and seats/releases voice.
# Paths are env-overridable so this gateway stays portable.
ORCH_PROJECT = os.environ.get("ORCH_PROJECT", "Dukascopy")
ORCH_PROJECT_HOME = os.environ.get("ORCH_PROJECT_HOME", os.path.expanduser("~/Dukascopy"))
ORCH_AGENT_CI_HOME = os.environ.get("ORCH_AGENT_CI_HOME", os.path.expanduser("~/agent-ci"))
ORCH_VS_SH = os.environ.get("ORCH_VS_SH", os.path.expanduser("~/voicestudio/bin/vs.sh"))
ORCH_COMFY_SH = os.environ.get("ORCH_COMFY_SH", os.path.expanduser("~/comfyui/bin/comfy.sh"))
ORCH_MODE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "orch-mode.json")

_orch_registry = orchestrator.default_registry()
for _w in _orch_registry:
    if _w["id"] == "pipeline":
        _w["project"] = ORCH_PROJECT
        _w["label"] = f"{ORCH_PROJECT} pipeline"

_orch_controls = orchestrator.Controls({
    "state_path": ORCH_MODE_FILE,
    "pause_cmd": (f"cd {shlex.quote(ORCH_AGENT_CI_HOME)} && .venv/bin/python -m agent_ci.cli "
                  f"--config {shlex.quote(ORCH_PROJECT_HOME + '/config.yaml')} stop"),
    "resume_cmd": (f"rm -f {shlex.quote(ORCH_PROJECT_HOME + '/state/STOP')} && "
                   # the gateway is a system unit: point systemctl at the user's bus, or it fails
                   # "Failed to connect to bus" and the loop waits for the next watchdog tick (2026-11-01)
                   f"XDG_RUNTIME_DIR=/run/user/{os.getuid()} "
                   f"DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/{os.getuid()}/bus "
                   f"systemctl --user start agent-ci-watchdog@{ORCH_PROJECT}.service"),
    # retry start: pausing the loop does not free GPU1 until its in-flight step idles, and
    # vs.sh's detached lease retries in the background — re-calling it seats the container
    # once the lease lands. Loops ~2.5 min, succeeds the moment /health answers.
    "voice_start_cmd": (f"for i in $(seq 1 30); do bash {shlex.quote(ORCH_VS_SH)} start >/dev/null 2>&1; "
                        f"curl -sf -m4 http://127.0.0.1:3900/health >/dev/null 2>&1 && {{ echo READY; exit 0; }}; "
                        f"sleep 5; done; echo TIMEOUT; exit 1"),
    "voice_stop_cmd": f"bash {shlex.quote(ORCH_VS_SH)} stop",
    # ComfyUI (2026-11-01): comfy.sh start retries until its two session leases land
    "image_start_cmd": f"bash {shlex.quote(ORCH_COMFY_SH)} start",
    "image_stop_cmd": f"bash {shlex.quote(ORCH_COMFY_SH)} stop",
    # 2026-12-08: Voice mode stops an idle ComfyUI first and is refused under a running image job
    "image_queue_urls": ["http://127.0.0.1:8188/queue", "http://127.0.0.1:8189/queue"],
    "emit": _lease_emit,
})


def orch_status():
    """The orchestrator view for the dashboard: named workloads, waiting/ending, mode,
    recent arbiter events. Never raises (the dashboard must render even if a source hiccups)."""
    try:
        return orchestrator.build_status(
            _orch_registry, ARB.status(),
            cached("loaded", 2, get_loaded), list(_recent), inflight_snapshot(),
            cached("events_orch", 3, lambda: tel().events(limit=80)),
            _orch_controls.status())
    except Exception as e:
        return {"error": str(e), "mode": _orch_controls.status(),
                "cards": [], "workloads": [], "waiting": [], "recent_events": []}


def gpu_load_ticket(model, base=None, wait_s=None, aborted=None):
    """The load gate for `model` when Ollama does not hold it yet; None when it is loaded (no load
    happens). Raises gpulease.GpuBusy. Released by the caller (first byte / end of request) or by the
    journal's "llama-server started" line, whichever comes first."""
    if model_loaded_now(model, base):
        return None
    return ARB.ollama_load(model, wait_s=GPU_LEASE_OLLAMA_WAIT_S if wait_s is None else wait_s, aborted=aborted)


def gpu_status():
    """Read-only GPU state for local programs (GET /api/gpu/status): the streamed nvidia-smi sample,
    the leases and the per-card budget. Programs read this instead of running nvidia-smi."""
    gpus = cached("gpu", 2, get_gpu) or []
    pv = cached("gpu_pv", 2, gpu_pv_snapshot)
    arb = ARB.status()
    return {"ts": time.time(), "gpus": [{k: g.get(k) for k in ("index", "name", "total", "used", "free", "util",
                                                                "temp", "power", "sample_age_s")} for g in gpus],
            "ollama": [{"name": m["name"], "vram": m["vram"], "until": m.get("until")}
                       for m in (cached("loaded", 2, get_loaded) or [])],
            "leases": arb["leases"], "cards": arb["cards"], "gate": arb["gate"], "cap_frac": arb["cap_frac"],
            "gpu_pv": {"state": pv.get("state"), "reasons": [r.get("message") for r in pv.get("reasons") or []]}}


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
        "gpu_pv": cached("gpu_pv", 2, gpu_pv_snapshot),
        "gateway": {
            "port": LISTEN_PORT, "upstream": UPSTREAM,
            "backends": backends_status(),
            "uptime_s": int(time.time() - _started),
            "stats": dict(_stats),
            "config": {
                "buckets": CTX_BUCKETS, "cap": CTX_CAP, "agentic_ctx": AGENTIC_CTX,
                "num_predict_cap": NUM_PREDICT_CAP,
                "aliases": MODEL_ALIASES, "fallback": FALLBACK_CHAIN,
                "complexity_routing": ENABLE_COMPLEXITY_ROUTING,
                "timeouts": {"stream": READ_TIMEOUT_STREAM, "nonstream": READ_TIMEOUT_NONSTREAM,
                             "watchdog": {"stall": STALL_ABORT_SECONDS, "max": REQUEST_MAX_SECONDS},
                             "prefill": {"load_s": PREFILL_LOAD_SECONDS, "floor_tok_s": PREFILL_FLOOR_TOK_S,
                                         "no_fallback_above": PREFILL_NO_FALLBACK_TOKENS,
                                         "ratios": {k: round(max(v), 2) for k, v in dict(_est_ratios).items() if v},
                                         "ratio_default": ESTIMATE_RATIO_DEFAULT,
                                         "client_gone": ABORT_ON_CLIENT_GONE},
                             "early_headers": ({"hold_s": HEADERS_HOLD_SECONDS,
                                                "hold_oversize_s": HEADERS_HOLD_OVERSIZE_SECONDS,
                                                "heartbeat_s": HEARTBEAT_SECONDS} if EARLY_HEADERS else None)},
                "refuse_oversized": REFUSE_OVERSIZED_PROMPTS,
                "agentic_keep_alive": AGENTIC_KEEP_ALIVE,
            },
        },
        "gpu": [dict(g, state=g.get("state") or health.gpu_state(g)) for g in (cached("gpu", 2, get_gpu) or [])],
        "loaded": cached("loaded", 2, get_loaded),
        "installed": cached("installed", 15, get_installed),
        "procs": cached("procs", 4, get_procs),
        "task": cached("task", 20, get_task),
        "usage": compute_savings(),
        "policy": policy_snapshot(),
        "gpu_leases": ARB.status(),
        "orchestrator": orch_status(),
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
        return all(rows is not None for rows in loaded_by_backend().values())
    return cached("backend_ok", 5, probe)


def health_report():
    """The deterministic health + attention list (GW-OV-002 / GW-OV-007)."""
    now = time.time()
    gpus = cached("gpu", 2, get_gpu) or []
    summ = cached("gpu_summary15", 30, lambda: tel().gpu_summary(now - 900, now))
    by_gpu = {x["gpu"]: x for x in summ}
    for g in gpus:
        g["state"] = health.gpu_state(g, (by_gpu.get(g["index"]) or {}).get("idle_alloc_ratio"))
    # a card that holds a model the gateway asked to keep warm is idle on purpose
    warm, warm_gpus = kept_warm_models(), set()
    if warm:
        loaded_now = {m["name"] for m in cached("loaded", 2, get_loaded)}
        for pl in (cached("placements", 5, lambda: tel().placements()) or {}).values():
            if pl.get("model") in warm and pl.get("model") in loaded_now:
                warm_gpus |= {int(i) for i, v in (pl.get("gpus") or {}).items() if (v.get("model_mib") or 0) > 0}
    pv = cached("gpu_pv", 2, gpu_pv_snapshot)
    rep = health.health(range_stats("15m"), gpus, inflight_snapshot(), summ,
                        backend_ok=backend_ok(), stats1h=range_stats("1h"), kept_warm_gpus=warm_gpus, pv=pv)
    rep["kept_warm"] = sorted(warm)
    rep["gpu_pv"] = pv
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
            "pv_series": tel().pv_series(since, until, step), "pv_summary": tel().pv_summary(since, until),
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
    if path == "/_dash/backups":
        return ops.backups_report()
    if path == "/_dash/leases":
        return {"live": ARB.status(), "history": tel().leases(since=since, limit=int(one("limit", 50) or 50))}
    if path == "/_dash/swaps":
        return ops.swaps_report(tel(), days=int(one("days", 14) or 14))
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
        if self.path.startswith("/api/gpu/"):
            self._gpu_api()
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
        if self.path.startswith("/_dash/image/"):
            self._image_get()
            return
        if self.path.split("?", 1)[0] == "/_dash/claude/usage":
            try:
                body = claude_usage.summary()
            except Exception as e:
                body = {"error": repr(e)}
            self._send_bytes(200, "application/json", json.dumps(body, default=str).encode())
            return
        if self.path.split("?", 1)[0] == "/_dash/data":
            self._send_bytes(200, "application/json", json.dumps(dash_data()).encode())
            return
        if self.path.split("?", 1)[0] in ("/_dash/stats", "/_dash/requests", "/_dash/request",
                                          "/_dash/events", "/_dash/gpu", "/_dash/placements",
                                          "/_dash/telemetry", "/_dash/health", "/_dash/runs",
                                          "/_dash/trace", "/_dash/models", "/_dash/intel",
                                          "/_dash/backups", "/_dash/swaps", "/_dash/leases"):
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
            if sub == "/weekly":
                # computed here from the project's own files (read-only): agent-ci's API has
                # no per-week view and the gateway must not change the pipeline to get one
                self._send_bytes(200, "application/json",
                                 json.dumps(agentci_weekly(name, base_url, u.query), default=str).encode())
                return
            fwd_query = _strip_project(u.query)
            allowed = {"/status": "/api/status",
                       "/transcript": "/api/transcript",
                       "/transcript/body": "/api/transcript/body",
                       "/human_required": "/human_required",
                       "/briefing": "/api/briefing",
                       "/tokens": "/api/tokens",
                       "/roles": "/api/roles",
                       "/usage": "/api/usage",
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
        if self.path.startswith("/api/gpu/"):
            self._gpu_api()
            return
        self._passthrough("DELETE")

    def do_POST(self):
        if self.path.split("?", 1)[0] == "/api/policy":
            self._policy_api()
            return
        if self.path.startswith("/api/gpu/"):
            self._gpu_api()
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
        if self.path.split("?", 1)[0] == "/_dash/image/send":
            self._image_send()
            return
        if self.path.split("?", 1)[0] == "/_dash/agentci/usage":
            self._agentci_action(target="/api/usage")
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

    def _image_get(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/_dash/image/file":
                p = imagechat.image_path((q.get("f") or [""])[0])
                if not p:
                    self._send_bytes(404, "text/plain", b"no such image")
                    return
                with open(p, "rb") as fh:
                    data = fh.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/webp" if p.endswith(".webp") else "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "max-age=86400")
                self.end_headers()
                self.wfile.write(data)
                return
            if u.path == "/_dash/image/sessions":
                body = {"sessions": imagechat.sessions(), "comfy_up": imagechat.comfy_up()}
            elif u.path == "/_dash/image/session":
                body = {**imagechat.load((q.get("id") or [""])[0]), "comfy_up": imagechat.comfy_up()}
            else:
                self._send_bytes(404, "application/json", b'{"error":"unknown image path"}')
                return
        except (ValueError, OSError) as e:
            self._send_bytes(404, "application/json", json.dumps({"error": str(e)}).encode())
            return
        self._send_bytes(200, "application/json", json.dumps(body, default=str).encode())

    def _image_send(self):
        if not self._authorised():
            self._deny()
            return
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
            req = json.loads(self.rfile.read(length) or b"{}")
            sid, i = imagechat.send(req.get("text"), req.get("sid") or None, req.get("options") or {})
        except (ValueError, OSError, json.JSONDecodeError) as e:
            self._send_bytes(400, "application/json", json.dumps({"error": str(e)}).encode())
            return
        self._send_bytes(200, "application/json", json.dumps({"sid": sid, "turn": i}).encode())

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
            if unload_model(model):
                log(f"[dash] unloaded {model}")
                emit_event("model.unloaded", f"{model} unloaded from the dashboard",
                           entity_type="model", entity_id=model)
                self._send_bytes(200, "application/json", b'{"ok":true}')
            else:
                log(f"[dash] unload of {model} FAILED: the backend still lists it as loaded")
                self._send_bytes(502, "application/json", json.dumps(
                    {"ok": False, "error": f"{model} is still loaded: the backend did not unload it"}).encode())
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
        elif action == "orch_auto":
            log("[dash] orchestrator -> AUTO")
            self._send_bytes(200, "application/json", json.dumps(_orch_controls.set_auto(by="dashboard")).encode())
        elif action in ("orch_voice_mode", "orch_pipeline_mode", "orch_image_mode"):
            blocker = _orch_controls.voice_blocker() if action == "orch_voice_mode" else None
            if blocker:
                self._send_bytes(409, "application/json",
                                 json.dumps({"error": "image_busy", "detail": blocker}).encode())
            elif _orch_controls.busy():
                self._send_bytes(409, "application/json",
                                 json.dumps({"error": f"a switch is already running ({_orch_controls.busy()})"}).encode())
            else:
                fn = {"orch_voice_mode": _orch_controls.voice_mode,
                      "orch_image_mode": _orch_controls.image_mode,
                      "orch_pipeline_mode": _orch_controls.pipeline_mode}[action]
                log(f"[dash] orchestrator -> {action} (background)")
                threading.Thread(target=fn, kwargs={"by": "dashboard"}, daemon=True).start()
                self._send_bytes(200, "application/json",
                                 json.dumps({"ok": True, "started": True, "mode": _orch_controls.status()}).encode())
        elif action == "orch_control":
            name = str(body.get("name") or "")
            if _orch_controls.busy():
                self._send_bytes(409, "application/json",
                                 json.dumps({"error": f"a switch is running ({_orch_controls.busy()})"}).encode())
            elif name not in ("pause_pipeline", "resume_pipeline", "load_voice", "stop_voice", "stop_image"):
                self._send_bytes(400, "application/json", json.dumps({"error": f"unknown control {name!r}"}).encode())
            else:
                log(f"[dash] orchestrator control: {name} (background)")
                threading.Thread(target=lambda: _orch_controls.run_named(name, by="dashboard"), daemon=True).start()
                self._send_bytes(200, "application/json", json.dumps({"ok": True, "started": True}).encode())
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
            unload_model(model, timeout=30, confirm=10)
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

        ticket = None
        if method == "POST" and model and path in GPU_LOAD_PASSTHROUGH:
            try:                                  # an embedding/completion model load is a GPU load too
                ticket = gpu_load_ticket(model)
            except gpulease.GpuBusy as e:
                _rec("gpu_leased")
                self._send_bytes(503, "application/json", json.dumps(
                    {"error": f"gateway: GPU busy, {model} cannot load now: {e}", "code": "gpu_leased"}).encode())
                return
        try:
            self._passthrough_send(method, payload, _rec, ticket)
        finally:
            if ticket:
                ticket.release()

    def _passthrough_send(self, method, payload, _rec, ticket=None):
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
        if ticket:
            ticket.release()                      # headers back = the model answered, so it is loaded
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
        no_fallback, client_wait = client_overrides(self.headers)

        # --- capability-aware routing (transparent model switching) -------------------
        # If the chosen model can't serve THIS request (e.g. the task history carries
        # screenshots but the model has no vision), route to a capable model up front —
        # with an explicit reason — instead of letting Ollama 400 into a blind fallback.
        needs = request_needs(body)
        why = ""
        if needs and not supports(model, needs):
            missing = "+".join(sorted(needs - (get_caps(model) or set())))
            alt = None if no_fallback else next((m for m in build_chain(model)[1:] if supports(m, needs)), None)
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
        _ua = self.headers.get("User-Agent", "") or ""
        _client = (self.client_address[0] if self.client_address else "") or ""
        _src = classify_source(_ua, _client, self.path, bool(body.get("tools")), requested)
        if agentic:
            # grow the window with the conversation (ladder + hysteresis), capped per model —
            # small fast window for short threads, steps up only as the prompt climbs.
            # Size from the CALIBRATED token count: the character estimate undercounts ~2x for
            # tool/reasoning traffic, so the raw estimate picked a window too small, Ollama
            # refused the prompt, and the request fell back to the base model at full context.
            ctx = choose_agentic_ctx(model, calibrated_tokens(ptok, _src, "typical"))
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

        # the wait for the first token is sized from the prompt (see PREFILL_*)
        ptok_cal = calibrated_tokens(ptok, _src)
        allowance = prefill_allowance(ptok_cal, streaming)
        if client_wait and client_wait > allowance:
            allowance = client_wait
            tnote += f" wait:{client_wait}s"
        read_timeout = allowance + PREFILL_BACKSTOP_SECONDS
        if allowance > READ_TIMEOUT_STREAM and streaming:
            tnote += f" first-token<={allowance}s(~{ptok_cal}tok)"
        if no_fallback:
            tnote += " pinned"
        # fallbacks must also be able to serve the request — skip incapable ones, and
        # ones whose context cannot hold the prompt: a truncated prompt answers a
        # different question than the one that was asked
        ptok_fit = calibrated_tokens(ptok, _src, "typical")
        attempt_flags = set()      # what went wrong on the way, kept on the request's record
        chain = []
        for _m in build_chain(model):
            if _m != model and (no_fallback or not supports(_m, needs)):
                continue
            _win = (AGENTIC_CTX_BY_MODEL.get(_m, AGENTIC_CTX) if agentic else None)
            if not fits_context(_m, ptok_fit, _win):
                _lim = min(x for x in ((model_meta(_m) or {}).get("ctx"), _win) if x)
                if _m == model:
                    attempt_flags.add("prompt_exceeds_context")
                    log(f"[fit] WARNING: ~{ptok_fit} prompt tokens may exceed the {_lim} window of {_m} "
                        f"— Ollama counts exactly and " + ("refuses" if REFUSE_OVERSIZED_PROMPTS else "truncates"))
                    emit_event("request.prompt_exceeds_context",
                               f"~{ptok_fit} prompt tokens exceed the {_lim} window of {_m}",
                               severity="warning", entity_type="model", entity_id=_m,
                               meta={"prompt_tokens": ptok_fit, "context": _lim,
                                     "requested": requested})
                else:
                    log(f"[fit] fallback {_m} skipped: ~{ptok_fit} prompt tokens do not fit its {_lim} window")
                    emit_event("route.fallback_skipped",
                               f"{_m} left out of the chain: ~{ptok_fit} prompt tokens do not fit its {_lim} window",
                               severity="info", entity_type="model", entity_id=_m,
                               meta={"prompt_tokens": ptok_fit, "context": _lim,
                                     "requested": requested})
                    continue
            chain.append(_m)
        t0 = time.monotonic()
        _stats["total"] += 1
        rid = inflight_start(self.path, model, ptok, streaming, eff_cap,
                             source=_src, ua=_ua[:160], client=_client, ctx=ctx,
                             tokens_cal=ptok_cal, prefill_limit=allowance, sock=self.connection)
        log(f"#{rid} {self.path} model={model}{note} ~{ptok}tok -> num_ctx={ctx} stream={streaming}{tnote}"
            + (f" task={corr['task_id']}/{corr['stage']}" if corr.get("task_id") else ""))
        hb = None
        if EARLY_HEADERS and streaming:
            hb = _EarlyHeaders(self, rid, oai,
                               HEADERS_HOLD_OVERSIZE_SECONDS if "prompt_exceeds_context" in attempt_flags
                               else HEADERS_HOLD_SECONDS, HEARTBEAT_SECONDS).start()
        _wall0 = time.time()
        base_row = {"id": rid, "ts": _wall0, "path": self.path, "requested": requested,
                    "tokens": ptok, "stream": streaming, "why": why,
                    "source": _src, "ua": _ua[:160], "client": _client, **corr}

        # inflight_end() is guaranteed by the finally below. Without it, any exit path
        # that skips the explicit cleanup — a client disconnect while we send response
        # headers, fallback exhaustion, an encode error — leaks the tracker entry, which
        # then sits on the dashboard stuck at "connecting…" until the 30-min stale sweep.
        _tickets = []          # GPU load gate tickets (gpulease.py), released at the latest in the finally
        try:
            with _GenSlot(backend_for(model)) as slot:  # one generation at a time on THIS model's GPU
                inflight_update(rid, phase="running", run_at=time.monotonic())
                with _inflight_lock:
                    _row = _inflight.get(rid) or {}
                    _ab, _kind = _row.get("aborted"), _row.get("abort_kind")
                if not _ab and ABORT_ON_CLIENT_GONE and client_gone(self.connection):
                    _ab, _kind = "client disconnected in the queue, before the first token", "client"
                    inflight_update(rid, aborted=_ab, abort_kind=_kind)
                    log(f"  #{rid} client left while queued ({model})")
                    emit_event("request.client_gone", f"#{rid} {model}: {_ab}", severity="warning",
                               entity_type="request", entity_id=rid,
                               meta={"model": model, "kind": "client"}, correlation_id=rid)
                if _ab:
                    # ended while it waited for the slot: nothing was generated for it
                    status = abort_status({"cancelled": _row.get("cancelled"), "abort_kind": _kind})
                    record({**base_row, "t": _now(), "ts_end": time.time(),
                            "model": model, "in": 0, "out": 0, "ctx": ctx, "fallback": False,
                            "route": route, "status": status, "error": _ab,
                            "flags": ["client_gone"] if _kind == "client" else [],
                            **inflight_timings(rid),
                            "ms": int((time.monotonic() - t0) * 1000)})
                    self._reply_error(hb, 499, oai, f"gateway: request {status}: {_ab}", "cancelled")
                    return
                for i, m in enumerate(chain):
                    slot.use(backend_for(m))            # a fallback on another GPU queues there instead
                    payload = dict(body)
                    payload["model"] = m
                    opts = dict(payload.get("options") or {})
                    if agentic:                     # a fallback gets its own right-sized window
                        ctx = choose_agentic_ctx(m, ptok_fit)   # calibrated real-size estimate
                    opts["num_ctx"] = ctx
                    if out_cap:                              # runaway-output guard (agentic only, tighten-only)
                        cur = opts.get("num_predict")
                        if cur is None or cur < 0 or cur > out_cap:
                            opts["num_predict"] = out_cap
                    payload["options"] = opts
                    if REFUSE_OVERSIZED_PROMPTS and "truncate" not in payload:
                        payload["truncate"] = False      # an oversized prompt is refused, not cut
                    if agentic and AGENTIC_KEEP_ALIVE and "keep_alive" not in payload:
                        payload["keep_alive"] = AGENTIC_KEEP_ALIVE
                        keep_warm(m)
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
                    # a load of a model Ollama does not hold yet goes through the GPU load gate:
                    # never beside an external program's load, and it must fit beside its leases
                    _ticket = None
                    try:
                        _gw0 = time.monotonic()
                        _ticket = gpu_load_ticket(m, backend_for(m),
                                                  aborted=lambda: (_inflight.get(rid) or {}).get("aborted"))
                        if _ticket:
                            _tickets.append(_ticket)
                            if time.monotonic() - _gw0 > 1:
                                log(f"  #{rid} waited {time.monotonic() - _gw0:.0f}s for the GPU load gate ({m})")
                    except gpulease.GpuBusy as e:
                        attempt_flags.add("gpu_leased")
                        log(f"  #{rid} [GPU] load of {m} refused: {e}")
                        record({**base_row, "t": _now(), "ts_end": time.time(),
                                "model": m, "in": 0, "out": 0, "ctx": ctx, "fallback": m != model,
                                "route": "fallback" if m != model else route,
                                "status": "refused", "error": str(e), "flags": sorted(attempt_flags),
                                **inflight_timings(rid), "ms": int((time.monotonic() - t0) * 1000)})
                        self._reply_error(hb, 499 if e.reason == "aborted" else 503, oai,
                                          f"gateway: GPU busy, {m} cannot load now: {e}",
                                          "server_error", code="gpu_leased")
                        return
                    inflight_update(rid, gen_start=time.monotonic(), first_byte=None)
                    try:
                        # the connection is registered BEFORE the wait for the first
                        # token, so the watchdog and the cancel button can end a prefill
                        resp = open_upstream("/api/chat" if oai else self.path,
                                             data, read_timeout, base=backend_for(m),
                                             on_connect=lambda c: inflight_attach(rid, c))
                        inflight_attach(rid, resp, anchor=False)
                        first = resp.read(1)
                        if _ticket:
                            _ticket.release()            # a first byte means the model is loaded
                        if not first:
                            raise IOError("empty upstream response")
                        if streaming:
                            set_read_timeout(resp, READ_TIMEOUT_STREAM)
                    except Exception as e:
                        if _ticket:
                            _ticket.release()
                        last = (i == len(chain) - 1)
                        with _inflight_lock:
                            _row = _inflight.get(rid) or {}
                            _ab, _cancelled = _row.get("aborted"), _row.get("cancelled")
                            _kind = _row.get("abort_kind")
                        if not _ab and isinstance(e, (socket.timeout, TimeoutError)):
                            # the socket backstop fired before the watchdog looked
                            _ab = (f"no first token in {int(time.monotonic() - (_row.get('start') or t0))}s "
                                   f"(allowance {allowance}s for ~{ptok_cal} prompt tokens)")
                            _kind = "prefill"
                            inflight_update(rid, aborted=_ab, abort_kind=_kind)
                            emit_event("request.prefill_timeout", f"#{rid} {m}: {_ab}", severity="warning",
                                       entity_type="request", entity_id=rid,
                                       meta={"model": m, "kind": "prefill", "prompt_tokens_calibrated": ptok_cal,
                                             "prefill_allowance_s": allowance}, correlation_id=rid)
                        if _kind == "prefill":
                            attempt_flags.add("prefill_timeout")
                            if ptok_cal <= PREFILL_NO_FALLBACK_TOKENS and not last:
                                # a SMALL prompt that gets no first token is a wedged
                                # model, not slow reading: walk the chain
                                log(f"  #{rid} attempt {m} gave no first token: {_ab} -> falling back")
                                emit_event("route.attempt_failed", f"#{rid} {m}: {_ab}", severity="warning",
                                           entity_type="model", entity_id=m,
                                           meta={"detail": _ab, "last": False, "requested": requested},
                                           correlation_id=rid)
                                inflight_update(rid, aborted=None, abort_kind=None, resp=None)
                                continue
                        if _ab:
                            # an operator cancel, a client that left, or a big prompt that
                            # ran out of prefill time is not an upstream failure: no
                            # fallback (it would evict this model and the prompt it has
                            # already read), one honest record
                            status = abort_status({"cancelled": _cancelled, "abort_kind": _kind})
                            if _kind == "client":
                                attempt_flags.add("client_gone")
                            log(f"  #{rid} {status} before first byte ({m}): {_ab}")
                            record({**base_row, "t": _now(), "ts_end": time.time(),
                                    "model": m, "in": 0, "out": 0, "ctx": ctx,
                                    "fallback": m != model,
                                    "route": "fallback" if m != model else route,
                                    "status": status, "error": _ab, "flags": sorted(attempt_flags),
                                    **inflight_timings(rid),
                                    "ms": int((time.monotonic() - t0) * 1000)})
                            hint = (" — the model was still reading the prompt; retry to resume from what it "
                                    "has read, or shorten the conversation") if _kind == "prefill" else ""
                            self._reply_error(hb, 499 if (_cancelled or _kind == "client") else 504, oai,
                                              f"gateway: request {status}: {_ab}{hint}",
                                              "cancelled" if (_cancelled or _kind == "client") else "timeout")
                            return
                        # surface Ollama's actual error message (e.g. "model does not
                        # support images"), not just the bare status code
                        detail = ""
                        if isinstance(e, urllib.error.HTTPError):
                            try:
                                detail = e.read(600).decode("utf-8", "replace").strip()
                            except Exception:
                                pass
                        too_big = context_error(detail) if getattr(e, "code", None) in (400, 413, 422) else None
                        if too_big:
                            # the prompt does not fit THIS window. Only a model with a larger
                            # one can serve it; the same prompt to the same size is refused again
                            n_tok, n_win = too_big
                            if n_tok:
                                learn_estimate(_src, ptok, n_tok)       # an exact count, for free
                            need = (n_tok or ptok_fit) + CTX_MIN_OUTPUT
                            larger = []
                            for _m in chain[i + 1:]:
                                _w = [x for x in ((model_meta(_m) or {}).get("ctx"),
                                                  AGENTIC_CTX_BY_MODEL.get(_m, AGENTIC_CTX) if agentic else None) if x]
                                if _w and min(_w) >= need and min(_w) > (n_win or 0):
                                    larger.append(_m)
                            chain[i + 1:] = larger
                            if larger:
                                log(f"  #{rid} {m} refused the prompt ({n_tok} tokens > {n_win}) -> {larger[0]} has the room")
                                emit_event("route.attempt_failed", f"#{rid} {m}: prompt of {n_tok} tokens exceeds its {n_win} window",
                                           severity="warning", entity_type="model", entity_id=m,
                                           meta={"detail": detail, "last": False, "requested": requested},
                                           correlation_id=rid)
                                continue
                            attempt_flags.add("context_exceeded")
                            attempt_flags.discard("prompt_exceeds_context")
                            msg = context_error_message(n_tok, n_win)
                            log(f"  #{rid} [REFUSED] {m}: the prompt is {n_tok} tokens, the window {n_win}; "
                                f"no model in the chain has more room")
                            emit_event("request.context_exceeded",
                                       f"#{rid} {m}: the prompt is {n_tok} tokens and the window {n_win}; refused, not cut",
                                       severity="warning", entity_type="model", entity_id=m,
                                       meta={"prompt_tokens": n_tok, "context": n_win, "estimated": ptok,
                                             "requested": requested}, correlation_id=rid)
                            record({**base_row, "t": _now(), "ts_end": time.time(),
                                    "model": m, "in": n_tok or 0, "out": 0, "ctx": n_win or ctx,
                                    "fallback": m != model,
                                    "route": "fallback" if m != model else route,
                                    "status": "refused", "error": msg, "flags": sorted(attempt_flags),
                                    **inflight_timings(rid),
                                    "ms": int((time.monotonic() - t0) * 1000)})
                            self._reply_error(hb, 400, oai, msg, "invalid_request_error",
                                              code="context_length_exceeded", param="messages")
                            return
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
                                    "flags": sorted(attempt_flags),
                                    **inflight_timings(rid),
                                    "ms": int((time.monotonic() - t0) * 1000)})
                            msg = f"gateway: all models failed, last {m}: {e}" + (f" — {detail[:300]}" if detail else "")
                            self._reply_error(hb, 504, oai, msg, "upstream_error")
                        continue

                    fell_back = (m != model)
                    if fell_back:
                        _stats["fallbacks"] += 1
                        log(f"  #{rid} served by fallback {m}")
                        emit_event("route.fallback", f"#{rid} served by fallback {m} (wanted {model})",
                                   severity="warning", entity_type="model", entity_id=m,
                                   meta={"wanted": model, "requested": requested},
                                   correlation_id=rid)
                    early = hb.stop() if hb else False
                    if not early:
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
                            status = abort_status(_row)
                            log(f"  #{rid} {status} mid-stream ({m}): {ab}")
                        else:
                            status = "drop"
                            log(f"  mid-stream drop ({m}): {e!r}")
                    tin, tout, done_reason = extract_token_counts(buf)
                    shape = extract_reply_shape(buf)
                    flags = reply_flags(shape, done_reason, bool(payload.get("format")))
                    add_usage(m, tin, tout, flags)
                    if prompt_truncated(ptok, tin, ctx):
                        attempt_flags.add("prompt_truncated")
                        log(f"  #{rid} [TRUNCATED] {m} read {tin} of at least {ptok} prompt tokens: the prompt "
                            f"exceeded the {ctx} window and Ollama kept about half of it")
                        emit_event("request.prompt_truncated",
                                   f"#{rid} {m}: the prompt exceeded the {ctx} window; Ollama read {tin} tokens of it",
                                   severity="warning", entity_type="model", entity_id=m,
                                   meta={"ctx": ctx, "in": tin, "estimated": ptok}, correlation_id=rid)
                    elif status == "ok" and tin and not (ctx and tin >= ctx - 64):
                        learn_estimate(_src, ptok, tin)      # a truncated prompt teaches nothing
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
                            "flags": sorted(set(flags) | attempt_flags),
                            "early_headers": bool(hb and hb.committed), "keepalives": hb.beats if hb else 0,
                            "vetoes": len(vetoes),
                            "veto_reasons": [r["reason"] for ev in vetoes for r in ev["refused"]][:6],
                            "source": _src, "ua": _ua[:160], "client": _client,
                            "ms": int((time.monotonic() - t0) * 1000)})
                    return
        finally:
            for _t in _tickets:
                _t.release()
            if hb:
                hb.stop()
            inflight_end(rid)

    def _reply_error(self, hb, status, oai, message, kind="upstream_error", code=None, param=None):
        """An error for this request, in the form the moment allows: its real HTTP status
        while the response has not started, else in-band on the stream that has (the status
        is committed to 200 once headers are sent). Never raises: the client may be gone."""
        early = hb.stop() if hb else False
        if oai:
            err = {"error": {"message": message, "type": kind}}
            if code:
                err["error"]["code"] = code
            if param:
                err["error"]["param"] = param
        else:
            err = {"error": (f"{code}: " if code else "") + message}
        try:
            if not early:
                self._send_bytes(status, "application/json", json.dumps(err).encode())
                return
            if oai:
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            else:
                self.wfile.write(json.dumps(err).encode() + b"\n")
            self.wfile.flush()
        except Exception:
            pass
        self.close_connection = True

    def _refetch_nonstream(self, payload, rid, read_timeout):
        """Ask upstream again (used by the action policy), keeping the watchdog fed."""
        data = json.dumps({**payload, "stream": False}).encode()
        resp = open_upstream("/api/chat", data, read_timeout, base=backend_for(payload.get("model") or ""))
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

    def _gpu_api(self):
        """GPU leases (gpulease.py). GET /api/gpu/status: read-only GPU state for local programs
        (loopback or the LAN token, like the dashboard). Writes need the gateway token
        (X-Gateway-Token, lan-token.txt) AND loopback unless GPU_LEASE_ALLOW_LAN=1:
          POST   /api/gpu/lease               {client, gpu, mb, ttl_s, purpose, wait_s, resident}
          POST   /api/gpu/lease/<id>/renew    {used_mb, loaded}
          POST   /api/gpu/lease/<id>/release  (or DELETE /api/gpu/lease/<id>)"""
        path = self.path.split("?", 1)[0].rstrip("/")
        def reply(code, obj):
            self._send_bytes(code, "application/json", json.dumps(obj, default=str).encode())
        if self.command == "GET":
            if not self._authorised():
                self._deny()
                return
            if path in ("/api/gpu/status", "/api/gpu/leases"):
                reply(200, gpu_status())
            elif path == "/api/gpu/mode":
                # 2026-12-08: one small read for LAN clients taking turns on the cards (image vs voice)
                reply(200, {"mode": _orch_controls.status(), "image_jobs": _orch_controls.image_jobs(),
                            "voice_blocker": _orch_controls.voice_blocker(),
                            "leases": [{k: l.get(k) for k in ("client", "gpu", "mb", "state", "purpose")}
                                       for l in (gpu_status().get("leases") or [])]})
            else:
                reply(404, {"error": "unknown GPU path"})
            return
        if not (self._is_local() or GPU_LEASE_ALLOW_LAN):
            reply(403, {"error": "GPU leases are localhost-only"})
            return
        want = lan_token()
        if not want or (self.headers.get("X-Gateway-Token") or "").strip() != want:
            reply(401, {"error": "GPU leases need the gateway token in X-Gateway-Token "
                                 "(~/ollama-gateway/lan-token.txt)"})
            return
        length = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            reply(400, {"error": "bad json"})
            return
        parts = path.split("/")          # ['', 'api', 'gpu', 'lease', <id>, <verb>]
        if self.command == "POST" and path == "/api/gpu/lease":
            try:
                lease = ARB.acquire(body.get("client"), body.get("gpu", 0), body.get("mb"), body.get("ttl_s"),
                                    body.get("purpose", ""), body.get("wait_s", 30), bool(body.get("resident")))
            except ValueError as e:
                reply(400, {"error": str(e)})
                return
            except gpulease.GpuBusy as e:
                self._send_bytes(503, "application/json", json.dumps(
                    {"error": str(e), "reason": e.reason, "detail": e.detail}, default=str).encode(),
                    [("Retry-After", "30")])
                return
            reply(200, dict(lease, renew_every_s=max(5, lease["ttl_s"] // 3)))
            return
        if len(parts) >= 5 and parts[3] == "lease":
            lid = parts[4]
            verb = parts[5] if len(parts) > 5 else ("release" if self.command == "DELETE" else "")
            if verb == "renew" and self.command == "POST":
                got = ARB.renew(lid, body.get("used_mb"), bool(body.get("loaded")))
                if got is None:
                    reply(404, {"error": f"no lease {lid}: it expired or the gateway restarted; acquire again "
                                         "(resident=true for memory already loaded)"})
                else:
                    reply(200, got)
                return
            if verb == "release":
                ok = ARB.release(lid, str(body.get("reason") or "released")[:80])
                reply(200 if ok else 404, {"released": ok})
                return
        reply(404, {"error": "unknown GPU path"})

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
                   # the task's own TMPDIR(s): file_editor may write there (never / , /tmp or ~ itself)
                   "tmp_dirs": [str(x) for x in (body.get("tmp_dirs") or [])
                                if x and os.path.isabs(str(x))
                                and os.path.normpath(str(x)) not in ("/", "/tmp", os.path.expanduser("~"))],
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
    try:                                       # leases live in memory: the old process's ended with it
        n = tel().close_open_leases("gateway restart")
        if n:
            log(f"[gpu-lease] {n} lease(s) of the previous process closed; holders re-register on their next renew")
    except Exception as e:
        print(f"[gpu-lease] {e!r}", file=sys.stderr)
    seed_calibration()
    emit_event("gateway.started", f"gateway started on :{LISTEN_PORT} (pid {os.getpid()})",
               meta={"port": LISTEN_PORT, "upstream": UPSTREAM})
    start_gpu_streams()
    threading.Thread(target=dxg_follower, daemon=True).start()
    threading.Thread(target=gpu_sampler, daemon=True).start()
    threading.Thread(target=watchdog, daemon=True).start()
    imagechat.recover()
    claude_usage.start(project_urls=lambda: [p["url"] for p in agentci_projects()],
                       project_roots=lambda: [p.get("root") for p in agentci_project_states() if p.get("root")],
                       log=log)
    for _unit in OLLAMA_UNITS:
        threading.Thread(target=journal_follower, args=(_unit,), daemon=True).start()
        threading.Thread(target=load_time_backfill, args=(_unit,), daemon=True).start()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    log(f"Ollama smart gateway + dashboard on http://{LISTEN_HOST}:{LISTEN_PORT}  ->  {', '.join(BACKENDS)}"
        + (f"  (placement in {os.path.basename(BACKENDS_FILE)})" if len(BACKENDS) > 1 else ""))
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
    log(f"first-token allowance = max({READ_TIMEOUT_STREAM}s, {PREFILL_LOAD_SECONDS}s load + calibrated prompt tokens / "
        f"{PREFILL_FLOOR_TOK_S} tok/s); no fallback on a prefill timeout above {PREFILL_NO_FALLBACK_TOKENS} tokens; "
        f"client-gone check {'on' if ABORT_ON_CLIENT_GONE else 'off'}")
    log(f"oversized prompts are {'refused (HTTP 400 context_length_exceeded)' if REFUSE_OVERSIZED_PROMPTS else 'left to Ollama (truncated)'}; "
        + (f"streaming requests get headers after {HEADERS_HOLD_SECONDS}s of silence and a keep-alive every {HEARTBEAT_SECONDS}s; "
           if EARLY_HEADERS else "early headers off; ")
        + f"agentic keep-alive {AGENTIC_KEEP_ALIVE or 'left to Ollama'}")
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
