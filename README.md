# Ollama smart gateway

Thin, zero-dependency reverse proxy in front of Ollama. Point clients at
`http://127.0.0.1:11500` instead of `http://127.0.0.1:11434`.

## Why
Local models were painful: a client asking for a 27B model at 64k context spilled
to CPU, timed out at 300s, and looped. This gateway makes that impossible.

## What it does
1. **Dynamic context sizing** — estimates prompt tokens, sets `num_ctx` to the
   smallest bucket that fits (4k/8k/16k/32k, hard cap 32768). No wasted KV cache.
2. **Model normalization** — `qwen3.8:27b-64k`/`-32k` → `qwen3.8:27b` (see
   `MODEL_ALIASES`). A mis-set client can't hurt you.
3. **Fallback** — on timeout/404 walks `FALLBACK_CHAIN` (`qwen3.8:27b` → `qwen3:8b`).
3b. **Capability routing** (2026-08-31) — before sending, checks what the request
   needs (`vision` when messages carry images, `tools`) against the model's
   capabilities (`POST /api/show`, cached). If the active/override model can't
   serve it, the request is routed to the first capable model in the chain and
   logged as `[caps] … lacks [vision] -> serving …`; the dashboard shows a
   `needs vision` chip on the row and a `caps-rerouted` counter. Incapable
   fallbacks are also skipped. This keeps a model switch transparent — e.g.
   `qwen3-coder:30b` (no vision) + a Cline task with screenshots used to 400 on
   every request and silently fall back; now it's rerouted up front. A client-sent
   `think` flag is instead STRIPPED for models without the thinking capability
   (Cline sends one; nothing is lost — the model answers without a thinking
   stream — and the chosen model keeps serving; logged as `think:stripped`).
   Upstream HTTP errors are logged WITH Ollama's error body, not just the status
   code. The dashboard Overview and Models pages show the live failover chain
   with each model's capabilities.
4. **Serialized loads** — one heavy generation at a time (a mutex) → no VRAM thrash
   with the history-RAG.
5. **Logging** — every decision to stdout and `gateway.log`.
Everything else (`/api/tags`, `/api/embeddings`, `/v1/*`, pulls) is passed through.

## Run
    "C:\Users\crist\.claude\history-rag\venv\Scripts\pythonw.exe" gateway.py
(any Python 3 works — it's stdlib only).

## Auto-start at logon (run once, in an elevated-or-normal shell you own)
    schtasks /Create /TN "OllamaGateway" ^
      /TR "\"C:\Users\crist\.claude\history-rag\venv\Scripts\pythonw.exe\" \"C:\Users\crist\.claude\ollama-gateway\gateway.py\"" ^
      /SC ONLOGON /RL LIMITED /F
    schtasks /Run /TN "OllamaGateway"

## Point clients at it (ONLY after auto-start exists)
- **RAG**: set env `OLLAMA_HOST_URL=http://127.0.0.1:11500`, or change the default
  in `ragcore.py` (`OLLAMA = ...`). Then restart the RAG servers.
- **Cline**: Settings → Ollama → Base URL `http://127.0.0.1:11500`.

## Dashboard and telemetry (rebuilt 2026-09-27)

The UI is static files in `ui/` (`index.html`, `app.css`, `components.js`,
`app.js`), read per request under `/` and `/ui/*` — edit and refresh, no
restart. Backend changes (`gateway.py`, `telemetry.py`, `health.py`) need
`sudo systemctl restart ollama-gateway.service`, done only when `/_dash/data`
shows an empty in-flight list: a restart aborts whatever is generating.

Everything time-ranged comes from `telemetry.db` (SQLite, beside this file):

- `requests` — one row per completed request: measured queue / TTFT /
  generation time, tokens, route reason, status, and the agent-ci
  run/task/stage/project headers when present (90 days).
- `gpu_samples` — every 5 s: VRAM, compute, temperature, power and limit,
  clocks, fan, throttle mask, PCIe gen/width and throughput (8 days).
- `events` — model, GPU, routing, gateway, policy and agent-ci events with a
  severity, an entity and a correlation id (90 days).
- `placements` — which GPU holds which model, from the Ollama journal's
  per-device buffer lines at load (the only source of that fact on this host).

Read-only JSON, all under `/_dash/` and scoped by `?range=15m|1h|6h|24h|7d`:
`stats`, `requests`, `request?id=`, `events`, `gpu`, `models`, `intel`,
`trace?run=|task=`, `runs`, `placements`, `health`, `telemetry`.

Derived states and findings are rules in `health.py` and carry the numbers
that fired them. Not measurable here and shown as such: per-process GPU
memory (WSL2) and KV-cache usage (Ollama).

Tests: `python3 -m pytest tests -q`.

## Config
All knobs are at the top of `gateway.py`: `CTX_BUCKETS`, `CTX_CAP`,
`MODEL_ALIASES`, `FALLBACK_CHAIN`, timeouts, and the `ENABLE_COMPLEXITY_ROUTING`
v2 hook (off by default — routing by complexity is fragile).

`AGENTIC_CTX_BY_MODEL` caps the pinned Cline window per model: qwen3-coder:30b
at the full 262k needed ~35 GB and filled both 3090s to the last GB — prompt
processing collapsed to ~60 tok/s and every big turn died on the stall watchdog
("Model returned empty response" loop). At 131k it takes 28 GB and runs fast.
Related: the stall watchdog scales its allowance with prompt size
(`STALL_EXTRA_PER_TOK`), and its clock starts when the generation starts, not
when the request begins queueing behind the mutex.
