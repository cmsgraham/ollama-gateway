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

## Two GPUs, two backends (2026-09-28)
Ollama in WSL puts every model on the same card, and the gateway allowed one generation at a time overall,
so two experiments time-sliced one GPU while the other sat idle. Now the gateway takes several backends
(`GATEWAY_UPSTREAMS`, comma-separated; the first is the primary for the shared model store) and holds one
generation lock per backend. A request is routed by model: a pin in `backends.json`, else the backend where
the model is already loaded, else where it was placed before, else the least-loaded backend; a model seen for
the first time is placed automatically and the placement is remembered in `backends.json`, so pulling a new
model needs no configuration. To pin by hand, add `"pins": {"qwen3:8b": "http://127.0.0.1:11436"}` to that
file (read at start). `contrib/install-two-backends.sh` installs the second Ollama unit pinned to GPU 1, the
GPU pin for the first, and the gateway drop-in, then restarts both. The dashboard status carries a `backends`
list (up, loaded, VRAM, busy, pinned, placed).

## The wait for the first token (2026-09-29)
Ollama sends nothing, headers included, until the first token exists, so a cold model reading a long
agentic prompt is silent for minutes (a 172k-token Cline task: ~4.5 min at 650-900 tok/s). The flat 180 s
read timeout cut every such request at 50-74% of its prompt, fell back to a second cold model (which
evicted the first and the prompt it had read), then to `qwen3:8b`, whose 40k window truncated the prompt
for a client that had already left; the retry started cold again. What the gateway does now:

- **Allowance sized from the prompt**: `max(READ_TIMEOUT_STREAM, PREFILL_LOAD_SECONDS + prompt tokens /
  PREFILL_FLOOR_TOK_S)`. Prompt tokens = the character estimate x a ratio learned per source from what
  Ollama counted (the highest of the last 20; seeded from `telemetry.db` at start; 2.0 until one is seen).
  Non-streaming replies get `READ_TIMEOUT_NONSTREAM` plus the same need.
- **The watchdog owns prefill**: the upstream connection is registered before the wait, so the watchdog
  and the cancel button can end a request that is still reading. Stall and max now count from the first
  token. The socket timeout is a backstop 15 s behind the allowance and drops back to 180 s once output flows.
- **No fallback on a slow read**: a prompt above `PREFILL_NO_FALLBACK_TOKENS` that runs out of time ends
  with a 504 (`prefill_timeout`); the model stays loaded and a retry resumes from what it has read. At or
  below it, no first token means a wedged model and the chain is walked as before.
- **Fallbacks must fit**: a model whose context cannot hold the prompt is left out of the chain
  (`route.fallback_skipped`); a primary that cannot is served with a warning (`request.prompt_exceeds_context`).
- **Truncation is named**: Ollama cuts a prompt that exceeds the window to about half of it, silently. The
  record gets `prompt_truncated`, the event `request.prompt_truncated`, and the health state degrades.
- **A client that hung up** while queued or in prefill is ended within one watchdog tick (`client_gone`,
  status `drop`), instead of generating for nobody while the slot is held.
- **Health**: `prefill_timeout` (1 = warning, 2 in 15 min = critical: a client retrying into the same
  wall), `client_gone` (2 = warning), `prompt_truncated` (1 = warning). Tests: `tests/test_prefill.py`.

## Refuse, keep alive, stay warm (2026-09-29, after research)
The first-token allowance above makes a cold read survivable at the gateway; it does not stop the CLIENT
from leaving (Cline and Node's undici wait 300 s for response headers) and it does not avoid the cold read.
What production gateways and the servers themselves do, and what this gateway does now:

- **Oversized prompts are refused, not cut** (`REFUSE_OVERSIZED_PROMPTS`). Every request carries
  `truncate: false` unless the client set it. Ollama then answers 400 with the exact counts in ~0.3 s
  (model loaded) and the gateway passes it on as HTTP 400 `context_length_exceeded` — the contract Cline,
  Roo Code and OpenHands compact on. Status `refused`, flag `context_exceeded`, no fallback except to a model
  with a LARGER window. `shift` is never sent: it is a launch flag of the runner and a change reloads the model.
- **Early headers and keep-alives** (`EARLY_HEADERS`, streaming only). After `HEADERS_HOLD_SECONDS` (60) of
  silence the gateway sends the response headers, then a keep-alive every `HEARTBEAT_SECONDS` (15): a blank
  line on NDJSON, `: keep-alive` on SSE. Errors inside the hold keep their real status; later ones are
  reported in-band (`{"error": ...}` line / `data: {"error": ...}`), because the status is committed.
  A prompt that may not fit is held 240 s so its refusal stays a 400.
- **Agentic tasks stay warm** (`AGENTIC_KEEP_ALIVE = "2h"`): sent as `keep_alive` on agentic requests.
  A card holding a model kept warm on purpose is not an `idle_allocation` finding.
- **Unload is confirmed**: Unload, Switch and Delete used the `ollama` command, which is not on the
  service's PATH — it failed silently and the log said "unloaded". They now use `/api/generate` with
  `keep_alive: 0` and check `/api/ps`; a failed unload answers 502.

Measured on this box (2x RTX 3090, qwen3.8:27b Q6_K, 262k window, q8_0 KV):
- reading speed 860-1,100 tok/s up to ~100k tokens, 650-900 at 170k; batch size 512 vs 2048 makes no difference;
- `truncate: false` costs no reload; `shift: false` costs one (~45 s).

### Trial: the prompt cache across an unload (llama-server run directly, not adopted)
Ollama cannot keep the prompt cache across an unload (two PRs open, unreviewed). llama.cpp can:
`--slot-save-path` + `POST /slots/0?action=save|restore`. Measured with 106k tokens: save 2.6-2.8 s,
3.59 GiB, restore 3.1-3.6 s. **A state saved after a reply was generated restores "successfully" and is
then re-read in full** (this model keeps recurrent state; checkpoints are not saved). **A state saved at
the end of the prompt** (the same prompt again with `n_predict: 0`, then save) restores and the next turn
reads 20 tokens in 1.1 s. To run the bundled runner outside Ollama it needs
`GGML_BACKEND_PATH=<lib>/cuda_v13/libggml-cuda.so`, else it loads on the CPU without an error.

## The host GPU link (2026-10-05, after the host froze)

Under WSL2 every CUDA call and every nvidia-smi query crosses the GPU
paravirtualization bridge (guest dxgkrnl → vmbus → host dxgkrnl → the NVIDIA
driver). That host-side state degrades with host uptime
([microsoft/WSL#41701](https://github.com/microsoft/WSL/issues/41701)); on
2026-10-05 the Windows host froze after 4.5 h of the guest kernel saying so
(`misc dxg: ... wait_for_completion failed`, nvidia-smi late, then absent).
The gateway had made it worse: two nvidia-smi processes every 5 s with a 6 s
timeout, the late ones killed — 941 aborted calls in the worst hour, each one
an orphan packet on the host side.

- `gpupv.py`: ONE `nvidia-smi -l 5` stream and one `dmon` stream, read as they
  print; nothing is killed for being late (5 min of total silence restarts the
  process, as the event `gpu.sampler_restarted`). The kernel journal is followed
  for `misc dxg` lines and dxgkrnl WARNING traces. `pv_state()` turns dxg
  errors/min over 15 min, sample lateness and age, and WARNING count into a
  verdict with its numbers.
- Where it shows: health rules `gpu_pv_errors` / `gpu_pv_latency` /
  `gpu_pv_stale` / `gpu_pv_warning` (Overview attention panel, with the
  recommendation); the GPUs page tile "Host GPU link" and the section with the
  per-bucket chart; events `gpu.pv_degraded` / `gpu.pv_recovered`; the per-minute
  table `pv_samples` (`/_dash/gpu` → `pv_series`, `pv_summary`) so a driver or
  WSL update can be judged over 48 h of uptime; `/_dash/data` → `gpu_pv`.
- The reset: `contrib/windows/gpu-pv-reset.ps1`, registered by
  `contrib/windows/register-gpu-pv-reset.ps1` as the elevated on-demand task
  "agent-ci GPU-PV reset" (`wsl --shutdown`, `pnputil /restart-device` on every
  started NVIDIA GPU, restart the distro). agent-ci's watchdog starts it with
  `schtasks /run` when the health names a `gpu_pv_*` rule and nothing is running
  (it stops the loop at the task boundary first). A dry run logs every step
  without touching anything: create `%USERPROFILE%\gpu-pv-reset.dryrun`.
- Ollama headroom (`contrib/ollama-gpu-headroom.conf`): `OLLAMA_GPU_OVERHEAD`
  = 1 GiB per card, so no load plans into the last GiB where WDDM starts paging
  VRAM to system memory (the edge the upstream crash reports describe). Same
  models, same windows: the 27b at 262144 still places 66/66 layers on GPU.

Analysis and the update experiment: `~/agent-ci/docs/research/2026-10-05-gpu-pv-freeze.md`.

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

## GPU leases: the gateway arbitrates the cards (2026-10-19)

Ollama is not the only GPU user on this box: the voice lab (`~/voicelab`, PyTorch TTS
workers) loaded onto GPU 0 behind Ollama's back. Ollama's scheduler re-reads the driver's free
memory before each load and keeps `OLLAMA_GPU_OVERHEAD` back, so it sees another process only
once that process HAS allocated; it cannot know about a load that is about to happen, and it has
no reservation API. Two loads racing into one card at 92-95 % VRAM is the pattern that preceded
the 2026-10-05 host freeze. TTS engines cannot run inside Ollama (it serves GGUF LLMs only), so
"through Ollama" means: coordinated by the gateway. The design is the standard one for sharing a
device between independent servers on one host - a broker that grants **leases** (a reservation
with a heartbeat, as etcd/Consul sessions or a Kubernetes extended resource) through admission
control against a per-card budget. MIG and MPS memory limits, the hardware/driver answers, do not
exist on an RTX 3090 under WSL2. Code: `gpulease.py`; tests: `tests/test_gpulease.py`.

- **Lease API** (writes need `X-Gateway-Token` = `lan-token.txt` and loopback, unless
  `GPU_LEASE_ALLOW_LAN=1`):
  - `POST /api/gpu/lease {client, gpu, mb, ttl_s=60, purpose, wait_s=30, resident=false}` blocks up
    to `wait_s` and answers the lease (`state: "loading"`, `renew_every_s`) or 503 with `reason`
    (`no_room`, `load_in_progress`, `gpu_state_unknown`) and the card's numbers.
  - `POST /api/gpu/lease/<id>/renew {used_mb, loaded}`: extends by `ttl_s`; `loaded: true` confirms
    the load. The answer carries `revoke_requested` (see below). 404 = the lease is gone (expired, or
    the gateway restarted: leases live in memory) - acquire again with `resident: true` for memory that
    is already loaded.
  - `POST /api/gpu/lease/<id>/release` or `DELETE /api/gpu/lease/<id>`.
  - `GET /api/gpu/status` (loopback or token, read-only): the streamed nvidia-smi sample, Ollama's
    loaded models, the leases, the per-card budget and the GPU-PV verdict. **Programs read this
    instead of running nvidia-smi** (each call is 5 dxg kernel lines; see the host GPU link section).
- **One load at a time across both cards** (the load gate). A granted lease holds it until the client
  confirms `loaded` (at most `LOAD_TIMEOUT_S` = 180 s); an Ollama load (smart path, embedding/completion
  passthrough, the Switch action) holds it until the journal's `llama-server started` line, the first
  byte, or the end of the request. Ollama loads of models already resident do not touch it.
- **Budget per card** = `GPU_LEASE_CAP_FRAC` (0.90) x total - used - outstanding, where outstanding is
  what leases reserved and have not allocated yet (`mb - used_mb` the client reports). A lease is
  granted only inside it: the 10 % headroom is hard.
- **Making room**: when a lease does not fit, the gateway unloads idle Ollama models (never one that is
  generating or queued; not-kept-warm first) through Ollama's API, waits for a fresh nvidia-smi sample,
  and checks again on every pass until `wait_s`.
- **Ollama beside leases**: with no lease anywhere nothing changes for Ollama. While leases exist, a load
  is checked against the budget with its size from the last placement in the journal (weights + KV +
  compute per card, at its pinned window; file size + 25 % + 1 GiB if never seen). If it does not fit:
  idle Ollama models are unloaded, the held leases on the short card get `revoke_requested` (the client
  unloads when idle), and after `GPU_LEASE_OLLAMA_WAIT_S` (240 s) the request gets 503 `gpu_leased`
  (OpenAI error code `gpu_leased`; status `refused`, flag `gpu_leased` on its record).
- **Where it shows**: GPUs page "GPU leases" (plannable MB per card, the load gate, active leases with
  holder / reserved / holds / since / expires, and 24 h history); `/_dash/data` -> `gpu_leases`;
  `/_dash/leases?range=` (live + history); `telemetry.db` table `gpu_leases`; events `gpu.lease_*`,
  `gpu.ollama_load_held`, `gpu.ollama_load_refused`.
- **Limits**: Ollama does not say which card a single-GPU runner is on (its runner's CUDA0 is whichever
  card it picked), so a single-card model's size is assumed to land on the card with the most free
  memory. A reload because `num_ctx` changed is not seen as a load. Programs that bypass the gateway are
  not arbitrated: every GPU program on this host must lease.
