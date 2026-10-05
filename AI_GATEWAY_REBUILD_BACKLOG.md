# AI Gateway Rebuild Backlog

## Objective

Rebuild the AI Gateway UI and telemetry model so it behaves like a serious infrastructure and AI inference operations console rather than a collection of independent dashboard pages.

The target experience should emphasize:

- operational state
- actionable telemetry
- routing transparency
- GPU efficiency
- request tracing
- model workload visibility
- consistent information architecture
- deterministic anomaly detection
- professional, restrained visual design

Do not fabricate metrics to complete the UI. If a metric is not currently available, implement the telemetry source/API first or display it as unavailable.

Every displayed metric must help answer an operational question.

---

## Execution status — 2026-09-27

All seven waves were executed on 2026-09-27 in the adjusted order (0, 1, 2, 3, 4, 5, 6, 7),
each with tests, an idle-gap restart of the gateway, a rendered check and a commit in
`~/ollama-gateway` (`7c162a6..` baseline, then one commit per wave) plus two commits in
`agent-ci` (correlation headers, escalation ledger on the task page). Every item below
carries a **Status** line. Two items are marked UNAVAILABLE / PARTIAL because the host
cannot measure them (GW-GPU-011 process mapping under WSL2, GW-GPU-012 KV-cache usage).

Definition of Done, checked against the pages:

- System: health badge with the rule that fired; attention panel with numbers and links.
- Requests: in-flight rows with phase, GPU, queue wait; history with route reason, per-phase
  timings and a record drawer; cancel from the page.
- Models: state, placement per GPU, traffic share, tok/s, GPU-seconds per request, detail drawer.
- GPUs: state per card, models on it, VRAM, saturation and throttle from samples, idle
  allocation, tokens per GPU-second and per Wh.
- agent-ci: the live run's compute strip, stage models, GPUs, queue and generation time per
  stage, escalation ledger; request → task → run through `/_dash/trace`.
- Troubleshooting: a request opens its record, its events and its log lines by one id.

Known limits: TTFT of a non-streaming reply equals its upstream time (stated in the UI);
GPU attribution charges a split model to both cards; agent-ci runs before 2026-09-27
carry no correlation headers and therefore no trace.

---

## Reality check — 2026-09-27

Assessment of this backlog against the running gateway (`~/ollama-gateway/gateway.py`,
dashboard served from `dashboard.html`) and the hardware (2× RTX 3090 under WSL2, Ollama
on 127.0.0.1:11435). Items below adjust the backlog; they do not replace it.

### Already built — keep, and fold into the shared components of Wave 1

| Existing feature | Backlog items it already covers |
|---|---|
| In-flight rows carry phase (`queued` as "waiting for slot", `connecting`, `running`), elapsed, stall, TTFT (`ttfb_ms`), live tokens/sec, output so far, cap | GW-ACT-003, 006, 008 (partly), 010 |
| Completed rows carry requested vs served model, tokens in/out, ctx, done reason, capped kind, empty / bad-JSON flags, source, user agent, client IP, total ms | GW-ACT-009, 012 (partly), 014 (data exists, column is combined) |
| Generation mutex (`Semaphore(1)`): queue depth = requests waiting on it | GW-OV-004 queue, GW-ACT-005 depth |
| Capability routing with an explicit `why` on the row, fallback chain, override | GW-ACT-013 (values: explicit, capability, fallback, override) |
| Watchdog aborts with a reason (no first byte, stalled, exceeded max) | GW-ACT-020 partly |
| Reliability by model: empty replies, reasoning that ate the budget, capped, bad JSON, usable % | not in backlog — add as GW-OV-012 |
| Usage & cost card (2026-09-27): cost and tokens per month side by side, delta vs previous month, $/Mtok, output share, $/req, month-end projection, per-day bars, by-month table | not in backlog — add as GW-OV-011; already implements GW-INT-008 for months |
| Action policy: tool-call vetoes before execution, per task, with reasons | not in backlog — surfaces on Overview and agent-ci page |
| GPU sampler: memory, utilization, temperature, power, 1 h history with hover | GW-GPU-002 partly, GW-GPU-016 partly |
| Logs page with text filter and follow; agent-ci page (the operator's primary view) with transcript, stepper, gates, tokens; Chat page; LAN/phone layout | GW-LOG-005; GW-ACI-001 partly |

### Verified available on this box

- `nvidia-smi --query-gpu` returns clocks (sm, memory), fan %, power limit, throttle reasons
  (`clocks_event_reasons.*`), PCIe generation and width. GW-GPU-003..007 need only a
  wider query. `nvidia-smi dmon -s t` gives PCIe RX/TX MB/s.
- Ollama `/api/ps` returns per-model VRAM size and context length; expiry gives "until".

### Not measurable here — display as unavailable (GR-001), do not build heuristics

- **Model → GPU placement — derivable, not from the API** (GW-MOD-002, GW-GPU-008,
  GW-GPU-010, GW-GPU-025, GW-ACI-003): Ollama's API does not report which GPU holds which
  layers, and the 27b is split across both cards. Verified 2026-09-27: the Ollama service
  journal records, at every load, `load_tensors: CUDA<n> model buffer size = … MiB` and
  `llama_kv_cache: CUDA<n> KV buffer size = … MiB` per device. GW-TEL-003 should tail the
  journal for these lines and store a load event `{model, gpu, model_mib, kv_mib}`; the
  mapping is then a measured fact, not a heuristic. Until that lands, show VRAM per model
  and per GPU separately and mark the join unavailable.
- **Process / PID mapping** (GW-GPU-011): under WSL2 `nvidia-smi --query-compute-apps`
  returns `[Not Found]` process names and `[N/A]` memory.
- **KV cache usage** (GW-GPU-012): not exposed by Ollama.

### The missing prerequisite — persisted telemetry

Everything time-ranged needs history that survives a restart. Today: 60 recent rows,
80 passthrough rows, 1 h of GPU samples, all in memory; usage.json keeps only totals,
months and (from the next restart) days. Blocked without a store: GW-UI-004, GW-OV-005,
GW-OV-007..010, GW-ACT-001..002, GW-ACT-018..019, GW-GPU-018, GW-INT-*. This is Wave 0
(section 0 below).

### Two engineering realities

1. The dashboard is one 136 KB HTML string embedded in `gateway.py` with hand-written
   JavaScript and no build step. A rebuild of this size must first split into served
   static files while keeping the edit-without-restart behaviour (`dashboard.html`
   override, commit e740b11). See GR-008.
2. The gateway is the front door for every generation: a restart kills whatever the
   pipeline is building. Backend telemetry changes must be batched per wave and applied
   when idle. See GR-009.

---

# 0. Telemetry Substrate (added 2026-09-27)

## GW-TEL-001 — Persist a request record
**Priority:** P0
**Status:** DONE 2026-09-27 — `telemetry.py` Store.requests + `record()`; queue/TTFT/generation measured from the in-flight tracker; route reason on every row; `/_dash/requests`, `/_dash/request`, `/_dash/stats`.

One row per completed or aborted request, appended to a local store (JSONL or SQLite
beside `usage.json`; rotate by size), with:

```text
ts_start, ts_end, id, source, client, path
requested_model, served_model, route_reason, fallback
queue_ms, ttft_ms, generation_ms, total_ms
input_tokens, output_tokens, ctx, cap, done_reason, capped_kind, flags
status, error, aborted_reason
task_id, run_id, project   (from agent-ci headers when present)
```

### Acceptance criteria
- Every field is measured, never estimated; unknown = null.
- The in-memory recent buffer becomes a view over the store.
- Percentiles (P50/P95/P99), TTFT, queue wait and trends are computed from it for any
  range in GW-UI-004.
- usage.json totals, months and days are reconcilable with the store.

---

## GW-TEL-002 — Persist GPU samples
**Priority:** P0
**Status:** DONE 2026-09-27 — sampler writes every 5 s sample to `gpu_samples` (clocks, fan, power limit, throttle mask, PCIe gen/width, RX/TX via dmon); 8-day retention, bucketed by `/_dash/gpu?range=`; per-GPU active ratio, idle-allocation ratio, VRAM-hours, Wh in `summary`.

Keep the 5 s sampler; write samples to a ring store covering 7 days at decreasing
resolution (5 s for 1 h, 1 min for 24 h, 5 min for 7 d). Extend the sample with clocks,
fan, power limit, throttle reasons, PCIe RX/TX (all verified available).

---

## GW-TEL-003 — Event log
**Priority:** P0
**Status:** DONE 2026-09-27 — `emit_event()` + `events` table; captured: gateway.started, model.switched/unloaded/deleted/pull/load_failed/placed, routing.override(+cleared), route.capability/fallback/attempt_failed, request.failed/aborted/capped_context, policy.veto, usage.reset. Journal follower stores per-GPU model/KV buffers per load (`placements`).

Implements GW-EVT-001 (data model) and captures what the gateway already knows today:
startup, restart, model load/unload/switch, override set/cleared, fallback, cap hit,
watchdog abort, policy veto, backend unavailable/recovered, usage reset. Persisted, with
`correlation_id` = request id where applicable. Also tail the Ollama service journal for
the per-device `model buffer size` / `KV buffer size` lines and record a model-placement
event per load (the only source of model → GPU mapping on this host). GPU-derived
events (throttle, thermal, idle allocation) join in Wave 4.

---

## GW-TEL-004 — Correlation headers from agent-ci
**Priority:** P0
**Status:** DONE 2026-09-27 — `agent_ci/correlation.py`; supervisor names run/task/project at run start, builder (OpenHands `extra_headers`) and every judge role (schema → stage) send X-AgentCI-* headers; gateway stores and filters by them.

agent-ci sends `X-AgentCI-Run`, `X-AgentCI-Task`, `X-AgentCI-Stage`, `X-AgentCI-Project`
on every gateway call (builder, reviewer, architect, test audit). The gateway stores them
on the request record. This is what makes GW-ACI-002..010 a query instead of a guess.

---

## GW-TEL-005 — Split the page into static assets
**Priority:** P0
**Status:** DONE 2026-09-27 — `ui/index.html`, `ui/app.css`, `ui/app.js` served from disk with no-cache; the embedded constant, the dashboard.html override and `--dump-ui` are gone.

Serve `/static/*` from a directory beside `gateway.py` (HTML, one CSS, JS modules per
page and per shared component). Keep the per-request read so edits need no restart.
Keep a compiled-in fallback only if the directory is missing.

---

# 1. Product Information Architecture

## GW-UI-001 — Define global page hierarchy
**Priority:** P0
**Status:** DONE 2026-09-27 — sidebar groups Operations / Workloads / Platform; labels non-italic; pages unchanged.

Standardize navigation and page purpose.

### Navigation groups

#### Operations
- Overview
- Activity
- GPUs

#### Workloads
- agent-ci
- Chat

#### Platform
- Models
- Logs
- Settings

### Acceptance criteria
- Sidebar uses explicit section grouping.
- Existing pages are preserved unless intentionally merged.
- Each page has one clear operational purpose.
- Navigation labels use non-italic typography.

---

## GW-UI-002 — Create global status header
**Priority:** P0
**Status:** DONE 2026-09-27 — `renderHeader()` on every page: health badge (click → Overview attention list), active, queued, loaded models, per-GPU state+util badges, req/min, tok/s, requests since start, time; refreshed by the 3 s tick.

Create a shared header displayed across operational pages.

### Show
- gateway health
- active requests
- queue depth
- loaded model count
- GPU state
- aggregate throughput
- total request count
- current time

### Acceptance criteria
- Same component is reused across pages.
- Status values update without page reload.
- Health state links to the cause when degraded.

---

## GW-UI-003 — Create shared telemetry components
**Priority:** P0
**Status:** DONE 2026-09-27 — `ui/components.js`: kpi, badge/sevBadge, metricRows, attention, emptyState, bars (+tooltip), seriesCols, table, rangeSelector, object links, request drawer. Overview rebuilt on them; Activity/GPU pages migrate in their waves.

Create reusable components for:

- KPI metric
- status badge
- metric row
- compact health summary
- telemetry chart
- anomaly banner
- model badge
- GPU badge
- data table
- empty state
- time-range selector

### Acceptance criteria
- Pages do not implement duplicate visual components independently.
- Numeric telemetry uses tabular or monospace digits.
- Units are visually distinct from values.

---

## GW-UI-004 — Add global time-range selector
**Priority:** P0
**Status:** DONE 2026-09-27 — Live · 15m · 1h · 6h · 24h · 7d in the topbar, persisted in localStorage; `/_dash/stats?range=` (server-cached 5 s) scopes every stat, chart and table; live = 15 min window refreshed each tick.

Supported ranges:

- Live
- 15m
- 1h
- 6h
- 24h
- 7d

### Acceptance criteria
- Selection persists while navigating compatible pages.
- Historical charts query the selected period.
- Live mode updates continuously.

---

## GW-UI-005 — Standardize system states
**Priority:** P0
**Status:** DONE 2026-09-27 — `health.STATES` + `STATE_CLASS` in components.js: one vocabulary, one colour per state; GPU state derived by rule (`health.gpu_state`).

Use a consistent state vocabulary.

### Core states
- healthy
- degraded
- critical
- active
- idle
- allocated
- queued
- saturated
- throttled
- offline
- unavailable

### Acceptance criteria
- No page invents local aliases for equivalent states.
- State colors follow the global semantic color system.

---

## GW-UI-006 — Normalize typography and spacing
**Priority:** P0
**Status:** DONE 2026-09-27 — non-italic nav; KPI tiles use VALUE unit / label / context with tabular digits; metric rows for dense lists; section headings unchanged.

Standardize:

- page titles
- section headings
- metric values
- supporting labels
- card padding
- row density
- border radius
- separators
- chart spacing

### Acceptance criteria
- Remove italic navigation labels.
- Reduce decorative visual hierarchy.
- Increase usable information density.

---

## GW-UI-007 — Define semantic color system
**Priority:** P0
**Status:** DONE 2026-09-27 — orange = accent/selected only (override chip no longer amber); green ok, amber warning/elevated, red failure/critical, blue informational (running).

### Suggested behavior
- orange: selected / product accent
- green: healthy / successful
- amber: warning / elevated
- red: critical / failure
- blue or neutral: informational

### Acceptance criteria
- Orange is not used as a generic warning color.
- Red is reserved for actual failure/critical conditions.
- Dark-mode contrast remains accessible.

---

## GW-UI-008 — Create common object navigation
**Priority:** P0
**Status:** DONE 2026-09-27 — linkModel → `#/models?m=` (row highlighted), linkGpu → `#/gpus?g=`, linkTask → `#/agentci?task=` (opens the task), linkRequest → detail drawer, linkEvents → `#/logs?…`; hash router now carries a query.

Make system entities first-class objects.

### Objects
- model
- GPU
- request
- workload
- pipeline
- event

### Acceptance criteria
- Clicking the same object type from different pages resolves to a consistent detail view or filtered view.
- Object names are visually identifiable as interactive.

---

# 2. Overview Page

## Page purpose

Answer:

> Is the gateway healthy, and is there anything I need to investigate?

---

## GW-OV-001 — Replace vanity KPIs with operational summary
**Priority:** P1
**Status:** DONE 2026-09-27 — KPI row: Health, Requests, Queue, Models, GPU capacity, Throughput, Latency, Errors — all from the range stats or live state.

Show:

- health
- requests
- queue
- models
- GPU capacity
- throughput
- latency
- errors

---

## GW-OV-002 — Add system health summary
**Priority:** P1
**Status:** DONE 2026-09-27 — `health.health()`: healthy/degraded/critical from explicit rules with the numbers that fired; each reason links to its page.

### States
- Healthy
- Degraded
- Critical

### Requirements
- State must include explicit reasons.
- Clicking the reason should open the relevant subsystem or filtered view.

---

## GW-OV-003 — Add compute capacity summary
**Priority:** P1
**Status:** DONE 2026-09-27 — Compute section: GPUs total/active/idle/allocated-idle/throttled, VRAM allocated/total, avg utilization, power draw; a card per GPU with the models placed on it (journal-derived).

Show:

- total GPUs
- active GPUs
- idle GPUs
- allocated-idle GPUs
- VRAM allocated / total
- overall GPU utilization
- total power draw

---

## GW-OV-004 — Add request health summary
**Priority:** P1
**Status:** DONE 2026-09-27 — Requests section: active, queued, completed, failed, aborted, client-dropped, fallback, capped, empty, passthrough, tokens in/out.

Show:

- active
- queued
- completed
- failed
- fallback
- capped
- passthrough

---

## GW-OV-005 — Add latency summary
**Priority:** P1
**Status:** DONE 2026-09-27 — Latency section: total p50/p95/p99/max, TTFT p50/p95, generation p50/p95, queue wait p50/p95/max, sample count. TTFT is measured from the upstream call; for a non-streaming reply it equals the upstream time by construction.

Show:

- P50
- P95
- P99
- TTFT
- generation latency

---

## GW-OV-006 — Add model workload summary
**Priority:** P1
**Status:** DONE 2026-09-27 — Model workload table: state, GPU placement (MiB per GPU), share, requests, active, queued, tok/s, TTFT p50, p50, p95, fallback, failed.

Per model show:

- model name
- GPU mapping
- request share
- active requests
- queue
- throughput
- latency

---

## GW-OV-007 — Add alerts / attention panel
**Priority:** P1
**Status:** DONE 2026-09-27 — Attention panel from `health.reasons`: queue, idle VRAM allocation, thermal, throttle faults, fallback spike, backend unavailable, repeated failures, capped turns, empty replies. GPU OOM is not observable here (Ollama logs it; add when GW-TEL-003 parses it).

Surface only actionable conditions.

### Initial conditions
- excessive queue
- idle VRAM allocation
- GPU OOM
- thermal issue
- throttling
- fallback spike
- backend unavailable
- repeated request failures

---

## GW-OV-008 — Add recent events
**Priority:** P1
**Status:** DONE 2026-09-27 — Recent events (last 10) with severity badges and entity links; full timeline on Logs.

Examples:

- model loaded
- model unloaded
- gateway restarted
- fallback triggered
- routing policy changed
- GPU OOM
- GPU throttle
- backend unavailable
- agent-ci pipeline event

---

## GW-OV-009 — Add traffic trend
**Priority:** P1
**Status:** DONE 2026-09-27 — Traffic: requests / input tokens / output tokens per bucket as three small multiples on the same axis (no dual axis); tooltip carries every figure of the bucket.

Charts:

- requests/minute
- input tokens/minute
- output tokens/minute

Respect global time selector.

---

## GW-OV-010 — Add routing effectiveness
**Priority:** P1
**Status:** DONE 2026-09-27 — Routing section: explicit / alias / override / capability / complexity / fallback shares, capped %, passthrough count, plus the failover chain and the action-policy line.

Show:

- smart routed %
- direct %
- fallback %
- capped %
- passthrough %

---

## GW-OV-011 — Usage & cost (existing card — keep)
**Priority:** P1
**Status:** DONE 2026-09-27 — kept as the usage card + by-month table on Overview (Settings reuses the table).

Built 2026-09-27. Rebase onto the shared KPI, chart and table components of GW-UI-003
without losing behaviour:

- cost and tokens of the same period side by side; arrows walk months and end on all time
- delta vs the previous month: per-day rate first (spans differ), then totals and tokens
- $/Mtok, output share, $/request, tokens/request, month-end projection
- per-day bars inside a month, per-month bars on all time; tooltip carries cost AND tokens
- "By month" table with days counted, $/day and $/Mtok

Keep the "cloud-equivalent" label: the dollar figure is a reference price, not a bill
(GR-001). When GW-TEL-001 lands, derive days and months from the store and add a
per-model split per day.

---

## GW-OV-012 — Reliability by model (existing — keep)
**Priority:** P1
**Status:** DONE 2026-09-27 — kept; still scoped by the usage-card period selector (moves to the range in Wave 2 when the counters come from the store).

Empty replies, reasoning that ate the output budget, capped, bad JSON, usable %. Scoped
by the same period selector as GW-OV-011. Feed its counters from GW-TEL-001 so it
respects GW-UI-004.

---

# 3. Activity Page

## Page purpose

Answer:

> What is happening to requests right now?

---

## GW-ACT-001 — Consolidate top metrics
**Priority:** P1
**Status:** DONE 2026-09-27 — six KPI groups from the range stats: Traffic, Routing (direct / capability / smart / fallback / capped), Latency, TTFT, Concurrency, Failures; Queue and Throughput metric rows below.

Replace disconnected KPI cards with four operational groups:

### Traffic
- total requests
- requests/sec or requests/min

### Routing
- smart-routed %
- passthrough
- fallback
- capped

### Latency
- P50
- P95
- P99
- TTFT

### Concurrency
- active
- queued
- running

---

## GW-ACT-002 — Add latency percentiles
**Priority:** P1
**Status:** DONE 2026-09-27 — P50/P95/P99/max total latency from the request store (`/_dash/stats`).

Add:

- P50
- P95
- P99

Do not rely on average latency alone.

---

## GW-ACT-003 — Add TTFT
**Priority:** P1
**Status:** DONE 2026-09-27 — TTFT p50/p95 from the store; per in-flight row as `ttfb_ms`. Measured from the upstream call; a non-streaming reply arrives whole, so its TTFT equals its upstream time (stated in the UI).

Show:

- current / recent TTFT
- P50 TTFT
- P95 TTFT

---

## GW-ACT-004 — Add token throughput
**Priority:** P1
**Status:** DONE 2026-09-27 — output tokens/s over measured generation seconds; input tokens/s (prefill) over TTFT of streamed replies only (`tokens.in_per_s`, unavailable until streamed rows exist); tokens in/out per minute.

Show:

- input tokens/sec
- output tokens/sec
- generated tokens/sec

---

## GW-ACT-005 — Add queue telemetry
**Priority:** P1
**Status:** DONE 2026-09-27 — queue depth now (rows in phase queued), wait avg/p95/max/count from `queue_ms`.

Show:

- current queue depth
- average wait
- P95 wait
- max wait

---

## GW-ACT-006 — Add request execution phase
**Priority:** P1
**Status:** DONE 2026-09-27 — `phase_ui`: queued → connecting → prefill → decoding, plus cancelled / aborted. 'completing' and 'done' last microseconds and are not shown; 'failed' is the row's terminal status.

Supported phases:

- queued
- connecting
- prefill
- decoding
- completing
- done
- cancelled
- failed

---

## GW-ACT-007 — Show GPU assignment
**Priority:** P1
**Status:** DONE 2026-09-27 — in-flight rows show the GPU(s) holding the served model, from the recorded placement; unknown when the model was loaded before the follower existed.

Each in-flight request should show its assigned GPU when known.

---

## GW-ACT-008 — Show queue wait
**Priority:** P1
**Status:** DONE 2026-09-27 — current wait on queued rows; total pre-execution wait (`queue_ms`) on every record.

Display:

- current wait
- total pre-execution wait

---

## GW-ACT-009 — Show prompt/context metrics
**Priority:** P1
**Status:** DONE 2026-09-27 — prompt tokens (estimate), generated so far, context occupancy vs the pinned/derived window (`ctx`) per in-flight row.

Show:

- prompt tokens
- generated tokens
- current context occupancy
- context maximum

---

## GW-ACT-010 — Show live generation speed
**Priority:** P1
**Status:** DONE 2026-09-27 — live tok/s on decoding rows (unchanged).

Display tokens/sec for decoding requests.

---

## GW-ACT-011 — Improve cancellation action
**Priority:** P1
**Status:** DONE 2026-09-27 — `cancel` action: confirms, shuts the upstream socket down so a blocked read returns, the client gets an ended response, the record is `cancelled` (never a fallback), and `request.cancelled` is an event. The old clear-tracker button is gone.

### Acceptance criteria
- explicit cancel control
- confirmation or safe undo behavior
- request status visibly changes
- cancellation result is logged as an event

---

## GW-ACT-012 — Add request drill-down
**Priority:** P1
**Status:** DONE 2026-09-27 — request drawer (`openRequest`) from any row: id, source/client/UA, requested → served, route reason, GPU, queue/TTFT/generation/total, tokens, context, stop reason, reply shape, vetoes, agent-ci run/task/stage, link to its events.

Request detail should contain:

- request ID
- source/client
- requested model
- served model
- route reason
- GPU
- queue time
- TTFT
- generation time
- total duration
- input tokens
- output tokens
- context usage
- status
- error if any

---

## GW-ACT-013 — Add routing reason
**Priority:** P1
**Status:** DONE 2026-09-27 — route reason column: explicit, alias, override, capability, complexity, fallback.

Example values:

- explicit
- direct
- capability
- context requirement
- load balancing
- GPU availability
- cost preference
- fallback
- safety/policy rule
- router score

---

## GW-ACT-014 — Separate requested and served model columns
**Priority:** P1
**Status:** DONE 2026-09-27 — Requested and Served are separate columns.

Do not rely only on a combined `requested → served` column.

---

## GW-ACT-015 — Add request phase timings
**Priority:** P1
**Status:** DONE 2026-09-27 — Queue, TTFT, Gen, Total columns (prefill is TTFT on streamed rows; no separate prefill signal exists from Ollama).

Show:

- queue
- prefill
- TTFT
- generation
- total

---

## GW-ACT-016 — Add throughput column
**Priority:** P1
**Status:** DONE 2026-09-27 — tok/s column = output tokens / generation seconds.

Show output token generation rate where applicable.

---

## GW-ACT-017 — Add GPU column
**Priority:** P1
**Status:** DONE 2026-09-27 — GPU column from the placement of the served model.

Identify which GPU served the request.

---

## GW-ACT-018 — Add routing-history filters
**Priority:** P1
**Status:** DONE 2026-09-27 — filters: model, source, status, route, GPU (client-side over placements), latency floor, request type (generations / passthrough); all scoped by the global range; load-more pagination.

Filters:

- model
- source
- status
- route reason
- GPU
- latency range
- request type

---

## GW-ACT-019 — Add search
**Priority:** P1
**Status:** DONE 2026-09-27 — search over request id, source, client, requested/served model, task and run id.

Search by:

- request ID
- source/client
- requested model
- served model

---

## GW-ACT-020 — Add routing anomaly indication
**Priority:** P1
**Status:** DONE 2026-09-27 — anomaly chips per row (failed/aborted/cancelled, fallback, capability reroute, capped, long queue wait, slow = 2× the range p95, empty reply, bad JSON, vetoes) with a left rule; 'anomalies only' toggle.

Highlight:

- unexpected fallback
- excessive queue wait
- cap hit
- failed route
- backend retry
- abnormal latency

---

# 4. GPU Page

## Page purpose

Answer:

> How is compute being used, and is it being used efficiently?

---

## GW-GPU-001 — Add calculated GPU state
**Priority:** P1
**Status:** DONE 2026-09-27 — `health.gpu_state()`: offline / throttled / saturated / active / allocated (sustained, from the 15-min idle-allocation ratio) / idle; shown as a badge on every GPU reference.

States:

- Active
- Idle
- Allocated / Idle
- Saturated
- Throttled
- Offline

State must be derived from telemetry, not manually assigned.

---

## GW-GPU-002 — Show VRAM used / total
**Priority:** P1
**Status:** DONE 2026-09-27 — used / total GiB with percentage on cards, tiles and the VRAM track.

Example:

`18.1 / 24 GB`

Also show percentage.

---

## GW-GPU-003 — Add power limit context
**Priority:** P1
**Status:** DONE 2026-09-27 — draw / limit W on cards, the power track has the limit as a threshold line.

Example:

`203 / 350 W`

---

## GW-GPU-004 — Add clock telemetry
**Priority:** P1
**Status:** DONE 2026-09-27 — core and memory clock (MHz) from nvidia-smi on every sample.

Show:

- core clock
- memory clock

---

## GW-GPU-005 — Add fan telemetry
**Priority:** P1
**Status:** DONE 2026-09-27 — fan % from nvidia-smi; rendered 'unavailable' when it reports N/A.

Show fan percentage and/or RPM if available.

If unavailable, display unavailable rather than inventing values.

---

## GW-GPU-006 — Add throttle reason
**Priority:** P1
**Status:** DONE 2026-09-27 — throttle reasons decoded from `clocks_event_reasons.active` (idle, app_clocks, power_cap, hw_slowdown, sync_boost, sw_thermal, hw_thermal, power_brake, display_clocks); power_cap is treated as the normal boost limiter, the four fault reasons drive the throttled state.

Expose supported throttle reasons such as:

- thermal
- power
- utilization
- idle
- reliability
- unknown

---

## GW-GPU-007 — Add PCIe telemetry
**Priority:** P1
**Status:** DONE 2026-09-27 — PCIe gen × width and RX/TX MB/s (dmon) per sample.

**Availability (2026-09-27):** gen and width from `--query-gpu`; RX/TX from `nvidia-smi dmon -s t` (MB/s). Both verified.

Show when available:

- link width
- generation
- RX
- TX

---

## GW-GPU-008 — Show models loaded per GPU
**Priority:** P1
**Status:** DONE 2026-09-27 — models placed on each GPU from the journal-derived placement: weights and KV cache MiB, loaded state, requests, share, tok/s over the range.

**Availability (2026-09-27):** not in the Ollama API, but the service journal logs per-device model and KV buffer sizes at load (see Reality check). Depends on GW-TEL-003 capturing those load events.

Display:

- model
- VRAM allocation
- status
- current requests

---

## GW-GPU-009 — Show active requests per GPU
**Priority:** P1
**Status:** DONE 2026-09-27 — active and queued requests per GPU (in-flight rows joined to placements).

Show:

- active
- queued

---

## GW-GPU-010 — Show token throughput per GPU
**Priority:** P1
**Status:** DONE 2026-09-27 — output tok/s per GPU over the range = output tokens of the models placed there ÷ their generation seconds.

Aggregate model/request throughput to the GPU level.

---

## GW-GPU-011 — Add process/workload mapping
**Priority:** P1
**Status:** UNAVAILABLE on this host (WSL2 hides process names and per-process memory from nvidia-smi); shown as such on the page.

**Availability (2026-09-27):** WSL2 hides process names and per-process memory from nvidia-smi. Display "unavailable under WSL2"; the only workload on these GPUs is the Ollama server.

Show:

- process/PID
- service
- model
- VRAM
- GPU utilization if available

---

## GW-GPU-012 — Add KV cache usage
**Priority:** P1
**Status:** PARTIAL 2026-09-27 — KV cache *allocation* per model per GPU is shown (from the journal at load); KV *usage* is not exposed by Ollama and is marked unavailable.

**Availability (2026-09-27):** not exposed by Ollama — unavailable.

Only if exposed reliably by the inference backend.

Otherwise display as unsupported/unavailable.

---

## GW-GPU-013 — Add context utilization
**Priority:** P1
**Status:** DONE 2026-09-27 — context in use per GPU: prompt + generated tokens of the requests running on it vs their windows.

Show aggregate active context occupancy where available.

---

## GW-GPU-014 — Separate chart scales
**Priority:** P1
**Status:** DONE 2026-09-27 — four tracks per GPU, each on its own scale (compute %, VRAM GiB, temperature °C, power W); the old 0–100 composite canvas is gone.

Do not plot temperature, memory and compute utilization on the same semantic 0–100 scale.

---

## GW-GPU-015 — Create synchronized telemetry tracks
**Priority:** P1
**Status:** DONE 2026-09-27 — the four tracks share one time axis per GPU (`tracks()` in components.js).

Per GPU:

1. compute utilization %
2. VRAM utilization %
3. temperature °C
4. power W

Share the same time axis.

---

## GW-GPU-016 — Add unified hover tooltip
**Priority:** P1
**Status:** DONE 2026-09-27 — one hover per GPU: a crosshair in every track and a tooltip with all four values at that time.

Hovering at one timestamp should show all GPU metrics for that time.

---

## GW-GPU-017 — Add threshold lines
**Priority:** P1
**Status:** DONE 2026-09-27 — threshold lines: compute 95% (saturated), VRAM 90%, temperature 80/88 °C, power limit.

Support thresholds for:

- temperature
- VRAM pressure
- power
- saturation

---

## GW-GPU-018 — Respect global time range
**Priority:** P1
**Status:** DONE 2026-09-27 — `/_dash/gpu?range=` buckets the stored samples (5 s raw, averaged per range step; VRAM and temperature take the bucket max).

GPU historical charts must use the global selector.

---

# 5. GPU Efficiency and Anomalies

## GW-GPU-019 — Detect idle VRAM allocation
**Priority:** P2
**Status:** DONE 2026-09-27 — insight rule over the range: idle allocation ≥ 50% of samples (held > 30% VRAM at < 5% compute); the live 15-min version drives the health badge at ≥ 90%.

Initial rule example:

```text
VRAM utilization > 30%
AND GPU compute utilization < 5%
FOR >= 15 minutes
```

Emit deterministic anomaly:

`Idle allocation detected`

---

## GW-GPU-020 — Detect sustained saturation
**Priority:** P2
**Status:** DONE 2026-09-27 — sustained saturation: ≥ 20% of samples at ≥ 95% compute.

Initial rule:

```text
GPU utilization > 95%
FOR configurable duration
```

---

## GW-GPU-021 — Detect thermal risk
**Priority:** P2
**Status:** DONE 2026-09-27 — thermal: ≥ 10% of samples at ≥ 80 °C, or any sample ≥ 88 °C (critical); throttle events with a thermal/slowdown/power-brake reason.

Detect:

- sustained elevated temperature
- critical temperature
- thermal throttling

---

## GW-GPU-022 — Detect inefficient power state
**Priority:** P2
**Status:** DONE 2026-09-27 — power without work: ≥ 10% of samples at ≥ 60% of the power limit with compute < 5%.

Detect high power draw while compute remains idle.

---

## GW-GPU-023 — Calculate GPU active-time ratio
**Priority:** P2
**Status:** DONE 2026-09-27 — active-time ratio per GPU over the range (efficiency table).

Metric:

```text
active compute time / allocation time
```

---

## GW-GPU-024 — Calculate VRAM-hours
**Priority:** P2
**Status:** DONE 2026-09-27 — VRAM-hours (GiB·h) per GPU over the range.

Use to compare resource retention between workloads/models.

---

## GW-GPU-025 — Calculate GPU-seconds per request
**Priority:** P2
**Status:** DONE 2026-09-27 — GPU-seconds per request per GPU (generation seconds attributed through placement ÷ completed requests); per model `gen_s_per_req` in the range stats.

**Availability (2026-09-27):** per-GPU attribution needs the placement from GW-TEL-003 load events (a split model charges both cards). Until then, compute "generation-seconds per request" from the request record and box-level GPU-seconds only.

Associate compute consumption with:

- request
- model
- workload

---

## GW-GPU-026 — Add deterministic insights panel
**Priority:** P2
**Status:** DONE 2026-09-27 — insights panel on the GPU page: every finding names the rule, the GPU and the ratios that fired it; nothing is generated from prose.

Do not generate vague AI-written recommendations.

Insights must be based on explicit telemetry rules.

Example:

> Idle allocation detected — GPU 1 retained 10.2 GB VRAM while compute remained below 5% for 22 minutes.

---

# 6. Models Page

## Page purpose

Models should be first-class operational objects.

---

## GW-MOD-001 — Add operational state
**Priority:** P1
**Status:** DONE 2026-09-27 — loaded / loading / unloaded / error (switch routine) / unavailable (seen in the store but no longer installed), from Ollama's process list and the switch state.

States:

- loaded
- loading
- unloaded
- unavailable
- error

---

## GW-MOD-002 — Add model → GPU mapping
**Priority:** P1
**Status:** DONE 2026-09-27 — weights and KV allocation per GPU from the recorded placement, on the table and in the detail drawer; unknown when loaded before the follower.

**Availability (2026-09-27):** not in the Ollama API; derived from the journal load events captured by GW-TEL-003 (see Reality check). Show VRAM allocation only until then.

Show:

- GPU(s)
- VRAM allocation

---

## GW-MOD-003 — Add capability metadata
**Priority:** P1
**Status:** DONE 2026-09-27 — capabilities (completion, tools, thinking, vision, embedding) and context length from `/api/show`, family, parameter size, quantization from its details; nothing inferred — missing fields render as unknown.

Where known/configured:

- context size
- modality
- reasoning
- coding
- tool support
- embeddings
- vision

Do not infer unsupported capabilities.

---

## GW-MOD-004 — Add live workload stats
**Priority:** P1
**Status:** DONE 2026-09-27 — active and queued now per model (in-flight rows), tok/s over the range.

Show:

- active requests
- queue
- throughput

---

## GW-MOD-005 — Add performance metrics
**Priority:** P1
**Status:** DONE 2026-09-27 — TTFT p50, p50, p95, queue p95 and tok/s per model over the range.

Show:

- TTFT
- tokens/sec
- P50 latency
- P95 latency

---

## GW-MOD-006 — Add usage stats
**Priority:** P1
**Status:** DONE 2026-09-27 — requests, tokens in/out and share over the range; all-time requests, tokens and cloud-equivalent savings in the drawer.

Show:

- request count
- input tokens
- output tokens
- share of traffic

---

## GW-MOD-007 — Add compute efficiency metrics
**Priority:** P1
**Status:** DONE 2026-09-27 — GPU-seconds per request and tokens per GPU-second per model (generation seconds from the records).

Examples:

- GPU-seconds/request
- tokens/GPU-second

---

## GW-MOD-008 — Add model detail view
**Priority:** P1
**Status:** DONE 2026-09-27 — `openModel()` drawer: state and residency, placement, capabilities, context, file facts, routing role, live workload, range workload, performance, efficiency, all-time usage and reliability, recent events, links to its requests, log lines and events.

Combine:

- configuration
- workload
- performance
- GPU assignment
- recent events
- recent requests

---

# 7. Event System

## GW-EVT-001 — Create event data model
**Priority:** P1
**Status:** DONE 2026-09-27 — as GW-TEL-003 (events table carries every field listed here).

Fields:

```text
timestamp
type
severity
source
entity_type
entity_id
message
metadata
correlation_id
```

---

## GW-EVT-002 — Capture model events
**Priority:** P1
**Status:** DONE 2026-09-27 — model.loaded / model.unloaded from Ollama's resident set (5 s watch, covers TTL expiry), model.placed (journal), model.switched / load_failed / pull / deleted (dashboard).

Examples:

- load
- unload
- loading failure
- model process restart

---

## GW-EVT-003 — Capture GPU events
**Priority:** P1
**Status:** DONE 2026-09-27 — gpu.oom (Ollama journal allocation failures), gpu.throttle / throttle_cleared (fault reasons), gpu.thermal / thermal_cleared (80/88 °C with hysteresis), gpu.unavailable / recovered (nvidia-smi).

Examples:

- OOM
- throttle
- thermal threshold
- unavailable
- recovery

---

## GW-EVT-004 — Capture routing events
**Priority:** P1
**Status:** DONE 2026-09-27 — route.fallback, route.capability, route.attempt_failed, request.failed / aborted / cancelled / capped_context, routing.override / override_cleared, policy.veto.

Examples:

- fallback
- cap hit
- routing-policy change
- failed route

---

## GW-EVT-005 — Capture gateway events
**Priority:** P1
**Status:** DONE 2026-09-27 — gateway.started, gateway.stopping (SIGTERM), backend.unavailable / recovered (probe transitions), usage.reset. Config reload does not exist (config is code).

Examples:

- startup
- shutdown
- restart
- config reload
- backend unavailable
- backend recovery

---

## GW-EVT-006 — Capture agent-ci events
**Priority:** P1
**Status:** DONE 2026-09-27 — agent-ci's per-run events (prepared, built, validated, reviewed, classified, escalated, passed, human_required, …) are ingested from every project the gateway polls, as `agentci.<event>` with the run id as correlation and the task as entity; deduplicated in the store.

Examples:

- pipeline start
- task start
- task complete
- task failure
- escalation
- pipeline complete

---

## GW-EVT-007 — Add event timeline
**Priority:** P1
**Status:** DONE 2026-09-27 — Events section on the Logs page: severity, type prefix, correlation id filters over the global range; entity links.

Filter by:

- severity
- type
- entity
- component
- correlation ID

---

# 8. agent-ci Integration

## GW-ACI-001 — Show active pipelines
**Priority:** P2
**Status:** DONE 2026-09-27 — already on the agent-ci page (bar, stepper, progress, chain, task table); from the gateway's side `/_dash/runs` lists every pipeline run it served with window, requests, tokens, queue and generation time.

Show:

- pipeline
- task
- stage
- state
- elapsed time

---

## GW-ACI-002 — Map tasks to models
**Priority:** P2
**Status:** DONE 2026-09-27 — per stage: models used with counts (Gateway trace in the task panel) — from the stage header each judge role sends; the builder is 'builder'.

Show which model handled each stage/task.

---

## GW-ACI-003 — Map tasks to GPUs
**Priority:** P2
**Status:** DONE 2026-09-27 — per stage: generation time attributed to each GPU holding the served model (a split model charges both), from the recorded placement; VRAM per GPU on the GPU cards.

Show:

- assigned GPU
- GPU duration
- VRAM use

---

## GW-ACI-004 — Show queue and wait time
**Priority:** P2
**Status:** DONE 2026-09-27 — per stage: queue time total, p95 and max; per run: seconds waited for the generation slot.

Especially for GPU-bound stages.

---

## GW-ACI-005 — Show model routing decisions
**Priority:** P2
**Status:** DONE 2026-09-27 — route reason counts per stage (explicit / alias / override / capability / complexity / fallback) plus the escalation ledger for the frontier path.

Expose why a task used:

- local model
- alternate local model
- frontier model
- escalation path

---

## GW-ACI-006 — Show escalations
**Priority:** P2
**Status:** DONE 2026-09-27 — agent-ci's `/api/task` now carries `escalations` from the ledger: trigger (stall kind), cell → model/effort/mode, router rule and reason, termination + exit code, wall, cost, tokens, files changed; shown in the task panel.

Show:

- trigger
- source model
- target provider/model
- reason
- result
- latency

---

## GW-ACI-007 — Calculate GPU idle time during pipelines
**Priority:** P2
**Status:** DONE 2026-09-27 — GPU active ratio and idle-allocated ratio (and Wh) over the run window, from the 5 s samples (`trace.gpu`).

Measure GPU capacity unused while the pipeline is active.

---

## GW-ACI-008 — Calculate pipeline compute efficiency
**Priority:** P2
**Status:** DONE 2026-09-27 — `busy_ratio` = gateway generating seconds / run wall; shown with the per-GPU active ratio on the live strip and in the task trace.

Metric:

```text
active GPU time / pipeline wall time
```

---

## GW-ACI-009 — Show per-stage timing
**Priority:** P2
**Status:** DONE 2026-09-27 — gateway side of the breakdown: queue time, generation (GPU) time and wall per stage; external model time and cost come from the escalation ledger; CPU/test and human wait stay with agent-ci's own `stats`.

Break down:

- CPU time
- GPU time
- queue time
- external model time
- human wait
- total

---

## GW-ACI-010 — Correlate request → task → pipeline
**Priority:** P2
**Status:** DONE 2026-09-27 — request record → task (link) → agent-ci page; task panel → gateway trace → request drawer; `/_dash/requests?run=&task=` and `/_dash/trace?run=|task=` are the queries.

Provide traceability:

```text
pipeline
  -> task
     -> gateway request
        -> route decision
           -> model
              -> GPU
```

---

# 9. Logs

## GW-LOG-001 — Add structured log filtering
**Priority:** P2
**Status:** DONE 2026-09-27 — formatted log view with severity (errors / warnings / actions), component ([tag]) and free-text filters that understand `#id`, `model=`, `task=`.

Filter by:

- severity
- model
- GPU
- request
- component
- task
- pipeline

---

## GW-LOG-002 — Add correlation ID
**Priority:** P2
**Status:** DONE 2026-09-27 — every request log line carries `#<request id>` (and task/stage when agent-ci sent them); the same id is the record id on Activity and the correlation id on events.

Every request should be traceable across gateway components.

Where possible propagate correlation IDs into agent-ci.

---

## GW-LOG-003 — Link events to logs
**Priority:** P2
**Status:** DONE 2026-09-27 — event rows link to the log lines of their request, model, task or GPU (`#/logs?q=`).

Event detail should open the related log window.

---

## GW-LOG-004 — Link requests to logs
**Priority:** P2
**Status:** DONE 2026-09-27 — the request drawer links to its log lines and its events; a `#id` in the log opens the record.

Request details should expose relevant logs.

---

## GW-LOG-005 — Add pause/follow mode
**Priority:** P2
**Status:** DONE 2026-09-27 — follow checkbox plus an explicit pause/resume that stops polling.

Support standard live-log behavior.

---

## GW-LOG-006 — Add human-readable / raw toggle
**Priority:** P2
**Status:** DONE 2026-09-27 — raw / formatted toggle (formatted = time, component, request, message).

Allow switching between:

- formatted
- raw JSON/original event

---

# 10. Professional Visual Cleanup

Implement after telemetry and information architecture are stable.

---

## GW-VIS-001 — Reduce oversized dashboard cards
**Priority:** P2
**Status:** DONE 2026-09-27 — tiles: 150 px minimum, 11/13 px padding, 20 px values, 10 px gaps; metric rows for dense lists; content capped at 1800 px so ultrawide screens do not stretch rows.

Increase information density without making the UI crowded.

---

## GW-VIS-002 — Standardize metric typography
**Priority:** P2
**Status:** DONE 2026-09-27 — KPI tiles follow VALUE unit / label / supporting context (`kpi()`); metric rows follow label · VALUE unit.

Pattern:

```text
VALUE unit
label
supporting context
```

---

## GW-VIS-003 — Remove unnecessary decoration
**Priority:** P2
**Status:** DONE 2026-09-27 — brand mark and highlighted tile are flat; the status dot has no glow; the only shadows left are the tooltip and the drawer (elevation, not decoration).

Avoid:

- gradients
- glow effects
- excessive shadows
- decorative cards
- meaningless badges

---

## GW-VIS-004 — Standardize tables
**Priority:** P2
**Status:** DONE 2026-09-27 — one `table()` component: 6/10 px cells, numeric right-aligned with tabular digits, hover row, sortable headers where a page sorts (Models, matrix), sticky headers under the topbar on long tables.

Standardize:

- row height
- column alignment
- numeric alignment
- hover state
- sorting
- sticky headers where useful

---

## GW-VIS-005 — Use tabular digits
**Priority:** P2
**Status:** DONE 2026-09-27 — tabular digits on every numeric class (.num, .mv, .gh, .mono) and on tile values.

Telemetry values should not visually jump as numbers change.

---

## GW-VIS-006 — Improve empty states
**Priority:** P2
**Status:** DONE 2026-09-27 — every table and list has a worded empty state ('no requests match in this range', 'no passthrough traffic in this range', 'no events in this range', 'idle — no requests in flight', 'no model placed (per the Ollama journal)').

Examples:

Instead of blank fallback card:

`No fallbacks in the selected period`

Instead of empty queue:

`No requests currently waiting`

---

## GW-VIS-007 — Improve responsive behavior
**Priority:** P2
**Status:** DONE 2026-09-27 — validated by headless render at 1366×768, 2560×1440, 3440×1440 and 400 px phone width.

Validate at minimum:

- 1440p
- ultrawide
- laptop viewport

---

## GW-VIS-008 — Audit accessibility
**Priority:** P2
**Status:** DONE 2026-09-27 — muted text raised to ≥ 4.5:1 on both surfaces (#7a8391); focus-visible outlines on buttons, inputs, range buttons and clickable rows (rows are keyboard-activatable); every state carries a text label beside its colour; anomalies carry chips, not colour alone.

Check:

- dark-mode contrast
- muted telemetry labels
- state indicators
- keyboard focus
- color-independent state communication

---

# 11. Advanced Operational Intelligence

Implement only after telemetry is trustworthy.

---

## GW-INT-001 — Add model efficiency comparison
**Priority:** P3
**Status:** DONE 2026-09-27 — Models page comparison view: per model over the range — requests, ok rate, tok/s, TTFT p50, p50, p95, GPU-seconds per request, tokens per GPU-second, queue seconds waited, generation seconds held, residency. Raw values only; no composite score.

Compare models using raw metrics such as:

- throughput
- latency
- GPU consumption
- queue impact

Do not hide raw values behind a single unexplained score.

---

## GW-INT-002 — Add routing effectiveness analysis
**Priority:** P3
**Status:** DONE 2026-09-27 — Activity → Routing effectiveness: per decision (explicit, alias, override, capability, complexity, fallback) how many, ok rate, p50/p95, capped share, queue and generation seconds (`stats.by_route`).

Show how often smart routing changed model selection and what happened afterward.

---

## GW-INT-003 — Detect queue bottlenecks
**Priority:** P3
**Status:** DONE 2026-09-27 — Activity → Queue bottlenecks: share of requests that waited, wait p95/max, who held the slot (generation seconds per model) and who waited (queue seconds per model, agent-ci stage and source). Backend and GPU attribution follow from the model's placement.

Identify:

- model
- GPU
- backend
- stage

responsible for sustained waits.

---

## GW-INT-004 — Detect over-provisioned models
**Priority:** P3
**Status:** DONE 2026-09-27 — `health.model_insights`: loaded ≥ 1 h, ≤ 3 requests in the range → over-provisioned, with residency (from model.loaded events or the placement time), VRAM held and the request count; shown on the Models page and as a recommendation.

Example:

- loaded for long period
- high VRAM retention
- minimal request activity

---

## GW-INT-005 — Detect under-sized capacity
**Priority:** P3
**Status:** DONE 2026-09-27 — `health.capacity_insights`: ≥ 30% of requests waited and wait p95 ≥ 5 s → under-sized capacity, quoting the busiest GPU's active ratio.

Example:

- sustained saturation
- repeated queue growth
- high P95 wait

---

## GW-INT-006 — Add workload distribution
**Priority:** P3
**Status:** DONE 2026-09-27 — Models comparison view: traffic %, compute % (generation seconds), tokens %, VRAM % (weights + KV over all VRAM) per model.

Per model show:

- traffic %
- compute %
- token %
- VRAM %

---

## GW-INT-007 — Add energy efficiency
**Priority:** P3
**Status:** DONE 2026-09-27 — GPU efficiency table: tokens per Wh per card over the range (output tokens of the models placed on it ÷ average draw × hours).

Where power telemetry is reliable:

```text
tokens / Wh
```

---

## GW-INT-008 — Add historical comparison
**Priority:** P3
**Status:** DONE 2026-09-27 — `/_dash/intel` carries the previous equal-length period; Overview KPI tiles show the delta for requests, latency p95 and failures (colour by direction and whether lower is better). The usage card's month-over-month comparison remains.

Compare current period to previous equivalent period.

---

## GW-INT-009 — Add anomaly history
**Priority:** P3
**Status:** DONE 2026-09-27 — `Store.anomaly_episodes()` pairs onset and clearing events (GPU thermal and throttle, GPU and backend availability, gateway health transitions — now recorded as `health.*` events) into episodes with start, end, duration, open flag and per-entity frequency; Logs → Anomaly history.

Track:

- start
- end
- duration
- frequency
- affected resource

---

## GW-INT-010 — Add operator recommendations
**Priority:** P3
**Status:** DONE 2026-09-27 — `health.recommendations()`: every recommendation comes from a finding with its numbers (over-provisioned model, under-sized capacity, idle allocation, capped turns, empty replies, fallback spike, saturation, thermal, power without work, failures, backend down, queue); shown on Overview only when one exists.

Recommendations must reference measurable conditions.

Example:

> qwen3.8:27b retained 18 GB VRAM for 3.2 hours while serving 2 requests. Consider unload-on-idle if model warm-up time is acceptable.

Do not generate generic AI advice.

---

# 12. Execution Plan

## Wave order (adjusted 2026-09-27)

```text
Wave 0  telemetry substrate      GW-TEL-001 .. 005, GW-EVT-001 (moved here)
Wave 1  product foundation       as written, plus GW-OV-011, GW-OV-012
Wave 2  activity / requests      as written
Wave 3  agent-ci integration     former Wave 5 — pulled forward
Wave 4  GPU compute console      former Wave 3
Wave 5  platform correlation     former Wave 4, minus GW-EVT-001
Wave 6  visual refinement        as written
Wave 7  advanced intelligence    as written
```

Why: half of Wave 1 (latency, trends, routing effectiveness, time range) is unbuildable
without persisted history, so the substrate goes first. agent-ci integration moves up
because the agent-ci page is the operator's primary view and, once GW-TEL-004 stamps
run/task ids on request records, most GW-ACI items are queries rather than new telemetry.

Each backend wave is applied with ONE gateway restart, when no generation is in flight
(GR-009). Frontend work ships continuously through the static override (GR-008).

## Wave 0 — Telemetry substrate

Implement:

```text
GW-TEL-001
GW-TEL-002
GW-TEL-003  (includes GW-EVT-001)
GW-TEL-004
GW-TEL-005
```

### Goal

Every later metric is computed from persisted, measured records. Nothing on a page is
derived from an in-memory ring buffer that a restart empties.

### Exit check

- `agent-ci` traffic for one full task shows up as request records with run/task ids.
- P50/P95/P99 total latency and TTFT for the last 24 h computed from the store.
- The dashboard is served from static files and still edits without a restart.

---

## Wave 1 — Product foundation

Implement:

```text
GW-UI-001
GW-UI-002
GW-UI-003
GW-UI-004
GW-UI-005
GW-UI-006
GW-UI-007
GW-UI-008
```

Then:

```text
GW-OV-001 .. GW-OV-012
```

### Goal

Make the product coherent before adding deeper telemetry.

---

## Wave 2 — Activity / Request Observability

Implement:

```text
GW-ACT-001 .. GW-ACT-020
```

### Goal

Provide clear visibility into:

- request flow
- queueing
- routing
- latency
- model selection
- throughput

---

## Wave 3 — GPU Compute Console

Implement:

```text
GW-GPU-001 .. GW-GPU-018
```

Then:

```text
GW-GPU-019 .. GW-GPU-026
```

### Goal

Move beyond a visualized `nvidia-smi` and provide AI workload and efficiency context.

---

## Wave 4 — Platform Correlation

Implement:

```text
GW-MOD-001 .. GW-MOD-008
GW-EVT-001 .. GW-EVT-007
GW-LOG-001 .. GW-LOG-006
```

### Goal

Correlate:

```text
request
model
GPU
event
log
```

---

## Wave 5 — agent-ci Integration

Implement:

```text
GW-ACI-001 .. GW-ACI-010
```

### Goal

Enable end-to-end traceability:

```text
pipeline
→ task
→ gateway request
→ route decision
→ model
→ GPU
→ tokens
→ latency
→ compute
```

---

## Wave 6 — Visual Refinement

Implement:

```text
GW-VIS-001 .. GW-VIS-008
```

### Goal

Professionalize presentation only after information architecture and telemetry are correct.

---

## Wave 7 — Advanced Intelligence

Implement:

```text
GW-INT-001 .. GW-INT-010
```

### Goal

Add deterministic analysis and efficiency insights on top of trusted telemetry.

---

# 13. Engineering Guardrails

## GR-001 — Never fabricate telemetry

If data is not available:

- implement the source
- mark unsupported
- mark unavailable

Do not synthesize a value merely to complete the UI.

---

## GR-002 — Every metric must answer a question

Before adding a metric, document:

```text
What operational question does this answer?
What action can the operator take from it?
```

If neither has a useful answer, reconsider displaying it.

---

## GR-003 — Prefer deterministic diagnostics

Example:

```text
IF gpu_util < 5%
AND vram_util > 30%
AND duration > 15m
THEN idle_allocation = true
```

This is preferred over generating natural-language guesses from telemetry.

---

## GR-004 — Separate state from raw telemetry

Raw values:

```text
utilization = 0%
VRAM = 42%
power = 151 W
```

Derived state:

```text
ALLOCATED / IDLE
```

The UI should expose both.

---

## GR-005 — Preserve raw values

Derived metrics and status labels must never replace access to underlying telemetry.

---

## GR-006 — Correlate everything possible

Prefer shared identifiers for:

- request
- route decision
- model
- GPU
- agent-ci task
- pipeline
- event
- logs

---

## GR-007 — Do not block the UI on unavailable advanced telemetry

Features like:

- KV cache
- fan RPM
- PCIe throughput

should degrade gracefully if unsupported.

---

## GR-008 — The page is static files, edited without a restart

The dashboard must not return to being a string constant inside `gateway.py`. Shared
components live in one place (GW-UI-003) and pages import them. The per-request read
of the served files stays, so UI work never needs a service restart.

---

## GR-009 — Backend changes are batched; restarts happen idle

The gateway is the front door for every generation. A restart aborts in-flight builder,
reviewer and chat requests. Telemetry and routing changes ship per wave, restarts are
done only when the in-flight list is empty (or agent-ci is paused), and each restart is
logged as an event (GW-TEL-003).

---

## GR-010 — Unavailable is a first-class value

Items marked unavailable in the Reality check render as "unavailable on this host" with
the reason (Ollama API, WSL2), not as zero, blank, or an estimate. Removing the mark
requires a verified source, recorded in this document.

---

# 14. Definition of Done

The rebuild is complete when an operator can answer the following from the UI without opening a shell for routine investigation.

## System
- Is the gateway healthy?
- What currently needs attention?

## Requests
- What is running?
- What is waiting?
- Why is it waiting?
- Which model served it?
- Why was that model selected?
- How long did each phase take?

## Models
- Which models are loaded?
- Where are they loaded?
- How much traffic are they serving?
- How efficiently are they operating?

## GPUs
- Which GPU is active?
- Which workload is using it?
- How much VRAM is allocated?
- Is the card saturated?
- Is it throttling?
- Is allocated memory sitting idle?
- How much useful inference is produced per unit of compute?

## agent-ci
- Which pipeline is running?
- Which model handled each task?
- Which GPU was used?
- Where did the pipeline wait?
- When and why was an escalation triggered?

## Troubleshooting
- Can a request be traced from pipeline/task to gateway, model, GPU, event and logs?

---

# Final Product Principle

The target is not to make the gateway look like NVIDIA.

The target is to make it behave like a serious infrastructure and AI inference operations product.

Professionalism should come from:

- precision
- information density
- consistent state
- traceability
- meaningful telemetry
- actionable diagnostics
- restrained visual design

not decorative dashboard effects.
