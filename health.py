"""Derived state (GW-UI-005, GW-OV-002, GW-OV-007, GW-GPU-001).

Every state here is computed from measured telemetry by an explicit rule and
carries the numbers that fired it, so the dashboard can say WHY, and a reader
can check the claim against the raw values shown beside it (GR-003, GR-004).

    python3 -m pytest tests/test_health.py -q
"""
from __future__ import annotations

#: the shared vocabulary; pages never invent aliases for these
STATES = ("healthy", "degraded", "critical", "active", "idle", "allocated", "queued",
          "saturated", "throttled", "offline", "unavailable")

GPU_TEMP_WARN = 80
GPU_TEMP_CRIT = 88
GPU_SATURATED_UTIL = 95
GPU_ACTIVE_UTIL = 5
GPU_ALLOC_FRACTION = 0.30
#: throttle reasons that mean the card is being held back (power_cap is the
#: normal boost limiter under load and is not a fault)
THROTTLE_FAULTS = ("hw_thermal", "sw_thermal", "hw_slowdown", "power_brake")

QUEUE_WARN = 3
QUEUE_CRIT = 6
FALLBACK_SPIKE = 3
FAILURE_WARN = 1
FAILURE_CRIT = 3
IDLE_ALLOC_RATIO = 0.9
EMPTY_SHARE = 0.10
#: requests that ran out of time while the model was still reading the prompt; two in
#: a quarter of an hour is a client retrying into the same wall (the 2026-09-29 loop)
PREFILL_TIMEOUT_WARN = 1
PREFILL_TIMEOUT_CRIT = 2
#: clients that hung up before the first token: their timeout is shorter than the read
CLIENT_GONE_WARN = 2
EMPTY_MIN_REQUESTS = 10
CONTEXT_CAPPED = 3


def gpu_state(sample, idle_alloc_ratio=None):
    """One of offline / throttled / saturated / active / allocated / idle.

    `sample` is a gateway.get_gpu() row; `idle_alloc_ratio` (0..1, from the
    last 15 min of samples) turns a momentary idle into the sustained
    'allocated' state the backlog asks for."""
    if not sample or sample.get("util") is None:
        return "offline"
    reasons = sample.get("throttle_reasons") or []
    if any(r in THROTTLE_FAULTS for r in reasons):
        return "throttled"
    util = sample["util"]
    if util >= GPU_SATURATED_UTIL:
        return "saturated"
    if util >= GPU_ACTIVE_UTIL:
        return "active"
    used, total = sample.get("used") or 0, sample.get("total") or 0
    allocated = total and used / total >= GPU_ALLOC_FRACTION
    if allocated and (idle_alloc_ratio is None or idle_alloc_ratio >= IDLE_ALLOC_RATIO):
        return "allocated"
    return "idle"


def _finding(rule, severity, message, page, **numbers):
    return {"rule": rule, "severity": severity, "message": message, "page": page,
            "numbers": numbers}


def health(stats15, gpus, inflight, gpu_summary15, backend_ok=True, stats1h=None, kept_warm_gpus=(),
           pv=None):
    """{state, reasons[]} for the global header and the attention panel.

    stats15 / stats1h: telemetry.Store.stats() over the last 15 min / 1 h.
    gpus: live samples with throttle_reasons. inflight: inflight_snapshot().
    gpu_summary15: telemetry.Store.gpu_summary() over the last 15 min.
    kept_warm_gpus: cards holding a model that is kept loaded on purpose for an active
    agentic task; their idle allocation is the intended state, not a finding."""
    reasons = []
    if not backend_ok:
        reasons.append(_finding("backend_unavailable", "critical",
                                "Ollama is not answering on the upstream port", "models"))
    req = (stats15 or {}).get("requests") or {}
    failures = (req.get("failed") or 0) + (req.get("aborted") or 0)
    if failures >= FAILURE_CRIT:
        reasons.append(_finding("request_failures", "critical",
                                f"{failures} requests failed or were aborted in the last 15 min",
                                "activity", failed=req.get("failed", 0), aborted=req.get("aborted", 0)))
    elif failures >= FAILURE_WARN:
        reasons.append(_finding("request_failures", "warning",
                                f"{failures} request{'s' if failures > 1 else ''} failed or aborted in the last 15 min",
                                "activity", failed=req.get("failed", 0), aborted=req.get("aborted", 0)))
    if (req.get("fallback") or 0) >= FALLBACK_SPIKE:
        reasons.append(_finding("fallback_spike", "warning",
                                f"{req['fallback']} requests were served by a fallback model in the last 15 min",
                                "activity", fallback=req["fallback"]))
    if (req.get("capped") or 0) >= CONTEXT_CAPPED:
        reasons.append(_finding("capped_turns", "warning",
                                f"{req['capped']} replies stopped at a length cap in the last 15 min",
                                "activity", capped=req["capped"]))
    pre = req.get("prefill_timeout") or 0
    if pre >= PREFILL_TIMEOUT_WARN:
        loop = pre >= PREFILL_TIMEOUT_CRIT
        reasons.append(_finding(
            "prefill_timeout", "critical" if loop else "warning",
            (f"{pre} requests ran out of time while the model was still reading the prompt in the last 15 min"
             + " — a client is retrying into the same wall") if loop else
            "1 request ran out of time while the model was still reading the prompt in the last 15 min",
            "activity", prefill_timeout=pre))
    gone = req.get("client_gone") or 0
    if gone >= CLIENT_GONE_WARN:
        reasons.append(_finding(
            "client_gone", "warning",
            f"{gone} clients hung up before the first token in the last 15 min",
            "activity", client_gone=gone))
    big = req.get("refused") or 0
    if big >= 1:
        reasons.append(_finding(
            "context_exceeded", "warning",
            f"{big} request{'s were' if big > 1 else ' was'} refused in the last 15 min: the prompt exceeds "
            f"the context window", "activity", refused=big))
    cut = req.get("truncated") or 0
    if cut >= 1:
        reasons.append(_finding(
            "prompt_truncated", "warning",
            f"{cut} prompt{'s were' if cut > 1 else ' was'} longer than the context window and "
            f"{'were' if cut > 1 else 'was'} cut by Ollama in the last 15 min: the model answered part of the question",
            "activity", truncated=cut))
    queued = sum(1 for r in (inflight or []) if r.get("phase") == "queued")
    if queued >= QUEUE_CRIT:
        reasons.append(_finding("queue", "critical", f"{queued} requests waiting for the generation slot",
                                "activity", queued=queued))
    elif queued >= QUEUE_WARN:
        reasons.append(_finding("queue", "warning", f"{queued} requests waiting for the generation slot",
                                "activity", queued=queued))
    summ = {s["gpu"]: s for s in (gpu_summary15 or [])}
    for g in gpus or []:
        i = g.get("index")
        temp = g.get("temp")
        reasons_t = g.get("throttle_reasons") or []
        if temp is not None and temp >= GPU_TEMP_CRIT:
            reasons.append(_finding("gpu_thermal", "critical", f"GPU {i} at {temp}°C", "gpus",
                                    gpu=i, temp=temp))
        elif temp is not None and temp >= GPU_TEMP_WARN:
            reasons.append(_finding("gpu_thermal", "warning", f"GPU {i} at {temp}°C", "gpus",
                                    gpu=i, temp=temp))
        faults = [r for r in reasons_t if r in THROTTLE_FAULTS]
        if faults:
            reasons.append(_finding("gpu_throttle", "warning",
                                    f"GPU {i} is throttling: {', '.join(faults)}", "gpus",
                                    gpu=i, reasons=faults))
        s = summ.get(i) or {}
        ratio = s.get("idle_alloc_ratio")
        if (ratio is not None and ratio >= IDLE_ALLOC_RATIO and (g.get("total") or 0)
                and i not in set(kept_warm_gpus or ())
                and (g.get("used") or 0) / g["total"] >= GPU_ALLOC_FRACTION):
            reasons.append(_finding(
                "idle_allocation", "warning",
                f"GPU {i} held {(g['used'] or 0) / 1024:.1f} GiB of VRAM while compute stayed below "
                f"{GPU_ACTIVE_UTIL}% for {int(ratio * 15)} of the last 15 min", "gpus",
                gpu=i, used_mib=g.get("used"), idle_ratio=ratio))
    req1h = (stats1h or {}).get("requests") or {}
    if (req1h.get("total") or 0) >= EMPTY_MIN_REQUESTS:
        share = (req1h.get("empty") or 0) / req1h["total"]
        if share >= EMPTY_SHARE:
            reasons.append(_finding("empty_replies", "warning",
                                    f"{share:.0%} of replies in the last hour carried no answer",
                                    "overview", empty=req1h["empty"], total=req1h["total"]))
    # the host GPU link (gpupv.pv_state): verdicts with their numbers, passed through
    # so the attention panel names the rate and the GPU page shows the chart
    for r in (pv or {}).get("reasons") or []:
        reasons.append(_finding(r["rule"], r["severity"], r["message"], "gpus", **(r.get("numbers") or {})))
    sev = {"critical": 2, "warning": 1}
    worst = max((sev[r["severity"]] for r in reasons), default=0)
    state = ("healthy", "degraded", "critical")[worst]
    reasons.sort(key=lambda r: -sev[r["severity"]])
    return {"state": state, "reasons": reasons}


# ------------------------------------------------- GPU insights over a range
SATURATED_SHARE = 0.20
THERMAL_SHARE = 0.10
POWER_IDLE_SHARE = 0.10
INSIGHT_IDLE_ALLOC = 0.50


def gpu_insights(summary, hours_label="the range"):
    """Deterministic findings per GPU from Store.gpu_summary() over the selected
    range (GW-GPU-019..022, GW-GPU-026). Each carries the ratios that fired it."""
    out = []
    for s in summary or []:
        i, n = s["gpu"], s.get("samples") or 0
        if not n:
            continue
        mins = round(n * 5 / 60)
        ia = s.get("idle_alloc_ratio") or 0
        if ia >= INSIGHT_IDLE_ALLOC and (s.get("used_avg") or 0) > 0:
            out.append({"gpu": i, "rule": "idle_allocation", "severity": "warning",
                        "message": f"Idle allocation: GPU {i} held {(s['used_avg'] or 0) / 1024:.1f} GiB of VRAM "
                                   f"while compute stayed below {GPU_ACTIVE_UTIL}% for {ia:.0%} of {hours_label} "
                                   f"(~{round(mins * ia)} of {mins} min)",
                        "numbers": {"idle_alloc_ratio": ia, "used_avg_mib": s.get("used_avg")}})
        sat = s.get("saturated_ratio") or 0
        if sat >= SATURATED_SHARE:
            out.append({"gpu": i, "rule": "sustained_saturation", "severity": "warning",
                        "message": f"Sustained saturation: GPU {i} was at or above {GPU_SATURATED_UTIL}% compute "
                                   f"for {sat:.0%} of {hours_label}",
                        "numbers": {"saturated_ratio": sat}})
        hot = s.get("hot_ratio") or 0
        if hot >= THERMAL_SHARE or (s.get("temp_max") or 0) >= GPU_TEMP_CRIT:
            out.append({"gpu": i, "rule": "thermal_risk", "severity": "critical" if (s.get("temp_max") or 0) >= GPU_TEMP_CRIT else "warning",
                        "message": f"Thermal: GPU {i} reached {s.get('temp_max')}°C and sat at or above {GPU_TEMP_WARN}°C "
                                   f"for {hot:.0%} of {hours_label}",
                        "numbers": {"temp_max": s.get("temp_max"), "hot_ratio": hot}})
        th = s.get("throttled_ratio") or 0
        if th > 0:
            out.append({"gpu": i, "rule": "throttling", "severity": "warning",
                        "message": f"Throttling: GPU {i} reported a thermal, slowdown or power-brake event in "
                                   f"{th:.0%} of samples",
                        "numbers": {"throttled_ratio": th}})
        pi = s.get("power_idle_ratio") or 0
        if pi >= POWER_IDLE_SHARE:
            out.append({"gpu": i, "rule": "inefficient_power", "severity": "warning",
                        "message": f"Power without work: GPU {i} drew at least 60% of its power limit while compute "
                                   f"stayed below {GPU_ACTIVE_UTIL}% for {pi:.0%} of {hours_label}",
                        "numbers": {"power_idle_ratio": pi, "avg_power": s.get("avg_power"), "plimit": s.get("plimit")}})
    return out


# --------------------------------------------- operational intelligence rules
OVERPROVISIONED_RESIDENCY_S = 3600
OVERPROVISIONED_MAX_REQ = 3
CAPACITY_QUEUED_SHARE = 0.30
CAPACITY_QUEUE_P95_MS = 5000


def model_insights(models, range_label="the range"):
    """Over-provisioned models (GW-INT-004): resident for a long time, holding
    VRAM, serving almost nothing in the range. `models` is models_console()['models']."""
    out = []
    for m in models or []:
        res = m.get("residency_s")
        if m.get("state") != "loaded" or res is None or res < OVERPROVISIONED_RESIDENCY_S:
            continue
        req = (m.get("range") or {}).get("req", 0)
        if req > OVERPROVISIONED_MAX_REQ:
            continue
        vram = ((m.get("loaded") or {}).get("vram") or 0) / 2**30
        out.append({"rule": "over_provisioned", "severity": "warning", "entity_type": "model",
                    "entity_id": m["name"],
                    "message": f"{m['name']} has been resident for {res / 3600:.1f} h holding {vram:.1f} GB of VRAM "
                               f"while serving {req} request{'s' if req != 1 else ''} in {range_label}",
                    "numbers": {"residency_s": res, "req": req, "vram_gb": round(vram, 1)},
                    "recommendation": f"unload {m['name']} when idle if its warm-up time is acceptable"
                                      f" (`ollama stop`, or a shorter keep-alive)"})
    return out


def capacity_insights(stats, gpu_summary, range_label="the range"):
    """Under-sized capacity (GW-INT-005): a real share of requests waited for the
    slot and the wait was long, while compute stayed busy."""
    out = []
    q = (stats or {}).get("queue_ms") or {}
    share = (stats or {}).get("queued_share") or 0
    busy = max((g.get("active_ratio") or 0) for g in (gpu_summary or [])) if gpu_summary else 0
    if share >= CAPACITY_QUEUED_SHARE and (q.get("p95") or 0) >= CAPACITY_QUEUE_P95_MS:
        out.append({"rule": "under_sized_capacity", "severity": "warning", "entity_type": "gateway",
                    "entity_id": None,
                    "message": f"{share:.0%} of requests waited for the generation slot in {range_label}, "
                               f"p95 wait {q['p95'] / 1000:.1f} s, while the busiest GPU was active {busy:.0%} of the time",
                    "numbers": {"queued_share": share, "queue_p95_ms": q.get("p95"), "gpu_active_ratio": busy},
                    "recommendation": "the single generation slot is the bottleneck: stagger the clients, "
                                      "shorten prompts, or serve the small model on its own Ollama instance"})
    return out


def recommendations(findings):
    """Operator recommendations (GW-INT-010): only from findings that carry one,
    each quoting the numbers that produced it."""
    out = []
    for f in findings or []:
        rec = f.get("recommendation")
        if not rec:
            rule = f.get("rule")
            if rule == "idle_allocation":
                rec = "unload the idle model or lower its keep-alive so the VRAM serves something"
            elif rule in ("gpu_pv_errors", "gpu_pv_latency", "gpu_pv_stale", "gpu_pv_warning"):
                rec = ("the degradation lives in the host GPU driver and survives wsl --shutdown; at the next "
                       "task boundary run the host GPU reset (wsl --shutdown, pnputil /restart-device on both "
                       "GPUs, restart the distro) — microsoft/WSL#41701; the 2026-10-05 freeze followed 4.5 h of this")
            elif rule == "capped_turns":
                rec = "raise the output cap for this client or ask it for shorter turns; each capped reply is a truncated answer"
            elif rule == "empty_replies":
                rec = "check the reasoning budget of the thinking model: replies that hit the cap while reasoning carry no answer"
            elif rule == "fallback_spike":
                rec = "the primary model is failing requests; check its Ollama log lines before trusting the fallback's answers"
            elif rule == "sustained_saturation":
                rec = "the card is compute-bound: fewer concurrent clients or a smaller quantization would raise tokens/s"
            elif rule == "thermal_risk":
                rec = "improve airflow or lower the power limit; sustained heat throttles clocks"
            elif rule == "inefficient_power":
                rec = "power drawn without compute: an idle model kept warm, or a stuck process; check the GPU page"
            elif rule == "request_failures":
                rec = "open the failed requests on Activity; the route reason and error name the failing component"
            elif rule == "backend_unavailable":
                rec = "restart ollama.service; every request will fail until it answers"
            elif rule == "prefill_timeout":
                rec = ("the prompt takes longer to read than its allowance: shorten the conversation in the "
                       "client, or lower PREFILL_FLOOR_TOK_S if the GPUs read slower than it assumes; a "
                       "retry resumes from what the model has already read while it stays loaded")
            elif rule == "context_exceeded":
                rec = ("the conversation no longer fits the window: the client was told so (HTTP 400, "
                       "context_length_exceeded) and should compact it; if it does not, start a new task")
            elif rule == "prompt_truncated":
                rec = ("the conversation no longer fits the window: condense it or start a new task in the "
                       "client; answers to a cut prompt are about a different question")
            elif rule == "client_gone":
                rec = ("the client's own request timeout is shorter than the model needs to read its prompt: "
                       "raise it in the client, or keep the conversation shorter")
            elif rule == "queue":
                rec = "requests are waiting for the single slot; cancel a runaway generation or stagger the clients"
        if rec:
            out.append({"rule": f.get("rule"), "severity": f.get("severity"), "entity_type": f.get("entity_type"),
                        "entity_id": f.get("entity_id"), "message": f.get("message"),
                        "numbers": f.get("numbers"), "recommendation": rec})
    return out
