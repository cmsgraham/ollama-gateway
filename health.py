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


def health(stats15, gpus, inflight, gpu_summary15, backend_ok=True, stats1h=None):
    """{state, reasons[]} for the global header and the attention panel.

    stats15 / stats1h: telemetry.Store.stats() over the last 15 min / 1 h.
    gpus: live samples with throttle_reasons. inflight: inflight_snapshot().
    gpu_summary15: telemetry.Store.gpu_summary() over the last 15 min."""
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
